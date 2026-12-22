"""100% local GPU speaker diarization using Silero VAD + WavLM-Base-Plus-SV.

Includes:
- Full FP32 WavLM X-Vector inference with attention_mask (no FP16/padding degradation)
- Ward variance-minimizing cosine clustering + purity-weighted centroid refinement
- Viterbi / HMM temporal smoothing with configurable switch penalty (stability)
- Multi-speaker simultaneous / overlapping speech detection (2, 3, or more speakers at once)
  via fine-grained sub-windows + Non-Negative Least Squares (NNLS) centroid decomposition
- Per-segment probability/confidence scores for highlighting uncertain clips
- Guided voice-profile classification and instant cache-based recalibration
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import threading

import numpy as np
from scipy.optimize import nnls
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

from app.audio_utils import TARGET_SR, save_audio_clip


WAVLM_MODEL_ID = "microsoft/wavlm-base-plus-sv"
CONFIDENCE_TEMPERATURE = 12.0


@dataclass
class DiarizationConfig:
    num_speakers: Optional[int] = None  # None => automatic detection
    max_speakers: int = 8
    distance_threshold: float = 0.30  # Cosine distance threshold in auto mode (0.15..0.55)
    window_sec: float = 1.25
    hop_sec: float = 0.35
    overlap_window_sec: float = 0.55
    overlap_hop_sec: float = 0.20
    vad_threshold: float = 0.45
    min_segment_sec: float = 0.25
    merge_gap_sec: float = 0.35
    switch_penalty: float = 0.08  # Viterbi switch penalty (higher = fewer sudden speaker flips)
    detect_overlaps: bool = True  # Detect 2+ speakers talking simultaneously
    overlap_threshold: float = 0.26  # Min NNLS weight (0.12..0.48) for secondary simultaneous speakers
    batch_size: int = 8


@dataclass
class DiarizedSpeaker:
    speaker_id: str
    label: str
    segments: List[Dict[str, object]] = field(default_factory=list)
    total_speech_sec: float = 0.0
    embedding: Optional[np.ndarray] = None
    sample_clips: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class DiarizationResult:
    duration_sec: float
    device: str
    speakers: List[DiarizedSpeaker]
    regions: List[Tuple[float, float]] = field(default_factory=list)
    windows: List[Tuple[float, float]] = field(default_factory=list)
    window_embeddings: Optional[np.ndarray] = None
    overlap_windows: List[Tuple[float, float]] = field(default_factory=list)
    overlap_embeddings: Optional[np.ndarray] = None


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-8, None)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.clip(np.sum(exps), 1e-12, None)


def _viterbi_decode(frame_sims: np.ndarray, switch_penalty: float) -> np.ndarray:
    """Decode optimal primary speaker sequence over T frames with K speakers using Viterbi."""
    t_len, k = frame_sims.shape
    if t_len == 0:
        return np.array([], dtype=int)
    if k == 1:
        return np.zeros(t_len, dtype=int)

    dp = np.zeros((t_len, k), dtype=np.float32)
    back = np.zeros((t_len, k), dtype=np.int32)
    dp[0] = frame_sims[0]

    pen = float(max(0.0, switch_penalty))
    for t in range(1, t_len):
        prev = dp[t - 1]
        for s in range(k):
            scores = prev - pen
            scores[s] = prev[s]
            best_prev = int(np.argmax(scores))
            dp[t, s] = frame_sims[t, s] + scores[best_prev]
            back[t, s] = best_prev

    path = np.zeros(t_len, dtype=int)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def _smooth_binary_mask(mask: np.ndarray, min_run: int = 4, max_gap: int = 3) -> np.ndarray:
    """Remove isolated single-frame spikes and bridge tiny gaps in a per-speaker activity mask."""
    n = len(mask)
    if n == 0:
        return mask
    out = mask.copy()

    # Bridge tiny gaps <= max_gap
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        start = i
        while i < n and not out[i]:
            i += 1
        if start > 0 and i < n and (i - start) <= max_gap:
            out[start:i] = True

    # Drop tiny isolated spikes < min_run
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        start = i
        while i < n and out[i]:
            i += 1
        if (i - start) < min_run:
            out[start:i] = False

    return out


class LocalSpeakerDiarizer:
    """Thread-safe local GPU diarizer (Silero VAD ONNX + HuggingFace WavLM X-Vector)."""

    def __init__(self, model_id: str = WAVLM_MODEL_ID) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self._vad_model = None
        self._feature_extractor = None
        self._embed_model = None

    def _cuda_memory_mb(self) -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {"vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0, "vram_total_mb": 0.0}
        alloc = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        reserved = torch.cuda.memory_reserved() / (1024.0 * 1024.0)
        total = torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)
        return {
            "vram_allocated_mb": round(alloc, 1),
            "vram_reserved_mb": round(reserved, 1),
            "vram_total_mb": round(total, 1),
        }

    def get_device_info(self) -> Dict[str, object]:
        cuda_ok = torch.cuda.is_available()
        info: Dict[str, object] = {
            "device": self.device,
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "model_id": self.model_id,
            "model_loaded": self._embed_model is not None,
        }
        info.update(self._cuda_memory_mb())
        return info

    def release_gpu_memory(self) -> Dict[str, object]:
        """Unload models from GPU/RAM and flush PyTorch's CUDA caching allocator."""
        with self._lock:
            before = self._cuda_memory_mb()
            was_loaded = self._embed_model is not None or self._vad_model is not None

            if self._embed_model is not None:
                model_ref = self._embed_model
                self._embed_model = None
                del model_ref
            self._feature_extractor = None
            self._vad_model = None

            gc.collect()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                try:
                    torch._C._cuda_clearCublasWorkspaces()
                except Exception:
                    pass
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

            after = self._cuda_memory_mb()

        freed_alloc = round(max(0.0, before["vram_allocated_mb"] - after["vram_allocated_mb"]), 1)
        freed_reserved = round(max(0.0, before["vram_reserved_mb"] - after["vram_reserved_mb"]), 1)
        return {
            "was_loaded": was_loaded,
            "freed_allocated_mb": freed_alloc,
            "freed_reserved_mb": freed_reserved,
            "device_info": self.get_device_info(),
        }

    def _ensure_models_loaded(self, progress_cb: Optional[Callable[[int, str], None]] = None) -> None:
        with self._lock:
            if self._vad_model is None:
                if progress_cb:
                    progress_cb(12, "Cargando detector de voz Silero VAD...")
                from silero_vad import load_silero_vad

                self._vad_model = load_silero_vad(onnx=True)

            if self._embed_model is None or self._feature_extractor is None:
                if progress_cb:
                    progress_cb(20, f"Cargando modelo de embeddings ({self.model_id}) en {self.device.upper()}...")
                try:
                    self._feature_extractor = AutoFeatureExtractor.from_pretrained(
                        self.model_id, local_files_only=True
                    )
                    self._embed_model = AutoModelForAudioXVector.from_pretrained(
                        self.model_id, local_files_only=True
                    )
                except OSError:
                    self._feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
                    self._embed_model = AutoModelForAudioXVector.from_pretrained(self.model_id)
                self._embed_model.to(self.device)
                self._embed_model.eval()

    def _detect_speech_regions(
        self,
        audio: np.ndarray,
        sample_rate: int,
        vad_threshold: float,
    ) -> List[Tuple[float, float]]:
        from silero_vad import get_speech_timestamps

        wav_tensor = torch.from_numpy(audio.copy())
        with self._lock:
            timestamps = get_speech_timestamps(
                wav_tensor,
                self._vad_model,
                sampling_rate=sample_rate,
                threshold=vad_threshold,
                min_speech_duration_ms=180,
                min_silence_duration_ms=160,
                speech_pad_ms=50,
                return_seconds=True,
            )
        return [(float(item["start"]), float(item["end"])) for item in timestamps if item["end"] > item["start"]]

    def _build_windows(
        self,
        regions: List[Tuple[float, float]],
        window_sec: float,
        hop_sec: float,
    ) -> List[Tuple[float, float]]:
        windows: List[Tuple[float, float]] = []
        for start, end in regions:
            dur = end - start
            if dur < 0.20:
                continue
            if dur <= window_sec:
                windows.append((start, end))
                continue

            pos = start
            while pos + window_sec < end:
                windows.append((pos, pos + window_sec))
                pos += hop_sec
            tail_start = max(start, end - window_sec)
            if not windows or abs(windows[-1][0] - tail_start) > 0.10:
                windows.append((tail_start, end))
        return windows

    def _extract_embeddings(
        self,
        audio: np.ndarray,
        sample_rate: int,
        windows: List[Tuple[float, float]],
        batch_size: int,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        progress_range: Tuple[int, int] = (35, 72),
        stage_label: str = "Analizando huellas de voz",
    ) -> np.ndarray:
        if not windows:
            return np.zeros((0, 512), dtype=np.float32)

        min_samples = int(0.42 * sample_rate)
        chunks: List[np.ndarray] = []
        for start, end in windows:
            s_idx = max(0, int(start * sample_rate))
            e_idx = min(len(audio), int(end * sample_rate))
            seg = audio[s_idx:e_idx]
            if len(seg) == 0:
                seg = np.zeros(min_samples, dtype=np.float32)
            elif len(seg) < min_samples:
                reps = int(np.ceil(min_samples / float(len(seg))))
                seg = np.tile(seg, reps)[:min_samples]
            chunks.append(seg)

        all_embs: List[np.ndarray] = []
        total = len(chunks)
        p_start, p_end = progress_range

        # Full FP32 inference preserves WavLM TDNN statistics pooling precision
        with torch.inference_mode():
            for idx in range(0, total, batch_size):
                batch_audio = chunks[idx : idx + batch_size]
                inputs = self._feature_extractor(
                    batch_audio,
                    sampling_rate=sample_rate,
                    return_tensors="pt",
                    padding=True,
                    return_attention_mask=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self._embed_model(**inputs)

                emb = outputs.embeddings.float().cpu().numpy()
                emb = _l2_normalize_rows(emb)
                all_embs.append(emb)

                if progress_cb:
                    pct = p_start + int((p_end - p_start) * min(1.0, (idx + len(batch_audio)) / float(total)))
                    progress_cb(
                        pct,
                        f"{stage_label} en {self.device.upper()} ({min(idx + len(batch_audio), total)}/{total})...",
                    )

        return np.vstack(all_embs).astype(np.float32)

    def _refine_centroids(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        windows: List[Tuple[float, float]],
        iterations: int = 2,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """Purity- and duration-weighted Spherical K-Means refinement to remove boundary drift."""
        unique_ids = sorted(int(x) for x in np.unique(labels))
        if len(unique_ids) <= 1 or len(embeddings) <= 2:
            c = _l2_normalize_rows(embeddings.mean(axis=0, keepdims=True))[0]
            return np.zeros(len(embeddings), dtype=int), {0: c}

        durations = np.array([max(0.25, e - s) for s, e in windows], dtype=np.float32)
        cur_labels = labels.copy()
        centroids: Dict[int, np.ndarray] = {}

        for _ in range(iterations + 1):
            centroids = {}
            for cid in unique_ids:
                mask = cur_labels == cid
                if not np.any(mask):
                    continue
                cluster_embs = embeddings[mask]
                cluster_w = durations[mask]
                rough = _l2_normalize_rows((cluster_embs * cluster_w[:, None]).sum(axis=0, keepdims=True))[0]
                sims = cluster_embs @ rough
                if len(sims) >= 4:
                    cutoff = float(np.percentile(sims, 25))
                    keep = sims >= cutoff
                    if np.any(keep):
                        cluster_embs = cluster_embs[keep]
                        cluster_w = cluster_w[keep] * np.clip(sims[keep], 0.1, 1.0)
                c = _l2_normalize_rows((cluster_embs * cluster_w[:, None]).sum(axis=0, keepdims=True))[0]
                centroids[cid] = c

            active_ids = sorted(centroids.keys())
            if len(active_ids) <= 1:
                break
            centroid_mat = np.vstack([centroids[cid] for cid in active_ids])
            sim_mat = embeddings @ centroid_mat.T
            new_labels = np.array([active_ids[int(i)] for i in np.argmax(sim_mat, axis=1)], dtype=int)
            if np.array_equal(new_labels, cur_labels):
                break
            cur_labels = new_labels

        remapped = np.zeros_like(cur_labels)
        order_map: Dict[int, int] = {}
        final_centroids: Dict[int, np.ndarray] = {}
        for i, lbl in enumerate(cur_labels):
            int_lbl = int(lbl)
            if int_lbl not in order_map:
                new_id = len(order_map)
                order_map[int_lbl] = new_id
                if int_lbl in centroids:
                    final_centroids[new_id] = centroids[int_lbl]
            remapped[i] = order_map[int_lbl]

        return remapped, final_centroids

    def _cluster_embeddings(
        self,
        embeddings: np.ndarray,
        config: DiarizationConfig,
        windows: Optional[List[Tuple[float, float]]] = None,
    ) -> np.ndarray:
        n = len(embeddings)
        if n == 0:
            return np.array([], dtype=int)
        if n == 1:
            return np.array([0], dtype=int)

        win_list = windows if windows is not None else [(0.0, 1.0)] * n

        if config.num_speakers is not None and config.num_speakers >= 1:
            k = min(config.num_speakers, n)
            if k == 1:
                return np.zeros(n, dtype=int)
            model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
            labels = model.fit_predict(embeddings)
            refined, _ = self._refine_centroids(embeddings, labels, win_list, iterations=2)
            return refined

        max_k = min(config.max_speakers, n)
        best_labels = np.zeros(n, dtype=int)

        if max_k >= 2 and n >= 4:
            best_score = -1.0
            best_k = 1
            for k in range(2, max_k + 1):
                model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
                cand = model.fit_predict(embeddings)
                uniq, counts = np.unique(cand, return_counts=True)
                if len(uniq) < 2:
                    continue
                cents = []
                for u in uniq:
                    c = embeddings[cand == u].mean(axis=0)
                    c /= max(float(np.linalg.norm(c)), 1e-8)
                    cents.append(c)
                cent_mat = np.vstack(cents)
                pair_sims = cent_mat @ cent_mat.T
                np.fill_diagonal(pair_sims, -1.0)
                max_inter_sim = float(np.max(pair_sims))
                min_inter_dist = 1.0 - max_inter_sim

                if min_inter_dist < config.distance_threshold * 0.72:
                    continue

                try:
                    sil = float(silhouette_score(embeddings, cand, metric="cosine"))
                except Exception:
                    sil = 0.0
                tiny_penalty = 0.06 * int(np.sum(counts < 2))
                score = sil - tiny_penalty
                if score > best_score and sil >= max(0.08, 0.28 - config.distance_threshold * 0.4):
                    best_score = score
                    best_k = k
                    best_labels = cand

            if best_k > 1:
                best_labels, _ = self._refine_centroids(embeddings, best_labels, win_list, iterations=2)

        return best_labels

    def _compute_multi_speaker_nnls_activity(
        self,
        overlap_windows: List[Tuple[float, float]],
        overlap_embeddings: np.ndarray,
        centroid_mat: np.ndarray,
        n_frames: int,
        step: float,
        overlap_threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-frame multi-speaker activity matrix (n_frames, K) using NNLS on fine sub-windows.

        Supports 2, 3, or more speakers talking simultaneously: every speaker whose NNLS
        mixture contribution exceeds overlap_threshold AND passes cosine-similarity sanity check
        is activated on that frame.
        """
        k = centroid_mat.shape[0]
        if k < 2 or len(overlap_windows) == 0 or len(overlap_embeddings) == 0:
            return np.zeros((n_frames, k), dtype=bool), np.zeros((n_frames, k), dtype=np.float32)

        c_cols = centroid_mat.T  # (D, K)
        nnls_sum = np.zeros((n_frames, k), dtype=np.float32)
        sim_sum = np.zeros((n_frames, k), dtype=np.float32)
        weight_sum = np.zeros(n_frames, dtype=np.float32)

        for (w_start, w_end), emb in zip(overlap_windows, overlap_embeddings):
            s_f = max(0, int(np.floor(w_start / step)))
            e_f = min(n_frames, int(np.ceil(w_end / step)))
            if e_f <= s_f:
                continue

            sims = centroid_mat @ emb  # (K,)
            weights, _ = nnls(c_cols, emb)
            w_total = float(np.sum(weights))
            w_norm = (weights / w_total).astype(np.float32) if w_total > 1e-8 else np.zeros(k, dtype=np.float32)

            mid = 0.5 * (w_start + w_end)
            half = max(0.08, 0.5 * (w_end - w_start))
            for f in range(s_f, e_f):
                t_f = (f + 0.5) * step
                dist_ratio = min(1.0, abs(t_f - mid) / half)
                tri_w = 1.0 - 0.70 * dist_ratio
                nnls_sum[f] += w_norm * tri_w
                sim_sum[f] += sims * tri_w
                weight_sum[f] += tri_w

        valid = weight_sum > 0
        mean_nnls = np.zeros((n_frames, k), dtype=np.float32)
        mean_sims = np.zeros((n_frames, k), dtype=np.float32)
        if np.any(valid):
            mean_nnls[valid] = nnls_sum[valid] / weight_sum[valid, None]
            mean_sims[valid] = sim_sum[valid] / weight_sum[valid, None]

        # A speaker is active as a simultaneous voice when:
        # 1) Its normalized NNLS mixture weight >= overlap_threshold (allows 2, 3, 4+ simultaneous speakers)
        # 2) Its cosine similarity isn't far below the frame's best speaker and exceeds a minimum floor
        thresh = float(np.clip(overlap_threshold, 0.10, 0.49))
        active = np.zeros((n_frames, k), dtype=bool)
        for f in range(n_frames):
            if not valid[f]:
                continue
            best_sim = float(np.max(mean_sims[f]))
            sim_floor = max(0.32, best_sim - 0.34)
            for col in range(k):
                if mean_nnls[f, col] >= thresh and mean_sims[f, col] >= sim_floor:
                    active[f, col] = True

        # Smooth each speaker's secondary activity mask to remove transient 1-2 frame turn bleeds
        for col in range(k):
            active[:, col] = _smooth_binary_mask(active[:, col], min_run=4, max_gap=4)

        return active, mean_nnls

    def _reconstruct_segments(
        self,
        regions: List[Tuple[float, float]],
        windows: List[Tuple[float, float]],
        embeddings: np.ndarray,
        labels: np.ndarray,
        duration_sec: float,
        config: DiarizationConfig,
        fixed_centroids: Optional[Dict[int, np.ndarray]] = None,
        overlap_windows: Optional[List[Tuple[float, float]]] = None,
        overlap_embeddings: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, List[Dict[str, object]]], Dict[int, np.ndarray]]:
        """Project speaker probabilities onto a 50ms multi-track timeline (supports 2+ simultaneous speakers)."""
        if fixed_centroids is not None and len(fixed_centroids) > 0:
            unique_ids = sorted(int(x) for x in fixed_centroids.keys())
            centroids = {cid: _l2_normalize_rows(fixed_centroids[cid][None, :])[0] for cid in unique_ids}
        else:
            unique_ids = sorted(int(x) for x in np.unique(labels))
            _, centroids = self._refine_centroids(embeddings, labels, windows, iterations=1)
            unique_ids = sorted(centroids.keys())

        if not unique_ids:
            return {}, {}

        k = len(unique_ids)
        step = 0.05  # 50 ms grid
        n_frames = max(1, int(np.ceil(duration_sec / step)))
        frame_sim_sum = np.zeros((n_frames, k), dtype=np.float32)
        frame_weight_sum = np.zeros(n_frames, dtype=np.float32)

        centroid_mat = np.vstack([centroids[cid] for cid in unique_ids])  # (K, D)

        for (w_start, w_end), emb in zip(windows, embeddings):
            s_f = max(0, int(np.floor(w_start / step)))
            e_f = min(n_frames, int(np.ceil(w_end / step)))
            if e_f <= s_f:
                continue
            sims = centroid_mat @ emb  # (K,)
            mid = 0.5 * (w_start + w_end)
            half = max(0.1, 0.5 * (w_end - w_start))
            for f in range(s_f, e_f):
                t_f = (f + 0.5) * step
                dist_ratio = min(1.0, abs(t_f - mid) / half)
                w = 1.0 - 0.75 * dist_ratio
                frame_sim_sum[f] += sims * w
                frame_weight_sum[f] += w

        voted_indices = np.where(frame_weight_sum > 0)[0]
        frame_mean_sims = np.zeros((n_frames, k), dtype=np.float32)
        if len(voted_indices) > 0:
            frame_mean_sims[voted_indices] = frame_sim_sum[voted_indices] / frame_weight_sum[voted_indices, None]

        # Track per-frame activity independently for each speaker (allows 2, 3, ... simultaneous voices)
        active_mat = np.zeros((n_frames, k), dtype=bool)
        conf_mat = np.zeros((n_frames, k), dtype=np.float32)
        speech_mask = np.zeros(n_frames, dtype=bool)

        for r_start, r_end in regions:
            s_f = max(0, int(np.floor(r_start / step)))
            e_f = min(n_frames, int(np.ceil(r_end / step)))
            if e_f <= s_f or len(voted_indices) == 0:
                continue
            speech_mask[s_f:e_f] = True

            reg_sims = np.zeros((e_f - s_f, k), dtype=np.float32)
            for idx_local, f in enumerate(range(s_f, e_f)):
                if frame_weight_sum[f] > 0:
                    reg_sims[idx_local] = frame_mean_sims[f]
                else:
                    nearest = voted_indices[int(np.argmin(np.abs(voted_indices - f)))]
                    reg_sims[idx_local] = frame_mean_sims[nearest]

            path = _viterbi_decode(reg_sims, switch_penalty=config.switch_penalty)
            for idx_local, f in enumerate(range(s_f, e_f)):
                col = int(path[idx_local])
                active_mat[f, col] = True
                if k == 1:
                    conf_mat[f, col] = 1.0
                else:
                    probs = _softmax_1d(reg_sims[idx_local] * CONFIDENCE_TEMPERATURE)
                    conf_mat[f, col] = float(probs[col])

        # Multi-speaker overlap layer (2, 3, or more simultaneous speakers)
        if config.detect_overlaps and k >= 2:
            ov_wins = overlap_windows if (overlap_windows and overlap_embeddings is not None) else windows
            ov_embs = overlap_embeddings if (overlap_windows and overlap_embeddings is not None) else embeddings
            secondary_active, mean_nnls = self._compute_multi_speaker_nnls_activity(
                overlap_windows=ov_wins,
                overlap_embeddings=ov_embs,
                centroid_mat=centroid_mat,
                n_frames=n_frames,
                step=step,
                overlap_threshold=config.overlap_threshold,
            )
            # Activate additional simultaneous speakers strictly inside VAD speech regions
            for col in range(k):
                add_mask = speech_mask & secondary_active[:, col] & (~active_mat[:, col])
                if np.any(add_mask):
                    active_mat[add_mask, col] = True
                    # Confidence of a simultaneous secondary voice reflects its NNLS mixture weight
                    conf_mat[add_mask, col] = np.clip(mean_nnls[add_mask, col] * 1.35, 0.35, 0.95)

        # Compute how many speakers are active at each frame to tag overlap segments
        active_count = active_mat.sum(axis=1)  # (n_frames,)

        # Extract contiguous segments independently for each speaker track
        cleaned: Dict[int, List[Dict[str, object]]] = {}
        for col, cid in enumerate(unique_ids):
            track_mask = active_mat[:, col]
            raw_segs: List[Tuple[float, float, float, bool]] = []
            f = 0
            while f < n_frames:
                if not track_mask[f]:
                    f += 1
                    continue
                s_f = f
                while f < n_frames and track_mask[f]:
                    f += 1
                e_f = f
                avg_conf = float(np.mean(conf_mat[s_f:e_f, col])) if e_f > s_f else 0.5
                has_overlap = bool(np.mean(active_count[s_f:e_f] >= 2) >= 0.35)
                raw_segs.append((s_f * step, min(duration_sec, e_f * step), avg_conf, has_overlap))

            if not raw_segs:
                cleaned[cid] = []
                continue

            # Anti-flicker merge per speaker track
            merged: List[List[object]] = [
                [raw_segs[0][0], raw_segs[0][1], raw_segs[0][2], max(0.05, raw_segs[0][1] - raw_segs[0][0]), raw_segs[0][3]]
            ]
            for s, e, conf, ov in raw_segs[1:]:
                dur = max(0.05, e - s)
                if s - float(merged[-1][1]) <= config.merge_gap_sec:
                    old_w = float(merged[-1][3])
                    merged[-1][2] = (float(merged[-1][2]) * old_w + conf * dur) / (old_w + dur)
                    merged[-1][1] = max(float(merged[-1][1]), e)
                    merged[-1][3] = old_w + dur
                    merged[-1][4] = bool(merged[-1][4]) or ov
                else:
                    merged.append([s, e, conf, dur, ov])

            filtered: List[Dict[str, object]] = [
                {
                    "start": round(float(s), 3),
                    "end": round(float(e), 3),
                    "confidence": round(float(np.clip(float(conf), 0.0, 1.0)), 3),
                    "overlap": bool(ov),
                }
                for s, e, conf, _, ov in merged
                if (float(e) - float(s)) >= config.min_segment_sec
            ]
            if not filtered and merged:
                longest = max(merged, key=lambda item: float(item[1]) - float(item[0]))
                filtered = [
                    {
                        "start": round(float(longest[0]), 3),
                        "end": round(float(longest[1]), 3),
                        "confidence": round(float(np.clip(float(longest[2]), 0.0, 1.0)), 3),
                        "overlap": bool(longest[4]),
                    }
                ]
            cleaned[cid] = filtered

        return cleaned, centroids

    def build_speakers_from_segments(
        self,
        audio: Optional[np.ndarray],
        sample_rate: int,
        clips_dir: str | Path,
        segments_by_id: Dict[int, List[Dict[str, object]]],
        centroids: Dict[int, np.ndarray],
        custom_names: Optional[Dict[int, str]] = None,
    ) -> List[DiarizedSpeaker]:
        clips_root = Path(clips_dir)
        clips_root.mkdir(parents=True, exist_ok=True)

        speakers: List[DiarizedSpeaker] = []
        for idx, cid in enumerate(sorted(segments_by_id.keys()), start=1):
            segs = segments_by_id[cid]
            if not segs:
                continue
            speaker_id = f"SPEAKER_{idx:02d}"
            total_speech = round(sum(float(s["end"]) - float(s["start"]) for s in segs), 2)

            # Prefer non-overlapping, high-confidence, longer segments as listening samples
            top_segs = sorted(
                segs,
                key=lambda s: (
                    (0.0 if s.get("overlap") else 0.5)
                    + float(s.get("confidence", 0.5)) * 0.6
                    + min(4.0, float(s["end"]) - float(s["start"])) * 0.4
                ),
                reverse=True,
            )[:3]
            sample_clips: List[Dict[str, object]] = []
            if audio is not None:
                for clip_idx, seg in enumerate(top_segs, start=1):
                    clip_filename = f"{speaker_id}_sample_{clip_idx}.wav"
                    clip_path = clips_root / clip_filename
                    save_audio_clip(audio, sample_rate, float(seg["start"]), float(seg["end"]), clip_path)
                    sample_clips.append(
                        {
                            "filename": clip_filename,
                            "start": float(seg["start"]),
                            "end": round(min(float(seg["end"]), float(seg["start"]) + 4.5), 3),
                        }
                    )

            label = custom_names[cid] if (custom_names and cid in custom_names) else f"Hablante {idx}"
            speakers.append(
                DiarizedSpeaker(
                    speaker_id=speaker_id,
                    label=label,
                    segments=segs,
                    total_speech_sec=total_speech,
                    embedding=centroids[cid],
                    sample_clips=sample_clips,
                )
            )

        if not custom_names:
            speakers.sort(key=lambda spk: float(spk.segments[0]["start"]) if spk.segments else 1e9)
            for idx, spk in enumerate(speakers, start=1):
                spk.label = f"Hablante {idx}"

        return speakers

    def diarize(
        self,
        audio: np.ndarray,
        sample_rate: int,
        clips_dir: str | Path,
        config: Optional[DiarizationConfig] = None,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        guided_profiles: Optional[List[Tuple[str, np.ndarray]]] = None,
    ) -> DiarizationResult:
        cfg = config or DiarizationConfig()
        duration_sec = float(len(audio)) / float(sample_rate) if sample_rate > 0 else 0.0

        self._ensure_models_loaded(progress_cb)

        if progress_cb:
            progress_cb(28, "Detectando intervalos de voz (Silero VAD)...")
        regions = self._detect_speech_regions(audio, sample_rate, cfg.vad_threshold)

        if not regions:
            if progress_cb:
                progress_cb(100, "No se detectó voz en el archivo.")
            return DiarizationResult(duration_sec=duration_sec, device=self.device, speakers=[])

        windows = self._build_windows(regions, cfg.window_sec, cfg.hop_sec)
        if not windows:
            windows = [(r[0], r[1]) for r in regions]

        if progress_cb:
            progress_cb(35, f"Extrayendo embeddings de voz ({len(windows)} ventanas)...")
        embeddings = self._extract_embeddings(
            audio,
            sample_rate,
            windows,
            cfg.batch_size,
            progress_cb,
            progress_range=(35, 65),
            stage_label="Analizando huellas de voz",
        )

        # Extract finer sub-windows for multi-speaker simultaneous speech detection
        overlap_windows: List[Tuple[float, float]] = []
        overlap_embeddings: Optional[np.ndarray] = None
        if cfg.detect_overlaps:
            overlap_windows = self._build_windows(regions, cfg.overlap_window_sec, cfg.overlap_hop_sec)
            if overlap_windows:
                overlap_embeddings = self._extract_embeddings(
                    audio,
                    sample_rate,
                    overlap_windows,
                    max(cfg.batch_size, 12),
                    progress_cb,
                    progress_range=(66, 80),
                    stage_label="Analizando voces simultáneas",
                )

        if guided_profiles and len(guided_profiles) >= 1:
            if progress_cb:
                progress_cb(84, f"Clasificando directamente con {len(guided_profiles)} perfil(es) guardado(s)...")
            fixed_centroids = {idx: vec for idx, (_, vec) in enumerate(guided_profiles)}
            custom_names = {idx: name for idx, (name, _) in enumerate(guided_profiles)}
            dummy_labels = np.zeros(len(windows), dtype=int)
            segments_by_id, centroids = self._reconstruct_segments(
                regions=regions,
                windows=windows,
                embeddings=embeddings,
                labels=dummy_labels,
                duration_sec=duration_sec,
                config=cfg,
                fixed_centroids=fixed_centroids,
                overlap_windows=overlap_windows,
                overlap_embeddings=overlap_embeddings,
            )
            speakers = self.build_speakers_from_segments(
                audio=audio,
                sample_rate=sample_rate,
                clips_dir=clips_dir,
                segments_by_id=segments_by_id,
                centroids=centroids,
                custom_names=custom_names,
            )
        else:
            if progress_cb:
                progress_cb(82, "Agrupando voces por hablante (Ward + refinamiento)...")
            labels = self._cluster_embeddings(embeddings, cfg, windows=windows)

            if progress_cb:
                progress_cb(89, "Detectando voces simultáneas y suavizando línea de tiempo...")
            segments_by_id, centroids = self._reconstruct_segments(
                regions=regions,
                windows=windows,
                embeddings=embeddings,
                labels=labels,
                duration_sec=duration_sec,
                config=cfg,
                overlap_windows=overlap_windows,
                overlap_embeddings=overlap_embeddings,
            )
            speakers = self.build_speakers_from_segments(
                audio=audio,
                sample_rate=sample_rate,
                clips_dir=clips_dir,
                segments_by_id=segments_by_id,
                centroids=centroids,
            )

        if progress_cb:
            progress_cb(96, f"Detectados {len(speakers)} hablante(s).")

        return DiarizationResult(
            duration_sec=duration_sec,
            device=self.device,
            speakers=speakers,
            regions=regions,
            windows=windows,
            window_embeddings=embeddings,
            overlap_windows=overlap_windows,
            overlap_embeddings=overlap_embeddings,
        )

    def recalibrate_from_segments(
        self,
        regions: List[Tuple[float, float]],
        windows: List[Tuple[float, float]],
        embeddings: np.ndarray,
        duration_sec: float,
        speaker_segments: Dict[int, List[Dict[str, object]]],
        config: DiarizationConfig,
        overlap_windows: Optional[List[Tuple[float, float]]] = None,
        overlap_embeddings: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, List[Dict[str, object]]], Dict[int, np.ndarray]]:
        """Recompute clean centroids from current (user-corrected) speaker segments and re-decode."""
        centroids: Dict[int, np.ndarray] = {}
        for cid, segs in speaker_segments.items():
            weighted_sum = np.zeros(embeddings.shape[1], dtype=np.float32)
            total_w = 0.0
            for (w_start, w_end), emb in zip(windows, embeddings):
                w_mid = 0.5 * (w_start + w_end)
                # Prefer clean non-overlapping segments when estimating speaker centroids
                for seg in segs:
                    s = float(seg["start"])
                    e = float(seg["end"])
                    if s <= w_mid <= e:
                        is_manual = bool(seg.get("manual", False))
                        is_ov = bool(seg.get("overlap", False))
                        ov_factor = 0.35 if (is_ov and not is_manual) else 1.0
                        weight = (4.0 if is_manual else 1.0) * ov_factor * max(0.25, min(2.0, e - s))
                        weighted_sum += emb * weight
                        total_w += weight
                        break
            if total_w > 0:
                norm = float(np.linalg.norm(weighted_sum))
                if norm > 1e-8:
                    centroids[cid] = (weighted_sum / norm).astype(np.float32)

        if not centroids:
            return speaker_segments, {}

        new_segments, new_centroids = self._reconstruct_segments(
            regions=regions,
            windows=windows,
            embeddings=embeddings,
            labels=np.zeros(len(windows), dtype=int),
            duration_sec=duration_sec,
            config=config,
            fixed_centroids=centroids,
            overlap_windows=overlap_windows,
            overlap_embeddings=overlap_embeddings,
        )

        # Preserve manually pinned segments for each speaker (without deleting manual simultaneous speakers!)
        manual_by_speaker: Dict[int, List[Dict[str, object]]] = {}
        for cid, segs in speaker_segments.items():
            pinned = [dict(seg) for seg in segs if seg.get("manual", False)]
            if pinned:
                manual_by_speaker[cid] = pinned

        for cid, pinned_list in manual_by_speaker.items():
            existing = new_segments.get(cid, [])
            kept: List[Dict[str, object]] = []
            for seg in existing:
                s, e = float(seg["start"]), float(seg["end"])
                overlaps_same_manual = any(
                    min(e, float(mseg["end"])) - max(s, float(mseg["start"])) > 0.10
                    for mseg in pinned_list
                )
                if not overlaps_same_manual:
                    kept.append(seg)
            for mseg in pinned_list:
                mseg["confidence"] = 1.0
                kept.append(mseg)
            kept.sort(key=lambda seg: float(seg["start"]))
            new_segments[cid] = kept

        return new_segments, new_centroids
