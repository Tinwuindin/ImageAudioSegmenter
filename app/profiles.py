"""Persistent local voice profile storage and cosine-similarity speaker matching."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple
import uuid

import numpy as np


@dataclass
class VoiceProfile:
    id: str
    name: str
    icon_path: str
    sample_count: int
    created_at: str
    updated_at: str
    sample_clip: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr


class VoiceProfileStore:
    """Stores voice embeddings + PNG icon paths locally for cross-project speaker recognition."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.embeddings_dir = self.base_dir / "embeddings"
        self.samples_dir = self.base_dir / "samples"
        self.index_path = self.base_dir / "profiles.json"

        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> List[VoiceProfile]:
        if not self.index_path.exists():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        return [VoiceProfile(**item) for item in raw]

    def _save_index(self, profiles: List[VoiceProfile]) -> None:
        payload = [p.to_dict() for p in profiles]
        self.index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def list_profiles(self) -> List[VoiceProfile]:
        return self._load_index()

    def get_profile(self, profile_id: str) -> Optional[VoiceProfile]:
        for p in self._load_index():
            if p.id == profile_id:
                return p
        return None

    def load_embedding(self, profile_id: str) -> Optional[np.ndarray]:
        emb_path = self.embeddings_dir / f"{profile_id}.npy"
        if not emb_path.exists():
            return None
        return _l2_normalize(np.load(str(emb_path)))

    def save_profile(
        self,
        name: str,
        embedding: np.ndarray,
        icon_path: str = "",
        sample_wav_path: Optional[str | Path] = None,
        profile_id: Optional[str] = None,
    ) -> VoiceProfile:
        """Create a new voice profile or enrich an existing one by averaging embeddings."""
        profiles = self._load_index()
        now = datetime.now(timezone.utc).isoformat()
        new_emb = _l2_normalize(embedding)

        existing: Optional[VoiceProfile] = None
        if profile_id:
            for p in profiles:
                if p.id == profile_id:
                    existing = p
                    break

        if existing is not None:
            old_emb = self.load_embedding(existing.id)
            if old_emb is not None and old_emb.shape == new_emb.shape:
                weight = max(1, existing.sample_count)
                blended = _l2_normalize((old_emb * weight + new_emb) / float(weight + 1))
                np.save(str(self.embeddings_dir / f"{existing.id}.npy"), blended)
                existing.sample_count = weight + 1
            else:
                np.save(str(self.embeddings_dir / f"{existing.id}.npy"), new_emb)
                existing.sample_count = 1

            existing.name = name.strip() or existing.name
            if icon_path:
                existing.icon_path = icon_path
            existing.updated_at = now
            if sample_wav_path and Path(sample_wav_path).exists():
                sample_dst = self.samples_dir / f"{existing.id}.wav"
                shutil.copy2(str(sample_wav_path), str(sample_dst))
                existing.sample_clip = sample_dst.name
            self._save_index(profiles)
            return existing

        new_id = uuid.uuid4().hex[:10]
        np.save(str(self.embeddings_dir / f"{new_id}.npy"), new_emb)

        sample_clip_name: Optional[str] = None
        if sample_wav_path and Path(sample_wav_path).exists():
            sample_dst = self.samples_dir / f"{new_id}.wav"
            shutil.copy2(str(sample_wav_path), str(sample_dst))
            sample_clip_name = sample_dst.name

        profile = VoiceProfile(
            id=new_id,
            name=name.strip() or f"Perfil {len(profiles) + 1}",
            icon_path=icon_path,
            sample_count=1,
            created_at=now,
            updated_at=now,
            sample_clip=sample_clip_name,
        )
        profiles.append(profile)
        self._save_index(profiles)
        return profile

    def update_metadata(
        self,
        profile_id: str,
        name: Optional[str] = None,
        icon_path: Optional[str] = None,
    ) -> Optional[VoiceProfile]:
        profiles = self._load_index()
        for p in profiles:
            if p.id == profile_id:
                if name is not None and name.strip():
                    p.name = name.strip()
                if icon_path is not None:
                    p.icon_path = icon_path
                p.updated_at = datetime.now(timezone.utc).isoformat()
                self._save_index(profiles)
                return p
        return None

    def delete_profile(self, profile_id: str) -> bool:
        profiles = self._load_index()
        remaining = [p for p in profiles if p.id != profile_id]
        if len(remaining) == len(profiles):
            return False
        self._save_index(remaining)
        for pth in (
            self.embeddings_dir / f"{profile_id}.npy",
            self.samples_dir / f"{profile_id}.wav",
        ):
            if pth.exists():
                pth.unlink()
        return True

    def match_speakers(
        self,
        speaker_embeddings: Dict[str, np.ndarray],
        threshold: float = 0.78,
    ) -> Dict[str, Tuple[VoiceProfile, float]]:
        """Greedy 1-to-1 cosine similarity matching between detected speakers and saved profiles."""
        profiles = self._load_index()
        if not profiles or not speaker_embeddings:
            return {}

        profile_vecs: List[Tuple[VoiceProfile, np.ndarray]] = []
        for prof in profiles:
            vec = self.load_embedding(prof.id)
            if vec is not None:
                profile_vecs.append((prof, vec))

        if not profile_vecs:
            return {}

        candidates: List[Tuple[float, str, VoiceProfile]] = []
        for spk_id, spk_vec in speaker_embeddings.items():
            norm_spk = _l2_normalize(spk_vec)
            for prof, prof_vec in profile_vecs:
                if norm_spk.shape != prof_vec.shape:
                    continue
                sim = float(np.dot(norm_spk, prof_vec))
                if sim >= threshold:
                    candidates.append((sim, spk_id, prof))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_speakers: Dict[str, Tuple[VoiceProfile, float]] = {}
        used_profiles: set[str] = set()

        for sim, spk_id, prof in candidates:
            if spk_id in matched_speakers or prof.id in used_profiles:
                continue
            matched_speakers[spk_id] = (prof, round(sim, 4))
            used_profiles.add(prof.id)

        return matched_speakers
