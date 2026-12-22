"""FastAPI server for AutoImageAudio local web interface."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import soundfile as sf

from app.audio_utils import TARGET_SR, decode_to_mono_wav, export_playback_audio
from app.diarizer import DiarizationConfig, LocalSpeakerDiarizer
from app.premiere_xml import (
    FRAMERATE_PRESETS,
    SequenceSettings,
    SpeakerTrack,
    SpeechSegment,
    generate_premiere_xml,
)
from app.profiles import VoiceProfileStore


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
JOBS_DIR = DATA_DIR / "jobs"
ICONS_DIR = DATA_DIR / "icons"
PROFILES_DIR = DATA_DIR / "profiles"
EXPORTS_DIR = DATA_DIR / "exports"
STATIC_DIR = Path(__file__).resolve().parent / "static"

for _d in (JOBS_DIR, ICONS_DIR, PROFILES_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
PALETTE = [
    "#4f8cff",
    "#ff6b6b",
    "#2ecc71",
    "#f59e0b",
    "#a855f7",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
]

app = FastAPI(title="AutoImageAudio", version="1.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

diarizer = LocalSpeakerDiarizer()
profile_store = VoiceProfileStore(PROFILES_DIR)
executor = ThreadPoolExecutor(max_workers=1)

jobs_lock = threading.Lock()
jobs_state: Dict[str, Dict[str, Any]] = {}


def _sanitize_filename(name: str, fallback: str = "file") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or fallback


def _icon_preview_url(icon_path: str) -> Optional[str]:
    if not icon_path:
        return None
    p = Path(icon_path)
    if p.exists() and p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS:
        return f"/api/icons/preview?path={quote(str(p.resolve()))}"
    return None


def _persist_job_state(job_id: str) -> None:
    with jobs_lock:
        state = jobs_state.get(job_id)
        if not state:
            return
        snapshot = json.loads(json.dumps(state, ensure_ascii=False))
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "state.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_job_state(job_id: str) -> Optional[Dict[str, Any]]:
    with jobs_lock:
        if job_id in jobs_state:
            return jobs_state[job_id]
    state_file = JOBS_DIR / job_id / "state.json"
    if state_file.exists():
        data = json.loads(state_file.read_text(encoding="utf-8"))
        with jobs_lock:
            jobs_state[job_id] = data
        return data
    return None


def _update_job(job_id: str, **fields: Any) -> None:
    with jobs_lock:
        if job_id in jobs_state:
            jobs_state[job_id].update(fields)


def _save_window_cache(
    job_dir: Path,
    regions: List[Tuple[float, float]],
    windows: List[Tuple[float, float]],
    embeddings: Optional[np.ndarray],
    overlap_windows: Optional[List[Tuple[float, float]]] = None,
    overlap_embeddings: Optional[np.ndarray] = None,
) -> None:
    if embeddings is None or len(windows) == 0:
        return
    payload: Dict[str, np.ndarray] = {
        "regions": np.asarray(regions, dtype=np.float32),
        "windows": np.asarray(windows, dtype=np.float32),
        "embeddings": np.asarray(embeddings, dtype=np.float32),
    }
    if overlap_windows and overlap_embeddings is not None and len(overlap_windows) > 0:
        payload["overlap_windows"] = np.asarray(overlap_windows, dtype=np.float32)
        payload["overlap_embeddings"] = np.asarray(overlap_embeddings, dtype=np.float32)
    np.savez(str(job_dir / "window_cache.npz"), **payload)


def _load_or_build_window_cache(
    job_id: str,
    config: DiarizationConfig,
) -> Tuple[
    List[Tuple[float, float]],
    List[Tuple[float, float]],
    np.ndarray,
    List[Tuple[float, float]],
    Optional[np.ndarray],
    Optional[np.ndarray],
    int,
]:
    job_dir = JOBS_DIR / job_id
    cache_path = job_dir / "window_cache.npz"
    mono_wav = job_dir / "mono16k.wav"

    audio: Optional[np.ndarray] = None
    sr = TARGET_SR
    if mono_wav.exists():
        audio, sr = sf.read(str(mono_wav), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    if cache_path.exists():
        data = np.load(str(cache_path))
        regions = [(float(r[0]), float(r[1])) for r in data["regions"]]
        windows = [(float(w[0]), float(w[1])) for w in data["windows"]]
        embeddings = data["embeddings"].astype(np.float32)
        overlap_windows: List[Tuple[float, float]] = []
        overlap_embeddings: Optional[np.ndarray] = None
        if "overlap_windows" in data and "overlap_embeddings" in data:
            overlap_windows = [(float(w[0]), float(w[1])) for w in data["overlap_windows"]]
            overlap_embeddings = data["overlap_embeddings"].astype(np.float32)
        elif config.detect_overlaps and audio is not None and regions:
            diarizer._ensure_models_loaded()
            overlap_windows = diarizer._build_windows(regions, config.overlap_window_sec, config.overlap_hop_sec)
            if overlap_windows:
                overlap_embeddings = diarizer._extract_embeddings(
                    audio, int(sr), overlap_windows, max(config.batch_size, 12)
                )
                _save_window_cache(job_dir, regions, windows, embeddings, overlap_windows, overlap_embeddings)
        return regions, windows, embeddings, overlap_windows, overlap_embeddings, audio, int(sr)

    if audio is None:
        raise HTTPException(status_code=400, detail="No existe audio en caché para recalibrar este proyecto.")

    diarizer._ensure_models_loaded()
    regions = diarizer._detect_speech_regions(audio, int(sr), config.vad_threshold)
    windows = diarizer._build_windows(regions, config.window_sec, config.hop_sec)
    if not windows:
        windows = list(regions)
    embeddings = diarizer._extract_embeddings(audio, int(sr), windows, config.batch_size)

    overlap_windows = []
    overlap_embeddings = None
    if config.detect_overlaps and regions:
        overlap_windows = diarizer._build_windows(regions, config.overlap_window_sec, config.overlap_hop_sec)
        if overlap_windows:
            overlap_embeddings = diarizer._extract_embeddings(
                audio, int(sr), overlap_windows, max(config.batch_size, 12)
            )

    _save_window_cache(job_dir, regions, windows, embeddings, overlap_windows, overlap_embeddings)
    return regions, windows, embeddings, overlap_windows, overlap_embeddings, audio, int(sr)


def _load_guided_profiles_list() -> Tuple[List[Tuple[str, np.ndarray]], List[Any]]:
    profiles = profile_store.list_profiles()
    guided: List[Tuple[str, np.ndarray]] = []
    matched_objs: List[Any] = []
    for prof in profiles:
        vec = profile_store.load_embedding(prof.id)
        if vec is not None:
            guided.append((prof.name, vec))
            matched_objs.append(prof)
    return guided, matched_objs


def _run_analysis_job(
    job_id: str,
    source_path: Path,
    source_name: str,
    config: DiarizationConfig,
    match_profiles: bool,
    profile_threshold: float,
    use_guided_profiles: bool,
) -> None:
    job_dir = JOBS_DIR / job_id
    clips_dir = job_dir / "clips"
    embs_dir = job_dir / "embeddings"
    embs_dir.mkdir(parents=True, exist_ok=True)

    def progress_cb(pct: int, msg: str) -> None:
        _update_job(job_id, progress=pct, message=msg)

    try:
        progress_cb(5, "Decodificando audio con ffmpeg...")
        mono_wav = job_dir / "mono16k.wav"
        audio, sr, duration = decode_to_mono_wav(source_path, mono_wav, sample_rate=TARGET_SR)

        progress_cb(10, "Preparando pista de audio para el reproductor...")
        playback_file = export_playback_audio(source_path, job_dir / "playback.mp3")

        guided_pairs: Optional[List[Tuple[str, np.ndarray]]] = None
        guided_objs: List[Any] = []
        if use_guided_profiles:
            pairs, objs = _load_guided_profiles_list()
            if pairs:
                guided_pairs = pairs
                guided_objs = objs

        result = diarizer.diarize(
            audio=audio,
            sample_rate=sr,
            clips_dir=clips_dir,
            config=config,
            progress_cb=progress_cb,
            guided_profiles=guided_pairs,
        )

        _save_window_cache(
            job_dir,
            result.regions,
            result.windows,
            result.window_embeddings,
            result.overlap_windows,
            result.overlap_embeddings,
        )

        emb_map: Dict[str, np.ndarray] = {}
        for spk in result.speakers:
            if spk.embedding is not None:
                np.save(str(embs_dir / f"{spk.speaker_id}.npy"), spk.embedding)
                emb_map[spk.speaker_id] = spk.embedding

        matches = {}
        if not guided_pairs and match_profiles and emb_map:
            progress_cb(97, "Comparando voces con tus perfiles guardados...")
            matches = profile_store.match_speakers(emb_map, threshold=profile_threshold)

        guided_by_name = {p.name: p for p in guided_objs}
        speakers_payload: List[Dict[str, Any]] = []
        for idx, spk in enumerate(result.speakers):
            name = spk.label
            icon_path = ""
            matched_id = None
            matched_name = None
            match_sim = None

            if guided_pairs and spk.label in guided_by_name:
                prof = guided_by_name[spk.label]
                name = prof.name
                icon_path = prof.icon_path
                matched_id = prof.id
                matched_name = prof.name
                match_sim = 1.0
            elif spk.speaker_id in matches:
                prof, sim = matches[spk.speaker_id]
                name = prof.name
                icon_path = prof.icon_path
                matched_id = prof.id
                matched_name = prof.name
                match_sim = sim

            clips_with_urls = [
                {
                    "filename": c["filename"],
                    "start": c["start"],
                    "end": c["end"],
                    "url": f"/api/jobs/{job_id}/clips/{quote(str(c['filename']))}",
                }
                for c in spk.sample_clips
            ]

            speakers_payload.append(
                {
                    "speaker_id": spk.speaker_id,
                    "name": name,
                    "enabled": True,
                    "color": PALETTE[idx % len(PALETTE)],
                    "icon_path": icon_path,
                    "icon_preview_url": _icon_preview_url(icon_path),
                    "matched_profile_id": matched_id,
                    "matched_profile_name": matched_name,
                    "match_similarity": match_sim,
                    "total_speech_sec": spk.total_speech_sec,
                    "segments": spk.segments,
                    "sample_clips": clips_with_urls,
                }
            )

        _update_job(
            job_id,
            status="done",
            progress=100,
            message=f"Análisis completado: {len(speakers_payload)} hablante(s) detectado(s).",
            duration_sec=round(result.duration_sec, 3),
            device=result.device,
            source_name=source_name,
            source_path=str(source_path.resolve()),
            playback_file=playback_file.name,
            playback_url=f"/api/jobs/{job_id}/audio",
            settings_used={
                "num_speakers": config.num_speakers,
                "distance_threshold": config.distance_threshold,
                "min_segment_sec": config.min_segment_sec,
                "merge_gap_sec": config.merge_gap_sec,
                "switch_penalty": config.switch_penalty,
                "detect_overlaps": config.detect_overlaps,
                "overlap_threshold": config.overlap_threshold,
                "profile_threshold": profile_threshold,
                "use_guided_profiles": use_guided_profiles,
            },
            speakers=speakers_payload,
        )
        _persist_job_state(job_id)
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            progress=100,
            message=f"Error durante el análisis: {exc}",
            error=str(exc),
        )
        _persist_job_state(job_id)


# ---------- Pydantic request models ----------


class MergeSpeakersRequest(BaseModel):
    source_speaker_id: str
    target_speaker_id: str


class SegmentPayload(BaseModel):
    start: float
    end: float
    confidence: Optional[float] = None
    manual: bool = False
    overlap: bool = False


class SpeakerUpdateItem(BaseModel):
    speaker_id: str
    name: str
    enabled: bool = True
    icon_path: str = ""
    segments: Optional[List[SegmentPayload]] = None


class UpdateSpeakersRequest(BaseModel):
    speakers: List[SpeakerUpdateItem]


class RecalibrateRequest(BaseModel):
    mode: str = "from_corrections"  # "from_corrections" | "recluster"
    num_speakers: Optional[int] = None
    distance_threshold: float = 0.30
    min_segment_sec: float = 0.25
    merge_gap_sec: float = 0.35
    switch_penalty: float = 0.08
    detect_overlaps: bool = True
    overlap_threshold: float = 0.26
    use_guided_profiles: bool = False
    match_profiles: bool = True
    profile_threshold: float = 0.75
    speakers: Optional[List[SpeakerUpdateItem]] = None


class SaveProfileFromSpeakerRequest(BaseModel):
    job_id: str
    speaker_id: str
    name: str
    icon_path: str = ""
    profile_id: Optional[str] = None


class UpdateProfileRequest(BaseModel):
    name: Optional[str] = None
    icon_path: Optional[str] = None


class ExportSpeakerItem(BaseModel):
    speaker_id: str
    name: str
    icon_path: str = ""
    enabled: bool = True
    segments: List[Dict[str, Any]] = Field(default_factory=list)


class ExportXmlRequest(BaseModel):
    job_id: str
    sequence_name: str = "AutoImageAudio_Speakers"
    width: int = 1920
    height: int = 1080
    fps: str = "30"
    leave_v1_empty: bool = True
    include_audio: bool = False
    min_confidence: float = 0.0
    speakers: List[ExportSpeakerItem]


# ---------- Routes ----------


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/system")
def get_system_info() -> Dict[str, Any]:
    return {
        "device_info": diarizer.get_device_info(),
        "fps_presets": list(FRAMERATE_PRESETS.keys()),
        "resolution_presets": [
            {"label": "1920 × 1080 (Full HD 16:9)", "width": 1920, "height": 1080},
            {"label": "3840 × 2160 (4K UHD 16:9)", "width": 3840, "height": 2160},
            {"label": "2560 × 1440 (2K QHD 16:9)", "width": 2560, "height": 1440},
            {"label": "1080 × 1920 (Vertical / Shorts / TikTok)", "width": 1080, "height": 1920},
            {"label": "1280 × 720 (HD 720p)", "width": 1280, "height": 720},
        ],
        "profiles_count": len(profile_store.list_profiles()),
    }


@app.post("/api/gpu/release")
def release_gpu_memory() -> Dict[str, Any]:
    with jobs_lock:
        running = any(job.get("status") == "running" for job in jobs_state.values())
    if running:
        raise HTTPException(
            status_code=409,
            detail="Hay un análisis en curso. Espera a que termine antes de liberar la memoria de la GPU.",
        )
    return diarizer.release_gpu_memory()


@app.get("/api/jobs")
def list_recent_jobs() -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    if JOBS_DIR.exists():
        for state_file in sorted(JOBS_DIR.glob("*/state.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:12]:
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                if data.get("status") == "done":
                    items.append(
                        {
                            "job_id": data.get("job_id"),
                            "source_name": data.get("source_name"),
                            "duration_sec": data.get("duration_sec", 0),
                            "speakers_count": len(data.get("speakers", [])),
                        }
                    )
            except Exception:
                continue
    return {"jobs": items}


@app.post("/api/analyze")
async def start_analysis(
    file: Optional[UploadFile] = File(default=None),
    local_path: str = Form(default=""),
    num_speakers: str = Form(default=""),
    distance_threshold: float = Form(default=0.30),
    min_segment_sec: float = Form(default=0.25),
    merge_gap_sec: float = Form(default=0.35),
    switch_penalty: float = Form(default=0.08),
    detect_overlaps: bool = Form(default=True),
    overlap_threshold: float = Form(default=0.26),
    match_profiles: bool = Form(default=True),
    use_guided_profiles: bool = Form(default=False),
    profile_threshold: float = Form(default=0.75),
) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    source_path: Optional[Path] = None
    source_name = ""

    if local_path.strip():
        candidate = Path(local_path.strip().strip('"').strip("'"))
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=400, detail=f"No se encontró el archivo local: {candidate}")
        source_path = candidate.resolve()
        source_name = source_path.name
    elif file is not None and file.filename:
        safe_name = _sanitize_filename(file.filename, "audio_input")
        dest = job_dir / f"source_{safe_name}"
        with dest.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        source_path = dest.resolve()
        source_name = file.filename
    else:
        raise HTTPException(status_code=400, detail="Debes subir un archivo de audio/video o indicar una ruta local.")

    parsed_num_speakers: Optional[int] = None
    if num_speakers.strip():
        try:
            val = int(num_speakers.strip())
            if val >= 1:
                parsed_num_speakers = min(val, 20)
        except ValueError:
            raise HTTPException(status_code=400, detail="El número de hablantes debe ser un entero positivo.")

    config = DiarizationConfig(
        num_speakers=parsed_num_speakers,
        distance_threshold=float(np.clip(distance_threshold, 0.15, 0.60)),
        min_segment_sec=float(np.clip(min_segment_sec, 0.05, 5.0)),
        merge_gap_sec=float(np.clip(merge_gap_sec, 0.0, 5.0)),
        switch_penalty=float(np.clip(switch_penalty, 0.0, 0.40)),
        detect_overlaps=bool(detect_overlaps),
        overlap_threshold=float(np.clip(overlap_threshold, 0.12, 0.48)),
    )

    with jobs_lock:
        jobs_state[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 1,
            "message": "Iniciando análisis...",
            "source_name": source_name,
            "source_path": str(source_path),
            "speakers": [],
        }

    executor.submit(
        _run_analysis_job,
        job_id,
        source_path,
        source_name,
        config,
        match_profiles,
        float(np.clip(profile_threshold, 0.50, 0.98)),
        use_guided_profiles,
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    for spk in state.get("speakers", []):
        spk["icon_preview_url"] = _icon_preview_url(spk.get("icon_path", ""))
    return state


@app.get("/api/jobs/{job_id}/audio")
def get_job_audio(job_id: str) -> FileResponse:
    state = _load_job_state(job_id)
    if not state or not state.get("playback_file"):
        raise HTTPException(status_code=404, detail="Audio de reproducción no disponible.")
    path = JOBS_DIR / job_id / state["playback_file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Archivo de audio no encontrado.")
    media_type = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(str(path), media_type=media_type)


@app.get("/api/jobs/{job_id}/clips/{filename}")
def get_speaker_clip(job_id: str, filename: str) -> FileResponse:
    safe = Path(filename).name
    path = JOBS_DIR / job_id / "clips" / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Muestra de audio no encontrada.")
    return FileResponse(str(path), media_type="audio/wav")


@app.post("/api/icons/upload")
async def upload_icon(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Archivo inválido.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Solo se permiten imágenes (.png, .jpg, .jpeg, .webp).")

    stem = _sanitize_filename(Path(file.filename).stem, "icono")
    dest = ICONS_DIR / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
    data = await file.read()
    dest.write_bytes(data)

    try:
        with Image.open(dest) as img:
            w, h = img.size
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"La imagen no es válida: {exc}")

    abs_path = str(dest.resolve())
    return {
        "icon_path": abs_path,
        "width": w,
        "height": h,
        "preview_url": _icon_preview_url(abs_path),
    }


@app.get("/api/icons/preview")
def preview_icon(path: str = Query(...)) -> FileResponse:
    p = Path(path.strip().strip('"').strip("'"))
    if not p.exists() or not p.is_file() or p.suffix.lower() not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=404, detail="Imagen no encontrada.")
    return FileResponse(str(p))


@app.post("/api/jobs/{job_id}/update-speakers")
def update_speakers(job_id: str, payload: UpdateSpeakersRequest) -> Dict[str, Any]:
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")

    updates = {item.speaker_id: item for item in payload.speakers}
    for spk in state.get("speakers", []):
        upd = updates.get(spk["speaker_id"])
        if upd:
            spk["name"] = upd.name.strip() or spk["name"]
            spk["enabled"] = upd.enabled
            spk["icon_path"] = upd.icon_path.strip().strip('"').strip("'")
            spk["icon_preview_url"] = _icon_preview_url(spk["icon_path"])
            if upd.segments is not None:
                cleaned_segs = []
                for seg in upd.segments:
                    if seg.end > seg.start:
                        item: Dict[str, Any] = {
                            "start": round(float(seg.start), 3),
                            "end": round(float(seg.end), 3),
                            "manual": bool(seg.manual),
                            "overlap": bool(seg.overlap),
                        }
                        if seg.confidence is not None:
                            item["confidence"] = round(float(seg.confidence), 3)
                        cleaned_segs.append(item)
                cleaned_segs.sort(key=lambda s: float(s["start"]))
                spk["segments"] = cleaned_segs
                spk["total_speech_sec"] = round(sum(float(s["end"]) - float(s["start"]) for s in cleaned_segs), 2)

    _persist_job_state(job_id)
    return {"speakers": state["speakers"]}


@app.post("/api/jobs/{job_id}/recalibrate")
def recalibrate_job(job_id: str, payload: RecalibrateRequest) -> Dict[str, Any]:
    """Instantly re-decode speaker assignments using cached embeddings without re-running GPU."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")

    # Apply any pending speaker/segment edits sent with the request
    if payload.speakers:
        update_speakers(job_id, UpdateSpeakersRequest(speakers=payload.speakers))
        state = _load_job_state(job_id)

    config = DiarizationConfig(
        num_speakers=payload.num_speakers if (payload.num_speakers and payload.num_speakers >= 1) else None,
        distance_threshold=float(np.clip(payload.distance_threshold, 0.15, 0.60)),
        min_segment_sec=float(np.clip(payload.min_segment_sec, 0.05, 5.0)),
        merge_gap_sec=float(np.clip(payload.merge_gap_sec, 0.0, 5.0)),
        switch_penalty=float(np.clip(payload.switch_penalty, 0.0, 0.40)),
        detect_overlaps=bool(payload.detect_overlaps),
        overlap_threshold=float(np.clip(payload.overlap_threshold, 0.12, 0.48)),
    )

    regions, windows, embeddings, overlap_windows, overlap_embeddings, audio, sr = _load_or_build_window_cache(
        job_id, config
    )
    duration_sec = float(state.get("duration_sec", 0.0))
    job_dir = JOBS_DIR / job_id
    embs_dir = job_dir / "embeddings"
    clips_dir = job_dir / "clips"
    embs_dir.mkdir(parents=True, exist_ok=True)

    if len(windows) == 0 or len(embeddings) == 0:
        return {"speakers": state.get("speakers", [])}

    if payload.mode == "from_corrections":
        existing_speakers = state.get("speakers", [])
        if not existing_speakers:
            raise HTTPException(status_code=400, detail="No hay hablantes para recalibrar.")

        spk_segments_map: Dict[int, List[Dict[str, object]]] = {}
        for idx, spk in enumerate(existing_speakers):
            spk_segments_map[idx] = spk.get("segments", [])

        new_segments, new_centroids = diarizer.recalibrate_from_segments(
            regions=regions,
            windows=windows,
            embeddings=embeddings,
            duration_sec=duration_sec,
            speaker_segments=spk_segments_map,
            config=config,
            overlap_windows=overlap_windows,
            overlap_embeddings=overlap_embeddings,
        )

        for idx, spk in enumerate(existing_speakers):
            segs = new_segments.get(idx, [])
            spk["segments"] = segs
            spk["total_speech_sec"] = round(sum(float(s["end"]) - float(s["start"]) for s in segs), 2)
            if idx in new_centroids:
                np.save(str(embs_dir / f"{spk['speaker_id']}.npy"), new_centroids[idx])

        state["speakers"] = existing_speakers
        state["settings_used"] = {
            **state.get("settings_used", {}),
            "switch_penalty": config.switch_penalty,
            "detect_overlaps": config.detect_overlaps,
            "overlap_threshold": config.overlap_threshold,
            "min_segment_sec": config.min_segment_sec,
            "merge_gap_sec": config.merge_gap_sec,
        }
        _persist_job_state(job_id)
        return {"speakers": existing_speakers}

    # Mode: "recluster" (fresh clustering or guided profiles with new thresholds/stability)
    guided_pairs: Optional[List[Tuple[str, np.ndarray]]] = None
    guided_objs: List[Any] = []
    if payload.use_guided_profiles:
        pairs, objs = _load_guided_profiles_list()
        if pairs:
            guided_pairs = pairs
            guided_objs = objs

    if guided_pairs:
        fixed_centroids = {idx: vec for idx, (_, vec) in enumerate(guided_pairs)}
        custom_names = {idx: name for idx, (name, _) in enumerate(guided_pairs)}
        segments_by_id, centroids = diarizer._reconstruct_segments(
            regions=regions,
            windows=windows,
            embeddings=embeddings,
            labels=np.zeros(len(windows), dtype=int),
            duration_sec=duration_sec,
            config=config,
            fixed_centroids=fixed_centroids,
            overlap_windows=overlap_windows,
            overlap_embeddings=overlap_embeddings,
        )
        new_spks = diarizer.build_speakers_from_segments(
            audio=audio,
            sample_rate=sr,
            clips_dir=clips_dir,
            segments_by_id=segments_by_id,
            centroids=centroids,
            custom_names=custom_names,
        )
    else:
        labels = diarizer._cluster_embeddings(embeddings, config, windows=windows)
        segments_by_id, centroids = diarizer._reconstruct_segments(
            regions=regions,
            windows=windows,
            embeddings=embeddings,
            labels=labels,
            duration_sec=duration_sec,
            config=config,
            overlap_windows=overlap_windows,
            overlap_embeddings=overlap_embeddings,
        )
        new_spks = diarizer.build_speakers_from_segments(
            audio=audio,
            sample_rate=sr,
            clips_dir=clips_dir,
            segments_by_id=segments_by_id,
            centroids=centroids,
        )

    # Preserve previously entered icons/names by speaker position if not matched by profile
    prev_speakers = state.get("speakers", [])
    emb_map: Dict[str, np.ndarray] = {}
    for spk in new_spks:
        if spk.embedding is not None:
            np.save(str(embs_dir / f"{spk.speaker_id}.npy"), spk.embedding)
            emb_map[spk.speaker_id] = spk.embedding

    matches = {}
    if not guided_pairs and payload.match_profiles and emb_map:
        matches = profile_store.match_speakers(emb_map, threshold=float(np.clip(payload.profile_threshold, 0.50, 0.98)))

    guided_by_name = {p.name: p for p in guided_objs}
    speakers_payload: List[Dict[str, Any]] = []
    for idx, spk in enumerate(new_spks):
        prev = prev_speakers[idx] if idx < len(prev_speakers) else None
        name = prev["name"] if prev else spk.label
        icon_path = prev.get("icon_path", "") if prev else ""
        matched_id = None
        matched_name = None
        match_sim = None

        if guided_pairs and spk.label in guided_by_name:
            prof = guided_by_name[spk.label]
            name = prof.name
            icon_path = prof.icon_path
            matched_id = prof.id
            matched_name = prof.name
            match_sim = 1.0
        elif spk.speaker_id in matches:
            prof, sim = matches[spk.speaker_id]
            name = prof.name
            icon_path = prof.icon_path
            matched_id = prof.id
            matched_name = prof.name
            match_sim = sim

        clips_with_urls = [
            {
                "filename": c["filename"],
                "start": c["start"],
                "end": c["end"],
                "url": f"/api/jobs/{job_id}/clips/{quote(str(c['filename']))}",
            }
            for c in spk.sample_clips
        ]

        speakers_payload.append(
            {
                "speaker_id": spk.speaker_id,
                "name": name,
                "enabled": True,
                "color": PALETTE[idx % len(PALETTE)],
                "icon_path": icon_path,
                "icon_preview_url": _icon_preview_url(icon_path),
                "matched_profile_id": matched_id,
                "matched_profile_name": matched_name,
                "match_similarity": match_sim,
                "total_speech_sec": spk.total_speech_sec,
                "segments": spk.segments,
                "sample_clips": clips_with_urls,
            }
        )

    state["speakers"] = speakers_payload
    state["settings_used"] = {
        "num_speakers": config.num_speakers,
        "distance_threshold": config.distance_threshold,
        "min_segment_sec": config.min_segment_sec,
        "merge_gap_sec": config.merge_gap_sec,
        "switch_penalty": config.switch_penalty,
        "detect_overlaps": config.detect_overlaps,
        "overlap_threshold": config.overlap_threshold,
        "profile_threshold": payload.profile_threshold,
        "use_guided_profiles": payload.use_guided_profiles,
    }
    _persist_job_state(job_id)
    return {"speakers": speakers_payload}


@app.post("/api/jobs/{job_id}/merge-speakers")
def merge_speakers(job_id: str, payload: MergeSpeakersRequest) -> Dict[str, Any]:
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    if payload.source_speaker_id == payload.target_speaker_id:
        raise HTTPException(status_code=400, detail="Selecciona dos hablantes distintos para fusionar.")

    speakers = state.get("speakers", [])
    src = next((s for s in speakers if s["speaker_id"] == payload.source_speaker_id), None)
    dst = next((s for s in speakers if s["speaker_id"] == payload.target_speaker_id), None)
    if not src or not dst:
        raise HTTPException(status_code=404, detail="Uno de los hablantes no existe.")

    combined = sorted(dst["segments"] + src["segments"], key=lambda seg: (float(seg["start"]), float(seg["end"])))
    merged_segs: List[Dict[str, Any]] = []
    for seg in combined:
        if not merged_segs or float(seg["start"]) > float(merged_segs[-1]["end"]) + 0.15:
            merged_segs.append(dict(seg))
        else:
            merged_segs[-1]["end"] = max(float(merged_segs[-1]["end"]), float(seg["end"]))

    w_dst = max(0.1, float(dst.get("total_speech_sec", 1.0)))
    w_src = max(0.1, float(src.get("total_speech_sec", 1.0)))

    dst["segments"] = merged_segs
    dst["total_speech_sec"] = round(sum(float(s["end"]) - float(s["start"]) for s in merged_segs), 2)
    dst["sample_clips"] = (dst.get("sample_clips", []) + src.get("sample_clips", []))[:5]

    embs_dir = JOBS_DIR / job_id / "embeddings"
    dst_emb_path = embs_dir / f"{dst['speaker_id']}.npy"
    src_emb_path = embs_dir / f"{src['speaker_id']}.npy"
    if dst_emb_path.exists() and src_emb_path.exists():
        e_dst = np.load(str(dst_emb_path))
        e_src = np.load(str(src_emb_path))
        blended = (e_dst * w_dst + e_src * w_src) / (w_dst + w_src)
        norm = float(np.linalg.norm(blended))
        if norm > 1e-8:
            blended = blended / norm
        np.save(str(dst_emb_path), blended.astype(np.float32))
        src_emb_path.unlink(missing_ok=True)

    state["speakers"] = [s for s in speakers if s["speaker_id"] != src["speaker_id"]]
    _persist_job_state(job_id)
    return {"speakers": state["speakers"]}


# ---------- Voice Profiles API ----------


def _serialize_profile(prof) -> Dict[str, Any]:
    d = prof.to_dict()
    d["icon_preview_url"] = _icon_preview_url(prof.icon_path)
    d["sample_url"] = f"/api/profiles/{prof.id}/sample" if prof.sample_clip else None
    return d


@app.get("/api/profiles")
def list_profiles() -> Dict[str, Any]:
    return {"profiles": [_serialize_profile(p) for p in profile_store.list_profiles()]}


@app.post("/api/profiles/from-speaker")
def save_profile_from_speaker(payload: SaveProfileFromSpeakerRequest) -> Dict[str, Any]:
    state = _load_job_state(payload.job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    spk = next((s for s in state.get("speakers", []) if s["speaker_id"] == payload.speaker_id), None)
    if not spk:
        raise HTTPException(status_code=404, detail="Hablante no encontrado.")

    emb_path = JOBS_DIR / payload.job_id / "embeddings" / f"{payload.speaker_id}.npy"
    if not emb_path.exists():
        raise HTTPException(status_code=400, detail="No se encontró el embedding de voz para este hablante.")
    embedding = np.load(str(emb_path))

    sample_wav: Optional[Path] = None
    clips = spk.get("sample_clips", [])
    if clips:
        candidate = JOBS_DIR / payload.job_id / "clips" / clips[0]["filename"]
        if candidate.exists():
            sample_wav = candidate

    clean_icon = payload.icon_path.strip().strip('"').strip("'")
    prof = profile_store.save_profile(
        name=payload.name.strip() or spk["name"],
        embedding=embedding,
        icon_path=clean_icon,
        sample_wav_path=sample_wav,
        profile_id=payload.profile_id,
    )

    spk["name"] = prof.name
    if clean_icon:
        spk["icon_path"] = clean_icon
        spk["icon_preview_url"] = _icon_preview_url(clean_icon)
    spk["matched_profile_id"] = prof.id
    spk["matched_profile_name"] = prof.name
    spk["match_similarity"] = 1.0
    _persist_job_state(payload.job_id)

    return {"profile": _serialize_profile(prof)}


@app.patch("/api/profiles/{profile_id}")
def update_profile(profile_id: str, payload: UpdateProfileRequest) -> Dict[str, Any]:
    clean_icon = payload.icon_path.strip().strip('"').strip("'") if payload.icon_path is not None else None
    prof = profile_store.update_metadata(profile_id, name=payload.name, icon_path=clean_icon)
    if not prof:
        raise HTTPException(status_code=404, detail="Perfil no encontrado.")
    return {"profile": _serialize_profile(prof)}


@app.delete("/api/profiles/{profile_id}")
def delete_profile(profile_id: str) -> Dict[str, bool]:
    ok = profile_store.delete_profile(profile_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Perfil no encontrado.")
    return {"deleted": True}


@app.get("/api/profiles/{profile_id}/sample")
def get_profile_sample(profile_id: str) -> FileResponse:
    prof = profile_store.get_profile(profile_id)
    if not prof or not prof.sample_clip:
        raise HTTPException(status_code=404, detail="Muestra de perfil no disponible.")
    path = PROFILES_DIR / "samples" / prof.sample_clip
    if not path.exists():
        raise HTTPException(status_code=404, detail="Archivo de muestra no encontrado.")
    return FileResponse(str(path), media_type="audio/wav")


# ---------- Premiere Pro XML Export ----------


@app.post("/api/export-xml")
def export_xml(payload: ExportXmlRequest) -> Response:
    state = _load_job_state(payload.job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")

    min_conf = float(np.clip(payload.min_confidence, 0.0, 1.0))
    tracks: List[SpeakerTrack] = []
    missing_icons: List[str] = []

    for spk in payload.speakers:
        if not spk.enabled:
            continue
        icon_str = spk.icon_path.strip().strip('"').strip("'")
        if not icon_str:
            missing_icons.append(spk.name)
            continue
        icon_file = Path(icon_str)
        if not icon_file.exists() or not icon_file.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"El archivo de ícono para '{spk.name}' no existe en disco: {icon_file}",
            )
        segs = []
        for s in spk.segments:
            st = float(s["start"])
            en = float(s["end"])
            if en <= st:
                continue
            is_manual = bool(s.get("manual", False))
            conf = float(s.get("confidence", 1.0)) if s.get("confidence") is not None else 1.0
            if not is_manual and conf < min_conf:
                continue
            segs.append(SpeechSegment(start=st, end=en))
        if segs:
            tracks.append(
                SpeakerTrack(
                    speaker_id=spk.speaker_id,
                    name=spk.name.strip() or spk.speaker_id,
                    icon_path=str(icon_file.resolve()),
                    segments=segs,
                )
            )

    if missing_icons:
        raise HTTPException(
            status_code=400,
            detail=f"Falta asignar un icono .png a: {', '.join(missing_icons)}. Asígnalo o desactiva al hablante.",
        )
    if not tracks:
        raise HTTPException(status_code=400, detail="No hay hablantes habilitados con segmentos para exportar.")

    audio_path = state.get("source_path") if payload.include_audio else None
    settings = SequenceSettings(
        name=payload.sequence_name.strip() or "AutoImageAudio_Speakers",
        width=max(16, int(payload.width)),
        height=max(16, int(payload.height)),
        fps=payload.fps,
        total_duration=state.get("duration_sec"),
        leave_v1_empty=payload.leave_v1_empty,
        audio_path=audio_path,
    )

    xml_content = generate_premiere_xml(tracks=tracks, settings=settings)

    safe_seq = _sanitize_filename(settings.name, "AutoImageAudio_Speakers")
    export_filename = f"{safe_seq}.xml"
    saved_path = EXPORTS_DIR / export_filename
    saved_path.write_text(xml_content, encoding="utf-8")

    return Response(
        content=xml_content.encode("utf-8"),
        media_type="application/xml",
        headers={
            "Content-Disposition": f'attachment; filename="{export_filename}"',
            "X-Saved-Path": str(saved_path.resolve()),
        },
    )
