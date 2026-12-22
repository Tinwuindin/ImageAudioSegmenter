"""Audio decoding and clip extraction helpers powered by bundled imageio-ffmpeg."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf


TARGET_SR = 16000


def get_ffmpeg_path() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_to_mono_wav(input_path: str | Path, output_wav_path: str | Path, sample_rate: int = TARGET_SR) -> Tuple[np.ndarray, int, float]:
    """Decode any audio or video file into a mono float32 WAV at sample_rate Hz."""
    src = Path(input_path)
    dst = Path(output_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()[-8:]
        raise RuntimeError(f"Error al decodificar el archivo con ffmpeg: {' | '.join(err)}")

    audio, sr = sf.read(str(dst), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = float(len(audio)) / float(sr) if sr > 0 else 0.0
    return audio.astype(np.float32), int(sr), duration


def export_playback_audio(input_path: str | Path, output_mp3_path: str | Path) -> Path:
    """Create a lightweight browser-playable MP3 preview from any audio or video source."""
    src = Path(input_path)
    dst = Path(output_mp3_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-b:a",
        "128k",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Fallback: copy/convert to WAV if mp3 encoder is unavailable in the build
        wav_dst = dst.with_suffix(".wav")
        decode_to_mono_wav(src, wav_dst, sample_rate=22050)
        return wav_dst
    return dst


def save_audio_clip(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
    pad_sec: float = 0.08,
    max_duration_sec: float = 4.5,
) -> Path:
    """Save a short WAV snippet from an in-memory waveform for browser previewing."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    clipped_end = min(end_sec, start_sec + max_duration_sec)
    s_idx = max(0, int((start_sec - pad_sec) * sample_rate))
    e_idx = min(len(audio), int((clipped_end + pad_sec) * sample_rate))
    if e_idx <= s_idx:
        e_idx = min(len(audio), s_idx + int(0.5 * sample_rate))

    snippet = audio[s_idx:e_idx]
    sf.write(str(dst), snippet, sample_rate, subtype="PCM_16")
    return dst
