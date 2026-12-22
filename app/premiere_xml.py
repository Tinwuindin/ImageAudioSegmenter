"""Adobe Premiere Pro Final Cut Pro 7 XML (xmeml v4) generator for speaker PNG overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import quote
import xml.etree.ElementTree as ET
from xml.dom import minidom

from PIL import Image


@dataclass(frozen=True)
class FramerateSpec:
    label: str
    timebase: int
    ntsc: bool
    exact_fps: float


FRAMERATE_PRESETS: dict[str, FramerateSpec] = {
    "23.976": FramerateSpec("23.976", 24, True, 24000.0 / 1001.0),
    "24": FramerateSpec("24", 24, False, 24.0),
    "25": FramerateSpec("25", 25, False, 25.0),
    "29.97": FramerateSpec("29.97", 30, True, 30000.0 / 1001.0),
    "30": FramerateSpec("30", 30, False, 30.0),
    "50": FramerateSpec("50", 50, False, 50.0),
    "59.94": FramerateSpec("59.94", 60, True, 60000.0 / 1001.0),
    "60": FramerateSpec("60", 60, False, 60.0),
}


def resolve_framerate(fps_value: str | float | int) -> FramerateSpec:
    """Resolve a user-supplied FPS string or number to a Premiere-compatible rate spec."""
    key = str(fps_value).strip()
    if key in FRAMERATE_PRESETS:
        return FRAMERATE_PRESETS[key]
    try:
        numeric = float(key)
    except ValueError as exc:
        raise ValueError(f"FPS no soportado: {fps_value}") from exc

    # Snap near standard NTSC rates
    for preset in FRAMERATE_PRESETS.values():
        if abs(numeric - preset.exact_fps) < 0.02:
            return preset

    timebase = max(1, int(round(numeric)))
    return FramerateSpec(str(timebase), timebase, False, float(timebase))


@dataclass
class SpeechSegment:
    start: float
    end: float


@dataclass
class SpeakerTrack:
    speaker_id: str
    name: str
    icon_path: str
    segments: List[SpeechSegment] = field(default_factory=list)


@dataclass
class SequenceSettings:
    name: str = "AutoImageAudio_Speakers"
    width: int = 1920
    height: int = 1080
    fps: str = "30"
    total_duration: Optional[float] = None
    leave_v1_empty: bool = True
    audio_path: Optional[str] = None


def to_premiere_pathurl(file_path: str | Path) -> str:
    """Convert an absolute filesystem path into Premiere Pro's FCP7 file://localhost/... URL."""
    resolved = Path(file_path).resolve()
    posix = resolved.as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix
    # Encode spaces, non-ASCII chars, and Windows drive colons (e.g. D: -> D%3A)
    encoded = quote(posix, safe="/")
    return f"file://localhost{encoded}"


def _read_image_dimensions(icon_path: str | Path, fallback: Tuple[int, int]) -> Tuple[int, int]:
    try:
        with Image.open(icon_path) as img:
            return int(img.width), int(img.height)
    except Exception:
        return fallback


def _append_rate(parent: ET.Element, rate: FramerateSpec) -> ET.Element:
    rate_el = ET.SubElement(parent, "rate")
    ET.SubElement(rate_el, "timebase").text = str(rate.timebase)
    ET.SubElement(rate_el, "ntsc").text = "TRUE" if rate.ntsc else "FALSE"
    return rate_el


def _seconds_to_frame(seconds: float, rate: FramerateSpec) -> int:
    return max(0, int(round(seconds * rate.exact_fps)))


def _normalize_frame_intervals(
    segments: Iterable[SpeechSegment],
    rate: FramerateSpec,
) -> List[Tuple[int, int]]:
    """Convert second-based intervals to non-overlapping, sorted integer frame intervals."""
    raw: List[Tuple[int, int]] = []
    for seg in segments:
        if seg.end <= seg.start:
            continue
        start_f = _seconds_to_frame(seg.start, rate)
        end_f = _seconds_to_frame(seg.end, rate)
        if end_f <= start_f:
            end_f = start_f + 1
        raw.append((start_f, end_f))

    if not raw:
        return []

    raw.sort(key=lambda pair: (pair[0], pair[1]))
    merged: List[Tuple[int, int]] = [raw[0]]
    for start_f, end_f in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start_f <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_f))
        else:
            merged.append((start_f, end_f))
    return merged


def generate_premiere_xml(
    tracks: List[SpeakerTrack],
    settings: SequenceSettings,
) -> str:
    """Generate an Adobe Premiere Pro compatible FCP7 XML (xmeml v4) document."""
    rate = resolve_framerate(settings.fps)

    # Compute normalized frame intervals per track and overall sequence duration
    normalized_tracks: List[Tuple[SpeakerTrack, List[Tuple[int, int]]]] = []
    max_frame = 0
    for track in tracks:
        if not track.icon_path:
            continue
        intervals = _normalize_frame_intervals(track.segments, rate)
        if not intervals:
            continue
        normalized_tracks.append((track, intervals))
        max_frame = max(max_frame, intervals[-1][1])

    if settings.total_duration is not None and settings.total_duration > 0:
        max_frame = max(max_frame, _seconds_to_frame(settings.total_duration, rate))
    if max_frame <= 0:
        max_frame = rate.timebase * 10  # fallback 10 seconds

    # Give still images a generous virtual file duration so <out> is always <= file duration
    still_file_duration = max(max_frame, rate.timebase * 3600)

    root = ET.Element("xmeml", {"version": "4"})
    sequence = ET.SubElement(root, "sequence", {"id": "sequence-1"})
    ET.SubElement(sequence, "name").text = settings.name
    ET.SubElement(sequence, "duration").text = str(max_frame)
    _append_rate(sequence, rate)

    timecode = ET.SubElement(sequence, "timecode")
    _append_rate(timecode, rate)
    ET.SubElement(timecode, "string").text = "00:00:00:00"
    ET.SubElement(timecode, "frame").text = "0"
    ET.SubElement(timecode, "displayformat").text = "NDF"

    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")

    v_format = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_format, "samplecharacteristics")
    _append_rate(v_sc, rate)
    ET.SubElement(v_sc, "width").text = str(settings.width)
    ET.SubElement(v_sc, "height").text = str(settings.height)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"

    # Keep V1 empty for the user's base footage so speakers start at V2, V3, ...
    if settings.leave_v1_empty:
        v1 = ET.SubElement(video, "track")
        ET.SubElement(v1, "enabled").text = "TRUE"
        ET.SubElement(v1, "locked").text = "FALSE"

    clip_counter = 1
    for speaker_idx, (speaker_track, intervals) in enumerate(normalized_tracks, start=1):
        track_el = ET.SubElement(video, "track")
        file_id = f"file-speaker-{speaker_idx}"
        master_clip_id = f"masterclip-speaker-{speaker_idx}"
        icon_file = Path(speaker_track.icon_path)
        icon_name = icon_file.name
        path_url = to_premiere_pathurl(icon_file)
        img_w, img_h = _read_image_dimensions(icon_file, (settings.width, settings.height))

        for seg_idx, (start_f, end_f) in enumerate(intervals):
            duration_f = end_f - start_f
            clipitem = ET.SubElement(track_el, "clipitem", {"id": f"clipitem-{clip_counter}"})
            clip_counter += 1

            ET.SubElement(clipitem, "masterclipid").text = master_clip_id
            ET.SubElement(clipitem, "name").text = f"{speaker_track.name} - {icon_name}"
            ET.SubElement(clipitem, "enabled").text = "TRUE"
            ET.SubElement(clipitem, "duration").text = str(still_file_duration)
            _append_rate(clipitem, rate)
            ET.SubElement(clipitem, "start").text = str(start_f)
            ET.SubElement(clipitem, "end").text = str(end_f)
            ET.SubElement(clipitem, "in").text = "0"
            ET.SubElement(clipitem, "out").text = str(duration_f)
            ET.SubElement(clipitem, "alphatype").text = "straight"

            if seg_idx == 0:
                file_el = ET.SubElement(clipitem, "file", {"id": file_id})
                ET.SubElement(file_el, "name").text = icon_name
                ET.SubElement(file_el, "pathurl").text = path_url
                _append_rate(file_el, rate)
                ET.SubElement(file_el, "duration").text = str(still_file_duration)

                f_media = ET.SubElement(file_el, "media")
                f_video = ET.SubElement(f_media, "video")
                ET.SubElement(f_video, "duration").text = str(still_file_duration)
                f_sc = ET.SubElement(f_video, "samplecharacteristics")
                _append_rate(f_sc, rate)
                ET.SubElement(f_sc, "width").text = str(img_w)
                ET.SubElement(f_sc, "height").text = str(img_h)
                ET.SubElement(f_sc, "anamorphic").text = "FALSE"
                ET.SubElement(f_sc, "pixelaspectratio").text = "square"
                ET.SubElement(f_sc, "fielddominance").text = "none"
            else:
                ET.SubElement(clipitem, "file", {"id": file_id})

        ET.SubElement(track_el, "enabled").text = "TRUE"
        ET.SubElement(track_el, "locked").text = "FALSE"

    # Optional audio reference track
    audio = ET.SubElement(media, "audio")
    a_format = ET.SubElement(audio, "format")
    a_sc = ET.SubElement(a_format, "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"

    if settings.audio_path:
        audio_file = Path(settings.audio_path)
        audio_url = to_premiere_pathurl(audio_file)
        a_track = ET.SubElement(audio, "track")
        a_clip = ET.SubElement(a_track, "clipitem", {"id": f"clipitem-{clip_counter}"})
        ET.SubElement(a_clip, "masterclipid").text = "masterclip-audio-1"
        ET.SubElement(a_clip, "name").text = audio_file.name
        ET.SubElement(a_clip, "enabled").text = "TRUE"
        ET.SubElement(a_clip, "duration").text = str(max_frame)
        _append_rate(a_clip, rate)
        ET.SubElement(a_clip, "start").text = "0"
        ET.SubElement(a_clip, "end").text = str(max_frame)
        ET.SubElement(a_clip, "in").text = "0"
        ET.SubElement(a_clip, "out").text = str(max_frame)

        a_file_el = ET.SubElement(a_clip, "file", {"id": "file-audio-1"})
        ET.SubElement(a_file_el, "name").text = audio_file.name
        ET.SubElement(a_file_el, "pathurl").text = audio_url
        _append_rate(a_file_el, rate)
        ET.SubElement(a_file_el, "duration").text = str(max_frame)
        af_media = ET.SubElement(a_file_el, "media")
        af_audio = ET.SubElement(af_media, "audio")
        ET.SubElement(af_audio, "channelcount").text = "2"

        ET.SubElement(a_track, "enabled").text = "TRUE"
        ET.SubElement(a_track, "locked").text = "FALSE"

    rough = ET.tostring(root, encoding="utf-8")
    parsed = minidom.parseString(rough)
    pretty_body = parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # Insert <!DOCTYPE xmeml> right after the XML declaration for Premiere Pro compatibility
    lines = pretty_body.splitlines()
    if lines and lines[0].startswith("<?xml"):
        lines.insert(1, "<!DOCTYPE xmeml>")
    return "\n".join(lines) + "\n"
