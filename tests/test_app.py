"""Automated tests for AutoImageAudio (Premiere XML, voice profiles, diarizer, FastAPI API)."""

from __future__ import annotations

from pathlib import Path
import time
import xml.etree.ElementTree as ET

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import soundfile as sf

from app.diarizer import DiarizationConfig, LocalSpeakerDiarizer
from app.premiere_xml import (
    SequenceSettings,
    SpeakerTrack,
    SpeechSegment,
    generate_premiere_xml,
    resolve_framerate,
    to_premiere_pathurl,
)
from app.profiles import VoiceProfileStore
from app.server import EXPORTS_DIR, ICONS_DIR, JOBS_DIR, app


def _make_png(path: Path, size=(256, 256), color=(255, 80, 80, 255)) -> Path:
    img = Image.new("RGBA", size, color)
    img.save(path, format="PNG")
    return path


def test_premiere_xml_structure_and_tracks(tmp_path: Path) -> None:
    icon_a = _make_png(tmp_path / "juan icon.png", size=(300, 300), color=(255, 0, 0, 255))
    icon_b = _make_png(tmp_path / "maria.png", size=(400, 200), color=(0, 255, 0, 255))

    tracks = [
        SpeakerTrack(
            speaker_id="SPEAKER_01",
            name="Juan",
            icon_path=str(icon_a),
            segments=[
                SpeechSegment(0.5, 2.0),
                SpeechSegment(4.0, 6.5),
            ],
        ),
        SpeakerTrack(
            speaker_id="SPEAKER_02",
            name="María",
            icon_path=str(icon_b),
            segments=[
                SpeechSegment(1.5, 4.2),  # overlaps Juan -> separate video track
            ],
        ),
    ]
    settings = SequenceSettings(
        name="Podcast Ep 1",
        width=1920,
        height=1080,
        fps="29.97",
        total_duration=8.0,
        leave_v1_empty=True,
    )

    xml_str = generate_premiere_xml(tracks, settings)
    assert xml_str.startswith('<?xml version="1.0" encoding="utf-8"?>')
    assert "<!DOCTYPE xmeml>" in xml_str

    root = ET.fromstring(xml_str)
    assert root.tag == "xmeml"
    assert root.attrib["version"] == "4"

    seq = root.find("sequence")
    assert seq is not None
    assert seq.findtext("name") == "Podcast Ep 1"
    assert seq.findtext("rate/timebase") == "30"
    assert seq.findtext("rate/ntsc") == "TRUE"

    v_tracks = seq.findall("media/video/track")
    # V1 empty + V2 Juan + V3 María
    assert len(v_tracks) == 3
    assert len(v_tracks[0].findall("clipitem")) == 0

    juan_clips = v_tracks[1].findall("clipitem")
    assert len(juan_clips) == 2
    # First clip embeds full <file>, second references <file id="..."/>
    first_file = juan_clips[0].find("file")
    second_file = juan_clips[1].find("file")
    assert first_file is not None and first_file.find("pathurl") is not None
    assert "%20" in (first_file.findtext("pathurl") or "")
    assert first_file.findtext("media/video/samplecharacteristics/width") == "300"
    assert second_file is not None and second_file.find("pathurl") is None
    assert first_file.attrib["id"] == second_file.attrib["id"]
    assert juan_clips[0].findtext("alphatype") == "straight"

    maria_clips = v_tracks[2].findall("clipitem")
    assert len(maria_clips) == 1
    maria_file = maria_clips[0].find("file")
    assert maria_file is not None
    assert maria_file.findtext("media/video/samplecharacteristics/width") == "400"
    assert maria_file.findtext("media/video/samplecharacteristics/height") == "200"


def test_premiere_framerate_and_pathurl(tmp_path: Path) -> None:
    assert resolve_framerate("23.976").timebase == 24
    assert resolve_framerate("23.976").ntsc is True
    assert resolve_framerate("60").timebase == 60
    assert resolve_framerate("60").ntsc is False

    f = tmp_path / "icono test.png"
    f.write_bytes(b"png")
    url = to_premiere_pathurl(f)
    assert url.startswith("file://localhost/")
    assert "%20" in url


def test_voice_profile_store_matching(tmp_path: Path) -> None:
    store = VoiceProfileStore(tmp_path / "profiles")

    v1 = np.zeros(16, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(16, dtype=np.float32)
    v2[1] = 1.0

    p1 = store.save_profile("Ana", v1, icon_path="D:/icons/ana.png")
    p2 = store.save_profile("Luis", v2, icon_path="D:/icons/luis.png")

    assert len(store.list_profiles()) == 2

    # Slightly perturbed queries should match cleanly 1-to-1
    q_ana = np.zeros(16, dtype=np.float32)
    q_ana[0] = 0.98
    q_ana[2] = 0.15
    q_luis = np.zeros(16, dtype=np.float32)
    q_luis[1] = 0.99
    q_luis[3] = 0.10

    matches = store.match_speakers({"SPEAKER_01": q_luis, "SPEAKER_02": q_ana}, threshold=0.80)
    assert matches["SPEAKER_01"][0].id == p2.id
    assert matches["SPEAKER_02"][0].id == p1.id

    # Update profile metadata and delete
    updated = store.update_metadata(p1.id, name="Ana Maria")
    assert updated is not None and updated.name == "Ana Maria"
    assert store.delete_profile(p2.id) is True
    assert len(store.list_profiles()) == 1


def test_fastapi_system_icon_and_export_flow(tmp_path: Path) -> None:
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "AutoImageAudio" in res.text

    sys_res = client.get("/api/system")
    assert sys_res.status_code == 200
    sys_data = sys_res.json()
    assert "device_info" in sys_data
    assert "30" in sys_data["fps_presets"]

    # Upload an icon PNG
    icon_file = _make_png(tmp_path / "host.png", size=(128, 128))
    with icon_file.open("rb") as f:
        up_res = client.post("/api/icons/upload", files={"file": ("host.png", f, "image/png")})
    assert up_res.status_code == 200
    up_data = up_res.json()
    assert up_data["width"] == 128
    assert Path(up_data["icon_path"]).exists()

    # Preview uploaded icon
    prev_res = client.get(up_data["preview_url"])
    assert prev_res.status_code == 200

    # Create a quick silent WAV so analyze runs cleanly end-to-end (returns 0 speakers quickly)
    wav_path = tmp_path / "short_silence.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

    an_res = client.post(
        "/api/analyze",
        data={"local_path": str(wav_path), "match_profiles": "false"},
    )
    assert an_res.status_code == 200
    job_id = an_res.json()["job_id"]

    # Wait for background job to finish
    job_data = {}
    for _ in range(60):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.25)

    assert job_data.get("status") == "done", job_data

    # Test exporting XML using custom speaker payload for that job
    exp_res = client.post(
        "/api/export-xml",
        json={
            "job_id": job_id,
            "sequence_name": "TestSeq",
            "width": 1920,
            "height": 1080,
            "fps": "30",
            "leave_v1_empty": True,
            "include_audio": False,
            "speakers": [
                {
                    "speaker_id": "SPEAKER_01",
                    "name": "Host",
                    "icon_path": up_data["icon_path"],
                    "enabled": True,
                    "segments": [{"start": 0.1, "end": 0.9}],
                }
            ],
        },
    )
    assert exp_res.status_code == 200
    assert "<!DOCTYPE xmeml>" in exp_res.text
    assert "Host - " in exp_res.text

    # Clean up test artifacts created inside workspace data/
    import shutil
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    Path(up_data["icon_path"]).unlink(missing_ok=True)
    (EXPORTS_DIR / "TestSeq.xml").unlink(missing_ok=True)


def test_gpu_wavlm_embeddings_and_clustering(tmp_path: Path) -> None:
    """Verify WavLM X-Vector inference on GPU/CPU, clustering, and timeline reconstruction."""
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # Two spectrally distinct formant-like harmonic voices
    voice_a = (
        0.35 * np.sin(2 * np.pi * 120 * t)
        + 0.25 * np.sin(2 * np.pi * 240 * t)
        + 0.15 * np.sin(2 * np.pi * 480 * t)
    ) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    voice_b = (
        0.35 * np.sin(2 * np.pi * 270 * t)
        + 0.25 * np.sin(2 * np.pi * 810 * t)
        + 0.15 * np.sin(2 * np.pi * 1620 * t)
    ) * (0.6 + 0.4 * np.sin(2 * np.pi * 6 * t))
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)

    audio = np.concatenate([voice_a, silence, voice_b, silence, voice_a]).astype(np.float32)
    diarizer = LocalSpeakerDiarizer()
    diarizer._ensure_models_loaded()

    regions = [(0.0, 2.0), (2.5, 4.5), (5.0, 7.0)]
    windows = diarizer._build_windows(regions, window_sec=1.5, hop_sec=0.5)
    embs = diarizer._extract_embeddings(audio, sr, windows, batch_size=8)

    assert embs.shape[0] == len(windows)
    assert embs.shape[1] == 512
    # Verify unit L2 norms
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    cfg = DiarizationConfig(num_speakers=2, min_segment_sec=0.2, merge_gap_sec=0.3, switch_penalty=0.08)
    labels = diarizer._cluster_embeddings(embs, cfg, windows=windows)
    assert len(np.unique(labels)) == 2

    segs, centroids = diarizer._reconstruct_segments(
        regions=regions,
        windows=windows,
        embeddings=embs,
        labels=labels,
        duration_sec=7.0,
        config=cfg,
    )
    assert len(segs) == 2
    assert len(centroids) == 2
    assert all(len(v) >= 1 for v in segs.values())
    # Every segment must carry a calibrated confidence score in [0, 1]
    for spk_segs in segs.values():
        for seg in spk_segs:
            assert 0.0 <= float(seg["confidence"]) <= 1.0

    # Verify recalibration preserves manually pinned segments
    pinned = {
        0: [{"start": 0.0, "end": 2.0, "manual": True}, {"start": 5.0, "end": 7.0, "manual": False}],
        1: [{"start": 2.5, "end": 4.5, "manual": True}],
    }
    recal_segs, recal_cents = diarizer.recalibrate_from_segments(
        regions=regions,
        windows=windows,
        embeddings=embs,
        duration_sec=7.0,
        speaker_segments=pinned,
        config=cfg,
    )
    assert len(recal_cents) == 2
    assert any(s.get("manual") and abs(float(s["start"]) - 0.0) < 1e-3 for s in recal_segs[0])
    assert any(s.get("manual") and abs(float(s["start"]) - 2.5) < 1e-3 for s in recal_segs[1])
    diarizer.release_gpu_memory()


def test_export_xml_min_confidence_filtering(tmp_path: Path) -> None:
    client = TestClient(app)
    icon_file = _make_png(tmp_path / "spk.png", size=(100, 100))
    wav_path = tmp_path / "silence_conf.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

    an_res = client.post("/api/analyze", data={"local_path": str(wav_path), "match_profiles": "false"})
    job_id = an_res.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.2)

    exp_res = client.post(
        "/api/export-xml",
        json={
            "job_id": job_id,
            "sequence_name": "ConfFilterTest",
            "width": 1920,
            "height": 1080,
            "fps": "30",
            "min_confidence": 0.70,
            "speakers": [
                {
                    "speaker_id": "SPEAKER_01",
                    "name": "P1",
                    "icon_path": str(icon_file),
                    "enabled": True,
                    "segments": [
                        {"start": 0.0, "end": 1.0, "confidence": 0.92, "manual": False},  # kept
                        {"start": 2.0, "end": 3.0, "confidence": 0.45, "manual": False},  # filtered out
                        {"start": 4.0, "end": 5.0, "confidence": 0.40, "manual": True},   # manual -> kept
                    ],
                }
            ],
        },
    )
    assert exp_res.status_code == 200
    root = ET.fromstring(exp_res.text)
    v_tracks = root.findall("sequence/media/video/track")
    clips = v_tracks[1].findall("clipitem")
    assert len(clips) == 2

    import shutil
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    (EXPORTS_DIR / "ConfFilterTest.xml").unlink(missing_ok=True)


def test_multi_speaker_3way_simultaneous_overlap_and_xml(tmp_path: Path) -> None:
    """Verify NNLS overlap detection activates 2 and 3+ simultaneous speakers without false overlaps."""
    diarizer = LocalSpeakerDiarizer()

    # 3 distinct unit-norm speaker centroids in 512-dim space (realistic ~0.45 inter-speaker baseline)
    rng = np.random.default_rng(42)
    base = rng.normal(size=512).astype(np.float32)
    base /= np.linalg.norm(base)
    c_list = []
    for k in range(3):
        orth = rng.normal(size=512).astype(np.float32)
        orth -= np.dot(orth, base) * base
        for prev in c_list:
            orth -= np.dot(orth, prev) * prev
        orth /= np.linalg.norm(orth)
        vec = 0.45 * base + np.sqrt(1.0 - 0.45**2) * orth
        vec /= np.linalg.norm(vec)
        c_list.append(vec.astype(np.float32))

    c0, c1, c2 = c_list
    mix_3way = c0 + c1 + c2
    mix_3way /= np.linalg.norm(mix_3way)

    regions = [(0.0, 1.5), (1.6, 3.1), (3.2, 4.7), (5.0, 7.0)]
    windows = [
        (0.0, 0.75), (0.75, 1.5),
        (1.6, 2.35), (2.35, 3.1),
        (3.2, 3.95), (3.95, 4.7),
        (5.0, 5.6), (5.4, 6.0), (5.8, 6.4), (6.2, 7.0),
    ]
    embeddings = np.vstack([c0, c0, c1, c1, c2, c2, mix_3way, mix_3way, mix_3way, mix_3way])

    cfg = DiarizationConfig(
        num_speakers=3,
        detect_overlaps=True,
        overlap_threshold=0.22,
        min_segment_sec=0.20,
        merge_gap_sec=0.25,
        switch_penalty=0.06,
    )
    segs, _ = diarizer._reconstruct_segments(
        regions=regions,
        windows=windows,
        embeddings=embeddings,
        labels=np.array([0, 0, 1, 1, 2, 2, 0, 0, 0, 0]),
        duration_sec=7.0,
        config=cfg,
        fixed_centroids={0: c0, 1: c1, 2: c2},
        overlap_windows=windows,
        overlap_embeddings=embeddings,
    )

    # Pure solo turns must NOT have false overlaps
    assert not any(float(s["start"]) < 1.5 and float(s["end"]) > 0.1 for s in segs[1])
    assert not any(float(s["start"]) < 1.5 and float(s["end"]) > 0.1 for s in segs[2])

    # All 3 speakers must be active simultaneously during 5.0..7.0s
    for cid in (0, 1, 2):
        ov_segs = [s for s in segs[cid] if float(s["start"]) <= 5.3 and float(s["end"]) >= 6.7]
        assert len(ov_segs) == 1, f"Speaker {cid} missing simultaneous segment: {segs[cid]}"
        assert ov_segs[0]["overlap"] is True

    # Export simultaneous 3-speaker XML to verify V2, V3, V4 overlap cleanly on timeline
    icons = [_make_png(tmp_path / f"p{i}.png") for i in range(3)]
    tracks = [
        SpeakerTrack(
            speaker_id=f"SPEAKER_0{i+1}",
            name=f"Persona {i+1}",
            icon_path=str(icons[i]),
            segments=[SpeechSegment(float(s["start"]), float(s["end"])) for s in segs[i]],
        )
        for i in range(3)
    ]
    xml_str = generate_premiere_xml(tracks, SequenceSettings(name="ThreeWay", fps="30", leave_v1_empty=True))
    root = ET.fromstring(xml_str)
    v_tracks = root.findall("sequence/media/video/track")
    assert len(v_tracks) == 4  # V1 empty + V2 + V3 + V4
    for t_idx in (1, 2, 3):
        clips = v_tracks[t_idx].findall("clipitem")
        has_overlap_clip = any(int(c.findtext("start")) <= 160 and int(c.findtext("end")) >= 200 for c in clips)
        assert has_overlap_clip


def test_frontend_html_js_dom_ids_match() -> None:
    import re

    root_dir = Path(__file__).resolve().parent.parent
    html = (root_dir / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root_dir / "app" / "static" / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    refs = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert refs.issubset(ids), f"Missing DOM IDs in index.html: {refs - ids}"


def test_release_gpu_memory_endpoint() -> None:
    client = TestClient(app)
    res = client.post("/api/gpu/release")
    assert res.status_code == 200
    data = res.json()
    assert "device_info" in data
    assert data["device_info"]["model_loaded"] is False
    assert data["device_info"]["vram_allocated_mb"] <= 20.0
    assert data["device_info"]["vram_reserved_mb"] <= 32.0

