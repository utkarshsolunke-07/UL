"""Tests for Captions-only mode: skips LLM & audio analysis, keeps original length & aspect ratio."""

from __future__ import annotations

import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.captions import build_ass_subtitles
from app.config import Settings
from app.main import create_app
from app.media import extract_preview_frame, probe_video
from app.models import CaptionStyleConfig, WatermarkConfig, WordTimestamp

ARTIFACT_SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "24598e7b-9ff5-42ad-bc3d-994e92aac340/scratch"
)


def _make_landscape_video_with_silence(out_path: Path) -> Path:
    """Create a 1280x720 landscape video with speech AND a 1.8s silence gap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    s1 = out_path.parent / "co1.wav"
    s2 = out_path.parent / "co2.wav"
    combined = out_path.parent / "co_full.wav"

    subprocess.run(
        ["espeak-ng", "-s", "145", "-w", str(s1), "Captioning the entire landscape video without any cropping."],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["espeak-ng", "-s", "145", "-w", str(s2), "Every second and the original aspect ratio remain intact."],
        check=True,
        capture_output=True,
    )

    def read_s(p: Path) -> np.ndarray:
        with wave.open(str(p), "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getframerate() != sr:
                x_old = np.linspace(0, 1, len(raw))
                x_new = np.linspace(0, 1, int(len(raw) * sr / wf.getframerate()))
                raw = np.interp(x_new, x_old, raw).astype(np.float32)
            return raw

    silence = np.zeros(int(sr * 1.8), dtype=np.float32)
    full = np.concatenate([read_s(s1), silence, read_s(s2)])
    pcm = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(combined), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-i", str(combined),
            "-shortest",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    for p in (s1, s2, combined):
        p.unlink(missing_ok=True)
    return out_path


def _settings_without_llm(tmp_path: Path) -> Settings:
    """Explicitly leave LLM unconfigured to prove Captions-only skips clip picking."""
    return Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_api_key="",
        llm_base_url="",
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        default_min_clip_sec=20,
        default_max_clip_sec=60,
        default_clip_count=5,
        chunk_max_chars=5000,
        chunk_overlap_sec=10,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )


def test_ass_scales_for_original_aspect_ratio():
    words = [WordTimestamp(word="Wide", start=0.2, end=0.7), WordTimestamp(word="video", start=0.75, end=1.2)]
    cfg = CaptionStyleConfig(style="highlight", font_size=68, margin_v=220)
    wm = WatermarkConfig(enabled=True, text="@orig", position="top-right")

    ass_vert = build_ass_subtitles(words=words, duration=2.0, style_cfg=cfg, watermark=wm, play_res_x=1080, play_res_y=1920)
    assert "PlayResX: 1080" in ass_vert
    assert "PlayResY: 1920" in ass_vert
    assert ",68," in ass_vert

    ass_720p = build_ass_subtitles(words=words, duration=2.0, style_cfg=cfg, watermark=wm, play_res_x=1280, play_res_y=720)
    assert "PlayResX: 1280" in ass_720p
    assert "PlayResY: 720" in ass_720p
    assert ",45," in ass_720p  # 68 * (720 / 1080) = 45.3 -> 45

    ass_1080p_land = build_ass_subtitles(words=words, duration=2.0, style_cfg=cfg, watermark=wm, play_res_x=1920, play_res_y=1080)
    assert "PlayResX: 1920" in ass_1080p_land
    assert "PlayResY: 1080" in ass_1080p_land
    assert ",68," in ass_1080p_land  # min(1920, 1080)/1080 = 1.0


def test_captions_only_end_to_end_no_llm_key(tmp_path: Path):
    settings = _settings_without_llm(tmp_path)
    assert settings.llm_configured is False

    video_path = _make_landscape_video_with_silence(tmp_path / "landscape.mp4")
    src_info = probe_video(video_path)
    assert (src_info.width, src_info.height) == (1280, 720)

    app = create_app(settings)
    with TestClient(app) as client:
        r = client.post(
            "/api/jobs/local-path",
            json={"file_path": str(video_path), "mode": "captions_only"},
        )
        assert r.status_code == 200
        job_id = r.json()["id"]
        assert r.json()["mode"] == "captions_only"

        deadline = time.time() + 120.0
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("ready", "error"):
                break
            time.sleep(0.5)

        assert job["status"] == "ready", f"Captions-only failed: {job.get('error')}"
        assert job["audio_analysis"] is None
        assert len(job["clips"]) == 1
        full_clip = job["clips"][0]
        assert full_clip["start"] == 0.0
        assert abs(full_clip["end"] - src_info.duration) < 0.05
        assert len(full_clip["words"]) >= 4

        # Re-picking must be rejected
        rep = client.post(f"/api/jobs/{job_id}/repick", json={"user_request": "funny"})
        assert rep.status_code == 400

        # ASS preview uses original 1280x720 resolution
        ass_prev = client.post(
            f"/api/jobs/{job_id}/clips/{full_clip['id']}/ass-preview",
            json={"burn_captions": True},
        )
        assert ass_prev.status_code == 200
        assert "PlayResX: 1280" in ass_prev.json()["ass"]
        assert "PlayResY: 720" in ass_prev.json()["ass"]

        # Export ignores trim/cut requests and keeps full original length + 1280x720 aspect
        exp = client.post(
            f"/api/jobs/{job_id}/clips/{full_clip['id']}/export",
            json={
                "start": 2.5,
                "end": 5.5,
                "burn_captions": True,
                "cuts": {"remove_silences": True, "min_silence_sec": 0.5, "remove_fillers": True},
                "watermark": {"enabled": True, "text": "@fullvid", "position": "top-right", "opacity": 0.8},
            },
        )
        assert exp.status_code == 200, exp.text
        rec = exp.json()
        assert rec["mode"] == "captions_only"
        assert rec["has_captions"] is True
        assert rec["cuts_applied"] is False
        assert rec["removed_sec"] == 0.0
        assert (rec["width"], rec["height"]) == (1280, 720)

        out_path = settings.export_dir / rec["filename"]
        out_info = probe_video(out_path)
        assert (out_info.width, out_info.height) == (1280, 720)
        assert abs(out_info.duration - src_info.duration) < 0.25
        assert out_info.has_audio is True

        # Must NOT pollute clip-picking taste history
        assert client.get("/api/history").json() == []

        # Extract frame for visual inspection
        ARTIFACT_SCRATCH.mkdir(parents=True, exist_ok=True)
        frame_ts = max(0.3, full_clip["words"][0]["start"] + 0.2)
        extract_preview_frame(out_path, frame_ts, ARTIFACT_SCRATCH / "captions_only_1280x720.jpg")
        assert (ARTIFACT_SCRATCH / "captions_only_1280x720.jpg").stat().st_size > 5000
