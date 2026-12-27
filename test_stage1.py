"""Stage 1 tests: startup cleanup, transcription, chunking, Range video, 1080x1920 export, Done lifecycle."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import build_transcript_chunks
from app.main import create_app
from app.media import probe_video
from app.models import TranscriptSegment


def _make_speech_video(out_path: Path) -> Path:
    """Create a 1280x720 ~35s video with real spoken English audio via espeak-ng + ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out_path.with_suffix(".wav")
    speech_text = (
        "Here is the single biggest mistake creators make when turning long videos into shorts. "
        "They bury the best insight three minutes deep after a boring intro. "
        "Instead, open immediately with the punchline, um, or the surprising statistic. "
        "Pause for a beat so the audience leans in. "
        "Now let me tell you a funny story about how we accidentally deleted our entire database on launch day! "
        "Everyone in the room went completely silent, and then we burst out laughing because the backup actually worked. "
        "The lesson is simple: test your recovery plan before you ever ship to real users. "
        "That habit alone will save your team hours of panic and sleepless nights. "
        "And finally, always end every clip on a complete, memorable thought so viewers feel rewarded."
    )
    subprocess.run(
        ["espeak-ng", "-s", "150", "-w", str(wav_path), speech_text],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30",
            "-i",
            str(wav_path),
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    wav_path.unlink(missing_ok=True)
    return out_path


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        llm_model="mock-local",
        llm_api_key="",
        llm_base_url="",
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        default_min_clip_sec=12,
        default_max_clip_sec=30,
        default_clip_count=5,
        chunk_max_chars=500,
        chunk_overlap_sec=5,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("ready", "error"):
            return data
        time.sleep(0.5)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_long_transcript_chunking_with_overlap():
    segs = [
        TranscriptSegment(id=i, start=i * 10.0, end=i * 10.0 + 9.5, text=("word " * 18).strip())
        for i in range(15)
    ]
    chunks = build_transcript_chunks(segs, max_chars=450, overlap_sec=20)
    assert len(chunks) >= 3
    # Verify overlap between adjacent chunks
    for a, b in zip(chunks, chunks[1:]):
        a_ids = {s.id for s in a}
        b_ids = {s.id for s in b}
        assert a_ids & b_ids, "Expected overlapping segments between consecutive chunks"


def test_stage1_end_to_end_local_and_upload(tmp_path: Path):
    settings = _make_settings(tmp_path)
    # Plant leftover file inside temp_dir to verify startup cleanup
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    leftover = settings.temp_dir / "stale-video.mp4"
    leftover.write_bytes(b"leftover")

    # Create a real local source video OUTSIDE temp_dir
    local_video = _make_speech_video(tmp_path / "user_videos" / "sample.mp4")
    original_size = local_video.stat().st_size

    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Startup cleared leftover temp files, kept local user video
        assert not leftover.exists()
        assert local_video.exists()

        # 2. Config endpoint exposes non-secret status
        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        assert cfg.json()["llm_configured"] is True

        # 3. Start local_path job
        r = client.post(
            "/api/jobs/local-path",
            json={"file_path": str(local_video), "min_clip_sec": 12, "max_clip_sec": 30},
        )
        assert r.status_code == 200
        job_id = r.json()["id"]

        job = _wait_for_job(client, job_id)
        assert job["status"] == "ready", f"Job failed: {job.get('error')}"
        assert job["language"] == "en"
        assert len(job["clips"]) >= 1
        assert len(job["clips"][0]["words"]) >= 3

        # 4. HTTP Range streaming returns 206 Partial Content
        rv = client.get(f"/api/jobs/{job_id}/video", headers={"Range": "bytes=0-1023"})
        assert rv.status_code == 206
        assert len(rv.content) == 1024

        # 5. Trim and discard clips
        clip0 = job["clips"][0]
        new_start = round(clip0["start"] + 0.5, 2)
        new_end = round(min(job["video_info"]["duration"], new_start + 12.0), 2)
        patch = client.patch(
            f"/api/jobs/{job_id}/clips/{clip0['id']}",
            json={"start": new_start, "end": new_end, "title": "Stage 1 Test Clip"},
        )
        assert patch.status_code == 200
        assert patch.json()["title"] == "Stage 1 Test Clip"

        # 6. Export 1080x1920 center-cropped MP4
        exp = client.post(f"/api/jobs/{job_id}/clips/{clip0['id']}/export", json={})
        assert exp.status_code == 200, exp.text
        rec = exp.json()
        assert rec["width"] == 1080
        assert rec["height"] == 1920
        exported_path = settings.export_dir / rec["filename"]
        assert exported_path.exists()
        probed = probe_video(exported_path)
        assert (probed.width, probed.height) == (1080, 1920)
        assert probed.has_audio is True

        # 7. Done deletes temp audio but NEVER deletes local_path source video
        audio_path = Path(job["audio_path"])
        assert audio_path.exists()
        done = client.post(f"/api/jobs/{job_id}/done")
        assert done.status_code == 200
        assert done.json()["local_source_preserved"] is True
        assert not audio_path.exists()
        assert local_video.exists() and local_video.stat().st_size == original_size
        assert exported_path.exists()

        # 8. Upload job deletes temp copy on Done while original stays intact
        with local_video.open("rb") as fh:
            up = client.post(
                "/api/jobs/upload",
                files={"file": ("uploaded_copy.mp4", fh, "video/mp4")},
                data={"min_clip_sec": "12", "max_clip_sec": "30"},
            )
        assert up.status_code == 200
        up_job = _wait_for_job(client, up.json()["id"])
        assert up_job["status"] == "ready"
        up_temp_video = Path(up_job["video_path"])
        assert up_temp_video.exists()
        done_up = client.post(f"/api/jobs/{up_job['id']}/done")
        assert done_up.status_code == 200
        assert not up_temp_video.exists()
        assert local_video.exists()
