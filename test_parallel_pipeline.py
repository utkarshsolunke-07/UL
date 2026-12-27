"""Tests for parallel multi-resource pipeline: silence-aware chunking, concurrent Whisper, parallel LLM, task board, and cancel."""

from __future__ import annotations

import subprocess
import threading
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app import llm
from app.config import Settings
from app.main import create_app
from app.models import TranscriptSegment
from app.transcribe import split_audio_at_silences, transcribe_audio


def _settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        llm_provider="mock",
        llm_model="mock-local",
        llm_api_key="",
        llm_base_url="",
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        whisper_beam_size=1,
        whisper_cpu_threads=4,
        whisper_workers=2,
        whisper_chunk_sec=60,
        download_concurrency=8,
        llm_concurrency=4,
        max_download_height=1080,
        export_preset="veryfast",
        default_min_clip_sec=10,
        default_max_clip_sec=25,
        default_clip_count=5,
        chunk_max_chars=400,
        chunk_overlap_sec=5,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )
    base.update(overrides)
    return Settings(**base)


def test_split_audio_at_silences_prefers_quiet_gap():
    sr = 16000
    # 130 seconds of loud tone with a deliberate 1s silence at t=62.0..63.0
    audio = 0.25 * np.sin(2 * np.pi * 300 * np.linspace(0, 130, sr * 130, endpoint=False)).astype(np.float32)
    audio[62 * sr : 63 * sr] = 0.0
    chunks = split_audio_at_silences(audio, sr, target_chunk_sec=60, search_window_sec=6.0)
    assert len(chunks) == 2
    assert 61.9 <= chunks[0][1] <= 63.1
    assert abs(chunks[1][0] - chunks[0][1]) < 0.01


def test_parallel_chunk_transcription_merges_chronologically(tmp_path: Path):
    sr = 16000
    s1 = tmp_path / "p1.wav"
    subprocess.run(
        [
            "espeak-ng", "-s", "145", "-w", str(s1),
            "This is the opening section testing parallel audio chunk transcription across CPU workers.",
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(s1), "rb") as wf:
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if wf.getframerate() != sr:
            x_old = np.linspace(0, 1, len(raw))
            x_new = np.linspace(0, 1, int(len(raw) * sr / wf.getframerate()))
            raw = np.interp(x_new, x_old, raw).astype(np.float32)

    # Repeat speech separated by silence to build ~75s audio (> 60s threshold)
    gap = np.zeros(sr * 10, dtype=np.float32)
    combined = np.concatenate([raw, gap, raw, gap, raw, gap, raw])
    wav_path = tmp_path / "long.wav"
    pcm = np.clip(combined * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    settings = _settings(tmp_path, whisper_chunk_sec=35, whisper_workers=2)
    t0 = time.monotonic()
    segs, lang, _ = transcribe_audio(wav_path, len(combined) / sr, settings)
    elapsed = time.monotonic() - t0
    assert lang == "en"
    assert len(segs) >= 4
    assert segs[-1].end > 45.0
    for a, b in zip(segs, segs[1:]):
        assert a.start <= b.start
    print(f"Parallel 2-worker transcription of {len(combined)/sr:.1f}s finished in {elapsed:.2f}s")


def test_parallel_llm_chunks_execute_concurrently(tmp_path: Path):
    settings = _settings(tmp_path, chunk_max_chars=260, llm_concurrency=4)
    segs = [
        TranscriptSegment(id=i, start=i * 15.0, end=i * 15.0 + 14.0, text=("testing parallel chunk work " * 5).strip())
        for i in range(12)
    ]
    active = [0]
    peak = [0]
    lock = threading.Lock()

    def slow_mock(_sys: str, user_prompt: str, _settings: Settings) -> str:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.15)
        with lock:
            active[0] -= 1
        return llm._mock_llm_response(_sys, user_prompt)

    with patch.object(llm, "_call_llm_text", side_effect=slow_mock):
        clips = llm.pick_clips(segments=segs, duration=180.0, settings=settings, min_clip_sec=10, max_clip_sec=25)

    assert len(clips) >= 1
    assert peak[0] >= 2, f"Expected parallel LLM chunk calls, saw peak concurrency {peak[0]}"


def test_worker_board_and_cancel_endpoint(tmp_path: Path):
    settings = _settings(tmp_path)
    video_path = tmp_path / "sample.mp4"
    wav_path = tmp_path / "sample.wav"
    subprocess.run(["espeak-ng", "-s", "150", "-w", str(wav_path), "Testing the live parallel worker board and cancel endpoint."], check=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24",
            "-i", str(wav_path), "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", "-c:a", "aac", str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    app = create_app(settings)
    with TestClient(app) as client:
        r = client.post("/api/jobs/local-path", json={"file_path": str(video_path), "mode": "clips"})
        assert r.status_code == 200
        job_id = r.json()["id"]

        cfg = client.get("/api/config").json()
        assert cfg["cpu_count"] >= 1
        assert cfg["whisper_workers"] >= 1

        deadline = time.time() + 90.0
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("ready", "error"):
                break
            time.sleep(0.3)

        assert job["status"] == "ready", job.get("error")
        assert set(job["tasks"].keys()) == {"video_download", "audio_prep", "transcription", "audio_signals", "clip_picking"}
        assert job["tasks"]["audio_prep"]["status"] == "done"
        assert job["tasks"]["transcription"]["status"] == "done"
        assert job["tasks"]["audio_signals"]["status"] == "done"
        assert job["tasks"]["clip_picking"]["status"] == "done"

        cancel = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "cancelled"
        assert video_path.exists()
