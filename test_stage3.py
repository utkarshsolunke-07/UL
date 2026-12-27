"""Stage 3 tests: audio signals, laughter/raised-voice detection, silence/filler cuts, timestamp remapping, feedback learning, and repick."""

from __future__ import annotations

import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.audio_signals import (
    analyze_audio_signals,
    compute_keep_segments,
    flag_filler_words,
    remap_words_to_kept_segments,
)
from app.config import Settings
from app.llm import _format_feedback_block
from app.main import create_app
from app.media import probe_video
from app.models import CutConfig, HistoryEntry, WordTimestamp


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_video_with_pauses(out_path: Path) -> Path:
    """Build a 1280x720 video with speech, deliberate 1.6s silences, and louder speech."""
    sr = 16000
    seg1 = out_path.parent / "s1.wav"
    seg2 = out_path.parent / "s2.wav"
    seg3 = out_path.parent / "s3.wav"
    combined = out_path.parent / "combined.wav"

    subprocess.run(["espeak-ng", "-s", "150", "-a", "90", "-w", str(seg1), "Here is a funny story about launching our app on Friday."], check=True)
    subprocess.run(["espeak-ng", "-s", "150", "-a", "190", "-w", str(seg2), "Suddenly everything crashed and everyone laughed out loud!"], check=True)
    subprocess.run(["espeak-ng", "-s", "150", "-a", "90", "-w", str(seg3), "Thankfully the backup worked and we saved the entire release."], check=True)

    # Concatenate with 1.8s silence gaps between sentences
    def read_s(p: Path) -> np.ndarray:
        with wave.open(str(p), "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getframerate() != sr:
                x_old = np.linspace(0, 1, len(raw))
                x_new = np.linspace(0, 1, int(len(raw) * sr / wf.getframerate()))
                raw = np.interp(x_new, x_old, raw).astype(np.float32)
            return raw

    silence = np.zeros(int(sr * 1.8), dtype=np.float32)
    full = np.concatenate([read_s(seg1), silence, read_s(seg2), silence, read_s(seg3)])
    _write_wav(combined, full, sr=sr)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-i", str(combined),
            "-shortest",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(out_path),
        ],
        check=True, capture_output=True,
    )
    for p in (seg1, seg2, seg3, combined):
        p.unlink(missing_ok=True)
    return out_path


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        llm_model="mock-local",
        llm_api_key="",
        llm_base_url="",
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        default_min_clip_sec=10,
        default_max_clip_sec=30,
        default_clip_count=5,
        chunk_max_chars=5000,
        chunk_overlap_sec=10,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )


def test_audio_signal_detection_silence_raised_voice_and_laughter(tmp_path: Path):
    sr = 16000
    t_normal = np.linspace(0, 4.0, sr * 4, endpoint=False)
    normal = 0.08 * np.sin(2 * np.pi * 220 * t_normal)

    silence = np.zeros(sr * 2, dtype=np.float32)

    t_loud = np.linspace(0, 2.0, sr * 2, endpoint=False)
    raised = 0.42 * np.sin(2 * np.pi * 320 * t_loud)

    # Rhythmic 5 Hz bursts in vocal band (simulating laughter envelope modulation)
    t_laugh = np.linspace(0, 2.5, int(sr * 2.5), endpoint=False)
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 5.0 * t_laugh)) ** 2
    carrier = (
        0.22 * np.sin(2 * np.pi * 650 * t_laugh)
        + 0.14 * np.sin(2 * np.pi * 1200 * t_laugh)
        + 0.06 * np.random.default_rng(42).normal(size=len(t_laugh))
    )
    laughter = (envelope * carrier).astype(np.float32)

    wav = _write_wav(tmp_path / "signals.wav", np.concatenate([normal, silence, raised, normal[:sr], laughter]))
    analysis = analyze_audio_signals(wav, min_silence_sec=0.65)
    assert len(analysis.silences) >= 1
    assert len(analysis.raised_voices) >= 1
    assert len(analysis.laughter) >= 1
    assert len(analysis.energy_curve) > 10


def test_filler_flagging_and_timestamp_remapping():
    words = [
        WordTimestamp(word="I", start=0.0, end=0.2),
        WordTimestamp(word="like", start=0.22, end=0.45),
        WordTimestamp(word="pizza,", start=0.46, end=0.9),
        WordTimestamp(word="um,", start=1.0, end=1.35),
        WordTimestamp(word="you", start=1.8, end=2.0),
        WordTimestamp(word="know,", start=2.02, end=2.3),
        WordTimestamp(word="really.", start=3.4, end=3.9),
    ]
    flagged = flag_filler_words(words)
    assert flagged[1].is_filler is False  # "like" in normal sentence kept!
    assert flagged[3].is_filler is True   # "um," removed
    assert flagged[4].is_filler is True   # "you" (bounded phrase)
    assert flagged[5].is_filler is True   # "know," (bounded phrase)

    cut_cfg = CutConfig(remove_silences=True, min_silence_sec=0.6, silence_padding_sec=0.1, remove_fillers=True)
    silences = [(2.35, 3.35)]
    keep, removed_idxs = compute_keep_segments(
        clip_start=0.0, clip_end=4.0, words=flagged, silences=silences, cut_cfg=cut_cfg
    )
    remapped, new_dur = remap_words_to_kept_segments(flagged, keep, removed_idxs)
    texts = [w.word for w in remapped]
    assert "um," not in texts
    assert "you" not in texts
    assert "pizza," in texts and "really." in texts
    assert new_dur < 3.0
    # Verify monotonic remapped timestamps within [0, new_dur]
    for a, b in zip(remapped, remapped[1:]):
        assert 0.0 <= a.start < a.end <= new_dur + 0.05
        assert a.start <= b.start


def test_feedback_history_prompt_block():
    block = _format_feedback_block({
        "kept": [HistoryEntry(id="1", decision="kept", title="Great Hook", reason="Funny punchline", duration=28, score=94)],
        "discarded": [HistoryEntry(id="2", decision="discarded", title="Slow Intro", reason="Starts mid-thought", duration=40, score=61)],
    })
    assert "Previously KEPT" in block and "Great Hook" in block
    assert "Previously DISCARDED" in block and "Slow Intro" in block


def test_stage3_end_to_end_cuts_repick_and_history(tmp_path: Path):
    settings = _settings(tmp_path)
    video_path = _make_video_with_pauses(tmp_path / "paused.mp4")
    app = create_app(settings)

    with TestClient(app) as client:
        r = client.post(
            "/api/jobs/local-path",
            json={"file_path": str(video_path), "user_request": "find the funny moments", "min_clip_sec": 10, "max_clip_sec": 25},
        )
        job_id = r.json()["id"]
        deadline = time.time() + 120.0
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("ready", "error"):
                break
            time.sleep(0.5)
        assert job["status"] == "ready", job.get("error")
        assert len(job["audio_analysis"]["silences"]) >= 2
        assert len(job["audio_analysis"]["energy_curve"]) > 10

        # Repick with new custom request (no re-transcription!)
        rep = client.post(
            f"/api/jobs/{job_id}/repick",
            json={"user_request": "focus on the crash recovery lesson", "min_clip_sec": 10, "max_clip_sec": 25},
        )
        assert rep.status_code == 200
        clip = rep.json()["clips"][0]

        # Mark one clip discarded -> verify history saved
        client.patch(f"/api/jobs/{job_id}/clips/{clip['id']}", json={"status": "discarded"})
        hist = client.get("/api/history").json()
        assert any(h["decision"] == "discarded" for h in hist)

        # Preview cut savings over full video range containing deliberate 1.8s pauses
        full_dur = job["video_info"]["duration"]
        cut_cfg = {
            "remove_silences": True,
            "min_silence_sec": 0.65,
            "silence_padding_sec": 0.1,
            "remove_fillers": True,
            "custom_fillers": [],
        }
        prev = client.post(
            f"/api/jobs/{job_id}/clips/{clip['id']}/cut-preview",
            json={"start": 0.0, "end": full_dur, "cuts": cut_cfg},
        )
        assert prev.status_code == 200
        prev_data = prev.json()
        assert prev_data["cuts_applied"] is True
        assert prev_data["removed_sec"] >= 2.0

        # Real FFmpeg export with synced silence cutting + burned-in ASS captions
        exp = client.post(
            f"/api/jobs/{job_id}/clips/{clip['id']}/export",
            json={"start": 0.0, "end": full_dur, "cuts": cut_cfg, "burn_captions": True},
        )
        assert exp.status_code == 200, exp.text
        rec = exp.json()
        assert rec["cuts_applied"] is True
        assert rec["has_captions"] is True
        assert (rec["width"], rec["height"]) == (1080, 1920)
        probed = probe_video(settings.export_dir / rec["filename"])
        assert probed.duration < full_dur - 1.5
        assert probed.has_audio is True

        # History now contains both discarded and kept entries
        hist2 = client.get("/api/history").json()
        decisions = {h["decision"] for h in hist2}
        assert "kept" in decisions and "discarded" in decisions

        # Clean up history
        assert client.delete("/api/history").status_code == 200
        assert client.get("/api/history").json() == []
