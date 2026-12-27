"""Tests for FFmpeg auto-discovery, no-download YouTube analysis, and heuristic clip picking."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import pick_clips
from app.main import create_app
from app.media import (
    ensure_ffmpeg,
    extract_youtube_id,
    heatmap_to_audio_analysis,
    _parse_json3_captions,
    _parse_vtt_captions,
)
from app.models import TranscriptSegment, WordTimestamp


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_api_key="your_api_key_here",  # Intentionally unconfigured to test heuristic fallback
        llm_base_url="",
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        default_min_clip_sec=10,
        default_max_clip_sec=30,
        default_clip_count=3,
        chunk_max_chars=12000,
        chunk_overlap_sec=25,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )


def test_ensure_ffmpeg_discovers_binary():
    ffmpeg, ffprobe = ensure_ffmpeg()
    assert Path(ffmpeg).is_file()
    assert Path(ffprobe).is_file()


def test_extract_youtube_id_variants():
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://www.youtube.com/shorts/abcdefghijk") == "abcdefghijk"
    assert extract_youtube_id("https://example.com/video.mp4") is None


def test_parse_json3_and_vtt_captions():
    json3 = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 3000,
                "segs": [
                    {"utf8": "Why does", "tOffsetMs": 0},
                    {"utf8": " this work?", "tOffsetMs": 800},
                ],
            },
            {
                "tStartMs": 5000,
                "dDurationMs": 2500,
                "segs": [{"utf8": "Because we skip downloading!", "tOffsetMs": 0}],
            },
        ]
    }
    segs = _parse_json3_captions(json3)
    assert len(segs) == 2
    assert "Why does this work?" in segs[0].text
    assert len(segs[0].words) == 4

    vtt = """WEBVTT

00:00:01.000 --> 00:00:04.000
<c>Hello</c> world from ClipForge!

00:00:05.000 --> 00:00:08.500
Here is a second caption line.
"""
    vtt_segs = _parse_vtt_captions(vtt)
    assert len(vtt_segs) == 2
    assert vtt_segs[0].text == "Hello world from ClipForge!"


def test_heuristic_clip_picker_with_heatmap(tmp_path: Path):
    settings = _make_test_settings(tmp_path)
    assert settings.llm_configured is False

    segments = [
        TranscriptSegment(
            id=i,
            start=float(i * 6),
            end=float((i + 1) * 6),
            text=(
                "Why did nobody notice this secret trick before?"
                if i == 3
                else f"Segment {i} discussing normal background context in detail."
            ),
            words=[
                WordTimestamp(word=w, start=i * 6 + idx * 0.5, end=i * 6 + (idx + 1) * 0.5)
                for idx, w in enumerate(
                    (
                        "Why did nobody notice this secret trick before?"
                        if i == 3
                        else f"Segment {i} discussing normal background context in detail."
                    ).split()
                )
            ],
        )
        for i in range(12)
    ]
    heatmap = [{"start_time": 18.0, "end_time": 36.0, "value": 0.95}]
    analysis = heatmap_to_audio_analysis(heatmap, segments, 72.0)
    assert len(analysis.raised_voices) == 1
    assert "MOST REPLAYED" in segments[3].tags

    clips = pick_clips(
        segments=segments,
        duration=72.0,
        settings=settings,
        min_clip_sec=10,
        max_clip_sec=25,
        clip_count=3,
        user_request="secret trick",
    )
    assert len(clips) >= 1
    assert any(c.start <= 20.0 <= c.end for c in clips)


def test_no_download_youtube_job_endpoint(tmp_path: Path):
    settings = _make_test_settings(tmp_path)
    app = create_app(settings_override=settings)
    fake_segments = [
        TranscriptSegment(
            id=i,
            start=float(i * 5),
            end=float((i + 1) * 5),
            text=f"Why is clip {i} so interesting? Let us break it down right now.",
            words=[
                WordTimestamp(word=w, start=i * 5 + k * 0.3, end=i * 5 + (k + 1) * 0.3)
                for k, w in enumerate(f"Why is clip {i} so interesting?".split())
            ],
        )
        for i in range(10)
    ]
    fake_yt = {
        "youtube_id": "dQw4w9WgXcQ",
        "title": "Test YouTube Video",
        "duration": 50.0,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "channel": "TestChannel",
        "chapters": [{"start_time": 0.0, "end_time": 25.0, "title": "Intro"}],
        "heatmap": [{"start_time": 10.0, "end_time": 25.0, "value": 0.9}],
        "language": "en",
        "segments": fake_segments,
    }

    with patch("app.main.fetch_youtube_analysis", return_value=fake_yt):
        with TestClient(app) as client:
            resp = client.post(
                "/api/jobs/url",
                json={
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "mode": "clips",
                    "no_download": True,
                    "min_clip_sec": 10,
                    "max_clip_sec": 25,
                },
            )
            assert resp.status_code == 200
            job_id = resp.json()["id"]

            for _ in range(30):
                snap = client.get(f"/api/jobs/{job_id}").json()
                if snap["status"] in ("ready", "error"):
                    break
                time.sleep(0.1)

            assert snap["status"] == "ready", snap
            assert snap["video_path"] is None
            assert snap["youtube_id"] == "dQw4w9WgXcQ"
            assert snap["eta_sec"] == 0.0
            assert len(snap["clips"]) >= 1
            assert all(c["category"] for c in snap["clips"])
            assert all(c["description"] for c in snap["clips"])
            assert all(c["aspect_ratio"] == "16:9" for c in snap["clips"])
            ca = snap.get("content_analysis")
            assert ca is not None
            assert ca["total_words"] > 0
            assert ca["speaking_wpm"] > 0
            assert ca["viral_score"] >= 40
            assert ca["hook_score"] >= 40
            assert len(ca["retention_curve"]) == 10
            assert ca["sentiment_profile"]
            assert ca["recommendations"]
            assert ca["summary_insight"]


def test_multi_aspect_ratio_export(tmp_path: Path):
    from app.media import export_vertical_clip, probe_video

    ffmpeg, _ = ensure_ffmpeg()
    sample = tmp_path / "wide.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=teal:s=1280x720:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(sample),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    out_sq = tmp_path / "square.mp4"
    export_vertical_clip(video_path=sample, output_path=out_sq, start=0.0, end=1.5, aspect_ratio="1:1")
    info_sq = probe_video(out_sq)
    assert (info_sq.width, info_sq.height) == (1080, 1080)

    out_16_9 = tmp_path / "wide_out.mp4"
    export_vertical_clip(video_path=sample, output_path=out_16_9, start=0.0, end=1.5, aspect_ratio="16:9")
    info_16_9 = probe_video(out_16_9)
    assert (info_16_9.width, info_16_9.height) == (1920, 1080)


def test_clip_category_classification():
    from app.llm import _classify_clip_category

    cat_funny, _ = _classify_clip_category("Haha that joke was hilarious lol", {"LAUGHTER"})
    assert cat_funny == "Funny"
    cat_sad, _ = _classify_clip_category("I cried from heartbreak and grief")
    assert cat_sad == "Sad"
    cat_angry, _ = _classify_clip_category("I am furious and hate this stupid mistake", {"RAISED VOICE"})
    assert cat_angry == "Angry"


def test_target_categories_prioritizes_selected(tmp_path: Path):
    settings = _make_test_settings(tmp_path)
    segments = [
        TranscriptSegment(
            id=0, start=0.0, end=12.0,
            text="This is a normal introduction about general topics and daily life.",
            words=[WordTimestamp(word=w, start=i * 0.5, end=(i + 1) * 0.5) for i, w in enumerate("This is a normal introduction about general topics and daily life.".split())],
        ),
        TranscriptSegment(
            id=1, start=12.0, end=25.0,
            text="Haha that joke was hilarious lol everyone started laughing so hard!",
            words=[WordTimestamp(word=w, start=12 + i * 0.5, end=12 + (i + 1) * 0.5) for i, w in enumerate("Haha that joke was hilarious lol everyone started laughing so hard!".split())],
        ),
    ]
    clips = pick_clips(
        segments=segments,
        duration=25.0,
        settings=settings,
        min_clip_sec=10,
        max_clip_sec=20,
        clip_count=2,
        target_categories=["Funny"],
    )
    assert len(clips) >= 1
    assert clips[0].category == "Funny"


def test_local_video_prepare_and_export_with_ffmpeg(tmp_path: Path):
    ffmpeg, _ = ensure_ffmpeg()
    sample = tmp_path / "sample.mp4"
    # Generate a 4-second synthetic video with sine audio using ffmpeg (no espeak-ng needed)
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=640x360:d=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(sample),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    settings = _make_test_settings(tmp_path)
    app = create_app(settings_override=settings)
    fake_segs = [
        TranscriptSegment(
            id=0,
            start=0.2,
            end=3.5,
            text="Testing local video preparation and export.",
            words=[
                WordTimestamp(word="Testing", start=0.2, end=0.8),
                WordTimestamp(word="local", start=0.9, end=1.4),
                WordTimestamp(word="video", start=1.5, end=2.0),
            ],
        )
    ]

    with patch("app.main.transcribe_audio", return_value=(fake_segs, "en", 0.99)):
        with TestClient(app) as client:
            resp = client.post(
                "/api/jobs/local-path",
                json={"file_path": str(sample), "mode": "captions_only"},
            )
            assert resp.status_code == 200
            job_id = resp.json()["id"]

            for _ in range(40):
                snap = client.get(f"/api/jobs/{job_id}").json()
                if snap["status"] in ("ready", "error"):
                    break
                time.sleep(0.1)

            assert snap["status"] == "ready", snap
            clip_id = snap["clips"][0]["id"]
            exp_resp = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/export",
                json={"burn_captions": True},
            )
            assert exp_resp.status_code == 200, exp_resp.text
            assert exp_resp.json()["filename"].endswith(".mp4")

            # Custom clip creation, SRT/VTT export, and chapters endpoints
            custom_resp = client.post(
                f"/api/jobs/{job_id}/clips/custom",
                json={"start": 0.0, "end": 3.0, "title": "Custom Moment"},
            )
            assert custom_resp.status_code == 200
            custom_id = custom_resp.json()["id"]

            srt_resp = client.get(f"/api/jobs/{job_id}/clips/{custom_id}/subtitles?fmt=srt")
            assert srt_resp.status_code == 200
            assert "TESTING" in srt_resp.text.upper()

            vtt_resp = client.get(f"/api/jobs/{job_id}/clips/{custom_id}/subtitles?fmt=vtt")
            assert vtt_resp.status_code == 200
            assert vtt_resp.text.startswith("WEBVTT")

            chap_resp = client.get(f"/api/jobs/{job_id}/chapters")
            assert chap_resp.status_code == 200
            assert "00:00" in chap_resp.json()["text"]


def test_smart_reframe_gpu_and_env_settings(tmp_path: Path):
    from app.config import save_env_settings
    from app.media import detect_best_h264_encoder, detect_subject_x_fraction, export_vertical_clip, probe_video

    enc = detect_best_h264_encoder()
    assert enc in ("h264_nvenc", "h264_qsv", "h264_amf", "libx264")

    ffmpeg, _ = ensure_ffmpeg()
    sample = tmp_path / "subject.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-vf", "drawbox=x=900:y=100:w=220:h=500:color=white:t=fill",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(sample),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    frac = detect_subject_x_fraction(sample, 0.0, 2.0)
    assert frac > 0.5  # Subject box is on the right side

    out_auto = tmp_path / "auto_9_16.mp4"
    export_vertical_clip(
        video_path=sample, output_path=out_auto, start=0.0, end=1.5,
        aspect_ratio="9:16", crop_position="auto",
    )
    info = probe_video(out_auto)
    assert (info.width, info.height) == (1080, 1920)

    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=openai\nLLM_MODEL=gpt-4o-mini\n", encoding="utf-8")
    loaded = save_env_settings({"LLM_PROVIDER": "ollama", "LLM_MODEL": "llama3.1", "USE_GPU_ENCODER": "false"}, env_path=env_file)
    assert loaded.llm_provider == "ollama"
    assert loaded.llm_model == "llama3.1"
    assert loaded.use_gpu_encoder is False


def test_quality_cascade_and_windows_fonts():
    from app.captions import list_available_fonts
    from app.media import _build_video_format_cascade

    fmt = _build_video_format_cascade(1440)
    assert fmt.index("height<=1440") < fmt.index("height<=1080") < fmt.index("height<=720")
    fonts = list_available_fonts()
    assert len(fonts) >= 3


def test_sequential_analysis_safety_effects_and_ai_rotation(tmp_path: Path):
    from app.llm import audit_content_safety, run_sequential_content_analysis, sanitize_words_for_safety
    from app.media import export_vertical_clip, probe_video
    from app.models import AIProfile, AIRotationState, EffectConfig
    from app.storage import LocalStore

    segs = [
        TranscriptSegment(
            id=0, start=0.0, end=3.0,
            text="Why did this damn secret trick work so well?",
            words=[
                WordTimestamp(word="Why", start=0.0, end=0.4),
                WordTimestamp(word="damn", start=0.5, end=0.9),
                WordTimestamp(word="secret", start=1.0, end=1.5),
            ],
        ),
        TranscriptSegment(
            id=1, start=3.0, end=6.0,
            text="[MUSIC] Watch how clean the final edit becomes.",
            words=[WordTimestamp(word="Watch", start=3.1, end=3.5)],
        ),
    ]
    safety = audit_content_safety(segs, 6.0, source_title="Podcast Clip")
    assert safety["safety_score"] < 100.0
    assert len(safety["flagged_risks"]) >= 2

    sanitized, mutes = sanitize_words_for_safety(segs[0].words, clip_start=0.0)
    assert sanitized[1].word == "d**n"
    assert len(mutes) == 1

    report = run_sequential_content_analysis(segments=segs, duration=6.0, source_title="Podcast Clip")
    assert len(report.analysis_passes) == 4
    assert report.safety_score == safety["safety_score"]

    # AI Auto-Select & Rotation across multiple profiles
    settings = _make_test_settings(tmp_path)
    store = LocalStore(settings)
    rot = AIRotationState(
        auto_rotate_ai=True,
        active_index=0,
        profiles=[
            AIProfile(id="p1", name="Ollama 1", provider="ollama", model="llama3.1", enabled=True),
            AIProfile(id="p2", name="Heuristic 2", provider="heuristic", model="plotdrop-v2", enabled=True),
        ],
    )
    store.save_ai_rotation(rot)
    eff1, prof1 = store.select_effective_ai_profile(settings)
    assert prof1 and prof1.id == "p1"
    rotated = store.rotate_ai_profile()
    assert rotated and rotated.id == "p2"
    eff2, prof2 = store.select_effective_ai_profile(settings)
    assert prof2 and prof2.id == "p2"

    # FFmpeg effects + Studio Sound + speed + safety mute export
    ffmpeg, _ = ensure_ffmpeg()
    sample = tmp_path / "fx_src.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=1280x720:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(sample),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    out_fx = tmp_path / "fx_out.mp4"
    fx_dur = export_vertical_clip(
        video_path=sample,
        output_path=out_fx,
        start=0.0,
        end=2.5,
        aspect_ratio="16:9",
        effects=EffectConfig(
            visual_effect="warm_gold",
            speed=1.25,
            fade_in_sec=0.25,
            fade_out_sec=0.25,
            studio_sound=True,
            audio_gain_db=2.0,
            auto_safety_clean=True,
            copyright_safe_remix=False,
        ),
        mute_windows=[(0.5, 0.9)],
    )
    assert fx_dur < 2.5
    info = probe_video(out_fx)
    assert (info.width, info.height) == (1920, 1080)


def test_true_upscale_engine_2k_and_audio_logo(tmp_path: Path):
    from app.llm import _classify_clip_category, run_sequential_content_analysis
    from app.media import export_vertical_clip, probe_video, resolve_target_dimensions
    from app.models import EffectConfig, WatermarkConfig
    from app.transcribe import _detect_language
    import numpy as np

    # Upscale capped at 2K 1440p (2160p ignored/falls back to ratio default)
    assert resolve_target_dimensions("16:9", "1440p") == (2560, 1440)
    assert resolve_target_dimensions("9:16", "1440p") == (1440, 2560)
    assert resolve_target_dimensions("16:9", "2160p") == (1920, 1080)

    # Default logo watermark enabled with PlotDrop
    wm = WatermarkConfig()
    assert wm.enabled is True
    assert wm.text == "PlotDrop"

    # Transcription language restricted to English/Hindi
    class _FakeModel:
        def detect_language(self, _audio):
            return "es", 0.9, [("es", 0.9), ("hi", 0.08), ("en", 0.02)]

    lang, _ = _detect_language(_FakeModel(), np.zeros(16000, dtype=np.float32), 16000, preferred_lang="auto")
    assert lang in ("en", "hi")
    lang_hi, _ = _detect_language(_FakeModel(), np.zeros(16000, dtype=np.float32), 16000, preferred_lang="hi")
    assert lang_hi == "hi"

    # Expanded categories + Content Analysis guided selection
    cat_action, _ = _classify_clip_category("Epic fight battle attack clutch win fast!")
    assert cat_action == "Action"
    cat_roast, _ = _classify_clip_category("That roast was savage and destroyed the fake fraud!")
    assert cat_roast == "Roast"

    ffmpeg, _ = ensure_ffmpeg()
    lowres = tmp_path / "lowres.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:d=1.5:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(lowres),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    out_2k = tmp_path / "upscaled_2k.mp4"
    export_vertical_clip(
        video_path=lowres,
        output_path=out_2k,
        start=0.0,
        end=1.2,
        aspect_ratio="16:9",
        source_width=640,
        source_height=360,
        effects=EffectConfig(upscale_target="1440p", upscale_engine="detail_cas", visual_effect="cinematic"),
    )
    info_2k = probe_video(out_2k)
    assert (info_2k.width, info_2k.height) == (2560, 1440)


def test_llm_fallback_and_connection_probe(tmp_path: Path):
    from app.llm import test_llm_connection

    settings = _make_test_settings(tmp_path)
    # Force an invalid remote key/provider to verify graceful fallback instead of crashing
    bad_remote = Settings(**{**settings.__dict__, "llm_provider": "anthropic", "llm_model": "bad-model", "llm_api_key": "sk-invalid-test"})
    with patch("app.llm._call_llm_text", side_effect=RuntimeError("boom")):
        pass
    from app.llm import LLMError
    segs = [
        TranscriptSegment(
            id=0, start=0.0, end=12.0,
            text="Why did this awesome clip trick work so reliably without crashing?",
            words=[WordTimestamp(word=w, start=i * 0.5, end=(i + 1) * 0.5) for i, w in enumerate("Why did this awesome clip trick work so reliably without crashing?".split())],
        )
    ]
    with patch("app.llm._call_llm_text", side_effect=LLMError("HTTP 401 unauthorized")):
        clips = pick_clips(segments=segs, duration=12.0, settings=bad_remote, min_clip_sec=10, max_clip_sec=20)
        assert len(clips) >= 1

    heur = Settings(**{**settings.__dict__, "llm_provider": "heuristic", "llm_model": "plotdrop-v2"})
    assert heur.llm_configured is True
    res = test_llm_connection(heur)
    assert res["ok"] is True
