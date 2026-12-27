"""Stage 2 tests: ASS caption styles, watermark, font list, presets CRUD, metadata, and real burn-in export."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.captions import build_ass_subtitles, escape_ass_text, hex_to_ass_color, list_available_fonts
from app.config import Settings
from app.main import create_app
from app.media import extract_preview_frame, probe_video
from app.models import CaptionStyleConfig, WatermarkConfig, WordTimestamp


ARTIFACT_SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "24598e7b-9ff5-42ad-bc3d-994e92aac340/scratch"
)


def _make_speech_video(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out_path.with_suffix(".wav")
    text = (
        "Stop scrolling for one second because this editing trick saves hours every week. "
        "We center crop the frame to vertical ten eighty by nineteen twenty and burn in crisp captions. "
        "That way every single word pops clearly even when viewers watch on mute."
    )
    subprocess.run(["espeak-ng", "-s", "145", "-w", str(wav_path), text], check=True, capture_output=True)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
            "-i", str(wav_path),
            "-shortest",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(out_path),
        ],
        check=True, capture_output=True,
    )
    wav_path.unlink(missing_ok=True)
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
        default_max_clip_sec=25,
        default_clip_count=5,
        chunk_max_chars=5000,
        chunk_overlap_sec=10,
        temp_dir=tmp_path / "temp",
        export_dir=tmp_path / "exports",
        state_dir=tmp_path / "state",
        host="127.0.0.1",
        port=8000,
    )


def test_ass_color_and_escaping():
    assert hex_to_ass_color("#F59E0B", 0.0) == "&H000B9EF5"
    assert hex_to_ass_color("#FFFFFF", 0.5) == "&H80FFFFFF"
    assert escape_ass_text(r"hello {world}\test") == r"hello \{world\}\\test"


def test_ass_all_three_styles_and_watermark():
    words = [
        WordTimestamp(word="Hello", start=0.1, end=0.5),
        WordTimestamp(word="world!", start=0.55, end=1.0),
        WordTimestamp(word="Big", start=1.1, end=1.4),
        WordTimestamp(word="news.", start=1.45, end=1.9),
    ]
    wm = WatermarkConfig(enabled=True, text="@clipforge", position="top-right", opacity=0.75)

    for style_name in ("highlight", "popin", "minimal"):
        cfg = CaptionStyleConfig(style=style_name, words_per_line=3, uppercase=(style_name != "minimal"))
        ass = build_ass_subtitles(words=words, duration=3.0, style_cfg=cfg, watermark=wm)
        assert "PlayResX: 1080" in ass
        assert "PlayResY: 1920" in ass
        assert "Style: Watermark," in ass
        assert "@clipforge" in ass
        if style_name == "highlight":
            assert r"\fscx110\fscy110" in ass
        elif style_name == "popin":
            assert r"\fscx76\fscy76" in ass
        else:
            assert r"\fad(80,80)" in ass


def test_stage2_presets_metadata_and_burnin(tmp_path: Path):
    fonts = list_available_fonts()
    assert len(fonts) >= 1

    settings = _settings(tmp_path)
    video_path = _make_speech_video(tmp_path / "source.mp4")
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Fonts & seeded presets
        assert len(client.get("/api/fonts").json()["fonts"]) >= 1
        presets = client.get("/api/presets").json()
        assert len(presets) >= 3

        # 2. Presets CRUD
        created = client.post(
            "/api/presets",
            json={
                "name": "Amber Creator",
                "min_clip_sec": 12,
                "max_clip_sec": 30,
                "caption_style": {
                    "style": "highlight",
                    "font_family": fonts[0],
                    "font_size": 72,
                    "primary_color": "#FFFFFF",
                    "highlight_color": "#F59E0B",
                    "outline_color": "#111111",
                    "outline_width": 4.5,
                    "position": "bottom",
                    "margin_v": 260,
                    "words_per_line": 4,
                    "uppercase": True,
                },
                "watermark": {"enabled": True, "text": "@clipforge", "position": "top-right", "opacity": 0.8},
            },
        )
        assert created.status_code == 200
        pid = created.json()["id"]
        assert any(p["id"] == pid for p in client.get("/api/presets").json())

        # 3. Run job with preset_id
        r = client.post(
            "/api/jobs/local-path",
            json={"file_path": str(video_path), "min_clip_sec": 10, "max_clip_sec": 25, "preset_id": pid},
        )
        job_id = r.json()["id"]
        deadline = time.time() + 120.0
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("ready", "error"):
                break
            time.sleep(0.5)
        assert job["status"] == "ready", job.get("error")
        clip = job["clips"][0]
        assert clip["watermark"]["text"] == "@clipforge"

        # 4. Generate title & hashtags metadata
        meta_resp = client.post(f"/api/jobs/{job_id}/clips/{clip['id']}/metadata")
        assert meta_resp.status_code == 200
        meta = meta_resp.json()
        assert meta["title"]
        assert any(t.startswith("#") for t in meta["hashtags"])

        # 5. Edit first word & export with burned-in ASS captions + watermark
        words = clip["words"]
        assert len(words) >= 3
        words[0]["word"] = "FIXED"

        exp_resp = client.post(
            f"/api/jobs/{job_id}/clips/{clip['id']}/export",
            json={
                "burn_captions": True,
                "words": words,
                "caption_style": clip["caption_style"],
                "watermark": clip["watermark"],
            },
        )
        assert exp_resp.status_code == 200, exp_resp.text
        rec = exp_resp.json()
        assert rec["has_captions"] is True
        assert (rec["width"], rec["height"]) == (1080, 1920)
        out_mp4 = settings.export_dir / rec["filename"]
        probed = probe_video(out_mp4)
        assert (probed.width, probed.height) == (1080, 1920)

        # Extract a frame near the first edited word for visual inspection
        frame_ts = max(0.2, min(probed.duration - 0.5, words[0]["start"] - clip["start"] + 0.15))
        ARTIFACT_SCRATCH.mkdir(parents=True, exist_ok=True)
        extract_preview_frame(out_mp4, frame_ts, ARTIFACT_SCRATCH / "stage2_burnin.jpg")
        assert (ARTIFACT_SCRATCH / "stage2_burnin.jpg").stat().st_size > 5000

        # 6. Delete custom preset
        assert client.delete(f"/api/presets/{pid}").status_code == 200
