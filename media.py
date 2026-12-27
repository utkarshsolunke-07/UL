"""Media helpers: concurrent audio-first yt-dlp downloads (<=1080p), ffprobe, live-progress audio extraction, stream-copy muxing, and fast FFmpeg exports."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from app.models import AudioAnalysis, EffectConfig, TranscriptSegment, VideoInfo, WordTimestamp

logger = logging.getLogger(__name__)


class MediaError(RuntimeError):
    """Raised when downloading, probing, or rendering media fails."""


class MediaCancelled(MediaError):
    """Raised when an active download or FFmpeg task is cancelled by the user."""


_FFMPEG_CACHE: tuple[str, str] | None = None


def _find_windows_ffmpeg_binary(name: str) -> str | None:
    """Locate ffmpeg/ffprobe on Windows even if PATH has not been refreshed."""
    if os.name != "nt":
        return None
    exe = f"{name}.exe"
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates: list[Path] = []
    if local_app:
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe)
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.exists():
            candidates.extend(pkg_root.glob(f"Gyan.FFmpeg*/**/bin/{exe}"))
    candidates.append(Path("C:/ffmpeg/bin") / exe)
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def ensure_ffmpeg() -> tuple[str, str]:
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE is not None:
        return _FFMPEG_CACHE
    ffmpeg = shutil.which("ffmpeg") or _find_windows_ffmpeg_binary("ffmpeg")
    ffprobe = shutil.which("ffprobe") or _find_windows_ffmpeg_binary("ffprobe")
    if not ffmpeg or not ffprobe:
        raise MediaError("FFmpeg / ffprobe not found on PATH. Please install FFmpeg with libass support.")
    # Prepend ffmpeg directory to PATH so yt-dlp / subprocesses also find it
    ff_dir = str(Path(ffmpeg).parent)
    if ff_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")
    _FFMPEG_CACHE = (ffmpeg, ffprobe)
    return _FFMPEG_CACHE


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside FFmpeg filter arguments (ass=filename=...)."""
    s = path.resolve().as_posix()
    for ch in ("\\", "'", "[", "]", ",", ";"):
        s = s.replace(ch, "\\" + ch)
    # Filtergraph + option parser require double-escaped colons (e.g. C\\:/...) on Windows
    s = s.replace(":", "\\\\:")
    return s


def _fmt_bytes(num_bytes: float) -> str:
    if num_bytes <= 0:
        return "0 MB"
    mb = num_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return ""
    s = int(seconds)
    m, r = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {r:02d}s"
    return f"{r}s"


def _yt_dlp_base_opts(
    *,
    label: str,
    concurrency: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    last_emit = [0.0]

    def hook(d: dict) -> None:
        if cancel_event and cancel_event.is_set():
            raise MediaCancelled(f"{label} cancelled.")
        if not progress_cb:
            return
        status = d.get("status")
        now = time.monotonic()
        if status == "downloading":
            # Throttle UI updates to ~3/sec so high-speed downloads don't spam locks
            if now - last_emit[0] < 0.3:
                return
            last_emit[0] = now
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            speed = d.get("speed")
            eta = d.get("eta")
            parts = []
            if total > 0:
                pct = min(99.0, (downloaded / total) * 100.0)
                parts.append(f"{_fmt_bytes(downloaded)} / {_fmt_bytes(total)}")
            else:
                pct = min(90.0, max(5.0, downloaded / (1024 * 1024) * 2.0))
                parts.append(_fmt_bytes(downloaded))
            if speed:
                parts.append(f"{speed / (1024 * 1024):.1f} MB/s")
            eta_txt = _fmt_eta(eta)
            if eta_txt:
                parts.append(f"ETA {eta_txt}")
            detail = " · ".join(parts)
            progress_cb(pct, f"{label}: {pct:.0f}% ({detail})")
        elif status == "finished":
            progress_cb(99.0, f"{label}: finalizing file…")

    opts: dict = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": min(4, max(1, concurrency)),
        "socket_timeout": 20,
    }
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    return opts


def _validate_url(url: str) -> str:
    cleaned_url = url.strip()
    if not re.match(r"^https?://", cleaned_url, re.IGNORECASE):
        raise MediaError("Please enter a valid http:// or https:// video URL.")
    return cleaned_url


def fetch_url_metadata(url: str, cancel_event: threading.Event | None = None) -> dict:
    """Fast metadata lookup (title, duration, resolution) without downloading media bytes."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp is not installed in the Python environment.") from exc

    if cancel_event and cancel_event.is_set():
        raise MediaCancelled("Cancelled.")

    cleaned = _validate_url(url)
    opts = _yt_dlp_base_opts(label="Metadata", concurrency=1, cancel_event=cancel_event)
    opts.pop("progress_hooks", None)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned, download=False) or {}
    except Exception as exc:
        raise MediaError(f"Could not read video info from link: {exc}") from exc

    return {
        "title": info.get("title") or "Downloaded video",
        "duration": float(info.get("duration") or 0.0),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
    }


def download_audio_only(
    url: str,
    dest_dir: Path,
    concurrency: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, str]:
    """Download compact audio-only stream so transcription & signal analysis start immediately."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp is not installed in the Python environment.") from exc

    cleaned = _validate_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    opts = _yt_dlp_base_opts(
        label="Downloading audio",
        concurrency=concurrency,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    # Prefer compact speech-quality audio (<=96 kbps) so Whisper starts 2-4x faster on long videos
    opts["format"] = (
        "bestaudio[abr<=96][protocol^=https][ext=m4a]/"
        "bestaudio[abr<=96][ext=m4a]/"
        "bestaudio[abr<=96][protocol^=https]/"
        "bestaudio[abr<=96]/"
        "bestaudio[protocol^=https][ext=m4a]/"
        "bestaudio[ext=m4a]/"
        "bestaudio[protocol^=https]/bestaudio"
    )
    opts["outtmpl"] = str(dest_dir / "audio_src.%(ext)s")

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned, download=True) or {}
            title = info.get("title") or "Downloaded video"
    except MediaCancelled:
        raise
    except Exception as exc:
        if cancel_event and cancel_event.is_set():
            raise MediaCancelled("Audio download cancelled.") from exc
        raise MediaError(f"Failed to download audio stream: {exc}") from exc

    candidates = sorted(
        (p for p in dest_dir.glob("audio_src.*") if p.is_file() and not p.name.endswith(".part")),
        key=lambda p: -p.stat().st_size,
    )
    if not candidates:
        raise MediaError("Audio download completed, but no audio file was found.")
    return candidates[0], title


def _build_video_format_cascade(cap: int) -> str:
    """Build cascading yt-dlp format selector: 1440p -> 1080p -> 720p -> best."""
    tiers = [h for h in (1440, 1080, 720, 480) if h <= cap]
    if cap not in tiers:
        tiers.insert(0, cap)
    parts: list[str] = []
    for h in tiers:
        parts.append(f"bestvideo[height<={h}][protocol^=https][ext=mp4]")
        parts.append(f"bestvideo[height<={h}][protocol^=https]")
        parts.append(f"bestvideo[height<={h}]")
        parts.append(f"best[height<={h}]")
    parts.append("best")
    return "/".join(parts)


def download_video_only(
    url: str,
    dest_dir: Path,
    max_height: int = 1440,
    concurrency: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, str, bool]:
    """Download highest available video stream up to max_height (1440p -> 1080p -> 720p) using parallel fragments.

    Returns (video_file_path, title, has_embedded_audio).
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp is not installed in the Python environment.") from exc

    cleaned = _validate_url(url)
    cap = min(1440, max(144, int(max_height)))
    dest_dir.mkdir(parents=True, exist_ok=True)
    opts = _yt_dlp_base_opts(
        label=f"Downloading up to {cap}p video",
        concurrency=concurrency,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    opts["format"] = _build_video_format_cascade(cap)
    opts["outtmpl"] = str(dest_dir / "video_src.%(ext)s")

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned, download=True) or {}
            title = info.get("title") or "Downloaded video"
            has_audio = info.get("acodec") not in (None, "none")
    except MediaCancelled:
        raise
    except Exception as exc:
        if cancel_event and cancel_event.is_set():
            raise MediaCancelled("Video download cancelled.") from exc
        raise MediaError(f"Failed to download video from link: {exc}") from exc

    candidates = sorted(
        (p for p in dest_dir.glob("video_src.*") if p.is_file() and not p.name.endswith(".part")),
        key=lambda p: -p.stat().st_size,
    )
    if not candidates:
        raise MediaError("Video download completed, but no video file was found.")
    return candidates[0], title, has_audio


def mux_video_and_audio(
    video_path: Path,
    audio_path: Path,
    output_mp4: Path,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Losslessly mux separate video and audio streams into a single MP4 with stream copy (~1s)."""
    ffmpeg, _ = ensure_ffmpeg()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4),
    ]
    # Fast stream copy when audio is already m4a/aac inside mp4 container
    if video_path.suffix.lower() in (".mp4", ".m4v") and audio_path.suffix.lower() in (".m4a", ".mp4", ".aac"):
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ]

    _run_ffmpeg_with_cancel(cmd, duration=0.0, progress_cb=None, cancel_event=cancel_event, error_prefix="Muxing failed")
    if not output_mp4.exists() or output_mp4.stat().st_size == 0:
        raise MediaError("Muxing finished without producing a valid MP4.")
    return output_mp4


def download_video(
    url: str,
    dest_dir: Path,
    max_height: int = 1080,
    concurrency: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, str]:
    """Download a full video+audio link into dest_dir capped at max_height (<=1080p)."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp is not installed in the Python environment.") from exc

    cleaned_url = _validate_url(url)
    cap = min(1080, max(144, int(max_height)))
    dest_dir.mkdir(parents=True, exist_ok=True)
    opts = _yt_dlp_base_opts(
        label="Downloading video",
        concurrency=concurrency,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    opts["format"] = (
        f"bestvideo[height<={cap}][protocol^=https][ext=mp4]+bestaudio[protocol^=https][ext=m4a]/"
        f"bestvideo[height<={cap}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={cap}]+bestaudio/"
        f"best[height<={cap}]/best"
    )
    opts["merge_output_format"] = "mp4"
    opts["outtmpl"] = str(dest_dir / "source.%(ext)s")

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=True)
            title = (info or {}).get("title") or "Downloaded video"
    except MediaCancelled:
        raise
    except Exception as exc:
        if cancel_event and cancel_event.is_set():
            raise MediaCancelled("Download cancelled.") from exc
        raise MediaError(f"Failed to download video from link: {exc}") from exc

    candidates = sorted(
        (p for p in dest_dir.glob("source.*") if p.is_file() and not p.name.endswith(".part")),
        key=lambda p: (p.suffix != ".mp4", -p.stat().st_size),
    )
    if not candidates:
        raise MediaError("Download completed, but no video file was found in the temp folder.")
    return candidates[0], title


def _run_ffmpeg_with_cancel(
    cmd: list[str],
    *,
    duration: float = 0.0,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    label: str = "Processing media",
    error_prefix: str = "FFmpeg failed",
) -> None:
    """Run FFmpeg with optional -progress pipe:1 updates and cooperative cancel_event termination."""
    full_cmd = list(cmd)
    use_progress = bool(progress_cb)
    if use_progress:
        # Insert -progress pipe:1 -nostats right after ffmpeg binary
        full_cmd[1:1] = ["-progress", "pipe:1", "-nostats"]

    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE if use_progress else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr:
            stderr_chunks.append(proc.stderr.read())

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    try:
        if use_progress and proc.stdout:
            last_emit = 0.0
            for raw_line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise MediaCancelled(f"{label} cancelled.")
                line = raw_line.strip()
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    val_str = line.split("=", 1)[1].strip()
                    if val_str.isdigit():
                        secs = int(val_str) / 1_000_000.0
                        now = time.monotonic()
                        if now - last_emit >= 0.25:
                            last_emit = now
                            if duration > 0.1:
                                pct = min(99.0, (secs / duration) * 100.0)
                                progress_cb(pct, f"{label}… {pct:.0f}%")
                            else:
                                progress_cb(50.0, f"{label}… {secs:.1f}s")
        else:
            while proc.poll() is None:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise MediaCancelled(f"{label} cancelled.")
                time.sleep(0.15)
    finally:
        if proc.poll() is None:
            proc.wait()
        err_thread.join(timeout=2)

    if proc.returncode != 0:
        err_text = "".join(stderr_chunks)[-700:].strip()
        raise MediaError(f"{error_prefix}: {err_text or f'exit code {proc.returncode}'}")


def probe_video(path: Path) -> VideoInfo:
    """Inspect a video file with ffprobe and return dimensions, fps, duration, and audio flag."""
    _, ffprobe = ensure_ffmpeg()
    if not path.exists():
        raise MediaError(f"Video file not found: {path}")

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed for {path.name}: {proc.stderr.strip() or 'unreadable file'}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"Could not parse ffprobe output for {path.name}.") from exc

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise MediaError("No video stream found in this file.")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    rotation = 0
    for sd in video_stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rotation = abs(int(float(sd["rotation"])))
            except ValueError:
                pass
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = abs(int(float(tags["rotate"])))
        except ValueError:
            pass
    if rotation in (90, 270):
        width, height = height, width

    fps = 30.0
    rate_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            num_f, den_f = float(num), float(den)
            if den_f > 0 and num_f > 0:
                fps = round(min(120.0, num_f / den_f), 3)
        except ValueError:
            pass

    duration = 0.0
    for raw in (fmt.get("duration"), video_stream.get("duration")):
        if raw:
            try:
                duration = max(duration, float(raw))
            except ValueError:
                pass

    return VideoInfo(
        title=path.stem,
        duration=round(duration, 3),
        width=width,
        height=height,
        fps=fps,
        has_audio=audio_stream is not None,
        file_size_bytes=path.stat().st_size,
    )


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    *,
    duration: float = 0.0,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Extract 16 kHz mono PCM WAV audio using all CPU threads with live progress reporting."""
    ffmpeg, _ = ensure_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-threads",
        "0",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    _run_ffmpeg_with_cancel(
        cmd,
        duration=duration,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        label="Extracting 16 kHz audio",
        error_prefix="Audio extraction failed",
    )
    if progress_cb:
        progress_cb(100.0, "Audio extracted.")
    return output_wav


ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

_GPU_ENCODER_CACHE: str | None = None


def detect_best_h264_encoder() -> str:
    """Detect and verify a working hardware H.264 encoder (NVENC/QSV/AMF), or fall back to libx264."""
    global _GPU_ENCODER_CACHE
    if _GPU_ENCODER_CACHE is not None:
        return _GPU_ENCODER_CACHE
    try:
        ffmpeg, _ = ensure_ffmpeg()
        enc_proc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False, timeout=5)
        avail = enc_proc.stdout or ""
        for candidate in ("h264_nvenc", "h264_qsv", "h264_amf"):
            if candidate in avail:
                test_proc = subprocess.run(
                    [
                        ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                        "-c:v", candidate, "-f", "null", "-",
                    ],
                    capture_output=True, text=True, check=False, timeout=6,
                )
                if test_proc.returncode == 0:
                    _GPU_ENCODER_CACHE = candidate
                    logger.info("Detected working hardware H.264 encoder: %s", candidate)
                    return _GPU_ENCODER_CACHE
    except Exception as exc:
        logger.debug("GPU encoder detection skipped: %s", exc)
    _GPU_ENCODER_CACHE = "libx264"
    return _GPU_ENCODER_CACHE


def detect_subject_x_fraction(video_path: Path, start: float, end: float) -> float:
    """Sample frames in [start, end] to locate the horizontal center of visual activity (0.0..1.0)."""
    try:
        import numpy as np
        ffmpeg, _ = ensure_ffmpeg()
        mid = max(0.0, (start + end) / 2.0)
        sample_times = [max(0.0, start + 0.3), mid, max(0.0, end - 0.3)]
        w, h = 64, 36
        col_scores = np.zeros(w - 1, dtype=np.float64)
        samples = 0
        for ts in sample_times:
            proc = subprocess.run(
                [
                    ffmpeg, "-ss", f"{ts:.2f}", "-i", str(video_path),
                    "-frames:v", "1", "-vf", f"scale={w}:{h},format=gray",
                    "-f", "rawvideo", "-",
                ],
                capture_output=True, check=False, timeout=5,
            )
            if proc.returncode == 0 and len(proc.stdout) == w * h:
                frame = np.frombuffer(proc.stdout, dtype=np.uint8).reshape((h, w)).astype(np.float64)
                # Horizontal & vertical edge energy emphasizes faces/subjects over flat backgrounds
                gx = np.abs(np.diff(frame, axis=1))
                col_scores += gx.sum(axis=0)
                samples += 1
        if samples == 0 or col_scores.sum() <= 0:
            return 0.5
        # Smooth and compute center of mass biased gently toward center
        weights = np.maximum(0.0, col_scores - np.percentile(col_scores, 40))
        if weights.sum() <= 0:
            return 0.5
        xs = np.linspace(0.0, 1.0, len(weights))
        com = float((xs * weights).sum() / weights.sum())
        return max(0.15, min(0.85, 0.7 * com + 0.3 * 0.5))
    except Exception:
        return 0.5


def _build_effect_chains(
    effects: EffectConfig | None,
    *,
    duration: float,
    mute_windows: list[tuple[float, float]] | None = None,
) -> tuple[list[str], list[str], float]:
    """Build FFmpeg video and audio filter fragments from EffectConfig and safety mute windows."""
    if effects is None:
        return [], [], duration

    v_filters: list[str] = []
    a_filters: list[str] = []

    eff = effects.visual_effect
    if eff == "cinematic":
        v_filters.append("eq=contrast=1.12:brightness=0.02:saturation=1.15")
    elif eff == "warm_gold":
        v_filters.append("colorbalance=rs=0.06:gs=0.02:bs=-0.06,eq=contrast=1.08:saturation=1.18")
    elif eff == "cool_ocean":
        v_filters.append("colorbalance=rs=-0.05:gs=0.01:bs=0.07,eq=contrast=1.06:saturation=1.10")
    elif eff == "vibrant":
        v_filters.append("eq=contrast=1.14:saturation=1.35")
    elif eff == "noir":
        v_filters.append("hue=s=0,eq=contrast=1.22")
    elif eff == "vignette":
        v_filters.append("vignette=PI/4")
    elif eff == "zoom_pulse":
        v_filters.append(
            "scale=trunc(iw*1.04/2)*2:trunc(ih*1.04/2)*2,"
            "crop=trunc(iw/1.04/2)*2:trunc(ih/1.04/2)*2:'(in_w-out_w)/2*(1+sin(t*1.2))':'(in_h-out_h)/2'"
        )

    eff_speed = float(effects.speed or 1.0)
    if effects.copyright_safe_remix and abs(eff_speed - 1.0) < 0.01:
        eff_speed = 1.03
        if eff == "none":
            v_filters.append("eq=contrast=1.04:saturation=1.05")

    out_dur = duration / max(0.5, min(2.0, eff_speed))
    if abs(eff_speed - 1.0) >= 0.01:
        v_filters.append(f"setpts=PTS/{eff_speed:.3f}")

    # Mute flagged guideline/profanity timestamps before speed scaling
    for ms, me in (mute_windows or []):
        if me > ms + 0.02:
            a_filters.append(f"volume=enable='between(t,{ms:.2f},{me:.2f})':volume=0")

    if effects.studio_sound:
        a_filters.append("highpass=f=80,afftdn=nf=-25,loudnorm=I=-14:TP=-1.5:LRA=11")
    if effects.copyright_safe_remix:
        a_filters.append("equalizer=f=1000:t=q:w=1.5:g=1.2")
    if abs(float(effects.audio_gain_db or 0.0)) >= 0.2:
        a_filters.append(f"volume={float(effects.audio_gain_db):.1f}dB")

    if abs(eff_speed - 1.0) >= 0.01:
        a_filters.append(f"atempo={max(0.5, min(2.0, eff_speed)):.3f}")

    fi = float(effects.fade_in_sec or 0.0)
    fo = float(effects.fade_out_sec or 0.0)
    if fi > 0.05:
        v_filters.append(f"fade=t=in:st=0:d={fi:.2f}")
        a_filters.append(f"afade=t=in:st=0:d={fi:.2f}")
    if fo > 0.05 and out_dur > fo + 0.2:
        fo_st = max(0.05, out_dur - fo)
        v_filters.append(f"fade=t=out:st={fo_st:.2f}:d={fo:.2f}")
        a_filters.append(f"afade=t=out:st={fo_st:.2f}:d={fo:.2f}")

    return v_filters, a_filters, out_dur


UPSCALE_HEIGHT_MAP: dict[str, int] = {
    "1080p": 1080,
    "1440p": 1440,
}


def resolve_target_dimensions(
    aspect_ratio: str,
    upscale_target: str = "none",
    source_width: int = 0,
    source_height: int = 0,
) -> tuple[int, int]:
    """Compute exact (width, height) output pixels for any aspect ratio + 1080p / 2K 1440p / 4K UHD upscale target."""
    if upscale_target in UPSCALE_HEIGHT_MAP:
        target_p = UPSCALE_HEIGHT_MAP[upscale_target]
        if aspect_ratio == "16:9":
            return (target_p * 16 // 9, target_p)
        if aspect_ratio == "9:16":
            return (target_p, target_p * 16 // 9)
        if aspect_ratio == "1:1":
            return (target_p, target_p)
        if aspect_ratio == "4:5":
            return (target_p, (target_p * 5 // 4) // 2 * 2)
        # original aspect scaled to target height
        sw = max(2, source_width or 1920)
        sh = max(2, source_height or 1080)
        if sw >= sh:
            w = int(round(target_p * (sw / sh)))
            return (w - (w % 2), target_p)
        h = int(round(target_p * (sh / sw)))
        return (target_p, h - (h % 2))

    if aspect_ratio == "original":
        return (max(2, (source_width or 1920) - ((source_width or 1920) % 2)), max(2, (source_height or 1080) - ((source_height or 1080) % 2)))
    tw, th = ASPECT_RATIO_DIMENSIONS.get(aspect_ratio, (1920, 1080))
    if aspect_ratio == "16:9" and source_height >= 1440:
        return (2560, 1440)
    return (tw, th)


def _build_upscale_chain(scale_crop: str, upscale_target: str, upscale_engine: str) -> str:
    """Wrap scale_crop with pre-denoise/deband, xBR pixel synthesis, and Contrast Adaptive Sharpening."""
    if upscale_target == "none":
        return scale_crop
    if upscale_engine == "anime_xbr":
        return f"xbr=2,{scale_crop},cas=strength=0.55"
    if upscale_engine == "cinema_clean":
        return f"hqdn3d=1.8:1.5:4:4,deband,{scale_crop},cas=strength=0.50,unsharp=5:5:0.35:3:3:0.10,eq=contrast=1.05:saturation=1.06"
    if upscale_engine == "lanczos_fast":
        return f"{scale_crop},cas=strength=0.25"
    # detail_cas (default True Super-Resolution detail engine)
    return f"hqdn3d=1.2:1.2:3:3,{scale_crop},cas=strength=0.45,unsharp=5:5:0.40:3:3:0.15"


def export_vertical_clip(
    *,
    video_path: Path,
    output_path: Path,
    start: float,
    end: float,
    has_audio: bool = True,
    keep_segments: list[tuple[float, float]] | None = None,
    ass_path: Path | None = None,
    keep_original_aspect: bool = False,
    aspect_ratio: str = "16:9",
    crop_position: str = "auto",
    source_width: int = 0,
    source_height: int = 0,
    effects: EffectConfig | None = None,
    mute_windows: list[tuple[float, float]] | None = None,
    use_gpu: bool = False,
    use_full_range: bool = False,
    preset: str = "veryfast",
) -> float:
    """Render an MP4 clip (1080p, 2K 1440p, or 4K UHD 2160p) with true upscaling, smart reframe, effects, cuts, and ASS burn-in.

    Returns the expected output duration in seconds.
    """
    ffmpeg, _ = ensure_ffmpeg()
    if end <= start + 0.1:
        raise MediaError("Clip end time must be after start time.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    up_target = effects.upscale_target if effects else "none"
    up_engine = effects.upscale_engine if effects else "detail_cas"
    eff_ratio = "original" if (keep_original_aspect or aspect_ratio == "original") else aspect_ratio
    tw, th = resolve_target_dimensions(eff_ratio, up_target, source_width=source_width, source_height=source_height)

    if eff_ratio == "original" and up_target == "none":
        scale_crop = "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
    elif eff_ratio == "original":
        scale_crop = f"scale={tw}:{th}:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1"
    else:
        if crop_position == "left":
            x_expr = "0"
        elif crop_position == "right":
            x_expr = f"(iw-{tw})"
        elif crop_position == "auto":
            frac = detect_subject_x_fraction(video_path, start, end)
            x_expr = f"min(iw-{tw}\\,max(0\\,round((iw-{tw})*{frac:.3f})))"
        else:
            x_expr = f"(iw-{tw})/2"
        scale_crop = (
            f"scale={tw}:{th}:flags=lanczos+accurate_rnd+full_chroma_int:force_original_aspect_ratio=increase,"
            f"crop={tw}:{th}:{x_expr}:(ih-{th})/2,setsar=1"
        )

    scale_crop = _build_upscale_chain(scale_crop, up_target, up_engine)
    ass_filter = f"ass=filename={escape_ffmpeg_filter_path(ass_path)}" if ass_path and ass_path.exists() else None

    segments = [(max(0.0, s), max(0.0, e)) for s, e in (keep_segments or []) if e > s + 0.04]
    use_concat = not use_full_range and (
        len(segments) > 1
        or (len(segments) == 1 and (abs(segments[0][0] - start) > 0.05 or abs(segments[0][1] - end) > 0.05))
    )

    if use_concat:
        expected_duration = sum(e - s for s, e in segments)
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        seek_origin = max(0.0, min(s for s, _ in segments) - 0.5)
        seek_end = max(e for _, e in segments) + 0.5

        for idx, (seg_s, seg_e) in enumerate(segments):
            rel_s = max(0.0, seg_s - seek_origin)
            rel_e = max(rel_s + 0.04, seg_e - seek_origin)
            filter_parts.append(f"[0:v]trim=start={rel_s:.3f}:end={rel_e:.3f},setpts=PTS-STARTPTS[v{idx}]")
            if has_audio:
                filter_parts.append(f"[0:a]atrim=start={rel_s:.3f}:end={rel_e:.3f},asetpts=PTS-STARTPTS[a{idx}]")
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")

        if has_audio:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=1[vc][ac]")
        else:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0[vc]")

        v_fx, a_fx, expected_duration = _build_effect_chains(effects, duration=expected_duration, mute_windows=mute_windows)
        v_chain = ",".join([scale_crop, *v_fx, *([ass_filter] if ass_filter else [])])
        filter_parts.append(f"[vc]{v_chain}[vout]")
        if has_audio and a_fx:
            filter_parts.append(f"[ac]{','.join(a_fx)}[aout]")
            a_map = "[aout]"
        else:
            a_map = "[ac]"
        filter_complex = ";".join(filter_parts)

        cmd = [
            ffmpeg,
            "-y",
            "-threads",
            "0",
            "-ss",
            f"{seek_origin:.3f}",
            "-to",
            f"{seek_end:.3f}",
            "-i",
            str(video_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
        ]
        if has_audio:
            cmd.extend(["-map", a_map, "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        else:
            cmd.extend(["-an"])
    else:
        seg_s, seg_e = segments[0] if len(segments) == 1 else (start, end)
        base_dur = max(0.1, seg_e - seg_s)
        v_fx, a_fx, expected_duration = _build_effect_chains(effects, duration=base_dur, mute_windows=mute_windows)
        vf = ",".join([scale_crop, *v_fx, *([ass_filter] if ass_filter else [])])
        cmd = [ffmpeg, "-y", "-threads", "0"]
        if not use_full_range:
            cmd.extend(["-ss", f"{seg_s:.3f}", "-to", f"{seg_e:.3f}"])
        cmd.extend(["-i", str(video_path), "-vf", vf])
        if has_audio:
            if a_fx:
                cmd.extend(["-af", ",".join(a_fx)])
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        else:
            cmd.extend(["-an"])

    is_hi_res = up_target == "1440p"
    encoder = detect_best_h264_encoder() if use_gpu else "libx264"
    if encoder == "h264_nvenc":
        vcodec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18" if is_hi_res else "22"]
    elif encoder == "h264_qsv":
        vcodec_args = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "18" if is_hi_res else "22"]
    elif encoder == "h264_amf":
        vcodec_args = ["-c:v", "h264_amf", "-quality", "quality" if is_hi_res else "speed"]
    else:
        vcodec_args = ["-c:v", "libx264", "-preset", preset or "veryfast", "-crf", "17" if is_hi_res else "20"]

    cmd.extend([
        *vcodec_args,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ])

    logger.info("Running FFmpeg export -> %s (expected %.2fs, encoder=%s, preset=%s)", output_path.name, expected_duration, encoder, preset)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaError(f"FFmpeg export failed: {proc.stderr[-800:].strip()}")
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise MediaError("FFmpeg finished without creating a valid output MP4.")
    return round(expected_duration, 3)


def detect_scene_cuts(
    video_path: Path,
    threshold: float = 0.30,
    max_cuts: int = 250,
    timeout_sec: int = 25,
) -> list[float]:
    """Fast visual scene-change / action-cut detector using FFmpeg downscaled to 160px @ 2fps."""
    try:
        ffmpeg, _ = ensure_ffmpeg()
        if not video_path or not video_path.exists():
            return []
        vf = f"scale=160:-1,fps=2,select='gt(scene,{threshold:.2f})',showinfo"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-an",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec)
        cuts: list[float] = []
        for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr or ""):
            t = round(float(match.group(1)), 2)
            if not cuts or t - cuts[-1] >= 1.5:
                cuts.append(t)
                if len(cuts) >= max_cuts:
                    break
        return cuts
    except Exception as exc:
        logger.debug("Scene cut detection skipped: %s", exc)
        return []


def extract_preview_frame(video_path: Path, timestamp: float, output_jpg: Path) -> Path:
    """Extract a single JPEG frame from a video for thumbnail/visual verification."""
    ffmpeg, _ = ensure_ffmpeg()
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{max(0.0, timestamp):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(output_jpg),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaError(f"Frame extraction failed: {proc.stderr[-400:].strip()}")
    return output_jpg


_YT_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|embed/|shorts/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)


def extract_youtube_id(url: str) -> str | None:
    m = _YT_ID_RE.search(url or "")
    return m.group(1) if m else None


def _parse_vtt_ts(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def _parse_vtt_captions(vtt_text: str) -> list[TranscriptSegment]:
    """Parse WebVTT captions into TranscriptSegments with estimated word timestamps."""
    blocks = re.split(r"\r?\n\r?\n+", vtt_text.strip())
    segments: list[TranscriptSegment] = []
    seen_texts: set[str] = set()
    seg_id = 0
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), -1)
        if ts_idx == -1:
            continue
        ts_line = lines[ts_idx]
        m = re.match(r"([\d:.]+)\s*-->\s*([\d:.]+)", ts_line)
        if not m:
            continue
        start = _parse_vtt_ts(m.group(1))
        end = _parse_vtt_ts(m.group(2))
        if end <= start:
            end = start + 1.5
        raw_text = " ".join(lines[ts_idx + 1 :])
        clean_text = re.sub(r"<[^>]+>", "", raw_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if not clean_text or clean_text in seen_texts:
            continue
        seen_texts.add(clean_text)

        tokens = clean_text.split()
        words: list[WordTimestamp] = []
        if tokens:
            step = max(0.05, (end - start) / len(tokens))
            for i, tok in enumerate(tokens):
                ws = round(start + i * step, 3)
                we = round(min(end, ws + step), 3)
                words.append(WordTimestamp(word=tok, start=ws, end=max(ws + 0.04, we)))
        segments.append(
            TranscriptSegment(
                id=seg_id,
                start=round(start, 3),
                end=round(end, 3),
                text=clean_text,
                words=words,
            )
        )
        seg_id += 1
    return segments


def _parse_json3_captions(data: dict) -> list[TranscriptSegment]:
    """Parse YouTube json3 timedtext into TranscriptSegments with word-level timestamps."""
    events = data.get("events") or []
    segments: list[TranscriptSegment] = []
    seg_id = 0
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        d_dur = float(ev.get("dDurationMs", 2000)) / 1000.0
        t_end = t_start + max(0.3, d_dur)

        words: list[WordTimestamp] = []
        text_parts: list[str] = []
        for idx, s in enumerate(segs):
            raw = (s.get("utf8") or "").replace("\n", " ").strip()
            if not raw:
                continue
            off = float(s.get("tOffsetMs", 0)) / 1000.0
            w_start = t_start + off
            if idx + 1 < len(segs) and "tOffsetMs" in segs[idx + 1]:
                next_off = float(segs[idx + 1]["tOffsetMs"]) / 1000.0
                w_end = max(w_start + 0.08, t_start + next_off)
            else:
                w_end = max(w_start + 0.15, min(t_end, w_start + 0.45))
            for tok in raw.split():
                text_parts.append(tok)
                words.append(
                    WordTimestamp(
                        word=tok,
                        start=round(w_start, 3),
                        end=round(w_end, 3),
                    )
                )

        full_text = " ".join(text_parts).strip()
        if not full_text:
            continue
        if segments and full_text == segments[-1].text:
            continue
        # Merge very short fragments into natural sentence-like segments (~4-10s)
        if segments and (t_start - segments[-1].end) < 0.8 and len(segments[-1].text) < 90 and not segments[-1].text.endswith((".", "!", "?")):
            prev = segments[-1]
            prev.end = round(max(prev.end, t_end), 3)
            prev.text = f"{prev.text} {full_text}".strip()
            prev.words.extend(words)
        else:
            segments.append(
                TranscriptSegment(
                    id=seg_id,
                    start=round(t_start, 3),
                    end=round(t_end, 3),
                    text=full_text,
                    words=words,
                )
            )
            seg_id += 1
    return segments


def heatmap_to_audio_analysis(
    heatmap: list[dict],
    segments: list[TranscriptSegment],
    duration: float,
) -> AudioAnalysis:
    """Convert YouTube Most Replayed heatmap into AudioAnalysis and tag transcript segments."""
    if not heatmap:
        return AudioAnalysis()

    energy_curve: list[dict[str, float | str]] = []
    raised: list[tuple[float, float, float]] = []
    for pt in heatmap:
        s = float(pt.get("start_time", 0.0))
        e = float(pt.get("end_time", s + 1.0))
        val = max(0.0, min(1.0, float(pt.get("value", 0.0))))
        lbl = "raised_voice" if val >= 0.65 else "normal"
        energy_curve.append({"t": round(s, 2), "e": round(val, 3), "label": lbl})
        if val >= 0.65:
            raised.append((round(s, 2), round(e, 2), round(val * 100.0, 1)))

    for seg in segments:
        overlapping = [
            float(pt.get("value", 0.0))
            for pt in heatmap
            if float(pt.get("start_time", 0.0)) < seg.end and float(pt.get("end_time", 0.0)) > seg.start
        ]
        if overlapping:
            peak = max(overlapping)
            seg.energy_score = round(peak, 3)
            if peak >= 0.75:
                seg.tags.append("MOST REPLAYED")
            elif peak >= 0.55:
                seg.tags.append("HIGH ENERGY")

    return AudioAnalysis(
        baseline_rms_db=-24.0,
        peak_rms_db=-6.0,
        silences=[],
        raised_voices=raised,
        laughter=[],
        energy_curve=energy_curve,
    )


def fetch_youtube_analysis(url: str, preferred_language: str = "auto", cancel_event: threading.Event | None = None) -> dict:
    """Analyze a YouTube/video link WITHOUT downloading video or audio bytes.

    Fetches metadata, chapters, Most Replayed heatmap, and captions (json3/vtt).
    """
    try:
        import httpx
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp and httpx are required for URL analysis.") from exc

    if cancel_event and cancel_event.is_set():
        raise MediaCancelled("Cancelled.")

    cleaned = _validate_url(url)
    opts = _yt_dlp_base_opts(label="YouTube Analysis", concurrency=1, cancel_event=cancel_event)
    opts.pop("progress_hooks", None)
    opts["skip_download"] = True

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned, download=False) or {}
    except Exception as exc:
        raise MediaError(f"Could not analyze video link: {exc}") from exc

    if cancel_event and cancel_event.is_set():
        raise MediaCancelled("Cancelled.")

    # Pick best English or Hindi caption track only (no ES/FR/JA/DE)
    sub_sources = [info.get("subtitles") or {}, info.get("automatic_captions") or {}]
    chosen_lang: str | None = None
    chosen_track: dict | None = None
    pref = (preferred_language or "auto").strip().lower()
    if pref == "hi":
        lang_priority = ["hi", "hi-IN", "en", "en-US", "en-GB", "en-orig"]
    else:
        lang_priority = ["en", "en-US", "en-GB", "en-orig", "hi", "hi-IN"]

    for src in sub_sources:
        if not src:
            continue
        candidate_langs = [l for l in lang_priority if l in src] + [
            l for l in src.keys()
            if (l.startswith("en") or l.startswith("hi")) and l not in lang_priority
        ]
        for lang in candidate_langs:
            formats = src.get(lang) or []
            for ext in ("json3", "vtt"):
                match = next((f for f in formats if f.get("ext") == ext and f.get("url")), None)
                if match:
                    chosen_lang = lang
                    chosen_track = match
                    break
            if chosen_track:
                break
        if chosen_track:
            break

    segments: list[TranscriptSegment] = []
    if chosen_track:
        try:
            resp = httpx.get(chosen_track["url"], timeout=20.0, follow_redirects=True)
            if resp.status_code == 200:
                if chosen_track.get("ext") == "json3":
                    segments = _parse_json3_captions(resp.json())
                else:
                    segments = _parse_vtt_captions(resp.text)
        except Exception as exc:
            logger.warning("Caption fetch/parse failed (%s); will fall back if needed.", exc)

    return {
        "youtube_id": info.get("id") or extract_youtube_id(cleaned),
        "title": info.get("title") or "YouTube Video",
        "duration": float(info.get("duration") or 0.0),
        "width": int(info.get("width") or 1920),
        "height": int(info.get("height") or 1080),
        "fps": float(info.get("fps") or 30.0),
        "channel": info.get("channel") or info.get("uploader") or "",
        "chapters": info.get("chapters") or [],
        "heatmap": info.get("heatmap") or [],
        "language": chosen_lang or info.get("language") or "en",
        "segments": segments,
    }


def download_clip_segment(
    url: str,
    dest_dir: Path,
    start: float,
    end: float,
    max_height: int = 1440,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download ONLY a specific [start, end] time range via direct stream FFmpeg seek (with reliable fallback)."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaError("yt-dlp is not installed.") from exc

    ffmpeg, _ = ensure_ffmpeg()
    cleaned = _validate_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cap = min(1440, max(144, int(max_height)))
    out_mp4 = dest_dir / "clip_slice.mp4"
    seg_s = max(0.0, float(start))
    seg_dur = max(1.0, float(end) - seg_s)

    opts = _yt_dlp_base_opts(label="Stream URL lookup", concurrency=1, cancel_event=cancel_event)
    opts.pop("progress_hooks", None)
    opts["format"] = (
        f"best[height<={cap}][protocol^=https][ext=mp4]/"
        f"best[height<={cap}][ext=mp4]/"
        f"best[height<=1080][ext=mp4]/"
        f"best[height<=720][ext=mp4]/"
        f"best[height<={cap}]/best"
    )

    stream_url: str | None = None
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned, download=False) or {}
            stream_url = info.get("url")
            if not stream_url and info.get("requested_formats"):
                stream_url = info["requested_formats"][0].get("url")
    except Exception as exc:
        logger.warning("Direct stream URL lookup failed (%s); trying fallback download.", exc)

    if stream_url:
        cmd = [
            ffmpeg, "-y",
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
            "-ss", f"{seg_s:.3f}",
            "-i", stream_url,
            "-t", f"{seg_dur:.3f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
        if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            return out_mp4
        logger.warning("Direct FFmpeg stream seek failed (%s); falling back to compact download+cut.", proc.stderr[-200:])

    # Reliable fallback: download compact single-stream MP4 then cut locally
    dl_opts = _yt_dlp_base_opts(label="Downloading slice source", concurrency=4, cancel_event=cancel_event)
    dl_opts["format"] = f"best[height<=720][ext=mp4]/best[height<=720]/best"
    dl_opts["outtmpl"] = str(dest_dir / "full_fb.%(ext)s")
    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.extract_info(cleaned, download=True)
    except Exception as exc:
        raise MediaError(f"Failed to fetch clip preview stream: {exc}") from exc

    fb_files = sorted(
        (p for p in dest_dir.glob("full_fb.*") if p.is_file() and not p.name.endswith(".part")),
        key=lambda p: -p.stat().st_size,
    )
    if not fb_files:
        raise MediaError("Slice fallback download produced no media file.")
    fb_src = fb_files[0]
    cut_cmd = [
        ffmpeg, "-y",
        "-ss", f"{seg_s:.3f}",
        "-i", str(fb_src),
        "-t", f"{seg_dur:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cut_cmd, capture_output=True, text=True, check=False, timeout=90)
    fb_src.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise MediaError(f"Clip slice cut failed: {proc.stderr[-400:]}")
    return out_mp4
