"""FastAPI backend for ClipForge — local vertical short clip studio."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import mimetypes
import re
import shutil
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.audio_signals import (
    analyze_audio_signals,
    annotate_segments_with_audio,
    compute_keep_segments,
    flag_filler_words,
    remap_words_to_kept_segments,
)
from app.captions import (
    build_ass_subtitles,
    build_srt_subtitles,
    build_vtt_subtitles,
    list_available_fonts,
    write_ass_file,
)
from app.config import PROJECT_ROOT, Settings, load_settings, save_env_settings
from app.llm import (
    LLMError,
    _classify_clip_category,
    build_content_analysis,
    fetch_web_topic_context,
    generate_clip_metadata,
    pick_clips,
    run_sequential_content_analysis,
    sanitize_words_for_safety,
    slice_words_for_clip,
    test_llm_connection,
)
from app.media import (
    ASPECT_RATIO_DIMENSIONS,
    MediaCancelled,
    MediaError,
    detect_best_h264_encoder,
    detect_scene_cuts,
    download_audio_only,
    download_clip_segment,
    download_video_only,
    ensure_ffmpeg,
    export_vertical_clip,
    extract_audio_wav,
    extract_youtube_id,
    fetch_url_metadata,
    fetch_youtube_analysis,
    heatmap_to_audio_analysis,
    mux_video_and_audio,
    probe_video,
    resolve_target_dimensions,
)
from app.models import (
    AIRotationState,
    AppPreferences,
    ClipCandidate,
    ClipUpdateRequest,
    CustomClipRequest,
    CutConfig,
    EffectConfig,
    ExportRecord,
    ExportRequest,
    JobState,
    Preset,
    PresetCreateRequest,
    RepickRequest,
    SettingsUpdateRequest,
    StartLocalPathJobRequest,
    StartUrlJobRequest,
    VideoInfo,
    WordTimestamp,
    WorkerTaskStatus,
    utc_now_iso,
)
from app.storage import LocalStore
from app.transcribe import TranscriptionCancelled, TranscriptionError, transcribe_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("plotdrop")


def _slugify(value: str, fallback: str = "clip") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return (slug[:48] or fallback)


def _range_file_response(path: Path, request: Request, download_name: str | None = None):
    """Stream a media file with HTTP Range (206 Partial Content) support for instant video seeking."""
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")

    file_size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    range_header = request.headers.get("range")
    headers = {"Accept-Ranges": "bytes"}
    if download_name:
        headers["Content-Disposition"] = f'attachment; filename="{download_name}"'

    if not range_header:
        return FileResponse(path, media_type=content_type, headers=headers)

    match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="Invalid Range header.")

    start_str, end_str = match.groups()
    start = int(start_str) if start_str else 0
    end = int(end_str) if end_str else file_size - 1
    if start >= file_size or start > end:
        raise HTTPException(
            status_code=416,
            detail="Range not satisfiable.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )
    end = min(end, file_size - 1)
    chunk_length = end - start + 1

    def iter_bytes(chunk_size: int = 1024 * 1024):
        with path.open("rb") as f:
            f.seek(start)
            remaining = chunk_length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers.update({
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(chunk_length),
    })
    return StreamingResponse(iter_bytes(), status_code=206, media_type=content_type, headers=headers)


class JobManager:
    """Thread-safe in-memory registry for active video processing jobs and cancel events."""

    def __init__(self, settings: Settings, store: LocalStore):
        self.settings = settings
        self.store = store
        self._lock = threading.RLock()
        self._jobs: dict[str, JobState] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def create(self, job: JobState) -> JobState:
        with self._lock:
            self._jobs[job.id] = job
            self._cancel_events[job.id] = threading.Event()
            return job

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[job_id] = ev
            return ev

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.status not in ("ready", "done", "error"):
                job.status = "cancelled"
                job.stage_message = "Cancelling background workers…"
                job.updated_at = utc_now_iso()
            return True

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def update(self, job_id: str, **fields) -> JobState | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            for k, v in fields.items():
                setattr(job, k, v)
            job.updated_at = utc_now_iso()
            return job

    def set_task(
        self,
        job_id: str,
        task_key: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        overall_status: str | None = None,
        overall_message: str | None = None,
    ) -> None:
        """Atomically update one background worker task and recompute aggregate job progress."""
        weights = {
            "video_download": 0.30,
            "audio_prep": 0.12,
            "transcription": 0.34,
            "audio_signals": 0.08,
            "clip_picking": 0.16,
        }
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            task = job.tasks.get(task_key)
            if not task:
                task = WorkerTaskStatus(label=task_key.replace("_", " ").title())
                job.tasks[task_key] = task
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = round(max(0.0, min(100.0, progress)), 1)
            if message is not None:
                task.message = message

            total_w = 0.0
            done_w = 0.0
            for key, w in weights.items():
                t = job.tasks.get(key)
                if not t or t.status == "skipped":
                    continue
                total_w += w
                done_w += w * (100.0 if t.status == "done" else t.progress)
            if total_w > 0:
                job.progress = round(min(99.0, done_w / total_w), 1)
                if job.estimated_total_sec and job.progress > 3.0:
                    try:
                        started = datetime.fromisoformat(job.created_at).timestamp()
                        elapsed = max(0.5, datetime.now(timezone.utc).timestamp() - started)
                        rate_eta = elapsed * (100.0 - job.progress) / job.progress
                        est_eta = max(0.0, job.estimated_total_sec * (1.0 - job.progress / 100.0))
                        job.eta_sec = round(0.6 * rate_eta + 0.4 * est_eta, 1)
                    except Exception:
                        pass
                elif job.estimated_total_sec:
                    job.eta_sec = round(job.estimated_total_sec, 1)
            if overall_status and job.status not in ("ready", "error", "done", "cancelled"):
                job.status = overall_status
            if overall_message and job.status not in ("ready", "error", "done", "cancelled"):
                job.stage_message = overall_message
            job.updated_at = utc_now_iso()

    def remove(self, job_id: str) -> JobState | None:
        with self._lock:
            self._cancel_events.pop(job_id, None)
            return self._jobs.pop(job_id, None)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or load_settings()
    store = LocalStore(settings)
    jobs = JobManager(settings, store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        removed = store.clear_temp_dir()
        logger.info("Startup cleanup cleared %d leftover temp item(s) from %s", removed, settings.temp_dir)
        yield

    app = FastAPI(title="PlotDrop", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.jobs = jobs
    _preview_locks_guard = threading.Lock()
    _preview_locks: dict[str, threading.Lock] = {}

    def _get_preview_lock(key: str) -> threading.Lock:
        with _preview_locks_guard:
            if key not in _preview_locks:
                _preview_locks[key] = threading.Lock()
            return _preview_locks[key]

    def _resolve_target_height(quality: str | None) -> int:
        q = (quality or "auto").strip().lower()
        if q in ("1440", "1080", "720", "480"):
            return int(q)
        return min(1440, max(720, settings.max_download_height))

    # ------------------------------------------------------------------
    # Pipeline Runner (runs in background thread)
    # ------------------------------------------------------------------
    def _build_initial_tasks(source_type: str, mode: str, no_download: bool = False) -> dict[str, WorkerTaskStatus]:
        co = mode == "captions_only"
        skip_dl = source_type != "url" or no_download
        tasks = {
            "video_download": WorkerTaskStatus(
                label="Video Download",
                status="skipped" if skip_dl else "pending",
                progress=100.0 if skip_dl else 0.0,
                message=(
                    "Skipped (analyze-only — no video downloaded)"
                    if (source_type == "url" and no_download)
                    else ("Queued…" if source_type == "url" else "Using local video")
                ),
            ),
            "audio_prep": WorkerTaskStatus(
                label="YouTube Captions" if (source_type == "url" and no_download) else "Audio Prep",
                status="pending",
                progress=0.0,
                message="Waiting…",
            ),
            "transcription": WorkerTaskStatus(
                label="Transcription",
                status="pending",
                progress=0.0,
                message="Waiting for audio…",
            ),
            "audio_signals": WorkerTaskStatus(
                label="Audio Signals",
                status="skipped" if co else "pending",
                progress=100.0 if co else 0.0,
                message="Skipped in Captions Only mode" if co else "Waiting for audio…",
            ),
            "clip_picking": WorkerTaskStatus(
                label="Clip Picker",
                status="skipped" if co else "pending",
                progress=100.0 if co else 0.0,
                message="Skipped in Captions Only mode" if co else "Waiting for transcript…",
            ),
        }
        return tasks

    def _run_pipeline(job_id: str) -> None:
        job = jobs.get(job_id)
        if not job:
            return
        cancel_ev = jobs.get_cancel_event(job_id)
        is_co = job.mode == "captions_only"

        jobs.update(job_id, tasks=_build_initial_tasks(job.source_type, job.mode, job.no_download))

        try:
            job_temp = store.create_job_temp_dir(job_id)
            jobs.update(job_id, temp_dir=str(job_temp))
            job_settings, active_ai_profile = store.select_effective_ai_profile(settings)
            if active_ai_profile:
                logger.info("Job %s using AI profile: %s (%s:%s)", job_id, active_ai_profile.name, job_settings.llm_provider, job_settings.llm_model)

            prefs = store.get_preferences()
            preset = store.get_preset(job.preset_id) if job.preset_id else None
            cap_style = preset.caption_style if preset else prefs.default_caption_style
            wm_cfg = (preset.watermark if preset else prefs.default_watermark).model_copy(deep=True)
            if job.logo_text.strip():
                wm_cfg.enabled = True
                if not wm_cfg.text.strip():
                    wm_cfg.text = job.logo_text.strip()
            else:
                wm_cfg.enabled = False
            cut_cfg = preset.cuts if preset else prefs.default_cuts

            if job.source_type == "url" and job.no_download:
                url = job.source_url or ""
                jobs.set_task(
                    job_id,
                    "audio_prep",
                    status="running",
                    progress=15.0,
                    message="Fetching YouTube metadata, heatmap & captions (no video download)…",
                    overall_status="preparing",
                    overall_message="Analyzing YouTube video without downloading…",
                )
                yt_data = fetch_youtube_analysis(url, preferred_language=job.audio_language, cancel_event=cancel_ev)
                est_duration = float(yt_data.get("duration") or 0.0)
                title = yt_data.get("title") or "YouTube Video"
                yt_id = yt_data.get("youtube_id") or extract_youtube_id(url)
                chapters = yt_data.get("chapters") or []
                heatmap = yt_data.get("heatmap") or []
                info = VideoInfo(
                    title=title,
                    duration=est_duration,
                    width=int(yt_data.get("width") or 1920),
                    height=int(yt_data.get("height") or 1080),
                    fps=float(yt_data.get("fps") or 30.0),
                    has_audio=True,
                )
                est_total = 6.0 if not yt_data.get("segments") is False else max(15.0, est_duration * 0.15)
                jobs.update(
                    job_id,
                    source_label=title,
                    youtube_id=yt_id,
                    chapters=chapters,
                    video_info=info,
                    estimated_total_sec=est_total,
                    eta_sec=est_total,
                )
                segments = yt_data.get("segments") or []
                lang = yt_data.get("language") or "en"
                lang_prob = 1.0

                if segments:
                    jobs.set_task(
                        job_id,
                        "audio_prep",
                        status="done",
                        progress=100.0,
                        message=f"Fetched YouTube captions ({len(segments)} segments · {lang}).",
                    )
                    jobs.set_task(
                        job_id,
                        "transcription",
                        status="done",
                        progress=100.0,
                        message=f"Using YouTube transcript ({len(segments)} segments · no download).",
                    )
                    analysis = heatmap_to_audio_analysis(heatmap, segments, est_duration)
                    if not is_co:
                        jobs.set_task(
                            job_id,
                            "audio_signals",
                            status="done",
                            progress=100.0,
                            message=(
                                f"YouTube heatmap: {len(analysis.raised_voices)} peak(s)"
                                if heatmap
                                else "Transcript-only analysis (no heatmap)"
                            ),
                        )
                else:
                    # Fallback if video has no captions at all: download compact audio-only (still no video download)
                    jobs.set_task(
                        job_id,
                        "audio_prep",
                        status="running",
                        progress=35.0,
                        message="No YouTube captions found — downloading compact audio-only stream…",
                        overall_status="downloading",
                        overall_message="No captions on video — fetching audio-only for Whisper…",
                    )
                    audio_src, _ = download_audio_only(
                        url,
                        job_temp,
                        concurrency=settings.download_concurrency,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id, "audio_prep", status="running", progress=35.0 + p * 0.45, message=m
                        ),
                        cancel_event=cancel_ev,
                    )
                    audio_wav = extract_audio_wav(
                        audio_src,
                        job_temp / "audio.wav",
                        duration=est_duration,
                        cancel_event=cancel_ev,
                    )
                    jobs.update(job_id, audio_path=str(audio_wav))
                    jobs.set_task(job_id, "audio_prep", status="done", progress=100.0, message="16 kHz audio ready.")
                    jobs.set_task(
                        job_id,
                        "transcription",
                        status="running",
                        progress=5.0,
                        message="Transcribing audio…",
                        overall_status="transcribing",
                        overall_message="Transcribing audio…",
                    )
                    segments, lang, lang_prob = transcribe_audio(
                        audio_wav,
                        est_duration,
                        settings,
                        lambda p, m: jobs.set_task(
                            job_id, "transcription", status="running", progress=p, message=m
                        ),
                        cancel_ev,
                        preferred_language=job.audio_language,
                        enhance_audio=(job.audio_mode != "original"),
                    )
                    jobs.set_task(
                        job_id,
                        "transcription",
                        status="done",
                        progress=100.0,
                        message=f"Done ({len(segments)} segments · {lang}).",
                    )
                    analysis = analyze_audio_signals(audio_wav) if not is_co else None
                    if not is_co and analysis:
                        segments = annotate_segments_with_audio(segments, analysis)
                        jobs.set_task(
                            job_id,
                            "audio_signals",
                            status="done",
                            progress=100.0,
                            message=(
                                f"{len(analysis.raised_voices)} raised · "
                                f"{len(analysis.laughter)} laughter · {len(analysis.silences)} silence(s)"
                            ),
                        )

                if is_co:
                    jobs.update(job_id, segments=segments, language=lang, language_probability=lang_prob)
                    clips = None
                else:
                    for seg in segments:
                        if seg.words:
                            seg.words = flag_filler_words(seg.words)
                    jobs.update(
                        job_id,
                        segments=segments,
                        audio_analysis=analysis,
                        language=lang,
                        language_probability=lang_prob,
                    )
                    feedback = store.get_feedback_examples()
                    pick_dur = est_duration or (max(s.end for s in segments) if segments else 60.0)
                    pre_report = run_sequential_content_analysis(
                        segments=segments,
                        duration=pick_dur,
                        audio_analysis=analysis,
                        chapters=chapters,
                        source_title=title,
                    )
                    jobs.set_task(
                        job_id,
                        "clip_picking",
                        status="running",
                        progress=10.0,
                        message="Selecting clips using Full Content Analysis & category intelligence…",
                        overall_status="picking_clips",
                        overall_message="Selecting clips from Content Analysis…",
                    )
                    clips = pick_clips(
                        segments=segments,
                        duration=pick_dur,
                        settings=job_settings,
                        min_clip_sec=job.min_clip_sec,
                        max_clip_sec=job.max_clip_sec,
                        clip_count=settings.default_clip_count,
                        user_request=job.user_request,
                        target_categories=job.target_categories,
                        feedback_examples=feedback,
                        chapters=chapters,
                        content_analysis=pre_report,
                        default_caption_style=cap_style,
                        default_watermark=wm_cfg,
                        default_cuts=cut_cfg,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id, "clip_picking", status="running", progress=p, message=m
                        ),
                        cancel_event=cancel_ev,
                    )
                    jobs.set_task(
                        job_id,
                        "clip_picking",
                        status="done",
                        progress=100.0,
                        message=f"Selected {len(clips)} clips (no video downloaded).",
                    )

            elif job.source_type == "url":
                ensure_ffmpeg()
                url = job.source_url or ""
                jobs.set_task(
                    job_id,
                    "audio_prep",
                    status="running",
                    progress=2.0,
                    message="Reading video metadata…",
                    overall_status="downloading",
                    overall_message="Reading video metadata…",
                )
                meta = fetch_url_metadata(url, cancel_event=cancel_ev)
                est_duration = float(meta.get("duration") or 0.0)
                title = meta.get("title") or "Downloaded video"
                est_total = max(15.0, est_duration * 0.28)
                jobs.update(
                    job_id,
                    source_label=title,
                    youtube_id=extract_youtube_id(url),
                    estimated_total_sec=est_total,
                    eta_sec=est_total,
                    video_info=VideoInfo(
                        title=title,
                        duration=est_duration,
                        width=int(meta.get("width") or 0),
                        height=int(meta.get("height") or 0),
                    ),
                )

                # Run highest quality video download (up to 1440p -> 1080p -> 720p) IN PARALLEL with audio -> transcribe -> signals -> LLM!
                target_h = _resolve_target_height(job.video_quality)

                def _video_worker() -> tuple[Path, str, bool]:
                    jobs.set_task(
                        job_id,
                        "video_download",
                        status="running",
                        progress=1.0,
                        message=f"Starting parallel up-to-{target_h}p video download…",
                    )
                    res = download_video_only(
                        url,
                        job_temp,
                        max_height=target_h,
                        concurrency=settings.download_concurrency,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id, "video_download", status="running", progress=p, message=m
                        ),
                        cancel_event=cancel_ev,
                    )
                    jobs.set_task(job_id, "video_download", status="done", progress=100.0, message="Video stream ready.")
                    return res

                def _audio_prep_worker() -> tuple[Path, Path]:
                    jobs.set_task(
                        job_id,
                        "audio_prep",
                        status="running",
                        progress=8.0,
                        message="Downloading compact audio stream first…",
                        overall_status="downloading",
                        overall_message="Downloading audio first so analysis starts immediately…",
                    )
                    audio_src, _ = download_audio_only(
                        url,
                        job_temp,
                        concurrency=settings.download_concurrency,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id, "audio_prep", status="running", progress=8.0 + p * 0.62, message=m
                        ),
                        cancel_event=cancel_ev,
                    )
                    wav_path = extract_audio_wav(
                        audio_src,
                        job_temp / "audio.wav",
                        duration=est_duration,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id,
                            "audio_prep",
                            status="running",
                            progress=70.0 + p * 0.30,
                            message=m,
                            overall_status="preparing",
                            overall_message=m,
                        ),
                        cancel_event=cancel_ev,
                    )
                    jobs.update(job_id, audio_path=str(wav_path))
                    jobs.set_task(job_id, "audio_prep", status="done", progress=100.0, message="16 kHz audio ready.")
                    return audio_src, wav_path

                pool = ThreadPoolExecutor(max_workers=4)
                try:
                    # Download compact audio FIRST so YouTube doesn't throttle audio+video competing streams
                    aud_fut = pool.submit(_audio_prep_worker)
                    try:
                        audio_src, audio_wav = aud_fut.result()
                    except Exception:
                        cancel_ev.set()
                        raise

                    if cancel_ev.is_set():
                        raise MediaCancelled("Cancelled.")

                    # Now start full video download in background while CPU runs Whisper + Signals + Clip Picker!
                    vid_fut = pool.submit(_video_worker)

                    # Launch CPU transcription AND audio signal analysis IN PARALLEL while video keeps downloading!
                    jobs.set_task(
                        job_id,
                        "transcription",
                        status="running",
                        progress=2.0,
                        message="Starting parallel transcription…",
                        overall_status="transcribing",
                        overall_message="Transcribing audio while video downloads in background…",
                    )
                    sig_fut = None
                    if not is_co:
                        jobs.set_task(
                            job_id,
                            "audio_signals",
                            status="running",
                            progress=15.0,
                            message="Analyzing raised voices, laughter & silences…",
                        )
                        sig_fut = pool.submit(analyze_audio_signals, audio_wav)

                    trans_fut = pool.submit(
                        transcribe_audio,
                        audio_wav,
                        est_duration,
                        settings,
                        lambda p, m: jobs.set_task(
                            job_id,
                            "transcription",
                            status="running",
                            progress=p,
                            message=m,
                            overall_status="transcribing",
                            overall_message=m,
                        ),
                        cancel_ev,
                        job.audio_language,
                        job.audio_mode != "original",
                    )

                    try:
                        segments, lang, lang_prob = trans_fut.result()
                        jobs.set_task(
                            job_id,
                            "transcription",
                            status="done",
                            progress=100.0,
                            message=f"Done ({len(segments)} segments · {lang}).",
                        )
                        analysis = None
                        if sig_fut is not None:
                            analysis = sig_fut.result()
                            jobs.set_task(
                                job_id,
                                "audio_signals",
                                status="done",
                                progress=100.0,
                                message=(
                                    f"{len(analysis.raised_voices)} raised · "
                                    f"{len(analysis.laughter)} laughter · {len(analysis.silences)} silence(s)"
                                ),
                            )
                    except Exception:
                        cancel_ev.set()
                        raise

                    if is_co:
                        jobs.update(job_id, segments=segments, language=lang, language_probability=lang_prob)
                        clips = None
                    else:
                        segments = annotate_segments_with_audio(segments, analysis)
                        for seg in segments:
                            if seg.words:
                                seg.words = flag_filler_words(seg.words)
                        jobs.update(
                            job_id,
                            segments=segments,
                            audio_analysis=analysis,
                            language=lang,
                            language_probability=lang_prob,
                        )
                        # Run parallel LLM chunks right away while video stream finishes downloading!
                        feedback = store.get_feedback_examples()
                        pick_dur = est_duration or max(s.end for s in segments)
                        pre_report = run_sequential_content_analysis(
                            segments=segments,
                            duration=pick_dur,
                            audio_analysis=analysis,
                            source_title=title,
                        )
                        jobs.set_task(
                            job_id,
                            "clip_picking",
                            status="running",
                            progress=5.0,
                            message="Running Content-Analysis-guided clip selection…",
                            overall_status="picking_clips",
                            overall_message="Picking clips from Content Analysis while video finishes…",
                        )
                        try:
                            clips = pick_clips(
                                segments=segments,
                                duration=pick_dur,
                                settings=job_settings,
                                min_clip_sec=job.min_clip_sec,
                                max_clip_sec=job.max_clip_sec,
                                clip_count=settings.default_clip_count,
                                user_request=job.user_request,
                                target_categories=job.target_categories,
                                feedback_examples=feedback,
                                content_analysis=pre_report,
                                default_caption_style=cap_style,
                                default_watermark=wm_cfg,
                                default_cuts=cut_cfg,
                                progress_cb=lambda p, m: jobs.set_task(
                                    job_id, "clip_picking", status="running", progress=p, message=m
                                ),
                                cancel_event=cancel_ev,
                            )
                        except Exception:
                            cancel_ev.set()
                            raise
                        jobs.set_task(
                            job_id,
                            "clip_picking",
                            status="done",
                            progress=100.0,
                            message=f"Selected {len(clips)} clips.",
                        )

                    def _attach_downloaded_video(fut) -> None:
                        if cancel_ev.is_set() or not job_temp.exists():
                            return
                        try:
                            video_only_path, vid_title, has_embedded_audio = fut.result()
                            if cancel_ev.is_set() or not job_temp.exists():
                                return
                            if has_embedded_audio:
                                final_video_path = video_only_path
                            else:
                                final_video_path = mux_video_and_audio(
                                    video_only_path,
                                    audio_src,
                                    job_temp / "source.mp4",
                                    cancel_event=cancel_ev,
                                )
                                video_only_path.unlink(missing_ok=True)
                                audio_src.unlink(missing_ok=True)
                            v_info = probe_video(final_video_path)
                            v_info.title = title or vid_title or "Downloaded video"
                            jobs.update(job_id, video_path=str(final_video_path), source_label=v_info.title, video_info=v_info)
                            jobs.set_task(job_id, "video_download", status="done", progress=100.0, message="Full video ready.")
                        except Exception as exc:
                            logger.warning("Background video download skipped for %s: %s", job_id, exc)
                            jobs.set_task(job_id, "video_download", status="skipped", message="Using fast stream preview instead.")

                    # Mark workspace ready IMMEDIATELY instead of blocking on a large video download!
                    if vid_fut.done():
                        _attach_downloaded_video(vid_fut)
                    else:
                        info = VideoInfo(
                            title=title,
                            duration=est_duration,
                            width=int(meta.get("width") or 1920),
                            height=int(meta.get("height") or 1080),
                            has_audio=True,
                        )
                        jobs.update(job_id, source_label=title, video_info=info)
                        jobs.set_task(
                            job_id,
                            "video_download",
                            status="running",
                            message="Downloading in background (clips are ready now)…",
                        )
                        vid_fut.add_done_callback(_attach_downloaded_video)
                finally:
                    # Do not block waiting for an in-flight video download
                    pool.shutdown(wait=False)

            else:
                if not job.video_path or not Path(job.video_path).exists():
                    raise MediaError("Source video file could not be found.")
                video_path = Path(job.video_path)
                jobs.set_task(
                    job_id,
                    "audio_prep",
                    status="running",
                    progress=5.0,
                    message="Inspecting metadata & extracting audio…",
                    overall_status="preparing",
                    overall_message="Inspecting video metadata & extracting audio…",
                )
                info = probe_video(video_path)
                info.title = job.source_label or video_path.stem
                est_total = max(8.0, info.duration * 0.22)
                jobs.update(job_id, video_info=info, estimated_total_sec=est_total, eta_sec=est_total)
                if not info.has_audio:
                    raise MediaError("This video has no audio track to transcribe.")

                audio_wav = extract_audio_wav(
                    video_path,
                    job_temp / "audio.wav",
                    duration=info.duration,
                    progress_cb=lambda p, m: jobs.set_task(
                        job_id,
                        "audio_prep",
                        status="running",
                        progress=10.0 + p * 0.90,
                        message=m,
                        overall_status="preparing",
                        overall_message=m,
                    ),
                    cancel_event=cancel_ev,
                )
                jobs.update(job_id, audio_path=str(audio_wav))
                jobs.set_task(job_id, "audio_prep", status="done", progress=100.0, message="16 kHz audio ready.")

                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs.set_task(
                        job_id,
                        "transcription",
                        status="running",
                        progress=2.0,
                        message="Starting parallel transcription…",
                        overall_status="transcribing",
                        overall_message="Transcribing audio with parallel CPU workers…",
                    )
                    sig_fut = None
                    if not is_co:
                        jobs.set_task(
                            job_id,
                            "audio_signals",
                            status="running",
                            progress=15.0,
                            message="Analyzing raised voices, laughter & silences…",
                        )
                        sig_fut = pool.submit(analyze_audio_signals, audio_wav)

                    trans_fut = pool.submit(
                        transcribe_audio,
                        audio_wav,
                        info.duration,
                        settings,
                        lambda p, m: jobs.set_task(
                            job_id,
                            "transcription",
                            status="running",
                            progress=p,
                            message=m,
                            overall_status="transcribing",
                            overall_message=m,
                        ),
                        cancel_ev,
                        job.audio_language,
                        job.audio_mode != "original",
                    )
                    try:
                        segments, lang, lang_prob = trans_fut.result()
                        jobs.set_task(
                            job_id,
                            "transcription",
                            status="done",
                            progress=100.0,
                            message=f"Done ({len(segments)} segments · {lang}).",
                        )
                        analysis = None
                        if sig_fut is not None:
                            analysis = sig_fut.result()
                            jobs.set_task(
                                job_id,
                                "audio_signals",
                                status="done",
                                progress=100.0,
                                message=(
                                    f"{len(analysis.raised_voices)} raised · "
                                    f"{len(analysis.laughter)} laughter · {len(analysis.silences)} silence(s)"
                                ),
                            )
                    except Exception:
                        cancel_ev.set()
                        raise

                if is_co:
                    jobs.update(job_id, segments=segments, language=lang, language_probability=lang_prob)
                    clips = None
                else:
                    segments = annotate_segments_with_audio(segments, analysis)
                    for seg in segments:
                        if seg.words:
                            seg.words = flag_filler_words(seg.words)
                    jobs.update(
                        job_id,
                        segments=segments,
                        audio_analysis=analysis,
                        language=lang,
                        language_probability=lang_prob,
                    )
                    feedback = store.get_feedback_examples()
                    scene_cuts = detect_scene_cuts(video_path) if not is_co else []
                    pre_report = run_sequential_content_analysis(
                        segments=segments,
                        duration=info.duration,
                        audio_analysis=analysis,
                        source_title=info.title,
                    )
                    jobs.set_task(
                        job_id,
                        "clip_picking",
                        status="running",
                        progress=5.0,
                        message="Running Content-Analysis-guided clip selection…",
                        overall_status="picking_clips",
                        overall_message="Selecting best clips using Full Content Analysis…",
                    )
                    clips = pick_clips(
                        segments=segments,
                        duration=info.duration,
                        settings=job_settings,
                        min_clip_sec=job.min_clip_sec,
                        max_clip_sec=job.max_clip_sec,
                        clip_count=settings.default_clip_count,
                        user_request=job.user_request,
                        target_categories=job.target_categories,
                        feedback_examples=feedback,
                        content_analysis=pre_report,
                        scene_cuts=scene_cuts,
                        default_caption_style=cap_style,
                        default_watermark=wm_cfg,
                        default_cuts=cut_cfg,
                        progress_cb=lambda p, m: jobs.set_task(
                            job_id,
                            "clip_picking",
                            status="running",
                            progress=p,
                            message=m,
                            overall_status="picking_clips",
                            overall_message=m,
                        ),
                        cancel_event=cancel_ev,
                    )
                    jobs.set_task(
                        job_id,
                        "clip_picking",
                        status="done",
                        progress=100.0,
                        message=f"Selected {len(clips)} clips.",
                    )

            if is_co:
                full_words: list[WordTimestamp] = []
                for seg in segments:
                    if seg.words:
                        full_words.extend(seg.words)
                    else:
                        tokens = seg.text.split()
                        if tokens:
                            step = max(0.05, (seg.end - seg.start) / len(tokens))
                            for idx, tok in enumerate(tokens):
                                ws = seg.start + idx * step
                                full_words.append(WordTimestamp(word=tok, start=round(ws, 3), end=round(ws + step, 3)))
                full_clip = ClipCandidate(
                    id=uuid.uuid4().hex[:10],
                    start=0.0,
                    end=round(info.duration, 3),
                    orig_start=0.0,
                    orig_end=round(info.duration, 3),
                    title=info.title or job.source_label,
                    score=100.0,
                    reason="Full video captioned at original length and aspect ratio (clip picking skipped).",
                    hook_text=" ".join(w.word for w in full_words[:10]).strip(),
                    words=full_words,
                    caption_style=cap_style.model_copy(deep=True),
                    watermark=wm_cfg.model_copy(deep=True),
                    cuts=CutConfig(remove_silences=False, remove_fillers=False),
                )
                jobs.update(
                    job_id,
                    clips=[full_clip],
                    status="ready",
                    progress=100.0,
                    stage_message=f"Ready — full video transcribed ({lang}), clip picking skipped.",
                    error=None,
                )
            else:
                cur_state = jobs.get(job_id)
                vid_dur = (cur_state.video_info.duration if cur_state and cur_state.video_info else 0.0) or (
                    max((s.end for s in segments), default=0.0)
                )
                report = run_sequential_content_analysis(
                    segments=segments,
                    duration=vid_dur,
                    audio_analysis=cur_state.audio_analysis if cur_state else None,
                    clips=clips or [],
                    chapters=cur_state.chapters if cur_state else [],
                    source_title=(cur_state.video_info.title if cur_state and cur_state.video_info else job.source_label),
                    progress_cb=lambda p, m: jobs.update(job_id, stage_message=m),
                )
                # Apply user's chosen audio enhancement mode to every picked clip
                for c in (clips or []):
                    if job.audio_mode == "clear_voice":
                        c.effects.studio_sound = True
                    elif job.audio_mode == "podcast_boost":
                        c.effects.studio_sound = True
                        c.effects.audio_gain_db = 2.0

                next_ai = store.rotate_ai_profile()
                ai_note = f" · AI rotated → {next_ai.name}" if next_ai else ""
                jobs.update(
                    job_id,
                    clips=clips or [],
                    content_analysis=report,
                    status="ready",
                    progress=100.0,
                    eta_sec=0.0,
                    stage_message=f"Ready — {len(clips or [])} clips selected ({lang}){ai_note}.",
                    error=None,
                )
                # Background web/internet topic enrichment (non-blocking)
                if clips:
                    def _bg_enrich(jid: str, v_title: str) -> None:
                        web_tags = fetch_web_topic_context(v_title)
                        if not web_tags:
                            return
                        cur_job = jobs.get(jid)
                        if not cur_job or not cur_job.clips:
                            return
                        for c in cur_job.clips:
                            for wt in web_tags[:3]:
                                if wt not in c.mood_tags and len(c.mood_tags) < 5:
                                    c.mood_tags.append(wt)
                        if cur_job.content_analysis:
                            cur_job.content_analysis.web_topics = web_tags
                        jobs.update(jid, clips=cur_job.clips, content_analysis=cur_job.content_analysis)

                    threading.Thread(
                        target=_bg_enrich,
                        args=(job_id, (cur_state.video_info.title if cur_state and cur_state.video_info else job.source_label)),
                        daemon=True,
                    ).start()
        except (MediaCancelled, TranscriptionCancelled):
            logger.info("Job %s cancelled by user.", job_id)
            cur = jobs.get(job_id)
            if cur:
                store.cleanup_job_temp(cur)
                if cur.status != "done":
                    jobs.update(job_id, status="cancelled", stage_message="Cancelled — temporary files cleaned up.")
        except (MediaError, TranscriptionError, LLMError) as exc:
            if cancel_ev.is_set():
                cur = jobs.get(job_id)
                if cur:
                    store.cleanup_job_temp(cur)
                    if cur.status != "done":
                        jobs.update(job_id, status="cancelled", stage_message="Cancelled — temporary files cleaned up.")
                return
            logger.error("Job %s failed: %s", job_id, exc)
            jobs.update(job_id, status="error", error=str(exc), stage_message=str(exc))
        except Exception as exc:
            if cancel_ev.is_set():
                return
            logger.exception("Unexpected error in job %s", job_id)
            jobs.update(job_id, status="error", error=f"Unexpected error: {exc}", stage_message="Processing failed.")

    def _launch_job(job: JobState) -> JobState:
        jobs.create(job)
        t = threading.Thread(target=_run_pipeline, args=(job.id,), daemon=True)
        t.start()
        return job

    def _resolve_clip_bounds(min_sec: int, max_sec: int) -> tuple[int, int]:
        lo = max(10, min(min_sec, max_sec))
        hi = max(lo + 5, max_sec)
        return lo, hi

    # ------------------------------------------------------------------
    # Static Frontend
    # ------------------------------------------------------------------
    static_dir = PROJECT_ROOT / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index():
        idx_file = static_dir / "index.html"
        if not idx_file.exists():
            return JSONResponse({"status": "ClipForge API running"})
        return FileResponse(idx_file)

    # ------------------------------------------------------------------
    # Config & Health
    # ------------------------------------------------------------------
    @app.get("/api/config")
    def get_config():
        rot = store.get_ai_rotation()
        active_prof = rot.profiles[rot.active_index] if rot.profiles else None
        return {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "llm_configured": settings.llm_configured,
            "has_api_key": bool(settings.llm_api_key and settings.llm_api_key != "your_api_key_here"),
            "whisper_model": settings.whisper_model,
            "whisper_beam_size": settings.whisper_beam_size,
            "whisper_workers": settings.effective_whisper_workers,
            "cpu_count": settings.effective_cpu_threads,
            "download_concurrency": settings.download_concurrency,
            "export_preset": settings.export_preset,
            "use_gpu_encoder": settings.use_gpu_encoder,
            "gpu_encoder": detect_best_h264_encoder(),
            "auto_rotate_ai": rot.auto_rotate_ai,
            "active_ai_name": active_prof.name if active_prof else "Local Smart Engine",
            "default_min_clip_sec": settings.default_min_clip_sec,
            "default_max_clip_sec": settings.default_max_clip_sec,
            "default_clip_count": settings.default_clip_count,
            "temp_dir": str(settings.temp_dir),
            "export_dir": str(settings.export_dir),
        }

    @app.post("/api/settings")
    def update_runtime_settings(req: SettingsUpdateRequest):
        nonlocal settings
        updates = {
            "LLM_PROVIDER": req.llm_provider.strip().lower(),
            "LLM_MODEL": req.llm_model.strip(),
            "LLM_BASE_URL": req.llm_base_url.strip(),
            "WHISPER_MODEL": req.whisper_model.strip(),
            "EXPORT_PRESET": req.export_preset.strip() or "veryfast",
            "USE_GPU_ENCODER": "true" if req.use_gpu_encoder else "false",
        }
        if req.llm_api_key is not None and req.llm_api_key.strip() and req.llm_api_key.strip() != "••••••••":
            updates["LLM_API_KEY"] = req.llm_api_key.strip()
        settings = save_env_settings(updates)
        app.state.settings = settings
        jobs.settings = settings
        rot = store.sync_primary_profile_from_settings(settings)
        rot.auto_rotate_ai = req.auto_rotate_ai
        store.save_ai_rotation(rot)
        return get_config()

    @app.post("/api/settings/test")
    def test_runtime_settings(req: SettingsUpdateRequest):
        from dataclasses import replace
        test_key = settings.llm_api_key
        if req.llm_api_key is not None and req.llm_api_key.strip() and req.llm_api_key.strip() != "••••••••":
            test_key = req.llm_api_key.strip()
        probe = replace(
            settings,
            llm_provider=req.llm_provider.strip().lower(),
            llm_model=req.llm_model.strip(),
            llm_api_key=test_key,
            llm_base_url=req.llm_base_url.strip().rstrip("/"),
        )
        return test_llm_connection(probe)

    @app.get("/api/ai-rotation")
    def get_ai_rotation():
        rot = store.get_ai_rotation()
        masked = []
        for p in rot.profiles:
            d = p.model_dump()
            d["has_key"] = bool(p.api_key and p.api_key != "your_api_key_here")
            d["api_key"] = ""
            masked.append(d)
        return {"auto_rotate_ai": rot.auto_rotate_ai, "active_index": rot.active_index, "profiles": masked}

    @app.post("/api/ai-rotation")
    def save_ai_rotation(req: AIRotationState):
        cur = store.get_ai_rotation()
        old_keys = {p.id: p.api_key for p in cur.profiles}
        for p in req.profiles:
            if not p.api_key and p.id in old_keys:
                p.api_key = old_keys[p.id]
        saved = store.save_ai_rotation(req)
        return {"auto_rotate_ai": saved.auto_rotate_ai, "active_index": saved.active_index, "count": len(saved.profiles)}

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    @app.get("/api/jobs")
    def list_jobs():
        return [j.model_dump(exclude={"segments"}) for j in jobs.list_jobs()]

    @app.post("/api/jobs/url")
    def start_url_job(req: StartUrlJobRequest):
        if not req.url.strip():
            raise HTTPException(status_code=400, detail="Video URL is required.")
        lo, hi = _resolve_clip_bounds(req.min_clip_sec, req.max_clip_sec)
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            id=job_id,
            source_type="url",
            source_label=req.url.strip(),
            source_url=req.url.strip(),
            youtube_id=extract_youtube_id(req.url.strip()),
            no_download=req.no_download,
            video_quality=req.video_quality,
            audio_language=req.audio_language,
            audio_mode=req.audio_mode,
            logo_text=req.logo_text.strip(),
            user_request=req.user_request.strip(),
            target_categories=req.target_categories,
            mode=req.mode,
            preset_id=req.preset_id,
            min_clip_sec=lo,
            max_clip_sec=hi,
            stage_message="Queued for no-download analysis..." if req.no_download else "Queued for download...",
        )
        return _launch_job(job).model_dump()

    @app.post("/api/jobs/local-path")
    def start_local_path_job(req: StartLocalPathJobRequest):
        raw_path = Path(req.file_path.strip().strip('"').strip("'")).expanduser()
        if not raw_path.exists() or not raw_path.is_file():
            raise HTTPException(status_code=400, detail=f"Local video file not found: {raw_path}")
        lo, hi = _resolve_clip_bounds(req.min_clip_sec, req.max_clip_sec)
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            id=job_id,
            source_type="local_path",
            source_label=raw_path.name,
            video_path=str(raw_path.resolve()),
            user_request=req.user_request.strip(),
            target_categories=req.target_categories,
            mode=req.mode,
            audio_language=req.audio_language,
            audio_mode=req.audio_mode,
            logo_text=req.logo_text.strip(),
            preset_id=req.preset_id,
            min_clip_sec=lo,
            max_clip_sec=hi,
            stage_message="Queued local video (read-only)...",
        )
        return _launch_job(job).model_dump()

    @app.post("/api/jobs/upload")
    async def start_upload_job(
        file: UploadFile = File(...),
        user_request: str = Form(""),
        target_categories: str = Form(""),
        mode: str = Form("clips"),
        audio_language: str = Form("auto"),
        audio_mode: str = Form("clear_voice"),
        logo_text: str = Form("PlotDrop"),
        min_clip_sec: int = Form(20),
        max_clip_sec: int = Form(60),
        preset_id: str | None = Form(None),
    ):
        if not file.filename:
            raise HTTPException(status_code=400, detail="No video file provided.")
        job_mode = "captions_only" if mode == "captions_only" else "clips"
        lo, hi = _resolve_clip_bounds(min_clip_sec, max_clip_sec)
        job_id = uuid.uuid4().hex[:12]
        job_temp = store.create_job_temp_dir(job_id)
        suffix = Path(file.filename).suffix.lower() or ".mp4"
        dest = job_temp / f"source{suffix}"
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    out.write(chunk)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save uploaded copy: {exc}") from exc

        cats_list = [c.strip() for c in target_categories.split(",") if c.strip()]
        job = JobState(
            id=job_id,
            source_type="upload",
            source_label=Path(file.filename).stem,
            video_path=str(dest),
            temp_dir=str(job_temp),
            user_request=user_request.strip(),
            target_categories=cats_list,
            mode=job_mode,
            audio_language="hi" if audio_language == "hi" else ("en" if audio_language == "en" else "auto"),
            audio_mode=audio_mode if audio_mode in ("standard", "clear_voice", "podcast_boost", "original") else "clear_voice",
            logo_text=logo_text.strip(),
            preset_id=preset_id or None,
            min_clip_sec=lo,
            max_clip_sec=hi,
            stage_message="Uploaded working copy (your original file is untouched)...",
        )
        return _launch_job(job).model_dump()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.model_dump()

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request):
        async def event_stream() -> AsyncGenerator[str, None]:
            last_key = ""
            while True:
                if await request.is_disconnected():
                    break
                job = jobs.get(job_id)
                if not job:
                    yield f"data: {json.dumps({'status': 'missing', 'error': 'Job not found'})}\n\n"
                    break
                payload = {
                    "id": job.id,
                    "mode": job.mode,
                    "source_label": job.source_label,
                    "status": job.status,
                    "progress": job.progress,
                    "stage_message": job.stage_message,
                    "error": job.error,
                    "language": job.language,
                    "clip_count": len(job.clips),
                    "tasks": {k: v.model_dump() for k, v in job.tasks.items()},
                }
                key = json.dumps(payload, sort_keys=True)
                if key != last_key:
                    yield f"data: {key}\n\n"
                    last_key = key
                if job.status in ("ready", "error", "done", "cancelled"):
                    break
                await asyncio.sleep(0.4)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/video")
    def stream_job_video(job_id: str, request: Request, download: int = Query(0)):
        job = jobs.get(job_id)
        if not job or not job.video_path or not Path(job.video_path).exists():
            raise HTTPException(status_code=404, detail="Source video is not available yet — use clip preview.")
        vpath = Path(job.video_path)
        if download:
            ext = vpath.suffix or ".mp4"
            fname = f"{_slugify(job.source_label or 'plotdrop-video')}{ext}"
            return FileResponse(
                vpath,
                media_type="video/mp4" if ext.lower() == ".mp4" else "application/octet-stream",
                filename=fname,
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        return _range_file_response(vpath, request)

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/preview-mp4")
    def stream_clip_preview(job_id: str, clip_id: str, request: Request):
        """Serve full video if local/downloaded, or download & cache just the clip slice for reliable preview."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job.video_path and Path(job.video_path).exists():
            return _range_file_response(Path(job.video_path), request)
        if not job.source_url:
            raise HTTPException(status_code=404, detail="No video source available.")
        clip = _find_clip(job, clip_id)
        job_temp = Path(job.temp_dir) if job.temp_dir else store.create_job_temp_dir(job_id)
        cached = job_temp / f"preview_{clip.id}.mp4"
        lock = _get_preview_lock(f"{job_id}:{clip.id}")
        with lock:
            if not cached.exists() or cached.stat().st_size == 0:
                slice_dir = job_temp / f"pv_{clip.id}_{uuid.uuid4().hex[:6]}"
                try:
                    dl = download_clip_segment(
                        job.source_url,
                        slice_dir,
                        start=clip.start,
                        end=clip.end,
                        max_height=min(1080, _resolve_target_height(job.video_quality)),
                    )
                    shutil.move(str(dl), str(cached))
                except MediaError as exc:
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
                finally:
                    shutil.rmtree(slice_dir, ignore_errors=True)
        return _range_file_response(cached, request)

    @app.post("/api/jobs/{job_id}/download-video")
    def download_full_video_on_demand(job_id: str):
        """Download full video into data/temp/<job_id>/ on demand for a no-download YouTube job."""
        job = jobs.get(job_id)
        if not job or not job.source_url:
            raise HTTPException(status_code=404, detail="Job or source URL not found.")
        if job.video_path and Path(job.video_path).exists():
            return {"video_path": job.video_path, "already_downloaded": True}
        job_temp = Path(job.temp_dir) if job.temp_dir else store.create_job_temp_dir(job_id)
        try:
            vid_path, vid_title, has_audio = download_video_only(
                job.source_url,
                job_temp,
                max_height=_resolve_target_height(job.video_quality),
                concurrency=settings.download_concurrency,
            )
            if has_audio:
                final_path = vid_path
            else:
                aud_path, _ = download_audio_only(
                    job.source_url,
                    job_temp,
                    concurrency=settings.download_concurrency,
                )
                final_path = mux_video_and_audio(vid_path, aud_path, job_temp / "source.mp4")
                vid_path.unlink(missing_ok=True)
                aud_path.unlink(missing_ok=True)
            info = probe_video(final_path)
            info.title = (job.video_info.title if job.video_info else None) or vid_title or "Downloaded video"
            jobs.update(job_id, video_path=str(final_path), video_info=info, temp_dir=str(job_temp))
            return {"video_path": str(final_path), "already_downloaded": False, "duration": info.duration}
        except MediaError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Clips
    # ------------------------------------------------------------------
    def _find_clip(job: JobState, clip_id: str) -> ClipCandidate:
        clip = next((c for c in job.clips if c.id == clip_id), None)
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found.")
        return clip

    @app.patch("/api/jobs/{job_id}/clips/{clip_id}")
    def update_clip(job_id: str, clip_id: str, req: ClipUpdateRequest):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        clip = _find_clip(job, clip_id)
        max_dur = job.video_info.duration if job.video_info else max(clip.end, 3600.0)

        if job.mode != "captions_only":
            new_start = clip.start if req.start is None else max(0.0, min(req.start, max_dur - 1.0))
            new_end = clip.end if req.end is None else max(new_start + 1.0, min(req.end, max_dur))
            bounds_changed = abs(new_start - clip.start) > 0.01 or abs(new_end - clip.end) > 0.01
            clip.start = round(new_start, 3)
            clip.end = round(new_end, 3)
        else:
            bounds_changed = False

        if req.words is not None:
            clip.words = req.words
        elif bounds_changed and job.segments:
            all_words = [w for seg in job.segments for w in seg.words]
            clip.words = slice_words_for_clip(all_words, clip.start, clip.end)

        if req.title is not None:
            clip.title = req.title.strip()[:90]
        if req.description is not None:
            clip.description = req.description.strip()[:500]
        if req.category is not None and req.category.strip():
            clip.category = req.category.strip()[:40]
        if req.aspect_ratio is not None:
            clip.aspect_ratio = req.aspect_ratio
        if req.crop_position is not None:
            clip.crop_position = req.crop_position
        if req.effects is not None:
            clip.effects = req.effects
        if req.caption_style is not None:
            clip.caption_style = req.caption_style
        if req.watermark is not None:
            clip.watermark = req.watermark
        if req.cuts is not None:
            clip.cuts = req.cuts
        if req.metadata is not None:
            clip.metadata = req.metadata
        if req.status is not None:
            clip.status = req.status
            if req.status in ("kept", "discarded") and job.mode != "captions_only":
                store.add_history(
                    decision=req.status,
                    title=clip.title,
                    reason=clip.reason,
                    hook_text=clip.hook_text,
                    duration=clip.end - clip.start,
                    score=clip.score,
                    user_request=job.user_request,
                    source_title=job.video_info.title if job.video_info else job.source_label,
                )

        jobs.update(job_id, clips=job.clips)
        return clip.model_dump()

    @app.post("/api/jobs/{job_id}/clips/custom")
    def create_custom_clip(job_id: str, req: CustomClipRequest):
        """Create a custom clip directly from a transcript search timestamp range."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        max_dur = job.video_info.duration if job.video_info else 36000.0
        start = max(0.0, round(req.start, 2))
        end = min(max_dur, max(start + 2.0, round(req.end, 2)))
        all_words = [w for seg in job.segments for w in seg.words]
        clip_words = slice_words_for_clip(all_words, start, end)
        text = " ".join(w.word for w in clip_words).strip()
        if not text:
            text = " ".join(s.text for s in job.segments if s.end > start and s.start < end).strip()
        cat, mood_tags = _classify_clip_category(text, user_request=job.user_request)
        title = req.title.strip()[:70] or (" ".join(text.split()[:8]) or "Custom Clip")
        prefs = store.get_preferences()
        preset = store.get_preset(job.preset_id) if job.preset_id else None
        new_clip = ClipCandidate(
            id=uuid.uuid4().hex[:10],
            start=start,
            end=end,
            orig_start=start,
            orig_end=end,
            title=title,
            description=f"[{cat}] {text[:200]}" if text else "Custom user-selected clip.",
            score=85.0,
            category=cat,
            mood_tags=mood_tags,
            reason="Created manually from Transcript Search.",
            hook_text=" ".join(w.word for w in clip_words[:10]).strip(),
            words=clip_words,
            caption_style=(preset.caption_style if preset else prefs.default_caption_style).model_copy(deep=True),
            watermark=(preset.watermark if preset else prefs.default_watermark).model_copy(deep=True),
            cuts=(preset.cuts if preset else prefs.default_cuts).model_copy(deep=True),
        )
        job.clips.insert(0, new_clip)
        jobs.update(job_id, clips=job.clips)
        return new_clip.model_dump()

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/subtitles")
    def download_clip_subtitles(job_id: str, clip_id: str, fmt: str = Query("srt")):
        """Export standalone .srt or .vtt subtitle file for a clip."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        clip = _find_clip(job, clip_id)
        clip_words = [
            WordTimestamp(
                word=w.word,
                start=max(0.0, w.start - clip.start),
                end=max(0.05, w.end - clip.start),
                probability=w.probability,
                is_filler=w.is_filler,
            )
            for w in clip.words
            if w.end > clip.start + 0.01 and w.start < clip.end - 0.01
        ]
        wpl = clip.caption_style.words_per_line if clip.caption_style else 5
        up = clip.caption_style.uppercase if clip.caption_style else False
        ext = "vtt" if fmt.lower() == "vtt" else "srt"
        content = build_vtt_subtitles(clip_words, wpl, up) if ext == "vtt" else build_srt_subtitles(clip_words, wpl, up)
        fname = f"{_slugify(clip.title)}-{clip.id}.{ext}"
        return StreamingResponse(
            iter([content.encode("utf-8")]),
            media_type="text/vtt" if ext == "vtt" else "application/x-subrip",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.get("/api/jobs/{job_id}/chapters")
    def get_job_chapters(job_id: str):
        """Return YouTube-formatted chapters from video chapters or discovered clip moments."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        def _fmt_ch(sec: float) -> str:
            s = max(0, int(sec))
            h, rem = divmod(s, 3600)
            m, r = divmod(rem, 60)
            return f"{h}:{m:02d}:{r:02d}" if h else f"{m:02d}:{r:02d}"

        items: list[dict] = []
        if job.chapters:
            for ch in job.chapters:
                t = float(ch.get("start_time") or 0.0)
                items.append({"time": t, "timestamp": _fmt_ch(t), "title": str(ch.get("title") or "Chapter")})
        else:
            sorted_clips = sorted(job.clips, key=lambda c: c.start)
            if not sorted_clips or sorted_clips[0].start > 5.0:
                items.append({"time": 0.0, "timestamp": "00:00", "title": "Intro"})
            for c in sorted_clips:
                items.append({"time": c.start, "timestamp": _fmt_ch(c.start), "title": c.title})
        text_block = "\n".join(f"{it['timestamp']} {it['title']}" for it in items)
        return {"chapters": items, "text": text_block}

    @app.get("/api/jobs/{job_id}/download-bundle")
    def download_job_bundle(job_id: str):
        """Download a single .zip containing exported clips, SRT subtitles, chapters, and analysis report."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        job_temp = Path(job.temp_dir) if job.temp_dir else store.create_job_temp_dir(job_id)
        zip_path = job_temp / f"plotdrop-{_slugify(job.source_label)}-{job.id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for c in job.clips:
                for fname in c.exported_files:
                    fp = settings.export_dir / fname
                    if fp.exists():
                        zf.write(fp, arcname=f"clips/{fname}")
                if c.words:
                    clip_words = [
                        WordTimestamp(word=w.word, start=max(0.0, w.start - c.start), end=max(0.05, w.end - c.start))
                        for w in c.words if w.end > c.start and w.start < c.end
                    ]
                    if clip_words:
                        zf.writestr(f"subtitles/{_slugify(c.title)}-{c.id}.srt", build_srt_subtitles(clip_words))
            if job.content_analysis:
                zf.writestr("analysis_report.json", json.dumps(job.content_analysis.model_dump(), indent=2))
            ch_lines = [f"{int(c.start // 60):02d}:{int(c.start % 60):02d} {c.title}" for c in sorted(job.clips, key=lambda x: x.start)]
            if ch_lines:
                zf.writestr("chapters.txt", "\n".join(ch_lines))
        return FileResponse(zip_path, media_type="application/zip", filename=zip_path.name)

    @app.get("/api/fonts")
    def get_fonts():
        return {"fonts": list_available_fonts()}

    @app.get("/api/preferences")
    def get_preferences():
        return store.get_preferences().model_dump()

    @app.put("/api/preferences")
    def save_preferences(prefs: AppPreferences):
        return store.save_preferences(prefs).model_dump()

    @app.get("/api/presets")
    def list_presets():
        return [p.model_dump() for p in store.list_presets()]

    @app.post("/api/presets")
    def create_preset(req: PresetCreateRequest):
        lo, hi = _resolve_clip_bounds(req.min_clip_sec, req.max_clip_sec)
        preset = Preset(
            id=f"preset-{uuid.uuid4().hex[:8]}",
            name=req.name.strip(),
            min_clip_sec=lo,
            max_clip_sec=hi,
            caption_style=req.caption_style,
            watermark=req.watermark,
            cuts=req.cuts,
        )
        return store.save_preset(preset).model_dump()

    @app.put("/api/presets/{preset_id}")
    def update_preset(preset_id: str, req: PresetCreateRequest):
        existing = store.get_preset(preset_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Preset not found.")
        lo, hi = _resolve_clip_bounds(req.min_clip_sec, req.max_clip_sec)
        updated = Preset(
            id=preset_id,
            name=req.name.strip(),
            min_clip_sec=lo,
            max_clip_sec=hi,
            caption_style=req.caption_style,
            watermark=req.watermark,
            cuts=req.cuts,
            created_at=existing.created_at,
        )
        return store.save_preset(updated).model_dump()

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str):
        if not store.delete_preset(preset_id):
            raise HTTPException(status_code=404, detail="Preset not found.")
        return {"deleted": preset_id}

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/metadata")
    def generate_metadata(job_id: str, clip_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        clip = _find_clip(job, clip_id)
        source_title = job.video_info.title if job.video_info else job.source_label
        job_settings, _ = store.select_effective_ai_profile(settings)
        try:
            meta = generate_clip_metadata(
                clip=clip,
                source_title=source_title,
                user_request=job.user_request,
                settings=job_settings,
            )
        except LLMError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        clip.metadata = meta
        jobs.update(job_id, clips=job.clips)
        return meta.model_dump()

    @app.get("/api/history")
    def list_history():
        return [h.model_dump() for h in store.list_history(limit=100)]

    @app.delete("/api/history/{entry_id}")
    def delete_history_entry(entry_id: str):
        if not store.delete_history_entry(entry_id):
            raise HTTPException(status_code=404, detail="History entry not found.")
        return {"deleted": entry_id}

    @app.delete("/api/history")
    def clear_history():
        store.clear_history()
        return {"cleared": True}

    @app.post("/api/jobs/{job_id}/repick")
    def repick_clips(job_id: str, req: RepickRequest):
        job = jobs.get(job_id)
        if not job or not job.segments:
            raise HTTPException(status_code=404, detail="Job transcript not available for re-picking.")
        if job.mode == "captions_only":
            raise HTTPException(status_code=400, detail="Re-picking is disabled in Captions only mode.")
        lo, hi = _resolve_clip_bounds(req.min_clip_sec, req.max_clip_sec)
        prefs = store.get_preferences()
        preset = store.get_preset(job.preset_id) if job.preset_id else None
        feedback = store.get_feedback_examples()
        duration = job.video_info.duration if job.video_info else max(s.end for s in job.segments)
        job_settings, _ = store.select_effective_ai_profile(settings)
        pre_repick = run_sequential_content_analysis(
            segments=job.segments,
            duration=duration,
            audio_analysis=job.audio_analysis,
            chapters=job.chapters,
            source_title=job.video_info.title if job.video_info else job.source_label,
            web_topics=job.content_analysis.web_topics if job.content_analysis else [],
        )
        try:
            new_clips = pick_clips(
                segments=job.segments,
                duration=duration,
                settings=job_settings,
                min_clip_sec=lo,
                max_clip_sec=hi,
                clip_count=settings.default_clip_count,
                user_request=req.user_request.strip(),
                target_categories=req.target_categories or job.target_categories,
                feedback_examples=feedback,
                chapters=job.chapters,
                content_analysis=pre_repick,
                default_caption_style=preset.caption_style if preset else prefs.default_caption_style,
                default_watermark=preset.watermark if preset else prefs.default_watermark,
                default_cuts=preset.cuts if preset else prefs.default_cuts,
            )
        except LLMError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        report = run_sequential_content_analysis(
            segments=job.segments,
            duration=duration,
            audio_analysis=job.audio_analysis,
            clips=new_clips,
            chapters=job.chapters,
            source_title=job.video_info.title if job.video_info else job.source_label,
            web_topics=job.content_analysis.web_topics if job.content_analysis else [],
        )
        store.rotate_ai_profile()
        jobs.update(
            job_id,
            clips=new_clips,
            content_analysis=report,
            user_request=req.user_request.strip(),
            target_categories=req.target_categories or job.target_categories,
            min_clip_sec=lo,
            max_clip_sec=hi,
            stage_message=f"Re-picked {len(new_clips)} clips.",
        )
        return {
            "clips": [c.model_dump() for c in new_clips],
            "content_analysis": report.model_dump(),
            "user_request": req.user_request.strip(),
        }

    def _plan_clip_cuts(job: JobState, clip_words: list[WordTimestamp], start: float, end: float, cut_cfg: CutConfig):
        silences = job.audio_analysis.silences if job.audio_analysis else []
        keep_segments, removed_word_idxs = compute_keep_segments(
            clip_start=start,
            clip_end=end,
            words=clip_words,
            silences=silences,
            cut_cfg=cut_cfg,
        )
        remapped_words, new_dur = remap_words_to_kept_segments(clip_words, keep_segments, removed_word_idxs)
        orig_dur = max(0.0, end - start)
        removed_sec = max(0.0, round(orig_dur - new_dur, 3))
        cuts_applied = len(keep_segments) > 1 or removed_sec > 0.08
        return keep_segments, remapped_words, new_dur, removed_sec, cuts_applied, len(removed_word_idxs)

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/cut-preview")
    def preview_cuts(job_id: str, clip_id: str, req: ExportRequest):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        clip = _find_clip(job, clip_id)
        start = clip.start if req.start is None else max(0.0, req.start)
        end = clip.end if req.end is None else min(job.video_info.duration if job.video_info else req.end, req.end)
        cut_cfg = req.cuts or clip.cuts
        source_words = req.words if req.words is not None else clip.words
        clip_words = [w for w in source_words if w.end > start + 0.01 and w.start < end - 0.01]
        keep_segments, _, new_dur, removed_sec, cuts_applied, removed_fillers = _plan_clip_cuts(
            job, clip_words, start, end, cut_cfg
        )
        sil_hits = 0
        if cut_cfg.remove_silences and job.audio_analysis:
            for ss, se in job.audio_analysis.silences:
                if min(end, se) - max(start, ss) >= cut_cfg.min_silence_sec:
                    sil_hits += 1
        return {
            "original_duration": round(max(0.0, end - start), 2),
            "new_duration": round(new_dur, 2),
            "removed_sec": round(removed_sec, 2),
            "cuts_applied": cuts_applied,
            "keep_segments": keep_segments,
            "removed_silences_count": sil_hits,
            "removed_fillers_count": removed_fillers,
        }

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/ass-preview")
    def preview_ass(job_id: str, clip_id: str, req: ExportRequest):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        clip = _find_clip(job, clip_id)
        is_captions_only = job.mode == "captions_only"
        play_x = (job.video_info.width if is_captions_only and job.video_info and job.video_info.width else 1080)
        play_y = (job.video_info.height if is_captions_only and job.video_info and job.video_info.height else 1920)
        start = 0.0 if is_captions_only else (clip.start if req.start is None else req.start)
        end = (job.video_info.duration if is_captions_only and job.video_info else (clip.end if req.end is None else req.end))
        cut_cfg = CutConfig(remove_silences=False, remove_fillers=False) if is_captions_only else (req.cuts or clip.cuts)
        words = req.words if req.words is not None else clip.words
        clip_words = [
            WordTimestamp(
                word=w.word,
                start=max(start, w.start),
                end=min(end, max(w.start + 0.04, w.end)),
                probability=w.probability,
                is_filler=w.is_filler,
            )
            for w in words
            if w.end > start + 0.01 and w.start < end - 0.01
        ]
        _, remapped_words, new_dur, _, _, _ = _plan_clip_cuts(job, clip_words, start, end, cut_cfg)
        ass_text = build_ass_subtitles(
            words=remapped_words,
            duration=max(0.5, new_dur),
            style_cfg=req.caption_style or clip.caption_style,
            watermark=req.watermark or clip.watermark,
            play_res_x=play_x,
            play_res_y=play_y,
        )
        return {"ass": ass_text, "duration": new_dur}

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/export")
    def export_clip(job_id: str, clip_id: str, req: ExportRequest):
        job = jobs.get(job_id)
        if not job or (not job.video_path and not job.source_url):
            raise HTTPException(status_code=404, detail="Job or source video not found.")
        clip = _find_clip(job, clip_id)

        is_captions_only = job.mode == "captions_only"
        full_dur = job.video_info.duration if job.video_info else clip.end
        chosen_ratio = "original" if is_captions_only else (req.aspect_ratio or clip.aspect_ratio or "16:9")
        effects = req.effects or clip.effects
        src_w = job.video_info.width if job.video_info else 0
        src_h = job.video_info.height if job.video_info else 0

        if is_captions_only:
            start = 0.0
            end = full_dur
            cut_cfg = CutConfig(remove_silences=False, remove_fillers=False)
        else:
            start = clip.start if req.start is None else max(0.0, req.start)
            end = clip.end if req.end is None else min(full_dur if job.video_info else req.end, req.end)
            if end <= start + 0.5:
                raise HTTPException(status_code=400, detail="Clip end time must be at least 0.5s after start time.")
            cut_cfg = req.cuts or clip.cuts

        play_x, play_y = resolve_target_dimensions(
            chosen_ratio,
            effects.upscale_target,
            source_width=src_w,
            source_height=src_h,
        )

        style_cfg = req.caption_style or clip.caption_style
        watermark = req.watermark or clip.watermark
        source_words = req.words if req.words is not None else clip.words
        has_audio = job.video_info.has_audio if job.video_info else True

        clip_words = [
            WordTimestamp(
                word=w.word,
                start=max(start, w.start),
                end=min(end, max(w.start + 0.04, w.end)),
                probability=w.probability,
                is_filler=w.is_filler,
            )
            for w in source_words
            if w.end > start + 0.01 and w.start < end - 0.01
        ]

        keep_segments, remapped_words, expected_dur, removed_sec, cuts_applied, _ = _plan_clip_cuts(
            job, clip_words, start, end, cut_cfg
        )

        mute_windows: list[tuple[float, float]] = []
        if effects.auto_safety_clean and remapped_words:
            remapped_words, mute_windows = sanitize_words_for_safety(remapped_words, clip_start=0.0)

        eff_speed = float(effects.speed or 1.0)
        if effects.copyright_safe_remix and abs(eff_speed - 1.0) < 0.01:
            eff_speed = 1.03
        if abs(eff_speed - 1.0) >= 0.01 and remapped_words:
            remapped_words = [
                w.model_copy(update={
                    "start": round(w.start / eff_speed, 3),
                    "end": round(max(w.start / eff_speed + 0.04, w.end / eff_speed), 3),
                })
                for w in remapped_words
            ]
            expected_dur = expected_dur / eff_speed

        # On-demand slice download if job was analyzed without downloading the full video
        slice_path: Path | None = None
        if job.video_path and Path(job.video_path).exists():
            source_video_path = Path(job.video_path)
            export_start, export_end = start, end
            export_keep_segments = keep_segments if (cuts_applied and not is_captions_only) else None
        elif job.source_url:
            job_temp = Path(job.temp_dir) if job.temp_dir else store.create_job_temp_dir(job_id)
            slice_dir = job_temp / f"slice-{clip.id}-{uuid.uuid4().hex[:6]}"
            try:
                slice_path = download_clip_segment(
                    job.source_url,
                    slice_dir,
                    start=start,
                    end=end,
                    max_height=_resolve_target_height(job.video_quality),
                )
            except MediaError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            source_video_path = slice_path
            slice_info = probe_video(slice_path)
            has_audio = slice_info.has_audio
            export_start = 0.0
            export_end = min(slice_info.duration or (end - start), end - start)
            export_keep_segments = (
                [(max(0.0, ks - start), max(0.0, ke - start)) for ks, ke in keep_segments]
                if (cuts_applied and not is_captions_only)
                else None
            )
        else:
            raise HTTPException(status_code=404, detail="Source video not available.")

        ass_path: Path | None = None
        if req.burn_captions and (remapped_words or (watermark.enabled and watermark.text.strip())):
            job_temp = Path(job.temp_dir) if job.temp_dir else store.create_job_temp_dir(job_id)
            ass_path = job_temp / f"captions-{clip.id}-{uuid.uuid4().hex[:6]}.ass"
            write_ass_file(
                ass_path,
                words=remapped_words,
                duration=max(0.5, expected_dur),
                style_cfg=style_cfg,
                watermark=watermark,
                play_res_x=play_x,
                play_res_y=play_y,
            )

        suffix_tag = "captioned" if is_captions_only else clip.id
        filename = f"{_slugify(clip.title)}-{suffix_tag}-{uuid.uuid4().hex[:6]}.mp4"
        output_path = settings.export_dir / filename

        try:
            exported_dur = export_vertical_clip(
                video_path=source_video_path,
                output_path=output_path,
                start=export_start,
                end=export_end,
                has_audio=has_audio,
                keep_segments=export_keep_segments,
                ass_path=ass_path,
                keep_original_aspect=is_captions_only or chosen_ratio == "original",
                aspect_ratio=chosen_ratio,
                crop_position=req.crop_position or clip.crop_position or "auto",
                source_width=src_w,
                source_height=src_h,
                effects=effects,
                mute_windows=mute_windows,
                use_gpu=settings.use_gpu_encoder,
                use_full_range=is_captions_only,
                preset=settings.export_preset,
            )
            out_info = probe_video(output_path)
        except MediaError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if ass_path and ass_path.exists():
                ass_path.unlink(missing_ok=True)
            if slice_path and slice_path.parent.exists():
                shutil.rmtree(slice_path.parent, ignore_errors=True)

        clip.start = round(start, 3)
        clip.end = round(end, 3)
        clip.aspect_ratio = chosen_ratio
        clip.words = source_words
        clip.caption_style = style_cfg
        clip.watermark = watermark
        clip.cuts = cut_cfg
        clip.effects = effects
        clip.status = "kept"
        clip.exported_files.append(filename)
        jobs.update(job_id, clips=job.clips)

        if not is_captions_only:
            store.add_history(
                decision="kept",
                title=clip.title,
                reason=clip.reason,
                hook_text=clip.hook_text,
                duration=end - start,
                score=clip.score,
                user_request=job.user_request,
                source_title=job.video_info.title if job.video_info else job.source_label,
            )

        rec = ExportRecord(
            id=uuid.uuid4().hex[:12],
            job_id=job.id,
            clip_id=clip.id,
            filename=filename,
            title=clip.title,
            duration=out_info.duration or exported_dur,
            width=out_info.width,
            height=out_info.height,
            file_size_bytes=output_path.stat().st_size,
            mode=job.mode,
            has_captions=bool(ass_path is not None),
            cuts_applied=bool(cuts_applied and not is_captions_only),
            removed_sec=0.0 if is_captions_only else round(removed_sec, 2),
            metadata=clip.metadata,
        )
        store.add_export(rec)
        return rec.model_dump()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        """Cooperatively cancel an active download/analysis job and clean up its temp files."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        jobs.cancel(job_id)
        removed = store.cleanup_job_temp(job)
        return {"status": "cancelled", "removed_temp_items": removed}

    @app.post("/api/jobs/{job_id}/done")
    def finish_job(job_id: str):
        """Stop any active workers and delete temporary downloaded video and extracted audio. NEVER deletes local_path source videos."""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        jobs.cancel(job_id)
        removed = store.cleanup_job_temp(job)
        jobs.update(
            job_id,
            status="done",
            video_path=job.video_path if job.source_type == "local_path" else None,
            audio_path=None,
            stage_message="Done — temporary files deleted. Exported clips and settings were kept.",
        )
        return {
            "status": "done",
            "source_type": job.source_type,
            "local_source_preserved": job.source_type == "local_path",
            "removed_temp_items": removed,
        }

    # ------------------------------------------------------------------
    # Exports Library
    # ------------------------------------------------------------------
    @app.get("/api/exports")
    def list_exports():
        return [r.model_dump() for r in store.list_exports()]

    @app.get("/api/exports/{filename}")
    def get_export_file(filename: str, request: Request, download: int = Query(0)):
        safe_name = Path(filename).name
        if safe_name != filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        path = settings.export_dir / safe_name
        return _range_file_response(path, request, download_name=safe_name if download else None)

    @app.delete("/api/exports/{export_id}")
    def delete_export(export_id: str):
        if not store.delete_export(export_id):
            raise HTTPException(status_code=404, detail="Export not found.")
        return {"deleted": export_id}

    return app


app = create_app()
