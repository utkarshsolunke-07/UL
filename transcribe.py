"""Multi-core parallel transcription via faster-whisper with word-level timestamps and auto language detection."""

from __future__ import annotations

import logging
import threading
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from app.config import Settings
from app.models import TranscriptSegment, WordTimestamp

logger = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    """Raised when Whisper transcription fails."""


class TranscriptionCancelled(TranscriptionError):
    """Raised when transcription is cancelled by the user."""


_MODEL_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[str, str, str, int, int], object] = {}


def _load_model(model_name: str, device: str, compute_type: str, cpu_threads: int, num_workers: int):
    eff_workers = max(1, num_workers)
    threads_per_worker = max(1, cpu_threads // eff_workers) if device in ("cpu", "auto") else max(1, cpu_threads)
    key = (model_name, device, compute_type, threads_per_worker, eff_workers)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscriptionError("faster-whisper is not installed.") from exc

        logger.info(
            "Loading Whisper '%s' (device=%s, compute=%s, workers=%d, threads/worker=%d)",
            model_name,
            device,
            compute_type,
            eff_workers,
            threads_per_worker,
        )
        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads_per_worker,
                num_workers=eff_workers,
            )
        except Exception as exc:
            if device != "cpu":
                logger.warning("Failed to load Whisper on %s (%s); falling back to cpu/int8.", device, exc)
                return _load_model(model_name, "cpu", "int8", cpu_threads, eff_workers)
            raise TranscriptionError(f"Could not load Whisper model '{model_name}': {exc}") from exc

        _MODEL_CACHE[key] = model
        return model


def _load_wav_float32(audio_path: Path, enhance_audio: bool = True) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into (mono float32 NumPy array in [-1, 1], sample_rate) with optional DC & gain polish."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except (wave.Error, OSError) as exc:
        raise TranscriptionError(f"Could not read extracted WAV audio: {exc}") from exc

    if sample_width != 2:
        raise TranscriptionError(f"Unsupported WAV sample width: {sample_width * 8}-bit (expected 16-bit PCM).")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if enhance_audio and len(pcm) > 0:
        pcm = pcm - float(np.mean(pcm))  # DC offset removal
        peak = float(np.max(np.abs(pcm)))
        if 0.005 < peak < 0.45:
            # Gentle peak normalization for quiet microphones without clipping
            gain = min(4.0, 0.75 / peak)
            pcm = np.clip(pcm * gain, -0.98, 0.98).astype(np.float32)
    return pcm, sr


def split_audio_at_silences(
    audio_np: np.ndarray,
    sr: int,
    target_chunk_sec: int = 90,
    search_window_sec: float = 6.0,
) -> list[tuple[float, float, np.ndarray]]:
    """Split audio into chunks near target_chunk_sec at the quietest 100ms window to avoid cutting words."""
    total_sec = len(audio_np) / float(sr)
    if total_sec <= max(60.0, target_chunk_sec * 1.15):
        return [(0.0, total_sec, audio_np)]

    chunks: list[tuple[float, float, np.ndarray]] = []
    win_samples = max(1, int(sr * 0.1))
    cursor_sample = 0
    total_samples = len(audio_np)

    while cursor_sample < total_samples:
        remaining_sec = (total_samples - cursor_sample) / float(sr)
        if remaining_sec <= target_chunk_sec * 1.25:
            chunks.append((cursor_sample / sr, total_samples / sr, audio_np[cursor_sample:]))
            break

        target_sample = cursor_sample + int(target_chunk_sec * sr)
        lo = max(cursor_sample + int(20 * sr), target_sample - int(search_window_sec * sr))
        hi = min(total_samples - int(10 * sr), target_sample + int(search_window_sec * sr))

        split_sample = target_sample
        if hi > lo + win_samples:
            region = audio_np[lo:hi]
            n_wins = len(region) // win_samples
            if n_wins > 0:
                framed = region[: n_wins * win_samples].reshape(n_wins, win_samples)
                energies = np.mean(framed * framed, axis=1)
                best_idx = int(np.argmin(energies))
                split_sample = lo + best_idx * win_samples + win_samples // 2

        chunks.append((cursor_sample / sr, split_sample / sr, audio_np[cursor_sample:split_sample]))
        cursor_sample = split_sample

    return chunks


_SUPPORTED_LANGS = ("en", "hi")


def _detect_language(model, audio_np: np.ndarray, sr: int, preferred_lang: str = "auto") -> tuple[str, float]:
    """Detect spoken language restricted to English (en) or Hindi (hi) for optimal accuracy."""
    pref = (preferred_lang or "auto").strip().lower()
    if pref in _SUPPORTED_LANGS:
        return pref, 0.99
    sample_30s = audio_np[: min(len(audio_np), sr * 30)]
    if hasattr(model, "detect_language"):
        try:
            lang, prob, all_probs = model.detect_language(sample_30s)
            if str(lang) in _SUPPORTED_LANGS:
                return str(lang), float(prob or 0.85)
            # Choose the strongest between English and Hindi if another language was guessed
            if isinstance(all_probs, list):
                scores = {str(code): float(p) for code, p in all_probs if str(code) in _SUPPORTED_LANGS}
                if scores:
                    best_code = max(scores, key=scores.get)
                    return best_code, scores[best_code]
            return "en", 0.75
        except Exception:
            pass
    _, info = model.transcribe(sample_30s, language=None, beam_size=1, vad_filter=True)
    detected = str(getattr(info, "language", "en") or "en")
    return (detected if detected in _SUPPORTED_LANGS else "en"), float(getattr(info, "language_probability", 0.75) or 0.75)


def transcribe_audio(
    audio_path: Path,
    duration: float,
    settings: Settings,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    preferred_language: str = "auto",
    enhance_audio: bool = True,
) -> tuple[list[TranscriptSegment], str, float]:
    """Transcribe audio (English / Hindi) with normalized audio, VAD, parallel CPU chunks, and word timestamps."""
    if not audio_path.exists():
        raise TranscriptionError(f"Audio file not found: {audio_path}")
    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    cpu_threads = settings.effective_cpu_threads
    num_workers = settings.effective_whisper_workers
    beam_size = max(1, settings.whisper_beam_size)

    if progress_cb:
        progress_cb(
            3.0,
            f"Loading Whisper '{settings.whisper_model}' ({num_workers} worker(s), {cpu_threads} CPU threads)…",
        )

    audio_np, sr = _load_wav_float32(audio_path, enhance_audio=enhance_audio)
    total_dur = max(1.0, len(audio_np) / float(sr) if sr else duration or 1.0)
    chunks = split_audio_at_silences(audio_np, sr, target_chunk_sec=settings.whisper_chunk_sec)
    active_workers = min(num_workers, len(chunks))

    model = _load_model(
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
        cpu_threads,
        active_workers,
    )

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    language, language_prob = _detect_language(model, audio_np, sr, preferred_lang=preferred_language)

    if len(chunks) == 1:
        if progress_cb:
            progress_cb(10.0, f"Transcribing ({language}) with Whisper '{settings.whisper_model}' (beam={beam_size})…")
        try:
            segments_iter, _ = model.transcribe(
                audio_np,
                language=language,
                beam_size=beam_size,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            segments: list[TranscriptSegment] = []
            for idx, seg in enumerate(segments_iter):
                if cancel_event and cancel_event.is_set():
                    raise TranscriptionCancelled("Transcription cancelled.")
                built = _convert_segment(seg, idx, offset=0.0)
                if built:
                    segments.append(built)
                if progress_cb:
                    pct = min(98.0, 10.0 + (float(seg.end) / total_dur) * 88.0)
                    progress_cb(pct, f"Transcribing ({language})… {pct:.0f}%")
        except TranscriptionCancelled:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Transcription failed: {exc}") from exc
    else:
        if progress_cb:
            progress_cb(
                10.0,
                f"Detected {language} ({language_prob * 100:.0f}%). Running {len(chunks)} chunks across {active_workers} parallel workers…",
            )

        progress_lock = threading.Lock()
        done_sec_by_chunk: dict[int, float] = {i: 0.0 for i in range(len(chunks))}
        completed_chunks = [0]

        def _transcribe_chunk(chunk_idx: int, start_off: float, end_off: float, chunk_pcm: np.ndarray) -> list[TranscriptSegment]:
            if cancel_event and cancel_event.is_set():
                raise TranscriptionCancelled("Transcription cancelled.")
            chunk_dur = max(0.5, end_off - start_off)
            seg_iter, _ = model.transcribe(
                chunk_pcm,
                language=language,
                beam_size=beam_size,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            local_segs: list[TranscriptSegment] = []
            for idx, seg in enumerate(seg_iter):
                if cancel_event and cancel_event.is_set():
                    raise TranscriptionCancelled("Transcription cancelled.")
                built = _convert_segment(seg, idx, offset=start_off)
                if built:
                    local_segs.append(built)
                if progress_cb:
                    with progress_lock:
                        done_sec_by_chunk[chunk_idx] = min(chunk_dur, float(seg.end))
                        total_done = sum(done_sec_by_chunk.values())
                        pct = min(98.0, 10.0 + (total_done / total_dur) * 88.0)
                        progress_cb(
                            pct,
                            f"Transcribing ({language}) · {completed_chunks[0]}/{len(chunks)} chunks done · {pct:.0f}%",
                        )
            with progress_lock:
                done_sec_by_chunk[chunk_idx] = chunk_dur
                completed_chunks[0] += 1
                if progress_cb:
                    total_done = sum(done_sec_by_chunk.values())
                    pct = min(99.0, 10.0 + (total_done / total_dur) * 89.0)
                    progress_cb(
                        pct,
                        f"Transcribing ({language}) · {completed_chunks[0]}/{len(chunks)} chunks done · {pct:.0f}%",
                    )
            return local_segs

        all_segments: list[TranscriptSegment] = []
        try:
            with ThreadPoolExecutor(max_workers=active_workers) as pool:
                futs = [
                    pool.submit(_transcribe_chunk, i, s_off, e_off, pcm)
                    for i, (s_off, e_off, pcm) in enumerate(chunks)
                ]
                for fut in as_completed(futs):
                    all_segments.extend(fut.result())
        except TranscriptionCancelled:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Parallel transcription failed: {exc}") from exc

        all_segments.sort(key=lambda s: (s.start, s.end))
        segments = []
        for idx, seg in enumerate(all_segments):
            seg.id = idx
            segments.append(seg)

    if not segments:
        raise TranscriptionError("No speech was detected in this video.")

    if progress_cb:
        progress_cb(100.0, f"Transcribed {len(segments)} segments ({language}).")

    return segments, language, round(language_prob, 3)


def _convert_segment(seg, idx: int, offset: float = 0.0) -> TranscriptSegment | None:
    words: list[WordTimestamp] = []
    for w in getattr(seg, "words", None) or []:
        text = (w.word or "").strip()
        if not text:
            continue
        ws = float(w.start) + offset
        we = max(ws + 0.04, float(w.end) + offset)
        words.append(
            WordTimestamp(
                word=text,
                start=round(ws, 3),
                end=round(we, 3),
                probability=round(float(getattr(w, "probability", 1.0) or 1.0), 3),
            )
        )
    seg_text = (seg.text or "").strip()
    if not seg_text and not words:
        return None
    if not seg_text and words:
        seg_text = " ".join(w.word for w in words)

    ss = float(seg.start) + offset
    se = max(ss + 0.05, float(seg.end) + offset)
    return TranscriptSegment(
        id=idx,
        start=round(ss, 3),
        end=round(se, 3),
        text=seg_text,
        words=words,
    )
