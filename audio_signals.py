"""Acoustic signal analysis (raised voices, laughter bursts, silences) and jump-cut timestamp remapping."""

from __future__ import annotations

import logging
import re
import wave
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from app.models import AudioAnalysis, CutConfig, TranscriptSegment, WordTimestamp

logger = logging.getLogger(__name__)

# Unambiguous vocal hesitation fillers (case-insensitive, stripped of punctuation)
DEFAULT_FILLER_TOKENS = frozenset({
    "um",
    "umm",
    "uh",
    "uhh",
    "uhm",
    "er",
    "erm",
    "ah",
    "ahh",
    "hmm",
    "hm",
    "eh",
    "ehh",
})

# Two-word fillers stripped only when bounded by a pause or punctuation
DEFAULT_FILLER_PHRASES = (
    ("you", "know"),
    ("i", "mean"),
)


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-zA-Z0-9']+", "", (word or "").lower())


def load_wav_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into (mono float32 samples in [-1,1], sample_rate)."""
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sr


def _merge_intervals(intervals: list[tuple[float, float]], max_gap: float = 0.25) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def analyze_audio_signals(audio_path: Path, min_silence_sec: float = 0.65) -> AudioAnalysis:
    """Analyze a 16 kHz mono WAV for silences, raised voices, and laughter-like rhythmic bursts."""
    if not audio_path.exists():
        return AudioAnalysis()

    try:
        samples, sr = load_wav_mono(audio_path)
    except Exception as exc:
        logger.warning("Audio signal analysis skipped (%s).", exc)
        return AudioAnalysis()

    if len(samples) < sr // 4:
        return AudioAnalysis()

    frame_sec = 0.05  # 50ms analysis hop
    frame_len = max(1, int(sr * frame_sec))
    num_frames = len(samples) // frame_len
    if num_frames < 6:
        return AudioAnalysis()

    framed = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # Estimate baseline speech loudness from non-quiet frames (> -50 dBFS)
    active_mask = rms_db > -50.0
    if np.any(active_mask):
        active_db = rms_db[active_mask]
        baseline_db = float(np.median(active_db))
        mad = float(np.median(np.abs(active_db - baseline_db)))
        spread_db = max(2.5, mad * 1.4826)
    else:
        baseline_db = -35.0
        spread_db = 4.0

    peak_db = float(np.max(rms_db))
    z_scores = (rms_db - baseline_db) / spread_db

    # 1. Silences
    silence_thresh_db = max(-48.0, baseline_db - max(14.0, spread_db * 2.8))
    raw_silences: list[tuple[float, float]] = []
    in_sil = False
    sil_start = 0
    for i, db in enumerate(rms_db):
        quiet = db < silence_thresh_db
        if quiet and not in_sil:
            in_sil = True
            sil_start = i
        elif not quiet and in_sil:
            in_sil = False
            dur = (i - sil_start) * frame_sec
            if dur >= min_silence_sec:
                raw_silences.append((round(sil_start * frame_sec, 3), round(i * frame_sec, 3)))
    if in_sil:
        dur = (num_frames - sil_start) * frame_sec
        if dur >= min_silence_sec:
            raw_silences.append((round(sil_start * frame_sec, 3), round(num_frames * frame_sec, 3)))

    # 2. Raised voices (sustained louder-than-baseline speech)
    raised_thresh_db = baseline_db + max(4.5, spread_db * 1.45)
    raw_raised: list[tuple[float, float, float]] = []
    in_r = False
    r_start = 0
    for i, (db, z) in enumerate(zip(rms_db, z_scores)):
        loud = db >= raised_thresh_db and z >= 1.35
        if loud and not in_r:
            in_r = True
            r_start = i
        elif not loud and in_r:
            in_r = False
            dur = (i - r_start) * frame_sec
            if dur >= 0.35:
                peak_z = float(np.max(z_scores[r_start:i]))
                raw_raised.append((round(r_start * frame_sec, 3), round(i * frame_sec, 3), round(peak_z, 2)))
    if in_r and (num_frames - r_start) * frame_sec >= 0.35:
        peak_z = float(np.max(z_scores[r_start:]))
        raw_raised.append((round(r_start * frame_sec, 3), round(num_frames * frame_sec, 3), round(peak_z, 2)))

    # 3. Laughter-like burst heuristic:
    # Looks for 1.0s windows with elevated energy, vocal-band dominance (300-3500 Hz),
    # and rhythmic 3-9 Hz envelope modulation ("ha-ha-ha" syllable bursts).
    win_frames = int(round(1.0 / frame_sec))  # 20 frames = 1.0s
    hop_frames = max(1, win_frames // 4)      # 0.25s step
    laughter_spans: list[tuple[float, float, float]] = []

    if num_frames >= win_frames:
        # Envelope modulation spectrum frequencies at 20 Hz frame rate
        env_freqs = np.fft.rfftfreq(win_frames, d=frame_sec)
        mod_band = (env_freqs >= 3.0) & (env_freqs <= 9.0)

        for start_f in range(0, num_frames - win_frames + 1, hop_frames):
            end_f = start_f + win_frames
            win_env = rms[start_f:end_f]
            win_eff_rms = float(np.sqrt(np.mean(win_env * win_env) + 1e-12))
            win_eff_db = 20.0 * np.log10(max(win_eff_rms, 1e-6))
            if win_eff_db < baseline_db - 3.5:
                continue

            env_centered = win_env - np.mean(win_env)
            denom = float(np.mean(win_env) + 1e-6)
            mod_depth = float(np.std(env_centered) / denom)
            if mod_depth < 0.42:
                continue

            mod_spec = np.abs(np.fft.rfft(env_centered))
            total_mod = float(np.sum(mod_spec[1:]) + 1e-6)
            laugh_mod_ratio = float(np.sum(mod_spec[mod_band]) / total_mod)
            if laugh_mod_ratio < 0.48:
                continue

            # Check power spectral energy ratio in vocal/laughter band (300-3500 Hz)
            sig = samples[start_f * frame_len : end_f * frame_len]
            spec_pow = np.abs(np.fft.rfft(sig)) ** 2
            freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
            vocal = float(np.sum(spec_pow[(freqs >= 300) & (freqs <= 3500)]))
            total_spec = float(np.sum(spec_pow) + 1e-12)
            vocal_ratio = vocal / total_spec

            # Compute ZCR only on energetic burst frames (ignore silent inhale troughs)
            sub = framed[start_f:end_f]
            active_sub = sub[win_env > (win_eff_rms * 0.25)]
            if len(active_sub) == 0:
                continue
            zcr = np.mean(np.abs(np.diff(np.sign(active_sub), axis=1)) > 0, axis=1)
            zcr_mean = float(np.mean(zcr))

            if vocal_ratio >= 0.55 and 0.05 <= zcr_mean <= 0.45:
                conf = round(min(1.0, (laugh_mod_ratio * 0.6 + mod_depth * 0.4)), 2)
                laughter_spans.append((round(start_f * frame_sec, 3), round(end_f * frame_sec, 3), conf))

    # Merge overlapping laughter windows keeping peak confidence
    merged_laugh: list[tuple[float, float, float]] = []
    for s, e, c in laughter_spans:
        if merged_laugh and s <= merged_laugh[-1][1] + 0.35:
            ps, pe, pc = merged_laugh[-1]
            merged_laugh[-1] = (ps, max(pe, e), max(pc, c))
        else:
            merged_laugh.append((s, e, c))

    # Compact energy curve (~180 buckets max) for timeline visualization
    bucket_count = min(180, num_frames)
    bucket_size = max(1, num_frames // bucket_count)
    energy_curve: list[dict[str, float | str]] = []
    for b in range(0, num_frames, bucket_size):
        slice_db = rms_db[b : b + bucket_size]
        t_start = round(b * frame_sec, 2)
        t_end = round(min(num_frames, b + bucket_size) * frame_sec, 2)
        norm = max(0.0, min(1.0, (float(np.max(slice_db)) - (baseline_db - 22.0)) / 32.0))
        label = "normal"
        if any(s <= t_end and e >= t_start for s, e, _ in merged_laugh):
            label = "laughter"
        elif any(s <= t_end and e >= t_start for s, e, _ in raw_raised):
            label = "raised_voice"
        elif all(db < silence_thresh_db for db in slice_db):
            label = "silence"
        energy_curve.append({"t": t_start, "e": round(norm, 3), "label": label})

    return AudioAnalysis(
        baseline_rms_db=round(baseline_db, 1),
        peak_rms_db=round(peak_db, 1),
        silences=raw_silences,
        raised_voices=raw_raised,
        laughter=merged_laugh,
        energy_curve=energy_curve,
    )


def annotate_segments_with_audio(
    segments: list[TranscriptSegment],
    analysis: AudioAnalysis,
) -> list[TranscriptSegment]:
    """Attach [LAUGHTER], [RAISED VOICE], and [HIGH ENERGY] tags to overlapping transcript segments."""
    if not analysis:
        return segments

    for seg in segments:
        tags: list[str] = []
        peak_score = 0.0

        for ls, le, conf in analysis.laughter:
            if ls < seg.end and le > seg.start:
                tags.append("LAUGHTER")
                peak_score = max(peak_score, 0.7 + conf * 0.3)
                break

        for rs, re_t, z in analysis.raised_voices:
            if rs < seg.end and re_t > seg.start:
                tags.append("RAISED VOICE")
                peak_score = max(peak_score, min(1.0, z / 3.0))
                break

        if not tags and peak_score == 0.0:
            # Compute energy score from curve buckets
            buckets = [p["e"] for p in analysis.energy_curve if seg.start <= float(p["t"]) <= seg.end]
            if buckets:
                peak_score = float(max(buckets))
                if peak_score >= 0.85:
                    tags.append("HIGH ENERGY")

        seg.tags = tags
        seg.energy_score = round(peak_score, 3)

    return segments


def flag_filler_words(
    words: list[WordTimestamp],
    custom_fillers: list[str] | None = None,
) -> list[WordTimestamp]:
    """Return a copy of words with `is_filler` accurately marked."""
    custom_set = {_norm_token(t) for t in (custom_fillers or []) if _norm_token(t)}
    filler_tokens = DEFAULT_FILLER_TOKENS | custom_set
    result = [w.model_copy(update={"is_filler": False}) for w in words]

    i = 0
    while i < len(result):
        tok = _norm_token(result[i].word)
        if tok in filler_tokens:
            result[i].is_filler = True
            i += 1
            continue

        # Check two-word hesitation phrases bounded by pause or punctuation
        if i + 1 < len(result):
            pair = (tok, _norm_token(result[i + 1].word))
            if pair in DEFAULT_FILLER_PHRASES:
                prev_gap = result[i].start - result[i - 1].end if i > 0 else 1.0
                next_gap = result[i + 2].start - result[i + 1].end if i + 2 < len(result) else 1.0
                prev_punct = i == 0 or result[i - 1].word.strip().endswith((",", ".", "!", "?", ";"))
                next_punct = result[i + 1].word.strip().endswith((",", ".", "!", "?", ";"))
                if (prev_gap > 0.25 or prev_punct) and (next_gap > 0.2 or next_punct):
                    result[i].is_filler = True
                    result[i + 1].is_filler = True
                    i += 2
                    continue
        i += 1

    return result


def compute_keep_segments(
    *,
    clip_start: float,
    clip_end: float,
    words: list[WordTimestamp],
    silences: list[tuple[float, float]],
    cut_cfg: CutConfig,
) -> tuple[list[tuple[float, float]], set[int]]:
    """Compute kept [source_start, source_end] intervals and removed word indices.

    Returns (keep_segments, removed_word_indices).
    """
    if not cut_cfg.remove_silences and not cut_cfg.remove_fillers:
        return [(round(clip_start, 3), round(clip_end, 3))], set()

    remove_intervals: list[tuple[float, float]] = []
    removed_word_idxs: set[int] = set()

    if cut_cfg.remove_silences:
        pad = float(cut_cfg.silence_padding_sec)
        min_sil = float(cut_cfg.min_silence_sec)
        for ss, se in silences:
            ov_s = max(clip_start, ss)
            ov_e = min(clip_end, se)
            if ov_e - ov_s >= min_sil:
                cut_s = ov_s + pad
                cut_e = ov_e - pad
                if cut_e > cut_s + 0.08:
                    remove_intervals.append((cut_s, cut_e))

    if cut_cfg.remove_fillers and words:
        flagged = flag_filler_words(words, custom_fillers=cut_cfg.custom_fillers)
        for idx, w in enumerate(flagged):
            if w.is_filler:
                # Never slice past clip bounds
                ws = max(clip_start, w.start - 0.02)
                we = min(clip_end, w.end + 0.02)
                if we > ws + 0.02:
                    remove_intervals.append((ws, we))
                    removed_word_idxs.add(idx)

    if not remove_intervals:
        return [(round(clip_start, 3), round(clip_end, 3))], set()

    merged_cuts = _merge_intervals(remove_intervals, max_gap=0.06)

    keep_segments: list[tuple[float, float]] = []
    cursor = clip_start
    for cs, ce in merged_cuts:
        if cs > cursor + 0.08:
            keep_segments.append((round(cursor, 3), round(cs, 3)))
        cursor = max(cursor, ce)
    if clip_end > cursor + 0.08:
        keep_segments.append((round(cursor, 3), round(clip_end, 3)))

    # Safety fallback: never return an empty video if thresholds were extreme
    if not keep_segments:
        return [(round(clip_start, 3), round(clip_end, 3))], set()

    return keep_segments, removed_word_idxs


def remap_words_to_kept_segments(
    words: list[WordTimestamp],
    keep_segments: list[tuple[float, float]],
    removed_word_indices: set[int] | None = None,
) -> tuple[list[WordTimestamp], float]:
    """Remap source-timeline word timestamps onto the compacted post-cut timeline (0.0 .. total_dur)."""
    removed = removed_word_indices or set()
    remapped: list[WordTimestamp] = []

    timeline_cursor = 0.0
    segment_offsets: list[tuple[float, float, float]] = []
    for s, e in keep_segments:
        segment_offsets.append((s, e, timeline_cursor))
        timeline_cursor += max(0.0, e - s)

    for idx, w in enumerate(words):
        if idx in removed:
            continue
        # Find the keep segment with the largest overlap with this word
        best_seg = None
        best_ov = 0.0
        for s, e, offset in segment_offsets:
            ov = min(e, w.end) - max(s, w.start)
            if ov > best_ov:
                best_ov = ov
                best_seg = (s, e, offset)
        if not best_seg or best_ov < 0.01:
            continue

        seg_s, seg_e, offset = best_seg
        new_start = offset + max(0.0, w.start - seg_s)
        new_end = offset + min(seg_e - seg_s, max(w.start - seg_s + 0.04, w.end - seg_s))
        if new_end > new_start + 0.01:
            remapped.append(
                WordTimestamp(
                    word=w.word,
                    start=round(new_start, 3),
                    end=round(new_end, 3),
                    probability=w.probability,
                    is_filler=False,
                )
            )

    return remapped, round(timeline_cursor, 3)
