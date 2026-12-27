"""Provider-agnostic LLM client for chunked clip selection and metadata generation."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import httpx

from app.config import Settings
from app.models import (
    AudioAnalysis,
    CaptionStyleConfig,
    ClipCandidate,
    ClipMetadata,
    ContentAnalysisReport,
    CutConfig,
    HistoryEntry,
    TranscriptSegment,
    WatermarkConfig,
    WordTimestamp,
)

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when LLM configuration or request fails."""


def format_timestamp(seconds: float) -> str:
    sec = max(0, int(seconds))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_transcript_chunks(
    segments: list[TranscriptSegment],
    max_chars: int = 12000,
    overlap_sec: int = 25,
) -> list[list[TranscriptSegment]]:
    """Split transcript segments into overlapping chunks that stay under max_chars."""
    if not segments:
        return []

    def render_line(seg: TranscriptSegment) -> str:
        tags = f" [{' | '.join(seg.tags)}]" if seg.tags else ""
        return f"[{seg.start:.1f}s - {seg.end:.1f}s]{tags} {seg.text}"

    chunks: list[list[TranscriptSegment]] = []
    current: list[TranscriptSegment] = []
    current_len = 0

    for seg in segments:
        line_len = len(render_line(seg)) + 1
        if current and current_len + line_len > max_chars:
            chunks.append(current)
            # Carry trailing overlap_sec seconds into next chunk
            end_time = current[-1].end
            overlap: list[TranscriptSegment] = []
            overlap_len = 0
            for prev in reversed(current):
                if end_time - prev.start <= overlap_sec or not overlap:
                    overlap.append(prev)
                    overlap_len += len(render_line(prev)) + 1
                else:
                    break
            overlap.reverse()
            # Guard against infinite growth if a single segment is huge
            if overlap_len >= max_chars:
                overlap = [current[-1]]
                overlap_len = len(render_line(current[-1])) + 1
            current = overlap
            current_len = overlap_len

        current.append(seg)
        current_len += line_len

    if current:
        chunks.append(current)
    return chunks


def _format_chunk_text(chunk: list[TranscriptSegment]) -> str:
    lines: list[str] = []
    for seg in chunk:
        tags = f" [{' | '.join(seg.tags)}]" if seg.tags else ""
        lines.append(f"[{seg.start:.2f} - {seg.end:.2f}]{tags} {seg.text}")
    return "\n".join(lines)


def _format_feedback_block(feedback_examples: dict[str, list[HistoryEntry]] | None) -> str:
    if not feedback_examples:
        return ""
    kept = feedback_examples.get("kept") or []
    discarded = feedback_examples.get("discarded") or []
    if not kept and not discarded:
        return ""

    lines = ["USER TASTE EXAMPLES (use these kept/discarded examples to guide future picks):"]
    if kept:
        lines.append("Previously KEPT clips (user liked these):")
        for e in kept:
            extra = f" | hook: \"{e.hook_text[:80]}\"" if e.hook_text else ""
            lines.append(f"  + \"{e.title}\" ({e.duration:.0f}s, score {e.score:.0f}) — {e.reason}{extra}")
    if discarded:
        lines.append("Previously DISCARDED clips (user skipped these):")
        for e in discarded:
            lines.append(f"  - \"{e.title}\" ({e.duration:.0f}s, score {e.score:.0f}) — {e.reason}")
    return "\n".join(lines)


def _extract_json(text: str):
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fallback: locate outer array or object
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"LLM did not return valid JSON. Raw reply started with: {text[:240]}")


def _call_llm_text(system_prompt: str, user_prompt: str, settings: Settings) -> str:
    provider = settings.llm_provider.lower().strip()
    if provider == "mock":
        return _mock_llm_response(system_prompt, user_prompt)

    if not settings.llm_configured:
        raise LLMError(
            "LLM is not configured. Copy .env.example to .env and set LLM_PROVIDER, LLM_MODEL, and LLM_API_KEY "
            "(or set LLM_PROVIDER=ollama for local models)."
        )

    timeout = httpx.Timeout(120.0, connect=15.0)

    try:
        with httpx.Client(timeout=timeout) as client:
            if provider in ("openai", "openai_compatible"):
                base = settings.llm_base_url or "https://api.openai.com/v1"
                url = f"{base}/chat/completions"
                headers = {"Content-Type": "application/json"}
                if settings.llm_api_key:
                    headers["Authorization"] = f"Bearer {settings.llm_api_key}"
                payload = {
                    "model": settings.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.4,
                }
                resp = client.post(url, headers=headers, json=payload)
                _raise_for_api_error(resp, provider)
                data = resp.json()
                return data["choices"][0]["message"]["content"]

            if provider == "ollama":
                base = settings.llm_base_url or "http://localhost:11434"
                url = f"{base}/api/chat"
                payload = {
                    "model": settings.llm_model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": "json",
                    "options": {"temperature": 0.4},
                }
                resp = client.post(url, json=payload)
                _raise_for_api_error(resp, provider)
                data = resp.json()
                return data["message"]["content"]

            if provider == "anthropic":
                base = settings.llm_base_url or "https://api.anthropic.com"
                url = f"{base}/v1/messages"
                headers = {
                    "x-api-key": settings.llm_api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": settings.llm_model,
                    "max_tokens": 2048,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                    "temperature": 0.4,
                }
                resp = client.post(url, headers=headers, json=payload)
                _raise_for_api_error(resp, provider)
                data = resp.json()
                return "".join(block.get("text", "") for block in data.get("content", []))

            if provider == "gemini":
                base = settings.llm_base_url or "https://generativelanguage.googleapis.com/v1beta"
                url = f"{base}/models/{settings.llm_model}:generateContent"
                headers = {"Content-Type": "application/json", "x-goog-api-key": settings.llm_api_key}
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"},
                }
                resp = client.post(url, headers=headers, json=payload)
                _raise_for_api_error(resp, provider)
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]

            raise LLMError(
                f"Unsupported LLM_PROVIDER '{provider}'. Use openai, openai_compatible, anthropic, gemini, or ollama."
            )
    except LLMError:
        raise
    except httpx.HTTPError as exc:
        raise LLMError(f"Network error calling {provider} LLM API: {exc}") from exc
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected response structure from {provider} LLM API: {exc}") from exc


def _raise_for_api_error(resp: httpx.Response, provider: str) -> None:
    if resp.status_code >= 400:
        detail = resp.text[:400].strip()
        raise LLMError(f"{provider} API returned HTTP {resp.status_code}: {detail}")


def _mock_llm_response(system_prompt: str, user_prompt: str) -> str:
    """Deterministic local mock response used ONLY when LLM_PROVIDER=mock (e.g. automated tests)."""
    if "hashtags" in system_prompt.lower():
        title_match = re.search(r"Title:\s*(.+)", user_prompt)
        base_title = title_match.group(1).strip() if title_match else "Top Moment"
        return json.dumps({
            "title": base_title[:68],
            "hashtags": ["#shorts", "#clips", "#viral", "#highlights", "#mustwatch"],
        })

    if "final ranking" in system_prompt.lower():
        arr = re.findall(r'"id":\s*(\d+)', user_prompt)
        ids = [int(x) for x in arr[:5]]
        return json.dumps({"selected_ids": ids})

    # Parse transcript timestamps from prompt and synthesize up to 5 evenly spaced clips
    spans = re.findall(r"\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\](?:\s*\[[^\]]*\])?\s*(.+)", user_prompt)
    if not spans:
        return "[]"

    total_start = float(spans[0][0])
    total_end = float(spans[-1][1])
    total_dur = max(1.0, total_end - total_start)
    min_match = re.search(r"between (\d+) and (\d+) seconds", system_prompt)
    min_len = float(min_match.group(1)) if min_match else 20.0
    max_len = float(min_match.group(2)) if min_match else 60.0
    target_len = min(max_len, max(min_len, min(28.0, total_dur)))

    results = []
    count = min(5, max(1, int(round(total_dur / max(12.0, target_len * 0.7)))))
    step = max(1.0, (total_dur - target_len) / max(1, count - 1)) if total_dur > target_len else 0.0

    for i in range(count):
        s = total_start + i * step
        e = min(total_end, s + target_len)
        snippet = next((txt for a, b, txt in spans if float(a) >= s - 1.0), spans[0][2])
        has_signal = any("LAUGHTER" in txt or "RAISED" in txt for txt in [user_prompt])
        results.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "title": f"Highlight {i + 1}: {snippet[:36].strip(' .?!')}",
            "score": round(92.0 - i * 4.5, 1),
            "reason": (
                "Strong opening line with vocal energy and a clean closing thought."
                if has_signal
                else "Self-contained segment with a clear hook and complete takeaway."
            ),
        })
    return json.dumps(results)


def _flatten_words(segments: list[TranscriptSegment]) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for seg in segments:
        if seg.words:
            words.extend(seg.words)
        else:
            tokens = seg.text.split()
            if tokens:
                step = max(0.05, (seg.end - seg.start) / len(tokens))
                for idx, tok in enumerate(tokens):
                    ws = seg.start + idx * step
                    words.append(WordTimestamp(word=tok, start=round(ws, 3), end=round(ws + step, 3)))
    return words


def slice_words_for_clip(all_words: list[WordTimestamp], start: float, end: float) -> list[WordTimestamp]:
    """Extract word timestamps overlapping [start, end], clamped to that window."""
    sliced: list[WordTimestamp] = []
    for w in all_words:
        if w.end > start + 0.01 and w.start < end - 0.01:
            sliced.append(
                WordTimestamp(
                    word=w.word,
                    start=round(max(start, w.start), 3),
                    end=round(min(end, max(w.start + 0.04, w.end)), 3),
                    probability=w.probability,
                    is_filler=w.is_filler,
                )
            )
    return sliced


def _snap_and_clamp_clip(
    start: float,
    end: float,
    duration: float,
    min_clip_sec: int,
    max_clip_sec: int,
    all_words: list[WordTimestamp],
) -> tuple[float, float]:
    """Snap clip boundaries to nearby word starts/ends and enforce min/max length."""
    s = max(0.0, min(start, max(0.0, duration - 1.0)))
    e = max(s + 1.0, min(end, duration))

    if all_words:
        # Snap start to nearest word start within 2s
        nearest_start = min(all_words, key=lambda w: abs(w.start - s))
        if abs(nearest_start.start - s) <= 2.0:
            s = nearest_start.start
        # Snap end to nearest word end within 2s
        nearest_end = min(all_words, key=lambda w: abs(w.end - e))
        if abs(nearest_end.end - e) <= 2.0:
            e = nearest_end.end

    eff_min = min(float(min_clip_sec), duration)
    eff_max = min(float(max_clip_sec), duration)

    if e - s > eff_max:
        e = min(duration, s + eff_max)
    if e - s < eff_min:
        needed = eff_min - (e - s)
        e = min(duration, e + needed)
        if e - s < eff_min:
            s = max(0.0, e - eff_min)

    return round(s, 3), round(e, 3)


def _dedupe_candidates(candidates: list[dict], target_iou: float = 0.5) -> list[dict]:
    sorted_cands = sorted(candidates, key=lambda c: float(c.get("score", 0)), reverse=True)
    kept: list[dict] = []
    for cand in sorted_cands:
        s1, e1 = float(cand["start"]), float(cand["end"])
        is_dup = False
        for k in kept:
            s2, e2 = float(k["start"]), float(k["end"])
            inter = max(0.0, min(e1, e2) - max(s1, s2))
            union = max(0.001, max(e1, e2) - min(s1, s2))
            if inter / union > target_iou:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


_HOOK_WORDS = {
    "why", "how", "secret", "never", "always", "best", "worst", "truth",
    "actually", "imagine", "watch", "listen", "stop", "mistake", "reason",
    "everything", "nothing", "everyone", "nobody", "crazy", "insane", "weird",
}

CLIP_CATEGORIES = [
    "Funny",
    "Emotional",
    "Sad",
    "Angry",
    "Motivational",
    "Shocking",
    "Educational",
    "Debate",
    "Storytime",
    "Highlight",
]

CLIP_CATEGORIES = [
    "Funny",
    "Emotional",
    "Sad",
    "Angry",
    "Motivational",
    "Shocking",
    "Educational",
    "Debate",
    "Storytime",
    "Action",
    "Roast",
    "Heartwarming",
    "Insightful",
    "Highlight",
]

_CATEGORY_LEXICONS: dict[str, set[str]] = {
    "Funny": {"funny", "laugh", "lol", "haha", "joke", "hilarious", "comedy", "meme", "ridiculous", "prank", "awkward", "silly", "rofl", "funniest"},
    "Sad": {"sad", "cry", "cried", "tears", "grief", "loss", "lonely", "heartbreak", "depressing", "miss", "died", "pain", "hurt", "sorry", "regret"},
    "Emotional": {"love", "grateful", "family", "mother", "father", "proud", "touched", "heart", "memory", "remember", "dream", "hope", "feel", "tears"},
    "Angry": {"angry", "mad", "furious", "hate", "annoying", "ridiculous", "terrible", "worst", "stupid", "unacceptable", "rage", "shut", "wtf", "fed"},
    "Motivational": {"discipline", "success", "grind", "focus", "mindset", "never", "quit", "achieve", "winner", "strong", "believe", "consistency", "goal", "dream"},
    "Shocking": {"shocking", "crazy", "insane", "unbelievable", "secret", "exposed", "weird", "scary", "never", "impossible", "wtf", "mind", "plot", "twist"},
    "Educational": {"how", "why", "because", "explain", "learn", "science", "study", "fact", "step", "guide", "tip", "method", "system", "research", "tutorial"},
    "Debate": {"disagree", "wrong", "truth", "opinion", "actually", "versus", "problem", "argue", "fair", "society", "politics", "debate", "controversial"},
    "Storytime": {"story", "happened", "day", "night", "remember", "walked", "told", "suddenly", "experience", "met", "years", "ago"},
    "Action": {"fight", "battle", "run", "chase", "attack", "win", "clutch", "epic", "boom", "fast", "speed", "power", "king"},
    "Roast": {"roast", "clown", "savage", "embarrassing", "pathetic", "destroyed", "burned", "cooked", "fraud", "fake"},
    "Heartwarming": {"kind", "helped", "rescue", "smile", "sweet", "wholesome", "blessed", "together", "thank", "friend"},
    "Insightful": {"realize", "lesson", "perspective", "strategy", "framework", "pattern", "deep", "wisdom", "mistake", "insight"},
}


def _classify_clip_category(
    text: str,
    tags: set[str] | None = None,
    user_request: str = "",
    target_categories: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Classify a clip into an emotion/topic category and mood tags."""
    tokens = set(re.findall(r"[a-z]+", f"{text} {user_request}".lower()))
    tags = tags or set()
    targets = {c.strip() for c in (target_categories or []) if c.strip() and c.strip().lower() != "all"}
    scores: dict[str, int] = {}
    for cat, lex in _CATEGORY_LEXICONS.items():
        scores[cat] = len(tokens & lex) * 2
    if "LAUGHTER" in tags:
        scores["Funny"] = scores.get("Funny", 0) + 5
    if "RAISED VOICE" in tags:
        scores["Angry"] = scores.get("Angry", 0) + 2
        scores["Motivational"] = scores.get("Motivational", 0) + 1
    if "MOST REPLAYED" in tags:
        scores["Shocking"] = scores.get("Shocking", 0) + 1

    # Boost user-selected target categories if they have any signal
    if targets:
        for tcat in targets:
            if scores.get(tcat, 0) > 0:
                scores[tcat] += 4

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_cat = ranked[0][0] if ranked and ranked[0][1] > 0 else (next(iter(targets)) if len(targets) == 1 else "Highlight")
    mood_tags = [cat.lower() for cat, sc in ranked if sc > 0][:3]
    if not mood_tags:
        mood_tags = [best_cat.lower()]
    return best_cat, mood_tags


def fetch_web_topic_context(query: str) -> list[str]:
    """Fetch lightweight related keywords/trends from the web (DuckDuckGo Instant Answer API)."""
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", query or "") if len(w) > 2][:4]
    cleaned = " ".join(words).strip()
    if not cleaned:
        return []
    try:
        resp = httpx.get(
            "https://api.duckduckgo.com/",
            params={"q": cleaned, "format": "json", "no_html": "1", "skip_disambig": "1"},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        topics: list[str] = []
        if data.get("Heading"):
            topics.append(str(data["Heading"]))
        for rel in (data.get("RelatedTopics") or [])[:5]:
            if isinstance(rel, dict) and rel.get("Text"):
                words = re.findall(r"[A-Za-z0-9]{4,}", rel["Text"])[:4]
                topics.extend(words)
        deduped: list[str] = []
        for t in topics:
            tl = t.lower()
            if tl not in deduped:
                deduped.append(tl)
        return deduped[:8]
    except Exception:
        return []


def _compute_dynamic_clip_count(duration: float, requested_count: int) -> int:
    """Scale clip count dynamically with video duration so long videos return rich multi-category coverage."""
    base = max(1, int(requested_count or 12))
    if duration <= 0:
        return base
    minutes = duration / 60.0
    if minutes < 3:
        scaled = max(base, 5)
        cap = 8
    elif minutes < 10:
        scaled = max(base, 8)
        cap = 12
    elif minutes < 20:
        scaled = max(base, 12)
        cap = 16
    elif minutes < 40:
        scaled = max(base, 16)
        cap = 20
    else:
        scaled = max(base, 20)
        cap = 24
    return min(cap, scaled)


def _heuristic_pick_clips(
    *,
    segments: list[TranscriptSegment],
    duration: float,
    min_clip_sec: int,
    max_clip_sec: int,
    clip_count: int,
    user_request: str = "",
    target_categories: list[str] | None = None,
    feedback_examples: dict[str, list[HistoryEntry]] | None = None,
    chapters: list[dict] | None = None,
    content_analysis: ContentAnalysisReport | None = None,
    scene_cuts: list[float] | None = None,
    default_caption_style: CaptionStyleConfig | None = None,
    default_watermark: WatermarkConfig | None = None,
    default_cuts: CutConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[ClipCandidate]:
    """Parallel 5-Engine Full Content Analysis clip picker with feedback-weighted learning.

    Runs specialized engines concurrently:
      1. Hook & Viral Content Engine (3s hook strength, questions, claims, theme keywords)
      2. Audio Reaction & Energy Engine (laughter, raised voices, dynamic bursts, pacing shifts)
      3. Category Diversity Hunter (best distinct clip for every detected category)
      4. Retention & Watching-Peak Engine (heatmap/Most Replayed, retention buckets, chapters, movement)
      5. Visual Motion & Scene-Cut Engine (when scene_cuts from FFmpeg are available)
    Plus personalized keyword affinity from kept/discarded clip history.
    """
    target_total = _compute_dynamic_clip_count(duration, clip_count)
    cuts_list = sorted(scene_cuts or [])
    eng_label = "5" if cuts_list else "4"
    if progress_cb:
        progress_cb(
            18.0,
            f"Running {eng_label} parallel clip-picking engines (targeting up to {target_total} diverse clips)…",
        )

    # Feedback-weighted learning from user's kept / discarded clip history
    kept_tokens: set[str] = set()
    disc_tokens: set[str] = set()
    if feedback_examples:
        for h in feedback_examples.get("kept", []):
            kept_tokens.update(re.findall(r"[a-z0-9]{4,}", f"{h.title} {h.hook_text}".lower()))
        for h in feedback_examples.get("discarded", []):
            disc_tokens.update(re.findall(r"[a-z0-9]{4,}", f"{h.title} {h.hook_text}".lower()))
        disc_tokens -= kept_tokens

    all_words = _flatten_words(segments)
    req_tokens = {
        tok for tok in re.findall(r"[a-z0-9]{3,}", user_request.lower())
        if tok not in {"find", "the", "best", "clips", "clip", "moments", "moment", "video", "from", "with"}
    }
    clean_targets = [c.strip() for c in (target_categories or []) if c.strip() and c.strip().lower() != "all"]
    target_set = set(clean_targets)
    chapter_starts = [float(ch.get("start_time", -1.0)) for ch in (chapters or []) if ch.get("start_time") is not None]
    ca_keywords = set((content_analysis.top_keywords if content_analysis else [])[:10])
    ret_buckets = content_analysis.retention_curve if content_analysis else []
    target_dur = max(float(min_clip_sec), min(float(max_clip_sec), (min_clip_sec + max_clip_sec) / 2.0))

    # Build reusable candidate windows once so all 4 engines scan fast in parallel
    windows: list[dict] = []
    n = len(segments)
    for i in range(n):
        start_seg = segments[i]
        s = start_seg.start
        if duration > 0 and duration - s < max(8.0, min_clip_sec * 0.6):
            continue

        j = i
        while j + 1 < n and (segments[j].end - s) < target_dur:
            next_dur = segments[j + 1].end - s
            if next_dur > max_clip_sec and (segments[j].end - s) >= min_clip_sec:
                break
            j += 1

        window = segments[i : j + 1]
        e = window[-1].end
        win_dur = max(1.0, e - s)
        if win_dur < max(6.0, min_clip_sec * 0.5):
            continue

        joined_text = " ".join(seg.text for seg in window).strip()
        words_count = len(joined_text.split())
        if words_count < 8:
            continue

        all_tags = {t for seg in window for t in seg.tags}
        energies = [seg.energy_score for seg in window]
        max_energy = max(energies, default=0.0)
        avg_energy = sum(energies) / len(energies)
        # Dynamic energy swing ("movement" / pacing change inside the clip)
        energy_variance = (max_energy - min(energies, default=0.0)) if len(energies) > 1 else 0.0
        wps = words_count / win_dur
        category, mood_tags = _classify_clip_category(joined_text, all_tags, user_request, clean_targets)

        title_words = start_seg.text.strip().split()[:8]
        title = " ".join(title_words).rstrip(",;:-")
        if len(title) > 68:
            title = title[:65].rsplit(" ", 1)[0] + "…"
        excerpt = joined_text[:200].rstrip()
        if len(joined_text) > 200:
            excerpt = excerpt.rsplit(" ", 1)[0] + "…"

        windows.append({
            "idx": i,
            "start": s,
            "end": e,
            "dur": win_dur,
            "first_text": start_seg.text.strip(),
            "last_text": window[-1].text.strip(),
            "text": joined_text,
            "tags": all_tags,
            "max_energy": max_energy,
            "avg_energy": avg_energy,
            "energy_variance": energy_variance,
            "wps": wps,
            "seg_count": len(window),
            "category": category,
            "mood_tags": mood_tags,
            "title": title or "Highlight Moment",
            "description": f"[{category}] {excerpt}",
        })

    if not windows:
        step = max(float(min_clip_sec), duration / max(1, target_total))
        fallback: list[dict] = []
        for k in range(target_total):
            s = min(max(0.0, k * step), max(0.0, duration - min_clip_sec))
            e = min(duration, s + target_dur)
            if e > s + 2.0:
                fallback.append({
                    "start": s,
                    "end": e,
                    "title": f"Clip {k + 1}",
                    "description": "Evenly sampled highlight window.",
                    "score": 65.0,
                    "category": "Highlight",
                    "mood_tags": [],
                    "reason": "Evenly sampled highlight window.",
                })
        deduped = _dedupe_candidates(fallback, target_iou=0.35)[:target_total]
    else:
        def _engine_hook_content() -> list[tuple[int, float, str]]:
            picks: list[tuple[int, float, str]] = []
            for w in windows:
                ft = w["first_text"].lower()
                first_words = set(re.findall(r"[a-z0-9]+", ft)[:6])
                score = 30.0
                why: list[str] = []
                if "?" in w["first_text"]:
                    score += 18.0
                    why.append("question hook")
                if first_words & _HOOK_WORDS:
                    score += 18.0
                    why.append("strong opening hook")
                if re.search(r"\b\d+\b", w["first_text"]):
                    score += 8.0
                    why.append("numeric claim")
                if w["last_text"].endswith((".", "!", "?")):
                    score += 10.0
                if ca_keywords:
                    win_tok = set(re.findall(r"[a-z]{4,}", w["text"].lower()))
                    hits = len(ca_keywords & win_tok)
                    if hits:
                        score += min(16.0, hits * 4.5)
                        why.append("core theme match")
                if req_tokens:
                    win_req = set(re.findall(r"[a-z0-9]{3,}", w["text"].lower()))
                    rhits = len(req_tokens & win_req)
                    if rhits:
                        score += min(28.0, rhits * 10.0)
                        why.append("matches focus request")
                if target_set and w["category"] in target_set:
                    score += 24.0
                    why.append(f"selected {w['category']}")
                picks.append((w["idx"], min(99.0, score), ", ".join(why) or "strong narrative hook"))
            picks.sort(key=lambda x: x[1], reverse=True)
            return picks[: target_total * 2]

        def _engine_audio_reaction() -> list[tuple[int, float, str]]:
            picks: list[tuple[int, float, str]] = []
            for w in windows:
                tags = w["tags"]
                score = 22.0 + w["max_energy"] * 38.0 + w["avg_energy"] * 18.0 + w["energy_variance"] * 16.0
                why: list[str] = []
                if "LAUGHTER" in tags:
                    score += 18.0
                    why.append("laughter burst")
                if "RAISED VOICE" in tags:
                    score += 14.0
                    why.append("raised-voice emphasis")
                if "MOST REPLAYED" in tags:
                    score += 14.0
                    why.append("most replayed peak")
                if w["energy_variance"] >= 0.35:
                    why.append("high energy swing")
                picks.append((w["idx"], min(99.0, score), ", ".join(why) or "dynamic audio peak"))
            picks.sort(key=lambda x: x[1], reverse=True)
            return picks[: target_total * 2]

        def _engine_category_diversity() -> list[tuple[int, float, str]]:
            by_cat: dict[str, list[tuple[int, float, str]]] = {}
            for w in windows:
                cat = w["category"]
                base = 42.0 + w["max_energy"] * 24.0 + min(18.0, w["wps"] * 5.0)
                if target_set and cat in target_set:
                    base += 22.0
                by_cat.setdefault(cat, []).append((w["idx"], min(99.0, base), f"top {cat} moment"))
            picks: list[tuple[int, float, str]] = []
            for cat, items in by_cat.items():
                items.sort(key=lambda x: x[1], reverse=True)
                picks.extend(items[:3])  # up to 3 top candidates per category
            return picks

        def _engine_retention_pacing() -> list[tuple[int, float, str]]:
            picks: list[tuple[int, float, str]] = []
            for w in windows:
                score = 26.0 + min(22.0, w["wps"] * 6.0) + min(14.0, w["seg_count"] * 1.8)
                why: list[str] = []
                if w["wps"] >= 2.6:
                    why.append("fast-paced dialogue")
                if w["seg_count"] >= 6:
                    score += 8.0
                    why.append("rapid scene/line movement")
                if any(abs(cs - w["start"]) <= 5.0 for cs in chapter_starts):
                    score += 18.0
                    why.append("starts at video chapter")
                if ret_buckets and duration > 0:
                    mid_t = (w["start"] + w["end"]) / 2.0
                    b_idx = min(len(ret_buckets) - 1, max(0, int((mid_t / duration) * len(ret_buckets))))
                    eng_val = float(ret_buckets[b_idx].get("engagement", 40.0))
                    if eng_val >= 60.0:
                        score += min(20.0, (eng_val - 45.0) * 0.6)
                        why.append(f"retention peak ({int(eng_val)}%)")
                picks.append((w["idx"], min(99.0, score), ", ".join(why) or "strong retention & pacing"))
            picks.sort(key=lambda x: x[1], reverse=True)
            return picks[: target_total * 2]

        def _engine_motion_cuts() -> list[tuple[int, float, str]]:
            picks: list[tuple[int, float, str]] = []
            if not cuts_list:
                return picks
            for w in windows:
                s_t, e_t = w["start"], w["end"]
                hit_cuts = sum(1 for ct in cuts_list if s_t <= ct <= e_t)
                if hit_cuts <= 0:
                    continue
                cuts_per_min = (hit_cuts / max(1.0, w["dur"])) * 60.0
                score = min(99.0, 35.0 + cuts_per_min * 6.5)
                picks.append((w["idx"], score, f"{hit_cuts} visual scene cut(s)"))
            picks.sort(key=lambda x: x[1], reverse=True)
            return picks[: target_total * 2]

        with ThreadPoolExecutor(max_workers=5 if cuts_list else 4) as pool:
            f_hook = pool.submit(_engine_hook_content)
            f_audio = pool.submit(_engine_audio_reaction)
            f_cat = pool.submit(_engine_category_diversity)
            f_ret = pool.submit(_engine_retention_pacing)
            f_mot = pool.submit(_engine_motion_cuts) if cuts_list else None
            engine_results = {
                "Hook": f_hook.result(),
                "Audio": f_audio.result(),
                "Category": f_cat.result(),
                "Retention": f_ret.result(),
            }
            if f_mot is not None:
                mot_res = f_mot.result()
                if mot_res:
                    engine_results["Motion"] = mot_res

        win_by_idx = {w["idx"]: w for w in windows}
        fused: dict[int, dict] = {}
        for eng_name, items in engine_results.items():
            for w_idx, eng_score, eng_why in items:
                w = win_by_idx.get(w_idx)
                if not w:
                    continue
                entry = fused.get(w_idx)
                if entry is None:
                    entry = {
                        "start": w["start"],
                        "end": w["end"],
                        "title": w["title"],
                        "description": w["description"],
                        "category": w["category"],
                        "mood_tags": list(w["mood_tags"]),
                        "scores": [],
                        "engines": [],
                        "reasons": [],
                    }
                    fused[w_idx] = entry
                entry["scores"].append(eng_score)
                if eng_name not in entry["engines"]:
                    entry["engines"].append(eng_name)
                if eng_why and eng_why not in entry["reasons"]:
                    entry["reasons"].append(eng_why)

        candidates: list[dict] = []
        for entry in fused.values():
            avg_s = sum(entry["scores"]) / max(1, len(entry["scores"]))
            max_s = max(entry["scores"])
            consensus_bonus = max(0, len(entry["engines"]) - 1) * 4.5
            cat_boost = 18.0 if (target_set and entry["category"] in target_set) else 0.0
            fb_adj = 0.0
            if kept_tokens or disc_tokens:
                cand_tok = set(re.findall(r"[a-z0-9]{4,}", f"{entry['title']} {entry['description']}".lower()))
                k_hits = len(cand_tok & kept_tokens)
                d_hits = len(cand_tok & disc_tokens)
                fb_adj = min(8.0, k_hits * 2.5) - min(6.0, d_hits * 2.0)
                if k_hits > 0:
                    entry["reasons"].append("matches your kept-clip taste")
            final_score = min(99.0, max(45.0, 0.55 * max_s + 0.45 * avg_s + consensus_bonus + cat_boost + fb_adj))
            eng_badge = "+".join(entry["engines"])
            reason_txt = (
                f"[{eng_badge}] " + ", ".join(entry["reasons"][:4]).capitalize() + "."
            )
            candidates.append({
                "start": entry["start"],
                "end": entry["end"],
                "title": entry["title"],
                "description": entry["description"],
                "score": round(final_score, 1),
                "category": entry["category"],
                "mood_tags": entry["mood_tags"],
                "reason": reason_txt,
            })

        # Deduplicate overlapping windows, then enforce category diversity first before filling remaining slots
        all_deduped = _dedupe_candidates(candidates, target_iou=0.35)
        selected: list[dict] = []
        seen_cats: set[str] = set()
        # Pass 1: top non-overlapping clip from each distinct category
        for item in all_deduped:
            cat = item.get("category") or "Highlight"
            if cat not in seen_cats:
                selected.append(item)
                seen_cats.add(cat)
                if len(selected) >= target_total:
                    break
        # Pass 2: fill remaining slots with highest-scoring remaining candidates
        if len(selected) < target_total:
            selected_keys = {(round(x["start"], 1), round(x["end"], 1)) for x in selected}
            for item in all_deduped:
                key = (round(item["start"], 1), round(item["end"], 1))
                if key not in selected_keys:
                    selected.append(item)
                    selected_keys.add(key)
                    if len(selected) >= target_total:
                        break
        deduped = sorted(selected, key=lambda x: x["score"], reverse=True)

    clips: list[ClipCandidate] = []
    for item in deduped:
        s, e = _snap_and_clamp_clip(item["start"], item["end"], duration, min_clip_sec, max_clip_sec, all_words)
        clip_words = slice_words_for_clip(all_words, s, e)
        hook_text = " ".join(w.word for w in clip_words[:10]).strip()
        clips.append(
            ClipCandidate(
                id=uuid.uuid4().hex[:10],
                start=s,
                end=e,
                orig_start=s,
                orig_end=e,
                title=item["title"],
                description=item.get("description") or item["reason"],
                score=round(float(item["score"]), 1),
                category=item.get("category") or "Highlight",
                mood_tags=item.get("mood_tags") or [],
                reason=item["reason"],
                hook_text=hook_text,
                words=clip_words,
                caption_style=(default_caption_style or CaptionStyleConfig()).model_copy(deep=True),
                watermark=(default_watermark or WatermarkConfig()).model_copy(deep=True),
                cuts=(default_cuts or CutConfig()).model_copy(deep=True),
            )
        )
    clips.sort(key=lambda c: c.score, reverse=True)
    if progress_cb:
        cats_found = len({c.category for c in clips})
        progress_cb(
            100.0,
            f"Selected {len(clips)} clips across {cats_found} categories (4 parallel engines).",
        )
    return clips


def pick_clips(
    *,
    segments: list[TranscriptSegment],
    duration: float,
    settings: Settings,
    min_clip_sec: int = 20,
    max_clip_sec: int = 60,
    clip_count: int = 5,
    user_request: str = "",
    target_categories: list[str] | None = None,
    feedback_examples: dict[str, list[HistoryEntry]] | None = None,
    chapters: list[dict] | None = None,
    content_analysis: ContentAnalysisReport | None = None,
    scene_cuts: list[float] | None = None,
    default_caption_style: CaptionStyleConfig | None = None,
    default_watermark: WatermarkConfig | None = None,
    default_cuts: CutConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[ClipCandidate]:
    """Run Content-Analysis-guided LLM clip selection (or smart multimodal local selector)."""
    if not segments:
        raise LLMError("Transcript is empty — cannot pick clips.")

    if not settings.llm_configured or settings.llm_provider.lower().strip() == "heuristic":
        return _heuristic_pick_clips(
            segments=segments,
            duration=duration,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
            clip_count=clip_count,
            user_request=user_request,
            target_categories=target_categories,
            feedback_examples=feedback_examples,
            chapters=chapters,
            content_analysis=content_analysis,
            scene_cuts=scene_cuts,
            default_caption_style=default_caption_style,
            default_watermark=default_watermark,
            default_cuts=default_cuts,
            progress_cb=progress_cb,
        )

    chunks = build_transcript_chunks(
        segments,
        max_chars=settings.chunk_max_chars,
        overlap_sec=settings.chunk_overlap_sec,
    )
    all_words = _flatten_words(segments)
    feedback_block = _format_feedback_block(feedback_examples)
    clean_targets = [c.strip() for c in (target_categories or []) if c.strip() and c.strip().lower() != "all"]
    cat_block = (
        f"\nTARGET CATEGORIES TO PRIORITIZE: {', '.join(clean_targets)}. Focus on selecting clips that fit these categories."
        if clean_targets
        else ""
    )
    ca_block = ""
    if content_analysis:
        ca_block = (
            f"\nFULL CONTENT ANALYSIS INSIGHTS: {content_analysis.summary_insight} "
            f"Top Themes: {', '.join(content_analysis.top_keywords[:6])}. "
            f"Safety Score: {content_analysis.safety_score}/100."
        )
    intent_block = (
        f"\nSPECIFIC USER REQUEST: \"{user_request.strip()}\"\nPrioritize moments matching this request.{cat_block}{ca_block}"
        if user_request.strip()
        else f"{cat_block}{ca_block}"
    )

    system_prompt = (
        "You are an expert short-form video editor turning long videos into viral vertical clips.\n"
        f"Select the best self-contained moments lasting between {min_clip_sec} and {max_clip_sec} seconds.\n"
        "Rules:\n"
        "- Each clip MUST start with a strong hook (not mid-sentence, not filler intro).\n"
        "- Each clip MUST end on a complete thought or punchline.\n"
        "- Pay close attention to audio signal tags when present: [MOST REPLAYED], [LAUGHTER], [RAISED VOICE], [HIGH ENERGY].\n"
        "- Return ONLY a JSON array of objects, with exact keys: start (float seconds), end (float seconds), "
        "title (short punchy title, <= 70 chars), description (1-2 sentence summary of what happens in this clip), "
        "score (0-100 number), "
        f"category (one of: {', '.join(CLIP_CATEGORIES)}), "
        "mood_tags (array of 1-3 lowercase mood/topic tags), "
        "reason (1 concise sentence explaining why it works)."
    )

    max_workers = max(1, min(getattr(settings, "llm_concurrency", 4), len(chunks)))
    if progress_cb:
        progress_cb(8.0, f"Analyzing {len(chunks)} transcript chunk(s) using {max_workers} parallel worker(s)…")

    def _run_chunk(chunk_idx: int, chunk: list[TranscriptSegment]) -> list[dict]:
        if cancel_event and cancel_event.is_set():
            raise LLMError("Clip picking cancelled.")
        user_prompt = (
            f"Video total duration: {duration:.1f}s. Pick up to {clip_count} standout clips from this transcript section.\n"
            f"{intent_block}\n"
            f"{feedback_block}\n\n"
            f"TRANSCRIPT (timestamps in seconds):\n{_format_chunk_text(chunk)}\n\n"
            "Return ONLY the JSON array."
        )
        reply = _call_llm_text(system_prompt, user_prompt, settings)
        parsed = _extract_json(reply)
        items = parsed if isinstance(parsed, list) else parsed.get("clips", [])
        if not isinstance(items, list):
            return []
        found: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                s = float(item["start"])
                e = float(item["end"])
                score = max(0.0, min(100.0, float(item.get("score", 70))))
            except (KeyError, ValueError, TypeError):
                continue
            if e <= s + 1.0:
                continue
            title = str(item.get("title") or "Untitled Clip").strip()[:80]
            reason = str(item.get("reason") or "Strong self-contained moment.").strip()[:320]
            desc = str(item.get("description") or reason).strip()[:400]
            raw_cat = str(item.get("category") or "").strip()
            cat = raw_cat if raw_cat in CLIP_CATEGORIES else _classify_clip_category(f"{title} {reason}")[0]
            mtags = [str(t).strip().lower() for t in (item.get("mood_tags") or []) if str(t).strip()][:4]
            found.append({
                "start": s,
                "end": e,
                "title": title,
                "description": desc,
                "score": score,
                "category": cat,
                "mood_tags": mtags or [cat.lower()],
                "reason": reason,
            })
        return found

    raw_candidates: list[dict] = []
    done_count = 0
    try:
        if max_workers == 1:
            for idx, chunk in enumerate(chunks):
                raw_candidates.extend(_run_chunk(idx, chunk))
                done_count += 1
                if progress_cb:
                    pct = 10.0 + (done_count / len(chunks)) * 65.0
                    progress_cb(pct, f"Analyzed {done_count}/{len(chunks)} transcript chunk(s)…")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_chunk, idx, chunk) for idx, chunk in enumerate(chunks)]
                for fut in as_completed(futs):
                    raw_candidates.extend(fut.result())
                    done_count += 1
                    if progress_cb:
                        pct = 10.0 + (done_count / len(chunks)) * 65.0
                        progress_cb(pct, f"Analyzed {done_count}/{len(chunks)} transcript chunks in parallel…")

        deduped = _dedupe_candidates(raw_candidates)
        if not deduped:
            raise LLMError("The LLM did not return any usable clip candidates.")
    except LLMError as exc:
        if cancel_event and cancel_event.is_set():
            raise
        logger.warning("Remote LLM provider (%s:%s) failed (%s); falling back to PlotDrop Local Smart Engine.", settings.llm_provider, settings.llm_model, exc)
        if progress_cb:
            progress_cb(30.0, f"LLM API unavailable ({settings.llm_provider}); using PlotDrop Local Smart Engine…")
        return _heuristic_pick_clips(
            segments=segments,
            duration=duration,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
            clip_count=clip_count,
            user_request=user_request,
            target_categories=target_categories,
            chapters=chapters,
            content_analysis=content_analysis,
            default_caption_style=default_caption_style,
            default_watermark=default_watermark,
            default_cuts=default_cuts,
            progress_cb=progress_cb,
        )

    # Second-stage final ranking when multiple chunks produced more than clip_count candidates
    selected = deduped
    if len(chunks) > 1 and len(deduped) > clip_count:
        if progress_cb:
            progress_cb(82.0, f"Ranking {len(deduped)} candidates across chunks to pick the best {clip_count}...")
        rank_sys = (
            "You are performing final ranking to select the absolute best vertical short clips. "
            f"Return ONLY valid JSON: {{\"selected_ids\": [list of up to {clip_count} integer IDs in best-first order]}}."
        )
        numbered = [
            {
                "id": i,
                "start": round(c["start"], 1),
                "end": round(c["end"], 1),
                "duration": round(c["end"] - c["start"], 1),
                "score": c["score"],
                "title": c["title"],
                "reason": c["reason"],
            }
            for i, c in enumerate(deduped)
        ]
        rank_user = (
            f"{intent_block}\n{feedback_block}\n\n"
            f"CANDIDATES:\n{json.dumps(numbered, indent=2)}\n\n"
            f"Choose the top {clip_count} diverse, non-redundant clips."
        )
        try:
            rank_reply = _call_llm_text(rank_sys, rank_user, settings)
            rank_json = _extract_json(rank_reply)
            sel_ids = rank_json.get("selected_ids", []) if isinstance(rank_json, dict) else []
            ordered = [deduped[i] for i in sel_ids if isinstance(i, int) and 0 <= i < len(deduped)]
            if ordered:
                selected = ordered
        except LLMError as exc:
            logger.warning("Final ranking pass failed (%s); falling back to score sort.", exc)

    final_raw = selected[:clip_count]
    clips: list[ClipCandidate] = []
    for item in final_raw:
        s, e = _snap_and_clamp_clip(item["start"], item["end"], duration, min_clip_sec, max_clip_sec, all_words)
        clip_words = slice_words_for_clip(all_words, s, e)
        hook_text = " ".join(w.word for w in clip_words[:10]).strip()
        fallback_cat, fallback_tags = _classify_clip_category(
            f"{item['title']} {item['reason']} {hook_text}", user_request=user_request
        )
        clips.append(
            ClipCandidate(
                id=uuid.uuid4().hex[:10],
                start=s,
                end=e,
                orig_start=s,
                orig_end=e,
                title=item["title"],
                description=item.get("description") or f"[{item.get('category') or fallback_cat}] {item['reason']}",
                score=round(float(item["score"]), 1),
                category=item.get("category") or fallback_cat,
                mood_tags=item.get("mood_tags") or fallback_tags,
                reason=item["reason"],
                hook_text=hook_text,
                words=clip_words,
                caption_style=(default_caption_style or CaptionStyleConfig()).model_copy(deep=True),
                watermark=(default_watermark or WatermarkConfig()).model_copy(deep=True),
                cuts=(default_cuts or CutConfig()).model_copy(deep=True),
            )
        )

    clips.sort(key=lambda c: c.score, reverse=True)
    if progress_cb:
        progress_cb(100.0, f"Selected {len(clips)} clips.")
    return clips


def _local_clip_metadata(clip: ClipCandidate, transcript_excerpt: str) -> ClipMetadata:
    words = re.findall(r"[A-Za-z0-9]{4,}", f"{clip.title} {transcript_excerpt}")
    tags = []
    for w in words:
        tag = f"#{w.lower()}"
        if tag not in tags:
            tags.append(tag)
        if len(tags) >= 5:
            break
    if "#shorts" not in tags:
        tags.insert(0, "#shorts")
    return ClipMetadata(title=clip.title[:70], hashtags=tags[:6])


def test_llm_connection(settings: Settings) -> dict:
    """Verify the configured LLM provider & model respond cleanly."""
    provider = settings.llm_provider.lower().strip()
    if provider == "heuristic":
        return {"ok": True, "provider": "heuristic", "model": settings.llm_model or "plotdrop-v2", "message": "PlotDrop Local Smart Engine is ready (offline, no API key required)."}
    if not settings.llm_configured:
        return {"ok": False, "provider": provider, "model": settings.llm_model, "message": f"{provider} is missing an API key (or base URL)."}
    try:
        reply = _call_llm_text(
            "Reply with valid JSON: {\"status\": \"ok\"}",
            "Ping test.",
            settings,
        )
        return {"ok": True, "provider": provider, "model": settings.llm_model, "message": f"Connected to {provider} ({settings.llm_model}): {reply[:80]}"}
    except LLMError as exc:
        return {"ok": False, "provider": provider, "model": settings.llm_model, "message": str(exc)}


def generate_clip_metadata(
    *,
    clip: ClipCandidate,
    source_title: str,
    user_request: str,
    settings: Settings,
) -> ClipMetadata:
    """Generate a punchy title and relevant hashtags for a single clip."""
    transcript_excerpt = " ".join(w.word for w in clip.words)[:1800]
    if not settings.llm_configured or settings.llm_provider.lower().strip() == "heuristic":
        return _local_clip_metadata(clip, transcript_excerpt)

    sys_prompt = (
        "You write crisp, engaging titles and hashtags for vertical short-form videos (Reels/Shorts/TikTok). "
        "Return ONLY valid JSON: {\"title\": \"...\", \"hashtags\": [\"#tag1\", \"#tag2\", ...]} with 5-8 hashtags."
    )
    user_prompt = (
        f"Source video: {source_title}\n"
        f"Title: {clip.title}\n"
        f"Why this moment works: {clip.reason}\n"
        f"User focus: {user_request or 'General best moments'}\n"
        f"Transcript excerpt: {transcript_excerpt}"
    )
    try:
        reply = _call_llm_text(sys_prompt, user_prompt, settings)
        parsed = _extract_json(reply)
    except LLMError as exc:
        logger.warning("Metadata LLM call failed (%s); using local fallback.", exc)
        return _local_clip_metadata(clip, transcript_excerpt)
    title = str(parsed.get("title") or clip.title).strip()[:90]
    raw_tags = parsed.get("hashtags") or []
    hashtags: list[str] = []
    for t in raw_tags:
        cleaned = re.sub(r"[^a-zA-Z0-9_]", "", str(t))
        if cleaned:
            tag = f"#{cleaned.lower()}"
            if tag not in hashtags:
                hashtags.append(tag)
    return ClipMetadata(title=title, hashtags=hashtags[:10])


_PROFANITY_TERMS = {
    "fuck", "fucking", "shit", "bitch", "asshole", "bastard", "bullshit", "crap", "damn", "dick", "piss", "wtf",
}
_GUIDELINE_RISK_TERMS = {
    "kill", "murder", "suicide", "terrorist", "bomb", "cocaine", "heroin", "meth", "slur", "nazi", "violence",
}
_COPYRIGHT_CUE_TERMS = {
    "music", "singing", "lyrics", "chorus", "vevo", "soundtrack", "remix", "copyright", "trademark",
}


def _mask_word(word: str) -> str:
    clean = word.strip()
    if len(clean) <= 2:
        return "*" * len(clean)
    return clean[0] + ("*" * (len(clean) - 2)) + clean[-1]


def audit_content_safety(
    segments: list[TranscriptSegment],
    duration: float,
    source_title: str = "",
) -> dict:
    """Pass 3: Audit transcript & audio cues for copyright and platform community guideline risks."""
    flagged: list[dict[str, str | float]] = []
    profanity_hits = 0
    guideline_hits = 0
    copyright_hits = 0

    title_low = (source_title or "").lower()
    if any(k in title_low for k in ("official music video", "lyric video", "vevo", "full album")):
        copyright_hits += 2
        flagged.append({
            "time": 0.0,
            "end": min(5.0, float(duration or 5.0)),
            "term": "Music / Official Audio Title",
            "kind": "copyright",
            "severity": "high",
        })

    for seg in segments:
        raw_text = seg.text or ""
        low = raw_text.lower()
        if any(cue in low for cue in ("[music]", "[singing]", "♪")):
            copyright_hits += 1
            flagged.append({
                "time": round(seg.start, 2),
                "end": round(seg.end, 2),
                "term": "[Music/Singing Cue]",
                "kind": "copyright",
                "severity": "medium",
            })

        words_iter = seg.words or [WordTimestamp(word=tok, start=seg.start, end=seg.end) for tok in raw_text.split()]
        for w in words_iter:
            norm = re.sub(r"[^a-z]", "", (w.word or "").lower())
            if not norm:
                continue
            if norm in _PROFANITY_TERMS:
                profanity_hits += 1
                flagged.append({
                    "time": round(w.start, 2),
                    "end": round(max(w.start + 0.15, w.end), 2),
                    "term": norm,
                    "kind": "profanity",
                    "severity": "medium",
                })
            elif norm in _GUIDELINE_RISK_TERMS:
                guideline_hits += 1
                flagged.append({
                    "time": round(w.start, 2),
                    "end": round(max(w.start + 0.15, w.end), 2),
                    "term": norm,
                    "kind": "guideline",
                    "severity": "high",
                })
            elif norm in _COPYRIGHT_CUE_TERMS:
                copyright_hits += 1

    penalty = profanity_hits * 4.5 + guideline_hits * 10.0 + copyright_hits * 7.5
    safety_score = round(max(15.0, min(100.0, 100.0 - penalty)), 1)

    platform_safety = {
        "YouTube": "Safe" if (guideline_hits == 0 and copyright_hits <= 1) else ("Caution" if copyright_hits <= 3 else "Review Needed"),
        "TikTok": "Safe" if (profanity_hits <= 1 and guideline_hits == 0) else "Auto-Clean Recommended",
        "Instagram Reels": "Safe" if (guideline_hits == 0 and copyright_hits <= 1) else "Auto-Clean Recommended",
        "LinkedIn": "Safe" if (profanity_hits == 0 and guideline_hits == 0) else "Enable Profanity Mask",
    }
    return {
        "safety_score": safety_score,
        "platform_safety": platform_safety,
        "flagged_risks": flagged[:25],
    }


def sanitize_words_for_safety(
    words: list[WordTimestamp],
    clip_start: float = 0.0,
) -> tuple[list[WordTimestamp], list[tuple[float, float]]]:
    """Mask profanity/guideline words in captions and return mute (start, end) windows relative to clip_start."""
    sanitized: list[WordTimestamp] = []
    mute_windows: list[tuple[float, float]] = []
    for w in words:
        norm = re.sub(r"[^a-z]", "", (w.word or "").lower())
        if norm in _PROFANITY_TERMS or norm in _GUIDELINE_RISK_TERMS:
            masked = re.sub(r"[A-Za-z]+", lambda m: _mask_word(m.group(0)), w.word)
            sanitized.append(w.model_copy(update={"word": masked}))
            rel_s = max(0.0, w.start - clip_start)
            rel_e = max(rel_s + 0.12, w.end - clip_start)
            mute_windows.append((round(rel_s, 3), round(rel_e, 3)))
        else:
            sanitized.append(w)
    return sanitized, mute_windows


def run_sequential_content_analysis(
    *,
    segments: list[TranscriptSegment],
    duration: float,
    audio_analysis: AudioAnalysis | None = None,
    clips: list[ClipCandidate] | None = None,
    chapters: list[dict] | None = None,
    source_title: str = "",
    web_topics: list[str] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> ContentAnalysisReport:
    """Run 4 sequential content-analysis passes one by one, fusing all findings at the end."""
    passes: list[dict[str, str]] = []

    if progress_cb:
        progress_cb(20.0, "Pass 1/4: Acoustic energy, laughter & silence mapping…")
    sig_count = (
        len(audio_analysis.raised_voices) + len(audio_analysis.laughter)
        if audio_analysis
        else 0
    )
    passes.append({
        "pass": "Pass 1 · Acoustic & Energy",
        "status": "done",
        "detail": f"Mapped {sig_count} energy/laughter events across {duration:.0f}s.",
    })

    if progress_cb:
        progress_cb(45.0, "Pass 2/4: Linguistic pacing, hook strength & sentiment analysis…")
    base_report = build_content_analysis(
        segments=segments,
        duration=duration,
        audio_analysis=audio_analysis,
        clips=clips,
        chapters=chapters,
        web_topics=web_topics,
    )
    passes.append({
        "pass": "Pass 2 · Linguistic & Sentiment",
        "status": "done",
        "detail": f"{base_report.speaking_wpm:.0f} WPM ({base_report.pacing_label}) · Hook {base_report.hook_score:.0f}/100 · Vocab {base_report.vocab_richness_pct:.0f}%.",
    })

    if progress_cb:
        progress_cb(72.0, "Pass 3/4: Copyright & platform guideline safety audit…")
    safety = audit_content_safety(segments, duration, source_title=source_title)
    passes.append({
        "pass": "Pass 3 · Copyright & Guideline Audit",
        "status": "done",
        "detail": f"Safety {safety['safety_score']:.0f}/100 · {len(safety['flagged_risks'])} flagged cue(s) across YouTube/TikTok/IG/LinkedIn.",
    })

    if progress_cb:
        progress_cb(92.0, "Pass 4/4: Cross-pass synthesis & actionable recommendations…")
    recs = list(base_report.recommendations)
    if safety["flagged_risks"]:
        recs.append(
            f"Safety Audit flagged {len(safety['flagged_risks'])} cue(s) — keep Auto Safety Clean enabled to mask captions/mute audio & apply Copyright Safe Remix."
        )
    else:
        recs.append("All 4 platform safety checks passed cleanly with zero profanity or copyright cues.")

    passes.append({
        "pass": "Pass 4 · Multi-Pass Synthesis",
        "status": "done",
        "detail": f"Final Viral Readiness {base_report.viral_score:.0f}/100 · {len(recs)} recommendations generated.",
    })

    return base_report.model_copy(
        update={
            "safety_score": safety["safety_score"],
            "platform_safety": safety["platform_safety"],
            "flagged_risks": safety["flagged_risks"],
            "recommendations": recs,
            "analysis_passes": passes,
        }
    )


_STOP_WORDS = {
    "this", "that", "with", "from", "they", "them", "their", "there", "these", "those",
    "what", "when", "where", "which", "while", "will", "would", "could", "should",
    "have", "having", "been", "being", "were", "just", "like", "know", "really",
    "about", "into", "over", "after", "before", "because", "then", "than", "very",
    "some", "more", "most", "much", "many", "only", "also", "even", "well", "back",
    "here", "right", "yeah", "okay", "going", "want", "think", "make", "said", "says",
    "your", "youre", "dont", "cant", "didnt", "thats", "hes", "shes", "were",
}


def build_content_analysis(
    *,
    segments: list[TranscriptSegment],
    duration: float,
    audio_analysis: AudioAnalysis | None = None,
    clips: list[ClipCandidate] | None = None,
    chapters: list[dict] | None = None,
    web_topics: list[str] | None = None,
) -> ContentAnalysisReport:
    """Compute full-video speech pacing, energy peaks, keywords, category distribution, and editorial insight."""
    all_words = _flatten_words(segments)
    total_words = len(all_words) if all_words else sum(len(s.text.split()) for s in segments)
    total_segments = len(segments)
    eff_dur = max(1.0, float(duration or (segments[-1].end if segments else 1.0)))

    silences = audio_analysis.silences if audio_analysis else []
    silence_sec = sum(max(0.0, e - s) for s, e in silences)
    silence_pct = round(min(95.0, (silence_sec / eff_dur) * 100.0), 1)
    speech_pct = round(max(5.0, 100.0 - silence_pct), 1)
    speaking_sec = max(1.0, eff_dur - silence_sec)
    wpm = round((total_words / speaking_sec) * 60.0, 1) if total_words > 0 else 0.0

    if wpm <= 0:
        pacing = "No Speech"
    elif wpm < 110:
        pacing = "Calm / Deliberate"
    elif wpm < 145:
        pacing = "Conversational"
    elif wpm < 175:
        pacing = "Fast-Paced"
    else:
        pacing = "High-Velocity"

    # Average energy across energy_curve or segments
    curve = audio_analysis.energy_curve if audio_analysis else []
    if curve:
        avg_e = sum(float(pt.get("e", 0.0)) for pt in curve) / len(curve)
    elif segments:
        avg_e = sum(float(s.energy_score or 0.0) for s in segments) / len(segments)
    else:
        avg_e = 0.0
    avg_energy_pct = round(max(0.0, min(100.0, avg_e * 100.0)), 1)

    # Top keywords, vocabulary richness, filler rate, and avg sentence length
    freq: Counter[str] = Counter()
    unique_tokens: set[str] = set()
    total_alpha_tokens = 0
    for seg in segments:
        for tok in re.findall(r"[a-zA-Z]{2,}", seg.text.lower()):
            total_alpha_tokens += 1
            unique_tokens.add(tok)
            if len(tok) >= 4 and tok not in _STOP_WORDS:
                freq[tok] += 1
    top_keywords = [w for w, _ in freq.most_common(10)]
    vocab_richness_pct = round(min(100.0, (len(unique_tokens) / max(1, total_alpha_tokens)) * 100.0), 1)
    filler_count = sum(1 for w in all_words if w.is_filler)
    filler_rate_per_min = round((filler_count / max(0.25, eff_dur / 60.0)), 1)
    avg_sentence_words = round(total_words / max(1, total_segments), 1)

    # Opening Hook Strength (first 15 seconds)
    intro_segs = [s for s in segments if s.start < 15.0]
    intro_text = " ".join(s.text for s in intro_segs)
    intro_words = set(re.findall(r"[a-z0-9]+", intro_text.lower()))
    hook_score = 48.0
    if "?" in intro_text:
        hook_score += 18.0
    if intro_words & _HOOK_WORDS:
        hook_score += 16.0
    if re.search(r"\b\d+\b", intro_text):
        hook_score += 8.0
    if len(intro_text.split()) >= 18:
        hook_score += 10.0
    hook_score = round(min(99.0, hook_score), 1)

    # Sentiment / Emotion Profile (%) across entire transcript
    sent_raw = {
        "Positive / Inspiring": len(unique_tokens & (_CATEGORY_LEXICONS["Motivational"] | _CATEGORY_LEXICONS["Emotional"])) + 1,
        "Humor / Fun": len(unique_tokens & _CATEGORY_LEXICONS["Funny"]) + (len(audio_analysis.laughter) * 2 if audio_analysis else 0),
        "Intense / Urgent": len(unique_tokens & (_CATEGORY_LEXICONS["Angry"] | _CATEGORY_LEXICONS["Shocking"])) + (len(audio_analysis.raised_voices) if audio_analysis else 0),
        "Emotional / Deep": len(unique_tokens & _CATEGORY_LEXICONS["Sad"]),
        "Informative": len(unique_tokens & (_CATEGORY_LEXICONS["Educational"] | _CATEGORY_LEXICONS["Debate"])) + 1,
    }
    sent_sum = max(1, sum(sent_raw.values()))
    sentiment_profile = {k: round((v / sent_sum) * 100.0, 1) for k, v in sent_raw.items()}

    # 10-Bucket Engagement & Retention Curve (0%..100%)
    retention_curve: list[dict[str, float | str]] = []
    bucket_dur = eff_dur / 10.0
    for b in range(10):
        bs = b * bucket_dur
        be = (b + 1) * bucket_dur
        b_segs = [s for s in segments if s.end > bs and s.start < be]
        b_curve = [float(pt.get("e", 0.0)) for pt in curve if bs <= float(pt.get("t", 0.0)) < be]
        base_e = (sum(b_curve) / len(b_curve)) if b_curve else (
            sum(float(s.energy_score or 0.35) for s in b_segs) / max(1, len(b_segs)) if b_segs else 0.2
        )
        speech_density = min(1.0, sum(len(s.text.split()) for s in b_segs) / max(1.0, bucket_dur * 2.5))
        eng_val = round(min(100.0, max(12.0, (0.65 * base_e + 0.35 * speech_density) * 100.0)), 1)
        retention_curve.append({"bucket": f"{b * 10}%", "time": round(bs, 1), "engagement": eng_val})

    # Peak moments (laughter, raised voices, most replayed)
    peaks: list[dict[str, float | str]] = []
    if audio_analysis:
        for s, e, sc in audio_analysis.laughter[:4]:
            peaks.append({"time": round(s, 1), "label": "Laughter burst", "score": round(float(sc), 1)})
        for s, e, sc in audio_analysis.raised_voices[:4]:
            peaks.append({"time": round(s, 1), "label": "High energy / Peak", "score": round(float(sc), 1)})
    for seg in sorted(segments, key=lambda x: x.energy_score, reverse=True)[:4]:
        if seg.energy_score >= 0.55 or seg.tags:
            lbl = seg.tags[0].title() if seg.tags else "Energy peak"
            if not any(abs(float(p["time"]) - seg.start) < 6.0 for p in peaks):
                peaks.append({"time": round(seg.start, 1), "label": lbl, "score": round(seg.energy_score * 100.0, 1)})
    peaks.sort(key=lambda p: float(p["score"]), reverse=True)
    peak_moments = peaks[:6]

    # Category breakdown across picked clips
    cat_counts: Counter[str] = Counter()
    for c in (clips or []):
        cat_counts[c.category or "Highlight"] += 1

    # Composite Viral Readiness Score (0..100)
    top_clip_avg = (sum(c.score for c in (clips or [])[:3]) / max(1, len((clips or [])[:3]))) if clips else 65.0
    viral_score = round(
        min(
            99.0,
            max(
                40.0,
                0.35 * hook_score + 0.35 * top_clip_avg + 0.15 * speech_pct + 0.15 * min(100.0, len(peak_moments) * 18.0 + avg_energy_pct * 0.5),
            ),
        ),
        1,
    )

    # Best Platform Fit & Actionable Recommendations
    best_platforms: list[str] = ["YouTube 16:9 Landscape"]
    if wpm >= 130 or len(peak_moments) >= 2:
        best_platforms.append("YouTube Shorts / Reels (9:16)")
    if "Informative" in max(sentiment_profile.items(), key=lambda kv: kv[1])[0] or vocab_richness_pct >= 45:
        best_platforms.append("LinkedIn / X (1:1)")
    else:
        best_platforms.append("Instagram Feed (4:5)")

    recommendations: list[str] = []
    if hook_score < 68:
        recommendations.append("Strengthen the opening 5 seconds with a sharper question or bold claim to boost retention.")
    else:
        recommendations.append(f"Strong opening hook ({hook_score:.0f}/100) — keep the first 10s uncropped as your lead-in.")
    if silence_pct > 15.0:
        recommendations.append(f"{silence_pct:.0f}% dead air detected ({silence_sec:.1f}s) — enable Auto Silence Cuts in Audio & Cuts.")
    if filler_rate_per_min >= 4.0:
        recommendations.append(f"Detected {filler_count} filler words ({filler_rate_per_min:.1f}/min) — enable Filler Removal for tighter pacing.")
    if peak_moments:
        recommendations.append(f"Anchor thumbnails/chapters around peak at {format_timestamp(float(peak_moments[0]['time']))} ({peak_moments[0]['label']}).")

    # Actionable editorial insight
    parts: list[str] = []
    if wpm > 0:
        parts.append(f"{wpm:.0f} WPM ({pacing})")
    parts.append(f"Viral {viral_score:.0f}/100")
    parts.append(f"Hook {hook_score:.0f}/100")
    parts.append(f"{speech_pct:.0f}% speech")
    if top_keywords:
        parts.append(f"themes: {', '.join(top_keywords[:4])}")
    summary_insight = " · ".join(parts) + "." if parts else "Ready for clip review and export."

    return ContentAnalysisReport(
        total_words=total_words,
        total_segments=total_segments,
        speaking_wpm=wpm,
        pacing_label=pacing,
        speech_ratio_pct=speech_pct,
        silence_ratio_pct=silence_pct,
        avg_energy_pct=avg_energy_pct,
        hook_score=hook_score,
        viral_score=viral_score,
        vocab_richness_pct=vocab_richness_pct,
        filler_count=filler_count,
        filler_rate_per_min=filler_rate_per_min,
        avg_sentence_words=avg_sentence_words,
        sentiment_profile=sentiment_profile,
        retention_curve=retention_curve,
        best_platforms=best_platforms,
        recommendations=recommendations,
        peak_moments=peak_moments,
        category_breakdown=dict(cat_counts),
        top_keywords=top_keywords,
        web_topics=list(web_topics or []),
        chapters_count=len(chapters or []),
        summary_insight=summary_insight,
    )
