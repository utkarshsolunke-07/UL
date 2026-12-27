"""ASS subtitle generator supporting word-by-word highlight, bold pop-in, clean minimal, and watermark."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from app.models import CaptionStyleConfig, WatermarkConfig, WordTimestamp

logger = logging.getLogger(__name__)


def hex_to_ass_color(hex_color: str, alpha: float = 0.0) -> str:
    """Convert #RRGGBB HTML hex + alpha (0=opaque, 1=transparent) to ASS &HAABBGGRR."""
    raw = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        raw = "FFFFFF"
    try:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
    except ValueError:
        r, g, b = 255, 255, 255
    a = max(0, min(255, int(round(alpha * 255))))
    return f"&H{a:02X}{b:02X}{g:02X}{r:02X}"


def format_ass_time(seconds: float) -> str:
    """Format seconds as H:MM:SS.cc (centiseconds)."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape characters that carry meaning inside ASS override tags."""
    return (
        (text or "")
        .replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def list_available_fonts() -> list[str]:
    """Return a curated list of installed fonts suitable for captions across Windows/Linux/macOS."""
    if os.name == "nt":
        win_fonts = [
            "Arial",
            "Segoe UI",
            "Impact",
            "Calibri",
            "Verdana",
            "Trebuchet MS",
            "Georgia",
            "Tahoma",
            "Consolas",
            "Comic Sans MS",
        ]
        fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        if fonts_dir.exists():
            return win_fonts
        return ["Arial", "Segoe UI", "Impact"]

    preferred = [
        "DejaVu Sans",
        "Liberation Sans",
        "Noto Sans",
        "Noto Sans Bold",
        "Noto Serif",
        "DejaVu Serif",
        "Liberation Serif",
        "DejaVu Sans Mono",
        "Noto Sans Mono",
    ]
    try:
        proc = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode != 0:
            return ["DejaVu Sans", "Liberation Sans", "Noto Sans"]
        installed: set[str] = set()
        for line in proc.stdout.splitlines():
            for fam in line.split(","):
                cleaned = fam.strip()
                if cleaned:
                    installed.add(cleaned)
        ordered = [f for f in preferred if f in installed]
        if not ordered:
            ordered = sorted(installed)[:15]
        return ordered or ["DejaVu Sans"]
    except (OSError, subprocess.SubprocessError):
        return ["DejaVu Sans", "Liberation Sans", "Noto Sans"]


def group_words_into_lines(words: list[WordTimestamp], words_per_line: int = 4) -> list[list[WordTimestamp]]:
    """Group word timestamps into readable subtitle phrases breaking on pauses or sentence endings."""
    clean_words = [w for w in words if (w.word or "").strip() and w.end > w.start]
    if not clean_words:
        return []

    max_w = max(1, min(10, words_per_line))
    groups: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []

    for w in clean_words:
        if current:
            gap = w.start - current[-1].end
            prev_text = current[-1].word.strip()
            break_punct = prev_text.endswith((".", "!", "?")) and len(current) >= 2
            break_comma = prev_text.endswith((",", ";", ":")) and len(current) >= max(2, max_w - 1)
            if len(current) >= max_w or gap > 0.7 or break_punct or break_comma:
                groups.append(current)
                current = []
        current.append(w)

    if current:
        groups.append(current)
    return groups


def _position_alignment(position: str) -> int:
    # ASS numpad alignment: 8=top-center, 5=middle-center, 2=bottom-center
    return {"top": 8, "middle": 5, "bottom": 2}.get(position, 2)


def _watermark_alignment(position: str) -> int:
    return {
        "top-left": 7,
        "top-right": 9,
        "bottom-left": 1,
        "bottom-right": 3,
    }.get(position, 9)


def build_ass_subtitles(
    *,
    words: list[WordTimestamp],
    duration: float,
    style_cfg: CaptionStyleConfig,
    watermark: WatermarkConfig | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> str:
    """Build a complete ASS subtitle document sized to (play_res_x, play_res_y).

    `words` timestamps MUST already be relative to clip/video time (0.0 .. duration).
    Defaults to 1080x1920 vertical shorts; scales font sizes, outlines, and margins
    proportionally when targeting original landscape/square/custom video dimensions.
    """
    res_x = max(160, int(play_res_x or 1080))
    res_y = max(160, int(play_res_y or 1920))
    # Reference scale matches 1080x1920 AND 1920x1080 at scale=1.0, shrinking cleanly for 720p/480p.
    base_scale = min(res_x, res_y) / 1080.0
    v_scale = res_y / 1920.0

    font = (style_cfg.font_family or "DejaVu Sans").replace(",", " ").strip()
    primary = hex_to_ass_color(style_cfg.primary_color, 0.0)
    highlight = hex_to_ass_color(style_cfg.highlight_color, 0.0)
    outline = hex_to_ass_color(style_cfg.outline_color, 0.0)
    shadow = hex_to_ass_color("#000000", 0.45)
    alignment = _position_alignment(style_cfg.position)
    scaled_font_size = max(16, int(round(style_cfg.font_size * base_scale)))
    scaled_outline = max(0.0, style_cfg.outline_width * base_scale)
    scaled_shadow = max(0.0, style_cfg.shadow_depth * base_scale)
    margin_lr = max(24, int(round(72 * base_scale)))
    margin_v = max(20, int(round(style_cfg.margin_v * v_scale))) if style_cfg.position != "middle" else max(20, int(round(40 * base_scale)))
    bold_flag = -1 if style_cfg.style in ("highlight", "popin") else 0
    border_style = 1
    spacing = (1.0 if style_cfg.style == "popin" else 0.3) * base_scale

    wm_style_line = ""
    if watermark and watermark.enabled and watermark.text.strip():
        wm_alpha = max(0.0, min(0.92, 1.0 - float(watermark.opacity)))
        wm_primary = hex_to_ass_color("#FFFFFF", wm_alpha)
        wm_outline = hex_to_ass_color("#000000", min(0.95, wm_alpha + 0.2))
        wm_align = _watermark_alignment(watermark.position)
        wm_size = max(12, min(72, int(round(watermark.font_size * base_scale))))
        wm_mx = max(18, int(round(56 * base_scale)))
        wm_my = max(18, int(round(72 * v_scale)))
        wm_style_line = (
            f"\nStyle: Watermark,{font},{wm_size},{wm_primary},{wm_primary},{wm_outline},{shadow},"
            f"-1,0,0,0,100,100,{0.5 * base_scale:.2f},0,1,{2.0 * base_scale:.1f},{1.0 * base_scale:.1f},{wm_align},{wm_mx},{wm_mx},{wm_my},1"
        )

    header = f"""[Script Info]
Title: ClipForge Captions
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{scaled_font_size},{primary},{highlight},{outline},{shadow},{bold_flag},0,0,0,100,100,{spacing:.2f},0,{border_style},{scaled_outline:.1f},{scaled_shadow:.1f},{alignment},{margin_lr},{margin_lr},{margin_v},1{wm_style_line}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    max_dur = max(0.5, float(duration))

    def fmt_word(txt: str) -> str:
        t = escape_ass_text(txt)
        return t.upper() if style_cfg.uppercase else t

    # Clamp word timings cleanly into [0, max_dur]
    clipped_words: list[WordTimestamp] = []
    for w in words:
        ws = max(0.0, min(w.start, max_dur - 0.04))
        we = max(ws + 0.04, min(w.end, max_dur))
        if (w.word or "").strip():
            clipped_words.append(WordTimestamp(word=w.word.strip(), start=ws, end=we))

    groups = group_words_into_lines(clipped_words, words_per_line=style_cfg.words_per_line)

    for grp in groups:
        grp_start = grp[0].start
        grp_end = max(grp_start + 0.12, grp[-1].end)

        if style_cfg.style == "highlight":
            # Emit one crisp Dialogue per active word so the active word pops in color & scale
            for i, active_w in enumerate(grp):
                ev_start = active_w.start
                if i + 1 < len(grp):
                    ev_end = max(ev_start + 0.05, grp[i + 1].start)
                else:
                    ev_end = max(ev_start + 0.08, grp_end)
                ev_end = min(ev_end, max_dur)
                if ev_end <= ev_start + 0.01:
                    continue
                rendered_tokens: list[str] = []
                for j, tok in enumerate(grp):
                    w_txt = fmt_word(tok.word)
                    if j == i:
                        rendered_tokens.append(
                            rf"{{\c{highlight}\fscx110\fscy110}}{w_txt}{{\c{primary}\fscx100\fscy100}}"
                        )
                    else:
                        rendered_tokens.append(w_txt)
                events.append(
                    f"Dialogue: 1,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Default,,0,0,0,,{' '.join(rendered_tokens)}"
                )

        elif style_cfg.style == "popin":
            # Bold phrase pop-in with elastic bounce transform and highlight on active word
            for i, active_w in enumerate(grp):
                ev_start = active_w.start
                ev_end = max(ev_start + 0.06, grp[i + 1].start if i + 1 < len(grp) else grp_end)
                ev_end = min(ev_end, max_dur)
                if ev_end <= ev_start + 0.01:
                    continue
                prefix = (
                    r"{\fscx76\fscy76\t(0,85,\fscx112\fscy112)\t(85,155,\fscx100\fscy100)}"
                    if i == 0
                    else ""
                )
                tokens: list[str] = []
                for j, tok in enumerate(grp):
                    w_txt = fmt_word(tok.word)
                    if j == i:
                        tokens.append(rf"{{\c{highlight}}}{w_txt}{{\c{primary}}}")
                    else:
                        tokens.append(w_txt)
                events.append(
                    f"Dialogue: 1,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Default,,0,0,0,,{prefix}{' '.join(tokens)}"
                )

        else:  # minimal
            line_text = " ".join(fmt_word(tok.word) for tok in grp)
            ev_end = min(max_dur, grp_end)
            if ev_end > grp_start + 0.02:
                events.append(
                    f"Dialogue: 1,{format_ass_time(grp_start)},{format_ass_time(ev_end)},Default,,0,0,0,,{{\\fad(80,80)}}{line_text}"
                )

    if watermark and watermark.enabled and watermark.text.strip():
        wm_text = escape_ass_text(watermark.text)
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(max_dur)},Watermark,,0,0,0,,{wm_text}"
        )

    return header + "\n".join(events) + "\n"


def write_ass_file(
    output_path: Path,
    *,
    words: list[WordTimestamp],
    duration: float,
    style_cfg: CaptionStyleConfig,
    watermark: WatermarkConfig | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_ass_subtitles(
        words=words,
        duration=duration,
        style_cfg=style_cfg,
        watermark=watermark,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
    )
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    return _format_srt_time(seconds).replace(",", ".")


def build_srt_subtitles(words: list[WordTimestamp], words_per_line: int = 5, uppercase: bool = False) -> str:
    """Build standard SubRip (.srt) subtitle file content from word timestamps."""
    groups = group_words_into_lines(words, words_per_line=words_per_line)
    blocks: list[str] = []
    for idx, grp in enumerate(groups, start=1):
        start = max(0.0, grp[0].start)
        end = max(start + 0.2, grp[-1].end)
        text = " ".join(w.word.strip() for w in grp if w.word.strip())
        if uppercase:
            text = text.upper()
        blocks.append(f"{idx}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_vtt_subtitles(words: list[WordTimestamp], words_per_line: int = 5, uppercase: bool = False) -> str:
    """Build WebVTT (.vtt) subtitle file content from word timestamps."""
    groups = group_words_into_lines(words, words_per_line=words_per_line)
    blocks: list[str] = ["WEBVTT"]
    for grp in groups:
        start = max(0.0, grp[0].start)
        end = max(start + 0.2, grp[-1].end)
        text = " ".join(w.word.strip() for w in grp if w.word.strip())
        if uppercase:
            text = text.upper()
        blocks.append(f"{_format_vtt_time(start)} --> {_format_vtt_time(end)}\n{text}")
    return "\n\n".join(blocks) + "\n"
