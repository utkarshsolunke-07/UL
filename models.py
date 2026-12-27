"""Pydantic schemas for jobs, transcripts, clips, captions, presets, and history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float = 1.0
    is_filler: bool = False


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    energy_score: float = 0.0


class AudioSignalWindow(BaseModel):
    start: float
    end: float
    rms_db: float
    z_score: float
    label: Literal["normal", "raised_voice", "laughter", "silence"] = "normal"


class AudioAnalysis(BaseModel):
    baseline_rms_db: float = -30.0
    peak_rms_db: float = -6.0
    silences: list[tuple[float, float]] = Field(default_factory=list)
    raised_voices: list[tuple[float, float, float]] = Field(default_factory=list)
    laughter: list[tuple[float, float, float]] = Field(default_factory=list)
    energy_curve: list[dict[str, float | str]] = Field(default_factory=list)


class CaptionStyleConfig(BaseModel):
    style: Literal["highlight", "popin", "minimal"] = "highlight"
    font_family: str = "Arial"
    font_size: int = Field(default=68, ge=28, le=120)
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#F59E0B"
    outline_color: str = "#111111"
    outline_width: float = Field(default=4.0, ge=0.0, le=12.0)
    shadow_depth: float = Field(default=2.0, ge=0.0, le=8.0)
    position: Literal["top", "middle", "bottom"] = "bottom"
    margin_v: int = Field(default=220, ge=40, le=900)
    words_per_line: int = Field(default=4, ge=1, le=10)
    uppercase: bool = True


class WatermarkConfig(BaseModel):
    enabled: bool = True
    text: str = "PlotDrop"
    position: Literal["top-left", "top-right", "bottom-left", "bottom-right"] = "top-right"
    opacity: float = Field(default=0.78, ge=0.1, le=1.0)
    font_size: int = Field(default=34, ge=16, le=72)


class CutConfig(BaseModel):
    remove_silences: bool = False
    min_silence_sec: float = Field(default=0.65, ge=0.25, le=3.0)
    silence_padding_sec: float = Field(default=0.12, ge=0.0, le=0.5)
    remove_fillers: bool = False
    custom_fillers: list[str] = Field(default_factory=list)


class EffectConfig(BaseModel):
    visual_effect: Literal["none", "cinematic", "warm_gold", "cool_ocean", "vibrant", "noir", "vignette", "zoom_pulse"] = "none"
    upscale_target: Literal["none", "1080p", "1440p"] = "none"
    upscale_engine: Literal["detail_cas", "cinema_clean", "anime_xbr", "lanczos_fast"] = "detail_cas"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    fade_in_sec: float = Field(default=0.0, ge=0.0, le=3.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0, le=3.0)
    studio_sound: bool = False
    audio_gain_db: float = Field(default=0.0, ge=-12.0, le=12.0)
    auto_safety_clean: bool = True
    copyright_safe_remix: bool = False


class ClipMetadata(BaseModel):
    title: str = ""
    hashtags: list[str] = Field(default_factory=list)


class ClipCandidate(BaseModel):
    id: str
    start: float
    end: float
    orig_start: float
    orig_end: float
    title: str
    description: str = ""
    score: float = Field(ge=0.0, le=100.0)
    category: str = "Highlight"
    mood_tags: list[str] = Field(default_factory=list)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5", "original"] = "16:9"
    crop_position: Literal["auto", "center", "left", "right"] = "auto"
    reason: str
    hook_text: str = ""
    status: Literal["active", "kept", "discarded"] = "active"
    words: list[WordTimestamp] = Field(default_factory=list)
    caption_style: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    cuts: CutConfig = Field(default_factory=CutConfig)
    effects: EffectConfig = Field(default_factory=EffectConfig)
    metadata: ClipMetadata | None = None
    exported_files: list[str] = Field(default_factory=list)


class VideoInfo(BaseModel):
    title: str = "Untitled video"
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 30.0
    has_audio: bool = True
    file_size_bytes: int = 0


class WorkerTaskStatus(BaseModel):
    label: str
    status: Literal["pending", "running", "done", "skipped", "error", "cancelled"] = "pending"
    progress: float = 0.0
    message: str = "Waiting…"


class ContentAnalysisReport(BaseModel):
    total_words: int = 0
    total_segments: int = 0
    speaking_wpm: float = 0.0
    pacing_label: str = "Balanced"
    speech_ratio_pct: float = 100.0
    silence_ratio_pct: float = 0.0
    avg_energy_pct: float = 0.0
    hook_score: float = 0.0
    viral_score: float = 0.0
    vocab_richness_pct: float = 0.0
    filler_count: int = 0
    filler_rate_per_min: float = 0.0
    avg_sentence_words: float = 0.0
    sentiment_profile: dict[str, float] = Field(default_factory=dict)
    retention_curve: list[dict[str, float | str]] = Field(default_factory=list)
    best_platforms: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    safety_score: float = 100.0
    platform_safety: dict[str, str] = Field(default_factory=dict)
    flagged_risks: list[dict[str, str | float]] = Field(default_factory=list)
    analysis_passes: list[dict[str, str]] = Field(default_factory=list)
    peak_moments: list[dict[str, float | str]] = Field(default_factory=list)
    category_breakdown: dict[str, int] = Field(default_factory=dict)
    top_keywords: list[str] = Field(default_factory=list)
    web_topics: list[str] = Field(default_factory=list)
    chapters_count: int = 0
    summary_insight: str = ""


class JobState(BaseModel):
    id: str
    source_type: Literal["url", "upload", "local_path"]
    source_label: str
    source_url: str | None = None
    youtube_id: str | None = None
    no_download: bool = False
    video_quality: str = "auto"
    audio_language: Literal["auto", "en", "hi"] = "auto"
    audio_mode: Literal["standard", "clear_voice", "podcast_boost", "original"] = "clear_voice"
    logo_text: str = "PlotDrop"
    chapters: list[dict] = Field(default_factory=list)
    video_path: str | None = None
    audio_path: str | None = None
    temp_dir: str | None = None
    status: Literal[
        "created",
        "downloading",
        "preparing",
        "transcribing",
        "analyzing_audio",
        "picking_clips",
        "ready",
        "exporting",
        "error",
        "cancelled",
        "done",
    ] = "created"
    progress: float = 0.0
    estimated_total_sec: float | None = None
    eta_sec: float | None = None
    stage_message: str = "Waiting to start"
    error: str | None = None
    user_request: str = ""
    target_categories: list[str] = Field(default_factory=list)
    mode: Literal["clips", "captions_only"] = "clips"
    preset_id: str | None = None
    min_clip_sec: int = 20
    max_clip_sec: int = 60
    language: str | None = None
    language_probability: float | None = None
    video_info: VideoInfo | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    audio_analysis: AudioAnalysis | None = None
    content_analysis: ContentAnalysisReport | None = None
    clips: list[ClipCandidate] = Field(default_factory=list)
    tasks: dict[str, WorkerTaskStatus] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class Preset(BaseModel):
    id: str
    name: str
    min_clip_sec: int = Field(default=20, ge=10, le=120)
    max_clip_sec: int = Field(default=60, ge=15, le=180)
    caption_style: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    cuts: CutConfig = Field(default_factory=CutConfig)


class CustomClipRequest(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.5)
    title: str = ""


class SettingsUpdateRequest(BaseModel):
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str = ""
    whisper_model: str = "base"
    export_preset: str = "veryfast"
    use_gpu_encoder: bool = True
    auto_rotate_ai: bool = True


class AIProfile(BaseModel):
    id: str
    name: str
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""
    enabled: bool = True


class AIRotationState(BaseModel):
    auto_rotate_ai: bool = True
    active_index: int = 0
    profiles: list[AIProfile] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class HistoryEntry(BaseModel):
    id: str
    decision: Literal["kept", "discarded"]
    title: str
    reason: str = ""
    hook_text: str = ""
    duration: float = 0.0
    score: float = 0.0
    user_request: str = ""
    source_title: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class AppPreferences(BaseModel):
    active_preset_id: str | None = None
    default_min_clip_sec: int = 20
    default_max_clip_sec: int = 60
    default_caption_style: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    default_watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    default_cuts: CutConfig = Field(default_factory=CutConfig)


class ExportRecord(BaseModel):
    id: str
    job_id: str
    clip_id: str
    filename: str
    title: str
    duration: float
    width: int
    height: int
    file_size_bytes: int
    created_at: str = Field(default_factory=utc_now_iso)
    mode: Literal["clips", "captions_only"] = "clips"
    has_captions: bool = True
    cuts_applied: bool = False
    removed_sec: float = 0.0
    metadata: ClipMetadata | None = None


class StartUrlJobRequest(BaseModel):
    url: str
    user_request: str = ""
    target_categories: list[str] = Field(default_factory=list)
    mode: Literal["clips", "captions_only"] = "clips"
    no_download: bool = False
    video_quality: Literal["auto", "1440", "1080", "720", "480"] = "720"
    audio_language: Literal["auto", "en", "hi"] = "auto"
    audio_mode: Literal["standard", "clear_voice", "podcast_boost", "original"] = "clear_voice"
    logo_text: str = "PlotDrop"
    min_clip_sec: int = Field(default=20, ge=10, le=120)
    max_clip_sec: int = Field(default=60, ge=15, le=180)
    preset_id: str | None = None


class StartLocalPathJobRequest(BaseModel):
    file_path: str
    user_request: str = ""
    target_categories: list[str] = Field(default_factory=list)
    mode: Literal["clips", "captions_only"] = "clips"
    audio_language: Literal["auto", "en", "hi"] = "auto"
    audio_mode: Literal["standard", "clear_voice", "podcast_boost", "original"] = "clear_voice"
    logo_text: str = "PlotDrop"
    min_clip_sec: int = Field(default=20, ge=10, le=120)
    max_clip_sec: int = Field(default=60, ge=15, le=180)
    preset_id: str | None = None


class ClipUpdateRequest(BaseModel):
    start: float | None = None
    end: float | None = None
    title: str | None = None
    description: str | None = None
    category: str | None = None
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5", "original"] | None = None
    crop_position: Literal["auto", "center", "left", "right"] | None = None
    status: Literal["active", "kept", "discarded"] | None = None
    words: list[WordTimestamp] | None = None
    caption_style: CaptionStyleConfig | None = None
    watermark: WatermarkConfig | None = None
    cuts: CutConfig | None = None
    effects: EffectConfig | None = None
    metadata: ClipMetadata | None = None


class RepickRequest(BaseModel):
    user_request: str = ""
    target_categories: list[str] = Field(default_factory=list)
    min_clip_sec: int = Field(default=20, ge=10, le=120)
    max_clip_sec: int = Field(default=60, ge=15, le=180)


class ExportRequest(BaseModel):
    burn_captions: bool = True
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5", "original"] | None = None
    crop_position: Literal["auto", "center", "left", "right"] | None = None
    caption_style: CaptionStyleConfig | None = None
    watermark: WatermarkConfig | None = None
    cuts: CutConfig | None = None
    effects: EffectConfig | None = None
    words: list[WordTimestamp] | None = None
    start: float | None = None
    end: float | None = None


class PresetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    min_clip_sec: int = Field(default=20, ge=10, le=120)
    max_clip_sec: int = Field(default=60, ge=15, le=180)
    caption_style: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    cuts: CutConfig = Field(default_factory=CutConfig)


class CustomClipRequest(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.5)
    title: str = ""


class SettingsUpdateRequest(BaseModel):
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str = ""
    whisper_model: str = "base"
    export_preset: str = "veryfast"
    use_gpu_encoder: bool = True
    auto_rotate_ai: bool = True


class AIProfile(BaseModel):
    id: str
    name: str
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""
    enabled: bool = True


class AIRotationState(BaseModel):
    auto_rotate_ai: bool = True
    active_index: int = 0
    profiles: list[AIProfile] = Field(default_factory=list)
