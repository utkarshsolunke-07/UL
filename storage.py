"""Temporary file lifecycle management and persistent local JSON stores."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from app.config import Settings
from app.models import (
    AIProfile,
    AIRotationState,
    AppPreferences,
    CaptionStyleConfig,
    CutConfig,
    ExportRecord,
    HistoryEntry,
    JobState,
    Preset,
    WatermarkConfig,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _is_within(child: Path, parent: Path) -> bool:
    """Return True iff resolved child path strictly resides inside parent."""
    try:
        resolved_child = child.resolve()
        resolved_parent = parent.resolve()
        return resolved_child != resolved_parent and resolved_parent in resolved_child.parents
    except OSError:
        return False


def _atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read %s (%s); using default.", path, exc)
        return default


def default_presets() -> list[Preset]:
    return [
        Preset(
            id="preset-highlight-default",
            name="Punchy Highlight",
            min_clip_sec=20,
            max_clip_sec=60,
            caption_style=CaptionStyleConfig(
                style="highlight",
                font_family="DejaVu Sans",
                font_size=70,
                primary_color="#FFFFFF",
                highlight_color="#F59E0B",
                outline_color="#111111",
                outline_width=4.5,
                position="bottom",
                margin_v=240,
                words_per_line=4,
                uppercase=True,
            ),
            watermark=WatermarkConfig(enabled=True, text="PlotDrop"),
            cuts=CutConfig(remove_silences=False, remove_fillers=False),
        ),
        Preset(
            id="preset-popin-bold",
            name="Bold Pop-In",
            min_clip_sec=20,
            max_clip_sec=45,
            caption_style=CaptionStyleConfig(
                style="popin",
                font_family="Liberation Sans",
                font_size=78,
                primary_color="#FFFFFF",
                highlight_color="#EF4444",
                outline_color="#0A0A0A",
                outline_width=5.5,
                position="middle",
                margin_v=120,
                words_per_line=3,
                uppercase=True,
            ),
            watermark=WatermarkConfig(enabled=True, text="PlotDrop"),
            cuts=CutConfig(remove_silences=True, remove_fillers=False),
        ),
        Preset(
            id="preset-clean-minimal",
            name="Clean Minimal",
            min_clip_sec=25,
            max_clip_sec=60,
            caption_style=CaptionStyleConfig(
                style="minimal",
                font_family="Noto Sans",
                font_size=54,
                primary_color="#F9FAFB",
                highlight_color="#E5E7EB",
                outline_color="#18181B",
                outline_width=2.5,
                shadow_depth=1.5,
                position="bottom",
                margin_v=200,
                words_per_line=6,
                uppercase=False,
            ),
            watermark=WatermarkConfig(enabled=True, text="PlotDrop"),
            cuts=CutConfig(remove_silences=False, remove_fillers=False),
        ),
    ]


class LocalStore:
    """Manages persistent settings, presets, feedback history, exports, and safe temp cleanup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure_dirs()
        self._lock = threading.RLock()
        self._preferences_path = settings.state_dir / "settings.json"
        self._ai_rotation_path = settings.state_dir / "ai_rotation.json"
        self._presets_path = settings.state_dir / "presets.json"
        self._history_path = settings.state_dir / "history.json"
        self._exports_path = settings.state_dir / "exports.json"
        self._ensure_seed_files()

    def _ensure_seed_files(self) -> None:
        if not self._presets_path.exists():
            presets = default_presets()
            _atomic_write_json(self._presets_path, [p.model_dump() for p in presets])
        if not self._preferences_path.exists():
            prefs = AppPreferences(
                active_preset_id="preset-highlight-default",
                default_min_clip_sec=self.settings.default_min_clip_sec,
                default_max_clip_sec=self.settings.default_max_clip_sec,
            )
            _atomic_write_json(self._preferences_path, prefs.model_dump())
        if not self._history_path.exists():
            _atomic_write_json(self._history_path, [])
        if not self._exports_path.exists():
            _atomic_write_json(self._exports_path, [])

    # ------------------------------------------------------------------
    # Temporary directory lifecycle (NEVER touches user local files)
    # ------------------------------------------------------------------
    def clear_temp_dir(self) -> int:
        """Delete leftover files inside settings.temp_dir on startup. Returns removed count."""
        removed = 0
        temp_root = self.settings.temp_dir.resolve()
        temp_root.mkdir(parents=True, exist_ok=True)
        for entry in list(temp_root.iterdir()):
            if not _is_within(entry, temp_root):
                continue
            try:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink(missing_ok=True)
                removed += 1
            except OSError as exc:
                logger.warning("Could not remove temp entry %s: %s", entry, exc)
        return removed

    def create_job_temp_dir(self, job_id: str) -> Path:
        job_dir = (self.settings.temp_dir / job_id).resolve()
        if not _is_within(job_dir, self.settings.temp_dir):
            raise ValueError(f"Refusing to create temp directory outside {self.settings.temp_dir}")
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def cleanup_job_temp(self, job: JobState) -> list[str]:
        """Delete temporary downloaded video, temp upload copy, and extracted audio for a job.

        Guarantees we NEVER delete or modify a file referenced via `source_type == 'local_path'`
        or any path outside `settings.temp_dir`.
        """
        removed: list[str] = []
        temp_root = self.settings.temp_dir.resolve()

        # Remove explicit audio_path only if inside temp_dir
        if job.audio_path:
            ap = Path(job.audio_path)
            if _is_within(ap, temp_root) and ap.exists():
                ap.unlink(missing_ok=True)
                removed.append(str(ap))

        # Remove video_path ONLY if source_type != 'local_path' AND inside temp_dir
        if job.source_type != "local_path" and job.video_path:
            vp = Path(job.video_path)
            if _is_within(vp, temp_root) and vp.exists():
                vp.unlink(missing_ok=True)
                removed.append(str(vp))

        # Remove job temp_dir ONLY if inside temp_dir
        if job.temp_dir:
            td = Path(job.temp_dir)
            if _is_within(td, temp_root) and td.exists():
                shutil.rmtree(td, ignore_errors=True)
                removed.append(str(td))

        return removed

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------
    def get_preferences(self) -> AppPreferences:
        with self._lock:
            raw = _read_json(self._preferences_path, {})
            return AppPreferences.model_validate(raw)

    def save_preferences(self, prefs: AppPreferences) -> AppPreferences:
        with self._lock:
            _atomic_write_json(self._preferences_path, prefs.model_dump())
            return prefs

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------
    def list_presets(self) -> list[Preset]:
        with self._lock:
            raw = _read_json(self._presets_path, [])
            return [Preset.model_validate(item) for item in raw]

    def get_preset(self, preset_id: str) -> Preset | None:
        return next((p for p in self.list_presets() if p.id == preset_id), None)

    def save_preset(self, preset: Preset) -> Preset:
        with self._lock:
            presets = self.list_presets()
            replaced = False
            for idx, existing in enumerate(presets):
                if existing.id == preset.id:
                    presets[idx] = preset
                    replaced = True
                    break
            if not replaced:
                presets.append(preset)
            _atomic_write_json(self._presets_path, [p.model_dump() for p in presets])
            return preset

    def delete_preset(self, preset_id: str) -> bool:
        with self._lock:
            presets = self.list_presets()
            kept = [p for p in presets if p.id != preset_id]
            if len(kept) == len(presets):
                return False
            _atomic_write_json(self._presets_path, [p.model_dump() for p in kept])
            prefs = self.get_preferences()
            if prefs.active_preset_id == preset_id:
                prefs.active_preset_id = kept[0].id if kept else None
                self.save_preferences(prefs)
            return True

    # ------------------------------------------------------------------
    # Keep / Discard History
    # ------------------------------------------------------------------
    def list_history(self, limit: int = 100) -> list[HistoryEntry]:
        with self._lock:
            raw = _read_json(self._history_path, [])
            entries = [HistoryEntry.model_validate(item) for item in raw]
            return entries[-limit:][::-1]

    def add_history(
        self,
        *,
        decision: str,
        title: str,
        reason: str = "",
        hook_text: str = "",
        duration: float = 0.0,
        score: float = 0.0,
        user_request: str = "",
        source_title: str = "",
    ) -> HistoryEntry:
        with self._lock:
            raw = _read_json(self._history_path, [])
            entries = [HistoryEntry.model_validate(item) for item in raw]
            # Deduplicate identical recent entries for same title + source + decision
            for existing in entries[-10:]:
                if (
                    existing.title == title
                    and existing.source_title == source_title
                    and existing.decision == decision
                ):
                    return existing
            entry = HistoryEntry(
                id=uuid.uuid4().hex[:12],
                decision="kept" if decision == "kept" else "discarded",
                title=title.strip()[:160],
                reason=reason.strip()[:300],
                hook_text=hook_text.strip()[:220],
                duration=round(duration, 1),
                score=round(score, 1),
                user_request=user_request.strip()[:200],
                source_title=source_title.strip()[:160],
            )
            entries.append(entry)
            # Keep the most recent 200 entries
            entries = entries[-200:]
            _atomic_write_json(self._history_path, [e.model_dump() for e in entries])
            return entry

    def delete_history_entry(self, entry_id: str) -> bool:
        with self._lock:
            raw = _read_json(self._history_path, [])
            entries = [HistoryEntry.model_validate(item) for item in raw]
            kept = [e for e in entries if e.id != entry_id]
            if len(kept) == len(entries):
                return False
            _atomic_write_json(self._history_path, [e.model_dump() for e in kept])
            return True

    def clear_history(self) -> None:
        with self._lock:
            _atomic_write_json(self._history_path, [])

    def get_feedback_examples(self, max_kept: int = 5, max_discarded: int = 5) -> dict[str, list[HistoryEntry]]:
        all_entries = self.list_history(limit=100)
        kept = [e for e in all_entries if e.decision == "kept"][:max_kept]
        discarded = [e for e in all_entries if e.decision == "discarded"][:max_discarded]
        return {"kept": kept, "discarded": discarded}

    # ------------------------------------------------------------------
    # Exported Clips Registry
    # ------------------------------------------------------------------
    def list_exports(self) -> list[ExportRecord]:
        with self._lock:
            raw = _read_json(self._exports_path, [])
            records = []
            for item in raw:
                rec = ExportRecord.model_validate(item)
                if (self.settings.export_dir / rec.filename).exists():
                    records.append(rec)
            return list(reversed(records))

    def add_export(self, record: ExportRecord) -> ExportRecord:
        with self._lock:
            raw = _read_json(self._exports_path, [])
            records = [ExportRecord.model_validate(item) for item in raw]
            records.append(record)
            _atomic_write_json(self._exports_path, [r.model_dump() for r in records])
            return record

    def delete_export(self, export_id: str) -> bool:
        with self._lock:
            raw = _read_json(self._exports_path, [])
            records = [ExportRecord.model_validate(item) for item in raw]
            target = next((r for r in records if r.id == export_id), None)
            if not target:
                return False
            path = self.settings.export_dir / target.filename
            if _is_within(path, self.settings.export_dir) and path.exists():
                path.unlink(missing_ok=True)
            kept = [r for r in records if r.id != export_id]
            _atomic_write_json(self._exports_path, [r.model_dump() for r in kept])
            return True

    # ------------------------------------------------------------------
    # AI Configuration Auto-Select & Rotation
    # ------------------------------------------------------------------
    @staticmethod
    def _is_profile_usable(profile: AIProfile) -> bool:
        if not profile.enabled:
            return False
        prov = profile.provider.lower().strip()
        if prov in ("heuristic", "ollama", "mock"):
            return True
        if prov == "openai_compatible":
            return bool(profile.base_url.strip() and profile.model.strip())
        key = (profile.api_key or "").strip()
        return bool(key and key != "your_api_key_here")

    def get_ai_rotation(self) -> AIRotationState:
        with self._lock:
            raw = _read_json(self._ai_rotation_path, None)
            if isinstance(raw, dict) and raw.get("profiles"):
                state = AIRotationState.model_validate(raw)
                if state.profiles:
                    return state

            # Seed default AI rotation pool from current .env settings + Local Smart Heuristic
            seeded: list[AIProfile] = [
                AIProfile(
                    id="ai-primary-env",
                    name=f"Primary ({self.settings.llm_provider}:{self.settings.llm_model})",
                    provider=self.settings.llm_provider,
                    model=self.settings.llm_model,
                    api_key=self.settings.llm_api_key,
                    base_url=self.settings.llm_base_url,
                    enabled=True,
                ),
                AIProfile(
                    id="ai-local-ollama",
                    name="Ollama Local (llama3.1)",
                    provider="ollama",
                    model="llama3.1",
                    base_url="http://localhost:11434",
                    enabled=False,
                ),
                AIProfile(
                    id="ai-heuristic-local",
                    name="PlotDrop Local Smart Engine",
                    provider="heuristic",
                    model="plotdrop-v2",
                    enabled=True,
                ),
            ]
            state = AIRotationState(auto_rotate_ai=True, active_index=0, profiles=seeded)
            _atomic_write_json(self._ai_rotation_path, state.model_dump())
            return state

    def save_ai_rotation(self, state: AIRotationState) -> AIRotationState:
        with self._lock:
            if state.profiles:
                state.active_index = state.active_index % len(state.profiles)
            else:
                state.active_index = 0
            _atomic_write_json(self._ai_rotation_path, state.model_dump())
            return state

    def sync_primary_profile_from_settings(self, settings: Settings) -> AIRotationState:
        """Keep the primary profile synchronized when Settings are updated."""
        self.settings = settings
        state = self.get_ai_rotation()
        for prof in state.profiles:
            if prof.id == "ai-primary-env":
                prof.name = f"Primary ({settings.llm_provider}:{settings.llm_model})"
                prof.provider = settings.llm_provider
                prof.model = settings.llm_model
                prof.api_key = settings.llm_api_key
                prof.base_url = settings.llm_base_url
                break
        return self.save_ai_rotation(state)

    def select_effective_ai_profile(self, base_settings: Settings) -> tuple[Settings, AIProfile | None]:
        """Auto-select the best usable AI profile based on active_index and return an effective Settings copy."""
        state = self.get_ai_rotation()
        usable = [p for p in state.profiles if self._is_profile_usable(p)]
        if not usable:
            return base_settings, None

        # Pick active profile if usable, else auto-select first usable profile
        ordered = state.profiles[state.active_index :] + state.profiles[: state.active_index]
        chosen = next((p for p in ordered if self._is_profile_usable(p)), usable[0])

        from dataclasses import replace
        if chosen.provider == "heuristic":
            eff = replace(base_settings, llm_provider="heuristic", llm_api_key="", llm_model=chosen.model)
        else:
            eff = replace(
                base_settings,
                llm_provider=chosen.provider.lower().strip(),
                llm_model=chosen.model.strip(),
                llm_api_key=chosen.api_key.strip(),
                llm_base_url=chosen.base_url.strip().rstrip("/"),
            )
        return eff, chosen

    def rotate_ai_profile(self) -> AIProfile | None:
        """Rotate active_index to the next usable AI profile after completing a video job."""
        state = self.get_ai_rotation()
        if not state.auto_rotate_ai or len(state.profiles) <= 1:
            return None
        n = len(state.profiles)
        for offset in range(1, n + 1):
            idx = (state.active_index + offset) % n
            if self._is_profile_usable(state.profiles[idx]):
                state.active_index = idx
                self.save_ai_rotation(state)
                return state.profiles[idx]
        return None
