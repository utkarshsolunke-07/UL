"""Configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dir(raw: str, default: str) -> Path:
    value = (raw or default).strip()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    default_min_clip_sec: int
    default_max_clip_sec: int
    default_clip_count: int
    chunk_max_chars: int
    chunk_overlap_sec: int
    temp_dir: Path
    export_dir: Path
    state_dir: Path
    host: str
    port: int
    whisper_beam_size: int = 1
    whisper_cpu_threads: int = 0
    whisper_workers: int = 0
    whisper_chunk_sec: int = 120
    download_concurrency: int = 8
    llm_concurrency: int = 4
    max_download_height: int = 1440
    export_preset: str = "superfast"
    use_gpu_encoder: bool = True

    def ensure_dirs(self) -> None:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def effective_cpu_threads(self) -> int:
        return self.whisper_cpu_threads if self.whisper_cpu_threads > 0 else max(1, os.cpu_count() or 4)

    @property
    def effective_whisper_workers(self) -> int:
        if self.whisper_workers > 0:
            return self.whisper_workers
        return max(1, min(4, self.effective_cpu_threads // 2))

    @property
    def llm_configured(self) -> bool:
        provider = self.llm_provider.lower().strip()
        if provider in ("ollama", "mock", "heuristic"):
            return True
        if provider == "openai_compatible" and self.llm_base_url:
            return bool(self.llm_model)
        return bool(self.llm_api_key and self.llm_api_key != "your_api_key_here")


def load_settings(env_path: Path | None = None) -> Settings:
    target_env = env_path or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    settings = Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
        whisper_model=os.getenv("WHISPER_MODEL", "tiny").strip(),
        whisper_device=os.getenv("WHISPER_DEVICE", "auto").strip(),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip(),
        default_min_clip_sec=_int_env("DEFAULT_MIN_CLIP_SEC", 20, 10),
        default_max_clip_sec=_int_env("DEFAULT_MAX_CLIP_SEC", 60, 15),
        default_clip_count=_int_env("DEFAULT_CLIP_COUNT", 12, 1),
        chunk_max_chars=_int_env("CHUNK_MAX_CHARS", 12000, 500),
        chunk_overlap_sec=_int_env("CHUNK_OVERLAP_SEC", 25, 0),
        temp_dir=_resolve_dir(os.getenv("TEMP_DIR", ""), "data/temp"),
        export_dir=_resolve_dir(os.getenv("EXPORT_DIR", ""), "data/exports"),
        state_dir=_resolve_dir(os.getenv("STATE_DIR", ""), "data/state"),
        host=os.getenv("HOST", "127.0.0.1").strip(),
        port=_int_env("PORT", 8000, 1),
        whisper_beam_size=_int_env("WHISPER_BEAM_SIZE", 1, 1),
        whisper_cpu_threads=_int_env("WHISPER_CPU_THREADS", 0, 0),
        whisper_workers=_int_env("WHISPER_WORKERS", 0, 0),
        whisper_chunk_sec=_int_env("WHISPER_CHUNK_SEC", 120, 30),
        download_concurrency=_int_env("DOWNLOAD_CONCURRENCY", 8, 1),
        llm_concurrency=_int_env("LLM_CONCURRENCY", 4, 1),
        max_download_height=min(1440, _int_env("MAX_DOWNLOAD_HEIGHT", 1440, 144)),
        export_preset=os.getenv("EXPORT_PRESET", "superfast").strip() or "superfast",
        use_gpu_encoder=os.getenv("USE_GPU_ENCODER", "true").strip().lower() not in ("0", "false", "no"),
    )
    settings.ensure_dirs()
    return settings


def save_env_settings(updates: dict[str, str], env_path: Path | None = None) -> Settings:
    """Persist settings updates to .env and reload runtime Settings."""
    target_env = env_path or (PROJECT_ROOT / ".env")
    lines: list[str] = []
    if target_env.exists():
        lines = target_env.read_text(encoding="utf-8").splitlines()
    elif (PROJECT_ROOT / ".env.example").exists():
        lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)
    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")

    target_env.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    load_dotenv(target_env, override=True)
    return load_settings(target_env)
