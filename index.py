"""Vercel serverless entrypoint for PlotDrop (FastAPI ASGI app)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Vercel serverless filesystem is read-only except /tmp
os.environ.setdefault("TEMP_DIR", "/tmp/plotdrop/temp")
os.environ.setdefault("EXPORT_DIR", "/tmp/plotdrop/exports")
os.environ.setdefault("STATE_DIR", "/tmp/plotdrop/state")
os.environ.setdefault("LLM_PROVIDER", "heuristic")
os.environ.setdefault("LLM_MODEL", "plotdrop-v2")

from app.main import app  # noqa: E402,F401
