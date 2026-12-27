# ClipForge — Local Vertical Short Clip Studio

Turn long videos into vertical `1080×1920` MP4 shorts completely locally for personal use. No accounts, no payments, no cloud hosting, and no YouTube login required.

## Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic v2, `python-dotenv`, `httpx`
- **Media & AI**: `yt-dlp`, `faster-whisper` (word-level timestamps + auto language detection), `numpy` (audio signal analysis), `FFmpeg` / `ffprobe` (with `libass` for burned-in ASS captions)
- **Frontend**: Vanilla HTML/CSS/JS served straight from FastAPI (no frontend build step)

## Features

- **Flexible Input**: Paste any video link (`yt-dlp`, capped at **1080p** into `data/temp/`), upload a video from your computer (works on a temp copy — original untouched), or enter a local file path (opened strictly read-only — never copied, modified, or deleted).
- **Two Modes**:
  - **Pick Best Clips (9:16)**: Finds 5 moments with an LLM and exports center-cropped `1080×1920` MP4s.
  - **Captions Only**: Transcribes and burns captions onto the whole video while preserving its original length and aspect ratio (scales ASS font/margins proportionally, skips audio analysis and LLM clip picking — no LLM API key required unless generating title & hashtags).
- **Transcription**: `faster-whisper` with automatic language detection and word-level timestamps.
- **Chunked LLM Clip Picking**: Handles long transcripts in overlapping chunks, merges/dedupes candidates, and runs a final ranking pass to pick the best 5 self-contained 20–60s moments with a strong hook, complete closing thought, `start`, `end`, `title`, `score`, and `reason`.
- **Audio Signal Fusion**: Analyzes loudness envelope and modulation to detect **raised voices**, **laughter-like rhythmic bursts** (heuristic), and **silences**. Tags are passed into the LLM prompt and visualized beneath the video player.
- **Custom Requests & Re-picking**: Ask for things like `"find the funny moments"` on intake or re-pick directly inside the workspace without re-downloading or re-transcribing.
- **Taste Learning History**: Clips you keep, export, or discard are saved to `data/state/history.json` and injected as few-shot examples into future LLM picks. View or clear history from the **History** tab.
- **Interactive Preview & Trimming**: HTTP Range-streaming video preview with 9:16 center-crop overlay, play-range button, playhead start/end capture, and discard/restore.
- **ASS Caption Styles & Live Editor**:
  - **Word-by-word Highlight** (active word scaled and color-highlighted)
  - **Bold Pop-In** (animated bounce transform)
  - **Clean Minimal** (subtle outline, soft fade)
  - Edit individual words inline, customize font/size/colors/position/margin/uppercase, and configure a corner **watermark** with live 9:16 preview.
- **Synced Silence & Filler Cuts**: Optionally remove long silences and hesitation fillers (`um`, `uh`, `er`, `ah`, `hmm`, plus custom words) with FFmpeg jump cuts while remapping ASS caption timestamps onto the shortened timeline.
- **Saved Presets**: Save and reuse caption style, clip length, watermark, and cut settings.
- **Title & Hashtags Generator**: Generate a social title and hashtags per clip with one-click copy.

## Setup

### 1. System Requirements

Install **FFmpeg** (with `libass` enabled) and fonts for ASS caption rendering:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg fonts-dejavu fonts-liberation fonts-noto-core

# macOS (Homebrew)
brew install ffmpeg

# Confirm libass support
ffmpeg -filters | grep -E " (ass|subtitles) "
```

### 2. Python Environment

```bash
cd clipforge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy `.env.example` to `.env` and fill in your LLM provider, model, and API key:

```bash
cp .env.example .env
```

Supported `LLM_PROVIDER` values:

| Provider | Example `LLM_MODEL` | Notes |
| --- | --- | --- |
| `openai` | `gpt-4o-mini` | Set `LLM_API_KEY` |
| `anthropic` | `claude-3-5-sonnet-latest` | Set `LLM_API_KEY` |
| `gemini` | `gemini-2.0-flash` | Set `LLM_API_KEY` |
| `ollama` | `llama3.1` | Local model; no API key required (`LLM_BASE_URL=http://localhost:11434`) |
| `openai_compatible` | any | Set `LLM_BASE_URL` (e.g. Groq, OpenRouter, LM Studio) and `LLM_API_KEY` |
| `mock` | `mock-local` | Deterministic offline mode for tests only |

You can also adjust `WHISPER_MODEL` (`tiny`, `base`, `small`, `medium`, `large-v3`). On CPU, `base` or `small` with `WHISPER_COMPUTE_TYPE=int8` is a good balance of speed and accuracy.

## Running Locally

```bash
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## File Lifecycle & Privacy

- `data/temp/` holds downloaded videos (≤1080p), uploaded working copies, extracted 16 kHz mono WAV audio, and transient `.ass` subtitle files.
- **On startup**, ClipForge automatically deletes any leftover files inside `data/temp/`.
- **When you click `Done & Clean Temp`**, the job's downloaded/copied video and extracted audio are deleted immediately.
- **Local files** selected via **Local File Path** are opened strictly read-only and are **never** modified or deleted. Files picked via the browser file dialog are read into a temp working copy; your original file is never touched.
- Only **exported clips** (`data/exports/`), **settings** (`data/state/settings.json`), **presets** (`data/state/presets.json`), and **keep/discard history** (`data/state/history.json`) are kept.

## Audio Signal Heuristics Note

- **Raised voices** are detected from sustained RMS dBFS spikes above each video's own median speech loudness.
- **Laughter-like bursts** use a lightweight local acoustic heuristic combining 3–9 Hz rhythmic envelope modulation, vocal-band (300–3500 Hz) energy ratio, and zero-crossing characteristics — fast and dependency-free, though not a neural audio classifier.

## Running Tests

```bash
source .venv/bin/activate
pytest -v
```

The test suite generates short synthetic speech videos using `espeak-ng` and `ffmpeg`, then exercises:
- Stage 1: startup temp cleanup, chunking with overlap, `faster-whisper` transcription, HTTP Range streaming, `1080×1920` MP4 export, and `Done` lifecycle (preserving local files).
- Stage 2: all 3 ASS caption styles, watermark rendering, escaping, fonts, presets CRUD, metadata generation, and real burned-in MP4 export.
- Stage 3: audio signal detection, filler flagging, silence/filler cutting with monotonic timestamp remapping, feedback history prompt injection, re-picking, and synced jump-cut export.
