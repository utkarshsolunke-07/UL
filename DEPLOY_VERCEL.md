# Launching PlotDrop on GitHub + Vercel

## 1. Push this folder to GitHub
Run these commands inside `d:\UTKARSH\clipforge`:

```powershell
git init
git add .
git commit -m "Initial PlotDrop release"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

> `.gitignore` automatically excludes `.venv/`, `.env`, `data/temp/`, `data/exports/`, and `data/state/` so secrets and large video files are never uploaded.

## 2. Connect GitHub Repo to Vercel
1. Open [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
2. Vercel detects `vercel.json` and `api/index.py` automatically.
3. Optional Environment Variables (Project Settings → Environment Variables):
   - `LLM_PROVIDER=heuristic` (or `openai`, `anthropic`, `gemini`)
   - `LLM_MODEL=plotdrop-v2`
   - `LLM_API_KEY=...` (only if using a paid cloud LLM)
4. Click **Deploy**.

## Important Note About Vercel Serverless Limits
Vercel Serverless Functions are great for hosting the **PlotDrop Web UI & API**, **but** they have:
- A ~250 MB unzipped bundle limit (too small for `faster-whisper` / PyTorch / FFmpeg binaries)
- Read-only disk except `/tmp` (no persistent video exports)
- Short execution timeouts (10–60s on Hobby/Pro)

For **full-power video downloading, Whisper transcription, FFmpeg rendering, and 5-engine clip picking**, run PlotDrop either:
- **Locally** (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) — recommended, zero limits, free.
- **On a Docker/container host** (Render, Railway, Fly.io, or Google Cloud Run) with `requirements.txt` and FFmpeg installed.
