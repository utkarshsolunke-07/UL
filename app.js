(() => {
  "use strict";

  const state = {
    sourceMode: "url",
    jobMode: "clips",
    currentJob: null,
    selectedClipId: null,
    presets: [],
    fonts: ["DejaVu Sans", "Liberation Sans", "Noto Sans"],
    config: null,
    eventSource: null,
    pollTimer: null,
    elapsedTimer: null,
    jobStartedAt: null,
    lastEtaSec: null,
    watchedJobId: null,
    playRangeEnd: null,
    previewOffset: 0,
    activeCategory: "All",
    targetCategories: [],
    checkedClipIds: new Set(),
    sfxEnabled: localStorage.getItem("plotdrop_sfx") !== "off",
    audioCtx: null,
    lastViewBeforeOverlay: "intake",
  };

  const el = (id) => document.getElementById(id);

  const sfx = {
    play(kind) {
      if (!state.sfxEnabled) return;
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        if (!state.audioCtx) state.audioCtx = new Ctx();
        if (state.audioCtx.state === "suspended") state.audioCtx.resume().catch(() => {});
        const ctx = state.audioCtx;
        const now = ctx.currentTime;
        const tone = (freq, start, dur, type = "triangle", gainVal = 0.06) => {
          const osc = ctx.createOscillator();
          const g = ctx.createGain();
          osc.type = type;
          osc.frequency.setValueAtTime(freq, start);
          g.gain.setValueAtTime(0.0001, start);
          g.gain.exponentialRampToValueAtTime(gainVal, start + 0.015);
          g.gain.exponentialRampToValueAtTime(0.0001, start + dur);
          osc.connect(g);
          g.connect(ctx.destination);
          osc.start(start);
          osc.stop(start + dur + 0.02);
        };
        if (kind === "click") {
          tone(520, now, 0.06, "triangle", 0.04);
        } else if (kind === "sail") {
          tone(392, now, 0.12, "triangle", 0.05);
          tone(523.25, now + 0.08, 0.14, "triangle", 0.055);
          tone(659.25, now + 0.16, 0.22, "triangle", 0.06);
        } else if (kind === "treasure") {
          // Celebratory One Piece Grand Line brass/chime arpeggio
          tone(523.25, now, 0.14, "triangle", 0.06);
          tone(659.25, now + 0.1, 0.14, "triangle", 0.06);
          tone(783.99, now + 0.2, 0.16, "triangle", 0.065);
          tone(1046.5, now + 0.32, 0.32, "sine", 0.07);
        } else if (kind === "coin") {
          tone(987.77, now, 0.08, "sine", 0.05);
          tone(1318.51, now + 0.07, 0.22, "sine", 0.06);
        } else if (kind === "alert") {
          tone(220, now, 0.18, "sawtooth", 0.035);
          tone(185, now + 0.14, 0.22, "sawtooth", 0.03);
        }
      } catch { /* ignore audio context restrictions */ }
    },
  };

  async function copyTextSafe(text) {
    if (!text) return false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch { /* fall through */ }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function fmtBytes(bytes) {
    if (!bytes) return "0 B";
    const mb = bytes / (1024 * 1024);
    return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
  }

  function showError(msg) {
    el("global-error-text").textContent = msg;
    el("global-error").classList.remove("hidden");
  }
  function clearError() { el("global-error").classList.add("hidden"); }

  function showNotice(msg) {
    el("global-notice-text").textContent = msg;
    el("global-notice").classList.remove("hidden");
  }
  function clearNotice() { el("global-notice").classList.add("hidden"); }

  function showView(name) {
    for (const v of ["intake", "progress", "workspace", "exports", "history", "analysis", "settings"]) {
      el(`view-${v}`)?.classList.toggle("hidden", v !== name);
    }
    if (name !== "exports" && name !== "history" && name !== "analysis" && name !== "settings") {
      state.lastViewBeforeOverlay = name;
    }
    el("btn-done-session").classList.toggle(
      "hidden",
      !state.currentJob || state.currentJob.status === "done" || name === "intake"
    );
  }

  function setInspectorTab(tab) {
    for (const t of ["clip", "effects", "captions", "cuts", "transcript"]) {
      el(`itab-${t}`)?.classList.toggle("active", t === tab);
      el(`itab-${t}`)?.setAttribute("aria-selected", String(t === tab));
      el(`ipanel-${t}`)?.classList.toggle("hidden", t !== tab);
    }
    if (tab === "transcript") renderTranscriptExplorer(el("transcript-search")?.value || "");
  }

  function readEffectsFromUI() {
    return {
      visual_effect: el("fx-visual")?.value || "none",
      upscale_target: "none",
      upscale_engine: "detail_cas",
      speed: Number(el("fx-speed")?.value || 1.0),
      fade_in_sec: Number(el("fx-fade-in")?.value || 0.0),
      fade_out_sec: Number(el("fx-fade-out")?.value || 0.0),
      studio_sound: Boolean(el("fx-studio-sound")?.checked),
      audio_gain_db: Number(el("fx-gain")?.value || 0.0),
      auto_safety_clean: el("fx-safety-clean") ? el("fx-safety-clean").checked : true,
      copyright_safe_remix: Boolean(el("fx-copyright-remix")?.checked),
    };
  }

  function applyLivePreviewEffects(fx) {
    const v = el("clip-video");
    if (!v) return;
    v.className = fx.visual_effect && fx.visual_effect !== "none" ? `fx-${fx.visual_effect}` : "";
    try { v.playbackRate = Math.max(0.5, Math.min(2.0, Number(fx.speed || 1.0))); } catch { /* ignore */ }
  }

  function populateEffectsUI(fxCfg) {
    const f = fxCfg || {};
    if (el("fx-visual")) el("fx-visual").value = f.visual_effect || "none";
    if (el("fx-speed")) el("fx-speed").value = String(f.speed ?? 1);
    if (el("fx-fade-in")) {
      el("fx-fade-in").value = String(f.fade_in_sec ?? 0);
      el("fx-fade-in-val").textContent = String(f.fade_in_sec ?? 0);
    }
    if (el("fx-fade-out")) {
      el("fx-fade-out").value = String(f.fade_out_sec ?? 0);
      el("fx-fade-out-val").textContent = String(f.fade_out_sec ?? 0);
    }
    if (el("fx-gain")) {
      el("fx-gain").value = String(f.audio_gain_db ?? 0);
      el("fx-gain-val").textContent = String(f.audio_gain_db ?? 0);
    }
    if (el("fx-studio-sound")) el("fx-studio-sound").checked = Boolean(f.studio_sound);
    if (el("fx-safety-clean")) el("fx-safety-clean").checked = f.auto_safety_clean !== false;
    if (el("fx-copyright-remix")) el("fx-copyright-remix").checked = Boolean(f.copyright_safe_remix);
    applyLivePreviewEffects(readEffectsFromUI());
  }

  async function api(path, options = {}) {
    const resp = await fetch(path, options);
    const isJson = (resp.headers.get("content-type") || "").includes("application/json");
    const data = isJson ? await resp.json() : await resp.text();
    if (!resp.ok) {
      throw new Error((isJson ? data.detail || data.error || JSON.stringify(data) : data) || `HTTP ${resp.status}`);
    }
    return data;
  }

  async function loadBootstrap() {
    try {
      const [cfg, fontsRes, presets, existingJobs] = await Promise.all([
        api("/api/config"),
        api("/api/fonts"),
        api("/api/presets"),
        api("/api/jobs").catch(() => []),
      ]);
      state.config = cfg;
      const cpuInfo = cfg.cpu_count ? `${cfg.cpu_count}c/${cfg.whisper_workers || 1}w` : "";
      el("llm-status").textContent = cfg.llm_configured
        ? `${cfg.llm_provider} · ${cfg.llm_model} · whisper:${cfg.whisper_model}${cpuInfo ? " (" + cpuInfo + ")" : ""}`
        : `Local AI + Heuristic · whisper:${cfg.whisper_model}${cpuInfo ? " (" + cpuInfo + ")" : ""}`;
      el("input-min-sec").value = cfg.default_min_clip_sec || 20;
      el("input-max-sec").value = cfg.default_max_clip_sec || 60;

      state.fonts = fontsRes.fonts || state.fonts;
      const fontSel = el("cap-font");
      fontSel.innerHTML = "";
      state.fonts.forEach((f) => {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        fontSel.appendChild(opt);
      });

      state.presets = presets || [];
      renderPresetSelects();

      // Auto-reattach to an actively running job if the browser refreshed (unless dismissed)
      const dismissedId = sessionStorage.getItem("plotdrop_dismissed_job");
      const active = (existingJobs || []).find((j) =>
        j.id !== dismissedId &&
        ["created", "downloading", "preparing", "transcribing", "analyzing_audio", "picking_clips"].includes(j.status)
      );
      if (active) {
        state.currentJob = active;
        setJobMode(active.mode || "clips");
        watchJob(active.id, active.created_at);
      }
    } catch {
      el("llm-status").textContent = "Config unavailable";
    }
    refreshCounts();
  }

  async function refreshCounts() {
    try {
      const [exps, hist] = await Promise.all([api("/api/exports"), api("/api/history")]);
      el("exports-count").textContent = String(exps.length);
      el("history-count").textContent = String(hist.length);
      return { exps, hist };
    } catch {
      return { exps: [], hist: [] };
    }
  }

  function renderPresetSelects() {
    for (const id of ["intake-preset", "editor-preset-select"]) {
      const sel = el(id);
      if (!sel) continue;
      const prev = sel.value;
      sel.innerHTML = "";
      state.presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.name} (${p.caption_style.style})`;
        sel.appendChild(opt);
      });
      if (prev && state.presets.some((p) => p.id === prev)) sel.value = prev;
    }
  }

  function setSourceMode(mode) {
    state.sourceMode = mode;
    for (const m of ["url", "upload", "local-path"]) {
      el(`tab-${m}`).classList.toggle("active", m === mode);
      el(`tab-${m}`).setAttribute("aria-selected", String(m === mode));
      el(`panel-${m}`).classList.toggle("hidden", m !== mode);
    }
  }

  function setJobMode(mode) {
    state.jobMode = mode === "captions_only" ? "captions_only" : "clips";
    const co = state.jobMode === "captions_only";
    el("mode-clips").classList.toggle("active", !co);
    el("mode-clips").setAttribute("aria-checked", String(!co));
    el("mode-captions-only").classList.toggle("active", co);
    el("mode-captions-only").setAttribute("aria-checked", String(co));

    el("intake-hero-title").textContent = co
      ? "Caption a full video across the Grand Line"
      : "Chart the Grand Line of Content";
    el("group-min-sec").classList.toggle("hidden", co);
    el("group-max-sec").classList.toggle("hidden", co);
    el("group-categories")?.classList.toggle("hidden", co);
    el("group-request").classList.toggle("hidden", co);
    el("intake-options-row").classList.toggle("single", co);
    el("captions-only-note").classList.toggle("hidden", !co);
    el("btn-start").textContent = co ? "Transcribe & Caption Full Video" : "Set Sail & Analyze Clips";
  }

  function stopEventStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
    state.watchedJobId = null;
  }

  function renderWorkerBoard(tasks) {
    const board = el("worker-board");
    if (!board) return;
    const order = ["video_download", "audio_prep", "transcription", "audio_signals", "clip_picking"];
    const entries = order
      .filter((k) => tasks && tasks[k])
      .map((k) => [k, tasks[k]]);
    if (!entries.length) {
      board.innerHTML = "";
      return;
    }
    board.innerHTML = "";
    entries.forEach(([, task]) => {
      const pct = Math.max(0, Math.min(100, Number(task.progress || 0)));
      const row = document.createElement("div");
      row.className = `worker-row ${task.status || "pending"}`;
      row.innerHTML = `
        <div class="worker-row-top">
          <span class="worker-name"><i class="worker-dot"></i></span>
          <span class="worker-pct">${task.status === "skipped" ? "Skipped" : `${pct.toFixed(0)}%`}</span>
        </div>
        <div class="worker-bar"><div class="worker-bar-fill" style="width:${task.status === "skipped" ? 0 : pct}%;"></div></div>
        <div class="worker-msg"></div>
      `;
      row.querySelector(".worker-name").appendChild(document.createTextNode(task.label || "Worker"));
      row.querySelector(".worker-msg").textContent = task.message || "";
      board.appendChild(row);
    });
  }

  function updateProgressUI(job) {
    const mode = job.mode || state.jobMode || "clips";
    const co = mode === "captions_only";
    el("progress-title").textContent = job.source_label || "Processing video…";
    if (state.config) {
      el("progress-resources").textContent =
        `Parallel workers: ${state.config.cpu_count || 4} CPU threads · ${state.config.whisper_workers || 2} Whisper worker(s) · ${state.config.download_concurrency || 8} download fragments`;
    }
    const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));
    el("progress-pct").textContent = `${pct.toFixed(0)}%`;
    el("progress-fill").style.width = `${pct}%`;
    el("progress-message").textContent = job.stage_message || "Working…";
    if (job.eta_sec !== undefined && job.eta_sec !== null) {
      state.lastEtaSec = Number(job.eta_sec);
    }
    if (job.tasks) renderWorkerBoard(job.tasks);

    const order = co
      ? ["downloading", "preparing", "transcribing"]
      : ["downloading", "preparing", "transcribing", "analyzing_audio", "picking_clips"];
    const curIdx = order.indexOf(job.status);
    document.querySelectorAll(".progress-steps span").forEach((node) => {
      const stage = node.getAttribute("data-stage");
      const hidden = co && (stage === "analyzing_audio" || stage === "picking_clips");
      node.classList.toggle("hidden", hidden);
      const idx = order.indexOf(stage);
      node.classList.toggle("active", !hidden && idx === curIdx);
      node.classList.toggle("done", !hidden && curIdx !== -1 && idx < curIdx);
    });
  }

  async function handleJobUpdate(jobId, msg) {
    if (state.watchedJobId !== jobId) return;
    updateProgressUI(msg);
    if (msg.status === "ready") {
      stopEventStream();
      sfx.play("treasure");
      state.currentJob = await api(`/api/jobs/${jobId}`);
      renderWorkspace();
    } else if (msg.status === "missing") {
      stopEventStream();
      state.currentJob = null;
      showError("Previous job was cleared after a server restart. Please paste your link and click Set Sail again.");
      showView("intake");
    } else if (msg.status === "error") {
      stopEventStream();
      sfx.play("alert");
      showError(msg.error || msg.stage_message || "Processing failed.");
      showView("intake");
    } else if (msg.status === "cancelled" || msg.status === "done") {
      stopEventStream();
      showNotice(msg.stage_message || "Job cancelled.");
      showView("intake");
    }
  }

  function watchJob(jobId, createdAtIso = null) {
    stopEventStream();
    state.watchedJobId = jobId;
    const parsedStart = createdAtIso ? Date.parse(createdAtIso) : NaN;
    state.jobStartedAt = Number.isFinite(parsedStart) ? parsedStart : Date.now();
    state.lastEtaSec = null;
    showView("progress");

    const tickElapsed = () => {
      const secs = Math.max(0, Math.floor((Date.now() - state.jobStartedAt) / 1000));
      const etaTxt = state.lastEtaSec !== null && state.lastEtaSec > 0
        ? ` · ~${fmtTime(state.lastEtaSec)} left`
        : "";
      el("progress-elapsed").textContent = `${fmtTime(secs)} elapsed${etaTxt}`;
    };
    tickElapsed();
    state.elapsedTimer = setInterval(tickElapsed, 1000);

    // Primary transport: SSE
    try {
      const es = new EventSource(`/api/jobs/${jobId}/events`);
      state.eventSource = es;
      es.onmessage = (event) => {
        try {
          handleJobUpdate(jobId, JSON.parse(event.data));
        } catch { /* polling fallback handles it */ }
      };
      es.onerror = () => {
        if (state.eventSource) {
          state.eventSource.close();
          state.eventSource = null;
        }
      };
    } catch { /* rely on polling */ }

    // Rock-solid fallback transport: poll every 1.2s so buffered proxies never freeze the progress bar
    let pollMisses = 0;
    state.pollTimer = setInterval(async () => {
      if (state.watchedJobId !== jobId) return;
      try {
        const snapshot = await api(`/api/jobs/${jobId}`);
        pollMisses = 0;
        handleJobUpdate(jobId, snapshot);
      } catch (err) {
        const msg = String(err?.message || err || "");
        if (/not found|404/i.test(msg)) {
          stopEventStream();
          state.currentJob = null;
          showError("Previous job was cleared after a server restart. Please paste your link and click Set Sail again.");
          showView("intake");
          return;
        }
        pollMisses += 1;
        if (pollMisses >= 5) {
          stopEventStream();
          state.currentJob = null;
          showError(`Lost connection to job (${msg || "server unreachable"}). Please try again.`);
          showView("intake");
        }
      }
    }, 1200);
  }

  function getSelectedClip() {
    if (!state.currentJob) return null;
    return state.currentJob.clips.find((c) => c.id === state.selectedClipId) || null;
  }

  function readCaptionStyleFromUI() {
    return {
      style: el("cap-style").value,
      font_family: el("cap-font").value || "DejaVu Sans",
      font_size: Number(el("cap-size").value) || 68,
      primary_color: el("cap-color-primary").value || "#FFFFFF",
      highlight_color: el("cap-color-highlight").value || "#F59E0B",
      outline_color: el("cap-color-outline").value || "#111111",
      outline_width: el("cap-style").value === "minimal" ? 2.5 : el("cap-style").value === "popin" ? 5.2 : 4.2,
      shadow_depth: 2.0,
      position: el("cap-position").value,
      margin_v: Number(el("cap-margin").value) || 220,
      words_per_line: Number(el("cap-wpl").value) || 4,
      uppercase: el("cap-uppercase").checked,
    };
  }

  function readWatermarkFromUI() {
    return {
      enabled: el("wm-enabled").checked,
      text: el("wm-text").value.trim(),
      position: el("wm-position").value,
      opacity: Number(el("wm-opacity").value) || 0.7,
      font_size: 32,
    };
  }

  function readCutsFromUI() {
    const customRaw = el("cut-custom-fillers").value || "";
    const custom = customRaw.split(",").map((s) => s.trim()).filter(Boolean);
    return {
      remove_silences: el("cut-silences").checked,
      min_silence_sec: Number(el("cut-min-silence").value) || 0.65,
      silence_padding_sec: Number(el("cut-padding").value) || 0.12,
      remove_fillers: el("cut-fillers").checked,
      custom_fillers: custom,
    };
  }

  function populateStyleUI(styleCfg, watermarkCfg, cutsCfg) {
    const s = styleCfg || {};
    el("cap-style").value = s.style || "highlight";
    el("cap-font").value = state.fonts.includes(s.font_family) ? s.font_family : state.fonts[0];
    el("cap-size").value = s.font_size || 68;
    el("cap-size-val").textContent = String(s.font_size || 68);
    el("cap-margin").value = s.margin_v || 220;
    el("cap-margin-val").textContent = String(s.margin_v || 220);
    el("cap-wpl").value = s.words_per_line || 4;
    el("cap-position").value = s.position || "bottom";
    el("cap-color-primary").value = (s.primary_color || "#ffffff").toLowerCase();
    el("cap-color-highlight").value = (s.highlight_color || "#f59e0b").toLowerCase();
    el("cap-color-outline").value = (s.outline_color || "#111111").toLowerCase();
    el("cap-uppercase").checked = s.uppercase !== false;

    const w = watermarkCfg || {};
    el("wm-enabled").checked = Boolean(w.enabled);
    el("wm-text").value = w.text || "";
    el("wm-position").value = w.position || "top-right";
    el("wm-opacity").value = String(w.opacity ?? 0.7);

    const c = cutsCfg || {};
    el("cut-silences").checked = Boolean(c.remove_silences);
    el("cut-min-silence").value = String(c.min_silence_sec ?? 0.65);
    el("cut-min-silence-val").textContent = String(c.min_silence_sec ?? 0.65);
    el("cut-padding").value = String(c.silence_padding_sec ?? 0.12);
    el("cut-padding-val").textContent = String(c.silence_padding_sec ?? 0.12);
    el("cut-fillers").checked = Boolean(c.remove_fillers);
    el("cut-custom-fillers").value = (c.custom_fillers || []).join(", ");

    renderCaptionOverlay();
  }

  function renderSignalTimeline(clip) {
    const container = el("signal-timeline");
    const job = state.currentJob;
    container.innerHTML = "";
    const curve = job?.audio_analysis?.energy_curve || [];
    const totalDur = job?.video_info?.duration || 1;
    if (!curve.length) return;

    curve.forEach((pt) => {
      const bar = document.createElement("div");
      bar.className = `sig-bar ${pt.label || "normal"}`;
      bar.style.height = `${Math.max(10, Math.round((pt.e || 0.1) * 100))}%`;
      container.appendChild(bar);
    });

    if (clip) {
      const win = document.createElement("div");
      win.className = "sig-window";
      const leftPct = Math.max(0, Math.min(100, (clip.start / totalDur) * 100));
      const widthPct = Math.max(1, Math.min(100 - leftPct, ((clip.end - clip.start) / totalDur) * 100));
      win.style.left = `${leftPct}%`;
      win.style.width = `${widthPct}%`;
      container.appendChild(win);
    }

    container.onclick = (e) => {
      const rect = container.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      el("clip-video").currentTime = Math.max(0, frac * totalDur - (state.previewOffset || 0));
    };
  }

  function renderSignalsSummary(clip) {
    const wrap = el("clip-signals-summary");
    wrap.innerHTML = "";
    const analysis = state.currentJob?.audio_analysis;
    if (!analysis || !clip) {
      wrap.innerHTML = `<span class="sig-stat">No signal data</span>`;
      return;
    }
    const laughCount = (analysis.laughter || []).filter(([s, e]) => s < clip.end && e > clip.start).length;
    const raisedCount = (analysis.raised_voices || []).filter(([s, e]) => s < clip.end && e > clip.start).length;
    const silCount = (analysis.silences || []).filter(([s, e]) => s < clip.end && e > clip.start).length;
    const fillerCount = (clip.words || []).filter((w) => w.is_filler).length;
    [
      `Raised voices: ${raisedCount}`,
      `Laughter bursts: ${laughCount}`,
      `Silences: ${silCount}`,
      `Fillers flagged: ${fillerCount}`,
    ].forEach((txt) => {
      const div = document.createElement("div");
      div.className = "sig-stat";
      div.textContent = txt;
      wrap.appendChild(div);
    });
  }

  function renderCaptionOverlay() {
    const clip = getSelectedClip();
    const overlay = el("caption-preview");
    const wmEl = el("watermark-preview");
    if (!clip) {
      overlay.innerHTML = "";
      wmEl.classList.add("hidden");
      return;
    }

    const s = readCaptionStyleFromUI();
    const w = readWatermarkFromUI();
    if (w.enabled && w.text) {
      wmEl.className = `watermark-preview ${w.position}`;
      wmEl.style.opacity = String(w.opacity);
      wmEl.textContent = w.text;
    } else {
      wmEl.className = "watermark-preview hidden";
    }

    const words = clip.words || [];
    if (!words.length) {
      overlay.innerHTML = "";
      return;
    }

    const curT = ((el("clip-video").currentTime || 0) + (state.previewOffset || 0)) || clip.start;
    const activeIdx = Math.max(0, words.findIndex((wd) => curT >= wd.start && curT <= wd.end + 0.12));
    const wpl = Math.max(1, s.words_per_line || 4);
    const grpIdx = Math.floor(activeIdx / wpl);
    const group = words.slice(grpIdx * wpl, grpIdx * wpl + wpl);

    const isCO = state.currentJob?.mode === "captions_only";
    const info = state.currentJob?.video_info || {};
    const stageRect = el("preview-stage").getBoundingClientRect();
    const cropBoxRect = el("crop-box")?.getBoundingClientRect();
    const ratio = isCO ? "original" : (clip.aspect_ratio || "16:9");
    const ratioDims = {
      "9:16": [1080, 1920],
      "16:9": [1920, 1080],
      "1:1": [1080, 1080],
      "4:5": [1080, 1350],
      "original": [info.width || 1920, info.height || 1080],
    };
    const [playW, playH] = ratioDims[ratio] || [1920, 1080];
    const boxW = cropBoxRect?.width || stageRect.width || 400;
    const baseScale = Math.min(playW, playH) / 1080.0;
    const assPx = s.font_size * baseScale;
    const previewPx = Math.max(10, Math.round(assPx * (boxW / playW)));

    overlay.className = `caption-preview pos-${s.position}`;
    overlay.style.fontFamily = `"${s.font_family}", sans-serif`;
    overlay.style.fontSize = `${previewPx}px`;
    overlay.style.fontWeight = s.style === "minimal" ? "600" : "800";
    overlay.style.textShadow = `0 1px 0 ${s.outline_color}, 1px 0 0 ${s.outline_color}, -1px 0 0 ${s.outline_color}, 0 -1px 0 ${s.outline_color}, 0 2px 6px rgba(0,0,0,0.85)`;
    if (s.position === "bottom") {
      const pct = Math.max(4, Math.min(42, (s.margin_v / 1920) * 100));
      overlay.style.bottom = `calc(${pct}% + 34px)`;
      overlay.style.top = "auto";
    } else if (s.position === "top") {
      overlay.style.top = `${Math.max(5, Math.min(35, (s.margin_v / 1920) * 100))}%`;
      overlay.style.bottom = "auto";
    } else {
      overlay.style.top = "45%";
      overlay.style.bottom = "auto";
    }

    overlay.innerHTML = "";
    group.forEach((wd, j) => {
      const globalIdx = grpIdx * wpl + j;
      const span = document.createElement("span");
      span.className = "cap-word";
      const isAct = globalIdx === activeIdx && s.style !== "minimal";
      if (isAct) span.classList.add("active");
      span.style.color = isAct ? s.highlight_color : s.primary_color;
      span.textContent = s.uppercase ? wd.word.toUpperCase() : wd.word;
      overlay.appendChild(span);
    });
  }

  function renderWordEditor(clip) {
    const container = el("word-editor");
    container.innerHTML = "";
    (clip.words || []).forEach((w, idx) => {
      const input = document.createElement("input");
      input.type = "text";
      input.className = "word-chip";
      if (w.is_filler) input.classList.add("filler");
      input.value = w.word;
      input.style.width = `${Math.max(40, Math.min(140, w.word.length * 8 + 18))}px`;
      input.title = `${w.start.toFixed(2)}s – ${w.end.toFixed(2)}s${w.is_filler ? " (filler)" : ""}`;
      input.addEventListener("click", () => {
        el("clip-video").currentTime = Math.max(0, w.start - (state.previewOffset || 0));
      });
      input.addEventListener("input", () => {
        clip.words[idx].word = input.value;
        input.style.width = `${Math.max(40, Math.min(140, input.value.length * 8 + 18))}px`;
        renderCaptionOverlay();
      });
      container.appendChild(input);
    });
  }

  function renderWorkspace() {
    const job = state.currentJob;
    if (!job) return;
    showView("workspace");

    const co = job.mode === "captions_only";
    const info = job.video_info || {};
    const ws = el("view-workspace");
    ws.classList.toggle("captions-only", co);
    el("captions-only-bar").classList.toggle("hidden", !co);
    el("signal-timeline-wrap").classList.toggle("hidden", co);
    el("trim-bar").classList.toggle("hidden", co);
    el("full-video-strip").classList.toggle("hidden", !co);
    el("itab-cuts").classList.toggle("hidden", co);
    el("btn-keep-clip").classList.toggle("hidden", co);
    el("btn-discard-clip").classList.toggle("hidden", co);
    el("itab-clip").textContent = co ? "Export" : "Clip & Export";
    el("btn-export-clip").textContent = co
      ? `Export & Download Plot (${info.width && info.height ? `${info.width}×${info.height}` : "Original"})`
      : "Export & Download Plot";

    const stage = el("preview-stage");
    stage.classList.toggle("original-aspect", co);
    if (co && info.width && info.height) {
      stage.style.aspectRatio = `${info.width} / ${info.height}`;
      el("preview-crop-label").textContent = `Original Aspect (${info.width}×${info.height})`;
    } else {
      stage.style.aspectRatio = "16 / 9";
      el("preview-crop-label").textContent = "16:9 Landscape (1920×1080)";
    }

    const titleText = info.title || job.source_label || "Video";
    const meta = [];
    if (info.duration) meta.push(fmtTime(info.duration));
    if (info.width && info.height) meta.push(`${info.width}×${info.height}`);
    if (job.language) meta.push(`lang: ${job.language}`);
    const metaText = meta.join(" · ") || "Ready";

    el("job-video-title").textContent = titleText;
    el("job-video-meta").textContent = metaText;
    el("co-video-title").textContent = titleText;
    el("co-video-meta").textContent = metaText;
    el("repick-input").value = job.user_request || "";

    const videoEl = el("clip-video");
    const ytEl = el("yt-preview");
    const isRemotePreview = Boolean(!job.video_path && job.source_url);
    const hasYouTube = Boolean(job.youtube_id);
    videoEl.classList.remove("hidden");
    el("crop-guide").classList.remove("hidden");
    ytEl.classList.add("hidden");
    ytEl.src = "about:blank";
    el("btn-set-start-now").classList.toggle("hidden", isRemotePreview);
    el("btn-set-end-now").classList.toggle("hidden", isRemotePreview);
    el("btn-download-full-video").classList.remove("hidden");
    el("btn-download-full-source")?.classList.remove("hidden");
    el("btn-copy-yt-clip").classList.toggle("hidden", !(isRemotePreview && hasYouTube));
    el("btn-open-yt-clip").classList.toggle("hidden", !(isRemotePreview && hasYouTube));

    if (isRemotePreview) {
      el("preview-crop-label").textContent = "16:9 Landscape (Clip Preview)";
    } else {
      state.previewOffset = 0;
      const desiredSrc = `/api/jobs/${job.id}/video`;
      if (!videoEl.src.endsWith(desiredSrc)) videoEl.src = desiredSrc;
    }

    state.activeCategory = "All";
    state.checkedClipIds = new Set((job.clips || []).filter((c) => c.status !== "discarded").map((c) => c.id));
    if (!state.selectedClipId && job.clips.length) {
      const firstActive = job.clips.find((c) => c.status !== "discarded") || job.clips[0];
      state.selectedClipId = firstActive.id;
    }
    if (co) setInspectorTab("captions");
    renderCategoryFilterBar();
    renderContentAnalysisSummary();
    renderClipList();
    renderActiveClip();
  }

  function renderContentAnalysisSummary() {
    const box = el("content-analysis-summary");
    if (!box) return;
    const job = state.currentJob;
    if (!job || job.mode === "captions_only" || !job.clips?.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    const ca = job.content_analysis || {};
    const totalWords = ca.total_words ?? (job.clips || []).reduce((acc, c) => acc + (c.words?.length || 0), 0);
    const wpm = ca.speaking_wpm ? `${Math.round(ca.speaking_wpm)} WPM` : "—";
    const speechPct = ca.speech_ratio_pct != null ? `${Math.round(ca.speech_ratio_pct)}%` : "—";
    const catMap = ca.category_breakdown || {};
    const totalClips = Math.max(1, job.clips.length);
    const barsHtml = Object.entries(catMap)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)
      .map(([cat, cnt]) => {
        const pct = Math.round((cnt / totalClips) * 100);
        return `
          <div class="cas-bar-row">
            <span>${cat}</span>
            <div class="cas-bar-track"><div class="cas-bar-fill" style="width:${pct}%"></div></div>
            <span>${cnt}</span>
          </div>`;
      })
      .join("");

    box.classList.remove("hidden");
    box.innerHTML = `
      <div class="cas-head">
        <span class="cas-title">Full Content Analysis</span>
        <button id="btn-open-full-analysis" class="btn btn-ghost btn-sm" type="button" style="padding:2px 7px;font-size:10px;">Full Report</button>
      </div>
      <div class="cas-kpis">
        <div class="cas-kpi"><strong>${ca.viral_score ? Math.round(ca.viral_score) : "—"}/100</strong><span>Viral</span></div>
        <div class="cas-kpi"><strong>${ca.hook_score ? Math.round(ca.hook_score) : "—"}/100</strong><span>Hook</span></div>
        <div class="cas-kpi"><strong>${wpm}</strong><span>${ca.pacing_label || "Pace"}</span></div>
      </div>
      ${barsHtml ? `<div class="cas-bars">${barsHtml}</div>` : ""}
      <div class="cas-insight">${ca.summary_insight || `${job.clips.length} categorized clips ready.`}</div>
    `;
    el("btn-open-full-analysis")?.addEventListener("click", renderAnalysisView);
  }

  function renderAnalysisView() {
    const job = state.currentJob;
    const body = el("analysis-report-body");
    if (!job || !body) return;
    const ca = job.content_analysis || {};
    const info = job.video_info || {};
    const catMap = ca.category_breakdown || {};
    const sentMap = ca.sentiment_profile || {};
    const retCurve = ca.retention_curve || [];
    const recs = ca.recommendations || [];
    const platforms = ca.best_platforms || [];
    const totalClips = Math.max(1, (job.clips || []).length);
    const peaks = ca.peak_moments || [];
    const keywords = ca.top_keywords || [];
    const webTopics = ca.web_topics || [];

    const catBars = Object.entries(catMap)
      .sort((a, b) => b[1] - a[1])
      .map(([cat, cnt]) => {
        const pct = Math.round((cnt / totalClips) * 100);
        return `
          <div class="cas-bar-row" style="grid-template-columns: 110px 1fr 48px; font-size: 12px;">
            <span>${cat}</span>
            <div class="cas-bar-track" style="height:8px;"><div class="cas-bar-fill" style="width:${pct}%"></div></div>
            <span>${cnt} (${pct}%)</span>
          </div>`;
      })
      .join("");

    const sentBars = Object.entries(sentMap)
      .sort((a, b) => b[1] - a[1])
      .map(([lbl, pct]) => `
        <div class="cas-bar-row" style="grid-template-columns: 140px 1fr 46px; font-size: 12px;">
          <span>${lbl}</span>
          <div class="cas-bar-track" style="height:8px;"><div class="cas-bar-fill" style="width:${Math.round(pct)}%; background: linear-gradient(90deg,#2dd4bf,#38bdf8);"></div></div>
          <span>${Math.round(pct)}%</span>
        </div>`)
      .join("");

    body.innerHTML = `
      <div class="analysis-kpi-grid">
        <div class="analysis-card"><div class="analysis-kpi-val">${Math.round(ca.viral_score || 0)}/100</div><div class="analysis-kpi-lbl">Viral Readiness Score</div></div>
        <div class="analysis-card"><div class="analysis-kpi-val">${Math.round(ca.hook_score || 0)}/100</div><div class="analysis-kpi-lbl">Opening Hook Strength</div></div>
        <div class="analysis-card"><div class="analysis-kpi-val">${Math.round(ca.speaking_wpm || 0)} WPM</div><div class="analysis-kpi-lbl">${ca.pacing_label || "Conversational"} · ${ca.total_words || 0} words</div></div>
        <div class="analysis-card"><div class="analysis-kpi-val">${Math.round(ca.speech_ratio_pct ?? 100)}%</div><div class="analysis-kpi-lbl">Active Speech · ${ca.filler_count || 0} fillers (${ca.filler_rate_per_min || 0}/m)</div></div>
        <div class="analysis-card"><div class="analysis-kpi-val">${Math.round(ca.vocab_richness_pct || 0)}%</div><div class="analysis-kpi-lbl">Vocab Richness · ${ca.avg_sentence_words || 0} w/seg</div></div>
        <div class="analysis-card"><div class="analysis-kpi-val">${fmtTime(info.duration || 0)}</div><div class="analysis-kpi-lbl">${info.width || "?"}×${info.height || "?"} · Avg Energy ${Math.round(ca.avg_energy_pct || 0)}%</div></div>
      </div>

      <div class="analysis-card">
        <h3>Editorial Insight &amp; Best Platform Fit</h3>
        <p style="margin:0 0 10px;color:#d5dbe6;line-height:1.5;">${ca.summary_insight || "Analysis complete."}</p>
        <div class="cat-picker">${platforms.map((p) => `<span class="cat-pill active">${p}</span>`).join("")}</div>
      </div>

      <div class="analysis-card">
        <h3>Predicted Engagement &amp; Retention Curve (Click Any Bar to Seek)</h3>
        <div id="analysis-retention-chart" class="retention-chart"></div>
      </div>

      <div class="style-grid">
        <div class="analysis-card">
          <h3>Tone &amp; Sentiment Profile</h3>
          <div class="cas-bars">${sentBars || "<span class='meta-line'>No sentiment data</span>"}</div>
        </div>
        <div class="analysis-card">
          <h3>Category Distribution (${(job.clips || []).length} clips)</h3>
          <div class="cas-bars">${catBars || "<span class='meta-line'>No categories</span>"}</div>
        </div>
      </div>

      <div class="analysis-card">
        <h3>Actionable AI Recommendations</h3>
        <ul class="rec-list">${recs.map((r) => `<li>${r}</li>`).join("") || "<li>Ready for export.</li>"}</ul>
      </div>

      <div class="analysis-card">
        <h3>Sequential 4-Pass Analysis Pipeline</h3>
        <div class="cas-bars">
          ${(ca.analysis_passes || []).map((p) => `<div class="pass-row"><strong>${p.pass}</strong><span class="meta-line" style="margin:0;">${p.detail}</span></div>`).join("") || "<span class='meta-line'>Completed</span>"}
        </div>
      </div>

      <div class="analysis-card">
        <h3>Copyright &amp; Platform Guideline Safety Audit (${Math.round(ca.safety_score ?? 100)}/100)</h3>
        <div class="safety-grid" style="margin-bottom: 10px;">
          ${Object.entries(ca.platform_safety || {}).map(([plat, st]) => `<div class="safety-badge ${st === "Safe" ? "ok" : "warn"}"><strong>${plat}</strong><div>${st}</div></div>`).join("") || "<div class='safety-badge ok'>All Platforms Safe</div>"}
        </div>
        ${(ca.flagged_risks || []).length ? `<div class="peak-chips">${ca.flagged_risks.map((r) => `<span class="peak-chip">${fmtTime(r.time)} · ${r.kind}: ${r.term}</span>`).join("")}</div>` : "<p class='meta-line' style='margin:0;'>Zero profanity, severe guideline triggers, or copyright music cues detected.</p>"}
      </div>

      <div class="analysis-card">
        <h3>Standout Peak Moments (Click to Seek)</h3>
        <div id="analysis-peaks-list" class="peak-chips"></div>
      </div>

      <div class="analysis-card">
        <h3>Top Transcript Keywords &amp; Web Context</h3>
        <div class="cat-picker" style="margin-bottom:8px;">
          ${keywords.map((k) => `<span class="cat-pill active">${k}</span>`).join("") || "<span class='meta-line'>No keywords extracted</span>"}
        </div>
        ${webTopics.length ? `<div class="cat-picker">${webTopics.map((t) => `<span class="cat-pill">#${t}</span>`).join("")}</div>` : ""}
      </div>
    `;

    const retChart = el("analysis-retention-chart");
    if (retChart && retCurve.length) {
      retCurve.forEach((pt) => {
        const col = document.createElement("div");
        col.className = "ret-col";
        col.title = `${pt.bucket} (${fmtTime(pt.time)}): ${pt.engagement}% engagement`;
        col.innerHTML = `<div class="ret-bar" style="height:${Math.max(12, Math.round(pt.engagement || 20))}%"></div><span class="ret-lbl">${pt.bucket}</span>`;
        col.addEventListener("click", () => {
          showView("workspace");
          const v = el("clip-video");
          if (v && job.video_path) {
            v.currentTime = Number(pt.time) || 0;
            v.play().catch(() => {});
          }
        });
        retChart.appendChild(col);
      });
    }

    const peaksList = el("analysis-peaks-list");
    if (peaks.length) {
      peaks.forEach((pk) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "peak-chip";
        btn.textContent = `${fmtTime(pk.time)} · ${pk.label} (${Math.round(pk.score || 0)})`;
        btn.addEventListener("click", () => {
          showView("workspace");
          const v = el("clip-video");
          if (v && job.video_path) {
            v.currentTime = Number(pk.time) || 0;
            v.play().catch(() => {});
          }
        });
        peaksList.appendChild(btn);
      });
    } else {
      peaksList.innerHTML = `<span class="meta-line">No distinct peaks flagged.</span>`;
    }
    showView("analysis");
  }

  function renderCategoryFilterBar() {
    const bar = el("category-filter-bar");
    if (!bar) return;
    const job = state.currentJob;
    if (!job || job.mode === "captions_only" || !job.clips?.length) {
      bar.innerHTML = "";
      return;
    }
    const counts = { All: job.clips.length };
    job.clips.forEach((c) => {
      const cat = c.category || "Highlight";
      counts[cat] = (counts[cat] || 0) + 1;
    });
    bar.innerHTML = "";
    Object.entries(counts).forEach(([cat, cnt]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `cat-pill${state.activeCategory === cat ? " active" : ""}`;
      btn.textContent = `${cat} (${cnt})`;
      btn.addEventListener("click", () => {
        state.activeCategory = cat;
        renderCategoryFilterBar();
        renderClipList();
      });
      bar.appendChild(btn);
    });
  }

  function renderClipList() {
    const job = state.currentJob;
    const container = el("clip-list");
    container.innerHTML = "";
    const filtered = state.activeCategory === "All"
      ? job.clips
      : job.clips.filter((c) => (c.category || "Highlight") === state.activeCategory);
    const batchBar = el("batch-clip-actions");
    if (batchBar) {
      batchBar.classList.toggle("hidden", job.mode === "captions_only" || !job.clips.length);
      const expBtn = el("btn-export-checked");
      if (expBtn) expBtn.textContent = `Export Selected (${state.checkedClipIds.size})`;
    }
    filtered.forEach((clip, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-item";
      if (clip.id === state.selectedClipId) btn.classList.add("selected");
      if (clip.status === "discarded") btn.classList.add("discarded");
      const dur = Math.max(0, clip.end - clip.start).toFixed(1);
      const cat = clip.category || "Highlight";
      const statusTxt = clip.status === "kept"
        ? `Kept · ${clip.exported_files?.length || 0} export(s)`
        : clip.status === "discarded" ? "Discarded" : `${cat} · Clip ${idx + 1}`;
      const isChecked = state.checkedClipIds.has(clip.id);
      btn.innerHTML = `
        <div class="clip-item-top">
          <span class="clip-item-time"><input type="checkbox" class="clip-check" ${isChecked ? "checked" : ""} aria-label="Select clip" />${fmtTime(clip.start)} – ${fmtTime(clip.end)} (${dur}s)</span>
          <span class="clip-item-score">${Math.round(clip.score)}</span>
        </div>
        <div class="clip-item-title"></div>
        <div class="clip-item-meta ${clip.status === "kept" ? "kept" : ""}">${statusTxt}</div>
      `;
      const chk = btn.querySelector(".clip-check");
      chk.addEventListener("click", (e) => {
        e.stopPropagation();
        if (chk.checked) state.checkedClipIds.add(clip.id);
        else state.checkedClipIds.delete(clip.id);
        const expBtn = el("btn-export-checked");
        if (expBtn) expBtn.textContent = `Export Selected (${state.checkedClipIds.size})`;
      });
      btn.querySelector(".clip-item-title").textContent = clip.title;
      btn.addEventListener("click", () => {
        state.selectedClipId = clip.id;
        renderClipList();
        renderActiveClip(true);
      });
      container.appendChild(btn);
    });
  }

  function renderActiveClip(seekVideo = false) {
    const clip = getSelectedClip();
    if (!clip) {
      el("empty-clip-state").classList.remove("hidden");
      el("active-clip-editor").classList.add("hidden");
      return;
    }
    const co = state.currentJob?.mode === "captions_only";
    el("empty-clip-state").classList.add("hidden");
    el("active-clip-editor").classList.remove("hidden");

    el("clip-score-badge").textContent = co ? "Full Video" : `Score ${Math.round(clip.score)}`;
    const catBadge = el("clip-category-badge");
    if (catBadge) {
      const cat = clip.category || "Highlight";
      catBadge.textContent = cat;
      catBadge.className = `category-badge cat-${cat.toLowerCase()}`;
      catBadge.classList.toggle("hidden", co);
    }
    const catSel = el("clip-category-select");
    if (catSel) {
      catSel.value = clip.category || "Highlight";
      catSel.classList.toggle("hidden", co);
    }
    el("clip-status-label").textContent = co ? "original length" : clip.status;
    el("clip-title-input").value = clip.title;
    if (el("clip-description-input")) el("clip-description-input").value = clip.description || clip.reason || "";
    const ratioSel = el("clip-aspect-ratio");
    const activeRatio = co ? "original" : (clip.aspect_ratio || "16:9");
    if (ratioSel) {
      ratioSel.value = activeRatio;
      ratioSel.classList.toggle("hidden", co);
    }
    const cropSel = el("clip-crop-position");
    if (cropSel) {
      cropSel.value = clip.crop_position || "auto";
      cropSel.classList.toggle("hidden", co);
    }
    updateAspectRatioPreview(activeRatio);
    el("clip-reason").textContent = clip.reason;
    const moodWrap = el("clip-mood-tags");
    if (moodWrap) moodWrap.innerHTML = "";
    el("trim-start").value = clip.start.toFixed(1);
    el("trim-end").value = clip.end.toFixed(1);
    el("trim-duration").textContent = `${Math.max(0, clip.end - clip.start).toFixed(1)}s`;
    el("btn-discard-clip").textContent = clip.status === "discarded" ? "Restore" : "Discard";
    el("meta-title").value = clip.metadata?.title || "";
    if (el("meta-hashtags")) el("meta-hashtags").value = (clip.metadata?.hashtags || []).join(" ");
    el("cut-preview-result").classList.add("hidden");

    populateStyleUI(clip.caption_style, clip.watermark, clip.cuts);
    populateEffectsUI(clip.effects);
    renderWordEditor(clip);
    if (!co) {
      renderSignalTimeline(clip);
      renderSignalsSummary(clip);
    }

    const miniWrap = el("clip-exports-list");
    const ul = el("clip-exports-ul");
    ul.innerHTML = "";
    if (clip.exported_files?.length) {
      miniWrap.classList.remove("hidden");
      clip.exported_files.forEach((fname) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = `/api/exports/${encodeURIComponent(fname)}?download=1`;
        a.textContent = `↓ ${fname}`;
        li.appendChild(a);
        ul.appendChild(li);
      });
    } else {
      miniWrap.classList.add("hidden");
    }

    const isRemotePreview = Boolean(!state.currentJob?.video_path && state.currentJob?.source_url);
    if (isRemotePreview) {
      const ytId = state.currentJob.youtube_id;
      if (ytId) {
        const sSec = Math.max(0, Math.floor(clip.start));
        el("btn-open-yt-clip").href = `https://youtu.be/${ytId}?t=${sSec}s`;
      }
      state.previewOffset = clip.start;
      const sliceSrc = `/api/jobs/${state.currentJob.id}/clips/${clip.id}/preview-mp4`;
      const videoEl = el("clip-video");
      if (!videoEl.src.endsWith(sliceSrc)) {
        videoEl.src = sliceSrc;
      }
      if (seekVideo) {
        videoEl.currentTime = 0;
        videoEl.play().catch(() => {});
      }
    } else {
      state.previewOffset = 0;
      if (seekVideo) el("clip-video").currentTime = clip.start;
    }
  }

  async function saveClipPatch(clipId, patch) {
    const job = state.currentJob;
    const updated = await api(`/api/jobs/${job.id}/clips/${clipId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const idx = job.clips.findIndex((c) => c.id === clipId);
    if (idx !== -1) job.clips[idx] = updated;
    renderClipList();
    renderActiveClip();
    refreshCounts();
    return updated;
  }

  async function renderExportsView() {
    const { exps } = await refreshCounts();
    const grid = el("exports-grid");
    grid.innerHTML = "";
    if (!exps.length) {
      grid.innerHTML = `<div class="empty-panel">No exported clips yet. Pick a clip or caption a full video and export.</div>`;
    } else {
      exps.forEach((rec) => {
        const card = document.createElement("div");
        const isLandscape = rec.width > rec.height || rec.mode === "captions_only";
        card.className = isLandscape ? "export-card landscape" : "export-card";
        const tags = [
          rec.mode === "captions_only" ? "full video" : "",
          rec.has_captions ? "captions" : "",
          rec.cuts_applied ? `-${rec.removed_sec}s cut` : "",
        ].filter(Boolean).join(" · ");
        card.innerHTML = `
          <video controls preload="metadata" src="/api/exports/${encodeURIComponent(rec.filename)}"></video>
          <div class="export-card-body">
            <h3 class="export-card-title"></h3>
            <div class="export-card-meta">${rec.width}×${rec.height} · ${rec.duration.toFixed(1)}s · ${fmtBytes(rec.file_size_bytes)}${tags ? " · " + tags : ""}</div>
            <div class="export-card-actions">
              <a class="btn btn-primary btn-sm" href="/api/exports/${encodeURIComponent(rec.filename)}?download=1">Download</a>
              <button class="btn btn-ghost btn-sm btn-del-export" type="button">Delete</button>
            </div>
          </div>
        `;
        card.querySelector(".export-card-title").textContent = rec.title;
        card.querySelector(".btn-del-export").addEventListener("click", async () => {
          await api(`/api/exports/${rec.id}`, { method: "DELETE" });
          renderExportsView();
        });
        grid.appendChild(card);
      });
    }
    showView("exports");
  }

  async function renderHistoryView() {
    const { hist } = await refreshCounts();
    const list = el("history-list");
    list.innerHTML = "";
    if (!hist.length) {
      list.innerHTML = `<div class="empty-panel">No saved decisions yet. Keeping, exporting, or discarding clips teaches future LLM picks your taste.</div>`;
    } else {
      hist.forEach((entry) => {
        const row = document.createElement("div");
        row.className = "history-row";
        row.innerHTML = `
          <span class="history-badge ${entry.decision}">${entry.decision}</span>
          <div class="history-main">
            <div class="history-title"></div>
            <div class="history-meta">${entry.duration.toFixed(0)}s · score ${Math.round(entry.score)}${entry.source_title ? " · " + entry.source_title : ""}</div>
          </div>
          <button class="btn btn-ghost btn-sm btn-del-hist" type="button">Remove</button>
        `;
        row.querySelector(".history-title").textContent = entry.title;
        row.querySelector(".btn-del-hist").addEventListener("click", async () => {
          await api(`/api/history/${entry.id}`, { method: "DELETE" });
          renderHistoryView();
        });
        list.appendChild(row);
      });
    }
    showView("history");
  }

  // Wiring
  el("mode-clips").addEventListener("click", () => setJobMode("clips"));
  el("mode-captions-only").addEventListener("click", () => setJobMode("captions_only"));
  el("tab-url").addEventListener("click", () => setSourceMode("url"));
  el("tab-upload").addEventListener("click", () => setSourceMode("upload"));
  el("tab-local-path").addEventListener("click", () => setSourceMode("local-path"));
  el("itab-clip").addEventListener("click", () => setInspectorTab("clip"));
  el("itab-effects")?.addEventListener("click", () => setInspectorTab("effects"));
  el("itab-captions").addEventListener("click", () => setInspectorTab("captions"));
  el("itab-cuts").addEventListener("click", () => setInspectorTab("cuts"));
  el("itab-transcript")?.addEventListener("click", () => setInspectorTab("transcript"));
  el("btn-dismiss-error").addEventListener("click", clearError);
  el("btn-dismiss-notice").addEventListener("click", clearNotice);

  el("intake-preset").addEventListener("change", () => {
    const preset = state.presets.find((p) => p.id === el("intake-preset").value);
    if (preset) {
      el("input-min-sec").value = preset.min_clip_sec;
      el("input-max-sec").value = preset.max_clip_sec;
    }
  });

  el("input-file").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    el("file-drop-label").textContent = file
      ? `Selected: ${file.name} (${fmtBytes(file.size)})`
      : "Click to choose a video file (MP4, MOV, MKV, WebM)";
  });

  el("form-start-job").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    clearNotice();
    const co = state.jobMode === "captions_only";
    const minSec = Number(el("input-min-sec").value) || 20;
    const maxSec = Number(el("input-max-sec").value) || 60;
    const userReq = co ? "" : el("input-request").value.trim();
    const presetId = el("intake-preset").value || null;
    if (!co && minSec >= maxSec) return showError("Min length must be smaller than max length.");

    el("btn-start").disabled = true;
    try {
      const audioLang = el("input-audio-lang")?.value || "auto";
      const audioMode = el("input-audio-mode")?.value || "clear_voice";
      const logoText = el("input-logo-text")?.value?.trim() ?? "PlotDrop";
      let job;
      if (state.sourceMode === "url") {
        const url = el("input-url").value.trim();
        if (!url) throw new Error("Please paste a video link.");
        const videoQuality = el("input-quality")?.value || "720";
        sfx.play("sail");
        job = await api("/api/jobs/url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url,
            mode: state.jobMode,
            no_download: false,
            video_quality: videoQuality,
            audio_language: audioLang,
            audio_mode: audioMode,
            logo_text: logoText,
            user_request: userReq,
            target_categories: co ? [] : state.targetCategories,
            min_clip_sec: minSec,
            max_clip_sec: maxSec,
            preset_id: presetId,
          }),
        });
      } else if (state.sourceMode === "local-path") {
        const filePath = el("input-local-path").value.trim();
        if (!filePath) throw new Error("Please enter a local file path.");
        sfx.play("sail");
        job = await api("/api/jobs/local-path", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            file_path: filePath,
            mode: state.jobMode,
            audio_language: audioLang,
            audio_mode: audioMode,
            logo_text: logoText,
            user_request: userReq,
            target_categories: co ? [] : state.targetCategories,
            min_clip_sec: minSec,
            max_clip_sec: maxSec,
            preset_id: presetId,
          }),
        });
      } else {
        const file = el("input-file").files?.[0];
        if (!file) throw new Error("Please choose a video file.");
        sfx.play("sail");
        const fd = new FormData();
        fd.append("file", file);
        fd.append("mode", state.jobMode);
        fd.append("audio_language", audioLang);
        fd.append("audio_mode", audioMode);
        fd.append("logo_text", logoText);
        fd.append("user_request", userReq);
        if (!co && state.targetCategories.length) fd.append("target_categories", state.targetCategories.join(","));
        fd.append("min_clip_sec", String(minSec));
        fd.append("max_clip_sec", String(maxSec));
        if (presetId) fd.append("preset_id", presetId);
        job = await api("/api/jobs/upload", { method: "POST", body: fd });
      }
      state.currentJob = job;
      state.selectedClipId = null;
      watchJob(job.id);
    } catch (err) {
      showError(err.message);
    } finally {
      el("btn-start").disabled = false;
    }
  });

  // Live preview bindings
  for (const id of [
    "cap-style", "cap-font", "cap-position", "cap-size", "cap-margin",
    "cap-wpl", "cap-color-primary", "cap-color-highlight", "cap-color-outline",
    "cap-uppercase", "wm-enabled", "wm-text", "wm-position", "wm-opacity",
  ]) {
    el(id).addEventListener("input", () => {
      el("cap-size-val").textContent = el("cap-size").value;
      el("cap-margin-val").textContent = el("cap-margin").value;
      renderCaptionOverlay();
    });
  }

  el("cut-min-silence").addEventListener("input", () => { el("cut-min-silence-val").textContent = el("cut-min-silence").value; });
  el("cut-padding").addEventListener("input", () => { el("cut-padding-val").textContent = el("cut-padding").value; });

  el("clip-video").addEventListener("timeupdate", () => {
    renderCaptionOverlay();
    if (state.playRangeEnd !== null && el("clip-video").currentTime >= state.playRangeEnd) {
      el("clip-video").pause();
      state.playRangeEnd = null;
    }
  });

  el("trim-start").addEventListener("input", () => {
    el("trim-duration").textContent = `${Math.max(0, Number(el("trim-end").value) - Number(el("trim-start").value)).toFixed(1)}s`;
  });
  el("trim-end").addEventListener("input", () => {
    el("trim-duration").textContent = `${Math.max(0, Number(el("trim-end").value) - Number(el("trim-start").value)).toFixed(1)}s`;
  });
  el("btn-set-start-now").addEventListener("click", () => {
    el("trim-start").value = el("clip-video").currentTime.toFixed(1);
    el("trim-start").dispatchEvent(new Event("input"));
  });
  el("btn-set-end-now").addEventListener("click", () => {
    el("trim-end").value = el("clip-video").currentTime.toFixed(1);
    el("trim-end").dispatchEvent(new Event("input"));
  });
  el("btn-preview-clip").addEventListener("click", () => {
    const v = el("clip-video");
    const s = Math.max(0, Number(el("trim-start").value));
    const e = Math.max(s + 0.5, Number(el("trim-end").value));
    if (!state.currentJob?.video_path && state.currentJob?.youtube_id) {
      state.playRangeEnd = Math.max(0.5, e - s);
      v.currentTime = 0;
      v.play().catch(() => {});
      return;
    }
    state.playRangeEnd = e;
    v.currentTime = s;
    v.play().catch(() => {});
  });

  async function downloadFullVideoFile(triggerBtn) {
    if (!state.currentJob) return;
    const job = state.currentJob;
    const btn = triggerBtn || el("btn-download-full-source") || el("btn-download-full-video");
    const origText = btn ? btn.textContent : "Download Full Video";
    if (btn) {
      btn.disabled = true;
      btn.textContent = job.video_path ? "Preparing Download…" : "Downloading Full Video…";
    }
    try {
      if (!job.video_path) {
        if (!job.source_url) throw new Error("No source video available to download.");
        await api(`/api/jobs/${job.id}/download-video`, { method: "POST" });
        state.currentJob = await api(`/api/jobs/${job.id}`);
        renderWorkspace();
      }
      sfx.play("coin");
      window.location.href = `/api/jobs/${state.currentJob.id}/video?download=1`;
      showNotice("Downloading full video…");
    } catch (err) {
      showError(err.message);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = origText;
      }
    }
  }

  el("btn-download-full-video")?.addEventListener("click", (e) => downloadFullVideoFile(e.currentTarget));
  el("btn-download-full-source")?.addEventListener("click", (e) => downloadFullVideoFile(e.currentTarget));

  el("btn-copy-yt-clip").addEventListener("click", async () => {
    const ytId = state.currentJob?.youtube_id;
    if (!ytId) return;
    const s = Math.max(0, Math.floor(Number(el("trim-start").value) || 0));
    const link = `https://youtu.be/${ytId}?t=${s}s`;
    const ok = await copyTextSafe(link);
    sfx.play("click");
    showNotice(ok ? `Copied YouTube clip link: ${link}` : `YouTube clip link: ${link}`);
  });

  function updateAspectRatioPreview(ratio) {
    const co = state.currentJob?.mode === "captions_only";
    const info = state.currentJob?.video_info || {};
    const cropBox = el("crop-box");
    const upTag = "";
    const labelMap = {
      "9:16": "9:16 Vertical",
      "16:9": "16:9 Landscape",
      "1:1": "1:1 Square",
      "4:5": "4:5 Portrait",
      "original": info.width && info.height ? `Original (${info.width}×${info.height})` : "Original Aspect",
    };
    if (cropBox) {
      if (ratio === "original" || co) {
        cropBox.style.aspectRatio = info.width && info.height ? `${info.width} / ${info.height}` : "16 / 9";
      } else {
        cropBox.style.aspectRatio = ratio.replace(":", " / ");
      }
    }
    el("preview-crop-label").textContent = `${labelMap[ratio] || ratio}${upTag}`;
    el("btn-export-clip").textContent = co
      ? `Export & Download Plot (${info.width && info.height ? `${info.width}×${info.height}` : "Original"})`
      : "Export & Download Plot";
  }

  el("clip-aspect-ratio")?.addEventListener("change", async (e) => {
    const ratio = e.target.value;
    const clip = getSelectedClip();
    if (clip) clip.aspect_ratio = ratio;
    updateAspectRatioPreview(ratio);
  });

  el("btn-save-trim").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, {
        start: Number(el("trim-start").value),
        end: Number(el("trim-end").value),
        title: el("clip-title-input").value,
        description: el("clip-description-input")?.value || "",
        category: el("clip-category-select")?.value || clip.category || "Highlight",
        aspect_ratio: el("clip-aspect-ratio")?.value || "16:9",
        crop_position: el("clip-crop-position")?.value || "auto",
      });
      showNotice("Clip trim, category, description & framing saved.");
    } catch (err) { showError(err.message); }
  });

  for (const id of ["fx-visual", "fx-speed", "fx-fade-in", "fx-fade-out", "fx-gain", "fx-studio-sound", "fx-safety-clean", "fx-copyright-remix"]) {
    el(id)?.addEventListener("input", () => {
      if (el("fx-fade-in-val")) el("fx-fade-in-val").textContent = el("fx-fade-in").value;
      if (el("fx-fade-out-val")) el("fx-fade-out-val").textContent = el("fx-fade-out").value;
      if (el("fx-gain-val")) el("fx-gain-val").textContent = el("fx-gain").value;
      applyLivePreviewEffects(readEffectsFromUI());
    });
  }

  el("btn-save-effects")?.addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, { effects: readEffectsFromUI() });
      sfx.play("coin");
      showNotice("Edit, effects & safety settings saved.");
    } catch (err) { showError(err.message); }
  });

  el("btn-save-captions").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, {
        caption_style: readCaptionStyleFromUI(),
        watermark: readWatermarkFromUI(),
        words: clip.words,
      });
      showNotice("Caption edits and styling saved.");
    } catch (err) { showError(err.message); }
  });

  el("btn-save-cuts").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, { cuts: readCutsFromUI() });
      showNotice("Cut settings saved for this clip.");
    } catch (err) { showError(err.message); }
  });

  el("btn-preview-cuts").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      const res = await api(`/api/jobs/${state.currentJob.id}/clips/${clip.id}/cut-preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start: Number(el("trim-start").value),
          end: Number(el("trim-end").value),
          cuts: readCutsFromUI(),
          words: clip.words,
        }),
      });
      const box = el("cut-preview-result");
      box.classList.remove("hidden");
      box.textContent = res.cuts_applied
        ? `${res.original_duration.toFixed(1)}s → ${res.new_duration.toFixed(1)}s (${res.removed_sec.toFixed(1)}s removed: ${res.removed_silences_count} silence(s), ${res.removed_fillers_count} filler word(s))`
        : "No silences or filler words matched your current thresholds.";
    } catch (err) { showError(err.message); }
  });

  el("btn-keep-clip").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, { status: "kept" });
      showNotice("Saved as a kept example for future picks.");
    } catch (err) { showError(err.message); }
  });

  el("btn-discard-clip").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    try {
      await saveClipPatch(clip.id, { status: clip.status === "discarded" ? "active" : "discarded" });
    } catch (err) { showError(err.message); }
  });

  el("intake-categories")?.addEventListener("click", (e) => {
    const pill = e.target.closest(".cat-pill");
    if (!pill) return;
    const cat = pill.getAttribute("data-cat");
    if (cat === "All") {
      state.targetCategories = [];
      el("intake-categories").querySelectorAll(".cat-pill").forEach((p) => p.classList.toggle("active", p.getAttribute("data-cat") === "All"));
      return;
    }
    if (state.targetCategories.includes(cat)) {
      state.targetCategories = state.targetCategories.filter((c) => c !== cat);
    } else {
      state.targetCategories.push(cat);
    }
    el("intake-categories").querySelectorAll(".cat-pill").forEach((p) => {
      const c = p.getAttribute("data-cat");
      p.classList.toggle("active", c === "All" ? state.targetCategories.length === 0 : state.targetCategories.includes(c));
    });
  });

  el("btn-select-all-clips")?.addEventListener("click", () => {
    const clips = state.currentJob?.clips || [];
    const allChecked = clips.length > 0 && clips.every((c) => state.checkedClipIds.has(c.id));
    if (allChecked) state.checkedClipIds.clear();
    else clips.forEach((c) => state.checkedClipIds.add(c.id));
    renderClipList();
  });

  el("btn-export-checked")?.addEventListener("click", async () => {
    const job = state.currentJob;
    if (!job) return;
    const targets = (job.clips || []).filter((c) => state.checkedClipIds.has(c.id));
    if (!targets.length) return showError("Select at least one clip checkbox to export.");
    const btn = el("btn-export-checked");
    btn.disabled = true;
    clearError();
    let exportedCount = 0;
    try {
      for (const c of targets) {
        btn.textContent = `Exporting ${exportedCount + 1}/${targets.length}…`;
        await api(`/api/jobs/${job.id}/clips/${c.id}/export`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            start: c.start,
            end: c.end,
            aspect_ratio: c.aspect_ratio || "16:9",
            crop_position: c.crop_position || "auto",
            burn_captions: el("chk-burn-captions").checked,
            caption_style: c.caption_style,
            watermark: c.watermark,
            cuts: c.cuts,
            effects: c.effects,
            words: c.words,
          }),
        });
        exportedCount++;
      }
      state.currentJob = await api(`/api/jobs/${job.id}`);
      renderClipList();
      renderActiveClip();
      await refreshCounts();
      showNotice(`Batch exported ${exportedCount} clip(s)!`);
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = `Export Selected (${state.checkedClipIds.size})`;
    }
  });

  el("btn-repick").addEventListener("click", async () => {
    if (!state.currentJob) return;
    el("btn-repick").disabled = true;
    clearError();
    try {
      const res = await api(`/api/jobs/${state.currentJob.id}/repick`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_request: el("repick-input").value.trim(),
          target_categories: state.targetCategories,
          min_clip_sec: state.currentJob.min_clip_sec,
          max_clip_sec: state.currentJob.max_clip_sec,
        }),
      });
      state.currentJob.clips = res.clips;
      if (res.content_analysis) state.currentJob.content_analysis = res.content_analysis;
      state.currentJob.user_request = res.user_request;
      state.selectedClipId = res.clips[0]?.id || null;
      renderWorkspace();
      showNotice(`Re-picked ${res.clips.length} clips.`);
    } catch (err) { showError(err.message); }
    finally { el("btn-repick").disabled = false; }
  });

  // Metadata
  el("btn-gen-meta").addEventListener("click", async () => {
    const clip = getSelectedClip();
    if (!clip) return;
    el("btn-gen-meta").disabled = true;
    try {
      const meta = await api(`/api/jobs/${state.currentJob.id}/clips/${clip.id}/metadata`, { method: "POST" });
      clip.metadata = meta;
      el("meta-title").value = meta.title || "";
      if (el("meta-hashtags")) el("meta-hashtags").value = (meta.hashtags || []).join(" ");
      showNotice("Generated title.");
    } catch (err) { showError(err.message); }
    finally { el("btn-gen-meta").disabled = false; }
  });

  el("btn-copy-meta").addEventListener("click", async () => {
    const text = el("meta-title").value.trim();
    if (!text) return;
    const ok = await copyTextSafe(text);
    if (ok) {
      sfx.play("coin");
      el("btn-copy-meta").textContent = "Copied!";
      setTimeout(() => { el("btn-copy-meta").textContent = "Copy All"; }, 1400);
    } else {
      showError("Clipboard copy failed in this browser context.");
    }
  });

  // Presets
  el("btn-apply-preset").addEventListener("click", () => {
    const preset = state.presets.find((p) => p.id === el("editor-preset-select").value);
    if (!preset) return;
    populateStyleUI(preset.caption_style, preset.watermark, preset.cuts);
    showNotice(`Applied preset "${preset.name}".`);
  });

  el("btn-save-preset").addEventListener("click", async () => {
    const name = prompt("Name for this preset:");
    if (!name || !name.trim()) return;
    try {
      const preset = await api("/api/presets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: name.trim(),
          min_clip_sec: Number(el("input-min-sec").value) || 20,
          max_clip_sec: Number(el("input-max-sec").value) || 60,
          caption_style: readCaptionStyleFromUI(),
          watermark: readWatermarkFromUI(),
          cuts: readCutsFromUI(),
        }),
      });
      state.presets.push(preset);
      renderPresetSelects();
      el("editor-preset-select").value = preset.id;
      showNotice(`Saved preset "${preset.name}".`);
    } catch (err) { showError(err.message); }
  });

  el("btn-delete-preset").addEventListener("click", async () => {
    const id = el("editor-preset-select").value;
    if (!id) return;
    try {
      await api(`/api/presets/${id}`, { method: "DELETE" });
      state.presets = state.presets.filter((p) => p.id !== id);
      renderPresetSelects();
      showNotice("Preset deleted.");
    } catch (err) { showError(err.message); }
  });

  // Unified Export & Download Plot button
  async function exportCurrentClipAndMaybeDownload(autoDownload = true) {
    const clip = getSelectedClip();
    if (!clip) return;
    clearError();
    const co = state.currentJob?.mode === "captions_only";
    const note = el("export-progress-note");
    const activeRatio = co ? "original" : (el("clip-aspect-ratio")?.value || clip.aspect_ratio || "16:9");
    note.textContent = co
      ? "Rendering & downloading full captioned video…"
      : `Exporting & downloading Plot (${activeRatio} MP4)…`;
    note.classList.remove("hidden");
    const expBtn = el("btn-export-clip");
    if (expBtn) expBtn.disabled = true;

    try {
      const rec = await api(`/api/jobs/${state.currentJob.id}/clips/${clip.id}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start: co ? 0 : Number(el("trim-start").value),
          end: co ? state.currentJob.video_info?.duration || clip.end : Number(el("trim-end").value),
          aspect_ratio: co ? "original" : (el("clip-aspect-ratio")?.value || clip.aspect_ratio || "16:9"),
          crop_position: co ? "center" : (el("clip-crop-position")?.value || clip.crop_position || "auto"),
          burn_captions: el("chk-burn-captions").checked,
          caption_style: readCaptionStyleFromUI(),
          watermark: readWatermarkFromUI(),
          cuts: co ? { remove_silences: false, remove_fillers: false } : readCutsFromUI(),
          effects: readEffectsFromUI(),
          words: clip.words,
        }),
      });
      state.currentJob = await api(`/api/jobs/${state.currentJob.id}`);
      renderClipList();
      renderActiveClip();
      await refreshCounts();
      const cutNote = rec.cuts_applied ? `, -${rec.removed_sec}s cut` : "";
      note.textContent = `Exported & downloading ${rec.filename} (${rec.width}×${rec.height}, ${rec.duration.toFixed(1)}s${cutNote})`;
      sfx.play("coin");
      showNotice(`Exported & downloading "${rec.title}"`);
      if (autoDownload && rec.filename) {
        window.location.href = `/api/exports/${encodeURIComponent(rec.filename)}?download=1`;
      }
    } catch (err) {
      note.classList.add("hidden");
      showError(err.message);
    } finally {
      if (expBtn) expBtn.disabled = false;
    }
  }

  el("btn-export-clip").addEventListener("click", () => exportCurrentClipAndMaybeDownload(true));

  el("btn-cancel-job").addEventListener("click", async () => {
    const jobId = state.watchedJobId || state.currentJob?.id;
    if (!jobId) return;
    el("btn-cancel-job").disabled = true;
    try {
      await api(`/api/jobs/${jobId}/cancel`, { method: "POST" });
      stopEventStream();
      state.currentJob = null;
      state.selectedClipId = null;
      showView("intake");
      showNotice("Job cancelled and temporary files cleaned up.");
    } catch (err) {
      showError(err.message);
    } finally {
      el("btn-cancel-job").disabled = false;
    }
  });

  el("btn-done-session").addEventListener("click", async () => {
    if (!state.currentJob) return;
    try {
      stopEventStream();
      el("clip-video").pause();
      el("clip-video").removeAttribute("src");
      el("clip-video").load();
      const res = await api(`/api/jobs/${state.currentJob.id}/done`, { method: "POST" });
      state.currentJob = null;
      state.selectedClipId = null;
      showView("intake");
      showNotice(
        res.local_source_preserved
          ? "Done. Extracted temp audio deleted; your local source video was left untouched."
          : "Done. Temporary video & audio deleted; exports, presets, and history kept."
      );
    } catch (err) { showError(err.message); }
  });

  el("btn-clear-history").addEventListener("click", async () => {
    await api("/api/history", { method: "DELETE" });
    renderHistoryView();
  });

  el("btn-new-video").addEventListener("click", () => showView("intake"));
  el("btn-new-video-co").addEventListener("click", () => showView("intake"));
  el("btn-view-exports").addEventListener("click", () => renderExportsView().catch((e) => showError(e.message)));
  el("btn-close-exports").addEventListener("click", () => showView(state.lastViewBeforeOverlay));
  function renderTranscriptExplorer(query = "") {
    const list = el("transcript-list");
    const segs = state.currentJob?.segments || [];
    if (!list) return;
    list.innerHTML = "";
    const q = query.trim().toLowerCase();
    const matches = q ? segs.filter((s) => (s.text || "").toLowerCase().includes(q)) : segs;
    if (!matches.length) {
      list.innerHTML = `<div class="empty-panel">No transcript lines matched "${query}".</div>`;
      return;
    }
    matches.slice(0, 120).forEach((seg) => {
      const row = document.createElement("div");
      row.className = "transcript-row";
      row.innerHTML = `
        <div class="transcript-row-main">
          <div class="transcript-ts">${fmtTime(seg.start)} – ${fmtTime(seg.end)}</div>
          <div class="transcript-txt"></div>
        </div>
        <button class="btn btn-ghost btn-sm" type="button">+ Clip</button>
      `;
      row.querySelector(".transcript-txt").textContent = seg.text;
      row.querySelector(".transcript-row-main").addEventListener("click", () => {
        const v = el("clip-video");
        if (v && state.currentJob?.video_path) {
          v.currentTime = seg.start;
          v.play().catch(() => {});
        }
      });
      row.querySelector("button").addEventListener("click", async () => {
        if (!state.currentJob) return;
        try {
          const maxDur = state.currentJob.video_info?.duration || seg.end + 30;
          const endT = Math.min(maxDur, Math.max(seg.end + 10, seg.start + 30));
          const created = await api(`/api/jobs/${state.currentJob.id}/clips/custom`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ start: seg.start, end: endT }),
          });
          state.currentJob.clips.unshift(created);
          state.checkedClipIds.add(created.id);
          state.selectedClipId = created.id;
          renderCategoryFilterBar();
          renderClipList();
          renderActiveClip(true);
          setInspectorTab("clip");
          showNotice(`Created custom clip "${created.title}"`);
        } catch (err) { showError(err.message); }
      });
      list.appendChild(row);
    });
  }

  el("transcript-search")?.addEventListener("input", (e) => renderTranscriptExplorer(e.target.value));

  el("btn-dl-srt")?.addEventListener("click", () => {
    const clip = getSelectedClip();
    if (!clip || !state.currentJob) return;
    window.location.href = `/api/jobs/${state.currentJob.id}/clips/${clip.id}/subtitles?fmt=srt`;
  });

  el("btn-dl-vtt")?.addEventListener("click", () => {
    const clip = getSelectedClip();
    if (!clip || !state.currentJob) return;
    window.location.href = `/api/jobs/${state.currentJob.id}/clips/${clip.id}/subtitles?fmt=vtt`;
  });

  el("btn-copy-chapters")?.addEventListener("click", async () => {
    if (!state.currentJob) return;
    try {
      const res = await api(`/api/jobs/${state.currentJob.id}/chapters`);
      const ok = await copyTextSafe(res.text || "");
      sfx.play("coin");
      showNotice(ok ? `Copied ${res.chapters?.length || 0} YouTube chapters to clipboard!` : res.text);
    } catch (err) { showError(err.message); }
  });

  const syncSfxButton = () => {
    const b = el("btn-toggle-sfx");
    if (b) b.textContent = state.sfxEnabled ? "🔊 SFX On" : "🔇 SFX Off";
  };
  syncSfxButton();
  el("btn-toggle-sfx")?.addEventListener("click", () => {
    state.sfxEnabled = !state.sfxEnabled;
    localStorage.setItem("plotdrop_sfx", state.sfxEnabled ? "on" : "off");
    syncSfxButton();
    if (state.sfxEnabled) sfx.play("coin");
  });

  document.addEventListener("click", (e) => {
    if (e.target.closest("button, .tab-btn, .mode-btn, .cat-pill")) sfx.play("click");
  });

  el("btn-download-bundle")?.addEventListener("click", () => {
    if (!state.currentJob) return;
    sfx.play("coin");
    window.location.href = `/api/jobs/${state.currentJob.id}/download-bundle`;
  });

  el("btn-back-progress")?.addEventListener("click", async () => {
    const jobId = state.watchedJobId || state.currentJob?.id;
    stopEventStream();
    if (jobId) {
      sessionStorage.setItem("plotdrop_dismissed_job", jobId);
      api(`/api/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => {});
    }
    state.currentJob = null;
    state.selectedClipId = null;
    showView("intake");
  });

  async function loadAIRotation() {
    const box = el("ai-rotation-list");
    if (!box) return;
    try {
      const data = await api("/api/ai-rotation");
      if (el("set-auto-rotate")) el("set-auto-rotate").checked = data.auto_rotate_ai !== false;
      box.innerHTML = "";
      (data.profiles || []).forEach((prof, idx) => {
        const isActive = idx === data.active_index;
        const row = document.createElement("div");
        row.className = "transcript-row";
        row.innerHTML = `
          <div class="transcript-row-main">
            <div class="transcript-ts">${isActive ? "★ NEXT ACTIVE · " : ""}${prof.provider} · ${prof.model}</div>
            <div class="transcript-txt">${prof.name} ${prof.has_key || prof.provider === "heuristic" || prof.provider === "ollama" ? "(ready)" : "(needs API key)"}</div>
          </div>
          <label class="checkbox-row compact" style="margin:0;">
            <input type="checkbox" ${prof.enabled ? "checked" : ""} />
            <span>On</span>
          </label>
        `;
        row.querySelector("input").addEventListener("change", async (ev) => {
          data.profiles[idx].enabled = ev.target.checked;
          await api("/api/ai-rotation", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
          });
          loadAIRotation();
        });
        box.appendChild(row);
      });
    } catch { /* ignore */ }
  }

  el("btn-add-ai-profile")?.addEventListener("click", async () => {
    const provider = prompt("Provider (openai, gemini, anthropic, ollama, openai_compatible, heuristic):", "gemini");
    if (!provider) return;
    const model = prompt("Model name (e.g. gemini-2.0-flash, gpt-4o-mini, llama3.1):", "gemini-2.0-flash");
    if (!model) return;
    const apiKey = ["ollama", "heuristic"].includes(provider.trim().toLowerCase()) ? "" : (prompt("API Key (optional for local):", "") || "");
    const data = await api("/api/ai-rotation");
    data.profiles.push({
      id: `ai-${Date.now()}`,
      name: `${provider.trim()} (${model.trim()})`,
      provider: provider.trim().toLowerCase(),
      model: model.trim(),
      api_key: apiKey.trim(),
      base_url: "",
      enabled: true,
    });
    await api("/api/ai-rotation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    sfx.play("coin");
    loadAIRotation();
  });

  const DEFAULT_MODELS_BY_PROVIDER = {
    heuristic: "plotdrop-v2",
    openai: "gpt-4o-mini",
    gemini: "gemini-2.0-flash",
    anthropic: "claude-3-5-sonnet-latest",
    ollama: "llama3.1",
    openai_compatible: "llama-3.3-70b-versatile",
  };

  el("set-llm-provider")?.addEventListener("change", (e) => {
    const prov = e.target.value;
    const modelInput = el("set-llm-model");
    if (!modelInput) return;
    const cur = modelInput.value.trim();
    const isAnyDefault = !cur || Object.values(DEFAULT_MODELS_BY_PROVIDER).includes(cur);
    if (isAnyDefault && DEFAULT_MODELS_BY_PROVIDER[prov]) {
      modelInput.value = DEFAULT_MODELS_BY_PROVIDER[prov];
    }
  });

  el("btn-test-llm")?.addEventListener("click", async () => {
    const box = el("settings-test-result");
    if (!box) return;
    box.classList.remove("hidden");
    box.textContent = "Testing AI connection…";
    try {
      const res = await api("/api/settings/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          llm_provider: el("set-llm-provider").value,
          llm_model: el("set-llm-model").value,
          llm_api_key: el("set-llm-key").value || null,
          llm_base_url: el("set-llm-base").value,
          whisper_model: el("set-whisper-model").value,
          export_preset: el("set-export-preset").value,
          use_gpu_encoder: el("set-use-gpu").checked,
          auto_rotate_ai: el("set-auto-rotate") ? el("set-auto-rotate").checked : true,
        }),
      });
      box.textContent = `${res.ok ? "✓" : "✕"} ${res.message}`;
      if (res.ok) sfx.play("coin");
      else sfx.play("alert");
    } catch (err) {
      box.textContent = `✕ ${err.message}`;
      sfx.play("alert");
    }
  });

  el("btn-view-settings")?.addEventListener("click", async () => {
    try {
      const cfg = await api("/api/config");
      state.config = cfg;
      el("set-llm-provider").value = cfg.llm_provider || "heuristic";
      el("set-llm-model").value = cfg.llm_model || "plotdrop-v2";
      el("set-llm-key").value = "";
      el("set-llm-base").value = cfg.llm_base_url || "";
      el("set-whisper-model").value = cfg.whisper_model || "base";
      el("set-export-preset").value = cfg.export_preset || "veryfast";
      el("set-use-gpu").checked = cfg.use_gpu_encoder !== false;
      el("set-gpu-detected").textContent = `detected: ${cfg.gpu_encoder || "libx264"}`;
      el("settings-test-result")?.classList.add("hidden");
      await loadAIRotation();
      showView("settings");
    } catch (err) { showError(err.message); }
  });

  el("btn-close-settings")?.addEventListener("click", () => showView(state.lastViewBeforeOverlay));

  el("form-settings")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const cfg = await api("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          llm_provider: el("set-llm-provider").value,
          llm_model: el("set-llm-model").value,
          llm_api_key: el("set-llm-key").value || null,
          llm_base_url: el("set-llm-base").value,
          whisper_model: el("set-whisper-model").value,
          export_preset: el("set-export-preset").value,
          use_gpu_encoder: el("set-use-gpu").checked,
          auto_rotate_ai: el("set-auto-rotate") ? el("set-auto-rotate").checked : true,
        }),
      });
      state.config = cfg;
      const cpuInfo = cfg.cpu_count ? `${cfg.cpu_count}c/${cfg.whisper_workers || 1}w` : "";
      el("llm-status").textContent = cfg.llm_configured
        ? `${cfg.llm_provider} · ${cfg.llm_model} · whisper:${cfg.whisper_model}${cpuInfo ? " (" + cpuInfo + ")" : ""}`
        : `Local AI + Heuristic · whisper:${cfg.whisper_model}${cpuInfo ? " (" + cpuInfo + ")" : ""}`;
      await loadAIRotation();
      sfx.play("coin");
      showNotice("Settings saved to .env and applied live!");
      showView(state.lastViewBeforeOverlay);
    } catch (err) { showError(err.message); }
  });

  el("btn-view-history").addEventListener("click", () => renderHistoryView().catch((e) => showError(e.message)));
  el("btn-close-history").addEventListener("click", () => showView(state.lastViewBeforeOverlay));
  el("btn-close-analysis")?.addEventListener("click", () => showView(state.lastViewBeforeOverlay));
  el("btn-copy-analysis")?.addEventListener("click", async () => {
    const job = state.currentJob;
    if (!job?.content_analysis) return;
    const ca = job.content_analysis;
    const reportText = [
      `PlotDrop Full Content Analysis — ${job.video_info?.title || job.source_label}`,
      `Viral Score: ${ca.viral_score}/100 | Hook Score: ${ca.hook_score}/100 | Vocab Richness: ${ca.vocab_richness_pct}%`,
      `Words: ${ca.total_words} | WPM: ${ca.speaking_wpm} (${ca.pacing_label}) | Speech: ${ca.speech_ratio_pct}% | Fillers: ${ca.filler_count}`,
      `Insight: ${ca.summary_insight}`,
      `Categories: ${Object.entries(ca.category_breakdown || {}).map(([k, v]) => `${k} (${v})`).join(", ")}`,
      `Recommendations: ${(ca.recommendations || []).join(" | ")}`,
      `Keywords: ${(ca.top_keywords || []).join(", ")}`,
    ].join("\n");
    const ok = await copyTextSafe(reportText);
    if (ok) { sfx.play("coin"); showNotice("Copied full content analysis report!"); }
    else showError("Clipboard copy failed.");
  });

  loadBootstrap();
})();
