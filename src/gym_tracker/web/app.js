(() => {
  "use strict";

  const el = (id) => document.getElementById(id);

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (v == null || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else if (k in node && !k.includes("-")) node[k] = v;
        else node.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const ch of children.flat()) {
      if (ch == null || ch === false) continue;
      node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
    }
    return node;
  }

  const GATE_LABELS = {
    max_wrist_rel: "hands too low",
    min_wrist_rel: "hands too high",
    max_lower_wrist_rel: "one hand too low",
    max_wrist_asym: "uneven hands",
    min_trunk: "torso leaned too far forward",
    max_trunk: "torso too upright",
    not_lying: "not lying horizontal",
    not_leaning: "not hinged forward enough",
    min_knee_angle: "knees bent too much",
  };

  const JOINT_LABELS = {
    person_not_detected: "No person detected — step into camera view",
    hips: "Step back — hips not in frame",
    shoulders: "Adjust camera — shoulders not in frame",
    wrists: "Keep wrists visible in frame",
    matched_shoulder_and_hip: "Step back so shoulder and hip are both visible",
  };

  const S = {
    data: null,
    exercises: [],
    exById: new Map(),
    exVersion: -1,
    routines: [],
    clips: [],
    selectedClipId: null,
    clipReport: null,
    clipOverlay: true,
    clipPlaying: false,
    clipTime: 0,
    clipDur: 0,
    clipSpeed: 1,
    clipPlayWall0: 0,
    clipPlayClip0: 0,
    clipRev: 0,
    tab: "live",
    userPickedTab: false,
    livePaused: false,
    drawMode: false,
    drawStart: null,
    drawRect: null,
    soundOn: true,
    audioCtx: null,
    lastBeepRep: 0,
    lastBeepSetId: null,
    lastLoggedId: null,
    restDismissedFor: null,
    lastLogTargetSig: "",
    lastLogSetId: "",
    lastTallySig: "",
    lastPlateSig: "",
    editingSet: null,
    truthTarget: null,
    weightSyncTimer: null,
    weightSyncDirty: false,
    queuedRoutine: null,
    sse: null,
    reconnectTimer: null,
    scrubTimer: null,
  };

  const selectedClip = () => S.clips.find((c) => c.clip === S.selectedClipId) || null;
  const currentBarExerciseId = () => {
    if (S.tab === "clip" && selectedClip()?.exercise_id) return selectedClip().exercise_id;
    const active = S.data?.workout?.active_set;
    if (active) return active.exercise_id;
    return S.data?.free_exercise_id || el("live-exercise").value || S.exercises[0]?.id || null;
  };

  function showToast(msg, kind = "info") {
    const region = el("toast-region");
    const node = h("div", { class: `toast ${kind}`, role: kind === "err" ? "alert" : "status" }, msg);
    region.append(node);
    while (region.children.length > 3) region.firstElementChild.remove();
    setTimeout(() => node.remove(), kind === "err" ? 5500 : 3200);
  }

  function formatErr(payload, fallback) {
    if (!payload) return fallback;
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) {
      return payload.detail.map((d) => `${(d.loc || []).slice(-1)[0] || "field"}: ${d.msg || d}`).join("; ");
    }
    return fallback;
  }

  async function api(url, method = "GET", body = undefined, opts = {}) {
    const headers = {};
    let payload = body;
    if (body !== undefined && !(body instanceof Blob) && !(body instanceof File)) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body);
    } else if (body instanceof Blob || body instanceof File) {
      headers["Content-Type"] = "application/octet-stream";
    }
    const res = await fetch(url, { method, headers, body: payload, credentials: "same-origin" });
    const data = await res.json().catch(() => null);
    if (res.status === 401 && !opts.skipAuthModal) {
      clearPrivateState();
      openAuthModal();
      throw new Error("Unauthorized");
    }
    if (!res.ok) {
      const msg = formatErr(data, `Request failed (${res.status})`);
      if (!opts.silentErr) showToast(msg, "err");
      throw new Error(msg);
    }
    return data;
  }

  async function withBusy(btn, busyText, fn) {
    const orig = btn.textContent;
    btn.disabled = true;
    if (busyText) btn.textContent = busyText;
    try {
      return await fn();
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function beep(freq = 640, dur = 0.11, gain = 0.12) {
    if (!S.soundOn) return;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!S.audioCtx) S.audioCtx = new Ctx();
      if (S.audioCtx.state === "suspended") S.audioCtx.resume().catch(() => {});
      const now = S.audioCtx.currentTime;
      const osc = S.audioCtx.createOscillator();
      const g = S.audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now);
      g.gain.setValueAtTime(gain, now);
      g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(g).connect(S.audioCtx.destination);
      osc.start(now);
      osc.stop(now + dur + 0.01);
    } catch (_) {}
  }

  // --- Auth & privacy scrubbing ---
  function openAuthModal() {
    const dlg = el("auth-dialog");
    el("auth-error").hidden = true;
    el("auth-token-input").value = "";
    if (!dlg.open) dlg.showModal();
    el("auth-token-input").focus();
  }

  function detachLiveStream() {
    const im = el("live-img");
    im.removeAttribute("src");
    im.hidden = true;
  }

  function stopClipStream() {
    S.clipPlaying = false;
    updatePlayIcon();
    const im = el("clip-img");
    if (im.getAttribute("src")?.includes("stream.mjpeg")) {
      im.removeAttribute("src");
    }
  }

  function clearPrivateState() {
    if (S.sse) { S.sse.close(); S.sse = null; }
    clearTimeout(S.reconnectTimer);
    clearTimeout(S.weightSyncTimer);
    S.data = null;
    S.clips = [];
    S.selectedClipId = null;
    S.clipReport = null;
    S.lastLogTargetSig = "";
    S.lastTallySig = "";
    S.lastPlateSig = "";
    detachLiveStream();
    stopClipStream();
    el("clip-img").removeAttribute("src");
    el("clip-img").hidden = true;
    const fz = el("live-freeze");
    fz.hidden = true;
    fz.getContext("2d")?.clearRect(0, 0, fz.width, fz.height);
    el("clip-list").replaceChildren();
    el("history-list").replaceChildren();
    el("cal-report").hidden = true;
    el("score-active").hidden = true;
    el("score-free").hidden = false;
    el("free-big").textContent = "0";
    el("free-last").hidden = true;
    el("plate-band").hidden = true;
    el("hdr-camera").textContent = "Camera: --";
    el("hdr-pose").textContent = "Pose: --";
    el("build-name").value = "";
    el("builder-rows").replaceChildren();
  }

  // --- Stage & Tabs ---
  function mediaRect() {
    const stage = el("stage");
    const box = stage.getBoundingClientRect();
    let nw = 16, nh = 9;
    if (S.tab === "clip") {
      const im = el("clip-img");
      if (im.naturalWidth > 0) { nw = im.naturalWidth; nh = im.naturalHeight; }
    } else if (S.livePaused && el("live-freeze").width > 0) {
      nw = el("live-freeze").width; nh = el("live-freeze").height;
    } else {
      const im = el("live-img");
      if (im.naturalWidth > 0) { nw = im.naturalWidth; nh = im.naturalHeight; }
    }
    const scale = Math.min(box.width / nw, box.height / nh);
    const w = nw * scale, hgt = nh * scale;
    return { x: (box.width - w) / 2, y: (box.height - hgt) / 2, w, h: hgt };
  }

  function renderSavedRoiBox() {
    const box = el("roi-saved");
    const exId = currentBarExerciseId();
    const spec = S.exById.get(exId);
    const hasStageMedia = S.tab === "clip" ? !el("clip-img").hidden : (!el("live-img").hidden || !el("live-freeze").hidden);
    const bakedOnOverlay = S.tab === "clip" && S.clipOverlay && !S.drawMode;
    if (!spec || spec.category !== "barbell" || !spec.bar_roi || !hasStageMedia || bakedOnOverlay) {
      box.classList.remove("show");
      return;
    }
    const [x0, y0, x1, y1] = spec.bar_roi;
    const r = mediaRect();
    if (r.w < 20 || r.h < 20) { box.classList.remove("show"); return; }
    Object.assign(box.style, {
      left: `${r.x + x0 * r.w}px`,
      top: `${r.y + y0 * r.h}px`,
      width: `${(x1 - x0) * r.w}px`,
      height: `${(y1 - y0) * r.h}px`,
    });
    el("roi-saved-tag").textContent = `${spec.label} · ${spec.bar_mode}`;
    box.classList.add("show");
  }

  function updateStageButtons() {
    const exId = currentBarExerciseId();
    const spec = S.exById.get(exId);
    const isBarbell = Boolean(spec && spec.category === "barbell");
    const clip = selectedClip();
    el("btn-overlay-toggle").hidden = !(S.tab === "clip" && clip);
    el("btn-overlay-toggle").setAttribute("aria-pressed", String(S.clipOverlay));
    el("btn-overlay-toggle").textContent = S.clipOverlay ? "Pose Overlay: On" : "Pose Overlay: Off";
    el("btn-draw-roi").hidden = !isBarbell || (S.tab === "clip" && !clip) || (S.tab === "live" && S.data?.camera?.status !== "live");
  }

  function syncLiveStream() {
    const camLive = S.data?.camera?.status === "live" || S.data?.camera?.status === "reconnecting";
    const im = el("live-img");
    const fz = el("live-freeze");
    if (S.tab !== "live" || !camLive || S.livePaused || document.hidden) {
      detachLiveStream();
      if (S.tab === "live" && S.livePaused && fz.width > 0) {
        fz.hidden = false;
        el("stage-empty").hidden = true;
      }
      return;
    }
    fz.hidden = true;
    el("stage-empty").hidden = true;
    im.hidden = false;
    if (!im.getAttribute("src")) im.src = `./api/preview.mjpeg?t=${Date.now()}`;
  }

  function switchTab(tab, userInitiated = false) {
    if (userInitiated) S.userPickedTab = true;
    if (S.drawMode) exitDrawMode(false);
    S.tab = tab;
    el("tab-live").setAttribute("aria-pressed", String(tab === "live"));
    el("tab-clip").setAttribute("aria-pressed", String(tab === "clip"));
    el("live-controls").hidden = tab !== "live";
    el("clip-controls").hidden = tab !== "clip";
    if (tab === "live") {
      stopClipStream();
      el("clip-img").hidden = true;
      el("cal-report").hidden = true;
      const cam = S.data?.camera;
      const camActive = cam && (cam.status === "live" || cam.status === "reconnecting");
      el("stage-empty").hidden = Boolean(camActive || S.livePaused);
      if (!camActive) {
        el("stage-empty-title").textContent = cam?.status === "disabled" ? "Camera disabled (--camera none)" : "Camera unavailable";
        el("stage-empty-desc").textContent = cam?.error || "Connect a webcam or switch to Clip Player to inspect uploaded videos.";
      }
      syncLiveStream();
    } else {
      detachLiveStream();
      el("live-freeze").hidden = true;
      const clip = selectedClip();
      el("stage-empty").hidden = Boolean(clip);
      el("clip-img").hidden = !clip;
      el("cal-report").hidden = !(clip && S.clipReport);
      if (!clip) {
        el("stage-empty-title").textContent = "No clip selected";
        el("stage-empty-desc").textContent = "Upload a video below or record one from Live Camera.";
      } else {
        showClipFrame(S.clipTime);
      }
    }
    updateStageButtons();
    syncBarDrawer();
    renderSavedRoiBox();
  }

  function toggleLivePause(forcePause = null) {
    const want = forcePause === null ? !S.livePaused : Boolean(forcePause);
    if (want === S.livePaused) return;
    const im = el("live-img");
    const fz = el("live-freeze");
    if (want && im.naturalWidth > 0) {
      fz.width = im.naturalWidth;
      fz.height = im.naturalHeight;
      fz.getContext("2d").drawImage(im, 0, 0);
      fz.hidden = false;
    } else {
      fz.hidden = true;
    }
    S.livePaused = want;
    el("btn-live-pause").textContent = want ? "Resume" : "Pause";
    syncLiveStream();
    renderSavedRoiBox();
  }

  // --- Codec-free Clip Player (frame.jpg + stream.mjpeg) ---
  function clipQuery(extra) {
    const clip = selectedClip();
    if (!clip) return "";
    const p = new URLSearchParams({
      clip: clip.clip,
      overlay: S.clipOverlay ? "1" : "0",
      exercise_id: clip.exercise_id || "",
      rev: String(S.clipRev),
      ...extra,
    });
    return p.toString();
  }

  function updatePlayIcon() {
    el("play-icon-path").setAttribute("d", S.clipPlaying ? "M6 4H10V20H6ZM14 4H18V20H14Z" : "M6 3L21 12L6 21Z");
    el("btn-play").setAttribute("aria-label", S.clipPlaying ? "Pause" : "Play");
  }

  function updatePlayheadUI(t) {
    const dur = Math.max(S.clipDur, 0.01);
    const pct = Math.max(0, Math.min(1, t / dur));
    el("played-rect").setAttribute("width", String(pct * 1000));
    el("playhead").style.insetInlineStart = `${pct * 100}%`;
    el("scrub-range").value = String(Math.round(pct * 1000));
    el("time-cur").textContent = fmtTime(t);
    el("time-dur").textContent = fmtTime(S.clipDur);
  }

  function showClipFrame(t) {
    const clip = selectedClip();
    if (!clip) return;
    stopClipStream();
    S.clipTime = Math.max(0, S.clipDur > 0 ? Math.min(S.clipDur, t) : t);
    updatePlayheadUI(S.clipTime);
    const im = el("clip-img");
    im.hidden = false;
    el("stage-empty").hidden = true;
    im.src = `./api/calibration/frame.jpg?${clipQuery({ t: S.clipTime.toFixed(3) })}`;
  }

  function playClipFrom(t) {
    const clip = selectedClip();
    if (!clip) return;
    const startT = t >= Math.max(0, S.clipDur - 0.15) ? 0 : Math.max(0, t);
    S.clipTime = startT;
    S.clipPlayClip0 = startT;
    S.clipPlayWall0 = 0;
    S.clipPlaying = true;
    updatePlayIcon();
    updatePlayheadUI(startT);
    const im = el("clip-img");
    im.hidden = false;
    el("stage-empty").hidden = true;
    im.src = `./api/calibration/stream.mjpeg?${clipQuery({
      start: startT.toFixed(3),
      speed: String(S.clipSpeed),
      ts: String(Date.now()),
    })}`;
  }

  function renderWaveform(timeline) {
    const wave = timeline?.wave || [];
    S.clipDur = Number(timeline?.duration_s || 0);
    if (wave.length >= 2) {
      const pts = wave.map((v, i) => {
        const x = ((i / (wave.length - 1)) * 1000).toFixed(1);
        const y = (54 - Math.max(0, Math.min(1, v)) * 46).toFixed(1);
        return `${x} ${y}`;
      });
      const d = `M0 56 L${pts.join(" L")} L1000 56 Z`;
      el("wave-bg").setAttribute("d", d);
      el("wave-fg").setAttribute("d", d);
    } else {
      el("wave-bg").setAttribute("d", "M0 44H1000V56H0Z");
      el("wave-fg").setAttribute("d", "M0 44H1000V56H0Z");
    }
    const marks = el("rep-marks");
    marks.replaceChildren();
    const reps = timeline?.rep_times_s || [];
    if (reps.length) {
      marks.append(h("span", { class: "status-muted" }, "Jump to rep:"));
      reps.forEach((ts, idx) => {
        marks.append(
          h(
            "button",
            {
              type: "button",
              class: "rep-mark",
              onclick: () => showClipFrame(Math.max(0, ts - 0.6)),
            },
            String(idx + 1),
          ),
        );
      });
    }
    const hasClip = Boolean(selectedClip());
    el("btn-play").disabled = !hasClip;
    el("scrub-range").disabled = !hasClip || S.clipDur <= 0;
    el("btn-step-back").hidden = !hasClip;
    el("btn-step-fwd").hidden = !hasClip;
    el("btn-speed").hidden = !hasClip;
    el("btn-fullscreen").hidden = !hasClip;
    updatePlayheadUI(S.clipTime);
  }

  async function openClip(clipObj, { autoPlay = false, forceRetest = false } = {}) {
    S.selectedClipId = clipObj.clip;
    S.clipTime = 0;
    S.clipRev += 1;
    switchTab("clip", true);
    renderClipList();
    el("clip-caption").textContent = `${S.exById.get(clipObj.exercise_id)?.label || clipObj.exercise_id} · ${clipObj.name}`;
    el("cal-job-status").textContent = "Analyzing...";
    showClipFrame(0);
    try {
      const rep = await api("./api/calibration/replay", "POST", {
        clip: clipObj.clip,
        exercise_id: clipObj.exercise_id,
      });
      if (S.selectedClipId !== clipObj.clip) return;
      S.clipReport = rep;
      renderCalibrationReport(rep, clipObj);
      renderWaveform(rep.timeline);
      S.clipRev += 1;
      if (autoPlay) playClipFrom(0);
      else showClipFrame(S.clipTime);
      el("cal-job-status").textContent = "Ready";
    } catch (_) {
      el("cal-job-status").textContent = "Error";
    }
  }

  function renderCalibrationReport(rep, clipObj) {
    const box = el("cal-report");
    box.hidden = false;
    const pill = el("rep-pill");
    if (rep.exact_match === true) {
      pill.className = "pill ok";
      pill.textContent = "Exact match";
    } else if (rep.exact_match === false) {
      pill.className = "pill err";
      pill.textContent = "Mismatch";
    } else {
      pill.className = "pill info";
      pill.textContent = "Analyzed";
    }
    const counted = (rep.actual_reps || []).join(", ") || "0";
    el("rep-counted").textContent = `${counted} counted`;
    el("rep-truth").textContent = rep.expected_reps != null ? `/ ${rep.expected_reps.join(", ")} true` : "(no true count set)";

    const sets = (rep.accepted_sets || []).map(
      (w, i) => `Set ${i + 1}: ${w.reps} reps (${w.start_s}s-${w.end_s}s, ${w.count_method}${w.notes ? `, ${w.notes}` : ""})`,
    );
    const rej = (rep.rejected_windows || []).map(
      (w) => `ignored (${w.reps}): ${w.rejected_reason}${w.notes ? ` [${w.notes}]` : ""}`,
    );
    const barDiag = rep.bar_diagnostics
      ? `bar frames=${rep.bar_diagnostics.frames_bar_detected}, travel=${rep.bar_diagnostics.max_bar_travel}`
      : "";
    el("rep-details").textContent = [sets.join(" | ") || "No sets accepted", rej.join("; "), barDiag]
      .filter(Boolean)
      .join(" · ");

    const gates = Object.entries(rep.posture_gate_failures || {})
      .map(([k, v]) => (GATE_LABELS[k] ? `${GATE_LABELS[k]} (${k}: ${v})` : `${k}: ${v}`))
      .join(", ");
    const miss = Object.entries(rep.missing_joints || {})
      .map(([k, v]) => `${k}: ${v}`)
      .join(", ");
    el("rep-gates").textContent = [
      gates ? `Posture filters (incl. walk-up/away): ${gates}` : "Zero posture filter rejections.",
      miss ? `Missing joints: ${miss}` : "",
    ]
      .filter(Boolean)
      .join(" · ");

    const traceRel = `calibration/${clipObj.clip.replace(/\.[^.]+$/, ".poses.jsonl")}`;
    el("rep-cmd").textContent = `gym-tracker calibrate replay "${traceRel}" --exercise ${clipObj.exercise_id} --json`;

    const zone = rep.suggested_lift_zone_x;
    el("btn-apply-zone").hidden = !zone;
    if (zone) el("btn-apply-zone").textContent = `Save Lift Zone [${zone.join(", ")}]`;
  }

  // --- Barbell ROI Drawing ---
  let liveWasPausedBeforeDraw = false;

  function enterDrawMode() {
    const exId = currentBarExerciseId();
    const spec = S.exById.get(exId);
    if (!spec || spec.category !== "barbell") {
      showToast("Barbell Area only applies to barbell exercises.", "info");
      return;
    }
    S.drawMode = true;
    S.drawStart = null;
    S.drawRect = null;
    if (S.tab === "live") {
      liveWasPausedBeforeDraw = S.livePaused;
      toggleLivePause(true);
    } else if (selectedClip()) {
      stopClipStream();
      // Always draw on clean raw frame so the baked HUD never covers the top of the bar path.
      const prevOv = S.clipOverlay;
      S.clipOverlay = false;
      showClipFrame(S.clipTime);
      S.clipOverlay = prevOv;
    }
    el("draw-banner-text").textContent = `Drag a box around where the barbell moves for ${spec.label}.`;
    el("roi-draw-layer").hidden = false;
    el("roi-drag").classList.remove("show");
    renderSavedRoiBox();
  }

  function exitDrawMode(restoreLive = true) {
    S.drawMode = false;
    S.drawStart = null;
    S.drawRect = null;
    el("roi-draw-layer").hidden = true;
    el("roi-drag").classList.remove("show");
    if (restoreLive && S.tab === "live" && !liveWasPausedBeforeDraw) {
      toggleLivePause(false);
    }
    if (S.tab === "clip" && selectedClip()) {
      showClipFrame(S.clipTime);
    }
    renderSavedRoiBox();
  }

  async function saveBarPatch(exId, patch) {
    const updated = await api(`./api/exercises/${encodeURIComponent(exId)}`, "PATCH", patch);
    S.exById.set(updated.id, updated);
    S.exercises = S.exercises.map((x) => (x.id === updated.id ? updated : x));
    syncBarDrawer();
    renderSavedRoiBox();
    showToast(`Saved barbell settings for ${updated.label}.`, "ok");
    if (S.tab === "clip" && selectedClip()?.exercise_id === exId) {
      await openClip(selectedClip(), { forceRetest: true });
    }
  }

  function syncBarDrawer() {
    const sel = el("roi-exercise");
    const exId = currentBarExerciseId();
    const barbellExs = S.exercises.filter((x) => x.category === "barbell");
    if (!barbellExs.length) { el("bar-drawer").hidden = true; return; }
    el("bar-drawer").hidden = false;
    const targetId = barbellExs.some((x) => x.id === exId) ? exId : (sel.value || barbellExs[0].id);
    if (sel.value !== targetId && barbellExs.some((x) => x.id === targetId)) sel.value = targetId;
    const spec = S.exById.get(sel.value) || barbellExs[0];
    const hasBar = Boolean(spec?.bar_roi);
    el("bar-badge").textContent = hasBar ? `Barbell (${spec.bar_mode})` : "Pose only";
    el("bar-badge").className = hasBar ? "pill warn" : "pill";
    el("bar-mode-select").value = hasBar ? spec.bar_mode : "pose";
    el("bar-polarity-select").value = spec?.bar_polarity || "auto";
    el("bar-pol-wrap").hidden = !hasBar;
    el("bar-roi-row").hidden = el("bar-mode-select").value === "pose";
    el("roi-coords").textContent = hasBar
      ? `Area: [${spec.bar_roi.join(", ")}] · ${spec.bar_polarity}`
      : "Area: not set — click Draw Barbell Area";
  }

  // --- Exercise dropdowns, routines & session builder ---
  function syncExerciseOptions() {
    const selects = [el("live-exercise"), el("cal-exercise"), el("roi-exercise")];
    for (const sel of selects) {
      const prev = sel.value;
      const list = sel.id === "roi-exercise" ? S.exercises.filter((x) => x.category === "barbell") : S.exercises;
      sel.replaceChildren(...list.map((x) => h("option", { value: x.id }, x.label)));
      if (prev && list.some((x) => x.id === prev)) sel.value = prev;
    }
    if (S.data?.free_exercise_id && S.exById.has(S.data.free_exercise_id)) {
      el("live-exercise").value = S.data.free_exercise_id;
    }
    // Sync existing builder rows without clobbering user selections.
    for (const row of el("builder-rows").children) {
      const sel = row.querySelector("select");
      if (!sel) continue;
      const prev = sel.value;
      sel.replaceChildren(...S.exercises.map((x) => h("option", { value: x.id }, x.label)));
      if (S.exById.has(prev)) sel.value = prev;
    }
    if (!el("builder-rows").children.length && S.exercises.length) {
      addBuilderRow();
    }
    if (S.queuedRoutine) {
      const q = S.queuedRoutine;
      S.queuedRoutine = null;
      window.loadSessionIntoBuilder(q);
    }
    syncBarDrawer();
    updateStageButtons();
  }

  function addBuilderRow(preset = {}) {
    if (!S.exercises.length) return;
    const exId = preset.exercise_id && S.exById.has(preset.exercise_id) ? preset.exercise_id : S.exercises[0].id;
    const spec = S.exById.get(exId);
    const unit = S.data?.units?.weight || "kg";
    let customRest = preset.rest_s != null;

    const sel = h("select", { class: "field-input", "aria-label": "Exercise" }, S.exercises.map((x) => h("option", { value: x.id }, x.label)));
    sel.value = exId;
    const setsIn = h("input", { class: "field-input", type: "number", min: 1, max: 30, value: preset.sets ?? 3, placeholder: "Sets", "aria-label": "Sets" });
    const repsIn = h("input", { class: "field-input", type: "number", min: 0, max: 500, value: preset.target_reps ?? 8, placeholder: "Reps", "aria-label": "Reps" });
    const wtIn = h("input", { class: "field-input", type: "number", step: "any", min: 0, max: 2000, value: preset.target_weight ?? "", placeholder: unit, "aria-label": `Weight (${unit})` });
    const restIn = h("input", { class: "field-input", type: "number", min: 0, max: 3600, value: preset.rest_s ?? (spec?.default_rest_s ?? 90), placeholder: "Rest", "aria-label": "Rest seconds" });
    restIn.addEventListener("input", () => { customRest = true; });
    sel.addEventListener("change", () => {
      const sp = S.exById.get(sel.value);
      if (sp && !customRest) restIn.value = String(sp.default_rest_s ?? 90);
    });
    const rm = h("button", { type: "button", class: "btn sm", "aria-label": "Remove row", onclick: () => row.remove() }, "×");
    const row = h(
      "div",
      { class: "builder-row" },
      h("div", { class: "builder-top" }, sel, rm),
      h(
        "div",
        { class: "builder-fields" },
        h("label", { class: "builder-field" }, h("span", null, "Sets"), setsIn),
        h("label", { class: "builder-field" }, h("span", null, "Reps"), repsIn),
        h("label", { class: "builder-field" }, h("span", null, `Weight (${unit})`), wtIn),
        h("label", { class: "builder-field" }, h("span", null, "Rest (s)"), restIn),
      ),
    );
    el("builder-rows").append(row);
  }

  window.loadSessionIntoBuilder = function loadSessionIntoBuilder(session) {
    if (!session || !Array.isArray(session.items) || !session.items.length) return;
    if (!S.exercises.length) { S.queuedRoutine = session; return; }
    el("build-name").value = session.name || "";
    el("builder-rows").replaceChildren();
    for (const item of session.items) addBuilderRow(item);
    showToast(`Loaded "${session.name || "Routine"}" into Build Session.`, "ok");
  };

  function renderRoutines() {
    const bar = el("routine-bar");
    bar.replaceChildren();
    if (!S.routines.length) { bar.hidden = true; return; }
    bar.hidden = false;
    for (const r of S.routines) {
      bar.append(h("button", { type: "button", class: "btn sm", onclick: () => window.loadSessionIntoBuilder(r) }, r.name));
    }
  }

  // --- Scoreboard, Rest Timer & Plate Loader ---
  function restUiState(workout) {
    if (!workout || !workout.active_set || !workout.rest_deadline_unix || !workout.last_logged_set) {
      return { resting: false, showGo: false, rem: 0, key: null };
    }
    const key = workout.last_logged_set.id;
    if (S.restDismissedFor === key) return { resting: false, showGo: false, rem: 0, key };
    const rem = Math.ceil(workout.rest_deadline_unix - Date.now() / 1000);
    return { resting: rem > 0, showGo: rem <= 0 && rem >= -15, rem: Math.max(0, rem), key };
  }

  function renderPlates(weight, unit, isBarbell) {
    const band = el("plate-band");
    if (!isBarbell || weight == null || !Number.isFinite(weight) || weight <= 0) {
      band.hidden = true;
      S.lastPlateSig = "";
      return;
    }
    const sig = `${weight}:${unit}`;
    band.hidden = false;
    if (sig === S.lastPlateSig) return;
    S.lastPlateSig = sig;
    const barW = unit === "lb" ? 45 : 20;
    const sizes = unit === "lb"
      ? [[45, "#dc2626", 54, 12], [35, "#2563eb", 50, 11], [25, "#eab308", 44, 10], [10, "#16a34a", 36, 9], [5, "#e5e7eb", 30, 8], [2.5, "#6b7280", 24, 7]]
      : [[25, "#dc2626", 54, 12], [20, "#2563eb", 54, 11], [15, "#eab308", 46, 10], [10, "#16a34a", 40, 9], [5, "#e5e7eb", 32, 8], [2.5, "#6b7280", 26, 7], [1.25, "#9ca3af", 22, 6]];
    const perSide = Math.max(0, (weight - barW) / 2);
    let rem = perSide;
    const chosen = [];
    for (const [pw, color, hgt, wdt] of sizes) {
      while (rem + 1e-4 >= pw && chosen.length < 10) {
        chosen.push([pw, color, hgt, wdt]);
        rem -= pw;
      }
    }
    el("bar-plates").replaceChildren(
      ...chosen.map(([, color, hgt, wdt]) => h("span", { class: "plate", style: { background: color, height: `${hgt}px`, width: `${wdt}px` } })),
    );
    const loaded = barW + 2 * chosen.reduce((sum, c) => sum + c[0], 0);
    const under = Number((weight - loaded).toFixed(2));
    if (chosen.length) {
      const platesStr = `Each side: ${chosen.map((c) => c[0]).join(" + ")} ${unit}`;
      el("plate-load-text").textContent = under >= 0.05
        ? `${platesStr} (${loaded} ${unit}, ${under} ${unit} under)`
        : platesStr;
    } else if (weight < barW) {
      el("plate-load-text").textContent = `Total: ${weight} ${unit} (below ${barW} ${unit} bar)`;
    } else if (under >= 0.05) {
      el("plate-load-text").textContent = `Empty bar (${barW} ${unit}, ${under} ${unit} under)`;
    } else {
      el("plate-load-text").textContent = "Empty bar";
    }
    el("plate-bar-text").textContent = `${barW} ${unit} bar`;
  }

  function detectorHintText(det, camStatus) {
    if (camStatus === "disabled") return "Manual mode (--camera none)";
    if (camStatus !== "live") return "Waiting for camera...";
    if (!det) return "Camera tracking disabled for this exercise";
    if (det.missing_joints?.length) {
      return JOINT_LABELS[det.missing_joints[0]] || `Missing: ${det.missing_joints.join(", ")}`;
    }
    if (det.posture_fails?.length && !det.armed) {
      const first = det.posture_fails[0];
      return `Waiting for posture: ${GATE_LABELS[first] || first}`;
    }
    if (det.armed || det.reps) return `Tracking: ${det.tracking_mode} · counting`;
    if (det.reason === "awaiting_bar_unrack") return `Tracking: ${det.tracking_mode} · unrack bar to begin`;
    return `Tracking: ${det.tracking_mode} · ready`;
  }

  function renderScoreboard(data) {
    const w = data.workout;
    const det = data.detector;
    const unit = data.units?.weight || "kg";
    el("log-wt-lbl").textContent = `Weight (${unit})`;

    if (!w) {
      el("score-active").hidden = true;
      el("score-free").hidden = false;
      const spec = S.exById.get(data.free_exercise_id);
      el("free-ex-name").textContent = spec?.label || "Live Counter";
      const liveReps = det?.reps ?? 0;
      el("free-big").textContent = String(liveReps);
      el("free-side").textContent = liveReps === 1 ? "live rep" : "live reps";
      el("free-hint").textContent = detectorHintText(det, data.camera?.status);
      const last = data.free_last_set;
      el("free-last").hidden = !last;
      if (last) el("free-last").textContent = `Last set: ${last.reps} reps (${last.method})`;
      renderPlates(null, unit, false);
      if (det?.reps && det.reps > S.lastBeepRep && S.lastBeepSetId === "free") beep(660, 0.09);
      S.lastBeepSetId = "free";
      S.lastBeepRep = det?.reps || 0;
      return;
    }

    el("score-free").hidden = true;
    el("score-active").hidden = false;
    const active = w.active_set;

    if (!active) {
      const logged = w.sets.filter((s) => s.status === "logged").length;
      const skipped = w.sets.filter((s) => s.status === "skipped").length;
      el("score-kicker").textContent = w.name;
      el("score-set-pos").textContent = `${logged}/${w.sets.length} logged`;
      el("score-ex-name").textContent = skipped ? `Complete (${logged} logged, ${skipped} skipped)` : "Session Complete";
      el("score-big").textContent = String(logged);
      el("score-side").textContent = "sets done";
      el("score-tally").replaceChildren();
      el("score-ledger").replaceChildren();
      el("log-form").hidden = false;
      el("btn-log").hidden = true;
      el("btn-skip").hidden = true;
      el("btn-end-rest").hidden = true;
      el("btn-add-set").hidden = false;
      el("score-event").textContent = "Click Finish to save to Recent Workouts, or + Set to keep lifting.";
      renderPlates(null, unit, false);
      return;
    }

    el("btn-log").hidden = false;
    el("btn-skip").hidden = false;
    el("btn-add-set").hidden = false;
    const spec = S.exById.get(active.exercise_id);
    const rst = restUiState(w);
    const isResting = rst.resting && !(det && (det.armed || det.reps));
    el("btn-end-rest").hidden = !(rst.resting || rst.showGo);

    const setIndex = w.sets.findIndex((s) => s.id === active.id) + 1;
    el("score-kicker").textContent = isResting ? "Rest Timer" : "Active Set";
    el("score-set-pos").textContent = `Set ${setIndex} of ${w.sets.length}`;
    el("score-ex-name").textContent = spec?.label || active.exercise_id;

    const liveReps = det?.reps ?? 0;
    const target = active.target_reps ?? 0;
    if (isResting) {
      el("score-big").textContent = fmtTime(rst.rem);
      el("score-side").textContent = "rest";
    } else if (rst.showGo && !liveReps) {
      el("score-big").textContent = "GO";
      el("score-side").textContent = target ? `target ${target} reps` : "next set";
    } else {
      el("score-big").textContent = String(liveReps);
      el("score-side").textContent = target ? `of ${target} reps` : "reps";
    }

    // Audio cues on rep increment and auto-log.
    if (S.lastBeepSetId !== active.id) {
      S.lastBeepSetId = active.id;
      S.lastBeepRep = 0;
    }
    if (liveReps > S.lastBeepRep) {
      beep(target && liveReps >= target ? 880 : 620, 0.11);
      S.lastBeepRep = liveReps;
    }
    if (w.last_logged_set && w.last_logged_set.id !== S.lastLoggedId) {
      if (S.lastLoggedId !== null && String(w.last_logged_set.source || "").startsWith("camera:")) {
        beep(660, 0.12);
        setTimeout(() => beep(988, 0.18), 110);
      }
      S.lastLoggedId = w.last_logged_set.id;
    }

    // Memoized tally bar (zero DOM thrashing at 4 Hz).
    const tallyCount = Math.min(Math.max(target, liveReps, 0), 20);
    const tallySig = `${tallyCount}:${Math.min(liveReps, tallyCount)}`;
    if (tallySig !== S.lastTallySig) {
      S.lastTallySig = tallySig;
      el("score-tally").replaceChildren(
        ...Array.from({ length: tallyCount }, (_, i) => h("span", { class: `tally-cell${i < liveReps ? " done" : ""}` })),
      );
    }

    // Ledger for current exercise block (accurately labels Resting / Ready / Counting).
    const exSets = w.sets.filter((s) => s.exercise_id === active.exercise_id);
    el("score-ledger").replaceChildren(
      ...exSets.map((s, idx) => {
        const isCur = s.id === active.id;
        let summary;
        if (s.status === "logged") {
          summary = `${s.actual_reps} reps${s.actual_weight != null ? `, ${s.actual_weight} ${unit}` : ""}`;
        } else if (s.status === "skipped") {
          summary = "Skipped";
        } else if (isCur) {
          summary = isResting ? "Resting" : (det?.armed || liveReps ? "Counting" : "Ready");
        } else {
          summary = s.target_reps != null ? `Target ${s.target_reps}` : "Pending";
        }
        return h(
          "div",
          { class: `ledger-row${isCur ? " current" : ""}` },
          h("span", null, `Set ${idx + 1}`),
          h(
            "div",
            { class: "row" },
            h("span", null, summary),
            h("button", { type: "button", class: "btn sm on-yellow", onclick: () => openEditDialog(s) }, "Edit"),
          ),
        );
      }),
    );

    // Sync inputs whenever active set changes (always resetting pending debounce for the new set!).
    const setChanged = active.id !== S.lastLogSetId;
    const targetSig = `${active.id}:${active.target_reps}:${active.target_weight}`;
    const repsIn = el("log-reps");
    const wtIn = el("log-weight");
    if (setChanged) {
      clearTimeout(S.weightSyncTimer);
      S.weightSyncDirty = false;
      S.lastLogSetId = active.id;
      S.lastLogTargetSig = targetSig;
      repsIn.value = String(liveReps || active.target_reps || "");
      wtIn.value = active.target_weight != null ? String(active.target_weight) : "";
    } else if (targetSig !== S.lastLogTargetSig) {
      S.lastLogTargetSig = targetSig;
      if (document.activeElement !== repsIn) repsIn.value = String(liveReps || active.target_reps || "");
      if (document.activeElement !== wtIn && !S.weightSyncDirty) {
        wtIn.value = active.target_weight != null ? String(active.target_weight) : "";
      }
    } else if (liveReps > 0 && document.activeElement !== repsIn) {
      repsIn.value = String(liveReps);
    }

    const ev = data.last_event;
    if (ev?.type === "set_logged") {
      el("score-event").textContent = `Last camera log: ${ev.reps} reps (${ev.method})`;
    } else if (ev?.type === "window_rejected") {
      el("score-event").textContent = `Ignored ${ev.reps} rep(s): ${ev.rejected_reason}`;
    } else {
      el("score-event").textContent = detectorHintText(det, data.camera?.status);
    }

    const wtVal = wtIn.value.trim() !== "" ? Number(wtIn.value) : active.target_weight;
    renderPlates(wtVal, unit, spec?.category === "barbell");
  }

  function renderHeaderAndRecording(data) {
    const cam = data.camera || {};
    const hdrCam = el("hdr-camera");
    hdrCam.textContent = `Camera: ${cam.status === "live" ? "Live" : (cam.status || "--")}`;
    hdrCam.className = cam.status === "live" ? "status-ok" : (cam.status === "error" ? "status-err" : "status-muted");

    const pose = data.pose || {};
    const hdrPose = el("hdr-pose");
    if (pose.error) {
      hdrPose.textContent = "Pose: Error";
      hdrPose.className = "status-err";
    } else if (pose.state === "loading") {
      hdrPose.textContent = `Pose: loading ${pose.backend}...`;
      hdrPose.className = "status-warn";
    } else {
      hdrPose.textContent = `Pose: ${pose.backend || "--"}${pose.preset ? ` (${pose.preset})` : ""}`;
      hdrPose.className = "status-ok";
    }

    el("btn-lock").hidden = !data.auth_enabled;
    const banner = el("config-banner");
    const errMsg = data.config_error || data.tracker_warning || pose.error;
    banner.hidden = !errMsg;
    if (errMsg) banner.textContent = errMsg;

    const rec = data.recording || {};
    const camReady = cam.status === "live";
    el("free-ex-wrap").hidden = Boolean(data.workout?.active_set);
    if (rec.finalizing) {
      el("live-rec-status").textContent = "Saving & extracting...";
      el("live-rec-status").className = "status-warn";
      el("btn-rec-start").disabled = true;
      el("btn-rec-stop").disabled = true;
    } else if (rec.active) {
      el("live-rec-status").textContent = `REC ${rec.elapsed_s}s (${rec.frames}f)`;
      el("live-rec-status").className = "status-err";
      el("btn-rec-start").disabled = true;
      el("btn-rec-stop").disabled = false;
    } else {
      el("live-rec-status").textContent = camReady ? "Idle" : "No camera";
      el("live-rec-status").className = "status-muted";
      el("btn-rec-start").disabled = !camReady;
      el("btn-rec-stop").disabled = true;
    }

    // Default to Clip Player on first load only when camera is disabled/unavailable.
    if (!S.userPickedTab && cam.status === "disabled" && S.tab === "live") {
      switchTab("clip", false);
    } else if (S.tab === "live") {
      syncLiveStream();
    }
  }

  function applyState(data) {
    const prevVer = S.exVersion;
    S.data = data;
    if (Array.isArray(data.exercises)) {
      S.exercises = data.exercises;
      S.exById = new Map(S.exercises.map((x) => [x.id, x]));
      S.exVersion = data.exercises_version ?? 0;
      syncExerciseOptions();
    } else if (data.exercises_version !== prevVer) {
      api("./api/exercises").then((list) => {
        S.exercises = list;
        S.exById = new Map(list.map((x) => [x.id, x]));
        S.exVersion = data.exercises_version;
        syncExerciseOptions();
      }).catch(() => {});
    }
    renderHeaderAndRecording(data);
    renderScoreboard(data);
    updateStageButtons();
    renderSavedRoiBox();
  }

  // --- Lists: Clips & History ---
  function renderClipList() {
    const list = el("clip-list");
    if (!S.clips.length) {
      list.replaceChildren(h("p", { class: "status-muted" }, "No saved clips yet. Record from Live Camera or upload a video above."));
      return;
    }
    list.replaceChildren(
      ...S.clips.map((c) => {
        const exLabel = S.exById.get(c.exercise_id)?.label || c.exercise_id || "clip";
        const meta = [exLabel, `${c.size_mb} MB`];
        if (c.expected_reps) meta.push(`true: ${c.expected_reps.join(",")}`);
        return h(
          "div",
          {
            class: `clip-row${S.selectedClipId === c.clip ? " active" : ""}`,
            onclick: () => openClip(c),
          },
          h("div", null, h("div", { class: "clip-name" }, c.name), h("div", { class: "status-muted" }, meta.join(" · "))),
          h(
            "button",
            {
              type: "button",
              class: "btn sm",
              onclick: (e) => { e.stopPropagation(); openClip(c); },
            },
            S.selectedClipId === c.clip ? "Viewing" : "Open",
          ),
        );
      }),
    );
  }

  async function loadClips() {
    S.clips = await api("./api/calibration/clips");
    if (S.selectedClipId && !selectedClip()) {
      S.selectedClipId = null;
      S.clipReport = null;
    }
    renderClipList();
  }

  async function loadHistory() {
    const hist = await api("./api/history?limit=15");
    const box = el("history-list");
    if (!hist.length) {
      box.replaceChildren(h("p", { class: "status-muted" }, "No workouts logged yet."));
      return;
    }
    const unit = S.data?.units?.weight || "kg";
    box.replaceChildren(
      ...hist.map((w) => {
        const logged = w.sets.filter((s) => s.status === "logged");
        const dateStr = new Date(w.started_at * 1000).toLocaleDateString();
        const grouped = [];
        for (const s of w.sets) {
          const effReps = s.target_reps ?? s.actual_reps ?? 8;
          const effWeight = s.actual_weight ?? s.target_weight ?? null;
          const effRest = s.rest_s ?? null;
          const last = grouped[grouped.length - 1];
          if (
            last
            && last.exercise_id === s.exercise_id
            && last.target_reps === effReps
            && last.target_weight === effWeight
            && last.rest_s === effRest
          ) {
            last.sets += 1;
          } else {
            grouped.push({
              exercise_id: s.exercise_id,
              sets: 1,
              target_reps: effReps,
              target_weight: effWeight,
              rest_s: effRest,
            });
          }
        }
        const summary = logged
          .map((s) => `${S.exById.get(s.exercise_id)?.label || s.exercise_id} ${s.actual_reps}${s.actual_weight != null ? `×${s.actual_weight}${unit}` : ""}`)
          .slice(0, 6)
          .join(" · ");
        return h(
          "div",
          { class: "hist-card" },
          h(
            "div",
            { class: "row between wrap" },
            h("strong", null, `${w.name} (${dateStr})`),
            h(
              "div",
              { class: "row" },
              h("span", { class: "status-muted" }, `${logged.length}/${w.sets.length} sets`),
              h("button", { type: "button", class: "btn sm", onclick: () => window.loadSessionIntoBuilder({ name: w.name, items: grouped }) }, "Load into Builder"),
            ),
          ),
          summary ? h("div", { class: "status-muted" }, summary) : null,
        );
      }),
    );
  }

  // --- Dialogs (validated on submit before closing) ---
  function openEditDialog(setObj) {
    S.editingSet = setObj;
    const unit = S.data?.units?.weight || "kg";
    const isPending = setObj.status === "pending";
    el("edit-title").textContent = isPending ? "Edit Upcoming Set" : "Edit Logged Set";
    el("edit-reps-lbl").textContent = isPending ? "Target reps" : "Actual reps";
    el("edit-wt-lbl").textContent = `Weight (${unit})`;
    el("edit-reps").value = String((isPending ? setObj.target_reps : setObj.actual_reps) ?? "");
    const wt = isPending ? setObj.target_weight : setObj.actual_weight;
    el("edit-weight").value = wt != null ? String(wt) : "";
    el("edit-notes").value = setObj.notes || "";
    el("edit-error").hidden = true;
    el("edit-dialog").showModal();
  }

  function openTruthDialog(clipObj) {
    S.truthTarget = clipObj;
    el("truth-reps").value = clipObj.expected_reps ? clipObj.expected_reps.join(",") : "";
    el("truth-error").hidden = true;
    el("truth-dialog").showModal();
    el("truth-reps").focus();
  }

  // --- SSE & Boot ---
  function connectSSE() {
    if (S.sse) S.sse.close();
    const es = new EventSource("./api/events");
    S.sse = es;
    es.onopen = () => { el("hdr-net").hidden = true; };
    es.onmessage = (e) => {
      try { applyState(JSON.parse(e.data)); } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      S.sse = null;
      el("hdr-net").hidden = false;
      clearTimeout(S.reconnectTimer);
      S.reconnectTimer = setTimeout(async () => {
        try {
          const st = await api("./api/state", "GET", undefined, { silentErr: true });
          el("hdr-net").hidden = true;
          applyState(st);
          connectSSE();
        } catch (_) {
          if (!el("auth-dialog").open) {
            S.reconnectTimer = setTimeout(connectSSE, 3000);
          }
        }
      }, 2000);
    };
  }

  async function boot() {
    try {
      const authSt = await api("./api/auth/status", "GET", undefined, { silentErr: true, skipAuthModal: true });
      if (authSt.auth_enabled && !authSt.authenticated) {
        openAuthModal();
        return;
      }
      const st = await api("./api/state", "GET", undefined, { silentErr: true });
      applyState(st);
      S.routines = await api("./api/routines", "GET", undefined, { silentErr: true }).catch(() => []);
      renderRoutines();
      await loadClips().catch(() => {});
      await loadHistory().catch(() => {});
      el("hdr-net").hidden = true;
      connectSSE();
    } catch (_) {
      el("hdr-net").hidden = false;
      clearTimeout(S.reconnectTimer);
      S.reconnectTimer = setTimeout(boot, 2000);
    }
  }

  // --- Event Listeners ---
  el("tab-live").addEventListener("click", () => switchTab("live", true));
  el("tab-clip").addEventListener("click", () => switchTab("clip", true));
  el("btn-live-pause").addEventListener("click", () => toggleLivePause());
  el("btn-audio").addEventListener("click", () => {
    S.soundOn = !S.soundOn;
    el("btn-audio").setAttribute("aria-pressed", String(S.soundOn));
    el("btn-audio").textContent = S.soundOn ? "Sound: On" : "Sound: Off";
  });

  el("btn-overlay-toggle").addEventListener("click", () => {
    if (!selectedClip()) return;
    S.clipOverlay = !S.clipOverlay;
    updateStageButtons();
    renderSavedRoiBox();
    if (S.clipPlaying) playClipFrom(S.clipTime);
    else showClipFrame(S.clipTime);
  });

  el("btn-draw-roi").addEventListener("click", enterDrawMode);
  el("btn-draw-panel").addEventListener("click", enterDrawMode);
  el("btn-cancel-draw").addEventListener("click", () => exitDrawMode(true));

  const drawLayer = el("roi-draw-layer");
  drawLayer.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button")) return;
    const rect = drawLayer.getBoundingClientRect();
    S.drawStart = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    S.drawRect = null;
    drawLayer.setPointerCapture(e.pointerId);
  });
  drawLayer.addEventListener("pointermove", (e) => {
    if (!S.drawStart) return;
    const rect = drawLayer.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const left = Math.min(S.drawStart.x, x), top = Math.min(S.drawStart.y, y);
    const width = Math.abs(x - S.drawStart.x), height = Math.abs(y - S.drawStart.y);
    S.drawRect = { left, top, width, height };
    const box = el("roi-drag");
    Object.assign(box.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px` });
    box.classList.add("show");
  });
  drawLayer.addEventListener("pointerup", async () => {
    if (!S.drawStart) return;
    const dr = S.drawRect;
    S.drawStart = null;
    if (!dr || dr.width < 12 || dr.height < 12) return;
    const m = mediaRect();
    const x0 = Math.max(0, Math.min(1, (dr.left - m.x) / m.w));
    const y0 = Math.max(0, Math.min(1, (dr.top - m.y) / m.h));
    const x1 = Math.max(0, Math.min(1, (dr.left + dr.width - m.x) / m.w));
    const y1 = Math.max(0, Math.min(1, (dr.top + dr.height - m.y) / m.h));
    if (x1 - x0 < 0.10 || y1 - y0 < 0.05) {
      showToast("Box too small — drag a wider area around the barbell path.", "err");
      return;
    }
    const exId = currentBarExerciseId();
    const chosenMode = el("bar-mode-select").value === "pose" ? (S.exById.get(exId)?.bar_mode || "racked") : el("bar-mode-select").value;
    exitDrawMode(true);
    try {
      await saveBarPatch(exId, {
        bar_roi: [Number(x0.toFixed(4)), Number(y0.toFixed(4)), Number(x1.toFixed(4)), Number(y1.toFixed(4))],
        bar_mode: chosenMode,
      });
    } catch (_) {}
  });

  el("roi-exercise").addEventListener("change", syncBarDrawer);
  el("bar-mode-select").addEventListener("change", async () => {
    const exId = el("roi-exercise").value;
    const mode = el("bar-mode-select").value;
    if (mode === "pose") {
      try { await saveBarPatch(exId, { bar_roi: null }); } catch (_) {}
    } else {
      el("bar-roi-row").hidden = false;
      const spec = S.exById.get(exId);
      if (spec?.bar_roi) {
        try { await saveBarPatch(exId, { bar_mode: mode }); } catch (_) {}
      } else {
        showToast("Click Draw Barbell Area to select where the bar moves.", "info");
      }
    }
  });
  el("bar-polarity-select").addEventListener("change", async () => {
    const exId = el("roi-exercise").value;
    try { await saveBarPatch(exId, { bar_polarity: el("bar-polarity-select").value }); } catch (_) {}
  });
  el("btn-clear-roi").addEventListener("click", async () => {
    const exId = el("roi-exercise").value;
    try { await saveBarPatch(exId, { bar_roi: null }); } catch (_) {}
  });

  // Live Free-Count exercise selector
  el("live-exercise").addEventListener("change", async () => {
    try {
      await api("./api/live/exercise", "POST", { exercise_id: el("live-exercise").value });
      updateStageButtons();
      syncBarDrawer();
      renderSavedRoiBox();
    } catch (_) {}
  });

  // Clip player transport
  el("clip-img").addEventListener("load", () => {
    if (S.clipPlaying && S.clipPlayWall0 === 0) S.clipPlayWall0 = performance.now();
    renderSavedRoiBox();
  });
  el("live-img").addEventListener("load", renderSavedRoiBox);

  el("btn-play").addEventListener("click", () => {
    if (!selectedClip()) return;
    if (S.clipPlaying) showClipFrame(S.clipTime);
    else playClipFrom(S.clipTime);
  });
  el("btn-step-back").addEventListener("click", () => showClipFrame(S.clipTime - 1));
  el("btn-step-fwd").addEventListener("click", () => showClipFrame(S.clipTime + 1));
  el("btn-speed").addEventListener("click", () => {
    const speeds = [1, 0.5, 0.25];
    S.clipSpeed = speeds[(speeds.indexOf(S.clipSpeed) + 1) % speeds.length];
    el("btn-speed").textContent = `${S.clipSpeed}x`;
    if (S.clipPlaying) playClipFrom(S.clipTime);
  });
  el("btn-fullscreen").addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else el("video-panel").requestFullscreen?.().catch(() => {});
  });
  document.addEventListener("fullscreenchange", () => {
    el("btn-fullscreen").textContent = document.fullscreenElement ? "Exit Fullscreen" : "Fullscreen";
    renderSavedRoiBox();
  });
  el("scrub-range").addEventListener("input", () => {
    if (!selectedClip() || S.clipDur <= 0) return;
    const t = (Number(el("scrub-range").value) / 1000) * S.clipDur;
    S.clipTime = t;
    stopClipStream();
    updatePlayheadUI(t);
    clearTimeout(S.scrubTimer);
    S.scrubTimer = setTimeout(() => showClipFrame(t), 45);
  });

  // Calibration controls: Record, Stop, Import, Re-run, Lift Zone, Copy cmd
  el("btn-rec-start").addEventListener("click", async () => {
    const exId = S.data?.workout?.active_set?.exercise_id || el("live-exercise").value;
    try {
      await api("./api/calibration/record/start", "POST", { exercise_id: exId });
      showToast(`Recording ${S.exById.get(exId)?.label || exId}...`, "ok");
    } catch (_) {}
  });
  el("btn-rec-stop").addEventListener("click", async () => {
    const btn = el("btn-rec-stop");
    await withBusy(btn, "Saving...", async () => {
      try {
        el("cal-job-status").textContent = "Saving & extracting poses...";
        const res = await api("./api/calibration/record/stop", "POST", { expected_reps: null });
        if (res.warning) {
          el("cal-job-status").textContent = res.warning;
          showToast(res.warning, "err");
        } else {
          showToast(`Recorded ${res.frames} frames.`, "ok");
        }
        await loadClips();
        const saved = S.clips.find((c) => c.clip === res.clip);
        if (saved) {
          await openClip(saved);
          openTruthDialog(saved);
        }
      } catch (_) {}
    });
  });

  el("import-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = el("cal-file").files?.[0];
    if (!file) { showToast("Choose a video file first.", "err"); return; }
    const exId = el("cal-exercise").value;
    const expected = el("cal-expected").value.trim();
    const rot = el("cal-rotate").value;
    const q = new URLSearchParams({ exercise_id: exId, filename: file.name, rotate: rot });
    if (expected) q.set("expected_reps", expected);
    await withBusy(el("btn-import"), "Uploading...", async () => {
      el("cal-job-status").textContent = "Uploading & extracting poses...";
      try {
        const res = await api(`./api/calibration/import?${q}`, "POST", file);
        el("cal-file").value = "";
        await loadClips();
        const saved = S.clips.find((c) => c.clip === res.clip);
        if (saved) {
          S.selectedClipId = saved.clip;
          S.clipReport = res.report;
          S.clipTime = 0;
          S.clipRev += 1;
          switchTab("clip", true);
          el("clip-caption").textContent = `${S.exById.get(saved.exercise_id)?.label || saved.exercise_id} · ${saved.name}`;
          renderClipList();
          updateStageButtons();
          syncBarDrawer();
          renderCalibrationReport(res.report, saved);
          renderWaveform(res.report.timeline);
          showClipFrame(0);
        }
        el("cal-job-status").textContent = "Done";
        showToast("Clip uploaded and analyzed.", "ok");
      } catch (_) {
        el("cal-job-status").textContent = "Upload failed";
      }
    });
  });

  el("btn-retest-clip").addEventListener("click", () => { if (selectedClip()) openClip(selectedClip(), { forceRetest: true }); });
  el("btn-set-truth").addEventListener("click", () => { if (selectedClip()) openTruthDialog(selectedClip()); });
  el("btn-apply-zone").addEventListener("click", async () => {
    const clip = selectedClip();
    const zone = S.clipReport?.suggested_lift_zone_x;
    if (!clip || !zone) return;
    try { await saveBarPatch(clip.exercise_id, { lift_zone_x: zone }); } catch (_) {}
  });
  el("btn-copy-cmd").addEventListener("click", async () => {
    const txt = el("rep-cmd").textContent;
    try { await navigator.clipboard.writeText(txt); showToast("Command copied.", "ok"); }
    catch (_) { showToast("Copy manually from the box.", "info"); }
  });

  // Workout actions
  el("btn-add-row").addEventListener("click", () => addBuilderRow());
  el("btn-start-workout").addEventListener("click", async () => {
    const items = [];
    for (const row of el("builder-rows").children) {
      const [sel, setsIn, repsIn, wtIn, restIn] = row.querySelectorAll("select, input");
      const sets = Number(setsIn.value), reps = Number(repsIn.value), rest = Number(restIn.value);
      const wt = wtIn.value.trim() === "" ? null : Number(wtIn.value);
      if (!Number.isInteger(sets) || sets < 1 || sets > 30) return showToast("Sets must be 1–30.", "err");
      if (!Number.isInteger(reps) || reps < 0 || reps > 500) return showToast("Reps must be 0–500.", "err");
      if (wt !== null && (!Number.isFinite(wt) || wt < 0 || wt > 2000)) return showToast("Weight must be 0–2000.", "err");
      if (!Number.isInteger(rest) || rest < 0 || rest > 3600) return showToast("Rest must be 0–3600 s.", "err");
      items.push({ exercise_id: sel.value, sets, target_reps: reps, target_weight: wt, rest_s: rest });
    }
    if (!items.length) return showToast("Add at least one exercise.", "err");
    await withBusy(el("btn-start-workout"), "Starting...", async () => {
      try {
        await api("./api/workouts/start", "POST", { name: el("build-name").value.trim() || "Workout", items });
        S.restDismissedFor = null;
        S.lastLogTargetSig = "";
        const st = await api("./api/state");
        applyState(st);
        loadHistory().catch(() => {});
        showToast("Workout started.", "ok");
      } catch (_) {}
    });
  });

  el("log-weight").addEventListener("input", () => {
    const active = S.data?.workout?.active_set;
    if (!active) return;
    S.weightSyncDirty = true;
    clearTimeout(S.weightSyncTimer);
    const setId = active.id;
    const raw = el("log-weight").value.trim();
    const val = raw === "" ? null : Number(raw);
    if (val !== null && (!Number.isFinite(val) || val < 0 || val > 2000)) return;
    S.weightSyncTimer = setTimeout(async () => {
      try {
        await api(`./api/sets/${setId}`, "PATCH", { target_weight: val }, { silentErr: true });
      } catch (_) {} finally {
        S.weightSyncDirty = false;
      }
    }, 350);
  });

  el("log-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const active = S.data?.workout?.active_set;
    if (!active) return;
    clearTimeout(S.weightSyncTimer);
    S.weightSyncDirty = false;
    const reps = Number(el("log-reps").value);
    const rawW = el("log-weight").value.trim();
    const weight = rawW === "" ? null : Number(rawW);
    if (!Number.isInteger(reps) || reps < 0 || reps > 500) return showToast("Reps must be 0–500.", "err");
    if (weight !== null && (!Number.isFinite(weight) || weight < 0 || weight > 2000)) return showToast("Weight must be 0–2000.", "err");
    await withBusy(el("btn-log"), "Logging...", async () => {
      try {
        await api(`./api/sets/${active.id}/log`, "POST", { reps, weight });
        S.restDismissedFor = null;
        applyState(await api("./api/state"));
        loadHistory().catch(() => {});
      } catch (_) {}
    });
  });

  el("btn-end-rest").addEventListener("click", () => {
    const key = S.data?.workout?.last_logged_set?.id;
    if (key) S.restDismissedFor = key;
    if (S.data) renderScoreboard(S.data);
  });

  el("btn-skip").addEventListener("click", async () => {
    const active = S.data?.workout?.active_set;
    if (!active) return;
    await withBusy(el("btn-skip"), "...", async () => {
      try {
        await api(`./api/sets/${active.id}/skip`, "POST");
        applyState(await api("./api/state"));
      } catch (_) {}
    });
  });

  el("btn-add-set").addEventListener("click", async () => {
    const w = S.data?.workout;
    if (!w) return;
    const ref = w.active_set || w.sets[w.sets.length - 1];
    if (!ref) return;
    await withBusy(el("btn-add-set"), "...", async () => {
      try {
        await api(`./api/workouts/${w.id}/sets`, "POST", {
          exercise_id: ref.exercise_id,
          target_reps: ref.target_reps ?? ref.actual_reps ?? 8,
          target_weight: ref.target_weight ?? ref.actual_weight,
          rest_s: ref.rest_s,
        });
        applyState(await api("./api/state"));
      } catch (_) {}
    });
  });

  el("btn-finish").addEventListener("click", async () => {
    const w = S.data?.workout;
    if (!w) return;
    await withBusy(el("btn-finish"), "...", async () => {
      try {
        await api(`./api/workouts/${w.id}/finish`, "POST");
        applyState(await api("./api/state"));
        loadHistory().catch(() => {});
        showToast("Workout finished.", "ok");
      } catch (_) {}
    });
  });

  // Dialog submit handlers + safe backdrop light-dismiss (never on auth-dialog)
  for (const btn of document.querySelectorAll("[data-close-dialog]")) {
    btn.addEventListener("click", () => el(btn.getAttribute("data-close-dialog")).close());
  }
  for (const id of ["edit-dialog", "truth-dialog"]) {
    const dlg = el(id);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
  }
  el("auth-dialog").addEventListener("cancel", (e) => e.preventDefault());

  el("edit-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const s = S.editingSet;
    if (!s) return;
    const errEl = el("edit-error");
    const reps = Number(el("edit-reps").value);
    const rawW = el("edit-weight").value.trim();
    const weight = rawW === "" ? null : Number(rawW);
    const notes = el("edit-notes").value;
    if (!Number.isInteger(reps) || reps < 0 || reps > 500) {
      errEl.textContent = "Reps must be an integer between 0 and 500.";
      errEl.hidden = false;
      return;
    }
    if (weight !== null && (!Number.isFinite(weight) || weight < 0 || weight > 2000)) {
      errEl.textContent = "Weight must be between 0 and 2000.";
      errEl.hidden = false;
      return;
    }
    errEl.hidden = true;
    await withBusy(el("btn-edit-save"), "Saving...", async () => {
      try {
        if (s.status === "pending") {
          await api(`./api/sets/${s.id}`, "PATCH", { target_reps: reps, target_weight: weight, notes }, { silentErr: true });
        } else {
          await api(`./api/sets/${s.id}/log`, "POST", { reps, weight, notes }, { silentErr: true });
        }
        el("edit-dialog").close();
        applyState(await api("./api/state"));
        loadHistory().catch(() => {});
      } catch (err) {
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
  });

  el("truth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const clip = S.truthTarget;
    if (!clip) return;
    const errEl = el("truth-error");
    const parts = el("truth-reps").value.split(",").map((x) => x.trim()).filter(Boolean);
    const vals = parts.map((p) => Number(p));
    if (!vals.length || vals.some((v) => !Number.isInteger(v) || v < 0 || v > 500)) {
      errEl.textContent = "Enter comma-separated whole numbers between 0 and 500 (e.g. 4 or 8,8).";
      errEl.hidden = false;
      return;
    }
    errEl.hidden = true;
    await withBusy(el("btn-truth-save"), "Saving...", async () => {
      try {
        await api("./api/calibration/truth", "POST", {
          clip: clip.clip,
          exercise_id: clip.exercise_id,
          expected_reps: vals,
        }, { silentErr: true });
        el("truth-dialog").close();
        await loadClips();
        const refreshed = S.clips.find((c) => c.clip === clip.clip);
        if (refreshed) await openClip(refreshed);
      } catch (err) {
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
  });

  el("auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = el("auth-error");
    errEl.hidden = true;
    await withBusy(el("btn-auth-submit"), "Unlocking...", async () => {
      try {
        await api("./api/auth/login", "POST", { token: el("auth-token-input").value.trim() }, { silentErr: true, skipAuthModal: true });
        el("auth-dialog").close();
        await boot();
      } catch (err) {
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
  });

  el("btn-lock").addEventListener("click", async () => {
    try {
      await api("./api/auth/logout", "POST", undefined, { skipAuthModal: true });
      clearPrivateState();
      openAuthModal();
    } catch (_) {
      showToast("Logout failed — session may still be active on server.", "err");
    }
  });

  // Keyboard shortcuts & background timers (250ms rest countdown + smooth clip playhead)
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && S.drawMode) { exitDrawMode(true); return; }
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    if (e.target.closest("input, textarea, select, button, dialog[open]")) return;
    if (S.tab === "clip" && selectedClip()) {
      if (e.code === "Space") { e.preventDefault(); el("btn-play").click(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); showClipFrame(S.clipTime - 1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); showClipFrame(S.clipTime + 1); }
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { detachLiveStream(); stopClipStream(); }
    else if (S.tab === "live") syncLiveStream();
  });
  window.addEventListener("resize", renderSavedRoiBox);

  setInterval(() => {
    if (S.clipPlaying && S.clipPlayWall0 > 0) {
      const elapsed = ((performance.now() - S.clipPlayWall0) / 1000) * S.clipSpeed;
      const t = S.clipPlayClip0 + elapsed;
      if (S.clipDur > 0 && t >= S.clipDur) {
        S.clipTime = S.clipDur;
        stopClipStream();
        updatePlayheadUI(S.clipDur);
      } else {
        S.clipTime = t;
        updatePlayheadUI(t);
      }
    }
    if (S.data?.workout?.rest_deadline_unix) {
      renderScoreboard(S.data);
    }
  }, 200);

  boot();
})();
