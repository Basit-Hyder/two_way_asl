/* =========================================================================
   app.js - dashboard logic for the Two-Way ASL Recognition & Translation System

   Feature A  (tabA)  English text / speech  ->  ASL gloss  ->  3D avatar
   Feature B  (tabB)  webcam frames          ->  pretrained model -> text + speech
   Feature C  (tabC)  vocabulary browser + honest model / dataset information
   ========================================================================= */

(function () {
  "use strict";

  /* ======================================================== small helpers */
  const $ = (id) => document.getElementById(id);

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function api(path, options) {
    const res = await fetch(path, options);
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON error page */ }
    if (!res.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) {
        // FastAPI 422 validation errors are [{loc, msg, type}, ...] - joining
        // them directly would render as "[object Object]".
        detail = detail.map(d => (d && (d.msg || d.message)) || String(d)).join("; ");
      } else if (detail && typeof detail === "object") {
        detail = JSON.stringify(detail);
      }
      const msg = detail || ("Request failed (" + res.status + ")");
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function post(path, body, extra) {
    return api(path, Object.assign({
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }, extra || {}));
  }

  const fmtPct = (x) => (x * 100).toFixed(x >= 0.1 ? 0 : 1) + "%";

  /* ============================================================ app state */
  const state = {
    status: null,          // /api/status payload
    signLibrary: null,     // parsed data/asl_signs.json (for the avatar)
    steps: [],             // current translation steps
    history: [],           // recognized predictions (Feature B)
    lastSpeech: "",        // last text sent to TTS
    stageReady: false,
    avatar: null,
    player: null,
    cameraStream: null,
    capturing: false,
    autoTimer: null,       // fallback auto-predict interval (tracker offline)
    lastResult: null,
    statusTimer: null,
  };

  /* ================================================================= TABS */
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "tabA" && state.avatar) {
        setTimeout(() => { try { state.avatar.resize(); } catch (e) {} }, 50);
      }
      if (btn.dataset.tab === "tabD") loadUpdateStatus();
    });
  });

  /* ============================================================ STATUS ==== */
  const STATUS_RETRY_MS = 4000;

  async function loadStatus() {
    try {
      const status = await api("/api/status");
      state.status = status;
      renderStatusPills(status);
      renderModelInfo(status);
      renderDatasetInfo(status);
      scheduleStatusPoll(status);
    } catch (err) {
      // Never leave the pill stuck on a one-off failure: keep retrying with a
      // backoff so a server restart or transient network blip self-heals.
      const pill = $("modelPill");
      pill.textContent = "Server error: " + err.message + " (retrying…)";
      pill.className = "pill pill-error";
      clearInterval(state.statusTimer);
      state.statusTimer = setTimeout(loadStatus, STATUS_RETRY_MS);
    }
  }

  function renderStatusPills(status) {
    const pill = $("modelPill");
    const w = status.warmup || {};
    const def = status.models.find((m) => m.key === status.default_model) || status.models[0];

    // "ready" warmup but the default model is not in memory yet (e.g. the
    // server finished downloading, or a different model was loaded) -> that
    // is still "not ready", and scheduleStatusPoll() must keep polling.
    const ready = w.state === "ready" && !!(def && def.loaded);

    if (ready) {
      pill.textContent = "✅ Model ready: " + def.label;
      pill.className = "pill pill-ready";
    } else if (w.state === "error") {
      pill.textContent = "⚠ " + (w.message || "Model error");
      pill.className = "pill pill-error";
    } else if (w.state === "ready") {
      pill.textContent = "⏳ Model downloaded, loading into memory…";
      pill.className = "pill pill-loading";
    } else {
      pill.textContent = "⏳ " + (w.message || "Loading model…");
      pill.className = "pill pill-loading";
    }

    const lib = status.library || {};
    if (lib.signs) {
      $("libPill").textContent =
        `📖 ${lib.signs} signs • ${lib.alphabet} letters • ${lib.sentences} sentences`;
    }
  }

  function scheduleStatusPoll(status) {
    const w = status.warmup || {};
    clearInterval(state.statusTimer);
    clearTimeout(state.statusTimer);
    const def = status.models.find((m) => m.key === status.default_model) || status.models[0];
    const settled = (w.state === "ready" && def && def.loaded) || w.state === "error";
    if (!settled) {
      state.statusTimer = setInterval(loadStatus, 3000);
    }
  }

  /* ==================================================== FEATURE A: input = */
  const input = $("sentenceInput");

  $("clearInputBtn").addEventListener("click", () => {
    input.value = "";
    input.focus();
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      translate();
    }
  });

  // --- microphone -------------------------------------------------------
  const micBtn = $("micBtn");
  // Chrome fires onend() right after onerror(), so without this flag the
  // generic hint would immediately wipe out the real reason recognition
  // failed (permission denied, no speech, network, ...).
  let micErrorUntil = 0;

  micBtn.addEventListener("click", () => {
    if (Voice.isListening()) {
      Voice.stopListening();
      return;
    }
    $("micLabel").textContent = "Listening… speak now";
    $("micHint").textContent = "Click the microphone again to stop.";
    $("micHint").style.color = "";
    micBtn.classList.add("listening");

    const ok = Voice.startListening({
      onInterim: (text) => { input.value = text; },
      onFinal: (text) => {
        input.value = text;
        $("micLabel").textContent = "Heard: “" + text + "”";
      },
      onError: (msg) => {
        micBtn.classList.remove("listening");
        $("micLabel").textContent = "Click the microphone and speak";
        $("micHint").textContent = msg;
        $("micHint").style.color = "var(--warn)";
        micErrorUntil = Date.now() + 6000;
      },
      onEnd: () => {
        micBtn.classList.remove("listening");
        $("micLabel").textContent = "Click the microphone and speak";
        if (Date.now() < micErrorUntil) return;   // keep the real error visible
        $("micHint").style.color = "";
        $("micHint").textContent = Voice.speechSupported
          ? "Speech recognition runs in Chrome / Edge on localhost or HTTPS. You can always type instead."
          : "Speech recognition is not available in this browser - please type instead.";
      },
    });
    if (!ok) {
      micBtn.classList.remove("listening");
      $("micLabel").textContent = "Click the microphone and speak";
    }
  });

  if (!Voice.speechSupported) {
    $("micHint").textContent =
      "Speech recognition needs Chrome or Edge - type the sentence instead.";
  }

  // --- example chips ----------------------------------------------------
  async function loadExamples() {
    try {
      const data = await api("/api/sentences");
      const box = $("examples");
      box.innerHTML = "";
      data.sentences.forEach((s) => {
        const chip = el("button", "chip", s.display);
        chip.type = "button";
        chip.title = "ASL: " + s.gloss;
        chip.addEventListener("click", () => {
          input.value = s.display;
          translate();
        });
        box.appendChild(chip);
      });
    } catch (err) {
      $("examples").textContent = "Could not load examples: " + err.message;
    }
  }

  /* ============================================= FEATURE A: translation == */
  $("translateBtn").addEventListener("click", translate);

  let translateBusy = false;   // double-submit guard (Enter spam / double-click)

  async function translate() {
    if (translateBusy) return;      // a slower OLD response must not win
    const text = input.value.trim();
    if (!text) {
      $("glossBox").textContent = "Please type or say a sentence first.";
      $("glossBox").className = "gloss-box placeholder";
      return;
    }

    translateBusy = true;
    $("translateBtn").disabled = true;
    $("glossBox").textContent = "Translating…";
    $("glossBox").className = "gloss-box placeholder";

    try {
      const result = await post("/api/translate", { text });
      renderTranslation(result);
      setupSequence(result);              // render the sign sequence (text)
    } catch (err) {
      $("glossBox").textContent = "Translation failed: " + err.message;
      $("glossBox").className = "gloss-box placeholder";
    } finally {
      translateBusy = false;
      $("translateBtn").disabled = false;
    }
  }

  function renderTranslation(result) {
    // --- gloss -----------------------------------------------------------
    const glossBox = $("glossBox");
    if (result.gloss) {
      glossBox.textContent = result.gloss;
      glossBox.className = "gloss-box";
    } else {
      glossBox.textContent = "(empty sentence)";
      glossBox.className = "gloss-box placeholder";
    }

    // --- honest warnings about unsupported / fingerspelled words ---------
    const warn = $("unsupportedBox");
    const notes = [];
    if (result.unsupported_words && result.unsupported_words.length) {
      notes.push("No sign animation for: " + result.unsupported_words.join(", ") +
        " - fingerspelled letter by letter instead of showing a fake sign.");
    }
    if (result.fingerspelled_count > 0) {
      notes.push(result.fingerspelled_count + " letters were fingerspelled in total, " +
        "which is genuine ASL practice.");
    }
    if (notes.length) {
      warn.hidden = false;
      warn.innerHTML = "";
      notes.forEach((n) => warn.appendChild(el("div", "", "⚠ " + n)));
    } else {
      warn.hidden = true;
    }

    // --- grammar rules applied ------------------------------------------
    const list = $("rulesList");
    list.innerHTML = "";
    if (!result.notes.length) {
      list.appendChild(el("li", "muted", "No rule changes were needed for this sentence."));
    }
    result.notes.forEach((n) => {
      list.appendChild(el("li", "", "[" + n.rule + "] " + n.detail));
    });

    // --- meta ------------------------------------------------------------
    $("translationMeta").textContent =
      `${result.sign_count} sign steps • ${result.gloss.split(/\s+/).length} gloss tokens` +
      (result.question ? ` • question type: ${result.question}` : "") +
      (result.fully_supported ? "" : " • partially supported");
  }

  /* ======================================= FEATURE A: sign sequence ======
     The 3D avatar (three.js / avatar.js / signplayer.js) was removed on
     request - the translation still renders its full sign sequence as a
     text list so the gloss order stays visible. */
  function setupSequence(result) {
    state.steps = result.steps;

    const ol = $("stepList");
    if (!ol) return;
    ol.innerHTML = "";
    result.steps.forEach((s, i) => {
      const li = el("li");
      const label = s.type === "unsupported"
        ? s.gloss + " (unsupported)"
        : s.gloss + (s.fingerspell ? " · fingerspell" : "");
      li.appendChild(el("span", "", (i + 1) + ". " + label));
      li.appendChild(el("span", "kind", s.type === "unsupported" ? "⚠" : "sign"));
      if (s.fingerspell) li.classList.add("fingerspell");
      ol.appendChild(li);
    });
    if (!result.steps.length) ol.appendChild(el("li", "muted", "Nothing to sign."));
  }

  /* ============================================== FEATURE B: camera ====== */
  const video = $("video");

  /* The WLASL clips the model was trained on are 4:3 and framed tightly on
     the signer, so we crop the webcam frame to a 4:3 box before sending it.
     Feeding the whole wide shot instead is what made predictions garbage:
     the signer ended up tiny in a sea of background. */
  const OUT_W = 320, OUT_H = 240;   // exactly WLASL's native resolution
  const crop = { zoom: 0.75, y: 0.50, x: 0.50 };

  /** Crop rectangle in video-source pixels: 4:3, centred on crop.x. */
  function cropRect() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return null;
    let ch = crop.zoom * vh;
    let cw = ch * 4 / 3;
    if (cw > vw) { cw = vw; ch = cw * 3 / 4; }
    const cx = Math.max(0, Math.min(vw - cw,
                                   Math.round(crop.x * vw - cw / 2)));
    const cy = Math.max(0, Math.min(vh - ch, Math.round(crop.y * vh - ch / 2)));
    return { sx: cx, sy: cy, sw: Math.round(cw), sh: Math.round(ch), vw, vh };
  }

  /** Position the dashed guide over the preview (object-fit: cover aware). */
  function updateGuide() {
    const guide = $("camGuide");
    const r = cropRect();
    if (!state.cameraStream || !r) { guide.hidden = true; return; }
    const W = guide.parentElement.clientWidth;
    const H = guide.parentElement.clientHeight;
    // object-fit: cover -> source is scaled to cover the box, overflow cropped
    const scale = Math.max(W / r.vw, H / r.vh);
    const offX = (W - r.vw * scale) / 2;
    const offY = (H - r.vh * scale) / 2;
    const left = offX + r.sx * scale;
    const top = offY + r.sy * scale;
    const w = r.sw * scale, h = r.sh * scale;
    // The preview is mirrored (scaleX(-1)); a horizontally centred box is
    // mirror-invariant, but flip it anyway so the guide stays correct if the
    // box is ever moved off-centre.
    guide.style.left = (W - left - w) + "px";
    guide.style.top = top + "px";
    guide.style.width = w + "px";
    guide.style.height = h + "px";
    guide.hidden = false;
  }

  function bindCropControl(inputId, outputId, key) {
    const input = $(inputId), output = $(outputId);
    input.addEventListener("input", () => {
      crop[key] = parseFloat(input.value);
      output.textContent = Math.round(crop[key] * 100) + "%";
      // Moving a slider by hand means the user wants manual control; stop
      // auto-frame from snapping the box back on the next tracked frame.
      if (key === "y" && $("autoFrame").checked) {
        $("autoFrame").checked = false;
        handState.target = null;
      }
      updateGuide();
    });
  }
  bindCropControl("cropZoom", "cropZoomOut", "zoom");
  bindCropControl("cropY", "cropYOut", "y");
  window.addEventListener("resize", updateGuide);

  /* ------------------------------------------------ live hand tracking --
     MediaPipe Hands marks the hand skeleton over the preview and gives a
     live gesture hint. It is loaded from a CDN when the camera starts; if
     that fails the camera still works and we simply say so instead of
     breaking recognition. */
  const MP_VERSION = "0.4.1675469240";
  const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/hands@${MP_VERSION}`;
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];
  const HAND_COLORS = ["#4ade80", "#38bdf8", "#f472b6", "#facc15"];

  const handState = {
    hands: null,        // MediaPipe Hands instance
    loading: false,
    available: false,   // becomes true once the solution actually loads
    running: false,
    gen: 0,             // loop generation: a stale loop exits when it bumps
    lastLandmarks: [],  // normalized to the video frame
    lastHandedness: [],
    target: null,       // {x, y} the crop box eases towards
  };

  const handCanvas = $("handCanvas");
  const handCtx = handCanvas.getContext("2d");

  /** Load the MediaPipe Hands solution (CDN). Resolves true on success. */
  function loadHands() {
    if (handState.hands) return Promise.resolve(true);
    if (handState.loading) return handState.promise || Promise.resolve(false);
    handState.loading = true;
    handState.promise = new Promise((resolve) => {
      const start = () => {
        if (typeof window.Hands !== "function") {
          handState.loading = false;
          resolve(false);
          return;
        }
        try {
          handState.hands = new window.Hands({
            locateFile: (file) => `${MP_BASE}/${file}`,
          });
          handState.hands.setOptions({
            maxNumHands: 4,
            modelComplexity: 0,        // lite: keeps the preview responsive
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
          handState.hands.onResults(onHandResults);
          handState.available = true;
          handState.loading = false;
          resolve(true);
        } catch (e) {
          handState.loading = false;
          resolve(false);
        }
      };
      if (document.querySelector("script[data-mp-hands]") &&
          typeof window.Hands === "function") { start(); return; }
      // A previous attempt may have left a dead <script> behind; drop it so a
      // transient CDN failure can actually be retried on the next camera start.
      const stale = document.querySelector("script[data-mp-hands]");
      if (stale) stale.remove();
      const s = document.createElement("script");
      s.src = `${MP_BASE}/hands.js`;
      s.dataset.mpHands = "1";
      s.onload = start;
      s.onerror = () => { handState.loading = false; resolve(false); };
      document.head.appendChild(s);
    });
    return handState.promise;
  }

  /** Map normalized video coords -> canvas pixels (cover + mirror aware). */
  function landmarkToCanvas(nx, ny, W, H, vw, vh) {
    const scale = Math.max(W / vw, H / vh);
    const offX = (W - vw * scale) / 2;
    const offY = (H - vh * scale) / 2;
    const x = offX + nx * vw * scale;
    // the preview is mirrored with scaleX(-1); the canvas is not
    return { x: W - x, y: offY + ny * vh * scale };
  }

  function sizeHandCanvas() {
    const wrap = handCanvas.parentElement;
    const dpr = window.devicePixelRatio || 1;
    const W = wrap.clientWidth, H = wrap.clientHeight;
    if (!W || !H) return null;
    if (handCanvas.width !== Math.round(W * dpr) ||
        handCanvas.height !== Math.round(H * dpr)) {
      handCanvas.width = Math.round(W * dpr);
      handCanvas.height = Math.round(H * dpr);
    }
    handCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { W, H };
  }

  /** Rough, orientation-independent gesture hint from 21 landmarks. */
  function classifyGesture(lm) {
    const d = (a, b) => Math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y,
                                   (lm[a].z || 0) - (lm[b].z || 0));
    // a finger counts as extended when its tip is farther from the wrist
    // than its PIP joint - works whatever way the hand is pointing.
    const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
    const ext = pairs.map(([tip, pip]) => d(tip, 0) > d(pip, 0) * 1.02);
    const n = ext.filter(Boolean).length;
    const thumbOut = d(4, 17) > d(2, 17) * 1.15;

    if (n === 0 && thumbOut) return "Thumbs up";
    if (n === 0) return "Fist";
    if (n === 1 && ext[0]) return "Pointing";
    if (n === 2 && ext[0] && ext[1]) return "Peace sign";
    if (n === 3) return "Three fingers";
    if (n >= 4) return "Open palm";
    return "Hand detected";
  }

  /* ------------------------------------------ live static-letter readout --
     Posts the first tracked hand's landmarks to /api/recognize_static
     (sklearn MLP, <1 ms on CPU) so the letter being formed shows up
     continuously while the heavy video model handles full signs.
     Throttled to one request per ~700 ms; disabled for the session as
     soon as the endpoint reports it is unavailable (404/503).          */
  const STATIC_READOUT = {
    enabled: true,       // flipped off permanently on 404/503
    lastAt: 0,
    inflight: false,
    lastLetter: "",
    pending: "",         // letter currently being held for fingerspelling
    pendingSince: 0,
    spelled: "",         // letters committed so far
    clearTimer: null,    // delayed wipe while the tracker re-acquires a hand
    MIN_INTERVAL_MS: 700,
    COMMIT_MS: 700,      // a letter must stay stable this long to be committed
                         // (== the request throttle, so it commits on the 1st confirmation)
  };

  async function updateStaticReadout() {
    const span = $("handLetter");
    if (!span || !STATIC_READOUT.enabled) return;
    const now = Date.now();
    if (STATIC_READOUT.inflight || now - STATIC_READOUT.lastAt < STATIC_READOUT.MIN_INTERVAL_MS) return;
    const lm = handState.lastLandmarks[0];
    if (!lm || lm.length !== 21) return;

    STATIC_READOUT.inflight = true;
    STATIC_READOUT.lastAt = now;
    try {
      const res = await fetch("/api/recognize_static", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ landmarks: lm.map((p) => [p.x, p.y, p.z || 0]) }),
      });
      if (res.status === 404 || res.status === 503) {
        // model not trained / endpoint gone: stop hammering it
        STATIC_READOUT.enabled = false;
        span.hidden = true;
        return;
      }
      if (!res.ok) return;
      const data = await res.json();
      span.hidden = false;
      const certain = !!data.certain;
      const letter = certain ? data.gloss : "?";
      if (letter !== STATIC_READOUT.lastLetter) {
        STATIC_READOUT.lastLetter = letter;
        span.textContent = letter;
        span.classList.toggle("uncertain", !certain);
      }

      // --- fingerspelling assembly: a confident letter that stays stable
      // for COMMIT_MS is appended to the word (works for ANY word) ---
      cancelSpelledClear();
      const now = Date.now();
      if (!certain) {
        STATIC_READOUT.pending = "";             // never accumulate guesses
      } else if (letter !== STATIC_READOUT.pending) {
        STATIC_READOUT.pending = letter;         // (re)start the hold timer
        STATIC_READOUT.pendingSince = now;
      } else if (STATIC_READOUT.spelled.slice(-1) !== letter &&
                 now - STATIC_READOUT.pendingSince >= STATIC_READOUT.COMMIT_MS) {
        STATIC_READOUT.spelled += letter;
        renderSpelled();
      }
    } catch (e) {
      /* network hiccup - keep trying on the next tick */
    } finally {
      STATIC_READOUT.inflight = false;
    }
  }

  function renderSpelled() {
    const row = $("spelledRow"), word = $("handSpelled");
    if (!row || !word) return;
    row.hidden = !STATIC_READOUT.spelled;
    word.textContent = STATIC_READOUT.spelled || "—";
  }

  /** Delayed clear: a one-frame tracking flicker must not wipe the word. */
  function scheduleSpelledClear() {
    if (STATIC_READOUT.clearTimer) return;
    STATIC_READOUT.clearTimer = setTimeout(() => {
      STATIC_READOUT.clearTimer = null;
      clearSpelled();
    }, 1500);
  }

  function cancelSpelledClear() {
    if (STATIC_READOUT.clearTimer) {
      clearTimeout(STATIC_READOUT.clearTimer);
      STATIC_READOUT.clearTimer = null;
    }
  }

  function clearSpelled() {
    cancelSpelledClear();
    STATIC_READOUT.spelled = "";
    STATIC_READOUT.pending = "";
    STATIC_READOUT.pendingSince = 0;
    renderSpelled();
  }

  function onHandResults(results) {
    const lm = results.multiHandLandmarks || [];
    const hd = results.multiHandedness || [];
    handState.lastLandmarks = lm;
    handState.lastHandedness = hd;

    const shown = lm.length > 0;
    $("handReadout").hidden = !shown;
    if (shown) {
      const parts = lm.map((h, i) => {
        const side = hd[i] && hd[i].label ? hd[i].label : "Hand";
        return `${side}: ${classifyGesture(h)}`;
      });
      $("handGesture").textContent = parts.join("  •  ");
      $("handCount").textContent =
        lm.length === 1 ? "1 hand tracked" : `${lm.length} hands tracked`;

      // Ease the capture box towards the hands so the signer stays centred.
      if ($("autoFrame").checked) {
        let cx = 0, cy = 0, n = 0;
        lm.forEach((h) => h.forEach((p) => { cx += p.x; cy += p.y; n++; }));
        if (n && Number.isFinite(cx) && Number.isFinite(cy)) {
          const tx = Math.max(0.30, Math.min(0.70, cx / n));
          const ty = Math.max(0.35, Math.min(0.65, cy / n));
          if (!handState.target) handState.target = { x: crop.x, y: crop.y };
          handState.target.x += (tx - handState.target.x) * 0.35;
          handState.target.y += (ty - handState.target.y) * 0.35;
          crop.x += (handState.target.x - crop.x) * 0.10;
          crop.y += (handState.target.y - crop.y) * 0.10;
          // keep the slider honest while auto-framing drives the box
          const yIn = $("cropY");
          yIn.value = crop.y.toFixed(2);
          $("cropYOut").textContent = Math.round(crop.y * 100) + "%";
          updateGuide();
        }
      }
    } else {
      $("handGesture").textContent = "—";
      $("handCount").textContent = "no hand";
      handState.target = null;
      const letterSpan = $("handLetter");
      if (letterSpan) { letterSpan.hidden = true; STATIC_READOUT.lastLetter = ""; }
      scheduleSpelledClear();   // tracker lost the hand -> wipe after 1.5 s
    }
    if (shown) updateStaticReadout();   // live letter preview (independent of auto-predict)
    updateAutoDetect(lm);          // fully-automatic prediction (no button)
    drawHands();
  }

  function drawHands() {
    const dim = sizeHandCanvas();
    if (!dim) return;
    const { W, H } = dim;
    handCtx.clearRect(0, 0, W, H);
    if (!state.cameraStream || !handState.lastLandmarks.length) return;
    const r = cropRect();
    if (!r) return;

    handState.lastLandmarks.forEach((lm, hi) => {
      const color = HAND_COLORS[hi % HAND_COLORS.length];
      const pt = (p) => landmarkToCanvas(p.x, p.y, W, H, r.vw, r.vh);

      handCtx.lineWidth = 3;
      handCtx.strokeStyle = color;
      handCtx.lineCap = "round";
      handCtx.beginPath();
      HAND_CONNECTIONS.forEach(([a, b]) => {
        const pa = pt(lm[a]), pb = pt(lm[b]);
        handCtx.moveTo(pa.x, pa.y);
        handCtx.lineTo(pb.x, pb.y);
      });
      handCtx.stroke();

      handCtx.fillStyle = color;
      lm.forEach((p) => {
        const c = pt(p);
        handCtx.beginPath();
        handCtx.arc(c.x, c.y, 3.5, 0, Math.PI * 2);
        handCtx.fill();
      });
    });
  }

  /** Drive MediaPipe while the camera is on. */
  async function handLoop() {
    if (handState.running) return;
    handState.running = true;
    const gen = ++handState.gen;   // stale loop from a fast stop->start exits
    let fails = 0;
    while (handState.running && state.cameraStream && handState.gen === gen) {
      if (handState.hands && video.readyState >= 2) {
        try {
          await handState.hands.send({ image: video });
          fails = 0;
        } catch (e) {
          // The CDN <script> can load while its WASM/model assets fail: then
          // every send() rejects, onHandResults never fires, and auto-predict
          // would die silently forever. After 5 consecutive failures go
          // offline and fall back to timer mode instead.
          if (++fails >= 5) {
            handState.available = false;
            handState.hands = null;     // clean retry on next camera start
            handCtx.clearRect(0, 0, handCanvas.width, handCanvas.height);
            $("handGesture").textContent = "Hand overlay unavailable";
            $("handCount").textContent = "offline - camera still works";
            startAutoFallback();
            break;
          }
        }
      } else {
        await new Promise((r) => setTimeout(r, 250));
      }
      // small pause so the UI stays responsive on CPU-only machines
      await new Promise((r) => setTimeout(r, 60));
    }
    if (handState.gen === gen) handState.running = false;
  }

  async function startHandTracking() {
    $("handReadout").hidden = false;
    $("handGesture").textContent = "Loading hand tracker…";
    $("handCount").textContent = "";
    const ok = await loadHands();
    if (!ok) {
      $("handGesture").textContent = "Hand overlay unavailable";
      $("handCount").textContent = "offline - camera still works";
      // No landmarks = no steady-hold detection -> fall back to a timer so
      // automatic prediction still works (less precise, but never dead).
      startAutoFallback();
      return;
    }
    if (state.cameraStream) handLoop();
  }

  /** Timed fallback used only when the MediaPipe hand tracker is offline. */
  function startAutoFallback() {
    if (!state.cameraStream) return;   // camera stopped while loading hands
    if (state.autoTimer) return;
    setAutoStatus("Auto-predict (timer mode)…", true);
    state.autoTimer = setInterval(() => {
      if (!state.cameraStream || state.capturing || !autoPredictOn()) return;
      // Respect the state machine's rules even without landmarks: a pending
      // result needs its cooldown, and in timer mode the cooldown expiry IS
      // the reset (there is no pose change to observe).
      if (AUTO.awaitingReset) {
        if (Date.now() < AUTO.nextReadyAt) return;
        AUTO.awaitingReset = false;
      }
      if (Date.now() < AUTO.nextReadyAt) return;
      if (autoModelLoaded() !== true) return;
      setAutoStatus("Sign now! Recording…", true);
      captureAndRecognize();
    }, 20000);
  }

  function stopAutoFallback() {
    if (state.autoTimer) { clearInterval(state.autoTimer); state.autoTimer = null; }
  }

  function stopHandTracking() {
    handState.running = false;
    handState.lastLandmarks = [];
    handState.target = null;
    handCtx.clearRect(0, 0, handCanvas.width, handCanvas.height);
    $("handReadout").hidden = true;
    $("handCanvas").hidden = true;
  }

  $("autoFrame").addEventListener("change", () => {
    if (!$("autoFrame").checked) {
      handState.target = null;
      crop.x = 0.50;              // back to a centred box
      updateGuide();
    }
  });

  /** Human-readable camera failure text (permission, missing device, ...). */
  function cameraErrorText(err) {
    if (!window.isSecureContext || !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia) {
      return "Camera access needs a secure page. Open the app at " +
             "http://localhost:8000 in Chrome or Edge, then start the camera again.";
    }
    const map = {
      NotAllowedError: "Camera permission was denied. Allow the camera for this page " +
                       "(click the 📷 icon in the address bar) and try again.",
      NotFoundError: "No camera was found. Connect a webcam and try again.",
      NotReadableError: "The camera is already in use by another app. " +
                        "Close Zoom/Teams/etc. and try again.",
      OverconstrainedError: "Your camera does not support the requested settings.",
      SecurityError: "The browser blocked camera access on this page. " +
                     "Open the app at http://localhost:8000.",
    };
    return map[err.name] || ("Camera unavailable: " + err.message);
  }

  $("camBtn").addEventListener("click", async () => {
    if (state.cameraStream) {
      stopCamera();
      return;
    }
    // Chrome exposes getUserMedia only in secure contexts; without this guard
    // the user would see a cryptic "Cannot read properties of undefined".
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("camOverlay").hidden = false;
      $("camOverlay").textContent = cameraErrorText(new Error("unsupported"));
      $("camStatus").textContent = "Camera could not be started.";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      state.cameraStream = stream;
      video.srcObject = stream;
      await video.play().catch(() => {});
      $("camOverlay").hidden = true;
      $("camBtn").textContent = "⏹ Stop camera";
      $("camStatus").textContent =
        "Camera live. Hold still 1.5 s to arm, then PERFORM your sign during " +
        "the 'SIGN NOW' countdown - the app predicts automatically.";
      setAutoStatus("Looking for your hands…", true);
      $("handCanvas").hidden = false;
      $("refPanel").hidden = false;      // reference photo beside the camera
      // the guide needs real video dimensions, which arrive one frame later
      video.addEventListener("loadedmetadata", updateGuide, { once: true });
      updateGuide();
      startHandTracking();
      startFrameWatch(stream);
    } catch (err) {
      $("camOverlay").hidden = false;
      $("camOverlay").textContent = cameraErrorText(err);
      $("camStatus").textContent = "Camera could not be started.";
      stopHandTracking();
    }
  });

  function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    stopFrameWatch();
    video.srcObject = null;
    $("camOverlay").hidden = false;
    $("camOverlay").textContent = "Camera is off";
    $("camBtn").textContent = "📷 Start camera";
    $("camStatus").textContent = "Camera off.";
    $("camGuide").hidden = true;
    setAutoStatus("", false);
    resetAutoDetect();
    stopAutoFallback();
    clearSpelled();
    stopHandTracking();
  }

  /* ------------------------------------------ camera frame watchdog ------
     getUserMedia can SUCCEED while the OS/driver delivers no pictures at
     all (privacy shutter closed, another app holding the device, permission
     revoked mid-session). Chrome then paints its own crossed-camera
     placeholder over the <video> and the user just sees a black box.
     This watchdog counts REAL presented frames and explains the state in
     plain words, then hides the message the moment a picture arrives. */
  const FRAME_WATCH = { timer: 0, lastCount: null, lastFrameAt: 0, warned: false };

  function cameraFrameCount() {
    if (typeof video.getVideoPlaybackQuality === "function") {
      const q = video.getVideoPlaybackQuality();
      if (q && q.totalVideoFrames > 0) return q.totalVideoFrames;
    }
    return video.currentTime;            // advances only while frames arrive
  }

  function startFrameWatch(stream) {
    stopFrameWatch();
    FRAME_WATCH.lastCount = cameraFrameCount();
    FRAME_WATCH.lastFrameAt = performance.now();
    FRAME_WATCH.warned = false;
    FRAME_WATCH.wasHidden = false;

    // permission revoked / device yanked -> shut down cleanly with a reason
    const vt = stream && stream.getVideoTracks ? stream.getVideoTracks()[0] : null;
    if (vt) {
      vt.addEventListener("ended", () => {
        if (state.cameraStream === stream) {
          stopCamera();
          $("camOverlay").hidden = false;
          $("camOverlay").textContent =
            "The camera was disconnected or its permission was revoked. " +
            "Press Start camera to try again.";
        }
      });
    }

    FRAME_WATCH.timer = setInterval(() => {
      if (!state.cameraStream) { stopFrameWatch(); return; }
      if (document.hidden) { FRAME_WATCH.wasHidden = true; return; }
      if (FRAME_WATCH.wasHidden) {
        // First tick back in view: the background dwell must not count as
        // "no picture" - re-baseline before judging (no false alarm flash).
        FRAME_WATCH.wasHidden = false;
        FRAME_WATCH.lastCount = cameraFrameCount();
        FRAME_WATCH.lastFrameAt = performance.now();
        return;
      }
      const c = cameraFrameCount();
      if (c !== FRAME_WATCH.lastCount) {
        FRAME_WATCH.lastCount = c;
        FRAME_WATCH.lastFrameAt = performance.now();
        if (FRAME_WATCH.warned) {         // picture came back -> clear warning
          FRAME_WATCH.warned = false;
          $("camOverlay").hidden = true;
          $("camStatus").textContent =
            "Camera live. Hold still 1.5 s to arm, then PERFORM your sign " +
            "during the 'SIGN NOW' countdown - the app predicts automatically.";
        }
        return;
      }
      if (!FRAME_WATCH.warned &&
          performance.now() - FRAME_WATCH.lastFrameAt > 3500) {
        FRAME_WATCH.warned = true;
        $("camOverlay").hidden = false;
        $("camOverlay").textContent =
          "The camera opened, but no picture is coming through. " +
          "Close any other app using it (Zoom/Teams), check the privacy " +
          "shutter or Fn camera key, then press Stop camera → Start camera.";
        $("camStatus").textContent =
          "No video frames arriving from the camera - see the preview.";
      }
    }, 1000);
  }

  function stopFrameWatch() {
    if (FRAME_WATCH.timer) {
      clearInterval(FRAME_WATCH.timer);
      FRAME_WATCH.timer = 0;
    }
    FRAME_WATCH.warned = false;
  }

  /* ------------------------------------------- frame capture + recognize - */
  const FRAMES = 16;            // the pretrained model consumes exactly 16 frames
  const CAPTURE_MS = 3200;      // spread the 16 frames over 3.2 seconds so the
                                // FULL movement fits (sign during "SIGN NOW")

  async function captureAndRecognize() {
    if (!state.cameraStream || state.capturing) return;
    // Set BEFORE the first await below: otherwise two callers (AUTO fire +
    // timer fallback) can both pass the guard while loadStatus() is pending
    // and record two overlapping clips.
    state.capturing = true;
    let began = false;                 // true once recording actually starts

    try {
      // Refresh status if we never got it (or it is stale) so the guard below
      // reflects reality instead of blocking on an unrelated model's warmup.
      if (!state.status) {
        try { await loadStatus(); } catch (e) { /* handled in loadStatus */ }
      }
      const status = state.status;
      const def = status && status.models
        ? status.models.find((m) => m.key === status.default_model) : null;

      if (status && status.warmup && status.warmup.state === "loading" && !(def && def.loaded)) {
        $("camStatus").textContent = "The pretrained model is still loading - one moment…";
        return;
      }
      if (status && def && !def.loaded) {
        $("camStatus").textContent =
          status.warmup && status.warmup.state === "error"
            ? "The model failed to load: " + (status.warmup.message || "unknown error") +
              " - open the 'Vocabulary & Model Info' tab and press 'Load this model'."
            : "The model is not loaded yet - open the 'Vocabulary & Model Info' tab to load it.";
        return;
      }

      began = true;
      $("camBtn").disabled = true;
      setAutoStatus("Analyzing…", true);
      AUTO.inputError = false;               // fresh attempt: allow status text

      // 1) record the clip --------------------------------------------
      const clip = await recordClip();
      const frames = clip.frames;
      if (!state.cameraStream) {
        // recordClip() stops early when the stream dies: a half-recorded
        // clip is garbage input - say so instead of predicting on it.
        const e = new Error(
          "The camera stopped during the recording (device disconnected or " +
          "permission revoked). Press Start camera to try again.");
        e.input = true;
        throw e;
      }
      if (!frames.length) {
        const e = new Error(
          "No frames could be read from the camera. The feed may still be " +
          "starting - wait a second and try again.");
        e.input = true;
        throw e;
      }

      // Show the user exactly what will be sent - and reject dead input
      // BEFORE spending ~30 s of CPU on it. A black or frozen picture is
      // what turns every sign into the same confident (wrong) word: the
      // model maps featureless clips to one attractor class (measured:
      // blank frame -> "candy" at 87%).
      showCapturedFrames(frames, clip.stats);
      const st = clip.stats;
      if (st && st.brightness < 10) {
        const e = new Error(
          "The camera picture is completely black, so there is nothing to " +
          "recognize. Check the privacy shutter / lens cover, close any other " +
          "app that is using the camera, or press the Fn camera key - then " +
          "press Stop camera → Start camera.");
        e.input = true;
        throw e;
      }
      // "frozen" only when BOTH measures show no life. A valid sign that
      // returns to its starting pose has changed (first->last) ~0 but a clear
      // frame-to-frame motion, so judging on first->last alone would reject
      // perfectly good clips.
      const life = st ? Math.max(st.changed, st.motion) : 0;
      if (st && life < 0.004) {
        const e = new Error(
          "Nothing in the picture changed during the whole recording, so " +
          "there is no sign to recognize. Either the video feed is frozen " +
          "(close other camera apps, then Stop → Start camera), you are " +
          "outside the dashed box, or the sign was not performed DURING the " +
          "\"SIGN NOW\" countdown - holding still only ARMS the recorder, " +
          "then you move while it counts down.");
        e.input = true;
        throw e;
      }

      // 2) send it to the pretrained model ----------------------------
      $("camCountdown").hidden = true;
      $("camProgress").hidden = false;
      $("camProgressFill").style.width = "100%";
      // Test-time augmentation averages 3 temporal windows: slower, but it
      // measurably raises top-1 accuracy on real WLASL clips.
      const tta = $("ttaToggle") && $("ttaToggle").checked;
      const crops = tta ? 3 : 1;
      $("camStatus").textContent =
        `Analyzing ${frames.length} frames with the pretrained VideoMAE model ` +
        (crops > 1
          ? `(${crops} passes for better accuracy, about ${11 * crops} seconds on CPU)…`
          : "(about 5-12 seconds on CPU)…");
      $("predWord").textContent = "…";

      const modelKey = state.status ? state.status.default_model : null;
      // No request may hang forever: a stalled server must not leave the
      // camera button disabled and the auto machine frozen (dead kiosk).
      const ctrl = new AbortController();
      const killTimer = setTimeout(() => ctrl.abort(), 90000);
      let result;
      try {
        result = await post("/api/recognize",
                            { frames, model: modelKey, temporal_crops: crops },
                            { signal: ctrl.signal });
      } finally {
        clearTimeout(killTimer);
      }

      renderPrediction(result);
      // Borderline case: the clip barely changed. Still show the result,
      // but tell the user why it is likely wrong instead of letting a
      // confident-looking word pass unexplained. The note under the
      // thumbnails is sticky (the status line loops), so mirror it there.
      if (st && life < 0.012) {
        const warn = "The clip barely moved - perform the sign DURING the " +
          "\"SIGN NOW\" countdown (holding still only arms the recorder).";
        $("camStatus").textContent += " Note: " + warn;
        const note = $("predFramesNote");
        if (note) {
          note.textContent = (note.textContent ? note.textContent + " • " : "") + warn;
          note.hidden = false;
        }
      }
      addHistory(result);
      appendTranscript(result.gloss);
      // Auto-speaking every result gets noisy (and will be much noisier once
      // predictions fire automatically), so the user can turn it off.
      if ($("autoSpeak") && $("autoSpeak").checked) {
        speakResult(result.gloss, "Recognized and spoken.");
      } else {
        $("ttsStatus").textContent = 'Press 🔊 to speak "' + result.gloss + '".';
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        err = new Error("The server did not answer within 90 seconds - check " +
                        "the server terminal for errors, then try again.");
      }
      $("predWord").textContent = "—";
      $("predWord").classList.remove("low-conf");  // no stale styling
      $("predMeta").textContent = "";              // no stale model line
      $("speakBtn").disabled = true;               // nothing new to speak
      $("repeatBtn").disabled = true;
      // Input-quality rejections (black / frozen picture) already carry a
      // full explanation - do not bury it behind "Recognition failed:".
      $("camStatus").textContent = err.input ? err.message
                                             : "Recognition failed: " + err.message;
      if (err.input) AUTO.inputError = true;   // keep the message on screen
      $("topK").innerHTML = "";
      $("confBlock").hidden = true;
      // 409 = model still downloading / missing, 503 = model not usable:
      // re-poll the server so the pill and the guard above recover on their own.
      if (err.status === 409 || err.status === 503) {
        clearInterval(state.statusTimer);
        state.statusTimer = setTimeout(loadStatus, 500);
      }
    } finally {
      state.capturing = false;
      $("camBtn").disabled = false;
      setTimeout(() => { $("camProgress").hidden = true; $("camProgressFill").style.width = "0%"; }, 600);
      if ($("camCountdown")) $("camCountdown").hidden = true;
      // Automatic mode: cool down, and wait for the signer to change/reset
      // the pose before predicting again (never hammer the same held sign).
      AUTO.awaitingReset = true;
      AUTO.nextReadyAt = Date.now() + AUTO.COOLDOWN_MS;
      // Fresh status baseline: the looping status machine must not clobber
      // the result/diagnosis message the instant capture ends.
      AUTO.statusAt = Date.now();
      // The sign was performed DURING the capture, so the very first frame
      // after it is NOT "the pose changed": seed an empty baseline so only a
      // genuinely new pose clears awaitingReset (otherwise the same held
      // sign re-fires every ~5 s).
      AUTO.prevCx = AUTO.prevCy = null;
      AUTO.prevGesture = null;
      if (state.cameraStream && autoPredictOn()) {
        setAutoStatus("Watching again shortly…", true);
      } else if (state.cameraStream) {
        setAutoStatus("Auto-predict off", true);
      }
    }
  }

  /* ------------------------------------- input-quality stats for a clip --
     Every captured frame is thumbnailed to 32x24 so we can tell, BEFORE
     spending ~30 s of CPU inference, whether the camera actually gave us a
     usable picture: a black frame (covered lens) or a clip where nothing
     moves (frozen feed, or the signer never performed the sign during the
     countdown) would otherwise come back as a confidently wrong word. */
  function clipStats(sigs, bright) {
    if (!sigs.length) return null;
    const n = sigs.length;
    const brightness = bright.reduce((a, b) => a + b, 0) / n;
    let motion = 0;
    for (let i = 1; i < n; i++) {
      let s = 0;
      const a = sigs[i - 1], b = sigs[i];
      for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]);
      motion += s / a.length;
    }
    motion = n > 1 ? motion / (n - 1) / 255 : 0;
    let changed = 0;
    const f = sigs[0], l = sigs[n - 1];
    for (let j = 0; j < f.length; j++) changed += Math.abs(f[j] - l[j]);
    changed = changed / f.length / 255;
    return { brightness, motion, changed, frames: n };
  }

  /** Grab FRAMES frames spread over CAPTURE_MS from the live <video>,
      cropped to the signing box (4:3, matching the training data).
      Resolves { frames, stats } - stats describes what the clip looked like
      (brightness / movement) so bad input can be rejected up front. */
  function recordClip() {
    return new Promise((resolve) => {
      const frames = [];
      const sigs = [];
      const bright = [];
      const canvas = document.createElement("canvas");
      canvas.width = OUT_W;
      canvas.height = OUT_H;
      const ctx = canvas.getContext("2d");
      const stat = document.createElement("canvas");
      stat.width = 32; stat.height = 24;
      const statCtx = stat.getContext("2d");
      const interval = CAPTURE_MS / FRAMES;
      const started = Date.now();
      // Freeze the box for the whole clip so every frame is framed identically.
      const box = cropRect();
      const done = () => {
        clearInterval(timer);
        $("camCountdown").hidden = true;
        resolve({ frames, stats: clipStats(sigs, bright) });
      };

      $("camCountdown").hidden = false;

      const timer = setInterval(() => {
        if (!state.cameraStream) { done(); return; }
        const remain = Math.max(0, (CAPTURE_MS - (Date.now() - started)) / 1000);
        $("camCountdown").textContent =
          remain > 0.05 ? "SIGN NOW  " + remain.toFixed(1) + "s" : "";
        $("camProgress").hidden = false;
        $("camProgressFill").style.width =
          Math.min(100, ((Date.now() - started) / CAPTURE_MS) * 100) + "%";

        try {
          if (box) {
            // Crop the signing region instead of stretching the whole wide
            // shot: this is what lines the input up with the WLASL training
            // framing (signer fills a 4:3 frame).
            ctx.drawImage(video, box.sx, box.sy, box.sw, box.sh,
                          0, 0, canvas.width, canvas.height);
          } else {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          }
          frames.push(canvas.toDataURL("image/jpeg", 0.85));
          // Downscale for the input-quality stats (brightness + movement).
          statCtx.drawImage(canvas, 0, 0, stat.width, stat.height);
          const d = statCtx.getImageData(0, 0, stat.width, stat.height).data;
          const sig = new Float32Array(stat.width * stat.height);
          let sum = 0;
          for (let i = 0, j = 0; i < d.length; i += 4, j++) {
            const v = (d[i] + d[i + 1] + d[i + 2]) / 3;
            sig[j] = v;
            sum += v;
          }
          sigs.push(sig);
          bright.push(sum / sig.length);
        } catch (e) { /* frame skipped */ }

        if (frames.length >= FRAMES || Date.now() - started >= CAPTURE_MS) {
          done();
        }
      }, interval);
    });
  }

  /* ------------------------------------- fully-automatic sign detection ----
     There is no Recognize button: while the camera runs the app watches the
     hand overlay and fires captureAndRecognize() itself once the signer has
     held a sign STEADY for HOLD_MS. After every result it cools down and
     waits for the pose to change (or the hands to leave frame) before it
     fires again - never hammering the same held sign.                      */
  const AUTO = {
    HOLD_MS: 1500,          // steady time required before recording starts
    COOLDOWN_MS: 5000,      // quiet period after each finished prediction
    MOTION_EPS: 0.02,       // max centroid movement per frame (normalized)
    steadySince: 0,         // when the current still-hold began
    prevCx: null,           // previous frame's hand centroid
    prevCy: null,
    prevGesture: null,      // gesture observed on the previous frame
    gestureAtResult: null,  // gesture that produced the last prediction
    awaitingReset: false,   // true after a result until the pose changes
    inputError: false,      // last capture was rejected (black/frozen feed):
                            // keep the explanation on screen instead of the
                            // "Predicted ..." status until the user resets
    nextReadyAt: 0,         // timestamp when the cooldown ends
    lastStatusFetch: 0,
    statusAt: 0,
  };

  function autoPredictOn() {
    const cb = $("autoPredict");
    return !cb || cb.checked;      // checkbox missing -> behave automatically
  }

  function setAutoStatus(text, show) {
    const box = $("autoStatus");
    if (!box) return;
    box.hidden = !show;
    if (text) $("autoStatusText").textContent = text;
  }

  function resetAutoDetect() {
    AUTO.steadySince = 0;
    AUTO.prevCx = AUTO.prevCy = null;
    AUTO.prevGesture = null;
    AUTO.gestureAtResult = null;
    AUTO.awaitingReset = false;
    AUTO.nextReadyAt = 0;
  }

  /** Cheap readiness probe for the auto-fire decision (null = unknown). */
  function autoModelLoaded() {
    const st = state.status;
    if (!st) return null;
    const def = st.models.find((m) => m.key === st.default_model);
    return !!(def && def.loaded);
  }

  /** Called from onHandResults on every tracked frame. */
  function updateAutoDetect(lm) {
    if (!state.cameraStream || state.capturing) { AUTO.steadySince = 0; return; }
    if (!autoPredictOn()) {
      AUTO.steadySince = 0;
      setAutoStatus("Auto-predict off", true);
      return;
    }
    const now = Date.now();

    // --- no hand in frame ------------------------------------------------
    if (!lm.length) {
      AUTO.steadySince = 0;
      AUTO.prevCx = AUTO.prevCy = null;
      AUTO.prevGesture = null;
      AUTO.awaitingReset = false;          // hands leaving frame = a reset
      AUTO.inputError = false;
      if (now - AUTO.statusAt > 500) {
        AUTO.statusAt = now;
        setAutoStatus("Looking for your hands…", true);
        $("camStatus").textContent =
          "Show your hands inside the dashed box - prediction starts automatically.";
      }
      return;
    }

    // --- centroid + gesture of the first hand ----------------------------
    const h = lm[0];
    let cx = 0, cy = 0;
    h.forEach((p) => { cx += p.x; cy += p.y; });
    cx /= h.length; cy /= h.length;
    const gesture = classifyGesture(h);
    const moved = AUTO.prevCx !== null &&
      Math.hypot(cx - AUTO.prevCx, cy - AUTO.prevCy) > AUTO.MOTION_EPS;
    const gestureChanged = AUTO.prevGesture !== null && gesture !== AUTO.prevGesture;
    AUTO.prevCx = cx; AUTO.prevCy = cy; AUTO.prevGesture = gesture;

    // --- after a result: wait for the signer to change pose --------------
    if (AUTO.awaitingReset) {
      if (!moved && !gestureChanged) {
        AUTO.steadySince = 0;
        if (now - AUTO.statusAt > 600) {
          AUTO.statusAt = now;
          if (AUTO.inputError) {
            // A black/frozen clip was rejected: the explanation in camStatus
            // must survive this status loop (it is the whole diagnosis).
            setAutoStatus("Fix the camera picture (see message), then change your pose to retry", true);
          } else {
            setAutoStatus("Waiting for your next sign…", true);
            $("camStatus").textContent =
              'Predicted "' + (AUTO.gestureAtResult || "sign") +
              '". Change your sign (or lower your hands) to predict again.';
          }
        }
        return;
      }
      AUTO.awaitingReset = false;          // a NEW sign is being formed
      AUTO.inputError = false;             // ...so normal status text resumes
    }

    // --- steady-hold timer ----------------------------------------------
    if (moved || gestureChanged) {
      AUTO.steadySince = now;              // motion restarts the hold
    } else if (!AUTO.steadySince) {
      AUTO.steadySince = now;
    }
    const held = now - AUTO.steadySince;

    if (held < AUTO.HOLD_MS) {
      if (now - AUTO.statusAt > 350) {
        AUTO.statusAt = now;
        if (held < 400) {
          setAutoStatus("Hold to arm…", true);
          $("camStatus").textContent =
            "Hand detected - hold still for 1.5 s to arm the recorder, " +
            "then PERFORM your sign during the countdown.";
        } else {
          setAutoStatus("Hold still… " + (held / 1000).toFixed(1) + " s", true);
          $("camStatus").textContent =
            "Holding steady - recording starts in " +
            ((AUTO.HOLD_MS - held) / 1000).toFixed(1) + " s…";
        }
      }
      return;
    }

    // --- hold reached: check cooldown + model, then FIRE -----------------
    if (now < AUTO.nextReadyAt) {
      if (now - AUTO.statusAt > 700) {
        AUTO.statusAt = now;
        const left = Math.ceil((AUTO.nextReadyAt - now) / 1000);
        setAutoStatus("Ready in " + left + " s…", true);
      }
      return;
    }
    const loaded = autoModelLoaded();
    if (loaded === null) {
      if (now - AUTO.lastStatusFetch > 3000) {
        AUTO.lastStatusFetch = now;
        loadStatus();                       // refresh state.status
      }
      AUTO.nextReadyAt = now + 3000;
      setAutoStatus("Checking the model…", true);
      return;
    }
    if (!loaded) {
      AUTO.nextReadyAt = now + 3000;
      setAutoStatus("Model not ready…", true);
      $("camStatus").textContent =
        "The pretrained model is not loaded yet - open the 'Vocabulary & " +
        "Model Info' tab and press 'Load this model'.";
      return;
    }

    AUTO.gestureAtResult = gesture;         // what the "reset" must differ from
    AUTO.steadySince = 0;
    setAutoStatus("Recording " + (CAPTURE_MS / 1000).toFixed(1) + " s…", true);
    captureAndRecognize();                  // async; sets state.capturing
  }

  /* ------------------------------------------------ reference photos ------
     The manifest maps each WLASL-100 gloss to a JPEG extracted from a real
     dataset clip (tools/make_reference_images.py), shown beside the camera
     so the user can copy the pose.                                       */
  const ref = { promise: null, manifest: null, current: "" };

  /** Shared promise: every caller waits for the SAME fetch, so a caller that
      arrives while the first request is still in flight gets the manifest,
      not a premature null (which would stick forever). */
  function loadReferenceManifest() {
    if (!ref.promise) {
      ref.promise = fetch("img/reference/manifest.json", { cache: "no-cache" })
        .then((res) => (res.ok ? res.json() : null))
        .then((m) => {
          ref.manifest = m;
          // A transient failure must not poison the session: drop the cached
          // promise so the NEXT caller retries instead of getting null forever.
          if (!m) ref.promise = null;
          return m;
        })
        .catch(() => {
          ref.manifest = null;
          ref.promise = null;
          return null;
        });
    }
    return ref.promise;
  }

  async function showReference(gloss) {
    const panel = $("refPanel");
    if (!panel) return;
    panel.hidden = false;
    const img = $("refImage");
    const cap = $("refCaption");
    const m = await loadReferenceManifest();
    const entry = m && gloss ? m[gloss] : null;
    if (!entry) {
      img.hidden = true;
      cap.textContent = gloss
        ? `No reference photo for "${gloss}" yet - run tools/make_reference_images.py.`
        : "Reference sign appears here.";
      return;
    }
    ref.current = gloss;
    img.hidden = false;
    img.onerror = () => {
      img.hidden = true;
      cap.textContent = "Reference image failed to load.";
    };
    img.src = "img/reference/" + entry.file;
    img.alt = "Reference photo of the sign " + gloss;
    cap.textContent =
      `Reference: sign "${gloss.toUpperCase()}" - copy this pose, then hold it steady.`;
  }

  async function fillPracticeSigns() {
    const sel = $("practiceSign");
    if (!sel) return;
    const m = await loadReferenceManifest();
    if (!m || !Object.keys(m).length) {
      sel.disabled = true;
      sel.options[0].text = "reference photos unavailable";
      return;
    }
    Object.keys(m).sort().forEach((g) => {
      const o = document.createElement("option");
      o.value = g;
      o.textContent = g;
      sel.appendChild(o);
    });
  }

  /** The 100 words the video model can actually predict, as tap-to-see
      chips beside the camera - so nobody signs a word the 100-class model
      has never heard of and gets a guaranteed-wrong answer. */
  async function fillDemoWords() {
    const box = $("demoWordChips");
    if (!box) return;
    const m = await loadReferenceManifest();
    if (!m) return;
    Object.keys(m).sort().forEach((g) => {
      const entry = m[g];
      if (entry && entry.file && entry.file.indexOf("letters/") === 0) return;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "word-chip";
      b.textContent = g;
      b.title = "Show the reference photo for " + g;
      b.addEventListener("click", () => {
        showReference(g);
        const sel = $("practiceSign");
        if (sel) sel.value = g;
      });
      box.appendChild(b);
    });
  }

  $("practiceSign").addEventListener("change", (e) => {
    if (e.target.value) showReference(e.target.value);
  });


  /** Show the first / middle / last captured frame so the user can see
      exactly what the model was given (catches black, frozen or badly
      framed input at a glance) plus a one-line quality summary. */
  function showCapturedFrames(frames, stats) {
    const box = $("predFrames");
    if (!box) return;
    const picks = frames.length >= 3
      ? [frames[0], frames[Math.floor(frames.length / 2)],
         frames[frames.length - 1]]
      : frames.slice();
    ["pfStart", "pfMid", "pfEnd"].forEach((id, i) => {
      const img = $(id);
      if (!img) return;
      if (i < picks.length) {
        img.src = picks[i];
        img.hidden = false;
      } else {
        img.removeAttribute("src");
        img.hidden = true;
      }
    });
    box.hidden = false;
    const note = $("predFramesNote");
    if (note) {
      if (stats) {
        note.textContent =
          `${stats.frames} frames • brightness ${Math.round(stats.brightness)}/255 ` +
          `• movement ${((stats.changed || 0) * 100).toFixed(1)}% first→last`;
        note.hidden = false;
      } else {
        note.hidden = true;
      }
    }
  }

  function renderPrediction(result) {
    $("predWord").textContent = result.gloss.toUpperCase();

    const conf = result.confidence;
    $("confBlock").hidden = false;
    $("confValue").textContent = fmtPct(conf);
    $("confFill").style.width = (conf * 100).toFixed(1) + "%";

    const box = $("topK");
    box.innerHTML = "";
    result.top_k.forEach((item, i) => {
      const row = el("div", "topk-row" + (i === 0 ? " best" : "") + " clickable");
      row.title = "Show the reference photo for " + item.gloss;
      row.addEventListener("click", () => showReference(item.gloss));
      row.appendChild(el("span", "name", item.gloss));
      const bar = el("span", "bar");
      const fill = el("i");
      fill.style.width = Math.max(2, item.confidence * 100) + "%";
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("span", "val", fmtPct(item.confidence)));
      box.appendChild(row);
    });

    // Reference photo of the predicted sign, beside the camera.
    showReference(result.gloss);

    $("predMeta").textContent =
      `Model: ${result.model_label} • ${result.num_classes} glosses • ` +
      `inference ${result.inference_seconds}s • ${result.frames_received} frames ` +
      `${result.input_size[1]}×${result.input_size[0]} • ` +
      `published top-1 ${fmtPct(result.published_top1)} / top-5 ${fmtPct(result.published_top5)} ` +
      `on the WLASL test set (from the model card)`;

    $("speakBtn").disabled = false;
    $("repeatBtn").disabled = false;
    if (conf < 0.5) {
      // Honest, actionable feedback instead of a bare number.
      $("camStatus").textContent =
        `Predicted "${result.gloss}" but confidence is low (${fmtPct(conf)}). ` +
        "Sign a word from the 100-word list beside the camera, make the full " +
        "movement during the 'SIGN NOW' countdown, and fill the dashed box " +
        "with your upper body - then try again.";
      $("predWord").classList.add("low-conf");
      // The status line is throttled/looped by the auto machine, so mirror
      // the advice into the sticky note under the thumbnails - it survives
      // the status loop and stays until the next capture replaces it.
      const lcNote = $("predFramesNote");
      if (lcNote) {
        lcNote.textContent = (lcNote.textContent ? lcNote.textContent + " • " : "") +
          "Low confidence - sign one of the 100 words from the list, with full movement inside the box.";
        lcNote.hidden = false;
      }
    } else {
      $("camStatus").textContent =
        `Predicted "${result.gloss}" at ${fmtPct(conf)} confidence.`;
      $("predWord").classList.remove("low-conf");
    }
  }

  /* ------------------------------------------------------- TTS controls - */
  function speakResult(gloss, statusMsg) {
    const text = Voice.glossToSpeech(gloss);
    if (!text) return;
    state.lastSpeech = text;
    const ok = Voice.speak(text, {
      onEnd: () => { $("ttsStatus").textContent = "Spoken: “" + text + "”"; },
      onError: (msg) => { $("ttsStatus").textContent = msg; },
    });
    if (ok) {
      $("ttsStatus").textContent = (statusMsg || "Speaking") + " “" + text + "”";
    }
  }

  $("speakBtn").addEventListener("click", () => {
    if (state.lastResult) speakResult(state.lastResult.gloss, "Speaking:");
  });
  $("repeatBtn").addEventListener("click", () => {
    if (state.lastSpeech) {
      Voice.speak(state.lastSpeech, {
        onEnd: () => { $("ttsStatus").textContent = "Repeated: “" + state.lastSpeech + "”"; },
        onError: (msg) => { $("ttsStatus").textContent = msg; },
      });
      $("ttsStatus").textContent = "Repeating…";
    } else if (state.lastResult) {
      speakResult(state.lastResult.gloss, "Speaking:");
    }
  });

  /* ------------------------------------------------------ history table - */
  function addHistory(result) {
    state.lastResult = result;
    const now = new Date();
    state.history.unshift({
      time: now.toLocaleTimeString(),
      gloss: result.gloss,
      confidence: result.confidence,
      model: result.model_label,
    });
    renderHistory();
  }

  function renderHistory() {
    const body = $("historyBody");
    body.innerHTML = "";
    if (!state.history.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No predictions yet.");
      td.colSpan = 5;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    state.history.forEach((h, i) => {
      const tr = el("tr");
      tr.appendChild(el("td", "", String(state.history.length - i)));
      tr.appendChild(el("td", "", h.time));
      tr.appendChild(el("td", "", h.gloss));
      tr.appendChild(el("td", "conf", fmtPct(h.confidence)));
      tr.appendChild(el("td", "", h.model));
      body.appendChild(tr);
    });
  }

  $("clearHistory").addEventListener("click", () => {
    state.history = [];
    renderHistory();
    $("transcript").textContent = "Recognized words build up here…";
    $("transcript").className = "transcript muted";
  });

  function appendTranscript(gloss) {
    const box = $("transcript");
    if (box.classList.contains("muted")) {
      box.innerHTML = "";
      box.className = "transcript";
    }
    box.appendChild(el("span", "word", gloss.toUpperCase()));
  }

  /* ======================================= FEATURE C: model information = */
  function renderModelInfo(status) {
    const box = $("modelInfo");
    box.innerHTML = "";

    const warm = status.warmup || {};
    const warmDiv = el("div", "dataset-item");
    warmDiv.appendChild(el("strong", "", "Startup status: "));
    warmDiv.appendChild(document.createTextNode(warm.message || "—"));
    box.appendChild(warmDiv);

    status.models.forEach((m) => {
      const block = el("div", "model-block");
      const title = el("h2");
      title.appendChild(document.createTextNode(m.label));
      const badge = el("span", "badge " + (m.loaded ? "on" : (m.downloaded ? "off" : "off")),
                       m.loaded ? "loaded" : (m.downloaded ? "downloaded" : "not downloaded"));
      title.appendChild(badge);
      block.appendChild(title);

      const dl = el("dl", "kv");
      const rows = [
        ["Architecture", m.architecture],
        ["Glosses (classes)", String(m.num_classes)],
        ["Input", `${m.num_frames} video frames`],
        ["Published top-1 accuracy", fmtPct(m.published_top1) + " (WLASL test set)"],
        ["Published top-5 accuracy", fmtPct(m.published_top5)],
        ["Published F1", m.published_f1.toFixed(3)],
        ["Trained on", m.trained_on],
        ["License", m.license],
        ["Source", m.source],
        ["Download size", "≈ " + m.size_mb + " MB"],
        ["Local state", m.state + (m.error ? " - " + m.error : "")],
      ];
      rows.forEach(([k, v]) => {
        dl.appendChild(el("dt", "", k));
        const dd = el("dd");
        if (String(v).startsWith("http")) {
          const a = el("a", "", v);
          a.href = v; a.target = "_blank"; a.rel = "noopener";
          dd.appendChild(a);
        } else {
          dd.textContent = v;
        }
        dl.appendChild(dd);
      });
      block.appendChild(dl);

      const btn = el("button", "primary", m.loaded ? "✅ In use" : "⬇ Load this model");
      btn.style.marginTop = "12px";
      btn.disabled = m.loaded || (warm.state === "loading");
      btn.addEventListener("click", async () => {
        btn.textContent = "Loading…";
        try {
          await post("/api/model/load", { key: m.key });
          setTimeout(loadStatus, 800);
        } catch (err) {
          btn.textContent = "Failed: " + err.message;
        }
      });
      block.appendChild(btn);

      box.appendChild(block);
    });
  }

  function renderDatasetInfo(status) {
    const box = $("datasetInfo");
    const lib = status.library || {};
    box.innerHTML = "";
    box.className = "dataset-list";

    const items = [
      {
        title: "ASL recognition dataset - WLASL (Word-Level American Sign Language)",
        body: "The pretrained classifier was trained on WLASL, a large public benchmark of " +
              "English glosses signed on video by many different signers, with varied " +
              "speeds, backgrounds and recording conditions. Two published VideoMAE " +
              "checkpoints are bundled: WLASL-100 (100 everyday glosses, 57.0% top-1 / " +
              "82.2% top-5 published) and WLASL-2000 (2000 glosses, 6.9% top-1 / 12.4% " +
              "top-5 published). Weights download automatically - you never train anything.",
        links: [
          ["WLASL dataset & paper (github.com/dxli94/WLASL)", "https://github.com/dxli94/WLASL"],
          ["WLASL-100 model on Hugging Face", status.models[0] ? status.models[0].source : ""],
          ["WLASL-2000 model on Hugging Face", status.models[1] ? status.models[1].source : ""],
        ],
      },
      {
        title: "Voice / text-to-sign vocabulary & animation library",
        body: `A structured ASL sign library created for this project: ${lib.signs || "…"} sign ` +
              `definitions (handshape, location, movement, palm orientation, duration) ` +
              `plus all ${lib.alphabet || 26} fingerspelled letters, grouped into ` +
              `${lib.categories || "…"} categories, and ${lib.sentences || "…"} phrasebook ` +
              "entries with authentic ASL sentence structure. Every gloss shown by the " +
              "avatar exists in data/asl_signs.json - nothing is faked at runtime.",
        links: [
          ["ASL University (Lifeprint) - sign references", "https://www.lifeprint.com/asl101/"],
          ["Gallaudet University - ASL resources", "https://www.gallaudet.edu/"],
        ],
      },
      {
        title: "Speech input / output",
        body: "Speech-to-text and text-to-speech use the browser's built-in Web Speech API " +
              "(Chrome / Edge). No audio is sent to our own servers.",
        links: [],
      },
    ];

    items.forEach((it) => {
      const div = el("div", "dataset-item");
      div.appendChild(el("strong", "", it.title));
      div.appendChild(el("p", "muted", it.body));
      it.links.forEach(([label, url]) => {
        if (!url) return;
        const p = el("p");
        const a = el("a", "", "↗ " + label);
        a.href = url; a.target = "_blank"; a.rel = "noopener";
        p.appendChild(a);
        div.appendChild(p);
      });
      box.appendChild(div);
    });

    if (lib.disclaimer) {
      const d = el("div", "dataset-item");
      d.appendChild(el("strong", "", "Animation library disclaimer"));
      d.appendChild(el("p", "muted", lib.disclaimer));
      box.appendChild(d);
    }
  }

  /* ============================================ FEATURE C: vocabulary === */
  async function loadVocabulary() {
    try {
      const data = await api("/api/vocabulary");
      const meta = $("vocabMeta");
      meta.textContent =
        `${data.meta.total_signs} signs in ${data.categories.length} categories ` +
        `- every tag below really exists in the animation library.`;

      const box = $("vocabBrowser");
      box.innerHTML = "";
      data.categories.forEach((cat) => {
        const wrap = el("div", "vocab-cat");
        const h = el("h3");
        h.appendChild(document.createTextNode(cat.name + " "));
        h.appendChild(el("span", "", "(" + cat.signs.length + ")"));
        wrap.appendChild(h);
        const tags = el("div", "vocab-tags");
        cat.signs.forEach((s) => tags.appendChild(el("span", "vocab-tag", s)));
        wrap.appendChild(tags);
        box.appendChild(wrap);
      });
    } catch (err) {
      $("vocabBrowser").textContent = "Could not load vocabulary: " + err.message;
    }
  }

  /* ============================================ UPDATE CENTER (tab D) === */
  const upd = { timer: null, running: false };

  function updSet(id, text) {
    const node = $(id);
    if (node) node.textContent = text;
  }

  function setUpdButtons(busy) {
    ["updRefresh", "updPull", "updRetrain"].forEach((id) => {
      const b = $(id);
      if (b) b.disabled = busy;
    });
  }

  function renderUpdateLog(log) {
    const box = $("updLog");
    if (!box) return;
    box.innerHTML = "";
    log.forEach((entry) => {
      const cls = entry.level === "ok" ? "ok" : entry.level === "err" ? "err" : "";
      const line = el("div", cls);
      line.textContent = (entry.t ? entry.t + "  " : "") + entry.msg;
      box.appendChild(line);
    });
    box.scrollTop = box.scrollHeight;
  }

  async function loadUpdateStatus() {
    try {
      const st = await api("/api/update/status");
      const g = st.git || {};
      updSet("updCommit", g.commit || "n/a");
      const cnode = $("updCommit");
      if (cnode) {
        cnode.title = (g.branch || "") + " — " + (g.message || "") +
          (g.dirty ? "  (uncommitted changes)" : "");
      }
      const m = st.model || {};
      updSet("updAcc", m.top1 != null ? m.top1 + "%" : "—");
      updSet("updSamples",
             m.n_samples != null ? Number(m.n_samples).toLocaleString() : "—");
      const ds = st.datasets || [];
      updSet("updDatasets", ds.filter((d) => d.present).length + "/" + ds.length);

      const health = $("updHealth");
      if (health) {
        if (st.healthy) {
          health.textContent = "✅ All systems OK — datasets on disk, letter model " +
            "trained (" + (m.top1 != null ? m.top1 + "% top-1" : "metrics n/a") +
            "), " + st.deps.filter((d) => d.ok).length + "/" + st.deps.length +
            " packages" + (g.dirty ? ", ⚠ local uncommitted changes" : "") + ".";
        } else {
          health.textContent = "⚠ " + (st.issues || []).join(" • ");
        }
      }

      if (st.job && st.job.state === "running") startUpdatePolling();
      else if (st.job && st.job.state !== "idle" && !upd.timer) {
        // a job finished earlier (e.g. before this tab was opened) - show it
        api("/api/update/log").then(renderUpdateLog).catch(() => {});
      }
    } catch (err) {
      updSet("updHealth", "Could not reach the update API: " + err.message);
    }
  }

  function startUpdatePolling() {
    upd.running = true;
    setUpdButtons(true);
    const prog = $("updProgress");
    const lbl = $("updProgressLabel");
    if (prog) prog.hidden = false;
    if (lbl) lbl.hidden = false;
    if (upd.timer) return;
    upd.timer = setInterval(pollUpdateLog, 1200);
    pollUpdateLog();
  }

  async function pollUpdateLog() {
    let data;
    try {
      data = await api("/api/update/log");
      upd.fails = 0;
    } catch (err) {
      // If the server dies mid-update, give up after ~12 s instead of
      // spinning forever with the Update buttons locked and no message.
      upd.fails = (upd.fails || 0) + 1;
      if (upd.fails >= 10) {
        clearInterval(upd.timer);
        upd.timer = null;
        upd.running = false;
        setUpdButtons(false);
        const lbl = $("updProgressLabel");
        if (lbl) {
          lbl.textContent =
            "❌ Lost contact with the server during the update - check the server terminal, then refresh.";
        }
      }
      return;                       // transient - next tick retries
    }
    renderUpdateLog(data.log || []);
    const pct = Math.max(0, Math.min(100, data.progress || 0));
    const fill = $("updProgressFill");
    if (fill) fill.style.width = pct + "%";
    const lbl = $("updProgressLabel");
    if (lbl) {
      lbl.textContent = (data.action === "retrain" ? "Retraining" : "Pulling") +
        "… " + pct + "%";
    }
    if (data.state !== "running") {
      clearInterval(upd.timer);
      upd.timer = null;
      upd.running = false;
      setUpdButtons(false);
      if (lbl) {
        lbl.textContent = data.state === "done"
          ? "✅ Update finished (" + pct + "%)."
          : "❌ Update failed — see the log for details.";
      }
      loadUpdateStatus();
    }
  }

  async function startUpdate(action) {
    const ask = action === "pull"
      ? "Pull the latest code from GitHub now?"
      : "Retrain the letter model now? (~1–2 min, uses the cached datasets)";
    if (!window.confirm(ask)) return;
    try {
      await post("/api/update/run", { action });
    } catch (err) {
      renderUpdateLog([{ t: "", msg: err.message, level: "err" }]);
      return;
    }
    startUpdatePolling();
  }

  const updRefreshBtn = $("updRefresh");
  if (updRefreshBtn) updRefreshBtn.addEventListener("click", loadUpdateStatus);
  const updPullBtn = $("updPull");
  if (updPullBtn) updPullBtn.addEventListener("click", () => startUpdate("pull"));
  const updRetrainBtn = $("updRetrain");
  if (updRetrainBtn) updRetrainBtn.addEventListener("click", () => startUpdate("retrain"));

  /* ================================================================ init = */
  function init() {
    loadStatus();
    loadExamples();
    loadVocabulary();
    loadUpdateStatus();
    renderHistory();
    fillPracticeSigns();
    fillDemoWords();
    if (!Voice.ttsSupported) {
      $("ttsStatus").textContent = "Text-to-speech is not available in this browser.";
    }
  }

  init();

  /* --------------------------------------------------------------- debug -
     Tiny console hook so you can poke the app from the browser dev-tools,
     e.g.  ASL.state   or   ASL.renderPrediction(await (await fetch(...)).json())
     Also used by the automated UI test.                                     */
  window.ASL = {
    state,
    translate,
    renderPrediction,
    addHistory,
    appendTranscript,
    renderHistory,
    loadStatus,
    Voice,
    // exposed for the automated UI test: the automatic detection machine
    auto: {
      state: AUTO,
      update: updateAutoDetect,
      reset: resetAutoDetect,
      setAutoStatus,
      showReference,
      get awaitingReset() { return AUTO.awaitingReset; },
      get nextReadyAt() { return AUTO.nextReadyAt; },
    },
    // exposed for the automated UI test: gesture classification and the
    // preview coordinate mapping are pure functions worth asserting on.
    hand: {
      classifyGesture,
      landmarkToCanvas,
      cropRect,
      /** Feed synthetic landmarks through the real handler (no camera needed). */
      injectResults(landmarks, handedness) {
        const saved = state.cameraStream;
        state.cameraStream = state.cameraStream || { __stub: true };
        try {
          onHandResults({
            multiHandLandmarks: landmarks,
            multiHandedness: handedness || landmarks.map(() => ({ label: "Right", score: 0.9 })),
          });
        } finally {
          state.cameraStream = saved;
        }
        return {
          readoutHidden: $("handReadout").hidden,
          gesture: $("handGesture").textContent,
          count: $("handCount").textContent,
          crop: { ...crop },
        };
      },
      /** Non-zero if the canvas actually has pixels painted on it. */
      paintedPixels() {
        const d = handCtx.getImageData(0, 0, handCanvas.width, handCanvas.height).data;
        let n = 0;
        for (let i = 3; i < d.length; i += 4) if (d[i] !== 0) n++;
        return n;
      },
      get available() { return handState.available; },
      get lastLandmarks() { return handState.lastLandmarks; },
    },
  };
})();
