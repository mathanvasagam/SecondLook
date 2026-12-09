"use strict";
/* SecondLook dashboard (T157). No libraries, no build step. Contract: docs/LIVE_CLOUD_DESIGN.md.
   Access: the session cookie (T225: set by the one-time handoff from lv-control); no key in any URL. */
(() => {
  const $ = (id) => document.getElementById(id);
  // T191: the voice elements (T187) are optional: an older dash.html served with this script (a cached page) must not stop the script.
  // A missing one becomes a detached stand-in, so the dashboard still connects and shows frames, status and alerts.
  const $v = (id) => $(id) || document.createElement("div").appendChild(document.createElement("div"));
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const PCOL = { P1: css("--p1"), P2: css("--p2"), P3: css("--p3"), P4: css("--p4") };
  const NONE = css("--none");
  const ACCENT = css("--accent");
  // T192: labels are numbered without a limit (P7, ...): the four colours repeat
  const personColor = (p) => PCOL[p] || (/^P\d+$/.test(p || "") ? PCOL["P" + (((parseInt(p.slice(1), 10) - 1) % 4) + 1)] : NONE);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  // T204: the viewer's IANA zone goes with every request; the server writes the times of its answers in it.
  const TZ = (() => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || ""; } catch (e) { return ""; } })();
  const hdrs = (extra) => ({ ...(TZ ? { "X-LV-Tz": TZ } : {}), ...(extra || {}) });
  // T204: a short device name for the camera tile ("Android phone", "Chrome on Linux"); a short name passes unchanged.
  const deviceName = (d) => {
    if (!d || !/^Mozilla\//.test(d)) return d || "";
    if (/iPhone/.test(d)) return "iPhone";
    if (/iPad/.test(d)) return "iPad";
    if (/Android/.test(d)) return "Android phone";      // an old page cut the user agent at 80 characters: "Mobile" may be gone
    const os = /CrOS/.test(d) ? "ChromeOS" : /Windows/.test(d) ? "Windows" : /Mac OS X|Macintosh/.test(d) ? "Mac" : /Linux|X11/.test(d) ? "Linux" : "";
    const br = /Edg\//.test(d) ? "Edge" : /OPR\//.test(d) ? "Opera" : /Firefox\//.test(d) ? "Firefox" : /Chrome\//.test(d) ? "Chrome" : /Safari\//.test(d) ? "Safari" : "Browser";
    return os ? br + " on " + os : br;
  };
  // ==== camera helpers (T207): pure functions, run through node by tests/unit/test_cameras_t207.py
  // One label per camera: the device name, numbered when two cameras have the same one ("Chrome on Linux", "Chrome on Linux 2").
  function cameraLabels(cams, nameFn) {
    const seen = {}, base = (cams || []).map((c) => nameFn(c.device) || "Camera");
    return base.map((b) => { seen[b] = (seen[b] || 0) + 1; return base.filter((x) => x === b).length > 1 ? b + " " + seen[b] : b; });
  }
  function cameraMeta(c) {
    const age = c.last_frame_age_s;
    if (c.paused) return (c.active ? "Active" : "Standby") + " · Camera paused";      // A18: the phone page is hidden or locked
    if (c.active) return "Active" + (c.fps > 0 ? " · " + c.fps.toFixed(1) + " fps" : " · no frames yet");
    return "Standby" + (age == null ? "" : " · last frame " + (age < 90 ? Math.round(age) + " s" : Math.round(age / 60) + " min") + " ago");
  }
  const useCameraMsg = (id) => ({ type: "use_camera", id });
  const cameraCmdMsg = (id, cmd) => ({ type: "camera_cmd", id, cmd });
  // ==== end camera helpers
  // ==== t213 helpers (T213): pure functions, run through node by tests/unit/test_pages_t213.py
  const listText = (xs) => (xs.length <= 1 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);
  // S3: the sentence above the rules, from state.watch
  function watchingSentence(watch) {
    const w = Array.isArray(watch) ? watch : [];
    if (!w.length) return "Not watching for anything yet. Send an instruction, or tap an example.";
    return "Watching now: " + listText(w.map((r) => r.label + " (" + (r.scope && r.scope !== "everyone" ? r.scope : "everyone") + ")")) + ".";
  }
  // T251 (T244 left it): the line of a rule whose person is not in view (state.watch[i].waiting, T242)
  const waitingText = (who) => "Waiting for " + who + " to come back into view.";
  // A7: which screen speaks. mode auto | here | other | both; role "dash" | "phone". Auto: the phone speaks, a dashboard only when no phone camera is active.
  const SPEAK_MODES = ["auto", "here", "other", "both"];
  function speakHere(mode, role, phoneCamActive) {
    if (mode === "here" || mode === "both") return true;
    if (mode === "other") return false;
    return role === "dash" ? !phoneCamActive : true;
  }
  function phoneCameraActive(cam, nameFn) {
    return !!(cam && cam.connected && /phone|iPhone|iPad|tablet/i.test(nameFn(cam.device) || ""));
  }
  // A8, S5: a context that is suspended or interrupted (iOS: a call, the lock screen) is resumed; the overlay shows while it is not running
  const audioNeedsResume = (s) => s === "suspended" || s === "interrupted";
  function resumeAudio(c) {
    if (!c || !audioNeedsResume(c.state)) return false;
    try { const p = c.resume(); if (p && p.catch) p.catch(() => {}); } catch (e) { /* needs a tap */ }
    return true;
  }
  const soundOverlayVisible = (c, wantsSound) => !!wantsSound && (!c || c.state !== "running");
  // A5: an image that failed to load is tried again (3 more times, 1 s apart); only then it is hidden
  function loadWithRetry(im, src, o) {
    const tries = (o && o.tries) || 3, delay = o && o.delayMs != null ? o.delayMs : 1000, timer = (o && o.timer) || setTimeout;
    let n = 0;
    const url = () => (n ? src + (src.includes("?") ? "&" : "?") + "_r=" + n : src);
    im.onload = () => { im.style.visibility = "visible"; };
    im.onerror = () => {
      if (n >= tries) { im.style.visibility = "hidden"; return; }
      n += 1;
      timer(() => { im.src = url(); }, delay);
    };
    im.style.visibility = "visible";
    im.src = url();
  }
  // A14: every frame's object URL is released when a later frame has loaded, or when its own load failed
  function makeUrlTracker(revoke) {
    const live = new Set();
    return {
      add(u) { live.add(u); },
      loaded(u) { for (const x of [...live]) if (x !== u) { live.delete(x); revoke(x); } },
      failed(u) { if (live.delete(u)) revoke(u); },
      get size() { return live.size; },
    };
  }
  // L2: the poll names the newest frame it has (the raw X-Frame-T text); 204 means nothing newer
  const framePollUrl = (after, now) => "/api/frame.jpg?" + (after ? "after=" + encodeURIComponent(after) + "&" : "") + "_=" + now;
  const isNewFrame = (status) => status === 200;
  // T219: the picture holds a decoded frame (an image that never loaded, or failed, has no natural width)
  const showingFrame = (el) => !!el && el.complete && el.naturalWidth > 0;
  // A13: an alert_sentence event names its alerts by id (the old event: by rule name, the first one without a sentence)
  function sentenceTargets(alerts, e) {
    if (Array.isArray(e.ids)) return alerts.filter((a) => e.ids.includes(a.id));
    const a = alerts.find((x) => !x.sentence && (e.labels || []).includes(x.rule));
    return a ? [a] : [];
  }
  // S6: acknowledging the alert that is being spoken stops its speech
  function ackSpeech(state, id, reset) {
    if (state.id !== id) return false;
    state.id = null; reset();
    return true;
  }
  // A19: day buckets start at local midnight, hour buckets at the local hour
  function bucketStart(ms, daily) {
    const d = new Date(ms);
    if (daily) d.setHours(0, 0, 0, 0); else d.setMinutes(0, 0, 0);
    return d.getTime();
  }
  function bucketSeries(endMs, days, daily) {
    const out = [], last = bucketStart(endMs, daily);
    if (daily) { const d = new Date(last); d.setDate(d.getDate() - (days - 1)); for (let i = 0; i < days; i++) { out.push(d.getTime()); d.setDate(d.getDate() + 1); } }
    else for (let i = days * 24 - 1; i >= 0; i--) out.push(last - i * 3600000);
    return out;
  }
  // S7: the fullscreen button is hidden where the browser has no element fullscreen (iPhone)
  const fullscreenSupported = (doc) => !!(doc && (doc.fullscreenEnabled || doc.webkitFullscreenEnabled));
  // L3: the rule labels an "instruction" event added (for "Added: ... [Undo]"); the real event has plan.watch, the mock has labels
  function instructionLabels(ev) {
    if (!ev || ev.type !== "instruction") return [];
    const mode = ev.mode || (ev.plan && ev.plan.mode);
    if (mode && mode !== "add" && mode !== "replace") return [];
    const fromPlan = ev.plan && Array.isArray(ev.plan.watch) ? ev.plan.watch.map((w) => w.label) : [];
    return (fromPlan.length ? fromPlan : ev.labels || []).filter(Boolean).map(String);
  }
  const addedText = (labels) => "Watching for: " + listText(labels);      // T244: screen G's words
  // S4: the instruction that puts a cleared rule back
  function reAddText(r) {
    const lab = String(r.label || "").replace(/^someone\s+/i, "");
    return r.scope && r.scope !== "everyone" ? r.scope + ": " + lab : "Tell me when someone " + lab;
  }
  // S2: the example chips
  const EXAMPLES = ["Tell me when someone drinks", "Stop watching everything"];
  // T223 (A-A4): the person labels' thread (its errors are in state.labels_error: {count, last, gave_up}); null = no state yet
  function labelsHealth(S) {
    if (!S) return { text: "-", cls: "" };
    const e = S.labels_error;
    if (!e) return { text: "ok", cls: "ok" };
    return e.gave_up ? { text: "stopped after " + e.count + " errors", cls: "bad" } : { text: e.count + (e.count === 1 ? " error, running" : " errors, running"), cls: "warn" };
  }
  // ==== end t213 helpers
  // ==== video helpers (T232): pure functions, run through node by tests/unit/test_video_t232.py
  // A /ws/video message: 4-byte big-endian header length N, N bytes of JSON {type:"frame", seq, t, w, h, t_capture_ms, [t_wall_ms]}, the JPEG.
  // -> {hdr, offset} (the JPEG starts at `offset`), or null for anything else.
  function parseVideoMessage(buf) {
    if (!buf || buf.byteLength < 4) return null;
    const n = new DataView(buf).getUint32(0, false);
    if (n < 1 || n > 1024 || buf.byteLength <= 4 + n) return null;
    let hdr;
    try { hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))); } catch (e) { return null; }
    return hdr && hdr.type === "frame" && Number.isFinite(hdr.seq) ? { hdr, offset: 4 + n } : null;
  }
  // The counters of the live picture (window.LV_VIDEO_STATS): frames received, painted, skipped (a newer one came before it was painted),
  // and the capture-to-paint latency from the camera page's wall clock (t_wall_ms; one machine or synchronised clocks).
  function makeVideoStats(wallNow) {
    const s = { received: 0, painted: 0, skipped: 0, lat: [] };
    return {
      received() { s.received++; },
      skipped() { s.skipped++; },
      painted(hdr) {
        s.painted++;
        if (hdr && Number.isFinite(hdr.t_wall_ms)) { s.lat.push(wallNow() - hdr.t_wall_ms); if (s.lat.length > 600) s.lat.shift(); }
      },
      snapshot() {
        const xs = [...s.lat].sort((a, b) => a - b), q = (p) => (xs.length ? Math.round(xs[Math.min(xs.length - 1, Math.floor(p * xs.length))]) : null);
        return { received: s.received, painted: s.painted, skipped: s.skipped, latency_ms: { n: xs.length, p50: q(0.5), p95: q(0.95), max: xs.length ? Math.round(xs[xs.length - 1]) : null } };
      },
    };
  }
  // T238: a count's rate per second over the last windowMs (the frames this page painted: the "shown" rate)
  function makeRateMeter(now, windowMs) {
    const xs = [];
    return {
      sample(count) { const t = now(); xs.push([t, count]); while (xs.length > 2 && t - xs[0][0] > windowMs) xs.shift(); },
      rate() { if (xs.length < 2) return null; const a = xs[0], b = xs[xs.length - 1]; return b[0] > a[0] ? (b[1] - a[1]) * 1000 / (b[0] - a[0]) : null; },
    };
  }
  // T238: the rates line: camera (frames the server receives), shown (painted on this screen), tracker, masks (SAM), AI checks a second
  function ratesText(r, shown) {
    const f = (v, d) => (v == null || !Number.isFinite(v) ? "-" : v.toFixed(d));
    r = r || {};
    return "camera " + f(r.camera_fps, 1) + " · shown " + f(shown, 1) + " · tracker " + f(r.tracker_fps, 1) + " · masks " + f(r.mask_fps, 1) +
      " · AI checks " + f(r.ai_checks_per_s, 1) + "/s";
  }
  // ==== end video helpers
  // ==== t244 helpers (T244): pure functions, run through node by tests/unit/test_pages_t244.py
  // C-79: the four health cells in plain words: "Camera: Android phone, 16 fps", "Picture: 16 fps", "AI: boxes 16/s, checks 3/s", "System: ready"
  function healthCells(S, shown, deviceName) {
    const n0 = (v) => (v == null || !Number.isFinite(v) ? "-" : String(Math.round(v)));
    const cam = S && S.camera, r = (cam && cam.rates) || {};
    let camText = "Camera: -", camCls = "";
    if (S) {
      if (!cam || !cam.connected) { camText = "Camera: none"; camCls = "bad"; }
      else if (cam.paused) { camText = "Camera: paused"; camCls = "warn"; }
      else { camText = "Camera: " + ((cam.device && deviceName(cam.device)) || "connected") + ", " + n0(cam.fps_in != null ? cam.fps_in : r.camera_fps) + " fps"; camCls = "ok"; }
    }
    let sys = "-", cls = "";
    if (S) {
      const c = S.confirm;
      if (!c) { sys = "not connected"; cls = "bad"; }
      else if (c.errors > 0 && c.confirmed === 0) { sys = c.errors + " errors"; cls = "bad"; }
      else if (c.pending > 0) { sys = "busy (" + c.pending + " waiting)"; cls = "warn"; }
      else { sys = "ready"; cls = "ok"; }
      if (S.engine_note) { sys = S.engine_note; cls = "warn"; }      // T236: "restarting proposer" while an engine is rebuilt
    }
    return { cam: camText, camCls, picture: "Picture: " + n0(shown) + " fps",
      ai: "AI: boxes " + n0(r.tracker_fps) + "/s, checks " + n0(r.ai_checks_per_s) + "/s", system: "System: " + sys, sysCls: cls };
  }
  // C-76: the tracker result of the frame on screen: the {"type":"tracks"} message whose frame time is nearest to `t`, within tolS; else null
  const TRACK_TOL_S = 0.3, TRACKS_LIVE_MS = 2000;
  function pickTracks(ring, t, tolS) {
    if (!ring || !ring.length || t == null || !Number.isFinite(t)) return null;
    let best = null, bd = Infinity;
    for (const m of ring) { const d = Math.abs(m.t - t); if (d < bd) { bd = d; best = m; } }
    return bd <= (tolS == null ? TRACK_TOL_S : tolS) ? best : null;
  }
  // C-82: the line over the picture: null (a picture is showing), "Camera paused", "Camera disconnected", or "No camera yet." (with buttons)
  function pictureNote(S, frameAgeMs, camsKnown) {
    if (!S) return null;
    const cam = S.camera, nCams = Array.isArray(S.cameras) ? S.cameras.length : camsKnown;
    if (cam && cam.paused) return "Camera paused";
    if (!cam || !cam.connected) return nCams === 0 ? "No camera yet." : "Camera disconnected";
    return frameAgeMs > 3000 ? "Camera disconnected" : null;
  }
  // C-83: who speaks an alert. The server names one screen (speak: true | false); an older server sends nothing: this screen is quiet while
  // a phone camera streams (the old "Auto")
  function speaksFor(a, phoneActive) {
    if (a && typeof a.speak === "boolean") return a.speak;
    return !phoneActive;
  }
  const soundNoteText = (phoneActive) => "Sound is playing on " + (phoneActive ? "the phone." : "another screen.");
  // C-87: the alert delay of this session only (the last 30 alerts at or after its start)
  function sessionLatency(alerts, startMs, medianFn) {
    const own = alerts.filter((a) => !startMs || (Date.parse(a.wall) || 0) >= startMs).slice(0, 30);
    return medianFn(own.map((a) => a.latency));
  }
  // C-87: "84% sure"
  // T300: an event (the alerts and updates of one rule that kept confirming) as "3 times, 01:05-01:32" (session seconds as mm:ss)
  const mmss = (t) => (Number.isFinite(t) ? String(Math.floor(t / 60)).padStart(2, "0") + ":" + String(Math.floor(t % 60)).padStart(2, "0") : "-");
  const eventText = (e) => (e.count || 1) + (e.count === 1 ? " time, " : " times, ") + mmss(e.t_start) + "-" + mmss(e.t_end);
  const sureText = (p) => (p == null || !Number.isFinite(p) ? "-" : Math.round(p * 100) + "% sure");
  // ==== end t244 helpers
  // ==== t276 helpers (T276): pure functions, run through node by tests/unit/test_socket_watchdog_t276.py
  // The events socket's silence check, run every 500 ms: tick(now, lastMsg, busy) -> {act: "ok" | "reset" | "close", silence, stalled}.
  // A gap over STALL_MS since the previous run means the page was stalled (a loaded device, the recorder's stop and encode, a background
  // tab): the messages queued meanwhile have not run yet, so the silence restarts ("reset": the caller sets lastMsg = now) and nothing
  // closes. Otherwise the socket closes after LIMIT_MS without a message, BUSY_LIMIT_MS while a push-to-talk answer is awaited.
  // `stalled` on a close: a stall was detected during this silence.
  // T280: with PING_MS set (the page passes LIVENESS) the check asks before it closes: "ping" once PING_MS passed without a message (the
  // caller sends {"type":"ping"}), and "close" only when PONG_WAIT_MS more passed after that ping without any message at all (and, while a
  // push-to-talk answer is awaited, over BUSY_LIMIT_MS of silence): a slow socket that is alive is not closed. Without PING_MS: LIMIT_MS.
  const SILENCE = { LIMIT_MS: 5000, BUSY_LIMIT_MS: 10000, STALL_MS: 1500, PING_MS: 0, PONG_WAIT_MS: 4000 };
  function makeSilenceCheck(opts) {
    const o = Object.assign({}, SILENCE, opts || {});
    let lastTick = null, lastStall = null, pingAt = null;
    return {
      tick(now, lastMsg, busy) {
        const gap = lastTick === null ? 0 : now - lastTick;
        lastTick = now;
        if (gap > o.STALL_MS) { lastStall = now; pingAt = null; return { act: "reset", silence: now - lastMsg, stalled: true }; }
        const silence = now - lastMsg, stalled = lastStall !== null && lastStall >= lastMsg;
        if (!o.PING_MS) return { act: silence > (busy ? o.BUSY_LIMIT_MS : o.LIMIT_MS) ? "close" : "ok", silence, stalled };
        if (pingAt !== null && lastMsg >= pingAt) pingAt = null;      // a message came after the ping: alive
        if (pingAt === null) {
          if (silence < o.PING_MS) return { act: "ok", silence, stalled };
          pingAt = now;
          return { act: "ping", silence, stalled };
        }
        if (now - pingAt < o.PONG_WAIT_MS || (busy && silence <= o.BUSY_LIMIT_MS)) return { act: "ok", silence, stalled };
        pingAt = null;
        return { act: "close", silence, stalled };
      },
    };
  }
  // ==== end t276 helpers
  // ==== t280 helpers (T280): pure functions, run through node by tests/unit/test_ws_liveness_t280.py
  // The events socket's liveness: a ping at 3 s of silence, closed only when nothing at all came 4 s after it.
  const LIVENESS = Object.freeze({ PING_MS: 3000, PONG_WAIT_MS: 4000 });
  // The first reconnect after a close is at once (fails: LinkGuard's count, 1 after the first close), the later ones wait the guard's back-off.
  // Only for a socket that was open RETRY_NOW_OPEN_MS or more (openMs; null: it never opened): a server that accepts and soon closes again
  // is not asked at the round trip's pace.
  const RETRY_NOW_OPEN_MS = 5000;
  const firstRetryNow = (fails, openMs) => fails <= 1 && openMs !== null && openMs >= RETRY_NOW_OPEN_MS;
  // A push-to-talk recording that finished while the events socket was not open waits here for the next open: in page memory only, one
  // (a newer one replaces it), at most KEEP_SPEECH_MS (then onDrop(item) and it is gone). take() -> the item once, or null.
  const KEEP_SPEECH_MS = 10000;
  function makeKeptSpeech(o) {
    const x = o || {}, st = x.setT || setTimeout, ct = x.clearT || clearTimeout, ms = x.keepMs || KEEP_SPEECH_MS;
    let item = null, timer = null;
    return {
      keep(it) {
        ct(timer);
        item = it;
        timer = st(() => { timer = null; const k = item; item = null; if (k && x.onDrop) x.onDrop(k); }, ms);
      },
      take() { ct(timer); timer = null; const k = item; item = null; return k; },
      get pending() { return item !== null; },
    };
  }
  // ==== end t280 helpers
  // ==== latency helpers (latency study L1): pure functions, run through node by tests/unit/test_latency_l1.py
  // The page's clock against the server's: each pong gives offset = server_ms - (t_send + rtt / 2); the median of the last `keep`
  // samples is used (a slow pong moves the median little). serverMs(local) maps a page time (ms) to the server clock.
  function makeClockSync(keep) {
    const k = keep || 9, offs = [];
    return {
      add(tSend, tRecv, serverMs) {
        if (![tSend, tRecv, serverMs].every(Number.isFinite) || tRecv < tSend) return null;
        offs.push(serverMs - (tSend + (tRecv - tSend) / 2));
        while (offs.length > k) offs.shift();
        return this.offset();
      },
      offset() {
        if (!offs.length) return null;
        const v = offs.slice().sort((a, b) => a - b), m = v.length >> 1;
        return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
      },
      serverMs(local) { const o = this.offset(); return o === null || !Number.isFinite(local) ? null : local + o; },
      get n() { return offs.length; },
    };
  }
  // The {"type":"alert_seen"} report of one alert: its receive, render and sound times on the server clock ("wall": epoch ms from the
  // pong's server_ms); null before the first pong (no offset yet) or without a receive time.
  function seenReport(id, sync, recvMs, renderMs, soundMs) {
    const r = sync.serverMs(recvMs);
    if (!id || r === null) return null;
    const out = { type: "alert_seen", id: String(id), clock: "wall", recv_ms: Math.round(r), offset_ms: Math.round(sync.offset()) };
    const rd = sync.serverMs(renderMs), sd = Number.isFinite(soundMs) && soundMs >= recvMs ? sync.serverMs(soundMs) : null;
    if (rd !== null) out.render_ms = Math.round(rd);
    if (sd !== null) out.sound_ms = Math.round(sd);
    return out;
  }
  // The alert's inline picture (a data URL the server puts in the event); anything else is not used as an image source.
  function inlineThumb(e) {
    const u = e && e.thumb_inline;
    return typeof u === "string" && u.startsWith("data:image/jpeg;base64,") && u.length < 16000 ? u : null;
  }
  const CLOCK_PING_MS = 5000;
  // ==== end latency helpers
  // ==== t277 helpers (T277): pure functions, run through node by tests/unit/test_dash_perf_t277.py
  // All drawing of the live view happens in one requestAnimationFrame callback: a message (tracks, state, a frame, the transcript) only marks
  // what changed (want), so many messages between two frames cost one draw, and the messages of a turn are all handled before any drawing.
  // The jobs run in `order` (the picture, then the boxes over it); a job wanted by an earlier job of the same frame runs in that frame, one
  // wanted by a later job (or by itself) in the next.
  function makeFrameCoalescer(raf, order) {
    const want = new Set(), fns = {};
    let id = 0, running = false;
    function flush(ts) {
      id = 0; running = true;
      try {
        for (const k of order) {
          if (!want.has(k)) continue;
          want.delete(k);
          try { if (fns[k]) fns[k](ts); } catch (e) { /* one job's error must not stop the others */ }
        }
      } finally { running = false; }
      if (want.size && !id) id = raf(flush);
    }
    return {
      on(k, fn) { fns[k] = fn; },
      want(k) { want.add(k); if (!id && !running) id = raf(flush); },
      pending: (k) => want.has(k),
    };
  }
  // The page's own counters for the browser check (window.LV_PAGE_STATS): long tasks (> 50 ms, PerformanceObserver), and per transcript
  // the time from its handler to the animation frame that shows it, with that frame's wall time (the e2e compares it with its release time).
  function makePageStats(keep) {
    const s = { long_tasks: 0, long_task_max_ms: 0, long_tasks_over_200ms: 0, transcripts: [] };
    return {
      s,
      longTask(ms) { s.long_tasks++; if (ms > s.long_task_max_ms) s.long_task_max_ms = Math.round(ms); if (ms > 200) s.long_tasks_over_200ms++; },
      transcript(handledMs, shownMs, shownWallMs) {
        s.transcripts.push({ handled_to_screen_ms: Math.round(shownMs - handledMs), shown_wall_ms: Math.round(shownWallMs) });
        if (s.transcripts.length > (keep || 20)) s.transcripts.shift();
      },
    };
  }
  // ==== end t277 helpers
  // ==== demo helpers: pure functions, run through node by tests/unit/test_dash_demo.py
  // One CSV field: always quoted, inner quotes doubled; a text that a spreadsheet would run as a formula (= + - @, a tab or a return
  // first) gets a leading apostrophe. Numbers and booleans pass as they are.
  function csvField(v) {
    if (v == null) return "";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "";
    if (typeof v === "boolean") return v ? "true" : "false";
    let s = String(v);
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replace(/"/g, '""') + '"';
  }
  const ALERT_CSV_COLS = ["wall", "rule", "person", "scope", "confidence", "confirm_confidence", "latency_s", "count", "span_s", "sentence", "acked"];
  // The alerts (newest first, as the list keeps them) as CSV text, oldest first, CRLF line ends
  function alertsCsv(list) {
    const rows = [ALERT_CSV_COLS.join(",")];
    for (const a of [...(list || [])].reverse()) {
      rows.push([a.wall, a.rule, a.person, a.scope, a.p, a.confirmP, a.latency, a.count, a.span, a.sentence, !!a.acked].map(csvField).join(","));
    }
    return rows.join("\r\n") + "\r\n";
  }
  const csvFileName = (d) => "secondlook-alerts-" + d.toISOString().replace(/\.\d+Z$/, "Z").replace(/[:]/g, "-") + ".csv";
  const unreadTitle = (n) => (n > 0 ? "(" + n + ") SecondLook" : "SecondLook dashboard");
  // The presenter shortcuts: a key press -> "focus" | "fullscreen" | "ack" | "live" | "history" | "analytics", or null. Nothing while a
  // text field, a list or an editable element has the focus, with a modifier held, or on a held key's repeats.
  const SHORTCUTS = { "/": "focus", f: "fullscreen", a: "ack", 1: "live", 2: "history", 3: "analytics" };
  function shortcutAction(e, active) {
    if (!e || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return null;
    if (active && (/^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName || "") || active.isContentEditable)) return null;
    return Object.prototype.hasOwnProperty.call(SHORTCUTS, e.key) ? SHORTCUTS[e.key] : null;
  }
  // The proof of a history answer: the first row's clip -> {thumb, alertId, text, person, startMs, start}, or null
  function answerProof(rows) {
    const r = Array.isArray(rows) ? rows[0] : null, c = r && r.clip;
    if (!c || (!c.thumb && !c.alert_id)) return null;
    return { thumb: c.thumb || "", alertId: c.alert_id || null, text: r.text || "", person: r.person || null,
      startMs: Number.isFinite(r.start_ms) ? r.start_ms : Date.parse(r.start) || null, start: r.start || null };
  }
  // ==== end demo helpers
  // ==== evidence helpers: pure functions, run through node by tests/unit/test_alert_evidence.py
  // The gates of the decision when the alert does not carry its own (`detail.gate`): the proposer says yes above 0.5 (y > n), the
  // confirmer at 0.8 (confirm min_p)
  const EVIDENCE_GATES = { proposer: 0.5, confirm: 0.8 };
  const pctOf = (p) => (typeof p === "number" && Number.isFinite(p) ? Math.round(p * 100) + "%" : null);
  const ratingText = (v) => (v === "true" ? "Rated: true alert" : v === "false" ? "Rated: false alarm" : "");
  function attribText(a) {
    if (typeof a === "number") return pctOf(a) || "-";
    if (a && typeof a === "object") {
      const parts = Object.keys(a).filter((k) => typeof a[k] === "number").map((k) => k + " " + pctOf(a[k]));
      return parts.length ? parts.join(", ") : "-";
    }
    return "-";
  }
  function confirmText(c) {
    if (!c) return "not checked";
    if (c.error) return "error: " + String(c.error);
    if (typeof c.p_x !== "number") return "not checked";
    return pctOf(c.p_x) + (typeof c.p_y === "number" ? " (opposite " + pctOf(c.p_y) + ")" : "");
  }
  // Which model carried the alert: both above their gates, one of them, or a rule that no model checks
  function agreementText(d) {
    d = d || {};
    // the rule's own gate when the loop recorded it (confirm.gate: {tier, min_p, path}), else the defaults
    const rg = (d.confirm && d.confirm.gate) || d.gate || {};
    const g = Object.assign({}, EVIDENCE_GATES, typeof rg.min_p === "number" ? { confirm: rg.min_p } : {},
      typeof rg.confirm === "number" ? { confirm: rg.confirm } : {}, typeof rg.proposer === "number" ? { proposer: rg.proposer } : {});
    if (d.source === "tracker") return "tracker rule (no model check)";
    const pp = typeof d.p_yes === "number" ? d.p_yes : null, c = d.confirm, px = c && typeof c.p_x === "number" ? c.p_x : null;
    if (px == null) return d.source === "person_check" ? "person check only" : c && c.error ? "proposer only (confirmer failed)" : "proposer only";
    const okP = pp != null && pp >= g.proposer, okC = px >= g.confirm;
    if (okP && okC) return "both models agree";
    if (okC) return "the confirmer carried it";
    if (okP) return "the proposer carried it (joint gate)";
    return "neither above its gate";
  }
  // The drawer's evidence rows: [label, text] for the alert `a` (normAlert) and its stored `detail` (null for an older alert)
  function evidenceRows(a, d) {
    d = d || {};
    const people = Array.isArray(d.people) && d.people.length ? d.people.join(", ") : null;
    const who = d.who_label || a.person || people || (a.scope && a.scope !== "everyone" ? a.scope : "scene");
    const what = (a.rule || "") + (a.question ? " - " + a.question : "");
    const pp = typeof d.p_yes === "number" ? d.p_yes : a.p;
    const conf = "confirm" in d ? d.confirm : a.confirmP != null ? { p_x: a.confirmP } : null;      // an older alert: its stored confirm p
    return [["Who", who], ["What", what], ["Proposer", pctOf(pp) || "-"], ["Confirmer", confirmText(conf)],
      ["Attribution", attribText(d.attrib_p)], ["Agreement", agreementText(Object.assign({}, d, { p_yes: pp, confirm: conf }))]];
  }
  // ==== end evidence helpers
  // ==== suppress helpers: pure functions, run through node by tests/unit/test_suppress.py
  // Item 2: the note under an alert the false-alarm memory tagged ("" for any other alert)
  function suppressNote(s) {
    if (!s || (s.action !== "tag" && s.action !== "suppress")) return "";
    const c = typeof s.sim_false === "number" && Number.isFinite(s.sim_false) ? " (cos " + s.sim_false.toFixed(2) + ")" : "";
    return "Looks like a past false alarm" + c;
  }
  // The alerts of a history load split into the shown ones and the suppressed ones (newest first, as given)
  function splitSuppressed(list) {
    const shown = [], held = [];
    for (const a of list || []) (a && a.suppressed ? held : shown).push(a);
    return { shown, held };
  }
  // ==== end suppress helpers
  // ==== camhealth helpers: pure functions, run through node by tests/unit/test_health.py
  // the camera health watchdog's state (state.camera_health or a camera_health event) in plain words; null when the picture is fine
  function camHealthText(h) {
    if (!h || !h.state || h.state === "ok") return null;
    const s = Number.isFinite(h.since_s) ? " " + Math.round(h.since_s) + " s" : "";
    if (h.state === "no_frames") return { text: "No frames" + s, cls: "bad" };
    if (h.state === "covered") return { text: "Camera covered", cls: "bad" };
    if (h.state === "dark") return { text: "Too dark", cls: "warn" };
    if (h.state === "frozen") return { text: "Picture frozen", cls: "bad" };
    return { text: "Camera: " + h.state, cls: "warn" };
  }
  // ==== end camhealth helpers
  // ==== tier helpers: pure functions, run through node by tests/unit/test_tier_wiring.py
  const TIER_OPTIONS = [["high_recall", "High recall"], ["balanced", "Balanced"], ["high_precision", "High precision"]];
  function durText(s) {      // 15 -> "15 s", 300 -> "5 min", 7200 -> "2 h", 5400 -> "90 min"
    s = Math.round(+s || 0);
    if (s < 120) return s + " s";
    if (s % 3600 === 0) return s / 3600 + " h";
    if (s % 60 === 0) return s / 60 + " min";
    return s + " s";
  }
  function hhmm(m) {
    m = ((Math.round(+m || 0) % 1440) + 1440) % 1440;
    return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0");
  }
  // the badges of a rule's conditions (state.watch entry or instruction.conditions[label]): "holds 15 s", "after 2 h absent", "23:00-06:00"
  function condBadges(c) {
    const out = [];
    if (!c) return out;
    if (+c.hold_s > 0) out.push("holds " + durText(c.hold_s));
    if (+c.absent_s > 0) out.push("after " + durText(c.absent_s) + (c.absent_kind === "motion" ? " without motion" : " absent"));
    for (const h of Array.isArray(c.hours) ? c.hours : []) if (Array.isArray(h) && h.length === 2) out.push(hhmm(h[0]) + "-" + hhmm(h[1]));
    return out;
  }
  function tierName(t) {
    const o = TIER_OPTIONS.find((x) => x[0] === t);
    return o ? o[0] : "balanced";
  }
  // the time notes of an instruction event ("watched only 23:00-06:00 (local time)") as one feed line
  function timeNotesText(notes) {
    return (Array.isArray(notes) ? notes : []).filter((n) => typeof n === "string" && n)
      .map((n) => n.replace(/^watched only/i, "watching only")).map((n) => n.charAt(0).toUpperCase() + n.slice(1)).join(". ");
  }
  // the body of POST /api/recipes/apply from the pack and the ticked rule indexes; null when nothing is ticked
  function recipeApplyBody(id, ticked, tz) {
    const rules = (ticked || []).filter((i) => Number.isInteger(i) && i >= 0);
    return rules.length ? { id, rules, tz_offset_min: tz } : null;
  }
  // ==== end tier helpers
  // ==== digest helpers: pure functions, run through node by tests/unit/test_digest_routes.py
  // [from, to) in epoch ms of a digest range: "today" (local midnight to now), "24h", "since" (a chosen time); null when not valid
  function digestRange(kind, nowMs, sinceMs) {
    if (kind === "today") { const d = new Date(nowMs); d.setHours(0, 0, 0, 0); return { from: d.getTime(), to: Math.max(nowMs, d.getTime() + 1) }; }
    if (kind === "24h") return { from: nowMs - 86400000, to: nowMs };
    if (kind === "since") return Number.isFinite(sinceMs) && sinceMs < nowMs ? { from: sinceMs, to: nowMs } : null;
    return null;
  }
  // what a digest bullet opens: the alert drawer (alert_id), the person history at a time (t_ms), or nothing
  function digestTarget(b) {
    if (b && b.alert_id) return { kind: "alert", id: b.alert_id, t: Number.isFinite(b.t_ms) ? b.t_ms : null };
    if (b && Number.isFinite(b.t_ms)) return { kind: "time", t: b.t_ms };
    return null;
  }
  // ==== end digest helpers
  // ==== zones helpers: pure functions, run through node by tests/unit/test_zone_wiring.py
  // a point on the stage (display pixels of a w x h stage that shows the whole frame, as paintBoxes maps it) in normalised frame
  // coordinates, clamped to 0..1, 4 decimals
  function zoneNorm(x, y, w, h) {
    const c = (v) => Math.round(Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0)) * 10000) / 10000;
    return [c(w > 0 ? x / w : 0), c(h > 0 ? y / h : 0)];
  }
  const zoneKey = (name) => String(name || "").trim().toLowerCase().replace(/\s+/g, " ");
  // the corners of a drawn shape without repeats (a double-click adds the same corner twice)
  function zoneCorners(points) {
    const out = [];
    for (const p of points || []) {
      const q = out[out.length - 1];
      if (!q || Math.abs(q[0] - p[0]) > 0.004 || Math.abs(q[1] - p[1]) > 0.004) out.push(p);
    }
    return out;
  }
  // why a drawn shape cannot be added yet, or null
  function zoneProblem(name, points, zones) {
    const n = zoneKey(name);
    if (!/^[a-z0-9][a-z0-9 _-]{0,31}$/.test(n)) return "Give it a name (letters, digits, spaces).";
    if (!Array.isArray(points) || points.length < 3) return "Click at least 3 corners on the picture.";
    if (points.length > 32) return "At most 32 corners.";
    if ((zones || []).some((z) => z.name === n)) return "There is already one named " + n + ".";
    return null;
  }
  // the body of POST /api/zones
  function zonesBody(zones) {
    return { zones: (zones || []).map((z) => ({ name: zoneKey(z.name), kind: z.kind === "ignore" ? "ignore" : "zone",
      points: z.points.map((p) => [p[0], p[1]]), ...(z.mode ? { mode: z.mode } : {}) })) };
  }
  // a normalised polygon in canvas pixels
  const zonePixels = (points, w, h) => (points || []).map((p) => [p[0] * w, p[1] * h]);
  // "2 zones, 1 privacy mask" ("" when none)
  function zoneSummary(zones) {
    const z = (zones || []).filter((x) => x.kind !== "ignore").length, m = (zones || []).length - z;
    const parts = [];
    if (z) parts.push(z + (z === 1 ? " zone" : " zones"));
    if (m) parts.push(m + (m === 1 ? " privacy mask" : " privacy masks"));
    return parts.join(", ");
  }
  // ==== end zones helpers
  // ==== recall helpers: pure functions, run through node by tests/unit/test_routines.py
  // a memory answer that counted ("how many times ..."): {count, head, times, thumbs}; null for any other answer
  function countView(res) {
    if (!res || res.path !== "count" || !Number.isFinite(res.count)) return null;
    return { count: res.count, head: res.count + (res.count === 1 ? " time" : " times"),
      times: (Array.isArray(res.times_ms) ? res.times_ms : []).filter(Number.isFinite).slice(0, 12),
      thumbs: (Array.isArray(res.thumbs) ? res.thumbs : []).filter((t) => typeof t === "string").slice(0, 6) };
  }
  const alertIdOfThumb = (u) => { const m = /\/api\/history\/alerts\/([^/]+)\/thumb\.jpg$/.exec(u || ""); return m ? decodeURIComponent(m[1]) : null; };
  const ratingClass = (r) => (r === "true" ? "tl-true" : r === "false" ? "tl-false" : "tl-none");
  // /api/history/timeline laid out: lanes of laneH px after a labelW px name column, marks at least 3 px wide, 5 time ticks
  function timelineLayout(tl, width, laneH, labelW) {
    const lo = tl && Number.isFinite(tl.from_ms) ? tl.from_ms : 0, hi = tl && Number.isFinite(tl.to_ms) ? tl.to_ms : lo + 1;
    const span = Math.max(1, hi - lo), x0 = labelW, plot = Math.max(10, width - labelW - 8);
    const X = (t) => x0 + Math.min(1, Math.max(0, (t - lo) / span)) * plot;
    let n = 0;
    const lanes = (tl && Array.isArray(tl.lanes) ? tl.lanes : []).map((ln, i) => ({
      rule: String(ln.rule || ""), y: 6 + i * laneH, n: ln.n || 0,
      marks: (ln.marks || []).map((m) => { n += m.count || 1; return { x: X(m.t_ms), w: Math.max(3, X(m.end_ms || m.t_ms) - X(m.t_ms)), cls: ratingClass(m.rating),
        id: m.id, count: m.count || 1, t_ms: m.t_ms }; }),
    }));
    const ticks = [0, 1, 2, 3, 4].map((k) => ({ x: X(lo + (k * span) / 4), t_ms: lo + (k * span) / 4 }));
    return { lanes, ticks, n, height: 6 + lanes.length * laneH + 18, x0, plot };
  }
  // one routine of /api/routines in words: "P1: taken medicine by 21:00 - 0 of 1 so far (missed)"
  function routineLine(r) {
    if (!r) return "";
    const got = Number.isFinite(r.count) ? " - " + r.count + " of " + (r.min_count || 1) + " today" : "";
    const st = r.state === "met" ? " (done)" : r.state === "missed" ? " (missed)" : r.state === "due" ? " (not yet)" : "";
    return (r.name || r.what || "routine") + got + st;
  }
  // the opt-in name of a person label from the state's faces ("" when none)
  const personName = (faces, label) => (faces && faces.names && typeof faces.names[label] === "string" ? faces.names[label] : "");
  // ==== end recall helpers
  // ==== qr encoder (T213, S1): QR Code model 2, byte mode, error correction L, versions 1-10 (up to 271 bytes); returns rows of booleans
  function qrMatrix(text) {
    const bytes = Array.from(new TextEncoder().encode(String(text)));
    const ECC = [0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18], BLK = [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4];
    const rawModules = (v) => { let r = (16 * v + 128) * v + 64; if (v >= 2) { const n = Math.floor(v / 7) + 2; r -= (25 * n - 10) * n - 55; if (v >= 7) r -= 36; } return r; };
    let ver = 0, nData = 0;
    for (let v = 1; v <= 10 && !ver; v++) {
      nData = Math.floor(rawModules(v) / 8) - ECC[v] * BLK[v];
      if (4 + (v < 10 ? 8 : 16) + 8 * bytes.length <= nData * 8) ver = v;
    }
    if (!ver) throw new Error("text too long for the QR code");
    const bits = [];
    const put = (val, n) => { for (let i = n - 1; i >= 0; i--) bits.push((val >>> i) & 1); };
    put(4, 4); put(bytes.length, ver < 10 ? 8 : 16);
    for (const b of bytes) put(b, 8);
    put(0, Math.min(4, nData * 8 - bits.length));
    while (bits.length % 8) bits.push(0);
    for (let pad = 0xEC; bits.length < nData * 8; pad ^= 0xEC ^ 0x11) put(pad, 8);
    const data = [];
    for (let i = 0; i < bits.length; i += 8) data.push(parseInt(bits.slice(i, i + 8).join(""), 2));
    // Reed-Solomon over GF(256), polynomial 0x11D
    const exp = new Array(512), log = new Array(256);
    for (let i = 0, x = 1; i < 255; i++) { exp[i] = x; log[x] = i; x <<= 1; if (x & 0x100) x ^= 0x11D; }
    for (let i = 255; i < 512; i++) exp[i] = exp[i - 255];
    const gmul = (a, b) => (a && b ? exp[log[a] + log[b]] : 0);
    const eccLen = ECC[ver];
    let gen = [1];
    for (let i = 0; i < eccLen; i++) { const nx = new Array(gen.length + 1).fill(0); for (let j = 0; j < gen.length; j++) { nx[j] ^= gen[j]; nx[j + 1] ^= gmul(gen[j], exp[i]); } gen = nx; }
    const rs = (block) => {
      const res = new Array(eccLen).fill(0);
      for (const b of block) { const f = b ^ res.shift(); res.push(0); for (let i = 0; i < eccLen; i++) res[i] ^= gmul(gen[i + 1], f); }
      return res;
    };
    const nb = BLK[ver], rawCw = Math.floor(rawModules(ver) / 8), shortLen = Math.floor(rawCw / nb) - eccLen, nLong = rawCw % nb;
    const blocks = [], eccs = [];
    for (let i = 0, k = 0; i < nb; i++) { const len = shortLen + (i < nb - nLong ? 0 : 1); const d = data.slice(k, k + len); k += len; blocks.push(d); eccs.push(rs(d)); }
    const all = [];
    for (let i = 0; i <= shortLen; i++) blocks.forEach((b) => { if (i < b.length) all.push(b[i]); });
    for (let i = 0; i < eccLen; i++) eccs.forEach((e) => all.push(e[i]));
    // the matrix: function patterns first, then the codewords in the zigzag, then the best of the 8 masks
    const size = ver * 4 + 17;
    const mod = Array.from({ length: size }, () => new Array(size).fill(false)), fn = Array.from({ length: size }, () => new Array(size).fill(false));
    const set = (x, y, dark) => { mod[y][x] = dark; fn[y][x] = true; };
    for (let i = 0; i < size; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
    const finder = (cx, cy) => { for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const x = cx + dx, y = cy + dy; if (x >= 0 && y >= 0 && x < size && y < size) { const d = Math.max(Math.abs(dx), Math.abs(dy)); set(x, y, d !== 2 && d !== 4); } } };
    finder(3, 3); finder(size - 4, 3); finder(3, size - 4);
    if (ver > 1) {
      const n = Math.floor(ver / 7) + 2, step = Math.floor((ver * 8 + n * 3 + 5) / (n * 4 - 4)) * 2, pos = [6];
      for (let p = size - 7; pos.length < n; p -= step) pos.splice(1, 0, p);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        if ((i === 0 && j === 0) || (i === 0 && j === n - 1) || (i === n - 1 && j === 0)) continue;
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) set(pos[i] + dx, pos[j] + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
      }
    }
    const drawFormat = (mask) => {
      const dat = (1 << 3) | mask;      // level L = 01
      let rem = dat; for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
      const f = ((dat << 10) | rem) ^ 0x5412, bit = (i) => ((f >>> i) & 1) !== 0;
      for (let i = 0; i <= 5; i++) set(8, i, bit(i));
      set(8, 7, bit(6)); set(8, 8, bit(7)); set(7, 8, bit(8));
      for (let i = 9; i < 15; i++) set(14 - i, 8, bit(i));
      for (let i = 0; i < 8; i++) set(size - 1 - i, 8, bit(i));
      for (let i = 8; i < 15; i++) set(8, size - 15 + i, bit(i));
      set(8, size - 8, true);
    };
    if (ver >= 7) {
      let rem = ver; for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1F25);
      const v = (ver << 12) | rem;
      for (let i = 0; i < 18; i++) { const a = size - 11 + (i % 3), b = Math.floor(i / 3), dk = ((v >>> i) & 1) !== 0; set(a, b, dk); set(b, a, dk); }
    }
    drawFormat(0);
    for (let right = size - 1, k = 0; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let vert = 0; vert < size; vert++) for (let j = 0; j < 2; j++) {
        const x = right - j, y = ((right + 1) & 2) === 0 ? size - 1 - vert : vert;
        if (!fn[y][x] && k < all.length * 8) { mod[y][x] = ((all[k >>> 3] >>> (7 - (k & 7))) & 1) !== 0; k++; }
      }
    }
    const MASKS = [(x, y) => (x + y) % 2 === 0, (x, y) => y % 2 === 0, (x, y) => x % 3 === 0, (x, y) => (x + y) % 3 === 0,
      (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0, (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
      (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0, (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0];
    const applyMask = (mk) => { for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (!fn[y][x] && MASKS[mk](x, y)) mod[y][x] = !mod[y][x]; };
    const penalty = () => {
      let p = 0, dark = 0;
      for (let t = 0; t < 2; t++) for (let a = 0; a < size; a++) {
        let run = 1;
        for (let b = 1; b < size; b++) {
          const cur = t ? mod[b][a] : mod[a][b], prev = t ? mod[b - 1][a] : mod[a][b - 1];
          if (cur === prev) { run++; if (run === 5) p += 3; else if (run > 5) p++; } else run = 1;
        }
      }
      for (let y = 0; y < size - 1; y++) for (let x = 0; x < size - 1; x++) if (mod[y][x] === mod[y][x + 1] && mod[y][x] === mod[y + 1][x] && mod[y][x] === mod[y + 1][x + 1]) p += 3;
      for (const row of mod) for (const c of row) if (c) dark++;
      return p + Math.floor(Math.abs(dark * 20 - size * size * 10) / (size * size)) * 10;
    };
    let best = 0, bestP = Infinity;
    for (let mk = 0; mk < 8; mk++) { applyMask(mk); drawFormat(mk); const p = penalty(); if (p < bestP) { bestP = p; best = mk; } applyMask(mk); }
    applyMask(best); drawFormat(best);
    return mod;
  }
  // ==== end qr encoder
  const fmt = (x, d = 1) => (x == null || Number.isNaN(x) ? "-" : Number(x).toFixed(d));
  const clock = (iso) => (iso ? new Date(iso).toLocaleTimeString([], { hour12: false }) : "-");
  const dayTime = (iso) => (iso ? new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }) : "-");
  const median = (xs) => {
    const s = xs.filter((x) => x != null).sort((a, b) => a - b);
    if (!s.length) return null;
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const dur = (a, b) => {
    const s = Math.max(0, (new Date(b || Date.now()) - new Date(a)) / 1000);
    return s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h";
  };

  async function api(path, opts = {}) {
    const init = { ...opts, headers: hdrs(opts.body ? { "Content-Type": "application/json" } : {}) };
    if (opts.body) init.body = JSON.stringify(opts.body);
    const r = await fetch(path, init);
    if (r.status === 401) { signedOut(); throw new Error("signed out"); }      // T244 (C-77): the sign-in form, not a toast loop
    let j = null;
    try { j = await r.json(); } catch (e) { /* no body */ }
    if (!r.ok) throw new Error((j && (j.detail || j.error)) || r.status + " " + r.statusText);
    return j;
  }
  const list = (x, key) => (Array.isArray(x) ? x : (x && x[key]) || []);

  let toastTimer = null;
  function toast(msg) {
    let t = $("toast");
    if (!t) { t = el("div", "toast"); t.id = "toast"; t.setAttribute("role", "status"); document.body.appendChild(t); }
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 4000);
  }

  /* ---------------------------------------------------------------- connection */
  let ws = null, retryAt = 0, retryTimer = null, lastMsg = 0, connMode = "connecting", controlUrl = "", sentLocked = null;
  let awaitingAnswer = false;      // T276: a push-to-talk answer is awaited ("Transcribing..."): the silence limit is 10 s
  let wsOpenedAt = null;      // T280: when the events socket opened (Date.now ms), null while it is not open
  // T237: nothing reconnects after the server said it is stopping; a tap reconnects.
  // T244 (C-78): a network gap is not a stop: the page keeps trying (LinkGuard's delays) for 10 minutes, at once on "online" and when it
  // becomes visible. (C-77): a closed session (close 4401, an API 401) goes to the sign-in form once; the back-off and the failure count
  // are reset by the first state message, not by a bare open (the server accepts a socket before it checks the session).
  const LS = window.LVSpeech || null;
  const STOPPED = LS ? LS.STOPPED_TEXT : "Stopped. Start it again from the SecondLook app";
  const link = LS && LS.LinkGuard ? new LS.LinkGuard({ onStop: (why) => onLinkStop(why), onResume: () => showCover(null) }) : null;
  const linkOk = () => !link || link.allowed();
  let vRetryTimer = null;
  function closeSockets() {
    try { if (ws) { ws.onclose = null; ws.close(); ws = null; } if (vws) { vws.onclose = null; vws.close(); vws = null; } } catch (e) { /* closed */ }
    clearTimeout(retryTimer);
    clearTimeout(vRetryTimer); vRetryTimer = null;
  }
  /* the cover over the picture: null | "stopped" | "signed_out" | "unreachable" | "offline" */
  function showCover(kind) {
    const n = $v("stopped-note"), b = $v("stopped-btn"), app = $v("stopped-app");
    n.classList.toggle("hidden", !kind);
    app.classList.add("hidden");
    b.classList.remove("hidden");
    if (!kind) return;
    if (kind === "stopped") {
      $v("stopped-text").textContent = STOPPED + ".";
      b.classList.add("hidden");
      if (controlUrl) { app.href = controlUrl; app.classList.remove("hidden"); }      // C-82: the app's address (state field control_url)
    } else if (kind === "signed_out") {
      $v("stopped-text").textContent = "Signed out.";
      b.textContent = "Sign in";
      b.onclick = () => location.assign("/dash");
    } else if (kind === "unreachable") {
      $v("stopped-text").textContent = (LS ? LS.UNREACHABLE_TEXT : "No connection") + ".";
      b.textContent = "Try again";
      b.onclick = () => { if (link && link.resume()) { connect(); if (!vws) connectVideo(); } };
    } else {
      $v("stopped-text").textContent = LS ? LS.offlineText(retryAt - Date.now()) : "No connection.";
      b.textContent = "Try now";
      b.onclick = tryNow;
    }
  }
  let coverKind = null;
  function cover(kind) { coverKind = kind; showCover(kind); }
  function onLinkStop(why) {
    closeSockets();
    clearState();      // C-82: no "connected" and "ready" over a frozen picture
    updateMic();      // T280: nothing reconnects: the mic is off
    if (why === "signed_out") {
      setConn("signed_out");
      if (LS && LS.signInOnce(sessionStorage, "/dash", (p) => location.assign(p))) return;
      cover("signed_out");
    } else if (why === "server") { setConn("stopped"); cover("stopped"); }
    else { setConn("unreachable"); cover("unreachable"); }
  }
  function signedOut() { if (link) link.signedOut(); else setConn("signed_out"); }
  function clearState() {
    S = null; tracksRing.length = 0; renderHealth();
    const g = cv.getContext("2d"); g.clearRect(0, 0, cv.width, cv.height);
    vcv.style.visibility = "hidden"; img.style.visibility = "hidden";
  }
  function setConn(mode, extra) {
    connMode = mode;
    const box = $("conn"), dot = $("conn-dot"), txt = $("conn-text");
    box.classList.toggle("retry", mode === "offline" || mode === "connecting");
    dot.className = "dot " + (mode === "live" ? "ok" : mode === "signed_out" || mode === "stopped" || mode === "unreachable" ? "bad" : "warn");
    txt.textContent = { live: "Live", connecting: "Connecting", signed_out: "Signed out", stopped: "Stopped", unreachable: "No connection" }[mode] ||
      (LS ? LS.offlineText(extra || 0) : "No connection");
  }
  function tryNow() {
    if (!linkOk() || (ws && ws.readyState <= 1)) return;
    clearTimeout(retryTimer);
    clearTimeout(vRetryTimer); vRetryTimer = null; connect();
    if (!vws) connectVideo();
  }
  window.addEventListener("online", tryNow);
  document.addEventListener("visibilitychange", () => { if (!document.hidden && !ws) tryNow(); });
  if (window.LVLog && document.getElementById("report-btn")) LVLog.reportButton(document.getElementById("report-btn"), document.getElementById("report-msg"));      // T251
  function connect() {
    if (!linkOk()) return;
    clearTimeout(retryTimer);
    if (connMode !== "offline") setConn("connecting");
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const w = ws = new WebSocket(proto + "//" + location.host + "/ws/events");      // T225: the session cookie goes with the socket
    let answered = false;
    wsOpenedAt = null;
    ws.onopen = () => { lastMsg = Date.now(); if (ws !== w) return; wsOpenedAt = lastMsg; bootstrap(); if (how) how.resub(); sentLocked = null; updateSoundOverlay(); sendKept(); updateMic(); };      // T250: the sound state; T280: a kept recording
    ws.onmessage = (ev) => {
      if (ws !== w) return;
      lastMsg = Date.now();
      let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
      if (m.type === "pong") { clockSync.add(m.t_ms, lastMsg, m.server_ms); return; }      // L1: the clock offset (latency helpers)
      if (m.type === "stopping") { if (link) link.stopping(); return; }      // T237: Stop was pressed in the app
      if (m.type === "state" && !answered) { answered = true; if (link) link.ok(); setConn("live"); if (coverKind === "offline") cover(null); }
      if (m.type === "state") onState(m.state); else if (m.type === "event") onEvent(m.event, true, lastMsg);
      else if (m.type === "tracks") onTracks(m);      // C-76
      else if (m.type === "cameras") renderCameras(m.cameras);
      else if (m.type === "error") camNote(m.reason || "Error");
      else if (m.type === "transcript") onTranscript(m);
      else if ((m.type === "overlay" || m.type === "decision") && how) how.onMessage(m);      // T228
    };
    ws.onerror = () => { if (ws !== w) return; try { w.close(); } catch (e) { /* closed */ } };
    ws.onclose = (ev) => { if (ws !== w) return; onClosed(ev); };
  }
  function onClosed(ev) {
    const openMs = wsOpenedAt === null ? null : Date.now() - wsOpenedAt;
    ws = null; wsOpenedAt = null;
    onState(null);
    if (link && link.closed(ev && ev.code)) return;      // T237: stopped (the server said so, signed out, or 10 minutes without it): no reconnect (onLinkStop: the mic off)
    updateMic();      // T280: the mic stays usable while the socket reconnects (the recording is kept)
    if (link && firstRetryNow(link.fails, openMs)) { retryAt = Date.now(); setConn("connecting"); retryTimer = setTimeout(connect, 0); return; }      // T280
    const wait = link ? link.nextDelay() : 8000;
    retryAt = Date.now() + wait;
    setConn("offline", wait);
    if (link && link.fails > 1) cover("offline");      // the first failure is retried at once, without a cover
    retryTimer = setTimeout(connect, wait);
  }
  // T280: a socket found dead (no answer to the ping) is let go at once: its close handshake would wait on the dead link (Chrome keeps it
  // CLOSING until the server's close frame arrives), so the reconnect starts now and the old socket's late messages are ignored.
  function dropSocket() {
    const dead = ws;
    if (!dead) return;
    dead.onopen = dead.onmessage = dead.onerror = dead.onclose = null;
    try { dead.close(); } catch (e) { /* closed */ }
    onClosed({ code: 1006 });
  }
  const PAGE = makePageStats();      // T277: window.LV_PAGE_STATS, read by scripts/e2e_live.py
  window.LV_PAGE_STATS = PAGE.s;
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) PAGE.longTask(e.duration); }).observe({ type: "longtask", buffered: true }); }
  catch (e) { /* no long task timing in this browser */ }
  const clockSync = makeClockSync(9);      // L1: the server clock (alert_seen reports)
  let lastClockPing = 0;
  const silenceCheck = makeSilenceCheck(LIVENESS);      // T276: a stalled page does not close its own live socket; T280: it pings first
  setInterval(() => {
    const now = Date.now(), r = silenceCheck.tick(now, lastMsg, awaitingAnswer);
    if (r.act === "reset") lastMsg = now;
    else if (r.act !== "ping" && r.act !== "close" && ws && ws.readyState === 1 && now - lastClockPing >= CLOCK_PING_MS) {
      lastClockPing = now;      // L1: a ping every 5 s for the clock offset (the pong also counts as a message for the liveness check)
      try { ws.send(JSON.stringify({ type: "ping", t_ms: now })); } catch (e) { /* closing */ }
    } else if (r.act === "ping" && ws && ws.readyState === 1) {
      try { ws.send(JSON.stringify({ type: "ping", t_ms: now })); } catch (e) { /* closing */ }      // T280: answered by a pong (live_server)
    } else if (r.act === "close" && ws && ws.readyState === 1) {
      if (window.LVLog) LVLog.add("ws_silence", { silence_ms: Math.round(r.silence), stall: r.stalled, ptt: awaitingAnswer });      // T276
      dropSocket();
    }
    if (!ws && connMode === "offline" && linkOk()) { setConn("offline", Math.max(0, retryAt - Date.now())); if (coverKind === "offline") showCover("offline"); }
  }, 500);

  /* ---------------------------------------------------------------- state */
  let S = null;                              // last loop state (+ camera)
  const alerts = [];                         // newest first
  const alertNodes = new Map();              // id -> button
  const lastP = new Map();                   // "label|scope" -> p
  const lastAlert = new Map();               // "label|scope" -> ms
  let recent = [];
  let sessionStart = 0;                      // C-87: when the running session started (ms), 0 = not known
  const alertIds = new Set();                // C-87: every alert this page saw (the list keeps 100; the count does not stop at 100)
  const tracksRing = [];                     // C-76: the newest {"type":"tracks"} messages
  let tracksAt = -1e9;

  const ruleKey = (label, scope) => label + "|" + (scope || "everyone");

  async function bootstrap() {
    try {
      const s = await api("/api/state");
      for (const e of s.events || []) onEvent(e, false);
    } catch (e) { /* the ws state carries on */ }
    try {
      const ses = list(await api("/api/history/sessions"), "sessions");
      const cur = ses.find((x) => !x.ended);      // C-87: the session that runs now (its alerts make "Alert delay")
      sessionStart = cur ? Date.parse(cur.started) || 0 : 0;
      if (ses.length) {
        const d = await api("/api/history/sessions/" + encodeURIComponent(ses[0].id));
        const parts = splitSuppressed(list(d, "alerts").map(normAlert));
        for (const a of [...parts.held].reverse()) addSuppressed(a);
        mergeAlerts(parts.shown);
      }
    } catch (e) { /* history is optional */ }
  }

  /* ---------------------------------------------------------------- cameras (T207) */
  let cams = null;      // the server's list; null = this server does not report cameras (the button stays hidden)
  let camNoteTimer = null, camSig = "";
  const camMeta = new Map();      // camera id -> its meta line
  const camsOpen = () => !$v("cams-pop").classList.contains("hidden");
  function camNote(text) {
    $v("cams-note").textContent = text || "";
    clearTimeout(camNoteTimer);
    if (text) camNoteTimer = setTimeout(() => { $v("cams-note").textContent = ""; }, 6000);
  }
  function sendCam(msg, what) {
    if (!ws || ws.readyState !== 1) { camNote("Not connected."); return; }
    ws.send(JSON.stringify(msg));
    camNote(what);
  }
  // S1: a QR code, so a phone only has to scan it. T244 (C-81): the code leads to the SecondLook app with open=cam (the app signs the phone
  // in and opens the camera page); the bare /cam link led to the key form. Without the app's address (an older server) the /cam link stays.
  const camLink = () => (controlUrl ? controlUrl.replace(/\/+$/, "") + "/app/?open=cam" : location.origin + "/cam");      // T225: no key in links
  function drawQr(cv, text, scale) {
    const m = qrMatrix(text), q = 4, n = m.length + 2 * q;
    cv.width = cv.height = n * scale;
    const g = cv.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height); g.fillStyle = "#000";
    for (let y = 0; y < m.length; y++) for (let x = 0; x < m.length; x++) if (m[y][x]) g.fillRect((x + q) * scale, (y + q) * scale, scale, scale);
  }
  function drawLink(link, text, shown) {
    const box = $v("cams-qr-box");
    $v("cams-qr-text").textContent = text;
    try { drawQr($v("cams-qr"), link, 4); box.classList.remove("hidden"); $v("cams-link").textContent = shown; }
    catch (e) { box.classList.add("hidden"); }      // a link longer than 271 bytes: no code
  }
  function showFallbackQr() {
    drawLink(camLink(), controlUrl ? "Scan with the phone's camera. It opens the SecondLook app, which opens the camera page."
      : "Scan with the phone's camera, then sign in on the phone.", camLink());
  }
  // T251 (C-81): the QR carries a one-time code made here (POST /api/pair on this live server): <origin>/pair#<code> (a fragment is never
  // sent in a request line). It works once, for 2 minutes; a new one is made while the panel stays open. A failure keeps the old link.
  const PAIR_TEXT = "Scan with the phone's camera. The camera page opens already signed in. The code works once, for 2 minutes.";
  let pairTimer = null;
  async function showQr() {
    clearTimeout(pairTimer);
    try {
      const j = await api("/api/pair", { method: "POST" });
      if (!j || typeof j.code !== "string" || !/^[A-Z0-9]{6,16}$/.test(j.code)) throw new Error("no code");
      if ($v("cams-pop").classList.contains("hidden")) return;
      drawLink(location.origin + "/pair#" + j.code, PAIR_TEXT, "Code " + j.code);
      pairTimer = setTimeout(() => { if (!$v("cams-pop").classList.contains("hidden")) showQr(); }, Math.max(10, (Number(j.ttl_s) || 120) - 10) * 1000);
    } catch (e) { showFallbackQr(); }
  }
  function setCamsOpen(on) {
    $v("cams-pop").classList.toggle("hidden", !on);
    $v("cams-btn").setAttribute("aria-expanded", String(on));
    if (on) showQr(); else clearTimeout(pairTimer);
  }
  function renderCameras(list) {
    if (!Array.isArray(list)) return;
    cams = list;
    const btn = $v("cams-btn");
    btn.classList.remove("hidden");
    $v("cams-n").textContent = list.length ? String(list.length) : "";
    const box = $v("cams-list");
    const names = cameraLabels(list, deviceName);
    const sig = JSON.stringify(list.map((c, i) => [c.id, c.active, names[i]]));
    if (sig === camSig) {      // the same cameras: only the numbers move (the buttons stay, so a tap is never lost to a rebuild)
      list.forEach((c) => { const m = camMeta.get(c.id); if (m) m.textContent = cameraMeta(c); });
      return;
    }
    camSig = sig; camMeta.clear();
    box.replaceChildren();
    if (!list.length) box.append(el("div", "nothing", "No camera yet. Use this computer's camera (below), or scan the code with a phone."));
    list.forEach((c, i) => {
      const row = el("div", "camrow" + (c.active ? " active" : ""));
      const nm = el("div", "nm", names[i]);      // the active row also has a green dot (css) and "Active" in its meta line
      const use = el("button", "btn" + (c.active ? "" : " primary"), "Use");
      use.type = "button"; use.disabled = !!c.active; use.setAttribute("aria-label", "Use " + names[i]);
      use.onclick = () => sendCam(useCameraMsg(c.id), "Switching to " + names[i] + "...");
      const lens = el("button", "btn", "Other camera");      // C-87: plain words (the aria-label keeps "Switch lens on ...")
      lens.type = "button"; lens.setAttribute("aria-label", "Switch lens on " + names[i]);
      lens.onclick = () => sendCam(cameraCmdMsg(c.id, "next_lens"), "Asked " + names[i] + " to use its other camera.");
      const meta = el("div", "meta", cameraMeta(c));
      camMeta.set(c.id, meta);
      row.append(nm, use);
      if (c.lenses == null || c.lenses > 1) row.append(lens);      // C-85: no lens button where the page reported one lens
      row.append(meta);
      box.append(row);
    });
  }
  // T244 (C-85): this computer's camera runs inside this page: the capture code of the camera page (static/capture.js) on a second
  // socket to /ws/cam. One click and the browser's permission (it was a popup of /cam with its own Start: four clicks, two windows).
  // A framed /cam is not possible: the pages refuse to be framed (frame-ancestors 'none'), and that stays.
  let selfCam = null;
  function openOwnCamera() {
    if (!window.LVCapture) { camNote("The camera module did not load. Reload the page."); return; }
    if (!selfCam) {
      selfCam = LVCapture.createCamera({ video: $v("selfcam-video"), canvas: $v("selfcam-canvas"), device: deviceName(navigator.userAgent) || "This computer",
        onState: (st, text) => {
          $v("selfcam").classList.toggle("hidden", st === "stopped" && !text);
          $v("selfcam-text").textContent = "This computer's camera: " + (text || st);
          if (st === "blocked" || (st === "stopped" && text)) camNote(text);
        } });
    }
    $v("selfcam").classList.remove("hidden");
    setCamsOpen(false);
    selfCam.start();
  }
  $v("selfcam-stop").onclick = () => { if (selfCam) selfCam.stop(); $v("selfcam").classList.add("hidden"); };
  $v("cams-self").onclick = (e) => { e.stopPropagation(); openOwnCamera(); };
  for (const [id, fn] of [["nf-self", openOwnCamera], ["nf-phone", () => setCamsOpen(true)]]) {
    $v(id).addEventListener("pointerdown", (e) => e.stopPropagation());      // the picture's select gesture must not take the tap
    $v(id).onclick = (e) => { e.stopPropagation(); fn(); };
  }
  for (const id of ["stopped-btn", "stopped-app"]) $v(id).addEventListener("pointerdown", (e) => e.stopPropagation());
  $v("cams-btn").onclick = (e) => { e.stopPropagation(); setCamsOpen(!camsOpen()); };
  document.addEventListener("click", (e) => { if (camsOpen() && !$v("cams-pop").contains(e.target)) setCamsOpen(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && camsOpen()) { setCamsOpen(false); $v("cams-btn").focus(); } });

  /* ---------------------------------------------------------------- face memory settings (T229) */
  const setOpen = () => !$v("set-pop").classList.contains("hidden");
  function setSetOpen(on) {
    $v("set-pop").classList.toggle("hidden", !on);
    $v("set-btn").setAttribute("aria-expanded", String(on));
  }
  let faceSig = "";
  function parseRetention(t) {      // "6h" | "2d" | "week" | "always" -> [mode, value]
    const m = /^(\d+)([hd])$/.exec(t || "");
    return m ? [m[2] === "h" ? "hours" : "days", +m[1]] : [t === "always" ? "always" : "week", 1];
  }
  function syncFaceInputs() {
    const mode = $v("face-mode").value, val = $v("face-val");
    val.classList.toggle("hidden", mode === "week" || mode === "always");
    val.max = mode === "days" ? "6" : "24";
    if (+val.value > +val.max) val.value = val.max;
  }
  function renderFaces(f) {
    $v("face-set").classList.toggle("hidden", !f);      // T244 (C-87): Settings is always there (the voice); face memory only when the server has it
    if (!f) return;
    const sig = JSON.stringify([f.retention, f.people, f.persisted, f.named]);
    if (sig === faceSig) return;
    faceSig = sig;
    renderNamed(Array.isArray(f.named) ? f.named : []);
    if (!setOpen() || document.activeElement === document.body) {
      const [mode, val] = parseRetention(f.retention);
      $v("face-mode").value = mode; $v("face-val").value = val; syncFaceInputs();
    }
    $v("face-note").textContent = f.people + (f.people === 1 ? " person" : " people") + " remembered by face" +
      (f.persisted ? ", kept across sessions." : ", for this session only (no encryption key on the server).");
  }
  // item 11: the named people with "Forget <name>" (a confirm step: the face, the name and every memory record of that person go)
  let forgetName = null;
  function renderNamed(named) {
    $v("pv-names").classList.toggle("hidden", !named.length);
    const ul = $v("pv-names-list");
    ul.replaceChildren();
    for (const n of named) {
      const li = el("li"), b = el("button", "btn sm danger", "Forget " + n);
      b.type = "button";
      b.onclick = () => {
        forgetName = n;
        $v("pv-name-q").textContent = "Forget " + n + "? The face, the name and every memory record of " + n + " are deleted now; this cannot be undone.";
        $v("pv-name-confirm").classList.remove("hidden");
      };
      li.append(el("span", null, n), b);
      ul.append(li);
    }
  }
  $v("pv-name-no").onclick = () => { forgetName = null; $v("pv-name-confirm").classList.add("hidden"); };
  $v("pv-name-yes").onclick = async () => {
    const n = forgetName;
    $v("pv-name-confirm").classList.add("hidden");
    forgetName = null;
    if (!n) return;
    try {
      const j = await api("/api/faces/forget_name", { method: "POST", body: { name: n } });
      toast("Forgot " + j.forgotten + " (" + j.rows + " memory records)");
      faceSig = ""; refreshState();
    } catch (e) { toast("Could not forget: " + e.message); }
  };
  $v("face-mode").onchange = syncFaceInputs;
  $v("set-btn").onclick = (e) => { e.stopPropagation(); setSetOpen(!setOpen()); };
  document.addEventListener("click", (e) => { if (setOpen() && !$v("set-pop").contains(e.target)) setSetOpen(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && setOpen()) { setSetOpen(false); $v("set-btn").focus(); } });
  $v("face-save").onclick = async () => {
    const mode = $v("face-mode").value;
    try {
      const j = await api("/api/faces/retention", { method: "POST", body: { mode, value: mode === "hours" || mode === "days" ? +$v("face-val").value : null } });
      toast("Remembering people for " + j.retention);
      refreshState();
    } catch (e) { toast("Could not save: " + e.message); }
  };
  $v("face-forget-all").onclick = async () => {
    if (!confirm("Forget everyone? All stored faces are deleted now.")) return;
    try { const j = await api("/api/faces/forget_all", { method: "POST", body: {} }); toast("Forgot " + j.forgotten + (j.forgotten === 1 ? " person" : " people")); refreshState(); }
    catch (e) { toast("Could not forget: " + e.message); }
  };
  $v("face-export").onclick = async () => {
    try {
      const r = await fetch("/api/faces/export", { headers: hdrs(), cache: "no-store" });
      if (!r.ok) throw new Error(r.status + " " + r.statusText);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob()); a.download = "face-memory-export.json"; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e) { toast("Export failed: " + e.message); }
  };
  /* ---------------------------------------------------------------- privacy (item 6): forget memory, history retention */
  const pvMsg = (t) => { $v("pv-msg").textContent = t; };
  const pvConfirm = (on) => { $v("pv-confirm").classList.toggle("hidden", !on); $v("pv-forget-all").classList.toggle("hidden", on); };
  async function pvForget(body) {
    try {
      const j = await api("/api/memory/forget", { method: "POST", body });
      const f = j.forgotten || {};
      pvMsg("Forgot " + (f.rows || 0) + " records and " + (f.keyframes || 0) + " stored frames" + (j.all ? " from every session." : " from this session."));
      if (view === "history") loadHistory();
    } catch (e) { pvMsg("Could not forget: " + e.message); }
  }
  $v("pv-forget-session").onclick = async () => {
    try {
      const cur = list(await api("/api/history/sessions"), "sessions").find((s) => !s.ended);
      if (!cur) { pvMsg("No session is running."); return; }
      await pvForget({ session: cur.id });
    } catch (e) { pvMsg("Could not forget: " + e.message); }
  };
  $v("pv-forget-all").onclick = () => pvConfirm(true);
  $v("pv-no").onclick = () => { pvConfirm(false); $v("pv-forget-all").focus(); };
  $v("pv-yes").onclick = async () => { pvConfirm(false); await pvForget({ all: true }); };
  async function loadRetention() {
    try {
      const j = await api("/api/history/retention");
      if (j && j.keep_days != null && document.activeElement !== $v("pv-keep")) $v("pv-keep").value = j.keep_days;
    } catch (e) { /* no history store: the field keeps its default */ }
  }
  $v("pv-keep-save").onclick = async () => {
    const n = Math.round(+$v("pv-keep").value);
    if (!(n >= 1 && n <= 90)) { pvMsg("Choose 1 to 90 days."); return; }
    try {
      const j = await api("/api/history/retention", { method: "POST", body: { keep_days: n } });
      pvMsg("Alert history is kept for " + j.keep_days + (j.keep_days === 1 ? " day" : " days") + (j.purging ? "; older clips are being removed now." : "."));
    } catch (e) { pvMsg("Could not save: " + e.message); }
  };
  $v("set-btn").addEventListener("click", () => { if (setOpen()) { pvConfirm(false); loadRetention(); } });
  /* ---------------------------------------------------------------- notifications (item 4): routing of the server's channels */
  const NOTIFY_NAMES = { ntfy: "ntfy (phone app)", telegram: "Telegram", slack: "Slack", discord: "Discord", webhook: "Webhook", email: "Email", sms: "SMS" };
  const notifyMsg = (t) => { $v("notify-msg").textContent = t; };
  let notifyView = null;
  function renderNotify(v) {
    notifyView = v;
    $v("notify-set").classList.remove("hidden");
    const box = $v("notify-channels");
    box.replaceChildren();
    const s = v.settings, conf = v.configured || {};
    for (const ch of v.channels || []) {
      const row = el("div", "setrow");
      const name = el("span", "", (NOTIFY_NAMES[ch] || ch) + (conf[ch] ? "" : " (not set up)"));
      row.append(name);
      for (const [lv, text] of [["level1", "At once"], ["level2", "Escalation"]]) {
        const lab = el("label", "toggle");
        const cb = document.createElement("input");
        cb.type = "checkbox"; cb.dataset.channel = ch; cb.dataset.level = lv;
        cb.checked = (s[lv] || []).includes(ch);
        cb.disabled = !conf[ch];
        lab.append(cb, document.createTextNode(" " + text));
        row.append(lab);
      }
      box.append(row);
    }
    $v("notify-after").value = s.escalate_after_s;
    $v("notify-image").checked = !!s.include_image;
    $v("notify-health").checked = !!s.notify_health;
    const any = Object.values(conf).some(Boolean);
    $v("notify-note").textContent = !any ? "No channel is set up on the server (Secret lv-notify)."
      : !v.public_base ? "Channels are set up. Open this page from its public address once so messages can carry an acknowledge link."
      : "Alerts go to the checked channels; an unacknowledged alert escalates.";
  }
  async function loadNotify() {
    try { renderNotify(await api("/api/notify/settings")); }
    catch (e) { $v("notify-set").classList.add("hidden"); }      // no history store on the server: no notifications
  }
  function notifyForm() {
    const out = { level1: [], level2: [] };
    for (const cb of $v("notify-channels").querySelectorAll("input[type=checkbox]")) {
      const keep = cb.disabled ? (notifyView.settings[cb.dataset.level] || []).includes(cb.dataset.channel) : cb.checked;
      if (keep) out[cb.dataset.level].push(cb.dataset.channel);
    }
    out.escalate_after_s = +$v("notify-after").value;
    out.include_image = $v("notify-image").checked;
    out.notify_health = $v("notify-health").checked;
    return out;
  }
  $v("set-btn").addEventListener("click", () => { if (setOpen()) loadNotify(); });
  $v("notify-save").onclick = async () => {
    if (!notifyView) return;
    try { renderNotify(await api("/api/notify/settings", { method: "POST", body: notifyForm() })); notifyMsg("Saved."); }
    catch (e) { notifyMsg("Could not save: " + e.message); }
  };
  $v("notify-test").onclick = async () => {
    notifyMsg("Sending a test...");
    try {
      const r = (await api("/api/notify/test", { method: "POST", body: {} })).results || {};
      const parts = Object.entries(r).map(([ch, x]) => (NOTIFY_NAMES[ch] || ch) + ": " + (x.ok ? "sent" : x.error));
      notifyMsg(parts.length ? parts.join("; ") : "No channel is checked for alerts at once.");
    } catch (e) { notifyMsg("Test failed: " + e.message); }
  };
  // T251 (T244 left it): Stop in Settings, with a confirm. POST /api/stop on this server, which forwards it to the control service with
  // the key it holds. Shown only when the server names the control app (control_url); else the link to the app stays the way to stop.
  const stopNote = (t) => { $v("stop-note").textContent = t; };
  async function triggerStop(btn) {
    if (btn) { btn.disabled = true; btn.textContent = "Stopping..."; }
    stopNote("Stopping. Returning to launcher...");
    toast("Stopping. Returning to launcher...");
    try {
      await api("/api/stop", { method: "POST", body: {} });
      stopNote("Stopping. The pages close in a moment.");
      if (controlUrl) setTimeout(() => { location.href = controlUrl.replace(/\/+$/, "") + "/app/"; }, 1500);
    } catch (e) {
      if (btn) { btn.disabled = false; btn.textContent = btn.id === "stop-btn" ? "Stop the live system" : "Stop"; }
      const err = "Could not stop from here: " + e.message;
      stopNote(err);
      toast(err);
    }
  }
  $v("stop-btn").onclick = () => { $v("stop-confirm").classList.remove("hidden"); $v("stop-yes").focus(); };
  $v("stop-no").onclick = () => { $v("stop-confirm").classList.add("hidden"); };
  $v("stop-yes").onclick = () => { $v("stop-confirm").classList.add("hidden"); triggerStop($v("stop-btn")); };
  const headStop = document.getElementById("head-stop-btn");
  if (headStop) {
    let armTimer = 0;
    headStop.onclick = () => {
      if (headStop.dataset.armed !== "1") {
        headStop.dataset.armed = "1";
        headStop.textContent = "Confirm stop?";
        clearTimeout(armTimer);
        armTimer = setTimeout(() => { delete headStop.dataset.armed; headStop.textContent = "Stop"; }, 5000);
        return;
      }
      clearTimeout(armTimer);
      delete headStop.dataset.armed;
      triggerStop(headStop);
    };
  }

  function onState(s) {
    S = s;
    updateMic();
    renderHealth();
    renderFaces(s && s.faces);
    if (s && Array.isArray(s.cameras)) renderCameras(s.cameras);
    if (!s) return;
    if (typeof s.control_url === "string" && /^https?:\/\//.test(s.control_url) && s.control_url !== controlUrl) {      // C-57/C-82: the app's address
      controlUrl = s.control_url;
      $v("set-app").href = controlUrl; $v("set-app").classList.remove("hidden");
      $v("stop-row").classList.remove("hidden");      // T251: the Stop needs the control app's address (the server forwards it there)
      const hsb = document.getElementById("head-stop-btn"); if (hsb) hsb.classList.remove("hidden");
    }
    renderPeople();
    renderRules();
    if (!tracksLive()) drawBoxes();      // C-76: with the per-frame tracks the boxes go with the frames, not with this 2 Hz message
  }
  // C-76: every tracker result comes as {"type":"tracks","t":<frame time>,"persons":[...]}; the boxes are drawn with the frame they belong to
  const tracksLive = () => performance.now() - tracksAt < TRACKS_LIVE_MS;
  function onTracks(m) {
    if (!m || !Array.isArray(m.persons) || !Number.isFinite(m.t)) return;
    tracksAt = performance.now();
    tracksRing.push(m);
    while (tracksRing.length > 48) tracksRing.shift();
    if (!videoLive()) drawBoxes();      // the polled picture: the newest boxes
  }
  /* the tracks to draw: the per-frame message of the frame on screen; else (an older server, no message for 2 s) the state's */
  function currentTracks() {
    if (tracksLive()) {
      const m = videoLive() ? pickTracks(tracksRing, FT) : tracksRing[tracksRing.length - 1];
      if (!m) return lastDrawn;
      const w = m.w || (S && S.tracks && S.tracks.w) || vcv.width || img.naturalWidth, h = m.h || (S && S.tracks && S.tracks.h) || vcv.height || img.naturalHeight;
      return (lastDrawn = { w, h, persons: m.persons, t: m.t });
    }
    return S && S.tracks;
  }
  let lastDrawn = null;
  window.LV_BOX_STATS = { drawn: 0, paired: 0 };      // the browser check: boxes drawn a second (C-76: at least 15 on a 16 fps picture)

  // L1: receive, render (the next frame after the row was added) and chime times of a live alert, sent back on the events socket
  let lastChimeMs = -Infinity;
  function reportSeen(id, recvMs) {
    requestAnimationFrame(() => {
      const msg = seenReport(id, clockSync, recvMs, Date.now(), lastChimeMs);
      if (msg && ws && ws.readyState === 1) { try { ws.send(JSON.stringify(msg)); } catch (e) { /* closing */ } }
    });
  }
  function onEvent(e, live, recvMs) {
    if (!e) return;
    if (e.type === "alert") {
      const a = normAlert(e);
      const fresh = live && !alertNodes.has(a.id);
      lastP.set(ruleKey(a.rule, a.scope), a.p);
      // T237: through the announcer (the allow-list, at most once per 20 s for one rule and person); a chime when the voice is off
      // T244 (C-83): the server names the one screen that speaks (speak: true | false)
      if (!alertNodes.has(a.id) && addAlert(a, live) && live) {
        const here = speaksHere(e);
        showSoundNote(!here);
        if (here && announce("alert", V ? V.alertText(a) : a.rule || "Alert", a) === "spoken") ackState.id = a.id;
      }
      if (fresh && Number.isFinite(recvMs)) reportSeen(a.id, recvMs);
    } else if (e.type === "alert_suppressed") {      // item 2: held back by the false-alarm memory: listed under "Suppressed (n)"
      addSuppressed(normAlert(e));
    } else if (e.type === "alert_sentence") {
      for (const a of sentenceTargets(alerts, e)) { a.sentence = e.sentence; updateAlertNode(a); }      // A13: by the ids the server names
    } else if (e.type === "alert_clip") {      // A5: the clip of an alert is written: its thumbnail loads now
      const n = alertNodes.get(e.id);
      if (n && n._img) loadWithRetry(n._img, n._alert.thumb);
    } else if (e.type === "event_update") {      // T176: the action of an alerted rule goes on: grow its row, no new row
      const a = alerts.find((x) => x.id === e.id);
      if (a) {
        a.count = e.count || a.count;
        a.span = e.t_end != null && e.t_start != null ? Math.max(0, e.t_end - e.t_start) : a.span;
        if (live) lastAlert.set(ruleKey(a.rule, a.scope), Date.now());
        updateAlertNode(a);
      }
    } else if (e.type === "person_check") {
      lastP.set(ruleKey(e.rule, e.person || "everyone"), e.p_yes);
    } else if (e.type === "instruction" && e.text) {
      pendingClear(e.text);      // T220: "Adding: ..." turns into the rule (the next state shows it)
      pushRecent(e.text);
      const msg = V && V.confirmText(e);
      if (live && msg) vstat(msg);      // T237: the rule confirmation as text only (it was read aloud, T187)
      const notes = timeNotesText(e.time_notes);      // item 3: "Watching only 23:00-06:00 (local time)"
      if (live) pushFeed("rule", "Watching updated", (msg || ("Updated: " + e.text)) + (notes ? " " + notes + "." : ""));
      if (live) offerUndo(e);      // L3: "Added: ... [Undo]" for an instruction this page sent
    } else if (e.type === "plan_error") {      // T191: the reason is shown under the instruction box (T237: not read aloud: an error)
      const why = e.say || e.error || (V ? V.confirmText(e) : "");
      pendingClear(e.text);      // T220
      if (why) { vstat(why); pushFeed("error", "Not applied", why); }
    } else if (e.type === "alert_feedback" && (e.verdict === "true" || e.verdict === "false")) {      // a rating made on any device
      ratings.set(e.id, e.verdict);
      refreshRating(e.id);
      if (e.verdict === "true") restoreSuppressed(e.id);
    } else if (e.type === "rule_tier" && e.label) {      // item 1: a tier changed on any device
      const w = ((S && S.watch) || []).find((x) => x.label === e.label);
      if (w) { w.tier = tierName(e.tier); renderRules(); }
    } else if (e.type === "alert_ack") {      // T244 (C-84): OK on any device is seen by every device
      const a = alerts.find((x) => x.id === e.id);
      if (a) { markAcked(a); ackSpeech(ackState, a.id, resetSpeech); }
    } else if (e.type === "memory_answer") {      // T199: a spoken or typed question about the past, answered from the person memory
      showAnswer(e.answer, e.observed);
      if (!showCount(e)) showProof(e.rows);      // the proof of an earlier typed question does not stay under this answer
      vstat(e.answer);
      pushFeed("answer", "Assistant", e.answer);
      // T237: spoken only when the question was asked by voice. T244 (C-33): the server names the connection that asked (asker: true); that
      // page speaks it whatever its sound switch says; another page does not. An older server: the voice flag decides, as before.
      const mine = e.asker === true || (e.asker === undefined && e.voice);
      if (live && mine) announce("answer", e.say || e.answer, null, e.asker === true);
    } else if (e.type === "camera_health") {      // item 5: a camera health change (covered, dark, no frames, frozen, back to ok)
      const ch = camHealthText(e);
      if (live) pushFeed(ch ? "error" : "rule", "Camera", ch ? ch.text : "Camera picture is back to normal");
    } else if (e.type === "routine_missed") {      // item 10: a routine check missed its deadline today
      if (live) { pushFeed("error", "Routine", (e.name || e.what || "A routine") + ": missed (" + (e.count || 0) + " of " + (e.min_count || 1) + ")"); toast("Routine missed: " + (e.name || e.what || "")); }
      if (view === "history") loadRoutines();
    } else if (e.type === "routine_added" && e.routine) {
      if (live) pushFeed("rule", "Routine added", e.routine.name || e.routine.what || "");
      if (view === "history") loadRoutines();
    } else if (e.type === "zones_changed" && Array.isArray(e.zones)) {      // item 9: zones saved on any device
      if (!zoneEd.dirty) { zoneEd.zones = e.zones; renderZones(); drawBoxes(); }
    } else if (e.type === "stt") {      // T187: seconds the server took to transcribe one utterance (this page's or the phone's)
      $v("h-stt").textContent = fmt(e.stt_s, 2) + " s";
    }
  }

  /* ---------------------------------------------------------------- health strip */
  const SHOWN = makeRateMeter(() => performance.now(), 3000);      // T238
  function renderHealth() {
    const cam = S && S.camera;
    if (window.LV_VIDEO_STATS) SHOWN.sample(window.LV_VIDEO_STATS.snapshot().painted);      // T238: what this page painted
    const hc = healthCells(S, SHOWN.rate(), deviceName);      // T244 (C-79): four cells in plain words
    $("h-cam").textContent = hc.cam; $("h-cam-dot").className = "dot " + hc.camCls;
    const ch = camHealthText(S && S.camera_health);      // item 5: the camera health watchdog overrides the camera cell
    $("h-cam").classList.toggle("cam-health", !!ch);
    if (ch) { $("h-cam").textContent = ch.text; $("h-cam-dot").className = "dot " + ch.cls; }
    $("h-shown").textContent = hc.picture; $("h-ai").textContent = hc.ai;
    $("h-gpu").textContent = hc.system; $("h-gpu-dot").className = "dot " + hc.sysCls;
    const lab = labelsHealth(S);      // A-A4: a stopped labels thread leaves new people without a name
    $("h-lab").textContent = lab.text;
    $("h-lab-dot").className = "dot " + lab.cls;
    $("h-fps").textContent = cam ? fmt(cam.fps_in, 1) + " fps" : "-";
    $("h-rates").textContent = ratesText(cam && cam.rates, SHOWN.rate());
    $("h-rtt").textContent = cam && cam.rtt_ms != null ? fmt(cam.rtt_ms, 0) + " ms" : "-";
    $("h-win").textContent = S && S.window_period_s != null ? "every " + fmt(S.window_period_s, 2) + " s" : "-";
    const lat = sessionLatency(alerts, sessionStart, median);      // C-87: this session's alerts only
    $("h-lat").textContent = lat == null ? "-" : fmt(lat, 1) + " s";
    $("h-alerts").textContent = String(alertCount());
  }
  $v("h-details-btn").onclick = () => {
    const open = $v("h-details").classList.toggle("hidden") === false;
    $v("h-details-btn").setAttribute("aria-expanded", String(open));
    $v("h-details-btn").textContent = open ? "Hide details" : "Details";
  };
  const inspBtn = document.getElementById("inspector-btn");
  if (inspBtn) {
    inspBtn.onclick = () => {
      const strip = $v("health");
      const open = strip.classList.toggle("collapsed") === false;
      inspBtn.setAttribute("aria-expanded", String(open));
      if (!open) {
        $v("h-details").classList.add("hidden");
        $v("h-details-btn").setAttribute("aria-expanded", "false");
        $v("h-details-btn").textContent = "Details";
      }
    };
  }
  function pushFeed(kind, title, body) {
    const feed = document.getElementById("chat-feed"), empty = document.getElementById("chat-empty"), cnt = document.getElementById("chat-n");
    if (!feed || !body) return;
    if (empty) empty.remove();
    const box = el("div", "chat-msg " + (kind || "answer"));
    const meta = el("div", "meta");
    const ts = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
    meta.append(el("span", null, title), el("span", "num", ts));
    box.append(meta, el("div", null, body));
    feed.append(box);
    while (feed.children.length > 60) feed.removeChild(feed.firstChild);
    if (cnt) cnt.textContent = "(" + feed.children.length + ")";
    feed.scrollTop = feed.scrollHeight;
  }

  /* ---------------------------------------------------------------- live frame and boxes */
  let FT = null, FTraw = "", lastNewAt = 0, shownAr = 0;
  const frameUrls_ = makeUrlTracker((u) => URL.revokeObjectURL(u));      // A14
  const stage = $("stage"), img = $("frame"), cv = $("boxes");
  let view = "live";

  /* T232: the live picture is pushed on /ws/video at the camera's rate, decoupled from inference (B1, B2 of docs/VIDEO_PATH_T232.md). Each
     frame is acknowledged on arrival (the server keeps at most a few unacknowledged), decoded off the main thread (createImageBitmap), and
     only the newest decoded one is painted, once per animation frame: a slow page skips frames, it never builds a backlog. */
  const vcv = $("video"), vg = vcv.getContext("2d");
  const VSTATS = window.LV_VIDEO_STATS = makeVideoStats(() => performance.timeOrigin + performance.now());
  let vws = null, vBackoff = 500, vLast = -1e9, vNext = null, vDecoding = false, vReady = null, vPaused = null;
  // T277: one draw of the live view per animation frame: the newest decoded frame, then the boxes (see makeFrameCoalescer)
  const frames = makeFrameCoalescer((cb) => requestAnimationFrame(cb), ["video", "boxes"]);
  frames.on("video", () => paintVideo());
  frames.on("boxes", () => paintBoxes());
  // T244 (C-86): a page that is hidden or not on Live asks the relay to skip it ({"type":"vpause","on":true}); it was sent every frame
  function sendVpause() {
    const on = document.hidden || view !== "live";
    if (on === vPaused || !vws || vws.readyState !== 1) return;
    vPaused = on;
    try { vws.send(JSON.stringify({ type: "vpause", on })); } catch (e) { /* closing */ }
  }
  document.addEventListener("visibilitychange", sendVpause);
  const videoLive = () => performance.now() - vLast < 2000;
  function connectVideo() {
    if (!linkOk()) return;      // T237
    clearTimeout(vRetryTimer); vRetryTimer = null;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const w = vws = new WebSocket(proto + "//" + location.host + "/ws/video");
    w.binaryType = "arraybuffer";
    w.onopen = () => { if (vws !== w) return; vBackoff = 500; vPaused = null; sendVpause(); };
    w.onmessage = (ev) => {
      if (vws !== w) return;
      if (typeof ev.data === "string") {      // T250: lv-live sends {"type":"tracks"} as text on this socket (T243, C-76)
        let t; try { t = JSON.parse(ev.data); } catch (e) { return; }
        if (t && t.type === "tracks") onTracks(t);
        return;
      }
      const m = parseVideoMessage(ev.data);
      if (!m) return;
      try { w.send('{"type":"vack","seq":' + m.hdr.seq + "}"); } catch (e) { /* closing */ }
      VSTATS.received();
      if (document.hidden || view !== "live") return;      // nothing is painted: the frame is dropped
      const item = { hdr: m.hdr, blob: new Blob([new Uint8Array(ev.data, m.offset)], { type: "image/jpeg" }) };
      if (vDecoding) { if (vNext) VSTATS.skipped(); vNext = item; return; }
      decodeVideo(item);
    };
    w.onerror = () => { if (vws !== w) return; try { w.close(); } catch (e) { /* closed */ } };
    w.onclose = () => {
      if (vws === w) vws = null; else return;
      if (!linkOk()) return;      // T237: the events socket decides; a tap reconnects both
      vRetryTimer = setTimeout(connectVideo, vBackoff * (0.8 + Math.random() * 0.4));
      vBackoff = Math.min(8000, vBackoff * 2);
    };
  }
  async function decodeVideo(item) {
    vDecoding = true;
    try {
      const bm = await createImageBitmap(item.blob);
      if (vReady) { vReady.bm.close(); VSTATS.skipped(); }
      vReady = { bm, hdr: item.hdr };
      frames.want("video");
    } catch (e) { /* a frame that does not decode is skipped */ }
    vDecoding = false;
    if (vNext) { const n = vNext; vNext = null; decodeVideo(n); }
  }
  function paintVideo() {
    const r = vReady;
    vReady = null;
    if (!r) return;
    if (vcv.width !== r.bm.width || vcv.height !== r.bm.height) { vcv.width = r.bm.width; vcv.height = r.bm.height; }
    vg.drawImage(r.bm, 0, 0);
    r.bm.close();
    vLast = performance.now();
    FT = r.hdr.t; FTraw = String(r.hdr.t);
    VSTATS.painted(r.hdr);
    if (vcv.style.visibility !== "visible") { vcv.style.visibility = "visible"; stage.dataset.video = "on"; img.style.visibility = "hidden"; }
    const ar = r.bm.width / r.bm.height;
    if (Math.abs(ar - shownAr) > 0.001) { shownAr = ar; stage.style.setProperty("--ar", ar.toFixed(4)); sizeCanvas(); drawBoxes(); }
    else if (tracksLive()) drawBoxes();      // C-76: the boxes of this frame, with this frame
    $("noframe").classList.add("hidden");
  }
  // C-82: no frame for 3 s: "Camera paused" or "Camera disconnected" over the picture; no camera at all: "No camera yet." and two buttons
  setInterval(() => {
    if (view !== "live" || coverKind) return;
    const age = Math.min(performance.now() - vLast, lastNewAt ? performance.now() - lastNewAt : Infinity);
    const note = pictureNote(S, age, cams ? cams.length : null);
    if (!note) return;
    $v("noframe-text").textContent = note;
    $v("noframe-acts").classList.toggle("hidden", note !== "No camera yet.");
    $("noframe").classList.remove("hidden");
  }, 1000);
  vcv.style.visibility = "hidden";
  setInterval(() => {      // the push stopped (no camera, the socket is down): the polled picture is shown again
    if (!videoLive() && vcv.style.visibility === "visible") { vcv.style.visibility = "hidden"; delete stage.dataset.video; img.style.visibility = ""; }
  }, 500);

  async function frameLoop() {
    for (;;) {
      const t0 = performance.now();
      let ok = false;
      // T232: a fallback only, while no pushed frame arrives (and once at the start, so the image under the pushed picture is a frame)
      if (!document.hidden && view === "live" && (!videoLive() || !lastNewAt) && linkOk()) {      // T237: no poll of a stopped server
        try {
          // L2: ask for a frame newer than the one shown (204 = none); after 3 s without a new one ask without it, in case the server's clock restarted
          // T219: and never while the picture on the page is not a decoded frame (a broken image must get the newest frame, not a 204)
          const after = performance.now() - lastNewAt > 3000 || !showingFrame(img) ? "" : FTraw;
          const r = await fetch(framePollUrl(after, Date.now()), { headers: hdrs(), cache: "no-store" });
          if (r.status === 204) {
            ok = true;
          } else if (r.ok && isNewFrame(r.status)) {
            const url = URL.createObjectURL(await r.blob());
            frameUrls_.add(url);
            // T219: the frame is decoded off screen first: the visible picture changes only to one that decodes (a frame that does not
            // keeps the last good one on the page, and its time is not remembered, so the next poll asks for a frame again)
            try {
              const pre = new Image();
              pre.src = url;
              await pre.decode();
            } catch (e) {
              frameUrls_.failed(url);
              await sleep(500);
              continue;
            }
            FTraw = r.headers.get("X-Frame-T") || "";
            FT = parseFloat(FTraw);
            lastNewAt = performance.now();
            img.onload = () => {
              frameUrls_.loaded(url);
              if (img.naturalWidth && img.naturalHeight) {
                const ar = img.naturalWidth / img.naturalHeight;
                if (Math.abs(ar - shownAr) > 0.001) { shownAr = ar; stage.style.setProperty("--ar", ar.toFixed(4)); sizeCanvas(); drawBoxes(); }
              }
              $("noframe").classList.add("hidden");
            };
            img.onerror = () => frameUrls_.failed(url);
            img.src = url;
            ok = true;
          } else if (r.status === 404) {
            $("noframe").classList.remove("hidden");
          } else if (r.status === 401) {
            signedOut();      // C-77
          }
        } catch (e) { /* network down: the websocket shows it */ }
      }
      const spent = performance.now() - t0;
      await sleep(ok ? Math.max(0, 100 - spent) : 500);       // at most 10 Hz, as fast as the frame loads
    }
  }

  // T192: the server names people (P1, P2, ... by first appearance) and every surface uses that name: a person in the tracker
  // result carries `label`; the tracker's own id is never shown
  function trackName(id) {
    const p = id == null || !S || !S.tracks ? null : (S.tracks.persons || []).find((q) => q.id === id);
    return p && p.label ? p.label : "";
  }
  let dpr = 1;
  // T277: the picture's size is read when it changes (a ResizeObserver), not on every draw: reading clientWidth after the frame's style
  // changes forced a layout per frame (here and in the overlay, which gets the same size through its `rect`)
  let stageW = stage.clientWidth, stageH = stage.clientHeight;
  const stageRO = window.ResizeObserver ? new ResizeObserver(() => {
    stageW = stage.clientWidth; stageH = stage.clientHeight;
    drawBoxes();
    if (how) how.resize();
  }) : null;
  if (stageRO) stageRO.observe(stage);
  const stageSize = () => (stageRO ? [stageW, stageH] : [stage.clientWidth, stage.clientHeight]);
  let boxFont = "";      // the body's font family (read once: getComputedStyle on every draw recalculated the styles)
  function sizeCanvas() {
    dpr = window.devicePixelRatio || 1;
    const [sw, sh] = stageSize(), w = Math.round(sw * dpr), h = Math.round(sh * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  }
  // T277: drawBoxes() asks for the boxes at the next animation frame (any number of calls: one draw); paintBoxes draws them
  function drawBoxes() { frames.want("boxes"); }
  function paintBoxes() {
    if (how && how.isOn()) return;      // the overlay draws the boxes and labels itself (the boxes canvas is hidden)
    sizeCanvas();
    const g = cv.getContext("2d");
    g.clearRect(0, 0, cv.width, cv.height);
    paintZones(g);      // item 9: the saved zones faintly, privacy masks hatched, the shape being drawn
    const tr = currentTracks();      // C-76: the tracker result of the frame on screen
    if (!tr || !tr.w || !tr.persons) return;
    window.LV_BOX_STATS.drawn++;
    const sx = cv.width / tr.w, sy = cv.height / tr.h, u = dpr;
    const byTrack = new Map((((S && S.focus) && S.focus.people) || []).map((f) => [f.track_id, f]));
    if (!boxFont) boxFont = getComputedStyle(document.body).fontFamily;
    g.font = "600 " + 13 * u + "px " + boxFont;
    g.textBaseline = "middle";
    // unselected first so selected boxes are drawn on top
    const ps = [...tr.persons].sort((a, b) => (byTrack.has(a.id) ? 1 : 0) - (byTrack.has(b.id) ? 1 : 0));
    for (const p of ps) {
      const [x1, y1, x2, y2] = p.box, f = byTrack.get(p.id);
      const x = x1 * sx, y = y1 * sy, w = (x2 - x1) * sx, h = (y2 - y1) * sy;
      const col = f ? personColor(f.label) : NONE;
      g.lineWidth = (f ? 3 : 1.5) * u;
      g.strokeStyle = col;
      g.globalAlpha = f ? 1 : 0.7;
      g.strokeRect(x, y, w, h);
      g.globalAlpha = 1;
      const text = f ? f.label : (p.label || "");
      const tw = g.measureText(text).width + 12 * u, th = 20 * u;
      const ty = y - th >= 0 ? y - th : y;
      g.fillStyle = f ? col : "rgba(11,13,16,.75)";
      g.fillRect(x - (f ? 1.5 * u : 0), ty, tw, th);
      g.fillStyle = f ? "#0b0d10" : "#c9d0da";
      g.fillText(text, x + 6 * u, ty + th / 2 + 0.5 * u);
    }
  }
  window.addEventListener("resize", () => { if (view === "live") drawBoxes(); });

  /* ---- T228: "Show how it works" (static/overlay.js): masks, tracks and every decision, on the picture and in a side panel (off by default, remembered) */
  const how = window.LVOverlay ? LVOverlay.create({
    // the overlay of the polled frame on screen (X-Frame-T); T232: on the pushed picture the newest overlay, with its own frame time
    stage, panel: $("how-body"), frameT: () => (videoLive() ? null : FT),
    rect: () => { const [w, h] = stageSize(); return { x: 0, y: 0, w, h }; },      // T277: the cached size (its own read forced a layout per frame)
    send: (m) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); },
    onToggle: (on) => {
      $("how").checked = on; $v("panel-how").classList.toggle("hidden", !on);
      cv.style.visibility = on ? "hidden" : "";      // the overlay draws the boxes and labels itself
      if (!on) drawBoxes();
    },
  }) : null;
  if (how) {
    $v("howbar").classList.remove("hidden");
    $("how").onchange = (e) => how.setOn(e.target.checked);
    how.setOn(LVOverlay.saved(), true);
  }
  // S7: the live picture full screen (the black frame around it goes full screen, so the picture keeps its shape); hidden where unsupported
  const fsBtn = $v("fs"), fsWrap = stage.parentElement;
  if (fullscreenSupported(document)) {
    fsBtn.classList.remove("hidden");
    fsBtn.onclick = () => {
      if (document.fullscreenElement || document.webkitFullscreenElement) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      else { const p = (fsWrap.requestFullscreen || fsWrap.webkitRequestFullscreen).call(fsWrap); if (p && p.catch) p.catch(() => toast("Full screen was refused.")); }
    };
    const onFs = () => { fsBtn.textContent = document.fullscreenElement || document.webkitFullscreenElement ? "Exit full screen" : "Full screen"; setTimeout(() => { sizeCanvas(); drawBoxes(); if (how) how.resize(); }, 50); };
    document.addEventListener("fullscreenchange", onFs); document.addEventListener("webkitfullscreenchange", onFs);
  }

  /* ---- zones and privacy masks (item 9): drawn on the picture while the Zones panel is open; the selection is off then */
  const zoneEd = { on: false, zones: [], draft: [], dirty: false };
  let hatch = null;
  function makeHatch(g) {
    const c = document.createElement("canvas");
    c.width = c.height = 10;
    const h = c.getContext("2d");
    h.strokeStyle = "rgba(201,208,218,.9)"; h.lineWidth = 2;
    h.beginPath(); h.moveTo(0, 10); h.lineTo(10, 0); h.stroke();
    return g.createPattern(c, "repeat");
  }
  function tracePoly(g, px) {
    g.beginPath();
    px.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.closePath();
  }
  function paintZones(g) {
    const zs = zoneEd.zones, d = zoneEd.draft;
    if (!zs.length && !d.length) return;
    const W = cv.width, H = cv.height, u = dpr;
    for (const z of zs) {
      const px = zonePixels(z.points, W, H);
      if (px.length < 3) continue;
      tracePoly(g, px);
      if (z.kind === "ignore") {
        if (!hatch) hatch = makeHatch(g);
        g.globalAlpha = 0.45; g.fillStyle = hatch || "rgba(0,0,0,.4)"; g.fill();
      } else { g.globalAlpha = 0.08; g.fillStyle = ACCENT; g.fill(); }
      g.globalAlpha = zoneEd.on ? 0.9 : 0.35;
      g.strokeStyle = z.kind === "ignore" ? "#c9d0da" : ACCENT; g.lineWidth = 1.5 * u; g.stroke();
      g.fillStyle = g.strokeStyle; g.font = "600 " + 11 * u + "px " + (boxFont || "sans-serif");
      g.fillText(z.name, px[0][0] + 4 * u, px[0][1] + 10 * u);
    }
    if (d.length) {
      const px = zonePixels(d, W, H);
      g.globalAlpha = 1; g.strokeStyle = ACCENT; g.lineWidth = 2 * u;
      g.beginPath(); px.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
      g.fillStyle = ACCENT;
      for (const [x, y] of px) g.fillRect(x - 3 * u, y - 3 * u, 6 * u, 6 * u);
    }
    g.globalAlpha = 1;
  }
  function renderZones() {
    $v("zones-sum").textContent = zoneSummary(zoneEd.zones);
    const ul = $v("zone-list");
    ul.replaceChildren();
    for (const z of zoneEd.zones) {
      const li = el("li", "zone-item " + (z.kind === "ignore" ? "ignore" : "zone"));
      const del = el("button", "btn sm", "Delete");
      del.type = "button"; del.setAttribute("aria-label", "Delete " + z.name);
      del.onclick = () => { zoneEd.zones = zoneEd.zones.filter((x) => x !== z); zoneEd.dirty = true; $v("zone-msg").textContent = "Not saved yet"; renderZones(); drawBoxes(); };
      li.append(el("b", null, z.name), el("span", "muted", z.kind === "ignore" ? "privacy mask" : "zone"), del);
      ul.append(li);
    }
    if (!zoneEd.zones.length) ul.append(el("li", "nothing", "No zones yet"));
  }
  async function loadZones() {
    try {
      const j = await api("/api/zones");
      if (!zoneEd.dirty) { zoneEd.zones = Array.isArray(j.zones) ? j.zones : []; renderZones(); drawBoxes(); }
    } catch (e) { /* an older server: no zones */ }
  }
  function setZoneEdit(on) {
    zoneEd.on = on;
    $v("zone-panel").classList.toggle("hidden", !on);
    $v("zones-btn").setAttribute("aria-expanded", String(on));
    stage.classList.toggle("zoning", on);
    if (!on) zoneEd.draft = [];
    drawBoxes();
  }
  function closeDraft() {
    const pts = zoneCorners(zoneEd.draft), name = $v("zone-name").value;
    const why = zoneProblem(name, pts, zoneEd.zones);
    if (why) { $v("zone-msg").textContent = why; return; }
    zoneEd.zones = [...zoneEd.zones, { name: zoneKey(name), kind: $v("zone-kind").value === "ignore" ? "ignore" : "zone", points: pts }];
    zoneEd.draft = []; zoneEd.dirty = true;
    $v("zone-name").value = "";
    $v("zone-msg").textContent = "Added; Save to keep it";
    renderZones(); drawBoxes();
  }
  $v("zones-btn").onclick = () => setZoneEdit(!zoneEd.on);
  $v("zone-close").onclick = () => setZoneEdit(false);
  $v("zone-done").onclick = closeDraft;
  $v("zone-undo").onclick = () => { zoneEd.draft.pop(); drawBoxes(); };
  $v("zone-save").onclick = async () => {
    try {
      const j = await api("/api/zones", { method: "POST", body: zonesBody(zoneEd.zones) });
      zoneEd.zones = j.zones || []; zoneEd.dirty = false;
      $v("zone-msg").textContent = "Saved";
      renderZones(); drawBoxes();
    } catch (e) { $v("zone-msg").textContent = "Not saved: " + e.message; }
  };
  stage.addEventListener("click", (e) => {
    if (!zoneEd.on) return;
    const r = stage.getBoundingClientRect();
    zoneEd.draft.push(zoneNorm(e.clientX - r.left, e.clientY - r.top, r.width, r.height));
    drawBoxes();
  });
  stage.addEventListener("dblclick", (e) => { if (zoneEd.on) { e.preventDefault(); closeDraft(); } });
  loadZones();

  /* ---- selection: click or drag on the picture */
  (() => {
    let start = null, moved = false;
    const band = $("band");
    const pt = (e) => { const r = stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top, r.width, r.height]; };
    stage.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || zoneEd.on) return;      // item 9: while zones are drawn a click adds a corner
      start = pt(e); moved = false;
      stage.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    stage.addEventListener("pointermove", (e) => {
      if (!start) return;
      const [x, y] = pt(e);
      if (Math.hypot(x - start[0], y - start[1]) > 6) moved = true;
      if (!moved) return;
      band.classList.remove("hidden");
      band.style.left = Math.min(x, start[0]) + "px"; band.style.top = Math.min(y, start[1]) + "px";
      band.style.width = Math.abs(x - start[0]) + "px"; band.style.height = Math.abs(y - start[1]) + "px";
    });
    const finish = async (e, cancel) => {
      if (!start) return;
      const [x, y, w, h] = pt(e), [x0, y0] = start;
      start = null; band.classList.add("hidden");
      if (cancel) return;
      const body = moved ? { box: [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)] } : { x, y };
      try {
        const j = await api("/api/focus/select", { method: "POST", body: { ...body, t: FT, disp_w: w, disp_h: h } });
        toast("Selected " + j.person);
        refreshState();
      } catch (err) { toast("Selection failed: " + err.message); }
    };
    stage.addEventListener("pointerup", (e) => finish(e, false));
    stage.addEventListener("pointercancel", (e) => finish(e, true));
  })();

  async function refreshState() {
    try { onState(await api("/api/state")); } catch (e) { /* next ws state will do */ }
  }

  /* ---------------------------------------------------------------- people, suggestion */
  let peopleSig = "";
  let naming = null;      // item 11: the label whose name is being typed
  function showNameNotice() {
    let seen = false;
    try { seen = localStorage.getItem("lv-name-note") === "1"; localStorage.setItem("lv-name-note", "1"); } catch (e) { /* private mode */ }
    if (!seen) $v("name-note").classList.remove("hidden");
  }
  // the local calendar day "YYYY-MM-DD" (toISOString is the UTC day: a day off in the evening west of UTC or the morning east of it)
  const localDay = (d) => d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
  async function saveName(label, name, by) {
    try {
      // a name needs a consent record (who agreed, today); clearing a name does not
      const consent = name.trim() ? { by: by || "the person", date: localDay(new Date()) } : undefined;
      const j = await api("/api/faces/alias", { method: "POST", body: { ref: label, name: name.trim() || null, consent } });
      toast(j.alias ? label + " is named " + j.alias : "Name removed");
      naming = null; peopleSig = "";
      refreshState();
    } catch (e) { toast("Could not save the name: " + e.message); }
  }
  function nameEditor(label, current) {
    const wrap = el("span", "nameedit");
    const inp = el("input", "namein");
    inp.type = "text"; inp.maxLength = 32; inp.value = current || ""; inp.placeholder = "Name"; inp.id = "name-in";
    inp.setAttribute("aria-label", "Name for " + label);
    const who = el("select", "namein");
    who.setAttribute("aria-label", "Who agreed to the name");
    for (const [v, t] of [["the person", "Agreed by the person"], ["guardian", "Agreed by a guardian"]]) {
      const o = el("option", null, t); o.value = v; who.append(o);
    }
    const ok = el("button", null, "Save"), no = el("button", null, "Cancel");
    ok.type = no.type = "button";
    ok.onclick = () => saveName(label, inp.value, who.value);
    no.onclick = () => { naming = null; peopleSig = ""; renderPeople(); };
    inp.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); saveName(label, inp.value, who.value); } else if (e.key === "Escape") no.onclick(); };
    wrap.append(inp, who, ok, no);
    return wrap;
  }
  function renderPeople() {
    const f = S.focus || { people: [] };
    const fc = (S && S.faces && S.faces.counts) || {};      // T229: label -> stored face samples
    const names = (S && S.faces && S.faces.names) || {};      // item 11: opt-in names of the people in view
    const sig = JSON.stringify([f.people, fc, names, naming]);
    if (sig !== peopleSig) {
      peopleSig = sig;
      const box = $("people");
      box.replaceChildren();
      if (!f.people.length) box.append(el("span", "ph", "No one selected. Click or drag on a person in the picture."));
      for (const p of f.people) {
        const c = el("span", "chip" + (p.lost ? " lost" : ""));
        const sw = el("span", "sw"); sw.style.background = personColor(p.label);
        const b = el("button", null, "Remove");
        b.type = "button";
        b.setAttribute("aria-label", "Remove " + p.label);
        b.onclick = async () => {
          try { await api("/api/focus/remove", { method: "POST", body: { label: p.label } }); refreshState(); }
          catch (e) { toast("Remove failed: " + e.message); }
        };
        const nm = personName(S && S.faces, p.label);
        c.append(sw, el("strong", null, nm ? p.label + " \u00b7 " + nm : p.label));
        if (S && S.faces && naming === p.label) c.append(nameEditor(p.label, nm));
        else if (S && S.faces) {
          const nb = el("button", "name", nm ? "Rename..." : "Name...");
          nb.type = "button"; nb.setAttribute("aria-label", "Give " + p.label + " a name");
          nb.onclick = () => { naming = p.label; peopleSig = ""; showNameNotice(); renderPeople(); const i = document.getElementById("name-in"); if (i) i.focus(); };
          c.append(nb);
        }
        if (fc[p.label]) {      // T229: the face memory has samples of this person
          const fi = el("span", "face", "\u{1F642}");
          fi.title = fc[p.label] + " face samples remembered"; fi.setAttribute("role", "img"); fi.setAttribute("aria-label", "face remembered");
          const fb = el("button", "forget", "Forget face");
          fb.type = "button"; fb.setAttribute("aria-label", "Forget the face of " + p.label);
          fb.onclick = async () => {
            try { await api("/api/faces/forget", { method: "POST", body: { label: p.label } }); toast("Forgot " + p.label); refreshState(); }
            catch (e) { toast("Could not forget: " + e.message); }
          };
          c.append(fi, fb);
        }
        c.append(p.lost ? el("span", "muted", "lost") : "", b);
        box.append(c);
      }
    }
    const sg = f.suggestion;
    $("suggest").classList.toggle("hidden", !sg);
    if (sg) $("suggest-text").textContent = sg.person + " back?" + (trackName(sg.track_id) && trackName(sg.track_id) !== sg.person ? " Now shown as " + trackName(sg.track_id) : "") + (sg.score != null ? " (match " + fmt(sg.score, 2) + ")" : "");
  }
  for (const [id, yes] of [["sug-yes", true], ["sug-no", false]]) {
    $(id).onclick = async () => {
      try { await api("/api/memory/answer", { method: "POST", body: { yes } }); } catch (e) { toast(e.message); }
      refreshState();
    };
  }

  /* ---------------------------------------------------------------- instructions and rules */
  function pushRecent(text) {
    recent = [text, ...recent.filter((x) => x !== text)].slice(0, 6);
    const box = $("recent");
    box.replaceChildren();
    for (const t of recent) {
      const b = el("button", null, t);
      b.type = "button"; b.title = t;
      b.onclick = () => { $("itext").value = t; $("itext").focus(); };
      box.append(b);
    }
  }
  let lastSubmitAt = 0;
  // T220: "Adding: <text>" in the rules table the moment an instruction is sent; it turns into the rule when the instruction event (or a
  // plan_error) arrives, and goes by itself after 20 s (a lost event must not leave it there)
  const pendingRules = new Map();      // text -> the time it was sent
  function pendingShow(text) { pendingRules.set(text, Date.now()); if (S) renderRules(); setTimeout(() => pendingDone(text), 20000); }
  function pendingDone(text) {
    if (!pendingRules.delete(text)) return;
    if (S) renderRules();
  }
  function pendingClear(text) {      // an instruction event or a plan_error of this text: it is no longer pending (the same text sent twice: both)
    const t = (text || "").trim();
    pendingDone(t);
    if (!t) return;
    for (const k of [...pendingRules.keys()]) if (k.toLowerCase() === t.toLowerCase()) pendingDone(k);
  }
  async function submitInstruction(text) {
    const inp = $("itext");
    text = (text || "").trim();
    if (!text) return;
    if (window.LVLog) LVLog.instr("instruction", text);      // T251 (C-31): its length and a hash only
    pushFeed("user", "Sent", text);
    lastSubmitAt = Date.now();
    pendingShow(text);
    try {
      const j = await api("/api/instruct", { method: "POST", body: { text, tz_offset_min: new Date().getTimezoneOffset() } });
      inp.value = "";
      pushRecent(text);
      if (j && j.kind === "question") { pendingDone(text); vstat(V ? V.sentLine("question", text) : "Asking: " + text); }      // C-33: the answer follows
      refreshState();
    } catch (e) { lastSubmitAt = 0; pendingDone(text); toast("Instruction failed: " + e.message); }
  }
  // S2: one-tap examples under the instruction box
  for (const t of EXAMPLES) {
    const b = el("button", null, t);
    b.type = "button";
    b.onclick = () => submitInstruction(t);
    $v("chips").append(b);
  }
  // item 5: "Start from a recipe": the packs of GET /api/recipes, each rule with a tick box and its evidence; "Add selected" applies them
  let recipesLoaded = false;
  function recipePack(r) {
    const box = el("div", "recipe");
    const head = el("div", "recipe-head");
    head.append(el("b", null, r.title || r.id), el("span", "muted", r.blurb || ""));
    box.append(head);
    const ticks = [];
    (r.rules || []).forEach((rule, i) => {
      const lab = el("label", "recipe-rule"), cb = el("input");
      cb.type = "checkbox"; cb.checked = true; ticks.push([i, cb]);
      const txt = el("span", null, rule.instruction || "");
      lab.append(cb, txt, el("span", "muted recipe-ev", rule.evidence ? "Evidence: " + rule.evidence : ""));
      if (rule.why) lab.title = rule.why;
      box.append(lab);
    });
    const add = el("button", "btn sm primary", "Add selected");
    add.type = "button";
    add.onclick = async () => {
      const body = recipeApplyBody(r.id, ticks.filter(([, cb]) => cb.checked).map(([i]) => i), new Date().getTimezoneOffset());
      if (!body) { toast("Tick at least one rule"); return; }
      add.disabled = true;
      try {
        const j = await api("/api/recipes/apply", { method: "POST", body });
        pushFeed("user", "Recipe", (r.title || r.id) + ": " + ((j && j.queued) || body.rules.length) + " rules added");
        $v("recipes").classList.add("hidden");
        $v("recipe-btn").setAttribute("aria-expanded", "false");
        refreshState();
      } catch (e) { toast("Recipe not applied: " + e.message); }
      add.disabled = false;
    };
    box.append(add);
    return box;
  }
  $v("recipe-btn").onclick = async () => {
    const pane = $v("recipes"), btn = $v("recipe-btn");
    const open = pane.classList.toggle("hidden") === false;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (!open || recipesLoaded) return;
    try {
      const j = await api("/api/recipes");
      pane.replaceChildren(...list(j, "recipes").map(recipePack));
      recipesLoaded = true;
    } catch (e) { pane.replaceChildren(el("div", "muted", "Recipes not available: " + e.message)); }
  };
  // L3, S4: a line with an Undo button for 5 s ("Added: ...", "Cleared 3 rules")
  let undoTimer = null;
  function showUndo(text, undo) {
    $v("undo-text").textContent = text;
    const row = $v("undo");
    row.classList.remove("hidden");
    $v("undo-btn").onclick = async () => {
      clearTimeout(undoTimer); row.classList.add("hidden");
      try { await undo(); } catch (e) { toast("Undo failed: " + e.message); }
      refreshState();
    };
    clearTimeout(undoTimer);
    undoTimer = setTimeout(() => row.classList.add("hidden"), 5000);
  }
  function offerUndo(ev) {
    const labels = instructionLabels(ev);
    if (!labels.length || Date.now() - lastSubmitAt > 15000) return;
    lastSubmitAt = 0;
    showUndo(addedText(labels), async () => { for (const label of labels) await api("/api/rules/remove", { method: "POST", body: { label } }); });
  }
  $v("clear-rules").onclick = async () => {      // S4: the rules go at once; Undo puts them back
    const rules = ((S && S.watch) || []).map((w) => ({ label: w.label, scope: w.scope || "everyone" }));
    if (!rules.length) return;
    try { for (const r of rules) await api("/api/rules/remove", { method: "POST", body: { label: r.label } }); }
    catch (e) { toast("Clear failed: " + e.message); }
    refreshState();
    showUndo("Cleared " + rules.length + (rules.length === 1 ? " rule" : " rules"), async () => { for (const r of rules) await api("/api/instruct", { method: "POST", body: { text: reAddText(r) } }); });
  };
  $("ibar").onsubmit = (ev) => {
    ev.preventDefault();
    cancelPreview();
    return submitInstruction($("itext").value);
  };

  /* ---------------------------------------------------------------- voice (T187)
     Hold the mic button: the recording goes over the events socket as a "speech" message (4-byte header length, JSON {type, seq, mime,
     dur_ms}, the audio); the server answers {type:"transcript", seq, text, stt_s} or {type:"transcript", seq, error}. The text sits in the
     instruction box for 2 s (Cancel stops it), then is submitted as typed text is. */
  const V = window.LVSpeech || null;
  let sseq = 0, preview = null;
  const vstat = (t) => { $v("vstat").textContent = t || ""; };
  let sttOk = false;      // T280: the last state said speech recognition is on (the mic stays usable while the socket reconnects)
  let sttOff = false;     // T282: the last state said speech recognition is off (the mic button is hidden, also while the socket reconnects)
  function updateMic() {
    const open = !!ws && ws.readyState === 1;
    if (open && S) sttOk = S.stt !== false;
    if (open && S) sttOff = S.stt === false;
    const off = !V || (open ? !S || S.stt === false : !(sttOk && linkOk()));
    $v("mic").disabled = off;
    $v("mic").hidden = sttOff;      // T282 (Decision 51): the server says speech recognition is off: no push-to-talk button (typed rules still work)
    $v("mic").title = !V ? "Voice is not available" : S && S.stt === false ? "Speech recognition is off on the server" : "Hold to speak";
  }
  let heardAct = null, noAnswer = null;
  function cancelPreview() { if (preview) { preview.cancel(); preview = null; } $v("icancel").hidden = true; heardAct = null; $v("heard").classList.add("hidden"); }
  $v("icancel").onclick = () => { cancelPreview(); $("itext").value = ""; vstat("Cancelled."); };
  /* T244 (C-34): the transcript is labelled by the server: an instruction or a question is sent after 2 s ([Send now] [Cancel]); "unclear"
     waits for [Send anyway]; an instruction that stops or replaces every rule asks [Yes] [No] first. */
  function showHeard(line, goText, noText, go) {
    $v("heard-text").textContent = line;
    $v("heard-go").textContent = goText; $v("heard-no").textContent = noText;
    heardAct = go;
    $v("heard").classList.remove("hidden");
  }
  $v("heard-go").onclick = () => { const go = heardAct; if (preview && preview.now()) return; cancelPreview(); if (go) go(); };
  $v("heard-no").onclick = () => { cancelPreview(); $("itext").value = ""; vstat("Cancelled."); };
  function onTranscript(m) {
    clearTimeout(noAnswer);
    awaitingAnswer = false;
    const t0 = performance.now();      // T277: handled -> on screen (the next animation frame), for the browser check
    if (V && V.legs) V.legs.reply(m);      // T279: the push-to-talk legs (LVSpeech.legs)
    requestAnimationFrame(() => {
      PAGE.transcript(t0, performance.now(), performance.timeOrigin + performance.now());
      if (V && V.legs) V.legs.shown(m.seq);
    });
    if (m.error) { vstat("Voice: " + m.error); return; }
    cancelPreview();
    const plan = V.transcriptPlan(m);
    if (plan.act === "none") { vstat(""); return; }
    $("itext").value = plan.text;
    vstat("");
    const send = () => { $("itext").value = ""; vstat(V.sentLine(plan.kind, plan.text)); submitInstruction(plan.text); };
    if (plan.act === "ask") { showHeard(plan.line, "Send anyway", "Cancel", send); return; }
    if (plan.act === "confirm") { showHeard(plan.line, "Yes", "No", send); return; }
    showHeard(plan.line, "Send now", "Cancel", send);
    preview = V.startPreview(plan.text, () => { preview = null; cancelPreview(); send(); });
  }
  let micHeld = false;      // T235: push-to-talk is recording (the page makes no sound: its voice in the microphone garbles the recording)
  // T279: from the press until the reply the server asks the cameras (other devices on the same link) to drop to their lowest level; only
  // a server that says it takes the message (state.ptt_yield: an older one, or the mock, answers it with an error note)
  if (V && V.talk) V.talk.subscribe((on) => { if (ws && ws.readyState === 1 && S && S.ptt_yield === true) ws.send(JSON.stringify({ type: "ptt", on })); });
  if (V) {
    // T206: a finger held on the button must not open the long-press menu, select text or start the iOS magnifier
    for (const t of ["touchstart", "touchmove"]) $v("mic").addEventListener(t, (e) => { if (e.cancelable) e.preventDefault(); }, { passive: false });
    $v("mic").addEventListener("selectstart", (e) => e.preventDefault());
    new V.PushToTalk({
      button: $v("mic"),
      onState: (s) => { $v("mic").classList.toggle("rec", s === "recording"); $v("mic").textContent = s === "recording" ? "Listening..." : "Hold to talk"; },
      onError: (t) => vstat(t),
      onHold: (on) => { micHeld = on; if (speaker && speaker.hold) speaker.hold(on); },      // T235: no sound from this page while it records
      onAudio: (blob, mime, durMs) => {
        if (!ws || ws.readyState !== 1) {      // T280: the socket is reconnecting: the recording waits for it (page memory, 10 s at most)
          if (!linkOk()) { vstat("Not connected."); return; }      // stopped: nothing reconnects
          cancelPreview();
          kept.keep({ blob, mime, durMs });
          vstat(RECONNECTING);
          return { kept: true };
        }
        cancelPreview();
        return sendSpeech(blob, mime, durMs);
      },
    });
  }
  function sendSpeech(blob, mime, durMs) {
    vstat("Transcribing...");
    const sock = ws, seq = sseq++, buffered = ws.bufferedAmount;      // T279: what was still queued on the socket ahead of the frame
    ws.send(V.speechFrame(seq, mime, durMs, blob));
    awaitingAnswer = true;      // T276
    clearTimeout(noAnswer);      // C-41: the socket may drop before the answer
    noAnswer = setTimeout(() => { awaitingAnswer = false; if ($v("vstat").textContent === "Transcribing...") vstat(V.NO_ANSWER_TEXT || "No answer. Hold to talk again."); }, V.NO_ANSWER_MS || 8000);
    if (V.legs) {      // T279: the upload has left the page when the socket's buffer is empty again (checked every 10 ms, at most 10 s)
      const t0 = performance.now(), drain = setInterval(() => {
        if (sock.bufferedAmount === 0) V.legs.drained(seq);
        if (sock.bufferedAmount === 0 || sock.readyState !== 1 || performance.now() - t0 > 10000) clearInterval(drain);
      }, 10);
    }
    return { buffered, after: sock.bufferedAmount };
  }
  // T280: the kept recording goes out on the next open (sendKept, from ws.onopen); after 10 s it is dropped with the no-answer text
  const RECONNECTING = "Reconnecting...";
  const kept = makeKeptSpeech({ onDrop: () => { if ($v("vstat").textContent === RECONNECTING) vstat(V ? V.NO_ANSWER_TEXT : "No answer. Hold to talk again."); } });
  function sendKept() {
    if (!V || !kept.pending || !ws || ws.readyState !== 1) return;
    const k = kept.take();
    const info = sendSpeech(k.blob, k.mime, k.durMs);
    if (V.legs && V.legs.sentKept) V.legs.sentKept(info);      // T280: the leg's send time is now, not the release's
  }

  const ruleRows = new Map();                 // key -> {tr, status, p}
  function renderRules() {
    const watch = S.watch || [];
    $("rules-n").textContent = watch.length ? "(" + watch.length + ")" : "";
    $v("watching").textContent = watchingSentence(watch);      // S3
    $v("clear-rules").classList.toggle("hidden", !watch.length);
    const body = $("rules"), seen = new Set();
    const winP = (S.windows && S.windows.length && S.windows[S.windows.length - 1].p_yes) || {};
    for (const w of watch) {
      const scope = w.scope || "everyone", key = ruleKey(w.label, scope);
      seen.add(key);
      let row = ruleRows.get(key);
      if (!row) {
        const tr = el("tr"), status = el("span", "pill watching", "watching"), p = el("td", "r num", "-");
        const lab = el("td", null, w.label), conds = el("div", "rconds");      // item 3: holds 15 s, after 2 h absent, 23:00-06:00
        lab.append(conds);
        const tier = el("select", "tiersel");      // item 1: the rule's sensitivity tier (life-safety rules too: the operator decides)
        tier.setAttribute("aria-label", "Sensitivity of rule " + w.label);
        tier.title = "Sensitivity";
        for (const [v, t] of TIER_OPTIONS) { const o = el("option", null, t); o.value = v; tier.append(o); }
        tier.onchange = async () => {
          try { await api("/api/rules/tier", { method: "POST", body: { label: w.label, tier: tier.value } }); refreshState(); }
          catch (e) { toast("Sensitivity not changed: " + e.message); refreshState(); }
        };
        const sc = el("td"), tag = el("span", "tag");
        const dot = el("i"); dot.style.background = scope === "everyone" ? "transparent" : personColor(scope);
        if (scope === "everyone") dot.style.border = "1px solid " + NONE;
        tag.append(dot, document.createTextNode(scope === "everyone" ? "everyone" : scope)); sc.append(tag);
        const q = el("td", "q", w.question || ""); q.title = w.question || "";
        const st = el("td"); st.append(status, tier);
        const rm = el("td", "r"), b = el("button", "btn sm", "Remove");
        b.type = "button"; b.setAttribute("aria-label", "Remove rule " + w.label);
        b.onclick = async () => {
          try { await api("/api/rules/remove", { method: "POST", body: { label: w.label } }); refreshState(); }
          catch (e) { toast("Remove failed: " + e.message); }
        };
        rm.append(b);
        tr.append(lab, q, sc, st, p, rm);
        body.append(tr);
        row = { tr, status, p, conds, tier, badges: "" };
        ruleRows.set(key, row);
      }
      const alerted = Date.now() - (lastAlert.get(key) || 0) < 30000;
      // T251 (T244 left it): a rule whose person is out of view (T242: waiting: true) says so
      const waits = w.waiting === true && scope !== "everyone";
      row.status.className = "pill " + (alerted ? "alerted" : waits ? "waiting" : "watching");
      row.status.textContent = alerted ? "alerted" : waits ? waitingText(scope) : "watching";
      const p = winP[w.label] != null ? winP[w.label] : lastP.get(key);
      row.p.textContent = sureText(p);      // C-87: "84% sure", not "Last p 0.84"
      const badges = condBadges(w), bkey = badges.join("|");
      if (row.badges !== bkey) {
        row.badges = bkey;
        row.conds.replaceChildren(...badges.map((b) => el("span", "cond", b)));
      }
      if (document.activeElement !== row.tier) row.tier.value = tierName(w.tier);
    }
    for (const [key, row] of ruleRows) if (!seen.has(key)) { row.tr.remove(); ruleRows.delete(key); }
    for (const tr of body.querySelectorAll("tr.pending")) tr.remove();      // T220: the instructions still on their way
    for (const text of pendingRules.keys()) {
      const tr = el("tr", "pending"), td = el("td", "ph", "Adding: " + text);
      td.colSpan = 6; tr.append(td); body.append(tr);
    }
    if (!watch.length && !pendingRules.size && !body.querySelector(".nothing-row")) {
      const tr = el("tr", "nothing-row"), td = el("td", "ph", "No rules yet. Send an instruction above.");
      td.colSpan = 6; tr.append(td); body.append(tr);
    } else if (watch.length || pendingRules.size) {
      const n = body.querySelector(".nothing-row"); if (n) n.remove();
    }
    const sr = document.getElementById("side-rules");
    if (sr) {
      sr.replaceChildren();
      sr.classList.toggle("hidden", !watch.length);
      for (const w of watch) {
        const chip = el("span", "rule-chip");
        const scopeTxt = w.scope && w.scope !== "everyone" ? w.scope + ": " : "";
        const rm = el("button", null, "×");
        rm.type = "button"; rm.title = "Remove " + w.label;
        rm.onclick = async () => {
          try { await api("/api/rules/remove", { method: "POST", body: { label: w.label } }); refreshState(); }
          catch (e) { toast("Remove failed: " + e.message); }
        };
        chip.append(el("span", null, scopeTxt + w.label), rm);
        sr.append(chip);
      }
    }
  }

  /* ---------------------------------------------------------------- alerts feed */
  const MAX_ALERTS = 100;
  function normAlert(e) {
    const id = e.id || (e.t + "|" + (e.rule || e.label));
    const rule = e.rule || e.label || "";
    return {
      id, rule, question: e.question || "", scope: e.scope || "everyone", person: e.person || null,
      p: e.p != null ? e.p : e.p_yes, confirmP: e.confirm && e.confirm.p != null ? e.confirm.p : null,
      sentence: e.sentence || null, latency: e.latency_s != null ? e.latency_s : null,
      count: e.count || 1, span: e.t_end != null && e.t_start != null ? Math.max(0, e.t_end - e.t_start) : 0,     // T176: the ongoing event
      wall: e.wall || new Date().toISOString(), t: e.t, thumb: e.thumb || "/api/history/alerts/" + encodeURIComponent(id) + "/thumb.jpg",
      thumbInline: inlineThumb(e),      // L1: the picture that came with the alert
      acked: !!e.acked,
      rating: e.rating && (e.rating.verdict === "true" || e.rating.verdict === "false") ? e.rating.verdict : null,
      suppress: e.suppress && typeof e.suppress === "object" ? e.suppress : null,      // item 2: the false-alarm memory's note
      suppressed: e.type === "alert_suppressed" || e.suppressed === true,
    };
  }
  // One alert acknowledged here: the list, the speech of it, and every other device (the alert_ack event; an older server has no route)
  function ackAlert(a) {
    if (!a || a.acked) return;
    markAcked(a);
    ackSpeech(ackState, a.id, resetSpeech);
    api("/api/alerts/" + encodeURIComponent(a.id) + "/ack", { method: "POST", body: {} }).catch(() => {});
  }
  const ackAllBtn = $v("alerts-ack-all");
  function updateAckAll() { ackAllBtn.classList.toggle("hidden", !alerts.some((x) => !x.acked)); }
  ackAllBtn.onclick = () => { for (const a of alerts.filter((x) => !x.acked)) ackAlert(a); updateAckAll(); };
  $v("alerts-export").onclick = () => {
    if (!alerts.length) { toast("No alerts to export yet."); return; }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["﻿" + alertsCsv(alerts)], { type: "text/csv;charset=utf-8" }));
    a.download = csvFileName(new Date());
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  // A new alert while the tab is in the background: the count in the title, and a desktop notification where it was allowed
  let unread = 0;
  function notifyHidden(a) {
    if (!document.hidden) return;
    unread += 1;
    document.title = unreadTitle(unread);
    if (!("Notification" in window) || Notification.permission !== "granted") return;
    try {
      const n = new Notification(a.rule || "SecondLook Alert", { body: a.sentence || a.person || "", icon: a.thumb || undefined, tag: "lv-" + a.id });
      n.onclick = () => { try { window.focus(); } catch (e) { /* not allowed */ } n.close(); };
    } catch (e) { /* a browser that only shows notifications from a service worker (Android Chrome) */ }
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { unread = 0; document.title = unreadTitle(0); } });
  // Ratings of alerts ("true" | "false") made on this page or announced by the server (alert_feedback), by alert id
  const ratings = new Map();
  let drawerRate = null;
  const ratingOf = (a) => (ratings.has(a.id) ? ratings.get(a.id) : a.rating);
  function refreshRating(id) {
    const n = alertNodes.get(id);
    if (n && n._rate) n._rate._fill();
    if (drawerRate && drawerRate._id === id) drawerRate._fill();
  }
  async function rateAlert(a, verdict, note) {
    const had = ratings.has(a.id), prev = ratings.get(a.id);
    ratings.set(a.id, verdict);
    refreshRating(a.id);
    try {
      await api("/api/alerts/" + encodeURIComponent(a.id) + "/feedback", { method: "POST", body: note ? { verdict, note } : { verdict } });
      if (note) toast("Note saved");
    } catch (e) {
      if (had) ratings.set(a.id, prev); else ratings.delete(a.id);
      refreshRating(a.id);
      toast("Rating not saved: " + e.message);
    }
  }
  // The two rating buttons of an alert (its card and the drawer); "False alarm" opens a short optional note
  function rateBox(a) {
    const box = el("div", "rate");
    box._id = a.id;
    box.onclick = (ev) => ev.stopPropagation();
    box.onkeydown = (ev) => ev.stopPropagation();
    const yes = el("button", "rate-yes", "True alert"), no = el("button", "rate-no", "False alarm"), st = el("span", "rate-st");
    yes.type = "button"; no.type = "button";
    yes.setAttribute("aria-label", "Rate as a true alert: " + a.rule);
    no.setAttribute("aria-label", "Rate as a false alarm: " + a.rule);
    const form = el("form", "rate-note hidden"), inp = el("input"), save = el("button", "btn sm", "Save note");
    inp.type = "text"; inp.maxLength = 200; inp.placeholder = "What was it? (optional)"; inp.setAttribute("aria-label", "Note on the false alarm");
    save.type = "submit";
    form.append(inp, save);
    yes.onclick = () => { form.classList.add("hidden"); rateAlert(a, "true"); };
    no.onclick = () => { form.classList.remove("hidden"); rateAlert(a, "false"); inp.focus(); };
    form.onsubmit = (ev) => { ev.preventDefault(); const t = inp.value.trim(); form.classList.add("hidden"); if (t) rateAlert(a, "false", t); };
    box._fill = () => {
      const r = ratingOf(a);
      st.textContent = ratingText(r);
      yes.setAttribute("aria-pressed", r === "true" ? "true" : "false");
      no.setAttribute("aria-pressed", r === "false" ? "true" : "false");
      box.classList.toggle("rated", r === "true" || r === "false");
    };
    box.append(yes, no, st, form);
    box._fill();
    return box;
  }
  function alertNode(a, fresh) {
    const n = el("div", "alert" + (fresh ? " new" : "") + (a.acked ? " acked" : ""));      // S6: a div (it holds the Ack button); it acts as a button
    n.setAttribute("role", "button"); n.tabIndex = 0;
    n.dataset.id = a.id;
    const im = el("img", "thumb");
    im.loading = "lazy"; im.alt = "";
    if (a.thumbInline) im.src = a.thumbInline;      // L1: shown at once; the stored thumbnail replaces it when its clip is written
    else loadWithRetry(im, a.thumb);      // A5: the clip may still be written when the alert arrives
    const ack = el("button", "ack", a.acked ? "Seen" : "OK");
    ack.type = "button"; ack.setAttribute("aria-label", "Acknowledge alert " + a.rule);
    ack.onclick = (ev) => {
      ev.stopPropagation();
      ackAlert(a);      // T244 (C-84): every device sees it (the alert_ack event)
    };
    ack.onkeydown = (ev) => ev.stopPropagation();
    const mute = el("button", "mute" + (announcer && announcer.muted(a) ? " on" : ""), announcer && announcer.muted(a) ? "Muted" : "Mute 10 min");
    mute.type = "button"; mute.setAttribute("aria-label", "Mute this alert for 10 minutes");
    mute.onclick = (ev) => {      // C-35: one rule and person stays silent for 10 minutes (still listed)
      ev.stopPropagation();
      if (!announcer) return;
      if (announcer.muted(a)) { announcer.unmute(a); mute.textContent = "Mute 10 min"; mute.classList.remove("on"); toast("Sound on again for " + a.rule); }
      else { announcer.mute(a); mute.textContent = "Muted"; mute.classList.add("on"); toast("Muted " + a.rule + " for 10 minutes"); }
    };
    mute.onkeydown = (ev) => ev.stopPropagation();
    const body = el("div", "body"), l1 = el("div", "l1");
    l1.append(el("span", "rule", a.rule));
    l1.append(personTag(a));
    const sent = el("div", "sent", a.sentence || "");
    const meta = el("div", "meta num");
    const conf = el("span", "conf"), lat = el("span"), ago = el("span"), cnt = el("span", "cnt");
    ago.dataset.wall = a.wall;
    meta.append(conf, lat, el("span", null, clock(a.wall)), cnt, ago);
    const rate = rateBox(a);
    const sn = suppressNote(a.suppress);
    body.append(l1, sent, meta);
    if (sn) body.append(el("div", "supnote", sn));      // item 2: tagged, not held back
    body.append(rate);
    n.append(im, body, ack, mute);
    n._parts = { sent, conf, lat, ago, cnt };
    n._rate = rate;
    n._img = im; n._alert = a;
    n.onclick = () => openDrawer(a, n);
    n.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openDrawer(a, n); } };
    fillAlertNode(n, a);
    return n;
  }
  function personTag(a) {
    const t = el("span", "tag");
    const lab = a.person || (a.scope && a.scope !== "everyone" ? a.scope : null);
    if (lab) {
      const d = el("i"); d.style.background = personColor(lab);
      t.append(d, document.createTextNode(lab));
    } else {
      t.append(el("span", "muted", "scene"));
    }
    return t;
  }
  function fillAlertNode(n, a) {
    const c = a.confirmP != null ? a.confirmP : a.p;
    n._parts.conf.textContent = sureText(c);      // C-87: "84% sure"
    n._parts.lat.textContent = a.latency == null ? "" : fmt(a.latency, 1) + " s";
    n._parts.sent.textContent = a.sentence || "";
    n._parts.ago.textContent = ago(a.wall);
    n._parts.cnt.textContent = a.count > 1 ? "x" + a.count + ", " + fmt(a.span, 0) + " s" : "";      // T176: one row per ongoing event
  }
  function updateAlertNode(a) { const n = alertNodes.get(a.id); if (n) fillAlertNode(n, a); }
  function markAcked(a) {
    a.acked = true;
    const n = alertNodes.get(a.id);
    if (n) { n.classList.add("acked"); const b = n.querySelector(".ack"); if (b) b.textContent = "Seen"; }
    updateAckAll();
  }
  function ago(iso) {
    const s = Math.max(0, Math.round((Date.now() - new Date(iso)) / 1000));
    return s < 60 ? s + " s ago" : s < 3600 ? Math.floor(s / 60) + " min ago" : Math.floor(s / 3600) + " h ago";
  }
  setInterval(() => {
    for (const n of document.querySelectorAll("#alerts [data-wall]")) n.textContent = ago(n.dataset.wall);
  }, 1000);

  // C-87: the count does not stop at the list's 100: the server's count of this session when it sends one, else every alert this page saw
  const alertCount = () => (S && Number.isFinite(S.n_alerts) ? S.n_alerts : alertIds.size);
  function countAlerts() { const n = alertCount(); $("alerts-n").textContent = n ? "(" + n + ")" : ""; renderHealth(); }
  function emptyNote() {
    const box = $("alerts"), has = box.querySelector(".nothing");
    if (!alerts.length && !has) box.append(el("div", "nothing", "No alerts yet"));
    if (alerts.length && has) has.remove();
  }
  function addAlert(a, fresh) {
    if (alertNodes.has(a.id)) return false;
    if (fresh || !sessionStart || (Date.parse(a.wall) || 0) >= sessionStart) alertIds.add(a.id);
    alerts.unshift(a);
    const key = ruleKey(a.rule, a.scope);
    lastAlert.set(key, fresh ? Date.now() : Math.max(lastAlert.get(key) || 0, Date.parse(a.wall) || 0));
    const box = $("alerts"), n = alertNode(a, fresh);
    alertNodes.set(a.id, n);
    emptyNote();
    box.insertBefore(n, box.firstChild);
    while (alerts.length > MAX_ALERTS) { const old = alerts.pop(); const on = alertNodes.get(old.id); if (on) on.remove(); alertNodes.delete(old.id); }
    countAlerts();
    updateAckAll();
    if (fresh) {
      const whoTxt = a.scope && a.scope !== "everyone" ? a.scope + ": " : a.person ? a.person + ": " : "";
      pushFeed("alert", "Alert", whoTxt + (a.rule || "Triggered") + (a.sentence ? " — " + a.sentence : ""));
      notifyHidden(a);
    }
    return true;
  }
  // Item 2: alerts the false-alarm memory held back (no sound, no push), newest first; Undo rates one true (it then joins the list)
  const suppressed = [];
  function renderSuppressed() {
    const box = $("alerts-suppressed"), lst = $("suppressed-list");
    if (!box || !lst) return;
    box.classList.toggle("hidden", !suppressed.length);
    $v("suppressed-n").textContent = String(suppressed.length);
    lst.replaceChildren(...suppressed.map((a) => {
      const row = el("div", "suprow");
      const txt = el("span", "suptxt", (a.rule || "Alert") + (a.person ? " - " + a.person : "") + " - " + clock(a.wall));
      const why = el("span", "muted", suppressNote(a.suppress));
      const undo = el("button", "btn sm", "Undo");
      undo.type = "button";
      undo.setAttribute("aria-label", "Undo: rate as a true alert: " + (a.rule || "alert"));
      undo.onclick = async () => { undo.disabled = true; await rateAlert(a, "true"); if (ratings.get(a.id) === "true") restoreSuppressed(a.id); else undo.disabled = false; };
      row.append(txt, why, undo);
      return row;
    }));
  }
  function addSuppressed(a) {
    if (!a || !a.id || alertNodes.has(a.id) || suppressed.some((x) => x.id === a.id)) return;
    if (ratingOf(a) === "true") { addAlert(Object.assign(a, { suppressed: false }), false); return; }
    suppressed.unshift(a);
    while (suppressed.length > MAX_ALERTS) suppressed.pop();
    renderSuppressed();
  }
  function restoreSuppressed(id) {
    const i = suppressed.findIndex((x) => x.id === id);
    if (i < 0) return;
    const a = suppressed.splice(i, 1)[0];
    a.suppressed = false;
    renderSuppressed();
    mergeAlerts([a]);
  }
  function mergeAlerts(list) {                  // history load: add the unseen ones in time order
    const fresh = list.filter((a) => !alertNodes.has(a.id));
    if (!fresh.length) { emptyNote(); countAlerts(); return; }
    const all = [...alerts, ...fresh].sort((a, b) => Date.parse(b.wall) - Date.parse(a.wall)).slice(0, MAX_ALERTS);
    alerts.length = 0; alertNodes.clear();
    const box = $("alerts");
    box.replaceChildren();
    for (const a of fresh) if (!sessionStart || (Date.parse(a.wall) || 0) >= sessionStart) alertIds.add(a.id);
    for (const a of all) {
      alerts.push(a);
      const n = alertNode(a, false);
      alertNodes.set(a.id, n);
      box.append(n);
      const key = ruleKey(a.rule, a.scope);
      lastAlert.set(key, Math.max(lastAlert.get(key) || 0, Date.parse(a.wall) || 0));
    }
    emptyNote(); countAlerts(); updateAckAll();
  }

  /* ---- sound. T244 (C-83): one switch, "Sound", for the chime and the spoken alert (there were Sound, Speak, Voice and Speak on); the
     voice is chosen under Settings; which screen speaks an alert is the server's choice (the alert's speak field, C-32). */
  let actx = null;
  const soundBox = $("sound");
  soundBox.checked = localStorage.getItem("lv-sound") !== "off";
  function audio() {
    if (!actx) { const C = window.AudioContext || window.webkitAudioContext; if (C) { actx = new C(); actx.onstatechange = updateSoundOverlay; } }
    resumeAudio(actx);      // A8: suspended, and iOS's interrupted
    return actx;
  }
  // S5: while this page should make sound and the context is not running, a tap target says so
  const soundTap = $v("sound-tap");
  function updateSoundOverlay() { soundTap.classList.toggle("hidden", !soundOverlayVisible(actx, soundBox.checked && !mutedHere())); reportSound(); }
  // T250 (C-32, T243): {"type":"sound","locked":bool}: Sound off, or no tap yet (the audio context is not running), lets another page speak
  // T251 (C-32): also the voice's own lock (voice_out.js checkLock: sound wanted and no gesture yet; or play() refused, told by onLock)
  function voiceLocked() {
    try { return !!(speaker && speaker.checkLock && speaker.checkLock()); } catch (e) { return false; }      // before the voice is set up
  }
  function reportSound() {
    const locked = !soundBox.checked || !actx || actx.state !== "running" || voiceLocked();
    if (locked === sentLocked || !ws || ws.readyState !== 1) return;
    try { ws.send(JSON.stringify({ type: "sound", locked })); sentLocked = locked; } catch (e) { /* closing: sent after the reconnect */ }
  }
  soundTap.onclick = () => { audio(); if (soundBox.checked && speaker) speaker.setEnabled(true); updateSoundOverlay(); };
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { resumeAudio(actx); updateSoundOverlay(); } });
  setInterval(updateSoundOverlay, 1000);
  // T206: iOS counts a finished touch or a click as the gesture (not pointerdown): the chime context and the voice are unlocked by whichever comes first
  for (const t of ["pointerdown", "touchend", "click"]) document.addEventListener(t, () => { if (soundBox.checked) { audio(); if (speaker) speaker.setEnabled(true); } }, { once: true, passive: true });
  function beep(force) {
    if ((!soundBox.checked && !force) || micHeld) return;      // force: the chime before a spoken alert's sentence
    const c = audio();
    if (!c || c.state !== "running") return;
    lastChimeMs = Date.now();      // L1: the chime starts now (alert_seen sound_ms)
    const t0 = c.currentTime;
    [[880, 0], [1175, 0.13]].forEach(([f, dt]) => {
      const o = c.createOscillator(), g = c.createGain();
      o.type = "sine"; o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, t0 + dt);
      g.gain.exponentialRampToValueAtTime(0.12, t0 + dt + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.16);
      o.connect(g); g.connect(c.destination);
      o.start(t0 + dt); o.stop(t0 + dt + 0.18);
    });
  }

  /* ---- spoken alerts (T187, T208: the server's voice): queued (the newest alert first, at most one waiting), a chime before each */
  // T237: a chime only before an alert's sentence (the announcer knows which sentences are alerts)
  const chimeFirst = (text) => { if (!announcer || !announcer.chimeBefore(text)) return 0; const c = audio(); if (!c || c.state !== "running") return 0; beep(true); return 350; };
  // T208: the server's voice (LVVoice, same say/enabled/setEnabled as the old V.Speaker); the old browser voice when voice_out.js is missing
  // T251 (C-32): a locked sound (no tap yet, play() refused) is reported on /ws/events, and locked:false once sound plays
  const speaker = window.LVVoice ? LVVoice.configure({ audioContext: audio, chime: chimeFirst, onLock: () => reportSound() }) : (V ? new V.Speaker({ enabled: false, chime: chimeFirst }) : null);
  // T237: every sound of this page goes through announce(kind, text, alert, force) (LVSpeech.Announcer: the allow-list, the repeat steps and
  // the mutes, T244: kept across a reload)
  const announceStore = { get: () => { try { return JSON.parse(localStorage.getItem("lv-announce") || "null"); } catch (e) { return null; } },
    set: (o) => { try { localStorage.setItem("lv-announce", JSON.stringify(o)); } catch (e) { /* private mode */ } } };
  const announcer = V && V.Announcer ? new V.Announcer({ say: (t, force) => sayHere(t, force), chime: () => { if (!soundBox.checked || micHeld) return false; beep(); return true; }, store: announceStore }) : null;
  const announce = (kind, text, a, force) => (announcer ? announcer.announce(kind, text, a, force) : false);
  if (window.LVVoice && speaker === LVVoice.instance) LVVoice.bindPicker($v("voice"), speaker, (t) => announce("sample", t)); else $v("voice").hidden = true;
  if (speaker && speaker.available()) speaker.enabled = soundBox.checked;
  soundBox.onchange = () => {      // T237: no test chime (only alerts make sound)
    localStorage.setItem("lv-sound", soundBox.checked ? "on" : "off");
    if (soundBox.checked) audio();
    if (speaker) speaker.setEnabled(soundBox.checked);
    updateSoundOverlay();
    // the desktop notification of an alert in a background tab: asked once, on this click (a browser asks only after a gesture)
    if (soundBox.checked && "Notification" in window && Notification.permission === "default") {
      try { const p = Notification.requestPermission(); if (p && p.catch) p.catch(() => {}); } catch (e) { /* not available here */ }
    }
  };
  // who speaks: the server's speak field of the last alert; an older server: this screen is quiet while a phone camera streams
  const phoneActive = () => phoneCameraActive(S && S.camera, deviceName);
  let lastSpeak = null;
  const speaksHere = (e) => { lastSpeak = e && typeof e.speak === "boolean" ? e.speak : null; return speaksFor(e, phoneActive()); };
  const mutedHere = () => (lastSpeak === null ? phoneActive() : !lastSpeak);
  function showSoundNote(on) {      // "Sound is playing on the phone." while another screen speaks the alerts
    $v("sound-note").textContent = on ? soundNoteText(phoneActive()) : "";
    $v("sound-note").classList.toggle("hidden", !on);
  }
  const ackState = { id: null };      // S6: the alert whose sentence was spoken last
  function sayHere(text, force) {      // T237: called by the announcer only; force: the answer to this page's own question (C-33)
    if (!speaker || !text || (!force && (!speaker.enabled || !soundBox.checked))) return false;
    return speaker.say(text, force);
  }
  function resetSpeech() { if (!speaker) return; speaker.setEnabled(false); if (soundBox.checked) speaker.setEnabled(true); }      // S6: the queue and the sentence being spoken stop
  audio();      // the context is made now (suspended until a tap): its state drives the "Tap to enable sound" line
  updateSoundOverlay();

  /* ---------------------------------------------------------------- detail drawer */
  let drawerOpener = null, frameIdx = 0, frameUrls = [], drawerSeq = 0;
  const drawer = $("drawer"), scrim = $("scrim");
  async function openDrawer(a, opener) {
    const seq = ++drawerSeq;      // a slow answer for an alert opened before must not fill the drawer of the one opened after it
    drawerOpener = opener || null;
    drawerRate = null;
    frameUrls = [];
    $("d-title").textContent = a.rule + (a.person ? " - " + a.person : "");
    const body = $("d-body");
    body.replaceChildren();
    body.append(el("div", "ph", "Loading frames"));
    drawer.classList.add("open"); scrim.classList.add("open");
    drawer.setAttribute("aria-hidden", "false");
    $("d-close").focus();
    let d = null;
    try { d = await api("/api/history/alerts/" + encodeURIComponent(a.id)); } catch (e) { if (seq === drawerSeq) body.replaceChildren(el("div", "ph", "Could not load: " + e.message)); return; }
    if (seq !== drawerSeq) return;
    const n = normAlert(d);
    frameUrls = d.frames || [];
    frameIdx = 0;
    body.replaceChildren();
    if (n.sentence) body.append(el("div", "sentence", n.sentence));
    const kv = el("div", "kv");
    const add = (k, v) => { const c = el("div"); c.append(el("span", "k", k), el("span", "num", v)); kv.append(c); };
    add("Time", dayTime(n.wall));
    add("Person", n.person || (n.scope === "everyone" ? "scene" : n.scope));
    add("Who", n.scope === "everyone" ? "everyone" : n.scope);      // C-87: plain words
    add("Sure (first look)", sureText(n.p));
    add("Sure (checked)", sureText(n.confirmP));
    add("Alert delay", n.latency == null ? "-" : fmt(n.latency, 1) + " s");
    body.append(kv);
    if (n.question) body.append(el("div", "muted", n.question));
    // The evidence card: the animated clip of the 8 stored frames (the stills below are its fallback), the decision in plain rows, the rating
    const evc = el("section", "evidence");
    evc.append(el("h4", null, "Evidence"));
    const stills = el("div", "stills");
    if (frameUrls.length) {
      const clipImg = el("img", "clip");
      clipImg.alt = "Animated clip of the alert window";
      clipImg.onerror = () => { clipImg.remove(); stills.classList.remove("hidden"); stillsBtn.remove(); };
      const stillsBtn = el("button", "btn sm", "Step through frames");
      stillsBtn.type = "button";
      stillsBtn.onclick = () => { stills.classList.toggle("hidden"); };
      stills.classList.add("hidden");
      clipImg.src = "/api/history/alerts/" + encodeURIComponent(n.id) + "/clip.webp";
      evc.append(clipImg, stillsBtn);
    }
    const ekv = el("div", "kv ev-rows");
    for (const [k, v] of evidenceRows(n, d.detail)) { const c = el("div"); c.append(el("span", "k", k), el("span", "num", v)); ekv.append(c); }
    drawerRate = rateBox(n);
    evc.append(ekv, drawerRate);
    body.append(evc);
    if (!frameUrls.length) { body.append(el("div", "ph", "No stored frames for this alert.")); return; }
    const big = el("img", "big"); big.alt = "Alert frame"; big.id = "d-big";
    const film = el("div", "film");
    frameUrls.forEach((u, i) => {
      const b = el("button"); b.type = "button"; b.setAttribute("aria-label", "Frame " + (i + 1));
      const im = el("img"); im.src = u; im.alt = ""; im.loading = "lazy";
      b.append(im); b.onclick = () => showFrame(i);
      film.append(b);
    });
    stills.append(big, film, el("div", "muted num", "8 frames of the window, oldest first. Arrow keys step through them."));
    body.append(stills);
    showFrame(0);
  }
  function showFrame(i) {
    if (!frameUrls.length) return;      // an alert without stored frames: the arrow keys do nothing (the index was NaN)
    frameIdx = (i + frameUrls.length) % frameUrls.length;
    const big = $("d-big"); if (big) big.src = frameUrls[frameIdx];
    document.querySelectorAll("#d-body .film button").forEach((b, k) => b.setAttribute("aria-current", k === frameIdx ? "true" : "false"));
  }
  function closeDrawer() {
    drawer.classList.remove("open"); scrim.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
    if (drawerOpener) { try { drawerOpener.focus(); } catch (e) { /* node gone */ } }
  }
  $("d-close").onclick = closeDrawer;
  scrim.onclick = closeDrawer;
  document.addEventListener("keydown", (e) => {
    if (!drawer.classList.contains("open")) return;
    if (e.key === "Escape") closeDrawer();
    else if (e.key === "ArrowRight") showFrame(frameIdx + 1);
    else if (e.key === "ArrowLeft") showFrame(frameIdx - 1);
  });

  /* ---------------------------------------------------------------- tabs */
  function setView(v) {
    view = v;
    for (const t of document.querySelectorAll(".tab")) t.setAttribute("aria-selected", t.dataset.view === v ? "true" : "false");
    for (const n of ["live", "analytics", "history"]) $("view-" + n).classList.toggle("hidden", n !== v);
    if (v === "analytics") loadAnalytics();
    if (v === "history") loadHistory();
    if (v === "live") drawBoxes();      // T277: drawn at the next animation frame, after the view is laid out
    sendVpause();      // C-86: off the Live tab the picture is not sent to this page
    if (location.hash !== "#" + v) history.replaceState(null, "", location.pathname + location.search + "#" + v);
  }
  for (const t of document.querySelectorAll(".tab")) t.onclick = () => setView(t.dataset.view);

  /* ---------------------------------------------------------------- SVG charts */
  const NS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  function barChart(box, rows, colorOf) {
    box.replaceChildren();
    if (!rows.length) { box.append(el("div", "nothing", "No data in this period")); return; }
    const w = Math.max(320, box.clientWidth), rh = 32, top = 4, lw = 150, right = 48;
    const h = top + rows.length * rh + 4, max = Math.max(...rows.map((r) => r.value), 1);
    const s = svg("svg", { class: "chart", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Bar chart" });
    s.append(svg("line", { class: "axis", x1: lw, x2: lw, y1: 0, y2: h }));
    rows.forEach((r, i) => {
      const y = top + i * rh, bw = Math.max(2, ((w - lw - right) * r.value) / max);
      const g = svg("g");
      g.append(svg("title", {}, r.label + ": " + r.value));
      g.append(svg("text", { x: lw - 8, y: y + rh / 2 + 4, "text-anchor": "end" }, clip(r.label, 20)));
      g.append(svg("rect", { x: lw, y: y + 6, width: bw, height: rh - 12, rx: 3, fill: colorOf(r, i) }));
      g.append(svg("text", { class: "val", x: lw + bw + 8, y: y + rh / 2 + 4 }, String(r.value)));
      s.append(g);
    });
    box.append(s);
  }

  function lineChart(box, pts, bucketMs) {
    box.replaceChildren();
    if (!pts.length || pts.every((p) => p.y === 0)) { box.append(el("div", "nothing", "No alerts in this period")); return; }
    const w = Math.max(320, box.clientWidth), h = 240, l = 40, r = 16, t = 12, b = 28;
    const ymax = niceMax(Math.max(...pts.map((p) => p.y)));
    const x0 = pts[0].x, x1 = pts[pts.length - 1].x || x0 + 1;
    const X = (x) => l + ((x - x0) / Math.max(1, x1 - x0)) * (w - l - r), Y = (y) => t + (1 - y / ymax) * (h - t - b);
    const s = svg("svg", { class: "chart", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Alerts over time" });
    for (let i = 0; i <= 4; i++) {
      const v = (ymax * i) / 4;
      s.append(svg("line", { class: i ? "grid" : "axis", x1: l, x2: w - r, y1: Y(v), y2: Y(v) }));
      s.append(svg("text", { x: l - 8, y: Y(v) + 4, "text-anchor": "end" }, String(Math.round(v * 10) / 10)));
    }
    const ticks = Math.max(2, Math.min(8, Math.floor((w - l - r) / 110)));
    for (let i = 0; i <= ticks; i++) {
      const x = x0 + ((x1 - x0) * i) / ticks, d = new Date(x);
      const lab = bucketMs >= 86400000 ? d.toLocaleDateString([], { month: "short", day: "numeric" })
        : (x1 - x0 > 36 * 3600000 ? d.toLocaleDateString([], { month: "short", day: "numeric" }) + " " : "") + String(d.getHours()).padStart(2, "0") + ":00";
      s.append(svg("text", { x: X(x), y: h - 8, "text-anchor": i === 0 ? "start" : i === ticks ? "end" : "middle" }, lab));
    }
    const line = pts.map((p, i) => (i ? "L" : "M") + X(p.x).toFixed(1) + " " + Y(p.y).toFixed(1)).join(" ");
    s.append(svg("path", { d: line + ` L${X(x1).toFixed(1)} ${Y(0)} L${X(x0).toFixed(1)} ${Y(0)} Z`, fill: ACCENT, "fill-opacity": 0.12 }));
    s.append(svg("path", { d: line, fill: "none", stroke: ACCENT, "stroke-width": 2, "stroke-linejoin": "round" }));
    for (const p of pts) {
      if (!p.y && pts.length > 48) continue;
      const c = svg("circle", { cx: X(p.x), cy: Y(p.y), r: pts.length > 48 ? 2 : 3.5, fill: ACCENT });
      c.append(svg("title", {}, new Date(p.x).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }) + ": " + p.y));
      s.append(c);
    }
    box.append(s);
  }
  function niceMax(v) {
    if (v <= 4) return 4;
    const p = Math.pow(10, Math.floor(Math.log10(v))), f = v / p;
    return (f <= 2 ? 2 : f <= 4 ? 4 : f <= 8 ? 8 : 10) * p;
  }

  /* ---------------------------------------------------------------- analytics tab */
  let days = 7, lastSummary = null, lastSessions = [], anTimer = null;
  for (const b of document.querySelectorAll("#range button")) {
    b.onclick = () => {
      days = Number(b.dataset.days);
      document.querySelectorAll("#range button").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
      loadAnalytics();
    };
  }
  let anSeq = 0;
  async function loadAnalytics() {
    clearTimeout(anTimer);
    // a second call while one is loading (a range click, the tab again, the 3 key) supersedes it: the older answer (maybe another range)
    // is dropped and only the newest call sets the next refresh (two calls each set one: the refreshes doubled)
    const seq = ++anSeq;
    try {
      const [sum, ses] = await Promise.all([api("/api/history/summary?days=" + days), api("/api/history/sessions")]);
      if (seq !== anSeq) return;
      lastSummary = sum; lastSessions = list(ses, "sessions");
      $("an-status").textContent = "Updated " + new Date().toLocaleTimeString([], { hour12: false });
      renderAnalytics();
    } catch (e) { if (seq !== anSeq) return; $("an-status").textContent = "Could not load: " + e.message; }
    clearTimeout(anTimer);
    if (view === "analytics" && linkOk()) anTimer = setTimeout(loadAnalytics, 15000);      // T237
  }
  function renderAnalytics() {
    const s = lastSummary;
    if (!s) return;
    const lat = s.latency || {};
    const n = s.n_events != null ? s.n_events : s.n_alerts != null ? s.n_alerts : list(s.per_rule, "").reduce((a, r) => a + r.count, 0);      // T300: events, not raw alerts
    const kp = $("kpis");
    kp.replaceChildren();
    for (const [k, v, u] of [[s.n_events != null ? "Events" : "Alerts", String(n), ""], ["Sessions", String(s.n_sessions != null ? s.n_sessions : lastSessions.length), ""],
      ["Latency p50", fmt(lat.p50, 1), "s"], ["Latency p95", fmt(lat.p95, 1), "s"]]) {
      const c = el("div", "panel kpi"), val = el("div", "v num", v);
      if (u && v !== "-") val.append(el("small", null, u));
      c.append(el("div", "k", k), val);
      kp.append(c);
    }
    barChart($("ch-rule"), list(s.per_rule, "").map((r) => ({ label: r.rule, value: r.count })), () => ACCENT);
    barChart($("ch-person"), list(s.per_person, "").map((r) => ({ label: r.person, value: r.count })), (r) => personColor(r.label));
    const daily = days > 7, bucket = daily ? 86400000 : 3600000;
    const counts = new Map();
    for (const r of list(s.per_hour, "")) {      // A19: a day starts at the viewer's midnight, an hour at the local hour
      const k = bucketStart(Date.parse(r.hour), daily);
      counts.set(k, (counts.get(k) || 0) + r.count);
    }
    const pts = bucketSeries(Date.now(), days, daily).map((x) => ({ x, y: counts.get(x) || 0 }));
    lineChart($("ch-time"), pts, bucket);
    const tb = $("an-sessions");
    tb.replaceChildren();
    for (const ss of lastSessions) tb.append(sessionRow(ss, true));
    if (!lastSessions.length) { const tr = el("tr"), td = el("td", "ph", "No sessions"); td.colSpan = 5; tr.append(td); tb.append(tr); }
  }
  function sessionRow(ss, wide) {
    const tr = el("tr", "srow");
    tr.tabIndex = 0; tr.dataset.id = ss.id;
    const live = !ss.ended;
    if (wide) {
      const id = el("td"); id.append(el("strong", null, ss.id)); if (live) id.append(" ", el("span", "pill alerted", "live"));
      tr.append(id, el("td", "num", dayTime(ss.started)), el("td", "num", dur(ss.started, ss.ended)), el("td", null, deviceName(ss.device) || "-"),
        el("td", "r num", ss.n_alerts != null ? String(ss.n_alerts) : "-"));
    } else {
      const c = el("td");
      const top = el("div"); top.append(el("strong", null, ss.id)); if (live) top.append(" ", el("span", "pill alerted", "live"));
      c.append(top, el("div", "muted num", dayTime(ss.started) + " - " + dur(ss.started, ss.ended) + (ss.n_alerts != null ? " - " + ss.n_alerts + " alerts" : "")));
      tr.append(c);
    }
    const go = () => { setView("history"); selectSession(ss.id); };
    tr.onclick = wide ? go : () => selectSession(ss.id);
    tr.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tr.onclick(); } };
    return tr;
  }
  let resizeT = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeT);
    resizeT = setTimeout(() => { if (view === "analytics") renderAnalytics(); }, 150);
  });

  /* ---------------------------------------------------------------- person history (T199)
     /api/memory/query (rows of one person and time range, with clip links), /api/memory/people, /api/memory/ask (a question in words;
     the server resolves the times and writes the answer from the rows: "Not observed" when there are none). */
  const clockText = (ms) => new Date(ms).toLocaleTimeString([], { hour12: false });
  async function loadMemory() {
    try {
      const people = (await api("/api/memory/people")).people || [];
      const sel = $("m-person"), keep = sel.value;
      sel.replaceChildren(new Option("Everyone", ""));
      for (const p of people) sel.append(new Option(p.person + " (" + p.n + ")", p.person));
      sel.value = people.some((p) => p.person === keep) ? keep : "";
      await showMemory();
    } catch (e) { $("m-timeline").replaceChildren(el("div", "nothing", "Person history is not available here.")); }
  }
  function memRows(rows, answerEl) {
    const box = $("m-timeline");
    box.replaceChildren();
    $("m-count").textContent = rows.length ? rows.length + " records" : "";
    if (!rows.length) { box.append(el("div", "nothing", "Not observed in this range.")); return; }
    const lo = Math.min(...rows.map((r) => r.start_ms)), hi = Math.max(...rows.map((r) => r.end_ms)), span = Math.max(1, hi - lo);
    const by = new Map();
    for (const r of rows) { if (!by.has(r.person)) by.set(r.person, []); by.get(r.person).push(r); }
    for (const [who, rs] of by) {
      const lane = el("div", "mem-lane"), track = el("div", "mem-track"), items = el("div", "mem-items");
      lane.append(el("h3", null, who + " - " + rs.length));
      for (const r of rs) {
        const seg = el("div", "mem-seg src-" + r.source);
        seg.style.left = (100 * (r.start_ms - lo) / span) + "%";
        seg.style.width = (100 * (r.end_ms - r.start_ms) / span) + "%";
        seg.title = r.text + " " + clockText(r.start_ms) + " - " + clockText(r.end_ms);
        track.append(seg);
        const card = el("button", "mem-item" + (r.clip ? " has-clip" : ""));
        card.type = "button";
        if (r.clip) {
          const im = el("img"); im.src = r.clip.thumb; im.alt = r.text; im.loading = "lazy";
          card.append(im);
          card.onclick = () => openDrawer({ id: r.clip.alert_id, rule: r.text, person: r.person, wall: r.start, thumb: r.clip.thumb }, card);
        } else card.append(el("div", "nothumb", r.source === "caption" ? "caption" : "check"));
        card.append(el("b", null, r.text), el("span", "when", clockText(r.start_ms) + " - " + clockText(r.end_ms)));
        items.append(card);
      }
      lane.append(track, items);
      box.append(lane);
    }
  }
  async function showMemory() {
    const q = new URLSearchParams(), span = Number($("m-range").value);
    if ($("m-person").value) q.set("person", $("m-person").value);
    if (span > 0) q.set("from", String(Date.now() - span * 1000));
    if ($("m-verb").value.trim()) q.set("verb", $("m-verb").value.trim());
    q.set("limit", "300");
    const res = await api("/api/memory/query?" + q.toString());
    memRows(res.rows || []);
  }
  $("m-go").onclick = () => showMemory().catch((e) => toast("History failed: " + e.message));
  $("m-person").onchange = $("m-range").onchange = () => showMemory().catch(() => {});
  function showAnswer(text, observed) {
    const a = $("m-answer");
    a.textContent = text || "";
    a.classList.toggle("empty", observed === false);
  }
  // The visual proof under an answer: the first row's thumbnail, its time and "Show clip" (the alert drawer); hidden without a clip
  function showProof(rows) {
    const box = $v("m-proof"), pr = answerProof(rows);
    box.replaceChildren();
    box.classList.toggle("hidden", !pr);
    if (!pr) return;
    if (pr.thumb) { const im = el("img", "thumb"); im.alt = pr.text || "Recorded frame"; im.loading = "lazy"; loadWithRetry(im, pr.thumb); box.append(im); }
    const info = el("div", "info");
    info.append(el("b", null, pr.text || "Recorded"), el("span", "muted num", (pr.person ? pr.person + " · " : "") + (pr.startMs ? dayTime(pr.startMs) : "-")));
    box.append(info);
    if (pr.alertId) {
      const b = el("button", "btn sm", "Show clip");
      b.type = "button";
      b.onclick = () => openDrawer({ id: pr.alertId, rule: pr.text, person: pr.person, wall: pr.start, thumb: pr.thumb }, b);
      box.append(b);
    }
  }
  // item 10: a counting answer ("how many times ...") shows the count, the times and the alert thumbnails under the answer
  function showCount(res) {
    const v = countView(res);
    if (!v) return false;
    const box = $v("m-proof");
    box.replaceChildren();
    box.classList.remove("hidden");
    const info = el("div", "info count-info");
    info.append(el("b", "count-n", v.head));
    const times = el("span", "muted num count-times", v.times.map((t) => clockText(t)).join(", ") || "no checked moment");
    info.append(times);
    box.append(info);
    for (const u of v.thumbs) {
      const im = el("img", "thumb"); im.alt = "Counted moment"; im.loading = "lazy";
      loadWithRetry(im, u);
      const aid = alertIdOfThumb(u);
      if (aid) { im.classList.add("click"); im.onclick = () => openDrawer({ id: aid, rule: "Counted moment", thumb: u }, im); }
      box.append(im);
    }
    return true;
  }
  let askSeq = 0;
  $("m-ask").onsubmit = async (ev) => {
    ev.preventDefault();
    const text = $("m-q").value.trim();
    if (!text) return;
    const seq = ++askSeq;      // a slow answer to an earlier question must not replace the answer to a later one
    pushFeed("user", "History Ask", text);
    showAnswer("Looking it up...");
    showProof(null);
    try {
      const res = await api("/api/memory/ask", { method: "POST", body: { text, tz_offset_min: -new Date().getTimezoneOffset() } });
      if (seq !== askSeq) return;
      showAnswer(res.answer, res.observed);
      if (!showCount(res)) showProof(res.rows);
      pushFeed("answer", "Assistant", res.answer);
      memRows(res.rows || []);
    } catch (e) { if (seq === askSeq) showAnswer(e.message, false); }
  };

  /* ---------------------------------------------------------------- digest (item 6): GET /api/memory/digest
     The bullets of a range (digest.py); a bullet with an alert opens its drawer, one with a time shows the person history there. */
  let digestKind = "24h", digestSeq = 0;
  async function loadDigest(kind) {
    if (kind) digestKind = kind;
    const since = $("dg-since").value ? new Date($("dg-since").value).getTime() : NaN;
    const r = digestRange(digestKind, Date.now(), since);
    if (!r) { $("dg-note").textContent = "Choose a time in the past."; return; }
    for (const b of document.querySelectorAll("#digest-panel [data-range]")) b.classList.toggle("primary", b.dataset.range === digestKind);
    const q = new URLSearchParams({ from_ms: String(Math.round(r.from)), to_ms: String(Math.round(r.to)), tz_offset_min: String(new Date().getTimezoneOffset()) });
    if ($("dg-summary").checked) q.set("summary", "1");
    const seq = ++digestSeq;      // a slow answer for an earlier range must not replace a later one
    $("dg-note").textContent = "Loading...";
    try {
      const d = await api("/api/memory/digest?" + q.toString());
      if (seq === digestSeq) renderDigest(d);
    } catch (e) {
      if (seq !== digestSeq) return;
      $("dg-note").textContent = "";
      $("dg-text").classList.add("hidden");
      $("dg-list").replaceChildren(el("li", "nothing", "Digest not available: " + e.message));
    }
  }
  function renderDigest(d) {
    const notes = [];
    if (d.capped) notes.push("Showing the last 31 days.");
    if ($("dg-summary").checked && !d.summary) notes.push("Sentences not available; showing the notes.");
    if (d.memory === false) notes.push("Person history is off: alerts only.");
    $("dg-note").textContent = notes.join(" ");
    const t = $("dg-text");
    t.textContent = d.summary || "";
    t.classList.toggle("hidden", !d.summary);
    const ul = $("dg-list");
    ul.replaceChildren();
    for (const b of d.bullets || []) {
      const li = el("li"), tg = digestTarget(b);
      if (!tg) { li.textContent = b.text; ul.append(li); continue; }
      const btn = el("button", "dg-item", b.text);
      btn.type = "button";
      btn.title = tg.kind === "alert" ? "Open the alert" : "Show the person history at " + dayTime(tg.t);
      btn.onclick = () => (tg.kind === "alert"
        ? openDrawer({ id: tg.id, rule: "Alert", wall: tg.t != null ? new Date(tg.t).toISOString() : undefined }, btn)
        : showMemoryAt(tg.t));
      li.append(btn);
      ul.append(li);
    }
    if (!ul.children.length) ul.append(el("li", "nothing", "Nothing recorded in this range."));
  }
  // The person history from 15 min before `t` to an hour after it (the timeline "jumps" there)
  async function showMemoryAt(t) {
    const q = new URLSearchParams({ from: String(t - 900000), to: String(t + 3600000), limit: "300" });
    if ($("m-person").value) q.set("person", $("m-person").value);
    try {
      const res = await api("/api/memory/query?" + q.toString());
      memRows(res.rows || []);
      $("m-count").textContent = "Around " + dayTime(t) + ((res.rows || []).length ? " - " + res.rows.length + " records" : "");
      $("mem-panel").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { toast("At " + dayTime(t) + " (person history is not available here)"); }
  }
  for (const b of document.querySelectorAll("#digest-panel [data-range]")) b.onclick = () => loadDigest(b.dataset.range);
  $("dg-summary").onchange = () => loadDigest();

  /* ---------------------------------------------------------------- history tab */
  let selSession = null;
  /* ---- item 10: the 24 h swimlane timeline (one lane per rule, a mark per alert event, coloured by its rating) and routine checks */
  const SVGNS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs, text) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k of Object.keys(attrs || {})) e.setAttribute(k, String(attrs[k]));
    if (text != null) e.textContent = text;
    return e;
  }
  async function loadTimeline() {
    const box = $v("tl-box"), to = Date.now();
    try { renderTimeline(await api("/api/history/timeline?from_ms=" + (to - 86400000) + "&to_ms=" + to)); }
    catch (e) { box.replaceChildren(el("div", "nothing", "Timeline not available: " + e.message)); }
  }
  function renderTimeline(tl) {
    const box = $v("tl-box"), width = Math.max(320, Math.round(box.clientWidth || 640));
    const lay = timelineLayout(tl, width, 22, Math.min(180, Math.round(width * 0.3)));
    $v("tl-n").textContent = lay.n ? "(" + lay.n + " alerts)" : "";
    if (!lay.lanes.length) { box.replaceChildren(el("div", "nothing", "No alerts in the last 24 hours")); return; }
    const svg = svgEl("svg", { class: "tl-svg", viewBox: "0 0 " + width + " " + lay.height, width, height: lay.height, role: "img",
      "aria-label": "Alerts per rule over the last 24 hours" });
    const axisY = lay.height - 14;
    for (const tk of lay.ticks) {
      svg.append(svgEl("line", { class: "tl-tick", x1: tk.x, x2: tk.x, y1: 2, y2: axisY }));
      svg.append(svgEl("text", { class: "tl-time", x: tk.x, y: lay.height - 3, "text-anchor": "middle" }, clockText(tk.t_ms).slice(0, 5)));
    }
    for (const ln of lay.lanes) {
      const name = ln.rule.length > 26 ? ln.rule.slice(0, 25) + "\u2026" : ln.rule;
      svg.append(svgEl("text", { class: "tl-rule", x: 4, y: ln.y + 13 }, name));
      svg.append(svgEl("line", { class: "tl-lane", x1: lay.x0, x2: lay.x0 + lay.plot, y1: ln.y + 9, y2: ln.y + 9 }));
      for (const m of ln.marks) {
        const r = svgEl("rect", { class: "tl-mark " + m.cls, x: m.x, y: ln.y + 2, width: m.w, height: 14, rx: 2, tabindex: 0 });
        r.append(svgEl("title", {}, ln.rule + " " + clockText(m.t_ms) + (m.count > 1 ? " (" + m.count + " alerts)" : "")));
        r.addEventListener("click", () => openDrawer({ id: m.id, rule: ln.rule }, null));
        svg.append(r);
      }
    }
    box.replaceChildren(svg);
  }
  async function loadRoutines() {
    const ul = $v("rt-list");
    try {
      const rs = (await api("/api/routines")).routines || [];
      ul.replaceChildren();
      if (!rs.length) ul.append(el("li", "nothing", "No routine checks"));
      for (const r of rs) {
        const li = el("li", "rt-item" + (r.state ? " rt-" + r.state : "")), del = el("button", "btn sm", "Delete");
        del.type = "button"; del.setAttribute("aria-label", "Delete the routine " + (r.name || ""));
        del.onclick = async () => {
          try { await api("/api/routines?id=" + encodeURIComponent(r.id), { method: "DELETE" }); loadRoutines(); }
          catch (e) { toast("Could not delete: " + e.message); }
        };
        li.append(el("span", null, routineLine(r)), del);
        ul.append(li);
      }
    } catch (e) { ul.replaceChildren(el("li", "nothing", "Routine checks are not available here.")); }
  }
  $v("rt-form").onsubmit = async (ev) => {
    ev.preventDefault();
    const text = $v("rt-text").value.trim();
    if (!text) return;
    try {
      await api("/api/routines", { method: "POST", body: { text, tz_offset_min: new Date().getTimezoneOffset() } });
      $v("rt-text").value = "";
      loadRoutines();
    } catch (e) { toast("Not added: " + e.message); }
  };
  async function loadHistory() {
    loadTimeline();
    loadRoutines();
    loadMemory();
    loadDigest();
    try {
      lastSessions = list(await api("/api/history/sessions"), "sessions");
      const tb = $("h-sessions");
      tb.replaceChildren();
      for (const ss of lastSessions) tb.append(sessionRow(ss, false));
      if (!lastSessions.length) { const tr = el("tr"), td = el("td", "ph", "No sessions"); tr.append(td); tb.append(tr); }
      if (!selSession || !lastSessions.some((x) => x.id === selSession)) selSession = lastSessions.length ? lastSessions[0].id : null;
      if (selSession) selectSession(selSession);
    } catch (e) { toast("History failed: " + e.message); }
  }
  async function selectSession(id) {
    selSession = id;
    document.querySelectorAll("#h-sessions .srow").forEach((r) => r.classList.toggle("sel", r.dataset.id === id));
    const box = $("h-detail");
    try {
      const d = await api("/api/history/sessions/" + encodeURIComponent(id));
      if (selSession !== id) return;
      box.replaceChildren();
      const h2 = el("h2", null, "Session " + id);
      box.append(h2);
      const als = list(d, "alerts").map(normAlert);
      const st = list(d, "stats");
      const kv = el("div", "kv");
      const add = (k, v) => { const c = el("div"); c.append(el("span", "k", k), el("span", "num", v)); kv.append(c); };
      add("Started", dayTime(d.started));
      add("Ended", d.ended ? dayTime(d.ended) : "running");
      add("Duration", dur(d.started, d.ended));
      add("Device", deviceName(d.device) || "-");
      add("Alerts", String(als.length));
      if (Array.isArray(d.events)) add("Events", String(d.events.length));      // T300
      add("Mean fps", st.length ? fmt(st.reduce((a, x) => a + x.fps_in, 0) / st.length, 1) : "-");
      add("Median RTT", st.length ? fmt(median(st.map((x) => x.rtt_ms)), 0) + " ms" : "-");
      add("Median latency", als.length ? fmt(median(als.map((a) => a.latency)), 1) + " s" : "-");
      box.append(kv);
      const rules = list(d, "rules");
      if (rules.length) {
        const rb = el("div", "kv");
        rb.style.paddingTop = "0";
        for (const r of rules) rb.append(el("span", "pill", r.label + (r.scope && r.scope !== "everyone" ? " (" + r.scope + ")" : "")));
        box.append(rb);
      }
      const cards = el("div", "cards");
      if (!als.length) cards.append(el("div", "nothing", "No alerts in this session"));
      // T300: one card per event ("N times, mm:ss-mm:ss"); a server without events (older) lists the alerts as before
      const evs = Array.isArray(d.events) ? d.events : als.map((a) => ({ id: a.id, rule: a.rule, person: a.person, alert_id: a.id, thumb: a.thumb, count: 1, t_start: a.t, t_end: a.t, wall_start: a.wall, peak_p: a.confirmP != null ? a.confirmP : a.p }));
      for (const e of evs) {
        const a = als.find((x) => x.id === e.alert_id) || normAlert({ id: e.alert_id || e.id, rule: e.rule, person: e.person, p: e.peak_p, wall: e.wall_start, t: e.t_start, thumb: e.thumb || undefined });
        const c = el("button", "card");
        c.type = "button";
        const im = el("img", "thumb"); im.loading = "lazy"; im.alt = ""; if (e.thumb) im.src = e.thumb;
        const t = el("div", "rule", e.rule);
        const m = el("div", "meta muted num", [e.person || "scene", sureText(e.peak_p), clock(e.wall_start)].join(" - "));
        const n = el("div", "meta muted num", eventText(e));
        c.append(im, t, m, n);
        c.onclick = () => openDrawer(a, c);
        cards.append(c);
      }
      box.append(cards);
    } catch (e) { box.replaceChildren(el("div", "nothing", "Could not load session: " + e.message)); }
  }

  /* ---------------------------------------------------------------- start */
  (function initThemeAndMemChips() {
    const sel = $("dash-theme");
    const apply = (v) => {
      if (v === "dark" || v === "light") document.documentElement.dataset.theme = v;
      else delete document.documentElement.dataset.theme;
      if (sel) sel.value = v || "auto";
    };
    let saved = "auto";
    try { saved = localStorage.getItem("lv-theme") || "auto"; } catch (e) {}
    apply(saved);
    if (sel) sel.onchange = () => {
      const v = sel.value || "auto";
      apply(v);
      try { if (v === "auto") localStorage.removeItem("lv-theme"); else localStorage.setItem("lv-theme", v); } catch (e) {}
    };
    const mc = $("m-chips"), mq = $("m-q"), ma = $("m-ask");
    if (mc && mq && ma) mc.addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-q]");
      if (!b) return;
      mq.value = b.dataset.q || b.textContent || "";
      ma.requestSubmit ? ma.requestSubmit() : ma.dispatchEvent(new Event("submit", { cancelable: true }));
    });
  })();
  // Presenter shortcuts: / the instruction box, f full screen, a OK on the newest alert, 1 2 3 the views (see shortcutAction)
  document.addEventListener("keydown", (e) => {
    const act = shortcutAction(e, document.activeElement);
    if (!act || drawer.classList.contains("open")) return;      // the drawer has its own keys (Escape, the arrows)
    if (act === "focus") { e.preventDefault(); $("itext").focus(); }
    else if (act === "fullscreen") { if (!fsBtn.classList.contains("hidden")) { e.preventDefault(); fsBtn.click(); } }
    else if (act === "ack") { const a = alerts.find((x) => !x.acked); if (a) { e.preventDefault(); ackAlert(a); } }
    else { e.preventDefault(); setView(act); }
  });
  emptyNote();
  const first = location.hash.slice(1);
  if (["analytics", "history"].includes(first)) setView(first);
  connect();
  frameLoop();
  connectVideo();      // T232
})();
