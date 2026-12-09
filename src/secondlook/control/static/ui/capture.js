/* SecondLook camera capture (T244, C-85): the one implementation both live pages use. The phone page (cam.html) and "Use this computer's
   camera" on the dashboard (dash.js) send frames the same way: the <video> is drawn on a canvas, made a JPEG, framed (4-byte big-endian
   header length, JSON {type:"frame", seq, t_capture_ms, t_wall_ms, w, h}, the JPEG) and sent on a /ws/cam socket.
   T232 (moved here from cam.html): 16 frames a second by a Worker's timer (a page's own setInterval drops to once a second in a background
   tab); a frame is sent only while less than FRAME_BUFFERED waits in the socket's buffer: on a slow link frames are dropped, never queued.
   createCamera() is the small camera client of the dashboard: the camera, its socket (hello, ping, standby, the server's stop) and the
   sender. The page's own UI stays in the page.
   T278: bufferedAmount sees only the browser's buffer; a slow link fills the OS and router queues first (seconds of delay). The pages ask
   for an ack of every frame (ack_each: true in the hello; live_server.py then answers {"type":"ack","seq"} as each frame arrives, not
   every ACK_EVERY-th), the page passes them to sender.ack(seq). That gives a round trip per frame
   (send -> ack) and the frames in flight. createLinkControl() steps the rate down the LADDER when the round trip stays over its baseline
   (the minimum over the last 10 s) + 250 ms for 1 s, and up one level after 3 s within baseline + 100 ms; the sender sends only while
   fewer than cap() frames are un-acked, so the queue stays in the page (a frame not sent is dropped), not in the network.
   T318: a tick draws and encodes the <video> only when its frame advanced since the last frame drawn. Rule: while the page is visible and
   requestVideoFrameCallback reported a frame within RVFC_TRUST_MS, a new frame is one it reported since the last draw; otherwise (no
   requestVideoFrameCallback, a hidden page, or no callback for RVFC_TRUST_MS: a video that is not rendered) a new frame is a change of
   video.currentTime, and a video without a numeric currentTime is always new. The ticker and the ladder's rate are unchanged (a tick
   that waits for a frame keeps its budget). The camera's pings carry the round trip of the last pong (rtt_ms), as the phone page's do. */
(function (root) {
  "use strict";
  const FPS = 16, QUALITY = 0.8, FRAME_BUFFERED = 64 * 1024, PING_MS = 2000, RES = [640, 480];
  // T278: [fps, JPEG quality], best first. The models read 4 frames a second (ingest.KEEP_EVERY_S = 0.25) at quality 0.65 or more: the floor.
  const LADDER = [[16, 0.8], [12, 0.8], [8, 0.8], [8, 0.65], [6, 0.65], [4, 0.65]];
  const BASE_WINDOW_MS = 10000, DOWN_OVER_MS = 250, DOWN_FOR_MS = 1000, UP_WITHIN_MS = 100, UP_FOR_MS = 3000;
  // a step up that is undone within PROBE_FAIL_MS doubles the wait before that level is tried again (at most UP_HOLD_MAX_MS): a link that
  // carries 8 fps but not 12 is not pushed into its queue every 4 s
  const PROBE_FAIL_MS = 10000, UP_HOLD_MAX_MS = 30000;
  // frames in flight: ceil(fps x (baseline + INFLIGHT_SLACK_MS)), INFLIGHT_MIN..INFLIGHT_MAX; INFLIGHT_MIN before the first ack. An un-acked
  // frame older than ACK_TIMEOUT_MS frees the cap (a server that does not ack, a lost ack), as the server's viewer credit does.
  const INFLIGHT_MIN = 2, INFLIGHT_MAX = 8, INFLIGHT_SLACK_MS = 100, ACK_TIMEOUT_MS = 2000;
  // a probe (the PROBE_FAIL_MS after a step up) that keeps the round trip over baseline + DOWN_OVER_MS for PROBE_DOWN_FOR_MS is undone
  // then, not after DOWN_FOR_MS: the T278 harness at 1500 kbit/s spent 2-3 s in each failed probe to 6 fps, the tail of the round trip
  const PROBE_DOWN_FOR_MS = 250;
  // T279: while push-to-talk is held and until its reply (this page's own button: LVSpeech.talk; a dashboard on another device: the
  // server's {"type":"yield","on","ms"} on this socket) the sender drops to the ladder's last level with one frame in flight, so the speech
  // frame and its reply wait behind at most one frame (the models still get their 4 a second). The round trips of that time do not move
  // the ladder. A yield ends with its "on": false, or after `ms` (at most YIELD_MAX_MS: the end was lost).
  const YIELD_FPS = LADDER[LADDER.length - 1][0], YIELD_QUALITY = LADDER[LADDER.length - 1][1], YIELD_INFLIGHT = 1, YIELD_MAX_MS = 20000;
  const RVFC_TRUST_MS = 1000;      // T318: requestVideoFrameCallback silent this long: the currentTime rule decides

  // ==== gate helpers
  /* Motion gate (opt-in, gate: true), the same rule as scripts/lv_bridge.py: a still scene sends a heartbeat of GATE_HEARTBEAT_FPS (at least
     2 a second: the confirm stage needs a frame within 0.6 s, confirm.py RING_TOL_S), motion (the share of pixels of a 160x120 grey copy
     that changed by more than GATE_LEVEL grey levels reaches GATE_SHARE) sends at the ladder's rate for GATE_HOLD_MS. GATE_SLACK_MS lets a
     tick that comes a little early still carry the heartbeat, so the gap never grows past 1/2 s plus a tick. */
  const GATE_W = 160, GATE_H = 120, GATE_LEVEL = 12, GATE_SHARE = 0.002, GATE_HOLD_MS = 5000, GATE_HEARTBEAT_FPS = 2, GATE_SLACK_MS = 60;
  function gateGrey(rgba, out) {      // RGBA bytes (BT.601 weights) -> one grey byte per pixel
    const n = out.length;
    for (let i = 0; i < n; i++) { const k = i * 4; out[i] = (rgba[k] * 299 + rgba[k + 1] * 587 + rgba[k + 2] * 114) / 1000; }
    return out;
  }
  function gateShare(a, b) {      // the share of pixels that differ by more than GATE_LEVEL
    const n = Math.min(a.length, b.length);
    if (!n) return 0;
    let c = 0;
    for (let i = 0; i < n; i++) { const d = a[i] - b[i]; if (d > GATE_LEVEL || -d > GATE_LEVEL) c++; }
    return c / n;
  }
  function createGate(o) {      // pure: the times come in (ms). share: gateShare of this frame and the last, null for the first frame
    o = o || {};
    const hb = Math.max(o.heartbeatFps || GATE_HEARTBEAT_FPS, 2), hold = o.holdMs != null ? o.holdMs : GATE_HOLD_MS;
    let lastMotion = -Infinity, lastSent = -Infinity, moving = false;
    return {
      decide(share, t) {      // -> true: this frame may be sent (the ladder and the in-flight cap still apply)
        if (share != null && share >= GATE_SHARE) lastMotion = t;
        moving = t - lastMotion <= hold;
        return moving || t - lastSent >= 1000 / hb - GATE_SLACK_MS;
      },
      // the heartbeat counts from a frame that went out: a frame the gate let through but that was dropped later (no blob, the link
      // behind) does not stretch the gap to the next one (R5 L16: the confirm ring needs a frame within 0.6 s)
      markSent(t) { lastSent = t; },
      get moving() { return moving; },
    };
  }
  // ==== end gate helpers

  function frameHeader(seq, tCapture, w, h, timeOrigin) {
    return { type: "frame", seq: seq, t_capture_ms: tCapture, t_wall_ms: timeOrigin + tCapture, w: w, h: h };
  }
  /* T278: the delay-based rate control (pure: the times come in). o: onStep(info) at each step, maxFps, maxQuality (the page's own
     limits, e.g. cam.html ?fps=). observe(rtt, t) for a frame's round trip; observe(age, t, false) for the oldest un-acked frame (a lower
     bound of its round trip: a stalled link that returns no ack still steps down). -> {observe, cap, reset, level, fps, quality, baseline} */
  function createLinkControl(o) {
    o = o || {};
    const maxFps = o.maxFps || FPS, maxQ = o.maxQuality || QUALITY;
    const holds = LADDER.map(() => UP_FOR_MS);
    let level = 0, base = [], highSince = null, lowSince = null, lastT = null, upAt = null, steps = 0;
    const fpsOf = (l) => Math.min(LADDER[l][0], maxFps), qOf = (l) => Math.min(LADDER[l][1], maxQ);
    function baseline(t) {      // the minimum of the window: `base` holds increasing round trips, the oldest first
      while (base.length && t != null && base[0][0] < t - BASE_WINDOW_MS) base.shift();
      return base.length ? base[0][1] : null;
    }
    function move(d, rtt, b, t) {
      const from = level;
      level = Math.max(0, Math.min(LADDER.length - 1, level + d));
      highSince = lowSince = null;
      if (level === from) return;
      if (d > 0) {      // down: was this level reached by a step up a moment ago (a failed probe)?
        holds[from] = upAt != null && t - upAt < PROBE_FAIL_MS ? Math.min(UP_HOLD_MAX_MS, holds[from] * 2) : UP_FOR_MS;
        upAt = null;
      } else upAt = t;
      steps++;
      if (o.onStep) {
        try { o.onStep({ dir: d > 0 ? "down" : "up", level, fps: fpsOf(level), q: qOf(level), rtt_ms: Math.round(rtt), base_ms: Math.round(b) }); }
        catch (e) { /* the page's handler */ }
      }
    }
    function observe(rtt, t, fromAck) {
      if (!Number.isFinite(rtt) || !Number.isFinite(t)) return level;
      if (lastT != null && t - lastT > DOWN_FOR_MS) highSince = lowSince = null;      // a gap (paused, standby): the clocks start again
      lastT = t;
      const acked = fromAck !== false;
      if (acked) {
        while (base.length && base[base.length - 1][1] >= rtt) base.pop();
        base.push([t, rtt]);
      }
      const b = baseline(t);
      if (b == null) return level;
      if (rtt > b + DOWN_OVER_MS) {
        lowSince = null;
        if (highSince == null) highSince = t;
        const probing = upAt != null && t - upAt < PROBE_FAIL_MS;
        if (t - highSince >= (probing ? PROBE_DOWN_FOR_MS : DOWN_FOR_MS)) move(+1, rtt, b, t);
      } else if (acked) {
        highSince = null;
        if (rtt <= b + UP_WITHIN_MS && level > 0) {
          if (lowSince == null) lowSince = t;
          if (t - lowSince >= holds[level - 1]) move(-1, rtt, b, t);
        } else lowSince = null;
      }
      return level;
    }
    return {
      observe,
      cap(t) {
        const b = baseline(t);
        if (b == null) return INFLIGHT_MIN;
        return Math.max(INFLIGHT_MIN, Math.min(INFLIGHT_MAX, Math.ceil(fpsOf(level) * (b + INFLIGHT_SLACK_MS) / 1000)));
      },
      reset() { base = []; highSince = lowSince = lastT = null; },      // a new socket: a new path, the level stays
      get level() { return level; }, get fps() { return fpsOf(level); }, get quality() { return qOf(level); },
      get steps() { return steps; }, baseline,
    };
  }
  function frameBlob(hdr, jpeg) {
    const head = new TextEncoder().encode(JSON.stringify(hdr));
    const prefix = new Uint8Array(4);
    new DataView(prefix.buffer).setUint32(0, head.length, false);
    return new Blob([prefix, head, jpeg]);
  }
  /* The capture clock: a Worker's timer keeps its rate in a background tab or window. */
  function makeTicker(ms, fn) {
    try {
      const url = URL.createObjectURL(new Blob(["let t = null; onmessage = (e) => { clearInterval(t); if (e.data > 0) t = setInterval(() => postMessage(0), e.data); };"], { type: "text/javascript" }));
      const w = new Worker(url);
      w.onmessage = () => fn();
      w.postMessage(ms);
      return { stop() { w.terminate(); URL.revokeObjectURL(url); } };
    } catch (e) {
      const t = setInterval(fn, ms);
      return { stop() { clearInterval(t); } };
    }
  }
  /* T278 (T251): one client log line per ladder step, with the round trip that caused it (numbers only) */
  function logStep(s) {
    if (root.LVLog && root.LVLog.add) root.LVLog.add("link_step", { dir: s.dir, level: s.level, fps: s.fps, q: s.q, rtt_ms: s.rtt_ms, base_ms: s.base_ms });
  }
  /* o: video, canvas, getWs() -> the socket, ready() -> may a frame go now (running, not paused, not standby), fps, quality (the most the
     ladder may use), gate (true: the motion gate), onGate(still) (the gate's state changed), gateCanvas (for the grey copy), onSent(count), onStep(step), now() (performance.now), timeOrigin.
     -> {grab, ack(seq), start, stop, resetSeq, stats(), link, sent, dropped, capped} */
  function createSender(o) {
    const fps = o.fps || FPS, quality = o.quality || QUALITY, now = o.now || (() => performance.now());
    const ctx = o.canvas.getContext("2d");
    const link = createLinkControl({ maxFps: fps, maxQuality: quality, onStep: (s) => { logStep(s); if (o.onStep) o.onStep(s); } });
    let seq = 0, sent = 0, dropped = 0, capped = 0, busy = false, ticker = null, budget = 1;
    let pending = [];      // T278: [seq, send time] of the frames sent and not acked yet, oldest first
    const rtts = [];      // T278: the last RTT_KEEP [time, round trip ms] (the harness reads them through stats())
    const RTT_KEEP = 1000;
    let yieldUntil = 0, heard = null, yieldedTicks = 0;      // T279
    // opt-in motion gate (o.gate): decided on the frame just drawn; the grey copy is made from that canvas, the camera is not read again
    const gate = o.gate ? createGate() : null;
    let gateCtx = null, gatePrev = null, gateCur = null, gateHave = false, gated = 0, gateStill = false;
    function gateShareOf(cv) {      // null for the first frame
      if (!gateCtx) {
        const sc = o.gateCanvas || (typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(GATE_W, GATE_H) : root.document.createElement("canvas"));
        sc.width = GATE_W; sc.height = GATE_H;
        gateCtx = sc.getContext("2d", { willReadFrequently: true });
        gatePrev = new Uint8Array(GATE_W * GATE_H); gateCur = new Uint8Array(GATE_W * GATE_H);
      }
      gateCtx.drawImage(cv, 0, 0, GATE_W, GATE_H);
      gateGrey(gateCtx.getImageData(0, 0, GATE_W, GATE_H).data, gateCur);
      const share = gateHave ? gateShare(gateCur, gatePrev) : null;
      const t = gatePrev; gatePrev = gateCur; gateCur = t; gateHave = true;
      return share;
    }
    function setStill(v) {
      if (v === gateStill) return;
      gateStill = v;
      if (o.onGate) { try { o.onGate(v); } catch (e) { /* the page's handler */ } }
    }
    // T318: frames reported by requestVideoFrameCallback (count, when the last came), and what the last draw saw; ticks with no new frame
    let vfcFrames = 0, vfcAt = -Infinity, vfcOn = false, drawnFrames = -1, drawnTime = null, stale = 0;
    function watchFrames(video) {
      if (vfcOn || !video || typeof video.requestVideoFrameCallback !== "function") return;
      vfcOn = true;
      const onFrame = () => { vfcFrames++; vfcAt = now(); try { video.requestVideoFrameCallback(onFrame); } catch (e) { vfcOn = false; } };
      try { video.requestVideoFrameCallback(onFrame); } catch (e) { vfcOn = false; }
    }
    function pageHidden() {
      try { return typeof document !== "undefined" && document.visibilityState === "hidden"; } catch (e) { return false; }
    }
    function frameAdvanced(video, t) {
      if (vfcOn && t - vfcAt <= RVFC_TRUST_MS && !pageHidden()) return vfcFrames !== drawnFrames;
      const ct = video.currentTime;
      return !(typeof ct === "number" && Number.isFinite(ct) && ct === drawnTime);
    }
    const talking = o.talking || (() => { const S = root.LVSpeech; return !!(S && S.talk && S.talk.on()); });
    function onSocketMessage(e) {      // T279: the server's yield, read beside the page's own handler
      if (typeof e.data !== "string" || e.data.indexOf('"yield"') < 0) return;
      let m = null; try { m = JSON.parse(e.data); } catch (x) { return; }
      if (!m || m.type !== "yield") return;
      yieldUntil = m.on === true ? now() + Math.min(YIELD_MAX_MS, m.ms > 0 ? m.ms : YIELD_MAX_MS) : 0;
    }
    function yielding(t) { return t < yieldUntil || talking(); }
    function listen(ws) {
      if (ws === heard) return;
      heard = ws;
      try { ws.addEventListener("message", onSocketMessage); } catch (e) { /* a socket without listeners (a test's) */ }
    }
    function grab() {
      const ws = o.getWs(), video = o.video;
      if (ws) listen(ws);
      if (busy || !ws || ws.readyState !== 1 || !video.videoWidth || (o.ready && !o.ready())) return;
      const t = now(), y = yielding(t);
      if (y) yieldedTicks++;
      budget = Math.min(2, budget + (y ? Math.min(link.fps, YIELD_FPS) : link.fps) / fps);      // T278: the ticker runs at `fps`; a lower level sends on some of its ticks
      if (budget < 1) return;
      if (pending.length && t - pending[0][1] > ACK_TIMEOUT_MS) pending = [];      // no ack came: the cap does not freeze the picture
      if (pending.length && !y) link.observe(t - pending[0][1], t, false);
      watchFrames(video);
      if (!frameAdvanced(video, t)) { stale++; return; }      // T318: the same picture as the last frame: nothing to draw or encode
      if (pending.length >= (y ? YIELD_INFLIGHT : link.cap(t))) { capped++; dropped++; return; }      // T278: enough frames in flight: this one is dropped here
      if (ws.bufferedAmount > FRAME_BUFFERED) { dropped++; return; }       // the link is behind: skip this frame
      budget -= 1;
      busy = true;
      const tCapture = t, cv = o.canvas;
      if (cv.width !== video.videoWidth || cv.height !== video.videoHeight) { cv.width = video.videoWidth; cv.height = video.videoHeight; }
      ctx.drawImage(video, 0, 0);
      drawnFrames = vfcFrames; drawnTime = typeof video.currentTime === "number" ? video.currentTime : null;
      if (gate) {
        let go = true;
        try { go = gate.decide(gateShareOf(cv), t); } catch (e) { go = true; }      // no pixels to read: the frame goes out
        setStill(!gate.moving);      // the note follows the scene, not each heartbeat frame
        if (!go) { gated++; budget += 1; busy = false; return; }
      }
      cv.toBlob((blob) => {
        try {
          const w = o.getWs();
          if (!blob || !w || w.readyState !== 1 || w.bufferedAmount > FRAME_BUFFERED) { dropped++; return; }
          const s = seq++;
          w.send(frameBlob(frameHeader(s, tCapture, cv.width, cv.height, o.timeOrigin != null ? o.timeOrigin : performance.timeOrigin), blob));
          if (gate) gate.markSent(tCapture);
          pending.push([s, now()]);
          sent++;
          if (o.onSent) o.onSent(sent);
        } finally { busy = false; }
      }, "image/jpeg", y ? Math.min(link.quality, YIELD_QUALITY) : link.quality);
    }
    /* T278: the server's {"type":"ack","seq"}: that frame and every earlier one arrived (one socket, in order) */
    function ack(s, t) {
      if (!Number.isInteger(s) || s >= seq) return;
      t = t == null ? now() : t;
      while (pending.length && pending[0][0] <= s) {
        const p = pending.shift();
        if (p[0] !== s) continue;
        const r = t - p[1];
        rtts.push([Math.round(t), Math.round(r)]);
        if (rtts.length > RTT_KEEP) rtts.shift();
        if (!yielding(t)) link.observe(r, t);      // T279: a yield's empty link would step the ladder up
      }
    }
    return {
      grab, ack, link,
      start() { if (ticker) ticker.stop(); ticker = makeTicker(1000 / fps, grab); },
      stop() { if (ticker) { ticker.stop(); ticker = null; } },
      resetSeq() { seq = 0; pending = []; link.reset(); },
      stats() {
        const t = now(), b = link.baseline(t);
        return { level: link.level, fps: link.fps, quality: link.quality, cap: link.cap(t), base_ms: b == null ? null : Math.round(b),
                 inflight: pending.length, steps: link.steps, sent, dropped, capped, rtts: rtts.slice(), yielding: yielding(t), yielded_ticks: yieldedTicks,
                 stale, gated, still: gateStill };
      },
      yielding: () => yielding(now()),
      get sent() { return sent; }, get dropped() { return dropped; }, get capped() { return capped; }, get stale() { return stale; }, get gated() { return gated; },
    };
  }

  /* T244 (C-85): the dashboard's own camera. o: video, canvas, device (the name for the camera tile), onState(state, text), wsUrl.
     States: "starting", "live", "standby", "offline", "stopped" (text says why), "blocked" (the camera was refused). start() asks for the
     camera (the browser's permission), stop() ends everything. A lost socket is tried again (LVSpeech.LinkGuard's delays when loaded). */
  function createCamera(o) {
    const S = root.LVSpeech || null;
    const say = (state, text) => { try { o.onState(state, text || ""); } catch (e) { /* the page's handler */ } };
    let stream = null, ws = null, on = false, standby = false, pingT = null, retryT = null, lastHeard = 0, gen = 0;
    let rtt = null;      // T318: the round trip of the last pong (ms), sent with the next ping (the server's clock offset uses rtt/2)
    const guard = S && S.LinkGuard ? new S.LinkGuard({}) : null;
    const url = o.wsUrl || ((location.protocol === "https:" ? "wss" : "ws") + "://" + location.host + "/ws/cam");
    const sender = createSender({ video: o.video, canvas: o.canvas, getWs: () => ws, ready: () => on && !standby, gate: o.gate === true, onGate: o.onGate });
    function send(m) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); }
    function ping() { send({ type: "ping", t_ms: performance.now(), rtt_ms: rtt }); }      // T318: the phone page's ping (cam.html)
    function connect() {
      clearTimeout(retryT);
      if (!on) return;
      const w = ws = new WebSocket(url);
      w.binaryType = "arraybuffer";
      w.onopen = () => {
        sender.resetSeq(); lastHeard = performance.now();
        send({ type: "hello", device: o.device || "This computer", w: o.video.videoWidth, h: o.video.videoHeight, ack_each: true });      // T278
        send({ type: "sound", locked: true });      // T250 (C-32, T243): this socket plays no alerts, so the dashboard around it speaks
        ping();
      };
      w.onmessage = (e) => {
        lastHeard = performance.now();
        if (typeof e.data !== "string") return;
        let m = null; try { m = JSON.parse(e.data); } catch (x) { return; }
        if (m.type === "ack") { sender.ack(m.seq); return; }      // T278: the frame round trip and the frames in flight
        if (m.type === "pong" && Number.isFinite(m.t_ms)) rtt = performance.now() - m.t_ms;      // T318
        if (m.type === "pong" || m.type === "status") { if (guard) guard.ok(); if (!standby) say("live", "Live"); }
        else if (m.type === "standby") { standby = true; say("standby", "Another camera is in use."); }
        else if (m.type === "active") { standby = false; sender.resetSeq(); say("live", "Live"); }
        else if (m.type === "stopping") stop("stopped", S ? S.STOPPED_TEXT + "." : "Stopped.");
      };
      w.onclose = (e) => {
        if (ws === w) ws = null;
        if (!on) return;
        if (e.code === 4000) { stop("stopped", "Another camera took over."); return; }
        if (e.code === 4401) { stop("stopped", "Signed out."); return; }
        if (e.code === 4503) { stop("stopped", S ? S.STOPPED_TEXT + "." : "Stopped."); return; }
        if (guard && guard.failed()) { stop("stopped", S.UNREACHABLE_TEXT + "."); return; }
        const wait = guard ? guard.nextDelay() : 8000;
        say("offline", S ? S.offlineText(wait) : "No connection.");
        retryT = setTimeout(connect, wait);
      };
      w.onerror = () => {};
    }
    async function start() {
      if (on) return true;
      const mine = ++gen;      // a stop() while the permission prompt is open cancels this start
      say("starting", "Starting the camera");
      try {
        const got = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: RES[0] }, height: { ideal: RES[1] } }, audio: false });
        if (mine !== gen) { got.getTracks().forEach((t) => t.stop()); return false; }
        stream = got;
      } catch (e) {
        if (mine !== gen) return false;
        say("blocked", e && e.name === "NotAllowedError" ? "The camera was not allowed. Allow it in the address bar, then try again." : "The camera could not start" + (e && e.name ? " (" + e.name + ")" : "") + ".");
        return false;
      }
      stream.getVideoTracks().forEach((t) => { t.onended = () => { if (on) stop("stopped", "The camera stopped."); }; });
      o.video.srcObject = stream;
      try { await o.video.play(); } catch (e) { /* muted autoplay */ }
      on = true; standby = false;
      if (guard) guard.resume();
      sender.start();
      clearInterval(pingT);
      pingT = setInterval(() => {
        if (ws && ws.readyState === 1 && performance.now() - lastHeard > 3 * PING_MS) { try { ws.close(); } catch (e) { /* gone */ } return; }
        ping();
      }, PING_MS);
      connect();
      return true;
    }
    function stop(state, text) {
      gen++;
      on = false; standby = false;
      sender.stop(); clearInterval(pingT); clearTimeout(retryT);
      if (ws) { const w = ws; ws = null; w.onclose = null; try { w.close(); } catch (e) { /* gone */ } }
      if (stream) stream.getTracks().forEach((t) => { t.onended = null; t.stop(); });
      stream = null; o.video.srcObject = null;
      say(state || "stopped", text || "");
    }
    return { start, stop: () => stop("stopped", ""), use: () => send({ type: "use" }), get on() { return on; }, get sender() { return sender; } };
  }

  root.LVCapture = { FPS, QUALITY, FRAME_BUFFERED, RES, LADDER, INFLIGHT_MIN, INFLIGHT_MAX, ACK_TIMEOUT_MS, YIELD_FPS, YIELD_QUALITY, YIELD_INFLIGHT,
                     YIELD_MAX_MS, RVFC_TRUST_MS, GATE_LEVEL, GATE_SHARE, GATE_HOLD_MS, GATE_HEARTBEAT_FPS, gateGrey, gateShare, createGate, frameHeader, frameBlob, makeTicker, createLinkControl, createSender, createCamera };
})(typeof window !== "undefined" ? window : globalThis);
