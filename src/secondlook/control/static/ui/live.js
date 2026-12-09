// The live sockets through the control proxy. /live/ws/events: state, event, tracks, cameras, transcript, error; it reconnects with
// back-off and reads the proxy's close codes (4401 signed out, 4502 not running, 4429 too many sockets, 4403 / 4404 refused).
// /live/ws/video: only while the live view is open; every frame is acknowledged (vack), a hidden page asks the relay to skip it (vpause).
import { wsUrl } from "./api.js";
import { backoff, closeMeaning, parseVideoMessage, speechHeader } from "./lib/model.js";

/** handlers: {onOpen, onMessage(m), onClose(meaning, reason)}. `shouldRun()` says whether the live service should be up (control state). */
export function eventsSocket({ onOpen, onMessage, onClose, shouldRun }) {
  let ws = null, tries = 0, timer = null, stopped = false, gotState = false;
  function schedule(ms) {
    clearTimeout(timer);
    timer = setTimeout(connect, ms);
  }
  function connect() {
    clearTimeout(timer);
    if (stopped || ws) return;
    if (!shouldRun()) { schedule(5000); return; }
    let w;
    try { w = ws = new WebSocket(wsUrl("events")); } catch (e) { ws = null; schedule(backoff(tries++, Math.random())); return; }
    gotState = false;
    w.onmessage = (ev) => {
      if (ws !== w || typeof ev.data !== "string") return;
      let m;
      try { m = JSON.parse(ev.data); } catch (e) { return; }
      if (m.type === "state" && !gotState) { gotState = true; tries = 0; if (onOpen) onOpen(); }
      onMessage(m);
    };
    w.onclose = (ev) => {
      if (ws !== w) return;
      ws = null;
      const meaning = closeMeaning(ev.code);
      if (onClose) onClose(meaning, ev.reason || "");
      if (stopped || meaning === "signedout" || meaning === "refused") return;
      const n = meaning === "toomany" ? Math.max(tries, 4) : tries;
      tries++;
      schedule(meaning === "notrunning" || meaning === "stopping" ? Math.max(4000, backoff(n, Math.random(), 30000)) : backoff(n, Math.random()));
    };
    w.onerror = () => { try { w.close(); } catch (e) { /* closed */ } };
  }
  const onVisible = () => { if (!document.hidden && !ws && !stopped) { tries = 0; connect(); } };
  document.addEventListener("visibilitychange", onVisible);
  window.addEventListener("online", onVisible);
  connect();
  return {
    send(obj) { if (ws && ws.readyState === 1) { ws.send(typeof obj === "string" || obj instanceof Blob ? obj : JSON.stringify(obj)); return true; } return false; },
    sendSpeech(seq, mime, durMs, blob) {
      if (!ws || ws.readyState !== 1) return false;
      ws.send(new Blob([speechHeader(seq, mime, durMs), blob]));
      return true;
    },
    open: () => !!ws && ws.readyState === 1,
    kick() { tries = 0; if (!ws) connect(); },
    stop() {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("online", onVisible);
      if (ws) { const w = ws; ws = null; try { w.close(1000); } catch (e) { /* closed */ } }
    },
  };
}

/** The pushed live picture. onFrame(ImageBitmap, hdr) gets only the newest decoded frame; onTracks(m) the people boxes;
 * onClose(meaning). setPaused(true) asks the relay to skip this page (vpause) and drops frames on arrival. */
export function videoSocket({ onFrame, onTracks, onClose, cam = 0 }) {
  let ws = null, tries = 0, timer = null, stopped = false, paused = false, sentPause = null, decoding = false, next = null;
  const wantPause = () => paused || document.hidden;
  function sendPause() {
    const on = wantPause();
    if (!ws || ws.readyState !== 1 || on === sentPause) return;
    sentPause = on;
    try { ws.send(JSON.stringify({ type: "vpause", on })); } catch (e) { /* closing */ }
  }
  async function decode(item) {
    decoding = true;
    try { const bm = await createImageBitmap(item.blob); if (!stopped) onFrame(bm, item.hdr); else bm.close(); } catch (e) { /* skipped */ }
    decoding = false;
    if (next) { const n = next; next = null; decode(n); }
  }
  function connect() {
    if (stopped) return;
    const w = ws = new WebSocket(wsUrl(cam > 0 ? `video?cam=${cam}` : "video"));      // a camera slot other than 0: ?cam=<slot>
    w.binaryType = "arraybuffer";
    w.onopen = () => { if (ws === w) { tries = 0; sentPause = null; sendPause(); } };
    w.onmessage = (ev) => {
      if (ws !== w) return;
      if (typeof ev.data === "string") {
        let t; try { t = JSON.parse(ev.data); } catch (e) { return; }
        if (t && t.type === "tracks" && onTracks) onTracks(t);
        return;
      }
      const m = parseVideoMessage(ev.data);
      if (!m) return;
      try { w.send(`{"type":"vack","seq":${m.hdr.seq}}`); } catch (e) { /* closing */ }
      if (wantPause()) return;
      const item = { hdr: m.hdr, blob: new Blob([new Uint8Array(ev.data, m.offset)], { type: "image/jpeg" }) };
      if (decoding) { next = item; return; }
      decode(item);
    };
    w.onerror = () => { try { w.close(); } catch (e) { /* closed */ } };
    w.onclose = (ev) => {
      if (ws !== w) return;
      ws = null;
      const meaning = closeMeaning(ev.code);
      if (onClose) onClose(meaning);
      if (stopped || meaning === "signedout" || meaning === "refused") return;
      timer = setTimeout(connect, backoff(tries++, Math.random(), meaning === "notrunning" ? 30000 : 8000));
    };
  }
  document.addEventListener("visibilitychange", sendPause);
  connect();
  return {
    setPaused(on) { paused = !!on; sendPause(); },
    paused: () => paused,
    stop() {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", sendPause);
      if (ws) { const w = ws; ws = null; try { w.close(1000); } catch (e) { /* closed */ } }
    },
  };
}
