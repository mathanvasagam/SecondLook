"""T318: phone-page timing. Pings carry the page's round trip (capture.js), a frame is captured only when the video frame advanced,
frame times keep the capture spacing through a delay spike while the clock offset is valid, frame times are rounded once (no floor/float
mismatch), one shrink per stored frame. Ported from the F14 verification record (logs/audit_verify/F14/test_f14.py, test_f14_recheck.py);
the tests marked "defect" fail on the code before T318. capture.js runs in node."""
import json
import math
import pathlib
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from secondlook.watch import ingest as I

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
CAPTURE = (STATIC / "capture.js").read_text()
CAM = (STATIC / "cam.html").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
JPEG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
TRUE_OFF_MS = 10000.0      # server clock = phone clock + 10 s
MAX_RTT_MS = getattr(I, "MAX_RTT_MS", 6000.0)      # the module's bound (the code before T318 has none: the tests still collect there)


def run_js(body: str):
    js = CAPTURE.replace('(typeof window !== "undefined" ? window : globalThis)', "(globalThis)") + "\n" + body
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));const AF=Object.getPrototypeOf(async function(){}).constructor;"
            "new AF(j.js)().then(r=>console.log(JSON.stringify(r===undefined?null:r))).catch(e=>{console.error(e);process.exit(1)});")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ------------------------------------------------------------------------------------------------ 1. rtt_ms in the pings
CAMERA_HARNESS = """
  const sends = []; let intervalCb = null; let sockets = [];
  globalThis.setInterval = (cb, ms) => { intervalCb = cb; return 1; };
  globalThis.clearInterval = () => {}; globalThis.setTimeout = () => 1; globalThis.clearTimeout = () => {};
  globalThis.location = { protocol: "http:", host: "x" };
  class WS { constructor(u) { this.readyState = 1; this.bufferedAmount = 0; sockets.push(this); }
             send(m) { if (typeof m === "string") sends.push(JSON.parse(m)); } addEventListener() {} close() {} }
  globalThis.WebSocket = WS;
  Object.defineProperty(globalThis, "navigator", { value: { mediaDevices: { getUserMedia: async () => ({ getVideoTracks: () => [], getTracks: () => [] }) } }, configurable: true });
  const video = { videoWidth: 640, videoHeight: 480, play: async () => {}, srcObject: null };
  const canvas = { width: 0, height: 0, getContext: () => ({ drawImage() {} }), toBlob: () => {} };
  const cam = globalThis.LVCapture.createCamera({ video, canvas, onState: () => {} });
  await cam.start();
  const w = sockets[sockets.length - 1];
  w.onopen();
  const first = sends.filter((m) => m.type === "ping")[0];
  w.onmessage({ data: JSON.stringify({ type: "pong", t_ms: first.t_ms, server_ms: 0 }) });
  intervalCb();
  cam.stop();
  return sends.filter((m) => m.type === "ping");
"""


@needs_node
def test_defect_c1_capture_js_ping_after_pong_carries_rtt_ms():
    pings = run_js(CAMERA_HARNESS)
    assert len(pings) >= 2
    assert "rtt_ms" in pings[0] and pings[0]["rtt_ms"] is None, pings      # no pong yet: null, the server keeps rtt 0
    assert isinstance(pings[1]["rtt_ms"], (int, float)) and pings[1]["rtt_ms"] >= 0, pings


def test_c1_both_pages_send_the_same_ping():
    assert 'type: "ping", t_ms: performance.now(), rtt_ms: rtt' in CAM
    assert 'type: "ping", t_ms: performance.now(), rtt_ms: rtt' in CAPTURE


def test_c1_server_offset_uses_rtt_half():
    # one-way 150 ms both ways (RTT 300 ms): a ping sent at phone 1000 ms arrives at server 11.15 s; the true offset is +10000 ms
    s = I.PushSource(now=lambda: 0.0, audio=False)
    assert abs(s.ping(1000.0, 300.0, recv_s=11.15) - TRUE_OFF_MS) < 1e-6
    assert s.rtt_ms == 300.0
    # recheck route (push): a frame captured at phone 2000 ms, received 150 ms later, lands at its capture time on the server clock
    s.push(0, 2000.0, JPEG, recv_s=(2000.0 + TRUE_OFF_MS + 150.0) / 1000.0)
    assert abs(s.last_push_t - (2000.0 + TRUE_OFF_MS) / 1000.0) < 0.001


def test_c1_old_page_without_rtt_keeps_rtt_zero():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    off = s.ping(1000.0, None, recv_s=11.15)
    assert s.rtt_ms is None and abs(off - 11150.0 + 1000.0) < 1e-6      # offset = receive - send: rtt 0, as before T318
    assert s.stats()["rtt_ms"] is None


def _rtt_kept_after(bad):
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 200.0, recv_s=0.1)
    off = s.ping(1000.0, bad, recv_s=1.1)
    return s, off


@pytest.mark.parametrize("bad", [-5.0, math.nan])
def test_c1_negative_or_nan_rtt_is_ignored(bad):      # ignored before T318 too
    s, off = _rtt_kept_after(bad)
    assert s.rtt_ms == 200.0 and math.isfinite(off) and abs(s.offset_ms) < 1e-6


@pytest.mark.parametrize("bad", [1e9, MAX_RTT_MS + 1.0, math.inf, True])
def test_defect_c1_absurd_rtt_is_ignored(bad):
    s, off = _rtt_kept_after(bad)
    assert s.rtt_ms == 200.0, s.rtt_ms      # the last usable round trip stays
    assert math.isfinite(off)
    assert abs(s.offset_ms - 0.0) < 1e-6


def test_c1_rtt_bound_is_inclusive():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, MAX_RTT_MS, recv_s=0.0)
    assert s.rtt_ms == MAX_RTT_MS
    s.ping(0.0, 0, recv_s=0.0)
    assert s.rtt_ms == 0.0


# ------------------------------------------------------------------------------------------------ 2. capture only a new video frame
SENDER = """
  const C = globalThis.LVCapture; let t = 1000, draws = 0, blobs = 0;
  const ws = { readyState: 1, bufferedAmount: 0, send: () => {}, addEventListener() {} };
  const canvas = { width: 0, height: 0, getContext: () => ({ drawImage() { draws++; } }),
                   toBlob: (cb) => { blobs++; cb(new Blob([new Uint8Array([255, 216])])); } };
"""


@needs_node
def test_defect_c2_stalled_video_current_time_is_not_reencoded():
    out = run_js(SENDER + """
      const video = { videoWidth: 640, videoHeight: 480, currentTime: 5.0 };   // a stalled webcam: same frame
      const s = C.createSender({ video, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      for (let i = 0; i < 10; i++) { s.grab(); s.ack(i, t + 10); t += 62.5; }
      const first = { draws, blobs, sent: s.sent, stale: s.stale };
      video.currentTime = 5.1;      // the video moved on: one more frame
      s.grab();
      return { first, draws, blobs, sent: s.sent, stale: s.stats().stale };
    """)
    assert out["first"] == {"draws": 1, "blobs": 1, "sent": 1, "stale": 9}, out
    assert out["draws"] == 2 and out["sent"] == 2, out


@needs_node
def test_defect_c2_request_video_frame_callback_drives_capture():
    out = run_js(SENDER + """
      let cbs = [];
      const video = { videoWidth: 640, videoHeight: 480, currentTime: 0,
                      requestVideoFrameCallback(cb) { cbs.push(cb); return cbs.length; } };
      const fire = () => { const c = cbs; cbs = []; c.forEach((f) => f(t, {})); };
      const s = C.createSender({ video, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      // the first tick registers the callback; until one comes the currentTime rule decides (a frame)
      s.grab(); s.ack(s.sent - 1, t + 5); t += 62.5;
      const log = [];
      // 12 ticks; a video frame every 3rd tick; currentTime moves on every tick (a live stream's clock), so only the callback tells
      for (let i = 0; i < 12; i++) { if (i % 3 === 0) fire(); video.currentTime += 0.0625; s.grab(); s.ack(s.sent - 1, t + 5); log.push(draws); t += 62.5; }
      return { draws, sent: s.sent, stale: s.stale, log, registered: cbs.length };
    """)
    assert out["draws"] == 5 and out["sent"] == 5 and out["stale"] == 8, out
    assert out["log"] == [2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5], out
    assert out["registered"] == 1, out      # one callback waiting at a time


@needs_node
def test_c2_silent_callback_or_hidden_page_falls_back_to_current_time():
    out = run_js(SENDER + """
      let cbs = [];
      const video = { videoWidth: 640, videoHeight: 480, currentTime: 0,
                      requestVideoFrameCallback(cb) { cbs.push(cb); return 1; } };
      const s = C.createSender({ video, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      const tick = () => { video.currentTime += 0.0625; s.grab(); s.ack(s.sent - 1, t + 5); t += 62.5; };
      // a video that is never rendered: the callback never comes, currentTime moves: every tick is a frame (no stall)
      for (let i = 0; i < 4; i++) tick();
      const never = draws;
      // the callback comes, then stops for longer than RVFC_TRUST_MS (the tab is throttled): currentTime decides again
      const c = cbs; cbs = []; c.forEach((f) => f(t, {}));
      tick(); tick(); tick();
      const trusted = draws - never;
      t += C.RVFC_TRUST_MS + 1;
      tick(); tick();
      const afterSilence = draws - never - trusted;
      // a hidden page: currentTime decides even though a callback just came
      const c2 = cbs; cbs = []; c2.forEach((f) => f(t, {}));
      globalThis.document = { visibilityState: "hidden" };
      tick(); tick();
      const hidden = draws - never - trusted - afterSilence;
      return { never, trusted, afterSilence, hidden };
    """)
    assert out == {"never": 4, "trusted": 1, "afterSilence": 2, "hidden": 2}, out


@needs_node
def test_c2_video_without_frame_information_and_frame_rate_cap_unchanged():
    # the older test harnesses' video (no currentTime, no callback) and a 30 fps camera both send a frame on every tick: the 16 fps
    # ticker and the ladder still cap the rate
    out = run_js(SENDER + """
      const s = C.createSender({ video: { videoWidth: 640, videoHeight: 480 }, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      for (let i = 0; i < 16; i++) { s.grab(); s.ack(s.sent - 1, t + 5); t += 62.5; }
      const plain = s.sent;
      const v = { videoWidth: 640, videoHeight: 480, currentTime: 0 };
      const s2 = C.createSender({ video: v, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      for (let i = 0; i < 16; i++) { v.currentTime += 1 / 30 * 2; s2.grab(); s2.ack(s2.sent - 1, t + 5); t += 62.5; }
      return { plain, fast: s2.sent, stale: s2.stale === undefined ? 0 : s2.stale, fps: C.FPS };
    """)
    assert out == {"plain": 16, "fast": 16, "stale": 0, "fps": 16}, out      # the same before T318 (no `stale` there)


@needs_node
def test_c2_a_tick_waiting_for_a_frame_keeps_the_ladder_rate():
    # at a lower ladder level (8 fps of the 16 fps ticker) with a new frame on every 2nd tick, the sender still sends 8 a second (2 s:
    # 16; the code before T318 sends 17 here, one from the budget carried in; a tick that waited for a frame does not lose its budget,
    # else 8 would go out)
    out = run_js(SENDER + """
      const v = { videoWidth: 640, videoHeight: 480, currentTime: 0 };
      const s = C.createSender({ video: v, canvas, fps: 16, getWs: () => ws, now: () => t, timeOrigin: 0 });
      // step the ladder down to 8 fps: round trips over baseline + 250 ms for more than 1 s
      for (let i = 0; i < 5; i++) s.link.observe(50, t + i);
      for (let k = 0; k < 2 && s.link.fps > 8; k++) { const t0 = t + 100; for (let x = 0; x <= 1100; x += 50) s.link.observe(400, t0 + x); t = t0 + 1200; }
      const fps = s.link.fps;
      for (let i = 0; i < 5; i++) s.link.observe(50, t);
      const before = s.sent;
      for (let i = 0; i < 32; i++) { if (i % 2 === 0) v.currentTime += 0.125; s.grab(); s.ack(s.sent - 1, t + 5); t += 62.5; }
      return { fps, sent: s.sent - before };
    """)
    assert out["fps"] == 8 and 16 <= out["sent"] <= 17, out


# ------------------------------------------------------------------------------------------------ 3. no snap to receipt while the offset is valid
def test_defect_c3_frame_times_follow_capture_spacing_across_the_max_lag_edge():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 0.0, recv_s=0.0)
    caps, recvs = [0, 100, 200, 300], [1.95, 2.15, 2.25, 2.35]      # delay 1.95 s, then 2.05 s (> max_lag_s 2.0)
    ts = [s.frame_time(c, r) for c, r in zip(caps, recvs)]
    assert np.all(np.abs(np.diff(ts) - 0.1) < 0.05), ts


def test_defect_c3_no_rtt_jitter_over_ping_delay_does_not_snap():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, None, recv_s=(TRUE_OFF_MS + 150.0) / 1000.0)
    caps, delays = [1000.0, 1100.0, 1200.0], [150.0, 2200.0, 2200.0]
    ts = [s.frame_time(c, (c + TRUE_OFF_MS + d) / 1000.0) for c, d in zip(caps, delays)]
    assert np.all(np.abs(np.diff(ts) - 0.1) < 0.05), ts


def test_defect_c3_after_a_spike_push_keeps_the_capture_spacing():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 0.0, recv_s=0.0)
    ts = []
    for k, (cap, delay) in enumerate([(0, 0.1), (100, 2.1), (200, 0.1), (300, 0.1), (400, 0.1)]):
        s.push(k, cap, JPEG, recv_s=cap / 1000.0 + delay)
        ts.append(s.last_push_t)
    assert np.all(np.abs(np.diff(ts) - 0.1) < 0.05), ts


def test_c3_rule_valid_offset_keeps_mapped_time_stale_offset_keeps_t155_rule():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    assert s.offset_valid_s == I.OFFSET_VALID_S == 6.0
    assert s.frame_time(0, 5.0) == 5.0                                  # no ping: receive time
    s.ping(0.0, 0.0, recv_s=0.0)
    assert s.frame_time(0, 5.9) == 0.0                                  # ping 5.9 s before: valid, 5.9 s late but kept
    assert s.frame_time(6000, 5.9) == 5.9                               # never later than the receive time
    assert s.frame_time(4500, 6.5) == 4.5                               # ping 6.5 s before: stale, lag 2.0 s <= max_lag_s: mapped
    assert s.frame_time(4000, 6.5) == 6.5                               # stale and lag 2.5 s: receive time (T155)
    s.ping(6500.0, 0.0, recv_s=6.5)
    assert s.frame_time(4000, 6.5) == 4.0                               # a new ping: valid again
    s.new_session()
    s.ping(0.0, 0.0, recv_s=100.0)                                       # a new phone session: the old ping does not count
    assert abs(s.frame_time(0.0, 100.5) - 100.0) < 1e-9


def test_c3_audio_follows_the_same_rule():
    s = I.PushSource(now=lambda: 0.0, audio=True)
    s.ping(0.0, 0.0, recv_s=0.0)
    assert s.push_audio(0, 0.0, np.zeros(160, np.int16), recv_s=2.5)    # 2.5 s late, offset valid: placed at 0.0
    w = s.audio_window(0.0, 0.01)
    assert w is not None and w.shape[0] == 160


# ------------------------------------------------------------------------------------------------ 4. rounding
def test_defect_c4_read_t_ms_matches_last_push_t_rounded():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 0.0, recv_s=0.0)
    for k, cap in enumerate([1005.0, 2003.7, 4.35 * 1000, 5000.5, 6000.4999]):
        s.push(k, cap, JPEG, recv_s=cap / 1000.0 + 0.1)
        f = s.read(0.1)
        assert f.t_ms == round(s.last_push_t * 1000), (cap, s.last_push_t, f.t_ms)
        assert f.t_ms / 1000.0 == s.last_push_t                      # the same value, not 1 ms apart
        assert abs(f.t_ms - cap) <= 0.5


def test_defect_c4_min_gap_uses_the_same_time():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 0.0, recv_s=0.0)
    worst = 0.0
    for k in range(200):
        cap = 1000.0 + k * 62.5 + 0.9
        s.push(k, cap, JPEG, recv_s=cap / 1000.0 + 0.05)
        f = s.read(0.1)
        worst = max(worst, abs(s.last_push_t - f.t_ms / 1000.0))
    assert worst == 0.0, worst


def test_c4_times_still_strictly_increase_by_one_ms():
    s = I.PushSource(now=lambda: 0.0, audio=False)
    s.ping(0.0, 0.0, recv_s=0.0)
    ts = []
    for k in range(5):
        s.push(k, 1000.2, JPEG, recv_s=1.1)      # equal capture times
        ts.append(round(s.last_push_t * 1000))
    assert ts == [1000, 1001, 1002, 1003, 1004]


# ------------------------------------------------------------------------------------------------ 5. one shrink per stored frame
class _Buf:
    def __init__(self):
        self.added = []

    def add(self, t, jpeg, keep=True):
        self.added.append((t, jpeg, keep))


@pytest.mark.parametrize("keep_decoded", [True, False])      # True is the defect (--decode-once); False: one shrink before T318 too
def test_defect_c5_store_shrinks_once(monkeypatch, keep_decoded):
    calls = []
    real = I.shrink

    def counting(rgb, long_side=I.LONG_SIDE):
        calls.append(rgb.shape)
        return real(rgb, long_side)

    monkeypatch.setattr(I, "shrink", counting)
    rgb = (np.arange(720 * 1280 * 3) % 251).astype(np.uint8).reshape(720, 1280, 3)
    buf = _Buf()
    ing = I.Ingest(source=object(), buffer=buf, clock=None, keep_decoded=keep_decoded)
    ing._store(1.0, rgb, True)
    ing._store(2.0, rgb, False)
    assert len(calls) == 2, calls      # one per stored frame
    monkeypatch.setattr(I, "shrink", real)
    want = I.to_jpeg(rgb)
    assert [(t, j == want, k) for t, j, k in buf.added] == [(1.0, True, True), (2.0, True, False)]      # the same JPEG bytes
    if keep_decoded:
        d = ing.newest_decoded(2.0)
        assert d is not None and d.flags["C_CONTIGUOUS"] and d.shape == (252, 448, 3)
        assert np.array_equal(d, I.shrink(rgb)[:, :, ::-1])
    else:
        assert ing.newest_decoded() is None
