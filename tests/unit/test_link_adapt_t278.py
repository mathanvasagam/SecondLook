"""T278: the camera page and the dashboard video adapt to the link. capture.js (the ladder of LVCapture.createLinkControl, the frames in
flight of createSender) runs in node; live_server.py (the per-frame acks of /ws/cam, the viewer's credit by bytes and time) in-process."""
import asyncio
import json
import pathlib
import shutil
import subprocess

import pytest
from test_live_server import KEY, drain_until, frame_bytes, served  # noqa: F401  (served: the fixture)

from secondlook.watch import live_server as L

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
CAPTURE = (STATIC / "capture.js").read_text()
CAM = (STATIC / "cam.html").read_text()
DASH_JS = (STATIC / "dash.js").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_js(body: str):
    js = CAPTURE.replace('(typeof window !== "undefined" ? window : globalThis)', "(globalThis)") + "\n" + body
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));const AF=Object.getPrototypeOf(async function(){}).constructor;"
            "new AF(j.js)().then(r=>console.log(JSON.stringify(r===undefined?null:r))).catch(e=>{console.error(e);process.exit(1)});")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ------------------------------------------------------------------------------------------------ the ladder
@needs_node
def test_the_ladder_steps_down_on_delay_up_after_recovery_and_stops_at_the_floors():
    out = run_js("""
      const C = globalThis.LVCapture, steps = [], logs = [];
      globalThis.LVLog = { add: (k, f) => logs.push([k, f]) };
      const k = C.createLinkControl({ onStep: (s) => steps.push(s) });
      const r = { ladder: C.LADDER };
      let t = 0;
      const feed = (rtt, ms) => { const end = t + ms; for (; t < end; t += 62.5) k.observe(rtt, t); };
      feed(300, 2000);                                     // the baseline: 300 ms
      r.at_base = k.level;
      feed(530, 3000);                                     // 230 ms over the baseline: not over + 250, no step
      r.under_threshold = k.level;
      const t0 = t; let first = null;
      for (; t < t0 + 2600; t += 62.5) { k.observe(700, t); if (first === null && k.level > 0) first = t - t0; }
      r.first_down_after_ms = first; r.after_high = k.level;          // 16 -> 12 after 1 s, -> 8 after 2 s
      feed(450, 3500);                                     // within + 250 but not + 100: no step up
      r.no_up_at_150 = k.level;
      const t1 = t; let up = null;
      for (; t < t1 + 3500; t += 62.5) { k.observe(380, t); if (up === null && k.level < 2) up = t - t1; }
      r.up_after_ms = up; r.after_recovery = k.level;
      const tp = t; let pd = null;                         // the probe failed: undone after 250 ms over, not 1 s
      for (; t < tp + 1100; t += 62.5) { k.observe(700, t); if (pd === null && k.level === 2) pd = t - tp; }
      r.probe_down_after_ms = pd; r.after_probe = k.level;
      const t2 = t; let up2 = null;
      for (; t < t2 + 7000; t += 62.5) { k.observe(300, t); if (up2 === null && k.level < 2) up2 = t - t2; }
      r.second_up_after_ms = up2;                          // the wait before that level doubled: 6 s
      // the floors: a fresh control under a round trip far over its baseline
      const f = C.createLinkControl({}); let ft = 0;
      for (; ft < 1000; ft += 62.5) f.observe(300, ft);
      for (; ft < 9000; ft += 62.5) f.observe(2500, ft);
      r.floor = { level: f.level, fps: f.fps, q: f.quality, steps: f.steps };
      // the top: low round trips at level 0 do not step
      const g = C.createLinkControl({}); for (let x = 0; x < 8000; x += 62.5) g.observe(200, x);
      r.top = { level: g.level, steps: g.steps };
      r.steps = steps; r.logs = logs;
      return r;
    """)
    assert out["ladder"] == [[16, 0.8], [12, 0.8], [8, 0.8], [8, 0.65], [6, 0.65], [4, 0.65]]
    assert out["at_base"] == 0 and out["under_threshold"] == 0
    assert 1000 <= out["first_down_after_ms"] <= 1100 and out["after_high"] == 2
    assert out["no_up_at_150"] == 2
    assert 3000 <= out["up_after_ms"] <= 3100 and out["after_recovery"] == 1
    assert 250 <= out["probe_down_after_ms"] <= 320 and out["after_probe"] == 2 and 6000 <= out["second_up_after_ms"] <= 6100
    assert out["floor"] == {"level": 5, "fps": 4, "q": 0.65, "steps": 5}      # never below 4 fps or quality 0.65
    assert out["top"] == {"level": 0, "steps": 0}
    first = out["steps"][0]
    assert first == {"dir": "down", "level": 1, "fps": 12, "q": 0.8, "rtt_ms": 700, "base_ms": 300}      # the RTT that caused it
    assert [s["dir"] for s in out["steps"]] == ["down", "down", "up", "down", "up"]
    assert out["logs"] == []      # the control is pure; the sender logs its steps (below)


@needs_node
def test_a_stalled_link_without_acks_steps_down_and_the_page_limit_caps_the_ladder():
    out = run_js("""
      const C = globalThis.LVCapture;
      const k = C.createLinkControl({});
      let t = 0;
      for (; t < 1000; t += 62.5) k.observe(300, t);
      const t0 = t; let down = null;
      for (; t < t0 + 3000; t += 62.5) { k.observe(t - t0, t, false); if (down === null && k.level > 0) down = t - t0; }      // no ack comes
      const slow = C.createLinkControl({ maxFps: 10 });
      return { down_after_ms: down, base: k.baseline(t), slow_fps: slow.fps };
    """)
    assert 1550 <= out["down_after_ms"] <= 1700      # the oldest frame is over 300 + 250 ms old for 1 s
    assert out["base"] == 300      # a frame still waiting is not a round trip: the baseline keeps the acks only
    assert out["slow_fps"] == 10      # cam.html ?fps=10: the ladder never sends more than the page asks


# ------------------------------------------------------------------------------------------------ the frames in flight at the camera
@needs_node
def test_the_camera_caps_its_frames_in_flight_by_the_round_trip_and_the_fps():
    out = run_js("""
      const C = globalThis.LVCapture, sent = [], qs = []; let t = 1000;
      const ws = { readyState: 1, bufferedAmount: 0, send: (b) => sent.push(b) };
      const canvas = { width: 0, height: 0, getContext: () => ({ drawImage() {} }),
                       toBlob: (cb, type, q) => { qs.push(q); cb(new Blob([new Uint8Array([255, 216, 1])])); } };
      const s = C.createSender({ video: { videoWidth: 640, videoHeight: 480 }, canvas, getWs: () => ws, now: () => t, timeOrigin: 0 });
      const tick = (n) => { for (let i = 0; i < n; i++) { s.grab(); t += 62.5; } };
      const r = {};
      tick(4);
      r.before_ack = { sent: sent.length, capped: s.capped, cap: s.stats().cap };      // no round trip yet: INFLIGHT_MIN
      t = 1250; s.ack(1);                                   // seq 1 was sent at 1062.5: a round trip of 187.5 ms
      r.after_ack = s.stats();
      tick(8);
      r.capped_at = { sent: sent.length, inflight: s.stats().inflight, capped: s.capped };
      s.ack(99);                                            // not sent yet: ignored
      r.ignored = s.stats().inflight;
      t += C.ACK_TIMEOUT_MS + 1; tick(1);                   // no ack for 2 s: the cap does not freeze the picture
      r.after_timeout = { sent: sent.length, inflight: s.stats().inflight };
      s.resetSeq();
      r.after_reset = { inflight: s.stats().inflight, cap: s.stats().cap };
      // a lower level sends on some of the ticks and at its quality; each step is a client log line
      const logs = []; globalThis.LVLog = { add: (k, f) => logs.push([k, f]) };
      const sent2 = [], qs2 = []; let t2 = 0;
      const ws2 = { readyState: 1, bufferedAmount: 0, send: (b) => sent2.push(b) };
      const cv2 = { width: 0, height: 0, getContext: () => ({ drawImage() {} }), toBlob: (cb, type, q) => { qs2.push(q); cb(new Blob([new Uint8Array([255, 216])])); } };
      const s2 = C.createSender({ video: { videoWidth: 640, videoHeight: 480 }, canvas: cv2, getWs: () => ws2, now: () => t2, timeOrigin: 0 });
      for (let x = 0; x < 1000; x += 62.5) s2.link.observe(100, x);
      for (let x = 1000; x <= 2100; x += 62.5) s2.link.observe(400, x);      // one step: 12 fps
      t2 = 2100;
      const ticks = (n) => { for (let i = 0; i < n; i++) { s2.grab(); s2.ack(sent2.length - 1); t2 += 62.5; } };
      ticks(16); const warm = sent2.length; ticks(16);
      r.level1 = { level: s2.link.level, sent: sent2.length - warm };
      for (let x = t2; x <= t2 + 2200; x += 62.5) s2.link.observe(400 + x, x);      // two more: 8 fps at quality 0.65
      r.level3 = { level: s2.link.level, q: s2.link.quality };
      s2.grab(); s2.grab(); s2.grab();
      r.q_used = qs2[qs2.length - 1];
      r.q_first = qs[0];
      r.logs = logs;
      return r;
    """)
    assert out["before_ack"] == {"sent": 2, "capped": 2, "cap": 2}
    a = out["after_ack"]
    assert a["base_ms"] == 188 and a["inflight"] == 0 and a["rtts"] == [[1250, 188]]
    assert a["cap"] == 5      # ceil(16 fps x (187.5 + 100) ms)
    assert out["capped_at"]["inflight"] == 5 and out["capped_at"]["sent"] == 7 and out["capped_at"]["capped"] == 2 + 3
    assert out["ignored"] == 5
    assert out["after_timeout"] == {"sent": 8, "inflight": 1}
    assert out["after_reset"] == {"inflight": 0, "cap": 2}
    assert out["level1"] == {"level": 1, "sent": 12}      # 12 of 16 ticks
    assert out["level3"] == {"level": 3, "q": 0.65} and out["q_used"] == 0.65 and out["q_first"] == 0.8
    # T251: one client log line per step with the round trip that caused it; numbers and the direction only
    assert [k for k, _ in out["logs"]] == ["link_step"] * 3 and out["logs"][0][1]["rtt_ms"] == 400 and out["logs"][0][1]["base_ms"] == 100
    assert all(set(f) == {"dir", "level", "fps", "q", "rtt_ms", "base_ms"} for _, f in out["logs"])


def test_both_pages_ask_for_an_ack_per_frame_and_pass_the_acks_to_the_sender():
    assert CAM.count("ack_each: true") == 1 and 'if (m.type === "ack") { sender.ack(m.seq); return; }' in CAM
    assert "ack_each: true" in CAPTURE and 'if (m.type === "ack") { sender.ack(m.seq); return; }' in CAPTURE
    # the dashboard acknowledges a frame as it arrives, before it is decoded or dropped (dash.js, the video socket)
    i = DASH_JS.index("""w.send('{"type":"vack","seq":' + m.hdr.seq + "}")""")
    assert i < DASH_JS.index("VSTATS.received();", i) < DASH_JS.index("decodeVideo(item);", i)


# ------------------------------------------------------------------------------------------------ the server's acks
def test_frame_ack_on_arrival_when_asked_else_every_tenth_used_frame():
    assert L.frame_ack(True, 0, 7, arrived=True) == {"type": "ack", "seq": 7}
    assert L.frame_ack(True, 10, 7, arrived=False) is None
    assert L.frame_ack(False, 3, 7, arrived=True) is None
    assert L.frame_ack(False, L.ACK_EVERY, 9, arrived=False) == {"type": "ack", "seq": 9}
    assert L.frame_ack(False, L.ACK_EVERY + 1, 10, arrived=False) is None


def test_a_camera_that_asks_gets_an_ack_for_every_frame(served):  # noqa: F811
    _, c = served
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as ws:
        ws.send_text(json.dumps({"type": "hello", "device": "pixel-7", "w": 640, "h": 480, "ack_each": True}))
        for i in range(3):
            ws.send_bytes(frame_bytes(i, 5000.0 + i * 100))
        assert [drain_until(ws, lambda m: m["type"] == "ack")["seq"] for _ in range(3)] == [0, 1, 2]


# ------------------------------------------------------------------------------------------------ the viewer's credit by time
class SendWS:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    async def send_bytes(self, b: bytes) -> None:
        self.sent.append(b)

    async def send_text(self, t: str) -> None:
        pass


async def measured(v: L.Viewer, now: list, size: int, n: int, every_s: float) -> None:
    """`n` frames of `size` bytes, each acknowledged `every_s` later: the viewer measures size / every_s bytes a second."""
    for _ in range(n):
        v.offer(bytes(size))
        await asyncio.sleep(0.003)
        now[0] += every_s
        v.ack()
        await asyncio.sleep(0.003)


def test_the_viewer_keeps_at_most_0_4_s_of_frames_beyond_the_round_trip_at_the_acknowledged_rate():
    ws, now, size = SendWS(), [0.0], 10_000

    async def run():
        v = L.Viewer(ws, clock=lambda: now[0])
        task = asyncio.create_task(v.writer())
        await measured(v, now, size, 6, 0.1)      # 10 frames a second of 10 kB, each acked 0.1 s after it left: 100 kB/s
        assert v.rate == pytest.approx(100_000) and v.base_rtt() == pytest.approx(0.1)
        assert v.credit_bytes() == pytest.approx(100_000 * (L.VIDEO_CREDIT_S + 0.1))      # 0.4 s waiting + the round trip: 50 kB
        for i in range(10):      # no acks now: frames go while the bytes in flight are under 50 kB, then they wait in the slot
            v.offer(bytes([i]) * size)
            await asyncio.sleep(0.003)
        assert v.inflight == 5 < L.VIDEO_INFLIGHT and v.held > 0 and v.slot == bytes([9]) * size
        now[0] += 0.1
        v.ack()
        await asyncio.sleep(0.003)
        assert v.inflight == 5 and ws.sent[-1] == bytes([9]) * size and v.slot is None      # the newest, as before
        v.offer(b"y" * size)      # 50 kB in flight again: it waits
        await asyncio.sleep(0.003)
        assert v.slot == b"y" * size and ws.sent[-1] == bytes([9]) * size
        now[0] += L.VIDEO_ACK_TIMEOUT_S + 0.1      # the acks stopped: new credit rather than a frozen picture
        v.wake.set()
        await asyncio.sleep(0.003)
        assert ws.sent[-1] == b"y" * size and v.inflight == 1
        task.cancel()
    asyncio.run(run())


def test_the_viewer_credit_keeps_the_frame_cap_and_two_frames_at_least():
    async def run(size: int, every_s: float) -> int:
        ws, now = SendWS(), [0.0]
        v = L.Viewer(ws, clock=lambda: now[0])
        task = asyncio.create_task(v.writer())
        await measured(v, now, size, 5, every_s)
        for _ in range(12):
            v.offer(bytes(10_000))
            await asyncio.sleep(0.003)
        task.cancel()
        return v.inflight
    assert asyncio.run(run(10_000, 0.001)) == L.VIDEO_INFLIGHT      # a fast link: 4 MB of credit, the frame cap holds
    assert asyncio.run(run(500, 0.5)) == L.VIDEO_MIN_INFLIGHT      # 1 kB/s: 900 bytes of credit, still 2 frames (the rate can grow again)


def test_before_the_rate_is_measured_the_frame_cap_alone_limits():
    ws = SendWS()

    async def run():
        v = L.Viewer(ws, clock=lambda: 0.0)
        task = asyncio.create_task(v.writer())
        for i in range(L.VIDEO_INFLIGHT + 2):
            v.offer(bytes([i]))
            await asyncio.sleep(0.003)
        assert v.credit_bytes() is None and v.inflight == L.VIDEO_INFLIGHT
        task.cancel()
    asyncio.run(run())
