"""Latency study L1: the stage times on every alert, the frames' receive times, the page reports and their summary, the inline
thumbnail, the ring push on every frame, and the pages' latency helpers (run through node)."""
import json
import pathlib
import re
import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest
from test_watch import FakeClock, Stub, WatchCfg, js
from test_watch_confirm import CLOSE, OPEN, Q_CLOSE, Q_OPEN, DistinctBuf, run_and_drain

from secondlook.watch import confirm as C
from secondlook.watch import history as H
from secondlook.watch import ingest as I
from secondlook.watch import latency as LAT
from secondlook.watch import loop as L
from secondlook.watch.loop import FrameBuffer, WatchLoop

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def jpeg(w=448, h=336, v=120) -> bytes:
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    img[:, :, 0] = v
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


# ---------------------------------------------------------------- the alert's timing
def test_alert_timing_is_complete_and_ordered():
    stub = C.StubConfirmer({Q_OPEN: 0.93, Q_CLOSE: 0.1})
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN, CLOSE])}, yes=lambda q, k: 0.9)
    ev = []
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(), confirm=C.ConfirmService(stub))
    loop.submit("w")
    run_and_drain(loop)
    a = next(e for e in ev if e["type"] == "alert")
    tm = a["timing"]
    assert set(L.TIMING_KEYS) <= set(tm) and tm["t_window_end"] == tm["proposer_done"] == pytest.approx(a["t_window_end"], abs=1e-3)
    order = [tm[k] for k in ("tick_start", "proposer_done", "submit", "confirm_done", "attrib_done", "emit")]
    assert all(x is not None for x in order) and order == sorted(order)
    assert tm["end_sched"] == pytest.approx(a["t"], abs=0.06) and tm["frame_newest_capture"] <= tm["tick_start"] + 1e-6
    assert a["capture_to_emit_s"] == pytest.approx(tm["emit"] - tm["frame_newest_capture"], abs=1e-3)
    assert tm["mono_to_wall"] is None and tm["frame_newest_recv"] is None      # a test clock has no wall time; no push source
    assert "_tick" not in a and "_stamps" not in a and "_win" not in a


def test_alert_timing_pure():
    tm = L.alert_timing({"tick_start": 1.0, "end_sched": 1.0, "proposer_done": 1.2, "frame_newest_capture": 0.9, "submit": 1.21,
                         "junk": 5}, {"confirm_done": 1.5, "attrib_done": 1.6}, 1.7, 1001.7)
    assert tm["emit"] == 1.7 and tm["mono_to_wall"] == 1000.0 and tm["t_window_end"] == 1.2 and "junk" not in tm
    assert L.alert_timing(None, None, 2.0, None)["tick_start"] is None


def test_history_keeps_latency_s_and_the_timing_in_the_detail():
    ev = {"type": "alert", "label": "x", "t_emit": 5.2, "t_window_end": 5.0, "timing": {"emit": 5.2}, "capture_to_emit_s": 1.1}
    d = H.alert_detail(ev)
    assert d["timing"] == {"emit": 5.2} and d["capture_to_emit_s"] == 1.1


# ---------------------------------------------------------------- receive times
def test_push_source_keeps_the_receive_time_of_each_frame():
    src = I.PushSource(now=lambda: 50.0)
    assert src.push(1, 1000.0, b"a", recv_s=50.2)
    t = src.last_push_t
    assert src.recv_time(t) == 50.2 and src.recv_time(t + 1.0) is None
    assert src.frame_info(t) == {"recv": 50.2, "capture_ms": 1000.0, "seq": 1}      # the camera's own clock value, as sent
    for k in range(I.RECV_KEPT + 5):
        src.push(2 + k, 2000.0 + k, b"b", recv_s=60.0 + k)
    assert src.recv_time(t) is None and len(src._recv) == I.RECV_KEPT      # bounded
    ing = I.Ingest.__new__(I.Ingest)
    ing.src = src
    assert ing.recv_time(src.last_push_t) == pytest.approx(60.0 + I.RECV_KEPT + 4)


def test_window_carries_the_newest_frames_receive_time():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.9)
    ev = []
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg())
    loop.frame_info = lambda t: {"recv": t + 0.05, "capture_ms": 7e6 + t * 1000.0, "seq": 42}
    loop.submit("w")
    loop.run(until_s=6.5)
    a = next(e for e in ev if e["type"] == "alert")
    assert a["timing"]["frame_newest_recv"] == pytest.approx(a["timing"]["frame_newest_capture"] + 0.05, abs=1e-3)
    assert a["frame_capture_ms"] == pytest.approx(7e6 + (a["timing"]["frame_newest_capture"] + loop.t0) * 1000.0, abs=1.0)
    assert a["frame_seq"] == 42 == a["timing"]["frame_seq"]


# ---------------------------------------------------------------- the book of reports
def test_latency_book_converts_both_clocks_and_summarises():
    b = LAT.LatencyBook(keep=3)
    b.on_alert("a1", {"emit": 10.0, "frame_newest_capture": 8.0, "mono_to_wall": 1000.0})
    got = b.on_seen({"id": "a1", "clock": "wall", "recv_ms": 1010_100.0, "render_ms": 1010_120.0, "sound_ms": 1010_150.0})
    assert got == {"emit_to_client": pytest.approx(0.1), "capture_to_render": pytest.approx(2.12), "recv_to_sound": pytest.approx(0.05)}
    assert b.on_seen({"id": "a1", "clock": "wall", "recv_ms": 1010_100.0}) is None      # the first report counts
    b.on_alert("a2", {"emit": 20.0, "frame_newest_capture": 19.0, "mono_to_wall": 1000.0})
    assert b.on_seen({"id": "a2", "clock": "mono", "recv_ms": (500.0 + 20.3) * 1000}, loop_t0=500.0)["emit_to_client"] == pytest.approx(0.3)
    assert b.on_seen({"id": "a2x", "clock": "mono", "recv_ms": 1.0}, 0.0) is None
    assert b.on_seen({"id": "a1", "clock": "nope"}) is None and b.rejected == 1
    b.on_alert("a3", {"emit": 30.0, "frame_newest_capture": None, "mono_to_wall": None})
    assert b.on_seen({"id": "a3", "clock": "wall", "recv_ms": 5.0}) is None      # no wall offset on the server side
    s = b.summary()
    assert s["capture_to_emit"]["n"] == 2 and s["capture_to_emit"]["p50"] == pytest.approx(1.5)
    assert s["emit_to_client"]["n"] == 2 and s["alerts"] == 3 and s["reports"] == 2
    b.on_alert("a4", {"emit": 40.0})
    assert b.summary()["alerts"] == 3      # the last `keep` alerts


def test_bad_clock_offsets_are_not_counted():
    b = LAT.LatencyBook()
    b.on_alert("a", {"emit": 10.0, "mono_to_wall": 1000.0})
    assert b.on_seen({"id": "a", "clock": "wall", "recv_ms": (1010.0 + LAT.MAX_SKEW_S + 1) * 1000}) is None


def test_inline_thumbnail_is_small():
    for w, h in ((448, 336), (1920, 1080), (120, 90)):
        u = LAT.thumb_data_url(jpeg(w, h))
        assert u.startswith("data:image/jpeg;base64,") and len(u) <= LAT.THUMB_MAX_BYTES
        img = cv2.imdecode(np.frombuffer(__import__("base64").b64decode(u.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        assert max(img.shape[:2]) == min(LAT.THUMB_SIDE, max(w, h))
    assert LAT.thumb_data_url(b"not a jpeg") is None and LAT.thumb_data_url(None) is None
    t = time.perf_counter()
    for _ in range(20):
        LAT.thumb_data_url(jpeg())
    assert (time.perf_counter() - t) / 20 < 0.05      # negligible next to an alert's path


def test_live_server_reads_the_reports_and_serves_the_block():
    src = (pathlib.Path(L.__file__).parent / "live_server.py").read_text()
    assert '"latency": self.latency.summary()' in src and 'msg["type"] == "alert_seen"' in src
    assert 'out["thumb_inline"] = inline' in src
    from secondlook.watch import live_server as LS
    assert LS.parse_text_message(json.dumps({"type": "alert_seen", "id": "x", "clock": "mono"}))["id"] == "x"
    with pytest.raises(LS.BadMessage):
        LS.parse_text_message(json.dumps({"type": "alert_seen", "id": 3}))


# ---------------------------------------------------------------- the ring in the deployed configuration
def test_deployed_options_push_every_frame_and_the_confirm_does_not_wait():
    import modal_live as ML
    import run_watch
    a = run_watch.make_parser().parse_args(ML.live_argv(ML.config_from_env({}), {}))
    assert a.push_on_frame == "on" and ML.config_from_env({}).inproc      # build.py: in-process + push-on-frame -> on_store wakes it
    buf = FrameBuffer()
    acked = []
    p = C.FramePusher(buf, lambda frames, **k: acked.append(frames) or {}, lambda: 0.0, resize=lambda j: j, period_s=0.25)
    p.start()
    try:
        waited = []
        for k in range(1, 25):      # 4 fps stored frames, each followed by its notify (Ingest.on_store); a window end between frames
            buf.add(k * 0.25, b"x%d" % k)
            p.notify()
            deadline = time.monotonic() + 1.0
            while (p.until is None or p.until < k * 0.25) and time.monotonic() < deadline:
                time.sleep(0.002)
            end = k * 0.25 + 0.2      # the newest stored frame is at most one keep interval older than a window end
            waited.append(p.wait_ack(end))      # the confirm's normal path (lag 0.5 s, up to 1.5 s)
            assert end - p.until <= C.RING_TOL_S      # the attribution ring check (t_end <= newest + tol): no ring miss
    finally:
        p.stop()
    assert max(waited) < 0.05


# ---------------------------------------------------------------- the pages
def _block(src: str, name: str) -> str:
    m = re.search(rf"// ==== {name}[^\n]*\n(.*?)// ==== end {name}", src, re.DOTALL)
    assert m, name
    return m.group(1)


def run_dash(body: str):
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    js_src = _block((STATIC / "dash.js").read_text(), "latency helpers") + "\n" + body
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js_src}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_clock_sync_takes_the_median_offset():
    out = run_dash("""
      const s = makeClockSync(3);
      const before = s.offset();
      s.add(1000, 1100, 5050);      // rtt 100: offset 5050 - 1050 = 4000
      s.add(2000, 2400, 6500);      // a slow pong: 6500 - 2200 = 4300
      s.add(3000, 3020, 7010);      // 7010 - 3010 = 4000
      const bad = s.add(5, 1, 9);
      return [before, s.offset(), s.serverMs(10), bad, s.n];""")
    assert out == [None, 4000, 4010, None, 3]


@needs_node
def test_seen_report_and_inline_thumb():
    out = run_dash("""
      const s = makeClockSync(); s.add(0, 10, 1005);      // offset 1000
      const none = seenReport('a', makeClockSync(), 5, 6, 7);
      const r = seenReport('a', s, 100, 120, 110);
      const late = seenReport('b', s, 100, 120, 90);      // a chime before the alert is not this alert's sound
      return [none, r, late.sound_ms === undefined, inlineThumb({ thumb_inline: 'data:image/jpeg;base64,AAAA' }),
              inlineThumb({ thumb_inline: 'javascript:x' }), inlineThumb({})];""")
    assert out[0] is None
    assert out[1] == {"type": "alert_seen", "id": "a", "clock": "wall", "recv_ms": 1100, "offset_ms": 1000, "render_ms": 1120,
                      "sound_ms": 1110}
    assert out[2] is True and out[3] == "data:image/jpeg;base64,AAAA" and out[4] is None and out[5] is None


def test_pages_report_and_show_the_inline_picture():
    dash = (STATIC / "dash.js").read_text()
    cam = (STATIC / "cam.html").read_text()
    assert "reportSeen(a.id, recvMs)" in dash and "im.src = a.thumbInline" in dash and 'm.type === "pong"' in dash
    assert 'clock: "mono"' in cam and "reportSeen(a.id, recvAt)" in cam and "clockSample(m)" in cam
    assert "innerHTML" not in _block(dash, "latency helpers")
