"""WatchLoop window consumers and the times they are given (T319, audit F11): a buffer whose frames lag the wanted grid gives
`focus.mark`, `focus.crops`, the --focus-dump sheet, the T79 window record and the T303 second look the frames' capture times."""
from __future__ import annotations

from test_t319_frame_times import BOX, PLANS, TEXT, feed, jpeg
from test_watch import FakeClock, Stub
from test_watch_focus import Tracks, person

from secondlook.watch import focus as F
from secondlook.watch import track as TR
from secondlook.watch.live_server import STALE_FRAME_S
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchItem, WatchLoop
from secondlook.watch.plan import Lookalikes

LAG = [100.0] + [100.1 + 0.25 * k for k in range(60)]       # 4 fps, 0.1 s off any grid of 1/100 s steps after the first frame


def lagged_loop(attrib: str = "outline"):
    clk = FakeClock()
    buf, t_of = feed(clk, LAG)
    tr = Tracks(clk, [(t, [person(7, BOX)]) for t in LAG])
    sp = F.SessionPeople(tr, lost_s=30.0)
    sp.select_id(7, check=False)
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, lambda e: None, WatchCfg(stale_s=STALE_FRAME_S), tracks=tr, focus=sp, attrib=attrib)
    loop.submit(f"P1: {TEXT}")
    return loop, sp, t_of


def test_focus_mark_gets_the_capture_times_of_a_lagged_buffer():
    loop, sp, t_of = lagged_loop()
    calls = []
    orig = sp.mark
    sp.mark = lambda frames, ts: (calls.append(([t_of[f] for f in frames], list(ts))), orig(frames, ts))[1]
    loop.run(until_s=12.0)
    assert len(calls) >= 3
    for actual, given in calls:
        assert given == actual
    assert any(round(t * 100) % 25 for actual, _ in calls for t in actual[1:])     # the picks really are off the grid


def test_focus_dump_sheet_is_labelled_with_capture_times(tmp_path, monkeypatch):
    loop, _, _ = lagged_loop()
    loop.focus_dump = str(tmp_path)
    sheets = []
    monkeypatch.setattr(TR, "contact_sheet", lambda rows, out, n=8: sheets.append([t for t, _, _ in rows]))
    picked = []
    orig = loop.buf.pick_timed
    loop.buf.pick_timed = lambda times: (picked.append([round(t - loop.t0, 2) for t, _ in orig(times)]), orig(times))[1]
    loop.run(until_s=12.0)
    assert sheets
    assert all(s in picked for s in sheets)


def test_window_record_logs_the_capture_times():
    loop, _, _ = lagged_loop()
    loop.record_p = True
    picked = []
    orig = loop.buf.pick_timed
    loop.buf.pick_timed = lambda times: (picked.append([round(t - loop.t0, 3) for t, _ in orig(times)]), orig(times))[1]
    loop.run(until_s=12.0)
    rows = [w for w in loop.windows if "frame_t" in w]
    assert rows
    for w in rows:
        assert w["frame_t"] in picked and len(w["frame_t"]) == len(w["frame_bytes"])


def test_second_look_logs_wanted_and_capture_times():
    clk = FakeClock()
    buf = FrameBuffer()
    for t in LAG:
        buf.add(t, jpeg(round((t - 100.0) * 100)))
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, lambda e: None, WatchCfg())
    rec: dict = {}
    loop._look_read(rec, WatchItem("door", "Is someone opening a door?"), Lookalikes(kind="state"), 10.0)
    look = rec["look"]
    assert "error" not in look and len(look["frame_t"]) == len(look["times"])
    want = [loop.t0 + x for x in look["times"]]
    assert [round(t - loop.t0, 3) for t, _ in buf.pick_timed(want)] == look["frame_t"]
    assert look["frame_t"] != [round(x, 3) for x in look["times"]]


def test_crop_attribution_gets_the_capture_times():
    loop, sp, t_of = lagged_loop(attrib="crop")
    calls = []
    orig = sp.crops

    def rec(frames, times, label, *a, **k):
        calls.append(([t_of[f] for f in frames], list(times)))
        return orig(frames, times, label, *a, **k)
    sp.crops = rec
    loop.run(until_s=12.0)
    assert calls and all(a == g for a, g in calls)
