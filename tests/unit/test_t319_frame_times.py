"""T319: the watch loop looks boxes up at the capture times of the frames it picked (audit F11), and grounding scales boxes by the
size of the frame they belong to (audit F13 item C4).

The F11 and F13-C4 tests are ported from the verification record (`logs/audit_verify/F11/test_f11_frame_times.py`,
`logs/audit_verify/F13/test_f13.py`, 28 Nov 2026); they need no stored log data. The `*_holds` tests check supporting facts and pass
before and after the fix."""
from __future__ import annotations

import zlib

import cv2
import numpy as np
import pytest
from test_watch import FakeClock, Stub, js
from test_watch_focus import Tracks, person

from secondlook.slice import alerts as A
from secondlook.watch import focus as F
from secondlook.watch import loop as LP
from secondlook.watch.confirm import nearest_pick
from secondlook.watch.live_server import STALE_FRAME_S
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchLoop

W, H = 320, 180
BOX = (20, 40, 80, 150)
TEXT = "tell me when someone opens the door"
PLANS = {TEXT: js("replace", [("door", "Is someone opening a door?")])}
HOLE = [100.0 + 0.25 * k for k in range(25)] + [108.75 + 0.25 * k for k in range(20)]    # 4 fps, a 2.75 s hole, 4 fps again


def jpeg(k: int) -> bytes:
    img = np.full((H, W, 3), 30, np.uint8)
    img[:, :, 1] = (np.arange(W) * 255 // W).astype(np.uint8)        # a ramp: a crop or outline at another place has other bytes
    img[H - 16:, W - 16:] = (k * 4 % 256, k // 64 * 40 % 256, 7)   # distinct bytes per frame (corner patch, away from the box)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def feed(clk: FakeClock, frame_ts: list[float]) -> tuple[FrameBuffer, dict]:
    """A real FrameBuffer filled at `frame_ts` (clock times) as the fake clock passes them. -> (buffer, {jpeg: capture time})."""
    buf = FrameBuffer()
    t_of = {}
    for k, t in enumerate(frame_ts):
        j = jpeg(k)
        assert j not in t_of
        t_of[j] = t
        clk.at(t, lambda t=t, j=j: buf.add(t, j))
    return buf, t_of


def run_mark(frame_ts: list[float], until_s: float = 12.0) -> list:
    """The tracker has a box for track 7 at exactly the frame times. -> [(capture times of the frames given to mark, times given,
    box found at each given time)] per window."""
    clk = FakeClock()
    buf, t_of = feed(clk, frame_ts)
    tr = Tracks(clk, [(t, [person(7, BOX)]) for t in frame_ts])
    sp = F.SessionPeople(tr, lost_s=30.0)
    sp.select_id(7, check=False)
    calls = []
    orig = sp.mark

    def rec(frames, ts):
        out = orig(frames, ts)
        calls.append(([t_of[f] for f in frames], list(ts), [sp._box_getter(ts)("P1", 7, t) is not None for t in ts]))
        return out
    sp.mark = rec
    loop = WatchLoop(Stub(clk, PLANS, yes=lambda q, k: 0.1), clk, buf, lambda e: None, WatchCfg(stale_s=STALE_FRAME_S), tracks=tr,
                     focus=sp)
    loop.submit(f"P1: {TEXT}")
    loop.run(until_s=until_s)
    return calls


# ------------------------------------------------------------------------------------------------ F11 (ported)
def test_supporting_constants_holds():
    assert STALE_FRAME_S == 1.5
    assert F.BOX_MAX_GAP_S == 0.6
    assert A.window_frame_times(1.0, 8, 4.0) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.43, 1.0]   # clipped at 0 at startup


def test_pick_has_no_distance_bound_holds():
    assert nearest_pick([0.0, 10.0], ["a", "b"], [4.9, 5.1]) == ["a", "b"]


def test_mark_gets_actual_frame_times_mid_window_hole():
    calls = run_mark(HOLE)
    assert calls
    bad = [(a, w) for actual, wanted, _ in calls for a, w in zip(actual, wanted, strict=True) if abs(a - w) > 1e-6]
    worst = max((abs(a - w) for a, w in bad), default=0.0)
    assert not bad, f"focus.mark got wanted times, not frame times; worst offset {worst:.2f}s"


def test_every_frame_with_a_tracker_box_gets_its_outline():
    calls = run_mark(HOLE)
    missed = sum(1 for _, _, has in calls for h in has if not h)
    assert missed == 0, f"{missed} frames with a box at their own time but none found at the time given"


def test_startup_no_clip_to_frame0_holds():
    calls = run_mark([100.8 + 0.25 * k for k in range(45)], until_s=6.0)
    actual, wanted, _ = calls[0]
    assert wanted[0] == actual[0] == 100.8
    assert len(set(actual)) == len(actual)


def test_pick_offset_can_exceed_stale_s_holds(monkeypatch):
    # the stale gate bounds the newest frame's age, not each pick: a 3.75 s hole gives a pick farther than 1.5 s from its wanted time
    ts = [100.0 + 0.25 * k for k in range(25)] + [109.75 + 0.25 * k for k in range(20)]
    grids = []
    real = A.window_frame_times

    def wft(*a, **k):
        out = real(*a, **k)
        grids.append(out)
        return out
    monkeypatch.setattr(A, "window_frame_times", wft)
    calls = run_mark(ts, until_s=13.0)
    t0 = 100.0
    wanted = [[t0 + x for x in g] for g in grids if len(g) == 8][-len(calls):]
    worst = max(abs(a - w) for (actual, _, _), want in zip(calls, wanted, strict=True) for a, w in zip(actual, want, strict=True))
    assert worst > STALE_FRAME_S


def test_crops_get_actual_frame_times():
    clk = FakeClock()
    buf, t_of = feed(clk, HOLE)
    tr = Tracks(clk, [(t, [person(7, BOX)]) for t in HOLE])
    sp = F.SessionPeople(tr, lost_s=30.0)
    sp.select_id(7, check=False)
    calls = []
    orig = sp.crops

    def rec(frames, times, label, *a, **k):
        calls.append(([t_of[f] for f in frames], list(times)))
        return orig(frames, times, label, *a, **k)
    sp.crops = rec
    loop = WatchLoop(Stub(clk, PLANS, yes=lambda q, k: 0.1), clk, buf, lambda e: None, WatchCfg(stale_s=STALE_FRAME_S), tracks=tr,
                     focus=sp, attrib="crop")
    loop.submit(f"P1: {TEXT}")
    loop.run(until_s=12.0)
    assert calls
    bad = [(a, w) for actual, wanted in calls for a, w in zip(actual, wanted, strict=True) if abs(a - w) > 1e-6]
    assert not bad, f"focus.crops got wanted times; {len(bad)} pairs differ"


# ------------------------------------------------------------------------------------------------ FrameBuffer.pick_timed
def test_pick_timed_returns_the_capture_time_of_each_nearest_frame():
    buf = FrameBuffer()
    for t, j in ((10.0, b"a"), (10.25, b"b"), (11.0, b"c")):
        buf.add(t, j)
    buf.add(10.5, b"x", keep=False)                      # not kept: windows never pick it
    want = [9.0, 10.1, 10.2, 10.6, 10.7, 12.0]
    got = buf.pick_timed(want)
    assert got == [(10.0, b"a"), (10.0, b"a"), (10.25, b"b"), (10.25, b"b"), (11.0, b"c"), (11.0, b"c")]
    assert buf.pick(want) == [j for _, j in got]
    assert FrameBuffer().pick_timed([1.0]) == []


def test_pick_timed_helper_falls_back_to_wanted_times_for_a_pick_only_stand_in():
    class Buf:
        def pick(self, times):
            return [b"f"] * len(times)
    assert LP.pick_timed(Buf(), [1.0, 2.0]) == [(1.0, b"f"), (2.0, b"f")]


def test_pick_timed_helper_honours_a_framebuffer_subclass_that_overrides_pick():
    class Buf(FrameBuffer):                             # the real store stays empty; only the overridden pick has frames
        def pick(self, times):
            return [b"f"] * len(times)
    assert LP.pick_timed(Buf(), [1.0, 2.0]) == [(1.0, b"f"), (2.0, b"f")]

    class Both(Buf):                                     # a class below it that defines pick_timed again is used as is
        def pick_timed(self, times):
            return [(t + 0.5, b"g") for t in times]
    assert LP.pick_timed(Both(), [1.0]) == [(1.5, b"g")]
    real = FrameBuffer()
    real.add(3.0, b"a")
    assert LP.pick_timed(real, [2.0]) == [(3.0, b"a")]  # the plain buffer gives the capture time


# ------------------------------------------------------------------------------------------------ F13 C4 (ported)
class SizeTracks:
    """Tracker results of two frame sizes: the result at 10.0 was computed on a 640 x 360 frame, the newest (20.0) on 360 x 640."""

    def __init__(self, frames=True):
        self.frames = frames

    def trail_since(self, t):
        return [(10.0, [{"id": 1, "box": [10, 10, 50, 90]}])]

    def latest(self):
        return {"t": 20.0, "w": 360, "h": 640, "persons": []}


class SizeTracksWithFrames(SizeTracks):
    def recent_frames(self):
        return [(10.0, np.zeros((360, 640, 3), np.uint8)), (20.0, np.zeros((640, 360, 3), np.uint8))]


def bare_loop(tracks) -> WatchLoop:
    lp = WatchLoop.__new__(WatchLoop)
    lp.tracks, lp.focus = tracks, None
    return lp


def test_c4_ground_people_size_of_frame_at_t_abs():
    people, size = bare_loop(SizeTracksWithFrames())._ground_people(10.0)
    assert people
    assert size == [640, 360], "size of the newest tracker result, not of the frame at t_abs"


def test_c4_tracker_frame_gone_uses_the_grounded_frame_not_the_newest_result():
    j = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
    people, size = bare_loop(SizeTracks())._ground_people(10.0, j)          # no recent_frames: the grounded frame's own size
    assert people and size == [640, 360]
    assert bare_loop(SizeTracks())._ground_people(10.0) == (people, None)   # no frame to measure: no size (status no_size)


# ------------------------------------------------------------------------------------------------ deterministic, frame-aligned
def moving(t: float) -> list[dict]:
    x = 20.0 + 8.0 * (t - 100.0)          # a box that moves: a box looked up at another time is drawn and cropped elsewhere
    return [person(7, (x, 40.0, x + 60.0, 150.0))]


def det_run(frame_ts: list[float], old_times: bool, monkeypatch, until_s: float = 14.0) -> dict:
    """One --deterministic run with an outlined person, crop attribution and the T79 record. `old_times`: the loop is given the
    wanted times instead of the capture times (the behaviour before T319). -> what the run produced."""
    with monkeypatch.context() as m:
        if old_times:
            m.setattr(LP, "pick_timed", lambda buf, times: list(zip(times, buf.pick(times), strict=False)))
        clk = FakeClock()
        buf, t_of = feed(clk, frame_ts)
        wanted: list[float] = []

        real_timed = buf.pick_timed

        def pick(times):
            wanted.extend(times)
            return [j for _, j in real_timed(times)]       # the stored method: no second record
        buf.pick = pick

        def pick_timed(times):
            wanted.extend(times)
            return real_timed(times)
        buf.pick_timed = pick_timed
        tr = Tracks(clk, [(t, moving(t)) for t in frame_ts])
        sp = F.SessionPeople(tr, lost_s=30.0)
        sp.select_id(7, check=False)
        marks, crops = [], []
        o_mark, o_crops = sp.mark, sp.crops

        def mark(frames, ts):
            out = o_mark(frames, ts)
            marks.append(([t_of[f] for f in frames], list(ts), [zlib.crc32(x) for x in out or []]))
            return out

        def crop(frames, ts, label, *a, **k):
            out = o_crops(frames, ts, label, *a, **k)
            crops.append(([t_of[f] for f in frames], list(ts), [zlib.crc32(x) for x in out or []]))
            return out
        sp.mark, sp.crops = mark, crop
        ev: list = []
        loop = WatchLoop(Stub(clk, PLANS, yes=lambda q, k: 0.9 if k >= 2 else 0.1), clk, buf, ev.append,
                         WatchCfg(stale_s=STALE_FRAME_S), tracks=tr, focus=sp, attrib="crop", deterministic=True)
        loop.record_p = True
        loop.submit(f"P1: {TEXT}")
        loop.run(until_s=until_s)
    timing = ("seconds", "qwen_s", "focus_ms", "attrib_s", "sentence_s", "prior_s", "second_s")
    windows = [{k: v for k, v in w.items() if k not in timing} for w in loop.windows]
    return {"events": [{k: v for k, v in e.items() if not k.endswith("_s") and not k.startswith("t_")} for e in ev],
            "marks": marks, "crops": crops, "windows": windows, "wanted": wanted}


def test_deterministic_frame_aligned_stream_gives_the_same_output_as_before(monkeypatch):
    # pass 1 on a 4 fps stream gives the wanted grid; pass 2 stores frames at exactly those times (frame-aligned)
    first = det_run([100.0 + 0.25 * k for k in range(64)], False, monkeypatch)
    grid = sorted(set(first["wanted"]))
    new = det_run(grid, False, monkeypatch)
    old = det_run(grid, True, monkeypatch)
    assert new["wanted"] == first["wanted"], "the window schedule depends on the stream; the grid run is not aligned"
    assert new["marks"] and new["crops"] and len(new["windows"]) >= 4
    for actual, given, _ in new["marks"] + new["crops"]:
        assert actual == given                       # every pick is exact: capture time == wanted time
    assert len({c for _, _, cs in new["crops"] for c in cs}) > 1     # the crops follow the moving box
    assert new == old


@pytest.mark.parametrize("off", [0.1, -0.1])
def test_lagged_stream_changes_only_the_times_given(off, monkeypatch):
    # the same windows on a stream 0.1 s off the grid: the frames picked are the same either way; only the times given differ
    first = det_run([100.0 + 0.25 * k for k in range(64)], False, monkeypatch)
    grid = sorted(set(first["wanted"]))
    lag = [grid[0]] + [t + off for t in grid[1:]]
    new = det_run(lag, False, monkeypatch)
    old = det_run(lag, True, monkeypatch)
    assert [a for a, _, _ in new["marks"]] == [a for a, _, _ in old["marks"]]
    assert all(a == g for a, g, _ in new["marks"])
    assert any(a != g for a, g, _ in old["marks"])
