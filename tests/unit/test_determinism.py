"""T172: deterministic periodic person checks. The same video stream, fed with different timing (loop start, chunking,
acknowledgement lag, answer latency, tracker lag), gives identical checks and alerts; pieces of the mechanism."""
from __future__ import annotations

import threading
import time

from test_watch import FakeClock, Stub
from test_watch_focus import PLANS, Sam, Tracks, person

from secondlook.watch import focus as F
from secondlook.watch.loop import (
    DET_SETTLE_S,
    FrameBuffer,
    WatchCfg,
    WatchLoop,
    det_first_index,
    det_grid_time,
)

TEXT = "tell me when someone opens the door"
FRAMES = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)]


class Prog(Tracks):
    """Tracker stand-in whose frames appear by `limit` (the newest frame it has processed), not by the clock."""
    limit = -1.0

    def _seen(self):
        return [(t, p) for t, p in self.frames if t <= self.limit]


class Backend:
    """The model: P2 does the action between media seconds 5.5 and 8.5, P1 never. `off` = loop seconds of the first frame."""

    def __init__(self, off: float, delay_s: float) -> None:
        self.off, self.delay_s, self.calls = off, delay_s, []

    def attrib(self, t_end, phrase, people, size, timeout=0.0):
        time.sleep(self.delay_s)
        scope = next(iter(people))
        media = round(t_end - self.off, 6)
        self.calls.append((scope, media))
        return {"p_yes": {scope: 0.95 if scope == "P2" and 5.5 <= media <= 8.5 else 0.05}, "attrib_s": 0.01}


class Pusher:
    until = None


class Confirm:
    def __init__(self, backend) -> None:
        self.backend, self.pusher = backend, Pusher()


def run_stream(t0: float, chunk: int, lag_chunks: int, delay_s: float, arrive_s: float = 3.0, plan_wait_s: float = 0.0) -> tuple:
    """Feed FRAMES in chunks of `chunk` frames; the ring acknowledges `lag_chunks` chunks late; the instructions arrive at
    media second `arrive_s`; the loop started at clock `t0`. -> (events, backend)."""
    clk = FakeClock()
    clk.t = t0
    tr = Prog(clk, FRAMES)
    sp = F.SessionPeople(tr)
    buf, ev = FrameBuffer(), []
    be = Backend(100.0 - t0, delay_s)
    conf = Confirm(be)
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=conf, attrib="bac",
                     attrib_thr=0.8, person_check="periodic", person_check_s=2.0, rearm_s=4.0, person_shadow=False,
                     deterministic=True)
    for i in (7, 9):
        sp.select_id(i, check=False)
    th = threading.Thread(target=loop._det_loop, args=(threading.Event(),), daemon=True)
    th.start()
    newest_hist: list[float] = []
    sent = False
    for i in range(0, len(FRAMES), chunk):
        part = FRAMES[i:i + chunk]
        for t, _ in part:
            buf.add(t, b"j")
        newest = part[-1][0]
        newest_hist.append(newest)
        tr.limit = newest
        clk.t = newest
        sp.sync()
        if not sent and newest >= 100.0 + arrive_s:
            clk.t = 100.0 + arrive_s
            for who in ("P1", "P2"):
                loop.submit(f"{who}: {TEXT}")
            clk.t = newest
            time.sleep(plan_wait_s)
            loop._apply_pending()
            sent = True
        if len(newest_hist) > lag_chunks:
            conf.pusher.until = newest_hist[-1 - lag_chunks] - t0
        time.sleep(0.004)
    conf.pusher.until = newest_hist[-1] - t0
    loop._det_final.set()
    th.join(30)
    assert not th.is_alive()
    return ev, be


def signature(ev: list) -> tuple[list, list]:
    checks = [(e["person"], e["t_end"], e["p_yes"]) for e in ev if e["type"] == "person_check"]
    alerts = [(e["person"], e["t"], e["p_yes"]) for e in ev if e["type"] == "alert"]
    return checks, alerts


def test_same_stream_different_timing_gives_identical_decisions():
    runs = [run_stream(100.0, 1, 0, 0.0), run_stream(99.6, 8, 1, 0.01, arrive_s=3.4, plan_wait_s=0.05),
            run_stream(100.5, 20, 2, 0.03, arrive_s=2.8)]
    sigs = [signature(ev) for ev, _ in runs]
    assert sigs[0] == sigs[1] == sigs[2]
    checks, alerts = sigs[0]
    assert alerts == [("P2", 6.0, 0.95)]                       # the first grid time inside the action, in media seconds
    assert [t for p, t, _ in checks if p == "P1"] == [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]      # T290: 20.0 at the end
    assert [t for p, t, _ in checks if p == "P2"] == [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    for ev, be in runs:
        assert not [e for e in ev if e["type"] in ("person_check_skipped", "det_wait_timeout", "person_check_error")]
        assert sorted(be.calls) == sorted(set(be.calls))        # every check asked exactly once


def test_final_drain_checks_the_last_grid_times_up_to_the_newest_frame():
    ev, _ = run_stream(100.0, 4, 1, 0.0)
    ends = [e["t_end"] for e in ev if e["type"] == "person_check" and e["person"] == "P1"]
    # T290: 20.0 lies within one kept-frame interval (0.25 s) after the last frame (19.75), as 12.0 after 11.9 on a dev clip
    assert ends[-1] == 20.0 and max(t for t, _ in FRAMES) - 100.0 == 19.75
    assert not [e for e in ev if e["type"] == "det_wait_timeout"]      # the check past the last frame waits for that frame only


def test_a_slow_answer_does_not_skip_the_next_check():
    ev, be = run_stream(100.0, 1, 0, 0.12)                       # an answer takes longer than a grid step of frames
    assert len([c for c in be.calls if c[0] == "P2"]) == 8                # 6, 8, ..., 20 s (T290: 20 s at the end)
    assert not [e for e in ev if e["type"] == "person_check_skipped"]


def test_first_check_index_follows_the_arrival_not_the_planning_time():
    assert det_grid_time(3, 2.0) == 6.0
    assert det_first_index(3.0, 2.0) == 3 and det_first_index(3.4, 2.0) == 3 and det_first_index(2.5, 2.0) == 2
    assert det_first_index(-1.0, 2.0) >= 1 and DET_SETTLE_S == 1.5


def test_causal_boxes_ignore_sam_records_newer_than_the_check():
    clk = FakeClock()
    clk.t = 110.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, [(100.0 + 0.25 * k, [person(1, (20, 40, 80, 150))]) for k in range(40)]), sam=sam,
                         sam_t0=lambda: 100.0, sam_primary=True)
    sam.put("P1", 5.0, (150, 40, 210, 150))                      # a SAM record of the frame at 105.0
    assert sp._sam_primary_box("P1", 105.2) == [150.0, 40.0, 210.0, 150.0]
    assert sp._sam_primary_box("P1", 105.2, upto=104.0) is None  # not yet known at 104.0
    assert sp._sam_primary_box("P1", 105.2, upto=105.0) == [150.0, 40.0, 210.0, 150.0]


def test_det_ready_waits_for_the_tracker():
    clk = FakeClock()
    tr = Prog(clk, FRAMES)
    sp = F.SessionPeople(tr)
    tr.limit = 103.0
    assert not sp.det_ready(104.0) and sp.det_ready(103.0)
