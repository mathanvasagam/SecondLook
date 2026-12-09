"""T290: the deterministic evaluation asks every offline tick (4, 6, ..., 12 s). The due rule after the stream ends, the first
check under the harness settings, the asked-tick invariant of ava_person_eval.py, the harness defaults, and the wall-clock
path unchanged."""
from __future__ import annotations

import threading
import time

import pytest
from test_determinism import Backend, Confirm, Prog
from test_watch import FakeClock, Stub
from test_watch_focus import PLANS, person

import ava_person_eval as E
import modal_attrib as A
from secondlook.watch import build as B
from secondlook.watch import focus as F
from secondlook.watch.ingest import KEEP_EVERY_S
from secondlook.watch.loop import DET_MARGIN_S, FrameBuffer, WatchCfg, WatchLoop, det_due, det_first_index

TEXT = "tell me when someone opens the door"
CLIP_S = 12.0
PEOPLE = [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]


def kept_times(n_frames: int, fps: float, keep_every_s: float, first_late_s: float = 0.0, t0: float = 100.0) -> list[float]:
    """The frames Ingest keeps (`now - last >= keep_every_s`) of an `n_frames` clip at `fps`, stamped t0 + i / fps (the first frame
    `first_late_s` late: the file open and first decode, as in logs/t252/gpu/d0_control traces, 0.011 s)."""
    out, last = [], -1e9
    for i in range(n_frames):
        t = t0 + i / fps + (first_late_s if i == 0 else 0.0)
        if t - last >= keep_every_s - 1e-12:
            out.append(round(t, 6))
            last = t
    return out


def newest_and_gap(times: list[float]) -> tuple[float, float]:
    buf = FrameBuffer()
    for t in times:
        buf.add(t, b"j")
    return buf.last_time() - buf.first_t, buf.kept_gap()


# ------------------------------------------------------------------ 1. the due rule

@pytest.mark.parametrize(("n_frames", "fps", "keep"), [
    (120, 10.0, 0.0),            # every frame kept (10 fps kept): newest 11.9, gap 0.1
    (121, 10.0, 0.0),            # newest 12.0
    (120, 10.0, KEEP_EVERY_S),   # the harness: 10 fps clip, the 0.25 s keep rule keeps every third frame: newest 11.7, gap 0.3
    (121, 10.0, KEEP_EVERY_S),   # frame 120 is kept: newest 12.0
    (48, 4.0, 0.0),              # a 4 fps kept stream of a 12 s clip: newest 11.75, gap 0.25
    (49, 4.0, 0.0),              # newest 12.0
])
@pytest.mark.parametrize("late", [0.0, 0.011, 0.03])
def test_the_last_tick_is_due_once_the_stream_has_ended(n_frames, fps, keep, late):
    newest, gap = newest_and_gap(kept_times(n_frames, fps, keep, late))
    assert det_due(CLIP_S, newest, True, gap)
    assert not det_due(CLIP_S + 2.0, newest, True, gap)          # nothing past the clip
    assert det_due(10.0, newest, True, gap) and det_due(10.0, newest, False, gap)


@pytest.mark.parametrize(("n_frames", "fps", "keep"), [(120, 10.0, 0.0), (121, 10.0, 0.0), (120, 10.0, KEEP_EVERY_S),
                                                      (121, 10.0, KEEP_EVERY_S), (48, 4.0, 0.0), (49, 4.0, 0.0)])
def test_before_the_end_the_margin_rule_is_unchanged(n_frames, fps, keep):
    newest, gap = newest_and_gap(kept_times(n_frames, fps, keep))
    for m in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        assert det_due(m, newest, False, gap) == (m <= newest - DET_MARGIN_S + 1e-9)
    assert not det_due(CLIP_S, newest, False, gap)                # 12 s is never due while frames still come


def test_the_old_final_rule_missed_the_12_s_tick():
    """The T172 rule (due at the end when m <= newest) on the harness stream: 11.689 < 12 (E1)."""
    newest, gap = newest_and_gap(kept_times(120, 10.0, KEEP_EVERY_S, 0.011))
    assert round(newest, 3) == 11.689 and round(gap, 3) == 0.3
    assert not CLIP_S <= newest + 1e-9
    assert not CLIP_S <= newest + gap + 1e-9                     # one kept frame alone misses by the stamp delay
    assert det_due(CLIP_S, newest, True, gap)


def test_kept_gap_is_the_median_gap_of_the_kept_frames():
    buf = FrameBuffer()
    assert buf.kept_gap() == 0.0
    buf.add(1.0, b"j")
    assert buf.kept_gap() == 0.0
    for t in (1.3, 1.6, 2.5, 2.8):                                 # one long gap does not move the median
        buf.add(t, b"j")
    buf.add(2.9, b"x", keep=False)                                 # frames that are not kept do not count
    assert buf.kept_gap() == pytest.approx(0.3)


# ------------------------------------------------------------------ 2. the asked set on a 12 s clip (harness settings)

STEP = E.make_parser().parse_args(["clips"]).person_check_s       # the harness grid step (2 s)


def det_run(n_frames: int, fps: float, keep: float, rule_at: float, late: float = 0.011, chunk: int = 4) -> tuple[list, Backend]:
    """A deterministic run of a whole clip: the frames Ingest keeps, the rules sent at media second `rule_at` (P1 and P2), the
    ring acknowledging every chunk, then the end of the stream (`_det_final`). -> (events, backend)."""
    frames = [(t, PEOPLE) for t in kept_times(n_frames, fps, keep, late)]
    clk = FakeClock()
    clk.t = 100.0
    tr = Prog(clk, frames)
    sp = F.SessionPeople(tr)
    buf, ev = FrameBuffer(), []
    be = Backend(0.0, 0.0)
    conf = Confirm(be)
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=conf, attrib="bac",
                     attrib_thr=B.NEW_PERSON["attrib_thr"], person_check="periodic", person_check_s=STEP,
                     rearm_s=B.NEW_PERSON["rearm_s"], person_shadow=False, deterministic=True)
    be.off = frames[0][0] - loop.t0
    for i in (7, 9):
        sp.select_id(i, check=False)
    th = threading.Thread(target=loop._det_loop, args=(threading.Event(),), daemon=True)
    th.start()
    sent = False
    for i in range(0, len(frames), chunk):
        part = frames[i:i + chunk]
        for t, _ in part:
            buf.add(t, b"j")
        newest = part[-1][0]
        tr.limit = newest
        clk.t = newest
        sp.sync()
        if not sent and newest >= 100.0 + rule_at:
            clk.t = 100.0 + rule_at
            for who in ("P1", "P2"):
                loop.submit(f"{who}: {TEXT}")
            clk.t = newest
            loop._apply_pending()
            sent = True
        conf.pusher.until = newest - loop.t0
        time.sleep(0.004)
    loop._det_final.set()
    th.join(30)
    assert not th.is_alive()
    return ev, be


@pytest.mark.parametrize(("n_frames", "keep"), [(120, KEEP_EVERY_S), (121, KEEP_EVERY_S), (120, 0.0)])
def test_the_harness_asks_every_offline_tick_of_a_12_s_clip(n_frames, keep):
    ev, be = det_run(n_frames, 10.0, keep, E.DET_RULE_AT_S)
    asked = E.asked_ticks([e for e in ev if e["type"] == "person_check"], {"P1": 1, "P2": 2})
    assert asked == {"P1": [4.0, 6.0, 8.0, 10.0, 12.0], "P2": [4.0, 6.0, 8.0, 10.0, 12.0]}
    assert A.tick_times(CLIP_S) == [4.0, 6.0, 8.0, 10.0, 12.0]
    inv = E.tick_invariant(asked, A.tick_times(CLIP_S))
    assert inv["missing"] == [] and inv["extra"] == []
    assert not [e for e in ev if e["type"] in ("det_wait_timeout", "person_check_error", "person_check_skipped")]
    assert sorted(be.calls) == sorted(set(be.calls))               # each (person, tick) once


def test_the_old_rule_time_misses_the_4_s_tick():
    """--rule-at 3.0 (the T95 default) + the 1.5 s settle: the first check is at 6 s; the invariant names the 4 s ticks."""
    ev, _ = det_run(120, 10.0, KEEP_EVERY_S, 3.0)
    asked = E.asked_ticks([e for e in ev if e["type"] == "person_check"], {"P1": 1, "P2": 2})
    inv = E.tick_invariant(asked, A.tick_times(CLIP_S))
    assert inv["missing"] == [["P1", 4.0], ["P2", 4.0]] and inv["extra"] == []


def test_the_deterministic_rule_time_lands_on_the_4_s_tick_with_room_on_both_sides():
    """The first check index of a rule sent at DET_RULE_AT_S: 2 (4 s) for any arrival from 0.5 s to 2.5 s media."""
    for arr in (E.DET_RULE_AT_S - 0.4, E.DET_RULE_AT_S, E.DET_RULE_AT_S + 0.4):
        assert det_first_index(arr, STEP) * STEP == A.DENSE_START_S


# ------------------------------------------------------------------ 3. the invariant

def test_tick_invariant_counts_missing_and_extra_pairs():
    inv = E.tick_invariant({"P1": [6.0, 8.0, 10.0], "P2": [4.0, 6.0, 8.0, 10.0, 12.0, 14.0]}, [4.0, 6.0, 8.0, 10.0, 12.0])
    assert inv["missing"] == [["P1", 4.0], ["P1", 12.0]] and inv["extra"] == [["P2", 14.0]]
    assert E.tick_invariant({"P1": []}, [4.0, 6.0])["missing"] == [["P1", 4.0], ["P1", 6.0]]


def test_asked_ticks_reads_each_label_once_per_tick_and_keeps_people_never_asked():
    checks = [{"person": "P1", "t": 4.0}, {"person": "P1", "t": 4.0}, {"person": "P2", "t": 6.0000001}, {"person": "P3", "t": 4.0}]
    assert E.asked_ticks(checks, {"P1": 1, "P2": 2, "P4": 5}) == {"P1": [4.0], "P2": [6.0], "P4": []}


def test_tick_totals_and_report_lines():
    per_clip = [{"ticks": {"offline": [4.0, 6.0], "asked": {"P1": [4.0, 6.0]}, "missing": [], "extra": []}},
                {"ticks": {"offline": [4.0, 6.0], "asked": {"P1": [6.0, 8.0]}, "missing": [["P1", 4.0]], "extra": [["P1", 8.0]]}},
                {"failed": "x"}, {"hit": False}]
    tt = E.tick_totals(per_clip)
    assert tt == {"clips": 2, "pairs": 4, "missing": 1, "extra": 1, "clips_missing": 1}
    lines = E.tick_lines("pair", tt)
    assert lines[0].startswith("## Asked ticks (pair): 2 clips, offline (person, tick) pairs 4, missing 1 (in 1 clips), extra 1")
    assert lines[1].startswith("WARNING:")
    assert not E.tick_lines("pair", {**tt, "missing": 0, "clips_missing": 0})[1:]
    assert E.tick_lines("pair", None) == []


# ------------------------------------------------------------------ 4. harness defaults = the frozen live configuration

def test_harness_defaults_are_the_live_person_defaults():
    import modal_live
    a = E.make_parser().parse_args(["clips"])
    assert (a.attrib, a.person_check, a.attrib_thr, a.rearm_s, a.person_shadow) == (
        B.NEW_PERSON["attrib"], B.NEW_PERSON["person_check"], B.NEW_PERSON["attrib_thr"], B.NEW_PERSON["rearm_s"],
        B.NEW_PERSON["person_shadow"])
    argv = list(modal_live.LIVE_ARGV)
    live = {k: argv[argv.index(f) + 1] for k, f in (("attrib", "--attrib"), ("person_check", "--person-check"),
                                                   ("attrib_thr", "--attrib-thr"), ("rearm_s", "--rearm-s"))}
    assert live == {"attrib": a.attrib, "person_check": a.person_check, "attrib_thr": f"{a.attrib_thr:g}", "rearm_s": f"{a.rearm_s:g}"}
    assert a.deterministic and E.rule_at(a) == E.DET_RULE_AT_S
    b = E.make_parser().parse_args(["clips", "--no-deterministic"])
    assert E.rule_at(b) == E.WALL_RULE_AT_S == 3.0                # the wall-clock harness sends its rules as before
    assert E.rule_at(E.make_parser().parse_args(["clips", "--rule-at", "2.7"])) == 2.7


# ------------------------------------------------------------------ 5. the wall-clock path is unchanged

class WallBackend:
    """P2 does the action between media 5.5 and 8.5 s and 13 and 15 s, P1 between 9 and 10 s; `off` = loop seconds of media 0."""

    def __init__(self) -> None:
        self.off, self.calls = 0.0, []

    def attrib(self, t_end, phrase, people, size, timeout=0.0):
        scope = next(iter(people))
        media = round(t_end - self.off, 6)
        self.calls.append((scope, media))
        on = (5.5 <= media <= 8.5 or 13.0 <= media <= 15.0) if scope == "P2" else 9.0 <= media <= 10.0
        return {"p_yes": {scope: 0.95 if on else 0.05}, "attrib_s": 0.01}


def wall_run() -> tuple[list, list]:
    """The wall-clock (live, lv-live) path on a fixed stream: 4 fps frames of a 20 s clip, the clock advancing with them,
    `person_check_tick` after every frame, then the run ends. -> (person checks, alerts) as rounded tuples."""
    frames = [(100.0 + 0.25 * k, PEOPLE) for k in range(80)]
    clk = FakeClock()
    clk.t = 100.0
    tr = Prog(clk, frames)
    sp = F.SessionPeople(tr)
    buf, ev = FrameBuffer(), []
    be = WallBackend()
    conf = Confirm(be)
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=conf, attrib="bac",
                     attrib_thr=0.8, person_check="periodic", person_check_s=2.0, rearm_s=4.0, person_shadow=False,
                     deterministic=False)
    for i in (7, 9):
        sp.select_id(i, check=False)
    sent = False
    for t, _ in frames:
        buf.add(t, b"j")
        tr.limit = t
        clk.t = t + 0.05
        sp.sync()
        if not sent and t >= 103.0:
            for who in ("P1", "P2"):
                loop.submit(f"{who}: {TEXT}")
            loop._apply_pending()
            sent = True
        conf.pusher.until = t - loop.t0
        loop.person_check_tick()
        for f in list(loop._pc_inflight.values()):
            f.result(5)
    loop._det_final.set()
    checks = [(e["person"], round(e["t"], 3), round(e["t_end"], 3), e["p_yes"]) for e in ev if e["type"] == "person_check"]
    alerts = [(e["person"], round(e["t"], 3), e["p_yes"]) for e in ev if e["type"] == "alert"]
    return checks, alerts


# Recorded by running `wall_run` on the code before T290 (commit 273878a, cache/t290/wall_golden.py, not committed).
WALL_CHECKS = [("P1", 4.05, 3.0, 0.05), ("P2", 4.05, 3.0, 0.05), ("P1", 6.05, 6.0, 0.05), ("P2", 6.05, 6.0, 0.95),
               ("P1", 8.05, 8.0, 0.05), ("P2", 8.05, 8.0, 0.95), ("P1", 10.05, 10.0, 0.95), ("P2", 10.05, 10.0, 0.05),
               ("P1", 12.05, 12.0, 0.05), ("P2", 12.05, 12.0, 0.05), ("P1", 14.05, 14.0, 0.05), ("P2", 14.05, 14.0, 0.95),
               ("P1", 16.05, 16.0, 0.05), ("P2", 16.05, 16.0, 0.05), ("P1", 18.05, 18.0, 0.05), ("P2", 18.05, 18.0, 0.05)]
WALL_ALERTS = [("P2", 6.0, 0.95), ("P1", 10.0, 0.95)]


def test_wall_clock_decisions_are_those_of_the_code_before_t290():
    checks, alerts = wall_run()
    assert checks == WALL_CHECKS
    assert alerts == WALL_ALERTS
