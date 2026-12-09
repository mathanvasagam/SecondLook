"""T175: determinism, part 2. SAM stepping cadence (server), the box of a check (client), re-arm per (rule, person), the label-timing
tolerance of the scorer, and `--pc-smooth`. No GPU, no Modal, no network."""
from __future__ import annotations

import itertools
import time
import types

import pytest
from test_ava_person_eval import E, gt_clip
from test_confirm_t163 import fresh_module
from test_determinism import FRAMES, Prog
from test_watch import FakeClock, Stub
from test_watch_confirm import _SamModel
from test_watch_focus import PLANS, Tracks, person

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch import loop as L
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchLoop

# E = scripts/ava_person_eval.py, as test_ava_person_eval imports it (that module puts scripts/ on the path)

# ------------------------------------------------------------------------------------------------ 1. SAM cadence (server)
def stepped_times(max_lag_s: float, chunk: int) -> list[float]:
    """The frame times SAM steps for one person, when the ring receives 41 frames (0.1 s apart) `chunk` frames at a time and the
    stepper runs `step_once` until it is idle after each push."""
    rings = C.SessionRings()
    keeper = C.FocusKeeper(rings, C.ModelGate(), _SamModel(), period_s=0.25, max_lag_s=max_lag_s)
    out: list[float] = []
    keeper.sink = lambda o: out.append(o["t"])
    frames = [(round(0.1 * k, 3), b"j") for k in range(41)]
    rings.push("s", frames[:1])
    keeper.start("s", "P1", 0.0, [10, 10, 50, 90], (100, 100))
    for i in range(1, len(frames), chunk):
        rings.push("s", frames[i:i + chunk])
        while keeper.step_once():
            pass
    return out


def test_server_flag_removes_the_backlog_limit(monkeypatch):
    mv = fresh_module(monkeypatch)
    assert mv.SAM_DET is False and mv.sam_max_lag_s(False, 1.0) == 1.0          # live: unchanged
    assert mv.sam_max_lag_s(True, 1.0) == float("inf")
    assert fresh_module(monkeypatch, LV_SAM_DET="1").SAM_DET is True


def test_deterministic_stepping_visits_every_frame_of_the_cadence_whatever_the_push_chunking():
    runs = [stepped_times(float("inf"), c) for c in (1, 5, 11, 40)]
    assert runs[0] == runs[1] == runs[2] == runs[3]
    ts = runs[0]
    assert ts[0] == 0.0 and ts[-1] >= 3.8                                         # the whole clip, from the seed frame on
    gaps = [b - a for a, b in itertools.pairwise(ts)]
    assert min(gaps) >= 0.25 - 1e-6 and max(gaps) <= 0.3 + 1e-6                   # the first frame at least one period later


def test_live_stepping_skips_a_backlog_and_depends_on_the_push_chunking():
    one_batch, small = stepped_times(1.0, 40), stepped_times(1.0, 1)
    assert one_batch != small and len(one_batch) < len(small)                    # newest-frame skipping: the same clip, other frames


# ------------------------------------------------------------------------------------------------ 1b. the box of a check (client)
class HistSam:
    """Client side of SAM: the received records of one person, oldest first."""

    def __init__(self) -> None:
        self.hist: list[dict] = []

    def focus_start(self, person, t, box, size=None) -> None:
        pass

    def focus_stop(self, person) -> None:
        pass

    def focus_history(self, person):
        return list(self.hist)

    def focus_latest(self, person):
        return self.hist[-1] if self.hist else None

    def put(self, t: float, x: float) -> None:
        self.hist.append({"t": t, "box": [x, 40.0, x + 60.0, 150.0], "score": 0.9, "recv": time.monotonic()})


def sam_session():
    clk = FakeClock()
    clk.t = 110.0
    sam = HistSam()
    sp = F.SessionPeople(Tracks(clk, [(100.0 + 0.25 * k, [person(1, (20, 40, 80, 150))]) for k in range(40)]), sam=sam,
                         sam_t0=lambda: 100.0, sam_primary=True)
    sp.select_id(1)
    return sam, sp


def test_check_waits_for_the_sam_record_that_closes_its_time():
    sam, sp = sam_session()
    sam.put(5.0, 100.0)
    sam.put(5.25, 110.0)                                       # the newest record is 0.25 s behind the check at 105.5
    assert not sp.det_ready(105.5)                             # a record of a frame up to 105.5 (the one at 105.5) may still come
    sam.put(5.5, 120.0)
    assert sp.det_ready(105.5)                                 # the next record is at least 0.25 s later: none is missing now


def test_box_at_the_check_time_does_not_change_when_later_records_arrive():
    sam, sp = sam_session()
    for t, x in ((5.0, 100.0), (5.25, 110.0), (5.5, 120.0)):
        sam.put(t, x)
    assert sp.det_ready(105.5)
    before = sp._sam_primary_box("P1", 105.5, upto=105.5)
    assert before == [120.0, 40.0, 180.0, 150.0]               # the record of the check's own frame
    sam.put(5.75, 300.0)                                       # arrives after the check was decided: not used by it
    assert sp._sam_primary_box("P1", 105.5, upto=105.5) == before


# ------------------------------------------------------------------------------------------------ 3. re-arm per (rule, person)
def fake_loop(thr: float = 0.8, rearm: float = 4.0):
    import threading
    return types.SimpleNamespace(attrib_thr=thr, rearm_s=rearm, _plock=threading.RLock(), _pc_state={})


def test_person_rule_labels_carry_the_person():
    plan = types.SimpleNamespace(mode="replace", decide=None,
                                 watch=[types.SimpleNamespace(label="person reading", question="Is someone reading?", scene_q=None, scope=None)])
    WatchLoop._scope_plan(plan, "P2")
    assert plan.watch[0].label == "person reading (P2)" and plan.watch[0].scope == "P2"


def test_an_alert_of_another_person_does_not_disarm_the_rule():
    lp = fake_loop()
    def decide(label, t, p):
        return WatchLoop._pc_decide(lp, label, t, p)

    assert decide("reading (P1)", 3.5, 0.98) is True
    assert decide("reading (P2)", 5.5, 0.98) is True                          # P1's alert did not block P2
    assert decide("reading (P1)", 5.6, 0.99) is False                         # P1's own earlier alert still holds P1 ...
    assert decide("reading (P1)", 9.9, 0.99) is False                         # ... while p stays above the threshold (no re-arm timer runs)
    assert decide("reading (P1)", 10.0, 0.1) is False                         # p drops: the below-threshold timer starts
    assert decide("reading (P1)", 14.0, 0.1) is False                         # (re-armed at 4 s)
    assert decide("reading (P1)", 14.5, 0.99) is True
    assert decide("reading (P2)", 14.6, 0.99) is False                        # P2 never went below: still disarmed


# ------------------------------------------------------------------------------------------------ 4. label-timing tolerance
def test_label_lead_is_off_by_default_and_applies_to_every_arm():
    gt = gt_clip()                                              # span 4.5-7.5, slack 1.0: opens at 3.5
    assert E.classify_alert(3.0, gt) == "false" and E.classify_alert(3.0, gt, lead=1.0) == "right"
    assert E.classify_alert(2.4, gt, lead=1.0) == "false" and E.classify_alert(8.6, gt, lead=1.0) == "false"   # the end is unchanged
    assert not E.score_clip([3.0], gt)["hit"] and E.score_clip([3.0], gt, lead=1.0)["hit"]
    pair, pair_l = (E.score_pair([(3.0, "P1")], gt, "P1", "P2", 2, [], lead=x) for x in (0.0, 1.0))
    assert (pair["right"], pair["false"], pair["hit"]) == (0, 1, False) and (pair_l["right"], pair_l["false"], pair_l["hit"]) == (1, 0, True)
    other, other_l = (E.score_other([3.0], gt, 2, [], lead=x) for x in (0.0, 1.0))
    assert other["during_target"] == 0 and other_l["during_target"] == 1
    wrong, wrong_l = (E.score_pair([(3.0, "P2")], gt, "P1", "P2", 2, [], lead=x) for x in (0.0, 1.0))
    assert wrong["wrong_during_target"] == 0 and wrong_l["wrong_during_target"] == 1


def test_label_lead_is_written_into_the_report():
    md = E.report_md([], {}, 1.0, 1.0, 3)
    assert "label lead 1 s" in md and "3 instant(s)" in md
    assert "label lead" not in E.report_md([], {})                               # default: the report is as before


# ------------------------------------------------------------------------------------------------ 5. --pc-smooth
class Pusher:
    until = None


def smooth_loop(k: int | None):
    clk = FakeClock()
    clk.t = 100.0
    tr = Prog(clk, FRAMES)
    tr.limit = 200.0
    sp = F.SessionPeople(tr)
    buf, ev = FrameBuffer(), []
    for t, _ in FRAMES:
        buf.add(t, b"j")
    loop = WatchLoop(Stub(clk, PLANS), clk, buf, ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=types.SimpleNamespace(pusher=Pusher()),
                     attrib="bac", attrib_thr=0.8, person_check="periodic", person_check_s=2.0, rearm_s=4.0, person_shadow=False,
                     deterministic=True, pc_smooth=k)
    sp.select_id(7, check=False)
    sp.select_id(9, check=False)
    return loop, ev


def run_check(loop, ps: list[float], end: float = 10.0):
    asked: list[float] = []

    def call(t_end, phrase, people, size):
        asked.append(round(t_end, 4))
        assert people["P1"][-1][0] == round(t_end, 3)                 # the boxes of an instant end at that instant
        return {"p_yes": {"P1": ps[len(asked) - 1]}, "attrib_s": 0.5}

    people, size = loop.focus.attrib_tracks(loop.t0, end, causal=True)
    loop._pc_request(call, end, end, "P1", "reading", ["reading (P1)"], {"P1": people["P1"]}, size, media=end)
    return asked


def test_pc_smooth_is_off_by_default_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv(L.SMOOTH_ENV, raising=False)
    assert smooth_loop(None)[0].pc_smooth == 1
    monkeypatch.setenv(L.SMOOTH_ENV, "3")
    assert smooth_loop(None)[0].pc_smooth == 3 and smooth_loop(2)[0].pc_smooth == 2
    with pytest.raises(ValueError):
        smooth_loop(0)


def test_pc_smooth_one_is_the_single_request_of_before():
    loop, ev = smooth_loop(1)
    assert run_check(loop, [0.5]) == [10.0]
    (e,) = [x for x in ev if x["type"] == "person_check"]
    assert e["p_yes"] == 0.5 and "p_parts" not in e and e["attrib_s"] == 0.5 and e["boxes"]     # boxes: the T175 event field


def test_pc_smooth_scores_k_instants_over_the_last_second_and_uses_the_mean():
    loop, ev = smooth_loop(3)
    assert run_check(loop, [0.9, 0.3, 0.0]) == [10.0, 9.6667, 9.3333]
    (e,) = [x for x in ev if x["type"] == "person_check"]
    assert e["p_yes"] == 0.4 and e["p_parts"] == [0.9, 0.3, 0.0] and e["attrib_s"] == 1.5
    assert not [x for x in ev if x["type"] == "alert"]                  # the mean .4 is below the threshold although one part is .9


def test_pc_smooth_mean_decides_the_alert():
    loop, ev = smooth_loop(2)
    run_check(loop, [0.9, 0.9])
    assert [x["p_yes"] for x in ev if x["type"] == "person_check"] == [0.9]
    assert loop._pc_state["reading (P1)"]["armed"] is False             # 0.9 >= 0.8: the check fired


def test_pc_smooth_leaves_out_an_instant_without_enough_frames():
    loop, _ = smooth_loop(3)
    assert run_check(loop, [0.2, 0.2, 0.2], end=1.2) == [1.2]           # 0.87 s and 0.53 s: under ATTRIB_MIN_S of frames
