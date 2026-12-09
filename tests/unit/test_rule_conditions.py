"""Rule time conditions and sensitivity tiers inside the watch loop (loop.py with watch/temporal.py and watch/sensitivity.py)."""
from __future__ import annotations

import json

import pytest

from secondlook.watch import loop as L
from secondlook.watch import sensitivity as S
from secondlook.watch.plan import WatchItem, parse_plan, rule_id


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1e-6)


class Buf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"

    def last_time(self):
        return None


class Be:
    def __init__(self, p=0.9, plans=None):
        self.p, self.plans, self.asked = p, plans or {}, []

    def score_yes(self, frames, q):
        self.asked.append(q)
        return self.p, 1 - self.p

    def plan(self, text, current):
        return parse_plan(self.plans[text], text, current)


def alerts(ev):
    return [e for e in ev if e["type"] == "alert"]


def run_windows(wl, clk, n, step=2.0):
    for _ in range(n):
        clk.t += step
        wl._window(clk.t)


def test_hold_delays_the_alert_until_the_run_lasts():
    clk, ev, be = Clock(), [], Be(0.9)
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    wl.items = [WatchItem("someone lying on the floor", "Is someone lying on the floor?", hold_s=12.0)]
    clk.t = wl.t0 + 2.0                       # windows end at 4, 6, 8, ... loop seconds
    run_windows(wl, clk, 5)                   # ends 4..12: the run (from 2, one STEP_S before its first end) is 2..10 s long
    assert alerts(ev) == []
    run_windows(wl, clk, 1)                   # end 14: 12 s (temporal.held_for = tick.run_seconds)
    assert len(alerts(ev)) == 1


def test_without_hold_need_yes_alone_decides():
    clk, ev, be = Clock(), [], Be(0.9)
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    wl.items = [WatchItem("someone drinking", "Is someone drinking?")]
    clk.t = wl.t0 + 2.0
    run_windows(wl, clk, 1)
    assert len(alerts(ev)) == 1


class Tracks:
    def __init__(self):
        self.cur = []

    def persons(self):
        return list(self.cur)

    def latest(self):
        return {"persons": list(self.cur)}


class NeverBe:
    def score_yes(self, frames, q):
        raise AssertionError("an absence rule is read from the tracker")


def test_absence_with_time_counts_from_last_sighting():
    clk, ev, tr = Clock(), [], Tracks()
    wl = L.WatchLoop(NeverBe(), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), tracks=tr)
    wl.items = [WatchItem("no one in the room", "Is no one in the room?", absent_s=10.0, absent_kind="person")]
    clk.t = wl.t0 + 2.0
    tr.cur = [{"id": 1, "box": [0, 0, 5, 5]}]
    run_windows(wl, clk, 2)                   # seen at 4 and 6
    tr.cur = []
    run_windows(wl, clk, 4)                   # gone at 8..14: 8 s since the last sighting
    assert alerts(ev) == []
    run_windows(wl, clk, 1)                   # 16: 10 s
    assert len(alerts(ev)) == 1
    assert L.is_absence_rule(WatchItem("no motion", "Is nothing moving?", absent_s=60.0))


def test_rule_outside_its_hours_is_not_scored():
    clk, ev, be = Clock(), [], Be(0.9)
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    it = WatchItem("someone at the door", "Is someone at the door?", hours=[(0, 1)], tz_offset_min=0)
    wl.items = [it]
    wl._in_hours = lambda w, wall=None: False          # the window is closed now
    clk.t = wl.t0 + 2.0
    run_windows(wl, clk, 3)
    assert be.asked == [] and alerts(ev) == [] and "someone at the door" not in wl.hist


def test_in_hours_uses_rule_time_zone():
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg())
    it = WatchItem("x", "Is x?", hours=[(23 * 60, 6 * 60)], tz_offset_min=-330)
    midnight_utc = 86400.0 * 100
    assert wl._in_hours(it, wall=midnight_utc)                      # 05:30 in India: inside 23:00-06:00
    assert wl._in_hours(it, wall=midnight_utc - 7 * 3600) is False  # 22:30 local
    assert wl._in_hours(it, wall=midnight_utc - 6 * 3600) is True   # 23:30 local
    assert wl._in_hours(it, wall=midnight_utc + 3 * 3600) is False  # 08:30 local
    assert wl._in_hours(WatchItem("y", "Is y?"))


class Confirm:
    min_p = 0.8
    joint_gate = True


@pytest.mark.parametrize("tier,min_p,joint", [("", 0.8, True), ("balanced", 0.8, True), ("high_recall", 0.6, True),
                                              ("high_precision", 0.8, False)])
def test_gates_follow_the_rule_tier(tier, min_p, joint):
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg(need_yes=1), confirm=Confirm())
    wl.items = [WatchItem("r", "Is r?", tier=tier)]
    g = wl._gates("r")
    assert g.min_p == pytest.approx(min_p) and g.joint == joint


def test_gates_with_calibrator_in_shadow_mode(tmp_path):
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg(need_yes=1), confirm=Confirm())
    it = WatchItem("r", "Is r?")
    wl.items = [it]
    wl.calibrator = S.Calibrator(tmp_path / "c.json", mode="shadow")
    for _ in range(4):
        wl.calibrator.rate(wl.rule_id(it), "false")
    g = wl._gates("r")
    assert g.min_p == 0.8 and g.shadow_min_p > 0.8
    assert wl.rule_id(it) == rule_id("Is r?", "everyone", "")


def test_need_yes_follows_tier():
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg(need_yes=1))
    assert wl._need_yes(WatchItem("a", "a?", tier="high_precision")) == 2
    assert wl._need_yes(WatchItem("a", "a?", tier="balanced")) == 1
    assert wl._need_yes(None) == 1


def test_instruction_carries_time_and_tier_to_the_rule():
    plan = json.dumps({"mode": "replace", "watch": [{"label": "someone falls", "question": "Is someone falling?"}], "decide": None})
    be = Be(plans={"tell me when someone falls": plan})
    clk, ev = Clock(), []
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg())
    wl.tz_offset_min = -330
    wl._instruct("tell me when someone falls between 11 PM and 6 AM", clk.now())
    it = wl.items[0]
    assert it.hours == [(23 * 60, 6 * 60)] and it.tier == "high_recall" and it.tz_offset_min == -330
    ins = next(e for e in ev if e["type"] == "instruction")
    assert ins["conditions"]["someone falls"]["tier"] == "high_recall" and ins["time_notes"]
    w = wl.state()["watch"][0]
    assert w["tier"] == "high_recall" and w["hours"] == [[23 * 60, 6 * 60]]


def test_strict_cue_sets_high_precision_and_is_not_planned():
    plan = json.dumps({"mode": "replace", "watch": [{"label": "someone drinks", "question": "Is someone drinking?"}],
                       "decide": None})
    be = Be(plans={"tell me when someone drinks": plan})
    clk, ev = Clock(), []
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg())
    wl._instruct("tell me when someone drinks, only if you are sure", clk.now())
    assert wl.items[0].tier == "high_precision"


def test_hold_on_the_while_path_asks_one_confirm_at_the_end_of_the_hold():
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg(need_yes=1), confirm=Confirm(), policy="while")
    it = WatchItem("r", "Is r?", hold_s=8.0)
    h = []
    due = []
    for end in (4.0, 6.0, 8.0, 10.0):
        h.append((end, 0.9, 0.1))
        due.append(wl._candidate("r", h, end, it))
    assert due == [False, False, False, True]         # 8 s reached at end 10 (run from 2); a pending confirm supersedes per key
    wl._emitted("r", 10.0)                            # the alert went out: disarmed until REARM_NO no windows
    h.append((12.0, 0.9, 0.1))
    assert wl._candidate("r", h, 12.0, it) is False
