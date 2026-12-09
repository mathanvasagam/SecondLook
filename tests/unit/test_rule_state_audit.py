"""Rule decision state in the watch loop: motion absence from the tracker boxes, absence rules refused without a tracker, absence and
zone state across a camera reset, a snooze and the rule's hours, the rule hours on the real clock, the snooze and hours at emit time
(also for a suppressed alert), a re-said rule keeping its tier, and absence-type rules counted as life-safety."""
from __future__ import annotations

import json
import time

from test_zone_wiring import Labels, Tracks, alerts, step, zone_loop

from secondlook.watch import loop as L
from secondlook.watch import sensitivity as S
from secondlook.watch.plan import WatchItem, parse_plan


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


class NeverBe:
    def score_yes(self, frames, q):
        raise AssertionError("an absence rule is read from the tracker")


class PlanBe:
    def __init__(self, plans, p=0.9):
        self.plans, self.p, self.asked = plans, p, []

    def plan(self, text, current):
        return parse_plan(self.plans[text], text, current)

    def score_yes(self, frames, q):
        self.asked.append(q)
        return self.p, 1 - self.p


def run(wl, clk, n, dt=2.0):
    for _ in range(n):
        clk.t += dt
        wl._window(clk.t)


def motion_loop(absent_s=10.0, scope="everyone"):
    clk, ev, tr = Clock(), [], Tracks()
    wl = L.WatchLoop(NeverBe(), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), tracks=tr)
    wl.items = [WatchItem("no motion", "Is nothing moving?", scope=scope, absent_s=absent_s, absent_kind="motion")]
    wl.labels = Labels()
    clk.t = wl.t0 + 2.0
    return wl, clk, ev, tr


def test_a_still_person_in_view_alerts_with_their_name_and_the_time():
    wl, clk, ev, tr = motion_loop()
    wl.labels.of = {3: "P1"}
    tr.cur = [{"id": 3, "box": [10, 10, 40, 90]}]
    run(wl, clk, 5)                                  # still from 4 to 12: 8 s
    assert alerts(ev) == []
    tr.cur = [{"id": 3, "box": [11, 10, 41, 90]}]   # jitter is not a move
    run(wl, clk, 1)                                  # 14: 10 s
    (a,) = alerts(ev)
    assert a["sentence"] == "P1 has not moved for 10 s." and a["person"] == "P1" and a["source"] == "tracker"


def test_a_moving_person_or_an_empty_room_never_alerts_a_motion_rule():
    wl, clk, ev, tr = motion_loop()
    for k in range(10):
        tr.cur = [{"id": 3, "box": [10 + 15 * k, 10, 40 + 15 * k, 90]}]      # walks across
        run(wl, clk, 1)
    tr.cur = []
    run(wl, clk, 10)                                                         # nobody: not "has not moved"
    assert alerts(ev) == []


def test_a_motion_rule_without_a_label_says_someone():
    wl, clk, ev, tr = motion_loop()
    tr.cur = [{"id": 8, "box": [10, 10, 40, 90]}]
    run(wl, clk, 6)
    assert [a["sentence"] for a in alerts(ev)] == ["Someone has not moved for 10 s."] and "person" not in alerts(ev)[0]


def test_absence_rules_are_refused_without_a_tracker():
    plans = {"tell me if there is no motion": json.dumps({"mode": "replace", "watch": [
        {"label": "no motion", "question": "Is nothing moving?"}], "decide": None}),
             "tell me if no one is in the room": json.dumps({"mode": "replace", "watch": [
                 {"label": "no one in the room", "question": "Is no one in the room?"}], "decide": None})}
    clk, ev = Clock(), []
    be = PlanBe(plans)
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    for text in ("tell me if there is no motion for 30 minutes", "tell me if no one is in the room for 2 hours",
                 "tell me if no one is in the room"):
        wl._instruct(text, clk.now())
    errs = [e["error"] for e in ev if e["type"] == "plan_error"]
    assert len(errs) == 3 and all("needs the person tracker" in e for e in errs) and wl.items == []
    wl.items = [WatchItem("no one in the room", "Is no one in the room?", absent_s=60.0, absent_kind="person")]
    clk.t = wl.t0 + 2.0
    run(wl, clk, 40)                                 # set directly: never asked of the proposer, never alerted
    assert be.asked == [] and alerts(ev) == []


def test_absence_time_starts_again_after_a_camera_reset():
    clk, ev, tr = Clock(), [], Tracks()
    wl = L.WatchLoop(NeverBe(), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), tracks=tr)
    wl.buf.clear = lambda: None
    wl.items = [WatchItem("no one in the room", "Is no one in the room?", absent_s=10.0, absent_kind="person")]
    clk.t = wl.t0 + 2.0
    tr.cur = [{"id": 1, "box": [0, 0, 5, 5]}]
    run(wl, clk, 1)                                  # seen at 4
    tr.cur = []
    run(wl, clk, 4)                                  # 6..12: 8 s since the last sighting
    wl.reset()                                       # another camera: its absence counts from its own first window
    run(wl, clk, 4)                                  # 14..20: 6 s on the new camera
    assert alerts(ev) == []
    run(wl, clk, 2)                                  # 24: 10 s
    assert len(alerts(ev)) == 1


def test_absence_time_starts_again_after_a_snooze_and_a_re_add():
    clk, ev, tr = Clock(), [], Tracks()
    wl = L.WatchLoop(NeverBe(), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), tracks=tr)
    it = WatchItem("no one in the room", "Is no one in the room?", absent_s=10.0, absent_kind="person")
    wl.items = [it]
    clk.t = wl.t0 + 2.0
    run(wl, clk, 4)                                  # 4..10: 6 s
    assert wl.remove_rule("no one in the room")
    wl.items = [WatchItem("no one in the room", "Is no one in the room?", absent_s=10.0, absent_kind="person")]
    run(wl, clk, 5)                                  # 12..20: 8 s since the re-add (not 16 s)
    assert alerts(ev) == []
    wl.set_pause("no one in the room", time.time() + 3600)
    wl.set_pause("no one in the room", 0.0)
    run(wl, clk, 5)
    assert alerts(ev) == []
    run(wl, clk, 1)
    assert len(alerts(ev)) == 1


def test_zone_occupancy_is_fresh_after_a_reset_and_keeps_updating_while_the_rule_is_off():
    wl, clk, ev, tr, _be = zone_loop()
    wl.buf = type("B", (Buf,), {"clear": lambda self: None})()
    wl.labels.of_track = {}
    wl._instruct("when P1 leaves the door zone", 0.0)
    wl.labels.of = {1: "P1"}
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]                     # inside the door zone
    step(wl, clk, 3)
    wl.reset()                                                        # another camera: nobody is known to be inside
    wl.labels.of = {1: "P1"}
    tr.cur = [{"id": 1, "box": [10, 10, 30, 50]}]                     # a P1 outside on the new camera has not "left"
    step(wl, clk, 3)
    assert alerts(ev) == []
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)
    wl._in_hours = lambda w, wall=None: False                         # the rule is off; P1 leaves and comes back meanwhile
    tr.cur = [{"id": 1, "box": [10, 10, 30, 50]}]
    step(wl, clk, 3)
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)
    wl._in_hours = lambda w, wall=None: True
    step(wl, clk, 3)                                                  # still inside: no exit read from a stale occupancy
    assert alerts(ev) == []
    tr.cur = [{"id": 1, "box": [10, 10, 30, 50]}]
    step(wl, clk, 3)
    assert [a["sentence"] for a in alerts(ev)] == ["P1 left the door zone."]


def test_zone_occupancy_is_not_frozen_while_every_zone_rule_is_snoozed():
    wl, clk, ev, tr, _be = zone_loop()
    wl._instruct("tell me when someone enters the door zone", 0.0)
    tr.cur = [{"id": 5, "box": [70, 20, 90, 80]}]                     # inside before the snooze
    step(wl, clk, 3)
    assert len(alerts(ev)) == 1
    wl.set_pause("enters the door zone", time.time() + 3600)
    tr.cur = []
    step(wl, clk, 3)                                                  # left while snoozed
    tr.cur = [{"id": 5, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)                                                  # came back while snoozed: no alert
    wl.set_pause("enters the door zone", 0.0)
    step(wl, clk, 3)                                                  # still inside: not a new entry
    assert len(alerts(ev)) == 1


def test_rule_hours_on_the_real_wall_clock(monkeypatch):
    """The rule's hours read the wall clock (`time.time()`) at each window: the same rule is scored inside its hours, not outside."""
    clk, ev = Clock(), []
    be = PlanBe({})
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    wl.items = [WatchItem("door", "Is someone at the door?", hours=[(9 * 60, 17 * 60)], tz_offset_min=0)]
    clk.t = wl.t0 + 2.0
    day = 86400.0 * 1000
    monkeypatch.setattr(L.time, "time", lambda: day + 8 * 3600)      # 08:00 UTC
    run(wl, clk, 3)
    assert be.asked == [] and alerts(ev) == []
    monkeypatch.setattr(L.time, "time", lambda: day + 10 * 3600)     # 10:00 UTC
    run(wl, clk, 1)
    assert be.asked == ["Is someone at the door?"] and len(alerts(ev)) == 1


class Confirm:
    min_p = 0.8
    joint_gate = True
    pairs: dict = {}  # noqa: RUF012 - a fake's empty opposite table
    calls = 0

    def __init__(self):
        self.jobs = []

    def submit(self, key, token, jpegs, times, questions, end=None):
        self.jobs.append((token, list(questions)))

    def poll(self, wait_s=0.0):
        out = [(tok, {"p_yes": [0.95] * len(qs)}, None) for tok, qs in self.jobs if self.answer]
        if self.answer:
            self.jobs = []
        return out

    answer = False


def confirmed_loop(hours=None):
    clk, ev = Clock(), []
    sc = Confirm()
    wl = L.WatchLoop(PlanBe({}), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), confirm=sc, confirm_scope="all")
    wl.items = [WatchItem("door", "Is someone at the door?", hours=hours or [], tz_offset_min=0)]
    clk.t = wl.t0 + 2.0
    return wl, clk, ev, sc


def test_an_answer_after_the_hours_closed_does_not_alert(monkeypatch):
    day = 86400.0 * 1000
    monkeypatch.setattr(L.time, "time", lambda: day + 16 * 3600 + 59 * 60)      # 16:59, inside 09:00-17:00
    wl, clk, ev, sc = confirmed_loop([(9 * 60, 17 * 60)])
    run(wl, clk, 1)
    assert sc.jobs and alerts(ev) == []
    monkeypatch.setattr(L.time, "time", lambda: day + 17 * 3600 + 60)            # the answer comes at 17:01
    sc.answer = True
    wl.poll_confirms()
    wl.finisher_drain()
    assert alerts(ev) == [] and wl.drop_stats["off_hours"] == 1


class Sup:
    def wants(self, rid):
        return True

    def check_alert(self, rid, jpegs, box, life, pre=None):
        return {"action": "suppress", "score": 0.99}


def test_a_suppressed_alert_of_a_snoozed_rule_is_dropped(monkeypatch):
    wl, clk, ev, sc = confirmed_loop()
    wl.suppressor = Sup()
    run(wl, clk, 1)
    wl.set_pause("door", time.time() + 3600)
    sc.answer = True
    wl.poll_confirms()
    assert [e for e in ev if e["type"] in ("alert", "alert_suppressed")] == [] and wl.drop_stats["paused"] == 1


def test_a_re_said_rule_keeps_its_menu_tier_unless_the_words_carry_a_cue():
    plan = json.dumps({"mode": "replace", "watch": [{"label": "someone drinks", "question": "Is someone drinking?"}],
                       "decide": None})
    be = PlanBe({"tell me when someone drinks": plan})
    clk, ev = Clock(), []
    wl = L.WatchLoop(be, clk, Buf(), ev.append, L.WatchCfg())
    wl._instruct("tell me when someone drinks", clk.now())
    assert wl.set_tier("someone drinks", "high_recall")
    wl._instruct("tell me when someone drinks", clk.now())
    assert wl.items[0].tier == "high_recall"
    wl._instruct("tell me when someone drinks, only if you are sure", clk.now())
    assert wl.items[0].tier == "high_precision"


def test_absence_type_rules_are_life_safety():
    for text in ("no one in the room for 2 hours", "P1 has not moved for 30 minutes", "nobody comes home", "no motion for an hour"):
        assert S.is_life_safety(text), text
        assert S.default_level(text) == "urgent" and S.suggest_tier(text) == "high_recall"
    assert not S.is_life_safety("someone drinks water")


def test_clear_rules_drops_the_rules_and_their_state():
    wl, clk, _ev, tr, _be = zone_loop()
    wl._instruct("when P1 leaves the door zone", 0.0)
    wl.labels.of = {1: "P1"}
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)
    assert wl._zone_rules
    wl.clear_rules()
    assert wl.items == [] and wl.decide is None and wl._zone_rules == {} and wl._zone_watch.state == {} and wl.hist == {}
