"""F19 and F18 planner reproducers (audit 2026-11-28, T347).
Each defect test asserts the CORRECT behaviour (fails on main, passes on t347).
Tests named test_pass_* are controls that pass on both main and t347.
"""
from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

import pytest

from secondlook.watch import focus as F
from secondlook.watch import live_server as L
from secondlook.watch import plan as P
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg, WatchLoop, rule_phrase

KEY = "test-key-not-secret"


@pytest.fixture(autouse=True)
def _keep_switch_interval():
    old = sys.getswitchinterval()
    yield
    sys.setswitchinterval(old)


class Silent:
    def plan(self, instruction, current):
        raise AssertionError("the model was asked")


class ChainModel:
    """The real plan_chain with a scripted model (the model answers each step as given)."""

    def __init__(self, answers):
        self.answers = answers

    def plan(self, instruction, current):
        return P.plan_chain(lambda system, user, schema, step: self.answers[step], instruction, current)


def make_loop(inner=None):
    events: list[dict] = []
    loop = WatchLoop(P.FastPlanner(inner or Silent(), log=lambda *a, **k: None), RealClock(), FrameBuffer(), events.append, WatchCfg())
    loop.add_rules = True
    return loop, events


def two_person_drinking():
    return [P.WatchItem("someone drinking (P1)", "Is the person P1 drinking?", scope="P1"),
            P.WatchItem("someone drinking (P2)", "Is the person P2 drinking?", scope="P2")]


# ---------------------------------------------------------------- claim 1: "stop watching P1 for drinking" removes both
def test_c1_fast_plan_stop_p1_removes_only_p1():
    p = P.fast_plan("stop watching P1 for drinking", ["someone drinking (P1)", "someone drinking (P2)"])
    assert [w.label for w in p.watch] == ["someone drinking (P1)"]


def test_c1_loop_stop_p1_keeps_p2_rule():
    loop, events = make_loop()
    loop.focus = SimpleNamespace(selected="P2", bound={"P1": 3, "P2": 4})
    loop.items = two_person_drinking()
    loop._instruct("stop watching P1 for drinking", 0.0)
    assert [w.label for w in loop.items] == ["someone drinking (P2)"], events[-1]


# ---------------------------------------------------------------- claim 2: unmatched remove escalates to clear
REMOVE_ANS = {"mode": '{"mode": "remove"}'}


def test_c2_plan_chain_unmatched_remove_is_not_clear():
    with pytest.raises(P.PlanError, match="nothing on the watch list matches"):
        P.plan_chain(lambda s, u, sc, step: REMOVE_ANS[step], "stop watching for the cat", ["someone drinking"])


def test_c2_loop_unmatched_remove_keeps_rules():
    loop, events = make_loop(ChainModel(REMOVE_ANS))
    loop.items = [P.WatchItem("someone drinking", "Is someone drinking?"), P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("stop watching for the cat", 0.0)
    assert [w.label for w in loop.items] == ["someone drinking", "someone sitting"], events[-1]
    assert events[-1]["type"] == "plan_error"


def test_c2_parse_plan_unmatched_remove_is_not_clear():
    with pytest.raises(P.PlanError):
        P.parse_plan('{"mode": "remove", "watch": []}', "stop watching for the cat", ["someone drinking"])


def test_pass_c2_apply_plan_unmatched_remove_raises_not_clears():
    """apply_plan itself does not escalate: an unmatched remove label is a PlanError and nothing changes."""
    items = [P.WatchItem("someone drinking", "Is someone drinking?")]
    with pytest.raises(P.PlanError):
        P.apply_plan(P.Plan("remove", [P.WatchItem("the cat", "")]), items, None)


# ---------------------------------------------------------------- claim 3: _REPLACE_CUE matches action verbs anywhere
@pytest.mark.parametrize("text", ["tell me if someone will drop a cup", "warn me if someone will drop a cup",
                                  "warn me if someone will switch on the stove"])
def test_c3_add_by_default_treats_verb_drop_switch_as_add(text):
    plan = P.Plan("replace", [P.WatchItem("x event", "Is x?")])
    P.add_by_default(plan, text, [P.WatchItem("someone sitting", "Is someone sitting?")])
    assert plan.mode == "add"


def test_c3_loop_model_replace_with_verb_drop_keeps_existing_rule():
    class Replacer:
        def plan(self, instruction, current):
            return P.Plan("replace", [P.WatchItem("someone dropping a cup", "Is someone dropping a cup?")])
    loop, events = make_loop(Replacer())
    loop.items = [P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("warn me if someone will drop a cup", 0.0)
    assert "someone sitting" in [w.label for w in loop.items], events[-1]


def test_c3_loop_model_replace_with_verb_switch_keeps_existing_rule():
    class Replacer:
        def plan(self, instruction, current):
            return P.Plan("replace", [P.WatchItem("someone switching on the stove", "Is someone switching on the stove?")])
    loop, events = make_loop(Replacer())
    loop.items = [P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("warn me if someone will switch on the stove", 0.0)
    assert "someone sitting" in [w.label for w in loop.items], events[-1]


def test_pass_c3_literal_example_goes_fast_and_adds():
    """The audit's literal example is planned by the fast path as add: the existing rule stays."""
    loop, events = make_loop()
    loop.items = [P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("tell me if someone will drop a cup", 0.0)
    assert events[-1]["mode"] == "add"
    assert [w.label for w in loop.items] == ["someone sitting", "someone will drop a cup"]


def test_pass_c3_literal_switch_example_via_fast_or_error():
    loop, events = make_loop()
    loop.items = [P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("tell me if someone will switch on the stove", 0.0)
    assert "someone sitting" in [w.label for w in loop.items], events[-1]


def test_pass_c3_inflected_drops_switches_do_not_match():
    assert not P._REPLACE_CUE.search("tell me when someone drops a cup")
    assert not P._REPLACE_CUE.search("tell me when someone switches on the stove")


def test_pass_c3_bare_switch_on_the_stove_is_not_an_instruction():
    loop, events = make_loop()
    loop.items = [P.WatchItem("someone sitting", "Is someone sitting?")]
    loop._instruct("switch on the stove", 0.0)
    assert events[-1]["type"] == "plan_error" and [w.label for w in loop.items] == ["someone sitting"]


# ---------------------------------------------------------------- claim 4: indefinite pronouns in _as_question / fast_event
def test_c4_as_question_nothing_is_moving():
    assert P._as_question("nothing is moving") != "Is someone nothing is moving?"
    assert "someone nothing" not in P._as_question("nothing is moving")


def test_c4_fast_event_something_falls():
    e = P.fast_event("something falls")
    assert e is None or ("someone something" not in e.label and "someone something" not in e.question)


def test_c4_reachable_through_fast_plan_watch_for():
    p = P.fast_plan("watch for something falls", [])
    assert p is None or all("someone something" not in w.label for w in p.watch)


def test_c4_reachable_through_keep_user_wording():
    ev = [P.WatchItem("stillness", "Is the room still?")]
    P.keep_user_wording(ev, "tell me when nothing is moving")
    assert "someone nothing" not in ev[0].question, ev[0].question


# ---------------------------------------------------------------- claim 5: _content_words drops 2-letter words
def test_c5_content_words_keep_no_up_on_in():
    assert {"no", "up", "on", "in"} <= P._content_words("no up on in")


def test_c5_negation_lost_by_keep_user_wording():
    ev = [P.WatchItem("movement", "Is there movement?")]
    P.keep_user_wording(ev, "tell me when there is no movement")
    assert " no " in f" {ev[0].question.lower()} ", ev[0].question


def test_c5_particle_lost_by_keep_user_wording():
    ev = [P.WatchItem("someone standing", "Is someone standing?")]
    P.keep_user_wording(ev, "tell me when someone stands up")
    assert "up" in ev[0].question.rstrip("?.!").lower().split(), ev[0].question


# ---------------------------------------------------------------- claim 6: instruct-fast threads
def live_system(loop):
    return SimpleNamespace(loop=loop, hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()), people=None)


def wait_for(pred, limit=3.0):
    t0 = time.perf_counter()
    while not pred() and time.perf_counter() - t0 < limit:
        time.sleep(0.005)


def test_c6_two_fast_instructions_apply_in_submit_order(monkeypatch):
    """The first instruct-fast thread is scheduled 0.2 s late (as the OS may do): the second must still not overtake it."""
    loop, events = make_loop()
    L.create_live_app(live_system(loop), KEY)
    Real = threading.Thread
    seen = {"n": 0}

    class LateFirst(Real):
        def __init__(self, *a, target=None, name=None, **kw):
            if name == "instruct-fast":
                seen["n"] += 1
                if seen["n"] == 1:
                    inner = target

                    def target(*args, **kwargs):
                        time.sleep(0.2)
                        inner(*args, **kwargs)
            super().__init__(*a, target=target, name=name, **kw)
    monkeypatch.setattr(L.threading, "Thread", LateFirst)
    assert loop.submit("tell me when someone drinks") == "instruction"
    assert loop.submit("only watch for waving") == "instruction"
    monkeypatch.setattr(L.threading, "Thread", Real)
    wait_for(lambda: len([e for e in events if e["type"] in ("instruction", "plan_error")]) >= 2)
    assert seen["n"] == 2 and loop.q.empty()
    assert [w.label for w in loop.items] == ["someone waving"], [e.get("text") for e in events if e["type"] == "instruction"]


def test_c6_failed_person_instruction_releases_the_slot_it_selected():
    loop, events = make_loop()
    loop.items = [P.WatchItem(f"someone doing thing{i}", f"Is someone doing thing{i}?") for i in range(P.MAX_ITEMS)]

    class People:
        def __init__(self):
            self.bound, self.selected = {}, None

        def select_id(self, tid):
            self.bound["P2"], self.selected = tid, "P2"
            return "P2"

        def remove(self, lb):
            self.bound.pop(lb, None)
    loop.focus = People()
    app = L.create_live_app(live_system(loop), KEY)
    app.state.live.labels.visible = lambda: {"P2": 7}
    loop.submit("watch P2 for drinking")
    wait_for(lambda: any(e["type"] == "plan_error" for e in events))
    assert any(e["type"] == "plan_error" for e in events)
    assert "P2" not in loop.focus.bound, "the failed instruction left P2 selected with no rule (a slot of F.MAX_PEOPLE)"


def test_pass_c6_instructions_never_run_together():
    """instruct_lock: the loop thread's _apply_pending and an instruct-fast thread never plan/apply at the same time."""
    loop, _events = make_loop()
    active, overlap = {"n": 0}, {"max": 0}
    raw = loop._instruct

    def counting(text, arrived):
        active["n"] += 1
        overlap["max"] = max(overlap["max"], active["n"])
        time.sleep(0.05)
        try:
            raw(text, arrived)
        finally:
            active["n"] -= 1
    loop._instruct = counting
    L.create_live_app(live_system(loop), KEY)
    ts = [threading.Thread(target=loop._instruct, args=(f"tell me when someone does thing{i}", 0.0)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert overlap["max"] == 1


# ---------------------------------------------------------------- F18 1-effect & 2b (plan.py half)
APPEARANCE_CASES = [
    ("watch the person in red for falling", "red"),
    ("tell me when the man with glasses falls", "glasses"),
    ("tell me if the woman in the blue shirt sits down", "shirt"),
]


@pytest.mark.parametrize("text,word", APPEARANCE_CASES)
def test_f18_r1_model_planner_dropping_appearance_is_repaired(text, word):
    scope, ptext = F.split_scope(text, None)
    assert scope == F.EVERYONE
    e = P.WatchItem("falling", "Is someone falling?") if "fall" in text else P.WatchItem("sitting down", "Is someone sitting down?")
    notes = P.keep_user_wording([e], ptext)
    assert word in e.question.lower(), (notes, e.question)
    assert notes


@pytest.mark.parametrize("text", ["tell me when a man falls", "tell me when the child drinks", "tell me when the man with glasses falls"])
def test_f18_r3_user_wording_with_a_person_noun_reaches_bac_well_formed(text):
    _scope, ptext = F.split_scope(text, None)
    plan = P.fast_plan(ptext, [])
    if plan is None:
        e = P.WatchItem("falling", "Is someone falling?")
        P.keep_user_wording([e], ptext)
        items = [e]
    else:
        items = plan.watch
    for w in items:
        rp = rule_phrase(w)
        assert not rp.startswith(("a ", "the ", "Is ", "is ")) or rp.startswith("is "), (w.question, rp)
        assert "a man" not in rp and "the child" not in rp and "the man" not in rp, rp


def test_f18_2b_action_of_non_person_subject_returns_empty():
    assert P.action_of("the door opens") == ""
    assert P.action_of("a laptop is being closed") == ""
    assert P.action_of("a man falls") == "falls"
    assert P.action_of("the woman is sitting down") == "is sitting down"
    assert P.action_of("he drinks") == "drinks"
