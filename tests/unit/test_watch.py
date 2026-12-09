"""T53: watch loop with a stub backend and a fake clock; plan validation; the 12 instruction-parsing cases (data)."""
# ruff: noqa: RUF059  (tests unpack the whole (clock, stub, events, loop) tuple of `make`)
import json

import pytest

from secondlook.watch.events import EventHub, format_event
from secondlook.watch.loop import NONE_OPTION, WatchCfg, WatchLoop, run_with_server
from secondlook.watch.plan import Decide, PlanError, WatchItem, apply_plan, match_label, parse_plan, plan_chain

# ---------------------------------------------------------------------------------------------- instruction cases (E)
# Written before the real model saw them. expect: mode, one keyword per watch item (found in label or question of
# exactly one item), decide: None or {"when": keyword, "options": lowercase option substrings}. current: labels on the list.
INSTRUCTION_CASES = [
    {"text": "tell me when someone opens the door or starts drinking", "current": [],
     "mode": "replace", "keywords": ["door", "drink"], "decide": None},
    {"text": "also watch for someone falling", "current": ["door opening"],
     "mode": "add", "keywords": ["fall"], "decide": None},
    {"text": "stop watching the door", "current": ["door opening", "drinking"],
     "mode": "remove", "keywords": ["door"], "decide": None},
    {"text": "forget everything", "current": ["door opening", "drinking"],
     "mode": "clear", "keywords": [], "decide": None},
    {"text": "when someone sits down, tell me where: chair, sofa, bed or floor", "current": [],
     "mode": "replace", "keywords": ["sit"], "decide": {"when": "sit", "options": ["chair", "sofa", "bed", "floor"]}},
    {"text": "let me know if anyone picks up a phone", "current": [],
     "mode": "replace", "keywords": ["phone"], "decide": None},
    {"text": "watch for a person eating or washing dishes", "current": [],
     "mode": "replace", "keywords": ["eat", "dish"], "decide": None},
    {"text": "alert me when a child enters the room", "current": ["drinking"],
     "mode": "replace", "keywords": ["enter"], "decide": None},
    {"text": "also tell me when someone turns on a light, and say whether it is the lamp or the ceiling light",
     "current": ["door opening"], "mode": "add", "keywords": ["light"],
     "decide": {"when": "light", "options": ["lamp", "ceiling light"]}},
    {"text": "stop watching for drinking and eating", "current": ["drinking", "eating", "door opening"],
     "mode": "remove", "keywords": ["drink", "eat"], "decide": None},
    {"text": "clear the watch list", "current": ["drinking"],
     "mode": "clear", "keywords": [], "decide": None},
    {"text": "tell me when someone leaves the room, and whether they go left or right", "current": [],
     "mode": "replace", "keywords": ["leav"], "decide": {"when": "leav", "options": ["left", "right"]}},
]


def plan_matches(case: dict, plan) -> tuple[bool, str]:
    """(ok, why not). Labels as a set of keywords, mode, decide options."""
    if plan.mode != case["mode"]:
        return False, f"mode {plan.mode!r} != {case['mode']!r}"
    left = list(plan.watch)
    for kw in case["keywords"]:
        hit = next((w for w in left if kw in w.label.lower() or kw in w.question.lower()), None)
        if hit is None:
            return False, f"no watch item mentions {kw!r}: {[w.label for w in plan.watch]}"
        left.remove(hit)
    if left and case["mode"] in ("replace", "add"):
        return False, f"extra watch items {[w.label for w in left]}"
    exp = case["decide"]
    if exp is None:
        return (plan.decide is None, "unexpected decide" if plan.decide else "")
    if plan.decide is None:
        return False, "decide missing"
    kws = [exp["when"]] if isinstance(exp["when"], str) else list(exp["when"])
    whens = [x.lower() for x in plan.decide.when]
    for kw in kws:
        if not any(kw in x for x in whens):
            return False, f"decide.when {plan.decide.when!r} lacks {kw!r}"
    got = [o.lower() for o in plan.decide.options]
    if len(got) != len(exp["options"]) or not all(any(e in g for g in got) for e in exp["options"]):
        return False, f"decide.options {plan.decide.options}"
    return True, ""


def test_instruction_cases_are_twelve_and_well_formed():
    assert len(INSTRUCTION_CASES) == 12
    for c in INSTRUCTION_CASES:
        assert c["mode"] in ("replace", "add", "remove", "clear")


def test_plan_matches_helper():
    p = parse_plan(json.dumps({"mode": "replace", "watch": [{"label": "door opening", "question": "Is someone opening a door?"},
                                                           {"label": "drinking", "question": "Is someone drinking?"}],
                               "decide": None}))
    assert plan_matches(INSTRUCTION_CASES[0], p)[0]
    assert not plan_matches(INSTRUCTION_CASES[1], p)[0]


# ------------------------------------------------------------------------------------------------------------ helpers
def js(mode, watch=(), decide=None):
    return json.dumps({"mode": mode, "watch": [{"label": a, "question": b} for a, b in watch], "decide": decide})


class FakeClock:
    def __init__(self):
        self.t = 100.0
        self.timers = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1e-6)
        for tm in [x for x in self.timers if x[0] <= self.t]:
            self.timers.remove(tm)
            tm[1]()

    def at(self, t, fn):
        self.timers.append((t, fn))


class Buf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"


class Stub:
    """plans: {instruction text: raw json}; yes(label_question, k) -> P(yes), k = number of calls of that question."""

    def __init__(self, clock, plans=None, yes=lambda q, k: 0.1, cost=0.1, options=(0.7, 0.2, 0.1)):
        self.clock, self.plans, self.yes, self.cost, self.options = clock, plans or {}, yes, cost, options
        self.calls = {}
        self.on_score = None
        self.described = 0
        self.labels_described = []

    def plan(self, text, current):
        self.clock.sleep(0.5)
        return parse_plan(self.plans[text], text, current)

    def score_yes(self, frames, q):
        k = self.calls[q] = self.calls.get(q, 0) + 1
        if self.on_score:
            self.on_score(q, k)
        self.clock.sleep(self.cost)
        p = self.yes(q, k)
        return p, 1 - p

    def score_options(self, frames, q, options):
        return list(self.options)

    def describe(self, frames, label=None):
        self.labels_described.append(label)
        self.described += 1
        self.clock.sleep(0.3)
        return "A person stands by the door."


def make(plans=None, **kw):
    clock = FakeClock()
    st = Stub(clock, plans, **kw)
    ev = []
    return clock, st, ev, WatchLoop(st, clock, Buf(), ev.append, WatchCfg())


DOOR = ("door", "Is someone opening a door?")
DRINK = ("drinking", "Is someone drinking?")


# ------------------------------------------------------------------------------------------------- plan validation
@pytest.mark.parametrize("raw, word", [
    ("not json {", "JSON"),
    (js("explode", [DOOR]), "unknown mode"),
    (js("replace", [("door", "  ")]), "empty question"),
    (js("replace", [("", "Is someone here?")]), "empty label"),
    (js("add", []), "at least one"),
    (js("replace", [DOOR], {"when": "door", "question": "which", "options": []}), "options"),
])
def test_bad_plans_are_rejected_readably(raw, word):
    with pytest.raises(PlanError, match=word):
        parse_plan(raw)


def test_replace_with_nothing_is_clear():
    assert parse_plan(js("replace", [])).mode == "clear"


def test_rejected_instruction_keeps_old_list_and_emits_event():
    clock, st, ev, loop = make({"a": js("replace", [DOOR]), "b": "garbage", "c": js("replace", [("x", "")])})
    loop.submit("a")
    loop.submit("b")
    loop.submit("c")
    loop._apply_pending()
    assert [e["type"] for e in ev] == ["instruction", "plan_error", "plan_error"]
    assert [w.label for w in loop.items] == ["door"]
    assert "empty question" in ev[2]["error"] and ev[1]["text"] == "b"
    assert "PLAN REJECTED" in format_event(ev[1])


def test_add_remove_replace_clear():
    items = [WatchItem(*DOOR)]
    new, _ = apply_plan(parse_plan(js("add", [DRINK])), items, None)
    assert [w.label for w in new] == ["door", "drinking"]
    new2, _ = apply_plan(parse_plan(js("remove", [("the door", "")])), new, None)
    assert [w.label for w in new2] == ["drinking"]
    new3, d = apply_plan(parse_plan(js("replace", [DRINK])), new, Decide(["door"], ["a"]))
    assert [w.label for w in new3] == ["drinking"] and d is None
    new4, d = apply_plan(parse_plan(js("clear")), new, Decide(["door"], ["a"]))
    assert new4 == [] and d is None
    with pytest.raises(PlanError, match="nothing on the watch list"):
        apply_plan(parse_plan(js("remove", [("kitchen", "")])), new, None)


def test_remove_drops_decision_of_removed_item_and_when_is_matched_fuzzily():
    dec = Decide(["door"], ["opening", "closing"])
    new, d = apply_plan(parse_plan(js("remove", [DOOR])), [WatchItem(*DOOR), WatchItem(*DRINK)], dec)
    assert d is None
    new, d = apply_plan(parse_plan(js("remove", [DRINK], {"when": "Door", "question": "q", "options": ["a"]})),
                        [WatchItem(*DOOR), WatchItem(*DRINK)], None)
    assert d.when == ["door"]
    assert match_label("opening a door", ["door", "drinking"]) == "door"


# ----------------------------------------------------------------------------------------------------------- loop
def test_instruction_applies_before_next_window_and_echoes():
    clock, st, ev, loop = make({"watch door": js("replace", [DOOR])})
    clock.at(100.0 + 5.0, lambda: loop.submit("watch door"))
    loop.run(until_s=12)
    inst = [e for e in ev if e["type"] == "instruction"]
    assert len(inst) == 1 and inst[0]["labels"] == ["door"] and inst[0]["text"] == "watch door"
    assert inst[0]["delay_s"] < 2.0               # applied well within one window of arriving
    assert loop.windows and all(w["questions"] == 1 for w in loop.windows)
    assert loop.windows[0]["end"] >= 5.0          # nothing was asked before the instruction


def test_interruption_drops_rest_of_window():
    clock, st, ev, loop = make({"two": js("replace", [DOOR, DRINK]), "one": js("replace", [DRINK])})
    loop.submit("two")
    fired = []

    def hook(q, k):
        if q == DOOR[1] and k == 2 and not fired:      # during the second window, on its first question
            fired.append(1)
            loop.submit("one")
    st.on_score = hook
    loop.run(until_s=13)
    assert loop.windows[0] == {**loop.windows[0], "questions": 2, "cut": False}
    assert loop.windows[1]["questions"] == 1 and loop.windows[1]["cut"] is True     # DRINK was dropped
    assert [w.label for w in loop.items] == ["drinking"]
    assert all(w["questions"] == 1 and not w["cut"] for w in loop.windows[2:])
    types = [e["type"] for e in ev]
    assert types == ["instruction", "instruction"]
    assert "door" not in loop.hist                   # state of the removed item is discarded


def test_silence_over_20_windows():
    clock, st, ev, loop = make({"w": js("replace", [DOOR, DRINK])})
    loop.submit("w")
    loop.run(until_s=4 + 2 * 19 + 0.5)
    assert len(loop.windows) == 20
    assert [e["type"] for e in ev] == ["instruction"]       # the echo only; nothing for 20 windows of "no"


def test_alert_rule_two_yes_then_rearm_after_two_no():
    pattern = [0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0]       # window k (1-based) -> yes?
    clock, st, ev, loop = make({"w": js("replace", [DOOR])},
                               yes=lambda q, k: 0.9 if pattern[min(k, len(pattern)) - 1] else 0.05)
    loop.submit("w")
    loop.run(until_s=4 + 2 * 12 + 0.5)
    al = [e for e in ev if e["type"] == "alert"]
    ends = [w["end"] for w in loop.windows]
    # first alert completes on window 4 (second consecutive yes); yes again in window 7 is a single yes, and the item
    # has not had two no windows since the alert in window 4-6 -> only after windows 9,10 (no,no) it re-arms; 11,12 alert
    assert len(al) == 2
    assert al[0]["t"] == pytest.approx(ends[3]) and al[1]["t"] == pytest.approx(ends[11])
    assert al[0]["label"] == "door" and al[0]["p_yes"] == pytest.approx(0.9)
    sen = [e for e in ev if e["type"] == "alert_sentence"]       # T81: the sentence follows the alert
    assert al[0]["sentence"] is None and sen[0]["sentence"] == "A person stands by the door." and sen[0]["labels"] == ["door"]
    assert st.labels_described[0] is None
    assert "ALERT door" in format_event(al[0])


def test_decision_event_and_none_of_these():
    plans = {"which: w opening closing": js("replace", [DOOR], {"when": "door", "question": "Which?", "options": ["opening", "closing"]})}
    clock, st, ev, loop = make(plans, yes=lambda q, k: 0.9, options=(0.2, 0.7, 0.1))
    loop.submit("which: w opening closing")
    loop.run(until_s=6.5)
    dec = [e for e in ev if e["type"] == "decision"]
    assert len(dec) == 1 and dec[0]["chosen"] == "closing"
    assert list(dec[0]["probs"]) == ["opening", "closing", NONE_OPTION]
    clock, st, ev, loop = make(plans, yes=lambda q, k: 0.9, options=(0.1, 0.2, 0.7))
    loop.submit("which: w opening closing")
    loop.run(until_s=6.5)
    assert [e["chosen"] for e in ev if e["type"] == "decision"] == [NONE_OPTION]
    # an alert of another label gives no decision
    clock, st, ev, loop = make({"which w a": js("replace", [DOOR, DRINK], {"when": "drinking", "question": "q", "options": ["a"]})},
                               yes=lambda q, k: 0.9 if "door" in q else 0.0)
    loop.submit("which w a")
    loop.run(until_s=6.5)
    assert [e["type"] for e in ev] == ["instruction", "alert", "alert_sentence"]


def test_sentence_skipped_when_it_would_delay_the_next_window():
    clock, st, ev, loop = make({"w": js("replace", [DOOR])}, yes=lambda q, k: 0.9)
    loop.cfg.sentence_est_s = loop.sentence_est = 30.0
    loop.submit("w")
    loop.run(until_s=6.5)
    al = [e for e in ev if e["type"] == "alert"]
    assert len(al) == 1 and al[0]["sentence"] is None and st.described == 0
    sk = [e for e in ev if e["type"] == "alert_sentence_skipped"]
    assert "would delay" in sk[0]["reason"] and sk[0]["labels"] == ["door"]
    assert all(w["sentence_s"] == 0 for w in loop.windows)


def test_window_records_and_state():
    clock, st, ev, loop = make({"w": js("replace", [DOOR, DRINK])})
    loop.submit("w")
    loop.run(until_s=10.5)
    s = loop.state()
    assert s["n_windows"] == len(loop.windows) >= 3
    assert s["window_period_s"] == pytest.approx(2.0, abs=0.1)
    assert all(w["questions"] == 2 and w["seconds"] == pytest.approx(0.2) for w in loop.windows)
    assert [w["label"] for w in s["watch"]] == ["door", "drinking"]


def test_event_hub_writes_json_lines(tmp_path):
    lines = []
    hub = EventHub(lines.append, tmp_path / "e.jsonl")
    hub({"type": "alert", "t": 1.0, "label": "x", "p_yes": 0.9, "sentence": "s"})
    hub.close()
    assert json.loads((tmp_path / "e.jsonl").read_text())["label"] == "x"
    assert len(lines) == 1 and hub.recent()[0]["label"] == "x"


# --------------------------------------------------------------------------------------------------------- server
class FakeServer:
    def __init__(self):
        self.started = self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1


def test_server_stopped_on_exception():
    clock, st, ev, loop = make({"w": js("replace", [DOOR])})
    loop.submit("w")

    def boom(q, k):
        raise RuntimeError("model died")
    st.on_score = boom
    srv = FakeServer()
    with pytest.raises(RuntimeError, match="model died"):
        run_with_server(srv, lambda: loop, until_s=20)
    assert srv.started == 1 and srv.stopped == 1


def test_server_stopped_when_setup_fails():
    srv = FakeServer()

    def bad():
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_with_server(srv, bad)
    assert srv.stopped == 1


def test_web_api():
    from fastapi.testclient import TestClient

    from secondlook.watch.loop import FrameBuffer
    from secondlook.watch.web import create_app
    buf = FrameBuffer()
    hub = EventHub(None)
    loop = WatchLoop(None, FakeClock(), buf, hub)
    c = TestClient(create_app(loop, hub, buf))
    assert c.get("/api/frame.jpg").status_code == 404
    buf.add(1.0, b"jpegbytes")
    assert c.get("/api/frame.jpg").content == b"jpegbytes"
    assert c.post("/api/instruct", json={"text": "watch the door"}).json() == {"queued": "watch the door"}
    assert c.post("/api/instruct", json={"text": "  "}).status_code == 400
    assert loop.q.qsize() == 1
    hub({"type": "alert", "t": 1.0, "label": "x", "p_yes": 0.9, "sentence": "s"})
    s = c.get("/api/state").json()
    assert s["watch"] == [] and s["events"][0]["label"] == "x"
    assert "api/state" in c.get("/").text


def test_instruction_file_parser():
    from secondlook.watch.ingest import parse_instruction_file
    assert parse_instruction_file("# c\n12 stop it\n0 tell me when x\n") == [(0.0, "tell me when x"), (12.0, "stop it")]
    with pytest.raises(ValueError, match="line 1"):
        parse_instruction_file("abc def")


# ------------------------------------------------------------------------------------------- T55: several labels
DOOR_O = ("door opening", "Is someone opening a door?")
DOOR_C = ("door closing", "Is someone closing a door?")
BOTH = {"when": ["door opening", "door closing"], "question": "Which?", "options": ["opening", "closing"]}


def test_when_is_a_list_and_a_string_is_wrapped():
    p = parse_plan(js("replace", [DOOR_O], {"when": "door opening", "question": "q", "options": ["a"]}))
    assert p.decide.when == ["door opening"]
    assert parse_plan(js("replace", [DOOR_O, DOOR_C], BOTH)).to_dict()["decide"]["when"] == BOTH["when"]


def test_one_decision_when_both_labels_alert_in_one_window():
    clock, st, ev, loop = make({"which: w opening closing": js("replace", [DOOR_O, DOOR_C], BOTH)}, yes=lambda q, k: 0.9)
    loop.submit("which: w opening closing")
    loop.run(until_s=6.5)
    assert [e["type"] for e in ev] == ["instruction", "alert", "alert", "decision", "alert_sentence"]
    assert ev[4]["labels"] == ["door opening", "door closing"]
    # either one alone fires the decision
    clock, st, ev, loop = make({"which: w opening closing": js("replace", [DOOR_O, DOOR_C], BOTH)}, yes=lambda q, k: 0.9 if "closing" in q else 0.0)
    loop.submit("which: w opening closing")
    loop.run(until_s=6.5)
    assert [e["type"] for e in ev] == ["instruction", "alert", "decision", "alert_sentence"] and ev[3]["labels"] == ["door closing"]


def test_removing_labels_shrinks_when_then_drops_decision_with_an_event():
    clock, st, ev, loop = make({"which: w opening closing": js("replace", [DOOR_O, DOOR_C], BOTH),
                                "a": js("remove", [("door closing", "")]), "b": js("remove", [("door opening", "")])})
    loop.submit("which: w opening closing")
    loop._apply_pending()
    loop.submit("a")
    loop._apply_pending()
    assert loop.decide.when == ["door opening"]
    loop.submit("b")
    loop._apply_pending()
    assert loop.decide is None and loop.items == []
    assert ev[-1]["type"] == "decision_dropped" and "removed" in ev[-1]["reason"]
    assert "DROPPED" in format_event(ev[-1])


# ------------------------------------------------------------------------------------------------ T55: repair rules
def test_options_that_are_also_watch_items_are_removed():
    raw = js("replace", [("sitting down", "Is someone sitting down?"), ("chair", "Is it a chair?"), ("Sofa", "Is it a sofa?")],
             {"when": ["sitting down"], "question": "Where?", "options": ["chair", "sofa"]})
    p = parse_plan(raw)
    assert [w.label for w in p.watch] == ["sitting down"] and p.notes
    # a label that merely contains an option is not touched
    raw = js("replace", [("door opening", "q?")], {"when": ["door opening"], "question": "Which?", "options": ["opening", "closing"]})
    assert [w.label for w in parse_plan(raw).watch] == ["door opening"]


def test_invented_decision_is_dropped_only_when_the_instruction_lists_no_option():
    raw = js("replace", [("child entering", "Is a child entering?")],
             {"when": ["child entering"], "question": "Who?", "options": ["alert", "ignore"]})
    p = parse_plan(raw, "notify me when a child enters the room")
    assert p.decide is None and p.notes
    assert parse_plan(raw, "tell me which: alert or ignore").decide is not None
    assert parse_plan(raw).decide is not None        # no instruction given: nothing to compare with


def test_when_matching_nearest_label_single_item_fallback_or_rejection():
    new, d = apply_plan(parse_plan(js("replace", [DOOR_O], {"when": ["opening a door"], "question": "q", "options": ["a"]})), [], None)
    assert d.when == ["door opening"]
    new, d = apply_plan(parse_plan(js("replace", [("person leaving", "Is a person leaving?")],
                                      {"when": ["exit"], "question": "q", "options": ["a"]})), [], None)
    assert d.when == ["person leaving"]               # the only new item
    # no match at all: every item of this instruction, with a note (T56)
    plan = parse_plan(js("replace", [DOOR_O, DRINK], {"when": ["sofa"], "question": "q", "options": ["a"]}))
    new, d = apply_plan(plan, [], None)
    assert d.when == ["door opening", "drinking"] and plan.notes


def test_cases_file_format_accepts_keyword_lists():
    p = parse_plan(js("replace", [DOOR_O, DOOR_C], BOTH))
    case = {"text": "x", "current": [], "mode": "replace", "keywords": ["opening", "closing"],
            "decide": {"when": ["opening", "closing"], "options": ["opening", "closing"]}}
    assert plan_matches(case, p)[0]
    case["decide"]["when"] = ["opening", "sofa"]
    assert not plan_matches(case, p)[0]


def test_watch_item_made_up_for_the_decision_is_removed():
    raw = js("replace", [("person leaving room", "Is a person leaving?"), ("direction of departure", "Which way?")],
             {"when": ["person leaving room", "direction of departure"], "question": "Which way?", "options": ["left", "right"]})
    p = parse_plan(raw, "tell me when someone leaves the room, and whether they go left or right")
    assert [w.label for w in p.watch] == ["person leaving room"] and p.decide.when == ["person leaving room"]


# ------------------------------------------------------------------------------------------ T56: three defects
def test_decide_schema_has_no_question_and_the_loop_asks_a_fixed_template():
    from secondlook.watch.loop import decision_question
    from secondlook.watch.plan import CHOICE_SCHEMA
    assert "question" not in CHOICE_SCHEMA["properties"] and "question" not in CHOICE_SCHEMA["required"]
    text = "when it opens or closes tell me which"
    plan = parse_plan(js("replace", [DOOR_O, DOOR_C], {"when": BOTH["when"], "question": "model words", "options": ["opening", "closing"]}),
                      text)
    assert plan.decide.instruction == text and "question" not in plan.to_dict()["decide"]
    q = decision_question(plan.decide)
    assert f'"{text}"' in q and "model words" not in q
    asked = []
    clock, st, ev, loop = make({text: js("replace", [DOOR_O, DOOR_C], BOTH)}, yes=lambda q, k: 0.9)
    st.score_options = lambda frames, q, options: asked.append(q) or [0.7, 0.2, 0.1]
    loop.submit(text)
    loop.run(until_s=6.5)
    assert asked == [q] and loop.decide.instruction == text
    assert next(e for e in ev if e["type"] == "decision")["question"] == q
    assert next(e for e in ev if e["type"] == "instruction")["decide"]["instruction"] == text


def test_when_labels_resolve_against_the_resulting_list_and_every_repair_is_noted():
    plan = parse_plan(js("replace", [DOOR_O, DOOR_C], {"when": ["DOOR CLOSING", "opening a door"], "options": ["a"]}))
    _, d = apply_plan(plan, [], None)
    assert d.when == ["door closing", "door opening"]          # exact after lower-casing; best overlap
    assert plan.notes == ["decide.when 'opening a door' read as the label 'door opening'"]
    plan = parse_plan(js("replace", [DOOR_O, DOOR_C], {"when": ["gate"], "options": ["a"]}))
    _, d = apply_plan(plan, [], None)
    assert d.when == ["door opening", "door closing"] and plan.notes     # no match: all items of this instruction
    plan = parse_plan(js("add", [DRINK], {"when": ["door"], "options": ["a"]}))
    _, d = apply_plan(plan, [WatchItem(*DOOR_O), WatchItem(*DOOR_C)], None)
    assert d.when == ["drinking"]                                        # tie between two labels: this instruction's items


def _words(text):
    import re
    stop = {"tell", "when", "also", "watch", "stop", "watching", "someone", "anyone", "person", "that", "this", "with",
            "from", "does", "have", "into", "than", "they", "them", "what", "which", "where", "whether", "says", "alert",
            "know", "forget", "everything", "clear", "list", "room"}
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in stop}


def _prompt_examples():
    """[(step, user, json)] from every step prompt of the chain."""
    from secondlook.watch.plan import step_prompts
    out = []
    for step, text in step_prompts(["kettle boiling"]).items():
        lines = text.split("Examples:\n", 1)[1].splitlines() if "Examples:\n" in text else []
        for i, ln in enumerate(lines):
            if ln.startswith("User: "):
                out.append((step, ln[6:], json.loads(lines[i + 1])))
    return out


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if k != "mode":
                yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def test_prompt_examples_do_not_mirror_any_test_instruction():
    from secondlook.watch.plan import step_prompts
    ex = _prompt_examples()
    assert 1 <= len(ex) <= 4
    banned = ("door", "gate", "drink", "sitt", "sits", "sit ", "fall", "phone")
    for step in ("mode", "remove", "events", "choice"):
        assert sum(1 for s, _, _ in ex if s == step) <= 2
    for text in step_prompts(["kettle boiling"]).values():       # the prompts as a whole, not only the examples
        assert not any(b in text.lower() for b in banned)
    for _step, user, js_ in ex:
        blob = " ".join([user, *_strings(js_)]).lower() + " "
        assert not any(b in blob for b in banned), blob
        for case in INSTRUCTION_CASES:
            assert user.lower() != case["text"].lower()
            shared = _words(blob) & _words(case["text"])
            assert len(shared) <= 2, (user, case["text"], shared)


def test_decision_whose_options_are_all_in_the_instruction_is_never_dropped():
    raw = js("replace", [("rain starting", "Is it starting to rain?")],
             {"when": ["rain starting"], "options": ["light", "heavy", "freezing"]})
    p = parse_plan(raw, "when rain starts is it light, heavy or freezing")        # no ask word before
    assert p.decide is not None and p.decide.options == ["light", "heavy", "freezing"] and not p.notes
    p = parse_plan(raw, "it rains, so tell me the weather")
    assert p.decide is None and p.notes


def test_options_the_user_never_said_become_the_when_labels():
    raw = js("replace", [DOOR_O, DOOR_C], {"when": ["door opening", "door closing"], "options": ["left", "right"]})
    p = parse_plan(raw, "tell me when it opens or closes and say which one it was")
    assert p.decide.options == ["door opening", "door closing"] and "when labels" in p.notes[0]
    raw1 = js("replace", [DOOR_O], {"when": ["door opening"], "options": ["left", "right"]})
    assert parse_plan(raw1, "tell me when it opens and say which one it was").decide is None


def test_remove_without_a_label_raises_not_clears():
    with pytest.raises(PlanError, match="nothing on the watch list matches"):
        parse_plan(js("remove"), "that's enough", ["door opening", "drinking"])
    with pytest.raises(PlanError, match="needs the labels"):
        parse_plan(js("remove"), "stop watching the door", ["door opening"])
    with pytest.raises(PlanError, match="needs the labels"):
        parse_plan(js("remove"))
    clock, st, ev, loop = make({"w": js("replace", [DOOR]), "enough": js("remove")})
    loop.submit("w")
    loop.submit("enough")
    loop._apply_pending()
    assert [w.label for w in loop.items] == ["door"] and ev[-1]["type"] == "plan_error"


def test_one_sentence_per_window_is_attached_to_every_alert():
    clock, st, ev, loop = make({"w": js("replace", [DOOR_O, DOOR_C])}, yes=lambda q, k: 0.9)
    loop.submit("w")
    loop.run(until_s=6.5)
    al = [e for e in ev if e["type"] == "alert"]
    assert len(al) == 2 and st.described == 1 and st.labels_described == [None]
    sen = [e for e in ev if e["type"] == "alert_sentence"]       # T81: one event for both alerts, after them
    assert len(sen) == 1 and sen[0]["sentence"] == "A person stands by the door." and len(sen[0]["labels"]) == 2
    assert [e["type"] for e in ev].index("alert_sentence") > max(i for i, e in enumerate(ev) if e["type"] == "alert")
    assert all(a["t_emit"] >= a["t_window_end"] for a in al)


def test_sentence_prompt_is_neutral():
    from secondlook.watch import backend
    assert not hasattr(backend, "SENTENCE_Q") and "{label}" not in backend.DESCRIBE_Q
    assert "watch" not in backend.DESCRIBE_Q.lower() and "flagged" not in backend.DESCRIBE_Q.lower()


# ------------------------------------------------------------------------------------ T56: the chain of small calls
def chain(text, current, **steps):
    """plan_chain with a fake `ask`: steps = {step: answer dict}; returns (plan, steps asked, schemas)."""
    asked, schemas = [], {}

    def ask(system, user, schema, step):
        asked.append(step)
        schemas[step] = schema
        return json.dumps(steps[step])
    return plan_chain(ask, text, current), asked, schemas


def ev(*pairs):
    return {"events": [{"label": a, "question": b} for a, b in pairs]}


NO_CHOICE = {"asks_choice": False, "options": []}


def test_t242_a_remove_while_an_instruction_is_planned_stays_removed(monkeypatch):
    import threading
    import time

    import secondlook.watch.loop as L
    clock, st, ev, loop = make({"also watch for falling": js("add", [("falling", "Is someone falling?")])})
    loop.items = [WatchItem(*DRINK), WatchItem(*DOOR)]
    real, th = L.apply_plan, []

    def slow_apply(*a, **kw):        # C-13: the Remove click lands while the plan is being applied
        t = threading.Thread(target=loop.remove_rule, args=("drinking",))
        t.start()
        th.append(t)
        time.sleep(0.2)
        return real(*a, **kw)
    monkeypatch.setattr(L, "apply_plan", slow_apply)
    loop._instruct("also watch for falling", clock.now())
    th[0].join(5)
    assert [w.label for w in loop.items] == ["door", "falling"]
    assert [e["type"] for e in ev if e["type"] in ("instruction", "rule_removed")] == ["instruction", "rule_removed"]


def test_chain_mode_enum_hides_add_and_remove_on_an_empty_list():
    _, _, sch = chain("watch x", [], mode={"mode": "replace"}, events=ev(("x", "Is x?")), choice=NO_CHOICE)
    # T293: no "none" mode (T242 had added it; the planner answered it for valid instructions); noise is refused by is_instruction
    assert sch["mode"]["properties"]["mode"]["enum"] == ["replace", "clear"]
    _, _, sch = chain("watch x", ["a"], mode={"mode": "replace"}, events=ev(("x", "Is x?")), choice=NO_CHOICE)
    assert sch["mode"]["properties"]["mode"]["enum"] == ["replace", "add", "remove", "clear"]


def test_chain_remove_schema_enum_is_the_current_labels_and_clear_needs_one_call():
    cur = ["door opening", "drinking"]
    p, asked, sch = chain("stop watching the door", cur, mode={"mode": "remove"}, remove={"remove": ["door opening"]})
    assert asked == ["mode", "remove"] and [w.label for w in p.watch] == ["door opening"] and p.mode == "remove"
    rs = sch["remove"]["properties"]["remove"]
    assert rs["items"]["enum"] == cur and rs["minItems"] == 1
    assert p.steps[0].startswith("mode: ") and p.steps[1].startswith("remove: ") and p.notes == []      # T220: raw outputs are steps, not repairs
    p, asked, _ = chain("forget it all", cur, mode={"mode": "clear"})
    assert p.mode == "clear" and asked == ["mode"]


def test_chain_remove_of_nothing_named_raises_and_wrong_pick_is_corrected():
    with pytest.raises(PlanError, match="nothing on the watch list matches"):
        chain("that's enough", ["door opening"], mode={"mode": "remove"})
    p, _, _ = chain("drop the drinking one", ["door opening", "drinking"], mode={"mode": "remove"},
                    remove={"remove": ["door opening"]})
    assert [w.label for w in p.watch] == ["drinking"] and "not named" in p.notes[-1]


def test_chain_choice_options_must_occur_in_the_instruction_and_when_is_every_event():
    text = "tell me when a car arrives or leaves, and say whether it is red or blue"
    p, asked, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("car arriving", "q?"), ("car leaving", "q?")),
                        choice={"asks_choice": True, "options": ["red", "blue", "green"]})
    assert asked == ["mode", "choice", "events"]
    assert p.decide.options == ["red", "blue"] and p.decide.when == ["car arriving", "car leaving"]
    assert p.decide.instruction == text and any("green" in n for n in p.notes)


def test_chain_no_choice_asked_or_fewer_than_two_options_is_no_decision():
    text = "tell me when a car arrives, and say whether it is red"
    for choice in (NO_CHOICE, {"asks_choice": True, "options": ["red"]}, {"asks_choice": False, "options": ["red", "blue"]}):
        p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("car arriving", "q?")), choice=choice)
        assert p.decide is None


def test_chain_options_not_in_the_instruction_become_the_event_labels():
    text = "tell me when it opens or closes and say which one it was"
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("door opening", "q?"), ("door closing", "q?")),
                    choice={"asks_choice": True, "options": ["left", "right"]})
    assert p.decide.options == ["door opening", "door closing"] and p.decide.when == p.decide.options
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("door opening", "q?")),
                    choice={"asks_choice": True, "options": ["left", "right"]})
    assert p.decide is None


def test_chain_events_that_are_options_leave_the_list():
    text = "when someone enters, tell me where: kitchen or hall"
    p, _, _ = chain(text, [], mode={"mode": "replace"},
                    events=ev(("person entering", "q?"), ("kitchen", "q?"), ("the hall", "q?")),
                    choice={"asks_choice": True, "options": ["kitchen", "hall"]})
    assert [w.label for w in p.watch] == ["person entering"] and p.decide.when == ["person entering"]
    assert any("removed events" in n for n in p.notes)


def test_chain_a_bad_step_rejects_with_the_step_outputs_and_the_old_list_stays():
    with pytest.raises(PlanError, match="step events") as ei:
        chain("x", [], mode={"mode": "replace"}, choice=NO_CHOICE, events={"events": [{"label": "", "question": "q"}]})
    assert ei.value.notes[0].startswith("mode: ")
    clock, st, evs, loop = make({"a": js("replace", [DOOR])})
    loop.submit("a")
    loop._apply_pending()
    st.plan = lambda text, current: plan_chain(lambda *a: "garbage", text, current)
    loop.submit("b")
    loop._apply_pending()
    assert [w.label for w in loop.items] == ["door"] and evs[-1]["type"] == "plan_error"
    assert "step mode" in evs[-1]["error"] and evs[-1]["steps"] == ["mode: garbage"]


def test_chain_add_without_an_additive_cue_is_replace_and_cues_keep_add():
    for text in ("alert me when a child enters", "watch for a child entering"):
        p, _, _ = chain(text, ["x"], mode={"mode": "add"}, choice=NO_CHOICE, events=ev(("child entering", "q?")))
        assert p.mode == "replace" and "treated as replace" in " ".join(p.notes)
    for text in ("also alert me when a child enters", "add a child entering", "adding a child entering",
                 "a child entering as well", "plus a child entering", "another one: a child entering",
                 "along with that, a child entering"):
        p, _, _ = chain(text, ["x"], mode={"mode": "add"}, choice=NO_CHOICE, events=ev(("child entering", "q?")))
        assert p.mode == "add", text


def test_chain_a_choice_without_a_which_word_is_kept_when_options_are_in_the_instruction():
    p, _, _ = chain("watch for eating or washing", [], mode={"mode": "replace"},
                    choice={"asks_choice": True, "options": ["eating", "washing"]},
                    events=ev(("hand", "q?"), ("face", "q?")))
    assert p.decide is not None and p.decide.options == ["eating", "washing"] and p.decide.when == ["hand", "face"]
    assert "no choice" not in " ".join(p.notes)


def test_chain_phrase_options_covering_the_events_become_the_event_labels():
    text = "tell me when the lamp goes on or off, and say whether to turn the lamp on or turn the lamp off"
    evs = ev(("lamp on", "Is the lamp on?"), ("lamp off", "Is the lamp off?"))
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=evs,
                    choice={"asks_choice": True, "options": ["turn the lamp on", "turn the lamp off"]})
    assert p.decide.options == ["lamp on", "lamp off"] and p.decide.when == ["lamp on", "lamp off"]
    assert [w.label for w in p.watch] == ["lamp on", "lamp off"] and any("coincide" in n for n in p.notes)
    # options that are things other than the events pass through unchanged
    text = "when someone opens or closes the door tell me which: opening, closing"
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("door opening", "q?"), ("door closing", "q?")),
                    choice={"asks_choice": True, "options": ["opening", "closing"]})
    assert p.decide.options == ["door opening", "door closing"]


def test_chain_options_coinciding_with_events_need_a_which_cue_and_keep_all_events():
    evs = ev(("tv on", "Is the tv on?"), ("tv off", "Is the tv off?"))
    text = "tell me when someone turns the tv on or off, tell me which of the two happened"
    for choice in ({"asks_choice": True, "options": ["on", "off"]},
                   {"asks_choice": True, "options": ["turns the tv on", "turns the tv off"]},
                   {"asks_choice": True, "options": []}):
        p, _, _ = chain(text, [], mode={"mode": "replace"}, events=evs, choice=choice)
        assert [w.label for w in p.watch] == ["tv on", "tv off"], choice
        assert p.decide.options == ["tv on", "tv off"] and p.decide.when == ["tv on", "tv off"], choice
    # no cue: a plain list of events
    text = "tell me when a window opens or closes"
    for choice in ({"asks_choice": True, "options": ["opens", "closes"]}, {"asks_choice": True, "options": []}):
        p, _, _ = chain(text, [], mode={"mode": "replace"}, choice=choice,
                        events=ev(("window opening", "q?"), ("window closing", "q?")))
        assert p.decide is None and len(p.watch) == 2, choice
    # pass-through: options that are not events need no cue
    p, _, _ = chain("watch for eating or washing", [], mode={"mode": "replace"},
                    choice={"asks_choice": True, "options": ["eating", "washing"]}, events=ev(("hand", "q?"), ("face", "q?")))
    assert p.decide.options == ["eating", "washing"]


def test_chain_a_leading_additive_cue_makes_add_even_when_the_mode_step_said_replace():
    for text in ("also tell me when a child enters", "And also alert me when a child enters",
                 "add a child entering", "in addition, a child entering", "plus a child entering"):
        p, _, _ = chain(text, ["x"], mode={"mode": "replace"}, choice=NO_CHOICE, events=ev(("child entering", "q?")))
        assert p.mode == "add", text
    # pass-through: replace stays replace without a leading cue, and on an empty list
    p, _, _ = chain("tell me also when a child enters", ["x"], mode={"mode": "replace"}, choice=NO_CHOICE,
                    events=ev(("child entering", "q?")))
    assert p.mode == "replace"
    p, _, _ = chain("also a child entering", [], mode={"mode": "replace"}, choice=NO_CHOICE, events=ev(("child entering", "q?")))
    assert p.mode == "replace"


def test_chain_an_event_that_restates_the_choice_is_removed():
    text = "tell me when a car arrives, and say whether it is red, blue or green"
    choice = {"asks_choice": True, "options": ["red", "blue", "green"]}
    p, _, _ = chain(text, [], mode={"mode": "replace"}, choice=choice,
                    events=ev(("car arriving", "Is a car arriving?"), ("car colour", "Is the car red, blue or green?")))
    assert [w.label for w in p.watch] == ["car arriving"] and any("restate" in n for n in p.notes)
    assert p.decide.options == ["red", "blue", "green"] and p.decide.when == ["car arriving"]
    # pass-through: an event whose question names only one option stays; the only event stays too
    p, _, _ = chain(text, [], mode={"mode": "replace"}, choice=choice,
                    events=ev(("car arriving", "Is a car arriving?"), ("red car", "Is a red car arriving?")))
    assert len(p.watch) == 2
    p, _, _ = chain(text, [], mode={"mode": "replace"}, choice=choice, events=ev(("car colour", "Is the car red, blue or green?")))
    assert len(p.watch) == 1


def test_chain_clauses_are_not_options_and_the_left_right_case_has_no_decision_without_them():
    text = "tell me when someone leaves the room, and whether they go left or right"
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("someone leaving", "q?")),
                    choice={"asks_choice": True, "options": ["when someone leaves the room", "whether they go left or right"]})
    assert p.decide is None and any("discarded" in n for n in p.notes)
    p, _, _ = chain(text, [], mode={"mode": "replace"}, events=ev(("someone leaving", "q?")),
                    choice={"asks_choice": True, "options": ["left", "right"]})
    assert p.decide.options == ["left", "right"]


def test_chain_a_stop_with_new_events_is_a_replace():
    text = "stop watching for drinking; when someone opens or closes a door tell me which: opening, closing"
    p, asked, _ = chain(text, ["drinking", "door opening"], mode={"mode": "remove"}, choice={"asks_choice": True, "options": ["opening", "closing"]},
                        events=ev(("door opening", "q?"), ("door closing", "q?")))
    assert p.mode == "replace" and asked == ["mode", "choice", "events"]
    assert p.decide.when == ["door opening", "door closing"] and p.decide.options == ["door opening", "door closing"]
    p, _, _ = chain("stop watching for drinking and eating", ["drinking"], mode={"mode": "remove"}, remove={"remove": ["drinking"]})
    assert p.mode == "remove"


def test_absence_rules_fire_from_tracker_when_person_leaves_or_frame_empty():
    from secondlook.watch import loop as L

    class FakeFocus:
        def __init__(self):
            self.cur = {"P1": 1}
        @property
        def bound(self):
            return self.cur
        def state(self):
            return {}
        def active(self):
            return dict(self.cur)
        def sync(self):
            return []
        def mark(self, frames, f_times):
            return frames
        def track_id(self, scope):
            return self.cur.get(scope)

    class FakeTracks:
        def __init__(self):
            self.cur = [{"id": 1, "box": [0, 0, 50, 50]}]
        def persons(self):
            return list(self.cur)
        def latest(self):
            return {"persons": list(self.cur)}

    class NeverBackend:
        def score_yes(self, frames, q):
            raise AssertionError("absence rule should use tracker state, not VLM")

    class FakeConfirm:
        backend = None
        calls = 0
        def poll(self, wait_s=0.0):
            return []

    class FakeBuf:
        def __init__(self):
            self.items = [(1.0, b"jpg")]
        def pick(self, times):
            return [self.items[0][1]] * len(times)
        def last_time(self):
            return self.items[-1][0]

    class FakeClock:
        def __init__(self):
            self.t = 1.0
        def now(self):
            return self.t

    focus, tracks, clk, buf = FakeFocus(), FakeTracks(), FakeClock(), FakeBuf()
    emitted = []
    wl = L.WatchLoop(NeverBackend(), clk, buf, emitted.append,
                     cfg=L.WatchCfg(need_yes=1, stale_s=None),
                     focus=focus, tracks=tracks, confirm=FakeConfirm(), event_gap_s=0.0)
    wl.items = [L.WatchItem("person out of frame (P1)", "Is P1 out of frame?", scope="P1"),
                L.WatchItem("no one in room", "Is no one in the room?", scope="everyone")]
    wl._window(1.0)
    assert [e for e in emitted if e["type"] == "alert"] == []
    assert not any(w.get("waiting") for w in wl.state()["watch"])
    focus.cur = {}
    tracks.cur = []
    clk.t = 2.0
    buf.items = [(2.0, b"jpg")]
    wl._window(2.0)
    alerts = [e for e in emitted if e["type"] == "alert"]
    assert {a["label"] for a in alerts} == {"person out of frame (P1)", "no one in room"}
