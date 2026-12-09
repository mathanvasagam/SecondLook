"""T220: speech never delays alerts (Parler outside the GPU lock, the confirm waits that speech caused are logged), instructions the code
plans itself (no model call), a new instruction adds, the step outputs of the planner are not "repairs", the event-loop watchdog, the pages'
"Adding: ..." line. No model, no GPU, no browser."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, make_system

from secondlook.watch import confirm as C
from secondlook.watch import live_server as L
from secondlook.watch import tts as T
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg, WatchLoop
from secondlook.watch.plan import FastPlanner, Plan, WatchItem, fast_plan, plan_chain


# ------------------------------------------------------------------------------------------------ 2: the fast path
@pytest.mark.parametrize("text, mode, label, question", [
    ("Tell me when someone drinks.", "add", "someone drinks", "Is it true that someone drinks?"),
    ("alert me when anyone is walking", "add", "anyone walking", "Is someone walking?"),
    ("let me know when people sitting down", "add", "people sitting down", "Is someone sitting down?"),
    ("notify me if a person picks up or drops a cup", "add", "someone picks up or drops a cup", "Is it true that someone picks up or drops a cup?"),
    ("Watch for walking.", "add", "someone walking", "Is someone walking?"),
    ("Watch the person for walking.", "add", "someone walking", "Is someone walking?"),     # what split_scope makes of "Watch P1 for walking."
    ("watch P2 for waving", "add", "someone waving", "Is someone waving?"),
    ("Only watch for walking", "replace", "someone walking", "Is someone walking?"),
    ("watch only for someone waving", "replace", "someone waving", "Is someone waving?"),
    ("please tell me when somebody opens the door", "add", "somebody opens the door", "Is it true that somebody opens the door?"),
])
def test_fast_plan_keeps_the_users_words(text, mode, label, question):
    p = fast_plan(text, [])
    assert p is not None and p.mode == mode and p.decide is None and p.notes == []
    assert [(w.label, w.question) for w in p.watch] == [(label, question)]
    assert p.steps and p.steps[0].startswith("fast path")


@pytest.mark.parametrize("text", [
    "tell me when the kettle boils over",                       # no subject the code knows
    "tell me when someone opens the door, and say whether it is the front or the back",     # a choice
    "tell me when someone drinks and someone walks",            # two events
    "watch for a cat on the shelf",                             # not an -ing phrase
    "also tell me when someone waves",                          # the model decides add/replace
    "tell me which one is drinking",
    "what did P1 do",
    "stop watching the door",                                    # nothing on the list matches
    "",
])
def test_everything_else_goes_to_the_model(text):
    assert fast_plan(text, ["someone drinks"]) is None


def test_fast_plan_clear_and_remove():
    cur = ["someone drinks", "someone walking (P1)", "someone waves"]
    for t in ("clear all", "Stop everything.", "forget everything"):
        p = fast_plan(t, cur)
        assert p is not None and p.mode == "clear" and p.watch == []
    p = fast_plan("stop watching walking", cur)
    assert p.mode == "remove" and [w.label for w in p.watch] == ["someone walking (P1)"]
    p = fast_plan("Stop drinks.", cur)
    assert p.mode == "remove" and [w.label for w in p.watch] == ["someone drinks"]
    assert fast_plan("stop watching someone", cur) is None      # "someone" names no rule: it is not a content word


class Silent:
    """A planner backend that must not be asked."""
    def plan(self, instruction, current):
        raise AssertionError("the model was asked")


def make_loop(backend=None):
    events: list[dict] = []
    loop = WatchLoop(FastPlanner(backend or Silent(), log=lambda *a, **k: None), RealClock(), FrameBuffer(), events.append, WatchCfg())
    loop.add_rules = True
    return loop, events


def test_m145_sequence_adds_and_a_person_rule_never_removes_a_scene_rule():
    loop, events = make_loop()
    loop.focus = SimpleNamespace(selected="P1", bound={"P1": 3})
    loop._instruct("Tell me when someone drinks.", 0.0)
    loop._instruct("Watch P1 for walking.", 0.0)
    assert [w.label for w in loop.items] == ["someone drinks", "someone walking (P1)"]
    assert [w.scope for w in loop.items] == ["everyone", "P1"]
    assert events[-1]["mode"] == "add" and events[-1]["repairs"] == []
    loop._instruct("Only watch for waving", 0.0)      # "only": replaces the everyone rules, the person's stays
    assert [w.label for w in loop.items] == ["someone walking (P1)", "someone waving"] or \
           sorted(w.label for w in loop.items) == ["someone walking (P1)", "someone waving"]
    loop._instruct("stop watching walking", 0.0)
    assert [w.label for w in loop.items] == ["someone waving"]
    loop._instruct("clear all", 0.0)
    assert loop.items == []


def test_a_model_replace_without_a_replace_word_adds_and_just_replaces():
    class Replacer:
        def plan(self, instruction, current):
            return Plan("replace", [WatchItem("the kettle boiling", "Is the kettle boiling?")])
    loop, _ = make_loop(Replacer())
    loop.items = [WatchItem("someone drinks", "Is someone drinking?")]
    loop._instruct("tell me when the kettle boils", 0.0)
    assert [w.label for w in loop.items] == ["someone drinks", "the kettle boiling"]
    loop._instruct("just tell me when the kettle boils", 0.0)
    assert [w.label for w in loop.items] == ["the kettle boiling"]
    loop.items = [WatchItem("someone drinks", "Is someone drinking?")]
    loop.focus = SimpleNamespace(selected="P1", bound={"P1": 3})
    loop._instruct("watch P1 for the kettle", 0.0)      # a person's replace touches only that person's rules
    assert "someone drinks" in [w.label for w in loop.items]


def test_the_fast_path_takes_well_under_100_ms_and_logs_one_line():
    lines = []
    loop, events = make_loop()
    loop.be = FastPlanner(Silent(), log=lambda m, **k: lines.append(m))
    t0 = time.perf_counter()
    loop._instruct("tell me when someone drinks", loop.clock.now())
    assert time.perf_counter() - t0 < 0.1
    assert len(lines) == 1 and "plan fast" in lines[0] and "model_calls=0" in lines[0] and "repairs=0" in lines[0]
    assert events[-1]["plan_s"] < 0.1 and events[-1]["delay_s"] < 0.1


# ------------------------------------------------------------------------------------------------ 4: repairs
def test_planner_step_outputs_are_not_repairs_and_the_line_counts_both():
    steps = {"mode": '{\n "mode": "replace"\n}', "choice": '{"asks_choice": false, "options": []}',
             "events": '{"events":[{"label":"kettle boiling","question":"Is the kettle boiling?"}]}'}
    p = plan_chain(lambda system, user, schema, step: steps[step], "tell me when the kettle boils", [])
    assert p.notes == [] and [s.split(":")[0] for s in p.steps] == ["mode", "choice", "events"]      # every answer parsed at the first try
    lines = []

    class Model:
        def plan(self, instruction, current):
            return p
    FastPlanner(Model(), log=lambda m, **k: lines.append(m)).plan("tell me when the kettle boils", [])
    assert "plan model" in lines[0] and "model_calls=3" in lines[0] and "repairs=0" in lines[0]


# ------------------------------------------------------------------------------------------------ 2 in the live server
def test_the_live_server_applies_a_fast_instruction_at_once_without_the_loop_thread():
    loop, events = make_loop()
    system = SimpleNamespace(loop=loop, hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()), people=None)
    app = L.create_live_app(system, KEY)
    assert isinstance(system.loop.be, FastPlanner)
    with TestClient(app) as c:
        t0 = time.perf_counter()
        assert c.post("/api/instruct", json={"text": "Tell me when someone drinks."}, headers={"X-LV-Key": KEY}).status_code == 200
        while not [e for e in events if e["type"] == "instruction"] and time.perf_counter() - t0 < 2.0:
            time.sleep(0.005)       # the loop thread is not running: only the instruction's own thread can have applied it
        assert time.perf_counter() - t0 < 0.5
    assert [w.label for w in loop.items] == ["someone drinks"] and loop.q.empty()


# ------------------------------------------------------------------------------------------------ 1: speech and the lock
def test_parler_runs_outside_the_gpu_lock_unless_asked():
    assert not T.parler_gate_on({}) and not T.parler_gate_on({"LV_PARLER_GATE": "0"})
    assert T.parler_gate_on({"LV_PARLER_GATE": "1"}) and T.parler_gate_on({"LV_PARLER_GATE": "on"})


def test_a_confirm_that_waited_for_speech_is_counted_apart():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    held, release = threading.Event(), threading.Event()

    def speech():
        with gate.stage(C.TTS_STAGE), gate:
            held.set()
            release.wait(5)
    th = threading.Thread(target=speech)
    th.start()
    assert held.wait(2) and gate.holder == C.TTS_STAGE
    t = threading.Timer(0.15, release.set)
    t.start()
    with gate:      # a confirm
        pass
    th.join(2)
    s = waits.summary()
    assert s["confirm_behind_tts"]["n"] == 1 and s["confirm_behind_tts"]["max"] >= 0.1 and "confirm_behind_tts" in waits.line()
    assert gate.holder is None
    with gate:      # a confirm with the lock free: not counted
        pass
    assert waits.summary()["confirm_behind_tts"]["n"] == 1 and waits.summary()["confirm"]["n"] == 2 and waits.summary()["tts"]["n"] == 1


def test_presynthesis_stands_back_while_a_confirm_is_in_flight():
    rendered = []
    synth = SimpleNamespace(cached=lambda t, v: False, prefetch=lambda t, v: rendered.append(t) or True, engine=SimpleNamespace())
    pre = T.PreSynth(synth, lambda: ["Someone is here."], log=lambda *a, **k: None)
    pre.defer = lambda: True
    assert pre.step() == 0 and rendered == []
    pre.defer = lambda: False
    assert pre.step() == 1 and rendered == ["Someone is here."]


# ------------------------------------------------------------------------------------------------ 5: the event-loop watchdog
def test_the_watchdog_prints_the_stack_of_a_blocked_loop():
    out = []

    async def scenario():
        wd = L.LoopWatchdog(asyncio.get_running_loop(), threading.get_ident(), period_s=0.02, stall_s=0.1, log=lambda m, **k: out.append(m)).start()
        await asyncio.sleep(0.1)
        assert wd.stalls == 0 and out == []      # a free loop is not reported
        blocker(0.4)
        await asyncio.sleep(0.1)
        wd.stop()
        return wd

    def blocker(s):
        time.sleep(s)
    wd = asyncio.run(scenario())
    assert wd.stalls == 1 and len(out) == 1 and "blocked" in out[0] and "blocker" in out[0] and "time.sleep" in out[0]


def test_events_are_encoded_before_they_reach_the_event_loop():
    system = make_system()
    live = L.Live(system, KEY, None)
    got = []
    live.aio = SimpleNamespace(call_soon_threadsafe=lambda fn, *a: got.append(a))
    live.on_event({"type": "instruction", "text": "x", "labels": ["a"], "t": 1.0})
    enc, encs = got[0][1][None], got[0][2]      # T243: (flag, dashboard forms, phone forms, ...): one form per flag value
    assert isinstance(enc, L.Encoded) and json.loads(enc._text)["event"]["text"] == "x"      # `_text` is filled: no encoding on the loop
    assert len(encs) == 1 and encs[0][None]._text is not None


# ------------------------------------------------------------------------------------------------ 6: the pages
def test_the_pages_show_adding_at_once():
    dash = (L.STATIC / "dash.js").read_text()
    cam = (L.STATIC / "cam.html").read_text()
    assert '"Adding: " + text' in dash and "pendingShow(text)" in dash and "pendingClear(e.text)" in dash
    assert dash.index("pendingShow(text)") < dash.index('"/api/instruct", { method: "POST", body: { text, tz_offset_min: new Date().getTimezoneOffset() } }')
    assert 'say("Adding: " + text)' in cam and "pendingDone();" in cam
    assert cam.index('say("Adding: " + text)') < cam.index('fetch(camApi("/api/instruct")')      # the page's camera slot (R3 item 1)
