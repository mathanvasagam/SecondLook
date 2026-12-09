"""5 Dec 2026: the planner model reads what an instruction means (JSON) before code makes a rule, a routine or a question of it."""
from __future__ import annotations

import json
from types import SimpleNamespace

from tests.unit.test_routines import served  # noqa: F401 - the fixture

from secondlook.watch import intent as IN
from secondlook.watch import temporal as T


def answer(**kw):
    base = {"kind": "rule", "instruction": "", "person": "", "action": "", "by_time": "", "min_count": 1}
    return json.dumps({**base, **kw})


def test_read_validates_the_models_json_and_falls_back_on_failure():
    got = IN.read(lambda s, u, schema, step: answer(kind="routine", person="mom", action="drink water", by_time="21:00",
                                                     min_count=2), "make sure mom drinks water twice before 9 pm")
    assert got.kind == "routine" and IN.by_min(got) == 21 * 60 and got.min_count == 2 and IN.person_of(got) == "mom"
    assert IN.read(None, "x") is None
    assert IN.read(lambda *a: "not json", "tell me when P1 falls") is None
    assert IN.read(lambda *a: json.dumps({"kind": "dance"}), "tell me when P1 falls") is None

    def boom(*a):
        raise RuntimeError("engine restarting")
    assert IN.read(boom, "tell me when P1 falls") is None
    assert IN.person_of(IN.Intent("routine", person="person 2")) == "P2" and IN.person_of(IN.Intent("routine", person="someone")) is None


def test_the_clear_sentence_is_used_only_when_it_keeps_what_was_said():
    ok = [("tell me if ashok doesnt drink within next 5 seconds", "tell me if ashok does not drink within 5 seconds"),
          ("give P2 ten minutes to take his pills, otherwise let me know", "tell me if P2 does not take his pills within 10 minutes"),
          ("if grandma lies on the floor more than half a minute I need to know",
           "tell me if grandma lies on the floor for more than 30 seconds"),
          ("at night ping me when the front door opens", "tell me when the front door opens between 22:00 and 06:00")]
    for said, clear in ok:
        assert IN.use_instruction(IN.Intent("rule", clear), said) == clear
    bad = [("also tell me when the cat jumps", "tell me when the cat jumps"),          # "also" decides add
           ("tell me when P1 falls", "tell me when P3 falls"),                          # a label not said
           ("tell me when the dog barks at the mailman", "tell me when someone waves")]  # other content
    for said, clear in bad:
        assert IN.use_instruction(IN.Intent("rule", clear), said) == said
    assert IN.use_instruction(IN.Intent("chatter", "tell me when x"), "thanks") == "thanks"


def test_the_clear_sentence_reads_as_a_deadline():
    tm = T.parse_temporal("tell me if someone does not drink within 5 seconds")
    assert tm.due_s == 5 and "drink" in tm.text
    assert T.parse_temporal("tell me if P1 doesnt drink within next 5 seconds").due_s == 5      # the user's own words too
    assert T.parse_temporal("alert me if P2 does not sit down in next 2 minutes").due_s == 120


def test_the_server_makes_a_routine_from_any_wording(served):  # noqa: F811
    system, c, _mem = served
    system.loop.be = SimpleNamespace(ask=lambda s, u, schema, step: answer(
        kind="routine", person="P1", action="drink water", by_time="21:00", min_count=2))
    assert system.loop.submit("make sure P1 drinks water twice before 9 pm") == "instruction"
    (r,) = c.app.state.live.routines.list()
    assert r.person == "P1" and r.what == "drink water" and r.min_count == 2 and r.by_min == 21 * 60
    assert system.loop.submitted == []
    r = c.post("/api/instruct/preview", json={"text": "make sure P1 drinks water twice before 9 pm"})
    assert r.status_code in (200, 404) and (r.status_code == 404 or r.json()["mode"] == "routine")


def test_the_server_plans_the_clear_sentence(served):  # noqa: F811
    system, _c, _mem = served
    seen = []

    def ask(s, u, schema, step):
        seen.append((u, step))
        return answer(instruction="tell me if someone does not drink within 5 seconds")
    system.loop.be = SimpleNamespace(ask=ask)
    system.loop.submit("tell me if someone doesnt drink within next 5 seconds")
    assert seen == [("tell me if someone doesnt drink within next 5 seconds", "intent")]
    assert system.loop.submitted == ["tell me if someone does not drink within 5 seconds"]


def test_without_a_model_the_words_go_on_unchanged(served):  # noqa: F811
    system, _c, _mem = served
    system.loop.submit("tell me when someone waves")
    assert system.loop.submitted == ["tell me when someone waves"]
