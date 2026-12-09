"""4 Dec 2026, seen live: "did this person scratched their head before 8pm" answered "Not observed: I found nothing in memory about
this person scratched their head", with four head scratches of P1 at 17:45 in the history. The planner put the asked action itself in
`anchor` (the time "before 8pm" is the time, not an event); an anchor is only kept where the question names an event after before /
after / during / while / when."""
import json

import pytest

from secondlook.watch import memory as M


class Clock:
    def __call__(self):
        return 1_800_000_000.0


def planner(plan: dict):
    return lambda system, text, schema: json.dumps(plan)


@pytest.fixture
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=Clock(), tick_s=0.05)
    yield m
    m.close()


BAD = {"intent": "point", "person": None, "who": None, "verb": None, "object": None, "anchor": "this person scratched their head",
       "relation": "before", "time": {"kind": "none"}}


def test_the_asked_action_is_not_an_anchor(mem):
    p = M.PastAsker(mem, planner(BAD), clock=Clock()).plan2("did this person scratched their head before 8pm")
    assert p.anchor is None and p.relation is None
    assert p.verb == "scratched" and p.object == "head"


def test_a_planned_verb_is_kept(mem):
    p = M.PastAsker(mem, planner(dict(BAD, verb="scratch", object="head")), clock=Clock()).plan2("did he scratch his head before 8 pm?")
    assert p.anchor is None and (p.verb, p.object) == ("scratch", "head")


@pytest.mark.parametrize("text, anchor", [
    ("What was the person doing before they started fixing their hair?", "they started fixing their hair"),
    ("What did P1 do after the bus arrived?", "the bus arrived"),
    ("Was anyone on the phone while the kettle was boiling?", "the kettle was boiling"),
])
def test_a_real_event_anchor_stays(mem, text, anchor):
    p = M.PastAsker(mem, planner(dict(BAD, intent="what", anchor=anchor, relation=None)), clock=Clock()).plan2(text)
    assert p.anchor == anchor


def test_anchor_in_question():
    assert not M.anchor_in_question("did this person scratched their head before 8pm", "this person scratched their head")
    assert M.anchor_in_question("what did she do after she opened the door", "she opened the door")
