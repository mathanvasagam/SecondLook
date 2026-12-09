"""Unit tests for Memory v2 who-action verification and non-anchor not_seen short-circuit."""
from __future__ import annotations

import datetime as dt

import pytest

from secondlook.watch import keyframes as K
from secondlook.watch import memory as M

T0 = int(dt.datetime(2026, 11, 29, 12, 0, 0, tzinfo=dt.UTC).timestamp() * 1000)


class Clock:
    def __init__(self, t: int = T0 + 300_000) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t / 1000.0


class Verifier:
    def __init__(self, yes: set[int] | None = None) -> None:
        self.yes = set(yes or ())
        self.calls: list[list[dict]] = []
        self.events: list[str] = []

    def __call__(self, items: list[dict]) -> list[float]:
        self.calls.append(items)
        self.events.extend(dict.fromkeys(it["question"] for it in items))
        return [0.9 if any((t - T0) // 1000 in self.yes for t in it["t_ms"]) else 0.1 for it in items]


def hit(sec: int, *, key: str = "k", text: str = "P1 holds a dish.") -> dict:
    t = T0 + sec * 1000
    return {"key": f"{key}_{sec}", "session": "s1", "source": "caption", "person": "P1", "person_id": "",
            "start_ms": t, "end_ms": t + 4000, "text": text, "score": 1.0}


def frames_every_second(st: K.KeyframeStore, start_s: int, stop_s: int) -> None:
    for s in range(start_s, stop_s):
        st.add("s1", T0 + s * 1000, b"jpg", [])


def plan2(intent: str = "what", **kw) -> M.AskPlan2:
    return M.AskPlan2(intent=intent, time=M.TimeSpec(kind="none"), **kw)


def _asker(mem: M.MemoryStore, plan: M.AskPlan2, hits: list[dict], verifier, st: K.KeyframeStore, relook=None):
    a = M.PastAsker(mem, lambda *x: plan.model_dump_json(), relook=relook, clock=Clock(), keyframes=st, verify=verifier)
    a.candidates = lambda *x, **kw: hits
    a.net = lambda *x, **kw: hits
    return a


@pytest.fixture
def mem(tmp_path):
    st = M.MemoryStore(tmp_path / "m.sqlite")
    yield st
    st.close()


def test_who_question_verifies_full_action_on_pairs_not_bare_object(mem):
    st = K.KeyframeStore(None, None, ram_mb=10)
    frames_every_second(st, 95, 110)
    v = Verifier(yes={100, 102})
    a = _asker(mem, plan2(intent="what", verb="holding", object="a dish"), [hit(100)], v, st)
    res = a.ask("Who was holding a dish?", tz="UTC")
    assert v.events == ["Do these pictures show someone holding a dish? Answer yes or no."]
    assert all(len(it["t_ms"]) == 2 for it in v.calls[0])
    assert res["verify"]["passed"] == 1 and not res["verify"]["uncertain"]


def test_non_anchor_all_below_verify_p_returns_not_observed_without_relook(mem):
    st = K.KeyframeStore(None, None, ram_mb=10)
    frames_every_second(st, 95, 110)
    relook_calls = []
    a = _asker(mem, plan2(intent="when", verb="making", object="a sandwich"), [hit(100, text="P1 at sink.")],
               Verifier(), st, relook=lambda *x: relook_calls.append(x) or "At 12:01:40 pm, someone made a sandwich.")
    res = a.ask("When was someone making a sandwich?", tz="UTC")
    assert res["answer"].startswith("Not observed:")
    assert res["verify"]["uncertain"] is True and res["verify"]["passed"] == 0
    assert relook_calls == []


def test_anchor_uncertain_fallback_stays_unchanged(mem):
    st = K.KeyframeStore(None, None, ram_mb=10)
    frames_every_second(st, 195, 210)
    a = _asker(mem, plan2(anchor="closing a door", relation="after"), [hit(200, text="P1 walked away.")], Verifier(), st)
    res = a.ask("What happened after closing a door?", tz="UTC")
    assert res["verify"]["uncertain"] is True
    assert res["answer"].startswith("Not observed:")


def test_non_who_what_object_question_keeps_object_event_and_single_frame(mem):
    st = K.KeyframeStore(None, None, ram_mb=10)
    frames_every_second(st, 95, 110)
    v = Verifier(yes={100})
    a = _asker(mem, plan2(intent="what", verb="holding", object="a bowl"), [hit(100, text="P1 holds a bowl.")], v, st)
    res = a.ask("What was in a bowl?", tz="UTC")
    assert v.events == ["Does this picture show a bowl? Answer yes or no."]
    assert all(len(it["t_ms"]) == 1 for it in v.calls[0])
    assert res["verify"]["passed"] == 1
