"""Opt-in person names: face.py aliases, memory forget_person and named questions in PastAsker."""
from __future__ import annotations

import json

import pytest
from tests.unit.test_t229_face import Clock, crop, memory  # noqa: F401 - fixtures of the face tests

from secondlook.watch import face as FC
from secondlook.watch import memory as M

C = {"by": "guardian", "date": "2026-12-01"}      # a consent record (needed with every name)


def test_alias_set_unique_and_persisted(tmp_path):
    m = memory(tmp_path)
    m.session_id = "s1"
    m.process((1, crop(3), 0.0))
    m.bind(1, "P1")
    m.process((2, crop(5), 0.0))
    m.bind(2, "P2")
    got = m.set_alias("P1", "Mom", C)
    assert got["alias"] == "Mom" and m.pid_of_alias("mom") == got["pid"]
    with pytest.raises(ValueError):
        m.set_alias("P2", "MOM", C)                         # taken
    with pytest.raises(ValueError):
        m.set_alias("P2", "1nvalid", C)
    with pytest.raises(KeyError):
        m.set_alias("P9", "Dad", C)
    assert m.aliases()["Mom"]["person_ids"] == ["P1@s1"] and m.aliases()["Mom"]["label"] == "P1"
    m.save()
    m2 = memory(tmp_path)
    assert m2.aliases()["Mom"]["person_ids"] == ["P1@s1"] and m2.aliases()["Mom"]["label"] is None     # not live after a restart
    m2.set_alias(got["pid"], "")
    assert m2.aliases() == {}


def test_named_in_whole_words_only(tmp_path):
    m = memory(tmp_path)
    m.session_id = "s2"
    m.process((1, crop(3), 0.0))
    m.bind(1, "P3")
    m.set_alias("P3", "Al", C)
    assert [h["name"] for h in m.named_in("when did al arrive?")] == ["Al"]
    assert m.named_in("did someone take the alarm clock?") == []


def test_forget_person_and_named_questions(tmp_path):
    now = 1_800_000_000_000
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        mem.anchor_ms = lambda: 0
        base = (now - 3_600_000) / 1000.0
        for i, (sess, lab) in enumerate((("s1", "P1"), ("s2", "P4"), ("s2", "P5"))):
            mem.observe_alert(session=sess, alert_id=f"{sess}-a{i}", label="someone drinks water", person=lab, t=base + 600 * i,
                              confidence=0.9)
        mem.flush(5.0)

        def plan(_s, _u, _sch):
            return json.dumps({"intent": "when", "person": None, "who": "Mom", "verb": "drink", "object": "water", "anchor": None,
                               "relation": None, "time": {"kind": "none"}})

        a = M.PastAsker(mem, plan, clock=lambda: now / 1000.0)
        a.named = lambda text: [{"name": "Mom", "person_ids": ["P1@s1", "P4@s2"]}] if "mom" in text.lower() else []
        res = a.ask("how many times did Mom drink water?", tz_offset_min=0)
        assert res["count"] == 2                          # P5 is someone else
        assert mem.forget_person("P4@s2") == 1
        assert a.ask("how many times did Mom drink water?", tz_offset_min=0)["count"] == 1
    finally:
        mem.close()


def test_export_lists_alias(tmp_path):
    m = memory(tmp_path)
    m.process((1, crop(3), 0.0))
    m.bind(1, "P1")
    m.set_alias("P1", "Grandpa Joe", C)
    assert m.export()["people"][0]["alias"] == "Grandpa Joe"
    assert FC.ALIAS_RE.match("O'Neil") and not FC.ALIAS_RE.match("x" * 40)


def test_a_name_needs_consent_kept_with_it_and_forgotten_with_it(tmp_path):
    """UI redesign section 10: naming records whose consent and the date, in the (encrypted) gallery; clearing or forgetting drops it."""
    m = memory(tmp_path)
    m.process((1, crop(3), 0.0))
    m.bind(1, "P1")
    for bad in (None, {}, {"by": "a friend", "date": "2026-12-01"}, {"by": "guardian", "date": "yesterday"},
                {"by": "guardian", "date": "2026-13-01"}):
        with pytest.raises(ValueError):
            m.set_alias("P1", "Mom", bad)
    got = m.set_alias("P1", "Mom", {"by": "the person", "date": "2026-12-02", "extra": "dropped"})
    assert got["consent"] == {"by": "the person", "date": "2026-12-02"}
    assert m.aliases()["Mom"]["consent"] == got["consent"] and m.export()["people"][0]["consent"] == got["consent"]
    m.save()
    m2 = memory(tmp_path)
    assert m2.aliases()["Mom"]["consent"] == got["consent"]      # stored with the name
    m2.set_alias(got["pid"], "")
    assert m2.aliases() == {} and m2.people[got["pid"]].consent is None
    m2.set_alias(got["pid"], "Mom", C)
    assert m2.forget_pid(got["pid"]) and m2.aliases() == {}
