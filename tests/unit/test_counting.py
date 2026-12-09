"""Count questions about the past (watch/counting.py and PastAsker._count)."""
from __future__ import annotations

import json

import pytest

from secondlook.watch import counting as C
from secondlook.watch import memory as M


def r(s, e, source="alert", aid=None):
    return {"start_ms": s, "end_ms": e, "source": source, "evidence": {"alert_id": aid} if aid else {}}


@pytest.mark.parametrize("q,yes", [("how many times did P1 drink water today?", True), ("How often did someone fall?", True),
                                   ("when did P1 drink water?", False)])
def test_is_count_question(q, yes):
    assert C.is_count_question(q) is yes


def test_merge_runs_by_gap():
    runs = C.merge_runs([r(0, 4000), r(8000, 12000), r(30_000, 34_000), r(2000, 5000)], C.RULE_GAP_MS)
    assert [(x["start_ms"], x["end_ms"], x["n"]) for x in runs] == [(0, 12000, 3), (30_000, 34_000, 1)]


def test_rule_rows_beat_notes():
    rows = [r(100_000, 104_000, "caption"), r(50_000, 54_000, "alert", "s-a1")]
    runs, basis = C.count_from_rows(rows)
    assert basis == "rule" and len(runs) == 1 and C.thumb_of(runs[0]) == "/api/history/alerts/s-a1/thumb.jpg"
    rows.append(r(0, 4000, "caption"))
    runs, basis = C.count_from_rows([x for x in rows if x["source"] == "caption"])
    assert basis == "notes" and len(runs) == 2
    assert C.count_from_rows([]) == ([], None)


def test_notes_count_the_time_before_a_rule_was_added():
    """R5 M6: a rule added at 14:00 does not blank the notes of 08:00-14:00: notes before the rule's first row still count (basis
    "mixed"); notes after it are left to the rule."""
    rows = [r(0, 4000, "caption"), r(100_000, 104_000, "caption"), r(50_000, 54_000, "alert", "s-a1")]
    runs, basis = C.count_from_rows(rows)
    assert basis == "mixed" and [x["start_ms"] for x in runs] == [0, 50_000]
    assert "before the rule's first sighting" in C.count_answer(runs, basis, "drink water", "today", str)["answer"]


def test_count_answer_text():
    out = C.count_answer(C.merge_runs([r(0, 1), r(60_000, 60_001)], 0), "rule", "drink water", "today", lambda ms: f"t{ms}")
    assert out["count"] == 2 and out["answer"].startswith("2 times today: t0, t60000 (counted from the watch rule")
    none = C.count_answer([], "rule", "drink water", "today", str)
    assert none["count"] == 0 and none["answer"].startswith("Not seen today")


def test_past_asker_counts_alert_occurrences(tmp_path):
    now = 1_800_000_000_000
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        base = (now - 3_600_000) / 1000.0
        mem.anchor_ms = lambda: 0          # loop time = epoch seconds here
        for i, t in enumerate((base, base + 3, base + 600, base + 1800)):      # the first two are one occurrence
            mem.observe_alert(session="s1", alert_id=f"s1-a{i}", label="someone drinks water", person="P1", t=t, confidence=0.9)
        mem.flush(5.0)

        def plan(_s, _u, _sch):
            return json.dumps({"intent": "when", "person": None, "who": None, "verb": "drink", "object": "water", "anchor": None,
                               "relation": None, "time": {"kind": "none"}})

        res = M.PastAsker(mem, plan, clock=lambda: now / 1000.0).ask("how many times did someone drink water?", tz_offset_min=0)
        assert res["path"] == "count" and res["count"] == 3 and res["basis"] == "rule"
        assert res["answer"].startswith("3 times") and len(res["times_ms"]) == 3
    finally:
        mem.close()
