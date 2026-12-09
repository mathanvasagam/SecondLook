"""Unit tests for Memory v2 RAG & History retrieval fixes (strict person filter, deictic current person,
deterministic calendar date parsing, irregular verb lemmatization, recency tie-breaking, and history search)."""
import datetime as dt
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from secondlook.watch import history as H
from secondlook.watch import memory as M
from secondlook.watch import web


def _utc_ms(y, m, d, hh=0, mm=0, ss=0, offset_min=330) -> int:
    """Local wall time (default IST +05:30) -> UTC epoch ms."""
    return int(dt.datetime(y, m, d, hh, mm, ss, tzinfo=dt.UTC).timestamp() * 1000) - offset_min * 60_000


def test_irregular_verb_stem_and_fts_query():
    assert M.stem("drank") == M.stem("drinking") == M.stem("drinks") == M.stem("drink")
    assert M.stem("fell") == M.stem("falling") == M.stem("fall")
    assert M.stem("sat") == M.stem("sitting") == M.stem("sit")
    q = M.fts_query("did p3 ever drank water")
    assert '"drank"' in q and '"drink"' in q and '"water"' in q


def test_parse_calendar_time_natural_dates_and_iso():
    now = _utc_ms(2026, 12, 1, 21, 45, 0, offset_min=330)
    lo, hi = M.parse_calendar_time("did the person visible now drank water in december 1?", now, 330)
    assert lo == _utc_ms(2026, 12, 1, 0, 0, 0, 330)
    assert hi == _utc_ms(2026, 12, 2, 0, 0, 0, 330)

    lo2, hi2 = M.parse_calendar_time("on 29 nov", now, 330)
    assert lo2 == _utc_ms(2026, 11, 29, 0, 0, 0, 330)
    assert hi2 == _utc_ms(2026, 11, 30, 0, 0, 0, 330)

    # Date-only ISO in resolve_time must expand to full local day (not 1 ms)
    lo3, hi3 = M.resolve_time(M.TimeSpec(kind="absolute", start="2026-12-01", end=None), now, 330)
    assert hi3 - lo3 == 86_400_000

    # Today / yesterday / day parts
    lo_y, hi_y = M.parse_calendar_time("yesterday", now, 330)
    assert lo_y == _utc_ms(2026, 11, 30, 0, 0, 0, 330)
    assert hi_y == _utc_ms(2026, 12, 1, 0, 0, 0, 330)


def test_strict_person_filter_never_leaks_p1_for_p3_query(tmp_path):
    now = _utc_ms(2026, 12, 1, 21, 45, 0, 330)
    t_p1 = _utc_ms(2026, 11, 29, 20, 22, 59, 330)
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        mem.observe_caption(session="s1", person="P1", text="drinking water", t_ms=t_p1)
        mem.flush(5.0)

        def fake_plan(_sys, _user, _schema):
            return json.dumps({
                "intent": "when", "person": "P3", "who": None, "verb": "drink", "object": "water",
                "anchor": None, "relation": None, "time": {"kind": "none"},
            })

        asker = M.PastAsker(mem, fake_plan, clock=lambda: now / 1000.0)
        res = asker.ask("did p3 ever drank water", tz_offset_min=330)
        assert not res["observed"]
        assert "P1" not in res["answer"]
        assert "P3" in res["answer"]
    finally:
        mem.close()


def test_deictic_current_person_resolves_to_visible_p3_and_december_1(tmp_path):
    now = _utc_ms(2026, 12, 1, 21, 45, 0, 330)
    t_p1 = _utc_ms(2026, 11, 29, 20, 22, 59, 330)
    t_p3 = _utc_ms(2026, 12, 1, 21, 41, 1, 330)
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        mem.observe_caption(session="s1", person="P1", text="drinking water", t_ms=t_p1)
        mem.observe_caption(session="s2", person="P3", text="drinking water", t_ms=t_p3)
        mem.flush(5.0)

        class FakeKfs:
            def window(self, lo, hi, session=None, limit=16):
                if hi >= now - 15_000 and lo <= now:
                    return [SimpleNamespace(t_ms=now - 2000, jpeg=b"\xff\xd8\xff", tracks=[{"label": "P3", "box": [0, 0, 10, 10]}])]
                return []

        def fake_plan(_sys, _user, _schema):
            return json.dumps({
                "intent": "when", "person": None, "who": "the person visible now", "verb": "drink", "object": "water",
                "anchor": None, "relation": None, "time": {"kind": "none"},
            })

        asker = M.PastAsker(mem, fake_plan, keyframes=FakeKfs(), clock=lambda: now / 1000.0)
        res = asker.ask("did the person visible now drank water in december 1?", tz_offset_min=330)
        assert res["observed"]
        assert [p["person"] for p in res["people"]] == ["P3"]
        assert "P3" in res["answer"]
        assert "P1" not in res["answer"]
    finally:
        mem.close()


def test_strongest_run_cross_day_recency_tiebreak():
    t_old = _utc_ms(2026, 11, 29, 20, 22, 0, 330)
    t_new = _utc_ms(2026, 12, 1, 21, 41, 0, 330)
    ms = [
        {"session": "s1", "lo": t_old, "hi": t_old + 2000, "rank": 0, "p": 0.97},
        {"session": "s2", "lo": t_new, "hi": t_new + 2000, "rank": 1, "p": 0.95},
    ]
    top, _run = M.strongest_run(ms, lambda m: m["p"])
    assert top["lo"] == t_new


def test_history_search_and_route(tmp_path):
    t = _utc_ms(2026, 12, 1, 21, 41, 0, 330) / 1000.0
    hs = H.HistoryStore(tmp_path, clock=lambda: t)
    try:
        hs.record({"type": "alert", "label": "drinking water", "person": "P3", "p_yes": 0.92, "t": 1.0, "sentence": "P3 is drinking water"})
        hs.record({"type": "alert", "label": "falling down", "person": "P1", "p_yes": 0.95, "t": 2.0, "sentence": "P1 fell down"})
        hs.flush()

        got = hs.search(q="drank water", person="P3")
        assert len(got) == 1 and got[0]["person"] == "P3"

        app = FastAPI()
        web.add_history_routes(app, hs)
        client = TestClient(app)
        r = client.get("/api/history/search", params={"q": "drank water", "person": "p3"})
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 1 and data["alerts"][0]["person"] == "P3"
    finally:
        hs.close()
