"""T300: event consolidation for the history and the dashboard (VSS: "chunks are not events"). Alerts of one rule that keep
confirming are one event: merge while the gap is <= max_inter_alert_gap_s and the span <= max_event_s; split on "gap" or "outer".
No GPU, no Modal."""
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient
from test_attrib_bac import of
from test_attrib_periodic import pc_loop, tick
from test_history import DOOR, FakeBuffer, FakeLoop, alert_ev
from test_live_server import ALERT, KEY, make_system

from secondlook.watch import history as H
from secondlook.watch import live_server as L
from secondlook.watch import web
from secondlook.watch.loop import EVENT_GAP_S

RULE = "opens the door"


def pt(kind, t, rule=RULE, person=None, p=0.8, aid=None, wall=None):
    return {"kind": kind, "rule": rule, "person": person, "t": t, "p": p, "wall": wall or f"2026-01-01T00:{int(t or 0) // 60:02d}:{int(t or 0) % 60:02d}Z",
            "id": aid, "question": "Is the door opening?", "scope": person or "everyone", "sentence": None}


def al(t, aid, **kw):
    return pt("alert", t, aid=aid, **kw)


def up(t, **kw):
    return pt("update", t, **kw)


# ------------------------------------------------------------------------------------------------ the merge and split rule
def test_chunks_within_the_gap_are_one_event_with_count_span_and_peak():
    evs = H.consolidate([al(10.0, "a1", p=0.7), up(14.0, p=0.95), up(18.0, p=0.8)], gap_s=6.0, max_event_s=120.0)
    assert len(evs) == 1
    e = evs[0]
    assert (e["t_start"], e["t_end"], e["count"], e["n_alerts"], e["peak_p"]) == (10.0, 18.0, 3, 1, 0.95)
    assert e["alert_id"] == "a1" and e["thumb"] == "/api/history/alerts/a1/thumb.jpg" and e["split"] is None and e["id"] == "e-a1"


def test_the_gap_limit_is_inclusive_and_a_larger_gap_splits():
    inside = H.consolidate([al(10.0, "a1"), al(16.0, "a2")], 6.0, 120.0)           # gap == 6.0: merged
    assert len(inside) == 1 and inside[0]["n_alerts"] == 2 and inside[0]["count"] == 2
    gap = H.consolidate([al(10.0, "a1"), al(16.01, "a2")], 6.0, 120.0)
    assert [(e["alert_id"], e["split"]) for e in gap] == [("a1", None), ("a2", "gap")]


def test_the_span_limit_splits_a_long_run_as_outer_and_the_continuation_shows_the_alert_before_it():
    pts = [al(0.0, "a1")] + [up(float(t)) for t in range(5, 136, 5)]                  # one sighting every 5 s for 135 s
    evs = H.consolidate(pts, gap_s=6.0, max_event_s=120.0)
    assert [e["split"] for e in evs] == [None, "outer"]
    first, cont = evs
    assert first["t_start"] == 0.0 and first["t_end"] == 120.0 and first["n_alerts"] == 1
    assert cont["t_start"] == 125.0 and cont["n_alerts"] == 0 and cont["alert_id"] == "a1" and cont["id"] == "e-a1.1"
    assert first["count"] + cont["count"] == 1 + 27                                     # no sighting is lost or counted twice
    assert cont["thumb"] == first["thumb"]


def test_rules_and_people_are_separate_events_and_a_point_without_a_time_is_its_own():
    evs = H.consolidate([al(10.0, "a1"), al(11.0, "a2", person="P1"), al(12.0, "a3", rule="waves"), al(None, "a4"), up(13.0)], 6.0, 120.0)
    got = sorted((e["rule"], e["person"] or "", e["n_alerts"], e["count"]) for e in evs)
    # the door alert at None and the update at 13 s are one event (a1 is 10 s, a4 has no time: its own); P1 and "waves" are apart
    assert got == [("opens the door", "", 1, 1),("opens the door", "", 1, 2), ("opens the door", "P1", 1, 1),
                   ("waves", "", 1, 1)]


def test_an_update_is_ordered_after_the_alert_of_the_same_time():
    evs = H.consolidate([up(10.0), al(10.0, "a1")], 6.0, 120.0)
    assert len(evs) == 1 and evs[0]["alert_id"] == "a1" and evs[0]["split"] is None


# ------------------------------------------------------------------------------------------------ the store
def fresh(tmp_path, **kw):
    kw.setdefault("stats_every_s", 3600)
    kw.setdefault("commit_every_s", 3600)
    return H.HistoryStore(tmp_path, **kw)


def update_ev(t, count, label=RULE, **kw):
    return {"type": "event_update", "t": t, "label": label, "t_start": 12.0, "t_end": t, "count": count, "p_yes": 0.9, **kw}


def test_the_store_groups_alerts_and_updates_and_keeps_the_raw_alerts(tmp_path):
    s = fresh(tmp_path, max_inter_alert_gap_s=6.0)
    loop = FakeLoop([DOOR])
    s.attach(object(), FakeBuffer(), loop)
    try:
        loop.emit(alert_ev(t=12.0))
        for k, t in enumerate((15.0, 19.0), 2):
            loop.emit(update_ev(t, k))
        loop.emit(alert_ev(t=40.0))                                    # 21 s later: a new event
        loop.emit(alert_ev(label="waves", t=41.0))
        s.flush()
        d = s.session(s.session_id)
        assert d["n_alerts"] == 3 and len(d["alerts"]) == 3 and d["n_events"] == 3         # the raw alerts stay
        door = [e for e in d["events"] if e["rule"] == RULE]
        assert sorted((e["t_start"], e["t_end"], e["count"], e["n_alerts"]) for e in door) == [(12.0, 19.0, 3, 1), (40.0, 40.0, 1, 1)]
        e = next(e for e in door if e["count"] == 3)
        assert e["thumb"] == f"/api/history/alerts/{e['alert_id']}/thumb.jpg" and e["peak_p"] == 0.9 and e["question"] == DOOR["question"]
        assert e["alert_id"] == next(a["id"] for a in d["alerts"] if a["t"] == 12.0)
        assert [x["wall_start"] for x in d["events"]] == sorted((x["wall_start"] for x in d["events"]), reverse=True)
    finally:
        s.close()


def test_analytics_count_events_and_keep_the_raw_count(tmp_path):
    s = fresh(tmp_path, max_inter_alert_gap_s=6.0)
    loop = FakeLoop([DOOR])
    s.attach(object(), FakeBuffer(), loop)
    try:
        for t in (10.0, 14.0, 18.0):                                   # three alerts 4 s apart: one event (a short loop gap)
            loop.emit(alert_ev(t=t))
        loop.emit(update_ev(20.0, 4))
        loop.emit(alert_ev(t=60.0))
        loop.emit(alert_ev(label="waves", t=61.0, person="P1"))
        s.flush()
        sm = s.summary(7)
        assert sm["n_alerts"] == 5 and sm["n_events"] == 3
        assert sm["per_rule"] == [{"rule": RULE, "count": 2, "raw": 4}, {"rule": "waves", "count": 1, "raw": 1}]
        assert sum(r["count"] for r in sm["per_person"]) == 5 and sum(r["count"] for r in sm["per_hour"]) == 5      # raw, unchanged
    finally:
        s.close()


def test_max_event_s_splits_in_the_store(tmp_path):
    s = fresh(tmp_path, max_inter_alert_gap_s=6.0, max_event_s=10.0)
    loop = FakeLoop([DOOR])
    s.attach(object(), FakeBuffer(), loop)
    try:
        loop.emit(alert_ev(t=0.0))
        for k, t in enumerate(range(4, 25, 4), 2):
            loop.emit(update_ev(float(t), k))
        s.flush()
        d = s.session(s.session_id)
        assert [e["split"] for e in sorted(d["events"], key=lambda e: e["t_start"])] == [None, "outer", "outer"]
        assert sum(e["count"] for e in d["events"]) == 7 and sum(e["n_alerts"] for e in d["events"]) == 1
    finally:
        s.close()


OLD_SCHEMA = """
CREATE TABLE sessions(id TEXT PRIMARY KEY, started TEXT NOT NULL, ended TEXT, device TEXT);
CREATE TABLE rules(session TEXT NOT NULL, label TEXT NOT NULL, question TEXT, scope TEXT NOT NULL, added TEXT NOT NULL, removed TEXT);
CREATE TABLE alerts(id TEXT PRIMARY KEY, session TEXT NOT NULL, t REAL, wall TEXT NOT NULL, rule TEXT NOT NULL,
                    scope TEXT NOT NULL, person TEXT, p REAL, confirm_p REAL, sentence TEXT, latency_s REAL);
CREATE TABLE checks(session TEXT NOT NULL, t REAL, person TEXT, rule TEXT, p REAL);
CREATE TABLE stats(session TEXT NOT NULL, t REAL, fps_in REAL, rtt_ms REAL, window_s REAL);
"""


def test_an_old_history_file_without_the_event_table_still_loads(tmp_path):
    now = time.time()
    db = sqlite3.connect(tmp_path / "history.sqlite")
    db.executescript(OLD_SCHEMA)
    db.execute("INSERT INTO sessions VALUES('s-old', ?, ?, 'Pixel')", (H.iso(now - 600), H.iso(now - 300)))
    db.execute("INSERT INTO rules VALUES('s-old', ?, 'q?', 'everyone', ?, NULL)", (RULE, H.iso(now - 600)))
    for k, (t, dw) in enumerate(((10.0, 500), (14.0, 496), (40.0, 470))):
        db.execute("INSERT INTO alerts VALUES(?,?,?,?,?,?,NULL,0.8,0.9,NULL,1.5)", (f"s-old-a{k}", "s-old", t, H.iso(now - dw), RULE, "everyone"))
    db.commit()
    db.close()
    s = fresh(tmp_path, max_inter_alert_gap_s=6.0)
    try:
        d = s.session("s-old")
        assert d["n_alerts"] == 3 and d["n_events"] == 2 and len(d["alerts"]) == 3
        assert sorted((e["count"], e["n_alerts"], e["alert_id"]) for e in d["events"]) == [(1, 1, "s-old-a2"), (2, 2, "s-old-a0")]
        sm = s.summary(7)
        assert sm["n_alerts"] == 3 and sm["n_events"] == 2 and sm["per_rule"] == [{"rule": RULE, "count": 2, "raw": 3}]
        assert s.sessions()["sessions"][-1]["n_alerts"] == 3
    finally:
        s.close()


def test_the_api_shapes_carry_the_events(tmp_path):
    s = fresh(tmp_path, max_inter_alert_gap_s=6.0)
    loop = FakeLoop([DOOR])
    s.attach(object(), FakeBuffer(), loop)
    try:
        loop.emit(alert_ev(t=12.0, person="P1"))
        loop.emit(update_ev(15.0, 2, person="P1"))
        s.flush()
        c = TestClient(web.create_app(loop, None, None, history=s))
        d = c.get(f"/api/history/sessions/{s.session_id}").json()
        assert d["n_events"] == 1 and set(d["events"][0]) == {
            "id", "rule", "question", "scope", "person", "t_start", "t_end", "wall_start", "wall_end", "count", "n_alerts", "peak_p",
            "alert_id", "thumb", "split", "sentence"}
        assert c.get(d["events"][0]["thumb"]).status_code in (200, 404)           # the thumbnail route of the first alert
        sm = c.get("/api/history/summary?days=7").json()
        assert sm["n_events"] == 1 and set(sm["per_rule"][0]) == {"rule", "count", "raw"}
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------ settings
def test_settings_live_in_the_history_config_and_follow_the_loop_gap(tmp_path):
    cfg = H.load_cfg()
    assert cfg["max_event_s"] == 120 and cfg["max_inter_alert_gap_s"] is None
    s = fresh(tmp_path / "a")
    try:
        assert s.max_event_s == 120.0 and s.gap_s() == EVENT_GAP_S          # default: the loop's EVENT_GAP_S
        loop = FakeLoop()
        loop.event_gap_s = 9.0
        s.attach(object(), FakeBuffer(), loop)
        assert s.gap_s() == 9.0                                             # LV_EVENT_GAP_S: the history groups as the loop does
    finally:
        s.close()
    s = fresh(tmp_path / "b", max_inter_alert_gap_s=3.0)
    try:
        assert s.gap_s() == 3.0
    finally:
        s.close()


def test_bad_settings_are_errors(tmp_path):
    bad = tmp_path / "h.yaml"
    for text, exc in (("keep_days: 30\nmax_event_s: 0\nmax_inter_alert_gap_s: null\n", ValueError),
                      ("keep_days: 30\nmax_event_s: 120\nmax_inter_alert_gap_s: -1\n", ValueError),
                      ("keep_days: 30\nmax_event_s: x\nmax_inter_alert_gap_s: null\n", TypeError),
                      ("keep_days: 30\nmax_inter_alert_gap_s: null\n", ValueError),
                      ("keep_days: 30\nmax_event_s: 120\nmax_inter_alert_gap_s: 6\nmax_event: 1\n", ValueError)):
        bad.write_text(text)
        with pytest.raises(exc):
            H.load_cfg(bad)


# ------------------------------------------------------------------------------------------------ the loop is the source
def test_an_ongoing_action_is_one_alert_one_event_and_one_sentence_slot(tmp_path):
    """The loop emits the alert (the only message that is spoken or sent) once; the history shows one event for it."""
    be, ev, loop, clk = pc_loop({"P1": 0.9}, rearm_s=4.0)
    loop.event_gap_s = EVENT_GAP_S
    s = fresh(tmp_path)
    s.attach(object(), FakeBuffer(), loop)
    try:
        for _ in range(3):
            tick(loop, clk, 2.0)
        be.attrib_answers["P1"] = 0.1
        for _ in range(2):
            tick(loop, clk, 2.0)
        be.attrib_answers["P1"] = 0.9
        tick(loop, clk, 2.0)
        assert len(of(ev, "alert")) == 1 and [u["count"] for u in of(ev, "event_update")] == [2, 3, 4]
        s.flush()
        d = s.session(s.session_id)
        assert d["n_alerts"] == 1 and d["n_events"] == 1
        e = d["events"][0]
        assert e["count"] == 4 and e["n_alerts"] == 1 and e["person"] == "P1" and e["t_end"] > e["t_start"]
    finally:
        s.close()


def test_updates_do_not_reach_the_phone_as_new_alerts():
    system = make_system()
    app = L.create_live_app(system, KEY)
    with TestClient(app):
        system.hub({**ALERT, "id": "a1"})
        for k in (2, 3):
            system.hub({"type": "event_update", "t": 12.0 + 3 * k, "label": ALERT["label"], "t_start": 12.0, "t_end": 12.0 + 3 * k, "count": k})
        live = app.state.live
        assert list(live.alerts) == ["a1"] and live.alerts["a1"]["count"] == 3          # one alert row, grown
