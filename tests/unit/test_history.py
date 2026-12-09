"""T159: the history store (schema, event mapping, clips, summary), its routes (same shapes as the dashboard mock),
restarts, and the remove-rule route."""
import sqlite3

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import dash_mock_server as M
from secondlook.watch import history as H
from secondlook.watch import web
from secondlook.watch.loop import FrameBuffer, RealClock, WatchLoop
from secondlook.watch.plan import WatchItem


def jpg(v: int, w: int = 640, h: int = 360) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))[1].tobytes()


class FakeBuffer:
    def __init__(self):
        self.asked = []

    def pick(self, times):
        self.asked.append(times)
        return [jpg(20 * k) for k in range(len(times))]


class FakeLoop:
    t0 = 100.0

    def __init__(self, watch=()):
        self.events = []
        self.emit = self.events.append
        self.windows = [{"seconds": 2.0}, {"seconds": 3.0}, {"seconds": 2.5}]
        self.watch = list(watch)

    def state(self):
        return {"watch": self.watch}


DOOR = {"label": "opens the door", "question": "Is the person opening a door?"}


def alert_ev(label="opens the door", t=12.0, **kw):
    return {"type": "alert", "t": t, "label": label, "p_yes": 0.8, "confirm": {"p_x": 0.9, "p_y": 0.1},
            "sentence": None, "t_window_end": t + 0.5, "t_emit": t + 2.0, **kw}


@pytest.fixture()
def store(tmp_path):
    s = H.HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600)
    yield s
    s.close()


def attached(store, watch=(DOOR,)):
    loop = FakeLoop(watch)
    buf = FakeBuffer()
    store.attach(object(), buf, loop)
    return loop, buf


def test_schema(tmp_path):
    s = H.HistoryStore(tmp_path)
    s.close()
    db = sqlite3.connect(tmp_path / "history.sqlite")
    cols = {t: [r[1] for r in db.execute(f"PRAGMA table_info({t})")] for t in H.TABLES}
    assert cols["sessions"] == ["id", "started", "ended", "device", "anchor_ms", "camera", "camera_name"]
    assert cols["rules"] == ["session", "label", "question", "scope", "added", "removed"]
    assert cols["alerts"] == ["id", "session", "t", "wall", "rule", "scope", "person", "p", "confirm_p", "sentence", "latency_s", "detail",
                              "rule_id", "suppressed"]
    assert cols["feedback"] == ["aid", "session", "rule_id", "label", "verdict", "note", "wall"]
    assert cols["checks"] == ["session", "t", "person", "rule", "p"]
    assert cols["stats"] == ["session", "t", "fps_in", "rtt_ms", "window_s"]


def test_events_to_rows(store):
    loop, _ = attached(store)
    loop.emit({"type": "instruction", "t": 1.0, "text": "tell me when someone waves", "mode": "add", "scope": "P1",
               "labels": ["opens the door", "waves (P1)"], "questions": {"opens the door": DOOR["question"],
                                                                         "waves (P1)": "Is P1 waving?"}})
    ev = alert_ev(person="P1")
    loop.emit(ev)
    loop.emit({"type": "alert_sentence", "t": 12.0, "labels": ["opens the door"], "sentence": "P1 opens the door."})
    loop.emit({"type": "person_check", "t": 13.0, "person": "P1", "rule": "waves (P1)", "p_yes": 0.31})
    loop.emit({"type": "rule_removed", "t": 20.0, "label": "waves (P1)", "scope": "P1"})
    store.flush()
    assert [e["type"] for e in loop.events] == ["instruction", "alert", "alert_sentence", "person_check", "rule_removed"]
    assert {"id", "wall", "rule", "question", "scope", "p", "latency_s", "thumb"} <= set(ev)     # the hub gets them too
    assert ev["latency_s"] == 1.5 and ev["thumb"] == f"/api/history/alerts/{ev['id']}/thumb.jpg"
    d = store.session(store.session_id)
    rules = {r["label"]: r for r in d["rules"]}
    assert rules["opens the door"]["removed"] is None and rules["opens the door"]["scope"] == "everyone"
    assert rules["waves (P1)"]["scope"] == "P1" and rules["waves (P1)"]["removed"] is not None
    (a,) = d["alerts"]
    assert (a["rule"], a["person"], a["scope"], a["p"], a["latency_s"]) == ("opens the door", "P1", "P1", 0.8, 1.5)
    assert a["confirm"] == {"p": 0.9} and a["sentence"] == "P1 opens the door."
    assert a["question"] == DOOR["question"]
    db = sqlite3.connect(store.db_path)
    assert db.execute("SELECT person, rule, p FROM checks").fetchall() == [("P1", "waves (P1)", 0.31)]


def test_alert_frames_written(tmp_path):
    store = H.HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600, key=b"k" * 32)
    try:
        loop, buf = attached(store)
        loop.emit(alert_ev(t=10.0))
        store.flush()
        a = store.session(store.session_id)["alerts"][0]
        d = store.root / "clips" / store.session_id / a["id"]
        assert sorted(p.name for p in d.glob("[0-9].jpg")) == [f"{k}.jpg" for k in range(8)]
        thumb_jpg = store.clip_bytes(a["id"], "thumb.jpg")
        assert thumb_jpg is not None
        img = cv2.imdecode(np.frombuffer(thumb_jpg, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[1] == 320 and img.shape[0] == 180
        want = buf.asked[0]
        assert len(want) == 8 and want[-1] == pytest.approx(100.0 + 10.0) and want[0] == pytest.approx(100.0 + 6.0)
        detail = store.alert(a["id"])
        assert len(detail["frames"]) == 8
        assert store.clip_file(a["id"], "3.jpg") == d / "3.jpg"
        assert store.clip_file(a["id"], "../x.jpg") is None and store.clip_file("nope", "thumb.jpg") is None
    finally:
        store.close()


def test_stats_and_commit(tmp_path):
    calls = []
    s = H.HistoryStore(tmp_path, commit=lambda: calls.append(1), camera=lambda: {"fps_in": 6.5, "rtt_ms": 90.0, "device": "Pixel"},
                       stats_every_s=0.05, commit_every_s=0.05)
    s.attach(None, FakeBuffer(), FakeLoop())
    import time
    time.sleep(0.5)
    n = len(calls)
    s.close()
    assert n >= 1 and len(calls) > n                      # periodic commits, and one more at close()
    d = s.session(s.session_id)
    assert d["stats"] and d["stats"][0]["fps_in"] == 6.5 and d["stats"][0]["window_s"] == 2.5
    assert d["device"] == "Pixel" and d["ended"] is not None


def test_summary_maths(tmp_path):
    now = [1_700_000_000.0]
    s = H.HistoryStore(tmp_path, clock=lambda: now[0], stats_every_s=3600, commit_every_s=3600)
    loop, _ = attached(s, [DOOR, {"label": "waves", "question": "Is the person waving?"}])
    for i, (label, person, lat) in enumerate([("opens the door", None, 1.0), ("opens the door", "P1", 2.0),
                                              ("waves", "P1", 3.0), ("opens the door", None, 4.0)]):
        now[0] = 1_700_000_000.0 + i * 1800                   # two alerts in each of two hours
        loop.emit(alert_ev(label=label, t=float(i), person=person, t_window_end=0.0, t_emit=lat))
    now[0] = 1_700_000_000.0 - 3 * 86400                      # an older alert
    loop.emit(alert_ev(t=99.0, t_window_end=0.0, t_emit=10.0))
    now[0] = 1_700_000_000.0 + 3600
    s.flush()
    r = s.summary(1)
    assert r["n_alerts"] == 4 and r["n_sessions"] == 1 and r["days"] == 1
    # T300: per-rule counts are events; the two unattributed door alerts (t=0 and t=3 s) are one event, the raw count stays
    assert r["per_rule"] == [{"rule": "opens the door", "count": 2, "raw": 3}, {"rule": "waves", "count": 1, "raw": 1}]
    assert r["per_person"] == [{"person": "unassigned", "count": 2}, {"person": "P1", "count": 2}]
    assert sum(x["count"] for x in r["per_hour"]) == 4 and len(r["per_hour"]) == 2
    assert r["latency"] == {"p50": 2.5, "p95": 3.85, "n": 4}
    assert s.summary(7)["n_alerts"] == 5 and s.summary(7)["latency"]["n"] == 5
    s.close()


def test_restart_keeps_old_sessions(tmp_path):
    a = H.HistoryStore(tmp_path)
    loop, _ = attached(a)
    loop.emit(alert_ev())
    a.flush()
    a.close()
    b = H.HistoryStore(tmp_path)
    try:
        rows = b.sessions()["sessions"]
        assert [r["id"] for r in rows][1] == a.session_id and rows[0]["id"] == b.session_id != a.session_id
        assert rows[1]["n_alerts"] == 1 and rows[1]["ended"] is not None and rows[0]["ended"] is None
        assert b.session(a.session_id)["alerts"][0]["rule"] == "opens the door"
    finally:
        b.close()


def test_unclean_exit_closes_old_session(tmp_path):
    a = H.HistoryStore(tmp_path)
    a._closed = True                                       # simulate a crash: the writer ends, nothing marks the end
    a._thread.join()
    db = sqlite3.connect(tmp_path / "history.sqlite")
    db.execute("UPDATE sessions SET ended=NULL")
    db.commit()
    db.close()
    b = H.HistoryStore(tmp_path)
    try:
        assert all(r["ended"] for r in b.sessions()["sessions"] if r["id"] == a.session_id)
    finally:
        b.close()


# ---- routes: same keys as the mock
def keys(d):
    return set(d)


NEW_KEYS = {"events", "n_events", "raw"}      # T300: fields the store adds to the mock's shapes (see test_events_t300.py)


def test_route_shapes_equal_the_mock(tmp_path):
    s = H.HistoryStore(tmp_path / "h", stats_every_s=0.05, commit_every_s=3600,
                       camera=lambda: {"fps_in": 6.0, "rtt_ms": 80.0, "device": "Pixel"}, key=b"k" * 32)
    loop, _ = attached(s)
    loop.emit(alert_ev(person="P1", sentence="x"))
    import time
    time.sleep(0.3)
    s.flush()
    mine = TestClient(web.create_app(loop, None, None, history=s))
    with TestClient(M.create_app()) as mock:
        ms = mock.get("/api/history/sessions").json()
        ys = mine.get("/api/history/sessions").json()
        assert keys(ys) == keys(ms) and keys(ys["sessions"][0]) == keys(ms["sessions"][0])
        md = mock.get("/api/history/sessions/s1").json()
        yd = mine.get(f"/api/history/sessions/{s.session_id}").json()
        assert keys(yd) - NEW_KEYS == keys(md)      # T300: the events are added to the mock's shape
        assert keys(yd["rules"][0]) == keys(md["rules"][0]) and keys(yd["stats"][0]) == keys(md["stats"][0])
        ma, ya = md["alerts"][0], yd["alerts"][0]
        assert keys(ya) - {"confirm"} == keys(ma) - {"confirm"} and "p" in ya["confirm"] and "p" in ma["confirm"]
        mad = mock.get(f"/api/history/alerts/{ma['id']}").json()
        yad = mine.get(f"/api/history/alerts/{ya['id']}").json()
        assert keys(yad) == keys(mad) and len(yad["frames"]) == 8
        msum = mock.get("/api/history/summary?days=7").json()
        ysum = mine.get("/api/history/summary?days=7").json()
        assert keys(ysum) - NEW_KEYS == keys(msum) and keys(ysum["latency"]) == keys(msum["latency"])
        assert keys(ysum["per_rule"][0]) - NEW_KEYS == keys(msum["per_rule"][0]) and keys(ysum["per_person"][0]) == keys(msum["per_person"][0])
        assert keys(ysum["per_hour"][0]) == keys(msum["per_hour"][0])
    for url in (yad["thumb"], yad["frames"][0], yad["frames"][7]):
        r = mine.get(url)
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8", url
    assert mine.get(f"/api/history/alerts/{ya['id']}/frame/8.jpg").status_code == 404
    assert mine.get("/api/history/alerts/nope").status_code == 404
    assert mine.get("/api/history/sessions/nope").status_code == 404
    s.close()


# ---- T243 (audit C)
def test_c25_a_batch_with_one_bad_row_keeps_the_other_rows(store):
    """C-25: one row that fails is rolled back alone (a SAVEPOINT per row) and counted; the alert queued with it is kept."""
    loop, _ = attached(store)
    real = store._apply

    def apply(db, kind, payload):
        if kind == "check" and payload[3] == "bad":
            raise sqlite3.IntegrityError("bad row")
        real(db, kind, payload)
    store._apply = apply
    store._q.put(("check", (store.session_id, 1.0, "P1", "good", 0.5)))
    store._q.put(("check", (store.session_id, 2.0, "P1", "bad", 0.5)))
    loop.emit(alert_ev(t=3.0))
    store.flush()
    db = sqlite3.connect(store.db_path)
    assert db.execute("SELECT rule FROM checks").fetchall() == [("good",)]
    assert len(store.session(store.session_id)["alerts"]) == 1 and store.counts["failed_rows"] == 1


def test_c25_old_clips_and_check_rows_are_gone_after_a_start(tmp_path):
    """C-25: the retention pass at start-up (keep_days, configs/history.yaml): clips, checks and stats of old sessions go; the session
    and alert rows stay; a young session keeps everything."""
    now = [1_700_000_000.0]
    key = b"k" * 32
    old = H.HistoryStore(tmp_path, clock=lambda: now[0], stats_every_s=3600, commit_every_s=3600, keep_days=30, key=key)
    loop, _ = attached(old)
    loop.emit(alert_ev())
    loop.emit({"type": "person_check", "t": 13.0, "person": "P1", "rule": "waves (P1)", "p_yes": 0.31})
    old.flush()
    old.close()
    now[0] += 10 * 86400
    young = H.HistoryStore(tmp_path, clock=lambda: now[0], stats_every_s=3600, commit_every_s=3600, keep_days=30, key=key)
    loop, _ = attached(young)
    loop.emit(alert_ev())
    loop.emit({"type": "person_check", "t": 13.0, "person": "P1", "rule": "waves (P1)", "p_yes": 0.31})
    young.flush()
    young.close()
    assert (tmp_path / "clips" / old.session_id).is_dir()
    now[0] += 25 * 86400      # 35 days after the first session, 25 after the second
    third = H.HistoryStore(tmp_path, clock=lambda: now[0], stats_every_s=3600, commit_every_s=3600, keep_days=30, key=key)
    try:
        assert not (tmp_path / "clips" / old.session_id).exists() and (tmp_path / "clips" / young.session_id).is_dir()
        with third._ro() as db:
            assert [r["session"] for r in db.execute("SELECT session FROM checks")] == [young.session_id]
        assert len(third.session(old.session_id)["alerts"]) == 1      # the row stays, its picture is gone
        assert third.clip_file(third.session(old.session_id)["alerts"][0]["id"], "thumb.jpg") is None
        assert third.counts["purged_sessions"] == 1 and third.counts["purged_clips"] == 1
    finally:
        third.close()


def test_c25_the_retention_comes_from_the_config_and_is_on_a_route(tmp_path):
    assert H.load_cfg()["keep_days"] >= 1
    bad = tmp_path / "h.yaml"
    bad.write_text("keep_days: 30\nkeep_forever: true\n")
    with pytest.raises(ValueError, match="unknown key"):
        H.load_cfg(bad)
    bad.write_text("keep_days: 0\n")
    with pytest.raises(ValueError, match="at least 1"):
        H.load_cfg(bad)
    s = H.HistoryStore(tmp_path / "h", stats_every_s=3600, commit_every_s=3600)
    try:
        assert TestClient(web.create_app(FakeLoop(), None, None, history=s)).get("/api/history/retention").json() == {"keep_days": H.load_cfg()["keep_days"]}
    finally:
        s.close()


def test_c28_an_empty_session_is_not_listed_but_the_current_one_is(tmp_path):
    for _ in range(3):      # three container starts with nothing done
        H.HistoryStore(tmp_path).close()
    a = H.HistoryStore(tmp_path)
    loop, _ = attached(a)
    loop.emit(alert_ev())
    a.flush()
    a.close()
    b = H.HistoryStore(tmp_path)
    try:
        assert [r["id"] for r in b.sessions()["sessions"]] == [b.session_id, a.session_id]
    finally:
        b.close()


# ---- remove-rule
def real_loop(emitted):
    lp = WatchLoop(None, RealClock(), FrameBuffer(), emitted.append)
    lp.items = [WatchItem("opens the door", "Is the person opening a door?"),
                WatchItem("waves (P1)", "Is P1 waving?", scope="P1")]
    return lp


def test_remove_rule_route():
    emitted = []
    lp = real_loop(emitted)
    c = TestClient(web.create_app(lp, None, None))
    assert c.post("/api/rules/remove", json={"label": "waves (P1)"}).json() == {"removed": "waves (P1)"}
    assert [w["label"] for w in lp.state()["watch"]] == ["opens the door"]
    assert emitted[-1]["type"] == "rule_removed" and emitted[-1]["scope"] == "P1"
    assert c.post("/api/rules/remove", json={"label": "waves (P1)"}).status_code == 404


def test_remove_rule_is_recorded(store):
    lp = real_loop([])
    store.attach(None, FakeBuffer(), lp)
    lp.remove_rule("opens the door")
    store.flush()
    rules = {r["label"]: r for r in store.session(store.session_id)["rules"]}
    assert rules["opens the door"]["removed"] is not None and rules["waves (P1)"]["removed"] is None


def test_mock_remove_rule():
    with TestClient(M.create_app()) as c:
        assert c.post("/api/rules/remove", json={"label": "uses a phone"}).json() == {"removed": "uses a phone"}
        assert all(w["label"] != "uses a phone" for w in c.get("/api/state").json()["watch"])
        assert c.post("/api/rules/remove", json={"label": "uses a phone"}).status_code == 404


# ---- docs/MULTICAM_DESIGN.md step 4: one store, a session per camera
def test_camera_sessions_have_their_own_rows_ids_stats_and_end(tmp_path):
    import time
    s = H.HistoryStore(tmp_path / "hist", stats_every_s=0.05, commit_every_s=3600, key=b"k" * 32,
                       camera=lambda: {"fps_in": 6.0, "rtt_ms": 80.0, "device": "Pixel"})
    try:
        loop_a, _ = attached(s)
        cam = s.camera_session("cam1", "Kitchen")
        cam.camera = lambda: {"fps_in": 3.0, "rtt_ms": 50.0, "device": "Tablet"}
        loop_b, buf_b = FakeLoop((DOOR,)), FakeBuffer()
        loop_b.t0 = 500.0
        cam.attach(object(), buf_b, loop_b)
        assert cam.session_id != s.session_id and cam.camera_id == "cam1"
        ea, eb = alert_ev(t=10.0), alert_ev(t=10.0)
        loop_a.emit(ea)
        loop_b.emit(eb)
        loop_b.emit({"type": "person_check", "t": 11.0, "person": "P1", "rule": "opens the door", "p_yes": 0.7})
        time.sleep(0.3)
        s.flush()
        assert ea["id"] != eb["id"] and ea["id"].startswith(s.session_id) and eb["id"].startswith(cam.session_id)
        assert ea["rule_id"] != eb["rule_id"]      # the camera key is part of the rule id
        assert buf_b.asked[0][-1] == pytest.approx(500.0 + 10.0)      # the clip comes from the camera's own buffer and loop clock
        assert s.clip_bytes(eb["id"], "thumb.jpg") is not None        # one encryption seal: the store reads the camera's clip
        da, db_ = s.session(s.session_id), s.session(cam.session_id)
        assert [a["id"] for a in da["alerts"]] == [ea["id"]] and [a["id"] for a in db_["alerts"]] == [eb["id"]]
        assert [r["label"] for r in db_["rules"]] == ["opens the door"]
        assert db_["camera"] == "cam1" and db_["camera_name"] == "Kitchen" and "camera" not in da
        assert da["stats"] and db_["stats"] and db_["stats"][0]["fps_in"] == 3.0 and da["stats"][0]["fps_in"] == 6.0
        assert db_["device"] == "Tablet" and da["device"] == "Pixel"
        assert s.rate(eb["id"], "false")["rule_id"] == eb["rule_id"]
        listed = {r["id"]: r for r in s.sessions()["sessions"]}
        assert listed[cam.session_id]["camera"] == "cam1" and "camera" not in listed[s.session_id]
        cam.rename("Hall")
        s.flush()
        assert s.session(cam.session_id)["camera_name"] == "Hall"
        with pytest.raises(ValueError):
            s.camera_session("cam1")
        with pytest.raises(ValueError):
            s.camera_session("../x")
    finally:
        s.close()
    assert s.session(cam.session_id)["ended"] is not None and s.session(s.session_id)["ended"] is not None


def test_camera_session_memory_rows_use_its_session_and_clock(tmp_path):
    s = H.HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600, memory=True, key=b"k" * 32)
    try:
        la = FakeLoop()
        la._rel = lambda: 100.0
        s.attach(None, FakeBuffer(), la)
        cam = s.camera_session("cam1")
        lb = FakeLoop()
        lb._rel = lambda: 40.0          # the second loop started 60 s after the first: its loop time 0 is 60 s later
        lb.t0 = 7.0
        cam.attach(None, FakeBuffer(), lb)
        assert cam.anchor_ms() - s.anchor_ms() == pytest.approx(60_000, abs=50)
        assert s.memory.wall_ms(5.0, cam.session_id) == cam.anchor_ms() + 5000
        assert s.memory.wall_ms(5.0) == s.anchor_ms() + 5000      # the primary's rows are unchanged
        assert s.memory.clock_ms(12.0, cam.session_id) == cam.anchor_ms() + 5000      # its own loop t0
        recs = []
        s.memory.put_record = recs.append
        lb.emit(alert_ev(t=10.0))
        got = [v for _ns, _k, v in recs if v["source"] == "alert"]
        assert len(got) == 1 and got[0]["session"] == cam.session_id and got[0]["end_ms"] == cam.anchor_ms() + 10_000
    finally:
        s.close()
