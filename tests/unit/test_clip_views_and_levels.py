"""UI section 10 gaps closed (2 Dec 2026): the clip-view log (HistoryStore.log_clip_view / clip_views, the web routes, retention and
forget), and the level and certainty an alert was sent with, kept on its stored row."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from secondlook.watch import history as H
from secondlook.watch import web


def _store(tmp_path, now):
    clock = {"t": now}
    h = H.HistoryStore(tmp_path, commit_every_s=1e9, stats_every_s=1e9, clock=lambda: clock["t"])
    return h, clock


def _alert(h, aid="a1", person="P1", level="urgent"):
    ev = {"type": "alert", "id": aid, "t": 5.0, "label": "someone falls", "rule": "someone falls", "scope": "everyone",
          "person": person, "p_yes": 0.95, "sentence": "P1 fell", "level": level,
          "certainty": {"key": "looks", "words": "Looks like", "check": False}}
    return ev


def test_level_and_certainty_are_kept_on_the_stored_alert(tmp_path):
    import json
    import sqlite3
    d = H.alert_detail(_alert(None))
    assert d["level"] == "urgent" and d["certainty"]["key"] == "looks"
    h, _clock = _store(tmp_path, time.time())
    try:
        sid = h.session_id
        h.flush()
        with sqlite3.connect(h.db_path) as db:
            for aid, detail in ((f"{sid}-a1", json.dumps(d)), (f"{sid}-a2", None)):
                db.execute("INSERT INTO alerts(id, session, t, wall, rule, scope, person, p, confirm_p, sentence, latency_s, detail) "
                           "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (aid, sid, 5.0, H.iso(time.time()), "someone falls", "everyone", "P1",
                                                               0.95, None, "P1 fell", 0.5, detail))
        a1, a2 = h.alert(f"{sid}-a1"), h.alert(f"{sid}-a2")
        assert a1["level"] == "urgent" and a1["certainty"] == {"key": "looks", "words": "Looks like", "check": False}
        assert "level" not in a2 and "certainty" not in a2          # an older row: the page derives them
    finally:
        h.close()


def test_clip_views_are_logged_once_per_viewer_and_listed_newest_first(tmp_path):
    h, clock = _store(tmp_path, time.time())
    try:
        sid = h.session_id
        assert h.log_clip_view(f"{sid}-a1", "Anna") is True
        assert h.log_clip_view(f"{sid}-a1", "Anna") is False             # a repeat within CLIP_VIEW_REPEAT_S
        assert h.log_clip_view(f"{sid}-a1", None, "frame") is True        # another viewer (no name)
        assert h.log_clip_view("../etc", "x") is False                    # not an alert id
        assert h.log_clip_view(f"{sid}-a2", "bad\\nname") is True          # a name with control characters is dropped
        h.flush()
        rows = h.clip_views()
        assert [r["viewer"] for r in rows][-1] == "Anna" and len(rows) == 3
        assert {r["kind"] for r in rows} == {"clip", "frame"} and None in {r["viewer"] for r in rows}
        clock["t"] += (h.keep_days + 1) * 86400                            # retention: the log goes with the alerts
        h.purge_now()
        deadline = time.monotonic() + 5
        while h.clip_views() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert h.clip_views() == []
    finally:
        h.close()


def test_the_routes_record_a_clip_opening_with_its_viewer(tmp_path):
    import io

    from fastapi import FastAPI
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (90, 90, 90)).save(buf, format="JPEG")
    jpg = buf.getvalue()
    calls = []

    class Hist:
        def clip_bytes(self, aid, name):
            return jpg if aid == "s-a1" and name in ("0.jpg", "1.jpg") else None

        def log_clip_view(self, aid, by, kind):
            calls.append((aid, by, kind))

        def clip_views(self, limit):
            return [{"aid": "s-a1", "wall": 1.0, "viewer": "Anna", "kind": "clip", "rule": "someone falls", "session": "s"}][:limit]

    app = FastAPI()
    web.add_history_routes(app, Hist())
    c = TestClient(app)
    assert c.get("/api/history/alerts/s-a2/clip.webp?by=Anna").status_code == 404      # no frames: nothing shown, nothing logged
    assert calls == []
    r = c.get("/api/history/alerts/s-a1/clip.webp?by=Anna")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp" and "no-cache" in r.headers["cache-control"]
    assert c.get("/api/history/alerts/s-a1/clip.webp").status_code == 200              # cached clip: still logged
    assert c.get("/api/history/alerts/s-a1/frame/0.jpg").status_code == 200
    assert calls == [("s-a1", "Anna", "clip"), ("s-a1", None, "clip"), ("s-a1", None, "frame")]
    r = c.get("/api/history/clip_views?limit=5")
    assert r.status_code == 200 and r.json()["views"][0]["viewer"] == "Anna"
