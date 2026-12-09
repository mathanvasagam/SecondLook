"""Alert evidence: `plan.rule_id`, the `alerts.detail`/`alerts.rule_id` migration, the decision evidence of an alert event, ratings
(`feedback` table), the feedback and animated-clip routes, and the dashboard's evidence helpers (run in node)."""
import io
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from secondlook.watch import history as H
from secondlook.watch import web
from secondlook.watch.plan import rule_id

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
DASH_JS = (STATIC / "dash.js").read_text()
DASH_HTML = (STATIC / "dash.html").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
KEY = os.urandom(32)
DOOR = {"label": "opens the door", "question": "Is the person opening a door?", "scope": "everyone"}

# the alert of a confirmed scene rule as `loop._finish_entry` -> `_deliver_alert` -> `_emit_alert` sends it
CONFIRMED = {"type": "alert", "t": 12.0, "label": "opens the door", "p_yes": 0.93, "attrib_p": {"P1": 0.88, "P2": 0.07},
             "attrib_s": 0.04, "attrib_rtt_s": 0.05, "people": ["P1"], "who_box": [10, 20, 110, 220], "who_label": "P1", "who_iou": 0.71,
             "ground_s": 0.012, "ground_status": "matched", "person": "P1",
             "confirm": {"p_x": 0.91, "p_y": 0.12, "sec": 0.4, "delay_s": 0.9, "queue_sec": 0.01, "wall_sec": 0.5, "emit_lag_sec": 0.02,
                         "evidence": None},
             "sentence": None, "t_window_end": 12.5, "t_submit": 12.6, "t_emit": 14.0}


def jpg(v: int, w: int = 640, h: int = 360) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))[1].tobytes()


class FakeBuffer:
    def pick(self, times):
        return [jpg(20 + 25 * k) for k in range(len(times))]


class FakeLoop:
    t0 = 100.0

    def __init__(self, watch=(DOOR,)):
        self.events = []
        self.emit = self.events.append
        self.windows = []
        self.watch = list(watch)

    def state(self):
        return {"watch": self.watch}


def store(path, key=KEY):
    return H.HistoryStore(path, stats_every_s=3600, commit_every_s=3600, key=key)


def attached(s):
    loop = FakeLoop()
    s.attach(object(), FakeBuffer(), loop)
    return loop


# ---------------------------------------------------------------- rule_id
def test_rule_id_is_stable_and_normalised():
    a = rule_id("Is the person opening a door?")
    assert re.fullmatch(r"[0-9a-f]{12}", a)
    assert a == rule_id("  is the PERSON   opening a door ?! ") == rule_id("Is the person opening a door", "everyone", "")
    assert rule_id("Is the person opening a door?", "P1") != a
    assert rule_id("Is the person opening a door?", camera="cam2") != a
    assert rule_id("Is the person closing a door?") != a
    assert rule_id("is the person opening a door?", scope=" Everyone ") == a      # the scope is normalised too


def test_rule_id_is_fixed_across_processes():
    code = "from secondlook.watch.plan import rule_id; print(rule_id('Is anyone lying on the floor?', 'P2', 'front'))"
    src = str(pathlib.Path(__file__).resolve().parents[2] / "src")
    out = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": src}, check=True, timeout=60).stdout.strip() for _ in range(2)}
    assert out == {rule_id("Is anyone lying on the floor?", "P2", "front")}


# ---------------------------------------------------------------- migration
def test_an_old_file_gets_the_evidence_columns_and_the_feedback_table(tmp_path, monkeypatch):
    monkeypatch.delenv("LV_MEMORY_KEY", raising=False)
    db = sqlite3.connect(tmp_path / "history.sqlite")
    db.executescript("""
CREATE TABLE sessions(id TEXT PRIMARY KEY, started TEXT NOT NULL, ended TEXT, device TEXT);
CREATE TABLE rules(session TEXT NOT NULL, label TEXT NOT NULL, question TEXT, scope TEXT NOT NULL, added TEXT NOT NULL, removed TEXT);
CREATE TABLE alerts(id TEXT PRIMARY KEY, session TEXT NOT NULL, t REAL, wall TEXT NOT NULL, rule TEXT NOT NULL,
                    scope TEXT NOT NULL, person TEXT, p REAL, confirm_p REAL, sentence TEXT, latency_s REAL);
CREATE TABLE checks(session TEXT NOT NULL, t REAL, person TEXT, rule TEXT, p REAL);
CREATE TABLE stats(session TEXT NOT NULL, t REAL, fps_in REAL, rtt_ms REAL, window_s REAL);
""")
    db.execute("INSERT INTO sessions VALUES('s-old', '2099-01-01T00:00:00Z', '2099-01-01T00:10:00Z', 'Pixel')")
    db.execute("INSERT INTO alerts VALUES('s-old-a1', 's-old', 5.0, '2099-01-01T00:00:05Z', 'door', 'everyone', NULL, 0.8, 0.9, 'x', 1.0)")
    db.commit()
    db.close()
    s = store(tmp_path, key=None)
    try:
        with s._ro() as ro:
            cols = [r[1] for r in ro.execute("PRAGMA table_info(alerts)")]
            assert cols[-3:] == ["detail", "rule_id", "suppressed"]
            assert ro.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0
        a = s.alert("s-old-a1")
        assert a["sentence"] == "x" and a["detail"] is None and a["rule_id"] is None and a["rating"] is None
        got = s.rate("s-old-a1", "false", "the cat")      # an old alert can be rated (no rule id)
        assert got["rule_id"] is None and got["label"] == "door"
        assert s.alert("s-old-a1")["rating"]["verdict"] == "false"
    finally:
        s.close()
    s2 = store(tmp_path, key=None)      # a second start: the migration is a no-op, the rating stays
    try:
        assert s2.alert("s-old-a1")["rating"]["note"] == "the cat"
    finally:
        s2.close()


# ---------------------------------------------------------------- detail capture
def test_detail_from_a_confirmed_alert_event(tmp_path):
    s = store(tmp_path)
    try:
        loop = attached(s)
        ev = dict(CONFIRMED)
        loop.emit(ev)
        s.flush()
        assert ev["rule_id"] == rule_id(DOOR["question"], "everyone")      # the hub's event carries it too
        a = s.alert(ev["id"])
        assert a["rule_id"] == ev["rule_id"]
        assert a["detail"] == {"p_yes": 0.93, "attrib_p": {"P1": 0.88, "P2": 0.07}, "people": ["P1"], "who_label": "P1",
                               "ground_status": "matched", "who_box": [10, 20, 110, 220], "confirm": {"p_x": 0.91, "p_y": 0.12}}
        assert len(a["frames"]) == H.N_FRAMES and a["rating"] is None
    finally:
        s.close()


def test_detail_of_person_check_tracker_and_error_alerts_and_pass_through_keys(tmp_path):
    s = store(tmp_path)
    try:
        loop = attached(s)
        pc = {"type": "alert", "t": 3.0, "label": "opens the door", "p_yes": 0.7, "attrib_p": 0.7, "attrib_s": 0.3, "source": "person_check",
              "ground_status": "no_box", "sentence": None, "t_window_end": 3.1, "t_emit": 3.4}
        tr = {"type": "alert", "t": 4.0, "label": "opens the door", "p_yes": 1.0, "sentence": "No one is in the frame.", "source": "tracker",
              "t_window_end": 4.1, "t_emit": 4.2}
        er = {"type": "alert", "t": 5.0, "label": "opens the door", "p_yes": 0.9, "attrib_p": 0.8,
              "confirm": {"error": "timeout", "delay_s": 3.0}, "sensitivity": "high_recall", "gate": {"confirm": 0.7},
              "suppress": {"tag": "looks like a past false alarm"}, "t_window_end": 5.1, "t_emit": 5.2}
        for e in (pc, tr, er):
            loop.emit(e)
        s.flush()
        d = [s.alert(e["id"])["detail"] for e in (pc, tr, er)]
        assert d[0] == {"p_yes": 0.7, "attrib_p": 0.7, "source": "person_check", "ground_status": "no_box"}
        assert d[1] == {"p_yes": 1.0, "source": "tracker"}
        assert d[2] == {"p_yes": 0.9, "attrib_p": 0.8, "confirm": {"error": "timeout"}, "sensitivity": "high_recall",
                        "gate": {"confirm": 0.7}, "suppress": {"tag": "looks like a past false alarm"}}
    finally:
        s.close()


def test_alert_detail_leaves_out_what_the_event_lacks():
    assert H.alert_detail({"type": "alert", "label": "x"}) == {}
    assert H.alert_detail({"confirm": {"sec": 1.0}}) == {"confirm": None}


# ---------------------------------------------------------------- ratings
def test_rate_upserts_validates_and_lists(tmp_path):
    s = store(tmp_path)
    try:
        loop = attached(s)
        e1, e2 = dict(CONFIRMED), {**CONFIRMED, "t": 40.0, "t_window_end": 40.5, "t_emit": 41.0}
        loop.emit(e1)
        got = s.rate(e1["id"], "true")      # rated before the writer wrote the alert row: known from the recent alerts
        assert got == {"id": e1["id"], "verdict": "true", "note": None, "rule_id": e1["rule_id"], "label": "opens the door",
                       "wall": got["wall"]}
        loop.emit(e2)
        s.flush()
        s.rate(e1["id"], "false", "  a shadow on the door  ")      # a new rating replaces the old one
        s.rate(e2["id"], "true")
        assert s.alert(e1["id"])["rating"]["verdict"] == "false" and s.alert(e1["id"])["rating"]["note"] == "a shadow on the door"
        rows = s.ratings(rule_id=e1["rule_id"])
        assert sorted(r["id"] for r in rows) == sorted([e1["id"], e2["id"]]) and len(rows) == 2
        assert s.ratings(rule_id="000000000000") == []
        assert {a["id"]: a["rating"] for a in s.session(s.session_id)["alerts"]}[e1["id"]]["verdict"] == "false"
        assert s.rate("no-such-alert", "true") is None
        assert s.rate("../x", "true") is None
        with pytest.raises(ValueError):
            s.rate(e1["id"], "maybe")
        with pytest.raises(ValueError):
            s.rate(e1["id"], "false", "x" * 201)
        assert s.counts["failed_rows"] == 0
    finally:
        s.close()


# ---------------------------------------------------------------- routes
def app_for(s, events=None):
    loop = SimpleNamespace(state=lambda: {"watch": []})
    hub = events.append if events is not None else None
    return web.create_app(loop, hub, None, history=s)


def test_feedback_route_stores_publishes_and_validates(tmp_path):
    s = store(tmp_path)
    try:
        loop = attached(s)
        ev = dict(CONFIRMED)
        loop.emit(ev)
        s.flush()
        hub: list = []
        c = TestClient(app_for(s, hub))
        r = c.post(f"/api/alerts/{ev['id']}/feedback", json={"verdict": "false", "note": "the cat"})
        assert r.status_code == 200 and r.json()["verdict"] == "false" and r.json()["note"] == "the cat"
        assert hub == [{"type": "alert_feedback", "id": ev["id"], "verdict": "false", "rule_id": ev["rule_id"], "label": "opens the door",
                        "note": "the cat"}]
        assert c.get(f"/api/history/alerts/{ev['id']}").json()["rating"]["verdict"] == "false"
        assert c.post(f"/api/alerts/{ev['id']}/feedback", json={"verdict": "true"}).status_code == 200
        assert c.get(f"/api/history/alerts/{ev['id']}").json()["rating"] == {"verdict": "true", "note": None,
                                                                               "wall": pytest.approx(s.clock(), abs=60)}
        assert c.post("/api/alerts/nope/feedback", json={"verdict": "true"}).status_code == 404
        assert c.post(f"/api/alerts/{ev['id']}/feedback", json={"verdict": "yes"}).status_code == 422
        assert c.post(f"/api/alerts/{ev['id']}/feedback", json={"verdict": "false", "note": "x" * 201}).status_code == 422
        assert c.post(f"/api/alerts/{ev['id']}/feedback", json={}).status_code == 422
        assert len(hub) == 2
    finally:
        s.close()


def test_clip_webp_has_the_eight_frames_and_is_cached(tmp_path):
    from PIL import Image
    s = store(tmp_path)
    try:
        loop = attached(s)
        ev = dict(CONFIRMED)
        loop.emit(ev)
        s.flush()
        calls = []
        real = s.clip_bytes

        def counted(aid, name):
            calls.append(name)
            return real(aid, name)
        s.clip_bytes = counted
        c = TestClient(app_for(s))
        r = c.get(f"/api/history/alerts/{ev['id']}/clip.webp")
        assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
        im = Image.open(io.BytesIO(r.content))
        assert im.format == "WEBP" and im.n_frames == H.N_FRAMES and max(im.size) <= 480
        assert im.info.get("loop") == 0
        im.seek(1)
        im.load()
        assert im.info.get("duration") == 250      # 4 frames a second
        n = len(calls)
        assert c.get(f"/api/history/alerts/{ev['id']}/clip.webp").content == r.content
        assert len(calls) == n      # served from the cache
    finally:
        s.close()


def test_clip_webp_404s(tmp_path, monkeypatch):
    monkeypatch.delenv("LV_MEMORY_KEY", raising=False)
    s = store(tmp_path / "plain", key=None)      # no AES key: no clip is written
    try:
        loop = attached(s)
        ev = dict(CONFIRMED)
        loop.emit(ev)
        s.flush()
        c = TestClient(app_for(s))
        assert c.get(f"/api/history/alerts/{ev['id']}").status_code == 200
        assert c.get(f"/api/history/alerts/{ev['id']}/clip.webp").status_code == 404
        assert c.get("/api/history/alerts/nope/clip.webp").status_code == 404
        assert c.get("/api/history/alerts/..%2Fx/clip.webp").status_code == 404
    finally:
        s.close()


def test_animated_webp_scales_the_long_side():
    from PIL import Image
    data = web.animated_webp([jpg(10, 1280, 720), jpg(200, 1280, 720)])
    im = Image.open(io.BytesIO(data))
    assert im.size == (480, 270) and im.n_frames == 2
    with pytest.raises(ValueError):
        web.animated_webp([])


# ---------------------------------------------------------------- dashboard
def block(src: str, name: str) -> str:
    m = re.search(rf"// ==== {name}[^\n]*\n(.*?)// ==== end {name}", src, re.DOTALL)
    assert m, f"block {name} is missing"
    return m.group(1)


def run_js(body: str):
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    js = block(DASH_JS, "evidence helpers") + "\n" + body
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_evidence_rows_in_plain_words():
    out = run_js("""
      const a = { rule: 'opens the door', question: 'Is the person opening a door?', person: 'P1', scope: 'everyone', p: 0.93, confirmP: 0.91 };
      return [
        evidenceRows(a, { p_yes: 0.93, confirm: { p_x: 0.91, p_y: 0.12 }, attrib_p: { P1: 0.88, P2: 0.07 }, who_label: 'P1' }),
        evidenceRows(Object.assign({}, a, { person: null }), null),
        agreementText({ p_yes: 0.4, confirm: { p_x: 0.85 } }), agreementText({ p_yes: 0.95, confirm: { p_x: 0.6 } }),
        agreementText({ p_yes: 0.4, confirm: { p_x: 0.6 } }), agreementText({ p_yes: 0.9, confirm: { error: 'timeout' } }),
        agreementText({ p_yes: 0.7, source: 'person_check' }), agreementText({ source: 'tracker' }),
        agreementText({ p_yes: 0.6, confirm: { p_x: 0.75 }, gate: { confirm: 0.7 } }),
        confirmText(null), confirmText({ error: 'timeout' }), confirmText({ p_x: 0.8 }), attribText(0.5), attribText(undefined),
        ratingText('true'), ratingText('false'), ratingText(null)];
    """)
    assert out[0] == [["Who", "P1"], ["What", "opens the door - Is the person opening a door?"], ["Proposer", "93%"],
                      ["Confirmer", "91% (opposite 12%)"], ["Attribution", "P1 88%, P2 7%"], ["Agreement", "both models agree"]]
    assert out[1] == [["Who", "scene"], ["What", "opens the door - Is the person opening a door?"], ["Proposer", "93%"],
                      ["Confirmer", "91%"], ["Attribution", "-"], ["Agreement", "both models agree"]]
    assert out[2:9] == ["the confirmer carried it", "the proposer carried it (joint gate)", "neither above its gate",
                        "proposer only (confirmer failed)", "person check only", "tracker rule (no model check)", "both models agree"]
    assert out[9:] == ["not checked", "error: timeout", "80%", "50%", "-", "Rated: true alert", "Rated: false alarm", ""]


def test_dashboard_wiring():
    assert '"/api/alerts/" + encodeURIComponent(a.id) + "/feedback"' in DASH_JS
    assert '"/clip.webp"' in DASH_JS and "clipImg.onerror" in DASH_JS
    assert 'e.type === "alert_feedback"' in DASH_JS and "rating: e.rating" in DASH_JS
    assert '"True alert"' in DASH_JS and '"False alarm"' in DASH_JS and "inp.maxLength = 200" in DASH_JS
    dr = DASH_JS[DASH_JS.index("async function openDrawer("):DASH_JS.index("function closeDrawer()")]
    assert "evidenceRows(n, d.detail)" in dr and "drawerRate = rateBox(n)" in dr
    assert "innerHTML" not in DASH_JS and "innerHTML" not in DASH_HTML
    assert not re.search(r"<[^>]+\s(style|on[a-z]+)=", DASH_HTML)
