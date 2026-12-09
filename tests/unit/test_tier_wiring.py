"""Tiers, calibration, time zone and recipes end to end: `WatchLoop.set_tier`, POST /api/rules/tier, the zone of /api/instruct,
GET /api/recipes and POST /api/recipes/apply (web.py), the live server's feedback -> calibrator wiring and GET /api/calibration,
the dashboard's tier helpers (run in node) and the mock's routes."""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from secondlook.watch import live_server as LS
from secondlook.watch import loop as L
from secondlook.watch import memory as M
from secondlook.watch import recipes as R
from secondlook.watch import sensitivity as SENS
from secondlook.watch import web
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, WatchCfg
from secondlook.watch.plan import WatchItem, rule_id

ROOT = pathlib.Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "secondlook" / "watch" / "static"
DASH_JS = (STATIC / "dash.js").read_text()
DASH_HTML = (STATIC / "dash.html").read_text()
CAM_HTML = (STATIC / "cam.html").read_text()
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
KEY = "sesame"


@pytest.fixture(autouse=True)
def _shadow(monkeypatch):
    monkeypatch.delenv("LV_ACI", raising=False)


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1e-6)


def watch_loop(items=None):
    ev: list = []
    wl = L.WatchLoop(SimpleNamespace(), Clock(), SimpleNamespace(), ev.append, L.WatchCfg(need_yes=1))
    wl.items = items if items is not None else [WatchItem("falls", "Is someone falling?", tier="high_recall"),
                                                 WatchItem("drinks", "Is someone drinking?")]
    return wl, ev


# ---------------------------------------------------------------- set_tier
def test_set_tier_changes_the_rule_and_emits():
    wl, ev = watch_loop()
    assert wl.set_tier("falls", "high_precision") is True      # a life-safety rule may be changed by the operator
    assert next(w for w in wl.items if w.label == "falls").tier == "high_precision"
    assert [e for e in ev if e["type"] == "rule_tier"] == [{"type": "rule_tier", "t": pytest.approx(0.0), "label": "falls",
                                                             "tier": "high_precision"}]
    assert next(w for w in wl.state()["watch"] if w["label"] == "falls")["tier"] == "high_precision"
    assert wl._gates("falls").joint is False      # the gates follow the new tier
    assert wl.set_tier("nope", "balanced") is False
    with pytest.raises(ValueError, match="tier must be"):
        wl.set_tier("drinks", "paranoid")
    assert next(w for w in wl.items if w.label == "drinks").tier in ("", "balanced")
    assert len([e for e in ev if e["type"] == "rule_tier"]) == 1


def test_tier_route():
    wl, _ = watch_loop()
    c = TestClient(web.create_app(wl, FanoutHub(None), FrameBuffer()))
    r = c.post("/api/rules/tier", json={"label": "drinks", "tier": "high_recall"})
    assert r.status_code == 200 and r.json() == {"label": "drinks", "tier": "high_recall"}
    assert next(w for w in wl.items if w.label == "drinks").tier == "high_recall"
    assert c.post("/api/rules/tier", json={"label": "drinks", "tier": "loud"}).status_code == 400
    assert c.post("/api/rules/tier", json={"label": "nope", "tier": "balanced"}).status_code == 404
    assert c.post("/api/rules/tier", json={"label": "drinks"}).status_code == 422


# ---------------------------------------------------------------- time zone
class SubmitLoop:
    """A loop that records what was submitted and the zone it had at that moment; `busy` answers "busy" that many times."""

    def __init__(self, busy=0, busy_at=None):
        self.tz_offset_min = None
        self.got: list[tuple[str, int | None]] = []
        self.busy, self.busy_at, self.calls = busy, busy_at, 0
        self.lock = threading.Lock()

    def state(self):
        return {"watch": []}

    def submit(self, text):
        with self.lock:
            self.calls += 1
            if self.busy and (self.busy_at is None or self.calls >= self.busy_at):
                self.busy -= 1
                return "busy"
            self.got.append((text, self.tz_offset_min))
            return "instruction"


def test_instruct_sets_the_zone_before_submit():
    lp = SubmitLoop()
    c = TestClient(web.create_app(lp, FanoutHub(None), FrameBuffer()))
    assert c.post("/api/instruct", json={"text": "tell me when someone falls at night", "tz_offset_min": -330}).status_code == 200
    assert c.post("/api/instruct", json={"text": "tell me when someone drinks"}).status_code == 200      # a spoken one: no zone
    assert lp.got == [("tell me when someone falls at night", -330), ("tell me when someone drinks", -330)]
    assert c.post("/api/instruct", json={"text": "x", "tz_offset_min": 900}).status_code == 422
    assert c.post("/api/instruct", json={"text": "x", "tz_offset_min": -841}).status_code == 422


def test_the_zone_reaches_the_rule_hours():
    """The newest page zone is the one `_decorate` gives a new rule (the voice path has none of its own)."""
    wl, _ = watch_loop([])
    wl.tz_offset_min = -330
    plan = SimpleNamespace(mode="add", watch=[WatchItem("door", "Is someone opening a door?")])
    from secondlook.watch import temporal as TM
    wl._decorate(plan, TM.parse_temporal("tell me when someone opens a door between 11 PM and 6 AM"), "", "door")
    assert plan.watch[0].tz_offset_min == -330 and plan.watch[0].hours == [(23 * 60, 6 * 60)]


def test_tz_asker_falls_back_to_the_newest_page_zone():
    got = []
    inner = SimpleNamespace(ask=lambda text, off, session, tz: got.append((off, tz)) or {})
    page = {"off": None}
    a = LS.TzAsker(inner, page_offset=lambda: page["off"])
    a.ask("what did P1 do")
    page["off"] = -330
    a.ask("what did P1 do")
    a.ask("what did P1 do", tz_offset_min=60)      # the page's own value wins
    a.ask("what did P1 do", tz="Europe/Paris")      # a named zone wins
    assert got == [(None, None), (330, None), (60, None), (None, "Europe/Paris")]
    assert LS.TzAsker(inner).ask("x") == {}      # without a fallback as before


def test_the_pages_send_their_zone():
    assert "tz_offset_min: new Date().getTimezoneOffset()" in DASH_JS[DASH_JS.index("async function submitInstruction"):]
    assert "tz_offset_min: new Date().getTimezoneOffset()" in CAM_HTML


# ---------------------------------------------------------------- recipes
def test_recipes_catalog_route():
    c = TestClient(web.create_app(SubmitLoop(), FanoutHub(None), FrameBuffer()))
    j = c.get("/api/recipes").json()
    assert j == {"recipes": R.catalog()}
    assert all({"id", "title", "blurb", "rules"} <= set(r) for r in j["recipes"])
    assert all({"instruction", "why", "evidence"} == set(x) for r in j["recipes"] for x in r["rules"])
    assert not any(M.is_question(x.instruction) for r in R.RECIPES for x in r.rules)      # each one goes the instruction way


def test_recipe_apply_submits_the_chosen_rules_in_order():
    lp = SubmitLoop()
    c = TestClient(web.create_app(lp, FanoutHub(None), FrameBuffer()))
    eld = R.recipe("eldercare")
    r = c.post("/api/recipes/apply", json={"id": "eldercare", "rules": [3, 0], "tz_offset_min": -60})
    assert r.status_code == 200 and r.json() == {"queued": 2}
    assert lp.got == [(eld.rules[3].instruction, -60), (eld.rules[0].instruction, -60)]
    lp.got.clear()
    assert c.post("/api/recipes/apply", json={"id": "kitchen"}).json() == {"queued": 3}
    assert [t for t, _ in lp.got] == [x.instruction for x in R.recipe("kitchen").rules]
    assert c.post("/api/recipes/apply", json={"id": "nope"}).status_code == 404
    for bad in ([], [9], [-1], [0, 0]):
        assert c.post("/api/recipes/apply", json={"id": "kitchen", "rules": bad}).status_code == 400


def test_recipe_apply_busy_first_is_429():
    lp = SubmitLoop(busy=1)
    c = TestClient(web.create_app(lp, FanoutHub(None), FrameBuffer()))
    assert c.post("/api/recipes/apply", json={"id": "kitchen"}).status_code == 429
    assert lp.got == []


def test_recipe_apply_waits_for_room_and_keeps_the_order(monkeypatch):
    monkeypatch.setattr(web, "RECIPE_RETRY_S", 0.01)
    lp = SubmitLoop(busy=3, busy_at=3)      # the 3rd submit and the 2 retries after it are "busy"
    app = web.create_app(lp, FanoutHub(None), FrameBuffer())
    c = TestClient(app)
    rules = [x.instruction for x in R.recipe("eldercare").rules]
    assert c.post("/api/recipes/apply", json={"id": "eldercare"}).json() == {"queued": 5}
    deadline = time.monotonic() + 5
    while len(lp.got) < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [t for t, _ in lp.got] == rules
    assert not app.state.recipe_backlog


# ---------------------------------------------------------------- feedback -> calibrator
class FakeHistory:
    def __init__(self, rated=()):
        self.rated = list(rated)

    def ratings(self, rule_id=None, limit=200):
        return list(self.rated)


def test_a_rating_counts_once_per_alert_and_a_change_applies_the_new_verdict(tmp_path):
    wl, _ = watch_loop()
    cal = SENS.Calibrator(path=tmp_path / "calibration.json")
    fc = LS.FeedbackCalibration(wl, cal, FakeHistory([{"id": "old", "verdict": "false"}]))
    try:
        rid = wl.rule_id(wl.items[1])
        ev = {"type": "alert_feedback", "id": "a1", "verdict": "false", "rule_id": rid, "label": "drinks"}
        assert fc.apply(ev) is True
        assert fc.apply(dict(ev)) is False      # the same rating again (an upsert): not counted
        assert fc.apply({**ev, "verdict": "true"}) is True      # changed: the earlier verdict is taken back, the new one counts (m11)
        r = cal.summary()["rules"][rid]
        assert (r["rated"], r["false"], r["true"], r["tier"], r["life_safety"]) == (1, 0, 1, "balanced", False)
        assert fc.apply({**ev, "id": "old", "verdict": "false"}) is False      # seeded from the history's feedback table
        assert fc.apply({**ev, "id": "a2", "verdict": "maybe"}) is False
        assert fc.apply({**ev, "id": "a3", "rule_id": None}) is False
        fall = wl.rule_id(wl.items[0])
        assert fc.apply({**ev, "id": "f1", "rule_id": fall, "label": "falls"}) is True
        f = cal.summary()["rules"][fall]
        assert f["tier"] == "high_recall" and f["life_safety"] is True and f["offset"] <= 0      # never raised on a life-safety rule
        assert json.loads((tmp_path / "calibration.json").read_text())["rules"][rid]["rated"] == 1
    finally:
        fc.stop()


def test_hub_events_reach_the_calibrator_off_the_emitting_thread(tmp_path):
    wl, _ = watch_loop()
    cal = SENS.Calibrator(path=None)
    seen = []
    real = cal.rate
    cal.rate = lambda *a, **k: seen.append(threading.current_thread().name) or real(*a, **k)
    fc = LS.FeedbackCalibration(wl, cal)
    try:
        hub = FanoutHub(None)
        hub.subscribe(fc.on_event)
        rid = rule_id("Is someone drinking?")
        for v in ("false", "false", "true"):
            hub({"type": "alert_feedback", "id": "a1", "verdict": v, "rule_id": rid, "label": "drinks"})
        hub({"type": "alert", "id": "a2", "label": "drinks"})
        fc.flush()
        assert cal.summary()["rules"][rid]["rated"] == 1      # one alert, its last verdict (m11)
        assert seen and all(n.startswith("lv-calib") for n in seen)
    finally:
        fc.stop()


class LiveLoop:
    def __init__(self) -> None:
        self.items = [WatchItem("waving", "Is someone waving?")]
        self.tracks = self.focus = self.memory = None
        self.cfg = WatchCfg()
        self.submitted: list[str] = []
        self.tz_offset_min = None
        self.calibrator = None

    def state(self) -> dict:
        return {"t": 1.0, "watch": [{"label": w.label, "question": w.question} for w in self.items], "windows": []}

    def submit(self, text: str) -> None:
        self.submitted.append(text)


def test_live_server_wires_the_calibrator_and_the_summary_route(tmp_path, monkeypatch):
    system = SimpleNamespace(loop=LiveLoop(), hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()),
                             people=None)
    history = SimpleNamespace(root=tmp_path, ratings=lambda rule_id=None, limit=200: [])
    monkeypatch.setenv("LV_NOTIFY", "0")
    app = LS.create_live_app(system, KEY, history=history)
    live = app.state.live
    assert system.loop.calibrator is live.calibration.cal and live.calibration.cal.mode == "shadow"
    assert live.calibration.cal.path == tmp_path / LS.CALIBRATION_FILE
    with TestClient(app) as c:
        assert c.get("/api/calibration").status_code == 401
        system.hub({"type": "alert_feedback", "id": "a1", "verdict": "false", "rule_id": "r1", "label": "waving"})
        live.calibration.flush()
        j = c.get("/api/calibration", headers={"X-LV-Key": KEY}).json()
        assert j["mode"] == "shadow" and j["rules"]["r1"]["rated"] == 1 and j["rules"]["r1"]["false"] == 1
        r = c.post("/api/instruct", json={"text": "watch the door", "tz_offset_min": 120}, headers={"X-LV-Key": KEY})
        assert r.status_code == 200 and system.loop.tz_offset_min == 120


# ---------------------------------------------------------------- dashboard
def block(src: str, name: str) -> str:
    m = re.search(rf"// ==== {name}[^\n]*\n(.*?)// ==== end {name}", src, re.DOTALL)
    assert m, f"block {name} is missing"
    return m.group(1)


def run_js(body: str):
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    js = block(DASH_JS, "tier helpers") + "\n" + body
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_condition_badges_and_notes():
    out = run_js("""return [
      condBadges({ tier: 'balanced' }), condBadges(null),
      condBadges({ hold_s: 15, absent_s: 7200, absent_kind: 'person', hours: [[1380, 360]] }),
      condBadges({ absent_s: 300, absent_kind: 'motion' }), condBadges({ hold_s: 5400 }), condBadges({ hold_s: 125 }),
      timeNotesText(['watched only 23:00-06:00 (local time)', 'alerts only after it lasts 15 s']), timeNotesText(undefined),
      tierName('high_precision'), tierName('x'), TIER_OPTIONS.map((o) => o[0]),
      recipeApplyBody('eldercare', [0, 2], -330), recipeApplyBody('eldercare', [], 0)];""")
    assert out[0] == [] and out[1] == []
    assert out[2] == ["holds 15 s", "after 2 h absent", "23:00-06:00"]
    assert out[3] == ["after 5 min without motion"] and out[4] == ["holds 90 min"] and out[5] == ["holds 125 s"]
    assert out[6] == "Watching only 23:00-06:00 (local time). Alerts only after it lasts 15 s" and out[7] == ""
    assert out[8] == "high_precision" and out[9] == "balanced" and out[10] == list(SENS.TIER_NAMES)
    assert out[11] == {"id": "eldercare", "rules": [0, 2], "tz_offset_min": -330} and out[12] is None


def test_dashboard_wiring():
    assert "innerHTML" not in DASH_JS and "innerHTML" not in DASH_HTML
    assert " style=" not in DASH_HTML and not re.search(r"\son[a-z]+=", DASH_HTML)
    rules = DASH_JS[DASH_JS.index("function renderRules()"):]
    assert '"/api/rules/tier"' in rules and "condBadges(w)" in rules and "TIER_OPTIONS" in rules
    assert 'e.type === "rule_tier"' in DASH_JS and "timeNotesText(e.time_notes)" in DASH_JS
    assert '"/api/recipes/apply"' in DASH_JS and 'api("/api/recipes")' in DASH_JS
    instr = DASH_HTML[DASH_HTML.index('id="panel-instr"'):DASH_HTML.index("</section>", DASH_HTML.index('id="panel-instr"'))]
    assert 'id="recipe-btn"' in instr and 'id="recipes"' in instr


# ---------------------------------------------------------------- the mock speaks the same routes
def test_mock_routes_have_the_live_shapes():
    sys.path.insert(0, str(ROOT / "scripts"))
    import dash_mock_server as MOCK
    wl, _ = watch_loop()
    mine = TestClient(web.create_app(wl, FanoutHub(None), FrameBuffer()))
    with TestClient(MOCK.create_app()) as mock:
        assert mock.get("/api/recipes").json() == mine.get("/api/recipes").json()
        r = mock.post("/api/instruct", json={"text": "tell me when someone opens a door between 11 PM and 6 AM", "tz_offset_min": -330})
        assert r.status_code == 200
        w = next(x for x in mock.get("/api/state").json()["watch"] if x["label"] == "opens a door")
        assert w["hours"] == [[1380, 360]] and w["tier"] == "balanced"
        assert mock.post("/api/rules/tier", json={"label": "opens a door", "tier": "high_precision"}).json() == \
            mine.post("/api/rules/tier", json={"label": "drinks", "tier": "high_precision"}).json() | {"label": "opens a door"}
        assert mock.post("/api/rules/tier", json={"label": "nope", "tier": "balanced"}).status_code == 404
        assert mock.post("/api/rules/tier", json={"label": "opens a door", "tier": "x"}).status_code == 400
        assert set(mock.post("/api/recipes/apply", json={"id": "kitchen", "rules": [0]}).json()) == {"queued"}
        assert set(mock.get("/api/calibration").json()) == set(SENS.Calibrator(path=None).summary())
