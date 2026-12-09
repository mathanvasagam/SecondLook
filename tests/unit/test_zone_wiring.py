"""Item 9 wired end to end: zone routes, privacy masks before the buffer and on the video relay, zone rules in the watch loop
(planned by code, fired from the tracker boxes) and the dashboard's pure zone helpers."""
from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.unit.test_live_server import KEY, drain_until, make_system

import fake_phone_ws
from secondlook.watch import ingest as I
from secondlook.watch import live_server as LS
from secondlook.watch import loop as L
from secondlook.watch import zones as ZN
from secondlook.watch.plan import WatchItem

ROOT = Path(__file__).resolve().parents[2]
DASH_JS = (ROOT / "src/secondlook/watch/static/dash.js").read_text(encoding="utf-8")
LEFT_MASK = {"name": "tv", "kind": "ignore", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
DOOR = {"name": "door", "kind": "zone", "points": [[0.6, 0.5], [1, 0.5], [1, 1], [0.6, 1]]}


# ------------------------------------------------------------------------------------------------ routes
@pytest.fixture
def served(tmp_path):
    system = make_system()
    history = type("H", (), {"root": tmp_path, "memory": None})()
    app = LS.create_live_app(system, KEY, history=history)
    with TestClient(app, headers={"X-LV-Key": KEY}) as client:
        yield system, client, tmp_path


def test_zone_routes_validate_save_and_persist(served):
    system, c, root = served
    assert c.get("/api/zones").json() == {"camera": "", "zones": []}
    r = c.post("/api/zones", json={"zones": [DOOR, LEFT_MASK]})
    assert r.status_code == 200 and [z["name"] for z in r.json()["zones"]] == ["door", "tv"]
    assert [z.name for z in system.loop.zone_store.get("")] == ["door", "tv"]
    assert json.loads((root / "zones.json").read_text())[""][0]["name"] == "door"
    for bad, word in (({"zones": [{"name": "x", "points": [[0, 0], [1, 1]]}]}, "3-"),
                      ({"zones": [DOOR, DOOR]}, "unique"),
                      ({"zones": [{**DOOR, "kind": "secret"}]}, "kind"),
                      ({"zones": [{**DOOR, "colour": "red"}]}, "colour"),
                      ({"zones": "door"}, "list")):
        r = c.post("/api/zones", json=bad)
        assert r.status_code == 400 and word in r.json()["detail"], bad
    assert len(c.get("/api/zones").json()["zones"]) == 2           # a bad save changes nothing


# ------------------------------------------------------------------------------------------------ masks
class Buf:
    def __init__(self):
        self.added = []

    def add(self, t, jpeg, keep=True):
        self.added.append((t, jpeg))


def test_masks_are_painted_before_the_buffer_decoded_copy_and_readers():
    buf = Buf()
    ing = I.Ingest(None, buf, None, keep_decoded=True)
    seen = []
    ing.on_frame.append(lambda rgb, t: seen.append(rgb))
    rgb = np.full((48, 64, 3), 200, np.uint8)
    ing._store(1.0, rgb, True)                                       # no masks: unchanged
    assert seen[-1] is rgb and ing.newest_decoded(1.0).mean() > 150
    store = ZN.ZoneStore(None)
    store.set("", [LEFT_MASK])
    ing.masks = lambda: store.get("")
    ing._store(2.0, rgb, True)
    assert rgb.min() == 200                                          # the camera's array is not changed
    assert seen[-1][:, :30].max() == 0 and seen[-1][:, 40:].min() == 200
    dec = ing.newest_decoded(2.0)
    assert dec[:, :28].max() < 20 and dec[:, 40:].min() > 150
    stored = cv2.imdecode(np.frombuffer(buf.added[-1][1], np.uint8), cv2.IMREAD_COLOR)
    assert stored[:, :28].max() < 20 and stored[:, 40:].min() > 150
    store.set("", [DOOR])                                            # a zone only: no mask
    ing._store(3.0, rgb, True)
    assert seen[-1] is rgb


def test_a_failing_zone_store_drops_the_frame_instead_of_leaking_it():
    buf = Buf()
    ing = I.Ingest(None, buf, None)

    def broken():
        raise OSError("disk")
    ing.masks = broken
    ing._store(1.0, np.zeros((8, 8, 3), np.uint8), True)
    assert buf.added == []


def jpeg_of(img) -> bytes:
    ok, b = cv2.imencode(".jpg", img)
    assert ok
    return b.tobytes()


def test_masked_jpeg_paints_only_with_ignore_zones():
    img = np.full((48, 64, 3), 120, np.uint8)
    raw = jpeg_of(img)
    assert LS.masked_jpeg(raw, []) is raw and LS.masked_jpeg(raw, [ZN.Zone(**DOOR)]) is raw
    out = cv2.imdecode(np.frombuffer(LS.masked_jpeg(raw, [ZN.Zone(**LEFT_MASK)]), np.uint8), cv2.IMREAD_COLOR)
    assert out[:, :28].max() < 20 and out[:, 40:].min() > 100
    assert LS.masked_jpeg(b"\xff\xd8junk", [ZN.Zone(**LEFT_MASK)]) is None


def relayed_jpeg(live) -> np.ndarray:
    msg = live.video.latest
    n = struct.unpack(">I", msg[:4])[0]
    return cv2.imdecode(np.frombuffer(msg[4 + n:], np.uint8), cv2.IMREAD_COLOR)


def send_frame(ws, live, seq: int, img) -> np.ndarray:
    before = live.video.received
    ws.send_bytes(fake_phone_ws.encode_frame(seq, 5000.0 + seq * 300, jpeg_of(img), 64, 48))
    for _ in range(200):
        if live.video.received > before:
            break
        time.sleep(0.02)
    assert live.video.received > before
    return relayed_jpeg(live)


def test_the_video_relay_sends_the_masked_frame_only_when_a_mask_exists(served):
    system, c, _ = served
    live = c.app.state.live
    img = np.full((48, 64, 3), 150, np.uint8)
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as ws:
        ws.send_text(json.dumps({"type": "hello", "device": "pixel", "w": 64, "h": 48}))
        ws.send_text(json.dumps({"type": "ping", "t_ms": 5000.0}))
        drain_until(ws, lambda m: m["type"] == "pong")
        assert send_frame(ws, live, 1, img)[:, :28].min() > 100      # no mask: the camera's JPEG as it came
        assert c.post("/api/zones", json={"zones": [LEFT_MASK]}).status_code == 200
        assert system.ingest.masks()[0].name == "tv"                 # ingest paints the same zones
        out = send_frame(ws, live, 2, img)
    assert out[:, :28].max() < 20 and out[:, 40:].min() > 100


# ------------------------------------------------------------------------------------------------ zone rules in the loop
class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t


class FBuf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"

    def last_time(self):
        return None


class NoModel:
    def __init__(self):
        self.plans = []

    def score_yes(self, frames, q):
        raise AssertionError("a zone rule is decided by the tracker, never by the proposer")

    def plan(self, text, current):
        self.plans.append(text)
        raise L.PlanError("planner called")


class Tracks:
    def __init__(self):
        self.cur = []

    def persons(self):
        return list(self.cur)

    def latest(self):
        return {"t": 1.0, "w": 100, "h": 100, "persons": list(self.cur)}


class Labels:
    def __init__(self):
        self.of = {}

    def names(self):
        return dict(self.of)


def zone_loop(zones=(DOOR,)):
    clk, ev, tr, be = Clock(), [], Tracks(), NoModel()
    wl = L.WatchLoop(be, clk, FBuf(), ev.append, L.WatchCfg(need_yes=1), tracks=tr)
    wl.add_rules = True
    wl.zone_store = ZN.ZoneStore(None)
    wl.zone_store.set("", list(zones))
    wl.labels = Labels()
    clk.t = wl.t0 + 2.0
    return wl, clk, ev, tr, be


def step(wl, clk, n=1, dt=2.0):
    for _ in range(n):
        clk.t += dt
        wl._window(clk.t)


def alerts(ev):
    return [e for e in ev if e["type"] == "alert"]


def test_a_zone_instruction_becomes_a_tracker_rule_without_a_model_call():
    wl, _clk, ev, _tr, be = zone_loop()
    wl._instruct("tell me when someone enters the door zone", 0.0)
    assert be.plans == []
    (it,) = wl.items
    assert (it.label, it.zone, it.zone_kind, it.scope) == ("enters the door zone", "door", "enter", "everyone")
    assert it.question == "Does someone enter the door zone?"
    assert it.conditions()["zone"] == "door" and it.conditions()["zone_kind"] == "enter"
    ins = next(e for e in ev if e["type"] == "instruction")
    assert ins["conditions"]["enters the door zone"]["zone"] == "door" and ins["plan"]["watch"][0]["zone_kind"] == "enter"
    assert L.is_zone_rule(it) and L.is_tracker_rule(it) and not L.is_absence_rule(it)


def test_an_unknown_zone_is_refused_and_an_unknown_area_goes_to_the_planner():
    wl, _clk, ev, _tr, be = zone_loop()
    wl._instruct("tell me when someone enters the kitchen zone", 0.0)
    err = next(e for e in ev if e["type"] == "plan_error")
    assert err["error"] == "no zone named 'kitchen'; draw it first" and be.plans == [] and wl.items == []
    wl._instruct("tell me if someone sits in the waiting area", 0.0)
    assert be.plans == ["tell me if someone sits in the waiting area"]


def test_enter_fires_once_per_entry_with_the_stable_label():
    wl, clk, ev, tr, _be = zone_loop()
    wl._instruct("tell me when someone enters the door zone", 0.0)
    wl.labels.of = {7: "P1"}
    tr.cur = [{"id": 7, "box": [10, 10, 30, 90]}]                     # feet at (20, 90): outside the door zone
    step(wl, clk, 2)
    assert alerts(ev) == []
    tr.cur = [{"id": 7, "box": [70, 20, 90, 80]}]                     # feet at (80, 80): inside
    step(wl, clk, 3)                                                  # two readings flip the state, then stays inside
    (a,) = alerts(ev)
    assert a["sentence"] == "P1 entered the door zone." and a["source"] == "zone" and a["person"] == "P1"
    assert a["label"] == "enters the door zone" and a["zone"] == "door" and "confirm" not in a and "attrib_p" not in a
    assert not any(e["type"] == "confirm_submit" for e in ev)
    tr.cur = []                                                       # left (a person missing reads as outside)
    step(wl, clk, 2)
    tr.cur = [{"id": 9, "box": [70, 20, 90, 80]}]                     # someone without a label yet: the track id is the key
    step(wl, clk, 2)
    assert alerts(ev)[-1]["sentence"] == "Someone entered the door zone." and "person" not in alerts(ev)[-1]


def test_inside_with_a_hold_and_a_person_scope():
    bed = {"name": "bed", "kind": "zone", "points": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]}
    wl, clk, ev, tr, _be = zone_loop((DOOR, bed))
    wl._instruct("if P2 is in the bed zone for 5 minutes", 0.0)
    (it,) = wl.items
    assert it.scope == "P2" and it.zone_kind == "inside" and it.hold_s == 300 and it.label == "is in the bed zone (P2)"
    wl.labels.of = {1: "P1", 2: "P2"}
    tr.cur = [{"id": 1, "box": [5, 5, 40, 40]}, {"id": 2, "box": [5, 5, 40, 45]}]      # both lie on the bed (box mode)
    step(wl, clk, 4, dt=60.0)
    assert alerts(ev) == []
    step(wl, clk, 3, dt=60.0)
    (a,) = alerts(ev)
    assert a["person"] == "P2" and a["sentence"] == "P2 has been in the bed zone for 5 min."


def test_leaves_fires_on_exit_and_hours_are_respected():
    wl, clk, ev, tr, _be = zone_loop()
    wl._instruct("when P1 leaves the door zone", 0.0)
    wl.labels.of = {1: "P1"}
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)
    tr.cur = [{"id": 1, "box": [10, 10, 30, 50]}]
    wl._in_hours = lambda w, wall=None: False                         # outside its hours: not evaluated
    step(wl, clk, 3)
    assert alerts(ev) == []
    wl._in_hours = lambda w, wall=None: True
    tr.cur = [{"id": 1, "box": [70, 20, 90, 80]}]
    step(wl, clk, 3)
    tr.cur = [{"id": 1, "box": [10, 10, 30, 50]}]
    step(wl, clk, 3)
    assert [a["sentence"] for a in alerts(ev)] == ["P1 left the door zone."]


def test_zone_rules_skip_batch_scoring_person_checks_and_waiting():
    wl, _clk, _ev, _tr, _be = zone_loop()
    it = WatchItem("enters the door zone (P1)", "Does P1 enter the door zone?", scope="P1", zone="door", zone_kind="enter")
    wl.items = [it]
    wl.person_check, wl.attrib = "periodic", "bac"
    wl.focus = type("Fo", (), {"bound": {}, "active": lambda self: {}, "selected": None})()
    assert not wl._pc_rule(it.label) and wl.waiting() == []
    wl.be.score_yes_batch = lambda frames, qs: pytest.fail("no batch question for a zone rule")
    assert wl._score_batch([it], {}, set(), [b"f"], None, False) == {}


def test_every_absence_rule_exclusion_also_covers_zone_rules():
    """Each place that keeps absence rules away from the proposer, the person check or attribution keeps zone rules away too."""
    src = (ROOT / "src/secondlook/watch/loop.py").read_text(encoding="utf-8")
    uses = [ln.strip() for ln in src.splitlines() if "is_absence_rule(" in ln and "def is_absence_rule" not in ln]
    # the remaining direct uses: the tracker rule test itself, and the window path that zone rules never reach (filtered out above it)
    assert len(uses) == 4, uses
    assert any("def is_tracker_rule" in ln or "return is_absence_rule(it) or is_zone_rule(it)" in ln for ln in uses)


# ------------------------------------------------------------------------------------------------ dashboard helpers (node)
NODE = shutil.which("node")


def helpers() -> str:
    m = re.search(r"// ==== zones helpers[^\n]*\n(.*?)// ==== end zones helpers", DASH_JS, re.DOTALL)
    assert m, "zones helpers block is missing"
    return m.group(1)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dash_zone_helpers():
    js = helpers() + """
const out = {
  norm: zoneNorm(160, 90, 320, 180), clamp: zoneNorm(-5, 400, 320, 180), zero: zoneNorm(1, 1, 0, 0),
  corners: zoneCorners([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.5, 0.5], [0.5001, 0.5002]]),
  p1: zoneProblem("", [[0, 0], [1, 0], [1, 1]], []), p2: zoneProblem("Door", [[0, 0], [1, 0]], []),
  p3: zoneProblem("Door", [[0, 0], [1, 0], [1, 1]], [{name: "door"}]), ok: zoneProblem("Front  Door", [[0, 0], [1, 0], [1, 1]], []),
  body: zonesBody([{name: " Front Door ", kind: "ignore", points: [[0, 0], [1, 0], [1, 1]]}, {name: "bed", kind: "x", points: [[0, 0], [1, 0], [1, 1]], mode: "box"}]),
  px: zonePixels([[0.5, 0.25]], 200, 100),
  sum: [zoneSummary([]), zoneSummary([{kind: "zone"}, {kind: "ignore"}, {kind: "zone"}])],
};
console.log(JSON.stringify(out));
"""
    out = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["norm"] == [0.5, 0.5] and out["clamp"] == [0, 1] and out["zero"] == [0, 0]
    assert out["corners"] == [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]
    assert out["p1"].startswith("Give") and out["p2"].startswith("Click") and "already" in out["p3"] and out["ok"] is None
    assert out["body"]["zones"][0] == {"name": "front door", "kind": "ignore", "points": [[0, 0], [1, 0], [1, 1]]}
    assert out["body"]["zones"][1]["kind"] == "zone" and out["body"]["zones"][1]["mode"] == "box"
    assert out["px"] == [[100, 25]] and out["sum"] == ["", "2 zones, 1 privacy mask"]


def test_the_page_never_uses_inner_html_and_keeps_zone_markers():
    html = (ROOT / "src/secondlook/watch/static/dash.html").read_text(encoding="utf-8")
    assert "innerHTML" not in DASH_JS and "innerHTML" not in html
    for ident in ("zones-btn", "zone-panel", "zone-name", "zone-kind", "zone-done", "zone-save", "zone-list"):
        assert f'id="{ident}"' in html, ident
    assert "paintZones(g);" in DASH_JS and "zoneEd.on) return;" in DASH_JS
