"""The server features of the new UI (docs/UI_REDESIGN.md sections 8 and 10): the instruction preview, per-rule level and snooze, the
certainty words of an alert, the notifier's levels and quiet hours, acknowledgement by name, camera names, the hourly rate in the
control status and the camera query of the relayed video socket."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.unit.test_control_t225 import Env, ready_env
from tests.unit.test_notify import (
    ALERT,
    live_app,  # noqa: F401 - the live server fixture of the notifier tests
    make_notifier,
    wait_for,
)
from tests.unit.test_rule_conditions import Be, Buf, Clock, alerts, run_windows

from secondlook.control import proxy as PX
from secondlook.watch import camera_names as CN
from secondlook.watch import loop as L
from secondlook.watch import notify as NT
from secondlook.watch import sensitivity as S
from secondlook.watch import web
from secondlook.watch.plan import PlanError, WatchItem

FALL = json.dumps({"mode": "replace", "watch": [{"label": "someone falls", "question": "Is someone falling?"}], "decide": None})
DRINK = json.dumps({"mode": "replace", "watch": [{"label": "someone drinks", "question": "Is someone drinking?"}], "decide": None})
BAD = json.dumps({"mode": "remove", "watch": [{"label": "nothing like this", "question": "?"}], "decide": None})
PLANS = {"tell me when someone falls": FALL, "tell me when someone drinks": DRINK, "stop watching flying": BAD}


def make_loop(ev=None):
    clk = Clock()
    ev = [] if ev is None else ev
    wl = L.WatchLoop(Be(0.9, plans=dict(PLANS)), clk, Buf(), ev.append, L.WatchCfg(need_yes=1))
    wl.add_rules = True
    return wl, clk, ev


# ------------------------------------------------------------------------------------------------ certainty and level (pure)
@pytest.mark.parametrize("confirm,key", [
    ({"p_x": 0.95, "gate": {"min_p": 0.8, "path": "min_p"}}, "looks"),
    ({"p_x": 0.9, "gate": {"min_p": 0.8, "path": "min_p"}}, "looks"),
    ({"p_x": 0.85, "gate": {"min_p": 0.8, "path": "min_p"}}, "probably"),
    ({"p_x": 0.93, "gate": {"min_p": 0.95, "path": "min_p"}}, "possibly"),      # below its own min_p: it passed another way
    ({"p_x": 0.96, "gate": {"min_p": 0.95, "path": "min_p"}}, "looks"),         # max(0.9, min_p)
    ({"p_x": 0.6, "gate": {"min_p": 0.6, "path": "min_p"}}, "probably"),
    ({"p_x": 0.97, "gate": {"min_p": 0.8, "path": "joint"}}, "possibly"),
    ({"p": 0.99}, "possibly"),                                                  # no gate
    ({"error": "timeout"}, "possibly"),
    (None, "possibly"),
    ({"p_x": True, "gate": {"min_p": 0.8, "path": "min_p"}}, "possibly"),
])
def test_certainty_words_from_the_gate(confirm, key):
    c = S.certainty(confirm)
    assert c["key"] == key and c["words"] == S.CERTAINTY_WORDS[key] and c["check"] == (key == "possibly")


def test_level_defaults_from_life_safety_words_and_is_in_the_conditions():
    assert S.default_level("someone falls") == "urgent" and S.default_level("someone drinks") == "notice"
    assert WatchItem("someone falls", "Is someone falling?").alert_level() == "urgent"
    assert WatchItem("someone falls", "Is someone falling?", level="notice").conditions()["level"] == "notice"
    assert WatchItem("someone drinks", "Is someone drinking?").conditions() == {"tier": "balanced", "level": "notice"}


# ------------------------------------------------------------------------------------------------ preview = the apply path's reading
def test_preview_reads_like_apply_and_changes_nothing():
    wl, clk, ev = make_loop()
    got = wl.preview("tell me when someone falls between 11 PM and 6 AM", tz_offset_min=-60)
    assert got["mode"] == "replace" and got["time_notes"] and wl.items == [] and ev == []
    r = got["rules"][0]
    assert r["label"] == "someone falls" and r["question"] == "Is someone falling?" and r["scope"] == "everyone"
    assert r["tier"] == "high_recall" and r["level"] == "urgent" and r["zone"] == ""
    assert r["conditions"]["hours"] == [[23 * 60, 6 * 60]] and r["conditions"]["level"] == "urgent"
    wl._instruct("tell me when someone falls between 11 PM and 6 AM", clk.now())
    ins = next(e for e in ev if e["type"] == "instruction")
    assert ins["labels"] == [r["label"]] and ins["conditions"]["someone falls"]["level"] == "urgent"
    assert wl.items[0].tz_offset_min is None      # the preview's zone did not stick to the loop
    with pytest.raises(PlanError):
        wl.preview("stop watching flying")      # the planner's reading does not fit the rules: a readable error
    assert len(wl.items) == 1


def test_a_rule_said_again_keeps_its_level_and_snooze():
    wl, clk, _ = make_loop()
    wl._instruct("tell me when someone drinks", clk.now())
    assert wl.set_level("someone drinks", "urgent") and wl.set_pause("someone drinks", time.time() + 600)
    wl._instruct("tell me when someone drinks", clk.now())
    it = wl.items[0]
    assert it.level == "urgent" and it.paused_until > time.time()


def app_for(wl):
    return TestClient(web.create_app(wl, SimpleNamespace(recent=list), Buf()))


def test_preview_route_answers_errors_and_is_rate_limited():
    wl, _clk, ev = make_loop()
    c = app_for(wl)
    r = c.post("/api/instruct/preview", json={"text": "tell me when someone drinks", "tz_offset_min": 0})
    assert r.status_code == 200 and r.json()["rules"][0]["level"] == "notice" and wl.items == []
    assert set(r.json()) == {"mode", "rules", "notes", "time_notes"}
    assert set(r.json()["rules"][0]) == {"label", "question", "scope", "tier", "level", "conditions", "zone"}
    r = c.post("/api/instruct/preview", json={"text": "stop watching flying"})
    assert r.status_code == 400 and "nothing on the watch list" in r.json()["detail"]
    assert c.post("/api/instruct/preview", json={"text": "  "}).status_code == 400
    assert c.post("/api/instruct/preview", json={"text": "x" * 501}).status_code == 400
    c.app.state.preview_limit.n = 0
    assert c.post("/api/instruct/preview", json={"text": "tell me when someone drinks"}).status_code == 429
    assert not [e for e in ev if e["type"] in ("instruction", "plan_error")]


# ------------------------------------------------------------------------------------------------ level and snooze
def test_level_route_and_event():
    wl, clk, ev = make_loop()
    wl._instruct("tell me when someone drinks", clk.now())
    c = app_for(wl)
    assert c.post("/api/rules/level", json={"label": "someone drinks", "level": "loud"}).status_code == 400
    assert c.post("/api/rules/level", json={"label": "nope", "level": "urgent"}).status_code == 404
    r = c.post("/api/rules/level", json={"label": "someone drinks", "level": "urgent"})
    assert r.json() == {"label": "someone drinks", "level": "urgent"}
    assert wl.state()["watch"][0]["level"] == "urgent" and ev[-1] == {"type": "rule_level", "t": ev[-1]["t"], "label": "someone drinks",
                                                                     "level": "urgent"}


def test_pause_until():
    now = 1_800_000_000.0      # 2027-01-15 08:00 UTC
    assert web.pause_until(now, 30) == now + 1800 and web.pause_until(now, 0) == 0.0
    t = web.pause_until(now, until="tomorrow", tz_offset_min=0)
    assert t == 1_800_057_600.0 and time.gmtime(t).tm_hour == 0
    t = web.pause_until(now, until="tomorrow", tz_offset_min=-600)      # UTC+10: local 18:00, midnight is 14:00 UTC
    assert time.gmtime(t).tm_hour == 14 and 0 < t - now <= 86400


def test_pause_route_state_and_scoring():
    wl, clk, ev = make_loop()
    wl._instruct("tell me when someone drinks", clk.now())
    c = app_for(wl)
    assert c.post("/api/rules/pause", json={"label": "someone drinks"}).status_code == 400
    assert c.post("/api/rules/pause", json={"label": "someone drinks", "minutes": 30, "until": "tomorrow"}).status_code == 400
    assert c.post("/api/rules/pause", json={"label": "nope", "minutes": 30}).status_code == 404
    r = c.post("/api/rules/pause", json={"label": "someone drinks", "minutes": 30}).json()
    assert 1790 < r["paused_until"] - time.time() <= 1800 and wl.state()["watch"][0]["paused_until"] == r["paused_until"]
    assert ev[-1]["type"] == "rule_paused"
    wl.be.asked.clear()
    run_windows(wl, clk, 4)
    assert wl.be.asked == [] and not alerts(ev)      # snoozed: not scored, nothing alerted
    r = c.post("/api/rules/pause", json={"label": "someone drinks", "until": "tomorrow", "tz_offset_min": 0}).json()
    assert r["paused_until"] > time.time()
    assert c.post("/api/rules/pause", json={"label": "someone drinks", "minutes": 0}).json()["paused_until"] is None
    assert "paused_until" not in wl.state()["watch"][0]
    run_windows(wl, clk, 2)
    assert wl.be.asked and alerts(ev)


def test_alert_carries_level_and_certainty_and_a_snoozed_rule_drops_a_late_alert():
    wl, clk, ev = make_loop()
    wl.items = [WatchItem("someone falls", "Is someone falling?")]
    run_windows(wl, clk, 2)
    a = alerts(ev)[0]
    assert a["level"] == "urgent" and a["certainty"] == {"key": "possibly", "words": "Possibly", "check": True}      # no confirm
    win = {"labels": [], "queued": True, "ready": False, "sent": set(), "sentence": None}
    wl.items[0].paused_until = time.time() + 60
    assert wl._emit_alert({"t": clk.t + 100, "label": "someone falls"}, {"_win": win, "t_window_end": clk.t}) is False
    assert wl.drop_stats["paused"] == 1


# ------------------------------------------------------------------------------------------------ the notifier: levels and quiet hours
def test_notice_alert_goes_to_level1_once_and_never_escalates(tmp_path):
    clock = SimpleNamespace(t=1_800_000_000.0)
    n, calls = make_notifier(tmp_path, lambda: clock.t)
    n.handle({**ALERT, "id": "n1", "level": "notice"})
    assert wait_for(lambda: len(calls) == 1) and "ntfy.example" in str(calls[0].url)
    assert n.db.get("n1")["state"] == "none" and calls[0].headers["Title"].startswith("Alert: ")
    n.handle({**ALERT, "id": "u1", "level": "urgent"})      # 5 Dec 2026: Urgent goes to level 1 and level 2 at once
    n.handle({**ALERT, "id": "o1"})      # no level (an older event): the same
    assert wait_for(lambda: len(calls) == 5)
    clock.t += 100
    assert n.escalate_due() == 0 and n.db.get("n1")["state"] == "none"
    n.stop()


def test_quiet_hours_hold_notice_never_urgent_and_summarise_when_they_end(tmp_path):
    clock = SimpleNamespace(t=1_800_000_000.0)      # 08:00 UTC
    n, calls = make_notifier(tmp_path, lambda: clock.t)
    n.settings.set({"quiet": [[7 * 60, 9 * 60]], "quiet_tz_offset_min": 0})
    assert NT.in_quiet(n.settings.get(), clock.t)
    n.handle({**ALERT, "id": "n1", "level": "notice", "label": "drinks water"})
    n.handle({**ALERT, "id": "n2", "level": "notice", "label": "drinks water"})
    n.handle({**ALERT, "id": "n3", "level": "notice", "label": "opens the door"})
    n.handle({"type": "routine_missed", "what": "medicine"})
    n.handle({"type": "camera_health", "state": "covered"})
    assert n.flush_held() is False      # still quiet
    time.sleep(0.2)
    assert calls == [] and n.db.get("n1") is None
    n.handle({**ALERT, "id": "u1", "level": "urgent"})      # Urgent is never held (its level 1 and level 2 apps at once)
    assert wait_for(lambda: len(calls) == 2)
    clock.t += 3600      # 09:00: the quiet hours are over
    assert n.flush_held() is True and n.flush_held() is False      # one summary
    assert wait_for(lambda: len(calls) == 3)
    body = calls[2].content.decode()
    assert "3 alerts: drinks water (2), opens the door (1)" in body and "1 routine" in body and "1 camera" in body
    n.stop()


def test_quiet_hours_settings_and_midnight():
    st = NT.validate_settings({"quiet": [[22 * 60, 7 * 60]], "quiet_tz_offset_min": -60})      # 22:00-07:00 in UTC+1
    assert NT.in_quiet(st, 1_800_000_000.0 - 8 * 3600 + 3600 * 1)      # 01:00 UTC = 02:00 local
    assert not NT.in_quiet(st, 1_800_000_000.0)      # 08:00 UTC = 09:00 local
    assert NT.validate_settings({})["quiet"] == []
    for bad in ([[0, 0]], [[0, 1440]], [[1, 2, 3]], "22-7", [[1, 2]] * 5, [[True, 2]]):
        with pytest.raises(NT.SettingsError):
            NT.validate_settings({"quiet": bad})
    with pytest.raises(NT.SettingsError):
        NT.validate_settings({"quiet_tz_offset_min": 900})
    assert NT.alert_level({"level": "notice"}) == "notice" and NT.alert_level({}) == "urgent" and NT.alert_level({"level": "x"}) == "urgent"


# ------------------------------------------------------------------------------------------------ live server: ack by name, camera names
def test_ack_carries_who_and_when(live_app):  # noqa: F811
    c, app, system, _calls = live_app
    got = []
    system.hub.subscribe(got.append)
    h = {"X-LV-Key": "sesame"}
    for aid in ("a-1", "a-2", "a-3"):
        system.hub({"type": "alert", "id": aid, "label": "fall", "t": 1.0, "p_yes": 0.9})
    assert wait_for(lambda: len(app.state.live.alerts) >= 3)
    ids = list(app.state.live.alerts)
    assert c.post(f"/api/alerts/{ids[0]}/ack", headers=h, json={"by": "x" * 33}).status_code == 400
    assert c.post(f"/api/alerts/{ids[0]}/ack", headers=h, json={"by": 7}).status_code == 400
    r = c.post(f"/api/alerts/{ids[0]}/ack", headers=h, json={"by": "  Anna  "})
    assert r.status_code == 200 and r.json() == {"acked": ids[0], "by": "Anna"}
    ack = next(e for e in got if e.get("type") == "alert_ack" and e["id"] == ids[0])
    assert ack["by"] == "Anna" and abs(ack["wall"] - time.time()) < 5
    assert c.post(f"/api/alerts/{ids[1]}/ack", headers=h).status_code == 200      # no body: acknowledged without a name
    ack = next(e for e in got if e.get("type") == "alert_ack" and e["id"] == ids[1])
    assert "by" not in ack and "wall" in ack
    assert c.post("/api/alerts/nope/ack", headers=h, json={"by": "Anna"}).status_code == 404


def test_ack_link_acks_as_link(live_app):  # noqa: F811
    c, _app, system, calls = live_app
    got = []
    system.hub.subscribe(got.append)
    system.hub({"type": "alert", "label": "fall", "t": 1.0, "p_yes": 0.9})
    assert wait_for(lambda: len(calls) == 1)
    path = "/ack/" + _app.state.live.notifier.tokens.make(next(iter(_app.state.live.alerts)))      # a link sent before 5 Dec 2026
    assert c.post(path).status_code == 200
    assert next(e for e in got if e.get("type") == "alert_ack")["by"] == "link"


def test_camera_name_route_state_and_file(live_app, tmp_path):  # noqa: F811
    c, app, _system, _calls = live_app
    h = {"X-LV-Key": "sesame"}
    assert c.post("/api/cameras/name", headers=h, json={"cam": 1, "name": "Hall"}).status_code == 404
    assert c.post("/api/cameras/name", headers=h, json={"cam": 0, "name": "x" * 41}).status_code == 400
    r = c.post("/api/cameras/name", headers=h, json={"cam": 0, "name": " Dad's  room "})
    assert r.json() == {"cam": 0, "name": "Dad's room"}
    assert app.state.live.state_extra()["camera_names"] == {"0": "Dad's room"}
    assert app.state.live.state()["state"]["camera_names"] == {"0": "Dad's room"}
    assert CN.CameraNames(tmp_path / CN.FILE).get("0") == "Dad's room"      # under the history root: kept for the next session
    assert c.post("/api/cameras/name", headers=h, json={"cam": "0", "name": ""}).json()["name"] == ""
    assert app.state.live.state_extra()["camera_names"] == {}


def test_camera_names_store(tmp_path):
    names = CN.CameraNames(tmp_path / "n.json")
    assert names.set_camera_name("cam-b", "Kitchen") == "Kitchen" and names.all() == {"cam-b": "Kitchen"}
    for bad in (None, "\x00x"):
        with pytest.raises(CN.CameraNameError):
            names.set_camera_name("0", bad)
    with pytest.raises(CN.CameraNameError):
        names.set_camera_name("", "x")
    assert CN.CameraNames(tmp_path / "n.json").all() == {"cam-b": "Kitchen"}
    (tmp_path / "bad.json").write_text("{broken")
    assert CN.CameraNames(tmp_path / "bad.json").all() == {}


# ------------------------------------------------------------------------------------------------ control: hourly rate; proxy: camera query
def test_status_spend_has_the_hourly_rate(tmp_path):
    e = Env(tmp_path)
    ready_env(e)
    sp = e.get("/api/c/status").json()["spend"]
    assert sp["per_hour"] == round(e.mgr.rate(), 4) and sp["per_hour"] > 0


def test_video_socket_keeps_only_the_camera_query():
    assert PX.ws_query({"cam": "1"}) == "?cam=1" and PX.ws_query({"cam": "12"}) == "?cam=12"
    for bad in ({}, {"cam": "123"}, {"cam": "1&x=2"}, {"cam": "-1"}, {"k": "secret"}, None):
        assert PX.ws_query(bad) == ""


def test_new_live_routes_pass_the_proxy_allowlist():
    for p in ("instruct/preview", "rules/level", "rules/pause", "faces/alias", "cameras", "cameras/name", "alerts/a1/ack"):
        assert PX.allowed_path(p) == "/api/" + p, p


# ------------------------------------------------------------------------------------------------ the mock mirrors all of it
@pytest.fixture
def mock():
    import dash_mock_server as M
    world = M.World()
    world.set_cams(3)
    with TestClient(M.create_app(world=world)) as c:
        yield c, world


def test_mock_preview_has_the_live_shape_and_applies_nothing(mock):
    c, world = mock
    wl, _clk, _ev = make_loop()
    real = app_for(wl).post("/api/instruct/preview", json={"text": "tell me when someone falls"}).json()
    got = c.post("/api/instruct/preview", json={"text": "tell me when someone falls between 11 PM and 6 AM", "tz_offset_min": 0})
    j = got.json()
    assert got.status_code == 200 and set(j) == set(real) and set(j["rules"][0]) == set(real["rules"][0])
    assert j["rules"][0]["level"] == "urgent" and j["rules"][0]["conditions"]["hours"] == [[1380, 360]] and j["time_notes"]
    assert not any(r["label"] == "falls" for r in world.rules)
    assert c.post("/api/instruct/preview", json={"text": "stop watching flying"}).status_code == 400
    assert c.post("/api/instruct/preview", json={"text": "did P1 drink water today?"}).json()["mode"] == "question"


def test_mock_level_pause_ack_consent_quiet_and_rate(mock):
    c, world = mock
    assert c.post("/api/rules/level", json={"label": "uses a phone", "level": "urgent"}).json()["level"] == "urgent"
    w = {x["label"]: x for x in c.get("/api/state").json()["watch"]}
    assert w["uses a phone"]["level"] == "urgent" and w["opens the door"]["level"] == "notice"
    r = c.post("/api/rules/pause", json={"label": "uses a phone", "until": "tomorrow", "tz_offset_min": 0}).json()
    assert r["paused_until"] > time.time()
    assert c.get("/api/state").json()["watch"][2]["paused_until"] == r["paused_until"]
    assert c.post("/api/rules/pause", json={"label": "uses a phone", "minutes": 0}).json()["paused_until"] is None
    aid = next(iter(world.alerts))
    assert c.post(f"/api/alerts/{aid}/ack", json={"by": "Anna"}).json() == {"acked": aid, "by": "Anna"}
    assert c.post(f"/api/alerts/{aid}/ack", json={"by": ""}).status_code == 400
    assert next(e for _s, e in world.events if e["type"] == "alert_ack")["by"] == "Anna"
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom"}).status_code == 400
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": {"by": "guardian", "date": "2026-12-02"}}).status_code == 200
    assert c.get("/api/state").json()["faces"]["people_named"] == [{"name": "Mom", "label": "P1", "consent": {"by": "guardian",
                                                                                                             "date": "2026-12-02"}}]
    assert c.post("/api/notify/settings", json={"quiet": [[1320, 420]], "quiet_tz_offset_min": -60}).json()["settings"]["quiet"] == [[1320, 420]]
    assert c.post("/api/notify/settings", json={"quiet": [[0, 0]]}).status_code == 400
    c.post("/api/c/login", json={"key": "mock-key"})
    assert c.get("/api/c/status").json()["spend"]["per_hour"] > 0


def test_mock_cameras_and_the_cam_query(mock):
    c, world = mock
    cams = c.get("/api/cameras").json()
    assert cams["max"] == 4 and [x["slot"] for x in cams["cameras"]] == [0, 1, 2] and cams["cameras"][1]["name"] == "Kitchen"
    assert set(cams["cameras"][0]) == {"slot", "name", "device", "connected", "paused", "paused_until", "offline_since", "last_frame_age_s", "n_rules"}
    s1 = c.get("/api/state?cam=1").json()
    assert s1["cam"] == 1 and [w["label"] for w in s1["watch"]] == ["someone falls"] and s1["watch"][0]["level"] == "urgent"
    assert c.get("/api/state?cam=7").status_code == 404
    assert c.get("/api/frame.jpg?cam=2").content[:2] == b"\xff\xd8"
    assert c.get("/api/frame.jpg?cam=2").content != c.get("/api/frame.jpg").content
    c.post("/api/instruct?cam=1", json={"text": "tell me when someone waves"})
    assert [w["label"] for w in c.get("/api/state?cam=1").json()["watch"]] == ["someone falls", "waves"]
    assert "waves" not in [r["label"] for r in world.rules]
    assert c.post("/api/rules/remove?cam=1", json={"label": "waves"}).status_code == 200
    assert c.post("/api/cameras/name", json={"cam": 0, "name": "Dad's room"}).json() == {"cam": 0, "name": "Dad's room"}
    assert c.get("/api/state").json()["camera_names"]["0"] == "Dad's room"
    assert c.post("/api/cameras/name", json={"cam": 3, "name": "x"}).status_code == 404
    with c.websocket_connect("/ws/video?cam=2") as ws:
        msg = ws.receive_bytes()
        assert m_parse(msg)["type"] == "frame"      # slot 2 has a relay of its own


def m_parse(buf: bytes) -> dict:
    n = int.from_bytes(buf[:4], "big")
    return json.loads(buf[4:4 + n])


