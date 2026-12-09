"""Audit R4 item 9 (docs/UI_REDESIGN.md section 14): POST /api/cameras/pause pauses every rule of one camera slot through the per-rule
pause path, GET /api/cameras shows it (paused, paused_until) and since when a slot is offline (offline_since)."""
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
from test_cameras_t207 import hello
from test_live_server import KEY, drain_until
from test_multicam_live import H, systems, two, wait_for  # noqa: F401 - the fixture

from secondlook.watch import health as HEALTH
from secondlook.watch import live_server as L


def test_pause_watching_pauses_every_rule_of_the_slot_only(two):  # noqa: F811
    sy, c, _live = two
    r = c.post("/api/cameras/pause", json={"cam": 1, "minutes": 60}, headers=H)
    assert r.status_code == 200
    j = r.json()
    assert j["cam"] == 1 and j["labels"] == ["waving"] and j["paused_until"] > time.time() + 3500
    assert sy[1].loop.paused == {"waving": j["paused_until"]} and not hasattr(sy[0].loop, "paused")      # slot 0 untouched
    cams = c.get("/api/cameras", headers=H).json()["cameras"]
    assert cams[1]["paused"] is True and cams[1]["paused_until"] == j["paused_until"]
    assert cams[0]["paused"] is False and cams[0]["paused_until"] is None
    back = c.post("/api/cameras/pause", json={"cam": 1, "minutes": 0}, headers=H).json()
    assert back["paused_until"] is None and sy[1].loop.paused == {"waving": 0.0}
    assert c.get("/api/cameras", headers=H).json()["cameras"][1]["paused"] is False


def test_pause_watching_checks_its_input(two):  # noqa: F811
    _sy, c, _live = two
    for body, code in (({"cam": 2, "minutes": 60}, 404), ({"cam": "x", "minutes": 60}, 404), ({"cam": True, "minutes": 60}, 404),
                       ({"cam": 0, "minutes": -1}, 400), ({"cam": 0, "minutes": 1441}, 400), ({"cam": 0, "minutes": "60"}, 400),
                       ({"cam": 0, "minutes": True}, 400), ({"cam": 0}, 400)):
        assert c.post("/api/cameras/pause", json=body, headers=H).status_code == code, body
    assert c.post("/api/cameras/pause", json={"cam": 0, "minutes": 60}).status_code == 401      # the key is needed


def test_offline_since_after_the_page_leaves_and_when_frames_stop(two):  # noqa: F811
    _sy, c, live = two
    assert [x["offline_since"] for x in c.get("/api/cameras", headers=H).json()["cameras"]] == [None, None]      # never connected
    with c.websocket_connect("/ws/cam", headers=H) as a:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        assert c.get("/api/cameras", headers=H).json()["cameras"][0]["offline_since"] is None      # connected, no no_frames state
        h0 = live.slots[0].health
        h0.snapshot = lambda now: {"state": HEALTH.NO_FRAMES, "since_s": 120.0, "dark_ok": False, "detail": {}}
        got = c.get("/api/cameras", headers=H).json()["cameras"][0]["offline_since"]
        assert got is not None and abs(got - (time.time() - 120)) < 5      # frames stopped two minutes ago
        del h0.snapshot
    t_left = time.time()
    assert wait_for(lambda: live.slots[0].left_at is not None)
    got = c.get("/api/cameras", headers=H).json()["cameras"][0]["offline_since"]
    assert got is not None and abs(got - t_left) < 5


def test_one_camera_service_pauses_slot_zero():
    sy = systems(1)
    with TestClient(L.create_live_app(sy[0], KEY, systems=sy)) as c:
        assert c.post("/api/cameras/pause", json={"cam": 0, "minutes": 30}, headers=H).json()["labels"] == ["waving"]
        assert c.get("/api/cameras", headers=H).json()["cameras"][0]["paused"] is True


def test_activity_is_the_newest_of_every_camera(two):  # noqa: F811
    """R2 M4: idle sleep reads /api/state's activity; a person or motion on any camera slot keeps the service awake."""
    sy, c, live = two
    assert c.get("/api/state", headers=H).json()["activity"] == {"last_person_wall": None, "last_motion_wall": None}
    live.slots[1].health.last_motion_wall = 1_800_000_000.0
    sy[1].loop.tracks = SimpleNamespace(last_person_wall=1_800_000_100.0, latest=dict)
    live.slots[0].health.last_motion_wall = 1_700_000_000.0
    want = {"last_person_wall": 1_800_000_100.0, "last_motion_wall": 1_800_000_000.0}
    assert live.activity() == want
    assert c.get("/api/state?cam=1", headers=H).json()["activity"] == want
    # slot 0's state (a snapshot made once a second), every slot's activity
    assert wait_for(lambda: c.get("/api/state", headers=H).json()["activity"] == want, timeout=5.0)
