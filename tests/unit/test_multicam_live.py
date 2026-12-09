"""Multi-camera, steps 6-7 (docs/MULTICAM_DESIGN.md): camera slots in the live server, with two or more fake systems (CPU)."""
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_cameras_t207 import USE, hello
from test_live_server import KEY, FakeLoop, drain_until, frame_bytes, make_system

from secondlook.watch import live_server as L

H = {"X-LV-Key": KEY}


class CamLoop(FakeLoop):
    """test_live_server's loop with a reset counter and a direct rule removal."""

    def __init__(self) -> None:
        super().__init__()
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def remove_rule(self, label: str) -> bool:
        n = len(self.items)
        self.items = [w for w in self.items if w.label != label]
        return len(self.items) < n

    def set_level(self, label: str, level: str) -> bool:
        self.levels = {**getattr(self, "levels", {}), label: level}
        return any(w.label == label for w in self.items)

    def set_pause(self, label: str, until) -> bool:
        self.paused = {**getattr(self, "paused", {}), label: until}
        return any(w.label == label for w in self.items)


def cam_system(key: str = ""):
    s = make_system()
    s.loop = CamLoop()
    s.cam_key = key
    return s


def systems(n: int) -> list:
    return [cam_system("" if k == 0 else f"cam{k}") for k in range(n)]


def wait_for(pred, timeout: float = 3.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


@pytest.fixture
def two():
    sy = systems(2)
    app = L.create_live_app(sy[0], KEY, systems=sy)
    with TestClient(app) as client:
        yield sy, client, app.state.live


def received(s) -> int:
    return s.ingest.src.stats()["received"]


def test_slots_follow_the_systems_and_slot_zero_keeps_the_aliases(two):
    sy, _c, live = two
    assert [s.cam_key for s in live.slots] == ["", "cam1"] and live.multi
    s0 = live.slots[0]
    assert live.system is sy[0] and live.src is s0.src and live.video is s0.video and live.labels is s0.labels
    assert live.overlay is s0.overlay and live.board is s0.board and live.health is s0.health
    assert live.slots[1].labels is not s0.labels and live.slots[1].video is not s0.video
    assert sy[1].loop.labels is live.slots[1].labels and sy[1].loop.zone_key == "cam1" and sy[0].loop.zone_key == ""


def test_system_cameras_list_makes_the_slots():
    sy = systems(3)
    sy[0].cameras = sy
    live = L.create_live_app(sy[0], KEY).state.live
    assert len(live.slots) == 3 and [s.index for s in live.slots] == [0, 1, 2]
    one = L.create_live_app(cam_system(), KEY).state.live
    assert len(one.slots) == 1 and not one.multi


def test_frames_go_to_the_camera_of_their_slot(two):
    sy, c, live = two
    with c.websocket_connect("/ws/cam", headers=H) as a, c.websocket_connect("/ws/cam", headers=H) as b:
        hello(a, "laptop", "cam-a")
        assert drain_until(a, lambda m: m["type"] == "active")["slot"] == 0
        hello(b, "phone", "cam-b")
        got = drain_until(b, lambda m: m["type"] == "active")
        assert got["slot"] == 1 and got["name"] == ""      # not named yet (camera_names.py)
        a.send_bytes(frame_bytes(0, 100.0))
        b.send_bytes(frame_bytes(0, 100.0))
        b.send_bytes(frame_bytes(1, 200.0))
        drain_until(b, lambda m: m["type"] == "status")
        assert wait_for(lambda: received(sy[0]) == 1 and received(sy[1]) == 2)
        assert live.slots[0].src.device == "laptop" and live.slots[1].src.device == "phone"
        assert [c_["slot"] for c_ in live.cameras()] == [0, 1] and all(c_["active"] for c_ in live.cameras())
        a.send_text(json.dumps({"type": "ping", "t_ms": 5.0}))      # the clock offset is per slot
        assert drain_until(a, lambda m: m["type"] == "pong")["t_ms"] == 5.0
        b.send_text(json.dumps({"type": "ping", "t_ms": 6.0, "rtt_ms": 42.0}))      # camera B's ping: its slot's source only
        assert drain_until(b, lambda m: m["type"] == "pong")["t_ms"] == 6.0
        assert live.slots[1].src.rtt_ms == 42.0 and not live.slots[0].src.rtt_ms


def test_each_slot_resets_its_own_loop(two):
    sy, c, live = two
    with c.websocket_connect("/ws/cam", headers=H) as a, c.websocket_connect("/ws/cam", headers=H) as b:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        hello(b, "phone", "cam-b")
        drain_until(b, lambda m: m["type"] == "active")
        assert wait_for(lambda: sy[0].loop.resets == 1 and sy[1].loop.resets == 1)      # each camera's first activation
        b.send_text(json.dumps({"type": "lens"}))      # another lens on camera B: only its loop
        assert wait_for(lambda: sy[1].loop.resets == 2)
        time.sleep(0.1)
        assert sy[0].loop.resets == 1 and live.slots[0].resetting == 0


def test_a_camera_that_reconnects_keeps_its_slot_and_its_loop(two):
    sy, c, live = two
    with c.websocket_connect("/ws/cam", headers=H) as a:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        with c.websocket_connect("/ws/cam", headers=H) as b:
            hello(b, "phone", "cam-b")
            drain_until(b, lambda m: m["type"] == "active")
            assert wait_for(lambda: sy[1].loop.resets == 1)
        assert wait_for(lambda: live.slots[1].active is None and live.slots[1].left_at is not None)
        with c.websocket_connect("/ws/cam", headers=H) as b2:
            hello(b2, "phone", "cam-b")
            assert drain_until(b2, lambda m: m["type"] == "active")["slot"] == 1
            time.sleep(0.1)
            assert sy[1].loop.resets == 1 and sy[0].loop.resets == 1      # the same camera back: no reset
            assert live.slots[1].cam_id == "cam-b" and live.slots[1].left_at is None


def test_an_extra_camera_stands_by_until_a_slot_is_free(two):
    sy, c, live = two
    with c.websocket_connect("/ws/cam", headers=H) as a, c.websocket_connect("/ws/cam", headers=H) as x:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        with c.websocket_connect("/ws/cam", headers=H) as b:
            hello(b, "phone", "cam-b")
            drain_until(b, lambda m: m["type"] == "active")
            hello(x, "tablet", "cam-x")
            drain_until(x, lambda m: m["type"] == "standby")
            x.send_bytes(frame_bytes(0, 100.0))      # a page without a slot: its frames are dropped
            drain_until(x, lambda m: m["type"] == "standby")
            assert received(sy[0]) == 0 and received(sy[1]) == 0
            assert [c_["slot"] for c_ in live.cameras()] == [0, None, 1]
        assert wait_for(lambda: live.slots[1].left_at is not None)
        x.send_text(USE)      # slot 1 is held for camera B (RECLAIM_S): the tap does not take it
        x.send_text(json.dumps({"type": "ping", "t_ms": 1.0}))
        drain_until(x, lambda m: m["type"] == "pong")
        assert live.slots[1].active is None and live.slots[1].cam_id == "cam-b"
        live.slots[1].left_at -= L.RECLAIM_S + 1      # the hold is over: the slot goes to camera X, its loop reset
        x.send_text(USE)
        assert drain_until(x, lambda m: m["type"] == "active")["slot"] == 1
        assert live.slots[1].cam_id == "cam-x" and wait_for(lambda: sy[1].loop.resets == 2)
        x.send_bytes(frame_bytes(1, 300.0))
        assert wait_for(lambda: received(sy[1]) == 1)


def test_events_carry_their_camera_and_alerts_go_to_its_page(two):
    sy, c, live = two
    with c.websocket_connect("/ws/events", headers=H) as dash, c.websocket_connect("/ws/cam", headers=H) as a, \
            c.websocket_connect("/ws/cam", headers=H) as b:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        hello(b, "phone", "cam-b")
        drain_until(b, lambda m: m["type"] == "active")
        sy[1].hub({"type": "alert", "t": 3.0, "label": "waving", "p_yes": 0.9, "id": "x1"})
        ev = drain_until(dash, lambda m: m["type"] == "event" and m["event"].get("type") == "alert", limit=40)["event"]
        assert ev["cam"] == 1 and ev["id"] == "x1"
        got = drain_until(b, lambda m: m["type"] == "alert", limit=40)
        assert got["id"] == "x1" and got["cam"] == 1 and got["speak"] is True
        assert live.alert_of_label[(1, "waving")] == "x1" and "waving" not in live.alert_of_label
        sy[0].hub({"type": "alert", "t": 4.0, "label": "waving", "p_yes": 0.9, "id": "x0"})
        assert drain_until(a, lambda m: m["type"] == "alert", limit=40)["cam"] == 0
        assert live.alert_of_label["waving"] == "x0"


def test_one_camera_messages_have_no_cam_field():
    s = cam_system()
    app = L.create_live_app(s, KEY)
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers=H) as dash, c.websocket_connect("/ws/cam", headers=H) as a:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        s.hub({"type": "alert", "t": 3.0, "label": "waving", "p_yes": 0.9, "id": "y1"})
        ev = drain_until(dash, lambda m: m["type"] == "event" and m["event"].get("type") == "alert", limit=40)["event"]
        assert "cam" not in ev and "slot" not in app.state.live.cameras()[0]


def test_the_registry_table_maps_ids_to_slots_and_holds_a_left_slot(tmp_path):
    now = [100.0]
    sy = systems(2)
    slots = [L.CamSlot(k, s, s.cam_key) for k, s in enumerate(sy)]
    path = tmp_path / L.CAM_SLOTS_FILE
    writes = []
    reg = L.CameraRegistry(slots, path, on_write=lambda: writes.append(1), clock=lambda: now[0])
    free = lambda s: False
    assert reg.slot_for("a", free) is slots[0] and reg.slot_for("b", lambda s: s is slots[0]) is slots[1]
    assert reg.slot_for("a", free) is slots[0]      # a known id: its slot
    reg.flush()
    assert json.loads(path.read_text())["slots"] == [{"cam_id": "a"}, {"cam_id": "b"}]
    slots[1].left_at = now[0]
    assert reg.slot_for("c", lambda s: s is slots[0]) is None      # slot 1 is held for b
    now[0] += L.RECLAIM_S + 1
    assert reg.slot_for("c", lambda s: s is slots[0]) is slots[1] and slots[1].cam_id == "c"
    reg.flush()
    t = [500.0]
    again = L.CameraRegistry([L.CamSlot(k, s, s.cam_key) for k, s in enumerate(systems(2))], path, clock=lambda: t[0])
    assert [s.cam_id for s in again.slots] == ["a", "c"] and 2 <= len(writes) <= 3      # the writer thread may merge two writes
    assert again.slot_for("z", free) is None      # a restart: every recorded slot is held for its camera RECLAIM_S
    assert again.slot_for("c", free) is again.slots[1]      # its own camera gets it at once
    t[0] += L.RECLAIM_S + 1
    assert again.slot_for("z", lambda s: s is again.slots[1]) is again.slots[0] and again.slots[0].cam_id == "z"
    for s in slots + again.slots:
        s.labels.stop()


def _reg(n=2, **kw):
    slots = [L.CamSlot(k, s, s.cam_key) for k, s in enumerate(systems(n))]
    changed = []
    return slots, L.CameraRegistry(slots, on_change=changed.append, **kw), changed


def test_a_known_id_whose_slot_is_busy_gets_a_free_slot_and_its_record_moves():
    slots, reg, changed = _reg()
    slots[0].cam_id = "a"
    got = reg.slot_for("a", lambda s: s is slots[0])      # another page is in camera a's slot
    assert got is slots[1] and [s.cam_id for s in slots] == [None, "a"] and changed == []
    for s in slots:
        s.labels.stop()


def test_a_new_id_prefers_a_slot_that_records_no_camera():
    slots, reg, changed = _reg(3)
    slots[0].cam_id, slots[1].cam_id = "x", "y"      # recorded, not held (their pages left long ago)
    assert reg.slot_for("n", lambda s: False) is slots[2] and changed == []
    assert reg.slot_for("m", lambda s: s is slots[2]) is slots[0] and changed == [slots[0]]      # only recorded ones left: it changes camera
    assert [s.cam_id for s in slots] == ["m", "y", "n"]
    for s in slots:
        s.labels.stop()


def test_a_page_without_an_id_clears_the_record_of_the_slot_it_takes():
    slots, reg, changed = _reg()
    slots[0].cam_id = "x"
    assert reg.slot_for(None, lambda s: s is slots[1]) is slots[0]
    assert slots[0].cam_id is None and changed == [slots[0]]
    assert reg.slot_for("x", lambda s: s is slots[1]) is slots[0] and changed == [slots[0]]      # a slot that records nobody: no change
    for s in slots:
        s.labels.stop()


def test_the_table_is_written_off_the_calling_thread(tmp_path):
    import threading
    gate = threading.Event()
    seen = []

    def commit():
        seen.append(threading.current_thread().name)
        gate.wait(2.0)
    slots = [L.CamSlot(k, s, s.cam_key) for k, s in enumerate(systems(2))]
    reg = L.CameraRegistry(slots, tmp_path / L.CAM_SLOTS_FILE, on_write=commit)
    t0 = time.monotonic()
    assert reg.slot_for("a", lambda s: False) is slots[0]
    assert time.monotonic() - t0 < 1.0      # the Volume commit blocks the writer thread, not the caller (the event loop)
    gate.set()
    reg.flush()
    assert seen == ["cam-slots"]
    for s in slots:
        s.labels.stop()


# ---------------------------------------------------------------- step 7: ?cam= on the routes, /api/cameras
def test_cam_query_routes_instructions_rules_state_and_frames(two):
    sy, c, _live = two
    assert c.post("/api/instruct?cam=1", json={"text": "watch the door"}, headers=H).status_code == 200
    assert sy[1].loop.submitted == ["watch the door"] and sy[0].loop.submitted == []
    assert c.post("/api/instruct", json={"text": "watch the window"}, headers=H).status_code == 200
    assert sy[0].loop.submitted == ["watch the window"]
    assert c.post("/api/instruct?cam=2", json={"text": "x"}, headers=H).status_code == 404
    assert c.post("/api/instruct?cam=abc", json={"text": "x"}, headers=H).status_code == 404
    st1 = c.get("/api/state?cam=1", headers=H).json()
    assert st1["cam"] == 1 and st1["cam_name"] == "" and [s["slot"] for s in st1["slots"]] == [0, 1]
    assert c.get("/api/state", headers=H).json()["cam"] == 0 and c.get("/api/state?cam=7", headers=H).status_code == 404
    sy[1].hub({"type": "instruction", "t": 1.0, "labels": ["waving"]})
    assert all(e.get("cam") == 1 for e in c.get("/api/state?cam=1", headers=H).json()["events"])
    assert c.post("/api/rules/level?cam=1", json={"label": "waving", "level": "urgent"}, headers=H).status_code == 200
    assert c.post("/api/rules/pause?cam=1", json={"label": "waving", "minutes": 10}, headers=H).status_code == 200
    assert sy[1].loop.levels == {"waving": "urgent"} and "waving" in sy[1].loop.paused and not hasattr(sy[0].loop, "levels")
    assert c.post("/api/rules/remove?cam=1", json={"label": "waving"}, headers=H).json() == {"removed": "waving"}
    assert sy[1].loop.items == [] and len(sy[0].loop.items) == 1
    assert c.post("/api/focus/select?cam=1", json={"x": 1, "y": 1}, headers=H).status_code == 400      # no tracker: focus is off
    assert c.post("/api/focus/select?cam=5", json={"x": 1, "y": 1}, headers=H).status_code == 404
    sy[1].buffer.add(2.0, b"\xff\xd8cam1")
    got = c.get("/api/frame.jpg?cam=1", headers=H)
    assert got.status_code == 200 and got.content == b"\xff\xd8cam1"
    assert c.get("/api/frame.jpg", headers=H).status_code == 404      # camera 0 has no frame yet
    assert c.get("/api/frame.jpg?cam=1&after=2.0", headers=H).status_code == 204      # nothing newer on camera 1


def test_zones_are_kept_per_camera(two):
    sy, c, _live = two
    z = {"zones": [{"name": "door", "kind": "zone", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]}
    got = c.post("/api/zones?cam=1", json=z, headers=H)
    assert got.status_code == 200 and got.json()["camera"] == "cam1"
    assert [x["name"] for x in c.get("/api/zones?cam=1", headers=H).json()["zones"]] == ["door"]
    assert c.get("/api/zones", headers=H).json() == {"camera": "", "zones": []}
    assert [x.name for x in sy[1].ingest.masks()] == ["door"] and sy[0].ingest.masks() == []
    assert c.get("/api/zones?cam=3", headers=H).status_code == 404


def test_cameras_list_and_rename(two):
    sy, c, live = two
    got = c.get("/api/cameras", headers=H).json()
    assert got["max"] == 2 and [(x["slot"], x["name"], x["connected"]) for x in got["cameras"]] == [(0, "", False), (1, "", False)]
    assert set(got["cameras"][0]) == {"slot", "name", "device", "connected", "paused", "paused_until", "offline_since", "last_frame_age_s", "n_rules"}
    seen = []
    sy[1].hub.subscribe(seen.append)
    r = c.post("/api/cameras/name", json={"cam": 1, "name": "  Front   door "}, headers=H)
    assert r.json() == {"cam": 1, "name": "Front door"} and live.slot_name(live.slots[1]) == "Front door"
    assert any(e["type"] == "camera_named" and e["name"] == "Front door" for e in seen)
    assert c.get("/api/cameras", headers=H).json()["cameras"][1]["name"] == "Front door"
    assert c.get("/api/state?cam=1", headers=H).json()["camera_names"] == {"1": "Front door"}
    assert c.post("/api/cameras/name", json={"cam": 4, "name": "x"}, headers=H).status_code == 404
    assert c.post("/api/cameras/name", json={"cam": 1, "name": "x" * 41}, headers=H).status_code == 400
    assert c.post("/api/cameras/name", json={"cam": 1, "name": ""}, headers=H).json()["name"] == ""      # "" removes the name
    with c.websocket_connect("/ws/cam", headers=H) as a:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        cams = c.get("/api/cameras", headers=H).json()["cameras"]
        assert cams[0]["connected"] and cams[0]["device"] == "laptop" and cams[0]["n_rules"] == 1 and cams[0]["paused"] is False


def test_rename_with_one_camera_and_its_history_session(tmp_path):
    from secondlook.watch.history import HistoryStore
    h = HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600, key=b"k" * 32)
    try:
        app = L.create_live_app(cam_system(), KEY, history=h)
        with TestClient(app) as c:
            assert c.get("/api/cameras", headers=H).json()["max"] == 1
            assert c.post("/api/cameras/name", json={"cam": 0, "name": "Kitchen"}, headers=H).status_code == 200
            assert c.post("/api/cameras/name", json={"cam": 1, "name": "x"}, headers=H).status_code == 404
            assert c.get("/api/state?cam=1", headers=H).status_code == 404
            assert c.get("/api/cameras", headers=H).json()["cameras"] == [
                {"slot": 0, "name": "Kitchen", "device": None, "connected": False, "paused": False, "paused_until": None, "offline_since": None,
                 "last_frame_age_s": None, "n_rules": 1}]
        h.flush()
        d = h.session(h.session_id)
        assert d["camera"] is None and d["camera_name"] == "Kitchen"      # the primary camera's session, renamed
    finally:
        h.close()


def test_video_of_a_slot(two):
    _sy, c, live = two
    with c.websocket_connect("/ws/video?cam=1", headers=H) as video, c.websocket_connect("/ws/cam", headers=H) as a, \
            c.websocket_connect("/ws/cam", headers=H) as b:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        hello(b, "phone", "cam-b")
        drain_until(b, lambda m: m["type"] == "active")
        a.send_bytes(frame_bytes(0, 100.0))
        b.send_bytes(frame_bytes(7, 100.0))
        m = video.receive_bytes()
        n = int.from_bytes(m[:4], "big")
        assert json.loads(m[4:4 + n])["seq"] == 7      # camera B's frame, not camera A's
        assert len(live.slots[1].video.viewers) == 1 and len(live.slots[0].video.viewers) == 0
    with c.websocket_connect("/ws/video?cam=9", headers=H) as bad:
        m = bad.receive()
        assert m["type"] == "websocket.close" and m["code"] == L.CLOSE_NO_SLOT


@pytest.mark.parametrize("n", [3, 4])
def test_n_cameras_each_get_a_slot_and_their_own_instructions(n):
    sy = systems(n)
    app = L.create_live_app(sy[0], KEY, systems=sy)
    with TestClient(app) as c:
        socks = [c.websocket_connect("/ws/cam", headers=H) for _ in range(n)]
        try:
            for k, ws in enumerate(socks):
                ws.__enter__()
                hello(ws, f"dev{k}", f"cam-{k}")
                assert drain_until(ws, lambda m: m["type"] == "active")["slot"] == k
            for k, ws in enumerate(socks):
                ws.send_bytes(frame_bytes(0, 100.0 + k))
            assert wait_for(lambda: all(received(s) == 1 for s in sy))
            for k in range(n):
                assert c.post(f"/api/instruct?cam={k}", json={"text": f"watch thing {k}"}, headers=H).status_code == 200
            assert [s.loop.submitted for s in sy] == [[f"watch thing {k}"] for k in range(n)]
            assert [x["connected"] for x in c.get("/api/cameras", headers=H).json()["cameras"]] == [True] * n
        finally:
            for ws in socks:
                ws.__exit__(None, None, None)


# ---------------------------------------------------------------- slot ownership (frames before the hello, a slot that changes camera)
def test_a_page_whose_frame_came_before_its_hello_moves_to_its_recorded_slot(two):
    sy, c, live = two
    live.registry.slots[1].cam_id = "cam-b"      # camera B had slot 1 (not held: its hold is over)
    with c.websocket_connect("/ws/cam", headers=H) as b:
        b.send_bytes(frame_bytes(0, 100.0))      # no hello yet: the first free slot that records nobody (slot 0)
        drain_until(b, lambda m: m["type"] == "active")
        assert live.slots[0].active is not None
        hello(b, "phone", "cam-b")
        got = drain_until(b, lambda m: m["type"] == "active" and m.get("slot") == 1)
        assert live.slots[1].active == got["id"] and live.slots[0].active is None
        assert [s.cam_id for s in live.slots] == [None, "cam-b"]
        b.send_bytes(frame_bytes(1, 200.0))
        assert wait_for(lambda: received(sy[1]) == 1)


def test_a_page_whose_frame_came_before_its_hello_records_its_id_on_its_slot(two):
    _sy, c, live = two
    with c.websocket_connect("/ws/cam", headers=H) as a:
        a.send_bytes(frame_bytes(0, 100.0))
        drain_until(a, lambda m: m["type"] == "active")
        hello(a, "laptop", "cam-q")      # an id no slot records: its slot records it (cam_slots.json)
        a.send_text(json.dumps({"type": "ping", "t_ms": 1.0}))
        drain_until(a, lambda m: m["type"] == "pong")
        assert [s.cam_id for s in live.slots] == ["cam-q", None] and live.slots[0].active is not None


def test_a_slot_given_to_another_camera_loses_the_old_cameras_rules_zones_and_name(two):
    sy, c, live = two
    z = {"zones": [{"name": "door", "kind": "zone", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]}
    assert c.post("/api/zones?cam=1", json=z, headers=H).status_code == 200
    assert c.post("/api/cameras/name", json={"cam": 1, "name": "Porch"}, headers=H).status_code == 200
    assert len(sy[1].loop.items) == 1
    live.registry.slots[1].cam_id = "cam-old"      # slot 1 was camera "cam-old"'s (its hold is over)
    with c.websocket_connect("/ws/cam", headers=H) as a, c.websocket_connect("/ws/cam", headers=H) as n:
        hello(a, "laptop", "cam-a")
        drain_until(a, lambda m: m["type"] == "active")
        hello(n, "phone", "cam-new")      # the only free slot is slot 1: it changes camera
        assert drain_until(n, lambda m: m["type"] == "active")["slot"] == 1
        assert wait_for(lambda: sy[1].loop.items == [] and live.slots[1].resetting == 0)
        assert live.zones.get("cam1") == [] and live.slot_name(live.slots[1]) == ""
        assert len(sy[0].loop.items) == 1      # the other camera keeps its rule


def test_a_restart_holds_the_recorded_slots_and_restores_the_camera_names(tmp_path):
    from secondlook.watch import camera_names as CN
    from secondlook.watch.history import HistoryStore
    root = tmp_path / "hist"
    h = HistoryStore(root, stats_every_s=3600, commit_every_s=3600, key=b"k" * 32)
    (root / L.CAM_SLOTS_FILE).write_text(json.dumps({"slots": [{"cam_id": "cam-a"}, {"cam_id": "cam-b"}]}))
    (root / CN.FILE).write_text(json.dumps({"1": "Porch"}))
    sy = systems(2)
    cs = h.camera_session("cam1", "Camera 2")
    try:
        app = L.create_live_app(sy[0], KEY, history=h, systems=sy)
        with TestClient(app) as c:
            live = app.state.live
            assert all(s.left_at is not None for s in live.slots)      # held for their cameras
            with c.websocket_connect("/ws/cam", headers=H) as x:
                hello(x, "tablet", "cam-x")
                drain_until(x, lambda m: m["type"] == "standby")      # no slot for a camera the table does not know yet
                with c.websocket_connect("/ws/cam", headers=H) as b:
                    hello(b, "phone", "cam-b")
                    assert drain_until(b, lambda m: m["type"] == "active")["slot"] == 1
                    assert cs.camera is not None and cs.camera()["device"] == "phone"      # the session's stats source
                    assert h.camera is not None and h.camera()["device"] is None
        h.flush()
        assert cs.camera_name == "Porch" and h.session(cs.session_id)["camera_name"] == "Porch"
    finally:
        h.close()


def test_names_are_bound_on_the_primary_camera_only():
    hits = [{"name": "Mom", "pid": "p1", "label": "P1", "person_ids": ["P1@s"]}]
    faces = SimpleNamespace(named_in=lambda text: hits if "Mom" in text else [], retention=None, counts=dict, people={},
                            store=None, aliases=dict)
    sy = systems(2)
    app = L.create_live_app(sy[0], KEY, systems=sy, embedder=SimpleNamespace(embed=lambda crops: None), faces=faces)
    seen = []
    sy[1].hub.subscribe(seen.append)
    with TestClient(app) as c:
        assert c.post("/api/instruct?cam=1", json={"text": "watch Mom for falls"}, headers=H).status_code == 200
        assert sy[1].loop.submitted == []
        assert [e["error"] for e in seen if e["type"] == "plan_error"] == [L.NAMES_PRIMARY_ONLY]
        seen0 = []
        sy[0].hub.subscribe(seen0.append)
        assert c.post("/api/instruct", json={"text": "watch Mom for falls"}, headers=H).status_code == 200
        err0 = [e for e in seen0 if e["type"] == "plan_error"]      # the primary camera: the name is its live label (P1, not in view here)
        assert len(err0) == 1 and "P1" in err0[0]["error"] and err0[0]["text"] == "watch P1 for falls"
        assert c.post("/api/instruct?cam=1", json={"text": "watch the door"}, headers=H).status_code == 200
        assert sy[1].loop.submitted == ["watch the door"]


def test_ratings_and_slot_zero_state_events_carry_their_camera(two):
    sy, c, _live = two
    with c.websocket_connect("/ws/events", headers=H) as dash:
        sy[1].hub({"type": "alert", "t": 3.0, "label": "waving", "p_yes": 0.9, "id": "x1"})
        drain_until(dash, lambda m: m["type"] == "event" and m["event"].get("type") == "alert", limit=40)
        sy[0].hub({"type": "alert_feedback", "id": "x1", "verdict": "false", "rule_id": "r"})      # rated through slot 0's hub
        ev = drain_until(dash, lambda m: m["type"] == "event" and m["event"].get("type") == "alert_feedback", limit=40)["event"]
        assert ev["cam"] == 1
    sy[0].hub({"type": "instruction", "t": 1.0, "labels": ["waving"]})

    def events():
        return c.get("/api/state", headers=H).json()["events"]
    assert wait_for(lambda: any(e.get("type") == "instruction" for e in events()))
    got = {e["type"]: e.get("cam") for e in events()}
    assert got["instruction"] == 0 and got["alert_feedback"] == 1


def test_alert_seen_is_timed_on_the_alerts_camera_clock(two, monkeypatch):
    sy, _c, live = two
    sy[0].loop.t0, sy[1].loop.t0 = 10.0, 500.0
    seen = []
    monkeypatch.setattr(live.latency, "on_seen", lambda msg, t0: seen.append(t0))
    live.alerts["x1"] = {"id": "x1", "cam": 1}
    live.alert_seen({"type": "alert_seen", "id": "x1"})
    live.alert_seen({"type": "alert_seen", "id": "unknown"}, live.slots[1])
    live.alert_seen({"type": "alert_seen", "id": "unknown"})
    assert seen == [500.0, 500.0, 10.0]


def test_the_inline_picture_is_the_alerts_cameras(two):
    sy, _c, live = two
    sy[0].loop.thumbs, sy[1].loop.thumbs = {3.0: "data:cam0"}, {3.0: "data:cam1"}
    assert live.inline_thumb({"t": 3.0, "cam": 1}) == "data:cam1"
    assert live.inline_thumb({"t": 3.0}, live.slots[1]) == "data:cam1"
    assert live.inline_thumb({"t": 3.0}) == "data:cam0" and live.inline_thumb({"t": 3.0, "cam": 9}) == "data:cam0"
    fake = SimpleNamespace(system=SimpleNamespace(loop=SimpleNamespace(thumbs={3.0: "data:one"}), buffer=None))
    assert L.Live.inline_thumb(fake, {"t": 3.0}) == "data:one"      # an object without slots: its own system
