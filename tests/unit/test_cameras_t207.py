"""T207: several camera pages, one active. Server: two cameras connect, switch, standby frames are dropped, the active one
leaves and the other takes over, dashboard commands reach the camera page. JS helpers run in node; the mock shows two cameras."""
import contextlib
import json
import pathlib
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_live_server import KEY, drain_until, frame_bytes, make_system

import dash_mock_server as M
from secondlook.watch import live_server as L

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
CAM = (STATIC / "cam.html").read_text()
DASH_JS = (STATIC / "dash.js").read_text()


@pytest.fixture
def served():
    system = make_system()
    with TestClient(L.create_live_app(system, KEY)) as client:
        yield system, client


USE = json.dumps({"type": "use"})


def hello(ws, device, cam_id=None):
    ws.send_text(json.dumps({"type": "hello", "device": device, **({} if cam_id is None else {"cam_id": cam_id})}))


def cams_of(dash, pred=lambda cams: True):
    return drain_until(dash, lambda m: m["type"] == "cameras" and pred(m["cameras"]), limit=30)["cameras"]


def test_two_cameras_newest_is_active_and_standby_frames_are_dropped(served):
    system, c = served
    src = system.ingest.src
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        a.send_bytes(frame_bytes(0, 100.0))
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            b.send_text(USE)      # T214: a camera that connects stands by while the active one sends; a tap takes over
            drain_until(a, lambda m: m["type"] == "standby")
            cams = cams_of(dash, lambda cs: len(cs) == 2 and cs[1]["device"] == "phone" and cs[1]["active"])
            assert [x["device"] for x in cams] == ["laptop", "phone"] and [x["active"] for x in cams] == [False, True]
            assert set(cams[0]) == {"id", "device", "active", "fps", "last_frame_age_s"}
            b.send_bytes(frame_bytes(0, 10.0))
            assert drain_until(b, lambda m: m["type"] == "status") and src.stats()["received"] == 2
            a.send_bytes(frame_bytes(1, 200.0))      # a standby camera's frame: dropped, and it is told so
            drain_until(a, lambda m: m["type"] == "standby")
            assert src.stats()["received"] == 2 and src.device == "phone"
            # the dashboards' state carries the list too
            st = drain_until(dash, lambda m: m["type"] == "state" and len(m["state"]["cameras"]) == 2)
            assert [x["active"] for x in st["state"]["cameras"]] == [False, True]
            assert len(c.get("/api/state", headers={"X-LV-Key": KEY}).json()["cameras"]) == 2


def test_use_camera_switches_and_a_session_starts_only_when_the_active_camera_changes(served):
    system, c = served
    src = system.ingest.src
    sessions = []
    real = src.new_session
    src.new_session = lambda *a, **k: (sessions.append(1), real(*a, **k))[1]
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            b.send_text(USE)
            cams = cams_of(dash, lambda cs: len(cs) == 2 and cs[1]["active"])
            id_a, id_b = cams[0]["id"], cams[1]["id"]
            assert len(sessions) == 2
            dash.send_text(json.dumps({"type": "use_camera", "id": id_b}))      # already active: nothing changes
            dash.send_text(json.dumps({"type": "use_camera", "id": id_a}))
            cams = cams_of(dash, lambda cs: cs[0]["active"])
            assert [x["active"] for x in cams] == [True, False] and len(sessions) == 3
            assert drain_until(a, lambda m: m["type"] == "active")["id"] == id_a
            drain_until(b, lambda m: m["type"] == "standby")
            a.send_bytes(frame_bytes(0, 5.0))
            drain_until(a, lambda m: m["type"] == "status")
            assert src.stats()["received"] == 1 and src.device == "laptop"
            b.send_bytes(frame_bytes(1, 6.0))
            drain_until(b, lambda m: m["type"] == "standby")
            assert src.stats()["received"] == 1
            # a standby page that is tapped asks to be used
            b.send_text(json.dumps({"type": "use"}))
            assert [x["active"] for x in cams_of(dash, lambda cs: cs[1]["active"])] == [False, True] and len(sessions) == 4


def test_the_active_camera_leaves_and_the_other_takes_over(served):
    system, c = served
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            b.send_text(USE)
            cams_of(dash, lambda cs: len(cs) == 2 and cs[1]["active"])
        cams = cams_of(dash, lambda cs: len(cs) == 1)      # the phone left
        assert cams[0]["device"] == "laptop" and cams[0]["active"]
        drain_until(a, lambda m: m["type"] == "active")
        a.send_bytes(frame_bytes(0, 1.0))
        drain_until(a, lambda m: m["type"] == "status")
        assert system.ingest.src.stats()["received"] == 1
    assert c.app.state.live.cameras() == [] and c.app.state.live.phone is None


def test_a_standby_camera_leaving_changes_nothing(served):
    _system, c = served
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            cams_of(dash, lambda cs: len(cs) == 2)
            dash.send_text(json.dumps({"type": "use_camera", "id": c.app.state.live.cameras()[0]["id"]}))
            cams_of(dash, lambda cs: cs[0]["active"])
        cams = cams_of(dash, lambda cs: len(cs) == 1)
        assert cams[0]["device"] == "laptop" and cams[0]["active"]


def test_commands_are_relayed_to_that_camera_page(served):
    _system, c = served
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            cams = cams_of(dash, lambda cs: len(cs) == 2)
            for cmd in ("next_lens", "stop", "start"):
                dash.send_text(json.dumps({"type": "camera_cmd", "id": cams[0]["id"], "cmd": cmd}))      # to the standby one
                assert drain_until(a, lambda m: m["type"] == "camera_cmd")["cmd"] == cmd
            dash.send_text(json.dumps({"type": "camera_cmd", "id": cams[1]["id"], "cmd": "next_lens"}))
            assert drain_until(b, lambda m: m["type"] == "camera_cmd")["cmd"] == "next_lens"
            # bad ones are answered; nothing reaches a camera
            dash.send_text(json.dumps({"type": "camera_cmd", "id": "nope", "cmd": "stop"}))
            assert drain_until(dash, lambda m: m["type"] == "error")["reason"] == "unknown camera"
            dash.send_text(json.dumps({"type": "camera_cmd", "id": cams[1]["id"], "cmd": "explode"}))
            assert "camera_cmd must be" in drain_until(dash, lambda m: m["type"] == "error")["reason"]
            dash.send_text(json.dumps({"type": "use_camera", "id": 7}))
            assert drain_until(dash, lambda m: m["type"] == "error")["reason"] == "unknown camera"
            dash.send_text("not json")
            assert drain_until(dash, lambda m: m["type"] == "error")["reason"] == "unknown message"


def test_a_camera_page_cannot_command_others(served):
    _system, c = served
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        a.send_text(json.dumps({"type": "use_camera", "id": "x"}))
        assert drain_until(a, lambda m: m["type"] == "error")["reason"].startswith("unknown message type")


def test_too_many_cameras_close_the_oldest_standby_one(served):
    _system, c = served
    live = c.app.state.live
    with contextlib.ExitStack() as stack:
        socks = []
        for i in range(L.MAX_CAMERAS + 1):
            socks.append(stack.enter_context(c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY})))
            hello(socks[-1], f"cam{i}")
        socks[-1].send_text(json.dumps({"type": "ping", "t_ms": 1.0}))
        drain_until(socks[-1], lambda m: m["type"] == "pong")
        cams = live.cameras()
        assert len(cams) == L.MAX_CAMERAS and cams[0]["active"] and cams[0]["device"] == "cam0" and cams[1]["device"] != "cam1"
        with pytest.raises(WebSocketDisconnect) as e:      # T214: the first camera stays active; the oldest standby one (cam1) is closed
            for _ in range(8):
                socks[1].receive_json()
        assert e.value.code == L.CLOSE_REPLACED


# ------------------------------------------------------------------------------------------------ the pages' JS
def block(src: str, start: str, end: str) -> str:
    m = re.search(start + r".*?\n(.*?)" + end, src, re.DOTALL)
    assert m, f"{start} is missing"
    return m.group(1)


def run_js(js: str, expr: str):
    code = ("let s=''; process.stdin.on('data',d=>s+=d).on('end',()=>{const j=JSON.parse(s); "
            "const r=new Function(j.js + '; return (' + j.expr + ');')(); console.log(JSON.stringify(r));});")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js, "expr": expr}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


CAM_JS = block(CAM, "// ==== helpers", "// ==== end helpers")
DASH_HELPERS = block(DASH_JS, "// ==== camera helpers", "// ==== end camera helpers")
DEVICES = [{"kind": "audioinput", "deviceId": "m"}, {"kind": "videoinput", "deviceId": "v1", "label": "Integrated"},
           {"kind": "videoinput", "deviceId": "v2", "label": "USB"}, {"kind": "videoinput", "deviceId": "v3", "label": "IR"}]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_cam_next_video_input_cycles_the_video_inputs():
    d = json.dumps(DEVICES)
    assert [run_js(CAM_JS, f"nextVideoInput({d}, {json.dumps(cur)}).deviceId") for cur in ("v1", "v2", "v3")] == ["v2", "v3", "v1"]
    assert run_js(CAM_JS, f"nextVideoInput({d}, 'unknown').deviceId") == "v1"      # an unknown current lens: the first
    assert run_js(CAM_JS, f"nextVideoInput({json.dumps(DEVICES[:2])}, 'v1')") is None      # one lens only
    assert run_js(CAM_JS, "nextVideoInput([], null)") is None
    assert run_js(CAM_JS, "lensConstraints('v2', 640, 480, false)") == {
        "video": {"deviceId": {"exact": "v2"}, "width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_cam_standby_sentence():
    assert run_js(CAM_JS, "STANDBY_TEXT") == "Standby: another camera is in use. Tap to use this one."
    assert 'id="standby"' in CAM and "{ type: \"use\" }" in CAM and 'm.type === "camera_cmd"' in CAM
    assert "standby ||" in CAM      # no frames are grabbed while on standby


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dash_camera_helpers():
    cams = [{"id": "a", "device": "Chrome on Linux", "active": False, "fps": 0, "last_frame_age_s": 130.0},
            {"id": "b", "device": "Android phone", "active": True, "fps": 5.96, "last_frame_age_s": 0.1},
            {"id": "c", "device": "Chrome on Linux", "active": False, "fps": 0, "last_frame_age_s": None},
            {"id": "d", "device": None, "active": False, "fps": 0, "last_frame_age_s": 12.4}]
    c = json.dumps(cams)
    assert run_js(DASH_HELPERS, f"cameraLabels({c}, (d) => d || '')") == [
        "Chrome on Linux 1", "Android phone", "Chrome on Linux 2", "Camera"]
    assert run_js(DASH_HELPERS, f"{c}.map(cameraMeta)") == [
        "Standby · last frame 2 min ago", "Active · 6.0 fps", "Standby", "Standby · last frame 12 s ago"]
    assert run_js(DASH_HELPERS, "[useCameraMsg('x'), cameraCmdMsg('x', 'next_lens')]") == [
        {"type": "use_camera", "id": "x"}, {"type": "camera_cmd", "id": "x", "cmd": "next_lens"}]


def test_dash_page_has_the_cameras_control():
    html = (STATIC / "dash.html").read_text()
    css = (STATIC / "dash.css").read_text()
    assert 'id="cams-btn"' in html and 'id="cams-pop"' in html and 'id="cams-list"' in html
    assert re.search(r"\.camrow \.btn \{[^}]*min-height: 44px", css) and re.search(r"\.camsbtn \{[^}]*min-height: 44px", css)
    assert "Switch lens" in DASH_JS and '"Use"' in DASH_JS


# ------------------------------------------------------------------------------------------------ the mock
def test_mock_shows_two_cameras_and_switches():
    with TestClient(M.create_app()) as c:
        cams = c.get("/api/state").json()["cameras"]
        assert [x["active"] for x in cams] == [True, False] and cams[0]["device"].startswith("Mozilla/")
        with c.websocket_connect("/ws/events") as ws:
            ws.send_text(json.dumps({"type": "use_camera", "id": "mock-laptop"}))
            got = drain_until(ws, lambda m: m["type"] == "cameras")["cameras"]
            assert [x["active"] for x in got] == [False, True]
            ws.send_text(json.dumps({"type": "camera_cmd", "id": "mock-phone", "cmd": "next_lens"}))
            ws.send_text(json.dumps({"type": "camera_cmd", "id": "zzz", "cmd": "stop"}))
            assert drain_until(ws, lambda m: m["type"] == "error")["reason"] == "unknown camera"
        assert c.get("/api/state").json()["camera"]["device"] == "Chrome on Linux"
