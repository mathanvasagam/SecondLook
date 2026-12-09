"""T155: the live server: message parsing, access key, one phone at a time, events to dashboards and phone, and an
end-to-end run (fake phone -> server -> buffer -> alert to a dashboard and to the phone) with the stub confirmer."""
import asyncio
import json
import socket
import struct
import time
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import fake_phone_ws
from secondlook.watch import live_server as L
from secondlook.watch import web
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, WatchCfg
from secondlook.watch.plan import WatchItem

KEY = "sesame"


def jpeg(i: int = 0, w: int = 64, h: int = 48) -> bytes:
    img = np.full((h, w, 3), (i * 25) % 256, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def frame_bytes(seq: int, t_ms: float = 1000.0) -> bytes:
    return fake_phone_ws.encode_frame(seq, t_ms, jpeg(seq), 64, 48)


# ------------------------------------------------------------------------------------------------ message parsing
def with_header(hdr, jpg: bytes = b"\xff\xd8abc") -> bytes:
    raw = hdr if isinstance(hdr, bytes) else json.dumps(hdr).encode()
    return struct.pack(">I", len(raw)) + raw + jpg


GOOD = {"type": "frame", "seq": 3, "t_capture_ms": 1234.5, "w": 640, "h": 480}


def test_parse_frame_message_good():
    j0 = jpeg(w=640, h=480)
    hdr, j = L.parse_frame_message(with_header(GOOD, j0))
    assert hdr["seq"] == 3 and hdr["t_capture_ms"] == 1234.5 and j == j0
    assert L.parse_frame_message(fake_phone_ws.encode_frame(0, 1.0, jpeg(), 64, 48))[0]["seq"] == 0


@pytest.mark.parametrize("data, word", [
    (b"\x00\x00", "length prefix"),
    (struct.pack(">I", 0) + b"{}", "out of range"),
    (struct.pack(">I", 5000) + b"x" * 5000, "out of range"),
    (struct.pack(">I", 50) + b"{}", "shorter than its header"),
    (with_header(b"\xff\xfe not json"), "UTF-8 JSON"),
    (with_header(b"[1, 2]"), 'type must be "frame"'),
    (with_header({**GOOD, "type": "ping"}), 'type must be "frame"'),
    (with_header({**GOOD, "seq": "3"}), "seq"),
    (with_header({**GOOD, "seq": -1}), "seq"),
    (with_header({**GOOD, "seq": True}), "seq"),
    (with_header({**GOOD, "t_capture_ms": None}), "t_capture_ms"),
    (with_header({**GOOD, "t_capture_ms": float("nan")}), "t_capture_ms"),
    (with_header({**GOOD, "w": 0}), "w must"),
    (with_header({**GOOD, "h": 1.5}), "h must"),
    (with_header(GOOD, b""), "JPEG"),
    (with_header(GOOD, b"GIF89a"), "not a JPEG"),
])
def test_parse_frame_message_rejects(data, word):
    with pytest.raises(L.BadMessage, match=word):
        L.parse_frame_message(data)


@pytest.mark.parametrize("text, word", [
    ("nope", "not JSON"), ("[1]", "string type"), ('{"type": 5}', "string type"), ('{"type": "dance"}', "unknown"),
    ('{"type": "ping"}', "t_ms"), ('{"type": "ping", "t_ms": "x"}', "t_ms"), ('{"type": "ping", "t_ms": 1, "rtt_ms": -3}', "rtt_ms"),
    ('{"type": "hello", "device": 7}', "device"),
])
def test_parse_text_message_rejects(text, word):
    with pytest.raises(L.BadMessage, match=word):
        L.parse_text_message(text)


def test_parse_text_message_good():
    assert L.parse_text_message('{"type": "ping", "t_ms": 12.5}')["t_ms"] == 12.5
    assert L.parse_text_message('{"type": "ping", "t_ms": 1, "rtt_ms": 30}')["rtt_ms"] == 30.0
    assert L.parse_text_message('{"type": "hello", "device": "pixel", "w": 640, "h": 480}')["device"] == "pixel"


# ------------------------------------------------------------------------------------------------ a small system
class FakeLoop:
    def __init__(self) -> None:
        self.items = [WatchItem("waving", "Is someone waving?")]
        self.tracks = None
        self.focus = None
        self.memory = None
        self.cfg = WatchCfg()
        self.submitted: list[str] = []

    def state(self) -> dict:
        return {"t": 1.0, "watch": [{"label": w.label, "question": w.question} for w in self.items], "windows": []}

    def submit(self, text: str) -> None:
        self.submitted.append(text)


def make_system() -> SimpleNamespace:
    return SimpleNamespace(loop=FakeLoop(), hub=FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()),
                           people=None)


@pytest.fixture
def served():
    system = make_system()
    app = L.create_live_app(system, KEY)
    with TestClient(app) as client:      # as a context manager: one event loop for every connection
        yield system, client


def test_the_labels_are_stable_only_with_an_embedder_and_a_tracker(served):
    """T203: the T192 numbering without an embedder; `embedder=` gives the stable labels (their thread runs, then stops)."""
    system, _ = served
    assert L.PersonLabels(system.loop).stable is None
    tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    live =L.Live(make_system_with(tracks), KEY, None, embedder=SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 8))))
    assert live.labels.stable is not None and live.labels.stable.thread.is_alive()
    live.labels.stop()
    assert not live.labels.stable.thread.is_alive()


def make_system_with(tracks) -> SimpleNamespace:
    system = make_system()
    system.loop.tracks = tracks
    return system


def drain_until(ws, pred, limit: int = 12):
    """Receive JSON messages until `pred(msg)`; returns it. The tickers keep traffic flowing, so this ends."""
    for _ in range(limit):
        m = ws.receive_json()
        if pred(m):
            return m
    raise AssertionError("expected message did not arrive")


# ------------------------------------------------------------------------------------------------ access key
@pytest.mark.parametrize("path", ["/", "/cam", "/dash", "/api/state", "/api/frame.jpg", "/static/cam.html", "/docs", "/openapi.json"])
def test_pages_and_api_need_the_key(served, path):
    _system, c = served
    assert c.get(path).status_code == 401
    assert c.get(path, params={"k": "wrong"}).status_code == 401
    assert c.get(path, headers={"X-LV-Key": "wrong"}).status_code == 401


def test_post_routes_need_the_key(served):
    system, c = served
    assert c.post("/api/instruct", json={"text": "watch the door"}).status_code == 401
    assert system.loop.submitted == []
    assert c.post("/api/instruct", json={"text": "watch the door"}, headers={"X-LV-Key": KEY}).status_code == 200
    assert system.loop.submitted == ["watch the door"]


def test_key_in_query_or_header_opens_the_pages(served):
    _system, c = served
    for path in ("/cam", "/dash", "/static/cam.html", "/"):
        assert c.get(path, headers={"X-LV-Key": KEY}).status_code == 200
        assert c.get(path, headers={"X-LV-Key": KEY}).status_code == 200
    assert c.get("/api/state", headers={"X-LV-Key": KEY}).json()["watch"][0]["label"] == "waving"
    assert "text/html" in c.get("/cam", headers={"X-LV-Key": KEY}).headers["content-type"]


def test_the_handoff_sets_a_cookie_for_the_pages_own_requests():
    """T225: the session cookie comes from the one-time handoff token (details: test_live_auth_t225); `?k=` does nothing."""
    from secondlook.control import handoff
    with TestClient(L.create_live_app(make_system(), KEY), base_url="https://testserver") as c:
        assert c.get("/api/state").status_code == 401 and c.get("/dash", params={"k": KEY}).status_code == 401
        r = c.post("/auth/handoff", data={"token": handoff.make_token(KEY, "sid", "dash")})
        assert r.status_code == 200 and L.SESSION_COOKIE in r.headers["set-cookie"]
        assert c.get("/api/state").status_code == 200          # the client keeps the cookie
        assert c.get("/dash").status_code == 200


@pytest.mark.parametrize("path", ["/ws/cam", "/ws/events"])
@pytest.mark.parametrize("query", ["", "?k=wrong"])
def test_sockets_close_4401_without_the_key(served, path, query):
    _system, c = served
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(path + query) as ws:
        ws.receive_json()
    assert e.value.code == 4401


def test_a_live_app_needs_a_key():
    with pytest.raises(ValueError):
        L.create_live_app(make_system(), "")


def test_t250_the_control_url_reaches_the_state_and_the_status(monkeypatch):
    """T250 (C-57, C-82; T245 passes it, T244's pages read it): the state field `control_url` of section 4.1."""
    url = "https://ws--lv-control-web.modal.run"
    live = L.create_live_app(make_system(), KEY, control_url=url).state.live
    assert live.state()["state"]["control_url"] == url and live.status()["control_url"] == url
    monkeypatch.setenv("LV_CONTROL_URL", url)      # the deployed server without the argument
    assert L.create_live_app(make_system(), KEY).state.live.state()["state"]["control_url"] == url
    assert L.create_live_app(make_system(), KEY, control_url="http://plain.example").state.live.control_url == ""      # https only
    monkeypatch.delenv("LV_CONTROL_URL")
    assert L.create_live_app(make_system(), KEY).state.live.state()["state"]["control_url"] == ""


# ------------------------------------------------------------------------------------------------ the phone socket
def test_phone_hello_ping_frames_acks_and_bad_messages(served):
    system, c = served
    src = system.ingest.src
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as ws:
        ws.send_text(json.dumps({"type": "hello", "device": "pixel-7", "w": 640, "h": 480}))
        ws.send_text(json.dumps({"type": "ping", "t_ms": 5000.0}))
        pong = drain_until(ws, lambda m: m["type"] == "pong")
        assert pong["t_ms"] == 5000.0 and pong["server_ms"] > 0
        assert src.offset_ms is not None and src.device == "pixel-7"
        for i in range(10):
            ws.send_bytes(frame_bytes(i, 5000.0 + i * 100))
        ack = drain_until(ws, lambda m: m["type"] == "ack")
        assert ack["seq"] == 9
        assert src.stats()["received"] == 10
        # bad messages are answered and counted; the connection stays up
        ws.send_bytes(b"\x00")
        ws.send_bytes(with_header(GOOD, b"not a jpeg"))
        ws.send_text("{nope")
        ws.send_text(json.dumps({"type": "teleport"}))
        errs = [drain_until(ws, lambda m: m["type"] == "error")["reason"] for _ in range(4)]
        assert len(errs) == 4 and system.hub is not None
        ws.send_text(json.dumps({"type": "ping", "t_ms": 6000.0}))
        assert drain_until(ws, lambda m: m["type"] == "pong")["t_ms"] == 6000.0
        st = drain_until(ws, lambda m: m["type"] == "status")
        assert st["rules"] == 1 and st["people"] == 0 and "fps_in" in st
    assert c.app.state.live.bad_messages == 4
    assert src.stats()["received"] == 10


def test_a_new_phone_takes_over_and_the_old_one_stands_by(served):      # T207: the old camera stays connected, on standby
    system, c = served
    src = system.ingest.src
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as old:
        old.send_text(json.dumps({"type": "hello", "device": "first"}))
        old.send_bytes(frame_bytes(0))
        drain_until(old, lambda m: m["type"] == "status")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as new:
            new.send_text(json.dumps({"type": "hello", "device": "second"}))
            new.send_text(json.dumps({"type": "use"}))      # T214: a camera that connects stands by while the active one sends; a tap takes over
            drain_until(old, lambda m: m["type"] == "standby")
            new.send_bytes(frame_bytes(0, 10.0))            # seq 0 again: a new session, accepted
            drain_until(new, lambda m: m["type"] == "status")
            assert src.stats()["received"] == 2 and src.device == "second"
            assert c.app.state.live.phone.device == "second"
    assert c.app.state.live.phone is None


# ------------------------------------------------------------------------------------------------ events
ALERT = {"type": "alert", "t": 12.0, "label": "waving", "p_yes": 0.93, "t_emit": 12.8, "t_window_end": 12.0,
         "confirm": {"p": 0.9}, "sentence": None}


def test_events_reach_dashboards_and_alerts_reach_the_phone(served):
    system, c = served
    with (c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash2,
          c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as phone):
        phone.send_text(json.dumps({"type": "hello", "device": "pixel"}))
        st = drain_until(dash, lambda m: m["type"] == "state" and m["state"]["camera"]["connected"])
        assert st["state"]["camera"]["device"] == "pixel" and st["state"]["watch"][0]["label"] == "waving"
        system.hub({"type": "instruction", "t": 1.0, "text": "watch waving"})
        system.hub(ALERT)
        for d in (dash, dash2):
            drain_until(d, lambda m: m["type"] == "event" and m["event"]["type"] == "instruction")
            a = drain_until(d, lambda m: m["type"] == "event" and m["event"]["type"] == "alert")["event"]
        assert a["rule"] == "waving" and a["question"] == "Is someone waving?" and a["scope"] == "everyone"
        assert a["p"] == 0.93 and abs(a["latency_s"] - 0.8) < 1e-9 and a["person"] is None
        assert a["thumb"] == f"/api/history/alerts/{a['id']}/thumb.jpg" and a["wall"].endswith("+00:00")
        pa = drain_until(phone, lambda m: m["type"] == "alert")
        assert pa["id"] == a["id"] and pa["rule"] == "waving" and pa["sentence"] is None
        # the sentence follows: dashboards get the raw event, the phone the same alert again with the sentence
        system.hub({"type": "alert_sentence", "t": 12.0, "labels": ["waving"], "sentence": "A man waves at the door."})
        again = drain_until(phone, lambda m: m["type"] == "alert")
        assert again["id"] == a["id"] and again["sentence"] == "A man waves at the door."
        s = drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "alert_sentence")
        assert s["event"]["sentence"].startswith("A man")


def test_a_dashboard_alone_gets_state_and_a_dead_subscriber_does_not_stop_the_hub(served):
    system, c = served
    system.hub.subscribe(lambda ev: 1 / 0)
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        m = drain_until(dash, lambda m: m["type"] == "state")
        cam = dict(m["state"]["camera"])
        rates = cam.pop("rates")      # T238
        assert cam == {"connected": False, "fps_in": 0.0, "rtt_ms": None, "device": None, "paused": False, "viewers": 0}      # T232: paused, viewers
        assert rates["camera_fps"] == 0.0 and rates["tracker_fps"] is None and rates["window_s"] == 3.0
        system.hub({"type": "instruction", "t": 0.0, "text": "x"})
        assert system.hub.recent()[-1]["text"] == "x"
        drain_until(dash, lambda m: m["type"] == "event")


# ------------------------------------------------------------------------------------------------ end to end
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def synthetic_frames(n: int):
    for i in range(n):
        yield jpeg(i, 96, 72), 96, 72


def test_end_to_end_fake_phone_to_alert():
    live_local = pytest.importorskip("live_local")
    cfg = WatchCfg(window_s=1.0, step_s=2.0, first_end_s=1.5, n_frames=4)
    system, app = live_local.make_local(KEY, yes_after_s=0.0, confirm="stub", watch_cfg=cfg)
    port = free_port()
    server = web.serve_in_thread(app, port)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{base}/cam", headers={"X-LV-Key": KEY}).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            raise AssertionError("server did not start")

        async def scenario() -> tuple[dict, list[dict]]:
            from websockets.asyncio.client import connect
            seen: list[dict] = []

            async def dashboard() -> None:
                async with connect(f"ws://127.0.0.1:{port}/ws/events", additional_headers={"X-LV-Key": KEY}) as ws:
                    async for raw in ws:
                        seen.append(json.loads(raw))
            dash = asyncio.create_task(dashboard())
            stop = asyncio.Event()
            phone = asyncio.create_task(fake_phone_ws.stream(base, KEY, synthetic_frames(400), fps=10.0, stop=stop))
            await asyncio.sleep(0.7)
            r = await asyncio.to_thread(httpx.post, f"{base}/api/instruct", json={"text": "tell me when someone waves"},
                                        headers={"X-LV-Key": KEY})
            assert r.status_code == 200
            for _ in range(300):
                if any(m["type"] == "event" and m["event"]["type"] == "alert" for m in seen):
                    await asyncio.sleep(1.5)        # the sentence and the phone copy follow
                    break
                await asyncio.sleep(0.1)
            stop.set()
            result = await phone
            dash.cancel()
            return result, seen

        result, seen = asyncio.run(scenario())
        assert system.ingest.src.stats()["received"] > 10 and system.buffer.latest() is not None
        assert system.buffer.since(0.0), "frames are in the buffer"
        alerts = [m["event"] for m in seen if m["type"] == "event" and m["event"]["type"] == "alert"]
        assert alerts and alerts[0]["rule"] == "someone waves" and alerts[0]["id"]
        assert any(m["type"] == "state" and m["state"]["camera"]["connected"] and m["state"]["camera"]["fps_in"] > 0 for m in seen)
        assert result["sent"] > 10 and result["pongs"] >= 1 and result["acks"] >= 1
        assert result["alerts"] and result["alerts"][0]["id"] == alerts[0]["id"]
        assert result["errors"] == []
    finally:
        web.stop_server(server)
        system.stop(drain_s=2.0)


class RecordingAsker:
    """T204: stands in for memory.Asker: records the zone each ask arrived with."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def ask(self, text, tz_offset_min=None, session=None, tz=None):
        self.calls.append((text, tz_offset_min, tz))
        return {"answer": "A", "spoken": "S", "observed": False, "rows": []}


def test_the_askers_zone_reaches_the_memory_asker(monkeypatch):      # T204
    rec = RecordingAsker()
    monkeypatch.setattr(L, "make_asker", lambda system, history: rec)
    app = L.create_live_app(make_system(), KEY, history=SimpleNamespace(memory=object()))
    with TestClient(app) as c:
        h = {"X-LV-Key": KEY}
        c.post("/api/memory/ask", json={"text": "q1", "tz_offset_min": 330}, headers={**h, "X-LV-Tz": "America/New_York"})
        c.post("/api/memory/ask", json={"text": "q2", "tz_offset_min": 330}, headers=h)          # no zone: the page's offset
        c.post("/api/memory/ask", json={"text": "q3"}, headers=h)                                 # nothing: the Asker's default zone
        c.post("/api/memory/ask", json={"text": "q4"}, headers={**h, "X-LV-Tz": "../../etc/passwd"})      # not a zone name: ignored
    assert rec.calls == [("q1", 330, "America/New_York"), ("q2", 330, None), ("q3", None, None), ("q4", None, None)]


def test_a_spoken_question_is_answered_in_the_askers_zone(monkeypatch):      # T204
    rec = RecordingAsker()
    monkeypatch.setattr(L, "make_asker", lambda system, history: rec)
    app = L.create_live_app(make_system(), KEY, history=SimpleNamespace(memory=object()))
    with TestClient(app) as c:
        r = c.post("/api/instruct", json={"text": "what did P1 do?"}, headers={"X-LV-Key": KEY, "X-LV-Tz": "Asia/Tokyo"})
        assert r.status_code == 200
        deadline = time.time() + 5
        while not rec.calls and time.time() < deadline:
            time.sleep(0.01)
    assert rec.calls == [("what did P1 do?", None, "Asia/Tokyo")]


def test_t338_create_live_app_uses_given_server_log_without_reinstalling_tail(monkeypatch, tmp_path):
    import sys

    from secondlook.control import clientlog as CLOG
    monkeypatch.setenv("LV_LOG_TAIL", "1")
    slog = CLOG.ServerLog(None).install_tail()
    try:
        print("[lv-live] proposer: 1.0 s", flush=True)
        hist = SimpleNamespace(root=str(tmp_path), commit=lambda: None,
                               recent=lambda *a, **k: [], events_since=lambda *a, **k: [])
        app = L.create_live_app(make_system(), KEY, history=hist, server_log=slog)
        assert app.state.server_log is slog
        assert slog.store is not None
        assert isinstance(sys.stdout, CLOG.TailTee) and not isinstance(sys.stdout.inner, CLOG.TailTee)
        assert any("proposer: 1.0 s" in line for line in slog.tail)
    finally:
        slog.uninstall_tail()


def test_t338_create_live_app_stops_faces_on_shutdown():
    calls = []
    faces = SimpleNamespace(start=lambda: calls.append("start"),
                            stop=lambda timeout=10.0: calls.append("stop"),
                            retention=SimpleNamespace(get=lambda: {"days": 30}, set=lambda d: None),
                            list_people=list, forget=lambda pid: None,
                            forget_all=lambda: None, set_retention=lambda d: None)
    tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    emb = SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 512), np.float32))
    app = L.create_live_app(make_system_with(tracks), KEY, embedder=emb, faces=faces)
    with TestClient(app):
        assert calls == ["start"]
    assert calls == ["start", "stop"]
