"""UI redesign section 12: the live proxy on the control origin (`/live/api/*`, `/live/ws/*`) and the new UI's static mount (`/ui/`).
A fake live service runs in uvicorn on a free local port; the control app runs in FastAPI's TestClient."""
import asyncio
import base64
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from secondlook.control import auth
from secondlook.control import config as CC
from secondlook.control import proxy as P
from secondlook.control import runner as R
from secondlook.control import store as ST
from secondlook.control.jobs import Manager
from secondlook.control.server import create_control_app
from secondlook.watch import live_server as L

KEY = "live-key-" + "p" * 30
FERNET_KEY = base64.urlsafe_b64encode(b"1" * 32).decode()
BLOB = bytes(range(256)) * 1200      # 300 KB, several chunks


class FakeCipher:
    def encrypt(self, b: bytes) -> bytes:
        return base64.urlsafe_b64encode(b[::-1])

    def decrypt(self, b: bytes) -> bytes:
        return base64.urlsafe_b64decode(b)[::-1]


# ------------------------------------------------------------------------------------------------ the fake live service
def fake_live() -> tuple[FastAPI, dict]:
    seen: dict = {"closes": []}
    app = FastAPI()

    def echo(request: Request, body: bytes = b"") -> dict:
        return {"method": request.method, "path": request.url.path, "query": request.url.query,
                "headers": {k.lower(): v for k, v in request.headers.items()}, "body": body.decode("latin-1")}

    @app.get("/api/state")
    async def state(request: Request) -> JSONResponse:
        return JSONResponse(echo(request), headers={"Set-Cookie": "live_s=1; Path=/", "X-Frame-T": "12.500"})

    @app.api_route("/api/instruct", methods=["POST"])
    @app.api_route("/api/rules/{rid}", methods=["DELETE"])
    async def write(request: Request) -> JSONResponse:
        return JSONResponse(echo(request, await request.body()), status_code=201)

    @app.get("/api/history/alerts/{aid}/clip.webp")
    async def clip(aid: str) -> StreamingResponse:
        async def gen():
            for i in range(0, len(BLOB), 65536):
                yield BLOB[i:i + 65536]
        return StreamingResponse(gen(), media_type="image/webp", headers={"Content-Disposition": "inline"})

    @app.get("/api/focus/redirect")
    async def redirect() -> Response:
        return Response(status_code=302, headers={"Location": "https://elsewhere.example/x"})

    @app.get("/api/faces/refused")
    async def refused() -> JSONResponse:
        return JSONResponse({"detail": "access key required"}, status_code=401)

    @app.get("/api/stopping")
    async def stopping() -> JSONResponse:      # exists upstream, but is not on the allowlist
        return JSONResponse({"never": True})

    async def admit(ws: WebSocket) -> bool:
        await ws.accept()
        seen["ws_headers"] = {k.lower(): v for k, v in ws.headers.items()}
        seen["ws_query"] = ws.url.query
        if ws.headers.get("x-lv-key") != KEY:
            await ws.close(code=4401)
            return False
        return True

    @app.websocket("/ws/events")
    async def events(ws: WebSocket) -> None:
        if not await admit(ws):
            return
        await ws.send_text('{"type":"hello"}')
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    seen["closes"].append(m.get("code"))
                    return
                if m.get("text") == "bye":
                    await ws.close(code=4503, reason="stopping")
                    return
                if m.get("text") is not None:
                    await ws.send_text("echo:" + m["text"])
                else:
                    await ws.send_bytes(b"echo:" + m["bytes"])
        except WebSocketDisconnect as e:
            seen["closes"].append(e.code)

    @app.websocket("/ws/video")
    async def video(ws: WebSocket) -> None:
        if not await admit(ws):
            return
        for i in range(5):
            await ws.send_bytes(bytes([i]) * 1000)
        await ws.send_text('{"type":"tracks"}')
        await ws.close(code=1000)

    @app.websocket("/ws/cam")
    async def cam(ws: WebSocket) -> None:
        await admit(ws)
        await ws.close(code=4000)
    return app, seen


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live():
    app, seen = fake_live()
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started
    yield f"http://127.0.0.1:{port}", seen
    server.should_exit = True
    th.join(timeout=5)


class Env:
    def __init__(self, base: str | None, state: str = "ready") -> None:
        self.target = {"state": state, "url": base}
        self.lines: list[str] = []
        store = ST.Store(ST.MemoryBackend(), FERNET_KEY, cipher=FakeCipher())
        self.mgr = Manager(store, R.Runner(), CC.ControlCfg(), KEY, probe=lambda url, key: True, log_sink=self.lines.append)
        self.proxy = P.LiveProxy(KEY, lambda: (self.target["state"], self.target["url"]), log_sink=self.lines.append,
                                 require_https=False)
        self.app = create_control_app(self.mgr, KEY, CC.ControlCfg(), live_proxy=self.proxy)
        self.c = TestClient(self.app, base_url="https://testserver")
        r = self.c.post("/api/c/login", json={"key": KEY})
        assert r.status_code == 200
        self.csrf = r.json()["csrf"]
        # TestClient's sockets use ws://, so the Secure session cookie is not sent by itself: the header is given (as a browser sends it)
        self.ws_headers = {"origin": "https://testserver", "cookie": f"{auth.COOKIE}={r.cookies[auth.COOKIE]}"}

    def stop(self, state: str = "stopped") -> None:
        self.target.update(state=state, url=None)
        self.proxy.forget_target()


@pytest.fixture
def env(live):
    e = Env(live[0])
    yield e
    assert all(KEY not in line for line in e.lines)


# ------------------------------------------------------------------------------------------------ allowlist
@pytest.mark.parametrize("path, want", [
    ("state", "/api/state"), ("frame.jpg", "/api/frame.jpg"), ("instruct", "/api/instruct"), ("instruct/preview", "/api/instruct/preview"),
    ("history/alerts/7/clip.webp", "/api/history/alerts/7/clip.webp"), ("rules/remove", "/api/rules/remove"), ("zones", "/api/zones"),
    ("routines", "/api/routines"), ("routines/3", "/api/routines/3"), ("cameras", "/api/cameras"), ("cameras/name", "/api/cameras/name"), ("tts", "/api/tts"),
    ("tts_stream", "/api/tts_stream"), ("stop", "/api/stop"), ("calibration", "/api/calibration"), ("recipes/apply", "/api/recipes/apply"),
])
def test_allowed_paths(path, want):
    assert P.allowed_path(path) == want


@pytest.mark.parametrize("path", ["stopping", "revoke_all", "pair", "clientlog", "state/x", "stop/now", "../healthz", "rules/../../x",
                                  "rules//x", "", "rules/", "/state", "history/a b", "history/%2e%2e", "ack/x", "memory/.", "..",
                                  "frame.jpg/x", "rules/" + "a/" * 9 + "b", "https://evil.example/api"])
def test_disallowed_paths(path):
    assert P.allowed_path(path) is None


def test_allowed_request_is_forwarded_with_the_key_and_the_query(env):
    r = env.c.get("/live/api/state?after=1.5&x=a%20b&x=c", headers={"Authorization": "Bearer stolen", "Origin": "https://testserver",
                                                                   "X-Forwarded-For": "6.6.6.6", "X-LV-TZ": "Asia/Kolkata"})
    assert r.status_code == 200
    got = r.json()
    assert got["path"] == "/api/state" and got["headers"]["x-lv-key"] == KEY
    assert got["query"] == "after=1.5&x=a+b&x=c"
    for h in ("cookie", "authorization", "origin", "x-lv-csrf"):
        assert h not in got["headers"], h
    assert got["headers"].get("x-forwarded-for") is None and got["headers"]["x-lv-tz"] == "Asia/Kolkata"
    assert "set-cookie" not in r.headers and r.headers["x-frame-t"] == "12.500"      # upstream cookies never reach the browser
    assert "content-security-policy" in r.headers
    again = env.c.get("/live/api/state").json()      # and the proxy kept no cookie jar
    assert "cookie" not in again["headers"]


@pytest.mark.parametrize("path", ["/live/api/stopping", "/live/api/revoke_all", "/live/api/pair", "/live/api/%2e%2e/healthz",
                                  "/live/api/state/extra", "/live/ack/x", "/live/api/clientlog"])
def test_disallowed_request_is_404(env, path):
    r = env.c.get(path)
    assert r.status_code == 404 and "never" not in r.text


def test_signed_out_is_401_and_nothing_is_forwarded(live):
    e = Env(live[0])
    stranger = TestClient(e.app, base_url="https://testserver")
    assert stranger.get("/live/api/state").status_code == 401
    assert stranger.post("/live/api/instruct", json={"text": "x"}).status_code == 401


def test_post_and_delete_need_the_csrf_token(env):
    assert env.c.post("/live/api/instruct", json={"text": "watch the door"}).status_code == 403
    assert env.c.post("/live/api/instruct", json={"text": "x"}, headers={"X-LV-CSRF": "wrong"}).status_code == 403
    r = env.c.post("/live/api/instruct", json={"text": "watch the door"}, headers={"X-LV-CSRF": env.csrf})
    assert r.status_code == 201
    got = r.json()
    assert got["method"] == "POST" and got["body"] == '{"text":"watch the door"}' and got["headers"]["content-type"] == "application/json"
    assert "x-lv-csrf" not in got["headers"]
    assert env.c.delete("/live/api/rules/3").status_code == 403
    r = env.c.delete("/live/api/rules/3", headers={"X-LV-CSRF": env.csrf})
    assert r.status_code == 201 and r.json()["path"] == "/api/rules/3"


def test_body_is_capped(env):
    r = env.c.post("/live/api/instruct", content=b"x" * (P.MAX_BODY_BYTES + 1), headers={"X-LV-CSRF": env.csrf})
    assert r.status_code == 413


def test_not_running_is_503_with_the_state(env):
    env.stop("asleep")
    r = env.c.get("/live/api/state")
    assert r.status_code == 503 and r.json() == {"state": "asleep"}


def test_not_reached_is_503_with_the_state(live):
    e = Env(f"http://127.0.0.1:{free_port()}")
    r = e.c.get("/live/api/state")
    assert r.status_code == 503 and r.json()["state"] == "ready"
    assert any("live not reached" in line for line in e.lines)


def test_default_proxy_reads_the_control_state(live):
    store = ST.Store(ST.MemoryBackend(), FERNET_KEY, cipher=FakeCipher())
    mgr = Manager(store, R.Runner(), CC.ControlCfg(), KEY, probe=lambda url, key: True, log_sink=lambda *_: None)
    c = TestClient(create_control_app(mgr, KEY, CC.ControlCfg()), base_url="https://testserver")
    c.post("/api/c/login", json={"key": KEY})
    assert c.get("/live/api/state").json() == {"state": "stopped"}
    mgr.set_live(state="ready", url=live[0])      # http: refused by the default (https only)
    c.app.state.live_proxy.forget_target()
    assert c.get("/live/api/state").status_code == 503


def test_binary_response_is_streamed_with_its_type(env):
    with env.c.stream("GET", "/live/api/history/alerts/9/clip.webp") as r:
        assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
        assert r.headers["content-disposition"] == "inline"
        assert b"".join(r.iter_bytes()) == BLOB


def test_redirects_are_not_followed_and_location_is_dropped(env):
    r = env.c.get("/live/api/focus/redirect", follow_redirects=False)
    assert r.status_code == 302 and "location" not in r.headers


def test_a_refused_key_is_502_not_a_sign_out(env):
    r = env.c.get("/live/api/faces/refused")
    assert r.status_code == 502 and KEY not in r.text


def test_rate_limit_per_session(live, monkeypatch):
    monkeypatch.setattr(P, "RATE_BURST", 3.0)
    monkeypatch.setattr(P, "RATE_PER_S", 0.001)
    e = Env(live[0])
    codes = [e.c.get("/live/api/state").status_code for _ in range(4)]
    assert codes[:3] == [200, 200, 200] and codes[3] == 429
    other = Env(live[0])      # another session has its own bucket
    assert other.c.get("/live/api/state").status_code == 200


# ------------------------------------------------------------------------------------------------ WebSockets
ORIGIN = {"origin": "https://testserver"}      # a signed-out page (no cookie)


def test_ws_relays_both_ways_with_the_key(env, live):
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws:
        assert ws.receive_text() == '{"type":"hello"}'
        ws.send_text("ping")
        assert ws.receive_text() == "echo:ping"
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_bytes() == b"echo:\x00\x01"
    hdrs = live[1]["ws_headers"]
    assert hdrs["x-lv-key"] == KEY and "cookie" not in hdrs and "origin" not in hdrs


def test_ws_close_codes_pass_through(env, live):
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws:
        ws.receive_text()
        ws.send_text("bye")
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
    assert e.value.code == 4503 and e.value.reason == "stopping"
    with env.c.websocket_connect("/live/ws/cam", headers=env.ws_headers) as ws, pytest.raises(WebSocketDisconnect) as e:
        ws.receive_text()
    assert e.value.code == 4000
    before = len(live[1]["closes"])
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws:
        ws.receive_text()
        ws.close(code=4100)
    deadline = time.time() + 5
    while len(live[1]["closes"]) == before and time.time() < deadline:
        time.sleep(0.02)
    assert live[1]["closes"][-1] == 4100      # the browser's close reaches the live service


def test_ws_video_relays_frames_then_closes(env):
    got = []
    with env.c.websocket_connect("/live/ws/video", headers=env.ws_headers) as ws, pytest.raises(WebSocketDisconnect) as e:
        while True:
            m = ws.receive()
            if m["type"] == "websocket.close":
                raise WebSocketDisconnect(m.get("code", 1000))
            got.append(m.get("bytes") or m.get("text"))
    assert e.value.code == 1000 and got[-1] == '{"type":"tracks"}' and 1 <= len(got) <= 6


def test_ws_passes_on_the_camera_slot_only(env, live):
    """docs/MULTICAM_DESIGN.md step 7: `?cam=<slot>` reaches the live socket; any other query does not."""
    for q, want in (("?cam=2", "cam=2"), ("?cam=../x", ""), ("?cam=1&k=secret", "cam=1"), ("?other=1", "")):
        with env.c.websocket_connect("/live/ws/video" + q, headers=env.ws_headers) as ws, pytest.raises(WebSocketDisconnect):
            while True:
                m = ws.receive()
                if m["type"] == "websocket.close":
                    raise WebSocketDisconnect(m.get("code", 1000))
        assert live[1]["ws_query"] == want


def _mailbox(n_frames: int):
    acks = []

    async def on_drop():
        acks.append(1)
    box = P._LatestFrames(on_drop=on_drop)

    async def source():
        for i in range(n_frames):
            yield bytes([i])
        yield "t1"
        yield bytes([99])

    async def run():
        await box.fill(source())
        out = []

        async def send(m):
            out.append(m)
        await box.drain(send)
        return out
    return box, asyncio.run(run()), acks


def test_video_mailbox_keeps_the_frames_the_live_service_counts_in_flight():
    """R4 item 4: the live service sends at most VIDEO_INFLIGHT (8) frames not yet acknowledged; the relay keeps all of them, so each
    vack of the page matches a frame it was sent (no dropped frame left counted in flight upstream)."""
    box, out, acks = _mailbox(8)
    assert [m for m in out if m != "t1"] == [bytes([i]) for i in range(8)] + [bytes([99])]
    assert box.dropped == 0 and acks == []


def test_video_mailbox_past_the_cap_drops_the_oldest_and_acknowledges_it_upstream():
    box, out, acks = _mailbox(P.VIDEO_KEEP_FRAMES + 4)
    frames = [m for m in out if m != "t1"]
    assert len(frames) == P.VIDEO_KEEP_FRAMES and frames[-1] == bytes([99])
    assert box.dropped == 5 and len(acks) == 5      # one vack upstream per frame the page never got


def _close_code(client, path, headers):
    with client.websocket_connect(path, headers=headers) as ws, pytest.raises(WebSocketDisconnect) as e:
        ws.receive_text()
    return e.value.code


def test_ws_needs_the_session_and_the_same_origin(env):
    stranger = TestClient(env.app, base_url="https://testserver")
    assert _close_code(stranger, "/live/ws/events", ORIGIN) == 4401
    cookie = {"cookie": env.ws_headers["cookie"]}
    assert _close_code(stranger, "/live/ws/events", {**ORIGIN, "cookie": f"{auth.COOKIE}=forged"}) == 4401
    assert _close_code(env.c, "/live/ws/events", {**cookie, "origin": "https://evil.example"}) == 4403
    assert _close_code(env.c, "/live/ws/events", {**cookie, "origin": "https://testserver.evil.example"}) == 4403
    assert _close_code(env.c, "/live/ws/events", cookie) == 4403
    assert _close_code(env.c, "/live/ws/other", env.ws_headers) == 4404


def test_ws_not_running_closes_with_the_state(env):
    env.stop("starting")
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws, pytest.raises(WebSocketDisconnect) as e:
        ws.receive_text()
    assert e.value.code == P.CLOSE_NOT_RUNNING and e.value.reason == "starting"


def test_ws_sockets_per_session_are_capped(env, monkeypatch):
    monkeypatch.setattr(P, "WS_MAX_OPEN", 1)
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws:
        ws.receive_text()
        assert _close_code(env.c, "/live/ws/events", env.ws_headers) == P.CLOSE_TOO_MANY


def test_ws_ends_when_the_session_ends(env, monkeypatch):
    monkeypatch.setattr(P, "SESSION_RECHECK_S", 0.05)
    with env.c.websocket_connect("/live/ws/events", headers=env.ws_headers) as ws:
        ws.receive_text()
        assert env.c.post("/api/c/logout_all", headers={"X-LV-CSRF": env.csrf}).status_code == 200
        with pytest.raises(WebSocketDisconnect) as e:
            while True:
                ws.receive_text()
    assert e.value.code == P.CLOSE_SIGNED_OUT


@pytest.mark.parametrize("code, want", [(1000, 1000), (4503, 4503), (4000, 4000), (4401, 1011), (1006, 1011), (None, 1011), (1005, 1011)])
def test_close_code_for_browser(code, want):
    assert P.close_code_for_browser(code) == want


def test_live_side_takes_proxied_requests():
    """The live service lets the proxy in: the key header is accepted on a request or socket, and a request without Origin is not
    foreign (live_server Guard and admit)."""
    assert not L.foreign_origin(None, "lv-live--web.modal.run")
    assert L.LiveAuth(KEY).ok(type("WS", (), {"headers": {"x-lv-key": KEY}, "cookies": {}, "client": None})())


# ------------------------------------------------------------------------------------------------ /ui/
def test_ui_is_served_with_index_for_routes(env):
    for path in ("/ui/", "/ui/alerts", "/ui/settings/devices"):
        r = env.c.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html"), path
        assert "connect-src 'self' wss://testserver;" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
    assert env.c.get("/ui", follow_redirects=False).headers["location"] == "/ui/"
    for path in ("/ui/missing.js", "/ui/%2e%2e/app.html", "/ui/..%2fapp.html", "/ui/index.exe"):
        assert env.c.get(path).status_code == 404, path


def test_ui_content_types(env, tmp_path, monkeypatch):
    from secondlook.control import server as S
    (tmp_path / "views").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    (tmp_path / "views" / "home.js").write_text("export const x = 1;")
    (tmp_path / "app.css").write_text("body{}")
    monkeypatch.setattr(S, "UI_STATIC", tmp_path)
    assert env.c.get("/ui/views/home.js").headers["content-type"].startswith("text/javascript")
    assert env.c.get("/ui/app.css").headers["content-type"].startswith("text/css")


def test_root_opens_the_new_app(env):
    assert env.c.get("/", follow_redirects=False).headers["location"] == "/ui/"
    assert env.c.get("/app/", follow_redirects=False).headers["location"] == "/ui/"      # the address the phone and desktop apps open
