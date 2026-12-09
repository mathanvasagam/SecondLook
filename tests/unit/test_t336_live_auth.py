"""T336: lv-live auth hardening (F10 C5, F29 C1a/C1b/C2-replay/C3a/C3b/C4a/C5a)."""
import json
import pathlib
import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_live_server import make_system

from secondlook.control import clientlog as CL
from secondlook.control import handoff
from secondlook.watch import live_server as L
from secondlook.watch import web

KEY = "sesame-" + "z" * 24
HTTPS = "https://testserver"
EVIL = "https://attacker--page.modal.run"
SIMPLE_CT = "text/plain;x=application/json"
TRACKS = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
EMB = SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 8)))


class FakeFaces:
    def __init__(self) -> None:
        self.people, self.retention, self.store, self.started, self.stopped, self.forgot_all = {}, "30d", None, 0, 0, 0

    def start(self):
        self.started += 1
        return self

    def stop(self, timeout=10.0):
        self.stopped += 1

    def forget_all(self):
        self.forgot_all += 1
        return 0

    def counts(self):
        return {}

    def set_retention(self, v):
        self.retention = str(v)
        return self.retention

    def forget(self, label):
        self.forgot_all += 1
        return True


class FakeTts:
    def __init__(self):
        self.texts = []

    def synth(self, text, voice):
        self.texts.append(text)
        return b"RIFF0000WAVE"

    def stream(self, text, voice):
        self.texts.append(text)
        return 24000, iter([np.zeros(16, np.float32)])


@pytest.fixture
def live():
    tts = FakeTts()
    with TestClient(L.create_live_app(make_system(), KEY, tts=tts), base_url=HTTPS) as c:
        yield c, tts


@pytest.fixture
def faces_app():
    faces = FakeFaces()
    system = make_system()
    system.loop.tracks = TRACKS
    app = L.create_live_app(system, KEY, embedder=EMB, faces=faces)
    with TestClient(app, base_url=HTTPS) as c:
        r = c.post("/auth/handoff", data={"token": handoff.make_token(KEY, "sid", "dash")})
        assert r.status_code == 200 and L.SESSION_COOKIE in r.headers["set-cookie"]
        yield system, faces, c


# ------------------------------------------------------------------ F10 C5 (Req 1 & 2)
@pytest.mark.parametrize("path", ["/api/faces/forget_all", "/api/faces/retention", "/api/faces/forget"])
def test_f10_c5_live_faces_routes_refuse_foreign_origin_simple_request(faces_app, path):
    _s, faces, c = faces_app
    body = {"/api/faces/forget_all": b"{}", "/api/faces/retention": b'{"retention": "7d"}', "/api/faces/forget": b'{"label": "P1"}'}[path]
    r = c.post(path, headers={"origin": EVIL, "content-type": SIMPLE_CT}, content=body)
    assert r.status_code == 403 and faces.forgot_all == 0


@pytest.mark.parametrize("path, body", [("/api/instruct", b'{"text": "watch the door"}'), ("/api/rules/remove", b'{"label": "waving"}')])
def test_f10_c5_web_routes_refuse_foreign_origin(faces_app, path, body):
    system, _f, c = faces_app
    r = c.post(path, headers={"origin": EVIL, "content-type": "application/json"}, content=body)
    assert r.status_code == 403 and not system.loop.submitted


def test_req2_json_body_requires_exact_mime_essence(faces_app):
    _s, _f, c = faces_app
    r_bad = c.post("/api/faces/forget_all", headers={"content-type": SIMPLE_CT}, content=b"{}")
    assert r_bad.status_code == 415
    r_ok = c.post("/api/faces/forget_all", headers={"content-type": "application/json; charset=utf-8"}, content=b"{}")
    assert r_ok.status_code == 200


# ------------------------------------------------------------------ F29 C1a (Req 3)
def test_f29_c1a_wrong_x_lv_key_is_throttled(live):
    c, _ = live
    resps = [c.get("/api/state", headers={"X-LV-Key": f"wrong-{i:04d}"}) for i in range(50)]
    codes = [r.status_code for r in resps]
    assert 429 in codes
    locked_resp = next(r for r in resps if r.status_code == 429)
    assert int(locked_resp.headers["retry-after"]) >= 1
    # Same limiter locks even the right key while locked
    assert c.get("/api/state", headers={"X-LV-Key": KEY}).status_code == 429


# ------------------------------------------------------------------ F29 C1b (Req 4)
def test_f29_c1b_live_limiter_survives_a_new_container(tmp_path):
    epoch = tmp_path / L.EPOCH_FILE
    a = L.LiveAuth(KEY, epoch_path=epoch)
    for _ in range(a.limiter.max_tries):
        a.sign_in("wrong", "203.0.113.9")
    assert a.limiter.retry_after("203.0.113.9") > 0
    b = L.LiveAuth(KEY, epoch_path=epoch)
    assert b.limiter.retry_after("203.0.113.9") > 0


# ------------------------------------------------------------------ F29 C2 replay (Req 5)
def test_f29_c2_handoff_token_not_replayable_after_restart(tmp_path):
    epoch = tmp_path / L.EPOCH_FILE
    t = handoff.make_token(KEY, "ctl-session-A", "dash")
    a = L.LiveAuth(KEY, epoch_path=epoch)
    assert a.accept_handoff(t) is not None
    assert a.accept_handoff(t) is None
    b = L.LiveAuth(KEY, epoch_path=epoch)
    assert b.accept_handoff(t) is None


def test_req5_handoff_seen_default_in_memory():
    seen = handoff.Seen()
    assert seen.take("n1", 200.0, 100.0) is True
    assert seen.take("n1", 200.0, 101.0) is False


# ------------------------------------------------------------------ F29 C3a (Req 6)
def test_f29_c3a_tts_text_is_not_in_the_url(live):
    c, tts = live
    r_get = c.get("/api/tts", params={"text": "Mum fell in the kitchen"}, headers={"X-LV-Key": KEY})
    r_post = c.post("/api/tts", json={"text": "Mum fell in the kitchen"}, headers={"X-LV-Key": KEY})
    assert r_get.status_code in (404, 405)
    assert r_post.status_code == 200 and r_post.headers.get("cache-control") == "no-store"
    assert tts.texts == ["Mum fell in the kitchen"]

    r_sget = c.get("/api/tts_stream", params={"text": "hello"}, headers={"X-LV-Key": KEY})
    r_spost = c.post("/api/tts_stream", json={"text": "hello"}, headers={"X-LV-Key": KEY})
    assert r_sget.status_code in (404, 405)
    assert r_spost.status_code == 200 and r_spost.headers.get("cache-control") == "no-store"


def test_req6_voice_out_js_uses_post():
    js = (pathlib.Path(L.__file__).resolve().parent / "static" / "voice_out.js").read_text()
    assert 'method: "POST"' in js
    assert "/api/tts?text=" not in js and "/api/tts_stream?" not in js


# ------------------------------------------------------------------ F29 C3b (Req 7)
def test_f29_c3b_docs_and_openapi_are_off(live):
    c, _ = live
    anon = [TestClient(c.app, base_url=HTTPS).get(p).status_code for p in ("/docs", "/openapi.json")]
    keyed = [c.get(p, headers={"X-LV-Key": KEY}).status_code for p in ("/docs", "/redoc", "/openapi.json")]
    assert anon == [401, 401]
    assert keyed == [404, 404, 404]


def test_req7_debug_flag_enables_docs(monkeypatch):
    monkeypatch.setenv(web.DEBUG_DOCS_ENV, "1")
    with TestClient(L.create_live_app(make_system(), KEY), base_url=HTTPS) as c:
        assert c.get("/docs", headers={"X-LV-Key": KEY}).status_code == 200
        assert c.get("/openapi.json", headers={"X-LV-Key": KEY}).status_code == 200


# ------------------------------------------------------------------ F29 C4a (Req 8)
def test_req8_clientlog_passes_client_ip(tmp_path):
    app = L.create_live_app(make_system(), KEY, history=SimpleNamespace(root=tmp_path))
    with TestClient(app, base_url=HTTPS) as c:
        statuses = []
        for i in range(CL.RATE_N * 3):
            payload = {"device": f"dev{i:013d}", "page": "cam", "tab": "ab12", "ver": "t", "entries": [{"k": "state"}]}
            r = c.post("/api/clientlog", json=payload, headers={"X-LV-Key": KEY})
            statuses.append(r.status_code)
        assert 429 in statuses


# ------------------------------------------------------------------ F29 C5a (Req 9)
def _bomb_jpeg(w=30000, h=30000) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    assert ok
    b = bytearray(buf.tobytes())
    i = b.index(b"\xff\xc0")
    b[i + 5:i + 9] = struct.pack(">HH", h, w)
    return bytes(b)


def test_f29_c5a_frame_with_huge_declared_jpeg_size_is_refused():
    jpeg = _bomb_jpeg()
    hdr = json.dumps({"type": "frame", "seq": 1, "t_capture_ms": 1.0, "w": 640, "h": 480}).encode()
    msg = struct.pack(">I", len(hdr)) + hdr + jpeg
    with pytest.raises(L.BadMessage):
        L.parse_frame_message(msg)


def test_req9_frame_size_mismatch_and_pixel_cap():
    ok, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
    assert ok
    hdr_mismatch = json.dumps({"type": "frame", "seq": 1, "t_capture_ms": 1.0, "w": 640, "h": 480}).encode()
    with pytest.raises(L.BadMessage, match="match"):
        L.parse_frame_message(struct.pack(">I", len(hdr_mismatch)) + hdr_mismatch + buf.tobytes())

    hdr_cap = json.dumps({"type": "frame", "seq": 1, "t_capture_ms": 1.0, "w": 5000, "h": 5000}).encode()
    with pytest.raises(L.BadMessage, match="pixel cap"):
        L.parse_frame_message(struct.pack(">I", len(hdr_cap)) + hdr_cap + _bomb_jpeg(5000, 5000))
