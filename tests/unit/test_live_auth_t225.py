"""T225: lv-live auth: the X-LV-Key header for scripts, the session cookie from the one-time handoff token, no ?k=, security headers."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_live_server import make_system

from secondlook.control import handoff
from secondlook.watch import live_server as L

KEY = "sesame-" + "z" * 24
HDR = {"X-LV-Key": KEY}
HTTPS = "https://testserver"


@pytest.fixture
def client():
    with TestClient(L.create_live_app(make_system(), KEY), base_url=HTTPS) as c:
        yield c


def token(to="cam", key=KEY, now=None, ttl=60.0):
    return handoff.make_token(key, "control-session", to, ttl, now)


def test_query_key_is_not_accepted_anywhere(client):
    for url in ("/api/state?k=" + KEY, "/cam?k=" + KEY, "/dash?k=" + KEY, "/api/frame.jpg?k=" + KEY):
        assert client.get(url).status_code == 401, url
    for path in ("/ws/cam", "/ws/events"):
        with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(path + "?k=" + KEY) as ws:
            ws.receive_json()
        assert e.value.code == 4401


def test_header_key_works_for_http_and_websocket_and_wrong_header_does_not(client):
    assert client.get("/api/state", headers=HDR).status_code == 200
    assert client.get("/api/state", headers={"X-LV-Key": KEY + "x"}).status_code == 401
    assert client.get("/api/state", headers={"X-LV-Key": ""}).status_code == 401
    with client.websocket_connect("/ws/events", headers=HDR):
        pass


def test_handoff_sets_a_strict_cookie_then_pages_sockets_and_api_work(client):
    r = client.post("/auth/handoff", data={"token": token("dash")})
    assert r.status_code == 200 and "location" not in r.headers
    assert "url=/dash" in r.text      # a meta refresh, so the SameSite=Strict cookie is sent with the next request
    low = r.headers["set-cookie"].lower()
    assert "httponly" in low and "secure" in low and "samesite=strict" in low and "path=/" in low and "max-age=2592000" in low
    sid = r.headers["set-cookie"].split(";")[0].split("=", 1)[1]
    assert len(sid) >= 43 and KEY not in r.headers["set-cookie"]
    assert client.get("/dash").status_code == 200 and client.get("/api/state").status_code == 200
    with client.websocket_connect("/ws/cam"):
        pass
    assert sid.startswith(L.SESSION_VERSION + ".") and len(sid.split(".")) == 4      # T243: a signed value, no table


def test_handoff_token_works_once(client):
    t = token()
    assert client.post("/auth/handoff", data={"token": t}).status_code == 200
    again = TestClient(client.app, base_url=HTTPS)
    r = again.post("/auth/handoff", data={"token": t})
    assert r.status_code == 403 and "set-cookie" not in r.headers
    assert again.get("/api/state").status_code == 401


@pytest.mark.parametrize("make", [lambda: token(key="other-key"), lambda: token(now=1000.0), lambda: "garbage", lambda: ""])
def test_bad_handoff_tokens_are_refused(client, make):
    r = client.post("/auth/handoff", data={"token": make()})
    assert r.status_code == 403 and "set-cookie" not in r.headers


def test_tampered_handoff_target_is_refused(client):
    parts = token("cam").split(".")
    parts[3] = "dash"
    assert client.post("/auth/handoff", data={"token": ".".join(parts)}).status_code == 403


def test_handoff_body_is_limited_and_get_is_not_a_handoff(client):
    assert client.post("/auth/handoff", content=b"token=" + b"a" * 5000, headers={"content-type": "application/x-www-form-urlencoded"}).status_code == 413
    assert client.get("/auth/handoff").status_code == 401


def test_session_expiry():
    t = [1000.0]
    a = L.LiveAuth(KEY, ttl_s=100.0, clock=lambda: t[0])
    _, sid = a.accept_handoff(handoff.make_token(KEY, "s0", "cam", 60.0, t[0]))
    assert a.session_ok(sid)
    t[0] += 101
    assert not a.session_ok(sid)      # expired


# ------------------------------------------------------------------------------------------------ T243 (audit C)
def test_a_session_survives_a_new_container_and_ends_with_another_key_expiry_or_a_revoke(tmp_path):
    """C-20: the cookie needs no table, so a second LiveAuth with the same key (the next container) accepts it. C-65: revoke_all ends it,
    also for a LiveAuth made after the revoke (the epoch is kept in the file)."""
    t = [1000.0]
    epoch = tmp_path / L.EPOCH_FILE
    first = L.LiveAuth(KEY, ttl_s=100.0, clock=lambda: t[0], epoch_path=epoch)
    sid = first.new_session()
    second = L.LiveAuth(KEY, ttl_s=100.0, clock=lambda: t[0], epoch_path=epoch)
    assert second.session_ok(sid)
    assert not L.LiveAuth(KEY + "x", clock=lambda: t[0], epoch_path=epoch).session_ok(sid)      # a new key ends every session
    head, mac = sid.rsplit(".", 1)
    assert not second.session_ok(head.replace(head.split(".")[1], str(int(t[0]) + 10**6)) + "." + mac)      # a longer expiry is not signed
    assert not second.session_ok("garbage") and not second.session_ok("") and not second.session_ok(None)
    commits = []
    second.on_epoch = lambda: commits.append(1)
    second.revoke_all()
    assert not second.session_ok(sid) and commits == [1]
    third = L.LiveAuth(KEY, ttl_s=100.0, clock=lambda: t[0], epoch_path=epoch)
    assert not third.session_ok(sid) and third.session_ok(third.new_session()) and second.session_ok(third.new_session())
    t[0] += 101
    assert not third.session_ok(third.new_session().replace(str(int(t[0] + 100)), str(int(t[0] - 1))))
    epoch.write_text("{broken")
    assert not L.LiveAuth(KEY, epoch_path=epoch).session_ok(L.LiveAuth(KEY).new_session())      # an unreadable epoch ends every session


def test_the_live_app_accepts_the_cookie_of_an_earlier_container():
    """C-20 end to end: the cookie made by one app is a session in a new app with the same key."""
    with TestClient(L.create_live_app(make_system(), KEY), base_url=HTTPS) as first:
        assert first.post("/auth/handoff", data={"token": token("dash")}).status_code == 200
        sid = first.cookies.get(L.SESSION_COOKIE)
    with TestClient(L.create_live_app(make_system(), KEY), base_url=HTTPS) as second:
        second.cookies.set(L.SESSION_COOKIE, sid)
        assert second.get("/dash").status_code == 200 and second.get("/api/state").status_code == 200


def test_a_socket_from_another_origin_is_closed_even_with_a_good_cookie(client):
    """C-21: a page of another site (another *.modal.run app) cannot open the sockets with the user's cookie; the page itself and scripts
    (no Origin) can."""
    sid = client.app.state.auth.new_session()
    cookie = {"Cookie": f"{L.SESSION_COOKIE}={sid}"}
    for path in ("/ws/cam", "/ws/events", "/ws/video"):
        with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(path, headers={**cookie, "Origin": "https://x.modal.run"}) as ws:
            ws.receive_json()
        assert e.value.code == L.CLOSE_UNAUTHORISED, path
        with client.websocket_connect(path, headers={**cookie, "Origin": HTTPS}):
            pass
        with client.websocket_connect(path, headers=cookie):
            pass


def test_the_bare_address_and_a_reload_of_the_sign_in_address_lead_to_the_dashboard(client):
    """C-24: signed out, `/` and GET /auth/login show the sign-in form (not JSON); signed in, they answer 303 to /dash; the prototype page
    of web.create_app is not served."""
    for path in ("/", L.LOGIN_PATH, "/static/tokens.css"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 401 and "Sign in to SecondLook" in r.text and 'name=to value="dash"' in r.text, path
    assert client.get("/api/state").json() == {"detail": "access key required"}      # the API stays JSON
    for path in ("/", L.LOGIN_PATH):
        r = client.get(path, headers=HDR, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/dash", path


def test_revoke_all_needs_the_key_header_ends_every_session_and_closes_its_sockets(client):
    """C-65: "sign out all devices" of the control app reaches the live app."""
    sid = client.app.state.auth.new_session()
    cookie = {"Cookie": f"{L.SESSION_COOKIE}={sid}"}
    client.cookies.set(L.SESSION_COOKIE, sid)
    assert client.post(L.REVOKE_PATH).status_code == 403      # a page's session is not enough
    client.cookies.clear()
    with client.websocket_connect("/ws/events", headers=cookie) as page, client.websocket_connect("/ws/events", headers=HDR) as script:
        page.receive_json()
        r = client.post(L.REVOKE_PATH, headers=HDR)
        assert r.status_code == 200 and r.json() == {"revoked": True, "closed": 1}
        with pytest.raises(WebSocketDisconnect) as e:
            for _ in range(50):
                page.receive_json()
        assert e.value.code == L.CLOSE_UNAUTHORISED
        assert script.receive_json()["type"] in ("state", "cameras", "event")      # the key header's socket stays
    assert client.get("/api/state", headers=cookie).status_code == 401


def test_key_compare_is_constant_time(monkeypatch):
    seen = []
    import hmac as _h
    real = _h.compare_digest
    monkeypatch.setattr(L.hmac, "compare_digest", lambda a, b: (seen.append(1), real(a, b))[1])
    assert L.LiveAuth(KEY).ok(type("R", (), {"headers": {"x-lv-key": KEY}, "cookies": {}})())
    assert seen


def test_pages_carry_the_headers_and_a_nonce_on_inline_code(client):
    for path in ("/cam", "/dash"):
        r = client.get(path, headers=HDR)
        h = r.headers
        csp = h["content-security-policy"]
        assert r.status_code == 200 and "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp and "unsafe-eval" not in csp
        assert h["x-frame-options"] == "DENY" and h["referrer-policy"] == "no-referrer" and h["strict-transport-security"].startswith("max-age=")
        assert h["permissions-policy"].startswith("camera=(self), microphone=(self)") and h["cache-control"] == "no-store"
        nonce = csp.split("'nonce-")[1].split("'")[0]
        assert "<script>" not in r.text and "<style>" not in r.text and f'nonce="{nonce}"' in r.text
        assert "?k=" not in r.text and "document.write" not in r.text
    assert client.get("/api/state", headers=HDR).headers["x-content-type-options"] == "nosniff"


def test_error_pages_carry_the_headers_too(client):
    r = client.get("/cam")
    assert r.status_code == 401 and "content-security-policy" in r.headers and "Sign in to SecondLook" in r.text      # T237: the form
    assert "?k=" not in r.text
    assert client.get("/api/state").headers["x-frame-options"] == "DENY"


def test_control_app_handoff_signs_a_browser_into_the_live_app(tmp_path):
    """The whole path of the ticket: the control app (fake Modal runner) hands a signed-in browser over to lv-live, which sets its own cookie."""
    import re
    import time

    from test_control_t225 import LIVE_KEY, LIVE_URL, Env
    e = Env(tmp_path, clock=time.time)      # the real clock: the live app checks the 60 s with its own
    e.login()
    e.mgr.set_live(state="ready", url=LIVE_URL, until=time.time() + 600)
    page = e.get("/api/c/handoff?to=dash").text
    form_token = re.search(r"name=token value='([^']+)'", page).group(1)
    with TestClient(L.create_live_app(make_system(), LIVE_KEY), base_url=HTTPS) as live:
        assert live.get("/dash").status_code == 401
        r = live.post("/auth/handoff", data={"token": form_token})
        assert r.status_code == 200 and "url=/dash" in r.text
        assert live.get("/dash").status_code == 200 and live.get("/api/state").status_code == 200
        assert TestClient(live.app, base_url=HTTPS).post("/auth/handoff", data={"token": form_token}).status_code == 403      # once


def test_static_page_scripts_have_no_query_key():
    import pathlib
    static = pathlib.Path(L.__file__).parent / "static"
    for name in ("cam.html", "dash.html", "dash.js"):
        text = (static / name).read_text()
        assert "?k=" not in text.replace("?k=…", ""), name
        assert 'get("k")' not in text, name
