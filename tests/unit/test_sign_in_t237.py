"""T237 item 2: /dash and /cam without a session show a sign-in form; the key is POSTed once (the control app's check and lockout,
this app's session cookie), then the page loads. Wrong key, lockout, CSRF (token cookie, Origin), no key in any URL or log; the app's
hand-off keeps working."""
import re

import pytest
from fastapi.testclient import TestClient
from test_live_server import make_system

from secondlook.control import auth as CAUTH
from secondlook.control import handoff
from secondlook.watch import live_server as L

KEY = "open-sesame-" + "k" * 20
HTTPS = "https://testserver"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def client(monkeypatch, clock):
    real = L.LiveAuth.__init__

    def init(self, key, *a, **k):      # the lockout on a clock the test moves (5 tries in 60 s lock for 900 s: configs/control.yaml defaults)
        k.setdefault("limiter", CAUTH.RateLimiter(5, 60.0, 900.0, clock=clock))
        real(self, key, *a, **k)
    monkeypatch.setattr(L.LiveAuth, "__init__", init)
    with TestClient(L.create_live_app(make_system(), KEY), base_url=HTTPS, follow_redirects=False) as c:
        yield c


def form_of(r) -> dict:
    assert 'method=post action="/auth/login"' in r.text
    return {"csrf": re.search(r'name=csrf value="([^"]+)"', r.text).group(1), "to": re.search(r'name=to value="([^"]+)"', r.text).group(1)}


def test_the_page_without_a_session_is_a_sign_in_form_and_one_post_signs_in(client, capfd):
    for path in ("/dash", "/cam"):
        r = client.get(path)
        assert r.status_code == 401 and "Sign in to SecondLook" in r.text and 'type=password' in r.text and "autocomplete=current-password" in r.text
        csp = r.headers["content-security-policy"]
        nonce = csp.split("'nonce-")[1].split("'")[0]
        assert f'<style nonce="{nonce}">' in r.text and "unsafe-inline" not in csp and "form-action 'self'" in csp
        f = form_of(r)
        assert f["to"] == path[1:]
        assert "set-cookie" not in r.headers and len(f["csrf"].split(".")) == 3      # T243 (C-26): the token checks itself
    client.cookies.clear()
    f = form_of(client.get("/dash"))
    r = client.post(L.LOGIN_PATH, data={"key": KEY, **f}, headers={"Origin": HTTPS})
    assert r.status_code == 303 and r.headers["location"] == "/dash"
    assert KEY not in r.headers.get("location", "") and KEY not in r.text and KEY not in str(r.headers)
    sc = r.headers.get_list("set-cookie")
    assert any(c.startswith(L.SESSION_COOKIE + "=") and "HttpOnly" in c and "SameSite=strict" in c and "Secure" in c for c in sc)
    assert client.get("/dash").status_code == 200 and client.get("/cam").status_code == 200      # the link alone works now
    assert client.get("/api/state").status_code == 200
    sid = client.cookies.get(L.SESSION_COOKIE)      # the test client's socket does not send a Secure cookie by itself
    with client.websocket_connect("/ws/events", headers={"Cookie": f"{L.SESSION_COOKIE}={sid}"}) as ws:
        assert ws.receive_json()["type"] in ("state", "cameras", "event")
    out = capfd.readouterr()
    assert KEY not in out.out + out.err and "[lv-live] sign-in: ok" in out.out      # the outcome is logged, never the key


def test_a_wrong_key_shows_the_form_again_and_gives_no_session(client):
    f = form_of(client.get("/cam"))
    r = client.post(L.LOGIN_PATH, data={"key": "nope", **f})
    assert r.status_code == 401 and "That key is not right. 4 tries left." in r.text and "nope" not in r.text and form_of(r)["to"] == "cam"
    assert not any(c.startswith(L.SESSION_COOKIE + "=") for c in r.headers.get_list("set-cookie"))
    r = client.post(L.LOGIN_PATH, data={**form_of(r), "key": ""})      # the form the answer carried works again
    assert r.status_code == 401
    assert client.get("/cam").status_code == 401 and client.get("/api/state").status_code == 401


def test_five_wrong_keys_lock_the_address_even_for_the_right_key_then_it_unlocks(client, clock):
    r = client.get("/dash")
    for i in range(4):
        r = client.post(L.LOGIN_PATH, data={"key": "bad", **form_of(r)})
        assert r.status_code == 401 and f"{4 - i} tr" in r.text
    r = client.post(L.LOGIN_PATH, data={"key": "bad", **form_of(r)})      # T243: the fifth wrong key is answered with the lock at once
    assert r.status_code == 429 and "Too many tries. Try again in 15 minutes." in r.text
    r = client.post(L.LOGIN_PATH, data={"key": KEY, **form_of(r)})
    assert r.status_code == 429 and "Too many tries" in r.text and "15 min" in r.text and int(r.headers["retry-after"]) >= 899
    assert client.get("/dash").status_code == 401
    other = TestClient(client.app, base_url=HTTPS, follow_redirects=False)      # the lock is per address (X-Forwarded-For's last entry)
    xff = {"X-Forwarded-For": "203.0.113.9"}
    r2 = other.get("/dash", headers=xff)
    assert other.post(L.LOGIN_PATH, data={"key": KEY, **form_of(r2)}, headers=xff).status_code == 303
    clock.t += 901
    assert client.post(L.LOGIN_PATH, data={"key": KEY, **form_of(client.get("/dash"))}).status_code == 303      # the newest form's token


@pytest.mark.parametrize("case", ["other-address", "no-token", "other-token", "foreign-origin", "other-key", "expired"])
def test_the_sign_in_post_needs_the_forms_token_and_its_own_origin(client, case, monkeypatch):
    f = form_of(client.get("/dash"))
    data, headers = {"key": KEY, **f}, {}
    if case == "other-address":      # T243: a token fetched from one address does not work from another
        headers["X-Forwarded-For"] = "198.51.100.7"
    elif case == "no-token":
        data.pop("csrf")
    elif case == "other-token":
        data["csrf"] = "x" * len(f["csrf"])
    elif case == "other-key":
        data["csrf"] = L.LiveAuth("another-key", limiter=object()).csrf_token("testclient")
    elif case == "expired":
        real = L.time.time
        monkeypatch.setattr(client.app.state.auth, "clock", lambda: real() + L.LOGIN_CSRF_TTL_S + 5)
    else:
        headers["Origin"] = "https://evil.example"
    r = client.post(L.LOGIN_PATH, data=data, headers=headers)
    assert r.status_code == 403 and "expired" in r.text
    assert not any(c.startswith(L.SESSION_COOKIE + "=") for c in r.headers.get_list("set-cookie"))
    assert client.get("/api/state").status_code == 401


def test_the_key_is_never_taken_from_a_url(client):
    f = form_of(client.get("/dash"))
    assert client.get(L.LOGIN_PATH + "?key=" + KEY + "&csrf=" + f["csrf"]).status_code in (401, 405)      # GET is no sign-in
    r = client.post(L.LOGIN_PATH + "?key=" + KEY, data={"csrf": f["csrf"], "to": "dash"})      # a key in the query is ignored
    assert r.status_code == 401 and "That key is not right." in r.text
    assert client.get("/dash?k=" + KEY).status_code == 401
    page = L.SIGN_IN_PAGE
    assert "method=post" in page and "?key" not in page and "{action}" in page and L.LOGIN_PATH.startswith("/auth/")


def test_the_target_is_cam_or_dash_and_the_body_is_limited(client):
    f = form_of(client.get("/dash"))
    r = client.post(L.LOGIN_PATH, data={"key": KEY, "csrf": f["csrf"], "to": "//evil.example"})
    assert r.status_code == 303 and r.headers["location"] == "/dash"
    assert client.post(L.LOGIN_PATH, content=b"key=" + b"a" * (L.MAX_FORM_BYTES + 10),
                       headers={"Content-Type": "application/x-www-form-urlencoded"}).status_code == 413


def test_two_open_sign_in_forms_both_work(client):
    """T243 (C-26): /dash and /cam opened in two tabs while signed out: the first form still signs in after the second was shown."""
    first = form_of(client.get("/dash"))
    second = form_of(client.get("/cam"))
    assert first["csrf"] != second["csrf"]
    r = client.post(L.LOGIN_PATH, data={"key": KEY, **first})
    assert r.status_code == 303 and r.headers["location"] == "/dash"
    client.cookies.clear()
    assert client.post(L.LOGIN_PATH, data={"key": KEY, **second}).headers["location"] == "/cam"


def test_the_app_hand_off_still_signs_in(client):
    r = client.post("/auth/handoff", data={"token": handoff.make_token(KEY, "control-session", "cam", 60.0)})
    assert r.status_code == 200 and "url=/cam" in r.text
    assert client.get("/cam").status_code == 200
