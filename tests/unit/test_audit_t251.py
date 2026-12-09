"""T251 part B: the audit-C items left by T241 and T244 (fakes only, no network, no Modal).

C-61 the service worker's cache-first shell; C-54 Web Push for the ready notice (VAPID ES256, no payload); C-81 the one-time pairing code
of the dashboard (on lv-live); the dashboard's Stop (lv-live -> lv-control /api/c/live_stop); the "waiting for P1" line; a page with
locked sound reports it; only the spoken sentence is pre-synthesised."""
import base64
import json
import pathlib
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_control_t225 import LIVE_KEY, LIVE_URL, Env, ready_env
from test_live_server import make_system
from test_pages_t213 import block

import modal_control as MC
from secondlook.control import push as P
from secondlook.watch import live_server as L
from secondlook.watch import speech

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
ROOT = pathlib.Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "secondlook" / "control" / "static"
STATIC = ROOT / "src" / "secondlook" / "watch" / "static"
FCM = "https://fcm.googleapis.com/fcm/send/abc-DEF_123"
MOZ = "https://updates.push.services.mozilla.com/wpush/v2/gAAAA"
KEYS = {"p256dh": "BNcRdreALRFXTkOOUHK1EtK2wtaz5Ry4YfYCA_0QTpQtUbVlUls0VJXg7A8u-Ts1XbjhazAkj7I99e8QcYP7DkM", "auth": "tBHItJI5svbpez7KI4CCXg"}
HTTPS = "https://testserver"
ORIGIN = {"Origin": HTTPS}


# ------------------------------------------------------------------ C-61: the service worker
SW_HARNESS = r"""
// the retired worker (2 Dec 2026): run its install and activate events with fake caches, pages and registration
const src = require('fs').readFileSync(0, 'utf8');
const L = {}, out = {navigated: [], deleted: [], unregistered: false, skipped: false, claimed: false};
const store = new Set(['lv-shell-v5', 'lv-shell-v4', 'someone-else']);
const self = {
  location: {origin: 'https://c.example', href: 'https://c.example/app/sw.js'},
  addEventListener: (t, f) => { L[t] = f; },
  skipWaiting: () => { out.skipped = true; },
  clients: {claim: async () => { out.claimed = true; },
            matchAll: async () => [{url: 'https://c.example/app/', navigate: async (u) => { out.navigated.push(u); }}]},
  registration: {unregister: async () => { out.unregistered = true; return true; }},
};
const caches = {keys: async () => [...store], delete: async (k) => { out.deleted.push(k); return store.delete(k); }};
new Function('self', 'caches', src)(self, caches);
(async () => {
  L.install({});
  let w = []; L.activate({waitUntil: (p) => w.push(p)}); await Promise.all(w);
  out.listeners = Object.keys(L).sort(); out.left = [...store];
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_the_old_worker_retires_itself_and_sends_the_page_to_the_new_app():
    """The old app's worker served its page from the cache first, so an installed app kept showing the old app. Its replacement deletes
    every old shell cache (not other caches), sends the open pages to /ui/, unregisters itself and answers no request."""
    r = subprocess.run([NODE, "-e", SW_HARNESS], input=(APP / "sw.js").read_text(), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["skipped"] and o["claimed"] and o["unregistered"]
    assert sorted(o["deleted"]) == ["lv-shell-v4", "lv-shell-v5"] and o["left"] == ["someone-else"]
    assert o["navigated"] == ["https://c.example/ui/"]
    assert o["listeners"] == ["activate", "install"]      # no fetch handler: every request goes to the network


# ------------------------------------------------------------------ C-54: VAPID and the push
def _verify(jwt: str, pub_b64: str) -> dict:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    head, body, sig = jwt.split(".")
    raw = P.b64u_dec(sig)
    assert len(raw) == 64
    pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), P.b64u_dec(pub_b64))
    pub.verify(encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")), f"{head}.{body}".encode(),
               ec.ECDSA(hashes.SHA256()))      # raises when the signature is wrong
    return {"head": json.loads(P.b64u_dec(head)), "claims": json.loads(P.b64u_dec(body))}


def test_c54_vapid_jwt_shape_and_signature():
    value = P.new_private_value()
    assert len(P.b64u_dec(value)) == 32
    priv = P.load_private(value)
    pub = P.public_key_b64(priv)
    assert len(P.b64u_dec(pub)) == 65 and P.b64u_dec(pub)[0] == 4
    jwt = P.vapid_jwt(priv, FCM, "mailto:x@example.org", now=1000.0)
    got = _verify(jwt, pub)
    assert got["head"] == {"typ": "JWT", "alg": "ES256"}
    assert got["claims"] == {"aud": "https://fcm.googleapis.com", "exp": 1000 + P.JWT_TTL_S, "sub": "mailto:x@example.org"}
    assert P.JWT_TTL_S <= 24 * 3600
    h = P.vapid_headers(priv, FCM, now=1000.0)
    assert h["Authorization"].startswith("vapid t=") and h["Authorization"].endswith(", k=" + pub) and h["TTL"] == str(P.PUSH_TTL_S)
    other = P.public_key_b64(P.load_private(P.new_private_value()))
    with pytest.raises(Exception):      # noqa: B017 - cryptography's InvalidSignature
        _verify(jwt, other)
    for bad in ("", "!!", base64.urlsafe_b64encode(b"x" * 31).decode()):
        with pytest.raises(ValueError):
            P.load_private(bad)


def test_c54_endpoint_and_keys_validation():
    assert P.endpoint_error(FCM) is None and P.endpoint_error(MOZ) is None
    assert P.endpoint_error("https://web.push.apple.com/QGx") is None
    for bad in ("http://fcm.googleapis.com/x", "https://evil.example/x", "https://fcm.googleapis.com.evil.example/x", "https://u:p@fcm.googleapis.com/x",
                "https://fcm.googleapis.com:8443/x", "https://127.0.0.1/x", "ftp://fcm.googleapis.com/x", "x" * 2000, 12, None):
        assert P.endpoint_error(bad), bad
    assert P.keys_error(KEYS) is None
    for bad in ({}, {"p256dh": "a b", "auth": "x"}, {"p256dh": "A" * 200, "auth": "x"}, {"p256dh": "A", "auth": "x", "more": "y"}, "k"):
        assert P.keys_error(bad), bad


class Poster:
    def __init__(self, codes=None, error=None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.codes, self.error = codes or {}, error

    def __call__(self, url, headers, timeout=10.0):
        self.calls.append((url, headers))
        if self.error and url in self.error:
            raise self.error[url]
        return self.codes.get(url, 201)


@pytest.fixture
def penv(tmp_path):
    e = Env(tmp_path)
    e.poster = Poster()
    e.mgr.pusher = P.Push(e.store, P.new_private_value(), post=e.poster, clock=e.clock, log=e.lines.append)
    return e


def test_c54_routes_key_subscribe_unsubscribe_auth_csrf_and_cap(penv, tmp_path):
    e = penv
    assert e.get("/api/c/push/key").status_code == 401
    e.login()
    r = e.get("/api/c/push/key")
    assert r.status_code == 200 and r.json()["key"] == e.mgr.pusher.public_key()
    assert e.post("/api/c/push/subscribe", {"endpoint": FCM, "keys": KEYS}, csrf=False).status_code == 403
    for body in ({"endpoint": "http://fcm.googleapis.com/x", "keys": KEYS}, {"endpoint": "https://evil.example/x", "keys": KEYS},
                 {"endpoint": FCM, "keys": {"p256dh": "a b", "auth": "x"}}):
        assert e.post("/api/c/push/subscribe", body).status_code == 400, body
    assert e.post("/api/c/push/subscribe", {"endpoint": FCM}).status_code == 422
    r = e.post("/api/c/push/subscribe", {"endpoint": FCM, "keys": KEYS, "expirationTime": None})
    assert r.status_code == 200 and r.json()["kept"] == 1
    raw = json.dumps(e.backend.d)
    assert FCM not in raw and KEYS["auth"] not in raw      # kept encrypted, like the other secrets
    for i in range(P.MAX_SUBS + 3):
        e.clock.t += 1
        e.post("/api/c/push/subscribe", {"endpoint": f"{MOZ}{i}", "keys": KEYS})
    subs = e.mgr.pusher.subs()
    assert len(subs) == P.MAX_SUBS and subs[-1]["endpoint"] == f"{MOZ}{P.MAX_SUBS + 2}" and FCM not in [s["endpoint"] for s in subs]
    r = e.post("/api/c/push/unsubscribe", {"endpoint": f"{MOZ}{P.MAX_SUBS + 2}"})
    assert r.status_code == 200 and r.json()["removed"] is True and len(e.mgr.pusher.subs()) == P.MAX_SUBS - 1
    assert all(FCM not in ln and MOZ not in ln for ln in e.lines)      # the audit never names an endpoint
    (tmp_path / "off").mkdir()
    off = Env(tmp_path / "off")      # a deploy without the Secret: no push
    off.login()
    assert off.get("/api/c/push/key").status_code == 404
    assert off.post("/api/c/push/subscribe", {"endpoint": FCM, "keys": KEYS}).status_code == 404


def test_c54_the_ready_push_is_sent_and_a_410_drops_that_subscription_and_no_endpoint_is_logged(penv):
    e = penv
    gone = FCM + "gone"
    for ep in (FCM, gone, MOZ):
        e.mgr.pusher.subscribe(ep, KEYS)
    e.poster.codes = {gone: 410}
    e.poster.error = {MOZ: OSError(f"cannot reach {MOZ}")}
    ready_env(e)
    assert e.post("/api/c/start", {"minutes": 5}).status_code == 202
    for _ in range(300):
        if e.mgr.live_state()["state"] == "ready" and len(e.poster.calls) == 3:
            break
        time.sleep(0.02)
    assert e.mgr.live_state()["state"] == "ready"
    for _ in range(100):
        if len(e.mgr.pusher.subs()) == 2:
            break
        time.sleep(0.02)
    assert sorted(u for u, _ in e.poster.calls) == sorted([FCM, gone, MOZ])
    for url, h in e.poster.calls:
        jwt = h["Authorization"].split("t=", 1)[1].split(",", 1)[0]
        assert _verify(jwt, e.mgr.pusher.public_key())["claims"]["aud"] == P.audience(url)
    assert [s["endpoint"] for s in e.mgr.pusher.subs()] == [FCM, MOZ]      # 410: dropped; a network error: kept
    assert any("push: OSError" in ln for ln in e.lines)
    assert all(FCM not in ln and MOZ not in ln and "mozilla" not in ln for ln in e.lines)
    assert e.post("/api/c/stop").status_code == 202
    e.wait_job()


def test_c54_the_net_ready_also_pushes(penv):
    e = penv
    e.mgr.pusher.subscribe(FCM, KEYS)
    e.mgr.set_live(state="warming", url=LIVE_URL, until=e.clock.t + 600, warm_at=e.clock.t)
    e.probes = 5      # the ready check answers
    assert e.mgr._net_ready() is True
    assert [u for u, _ in e.poster.calls] == [FCM]
    e.mgr.pusher = None
    e.mgr.push_ready()      # not configured: nothing, no error


def test_c54_make_vapid_key_creates_once_and_never_prints_and_build_pusher(capsys):
    made: dict = {}
    assert MC.make_vapid_key(put=lambda n, v: made.update({n: v}), exists=lambda n: False) == "created"
    assert list(made) == ["lv-push-vapid"] and list(made["lv-push-vapid"]) == ["LV_VAPID_PRIVATE"]
    value = made["lv-push-vapid"]["LV_VAPID_PRIVATE"]
    assert len(P.b64u_dec(value)) == 32 and value not in capsys.readouterr().out
    assert MC.make_vapid_key(put=lambda n, v: pytest.fail("created twice"), exists=lambda n: True) == "exists"
    assert MC.SECRET_PUSH == P.SECRET_NAME and MC.PUSH_OPT_IN == "LV_PUSH"
    store = SimpleNamespace(get_secret=lambda n: None)
    assert MC.build_pusher(store, {}) is None
    assert MC.build_pusher(store, {"LV_VAPID_PRIVATE": "not-a-key"}) is None
    assert value not in capsys.readouterr().out
    assert MC.build_pusher(store, {"LV_VAPID_PRIVATE": value}).enabled
    src = (ROOT / "scripts" / "modal_control.py").read_text()
    assert "os.environ.get(PUSH_OPT_IN) == \"1\"" in src and "secondlook.control.push" in MC.CHECK_IMPORTS


def test_c54_the_app_subscribes_after_start_and_keeps_the_screen_line_without_push():
    js = (APP / "app.js").read_text()
    assert 'api("push/key")' in js and 'api("push/subscribe"' in js and "userVisibleOnly: true" in js
    assert js.index('await api("start"') < js.index("await subscribePush()")
    assert "Keep this screen open; it chimes when ready." in js and "native() || pushOn ?" in js


# ------------------------------------------------------------------ the dashboard's Stop: lv-live -> lv-control
def test_stop_control_route_checks_the_key_in_constant_time_and_counts_failures(tmp_path):
    e = Env(tmp_path)
    ready_env(e)
    e.mgr.set_live(state="ready", url=LIVE_URL, until=e.clock.t + 600)
    assert e.c.post("/api/c/live_stop").status_code == 403
    for _ in range(3):
        assert e.c.post("/api/c/live_stop", headers={"X-LV-Key": LIVE_KEY + "x"}).status_code == 403
    r = e.c.post("/api/c/live_stop", headers={"X-LV-Key": LIVE_KEY})
    assert r.status_code == 202 and r.json()["state"] == "stopping"
    e.wait_job()
    assert e.mgr.live_state()["state"] == "stopped"
    assert any("live dashboard stop" in ln for ln in e.lines)
    for _ in range(e.cfg.max_tries):
        e.c.post("/api/c/live_stop", headers={"X-LV-Key": "wrong"})
    assert e.c.post("/api/c/live_stop", headers={"X-LV-Key": LIVE_KEY}).status_code == 429      # the login limiter's lock


def live_app(monkeypatch, **kw):
    monkeypatch.delenv("LV_CONTROL_URL", raising=False)
    return L.create_live_app(make_system(), LIVE_KEY, **kw)


def test_stop_from_the_dashboard_reaches_the_control_service(monkeypatch, tmp_path):
    e = Env(tmp_path)
    ready_env(e)
    e.mgr.set_live(state="ready", url=LIVE_URL, until=e.clock.t + 600)
    sent = []

    def post(url, key):      # the control app itself, through its test client
        sent.append(url)
        assert url == "https://lv-control.example/api/c/live_stop"
        return e.c.post("/api/c/live_stop", headers={"X-LV-Key": key}).status_code
    with TestClient(live_app(monkeypatch, control_url="https://lv-control.example/", stop_post=post), base_url=HTTPS) as c:
        assert c.post("/api/stop", headers=ORIGIN).status_code == 401      # signed out
        hdr = {"X-LV-Key": LIVE_KEY, **ORIGIN}
        assert c.post("/api/stop", headers={"X-LV-Key": LIVE_KEY, "Origin": "https://evil.example"}).status_code == 403
        assert c.get("/api/state", headers=hdr).json()["control_url"] == "https://lv-control.example"
        r = c.post("/api/stop", headers=hdr)
        assert r.status_code == 202 and r.json() == {"stopping": True} and len(sent) == 1
    e.wait_job()
    assert e.mgr.live_state()["state"] == "stopped"
    with TestClient(live_app(monkeypatch, control_url="https://lv-control.example", stop_post=lambda u, k: 403), base_url=HTTPS) as c:
        r = c.post("/api/stop", headers={"X-LV-Key": LIVE_KEY, **ORIGIN})
        assert r.status_code == 502 and "SecondLook app" in r.json()["detail"]
    with TestClient(live_app(monkeypatch, stop_post=lambda u, k: pytest.fail("no control URL")), base_url=HTTPS) as c:
        r = c.post("/api/stop", headers={"X-LV-Key": LIVE_KEY, **ORIGIN})
        assert r.status_code == 409 and c.get("/api/state", headers={"X-LV-Key": LIVE_KEY}).json()["control_url"] == ""      # T261: 4.1
    with TestClient(live_app(monkeypatch, control_url="http://plain.example"), base_url=HTTPS) as c:      # https only
        assert c.post("/api/stop", headers={"X-LV-Key": LIVE_KEY, **ORIGIN}).status_code == 409


def test_stop_on_the_dashboard_page():
    html, js = (STATIC / "dash.html").read_text(), (STATIC / "dash.js").read_text()
    assert 'id="stop-btn"' in html and 'id="stop-yes"' in html and 'id="stop-no"' in html and "Stop the live system?" in html
    assert 'api("/api/stop", { method: "POST"' in js and '$v("stop-row").classList.remove("hidden")' in js
    assert 'id="set-app"' in html      # the link to the app stays (no control URL: the only way)


# ------------------------------------------------------------------ C-81: the one-time pairing code
@pytest.fixture
def pclient(monkeypatch):
    with TestClient(live_app(monkeypatch, control_url="https://lv-control.example"), base_url=HTTPS) as c:
        yield c


def make_code(c) -> str:
    r = c.post("/api/pair", headers={"X-LV-Key": LIVE_KEY, **ORIGIN})
    assert r.status_code == 200
    j = r.json()
    assert j["path"] == "/pair#" + j["code"] and len(j["code"]) == 8 and j["ttl_s"] == 120
    return j["code"]


def test_c81_pair_code_signs_a_phone_in_once(pclient):
    c = pclient
    assert c.post("/api/pair", headers=ORIGIN).status_code == 401      # signed out
    assert c.post("/api/pair", headers={"X-LV-Key": LIVE_KEY, "Origin": "https://evil.example"}).status_code == 403
    code = make_code(c)
    phone = TestClient(c.app, base_url=HTTPS)
    page = phone.get("/pair")
    assert page.status_code == 200 and "nonce=" in page.text and code not in page.text and "/auth/pair" in page.text
    assert phone.get("/cam").status_code == 401      # not signed in yet
    assert phone.post("/auth/pair", json={"code": code}).status_code == 403      # no Origin
    assert phone.post("/auth/pair", json={"code": code}, headers={"Origin": "https://evil.example"}).status_code == 403
    r = phone.post("/auth/pair", json={"code": code.lower()}, headers=ORIGIN)
    assert r.status_code == 200 and r.json() == {"ok": True, "to": "/cam"}
    low = r.headers["set-cookie"].lower()
    assert low.startswith(L.SESSION_COOKIE + "=") and "httponly" in low and "samesite=strict" in low and "secure" in low
    assert phone.get("/cam").status_code == 200
    again = TestClient(c.app, base_url=HTTPS)
    r = again.post("/auth/pair", json={"code": code}, headers=ORIGIN)      # single use
    assert r.status_code == 401 and "works once, for 2 minutes" in r.json()["detail"]
    assert code not in json.dumps(c.app.state.pairing.store.d)      # only the hash is kept


def test_c81_a_code_expires_and_wrong_codes_lock(pclient):
    c = pclient
    pairing = c.app.state.pairing
    code = make_code(c)
    real = pairing.clock
    pairing.clock = lambda: real() + 121
    phone = TestClient(c.app, base_url=HTTPS)
    assert phone.post("/auth/pair", json={"code": code}, headers=ORIGIN).status_code == 401
    pairing.clock = real
    good = make_code(c)
    lim = c.app.state.auth.limiter
    for i in range(lim.max_tries):
        r = phone.post("/auth/pair", json={"code": "ZZZZZZZ" + str(i % 8 + 2)}, headers=ORIGIN)
        assert r.status_code in (401, 429)
    assert phone.post("/auth/pair", json={"code": good}, headers=ORIGIN).status_code == 429      # locked: even a good code
    assert phone.post("/auth/pair", content=b"x" * 5000, headers=ORIGIN).status_code == 413


def test_c81_the_dashboard_qr_carries_the_code_and_keeps_the_app_link_as_fallback():
    js = (STATIC / "dash.js").read_text()
    assert 'api("/api/pair", { method: "POST" })' in js and 'location.origin + "/pair#" + j.code' in js
    assert ("Scan with the phone's camera. The camera page opens already signed in. The code works once, for 2 minutes.") in js
    assert "catch (e) { showFallbackQr(); }" in js and 'controlUrl.replace(/\\/+$/, "") + "/app/?open=cam"' in js
    assert L.PAIR_PAGE.count("location.hash") == 1 and "history.replaceState" in L.PAIR_PAGE      # the code leaves the address bar


# ------------------------------------------------------------------ "Waiting for P1 to come back into view."
def test_waiting_rules_are_named_in_the_status_and_on_both_pages(monkeypatch):
    system = make_system()
    system.loop.items = [SimpleNamespace(label="drinking", scope="P1", question="q"), SimpleNamespace(label="waving", scope="everyone", question="q")]
    system.loop.waiting = lambda: ["P1"]
    live = L.Live(system, LIVE_KEY, None)
    assert live.watch_list() == [{"label": "drinking", "scope": "P1", "waiting": True}, {"label": "waving"}]
    system.loop.waiting = list
    assert live.watch_list()[0] == {"label": "drinking", "scope": "P1"}
    del system.loop.waiting      # a loop without the method: no line
    assert "waiting" not in live.watch_list()[0]
    js, cam = (STATIC / "dash.js").read_text(), (STATIC / "cam.html").read_text()
    assert "w.waiting === true" in js and "waitingText(scope)" in js and "renderRuleList(m.watch)" in cam


@needs_node
def test_waiting_line_text_on_both_pages():
    dash = block((STATIC / "dash.js").read_text(), "t213 helpers")
    cam = block((STATIC / "cam.html").read_text(), "t213 helpers")
    code = ("const vm = require('vm'), fs = require('fs'); const s = JSON.parse(fs.readFileSync(0, 'utf8'));"
            "const a = {}; vm.createContext(a); vm.runInContext(s.dash + ';this.w=waitingText;', a);"
            "const b = { navigator: {} }; vm.createContext(b); vm.runInContext(s.cam + ';this.r=ruleLines;', b);"
            "console.log(JSON.stringify([a.w('P1'), b.r([{label:'drinking',scope:'P1',waiting:true},{label:'waving'}])]));")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"dash": dash, "cam": cam}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["Waiting for P1 to come back into view.",
                                    ["P1: drinking - Waiting for P1 to come back into view.", "waving"]]


# ------------------------------------------------------------------ a page with locked sound reports it (C-32 server side: T243)
VOICE_LOCK = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = { setTimeout, clearTimeout, AbortController, Blob }; vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const V = ctx.LVVoice; const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const synth = { getVoices: () => [], cancel() {}, speak(u) { if (u.text) setTimeout(() => u.onend && u.onend(), 5); } };
class Utt { constructor(t) { this.text = t; } }
(async () => {
  const seen = []; let tapped = false, refuse = true;
  const v = V.configure({ enabled: true, gesture: () => tapped, audioContext: () => null, storage: null, onLock: (on) => seen.push(on),
    fetch: () => Promise.resolve({ ok: true, arrayBuffer: () => Promise.resolve(new ArrayBuffer(8)) }),
    Audio: class { constructor() {} play() { if (refuse) { const e = new Error('no'); e.name = 'NotAllowedError'; return Promise.reject(e); } setTimeout(() => this.onended && this.onended(), 5); return Promise.resolve(); } pause() {} },
    URL: { createObjectURL: () => 'blob:1', revokeObjectURL: () => {} }, speechSynthesis: synth, SpeechSynthesisUtterance: Utt });
  const out = {};
  out.open = v.checkLock();                 // the socket opened: sound wanted, no tap yet
  out.speakLocked = v.speak('one');
  tapped = true; v.unlock();                // a tap
  out.afterTap = seen.slice();
  v.speak('two'); await sleep(80);          // play() refused all the same
  out.refused = seen.slice();
  refuse = false; v.speak('three'); await sleep(80);
  out.played = seen.slice();
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_sound_locked_is_reported_by_the_voice_and_cleared_when_sound_plays():
    r = subprocess.run([NODE, "-e", VOICE_LOCK], input=json.dumps({"js": (STATIC / "voice_out.js").read_text()}), capture_output=True,
                       text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["open"] is True and o["speakLocked"] is False
    assert o["afterTap"] == [True, False]
    assert o["refused"] == [True, False, True]
    assert o["played"] == [True, False, True, False]


def test_sound_locked_is_sent_on_both_sockets():
    js, cam = (STATIC / "dash.js").read_text(), (STATIC / "cam.html").read_text()
    for src in (js, cam):
        # T261: one sender per page (T250's reportSound); the voice's lock (T251) feeds it
        assert 'ws.send(JSON.stringify({ type: "sound", locked })); sentLocked = locked;' in src and "onLock: () => reportSound()" in src
        assert "speaker.checkLock()" in src and "sendSoundLock" not in src


def _wait(pred, s=3.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_sound_locked_page_is_passed_over_by_the_server(monkeypatch):
    app = live_app(monkeypatch)
    live = app.state.live
    hdr = {"X-LV-Key": LIVE_KEY}
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers=hdr) as d1, c.websocket_connect("/ws/events", headers=hdr) as d2:
        assert _wait(lambda: len(live.dashboards) == 2)
        d1.send_text(json.dumps({"type": "sound", "locked": True}))
        assert _wait(lambda: sum(x.sound_locked for x in live.dashboards) == 1)
        locked = next(x for x in live.dashboards if x.sound_locked)
        for x in live.dashboards:
            x.touched = time.monotonic() + (100 if x is locked else 0)      # the locked one was used last
        assert live.speaker() is not locked
        d1.send_text(json.dumps({"type": "sound", "locked": False}))
        assert _wait(lambda: not any(x.sound_locked for x in live.dashboards))
        assert live.speaker() is locked
        with c.websocket_connect("/ws/cam", headers=hdr) as cam:
            cam.send_text(json.dumps({"type": "hello", "device": "phone"}))
            cam.send_text(json.dumps({"type": "sound", "locked": True}))
            assert _wait(lambda: live.phone is not None and live.phone.sound_locked)
            assert live.speaker() is not live.phone
        del d2


# ------------------------------------------------------------------ only the spoken sentence is pre-synthesised
def test_presynthesis_is_exactly_the_spoken_alert_sentences():
    system = make_system()
    system.loop.items = [SimpleNamespace(label="waving", scope="everyone", question="q"), SimpleNamespace(label="opens the door", scope="P1", question="q"),
                         SimpleNamespace(label="drinking", scope="P2", question="q"), SimpleNamespace(label="sitting", scope="everyone", question="q")]
    live = L.Live(system, LIVE_KEY, None)
    live.labels.visible = lambda: {"P3": 3, "P4": 4}
    texts = live.likely_alert_texts()
    spoken = []
    for w in system.loop.items:      # the alert as the loop emits it (loop._who: a person only for a scoped rule), then as the pages get it
        ev = {"type": "alert", "t": 1.0, "label": w.label, "p_yes": 0.9, **({} if w.scope == "everyone" else {"person": w.scope})}
        spoken.append(speech.alert_text(live.normalise_alert(ev)))
    assert texts == spoken == ["Someone is waving", "P1: opens the door", "P2 is drinking", "Someone is sitting"]
    assert not any(t.startswith(("P3", "P4", "everyone")) for t in texts)

