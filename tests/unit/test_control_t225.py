"""T225: lv-control: auth, sessions, CSRF, rate limit, encrypted store, jobs (fake Modal runner), handoff, headers."""
import base64
import hmac
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from secondlook.control import auth, handoff, headers
from secondlook.control import config as CC
from secondlook.control import jobs as J
from secondlook.control import runner as R
from secondlook.control import store as ST
from secondlook.control.jobs import Manager
from secondlook.control.server import create_control_app

LIVE_KEY = "live-key-" + "k" * 30
TOKEN_ID, TOKEN_SECRET = "ak-TESTid0123456789", "as-" + "goodSECRET0123456789"  # built from parts: the HF export secret scan must not see a token-shaped literal
HF_TOKEN = "hf_goodTOKEN0123456789"
FERNET_KEY = base64.urlsafe_b64encode(b"0" * 32).decode()
LIVE_URL = "https://lv-live--web.modal.run"
SECRETS = (LIVE_KEY, TOKEN_ID, TOKEN_SECRET, HF_TOKEN, FERNET_KEY)


class FakeCipher:
    """A stand-in with Fernet's two methods, used when `cryptography` is not installed (the real one is used when it is)."""

    def encrypt(self, b: bytes) -> bytes:
        return base64.urlsafe_b64encode(b[::-1])

    def decrypt(self, b: bytes) -> bytes:
        return base64.urlsafe_b64decode(b)[::-1]


try:
    import cryptography  # noqa: F401
    CIPHER = None
except ImportError:
    CIPHER = FakeCipher()


class FakeRunner(R.Runner):
    def __init__(self) -> None:
        self.calls: list = []
        self.spend_value = {"used": 10.0}      # T241: the budget (50, ready_env) is the Manager's: 40 left
        self.spend_since: list = []
        self.spend_error = None
        self.progress: dict | None = None      # T241 (C-58): what lv-live's start-up Dict holds
        self.stop_envs: list[dict] = []
        self.control_envs: list[dict] = []      # T302: deploy_control's account env
        self.verified_envs: list = []           # T302: the environment verify_account was given
        self.deployed = True
        self.block_deploy: threading.Event | None = None
        self.tests = {"passed": 12, "failed": 0, "failing": []}
        self.account_secrets: dict[str, dict] = {}      # what the fake account holds

    def verify_account(self, token_id, token_secret, environment=None):
        self.calls.append("verify_account")
        self.verified_envs.append(environment)
        if environment == "absent":
            raise R.AccountError(f"the Modal environment {environment} does not exist on this account")
        if not token_secret.startswith("as-good"):
            raise R.AccountError("Modal did not accept this token pair")
        return "ws-" + token_id[-4:]

    def verify_hf(self, token):
        if not token.startswith("hf_good"):
            raise R.AccountError("Hugging Face did not accept this token")
        return "example-user"

    def spend(self, env, since=None):
        self.spend_since.append(since)
        if self.spend_error:
            raise self.spend_error
        return dict(self.spend_value)

    def create_secrets(self, env, secrets, log):
        self.calls.append(("secrets", sorted(secrets)))
        log(f"secret created with {secrets['lv-hf']['HF_TOKEN']}")      # a runner that leaks: the manager must scrub it

    def create_missing_secrets(self, env, secrets, log):
        self.calls.append(("missing", sorted(secrets)))
        made = [n for n in sorted(secrets) if n not in self.account_secrets]
        for n in made:
            self.account_secrets[n] = dict(secrets[n])
        return made

    def create_volumes(self, env, log):
        self.calls.append("volumes")

    def create_dicts(self, env, log):      # T302
        self.calls.append("dicts")

    def deploy_control(self, env, log):      # T302: the last step of a good Setup
        self.calls.append("deploy_control")
        self.control_envs.append(dict(env))

    def restore(self, env, log):
        self.calls.append("restore")

    def is_deployed(self, env):
        return self.deployed

    def fetch_weights(self, hf_token, log):
        self.calls.append("weights")
        log(f"weights fetched with {hf_token}")      # a runner that leaks: the manager must scrub it

    def deploy(self, env, log, cancel=None):
        self.calls.append("deploy")
        if self.block_deploy is not None:
            for _ in range(500):
                if self.block_deploy.is_set() or (cancel is not None and cancel.is_set()):
                    break
                time.sleep(0.01)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("the deploy of lv-live was stopped")
        self.deployed = True

    def start_progress(self, env):
        return self.progress

    def run_unit_tests(self, env, log):
        self.calls.append("tests")
        return self.tests

    def live_url(self, env):
        return LIVE_URL

    def warm(self, env, log):
        self.calls.append("warm")

    def stop(self, env, log):
        self.calls.append("stop")
        self.stop_envs.append(dict(env))


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def fast_cfg(**kw) -> CC.ControlCfg:
    return CC.ControlCfg(**{"ready_poll_s": 0.01, "ready_timeout_s": 5.0, "spend_cache_s": 0.0, "beat_s": 0.05, "beat_stale_s": 120.0, **kw})


class Env:
    def __init__(self, tmp_path, cfg=None, probe=None, clock=None, wait=None) -> None:
        self.clock = clock or Clock()
        self.cfg = cfg or fast_cfg()
        self.backend = ST.FileBackend(tmp_path / "state.json")
        self.store = ST.Store(self.backend, FERNET_KEY, cipher=CIPHER)
        self.runner = FakeRunner()
        self.lines: list[str] = []
        self.probes = 0

        def default_probe(url, key):
            self.probes += 1
            assert key == LIVE_KEY
            return self.probes >= 2
        self.notified: list[tuple[str, str]] = []      # T237: POST /api/stopping to a ready lv-live (a fake: no network in the tests)

        def notify(url, key):
            self.notified.append((url, key))
            return True
        self.mgr = Manager(self.store, self.runner, self.cfg, LIVE_KEY, probe=probe or default_probe, clock=self.clock, wait=wait,
                           log_sink=self.lines.append, notify=notify)
        self.app = create_control_app(self.mgr, LIVE_KEY, self.cfg, clock=self.clock)
        self.c = TestClient(self.app, base_url="https://testserver")
        self.csrf = ""
        self.bodies: list[str] = []

    def req(self, method, url, **kw):
        r = self.c.request(method, url, **kw)
        self.bodies.append(r.text + str(dict(r.headers)))
        return r

    def login(self, client=None, ip=None):
        c = client or self.c
        r = c.post("/api/c/login", json={"key": LIVE_KEY}, headers={"x-forwarded-for": ip} if ip else {})
        assert r.status_code == 200, r.text
        self.csrf = r.json()["csrf"]
        return r

    def post(self, url, json_=None, csrf=True):
        return self.req("POST", url, json=json_ if json_ is not None else {}, headers={"x-lv-csrf": self.csrf} if csrf else {})

    def get(self, url):
        return self.req("GET", url)

    def wait_job(self):
        self.mgr.join(10)
        assert self.mgr._job is None


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def ready_env(env):
    env.login()
    assert env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET}).status_code == 200
    assert env.post("/api/c/hf", {"token": HF_TOKEN}).status_code == 200
    assert env.post("/api/c/budget", {"usd": 50}).status_code == 200      # T241 (C-66): the budget is set in Settings


# ------------------------------------------------------------------ auth, sessions, CSRF

def test_login_cookie_flags_and_session_id(env):
    r = env.login()
    cookie = r.headers["set-cookie"]
    low = cookie.lower()
    assert "httponly" in low and "secure" in low and "samesite=strict" in low and "path=/" in low and "max-age=2592000" in low
    sid = cookie.split(";")[0].split("=", 1)[1]
    assert len(sid) >= 43      # 32 random bytes, url-safe base64: 256 bits
    assert r.headers["cache-control"] == "no-store"
    assert env.backend.d["j:sessions"].count(sid) == 0      # only the hash of the id is stored


def test_wrong_key_and_constant_time_compare(env, monkeypatch):
    seen = []
    real = hmac.compare_digest

    def spy(a, b):
        seen.append((a, b))
        return real(a, b)
    monkeypatch.setattr(auth.hmac, "compare_digest", spy)
    assert env.c.post("/api/c/login", json={"key": "nope"}).status_code == 401
    assert env.c.post("/api/c/login", json={"key": LIVE_KEY}).status_code == 200
    assert len(seen) >= 2 and all(isinstance(a, bytes) for a, _ in seen)
    assert not auth.key_ok("", "") and not auth.key_ok("a", None)


def test_brute_force_locks_the_client_then_expires(env):
    t = [0.0]
    env.app.state.limiter.clock = lambda: t[0]
    for _ in range(5):
        assert env.c.post("/api/c/login", json={"key": "bad"}).status_code == 401
    r = env.c.post("/api/c/login", json={"key": LIVE_KEY})      # locked: even the right key is refused
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 800
    t[0] += 901
    assert env.c.post("/api/c/login", json={"key": LIVE_KEY}).status_code == 200


def test_rate_limit_is_per_client_and_uses_the_last_forwarded_address(env):
    for i in range(5):
        env.c.post("/api/c/login", json={"key": "bad"}, headers={"x-forwarded-for": f"6.6.6.{i}, 9.9.9.9"})      # the claimed first entry varies
    assert env.c.post("/api/c/login", json={"key": LIVE_KEY}, headers={"x-forwarded-for": "1.2.3.4, 9.9.9.9"}).status_code == 429
    assert env.c.post("/api/c/login", json={"key": LIVE_KEY}, headers={"x-forwarded-for": "1.2.3.4, 8.8.8.8"}).status_code == 200


def test_rate_limiter_window_forgets_old_failures():
    t = [0.0]
    lim = auth.RateLimiter(3, 60.0, 900.0, clock=lambda: t[0])
    lim.fail("a")
    lim.fail("a")
    t[0] = 61.0
    lim.fail("a")
    assert lim.retry_after("a") == 0.0
    lim.ok("a")


@pytest.mark.parametrize("url", ["/api/c/status", "/api/c/events", "/api/c/audit", "/api/c/sessions", "/api/c/me"])
def test_get_routes_need_a_session(env, url):
    assert env.c.get(url).status_code == 401


@pytest.mark.parametrize("url", ["/api/c/logout", "/api/c/logout_all", "/api/c/account", "/api/c/hf", "/api/c/setup", "/api/c/start", "/api/c/stop",
                                 "/api/c/extend", "/api/c/pair", "/api/c/budget"])
def test_post_routes_need_the_csrf_header(env, url):
    assert env.c.post(url, json={}).status_code == 401      # no session
    env.login()
    assert env.c.post(url, json={}).status_code == 403      # session, no CSRF header
    assert env.c.post(url, json={}, headers={"x-lv-csrf": "wrong"}).status_code == 403
    assert env.c.post(url, json={}, headers={"x-lv-csrf": env.csrf}).status_code not in (401, 403)


def test_expired_session(tmp_path):
    e = Env(tmp_path)
    e.login()
    assert e.get("/api/c/status").status_code == 200
    e.clock.t += 30 * 86400 + 1
    assert e.get("/api/c/status").status_code == 401
    assert e.post("/api/c/stop").status_code == 401


def test_logout_logout_all_and_session_list(tmp_path):
    e = Env(tmp_path)
    e.login()
    other = TestClient(e.app, base_url="https://testserver")
    other.post("/api/c/login", json={"key": LIVE_KEY}, headers={"user-agent": "phone"})
    rows = e.get("/api/c/sessions").json()["sessions"]
    assert len(rows) == 2 and sum(r["current"] for r in rows) == 1
    assert {"id", "created", "seen", "expires", "client", "current"} == set(rows[0])
    assert "csrf" not in e.bodies[-1] and e.c.cookies.get(auth.COOKIE) not in e.bodies[-1]
    r = e.post("/api/c/logout")
    assert r.status_code == 200 and "max-age=0" in r.headers["set-cookie"].lower()
    assert e.get("/api/c/status").status_code == 401      # the old cookie is dead on the server too
    assert other.get("/api/c/status").status_code == 200
    csrf = other.get("/api/c/me").json()["csrf"]
    assert other.post("/api/c/logout_all", json={}, headers={"x-lv-csrf": csrf}).json()["revoked"] == 1
    assert other.get("/api/c/status").status_code == 401


def test_session_cap_drops_the_oldest(tmp_path):
    e = Env(tmp_path, cfg=fast_cfg(max_sessions=2))
    first = TestClient(e.app, base_url="https://testserver")
    first.post("/api/c/login", json={"key": LIVE_KEY})
    e.clock.t += 1
    for _ in range(2):
        e.clock.t += 1
        TestClient(e.app, base_url="https://testserver").post("/api/c/login", json={"key": LIVE_KEY})
    assert first.get("/api/c/status").status_code == 401


# ------------------------------------------------------------------ store

def test_store_is_encrypted_and_reads_back(tmp_path):
    st = ST.Store(ST.FileBackend(tmp_path / "s.json"), FERNET_KEY, cipher=CIPHER)
    st.set_account(TOKEN_ID, TOKEN_SECRET, "ws1")
    st.put_secret(ST.HF, HF_TOKEN)
    raw = (tmp_path / "s.json").read_text()
    assert TOKEN_SECRET not in raw and TOKEN_ID not in raw and HF_TOKEN not in raw
    assert oct((tmp_path / "s.json").stat().st_mode & 0o777) == "0o600"
    st2 = ST.Store(ST.FileBackend(tmp_path / "s.json"), FERNET_KEY, cipher=CIPHER)
    assert st2.account()["token_secret"] == TOKEN_SECRET and st2.get_secret(ST.HF) == HF_TOKEN
    assert st2.account_public() == {"workspace": "ws1", "token_hint": TOKEN_ID[-4:], "verified": True, "hf_ok": True}


def test_store_needs_a_key():
    with pytest.raises(ValueError, match="LV_CONTROL_KEY"):
        ST.Store(ST.MemoryBackend(), "")


def test_real_fernet_key_checks():
    pytest.importorskip("cryptography", reason="cryptography is not installed here (pipx inject torch cryptography)")
    with pytest.raises(ValueError, match="Fernet"):
        ST.Store(ST.MemoryBackend(), "not-a-key")
    from cryptography.fernet import Fernet
    st = ST.Store(ST.MemoryBackend(), Fernet.generate_key())
    plain = "plain-secret-value-" + "z" * 24  # long enough not to occur in base64 ciphertext by chance
    st.put_secret("x", plain)
    assert plain not in st.b.get("s:x") and st.get_secret("x") == plain
    other = ST.Store(st.b, Fernet.generate_key())
    with pytest.raises(ValueError, match="cannot be decrypted"):
        other.get_secret("x")


def test_scrub_masks_values_and_token_shapes():
    out = ST.scrub(f"a {TOKEN_SECRET} b ak-ABCDEFGH1234 c hf_abcdefgh1234 d", [TOKEN_SECRET])
    assert TOKEN_SECRET not in out and "ak-ABC" not in out and "hf_abc" not in out and out.count("***") == 3


def test_modal_dict_backend_with_a_dict_like():
    class D(dict):
        def put(self, k, v):
            self[k] = v
    b = ST.DictBackend("x", modal_dict=D())
    b.put("a", "1")
    assert b.get("a") == "1"
    b.delete("a")
    b.delete("a")
    assert b.get("a") is None


# ------------------------------------------------------------------ account, setup, start, stop

def test_account_verified_before_it_is_stored_and_old_one_kept(env):
    env.login()
    assert env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": "as-BAD00000000000"}).status_code == 400
    assert env.get("/api/c/status").json()["account"]["verified"] is False
    r = env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET})
    assert r.json()["account"] == {"workspace": "ws-" + TOKEN_ID[-4:], "token_hint": TOKEN_ID[-4:], "verified": True, "hf_ok": False}
    bad = env.post("/api/c/account", {"token_id": "ak-OTHER00000001", "token_secret": "as-BAD00000000000"})
    assert bad.status_code == 400
    assert env.store.account()["token_id"] == TOKEN_ID      # the old pair stays until a new one verifies
    ok = env.post("/api/c/account", {"token_id": "ak-OTHER00000001", "token_secret": "as-good0000000000"})
    assert ok.status_code == 200 and env.store.account()["token_id"] == "ak-OTHER00000001"
    assert env.post("/api/c/account", {"token_id": "x", "token_secret": "y"}).status_code == 400


def test_hf_token_needs_to_verify(env):
    env.login()
    assert env.post("/api/c/hf", {"token": "hf_badbadbad000"}).status_code == 400
    assert env.store.get_secret(ST.HF) is None
    assert env.post("/api/c/hf", {"token": HF_TOKEN}).json() == {"user": "example-user", "verified": True}


def test_setup_runs_all_steps_and_reports_tests(env):
    ready_env(env)
    assert env.post("/api/c/setup").status_code == 202
    env.wait_job()
    names = [c if isinstance(c, str) else c[0] for c in env.runner.calls if c != "verify_account"]
    # T302: + the Dicts, and lv-control deployed last (after the stop)
    assert names == ["secrets", "missing", "volumes", "dicts", "weights", "restore", "deploy", "tests", "stop", "deploy_control"]
    assert HF_TOKEN not in json.dumps(env.get("/api/c/status").json()) + json.dumps(env.mgr.events_since(0))
    st = env.get("/api/c/status").json()["setup"]
    assert st["state"] == "done" and st["tests"]["passed"] == 12 and st["tests"]["failed"] == 0 and st["last_run"]
    assert [a["what"] for a in env.mgr.audit_tail()][-2:] == ["setup", "setup"]


def test_setup_reports_the_new_accounts_control_address(env):
    """Setup on another Modal account deploys that account's lv-control; its address is in the setup state, so the app can offer it
    ("Use it on this phone" in the Android app)."""
    ready_env(env)
    url = "https://newws--lv-control-serve.us-east.modal.run"
    plain = env.runner.deploy_control
    env.runner.deploy_control = lambda e, log: (plain(e, log), url)[1]
    assert env.post("/api/c/setup").status_code == 202
    env.wait_job()
    st = env.get("/api/c/status").json()["setup"]
    assert st["state"] == "done" and st["control_url"] == url
    assert R.control_url_in(["├── Created web function serve => " + url, "done"]) == url
    assert R.control_url_in(["https://ws--lv-live-web.modal.run"]) is None


def test_setup_creates_confirm_and_face_secrets_only_when_absent(env):
    ready_env(env)
    env.post("/api/c/setup")
    env.wait_job()
    held = env.runner.account_secrets
    assert sorted(held) == ["lv-confirm-token", "lv-control-key", "lv-face-key", "lv-memory-key"]      # T302: + lv-control-key; T305: + lv-memory-key
    assert len(base64.urlsafe_b64decode(held["lv-memory-key"]["LV_MEMORY_KEY"])) == 32      # T305: an AES-256 key
    face = held["lv-face-key"]["LV_FACE_KEY"]
    assert len(base64.urlsafe_b64decode(face)) == 32                      # a Fernet key
    assert len(base64.urlsafe_b64decode(held["lv-confirm-token"]["LV_CONFIRM_TOKEN"] + "=")) >= 32
    before = {k: dict(v) for k, v in held.items()}
    env.post("/api/c/setup")                                                # a re-run on the same account keeps both
    env.wait_job()
    assert env.runner.account_secrets == before
    assert env.get("/api/c/status").json()["setup"]["state"] == "done"
    logs = json.dumps(env.get("/api/c/status").json())
    assert face not in logs and held["lv-confirm-token"]["LV_CONFIRM_TOKEN"] not in logs
    held.pop("lv-confirm-token")                                            # only the missing one is made again
    env.post("/api/c/setup")
    env.wait_job()
    assert env.runner.account_secrets["lv-face-key"] == before["lv-face-key"]
    assert "lv-confirm-token" in env.runner.account_secrets


def test_subprocess_runner_missing_secrets_reports_created_names_only():
    seen = {}

    class P:
        def __init__(self, argv, env=None, **kw):
            seen.update(argv=argv, env=env)
            self.stdout = iter(["secret lv-confirm-token exists, kept\n", "secret lv-face-key created\n"])

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0
    lines: list[str] = []
    payload = {"lv-confirm-token": {"LV_CONFIRM_TOKEN": "c" * 40}, "lv-face-key": {"LV_FACE_KEY": FERNET_KEY}}
    made = R.SubprocessRunner(popen=P).create_missing_secrets({"MODAL_TOKEN_ID": TOKEN_ID, "MODAL_TOKEN_SECRET": TOKEN_SECRET}, payload, lines.append)
    assert made == ["lv-face-key"] and FERNET_KEY not in " ".join(seen["argv"]) + "\n".join(lines)
    assert json.loads(seen["env"]["LV_CHILD_PAYLOAD"]) == payload


def test_setup_reports_failing_tests_and_still_stops(env):
    ready_env(env)
    env.runner.tests = {"passed": 3, "failed": 2, "failing": ["tests/unit/test_a.py::t1", "tests/unit/test_b.py::t2"]}
    env.post("/api/c/setup")
    env.wait_job()
    st = env.mgr.setup_state()
    assert st["state"] == "failed" and st["tests"]["failed"] == 2 and "tests/unit/test_a.py::t1" in st["tests"]["failing"]
    assert env.runner.calls[-1] == "stop"


def test_setup_needs_account_and_hf_token(env):
    env.login()
    assert env.post("/api/c/setup").status_code == 409
    env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET})
    r = env.post("/api/c/setup")
    assert r.status_code == 409 and "Hugging Face" in r.json()["detail"]


@pytest.mark.parametrize("url", ["/api/c/setup", "/api/c/start"])
def test_cost_guard_refuses_below_three_dollars(env, url):
    ready_env(env)
    env.runner.spend_value = {"used": 47.01}      # of the budget of 50
    r = env.post(url)
    assert r.status_code == 402 and "2.99" in r.json()["detail"]
    assert env.runner.calls == ["verify_account"] and env.mgr._job is None
    env.runner.spend_value = {"used": 47.0 if url == "/api/c/setup" else 44.5}
    assert env.post(url).status_code == 202
    env.mgr.cancel.set()
    env.wait_job()


def test_cost_guard_fails_closed_when_the_spend_cannot_be_read(env):
    ready_env(env)
    env.runner.spend_error = RuntimeError("billing down")
    assert env.post("/api/c/start", {"minutes": 5}).status_code == 503
    assert env.post("/api/c/setup").status_code == 503
    assert env.get("/api/c/status").status_code == 200      # a status call still answers


def test_one_job_at_a_time(env):
    ready_env(env)
    env.runner.block_deploy = threading.Event()
    assert env.post("/api/c/setup").status_code == 202
    for url in ("/api/c/setup", "/api/c/start"):
        assert env.post(url).status_code == 409
    assert env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET}).status_code == 409
    env.runner.block_deploy.set()
    env.wait_job()
    assert env.post("/api/c/setup").status_code == 202
    env.wait_job()


def test_start_ready_handoff_and_auto_stop(tmp_path):
    clock = Clock()
    e = Env(tmp_path, clock=clock, cfg=fast_cfg(ready_timeout_s=1e6), wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    ready_env(e)
    assert e.post("/api/c/start", {"minutes": 1}).status_code == 202
    e.wait_job()
    names = [c for c in e.runner.calls if isinstance(c, str)]
    assert names[-2:] == ["warm", "stop"] and "deploy" not in names      # deployed already; auto-stop at the end
    kinds = [ev["type"] for ev in e.mgr.events_since(0)]
    assert "ready" in kinds and kinds.index("ready") < len(kinds) - 1
    live = e.mgr.live_state()
    assert live["state"] == "stopped" and e.probes >= 2
    assert [a["result"] for a in e.mgr.audit_tail() if a["what"] == "start"][-1] == "ended: auto-stop"


def test_start_deploys_when_needed_and_rejects_bad_minutes(env):
    ready_env(env)
    for bad in (0, 241, "5", True):
        assert env.post("/api/c/start", {"minutes": bad}).status_code in (400, 422)
    env.runner.deployed = False
    assert env.post("/api/c/start", {"minutes": 5}).status_code == 202
    for _ in range(300):
        if env.mgr.live_state()["state"] == "ready":
            break
        time.sleep(0.02)
    assert env.mgr.live_state()["state"] == "ready" and "deploy" in env.runner.calls
    assert env.runner.calls.index("weights") < env.runner.calls.index("deploy")      # the weights first
    assert env.get("/api/c/status").json()["live"]["url"] == LIVE_URL
    assert env.post("/api/c/stop").status_code == 202
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopped" and env.runner.calls[-1] == "stop"


def test_start_that_never_gets_ready_stops(tmp_path):
    clock = Clock()
    e = Env(tmp_path, probe=lambda url, key: False, cfg=fast_cfg(ready_timeout_s=50.0), clock=clock,
            wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    ready_env(e)
    e.post("/api/c/start", {"minutes": 5})
    e.wait_job()
    assert e.mgr.live_state()["state"] == "stopped" and e.runner.calls[-1] == "stop"
    assert any("not ready in time" in line for line in e.lines)


def test_stop_without_a_running_job_and_reaper(env):
    ready_env(env)
    env.mgr.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 3600)
    assert env.mgr.reap() is False      # still inside its period
    env.clock.t += 3601
    assert env.mgr.reap() is True      # the scheduled function stops it
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopped" and env.runner.calls[-1] == "stop"
    assert env.mgr.reap() is False
    env.mgr.set_live(state="warming", url=LIVE_URL, until=env.clock.t + 3600)
    assert env.post("/api/c/stop").status_code == 202
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopped"


def test_events_stream_has_progress_and_ready(env):
    ready_env(env)
    env.post("/api/c/start", {"minutes": 5})
    for _ in range(300):
        if env.mgr.live_state()["state"] == "ready":
            break
        time.sleep(0.02)
    r = env.c.get("/api/c/events?wait=0")
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "event: state" in r.text and "event: ready" in r.text and "event: log" in r.text
    last = [ln for ln in r.text.splitlines() if ln.startswith("id: ")][-1][4:]
    assert env.c.get("/api/c/events?wait=0", headers={"last-event-id": last}).text.count("event: log") == 0
    env.post("/api/c/stop")
    env.wait_job()


# ------------------------------------------------------------------ no secret leaves

def test_no_response_log_audit_or_event_contains_a_stored_secret(env, capsys):
    ready_env(env)
    env.post("/api/c/setup")
    env.wait_job()
    env.post("/api/c/start", {"minutes": 1})
    for _ in range(300):
        if env.mgr.live_state()["state"] == "ready":
            break
        time.sleep(0.02)
    env.get("/api/c/status")
    env.get("/api/c/audit")
    env.get("/api/c/sessions")
    env.get("/api/c/handoff?to=dash")
    env.c.get("/api/c/events?wait=0")
    env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": "as-BAD00000000000"})
    env.post("/api/c/stop")
    env.wait_job()
    out = capsys.readouterr()
    blob = "\n".join(env.bodies + env.lines + [out.out, out.err, json.dumps(env.mgr.audit_tail()), json.dumps(env.mgr.events_since(0))])
    for s in (LIVE_KEY, TOKEN_ID, TOKEN_SECRET, HF_TOKEN, FERNET_KEY, "as-BAD00000000000"):
        assert s not in blob, f"a secret value leaked: {s[:6]}..."
    assert any("secret created with ***" in line for line in env.lines)      # the leaky fake runner line was scrubbed
    assert (TOKEN_ID[-4:]) in env.get("/api/c/status").text


def test_unexpected_error_hides_details(env):
    ready_env(env)

    def boom():
        raise RuntimeError(f"secret {TOKEN_SECRET} in message")
    env.mgr.status = boom
    r = TestClient(env.app, base_url="https://testserver", raise_server_exceptions=False)
    r.cookies.update(env.c.cookies)
    out = r.get("/api/c/status")
    assert out.status_code == 500 and TOKEN_SECRET not in out.text and out.json() == {"detail": "internal error"}
    assert not any(TOKEN_SECRET in line for line in env.lines)


# ------------------------------------------------------------------ handoff and headers

def test_handoff_token_is_signed_young_and_single_use():
    seen = handoff.Seen()
    tok = handoff.make_token(LIVE_KEY, "sid-1", "cam", 60.0, now=1000.0)
    assert "sid-1" not in tok
    assert handoff.verify_token(LIVE_KEY, tok, seen, now=1030.0) == ("cam", handoff.sid_hash("sid-1"))
    assert handoff.verify_token(LIVE_KEY, tok, seen, now=1031.0) is None      # used once
    t2 = handoff.make_token(LIVE_KEY, "sid-1", "dash", 60.0, now=1000.0)
    assert handoff.verify_token(LIVE_KEY, t2, handoff.Seen(), now=1061.0) is None      # older than 60 s
    assert handoff.verify_token("other-key", t2, handoff.Seen(), now=1001.0) is None
    parts = t2.split(".")
    parts[3] = "cam"
    assert handoff.verify_token(LIVE_KEY, ".".join(parts), handoff.Seen(), now=1001.0) is None      # target changed
    assert handoff.verify_token(LIVE_KEY, "garbage", handoff.Seen()) is None
    with pytest.raises(ValueError):
        handoff.make_token(LIVE_KEY, "s", "admin")


def test_handoff_page_posts_a_form_and_keeps_the_token_out_of_urls(env):
    ready_env(env)
    r = env.c.get("/api/c/handoff?to=cam", follow_redirects=False, headers={"sec-fetch-mode": "navigate"})      # T241/T247 (C-57): a page load while lv-live is not running: back to the app
    assert r.status_code == 303 and r.headers["location"] == "/ui/?open=cam"
    env.mgr.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 600)
    assert env.get("/api/c/handoff?to=x").status_code == 400
    r = env.get("/api/c/handoff?to=dash")
    assert r.status_code == 200 and "location" not in r.headers
    assert f"method=post action='{LIVE_URL}/auth/handoff'" in r.text and "name=token" in r.text
    assert "form-action 'self' https://lv-live--web.modal.run" in r.headers["content-security-policy"]
    token = r.text.split("value='")[1].split("'")[0]
    assert token not in str(r.url) and LIVE_KEY not in r.text
    assert handoff.verify_token(LIVE_KEY, token, handoff.Seen(), now=env.clock.t)[0] == "dash"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_security_headers_and_nonce(env):
    for r in (env.c.get("/app"), env.c.get("/healthz"), env.c.post("/api/c/login", json={"key": "x"})):
        h = r.headers
        assert "default-src 'self'" in h["content-security-policy"] and "frame-ancestors 'none'" in h["content-security-policy"]
        assert h["strict-transport-security"].startswith("max-age=") and h["x-frame-options"] == "DENY"
        assert h["referrer-policy"] == "no-referrer" and h["x-content-type-options"] == "nosniff"
        assert h["permissions-policy"].startswith("camera=(self), microphone=(self)")
        assert "unsafe-inline" not in h["content-security-policy"] and "unsafe-eval" not in h["content-security-policy"]
    r = env.c.get("/app/")          # T226's app: no inline script or style at all, the CSP still carries a fresh nonce
    assert "'nonce-" in r.headers["content-security-policy"]
    assert "<script>" not in r.text and "<style>" not in r.text and " style=" not in r.text
    assert env.c.get("/app").headers["content-security-policy"] != r.headers["content-security-policy"]      # a new nonce per response


def test_add_nonce_leaves_tags_with_a_nonce_and_src_scripts():
    out = headers.add_nonce('<script>a</script><script nonce="x">b</script><script src="/s.js"></script><style>c</style><styled>', "N")
    assert out.count('nonce="N"') == 3 and 'nonce="x"' in out and "<styled>" in out


# ------------------------------------------------------------------ config

def test_config_file_loads_and_unknown_keys_are_errors(tmp_path):
    c = CC.load()
    assert (c.max_tries, c.window_s, c.lock_s, c.min_left_usd, c.max_minutes) == (5, 60, 900, 3.0, 240)
    with pytest.raises(ValueError, match="unknown key login.nope"):
        CC.parse({"login": {"nope": 1}})
    with pytest.raises(ValueError, match="unknown section"):
        CC.parse({"x": {}})
    with pytest.raises(ValueError):
        CC.parse({"jobs": {"default_minutes": 500}})


# ------------------------------------------------------------------ the real runner: secrets only in the child env

class Done:
    def __init__(self, out="", rc=0) -> None:
        self.stdout, self.returncode, self.stderr = out, rc, ""


def test_subprocess_runner_puts_the_token_pair_in_the_child_env_only(monkeypatch):
    monkeypatch.setenv("LV_CONTROL_KEY", FERNET_KEY)
    monkeypatch.setenv("LV_LIVE_KEY", LIVE_KEY)
    got = {}

    def fake_run(argv, env=None, **kw):
        got.update(argv=argv, env=env)
        return Done(json.dumps({"workspace": "ws"}))
    rn = R.SubprocessRunner(run=fake_run)
    assert rn.verify_account(TOKEN_ID, TOKEN_SECRET) == "ws"
    assert TOKEN_ID not in " ".join(got["argv"]) and TOKEN_SECRET not in " ".join(got["argv"])
    assert got["env"]["MODAL_TOKEN_ID"] == TOKEN_ID and got["env"]["MODAL_TOKEN_SECRET"] == TOKEN_SECRET
    assert "LV_CONTROL_KEY" not in got["env"] and "LV_LIVE_KEY" not in got["env"]
    with pytest.raises(R.AccountError, match="did not accept"):
        R.SubprocessRunner(run=lambda *a, **k: Done("", 1)).verify_account(TOKEN_ID, TOKEN_SECRET)


def test_subprocess_runner_scrubs_child_output_and_passes_payload_by_env():
    seen = {}

    class P:
        def __init__(self, argv, env=None, **kw):
            seen.update(argv=argv, env=env)
            self.stdout = iter([f"creating with {HF_TOKEN}\n", f"token {TOKEN_SECRET}\n", "done\n"])

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0
    rn = R.SubprocessRunner(popen=P)
    lines: list[str] = []
    rn.create_secrets({"MODAL_TOKEN_ID": TOKEN_ID, "MODAL_TOKEN_SECRET": TOKEN_SECRET}, {"lv-hf": {"HF_TOKEN": HF_TOKEN}}, lines.append)
    assert HF_TOKEN not in " ".join(seen["argv"]) and json.loads(seen["env"]["LV_CHILD_PAYLOAD"])["lv-hf"]["HF_TOKEN"] == HF_TOKEN
    assert HF_TOKEN not in "\n".join(lines) and TOKEN_SECRET not in "\n".join(lines) and lines[-1] == "done"


def test_subprocess_runner_spend_and_unit_test_result(monkeypatch):
    got = {}

    def run(argv, env=None, **k):
        got.update(env=env)
        return Done(json.dumps({"used": 12.5}))
    rn = R.SubprocessRunner(run=run)
    assert rn.spend({"MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b"}, "2026-11-03T00:00:00+00:00") == {"used": 12.5}
    assert got["env"]["LV_BUDGET_START"] == "2026-11-03T00:00:00+00:00"      # T241 (C-66): the budget's own start date

    class P:
        def __init__(self, *a, **k):
            self.stdout = iter(["collecting\n", R.RESULT_TAG + json.dumps({"passed": 5, "failed": 1, "failing": ["t::x"]}) + "\n"])

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0
    assert R.SubprocessRunner(popen=P).run_unit_tests({}, lambda s: None) == {"passed": 5, "failed": 1, "skipped": 0, "failing": ["t::x"]}


def test_child_scripts_compile():
    for code in (R.CHILD_VERIFY, R.CHILD_SPEND, R.CHILD_SECRETS, R.CHILD_SECRETS_MISSING, R.CHILD_VOLUMES, R.CHILD_LIVE):
        compile(code, "child", "exec")


# ------------------------------------------------------------------ the whole path (acceptance)

def test_full_flow_login_account_setup_start_ready_handoff(tmp_path):
    e = Env(tmp_path)
    assert e.get("/api/c/status").status_code == 401
    e.login()
    assert e.get("/api/c/status").json()["account"]["verified"] is False
    assert e.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET}).status_code == 200
    assert e.post("/api/c/hf", {"token": HF_TOKEN}).status_code == 200
    assert e.post("/api/c/budget", {"usd": 50}).status_code == 200
    assert e.post("/api/c/setup").status_code == 202
    e.wait_job()
    assert e.get("/api/c/status").json()["setup"]["state"] == "done"
    assert e.post("/api/c/start", {"minutes": 30}).status_code == 202
    for _ in range(300):
        if e.mgr.live_state()["state"] == "ready":
            break
        time.sleep(0.02)
    st = e.get("/api/c/status").json()
    assert st["live"]["state"] == "ready" and st["live"]["ready_at"] and st["live"]["url"] == LIVE_URL and st["spend"]["left"] == 40.0
    page = e.get("/api/c/handoff?to=cam")
    tok = page.text.split("value='")[1].split("'")[0]
    assert handoff.verify_token(LIVE_KEY, tok, handoff.Seen(), now=e.clock.t) == ("cam", handoff.sid_hash(e.c.cookies.get(auth.COOKIE)))
    assert e.post("/api/c/stop").status_code == 202
    e.wait_job()
    assert e.get("/api/c/status").json()["live"]["state"] == "stopped"
    whats = [a["what"] for a in e.get("/api/c/audit").json()["entries"]]
    assert {"login", "account", "hf", "setup", "start", "handoff", "stop"} <= set(whats)


def test_app_ui_is_served_and_paths_are_contained(env):
    r = env.c.get("/app", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/ui/"      # the new app is the app (2 Dec 2026)
    r = env.c.get("/app/?open=cam", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/ui/?open=cam" and r.headers["cache-control"] == "no-store"
    r = env.c.get("/app/app.html")      # the old page's files stay reachable for old links
    assert r.status_code == 200 and "app.js" in r.text and "content-security-policy" in r.headers
    assert env.c.get("/app/app.js").headers["content-type"].startswith("text/javascript")
    for bad in ("/app/../server.py", "/app/%2e%2e/server.py", "/app/../../watch/live_server.py", "/app/nope.py"):
        assert env.c.get(bad).status_code == 404


# ------------------------------------------------------------------ T241 (audit C, ticket 1)

def second_manager(env, **kw):
    """Another container on the same Store backend (its own Store object, so its own cache)."""
    st = ST.Store(env.backend, FERNET_KEY, cipher=CIPHER)
    return Manager(st, env.runner, env.cfg, LIVE_KEY, probe=kw.pop("probe", lambda url, key: True), clock=env.clock,
                   log_sink=lambda *_: None, notify=lambda url, key: True, **kw)


def wait_for(pred, n=500):
    for _ in range(n):
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_c55_the_reaper_of_another_container_leaves_a_deploying_start_alone(env):
    ready_env(env)
    env.runner.deployed, env.runner.block_deploy = False, threading.Event()
    assert env.post("/api/c/start", {"minutes": 5}).status_code == 202
    assert wait_for(lambda: "deploy" in env.runner.calls)
    reaper = second_manager(env)                      # the scheduled function: a new manager, no job of its own
    env.clock.t += 600                                # long after the start; the heartbeat keeps the job alive
    assert wait_for(lambda: env.store.get_json("job")["beat"] == env.clock.t)
    assert reaper.reap() is False and "stop" not in env.runner.calls
    assert reaper.status()["job"] == "start" and reaper.live_state()["state"] == "starting"
    env.runner.block_deploy.set()
    assert wait_for(lambda: env.mgr.live_state()["state"] == "ready")
    env.post("/api/c/stop")
    env.wait_job()


def test_c55_a_start_whose_heartbeat_stopped_is_reaped_with_a_reason(env):
    ready_env(env)
    dead = second_manager(env)
    dead._begin("start")                              # its container died here: the record stays, no heartbeat follows
    dead.set_live(state="starting", url=None, until=None)
    reaper = second_manager(env)
    assert reaper.reap() is False                     # younger than beat_stale_s
    env.clock.t += 121
    assert reaper.reap() is True
    reaper.join()
    live = reaper.live_state()
    assert live["state"] == "stopped" and "interrupted" in live["error"] and env.runner.calls[-1] == "stop"


def test_c54_an_abandoned_warming_start_becomes_ready_through_another_manager(env):
    ready_env(env)
    first = second_manager(env)
    first._begin("start")
    first.set_live(state="warming", url=LIVE_URL, until=env.clock.t + 3600, warm_at=env.clock.t, started_at=env.clock.t - 60)
    env.clock.t += 121                                # first is gone: no heartbeat for 2 minutes
    other = second_manager(env)
    assert other.status()["live"]["state"] == "warming"
    other._net_thread.join(5)                         # the net runs off the request
    st = other.status()
    assert st["live"]["state"] == "ready" and st["live"]["last_ready_s"] == 181.0 and st["job"] is None
    assert other.reap() is False                      # inside its period; the reaper stops it at `until`
    env.clock.t += 3600
    assert other.reap() is True
    other.join()
    assert other.live_state()["state"] == "stopped"


def test_c54_a_spawned_start_runs_in_its_own_manager_and_stop_reaches_it(env):
    ready_env(env)
    launched = []
    web = Manager(env.store, env.runner, env.cfg, LIVE_KEY, probe=lambda url, key: True, clock=env.clock, log_sink=lambda *_: None,
                  notify=lambda url, key: True, spawner=launched.append)
    web.start_live(5, "t")
    assert len(launched) == 1 and web._job is None and web.status()["job"] == "start"
    a = launched[0]
    job = second_manager(env)                         # the container of start_job
    told = []
    web.notify = lambda url, key: told.append(("web", url)) or True
    job.notify = lambda url, key: told.append(("job", url)) or True      # T325 (F31-B1): the job Manager's notice is recorded
    out = []
    t = threading.Thread(target=lambda: out.append(job.run_start_job(a["job_id"], a["minutes"], a["who"])))
    t.start()
    assert wait_for(lambda: web.live_state()["state"] == "ready")
    assert web.stop_live("t") == "stopping"           # through stop_req: the job's heartbeat thread sees it
    t.join(10)
    assert out == ["stop requested"] and web.live_state()["state"] == "stopped" and web.status()["job"] is None
    assert told == [("job", LIVE_URL)]                # the open pages of the ready lv-live are told once, by the job
    assert second_manager(env).run_start_job(a["job_id"], 5, "t") == "stale"      # a launch whose record is gone does nothing


def test_c54_a_spawn_that_fails_leaves_nothing_running(env):
    ready_env(env)

    def boom(_):
        raise RuntimeError("modal down")
    web = Manager(env.store, env.runner, env.cfg, LIVE_KEY, clock=env.clock, log_sink=lambda *_: None, spawner=boom)
    with pytest.raises(Exception, match="could not be launched"):
        web.start_live(5, "t")
    assert web.live_state()["state"] == "stopped" and web.live_state()["error"] and web.status()["job"] is None


def test_c59_stop_during_a_deploy_kills_it_and_never_warms(env):
    ready_env(env)
    env.runner.deployed, env.runner.block_deploy = False, threading.Event()
    at_kill = []
    real_deploy = env.runner.deploy

    def deploy(e, log, cancel=None):
        try:
            real_deploy(e, log, cancel=cancel)
        finally:
            at_kill.append(env.mgr.live_state()["state"])      # the state when the deploy child ends
    env.runner.deploy = deploy
    env.post("/api/c/start", {"minutes": 5})
    assert wait_for(lambda: "deploy" in env.runner.calls)
    assert env.post("/api/c/stop").json()["state"] == "stopping"
    env.wait_job()
    assert at_kill == ["stopping"]      # set at once by Stop, before the deploy returned
    assert "warm" not in env.runner.calls and env.runner.calls[-1] == "stop" and env.mgr.live_state()["state"] == "stopped"
    assert [a["result"] for a in env.mgr.audit_tail() if a["what"] == "start"][-1] == "ended: stop requested"


def test_c59_the_runner_kills_the_deploy_child_on_cancel():
    cancel = threading.Event()

    class P:
        killed = False

        def __init__(self, *a, **k):
            def lines():
                cancel.set()
                for _ in range(200):
                    if P.killed:
                        return
                    time.sleep(0.01)
                    yield "building\n"
            self.stdout = lines()

        def poll(self):
            return -9 if P.killed else None

        def kill(self):
            P.killed = True

        def wait(self, timeout=None):
            return -9
    with pytest.raises(RuntimeError, match="stopped"):
        R.SubprocessRunner(popen=P).deploy({}, lambda s: None, cancel=cancel)
    assert P.killed


def test_c58_progress_is_shown_and_a_failed_step_stops_at_once_with_the_reason(tmp_path):
    clock = Clock()
    seen = []
    e = Env(tmp_path, probe=lambda url, key: False, clock=clock, cfg=fast_cfg(ready_timeout_s=1e6),
            wait=lambda s: (setattr(clock, "t", clock.t + 5), seen.append(1), False)[2])
    ready_env(e)
    e.runner.progress = {"step": "proposer", "index": 3, "of": 9, "failed": False, "error": None}
    orig = e.runner.start_progress

    def prog(env):
        if len(seen) >= 3:
            return {"step": "proposer", "index": 3, "of": 9, "failed": True, "error": f"OutOfMemoryError {TOKEN_SECRET}"}
        return orig(env)
    e.runner.start_progress = prog
    warm = []
    real = e.mgr.set_live
    e.mgr.set_live = lambda **kw: (warm.append(kw["warm"]) if kw.get("warm") else None, real(**kw))[1]
    e.post("/api/c/start", {"minutes": 30})
    e.wait_job()
    assert {"done": 3, "total": 9, "label": "proposer"} in warm
    live = e.mgr.live_state()
    assert live["state"] == "stopped" and live["warm"] is None and len(seen) == 3      # stopped at the failed step, not at the time-out
    assert "step 3 of 9 (proposer)" in live["error"] and "OutOfMemoryError" in live["error"] and TOKEN_SECRET not in live["error"]
    assert any(ev["type"] == "log" and ev["data"]["step"] == "warm" for ev in e.mgr.events_since(0))
    e.runner.progress = None
    e.mgr.probe = lambda url, key: True
    e.post("/api/c/start", {"minutes": 1})
    assert wait_for(lambda: e.mgr.live_state()["state"] in ("ready", "stopped") and e.mgr.live_state().get("error") is None)
    e.wait_job()
    assert e.mgr.live_state()["last_ready_s"] is not None      # the next start clears the error and keeps its time to ready


def test_c58_a_start_that_times_out_says_so(tmp_path):
    clock = Clock()
    e = Env(tmp_path, probe=lambda url, key: False, cfg=fast_cfg(ready_timeout_s=50.0), clock=clock,
            wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    ready_env(e)
    e.post("/api/c/start", {"minutes": 5})
    e.wait_job()
    assert "did not answer in time" in e.mgr.live_state()["error"]
    assert CC.load().ready_timeout_s == 480.0


def test_c60_no_account_switch_while_running_and_stop_uses_the_start_account(env):
    ready_env(env)
    env.post("/api/c/start", {"minutes": 5})
    assert wait_for(lambda: env.mgr.live_state()["state"] == "ready")
    r = env.post("/api/c/account", {"token_id": "ak-OTHER00000001", "token_secret": "as-good0000000000"})
    assert r.status_code == 409 and r.json()["detail"] == "Stop the live system before switching the account."
    assert env.mgr.live_state()["workspace"] == "ws-" + TOKEN_ID[-4:]
    env.store.set_account("ak-OTHER00000001", "as-good0000000000", "other")      # as if switched by an older container
    env.post("/api/c/stop")
    env.wait_job()
    assert env.runner.stop_envs[-1]["MODAL_TOKEN_ID"] == TOKEN_ID                 # the account it runs on
    assert env.store.get_secret(ST.LIVE_ACCOUNT) is None
    assert env.post("/api/c/account", {"token_id": "ak-OTHER00000002", "token_secret": "as-good0000000000"}).status_code == 200


def test_c60_a_stop_whose_job_ends_first_leaves_stopped_and_the_account_can_switch(env):
    """T304: the Setup container (4 CPUs, a loaded suite) let the start job see the stop request, stop lv-live and write "stopped" before
    the request thread wrote its "stopping"; that "stopping" then stayed and the account switch answered 409. Forced here: the request
    waits for the job to end right after it writes the stop request."""
    ready_env(env)
    env.post("/api/c/start", {"minutes": 5})
    assert wait_for(lambda: env.mgr.live_state()["state"] == "ready")
    job = env.mgr._thread
    real = env.store.put_json

    def put_json(name, value):
        real(name, value)
        if name == J.STOP_REQ and value is not None and threading.current_thread() is not job:
            job.join(5)      # the job reads the request at its next poll, stops lv-live and ends
    env.store.put_json = put_json
    assert env.post("/api/c/stop").status_code == 202
    assert not job.is_alive() and env.runner.stop_envs
    assert env.mgr.live_state()["state"] == "stopped"
    assert env.post("/api/c/account", {"token_id": "ak-OTHER00000002", "token_secret": "as-good0000000000"}).status_code == 200


def test_c60_b_a_stop_whose_job_writes_stopped_in_another_container_leaves_stopped(env):
    """T325 (F31-B2): two containers are two Stores on one backend (two locks). The job's container writes "stopped" between the web
    container's read of the live state and its "stopping" write; the generation compare-and-set refuses that write."""
    ready_env(env)
    web, job = second_manager(env), second_manager(env)
    assert web.store.lock is not job.store.lock
    web.store.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": env.clock.t})
    web.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 600)
    real, hit = web.live_state, []

    def live_state():
        d = real()
        if web.store.get_json(J.STOP_REQ) == "j1" and not hit:
            hit.append(1)
            th = threading.Thread(target=lambda: job.set_live(state="stopped", until=None))
            th.start()
            th.join(5)
        return d
    web.live_state = live_state
    assert web.stop_live("t") == "stopping"
    web.live_state = real
    assert hit == [1]
    assert second_manager(env).live_state()["state"] == "stopped"


class CountingBackend(ST.MemoryBackend):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def get(self, key):
        self.reads += 1
        return super().get(key)


def test_c61_a_status_call_reads_the_store_at_most_twice(tmp_path):
    e = Env(tmp_path, cfg=fast_cfg(spend_cache_s=60.0))
    e.backend = CountingBackend()
    e.store = ST.Store(e.backend, FERNET_KEY, cipher=CIPHER)
    e.mgr = Manager(e.store, e.runner, e.cfg, LIVE_KEY, clock=e.clock, log_sink=e.lines.append)
    e.app = create_control_app(e.mgr, LIVE_KEY, e.cfg, clock=e.clock)
    e.c = TestClient(e.app, base_url="https://testserver")
    ready_env(e)
    e.get("/api/c/status")
    e.mgr._spend_thread.join(5)
    e.mgr.spend()
    before = e.backend.reads
    e.mgr.status()
    assert e.backend.reads - before <= 1
    before = e.backend.reads
    assert e.get("/api/c/status").status_code == 200
    assert e.backend.reads - before <= 2                     # the session check and the status
    e.mgr.scrubbed("x")                                      # no decrypt per log line either
    other = ST.Store(e.backend, FERNET_KEY, cipher=CIPHER)   # a write by another container is seen at the next read
    other.put_json("live", {"state": "ready", "url": LIVE_URL, "until": e.clock.t + 60, "ready_at": 1})
    assert e.mgr.status()["live"]["state"] == "ready"


def test_c61_the_spend_is_refreshed_off_the_request(env):
    ready_env(env)
    env.mgr._spend = None
    gate = threading.Event()
    real = env.runner.spend
    env.runner.spend = lambda e, since=None: (gate.wait(5), real(e, since))[1]
    t0 = time.monotonic()
    sp = env.get("/api/c/status").json()["spend"]
    assert time.monotonic() - t0 < 2 and sp["pending"] is True and sp["budget"] == 50
    gate.set()
    env.mgr._spend_thread.join(5)
    assert env.get("/api/c/status").json()["spend"]["left"] == 40.0


def test_c62_extend_moves_until_and_the_job_honours_it(tmp_path):
    clock = Clock()
    e = Env(tmp_path, clock=clock, cfg=fast_cfg(ready_timeout_s=1e6), wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    ready_env(e)
    assert e.post("/api/c/extend", {"minutes": 30}).status_code == 409      # nothing runs
    marks = {}
    real = e.mgr.set_live

    def spy(**kw):
        d = real(**kw)
        if kw.get("state") == "ready":
            marks["ready"] = clock.t
            d = e.mgr.extend(2, "t")                 # "Add 2 minutes" right at Ready
            marks["until"] = d["until"]
        return d
    e.mgr.set_live = spy
    e.post("/api/c/start", {"minutes": 1})
    e.wait_job()
    assert marks["until"] - marks["ready"] >= 150 and clock.t >= marks["until"]      # until (ready + 40 s) moved by 2 minutes
    assert [a["what"] for a in e.mgr.audit_tail()].count("extend") == 1
    e.mgr.set_live = real
    e.mgr.set_live(state="ready", url=LIVE_URL, started_at=clock.t, until=clock.t + 600)
    r = e.post("/api/c/extend", {"minutes": 240})
    assert r.status_code == 400 and "240 minutes" in r.json()["detail"]
    assert e.post("/api/c/extend", {}).json()["live"]["until"] == clock.t + 600 + 1800      # default 30 minutes


def test_c63_a_pairing_code_signs_in_a_new_device_once(env):
    env.login()
    r = env.post("/api/c/pair")
    code = r.json()["code"]
    assert len(code) == 8 and r.json()["path"] == f"/ui/#pair={code}" and set(code) <= set(auth.PAIR_ALPHABET)
    phone = TestClient(env.app, base_url="https://testserver")
    ok = phone.post("/api/c/pair/claim", json={"code": code.lower()[:4] + "-" + code[4:]})
    assert ok.status_code == 200 and "httponly" in ok.headers["set-cookie"].lower() and ok.json()["csrf"]
    assert phone.get("/api/c/status").status_code == 200
    again = TestClient(env.app, base_url="https://testserver").post("/api/c/pair/claim", json={"code": code})
    assert again.status_code == 401                          # single use
    code2 = env.post("/api/c/pair").json()["code"]
    env.clock.t += 121
    assert TestClient(env.app, base_url="https://testserver").post("/api/c/pair/claim", json={"code": code2}).status_code == 401
    blob = json.dumps(env.mgr.audit_tail()) + json.dumps(env.backend.d)
    assert code not in blob and code2 not in blob            # only hashes are kept


def test_c63_pairing_is_under_the_login_lock(env):
    env.login()
    code = env.post("/api/c/pair").json()["code"]
    c = TestClient(env.app, base_url="https://testserver")
    for _ in range(5):
        assert c.post("/api/c/pair/claim", json={"code": "AAAAAAAA"}).status_code == 401
    r = c.post("/api/c/pair/claim", json={"code": code})
    assert r.status_code == 429 and c.post("/api/c/login", json={"key": LIVE_KEY}).status_code == 429


def test_c65_sign_out_everywhere_ends_the_live_sessions_too(env):
    calls = []
    env.mgr.revoke = lambda url, key: (calls.append((url, key)), True)[1]
    env.login()
    assert env.post("/api/c/logout_all").json()["live_revoked"] is False and calls == []      # stopped: nothing is called (no wake)
    env.login()
    env.mgr.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 600)
    assert env.post("/api/c/logout_all").json()["live_revoked"] is True and calls == [(LIVE_URL, LIVE_KEY)]


def test_c66_the_budget_comes_from_settings_with_its_own_start_date(env):
    env.login()
    env.post("/api/c/account", {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET})
    env.mgr.environ = {}
    r = env.post("/api/c/start", {"minutes": 5})
    assert r.status_code == 409 and "Set a budget in Settings" in r.json()["detail"]
    assert env.post("/api/c/budget", {"usd": 0}).status_code == 400
    assert env.post("/api/c/budget", {"usd": 100, "since": "2999-01-01"}).status_code == 400
    assert env.post("/api/c/budget", {"usd": 100, "since": "1970-01-02"}).json()["budget"] == {"usd": 100.0, "since": "1970-01-02T00:00:00+00:00"}
    env.mgr.spend(fresh=True)
    assert env.runner.spend_since[-1] == "1970-01-02T00:00:00+00:00"
    sp = env.get("/api/c/status").json()["spend"]
    assert sp.pop("per_hour") > 0      # the hourly rate the banner divides the money left by
    assert sp == {"used": 10.0, "left": 90.0, "budget": 100.0, "since": "1970-01-02T00:00:00+00:00"}
    env.store.put_json("budget", None)
    env.mgr.environ = {"LV_BUDGET_USD": "40"}                 # the deploy-time value is still read when Settings has none
    assert env.mgr.budget()["usd"] == 40.0 and env.mgr.budget()["source"] == "deploy"


def test_c67_the_login_lock_outlives_the_container(tmp_path):
    e = Env(tmp_path)
    for _ in range(5):
        e.c.post("/api/c/login", json={"key": "bad"}, headers={"x-forwarded-for": "7.7.7.7"})
    fresh = create_control_app(second_manager(e), LIVE_KEY, e.cfg, clock=e.clock)      # a new container on the same Store
    c = TestClient(fresh, base_url="https://testserver")
    assert c.post("/api/c/login", json={"key": LIVE_KEY}, headers={"x-forwarded-for": "7.7.7.7"}).status_code == 429
    assert "7.7.7.7" not in json.dumps(e.backend.d)           # clients are kept as hashes
    wrong = [a["result"] for a in e.mgr.audit_tail() if a["result"].startswith("wrong key")]
    assert wrong and wrong[0] == f"wrong key (client {auth.client_tag('7.7.7.7')})"
    r = TestClient(e.app, base_url="https://testserver").post("/api/c/login", json={"key": "bad"}, headers={"x-forwarded-for": "8.8.8.8"})
    assert r.json()["tries_left"] == 4


def test_c67_event_ids_go_on_after_a_restart(env):
    env.mgr.log("one")
    first = env.mgr.events_since(0)[-1]["id"]
    later = second_manager(env)                               # a new container
    later.log("two")
    evs = later.events_since(first)
    assert [e["data"]["text"] for e in evs] == ["two"] and evs[0]["id"] > first
    assert [e["data"]["text"] for e in later.events_since(10**9)][-1] == "two"      # an id from a lost list: everything again


def test_c56_status_and_log_events_carry_the_shared_names(env):
    ready_env(env)
    assert env.get("/api/c/status").json()["account"]["hf_ok"] is True
    env.runner.tests = {"passed": 3, "failed": 1, "skipped": 2, "failing": ["tests/unit/test_a.py::t1"]}
    env.post("/api/c/setup")
    env.wait_job()
    st = env.get("/api/c/status").json()["setup"]
    assert st["tests"]["failing"] == ["tests/unit/test_a.py::t1"] and st["tests"]["skipped"] == 2
    steps = [ev["data"]["step"] for ev in env.mgr.events_since(0) if ev["type"] == "log"]
    assert {"secrets", "volumes", "restore", "deploy", "tests", "cleanup"} <= set(steps)
    r = env.c.get("/api/c/events?wait=0")
    assert '"text": "setup 2/7: volumes and dicts", "step": "volumes"' in r.text      # T302: seven steps


def test_c57_the_handoff_goes_back_to_the_app_when_signed_out(env):
    # T250: T247's rule (kept in the merge): a page load gets the 303, a script keeps 401 (signed out) and 400 (wrong target)
    r = env.c.get("/api/c/handoff?to=dash", headers={"sec-fetch-mode": "navigate"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/ui/#/live"      # one app: the live view
    assert env.c.get("/api/c/handoff?to=dash", follow_redirects=False).status_code == 401
    assert env.c.get("/api/c/handoff?to=admin", follow_redirects=False).status_code == 400


def test_t327_setup_spawner_and_control_url_in_deploy_env(env):
    ready_env(env)
    deployed_envs = []
    real_deploy = env.runner.deploy
    env.runner.deploy = lambda e, log, cancel=None: (deployed_envs.append(dict(e)), real_deploy(e, log, cancel=cancel))[1]
    launched = []
    web = Manager(env.store, env.runner, env.cfg, LIVE_KEY, clock=env.clock, log_sink=lambda *_: None,
                  setup_spawner=launched.append, control_url="https://ws--lv-control-serve.modal.run")
    web.start_setup("t")
    assert len(launched) == 1 and web.setup_state()["state"] == "running"
    job = second_manager(env)
    job.control_url = "https://ws--lv-control-serve.modal.run"
    assert job.run_setup_job(launched[0]["job_id"], "t") == "done"
    assert deployed_envs and deployed_envs[0]["LV_CONTROL_URL"] == "https://ws--lv-control-serve.modal.run"
