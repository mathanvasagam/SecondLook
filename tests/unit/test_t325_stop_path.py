"""T325: the Stop path. Ported from the verification record (logs/audit_verify/F10/test_f10.py C1, C2; F28/test_f28.py 2c, 5a;
F31/test_f31_repro.py B1, B2), plus the generation compare-and-set of the Store."""
import threading
import time

import pytest
from fastapi.testclient import TestClient
from test_audit_t251 import HTTPS, ORIGIN, live_app
from test_control_t225 import (
    CIPHER,
    FERNET_KEY,
    LIVE_KEY,
    LIVE_URL,
    Clock,
    Env,
    FakeRunner,
    fast_cfg,
    ready_env,
    second_manager,
    wait_for,
)

from secondlook.control import jobs as J
from secondlook.control import store as ST
from secondlook.control.config import ControlCfg
from secondlook.control.jobs import Manager


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def spawner_topology(env, cfg=None):
    """The deployed topology: the web Manager launches the Start job through a spawner; the job runs in a Manager of its own Store on
    the same backend. -> (web, job, told, thread, out)."""
    told, launched, out = [], [], []
    web = Manager(env.store, env.runner, cfg or env.cfg, LIVE_KEY, probe=lambda u, k: True, clock=env.clock, log_sink=lambda *_: None,
                  notify=lambda u, k: told.append(("web", u)) or True, spawner=launched.append)
    web.start_live(5, "t")
    a = launched[0]
    job = Manager(ST.Store(env.backend, FERNET_KEY, cipher=CIPHER), env.runner, cfg or env.cfg, LIVE_KEY, probe=lambda u, k: True,
                  clock=env.clock, log_sink=lambda *_: None, notify=lambda u, k: told.append(("job", u)) or True)
    th = threading.Thread(target=lambda: out.append(job.run_start_job(a["job_id"], a["minutes"], a["who"])))
    th.start()
    return web, job, told, th, out


# ---------------------------------------------------------------- F10-C1, F28-2c, F31-B1: the pages are told once
def test_f10_c1_manual_stop_of_a_ready_live_in_another_container_tells_the_pages(env):
    ready_env(env)
    web, _job, told, th, out = spawner_topology(env, fast_cfg(beat_s=0.3, ready_poll_s=0.3))
    assert wait_for(lambda: web.live_state().get("state") == "ready")
    time.sleep(0.05)
    assert web.stop_live("t") == "stopping"
    th.join(10)
    assert out == ["stop requested"] and web.live_state()["state"] == "stopped"
    assert told == [("job", LIVE_URL)]


def test_f10_c1_single_container_stop_tells_the_pages_in_every_run(tmp_path):
    """The Start job as a thread of the same container: before, the notice was a race (9/20 and 11/20 runs). Now every run, once."""
    counts = []
    for i in range(20):
        (tmp_path / str(i)).mkdir()
        e = Env(tmp_path / str(i))
        ready_env(e)
        e.mgr.start_live(5, "t")
        assert wait_for(lambda e=e: e.mgr.live_state().get("state") == "ready")
        e.mgr.stop_live("t")
        e.mgr.join(10)
        assert e.mgr.live_state()["state"] == "stopped"
        counts.append(len(e.notified))
    assert counts == [1] * 20


def test_f10_c1_stop_without_a_start_job_tells_the_pages(env):
    ready_env(env)
    env.mgr.set_live(state="ready", url=LIVE_URL, until=env.clock() + 600)
    env.mgr.stop_live("t")
    env.mgr.join(10)
    assert env.notified == [(LIVE_URL, LIVE_KEY)]


def test_a_stop_with_no_ready_live_tells_nobody(env):
    ready_env(env)
    told = []
    web, job = second_manager(env), second_manager(env)
    web.notify = job.notify = lambda u, k: told.append(u) or True
    web.store.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": env.clock.t})
    web.set_live(state="warming", url=LIVE_URL, until=env.clock.t + 600)
    assert web.stop_live("t") == "stopping"
    live = web.live_state()
    assert live["state"] == "stopping" and live["was_ready"] is False and live["notify_url"] is None
    job._stop_now({})
    assert job.live_state()["state"] == "stopped" and told == []
    env.mgr.set_live(state="warming", url=LIVE_URL, until=env.clock() + 600)      # no start job: the Stop job of this container
    env.mgr.stop_live("t")
    env.mgr.join(10)
    assert env.notified == []


def test_f28_2c_stop_during_a_start_job_in_another_container_tells_the_pages():
    from cryptography.fernet import Fernet
    calls = []
    backend, key = ST.MemoryBackend(), Fernet.generate_key().decode()

    class OkRunner:
        def stop(self, env, log):
            return None

    def mk():
        return J.Manager(ST.Store(backend=backend, fernet_key=key), OkRunner(), ControlCfg(), live_key="k",
                         notify=lambda u, k: calls.append(u) or True, log_sink=lambda *a, **k: None)
    web, worker = mk(), mk()
    web.store.put_json("live", {"state": "ready", "url": "https://example.invalid", "until": 9e9})
    web.store.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": 9e9})
    assert web.stop_live("u") == "stopping"
    worker._stop_now({})      # the start job's finally (its own container) after it saw the stop request
    assert web.live_state().get("state") == "stopped"
    assert calls == ["https://example.invalid"]
    worker._stop_now({})      # a later stop (the reaper) does not tell them again
    assert calls == ["https://example.invalid"]


def test_f31_b1_dashboard_stop_with_a_running_start_tells_the_pages(env):
    ready_env(env)
    launched = []
    env.mgr.spawner = launched.append
    assert env.post("/api/c/start", {"minutes": 5}).status_code == 202
    a = launched[0]
    job = second_manager(env)
    told = []
    env.mgr.notify = lambda u, k: told.append(("web", u)) or True
    job.notify = lambda u, k: told.append(("job", u)) or True
    out = []
    th = threading.Thread(target=lambda: out.append(job.run_start_job(a["job_id"], a["minutes"], a["who"])))
    th.start()
    assert wait_for(lambda: env.mgr.live_state()["state"] == "ready")
    assert env.c.post("/api/c/live_stop", headers={"X-LV-Key": LIVE_KEY}).status_code in (200, 202)
    th.join(10)
    assert out == ["stop requested"] and env.mgr.live_state()["state"] == "stopped"
    assert told == [("job", LIVE_URL)]


def test_f31_b1_stop_from_the_dashboard_page_in_the_spawner_topology(monkeypatch, env):
    """As test_audit_t251's dashboard Stop (lv-live's /api/stop -> lv-control's /api/c/live_stop), with the Start job running in
    another Manager: the job's notice is recorded."""
    ready_env(env)
    web, _job, told, th, out = spawner_topology(env)
    assert wait_for(lambda: web.live_state()["state"] == "ready")

    def post(url, key):
        return env.c.post("/api/c/live_stop", headers={"X-LV-Key": key}).status_code
    with TestClient(live_app(monkeypatch, control_url="https://lv-control.example/", stop_post=post), base_url=HTTPS) as c:
        r = c.post("/api/stop", headers={"X-LV-Key": LIVE_KEY, **ORIGIN})
        assert r.status_code == 202 and r.json() == {"stopping": True}
    th.join(10)
    assert out == ["stop requested"] and web.live_state()["state"] == "stopped"
    assert told == [("job", LIVE_URL)] and env.notified == []      # env.mgr (the control app's Manager) took the Stop


# ---------------------------------------------------------------- F10-C2, F31-B2: a "stopped" of another container is never overwritten
def test_f10_c2_cross_container_stop_does_not_clobber_stopped():
    backend, clock = ST.MemoryBackend(), Clock()
    s_web = ST.Store(backend, FERNET_KEY, cipher=CIPHER)
    s_job = ST.Store(backend, FERNET_KEY, cipher=CIPHER)
    assert s_web.lock is not s_job.lock
    kw = {"probe": lambda u, k: True, "clock": clock, "log_sink": lambda *_: None, "notify": lambda u, k: True}
    web = J.Manager(s_web, FakeRunner(), fast_cfg(), LIVE_KEY, **kw)
    job = J.Manager(s_job, FakeRunner(), fast_cfg(), LIVE_KEY, **kw)
    web.set_live(state="ready", url=LIVE_URL, until=clock() + 600)
    s_web.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": clock()})
    real, fired = web.live_state, []

    def racy():
        d = real()      # serve reads "ready" ...
        if not fired:
            fired.append(1)
            job._stop_now({})      # ... the start_job container finishes its stop and writes "stopped" ...
        return d
    web.live_state = racy
    web.stop_live("t")      # ... and serve's "stopping" is refused
    assert fired == [1] and job.live_state()["state"] == "stopped"


def test_f31_b2_cross_container_stop_does_not_resurrect_stopping(env):
    ready_env(env)
    web, job = second_manager(env), second_manager(env)
    web.store.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": env.clock.t})
    web.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 600)
    real, hit, th = web.live_state, [], []

    def live_state():
        d = real()
        if web.store.get_json(J.STOP_REQ) == "j1" and not hit:
            hit.append(1)
            th.append(threading.Thread(target=lambda: job.set_live(state="stopped", until=None)))
            th[0].start()
            th[0].join(2)
        return d
    web.live_state = live_state
    assert web.stop_live("t") == "stopping"
    for x in th:
        x.join(5)
    web.live_state = real
    assert hit == [1] and second_manager(env).live_state()["state"] == "stopped"


def test_stop_live_writes_nothing_once_the_stop_request_was_consumed(env):
    ready_env(env)
    web, job = second_manager(env), second_manager(env)
    web.store.put_json(J.JOB, {"id": "j1", "kind": "start", "beat": env.clock.t})
    web.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 600)
    real = web.store.put_json

    def put_json(name, value):
        real(name, value)
        if name == J.STOP_REQ and value == "j1":
            job.store.put_json(J.STOP_REQ, None)      # the job consumed it (its live write still pending)
    web.store.put_json = put_json
    _, gen = web.store.get_json_gen("live")
    assert web.stop_live("t") == "stopping"
    assert web.store.get_json_gen("live") == (web.live_state(), gen) and web.live_state()["state"] == "ready"


# ---------------------------------------------------------------- F28-5a: a progress read error leaves a log line
def test_f28_5a_progress_error_is_logged_scrubbed_and_rate_limited():
    from cryptography.fernet import Fernet
    logged = []

    class Runner:
        def start_progress(self, env):
            raise RuntimeError("simulated: Dict read failed hf_" + "x" * 12)

    m = J.Manager(ST.Store(backend=ST.MemoryBackend(), fernet_key=Fernet.generate_key().decode()), Runner(), ControlCfg(), live_key="k",
                  log_sink=logged.append)
    assert m._progress({}, {"done": 1}) == {"done": 1}
    assert m._progress({}, {"done": 1}) == {"done": 1}
    assert logged == ["[control] start progress not read: RuntimeError"]      # the type only, once per PROGRESS_LOG_S
    m._progress_logged -= J.PROGRESS_LOG_S
    m._progress({}, None)
    assert len(logged) == 2


# ---------------------------------------------------------------- the generation compare-and-set
class FakeModalDict(dict):
    """The Modal Dict calls DictBackend makes: put(key, value, skip_if_exists=...) -> created, get, pop."""

    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


@pytest.mark.parametrize("make", [ST.MemoryBackend, lambda: ST.DictBackend("x", modal_dict=FakeModalDict()), "file"])
def test_put_if_absent_on_every_backend(make, tmp_path):
    b = ST.FileBackend(tmp_path / "s.json") if make == "file" else make()
    assert b.put_if_absent("k", "1") is True
    assert b.put_if_absent("k", "2") is False and b.get("k") == "1"
    if make == "file":
        assert ST.FileBackend(tmp_path / "s.json").get("k") == "1"


@pytest.mark.parametrize("make", [ST.MemoryBackend, lambda: ST.DictBackend("x", modal_dict=FakeModalDict())])
def test_two_stores_on_one_backend_compare_and_set(make):
    b = make()
    s1, s2 = ST.Store(b, FERNET_KEY, cipher=CIPHER), ST.Store(b, FERNET_KEY, cipher=CIPHER)
    assert s1.get_json_gen("live") == (None, 0)
    s1.put_json("live", {"state": "ready"})
    v, gen = s2.get_json_gen("live")
    assert v == {"state": "ready"} and gen == 1
    assert s1.put_json_if("live", {"state": "stopped"}, gen) is True
    assert s2.put_json_if("live", {"state": "stopping"}, gen) is False      # its generation is gone
    assert s2.get_json("live") == {"state": "stopped"} and s2.get_json_gen("live")[1] == 2


def test_set_live_bumps_the_generation_and_merges_on_the_newest_value(env):
    a, b = second_manager(env), second_manager(env)
    a.set_live(state="ready", url=LIVE_URL)
    g = a.store.get_json_gen("live")[1]
    b.set_live(until=5)
    a.set_live(warm={"done": 1})
    v, g2 = env.store.get_json_gen("live")
    assert g2 == g + 2 and v["state"] == "ready" and v["until"] == 5 and v["warm"] == {"done": 1}


def test_concurrent_writers_lose_no_update():
    b = ST.MemoryBackend()
    stores = [ST.Store(b, FERNET_KEY, cipher=CIPHER) for _ in range(4)]

    def bump(s):
        for _ in range(25):
            s.update_json("live", lambda cur: {"n": (cur or {"n": 0})["n"] + 1})
    ths = [threading.Thread(target=bump, args=(s,)) for s in stores]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30)
    v, gen = stores[0].get_json_gen("live")
    assert v == {"n": 100} and gen == 100


def test_a_value_written_before_generations_is_generation_zero_and_old_ones_are_dropped():
    b = ST.MemoryBackend()
    b.put("j:live", '{"state": "ready"}')      # a Store of a build before T325
    s = ST.Store(b, FERNET_KEY, cipher=CIPHER)
    assert s.get_json_gen("live") == ({"state": "ready"}, 0) and s.get_json("live") == {"state": "ready"}
    for i in range(ST.GEN_KEEP + 3):
        s.put_json("live", {"i": i})
    assert s.get_json_gen("live") == ({"i": ST.GEN_KEEP + 2}, ST.GEN_KEEP + 3)
    assert len([k for k in b.d if k.startswith("c:live:")]) == ST.GEN_KEEP
    n = ST.GEN_KEEP + 4
    assert b.put_if_absent(f"c:live:{n}", '{"i": "won"}')      # a writer that died after its generation, before its head write
    assert ST.Store(b, FERNET_KEY, cipher=CIPHER).get_json_gen("live") == ({"i": "won"}, n)      # readers probe past the head
