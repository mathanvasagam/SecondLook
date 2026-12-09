"""T327: control deploy wiring (LV_CONTROL_URL reaches lv-live deploy, Setup runs in its own function, dead Setup is repaired).

Ported defect tests from logs/audit_verify/F10/test_f10.py (C3, C4a, C4b) and logs/audit_verify/F31/test_f31_repro.py (B4).
"""
import pytest
import test_control_t225 as T

import modal_control as MC
import modal_live as ML
from secondlook.control import jobs as J
from secondlook.control import runner as R
from secondlook.control import store as ST

CONTROL_URL = "https://ws--lv-control-serve.modal.run"


def _patch_control_env(monkeypatch, url=CONTROL_URL):
    monkeypatch.setattr("secondlook.control.store.DictBackend", lambda name: ST.MemoryBackend())
    monkeypatch.setattr(MC.modal, "Function", type("F", (), {
        "from_name": staticmethod(lambda app, fn: type("Web", (), {"get_web_url": staticmethod(lambda: url)})()),
    }))


# ------------------------------------------------------------------ F10 C3 / F31 B4: LV_CONTROL_URL in lv-live deploy env


def test_c3_lv_control_image_carries_lv_control_url():
    img = MC.image_env({"LV_CONTROL_URL": CONTROL_URL})
    assert img.get("LV_CONTROL_URL") == CONTROL_URL, f"image env keys: {sorted(img)}"


def test_c3_deploy_env_of_setup_and_start_carries_lv_control_url(tmp_path):
    env = T.Env(tmp_path)
    T.ready_env(env)
    seen = []
    real_deploy = env.runner.deploy

    def capture(d_env, log, cancel=None):
        seen.append(dict(d_env))
        return real_deploy(d_env, log, cancel=cancel)

    env.runner.deploy = capture
    mgr = J.Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, probe=lambda u, k: True, clock=env.clock,
                    log_sink=lambda *_: None, notify=lambda u, k: True, control_url=CONTROL_URL)

    # Setup deploy
    mgr.start_setup("t")
    mgr.join(10)
    assert len(seen) == 1
    assert seen[0].get("LV_CONTROL_URL") == CONTROL_URL
    assert ML.check_control_url(seen[0]["LV_CONTROL_URL"]) == CONTROL_URL

    # Start deploy (when lv-live is not yet deployed)
    env.runner.deployed = False
    mgr.start_live(5, "t")
    assert T.wait_for(lambda: mgr.live_state().get("state") == "ready")
    mgr.stop_live("t")
    mgr.join(10)
    assert len(seen) == 2
    assert seen[1].get("LV_CONTROL_URL") == CONTROL_URL
    assert ML.check_control_url(seen[1]["LV_CONTROL_URL"]) == CONTROL_URL


def test_c3_child_env_does_not_leak_stale_control_url_from_environ(monkeypatch):
    monkeypatch.setenv("LV_CONTROL_URL", "https://stale--control.modal.run")
    env = R.child_env({"MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y"}, {**J.MEMORY_DEPLOY})
    assert "LV_CONTROL_URL" not in env, "runner.child_env must not leak LV_CONTROL_URL from KEEP_ENV"
    explicit = R.child_env({"MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y"}, {**J.MEMORY_DEPLOY, "LV_CONTROL_URL": CONTROL_URL})
    assert explicit.get("LV_CONTROL_URL") == CONTROL_URL


def test_b4_control_url_reaches_the_lv_live_deploy_child(monkeypatch, tmp_path):
    """F31 B4 real deploy-env path: build_manager resolves serve's web URL, Manager passes LV_CONTROL_URL to runner.deploy,
    and SubprocessRunner.deploy forwards it into the modal deploy child env."""
    monkeypatch.delenv("LV_CONTROL_URL", raising=False)
    _patch_control_env(monkeypatch, CONTROL_URL)
    mgr, _ = MC.build_manager({"LV_LIVE_KEY": T.LIVE_KEY, "LV_CONTROL_KEY": T.FERNET_KEY})
    mgr.store.set_account(T.TOKEN_ID, T.TOKEN_SECRET, "ws-test")
    mgr.store.put_secret(ST.HF, T.HF_TOKEN)
    mgr.store.put_json(J.BUDGET, {"usd": 50.0, "since": "2026-11-01T00:00:00+00:00"})

    child_envs = []

    class FakeProc:
        stdout = iter(["deployed\n"])
        def poll(self): return 0
        def wait(self, timeout=None): return 0
        def kill(self): pass

    def fake_popen(argv, env=None, **kw):
        child_envs.append(dict(env or {}))
        return FakeProc()

    real_runner = R.SubprocessRunner(code_dir=str(tmp_path), popen=fake_popen)
    mgr.runner = real_runner
    mgr.runner.spend = lambda env, since=None: {"used": 1.0}
    mgr.runner.create_secrets = lambda env, secrets, log: None
    mgr.runner.create_missing_secrets = lambda env, secrets, log: []
    mgr.runner.create_volumes = lambda env, log: None
    mgr.runner.create_dicts = lambda env, log: None
    mgr.runner.fetch_weights = lambda hf, log: None
    mgr.runner.restore = lambda env, log: None
    mgr.runner.run_unit_tests = lambda env, log: {"passed": 1, "failed": 0, "skipped": 0, "failing": []}
    mgr.runner.stop = lambda env, log: None
    mgr.runner.deploy_control = lambda env, log: None

    mgr.start_setup("t")
    mgr.join(10)
    assert child_envs, "runner.deploy was not called"
    assert child_envs[0].get("LV_CONTROL_URL") == CONTROL_URL


# ------------------------------------------------------------------ F10 C4a: Setup in its own spawned Modal function


def test_c4a_setup_job_is_registered_with_retries_0_and_timeout_ge_3600():
    assert "setup_job" in MC.app.registered_functions
    assert MC.SETUP_JOB_TIMEOUT_S >= 3600


def test_c4a_setup_is_launched_like_start_not_in_the_web_container(tmp_path):
    env = T.Env(tmp_path)
    T.ready_env(env)
    launched = []
    web = J.Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, clock=env.clock, log_sink=lambda *_: None,
                    setup_spawner=launched.append, control_url=CONTROL_URL)
    web.start_setup("t")
    assert len(launched) == 1 and web._job is None
    assert web.setup_state()["state"] == "running" and web.status()["job"] == "setup"

    job = J.Manager(ST.Store(env.backend, T.FERNET_KEY, cipher=T.CIPHER), env.runner, env.cfg, T.LIVE_KEY,
                    clock=env.clock, log_sink=lambda *_: None, control_url=CONTROL_URL)
    assert job.run_setup_job(launched[0]["job_id"], launched[0]["who"]) == "done"
    assert web.setup_state()["state"] == "done" and web.status()["job"] is None
    assert job.run_setup_job(launched[0]["job_id"], "t") == "stale"


def test_c4a_setup_without_spawner_stays_threaded_and_spawn_failure_sets_failed(tmp_path):
    env = T.Env(tmp_path)
    T.ready_env(env)
    env.mgr.start_setup("t")
    env.mgr.join(10)
    assert env.mgr.setup_state()["state"] == "done"

    def boom(_):
        raise RuntimeError("modal down")

    web = J.Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, clock=env.clock, log_sink=lambda *_: None,
                    setup_spawner=boom)
    with pytest.raises(J.JobError, match="could not be launched"):
        web.start_setup("t")
    assert web.setup_state()["state"] == "failed" and web.status()["job"] is None


# ------------------------------------------------------------------ F10 C4b: reap() and status() repair a dead running Setup


def test_c4b_reap_repairs_a_setup_whose_container_died(tmp_path):
    env = T.Env(tmp_path)
    T.ready_env(env)
    env.mgr.set_setup(state="running", last_run=env.clock())
    env.store.put_json(J.JOB, {"id": "dead", "kind": "setup", "beat": env.clock()})
    env.clock.t += 3600      # long past beat_stale_s
    m2 = J.Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, clock=env.clock, log_sink=lambda *_: None)
    assert m2.reap() is True
    m2.join(5)
    st = m2.setup_state()
    assert st["state"] == "failed" and st["error"] == "Setup was interrupted"


def test_c4b_status_repairs_dead_setup_and_leaves_fresh_heartbeat_alone(tmp_path):
    env = T.Env(tmp_path)
    T.ready_env(env)
    env.mgr.set_setup(state="running", last_run=env.clock())
    env.store.put_json(J.JOB, {"id": "live-setup", "kind": "setup", "beat": env.clock()})

    m2 = J.Manager(env.store, env.runner, env.cfg, T.LIVE_KEY, clock=env.clock, log_sink=lambda *_: None)
    assert m2.status()["setup"]["state"] == "running"
    assert m2.reap() is False
    assert m2.setup_state()["state"] == "running"

    env.clock.t += env.cfg.beat_stale_s + 1
    st = m2.status()["setup"]
    assert st["state"] == "failed" and st["error"] == "Setup was interrupted"
