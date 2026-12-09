"""Control service fixes before the demo: a second Stop while a stop job runs, a Start whose Store write fails, and the app's
stream replay, error card, retry, single-flight actions and stable buttons (wiring checked on app.js)."""
import pathlib
import shutil
import subprocess
import threading

import pytest
from test_control_t225 import LIVE_URL, Env, ready_env

APP_JS = (pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "control" / "static" / "app.js")
NODE = shutil.which("node")


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_a_second_stop_while_the_stop_job_runs_is_not_an_error(env):
    ready_env(env)
    gate = threading.Event()
    real_stop = env.runner.stop

    def slow_stop(e, log):
        gate.wait(5)
        real_stop(e, log)
    env.runner.stop = slow_stop
    env.mgr.set_live(state="warming", url=LIVE_URL, until=env.clock.t + 3600)
    assert env.post("/api/c/stop").status_code == 202
    second = env.post("/api/c/stop")      # the dashboard's Stop and the app's, close together
    gate.set()
    assert second.status_code == 202, second.text
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopped"


def test_a_start_whose_store_write_fails_lets_the_job_go(env):
    ready_env(env)
    real_audit = env.mgr.audit

    def audit(who, what, detail=""):
        if what == "start":
            raise RuntimeError("store down")
        return real_audit(who, what, detail)
    env.mgr.audit = audit
    with pytest.raises(RuntimeError, match="store down"):
        env.mgr.start_live(5, "t")
    assert env.mgr._job is None and env.mgr.job_record() is None
    env.mgr.audit = real_audit
    job_id = env.mgr._begin("setup")      # the next job is not refused with 409
    assert job_id
    with env.mgr._lock:
        env.mgr._job = None


def test_the_app_wiring():
    js = APP_JS.read_text()
    # a replayed "state" event asks for the status instead of being applied (an old "ready" re-fired the hand-over)
    assert 'named("state", (d) => { if (status && d && (d.live || d.setup)) refresh(); });' in js
    assert "applyStatus({ ...status, ...d })" not in js
    # a good poll clears only an error that a failed poll showed
    assert "if (pollErr) clearError();" in js and "showError(e); pollErr = true;" in js
    # "Try again" after a failed first load runs the whole start again
    assert "function retry() { return poll ? refresh() : boot(); }" in js and '"Try again", refresh]' not in js
    assert "clearInterval(poll); poll = 0;" in js
    # single-flight Setup, Start and Add 30 minutes; Stop is never held back
    for fn in ("doSetup() { act(", "doExtend() {\n    act("):
        assert fn in js, fn
    start = js[js.index("function doStart()"):js.index("function askStop()")]
    assert "act(async () => {" in start
    stop = js[js.index("function doStop()"):js.index("function doExtend()")]
    assert "guard(async () => {" in stop and "act(async" not in stop
    # a hung GET is given up; the stopping card has Stop again after a failed stop; buttons rebuilt only on change; the old banner goes
    assert "AbortSignal.timeout(GET_TIMEOUT_MS)" in js and 'button("Stop again", "primary", doStop)' in js
    assert "acts.dataset.key !== key" in js
    assert 'prevLive === "stopped" && !stopping) show($("banner"), false);' in js


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_app_js_parses():
    r = subprocess.run([NODE, "--check", str(APP_JS)], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
