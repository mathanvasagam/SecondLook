"""T235: Stop ends the running containers of lv-live (min_containers 0 alone left one up for the 300 s scale-down window). The stop with a
fake Modal API; the control runner's stop with a fake child; the control service shows "Stopped" only when no container is left; the
`modal_live.py::stop` path uses the same code."""
import json
import re

import pytest
from test_control_t225 import LIVE_URL, TOKEN_ID, TOKEN_SECRET, Env, ready_env

import modal_live as ML
from secondlook.control import live_stop as LS
from secondlook.control import runner as R


class FakeApi:
    """Containers that end `lag` polls after their stop; `late` = a container that appears after the first poll (a page reconnecting)."""

    def __init__(self, running=("ta-1", "ta-2"), lag=1, deployed=True, stuck=(), late=()) -> None:
        self.running, self.lag, self.deployed, self.stuck, self.late = list(running), lag, deployed, set(stuck), list(late)
        self.stops: list[str] = []
        self.polls = 0
        self.asked: dict[str, int] = {}

    def app_id(self, name):
        return "ap-1" if self.deployed and name == "lv-live" else None

    def containers(self, app_id):
        assert app_id == "ap-1"
        self.polls += 1
        if self.polls == 2:
            self.running += self.late
        self.running = [t for t in self.running if t in self.stuck or t not in self.asked or self.polls - self.asked[t] < self.lag]
        return list(self.running)

    def stop(self, task):
        self.stops.append(task)
        self.asked[task] = self.polls


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def run(api, wait_s=30.0):
    c, lines = Clock(), []
    res = LS.stop_containers("lv-live", api=api, wait_s=wait_s, poll_s=3.0, sleep=c.sleep, clock=c, say=lines.append)
    return res, lines, c.t


def test_every_container_is_stopped_once_and_the_stop_waits_until_none_is_left():
    api = FakeApi(lag=2)
    res, lines, waited = run(api)
    assert api.stops == ["ta-1", "ta-2"] and res == {"app": "lv-live", "deployed": True, "stopped": ["ta-1", "ta-2"], "left": []}
    assert waited == 6.0 and lines[-1] == "stop: lv-live: no container left"


def test_a_container_that_starts_while_stopping_is_stopped_too():
    api = FakeApi(running=("ta-1",), late=("ta-9",))
    res, _, _ = run(api)
    assert api.stops == ["ta-1", "ta-9"] and res["left"] == []


def test_a_container_that_does_not_end_is_reported_after_the_wait():
    api = FakeApi(stuck=("ta-2",))
    res, lines, waited = run(api, wait_s=12.0)
    assert res["left"] == ["ta-2"] and api.stops == ["ta-1", "ta-2"] and waited == 12.0      # asked once, not again every poll
    assert lines[-1] == "stop: lv-live: 1 container(s) still running"


def test_nothing_to_stop():
    res, lines, _ = run(FakeApi(running=()))
    assert res["stopped"] == [] and res["left"] == [] and res["deployed"]
    res, lines, _ = run(FakeApi(deployed=False))
    assert res == {"app": "lv-live", "deployed": False, "stopped": [], "left": []} and "not deployed" in lines[0]


def test_the_modal_api_uses_the_installed_clients_calls():
    pytest.importorskip("modal")
    api = LS.ModalApi()      # no network until a call is made
    assert callable(api._tasks) and callable(api._stop)
    from modal_proto import api_pb2
    assert {"app_id", "environment_name"} <= set(api_pb2.TaskListRequest.DESCRIPTOR.fields_by_name)
    assert {"task_id", "app_id"} <= set(api_pb2.TaskStats.DESCRIPTOR.fields_by_name)
    assert set(api_pb2.ContainerStopRequest.DESCRIPTOR.fields_by_name) == {"task_id"}


def test_modal_live_stop_uses_the_same_code():
    lines = []
    res = ML.stop_live_containers("lv-live", api=FakeApi(lag=0), say=lines.append)
    assert res["stopped"] == ["ta-1", "ta-2"] and res["left"] == []


# ------------------------------------------------------------------ the control runner
class Done:
    def __init__(self, out="", rc=0, err="") -> None:
        self.stdout, self.returncode, self.stderr = out, rc, err


def result(stopped=(), left=(), undeployed=True):      # T237: the control service's stop also stops the app
    d = {"app": "lv-live", "deployed": True, "stopped": list(stopped), "left": list(left), **({"undeployed": True} if undeployed else {})}
    return f"min_containers 0\nstop: ...\n{LS.RESULT_TAG}{json.dumps(d)}\n"


ENV = {"MODAL_TOKEN_ID": TOKEN_ID, "MODAL_TOKEN_SECRET": TOKEN_SECRET}


def test_the_runner_stop_ends_the_containers_and_says_so():
    got, lines = {}, []

    def fake_run(argv, env=None, timeout=None, **kw):
        got.update(argv=argv, env=env, timeout=timeout)
        return Done(result(["ta-1"]))
    R.SubprocessRunner(code_dir="/repo", run=fake_run).stop(ENV, lines.append)
    assert got["argv"][-1] == "stop" and got["timeout"] == R.STOP_TIMEOUT_S and got["env"]["PYTHONPATH"].split(":")[0] == "/repo/src"
    assert lines == ["lv-live: min_containers=0", "lv-live: 1 container(s) stopped", "lv-live: app stopped; a page cannot start it (Start deploys it again)",
                     "lv-live: no container left"]
    assert "stop_containers(app" in R.CHILD_LIVE and 'if act == "stop"' in R.CHILD_LIVE


@pytest.mark.parametrize(("out", "msg"), [(result(["ta-1"], ["ta-1"]), "1 container(s) still running"), ("min_containers 0\n", "gave no result"),
                                          (LS.RESULT_TAG + "{bad\n", "gave no result")])
def test_the_runner_stop_fails_while_a_container_is_left(out, msg):
    with pytest.raises(RuntimeError, match=re.escape(msg)):
        R.SubprocessRunner(run=lambda *a, **k: Done(out)).stop(ENV, lambda s: None)


def test_the_runner_stop_of_an_app_that_is_not_deployed():
    calls, lines = [], []

    def fake_run(argv, **kw):
        calls.append(argv[-1])
        return Done("", 1, "modal.exception.NotFoundError: App lv-live not found")
    R.SubprocessRunner(run=fake_run).stop(ENV, lines.append)
    assert calls == ["stop", "exists"] and lines == ["lv-live: not deployed, nothing to stop"]


# ------------------------------------------------------------------ the control service: "Stopped" only when no container is left
class LeftRunner:
    """FakeRunner.stop that fails (a container still running) `fails` times, then succeeds."""

    def __init__(self, runner, fails: int) -> None:
        self.runner, self.fails = runner, fails

    def __call__(self, env, log):
        self.runner.calls.append("stop")
        if self.fails > 0:
            self.fails -= 1
            raise RuntimeError("lv-live: 1 container(s) still running after the stop")
        log("lv-live: no container left")


def test_the_app_shows_stopped_only_when_no_container_is_left(tmp_path):
    env = Env(tmp_path)
    ready_env(env)
    env.runner.stop = LeftRunner(env.runner, 1)
    env.mgr.set_live(state="ready", url=LIVE_URL, until=env.clock.t + 3600)
    assert env.post("/api/c/stop").status_code == 202
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopping"      # a container is still running: not "Stopped"
    assert env.get("/api/c/status").json()["live"]["state"] == "stopping"
    assert env.mgr.reap() is True      # the scheduled function tries again
    env.wait_job()
    assert env.mgr.live_state()["state"] == "stopped" and env.runner.calls.count("stop") == 2
