"""T235: Stop ends the running containers of `lv-live`. Setting min_containers to 0 alone leaves the running container up for the scale-down
window (300 s, about $2/h, M159); after it, each container of the app is stopped through Modal's API and the stop waits until none is left.

The calls are the ones of the installed client (modal 1.5.0; checked against its source): `modal.experimental.list_deployed_apps()` for the
app id, and the `TaskList` / `ContainerStop` requests that `modal container list` / `modal container stop` send (modal/cli/container.py).
`ContainerStop` sends the container SIGINT, which Modal handles: the class's @modal.exit runs (the history store's last commit, the
service threads), so the container releases its sessions before it ends.

Used by `modal run scripts/modal_live.py::stop` and by the control service's Stop (`runner.CHILD_LIVE`, in a child process with the
account's token). Stdlib only at the top: Modal is imported by `ModalApi`.

T237: after the containers ended, the control service's Stop also stops the app (`undeploy=True`: the `AppStop` request that
`modal app stop` sends, modal/cli/app.py). min_containers 0 alone did not prevent a wake-up: a page that kept reconnecting (camera or
dashboard) started a new GPU container right after the stop (logs/live_session/live_full.log, "ready: 198.3 s"). A stopped app has no
web endpoint that can start a container; Start deploys it again (jobs.start_live: `is_deployed` is then False)."""
from __future__ import annotations

import time
from collections.abc import Callable

RESULT_TAG = "LV_STOP_RESULT "      # the child's result line (runner.SubprocessRunner.stop reads it)
WAIT_S = 90.0                       # a stopped container runs its exit handler first (history commit, service threads: about 10-30 s)
POLL_S = 3.0
UNDEPLOY_WAIT_S = 60.0              # T237: after the app stop, the wait for a container that started meanwhile to end


class ModalApi:
    """The four Modal calls, through the installed client (blocking wrappers of its async API, as its CLI does)."""

    def __init__(self, environment: str | None = None) -> None:
        from modal._object import _get_environment_name
        from modal._utils.async_utils import synchronizer
        from modal.client import _Client
        from modal.experimental import list_deployed_apps
        from modal_proto import api_pb2

        env = _get_environment_name(environment)
        self._apps = lambda: list_deployed_apps(env or "")

        @synchronizer.create_blocking
        async def tasks(app_id: str) -> list[str]:
            client = await _Client.from_env()
            res = await client.stub.TaskList(api_pb2.TaskListRequest(environment_name=env, app_id=app_id))
            return [t.task_id for t in res.tasks if t.app_id == app_id]

        @synchronizer.create_blocking
        async def stop(task_id: str) -> None:
            client = await _Client.from_env()
            await client.stub.ContainerStop(api_pb2.ContainerStopRequest(task_id=task_id))

        @synchronizer.create_blocking
        async def stop_app(app_id: str) -> None:      # T237: what `modal app stop` sends
            client = await _Client.from_env()
            await client.stub.AppStop(api_pb2.AppStopRequest(app_id=app_id, source=api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT))

        self._tasks, self._stop, self._stop_app = tasks, stop, stop_app

    def app_id(self, name: str) -> str | None:
        """The id of the deployed app `name`, or None when it is not deployed."""
        return next((a.app_id for a in self._apps() if a.name == name), None)

    def containers(self, app_id: str) -> list[str]:
        return list(self._tasks(app_id))

    def stop(self, task_id: str) -> None:
        self._stop(task_id)

    def stop_app(self, app_id: str) -> None:
        """T237: the deployment ends; its web endpoint can no longer start a container."""
        self._stop_app(app_id)


def stop_containers(app: str, api=None, wait_s: float = WAIT_S, poll_s: float = POLL_S, sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic, say: Callable[[str], None] = print, undeploy: bool = False,
                    undeploy_wait_s: float = UNDEPLOY_WAIT_S) -> dict:
    """Stop every running container of the deployed app `app` and wait (up to `wait_s`) until none is left. A container that starts
    while waiting (a page that reconnects) is stopped too. Call after min_containers is 0, so nothing starts one again by itself.
    T237 `undeploy`: then stop the app itself (no page request can start a container any more) and wait up to `undeploy_wait_s` for a
    container that started in between to end. -> {"app", "deployed", "stopped": [ids], "left": [ids still running after the wait]},
    with `undeploy` also "undeployed": True.
    T326: a failing `api.stop(task)` does not end the stop: its error type is logged (with the task id, no message text), the other
    containers are still stopped and the app stop still runs. The result then has "errors": [{"task", "type"}], and each such task
    counts in "left" (its stop was never confirmed), so runner.stop raises and the job stays "stopping" for the reaper. A clean stop
    gives the same result as before (no "errors" key)."""
    api = api or ModalApi()
    app_id = api.app_id(app)
    out: dict = {"app": app, "deployed": app_id is not None, "stopped": [], "left": []}
    if app_id is None:
        say(f"stop: {app} is not deployed: no container")
        return out
    asked: set[str] = set()
    errors: list[dict] = []
    t_end = clock() + wait_s
    while True:
        running = api.containers(app_id)
        for task in running:
            if task not in asked:
                asked.add(task)
                try:
                    api.stop(task)
                except Exception as e:      # noqa: BLE001  (T326: one failed stop must not skip the others or the app stop)
                    errors.append({"task": task, "type": type(e).__name__})
                    say(f"stop: container {task} of {app}: stop failed ({type(e).__name__})")
                    continue
                out["stopped"].append(task)
                say(f"stop: container {task} of {app} asked to stop")
        if not running or clock() >= t_end:
            out["left"] = running
            break
        sleep(poll_s)
    if undeploy:
        api.stop_app(app_id)      # after the graceful stops above: their exit handlers (the history commit) have run
        out["undeployed"] = True
        say(f"stop: {app}: app stopped (no page request can start it; Start deploys it again)")
        t_end = clock() + undeploy_wait_s
        while True:
            out["left"] = api.containers(app_id)
            if not out["left"] or clock() >= t_end:
                break
            sleep(poll_s)
    if errors:      # T326: never reported as a clean stop
        out["errors"] = errors
        out["left"] = list(out["left"]) + [e["task"] for e in errors if e["task"] not in out["left"]]
    say(f"stop: {app}: no container left" if not out["left"] else f"stop: {app}: {len(out['left'])} container(s) still running")
    return out
