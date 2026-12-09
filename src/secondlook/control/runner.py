"""T225: what the jobs do on a Modal account. `Runner` is the interface (tests use a fake); `SubprocessRunner` is the real one.

Every call that uses an account runs the Modal client in a CHILD process whose environment is built from scratch: the token pair is in
`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` there and nowhere else (never in argv, never in this process's environment). Output lines of a
child go through `store.scrub` before they reach a log."""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading

from secondlook.control.restore import restore_from_hf
from secondlook.control.store import scrub

CODE_DIR = os.environ.get("LV_CODE_DIR", "/repo")
LIVE_APP = "lv-live"
CONTROL_APP = "lv-control"      # = modal_control.APP_NAME; T302: Setup deploys it on the target too
ENV_VAR = "MODAL_ENVIRONMENT"   # T302: the target environment; it reaches a child only through the account's env (account_env)
DICTS = ("lv-live-start", "lv-control-state")      # T302: = START_DICT, modal_control.DICT_NAME (created by Setup)
ENV_MISSING_RC = 4              # CHILD_VERIFY's exit code when the environment does not exist on the account
SECRET_HF, SECRET_KEY = "lv-hf", "lv-live-key"
SECRET_CONFIRM, SECRET_FACE = "lv-confirm-token", "lv-face-key"
VOLUMES = ("lv-hf-cache", "lv-bench", "lv-live-data")
KEEP_ENV = ("PATH", "LANG", "LC_ALL", "TZ", "PYTHONPATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "LV_LIVE_APP", "LV_LIVE_GPU", "LV_LIVE_CONFIRM",
            "LV_PROPOSER_MODEL", "LV_PROPOSER_GIB", "LV_STT", "LV_TTS", "LV_TTS_ENGINE",
            "LV_NOTIFY_SECRET", "LV_NOTIFY", "LV_PUSH", "LV_MULTI_CAM", "LV_BUDGET_USD", "LV_BUDGET_START")
# not LV_CONTROL_URL: T327 (F10-C3), a stale value in this environment must not reach a deploy; jobs.py passes the current one explicitly
RESULT_TAG = "LV_TEST_RESULT "
START_DICT = "lv-live-start"      # T241 (C-58, audit 4.1): lv-live writes its start-up step here: keys step, index, of, failed, error
START_KEYS = ("step", "index", "of", "failed", "error")


class AccountError(Exception):
    """The token pair (or the HF token) was not accepted. The message is safe to show."""


CONTROL_SERVE_URL = re.compile(r"https://[A-Za-z0-9.-]+-serve(?:-[a-z0-9]+)?\.[A-Za-z0-9.-]*modal\.run")


def control_url_in(lines) -> str | None:
    """The address of lv-control's `serve` in the lines of `modal deploy scripts/modal_control.py` ("Created web function serve =>
    https://<workspace>--lv-control-serve....modal.run"), or None."""
    for line in reversed(list(lines or [])):
        m = CONTROL_SERVE_URL.search(str(line))
        if m and "lv-control" in m.group(0):
            return m.group(0)
    return None


class Runner:
    def verify_account(self, token_id: str, token_secret: str, environment: str | None = None) -> str:
        """-> the workspace. T302: with `environment`, it must exist on the account."""
        raise NotImplementedError

    def verify_hf(self, token: str) -> str:
        raise NotImplementedError

    def spend(self, env: dict, since: str | None = None) -> dict:
        """{"used": dollars} on the account since `since` (ISO time, UTC). T241 (C-66): the budget is the Manager's, not the runner's."""
        raise NotImplementedError

    def create_secrets(self, env: dict, secrets: dict, log) -> None:
        raise NotImplementedError

    def create_missing_secrets(self, env: dict, secrets: dict, log) -> list[str]:
        """Create each Secret of `secrets` {name: {KEY: value}} only when it does not exist on the account; an existing one is left as it
        is. -> the names that were created (never the values)."""
        raise NotImplementedError

    def create_volumes(self, env: dict, log) -> None:
        raise NotImplementedError

    def create_dicts(self, env: dict, log) -> None:
        """T302: the Modal Dicts of DICTS (create if missing; what is in them is kept)."""
        raise NotImplementedError

    def deploy_control(self, env: dict, log) -> str | None:
        """T302: `modal deploy scripts/modal_control.py` on the target (lv-control with its reaper). -> its address, or None."""
        raise NotImplementedError

    def use_dataset_code(self, hf_token: str, log) -> None:
        """Deploy from the private dataset's code archive (the cloud copy), not from the code baked into lv-control. A runner without
        it (the tests' fakes) keeps its code dir."""

    def restore(self, env: dict, log) -> None:
        """The restore runs the modal_hf_export.py of the code dir (the dataset's code archive, where fetch_weights put the weights
        that script's images add), not lv-control's baked copy (which has no weights: "local file /repo/models/... does not exist")."""
        code_dir = getattr(self, "code_dir", None)
        script = pathlib.Path(code_dir) / "scripts" / "modal_hf_export.py" if code_dir else None
        if script is not None and script.is_file():
            restore_from_hf(env, log, script=script)
        else:
            restore_from_hf(env, log)

    def is_deployed(self, env: dict) -> bool:
        raise NotImplementedError

    def fetch_weights(self, hf_token: str, log) -> None:
        """Put the weights that `modal_live.py` copies into the image under the code dir (from the private dataset; sha256 checked)."""
        raise NotImplementedError

    def deploy(self, env: dict, log, cancel: threading.Event | None = None) -> None:
        """T241 (C-59): when `cancel` is set the deploy child is killed."""
        raise NotImplementedError

    def start_progress(self, env: dict) -> dict | None:
        """T241 (C-58): lv-live's start-up step {step, index, of, failed, error} from the Modal Dict `lv-live-start`, or None."""
        return None

    def run_unit_tests(self, env: dict, log) -> dict:
        raise NotImplementedError

    def live_url(self, env: dict) -> str:
        raise NotImplementedError

    def warm(self, env: dict, log) -> None:
        raise NotImplementedError

    def stop(self, env: dict, log) -> None:
        raise NotImplementedError


# ------------------------------------------------------------------ child scripts (run with `python -c`, secrets only in the child env)

CHILD_VERIFY = r"""
import json, os, sys, modal
c = modal.Client.from_env()
c.hello()
env = os.environ.get("MODAL_ENVIRONMENT")
if env and env not in [e.name for e in modal.Environment.objects.list()]:      # T302: a target environment must exist
    sys.exit(4)
list(modal.Secret.objects.list())
name = ""
try:  # the workspace of the token: `modal token info` prints "Workspace: <name> (<id>)"
    import re, subprocess, sys
    out = subprocess.run([sys.executable, "-m", "modal", "token", "info"], capture_output=True, text=True, timeout=40).stdout
    m = re.search(r"^Workspace:\s*(\S+)", out, re.M)
    name = m.group(1) if m else ""
except Exception:
    pass
print(json.dumps({"workspace": str(name or "unknown")}))
"""
CHILD_SPEND = """
import datetime, json, os, modal.billing as b
start = datetime.datetime.fromisoformat(os.environ["LV_BUDGET_START"])
start = start.astimezone(datetime.UTC) if start.tzinfo else start.replace(tzinfo=datetime.UTC)   # Modal wants UTC
rows = b.workspace_billing_report(start=start, resolution="h")   # daily rows leave out the partial first day (39.54 vs 47.87)
print(json.dumps({"used": float(sum(r["cost"] for r in rows))}))
"""
CHILD_SECRETS = """
import inspect, json, os, modal


def replace_secret(name, vals):
    # T326: one overwrite request, as `modal secret create --force` (modal 1.5.0: _Secret._create_deployed(..., overwrite=True));
    # a failed request leaves the old Secret in place. Same logic as scripts/modal_hf_export.replace_secret (a test runs both).
    fn = getattr(modal.Secret, "_create_deployed", None)      # marked hidden in Modal: its signature is checked first
    try:
        params = list(inspect.signature(fn).parameters) if callable(fn) else []
    except (TypeError, ValueError):
        params = []
    if params[:2] == ["deployment_name", "env_dict"] and "overwrite" in params:
        fn(name, vals, overwrite=True)
        return "overwrite"
    if name not in {getattr(s, "name", None) for s in modal.Secret.objects.list()}:
        modal.Secret.objects.create(name, vals)
    else:  # one update request: the old values stay until it succeeds (every Secret here has one fixed key)
        modal.Secret.from_name(name).update(vals)
    return "fallback"


for name, vals in json.loads(os.environ["LV_CHILD_PAYLOAD"]).items():
    print("secret", name, "ok", "(" + replace_secret(name, vals) + ")")
"""
CHILD_SECRETS_MISSING = """
import json, os, modal
from modal.exception import NotFoundError
for name, vals in json.loads(os.environ["LV_CHILD_PAYLOAD"]).items():
    try:
        modal.Secret.from_name(name).hydrate()
    except NotFoundError:      # only "does not exist" creates: any other error (network, auth) stops the step, never replaces a key
        modal.Secret.objects.create(name, vals)
        print("secret", name, "created")
    else:
        print("secret", name, "exists, kept")
"""
CHILD_VOLUMES = """
import json, os, modal
for name in json.loads(os.environ["LV_CHILD_PAYLOAD"]):
    modal.Volume.from_name(name, create_if_missing=True).hydrate()
    print("volume", name, "ok")
"""
CHILD_DICTS = """
import json, os, modal
for name in json.loads(os.environ["LV_CHILD_PAYLOAD"]):
    modal.Dict.from_name(name, create_if_missing=True).hydrate()
    print("dict", name, "ok")
"""
CHILD_LIVE = """
import json, os, sys, modal
app = os.environ.get("LV_LIVE_APP", "lv-live")
cls = modal.Cls.from_name(app, "Live")
act = sys.argv[1]
def deployed():      # T237: the app in the DEPLOYED state (a stopped app is not); Cls.hydrate alone does not tell
    from modal.experimental import list_deployed_apps
    return any(a.name == app for a in list_deployed_apps())
if act == "exists":
    cls.hydrate()          # on the class: an instance's attribute lookup turns `hydrate` into a method of Live
    sys.exit(0 if deployed() else 3)
live = cls()
if act == "url":
    print(live.web.get_web_url())
elif act == "warm":
    modal.Dict.from_name("lv-live-start", create_if_missing=True).clear()      # T241: no step of the previous start is read
    live.update_autoscaler(min_containers=1)
    print("min_containers", 1, flush=True)
elif act == "stop":
    from secondlook.control.live_stop import RESULT_TAG, stop_containers
    if deployed():
        live.update_autoscaler(min_containers=0)
        print("min_containers", 0, flush=True)
    # T235: the running containers end now (not after the scale-down window); T237: then the app stops (a page cannot wake it)
    res = stop_containers(app, say=lambda m: print(m, flush=True), undeploy=True)
    print(RESULT_TAG + json.dumps(res), flush=True)
elif act == "progress":
    d = modal.Dict.from_name("lv-live-start", create_if_missing=True)
    print(json.dumps({k: d.get(k) for k in ("step", "index", "of", "failed", "error")}), flush=True)
else:
    sys.exit("unknown action " + act)
"""
STOP_TIMEOUT_S = 300.0      # T235: min_containers 0, then each container stopped and waited for (live_stop.WAIT_S); T237: the app stop


def image_builder_version() -> str:
    """The newest image builder version the installed Modal client supports (2025.06 for modal 1.5.0). A new workspace defaults to a
    newer one (2026.10 on 3 Dec 2026) that this client refuses ("This version of the modal client supports the following image builder
    versions ..."), so every child pins it (MODAL_IMAGE_BUILDER_VERSION, Modal's own setting): the images are built as tested."""
    try:
        import typing

        from modal._image import ImageBuilderVersion
        got = sorted(v for v in typing.get_args(ImageBuilderVersion) if v[:1].isdigit())
        return got[-1] if got else "2025.06"
    except Exception:  # noqa: BLE001 - a client without that module: the version pinned for modal 1.5.0
        return "2025.06"


def child_env(account_env: dict, extra: dict | None = None) -> dict:
    """The environment of a child that talks to Modal as `account_env`: a few harmless variables, the token pair, the image builder
    version this client supports (unless set), `extra`."""
    env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
    env["HOME"] = tempfile.gettempdir()
    env["MODAL_IMAGE_BUILDER_VERSION"] = os.environ.get("MODAL_IMAGE_BUILDER_VERSION") or image_builder_version()
    env.update(account_env)
    env.update(extra or {})
    return env


def stop_result(stdout: str) -> dict | None:
    """T235: the stop child's result line (live_stop.RESULT_TAG + JSON with "stopped" and "left" id lists), or None."""
    from secondlook.control.live_stop import RESULT_TAG
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_TAG):
            try:
                d = json.loads(line[len(RESULT_TAG):])
                return {"stopped": [str(x) for x in d.get("stopped", [])], "left": [str(x) for x in d.get("left", [])],
                        "deployed": d.get("deployed", True) is not False, "undeployed": d.get("undeployed") is True}
            except (ValueError, AttributeError):
                return None
    return None


class SubprocessRunner(Runner):
    def __init__(self, code_dir: str = CODE_DIR, python: str = sys.executable, run=subprocess.run, popen=subprocess.Popen,
                 http_get=None) -> None:
        self.code_dir, self.python, self._run, self._popen, self._http_get = code_dir, python, run, popen, http_get

    def _secrets_of(self, env: dict, extra: dict | None = None) -> list[str]:
        vals = [v for k, v in env.items() if k.startswith("MODAL_TOKEN")]
        for d in (extra or {}).values():
            vals += list(d.values()) if isinstance(d, dict) else []
        return vals

    def _child(self, argv: list[str], env: dict, timeout: float, cwd: str | None = None) -> subprocess.CompletedProcess:
        return self._run(argv, env=env, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)

    def _stream(self, argv: list[str], env: dict, log, timeout: float = 7200.0, secrets: list[str] | None = None,
                cancel: threading.Event | None = None) -> tuple[int, list[str]]:
        """Run a child and pass its output lines (scrubbed) to `log`. -> (exit code, the scrubbed lines). T241: a set `cancel` kills it."""
        p = self._popen(argv, env=env, cwd=self.code_dir if pathlib.Path(self.code_dir).is_dir() else None, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
        if cancel is not None:
            def watch() -> None:
                while p.poll() is None:
                    if cancel.wait(0.5):
                        p.kill()
                        return
            threading.Thread(target=watch, name="kill-on-stop", daemon=True).start()
        lines: list[str] = []
        sec = secrets or self._secrets_of(env)
        try:
            for raw in p.stdout:
                line = scrub(raw.rstrip("\n"), sec)
                lines.append(line)
                log(line)
            return p.wait(timeout=timeout), lines
        finally:
            if p.poll() is None:
                p.kill()

    def verify_account(self, token_id: str, token_secret: str, environment: str | None = None) -> str:
        env = child_env({"MODAL_TOKEN_ID": token_id, "MODAL_TOKEN_SECRET": token_secret, **({ENV_VAR: environment} if environment else {})})
        try:
            r = self._child([self.python, "-c", CHILD_VERIFY], env, 60.0)
        except subprocess.TimeoutExpired as e:
            raise AccountError("Modal did not answer in time") from e
        if r.returncode == ENV_MISSING_RC and environment:
            raise AccountError(f"the Modal environment {environment} does not exist on this account "
                               f"(create it first: modal environment create {environment})")
        if r.returncode != 0:
            raise AccountError("Modal did not accept this token pair")
        try:
            return str(json.loads(r.stdout.strip().splitlines()[-1])["workspace"])[:80]
        except (ValueError, KeyError, IndexError) as e:
            raise AccountError("Modal answered, but the workspace could not be read") from e

    def verify_hf(self, token: str) -> str:
        import httpx
        get = self._http_get or httpx.get
        r = get("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {token}"}, timeout=20.0)
        if r.status_code != 200:
            raise AccountError("Hugging Face did not accept this token")
        d = r.json()
        role = ((d.get("auth") or {}).get("accessToken") or {}).get("role")
        if role not in ("write", "admin"):
            raise AccountError("the Hugging Face token needs the write role")
        return str(d.get("name") or "")[:80]

    def spend(self, env: dict, since: str | None = None) -> dict:
        start = since or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-01T00:00:00+00:00")
        r = self._child([self.python, "-c", CHILD_SPEND], child_env(env, {"LV_BUDGET_START": start}), 120.0)
        if r.returncode != 0:
            raise RuntimeError("the spend report could not be read")
        return {"used": round(float(json.loads(r.stdout.strip().splitlines()[-1])["used"]), 2)}

    def _payload_child(self, code: str, env: dict, payload, log) -> None:
        argv = [self.python, "-c", code]
        e = child_env(env, {"LV_CHILD_PAYLOAD": json.dumps(payload)})
        sec = self._secrets_of(env, payload if isinstance(payload, dict) else None)
        rc, _ = self._stream(argv, e, log, 600.0, sec + [json.dumps(payload)])
        if rc != 0:
            raise RuntimeError("a Modal step failed (see the lines above)")

    def create_secrets(self, env: dict, secrets: dict, log) -> None:
        self._payload_child(CHILD_SECRETS, env, secrets, log)

    def create_missing_secrets(self, env: dict, secrets: dict, log) -> list[str]:
        created: list[str] = []

        def note(line: str) -> None:
            parts = line.split()
            if len(parts) == 3 and parts[0] == "secret" and parts[2] == "created" and parts[1] in secrets:
                created.append(parts[1])
            log(line)
        self._payload_child(CHILD_SECRETS_MISSING, env, secrets, note)
        return created

    def create_volumes(self, env: dict, log) -> None:
        self._payload_child(CHILD_VOLUMES, env, list(VOLUMES), log)

    def create_dicts(self, env: dict, log) -> None:
        self._payload_child(CHILD_DICTS, env, list(DICTS), log)

    def deploy_control(self, env: dict, log) -> str | None:
        """-> the https address of lv-control's `serve` on the target account (from the deploy's output), or None."""
        rc, lines = self._stream([self.python, "-m", "modal", "deploy", f"{self.code_dir}/scripts/modal_control.py"], child_env(env), log, 1800.0)
        if rc != 0:
            raise RuntimeError(f"the deploy of {CONTROL_APP} failed (see the lines above)")
        return control_url_in(lines)

    def _live(self, env: dict, act: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
        src = f"{self.code_dir}/src"      # T235: the stop child imports secondlook.control.live_stop
        path = os.pathsep.join(x for x in (src, os.environ.get("PYTHONPATH", "")) if x)
        return self._child([self.python, "-c", CHILD_LIVE, act], child_env(env, {"PYTHONPATH": path}), timeout)

    def is_deployed(self, env: dict) -> bool:
        return self._live(env, "exists").returncode == 0

    def live_url(self, env: dict) -> str:
        r = self._live(env, "url")
        if r.returncode != 0:
            raise RuntimeError("the lv-live URL could not be read (is it deployed?)")
        return r.stdout.strip().splitlines()[-1].strip()

    def fetch_weights(self, hf_token: str, log) -> None:
        from secondlook.control.weights import fetch_weights
        fetch_weights(self.code_dir, hf_token, lambda line: log(scrub(str(line), [hf_token])))

    def use_dataset_code(self, hf_token: str, log) -> None:
        """The code of every deploy (lv-live, lv-control, the unit tests) from the private dataset's code archive: updating the dataset
        updates what Setup and Start deploy, without a laptop. When the dataset cannot be read, the code baked into lv-control is used
        and that is logged."""
        from secondlook.control.weights import code_from_dataset
        def say(line) -> None:
            log(scrub(str(line), [hf_token]))
        try:
            got = code_from_dataset(hf_token, say)
        except Exception as e:  # noqa: BLE001 - the baked code still deploys
            say(f"code: the dataset's code archive could not be used ({type(e).__name__}: {e}); deploying the code baked into lv-control")
            return
        self.code_dir = got["dir"]

    def deploy(self, env: dict, log, cancel: threading.Event | None = None) -> None:
        rc, _ = self._stream([self.python, "-m", "modal", "deploy", f"{self.code_dir}/scripts/modal_live.py"], child_env(env), log, 3600.0,
                             cancel=cancel)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("the deploy of lv-live was stopped")
        if rc != 0:
            raise RuntimeError("the deploy of lv-live failed (see the lines above)")

    def warm(self, env: dict, log) -> None:
        r = self._live(env, "warm")
        if r.returncode != 0:
            raise RuntimeError("min_containers=1 could not be set (is lv-live deployed?)")
        log("lv-live: min_containers=1")

    def start_progress(self, env: dict) -> dict | None:
        try:
            r = self._live(env, "progress", 60.0)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode != 0:
            return None
        try:
            d = json.loads((r.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        if not isinstance(d, dict) or all(d.get(k) is None for k in START_KEYS):
            return None
        return {k: d.get(k) for k in START_KEYS}

    def stop(self, env: dict, log) -> None:
        """min_containers 0, then every running container of lv-live stopped (T235), then the app itself (T237: no page can start it
        again; Start deploys it). Raises unless no container is left and the app is stopped, so the app shows "Stopped" only then (the
        job keeps "stopping" and the reaper tries again)."""
        r = self._live(env, "stop", STOP_TIMEOUT_S)      # always tried: a wrong "not deployed" answer must never skip a stop
        if r.returncode != 0 and "NotFoundError" in (r.stderr or "") and not self.is_deployed(env):
            log("lv-live: not deployed, nothing to stop")
            return
        if r.returncode != 0:
            tail = " | ".join((r.stderr or "").strip().splitlines()[-3:])
            raise RuntimeError("lv-live could not be stopped: " + scrub(tail, [env.get("MODAL_TOKEN_ID", ""), env.get("MODAL_TOKEN_SECRET", "")])[:300])
        res = stop_result(r.stdout or "")
        if res is not None and not res["deployed"]:      # T237: stopped before (an app stop), nothing runs
            log("lv-live: not deployed, nothing to stop")
            return
        log("lv-live: min_containers=0")
        if res is None:
            raise RuntimeError("lv-live: min_containers=0, but the containers' stop gave no result")
        if res["stopped"]:
            log(f"lv-live: {len(res['stopped'])} container(s) stopped")
        if res["left"]:
            raise RuntimeError(f"lv-live: {len(res['left'])} container(s) still running after the stop")
        if not res["undeployed"]:
            raise RuntimeError("lv-live: the containers ended, but the app was not stopped (a page could start it again)")
        log("lv-live: app stopped; a page cannot start it (Start deploys it again)")
        log("lv-live: no container left")

    def run_unit_tests(self, env: dict, log) -> dict:
        rc, lines = self._stream([self.python, "-m", "modal", "run", f"{self.code_dir}/scripts/modal_control.py::unit_tests"],
                                 child_env(env), log, 3600.0)
        for line in reversed(lines):
            if line.startswith(RESULT_TAG):
                d = json.loads(line[len(RESULT_TAG):])
                return {"passed": int(d["passed"]), "failed": int(d["failed"]), "skipped": int(d.get("skipped", 0)),
                        "failing": [str(x) for x in d.get("failing", [])][:50]}
        raise RuntimeError(f"the unit tests gave no result (exit code {rc})")
