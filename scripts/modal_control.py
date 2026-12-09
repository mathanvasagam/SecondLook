"""T225: `lv-control`, the control app on Modal (docs/CONTROL_APP_DESIGN.md): login, Modal account, Setup, Start / Stop, ready events.

    python-ml scripts/modal_control.py make_control_key      # once: creates the Modal Secret lv-control-key (Fernet key) if it is not there
    python-ml scripts/modal_control.py make_vapid_key        # T251, optional: the Secret lv-push-vapid (Web Push key); then LV_PUSH=1 modal deploy ...
    modal deploy scripts/modal_control.py                    # the web app `serve` (CPU 0.25, 512 MiB, min_containers=0) and the `reaper`
    modal run scripts/modal_control.py::deploy               # deploys, then prints the URL
    PYTHONPATH=src:scripts modal run scripts/modal_control.py::rotate_key   # new random access key -> ~/.config/secondlook/live_key (mode 600) and Secret lv-live-key; never printed
    modal run scripts/modal_control.py::check                # imports and a login round trip in the image; prints `check ok`
    modal run scripts/modal_control.py::unit_tests           # used by the Setup job: pytest tests/unit in a CPU container, prints LV_TEST_RESULT <json>
    modal run scripts/modal_control.py::unit_tests --select "test_app_t247 or test_c60" --tb long   # T304: a part (-k or node ids), full tracebacks

After `rotate_key`, redeploy lv-live and lv-control so that they read the new Secret value.
Secrets: lv-control-key (LV_CONTROL_KEY, the Fernet key of the store), lv-live-key (LV_LIVE_KEY, the owner key and the handoff HMAC key).
State: Modal Dict lv-control-state (encrypted secrets, session hashes, audit log, the running job and its heartbeat, events). The budget is
set in Settings (T241, C-66); without one, LV_BUDGET_USD and LV_BUDGET_START (ISO date, default: the first of the month) read at deploy are used.
T241 (C-54): a Start runs in the function `start_job` (its own container, spawned by the web app), not in a thread of `serve`.
T251: `serve` mounts the Volume lv-live-data at /data; the client logs of every page (and lv-live's own events and log tail) are in
/data/clientlogs/<day>/ (14 days, 20 MB a day). Read them from the laptop with `python-ml scripts/pull_logs.py --since 2h`.

Only stdlib (+ modal) at the top level; the secondlook modules are imported inside functions.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

try:
    import modal
except ImportError:  # the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = "/repo"
APP_NAME = "lv-control"
SECRET_CONTROL, SECRET_KEY, DICT_NAME = "lv-control-key", "lv-live-key", "lv-control-state"
# T251 (C-54): the Web Push (VAPID) private key, env LV_VAPID_PRIVATE (= push.SECRET_NAME / push.ENV_PRIVATE). Opt-in: `make_vapid_key`
# creates it, then deploy with LV_PUSH=1 (a deploy without it, or without the Secret, has no push and works as before).
SECRET_PUSH, PUSH_OPT_IN = "lv-push-vapid", "LV_PUSH"
# Item 5: the dead-man check's alert channel (control/alerting.py: LV_NTFY_URL, LV_NTFY_TOPIC, LV_NTFY_TOKEN, LV_WEBHOOK_URL). Opt-in like
# the push key: create the Secret lv-notify, then deploy with LV_NOTIFY=1; without it the reaper's service alert is a no-op.
SECRET_NOTIFY, NOTIFY_OPT_IN = "lv-notify", "LV_NOTIFY"
RESULT_TAG = "LV_TEST_RESULT "
# T251: the client logs live on the Volume lv-live already writes (`modal_live.DATA` = /data, Volume lv-live-data), in `clientlogs/`
LOG_VOLUME, LOG_MOUNT = "lv-live-data", "/data"
LOG_ROOT = f"{LOG_MOUNT}/clientlogs"
MAX_MINUTES = 240                                   # = configs/control.yaml jobs.max_minutes (a test checks it)
START_JOB_BUFFER_S = 40 * 60                        # T328: deploy, warm-up and stop buffer inside start_job timeout
START_JOB_TIMEOUT_S = MAX_MINUTES * 60 + START_JOB_BUFFER_S   # T241 (C-54): the longest period + 40 min for deploy, warm-up and stop
SETUP_JOB_TIMEOUT_S = 5400                          # T327 (F10-C4a): >= 3600 s for Setup (deploy + unit tests + control deploy)
# T241 (C-40): nodejs, so the browser-voice tests (node checks of the page scripts) run in Setup instead of being skipped
TEST_APT = ("libgl1", "libglib2.0-0", "espeak-ng", "nodejs")      # cv2 (opencv-python, pulled in by a dependency) needs libGL
CONTROL_PIP = ("fastapi", "uvicorn", "httpx", "websockets>=15", "pydantic", "pyyaml", "cryptography", "modal", "huggingface_hub==2.4.0", "hf-xet==1.8.0")      # hub: restore + weights (= HF_PIN of the export)
# The unit-test container: the pip set of the unit tests (T227's requirements.txt replaces it when it exists).
TEST_PIP = ("pytest", "numpy", "pydantic", "pyyaml", "fastapi", "uvicorn", "httpx", "websockets", "pillow", "opencv-python-headless", "scipy",
            "cryptography", "torch", "torchvision", "open_clip_torch", "timm", "einops", "av", "polars", "psutil", "requests", "matplotlib",
            "modal")
CHECK_IMPORTS = ("fastapi", "uvicorn", "httpx", "websockets.asyncio.client", "pydantic", "yaml", "cryptography.fernet", "modal", "huggingface_hub", "secondlook.control.auth",
                 "secondlook.control.config", "secondlook.control.handoff", "secondlook.control.headers", "secondlook.control.jobs",
                 "secondlook.control.runner", "secondlook.control.server", "secondlook.control.store", "secondlook.control.keys",
                 "secondlook.control.push", "secondlook.control.recovery", "secondlook.control.restore",      # T302: + recovery, restore
                 "secondlook.control.proxy")      # UI redesign section 12: the live proxy (websockets: its upstream sockets and uvicorn's)
IGNORE = ["**/__pycache__/**", "**/*.pyc"]


# ------------------------------------------------------------------ plain helpers (tested)

def failing_max() -> int:
    """How many failing test ids a result lists (LV_TEST_FAILING_MAX, default 50: the Setup job shows them)."""
    try:
        return max(1, int(os.environ.get("LV_TEST_FAILING_MAX") or 50))
    except ValueError:
        return 50


def parse_pytest(output: str) -> dict:
    """{"passed", "failed", "failing": [test ids]} from the text of `pytest -q -rf`: counts from the summary line, ids from the FAILED / ERROR lines."""
    summary = [ln for ln in output.splitlines() if re.search(r"\b(passed|failed|error|errors)\b", ln) and re.search(r"\bin [\d.]+s", ln)]
    line = summary[-1] if summary else ""
    n = {k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", line)) else 0 for k in ("passed", "failed", "error", "errors", "skipped")}
    failing = [m.group(2).split(" - ")[0].strip() for ln in output.splitlines() if (m := re.match(r"^(FAILED|ERROR) (\S.*)$", ln))]
    return {"passed": n["passed"], "failed": n["failed"] + n["error"] + n["errors"], "skipped": n["skipped"], "failing": failing[:failing_max()]}


def parse_junit(path) -> dict | None:
    """{"passed", "failed", "skipped", "failing"} from a pytest JUnit XML file, or None when it is missing or unreadable."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(str(path)).getroot()
    except (OSError, ET.ParseError):
        return None
    cases = root.iter("testcase")
    passed, skipped, failing = 0, 0, []
    for c in cases:
        bad = c.find("failure") is not None or c.find("error") is not None
        if bad:
            failing.append(f"{c.get('classname', '')}::{c.get('name', '')}")
        elif c.find("skipped") is None:
            passed += 1
        else:
            skipped += 1
    return {"passed": passed, "failed": len(failing), "skipped": skipped, "failing": failing[:failing_max()]}


def deploy_environment(env) -> dict:
    """T302: {"MODAL_ENVIRONMENT": name} when the deploy runs in a named Modal environment (Setup on a target environment), else {}; baked
    into the image (= modal_live.deploy_environment)."""
    v = (env.get("MODAL_ENVIRONMENT") or "").strip()
    return {"MODAL_ENVIRONMENT": v} if v else {}


# T317: the deploy-time environment copied into the image when set (non-empty), so the container reads what the deploy read. Of these only
# PUSH_OPT_IN changes a definition (the Secret lv-push-vapid of every function); LV_BUDGET_USD, LV_BUDGET_START and LV_LIVE_APP are
# run-time settings of the Manager. Never a secret value: the Secrets stay Modal Secrets.
DEPLOY_SWITCHES = ("LV_BUDGET_USD", "LV_BUDGET_START", "LV_LIVE_APP", "LV_CONTROL_URL", PUSH_OPT_IN, NOTIFY_OPT_IN,
                   "LV_NOTIFY_SECRET", "LV_MULTI_CAM",
                   # overrides of the features every Start deploys (control/jobs.py FEATURE_DEPLOY), e.g. LV_SUPPRESS=tag
                   "LV_STEP_S", "LV_KEEP_FPS", "LV_PROPOSER_ASYNC", "LV_PROPOSER_LONG_SIDE", "LV_ENGINE_LOCKS", "LV_FRAME_SYNC", "LV_SUPPRESS")


def image_env(env) -> dict:
    """T317: the environment of the image `_image`: the code paths, the DEPLOY_SWITCHES set in `env` and the deploy's Modal environment."""
    return {"PYTHONPATH": f"{CODE}/src:{CODE}/scripts", "LV_CODE_DIR": CODE,
            **{k: str(env[k]) for k in DEPLOY_SWITCHES if env.get(k)},
            **deploy_environment(env)}      # T302: the store (Dict lv-control-state) in the environment it was deployed to


def resolve_control_url(env=None) -> str:
    """T327 (F10-C3): https URL of `serve`, from `env` (LV_CONTROL_URL) or `modal.Function.from_name(APP_NAME, "serve").get_web_url()`."""
    env = os.environ if env is None else env
    url = (env.get("LV_CONTROL_URL") or "").strip().rstrip("/")
    if url:
        return url
    if modal is not None:
        try:
            url = (modal.Function.from_name(APP_NAME, "serve").get_web_url() or "").strip().rstrip("/")
            if url:
                return url
        except Exception as e:  # noqa: BLE001
            print(f"[control] control_url not resolved: {type(e).__name__}", flush=True)
    return ""


def build_manager(env=None, spawner=None, setup_spawner=None, control_url=None):
    """The Manager of the control app from the environment (the Modal Dict in the cloud). Imports the secondlook modules. `spawner`: how
    a Start is launched in its own container (T241, C-54; None: a thread); `setup_spawner`: how Setup is launched (T327; None: a thread)."""
    env = os.environ if env is None else env
    from secondlook.control import config, jobs, runner, store
    key = (env.get("LV_LIVE_KEY") or "").strip()
    if not key:
        raise RuntimeError(f"secret {SECRET_KEY} has no LV_LIVE_KEY")
    st = store.Store(store.DictBackend(DICT_NAME), (env.get("LV_CONTROL_KEY") or "").strip())
    url = (lambda: resolve_control_url(env)) if control_url is None else control_url
    return jobs.Manager(st, runner.SubprocessRunner(code_dir=CODE), config.load(), key, spawner=spawner,
                        setup_spawner=setup_spawner, control_url=url, pusher=build_pusher(st, env)), key


def build_pusher(st, env):
    """T251 (C-54): push.Push from LV_VAPID_PRIVATE (Secret lv-push-vapid), or None when it is not there or not a P-256 key (logged
    without the value)."""
    from secondlook.control import push
    value = (env.get(push.ENV_PRIVATE) or "").strip()
    if not value:
        return None
    try:
        return push.Push(st, value, sub=(env.get(push.ENV_SUB) or "").strip() or None)
    except ValueError as e:
        print(f"[control] push off: {e}", flush=True)      # the message names the variable, never its value
        return None


def build_logs(env=None, volume=None):
    """T251: the client log store on the Volume `LOG_VOLUME` (mounted at LOG_MOUNT; files under LV_CLIENTLOG_ROOT), or None when the
    root is not set. `volume`: the modal.Volume (commit after a write is left to the Volume's own background commit; reload before an
    admin read, so the live container's files are seen)."""
    env = os.environ if env is None else env
    root = (env.get("LV_CLIENTLOG_ROOT") or "").strip()
    if not root:
        return None
    from secondlook.control import clientlog
    return clientlog.LogStore(root, "control", reload=getattr(volume, "reload", None), commit=getattr(volume, "commit", None))


def build_app(env=None, spawner=None, volume=None, setup_spawner=None):
    from secondlook.control import config
    from secondlook.control.server import create_control_app
    kw = {"setup_spawner": setup_spawner} if setup_spawner is not None else {}
    mgr, key = build_manager(env, spawner, **kw)
    logs = build_logs(env, volume)
    return create_control_app(mgr, key, config.load(), **({"logs": logs} if logs is not None else {}))


def run_start_job(job_id: str, minutes: int, who: str, env=None) -> str:
    """The body of `start_job`: a Manager on the same Store runs the Start whose record the web app wrote."""
    mgr, _ = build_manager(env)
    return mgr.run_start_job(job_id, minutes, who)


def run_setup_job(job_id: str, who: str, env=None) -> str:
    """T327 (F10-C4a): the body of `setup_job`: a Manager on the same Store runs the Setup whose record the web app wrote."""
    mgr, _ = build_manager(env)
    return mgr.run_setup_job(job_id, who)


def run_check(say=print, cipher=None) -> str:
    """The imports of the image and a round trip through the app with a file store and a fake runner: login, status, CSRF refusal."""
    import importlib
    import tempfile
    for name in CHECK_IMPORTS:
        importlib.import_module(name)
    say(f"imports ok ({len(CHECK_IMPORTS)})", flush=True)
    from fastapi.testclient import TestClient

    from secondlook.control import config, jobs, keys, runner, store
    from secondlook.control.server import create_control_app
    with tempfile.TemporaryDirectory() as d:
        st = store.Store(store.FileBackend(pathlib.Path(d) / "s.json"), keys.new_fernet_key(), cipher=cipher)
        key = keys.new_key()
        app = create_control_app(jobs.Manager(st, runner.Runner(), config.load(), key, log_sink=lambda *_: None), key, config.load())
        c = TestClient(app, base_url="https://check")
        assert c.get("/healthz").status_code == 200
        assert c.get("/api/c/status").status_code == 401
        r = c.post("/api/c/login", json={"key": key})
        assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
        assert c.post("/api/c/logout", json={}).status_code == 403      # no CSRF header
        assert "content-security-policy" in r.headers
    say("check ok", flush=True)
    return "check ok"


TB_STYLES = ("auto", "long", "short", "line", "native", "no")      # pytest's --tb values
FULL_OUT_CHARS = 200_000      # T304: with --tb other than line, this much of the output's end is printed (the tracebacks), not 3000


def pytest_args(select: str = "", tb: str = "line") -> list[str]:
    """T304: the pytest arguments of `run_unit_tests` before --junitxml. `select` empty: all of tests/unit (the Setup job's run,
    unchanged); space-separated node ids or paths (each with "::", ending in ".py" or under "tests/"): only those; anything else: a
    pytest -k expression over tests/unit. `tb`: pytest's --tb style."""
    if tb not in TB_STYLES:
        raise ValueError(f"--tb must be one of {', '.join(TB_STYLES)}, not {tb!r}")
    select = (select or "").strip()
    words = select.split()
    if not words:
        targets = ["tests/unit"]
    elif all("::" in w or w.endswith(".py") or w.startswith("tests/") for w in words):
        targets = words
    else:
        targets = ["tests/unit", "-k", select]
    return ["-q", *targets, "-p", "no:cacheprovider", f"--tb={tb}", "-rfE"]


def run_unit_tests(say=print, root: str = CODE, select: str = "", tb: str = "line") -> dict:
    """pytest tests/unit in `root` (or the `select`ed part, see `pytest_args`); the result line that the Setup job reads is printed last."""
    import tempfile
    args = pytest_args(select, tb)
    xml = pathlib.Path(tempfile.mkdtemp()) / "junit.xml"
    p = subprocess.run([sys.executable, "-m", "pytest", *args, f"--junitxml={xml}"], cwd=root, capture_output=True, text=True,
                       timeout=3300, check=False)
    out = p.stdout + p.stderr
    # collection errors first (their cause, deduplicated), then the tail with the summary (T304: the whole tracebacks unless --tb line)
    causes = sorted({ln.strip() for ln in out.splitlines() if ln.startswith("E   ") or "Error: " in ln[:120]})[:40]
    say("\n".join(causes) + "\n" + out[-(3000 if tb == "line" else FULL_OUT_CHARS):], flush=True)
    res = parse_pytest(out)
    jx = parse_junit(xml)           # the counts from the JUnit file: the suite's text summary line does not always reach stdout
    if jx is not None:
        res["passed"], res["failed"], res["skipped"] = jx["passed"], jx["failed"], jx["skipped"]
        res["failing"] = res["failing"] or jx["failing"]
    if p.returncode not in (0, 1, 5) and res["failed"] == 0:
        res["failed"] = 1
        res["failing"] = res["failing"] or [f"pytest exit code {p.returncode}"]
    say(RESULT_TAG + json.dumps(res), flush=True)
    return res


def put_secret_force(name: str, vals: dict, run=subprocess.run) -> None:
    """Create or OVERWRITE a Modal Secret. `Secret.objects.create(..., allow_existing=True)` keeps the old value, so a rotation through it
    silently does nothing. The values go through a mode-600 JSON file in a private temp dir (never argv, never printed), removed after."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="lvsec-") as d:
        os.chmod(d, 0o700)
        f = pathlib.Path(d) / "s.json"
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(vals, fh)
        r = run([sys.executable, "-m", "modal", "secret", "create", name, "--from-json", str(f), "--force"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"modal secret create {name} failed (rc {r.returncode})")


def _sync_key_from_file() -> None:
    """Put the key file's current key into the Secret (repairs a rotation that only reached the file). Never printed."""
    from secondlook.control import keys
    put_secret_force(SECRET_KEY, {"LV_LIVE_KEY": pathlib.Path(keys.KEY_FILE).read_text().strip()})


def make_control_key(put=None) -> str:
    """Create the Secret lv-control-key (a Fernet key, never printed) unless it exists. -> "created" or "exists"."""
    from secondlook.control import keys
    if put is None:
        def put(name, vals):
            modal.Secret.objects.create(name, vals)
    try:
        modal.Secret.from_name(SECRET_CONTROL).hydrate()
        return "exists"
    except Exception as e:  # only "not found" means create
        if type(e).__name__ != "NotFoundError":
            raise
    put(SECRET_CONTROL, {"LV_CONTROL_KEY": keys.new_fernet_key()})
    return "created"


def make_vapid_key(put=None, exists=None) -> str:
    """T251 (C-54): create the Secret lv-push-vapid (LV_VAPID_PRIVATE: a new P-256 private value, never printed) unless it exists.
    -> "created" or "exists". Then deploy with LV_PUSH=1."""
    from secondlook.control import push
    if put is None:
        def put(name, vals):
            modal.Secret.objects.create(name, vals)
    if exists is None:
        def exists(name):
            try:
                modal.Secret.from_name(name).hydrate()
                return True
            except Exception as e:  # only "not found" means create
                if type(e).__name__ != "NotFoundError":
                    raise
                return False
    if exists(SECRET_PUSH):
        return "exists"
    put(SECRET_PUSH, {push.ENV_PRIVATE: push.new_private_value()})
    return "created"


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    app = modal.App(APP_NAME)

    def _tracked() -> set | None:
        """Git-tracked paths under ROOT (on the laptop), or None where there is no git (inside lv-control: /repo is already tracked-only)."""
        try:
            out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, timeout=30, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return set(out.splitlines()) or None

    _TRACKED = _tracked()

    def _with_code(img, tests: bool = False):
        # tests, docs, kaggle, phone, cloud (the bridge image the tests read), pyproject and requirements: the unit-test image (Setup)
        # copies them from here. docs, kaggle and phone hold build outputs and logs next to the sources, so only their git-tracked files
        # go in (cloud too).
        for d in ("src", "configs", "scripts", "assets", "tests"):
            if (ROOT / d).is_dir():
                img = img.add_local_dir(str(ROOT / d), f"{CODE}/{d}", ignore=IGNORE)
        for d in ("docs", "kaggle", "phone", "cloud"):
            if (ROOT / d).is_dir():
                if _TRACKED is None:
                    img = img.add_local_dir(str(ROOT / d), f"{CODE}/{d}", ignore=IGNORE)
                else:
                    for rel in sorted(x for x in _TRACKED if x.startswith(d + "/") and (ROOT / x).is_file()):
                        img = img.add_local_file(str(ROOT / rel), f"{CODE}/{rel}")
        for f in ("pyproject.toml", "requirements.txt", "requirements-parler.txt", "requirements-dev.txt"):
            if (ROOT / f).is_file():
                img = img.add_local_file(str(ROOT / f), f"{CODE}/{f}")
        return img

    _env = image_env(os.environ)
    _image = _with_code(modal.Image.debian_slim(python_version="3.12").pip_install(*CONTROL_PIP).env(_env).workdir(CODE))   # add_local_* last (Modal rule)
    _req = ROOT / "requirements.txt"
    _test_base = modal.Image.debian_slim(python_version="3.12").apt_install(*TEST_APT)
    _test_image = _with_code((_test_base.pip_install_from_requirements(str(_req)).pip_install("pytest") if _req.is_file()
                              else _test_base.pip_install(*TEST_PIP)).env({"PYTHONPATH": f"{CODE}/src:{CODE}/scripts", **({"LV_TEST_FAILING_MAX": os.environ["LV_TEST_FAILING_MAX"]} if os.environ.get("LV_TEST_FAILING_MAX") else {})}).workdir(CODE), tests=True)
    _secrets = [modal.Secret.from_name(SECRET_CONTROL), modal.Secret.from_name(SECRET_KEY)]
    if os.environ.get(PUSH_OPT_IN) == "1":      # T251 (C-54): only when opted in (the image carries LV_PUSH, so the container agrees)
        _secrets.append(modal.Secret.from_name(SECRET_PUSH))
    if os.environ.get(NOTIFY_OPT_IN) == "1":      # item 5: the dead-man check's ntfy / webhook settings
        _secrets.append(modal.Secret.from_name(SECRET_NOTIFY))

    @app.function(image=_image, secrets=_secrets, cpu=0.25, memory=512, timeout=START_JOB_TIMEOUT_S, retries=0)
    def start_job(job_id: str, minutes: int, who: str) -> str:
        """T241 (C-54): one Start (deploy if needed, warm, ready, auto-stop at `until`) in its own container, with a heartbeat in the
        Dict; the web container may scale down or be preempted meanwhile."""
        return run_start_job(job_id, minutes, who)

    @app.function(image=_image, secrets=_secrets, cpu=0.25, memory=512, timeout=SETUP_JOB_TIMEOUT_S, retries=0)
    def setup_job(job_id: str, who: str) -> str:
        """T327 (F10-C4a): one Setup in its own container, with a heartbeat in the Dict; the web container may scale down meanwhile."""
        return run_setup_job(job_id, who)

    _log_volume = modal.Volume.from_name(LOG_VOLUME, create_if_missing=True)      # T251: client logs (clientlog.py)

    # T241 (C-61): cpu=1 (0.25 made every status call slow)
    @app.function(image=_image, secrets=_secrets, cpu=1, memory=512, min_containers=0, max_containers=1, scaledown_window=300,
                  timeout=3600, volumes={LOG_MOUNT: _log_volume})
    @modal.concurrent(max_inputs=100)
    @modal.asgi_app()
    def serve():
        os.environ.setdefault("LV_CLIENTLOG_ROOT", LOG_ROOT)
        return build_app(spawner=lambda a: start_job.spawn(a["job_id"], a["minutes"], a["who"]),
                         setup_spawner=lambda a: setup_job.spawn(a["job_id"], a["who"]),
                         volume=_log_volume)

    @app.function(image=_image, secrets=_secrets, cpu=0.25, memory=512, schedule=modal.Period(minutes=5), max_containers=1, timeout=900,
                  retries=0)
    def reaper() -> str:
        """Stops a warm lv-live whose `until` has passed even when the web container is gone (it scales to zero after 300 s). Item 5: while
        a session should run, it also probes lv-live's /healthz (the dead-man check, `Manager.dead_man`)."""
        mgr, _ = build_manager()
        did = mgr.reap()
        mgr.join(600)
        return "stopped" if did else "nothing to do"

    @app.function(image=_image, cpu=0.25, memory=512, timeout=300, retries=0)
    def check_remote() -> str:
        return run_check()

    @app.function(image=_test_image, cpu=4, memory=8192, timeout=3600, retries=0)
    def unit_tests_remote(select: str = "", tb: str = "line") -> dict:
        return run_unit_tests(select=select, tb=tb)

    @app.local_entrypoint()
    def check():
        """Imports in the image and a login round trip with a fake runner; prints `check ok`."""
        print(check_remote.remote())

    @app.local_entrypoint()
    def unit_tests(select: str = "", tb: str = "line"):
        """The Setup job's test step: pytest tests/unit on CPU in a container built from this code. Prints `LV_TEST_RESULT <json>` last.
        T304: `--select "<pytest -k expression or node ids>" --tb long` re-runs a failing part with full tracebacks (default: all, line)."""
        pytest_args(select, tb)      # a wrong --tb fails here, before a container starts
        res = unit_tests_remote.remote(select, tb)
        print(RESULT_TAG + json.dumps(res))

    @app.local_entrypoint()
    def deploy():
        """`modal deploy` of this file, then the URL of the app."""
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(pathlib.Path(__file__).resolve())], check=True)
        print("lv-control URL:", modal.Function.from_name(APP_NAME, "serve").get_web_url())

    @app.local_entrypoint()
    def sync_key():
        """Write the key file's key into the Secret lv-live-key (overwrite). Never printed."""
        _sync_key_from_file()
        print(f"synced: Modal Secret {SECRET_KEY} holds the key of the key file; redeploy lv-live and lv-control")

    @app.local_entrypoint()
    def rotate_key():
        """A new random access key: the key file (mode 600) and the Secret lv-live-key. Never printed."""
        from secondlook.control import keys
        keys.rotate(keys.KEY_FILE, lambda k: put_secret_force(SECRET_KEY, {"LV_LIVE_KEY": k}))
        print(f"rotated: {keys.KEY_FILE} (mode 600) and Modal Secret {SECRET_KEY} hold the new key; redeploy lv-live and lv-control")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    if sys.argv[1:] == ["make_control_key"]:
        print(f"{SECRET_CONTROL}: {make_control_key()}")
    elif sys.argv[1:] == ["make_vapid_key"]:
        print(f"{SECRET_PUSH}: {make_vapid_key()} (deploy with {PUSH_OPT_IN}=1 to turn push on)")
    elif sys.argv[1:] == ["check"]:
        run_check()
    else:
        print(__doc__)
        sys.exit(2)
