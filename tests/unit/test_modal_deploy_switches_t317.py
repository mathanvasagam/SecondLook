"""T317: every deploy-time switch that shapes a Modal function or class reaches the container.

Each case imports a Modal script twice in a fresh interpreter, with a stand-in `modal` module that records every decorator
(`app.cls`, `app.function`, `modal.enter`, ...) and its arguments: once with the deploy's environment (the switches set), once with only
the image environment that deploy bakes (the module's own `_env`, read from the first import, not copied by hand), as the container
sees it. The two imports must declare the same functions and classes with the same Secrets, Volumes, GPU, snapshot options, region and
image. No Modal call, no network.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_control as C
import modal_live as L

MARK = "T317-RECORD "
NOT_A_KEY = "not-a-real-key-t317"      # a stand-in for a secret value in the deploy's environment

# The stand-in `modal` and the import, run with `python -I -c RUNNER <scripts dir> <src dir> <module>`.
RUNNER = r'''
import hashlib, inspect, json, sys, types

RECORDS = []


def plain(x):
    if isinstance(x, Obj):
        return x._d if len(x._d) <= 2000 else "sha256:" + hashlib.sha256(x._d.encode()).hexdigest()
    if isinstance(x, dict):
        return {str(plain(k)): plain(v) for k, v in sorted(x.items(), key=lambda kv: str(plain(kv[0])))}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return getattr(x, "__qualname__", repr(x))


def text(x):
    return x._d if isinstance(x, Obj) else json.dumps(plain(x), sort_keys=True)


class Obj:
    def __init__(self, d):
        self._d = d

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Obj(f"{self._d}.{name}")

    def __call__(self, *a, **kw):
        if len(a) == 1 and not kw and (inspect.isfunction(a[0]) or inspect.isclass(a[0])):
            RECORDS.append({"target": f"{a[0].__module__}:{a[0].__qualname__}", "decorator": getattr(self, "_callee", self._d),
                            "args": plain(getattr(self, "_args", [])), "kwargs": plain(getattr(self, "_kw", {}))})
            return a[0]
        out = Obj(f"{self._d}({', '.join([text(v) for v in a] + [f'{k}={text(v)}' for k, v in sorted(kw.items())])})")
        out._callee, out._args, out._kw = self._d, list(a), dict(kw)
        return out


fake = types.ModuleType("modal")
fake.__getattr__ = lambda name: Obj(f"modal.{name}")
sys.modules["modal"] = fake
scripts, src, name = sys.argv[1:4]
sys.path[:0] = [scripts, src]
mod = __import__(name)
own = [r for r in RECORDS if r["target"].startswith(name + ":")]
print("T317-RECORD " + json.dumps({"env": mod._env, "defs": own}, sort_keys=True))
'''


def _import(root: pathlib.Path, name: str, env: dict) -> dict:
    """The module's definitions and `_env` when imported under exactly `env` (+ PATH, for the git lookup of modal_control)."""
    full = {**env, "PATH": os.environ.get("PATH", "")}
    r = subprocess.run([sys.executable, "-I", "-c", RUNNER, str(root / "scripts"), str(root / "src"), name], env=full,
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = [x for x in r.stdout.splitlines() if x.startswith(MARK)]
    assert len(lines) == 1, r.stdout[-2000:]
    return json.loads(lines[0][len(MARK):])


def deploy_and_container(name: str, deploy_env: dict, root: pathlib.Path = ROOT) -> tuple[dict, dict]:
    """(the deploy's import, the container's import): the second runs with only the first one's `_env`."""
    deployed = _import(root, name, deploy_env)
    return deployed, _import(root, name, dict(deployed["env"]))


def defs_by_target(rec: dict) -> dict:
    out: dict = {}
    for d in rec["defs"]:
        out.setdefault(d["target"], []).append(d)
    return out


def live_shape(rec: dict) -> dict:
    """The Live class's Secrets, Volumes, GPU, snapshot options and region, and the snap flag of its enter methods."""
    by = defs_by_target(rec)
    [cls] = [d for d in by["modal_live:Live"] if d["decorator"].endswith(".cls")]
    kw = cls["kwargs"]
    enters = {t: [d["kwargs"] for d in ds if d["decorator"] == "modal.enter"] for t, ds in by.items() if t.startswith("modal_live:Live.")}
    return {"secrets": kw["secrets"], "volumes": kw["volumes"], "gpu": kw["gpu"],
            "snapshot": {k: kw.get(k) for k in ("enable_memory_snapshot", "experimental_options")}, "region": kw.get("region"),
            "enter": {t: e for t, e in enters.items() if e}}


# ---------------------------------------------------------------- scripts/modal_live.py

LIVE_CASES = [
    {},
    {"LV_MEMORY_SECRET": "1", "LV_MEMORY_V2": "1", "LV_BATCHED_PREFILL": "1"},      # = secondlook.control.jobs.MEMORY_DEPLOY, the environment of Setup and Start
    {"LV_NOTIFY_SECRET": "1"},      # item 4: the Secret lv-notify of the notification channels
    {"LV_GPU_SNAPSHOT": "1"},
    {"LV_MEMORY_SNAPSHOT": "1"},
    {"LV_WEIGHTS_VOLUME": "1"},
    {"LV_PARALLEL_START": "0"},
    {"LV_LIVE_REGION": "ap-south"},
    {"LV_BATCHED_PREFILL": "1"},      # T322: the confirm engines' prefill budgets and their plan rows
    {"LV_LIVE_CONFIRM": "remote", "LV_LIVE_GPU": "A100-40GB", "LV_LIVE_APP": "lv-live-t317"},
    {"LV_MEMORY_SECRET": "on", "LV_GPU_SNAPSHOT": "yes", "LV_MEMORY_SNAPSHOT": "true", "LV_WEIGHTS_VOLUME": "1", "LV_PARALLEL_START": "off",
     "LV_LIVE_REGION": " AP-South-1 ", "LV_MEMORY_V2": "1", "LV_PROPOSER_QUANT": "auto", "LV_DECODE_ONCE": "1", "MODAL_ENVIRONMENT": "dev"},
]


@pytest.mark.parametrize("deploy_env", LIVE_CASES, ids=lambda e: ",".join(f"{k}={v.strip()}" for k, v in e.items()) or "none")
def test_live_container_declares_what_the_deploy_declared(deploy_env):
    deployed, container = deploy_and_container("modal_live", deploy_env)
    assert live_shape(container) == live_shape(deployed)
    assert container["env"] == deployed["env"]      # the image (its env step included) is the same
    assert defs_by_target(container) == defs_by_target(deployed)      # every function and class of the app


def test_live_memory_secret_deploy_attaches_the_memory_key_in_both():
    deployed, container = deploy_and_container("modal_live", {"LV_MEMORY_SECRET": "1"})
    for rec in (deployed, container):
        assert "modal.Secret.from_name(\"lv-memory-key\")" in live_shape(rec)["secrets"]
        assert len(live_shape(rec)["secrets"]) == 5


def test_live_notify_secret_deploy_attaches_lv_notify_in_both():
    deployed, container = deploy_and_container("modal_live", {"LV_NOTIFY_SECRET": "1"})
    for rec in (deployed, container):
        assert "modal.Secret.from_name(\"lv-notify\")" in live_shape(rec)["secrets"]
        assert len(live_shape(rec)["secrets"]) == 5
        assert rec["env"]["LV_NOTIFY_SECRET"] == "1"


def test_live_switches_change_the_definitions_they_name():
    base = live_shape(_import(ROOT, "modal_live", {}))
    assert base["region"] is None and base["snapshot"] == {"enable_memory_snapshot": None, "experimental_options": None}
    assert len(base["secrets"]) == 4
    assert live_shape(_import(ROOT, "modal_live", {"LV_LIVE_REGION": "ap-south"}))["region"] == "ap-south"
    snap = live_shape(_import(ROOT, "modal_live", {"LV_GPU_SNAPSHOT": "1"}))
    assert snap["snapshot"] == {"enable_memory_snapshot": True, "experimental_options": {"enable_gpu_snapshot": True}}
    assert snap["enter"]["modal_live:Live.preload"] == [{"snap": True}]


def test_live_unset_switch_stays_unset_and_no_secret_value_enters_the_image():
    base = _import(ROOT, "modal_live", {})["env"]
    assert {k for k in L.DEPLOY_SWITCHES if k in base} == {"LV_PARALLEL_START"} and base["LV_PARALLEL_START"] == "1"      # as before T317
    secrets = {"LV_LIVE_KEY": NOT_A_KEY, "LV_MEMORY_KEY": NOT_A_KEY, "LV_FACE_KEY": NOT_A_KEY, "LV_CONFIRM_TOKEN": NOT_A_KEY,
               "HF_TOKEN": NOT_A_KEY}
    on = _import(ROOT, "modal_live", {"LV_MEMORY_SECRET": "1", **secrets})
    assert set(on["env"]) - set(base) == {"LV_MEMORY_SECRET"} and on["env"]["LV_MEMORY_SECRET"] == "1"
    assert NOT_A_KEY not in json.dumps(on)



def test_deploy_switch_env_copies_only_set_switches():
    assert L.deploy_switch_env({}) == {} and L.deploy_switch_env({"LV_MEMORY_SECRET": ""}) == {}
    assert L.deploy_switch_env({"LV_MEMORY_SECRET": "1", "LV_MEMORY_KEY": NOT_A_KEY}) == {"LV_MEMORY_SECRET": "1"}


# ---------------------------------------------------------------- scripts/modal_control.py

CONTROL_CASES = [
    {},
    {"LV_PUSH": "1"},
    {"LV_PUSH": "on"},
    {"LV_PUSH": "1", "LV_BUDGET_USD": "20", "LV_BUDGET_START": "2026-11-01", "LV_LIVE_APP": "lv-live-t317", "MODAL_ENVIRONMENT": "dev"},
]


@pytest.mark.parametrize("deploy_env", CONTROL_CASES, ids=lambda e: ",".join(f"{k}={v}" for k, v in e.items()) or "none")
def test_control_container_declares_what_the_deploy_declared(deploy_env):
    deployed, container = deploy_and_container("modal_control", deploy_env)
    assert container["env"] == deployed["env"]
    assert defs_by_target(container) == defs_by_target(deployed)
    push = "modal.Secret.from_name(\"lv-push-vapid\")"
    for target in ("modal_control:start_job", "modal_control:serve", "modal_control:reaper"):
        [fn] = [d for d in defs_by_target(container)[target] if d["decorator"].endswith(".function")]
        assert (push in fn["kwargs"]["secrets"]) == (deploy_env.get("LV_PUSH") == "1")


def test_control_image_env_copies_only_set_switches():
    assert C.image_env({}) == {"PYTHONPATH": "/repo/src:/repo/scripts", "LV_CODE_DIR": "/repo"}
    e = C.image_env({"LV_PUSH": "1", "LV_VAPID_PRIVATE": NOT_A_KEY, "LV_CONTROL_KEY": NOT_A_KEY, "LV_LIVE_KEY": NOT_A_KEY})
    assert e["LV_PUSH"] == "1" and NOT_A_KEY not in json.dumps(e)
