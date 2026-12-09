"""T326: a Secret is replaced with one overwrite request (a failed replace keeps the old Secret), a failing container stop does not skip
the app stop, and the export scan mounts and compares all six Secrets of Setup. Ported reproducers from logs/audit_verify/F28 (1a, 1b,
2a) and F30 (C7, = F29-C5b). Every value here is made up; nothing talks to Modal or the Hub."""
import io
import json
import os
import sys
import tarfile
import types

import pytest

import modal_hf_export as X
from secondlook.control import jobs, recovery
from secondlook.control import live_stop as LS
from secondlook.control import runner as R

OLD, NEW = {"HF_TOKEN": "old-made-up-value"}, {"HF_TOKEN": "new-made-up-value"}


# ---------------------------------------------------------------- fake Modal Secret store

class Store:
    """Named Secrets of one fake account. `fail` names the requests that raise (a network error)."""

    def __init__(self, fail=()) -> None:
        self.data = {"lv-hf": dict(OLD)}
        self.fail = set(fail)
        self.calls: list[str] = []

    def hit(self, what: str) -> None:
        self.calls.append(what)
        if what in self.fail:
            raise ConnectionError(f"made-up failure of {what}")


def fake_secret(store: Store, helper: str = "ok"):
    """A `modal.Secret` stand-in. helper: "ok" = _create_deployed with the modal 1.5.0 signature, "none" = absent, "changed" = an
    other signature (the fallback must run)."""
    def objects_delete(name, allow_missing=False):
        store.hit("delete")
        if name not in store.data and not allow_missing:
            raise KeyError(name)
        store.data.pop(name, None)

    def objects_create(name, vals, allow_existing=False):
        store.hit("create")
        if name in store.data and not allow_existing:
            raise FileExistsError(name)
        store.data[name] = dict(vals)

    def objects_list():
        store.hit("list")
        return [types.SimpleNamespace(name=n) for n in store.data]

    def from_name(name):
        def update(vals):
            store.hit("update")
            store.data[name].update(vals)
        return types.SimpleNamespace(update=update)

    def _create_deployed(deployment_name, env_dict, client=None, environment_name=None, overwrite=False):
        store.hit("overwrite" if overwrite else "create_deployed")
        if deployment_name in store.data and not overwrite:
            raise FileExistsError(deployment_name)
        store.data[deployment_name] = dict(env_dict)
        return "st-1"

    def changed(name, env_dict, *, force=False):
        raise AssertionError("a helper with an other signature is never called")

    ns = types.SimpleNamespace(objects=types.SimpleNamespace(delete=objects_delete, create=objects_create, list=objects_list),
                               from_name=from_name)
    if helper == "ok":
        ns._create_deployed = _create_deployed
    elif helper == "changed":
        ns._create_deployed = changed
    return ns


def run_child_secrets(monkeypatch, store, helper="ok", payload=None):
    m = types.ModuleType("modal")
    m.Secret = fake_secret(store, helper)
    monkeypatch.setitem(sys.modules, "modal", m)
    monkeypatch.setenv("LV_CHILD_PAYLOAD", json.dumps(payload or {"lv-hf": NEW}))
    exec(compile(R.CHILD_SECRETS, "CHILD_SECRETS", "exec"), {})      # noqa: S102  (the child script's own code, with a fake modal)


def run_put_secret(monkeypatch, store, helper="ok"):
    monkeypatch.setattr(X, "modal", types.SimpleNamespace(Secret=fake_secret(store, helper)))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(NEW)))
    return X.child_main(["put-secret", "lv-hf"])


# ---------------------------------------------------------------- F28-1a / 1b: replace keeps the old Secret on failure

def test_f28_1a_runner_child_secrets_keeps_old_secret_when_the_replace_fails(monkeypatch):
    """Ported from logs/audit_verify/F28/test_f28.py::test_1a (main: delete, then a failing create -> the Secret is gone)."""
    store = Store(fail={"overwrite", "create"})
    with pytest.raises(ConnectionError):
        run_child_secrets(monkeypatch, store)
    assert store.data == {"lv-hf": OLD}, f"secret gone after a failed create: {sorted(store.data)}"
    assert "delete" not in store.calls


def test_f28_1b_hf_export_put_secret_keeps_old_secret_when_the_replace_fails(monkeypatch):
    """Ported from logs/audit_verify/F28/test_f28.py::test_1b."""
    store = Store(fail={"overwrite", "create"})
    with pytest.raises(ConnectionError):
        run_put_secret(monkeypatch, store)
    assert store.data == {"lv-hf": OLD}, f"secret gone after a failed create: {sorted(store.data)}"
    assert "delete" not in store.calls


def test_replace_main_path_is_one_overwrite_request(monkeypatch, capsys):
    store = Store()
    run_child_secrets(monkeypatch, store, payload={"lv-hf": NEW, "lv-live-key": {"LV_LIVE_KEY": "made-up-live-key"}})
    assert store.calls == ["overwrite", "overwrite"] and store.data["lv-hf"] == NEW
    out = capsys.readouterr().out
    assert "secret lv-hf ok (overwrite)" in out and "new-made-up-value" not in out and "made-up-live-key" not in out
    store = Store()
    assert run_put_secret(monkeypatch, store) == 0
    assert store.calls == ["overwrite"] and store.data == {"lv-hf": NEW}


@pytest.mark.parametrize("helper", ["none", "changed"])
def test_replace_fallback_never_leaves_the_secret_absent(monkeypatch, helper):
    for run in (run_child_secrets, run_put_secret):
        store = Store()                                   # exists: one update request
        run(monkeypatch, store, helper)
        assert store.data == {"lv-hf": NEW} and "delete" not in store.calls and "update" in store.calls
        store = Store(fail={"update"})                    # a failed update keeps the old values
        with pytest.raises(ConnectionError):
            run(monkeypatch, store, helper)
        assert store.data == {"lv-hf": OLD}
        store = Store()
        store.data.clear()                                # absent: created
        run(monkeypatch, store, helper)
        assert store.data == {"lv-hf": NEW} and "create" in store.calls


def test_the_two_replace_copies_agree():
    for helper, want in (("ok", "overwrite"), ("none", "fallback"), ("changed", "fallback")):
        store = Store()
        assert X.replace_secret(fake_secret(store, helper), "lv-hf", NEW) == want
        assert ("_create_deployed" in R.CHILD_SECRETS and "delete" not in R.CHILD_SECRETS and "objects.delete" not in
                X.child_main.__code__.co_names)


def test_the_installed_modal_has_the_overwrite_helper():
    modal = pytest.importorskip("modal")
    if getattr(modal, "__version__", "") != "1.5.0":
        pytest.skip(f"the helper was checked against modal 1.5.0, installed {getattr(modal, '__version__', '?')}")
    assert X._overwrite_helper(modal.Secret) is not None


# ---------------------------------------------------------------- F28-2a: a failing container stop does not skip the app stop

class StopApi:
    """`fail`: tasks whose ContainerStop raises; containers end once the app is stopped (or once asked)."""

    def __init__(self, tasks=("ta-1",), fail=("ta-1",), end_on_stop=True) -> None:
        self.tasks, self.fail, self.end_on_stop = list(tasks), set(fail), end_on_stop
        self.stop_app_calls, self.stops = 0, []

    def app_id(self, name):
        return "ap-1"

    def containers(self, app_id):
        return [] if self.stop_app_calls else [t for t in self.tasks if not (self.end_on_stop and t in self.stops)]

    def stop(self, task):
        if task in self.fail:
            raise RuntimeError("made-up ContainerStop failure with text that is never logged")
        self.stops.append(task)

    def stop_app(self, app_id):
        self.stop_app_calls += 1


def stop(api, undeploy=True):
    lines: list[str] = []
    t = [0.0]      # a fake clock: each poll sleep moves it on
    res = LS.stop_containers("lv-live", api=api, sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0], say=lines.append,
                             undeploy=undeploy)
    return res, lines


def test_f28_2a_stop_containers_still_undeploys_when_one_container_stop_raises():
    """Ported from logs/audit_verify/F28/test_f28.py::test_2a."""
    api = StopApi()
    try:
        stop(api)
    except RuntimeError:
        pass
    assert api.stop_app_calls == 1, "undeploy (AppStop) skipped: api.stop raised first"


def test_a_failed_stop_is_logged_the_others_continue_and_the_result_reports_it():
    api = StopApi(tasks=("ta-1", "ta-2", "ta-3"), fail=("ta-2",))
    res, lines = stop(api)
    assert api.stops == ["ta-1", "ta-3"] and api.stop_app_calls == 1
    assert res["errors"] == [{"task": "ta-2", "type": "RuntimeError"}] and res["left"] == ["ta-2"] and res["undeployed"] is True
    assert "stop: container ta-2 of lv-live: stop failed (RuntimeError)" in lines
    assert not any("never logged" in x for x in lines)


def test_a_failed_stop_makes_the_runner_stop_raise():
    res, _ = stop(StopApi())
    out = f"min_containers 0\n{LS.RESULT_TAG}{json.dumps(res)}\n"
    done = types.SimpleNamespace(stdout=out, returncode=0, stderr="")
    with pytest.raises(RuntimeError, match="still running"):
        R.SubprocessRunner(run=lambda *a, **k: done).stop({"MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y"}, lambda s: None)


def test_a_clean_stop_gives_the_same_result_as_before():
    res, lines = stop(StopApi(tasks=("ta-1",), fail=()))
    assert res == {"app": "lv-live", "deployed": True, "stopped": ["ta-1"], "left": [], "undeployed": True}
    assert lines[-1] == "stop: lv-live: no container left"
    res, _ = stop(StopApi(tasks=("ta-1",), fail=()), undeploy=False)
    assert res == {"app": "lv-live", "deployed": True, "stopped": ["ta-1"], "left": []}


# ---------------------------------------------------------------- F30-C7 (= F29-C5b): the export scan covers all six Secrets

SIX = {"lv-hf": "HF_TOKEN", "lv-live-key": "LV_LIVE_KEY", "lv-confirm-token": "LV_CONFIRM_TOKEN", "lv-face-key": "LV_FACE_KEY",
       "lv-control-key": "LV_CONTROL_KEY", "lv-memory-key": "LV_MEMORY_KEY"}


def test_f30_c7_export_scans_all_setup_secrets():
    """Ported from logs/audit_verify/F30/test_f30.py::test_c7_export_scans_all_setup_secrets_defect."""
    created = {"lv-hf", "lv-live-key"} | set(jobs.missing_secrets())
    assert len(created) == 6
    assert set(X.SECRETS) == created, f"scan covers {sorted(X.SECRETS)}; missing {sorted(created - set(X.SECRETS))}"


def test_f29_c5b_every_project_secret_value_is_scanned():
    """Ported from logs/audit_verify/F29/test_f29.py::test_c5b_export_scan_knows_every_project_secret."""
    env = {v: f"value-of-{v.lower()}-" + "q" * 24 for v in recovery.SECRETS.values()}
    sc = X.Scanner(X.secret_values(env))
    missed = [v for v in recovery.SECRETS.values() if not sc.scan_bytes(env[v].encode(), "file.txt")]
    assert not missed, f"missed: {missed}"


def test_the_names_and_env_names_are_the_six_of_setup():
    assert dict(zip(X.SECRETS, X.SECRET_ENV)) == SIX == recovery.SECRETS


def test_a_secret_that_setup_gains_is_scanned(monkeypatch):
    real = jobs.missing_secrets
    monkeypatch.setattr(jobs, "missing_secrets", lambda: {**real(), "lv-new-key": {"LV_NEW_KEY": "x"}})
    got = X.setup_secrets()
    assert got["lv-new-key"] == ("LV_NEW_KEY",) and len(got) == 7


def test_the_container_reads_the_list_the_laptop_wrote(monkeypatch):
    """In the export image only restore.py of secondlook is present: setup_secrets() reads the image variable."""
    import secondlook.control as C
    monkeypatch.setitem(sys.modules, "secondlook.control.jobs", None)      # import -> ImportError, as in the container
    monkeypatch.delattr(C, "jobs")
    monkeypatch.setenv(X.SECRETS_VAR, json.dumps(X._SETUP_SECRETS))
    assert X.setup_secrets() == X._SETUP_SECRETS
    monkeypatch.delenv(X.SECRETS_VAR)
    assert X.setup_secrets() == {}


def test_the_export_function_mounts_all_six():
    if X.modal is None:
        pytest.skip("modal not importable")
    assert list(X.SECRETS) == list(SIX)
    if not os.environ.get("LV_EXPORT_SKIP_SECRETS"):
        assert len(X._secrets) == 6
    src = (X.ROOT / "scripts" / "modal_hf_export.py").read_text()
    assert "_secrets = [modal.Secret.from_name(n) for n in _MOUNTED]" in src and "secrets=_secrets" in src
    # a Secret never created on the account can be left out by name; lv-hf and lv-live-key never
    assert X.mounted_secrets(list(SIX), "lv-memory-key") == [n for n in SIX if n != "lv-memory-key"]
    assert X.mounted_secrets(list(SIX), "lv-hf, lv-live-key") == list(SIX)
    assert 'SECRETS_VAR: json.dumps(_SETUP_SECRETS)' in src


def test_each_of_the_six_values_planted_in_an_export_tree_is_reported(tmp_path):
    env = {v: f"made-up-{v.lower()}-" + "z" * 20 for v in SIX.values()}
    scanner = X.Scanner(X.secret_values(env))
    found = []
    for i, v in enumerate(SIX.values()):
        p = tmp_path / "models" / f"part{i}" / "notes.txt"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x" * 1000 + env[v].encode() + b"\n" + b"y" * 1000)
        found += X.sha256_and_scan(p, scanner, f"models/part{i}/notes.txt")[1]
    assert sorted(label for label, _ in found) == [f"models/part{i}/notes.txt" for i in range(6)]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for i, v in enumerate(SIX.values()):
            data = f"key = {env[v]}\n".encode()
            info = tarfile.TarInfo(f"src/f{i}.py")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    logs: list[str] = []
    with pytest.raises(X.ExportError, match="6 match"):
        X.filter_code_tar(buf.getvalue(), scanner, log=logs.append)
    assert len(logs) == 6 and not any(env[v] in x for v in SIX.values() for x in logs)


# ---------------------------------------------------------------- F28-4c (optional): the Hub RateLimit reset value

def resp(headers):
    return types.SimpleNamespace(status_code=429, headers=headers)


@pytest.mark.parametrize(("headers", "wait"), [({"RateLimit": '"api";r=0;t=55'}, 55), ({"ratelimit": '"api";r=0;t=3600'}, 300),
                                               ({}, 300), ({"ratelimit": "garbage"}, 300)])
def test_commit_wait_uses_the_reset_value_bounded_by_300(headers, wait):
    pytest.importorskip("huggingface_hub.utils")
    assert X.commit_wait(resp(headers)) == wait
    assert X.commit_wait(None) == X.COMMIT_WAIT_S == 300


def test_commit_retries_stay_eight_and_wait_for_the_reset(monkeypatch):
    pytest.importorskip("huggingface_hub.utils")
    import time
    waits: list = []
    monkeypatch.setattr(time, "sleep", waits.append)

    class Err(Exception):
        response = resp({"ratelimit": '"api";r=0;t=42'})

    class Api:
        n = 0

        def create_commit(self, *a, **k):
            Api.n += 1
            raise Err("429")
    hub = object.__new__(X.RealHub)
    hub.api = Api()
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(CommitOperationAdd=lambda **k: k))
    with pytest.raises(Err):
        hub.commit("r/d", [("a", "b")], "m")
    assert Api.n == X.COMMIT_RETRIES + 1 == 9 and waits == [42] * 8
