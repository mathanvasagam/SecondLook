"""T227: secondlook.control.restore (restore_from_hf) with a fake Hugging Face API and a fake Modal runner. No Modal, no network."""
import io
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import test_t227_hf_export as X

import modal_hf_export as M
from secondlook.control import restore as R

TOKEN_ID, TOKEN_SECRET = "ak-" + "i" * 22, "as-" + "s" * 22
HF = "hf_" + "B" * 34
KEY = "live-key-" + "z" * 24
ACCOUNT = {"MODAL_TOKEN_ID": TOKEN_ID, "MODAL_TOKEN_SECRET": TOKEN_SECRET, "HF_TOKEN": HF}


def entry(path, data, vol="lv-bench", dest=None, part="models"):
    e = {"path": path, "part": part, "size": len(data), "sha256": X.SHA(data)}
    if dest:
        e["restore"] = {"volume": vol, "path": dest}
    return e


def manifest(files, models=None):
    return json.dumps({"format": 1, "dataset": R.DATASET, "files": files, "models": models or {}})


class FakeHf:
    def __init__(self, text, private=True):
        self.text, self.private, self.reads = text, private, 0

    def dataset_private(self, repo):
        assert repo == R.DATASET
        return self.private

    def read_manifest(self, repo):
        self.reads += 1
        return self.text


class FakeOps:
    def __init__(self, have=()):
        self.have, self.created, self.secrets, self.copies = set(have), [], {}, []

    def volumes(self):
        return set(self.have)

    def create_volume(self, name):
        self.created.append(name)
        self.have.add(name)

    def put_secret(self, name, values):
        self.secrets[name] = dict(values)

    def copy(self, volume, entries, refs, hub=None):      # T302: `hub`, the public models fetched by id
        self.copies.append((volume, [e["path"] for e in entries], dict(refs)))
        return {"copied": len(entries), "skipped": 0, "bytes": sum(e["size"] for e in entries)}


DATA = b"weights" * 10
FILES = [entry("models/org/base/model.bin", DATA, dest="hf/hub/models--org--base/snapshots/" + "a" * 40 + "/model.bin"),
         entry("volumes/lv-bench/models/sam3_trt/e.pt2", b"E" * 9, dest="models/sam3_trt/e.pt2", part="engines"),
         entry("code/secondlook-code.tar.gz", b"tar", part="code"),
         entry("models/org/tts/m.bin", b"t", part="models")]
MODELS = {"org/base": {"revision": "a" * 40, "volume": "lv-bench"}, "org/tts": {"revision": "t" * 40, "volume": None}}


# ---------------------------------------------------------------- restore_from_hf

def run(log, ops=None, hf=None, secrets=None, env=ACCOUNT):
    ops = ops or FakeOps()
    hf = hf or FakeHf(manifest(FILES, MODELS))
    # T302: no public models fetched by id here (tests/unit/test_recovery_t302.py covers them)
    return R.restore_from_hf(env, log.append, secrets=secrets, hf=hf, ops=ops, hub_models=()), ops, hf


def test_restore_creates_volumes_secrets_and_copies():
    log = []
    res, ops, _ = run(log, secrets={"lv-live-key": {"LV_LIVE_KEY": KEY}})
    assert ops.created == ["lv-bench", "lv-live-data"] and res["volumes"] == ["lv-bench", "lv-live-data"]
    assert ops.secrets == {"lv-hf": {"HF_TOKEN": HF}, "lv-live-key": {"LV_LIVE_KEY": KEY}} and res["secrets"] == ["lv-hf", "lv-live-key"]
    vol, paths, refs = ops.copies[0]
    assert vol == "lv-bench" and paths == ["models/org/base/model.bin", "volumes/lv-bench/models/sam3_trt/e.pt2"]     # no code, no baked-in model
    assert refs == {"hf/hub/models--org--base/refs/main": "a" * 40}
    assert res["files"]["lv-bench"]["copied"] == 2


def test_restore_never_logs_a_secret_value():
    log = []
    run(log, secrets={"lv-live-key": {"LV_LIVE_KEY": KEY}})
    text = "\n".join(log)
    for v in (TOKEN_ID, TOKEN_SECRET, HF, KEY):
        assert v not in text
    assert "secret lv-live-key: set (1 keys)" in text


def test_restore_redacts_values_that_a_tool_prints():
    class Leaky(FakeOps):
        def create_volume(self, name):
            self.log(f"created {name} with {HF} and {KEY}")
    log = []
    ops = Leaky()
    ops.log = lambda s: log.append(R.make_redactor([HF, KEY])(s))
    ops.create_volume("x")
    assert HF not in log[0] and KEY not in log[0] and "***" in log[0]


def test_restore_is_idempotent():
    log = []
    ops = FakeOps()
    run(log, ops=ops)
    run(log, ops=ops)
    assert ops.created == ["lv-bench", "lv-live-data"]          # not created again
    assert len(ops.copies) == 2 and "volume lv-bench: exists" in log


def test_restore_refuses_a_public_or_missing_dataset():
    for private in (False, None):
        ops, hf = FakeOps(), FakeHf(manifest(FILES), private=private)
        with pytest.raises(R.RestoreError, match="not private|not found"):
            R.restore_from_hf(ACCOUNT, print, hf=hf, ops=ops)
        assert ops.created == [] and ops.secrets == {} and hf.reads == 0


@pytest.mark.parametrize("missing", ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN"])
def test_restore_needs_the_whole_account(missing):
    env = {k: v for k, v in ACCOUNT.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        R.restore_from_hf(env, print, hf=FakeHf(manifest([])), ops=FakeOps())


def test_restore_other_dataset_name_is_passed_through():
    seen = []

    class Hf(FakeHf):
        def dataset_private(self, repo):
            seen.append(repo)
            return True
    R.restore_from_hf(ACCOUNT, print, hf=Hf(manifest([])), ops=FakeOps(), dataset="someone/else")
    assert seen == ["someone/else"]


# ---------------------------------------------------------------- manifest

def test_restore_parse_manifest_rejects_bad_files():
    good = {"path": "a/b", "part": "models", "size": 1, "sha256": "0" * 64}
    R.parse_manifest(json.dumps({"format": 1, "files": [good]}))
    bad = [({"format": 2, "files": []}, "format"),
           ({"format": 1, "files": [{**good, "sha256": "xyz"}]}, "sha256"),
           ({"format": 1, "files": [{**good, "path": "../x"}]}, "unsafe"),
           ({"format": 1, "files": [{**good, "restore": {"volume": "v", "path": "/etc/x"}}]}, "unsafe"),
           ({"format": 1, "files": [{**good, "restore": {"volume": "v", "path": "a/../../x"}}]}, "unsafe"),
           ({"format": 1, "files": [{**good, "restore": {"volume": "", "path": "x"}}]}, "volume"),
           ({"format": 1, "files": [good, good]}, "duplicate"),
           ({"format": 1, "files": [{"path": "a"}]}, "without")]
    for m, msg in bad:
        with pytest.raises(R.RestoreError, match=msg):
            R.parse_manifest(json.dumps(m))


def test_restore_paths():
    assert R.snapshot_path("org/n", "r1", "sub/f.bin") == "hf/hub/models--org--n/snapshots/r1/sub/f.bin"
    assert R.safe_rel("a/b.c") == "a/b.c"
    for p in ("", "/a", "a//b", "a/./b", "a/..", "C:/x"):
        with pytest.raises(R.RestoreError):
            R.safe_rel(p)


# ---------------------------------------------------------------- the copy inside the container

def fetcher(store, calls=None):
    def fetch(path, dest):
        if calls is not None:
            calls.append(path)
        dest.write_bytes(store[path])
    return fetch


def test_restore_copy_checks_sha256_and_skips_what_is_there(tmp_path):
    store = {"models/org/base/model.bin": DATA, "volumes/lv-bench/models/sam3_trt/e.pt2": b"E" * 9}
    ents = [e for e in FILES if e.get("restore")]
    commits, calls = [], []
    res = R.copy_into_volume(tmp_path, ents, {"hf/hub/models--org--base/refs/main": "a" * 40}, fetcher(store, calls), lambda s: None,
                             lambda: commits.append(1))
    assert res == {"copied": 2, "skipped": 0, "bytes": len(DATA) + 9} and commits == [1]
    assert (tmp_path / ents[0]["restore"]["path"]).read_bytes() == DATA
    assert (tmp_path / "hf/hub/models--org--base/refs/main").read_text() == "a" * 40
    assert not list(tmp_path.rglob("*.part"))
    calls.clear()
    res = R.copy_into_volume(tmp_path, ents, {"hf/hub/models--org--base/refs/main": "a" * 40}, fetcher(store, calls))
    assert res["copied"] == 0 and res["skipped"] == 2 and calls == []


def test_restore_copy_checks_sizes_not_hashes(tmp_path):
    """2 Dec 2026: no file is hashed (a re-run read back the whole dataset); a file of the manifest's size is kept, another size is
    replaced."""
    store = {"models/org/base/model.bin": DATA}
    e = FILES[0]
    dest = tmp_path / e["restore"]["path"]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"x" * (len(DATA) - 3))       # a cut file: another size
    res = R.copy_into_volume(tmp_path, [e], {}, fetcher(store))
    assert res["copied"] == 1 and dest.read_bytes() == DATA
    dest.write_bytes(b"x" * len(DATA))             # same size: kept as it is, not read
    calls: list = []
    assert R.copy_into_volume(tmp_path, [e], {}, fetcher(store, calls))["skipped"] == 1 and calls == []


def test_restore_copy_size_mismatch_is_an_error_and_leaves_nothing(tmp_path):
    e = FILES[0]
    with pytest.raises(R.RestoreError, match="size mismatch"):
        R.copy_into_volume(tmp_path, [e], {}, fetcher({e["path"]: b"other"}))
    assert not (tmp_path / e["restore"]["path"]).exists() and not list(tmp_path.rglob("*.part"))


def test_restore_copy_refuses_paths_outside_the_volume(tmp_path):
    e = entry("x", b"1", dest="../escape")
    with pytest.raises(R.RestoreError, match="unsafe"):
        R.copy_into_volume(tmp_path, [e], {}, fetcher({"x": b"1"}))


# ---------------------------------------------------------------- the Modal side (child processes)

class Proc:
    def __init__(self, out="", err="", code=0):
        self.stdout, self.stderr, self.returncode = out, err, code


def test_restore_cli_ops_keeps_tokens_out_of_argv_and_secrets_out_of_argv_and_env(tmp_path):
    calls = []

    def fake_run(argv, input=None, env=None, **kw):
        calls.append((argv, input, env))
        if argv[1:3] == [str(M.__file__), "list-volumes"]:
            return Proc(json.dumps(["lv-bench"]))
        return Proc("")
    ops = R.CliModalOps(ACCOUNT, run=fake_run, python="py", script=M.__file__)
    assert ops.volumes() == {"lv-bench"}
    ops.create_volume("lv-live-data")
    ops.put_secret("lv-live-key", {"LV_LIVE_KEY": KEY})
    for argv, _, env in calls:
        assert not any(v in " ".join(argv) for v in (TOKEN_ID, TOKEN_SECRET, HF, KEY))
        assert env["MODAL_TOKEN_ID"] == TOKEN_ID and env["MODAL_TOKEN_SECRET"] == TOKEN_SECRET
        assert "HF_TOKEN" not in env and "LV_LIVE_KEY" not in env
    argv, stdin, env = calls[-1]
    assert argv[-2:] == ["put-secret", "lv-live-key"] and json.loads(stdin) == {"LV_LIVE_KEY": KEY} and KEY not in json.dumps(env)


def test_restore_cli_ops_failure_message_has_no_token():
    def fake_run(argv, **kw):
        return Proc("", f"error: bad token {TOKEN_SECRET}\nline2", 1)
    ops = R.CliModalOps(ACCOUNT, run=fake_run, python="py", script="s.py")
    with pytest.raises(R.RestoreError) as e:
        ops.create_volume("x")
    assert TOKEN_SECRET not in str(e.value) and "exit 1" in str(e.value)


def test_restore_cli_ops_copy_runs_modal_with_a_plan_file_and_reads_the_result():
    seen = {}

    def fake_run(argv, input=None, env=None, **kw):
        seen["argv"] = argv
        plan = json.loads(pathlib.Path(argv[-1]).read_text())      # the file exists while the child runs
        seen["plan"] = plan
        return Proc("progress\n" + R.RESULT_PREFIX + json.dumps({"copied": 2, "skipped": 1, "bytes": 5}) + "\n")
    ops = R.CliModalOps(ACCOUNT, run=fake_run, python="py", script="scripts/modal_hf_export.py")
    res = ops.copy("lv-bench", FILES[:2], {"r": "v"})
    assert res == {"copied": 2, "skipped": 1, "bytes": 5}
    assert seen["argv"][:4] == ["py", "-m", "modal", "run"] and seen["argv"][4] == "scripts/modal_hf_export.py::restore_copy"
    assert seen["plan"]["volume"] == "lv-bench" and seen["plan"]["refs"] == {"r": "v"} and len(seen["plan"]["entries"]) == 2
    assert not any(v in " ".join(seen["argv"]) for v in (TOKEN_ID, TOKEN_SECRET, HF))

    def no_result(argv, **kw):
        return Proc("nothing")
    with pytest.raises(R.RestoreError, match="no result"):
        R.CliModalOps(ACCOUNT, run=no_result, python="py", script="s.py").copy("lv-bench", [], {})


class FakeObjects:
    def __init__(self, names=()):
        self.names, self.calls = list(names), []

    def list(self):
        return [type("O", (), {"name": n}) for n in self.names]

    def create(self, name, *a, **kw):
        self.calls.append(("create", name, a, kw))

    def delete(self, name, **kw):
        self.calls.append(("delete", name, kw))


def test_restore_child_commands(monkeypatch, capsys):
    vols, secs = FakeObjects(["b", "a"]), FakeObjects()
    fake = type("FakeModal", (), {"Volume": type("V", (), {"objects": vols}), "Secret": type("S", (), {"objects": secs})})
    monkeypatch.setattr(M, "modal", fake)
    assert M.child_main(["list-volumes"]) == 0 and json.loads(capsys.readouterr().out) == ["a", "b"]
    assert M.child_main(["create-volume", "lv-bench"]) == 0 and vols.calls == [("create", "lv-bench", (), {"allow_existing": True})]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"LV_LIVE_KEY": KEY})))
    assert M.child_main(["put-secret", "lv-live-key"]) == 0
    # T326: no delete; this fake has no overwrite helper, so the fallback creates the absent Secret (tests/unit/test_t326_secrets_stop.py)
    assert secs.calls == [("create", "lv-live-key", ({"LV_LIVE_KEY": KEY},), {})]
    assert KEY not in capsys.readouterr().out
    assert M.child_main(["nonsense"]) == 2


def test_restore_the_script_the_child_runs_is_the_export_script():
    assert R.SCRIPT.name == "modal_hf_export.py" and R.SCRIPT.is_file() and R.SCRIPT.samefile(M.__file__)
    assert M.DATASET == R.DATASET


# ---------------------------------------------------------------- export -> restore

def test_restore_reads_what_export_wrote(tmp_path, monkeypatch):
    """An export into a fake dataset, then a restore of a new account from it into a fake Volume: the files are there, sha256 equal."""
    monkeypatch.setattr(M, "MODELS", X.MODELS)
    monkeypatch.setattr(M, "ENGINE_PATHS", ("models/bac4b_merged", "models/sam3_trt"))
    hub = X.FakeHub({r: dict(f) for r, f in X.SOURCES.items()}, private=True)
    hub.configs["org/tts"] = {"text_encoder": {"_name_or_path": "org/enc"}}
    M.run_export("all", False, hub=hub, scanner=X.scanner(), log=lambda s: None, volume_root=X.volume(tmp_path),
                 weights_root=X.weights(tmp_path), stage_root=tmp_path / "stage", code_tar=X.make_tar({"src/a.py": b"x\n"}), commit="c" * 40)
    new_volume = tmp_path / "new"

    class RealishOps(FakeOps):
        def copy(self, volume, entries, refs, by_id=None):      # T302: the models fetched by id are a no-op here
            assert volume == "lv-bench"
            return R.copy_into_volume(new_volume, entries, refs, lambda path, dest: dest.write_bytes(hub.files[path]),
                                      hub=by_id or (), hub_fetch=lambda repo, rev: None)

    class Hf(FakeHf):
        def read_manifest(self, repo):
            return hub.files["manifest.json"].decode()
    ops = RealishOps()
    res = R.restore_from_hf(ACCOUNT, lambda s: None, hf=Hf(""), ops=ops)
    assert res["files"]["lv-bench"]["copied"] == 5          # base (2), adapter (1), the BAC checkpoint and the engine; tts and enc stay in the dataset
    rev = "b" * 40
    assert (new_volume / f"hf/hub/models--org--base/snapshots/{rev}/model.safetensors").read_bytes() == b"W" * 100
    assert (new_volume / "hf/hub/models--org--base/refs/main").read_text() == rev
    assert (new_volume / "models/sam3_trt/l40s/e.pt2").read_bytes() == b"E" * 300
    res2 = R.restore_from_hf(ACCOUNT, lambda s: None, hf=Hf(""), ops=ops)
    assert res2["files"]["lv-bench"]["copied"] == 0 and res2["files"]["lv-bench"]["skipped"] == res["files"]["lv-bench"]["copied"]


def test_restore_module_imports_only_the_standard_library():
    import ast
    tree = ast.parse((ROOT / "src/secondlook/control/restore.py").read_text())
    top = {n.names[0].name.split(".")[0] for n in tree.body if isinstance(n, ast.Import)}
    top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= set(sys.stdlib_module_names), top - set(sys.stdlib_module_names)
    assert subprocess.run([sys.executable, "-c", "import secondlook.control.restore"], check=False, cwd=ROOT / "src", capture_output=True).returncode == 0
