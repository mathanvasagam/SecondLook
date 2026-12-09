"""T230 revision 1: Setup fetches the live weights into the code dir (fake Hugging Face API)."""
import ast
import hashlib
import json
import pathlib

import pytest

from secondlook.control import restore as RS
from secondlook.control import runner as R
from secondlook.control import weights as W

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOKEN = "hf_goodTOKEN0123456789"


class FakeHub:
    """The dataset: `files` {path in the dataset: bytes}; the manifest lists them with the sha256 of `listed` (default: the same bytes)."""

    def __init__(self, files, listed=None, skip_manifest=()):
        self.files, self.downloads = files, []
        entries = [{"path": k, "part": "code", "size": len(v), "sha256": hashlib.sha256((listed or files)[k]).hexdigest()}
                   for k, v in files.items() if k not in skip_manifest]
        self.manifest = json.dumps({"format": 1, "files": entries})

    def read_manifest(self, repo):
        assert repo == RS.DATASET
        return self.manifest

    def download(self, repo, path, dest):
        self.downloads.append(path)
        pathlib.Path(dest).write_bytes(self.files[path])


def dataset(**kw):
    return FakeHub({W.PREFIX + rel: f"data of {rel}".encode() for rel in W.WEIGHTS}, **kw)


def test_the_list_is_the_weights_of_modal_live():
    tree = ast.parse((ROOT / "scripts" / "modal_live.py").read_text())
    live = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "WEIGHTS" for t in n.targets))
    assert tuple(ast.literal_eval(live)) == W.WEIGHTS


def test_downloads_into_the_code_dir_and_checks_the_hashes(tmp_path):
    hub, lines = dataset(), []
    out = W.fetch_weights(tmp_path, TOKEN, lines.append, hub=hub)
    assert out["fetched"] == len(W.WEIGHTS) and out["skipped"] == 0
    for rel in W.WEIGHTS:
        assert (tmp_path / rel).read_bytes() == f"data of {rel}".encode()
    assert not list(tmp_path.rglob("*.part"))
    assert TOKEN not in "\n".join(lines)


def test_files_of_the_right_size_are_skipped_and_others_replaced(tmp_path):
    hub = dataset()
    W.fetch_weights(tmp_path, TOKEN, hub=hub)
    hub.downloads.clear()
    assert W.fetch_weights(tmp_path, TOKEN, hub=hub) == {"fetched": 0, "skipped": len(W.WEIGHTS), "bytes": 0}
    assert hub.downloads == []
    (tmp_path / W.WEIGHTS[1]).write_bytes(b"stale")                                        # another size: fetched again
    (tmp_path / W.WEIGHTS[2]).write_bytes(f"data of {W.WEIGHTS[2]}".upper().encode())      # same size: kept (nothing is hashed)
    out = W.fetch_weights(tmp_path, TOKEN, hub=hub)
    assert out["fetched"] == 1 and hub.downloads == [W.PREFIX + W.WEIGHTS[1]]
    assert (tmp_path / W.WEIGHTS[1]).read_bytes() == f"data of {W.WEIGHTS[1]}".encode()


def test_a_download_of_the_wrong_size_is_deleted_and_an_error(tmp_path):
    hub = dataset()
    good = hub.download

    def cut(repo, path, dest):      # a transfer that stopped early: fewer bytes than the manifest lists
        good(repo, path, dest)
        pathlib.Path(dest).write_bytes(pathlib.Path(dest).read_bytes()[:3])
    hub.download = cut
    with pytest.raises(RS.RestoreError, match="size mismatch"):
        W.fetch_weights(tmp_path, TOKEN, hub=hub)
    assert not (tmp_path / W.WEIGHTS[0]).exists() and not list(tmp_path.rglob("*.part"))


def test_a_weight_missing_from_the_manifest_is_an_error(tmp_path):
    with pytest.raises(RS.RestoreError, match="not in the dataset's manifest"):
        W.fetch_weights(tmp_path, TOKEN, hub=dataset(skip_manifest=(W.PREFIX + W.WEIGHTS[-1],)))


def test_the_subprocess_runner_fetches_into_its_code_dir_and_scrubs_the_token(tmp_path, monkeypatch):
    hub, lines = dataset(), []
    monkeypatch.setattr(RS, "HfHub", lambda token, repo=RS.DATASET: hub)
    monkeypatch.setattr(W, "HfHub", RS.HfHub)
    R.SubprocessRunner(code_dir=str(tmp_path)).fetch_weights(TOKEN, lines.append)
    assert all((tmp_path / rel).is_file() for rel in W.WEIGHTS) and TOKEN not in "\n".join(lines)


# ------------------------------------------------------------------ the deploy code from the dataset (cloud, no laptop)
def _code_tar(files: dict, evil: str | None = None) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in {**files, **({evil: b"x"} if evil else {})}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class CodeHub:
    def __init__(self, tar: bytes, commit: str = "3bee9eb1234567890", cut: bool = False):
        self.tar, self.cut, self.downloads = tar, cut, []
        self.manifest = json.dumps({"format": 1, "git_commit": commit, "files": [
            {"path": W.CODE_TAR, "part": "code", "size": len(tar), "sha256": hashlib.sha256(tar).hexdigest()}]})

    def read_manifest(self, repo):
        return self.manifest

    def download(self, repo, path, dest):
        self.downloads.append(path)
        pathlib.Path(dest).write_bytes(self.tar[: len(self.tar) // 2] if self.cut else self.tar)


def test_the_deploy_code_comes_from_the_datasets_archive_and_is_reused(tmp_path):
    hub = CodeHub(_code_tar({"scripts/modal_live.py": b"# live", "src/secondlook/__init__.py": b""}))
    lines: list = []
    got = W.code_from_dataset(TOKEN, lines.append, hub=hub, root=str(tmp_path))
    d = pathlib.Path(got["dir"])
    assert (d / "scripts" / "modal_live.py").read_bytes() == b"# live" and got["commit"] == "3bee9eb12345" and not got["reused"]
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.tar.gz"))
    again = W.code_from_dataset(TOKEN, lines.append, hub=hub, root=str(tmp_path))
    assert again["dir"] == got["dir"] and again["reused"] and hub.downloads == [W.CODE_TAR]      # unchanged archive: no download
    assert TOKEN not in "\n".join(lines)


def test_a_new_archive_in_the_dataset_is_a_new_folder(tmp_path):
    a = W.code_from_dataset(TOKEN, hub=CodeHub(_code_tar({"a.py": b"1"})), root=str(tmp_path))
    b = W.code_from_dataset(TOKEN, hub=CodeHub(_code_tar({"a.py": b"2"})), root=str(tmp_path))
    assert a["dir"] != b["dir"] and (pathlib.Path(b["dir"]) / "a.py").read_bytes() == b"2"


def test_unsafe_or_cut_archives_are_refused(tmp_path):
    with pytest.raises(RS.RestoreError, match="unsafe member"):
        W.code_from_dataset(TOKEN, hub=CodeHub(_code_tar({"a.py": b"1"}, evil="../escape.py")), root=str(tmp_path / "x"))
    with pytest.raises(RS.RestoreError, match="size mismatch"):
        W.code_from_dataset(TOKEN, hub=CodeHub(_code_tar({"a.py": b"1"}), cut=True), root=str(tmp_path / "y"))
    assert not (tmp_path.parent / "escape.py").exists()


def test_the_archive_name_is_the_exports_and_the_runner_falls_back_to_its_baked_code(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import modal_hf_export as X
    assert W.CODE_TAR == X.CODE_TAR
    r = R.SubprocessRunner(code_dir=str(tmp_path / "baked"))
    lines: list = []
    monkeypatch.setattr(W, "code_from_dataset", lambda *a, **k: (_ for _ in ()).throw(RS.RestoreError("no dataset")))
    r.use_dataset_code(TOKEN, lines.append)
    assert r.code_dir == str(tmp_path / "baked") and "baked into lv-control" in lines[-1]
    monkeypatch.setattr(W, "code_from_dataset", lambda *a, **k: {"dir": "/tmp/lv-code/abc", "commit": "abc", "reused": True})
    r.use_dataset_code(TOKEN, lines.append)
    assert r.code_dir == "/tmp/lv-code/abc"


def test_setup_restore_runs_the_code_dirs_export_script_where_the_weights_are(tmp_path, monkeypatch):
    """Setup fetches the weights into the code dir (the dataset's code archive), so the restore must run THAT modal_hf_export.py: lv-control's
    baked copy has no weights and Modal refused it ("local file /repo/models/face/buffalo_l_w600k_r50.onnx does not exist")."""
    from secondlook.control import runner as RN
    got = {}
    monkeypatch.setattr(RN, "restore_from_hf", lambda env, log, **kw: got.update(kw))
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "modal_hf_export.py").write_text("# the code dir's copy\n")
    r = RN.SubprocessRunner.__new__(RN.SubprocessRunner)
    r.code_dir = str(tmp_path)
    r.restore({}, print)
    assert str(got["script"]) == str(tmp_path / "scripts" / "modal_hf_export.py")
    got.clear()
    r.code_dir = str(tmp_path / "nothing-here")      # no script there: the default (the copy next to restore.py)
    r.restore({}, print)
    assert "script" not in got


def test_every_modal_child_pins_the_image_builder_version_this_client_supports(monkeypatch):
    """A new workspace defaults to a newer image builder (2026.10) than modal 1.5.0 knows; Setup's deploy of lv-live failed with
    "This version of the modal client supports the following image builder versions". Every child gets the client's newest one."""
    from secondlook.control import restore as RS
    from secondlook.control import runner as RN
    monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    v = RN.image_builder_version()
    assert v[:4].isdigit() and v >= "2025.06"
    assert RN.child_env({"MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b"})["MODAL_IMAGE_BUILDER_VERSION"] == v
    acc = {"MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b", "HF_TOKEN": "h"}
    assert RS.CliModalOps(acc).env["MODAL_IMAGE_BUILDER_VERSION"] == v
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")      # set explicitly: kept
    assert RN.child_env({})["MODAL_IMAGE_BUILDER_VERSION"] == "2024.10"
