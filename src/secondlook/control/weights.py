"""T230 revision 1: the git-ignored weights that `scripts/modal_live.py` copies into the `lv-live` image (`WEIGHTS`), fetched into the code dir.

The control container's code dir (`LV_CODE_DIR`, `/repo`) holds only `src`, `configs` and `scripts`, so a deploy from there needs the weights next to
them. They are in the private Hugging Face dataset (`LV_HF_DATASET`, `<hf-user>/<dataset-name>`) under `weights/<path>` (see `scripts/modal_hf_export.py`); the sha256 of each is in the
dataset's `manifest.json`. A file that is already there with the right size and hash is skipped; a downloaded file with a wrong hash is deleted and is
an error. Only the standard library is imported at the top level; the Hugging Face API is reached through `restore.HfHub` (tests pass a fake)."""
from __future__ import annotations

import os
import pathlib

from secondlook.control.restore import (
    DATASET,
    HfHub,
    RestoreError,
    parse_manifest,
    require_dataset,
    safe_rel,
)

# = the paths of `modal_live.WEIGHTS` (a test compares them: this module must not import modal_live, which imports modal).
WEIGHTS = ("models/yoloe/yoloe-26s-seg.pt", "models/yoloe/mobileclip2_b.ts", "models/reid/osnet_ain_x1_0_msmt17.pth",
           "models/face/yunet_2023mar.onnx", "models/face/buffalo_l_w600k_r50.onnx")
PREFIX = "weights/"          # where the dataset keeps them


def _matches(path: pathlib.Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"]      # size only: no hashing at deploy


def fetch_weights(code_dir, token: str, log=print, *, hub=None, dataset: str = DATASET, wanted=WEIGHTS) -> dict:
    """Download each of `wanted` from the dataset into `<code_dir>/<path>` (size checked against `manifest.json`; files of that size are skipped).
    `hub` has `read_manifest(repo) -> str` and `download(repo, path_in_dataset, dest_file)`. -> {"fetched": n, "skipped": n, "bytes": n}."""
    dataset = require_dataset(dataset)
    hub = hub if hub is not None else HfHub(token, dataset)
    manifest = parse_manifest(hub.read_manifest(dataset))
    entries = {e["path"]: e for e in manifest.get("files", [])}
    root = pathlib.Path(code_dir)
    fetched = skipped = nbytes = 0
    for rel in wanted:
        entry = entries.get(PREFIX + safe_rel(rel))
        if entry is None:
            raise RestoreError(f"{PREFIX}{rel} is not in the dataset's manifest")
        dest = root / rel
        if _matches(dest, entry):
            skipped += 1
            log(f"weights: {rel} already there")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            hub.download(dataset, entry["path"], tmp)
            if not tmp.is_file() or tmp.stat().st_size != entry["size"]:
                raise RestoreError(f"size mismatch after download: {entry['path']}")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        fetched += 1
        nbytes += entry["size"]
        log(f"weights: {rel} fetched ({entry['size']} bytes)")
    log(f"weights: {fetched} fetched, {skipped} already there")
    return {"fetched": fetched, "skipped": skipped, "bytes": nbytes}



CODE_TAR = "code/secondlook-code.tar.gz"      # = scripts/modal_hf_export.CODE_TAR (a test compares them)
CODE_ROOT = "/tmp/lv-code"                   # one folder per archive (its sha256), reused while the dataset's code is unchanged


def code_from_dataset(token: str, log=print, *, hub=None, dataset: str = DATASET, root: str = CODE_ROOT) -> dict:
    """The deploy code from the cloud: the private dataset's code archive (`git archive` of the repo, put there by
    `modal run scripts/modal_hf_export.py::export --what code`) unpacked into `<root>/<sha12>`, so Setup and Start deploy the code of
    the dataset, not the copy baked into lv-control when it was deployed. The archive's sha256 comes from `manifest.json` (nothing is
    hashed here); a folder already unpacked for it is reused. Members with an absolute path or `..` are refused.
    -> {"dir", "commit", "reused"}."""
    import tarfile
    dataset = require_dataset(dataset)
    hub = hub if hub is not None else HfHub(token, dataset)
    manifest = parse_manifest(hub.read_manifest(dataset))
    entry = next((e for e in manifest.get("files", []) if e["path"] == CODE_TAR), None)
    if entry is None:
        raise RestoreError(f"{CODE_TAR} is not in the dataset's manifest")
    commit = str(manifest.get("git_commit") or "")[:12]
    dest = pathlib.Path(root) / entry["sha256"][:12]
    done = dest / ".lv-code-complete"
    if done.is_file():
        log(f"code: dataset archive of commit {commit or '?'} already unpacked")
        return {"dir": str(dest), "commit": commit, "reused": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.with_name(dest.name + ".part")
    if tmp_dir.exists():
        import shutil
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()
    archive = dest.parent / (dest.name + ".tar.gz")
    try:
        hub.download(dataset, CODE_TAR, archive)
        if not archive.is_file() or archive.stat().st_size != entry["size"]:
            raise RestoreError(f"size mismatch after download: {CODE_TAR}")
        with tarfile.open(archive, "r:gz") as tar:
            for m in tar.getmembers():
                name = m.name
                if name.startswith("/") or ".." in pathlib.PurePosixPath(name).parts or not (m.isreg() or m.isdir()):
                    raise RestoreError(f"unsafe member in the code archive: {name!r}")
            tar.extractall(tmp_dir, filter="data")
        os.replace(tmp_dir, dest)
        done.write_text(commit + "\n")
    finally:
        archive.unlink(missing_ok=True)
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f"code: dataset archive of commit {commit or '?'} unpacked ({entry['size']} bytes)")
    return {"dir": str(dest), "commit": commit, "reused": False}
