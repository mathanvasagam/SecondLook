"""Backup of the account's own results to the private Hugging Face dataset (`LV_HF_DATASET`, `<hf-user>/<dataset-name>`, part "backup"), cloud to cloud.

    modal run scripts/modal_hf_backup.py::backup --dry-run     # list what goes, sizes; nothing uploaded
    modal run scripts/modal_hf_backup.py::backup               # hash + secret scan + upload, then manifest.json updated
    modal run scripts/modal_hf_backup.py::restore_backup       # on a new account: part "backup" back into its Volumes (sha256 checked)

CPU container only. Files go Volume -> container -> dataset; nothing passes through the laptop. The secret scan and the private check of
scripts/modal_hf_export.py run on every file. Part "backup" entries carry no `restore` key, so Setup does not copy them; restore_backup
does. Public data that can be fetched again (Charades, AVA videos, GMDCSA-24, Market-1501, DanceTrack, HF cache, public checkpoints)
and never-used derived weights (8B merged copies, T4 engines) are left out.
"""
import json
import os
import pathlib
import sys

import modal

APP = "lv-hf-backup"
PART = "backup"
MOUNTS = {"lv-bench": "/vol", "lv-live-data": "/live"}
# (volume, path) roots that are ours and not elsewhere; a file the dataset already has with the same sha256 is skipped
SELECT = (
    ("lv-bench", "runs"), ("lv-bench", "items"), ("lv-bench", "ava/labels"), ("lv-bench", "ava/plans"), ("lv-bench", "ava/clips"),
    ("lv-bench", "labels"), ("lv-bench", "idle/idle_chosen.zip"), ("lv-bench", "idle_full/index.json"),
    ("lv-bench", "falls/gmdcsa24_files.json"), ("lv-bench", "data_index.json"), ("lv-bench", "models/bac4b_merged_fp8"),
    ("lv-live-data", ""),
)
SKIP_SUFFIXES = (".lock", ".tmp", ".part", "-wal", "-shm")
HERE = pathlib.Path(__file__).resolve().parent

app = modal.App(APP)
vols = {n: modal.Volume.from_name(n) for n in MOUNTS}
image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.4.0", "hf-xet==1.8.0")
         .add_local_file(str(HERE / "modal_hf_export.py"), "/repo/scripts/modal_hf_export.py"))
secrets = [modal.Secret.from_name(n) for n in ("lv-hf", "lv-live-key", "lv-confirm-token")]


def _helpers():
    sys.path.insert(0, "/repo/scripts")
    import modal_hf_export as X
    return X


def _files() -> list[tuple[str, str, pathlib.Path, int]]:
    out = []
    for vol, rel in SELECT:
        root = pathlib.Path(MOUNTS[vol])
        base = root / rel if rel else root
        if base.is_file():
            cands = [base]
        elif base.is_dir():
            cands = sorted(p for p in base.rglob("*") if p.is_file() and not p.is_symlink())
        else:
            print(f"missing: {vol}/{rel}", flush=True)
            continue
        for p in cands:
            if not p.name.endswith(SKIP_SUFFIXES):
                out.append((vol, p.relative_to(root).as_posix(), p, p.stat().st_size))
    return out


@app.function(image=image, secrets=secrets, volumes={m: vols[n] for n, m in MOUNTS.items()}, cpu=4, memory=8 * 1024,
              timeout=6 * 3600, retries=0)
def backup_remote(dry_run: bool) -> dict:
    X = _helpers()
    for v in vols.values():
        v.reload()
    hub = X.RealHub(os.environ["HF_TOKEN"])
    if hub.dataset_private(X.DATASET) is not True:
        raise X.ExportError("dataset absent or not private: nothing done")
    files = _files()
    by_top: dict = {}
    for vol, rel, _, size in files:
        k = f"{vol}/{'/'.join(rel.split('/')[:2])}"
        by_top[k] = by_top.get(k, 0) + size
    total = sum(f[3] for f in files)
    print(f"{len(files)} files, {total / 1e9:.3f} GB", flush=True)
    for k, s in sorted(by_top.items(), key=lambda x: -x[1]):
        print(f"  {k}: {s / 1e6:.1f} MB", flush=True)
    if dry_run:
        return {"dry_run": True, "files": len(files), "bytes": total}
    scanner = X.Scanner(X.secret_values())
    remote = hub.remote_files(X.DATASET)
    found: list = []
    jobs, todo = [], []
    for vol, rel, p, size in files:
        path = f"volumes/{vol}/{rel}"
        found += scanner.scan_name(path)
        sha, f = X.sha256_and_scan(p, scanner, path)
        found += f
        X.check_scan(found, lambda s: print(s, flush=True))
        jobs.append(X.Job(path, PART, size, sha, {"volume": vol, "path": rel}, "own results", "none"))
        if not (remote.get(path) and remote[path][1] == sha):
            todo.append((p, path))
    print(f"hashed {len(jobs)}; {len(jobs) - len(todo)} already there, {len(todo)} to upload "
          f"({sum(os.path.getsize(a) for a, _ in todo) / 1e9:.3f} GB)", flush=True)
    X.Uploader(hub, lambda s: print(s, flush=True)).upload(todo, "backup: own results and live data")
    old = json.loads(hub.read_text(X.DATASET, X.MANIFEST) or "null")
    import time
    m = X.merge_manifest(old, jobs, (PART,), {}, None, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    X.Uploader(hub).put_text(X.MANIFEST, json.dumps(m, indent=1, sort_keys=True))
    after = hub.remote_files(X.DATASET)
    # small (non-LFS) files carry no sha256 in the tree listing: size only for those
    bad = [j.path for j in jobs if not (after.get(j.path) and after[j.path][0] == j.size and after[j.path][1] in (j.sha256, None))]
    print(f"verify: {len(jobs) - len(bad)} / {len(jobs)} in the dataset with the same size and sha256", flush=True)
    return {"dry_run": False, "files": len(jobs), "bytes": total, "uploaded": len(todo), "verify_bad": bad[:20],
            "manifest_files": len(m["files"]), "manifest_bytes": m["total_bytes"]}


@app.function(image=image, secrets=[modal.Secret.from_name("lv-hf")], volumes={m: vols[n] for n, m in MOUNTS.items()}, cpu=4,
              memory=8 * 1024, timeout=6 * 3600, retries=0)
def restore_backup_remote() -> dict:
    import hashlib
    import tempfile

    from huggingface_hub import hf_hub_download
    X = _helpers()
    hub = X.RealHub(os.environ["HF_TOKEN"])
    m = json.loads(hub.read_text(X.DATASET, X.MANIFEST))
    n = 0
    for e in (e for e in m["files"] if e.get("part") == PART):
        vol, rel = e["source"]["volume"], e["source"]["path"]
        if ".." in rel.split("/") or vol not in MOUNTS:
            raise ValueError(f"bad entry {e['path']}")
        dest = pathlib.Path(MOUNTS[vol], rel)
        if dest.is_file() and dest.stat().st_size == e["size"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(dest.parent)) as d:
            src = hf_hub_download(X.DATASET, e["path"], repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=d)
            h = hashlib.sha256()
            with open(src, "rb") as f:
                for b in iter(lambda: f.read(1 << 23), b""):
                    h.update(b)
            if h.hexdigest() != e["sha256"]:
                raise ValueError(f"sha256 mismatch {e['path']}")
            os.replace(src, dest)
        n += 1
    for v in vols.values():
        v.commit()
    return {"restored": n}


@app.local_entrypoint()
def backup(dry_run: bool = False):
    print(json.dumps(backup_remote.remote(dry_run), indent=1))


@app.local_entrypoint()
def restore_backup():
    print(json.dumps(restore_backup_remote.remote(), indent=1))
