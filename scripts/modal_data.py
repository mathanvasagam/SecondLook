"""T41: the whole Charades video set and the whole idle dataset on Volume `lv-bench`, once.

    python-ml scripts/modal_data.py plan                    (pure Python: no Modal, no login)
    modal run scripts/modal_data.py::main [--only charades,labels,idle] [--force]     (CPU only, restartable)

Volume layout written here (mount point does not matter; links are relative):
    /charades/Charades_v1_480/<id>.mp4   all 9,848 videos (the 258 in /videos and 10 in /clips are moved here and
                                         replaced by relative symlinks, so the old paths keep working)
    /labels/Charades_v1_{train,test}.csv, Charades_v1_classes.txt
    /idle_full/<member path of the Zenodo zip>, /idle_full/index.json   clip count per folder
    /data_index.json                     counts and bytes per dataset, date, source URLs

Download method: per-member `remotezip` range requests with 32 threads, not one ranged download of the whole
16 GB zip. Reason: it is restartable file by file (a killed run keeps every finished video, and the Volume is
committed every 500 files), needs no 16 GB of scratch disk and no second pass to unzip into the Volume.
Measured today: 258 videos in about 70 s with 8 threads, so 32 threads should take roughly 10-15 minutes
for the 9,590 missing videos (an estimate, not measured at 32 threads).
Cost rules: docs/MODAL_COST_POLICY.md. No retries, hard timeout, nothing deployed. No secret is needed (public hosts).
"""
import json
import os
import pathlib
import shutil
import sys
import threading
import time
import zipfile

try:
    import modal
except ImportError:  # `plan` and the tests need no Modal
    modal = None

VOLUME = "lv-bench"
V = "/v"
CHARADES_BASE = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades"
CHARADES_ZIP_URL = f"{CHARADES_BASE}/Charades_v1_480.zip"
CHARADES_BYTES = 16_339_546_533
CHARADES_COUNT = 9848
CHARADES_PREFIX = "Charades_v1_480/"
LABELS_ZIP_URL = f"{CHARADES_BASE}/Charades.zip"  # annotations archive
LABEL_FILES = ["Charades_v1_train.csv", "Charades_v1_test.csv", "Charades_v1_classes.txt"]
IDLE_BYTES = 977_000_000
IDLE_URLS = ["https://zenodo.org/api/records/14551902/files/IndoorActionDataset-video.zip/content",
             "https://zenodo.org/records/14551902/files/IndoorActionDataset-video.zip?download=1"]
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
REMOTEZIP_PIN = "remotezip==0.12.6"
MISSING_SHARE = 0.005  # more than this share of the videos missing at the end = error
THREADS, COMMIT_EVERY, RETRIES = 32, 500, 2
LEGACY_DIRS = ("videos", "clips")  # Volume folders written by T38/T39

CPU, MEM_GIB, TIMEOUT = 4, 8, 5400
DEADLINE_S = 5100  # stop starting downloads after this, so the final commit fits before the timeout
RATE_CPU_CORE, RATE_MEM_GIB = 0.0000131, 0.00000222  # docs/MODAL_COST_POLICY.md, per second
ASK_ABOVE_USD = 1.0


# ------------------------------------------------------------------ pure helpers (tested)

def worst_case_usd(seconds: float = TIMEOUT, cores: float = CPU, mem_gib: float = MEM_GIB) -> float:
    return seconds * (cores * RATE_CPU_CORE + mem_gib * RATE_MEM_GIB)


def plan_text() -> str:
    cost = worst_case_usd()
    lines = [
        "Modal data fetch (T41), one CPU function `fetch` on Volume " + VOLUME,
        f"container: {CPU} cores, {MEM_GIB} GiB, timeout {TIMEOUT} s, retries=0, no secret",
        f"Charades: {CHARADES_COUNT} videos, {CHARADES_BYTES / 1e9:.1f} GB from {CHARADES_ZIP_URL}",
        (f"  -> /charades/Charades_v1_480/<id>.mp4 ({THREADS} threads, remotezip ranges, commit every {COMMIT_EVERY});"
         f" /videos and /clips files are moved there and replaced by relative symlinks"),
        f"labels: {', '.join(LABEL_FILES)} from {LABELS_ZIP_URL} -> /labels (only if missing)",
        (f"idle: Zenodo 14551902, one zip of about {IDLE_BYTES / 1e6:.0f} MB -> /idle_full/<folder>/<clip> and "
         f"/idle_full/index.json"),
        "index: /data_index.json (counts, bytes, date, source URLs)",
        f"check at the end: more than {MISSING_SHARE:.1%} of the videos missing = error exit",
        f"worst-case cost (runs to its timeout): {TIMEOUT} s * ({CPU} * {RATE_CPU_CORE} + {MEM_GIB} * {RATE_MEM_GIB}) "
        f"= ${cost:.3f}" + ("  (> $1: policy says ask for approval first)" if cost > ASK_ABOVE_USD else ""),
        "storage on the Volume: about 17.5 GB added (plus the old copies if they are not moved)",
    ]
    return "\n".join(lines)


def video_ids(member_names: list) -> list:
    """Sorted video ids of the archive members `Charades_v1_480/<id>.mp4`."""
    return sorted(n[len(CHARADES_PREFIX):-4] for n in member_names
                  if n.startswith(CHARADES_PREFIX) and n.endswith(".mp4") and "/" not in n[len(CHARADES_PREFIX):])


def _nonzero(p: pathlib.Path) -> bool:
    return p.is_file() and p.stat().st_size > 0  # follows symlinks


def move_legacy(vol_root, legacy=LEGACY_DIRS, dest_rel: str = "charades/Charades_v1_480") -> dict:
    """Move real files of <root>/<legacy>/*.mp4 into <root>/<dest_rel>/ and leave a relative symlink behind.
    A file whose destination already holds a non-empty file is replaced by the link only when the sizes agree."""
    root = pathlib.Path(vol_root)
    dest = root / dest_rel
    dest.mkdir(parents=True, exist_ok=True)
    out = {"moved": 0, "deduplicated": 0, "linked_already": 0, "kept": 0}
    for d in legacy:
        src_dir = root / d
        if not src_dir.is_dir():
            continue
        for f in sorted(src_dir.glob("*.mp4")):
            target = dest / f.name
            if f.is_symlink():
                out["linked_already"] += 1
                continue
            if f.stat().st_size == 0:
                continue
            if _nonzero(target):
                if target.stat().st_size != f.stat().st_size:
                    out["kept"] += 1
                    continue
                f.unlink()
                out["deduplicated"] += 1
            else:
                target.unlink(missing_ok=True)
                os.replace(f, target)
                out["moved"] += 1
            f.symlink_to(os.path.relpath(target, src_dir))
    return out


def fetch_all(names: list, dest, fetch, threads: int = THREADS, retries: int = RETRIES, every: int = COMMIT_EVERY,
              commit=None, log=None, deadline: float | None = None) -> dict:
    """Restartable parallel download of dest/<name>.mp4. Existing non-empty files are skipped; others are fetched with
    `fetch(name, tmp_path)` into a temporary name, then renamed. Nothing starts after `deadline` (time.time() value).
    `commit()` runs every `every` finished files and at the end."""
    from concurrent.futures import ThreadPoolExecutor
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not _nonzero(dest / f"{n}.mp4")]
    got, failed = [], {}

    def one(n):
        if deadline is not None and time.time() > deadline:
            return n, "not started: time budget used"
        f, tmp = dest / f"{n}.mp4", dest / f".{n}.part"
        err = ""
        for _ in range(retries + 1):
            try:
                fetch(n, tmp)
                if not tmp.exists() or tmp.stat().st_size == 0:
                    raise RuntimeError("fetch produced no file")
                tmp.rename(f)
                return n, None
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"[:300]
                tmp.unlink(missing_ok=True)
        return n, err

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for i, (n, err) in enumerate(ex.map(one, todo), 1):
            if err is None:
                got.append(n)
            else:
                failed[n] = err
            if i % every == 0:
                if commit:
                    commit()
                if log:
                    log(f"videos {i}/{len(todo)}: {len(got)} new, {len(failed)} failed")
    if commit:
        commit()
    return {"already": len(names) - len(todo), "downloaded": len(got), "failed": failed}


def make_zip_fetch(opener=None):
    """fetch(id, tmp) reading Charades_v1_480/<id>.mp4 by range requests; one RemoteZip per thread
    (`opener` is a stand-in for tests)."""
    local = threading.local()

    def fetch(name: str, tmp: pathlib.Path) -> None:
        if getattr(local, "z", None) is None:
            if opener is None:
                from remotezip import RemoteZip
                local.z = RemoteZip(CHARADES_ZIP_URL)
            else:
                local.z = opener()
        tmp.write_bytes(local.z.read(f"{CHARADES_PREFIX}{name}.mp4"))
    return fetch


def count_videos(dest) -> tuple:
    """(non-empty .mp4 files, their total bytes) in dest."""
    n = b = 0
    d = pathlib.Path(dest)
    if d.is_dir():
        for f in d.glob("*.mp4"):
            if _nonzero(f):
                n += 1
                b += f.stat().st_size
    return n, b


def too_many_missing(present: int, expected: int, share: float = MISSING_SHARE) -> bool:
    return expected > 0 and (expected - present) > share * expected


def idle_index(member_names: list) -> dict:
    """Clip count per folder (folder = parent path of the member) for the video files of a zip listing."""
    out: dict = {}
    for n in member_names:
        if n.endswith("/") or not n.lower().endswith(VIDEO_EXT):
            continue
        folder = str(pathlib.PurePosixPath(n).parent)
        out[folder] = out.get(folder, 0) + 1
    return dict(sorted(out.items()))


def safe_member(name: str) -> bool:
    p = pathlib.PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts


# ------------------------------------------------------------------ remote bodies

def _log(*a) -> None:
    print(*a, flush=True)


def _download_url(urls: list, dest: str) -> dict:
    import urllib.request
    errors = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "secondlook-research/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return {"ok": True, "url": url, "bytes": os.path.getsize(dest)}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {type(e).__name__}: {e}")
    return {"ok": False, "error": " | ".join(errors)}


def _fetch_charades(v: pathlib.Path, commit, t0: float) -> dict:
    res: dict = {"moved": move_legacy(v)}
    commit()
    from remotezip import RemoteZip
    ids = video_ids(RemoteZip(CHARADES_ZIP_URL).namelist())
    res["archive_videos"] = len(ids)
    dest = v / "charades" / "Charades_v1_480"
    stat = fetch_all(ids, dest, make_zip_fetch(), commit=commit, log=_log, deadline=t0 + DEADLINE_S)
    res["videos"] = {"already": stat["already"], "downloaded": stat["downloaded"], "failed": len(stat["failed"]),
                     "first_errors": [f"{n}: {e}" for n, e in list(stat["failed"].items())[:3]]}
    n, b = count_videos(dest)
    res["present"], res["bytes"] = n, b
    _log(f"charades: {n}/{len(ids)} videos, {b / 1e9:.2f} GB; {res['videos']}")
    expected = max(len(ids), CHARADES_COUNT) if ids else CHARADES_COUNT
    res["error"] = (f"{expected - n} of {expected} videos missing (> {MISSING_SHARE:.1%})"
                    if too_many_missing(n, expected) else None)
    return res


def _fetch_labels(v: pathlib.Path, force: bool) -> dict:
    d = v / "labels"
    d.mkdir(parents=True, exist_ok=True)
    missing = [f for f in LABEL_FILES if force or not _nonzero(d / f)]
    res: dict = {"already": [f for f in LABEL_FILES if f not in missing], "fetched": [], "error": None}
    if not missing:
        return res
    dl = _download_url([LABELS_ZIP_URL], "/tmp/Charades.zip")
    if not dl["ok"]:
        res["error"] = dl["error"][:400]
        return res
    with zipfile.ZipFile("/tmp/Charades.zip") as z:
        by_base = {pathlib.PurePosixPath(n).name: n for n in z.namelist() if not n.endswith("/")}
        for f in missing:
            if f in by_base:
                (d / f).write_bytes(z.read(by_base[f]))
                res["fetched"].append(f)
    os.remove("/tmp/Charades.zip")
    left = [f for f in missing if f not in res["fetched"]]
    res["error"] = f"not in the archive: {left}" if left else None
    return res


def _fetch_idle(v: pathlib.Path, force: bool) -> dict:
    root = v / "idle_full"
    index_f = root / "index.json"
    if index_f.exists() and not force:
        idx = json.loads(index_f.read_text())
        return {"skipped": "already on the Volume", "folders": len(idx), "clips": sum(idx.values()),
                "bytes": sum(f.stat().st_size for f in root.rglob("*") if f.is_file()), "error": None}
    d = _download_url(IDLE_URLS, "/tmp/idle_full.zip")
    if not d["ok"]:
        return {"error": d["error"][:400]}
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/tmp/idle_full.zip") as z:
        names = z.namelist()
        for n in names:
            if n.endswith("/") or not safe_member(n):
                continue
            out = root / n
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        idx = idle_index(names)
    os.remove("/tmp/idle_full.zip")
    index_f.write_text(json.dumps(idx, indent=1))
    return {"folders": len(idx), "clips": sum(idx.values()), "zip_bytes": d["bytes"],
            "bytes": sum(f.stat().st_size for f in root.rglob("*") if f.is_file()), "error": None}


def fetch_body(only: str = "", force: bool = False, commit=None, root: str = V) -> dict:
    """CPU. Restartable: everything already on the Volume is skipped. Writes /data_index.json."""
    t0 = time.time()
    commit = commit or (lambda: None)
    v = pathlib.Path(root)
    parts = [p for p in (only.split(",") if only else ["charades", "labels", "idle"]) if p]
    bad = [p for p in parts if p not in ("charades", "labels", "idle")]
    if bad:
        raise ValueError(f"unknown part(s) {bad}; parts are charades, labels, idle")
    res: dict = {}
    if "charades" in parts:
        res["charades"] = _fetch_charades(v, commit, t0)
        commit()
    if "labels" in parts:
        res["labels"] = _fetch_labels(v, force)
        commit()
    if "idle" in parts:
        res["idle"] = _fetch_idle(v, force)
        commit()
    idx_f = v / "data_index.json"
    index = json.loads(idx_f.read_text()) if idx_f.exists() else {"datasets": {}}
    for k, r in res.items():
        index["datasets"][k] = {kk: vv for kk, vv in r.items() if kk != "first_errors"}
    index["date"] = time.strftime("%Y-%m-%d")
    index["sources"] = {"charades": CHARADES_ZIP_URL, "labels": LABELS_ZIP_URL, "idle": IDLE_URLS[0]}
    idx_f.write_text(json.dumps(index, indent=1))
    commit()
    res["seconds"] = round(time.time() - t0, 1)
    errors = {k: r["error"] for k, r in res.items() if isinstance(r, dict) and r.get("error")}
    res["errors"] = errors
    _log(json.dumps(res, indent=1, default=str))
    if errors:
        raise RuntimeError(f"fetch finished with errors: {errors}")
    return res


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    app = modal.App("lv-data")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").pip_install(REMOTEZIP_PIN)

    @app.function(image=image, volumes={V: vol}, cpu=CPU, memory=MEM_GIB * 1024, timeout=TIMEOUT, retries=0,
                  min_containers=0, max_containers=1)
    def fetch(only: str = "", force: bool = False) -> dict:
        vol.reload()
        return fetch_body(only, force, commit=vol.commit)

    @app.local_entrypoint()
    def main(only: str = "", force: bool = False):
        print(plan_text())
        t = time.time()
        res = fetch.remote(only, force)
        d = pathlib.Path(__file__).resolve().parents[1] / "logs/modal_data"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"fetch_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"done in {time.time() - t:.0f} s; rough cost <= ${worst_case_usd(time.time() - t):.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"]:
        print(plan_text())
    else:
        raise SystemExit(__doc__)
