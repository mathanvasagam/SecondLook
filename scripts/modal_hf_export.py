"""`lv-hf-export`, the private Hugging Face dataset (`LV_HF_DATASET`, `<hf-user>/<dataset-name>`: code, model files, TensorRT engines, manifest).

Run by the coordinator (not from a ticket):

    modal run scripts/modal_hf_export.py::freeze --write            # pip freeze of both venvs of the live image -> requirements*.txt
    modal run scripts/modal_hf_export.py::export --what all --dry-run   # sizes per part, nothing uploaded
    modal run scripts/modal_hf_export.py::export --what all             # code | models | engines | all
    modal run scripts/modal_hf_export.py::check                     # imports in the container; prints `check ok`

Everything runs in a CPU container: model files go Hugging Face -> container -> dataset and Volume -> container -> dataset, never through
the laptop (only `git archive HEAD` of the repo and the three small local weights, 290 MB, are uploaded from here to the container). The
dataset is created with private=True and its `private` flag is checked before every upload. A secret scan (file names, patterns and the values
of the six Secrets of Setup read from the Modal Secrets, T326: `setup_secrets`, compared without printing) runs on every file before it is
uploaded; a match aborts. Files already in the dataset with the same sha256 are skipped. `manifest.json` at the root lists every file.

Child commands used by `secondlook.control.restore` (the token pair is in their environment; secret values come on stdin):
`python scripts/modal_hf_export.py list-volumes | create-volume NAME | put-secret NAME | check`.

Only stdlib (+ modal) at the top level; huggingface_hub is imported inside functions.
"""
import dataclasses
import fnmatch
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time

try:
    import modal
except ImportError:  # the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
# this checkout's code first; lv-control's baked /repo only when this file is not in a checkout (Setup runs this script from the
# dataset's code archive, next to the weights it fetched: the baked copy must not shadow it)
for _d in [d for d in (str(ROOT / "src"), "/repo/src") if pathlib.Path(d, "secondlook").is_dir()][:1]:
    if _d in sys.path:
        sys.path.remove(_d)
    sys.path.insert(0, _d)

APP = "lv-hf-export"
DATASET_ENV = "LV_HF_DATASET"
DATASET = os.environ.get(DATASET_ENV, "").strip()       # = secondlook.control.restore.DATASET (a test compares them)
MANIFEST = "manifest.json"
FORMAT = 1
VOLUME, MOUNT = "lv-bench", "/vol"        # = modal_live.BENCH_VOLUME / BENCH: HF cache /vol/hf, checkpoints and engines under /vol/models
WEIGHTS_MOUNT = "/weights"                # the local weights of the live image (modal_live.WEIGHTS), added to this image the same way
CODE = "/repo"
PARTS = ("code", "models", "engines")
CHUNK = 8 * 1024 * 1024
BATCH_FILES, BATCH_BYTES = 1000, 20 * 2**30    # one commit: at most this many files / bytes (40 hit the Hub commit rate limit, 429)
COMMIT_RETRIES, COMMIT_WAIT_S = 8, 300         # a 429 / 5xx on a commit: wait and retry (the Hub limit is per hour)
SECRETS_VAR = "LV_EXPORT_SECRETS"      # T326: {Secret name: [env names]} in the images, written from the laptop's setup_secrets()


def setup_secrets() -> dict[str, tuple[str, ...]]:
    """T326: every Secret Setup creates -> its env names: lv-hf and lv-live-key (jobs.Manager.setup) plus jobs.missing_secrets(), so the
    scan cannot miss one that Setup gains. On the laptop (tests, `modal run`) from secondlook.control.jobs; in a container (only restore.py
    is in the image) from the image variable SECRETS_VAR that the laptop wrote. {} when neither is there."""
    try:
        from secondlook.control import jobs
    except ImportError:
        return {str(k): tuple(map(str, v)) for k, v in json.loads(os.environ.get(SECRETS_VAR) or "{}").items()}
    out = {"lv-hf": ("HF_TOKEN",), "lv-live-key": ("LV_LIVE_KEY",)}
    for name, vals in jobs.missing_secrets().items():      # fresh values are made there; only the key names are kept
        out[name] = tuple(vals)
    return out


def mounted_secrets(names, skip: str = "") -> list[str]:
    """`names` without those listed in `skip` (comma-separated); lv-hf and lv-live-key are never skipped."""
    drop = {x.strip() for x in (skip or "").split(",") if x.strip()} - {"lv-hf", "lv-live-key"}
    return [n for n in names if n not in drop]


_SETUP_SECRETS = setup_secrets()
SECRETS = tuple(_SETUP_SECRETS)                                             # the export function mounts all of them
SECRET_ENV = tuple(k for keys in _SETUP_SECRETS.values() for k in keys)     # the scan compares their values
HF_PIN = ("huggingface_hub==2.4.0", "hf-xet==1.8.0")      # = requirements-shared.txt
CODE_TAR = "code/secondlook-code.tar.gz"
PARLER_VENV = "/opt/parler"               # = modal_live.PARLER_VENV (a test compares them)
REPORT_GLOB = "logs/*_REPORT.md"


class ExportError(RuntimeError):
    pass


# ------------------------------------------------------------------ what goes in (from modal_live.py and modal_vjlm_confirm.py)

@dataclasses.dataclass(frozen=True)
class ModelSrc:
    repo: str
    revision: str | None = None        # pinned revision; None = what the Volume's HF cache has (refs/main), else the hub's head
    patterns: tuple = ()               # file name patterns (fnmatch); () = every file
    gated: bool = False                # gated repos stay private (the dataset is private; the manifest says so)
    volume: bool = True                # True: restored into the HF cache of the Volume; False: baked into the image at build (Kokoro, Parler)
    licence: str = ""                  # static fallback, used when the repo card has none (marked "static, unverified")
    derive: str = ""                   # "parler_text_encoder": also the tokenizer files of the text encoder named in config.json


# BAC_BASE and BAC_ADAPTER ("4b" folder), MODEL_ID + REVISION, HF_SAM3_ID, STT_MODEL, PARLER_REPO, KOKORO_REPO + KOKORO_FILES.
MODELS = (
    ModelSrc("Qwen/Qwen3-VL-4B-Instruct", licence="Apache-2.0"),                                  # the proposer and the base of BAC-4B
    ModelSrc("momentslab/beyond-anonymous-captions", patterns=("4b/*",)),                         # the BAC-4B adapter (subfolder 4b)
    ModelSrc("kkt94/Llama-V-JEPA-LM-Qwen3-1.7B", revision="46acea21e14fa86b67d2b5787db1d77fea01699a"),
    ModelSrc("facebook/sam3", gated=True),
    ModelSrc("openai/whisper-large-v3-turbo", licence="MIT"),
    # T296: the FP8 defaults of the proposer and of speech-to-text (Hub revisions read 26 Nov 2026)
    ModelSrc("Qwen/Qwen3-VL-4B-Instruct-FP8", revision="fefbb44cbcce8d1bb7e20b920b94f77432b3446d", licence="Apache-2.0"),
    ModelSrc("RedHatAI/whisper-large-v3-turbo-FP8-dynamic", revision="e72a6dca29d039a5c9ea13e622e496ca61e85c34"),
    ModelSrc("ai4bharat/indic-parler-tts", gated=True, volume=False, licence="Apache-2.0", derive="parler_text_encoder"),
    ModelSrc("hexgrad/Kokoro-82M", volume=False, licence="Apache-2.0",
             patterns=("config.json", "kokoro-v1_0.pth", "voices/hm_psi.pt", "voices/hf_alpha.pt", "voices/af_heart.pt",
                       "voices/am_michael.pt", "voices/bf_emma.pt", "voices/bm_george.pt")),
)
# modal_live.WEIGHTS: git-ignored files that the live image copies from the laptop. (repo-relative path, licence). Uploaded to `weights/<path>`,
# so that code archive + weights/ = a working tree.
LOCAL_WEIGHTS = (
    ("models/yoloe/yoloe-26s-seg.pt", "AGPL-3.0 (Ultralytics)"),
    ("models/yoloe/mobileclip2_b.ts", "Apple MobileCLIP2 licence (see apple/ml-mobileclip)"),
    ("models/reid/osnet_ain_x1_0_msmt17.pth", "MIT (torchreid)"),
    ("models/face/yunet_2023mar.onnx", "MIT (OpenCV Zoo YuNet)"),      # T229
    ("models/face/buffalo_l_w600k_r50.onnx", "InsightFace non-commercial research licence (buffalo_l w600k_r50)"),      # T229
)
# Volume lv-bench (V=/vol): merged BAC-4B (modal_vjlm_confirm.MERGED_PATH), the V-JEPA-LM language model (modal_vjlm_vllm), the TensorRT engines
# (modal_vjepa_trt.ENGINE_DIR, modal_sam3_trt.ENGINE_DIR, one folder per GPU tag), the vLLM / inductor / triton compile caches and the Parler caches.
# T302: + models/yoloe_trt, the tracker's TensorRT engine and its .json (modal_live.yolo_engine_path, LV_YOLO_ENGINE=1 by default): without it
# the tracker silently runs the .pt, which is not the current live system.
ENGINE_PATHS = ("models/bac4b_merged", "models/vjlm_lm_qwen3", "models/vjepa_trt", "models/sam3_trt", "models/yoloe_trt", "cache/vllm",
                "cache/parler")
SKIP_SUFFIXES = (".lock", ".tmp", ".part")       # transient files of a running service


# ------------------------------------------------------------------ the secret scan (tested)

NAME_RULES = (("env file", re.compile(r"^\.env(\..*)?$")),
              ("keystore", re.compile(r"\.(keystore|jks|p12|pfx|bks)(\..*)?$", re.IGNORECASE)),
              ("keystore password file", re.compile(r"\.(keystore|jks)\.pass$|^release\.keystore", re.IGNORECASE)),
              ("pem file", re.compile(r"\.(pem|key|ppk)$", re.IGNORECASE)),
              ("key file", re.compile(r"^live_key$|^id_(rsa|ed25519|ecdsa)(\.pub)?$")))
CONTENT_RULES = (("Hugging Face token", re.compile(rb"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}")),
                 ("Modal token id", re.compile(rb"(?<![A-Za-z0-9])ak-[A-Za-z0-9]{20,}")),
                 ("Modal token secret", re.compile(rb"(?<![A-Za-z0-9])as-[A-Za-z0-9]{20,}")),
                 ("private key block", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")))
LITERALS = (b"hf_", b"ak-", b"as-", b"-----BEGIN")      # a window without these cannot match a content rule
MIN_VALUE_LEN = 8                                        # shorter values are not secrets (and would match everywhere)


def name_findings(path: str) -> list[str]:
    """Rules that the file NAME breaks: .env*, keystores, .pem, the key file."""
    base = path.rsplit("/", 1)[-1]
    return [rule for rule, rx in NAME_RULES if rx.search(base)]


class Scanner:
    """Finds secrets in names and bytes. `values` are exact secret values (the six Secrets of Setup, T326): compared in
    memory, never printed. Findings are `(label, rule)`; no finding carries any file content."""

    def __init__(self, values=()) -> None:
        self.values = [v.encode() if isinstance(v, str) else bytes(v) for v in values if v and len(v) >= MIN_VALUE_LEN]
        self.tail = max([len(v) for v in self.values] + [80]) - 1

    def scan_name(self, label: str) -> list[tuple]:
        return [(label, r) for r in name_findings(label)]

    def _window(self, data: bytes, label: str, out: list) -> None:
        for v in self.values:
            if v in data:
                out.append((label, "value of a live secret"))
        if any(x in data for x in LITERALS):
            for rule, rx in CONTENT_RULES:
                if rx.search(data):
                    out.append((label, rule))

    def scan_bytes(self, data: bytes, label: str) -> list[tuple]:
        out = self.scan_name(label)
        self._window(data, label, out)
        return sorted(set(out))

    def scan_stream(self, f, label: str, digest=None) -> list[tuple]:
        """Read `f` in chunks (overlapping by the longest pattern), updating `digest` if given."""
        out, carry = self.scan_name(label), b""
        for block in iter(lambda: f.read(CHUNK), b""):
            if digest is not None:
                digest.update(block)
            self._window(carry + block, label, out)
            carry = block[-self.tail:]
        return sorted(set(out))


def sha256_and_scan(path, scanner: Scanner, label: str) -> tuple[str, list[tuple]]:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        found = scanner.scan_stream(f, label, h)
    return h.hexdigest(), found


def check_scan(found: list, log=print) -> None:
    """Abort on any finding. The message has file names and rule names only."""
    if found:
        for label, rule in sorted(set(found))[:20]:
            log(f"SECRET SCAN: {label}: {rule}")
        raise ExportError(f"secret scan: {len(set(found))} match(es); nothing more is uploaded")


# ------------------------------------------------------------------ the code archive (tested)

def code_excluded(path: str) -> bool:
    """Left out of the code archive: data/, shards/, logs/ (except logs/*_REPORT.md), keystores, .env*, the key file, caches."""
    p = path.strip("/")
    top = p.split("/", 1)[0]
    if top in ("data", "shards", "logs", "models", "cache", "runs", ".git"):
        return not fnmatch.fnmatch(p, REPORT_GLOB) or p.count("/") != 1
    return bool(name_findings(p)) or "__pycache__" in p.split("/")


def filter_code_tar(raw: bytes, scanner: Scanner, log=print) -> tuple[bytes, dict]:
    """`git archive` tar -> deterministic .tar.gz of the regular files that are not excluded; every kept file is scanned first.
    Symlinks and directories are dropped. -> (bytes, {"files": n, "bytes": n, "excluded": n})"""
    out, found, kept, size, excluded = io.BytesIO(), [], 0, 0, 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as src, gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as dst:
        for m in src:
            if not m.isreg():
                continue
            if code_excluded(m.name):
                excluded += 1
                continue
            data = src.extractfile(m).read()
            found += scanner.scan_bytes(data, m.name)
            info = tarfile.TarInfo(m.name)
            info.size, info.mtime, info.mode = len(data), m.mtime, m.mode & 0o755
            dst.addfile(info, io.BytesIO(data))
            kept += 1
            size += len(data)
    check_scan(found, log)
    return out.getvalue(), {"files": kept, "bytes": size, "excluded": excluded}


# ------------------------------------------------------------------ plan, manifest (tested)

@dataclasses.dataclass
class Job:
    """One file of the dataset."""
    path: str                      # path in the dataset
    part: str
    size: int
    sha256: str | None             # None until known (hashed from the local copy)
    source: dict
    licence: str = ""
    licence_source: str = ""
    gated: bool = False
    restore: dict | None = None    # {"volume", "path"}
    local: pathlib.Path | None = None      # the file, when it is on this machine already
    name: str = ""                 # the file name inside its source repo (models)

    def entry(self) -> dict:
        e = {"path": self.path, "part": self.part, "size": self.size, "sha256": self.sha256, "source": self.source,
             "licence": self.licence, "licence_source": self.licence_source, "gated": self.gated}
        if self.restore:
            e["restore"] = self.restore
        return e


def to_gb(n: float) -> float:
    return round(n / 1e9, 3)


def match_patterns(name: str, patterns) -> bool:
    return not patterns or any(fnmatch.fnmatch(name, p) for p in patterns)


def engine_files(volume_root, log=print) -> list[tuple[str, int]]:
    """(path relative to the Volume, size) of every file under ENGINE_PATHS; a missing folder is reported and skipped."""
    root = pathlib.Path(volume_root)
    out = []
    for rel in ENGINE_PATHS:
        base = root / rel
        if not base.is_dir():
            log(f"engines: {rel} is not on the Volume (skipped)")
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.is_symlink() and not p.name.endswith(SKIP_SUFFIXES):
                out.append((p.relative_to(root).as_posix(), p.stat().st_size))
    return out


def merge_manifest(old: dict | None, jobs: list, parts: tuple, models: dict, commit: str | None, now: str) -> dict:
    """The new manifest: the entries of the exported `parts` replaced, those of the other parts kept."""
    keep = [e for e in (old or {}).get("files", []) if e.get("part") not in parts]
    files = sorted(keep + [j.entry() for j in jobs], key=lambda e: e["path"])
    old_models = {r: v for r, v in (old or {}).get("models", {}).items() if "models" not in parts}
    return {"format": FORMAT, "dataset": DATASET, "created": now, "git_commit": commit or (old or {}).get("git_commit"),
            "total_bytes": sum(e["size"] for e in files), "models": {**old_models, **models}, "files": files}


def summarize(jobs: list, remote: dict) -> dict:
    """{part: {files, bytes, to_upload_bytes}}: a file is 'already there' when the dataset has its path and sha256 (or, without a
    local hash, the same size)."""
    parts: dict = {}
    for j in jobs:
        r = remote.get(j.path)
        have = r is not None and ((j.sha256 and r[1] == j.sha256) or (not j.sha256 and r[0] == j.size))
        p = parts.setdefault(j.part, {"files": 0, "bytes": 0, "to_upload_bytes": 0})
        p["files"] += 1
        p["bytes"] += j.size
        p["to_upload_bytes"] += 0 if have else j.size
    return parts


def format_estimate(parts: dict, existing_bytes: int | None, state: str) -> str:
    lines = [f"dataset {DATASET}: {state}"]
    lines.append(f"{'part':8} {'files':>6} {'GB':>9} {'GiB':>9} {'GB to upload':>13}")
    tot = up = 0
    for name in PARTS:
        if name in parts:
            p = parts[name]
            tot, up = tot + p["bytes"], up + p["to_upload_bytes"]
            lines.append(f"{name:8} {p['files']:>6} {to_gb(p['bytes']):>9.3f} {p['bytes'] / 2**30:>9.3f} {to_gb(p['to_upload_bytes']):>13.3f}")
    lines.append(f"{'total':8} {'':>6} {to_gb(tot):>9.3f} {tot / 2**30:>9.3f} {to_gb(up):>13.3f}")
    if existing_bytes is not None:
        lines.append(f"already in the dataset: {to_gb(existing_bytes):.3f} GB (check private storage against the total above)")
    return "\n".join(lines)


# ------------------------------------------------------------------ the orchestration (tested with a fake hub)

def require_dataset(repo: str = "") -> str:
    """Resolve the private HF dataset repo (`owner/name`) or raise a clear ExportError."""
    ds = (repo or os.environ.get(DATASET_ENV, "") or DATASET).strip()
    if not ds or ds.count("/") != 1:
        raise ExportError(f"Set {DATASET_ENV}=<hf-user>/<dataset-name> to point to your private Hugging Face dataset.")
    return ds


def ensure_private(hub, repo: str = DATASET) -> None:
    repo = require_dataset(repo)
    if hub.dataset_private(repo) is not True:
        raise ExportError(f"dataset {repo} is not private (or missing): upload refused")


class Uploader:
    """Commits files in batches; `ensure_private` runs before each one. A re-run skips what is there (sha256), so a stopped run resumes."""

    def __init__(self, hub, log=print) -> None:
        self.hub, self.log = hub, log

    def upload(self, items: list[tuple], message: str) -> None:
        batch, size = [], 0

        def flush() -> None:
            nonlocal batch, size
            if batch:
                ensure_private(self.hub)
                self.hub.commit(DATASET, batch, message)
                self.log(f"uploaded {len(batch)} files ({to_gb(size):.3f} GB)")
            batch, size = [], 0

        for local, rel in items:
            n = os.path.getsize(local)
            if batch and (len(batch) >= BATCH_FILES or size + n > BATCH_BYTES):
                flush()
            batch.append((local, rel))
            size += n
        flush()

    def put_text(self, rel: str, text: str) -> None:
        ensure_private(self.hub)
        self.hub.put_text(DATASET, rel, text)


def resolve_revision(src: ModelSrc, hub, volume_root) -> tuple[str, str]:
    """-> (revision, where it came from): the pin, else refs/main of the Volume's HF cache (what the live app runs), else the hub's head."""
    if src.revision:
        return src.revision, "pinned in the code"
    ref = pathlib.Path(volume_root, "hf/hub", "models--" + src.repo.replace("/", "--"), "refs", "main")
    if src.volume and ref.is_file() and ref.read_text().strip():
        return ref.read_text().strip(), "refs/main of the Volume's HF cache"
    return hub.head_sha(src.repo), "head of the hub at export time (not pinned)"


def model_units(hub, volume_root, log=print) -> list[tuple[ModelSrc, str, list[Job]]]:
    """For each model repo: (src, revision, jobs), file lists and sizes from the hub's metadata (nothing downloaded)."""
    from secondlook.control.restore import snapshot_path
    srcs = list(MODELS)
    units = []
    while srcs:
        src = srcs.pop(0)
        rev, how = resolve_revision(src, hub, volume_root)
        card = hub.card_licence(src.repo)
        lic, lic_src = (card, "repo card") if card else ((src.licence, "static, unverified") if src.licence else ("unknown: see the repo card", "none"))
        jobs = []
        for name, size, sha in hub.source_files(src.repo, rev):
            if not match_patterns(name, src.patterns):
                continue
            jobs.append(Job(path=f"models/{src.repo}/{name}", part="models", size=size, sha256=sha, name=name, gated=src.gated,
                            source={"repo": src.repo, "revision": rev, "revision_from": how, "file": name},
                            licence=lic, licence_source=lic_src,
                            restore={"volume": VOLUME, "path": snapshot_path(src.repo, rev, name)} if src.volume else None))
        units.append((src, rev, jobs))
        if src.derive == "parler_text_encoder":      # modal_live.parler_build_commands: the tokenizer files of config.json's text encoder
            enc = hub.source_json(src.repo, rev, "config.json")["text_encoder"]["_name_or_path"]
            srcs.append(ModelSrc(enc, volume=False, patterns=("*.json", "*.model", "*.txt")))
        log(f"models: {src.repo} @ {rev[:12]} ({how}): {len(jobs)} files, {to_gb(sum(j.size for j in jobs)):.3f} GB")
    return units


def run_export(what: str, dry_run: bool, *, hub, scanner: Scanner, log=print, volume_root=MOUNT, weights_root=WEIGHTS_MOUNT,
               stage_root="/tmp/lv-stage", code_tar: bytes | None = None, commit: str | None = None, now: str | None = None) -> dict:
    """Export the parts named by `what` (code | models | engines | all). With `dry_run`: no download, no upload, the sizes per part."""
    import shutil
    if what != "all" and what not in PARTS:
        raise ExportError(f"--what {what!r}: choose from {', '.join(PARTS)}, all")
    ds = require_dataset()
    parts = PARTS if what == "all" else (what,)
    state = hub.dataset_private(ds)
    if state is False:
        raise ExportError(f"dataset {ds} exists and is not private: nothing is done (it is never changed to private here)")
    if state is None and not dry_run:
        hub.create_dataset(ds)          # private=True
        ensure_private(hub, ds)
    remote = hub.remote_files(ds) if state is not None else {}
    old = json.loads(hub.read_text(ds, MANIFEST) or "null") if state is not None else None
    up = Uploader(hub, log)
    stage = pathlib.Path(stage_root)
    jobs: list[Job] = []
    models: dict = {}
    found: list = []

    def upload_jobs(js: list, paths: dict, message: str) -> None:
        """Skip the jobs the dataset has with the same sha256, upload the others from `paths` {job path: local file}."""
        todo = [j for j in js if not (j.sha256 and remote.get(j.path) and remote[j.path][1] == j.sha256)]
        log(f"{message}: {len(js) - len(todo)} already there, {len(todo)} to upload ({to_gb(sum(j.size for j in todo)):.3f} GB)")
        up.upload([(paths[j.path], j.path) for j in todo], message)

    if "code" in parts:
        if code_tar is None:
            raise ExportError("code: no archive given (run through `modal run ... ::export`)")
        blob, info = filter_code_tar(code_tar, scanner, log)      # the scan runs before anything is uploaded
        log(f"code: {info['files']} files kept, {info['excluded']} excluded, {to_gb(len(blob)):.3f} GB packed")
        j = Job(CODE_TAR, "code", len(blob), hashlib.sha256(blob).hexdigest(), {"git": "archive of HEAD", "commit": commit},
                "per file (see the repository)", "none")
        jobs.append(j)
        if not dry_run:
            stage.mkdir(parents=True, exist_ok=True)
            f = stage / "code.tar.gz"
            f.write_bytes(blob)
            upload_jobs([j], {j.path: f}, "code")
            f.unlink()
        # the three local weights ride along with the code (small; modal_live copies them from the laptop)
        ws = []
        for rel, lic in LOCAL_WEIGHTS:
            p = pathlib.Path(weights_root, rel)
            if p.is_file():
                ws.append(Job(f"weights/{rel}", "code", p.stat().st_size, None, {"local": rel}, lic, "static, unverified",
                              local=p))
            else:
                log(f"weights: {rel} not found under {weights_root} (skipped)")
        jobs += _hash_and_upload(ws, dry_run, scanner, remote, up, found, log, "weights")

    if "models" in parts:
        for src, rev, js in model_units(hub, volume_root, log):
            models[src.repo] = {"revision": rev, "revision_from": js[0].source["revision_from"] if js else "",
                                "volume": VOLUME if src.volume else None, "gated": src.gated,
                                "licence": js[0].licence if js else "", "pinned": bool(src.revision)}
            for j in js:
                found += scanner.scan_name(j.path)
            check_scan(found, log)
            if dry_run:
                jobs += js
                continue
            todo = [j for j in js if not (j.sha256 and remote.get(j.path) and remote[j.path][1] == j.sha256)]
            d = stage / "m" / src.repo.replace("/", "--")
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            paths = hub.download(src.repo, rev, [j.name for j in todo], d)
            for j in todo:
                sha, f = sha256_and_scan(paths[j.name], scanner, j.path)
                found += f
                check_scan(found, log)
                if j.sha256 and j.sha256 != sha:
                    raise ExportError(f"{j.path}: sha256 differs from the hub's metadata after download")
                j.sha256, j.size = sha, os.path.getsize(paths[j.name])
            upload_jobs(js, {j.path: paths[j.name] for j in todo}, f"models: {src.repo}")
            shutil.rmtree(d, ignore_errors=True)
            jobs += js

    if "engines" in parts:
        ejs = [Job(f"volumes/{VOLUME}/{rel}", "engines", size, None, {"volume": VOLUME, "path": rel}, "derived from the models above",
                   "none", restore={"volume": VOLUME, "path": rel}, local=pathlib.Path(volume_root, rel))
               for rel, size in engine_files(volume_root, log)]
        jobs += _hash_and_upload(ejs, dry_run, scanner, remote, up, found, log, "engines")

    if dry_run:
        parts_sum = summarize(jobs, remote)
        existing = sum(v[0] for v in remote.values()) if state is not None else None
        text = format_estimate(parts_sum, existing, "exists, private" if state else "absent (the real run creates it, private)")
        log(text)
        return {"dry_run": True, "parts": parts_sum, "existing_bytes": existing, "text": text}

    manifest = merge_manifest(old, jobs, parts, models, commit, now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    up.put_text(MANIFEST, json.dumps(manifest, indent=1, sort_keys=True))
    log(f"manifest: {len(manifest['files'])} files, {to_gb(manifest['total_bytes']):.3f} GB")
    return {"dry_run": False, "parts": summarize(jobs, remote), "manifest_files": len(manifest["files"])}


def _hash_and_upload(js: list, dry_run: bool, scanner: Scanner, remote: dict, up: Uploader, found: list, log, label: str) -> list:
    """Local files (engines, weights): names are scanned in a dry run; a real run hashes and scans the content in one pass, then uploads
    the files whose sha256 the dataset does not have (symlinks into the source folder, no copy)."""
    for j in js:
        found += scanner.scan_name(j.path)
    check_scan(found, log)
    if dry_run:
        return js
    for j in js:
        j.sha256, f = sha256_and_scan(j.local, scanner, j.path)
        found += f
        check_scan(found, log)
    todo = [j for j in js if not (remote.get(j.path) and remote[j.path][1] == j.sha256)]
    log(f"{label}: {len(js) - len(todo)} already there, {len(todo)} to upload ({to_gb(sum(j.size for j in todo)):.3f} GB)")
    up.upload([(j.local, j.path) for j in todo], label)
    return js


# ------------------------------------------------------------------ the real hub (huggingface_hub)

class RealHub:
    """Hugging Face through `huggingface_hub`; the token is `HF_TOKEN` of the lv-hf Secret (write role). Every method is one API call."""

    def __init__(self, token: str) -> None:
        from huggingface_hub import HfApi
        self.token, self.api = token, HfApi(token=token)

    def dataset_private(self, repo: str):
        try:
            return bool(self.api.dataset_info(repo).private)
        except Exception as e:
            if type(e).__name__ in ("RepositoryNotFoundError", "RepoNotFoundError") or "404" in str(e):
                return None
            raise

    def create_dataset(self, repo: str) -> None:
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)

    def remote_files(self, repo: str) -> dict:
        """{path: (size, sha256 or None)}; the sha256 of an LFS file is its LFS oid."""
        out = {}
        for f in self.api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            if hasattr(f, "size") and f.size is not None:
                lfs = getattr(f, "lfs", None)
                out[f.path] = (f.size, getattr(lfs, "sha256", None) if lfs else None)
        return out

    def read_text(self, repo: str, rel: str):
        from huggingface_hub import hf_hub_download
        try:
            return pathlib.Path(hf_hub_download(repo, rel, repo_type="dataset", token=self.token)).read_text()
        except Exception as e:
            if type(e).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError") or "404" in str(e):
                return None
            raise

    def commit(self, repo: str, items: list, message: str) -> None:
        import time

        from huggingface_hub import CommitOperationAdd
        for attempt in range(COMMIT_RETRIES + 1):
            ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local)) for local, rel in items]
            try:
                self.api.create_commit(repo, ops, repo_type="dataset", commit_message=message)
                return
            except Exception as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if attempt >= COMMIT_RETRIES or code not in (429, 500, 502, 503, 504):
                    raise
                wait = commit_wait(getattr(e, "response", None))
                print(f"commit got HTTP {code}; retry {attempt + 1} of {COMMIT_RETRIES} in {wait} s", flush=True)
                time.sleep(wait)

    def put_text(self, repo: str, rel: str, text: str) -> None:
        self.api.upload_file(path_or_fileobj=text.encode(), path_in_repo=rel, repo_id=repo, repo_type="dataset",
                             commit_message=f"{rel}")

    def head_sha(self, repo: str) -> str:
        return self.api.model_info(repo).sha

    def card_licence(self, repo: str):
        try:
            cd = self.api.model_info(repo).card_data
            lic = getattr(cd, "license", None) if cd is not None else None
            return ", ".join(lic) if isinstance(lic, list) else lic
        except Exception:      # noqa: BLE001  (the licence is informational: any API error means "unknown")
            return None

    def source_files(self, repo: str, revision: str) -> list[tuple]:
        info = self.api.model_info(repo, revision=revision, files_metadata=True)
        out = []
        for s in info.siblings or []:
            lfs = getattr(s, "lfs", None)
            out.append((s.rfilename, s.size or 0, getattr(lfs, "sha256", None) if lfs else None))
        return out

    def source_json(self, repo: str, revision: str, name: str) -> dict:
        from huggingface_hub import hf_hub_download
        return json.loads(pathlib.Path(hf_hub_download(repo, name, revision=revision, token=self.token)).read_text())

    def download(self, repo: str, revision: str, names: list, dest) -> dict:
        from huggingface_hub import hf_hub_download
        return {n: pathlib.Path(hf_hub_download(repo, n, revision=revision, local_dir=str(dest), token=self.token)) for n in names}


def commit_wait(response) -> float:
    """T326: the wait before a commit retry: the Hub's RateLimit reset value (`t`, huggingface_hub.utils.parse_ratelimit_headers) when
    the response carries it, at most COMMIT_WAIT_S; else COMMIT_WAIT_S."""
    try:
        from huggingface_hub.utils import parse_ratelimit_headers
        info = parse_ratelimit_headers(getattr(response, "headers", None) or {})
    except Exception:      # noqa: BLE001  (no parser or odd headers: the fixed wait)
        return COMMIT_WAIT_S
    t = getattr(info, "reset_in_seconds", None) if info is not None else None
    return min(COMMIT_WAIT_S, max(1, int(t))) if isinstance(t, int) else COMMIT_WAIT_S


def secret_values(env=None) -> list[str]:
    """The values the scan compares against (every key of SECRET_ENV: the six Secrets of Setup, T326), from the environment of the
    container."""
    env = os.environ if env is None else env
    return [env[k].strip() for k in SECRET_ENV if env.get(k, "").strip()]


# ------------------------------------------------------------------ freeze (requirements files)

FREEZE_MARK = "### venv: "


def split_freeze(text: str) -> dict:
    """Output of `freeze_remote` ('### venv: main' / '### venv: parler' blocks) -> {name: pip freeze text}."""
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith(FREEZE_MARK):
            cur = line[len(FREEZE_MARK):].strip()
            out[cur] = []
        elif cur is not None and line.strip():
            out[cur].append(line.strip())
    return {k: "\n".join(v) + "\n" for k, v in out.items()}


def freeze_header(name: str, when: str) -> str:
    return (f"# `pip freeze` of the {name} venv of the lv-live image, {when} (modal run scripts/modal_hf_export.py::freeze --write).\n"
            "# Exact pins; vllm brings its own torch. ultralytics, torchreid and CLIP are installed with --no-deps in the image.\n")


# ------------------------------------------------------------------ child commands of restore.py (target account in the environment)

def child_main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "check":
        print(run_check())
    elif cmd == "list-volumes":
        print(json.dumps(sorted(v.name for v in modal.Volume.objects.list())))
    elif cmd == "create-volume":
        modal.Volume.objects.create(argv[1], allow_existing=True)
    elif cmd == "put-secret":      # values on stdin, never in argv; replaced as a whole (T326: one overwrite request, no delete)
        values = json.loads(sys.stdin.read())
        replace_secret(modal.Secret, argv[1], {str(k): str(v) for k, v in values.items()})
    else:
        print(__doc__)
        return 2
    return 0


def _overwrite_helper(secret):
    """T326: Modal's `_Secret._create_deployed(deployment_name, env_dict, ..., overwrite=False)` (modal 1.5.0 modal/secret.py; what
    `modal secret create --force` calls, modal/cli/secret.py), or None when it is missing or its signature differs. It is marked
    hidden (mdmd:hidden), so it is checked before each use."""
    import inspect
    fn = getattr(secret, "_create_deployed", None)
    try:
        params = list(inspect.signature(fn).parameters) if callable(fn) else []
    except (TypeError, ValueError):
        return None
    return fn if params[:2] == ["deployment_name", "env_dict"] and "overwrite" in params else None


def replace_secret(secret, name: str, values: dict) -> str:
    """T326: the Secret `name` holds exactly `values` afterwards; a failed request leaves the old Secret in place (never absent).
    `secret` is `modal.Secret`. Main path: one SecretGetOrCreate with OBJECT_CREATION_TYPE_CREATE_OVERWRITE_IF_EXISTS -> "overwrite".
    Fallback (helper missing or changed): create when absent; else `update` of the existing Secret, one request that keeps the old
    values until it succeeds (keys absent from `values` stay; every Secret of Setup has one fixed key) -> "fallback"."""
    helper = _overwrite_helper(secret)
    if helper is not None:
        helper(name, values, overwrite=True)
        return "overwrite"
    if name not in {getattr(s, "name", None) for s in secret.objects.list()}:
        secret.objects.create(name, values)
    else:
        secret.from_name(name).update(values)
    return "fallback"


def run_check() -> str:
    """Imports of the container and the settings that the functions need; no network, no secrets."""
    import importlib
    for name in ("json", "hashlib", "tarfile", "gzip", "fnmatch"):
        importlib.import_module(name)
    if (DATASET and DATASET.count("/") != 1) or not SECRETS:
        raise ExportError("bad constants")
    Scanner(["x" * 12]).scan_bytes(b"hello", "t")
    return "check ok"


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    app = modal.App(APP)
    bench_vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    if modal.is_local() and not SECRETS:      # T326: the laptop derives them from jobs; never an export without them
        raise ExportError("setup_secrets() gave no Secret (secondlook.control.jobs not importable)")
    # LV_EXPORT_SKIP_SECRETS=lv-memory-key: Setup Secrets never created on this account (e.g. before the first Start) are not
    # mounted; nothing of a Secret that never existed can be in the files. lv-hf and lv-live-key cannot be skipped. Decided on the
    # laptop, written into the image and read back in the container, so both declare the same objects.
    _MOUNTED = mounted_secrets(SECRETS, os.environ.get("LV_EXPORT_SKIP_SECRETS", "")) if modal.is_local() else (
        json.loads(os.environ.get("LV_EXPORT_MOUNTED") or "null") or list(SECRETS))
    _light = modal.Image.debian_slim(python_version="3.12").pip_install(*HF_PIN).env(
        {"PYTHONPATH": f"{CODE}/src", SECRETS_VAR: json.dumps(_SETUP_SECRETS),      # T326: the container reads the same list
         "LV_EXPORT_MOUNTED": json.dumps(_MOUNTED)})
    for _rel in ("src/secondlook/__init__.py", "src/secondlook/control/__init__.py", "src/secondlook/control/restore.py"):
        _light = _light.add_local_file(str(ROOT / _rel), f"{CODE}/{_rel}")
    _export_image = _light
    for _rel, _ in LOCAL_WEIGHTS:      # the live image copies these from the laptop too (modal_live.WEIGHTS)
        _export_image = _export_image.add_local_file(str(ROOT / _rel), f"{WEIGHTS_MOUNT}/{_rel}")
    _secrets = [modal.Secret.from_name(n) for n in _MOUNTED]      # = SECRETS unless LV_EXPORT_SKIP_SECRETS names some

    @app.function(image=_export_image, secrets=_secrets, volumes={MOUNT: bench_vol}, cpu=4, memory=8 * 1024,
                  timeout=24 * 3600, retries=0)
    def export_remote(what: str, dry_run: bool, code_tar: bytes | None, commit: str | None) -> dict:
        bench_vol.reload()
        hub = RealHub(os.environ["HF_TOKEN"])
        return run_export(what, dry_run, hub=hub, scanner=Scanner(secret_values()), log=lambda s: print(s, flush=True),
                          code_tar=code_tar, commit=commit)

    @app.function(image=_light, secrets=[modal.Secret.from_name("lv-hf")], volumes={MOUNT: bench_vol}, cpu=4, memory=8 * 1024,
                  timeout=24 * 3600, retries=0)
    def restore_copy_remote(plan: dict) -> dict:
        """Run on the target account: the files of `plan` from the dataset into the Volume, sha256 checked (secondlook.control.restore)."""
        import tempfile

        from huggingface_hub import hf_hub_download

        from secondlook.control.restore import DATASET as DS
        from secondlook.control.restore import RestoreError, copy_into_volume
        if plan["volume"] != VOLUME:
            raise RestoreError(f"this function mounts {VOLUME} only, not {plan['volume']}")

        def fetch(path: str, dest: pathlib.Path) -> None:
            with tempfile.TemporaryDirectory(dir=str(dest.parent)) as d:
                src = hf_hub_download(DS, path, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=d)
                os.replace(src, dest)

        def hub_fetch(repo: str, revision: str) -> None:      # T302: a public live model by id into the Volume's HF cache
            from huggingface_hub import snapshot_download
            snapshot_download(repo, revision=revision, cache_dir=f"{MOUNT}/hf/hub", token=os.environ["HF_TOKEN"])

        bench_vol.reload()
        return copy_into_volume(MOUNT, plan["entries"], plan["refs"], fetch, lambda s: print(s, flush=True), bench_vol.commit,
                                hub=plan.get("hub", []), hub_fetch=hub_fetch)

    @app.function(image=_light, cpu=0.25, memory=256, timeout=300, retries=0)
    def check_remote() -> str:
        return run_check()

    def _live_image():
        """The image of lv-live (modal_live._image) with modal_live.py itself added, so the freeze shows what the live app has installed.
        None where modal_live.py is not there (the containers of the other functions) or its settings are wrong."""
        d = next((x for x in (str(ROOT / "scripts"), "/repo/scripts") if pathlib.Path(x, "modal_live.py").is_file()), None)
        if d is None:
            return None
        if d in sys.path:      # this checkout's modal_live.py (its ROOT has the weights), never lv-control's baked one first
            sys.path.remove(d)
        sys.path.insert(0, d)
        try:
            import modal_live as L
            if pathlib.Path(L.__file__).resolve().parent != pathlib.Path(d).resolve():      # another copy imported earlier
                return None
        except Exception:      # noqa: BLE001  (any import-time failure of modal_live only disables `freeze`)
            return None
        return L._image.add_local_file(str(ROOT / "scripts" / "modal_live.py"), f"{L.CODE}/scripts/modal_live.py")

    freeze_remote = None
    _live_img = _live_image()
    if _live_img is not None:
        @app.function(image=_live_img, cpu=1, memory=2048, timeout=600, retries=0)
        def freeze_remote() -> str:
            out = []
            for name, cmd in (("main", [sys.executable, "-m", "pip", "freeze"]), ("parler", [f"{PARLER_VENV}/bin/pip", "freeze"])):
                p = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
                if p.returncode:
                    raise RuntimeError(f"pip freeze of the {name} venv failed (exit {p.returncode})")
                out.append(f"{FREEZE_MARK}{name}\n{p.stdout}")
            return "\n".join(out)

    @app.local_entrypoint()
    def check():
        """Imports and settings in the container of the export functions; prints `check ok`."""
        print(check_remote.remote())

    @app.local_entrypoint()
    def freeze(write: bool = False):
        """Print `pip freeze` of both venvs of the live image; with --write, requirements.txt and requirements-parler.txt are rewritten."""
        if freeze_remote is None:
            raise SystemExit("freeze needs scripts/modal_live.py next to this file")
        blocks = split_freeze(freeze_remote.remote())
        for name, text in blocks.items():
            print(f"{FREEZE_MARK}{name}\n{text}")
        if write:
            when = time.strftime("%d %b %Y", time.gmtime())
            for name, fn in (("main", "requirements.txt"), ("parler", "requirements-parler.txt")):
                (ROOT / fn).write_text(freeze_header(name, when) + blocks[name])
                print(f"written: {fn}")

    @app.local_entrypoint()
    def export(what: str = "all", dry_run: bool = False):
        """code | models | engines | all. --dry-run prints the size of each part and uploads nothing."""
        code_tar, commit = None, None
        if what in ("code", "all"):
            if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip():
                print("warning: uncommitted changes are not in the archive (git archive HEAD)")
            code_tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        res = export_remote.remote(what, dry_run, code_tar, commit)
        print(json.dumps({k: v for k, v in res.items() if k != "text"}, indent=1))

    @app.local_entrypoint()
    def restore_copy(plan_file: str):
        """Used by secondlook.control.restore on the target account: copy the plan's files from the dataset into the Volume."""
        res = restore_copy_remote.remote(json.loads(pathlib.Path(plan_file).read_text()))
        print("LV_RESTORE_RESULT " + json.dumps(res))


if __name__ == "__main__":
    sys.exit(child_main(sys.argv[1:]))
