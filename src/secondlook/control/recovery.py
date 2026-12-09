"""T302: what a target Modal account (or one environment of it) needs so that Setup then Start bring up the current `lv-live` and
`lv-control`, and the dry-run report of `scripts/recovery_check.py` (present / missing / stale; nothing is changed).

The lists below are copies of names in scripts/modal_live.py, scripts/modal_control.py, scripts/modal_vjlm_confirm.py and the engine
scripts (those import modal at the top level; this module imports only the standard library). tests/unit/test_recovery_t302.py compares
each copy with its source. docs/RECOVERY_T302.md has the audit (where Setup gets each item).

The report is built from plain data, so the tests need neither Modal nor Hugging Face:
- `manifest`: the dataset's manifest.json (dict), or None when it could not be read;
- `target`: {"secrets", "volumes", "dicts", "apps"}: sets of names on the target, and "files": {volume: {path: size or None}} (None: a link);
- `hashes`: {volume: {path: sha256}} of the files whose size matched, from the read-only hash pass (None: not run)."""
from __future__ import annotations

import re

from secondlook.control.restore import HUB_MODELS, VOL_BENCH, hub_cache_dir, restore_entries

ENV_VAR = "MODAL_ENVIRONMENT"
ENV_RX = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9-_.]+$")      # = modal._utils.name_utils.is_valid_environment_name (modal 1.5.0)
ENV_MAX = 64

# The Secrets the two apps mount (modal_live.SECRET_*, modal_control.SECRET_CONTROL / SECRET_KEY) and the variable each holds.
SECRETS = {"lv-hf": "HF_TOKEN", "lv-live-key": "LV_LIVE_KEY", "lv-confirm-token": "LV_CONFIRM_TOKEN", "lv-face-key": "LV_FACE_KEY",
           "lv-control-key": "LV_CONTROL_KEY", "lv-memory-key": "LV_MEMORY_KEY"}      # T305: lv-memory-key
VOLUMES = ("lv-hf-cache", "lv-bench", "lv-live-data")      # = runner.VOLUMES
DICTS = ("lv-live-start", "lv-control-state")              # = runner.START_DICT, modal_control.DICT_NAME
APPS = ("lv-control",)                                     # deployed by Setup and left deployed
STOPPED_APPS = ("lv-live",)                                # T237: Setup's last step stops it (a page cannot wake it); Start deploys it
GPU_TAG = "l40s"                                           # modal_live.ENGINE_TAGS["L40S"]: the default GPU
# Files the default live load path (L40S, LV_LIVE_CONFIRM=inproc, BF16 engines, LV_ATTRIB_QUANT none, LV_YOLO_ENGINE=1) opens on lv-bench,
# with what opens them. A folder is checked by one file in it.
LIVE_FILES = (
    ("models/bac4b_merged/config.json", "BAC-4B merged BF16 checkpoint (modal_vjlm_confirm.MERGED_PATH)"),
    ("models/vjlm_lm_qwen3/config.json", "V-JEPA-LM language model on vLLM (modal_vjlm_vllm)"),
    (f"models/vjepa_trt/{GPU_TAG}/encoder_bf16.pt2", "V-JEPA-LM encoder TensorRT engine (modal_vjepa_trt.engine_file('bf16'))"),
    (f"models/vjepa_trt/{GPU_TAG}/encoder_bf16.pt2.gpu.json", "its GPU record (check_engine_gpu)"),
    (f"models/sam3_trt/{GPU_TAG}/image_encoder_bf16.pt2", "SAM 3 image encoder TensorRT engine (modal_sam3_trt.ENGINE_FILE)"),
    (f"models/sam3_trt/{GPU_TAG}/image_encoder_bf16.pt2.gpu.json", "its GPU record (check_engine_gpu)"),
    (f"models/yoloe_trt/{GPU_TAG}/yoloe-26s-seg.engine", "tracker TensorRT engine (modal_live.yolo_engine_path)"),
    (f"models/yoloe_trt/{GPU_TAG}/yoloe-26s-seg.engine.json", "its GPU and prompt record (track.engine_meta_path)"),
)
DATASET_MODELS = ("facebook/sam3",)      # gated: only the dataset has it for a new account (the processor and the tracker model)
BAD = ("missing", "stale")
MAX_LISTED = 40                          # file rows printed per status; the counts cover all


def check_environment(name) -> str | None:
    """A Modal environment name, stripped; None for unset or empty (the workspace's default environment). Raises ValueError otherwise."""
    v = str(name or "").strip()
    if not v:
        return None
    if len(v) > ENV_MAX or not ENV_RX.match(v):
        raise ValueError("a Modal environment name starts with a letter or digit and has only letters, digits, '-', '_' and '.' "
                         f"(at most {ENV_MAX} characters)")
    return v


def modal_env(account: dict) -> dict:
    """The child-process variables of a stored account {token_id, token_secret, environment?}: the pair and, when set, MODAL_ENVIRONMENT."""
    out = {"MODAL_TOKEN_ID": account["token_id"], "MODAL_TOKEN_SECRET": account["token_secret"]}
    if account.get("environment"):
        out[ENV_VAR] = account["environment"]
    return out


def _row(kind: str, name: str, status: str, detail: str = "") -> dict:
    return {"kind": kind, "name": name, "status": status, "detail": detail}


def _named(kind: str, wanted, have: set, missing_detail: str = "") -> list[dict]:
    return [_row(kind, n, "present" if n in have else "missing", "" if n in have else missing_detail) for n in wanted]


def dataset_rows(manifest: dict | None) -> list[dict]:
    """Does the dataset hold what Setup restores from it? Every LIVE_FILES path as a restore target of lv-bench, every DATASET_MODELS repo
    for lv-bench. (The public models of HUB_MODELS are fetched by id, so the dataset need not have them.)"""
    if manifest is None:
        return [_row("dataset", "manifest.json", "missing", "the dataset's manifest could not be read")]
    targets = {e["restore"]["path"] for e in restore_entries(manifest).get(VOL_BENCH, [])}
    rows = [_row("dataset", p, "present" if p in targets else "missing", "" if p in targets else f"not exported: {why}")
            for p, why in LIVE_FILES]
    models = manifest.get("models", {})
    for repo in DATASET_MODELS:
        ok = models.get(repo, {}).get("volume") == VOL_BENCH
        rows.append(_row("dataset", f"model {repo}", "present" if ok else "missing", "" if ok else "gated: export --what models"))
    return rows


def volume_rows(manifest: dict | None, files: dict, hashes: dict | None = None) -> list[dict]:
    """Every restore target of the manifest on its Volume (present / missing / stale by size, and by sha256 when `hashes` has the file),
    then the LIVE_FILES that the manifest does not cover (built on the Volume, or a gap) and the HUB_MODELS snapshots."""
    rows = []
    covered = set()
    for vol, entries in sorted(restore_entries(manifest or {}).items()):
        have, sums = files.get(vol), (hashes or {}).get(vol, {})
        for e in entries:
            p = e["restore"]["path"]
            covered.add((vol, p))
            name = f"{vol}:{p}"
            if have is None:
                rows.append(_row("file", name, "missing", "the Volume is missing"))
            elif p not in have:
                rows.append(_row("file", name, "missing"))
            elif have[p] is not None and have[p] != e["size"]:
                rows.append(_row("file", name, "stale", f"size {have[p]}, manifest {e['size']}"))
            elif p in sums and sums[p] != e["sha256"]:
                rows.append(_row("file", name, "stale", "sha256 differs from the manifest"))
            else:
                rows.append(_row("file", name, "present", "sha256 ok" if p in sums else ""))
    bench = files.get(VOL_BENCH) or {}
    for p, why in LIVE_FILES:
        if (VOL_BENCH, p) not in covered:
            ok = p in bench
            rows.append(_row("file", f"{VOL_BENCH}:{p}", "present" if ok else "missing", "not in the manifest" + ("" if ok else f": {why}")))
    for repo, rev in HUB_MODELS:
        base = hub_cache_dir(repo)
        snap = f"{base}/snapshots/{rev}/"
        if any(k.startswith(snap) for k in bench):
            rows.append(_row("model", f"{repo}@{rev[:12]}", "present"))
        elif any(k.startswith(f"{base}/snapshots/") for k in bench):
            rows.append(_row("model", f"{repo}@{rev[:12]}", "stale", "another revision is cached; Setup fetches this one by id"))
        else:
            rows.append(_row("model", f"{repo}@{rev[:12]}", "missing", "Setup fetches it by id"))
    return rows


def report(manifest: dict | None, target: dict, hashes: dict | None = None) -> dict:
    """-> {"rows": [...], "counts": {status: n}, "ok": no row missing or stale}."""
    rows = (_named("secret", SECRETS, set(target.get("secrets", ())), "Setup creates it")
            + _named("volume", VOLUMES, set(target.get("volumes", ())), "Setup creates it")
            + _named("dict", DICTS, set(target.get("dicts", ())), "Setup creates it")
            + _named("app", APPS, set(target.get("apps", ())), "Setup deploys it")
            + [_row("app", n, "info", "deployed" if n in set(target.get("apps", ())) else "not deployed (Start deploys it)")
               for n in STOPPED_APPS]
            + dataset_rows(manifest)
            + volume_rows(manifest, target.get("files", {}), hashes))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"rows": rows, "counts": counts, "ok": not any(r["status"] in BAD for r in rows)}


def format_report(rep: dict, environment: str | None, hashed: bool) -> str:
    """Plain lines: the non-file rows in full, the file rows counted per status (missing and stale listed, at most MAX_LISTED each);
    the result line counts failed rows first when there are any."""
    where = f"environment {environment}" if environment else "the default environment"
    lines = [f"recovery check of {where} (dry run, nothing changed; sha256 {'checked' if hashed else 'not checked: sizes only'})"]
    for r in rep["rows"]:
        if r["kind"] != "file":
            lines.append(f"{r['status']:8} {r['kind']:8} {r['name']}" + (f"  ({r['detail']})" if r["detail"] else ""))
    files = [r for r in rep["rows"] if r["kind"] == "file"]
    for status in ("missing", "stale"):
        bad = [r for r in files if r["status"] == status]
        for r in bad[:MAX_LISTED]:
            lines.append(f"{status:8} file     {r['name']}" + (f"  ({r['detail']})" if r["detail"] else ""))
        if len(bad) > MAX_LISTED:
            lines.append(f"{status:8} file     ... and {len(bad) - MAX_LISTED} more")
    n = {s: sum(1 for r in files if r["status"] == s) for s in ("present", "missing", "stale")}
    lines.append(f"files: {n['present']} present, {n['missing']} missing, {n['stale']} stale")
    c = rep["counts"]
    failed = f"{c['failed']} failed, " if c.get("failed") else ""      # a manifest that was not read: the line must not read as clear
    lines.append("result: " + ("nothing missing or stale" if rep["ok"] else
                               f"{failed}{c.get('missing', 0)} missing, {c.get('stale', 0)} stale"))
    return "\n".join(lines)
