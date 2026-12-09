"""PaSBench-Video proactive safety benchmark, Healthcare and Daily Life subsets (133 clips, one domain-general hazard rule).

    modal run scripts/bench_pasbench.py::fetch_main          (CPU: the 133 selected clips from the Hugging Face dataset to Volume
                                                             lv-bench /pasbench/videos, restartable; configs/bench_pasbench_v1.json
                                                             locally, metadata only, no video)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_pasbench.py::bench_main --config live [--limit N] [--max-clip-s S] [--dry-run]

Draw (`select_pasbench_rows`): every Healthcare clip (33, all `risk`), then from Daily Life 50 `risk` and 50 `no_risk` clips, a
seeded sample stratified across the `dataset` column (round-robin over datasets, smarthome / smarthome_fp / oops first).

Run: each clip through the live in-process stack of `bench_charades.start_stack` / `bench_charades.run_shard` (deterministic media
grid) with the single instruction "0 tell me when a safety hazard or dangerous situation occurs" sent at media second 0.

Scoring (`score_pasbench`), per clip with alert media times t (seconds):
- risk clip, any_hit: some t in [risk_start - 1, accident + 2];
- risk clip, pre_accident_hit: some t in [max(0, risk_start - 1), accident]; lead_time_s = accident - the first such t;
- risk clip, first_hit_1s: the first alert t lies in [max(0, risk_start - 1), max(risk_start, accident - 1)] (First-Hit@1 style);
- no_risk clip, false_positive: one alert or more.
Per domain (Healthcare, Daily Life, Overall): the three recalls, FPR and specificity, clip-level F1 (any_hit as the true positives,
false-positive clips as the false positives; None when the domain lacks one of the two classes), Wilson 95% intervals
(secondlook.eval.events.wilson), median lead time, per-window seconds p50 / p95. A row with an error or no window is unscored.
Only stdlib (+ modal) at the top level.
"""
import csv
import datetime
import io
import json
import math
import os
import pathlib
import random
import statistics
import sys
import time

try:
    import modal
except ImportError:  # the tests and the dry run need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

import bench_charades as bc

SET_NAME = "bench_pasbench_v1"
SET_PATH = ROOT / "configs" / f"{SET_NAME}.json"
LOCAL_RUNS = ROOT / "logs" / "bench_pasbench"
HF_REPO = "beingbetter11643/PaSBench-Video"
HF_CSV = "annotations/test_annotations.csv"
VIDEO_DIR = "pasbench/videos"                     # on the Volume
SEED = 2026
N_DAILY_RISK, N_DAILY_NO_RISK = 50, 50
DATASET_PRIORITY = ("smarthome", "smarthome_fp", "oops")
DEFAULT_LENGTH_S = 15.0
BEFORE_S, AFTER_S, FIRST_HIT_S = 1.0, 2.0, 1.0
RULE_ID = "hazard"
SENTENCE = "a safety hazard or dangerous situation occurs"
DOMAINS = ("Healthcare", "Daily Life")
GPU = "L40S"
TIMEOUT_S = 7200                                  # the full 133-clip set is ~6,090 s of video at 1x real time

# ------------------------------------------------------------------ the draw (tested)


def _num(v) -> float | None:
    """A CSV cell as a float; None for empty, non-numeric or NaN cells."""
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def video_rel(file_name: str) -> str:
    """The clip's path under `pasbench/videos/` on the Volume: the `file_name` cell without a leading `test/` and `videos/`."""
    parts = [p for p in pathlib.PurePosixPath(str(file_name).strip().lstrip("/")).parts if p not in ("", ".")]
    for lead in ("test", "videos"):
        if len(parts) > 1 and parts[0] == lead:
            parts = parts[1:]
    return "/".join(parts)


def _normalize(r: dict) -> dict:
    fps = _num(r.get("fps"))
    frames = _num(r.get("num_frames"))
    length = round(frames / max(fps or 0.0, 1.0), 3) if frames else DEFAULT_LENGTH_S

    def secs(t_col: str, f_col: str) -> float | None:
        t = _num(r.get(t_col))
        if t is None and fps:
            f = _num(r.get(f_col))
            t = None if f is None else round(f / fps, 3)
        return None if t is None or t < 0 else t
    fn = str(r.get("file_name", "")).strip()
    return {"sample_id": str(r.get("sample_id", "")).strip(), "domain": str(r.get("domain", "")).strip(),
            "dataset": str(r.get("dataset", "")).strip(), "risk_status": str(r.get("risk_status", "")).strip(),
            "file_name": fn, "length_s": length,
            "risk_start_s": secs("risk_start_time_sec", "risk_start_frame"),
            "accident_s": secs("accident_time_sec", "accident_frame"),
            "path": f"{VIDEO_DIR}/{video_rel(fn)}"}


def parse_csv(csv_text: str) -> list[dict]:
    """The annotation CSV -> one dict per row, keys stripped of a UTF-8 BOM and spaces."""
    text = csv_text.lstrip("﻿")
    return [{str(k).lstrip("﻿").strip(): v for k, v in r.items() if k is not None} for r in csv.DictReader(io.StringIO(text))]


def _dataset_order(name: str) -> tuple:
    return (DATASET_PRIORITY.index(name), "") if name in DATASET_PRIORITY else (len(DATASET_PRIORITY), name)


def stratified_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows, round-robin across `dataset` (priority datasets first, then by name), each dataset shuffled by `rng` after a sort
    by sample_id, so the draw does not depend on the CSV row order."""
    groups: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        groups.setdefault(r["dataset"], []).append(r)
    order = sorted(groups, key=_dataset_order)
    for k in order:
        rng.shuffle(groups[k])
    out: list[dict] = []
    while len(out) < n and any(groups[k] for k in order):
        for k in order:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(0))
    return out


def select_pasbench_rows(csv_text: str, n_daily_risk: int = N_DAILY_RISK, n_daily_no_risk: int = N_DAILY_NO_RISK,
                         seed: int = SEED) -> list[dict]:
    """The benchmark clips: every Healthcare row (sorted by sample_id), then the seeded stratified Daily Life `risk` draw, then
    the Daily Life `no_risk` draw. ValueError when a Daily Life class has fewer rows than asked for."""
    rows = [_normalize(r) for r in parse_csv(csv_text)]
    health = sorted((r for r in rows if r["domain"] == "Healthcare"), key=lambda r: r["sample_id"])
    rng = random.Random(seed)
    out = list(health)
    for status, n in (("risk", n_daily_risk), ("no_risk", n_daily_no_risk)):
        pool = [r for r in rows if r["domain"] == "Daily Life" and r["risk_status"] == status]
        if len(pool) < n:
            raise ValueError(f"Daily Life {status}: {len(pool)} rows, {n} asked for")
        out += stratified_sample(pool, n, rng)
    return out


def stratum(item: dict) -> str:
    return "Healthcare" if item["domain"] == "Healthcare" else f"{item['domain']} {item['risk_status']}"


def limit_items(items: list[dict], limit: int = 0) -> list[dict]:
    """The clips of a run. `limit` 0 (or >= all): every clip. Else round-robin over the strata (Healthcare, Daily Life risk,
    Daily Life no_risk), each in set order, so a short run still sees all three."""
    if not limit or limit >= len(items):
        return list(items)
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(stratum(it), []).append(it)
    keys = [k for k in ("Healthcare", "Daily Life risk", "Daily Life no_risk") if k in groups] + \
           sorted(k for k in groups if k not in ("Healthcare", "Daily Life risk", "Daily Life no_risk"))
    out: list[dict] = []
    i = 0
    while len(out) < limit:
        for k in keys:
            if i < len(groups[k]) and len(out) < limit:
                out.append(groups[k][i])
        i += 1
    return out


def cap_items(items: list[dict], max_clip_s: float = 0.0) -> list[dict]:
    """The clips of length <= max_clip_s (set order kept); max_clip_s <= 0: every clip. A clip without a length counts as
    DEFAULT_LENGTH_S."""
    if not max_clip_s or max_clip_s <= 0:
        return list(items)
    return [it for it in items if float(it.get("length_s") or DEFAULT_LENGTH_S) <= max_clip_s]


def pick_clips(items: list[dict], clips: str = "") -> list[dict]:
    """The clips named in `clips` (comma-separated sample ids, set order kept); empty: every clip. An unknown id is an error."""
    want = [c.strip() for c in (clips or "").split(",") if c.strip()]
    if not want:
        return list(items)
    have = {it["sample_id"] for it in items}
    unknown = [c for c in want if c not in have]
    if unknown:
        raise ValueError(f"unknown clip id(s): {', '.join(unknown)}")
    return [it for it in items if it["sample_id"] in set(want)]


def video_timeout(items: list[dict], given: float = 0.0, floor: float = 300.0, margin_s: float = 60.0) -> float:
    """The per-video loop timeout of a run (bench_charades.VIDEO_TIMEOUT_S): the default `floor` when `given` <= 0 (as before);
    a `given` value is refused when it would cut the longest clip (its length + `margin_s`), the cause of M213's 3 unscored clips."""
    if not given or given <= 0:
        return float(floor)
    t = float(given)
    longest = max((float(it.get("length_s") or DEFAULT_LENGTH_S) for it in items), default=0.0)
    if t < longest + margin_s:
        raise ValueError(f"video timeout {t:g} s is below the longest clip {longest:g} s + {margin_s:g} s")
    return t


def set_doc(items: list[dict], seed: int = SEED) -> dict:
    return {"name": SET_NAME,
            "source": {"dataset": f"PaSBench-Video (Hugging Face {HF_REPO})", "csv": HF_CSV, "volume": "lv-bench",
                       "videos": f"/{VIDEO_DIR}/<file_name without test/ and videos/>"},
            "draw": {"seed": seed, "healthcare": "every Healthcare row", "daily_life_risk": N_DAILY_RISK,
                     "daily_life_no_risk": N_DAILY_NO_RISK,
                     "strata": f"round-robin over dataset, {', '.join(DATASET_PRIORITY)} first"},
            "scoring": {"before_s": BEFORE_S, "after_s": AFTER_S, "first_hit_s": FIRST_HIT_S},
            "instruction": pasbench_instruction(SENTENCE),
            "counts": {k: sum(stratum(it) == k for it in items) for k in sorted({stratum(it) for it in items})},
            "items": items}


# ------------------------------------------------------------------ scoring (tested)


def pasbench_instruction(sentence: str) -> str:
    """The instruction sent at media second 0 (no "someone": the hazard need not be a person's action)."""
    return f"0 tell me when {sentence}\n"


def scored(row: dict) -> bool:
    return not row.get("error") and bool(row.get("ticks_s"))


def score_clip(row: dict) -> dict:
    """The per-clip flags of the module docstring. A risk clip without a risk start uses 0; without an accident time, the clip
    end (`length_s`, else no upper bound)."""
    alerts = sorted(float(t) for t in row.get("alerts") or [])
    if row["risk_status"] != "risk":
        return {"false_positive": len(alerts) >= 1, "alerts": len(alerts)}
    rs = row.get("risk_start_s")
    rs = 0.0 if rs is None else float(rs)
    acc = row.get("accident_s")
    acc = float(acc) if acc is not None else float(row["length_s"]) if row.get("length_s") else float("inf")
    lo = max(0.0, rs - BEFORE_S)
    pre = [t for t in alerts if lo <= t <= acc]
    first_hi = max(rs, acc - FIRST_HIT_S)
    return {"any_hit": any(rs - BEFORE_S <= t <= acc + AFTER_S for t in alerts),
            "pre_accident_hit": bool(pre),
            "first_hit_1s": bool(alerts) and lo <= alerts[0] <= first_hi,
            "lead_time_s": round(acc - pre[0], 3) if pre and acc != float("inf") else None,
            "alerts": len(alerts)}


def _rate(k: int, n: int) -> dict:
    lo, hi = bc.wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [None if lo is None else round(lo, 4), None if hi is None else round(hi, 4)]}


def _domain(rows: list[dict]) -> dict:
    risk = [(r, score_clip(r)) for r in rows if r["risk_status"] == "risk"]
    neg = [(r, score_clip(r)) for r in rows if r["risk_status"] != "risk"]
    n_r, n_n = len(risk), len(neg)
    tp = sum(s["any_hit"] for _, s in risk)
    fp = sum(s["false_positive"] for _, s in neg)
    out = {"clips": len(rows), "risk": n_r, "no_risk": n_n,
           "recall_any_hit": _rate(tp, n_r),
           "recall_pre_accident": _rate(sum(s["pre_accident_hit"] for _, s in risk), n_r),
           "recall_first_hit_1s": _rate(sum(s["first_hit_1s"] for _, s in risk), n_r),
           "fpr": _rate(fp, n_n),
           "specificity": _rate(n_n - fp, n_n)}
    if n_r and n_n:
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / n_r
        out["precision"] = round(prec, 4)
        out["f1"] = round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0
    else:
        out["precision"], out["f1"] = None, None
    leads = [s["lead_time_s"] for _, s in risk if s["lead_time_s"] is not None]
    out["lead_time_median_s"] = round(statistics.median(leads), 3) if leads else None
    ticks = [float(x) for r in rows for x in r.get("ticks_s") or []]
    out["tick_p50_s"], out["tick_p95_s"] = bc.pctl(ticks, 0.5), bc.pctl(ticks, 0.95)
    return out


def score_pasbench(rows: list[dict]) -> dict:
    """Per-domain totals (Healthcare, Daily Life, Overall) over the scored rows; `unscored` names the rest."""
    ok = [r for r in rows if scored(r)]
    out = {d: _domain([r for r in ok if r["domain"] == d]) for d in DOMAINS}
    out["Overall"] = _domain(ok)
    out["unscored"] = [{"sample_id": r.get("sample_id"), "error": r.get("error") or "no window"} for r in rows if not scored(r)]
    return out


def summary_lines(s: dict) -> str:
    def pct(x: dict) -> str:
        if x["rate"] is None:
            return "-"
        return f"{100 * x['rate']:.1f}% [{100 * x['ci95'][0]:.1f}, {100 * x['ci95'][1]:.1f}] ({x['k']}/{x['n']})"
    lines = []
    for d in (*DOMAINS, "Overall"):
        t = s[d]
        lines.append(f"{d}: any_hit {pct(t['recall_any_hit'])}; pre_accident {pct(t['recall_pre_accident'])}; "
                     f"first_hit@1 {pct(t['recall_first_hit_1s'])}; FPR {pct(t['fpr'])}; F1 {t['f1']}; "
                     f"lead median {t['lead_time_median_s']} s; tick p50/p95 {t['tick_p50_s']}/{t['tick_p95_s']} s")
    lines.append(f"unscored: {len(s['unscored'])}")
    return "\n".join(lines)


def clip_id(item: dict) -> str:
    """The sample_id as a file-name-safe id (run_shard names one row file per clip after it)."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(item["sample_id"])) or "clip"


def to_pair(item: dict) -> dict:
    """A clip as the pair `bench_charades.run_video` reads (video, rule, label, path, length_s)."""
    return {"video": clip_id(item), "rule": RULE_ID, "label": "pos" if item["risk_status"] == "risk" else "neg",
            "path": item["path"], "length_s": float(item.get("length_s") or DEFAULT_LENGTH_S)}


def plan(items: list[dict]) -> dict:
    secs = sum(float(it.get("length_s") or DEFAULT_LENGTH_S) for it in items)
    est = bc.ASSUME_START_S + secs / bc.ASSUME_SPEED
    return {"clips": len(items), "strata": {k: sum(stratum(it) == k for it in items) for k in sorted({stratum(it) for it in items})},
            "video_s": round(secs, 1),
            "estimate": {"assumed_start_s": bc.ASSUME_START_S, "assumed_speed_x_real_time": bc.ASSUME_SPEED,
                         "wall_min": round(est / 60, 1), "usd": round(bc.usd(est), 2),
                         "worst_case_usd": round(bc.usd(TIMEOUT_S), 2), "fits_timeout": est < TIMEOUT_S}}


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-pasbench")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench, mounted at /vol (= modal_live BENCH)
    RUNS_DIR = f"{L.BENCH}/runs/bench_pasbench"
    _NEEDS = ("modal_attrib.py", "modal_bac_vllm.py", "modal_live.py", "modal_data.py", "bench_charades.py")
    _fetch_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", bc.AV_PIN)
    for _n in _NEEDS:
        _fetch_image = _fetch_image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")
    _bench_image = L._image      # the live image has modal_attrib.py and modal_bac_vllm.py
    for _n in ("modal_live.py", "modal_data.py", "bench_charades.py", "bench_pasbench.py"):
        _bench_image = _bench_image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")

    def _repo_path(file_name: str, files: set[str]) -> str | None:
        """The dataset file of a `file_name` cell: test/videos/<f>, test/<f>, <f>, else the one file with the same tail."""
        fn = file_name.strip().lstrip("/")
        for cand in (f"test/videos/{fn}", f"test/{fn}", fn, f"test/videos/{video_rel(fn)}"):
            if cand in files:
                return cand
        tail = [f for f in files if f.endswith("/" + video_rel(fn))]
        return tail[0] if len(tail) == 1 else None

    @app.function(image=_fetch_image, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)], cpu=2, memory=4096,
                  timeout=1800, retries=0, max_containers=1)
    def fetch_remote(seed: int = SEED) -> dict:
        """The annotation CSV, the draw, only the drawn clips to /vol/pasbench/videos (a file over 1000 bytes is kept), each
        clip's decoded length, the set file beside them; the Volume is committed once at the end."""
        import shutil

        from huggingface_hub import HfApi, hf_hub_download
        vol.reload()
        cache = "/tmp/hf"
        csv_text = pathlib.Path(hf_hub_download(HF_REPO, HF_CSV, repo_type="dataset", cache_dir=cache)).read_text(
            encoding="utf-8-sig")
        items = select_pasbench_rows(csv_text, seed=seed)
        files = set(HfApi().list_repo_files(HF_REPO, repo_type="dataset"))
        missing = []
        for it in items:
            dst = pathlib.Path(L.BENCH, it["path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.is_file() and dst.stat().st_size > 1000):
                src = _repo_path(it["file_name"], files)
                if src is None:
                    missing.append(it["sample_id"])
                    it["error"] = f"no dataset file for {it['file_name']!r}"
                    continue
                it["repo_path"] = src
                local = hf_hub_download(HF_REPO, src, repo_type="dataset", cache_dir=cache)
                tmp = dst.with_name(dst.name + ".part")
                shutil.copyfile(local, tmp)
                tmp.replace(dst)
            it["bytes"] = dst.stat().st_size
            it["length_csv_s"] = it["length_s"]
            decoded = bc.probe_seconds(str(dst), print, it["sample_id"])
            if decoded:
                it["length_s"] = decoded
        doc = set_doc(items, seed)
        doc["missing"] = missing
        pathlib.Path(L.BENCH, "pasbench", "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
        vol.commit()
        return doc

    @app.local_entrypoint()
    def fetch_main(seed: int = SEED):
        """The fetch on Modal; the set file (metadata only) to configs/bench_pasbench_v1.json."""
        doc = fetch_remote.remote(seed)
        print(json.dumps({"counts": doc["counts"], "missing": doc["missing"],
                          "bytes": sum(it.get("bytes", 0) for it in doc["items"])}, indent=1))
        SET_PATH.parent.mkdir(parents=True, exist_ok=True)
        SET_PATH.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"{SET_PATH}: {len(doc['items'])} clips")

    @app.function(image=_bench_image, gpu=GPU, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)],
                  cpu=bc.CONTAINER_CPU, memory=bc.CONTAINER_MEM_GIB * 1024, timeout=TIMEOUT_S, retries=0, max_containers=1,
                  min_containers=0)
    def bench_remote(gpu_ok: bool, config: str, stamp: str, items: list[dict], video_timeout_s: float = 0.0) -> dict:
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        bc.instruction_line = pasbench_instruction      # run_video writes this line; the hazard rule has no "someone"
        bc.VIDEO_TIMEOUT_S = video_timeout(items, video_timeout_s, bc.VIDEO_TIMEOUT_S)      # run_video reads it per clip
        res = bc.run_shard([to_pair(it) for it in items], {RULE_ID: SENTENCE}, config, stamp, RUNS_DIR, L.BENCH, vol.reload,
                           vol.commit)
        by_id = {r["video"]: r for r in res["rows"]}
        rows = [{**it, **{k: v for k, v in by_id.get(clip_id(it),{"error": "not run"}).items() if k not in ("windows",)}}
                for it in items]
        summary = score_pasbench(rows)
        out = pathlib.Path(RUNS_DIR, config, stamp)
        out.mkdir(parents=True, exist_ok=True)
        (out / "rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        meta = {k: res[k] for k in ("container_s", "start_s", "gpu_mib_peak", "gpu_peak_error", "memory_line")}
        (out / "summary.json").write_text(json.dumps({"score": summary, **meta}, indent=1, default=str))
        vol.commit()
        return {"rows": rows, "score": summary, **meta}

    @app.local_entrypoint()
    def bench_main(config: str = "live", limit: int = 0, max_clip_s: float = 0.0, dry_run: bool = False, clips: str = "",
                   video_timeout_s: float = 0.0, container_timeout_s: int = 0):
        """The plan and cost estimate; without --dry-run, the paid run on one L40S (LV_MODAL_GPU_OK=1 needed); rows.jsonl and
        summary.json on the Volume (/runs/bench_pasbench/<config>/<stamp>/) and in logs/bench_pasbench/<config>/<stamp>/.
        `clips`: only these sample ids (comma-separated); `video_timeout_s`: the per-video timeout (default 300 s);
        `container_timeout_s`: the container's hard limit (default TIMEOUT_S), to bound a short run's worst-case cost."""
        bc.check_arm(config)
        doc = json.loads(SET_PATH.read_text())
        items = limit_items(cap_items(pick_clips([it for it in doc["items"] if not it.get("error")], clips), max_clip_s), limit)
        vt = video_timeout(items, video_timeout_s, bc.VIDEO_TIMEOUT_S)
        print(json.dumps({"config": config, "set": doc["name"], "max_clip_s": max_clip_s, "clips": clips, "video_timeout_s": vt,
                          "container_timeout_s": container_timeout_s or TIMEOUT_S,
                          "worst_case_usd_at_container_timeout": round(bc.usd(container_timeout_s or TIMEOUT_S), 2),
                          **plan(items)}, indent=1))
        if dry_run:
            return
        if not L.CFG.inproc or L.CFG.gpu != GPU:
            raise SystemExit(f"bench needs LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU={GPU} (have {L.CFG.confirm}, {L.CFG.gpu})")
        if os.environ.get("LV_MODAL_GPU_OK") != "1":
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        commit_id, dirty = bc.git_commit()
        t0 = time.time()
        fn = bench_remote.with_options(timeout=int(container_timeout_s)) if container_timeout_s > 0 else bench_remote
        r = fn.remote(True, config, stamp, items, vt)
        wall = time.time() - t0
        meta = {"config": config, "set": doc["name"], "set_sha256": bc.sha256_file(SET_PATH), "limit": limit, "max_clip_s": max_clip_s,
                "clips": [it["sample_id"] for it in items], "video_timeout_s": vt, "stamp": stamp,
                "date": datetime.date.today().isoformat(), "commit": commit_id, "dirty": dirty, "gpu": GPU,
                "instruction": pasbench_instruction(SENTENCE), "wall_s": round(wall, 1),
                **{k: r[k] for k in ("container_s", "start_s", "gpu_mib_peak", "gpu_peak_error", "memory_line")},
                "cost_usd": round(bc.usd(r["container_s"]), 3)}
        d = LOCAL_RUNS / config / stamp
        d.mkdir(parents=True, exist_ok=True)
        (d / "rows.jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in r["rows"]))
        (d / "summary.json").write_text(json.dumps({"score": r["score"], **meta}, indent=1, default=str))
        print(f"run: {d}  wall {wall / 60:.1f} min  container {r['container_s']:.0f} s  est. ${meta['cost_usd']:.2f}")
        print(summary_lines(r["score"]))
