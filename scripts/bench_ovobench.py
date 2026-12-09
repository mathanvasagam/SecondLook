"""OVO-Bench Backward Tracing (EPM, ASI, HLD) on Memory v2 + PastAsker.

    modal run scripts/bench_ovobench.py::fetch_main        (CPU: the annotations, the draw, only the drawn videos out of the split
                                                           tar on Hugging Face to Volume lv-bench /ovobench/videos; restartable;
                                                           configs/bench_ovobench_v1.json locally, metadata only, no video)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_ovobench.py::bench_main [--limit-videos N] [--dry-run]

Draw (`select_ovobench_queries`): per task, the videos with a valid query of `0 < realtime <= max_realtime_s`, sorted, shuffled
with random.Random(f"{seed}:{task}"), up to `videos_per_task` of them (a video already drawn by an earlier task only when the task
has too few others); every valid query of the drawn (task, video) pairs, sorted by (video, realtime, id).

Run (`run_video`): the live service once (memory v2 on, no speech, no voice), its proposer, embedders, re-look and verify calls
reused; per video a fresh temp dir with its own MemoryStore, RAM KeyframeStore and PastAsker (no rows or frames shared across
videos). The video is decoded once, causally, at full speed (no sleeps; the memory clock is the media time): a keyframe every
1 s (ingest.to_jpeg, CLIP vector), a scene caption every 4 s (the scene timer's question, memory.observe_scene). At each query's
`realtime` the memory is flushed and the question asked (tz Asia/Kolkata); the free answer maps to an option by
`match_mcq_option` (text embedding cosine, deterministic; "Not observed" to an absence option).

Scoring (`score_ovobench`): accuracy per task and overall (pooled queries; plus the mean of the three tasks, the paper's
aggregate), Wilson 95% intervals (secondlook.eval.events.wilson), ask seconds p50 / p95, the CVPR 2025 reference rows. An error
counts as a wrong answer. Only stdlib (+ modal) at the top level.
"""
import datetime
import difflib
import json
import math
import os
import pathlib
import random
import re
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

SET_NAME = "bench_ovobench_v1"
SET_PATH = ROOT / "configs" / f"{SET_NAME}.json"
LOCAL_RUNS = ROOT / "logs" / "bench_ovobench"
ANNOTATIONS_URL = "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/main/data/ovo_bench_new.json"
HF_REPO = "JoeLeelyf/OVO-Bench"
TAR_PARTS = tuple(f"src_videos.tar.parta{c}" for c in "abcde")
VIDEO_DIR = "ovobench/videos"                     # on the Volume
TASKS = ("EPM", "ASI", "HLD")
SEED = 2026
VIDEOS_PER_TASK = 20
MAX_REALTIME_S = 600.0
KEYFRAME_S = 1.0
SCENE_S = 4.0
TZ = "Asia/Kolkata"
BASE_MS = 1_767_225_600_000                       # 2026-01-01T00:00Z: media second 0 of every video on the memory clock
GPU = "L40S"
TIMEOUT_S = 5400
RATE_PER_S = 0.000542 + 8 * 0.0000131 + 32 * 0.00000222      # L40S + 8 cores + 32 GiB, $ per second (= bench_charades.RATE)
ASSUME_START_S, ASSUME_X_REAL_TIME = 300.0, 4.0              # assumptions for the plan only, not measurements
# An option that admits not knowing (OVO-Bench HLD: "Unable to answer"): the only target of a "Not observed" answer. A content
# claim such as "There is no patio door" or a bare "no" is never one.
UNKNOWN_RE = re.compile(r"\b(?:unable to (?:answer|tell|determine)|cannot (?:tell|answer|determine|be determined|be answered)|"
                        r"can't (?:tell|answer)|unknown|not sure|no idea|no way to tell)\b", re.IGNORECASE)
TIE_EPS = 1e-9
USED_RE = re.compile(r"\[used:[^\]]*\]", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9']+")
# OVO-Bench (CVPR 2025) Backward Tracing, accuracy in percent, every row from arXiv 2501.05510v2 Table 1 (v1 has other values for
# several rows; one version only). Multiple choice, options shown, frames up to the query time.
REFERENCE_SOURCE = "arXiv 2501.05510v2 Table 1"
REFERENCE = {"Flash-VStream-7B": {"EPM": 39.06, "ASI": 37.16, "HLD": 5.91},
             "Qwen2-VL-7B": {"EPM": 47.81, "ASI": 35.48, "HLD": 56.08},
             "LLaVA-OneVision-7B": {"EPM": 54.21, "ASI": 55.41, "HLD": 21.51},
             "GPT-4o": {"EPM": 57.91, "ASI": 75.68, "HLD": 48.66},
             "Gemini 1.5 Pro": {"EPM": 58.59, "ASI": 76.35, "HLD": 52.64}}

# ------------------------------------------------------------------ the draw (tested)


def _realtime(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def valid_query(it: dict, max_realtime_s: float = MAX_REALTIME_S) -> bool:
    """A Backward Tracing item with a video, a question, 0 < realtime <= max_realtime_s, >= 2 string options and an int gt in range."""
    if it.get("task") not in TASKS or not it.get("video") or not it.get("question"):
        return False
    rt = _realtime(it.get("realtime"))
    if rt is None or not 0 < rt <= max_realtime_s:
        return False
    opts, gt = it.get("options"), it.get("gt")
    if not isinstance(opts, list) or len(opts) < 2 or not all(isinstance(o, str) and o.strip() for o in opts):
        return False
    return isinstance(gt, int) and not isinstance(gt, bool) and 0 <= gt < len(opts)


def _order(q: dict) -> tuple:
    return q["video"], _realtime(q["realtime"]), str(q.get("id"))


def select_ovobench_queries(items: list[dict], videos_per_task: int = VIDEOS_PER_TASK, max_realtime_s: float = MAX_REALTIME_S,
                            seed: int = SEED) -> list[dict]:
    """The drawn queries (see the module text): per task a seeded draw of videos, distinct across tasks while others remain."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for it in items:
        if valid_query(it, max_realtime_s):
            groups.setdefault((it["task"], it["video"]), []).append(it)
    used: set[str] = set()
    out: list[dict] = []
    for task in TASKS:
        vids = sorted(v for t, v in groups if t == task)
        random.Random(f"{seed}:{task}").shuffle(vids)
        fresh = [v for v in vids if v not in used]
        again = [v for v in vids if v in used]
        pick = (fresh + again)[:max(0, videos_per_task)]
        used.update(pick)
        for v in pick:
            out.extend(groups[(task, v)])
    return sorted(out, key=_order)


def limit_ovobench_videos(items: list[dict], limit_videos: int = 0) -> list[dict]:
    """Every query of up to `limit_videos` distinct videos, taken round-robin over EPM, ASI, HLD (each task's videos in their
    order of first appearance); `limit_videos` <= 0: all items."""
    if limit_videos <= 0:
        return list(items)
    per_task: dict[str, list[str]] = {t: [] for t in TASKS}
    for it in items:
        lst = per_task.get(it.get("task"))
        if lst is not None and it["video"] not in lst:
            lst.append(it["video"])
    chosen: list[str] = []
    depth = max((len(v) for v in per_task.values()), default=0)
    for i in range(depth):
        for t in TASKS:
            if len(chosen) >= limit_videos:
                break
            if i < len(per_task[t]) and per_task[t][i] not in chosen:
                chosen.append(per_task[t][i])
    keep = set(chosen)
    return [it for it in items if it["video"] in keep]


# ------------------------------------------------------------------ the answer -> option map (tested)


def clean_answer(text: str) -> str:
    return re.sub(r"\s+", " ", USED_RE.sub(" ", text or "")).strip()


def _overlap(a: str, b: str) -> float:
    ta, tb = set(TOKEN_RE.findall(a.lower())), set(TOKEN_RE.findall(b.lower()))
    jac = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    return 0.5 * jac + 0.5 * difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _best(sims: list[float]) -> tuple[int, float]:
    """The argmax and its margin over the runner-up; a tie (margin <= TIE_EPS) is -1, never the lowest index."""
    order = sorted(range(len(sims)), key=lambda i: -sims[i])
    margin = sims[order[0]] - sims[order[1]] if len(sims) > 1 else float("inf")
    return (-1 if margin <= TIE_EPS else order[0]), round(margin, 6) if math.isfinite(margin) else None


def map_mcq(answer_text: str, options: list[str], embed_fn=None) -> tuple[int, str, float | None]:
    """(option index or -1, method, margin) for a free answer; -1 is an abstention (counted wrong, never a guess).
    method: "no_options", "empty", "not_observed" (an answer starting "Not observed": the first option matching UNKNOWN_RE, else
    -1), "embed" (argmax of the cosine between the answer, the "[used: ...]" note removed, and each option under
    `embed_fn(texts) -> (n, d)`) or "overlap" (token Jaccard averaged with the difflib ratio: no `embed_fn`, or it failed).
    A tie between the two best options is -1."""
    if not options:
        return -1, "no_options", None
    text = clean_answer(answer_text)
    if text.lower().startswith("not observed"):
        hit = next((i for i, o in enumerate(options) if UNKNOWN_RE.search(o or "")), -1)
        return hit, "not_observed", None
    if not text:
        return -1, "empty", None
    if embed_fn is not None:
        try:
            vecs = [[float(x) for x in row] for row in embed_fn([text, *options])]
            q = vecs[0]
            qn = math.sqrt(sum(x * x for x in q)) or 1.0
            sims = []
            for v in vecs[1:]:
                vn = math.sqrt(sum(x * x for x in v)) or 1.0
                sims.append(sum(a * b for a, b in zip(q, v)) / (qn * vn))
            idx, margin = _best(sims)
            return idx, "embed", margin
        except Exception as e:  # noqa: BLE001 - the overlap rule below
            print(f"[ovo] embed_fn failed ({type(e).__name__}); token overlap used", flush=True)
    sims = [_overlap(text, o or "") for o in options]
    idx, margin = _best(sims)
    return idx, "overlap", margin


def match_mcq_option(answer_text: str, options: list[str], embed_fn=None) -> int:
    """The option index of `map_mcq` alone."""
    return map_mcq(answer_text, options, embed_fn)[0]


# ------------------------------------------------------------------ the protocols (fixed before the full run, tested)
# Every query is asked twice against the same memory state (an ask writes nothing to memory):
#   P1 "mcq" (primary, the published rows' protocol: options shown at answer time): the question alone drives planning, retrieval
#      and time; OPTIONS_NOTE (the options) is appended to the re-look prompt only (PastAsker.ask answer_note). A code-written
#      "Not observed" answer maps by UNKNOWN_RE; else the reply's letter (`parse_letter`); else the judge on that reply.
#   P2 "judge" (open-ended): the bare question; a "Not observed" answer maps by UNKNOWN_RE; else the judge (`judge`).
#   "embed": the same bare answer mapped by `map_mcq` (text-embedding cosine), the earlier rule, for reference.
# The judge: the system's own LM (temperature 0, a JSON enum of letters + "none"), sees the question, the options and the answer,
# never the ground truth or the video; run twice (options in order and reversed); a disagreement is "none" (-1).
LETTERS = "ABCDEFGH"
OPTIONS_NOTE = ("Options:\n{options}\nStart the reply with the letter of the one option that fits best, as (A), then say in one "
                "sentence what the pictures show.")
JUDGE_SYSTEM = ("Compare an answer to a question with the listed options. Choose the option that states the same place, object, "
                "action, person or count as the answer; a close synonym counts as the same. An answer that names a different place, object or action "
                "than every option is none. An answer that says the thing was not seen, is not visible or cannot be told: the option "
                "that says it cannot be answered or is unknown when there is one, else none. Answer with the JSON only.")
JUDGE_USER = "Question: {question}\nAnswer: {answer}\nOptions:\n{options}"
LETTER_START_RE = re.compile(r"^\W{0,3}(?:answer\s*:?\s*)?(?:\(([A-H])\)|([A-H])[).:](?=\s|$))", re.IGNORECASE)
LETTER_ANY_RE = re.compile(r"\(([A-H])\)")


def option_lines(options: list[str]) -> str:
    return "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))


def options_note(options: list[str]) -> str:
    return OPTIONS_NOTE.format(options=option_lines(options))


def parse_letter(answer_text: str, n: int) -> tuple[int | None, str]:
    """The option index a reply states: its leading letter ("(B) ...", "B) ...", "B. ...", "Answer: (B)") -> "letter"; else one
    distinct "(X)" anywhere in it -> "letter_inline"; else (None, "no_letter"). A letter past the n options counts as none."""
    text = clean_answer(answer_text)
    m = LETTER_START_RE.match(text)
    if m:
        i = LETTERS.index((m.group(1) or m.group(2)).upper())
        return (i, "letter") if i < n else (None, "no_letter")
    found = {LETTERS.index(x.upper()) for x in LETTER_ANY_RE.findall(text)}
    if len(found) == 1 and min(found) < n:
        return found.pop(), "letter_inline"
    return None, "no_letter"


def judge_schema(n: int) -> dict:
    return {"type": "object", "properties": {"choice": {"type": "string", "enum": [*LETTERS[:n], "none"]}},
            "required": ["choice"], "additionalProperties": False}


def judge_once(model_json, question: str, answer: str, options: list[str], order: list[int]) -> int:
    """One judge call with the options shown in `order`; -> the original option index, -1 for "none"."""
    shown = [options[i] for i in order]
    raw = model_json(JUDGE_SYSTEM, JUDGE_USER.format(question=question, answer=clean_answer(answer), options=option_lines(shown)),
                     judge_schema(len(shown)))
    choice = str(json.loads(raw).get("choice", "none")).strip().upper()
    return order[LETTERS.index(choice)] if len(choice) == 1 and choice in LETTERS[:len(shown)] else -1


def judge(model_json, question: str, answer: str, options: list[str]) -> tuple[int, str]:
    """(index or -1, method): "judge" when both orders agree, "judge_disagree" (-1) when not, "judge_error" (-1) on a failed call."""
    try:
        fwd = judge_once(model_json, question, answer, options, list(range(len(options))))
        rev = judge_once(model_json, question, answer, options, list(reversed(range(len(options)))))
    except Exception as e:  # noqa: BLE001 - a failed judge call is an abstention
        print(f"[ovo] judge: {type(e).__name__}", flush=True)
        return -1, "judge_error"
    return (fwd, "judge") if fwd == rev else (-1, "judge_disagree")


def map_p1(answer_text: str, options: list[str], question: str, model_json) -> tuple[int, str]:
    if not clean_answer(answer_text):
        return -1, "empty"
    if clean_answer(answer_text).lower().startswith("not observed"):
        return map_mcq(answer_text, options)[0], "not_observed"
    i, how = parse_letter(answer_text, len(options))
    if i is not None:
        return i, how
    j, jhow = judge(model_json, question, answer_text, options)
    return j, f"fallback_{jhow}"


def map_p2(answer_text: str, options: list[str], question: str, model_json) -> tuple[int, str]:
    if not clean_answer(answer_text):
        return -1, "empty"
    if clean_answer(answer_text).lower().startswith("not observed"):
        return map_mcq(answer_text, options)[0], "not_observed"
    return judge(model_json, question, answer_text, options)


PROTOCOLS = {"mcq": ("pred_mcq", "answer_mcq", "method_mcq", "error_mcq", "seconds_mcq"),
             "judge": ("pred_judge", "answer", "method_judge", "error", "seconds"),
             "embed": ("pred", "answer", "map_method", "error", "seconds")}


def view(results: list[dict], protocol: str) -> list[dict]:
    """The rows as `score_ovobench` reads them under one protocol (its prediction, answer, method, error and seconds)."""
    pk, ak, mk, ek, sk = PROTOCOLS[protocol]
    return [{**r, "pred": r.get(pk), "answer": r.get(ak), "map_method": r.get(mk), "error": r.get(ek), "seconds": r.get(sk)}
            for r in results]


def protocol_doc() -> dict:
    return {"primary": "mcq", "secondary": "judge", "reference": "embed", "options_note": OPTIONS_NOTE, "judge_system": JUDGE_SYSTEM,
            "judge_user": JUDGE_USER, "letter_start_re": LETTER_START_RE.pattern, "unknown_re": UNKNOWN_RE.pattern}


# ------------------------------------------------------------------ scoring (tested)


def pctl(xs: list[float], q: float) -> float | None:
    """Linear-interpolated quantile (q in 0..1); None for no values."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def _rate(k: int, n: int) -> dict:
    from secondlook.eval.events import wilson
    lo, hi = wilson(k, n)
    return {"correct": k, "n": n, "accuracy_pct": round(100.0 * k / n, 1) if n else None,
            "wilson95_pct": [round(100 * lo, 1), round(100 * hi, 1)] if n else [None, None]}


def is_correct(r: dict) -> bool:
    return not r.get("error") and r.get("pred") is not None and r.get("pred") == r.get("gt")


def _not_observed(r: dict) -> bool:
    return clean_answer(str(r.get("answer") or "")).lower().startswith("not observed")


def _answer_kinds(rows: list[dict]) -> dict:
    """Answers starting "Not observed", abstentions (pred -1 without an error), and three answer-free baselines in percent over
    the rows with options: chance (mean 1 / options), always option 0, always "Not observed" (mapped by `map_mcq`)."""
    with_opts = [r for r in rows if r.get("options")]
    n = len(with_opts)

    def pct(k: float) -> float | None:
        return round(100.0 * k / n, 1) if n else None
    return {"not_observed": sum(_not_observed(r) for r in rows),
            "abstained": sum(not r.get("error") and r.get("pred") == -1 for r in rows),
            "gt_is_option0": sum(r.get("gt") == 0 for r in rows),
            "baseline_chance_pct": pct(sum(1.0 / len(r["options"]) for r in with_opts)),
            "baseline_option0_pct": pct(sum(r.get("gt") == 0 for r in with_opts)),
            "baseline_not_observed_pct": pct(sum(map_mcq("Not observed", r["options"])[0] == r.get("gt") for r in with_opts))}


def score_ovobench(results: list[dict]) -> dict:
    """Per task and Overall: correct / n, accuracy %, Wilson 95% (%), the `_answer_kinds` counts; `mean_of_tasks_pct` the unweighted task mean; ask seconds
    p50 / p95 over the answered queries; errors; the published reference rows with their task mean."""
    out: dict = {}
    for t in TASKS:
        rows = [r for r in results if r.get("task") == t]
        out[t] = {**_rate(sum(is_correct(r) for r in rows), len(rows)), **_answer_kinds(rows)}
    out["Overall"] = {**_rate(sum(is_correct(r) for r in results), len(results)), **_answer_kinds(results)}
    accs = [out[t]["accuracy_pct"] for t in TASKS if out[t]["accuracy_pct"] is not None]
    out["mean_of_tasks_pct"] = round(statistics.fmean(accs), 1) if accs else None
    # HLD rewards "Not observed"; the answerable tasks (EPM, ASI) show what that costs: their share answered "Not observed".
    answerable = [r for r in results if r.get("task") in ("EPM", "ASI")]
    fa = sum(_not_observed(r) for r in answerable)
    out["false_abstention"] = _rate(fa, len(answerable))
    hld, far = out["HLD"]["accuracy_pct"], out["false_abstention"]["accuracy_pct"]
    out["hld_balanced_pct"] = round((hld + 100.0 - far) / 2, 1) if hld is not None and far is not None else None
    out["map_methods"] = {m: sum(r.get("map_method") == m for r in results)
                          for m in sorted({str(r.get("map_method")) for r in results if r.get("map_method")})}
    out["by_method"] = {m: _rate(sum(is_correct(r) for r in results if r.get("map_method") == m), n) for m, n in out["map_methods"].items()}
    secs = [float(r["seconds"]) for r in results if not r.get("error") and r.get("seconds") is not None]
    out["ask_latency"] = {"p50_s": pctl(secs, 0.5), "p95_s": pctl(secs, 0.95), "n": len(secs)}
    out["errors"] = sum(bool(r.get("error")) for r in results)
    out["reference_cvpr2025"] = {m: {**v, "mean_of_tasks_pct": round(statistics.fmean(v[t] for t in TASKS), 1)}
                                 for m, v in REFERENCE.items()}
    return out


def summary_lines(s: dict) -> str:
    def cell(x: dict) -> str:
        lo, hi = x["wilson95_pct"]
        return f"{x['accuracy_pct']}% ({x['correct']}/{x['n']}, 95% {lo}-{hi})" if x["n"] else "n/a"
    lines = [f"{k}: {cell(s[k])}" for k in (*TASKS, "Overall")]
    lines += [f"{k} baselines: chance {s[k]['baseline_chance_pct']}%, option0 {s[k]['baseline_option0_pct']}%, "
              f"always-not-observed {s[k]['baseline_not_observed_pct']}%; not_observed {s[k]['not_observed']}, "
              f"abstained {s[k]['abstained']}" for k in (*TASKS, "Overall") if s[k]["n"]]
    lines.append(f"mean of tasks: {s['mean_of_tasks_pct']}%; false abstention (EPM+ASI) {cell(s['false_abstention'])}; "
                 f"HLD balanced {s['hld_balanced_pct']}%; map {s['map_methods']}")
    lines.append(f"ask p50 {s['ask_latency']['p50_s']} s, p95 {s['ask_latency']['p95_s']} s; errors {s['errors']}")
    lines += [f"ref {m}: " + ", ".join(f"{t} {v[t]}" for t in TASKS) + f", mean {v['mean_of_tasks_pct']}"
              for m, v in s["reference_cvpr2025"].items()]
    return "\n".join(lines)


def set_doc(items: list[dict], videos_per_task: int, max_realtime_s: float, seed: int) -> dict:
    return {"name": SET_NAME, "source": ANNOTATIONS_URL, "hf_repo": HF_REPO, "seed": seed, "videos_per_task": videos_per_task,
            "max_realtime_s": max_realtime_s, "tasks": list(TASKS),
            "counts": {t: {"queries": sum(it["task"] == t for it in items),
                           "videos": len({it["video"] for it in items if it["task"] == t})} for t in TASKS},
            "videos": len({it["video"] for it in items}), "items": items}


def plan(items: list[dict]) -> dict:
    """The work and a cost estimate (assumptions, not measurements): each video decoded up to its last query's realtime."""
    last: dict[str, float] = {}
    for it in items:
        last[it["video"]] = max(last.get(it["video"], 0.0), _realtime(it["realtime"]) or 0.0)
    media_s = sum(last.values())
    est = ASSUME_START_S + media_s / ASSUME_X_REAL_TIME
    return {"videos": len(last), "queries": len(items), "by_task": {t: sum(it["task"] == t for it in items) for t in TASKS},
            "media_s": round(media_s, 1),
            "estimate": {"assumed_start_s": ASSUME_START_S, "assumed_x_real_time": ASSUME_X_REAL_TIME,
                         "wall_min": round(est / 60, 1), "usd": round(est * RATE_PER_S, 2),
                         "worst_case_usd": round(TIMEOUT_S * RATE_PER_S, 2), "fits_timeout": est < TIMEOUT_S}}


def tar_target(name: str, wanted: set[str]) -> str | None:
    """The wanted video path a tar member name ends with (`a/b.mp4` matches `x/a/b.mp4` and `a/b.mp4`), else None."""
    n = name.lstrip("./")
    if n in wanted:
        return n
    parts = n.split("/")
    for i in range(1, len(parts)):
        tail = "/".join(parts[i:])
        if tail in wanted:
            return tail
    return None


# ------------------------------------------------------------------ the run (in the container)


def by_video(items: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for it in sorted(items, key=_order):
        groups.setdefault(it["video"], []).append(it)
    return list(groups.items())


def run_video(idx: int, video: str, queries: list[dict], path: str, ctx, say=print) -> list[dict]:
    """One video in its own memory (see the module text). `ctx`: describe, relook, verify, model_json, emb, jpeg_width.
    -> one result row per query."""
    import shutil

    import cv2

    from secondlook.watch import ingest
    from secondlook.watch import memory as M
    from secondlook.watch.keyframes import KeyframeStore, vec_bytes
    root = pathlib.Path(f"/tmp/ovo_{idx}")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    media = {"s": 0.0}

    def clock() -> float:
        return BASE_MS / 1000.0 + media["s"]
    sess = f"ovo{idx}"
    mem = M.MemoryStore(root / "memory.sqlite", clock=clock, key=os.urandom(32))
    mem.anchor_ms = lambda: BASE_MS
    mem.loop_t0 = lambda: 0.0
    mem.session_id = sess
    emb = ctx.emb
    if emb is not None and getattr(emb.text, "ready", True):
        mem.set_embedder(emb.text)
    kf = KeyframeStore(None, None, ram_mb=256.0, clock=clock)
    asker = M.PastAsker(mem, ctx.model_json, keyframes=kf, relook=ctx.relook, clock=clock, keep_days=30.0,
                        clip=emb.clip if emb is not None else None, verify=ctx.verify)
    counts = {"frames": 0, "keyframes": 0, "scenes": 0, "scene_none": 0, "scene_errors": 0}
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not cap.isOpened() or not fps > 0:
        fps = 30.0
    frame_i, next_kf, next_scene, ended = 0, 0.0, 0.0, not cap.isOpened()
    clip = emb.clip if emb is not None else None
    rows = []

    def add_keyframes(batch: list[tuple[int, bytes]]) -> None:
        vecs = [None] * len(batch)
        if clip is not None and getattr(clip, "ready", False) and batch:
            try:
                vecs = [vec_bytes(v) for v in clip.embed_images([j for _, j in batch])]
            except Exception as e:  # noqa: BLE001 - frames without vectors still serve the re-look
                say(f"[ovo] clip: {type(e).__name__}", flush=True)
        for (t_ms, jpeg), vec in zip(batch, vecs):
            kf.add(sess, t_ms, jpeg, vec=vec)
            counts["keyframes"] += 1

    def advance(to_s: float) -> None:
        nonlocal frame_i, next_kf, next_scene, ended
        batch: list[tuple[int, bytes]] = []
        while not ended:
            t = frame_i / fps
            if t > to_s:
                break
            if not cap.grab():
                ended = True
                break
            frame_i += 1
            counts["frames"] += 1
            want_kf, want_scene = t + 1e-6 >= next_kf, t + 1e-6 >= next_scene
            if not (want_kf or want_scene):
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                continue
            media["s"] = t
            jpeg = ingest.to_jpeg(bgr[:, :, ::-1])
            t_ms = BASE_MS + round(t * 1000)
            if want_kf:
                next_kf += KEYFRAME_S
                batch.append((t_ms, jpeg))
                if len(batch) >= 16:
                    add_keyframes(batch)
                    batch = []
            if want_scene:
                next_scene += SCENE_S
                try:
                    text = ctx.describe(jpeg, M.scene_question([], ctx.jpeg_width(jpeg)), wait_s=30.0)
                except Exception as e:  # noqa: BLE001 - counted; the video goes on
                    counts["scene_errors"] += 1
                    say(f"[ovo] scene: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    text = None
                if text is None:
                    counts["scene_none"] += 1
                elif mem.observe_scene(session=sess, text=text, t_ms=t_ms, labels=[], span_s=SCENE_S):
                    counts["scenes"] += 1
        add_keyframes(batch)

    try:
        for q in queries:
            rt = float(_realtime(q["realtime"]))
            advance(rt)
            media["s"] = rt
            mem.flush(30)
            t0 = time.perf_counter()
            try:
                res, err = asker.ask(q["question"], tz=TZ), None
            except Exception as e:  # noqa: BLE001 - a failed question is a counted wrong answer
                res, err = {"answer": ""}, f"{type(e).__name__}: {str(e)[:200]}"
            secs = time.perf_counter() - t0
            t1 = time.perf_counter()
            try:       # P1: the same memory state, the options in the re-look prompt only
                res_mcq, err_mcq = asker.ask(q["question"], tz=TZ, answer_note=options_note(q["options"])), None
            except Exception as e:  # noqa: BLE001 - a failed question is a counted wrong answer
                res_mcq, err_mcq = {"answer": ""}, f"{type(e).__name__}: {str(e)[:200]}"
            secs_mcq = time.perf_counter() - t1
            answer = str(res.get("answer") or "")
            answer_mcq = str(res_mcq.get("answer") or "")
            pred, method, margin = (map_mcq(answer, q["options"], embed_fn=emb.text.embed if emb is not None else None)
                                    if not err else (None, None, None))
            pred_judge, method_judge = map_p2(answer, q["options"], q["question"], ctx.model_json) if not err else (None, None)
            pred_mcq, method_mcq = map_p1(answer_mcq, q["options"], q["question"], ctx.model_json) if not err_mcq else (None, None)
            row = {k: q.get(k) for k in ("id", "task", "video", "realtime", "question", "options", "gt")}
            row.update({"answer": answer, "pred": pred, "map_method": method, "map_margin": margin,
                        "pred_judge": pred_judge, "method_judge": method_judge,
                        "answer_mcq": answer_mcq, "pred_mcq": pred_mcq, "method_mcq": method_mcq, "error_mcq": err_mcq,
                        "seconds_mcq": round(secs_mcq, 3), "relook_mcq": res_mcq.get("relook"), "plan_mcq": res_mcq.get("plan"),
                        "found_mcq": res_mcq.get("found"), "path_mcq": res_mcq.get("path"),
                        "window": [res.get("from_ms"), res.get("to_ms")], "window_mcq": [res_mcq.get("from_ms"), res_mcq.get("to_ms")],
                        "correct": pred == q["gt"] and not err, "seconds": round(secs, 3),
                        "error": err, "path": res.get("path"), "plan": res.get("plan"), "found": res.get("found"),
                        "relook": res.get("relook"), "timings_ms": res.get("timings_ms"), "media_end_s": round(frame_i / fps, 2),
                        "ingest": dict(counts)})
            rows.append(row)
            say(f"[ovo] {idx} {q['task']} {q.get('id')} t={rt:g}s gt {q['gt']} mcq {pred_mcq} ({method_mcq}) judge {pred_judge} "
                f"({method_judge}) embed {pred} in {secs:.2f} + {secs_mcq:.2f} s", flush=True)
    finally:
        cap.release()
        for part in (kf.close, mem.close):
            try:
                part()
            except Exception as e:  # noqa: BLE001
                say(f"[ovo] close: {type(e).__name__}: {e}", flush=True)
        shutil.rmtree(root, ignore_errors=True)
    return rows


def run_bench(items: list[dict], vol_root: str, say=print) -> dict:
    """The live service once, then every video in turn (`run_video`). -> {"results", "summary"}."""
    import dataclasses
    import types

    import modal_live as L
    from secondlook.watch.memory import SCENE_MAX_TOKENS
    t_start = time.perf_counter()
    cfg = dataclasses.replace(L.CFG, stt=False, tts=False, memory_v2=True)
    if not cfg.inproc:
        raise RuntimeError("the bench needs LV_LIVE_CONFIRM=inproc (one GPU lock for every model call)")
    w, history = L.start_service(cfg, os.environ, say=say)
    emb = L.make_embedders(cfg, say=say)
    loader = L.load_embedders(emb, None, say)
    if loader is not None:
        loader.join(600)
    start_s = time.perf_counter() - t_start
    gate = w.inproc.gate
    be_ask = w.loop.be.ask

    def model_json(system_prompt: str, text: str, schema: dict) -> str:
        return be_ask(system_prompt, text, schema, "memory_ask")
    ctx = types.SimpleNamespace(describe=L.make_describer(w.loop, gate, L.SCENE_STAGE, SCENE_MAX_TOKENS),
                                relook=L.make_relook(w.loop, gate), verify=L.make_verifier(w.loop, gate),
                                model_json=model_json, emb=emb, jpeg_width=L.jpeg_width)
    results: list[dict] = []
    for idx, (video, qs) in enumerate(by_video(items)):
        path = f"{vol_root}/{VIDEO_DIR}/{video}"
        if not pathlib.Path(path).is_file():
            results += [{**{k: q.get(k) for k in ("id", "task", "video", "realtime", "question", "options", "gt")},
                         "answer": "", "pred": None, "correct": False, "seconds": None, "error": "video missing",
                         "error_mcq": "video missing"} for q in qs]
            continue
        t = time.perf_counter()
        results += run_video(idx, video, qs, path, ctx, say)
        say(f"[ovo] video {idx + 1}: {video} ({len(qs)} queries) in {time.perf_counter() - t:.0f} s", flush=True)
    same = [r for r in results if not r.get("error") and not r.get("error_mcq")]
    summary = {"same_plan_and_window": {"same": sum(r.get("plan") == r.get("plan_mcq") and r.get("window") == r.get("window_mcq")
                                                    for r in same), "n": len(same)},
               "score": score_ovobench(view(results, "mcq")), "scores": {k: score_ovobench(view(results, k)) for k in PROTOCOLS},
               "protocol": protocol_doc(), "start_s": round(start_s, 1), "container_s": round(time.perf_counter() - t_start, 1)}
    for part in (lambda: w.stop(5.0), lambda: L.close_inproc(w, say), lambda: history.close() if history else None):
        try:
            part()
        except Exception as e:  # noqa: BLE001
            say(f"[ovo] close: {type(e).__name__}: {e}", flush=True)
    return {"results": results, "summary": summary}


def write_run(d: pathlib.Path, results: list[dict], summary: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in results))
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-ovobench")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench, mounted at /vol (= modal_live BENCH)
    RUNS_DIR = f"{L.BENCH}/runs/bench_ovobench"
    _fetch_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "av==19.0.2")
    for _n in ("modal_attrib.py", "modal_bac_vllm.py", "modal_live.py", "modal_data.py", "bench_ovobench.py"):
        _fetch_image = _fetch_image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")
    _bench_image = L._image      # the live image has modal_attrib.py and modal_bac_vllm.py
    for _n in ("modal_live.py", "modal_data.py", "bench_ovobench.py"):
        _bench_image = _bench_image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")

    def _extract(wanted: set[str], dst_root: pathlib.Path) -> dict:
        """The split tar read as one stream: each part downloaded to /tmp in turn and deleted as soon as the stream moves past
        it (at most one part on disk); only the wanted members are written; the read stops once every wanted video is out."""
        import io
        import shutil
        import tarfile

        from huggingface_hub import hf_hub_download
        tmp = pathlib.Path("/tmp/ovo_parts")

        class Parts(io.RawIOBase):
            def __init__(self) -> None:
                self.i, self.f, self.path = 0, None, None

            def readable(self) -> bool:
                return True

            def _next(self) -> bool:
                self._drop()
                if self.i >= len(TAR_PARTS):
                    return False
                name = TAR_PARTS[self.i]
                self.i += 1
                print(f"[ovo-fetch] downloading {name}", flush=True)
                self.path = pathlib.Path(hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=str(tmp)))
                self.f = open(self.path, "rb")      # noqa: SIM115 - closed in _drop
                return True

            def _drop(self) -> None:
                if self.f is not None:
                    self.f.close()
                    self.f = None
                if self.path is not None:
                    self.path.unlink(missing_ok=True)
                    self.path = None
                shutil.rmtree(tmp / ".cache", ignore_errors=True)

            def readinto(self, b) -> int:
                while True:
                    if self.f is None and not self._next():
                        return 0
                    n = self.f.readinto(b)
                    if n:
                        return n
                    self._drop()

            def close(self) -> None:
                self._drop()
                super().close()

        left, got = set(wanted), []
        src = Parts()
        try:
            with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|") as tf:
                for m in tf:
                    if not left:
                        break
                    if not m.isfile():
                        continue
                    hit = tar_target(m.name, left)
                    if hit is None:
                        continue
                    out = dst_root / hit
                    out.parent.mkdir(parents=True, exist_ok=True)
                    part = out.with_name(out.name + ".part")
                    with tf.extractfile(m) as fh, open(part, "wb") as fo:
                        shutil.copyfileobj(fh, fo, 1 << 20)
                    part.replace(out)
                    left.discard(hit)
                    got.append(hit)
                    print(f"[ovo-fetch] {hit} ({m.size} bytes), {len(left)} left", flush=True)
        finally:
            src.close()
            shutil.rmtree(tmp, ignore_errors=True)
        return {"extracted": got, "not_found": sorted(left)}

    @app.function(image=_fetch_image, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)], cpu=4, memory=16384,
                  timeout=3600, retries=0, max_containers=1)
    def fetch_remote(videos_per_task: int = VIDEOS_PER_TASK, max_realtime_s: float = MAX_REALTIME_S, seed: int = SEED) -> dict:
        """The annotations, the draw, the missing drawn videos out of the tar to /vol/ovobench/videos, the manifest beside them;
        the Volume is committed once at the end."""
        import urllib.request
        vol.reload()
        with urllib.request.urlopen(ANNOTATIONS_URL, timeout=120) as r:      # a fixed https address
            raw = json.loads(r.read().decode("utf-8"))
        items = select_ovobench_queries(raw, videos_per_task, max_realtime_s, seed)
        root = pathlib.Path(L.BENCH, VIDEO_DIR)
        vids = sorted({it["video"] for it in items})
        missing = [v for v in vids if not ((root / v).is_file() and (root / v).stat().st_size > 1000)]
        print(f"[ovo-fetch] {len(items)} queries, {len(vids)} videos, {len(missing)} to fetch", flush=True)
        ext = _extract(set(missing), root) if missing else {"extracted": [], "not_found": []}
        doc = set_doc(items, videos_per_task, max_realtime_s, seed)
        doc["missing_videos"] = ext["not_found"]
        doc["extracted_now"] = len(ext["extracted"])
        doc["video_bytes"] = {v: (root / v).stat().st_size for v in vids if (root / v).is_file()}
        pathlib.Path(L.BENCH, "ovobench", "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
        vol.commit()
        return doc

    @app.local_entrypoint()
    def fetch_main(videos_per_task: int = VIDEOS_PER_TASK, max_realtime_s: float = MAX_REALTIME_S, seed: int = SEED):
        """The fetch on Modal; the set file (metadata only) to configs/bench_ovobench_v1.json."""
        doc = fetch_remote.remote(videos_per_task, max_realtime_s, seed)
        print(json.dumps({"counts": doc["counts"], "videos": doc["videos"], "missing_videos": doc["missing_videos"],
                          "bytes": sum(doc["video_bytes"].values())}, indent=1))
        SET_PATH.parent.mkdir(parents=True, exist_ok=True)
        SET_PATH.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"{SET_PATH}: {len(doc['items'])} queries")

    @app.function(image=_bench_image, gpu=GPU, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)], cpu=L.LIVE_CPU,
                  memory=32 * 1024, timeout=TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def bench_remote(gpu_ok: bool, stamp: str, items: list[dict]) -> dict:
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        vol.reload()
        rep = run_bench(items, L.BENCH)
        write_run(pathlib.Path(RUNS_DIR, stamp), rep["results"], rep["summary"])
        vol.commit()
        return rep

    @app.local_entrypoint()
    def bench_main(limit_videos: int = 0, dry_run: bool = False):
        """The plan and cost estimate; without --dry-run, the paid run on one L40S (LV_MODAL_GPU_OK=1 needed); results.jsonl and
        summary.json on the Volume (/runs/bench_ovobench/<stamp>/) and in logs/bench_ovobench/<stamp>/."""
        doc = json.loads(SET_PATH.read_text())
        gone = set(doc.get("missing_videos") or [])
        items = limit_ovobench_videos([it for it in doc["items"] if it["video"] not in gone], limit_videos)
        print(json.dumps({"set": doc["name"], "limit_videos": limit_videos, **plan(items)}, indent=1))
        if dry_run:
            return
        if not L.CFG.inproc or L.CFG.gpu != GPU:
            raise SystemExit(f"bench needs LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU={GPU} (have {L.CFG.confirm}, {L.CFG.gpu})")
        if os.environ.get("LV_MODAL_GPU_OK") != "1":
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        t0 = time.time()
        rep = bench_remote.remote(True, stamp, items)
        wall = time.time() - t0
        summary = {**rep["summary"], "set": doc["name"], "limit_videos": limit_videos, "stamp": stamp,
                   "date": datetime.date.today().isoformat(), "gpu": GPU, "wall_s": round(wall, 1),
                   "cost_usd": round(rep["summary"]["container_s"] * RATE_PER_S, 3)}
        d = LOCAL_RUNS / stamp
        write_run(d, rep["results"], summary)
        print(f"run: {d}  wall {wall / 60:.1f} min  container {summary['container_s']:.0f} s  est. ${summary['cost_usd']:.2f}")
        for k in PROTOCOLS:
            print(f"--- {k}{' (primary)' if k == 'mcq' else ''}")
            print(summary_lines(summary["scores"][k]))
