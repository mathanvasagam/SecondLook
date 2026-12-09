"""T99: who did it? Offline test of VLMs on the AVA DEV clips (GT person boxes, no tracker). Modal A10, one container per model.

    python-ml scripts/modal_attrib.py plan --models qwen3vl2b,qwen35_4b,qwen35_4b_awq,bac4b     (local: calls + worst-case cost)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_attrib.py::main --models qwen3vl2b,qwen35_4b,qwen35_4b_awq,bac4b
    modal volume get lv-bench /runs/attrib logs/attrib                                           (rows + summaries)

For each dev clip (`logs/ava/plan_dev.json`; clips + JSON on Volume lv-bench `/ava/clips/<film>_<t0>.*`): actor = the target, other =
`ava_person_eval.choose_other` (the focus_other rule). Probe times: `pos` = middle of the target interval; `neg` = a time >= 2 s outside
it (before the interval if it fits, else after; skipped if neither fits; note: an `after` window still overlaps the interval for 2 s).
Window = 8 frames evenly over the 4 s ending at the probe time. Views per person: `outline` (full frame, 3 px outline, long side 448)
and `crop` (box x1.6, clipped, long side 448); plus view `who` (both people outlined/labelled P1/P2, one call per time) and `who_bac` (BAC's own QA prompt, name labels,
box string; generated, 40 tokens).
One prefill, logits of the letters A/B/C, p(yes) = softmax over the three. No generation.

T116: `dense_main` scores every labelled person (<= 4) of each clip of a plan at ticks t = 4, 4 + tick_s, ... <= clip end, with GT boxes,
the live 8-frame window (`confirm.attrib_times`) and the live BAC-4B question, at several crop scales (default 1.6 = live, 2.2 = padded):

    python-ml scripts/modal_attrib.py dense-plan --plan logs/ava/plan_dev.json          (local: calls + worst-case cost)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_attrib.py::dense_main --plan-volume /ava/plan_dev.json --stamp d1
    modal volume get lv-bench /runs/attrib_dense/d1 logs/attrib_dense                    (rows.jsonl + summary.json)

`--plan-volume` is the path of the plan JSON inside Volume lv-bench (clips are read from /ava/clips/<film>_<t0>.{mp4,json}).
Re-running with the same --stamp skips the (clip, model, view) already in rows.jsonl.
T118: `--views crop,outline` (outline = full frame, person outlined) and `--model bac4b|bac8b`; summary.json has AUC and the
p_yes >= 0.8 ceiling table per (model, view, crop_scale).

Only stdlib (+ modal) at the top level; numpy / cv2 / torch / transformers are imported inside functions (container import rule).
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

try:
    import modal
except ImportError:  # `plan` and the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
VOLUME, HF_VOLUME = "lv-bench", "lv-hf-cache"
V, HF = "/v", "/hf"
CLIPS_DIR, RUNS_DIR = f"{V}/ava/clips", f"{V}/runs/attrib"

N_FRAMES, WINDOW_S = 8, 4.0
NEG_GAP_S = 2.0
OUTLINE_PX = 3
OUTLINE_RGB = (255, 0, 0)
CROP_SCALE = 1.8
LONG_SIDE = 448
THRESHOLD = 0.5
WARMUP_CALLS = 3
LETTERS = ("A", "B", "C")
VIEWS = ("outline", "crop")
WHO_VIEW = "who"
WHO_RGB = {"P1": (255, 0, 0), "P2": (0, 128, 255)}   # fixed colours of the two labelled people
BAC_VIEW = "who_bac"
BAC_NAMES = ("Alex", "Sam")                           # neutral names; the actor is Alex on even clip indices
BAC_RGB = ((0, 255, 0), (255, 0, 0))                  # BAC BBOX_COLORS[0], [1] (RGB), in name order
BAC_MAX_NEW = 40
BAC_BOX_MODES = ("body", "face", "face_or_body")
BAC_MODE_VIEW = {"body": BAC_VIEW, "face": "who_bac_face", "face_or_body": "who_bac_face_or_body"}
WHO_VIEWS = (WHO_VIEW, *BAC_MODE_VIEW.values())
FACE_SCORE = 0.6
FACE_UPPER = 0.45                                     # a face centre must lie in the top 45% of the person's body box
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_PATH = "/models/face_detection_yunet_2023mar.onnx"
# causal-conv1d prebuilt wheel for torch 2.8 / cu12 / cp312. Empty = skipped: the release page could not be read when T100
# was written (no network from the ticket session), so no wheel name was verified. Fill in the release-asset URL to enable.
CAUSAL_CONV1D_WHEEL = ""

# key -> (hf id, adapter repo, adapter subfolder, image kind: "base" | "ct" (compressed-tensors + fla) | "fast" (+ causal-conv1d))
MODELS = {
    "qwen3vl2b": ("Qwen/Qwen3-VL-2B-Instruct", None, None, "base"),
    "qwen35_4b": ("Qwen/Qwen3.5-4B", None, None, "base"),             # reference path (no fast kernels)
    "qwen35_4b_fast": ("Qwen/Qwen3.5-4B", None, None, "fast"),        # same weights, fla + causal-conv1d installed
    "qwen35_4b_awq": ("axteam/Qwen3.5-4B-AWQ-4bit", None, None, "ct"),
    "bac4b": ("Qwen/Qwen3-VL-4B-Instruct", "momentslab/beyond-anonymous-captions", "4b", "base"),
    # T118: model card README (Hub, momentslab/beyond-anonymous-captions): "one subfolder per size (`2b/`, `4b/`, `8b/`)" and
    # `base_id = f"Qwen/Qwen3-VL-{size.upper()}-Instruct"` with `subfolder=size` -> base Qwen3-VL-8B-Instruct, subfolder "8b".
    "bac8b": ("Qwen/Qwen3-VL-8B-Instruct", "momentslab/beyond-anonymous-captions", "8b", "base"),
}
GPU_DENSE = {"bac4b": "A10", "bac8b": "A10"}    # T118: set bac8b to "L40S" if 8B bf16 needs > 22 GiB at load (not yet measured)

TIMEOUT_S = 1500
CPU, MEM_GIB = 4, 16
RATE_A10, RATE_CPU_CORE, RATE_MEM_GIB = 0.000306, 0.0000131, 0.00000222   # docs/MODAL_COST_POLICY.md, per second
PIP_TORCH = ["torch==2.8.0", "torchvision==0.23.0"]
PIP_COMMON = ["numpy==2.2.6", "pillow==11.3.0", "opencv-python-headless==4.12.0.88", "accelerate==1.12.0",
              "transformers==5.20.2", "peft"]   # peft version unpinned: UNVERIFIED against transformers 5.20.2
PIP_CT = ["compressed-tensors>=0.15.0"]         # the AWQ checkpoint is compressed-tensors format; autoawq dropped
PIP_FLA = ["flash-linear-attention"]            # pure triton, pip wheel. UNVERIFIED with transformers 5.20.2


# ------------------------------------------------------------------ pure helpers (tested)

def window_times(probe: float, duration: float, n: int = N_FRAMES, span: float = WINDOW_S) -> list[float]:
    """n times evenly over the `span` seconds ending at `probe`, clamped to [0, duration]."""
    ts = [probe - span + span * i / (n - 1) for i in range(n)]
    return [min(max(t, 0.0), duration) for t in ts]


def probe_times(gt: dict) -> dict:
    """{"pos": middle of the target interval, "neg": a time >= NEG_GAP_S outside it or None, "neg_side": "before"|"after"|None}."""
    tg, dur = gt["target"], float(gt["duration"])
    pos = (tg["start"] + tg["end"]) / 2.0
    neg, side = None, None
    if tg["start"] - NEG_GAP_S >= WINDOW_S:                # whole window before the interval
        neg, side = tg["start"] - NEG_GAP_S, "before"
    elif tg["end"] + NEG_GAP_S <= dur:
        neg, side = tg["end"] + NEG_GAP_S, "after"
    elif tg["start"] - NEG_GAP_S >= NEG_GAP_S:             # window clamped at 0
        neg, side = tg["start"] - NEG_GAP_S, "before"
    return {"pos": pos, "neg": neg, "neg_side": side}


def _ae():
    for d in (str(pathlib.Path(__file__).resolve().parent), "/repo/scripts"):      # once each: called per box, and a growing
        if d not in sys.path:                                                      # sys.path became a PYTHONPATH too long to
            sys.path.insert(0, d)                                                  # spawn a subprocess (E2BIG, T269 J1)
    import ava_person_eval
    return ava_person_eval


def _import_modal_ava(directory: str | None = None):
    """T120: import modal_ava from `directory`. Default: the local scripts/ dir if it holds modal_ava.py, else the
    container mount /repo/scripts (the image adds the file there, and that dir is not on sys.path in the container)."""
    if directory is None:
        here = str(pathlib.Path(__file__).resolve().parent)
        directory = next((d for d in (here, "/repo/scripts") if (pathlib.Path(d) / "modal_ava.py").is_file()), here)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import modal_ava
    return modal_ava


def person_box(gt: dict, pid, t: float) -> list[float] | None:
    """GT box (clip pixels) of person `pid` at time t: linear interpolation of the 1 Hz keyframe boxes (held outside)."""
    return _ae().gt_box_at(gt, t, pid)


def other_person(gt: dict):
    return _ae().choose_other(gt)


def crop_box(box, w: int, h: int, scale: float = CROP_SCALE) -> tuple[int, int, int, int]:
    """Box grown by `scale` about its centre, clipped to the frame. Integer (x1, y1, x2, y2) with x2 > x1, y2 > y1."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * scale / 2, (box[3] - box[1]) * scale / 2
    x1, y1 = max(0, math.floor(cx - hw)), max(0, math.floor(cy - hh))
    x2, y2 = min(w, math.ceil(cx + hw)), min(h, math.ceil(cy + hh))
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def fit_long_side(w: int, h: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    """(w', h') with max(w', h') == long_side, aspect kept."""
    s = long_side / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


def question(view: str, phrase: str) -> str:
    who = "the outlined person" if view == "outline" else "the person in the centre"
    return (f"These are {N_FRAMES} frames spanning {WINDOW_S:g} seconds. Look at {who} during these frames. "
            f"Is it true that this person {phrase} in this interval?\n"
            "A: yes.\nB: no.\nC: not enough evidence.\nAnswer with one letter.")


def who_question(phrase: str) -> str:
    """BAC-style 'who' question. UNVERIFIED format: the BAC README gives no prompt text; we use identity tags P1/P2."""
    return (f"These are {N_FRAMES} frames spanning {WINDOW_S:g} seconds. Two people are marked with boxes and labelled "
            f"P1 (red) and P2 (blue). Who {phrase} in this interval?\n"
            "A: P1.\nB: P2.\nC: someone else or nobody.\nAnswer with one letter.")


def bac_names(clip_index: int) -> dict:
    """{"actor": name, "other": name}: the actor is BAC_NAMES[0] on even clip indices, else BAC_NAMES[1]."""
    a = BAC_NAMES[clip_index % 2]
    return {"actor": a, "other": BAC_NAMES[1 - clip_index % 2]}


def assign_faces(faces: list, bodies: dict) -> dict:
    """{person key: face box or None}. faces: [[x1, y1, x2, y2, ...], ...]; bodies: {key: [x1, y1, x2, y2]} (same pixel frame).
    A face is a candidate for a person when its centre is inside the body box and in its upper FACE_UPPER. Candidate pairs are
    taken largest face first; each face and each person is used at most once."""
    pairs = []
    for fi, f in enumerate(faces):
        cx, cy = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2
        for k, b in bodies.items():
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[1] + FACE_UPPER * (b[3] - b[1]):
                pairs.append(((f[2] - f[0]) * (f[3] - f[1]), fi, k))
    pairs.sort(key=lambda p: -p[0])
    out, used = {k: None for k in bodies}, set()
    for _, fi, k in pairs:
        if fi in used or out[k] is not None:
            continue
        out[k], used = list(faces[fi][:4]), used | {fi}
    return out


def bac_frame_boxes(mode: str, bodies: dict, faces: dict) -> dict:
    """Boxes drawn/listed in one frame, {name: box}. body: all bodies. face: only persons with a face (box = face).
    face_or_body: face when found, body otherwise. bodies/faces are keyed by name."""
    if mode == "body":
        return dict(bodies)
    if mode == "face":
        return {n: faces[n] for n in bodies if faces.get(n) is not None}
    if mode == "face_or_body":
        return {n: faces[n] if faces.get(n) is not None else b for n, b in bodies.items()}
    raise ValueError(f"bac box mode {mode!r}; choose from {BAC_BOX_MODES}")


def bac_boxes_string(per_frame: list[dict], w: int, h: int) -> str:
    """Per-frame box text. UNVERIFIED reconstruction: BAC's `build_multiframe_boxes_string` (grounding/generate.py) is not in
    logs/bac_ref; written from the README schema (frames in order, `name: [x1, y1, x2, y2]` pixel boxes, frame size stated).
    per_frame: [{"t": seconds, "boxes": {name: [x1, y1, x2, y2]}}]."""
    lines = [f"Image size: {w}x{h} pixels. Boxes are [x1, y1, x2, y2] in pixels."]
    for i, fr in enumerate(per_frame):
        parts = "; ".join(f"{n}: [{', '.join(str(round(v)) for v in b)}]" for n, b in fr["boxes"].items()) or "none"
        lines.append(f"Frame {i + 1}/{len(per_frame)} (t={fr['t']:.2f}s): {parts}")
    return "\n".join(lines)


def bac_prompt(template: str, boxes: str, phrase: str) -> str:
    """BAC IDENTITY_QA_PROMPT with the two placeholders replaced (not str.format: the template holds JSON braces)."""
    return template.replace("{input_boxes_string}", boxes).replace("{questions_string}", f"Q1: Who {phrase}?")


def parse_bac_answer(text: str) -> str | None:
    """One of BAC_NAMES, or None for UNIDENTIFIED / unparseable. JSON `answers[0].answer` first, else the first name found."""
    try:
        ans = str(json.loads(text[text.index("{"): text.rindex("}") + 1])["answers"][0]["answer"]).strip()
    except (ValueError, KeyError, IndexError, TypeError):
        found = [(text.find(n), n) for n in BAC_NAMES if n in text]
        return min(found)[1] if found else None
    return ans if ans in BAC_NAMES else None


def bac_choice(answer: str | None) -> str:
    """Map to the `who` letters: A = BAC_NAMES[0], B = BAC_NAMES[1], C = unidentified."""
    return "C" if answer is None else "AB"[BAC_NAMES.index(answer)]


def actor_letter(clip_index: int) -> str:
    """Letter (A = P1, B = P2) of the actor's label; alternates by clip index."""
    return "A" if clip_index % 2 == 0 else "B"


def choice_of(logits3) -> str:
    return LETTERS[max(range(3), key=lambda i: logits3[i])]


def p_yes(logits3) -> float:
    """Conditional P(A | A or B) over (A, B, C) logits when P(C) < 0.5, else 0.0 (abstain on not enough evidence)."""
    m = max(logits3)
    e = [math.exp(x - m) for x in logits3]
    tot = sum(e)
    if e[2] / tot >= 0.5:
        return 0.0
    ab = e[0] + e[1]
    return (e[0] / ab) if ab > 0 else 0.0


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 100]."""
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))]


def auc(pos: list[float], neg: list[float]) -> float | None:
    """P(pos score > neg score) with ties = 0.5 (Mann-Whitney)."""
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def _rate(xs: list[float], thr: float) -> float | None:
    return sum(x >= thr for x in xs) / len(xs) if xs else None


def _by_clip(rows: list[dict], person: str, time: str) -> dict:
    return {r["clip"]: r["p_yes"] for r in rows if r["person"] == person and r["time"] == time}


def summarize(rows: list[dict], thr: float = THRESHOLD, warmup: int = WARMUP_CALLS) -> dict:
    """rows: {clip, time, person, view, p_yes, seconds} in call order. Per view: hit = actor@pos yes rate, wrong = other@pos yes
    rate, false = actor@neg yes rate, pair_right = clips with p(actor,pos) > p(other,pos), auc actor@pos vs other@pos."""
    out: dict = {"views": {}}
    for wv in WHO_VIEWS:
        out[wv] = summarize_who([r for r in rows if r["view"] == wv])
    for view in sorted({r["view"] for r in rows} - set(WHO_VIEWS)):
        rv = [r for r in rows if r["view"] == view]

        a_pos, o_pos, a_neg = (_by_clip(rv, "actor", "pos"), _by_clip(rv, "other", "pos"), _by_clip(rv, "actor", "neg"))
        pairs = [c for c in a_pos if c in o_pos]
        out["views"][view] = {
            "n_actor_pos": len(a_pos), "n_other_pos": len(o_pos), "n_actor_neg": len(a_neg),
            "hit": _rate(list(a_pos.values()), thr), "wrong_person": _rate(list(o_pos.values()), thr),
            "false_alarm": _rate(list(a_neg.values()), thr),
            "pairs": len(pairs), "pair_right": sum(a_pos[c] > o_pos[c] for c in pairs),
            "auc_actor_vs_other": auc([a_pos[c] for c in pairs], [o_pos[c] for c in pairs])}
    out["face_share"] = face_share(rows)
    warm = [r["seconds"] for r in rows[warmup:]]
    out["timing"] = {"calls": len(rows), "warm_calls": len(warm), "p50_s": percentile(warm, 50), "p95_s": percentile(warm, 95)}
    return out


def bac_modes(key: str, sel: str = "all") -> tuple[str, ...]:
    """Box modes run for a model. sel "all": all three for BAC-4B, body only for the others; else (--bac-boxes) that one mode
    for BAC-4B and still body only for the others."""
    if key != "bac4b":
        return ("body",)
    if sel != "all" and sel not in BAC_BOX_MODES:
        raise ValueError(f"--bac-boxes {sel!r}; choose from all, {', '.join(BAC_BOX_MODES)}")
    return BAC_BOX_MODES if sel == "all" else (sel,)


def wanted_kinds(argv: list[str]) -> set[str]:
    """Image kinds to register, from `--models a,b` / `--models=a,b` in argv; all kinds when absent (e.g. inside the container)."""
    if any(a.endswith("::dense_main") for a in argv):      # T116: its own image; the per-model images are not built
        return set()
    val = None
    for i, a in enumerate(argv):
        if a == "--models" and i + 1 < len(argv):
            val = argv[i + 1]
        elif a.startswith("--models="):
            val = a.split("=", 1)[1]
    if val is None:
        return {m[3] for m in MODELS.values()}
    return {MODELS[m][3] for m in val.split(",") if m in MODELS}


def face_share(rows: list[dict]) -> dict:
    """Share of (frame, person) slots with a detected face, overall and per clip; from rows carrying n_face/slots (any one
    face-using view, so each probe is counted once)."""
    rs = [r for r in rows if r["view"] == BAC_MODE_VIEW["face"]]
    per: dict = {}
    for r in rs:
        a = per.setdefault(r["clip"], [0, 0])
        a[0] += r["n_face"]
        a[1] += r["slots"]
    tot = sum(v[1] for v in per.values())
    return {"overall": sum(v[0] for v in per.values()) / tot if tot else None,
            "per_clip": {c: v[0] / v[1] for c, v in per.items() if v[1]}}


def summarize_who(rows: list[dict]) -> dict:
    """rows with view 'who': {time, choice, actor_letter}. pos: right = actor's letter, wrong = other letter, none = C.
    neg: false_alert = any P1/P2 choice."""
    pos = [r for r in rows if r["time"] == "pos"]
    neg = [r for r in rows if r["time"] == "neg"]
    n = len(pos)
    right = sum(r["choice"] == r["actor_letter"] for r in pos)
    none = sum(r["choice"] == "C" for r in pos)
    return {"n_pos": n, "n_neg": len(neg), "right": right / n if n else None, "wrong_person": (n - right - none) / n if n else None,
            "none": none / n if n else None,
            "false_alert": sum(r["choice"] != "C" for r in neg) / len(neg) if neg else None}


def calls_per_model(n_clips: int) -> tuple[int, int]:
    """(upper bound, lower bound): per clip and probe time 4 single-person calls + `who` + `who_bac` (generates
    up to 40 tokens); lower bound has no neg probe."""
    return n_clips * 12, n_clips * 6


def worst_case_usd(timeout_s: int = TIMEOUT_S) -> float:
    return timeout_s * (RATE_A10 + CPU * RATE_CPU_CORE + MEM_GIB * RATE_MEM_GIB)


# ------------------------------------------------------------------ T116: dense per-person scoring (pure helpers, tested)

DENSE_DIR = f"{V}/runs/attrib_dense"
DENSE_START_S = 4.0            # first tick: a full live window fits
DENSE_MAX_PEOPLE = 4
DENSE_FLUSH_CLIPS = 20
DENSE_VIEWS = ("crop", "outline")
DENSE_MODELS = ("bac4b", "bac8b")
CEILING_P = 0.8                # M91 ceiling table: best target tick p_yes >= this
DENSE_TIMEOUT_S = 3600
DENSE_ASSUMED_DURATION_S = 12.0  # `dense-plan` only: the plan holds no clip duration (the clip JSON has it)
OVERLAP_MIN_S = 1.0            # "target during": at least this much of [t - 4, t] lies inside the target interval


def live_times(t: float) -> list[float]:
    """The 8 frame times of the live attribution call ending at t (`confirm.attrib_times`, without the src/ import)."""
    return [t - WINDOW_S + WINDOW_S * i / (N_FRAMES - 1) for i in range(N_FRAMES)]


def tick_times(duration: float, tick_s: float = 2.0, start: float = DENSE_START_S) -> list[float]:
    """start, start + tick_s, ... <= duration."""
    if tick_s <= 0:
        raise ValueError("tick_s must be > 0")
    n = math.floor((duration - start) / tick_s + 1e-9) + 1 if duration >= start else 0
    return [start + i * tick_s for i in range(n)]


def overlap_s(t: float, start: float, end: float, span: float = WINDOW_S) -> float:
    """Seconds of [t - span, t] inside [start, end]."""
    return max(0.0, min(t, end) - max(t - span, start))


def parse_crops(spec: str) -> list[float]:
    out = [float(x) for x in spec.split(",") if x.strip()]
    if not out or any(c < 1.0 for c in out):
        raise ValueError(f"crops {spec!r}: need comma-separated scales >= 1")
    return out


def parse_views(spec: str) -> list[str]:
    out = [x.strip() for x in spec.split(",") if x.strip()]
    if not out or any(v not in DENSE_VIEWS for v in out) or len(set(out)) != len(out):
        raise ValueError(f"views {spec!r}: need a comma list of {', '.join(DENSE_VIEWS)}")
    return out


def dense_key(r: dict) -> tuple:
    """Resume key of a row: (clip, model, view). Rows written before T118 are bac4b / crop."""
    return r["clip"], r.get("model", "bac4b"), r.get("view", "crop")


def dense_people(gt: dict, cap: int = DENSE_MAX_PEOPLE) -> list:
    """Labelled person ids of a clip: the target first, then the others in id order, at most `cap`."""
    ids = {p["id"] for kf in gt["keyframes"] for p in kf["persons"]} - {gt["target"]["person"]}
    return ([gt["target"]["person"]] + sorted(ids, key=str))[:cap]


def dense_row(clip: str, gt: dict, film: str, pid, n_people: int, t: float, scale: float | None, logits3, boxes: list, w: int,
              h: int, forward_s: float, view: str = "crop", model: str = "bac4b", phrase: str | None = None,
              phrase_map: str = "") -> dict:
    """One output row. boxes: the person's GT box per frame (None where absent). scale is None for the outline view.
    phrase: the phrase asked (default the clip's own); phrase_map: file name of the T119 override map or ""."""
    tg = gt["target"]
    have = [b for b in boxes if b is not None]
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in have) / (len(have) * w * h) if have else 0.0
    return {"clip": clip, "film": film, "person": pid, "is_target": pid == tg["person"], "t": t, "target_t0": tg["start"],
            "target_t1": tg["end"], "overlap_s": overlap_s(t, tg["start"], tg["end"]), "p_yes": p_yes(logits3),
            "logit_a": logits3[0], "logit_b": logits3[1], "logit_c": logits3[2], "crop_scale": scale, "box_area_frac": area,
            "box_frames": len(have), "n_people": n_people, "action": tg["action"], "phrase": tg["phrase"] if phrase is None else phrase,
            "forward_s": round(forward_s, 3), "view": view, "model": model, "phrase_map": phrase_map}


def _group_name(model: str, view: str, scale) -> str:
    return f"{model}/{view}/{'none' if scale is None else format(scale, 'g')}"


def dense_summary(rows: list[dict]) -> dict:
    """Per (model, view, crop_scale) group: AUC of p_yes (target rows with overlap_s >= OVERLAP_MIN_S vs every other row), counts, and
    the M91 ceiling table: per action, the clips whose best target tick (is_target, overlap_s >= OVERLAP_MIN_S) has p_yes >= CEILING_P.
    A clip with target rows but no such tick counts as a miss."""
    out: dict = {"overlap_min_s": OVERLAP_MIN_S, "ceiling_p": CEILING_P, "rows": len(rows), "clips": len({r["clip"] for r in rows}),
                 "groups": {}}
    keys = {(r.get("model", "bac4b"), r.get("view", "crop"), r["crop_scale"]) for r in rows}
    for model, view, sc in sorted(keys, key=lambda k: (k[0], k[1], -1.0 if k[2] is None else k[2])):
        rs = [r for r in rows if (r.get("model", "bac4b"), r.get("view", "crop"), r["crop_scale"]) == (model, view, sc)]
        during = [r["is_target"] and r["overlap_s"] >= OVERLAP_MIN_S for r in rs]
        pos = [r["p_yes"] for r, d in zip(rs, during, strict=True) if d]
        neg = [r["p_yes"] for r, d in zip(rs, during, strict=True) if not d]
        best: dict = {}
        for r, d in zip(rs, during, strict=True):
            if r["is_target"]:
                c = best.setdefault(r["clip"], [r.get("action"), -1.0])
                if d:
                    c[1] = max(c[1], r["p_yes"])
        ceiling: dict = {}
        for action, p in best.values():
            e = ceiling.setdefault(action, {"clips": 0, "hit": 0})
            e["clips"] += 1
            e["hit"] += p >= CEILING_P
        out["groups"][_group_name(model, view, sc)] = {
            "model": model, "view": view, "crop_scale": sc, "rows": len(rs), "n_pos": len(pos), "n_neg": len(neg),
            "n_target_rows": sum(r["is_target"] for r in rs), "auc": auc(pos, neg), "ceiling": dict(sorted(ceiling.items(), key=str))}
    return out


def read_rows(path) -> list[dict]:
    """Rows already on disk (a torn last line from a crash is dropped)."""
    p = pathlib.Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            break
    return rows


def append_rows(path, rows: list[dict]) -> None:
    """Append whole rows and fsync: a crash loses at most the batch in flight."""
    with open(path, "a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
        fh.flush()
        os.fsync(fh.fileno())


def dense_calls(n_clips: int, n_people: int = DENSE_MAX_PEOPLE, duration: float = DENSE_ASSUMED_DURATION_S, tick_s: float = 2.0,
                n_crops: int = 2) -> int:
    """Upper bound of prefill calls: clips x people x ticks x crops."""
    return n_clips * n_people * len(tick_times(duration, tick_s)) * n_crops


def dense_worst_case_usd(timeout_s: int = DENSE_TIMEOUT_S) -> float:
    return worst_case_usd(timeout_s)


def _dense_plan(plan_path: str, crops: str, tick_s: float, limit: int = 0, views: str = "crop") -> None:
    segs = json.loads(pathlib.Path(plan_path).read_text())["segments"]
    segs = segs[:limit] if limit else segs
    vs = parse_views(views)
    nc = len(parse_crops(crops)) * ("crop" in vs) + ("outline" in vs)
    calls = sum(dense_calls(1, tick_s=tick_s, n_crops=nc) for _ in segs)
    print(f"dense: {len(segs)} clips, views {views}, crops {crops}, tick {tick_s:g}s: <= {calls} prefill calls (clip duration assumed "
          f"{DENSE_ASSUMED_DURATION_S:g}s, {DENSE_MAX_PEOPLE} people per clip); timeout {DENSE_TIMEOUT_S}s; worst case "
          f"${dense_worst_case_usd():.2f} (A10 + {CPU} CPU + {MEM_GIB} GiB). Same --stamp again resumes.")


def _plan(models: list[str], plan_path: str, limit: int = 0) -> None:
    n = len(json.loads(pathlib.Path(plan_path).read_text())["segments"])
    n = min(n, limit) if limit else n
    hi, lo = calls_per_model(n)
    per = worst_case_usd()
    for m in models:
        print(f"{m}: {MODELS[m][0]} ({MODELS[m][3]} image): {lo}..{hi} prefill calls over {n} clips; timeout {TIMEOUT_S}s; worst case ${per:.2f}")
    print(f"total worst case ${per * len(models):.2f} (A10 + {CPU} CPU + {MEM_GIB} GiB; weights cached on Volume {HF_VOLUME})")


# ------------------------------------------------------------------ container part (imports inside functions)

def _frames(mp4: str):
    import cv2
    cap, out = cv2.VideoCapture(mp4), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    cap.release()
    return out, fps


def _view_images(frames, fps, gt, pid, probe, view):
    import cv2
    from PIL import Image
    imgs = []
    for t in window_times(probe, float(gt["duration"])):
        fr = frames[min(len(frames) - 1, max(0, round(t * fps)))]
        h, w = fr.shape[:2]
        box = person_box(gt, pid, t)
        if view == "crop":
            x1, y1, x2, y2 = crop_box(box, w, h)
            fr = fr[y1:y2, x1:x2]
        else:
            fr = fr.copy()
        nw, nh = fit_long_side(fr.shape[1], fr.shape[0])
        sc = nw / fr.shape[1]
        fr = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        if view == "outline" and box is not None:
            b = [round(v * sc) for v in box]
            cv2.rectangle(fr, (b[0], b[1]), (b[2], b[3]), OUTLINE_RGB, OUTLINE_PX)
        imgs.append(Image.fromarray(fr))
    return imgs


def who_images(frames, fps, gt, ids: dict, probe):
    """Full frames (long side 448), both people outlined and labelled; ids = {"P1": pid, "P2": pid}."""
    import cv2
    from PIL import Image
    imgs = []
    for t in window_times(probe, float(gt["duration"])):
        fr = frames[min(len(frames) - 1, max(0, round(t * fps)))]
        nw, nh = fit_long_side(fr.shape[1], fr.shape[0])
        sc = nw / fr.shape[1]
        fr = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        for tag, pid in ids.items():
            b = [round(v * sc) for v in person_box(gt, pid, t)]
            cv2.rectangle(fr, (b[0], b[1]), (b[2], b[3]), WHO_RGB[tag], OUTLINE_PX)
            cv2.putText(fr, tag, (b[0] + 3, max(16, b[1] + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHO_RGB[tag], 2)
        imgs.append(Image.fromarray(fr))
    return imgs


def _scale_boxes(d: dict, sc: float) -> dict:
    return {n: [round(v * sc) for v in b] for n, b in d.items() if b is not None}


def make_face_detector():
    """OpenCV YuNet on CPU (model file baked into the image at YUNET_PATH)."""
    import cv2
    return cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), FACE_SCORE, 0.3, 5000)


def detect_faces(detector, frame_rgb) -> list[list[float]]:
    """[[x1, y1, x2, y2, score], ...] in frame pixels, score >= FACE_SCORE."""
    import cv2
    h, w = frame_rgb.shape[:2]
    detector.setInputSize((w, h))
    _, res = detector.detect(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    if res is None:
        return []
    return [[float(r[0]), float(r[1]), float(r[0] + r[2]), float(r[1] + r[3]), float(r[14])] for r in res if r[14] >= FACE_SCORE]


def bac_images(frames, fps, gt, names: dict, ids: dict, probe, mode: str = "body", detector=None, face_cache=None):
    """BAC-style annotation (bac_annotate.create_annotated_image): box in the person's colour, filled label with the name in
    white. Full frames, long side 448. `mode` (BAC_BOX_MODES) picks body / face / face-or-body boxes; faces come from YuNet
    (`detector`, `face_cache` memoises per frame index) and are assigned to the GT body boxes by assign_faces. The label sits at
    the box top-left inside (their first candidate position; their overlap search is not copied).
    Returns (images, per_frame, (w, h)) for bac_boxes_string; per_frame[i]["n_face"] = people with a face in frame i.
    names: {"actor": name, "other": name}; ids: {"actor": pid, "other": pid}."""
    import cv2
    from PIL import Image
    imgs, per = [], []
    face_cache = {} if face_cache is None else face_cache
    for t in window_times(probe, float(gt["duration"])):
        fi =min(len(frames) - 1, max(0, round(t * fps)))
        fr = frames[fi]
        bodies = {names[k]: person_box(gt, ids[k], t) for k in ("actor", "other")}
        faces = {n: None for n in bodies}
        if mode != "body":
            if fi not in face_cache:
                face_cache[fi] = detect_faces(detector, fr)
            faces = assign_faces(face_cache[fi], bodies)
        n_face = sum(f is not None for f in faces.values())
        nw, nh = fit_long_side(fr.shape[1], fr.shape[0])
        sc = nw / fr.shape[1]
        fr = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        scale, thick = max(0.6, min(2.0, nw / 1000.0)), max(2, int(nw / 500.0))
        boxes = {}
        shown = bac_frame_boxes(mode, _scale_boxes(bodies, sc), _scale_boxes(faces, sc))
        for name, b in shown.items():
            boxes[name] = b
            col = BAC_RGB[BAC_NAMES.index(name)]
            cv2.rectangle(fr, (b[0], b[1]), (b[2], b[3]), col, thick)
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            tx, ty = max(2, min(b[0] + 5, nw - tw - 2)), max(th + 2, min(b[1] + th + 5, nh - 2))
            cv2.rectangle(fr, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), col, -1)
            cv2.putText(fr, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
        imgs.append(Image.fromarray(fr))
        per.append({"t": t, "n_face": n_face, "boxes": dict(sorted(boxes.items(), key=lambda kv: BAC_NAMES.index(kv[0])))})
    return imgs, per, (nw, nh)


def _load(key: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    repo, adapter, sub, kind = MODELS[key]
    t0 = time.time()
    kw = {"device_map": "cuda"} if kind == "ct" else {"dtype": torch.bfloat16, "device_map": "cuda"}
    model = AutoModelForImageTextToText.from_pretrained(repo, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, subfolder=sub)
    model.eval()
    proc = AutoProcessor.from_pretrained(repo)
    ids = []
    for letter in LETTERS:
        enc = proc.tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"answer letter {letter!r} is {len(enc)} tokens for {repo}: {enc}")
        ids.append(enc[0])
    return model, proc, ids, round(time.time() - t0, 1)


def _logits3(model, proc, ids, imgs, text) -> list[float]:
    import torch
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
    chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    inputs = proc(text=[chat], images=imgs, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**inputs, logits_to_keep=1).logits[0, -1].float()
    return [float(logits[i]) for i in ids]


def _bac_template() -> str:
    """BAC's IDENTITY_QA_PROMPT, unchanged, from the copy shipped to the container (logs/bac_ref/bac_prompts.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("bac_prompts", "/repo/bac_prompts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.IDENTITY_QA_PROMPT


def _generate(model, proc, imgs, text, max_new: int = BAC_MAX_NEW) -> str:
    import torch
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
    chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    inputs = proc(text=[chat], images=imgs, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return proc.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run_model(key: str, clip_names: list[str], stamp: str, bac_boxes: str = "all") -> dict:
    """One model over the dev clips. Writes <RUNS_DIR>/<stamp>/<key>.jsonl and <key>.summary.json; returns the summary."""
    import torch
    out_dir = pathlib.Path(RUNS_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    model, proc, ids, load_s = _load(key)
    bac_template = _bac_template()
    modes = bac_modes(key, bac_boxes)
    detector = make_face_detector() if any(m != "body" for m in modes) else None
    torch.cuda.reset_peak_memory_stats()
    rows: list[dict] = []
    with open(out_dir / f"{key}.jsonl", "w") as fh:
        for ci, name in enumerate(clip_names):
            gt = json.loads(pathlib.Path(f"{CLIPS_DIR}/{name}.json").read_text())
            frames, fps = _frames(f"{CLIPS_DIR}/{name}.mp4")
            face_cache: dict = {}
            probes, other = probe_times(gt), other_person(gt)
            people = {"actor": gt["target"]["person"]}
            if other is not None:
                people["other"] = other
            for tkind in ("pos", "neg"):
                if probes[tkind] is None:
                    continue
                for pkind, pid in people.items():
                    for view in VIEWS:
                        t0 = time.time()
                        imgs = _view_images(frames, fps, gt, pid, probes[tkind], view)
                        p = p_yes(_logits3(model, proc, ids, imgs, question(view, gt["target"]["phrase"])))
                        torch.cuda.synchronize()
                        row = {"clip": name, "time": tkind, "person": pkind, "view": view, "p_yes": p,
                               "seconds": round(time.time() - t0, 3)}
                        rows.append(row)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                if other is None:
                    continue
                t0 = time.time()
                al = actor_letter(ci)
                tags = {"P1": people["actor"] if al == "A" else other, "P2": other if al == "A" else people["actor"]}
                lg = _logits3(model, proc, ids, who_images(frames, fps, gt, tags, probes[tkind]), who_question(gt["target"]["phrase"]))
                torch.cuda.synchronize()
                row = {"clip": name, "time": tkind, "person": "both", "view": WHO_VIEW, "choice": choice_of(lg),
                       "actor_letter": al, "logits": lg, "p_yes": None, "seconds": round(time.time() - t0, 3)}
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                bn = bac_names(ci)
                for mode in modes:
                    t0 = time.time()
                    imgs, per, (bw, bh) = bac_images(frames, fps, gt, bn, {"actor": people["actor"], "other": other}, probes[tkind],
                                                     mode, detector, face_cache)
                    prompt = bac_prompt(bac_template, bac_boxes_string(per, bw, bh), gt["target"]["phrase"])
                    text = _generate(model, proc, imgs, prompt)
                    torch.cuda.synchronize()
                    ans = parse_bac_answer(text)
                    row = {"clip": name, "time": tkind, "person": "both", "view": BAC_MODE_VIEW[mode], "choice": bac_choice(ans),
                           "actor_letter": "AB"[BAC_NAMES.index(bn["actor"])], "answer": ans, "raw": text, "p_yes": None,
                           "n_face": sum(p["n_face"] for p in per), "slots": 2 * len(per), "boxes": bac_boxes_string(per, bw, bh),
                           "seconds": round(time.time() - t0, 3)}
                    rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
    summ = summarize(rows)
    summ.update(model=key, hf_id=MODELS[key][0], load_s=load_s, clips=len(clip_names),
                peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                note="seconds per row include frame decode + resize + prefill")
    (out_dir / f"{key}.summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def _resize_to_image(fr):
    import cv2
    from PIL import Image
    nw, nh = fit_long_side(fr.shape[1], fr.shape[0])
    return Image.fromarray(cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA))


def run_dense(plan_volume: str, stamp: str, crops: str = "1.6,2.2", tick_s: float = 2.0, limit: int = 0, commit=lambda: None,
              views: str = "crop", model_key: str = "bac4b", phrase_map: str = "", phrase_map_name: str = "") -> dict:
    """One BAC model loaded once. T119: phrase_map = JSON text of a phrase map; when given the question uses
    `modal_ava.phrase_for(gt["target"]["action"], map)` (target.action is the AVA label-map name) instead of target.phrase. Rows to <DENSE_DIR>/<stamp>/rows.jsonl every DENSE_FLUSH_CLIPS clips (a clip is skipped for the
    views whose (clip, model, view) rows are there), summary.json over all rows. Scoring = the live path (`BacAttrib`):
    `question(view, phrase)`, logits of A/B/C, softmax[A]. View `crop`: one row per crop scale; `outline`: `_view_images`."""
    import torch
    scales = parse_crops(crops)
    vs = parse_views(views)
    if model_key not in DENSE_MODELS:
        raise ValueError(f"model {model_key!r}: choose from {', '.join(DENSE_MODELS)}")
    pmap = json.loads(phrase_map) if phrase_map else None
    if pmap is not None:
        modal_ava = _import_modal_ava()
    out_dir = pathlib.Path(DENSE_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    rows = read_rows(rows_path)
    done = {dense_key(r) for r in rows}
    print("gpu", torch.cuda.get_device_name(0), "keys already done:", len(done), flush=True)
    model, proc, ids, load_s = _load(model_key)
    torch.cuda.reset_peak_memory_stats()
    pending: list[dict] = []
    for ci, seg in enumerate(segs):
        name = f"{seg['film']}_{seg['t0']}"
        todo = [v for v in vs if (name, model_key, v) not in done]
        if todo:
            gt = json.loads(pathlib.Path(f"{CLIPS_DIR}/{name}.json").read_text())
            frames, fps = _frames(f"{CLIPS_DIR}/{name}.mp4")
            h, w = frames[0].shape[:2]
            people = dense_people(gt)
            phrase = gt["target"]["phrase"] if pmap is None else modal_ava.phrase_for(gt["target"]["action"], pmap)
            jobs =[("crop", sc) for sc in scales] if "crop" in todo else []
            jobs += [("outline", None)] if "outline" in todo else []
            for t in tick_times(float(gt["duration"]), tick_s):
                times = [min(max(x, 0.0), float(gt["duration"])) for x in live_times(t)]
                for pid in people:
                    boxes = [person_box(gt, pid, x) for x in times]
                    for view, sc in jobs:
                        t0 = time.time()
                        if view == "outline":
                            imgs = _view_images(frames, fps, gt, pid, t, "outline")
                        else:
                            imgs = []
                            for x, box in zip(times, boxes, strict=True):
                                fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
                                if box is not None:
                                    x1, y1, x2, y2 = crop_box(box, w, h, sc)
                                    fr = fr[y1:y2, x1:x2]
                                imgs.append(_resize_to_image(fr))
                        lg = _logits3(model, proc, ids, imgs, question(view, phrase))
                        torch.cuda.synchronize()
                        pending.append(dense_row(name, gt, seg["film"], pid, len(people), t, sc, lg, boxes, w, h, time.time() - t0,
                                                 view, model_key, phrase, phrase_map_name))
            done.update((name, model_key, v) for v in todo)
        if (ci + 1) % DENSE_FLUSH_CLIPS == 0 or ci == len(segs) - 1:
            append_rows(rows_path, pending)
            rows, pending = rows + pending, []
            commit()
            print(f"[dense] {ci + 1}/{len(segs)} clips, {len(rows)} rows", flush=True)
    if pending:
        append_rows(rows_path, pending)
        rows += pending
    summ = dense_summary(rows)
    summ.update(model=model_key, views=vs, load_s=load_s, tick_s=tick_s,
                peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: LV_MODAL_GPU_OK=1 is not set on the local side")


if modal is not None:
    app = modal.App("lv-attrib")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    hf_vol = modal.Volume.from_name(HF_VOLUME, create_if_missing=True)
    _env = {"HF_HOME": HF, "HF_HUB_CACHE": f"{HF}/hub", "TOKENIZERS_PARALLELISM": "false"}

    _FILES = (("logs/bac_ref/bac_prompts.py", "/repo/bac_prompts.py"), ("scripts/modal_ava.py", "/repo/scripts/modal_ava.py"),
              ("scripts/ava_person_eval.py", "/repo/scripts/ava_person_eval.py"),
              ("scripts/focus_id_eval.py", "/repo/scripts/focus_id_eval.py"), ("scripts/_path.py", "/repo/scripts/_path.py"))
    _GET_YUNET = f"python -c \"import urllib.request as u; u.urlretrieve('{YUNET_URL}', '{YUNET_PATH}')\""

    def _image(extra, wheel=""):
        img = (modal.Image.debian_slim(python_version="3.12")
               .pip_install(*PIP_TORCH, index_url="https://download.pytorch.org/whl/cu128")
               .pip_install(*PIP_COMMON, *extra))
        if wheel:                                    # prebuilt wheel only; never a source build
            img = img.pip_install(wheel)
        img = img.run_commands("mkdir -p /models", _GET_YUNET).env(_env)
        for src, dst in _FILES:
            img = img.add_local_file(str(ROOT / src), dst)
        return img

    _kw = {"gpu": "A10", "volumes": {V: vol, HF: hf_vol}, "secrets": [modal.Secret.from_name("lv-hf")], "cpu": CPU,
           "memory": MEM_GIB * 1024, "timeout": TIMEOUT_S, "retries": 0}
    _kinds = wanted_kinds(sys.argv)     # only these images are built, so a bad image cannot stop another model's run

    def _attrib_body(key, clip_names, stamp, bac_boxes):
        r = run_model(key, clip_names, stamp, bac_boxes)
        vol.commit()
        hf_vol.commit()
        return r

    _FN = {}
    if "base" in _kinds:
        @app.function(image=_image([]), **_kw)
        def attrib(key: str, clip_names: list[str], stamp: str, bac_boxes: str = "all") -> dict:
            return _attrib_body(key, clip_names, stamp, bac_boxes)
        _FN["base"] = attrib
    if "ct" in _kinds:
        @app.function(image=_image(PIP_CT + PIP_FLA), **_kw)
        def attrib_ct(key: str, clip_names: list[str], stamp: str, bac_boxes: str = "all") -> dict:
            return _attrib_body(key, clip_names, stamp, bac_boxes)
        _FN["ct"] = attrib_ct
    if "fast" in _kinds:
        @app.function(image=_image(PIP_FLA, CAUSAL_CONV1D_WHEEL), **_kw)
        def attrib_fast(key: str, clip_names: list[str], stamp: str, bac_boxes: str = "all") -> dict:
            return _attrib_body(key, clip_names, stamp, bac_boxes)
        _FN["fast"] = attrib_fast

    def _dense_body(plan_volume, stamp, crops, tick_s, limit, views, model_key, phrase_map, phrase_map_name):
        def commit():
            vol.commit()
            hf_vol.commit()
        return run_dense(plan_volume, stamp, crops, tick_s, limit, commit, views, model_key, phrase_map, phrase_map_name)

    @app.function(image=_image([]), **{**_kw, "timeout": DENSE_TIMEOUT_S, "gpu": GPU_DENSE["bac4b"]})
    def dense(plan_volume: str, stamp: str, crops: str, tick_s: float, limit: int, views: str, phrase_map: str = "",
              phrase_map_name: str = "") -> dict:
        return _dense_body(plan_volume, stamp, crops, tick_s, limit, views, "bac4b", phrase_map, phrase_map_name)

    @app.function(image=_image([]), **{**_kw, "timeout": DENSE_TIMEOUT_S, "gpu": GPU_DENSE["bac8b"]})
    def dense8(plan_volume: str, stamp: str, crops: str, tick_s: float, limit: int, views: str, phrase_map: str = "",
               phrase_map_name: str = "") -> dict:
        return _dense_body(plan_volume, stamp, crops, tick_s, limit, views, "bac8b", phrase_map, phrase_map_name)

    @app.local_entrypoint()
    def dense_main(plan_volume: str, stamp: str = "", crops: str = "1.6,2.2", tick_s: float = 2.0, limit: int = 0,
                   views: str = "crop", model: str = "bac4b", phrase_map: str = ""):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        parse_crops(crops)
        parse_views(views)
        if model not in DENSE_MODELS:
            raise SystemExit(f"unknown model {model!r}; choose from {', '.join(DENSE_MODELS)}")
        tick_times(12.0, tick_s)
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        fn = dense8 if model == "bac8b" else dense
        pm_text = pathlib.Path(phrase_map).read_text() if phrase_map else ""     # read on the laptop, sent as text
        if pm_text:
            json.loads(pm_text)
        pm_name = pathlib.Path(phrase_map).name if phrase_map else ""
        print(json.dumps(fn.remote(plan_volume, stamp, crops, tick_s, limit, views, pm_text, pm_name), indent=1))
        print(f"rows on Volume {VOLUME}: /runs/attrib_dense/{stamp}/")

    @app.local_entrypoint()
    def main(models: str, plan: str = "logs/ava/plan_dev.json", stamp: str = "", limit: int = 0, bac_boxes: str = "all"):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        keys = [m for m in models.split(",") if m]
        bad = [m for m in keys if m not in MODELS]
        if bad:
            raise SystemExit(f"unknown models {bad}; choose from {sorted(MODELS)}")
        if bac_boxes != "all" and bac_boxes not in BAC_BOX_MODES:
            raise SystemExit(f"--bac-boxes {bac_boxes!r}; choose from all, {', '.join(BAC_BOX_MODES)}")
        segs = json.loads(pathlib.Path(plan).read_text())["segments"]
        names = [f"{s['film']}_{s['t0']}" for s in segs][: limit or None]
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        calls = [(k, _FN[MODELS[k][3]].spawn(k, names, stamp, bac_boxes)) for k in keys]
        for k, c in calls:
            try:
                print(k, json.dumps(c.get(), indent=1))
            except Exception as e:  # noqa: BLE001  one model failing must not hide the others
                print(k, "FAILED", repr(e))
        print(f"rows on Volume {VOLUME}: /runs/attrib/{stamp}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "dense-plan"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--crops", default="1.6,2.2")
    ap.add_argument("--views", default="crop")
    ap.add_argument("--tick-s", type=float, default=2.0)
    ap.add_argument("--plan", default="logs/ava/plan_dev.json")
    ap.add_argument("--limit", type=int, default=0, help="first N clips (0 = all)")
    a = ap.parse_args()
    if a.cmd == "dense-plan":
        _dense_plan(a.plan, a.crops, a.tick_s, a.limit, a.views)
    else:
        _plan([m for m in a.models.split(",") if m], a.plan, a.limit)
