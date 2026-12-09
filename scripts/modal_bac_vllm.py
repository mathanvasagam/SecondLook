"""T131: BAC-4B per-person check on vLLM (optimised runtime): parity with the PyTorch dense run, and latency. Modal L40S (A10 before T269).

    python-ml scripts/modal_bac_vllm.py compare logs/t119/v2_dev/rows.jsonl logs/<vllm run>/rows.jsonl     (local)
    T170: LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::marks_main --stamp <parity stamp> [--limit N]  (L40S, env LV_EVAL_GPU)
          python-ml scripts/modal_bac_vllm.py score <rows.jsonl> [<dev plan>] [--thresholds m=0.8,...]       (CPU, local)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::merge_main                                      (CPU: merge adapter into base)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::parity_main --plan-volume /ava/plans/dev.json --stamp v1 [--quant fp8|fp8_ckpt]
    LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::bench_main [--quant fp8|fp8_ckpt]          (T269: both on the L40S)
    T269 J1: modal run scripts/modal_bac_vllm.py::quantize_fp8              (CPU: FP8_DYNAMIC copy /models/bac4b_merged_fp8)
             LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::j1_main [--dry-run]   (BF16, online FP8, checkpoint FP8; L40S)
             python-ml scripts/replay_scores.py --rows <rows.jsonl> --summary <summary.json>     (CPU: matched-FP table + J1 rule)
    modal volume get lv-bench /runs/attrib_dense/v1 logs/t131/v1                                           (rows.jsonl + summary.json)
    T233 A1: LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::batch_parity_main --plan-volume /ava/plans/dev.json   (L40S)
    T233 A2: LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::lora_main --plan-volume /ava/plans/dev.json           (L40S)
             (either with --dry-run: what would run, nothing started; A2's also prints the adapter check from the hub card)
    T287: LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::t287_objx_main --stamp <objects_main stamp> [--dry-run]   (L40S)
          LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::check --gpu     (CPU check, then the objx engine on the L40S + 1 call)
    T285 who arms (BAC in its intended use: full frames, face boxes P1..Pn, "Who ...?"):
             python-ml scripts/modal_bac_vllm.py who-face-plan logs/t285/face_plan.json        (CPU: the live face detector on the dev frames)
             python-ml scripts/modal_bac_vllm.py who-dry logs/t285/dry                         (CPU: one rendered prompt + annotated PNGs)
             LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::who_main [--arms who4_face,...] [--dry-run]   (one L40S)
             python-ml scripts/modal_bac_vllm.py who-score <rows.jsonl> [--control <bac4b_v2 rows>] [--out report.json]   (CPU)
             modal run scripts/modal_bac_vllm.py::check                                         (imports of the vLLM image; `check ok`)
    T294 judge input fidelity (ctl448 / src_448 / src_noup; docs/INPUT_FIDELITY_T294.md):
             python-ml scripts/modal_bac_vllm.py t294-dry cache/t294/dry_crops.json          (CPU: crop sizes on 3 dev clips)
             LV_MODAL_GPU_OK=1 modal run scripts/modal_bac_vllm.py::t294_main [--plan dev|calib4] [--arms ...] [--dry-run]   (one L40S)
             python-ml scripts/modal_bac_vllm.py t294-score <rows.jsonl> [more rows.jsonl] --out <report.json>   (CPU)

The score is the one of `modal_attrib.run_dense`: one prefill, logits of the letters A/B/C, p_yes = softmax over the three. Here the
logits come from vLLM's `logprobs` of the single generated token (softmax is shift invariant, so log-probabilities give the same p_yes).
Frames are passed as 8 separate images (`{"type": "image"}` x 8 in the chat template, like `modal_attrib._logits3`) by default.
T133 arms (fewer visual tokens): --frames 4 (every second of the 8 frames), --as-video (the frames as ONE video item: Qwen3-VL merges
two consecutive frames into one temporal patch), --max-pixels N (cap per frame). Row `model` and summary.json name the arm
(bac4b_vllm_v8, _i4, _px<N>). Video message form: chat template content `{"type": "video"}` + text (as src/secondlook/eval/vlmprobe.py
`_inputs_video`), vLLM `multi_modal_data={"video": [(frames uint8 [T,H,W,3], metadata)]}`, metadata keys of transformers' VideoMetadata
(total_num_frames, fps, duration, frames_indices, do_sample_frames=False) as in vLLM's Qwen3-VL video example (vllm 0.34
examples/offline_inference/vision_language.py; not readable offline, so not verified here).

Only stdlib (+ modal) at the top level; vllm / torch / transformers / cv2 are imported inside functions.
"""
import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

try:
    import modal
except ImportError:  # `compare` and the tests need no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _d in (str(pathlib.Path(__file__).resolve().parent), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)
import modal_attrib as A  # stdlib + modal only at top level

V, HF = A.V, A.HF
MERGED_DIR = "/models/bac4b_merged"            # inside Volume lv-bench (mounted at V)
MERGED_PATH = f"{V}{MERGED_DIR}"
MERGED_FP8_DIR = "/models/bac4b_merged_fp8"   # T269: llm-compressor FP8_DYNAMIC copy of MERGED_DIR (quantize_fp8 writes it)
MERGED_FP8_PATH = f"{V}{MERGED_FP8_DIR}"
DEV_PLAN = "/ava/plans/dev.json"
GPU = "L40S"                   # T269: parity / bench on the approved card (Decision 38); was A10
LETTERS = A.LETTERS
QUANTS = ("none", "fp8")       # the online quant values (modal_judge_eval checks its arm configs against this tuple)
ENGINE_QUANTS = (*QUANTS, "fp8_ckpt")    # T269: + the prequantised checkpoint MERGED_FP8_PATH (this script's engines only)
MODEL_NAMES = {"none": "bac4b_vllm", "fp8": "bac4b_vllm_fp8", "fp8_ckpt": "bac4b_vllm_fp8ckpt"}
FRAME_CHOICES = (8, 4)
DEFAULT_MAX_PIXELS = A.LONG_SIDE * A.LONG_SIDE   # the current crop size: images are fitted to a long side of 448
VIEW, SCALE = "crop", A.CROP_SCALE
TICK_S = 2.0
LOGPROBS = 20
GPU_UTIL = 0.85                # T132: 0.40 x 22 GiB was below weights (8.53 GiB) + the activation profile
MAX_NUM_SEQS = 16              # at most 4 people per tick; the engine default profiles far more sequences
PHRASE_MARGIN = 64             # tokens added to the measured request for a longer action phrase than the placeholder
# 8 images of long side 448: <= (448 / 32)^2 = 196 merged tokens each (+2 vision markers) = 1584, plus the chat template and the
# question (~150 tokens). 2560 leaves headroom; a longer prompt is rejected by vLLM rather than truncated.
MAX_MODEL_LEN = 2560
BENCH_CALLS, BENCH_WARMUP, BENCH_CONCURRENT = 50, 5, 4
# vllm 0.34.0 (PyPI latest, 21 Nov 2026): requirements/cuda.txt torch==2.14.0 (vLLM's own requirements choose torch, not pinned here),
# requirements/common.txt transformers>=5.16.1,<5.23.0; docs/models/supported_models.md lists Qwen3VLForConditionalGeneration (LoRA yes).
VLLM_PIN = "vllm==0.34.0"
TRANSFORMERS_VLLM = "transformers==5.20.2"     # inside vLLM's range; same version the merge image saves the checkpoint with
TIMEOUT_S = 3600
MERGE_TIMEOUT_S = 1800
# T170: numbered-people arm and arm scoring
EVAL_GPU = os.environ.get("LV_EVAL_GPU", "L40S")   # GPU of the T170 arm containers (one container per arm)
MARKS_VIEW, MARKS_MODEL, MOLMO_MODEL = "marks", "bac4b_vllm_marks", "molmo2_4b_point"
MARKS_NONE = "NONE"
MARKS_MAX_TOKENS = 8           # generated tokens of the marks answer (the score is the first position; the text goes to `mark_listed`)
MARK_OUTLINE_PX = 3
MARK_LABEL_MIN_PX = 14
MARK_RGB = ((255, 0, 0), (0, 160, 0), (0, 90, 255), (200, 120, 0))     # per number, cycling; one per tracked person (at most 4)
REARM_S = 4.0                  # an alerting person alerts again at the earliest this much later (M91 dev event replay)
AGREE_RULES = ("and", "veto")
# operating points: current arm 0.8 (docs/DECISIONS.md: 0.8 chosen on the 0.75-0.9 plateau); the T170 arms have none yet: 0.5 (the live `THRESHOLD`)
DEFAULT_THRESHOLDS = {"bac4b_vllm": 0.8, MARKS_MODEL: A.THRESHOLD, MOLMO_MODEL: A.THRESHOLD}


# ------------------------------------------------------------------ pure helpers (tested)

def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: LV_MODAL_GPU_OK=1 is not set on the local side")


def check_quant(quant: str) -> str:
    if quant not in ENGINE_QUANTS:
        raise ValueError(f"quant {quant!r}: choose from {', '.join(ENGINE_QUANTS)}")
    return quant


def model_path(quant: str) -> str:
    """Folder the engine loads: the FP8 checkpoint for fp8_ckpt, else the BF16 merged folder (fp8 quantises it online)."""
    return MERGED_FP8_PATH if check_quant(quant) == "fp8_ckpt" else MERGED_PATH


def quant_kwargs(quant: str) -> dict:
    """vLLM LLM(...) quantisation argument: online FP8 for fp8; none for fp8_ckpt (vLLM reads the checkpoint's own
    compressed-tensors quantization_config) and for BF16."""
    return {"quantization": "fp8"} if check_quant(quant) == "fp8" else {}


def letter_logprobs(top: dict, ids) -> tuple[list[float], list[str]]:
    """top: {token id: logprob} of the one generated position. Returns ([lp(A), lp(B), lp(C)], letters absent from `top`);
    an absent letter is -inf."""
    lps, missing = [], []
    for letter, tid in zip(LETTERS, ids, strict=True):
        if tid in top:
            lps.append(float(top[tid]))
        else:
            lps.append(-math.inf)
            missing.append(letter)
    return lps, missing


def p_yes_from_logprobs(lps: list[float]) -> float:
    """Conditional P(A | A or B) over (A, B, C) logprobs when P(C) < 0.5, else 0.0 (-inf entries have probability 0)."""
    m = max(lps)
    if m == -math.inf:
        return 0.0
    e = [math.exp(x - m) for x in lps]
    tot = sum(e)
    if e[2] / tot >= 0.5:
        return 0.0
    ab = e[0] + e[1]
    return (e[0] / ab) if ab > 0 else 0.0


def check_arm(frames: int, max_pixels: int) -> int:
    """Validate the T133 arm; returns max_pixels with 0 resolved to the default."""
    if frames not in FRAME_CHOICES:
        raise ValueError(f"frames {frames}: choose from {', '.join(map(str, FRAME_CHOICES))}")
    if max_pixels < 0:
        raise ValueError(f"max_pixels {max_pixels}: must be >= 0 (0 = default {DEFAULT_MAX_PIXELS})")
    return max_pixels or DEFAULT_MAX_PIXELS


def arm_model_name(quant: str, frames: int = 8, as_video: bool = False, max_pixels: int = 0) -> str:
    """Row model name: bac4b_vllm[_fp8] plus the arm: _v<frames> (video), _i<frames> (images, only when frames != 8), _px<N> (cap
    below the default). The default arm (8 images, default cap) has no suffix."""
    px = check_arm(frames, max_pixels)
    name = MODEL_NAMES[check_quant(quant)]
    if as_video:
        name += f"_v{frames}"
    elif frames != 8:
        name += f"_i{frames}"
    if px != DEFAULT_MAX_PIXELS:
        name += f"_px{px}"
    return name


def select_frames(items: list, frames: int) -> list:
    """8 sampled items -> `frames` of them: 8 = all, 4 = every second one (indices 0, 2, 4, 6), same window."""
    check_arm(frames, 0)
    if len(items) != A.N_FRAMES:
        raise ValueError(f"{len(items)} items, expected {A.N_FRAMES}")
    return list(items[:: A.N_FRAMES // frames])


def frame_times(t: float, duration: float, frames: int = 8) -> list[float]:
    """Clip-clamped times of the frames of the tick ending at t (the times crop_images uses), subsampled to `frames`."""
    return select_frames([min(max(x, 0.0), float(duration)) for x in A.live_times(t)], frames)


def cap_pixels(img, max_pixels: int):
    """PIL image scaled down (aspect kept) to at most max_pixels pixels; unchanged when already within."""
    w, h = img.size
    if w * h <= max_pixels:
        return img
    k = math.sqrt(max_pixels / (w * h))
    return img.resize((max(1, int(w * k)), max(1, int(h * k))))


def video_item(imgs: list, times: list[float]):
    """One vLLM video item (frames uint8 [T,H,W,3], metadata). Crops differ in size per frame, so all frames are resized to the first
    frame's size (a video has one frame size)."""
    import numpy as np
    if len(imgs) != len(times) or len(imgs) < 2:
        raise ValueError("a video needs >= 2 frames and one time per frame")
    size = imgs[0].size
    arr = np.stack([np.asarray((im if im.size == size else im.resize(size)).convert("RGB"), dtype=np.uint8) for im in imgs])
    span = times[-1] - times[0]
    meta = {"total_num_frames": len(imgs), "fps": (len(imgs) - 1) / span if span > 0 else 1.0, "duration": span,
            "frames_indices": list(range(len(imgs))), "do_sample_frames": False}
    return arr, meta


def mean_prompt_tokens(counts: list[int]) -> float | None:
    return sum(counts) / len(counts) if counts else None


def score_row(base_row: dict, lps: list[float], missing: list[str], quant: str, model: str = "") -> dict:
    """Finish a `dense_row` (built from finite stand-in logits) with the vLLM score, the model name and the missing-letter flag."""
    row = dict(base_row)
    row["p_yes"] = p_yes_from_logprobs(lps)
    row["logit_a"], row["logit_b"], row["logit_c"] = (None if x == -math.inf else x for x in lps)
    row["missing_letters"] = list(missing)
    row["model"] = model or MODEL_NAMES[check_quant(quant)]
    return row


def clip_jobs(gt: dict, tick_s: float = TICK_S) -> list[tuple[float, object]]:
    """(tick time, person id) of one clip in run_dense order: ticks outer, people inner."""
    people = A.dense_people(gt)
    return [(t, pid) for t in A.tick_times(float(gt["duration"]), tick_s) for pid in people]


def score_clip(llm, sampling, requests: list[dict], ids, tokens: list | None = None) -> tuple[list[tuple[list[float], list[str]]], float]:
    """All requests of one clip in ONE `llm.generate` call. Returns ([(logprobs3, missing)], wall seconds of the call).
    When `tokens` is a list, the prompt token count of each request (len of the output's prompt_token_ids) is appended to it."""
    if not requests:
        return [], 0.0
    t0 = time.time()
    outs = llm.generate(requests, sampling)
    dt = time.time() - t0
    if len(outs) != len(requests):
        raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(requests)} requests")
    res = []
    for o in outs:
        top = {tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()}
        res.append(letter_logprobs(top, ids))
        if tokens is not None:
            tokens.append(len(o.prompt_token_ids))
    return res, dt


def _key(r: dict) -> tuple:
    return r["clip"], round(float(r["t"]), 6), str(r["person"])


def _is_ref_row(r: dict) -> bool:
    return r.get("view", VIEW) == VIEW and r.get("crop_scale") == SCALE and str(r.get("model", "bac4b")).startswith("bac4b")


def ranks(xs: list[float]) -> list[float]:
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else None


def tick_auc(rows: list[dict]) -> float | None:
    """AUC of p_yes: target rows with overlap_s >= OVERLAP_MIN_S against every other row (the dense_summary definition)."""
    pos = [r["p_yes"] for r in rows if r["is_target"] and r["overlap_s"] >= A.OVERLAP_MIN_S]
    neg = [r["p_yes"] for r in rows if not (r["is_target"] and r["overlap_s"] >= A.OVERLAP_MIN_S)]
    return A.auc(pos, neg)


def compare_rows(ref: list[dict], new: list[dict]) -> dict:
    """Match by (clip, t, person) over the reference arm (view crop, scale 1.6, model bac4b*) and report the p_yes differences."""
    a = {_key(r): r for r in ref if _is_ref_row(r)}
    b = {_key(r): r for r in new if _is_ref_row(r)}
    keys = sorted(set(a) & set(b))
    diffs = [abs(a[k]["p_yes"] - b[k]["p_yes"]) for k in keys]
    return {"ref_rows": len(a), "new_rows": len(b), "matched": len(keys),
            "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None, "max_abs_diff": max(diffs) if diffs else None,
            "spearman": spearman([a[k]["p_yes"] for k in keys], [b[k]["p_yes"] for k in keys]),
            "auc_ref": tick_auc([a[k] for k in keys]), "auc_new": tick_auc([b[k] for k in keys])}


def compare(ref_path, new_path) -> dict:
    out = compare_rows(A.read_rows(ref_path), A.read_rows(new_path))
    print(f"matched {out['matched']} rows (ref {out['ref_rows']}, new {out['new_rows']})")
    print(f"|p_yes diff| mean {out['mean_abs_diff']} max {out['max_abs_diff']}; Spearman {out['spearman']}")
    print(f"tick AUC: ref {out['auc_ref']} new {out['auc_new']}")
    return out


def batched_tokens(request_tokens: int, margin: int = PHRASE_MARGIN) -> int:
    """Smallest max_num_batched_tokens that fits one full request: its measured token count plus a phrase margin."""
    if request_tokens <= 0:
        raise ValueError(f"request_tokens {request_tokens}: must be positive")
    return request_tokens + margin


def image_size_limits(size: dict, long_side: int, max_pixels: int = 0) -> dict:
    """The processor's `size` dict with longest_edge (a pixel count for Qwen-VL processors) capped to a long_side square, the largest
    image run_dense sends, or to max_pixels when given. shortest_edge (the minimum pixels) stays the processor's own value."""
    out = dict(size)
    cap = max_pixels or long_side * long_side
    out["longest_edge"] = min(int(out["longest_edge"]), cap) if out.get("longest_edge") else cap
    return out


def engine_line(llm, gpu_util: float, max_num_seqs: int, max_num_batched_tokens: int) -> str:
    """One line after engine start. Weights GiB and KV cache GiB are measured in the engine core process, which is not reachable from
    here: they are read from the engine's cache config when it exposes them, else reported as 'n/a' (the engine log has them)."""
    cc = getattr(getattr(getattr(llm, "llm_engine", None), "vllm_config", None), "cache_config", None)
    blocks = getattr(cc, "num_gpu_blocks", None)
    kv_bytes = getattr(cc, "kv_cache_memory_bytes", None)
    kv = f"{kv_bytes / 2**30:.2f}" if isinstance(kv_bytes, (int, float)) else "n/a"
    return (f"[engine] weights GiB n/a (see engine log 'Model loading took'), KV cache GiB {kv}, blocks "
            f"{blocks if blocks is not None else 'n/a'}, gpu_util {gpu_util}, max_num_seqs {max_num_seqs}, "
            f"max_num_batched_tokens {max_num_batched_tokens}")


def latency_stats(xs: list[float]) -> dict:
    return {"n": len(xs), "p50_s": A.percentile(xs, 50), "p95_s": A.percentile(xs, 95)}


# ------------------------------------------------------------------ T170: numbered-people arm ("marks") and arm scoring (tested)

def mark_numbers(people: list) -> dict:
    """{person id: number 1..n}. Numbered in id order (sorted by str), NOT in dense_people order: that one puts the target first, which
    would make the target always number 1."""
    return {pid: i + 1 for i, pid in enumerate(sorted(people, key=str))}


def mark_geometry(box, w: int, h: int, img_w: int, img_h: int, outline: int = MARK_OUTLINE_PX, label_px: int = 0) -> dict:
    """Where one person's mark goes in the resized frame. box: (x1, y1, x2, y2) in clip pixels of a w x h frame; the image is
    img_w x img_h. Returns {"rect": outline rectangle clipped to the image, "label": filled label rectangle (x1, y1, x2, y2) whose
    top-left corner is the box's top-left corner, moved inside the image (and below the box top when the box starts above the image)}.
    label_px = label height (default: img_h / 16, at least 14)."""
    sx, sy = img_w / w, img_h / h
    x1, y1 = max(0.0, box[0] * sx), max(0.0, box[1] * sy)
    x2, y2 = min(float(img_w - 1), box[2] * sx), min(float(img_h - 1), box[3] * sy)
    lh = label_px or max(MARK_LABEL_MIN_PX, img_h // 16)
    lw = lh
    lx = min(max(0.0, x1), float(img_w - lw))
    ly = min(max(0.0, y1), float(img_h - lh))
    return {"rect": (round(x1), round(y1), round(max(x2, x1 + 1)), round(max(y2, y1 + 1))), "outline": outline,
            "label": (round(lx), round(ly), round(lx + lw), round(ly + lh))}


def draw_marks(img, boxes: dict, w: int, h: int):
    """PIL image with every box in `boxes` {number: (x1, y1, x2, y2) in w x h clip pixels} outlined and its number drawn in a filled
    label at the box's top-left corner. Colour per number (MARK_RGB, cycling). Returns a new image."""
    from PIL import ImageDraw, ImageFont
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lh = max(MARK_LABEL_MIN_PX, out.height // 16)
    try:
        font = ImageFont.load_default(size=max(8, lh - 4))
    except TypeError:       # Pillow < 10.1 has a fixed-size default font
        font = ImageFont.load_default()
    for num in sorted(boxes):
        g = mark_geometry(boxes[num], w, h, out.width, out.height, label_px=lh)
        rgb = MARK_RGB[(num - 1) % len(MARK_RGB)]
        d.rectangle(g["rect"], outline=rgb, width=g["outline"])
        d.rectangle(g["label"], fill=rgb)
        d.text((g["label"][0] + 3, g["label"][1] + 1), str(num), fill=(255, 255, 255), font=font)
    return out


def marks_question(phrase: str, numbers: list[int], n_frames: int = A.N_FRAMES) -> str:
    """One question over the full frames with all people numbered. The answer is the numbers (the clearest first) or NONE."""
    listed = ", ".join(str(n) for n in sorted(numbers))
    return (f"These are {n_frames} frames spanning {A.WINDOW_S:g} seconds. Every person is marked with a coloured box and a number "
            f"({listed}). Which of the numbered people {phrase} in this interval, up to the last frame?\n"
            "Answer with the numbers of those who do, separated by commas, the one who does it most clearly first. "
            f"Answer {MARKS_NONE} if nobody does.")


def parse_marks_answer(text: str, numbers: list[int]) -> list[int] | None:
    """Numbers listed in a generated answer, in the order given, only those among `numbers`, no repeats. NONE (any case) = []. Text with
    neither a NONE nor a valid number = None (unparseable)."""
    import re
    s = text.strip()
    if re.match(rf"(?i)^\W*{MARKS_NONE}\b", s):
        return []
    out: list[int] = []
    for m in re.finditer(r"\d+", s):
        n = int(m.group())
        if n in numbers and n not in out:
            out.append(n)
    return out or None


def marks_probs(top: dict, number_ids: dict, none_id: int) -> tuple[dict, float, float]:
    """Constrained choice over the numbers present plus NONE at the first generated position. top: {token id: logprob}. number_ids:
    {number: token id}. Returns ({number: P}, P(NONE), mass), the probabilities being a softmax over the candidates only (a candidate
    absent from `top` has probability 0) and mass the total probability the model gave the candidates before renormalising. All
    candidates absent: all 0, P(NONE) 0, mass 0."""
    cand = {**{n: top.get(tid, -math.inf) for n, tid in number_ids.items()}, None: top.get(none_id, -math.inf)}
    m = max(cand.values())
    if m == -math.inf:
        return {n: 0.0 for n in number_ids}, 0.0, 0.0
    e = {k: math.exp(v - m) for k, v in cand.items()}
    z = sum(e.values())
    mass = sum(math.exp(v) for v in cand.values() if v != -math.inf)
    return {n: e[n] / z for n in number_ids}, e[None] / z, mass


def marks_row(base_row: dict, number: int, probs: dict, p_none: float, mass: float, listed: list[int] | None, model: str) -> dict:
    """A `dense_row` (built from stand-in logits) finished with the marks score: p_yes = P(number listed)."""
    row = dict(base_row)
    row.update({"p_yes": probs[number], "p_none": p_none, "logit_a": None, "logit_b": None, "logit_c": None, "model": model,
                "view": MARKS_VIEW, "crop_scale": None, "mark_number": number, "mark_mass": mass, "mark_listed": listed})
    return row


def events_module():
    """T291: the one scorer (`src/secondlook/eval/events.py`), imported on first use so this file keeps only stdlib at the top level
    (its Modal images ship it under /repo/src: `_FILES`)."""
    for d in (str(ROOT / "src"), "/repo/src"):
        if pathlib.Path(d, "secondlook", "eval", "events.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    from secondlook.eval import events
    return events


def alerts(rows: list[dict], score_of, thr: float, rearm_s: float = REARM_S, cfg=None) -> list[dict]:
    """Alert events of one arm. Rows of a clip are walked per person in tick order through the one re-arm function
    (`events.replay_rows`). Default (cfg None): the person alerts when score_of(row) >= thr, then not again until `rearm_s` seconds
    later (`events.REARM_AFTER_ALERT_4S` at 4 s). cfg: another `events.RearmCfg` (T291: `events.REARM_LIVE` = the live loop's form).
    Returns the alerting rows."""
    ev = events_module()
    if cfg is None:
        cfg = ev.RearmCfg(rearm_s=rearm_s, rearm_mode="after_alert", min_alert_gap_s=rearm_s)
    return ev.replay_rows(rows, score_of, thr, cfg)


def event_counts(rows: list[dict], alert_rows: list[dict]) -> dict:
    """The counts before T291 (kept so stored numbers reproduce; `events.legacy_offline_counts`). Per clip over `rows` (the clips
    scored): hit alert = target person alerting at a tick with overlap_s >= OVERLAP_MIN_S; wrong-person alert = another person alerting
    at such a tick; false alert = any alert at a tick where the target is not acting. hits = clips with >= 1 hit alert. New scoring:
    `event_counts_t291`."""
    return events_module().legacy_offline_counts(rows, alert_rows)


def event_counts_t291(rows: list[dict], alert_rows: list[dict]) -> dict:
    """T291 counts (`events.count`): hits, hit_alerts, false_target, wrong_person, false_other and per-clip counts over the clips of
    `rows`; identity "gt" (each row is asked on one GT person's box)."""
    ev = events_module()
    return ev.count([ev.offline_alert(r) for r in alert_rows], {r["clip"] for r in rows})


def by_arm(rows: list[dict], clips: set | None = None) -> dict:
    """{model: {(clip, t, person) key: row}}; clips = only these clips (the dev plan's)."""
    out: dict = {}
    for r in rows:
        if clips is None or r["clip"] in clips:
            out.setdefault(r.get("model", "bac4b"), {})[_key(r)] = r
    return out


def combine(cur: dict, other: dict, rule: str, thr_cur: float, thr_other: float) -> list[dict]:
    """Rows of the keys both arms scored, with p_yes rescaled so that the rule alerts exactly when p_yes >= 1.0. `and`: min(current /
    thr_cur, other / thr_other), i.e. both arms above their own threshold. `veto`: current / thr_cur when the other arm lists the person
    (marks: P(person) > P(NONE); an arm without P(NONE): p_yes >= thr_other), else 0."""
    if rule not in AGREE_RULES:
        raise ValueError(f"rule {rule!r}: choose from {', '.join(AGREE_RULES)}")
    out = []
    for k in sorted(set(cur) & set(other)):
        c, o = cur[k], other[k]
        if rule == "and":
            p = min(c["p_yes"] / thr_cur, o["p_yes"] / thr_other)
        else:
            has_none = o.get("p_none") is not None and o.get("view") == MARKS_VIEW
            listed = o["p_yes"] > o["p_none"] if has_none else o["p_yes"] >= thr_other
            p = c["p_yes"] / thr_cur if listed else 0.0
        out.append({**c, "p_yes": p})
    return out


def arm_report(rows: list[dict], arms: dict, clips: set | None = None, current: str = "bac4b_vllm") -> dict:
    """Dev-tick report. arms: {model name: threshold}; `current` must be in it. Per arm: rows, tick AUC, event counts at its threshold.
    Per other arm: the agreement rules `current AND <arm>` (alerts when both alert, each at its own threshold) and `current with
    <arm> as veto`, with tick AUC (of the min score / veto score) and event counts. Only keys both arms scored are used in the rules."""
    models = by_arm(rows, clips)
    if current not in arms:
        raise ValueError(f"current arm {current!r} not in arms {sorted(arms)}")
    out: dict = {"thresholds": dict(arms), "rearm_s": REARM_S, "arms": {}, "agreement": {}}
    for m, thr in arms.items():
        rs = list(models.get(m, {}).values())
        out["arms"][m] = ({"rows": len(rs), "tick_auc": tick_auc(rs), **event_counts(rs, alerts(rs, lambda r: r["p_yes"], thr))}
                          if rs else {"rows": 0})
    cur = models.get(current, {})
    for m, thr in arms.items():
        if m == current or m not in models or not cur:
            continue
        scope = [cur[k] for k in sorted(set(cur) & set(models[m]))]
        for rule in AGREE_RULES:
            comb = combine(cur, models[m], rule, arms[current], thr)
            out["agreement"][f"{current}+{m}:{rule}"] = {"rows": len(comb), "tick_auc": tick_auc(comb),
                                                         **event_counts(scope, alerts(comb, lambda r: r["p_yes"], 1.0))}
    return out


def dev_clips(plan_json: str) -> set:
    """Clip names ({film}_{t0}) of a plan file's segments."""
    return {f"{s['film']}_{s['t0']}" for s in json.loads(plan_json)["segments"]}


def score_arms(rows_path, plan_path: str = "", thresholds: str = "") -> dict:
    """CPU scoring of the rows of one run directory (rows.jsonl with the current arm and the T170 arms). thresholds: "model=thr,..."
    (default THRESHOLDS for the models present). plan_path: restrict to the dev plan's clips (the run is dev only; the filter guards a
    shared stamp)."""
    rows = A.read_rows(rows_path)
    present = {r.get("model", "bac4b") for r in rows}
    arms = {m: t for m, t in DEFAULT_THRESHOLDS.items() if m in present}
    if thresholds:
        arms.update({k: float(v) for k, v in (x.split("=") for x in thresholds.split(",") if x)})
    clips = dev_clips(pathlib.Path(plan_path).read_text()) if plan_path else None
    rep = arm_report(rows, arms, clips)
    print(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------------------ container part (imports inside functions)

def _gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def merge_adapter(key: str = "bac4b", out_path: str = MERGED_PATH) -> dict:
    """Base + BAC adapter (`modal_attrib.MODELS[key]`; T273: also bac8b) in bf16, merge_and_unload, save model + processor to
    out_path. Skipped when the folder exists."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    out = pathlib.Path(out_path)
    if (out / "config.json").exists():
        print("merged folder exists, skipped:", out, flush=True)
        return {"skipped": True, "path": str(out)}
    repo, adapter, sub, _ = A.MODELS[key]
    cfg = PeftConfig.from_pretrained(adapter, subfolder=sub)
    targets = sorted(cfg.target_modules) if not isinstance(cfg.target_modules, str) else [cfg.target_modules]
    print("adapter target_modules:", targets, flush=True)
    model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16)
    in_vision = sorted(n for n, _ in model.named_modules() if ("visual" in n or "vision" in n)
                       and any(n.endswith(t) or t == n for t in targets))
    vision_hit = bool(in_vision) or any(("visual" in t or "vision" in t) for t in targets)
    print("adapter targets in the vision tower:", vision_hit, in_vision[:5], flush=True)
    model = PeftModel.from_pretrained(model, adapter, subfolder=sub).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(repo).save_pretrained(out)
    return {"skipped": False, "path": str(out), "target_modules": targets, "vision_targets": vision_hit}


def full_request_tokens(proc) -> int:
    """Token count of one full request (8 images of the largest crop size, LONG_SIDE square, plus the chat template and question),
    from the processor."""
    from PIL import Image
    imgs = [Image.new("RGB", (A.LONG_SIDE, A.LONG_SIDE)) for _ in range(A.N_FRAMES)]
    chat = make_request(proc, imgs, "x")["prompt"]
    return len(proc(text=[chat], images=imgs, return_tensors="pt")["input_ids"][0])


def make_engine(quant: str, gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS, max_num_batched_tokens: int = 0,
                max_pixels: int = 0, kv_cache_gib: float = 0.0, path: str = "", max_model_len: int = 0):
    """vLLM engine on the merged folder (model_path(quant)). Returns (llm, sampling, letter ids, processor, load seconds).
    max_num_batched_tokens 0 = smallest value that fits one full request (see batched_tokens). kv_cache_gib > 0: a fixed KV cache
    (EngineArgs kv_cache_memory_bytes; gpu_memory_utilization is then not what sizes the cache), so engines of different weight
    sizes can be compared by device memory (T269). path: another folder (T273: the BAC-8B copies); quant then only sets the
    vLLM quantisation argument. max_model_len 0 = MAX_MODEL_LEN (T294: larger images need more)."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    path = path or model_path(quant)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(path)
    mnbt = max_num_batched_tokens or batched_tokens(full_request_tokens(proc))
    print(f"[engine] max_num_batched_tokens {mnbt} ({'given' if max_num_batched_tokens else 'one full request + margin'})", flush=True)
    kw = quant_kwargs(quant)
    if kv_cache_gib > 0:
        kw["kv_cache_memory_bytes"] = int(kv_cache_gib * 2**30)
    size = image_size_limits(dict(proc.image_processor.size), A.LONG_SIDE, max_pixels)
    print(f"[engine] processor size {size}", flush=True)
    llm = LLM(model=path, dtype="bfloat16", max_model_len=max_model_len or MAX_MODEL_LEN, gpu_memory_utilization=gpu_util,
              max_num_seqs=max_num_seqs, max_num_batched_tokens=mnbt, mm_processor_kwargs={"size": size},
              limit_mm_per_prompt={"image": A.N_FRAMES, "video": 1}, enable_prefix_caching=True, enforce_eager=False, seed=0,
              max_logprobs=LOGPROBS, **kw)  # v0.34.0 llm.py/arg_utils.py: max_logprobs, limit_mm_per_prompt, enable_prefix_caching are EngineArgs
    print(engine_line(llm, gpu_util, max_num_seqs, mnbt), flush=True)
    ids = []
    for letter in LETTERS:
        enc = proc.tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"answer letter {letter!r} is {len(enc)} tokens: {enc}")
        ids.append(enc[0])
    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprobs=LOGPROBS)
    return llm, sampling, ids, proc, round(time.time() - t0, 1)


def crop_images(frames, fps, gt, pid, t: float, w: int, h: int, scale: float = SCALE):
    """The 8 crop-view images of person `pid` for the tick ending at t, exactly as run_dense builds them. Returns (images, boxes)."""
    times = [min(max(x, 0.0), float(gt["duration"])) for x in A.live_times(t)]
    boxes = [A.person_box(gt, pid, x) for x in times]
    imgs = []
    for x, box in zip(times, boxes, strict=True):
        fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
        if box is not None:
            x1, y1, x2, y2 = A.crop_box(box, w, h, scale)
            fr = fr[y1:y2, x1:x2]
        imgs.append(A._resize_to_image(fr))
    return imgs, boxes


def span_question(phrase: str, span_s: float | None = None) -> str:
    """T322 (audit F16): `A.question(VIEW, phrase)` stating `span_s` seconds (rounded to 0.01 s, printed with `:g`, as
    modal_vjlm_confirm.span_text) instead of A.WINDOW_S; None = the modal_attrib text unchanged (the stored rows)."""
    text = A.question(VIEW, phrase)
    if span_s is None:
        return text
    old = f"spanning {A.WINDOW_S:g} seconds"
    if old not in text:
        raise RuntimeError(f"modal_attrib.question no longer says {old!r}")
    return text.replace(old, f"spanning {round(float(span_s), 2):g} seconds", 1)


def make_request(proc, imgs, phrase: str, as_video: bool = False, times: list[float] | None = None,
                 span_s: float | None = None) -> dict:
    """vLLM request. Images: the same chat string as modal_attrib._logits3 (one image placeholder per frame + the question) and the
    images. as_video: one {"type": "video"} placeholder and one video item built from the frames and their `times`. T322: `span_s` = the
    seconds the frames span, stated in the question (None = A.WINDOW_S, as before; = modal_vjlm_confirm.make_request)."""
    if as_video:
        content = [{"type": "video"}]
        data = {"video": [video_item(imgs, times or [])]}
    else:
        content = [{"type": "image"} for _ in imgs]
        data = {"image": imgs}
    content.append({"type": "text", "text": span_question(phrase, span_s)})
    chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    return {"prompt": chat, "multi_modal_data": data}


def arm_request(proc, imgs, t: float, duration: float, phrase: str, frames: int, as_video: bool, max_pixels: int) -> dict:
    """Request of one person/tick for the arm: the 8 crops subsampled to `frames`, each capped to max_pixels, as images or a video."""
    px = check_arm(frames, max_pixels)
    imgs = [cap_pixels(im, px) for im in select_frames(imgs, frames)]
    return make_request(proc, imgs, phrase, as_video, frame_times(t, duration, frames))


def run_parity(plan_volume: str, stamp: str, quant: str = "none", limit: int = 0, phrase_map: str = "", phrase_map_name: str = "",
               commit=lambda: None, gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS,
               max_num_batched_tokens: int = 0, frames: int = 8, as_video: bool = False, max_pixels: int = 0) -> dict:
    check_quant(quant)
    px = check_arm(frames, max_pixels)
    model_name = arm_model_name(quant, frames, as_video, max_pixels)
    pmap = json.loads(phrase_map) if phrase_map else None
    modal_ava = A._import_modal_ava() if pmap is not None else None
    out_dir = pathlib.Path(A.DENSE_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    rows = A.read_rows(rows_path)
    done_clips = {r["clip"] for r in rows if r.get("model") == model_name}
    gpu_before = _gpu_used_mib()
    llm, sampling, ids, proc, load_s = make_engine(quant, gpu_util, max_num_seqs, max_num_batched_tokens, px)
    gpu_peak = _gpu_used_mib() or 0
    clip_s: dict = {}
    tokens: list = []
    for ci, seg in enumerate(segs):
        name = f"{seg['film']}_{seg['t0']}"
        if name in done_clips:
            continue
        gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
        vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
        h, w = vid[0].shape[:2]
        n_people = len(A.dense_people(gt))
        phrase = gt["target"]["phrase"] if pmap is None else modal_ava.phrase_for(gt["target"]["action"], pmap)
        jobs = clip_jobs(gt)
        reqs, metas = [], []
        for t, pid in jobs:
            imgs, boxes = crop_images(vid, fps, gt, pid, t, w, h)
            reqs.append(arm_request(proc, imgs, t, float(gt["duration"]), phrase, frames, as_video, px))
            metas.append((t, pid, boxes))
        t0 = time.time()
        res, call_s = score_clip(llm, sampling, reqs, ids, tokens)
        clip_s[name] = round(time.time() - t0, 3)
        new = []
        for (t, pid, boxes), (lps, missing) in zip(metas, res, strict=True):
            stand_in = [-1e9 if x == -math.inf else x for x in lps]
            base = A.dense_row(name, gt, seg["film"], pid, n_people, t, SCALE, stand_in, boxes, w, h, call_s / max(1, len(reqs)),
                               VIEW, model_name, phrase, phrase_map_name)
            new.append(score_row(base, lps, missing, quant, model_name))
        A.append_rows(rows_path, new)
        rows += new
        gpu_peak = max(gpu_peak, _gpu_used_mib() or 0)
        if (ci + 1) % A.DENSE_FLUSH_CLIPS == 0:
            commit()
        print(f"[parity {model_name}] {ci + 1}/{len(segs)} clips, {len(rows)} rows, {call_s:.2f}s for {len(reqs)} requests", flush=True)
    mine = [r for r in rows if r.get("model") == model_name]
    summ = {"model": model_name, "quant": quant,
            "arm": {"frames": frames, "as_video": as_video, "max_pixels": px},
            "mean_prompt_tokens_per_request": mean_prompt_tokens(tokens),
            "prompt_tokens_note": "this run only (clips skipped as done are not counted); len(prompt_token_ids) of each output",
            "rows": len(mine), "clips": len({r["clip"] for r in mine}),
            "rows_missing_letter": sum(bool(r.get("missing_letters")) for r in mine), "tick_auc": tick_auc(mine),
            "engine_load_s": load_s, "gpu_used_mib_before_load": gpu_before, "peak_gpu_used_mib": gpu_peak,
            "peak_gpu_note": "nvidia-smi memory.used of the whole device, sampled after load and after each clip",
            "seconds_per_clip": clip_s, "mean_seconds_per_clip": sum(clip_s.values()) / len(clip_s) if clip_s else None,
            "vllm": VLLM_PIN}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def marks_images(frames, fps, gt, numbers: dict, t: float, w: int, h: int) -> tuple[list, dict]:
    """The 8 full frames of the tick ending at t (the times of `crop_images`), resized to a long side of LONG_SIDE, with every person of
    `numbers` {pid: number} outlined and numbered where the person's GT box is. Returns (images, {pid: [box per frame]})."""
    times = [min(max(x, 0.0), float(gt["duration"])) for x in A.live_times(t)]
    per_person = {pid: [A.person_box(gt, pid, x) for x in times] for pid in numbers}
    imgs = []
    for i, x in enumerate(times):
        fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
        boxes = {numbers[pid]: bs[i] for pid, bs in per_person.items() if bs[i] is not None}
        imgs.append(draw_marks(A._resize_to_image(fr), boxes, w, h))
    return imgs, per_person


def marks_request(proc, imgs, phrase: str, numbers: list[int]) -> dict:
    """vLLM request of one tick: the marked frames as 8 images and the marks question."""
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": marks_question(phrase, numbers, len(imgs))}]
    chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    return {"prompt": chat, "multi_modal_data": {"image": imgs}}


def marks_token_ids(proc, numbers: list[int]) -> tuple[dict, int]:
    """({number: token id}, id of the first token of NONE). Every number must be one token and the candidates distinct."""
    ids = {}
    for n in numbers:
        enc = proc.tokenizer.encode(str(n), add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"number {n} is {len(enc)} tokens: {enc}")
        ids[n] = enc[0]
    none_id = proc.tokenizer.encode(MARKS_NONE, add_special_tokens=False)[0]
    if none_id in ids.values():
        raise RuntimeError(f"first token of {MARKS_NONE} equals a number token")
    return ids, none_id


def run_marks(plan_volume: str, stamp: str, limit: int = 0, commit=lambda: None, gpu_util: float = GPU_UTIL,
              max_num_seqs: int = MAX_NUM_SEQS) -> dict:
    """T170 arm `marks`: one request per tick (all tracked people numbered on the full frames), rows per person like run_parity's,
    appended to <DENSE_DIR>/<stamp>/rows.jsonl next to the current arm's rows of the same stamp (resume key: clip + model). Same
    ticks and people as run_parity (`clip_jobs`)."""
    from vllm import SamplingParams
    out_dir = pathlib.Path(A.DENSE_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    rows = A.read_rows(rows_path)
    done_clips = {r["clip"] for r in rows if r.get("model") == MARKS_MODEL}
    gpu_before = _gpu_used_mib()
    llm, _, _, proc, load_s = make_engine("none", gpu_util, max_num_seqs)
    sampling = SamplingParams(max_tokens=MARKS_MAX_TOKENS, temperature=0.0, logprobs=LOGPROBS)
    gpu_peak = _gpu_used_mib() or 0
    clip_s: dict = {}
    tokens: list = []
    for ci, seg in enumerate(segs):
        name = f"{seg['film']}_{seg['t0']}"
        if name in done_clips:
            continue
        gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
        vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
        h, w = vid[0].shape[:2]
        people = A.dense_people(gt)
        numbers = mark_numbers(people)
        nums = sorted(numbers.values())
        number_ids, none_id = marks_token_ids(proc, nums)
        phrase = gt["target"]["phrase"]
        ticks = A.tick_times(float(gt["duration"]))
        reqs, metas = [], []
        for t in ticks:
            imgs, per_person = marks_images(vid, fps, gt, numbers, t, w, h)
            reqs.append(marks_request(proc, imgs, phrase, nums))
            metas.append((t, per_person))
        t0 = time.time()
        outs = llm.generate(reqs, sampling) if reqs else []
        clip_s[name] = round(time.time() - t0, 3)
        if len(outs) != len(reqs):
            raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(reqs)} requests")
        new = []
        for (t, per_person), o in zip(metas, outs, strict=True):
            tokens.append(len(o.prompt_token_ids))
            probs, p_none, mass = marks_probs({tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()}, number_ids, none_id)
            listed = parse_marks_answer(o.outputs[0].text, nums)
            for pid in people:
                base = A.dense_row(name, gt, seg["film"], pid, len(people), t, None, [0.0, 0.0, 0.0], per_person[pid], w, h,
                                   clip_s[name] / max(1, len(reqs)), MARKS_VIEW, MARKS_MODEL, phrase, "")
                new.append(marks_row(base, numbers[pid], probs, p_none, mass, listed, MARKS_MODEL))
        A.append_rows(rows_path, new)
        rows += new
        gpu_peak = max(gpu_peak, _gpu_used_mib() or 0)
        if (ci + 1) % A.DENSE_FLUSH_CLIPS == 0:
            commit()
        print(f"[marks] {ci + 1}/{len(segs)} clips, {len(rows)} rows, {clip_s[name]:.2f}s for {len(reqs)} requests", flush=True)
    mine = [r for r in rows if r.get("model") == MARKS_MODEL]
    summ = {"model": MARKS_MODEL, "rows": len(mine), "clips": len({r["clip"] for r in mine}), "tick_auc": tick_auc(mine),
            "mean_prompt_tokens_per_request": mean_prompt_tokens(tokens), "engine_load_s": load_s,
            "gpu_used_mib_before_load": gpu_before, "peak_gpu_used_mib": gpu_peak, "seconds_per_clip": clip_s, "vllm": VLLM_PIN}
    (out_dir / "summary_marks.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def _timed(fn, n_warm: int, n: int) -> list[float]:
    for i in range(n_warm):
        fn(i)
    out = []
    for i in range(n):
        t0 = time.time()
        fn(n_warm + i)
        out.append(time.time() - t0)
    return out


def _bench_vllm(quant: str, pool: list, phrase: str, gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS,
                max_num_batched_tokens: int = 0, frames: int = 8, as_video: bool = False, max_pixels: int = 0,
                duration: float = 0.0) -> dict:
    """pool: [(t, 8 crop images)] per person/tick."""
    px = check_arm(frames, max_pixels)
    llm, sampling, ids, proc, load_s = make_engine(quant, gpu_util, max_num_seqs, max_num_batched_tokens, px)
    reqs = [arm_request(proc, imgs, t, duration, phrase, frames, as_video, px) for t, imgs in pool]
    tokens: list = []

    def one(i):
        llm.reset_prefix_cache()
        score_clip(llm, sampling, [reqs[i % len(reqs)]], ids, tokens)

    def four(i):
        llm.reset_prefix_cache()
        score_clip(llm, sampling, [reqs[(i * BENCH_CONCURRENT + j) % len(reqs)] for j in range(BENCH_CONCURRENT)], ids, tokens)

    one_stats = latency_stats(_timed(one, BENCH_WARMUP, BENCH_CALLS))
    tok_mean = mean_prompt_tokens(tokens)       # the 1-request calls only: `four` has not run yet
    four_stats = latency_stats(_timed(four, BENCH_WARMUP, BENCH_CALLS))
    print(f"[bench {arm_model_name(quant, frames, as_video, max_pixels)}] prompt tokens per request {tok_mean}; "
          f"1 request p50 {one_stats['p50_s']:.3f}s p95 {one_stats['p95_s']:.3f}s; "
          f"4 requests p50 {four_stats['p50_s']:.3f}s p95 {four_stats['p95_s']:.3f}s", flush=True)
    return {"engine_load_s": load_s, "distinct_requests": len(reqs), "calls": BENCH_CALLS, "warmup": BENCH_WARMUP,
            "arm": {"frames": frames, "as_video": as_video, "max_pixels": px},
            "model": arm_model_name(quant, frames, as_video, max_pixels), "mean_prompt_tokens_per_request": tok_mean,
            "prefix_cache": "reset before every call",
            "vllm_1_request": one_stats, "vllm_4_requests_one_call": four_stats}


def run_bench(quant: str = "none", gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS,
              max_num_batched_tokens: int = 0, frames: int = 8, as_video: bool = False, max_pixels: int = 0) -> dict:
    """Per-person-check latency on one cached clip. One request = the 8 crop frames of one person at one tick. Prefix cache is reset
    before every call, so each call is a cold prefill of 8 images. 'Concurrent' = one generate call with 4 requests (the 4-person
    case); the offline engine batches them."""
    check_quant(quant)
    check_arm(frames, max_pixels)
    segs = json.loads(pathlib.Path(f"{V}{DEV_PLAN}").read_text())["segments"]
    seg = segs[0]
    name = f"{seg['film']}_{seg['t0']}"
    gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
    vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
    h, w = vid[0].shape[:2]
    phrase = gt["target"]["phrase"]
    jobs = clip_jobs(gt)
    pool = [(t, crop_images(vid, fps, gt, pid, t, w, h)[0]) for t, pid in jobs]
    res = {"clip": name, "quant": quant, "vllm": VLLM_PIN,
           **_bench_vllm(quant, pool, phrase, gpu_util, max_num_seqs, max_num_batched_tokens, frames, as_video, max_pixels,
                         float(gt["duration"]))}
    if (frames, as_video, max_pixels) == (8, False, 0):   # the reference is the 8-image arm only
        res["transformers_peft_reference"] = _bench_reference([imgs for _, imgs in pool], phrase)
    print(json.dumps(res, indent=1), flush=True)
    return res


def _bench_reference(pool: list, phrase: str) -> dict:
    """Reference arm only: Transformers + peft bf16 eager, as in all earlier BAC-4B figures. 4 requests = 4 sequential calls."""
    import gc

    import torch
    gc.collect()
    model, proc, ids, load_s = A._load("bac4b")
    text = A.question(VIEW, phrase)

    def one(i):
        A._logits3(model, proc, ids, pool[i % len(pool)], text)
        torch.cuda.synchronize()

    def four(i):
        for j in range(BENCH_CONCURRENT):
            one(i * BENCH_CONCURRENT + j)

    return {"label": "REFERENCE: Transformers + peft, bf16 eager", "load_s": load_s,
            "1_request": latency_stats(_timed(one, BENCH_WARMUP, BENCH_CALLS)),
            "4_requests_sequential": latency_stats(_timed(four, BENCH_WARMUP, BENCH_CALLS))}


# ------------------------------------------------------------------ T233 arms A1 (batched person checks) and A2 (BAC-4B as a LoRA)
# docs/SPEED_RESEARCH_T231.md section 3 items 1-2. Adoption rule there: faster at p50 and p95 AND 0 decision flips at FLIP_THR over rows
# where the phrase is true and rows where it is false. Both arms: one L40S container, results on the Volume under /runs/t233/.
ARM_GPU = "L40S"
T233_DIR = f"{V}/runs/t233"                 # Volume lv-bench path /runs/t233/<arm>/<stamp>/
FLIP_THR = 0.8                              # the live --attrib-thr (Decision: 0.8 on the 0.75-0.9 plateau)
NEAR_P = 0.5                                # max |dp_yes| is also reported over the rows with p_yes >= this (scores that matter)
BATCH_PEOPLE = (1, 2, 4)                    # people per call in the latency part of A1
POOL_MAX = 64                               # requests kept from the dev clips for the latency parts
A1_TIMEOUT_S, A2_TIMEOUT_S = 1800, 3000
PROPOSER_QUESTIONS = (1, 5, 10)             # A2: proposer-shaped calls, questions per generate (T215 B-A8: all questions of a window in one)
# A2 engine budgets: the live ones (modal_live: proposer 14 GiB, BAC-4B 11.3 GiB) as shares of the L40S's 44.4 GiB (the live plan's card)
CARD_GIB = 44.4
PROPOSER_GIB, BAC_GIB = 14.0, 11.3
LORA_NAME, LORA_ID = "bac4b", 1
VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)      # vLLM's `max_lora_rank` choices (EngineArgs; UNVERIFIED offline for 0.34.0)


def phrase_true(row: dict) -> bool:
    """The phrase holds on a dev row: the target person while the action overlaps the tick window by >= OVERLAP_MIN_S (tick_auc's positives)."""
    return bool(row["is_target"]) and float(row["overlap_s"]) >= A.OVERLAP_MIN_S


def tick_groups(jobs: list) -> list[tuple[float, list]]:
    """clip_jobs order (ticks outer, people inner) -> [(t, [person, ...])] in the same order."""
    out: list = []
    for t, pid in jobs:
        if out and out[-1][0] == t:
            out[-1][1].append(pid)
        else:
            out.append((t, [pid]))
    return out


def flip_report(pairs: list[tuple[float, float, bool]], thr: float = FLIP_THR, near: float = NEAR_P) -> dict:
    """pairs: (p_yes of the current path, p_yes of the arm, phrase true). Decision flips at `thr` split by rows with the phrase true and
    false; max |dp| over all rows and over the rows whose current p_yes >= `near`; how many rows are within 0.1 of `thr` (how much the
    set tests the cutoff). `parity` = 0 flips AND both kinds of row present (M151's all-false set did not count)."""
    def flipped(a, b):
        return (a >= thr) != (b >= thr)
    n_true = sum(1 for _, _, tr in pairs if tr)
    ft = sum(1 for a, b, tr in pairs if tr and flipped(a, b))
    ff = sum(1 for a, b, tr in pairs if not tr and flipped(a, b))
    diffs = [abs(a - b) for a, b, _ in pairs]
    near_d = [abs(a - b) for a, b, _ in pairs if a >= near]
    return {"rows": len(pairs), "rows_phrase_true": n_true, "rows_phrase_false": len(pairs) - n_true, "threshold": thr,
            "flips": ft + ff, "flips_phrase_true": ft, "flips_phrase_false": ff,
            "max_abs_dp": max(diffs) if diffs else None, f"max_abs_dp_p_ge_{near:g}": max(near_d) if near_d else None,
            f"rows_p_ge_{near:g}": len(near_d), "rows_within_0.1_of_threshold": sum(1 for a, _, _ in pairs if abs(a - thr) <= 0.1),
            "rows_above_threshold": sum(1 for a, _, _ in pairs if a >= thr),
            "parity": ft + ff == 0 and n_true > 0 and len(pairs) > n_true}


def score_fresh(llm, sampling, reqs: list, ids, lora=None) -> tuple[list, float]:
    """`score_clip` with the prefix cache emptied first, so a call never reuses the KV of an earlier call (the two paths of a parity
    run send the same images). `lora`: a LoRARequest for every request, or None."""
    llm.reset_prefix_cache()
    if lora is None:
        return score_clip(llm, sampling, reqs, ids)
    t0 = time.time()
    outs = llm.generate(reqs, sampling, lora_request=[lora] * len(reqs))
    dt = time.time() - t0
    if len(outs) != len(reqs):
        raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(reqs)} requests")
    return [letter_logprobs({tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()}, ids) for o in outs], dt


def single_vs_batched(llm, sampling, ids, reqs: list) -> tuple[list[float], list[float]]:
    """One tick's people: p_yes with one call per person (the live default) and with all of them in ONE call (LV_ATTRIB_BATCH=1)."""
    single = [p_yes_from_logprobs(score_fresh(llm, sampling, [r], ids)[0][0][0]) for r in reqs]
    batched = [p_yes_from_logprobs(lps) for lps, _ in score_fresh(llm, sampling, reqs, ids)[0]]
    return single, batched


def people_latency(llm, sampling, ids, pool: list, people=BATCH_PEOPLE, warm: int = BENCH_WARMUP, n: int = BENCH_CALLS) -> dict:
    """For k people: k calls of one person (today) and one call with k people; prefix cache emptied before every call."""
    out = {}
    for k in people:
        if len(pool) < k:
            out[str(k)] = {"error": f"pool has {len(pool)} requests"}
            continue
        def reqs(i, k=k):
            return [pool[(i * k + j) % len(pool)] for j in range(k)]

        def per_person_call(i, reqs=reqs):
            for r in reqs(i):
                score_fresh(llm, sampling, [r], ids)
        per_person = _timed(per_person_call, warm, n)
        batched = _timed(lambda i, reqs=reqs: score_fresh(llm, sampling, reqs(i), ids), warm, n)
        out[str(k)] = {"per_person_calls": latency_stats(per_person), "one_call": latency_stats(batched)}
    return out


def faster(cur: dict, new: dict) -> bool | None:
    """The speed half of the adoption rule: `new` below `cur` at p50 AND p95 (latency_stats dicts)."""
    if not cur.get("n") or not new.get("n"):
        return None
    return new["p50_s"] < cur["p50_s"] and new["p95_s"] < cur["p95_s"]


def dev_requests(plan_volume: str, limit: int, proc, each_clip) -> list:
    """Walk the dev plan's clips: for each clip, its per-tick requests (crop view, as run_parity) and the rows' truth. Calls
    each_clip(name, ticks) with ticks = [(t, [(pid, request, base row)])]. Returns the names of the clips walked."""
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    names = []
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
        vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
        h, w = vid[0].shape[:2]
        n_people = len(A.dense_people(gt))
        phrase = gt["target"]["phrase"]
        ticks = []
        for t, pids in tick_groups(clip_jobs(gt)):
            items = []
            for pid in pids:
                imgs, boxes = crop_images(vid, fps, gt, pid, t, w, h)
                base = A.dense_row(name, gt, seg["film"], pid, n_people, t, SCALE, [0.0, 0.0, 0.0], boxes, w, h, 0.0, VIEW,
                                   MODEL_NAMES["none"], phrase, "")
                items.append((pid, make_request(proc, imgs, phrase), base))
            ticks.append((t, items))
        each_clip(name, ticks)
        names.append(name)
    return names


def run_batch_parity(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, commit=lambda: None, engine=None,
                     walk=dev_requests) -> dict:
    """A1: every dev tick, every ground-truth person of the clip scored once per person and in one call, same engine (merged BAC-4B, the
    live default engine settings of make_engine); then the latency of 1 / 2 / 4 people per call against that many single calls.
    `engine` / `walk`: test seams (fakes)."""
    out_dir = pathlib.Path(T233_DIR) / "a1" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    used0 = _gpu_used_mib()
    llm, sampling, ids, proc, load_s = engine if engine is not None else make_engine("none")
    rows, pairs, pool = [], [], []

    def each_clip(name, ticks):
        new = []
        for t, items in ticks:
            single, batched = single_vs_batched(llm, sampling, ids, [r for _, r, _ in items])
            for (pid, req, base), ps, pb in zip(items, single, batched, strict=True):
                new.append({**{k: base[k] for k in ("clip", "film", "person", "is_target", "t", "overlap_s", "phrase")},
                            "phrase_true": phrase_true(base), "p_single": ps, "p_batched": pb, "people_in_call": len(items)})
                pairs.append((ps, pb, phrase_true(base)))
                if len(pool) < POOL_MAX:
                    pool.append(req)
        A.append_rows(out_dir / "rows.jsonl", new)
        rows.extend(new)
        print(f"[a1] {name}: {len(new)} rows, {len(ticks)} ticks; total {len(rows)} rows", flush=True)

    clips = walk(plan_volume, limit, proc, each_clip)
    commit()
    lat = people_latency(llm, sampling, ids, pool)
    four = lat.get("4", {})
    summ = {"arm": "A1 batched person checks", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN, "plan": plan_volume, "clips": len(clips),
            "engine_load_s": load_s, "gpu_used_mib_before": used0, "gpu_used_mib_after": _gpu_used_mib(),
            "parity": flip_report(pairs), "latency_s": lat, "warmup": BENCH_WARMUP, "calls": BENCH_CALLS,
            "prefix_cache": "emptied before every call", "rows_file": f"/runs/t233/a1/{stamp}/rows.jsonl",
            "faster_4_people": faster(four.get("per_person_calls", {}), four.get("one_call", {})) if "error" not in four else None}
    summ["adopt"] = bool(summ["parity"]["parity"] and summ["faster_4_people"])
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def lora_check(cfg: dict, base: str) -> dict:
    """A2, first step: is the BAC-4B adapter (its adapter_config.json) a LoRA vLLM can load on `base`? -> {"loadable", "why": [reasons it
    is not], "rank", "alpha", "targets", "vision_targets", "max_lora_rank"}. vLLM serves plain LoRA on the language layers: no DoRA, no
    modules_to_save, rank among its max_lora_rank choices."""
    why = []
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        why.append(f"peft_type {cfg.get('peft_type')!r}, not LORA")
    if cfg.get("base_model_name_or_path") and cfg["base_model_name_or_path"] != base:
        why.append(f"base {cfg['base_model_name_or_path']!r}, not {base!r}")
    if cfg.get("use_dora"):
        why.append("DoRA adapter")
    if cfg.get("modules_to_save"):
        why.append(f"modules_to_save {cfg['modules_to_save']}")
    tm = cfg.get("target_modules")
    targets = sorted(tm) if isinstance(tm, list) else [tm] if tm else []
    vision = [t for t in targets if "visual" in str(t) or "vision" in str(t)]
    if vision:
        why.append(f"targets in the vision tower {vision}")
    r = cfg.get("r")
    rank_ok = isinstance(r, int) and r > 0
    if not rank_ok:
        why.append(f"rank {r!r}")
    max_rank = next((x for x in VLLM_LORA_RANKS if rank_ok and x >= r), None)
    if rank_ok and max_rank is None:
        why.append(f"rank {r} above {VLLM_LORA_RANKS[-1]}")
    if (cfg.get("rank_pattern") or cfg.get("alpha_pattern")) and rank_ok:
        ranks = [r, *(cfg.get("rank_pattern") or {}).values()]
        max_rank = next((x for x in VLLM_LORA_RANKS if x >= max(ranks)), None)
    return {"loadable": not why, "why": why, "rank": r, "alpha": cfg.get("lora_alpha"), "targets": targets, "vision_targets": vision,
            "max_lora_rank": max_rank, "base": cfg.get("base_model_name_or_path")}


def proposer_question(i: int) -> str:
    """A2's proposer-shaped questions (yes/no over the frames, as the window questions); distinct per i."""
    acts = ("opening a door", "closing a door", "sitting down", "standing up", "waving", "drinking from a cup", "picking something up",
            "putting something down", "using a phone", "walking away", "falling", "clapping")
    return f"Is someone {acts[i % len(acts)]} in these frames? Answer yes or no."


def proposer_requests(proc, frames: list, n: int) -> list:
    """n proposer-shaped requests over the same 8 full frames (long side 448): one yes/no question each. NOT the vllm_backend request
    builder (that lives in src/, not in this image): same image count and size, a plain chat template."""
    out = []
    for i in range(n):
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": proposer_question(i)}]
        chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
        out.append({"prompt": chat, "multi_modal_data": {"image": frames}})
    return out


def engine_kwargs(gpu_util: float, mnbt: int, size: dict, lora_rank: int = 0) -> dict:
    """The make_engine settings (merged BAC-4B today) for an A2 engine; `lora_rank` > 0 adds LoRA (one adapter)."""
    kw = {"dtype": "bfloat16", "max_model_len": MAX_MODEL_LEN, "gpu_memory_utilization": gpu_util, "max_num_seqs": MAX_NUM_SEQS,
          "max_num_batched_tokens": mnbt, "mm_processor_kwargs": {"size": size}, "limit_mm_per_prompt": {"image": A.N_FRAMES, "video": 1},
          "enable_prefix_caching": True, "enforce_eager": False, "seed": 0, "max_logprobs": LOGPROBS}
    if lora_rank:
        kw.update({"enable_lora": True, "max_loras": 1, "max_lora_rank": lora_rank})
    return kw


def run_lora(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, commit=lambda: None) -> dict:
    """A2: the adapter check; then base Qwen3-VL-4B + BAC-4B as a LoRARequest (one engine, the proposer's budget) against the merged engine
    (BAC's budget) on the same dev rows; latencies (1 / 4 people, proposer-shaped 1 / 5 / 10 questions, a mixed call); memory."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    out_dir = pathlib.Path(T233_DIR) / "a2" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    repo, adapter, sub, _ = A.MODELS["bac4b"]
    cfg = json.loads(pathlib.Path(hf_hub_download(adapter, "adapter_config.json", subfolder=sub)).read_text())
    check = lora_check(cfg, repo)
    print(f"[a2] adapter {adapter}/{sub}: {check}", flush=True)
    summ: dict = {"arm": "A2 BAC-4B as a LoRA on the proposer's base", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN,
                  "adapter": f"{adapter}/{sub}", "adapter_check": check}
    if not check["loadable"]:
        summ["skipped"] = "the adapter is not a LoRA vLLM can load: " + "; ".join(check["why"])
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
        commit()
        return summ
    lora_dir = pathlib.Path(snapshot_download(adapter, allow_patterns=[f"{sub}/*"])) / sub
    proc = AutoProcessor.from_pretrained(MERGED_PATH)
    mnbt = batched_tokens(full_request_tokens(proc))
    size = image_size_limits(dict(proc.image_processor.size), A.LONG_SIDE)
    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprobs=LOGPROBS)
    ids = [proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in LETTERS]
    used = {"before": _gpu_used_mib()}
    t0 = time.time()
    merged = LLM(model=MERGED_PATH, **engine_kwargs(round(BAC_GIB / CARD_GIB, 3), mnbt, size))
    summ["merged_load_s"], used["after_merged"] = round(time.time() - t0, 1), _gpu_used_mib()
    print(engine_line(merged, round(BAC_GIB / CARD_GIB, 3), MAX_NUM_SEQS, mnbt), flush=True)
    t0 = time.time()
    base = LLM(model=repo, **engine_kwargs(round(PROPOSER_GIB / CARD_GIB, 3), mnbt, size, check["max_lora_rank"]))
    summ["lora_engine_load_s"], used["after_lora_engine"] = round(time.time() - t0, 1), _gpu_used_mib()
    print(engine_line(base, round(PROPOSER_GIB / CARD_GIB, 3), MAX_NUM_SEQS, mnbt), flush=True)
    lora = LoRARequest(LORA_NAME, LORA_ID, str(lora_dir))
    pairs, rows, pool, frames_pool = [], [], [], []

    def each_clip(name, ticks):
        new = []
        for _, items in ticks:
            reqs = [r for _, r, _ in items]
            pm = [p_yes_from_logprobs(lps) for lps, _ in score_fresh(merged, sampling, reqs, ids)[0]]
            pl = [p_yes_from_logprobs(lps) for lps, _ in score_fresh(base, sampling, reqs, ids, lora)[0]]
            for (pid, req, b), a, c in zip(items, pm, pl, strict=True):
                new.append({**{k: b[k] for k in ("clip", "person", "is_target", "t", "overlap_s")}, "phrase_true": phrase_true(b),
                            "p_merged": a, "p_lora": c})
                pairs.append((a, c, phrase_true(b)))
                if len(pool) < POOL_MAX:
                    pool.append(req)
        A.append_rows(out_dir / "rows.jsonl", new)
        rows.extend(new)
        if not frames_pool:      # the proposer-shaped frames: the first clip's 8 crops of its first request stand in for full frames
            frames_pool.extend(ticks[0][1][0][1]["multi_modal_data"]["image"])
        print(f"[a2] {name}: {len(new)} rows; total {len(rows)}", flush=True)

    clips = dev_requests(plan_volume, limit, proc, each_clip)
    commit()
    lat: dict = {}
    for k in (1, 4):
        def pick(i, k=k):
            return [pool[(i * k + j) % len(pool)] for j in range(k)]
        lat[f"judge_{k}_merged"] = latency_stats(_timed(lambda i, k=k: score_fresh(merged, sampling, pick(i), ids), BENCH_WARMUP, BENCH_CALLS))
        lat[f"judge_{k}_lora"] = latency_stats(_timed(lambda i, k=k: score_fresh(base, sampling, pick(i), ids, lora), BENCH_WARMUP, BENCH_CALLS))
    for q in PROPOSER_QUESTIONS:
        preqs = proposer_requests(proc, frames_pool, q)
        lat[f"proposer_{q}q_base_no_lora"] = latency_stats(_timed(lambda i, p=preqs: score_fresh(base, sampling, p, ids), BENCH_WARMUP, BENCH_CALLS))
    mixed_p = proposer_requests(proc, frames_pool, 5)

    def mixed(i):
        judge = [pool[(i * 4 + j) % len(pool)] for j in range(4)]
        base.reset_prefix_cache()
        base.generate(judge + mixed_p, sampling, lora_request=[lora] * len(judge) + [None] * len(mixed_p))
    lat["mixed_4_judge_lora+5_proposer_one_generate"] = latency_stats(_timed(mixed, BENCH_WARMUP, BENCH_CALLS))

    def apart(i):
        score_fresh(base, sampling, [pool[(i * 4 + j) % len(pool)] for j in range(4)], ids, lora)
        score_fresh(base, sampling, mixed_p, ids)
    lat["mixed_same_requests_two_generates"] = latency_stats(_timed(apart, BENCH_WARMUP, BENCH_CALLS))
    used["after_bench"] = _gpu_used_mib()
    summ.update({"clips": len(clips), "parity_lora_vs_merged": flip_report(pairs), "latency_s": lat, "gpu_used_mib": used,
                 "engine_budgets_gib": {"merged (BAC today)": BAC_GIB, "base + LoRA (the proposer's)": PROPOSER_GIB},
                 "memory_note": ("each engine takes its gpu_memory_utilization share; the saving of one engine is the merged engine's "
                                 "share (after_merged - before) if the base + LoRA engine keeps enough KV cache inside the proposer's "
                                 "budget (its KV GiB / blocks are in the [engine] lines and the engine log)"),
                 "proposer_requests_note": "proposer-shaped (8 crops of the first dev clip as frames, plain chat template), not vllm_backend's",
                 "rows_file": f"/runs/t233/a2/{stamp}/rows.jsonl", "warmup": BENCH_WARMUP, "calls": BENCH_CALLS,
                 "scene_harness": "not added: modal_scene_eval.py::eval_main --engine lora needs a LoRA path in src/secondlook/watch/vllm_backend.py"})
    summ["faster_judge_4"] = faster(lat["judge_4_merged"], lat["judge_4_lora"])
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


# ------------------------------------------------------------------ T269 J1: BAC-4B in FP8 W8A8 against BF16 (docs/SMALL_MODELS_T265.md (c) J1)
# Three arms in ONE L40S container, one after another; each engine is stopped and its device memory returned before the next starts.
# Rows: /runs/t269/<stamp>/rows.jsonl (dense rows, `model` names the arm); summary.json: flips at FLIP_THR against BF16, tick AUC,
# latency at 1 and 4 people, nvidia-smi memory. The matched-FP table (TP / replay hits / wrong-person at BF16's tick FP rate at 0.8)
# is computed on the CPU from the rows: `python-ml scripts/replay_scores.py --rows rows.jsonl --summary summary.json`.
J1_ARMS = ("none", "fp8", "fp8_ckpt")       # BF16 control first: the flips are counted against it
J1_DIR = f"{V}/runs/t269"
J1_PEOPLE = (1, 4)
J1_KV_GIB = 4.0                # fixed KV cache per arm (16 seqs x 2560 tokens of Qwen3-VL-4B fit in ~1.5 GiB): device memory then
                               # differs by weights + activations only, not by what gpu_memory_utilization leaves to the cache
J1_TIMEOUT_S = 3600
J1_FREE_SLACK_MIB = 512        # memory counts as returned when used <= the level before the engine + this
J1_FREE_WAIT_S = 120
# Adoption rule, fixed before the run (docs/SMALL_MODELS_T265.md J1; Decision 41 baseline TP 43 / hits 24 / wrong-person 7)
J1_RULE = {"max_flips": 2, "min_tp": 42, "min_hits": 23, "max_wrong_person": 7, "min_tick_auc": 0.761, "min_memory_saving_mib": 3 * 1024}
# llm-compressor FP8_DYNAMIC (W8A8: FP8 weights per channel, FP8 activations per token, dynamic; no calibration data). Vision tower and
# lm_head stay BF16. Ignore patterns as in llm-compressor's Qwen-VL FP8 examples (names of Qwen3VLForConditionalGeneration in
# transformers 5.x: model.visual.*, lm_head). The llmcompressor version is not pinned: its release notes are not readable offline; the
# image resolves it next to TRANSFORMERS_VLLM and quantize_fp8 prints the version it got.
FP8_SCHEME = "FP8_DYNAMIC"
FP8_IGNORE = ("re:.*lm_head", "re:visual.*", "re:model.visual.*")
LLMC_PIN = ("llmcompressor==0.15.0", "accelerate>=1.15.0")      # its own pip step: 0.15.0 needs accelerate>=1.15 (the common pin is 1.12.0); older releases cap transformers below 5.20.2
QUANT_TORCH = ("torch==2.10.0", "torchvision==0.25.0")   # CPU wheels; llmcompressor 0.15.0 needs torch>=2.10,<=2.14.1, and a torch upgrade over torchvision 0.23 breaks its import (torchvision::nms)
QUANT_TIMEOUT_S = 3600


def fp8_recipe() -> dict:
    """Keyword arguments of llmcompressor's QuantizationModifier for the FP8 copy."""
    return {"targets": "Linear", "scheme": FP8_SCHEME, "ignore": list(FP8_IGNORE)}


def quantize_copy(src: str = MERGED_PATH, dst: str = MERGED_FP8_PATH) -> dict:
    """CPU: the merged BF16 folder -> an FP8_DYNAMIC compressed-tensors copy (model + processor) at `dst`. Written to <dst>.tmp and
    renamed, so a failed run leaves no half folder that the engine would load. Skipped when `dst` has a config.json."""
    import shutil

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    out = pathlib.Path(dst)
    if (out / "config.json").exists():
        print("FP8 folder exists, skipped:", out, flush=True)
        return {"skipped": True, "path": str(out)}
    import llmcompressor
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    tmp = pathlib.Path(f"{dst}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16)
    oneshot(model=model, recipe=QuantizationModifier(**fp8_recipe()))
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp, save_compressed=True)
    AutoProcessor.from_pretrained(src).save_pretrained(tmp)
    tmp.rename(out)
    qc = json.loads((out / "config.json").read_text()).get("quantization_config", {})
    size_gib = sum(p.stat().st_size for p in out.glob("*.safetensors")) / 2**30
    return {"skipped": False, "path": str(out), "recipe": fp8_recipe(), "llmcompressor": getattr(llmcompressor, "__version__", "?"),
            "quant_method": qc.get("quant_method"), "ignore_in_config": qc.get("ignore"), "safetensors_gib": round(size_gib, 2),
            "seconds": round(time.time() - t0, 1)}


def j1_plan(stamp: str, plan_volume: str = DEV_PLAN, limit: int = 0) -> dict:
    """What j1_main would run (the dry run prints this): the arms in order, the card, the output folder."""
    return {"dry_run": True, "function": "j1", "gpu": GPU, "timeout_s": J1_TIMEOUT_S, "plan_volume": plan_volume, "limit": limit,
            "arms": [{"quant": q, "model": MODEL_NAMES[q], "path": model_path(q).removeprefix(V),
                      "vllm_quantization": quant_kwargs(q).get("quantization")} for q in J1_ARMS],
            "kv_cache_gib": J1_KV_GIB, "flip_threshold": FLIP_THR, "people": list(J1_PEOPLE), "rule": J1_RULE,
            "output": f"Volume {A.VOLUME}: /runs/t269/{stamp}/"}


def stop_engine(llm) -> None:
    """Shut the engine core down (vLLM V1 runs it in a child process that holds the device memory). The caller drops its references
    and then waits in memory_returned."""
    core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    shutdown = getattr(core, "shutdown", None)
    if callable(shutdown):
        shutdown()


def memory_returned(baseline_mib, gpu_used=None, wait_s: float = J1_FREE_WAIT_S, slack_mib: int = J1_FREE_SLACK_MIB,
                    sleep=time.sleep) -> dict:
    """gc + empty_cache, then poll nvidia-smi until used <= baseline + slack or wait_s passed. {"used_mib", "waited_s", "returned"}.
    An unreadable nvidia-smi gives returned None."""
    import gc
    gpu_used = gpu_used or _gpu_used_mib
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    waited = 0.0
    used = gpu_used()
    while used is not None and baseline_mib is not None and used > baseline_mib + slack_mib and waited < wait_s:
        sleep(2.0)
        waited += 2.0
        used = gpu_used()
    ok = None if used is None or baseline_mib is None else used <= baseline_mib + slack_mib
    return {"used_mib": used, "waited_s": waited, "returned": ok}


def flips_against(rows: list[dict], ref_model: str, model: str, thr: float = FLIP_THR) -> dict:
    """flip_report of `model` against `ref_model` over the (clip, t, person) keys both scored."""
    arms = by_arm(rows)
    a, b = arms.get(ref_model, {}), arms.get(model, {})
    keys = sorted(set(a) & set(b))
    return {"matched_rows": len(keys), **flip_report([(a[k]["p_yes"], b[k]["p_yes"], phrase_true(a[k])) for k in keys], thr)}


def _j1_arm(quant: str, plan_volume: str, limit: int, rows_path, engine_factory, walk, gpu_used) -> tuple[list, dict]:
    """One arm: engine, every dev tick (one call per tick with its people, prefix cache emptied), latency, engine stopped."""
    model = MODEL_NAMES[quant]
    mem = {"before_load": gpu_used()}
    llm, sampling, ids, proc, load_s = engine_factory(quant, kv_cache_gib=J1_KV_GIB)
    mem["after_load"] = gpu_used()
    rows, pool = [], []

    def each_clip(name, ticks):
        new = []
        for _, items in ticks:
            res, dt = score_fresh(llm, sampling, [r for _, r, _ in items], ids)
            for (_pid, req, base), (lps, missing) in zip(items, res, strict=True):
                new.append({**score_row(base, lps, missing, quant, model), "forward_s": round(dt / len(items), 3)})
                if len(pool) < POOL_MAX:
                    pool.append(req)
        A.append_rows(rows_path, new)
        rows.extend(new)
        print(f"[j1 {model}] {name}: {len(new)} rows; total {len(rows)}", flush=True)

    clips = walk(plan_volume, limit, proc, each_clip)
    lat = people_latency(llm, sampling, ids, pool, J1_PEOPLE, BENCH_WARMUP, BENCH_CALLS)
    mem["after_bench"] = gpu_used()
    stop_engine(llm)
    used = [x for x in (mem["after_load"], mem["after_bench"]) if x is not None]
    eng = max(used) - mem["before_load"] if used and mem["before_load"] is not None else None
    return rows, {"model": model, "quant": quant, "path": model_path(quant).removeprefix(V), "clips": len(clips), "rows": len(rows),
                  "rows_missing_letter": sum(bool(r["missing_letters"]) for r in rows), "tick_auc": tick_auc(rows),
                  "engine_load_s": load_s, "latency_s": lat, "gpu_used_mib": mem, "engine_mib": eng}


def run_j1(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, commit=lambda: None, arms=J1_ARMS, engine_factory=None,
           walk=dev_requests, gpu_used=None, settle=memory_returned) -> dict:
    """J1: the arms one after another in this container. `engine_factory` / `walk` / `gpu_used` / `settle`: test seams (fakes).
    An arm whose engine memory is not returned stops the run (the later arms' memory would be wrong); summary.json says so."""
    engine_factory = engine_factory or make_engine
    gpu_used = gpu_used or _gpu_used_mib
    out_dir = pathlib.Path(J1_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    summ: dict = {"test": "T269 J1", "stamp": stamp, "gpu": GPU, "vllm": VLLM_PIN, "plan": plan_volume, "limit": limit,
                  "kv_cache_gib": J1_KV_GIB, "flip_threshold": FLIP_THR, "rule": J1_RULE, "rows_file": f"/runs/t269/{stamp}/rows.jsonl",
                  "gpu_total_mib": _gpu_total_mib(), "arms": {}, "flips": {},
                  "latency_note": "prefix cache emptied before every call; per_person_calls = k calls of one person, one_call = k people",
                  "memory_note": "nvidia-smi memory.used of the device; engine_mib = max(after_load, after_bench) - before_load"}
    all_rows: list = []
    for quant in arms:
        before = gpu_used()
        rows, info = _j1_arm(quant, plan_volume, limit, rows_path, engine_factory, walk, gpu_used)
        info["freed"] = settle(before, gpu_used)
        summ["arms"][info["model"]] = info
        all_rows += rows
        commit()
        if info["freed"]["returned"] is False:
            summ["stopped"] = f"{info['model']}: device memory not returned ({info['freed']}); later arms not run"
            break
    ref = MODEL_NAMES[arms[0]]
    for m in summ["arms"]:
        if m != ref:
            summ["flips"][m] = flips_against(all_rows, ref, m)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def _gpu_total_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def _not_above(cur: dict, new: dict) -> bool | None:
    """Latency half of J1: new p50 and p95 <= cur's (latency_stats dicts)."""
    if not cur.get("n") or not new.get("n"):
        return None
    return new["p50_s"] <= cur["p50_s"] and new["p95_s"] <= cur["p95_s"]


def j1_verdict(summary: dict, matched: dict, rule: dict = J1_RULE) -> dict:
    """The J1 adoption rule per FP8 arm. summary: run_j1's summary.json; matched: modal_judge_eval.matched_report of the rows with the
    BF16 arm as reference at FLIP_THR. Each check is True / False / None (not measured); `pass` only when every check is True."""
    ref = MODEL_NAMES[J1_ARMS[0]]
    base = summary["arms"].get(ref, {})
    out = {}
    for m, arm in summary["arms"].items():
        if m == ref:
            continue
        e = (matched.get("arms") or {}).get(m, {})
        fl = summary.get("flips", {}).get(m, {})
        lat = {}
        for k in map(str, J1_PEOPLE):
            for form in ("per_person_calls", "one_call"):
                c, n = base.get("latency_s", {}).get(k, {}).get(form, {}), arm.get("latency_s", {}).get(k, {}).get(form, {})
                lat[f"{k}_{form}"] = _not_above(c, n)
        be, ae = base.get("engine_mib"), arm.get("engine_mib")
        checks = {"flips": fl["flips"] <= rule["max_flips"] if "flips" in fl else None,
                  "tp": e["tp"] >= rule["min_tp"] if "tp" in e else None,
                  "hits": e["hits"] >= rule["min_hits"] if "hits" in e else None,
                  "wrong_person": e["wrong_person"] <= rule["max_wrong_person"] if "wrong_person" in e else None,
                  "tick_auc": arm["tick_auc"] >= rule["min_tick_auc"] if arm.get("tick_auc") is not None else None,
                  "latency": None if None in lat.values() else all(lat.values()),
                  "memory": be - ae >= rule["min_memory_saving_mib"] if be is not None and ae is not None else None}
        out[m] = {"checks": checks, "latency_detail": lat, "flips": fl.get("flips"), "tp": e.get("tp"), "hits": e.get("hits"),
                  "wrong_person": e.get("wrong_person"), "matched_cutoff": e.get("cutoff"), "tick_auc": arm.get("tick_auc"),
                  "engine_mib": ae, "bf16_engine_mib": be, "pass": all(v is True for v in checks.values())}
    return out


# ------------------------------------------------------------------ T273: re-tests T1 (BAC-8B FP8) and T3 (BAC-4B on keypoint crops)
# docs/REJECTIONS_T272.md section 3 ranks 1 and 3; docs/RETESTS_T273.md. Arms one after another in ONE L40S container (as J1): the BAC-4B
# BF16 control first (it sets the matched tick FP rate, M122: 0.081 at 0.8), then the arms. Every arm: BAC's own crop 1.6 (modal_attrib
# CROP_SCALE), 8 frames over 4 s (live_times), the A/B/C question (modal_attrib.question), phrase map v2, one call per tick with its
# people, prefix cache emptied. Rows: Volume /runs/t273/<stamp>/rows.jsonl; scored on the CPU with `t273-score`.
T273_DIR = f"{V}/runs/t273"
BAC8B_MERGED_DIR = "/models/bac8b_merged"          # merge_adapter("bac8b", ...) writes it (CPU)
BAC8B_FP8_DIR = "/models/bac8b_merged_fp8"         # quantize_copy of it: FP8_DYNAMIC W8A8, the J1 recipe (CPU)
T273_PHRASE_MAP = "configs/ava_phrases_v2.json"    # phrase map v2 (modal_judge_eval.PHRASE_MAP; M92 read 8B with v1)
T273_REF = "bac4b_v2"
T273_ARMS = {
    "bac4b_v2": {"test": "control", "path": MERGED_DIR, "quant": "none", "crop": "box"},
    "bac8b_fp8_v2": {"test": "T1", "path": BAC8B_FP8_DIR, "quant": "fp8_ckpt", "crop": "box"},
    # T275: J1's FP8 checkpoint on the same requests as the control (phrase map v2); J1 read it on the clips' own phrases
    "bac4b_fp8ckpt_v2": {"test": "J1v2", "path": MERGED_FP8_DIR, "quant": "fp8_ckpt", "crop": "box"},
    "bac4b_kp_v2": {"test": "T3", "path": MERGED_DIR, "quant": "none", "crop": "kp"},
}
T273_DEFAULT_ARMS = "bac4b_v2,bac8b_fp8_v2,bac4b_kp_v2"   # t273_judge_main's default (T273's run); T275's arm: --arms bac4b_fp8ckpt_v2
T273_THR = 0.8                 # the control's cutoff; the other arms are read at the cutoff matching its tick FP rate
T273_TIMEOUT_S = 3600
KP_GREY = 128                  # the value the neighbours' keypoint regions are set to (as the T249 grey-mask arm)
# Rules fixed in REJECTIONS_T272 section 3 before any run. Decision 41: TP >= 47, hits >= 24, wrong-person <= 7 at the matched FP rate.
D41_RULE = {"min_tp": 47, "min_hits": 24, "max_wrong_person": 7}
# T1 also: Decision 35 replacement (tick AUC >= 0.791 and TP > 43 at the matched FP rate) and memory: the 8B FP8 engine (fixed 4 GiB KV,
# as J1) inside the live plan's judge budget BAC_GIB (modal_live, 11.3 GiB). Then, outside this run, the 40-clip live check.
T1_RULE = {"min_tick_auc": 0.791, "tp_above": 43, **D41_RULE, "max_engine_mib": int(BAC_GIB * 1024)}
T273_COST = {"T1": "~40 GPU min, ~$1.30 at $1.95/h (REJECTIONS_T272 rank 1); live check +$1.30 if it passes",
             "T3": "~8 GPU min, ~$0.26 (POSE_REPLAY_T248 section 4)", "prepare": "CPU only: merge + FP8 copy of BAC-8B (two CPU containers)"}


def t273_arms(names: str) -> list[str]:
    """Comma list -> arm names in T273_ARMS order with the control first (it is always run: the matched rate comes from it)."""
    want = [n.strip() for n in names.split(",") if n.strip()]
    bad = [n for n in want if n not in T273_ARMS]
    if bad:
        raise ValueError(f"arms {bad}: choose from {', '.join(T273_ARMS)}")
    return [T273_REF] + [n for n in T273_ARMS if n in want and n != T273_REF]


def kp_key(t: float, pid) -> str:
    return f"{float(t):.3f}|{pid}"


def build_kp_plan(gts: dict, poses: dict) -> dict:
    """T3 crop plan from the stored T248 keypoints (no pose model in the container). gts / poses: {clip: gt json} / {clip: pose json of
    `pose_replay_t248.py extract`}. For every scored (tick, person) of clip_jobs and each of its 8 frame times: "crop" = the person's
    keypoint crop (`pose_replay_t248.kp_crop`: seen keypoints, hands half a forearm past the wrist, 10% pad) or None (the judge then uses
    the 1.6 box), "grey" = the keypoint crops of every other labelled person pose sees in that frame. Clip pixels."""
    import pose_replay_t248 as P  # lazy: it imports this module
    out: dict = {"clips": {}, "frames": 0, "frames_kp": 0}
    for name, gt in gts.items():
        pose = poses.get(name)
        if pose is None or not pose.get("frames"):
            continue
        assign = P.assign_frames(gt, pose)
        w, h = pose["w"], pose["h"]
        clip: dict = {}
        for t, pid in clip_jobs(gt):
            entries = []
            for x in [min(max(v, 0.0), float(gt["duration"])) for v in A.live_times(t)]:
                people = assign[P.frame_at(pose, x)]
                sk = people.get(str(pid))
                crop = P.kp_crop(sk, w, h) if sk else None
                grey = [g for g in (P.kp_crop(s, w, h) for k, s in sorted(people.items()) if k != str(pid)) if g]
                entries.append({"crop": [round(v, 1) for v in crop] if crop else None, "grey": [[round(v, 1) for v in g] for g in grey]})
                out["frames"] += 1
                out["frames_kp"] += crop is not None
            clip[kp_key(t, pid)] = entries
        out["clips"][name] = clip
    return out


def _int_box(b, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1 = max(0, math.floor(b[0])), max(0, math.floor(b[1]))
    x2, y2 = min(w, math.ceil(b[2])), min(h, math.ceil(b[3]))
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def kp_view(fr, entry: dict | None, box, w: int, h: int, scale: float = SCALE):
    """One frame of the T3 arm: the neighbours' keypoint regions set to KP_GREY, then cut to the person's keypoint crop; without one the
    1.6 box of `box` (crop_images' cut); without a box the full frame. Returns (pixels, "kp" | "box" | "full")."""
    import numpy as np
    img = np.array(fr, copy=True)
    for g in (entry or {}).get("grey", []):
        x1, y1, x2, y2 = _int_box(g, w, h)
        img[y1:y2, x1:x2] = KP_GREY
    if (entry or {}).get("crop"):
        (x1, y1, x2, y2), kind = _int_box(entry["crop"], w, h), "kp"
    elif box is not None:
        (x1, y1, x2, y2), kind = A.crop_box(box, w, h, scale), "box"
    else:
        return img, "full"
    return img[y1:y2, x1:x2], kind


def kp_crop_images(frames, fps, gt, pid, t: float, w: int, h: int, entries: list | None):
    """crop_images for the T3 arm: (images, boxes, frames cut to a keypoint crop). `entries`: the plan's 8 frame entries or None."""
    times = [min(max(x, 0.0), float(gt["duration"])) for x in A.live_times(t)]
    boxes = [A.person_box(gt, pid, x) for x in times]
    entries = entries or [None] * len(times)
    imgs, n_kp = [], 0
    for x, box, e in zip(times, boxes, entries, strict=True):
        fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
        cut, kind = kp_view(fr, e, box, w, h)
        n_kp += kind == "kp"
        imgs.append(A._resize_to_image(cut))
    return imgs, boxes, n_kp


def t273_requests(plan_volume: str, limit: int, proc, each_clip, crop: str = "box", phrase_map_text: str = "",
                  kp_plan: dict | None = None, cut=None) -> list:
    """dev_requests for one T273 arm: phrase map v2 (`modal_ava.phrase_for`, as run_parity), crop "box" (crop_images) or "kp"
    (kp_crop_images from the plan). Rows carry `kp_frames` (frames cut to a keypoint crop, of 8) on the kp arm.
    T294: `cut(vid, fps, gt, pid, t, w, h) -> (images, boxes, extra row fields)` replaces the crop when given."""
    pmap = json.loads(phrase_map_text) if phrase_map_text else None
    modal_ava = A._import_modal_ava() if pmap is not None else None
    pm_name = pathlib.Path(T273_PHRASE_MAP).name if pmap is not None else ""
    plan_clips = (kp_plan or {}).get("clips", {})
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    names = []
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
        vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
        h, w = vid[0].shape[:2]
        n_people = len(A.dense_people(gt))
        phrase = gt["target"]["phrase"] if pmap is None else modal_ava.phrase_for(gt["target"]["action"], pmap)
        ticks = []
        for t, pids in tick_groups(clip_jobs(gt)):
            items = []
            for pid in pids:
                n_kp, extra = None, {}
                if cut is not None:
                    imgs, boxes, extra = cut(vid, fps, gt, pid, t, w, h)
                elif crop == "kp":
                    imgs, boxes, n_kp = kp_crop_images(vid, fps, gt, pid, t, w, h, plan_clips.get(name, {}).get(kp_key(t, pid)))
                else:
                    imgs, boxes = crop_images(vid, fps, gt, pid, t, w, h)
                base = A.dense_row(name, gt, seg["film"], pid, n_people, t, SCALE, [0.0, 0.0, 0.0], boxes, w, h, 0.0, VIEW,
                                   MODEL_NAMES["none"], phrase, pm_name)
                base.update(extra)
                if n_kp is not None:
                    base["kp_frames"] = n_kp
                items.append((pid, make_request(proc, imgs, phrase), base))
            ticks.append((t, items))
        each_clip(name, ticks)
        names.append(name)
    return names


def t273_plan(stamp: str, arms: list[str], plan_volume: str = DEV_PLAN, limit: int = 0, kp_plan_info: dict | None = None) -> dict:
    """What t273_judge_main would run (--dry-run prints this)."""
    return {"dry_run": True, "function": "t273", "gpu": ARM_GPU, "timeout_s": T273_TIMEOUT_S, "plan_volume": plan_volume, "limit": limit,
            "arms": [{"name": n, **T273_ARMS[n]} for n in arms], "reference": T273_REF, "reference_threshold": T273_THR,
            "phrase_map": T273_PHRASE_MAP, "kv_cache_gib": J1_KV_GIB, "kp_plan": kp_plan_info, "rules": {"T1": T1_RULE, "T3": D41_RULE},
            "cost": {T273_ARMS[n]["test"]: T273_COST[T273_ARMS[n]["test"]] for n in arms if T273_ARMS[n]["test"] in T273_COST},
            "output": f"Volume {A.VOLUME}: /runs/t273/{stamp}/ (rows.jsonl, summary.json)",
            "score": "python-ml scripts/modal_bac_vllm.py t273-score <rows.jsonl> --summary <summary.json>"}


def _t273_arm(name: str, plan_volume: str, limit: int, rows_path, engine_factory, walk, gpu_used, phrase_map_text: str,
              kp_plan: dict | None) -> tuple[list, dict]:
    """One T273 arm: engine on the arm's folder, every dev tick (one call per tick, prefix cache emptied), latency, engine stopped."""
    cfg = T273_ARMS[name]
    mem = {"before_load": gpu_used()}
    llm, sampling, ids, proc, load_s = engine_factory(cfg["quant"], kv_cache_gib=J1_KV_GIB, path=f"{V}{cfg['path']}")
    mem["after_load"] = gpu_used()
    rows, pool = [], []

    def each_clip(clip, ticks):
        new = []
        for _, items in ticks:
            res, dt = score_fresh(llm, sampling, [r for _, r, _ in items], ids)
            for (_pid, req, base), (lps, missing) in zip(items, res, strict=True):
                new.append({**score_row(base, lps, missing, cfg["quant"], name), "forward_s": round(dt / len(items), 3)})
                if len(pool) < POOL_MAX:
                    pool.append(req)
        A.append_rows(rows_path, new)
        rows.extend(new)
        print(f"[t273 {name}] {clip}: {len(new)} rows; total {len(rows)}", flush=True)

    clips = walk(plan_volume, limit, proc, each_clip, cfg["crop"], phrase_map_text, kp_plan)
    lat = people_latency(llm, sampling, ids, pool, J1_PEOPLE, BENCH_WARMUP, BENCH_CALLS)
    mem["after_bench"] = gpu_used()
    stop_engine(llm)
    used = [x for x in (mem["after_load"], mem["after_bench"]) if x is not None]
    eng = max(used) - mem["before_load"] if used and mem["before_load"] is not None else None
    kp = [r["kp_frames"] for r in rows if r.get("kp_frames") is not None]
    return rows, {"model": name, **cfg, "clips": len(clips), "rows": len(rows),
                  "rows_missing_letter": sum(bool(r["missing_letters"]) for r in rows), "tick_auc": tick_auc(rows),
                  "engine_load_s": load_s, "latency_s": lat, "gpu_used_mib": mem, "engine_mib": eng,
                  "kp_frames": {"frames": 8 * len(kp), "cut_to_kp": sum(kp)} if kp else None}


def run_t273(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, arms=None, phrase_map_text: str = "",
             kp_plan_text: str = "", commit=lambda: None, engine_factory=None, walk=t273_requests, gpu_used=None,
             settle=memory_returned) -> dict:
    """T273 arms in this container, control first. `engine_factory` / `walk` / `gpu_used` / `settle`: test seams. The kp arm needs the
    crop plan (`t273-kp-plan`); an arm whose memory is not returned stops the run, as in run_j1."""
    arms = list(arms or t273_arms(",".join(T273_ARMS)))
    if arms[0] != T273_REF:
        raise ValueError(f"the control {T273_REF} must run first (arms {arms})")
    kp_plan = json.loads(kp_plan_text) if kp_plan_text else None
    if any(T273_ARMS[a]["crop"] == "kp" for a in arms) and not (kp_plan or {}).get("clips"):
        raise ValueError("the keypoint-crop arm needs the crop plan: python-ml scripts/modal_bac_vllm.py t273-kp-plan ...")
    engine_factory = engine_factory or make_engine
    gpu_used = gpu_used or _gpu_used_mib
    out_dir = pathlib.Path(T273_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    summ: dict = {"test": "T273 T1/T3", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN, "plan": plan_volume, "limit": limit,
                  "phrase_map": T273_PHRASE_MAP if phrase_map_text else "", "kv_cache_gib": J1_KV_GIB, "rules": {"T1": T1_RULE, "T3": D41_RULE},
                  "rows_file": f"/runs/t273/{stamp}/rows.jsonl", "gpu_total_mib": _gpu_total_mib(), "arms": {},
                  "memory_note": "nvidia-smi memory.used of the device; engine_mib = max(after_load, after_bench) - before_load"}
    for name in arms:
        before = gpu_used()
        _rows, info = _t273_arm(name, plan_volume, limit, rows_path, engine_factory, walk, gpu_used, phrase_map_text, kp_plan)
        info["freed"] = settle(before, gpu_used)
        summ["arms"][name] = info
        commit()
        if info["freed"]["returned"] is False:
            summ["stopped"] = f"{name}: device memory not returned ({info['freed']}); later arms not run"
            break
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


def _checks_pass(checks: dict) -> bool:
    return all(v is True for v in checks.values())


def d41_checks(e: dict, rule: dict = D41_RULE) -> dict:
    """Decision 41 on one matched entry (modal_judge_eval.matched_report arm): True / False / None (not scored)."""
    return {"d41_tp": e["tp"] >= rule["min_tp"] if "tp" in e else None,
            "d41_hits": e["hits"] >= rule["min_hits"] if "hits" in e else None,
            "d41_wrong_person": e["wrong_person"] <= rule["max_wrong_person"] if "wrong_person" in e else None}


def t1_verdict(e: dict, tick_auc_v, engine_mib, rule: dict = T1_RULE) -> dict:
    """T1: Decision 35 replacement (tick AUC, TP above the control's at the matched rate), Decision 41, memory in the live budget."""
    checks = {"d35_tick_auc": tick_auc_v >= rule["min_tick_auc"] if tick_auc_v is not None else None,
              "d35_tp": e["tp"] > rule["tp_above"] if "tp" in e else None, **d41_checks(e, rule),
              "memory": engine_mib <= rule["max_engine_mib"] if engine_mib is not None else None}
    return {"checks": checks, "pass": _checks_pass(checks),
            "next": "40-clip live check (wrong-person <= ref + 1, hits >= ref - 1)" if _checks_pass(checks) else None}


def t3_verdict(e: dict) -> dict:
    checks = d41_checks(e)
    return {"checks": checks, "pass": _checks_pass(checks)}


def flip_directions(rows: list[dict], ref_model: str, model: str, thr: float = FLIP_THR) -> dict:
    """Decision flips of `model` against `ref_model` at `thr` by direction: up = ref below thr, arm at or above; down = the reverse."""
    arms = by_arm(rows)
    a, b = arms.get(ref_model, {}), arms.get(model, {})
    keys = set(a) & set(b)
    up = sum(1 for k in keys if a[k]["p_yes"] < thr <= b[k]["p_yes"])
    down = sum(1 for k in keys if b[k]["p_yes"] < thr <= a[k]["p_yes"])
    return {"flips_up": up, "flips_down": down}


def _lower(cur: dict, new: dict) -> bool | None:
    """T275: new p50 and p95 both strictly below cur's (latency_stats dicts); None when either is not measured."""
    if not cur.get("n") or not new.get("n"):
        return None
    return new["p50_s"] < cur["p50_s"] and new["p95_s"] < cur["p95_s"]


def j1v2_verdict(e: dict, flips: dict, tick_auc_v, arm: dict, ref_arm: dict, rule: dict = J1_RULE) -> dict:
    """T275: J1's rule for the FP8 checkpoint against the bac4b_v2 control of the same run. e: matched_report entry; flips: flip_report
    (+ flip_directions) at FLIP_THR; arm / ref_arm: the summary's arm entries (engine_mib, latency_s). Latency: one call at 1 and 4
    people, p50 and p95 both lower than the control's."""
    lat = {}
    for k in map(str, J1_PEOPLE):
        c = ref_arm.get("latency_s", {}).get(k, {}).get("one_call", {})
        n = arm.get("latency_s", {}).get(k, {}).get("one_call", {})
        lat[f"{k}_one_call"] = _lower(c, n)
    be, ae = ref_arm.get("engine_mib"), arm.get("engine_mib")
    saving = be - ae if be is not None and ae is not None else None
    checks = {"flips": flips["flips"] <= rule["max_flips"] if "flips" in flips else None,
              "tp": e["tp"] >= rule["min_tp"] if "tp" in e else None,
              "hits": e["hits"] >= rule["min_hits"] if "hits" in e else None,
              "wrong_person": e["wrong_person"] <= rule["max_wrong_person"] if "wrong_person" in e else None,
              "tick_auc": tick_auc_v >= rule["min_tick_auc"] if tick_auc_v is not None else None,
              "memory": saving >= rule["min_memory_saving_mib"] if saving is not None else None,
              "latency": None if None in lat.values() else all(lat.values())}
    return {"checks": checks, "pass": _checks_pass(checks), "latency_detail": lat,
            "values": {"flips": flips.get("flips"), "flips_up": flips.get("flips_up"), "flips_down": flips.get("flips_down"),
                       "tp": e.get("tp"), "hits": e.get("hits"), "wrong_person": e.get("wrong_person"), "false": e.get("false"),
                       "tick_auc": tick_auc_v, "engine_mib": ae, "control_engine_mib": be, "memory_saving_mib": saving}}


def t273_report(rows: list[dict], summary: dict | None = None, ref: str = T273_REF, thr: float = T273_THR) -> dict:
    """The matched-rate table (modal_judge_eval.matched_report with the control as reference) and the T1 / T3 verdicts."""
    import modal_judge_eval as J  # lazy: it imports this module
    models = by_arm(rows)
    if ref not in models:
        raise ValueError(f"{ref}: no rows (the control sets the matched rate)")
    matched = J.matched_report(models, {m: thr for m in models}, ref)
    arms = (summary or {}).get("arms", {})
    out: dict = {"matched": matched, "tick_auc": {m: tick_auc(list(v.values())) for m, v in models.items()}, "verdicts": {}}
    for m, e in matched["arms"].items():
        test = T273_ARMS.get(m, {}).get("test")
        if test == "T1":
            out["verdicts"][m] = {"test": "T1", **t1_verdict(e, out["tick_auc"][m], arms.get(m, {}).get("engine_mib"))}
        elif test == "T3":
            out["verdicts"][m] = {"test": "T3", **t3_verdict(e)}
        elif test == "J1v2":
            fl = {**flips_against(rows, ref, m, FLIP_THR), **flip_directions(rows, ref, m, FLIP_THR)}
            out["verdicts"][m] = {"test": "J1v2", **j1v2_verdict(e, fl, out["tick_auc"][m], arms.get(m, {}), arms.get(ref, {}))}
    return out


def format_t273(rep: dict) -> str:
    m = rep["matched"]
    lines = [f"reference {m['ref']} at {m['ref_threshold']}: tick FP rate {m['ref_fpr']:.3f} (M122 control: 0.081, TP 43)",
             "arm | cutoff | TP/pos | FP rate | hits/clips | wrong-person | false | tick AUC"]
    for name, e in m["arms"].items():
        auc = rep["tick_auc"].get(name)
        lines.append(f"{name} | {e['cutoff']:.3f} | {e['tp']}/{e['positives']} | {e['fpr']:.3f} | {e['hits']}/{e['clips']} | "
                     f"{e['wrong_person']} | {e['false']} | {'n/a' if auc is None else f'{auc:.3f}'}")
    for name, v in rep["verdicts"].items():
        if v["test"] == "J1v2":          # T275: every check printed with its value
            x = v["values"]
            shown = {"flips": f"{x['flips']} (up {x['flips_up']}, down {x['flips_down']}; rule <= {J1_RULE['max_flips']})",
                     "tp": f"{x['tp']} (>= {J1_RULE['min_tp']})", "hits": f"{x['hits']} (>= {J1_RULE['min_hits']})",
                     "wrong_person": f"{x['wrong_person']} (<= {J1_RULE['max_wrong_person']}); false {x['false']}",
                     "tick_auc": f"{x['tick_auc']} (>= {J1_RULE['min_tick_auc']})",
                     "memory": f"saving {x['memory_saving_mib']} MiB (>= {J1_RULE['min_memory_saving_mib']})",
                     "latency": ", ".join(f"{k} {d}" for k, d in v["latency_detail"].items()) + " (one call p50 and p95 lower)"}
            for k, ok in v["checks"].items():
                lines.append(f"  J1v2 {name} {k}: {'n/a' if ok is None else ('ok' if ok else 'NOT MET')} - {shown[k]}")
        failed = [k for k, x in v["checks"].items() if x is not True]
        lines.append(f"{v['test']} {name}: {'PASS' if v['pass'] else 'FAIL'}" + (f" (not met or not measured: {', '.join(failed)})" if failed else "")
                     + (f"; next: {v['next']}" if v.get("next") else ""))
    return "\n".join(lines)


def t273_score(rows_path: str, summary_path: str = "") -> dict:
    rows = A.read_rows(pathlib.Path(rows_path))
    summary = json.loads(pathlib.Path(summary_path).read_text()) if summary_path else None
    rep = t273_report(rows, summary)
    print(format_t273(rep))
    return rep


def t273_kp_plan(clips_dir: str, pose_dir: str, out_path: str, plan_path: str = "") -> dict:
    """CPU: the T3 crop plan from the dev clips' gt json and the T248 pose files, written to out_path (passed to the GPU run as text)."""
    names = sorted(dev_clips(pathlib.Path(plan_path).read_text())) if plan_path else sorted(p.stem for p in pathlib.Path(clips_dir).glob("*.mp4"))
    gts, poses, missing = {}, {}, []
    for n in names:
        gts[n] = json.loads((pathlib.Path(clips_dir) / f"{n}.json").read_text())
        p = pathlib.Path(pose_dir) / f"{n}.json"
        if p.exists():
            poses[n] = json.loads(p.read_text())
        else:
            missing.append(n)
    plan = build_kp_plan(gts, poses)
    plan["missing_pose"] = missing
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text(json.dumps(plan))
    print(f"kp plan: {len(plan['clips'])} clips, {plan['frames_kp']}/{plan['frames']} frames with a keypoint crop, "
          f"no pose file: {len(missing)} -> {out_path}")
    return plan


# ------------------------------------------------------------------ T287: arm bac4b_objx (object-expanded crop)
# tickets/T287.md step 3, docs/OBJECTS_T287.md. The object links come from scripts/modal_objects_t287.py `objects_main` (YOLOE-26s text
# prompts, linked to the labelled people per frame): Volume /runs/t287/<stamp>/links.json, {"clips": {clip: {kp_key(t, pid): 8 lists of
# linked objects}}}. A person-tick with a linked object in >= OBJX_MIN_FRAMES of its 8 frames gets, per frame, the union of the 1.6 crop
# and that frame's linked object boxes (clipped to the frame); every other person-tick gets exactly bac4b_v2's crop. Same question,
# phrase map v2, 448 px resize. ONE engine, loaded from the FP8 checkpoint (T287 Update 2, project rule tickets/T296.md: fp8_ckpt =
# MERGED_FP8_DIR, T269 llm-compressor FP8_DYNAMIC; not BF16): every tick is scored as bac4b_v2 (one call per tick with its people,
# prefix cache emptied); a tick with a changed person is called again with the objx crops of the same people. The objx rows of ticks
# without a change are copies of the control rows. The paired comparison is objx against this run's own FP8 control.
T287_DIR = f"{V}/runs/t287"
T287_REF, T287_ARM = T273_REF, "bac4b_objx"
T287_QUANT = "fp8_ckpt"
OBJX_MIN_FRAMES = 2
T287_TIMEOUT_S = 1800
T287_MINUTES = "~5 L40S min: engine load ~1.8 (M173: 105 s), 200 control calls ~1.5, the changed ticks again ~1, image start ~1"


def objx_crop_boxes(entries: list | None, boxes: list, w: int, h: int, scale: float = SCALE,
                    min_frames: int = OBJX_MIN_FRAMES) -> tuple[list | None, int]:
    """Per-frame crop of one person-tick of the objx arm. entries: per frame the linked objects ({"box": [x1, y1, x2, y2], ...}) or None;
    boxes: the person's GT box per frame. Returns (None, n) when fewer than `min_frames` frames have a linked object (the row keeps
    bac4b_v2's crop), else ([int (x1, y1, x2, y2) or None per frame], n): the 1.6 crop united with the frame's object boxes, clipped;
    None where the person has no box (crop_images then uses the full frame)."""
    entries = entries or [None] * len(boxes)
    n = sum(1 for e in entries if e)
    if n < min_frames:
        return None, n
    out = []
    for e, box in zip(entries, boxes, strict=True):
        if box is None:
            out.append(None)
            continue
        x1, y1, x2, y2 = A.crop_box(box, w, h, scale)
        for o in e or []:
            b = o["box"]
            x1, y1, x2, y2 = min(x1, b[0]), min(y1, b[1]), max(x2, b[2]), max(y2, b[3])
        out.append(_int_box((x1, y1, x2, y2), w, h))
    return out, n


def objx_crop_images(frames, fps, gt, pid, t: float, w: int, h: int, entries: list | None):
    """crop_images for the objx arm: (images, boxes, frames with a linked object, changed). Unchanged rows are crop_images' own output."""
    times = [min(max(x, 0.0), float(gt["duration"])) for x in A.live_times(t)]
    boxes = [A.person_box(gt, pid, x) for x in times]
    cuts, n = objx_crop_boxes(entries, boxes, w, h)
    if cuts is None:
        imgs, boxes = crop_images(frames, fps, gt, pid, t, w, h)
        return imgs, boxes, n, False
    imgs = []
    for x, c in zip(times, cuts, strict=True):
        fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
        if c is not None:
            fr = fr[c[1]:c[3], c[0]:c[2]]
        imgs.append(A._resize_to_image(fr))
    return imgs, boxes, n, True


def t287_requests(plan_volume: str, limit: int, proc, each_clip, phrase_map_text: str, links: dict) -> list:
    """The dev walk of t273_requests (phrase map v2, clip_jobs ticks) with two requests per person: bac4b_v2's crop and the objx crop
    (None when the row is unchanged). each_clip(name, [(t, [(pid, control request, objx request or None, base row)])])."""
    pmap = json.loads(phrase_map_text)
    modal_ava = A._import_modal_ava()
    pm_name = pathlib.Path(T273_PHRASE_MAP).name
    clips = links.get("clips", {})
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    names = []
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
        vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
        h, w = vid[0].shape[:2]
        n_people = len(A.dense_people(gt))
        phrase = modal_ava.phrase_for(gt["target"]["action"], pmap)
        ticks = []
        for t, pids in tick_groups(clip_jobs(gt)):
            items = []
            for pid in pids:
                imgs, boxes = crop_images(vid, fps, gt, pid, t, w, h)
                o_imgs, _, n_obj, changed = objx_crop_images(vid, fps, gt, pid, t, w, h, clips.get(name, {}).get(kp_key(t, pid)))
                base = A.dense_row(name, gt, seg["film"], pid, n_people, t, SCALE, [0.0, 0.0, 0.0], boxes, w, h, 0.0, VIEW,
                                   MODEL_NAMES[T287_QUANT], phrase, pm_name)
                base["objx_frames"], base["objx_changed"], base["quant"] = n_obj, changed, T287_QUANT
                items.append((pid, make_request(proc, imgs, phrase), make_request(proc, o_imgs, phrase) if changed else None, base))
            ticks.append((t, items))
        each_clip(name, ticks)
        names.append(name)
    return names


def t287_plan(stamp: str, plan_volume: str = DEV_PLAN, limit: int = 0) -> dict:
    """What t287_objx_main would run (--dry-run prints this)."""
    return {"dry_run": True, "function": "t287_objx", "gpu": ARM_GPU, "timeout_s": T287_TIMEOUT_S, "plan_volume": plan_volume,
            "limit": limit, "arms": [T287_REF, T287_ARM], "engine": MERGED_FP8_DIR, "quant": T287_QUANT, "phrase_map": T273_PHRASE_MAP,
            "min_frames": OBJX_MIN_FRAMES,
            "links": f"Volume {A.VOLUME}: /runs/t287/{stamp}/links.json (objects_main of scripts/modal_objects_t287.py)",
            "output": f"Volume {A.VOLUME}: /runs/t287/{stamp}/objx/ (rows.jsonl, summary.json)", "estimate": T287_MINUTES,
            "score": "python-ml scripts/modal_objects_t287.py score --rows <objx rows.jsonl> --links <links.json> --hands <hand_ticks.json> "
                     "(events.py / Decision 53 against the stored M172 control)"}


def run_t287(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, phrase_map_text: str = "", links_text: str = "",
             commit=lambda: None, engine_factory=None, walk=t287_requests, gpu_used=None) -> dict:
    """The control and the objx arm on one engine (see the section comment). `engine_factory` / `walk` / `gpu_used`: test seams."""
    links = json.loads(links_text) if links_text else {}
    if not links.get("clips"):
        raise ValueError("the objx arm needs the object links: modal run scripts/modal_objects_t287.py::objects_main --stamp <stamp>")
    engine_factory = engine_factory or make_engine
    gpu_used = gpu_used or _gpu_used_mib
    out_dir = pathlib.Path(T287_DIR) / stamp / "objx"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    mem = {"before_load": gpu_used()}
    llm, sampling, ids, proc, load_s = engine_factory(T287_QUANT, kv_cache_gib=J1_KV_GIB, path=model_path(T287_QUANT))
    mem["after_load"] = gpu_used()
    counts = {"rows": 0, "changed": 0, "ticks": 0, "ticks_rescored": 0, "calls_s": []}
    same_diff: list[float] = []       # |p_objx - p_control| of the unchanged people of re-scored ticks (batch noise)

    def each_clip(clip, ticks):
        new = []
        for _, items in ticks:
            res, dt = score_fresh(llm, sampling, [c for _, c, _, _ in items], ids)
            ctrl = [{**score_row(base, lps, miss, T287_QUANT, T287_REF), "forward_s": round(dt / len(items), 3)}
                    for (_, _, _, base), (lps, miss) in zip(items, res, strict=True)]
            counts["ticks"] += 1
            counts["calls_s"].append(dt)
            if any(o is not None for _, _, o, _ in items):
                res2, dt2 = score_fresh(llm, sampling, [o if o is not None else c for _, c, o, _ in items], ids)
                objx = [{**score_row(base, lps, miss, T287_QUANT, T287_ARM), "forward_s": round(dt2 / len(items), 3)}
                        for (_, _, _, base), (lps, miss) in zip(items, res2, strict=True)]
                same_diff.extend(abs(a["p_yes"] - b["p_yes"]) for a, b in zip(objx, ctrl, strict=True) if not a["objx_changed"])
                counts["ticks_rescored"] += 1
            else:
                objx = [{**r, "model": T287_ARM} for r in ctrl]
            counts["changed"] += sum(r["objx_changed"] for r in objx)
            new.extend(ctrl + objx)
        A.append_rows(rows_path, new)
        counts["rows"] += len(new)
        commit()
        print(f"[t287 objx] {clip}: {len(new)} rows; total {counts['rows']}", flush=True)

    clips = walk(plan_volume, limit, proc, each_clip, phrase_map_text, links)
    mem["after_run"] = gpu_used()
    stop_engine(llm)
    used = [x for x in (mem["after_load"], mem["after_run"]) if x is not None]
    summ = {"test": "T287 bac4b_objx", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN, "quant": T287_QUANT,
            "engine": MERGED_FP8_DIR, "plan": plan_volume, "limit": limit,
            "phrase_map": T273_PHRASE_MAP, "min_frames": OBJX_MIN_FRAMES, "arms": [T287_REF, T287_ARM], "clips": len(clips),
            "rows_per_arm": counts["rows"] // 2, "rows_changed": counts["changed"], "ticks": counts["ticks"],
            "ticks_rescored": counts["ticks_rescored"], "control_call_s": latency_stats(counts["calls_s"]),
            "unchanged_in_rescored": {"n": len(same_diff), "max_abs_dp": max(same_diff) if same_diff else None},
            "engine_load_s": load_s, "gpu_used_mib": mem, "gpu_total_mib": _gpu_total_mib(),
            "engine_mib": max(used) - mem["before_load"] if used and mem["before_load"] is not None else None,
            "rows_file": f"/runs/t287/{stamp}/objx/rows.jsonl"}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


# ------------------------------------------------------------------ T285: BAC-4B / BAC-8B in their intended use ("who" arms)
# Full frames with FACE boxes drawn and listed per label P1..Pn (FVB+FTC), the "Who ...?" identity question, a JSON answer with a label
# or UNIDENTIFIED. Source of truth: the BAC repo cloned at logs/t285/ref/bac (momentslab/beyond-anonymous-captions, HEAD 26 Nov 2026);
# file:line of every copied constant below. Rows: Volume /runs/t285/<stamp>/rows.jsonl; scored on the CPU with `who-score`.
# The face boxes come from the live detector (src/secondlook/watch/face.py FaceDetector, YuNet models/face/yunet_2023mar.onnx, settings
# configs/face.yaml: the weights the live image loads, scripts/modal_live.py WEIGHTS) run on the CPU here (`who-face-plan`), passed to
# the GPU run as text like T273's keypoint plan.
WHO_QA_PROMPT = """[Task]

Answer ONE identity-focused question about the video clip.

You are viewing multiple frames sampled chronologically from the same clip.

Use the provided person locations and names to determine which visible person the question refers to.

Do NOT generate a caption.

[Input Grounding Information]

{input_boxes_string}

[Identity Question]

{questions_string}

[Instructions]

Identify the visible person described by the question using the entire clip.

Then determine whether that person corresponds to one of the provided names.

- If yes, answer with the EXACT provided name.
- If the person is visible but has NO provided name, answer exactly: UNIDENTIFIED.

IMPORTANT: identity annotations are partial. Not every visible person has a provided name.

Do NOT force an unnamed person to match one of the provided identities.

Do NOT choose a provided name simply because it is the closest, most prominent, or most plausible person.

The question may refer to a visible:
- appearance or clothing,
- position,
- posture,
- action,
- object association,
- spatial relationship,
- or interaction.

Use evidence across all frames when necessary.

For relational questions, answer the person being asked for, not merely the person whose name appears in the question.

Use ONLY the provided names or UNIDENTIFIED.

Never invent, modify, abbreviate, or infer a name.

Do not use external knowledge about actors, characters, movies, or real-world identities.

[Strict Constraints]

1. Answer the question with exactly ONE answer.
2. The answer must be either an exact provided name or UNIDENTIFIED.
3. Use UNIDENTIFIED only when the queried visible person has no provided identity.
4. Never force an unnamed person to a provided name.
5. Never generate a caption or explanation.
6. Preserve the question ID exactly.
7. Output only valid JSON.

[Output Format]

{
  "answers": [
    {
      "id": "Q1",
      "answer": "Exact Provided Name"
    }
  ]
}

[Silent Verification]

Before answering, verify that:

✓ the queried person was identified visually before assigning a name;
✓ an unnamed person is returned as UNIDENTIFIED;
✓ no unnamed person was forced to a provided identity;
✓ no identity swap occurred;
✓ the answer exactly matches a provided name or is UNIDENTIFIED;
✓ the output is valid JSON.

Output:
"""                                                     # src/prompts.py:153-238 IDENTITY_QA_PROMPT, verbatim
WHO_SYSTEM_PROMPT = "You are a helpful assistant."      # src/finetune/dataset.py:25 (training messages, line 129)
WHO_USE_SYSTEM = False         # BAC's QA inference (scripts/run.py:209-235 -> src/grounding/generate.py:106-121) sends NO system message
WHO_BBOX_COLORS = ((0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (128, 0, 255),
                   (255, 128, 0))                      # src/grounding/annotate.py:11-20 BBOX_COLORS (RGB), per label in first-seen order (91-101)
WHO_FACE_P_K, WHO_BODY_P_K = 190, 650                   # annotate.py:38-39 (env defaults): P-label scale = clamp(box h / K, 0.4, 3.0)
WHO_P_SCALE = (0.4, 3.0)                                # annotate.py:46
WHO_LABEL_PAD = 5                                       # annotate.py:67, label spots of _find_non_overlapping_position
WHO_TEXT_RGB = (255, 255, 255)                          # annotate.py:157: white text on a filled box-coloured rectangle (155)
WHO_MIN_PIXELS = 128 * 32 * 32                          # src/config.py:3 MIN_PIXELS (131072) per image
WHO_MAX_PIXELS = 512 * 32 * 32                          # src/config.py:4 MAX_IMAGE_PIXELS (524288) per image
WHO_MAX_NEW_TOKENS = 256                                # src/config.py:7 QA_MAX_NEW_TOKENS (greedy here; BAC samples at T 0.2)
WHO_N_FRAMES = 8                                        # paper 2.1 "we uniformly sample 8 frames"; one {"type": "image"} each (generate.py:106-116)
WHO_UNIDENTIFIED = "UNIDENTIFIED"                       # src/prompts.py:178
WHO_BOXES_HEAD = "Named people visible in this clip:\n"  # src/grounding/generate.py:179
WHO_NO_BOXES = "(No named-person annotations available.)"  # generate.py:178
WHO_QID = "Q1"                                          # questions_string "{id}: {question}" (src/grounding/one_prompt.py:65-73)
WHO_SOURCES = ("face", "body")
T285_DIR = f"{V}/runs/t285"
T285_REF = "bac4b_v2"          # M172 control (crop 1.6, A/B/C, phrase map v2): its rows set the matched tick FP rate
T285_REF_THR = 0.8
# arm -> folder on the Volume, BAC size, box source. Engine order: arms on the same folder share one engine (4B first, then 8B).
T285_ARMS = {
    "who4_face": {"path": MERGED_DIR, "bac": "4b", "boxes": "face", "trained_form": True},
    "who4_body": {"path": MERGED_DIR, "bac": "4b", "boxes": "body", "trained_form": False},   # body boxes: outside the trained form
    "who8_face": {"path": BAC8B_MERGED_DIR, "bac": "8b", "boxes": "face", "trained_form": True},  # BF16 merge of T273 (merge8b)
}
T285_DEFAULT_ARMS = "who4_face,who8_face,who4_body"
T285_VETO_ARM = "who4_face"
WHO_VETO_MARGIN = 0.3          # Decision 52 suppression form: drop a crop alert when another person's `who` P is higher by >= this
WHO_MAX_MODEL_LEN = 8192       # 8 frames <= 512 merged tokens each (MAX_PIXELS / 32^2) + the ~700-token prompt and box text + answer
WHO_TIMEOUT_S = 3600
WHO_EPS = 1e-6                 # log-odds clamp of the fusion
WHO_ANSWER_RE = r'"answer"\s*:\s*"'
# Estimates (not measured): engine load ~3 min (4B) / ~4 min (8B BF16, ~17 GB from the Volume); ~200 tick requests of ~3.5k tokens per arm
T285_COST = {"who4_face": "~6 L40S min (container + 4B load + ~200 requests)", "who4_body": "~2 L40S min (same engine as who4_face)",
             "who8_face": "~8 L40S min (8B BF16 load + ~200 requests)", "total": "~16 L40S min, ~$0.52 at $1.95/h"}


def who_arms(names: str) -> list[str]:
    """Comma list -> arm names in T285_ARMS order (engine order)."""
    want = [n.strip() for n in names.split(",") if n.strip()]
    bad = [n for n in want if n not in T285_ARMS]
    if bad or not want:
        raise ValueError(f"arms {bad or want}: choose from {', '.join(T285_ARMS)}")
    return [n for n in T285_ARMS if n in want]


def who_box_1000(box, w: int, h: int) -> list[int]:
    """Pixel (x1, y1, x2, y2) -> [ymin, xmin, ymax, xmax] integers on 0-1000 (src/utils/bbox.py:39-46 bbox_pixels_to_1000)."""
    x1, y1, x2, y2 = box[:4]
    xmin = max(0, min(1000, round((x1 / w) * 1000)))
    ymin = max(0, min(1000, round((y1 / h) * 1000)))
    xmax = max(0, min(1000, round((x2 / w) * 1000)))
    ymax = max(0, min(1000, round((y2 / h) * 1000)))
    return [ymin, xmin, ymax, xmax]


def who_boxes_string(per_frame: list[dict], w: int, h: int) -> str:
    """generate.py:160-179 build_multiframe_boxes_string. per_frame: [{label: box}] in frame order (labels in P order); frames without a
    label are left out, numbering stays the frame's own (1-based)."""
    sections = []
    for order, boxes in enumerate(per_frame):
        if not boxes:
            continue
        lines = []
        for name, box in boxes.items():
            ymin, xmin, ymax, xmax = who_box_1000(box, w, h)
            lines.append(f"<ref>{name}</ref><box>[{ymin},{xmin},{ymax},{xmax}]</box>")
        sections.append(f"Frame {order + 1}:\n" + "\n".join(lines))
    if not sections:
        return WHO_NO_BOXES
    return WHO_BOXES_HEAD + "\n\n".join(sections)


def who_question(phrase: str) -> str:
    return f"Who {phrase}?"


def who_questions_string(phrase: str) -> str:
    """one_prompt.py:65-73 format_questions_string of the one question [{"id": "Q1", "question": "Who <phrase>?"}]."""
    return f"{WHO_QID}: {who_question(phrase).strip()}"


def who_prompt(boxes_string: str, phrase: str) -> str:
    """one_prompt.py:123-127: the two placeholders replaced (str.replace, not format: the template holds JSON braces)."""
    return WHO_QA_PROMPT.replace("{input_boxes_string}", boxes_string).replace("{questions_string}", who_questions_string(phrase))


def who_label_order(per_frame: list[dict]) -> dict:
    """{person: "P1".."Pn"} in first-seen frame order (src/utils/names.py assign_p_indices: first-seen order). Within one frame people are
    taken in str(id) order (BAC takes the shot JSON's list order; the target is NOT put first, unlike dense_people)."""
    out: dict = {}
    for boxes in per_frame:
        for pid in sorted(boxes, key=str):
            if pid not in out:
                out[pid] = f"P{len(out) + 1}"
    return out


def who_colors(labels) -> dict:
    """{label: RGB} in label order (annotate.py:91-101 build_name_color_map, cycling over the 8 colours)."""
    return {name: WHO_BBOX_COLORS[i % len(WHO_BBOX_COLORS)] for i, name in enumerate(labels)}


def who_p_scale(box, source: str) -> tuple[float, int]:
    """annotate.py:42-48 _bbox_proportional_p_scale: (font scale, text thickness) from the box height."""
    k = WHO_FACE_P_K if source == "face" else WHO_BODY_P_K
    scale = max(WHO_P_SCALE[0], min(WHO_P_SCALE[1], (box[3] - box[1]) / k))
    return scale, max(1, round(scale))


def who_label_rect(x: int, y: int, tw: int, th: int) -> tuple:
    """annotate.py:61-62 _compute_label_rect."""
    return x - 2, y - th - 2, x + tw + 2, y + 2


def who_label_spot(box, tw: int, th: int, placed: list, w: int, h: int) -> tuple[int, int]:
    """annotate.py:65-88 _find_non_overlapping_position: the first of 6 spots (upper-left first) whose label overlaps no placed label,
    else the one with the fewest overlaps."""
    x1, y1, x2, y2 = box
    pad = WHO_LABEL_PAD
    spots = [(x1 + pad, y1 + th + pad), (x2 - tw - pad, y1 + th + pad), (x1 + pad, y2 - pad), (x2 - tw - pad, y2 - pad),
             (x1 + pad, y1 - pad), (x2 - tw - pad, y1 - pad)]
    best, best_n = spots[0], math.inf
    for tx, ty in spots:
        tx = max(2, min(tx, w - tw - 2))
        ty = max(th + 2, min(ty, h - 2))
        r = who_label_rect(tx, ty, tw, th)
        n = sum(1 for p in placed if r[0] < p[2] and r[2] > p[0] and r[1] < p[3] and r[3] > p[1])
        if n == 0:
            return tx, ty
        if n < best_n:
            best, best_n = (tx, ty), n
    return best


def who_draw(rgb, boxes: dict, colors: dict, source: str):
    """annotate.py:104-160 create_annotated_image for P-index labels (compact, box-proportional scale): per label the box outline
    (thickness max(2, int(w / 500))), then a filled label rectangle in the box colour with the white label, cv2 HERSHEY_SIMPLEX, LINE_AA.
    rgb: HxWx3 uint8 RGB (BAC draws BGR colours on BGR frames, the same pixels). Returns a new array."""
    import cv2
    import numpy as np
    out = np.array(rgb, copy=True)
    h, w = out.shape[:2]
    thick = max(2, int(w / 500.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    placed: list = []
    for name, b in boxes.items():
        box = [round(float(v)) for v in b[:4]]
        color = tuple(int(c) for c in colors[name])
        scale, tthick = who_p_scale(box, source)
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), color, thick)
        (tw, th), _ = cv2.getTextSize(name, font, scale, tthick)
        tx, ty = who_label_spot(box, tw, th, placed, w, h)
        r = who_label_rect(tx, ty, tw, th)
        placed.append(r)
        cv2.rectangle(out, (r[0], r[1]), (r[2], r[3]), color, -1)
        cv2.putText(out, name, (tx, ty), font, scale, WHO_TEXT_RGB, tthick, cv2.LINE_AA)
    return out


def who_frame_index(x: float, fps: float, n: int) -> int:
    """The decoded frame of clip time x (crop_images' rule)."""
    return min(n - 1, max(0, round(x * fps)))


def who_tick_frames(gt: dict, t: float, fps: float, n: int) -> list[tuple[float, int]]:
    """(time, frame index) of the 8 frames of the tick ending at t: the live window, clamped to the clip (crop_images' times)."""
    return [(x, who_frame_index(x, fps, n)) for x in (min(max(v, 0.0), float(gt["duration"])) for v in A.live_times(t))]


def who_tick(gt: dict, people: list, t: float, fps: float, n_frames: int, w: int, h: int, source: str, faces: dict | None = None) -> dict:
    """Labels and boxes of one tick. source "face": per frame the detector's faces (faces = {str(frame index): [[x1, y1, x2, y2, score]]})
    assigned to the people's GT boxes (modal_attrib.assign_faces: centre inside the box and in its top FACE_UPPER = 45%, largest face
    first); a person with no face in any of the 8 frames gets no label (no_face). source "body": the GT boxes. Returns {"frames": [frame
    index], "per_frame": [{label: box}], "labels": {label: person}, "bodies": {person: [GT box per frame]}, "face_frames": {person: n}}."""
    if source not in WHO_SOURCES:
        raise ValueError(f"box source {source!r}: choose from {', '.join(WHO_SOURCES)}")
    tf = who_tick_frames(gt, t, fps, n_frames)
    bodies = {pid: [A.person_box(gt, pid, x) for x, _ in tf] for pid in people}
    per_person: list[dict] = []
    for i, (_, fi) in enumerate(tf):
        present = {pid: bodies[pid][i] for pid in people if bodies[pid][i] is not None}
        if source == "body":
            per_person.append(present)
        else:
            got = A.assign_faces([f[:4] for f in (faces or {}).get(str(fi), [])], present)
            per_person.append({pid: fb for pid, fb in got.items() if fb is not None})
    labels = who_label_order(per_person)
    per_frame = [{labels[p]: b for p, b in sorted(fr.items(), key=lambda kv: int(labels[kv[0]][1:]))} for fr in per_person]
    return {"t": t, "frames": [fi for _, fi in tf], "per_frame": per_frame, "labels": {lab: pid for pid, lab in labels.items()},
            "bodies": bodies, "face_frames": {pid: sum(pid in fr for fr in per_person) for pid in people} if source == "face" else None}


def who_images(vid, tick: dict, source: str) -> list:
    """The 8 full frames (native size, BAC's pixel bounds are applied by the processor) with the tick's labels drawn; frames without a
    label unannotated (prepare.py:151-153). PIL RGB."""
    from PIL import Image
    colors = who_colors(sorted(tick["labels"], key=lambda s: int(s[1:])))
    return [Image.fromarray(who_draw(vid[fi], boxes, colors, source) if boxes else vid[fi])
            for fi, boxes in zip(tick["frames"], tick["per_frame"], strict=True)]


def who_request(proc, imgs: list, prompt: str, system: bool = WHO_USE_SYSTEM) -> dict:
    """vLLM request: one {"type": "image"} per frame, then the prompt text, as one user turn (generate.py:106-121); no assistant text."""
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
    msgs = [{"role": "user", "content": content}]
    if system:
        msgs = [{"role": "system", "content": [{"type": "text", "text": WHO_SYSTEM_PROMPT}]}, *msgs]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return {"prompt": chat, "multi_modal_data": {"image": imgs}}


def who_parse_answer(text: str) -> str | None:
    """`answers[0].answer` of the generated JSON (stripped), else the first `"answer": "..."` value; None when neither is there."""
    import re
    try:
        return str(json.loads(text[text.index("{"): text.rindex("}") + 1])["answers"][0]["answer"]).strip()
    except (ValueError, KeyError, IndexError, TypeError):
        m = re.search(WHO_ANSWER_RE + r'([^"]*)"', text or "")
        return m.group(1).strip() if m else None


def who_positions(out) -> list[tuple[str, dict]]:
    """A vLLM CompletionOutput -> [(chosen token text, {candidate text: probability})] per generated position; candidates of the top
    LOGPROBS with the same text (different token ids) are summed."""
    res = []
    for tid, lpd in zip(out.token_ids, out.logprobs, strict=True):
        cands: dict = {}
        for lp in lpd.values():
            s = lp.decoded_token or ""
            cands[s] = cands.get(s, 0.0) + math.exp(lp.logprob)
        res.append((lpd[tid].decoded_token or "", cands))
    return res


def _who_consistent(text: str, cands: list[str]) -> list[str]:
    """Candidates the answer value `text` (what follows the opening quote so far) can still become. A closing quote ends the value."""
    if '"' in text:
        value = text.split('"', 1)[0]
        return [c for c in cands if c == value]
    return [c for c in cands if text and c.startswith(text)]


def who_label_probs(positions: list[tuple[str, dict]], labels: list[str]) -> dict:
    """Probability of each offered label and of UNIDENTIFIED where the answer value starts (the token after `"answer": "`).
    A token that fits one candidate gives it its probability; summed over every token form (text) of it. A token several candidates
    share (Qwen splits digits: "P1" is "P" + "1") is followed on the greedy path: its probability times the next position's (chain
    rule). A shared token off the greedy path has no next position: its probability is split evenly over its candidates ("uniform",
    its mass reported). rest = 1 - the candidates' total (other tokens, outside the top LOGPROBS). found False: no answer value."""
    import re
    cands = [*labels, WHO_UNIDENTIFIED]
    empty = {"found": False, "pos": None, "probs": {c: None for c in labels}, "p_un": None, "rest": None, "split": None,
             "uniform_mass": 0.0}
    texts = [c for c, _ in positions]
    full = "".join(texts)
    m = re.search(WHO_ANSWER_RE, full)
    if not m or m.end() >= len(full):
        return empty
    c, off, i = m.end(), 0, 0
    for i, s in enumerate(texts):
        if off <= c < off + len(s):
            break
        off += len(s)
    lead, start = full[off:c], i
    probs = {x: 0.0 for x in cands}
    uniform, mass, prefix, j = 0.0, 1.0, "", start
    while j < len(positions):
        chosen, top = positions[j]
        lead_j = lead if j == start else ""
        follow = None
        for s, p in top.items():
            if not s.startswith(lead_j):
                continue
            r = prefix + s[len(lead_j):]
            ok = _who_consistent(r, cands)
            if len(ok) == 1:
                probs[ok[0]] += mass * p
            elif len(ok) > 1 and s == chosen:
                follow = (r, mass * p)
            elif ok:
                uniform += mass * p
                for x in ok:
                    probs[x] += mass * p / len(ok)
        if follow is None:
            break
        prefix, mass = follow
        j += 1
        if j == len(positions):          # generation ended inside a shared prefix: split what is left evenly
            ok = _who_consistent(prefix, cands)
            uniform += mass
            for x in ok:
                probs[x] += mass / len(ok)
    total = sum(probs.values())
    rest = max(0.0, 1.0 - total)
    z = total + rest
    split = "uniform" if uniform > 0 else "exact"
    return {"found": True, "pos": start, "probs": {x: probs[x] / z for x in labels}, "p_un": probs[WHO_UNIDENTIFIED] / z,
            "rest": rest / z, "split": split, "uniform_mass": uniform}


def who_rows(name: str, gt: dict, film: str, people: list, tick: dict, res: dict | None, text: str | None, model: str, source: str,
             w: int, h: int, forward_s: float, phrase: str, pm_name: str) -> list[dict]:
    """dense_row per person of the tick + the who fields. p_yes = P(the person's label); None (missing, not zero) for a person without a
    label (no_face on the face arms) or when the answer position was not found; res None = no call (nobody labelled)."""
    inv = {pid: lab for lab, pid in tick["labels"].items()}
    found = bool(res and res["found"])
    out = []
    for pid in people:
        base = A.dense_row(name, gt, film, pid, len(people), tick["t"], None, [0.0, 0.0, 0.0], tick["bodies"][pid], w, h, forward_s,
                           f"who_{source}", model, phrase, pm_name)
        lab = inv.get(pid)
        base.update({"p_yes": res["probs"][lab] if found and lab is not None else None, "logit_a": None, "logit_b": None,
                     "logit_c": None, "box_source": source, "who_label": lab, "labels": dict(tick["labels"]),
                     "no_face": source == "face" and lab is None,
                     "face_frames": tick["face_frames"].get(pid, 0) if tick["face_frames"] is not None else None,
                     "who_answer": who_parse_answer(text) if text is not None else None, "who_text": text, "who_found": found,
                     "who_pos": res["pos"] if res else None, "who_split": res["split"] if res else None,
                     "who_uniform_mass": res["uniform_mass"] if res else None, "who_p_un": res["p_un"] if res else None,
                     "who_rest": res["rest"] if res else None, "who_probs": res["probs"] if res else None})
        out.append(base)
    return out


def who_face_coverage(gts: dict, face_plan: dict) -> dict:
    """Person-ticks (clip_jobs of the clips in `gts`) with a face assigned in at least one of their 8 frames."""
    n = got = 0
    for name, gt in gts.items():
        clip = face_plan.get("clips", {}).get(name)
        if clip is None:
            continue
        people = A.dense_people(gt)
        for t, _pids in tick_groups(clip_jobs(gt)):
            tick = who_tick(gt, people, t, clip["fps"], clip["n_frames"], clip["w"], clip["h"], "face", clip["faces"])
            n += len(people)
            got += len(tick["labels"])
    return {"person_ticks": n, "with_face": got, "share": got / n if n else None}


def who_face_plan(clips_dir: str, out_path: str, plan_path: str = "", detector=None) -> dict:
    """CPU: the live face detector on every frame a dev tick uses -> {"clips": {clip: {"fps", "n_frames", "w", "h", "faces":
    {str(frame index): [[x1, y1, x2, y2, score]]}}}, "detector": settings, "coverage"}, written to out_path."""
    import cv2
    names = sorted(dev_clips(pathlib.Path(plan_path).read_text())) if plan_path else sorted(
        p.stem for p in pathlib.Path(clips_dir).glob("*.mp4"))
    info: dict = {}
    if detector is None:
        import _path  # noqa: F401  (src/ on the path)
        from secondlook.watch import face as F
        cfg = F.load_cfg()
        d = cfg["detector"]
        weights = ROOT / cfg["models_dir"] / d["model"]
        detector = F.FaceDetector(weights, d["size"], d["score"], d["nms"], cfg["threads"])
        info = {"weights": str(weights.relative_to(ROOT)), "size": d["size"], "score": d["score"], "nms": d["nms"],
                "where": "full frame (assignment: modal_attrib.assign_faces, top 45% of the GT box)"}
    plan: dict = {"clips": {}, "detector": info}
    gts = {}
    for name in names:
        gt = json.loads((pathlib.Path(clips_dir) / f"{name}.json").read_text())
        vid, fps = A._frames(str(pathlib.Path(clips_dir) / f"{name}.mp4"))
        h, w = vid[0].shape[:2]
        used = sorted({fi for t in A.tick_times(float(gt["duration"])) for _, fi in who_tick_frames(gt, t, fps, len(vid))})
        faces = {}
        for fi in used:
            found = detector.detect(cv2.cvtColor(vid[fi], cv2.COLOR_RGB2BGR))
            faces[str(fi)] = [[round(float(v), 1) for v in f.box] + [round(float(f.score), 3)] for f in found]
        plan["clips"][name] = {"fps": fps, "n_frames": len(vid), "w": w, "h": h, "faces": faces}
        gts[name] = gt
    plan["coverage"] = who_face_coverage(gts, plan)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text(json.dumps(plan))
    print(f"face plan: {len(plan['clips'])} clips, coverage {json.dumps(plan['coverage'])} -> {out_path}")
    return plan


def who_plan(stamp: str, arms: list[str], plan_volume: str = DEV_PLAN, limit: int = 0, face_plan_info: dict | None = None) -> dict:
    """What who_main would run (--dry-run prints this)."""
    return {"dry_run": True, "function": "who", "gpu": ARM_GPU, "timeout_s": WHO_TIMEOUT_S, "plan_volume": plan_volume, "limit": limit,
            "arms": [{"name": n, **T285_ARMS[n]} for n in arms], "phrase_map": T273_PHRASE_MAP, "kv_cache_gib": J1_KV_GIB,
            "max_model_len": WHO_MAX_MODEL_LEN, "pixels": [WHO_MIN_PIXELS, WHO_MAX_PIXELS], "max_new_tokens": WHO_MAX_NEW_TOKENS,
            "logprobs": LOGPROBS, "face_plan": face_plan_info, "expected_rows_per_arm": "520 (every dev person-tick; missing p_yes "
            "for no_face)", "cost_estimate": {n: T285_COST[n] for n in arms} | {"total": T285_COST["total"]},
            "output": f"Volume {A.VOLUME}: /runs/t285/{stamp}/ (rows.jsonl, summary.json)",
            "score": "python-ml scripts/modal_bac_vllm.py who-score <rows.jsonl> --control logs/t273/judge_full/judge_full/rows.jsonl"}


def who_dry(out_dir: str, clips_dir: str = "logs/ava/clips_dev", face_plan_path: str = "logs/t285/face_plan.json",
            plan_path: str = "logs/ava/plan_dev.json") -> dict:
    """Local dry run on the first dev clip of the face plan: the tick with the most face labels, its full rendered prompt printed, its
    annotated frame with the most labels written as PNG (face arm, and the body arm's frame of the same tick). No model, no Modal."""
    import modal_ava
    names = sorted(dev_clips(pathlib.Path(plan_path).read_text())) if pathlib.Path(plan_path).exists() else sorted(
        p.stem for p in pathlib.Path(clips_dir).glob("*.mp4"))
    fp = pathlib.Path(face_plan_path)
    if not fp.exists():
        raise FileNotFoundError(f"{fp}: run `python-ml scripts/modal_bac_vllm.py who-face-plan {fp}` first")
    face_plan = json.loads(fp.read_text())
    pmap = json.loads((ROOT / T273_PHRASE_MAP).read_text())
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        clip = face_plan.get("clips", {}).get(name)
        if clip is None:
            continue
        gt = json.loads((pathlib.Path(clips_dir) / f"{name}.json").read_text())
        vid, fps = A._frames(str(pathlib.Path(clips_dir) / f"{name}.mp4"))
        h, w = vid[0].shape[:2]
        people = A.dense_people(gt)
        ticks = [who_tick(gt, people, t, fps, len(vid), w, h, "face", clip["faces"]) for t in A.tick_times(float(gt["duration"]))]
        best = max(ticks, key=lambda k: len(k["labels"]))
        if not best["labels"]:
            continue
        phrase = modal_ava.phrase_for(gt["target"]["action"], pmap)
        prompt = who_prompt(who_boxes_string(best["per_frame"], w, h), phrase)
        files = {}
        for source in WHO_SOURCES:
            tick = best if source == "face" else who_tick(gt, people, best["t"], fps, len(vid), w, h, "body")
            i = max(range(len(tick["per_frame"])), key=lambda k: len(tick["per_frame"][k]))
            img = who_images(vid, tick, source)[i]
            files[source] = str(out / f"{name}_t{best['t']:g}_frame{i + 1}_{source}.png")
            img.save(files[source])
        print(prompt)
        res = {"clip": name, "t": best["t"], "phrase": phrase, "labels": best["labels"], "frames": best["frames"], "png": files,
               "prompt_chars": len(prompt), "who_question": who_questions_string(phrase)}
        print(json.dumps(res, indent=1, default=str))
        return res
    raise RuntimeError("no dev clip with a face label in any tick (run who-face-plan first)")


def _who_engine(path: str, kv_cache_gib: float = J1_KV_GIB):
    """vLLM engine for the who arms on a merged folder: BAC's per-image pixel bounds, greedy, top-LOGPROBS log-probabilities."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    if not (pathlib.Path(path) / "config.json").exists():
        raise FileNotFoundError(f"{path}: no merged model (BAC-8B: t273_prepare_main merges it; the merge is skipped when present)")
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(path)
    size = {**dict(proc.image_processor.size), "shortest_edge": WHO_MIN_PIXELS, "longest_edge": WHO_MAX_PIXELS}
    llm = LLM(model=path, dtype="bfloat16", max_model_len=WHO_MAX_MODEL_LEN, gpu_memory_utilization=GPU_UTIL, max_num_seqs=MAX_NUM_SEQS,
              max_num_batched_tokens=WHO_MAX_MODEL_LEN, mm_processor_kwargs={"size": size},
              limit_mm_per_prompt={"image": WHO_N_FRAMES, "video": 1}, enable_prefix_caching=True, enforce_eager=False, seed=0,
              max_logprobs=LOGPROBS, kv_cache_memory_bytes=int(kv_cache_gib * 2**30))
    print(engine_line(llm, GPU_UTIL, MAX_NUM_SEQS, WHO_MAX_MODEL_LEN), flush=True)
    sampling = SamplingParams(max_tokens=WHO_MAX_NEW_TOKENS, temperature=0.0, logprobs=LOGPROBS)
    return llm, sampling, proc, round(time.time() - t0, 1)


def _who_load_clip(name: str):
    gt = json.loads(pathlib.Path(f"{A.CLIPS_DIR}/{name}.json").read_text())
    vid, fps = A._frames(f"{A.CLIPS_DIR}/{name}.mp4")
    return gt, vid, fps


def _who_arm(arm: str, engine, segs: list, rows_path, face_plan: dict, pmap: dict | None, load_clip) -> tuple[list, dict]:
    """One arm on a loaded engine: per dev clip, one request per tick with at least one label (all ticks of the clip in one generate,
    prefix cache emptied), rows per person."""
    cfg = T285_ARMS[arm]
    llm, sampling, proc, _ = engine
    modal_ava = A._import_modal_ava() if pmap is not None else None
    pm_name = pathlib.Path(T273_PHRASE_MAP).name if pmap is not None else ""
    rows, tokens, clip_s, missing_plan = [], [], {}, []
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        gt, vid, fps = load_clip(name)
        h, w = vid[0].shape[:2]
        people = A.dense_people(gt)
        phrase = gt["target"]["phrase"] if pmap is None else modal_ava.phrase_for(gt["target"]["action"], pmap)
        faces = None
        if cfg["boxes"] == "face":
            entry = face_plan.get("clips", {}).get(name)
            if entry is None:
                missing_plan.append(name)
            faces = (entry or {}).get("faces", {})
        ticks = [who_tick(gt, people, t, fps, len(vid), w, h, cfg["boxes"], faces) for t in A.tick_times(float(gt["duration"]))]
        called = [k for k in ticks if k["labels"]]
        reqs = [who_request(proc, who_images(vid, k, cfg["boxes"]), who_prompt(who_boxes_string(k["per_frame"], w, h), phrase))
                for k in called]
        t0 = time.time()
        if reqs:
            llm.reset_prefix_cache()
            outs = llm.generate(reqs, sampling)
            if len(outs) != len(reqs):
                raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(reqs)} requests")
        else:
            outs = []
        clip_s[name] = round(time.time() - t0, 3)
        by_t = {}
        for k, o in zip(called, outs, strict=True):
            tokens.append(len(o.prompt_token_ids))
            labs = sorted(k["labels"], key=lambda s: int(s[1:]))
            by_t[k["t"]] = (who_label_probs(who_positions(o.outputs[0]), labs), o.outputs[0].text)
        new = []
        for k in ticks:
            res, text = by_t.get(k["t"], (None, None))
            new += who_rows(name, gt, seg["film"], people, k, res, text, arm, cfg["boxes"], w, h, clip_s[name] / max(1, len(reqs)),
                            phrase, pm_name)
        A.append_rows(rows_path, new)
        rows += new
        print(f"[who {arm}] {name}: {len(reqs)}/{len(ticks)} ticks called, {len(new)} rows; total {len(rows)}", flush=True)
    scored = [r for r in rows if r["p_yes"] is not None]
    called_rows = [r for r in rows if r["who_text"] is not None]
    return rows, {"model": arm, **cfg, "clips": len(segs), "rows": len(rows), "rows_scored": len(scored),
                  "no_face_rows": sum(r["no_face"] for r in rows),
                  "ticks_called": len({(r["clip"], r["t"]) for r in called_rows}),
                  "ticks": len({(r["clip"], r["t"]) for r in rows}),
                  "answer_found_ticks": len({(r["clip"], r["t"]) for r in called_rows if r["who_found"]}),
                  "uniform_split_ticks": len({(r["clip"], r["t"]) for r in called_rows if r["who_split"] == "uniform"}),
                  "tick_auc_scored_rows": tick_auc(scored) if scored else None,
                  "mean_prompt_tokens_per_request": mean_prompt_tokens(tokens), "seconds_per_clip": clip_s,
                  "clips_missing_face_plan": missing_plan}


def run_who(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, arms=None, phrase_map_text: str = "",
            face_plan_text: str = "", commit=lambda: None, engine_factory=None, load_clip=None, gpu_used=None,
            settle=memory_returned) -> dict:
    """T285 arms in this container; arms on one folder share an engine (stopped and its memory returned before the next folder).
    `engine_factory` / `load_clip` / `gpu_used` / `settle`: test seams."""
    arms = list(arms or who_arms(T285_DEFAULT_ARMS))
    face_plan = json.loads(face_plan_text) if face_plan_text else {}
    if any(T285_ARMS[a]["boxes"] == "face" for a in arms) and not face_plan.get("clips"):
        raise ValueError("the face arms need the face plan: python-ml scripts/modal_bac_vllm.py who-face-plan logs/t285/face_plan.json")
    engine_factory = engine_factory or _who_engine
    load_clip = load_clip or _who_load_clip
    gpu_used = gpu_used or _gpu_used_mib
    pmap = json.loads(phrase_map_text) if phrase_map_text else None
    out_dir = pathlib.Path(T285_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    segs = json.loads(pathlib.Path(f"{V}{plan_volume}").read_text())["segments"]
    segs = segs[:limit] if limit else segs
    summ: dict = {"test": "T285 who", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN, "plan": plan_volume, "limit": limit,
                  "phrase_map": T273_PHRASE_MAP if pmap is not None else "", "kv_cache_gib": J1_KV_GIB,
                  "face_detector": face_plan.get("detector"), "rows_file": f"/runs/t285/{stamp}/rows.jsonl",
                  "gpu_total_mib": _gpu_total_mib(), "arms": {}}
    groups: list = []
    for a in arms:
        if groups and groups[-1][0] == T285_ARMS[a]["path"]:
            groups[-1][1].append(a)
        else:
            groups.append((T285_ARMS[a]["path"], [a]))
    for path, names in groups:
        before = gpu_used()
        engine = engine_factory(f"{V}{path}")
        mem = {"before_load": before, "after_load": gpu_used()}
        for a in names:
            _rows, info = _who_arm(a, engine, segs, rows_path, face_plan, pmap, load_clip)
            summ["arms"][a] = {**info, "engine_load_s": engine[3], "gpu_used_mib": mem}
            commit()
        mem["after_arms"] = gpu_used()
        stop_engine(engine[0])
        del engine
        freed = settle(before, gpu_used)
        for a in names:
            summ["arms"][a]["freed"] = freed
        if freed["returned"] is False:
            summ["stopped"] = f"{path}: device memory not returned ({freed}); later arms not run"
            break
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


# ---- T285 scoring (CPU)

def who_logit(p: float, eps: float = WHO_EPS) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def who_fuse(p_ctrl: float, p_who: float | None) -> float:
    """Mean of the two log-odds, unweighted, back to a probability; a missing who score leaves the control's."""
    if p_who is None:
        return float(p_ctrl)
    return 1.0 / (1.0 + math.exp(-(who_logit(p_ctrl) + who_logit(p_who)) / 2.0))


def who_veto(ctrl: dict, who: dict, margin: float = WHO_VETO_MARGIN) -> dict:
    """Decision 52 suppression form over the keys both scored: a control row is set to 0 (its alert dropped) when another person of the
    same tick has a `who` probability higher than this person's by >= margin. A person without a who score (no_face, answer not
    found) cannot be vetoed; people without one are not compared."""
    tick: dict = {}
    for (clip, t, pid), r in who.items():
        if r["p_yes"] is not None:
            tick.setdefault((clip, t), {})[pid] = r["p_yes"]
    out = {}
    for k in sorted(set(ctrl) & set(who)):
        ps = tick.get(k[:2], {})
        own = ps.get(k[2])
        vetoed = own is not None and any(p - own >= margin - 1e-12 for q, p in ps.items() if q != k[2])
        out[k] = {**ctrl[k], "p_yes": 0.0 if vetoed else ctrl[k]["p_yes"], "who_vetoed": vetoed}
    return out


def who_reads(ctrl: dict, who: dict) -> dict:
    """The reads of one who arm: alone (people with a who score only), filled (missing who scores take the control's crop score),
    fusion with the control (mean log-odds; missing = the control's score). Keys: those of the control that the arm also has."""
    keys = sorted(set(ctrl) & set(who))
    return {"alone": {k: who[k] for k in keys if who[k]["p_yes"] is not None},
            "filled": {k: who[k] if who[k]["p_yes"] is not None else {**who[k], "p_yes": ctrl[k]["p_yes"], "who_filled": True}
                       for k in keys},
            "fusion": {k: {**ctrl[k], "p_yes": who_fuse(ctrl[k]["p_yes"], who[k]["p_yes"])} for k in keys}}


def who_report(rows: list[dict], ctrl_rows: list[dict], ref: str = T285_REF, thr: float = T285_REF_THR) -> dict:
    """Matched-rate table (modal_judge_eval.matched_report, control first) and the verdicts fixed before the run: a who arm alone
    (alone and filled reads) under Decision 35 (replacement: tick AUC >= control + 0.02 and more TP at the matched rate); a fusion under
    Decision 41; who4_face as a veto under Decision 52 (Decision 41, or for a suppression-only arm hits >= 24, TP >= 42, wrong-person
    <= 4, false <= 20)."""
    import modal_judge_eval as J  # lazy: it imports this module
    models, coverage = who_models(rows, ctrl_rows, ref)
    matched = J.matched_report(models, {k: thr for k in models}, ref)
    aucs = {k: tick_auc(list(v.values())) if v else None for k, v in models.items()}
    base = matched["arms"][ref]
    verdicts = {}
    for k, e in matched["arms"].items():
        if k == ref:
            continue
        if k.endswith((":alone", ":filled")):
            checks = {"d35_tick_auc": aucs[k] >= aucs[ref] + 0.02 if aucs[k] is not None and aucs[ref] is not None else None,
                      "d35_tp": e["tp"] > base["tp"]}
            verdicts[k] = {"rule": "Decision 35 replacement", "checks": checks, "pass": _checks_pass(checks)}
        elif k.endswith(":fusion"):
            checks = d41_checks(e)
            verdicts[k] = {"rule": "Decision 41", "checks": checks, "pass": _checks_pass(checks)}
        elif k.endswith(":veto"):
            d41 = d41_checks(e)
            supp = {"hits": e["hits"] >= 24, "tp": e["tp"] >= 42, "wrong_person": e["wrong_person"] <= 4, "false": e["false"] <= 20}
            verdicts[k] = {"rule": "Decision 52", "checks": {**d41, **{f"d52_{x}": v for x, v in supp.items()}},
                           "pass": _checks_pass(d41) or _checks_pass(supp)}
    return {"matched": matched, "tick_auc": aucs, "coverage": coverage, "verdicts": verdicts}


def who_models(rows: list[dict], ctrl_rows: list[dict], ref: str = T285_REF) -> tuple[dict, dict]:
    """({read name: {key: row}} with the control first, coverage per who arm): the reads `who_report` scores (T291: also used by
    scripts/rescore_t291.py)."""
    ctrl = by_arm(ctrl_rows).get(ref, {})
    if not ctrl:
        raise ValueError(f"{ref}: no control rows")
    who_arms = {m: v for m, v in by_arm(rows).items() if m in T285_ARMS}
    models: dict = {ref: ctrl}
    coverage = {}
    for m, who in who_arms.items():
        reads = who_reads(ctrl, who)
        models[f"{m}:alone"], models[f"{m}:filled"], models[f"{m}+{ref}:fusion"] = reads["alone"], reads["filled"], reads["fusion"]
        if m == T285_VETO_ARM:
            models[f"{m}:veto"] = who_veto(ctrl, who)
        rs = list(who.values())
        coverage[m] = {"rows": len(rs), "scored": sum(r["p_yes"] is not None for r in rs), "no_face": sum(bool(r.get("no_face")) for r in rs),
                       "not_found": sum(r.get("who_text") is not None and not r.get("who_found") for r in rs),
                       "uniform_split_rows": sum(r.get("who_split") == "uniform" for r in rs),
                       "matched_control_keys": len(set(ctrl) & set(who))}
    return models, coverage


def format_who(rep: dict) -> str:
    m = rep["matched"]
    lines = [f"reference {m['ref']} at {m['ref_threshold']}: tick FP rate {m['ref_fpr']:.3f} (M172 control: 0.083, TP 43)",
             "arm | rows | cutoff | TP/pos | FP rate | hits/clips | wrong-person | false | tick AUC"]
    for name, e in m["arms"].items():
        auc = rep["tick_auc"].get(name)
        lines.append(f"{name} | {e['positives'] + e['negatives']} | {e['cutoff']:.3f} | {e['tp']}/{e['positives']} | "
                     f"{(e['fpr'] or 0.0):.3f} | {e['hits']}/{e['clips']} | {e['wrong_person']} | {e['false']} | "
                     f"{'n/a' if auc is None else f'{auc:.3f}'}")
    for name, c in rep["coverage"].items():
        lines.append(f"coverage {name}: {json.dumps(c)}")
    for name, v in rep["verdicts"].items():
        failed = [k for k, x in v["checks"].items() if x is not True]
        lines.append(f"{v['rule']} {name}: {'PASS' if v['pass'] else 'FAIL'}" + (f" (not met: {', '.join(failed)})" if failed else ""))
    return "\n".join(lines)


def who_score(rows_path: str, control_path: str, out_path: str = "") -> dict:
    rep = who_report(A.read_rows(pathlib.Path(rows_path)), A.read_rows(pathlib.Path(control_path)))
    print(format_who(rep))
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(rep, indent=1, default=str))
    return rep


def run_check() -> str:
    """Container check of the who path: imports of the vLLM image and one synthetic tick (draw, box text, prompt, answer read)."""
    import cv2
    import numpy as np
    import PIL
    import transformers
    import vllm
    gt = {"duration": 8.0, "target": {"person": 1, "action": "sit", "phrase": "sits", "start": 0.0, "end": 8.0},
          "keyframes": [{"t": 0, "persons": [{"id": 1, "box": [10, 10, 100, 200]}]}]}
    tick = who_tick(gt, [1], 6.0, 10.0, 80, 640, 480, "face", {str(i): [[30, 20, 70, 60, 0.9]] for i in range(80)})
    who_images([np.zeros((480, 640, 3), np.uint8)] * 80, tick, "face")
    who_prompt(who_boxes_string(tick["per_frame"], 640, 480), "is sitting")
    res = who_label_probs([('"answer": "', {'"answer": "': 1.0}), ("P", {"P": 0.9}), ("1", {"1": 1.0})], ["P1"])
    if not res["found"] or abs(res["probs"]["P1"] - 0.9) > 1e-9:
        raise RuntimeError(f"answer read: {res}")
    if image_tokens(A.LONG_SIDE, A.LONG_SIDE, 65536, DEFAULT_MAX_PIXELS)["tokens"] != 196:     # T294: smart_resize in this image
        raise RuntimeError("image_tokens: 448 x 448 is not 196 merged tokens")
    _t287_objx_synthetic(np)                                                                  # T287: the objx crop path
    return f"check ok (vllm {vllm.__version__}, transformers {transformers.__version__}, cv2 {cv2.__version__}, PIL {PIL.__version__})"


T287_CHECK_GT = {"duration": 8.0, "target": {"person": 1, "action": "carry/hold (an object)", "phrase": "carries", "start": 0.0, "end": 8.0},
                 "keyframes": [{"t": 0, "persons": [{"id": 1, "box": [100, 100, 200, 300]}]}]}
T287_CHECK_OBJ = {"box": [220.0, 150.0, 260.0, 190.0], "cls": "cup", "conf": 0.6}
T287_CHECK_TIMEOUT_S = 900


def _t287_objx_synthetic(np, fill: int = 0) -> tuple[list, int, bool]:
    """One synthetic objx person-tick (a cup linked in 2 of 8 frames): the crops are the union crop, fitted to 448."""
    frames = [np.full((480, 640, 3), fill, np.uint8)] * 81
    imgs, _, n, changed = objx_crop_images(frames, 10.0, T287_CHECK_GT, 1, 4.0, 640, 480,
                                           [None, [T287_CHECK_OBJ], [T287_CHECK_OBJ]] + [None] * 5)
    if n != 2 or not changed or len(imgs) != A.N_FRAMES:
        raise RuntimeError(f"objx crop: frames {n}, changed {changed}, images {len(imgs)}")
    return imgs, n, changed


def run_check_gpu() -> str:
    """T287 Update item 4 (T286 failure: imports passed, load failed): the objx arm's engine, exactly as run_t287 builds it (the FP8
    checkpoint MERGED_FP8_DIR, quant fp8_ckpt, KV J1_KV_GIB; Update 2), loaded on the GPU, and one real generate on the synthetic
    objx tick."""
    import numpy as np
    imgs, _, _ = _t287_objx_synthetic(np, 128)
    llm, sampling, ids, proc, load_s = make_engine(T287_QUANT, kv_cache_gib=J1_KV_GIB, path=model_path(T287_QUANT))
    try:
        res, dt = score_fresh(llm, sampling, [make_request(proc, imgs, T287_CHECK_GT["target"]["phrase"])], ids)
        lps, missing = res[0]
        p = p_yes_from_logprobs(lps)
        if not 0.0 <= p <= 1.0 or len(missing) == len(LETTERS):
            raise RuntimeError(f"objx generate: p_yes {p}, letters missing {missing}")
        used = _gpu_used_mib()
    finally:
        stop_engine(llm)
    return f"check gpu ok ({T287_QUANT} {MERGED_FP8_DIR}, engine load {load_s} s, one objx call {dt:.2f} s, p_yes {p:.3f}, letters missing {missing}, device {used} MiB)"


# ------------------------------------------------------------------ T294: judge input fidelity (offline arms, docs/INPUT_FIDELITY_T294.md)
# docs/PIPELINE_REVIEW_T289.md D2, D3, D7, I2. Same prompt, frame times, boxes, phrase map v2 and A/B/C read as the bac4b_v2 control
# (M172); only where the crop is cut from and how it is scaled change. One L40S container, the arms one after another, one engine each.
# The stored M172 rows were cut from the decoded clip frame at its own size (`crop_images`; LIVE_LOSS_T284 section 2: 640 px wide,
# median crop 371 clip px) and fitted to 448: that is the geometry of `src_448`, so src_448 runs first and is the arm checked against
# the stored p_yes (stop when flips at 0.8 > T294_FLIP_STOP). `ctl448` is the live geometry (ring frame, `ingest.shrink`, then the
# live cut `modal_vjlm_confirm.person_crops`) and the control of the comparison.
T294_DIR = f"{V}/runs/t294"
T294_REF = "ctl448"                       # the control of the comparison (the live ring geometry)
T294_PARITY_ARM = "src_448"               # the arm whose geometry the stored M172 control rows have
T294_STORED = "logs/t273/judge_full/judge_full/rows.jsonl"   # M172 rows; model T273_REF
T294_BAC_MAX_PIXELS = 512 * 32 * 32       # BAC src/config.py:4 MAX_IMAGE_PIXELS (524288); = WHO_MAX_PIXELS
T294_NOUP_MAX_MODEL_LEN = 6144            # 8 images <= 512 merged tokens + 2 markers each = 4112, + the ~170-token prompt; vLLM rejects longer
T294_ARMS = {
    "ctl448": {"frame": "ring", "fit": "long_side", "max_pixels": 0,
               "what": "crop from the frame shrunk to long side 448 (live ring), fitted to 448 long side; engine longest_edge 200704"},
    "src_448": {"frame": "source", "fit": "long_side", "max_pixels": 0,
                "what": "crop from the source-size frame, fitted to 448 long side (the stored M172 geometry); engine longest_edge 200704"},
    "src_noup": {"frame": "source", "fit": "no_enlarge", "max_pixels": T294_BAC_MAX_PIXELS,
                 "what": "crop from the source-size frame, never enlarged, shrunk only above 524288 px; engine longest_edge 524288"},
}
T294_ORDER = ("src_448", "ctl448", "src_noup")   # the stored-parity arm first: a run that does not reproduce stops before the others
T294_THR = 0.8
T294_FLIP_STOP = 2
T294_TIMEOUT_S = 3600
T294_PLANS = {"dev": DEV_PLAN, "calib4": "/ava/plans/calib4.json"}   # calib4: modal_bac_ft.py docstring; M102 ran vLLM arms on it
T294_COST = {"dev": "3 arms x 520 person-ticks; ~18 L40S min (T275: control + 1 arm ~12 min, ~$0.40), ~$0.60 at $1.95/h",
             "calib4": "3 arms x ~2230 person-ticks (M91: 167 clips); ~55 L40S min, ~$1.80; run per arm (--arms) to stay in the timeout"}
T294_DRY_CLIPS = 3


def ring_frame(fr, long_side: int = A.LONG_SIDE):
    """The live ring frame: long side at most long_side, INTER_AREA, never enlarged (`secondlook.watch.ingest.shrink`; tested equal)."""
    import cv2
    h, w = fr.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return fr


def fit_within_pixels(w: int, h: int, max_pixels: int) -> tuple[int, int]:
    """(w', h'): unchanged when w * h <= max_pixels, else shrunk (aspect kept) to at most max_pixels. Never larger than (w, h)."""
    if w * h <= max_pixels:
        return w, h
    k = math.sqrt(max_pixels / (w * h))
    return max(1, math.floor(w * k)), max(1, math.floor(h * k))


def t294_cut(fr, box, arm: str, src_w: int):
    """One frame of a T294 arm. fr: the decoded clip frame (source size, RGB); box: the GT box in source pixels or None (full frame);
    src_w: the source width (boxes map to the cut frame by its width / src_w, as `person_crops` maps client pixels to the ring).
    Returns (PIL image, {"cut": [x1, y1, x2, y2] in the cut frame's pixels, "k": cut frame / source, "crop": [w, h], "img": [w, h]})."""
    import cv2
    from PIL import Image
    cfg = T294_ARMS[arm]
    if cfg["frame"] == "ring":
        fr = ring_frame(fr)
    fh, fw = fr.shape[:2]
    k = fw / float(src_w)
    if box is not None:
        x1, y1, x2, y2 = A.crop_box([v * k for v in box], fw, fh, SCALE)
        c = fr[y1:y2, x1:x2]
    else:
        x1, y1, x2, y2, c = 0, 0, fw, fh, fr
    ch, cw = c.shape[:2]
    if cfg["fit"] == "long_side":
        img = A._resize_to_image(c)                 # crop_images' resize (INTER_AREA to LONG_SIDE, enlarging too)
    else:
        nw, nh = fit_within_pixels(cw, ch, cfg["max_pixels"])
        img = Image.fromarray(c if (nw, nh) == (cw, ch) else cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA))
    return img, {"cut": [x1, y1, x2, y2], "k": k, "crop": [cw, ch], "img": list(img.size)}


def image_tokens(w: int, h: int, min_pixels: int, max_pixels: int, factor: int = 32) -> dict:
    """Merged visual tokens of one w x h image after the processor's resize (transformers' Qwen2-VL `smart_resize`, used by the
    Qwen3-VL image processor; factor = patch 16 x merge 2). "raised": the processor enlarged it to reach min_pixels."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    rh, rw = smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    rounded = max(factor, round(h / factor) * factor) * max(factor, round(w / factor) * factor)
    return {"w": rw, "h": rh, "tokens": rw * rh // (factor * factor), "raised": rounded < min_pixels}


def processor_bounds(proc, max_pixels: int = 0) -> dict:
    """(min, max) pixels and resize factor the engine applies: make_engine's `size` (image_size_limits) on the processor's own dict."""
    ip = getattr(proc, "image_processor", None)
    size = image_size_limits(dict(getattr(ip, "size", None) or {"shortest_edge": 65536, "longest_edge": 16777216}), A.LONG_SIDE,
                             max_pixels)
    factor = int(getattr(ip, "patch_size", 16) or 16) * int(getattr(ip, "merge_size", 2) or 2)
    return {"min_pixels": int(size["shortest_edge"]), "max_pixels": int(size["longest_edge"]), "factor": factor}


def t294_crop_images(frames, fps, gt, pid, t: float, w: int, h: int, arm: str, bounds: dict | None = None):
    """crop_images for a T294 arm: (images, boxes, row fields). Row fields: crop_px / crop_long (mean over the 8 frames, pixels of the
    frame cut from), crop_src_long (the same in source pixels), img_px / img_long (what is sent), scale_max (largest img / crop long
    side: > 1 = enlarged), and with `bounds` (processor_bounds) img_tokens (sum over the 8 images) and proc_raised (images the
    processor enlarges to its min_pixels)."""
    times = [min(max(x, 0.0), float(gt["duration"])) for x in A.live_times(t)]
    boxes = [A.person_box(gt, pid, x) for x in times]
    imgs, infos = [], []
    for x, box in zip(times, boxes, strict=True):
        fr = frames[min(len(frames) - 1, max(0, round(x * fps)))]
        img, info = t294_cut(fr, box, arm, w)
        imgs.append(img)
        infos.append(info)
    n = len(infos)
    out = {"arm": arm,
           "crop_px": round(sum(i["crop"][0] * i["crop"][1] for i in infos) / n, 1),
           "crop_long": round(sum(max(i["crop"]) for i in infos) / n, 1),
           "crop_src_long": round(sum(max(i["crop"]) / i["k"] for i in infos) / n, 1),
           "img_px": round(sum(i["img"][0] * i["img"][1] for i in infos) / n, 1),
           "img_long": round(sum(max(i["img"]) for i in infos) / n, 1),
           "scale_max": round(max(max(i["img"]) / max(i["crop"]) for i in infos), 4)}
    if bounds and not bounds.get("tokens_off"):
        toks = [image_tokens(i["img"][0], i["img"][1], bounds["min_pixels"], bounds["max_pixels"], bounds["factor"]) for i in infos]
        out["img_tokens"] = sum(x["tokens"] for x in toks)
        out["proc_raised"] = sum(x["raised"] for x in toks)
    return imgs, boxes, out


def t294_arms(names: str = "") -> list[str]:
    """Comma list (empty = all) -> arm names in T294_ORDER."""
    want = [n.strip() for n in names.split(",") if n.strip()] or list(T294_ARMS)
    bad = [n for n in want if n not in T294_ARMS]
    if bad:
        raise ValueError(f"arms {bad}: choose from {', '.join(T294_ARMS)}")
    return [n for n in T294_ORDER if n in want]


def t294_engine_kwargs(arm: str) -> dict:
    """make_engine arguments of an arm: the control engine (M172: kv 4 GiB, computed batch size) for the 448 arms; for src_noup BAC's
    max pixels and room for 8 such images."""
    kw = {"kv_cache_gib": J1_KV_GIB, "path": MERGED_PATH}
    px = T294_ARMS[arm]["max_pixels"]
    if px:
        kw.update(max_pixels=px, max_model_len=T294_NOUP_MAX_MODEL_LEN, max_num_batched_tokens=T294_NOUP_MAX_MODEL_LEN)
    return kw


def stored_p_yes(rows: list[dict], model: str = T273_REF) -> dict:
    """{"clip|t|person": p_yes} of the stored control rows (sent to the container as text for the in-run parity stop)."""
    return {"|".join(map(str, _key(r))): r["p_yes"] for r in rows if r.get("model") == model}


def parity_to_stored(rows: list[dict], stored: dict, thr: float = T294_THR) -> dict:
    """An arm's rows against the stored p_yes: matched rows, max |diff|, decision flips at thr (either direction)."""
    pairs = [(stored[k], r["p_yes"]) for r in rows if (k := "|".join(map(str, _key(r)))) in stored]
    d = [abs(a - b) for a, b in pairs]
    return {"matched": len(pairs), "stored": len(stored), "max_abs_dp": max(d) if d else None,
            "mean_abs_dp": sum(d) / len(d) if d else None, "flips": sum((a >= thr) != (b >= thr) for a, b in pairs)}


def _median(xs: list[float]) -> float | None:
    s = sorted(xs)
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def crop_stats(rows: list[dict]) -> dict:
    """Per-arm medians over person-ticks of the T294 row fields, and the share of ticks with an enlarged image."""
    out = {"rows": len(rows)}
    for k in ("crop_px", "crop_long", "crop_src_long", "img_px", "img_long", "img_tokens", "prompt_tokens"):
        v = [r[k] for r in rows if r.get(k) is not None]
        out[f"median_{k}"] = _median(v)
    out["ticks_enlarged"] = sum(1 for r in rows if r.get("scale_max", 0) > 1.0)
    out["images_raised_by_processor"] = sum(int(r.get("proc_raised") or 0) for r in rows)
    return out


def _t294_arm(arm: str, plan_volume: str, limit: int, rows_path, engine_factory, walk, gpu_used, phrase_map_text: str) -> tuple[list, dict]:
    """One T294 arm: engine with the arm's bounds, every tick of the plan (one call per tick with its people, prefix cache emptied,
    prompt tokens kept), latency at 1 and 4 people, engine stopped."""
    mem = {"before_load": gpu_used()}
    llm, sampling, ids, proc, load_s = engine_factory("none", **t294_engine_kwargs(arm))
    mem["after_load"] = gpu_used()
    bounds = processor_bounds(proc, T294_ARMS[arm]["max_pixels"])
    try:                                    # computed tokens need transformers' smart_resize; vLLM's prompt tokens are kept regardless
        image_tokens(A.LONG_SIDE, A.LONG_SIDE, bounds["min_pixels"], bounds["max_pixels"], bounds["factor"])
    except Exception as e:  # noqa: BLE001
        print(f"[t294 {arm}] image token count off: {e!r}", flush=True)
        bounds = {**bounds, "tokens_off": repr(e)}
    rows, pool = [], []

    def cut(vid, fps, gt, pid, t, w, h):
        return t294_crop_images(vid, fps, gt, pid, t, w, h, arm, bounds)

    def each_clip(clip, ticks):
        new = []
        for _, items in ticks:
            llm.reset_prefix_cache()
            toks: list = []
            res, dt = score_clip(llm, sampling, [r for _, r, _ in items], ids, toks)
            for i, ((_pid, req, base), (lps, missing)) in enumerate(zip(items, res, strict=True)):
                row = {**score_row(base, lps, missing, "none", arm), "forward_s": round(dt / len(items), 3)}
                row["prompt_tokens"] = toks[i] if i < len(toks) else None
                new.append(row)
                if len(pool) < POOL_MAX:
                    pool.append(req)
        A.append_rows(rows_path, new)
        rows.extend(new)
        print(f"[t294 {arm}] {clip}: {len(new)} rows; total {len(rows)}", flush=True)

    clips = walk(plan_volume, limit, proc, each_clip, "box", phrase_map_text, None, cut)
    lat = people_latency(llm, sampling, ids, pool, J1_PEOPLE, BENCH_WARMUP, BENCH_CALLS)
    mem["after_bench"] = gpu_used()
    stop_engine(llm)
    used = [x for x in (mem["after_load"], mem["after_bench"]) if x is not None]
    eng = max(used) - mem["before_load"] if used and mem["before_load"] is not None else None
    return rows, {"model": arm, **T294_ARMS[arm], "bounds": bounds, "clips": len(clips), "rows": len(rows),
                  "rows_missing_letter": sum(bool(r["missing_letters"]) for r in rows), "tick_auc": tick_auc(rows),
                  "crop_stats": crop_stats(rows), "engine_load_s": load_s, "latency_s": lat, "gpu_used_mib": mem, "engine_mib": eng}


def t294_plan(stamp: str, arms: list[str], plan_volume: str = DEV_PLAN, limit: int = 0, stored_rows: int = 0) -> dict:
    """What t294_main would run (--dry-run prints this)."""
    sets = [k for k, v in T294_PLANS.items() if v == plan_volume]
    return {"dry_run": True, "function": "t294", "gpu": ARM_GPU, "timeout_s": T294_TIMEOUT_S, "plan_volume": plan_volume, "limit": limit,
            "arms": [{"name": n, **T294_ARMS[n], "engine": t294_engine_kwargs(n)} for n in arms], "control": T294_REF,
            "parity_arm": T294_PARITY_ARM, "parity_stop": f"flips at {T294_THR} > {T294_FLIP_STOP} against {stored_rows} stored p_yes",
            "phrase_map": T273_PHRASE_MAP, "cost": T294_COST.get(sets[0] if sets else "", "not estimated"),
            "output": f"Volume {A.VOLUME}: /runs/t294/{stamp}/ (rows.jsonl, summary.json)",
            "score": "python-ml scripts/modal_bac_vllm.py t294-score <rows.jsonl> [more rows.jsonl] --out <report.json>"}


def run_t294(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, arms=None, phrase_map_text: str = "", stored_text: str = "",
             commit=lambda: None, engine_factory=None, walk=t273_requests, gpu_used=None, settle=memory_returned) -> dict:
    """T294 arms in this container in T294_ORDER. stored_text: JSON of stored_p_yes (the M172 control); when given, the parity arm is
    checked against it as soon as it finishes and the run stops when its flips exceed T294_FLIP_STOP. Test seams as run_t273."""
    arms = t294_arms(",".join(arms or []))
    stored = json.loads(stored_text) if stored_text else {}
    engine_factory = engine_factory or make_engine
    gpu_used = gpu_used or _gpu_used_mib
    out_dir = pathlib.Path(T294_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    summ: dict = {"test": "T294 input fidelity", "stamp": stamp, "gpu": ARM_GPU, "vllm": VLLM_PIN, "plan": plan_volume, "limit": limit,
                  "phrase_map": T273_PHRASE_MAP if phrase_map_text else "", "kv_cache_gib": J1_KV_GIB, "control": T294_REF,
                  "parity_arm": T294_PARITY_ARM, "stored_rows": len(stored), "rows_file": f"/runs/t294/{stamp}/rows.jsonl",
                  "gpu_total_mib": _gpu_total_mib(), "arms": {}}
    for name in arms:
        before = gpu_used()
        rows, info = _t294_arm(name, plan_volume, limit, rows_path, engine_factory, walk, gpu_used, phrase_map_text)
        info["freed"] = settle(before, gpu_used)
        if stored:
            info["vs_stored"] = parity_to_stored(rows, stored)
        summ["arms"][name] = info
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
        commit()
        if name == T294_PARITY_ARM and stored and info["vs_stored"]["flips"] > T294_FLIP_STOP:
            summ["stopped"] = f"{name}: {info['vs_stored']['flips']} flips at {T294_THR} against the stored control; later arms not run"
            break
        if info["freed"]["returned"] is False:
            summ["stopped"] = f"{name}: device memory not returned ({info['freed']}); later arms not run"
            break
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    commit()
    return summ


# T294 scoring (CPU): Decision 53 against ctl448, events.py only, live re-arm. Fixed before any run (docs/INPUT_FIDELITY_T294.md):
# primary read at the deployed cutoff 0.8 for every arm (an input-fidelity fix ships without re-tuning); secondary at the cutoff matching
# the control's tick FP rate (the TP read of item 2).
def d53_verdict(arm: dict, ctrl: dict, ctrl_boot: dict, pair: dict) -> dict:
    """Decision 53 for one arm. arm / ctrl: events.count totals; ctrl_boot: the control's clip bootstrap of hit, false_target,
    wrong_person, false_other and false_target + false_other ("ft_fo"); pair: events.paired(arm hits, control hits).
    no_loss: hit clips lost <= 1, net loss <= 1, each error count <= the control's bootstrap upper bound (fewer errors is no loss).
    quality_gain: more hit clips, sign test p < 0.05, wrong_person and false_target + false_other <= the control's upper bounds."""
    lost, gained = pair["b_only"], pair["a_only"]
    errs = {k: arm[k] <= ctrl_boot[k]["hi"] for k in ("false_target", "wrong_person", "false_other")}
    gain = {"more_hits": gained > lost, "sign_p": pair["p"] < 0.05, "wrong_person": arm["wrong_person"] <= ctrl_boot["wrong_person"]["hi"],
            "ft_fo": arm["false_target"] + arm["false_other"] <= ctrl_boot["ft_fo"]["hi"]}
    loss = {"lost_le_1": lost <= 1, "net_le_1": lost - gained <= 1, **errs}
    return {"no_loss": all(loss.values()), "no_loss_checks": loss, "quality_gain": all(gain.values()), "gain_checks": gain,
            "hit_clips_lost": lost, "hit_clips_gained": gained, "sign_p": pair["p"]}


def _boot_errors(per_clip: dict, clips: list) -> dict:
    ev = events_module()
    out = {k: ev.bootstrap(clips, lambda cs, k=k: sum(int(per_clip.get(c, {}).get(k, 0)) for c in cs))
           for k in ("hit", "false_target", "wrong_person", "false_other")}
    out["ft_fo"] = ev.bootstrap(clips, lambda cs: sum(int(per_clip.get(c, {}).get("false_target", 0))
                                                     + int(per_clip.get(c, {}).get("false_other", 0)) for c in cs))
    return out


def _read_at(models: dict, cut_of: dict, ref: str) -> dict:
    """events.py counts (live re-arm) per arm at its cutoff, the control's bootstrap, and Decision 53 against the control."""
    ev = events_module()
    counts = {}
    for m, keyed in models.items():
        rs = list(keyed.values())
        counts[m] = event_counts_t291(rs, alerts(rs, lambda r: r["p_yes"], cut_of[m], cfg=ev.REARM_LIVE))
    clips = sorted({r["clip"] for r in models[ref].values()})
    boot = _boot_errors(counts[ref]["per_clip"], clips)
    ctrl_hit = {c: v["hit"] for c, v in counts[ref]["per_clip"].items()}
    out = {"control_boot": {k: {"point": v["point"], "lo": v["lo"], "hi": v["hi"]} for k, v in boot.items()}, "arms": {}}
    for m, c in counts.items():
        e = {"cutoff": cut_of[m], **{k: c[k] for k in ("clips", "hits", "hit_alerts", "false_target", "false_target_partial",
                                                       "wrong_person", "false_other", "errors")}}
        if m != ref:
            pair = ev.paired({k: v["hit"] for k, v in c["per_clip"].items()}, ctrl_hit)
            e["vs_control"] = {k: pair[k] for k in ("clips", "a", "b", "a_only", "b_only", "discordant", "p", "a_only_clips", "b_only_clips")}
            e["d53"] = d53_verdict(c, counts[ref], boot, pair)
        out["arms"][m] = e
    return out


def t294_report(rows: list[dict], stored_rows: list[dict] | None = None, ref: str = T294_REF, thr: float = T294_THR) -> dict:
    """Every T294 arm against the control: Decision 53 at thr (primary) and at the matched tick FP rate (secondary), tick AUC, TP at
    the control's tick FP with a clip bootstrap, crop statistics, and each arm against the stored M172 p_yes."""
    import modal_judge_eval as J  # lazy: it imports this module
    ev = events_module()
    models = {m: v for m, v in by_arm(rows).items() if m in T294_ARMS}
    if ref not in models:
        raise ValueError(f"{ref}: no rows (the control of the comparison)")
    matched = J.matched_report(models, {m: thr for m in models}, ref, rule="t291", rearm=ev.REARM_LIVE)
    ref_scores = ev.clip_scores(list(models[ref].values()))
    clips = sorted({r["clip"] for r in models[ref].values()})
    stored = stored_p_yes(stored_rows) if stored_rows else {}
    out: dict = {"control": ref, "threshold": thr, "rearm": "live_gap_6s", "control_tick_fpr": matched["ref_fpr"], "arms": {}}
    for m, keyed in models.items():
        rs = list(keyed.values())
        sc = ev.clip_scores(rs)
        tp_boot = ev.bootstrap(clips, lambda cs, s=sc, is_ref=(m == ref): ev.tp_at_matched_fp(s, ref_scores, cs, thr, is_ref)[0])
        e = matched["arms"][m]
        out["arms"][m] = {"rows": len(rs), "tick_auc": tick_auc(rs), "matched_cutoff": e["cutoff"], "tp": e["tp"], "positives": e["positives"],
                          "fpr": e["fpr"], "tp_boot": {k: tp_boot[k] for k in ("point", "lo", "hi")}, "crop_stats": crop_stats(rs),
                          "vs_stored": parity_to_stored(rs, stored, thr) if stored else None,
                          "flips_vs_control": flips_against(rows, ref, m, thr) if m != ref else None}
    out["at_threshold"] = _read_at(models, {m: thr for m in models}, ref)
    out["at_matched_fp"] = _read_at(models, {m: matched["arms"][m]["cutoff"] for m in models}, ref)
    if "src_noup" in models and "src_448" in models:      # secondary: the scaling alone (both cut from the source frame)
        sub = {m: models[m] for m in ("src_448", "src_noup")}
        r = _read_at(sub, {m: thr for m in sub}, "src_448")["arms"]["src_noup"]["vs_control"]
        out["noup_vs_src448_at_threshold"] = {k: r[k] for k in ("a_only", "b_only", "discordant", "p")}
    return out


def format_t294(rep: dict) -> str:
    L = [f"control {rep['control']} at {rep['threshold']} (tick FP rate {rep['control_tick_fpr']:.3f}); re-arm {rep['rearm']}; events.py",
         ("arm | rows | tick AUC | TP at control FP [boot] | median crop px / long (src long) | median img px / long | img tokens | "
          "prompt tokens | ticks enlarged | vs stored max|dp| / flips")]
    for m, a in rep["arms"].items():
        s, vs = a["crop_stats"], a["vs_stored"]
        auc = "n/a" if a["tick_auc"] is None else f"{a['tick_auc']:.3f}"
        L.append(f"{m} | {a['rows']} | {auc} | {a['tp']}/{a['positives']} [{a['tp_boot']['lo']}, {a['tp_boot']['hi']}] | "
                 f"{s['median_crop_px']} / {s['median_crop_long']} ({s['median_crop_src_long']}) | {s['median_img_px']} / "
                 f"{s['median_img_long']} | {s['median_img_tokens']} | {s['median_prompt_tokens']} | {s['ticks_enlarged']} | "
                 + (f"{vs['max_abs_dp']:.4f} / {vs['flips']} of {vs['matched']}" if vs and vs["matched"] else "n/a"))
    for key, title in (("at_threshold", f"at {rep['threshold']}"), ("at_matched_fp", "at the control's tick FP rate")):
        r = rep[key]
        b = r["control_boot"]
        L.append(f"-- Decision 53 {title}; control bootstrap: " + ", ".join(f"{k} {v['point']} [{v['lo']}, {v['hi']}]" for k, v in b.items()))
        for m, e in r["arms"].items():
            line = (f"{m} cut {e['cutoff']:.3f}: hits {e['hits']}/{e['clips']}, false_target {e['false_target']}, wrong_person "
                    f"{e['wrong_person']}, false_other {e['false_other']}")
            if "d53" in e:
                v, d = e["vs_control"], e["d53"]
                line += (f"; vs control +{v['a_only']} / -{v['b_only']} clips (discordant {v['discordant']}, sign p {v['p']:.3f}); "
                         f"no-loss {'PASS' if d['no_loss'] else 'FAIL'}, quality gain {'PASS' if d['quality_gain'] else 'FAIL'}")
            L.append(line)
    if rep.get("noup_vs_src448_at_threshold"):
        x = rep["noup_vs_src448_at_threshold"]
        L.append(f"-- src_noup vs src_448 at {rep['threshold']}: +{x['a_only']} / -{x['b_only']} clips (sign p {x['p']:.3f})")
    return "\n".join(L)


def t294_score(rows_paths: list[str], stored_path: str = T294_STORED, out_path: str = "") -> dict:
    rows = [r for p in rows_paths for r in A.read_rows(pathlib.Path(p))]
    stored = A.read_rows(pathlib.Path(stored_path)) if stored_path and pathlib.Path(stored_path).exists() else None
    rep = t294_report(rows, stored)
    print(format_t294(rep))
    if out_path:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out_path).write_text(json.dumps(rep, indent=1, default=str))
    return rep


def t294_dry(clips_dir: str, plan_path: str, out_path: str, n_clips: int | None = T294_DRY_CLIPS) -> dict:
    """CPU dry run of the crop cutting: the first n_clips clips of the plan, every scored (tick, person), all three arms. Writes per arm
    the crop statistics (image tokens with the Qwen3-VL default bounds min 65536 px and the arm's max; the GPU run reads the merged
    folder's own) and checks src_448 against `crop_images` (the stored geometry) pixel for pixel."""
    import cv2  # noqa: F401  (the cut needs it; fail here, not inside the loop)
    import numpy as np
    segs = json.loads(pathlib.Path(plan_path).read_text())["segments"][:n_clips]
    rows: dict = {a: [] for a in T294_ORDER}
    same = {"images": 0, "identical": 0}
    ctl_vs_src = []
    sources = {}
    for seg in segs:
        name = f"{seg['film']}_{seg['t0']}"
        gt = json.loads((pathlib.Path(clips_dir) / f"{name}.json").read_text())
        vid, fps = A._frames(str(pathlib.Path(clips_dir) / f"{name}.mp4"))
        h, w = vid[0].shape[:2]
        sources[name] = {"w": w, "h": h, "ring": list(ring_frame(vid[0]).shape[1::-1]), "fps": fps, "frames": len(vid)}
        for t, pid in clip_jobs(gt):
            ref_imgs, _ = crop_images(vid, fps, gt, pid, t, w, h)
            per = {}
            for arm in T294_ORDER:
                bounds = {"min_pixels": 65536, "max_pixels": T294_ARMS[arm]["max_pixels"] or DEFAULT_MAX_PIXELS, "factor": 32}
                imgs, _, info = t294_crop_images(vid, fps, gt, pid, t, w, h, arm, bounds)
                rows[arm].append({"clip": name, "t": t, "person": pid, **info})
                per[arm] = info
                if arm == "src_448":
                    for a, b in zip(imgs, ref_imgs, strict=True):
                        same["images"] += 1
                        same["identical"] += a.size == b.size and bool(np.array_equal(np.asarray(a), np.asarray(b)))
            ctl_vs_src.append(per["ctl448"]["crop_src_long"] / per["src_448"]["crop_src_long"])
    rep = {"clips": sources, "person_ticks": len(rows[T294_ORDER[0]]), "src_448_vs_crop_images": same,
           "ctl448_crop_src_long_over_src_448": {"min": min(ctl_vs_src), "max": max(ctl_vs_src)} if ctl_vs_src else None,
           "arms": {a: {**T294_ARMS[a], "crop_stats": crop_stats(rows[a])} for a in T294_ORDER},
           "token_bounds_note": "min_pixels 65536 = Qwen3-VL default (IMPLEMENTATION_BLUEPRINT model facts); the GPU run logs the merged "
                                "folder's own size dict ([engine] processor size) and counts prompt tokens from vLLM",
           "rows": rows}
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    return rep


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    app = modal.App("lv-bac-vllm")
    vol = modal.Volume.from_name(A.VOLUME, create_if_missing=True)
    hf_vol = modal.Volume.from_name(A.HF_VOLUME, create_if_missing=True)
    _env = {"HF_HOME": HF, "HF_HUB_CACHE": f"{HF}/hub", "TOKENIZERS_PARALLELISM": "false"}
    _FILES = (("scripts/modal_attrib.py", "/repo/scripts/modal_attrib.py"), ("scripts/modal_ava.py", "/repo/scripts/modal_ava.py"),
              ("scripts/ava_person_eval.py", "/repo/scripts/ava_person_eval.py"),
              ("scripts/focus_id_eval.py", "/repo/scripts/focus_id_eval.py"), ("scripts/_path.py", "/repo/scripts/_path.py"),
              ("src/secondlook/__init__.py", "/repo/src/secondlook/__init__.py"),     # T291: the scorer (`events_module`)
              ("src/secondlook/eval/__init__.py", "/repo/src/secondlook/eval/__init__.py"),
              ("src/secondlook/eval/events.py", "/repo/src/secondlook/eval/events.py"))

    def _with_files(img):
        for src, dst in _FILES:
            img = img.add_local_file(str(ROOT / src), dst)
        return img

    # CPU image for the merge: the BAC pins of modal_attrib (torch cpu wheels, transformers 5.20.2, peft)
    _merge_image = _with_files(modal.Image.debian_slim(python_version="3.12")
                               .pip_install(*A.PIP_TORCH, index_url="https://download.pytorch.org/whl/cpu")
                               .pip_install(*A.PIP_COMMON).env(_env))
    # vLLM image: pinned release (brings its own torch); peft only for the Transformers reference arm of the bench
    _vllm_image = _with_files(modal.Image.debian_slim(python_version="3.12")
                              .pip_install(VLLM_PIN, TRANSFORMERS_VLLM, "peft", "pillow", "opencv-python-headless").env(_env))
    _vols = {A.V: vol, HF: hf_vol}
    _secrets = [modal.Secret.from_name("lv-hf")]

    @app.function(image=_merge_image, volumes=_vols, secrets=_secrets, cpu=4, memory=24 * 1024, timeout=MERGE_TIMEOUT_S, retries=0)
    def merge() -> dict:
        r = merge_adapter()
        vol.commit()
        hf_vol.commit()
        return r

    @app.function(image=_vllm_image, gpu=GPU, volumes=_vols, secrets=_secrets, cpu=A.CPU, memory=A.MEM_GIB * 1024,
                  timeout=TIMEOUT_S, retries=0)
    def parity(plan_volume: str, stamp: str, quant: str, limit: int, phrase_map: str, phrase_map_name: str, gpu_util: float,
               max_num_seqs: int, max_num_batched_tokens: int, frames: int, as_video: bool, max_pixels: int) -> dict:
        def commit():
            vol.commit()
        return run_parity(plan_volume, stamp, quant, limit, phrase_map, phrase_map_name, commit, gpu_util, max_num_seqs,
                          max_num_batched_tokens, frames, as_video, max_pixels)

    @app.function(image=_vllm_image, gpu=GPU, volumes=_vols, secrets=_secrets, cpu=A.CPU, memory=A.MEM_GIB * 1024,
                  timeout=TIMEOUT_S, retries=0)
    def bench(quant: str, gpu_util: float, max_num_seqs: int, max_num_batched_tokens: int, frames: int, as_video: bool,
              max_pixels: int) -> dict:
        return run_bench(quant, gpu_util, max_num_seqs, max_num_batched_tokens, frames, as_video, max_pixels)

    @app.function(image=_vllm_image, gpu=EVAL_GPU, volumes=_vols, secrets=_secrets, cpu=A.CPU, memory=A.MEM_GIB * 1024,
                  timeout=TIMEOUT_S, retries=0)
    def marks(plan_volume: str, stamp: str, limit: int, gpu_util: float, max_num_seqs: int) -> dict:
        def commit():
            vol.commit()
        return run_marks(plan_volume, stamp, limit, commit, gpu_util, max_num_seqs)

    @app.local_entrypoint()
    def marks_main(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, gpu_util: float = GPU_UTIL,
                   max_num_seqs: int = MAX_NUM_SEQS):
        """T170 arm marks on the dev plan; rows go next to the current arm's when `stamp` is the parity run's stamp."""
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        print(json.dumps(marks.remote(plan_volume, stamp, limit, gpu_util, max_num_seqs), indent=1))
        print(f"rows on Volume {A.VOLUME}: /runs/attrib_dense/{stamp}/")

    # T233 arms: one L40S container each (max_containers=1), a hard timeout, results on the Volume and as one JSON line.
    _arm_kw = {"image": _vllm_image, "gpu": ARM_GPU, "volumes": _vols, "secrets": _secrets, "cpu": A.CPU, "memory": A.MEM_GIB * 1024,
               "retries": 0, "max_containers": 1, "min_containers": 0}

    @app.function(**_arm_kw, timeout=A1_TIMEOUT_S)
    def batch_parity(gpu_ok: bool, plan_volume: str, stamp: str, limit: int) -> dict:
        require_gpu_ok(gpu_ok)
        return run_batch_parity(plan_volume, stamp, limit, vol.commit)

    @app.function(**_arm_kw, timeout=A2_TIMEOUT_S)
    def lora(gpu_ok: bool, plan_volume: str, stamp: str, limit: int) -> dict:
        require_gpu_ok(gpu_ok)
        return run_lora(plan_volume, stamp, limit, vol.commit)

    def _arm_plan(name: str, fn: str, timeout_s: int, plan_volume: str, stamp: str, limit: int) -> dict:
        return {"dry_run": True, "arm": name, "function": fn, "gpu": ARM_GPU, "timeout_s": timeout_s, "plan_volume": plan_volume,
                "limit": limit, "results": f"Volume {A.VOLUME}: /runs/t233/{name.lower()}/{stamp}/"}

    @app.local_entrypoint()
    def batch_parity_main(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, dry_run: bool = False):
        """T233 A1 (docs/SPEED_RESEARCH_T231.md section 3 item 1). --dry-run: print what would run, start nothing."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        if dry_run:
            print(json.dumps(_arm_plan("A1", "batch_parity", A1_TIMEOUT_S, plan_volume, stamp, limit)))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(batch_parity.remote(True, plan_volume, stamp, limit)))

    @app.local_entrypoint()
    def lora_main(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, dry_run: bool = False):
        """T233 A2 (section 3 item 2). --dry-run: print what would run and the adapter check from the hub card (CPU, no Modal)."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        if dry_run:
            from huggingface_hub import hf_hub_download
            repo, adapter, sub, _ = A.MODELS["bac4b"]
            cfg = json.loads(pathlib.Path(hf_hub_download(adapter, "adapter_config.json", subfolder=sub)).read_text())
            print(json.dumps({**_arm_plan("A2", "lora", A2_TIMEOUT_S, plan_volume, stamp, limit), "adapter_check": lora_check(cfg, repo)}))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(lora.remote(True, plan_volume, stamp, limit)))

    # T269: CPU image of the merge plus llm-compressor (installed in this function's image only)
    _quant_image = _with_files(modal.Image.debian_slim(python_version="3.12")
                               .pip_install(*QUANT_TORCH, index_url="https://download.pytorch.org/whl/cpu")
                               .pip_install(*A.PIP_COMMON).pip_install(*LLMC_PIN).env(_env))

    @app.function(image=_quant_image, volumes=_vols, secrets=_secrets, cpu=8, memory=48 * 1024, timeout=QUANT_TIMEOUT_S, retries=0,
                  max_containers=1)
    def quantize() -> dict:
        r = quantize_copy()
        vol.commit()
        return r

    @app.local_entrypoint()
    def quantize_fp8():
        """T269: write the FP8_DYNAMIC copy /models/bac4b_merged_fp8 of /models/bac4b_merged (CPU container, no GPU)."""
        print(json.dumps(quantize.remote(), indent=1))

    @app.function(**_arm_kw, timeout=J1_TIMEOUT_S)
    def j1(gpu_ok: bool, plan_volume: str, stamp: str, limit: int) -> dict:
        require_gpu_ok(gpu_ok)
        return run_j1(plan_volume, stamp, limit, vol.commit)

    @app.local_entrypoint()
    def j1_main(plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0, dry_run: bool = False):
        """T269 J1: BF16, online FP8 and checkpoint FP8 in one L40S container. --dry-run: print the arms, the card and the output path."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        if dry_run:
            print(json.dumps(j1_plan(stamp, plan_volume, limit), indent=1))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(j1.remote(True, plan_volume, stamp, limit), indent=1))
        print(f"results on Volume {A.VOLUME}: /runs/t269/{stamp}/  (matched-FP table: scripts/replay_scores.py --rows ... --summary ...)")

    # T273 T1 preparation (CPU): BAC-8B merged in bf16 (~17 GB of weights: more memory than the 4B merge), then its FP8_DYNAMIC copy
    @app.function(image=_merge_image, volumes=_vols, secrets=_secrets, cpu=8, memory=64 * 1024, timeout=2 * MERGE_TIMEOUT_S, retries=0,
                  max_containers=1)
    def merge8b() -> dict:
        r = merge_adapter("bac8b", f"{V}{BAC8B_MERGED_DIR}")
        vol.commit()
        hf_vol.commit()
        return r

    @app.function(image=_quant_image, volumes=_vols, secrets=_secrets, cpu=8, memory=64 * 1024, timeout=QUANT_TIMEOUT_S, retries=0,
                  max_containers=1)
    def quantize8b() -> dict:
        r = quantize_copy(f"{V}{BAC8B_MERGED_DIR}", f"{V}{BAC8B_FP8_DIR}")
        vol.commit()
        return r

    @app.local_entrypoint()
    def t273_prepare_main(dry_run: bool = False):
        """T273 T1: merge BAC-8B (CPU) and write its FP8 copy (CPU). --dry-run: print the folders and the recipe, start nothing."""
        if dry_run:
            print(json.dumps({"dry_run": True, "merge": {"model": A.MODELS["bac8b"], "out": BAC8B_MERGED_DIR},
                              "quantize": {"recipe": fp8_recipe(), "src": BAC8B_MERGED_DIR, "out": BAC8B_FP8_DIR},
                              "cost": T273_COST["prepare"]}, indent=1))
            return
        print(json.dumps(merge8b.remote(), indent=1))
        print(json.dumps(quantize8b.remote(), indent=1))

    @app.function(**_arm_kw, timeout=T273_TIMEOUT_S)
    def t273(gpu_ok: bool, plan_volume: str, stamp: str, limit: int, arms: list, phrase_map_text: str, kp_plan_text: str) -> dict:
        require_gpu_ok(gpu_ok)
        return run_t273(plan_volume, stamp, limit, arms, phrase_map_text, kp_plan_text, vol.commit)

    @app.local_entrypoint()
    def t273_judge_main(arms: str = T273_DEFAULT_ARMS, plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0,
                        kp_plan: str = "logs/t273/kp_plan.json", dry_run: bool = False):
        """T273 T1 (bac8b_fp8_v2) and T3 (bac4b_kp_v2) with the BF16 control, one L40S container. --dry-run: print, start nothing."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        names = t273_arms(arms)
        need_kp = any(T273_ARMS[n]["crop"] == "kp" for n in names)
        kp_path = ROOT / kp_plan
        kp_text = kp_path.read_text() if need_kp and kp_path.exists() else ""
        info = {"path": kp_plan, "found": bool(kp_text)} if need_kp else None
        if dry_run:
            print(json.dumps(t273_plan(stamp, names, plan_volume, limit, info), indent=1))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        pm_text = (ROOT / T273_PHRASE_MAP).read_text()
        print(json.dumps(t273.remote(True, plan_volume, stamp, limit, names, pm_text, kp_text), indent=1))
        print(f"results on Volume {A.VOLUME}: /runs/t273/{stamp}/  (score: python-ml scripts/modal_bac_vllm.py t273-score ...)")

    @app.function(**_arm_kw, timeout=T287_TIMEOUT_S, single_use_containers=True)
    def t287_objx(gpu_ok: bool, plan_volume: str, stamp: str, limit: int, phrase_map_text: str) -> dict:
        require_gpu_ok(gpu_ok)
        vol.reload()
        links_path = pathlib.Path(T287_DIR) / stamp / "links.json"
        if not links_path.is_file():
            raise FileNotFoundError(f"{links_path}: run scripts/modal_objects_t287.py::objects_main --stamp {stamp} first")
        return run_t287(plan_volume, stamp, limit, phrase_map_text, links_path.read_text(), vol.commit)

    @app.local_entrypoint()
    def t287_objx_main(stamp: str, plan_volume: str = DEV_PLAN, limit: int = 0, dry_run: bool = False):
        """T287 arm bac4b_objx with its bac4b_v2 control on one engine, one L40S container; `stamp` = the objects_main run's stamp."""
        if dry_run:
            print(json.dumps(t287_plan(stamp, plan_volume, limit), indent=1))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        pm_text = (ROOT / T273_PHRASE_MAP).read_text()
        print(json.dumps(t287_objx.remote(True, plan_volume, stamp, limit, pm_text), indent=1))
        print(f"results on Volume {A.VOLUME}: /runs/t287/{stamp}/objx/  (score: python-ml scripts/modal_objects_t287.py score ...)")

    # T285: the who arms (BAC in its intended use), one L40S container; the face plan and phrase map v2 go in as text
    @app.function(**_arm_kw, timeout=WHO_TIMEOUT_S)
    def who(gpu_ok: bool, plan_volume: str, stamp: str, limit: int, arms: list, phrase_map_text: str, face_plan_text: str) -> dict:
        require_gpu_ok(gpu_ok)
        return run_who(plan_volume, stamp, limit, arms, phrase_map_text, face_plan_text, vol.commit)

    @app.local_entrypoint()
    def who_main(arms: str = T285_DEFAULT_ARMS, plan_volume: str = DEV_PLAN, stamp: str = "", limit: int = 0,
                 face_plan: str = "logs/t285/face_plan.json", dry_run: bool = False):
        """T285 who4_face, who8_face, who4_body (BAC-4B / BAC-8B BF16 on full frames with P-labelled face or body boxes, "Who ...?").
        --dry-run: print the plan and one rendered prompt, write one annotated frame PNG to logs/t285/dry/; start nothing."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        names = who_arms(arms)
        fp = ROOT / face_plan
        fp_text = fp.read_text() if fp.exists() else ""
        info = {"path": face_plan, "found": bool(fp_text),
                "coverage": json.loads(fp_text).get("coverage") if fp_text else None}
        if dry_run:
            print(json.dumps(who_plan(stamp, names, plan_volume, limit, info), indent=1))
            who_dry(str(ROOT / "logs/t285/dry"), str(ROOT / "logs/ava/clips_dev"), str(fp), str(ROOT / "logs/ava/plan_dev.json"))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        pm_text = (ROOT / T273_PHRASE_MAP).read_text()
        print(json.dumps(who.remote(True, plan_volume, stamp, limit, names, pm_text, fp_text), indent=1))
        print(f"results on Volume {A.VOLUME}: /runs/t285/{stamp}/  (score: python-ml scripts/modal_bac_vllm.py who-score ...)")

    # T294: judge input fidelity arms, one L40S container; phrase map v2 and the stored control p_yes (dev only) go in as text
    @app.function(**_arm_kw, timeout=T294_TIMEOUT_S)
    def t294(gpu_ok: bool, plan_volume: str, stamp: str, limit: int, arms: list, phrase_map_text: str, stored_text: str) -> dict:
        require_gpu_ok(gpu_ok)
        return run_t294(plan_volume, stamp, limit, arms, phrase_map_text, stored_text, vol.commit)

    @app.local_entrypoint()
    def t294_main(arms: str = "", plan: str = "dev", stamp: str = "", limit: int = 0, dry_run: bool = False):
        """T294 ctl448 / src_448 / src_noup (docs/INPUT_FIDELITY_T294.md). plan: dev or calib4. On dev the stored M172 control p_yes
        is sent and src_448 (its geometry) must reproduce it (flips at 0.8 <= 2) or the run stops. --dry-run: print, start nothing."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        if plan not in T294_PLANS:
            raise ValueError(f"plan {plan!r}: choose from {', '.join(T294_PLANS)}")
        names = t294_arms(arms)
        stored = stored_p_yes(A.read_rows(ROOT / T294_STORED)) if plan == "dev" and (ROOT / T294_STORED).exists() else {}
        if dry_run:
            print(json.dumps(t294_plan(stamp, names, T294_PLANS[plan], limit, len(stored)), indent=1))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        pm_text = (ROOT / T273_PHRASE_MAP).read_text()
        print(json.dumps(t294.remote(True, T294_PLANS[plan], stamp, limit, names, pm_text, json.dumps(stored) if stored else ""),
                         indent=1))
        print(f"results on Volume {A.VOLUME}: /runs/t294/{stamp}/  (score: python-ml scripts/modal_bac_vllm.py t294-score ...)")

    @app.function(image=_vllm_image, cpu=2, memory=8 * 1024, timeout=600, retries=0)
    def check_remote() -> str:
        return run_check()

    @app.function(**_arm_kw, timeout=T287_CHECK_TIMEOUT_S, single_use_containers=True)
    def check_gpu_remote(gpu_ok: bool) -> str:
        require_gpu_ok(gpu_ok)
        return run_check_gpu()

    @app.local_entrypoint()
    def check(gpu: bool = False):
        """T285: imports and one synthetic who tick in the vLLM image (CPU, no GPU, no Volume); T287: the objx crop on a synthetic
        tick; prints `check ok`. --gpu (T287, needs LV_MODAL_GPU_OK=1): also the objx engine loaded on the L40S and one generate."""
        print(check_remote.remote())
        if gpu:
            require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
            print(check_gpu_remote.remote(True))

    @app.local_entrypoint()
    def score_main(rows: str, plan: str = "", thresholds: str = ""):
        """T170 scoring on the local CPU: rows.jsonl fetched with `modal volume get`; plan = the dev plan file (optional filter)."""
        score_arms(rows, plan, thresholds)

    @app.local_entrypoint()
    def merge_main():
        print(json.dumps(merge.remote(), indent=1))

    @app.local_entrypoint()
    def parity_main(plan_volume: str, stamp: str = "", quant: str = "none", limit: int = 0, phrase_map: str = "",
                    gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS, max_num_batched_tokens: int = 0,
                    frames: int = 8, as_video: bool = False, max_pixels: int = 0):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        check_quant(quant)
        check_arm(frames, max_pixels)
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        pm_text = pathlib.Path(phrase_map).read_text() if phrase_map else ""
        if pm_text:
            json.loads(pm_text)
        pm_name = pathlib.Path(phrase_map).name if phrase_map else ""
        print(json.dumps(parity.remote(plan_volume, stamp, quant, limit, pm_text, pm_name, gpu_util, max_num_seqs,
                                           max_num_batched_tokens, frames, as_video, max_pixels), indent=1))
        print(f"rows on Volume {A.VOLUME}: /runs/attrib_dense/{stamp}/")

    @app.local_entrypoint()
    def bench_main(quant: str = "none", gpu_util: float = GPU_UTIL, max_num_seqs: int = MAX_NUM_SEQS,
                   max_num_batched_tokens: int = 0, frames: int = 8, as_video: bool = False, max_pixels: int = 0):
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        check_quant(quant)
        check_arm(frames, max_pixels)
        print(json.dumps(bench.remote(quant, gpu_util, max_num_seqs, max_num_batched_tokens, frames, as_video, max_pixels), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["compare", "score", "t273-score", "t273-kp-plan", "who-face-plan", "who-dry", "who-score",
                                    "t294-dry", "t294-score"])
    ap.add_argument("ref", help="compare: reference rows.jsonl; score / t273-score / who-score: rows.jsonl of a run directory; "
                                "t273-kp-plan / who-face-plan: output JSON (logs/t273/kp_plan.json, logs/t285/face_plan.json); "
                                "who-dry: output folder (logs/t285/dry); t294-dry: output JSON; t294-score: rows.jsonl")
    ap.add_argument("more", nargs="*", default=[], help="t294-score: more rows.jsonl (arms run in separate jobs)")
    ap.add_argument("--stored", default=T294_STORED, help="t294-score: the stored M172 control rows (parity read)")
    ap.add_argument("--n-clips", type=int, default=T294_DRY_CLIPS, help="t294-dry: clips of the plan cut (0 = all)")
    ap.add_argument("new", nargs="?", default="", help="compare: new rows.jsonl; score: dev plan file (optional)")
    ap.add_argument("--thresholds", default="", help='score: "model=thr,..." (defaults: DEFAULT_THRESHOLDS)')
    ap.add_argument("--summary", default="", help="t273-score: the run's summary.json (engine memory for the T1 rule)")
    ap.add_argument("--clips-dir", default="logs/ava/clips_dev", help="t273-kp-plan: dev clips (gt json)")
    ap.add_argument("--pose-dir", default="logs/t248/pose_yolo26s-pose", help="t273-kp-plan: `pose_replay_t248.py extract` output")
    ap.add_argument("--plan", default="", help="t273-kp-plan / who-face-plan / who-dry: dev plan file (default: every clip in --clips-dir)")
    ap.add_argument("--face-plan", default="logs/t285/face_plan.json", help="who-dry: the who-face-plan output")
    ap.add_argument("--control", default="logs/t273/judge_full/judge_full/rows.jsonl", help="who-score: rows with the bac4b_v2 control")
    ap.add_argument("--out", default="", help="who-score: report JSON")
    a = ap.parse_args()
    if a.cmd == "who-face-plan":
        who_face_plan(a.clips_dir, a.ref, a.plan)
    elif a.cmd == "who-dry":
        print(json.dumps(who_plan("<stamp>", who_arms(T285_DEFAULT_ARMS)), indent=1))
        who_dry(a.ref, a.clips_dir, a.face_plan, a.plan or "logs/ava/plan_dev.json")
    elif a.cmd == "who-score":
        who_score(a.ref, a.control, a.out)
    elif a.cmd == "compare":
        compare(a.ref, a.new)
    elif a.cmd == "t273-score":
        t273_score(a.ref, a.summary)
    elif a.cmd == "t273-kp-plan":
        t273_kp_plan(a.clips_dir, a.pose_dir, a.ref, a.plan)
    elif a.cmd == "t294-dry":
        n_stored = len(stored_p_yes(A.read_rows(ROOT / T294_STORED))) if (ROOT / T294_STORED).exists() else 0
        print(json.dumps(t294_plan("<stamp>", t294_arms(), DEV_PLAN, 0, n_stored), indent=1))
        t294_dry(a.clips_dir, a.plan or "logs/ava/plan_dev.json", a.ref, a.n_clips or None)
    elif a.cmd == "t294-score":
        t294_score([a.ref, *([a.new] if a.new else []), *a.more], a.stored, a.out)
    else:
        score_arms(a.ref, a.new, a.thresholds)
