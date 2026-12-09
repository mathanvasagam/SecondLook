"""T144: the SAM 3 tracker's image encoder on TensorRT BF16, and frame preparation on the GPU (app `lv-sam3-trt`, A10).

T158: `LV_TRT_GPU` (A10 default, L40S, A100-40GB) picks the Modal GPU of build, parity and bench; the engine, build_record.json and
`<engine>.gpu.json` (device name and compute capability of the build GPU) go to `<ENGINE_DIR>/<a10|l40s|a100-40>/`. The first A10 build
sits flat in ENGINE_DIR and is still read on an A10. Use the same LV_TRT_GPU for the three commands:
    LV_TRT_GPU=L40S LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::build_main

    LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::build_main
    LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::parity_main
    LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::bench_main
    LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::step_bench [--dry-run]      # T233 A3, always the L40S (its engine)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_sam3_trt.py::prune_parity_main [--dry-run]   # T239: pruned vs keep-all session, 600 steps, L40S
LV_MODAL_GPU_OK is checked by each local entrypoint (T233: no longer at import, so the file imports for the tests and checks).

The module exported: `Sam3TrackerVideoModel.vision_encoder` (Transformers 5.20.2, `models/sam3_tracker_video/modeling_sam3_tracker_video.py`),
built by `AutoModel.from_config(config.vision_config)` = `Sam3VisionModel` (`models/sam3/modeling_sam3.py`: ViT backbone + FPN neck).
`Sam3TrackerVideoModel.get_image_features` (the ticket's lines 1813-1889 of the 5.20.x file; exact lines not re-counted here, see the
report of T144) calls it once per frame and reads only `fpn_hidden_states` (4 levels, 1008 px -> 288, 144, 72, 36 tokens per side) and
`fpn_position_encoding`; it then applies `mask_decoder.conv_s0/conv_s1` and flattens, in PyTorch, after the engine. The engine returns the
four `fpn_hidden_states` (BF16); the position encodings do not depend on the input, so they are taken once from an eager pass and reused.

`build_main`: exports that module at (1, 3, 1008, 1008) to a Torch-TensorRT BF16 engine under the Volume path /models/sam3_trt/
(mounted at /vol) with build_record.json; a non-zero exit when any node of the compiled graph is not in TensorRT.
`parity_main`: 120 frames of DanceTrack 0004 at the live cadence, 4 objects from GT boxes at the first frame, one session per arm;
arms reference (processor + eager), GPU prep + eager, GPU prep + TensorRT. Mask IoU and presence against the reference, per object.
`bench_main`: p50/p95 per frame for 1 and 4 objects, split into prep, image encoder, the rest of the step, and peak device memory.
The functions marked "copy" are copies of scripts/modal_vjepa_trt.py or scripts/modal_vjlm_confirm.py (the container imports neither
script); tests/unit/test_modal_sam3_trt.py compares them with the originals. Nothing here imports torch or tensorrt at load.
"""
import contextlib
import json
import math
import os
import pathlib
import subprocess
import threading
import time
import types

try:
    import modal
except ImportError:  # the local side of the tests needs no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = "lv-sam3-trt"
VOLUME = "lv-bench"
V = "/vol"                       # Volume mount, as in scripts/modal_vjlm_confirm.py
HF_SAM3_ID = "facebook/sam3"     # copy of the confirm script
ENGINE_DIR = f"{V}/models/sam3_trt"                  # Volume path /models/sam3_trt/
ENGINE_FILE = "image_encoder_bf16.pt2"
RECORD_FILE = "build_record.json"
# T296: `--precision fp8` (the default of build_main): ModelOpt FP8 Q/DQ on the image encoder (Torch-TensorRT examples/dynamo/vgg16_ptq.py),
# calibrated on DanceTrack 0004 frames (not AVA), the FPN neck left out (its transposed convolutions run in FP32, T152). bf16 = the T152 engine.
PRECISIONS = ("fp8", "bf16")
FP8_CALIB_FRAMES = 16
FP8_DISABLED = ("*neck*",)
RUNS_DIR = f"{V}/runs/sam3_trt"                      # Volume path /runs/sam3_trt/<stamp>/report.json
CLIP_DIR = f"{V}/dancetrack/0004"                    # frames img1/NNNNNNNN.jpg, gt.txt, seqinfo.ini (as modal_vjlm_confirm.sam_multi_selftest)
GPU_TAGS = {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}   # T158: copy of scripts/modal_vjepa_trt.py


def gpu_choice(value: str | None) -> str:
    """T158 (copy): `LV_TRT_GPU` -> the Modal GPU of build, parity and bench: "A10" (unset or empty), "L40S" or "A100-40GB"; else an error."""
    if value in (None, ""):
        return "A10"
    if value not in GPU_TAGS:
        raise ValueError(f"LV_TRT_GPU {value!r}: must be one of {tuple(GPU_TAGS)}")
    return value


GPU = gpu_choice(os.environ.get("LV_TRT_GPU"))      # read where the script is loaded; baked into the container env below
TIMEOUT_S = 3600

# Pins: those of scripts/modal_vjepa_trt.py (see there for where each comes from).
PIP_TORCH = ["torch==2.14.0", "torchvision==0.29.0"]
PIP_TRT = ["torch-tensorrt==2.14.0", "tensorrt==11.1.0.106"]
PIP_MODEL = ["transformers==5.20.2", "av==19.0.2", "PyYAML==6.0.2", "accelerate==1.12.0"]
PIP_LOWER = ["numpy", "pillow>=13.0.0"]
PIP_FP8 = ["nvidia-modelopt==0.48.0", *PIP_TORCH]      # T296: = modal_vjepa_trt.PIP_FP8

# The live shape: the processor squashes every frame to 1008 x 1008 (Sam3ImageProcessor.size), whatever the size of the JPEG.
IMAGE_SIZE = 1008
ENCODER_INPUT = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
WORKSPACE_GIB = 8
# Live sizes: JPEG frames of 640 px width from the ring (sam_multi_selftest: q90), a step every SAM_PERIOD (confirm script: 0.25 s).
JPEG_WIDTH, JPEG_QUALITY = 640, 90
STEP_PERIOD_S = 0.25
DEFAULT_FPS = 20.0               # DanceTrack frame rate when seqinfo.ini is absent
N_FRAMES, N_OBJECTS = 120, 4
IOU_GATE = 0.95
BENCH_FRAMES, BENCH_WARMUP = 50, 5
DIVERGE = 0.05                   # an arm differs from the reference on a frame when 1 - IoU > DIVERGE
CUDNN_DETERMINISTIC, ALLOW_TF32 = True, False    # numerics switches, the same for every arm
REPEAT_ARM = "reference_repeat"  # the reference path run again in a fresh session: the noise floor; reported, not gated
ARMS = ("reference", REPEAT_ARM, "gpu_prep+eager", "gpu_prep+trt")           # name; the first is the reference
ARM_SETUP = {ARMS[0]: ("cpu", False), REPEAT_ARM: ("cpu", False), ARMS[2]: ("gpu", False), ARMS[3]: ("gpu", True)}     # name: (prep, TensorRT encoder?)
UNGATED_ARMS = (REPEAT_ARM,)
GT_HIT_IOU = 0.5                 # box IoU against the GT box from which a frame counts as a hit
PREP_ROUND_U8 = True             # the processor resizes uint8 images (torchvision rounds back to uint8); parity reports both variants


def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: gpu_ok is not true (set LV_MODAL_GPU_OK=1 on the local side)")


# ---------------------------------------------------------------------------------------------- copies
def scale_box(box, k: float) -> list:
    """copy of the confirm script."""
    return [float(v) * k for v in box]


def percentile(xs: list, q: float) -> float:
    """copy of scripts/modal_vjepa_trt.py: linear-interpolated percentile (q in 0..100) of a non-empty list."""
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fallback_nodes(nodes: list) -> list:
    """copy of scripts/modal_vjepa_trt.py. `nodes`: [(op, name, kind)] of the compiled graph, kind = class name of a call_module's module or
    the target of a call_function. -> names of the nodes that do not run in TensorRT: a call_module whose class is not a Torch-TensorRT
    engine module, a call_function other than `getitem`, a call_method. placeholder, output and get_attr nodes are not computation."""
    out = []
    for op, name, kind in nodes:
        if op == "call_module" and "TensorRTModule" not in str(kind) or op == "call_function" and "getitem" not in str(kind) or op == "call_method":
            out.append(name)
    return out


def _smi_used() -> int | None:
    """copy of scripts/modal_vjepa_trt.py."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


class UsedPeak:
    """copy of scripts/modal_vjepa_trt.py: highest device-wide nvidia-smi `memory.used` (MiB) seen by a sampling thread."""

    def __init__(self, period_s: float = 0.25) -> None:
        self.period_s, self.peak = period_s, 0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period_s)

    def sample(self) -> None:
        v = _smi_used()
        if v is not None:
            self.peak = max(self.peak, v)

    def start(self) -> "UsedPeak":
        self.sample()
        self._thr.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thr.join(5)
        self.sample()
        return self.peak


# ---------------------------------------------------------------------------------------------- pure helpers (tested)
def parse_frame_rate(text: str, default: float = DEFAULT_FPS) -> float:
    """`frameRate=` of a MOT `seqinfo.ini`; `default` when absent or not a positive number."""
    for ln in text.splitlines():
        key, _, val = ln.partition("=")
        if key.strip().lower() == "framerate":
            try:
                v = float(val)
            except ValueError:
                return default
            return v if v > 0 else default
    return default


def cadence_frames(first: int, fps: float, present, n: int = N_FRAMES, period_s: float = STEP_PERIOD_S) -> list:
    """Frame numbers the live tracker steps on: the tracker polls every `period_s` of video time and takes the newest stored frame whose
    time is at or before that tick, so tick k (time k * period_s after `first`) takes the newest frame in `present` that is
    <= first + floor(k * period_s * fps). A tick that would repeat the previous frame is skipped. At most `n` frames; stops once the
    tick time is past the last stored frame."""
    if fps <= 0 or period_s <= 0:
        raise ValueError("fps and period_s must be positive")
    stored = sorted(f for f in set(present) if f >= first)
    out: list = []
    for k in range(n):
        t = first + math.floor(k * period_s * fps + 1e-9)
        if not stored or t > stored[-1]:
            break
        f = max((x for x in stored if x <= t), default=None)
        if f is not None and (not out or f != out[-1]):
            out.append(f)
    return out


def mask_iou(a, b) -> float:
    """IoU of two bool masks of the same shape. Both empty = 1.0, exactly one empty = 0.0."""
    import numpy as np
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"mask shapes differ: {a.shape} vs {b.shape}")
    na, nb = bool(a.any()), bool(b.any())
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())


def presence(mask) -> bool:
    """An object is present on a frame when its mask is not empty (the stepper reports no box for an empty mask)."""
    import numpy as np
    return bool(np.asarray(mask).any())


def object_summary(ious: list, present_ref: list, present_arm: list, frames: list, threshold: float = IOU_GATE) -> dict:
    """One object over the replayed frames. `frames` labels the entries. -> worst frame, first frame below `threshold`, mean, and the
    frames where the presence differs."""
    if not ious or not len(ious) == len(present_ref) == len(present_arm) == len(frames):
        raise ValueError("ious, presence lists and frames must be non-empty and of the same length")
    w = min(range(len(ious)), key=ious.__getitem__)
    below = next((i for i, v in enumerate(ious) if v < threshold), None)
    mismatch = [frames[i] for i in range(len(ious)) if present_ref[i] != present_arm[i]]
    d = next((i for i, v in enumerate(ious) if v < 1.0 - DIVERGE), None)     # first frame where arm and reference differ by > DIVERGE
    after = ious[d + 1:] if d is not None else []
    return {"worst_iou": ious[w], "worst_frame": frames[w], "first_frame_below": None if below is None else frames[below],
            "mean_iou": sum(ious) / len(ious), "n_below": sum(v < threshold for v in ious), "presence_mismatch_frames": mismatch,
            "first_frame_diverged": None if d is None else frames[d], "worst_iou_after_diverged": min(after) if after else None}


def mask_to_xyxy(mask):
    """copy of the confirm script: tight pixel box [x0, y0, x1, y1] of a bool mask, or None for an empty mask."""
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def box_iou(a, b) -> float:
    """IoU of two xyxy boxes; 0.0 when the union is empty."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def client_scale(client_width: float, mask) -> float:
    """Factor from mask pixels to client pixels: client width / mask width (as `Sam3Stepper` maps boxes out)."""
    return client_width / mask.shape[-1]


def gt_summary(masks: list, gt_boxes: list, threshold: float = GT_HIT_IOU, scale: float = 1.0) -> dict:
    """One object of one arm against the GT: `masks` the predicted masks per frame, `gt_boxes` the GT xyxy box (client pixels) of the same
    frame or None. Each mask box is multiplied by `scale` (client width / mask width) before the IoU.
    Frames without a GT box are skipped (`n_skipped`). -> hits (box IoU >= `threshold`), mean box IoU over the compared frames, frames
    with no mask (an empty mask scores 0), compared frames."""
    if len(masks) != len(gt_boxes):
        raise ValueError("masks and gt_boxes must have the same length")
    ious, no_mask, skipped = [], 0, 0
    for m, g in zip(masks, gt_boxes, strict=True):
        if g is None:
            skipped += 1
            continue
        b = mask_to_xyxy(m)
        no_mask += b is None
        ious.append(0.0 if b is None else box_iou(scale_box(b, scale), g))
    return {"hits": sum(v >= threshold for v in ious), "mean_box_iou": sum(ious) / len(ious) if ious else None, "n_no_mask": no_mask,
            "n_compared": len(ious), "n_skipped": skipped}


def mask_order(ids: list) -> list:
    """GT ids in the order of the mask index: `Tracker.step` gives the session `sorted(seeds)` (the labels `P{id}`), so mask o is
    the person `mask_order(ids)[o]`, not `ids[o]`."""
    return sorted(ids, key=lambda i: f"P{i}")


def gt_objects(masks: list, gt_boxes: dict, ids: list, scale: float = 1.0) -> dict:
    """`gt_summary` per person: -> {`P{id}`: summary}; `masks` is the masks per frame ([object, h, w]), each mask index paired with its own id."""
    return {f"P{i}": gt_summary([m[o] for m in masks], gt_boxes[i], scale=scale) for o, i in enumerate(mask_order(ids))}


def gt_total(objs: dict) -> dict:
    """Totals over the objects of `gt_summary`: hits, compared, no-mask and skipped frames; mean box IoU over all compared pairs."""
    n = sum(s["n_compared"] for s in objs.values())
    tot = sum((s["mean_box_iou"] or 0.0) * s["n_compared"] for s in objs.values())
    return {"hits": sum(s["hits"] for s in objs.values()), "n_compared": n, "mean_box_iou": tot / n if n else None,
            "n_no_mask": sum(s["n_no_mask"] for s in objs.values()), "n_skipped": sum(s["n_skipped"] for s in objs.values())}


def gt_line(total: dict) -> str:
    mean = "n/a" if total["mean_box_iou"] is None else f"{total['mean_box_iou']:.4f}"
    return (f"hits (box IoU >= {GT_HIT_IOU}) {total['hits']}/{total['n_compared']}, mean box IoU {mean}, frames with no mask {total['n_no_mask']}, "
            f"skipped (no GT box) {total['n_skipped']}")


def arm_passes(per_object: dict, threshold: float = IOU_GATE) -> bool:
    """Gate: IoU >= threshold for every object and frame, and the same presence on every frame."""
    return bool(per_object) and all(s["worst_iou"] >= threshold and not s["presence_mismatch_frames"] for s in per_object.values())


def check_build(fallbacks: list) -> list:
    """The reasons a build fails: [] when no node of the compiled graph runs in PyTorch."""
    return [f"{len(fallbacks)} node(s) fall back to PyTorch: {fallbacks[:8]}"] if fallbacks else []


TRT_ERROR_MARKS = ("Could not find any implementation", "Could not infer output types")


def trt_error_lines(lines: list) -> list:
    """The TensorRT log lines that name a node with no implementation (the node name is part of the line)."""
    return [ln for ln in lines if any(m in ln for m in TRT_ERROR_MARKS)]


def fp32_wrapper(conv):
    """`conv` (an nn.ConvTranspose2d) run in FP32: weights and bias FP32, input cast to FP32, output cast back to the input dtype."""
    import torch

    class Fp32Layer(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner.float()

        def forward(self, x):
            return self.inner(x.float()).to(x.dtype)

    return Fp32Layer(conv)


def fp32_transposed_convs(root) -> list:
    """Replaces every nn.ConvTranspose2d under `root` (found by module type) with an FP32 wrapper, in place; -> the replaced names."""
    import torch
    names = [n for n, m in root.named_modules() if isinstance(m, torch.nn.ConvTranspose2d)]
    for n in names:
        parent_name, _, leaf = n.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        setattr(parent, leaf, fp32_wrapper(getattr(parent, leaf)))
    return names


def build_record(versions: dict, build_s: float, layers: int, fallbacks: list, trt_segments: int, input_shape, engine_bytes: int | None,
                 outputs: list, fp32_layers: list | None = None) -> dict:
    return {"versions": versions, "precision": "bf16", "fp32_layers": fp32_layers or [],
            "build_seconds": round(build_s, 1), "workspace_cap_gib": WORKSPACE_GIB,
            "exported_module": "Sam3TrackerVideoModel.vision_encoder (Sam3VisionModel)", "outputs": outputs,
            "layer_count_exported_graph": layers, "trt_segments": trt_segments, "layers_not_in_tensorrt": fallbacks,
            "input_shape": list(input_shape), "engine_bytes": engine_bytes, "ok": not check_build(fallbacks)}


def stage_stats(xs: list) -> dict:
    return {"n": len(xs), "p50": percentile(xs, 50), "p95": percentile(xs, 95), "min": min(xs), "max": max(xs)}


def make_report(stamp: str, versions: dict, frames: list, fps: float, n_objects: int, prep: dict, arms: dict, seconds: float) -> dict:
    """`arms` {name: {"objects": {id: object_summary}}} for the non-reference arms; the gate of each is stored."""
    gates = {n: arm_passes(a["objects"]) for n, a in arms.items() if n not in UNGATED_ARMS}
    return {"stamp": stamp, "versions": versions, "iou_gate": IOU_GATE, "n_frames": len(frames), "first_frame": frames[0], "last_frame": frames[-1], "frames": frames, "fps": fps,
            "step_period_s": STEP_PERIOD_S, "n_objects": n_objects, "prep": prep, "arms": arms, "gates": gates,
            "all_gates_pass": bool(gates) and all(gates.values()), "seconds": seconds}


def arm_line(objs: dict) -> str:
    """Per arm: worst IoU, worst IoU after the first frame that differs by > DIVERGE (per object, the lowest), pairs under the gate."""
    worst = min(s["worst_iou"] for s in objs.values())
    after = [s["worst_iou_after_diverged"] for s in objs.values() if s.get("worst_iou_after_diverged") is not None]
    n_below = sum(s["n_below"] for s in objs.values())
    return f"worst IoU {worst:.4f}, worst after first divergence {'none' if not after else format(min(after), '.4f')}, (object, frame) pairs < {IOU_GATE}: {n_below}"


def gate_lines(report: dict) -> list:
    out = []
    for n, a in report["arms"].items():
        objs = a["objects"]
        mism = sum(len(s["presence_mismatch_frames"]) for s in objs.values())
        verdict = "not gated" if n not in report["gates"] else "PASS" if report["gates"][n] else "FAIL"
        out.append(f"{n}: {arm_line(objs)}, presence mismatches {mism}: {verdict}")
    return out


# ---------------------------------------------------------------------------------------------- GPU frame preparation
def prep_params(image_processor) -> dict:
    """Resize target, mean and std read from the processor's image processor (so the GPU path follows what the processor does)."""
    size = image_processor.size
    return {"height": int(size["height"]), "width": int(size["width"]),
            "mean": [float(v) for v in image_processor.image_mean], "std": [float(v) for v in image_processor.image_std]}


def gpu_pixel_values(rgb, params: dict, round_u8: bool = PREP_ROUND_U8, device: str = "cuda"):
    """The processor's resize and normalisation on the GPU. `rgb`: uint8 numpy [H, W, 3] (the CPU JPEG decode) -> float32 [3, h, w] on
    `device`: bilinear resize (antialiased) to the processor's size, rounded back to uint8 levels when `round_u8` (as the processor's
    resize of a uint8 image), then (x / 255 - mean) / std."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(params["height"], params["width"]), mode="bilinear", antialias=True, align_corners=False)
    if round_u8:
        x = x.round().clamp(0, 255)
    mean = torch.tensor(params["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(params["std"], device=device).view(1, 3, 1, 1)
    return ((x / 255 - mean) / std)[0]


# ---------------------------------------------------------------------------------------------- container side
def versions_now() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("torch", "torchvision", "torch-tensorrt", "tensorrt", "transformers", "numpy", "pillow"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    try:
        import torch
        out["cuda"], out["gpu"] = torch.version.cuda, torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError, AssertionError) as e:
        out["cuda"] = f"unavailable: {e}"
    return out


def load_clip(n: int = N_FRAMES, period_s: float = STEP_PERIOD_S) -> dict:
    """DanceTrack 0004 from the Volume: the cadence frames as JPEGs of JPEG_WIDTH px (q90, as the ring holds them), the client size, and
    the GT boxes of the first frame for the N_OBJECTS highest ids (as modal_vjlm_confirm.sam_multi_selftest). T239: `period_s` is the
    tracker's step period (STEP_PERIOD_S; the camera rate for the pruning parity)."""
    import io

    from PIL import Image
    root = pathlib.Path(CLIP_DIR)
    gt: dict = {}
    for ln in (root / "gt.txt").read_text().splitlines():
        f, i, x, y, w, h = (int(float(v)) for v in ln.split(",")[:6])
        gt.setdefault(f, {})[i] = [x, y, x + w, y + h]
    ini = root / "seqinfo.ini"
    fps = parse_frame_rate(ini.read_text() if ini.is_file() else "")
    present = {int(p.stem) for p in (root / "img1").glob("*.jpg")}
    both = present & set(gt)
    if not both:
        raise RuntimeError(f"no frame is in both {root / 'img1'} and gt.txt")
    frames = cadence_frames(min(both), fps, present, n, period_s)
    if not frames or frames[0] not in gt:
        raise RuntimeError("the first cadence frame is not in gt.txt")
    ids = sorted(gt[frames[0]], reverse=True)[:N_OBJECTS]
    if len(ids) < N_OBJECTS:
        raise RuntimeError(f"frame {frames[0]} has {len(ids)} GT boxes, need {N_OBJECTS}")
    jpegs, size = [], None
    for fn in frames:
        im = Image.open(root / "img1" / f"{fn:08d}.jpg").convert("RGB")
        size = list(im.size)
        b = io.BytesIO()
        im.resize((JPEG_WIDTH, round(JPEG_WIDTH * im.size[1] / im.size[0]))).save(b, "JPEG", quality=JPEG_QUALITY)
        jpegs.append(b.getvalue())
    return {"frames": frames, "jpegs": jpegs, "size": size, "fps": fps, "ids": ids, "boxes": {i: gt[frames[0]][i] for i in ids},
            "gt_boxes": {i: [gt.get(fn, {}).get(i) for fn in frames] for i in ids}}


class EncoderSwap:
    """Swaps `model.vision_encoder.forward` between the eager encoder and the TensorRT engine, and times either (device-synchronised) when
    `timing` is on. The engine returns the four `fpn_hidden_states`; `get_image_features` gets them with the eager pass's position
    encodings (they do not depend on the input) in a plain namespace, the only two fields it reads."""

    def __init__(self, model, engine=None) -> None:
        import torch
        self.torch, self.model, self.engine = torch, model, engine
        self.enc = model.vision_encoder
        self.eager = self.enc.forward
        self.dtype = next(self.enc.parameters()).dtype
        self.timing, self.seconds, self.calls = False, 0.0, 0
        self.pos = None
        if engine is not None:
            with torch.no_grad():
                self.pos = tuple(p.detach().clone() for p in self.eager(torch.zeros(ENCODER_INPUT, device="cuda", dtype=self.dtype),
                                                                        return_dict=True).fpn_position_encoding)

    def _timed(self, fn, *a, **k):
        torch = self.torch
        if self.timing:
            torch.cuda.synchronize()
            t = time.perf_counter()
        out = fn(*a, **k)
        if self.timing:
            torch.cuda.synchronize()
            self.seconds += time.perf_counter() - t
        self.calls += 1
        return out

    def _eager(self, x, *a, **k):
        return self._timed(self.eager, x, *a, **k)

    def _trt(self, x, *a, **k):
        def run():
            outs = self.engine(x.to("cuda", self.dtype).contiguous())
            return types.SimpleNamespace(fpn_hidden_states=tuple(outs), fpn_position_encoding=self.pos)
        return self._timed(run)

    def use(self, trt: bool) -> None:
        if trt and self.engine is None:
            raise RuntimeError("no engine loaded")
        self.enc.forward = self._trt if trt else self._eager

    def reset(self) -> None:
        self.seconds, self.calls = 0.0, 0


class Tracker:
    """The group step of `Sam3Stepper` in scripts/modal_vjlm_confirm.py (`open_group`, `step_group`), with the prep selectable
    ("cpu" = the processor, as today; "gpu" = `gpu_pixel_values`) and the encoder swappable through `EncoderSwap`. `step` returns the
    masks at the size of the decoded JPEG, [n_objects, h, w] bool (numpy), and the split of the step in seconds."""

    def __init__(self, model, processor, swap: EncoderSwap) -> None:
        import torch
        self.torch, self.model, self.processor, self.swap = torch, model, processor, swap
        self.dev, self.dtype = "cuda", torch.bfloat16
        self.params = prep_params(processor.image_processor)

    def open(self, size) -> dict:
        return {"session": None, "size": size, "people": [], "n": 0}

    def step(self, g: dict, jpeg: bytes, seeds: dict | None, prep: str, timing: bool = False):
        import io

        import numpy as np
        from PIL import Image
        torch = self.torch
        sync = torch.cuda.synchronize if timing else (lambda: None)
        self.swap.timing = timing
        self.swap.reset()
        sync()
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        k = 1.0 if g["size"] is None else w / g["size"][0]
        if prep == "cpu":
            inputs = self.processor(images=img, device=self.dev, return_tensors="pt")
            pixels, original = inputs.pixel_values[0], inputs.original_sizes[0]
        else:
            pixels, original = gpu_pixel_values(np.asarray(img), self.params), torch.tensor([h, w])
        pixels = pixels.to(self.dev, dtype=self.dtype)
        sync()
        t1 = time.perf_counter()
        if seeds:
            g["session"] = self.processor.init_video_session(inference_device=self.dev, processing_device="cpu",
                                                             video_storage_device="cpu", dtype=self.dtype)
            g["people"] = sorted(seeds)
            self.processor.add_inputs_to_inference_session(
                inference_session=g["session"], frame_idx=0, obj_ids=list(range(len(g["people"]))),
                input_boxes=[[scale_box(seeds[p], k) for p in g["people"]]], original_size=original)
        with torch.no_grad():
            out = self.model(inference_session=g["session"], frame=pixels)
        mk = self.processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]])[0]
        masks = np.asarray(mk.cpu()).astype(bool).reshape(-1, h, w)
        sync()
        t2 = time.perf_counter()
        enc = self.swap.seconds
        return masks, {"prep": t1 - t0, "encoder": enc, "rest": (t2 - t1) - enc, "total": t2 - t0}


def _load_model(stamp: str = ""):
    import torch
    from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
    t = time.time()
    processor = Sam3TrackerVideoProcessor.from_pretrained(HF_SAM3_ID)
    model = Sam3TrackerVideoModel.from_pretrained(HF_SAM3_ID).to("cuda", dtype=torch.bfloat16).eval()
    wrapped = fp32_transposed_convs(model.vision_encoder.neck)
    print(f"[{stamp}] model loaded in {time.time() - t:.1f} s; FP32 transposed convolutions in the neck: {wrapped}", flush=True)
    model.fp32_layers = wrapped
    return model, processor


def _load_trt(path: str):
    import torch_tensorrt
    return torch_tensorrt.load(path).module()


def check_precision(precision: str) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}: expected one of {PRECISIONS}")
    return precision


def engine_file(precision: str) -> str:
    """T296: bf16 keeps the T152 name (ENGINE_FILE); fp8 -> image_encoder_fp8.pt2."""
    return ENGINE_FILE if check_precision(precision) == "bf16" else f"image_encoder_{precision}.pt2"


def record_file(precision: str) -> str:
    return RECORD_FILE if check_precision(precision) == "bf16" else f"build_record_{precision}.json"


# T296: copies of modal_vjepa_trt.fp8_quant_cfg / fp8_quantize / fp8_export_mode (this image has only this file; tests/unit/test_fp8_t296.py
# checks they behave the same)
def fp8_quant_cfg(mtq, disabled=FP8_DISABLED) -> dict:
    """ModelOpt's FP8_DEFAULT_CFG (per-tensor FP8 weights and activations, max calibration) with the `disabled` name patterns off."""
    import copy
    cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for pattern in disabled:
        if isinstance(cfg["quant_cfg"], list):   # ModelOpt >= 0.4x: ordered entries, the last match wins
            cfg["quant_cfg"].append({"quantizer_name": pattern, "enable": False})
        else:                                   # older flat dict
            cfg["quant_cfg"][pattern] = {"enable": False}
    return cfg


def fp8_quantize(module, calib: list, disabled=FP8_DISABLED, mtq=None) -> dict:
    """Inserts FP8 Q/DQ into `module` in place (`mtq.quantize`, amax from one forward per tensor of `calib`). -> a plain record."""
    import torch
    if mtq is None:
        import modelopt.torch.quantization as mtq

    def loop(m) -> None:
        with torch.no_grad():
            for x in calib:
                m(x)
    mtq.quantize(module, fp8_quant_cfg(mtq, disabled), forward_loop=loop)
    n = sum(1 for _, m in module.named_modules() if getattr(getattr(m, "weight_quantizer", None), "is_enabled", False))
    return {"scheme": "FP8_DEFAULT_CFG", "calibration_inputs": len(calib), "quantized_weight_layers": int(n), "disabled": list(disabled)}


def fp8_export_mode(quant: bool):
    """ModelOpt's `export_torch_mode` around export and compile of a quantised module (as its Torch-TensorRT example); else a no-op."""
    if not quant:
        return contextlib.nullcontext()
    from modelopt.torch.quantization.utils import export_torch_mode
    return export_torch_mode()


def engine_dir(gpu: str | None = None) -> pathlib.Path:
    """T158: where the engine of `gpu` (default: this run's GPU) is written: `<ENGINE_DIR>/<tag>/`."""
    return pathlib.Path(ENGINE_DIR, GPU_TAGS[gpu_choice(gpu or GPU)])


def engine_path(gpu: str | None = None) -> pathlib.Path:
    """T158: the engine file for `gpu`: the tagged folder; on an A10 the flat `<ENGINE_DIR>/` of the first build when the tagged file is not
    there (the confirm script reads it the same way). A missing engine gives the tagged path."""
    gpu = gpu_choice(gpu or GPU)
    tagged = engine_dir(gpu) / ENGINE_FILE
    flat = pathlib.Path(ENGINE_DIR, ENGINE_FILE)
    return flat if gpu == "A10" and not tagged.is_file() and flat.is_file() else tagged


def gpu_record(modal_gpu: str, device_name: str, capability) -> dict:
    """T158 (copy): what is written next to the engine (`<engine>.gpu.json`): the `torch.cuda.get_device_name()` and compute capability of
    the build GPU; the confirm service refuses the engine on any other GPU."""
    return {"modal_gpu": modal_gpu, "tag": GPU_TAGS[modal_gpu], "gpu": device_name, "capability": list(capability)}


def write_gpu_record(engine: pathlib.Path, modal_gpu: str) -> dict:
    """T158 (copy): writes `gpu_record` of the running device next to `engine` (container side)."""
    import torch
    rec = gpu_record(modal_gpu, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    engine.with_name(engine.name + ".gpu.json").write_text(json.dumps(rec, indent=1))
    return rec


def _engine_path() -> pathlib.Path:
    path = engine_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run build_main first (LV_TRT_GPU={GPU})")
    return path


def _build_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None, precision: str = "bf16") -> dict:
    require_gpu_ok(gpu_ok)
    import torch
    import torch_tensorrt
    if vol_reload:
        vol_reload()
    out_dir = engine_dir()                  # T158: <ENGINE_DIR>/<gpu tag>/
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = versions_now()
    print(f"[build] versions {versions}; used GPU memory {_smi_used()} MiB", flush=True)
    model, processor = _load_model("build")
    # A real preprocessed frame as the example input (the engine is fixed to its shape).
    import io

    from PIL import Image
    clip = load_clip(1)
    img = Image.open(io.BytesIO(clip["jpegs"][0])).convert("RGB")
    x = processor(images=img, device="cuda", return_tensors="pt").pixel_values.to("cuda", torch.bfloat16).contiguous()
    if tuple(x.shape) != ENCODER_INPUT:
        raise RuntimeError(f"the processor gives {tuple(x.shape)}, expected {ENCODER_INPUT}")

    class Wrap(torch.nn.Module):
        """vision_encoder -> the four FPN feature maps (the tensors `get_image_features` reads)."""

        def __init__(self, enc) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, v):
            return tuple(self.enc(v, return_dict=True).fpn_hidden_states)

    wrap = Wrap(model.vision_encoder).eval()
    with torch.no_grad():
        ref = wrap(x)
    outputs = [list(o.shape) for o in ref]
    fp8, quant = None, check_precision(precision) == "fp8"
    if quant:                       # T296: amax from the processor's input on FP8_CALIB_FRAMES DanceTrack frames
        calib = [processor(images=Image.open(io.BytesIO(j)).convert("RGB"), device="cuda", return_tensors="pt").pixel_values
                 .to("cuda", torch.bfloat16).contiguous() for j in load_clip(FP8_CALIB_FRAMES)["jpegs"]]
        fp8 = fp8_quantize(wrap, calib, FP8_DISABLED)
        print(f"[build] FP8 Q/DQ inserted: {fp8}", flush=True)
    t0 = time.time()
    with torch.no_grad(), fp8_export_mode(quant):
        ep = torch.export.export(wrap, (x,), strict=False)
    layers = sum(n.op == "call_function" for n in ep.graph.nodes)
    print(f"[build] exported in {time.time() - t0:.1f} s: {layers} call_function nodes; outputs {outputs}", flush=True)
    t1 = time.time()
    import logging

    class Grab(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.lines = []

        def emit(self, record) -> None:
            self.lines.extend(record.getMessage().splitlines())

    grab = Grab()
    logging.getLogger().addHandler(grab)
    logging.getLogger("torch_tensorrt").addHandler(grab)
    try:
        with fp8_export_mode(quant):
            trt = torch_tensorrt.dynamo.compile(ep, arg_inputs=[x], workspace_size=WORKSPACE_GIB << 30, min_block_size=1,
                                                require_full_compilation=True, truncate_double=True,
                                                enabled_precisions={torch.bfloat16}, use_explicit_typing=True)
    except Exception as e:
        bad = trt_error_lines(grab.lines)
        raise RuntimeError(f"TensorRT build failed: {type(e).__name__}: {e}\nnodes without an implementation:\n" + "\n".join(bad)) from e
    finally:
        logging.getLogger().removeHandler(grab)
        logging.getLogger("torch_tensorrt").removeHandler(grab)
    build_s = time.time() - t1
    nodes = []
    for n in trt.graph.nodes:
        kind = type(trt.get_submodule(n.target)).__name__ if n.op == "call_module" else str(n.target)
        nodes.append((n.op, n.name, kind))
    fallbacks = fallback_nodes(nodes)
    segments = sum(op == "call_module" and "TensorRTModule" in kind for op, _, kind in nodes)
    print(f"[build] compiled in {build_s:.1f} s: {segments} TensorRT segment(s), fallbacks {fallbacks}", flush=True)
    path = out_dir / engine_file(precision)
    size = None
    if not fallbacks:
        torch_tensorrt.save(trt, str(path), output_format="exported_program", arg_inputs=[x])
        size = path.stat().st_size
        print(f"[build] GPU record {write_gpu_record(path, GPU)}", flush=True)      # T158
    rec = build_record(versions, build_s, layers, fallbacks, segments, x.shape, size, outputs, model.fp32_layers)
    rec["precision"] = precision            # T296 (build_record writes "bf16": the engine's input and output dtype)
    if fp8 is not None:
        rec["fp8"] = fp8
    (out_dir / record_file(precision)).write_text(json.dumps(rec, indent=1))
    if vol_commit:
        vol_commit()
    return {"ok": rec["ok"], "why": check_build(fallbacks), "record": rec}


def _replay(tracker: Tracker, clip: dict, arm: str, ids: list, timing: bool = False, limit: int | None = None):
    """One session over the cadence frames for `arm`: -> (masks per frame [n, h, w] list, per-frame time splits list)."""
    prep, trt = ARM_SETUP[arm]
    tracker.swap.use(trt)
    g = tracker.open(clip["size"])
    masks, times = [], []
    for k, j in enumerate(clip["jpegs"][:limit]):
        m, t = tracker.step(g, j, {f"P{i}": clip["boxes"][i] for i in ids} if k == 0 else None, prep, timing)
        masks.append(m)
        times.append(t)
    return masks, times


def _prep_difference(tracker: Tracker, clip: dict, n: int = 10) -> dict:
    """Max abs difference of `pixel_values` (float32, normalised) of `gpu_pixel_values` against the processor, over the first `n` frames."""
    import io

    import numpy as np
    import torch
    from PIL import Image
    worst = {True: 0.0, False: 0.0}
    for j in clip["jpegs"][:n]:
        img = Image.open(io.BytesIO(j)).convert("RGB")
        ref = tracker.processor(images=img, device="cuda", return_tensors="pt").pixel_values[0].float()
        for r, prev in list(worst.items()):
            got = gpu_pixel_values(np.asarray(img), tracker.params, round_u8=r)
            worst[r] = max(prev, float((got - ref).abs().max()))
    torch.cuda.synchronize()
    return {"frames": n, "max_abs_pixel_values_round_u8": worst[True], "max_abs_pixel_values_no_rounding": worst[False],
            "used": "round_u8" if PREP_ROUND_U8 else "no_rounding", "pixel_values_scale": "normalised (mean/std of the processor), float32"}


def set_numerics() -> dict:
    """cuDNN determinism and TF32 set once, so every arm runs with the same values; -> the values read back."""
    import torch
    torch.backends.cudnn.deterministic = CUDNN_DETERMINISTIC
    torch.backends.cudnn.allow_tf32 = ALLOW_TF32
    torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
    return {"cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}


def _parity_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None) -> dict:
    require_gpu_ok(gpu_ok)
    t_start = time.time()
    if vol_reload:
        vol_reload()
    numerics = set_numerics()
    print(f"[parity] numerics, the same for all arms: {numerics}", flush=True)
    path = _engine_path()
    model, processor = _load_model(stamp)
    swap = EncoderSwap(model, _load_trt(str(path)))
    tracker = Tracker(model, processor, swap)
    clip = load_clip()
    ids, frames = clip["ids"], clip["frames"]
    order = mask_order(ids)
    print(f"[parity] {len(frames)} frames at {clip['fps']} fps, objects (mask order) {order}, client size {clip['size']}", flush=True)
    prep = _prep_difference(tracker, clip)
    print(f"[parity] pixel_values max abs difference: {prep}", flush=True)
    ref_masks, _ = _replay(tracker, clip, ARMS[0], ids)
    gt = {}
    k_gt = client_scale(clip["size"][0], ref_masks[0][0])
    print(f"[gt] mask boxes scaled by {k_gt:.4f} (client width {clip['size'][0]} / mask width {ref_masks[0][0].shape[-1]})", flush=True)

    def _gt(arm: str, masks: list) -> None:
        objs = gt_objects(masks, clip["gt_boxes"], ids, k_gt)
        gt[arm] = {"objects": objs, "total": gt_total(objs)}
        print(f"[gt] {arm}: {gt_line(gt[arm]['total'])}", flush=True)

    _gt(ARMS[0], ref_masks)
    arms = {}
    for arm in ARMS[1:]:
        masks, _ = _replay(tracker, clip, arm, ids)
        _gt(arm, masks)
        objs = {}
        for o, i in enumerate(order):
            ious = [mask_iou(r[o], m[o]) for r, m in zip(ref_masks, masks, strict=True)]
            pr = [presence(r[o]) for r in ref_masks]
            pa = [presence(m[o]) for m in masks]
            objs[f"P{i}"] = object_summary(ious, pr, pa, frames)
        arms[arm] = {"objects": objs}
        print(f"[parity] {arm}: " + "; ".join(f"P{i} worst {s['worst_iou']:.4f}@{s['worst_frame']} mean {s['mean_iou']:.4f}"
                                              for i, s in zip(order, objs.values(), strict=True)), flush=True)
    rep = make_report(stamp, versions_now(), frames, clip["fps"], len(ids), prep, arms, time.time() - t_start)
    rep["numerics"] = numerics
    rep["gt"] = {"hit_iou": GT_HIT_IOU, "arms": gt}
    rep["reference_presence_frames"] = {f"P{i}": sum(presence(m[o]) for m in ref_masks) for o, i in enumerate(order)}
    run_dir = pathlib.Path(RUNS_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(rep, indent=1))
    if vol_commit:
        vol_commit()
    for line in gate_lines(rep):
        print("[gate]", line, flush=True)
    return rep


def _bench_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None) -> dict:
    require_gpu_ok(gpu_ok)
    import torch
    if vol_reload:
        vol_reload()
    path = _engine_path()
    used_before = _smi_used()
    model, processor = _load_model(stamp)
    swap = EncoderSwap(model, _load_trt(str(path)))
    tracker = Tracker(model, processor, swap)
    clip = load_clip(BENCH_FRAMES)
    used_loaded = _smi_used()
    out = {"stamp": stamp, "gpu": versions_now().get("gpu"), "frames": len(clip["jpegs"]), "warmup_frames_dropped": BENCH_WARMUP,
           "step_period_s": STEP_PERIOD_S, "gpu_used_mib": {"before_load": used_before, "after_load": used_loaded, "source": "nvidia-smi"},
           "runs": {}}
    for n in (1, N_OBJECTS):
        ids = clip["ids"][:n]
        for arm in ARMS:
            if arm == REPEAT_ARM:
                continue
            peak = UsedPeak().start()
            torch.cuda.reset_peak_memory_stats()
            _, times = _replay(tracker, clip, arm, ids, timing=True)
            times = times[BENCH_WARMUP:]
            out["runs"][f"n{n}/{arm}"] = {k: stage_stats([t[k] for t in times]) for k in ("prep", "encoder", "rest", "total")}
            out["runs"][f"n{n}/{arm}"]["peak"] = {"nvidia_smi_used_mib": peak.stop(),
                                                  "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                                                  "torch_max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
            r = out["runs"][f"n{n}/{arm}"]
            print(f"[bench] n={n} {arm}: total p50 {r['total']['p50']:.3f} s p95 {r['total']['p95']:.3f} s "
                  f"(prep {r['prep']['p50']:.3f}, encoder {r['encoder']['p50']:.3f}, rest {r['rest']['p50']:.3f})", flush=True)
    run_dir = pathlib.Path(RUNS_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "bench.json").write_text(json.dumps(out, indent=1))
    if vol_commit:
        vol_commit()
    return out


# ---------------------------------------------------------------------------------------------- T233 arm A3: the step, timed by part
# docs/SPEED_RESEARCH_T231.md section 3 item 3. The live step (`Sam3Stepper.step_group` of scripts/modal_vjlm_confirm.py, live settings
# LV_SAM_PREP=gpu, LV_SAM_ENC=trt) split into decode (PIL), pixel prep (GPU), model, post_process_masks (+ copy to the CPU) and box +
# outline; each part device-synchronised. A lock section is a real threading.Lock held around the parts the arm keeps inside it:
#   a: every part inside (today), a_repeat: the same again in a fresh session (the noise floor), b: decode before and post-processing +
#   box/outline after the lock (only prep + model inside), c: b with torch.compile on the tracker's own modules (the encoder stays TensorRT).
STEP_GPU = "L40S"
STEP_FRAMES = 200
STEP_PEOPLE = (1, N_OBJECTS)
STEP_ARMS = ("a", "a_repeat", "b", "c")
STEP_INSIDE = {"a": ("decode", "prep", "model", "post", "box_outline"), "a_repeat": ("decode", "prep", "model", "post", "box_outline"),
               "b": ("prep", "model"), "c": ("prep", "model")}
STEP_PARTS = ("decode", "prep", "model", "post", "box_outline")
COMPILE_MODULES = ("mask_decoder", "memory_attention", "memory_encoder", "prompt_encoder")      # tried in this order; absent ones skipped
STEP_TIMEOUT_S = 2700
STEP_DIR = f"{V}/runs/t233/a3"


def lock_section(parts: dict, arm: str) -> float:
    """Seconds an arm holds the GPU lock: the sum of the parts it keeps inside (STEP_INSIDE)."""
    return sum(parts[p] for p in STEP_INSIDE[arm])


def floor_gate(objs: dict, floor: dict, threshold: float = IOU_GATE) -> dict:
    """An arm against the reference, gated by the noise floor (the reference run again, `a_repeat`): per object the arm's worst IoU must
    be >= min(threshold, the floor's worst IoU of that object) and its presence mismatches no more than the floor's. -> {"pass", "objects":
    {id: {"worst_iou", "floor_worst_iou", "gate", "presence_mismatches", "floor_presence_mismatches", "pass"}}}."""
    out = {}
    for k, s in objs.items():
        f = floor.get(k)
        gate = min(threshold, f["worst_iou"]) if f else threshold
        fm = len(f["presence_mismatch_frames"]) if f else 0
        am = len(s["presence_mismatch_frames"])
        out[k] = {"worst_iou": s["worst_iou"], "floor_worst_iou": f["worst_iou"] if f else None, "gate": gate,
                  "presence_mismatches": am, "floor_presence_mismatches": fm, "pass": s["worst_iou"] >= gate and am <= fm}
    return {"pass": bool(out) and all(v["pass"] for v in out.values()), "objects": out}


def compare_masks(ref: list, got: list, order: list, frames: list) -> dict:
    """object_summary per object of `got` masks against `ref` (per frame [n, h, w]), labels P<id> in mask order."""
    objs = {}
    for o, i in enumerate(order):
        ious = [mask_iou(r[o], m[o]) for r, m in zip(ref, got, strict=True)]
        objs[f"P{i}"] = object_summary(ious, [presence(r[o]) for r in ref], [presence(m[o]) for m in got], frames)
    return objs


def compile_tracker(model, torch_compile, names=COMPILE_MODULES) -> dict:
    """torch.compile the tracker's own modules of `model` in place (the vision encoder is not touched: it is the TensorRT engine).
    -> {"compiled": [names], "absent": [names], "errors": {name: message}}."""
    out: dict = {"compiled": [], "absent": [], "errors": {}}
    for n in names:
        m = getattr(model, n, None)
        if m is None or not callable(m):
            out["absent"].append(n)
            continue
        try:
            setattr(model, n, torch_compile(m, dynamic=False))
            out["compiled"].append(n)
        except Exception as e:  # noqa: BLE001 - reported per module
            out["errors"][n] = f"{type(e).__name__}: {e}"
    return out


class PartStep:
    """`Tracker.step` (the live `step_group`) with the five parts timed apart and a real lock held around the parts of `arm` that stay
    inside it. Returns (masks [n, h, w] bool, {part: s, "lock": s held, "total": s}). Prep is always the GPU path (the live setting)."""

    def __init__(self, tracker: "Tracker", outline=None) -> None:
        import torch
        self.t, self.torch, self.lock = tracker, torch, threading.Lock()
        self.outline = outline

    def step(self, g: dict, jpeg: bytes, seeds: dict | None, arm: str):
        import io

        import numpy as np
        from PIL import Image
        torch, tr = self.torch, self.t
        inside = STEP_INSIDE[arm]
        parts: dict = {}
        held = [0.0]
        state: dict = {"t_lock": None}

        def enter(name):
            if name in inside and state["t_lock"] is None:
                self.lock.acquire()
                state["t_lock"] = time.perf_counter()

        def leave(name, last_inside):
            if name == last_inside and state["t_lock"] is not None:
                torch.cuda.synchronize()
                held[0] = time.perf_counter() - state["t_lock"]
                self.lock.release()
                state["t_lock"] = None
        last = inside[-1]

        def part(name, fn):
            enter(name)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = fn()
            torch.cuda.synchronize()
            parts[name] = time.perf_counter() - t0
            leave(name, last)
            return r
        t_all = time.perf_counter()
        img = part("decode", lambda: Image.open(io.BytesIO(jpeg)).convert("RGB"))
        w, h = img.size
        k = 1.0 if g["size"] is None else w / g["size"][0]

        def prep():
            pixels = gpu_pixel_values(np.asarray(img), tr.params).to(tr.dev, dtype=tr.dtype)
            if seeds:
                g["session"] = tr.processor.init_video_session(inference_device=tr.dev, processing_device="cpu",
                                                               video_storage_device="cpu", dtype=tr.dtype)
                g["people"] = sorted(seeds)
                tr.processor.add_inputs_to_inference_session(
                    inference_session=g["session"], frame_idx=0, obj_ids=list(range(len(g["people"]))),
                    input_boxes=[[scale_box(seeds[p], k) for p in g["people"]]], original_size=torch.tensor([h, w]))
            return pixels
        pixels = part("prep", prep)

        def model():
            with torch.no_grad():
                return tr.model(inference_session=g["session"], frame=pixels)
        out = part("model", model)
        masks = part("post", lambda: np.asarray(tr.processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]])[0].cpu())
                     .astype(bool).reshape(-1, h, w))

        def box_outline():
            for i in range(len(masks)):
                if mask_to_xyxy(masks[i]) is not None and self.outline is not None:
                    self.outline(masks[i], 1.0 / k)
        part("box_outline", box_outline)
        parts["lock"] = held[0]
        parts["total"] = time.perf_counter() - t_all
        return masks, parts


def step_replay(ps: PartStep, clip: dict, ids: list, arm: str):
    """One session over the frames for `arm` (seeds from the GT boxes of the first frame): -> (masks per frame, parts per frame)."""
    g = ps.t.open(clip["size"])
    masks, times = [], []
    for n, j in enumerate(clip["jpegs"]):
        m, p = ps.step(g, j, {f"P{i}": clip["boxes"][i] for i in ids} if n == 0 else None, arm)
        masks.append(m)
        times.append(p)
    return masks, times


def part_stats(times: list, warm: int = BENCH_WARMUP) -> dict:
    """p50 / p95 per part over the frames after the first `warm` (the seed frame and the first compiles are dropped)."""
    kept = times[warm:]
    return {k: stage_stats([t[k] for t in kept]) for k in (*STEP_PARTS, "lock", "total")} if kept else {}


def _step_bench_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None) -> dict:
    require_gpu_ok(gpu_ok)
    import torch
    if vol_reload:
        vol_reload()
    try:      # the live outline (T228)
        from secondlook.watch.confirm import mask_polygon
    except ImportError as e:
        raise RuntimeError(f"src/ is not in the image: {e}") from e
    numerics = set_numerics()
    path = engine_path(STEP_GPU)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run LV_TRT_GPU=L40S build_main first")
    model, processor = _load_model(stamp)
    swap = EncoderSwap(model, _load_trt(str(path)))
    swap.use(True)
    tracker = Tracker(model, processor, swap)
    clip = load_clip(STEP_FRAMES)
    frames = clip["frames"]
    ps = PartStep(tracker, mask_polygon)
    out: dict = {"arm": "A3 SAM step outside the lock, then compiled", "stamp": stamp, "gpu": versions_now().get("gpu"),
                 "frames": len(frames), "warmup_frames_dropped": BENCH_WARMUP, "numerics": numerics, "prep": "gpu", "encoder": "trt",
                 "lock_parts": {a: list(STEP_INSIDE[a]) for a in STEP_ARMS}, "runs": {}, "parity": {}}
    res: dict = {n: {} for n in STEP_PEOPLE}
    for arm in STEP_ARMS:      # arms outer: the compile of arm c changes the model in place, so it comes after every eager run
        if arm == "c":
            t0 = time.time()
            out["compile"] = compile_tracker(model, torch.compile)
            out["compile"]["seconds_to_wrap"] = round(time.time() - t0, 2)
            print(f"[step] compile: {out['compile']}", flush=True)
        for n in STEP_PEOPLE:
            try:
                t0 = time.time()
                masks, times = step_replay(ps, clip, clip["ids"][:n], arm)
            except Exception as e:  # noqa: BLE001 - a failed compiled arm is reported, the others stand
                out["runs"][f"n{n}/{arm}"] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[step] n={n} {arm}: FAILED {type(e).__name__}: {e}", flush=True)
                continue
            res[n][arm] = masks
            r = out["runs"][f"n{n}/{arm}"] = part_stats(times)
            r["first_step_s"], r["replay_s"] = round(times[0]["total"], 3), round(time.time() - t0, 1)
            print(f"[step] n={n} {arm}: lock p50 {r['lock']['p50']:.4f} p95 {r['lock']['p95']:.4f}; total p50 {r['total']['p50']:.4f}; "
                  + ", ".join(f"{p} {r[p]['p50']:.4f}" for p in STEP_PARTS), flush=True)
    for n in STEP_PEOPLE:
        got = res[n]
        if "a" not in got:
            continue
        order = mask_order(clip["ids"][:n])
        floor = compare_masks(got["a"], got["a_repeat"], order, frames) if "a_repeat" in got else {}
        par: dict = {"floor": floor}
        for arm in ("b", "c"):
            if arm in got:
                objs = compare_masks(got["a"], got[arm], order, frames)
                par[arm] = {"objects": objs, **floor_gate(objs, floor)}
        out["parity"][f"n{n}"] = par
    for n in STEP_PEOPLE:
        a, b, c = (out["runs"].get(f"n{n}/{x}", {}) for x in ("a", "b", "c"))
        out.setdefault("lock_faster", {})[f"n{n}"] = {
            arm: (r["lock"]["p50"] < a["lock"]["p50"] and r["lock"]["p95"] < a["lock"]["p95"]) if "lock" in r and "lock" in a else None
            for arm, r in (("b", b), ("c", c))}
    out["parity_followup"] = "the 40-clip Decision 29 comparison (as M114) is a separate run, only if an arm passes here"
    run_dir = pathlib.Path(STEP_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "step_bench.json").write_text(json.dumps(out, indent=1))
    if vol_commit:
        vol_commit()
    return out


# ---------------------------------------------------------------------------------------------- T239: pruned session parity
# The live SAM 3 session is pruned after every step to what the next step reads (`secondlook.watch.confirm.prune_sam_session`, called by
# `Sam3Stepper` of scripts/modal_vjlm_confirm.py). This run steps one clip with a session that keeps every frame and one that is pruned,
# side by side on the same frames (lockstep), and gates on identical masks; then each arm alone for its peak device memory.
PRUNE_STEPS = 600
PRUNE_PERIOD_S = 1 / 16          # = confirm.SAM_MAX_FPS: the masks at the camera rate (T238), so 600 steps fit in one DanceTrack clip
PRUNE_ARMS = ("keep_all", "pruned")
PRUNE_DIR = f"{V}/runs/t239/prune"
PRUNE_BYTES_EVERY = 50           # steps between two readings of the sessions' tensor bytes
PRUNE_RAM_MIB = 16384            # container memory request: the keep-all arm keeps 600 frames of pixels (3.4 GiB) on the CPU


class PruneStep:
    """The group step of `Sam3Stepper.step_group` (scripts/modal_vjlm_confirm.py; the container has src/ only): the processor prep, the
    eager encoder, the frame index passed to the model, `prune_sam_session` after the forward when `prune`. `step` -> (masks [n, h, w] bool
    at the JPEG size, pred_masks logits on the CPU (float32), object_score_logits on the CPU (float32))."""

    def __init__(self, model, processor, prune: bool) -> None:
        import torch

        from secondlook.watch import confirm as C
        self.torch, self.C, self.model, self.processor, self.prune = torch, C, model, processor, prune
        self.keep = C.sam_keep_frames(model.config)
        self.dev, self.dtype = "cuda", torch.bfloat16

    def open(self, size) -> dict:
        return {"session": None, "size": size, "people": [], "n": 0}

    def step(self, g: dict, jpeg: bytes, seeds: dict | None):
        import io

        import numpy as np
        from PIL import Image
        torch = self.torch
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        k = 1.0 if g["size"] is None else w / g["size"][0]
        inputs = self.processor(images=img, device=self.dev, return_tensors="pt")
        pixels, original = inputs.pixel_values[0].to(self.dev, dtype=self.dtype), inputs.original_sizes[0]
        if seeds:
            g["session"] = self.processor.init_video_session(inference_device=self.dev, processing_device="cpu",
                                                             video_storage_device="cpu", dtype=self.dtype)
            g["people"], g["n"] = sorted(seeds), 0
            self.processor.add_inputs_to_inference_session(
                inference_session=g["session"], frame_idx=0, obj_ids=list(range(len(g["people"]))),
                input_boxes=[[scale_box(seeds[p], k) for p in g["people"]]], original_size=original)
        with torch.no_grad():
            out = self.model(inference_session=g["session"], frame=pixels, frame_idx=g["n"])
        if self.prune:
            self.C.prune_sam_session(g["session"], g["n"], self.keep)
        g["n"] += 1
        mk = self.processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]])[0]
        masks = np.asarray(mk.cpu()).astype(bool).reshape(-1, h, w)
        return masks, out.pred_masks.float().cpu(), out.object_score_logits.float().cpu()


def prune_frame(masks_a, masks_b, logits_a, logits_b, scores_a, scores_b) -> dict:
    """One lockstep frame of the two arms: {"iou": [per object], "logit_diff": max abs of the mask logits, "score_diff": of the scores}."""
    return {"iou": [mask_iou(a, b) for a, b in zip(masks_a, masks_b, strict=True)],
            "logit_diff": float((logits_a - logits_b).abs().max()), "score_diff": float((scores_a - scores_b).abs().max())}


def prune_summary(frames: list, steps_wanted: int = PRUNE_STEPS) -> dict:
    """The gate of the pruning parity over the lockstep frames (`prune_frame`): identical = every object's mask IoU 1.0 on every frame, or
    a max abs logit difference of 0 (scores too). `enough_steps` says whether the clip gave `steps_wanted` steps (reported, not gated)."""
    worst_iou = min((min(f["iou"]) for f in frames if f["iou"]), default=1.0)
    logit = max((f["logit_diff"] for f in frames), default=0.0)
    score = max((f["score_diff"] for f in frames), default=0.0)
    first_diff = next((i for i, f in enumerate(frames) if min(f["iou"], default=1.0) < 1.0 or f["logit_diff"] > 0), None)
    return {"steps": len(frames), "enough_steps": len(frames) >= steps_wanted, "worst_iou": worst_iou, "max_abs_logit_diff": logit,
            "max_abs_score_diff": score, "first_differing_step": first_diff,
            "identical": bool(frames) and (worst_iou == 1.0 or (logit == 0.0 and score == 0.0))}


def prune_gate_lines(rep: dict) -> list:
    """The printed result of the pruning parity: the gate, then each arm's peak memory and state size."""
    s = rep["summary"]
    short = "" if s["enough_steps"] else f" (fewer than {PRUNE_STEPS}: the clip ended)"
    lines = [(f"{'PASS' if s['identical'] else 'FAIL'} masks pruned vs keep_all over {s['steps']} steps{short}: worst IoU "
              f"{s['worst_iou']:.6f}, max abs logit diff {s['max_abs_logit_diff']:g}, score diff {s['max_abs_score_diff']:g}, "
              f"first differing step {s['first_differing_step']}")]
    for arm, m in rep.get("memory", {}).items():
        lines.append(f"{arm}: peak torch allocated {m['peak_allocated_mib']:.0f} MiB, nvidia-smi peak {m['smi_peak_mib']} MiB, "
                     f"session state at the end {m['state_mib_end']:.1f} MiB (max {m['state_mib_max']:.1f})")
    return lines


def _prune_run(stepper: PruneStep, clip: dict, ids: list):
    """One arm alone over the clip: -> (peak torch allocated MiB, nvidia-smi peak MiB, [session MiB every PRUNE_BYTES_EVERY steps])."""
    import gc

    import torch

    from secondlook.watch import confirm as C
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    smi = UsedPeak().start()
    g = stepper.open(clip["size"])
    sizes = []
    for k, j in enumerate(clip["jpegs"]):
        stepper.step(g, j, {f"P{i}": clip["boxes"][i] for i in ids} if k == 0 else None)
        if k % PRUNE_BYTES_EVERY == 0 or k == len(clip["jpegs"]) - 1:
            sizes.append(C.tensor_bytes(g["session"]) / 2**20)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    return peak, smi.stop(), sizes


def _prune_parity_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None) -> dict:
    require_gpu_ok(gpu_ok)
    t_start = time.time()
    if vol_reload:
        vol_reload()
    numerics = set_numerics()
    model, processor = _load_model(stamp)
    clip = load_clip(PRUNE_STEPS, PRUNE_PERIOD_S)
    ids = clip["ids"]
    print(f"[prune] {len(clip['frames'])} steps at {PRUNE_PERIOD_S:.4f} s of a {clip['fps']} fps clip, {len(ids)} objects; numerics {numerics}",
          flush=True)
    keep_all, pruned = PruneStep(model, processor, False), PruneStep(model, processor, True)
    print(f"[prune] kept non-conditioning frames per object: {pruned.keep} (config num_maskmem {model.config.num_maskmem}, "
          f"max_object_pointers_in_encoder {model.config.max_object_pointers_in_encoder})", flush=True)
    ga, gb = keep_all.open(clip["size"]), pruned.open(clip["size"])
    frames = []
    for k, j in enumerate(clip["jpegs"]):           # lockstep: the same frame through both sessions, compared at once
        seeds = {f"P{i}": clip["boxes"][i] for i in ids} if k == 0 else None
        a, b = keep_all.step(ga, j, seeds), pruned.step(gb, j, seeds)
        frames.append(prune_frame(a[0], b[0], a[1], b[1], a[2], b[2]))
    del ga, gb
    summary = prune_summary(frames)
    memory = {}
    for arm, stepper in zip(PRUNE_ARMS, (keep_all, pruned), strict=True):
        peak, smi_peak, sizes = _prune_run(stepper, clip, ids)
        memory[arm] = {"peak_allocated_mib": peak, "smi_peak_mib": smi_peak, "state_mib_end": sizes[-1], "state_mib_max": max(sizes),
                       "state_mib_every": PRUNE_BYTES_EVERY, "state_mib": sizes}
        print(f"[prune] {arm}: peak {peak:.0f} MiB, state {sizes[-1]:.1f} MiB at the end", flush=True)
    rep = {"stamp": stamp, "versions": versions_now(), "numerics": numerics, "clip": CLIP_DIR, "frames": clip["frames"],
           "period_s": PRUNE_PERIOD_S, "objects": len(ids), "keep_frames": pruned.keep, "summary": summary, "memory": memory,
           "per_step": frames, "seconds": time.time() - t_start}
    run_dir = pathlib.Path(PRUNE_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prune_parity.json").write_text(json.dumps(rep, indent=1))
    if vol_commit:
        vol_commit()
    for line in prune_gate_lines(rep):
        print("[gate]", line, flush=True)
    return rep


# ---------------------------------------------------------------------------------------------- Modal app
if modal is not None:
    app = modal.App(APP)
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    _env = {"HF_HOME": f"{V}/hf", "HF_HUB_CACHE": f"{V}/hf/hub", "TOKENIZERS_PARALLELISM": "false",
            "LV_TRT_GPU": GPU}      # T158: the container reads the same GPU (engine folder)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install(*PIP_TORCH)
             .pip_install(*PIP_TRT)
             .pip_install(*PIP_MODEL, *PIP_LOWER)
             .pip_install(*PIP_FP8)      # T296: ModelOpt for --precision fp8
             .env(_env))
    _kw = {"image": image, "gpu": GPU, "volumes": {V: vol}, "secrets": [modal.Secret.from_name("lv-hf")], "retries": 0,
           "min_containers": 0, "max_containers": 1, "timeout": TIMEOUT_S}

    @app.function(**_kw)
    def build(gpu_ok: bool = False, stamp: str = "", precision: str = "fp8") -> dict:
        return _build_body(gpu_ok, stamp, vol.commit, vol.reload, precision)

    @app.function(**_kw)
    def parity(gpu_ok: bool = False, stamp: str = "") -> dict:
        return _parity_body(gpu_ok, stamp, vol.commit, vol.reload)

    @app.function(**_kw)
    def bench(gpu_ok: bool = False, stamp: str = "") -> dict:
        return _bench_body(gpu_ok, stamp, vol.commit, vol.reload)

    def _stamp() -> str:
        return time.strftime("%Y%m%dT%H%M%S")

    # T233 A3: the same pins plus OpenCV and src/ (the live outline, secondlook.watch.confirm.mask_polygon); always the L40S.
    step_image = (image.pip_install("opencv-python-headless").env({"PYTHONPATH": "/repo/src"})
                  .add_local_dir(str(ROOT / "src"), "/repo/src", ignore=["**/__pycache__/**", "**/*.pyc"]))      # local files last (Modal)

    @app.function(**{**_kw, "image": step_image, "gpu": STEP_GPU, "timeout": STEP_TIMEOUT_S})
    def step_bench_remote(gpu_ok: bool = False, stamp: str = "") -> dict:
        return _step_bench_body(gpu_ok, stamp, vol.commit, vol.reload)

    @app.local_entrypoint()
    def step_bench(dry_run: bool = False) -> None:
        """T233 A3 (docs/SPEED_RESEARCH_T231.md section 3 item 3): arms a / a_repeat / b / c, 200 frames, 1 and 4 people; parity against
        the a_repeat noise floor. Needs the L40S engine (LV_TRT_GPU=L40S build_main). --dry-run: what would run, nothing started."""
        stamp = _stamp()
        if dry_run:
            print(json.dumps({"dry_run": True, "arm": "A3", "gpu": STEP_GPU, "timeout_s": STEP_TIMEOUT_S, "frames": STEP_FRAMES,
                              "people": list(STEP_PEOPLE), "arms": {a: list(STEP_INSIDE[a]) for a in STEP_ARMS},
                              "engine": str(engine_path(STEP_GPU)), "results": f"Volume {VOLUME}: /runs/t233/a3/{stamp}/step_bench.json"}))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(step_bench_remote.remote(True, stamp)), flush=True)

    # T239: the keep-all arm holds every frame's pixels on the CPU (600 x 5.8 MiB) and its outputs on the GPU (600 x 4 x 3.36 MiB)
    @app.function(**{**_kw, "image": step_image, "gpu": STEP_GPU, "timeout": STEP_TIMEOUT_S, "memory": PRUNE_RAM_MIB})
    def prune_parity_remote(gpu_ok: bool = False, stamp: str = "") -> dict:
        return _prune_parity_body(gpu_ok, stamp, vol.commit, vol.reload)

    @app.local_entrypoint()
    def prune_parity_main(dry_run: bool = False) -> None:
        """T239: masks of a session that keeps every frame against the pruned one (the live session), PRUNE_STEPS steps of DanceTrack 0004
        with 4 people on the L40S (eager encoder, processor prep); peak device memory of each. --dry-run: what would run, nothing started."""
        stamp = _stamp()
        if dry_run:
            print(json.dumps({"dry_run": True, "ticket": "T239", "gpu": STEP_GPU, "steps": PRUNE_STEPS, "period_s": PRUNE_PERIOD_S,
                              "arms": list(PRUNE_ARMS), "results": f"Volume {VOLUME}: /runs/t239/prune/{stamp}/prune_parity.json"}))
            return
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = prune_parity_remote.remote(True, stamp)
        print(json.dumps({k: v for k, v in rep.items() if k != "per_step"}, indent=1), flush=True)
        print("\n".join(prune_gate_lines(rep)), flush=True)
        if not rep["summary"]["identical"]:
            raise SystemExit("pruning parity failed: the pruned masks differ")

    @app.local_entrypoint()
    def build_main(precision: str = "fp8") -> None:
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")      # T233: checked here, not at import (the file imports without it)
        res = build.remote(True, _stamp(), check_precision(precision))      # T296: fp8 by default; --precision bf16 = the T152 engine
        print(json.dumps(res, indent=1), flush=True)
        if not res["ok"]:
            raise SystemExit("build failed: " + "; ".join(res["why"]))

    @app.local_entrypoint()
    def parity_main() -> None:
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        rep = parity.remote(True, _stamp())
        print(json.dumps(rep, indent=1), flush=True)
        print("\n".join(gate_lines(rep)), flush=True)
        if not rep["all_gates_pass"]:
            raise SystemExit("parity gate failed")

    @app.local_entrypoint()
    def bench_main() -> None:
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
        print(json.dumps(bench.remote(True, _stamp()), indent=1), flush=True)
