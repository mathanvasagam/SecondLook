"""T136: the V-JEPA-LM video encoder on TensorRT FP16, and frame preparation on the GPU (app `lv-vjepa-trt`, A10).

T158: `LV_TRT_GPU` (A10 default, L40S, A100-40GB) picks the Modal GPU of build, parity and bench; the engine, build_record and
`<engine>.gpu.json` (device name and compute capability of the build GPU) go to `<ENGINE_DIR>/<a10|l40s|a100-40>/`. The first A10 builds
sit flat in ENGINE_DIR and are still read on an A10. Use the same LV_TRT_GPU for the three commands:
    LV_TRT_GPU=L40S LV_MODAL_GPU_OK=1 modal run scripts/modal_vjepa_trt.py::build_main --precision bf16

    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjepa_trt.py::build_main [--precision fp8|fp16|bf16|fp16_fp32acc]  (T296: fp8 by default)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjepa_trt.py::parity_main [--precision ...]
    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjepa_trt.py::bench_main [--precision ...]

T142: `--precision` (default fp16) picks the engine: encoder_<precision>.pt2 and build_record_<precision>.json under ENGINE_DIR;
parity and bench report as report_<precision>.json and bench_<precision>.json, and use the cpu_decode+gpu_resize prep for TensorRT.

`build_main`: exports the encoder (`model.vision_encoder`: patch embed, blocks, final norm) at B=1, T=32, 384x384 to a
Torch-TensorRT FP16 engine under the Volume path /models/vjepa_trt/ (mounted at /vol), with build_record.json; a
non-zero exit when any part of the encoder is not in TensorRT or the export materialises the token x token attention matrix.
The bridge stays in PyTorch (the module boundary of the remote code was not read; see the report of the ticket).
`parity_main`: 10 clips x 3 windows of data/charades/sample20; encoder TensorRT vs bf16 eager, and the A/B logits of the
selftest's five questions for three arms (eager prep + eager encoder, GPU prep + eager, GPU prep + TensorRT).
`bench_main`: p50/p95 per stage over 30 calls after 5 warm-ups, and peak device memory (nvidia-smi).
The functions marked "copy" are verbatim copies of scripts/modal_vjlm_confirm.py (the container does not import that
script); tests/unit/test_modal_vjepa_trt.py compares them with the originals. Nothing here imports torch or tensorrt at load.
"""
import copy
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

try:
    import modal
except ImportError:  # the local side of the tests needs no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = "lv-vjepa-trt"
VOLUME = "lv-bench"
V = "/vol"                       # Volume mount, as in scripts/modal_vjlm_confirm.py
CODE = "/repo"
SAMPLES = "/data/sample20"
MODEL_ID = "kkt94/Llama-V-JEPA-LM-Qwen3-1.7B"
MODEL_REVISION = "46acea21e14fa86b67d2b5787db1d77fea01699a"
ENGINE_DIR = f"{V}/models/vjepa_trt"                 # Volume path /models/vjepa_trt/
RUNS_DIR = f"{V}/runs/vjepa_trt"                     # Volume path /runs/vjepa_trt/<stamp>/
PRECISIONS = ("fp16", "bf16", "fp16_fp32acc", "fp8")    # T142: `--precision`; the first is the default (the M105 build); T296: + fp8
GPU_TAGS = {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}   # T158: Modal GPU name -> engine folder (an engine is tied to its architecture)


def gpu_choice(value: str | None) -> str:
    """T158: `LV_TRT_GPU` -> the Modal GPU of build, parity and bench: "A10" (unset or empty), "L40S" or "A100-40GB"; anything else is an error."""
    if value in (None, ""):
        return "A10"
    if value not in GPU_TAGS:
        raise ValueError(f"LV_TRT_GPU {value!r}: must be one of {tuple(GPU_TAGS)}")
    return value


GPU = gpu_choice(os.environ.get("LV_TRT_GPU"))      # read where the script is loaded; baked into the container env below
TIMEOUT_S = 1800

# Pins. torch 2.14.0 / torchvision 0.29.0 follow vLLM 0.34.0 (scripts/modal_vjlm_confirm.py, T134); torchvision 0.29.0
# requires torch==2.14.0 and torch 2.14.0 needs cuda-toolkit 13.0.3 and nvidia-*-cu13 (PyPI metadata, 21 Nov 2026).
# torch-tensorrt 2.14.0 requires torch<2.15.0,>=2.14.0 and tensorrt<11.2.0,>=11.1.0 (PyPI metadata); `tensorrt` 11.1.0.106
# is the only 11.1 release and depends on tensorrt_cu13==11.1.0.106, the CUDA major of torch 2.14.
PIP_TORCH = ["torch==2.14.0", "torchvision==0.29.0"]
PIP_TRT = ["torch-tensorrt==2.14.0", "tensorrt==11.1.0.106"]
# T296: NVIDIA ModelOpt for the FP8 build (Q/DQ nodes; Torch-TensorRT examples/dynamo/vgg16_ptq.py). The pin is the one that ran with torch 2.14
# in modal_live's YOLOE bench image (T233); torch is re-pinned in the same step so pip cannot move it.
PIP_FP8 = ["nvidia-modelopt==0.48.0", *PIP_TORCH]
# T296: FP8 calibration (max amax) on the Charades sample20 windows (not AVA: nothing scored on dev is fitted here); the 3D patch embedding
# (Conv3d) stays bf16: TensorRT's FP8 support for 3D convolution was not found in its docs. Patterns on module names, ModelOpt quant_cfg syntax.
FP8_CALIB_CLIPS = 4
FP8_DISABLED = ("*patch_embeddings*",)
# The model pins of the confirm image (transformers, av, PyYAML, accelerate, eva-decord) plus the lower bounds vLLM sets there
# for packages src/ imports (pillow>=13, opencv-python-headless>=4.13, pydantic>=2.12, fastapi<0.137,>=0.133); numpy unpinned.
PIP_MODEL = ["transformers==5.20.2", "av==19.0.2", "PyYAML==6.0.2", "accelerate==1.12.0", "eva-decord==0.6.1"]
PIP_LOWER = ["numpy", "pillow>=13.0.0", "opencv-python-headless>=4.13.0", "pydantic>=2.12.0", "fastapi>=0.133.0,<0.137.0"]

# The shape of one live window (confirm script: NUM_FRAMES, IMAGE_SIZE) and the build settings.
SPAN_S = 4.0                     # copy of the confirm script's constant
OPTIONS = ["yes", "no"]          # copy
IMAGENET_MEAN = (0.485, 0.456, 0.406)       # copy
IMAGENET_STD = (0.229, 0.224, 0.225)        # copy
NUM_FRAMES = 32                  # copy
IMAGE_SIZE = 384                 # copy
ENCODER_INPUT = (1, 3, NUM_FRAMES, IMAGE_SIZE, IMAGE_SIZE)
N_TOKENS = NUM_FRAMES // 2 * (IMAGE_SIZE // 16) ** 2      # 9,216: Conv3d patch embed 2x16x16
WORKSPACE_GIB = 8
# Parity run: 10 clips x 3 windows of 2 s, frames at the rate the ring holds them (10 Hz, as the attribution selftest), q90 then the
# client's `resize_jpeg` (JPEG q75, short side as sent live).
N_CLIPS, WINDOWS_PER_CLIP, WINDOW_S, FEED_HZ = 10, 3, 2.0, 10
LOGIT_TOL = 0.125                # gate: max abs error of the A/B logits
SELFTEST_PHRASES = ("Opening a door", "Closing a door", "Drinking from a cup", "Taking a box", "Opening a laptop")
BENCH_CALLS, BENCH_WARMUP = 30, 5
BENCH_QUESTIONS = 2


def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: gpu_ok is not true (set LV_MODAL_GPU_OK=1 on the local side)")


# ---------------------------------------------------------------------------------------------- copies of the confirm script
def select_indices(n: int, span: float, num_frames: int = NUM_FRAMES):
    """The source frame (index into the `n` frames, shown at `fps = n / span`) the model's loader takes for each of its
    `num_frames` slots: processing_jepa_llm.load_video on the mp4 of the clip. -> (indices, frame times in seconds)."""
    import numpy as np
    import torch
    fps = n / span
    times = (np.arange(num_frames) + 0.5) * (n / fps) / num_frames          # sample_times(duration, num_frames)
    idx = np.clip(np.round(times * fps).astype(int), 0, n - 1)
    return idx, torch.as_tensor(idx / fps, dtype=torch.float32)


def slot_frames(times: list, num_frames: int = NUM_FRAMES):
    """T321: processing_jepa_llm.load_video's frame rule on frames that carry their own capture times (`times`, seconds, ascending).
    The official loader (kkt94/Llama-V-JEPA-LM-Qwen3-1.7B, processing_jepa_llm.py, revision 46acea21, lines 63-64:
    `times = sample_times(n / fps, num_frames)`, `idx = np.clip(np.round(np.asarray(times) * fps).astype(int), 0, n - 1)`, with
    `sample_times(duration, k) = (np.arange(k) + 0.5) * duration / k`, line 45) treats a clip of n frames as n frame intervals long,
    as the mp4 path here does (`write_mp4` at fps n / span, then load_video(start_sec=0, end_sec=n / fps): the same times). So here:
    dt = the mean frame interval (t[n-1] - t[0]) / (n - 1), the slot centres t_i = t[0] + (i + 0.5) * (n * dt) / num_frames, each slot
    takes the real frame nearest to t_i (on a tie the even index, as np.round rounds half to even), and the frame time of a slot is the
    capture time of the frame it took (load_video returns idx / fps, the chosen frame's own time). On a constant-rate clip this picks
    exactly load_video's indices. -> (indices, frame times)."""
    import numpy as np
    import torch
    ts = np.asarray([float(t) for t in times], dtype=np.float64)
    if not len(ts):
        raise ValueError("no frames")
    if np.any(np.diff(ts) < 0):
        raise ValueError("frame times must be ascending")
    n = len(ts)
    dt = (ts[-1] - ts[0]) / (n - 1) if n > 1 else 0.0
    slots = ts[0] + (np.arange(num_frames) + 0.5) * (n * dt) / num_frames          # t0 + sample_times(n / fps, num_frames)
    hi = np.clip(np.searchsorted(ts, slots), 0, n - 1)
    lo = np.clip(hi - 1, 0, n - 1)
    d_hi, d_lo = np.abs(ts[hi] - slots), np.abs(ts[lo] - slots)
    tie = np.abs(d_hi - d_lo) <= 1e-9 * max(dt, 1e-12)
    idx = np.where(tie, np.where(hi % 2 == 0, hi, lo), np.where(d_hi < d_lo, hi, lo))
    return idx, torch.as_tensor(ts[idx], dtype=torch.float32)


def preprocess_frames(frames, size: int = IMAGE_SIZE):
    """frames [3, T, H, W] in 0..1 -> aspect-preserving letterbox resize to `size`x`size` (bicubic, antialias, zero-padded
    so wide 16:9 edges are preserved), then ImageNet norm."""
    import torch
    import torch.nn.functional as F
    h, w = frames.shape[-2:]
    if max(h, w) != size:
        s = size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        frames = F.interpolate(frames.transpose(0, 1), size=(nh, nw), mode="bicubic",
                               antialias=True, align_corners=False).clamp(0, 1).transpose(0, 1)
        h, w = nh, nw
    pad_h, pad_w = size - h, size - w
    if pad_h > 0 or pad_w > 0:
        top, left = pad_h // 2, pad_w // 2
        frames = F.pad(frames, (left, pad_w - left, top, pad_h - top), value=0.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
    return (frames - mean) / std


def direct_frames(jpegs: list, times: list, size: int = IMAGE_SIZE):
    """No mp4: decode only the frames the loader would pick (`slot_frames` on the frames' own times), RGB [0,1], then
    `preprocess_frames`. -> (video [3, 32, size, size], frame_times [32] clip-relative seconds, source indices)."""
    import cv2
    import numpy as np
    import torch
    if len(jpegs) != len(times):
        raise ValueError("one time per frame")
    idx, ftimes = slot_frames(times)          # T321: the frames' own times, not uniform ones
    dec: dict = {}
    for k in sorted({int(i) for i in idx}):
        im = cv2.imdecode(np.frombuffer(jpegs[k], np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("a frame could not be decoded")
        dec[k] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = dec[int(idx[0])].shape[:2]
    arr = np.stack([dec[int(i)] if dec[int(i)].shape[:2] == (h, w) else cv2.resize(dec[int(i)], (w, h)) for i in idx])
    frames = torch.from_numpy(arr).permute(3, 0, 1, 2).float() / 255          # [3, T, H, W]
    return preprocess_frames(frames, size), ftimes, [int(i) for i in idx]


def shared_scores(model, ev, questions: list, options=OPTIONS) -> list:
    """Same scores as `model.choose(None, q, options, evidence=ev)` per question, but the prefix every prompt shares
    (the text before the video tokens and the video tokens) goes through the LLM once; each question then runs only its
    own suffix on a copy of the KV cache, up to the position that predicts the first answer token."""
    import copy
    import sys

    import torch
    mod = sys.modules[type(model).__module__]       # the model's remote code: build_scoring_example, mc_prompt, ...
    tok = model.tokenizer
    model._prepare_rope()
    dev = model.device
    exs = [mod.build_scoring_example(tok, f"{mod.VIS}\n{mod.mc_prompt(q, options)}", ev.shape[1]) for q in questions]
    first = [next(i for i, lab in enumerate(e["labels"]) if lab != mod.IGNORE) for e in exs]
    common = 0
    while all(len(e["input_ids"]) > common and e["input_ids"][common] == exs[0]["input_ids"][common] for e in exs):
        common += 1
    cut = min(common, min(first) - 1)               # at least one suffix token per question
    ids = [torch.tensor([e["input_ids"]], device=dev) for e in exs]
    vis = [torch.tensor([e["vis_mask"]], device=dev).bool() for e in exs]
    letters = mod.letter_ids(tok, len(options))
    lm = model.language_model
    with torch.no_grad():
        embs = [model._embed(i, v, ev) for i, v in zip(ids, vis, strict=True)]
        past = lm.model(inputs_embeds=embs[0][:, :cut], use_cache=True).past_key_values
        out = []
        for k, emb in enumerate(embs):
            cache = past if k == len(embs) - 1 else copy.deepcopy(past)
            h = lm.model(inputs_embeds=emb[:, cut:first[k]], past_key_values=cache, use_cache=True).last_hidden_state
            logits = lm.lm_head(h[:, -1]).float()
            out.append(logits[0, letters].tolist())
    return out


def percentile(xs: list, q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of a non-empty list."""
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------------------------------------- GPU frame preparation
def gpu_frames(jpegs: list, times: list, size: int = IMAGE_SIZE, device: str = "cuda"):
    """`direct_frames` with nvJPEG: the frames the loader picks (`slot_frames`, T321) are decoded in one batched `decode_jpeg(..., device="cuda")`
    call, RGB, and `preprocess_gpu` resizes and normalises them on the device. -> (video [3, 32, size, size] on `device`,
    frame_times [32], source indices, the decoded uint8 frames [T, 3, H, W] on `device` before any resize)."""
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg
    if len(jpegs) != len(times):
        raise ValueError("one time per frame")
    idx, ftimes = slot_frames(times)          # T321: the frames' own times, not uniform ones
    uniq = sorted({int(i) for i in idx})
    datas = [torch.frombuffer(bytearray(jpegs[k]), dtype=torch.uint8) for k in uniq]
    dec = dict(zip(uniq, decode_jpeg(datas, device=device, mode=ImageReadMode.RGB), strict=True))
    h, w = dec[int(idx[0])].shape[-2:]
    raw = torch.stack([dec[int(i)] if dec[int(i)].shape[-2:] == (h, w) else torch.nn.functional.interpolate(
        dec[int(i)][None].float(), size=(h, w), mode="bilinear").round().clamp(0, 255).to(torch.uint8)[0] for i in idx])
    return preprocess_gpu(raw, size), ftimes, [int(i) for i in idx], raw


def cpu_decode_frames(jpegs: list, times: list):
    """The decode half of `direct_frames` (OpenCV, as the CPU path; T321: the frames by `slot_frames` on their own times):
    -> (uint8 [T, 3, H, W] on the CPU, frame_times, source indices)."""
    import cv2
    import numpy as np
    import torch
    if len(jpegs) != len(times):
        raise ValueError("one time per frame")
    idx, ftimes = slot_frames(times)          # T321: the frames' own times, not uniform ones
    dec: dict = {}
    for k in sorted({int(i) for i in idx}):
        im = cv2.imdecode(np.frombuffer(jpegs[k], np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("a frame could not be decoded")
        dec[k] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = dec[int(idx[0])].shape[:2]
    arr = np.stack([dec[int(i)] if dec[int(i)].shape[:2] == (h, w) else cv2.resize(dec[int(i)], (w, h)) for i in idx])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous(), ftimes, [int(i) for i in idx]


def resize_on_gpu(raw, size: int = IMAGE_SIZE, device: str = "cuda"):
    """The resize half of the `cpu_decode+gpu_resize` arm: uint8 [T, 3, H, W] on the CPU -> [3, T, size, size] float32 on `device`."""
    return preprocess_gpu(raw.to(device), size)


def cpu_decode_gpu_resize(jpegs: list, times: list, size: int = IMAGE_SIZE, device: str = "cuda"):
    """Arm `cpu_decode+gpu_resize`. -> (video on `device`, frame_times, source indices)."""
    raw, ftimes, idx = cpu_decode_frames(jpegs, times)
    return resize_on_gpu(raw, size, device), ftimes, idx


def preprocess_gpu(raw, size: int = IMAGE_SIZE):
    """raw uint8 [T, 3, H, W] on any device -> [3, T, size, size] float32, the arithmetic of `preprocess_frames` on that device."""
    import torch
    import torch.nn.functional as F
    frames = raw.permute(1, 0, 2, 3).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=raw.device).view(3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=raw.device).view(3, 1, 1, 1)
    h, w = frames.shape[-2:]
    if max(h, w) != size:
        s = size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        frames = F.interpolate(frames.transpose(0, 1), size=(nh, nw), mode="bicubic",
                               antialias=True, align_corners=False).clamp(0, 1).transpose(0, 1)
        h, w = nh, nw
    pad_h, pad_w = size - h, size - w
    if pad_h > 0 or pad_w > 0:
        top, left = pad_h // 2, pad_w // 2
        frames = F.pad(frames, (left, pad_w - left, top, pad_h - top), value=0.0)
    return (frames - mean) / std


# ---------------------------------------------------------------------------------------------- pure helpers (tested)
def check_precision(precision: str) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}: expected one of {PRECISIONS}")
    return precision


def engine_file(precision: str) -> str:
    return f"encoder_{check_precision(precision)}.pt2"


def record_file(precision: str) -> str:
    return f"build_record_{check_precision(precision)}.json"


def engine_dir(gpu: str | None = None) -> pathlib.Path:
    """T158: where the engines of `gpu` (default: this run's GPU) are written: `<ENGINE_DIR>/<tag>/`."""
    return pathlib.Path(ENGINE_DIR, GPU_TAGS[gpu_choice(gpu or GPU)])


def engine_path(precision: str, gpu: str | None = None) -> pathlib.Path:
    """T158: the engine file of `precision` for `gpu`: the tagged folder; on an A10 the flat `<ENGINE_DIR>/` of the first builds when the
    tagged file is not there (the confirm script reads it the same way). A missing engine gives the tagged path."""
    gpu = gpu_choice(gpu or GPU)
    tagged = engine_dir(gpu) / engine_file(precision)
    flat = pathlib.Path(ENGINE_DIR, engine_file(precision))
    return flat if gpu == "A10" and not tagged.is_file() and flat.is_file() else tagged


def gpu_record(modal_gpu: str, device_name: str, capability) -> dict:
    """T158: what is written next to each engine (`<engine>.gpu.json`): the `torch.cuda.get_device_name()` and compute capability of the
    build GPU; the confirm service refuses the engine on any other GPU."""
    return {"modal_gpu": modal_gpu, "tag": GPU_TAGS[modal_gpu], "gpu": device_name, "capability": list(capability)}


def write_gpu_record(engine: pathlib.Path, modal_gpu: str) -> dict:
    """T158: writes `gpu_record` of the running device next to `engine` (container side)."""
    import torch
    rec = gpu_record(modal_gpu, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    engine.with_name(engine.name + ".gpu.json").write_text(json.dumps(rec, indent=1))
    return rec


def precision_spec(precision: str) -> dict:
    """What a precision means: `model` = precision the encoder is loaded in (vlmprobe.load_vjlm), `dtype` = the engine's input/output
    torch dtype name, `compile` = the extra keyword arguments of torch_tensorrt.dynamo.compile (no torch needed here).
    bf16: explicit typing, so the bf16 weights give BF16 kernels. fp16_fp32acc: FP16 kernels, `use_fp32_acc` casts the inputs of the
    matmuls to FP32 around them so TensorRT accumulates in FP32 (needs explicit typing and fp16 in enabled_precisions)."""
    p = check_precision(precision)
    if p == "bf16":
        return {"model": "bf16", "dtype": "bfloat16", "compile": {"enabled_precisions": ("bfloat16",), "use_explicit_typing": True}}
    if p == "fp8":      # T296: bf16 model and engine inputs; ModelOpt FP8 Q/DQ nodes inserted before export (`fp8_quantize`)
        return {"model": "bf16", "dtype": "bfloat16", "compile": {"enabled_precisions": ("bfloat16",), "use_explicit_typing": True},
                "quant": "fp8"}
    if p == "fp16_fp32acc":
        return {"model": "fp16", "dtype": "float16",
                "compile": {"enabled_precisions": ("float16",), "use_explicit_typing": True, "use_fp32_acc": True}}
    return {"model": "fp16", "dtype": "float16", "compile": {}}


def fp8_quant_cfg(mtq, disabled=FP8_DISABLED) -> dict:
    """T296: ModelOpt's FP8_DEFAULT_CFG (per-tensor FP8 weights and activations, max calibration) with the `disabled` name patterns off."""
    cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for pattern in disabled:
        if isinstance(cfg["quant_cfg"], list):   # ModelOpt >= 0.4x: ordered entries, the last match wins
            cfg["quant_cfg"].append({"quantizer_name": pattern, "enable": False})
        else:                                   # older flat dict
            cfg["quant_cfg"][pattern] = {"enable": False}
    return cfg


def fp8_quantize(module, calib: list, disabled=FP8_DISABLED, mtq=None) -> dict:
    """T296: inserts FP8 Q/DQ into `module` in place (`mtq.quantize`, amax from one forward per tensor of `calib`). -> a plain record."""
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
    """T296: ModelOpt's `export_torch_mode` around export and compile of a quantised module (as its Torch-TensorRT example); else a no-op."""
    import contextlib
    if not quant:
        return contextlib.nullcontext()
    from modelopt.torch.quantization.utils import export_torch_mode
    return export_torch_mode()


def attention_materialised(shapes: list, n_tokens: int = N_TOKENS) -> list:
    """Shapes (tuples) of graph values whose last two dims are both `n_tokens`: an attention matrix written out in full. [] = none."""
    return [tuple(s) for s in shapes if len(s) >= 2 and int(s[-1]) == n_tokens and int(s[-2]) == n_tokens]


def fallback_nodes(nodes: list) -> list:
    """`nodes`: [(op, name, kind)] of the compiled graph, kind = class name of a call_module's module or the target of a call_function.
    -> names of the nodes that do not run in TensorRT: a call_module whose class is not a Torch-TensorRT engine module, a call_function
    other than `getitem`, a call_method. placeholder, output and get_attr nodes are not computation."""
    out = []
    for op, name, kind in nodes:
        if op == "call_module" and "TensorRTModule" not in str(kind) or op == "call_function" and "getitem" not in str(kind) or op == "call_method":
            out.append(name)
    return out


def check_build(fallbacks: list, wide_attention: list) -> list:
    """The reasons a build fails: [] when the encoder is entirely in TensorRT and no attention matrix is materialised."""
    why = []
    if fallbacks:
        why.append(f"{len(fallbacks)} node(s) fall back to PyTorch: {fallbacks[:8]}")
    if wide_attention:
        why.append(f"attention matrix materialised ({N_TOKENS} x {N_TOKENS}): shapes {wide_attention[:4]}")
    return why


def logit_error(ref: list, other: list) -> float:
    """Largest |difference| between two lists of per-question [A, B] logits."""
    return max(abs(x - y) for a, b in zip(ref, other, strict=True) for x, y in zip(a, b, strict=True))


def p_yes_of(scores: list) -> float:
    m = max(scores)
    e = [math.exp(x - m) for x in scores]
    return e[0] / sum(e)


def count_flips(ref: list, other: list, cutoff: float) -> int:
    """Questions whose yes/no (p_yes >= cutoff, softmax over [yes, no]) differs between two lists of [A, B] logits."""
    return sum((p_yes_of(a) >= cutoff) != (p_yes_of(b) >= cutoff) for a, b in zip(ref, other, strict=True))


def pair_errors(ref: list, other: list) -> list:
    """Per (window, question) pair: the larger |difference| of its [A, B] logits. Inputs are the flat lists of all pairs."""
    return [max(abs(x - y) for x, y in zip(a, b, strict=True)) for a, b in zip(ref, other, strict=True)]


def count_above(errs: list, tol: float = LOGIT_TOL) -> int:
    """Number of pair errors strictly above `tol`."""
    return sum(e > tol for e in errs)


def min_cutoff_distance(ref: list, cutoff: float) -> float:
    """Smallest |p_yes - cutoff| over the reference logits: how close the nearest decision is to the cutoff."""
    return min(abs(p_yes_of(a) - cutoff) for a in ref)


def arm_stats(ref: list, other: list, cutoff: float, tol: float = LOGIT_TOL) -> dict:
    errs = pair_errors(ref, other)
    return {"max_abs_logit_err": max(errs), "flips": count_flips(ref, other, cutoff), "n_err_above_tol": count_above(errs, tol),
            "n_pairs": len(errs), "min_ref_p_yes_distance_to_cutoff": min_cutoff_distance(ref, cutoff)}


TOKENS_PER_SLOT = (IMAGE_SIZE // 16) ** 2          # 576 tokens per 2-frame slot; the patch order is assumed time-major


def worst_token(cos: list) -> dict:
    """`cos`: per-token cosines of one window. -> index of the smallest, and the token range of its time slot."""
    i = min(range(len(cos)), key=cos.__getitem__)
    slot = i // TOKENS_PER_SLOT
    return {"token": i, "cosine": cos[i], "slot": slot, "slot_token_range": [slot * TOKENS_PER_SLOT, (slot + 1) * TOKENS_PER_SLOT - 1]}


def overflow_check(values, limit: float = 60000.0) -> dict:
    """Encoder output (a torch tensor, any float dtype): non-finite count, largest finite magnitude, count of |v| > `limit`
    (inf and NaN counted separately: NaN is not above anything)."""
    v = values.detach().float()
    finite = v[v.isfinite()]
    return {"n_nonfinite": int((~v.isfinite()).sum()), "n_above_limit": int((v.abs() > limit).sum()),
            "max_abs_finite": float(finite.abs().max()) if finite.numel() else 0.0, "limit": limit}


def overflow_flag(checks: list) -> bool:
    """True when any window has a non-finite value or one above the limit."""
    return any(c["n_nonfinite"] or c["n_above_limit"] for c in checks)


def encoder_compare(ref, other) -> dict:
    """Per-token cosine and relative L2 of `other` against `ref` (torch tensors of the same shape, last dim = features)."""
    import torch
    r, o = ref.float(), other.float()
    cos = torch.nn.functional.cosine_similarity(r.reshape(-1, r.shape[-1]), o.reshape(-1, o.shape[-1]), dim=-1)
    cl = cos.tolist()
    return {"cosine_min": min(cl), "cosine_mean": sum(cl) / len(cl), "relative_l2": float((r - o).norm() / r.norm()),
            "max_abs": float((r - o).abs().max()), "worst": worst_token(cl)}


def summarise_windows(per_window: list) -> dict:
    """`per_window`: [{"window": label, "cosine_min", "cosine_mean", "relative_l2", "worst": {...}}]. -> cosine min/mean, relative L2 max,
    and the window and token range of the worst cosine."""
    w = min(per_window, key=lambda d: d["cosine_min"])
    return {"cosine_min": w["cosine_min"], "cosine_mean": sum(d["cosine_mean"] for d in per_window) / len(per_window),
            "relative_l2_max": max(d["relative_l2"] for d in per_window), "worst_window": w["window"], "worst_token": w["worst"]}


def gate(max_abs_err: float, flips: int, tol: float = LOGIT_TOL) -> bool:
    return bool(max_abs_err <= tol and flips == 0)


def live_cutoff() -> float:
    """p_yes(X) a live alert needs: `MIN_P` of secondlook.watch.confirm (the confirm script has no cutoff of its own)."""
    sys.path.insert(0, str(ROOT / "src"))
    from secondlook.watch import confirm
    return float(confirm.MIN_P)


def stage_stats(xs: list) -> dict:
    return {"n": len(xs), "p50": percentile(xs, 50), "p95": percentile(xs, 95), "min": min(xs), "max": max(xs)}


REPORT_FIELDS = ("stamp", "gpu", "versions", "cutoff", "tolerance", "n_windows", "n_questions", "prep", "encoder", "arms", "gates",
                 "all_gates_pass", "seconds")
ARM_NAMES = ("eager_prep+eager_enc", "gpu_prep+eager_enc", "gpu_prep+trt_enc", "cpu_prep+trt_enc",
             "cpu_decode+gpu_resize+eager_enc", "cpu_decode+gpu_resize+trt_enc")      # the first is the reference
ARM_INPUTS = {ARM_NAMES[0]: ("cpu", False), ARM_NAMES[1]: ("gpu", False), ARM_NAMES[2]: ("gpu", True),
              ARM_NAMES[3]: ("cpu", True), ARM_NAMES[4]: ("cdgr", False), ARM_NAMES[5]: ("cdgr", True)}     # name: (prep, TensorRT?)
PARITY_ARMS = (ARM_NAMES[0], ARM_NAMES[4], ARM_NAMES[5])       # T142: reference, cpu_decode+gpu_resize eager, cpu_decode+gpu_resize TensorRT

def make_report(stamp: str, gpu: str, versions: dict, cutoff: float, n_windows: int, n_questions: int, prep: dict, encoder: dict,
                arms: dict, seconds: float, tol: float = LOGIT_TOL) -> dict:
    """The parity report. `arms` {name: {"max_abs_logit_err", "flips"}} for the two non-reference arms; the gate of each is printed
    and stored: max abs logit error <= tol and zero flips."""
    gates = {n: gate(a["max_abs_logit_err"], a["flips"], tol) for n, a in arms.items()}
    return {"stamp": stamp, "gpu": gpu, "versions": versions, "cutoff": cutoff, "tolerance": tol, "n_windows": n_windows,
            "n_questions": n_questions, "prep": prep, "encoder": encoder, "arms": arms, "gates": gates,
            "all_gates_pass": bool(gates) and all(gates.values()), "seconds": seconds}


def gate_lines(report: dict) -> list:
    return [f"{n}: max abs logit error {report['arms'][n]['max_abs_logit_err']:.4f} (<= {report['tolerance']}), "
            f"errors above tolerance {report['arms'][n].get('n_err_above_tol', '?')}/{report['arms'][n].get('n_pairs', '?')}, "
            f"flips {report['arms'][n]['flips']} at cutoff {report['cutoff']}: {'PASS' if ok else 'FAIL'}"
            for n, ok in report["gates"].items()]


def window_starts(duration_s: float, n: int = WINDOWS_PER_CLIP, window_s: float = WINDOW_S) -> list:
    """`n` window starts spread over the clip, each window inside it."""
    room = max(duration_s - window_s, 0.0)
    return [round(room * (k + 0.5) / n, 3) for k in range(n)]


def build_record(versions: dict, build_s: float, layers: int, fallbacks: list, trt_segments: int, input_shape, wide_attention: list,
                 engine_bytes: int | None, revision: str | None) -> dict:
    return {"versions": versions, "build_seconds": round(build_s, 1), "workspace_cap_gib": WORKSPACE_GIB, "layer_count_exported_graph": layers,
            "trt_segments": trt_segments, "layers_not_in_tensorrt": fallbacks, "attention_matrices_materialised": wide_attention,
            "input_shape": list(input_shape), "engine_bytes": engine_bytes, "bridge": "PyTorch (not exported)",
            "model_revision_in_cache": revision, "model_revision_pinned": MODEL_REVISION,
            "revision_matches_pin": revision == MODEL_REVISION, "ok": not check_build(fallbacks, wide_attention)}


# ---------------------------------------------------------------------------------------------- container side
def _smi_used() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


class UsedPeak:
    """Highest device-wide nvidia-smi `memory.used` (MiB) seen by a sampling thread."""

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


def versions_now() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("torch", "torchvision", "torch-tensorrt", "tensorrt", "transformers", "numpy"):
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


def cached_revision() -> str | None:
    ref = pathlib.Path(os.environ.get("HF_HUB_CACHE", f"{V}/hf/hub"), "models--" + MODEL_ID.replace("/", "--"), "refs", "main")
    return ref.read_text().strip() if ref.is_file() else None


def sample_windows(n_clips: int = N_CLIPS) -> list:
    """[(clip name, start s, jpegs q75, times)] for the first `n_clips` clips of the mounted sample20, WINDOWS_PER_CLIP windows each.
    Frames are encoded at q90 and passed through the client's `resize_jpeg` (q75), as the live path sends them."""
    import cv2
    sys.path.insert(0, f"{CODE}/src")
    from secondlook.watch import confirm as C
    out = []
    for path in sorted(pathlib.Path(SAMPLES).glob("*.mp4"))[:n_clips]:
        cap = cv2.VideoCapture(str(path))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
        for start in window_starts(dur):
            times = [start + k / FEED_HZ for k in range(int(WINDOW_S * FEED_HZ))]
            jpegs = []
            for t in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"cannot read {path.name} at {t:.2f} s")
                jpegs.append(C.resize_jpeg(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()))
            out.append((path.stem, start, jpegs, times))
        cap.release()
    return out


def selftest_questions() -> list:
    sys.path.insert(0, f"{CODE}/src")
    from secondlook.eval import vlmprobe as vp
    return [vp.prompt_yesno(vp.phrase(n)) for n in SELFTEST_PHRASES]


def _capture_encoder_call(model, video, ftimes):
    """One real `encode_video`, hooked on `model.vision_encoder`: -> (positional args, kwargs, output) of the encoder call."""
    import torch
    cap: dict = {}
    h = model.vision_encoder.register_forward_hook(lambda m, a, k, o: cap.update(args=a, kwargs=k, out=o), with_kwargs=True)
    try:
        with torch.no_grad():
            model.encode_video(video, ftimes)
    finally:
        h.remove()
    if not cap:
        raise RuntimeError("encode_video did not call model.vision_encoder")
    args = tuple(a.detach().contiguous() if isinstance(a, torch.Tensor) else a for a in cap["args"])   # Input.from_tensor refuses permuted views
    return args, cap["kwargs"], cap["out"]


def _build_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None, precision: str = "fp16") -> dict:
    require_gpu_ok(gpu_ok)
    spec = precision_spec(precision)
    import torch
    import torch_tensorrt
    sys.path.insert(0, f"{CODE}/src")
    from secondlook.eval import vlmprobe as vp
    if vol_reload:
        vol_reload()
    out_dir = engine_dir()                  # T158: <ENGINE_DIR>/<gpu tag>/
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = versions_now()
    print(f"[build] versions {versions}; used GPU memory {_smi_used()} MiB", flush=True)
    model, load_s = vp.load_vjlm(MODEL_ID, "cuda", precision=spec["model"])       # fp16: the model of the T4 path; bf16: the bf16 model
    print(f"[build] model ({spec['model']}) loaded in {load_s:.1f} s; engine precision {precision}", flush=True)
    jpegs, times = sample_windows(1)[0][2:]
    video, ft, _ = direct_frames(jpegs, times)
    args, kwargs, ref = _capture_encoder_call(model, video, ft)
    if kwargs or len(args) != 1 or not isinstance(args[0], torch.Tensor) or tuple(args[0].shape) != ENCODER_INPUT:
        raise RuntimeError(f"unexpected encoder call: {len(args)} args {[getattr(a, 'shape', a) for a in args]}, kwargs {list(kwargs)}; "
                           f"expected one tensor {ENCODER_INPUT}")
    if not isinstance(ref, torch.Tensor):
        raise TypeError(f"the encoder returns {type(ref).__name__}, not a tensor: export needs a wrapper written for it")
    x = args[0].detach().to("cuda", getattr(torch, spec["dtype"])).contiguous()      # the one tensor for export, compile and save

    class Wrap(torch.nn.Module):
        def __init__(self, enc) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, v):
            return self.enc(v)

    wrap = Wrap(model.vision_encoder).eval()
    fp8 = None
    if spec.get("quant") == "fp8":          # T296: calibration inputs = the encoder's own input on Charades sample20 windows
        calib = []
        for _clip, _start, cj, ct in sample_windows(FP8_CALIB_CLIPS):
            cv, cft, _ = direct_frames(cj, ct)
            calib.append(_capture_encoder_call(model, cv, cft)[0][0].detach().to("cuda", torch.bfloat16).contiguous())
        fp8 = fp8_quantize(wrap, calib)
        print(f"[build] FP8 Q/DQ inserted: {fp8}", flush=True)
    t0 = time.time()
    with torch.no_grad(), fp8_export_mode(fp8 is not None):
        ep = torch.export.export(wrap, (x,), strict=False)
    shapes = [tuple(n.meta["val"].shape) for n in ep.graph.nodes if hasattr(n.meta.get("val"), "shape")]
    wide = attention_materialised(shapes)
    layers = sum(n.op == "call_function" for n in ep.graph.nodes)
    print(f"[build] exported in {time.time() - t0:.1f} s: {layers} call_function nodes, wide attention values {wide[:3]}", flush=True)
    if wide:
        rec = build_record(versions, 0.0, layers, [], 0, x.shape, wide, None, cached_revision())
        rec["precision"] = precision
        (out_dir / record_file(precision)).write_text(json.dumps(rec, indent=1))
        if vol_commit:
            vol_commit()
        return {"ok": False, "why": check_build([], wide), "record": rec}
    t1 = time.time()
    extra = dict(spec["compile"])
    if "enabled_precisions" in extra:
        extra["enabled_precisions"] = {getattr(torch, d) for d in extra["enabled_precisions"]}
    with fp8_export_mode(fp8 is not None):
        trt = torch_tensorrt.dynamo.compile(ep, arg_inputs=[x], workspace_size=WORKSPACE_GIB << 30, min_block_size=1,
                                            require_full_compilation=True, truncate_double=True, **extra)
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
    rec = build_record(versions, build_s, layers, fallbacks, segments, x.shape, wide, size, cached_revision())
    rec["precision"], rec["compile_arguments"] = precision, {k: str(v) for k, v in spec["compile"].items()}
    if fp8 is not None:
        rec["fp8"] = fp8                    # T296
    (out_dir / record_file(precision)).write_text(json.dumps(rec, indent=1))
    if vol_commit:
        vol_commit()
    return {"ok": rec["ok"], "why": check_build(fallbacks, wide), "record": rec}


def _load_trt(path: str):
    import torch_tensorrt
    return torch_tensorrt.load(path).module()


def encoder_stream(env=None, torch_mod=None):
    """T268: the encoder's CUDA stream at the highest priority when LV_STREAM_PRIO is on (`env`, default os.environ), else None. The
    switch and the priority order are secondlook.watch.track's (`src/` is in every image that runs this encoder)."""
    if CODE + "/src" not in sys.path and pathlib.Path(CODE, "src").is_dir():
        sys.path.insert(0, f"{CODE}/src")
    from secondlook.watch import track as T
    return T.make_stream("encoder", T.stream_prio_on(env), torch_mod)


def run_on_stream(torch, stream, fn):
    """T268: `fn()` with `stream` current, ordered after the caller's work so far (its input was made on the caller's stream), and the
    caller's later work ordered after it. The result's memory is marked as used by the caller's stream, so the allocator does not hand it
    back to `stream` while the caller still reads it."""
    caller = torch.cuda.current_stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        out = fn()
    caller.wait_stream(stream)
    if isinstance(out, torch.Tensor):
        out.record_stream(caller)
    return out


class TrtEncoder:
    """Swaps `model.vision_encoder.forward` for the TensorRT engine (input cast to the engine's dtype, output back to the encoder's own
    dtype) and back. `last` keeps the latest encoder output of whichever encoder ran, for the parity comparison."""

    def __init__(self, model, engine, precision: str = "fp16") -> None:
        import torch
        self.torch, self.model, self.engine = torch, model, engine
        self.engine_dtype = getattr(torch, precision_spec(precision)["dtype"])
        self.enc = model.vision_encoder
        self.eager = self.enc.forward
        self.last = None
        self.last_in = None         # the encoder input of the latest call
        self.last_raw = None        # the engine's own output before the cast back, for the overflow check
        self.dtype = next(self.enc.parameters()).dtype
        self.stream = encoder_stream()      # T268 (LV_STREAM_PRIO): the highest priority; None = the caller's stream

    def _trt(self, x):
        self.last_in = x
        stream = getattr(self, "stream", None)
        if stream is None:
            self.last_raw = self.engine(x.to("cuda", self.engine_dtype).contiguous())
        else:
            self.last_raw = run_on_stream(self.torch, stream, lambda: self.engine(x.to("cuda", self.engine_dtype).contiguous()))
        out = self.last_raw.to(self.dtype)
        self.last = out
        return out

    def _eager(self, x):
        self.last_in = x
        out = self.eager(x)
        self.last = out
        return out

    def use(self, trt: bool) -> None:
        self.enc.forward = self._trt if trt else self._eager


def _load_models(stamp: str, precision: str = "fp16"):
    """-> (bf16 eager model, TrtEncoder). The engine of `precision` must exist on the Volume."""
    sys.path.insert(0, f"{CODE}/src")
    from secondlook.eval import vlmprobe as vp
    path = engine_path(precision)           # T158: this run's GPU (the build, parity and bench of one run use the same LV_TRT_GPU)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run build_main first (LV_TRT_GPU={GPU})")
    model, sec = vp.load_vjlm(MODEL_ID, "cuda", precision="bf16")
    print(f"[{stamp}] bf16 model loaded in {sec:.1f} s", flush=True)
    return model, TrtEncoder(model, _load_trt(str(path)), precision)


def _parity_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None, precision: str = "fp16") -> dict:
    require_gpu_ok(gpu_ok)
    check_precision(precision)
    import torch
    t_start = time.time()
    if vol_reload:
        vol_reload()
    sys.path.insert(0, f"{CODE}/src")
    from secondlook.watch import confirm as C
    cutoff = float(C.MIN_P)
    model, enc = _load_models(stamp, precision)
    qs = selftest_questions()
    wins = sample_windows()
    names = PARITY_ARMS                                              # the reference, then cpu_decode+gpu_resize with eager and TensorRT
    arms = {n: {"logits": []} for n in names}
    enc32 = copy.deepcopy(model.vision_encoder).float().eval()      # FP32 eager reference; copied before any forward is swapped
    cdgr_diff = 0.0
    per_window = {"bf16_vs_fp32": [], "trt_vs_fp32": [], "trt_vs_bf16": []}
    overflow = []
    for k, (name, start, jpegs, times) in enumerate(wins):
        label = f"{name}@{start:.1f}s"
        v_cpu, ft, idx = direct_frames(jpegs, times)
        v_cdgr, ft_c, idx_c = cpu_decode_gpu_resize(jpegs, times)
        assert idx == idx_c and torch.equal(ft, ft_c), "the paths picked different frames"
        cdgr_diff = max(cdgr_diff, float((v_cdgr.cpu() - v_cpu).abs().max()))
        videos = {"cpu": v_cpu, "cdgr": v_cdgr}
        outs, ins = {}, {}
        for arm in names:
            prep_key, trt = ARM_INPUTS[arm]
            enc.use(trt)
            with torch.no_grad():
                ev = model.encode_video(videos[prep_key], ft)
            outs[arm], ins[arm] = enc.last.float(), enc.last_in
            if trt:
                overflow.append({"window": label, "arm": arm, **overflow_check(enc.last_raw)})
            arms[arm]["logits"].append(shared_scores(model, ev, qs))
        enc.use(False)
        with torch.no_grad():
            ref32 = enc32(ins[PARITY_ARMS[2]].float()).float()      # FP32 on the input the TensorRT arm got
        for key, (r, o) in {"bf16_vs_fp32": (ref32, outs[PARITY_ARMS[1]]), "trt_vs_fp32": (ref32, outs[PARITY_ARMS[2]]),
                            "trt_vs_bf16": (outs[PARITY_ARMS[1]], outs[PARITY_ARMS[2]])}.items():
            per_window[key].append({"window": label, **encoder_compare(r, o)})
        del ref32, outs
        print(f"[parity] {k + 1}/{len(wins)} {label}: cos min bf16/fp32 {per_window['bf16_vs_fp32'][-1]['cosine_min']:.4f}, "
              f"trt/fp32 {per_window['trt_vs_fp32'][-1]['cosine_min']:.4f}", flush=True)
    flat = {n: [s for w in arms[n]["logits"] for s in w] for n in names}
    res_arms = {n: arm_stats(flat[names[0]], flat[n], cutoff) for n in names[1:]}
    encoder = {key: summarise_windows(v) for key, v in per_window.items()}
    encoder["per_window"] = per_window
    encoder["trt_output_overflow"] = {"any": overflow_flag(overflow), "limit": 60000.0, "windows": overflow}
    encoder["compared"] = (f"bf16 eager and the TensorRT engine ({precision}) vs FP32 eager on the same cpu_decode+gpu_resize input; "
                           "trt_vs_bf16 compares the two on that input. Token range assumes time-major patch order.")
    prep = {"prep": "cpu_decode+gpu_resize", "prep_max_abs_normalised_cpu_decode_gpu_resize_vs_cpu": cdgr_diff}
    rep = make_report(stamp, versions_now().get("gpu", ""), versions_now(), cutoff, len(wins), len(qs), prep, encoder, res_arms,
                      time.time() - t_start)
    rep["precision"] = precision
    run_dir = pathlib.Path(RUNS_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"report_{precision}.json").write_text(json.dumps(rep, indent=1))
    if vol_commit:
        vol_commit()
    for line in gate_lines(rep):
        print("[gate]", line, flush=True)
    return rep


def _bench_body(gpu_ok, stamp: str, vol_commit=None, vol_reload=None, precision: str = "fp16") -> dict:
    require_gpu_ok(gpu_ok)
    check_precision(precision)
    import torch
    if vol_reload:
        vol_reload()
    peak = UsedPeak().start()
    used_before = _smi_used()
    model, enc = _load_models(stamp, precision)
    used_loaded = _smi_used()
    name, _, jpegs, times = sample_windows(1)[0]
    qs = selftest_questions()[:BENCH_QUESTIONS]
    sync = torch.cuda.synchronize

    def timed(fn):
        sync()
        t = time.perf_counter()
        r = fn()
        sync()
        return r, time.perf_counter() - t

    def stage(fn) -> dict:
        for _ in range(BENCH_WARMUP):
            fn()
        return stage_stats([timed(fn)[1] for _ in range(BENCH_CALLS)])
    video, ft, _ = direct_frames(jpegs, times)
    vg = cpu_decode_gpu_resize(jpegs, times)[0]          # the prep of the TensorRT arms: cpu_decode+gpu_resize
    enc.use(False)
    with torch.no_grad():
        ev = model.encode_video(vg, ft)
    out = {"stamp": stamp, "clip": name, "calls": BENCH_CALLS, "warmups": BENCH_WARMUP, "gpu": versions_now().get("gpu"),
           "precision": precision}
    out["prep_cpu_s"] = stage(lambda: direct_frames(jpegs, times))
    out["prep_gpu_s"] = stage(lambda: gpu_frames(jpegs, times))
    raw_cpu = cpu_decode_frames(jpegs, times)[0]
    out["prep_cpu_decode_s"] = stage(lambda: cpu_decode_frames(jpegs, times))                 # arm cpu_decode+gpu_resize, decode part
    out["prep_gpu_resize_s"] = stage(lambda: resize_on_gpu(raw_cpu))                          # ... resize part (upload, resize, normalise)
    out["prep_cpu_decode+gpu_resize_s"] = stage(lambda: cpu_decode_gpu_resize(jpegs, times))

    def encode(trt):
        enc.use(trt)
        with torch.no_grad():
            return model.encode_video(vg, ft)
    out["encoder_eager_s"] = stage(lambda: encode(False))
    out["encoder_trt_s"] = stage(lambda: encode(True))
    enc.use(False)
    out["scoring_s"] = stage(lambda: shared_scores(model, ev, qs))
    del video
    out["gpu_used_mib"] = {"before_load": used_before, "after_load": used_loaded, "peak_during_bench": peak.stop(), "source": "nvidia-smi"}
    run_dir = pathlib.Path(RUNS_DIR, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"bench_{precision}.json").write_text(json.dumps(out, indent=1))
    if vol_commit:
        vol_commit()
    return out


# ---------------------------------------------------------------------------------------------- Modal app
if modal is not None:
    if modal.is_local():                    # the guard runs at run time on the local side, not in the container
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
    app = modal.App(APP)
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    _env = {"HF_HOME": f"{V}/hf", "HF_HUB_CACHE": f"{V}/hf/hub", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{CODE}/src",
            "LV_TRT_GPU": GPU}      # T158: the container reads the same GPU (engine folder)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install(*PIP_TORCH)
             .pip_install(*PIP_TRT)
             .pip_install(*PIP_MODEL, *PIP_LOWER)
             .pip_install(*PIP_FP8)      # T296: ModelOpt for --precision fp8
             .env(_env)      # before the add_local_* steps: Modal refuses build steps after them
             .add_local_dir(str(ROOT / "src"), f"{CODE}/src", ignore=["**/__pycache__", "**/*.pyc"])
             .add_local_dir(str(ROOT / "data" / "charades" / "sample20"), SAMPLES, ignore=["**/*.json"]))
    _kw = {"image": image, "gpu": GPU, "volumes": {V: vol}, "secrets": [modal.Secret.from_name("lv-hf")], "retries": 0,
           "min_containers": 0, "max_containers": 1, "timeout": TIMEOUT_S}

    @app.function(**_kw)
    def build(gpu_ok: bool = False, stamp: str = "", precision: str = "fp16") -> dict:
        return _build_body(gpu_ok, stamp, vol.commit, vol.reload, precision)

    @app.function(**_kw)
    def parity(gpu_ok: bool = False, stamp: str = "", precision: str = "fp16") -> dict:
        return _parity_body(gpu_ok, stamp, vol.commit, vol.reload, precision)

    @app.function(**_kw)
    def bench(gpu_ok: bool = False, stamp: str = "", precision: str = "fp16") -> dict:
        return _bench_body(gpu_ok, stamp, vol.commit, vol.reload, precision)

    def _stamp() -> str:
        return time.strftime("%Y%m%dT%H%M%S")

    @app.local_entrypoint()
    def build_main(precision: str = "fp8") -> None:      # T296: fp8 by default
        res = build.remote(True, _stamp(), check_precision(precision))
        print(json.dumps(res, indent=1), flush=True)
        if not res["ok"]:
            raise SystemExit("build failed: " + "; ".join(res["why"]))

    @app.local_entrypoint()
    def parity_main(precision: str = "fp8") -> None:
        rep = parity.remote(True, _stamp(), check_precision(precision))
        print(json.dumps(rep, indent=1), flush=True)
        print("\n".join(gate_lines(rep)), flush=True)
        if not rep["all_gates_pass"]:
            raise SystemExit("parity gate failed")

    @app.local_entrypoint()
    def bench_main(precision: str = "fp8") -> None:
        print(json.dumps(bench.remote(True, _stamp(), check_precision(precision)), indent=1), flush=True)
