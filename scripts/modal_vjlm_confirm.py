"""T67: V-JEPA-LM on Modal as the live direction confirmer behind Qwen (app `lv-vjlm-confirm`, class `Confirmer`).

    LV_MODAL_GPU_OK=1 modal deploy scripts/modal_vjlm_confirm.py
    LV_MODAL_GPU_OK=1 LV_CONFIRM_APP=lv-vjlm-confirm-mumbai LV_ROUTING_REGION=ap-south modal deploy scripts/modal_vjlm_confirm.py
    LV_MODAL_GPU_OK=1 LV_CONFIRM_APP=lv-vjlm-confirm-ap LV_ROUTING_REGION=ap-south LV_COMPUTE_REGION=ap modal deploy scripts/modal_vjlm_confirm.py
    LV_MODAL_GPU_OK=1 LV_SAM=1 LV_GPU=A10 LV_CONFIRM_APP=lv-vjlm-confirm-a10-sam modal deploy scripts/modal_vjlm_confirm.py   (T84)
    LV_MODAL_GPU_OK=1 modal run scripts/modal_vjlm_confirm.py::selftest

`Confirmer.confirm(jpegs, times, questions, session)` -> {"p_yes": [one per question], "sec": ..., "encode_sec": ...,
"mp4_sec", "load_sec", "score_sec"}. `Confirmer.heartbeat(session)` renews a lease; a daemon thread lowers min_containers
to 0 from inside the container when nothing renewed for LV_LEASE_S (default 300) seconds (T68).
Options (T71): path "mp4" (default; the frames are written as a short mp4 and read by the model's own loader) or "direct"
(JPEGs decoded and preprocessed in memory, same preprocessing); prefill "separate" (default; choose(["yes", "no"]) per
question on the cached encoding) or "shared" (the common prefix is prefilled once, each question runs its suffix on a KV
cache copy); compare=True runs all four and returns them under "compare". `echo(payload)` times an upload, no model work.
Weights come from the HF cache on the Volume `lv-bench` (`hf/hub`); the secret `lv-hf` is only for a first download.
The whole `src/` tree is copied into the image (the container imports secondlook.eval.vlmprobe and .charades).
T72: `push(session, frames)` stores frames in a per-session ring (8 s); `confirm(None, None, questions, session,
window=[t0, t1])` selects 32 of them with the client's rule or answers {"error": "ring_miss"}. `max_containers=1` keeps
pushes and confirms on one container (Modal could still start a replacement after a crash: then ring_miss).
T74: `ws_app` (`@modal.asgi_app`, route `/ws`) serves one WebSocket per client session next to the `.remote()` methods; the
secret `lv-confirm-token` (env LV_CONFIRM_TOKEN) is checked on the first message. After `modal deploy` the URL is
`Cls.from_name(APP, "Confirmer")().ws_app.get_web_url()` (the client does this; or pass --confirm-url).
T84: with LV_SAM=1 at deploy (and LV_GPU=A10: 5.75 GB with V-JEPA-LM, M74) the ws app also takes `focus_start {person, t, box,
size}` / `focus_stop {person}` and a thread steps SAM 3 for each selected person (max 4) on the newest ring frame every
LV_SAM_PERIOD (0.5) s, sending `focus_box {person, t, box, score, sam_step_s}`; a step holds the model lock for the step only.
T134: LV_ATTRIB=bac_vllm (deploy with LV_SAM=1 LV_GPU=A10) runs BAC-4B on a vLLM 0.34.0 engine (merged checkpoint
`/vol/models/bac4b_merged` on the Volume, memory share LV_BAC_GPU_UTIL, default 0.50) started BEFORE V-JEPA-LM and SAM 3; LV_ATTRIB=bac
keeps the Transformers + peft path as the reference arm. `--selftest-attrib` works with both.
T141: LV_VJLM=vllm (default hf = Transformers LM, the reference arm; needs LV_GPU=A10) scores the V-JEPA-LM LM on a second vLLM engine (checkpoint
`/vol/models/vjlm_lm_qwen3`, memory share LV_VJLM_GPU_UTIL, default 0.15, max_num_seqs 8): all questions of one confirm in ONE `generate`,
the evidence from the Transformers encoder + bridge (T73 pre-encoded evidence feeds it too). Start order: BAC-4B engine (bac_vllm), the
V-JEPA-LM engine, V-JEPA-LM in Transformers (bf16; its LM layers are freed afterwards, the embedding table stays for the splice), SAM 3.
`separate` and `shared` prefill name the same engine scoring in this mode. The functions come from scripts/modal_vjlm_vllm.py (shipped into
the image next to this file; imported when the container starts).
T158: LV_GPU is A10 (default for the TensorRT service), L40S or A100-40GB. The vLLM memory is set in GiB, `LV_ATTRIB_GIB` (default 11.3) and
`LV_VJLM_GIB` (default 5.65), and converted to `gpu_memory_utilization` from the card's total memory at start (both printed); the fraction
variables LV_BAC_GPU_UTIL and LV_VJLM_GPU_UTIL still win when set. The TensorRT engines are read from `<engine dir>/<a10|l40s|a100-40>/`
(A10 also from the flat folder of the first builds) and refused when the GPU recorded next to them (`<engine>.gpu.json`) is not the running one.
T143: LV_VJLM_ENC=trt (default eager, the reference arm) runs the V-JEPA-LM encoder as the BF16 TensorRT engine `encoder_bf16.pt2` of
scripts/modal_vjepa_trt.py (`/vol/models/vjepa_trt/` on the Volume; build it with `modal_vjepa_trt.py::build_main --precision bf16`): the engine is
loaded and run on one warm-up window at start-up (a missing or unloadable engine stops the start, no eager fallback), then the eager encoder
weights are freed (the bridge stays). Needs the torch 2.14 image (LV_VJLM=vllm or LV_ATTRIB=bac_vllm) and an A10. LV_VJLM_PREP=gpu_resize
(default cpu) decodes the JPEGs on the CPU (OpenCV) and resizes and normalises on the GPU, in `encode_window` and in the fresh-window path
(no mp4 round trip then). The shipped file is scripts/modal_vjepa_trt.py (imported when the container starts).
T152: LV_SAM_ENC=trt (default eager, the reference arm; needs LV_SAM=1 and the torch 2.14 image, as LV_VJLM_ENC=trt) runs the SAM 3 image encoder
(`Sam3VisionModel`, 1x3x1008x1008, neck transposed convolutions in FP32) as the BF16 engine `image_encoder_bf16.pt2` of scripts/modal_sam3_trt.py
(`/vol/models/sam3_trt/`; build it with `modal_sam3_trt.py::build_main`): loaded and run on one warm-up frame when `Sam3Stepper` is created (a missing
or unloadable engine stops the start, no eager fallback), then the eager encoder weights are freed. LV_SAM_PREP=gpu (default cpu) prepares each frame
with `modal_sam3_trt.gpu_pixel_values` instead of the processor, in `step` and `step_group`. The shipped file is scripts/modal_sam3_trt.py.
T163: with vLLM (LV_ATTRIB=bac_vllm or LV_VJLM=vllm) VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR are folders under
`/vol/cache/vllm/<gpu tag>/` on the Volume (the compile of ~39 s is then done once per GPU), committed after the start when new files were
written. After the models load, one 8-frame confirm and (bac_vllm) per-person checks for 1 and 4 people run before the service is ready
(`load_info` has the seconds). LV_ATTRIB_BATCH=1 (default 0; LV_ATTRIB_BATCHED of T106 is read when it is unset) sends all people of
one check to the model in one call (one vLLM `generate`); `modal run ...::selftest --selftest-attrib-parity` compares it with one call
per person. The confirm reply has `decode_sec, resize_sec, encoder_sec, lm_score_sec, sam_step_sec, person_check_sec`; `stage_times`
and the selftests give p50 / p95. decode_sec is the whole preparation with LV_VJLM_PREP=gpu_resize (resize_sec None there) and None on
the reference mp4 path (`load_sec`); sam_step_sec and person_check_sec are the newest sample (they run outside a confirm).
No retries, no region, no warm container (`min_containers=0`), one container at most, T4 (fp16 through precision "auto").
"""
import contextlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time

try:
    import modal
except ImportError:  # the local side of the tests needs no Modal
    modal = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = os.environ.get("LV_CONFIRM_APP") or "lv-vjlm-confirm"        # second copy: LV_CONFIRM_APP=lv-vjlm-confirm-mumbai
ROUTING_REGION = os.environ.get("LV_ROUTING_REGION") or None        # unset = Modal's default routing
# The client (1.5.0) does not validate `routing_region` (the server does); values we use or may try:
COMPUTE_REGION = os.environ.get("LV_COMPUTE_REGION") or None       # T70: GPU placement (`region=`), any string; Modal validates
ROUTING_REGIONS = ("us-east", "us-west", "eu-west", "ap-south")
VOLUME = "lv-bench"
V = "/vol"                       # Volume mount; the HF cache is V/hf as in scripts/modal_bench.py
CODE = "/repo"
MODEL_ID = "kkt94/Llama-V-JEPA-LM-Qwen3-1.7B"      # vlmprobe.VJLM_IDS[0], the id of T50/T57
SPAN_S = 4.0                     # the clip is the last 4 s, as in the slice-3 windows (alerts.WINDOW_S)
MAX_FRAMES = 32
# Same pins as the Modal bench environment A (transformers 5.x) plus eva-decord for the model's loader (T50).
PIP_TORCH = ["torch==2.8.0", "torchvision==0.23.0"]
PIP_COMMON = ["numpy==2.2.6", "pillow==11.3.0", "av==19.0.2", "opencv-python-headless==4.12.0.88",
              "PyYAML==6.0.2", "pydantic==2.11.7", "accelerate==1.12.0"]
PIP_MODEL = ["transformers==5.20.2", "eva-decord==0.6.1", "fastapi==0.162.5"]     # T74: fastapi for the /ws route
PIP_ATTRIB = ["peft"]        # T104 (LV_ATTRIB=bac only): the BAC-4B LoRA; unpinned as in modal_attrib.py (UNVERIFIED with transformers 5.20.2 there too)
# T134 (LV_ATTRIB=bac_vllm): the image is built around vLLM 0.34.0, which pins torch 2.14.0 / torchvision 0.29.0 itself. Checked against its
# PyPI metadata (21 Nov 2026): transformers<5.23.0,>=5.16.1 (5.20.2 is kept), pillow>=13.0.0, opencv-python-headless>=4.13.0,
# pydantic>=2.12.0, fastapi[standard]<0.137.0,>=0.133.0, numpy unpinned. So torch, torchvision, pillow, opencv, pydantic, fastapi and numpy are
# NOT pinned here (vLLM's resolution wins; the pins of the other images conflict with it); the pins below do not conflict and stay.
VLLM_PIN = "vllm==0.34.0"                      # = modal_bac_vllm.VLLM_PIN
TRANSFORMERS_VLLM = "transformers==5.20.2"     # = modal_bac_vllm.TRANSFORMERS_VLLM = PIP_MODEL's pin
PIP_VLLM_KEPT = ["av==19.0.2", "PyYAML==6.0.2", "accelerate==1.12.0", "eva-decord==0.6.1"]
PIP_TRT = ["torch-tensorrt==2.14.0", "tensorrt==11.1.0.106"]       # T143: = modal_vjepa_trt.PIP_TRT (torch 2.14.0 comes with vLLM 0.34.0)
# T158: the Modal GPU of the deployment (LV_GPU, default T4) and the folder tag of the TensorRT engines built for it (an engine is tied to the
# GPU architecture: A10 sm_86, L40S sm_89, A100 sm_80).
GPU_TAGS = {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}     # = modal_vjepa_trt.GPU_TAGS = modal_sam3_trt.GPU_TAGS
GPU_NAME = os.environ.get("LV_GPU") or "T4"                           # read at deploy; baked into the container env below


def require_gpu_ok(gpu_ok) -> None:
    if gpu_ok is not True:
        raise RuntimeError("GPU function refused: gpu_ok is not true (set LV_MODAL_GPU_OK=1 on the local side)")


def lower_floor_for(app_name: str, from_name=None):
    """The lease guard's action, bound to THIS deployment's app name (a wrong name would lower the other copy's floor)."""
    def lower() -> None:
        f = from_name if from_name is not None else modal.Cls.from_name
        f(app_name, "Confirmer")().update_autoscaler(min_containers=0)
    return lower


def write_mp4(jpegs: list[bytes], path: str, fps: float) -> tuple[int, int]:
    """Decode the JPEGs and write them as an mp4 (mp4v). -> (frames written, frame height)."""
    import cv2
    import numpy as np
    imgs = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs]
    if not imgs or any(i is None for i in imgs):
        raise ValueError("a frame could not be decoded")
    h, w = imgs[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not out.isOpened():
        raise RuntimeError("cannot open the mp4 writer")
    for im in imgs:
        out.write(im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h)))
    out.release()
    return len(imgs), h


class _TimedModel:
    """Passes everything through to the model and times `load_video` (the scorer does not)."""

    def __init__(self, model) -> None:
        self._m = model
        self.load_s = 0.0

    def load_video(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return self._m.load_video(*a, **k)
        finally:
            self.load_s += time.perf_counter() - t0

    def __getattr__(self, name):
        return getattr(self._m, name)


STAGES = ("decode", "resize", "encoder", "lm_score", "sam_step", "person_check")     # T163: the server-side stages that are timed
STAGE_KEYS = tuple(f"{s}_sec" for s in STAGES)                                       # their keys in the confirm reply's timing dict
STAGE_KEEP = 500                                                                     # samples kept per stage


class StageTimes:
    """T163: server-side seconds per stage (`STAGES`), thread-safe. `record` adds one sample, `last` is the newest (None when there is
    none), `summary` gives {stage: {"n", "p50", "p95"}} over the kept samples (None for p50 / p95 when a stage has no sample)."""

    def __init__(self, keep: int = STAGE_KEEP) -> None:
        self.keep = keep
        self._xs: dict = {s: [] for s in STAGES}
        self._lock = threading.Lock()

    def record(self, stage: str, sec) -> None:
        if stage not in self._xs:
            raise KeyError(f"unknown stage {stage!r}: must be one of {STAGES}")
        if sec is None:
            return
        with self._lock:
            xs = self._xs[stage]
            xs.append(float(sec))
            del xs[:-self.keep]

    def clear(self) -> None:
        with self._lock:
            for xs in self._xs.values():
                xs.clear()

    def last(self, stage: str):
        with self._lock:
            xs = self._xs[stage]
            return xs[-1] if xs else None

    def summary(self) -> dict:
        with self._lock:
            copy = {s: list(xs) for s, xs in self._xs.items()}
        return {s: {"n": len(xs), "p50": percentile(xs, 50) if xs else None, "p95": percentile(xs, 95) if xs else None}
                for s, xs in copy.items()}


STAGE_TIMES = StageTimes()


def timed_stage(stage: str, times=None):
    """T163: decorator: the wall seconds of each call of the function are recorded as `stage` (also when it raises)."""
    def deco(fn):
        def wrapped(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                (times or STAGE_TIMES).record(stage, time.perf_counter() - t0)
        wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
        return wrapped
    return deco


def stage_report(out: dict, times=None) -> dict:
    """T163: adds the stage keys (`STAGE_KEYS`) to a confirm reply `out` and records this request's seconds. decode, resize, encoder and
    lm_score are of this request (None when the path does not split them: the reference mp4 path has `load_sec` for decode and resize, a
    cached window has no decode, resize or encoder); sam_step and person_check are the newest sample of the SAM step and of the
    per-person check (they run outside a confirm)."""
    times = times or STAGE_TIMES
    out["lm_score_sec"] = out.get("score_sec")
    out.setdefault("resize_sec", None)
    for s in ("decode", "resize", "encoder", "lm_score"):
        times.record(s, out.get(f"{s}_sec"))
    out["sam_step_sec"] = times.last("sam_step")
    out["person_check_sec"] = times.last("person_check")
    return out


HF_SAM3_ID = "facebook/sam3"
SAM_ON = os.environ.get("LV_SAM") == "1"                         # T84: read at deploy; baked into the container env below
SAM_PERIOD = float(os.environ.get("LV_SAM_PERIOD", "0.25"))      # T86: poll interval; a person is stepped on the newest frame as soon as it is new
SAM_DET = os.environ.get("LV_SAM_DET") == "1"                    # T175: deterministic stepping (evaluation deploy); live deploys leave it off


def sam_max_lag_s(det: bool, live: float) -> float:
    """T175: the backlog limit of the SAM stepper (`FocusKeeper.max_lag_s`). Live (`live` = confirm.SAM_MAX_LAG_S): a backlog beyond
    it is skipped and the newest frames are stepped, so the frames SAM sees depend on server speed. Deterministic: no limit, so
    every person is stepped on the first stored frame at least `period` after its previous one (a fixed cadence by media time,
    the same frames for any server speed; a slower server only answers later)."""
    return float("inf") if det else live


def scale_box(box, k: float) -> list:
    return [float(v) * k for v in box]


def box_scale(size, w: int, h: int) -> tuple[float, float]:
    """T321: (x factor, y factor) from a client frame `size` [w, h] to a w x h frame; (1, 1) when `size` is None. One factor per axis:
    the width ratio is not used for y (F13 C1)."""
    if size is None:
        return 1.0, 1.0
    return w / float(size[0]), h / float(size[1])


def scale_box_xy(box, kx: float, ky: float) -> list:
    """T321: [x1, y1, x2, y2] with x scaled by `kx` and y by `ky`."""
    return [float(box[0]) * kx, float(box[1]) * ky, float(box[2]) * kx, float(box[3]) * ky]


def box_iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_to_xyxy(mask):
    """Tight pixel box [x0, y0, x1, y1] of a bool mask, or None for an empty mask."""
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _mask_outline(mask, scale):
    """T228: the outline of a mask the SAM step made, <= 64 points in the client's pixels (`confirm.mask_polygon`); None on any failure."""
    try:
        from secondlook.watch.confirm import mask_polygon
        return mask_polygon(mask, scale)
    except Exception:  # noqa: BLE001 - the outline is only for the live view; it must never fail a SAM step
        return None


class Sam3Stepper:
    """T84: the model of `confirm.FocusKeeper`. Transformers Sam3TrackerVideoModel (bf16), one streaming session per person: a
    box at the first frame, then model(inference_session=..., frame=pixels) per frame. Same calls as
    `modal_sam_live.Sam3TrackerStream` (M74: 97 of 100 frames on one dancer at 2 Hz), but frames are JPEG bytes from the ring
    (shorter than the client's frames: boxes are scaled in and out by width) and several people share the one model.
    `step` -> (xyxy box in the client's pixels or None, score 0..1)."""

    def __init__(self, enc: str | None = None, prep: str | None = None, sam=None) -> None:
        """T152: `enc` "eager" | "trt" (default LV_SAM_ENC) and `prep` "cpu" | "gpu" (default LV_SAM_PREP); `sam` is scripts/modal_sam3_trt.py
        (imported when needed). With "trt" the engine is loaded and warmed up here; any failure raises (no eager fallback)."""
        import torch
        from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
        self.torch = torch
        self.enc = _choice("enc", SAM_ENC if enc is None else enc, SAM_ENCS, "eager")
        self.prep = _choice("prep", SAM_PREP if prep is None else prep, SAM_PREPS, "cpu")
        if self.enc == "trt" or self.prep == "gpu":
            sam = sam or _sam3trt()
        if self.enc == "trt":
            sam_engine_path(sam)        # a missing engine stops the start before the weights are loaded
        self.dev, self.dtype = "cuda", torch.bfloat16
        self.processor = Sam3TrackerVideoProcessor.from_pretrained(HF_SAM3_ID)
        self.model = Sam3TrackerVideoModel.from_pretrained(HF_SAM3_ID).to(self.dev, dtype=self.dtype).eval()
        self.swap, self.trt_info = (start_sam_trt(self.model, sam) if self.enc == "trt" else (None, None))
        self.params = sam.prep_params(self.processor.image_processor) if self.prep == "gpu" else None
        self._pixels = sam_prep_function(self.prep, sam)
        from secondlook.watch import confirm as C
        self._prune = C.prune_sam_session
        self.keep = C.sam_keep_frames(self.model.config)      # T239: non-conditioning frames kept per person (18 with the defaults)
        self.prune = True                                     # T239: False = the session keeps every frame (the parity arm)
        from secondlook.watch import track as T
        self._on_stream = T.on_stream
        self.stream = T.make_stream("sam")                    # T268 (LV_STREAM_PRIO): the lowest priority; None = the current stream
        self.masks = None                                     # T268: the masks of the latest step_group ([people, h, w] bool), for parity

    def pixels(self, img):
        """The frame as the model takes it: (pixels [3, 1008, 1008] on the device in the model dtype, original size [h, w])."""
        pixels, original = self._pixels(self, img)
        return pixels.to(self.dev, dtype=self.dtype), original

    def open(self, box, size=None) -> dict:
        sess = self.processor.init_video_session(inference_device=self.dev, processing_device="cpu",
                                                 video_storage_device="cpu", dtype=self.dtype)
        return {"session": sess, "box": [float(v) for v in box], "size": size, "n": 0}

    def _stream_ctx(self):
        """T268: the SAM stream as the current stream for one step (every input comes from the CPU, the masks go back to it inside)."""
        on = getattr(self, "_on_stream", None)
        return on(getattr(self, "stream", None)) if on is not None else contextlib.nullcontext()

    @timed_stage("sam_step")
    def step(self, st: dict, jpeg: bytes):
        with self._stream_ctx():
            return self._step(st, jpeg)

    def _step(self, st: dict, jpeg: bytes):
        import io

        import numpy as np
        from PIL import Image
        torch = self.torch
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        kx, ky = box_scale(st["size"], w, h)       # client pixels -> ring-frame pixels, one factor per axis (T321)
        pixels, original = self.pixels(img)
        if st["n"] == 0:
            self.processor.add_inputs_to_inference_session(inference_session=st["session"], frame_idx=0, obj_ids=1,
                                                           input_boxes=[[scale_box_xy(st["box"], kx, ky)]], original_size=original)
        with torch.no_grad():
            out = self.model(inference_session=st["session"], frame=pixels, frame_idx=st["n"])      # T239: the index is ours (pruned frames)
        if self.prune:
            self._prune(st["session"], st["n"], self.keep)
        st["n"] += 1
        mk = self.processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]])[0]
        m = np.asarray(mk.cpu()).astype(bool).reshape(-1, h, w)[0]
        b = mask_to_xyxy(m)
        self.poly = None if b is None else _mask_outline(m, (1.0 / kx, 1.0 / ky))      # T228: the outline of the mask this step made
        if b is None:
            return None, 0.0
        logit = getattr(out, "object_score_logits", None)            # SAM 2 style output; absent -> a non-empty mask scores 1
        score = float(torch.sigmoid(logit.float().reshape(-1)[0])) if logit is not None else 1.0
        return scale_box_xy(b, 1.0 / kx, 1.0 / ky), score


    # T94: ONE streaming session for all people of a client session; each person is an object id. Transformers 5.23.0 has no
    # remove-object call (`Sam3TrackerVideoInferenceSession` only has reset_tracking_data / reset_inference_session), so adding or
    # removing a person restarts the session on the current frame with every person's latest box as the prompt
    # (`add_inputs_to_inference_session(obj_ids=[...], input_boxes=[[b0, b1, ...]])`). One forward per frame returns all masks.
    multi = True

    def open_group(self, size=None) -> dict:
        return {"session": None, "size": size, "people": [], "n": 0}

    @timed_stage("sam_step")
    def step_group(self, g: dict, jpeg: bytes, seeds: dict | None = None) -> dict:
        """-> {person: (xyxy box in the client's pixels or None, score)}. `seeds` {person: box} (client pixels) restarts the
        session on this frame with those people; None continues it."""
        with self._stream_ctx():
            return self._step_group(g, jpeg, seeds)

    def _step_group(self, g: dict, jpeg: bytes, seeds: dict | None = None) -> dict:
        import io

        import numpy as np
        from PIL import Image
        torch = self.torch
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        kx, ky = box_scale(g["size"], w, h)        # T321: one factor per axis
        pixels, original = self.pixels(img)
        if seeds:
            g["session"] = self.processor.init_video_session(inference_device=self.dev, processing_device="cpu",
                                                             video_storage_device="cpu", dtype=self.dtype)
            g["people"] = sorted(seeds)
            g["n"] = 0
            self.processor.add_inputs_to_inference_session(
                inference_session=g["session"], frame_idx=0, obj_ids=list(range(len(g["people"]))),
                input_boxes=[[scale_box_xy(seeds[p], kx, ky) for p in g["people"]]], original_size=original)
        with torch.no_grad():
            # T239: the frame index is ours (= len(processed_frames) of a session that keeps every frame); then what no later step reads goes
            out = self.model(inference_session=g["session"], frame=pixels, frame_idx=g["n"])
        if self.prune:
            self._prune(g["session"], g["n"], self.keep)
        g["n"] += 1
        mk = self.processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]])[0]
        ms = np.asarray(mk.cpu()).astype(bool).reshape(-1, h, w)
        self.masks = ms
        logit = getattr(out, "object_score_logits", None)
        sc = torch.sigmoid(logit.float().reshape(-1)).cpu().tolist() if logit is not None else [1.0] * len(ms)
        res = {}
        polys = {}
        for i, person in enumerate(g["people"]):
            b = mask_to_xyxy(ms[i]) if i < len(ms) else None
            res[person] = (None, 0.0) if b is None else (scale_box_xy(b, 1.0 / kx, 1.0 / ky), float(sc[i] if i < len(sc) else 1.0))
            if b is not None:
                polys[person] = _mask_outline(ms[i], (1.0 / kx, 1.0 / ky))      # T228: the outline of each mask of this forward (no extra model work)
        self.polys = polys
        return res


def sam_selfcheck(focus, model, gate, log=print) -> dict:
    """T246 (C-48): at start-up, before the SAM thread runs: `confirm.sam_memory_selfcheck` (30 steps on a grey frame, under the GPU lock).
    Memory that still grows over the last steps (or a check that raises) switches the T236 step cap back on (`SAM_SELFCHECK_CAP` steps).
    T250: `log` takes one line, as ConfirmStack's (the callers flush)."""
    import io

    from PIL import Image

    from secondlook.watch import confirm as C
    buf = io.BytesIO()
    Image.new("RGB", (448, 336), (128, 128, 128)).save(buf, format="JPEG")
    try:
        with gate.stage(C.SAM_STAGE), gate:
            res = C.sam_memory_selfcheck(model, buf.getvalue(), [150.0, 60.0, 300.0, 300.0], [448.0, 336.0])
    except Exception as e:  # noqa: BLE001 - the keeper still runs, with the safety net on
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "bytes": [], "growth": None}
    sizes = res["bytes"]
    if res["ok"]:
        log(f"[confirmer] SAM memory self-check: flat over the last {C.SAM_SELFCHECK_TAIL} of {len(sizes)} steps "
            f"({sizes[-1] / 2 ** 20:.1f} MiB)")
    else:
        focus.session_steps = C.SAM_SELFCHECK_CAP
        log(f"[confirmer] WARNING: SAM memory self-check failed ({res.get('error') or f'grew {res['growth']} bytes'}): sessions restart "
            f"every {C.SAM_SELFCHECK_CAP} steps")
    return res


# ---- T104: BAC-4B per-person attribution (LV_ATTRIB=bac). The helpers below are copies of scripts/modal_attrib.py (the container
# only has src/); tests/unit/test_attrib_bac.py checks that they give the same results as the originals.
ATTRIB_MODES = ("off", "bac", "bac_vllm")


def attrib_mode(value: str | None) -> str:
    """T134: LV_ATTRIB -> "bac" (Transformers + peft, the reference arm), "bac_vllm" (vLLM engine) or "off" (anything else, as before)."""
    return value if value in ("bac", "bac_vllm") else "off"


def bac_gpu_util(env=None) -> float:
    """T134: the vLLM engine's share of the GPU (LV_BAC_GPU_UTIL, default 0.50); a value outside (0, 1) is an error."""
    v = float((os.environ if env is None else env).get("LV_BAC_GPU_UTIL") or 0.50)
    if not 0.0 < v < 1.0:
        raise ValueError(f"LV_BAC_GPU_UTIL {v}: must be between 0 and 1")
    return v


BAC_DEFAULT_GIB = 11.3      # T158: today's 0.50 of an A10 (22.6 GiB)
VJLM_DEFAULT_GIB = 5.65     # T158: today's 0.25 of an A10 (Decision 27)


def gib_value(name: str, default: float, env=None) -> float:
    """T158: a memory setting in GiB (`LV_ATTRIB_GIB`, `LV_VJLM_GIB`); unset or empty = `default`; not a positive number is an error."""
    raw = (os.environ if env is None else env).get(name)
    v = float(raw) if raw not in (None, "") else default
    if not v > 0:
        raise ValueError(f"{name} {v}: must be a positive number of GiB")
    return v


def util_from_gib(gib: float, total_gib: float, name: str) -> float:
    """T158: `gpu_memory_utilization` for `gib` GiB on a card with `total_gib` GiB (4 decimals); at or above the card is an error."""
    u = round(gib / total_gib, 4)
    if not 0.0 < u < 1.0:
        raise ValueError(f"{name} {gib} GiB on a card of {total_gib:.2f} GiB is a share of {gib / total_gib:.3f}: must be between 0 and 1")
    return u


def _util_setting(env, frac_name: str, frac_fn, gib_name: str, gib_default: float, total_gib: float) -> tuple:
    env = os.environ if env is None else env
    if env.get(frac_name):          # the fraction variable of T134 / T141 still wins when set
        u = frac_fn(env)
        return u, frac_name, round(u * total_gib, 2)
    gib = gib_value(gib_name, gib_default, env)
    return util_from_gib(gib, total_gib, gib_name), gib_name, round(gib, 2)


def bac_util_for_card(total_gib: float, env=None) -> tuple:
    """T158: the BAC-4B engine's `gpu_memory_utilization` -> (share, the variable it came from, GiB)."""
    return _util_setting(env, "LV_BAC_GPU_UTIL", bac_gpu_util, "LV_ATTRIB_GIB", BAC_DEFAULT_GIB, total_gib)


def card_total_gib() -> float:
    """T158: the card's total memory in GiB, as vLLM sees it (`torch.cuda.mem_get_info`)."""
    import torch
    return torch.cuda.mem_get_info()[1] / 2 ** 30


ATTRIB_MODE = attrib_mode(os.environ.get("LV_ATTRIB"))   # read at deploy; baked into the container env below
ATTRIB_ON = ATTRIB_MODE != "off"
ATTRIB_VLLM = ATTRIB_MODE == "bac_vllm"


def attrib_batch(env=None) -> bool:
    """T106 / T163: `LV_ATTRIB_BATCH` ("0" default, "1"): all selected people of one check go to the model in ONE call (one vLLM `generate`
    with LV_ATTRIB=bac_vllm). The T106 name `LV_ATTRIB_BATCHED` is read when `LV_ATTRIB_BATCH` is unset. Any other value is an error."""
    e = os.environ if env is None else env
    v = e.get("LV_ATTRIB_BATCH") or e.get("LV_ATTRIB_BATCHED") or "0"
    if v not in ("0", "1"):
        raise ValueError(f"LV_ATTRIB_BATCH {v!r}: must be 0 or 1")
    return v == "1"


ATTRIB_BATCHED = attrib_batch()   # T106 / T163: all people in one call (default off)


def attrib_gap_crops(env=None) -> bool:
    """T246 (C-42): `LV_ATTRIB_GAP_CROPS` ("0" default, "1"): a person check crops only the frames the person's track covers (within
    0.6 s), reuses the nearest covered frame for the others and skips a person with fewer than 4 of 8. Off until its arm (wrong-person
    rate on AVA dev) has run. Any other value is an error."""
    v = (os.environ if env is None else env).get("LV_ATTRIB_GAP_CROPS") or "0"
    if v not in ("0", "1"):
        raise ValueError(f"LV_ATTRIB_GAP_CROPS {v!r}: must be 0 or 1")
    return v == "1"


ATTRIB_GAP_CROPS = attrib_gap_crops()
BAC_BASE, BAC_ADAPTER, BAC_SUB = "Qwen/Qwen3-VL-4B-Instruct", "momentslab/beyond-anonymous-captions", "4b"
N_FRAMES, WINDOW_S = 8, 4.0
CROP_SCALE, LONG_SIDE = 1.8, 448
LETTERS = ("A", "B", "C")


def crop_box(box, w: int, h: int, scale: float = CROP_SCALE) -> tuple[int, int, int, int]:
    """Box grown by `scale` about its centre, clipped to the frame. Integer (x1, y1, x2, y2) with x2 > x1, y2 > y1, inside the frame.
    T321 (F13 C3): x1 and y1 are kept at most w - 2 and h - 2 (the guard of focus.expand_box), so a box at or past the right or bottom
    edge still gives a crop inside the frame instead of an empty slice."""
    import math
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * scale / 2, (box[3] - box[1]) * scale / 2
    x1, y1 = max(0, math.floor(cx - hw)), max(0, math.floor(cy - hh))
    x2, y2 = min(w, math.ceil(cx + hw)), min(h, math.ceil(cy + hh))
    x1, y1 = max(0, min(x1, w - 2)), max(0, min(y1, h - 2))
    return x1, y1, min(w, max(x2, x1 + 1)), min(h, max(y2, y1 + 1))


def fit_long_side(w: int, h: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    """(w', h') with max(w', h') == long_side, aspect kept."""
    s = long_side / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


def resize_crop(c, long_side: int = LONG_SIDE):
    """T321 (F13 C2): a person crop (H x W x 3 uint8) to long side `long_side`, aspect kept. Shrinking uses INTER_AREA; enlarging uses
    INTER_CUBIC (INTER_AREA is OpenCV's method for shrinking; enlarging with it is close to INTER_NEAREST). BAC-4B's processor (Qwen3-VL,
    transformers `Qwen2VLImageProcessor`: `smart_resize` to multiples of 32, resample BICUBIC) does not bring a small crop up to this
    size itself, so the enlargement stays here, by the bicubic kernel the processor uses. A crop already at the size is left as it is."""
    import cv2
    h, w = c.shape[:2]
    nw, nh = fit_long_side(w, h, long_side)
    if (nw, nh) == (w, h):
        return c
    return cv2.resize(c, (nw, nh), interpolation=cv2.INTER_CUBIC if max(nw, nh) > max(w, h) else cv2.INTER_AREA)


def span_text(span_s: float | None) -> str:
    """T322 (audit F16): the seconds the request text states: `span_s` rounded to 0.01 s and printed with `:g` (4.0 -> "4", 1.75 -> "1.75";
    ring frames are 0.25 s apart, so the text is the span itself); None = WINDOW_S (the text of every stored BAC-4B row)."""
    return f"{WINDOW_S if span_s is None else round(float(span_s), 2):g}"


def frames_span(times) -> float | None:
    """T322: the seconds the frames sent to BAC-4B span (max - min of their times); None without times."""
    ts = [float(t) for t in (times or [])]
    return max(ts) - min(ts) if ts else None


def question(view: str, phrase: str, span_s: float | None = None) -> str:
    """The modal_attrib question; T322: `span_s` (None = WINDOW_S) is the span the text states (`span_text`)."""
    who = "the outlined person" if view == "outline" else "the person in the centre"
    return (f"These are {N_FRAMES} frames spanning {span_text(span_s)} seconds. Look at {who} during these frames. "
            f"Is it true that this person {phrase} in this interval?\n"
            "A: yes.\nB: no.\nC: not enough evidence.\nAnswer with one letter.")


def p_yes(logits3) -> float:
    """Conditional P(A | A or B) over (A, B, C) logits when P(C) < 0.5, else 0.0 (abstain on not enough evidence)."""
    import math
    m = max(logits3)
    e = [math.exp(x - m) for x in logits3]
    tot = sum(e)
    if e[2] / tot >= 0.5:
        return 0.0
    ab = e[0] + e[1]
    return (e[0] / ab) if ab > 0 else 0.0


def person_crops(jpegs: list, times: list, people: dict, size=None) -> dict:
    """{person: [PIL image per frame]}: view `crop` of modal_attrib. The box of a frame is the nearest one in time of the person's
    track [[t, x1, y1, x2, y2], ...] within `ATTRIB_BOX_GAP_S` (client pixels; `size` [w, h] of the client frame maps it to the ring
    frame, x by the width ratio and y by the height ratio), grown by CROP_SCALE, clipped, resized to LONG_SIDE (`resize_crop`:
    INTER_AREA to shrink, INTER_CUBIC to enlarge). T341: a frame without a box within `ATTRIB_BOX_GAP_S` is never cropped; it reuses
    the nearest covered frame's crop (a person with no covered frame is omitted)."""
    import cv2
    import numpy as np
    from PIL import Image

    from secondlook.watch.confirm import nearest_box
    frames = []
    if hasattr(jpegs, "decode"):       # T215 (B-A9): a `JpegList` the service decoded once, outside the lock, for all the people of the request
        frames = jpegs.decode()
    else:
        for j in jpegs:
            im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError("a frame could not be decoded")
            frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    out: dict = {}
    for person, track in people.items():
        crops: list = [None] * len(frames)
        known: list[int] = []
        for i, (fr, t) in enumerate(zip(frames, times, strict=True)):
            box = nearest_box(track, t)
            if box is None:
                continue
            h, w = fr.shape[:2]
            kx, ky = box_scale(size or None, w, h)
            x1, y1, x2, y2 = crop_box(scale_box_xy(box, kx, ky), w, h)
            crops[i] = Image.fromarray(resize_crop(fr[y1:y2, x1:x2]))
            known.append(i)
        if known:
            out[person] = [crops[min(known, key=lambda k, i=i: (abs(times[k] - times[i]), k))] if c is None else c
                           for i, c in enumerate(crops)]
    return out


class BacAttrib:
    """BAC-4B (Qwen3-VL-4B-Instruct + LoRA, bf16), loaded as `modal_attrib._load("bac4b")` does. `__call__` is the `score` of
    `confirm.AttribService`: one yes/no question per person on that person's 8 crops, p_yes = softmax(A, B, C)[A]. The people are
    prefilled one at a time (`batched` False, the default: the service calls it with one person); with `batched` True and several
    people, in ONE forward (left padding), falling back to one at a time on a CUDA out-of-memory error."""

    def __init__(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        t0 = time.time()
        model = AutoModelForImageTextToText.from_pretrained(BAC_BASE, dtype=torch.bfloat16, device_map="cuda")
        self.model = PeftModel.from_pretrained(model, BAC_ADAPTER, subfolder=BAC_SUB).eval()
        self.proc = AutoProcessor.from_pretrained(BAC_BASE)
        self.proc.tokenizer.padding_side = "left"          # the last position of every row is the answer position
        self.ids = []
        for letter in LETTERS:
            enc = self.proc.tokenizer.encode(letter, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"answer letter {letter!r} is {len(enc)} tokens: {enc}")
            self.ids.append(enc[0])
        self.batched = ATTRIB_BATCHED                      # T106: default off (one person per forward, the lock taken per person)
        self.oom = 0                                      # batched calls that fell back to one at a time
        self.load_s = time.time() - t0
        print(f"[confirmer] BAC-4B loaded in {self.load_s:.1f} s", flush=True)

    def _logits(self, imgs_per_person: list, text: str) -> list:
        """[[logit A, B, C] per person]: one forward over all of them."""
        import torch
        content = [{"type": "image"} for _ in imgs_per_person[0]] + [{"type": "text", "text": text}]
        chat = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        flat = [im for imgs in imgs_per_person for im in imgs]
        inputs = self.proc(text=[chat] * len(imgs_per_person), images=flat, padding=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1].float()
        return [[float(row[i]) for i in self.ids] for row in logits]

    uses_decoded = True

    def prepare(self, jpegs: list, times: list, people: dict, size, phrase: str):
        """T342 (F21 C1b): crop, resize and build the question text outside the GPU lock."""
        crops = person_crops(jpegs, times, people, size)
        names = list(crops)                                # the order of `people` (scoped ones first)
        text = question("crop", phrase, frames_span(times))      # T322: the span of the frames sent
        return names, crops, text

    @timed_stage("person_check")
    def run(self, prepared) -> dict:
        import torch
        names, crops, text = prepared
        rows = None
        if self.batched and len(names) > 1:
            try:
                rows = self._logits([crops[n] for n in names], text)
            except torch.cuda.OutOfMemoryError:
                self.oom += 1
                torch.cuda.empty_cache()
        if rows is None:
            rows = [self._logits([crops[n]], text)[0] for n in names]
        return {n: p_yes(r) for n, r in zip(names, rows, strict=True)}

    def __call__(self, jpegs: list, times: list, people: dict, size, phrase: str) -> dict:
        return self.run(self.prepare(jpegs, times, people, size, phrase))


# ---- T134: BAC-4B on vLLM (LV_ATTRIB=bac_vllm). Copies of the engine and scoring functions of scripts/modal_bac_vllm.py (the container
# only has src/); tests/unit/test_attrib_bac.py checks that they give the same request text, settings and score as the originals.
MERGED_PATH = f"{V}/models/bac4b_merged"      # the merged checkpoint (modal_bac_vllm.MERGED_DIR) on the Volume lv-bench, mounted at V here
# T296: FP8 weights by default (owner rule: every cloud model on the L40S loads FP8). LV_ATTRIB_QUANT: "fp8_ckpt" (default) = the llm-compressor
# FP8_DYNAMIC copy of T269 (modal_bac_vllm.MERGED_FP8_DIR; vision tower and lm_head BF16; M169 / M173), "fp8" = online FP8 of the BF16 folder,
# "none" = the BF16 folder (the explicit opt-out). Copies of modal_bac_vllm.model_path / quant_kwargs (tests/unit/test_fp8_t296.py).
MERGED_FP8_PATH = f"{V}/models/bac4b_merged_fp8"
BAC_QUANTS = ("fp8_ckpt", "fp8", "none")
DEFAULT_BAC_QUANT = "none"     # BF16: the FP8 copy is self-quantised (T269) and lost 3 of 9 dev hits on the live stack (T296)


def bac_quant(value: str | None) -> str:
    """T296: LV_ATTRIB_QUANT -> one of BAC_QUANTS; unset or empty = DEFAULT_BAC_QUANT; anything else is an error."""
    v = (value or "").strip() or DEFAULT_BAC_QUANT
    if v not in BAC_QUANTS:
        raise ValueError(f"LV_ATTRIB_QUANT {value!r}: choose from {', '.join(BAC_QUANTS)}")
    return v


def bac_model_path(quant: str) -> str:
    """T296: the folder the BAC-4B engine loads (= modal_bac_vllm.model_path)."""
    return MERGED_FP8_PATH if bac_quant(quant) == "fp8_ckpt" else MERGED_PATH


def bac_quant_kwargs(quant: str) -> dict:
    """T296: vLLM's quantisation argument (= modal_bac_vllm.quant_kwargs): online FP8 for "fp8"; none for the FP8 checkpoint (vLLM reads its
    compressed-tensors quantization_config) and for BF16."""
    return {"quantization": "fp8"} if bac_quant(quant) == "fp8" else {}


ATTRIB_QUANT = bac_quant(os.environ.get("LV_ATTRIB_QUANT"))      # read at deploy; baked into the container env below
BAC_MAX_NUM_SEQS = 4                          # at most 4 people per check
# T322 (audit F15): with LV_BATCHED_PREFILL=1, max_num_batched_tokens covers the largest batch (BAC_MAX_NUM_SEQS full requests), at most this
# many tokens. vLLM 0.34.0 vllm/config/scheduler.py: max_num_batched_tokens is the "Maximum number of tokens that can be processed in a single
# iteration" (line 48); the encoder input budget and encoder cache follow it (lines 350-351); a value above max_num_seqs x max_model_len only
# logs a warning (391-397). T322 send-back: opt-in, default off (one full request + PHRASE_MARGIN, as before T322): the extra activation
# memory (modal_live.BAC_BATCH_EXTRA_GIB) is an estimate, not measured.
BAC_BATCHED_TOKENS_CAP = 8192                 # = modal_vjlm_vllm.BATCHED_TOKENS_CAP
BATCHED_PREFILL_ENV = "LV_BATCHED_PREFILL"    # = modal_vjlm_vllm.BATCHED_PREFILL_ENV = modal_live.BATCHED_PREFILL_ENV


def batched_prefill(env=None) -> bool:
    """T322: LV_BATCHED_PREFILL -> on ("1") or off (unset, empty or "0", the default); anything else is an error. `env` None = os.environ
    (= modal_vjlm_vllm.batched_prefill)."""
    v = ((os.environ if env is None else env).get(BATCHED_PREFILL_ENV) or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"{BATCHED_PREFILL_ENV} {v!r}: 1 (on) or 0 / unset (off)")
    return v == "1"
LOGPROBS = 20
PHRASE_MARGIN = 64                            # tokens added to the measured request for a longer action phrase than the placeholder
MAX_MODEL_LEN = 2560                          # 8 images of long side 448 (<= 196 merged tokens each) + chat template + question


def letter_logprobs(top: dict, ids) -> tuple[list[float], list[str]]:
    """top: {token id: logprob} of the one generated position -> ([lp(A), lp(B), lp(C)], letters absent from `top`); absent = -inf."""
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


def batched_tokens(request_tokens: int, margin: int = PHRASE_MARGIN) -> int:
    """Smallest max_num_batched_tokens that fits one full request: its measured token count plus a phrase margin."""
    if request_tokens <= 0:
        raise ValueError(f"request_tokens {request_tokens}: must be positive")
    return request_tokens + margin


def image_size_limits(size: dict, long_side: int) -> dict:
    """The processor's `size` dict with longest_edge (a pixel count for Qwen-VL processors) capped to a long_side square."""
    out = dict(size)
    cap = long_side * long_side
    out["longest_edge"] = min(int(out["longest_edge"]), cap) if out.get("longest_edge") else cap
    return out


def bac_batched_tokens(request_tokens: int, max_num_seqs: int = BAC_MAX_NUM_SEQS, cap: int = BAC_BATCHED_TOKENS_CAP,
                       on: bool | None = None) -> int:
    """T322: max_num_batched_tokens of the BAC-4B engine. Off (the default; `on` None = `batched_prefill()`): one full request
    (`batched_tokens`, 1,709 logged). On: `max_num_seqs` full requests in one scheduler step, at most `cap` (never below one request):
    with the logged request (1,645 tokens + PHRASE_MARGIN = 1,709) and 4 people, 6,836."""
    one = batched_tokens(request_tokens)
    if not (batched_prefill() if on is None else on):
        return one
    return max(one, min(cap, max(1, int(max_num_seqs)) * one))


def image_only_limits(n_images: int) -> dict:
    """T322 (audit F15): `limit_mm_per_prompt` of an image-only engine (= secondlook.watch.vllm_backend.image_only_limits): video 0. vLLM
    0.34.0 vllm/config/multimodal.py `get_limit_per_prompt` (lines 699-712): an unspecified modality is allowed 999 items."""
    return {"image": int(n_images), "video": 0}


def make_request(proc, imgs, phrase: str, span_s: float | None = None) -> dict:
    """vLLM request: the chat string of `BacAttrib._logits` (one image placeholder per frame + the question) and the images. T322: `span_s`
    = the seconds the frames span (None = WINDOW_S, the stored rows' text)."""
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question("crop", phrase, span_s)}]
    chat = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    return {"prompt": chat, "multi_modal_data": {"image": imgs}}


def full_request_tokens(proc) -> int:
    """Token count of one full request (N_FRAMES images of the largest crop size, plus the chat template and question)."""
    from PIL import Image
    imgs = [Image.new("RGB", (LONG_SIDE, LONG_SIDE)) for _ in range(N_FRAMES)]
    chat = make_request(proc, imgs, "x")["prompt"]
    return len(proc(text=[chat], images=imgs, return_tensors="pt")["input_ids"][0])


def make_engine(gpu_util: float, max_num_seqs: int = BAC_MAX_NUM_SEQS, path: str = "", quant: str = ""):
    """vLLM engine on the merged folder (`modal_bac_vllm.make_engine` with the same quant). -> (llm, sampling, letter ids, processor,
    load seconds). T322: max_num_batched_tokens = `bac_batched_tokens` (one request + PHRASE_MARGIN as modal_bac_vllm, or with
    LV_BATCHED_PREFILL=1 max_num_seqs full requests, at most 8192), limit_mm_per_prompt with video 0, and the letters read with `logprob_token_ids`
    as the warm-up (`warm_label_ids`) reads them. T296: `quant` "" = ATTRIB_QUANT (LV_ATTRIB_QUANT, default the FP8 checkpoint); `path` ""
    = bac_model_path(quant). Non-quantised parts (vision tower, lm_head, norms) run in bf16."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    quant = bac_quant(quant or ATTRIB_QUANT)
    path = path or bac_model_path(quant)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(path)
    mnbt = bac_batched_tokens(full_request_tokens(proc), max_num_seqs)
    size = image_size_limits(dict(proc.image_processor.size), LONG_SIDE)
    llm = LLM(model=path, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=gpu_util,
              max_num_seqs=max_num_seqs, max_num_batched_tokens=mnbt, mm_processor_kwargs={"size": size},
              limit_mm_per_prompt=image_only_limits(N_FRAMES), enable_prefix_caching=True, enforce_eager=False, seed=0,
              max_logprobs=LOGPROBS, **bac_quant_kwargs(quant))
    print(f"[engine] BAC-4B {path} (LV_ATTRIB_QUANT {quant}), gpu_util {gpu_util}, max_num_seqs {max_num_seqs}, "
          f"max_num_batched_tokens {mnbt}", flush=True)
    ids = []
    for letter in LETTERS:
        enc = proc.tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"answer letter {letter!r} is {len(enc)} tokens: {enc}")
        ids.append(enc[0])
    # T322 (audit F06 3b): the three letter ids read exactly (vLLM 0.34.0 vllm/sampling_params.py lines 367-372, `logprob_token_ids`), the
    # sampling `warm_label_ids` compiles; the top-LOGPROBS list could leave a letter out (none of the stored rows lost one)
    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=list(ids))
    return llm, sampling, ids, proc, round(time.time() - t0, 1)


class BacVllmAttrib:
    """BAC-4B on a vLLM engine: the `score` of `confirm.AttribService`, same crops, question and A/B/C softmax as `BacAttrib`. `engine` is
    the tuple `make_engine` returns (built here when None). One request per person; the people of one call go to the engine together
    (`batched` only decides whether the service passes one person or all of them per call, T106)."""

    uses_decoded = True               # T215 (B-A9): `AttribService` decodes the frames once (`JpegList`) before it takes the lock

    def __init__(self, engine=None, gpu_util: float | None = None, rebuild=None) -> None:
        from secondlook.watch.engines import EngineGuard
        self.gpu_util = bac_gpu_util() if gpu_util is None else gpu_util
        # T236: an engine built here can be built again (`restart`); a given one only with `rebuild` (a callable -> the make_engine tuple)
        self.rebuild = rebuild if engine is not None else (lambda: make_engine(self.gpu_util))
        self.llm, self.sampling, self.ids, self.proc, self.load_s = engine or make_engine(self.gpu_util)
        self.batched = ATTRIB_BATCHED
        self.oom = 0                       # kept for the selftest's report; the engine does not fall back
        self.missing = 0                   # requests whose top log-probs did not hold all three letters
        self.guard = EngineGuard("BAC-4B", self.restart if self.rebuild is not None else None)
        print(f"[confirmer] BAC-4B (vLLM) ready, engine load {self.load_s:.1f} s", flush=True)

    def restart(self) -> None:
        """T236: the BAC-4B engine again (EngineGuard's thread): the old one freed, a new one, one warm request of blank crops."""
        from PIL import Image

        from secondlook.watch.engines import shutdown_llm
        old, self.llm = self.llm, None
        shutdown_llm(old)
        del old
        self.llm, self.sampling, self.ids, self.proc, self.load_s = self.rebuild()
        self.llm.generate([make_request(self.proc, [Image.new("RGB", (64, 128))] * N_FRAMES, "is moving")], self.sampling,
                          use_tqdm=False)      # T246 (C-53)

    def prepare(self, jpegs: list, times: list, people: dict, size, phrase: str):
        """T342 (F21 C1b): crop, resize and build vLLM requests outside the GPU lock."""
        crops = person_crops(jpegs, times, people, size)
        names = list(crops)
        span = frames_span(times)          # T322 (audit F16): the span of the frames sent (a clamped ring, reused gap frames)
        reqs = [make_request(self.proc, crops[n], phrase, span) for n in names]
        return names, reqs

    @timed_stage("person_check")
    def run(self, prepared) -> dict:
        names, reqs = prepared
        self.guard.check()                 # T236: skipped at once while the engine restarts
        outs = self.guard.call(lambda: self.llm.generate(reqs, self.sampling, use_tqdm=False))    # T163: ONE call; T246 (C-53): no bar
        res, missing = scores_from_outputs(names, outs, self.ids)
        self.missing += missing
        return res

    def __call__(self, jpegs: list, times: list, people: dict, size, phrase: str) -> dict:
        return self.run(self.prepare(jpegs, times, people, size, phrase))


def scores_from_outputs(names: list, outs: list, ids) -> tuple[dict, int]:
    """T163: {person: p_yes} from the outputs of ONE `generate` over the people `names` (output k answers request k = person k), and the
    number of requests whose top log-probs lacked one of the letters. A different count of outputs is an error."""
    if len(outs) != len(names):
        raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(names)} requests")
    res, missing_n = {}, 0
    for n, o in zip(names, outs, strict=True):
        lps, missing = letter_logprobs({tid: lp.logprob for tid, lp in o.outputs[0].logprobs[0].items()}, ids)
        missing_n += bool(missing)
        res[n] = p_yes_from_logprobs(lps)
    return res, missing_n


PARITY_THRESHOLD = 0.8        # T163: the decision threshold of a per-person check (`--selftest-attrib-parity` counts flips at it)


def attrib_parity(score, jpegs: list, times: list, people: dict, size, phrase: str, threshold: float = PARITY_THRESHOLD) -> dict:
    """T163: runs `score` (the `score` of `AttribService`) on the same inputs twice: one person per call (the default path) and all
    people in ONE call (LV_ATTRIB_BATCH=1). -> {"max_abs_p_yes_diff", "decision_flips" (persons whose p_yes is on different sides of
    `threshold`), "single", "batched"}."""
    single: dict = {}
    for name, track in people.items():
        single.update(score(jpegs, times, {name: track}, size, phrase))
    batched = score(jpegs, times, dict(people), size, phrase)
    if sorted(single) != sorted(batched):
        raise RuntimeError(f"the two paths answered for different people: {sorted(single)} against {sorted(batched)}")
    diffs = {n: abs(single[n] - batched[n]) for n in single}
    flips = [n for n in single if (single[n] >= threshold) != (batched[n] >= threshold)]
    return {"max_abs_p_yes_diff": max(diffs.values()), "decision_flips": len(flips), "flipped": flips,
            "single": single, "batched": batched}


def merge_parity(runs: list) -> dict:
    """T163: the summary of several `attrib_parity` results: largest |difference|, total flips, number of comparisons (people x runs)."""
    return {"max_abs_p_yes_diff": max(r["max_abs_p_yes_diff"] for r in runs), "decision_flips": sum(r["decision_flips"] for r in runs),
            "comparisons": sum(len(r["single"]) for r in runs), "runs": len(runs)}


# ---- T141: the V-JEPA-LM language model on a second vLLM engine (LV_VJLM=vllm). The engine, the prompt splice and the scoring are the
# functions of scripts/modal_vjlm_vllm.py (T137), imported when needed (no vLLM, no Modal wiring at module load).
VJLM_MODES = ("hf", "vllm")
VJLM_DEFAULT_GPU_UTIL = 0.15


def vjlm_mode(value: str | None) -> str:
    """T141: LV_VJLM -> "hf" (unset or empty; the Transformers LM, the reference arm) or "vllm"; anything else is an error."""
    if value in (None, ""):
        return "hf"
    if value not in VJLM_MODES:
        raise ValueError(f"LV_VJLM {value!r}: must be one of {VJLM_MODES}")
    return value


def vjlm_gpu_util(env=None) -> float:
    """T141: the V-JEPA-LM engine's share of the GPU (LV_VJLM_GPU_UTIL, default 0.15); a value outside (0, 1) is an error."""
    v = float((os.environ if env is None else env).get("LV_VJLM_GPU_UTIL") or VJLM_DEFAULT_GPU_UTIL)
    if not 0.0 < v < 1.0:
        raise ValueError(f"LV_VJLM_GPU_UTIL {v}: must be between 0 and 1")
    return v


def vjlm_util_for_card(total_gib: float, env=None) -> tuple:
    """T158: the V-JEPA-LM engine's `gpu_memory_utilization` -> (share, the variable it came from, GiB)."""
    return _util_setting(env, "LV_VJLM_GPU_UTIL", vjlm_gpu_util, "LV_VJLM_GIB", VJLM_DEFAULT_GIB, total_gib)


def memory_plan(total_gib: float, bac_on: bool, vjlm_on: bool, env=None) -> dict:
    """T158: the vLLM memory of this start on a card of `total_gib` GiB: {"card_gib", "bac": {"util", "source", "gib"} | None, "vjlm": ... | None}."""
    plan: dict = {"card_gib": round(total_gib, 2), "bac": None, "vjlm": None}
    for key, on, fn in (("bac", bac_on, bac_util_for_card), ("vjlm", vjlm_on, vjlm_util_for_card)):
        if on:
            u, source, gib = fn(total_gib, env)
            plan[key] = {"util": u, "source": source, "gib": gib}
    return plan


def memory_line(plan: dict) -> str:
    """T158: the start-up line with both engines' GiB and `gpu_memory_utilization`."""
    def one(p):
        return "off" if p is None else f"{p['gib']} GiB = gpu_memory_utilization {p['util']} ({p['source']})"
    return f"[confirmer] vLLM memory on a {plan['card_gib']} GiB card: BAC-4B {one(plan['bac'])}; V-JEPA-LM {one(plan['vjlm'])}"


VJLM_MODE = vjlm_mode(os.environ.get("LV_VJLM"))     # read at deploy; baked into the container env below
VJLM_VLLM = VJLM_MODE == "vllm"
PROMPT_CACHE = os.environ.get("LV_VJLM_PROMPT_CACHE", "1") != "0"   # alert path item 6 (default on): prompts built at pre-encode


def _vv():
    """scripts/modal_vjlm_vllm.py as a module: next to this file locally, in /repo/scripts inside the container."""
    for d in (str(pathlib.Path(__file__).resolve().parent), f"{CODE}/scripts"):
        if pathlib.Path(d, "modal_vjlm_vllm.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    import modal_vjlm_vllm
    return modal_vjlm_vllm


def make_vjlm_engine(vp, gpu_util: float, vv=None) -> tuple:
    """The vLLM engine on the standalone V-JEPA-LM LM, sized as `modal_vjlm_vllm.start_stack` does (max_model_len = the longest prompt of
    the five selftest questions + 64 tokens, max_num_seqs 8). It starts BEFORE this process has a CUDA context. -> (llm, sampling, A/B ids,
    max_model_len, start seconds)."""
    vv = vv or _vv()
    mod, tok, cfg = vv.load_processing()
    questions = [vp.prompt_yesno(vp.phrase(n)) for n in vv.QUESTION_CLASSES]
    n_vis = (cfg["num_frames"] // 2) * cfg["evidence_cells"] ** 2
    limit = vv.prompt_len_limit([e["first"] for e in vv.scoring_examples(mod, tok, questions, n_vis)])
    print(f"[confirmer] V-JEPA-LM engine: max_model_len {limit}", flush=True)
    llm, sampling, ids, sec = vv.make_engine(gpu_util, limit, quantization="fp8" if VJLM_QUANT == "fp8" else None)     # T296
    return llm, sampling, ids, limit, sec


class VjlmVllmScorer:
    """T141: the raw [yes, no] scores of `shared_scores`, from a vLLM engine. `scores(model, ev, questions)` builds each question's prompt
    embeddings with the Transformers model's own splice (`model._embed`, cut at the first answer position) and sends ALL questions in ONE
    `generate` call. The caller holds the model lock. `engine` is the tuple `make_vjlm_engine` returns."""

    def __init__(self, engine, vv=None, rebuild=None) -> None:
        from secondlook.watch.engines import EngineGuard
        self.llm, self.sampling, self.ids, self.max_model_len, self.load_s = engine
        self.vv = vv or _vv()
        self.calls = 0                    # generate calls so far
        self.rebuild = rebuild            # T236: callable -> the make_vjlm_engine tuple (the same arguments), or None (no restart)
        self.guard = EngineGuard("V-JEPA-LM", self.restart if rebuild is not None else None)

    def restart(self) -> None:
        """T236: the V-JEPA-LM engine again (EngineGuard's thread): the old one freed, a new one, one warm prompt-embeds request."""
        import torch

        from secondlook.watch.engines import shutdown_llm
        old, self.llm = self.llm, None
        shutdown_llm(old)
        del old
        self.llm, self.sampling, self.ids, self.max_model_len, self.load_s = self.rebuild()
        hidden = self.llm.llm_engine.model_config.get_hidden_size()
        self.llm.generate([{"prompt_embeds": torch.zeros(32, hidden, dtype=torch.bfloat16)}], self.sampling, use_tqdm=False)

    def prompts(self, model, ev, questions: list, cached: dict | None = None) -> tuple[list, list]:
        """The `vllm_prompts` of `questions` on `ev`; alert path item 6: a question in `cached` ({question: (prompt, length)}, built by
        `add_prompts` on the same evidence) is taken from it, the others are built now (one question's prompt never depends on the
        others: the same tensors either way)."""
        mod = sys.modules[type(model).__module__]       # the model's remote code, as `shared_scores` uses it
        cached = cached or {}
        missing = [q for q in questions if q not in cached]
        built: dict = {}
        if missing:
            out, lens = self.vv.vllm_prompts(model, mod, ev, missing)
            built = {q: (o, n) for q, o, n in zip(missing, out, lens, strict=True)}
        got = [cached[q] if q in cached else built[q] for q in questions]
        return [dict(p) for p, _ in got], [n for _, n in got]

    def scores(self, model, ev, questions: list, prompts: dict | None = None) -> list:
        self.guard.check()                # T236: skipped at once while the engine restarts
        prompts, lens = self.prompts(model, ev, questions, prompts)
        if max(lens) >= self.max_model_len:
            raise ValueError(f"a prompt of {max(lens)} tokens does not fit max_model_len {self.max_model_len} (a longer action phrase "
                             f"than the engine was sized for)")
        scores, _ = self.guard.call(lambda: self.vv.vllm_scores(self.llm, self.sampling, prompts, self.ids))
        self.calls += 1
        return scores


def free_hf_lm(model, log=print, allocated=None) -> dict:
    """T141: with the LM on vLLM the Transformers copy is not needed. Frees the decoder layers (and an untied output head) once the encoder
    and the bridge are loaded; the embedding table stays (the evidence splice `model._embed` reads it). Prints the memory freed.
    -> {"param_mib": weights dropped, "allocated_before_mib", "allocated_after_mib"} (allocated: torch's counter, None without CUDA)."""
    import gc

    import torch
    if allocated is None:
        def allocated():
            return torch.cuda.memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None
    lm = model.language_model
    before = allocated()
    drop = [lm.model.layers] + ([] if getattr(lm.lm_head, "weight", None) is lm.get_input_embeddings().weight else [lm.lm_head])
    n_bytes = sum(p.numel() * p.element_size() for m in drop for p in m.parameters())
    lm.model.layers = torch.nn.ModuleList()
    if len(drop) > 1:
        lm.lm_head = torch.nn.Identity()
    del drop
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    after = allocated()
    out = {"param_mib": n_bytes / 2 ** 20, "allocated_before_mib": before, "allocated_after_mib": after}
    seen = "n/a" if before is None else f"{before - after:.0f} MiB (allocated {before:.0f} -> {after:.0f} MiB)"
    log(f"[confirmer] Transformers LM freed: {n_bytes / 2 ** 20:.0f} MiB of weights; torch allocated freed {seen}; embedding table kept")
    return out


# ---- T143: the TensorRT BF16 encoder (LV_VJLM_ENC=trt) and the GPU resize (LV_VJLM_PREP=gpu_resize). The engine loader, `TrtEncoder` and the
# preparation functions are those of scripts/modal_vjepa_trt.py (imported when the container starts: no TensorRT import at module load).
VJLM_ENCS = ("eager", "trt")
VJLM_PREPS = ("cpu", "gpu_resize")
# T296: the precision of BOTH TensorRT engines (the V-JEPA-LM encoder and the SAM 3 image encoder), LV_TRT_PRECISION: "fp8" (default; ModelOpt
# FP8 Q/DQ, built with `modal_vjepa_trt.py::build_main --precision fp8` and `modal_sam3_trt.py::build_main --precision fp8`) or "bf16" (opt-out,
# the T143 / T152 engines). Inputs and outputs stay bf16 in both.
TRT_PRECISIONS = ("fp8", "bf16")


def _choice(name: str, value: str | None, allowed: tuple, default: str) -> str:
    if value in (None, ""):
        return default
    if value not in allowed:
        raise ValueError(f"{name} {value!r}: must be one of {allowed}")
    return value


def trt_precision(value: str | None) -> str:
    """T296: LV_TRT_PRECISION -> "bf16" (unset or empty) or "fp8"; anything else is an error. BF16 by default: no FP8 checkpoint of
    V-JEPA 2 or SAM 3 exists (official or community), and self-quantisation (ModelOpt) is out of scope by project rule."""
    return _choice("LV_TRT_PRECISION", value, TRT_PRECISIONS, "bf16")


TRT_PRECISION = trt_precision(os.environ.get("LV_TRT_PRECISION"))      # read at deploy; baked into the container env below
# T296: V-JEPA-LM's language model on vLLM, LV_VJLM_QUANT: "fp8" (default; online FP8 at load, no FP8 copy of this checkpoint exists) or
# "none" (bf16, the opt-out). The embedding table and the splice stay bf16 (prompt embeds are bf16).
VJLM_QUANTS = ("fp8", "none")


def vjlm_quant(value: str | None) -> str:
    """T296: LV_VJLM_QUANT -> "none" (unset or empty; BF16) or "fp8" (vLLM online); anything else is an error. BF16 by default: no
    FP8 checkpoint of the V-JEPA-LM language model exists, and self-quantisation is out of scope by project rule."""
    return _choice("LV_VJLM_QUANT", value, VJLM_QUANTS, "none")


VJLM_QUANT = vjlm_quant(os.environ.get("LV_VJLM_QUANT"))


def vjlm_enc(value: str | None) -> str:
    """T143: LV_VJLM_ENC -> "eager" (unset or empty; the reference arm) or "trt"; anything else is an error."""
    return _choice("LV_VJLM_ENC", value, VJLM_ENCS, "eager")


def vjlm_prep(value: str | None) -> str:
    """T143: LV_VJLM_PREP -> "cpu" (unset or empty) or "gpu_resize"; anything else is an error."""
    return _choice("LV_VJLM_PREP", value, VJLM_PREPS, "cpu")


VJLM_ENC = vjlm_enc(os.environ.get("LV_VJLM_ENC"))      # read at deploy; baked into the container env below
VJLM_PREP = vjlm_prep(os.environ.get("LV_VJLM_PREP"))


def check_trt_image(enc: str, torch214_image: bool, var: str = "LV_VJLM_ENC") -> None:
    """torch-tensorrt 2.14.0 needs torch 2.14.0, which the vLLM 0.34.0 image brings (LV_VJLM=vllm or LV_ATTRIB=bac_vllm). `var` names the
    setting in the message (T152: LV_SAM_ENC uses the same rule)."""
    if enc == "trt" and not torch214_image:
        raise ValueError(f"{var}=trt needs the torch 2.14 image: set LV_VJLM=vllm or LV_ATTRIB=bac_vllm")


def _trt():
    """scripts/modal_vjepa_trt.py as a module: next to this file locally, in /repo/scripts inside the container."""
    for d in (str(pathlib.Path(__file__).resolve().parent), f"{CODE}/scripts"):
        if pathlib.Path(d, "modal_vjepa_trt.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    import modal_vjepa_trt
    return modal_vjepa_trt


def prep_function(prep: str, trt=None):
    """The preparation of a window: (jpegs, times) -> (video [3, 32, 384, 384], frame times, source indices).
    "cpu": `direct_frames` (OpenCV decode, resize and normalise on the CPU). "gpu_resize": OpenCV decode on the CPU, resize and normalise
    on the GPU (`modal_vjepa_trt.cpu_decode_gpu_resize`, the arm M105 and M106 measured)."""
    if prep == "cpu":
        return direct_frames
    if prep == "gpu_resize":
        return (trt or _trt()).cpu_decode_gpu_resize
    raise ValueError(f"prep {prep!r}: must be one of {VJLM_PREPS}")


def gpu_tag(gpu: str) -> str:
    """T158: the engine folder of a Modal GPU name (`LV_GPU`): A10 "a10", L40S "l40s", A100-40GB "a100-40"; anything else is an error."""
    if gpu not in GPU_TAGS:
        raise ValueError(f"LV_GPU {gpu!r}: a TensorRT engine is built for one of {tuple(GPU_TAGS)}")
    return GPU_TAGS[gpu]


def engine_location(root, filename: str, gpu: str) -> pathlib.Path:
    """T158: where the engine `filename` is read: `<root>/<tag>/<filename>`; on an A10 the flat `<root>/<filename>` of the first builds is
    used when the tagged file is not there. A missing engine gives the tagged path (for the error message)."""
    tagged = pathlib.Path(root, gpu_tag(gpu), filename)
    flat = pathlib.Path(root, filename)
    return flat if gpu == "A10" and not tagged.is_file() and flat.is_file() else tagged


CACHE_DIR = "cache/vllm"      # T163: under the Volume mount; one folder per GPU tag


def cache_tag(gpu: str) -> str:
    """T163: the folder tag of a Modal GPU name for the compile cache: the engine tag when there is one (A10 "a10", L40S "l40s",
    A100-40GB "a100-40"), else the lower-case name with every other character as "-" (T4 "t4"). A compiled graph and a Triton kernel are
    tied to the GPU architecture, so one folder per tag."""
    if gpu in GPU_TAGS:
        return GPU_TAGS[gpu]
    tag = re.sub(r"[^a-z0-9]+", "-", str(gpu).lower()).strip("-")
    if not tag:
        raise ValueError(f"LV_GPU {gpu!r}: no folder tag")
    return tag


def compile_cache_base(gpu: str, root: str = V) -> str:
    """T163: `<root>/cache/vllm/<gpu tag>`, the folder of the compile caches of one GPU on the Volume."""
    return f"{root}/{CACHE_DIR}/{cache_tag(gpu)}"


def compile_cache_env(gpu: str, root: str = V) -> dict:
    """T163: the environment of the container so that vLLM's `torch.compile` artifacts (VLLM_CACHE_ROOT), torch inductor's cache and
    Triton's kernel cache are all inside `compile_cache_base`. Must be set before vLLM starts (the engine process inherits it)."""
    base = compile_cache_base(gpu, root)
    return {"VLLM_CACHE_ROOT": base, "TORCHINDUCTOR_CACHE_DIR": f"{base}/inductor", "TRITON_CACHE_DIR": f"{base}/triton"}


def cache_state(base) -> tuple:
    """T163: (number of files, total bytes) under `base`; (0, 0) when it does not exist."""
    n = size = 0
    for p in pathlib.Path(base).rglob("*"):
        try:
            if p.is_file():
                n += 1
                size += p.stat().st_size
        except OSError:        # a file that vanished between the walk and the stat
            continue
    return n, size


def cache_grew(before: tuple, after: tuple) -> bool:
    """T163: True when files were added or bytes changed upward since `before` (the Volume is committed only then)."""
    return after[0] > before[0] or after[1] > before[1]


def synthetic_window(n: int = 8, size: tuple = (640, 360), span_s: float = 3.5) -> tuple:
    """T163: `n` JPEG frames of textured noise (a shifted copy of one image per frame) and their times over `span_s` seconds: the shape of
    a ring window, for the warm-up and the selftests. -> (jpegs, times)."""
    import cv2
    import numpy as np
    base = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    jpegs = [cv2.imencode(".jpg", np.roll(base, 3 * k, axis=1))[1].tobytes() for k in range(n)]
    return jpegs, [span_s * k / max(n - 1, 1) for k in range(n)]


WARMUP_PEOPLE = (1, 4)       # T163: the per-person checks the warm-up runs (all kernels of a 1-person and a 4-person call)


def warm_up(confirm, check, people_counts=WARMUP_PEOPLE, log=print) -> dict:
    """T163: one real-shaped confirm (`confirm()`: an 8-frame window through prep, encoder and LM scoring) and one per-person check per
    count in `people_counts` (`check(k)`; `check` None skips them), each timed; a step that raises is logged and recorded under "errors"
    (the service still starts: the first real request then compiles what is missing). -> {"confirm_s", "check_s": {k: s}, "errors"}."""
    out: dict = {"confirm_s": None, "check_s": {}, "errors": []}

    def step(name: str, fn):
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - a failed warm-up must not stop the service
            out["errors"].append(f"{name}: {type(e).__name__}: {e}")
            log(f"[confirmer] warm-up {name} FAILED: {type(e).__name__}: {e}")
            return None
        sec = time.perf_counter() - t0
        log(f"[confirmer] warm-up {name}: {sec:.2f} s")
        return sec
    out["confirm_s"] = step("confirm", confirm)
    if check is not None:
        for k in people_counts:
            out["check_s"][k] = step(f"check of {k} people", lambda k=k: check(k))
    return out


def warm_label_ids(engines: list, log=print, make_sampling=None) -> dict:
    """T194: one request per engine that asks for `logprob_token_ids` with the exact label tokens the service reads, so vLLM's Triton
    kernel `_fill_logprob_token_ids_kernel` compiles before the service is ready. `engines`: [(name, llm, ids, request)]. A failing
    engine is logged and recorded, never stops the start. -> {"sec": {name: s}, "errors": [...]}."""
    if make_sampling is None:
        def make_sampling(ids):
            from vllm import SamplingParams
            return SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=list(ids))
    out: dict = {"sec": {}, "errors": []}
    for name, llm, ids, request in engines:
        t0 = time.perf_counter()
        try:
            outs = llm.generate([request], make_sampling(ids), use_tqdm=False)
            if len(outs) != 1:
                raise RuntimeError(f"{len(outs)} outputs for 1 request")
        except Exception as e:  # noqa: BLE001 - a failed warm-up must not stop the service
            out["errors"].append(f"{name}: {type(e).__name__}: {e}")
            log(f"[confirmer] warm-up label ids {name} FAILED: {type(e).__name__}: {e}")
            continue
        out["sec"][name] = time.perf_counter() - t0
        log(f"[confirmer] warm-up label ids {name}: {out['sec'][name]:.2f} s")
    return out


def running_gpu() -> tuple:
    """T158: (`torch.cuda.get_device_name()`, compute capability as a tuple) of the GPU this container runs on."""
    import torch
    return torch.cuda.get_device_name(0), tuple(torch.cuda.get_device_capability(0))


def check_engine_gpu(path, root, gpu: str, device_name: str, capability) -> dict:
    """T158: refuses an engine built on another GPU. The build writes `<engine>.gpu.json` ({"gpu", "capability"}: the device name and compute
    capability) next to it; both must equal the running GPU's. A flat A10 engine of the first builds has no record: it is accepted on a device
    named A10 with capability (8, 6) only. -> the record (or {"legacy_flat_a10": True})."""
    path, capability = pathlib.Path(path), tuple(capability)
    record = path.with_name(path.name + ".gpu.json")
    if not record.is_file():
        if gpu == "A10" and path.parent == pathlib.Path(root) and re.search(r"\bA10\b", device_name) and capability == (8, 6):
            return {"legacy_flat_a10": True}
        raise RuntimeError(f"{path}: no GPU record {record.name} next to the engine, so it cannot be checked against this GPU "
                           f"({device_name}, sm_{capability[0]}{capability[1]}); rebuild it with LV_TRT_GPU={gpu}")
    rec = json.loads(record.read_text())
    built = (rec["gpu"], tuple(rec["capability"]))
    if built != (device_name, capability):
        raise RuntimeError(f"{path}: the engine was built on {built[0]} (sm_{built[1][0]}{built[1][1]}), this container runs on "
                           f"{device_name} (sm_{capability[0]}{capability[1]}); a TensorRT engine only runs on the GPU it was built for. "
                           f"Rebuild with LV_TRT_GPU={gpu} or deploy with the LV_GPU it was built for")
    return rec


def load_trt_encoder(model, trt=None, gpu: str | None = None):
    """Loads the BF16 engine from the Volume and wraps it for `model`. A missing, unloadable or other-GPU engine is an error (no eager
    fallback). -> (the `TrtEncoder`, the engine path). It does not swap the encoder yet."""
    trt, gpu = trt or _trt(), gpu or GPU_NAME
    path = engine_location(trt.ENGINE_DIR, trt.engine_file(TRT_PRECISION), gpu)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the {TRT_PRECISION} TensorRT engine is missing; run modal_vjepa_trt.py::build_main --precision "
                                f"{TRT_PRECISION} with LV_TRT_GPU={gpu} first (LV_VJLM_ENC=trt does not fall back to the eager encoder; "
                                f"LV_TRT_PRECISION=bf16 is the opt-out)")
    check_engine_gpu(path, trt.ENGINE_DIR, gpu, *running_gpu())
    try:
        return trt.TrtEncoder(model, trt._load_trt(str(path)), TRT_PRECISION), path
    except Exception as e:
        raise RuntimeError(f"{path}: the TensorRT engine failed to load ({type(e).__name__}: {e}); LV_VJLM_ENC=trt does not fall back "
                           f"to the eager encoder") from e


def warmup_window(model, size: int | None = None, device: str = "cuda") -> float:
    """One synthetic window (seeded noise, already normalised) through `model.encode_video`; the output must be finite. -> seconds."""
    import torch
    size = size or IMAGE_SIZE
    _, ft = select_indices(NUM_FRAMES, SPAN_S)
    g = torch.Generator(device=device).manual_seed(0)
    video = torch.randn(3, NUM_FRAMES, size, size, device=device, generator=g)
    t0 = time.perf_counter()
    ev = model.encode_video(video, ft)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    if isinstance(ev, torch.Tensor) and not bool(torch.isfinite(ev).all()):
        raise RuntimeError("the warm-up window gave non-finite evidence")
    return sec


def free_hf_encoder(model, log=print, allocated=None) -> dict:
    """T143: with the encoder on TensorRT the eager weights are not needed: every parameter and buffer of `model.vision_encoder` is
    replaced by an empty tensor (same dtype and device; the bridge and the embedding table stay). Prints the memory freed.
    -> {"param_mib", "allocated_before_mib", "allocated_after_mib"} (allocated: torch's counter, None without CUDA)."""
    import gc

    import torch
    if allocated is None:
        def allocated():
            return torch.cuda.memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None
    enc = model.vision_encoder
    before = allocated()
    n_bytes = 0
    for t in [*enc.parameters(), *enc.buffers()]:
        n_bytes += t.numel() * t.element_size()
        t.data = torch.empty(0, dtype=t.dtype, device=t.device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    after = allocated()
    out = {"param_mib": n_bytes / 2 ** 20, "allocated_before_mib": before, "allocated_after_mib": after}
    seen = "n/a" if before is None else f"{before - after:.0f} MiB (allocated {before:.0f} -> {after:.0f} MiB)"
    log(f"[confirmer] eager encoder freed: {n_bytes / 2 ** 20:.0f} MiB of weights; torch allocated freed {seen}")
    return out


def start_trt_encoder(model, trt=None, log=print, warmup=warmup_window, free=free_hf_encoder) -> tuple:
    """T143 start-up of LV_VJLM_ENC=trt: load the engine, swap it in, run one warm-up window, then free the eager encoder weights.
    Any failure raises (the swap is undone first). -> (the `TrtEncoder`, {"engine", "warmup_sec", "freed"})."""
    enc, path = load_trt_encoder(model, trt)
    enc.use(True)
    try:
        sec = warmup(model)
    except Exception as e:
        enc.use(False)
        raise RuntimeError(f"{path}: the warm-up window failed on the TensorRT engine ({type(e).__name__}: {e})") from e
    log(f"[confirmer] TensorRT {TRT_PRECISION} encoder {path} loaded; warm-up window {sec:.3f} s")
    return enc, {"engine": str(path), "warmup_sec": sec, "freed": free(model, log)}


# ---- T152: the SAM 3 image encoder on the BF16 TensorRT engine (LV_SAM_ENC=trt) and the GPU frame preparation (LV_SAM_PREP=gpu). The engine
# path, the encoder swap, the FP32 deconvolution wrapper and `gpu_pixel_values` are those of scripts/modal_sam3_trt.py (imported when the
# container starts: no TensorRT import at module load).
SAM_ENCS = ("eager", "trt")
SAM_PREPS = ("cpu", "gpu")
SAM_IMAGE_SIZE = 1008           # = modal_sam3_trt.IMAGE_SIZE: the processor squashes every frame to 1008 x 1008


def sam_enc(value: str | None) -> str:
    """T152: LV_SAM_ENC -> "eager" (unset or empty; the reference arm) or "trt"; anything else is an error."""
    return _choice("LV_SAM_ENC", value, SAM_ENCS, "eager")


def sam_prep(value: str | None) -> str:
    """T152: LV_SAM_PREP -> "cpu" (unset or empty; the processor) or "gpu"; anything else is an error."""
    return _choice("LV_SAM_PREP", value, SAM_PREPS, "cpu")


SAM_ENC = sam_enc(os.environ.get("LV_SAM_ENC"))        # read at deploy; baked into the container env below
SAM_PREP = sam_prep(os.environ.get("LV_SAM_PREP"))


def check_sam_trt(enc: str, sam_on: bool) -> None:
    """T152: the engine is loaded by `Sam3Stepper`, which only the SAM service creates."""
    if enc == "trt" and not sam_on:
        raise ValueError("LV_SAM_ENC=trt needs LV_SAM=1")


def _sam3trt():
    """scripts/modal_sam3_trt.py as a module: next to this file locally, in /repo/scripts inside the container."""
    for d in (str(pathlib.Path(__file__).resolve().parent), f"{CODE}/scripts"):
        if pathlib.Path(d, "modal_sam3_trt.py").is_file() and d not in sys.path:
            sys.path.insert(0, d)
    import modal_sam3_trt
    return modal_sam3_trt


def cpu_pixels(stepper, img) -> tuple:
    """LV_SAM_PREP=cpu (the reference): the processor's resize and normalisation. -> (pixels [3, h, w], original size [h, w])."""
    inputs = stepper.processor(images=img, device=stepper.dev, return_tensors="pt")
    return inputs.pixel_values[0], inputs.original_sizes[0]


def sam_prep_function(prep: str, sam=None):
    """The frame preparation of `Sam3Stepper`: (stepper, PIL image) -> (pixels, original size). "cpu": `cpu_pixels`. "gpu": decode as before,
    resize and normalise on the GPU with `modal_sam3_trt.gpu_pixel_values` (parameters from the processor: `stepper.params`)."""
    if prep == "cpu":
        return cpu_pixels
    if prep == "gpu":
        sam = sam or _sam3trt()

        def gpu_pixels(stepper, img) -> tuple:
            import numpy as np
            import torch
            w, h = img.size
            return sam.gpu_pixel_values(np.asarray(img), stepper.params), torch.tensor([h, w])
        return gpu_pixels
    raise ValueError(f"prep {prep!r}: must be one of {SAM_PREPS}")


def sam_engine_path(sam=None, gpu: str | None = None) -> pathlib.Path:
    """The engine file of TRT_PRECISION (T296: FP8 by default) on the Volume for the running deployment's GPU (T158: `<ENGINE_DIR>/<tag>/`,
    A10 also the flat folder); a missing file is an error (no eager fallback)."""
    sam, gpu = sam or _sam3trt(), gpu or GPU_NAME
    path = engine_location(sam.ENGINE_DIR, sam.engine_file(TRT_PRECISION), gpu)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the SAM 3 {TRT_PRECISION} TensorRT engine is missing; run modal_sam3_trt.py::build_main "
                                f"--precision {TRT_PRECISION} with LV_TRT_GPU={gpu} first (LV_SAM_ENC=trt does not fall back to the eager "
                                f"encoder; LV_TRT_PRECISION=bf16 is the opt-out)")
    return path


def warmup_sam_frame(model, size: int = SAM_IMAGE_SIZE, device: str = "cuda") -> float:
    """One synthetic frame (seeded noise, already normalised) through `model.vision_encoder`; the four feature maps must be finite. -> seconds."""
    import torch
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(1, 3, size, size, device=device, generator=g).to(torch.bfloat16)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.vision_encoder(x, return_dict=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    if not all(bool(torch.isfinite(t).all()) for t in out.fpn_hidden_states):
        raise RuntimeError("the warm-up frame gave non-finite feature maps")
    return sec


def start_sam_trt(model, sam=None, log=print, warmup=warmup_sam_frame, free=free_hf_encoder) -> tuple:
    """T152 start-up of LV_SAM_ENC=trt: check the engine file, wrap the neck's transposed convolutions in FP32 (as the engine was built), load
    the engine, swap it in, run one warm-up frame, then free the eager encoder weights. Any failure raises (the swap is undone first).
    -> (the `EncoderSwap`, {"engine", "warmup_sec", "freed"})."""
    sam = sam or _sam3trt()
    path = sam_engine_path(sam)
    check_engine_gpu(path, sam.ENGINE_DIR, GPU_NAME, *running_gpu())
    try:
        wrapped = sam.fp32_transposed_convs(model.vision_encoder.neck)
        swap = sam.EncoderSwap(model, sam._load_trt(str(path)))
    except Exception as e:
        raise RuntimeError(f"{path}: the TensorRT engine failed to load ({type(e).__name__}: {e}); LV_SAM_ENC=trt does not fall back "
                           f"to the eager encoder") from e
    swap.use(True)
    try:
        sec = warmup(model)
    except Exception as e:
        swap.use(False)
        raise RuntimeError(f"{path}: the warm-up frame failed on the TensorRT engine ({type(e).__name__}: {e})") from e
    log(f"[confirmer] SAM 3 TensorRT {TRT_PRECISION} encoder {path} loaded (FP32 transposed convolutions {wrapped}); warm-up frame {sec:.3f} s")
    return swap, {"engine": str(path), "warmup_sec": sec, "freed": free(model, log)}


class EncoderTimer:
    """Seconds spent inside `model.vision_encoder` (eager or TensorRT: hooks on the module, device synchronised on both sides) since the
    last `reset`; `encode_video` minus this is the bridge."""

    def __init__(self, model, sync) -> None:
        self.sync, self.total_s, self._t = sync, 0.0, 0.0
        enc = model.vision_encoder
        enc.register_forward_pre_hook(self._pre)
        enc.register_forward_hook(self._post)

    def reset(self) -> None:
        self.total_s = 0.0

    def _pre(self, module, args) -> None:
        self.sync()
        self._t = time.perf_counter()

    def _post(self, module, args, out) -> None:
        self.sync()
        self.total_s += time.perf_counter() - self._t


def _smi(field: str) -> int | None:
    """Device-wide `nvidia-smi --query-gpu=<field>` of the first GPU in MiB, or None."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def gpu_used_mib() -> int | None:
    return _smi("memory.used")


def gpu_free_mib() -> int | None:
    return _smi("memory.free")


def percentile(xs: list, q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of a non-empty list."""
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class GpuPeak:
    """Highest device-wide `memory.used` seen by a sampling thread (the vLLM engine runs in its own process: torch's own counters miss it)."""

    def __init__(self, read=gpu_used_mib, period_s: float = 0.25) -> None:
        self.read, self.period_s, self.peak = read, period_s, 0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, name="gpu-peak", daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period_s)

    def sample(self) -> None:
        v = self.read()
        if v is not None:
            self.peak = max(self.peak, v)

    def start(self) -> "GpuPeak":
        self.sample()
        self._thr.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thr.join(5)
        self.sample()
        return self.peak


SELFTEST_GROWTH_GIB = 0.5      # T154: the largest growth, first session to last, of device memory and of torch allocated memory


def container_id() -> str:
    """T154: hostname + start time of this process; two calls that ran in the same container report the same id."""
    import socket
    try:
        start = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]      # starttime, in clock ticks since boot
    except (OSError, IndexError):
        start = "?"
    return f"{socket.gethostname()}:{start}"


def selftest_chunks(n: int, chunk: int) -> list:
    """T154: [(start, count)] covering sessions 0..n-1 in calls of at most `chunk` sessions."""
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    return [(s, min(chunk, n - s)) for s in range(0, max(n, 0), chunk)]


def selftest_people(k: int = 4, size: tuple = (640, 360), n_rows: int = 48) -> dict:
    """T154: `k` person tracks {"P1": [[t, x0, y0, x1, y1], ...]} spread across the frame, one column each, 4 rows per second."""
    w, h = size
    col = w // k
    return {f"P{j + 1}": [[r * 0.25, j * col + 10, 60, (j + 1) * col - 10, h - 60] for r in range(n_rows)] for j in range(k)}


def selftest_verdict(rows: list, ids: list, errors: list | None = None, limit_gib: float = SELFTEST_GROWTH_GIB) -> dict:
    """T154: the summary of a long-session check. `rows` are per-session dicts with "allocated_gib" and "device_gib" (None when
    nvidia-smi was unavailable), `ids` the container id of each call. ok = one container id, no call raised, and the growth from
    session 1 to the last session at most `limit_gib` for torch allocated memory and for device memory (a missing device reading fails)."""
    errors = list(errors or [])
    out = {"sessions": len(rows), "container_ids": sorted(set(ids)), "same_container": len(set(ids)) <= 1, "errors": errors}
    alloc = [r["allocated_gib"] for r in rows]
    dev = [r.get("device_gib") for r in rows]
    out["allocated_growth_gib"] = round(alloc[-1] - alloc[0], 3) if alloc else None
    dev_ok = bool(dev) and all(d is not None for d in dev)
    out["device_first_gib"] = dev[0] if dev_ok else None
    out["device_last_gib"] = dev[-1] if dev_ok else None
    out["device_max_gib"] = max(dev) if dev_ok else None
    out["device_growth_gib"] = round(dev[-1] - dev[0], 3) if dev_ok else None
    out["ok"] = bool(rows and dev_ok and not errors and out["same_container"]
                     and out["allocated_growth_gib"] <= limit_gib and out["device_growth_gib"] <= limit_gib)
    return out


def model_steps(mode: str, load_engine, load_vjlm, load_sam=None, vjlm: str = "hf", load_vjlm_engine=None, enc: str = "eager",
                load_trt=None) -> list:
    """T134: the load order [(name, loader)]. With "bac_vllm" the engine is first: vLLM takes `gpu_memory_utilization` of the device from
    what is free when it starts, and it starts its own process before this one has a CUDA context; then V-JEPA-LM, then SAM 3.
    T141: with `vjlm` "vllm" the V-JEPA-LM engine ("vjlm_vllm") is the second engine, still before this process has a CUDA context."""
    steps = [("bac_vllm", load_engine)] if mode == "bac_vllm" else []
    if vjlm == "vllm":
        if load_vjlm_engine is None:
            raise ValueError("vjlm 'vllm' needs load_vjlm_engine")
        steps.append(("vjlm_vllm", load_vjlm_engine))
    steps.append(("vjlm", load_vjlm))
    if enc == "trt":            # T143: the engine needs the loaded model (its encoder is swapped, then freed)
        if load_trt is None:
            raise ValueError("enc 'trt' needs load_trt")
        steps.append(("trt_encoder", load_trt))
    if load_sam is not None:
        steps.append(("sam3", load_sam))
    return steps


SERVER_ARM_SWITCHES = ("LV_C47_SAM_NO_LOCK", "LV_C49_SEP_WAIT_S")      # T252: read by confirm.FocusKeeper (secondlook.watch.held)
STACK_TOGETHER = ("bac_vllm", "vjlm_vllm")      # T252: the two vLLM engines of the stack, started beside each other with LV_STACK_PARALLEL=1


def stack_together(env=None) -> tuple:
    """T252 (T245's open item, C-69): `LV_STACK_PARALLEL` ("0" default, "1"): BAC-4B and V-JEPA-LM's vLLM engines start in two threads
    at once. Only together with `LV_PARALLEL_START=1`, whose fixed KV sizes (modal_live.fixed_kv_cache) stop each engine from taking the
    other's memory as its own; alone it is refused (the free-memory sizing is what made a parallel start fail on the cloud)."""
    e = os.environ if env is None else env
    v = e.get("LV_STACK_PARALLEL") or "0"
    if v not in ("0", "1"):
        raise ValueError(f"LV_STACK_PARALLEL {v!r}: must be 0 or 1")
    if v == "1" and (e.get("LV_PARALLEL_START") or "0") != "1":
        raise ValueError("LV_STACK_PARALLEL=1 needs LV_PARALLEL_START=1 (fixed KV cache sizes)")
    return STACK_TOGETHER if v == "1" else ()


def load_models(steps: list, free_mib=gpu_free_mib, log=print, together: tuple = ()) -> dict:
    """Runs the loaders in order and prints the free device memory (nvidia-smi) before the first and after each. -> {name: result}.
    T252: the steps named in `together` (when two or more of them are in `steps`) run first, at once, each in its own thread; the
    first error of any of them is raised after both ended. The others follow in order."""
    def line(what: str) -> None:
        free = free_mib()
        log(f"[confirmer] free GPU memory {what}: {'n/a' if free is None else f'{free} MiB'}")
    out: dict = {}
    line("before any load")
    group = [(n, fn) for n, fn in steps if n in together]
    if len(group) > 1:
        errors: list = []
        secs: dict = {}

        def run(name, fn):
            t0 = time.perf_counter()
            try:
                out[name] = fn()
            except BaseException as e:  # noqa: BLE001 - raised below, after the other thread ended
                errors.append(e)
            secs[name] = round(time.perf_counter() - t0, 1)
        threads = [threading.Thread(target=run, args=g, name=f"load-{g[0]}", daemon=True) for g in group]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        log(f"[confirmer] started together in {time.perf_counter() - t0:.1f} s: "
            + ", ".join(f"{n} {secs.get(n)} s" for n, _ in group))
        line("after " + " + ".join(n for n, _ in group))
    for name, fn in steps:
        if name in out:
            continue
        out[name] = fn()
        line(f"after {name}")
    return out


PATHS = ("mp4", "direct")
PREFILLS = ("separate", "shared")
DEFAULT_PREFILL = "shared"          # T72 (M57: same answers as separate, 0.26 s faster on T4)
OPTIONS = ["yes", "no"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)       # = processing_jepa_llm.IMAGENET_MEAN / STD (revision 46acea21)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_FRAMES = 32
IMAGE_SIZE = 384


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


_PREP_SPLIT = threading.local()       # T163: seconds `preprocess_frames` took in the last prepare of this thread (`resize_sec`)


def _time_resize(fn):
    """T163: `preprocess_frames` (the resize, crop and normalisation) leaves its seconds in `_PREP_SPLIT.resize_sec`; the function above
    stays the copy `modal_vjepa_trt.py` is checked against (tests/unit/test_modal_vjepa_trt.py), so the timing is added by rebinding."""
    def wrapped(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _PREP_SPLIT.resize_sec = time.perf_counter() - t0
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


preprocess_frames = _time_resize(preprocess_frames)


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


def _timed(vp, fn):
    t = time.perf_counter()
    r = fn()
    vp.sync("cuda")
    return r, time.perf_counter() - t


def add_prompts(scorer, model, ent: dict, questions) -> None:
    """Alert path item 6: the V-JEPA-LM prompt embeddings of `questions` on the entry's evidence, into `ent["prompts"]`
    ({question: (prompt, length)}); run by the pre-encoder in its lock hold (`WindowEvidence.extend`). Nothing without questions."""
    if scorer is None or not questions:
        return
    qs = list(dict.fromkeys(questions))
    out, lens = scorer.vv.vllm_prompts(model, sys.modules[type(model).__module__], ent["ev"], qs)
    ent["prompts"] = {q: (o, n) for q, o, n in zip(qs, out, lens, strict=True)}


def extend_prompts(gate, scorer, model, ent: dict, questions) -> None:
    """`add_prompts` in the pre-encoder's hold. Alert path item 8: with per-engine locks the V-JEPA-LM's lock is taken around it too
    (nested inside the encoder's; no caller takes them the other way round), so the LM side still runs one call at a time."""
    if scorer is None or not questions:
        return
    from secondlook.watch import confirm as C
    with C.engine_hold(gate, "vjepa_lm"):
        add_prompts(scorer, model, ent, questions)


def _score(vp, model, ev, questions: list, prefill: str, scorer=None, prompts: dict | None = None) -> tuple[list, float, int]:
    """-> (raw [yes, no] scores per question, seconds, count of questions whose scores were not finite).
    T141: with `scorer` (a VjlmVllmScorer) all questions go to the vLLM engine in one call, whatever `prefill` says. Alert path item 6:
    `prompts` = the cached entry's prompt embeddings (`add_prompts`)."""
    if scorer is not None and prompts:
        sc, sec = _timed(vp, lambda: scorer.scores(model, ev, questions, prompts))
    elif scorer is not None:
        sc, sec = _timed(vp, lambda: scorer.scores(model, ev, questions))
    elif prefill == "shared":
        sc, sec = _timed(vp, lambda: shared_scores(model, ev, questions))
    else:
        sc, sec = _timed(vp, lambda: [model.choose(None, q, list(OPTIONS), evidence=ev)[1] for q in questions])
    bad = 0
    for i, s in enumerate(sc):
        if not vp.finite_scores(s):         # fp16 can overflow: count it, score the question as uninformative
            bad += 1
            sc[i] = [0.0] * len(OPTIONS)
    return [[float(x) for x in s] for s in sc], sec, bad


def decode_before_lock(prep: str, jpegs: list, times: list):
    """T215 (B-A10): the CPU half of the GPU-resize preparation (`modal_vjepa_trt.cpu_decode_frames`), run BEFORE the model lock is taken:
    -> (raw uint8 [T, 3, H, W], frame times, source indices, seconds), or None for any other `prep` (their decode stays inside `_evidence`).
    `_evidence(..., decoded=...)` then does only the resize and normalise on the GPU: the same functions as `cpu_decode_gpu_resize`, so
    the video is the same."""
    if prep != "gpu_resize":
        return None
    t0 = time.perf_counter()
    raw, ftimes, idx = _trt().cpu_decode_frames(jpegs, times)
    return raw, ftimes, idx, time.perf_counter() - t0


def _evidence(vp, model, kind: str, jpegs: list, times: list, fps: float, prep: str = "cpu", decoded=None) -> tuple:
    """-> (encoded clip, stage timings). kind "mp4": mp4 in a temp dir, the model's own loader; "direct": no file.
    T143: `prep` "gpu_resize" replaces both by the JPEG decode on the CPU and the resize and normalise on the GPU (`kind` is not used then).
    The timings carry `prep_sec` (everything before the encoder), `encoder_sec` (inside `model.vision_encoder`, when the model has an
    `EncoderTimer` as `_lv_enc_timer`), `bridge_sec` (the rest of `encode_video`) and `encode_sec` (encoder + bridge)."""
    st: dict = {}
    _PREP_SPLIT.resize_sec = None
    if prep == "gpu_resize" and decoded is not None:     # T215 (B-A10): decoded before the lock was taken; only the GPU resize is left
        (video, ft, _), resize_s = _timed(vp, lambda: (_trt().resize_on_gpu(decoded[0], IMAGE_SIZE, "cuda"), decoded[1], decoded[2]))
        st["decode_sec"] = decoded[3] + resize_s          # the same quantity as the one-call path: decode + resize
    elif prep == "gpu_resize":
        (video, ft, _), st["decode_sec"] = _timed(vp, lambda: prep_function(prep)(jpegs, times))
    elif kind == "direct":
        (video, ft, _), st["decode_sec"] = _timed(vp, lambda: direct_frames(jpegs, times))
    else:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "clip.mp4")
            _, st["mp4_sec"] = _timed(vp, lambda: write_mp4(list(jpegs), path, fps))
            (video, ft), st["load_sec"] = _timed(
                vp, lambda: model.load_video(path, start_sec=0.0, end_sec=len(jpegs) / fps))
    st["prep_sec"] = sum(st.get(k) or 0.0 for k in ("decode_sec", "mp4_sec", "load_sec"))
    rs = getattr(_PREP_SPLIT, "resize_sec", None)
    if rs is not None and kind == "direct" and prep == "cpu":        # T163: decode and resize apart (decode_sec was both)
        st["resize_sec"], st["decode_sec"] = rs, max(st["decode_sec"] - rs, 0.0)
    timer = getattr(model, "_lv_enc_timer", None)
    if timer is not None:
        timer.reset()
    ev, st["encode_sec"] = _timed(vp, lambda: model.encode_video(video, ft))
    if timer is not None:
        st["encoder_sec"] = timer.total_s
        st["bridge_sec"] = max(st["encode_sec"] - timer.total_s, 0.0)
    return ev, st


def encode_window(vp, model, jpegs: list, times: list, prep: str = "cpu", decoded=None) -> dict:
    """T73: the visual evidence of one window, computed exactly as a fresh `confirm` does (mp4 file, the model's own loader
    and encoder; T143: with `prep` "gpu_resize" the GPU resize instead; T215: `decoded` = `decode_before_lock`). The caller holds the
    model lock. -> the cache entry."""
    span = max(float(times[-1]) - float(times[0]), 1e-3) if len(times) > 1 else SPAN_S
    ev, st = _evidence(vp, model, "direct", jpegs, times, len(jpegs) / span, prep, *(() if decoded is None else (decoded,)))
    return {"ev": ev, "n": len(jpegs), "span": span, "stages": st, "times": [float(t) for t in times]}


def model_frames(path: str, prep: str, n: int, span: float, times=None):
    """T321: (source indices, frame times) the model was given, for the reply: `slot_frames` on the frames' own times on the in-memory
    paths (path "direct", prep "gpu_resize"); the mp4 reference path writes a constant-rate file, so there the model's own loader reads
    the uniform times of `select_indices`."""
    if times is not None and (prep == "gpu_resize" or path == "direct"):
        return slot_frames(times)
    return select_indices(n, span)


def _diffs(runs: dict) -> dict:
    """Largest |score difference| between pairs of combinations (shared against separate, direct against mp4)."""
    def d(a, b):
        return max(abs(x - y) for sa, sb in zip(runs[a]["scores"], runs[b]["scores"], strict=True)
                   for x, y in zip(sa, sb, strict=True))
    return {"shared_vs_separate_mp4": d(("mp4", "shared"), ("mp4", "separate")),
            "shared_vs_separate_direct": d(("direct", "shared"), ("direct", "separate")),
            "direct_vs_mp4_separate": d(("direct", "separate"), ("mp4", "separate"))}


_FREE_LOCK = threading.Lock()


def free_gpu_cache() -> None:
    """T121: after a session's state is dropped: collect the Python garbage that still references GPU tensors, then return the
    cached blocks to the driver. Called from the close handler, never under the model gate. T222: it takes hundreds of ms and holds the GIL
    in `gc.collect()`; a call that finds another one running returns at once (that one collects what this caller dropped, or the next does)."""
    if not _FREE_LOCK.acquire(blocking=False):
        return
    try:
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    finally:
        _FREE_LOCK.release()


CLAMP_MIN_S = 1.0      # T113: least seconds of ring frames inside a request for its start to be clamped to the oldest frame


def select_clamped(rings, session, window, min_s: float = CLAMP_MIN_S):
    """T113: `rings.select`, but a window that starts before the oldest ring frame is clamped to it when at least `min_s`
    seconds of frames lie inside the request; a window entirely (or almost) outside the ring stays a ring_miss."""
    sel = rings.select(session, window)
    if not isinstance(sel, dict) or sel.get("error") != "ring_miss" or not sel.get("have"):
        return sel
    first, last = sel["have"]
    t0, t1 = float(window[0]), float(window[1])
    if t0 < first and min(t1, last) - first >= min_s:
        return rings.select(session, (first, t1))
    return sel


def frame_hash(jpegs) -> str | None:
    """T215 (B-A14): a short hash of the frames a confirm scored (the first 12 hex digits of the SHA-1 over their bytes); None without frames."""
    import hashlib
    if not jpegs:
        return None
    h = hashlib.sha1(usedforsecurity=False)
    for j in jpegs:
        h.update(bytes(j))
    return h.hexdigest()[:12]


def log_confirm_input(session, times, jpegs, window, evidence: str) -> None:
    """T215 (B-A14): one line per confirm with the window span and the frame hash. Two confirms of different windows that print the same
    hash (and the same p_x) scored the same pictures. The evidence cache is keyed (session, t0, t1) (`confirm.window_key`), so a different
    window can never be served the evidence of another."""
    span = (None if not times else (round(float(times[0]), 3), round(float(times[-1]), 3)))
    print(f"[confirmer] confirm window {window if window is not None else span} frames {len(jpegs) if jpegs else 0} "
          f"hash {frame_hash(jpegs)} evidence {evidence} session {str(session)[:8]}", flush=True)


def confirm_clip(vp, model, lease, model_lock, jpegs: list | None, times: list | None, questions: list, session=None,
                 path: str = "mp4", prefill: str = "separate", compare: bool = False, window=None,
                 rings=None, evcache=None, scorer=None, prep: str = "cpu") -> dict:
    """The body of `Confirmer.confirm`. Everything that touches the model or the scorer runs under `model_lock`
    (`@modal.concurrent` lets calls overlap; the lease renewal and the input checks stay outside the lock).
    `path` "mp4" (frames -> mp4 -> the model's loader, the reference) or "direct" (decode and preprocess in memory);
    `prefill` "separate" (the model's `choose` per question) or "shared" (one prefill of the common prefix).
    `compare=True` also runs all four combinations and returns scores and stage times of each under "compare".
    T72: with `jpegs` None, the frames come from the session's ring (`rings.select(session, window)`, the client's
    `pick_frames` rule); a window the ring does not cover returns {"error": "ring_miss", ...} before any model work.
    T73: with `evcache` (a WindowEvidence), a window announced earlier is scored from its cached evidence (`evidence`
    "cached"), one being encoded right now is waited for ("waited"), anything else is encoded as before ("fresh").
    T141: with `scorer` (LV_VJLM=vllm) the questions are scored by the vLLM engine, ONE `generate` per scored evidence (the Transformers LM
    is not on the GPU: the reference branch below is not used, `prefill` only names the combination; `compare` scores each path once and
    reports it under both prefills). The reply fields are the same.
    T143: with `prep` "gpu_resize" a fresh clip is always prepared by the GPU resize (never the model's own loader; the reference branch is
    not used) and the reply adds `prep_sec`, `encoder_sec`, `bridge_sec`."""
    if path not in PATHS or prefill not in PREFILLS:
        raise ValueError(f"path must be one of {PATHS} and prefill one of {PREFILLS}")
    if prep not in VJLM_PREPS:
        raise ValueError(f"prep must be one of {VJLM_PREPS}")
    lease.renew(session)
    t0 = time.perf_counter()
    from_ring = jpegs is None
    cached, evidence, wait_sec = None, "fresh", None
    if from_ring:
        if window is None or rings is None:
            raise ValueError("without jpegs a window and the rings are needed")
        if evcache is not None and path == "mp4" and not compare:
            from secondlook.watch import confirm as C
            tw = time.perf_counter()
            hit = C.lookup_reserved(evcache, model_lock, session, window)    # alert path item 1: queued before the evidence wait
            if hit is not None:
                evidence, cached = hit
                wait_sec = time.perf_counter() - tw
        if cached is None:
            sel = select_clamped(rings, session, window)
            if isinstance(sel, dict):
                return sel
            jpegs, times = sel
    if cached is not None:
        n, span = cached["n"], cached["span"]
    else:
        if not jpegs or len(jpegs) != len(times):
            raise ValueError("jpegs and times must be non-empty and of equal length")
        n = len(jpegs)
        span = max(float(times[-1]) - float(times[0]), 1e-3) if len(times) > 1 else SPAN_S
    fps = n / span
    decoded = None
    if cached is None and not compare and (path == "direct" or prep == "gpu_resize"):
        decoded = decode_before_lock(prep, jpegs, times)        # T215 (B-A10): CPU work first, the lock only for the GPU
    reference = (cached is None and path == "mp4" and prefill == "separate" and not compare and scorer is None
                 and prep == "cpu")    # the reference path, unchanged (T67)
    # alert path item 8 (LV_ENGINE_LOCKS=1): the encoder's lock around the encode and the V-JEPA-LM's around the scoring, one after the
    # other (never both), instead of the one gate around everything; the same calls in the same order, so the same numbers
    split = bool(getattr(model_lock, "split", False)) and not reference and not compare
    eng_waits: list = []

    @contextlib.contextmanager
    def engine(name: str):
        if not split:
            yield
            return
        from secondlook.watch import confirm as C
        tw = time.perf_counter()
        with C.engine_hold(model_lock, name):
            eng_waits.append(time.perf_counter() - tw)
            yield
    tg = time.perf_counter()
    with contextlib.nullcontext() if split else model_lock:
        gate_wait = time.perf_counter() - tg          # T84: queueing for the model (a SAM step or another confirm)
        if reference:
            tm = _TimedModel(model)
            sc = vp.VjlmScorer(tm, sync=lambda: vp.sync("cuda"))     # fresh: one clip, one cache
            # per-engine locks: this path runs the encoder and the LM in one call: both locks (in ENGINES order, as extend_prompts)
            with engine("vjepa_enc"), engine("vjepa_lm"), tempfile.TemporaryDirectory() as d:
                mp4 = os.path.join(d, "clip.mp4")
                t1 = time.perf_counter()
                write_mp4(list(jpegs), mp4, fps)
                mp4_sec = time.perf_counter() - t1
                p_yes = [float(sc.yes_no(mp4, 0.0, n / fps, q)[0]) for q in questions]
            total = time.perf_counter() - t0
            enc = sum(sc.encode_s)
            score = max(sum(sc.first_s) + sum(sc.later_s) - tm.load_s - enc, 0.0)   # choose() on the cached encoding
            out = {"p_yes": p_yes, "sec": total, "server_sec": total, "mp4_sec": mp4_sec, "load_sec": tm.load_s,
                   "decode_sec": None, "encode_sec": sc.encode_s[-1] if sc.encode_s else None, "score_sec": score,
                   "nonfinite_scores": sc.nonfinite_scores}
        else:
            kinds = list(PATHS) if compare else [path]
            prefills = list(PREFILLS) if compare else [prefill]
            runs: dict = {}
            bad_total = 0
            for kind in kinds:
                if cached is not None:
                    ev, st = cached["ev"], {}
                else:
                    with engine("vjepa_enc"):
                        ev, st = _evidence(vp, model, kind, jpegs, times, fps, prep, decoded)
                done = None                         # vLLM: this evidence is scored once, the result serves every prefill name
                for pf in prefills:
                    if done is None:
                        with engine("vjepa_lm"):
                            scores, sec, bad = _score(vp, model, ev, questions, pf, scorer,
                                                      cached.get("prompts") if cached is not None and PROMPT_CACHE else None)
                        bad_total += bad
                        done = (scores, sec) if scorer is not None else None
                    else:
                        scores, sec = done
                    runs[(kind, pf)] = {**st, "score_sec": sec, "scores": scores,
                                        "p_yes": [float(vp.softmax_scores(s)[0]) for s in scores]}
            main = runs[(path, prefill)]
            total = time.perf_counter() - t0
            out = {"p_yes": main["p_yes"], "scores": main["scores"], "sec": total, "server_sec": total,
                   "mp4_sec": main.get("mp4_sec"), "load_sec": main.get("load_sec"),
                   "decode_sec": main.get("decode_sec"), "resize_sec": main.get("resize_sec"), "encode_sec": main.get("encode_sec"),
                   "prep_sec": main.get("prep_sec"), "encoder_sec": main.get("encoder_sec"), "bridge_sec": main.get("bridge_sec"),
                   "score_sec": main["score_sec"], "nonfinite_scores": bad_total}
            if compare:
                out["compare"] = {f"{k}/{p}": r for (k, p), r in runs.items()} | {"max_abs_diff": _diffs(runs)}
        idx, ft = model_frames(path, prep, n, span, cached.get("times") if cached is not None else times)
        if split:
            gate_wait = sum(eng_waits)                # item 8: the waits for the encoder's and the LM's locks
        out |= {"gate_wait_s": gate_wait, "evidence": evidence, "evidence_wait_sec": wait_sec,
                "preencode": None if evcache is None else evcache.stats(),
                "path": path, "prefill": prefill, "frames": n, "from_ring": from_ring, "selected_index": [int(i) for i in idx],
                "frame_times": [float(x) for x in ft], "server_region": os.environ.get("MODAL_REGION") or None,
                "compute_region_requested": os.environ.get("LV_COMPUTE_REGION") or None}
        stage_report(out)             # T163: decode, resize, encoder, lm_score, sam_step, person_check seconds
    if from_ring and evcache is not None and hasattr(evcache, "note_questions"):
        evcache.note_questions(session, questions)      # alert path item 6: the next windows' prompts are built while they are encoded
    log_confirm_input(session, times, jpegs, window, evidence)      # T215 (B-A14); alert path item 1: after the scoring, not before the lock
    lease.renew(session)
    return out


def max_score_diff(a: dict, b: dict) -> float:
    """Largest |difference| between the raw scores of two confirm answers."""
    return max(abs(x - y) for sa, sb in zip(a["scores"], b["scores"], strict=True) for x, y in zip(sa, sb, strict=True))


def preencode_parity(c, jpegs: list, times: list, qs: list, wait_s: float = 5.0, tol: float = 1e-3) -> dict:
    """T73 selftest: push the clip to a ring, announce its window, then confirm it by window twice: once with the cache
    (evidence "cached" or "waited") and once with `preencode=False` (fresh). The two must agree within `tol`."""
    session = f"selftest-{int(time.time())}"
    window = [float(times[0]), float(times[-1])]
    c.push.remote(session, list(zip(times, jpegs, strict=True)), announce=window)
    time.sleep(wait_s)                      # the worker encodes it meanwhile; a confirm that comes first would just encode it itself
    cached = c.confirm.remote(None, None, qs, session, "mp4", "shared", False, window, True)
    fresh = c.confirm.remote(None, None, qs, session, "mp4", "shared", False, window, False)
    d = max_score_diff(cached, fresh)
    return {"cached_evidence": cached["evidence"], "fresh_evidence": fresh["evidence"], "max_abs_diff": d,
            "ok": cached["evidence"] in ("cached", "waited") and fresh["evidence"] == "fresh" and d <= tol,
            "encode_sec_fresh": fresh.get("encode_sec"), "cached_sec": cached.get("sec"), "fresh_sec": fresh.get("sec"),
            "preencode": cached.get("preencode")}


def nquestion_parity(c, jpegs: list, times: list, qs: list, tol: float = 1e-2) -> dict:
    """T76 selftest: all `qs` (N >= 3) in ONE shared-prefill call against one call per question; raw scores must agree
    within `tol`."""
    together = c.confirm.remote(jpegs, times, qs, None, "mp4", "shared", False)
    alone = [c.confirm.remote(jpegs, times, [q], None, "mp4", "shared", False) for q in qs]
    d = max(abs(x - y) for i, a in enumerate(alone) for x, y in zip(together["scores"][i], a["scores"][0], strict=True))
    return {"n_questions": len(qs), "max_abs_diff": d, "ok": d <= tol, "together_sec": together.get("sec"),
            "alone_sec": [a.get("sec") for a in alone]}


class ConfirmStack:
    """T171: the confirm stack of the service (V-JEPA-LM, BAC-4B, SAM 3, the rings, the pre-encoder, the sessions), loaded and warmed in
    the constructor from the module settings (LV_ATTRIB, LV_VJLM, LV_VJLM_ENC, LV_SAM, ...). `Confirmer.load` and the in-process path of
    `scripts/modal_live.py` (LV_LIVE_CONFIRM=inproc) call this one loader. `reload` / `commit` are the Volume calls of the container
    (the HF cache and the compile caches), `lower_floor` is the lease's callback (T68; a no-op without a deployed confirm app) and
    `gate` the GPU lock (a `ModelGate`; default a new one). With `start_lease` False the lease thread does not run. `max_sessions` (None:
    the defaults, LV_MAX_SESSIONS for the manager) sizes the rings and the session manager, `confirm.session_limit(N)` for N cameras."""

    def __init__(self, reload, commit, lower_floor, gate=None, gpu_name: str = GPU_NAME, log=None,
                 start_lease: bool = True, max_sessions: int | None = None) -> None:
        log = log or (lambda line: print(line, flush=True))
        from secondlook.eval import vlmprobe as vp
        from secondlook.watch import confirm as C
        from secondlook.watch.confirm import LEASE_S, LeaseGuard, ModelGate, SessionRings, WindowEvidence
        self.reload, self.commit, self.gpu_name, self.say = reload, commit, gpu_name, log
        self.sessions = None
        self.lease = LeaseGuard(lower_floor, lease_s=float(os.environ.get("LV_LEASE_S", LEASE_S)),
                                on_expire=lambda: self.sessions is not None and self.sessions.release_all())   # T121
        self.model_lock = gate if gate is not None else ModelGate()   # the model and the scorer are not thread-safe; heartbeat never takes it
        self.rings = SessionRings() if max_sessions is None else SessionRings(max_sessions=max_sessions)  # T72: pushed frames per session
        if start_lease:
            self.lease.start()          # daemon thread: lowers min_containers to 0 if nobody renews for LEASE_S
        reload()
        self.vp = vp
        self.cache_base = compile_cache_base(gpu_name) if ATTRIB_VLLM or VJLM_VLLM else None     # T163
        self.cache_before = (0, 0)
        if self.cache_base is not None:
            pathlib.Path(self.cache_base).mkdir(parents=True, exist_ok=True)
            self.cache_before = cache_state(self.cache_base)
            log(f"[confirmer] compile cache {self.cache_base}: {self.cache_before[0]} files, {self.cache_before[1]} bytes "
                f"(VLLM_CACHE_ROOT {os.environ.get('VLLM_CACHE_ROOT')})")

        def load_engine():              # T134: the merged BAC-4B checkpoint is read from the Volume
            bac_path = bac_model_path(ATTRIB_QUANT)          # T296: the FP8 copy by default
            if not pathlib.Path(bac_path, "config.json").is_file():
                step = "quantize_fp8" if ATTRIB_QUANT == "fp8_ckpt" else "merge_main"
                raise FileNotFoundError(f"{bac_path}/config.json: run modal_bac_vllm.py::{step} first (LV_ATTRIB_QUANT {ATTRIB_QUANT}; "
                                        f"none = the BF16 folder)")
            return BacVllmAttrib(gpu_util=self.mem_plan["bac"]["util"])

        def load_vjlm_engine():         # T141: the standalone LM checkpoint (extract_main of modal_vjlm_vllm.py) is read from the Volume
            vv = _vv()
            vv.check_checkpoint()
            return make_vjlm_engine(vp, self.mem_plan["vjlm"]["util"], vv)

        # T158: the vLLM memory in GiB -> shares of THIS card; printed before anything loads
        self.mem_plan = memory_plan(card_total_gib() if ATTRIB_VLLM or VJLM_VLLM else 0.0, ATTRIB_VLLM, VJLM_VLLM)
        if ATTRIB_VLLM or VJLM_VLLM:
            log(memory_line(self.mem_plan))

        held: dict = {}

        def load_vjlm():
            # vllm mode: bf16, as the engine's parity run (the embeddings go to a bf16 engine); the LM layers are freed after the load
            # T143 trt mode: bf16 too (the engine is the BF16 build)
            model, sec = vp.load_vjlm(MODEL_ID, "cuda", precision="bf16" if VJLM_VLLM or VJLM_ENC == "trt" else "auto")
            log(f"[confirmer] loaded {MODEL_ID} in {sec:.1f} s, precision {getattr(model, '_lv_precision_used', None)}")
            if VJLM_VLLM:
                free_hf_lm(model)
            held["model"] = model
            return model, sec

        def load_trt():                 # T143: engine from the Volume, one warm-up window, then the eager encoder weights are freed
            self.trt_encoder, info = start_trt_encoder(held["model"], _trt())
            return info

        def load_sam():                 # T84: SAM 3 identity keeper next to V-JEPA-LM (needs an A10: LV_GPU=A10)
            t = time.time()
            stepper = Sam3Stepper()
            log(f"[confirmer] SAM 3 loaded in {time.time() - t:.1f} s, period {SAM_PERIOD} s"
                + ("" if SAM_DET else f" (T238: adaptive, up to {C.SAM_MAX_FPS:g}/s within {C.SAM_DUTY:.0%} of the GPU lock)"))
            return stepper
        self.load_log: list = []        # T143: the free-memory lines of the start-up, for `load_info`

        def note(line: str) -> None:
            self.load_log.append(line)
            log(line)
        loaded = load_models(model_steps(ATTRIB_MODE, load_engine, load_vjlm, load_sam if SAM_ON else None,
                                         VJLM_MODE, load_vjlm_engine, VJLM_ENC, load_trt), log=note,
                             together=stack_together())      # T252: LV_STACK_PARALLEL=1 (with LV_PARALLEL_START=1); off by default
        self.model, self.load_sec = loaded["vjlm"]
        self.enc_timer = EncoderTimer(self.model, lambda: vp.sync("cuda"))      # T143: encoder seconds, for the split of a confirm
        self.model._lv_enc_timer = self.enc_timer
        self.scorer = (VjlmVllmScorer(loaded["vjlm_vllm"], rebuild=load_vjlm_engine)      # T236: a dead engine is built again
                       if VJLM_VLLM else None)      # T141: None = the Transformers LM
        self.evcache = WindowEvidence(self.rings, self.model_lock,
                                      lambda j, t, d=None: encode_window(self.vp, self.model, j, t, VJLM_PREP, d),
                                      prepare=(lambda j, t: decode_before_lock(VJLM_PREP, j, t)) if VJLM_PREP == "gpu_resize" else None,   # T215
                                      extend=((lambda sess, ent: extend_prompts(self.model_lock, self.scorer, self.model, ent,
                                                                                 self.evcache.questions.get(sess)))
                                              if self.scorer is not None and PROMPT_CACHE else None))      # alert path item 6
        self.evcache.start()            # T73: encodes announced windows while the GPU is idle
        self.focus = None
        if SAM_ON:
            self.focus = C.FocusKeeper(self.rings, self.model_lock, loaded["sam3"], period_s=SAM_PERIOD,
                                      busy=self.evcache.busy, max_lag_s=sam_max_lag_s(SAM_DET, C.SAM_MAX_LAG_S),   # T175
                                      on_free=free_gpu_cache,      # T236: a dropped SAM session's memory goes back to the driver
                                      rate=None if SAM_DET else C.SamRate())      # T238: adaptive mask rate (fixed when deterministic)
            sam_selfcheck(self.focus, loaded["sam3"], self.model_lock, log)      # T246 (C-48): flat memory, or the step cap goes on
            from secondlook.watch.engines import REGISTRY
            REGISTRY.add_note("outlines", self.focus.note)      # T246 (C-43): "Outlines paused" in the health strip
            self.focus.start_thread()
        self.sessions = C.SessionManager(self.rings, self.evcache, self.focus, after=free_gpu_cache,
                                         max_sessions=int(os.environ.get("LV_MAX_SESSIONS", C.MAX_SESSIONS)) if max_sessions is None
                                         else max_sessions)   # T121
        commit()                        # a first download is kept for the next container
        self.attrib = None
        if ATTRIB_VLLM:                 # T134: the engine is already loaded (first); the per-person GPU lock (T106) is the same
            self.attrib = C.AttribService(self.rings, self.model_lock, loaded["bac_vllm"], batched=ATTRIB_BATCHED,
                                          gap_crops=ATTRIB_GAP_CROPS)
        elif ATTRIB_ON:                 # T104: BAC-4B loads in the background; `ping` says loading until it is ready
            self.attrib = C.AttribService(self.rings, self.model_lock, batched=ATTRIB_BATCHED, gap_crops=ATTRIB_GAP_CROPS)

            def load_bac():
                bac = BacAttrib()
                commit()                # a first download of BAC-4B is kept for the next container
                return bac
            self.attrib.load(load_bac)
        self.warmup = self._warm_up()

    def _warm_up(self) -> dict:
        """T163: before the service is ready: one real-shaped confirm (8-frame window, prep, encoder, LM scoring) and, with the vLLM
        engine, one per-person check for 1 and 4 people, so the kernels compile now and not in the first request. The compile caches
        on the Volume are committed when the start wrote new entries. The stage samples of the warm-up are dropped."""
        jpegs, times = synthetic_window(N_FRAMES, (640, 360), WINDOW_S - 0.5)
        qs = [self.vp.prompt_yesno(self.vp.phrase(n)) for n in ("Opening a door", "Closing a door")]
        tracks = selftest_people(max(WARMUP_PEOPLE))

        def confirm() -> None:
            confirm_clip(self.vp, self.model, self.lease, self.model_lock, jpegs, times, qs, None, "mp4", DEFAULT_PREFILL, False,
                         None, self.rings, None, self.scorer, VJLM_PREP)

        def check(k: int) -> None:
            with self.model_lock:
                self.attrib.score(jpegs, times, dict(list(tracks.items())[:k]), [640, 360], "is moving")
        t0 = time.perf_counter()
        res = warm_up(confirm, check if ATTRIB_VLLM and self.attrib is not None else None, WARMUP_PEOPLE)
        try:
            res["label_ids"] = warm_label_ids(self._label_engines())
        except Exception as e:  # noqa: BLE001 - a failed warm-up must not stop the service
            res["label_ids"] = {"sec": {}, "errors": [f"engines: {type(e).__name__}: {e}"]}
            self.say(f"[confirmer] warm-up label ids FAILED: {type(e).__name__}: {e}")
        res["total_s"] = time.perf_counter() - t0
        STAGE_TIMES.clear()
        if self.cache_base is not None:
            after = cache_state(self.cache_base)
            res["cache"] = {"base": self.cache_base, "before": list(self.cache_before), "after": list(after),
                            "grew": cache_grew(self.cache_before, after)}
            if res["cache"]["grew"]:
                self.commit()           # the next cold start loads the compiled graphs instead of compiling them
            self.say(f"[confirmer] compile cache after warm-up: {after[0]} files, {after[1]} bytes, "
                     f"{'committed' if res['cache']['grew'] else 'unchanged'}")
        self.say(f"[confirmer] warm-up done in {res['total_s']:.1f} s: {res}")
        return res

    def _label_engines(self) -> list:
        """T194: [(name, llm, label ids, request)] of the vLLM engines in use, for `warm_label_ids`: the BAC-4B judge (A/B/C ids, one
        full-size person request) and the V-JEPA-LM confirm (A/B ids, a short prompt-embeds request of its hidden size)."""
        out = []
        bac = getattr(self.attrib, "score", None) if ATTRIB_VLLM and self.attrib is not None else None
        if isinstance(bac, BacVllmAttrib):
            from PIL import Image
            imgs = [Image.new("RGB", (LONG_SIDE, LONG_SIDE)) for _ in range(N_FRAMES)]
            out.append(("BAC-4B", bac.llm, bac.ids, make_request(bac.proc, imgs, "is moving")))
        if self.scorer is not None:
            import torch
            hidden = self.scorer.llm.llm_engine.model_config.get_hidden_size()
            out.append(("V-JEPA-LM", self.scorer.llm, self.scorer.ids,
                        {"prompt_embeds": torch.zeros(32, hidden, dtype=torch.bfloat16)}))
        return out

    def push(self, session, frames, announce):
        """The in-process `push` of the WebSocket server (`make_ws_app`): frames into the ring, an announced window to the pre-encoder."""
        out = self.rings.push(session, frames)
        if announce is not None:
            self.evcache.announce(session, announce)
        return out

    def confirm(self, jpegs, times, questions, session, path, prefill, compare, window, preencode):
        """The in-process `confirm` of the WebSocket server."""
        return confirm_clip(self.vp, self.model, self.lease, self.model_lock, jpegs, times, questions, session,
                            path, prefill, compare, window, self.rings, self.evcache if preencode else None, self.scorer,
                            VJLM_PREP)

    def close(self) -> None:
        """Stops the pre-encoder, the SAM thread and the lease thread (the vLLM engines end with the process)."""
        for stop in (self.focus.stop_thread if self.focus is not None else None, self.evcache.stop, self.lease.stop):
            if stop is not None:
                try:
                    stop()
                except Exception as e:  # noqa: BLE001 - stop the rest
                    self.say(f"[confirmer] close: {type(e).__name__}: {e}")


# T171: `scripts/modal_live.py` imports this module in the lv-live container for ConfirmStack; LV_CONFIRM_INPROC=1 (set before the import)
# skips the deployment below (an app, an image and the Confirmer class that the container does not run).
INPROC_IMPORT = os.environ.get("LV_CONFIRM_INPROC") == "1"

if modal is not None and not INPROC_IMPORT:
    if modal.is_local():                    # the guard runs at deploy / run time, not in the container
        require_gpu_ok(os.environ.get("LV_MODAL_GPU_OK") == "1")
    app = modal.App(APP)
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    # `.env` BEFORE the add_local_* steps: Modal refuses build steps after them (T64).
    _env = {"HF_HOME": f"{V}/hf", "HF_HUB_CACHE": f"{V}/hf/hub", "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": f"{CODE}/src", "LV_CONFIRM_APP": APP, "LV_SAM": "1" if SAM_ON else "0", "LV_SAM_PERIOD": str(SAM_PERIOD),
            "LV_SAM_DET": "1" if SAM_DET else "0",
            "LV_ATTRIB": ATTRIB_MODE, "LV_ATTRIB_QUANT": ATTRIB_QUANT, "LV_ATTRIB_BATCH": "1" if ATTRIB_BATCHED else "0",
            "LV_ATTRIB_GAP_CROPS": "1" if ATTRIB_GAP_CROPS else "0"}      # T246 (C-42)
    _env |= {BATCHED_PREFILL_ENV: "1"} if batched_prefill() else {}      # T322: the engines' prefill budget as set at deploy (unset = off)
    _env |= {k: os.environ[k] for k in SERVER_ARM_SWITCHES if os.environ.get(k)}      # T252: the SAM keeper's held arms (unset = off)
    _env["LV_GPU"] = GPU_NAME                # T158: the engine folder and the GPU check at start
    if ATTRIB_VLLM or VJLM_VLLM:             # T163: vLLM's compile artifacts, torch inductor and Triton caches on the Volume, one folder per GPU
        _env |= compile_cache_env(GPU_NAME)
    if ATTRIB_VLLM:                          # T158: GiB (converted at start from the card's memory); a fraction only when set (it wins)
        _env["LV_ATTRIB_GIB"] = str(gib_value("LV_ATTRIB_GIB", BAC_DEFAULT_GIB))
        if os.environ.get("LV_BAC_GPU_UTIL"):
            _env["LV_BAC_GPU_UTIL"] = str(bac_gpu_util())
    _env["LV_VJLM"] = VJLM_MODE
    if VJLM_VLLM:
        _env["LV_VJLM_GIB"] = str(gib_value("LV_VJLM_GIB", VJLM_DEFAULT_GIB))
        if os.environ.get("LV_VJLM_GPU_UTIL"):
            _env["LV_VJLM_GPU_UTIL"] = str(vjlm_gpu_util())
    _env["LV_VJLM_ENC"] = VJLM_ENC           # T143
    _env["LV_TRT_PRECISION"] = TRT_PRECISION      # T296: BF16 engines by default (no FP8 checkpoint)
    _env["LV_VJLM_QUANT"] = VJLM_QUANT
    _env["LV_VJLM_PREP"] = VJLM_PREP
    _env["LV_SAM_ENC"] = SAM_ENC             # T152
    _env["LV_SAM_PREP"] = SAM_PREP
    if COMPUTE_REGION:
        _env["LV_COMPUTE_REGION"] = COMPUTE_REGION
    check_trt_image(VJLM_ENC, ATTRIB_VLLM or VJLM_VLLM)
    check_trt_image(SAM_ENC, ATTRIB_VLLM or VJLM_VLLM, "LV_SAM_ENC")
    check_sam_trt(SAM_ENC, SAM_ON)
    if VJLM_ENC == "trt" or SAM_ENC == "trt":
        gpu_tag(GPU_NAME)                # T158: an engine exists for A10, L40S and A100-40GB only
    if ATTRIB_VLLM or VJLM_VLLM:     # T134: vLLM brings torch 2.14 / torchvision 0.29; transformers 5.20.2 is inside its range; the rest as above
        _base = (modal.Image.debian_slim(python_version="3.12")
                 .pip_install(VLLM_PIN, TRANSFORMERS_VLLM)
                 .pip_install(*PIP_VLLM_KEPT, *(PIP_ATTRIB if ATTRIB_MODE == "bac" else [])))
        if VJLM_ENC == "trt" or SAM_ENC == "trt":        # T143, T152: torch-tensorrt 2.14.0 matches the torch 2.14.0 of vLLM 0.34.0
            _base = _base.pip_install(*PIP_TRT)
    else:
        _base = (modal.Image.debian_slim(python_version="3.12")
                 .pip_install(*PIP_TORCH, index_url="https://download.pytorch.org/whl/cu128")
                 .pip_install(*PIP_MODEL, *PIP_COMMON, *(PIP_ATTRIB if ATTRIB_ON else [])))
    image = (_base
             .env(_env)
             .add_local_dir(str(ROOT / "src"), f"{CODE}/src", ignore=["**/__pycache__", "**/*.pyc"]))
    if VJLM_VLLM:       # T141: the engine / prompt / scoring functions (a build step after the last `.env`, as required)
        image = image.add_local_file(str(ROOT / "scripts/modal_vjlm_vllm.py"), f"{CODE}/scripts/modal_vjlm_vllm.py")
    if VJLM_ENC == "trt" or VJLM_PREP == "gpu_resize":     # T143: the engine loader and the GPU preparation
        image = image.add_local_file(str(ROOT / "scripts/modal_vjepa_trt.py"), f"{CODE}/scripts/modal_vjepa_trt.py")
    if SAM_ENC == "trt" or SAM_PREP == "gpu":              # T152: the SAM 3 engine path, encoder swap and GPU preparation
        image = image.add_local_file(str(ROOT / "scripts/modal_sam3_trt.py"), f"{CODE}/scripts/modal_sam3_trt.py")

    # From inside the container: `Cls.update_autoscaler` (modal/cls.py:284, client 1.5.0) on the deployed class.
    lower_floor = lower_floor_for(APP)
    if ROUTING_REGION is not None and ROUTING_REGION not in ROUTING_REGIONS:
        raise ValueError(f"LV_ROUTING_REGION {ROUTING_REGION!r} is not one of {ROUTING_REGIONS}")
    _region_kw = {"routing_region": ROUTING_REGION} if ROUTING_REGION else {}
    if COMPUTE_REGION:
        _region_kw["region"] = COMPUTE_REGION

    @app.cls(image=image, gpu=GPU_NAME, volumes={V: vol}, secrets=[modal.Secret.from_name("lv-hf"), modal.Secret.from_name("lv-confirm-token")],
             min_containers=0, max_containers=1, scaledown_window=120, timeout=600, retries=0, **_region_kw)
    @modal.concurrent(max_inputs=4)         # heartbeats must not wait behind a 2 to 5 s confirm
    class Confirmer:
        @modal.enter()
        def load(self) -> None:
            stack = ConfirmStack(vol.reload, vol.commit, lower_floor)        # T171: the same loader the in-process path uses
            self.__dict__.update(vars(stack))      # vp, lease, model_lock, rings, sessions, model, scorer, evcache, focus, attrib, ...

        @modal.method()
        def heartbeat(self, session: str | None = None) -> dict:
            """Renews the lease; no model work."""
            self.lease.renew(session)
            return {"ok": True, "lowered": self.lease.lowered}

        @modal.method()
        def push(self, session: str, frames: list, announce: list | None = None) -> dict:
            """T72: frames [(t, jpeg)] into the session's ring (last 8 s kept). No model lock; renews the lease.
            T73: `announce` [t0, t1] queues that window for encoding (only the newest unstarted one is kept)."""
            self.lease.renew(session)
            self.sessions.touch(session)
            out = self.rings.push(session, frames)
            if announce is not None:
                self.evcache.announce(session, announce)
            return out

        @modal.method()
        def confirm(self, jpegs: list | None, times: list | None, questions: list, session: str | None = None,
                    path: str = "mp4", prefill: str = DEFAULT_PREFILL, compare: bool = False,
                    window: list | None = None, preencode: bool = True) -> dict:
            """One clip, many yes/no questions. `times` (seconds, any origin) fix the clip's frame rate (T71 options:
            path "mp4" | "direct", prefill "separate" | "shared", compare = all four combinations). T72: `jpegs` None
            and `window` [t0, t1] take the frames from the ring pushed for `session`, or answer ring_miss."""
            self.sessions.touch(session)
            return confirm_clip(self.vp, self.model, self.lease, self.model_lock, jpegs, times, questions, session,
                                path, prefill, compare, window, self.rings, self.evcache if preencode else None, self.scorer,
                                VJLM_PREP)

        @modal.method()
        def load_info(self) -> dict:
            """T143: the modes and the free device memory lines printed at start-up (before any load and after each)."""
            return {"vjlm_mode": VJLM_MODE, "vjlm_enc": VJLM_ENC, "vjlm_prep": VJLM_PREP, "sam_enc": SAM_ENC, "sam_prep": SAM_PREP,
                    "gpu": GPU_NAME, "mem_plan": self.mem_plan, "load_log": list(self.load_log),
                    "attrib_batch": ATTRIB_BATCHED, "warmup": self.warmup}      # T163

        @modal.method()
        def stage_times(self) -> dict:
            """T163: {stage: {"n", "p50", "p95"}} of the server-side stage seconds since the service started (the warm-up is not
            counted): decode, resize, encoder, lm_score, sam_step, person_check."""
            return STAGE_TIMES.summary()

        @modal.method()
        def attrib_parity_selftest(self, people: int = 4, repeats: int = 3) -> dict:
            """T163 (deploy with LV_ATTRIB=bac_vllm, or bac): the per-person check on synthetic inputs (8 noise frames, `people` tracks
            across a 640x360 frame), once with one call per person and once with all people in ONE call, for 5 phrases x `repeats`.
            -> max |p_yes difference|, decision flips at 0.8, and the seconds of both paths. The model lock is held per call."""
            if self.attrib is None:
                return {"error": "this container has no attribution (deploy with LV_ATTRIB=bac or bac_vllm)"}
            t0 = time.time()
            while self.attrib.status == "loading" and time.time() - t0 < 900:
                time.sleep(1.0)
            if self.attrib.status != "ready":
                return {"error": f"attrib is {self.attrib.status}: {self.attrib.error}"}
            jpegs, times = synthetic_window(N_FRAMES, (640, 360), WINDOW_S - 0.5)
            tracks = selftest_people(people)
            phrases = ("is moving", "is opening a door", "is waving", "is sitting down", "is holding a cup")
            runs, secs = [], {"single": [], "batched": []}

            def score(jp, tm, grp, size, phrase):
                with self.model_lock:
                    t = time.perf_counter()
                    r = self.attrib.score(jp, tm, grp, size, phrase)
                    secs["batched" if len(grp) > 1 else "single"].append(time.perf_counter() - t)
                    return r
            score(jpegs, times, {"P1": tracks["P1"]}, [640, 360], phrases[0])                 # warm
            secs["single"].clear()
            for _ in range(repeats):
                for ph in phrases:
                    runs.append(attrib_parity(score, jpegs, times, tracks, [640, 360], ph))
            call_s = {k: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for k, v in secs.items() if v}
            return {"attrib_mode": ATTRIB_MODE, "people": people, "phrases": list(phrases), **merge_parity(runs),
                    "threshold": PARITY_THRESHOLD, "call_s": call_s, "p_yes_range": [min(min(r["single"].values()) for r in runs),
                                                                                    max(max(r["single"].values()) for r in runs)]}

        def _ws_push(self, session, frames, announce):
            out = self.rings.push(session, frames)
            if announce is not None:
                self.evcache.announce(session, announce)
            return out

        def _ws_confirm(self, jpegs, times, questions, session, path, prefill, compare, window, preencode):
            return confirm_clip(self.vp, self.model, self.lease, self.model_lock, jpegs, times, questions, session,
                                path, prefill, compare, window, self.rings, self.evcache if preencode else None, self.scorer,
                                VJLM_PREP)

        @modal.asgi_app()
        def ws_app(self):
            """T74: `/ws`, one WebSocket per client session (message format: secondlook.watch.confirm, "T74" block). The first
            message carries the token of the secret `lv-confirm-token`. Same ring, pre-encoder, lease and model lock as the
            `.remote()` methods; every message renews the lease; a silent socket is closed after LV_WS_IDLE_S (180)."""
            from secondlook.watch import confirm as C
            return C.make_ws_app(os.environ["LV_CONFIRM_TOKEN"], self._ws_push, self._ws_confirm, self.lease.renew,
                                 idle_s=float(os.environ.get("LV_WS_IDLE_S", C.WS_IDLE_S)), focus=self.focus,
                                 attrib=self.attrib, sessions=self.sessions)

        @modal.method()
        def sam_multi_selftest(self, n_objects: int = 4, n_frames: int = 100) -> dict:
            """T94: DanceTrack 0004 (frames 101..299 odd, from the Volume) through `Sam3Stepper.step_group`, seeded with 1 and
            with `n_objects` GT boxes at the first frame: step seconds per frame and per-object hit rate (IoU >= 0.5 with its GT box)."""
            import io

            import torch
            from PIL import Image
            root = pathlib.Path(V) / "dancetrack" / "0004"
            gt: dict = {}
            for ln in (root / "gt.txt").read_text().splitlines():
                f, i, x, y, w, h = (int(float(v)) for v in ln.split(",")[:6])
                gt.setdefault(f, {})[i] = [x, y, x + w, y + h]
            frames = list(range(101, 300, 2))[:n_frames]
            stepper = self.focus.model if self.focus is not None else Sam3Stepper()
            ids = sorted(gt[frames[0]], reverse=True)[:n_objects]
            jp = []
            for fn in frames:
                im = Image.open(root / "img1" / f"{fn:08d}.jpg").convert("RGB")
                size = list(im.size)
                small = im.resize((640, round(640 * im.size[1] / im.size[0])))
                b = io.BytesIO()
                small.save(b, "JPEG", quality=90)
                jp.append(b.getvalue())
            out = {"frames": len(frames), "client_size": size, "sam_enc": stepper.enc, "sam_prep": stepper.prep}      # T152
            for n in (1, n_objects):
                use = ids[:n]
                g = stepper.open_group(size)
                secs, hits, seen = [], {i: 0 for i in use}, {i: 0 for i in use}
                for k, (fn, j) in enumerate(zip(frames, jp, strict=True)):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res = stepper.step_group(g, j, {f"P{i}": gt[fn][i] for i in use} if k == 0 else None)
                    torch.cuda.synchronize()
                    secs.append(time.perf_counter() - t0)
                    for i in use:
                        if i in gt.get(fn, {}):
                            seen[i] += 1
                            b = res.get(f"P{i}", (None, 0.0))[0]
                            hits[i] += b is not None and box_iou(b, gt[fn][i]) >= 0.5
                warm = sorted(secs[1:])
                out[f"n{n}"] = {"step_s_first": secs[0], "step_s_p50": warm[len(warm) // 2], "step_s_mean": sum(warm) / len(warm),
                                "step_s_frames": [round(s, 4) for s in secs],        # T152: every frame, in order
                                "hit_rate": {f"P{i}": round(hits[i] / max(1, seen[i]), 3) for i in use}}
            return out

        @modal.method()
        def attrib_selftest(self, n_frames: int = 60, repeats: int = 20) -> dict:
            """T104 (deploy with LV_ATTRIB=bac LV_SAM=1 LV_GPU=A10): DanceTrack 0004 (frames 101.. odd, from the Volume) in the ring as
            session A (10 Hz, GT boxes of 4 people as the tracks). With V-JEPA-LM, BAC-4B and SAM 3 (4 people, seeded on session B,
            whose ring a thread keeps feeding in real time) all loaded: peak GPU memory allocated and reserved, BAC seconds per
            attribution call for 1 and 4 people (one person per forward; 4 people also batched, with the largest p_yes difference), and the
            V-JEPA-LM confirm seconds alone and while attribution calls run.
            T134 (LV_ATTRIB=bac_vllm, 20 repeats): also p50 / p95 seconds per person and per call, the confirm gate wait, and the peak of the
            device-wide `nvidia-smi memory.used` (the vLLM engine is a separate process, torch's counters do not see it)."""
            import io

            import torch
            from PIL import Image

            if self.attrib is None:
                return {"error": "this container has no attribution (deploy with LV_ATTRIB=bac or bac_vllm)"}
            t0 = time.time()
            while self.attrib.status == "loading" and time.time() - t0 < 900:
                time.sleep(1.0)
            if self.attrib.status != "ready":
                return {"error": f"attrib is {self.attrib.status}: {self.attrib.error}"}
            gb = 1024 ** 3
            peak = GpuPeak().start()
            out = {"attrib_mode": ATTRIB_MODE, "gpu_used_mib_after_load": gpu_used_mib(),
                   "bac_load_wait_s": round(time.time() - t0, 1), "sam_on": self.focus is not None,
                   "peak_since_start_gib": {"allocated": torch.cuda.max_memory_allocated() / gb,
                                            "reserved": torch.cuda.max_memory_reserved() / gb}}
            root = pathlib.Path(V) / "dancetrack" / "0004"
            gt: dict = {}
            for ln in (root / "gt.txt").read_text().splitlines():
                f, i, x, y, w, h = (int(float(v)) for v in ln.split(",")[:6])
                gt.setdefault(f, {})[i] = [x, y, x + w, y + h]
            frames = list(range(101, 300, 2))[:n_frames]
            ids = sorted(gt[frames[0]], reverse=True)[:4]
            jp, size = [], None
            for fn in frames:
                im = Image.open(root / "img1" / f"{fn:08d}.jpg").convert("RGB")
                size = list(im.size)
                b = io.BytesIO()
                im.resize((640, round(640 * im.size[1] / im.size[0]))).save(b, "JPEG", quality=90)
                jp.append(b.getvalue())
            times = [k * 0.1 for k in range(len(frames))]
            tracks = {f"P{n + 1}": [[t, *gt[fn][i]] for t, fn in zip(times, frames, strict=True) if i in gt.get(fn, {})]
                      for n, i in enumerate(ids)}
            sess_a, sess_b = f"selftest-attrib-a-{int(time.time())}", f"selftest-attrib-b-{int(time.time())}"
            self.rings.push(sess_a, list(zip(times, jp, strict=True)))
            stop = threading.Event()
            if self.focus is not None:         # SAM 3 with 4 objects, stepping on a ring that keeps growing
                self.rings.push(sess_b, [(0.0, jp[0])])
                for p, tr in tracks.items():
                    self.focus.start(sess_b, p, 0.0, tr[0][1:], size)

                def feed() -> None:
                    k = 1
                    while not stop.is_set():
                        self.rings.push(sess_b, [(k * 0.1, jp[k % len(jp)])])
                        k += 1
                        stop.wait(0.1)
                threading.Thread(target=feed, daemon=True).start()
                time.sleep(10.0)
                out["sam"] = self.focus.stats()
            t_end = times[-1]
            torch.cuda.reset_peak_memory_stats()

            def call(n: int) -> dict:
                return self.attrib.run(sess_a, {"t_end": t_end, "phrase": "is moving", "size": size,
                                                "people": {p: tracks[p] for p in sorted(tracks)[:n]}})

            def secs(rs: list, n: int) -> dict:
                s = sorted(r["attrib_s"] for r in rs)
                p50, p95 = percentile(s, 50), percentile(s, 95)
                return {"p50": p50, "p95": p95, "per_person_p50": p50 / n, "per_person_p95": p95 / n,
                        "min": s[0], "max": s[-1], "all": [round(x, 3) for x in s]}
            for n in (1, 4):
                call(n)                                            # warm-up
                out[f"attrib_{n}_people_s"] = secs([call(n) for _ in range(repeats)], n)
            keep = self.attrib.batched
            self.attrib.batched = self.attrib.score.batched = True        # the batched path (a server option, default off)
            bat = call(4)["p_yes"]
            self.attrib.batched = self.attrib.score.batched = False       # T106: one person per forward, the lock per person
            seq = call(4)
            self.attrib.batched = self.attrib.score.batched = keep
            out["attrib_4_people_sequential_s"] = seq["attrib_s"]
            out["max_abs_p_yes_diff_batched_vs_sequential"] = max(abs(bat[p] - seq["p_yes"][p]) for p in bat)
            out["bac_oom_fallbacks"] = self.attrib.score.oom
            window = [t_end - 4.0, t_end]
            qs = [self.vp.prompt_yesno(self.vp.phrase(n)) for n in ("Opening a door", "Closing a door")]

            def confirm(evcache=None) -> dict:
                r = confirm_clip(self.vp, self.model, self.lease, self.model_lock, None, None, qs, sess_a, "mp4", "shared", False,
                                 window, self.rings, evcache, self.scorer, VJLM_PREP)
                return {"sec": r.get("sec"), "score_sec": r.get("score_sec"), "gate_wait_s": r.get("gate_wait_s"),
                        "evidence": r.get("evidence"), "error": r.get("error")}
            out["vjlm_mode"] = VJLM_MODE
            if self.scorer is not None:
                out["vjlm_gpu_util"] = self.mem_plan["vjlm"]["util"]
            out["confirm_alone"] = [confirm() for _ in range(3)]                 # T141: a fresh window (mp4, encode, score)
            self.evcache.announce(sess_a, window)                                # a pre-encoded window: only the scoring is left
            time.sleep(5.0)
            out["confirm_preencoded"] = [confirm(self.evcache) for _ in range(3)]
            busy = threading.Event()

            def attrib_loop() -> None:
                busy.set()
                while not stop.is_set():
                    call(4)
            thr = threading.Thread(target=attrib_loop, daemon=True)
            thr.start()
            busy.wait(5)
            time.sleep(0.3)
            out["confirm_during_attrib_4_people"] = [confirm() for _ in range(5)]
            waits = sorted(c["gate_wait_s"] for c in out["confirm_during_attrib_4_people"] if c.get("gate_wait_s") is not None)
            if waits:                                                      # T106 target: gate wait under 0.5 s
                out["confirm_gate_wait_during_attrib_s"] = {"max": waits[-1], "p50": waits[len(waits) // 2], "target": 0.5,
                                                            "ok": waits[-1] < 0.5, "attrib_batched": self.attrib.batched}
            stop.set()
            thr.join(30)
            out["peak_in_test_gib"] = {"allocated": torch.cuda.max_memory_allocated() / gb,
                                       "reserved": torch.cuda.max_memory_reserved() / gb}
            out["now_gib"] = {"allocated": torch.cuda.memory_allocated() / gb, "reserved": torch.cuda.memory_reserved() / gb}
            out["peak_gpu_used_mib_device"] = peak.stop()          # nvidia-smi, whole device, sampled every 0.25 s from the start
            out["gpu"] = torch.cuda.get_device_name(0)
            out["stage_sec_p50_p95"] = STAGE_TIMES.summary()      # T163
            if self.focus is not None:
                for p in tracks:
                    self.focus.stop(sess_b, p)
            return out

        @modal.method()
        def sessions_selftest(self, n: int = 30, start: int = 0, people: int = 4) -> dict:
            """T121/T154 (deploy with LV_SAM=1 LV_ATTRIB=bac LV_GPU=A10 for the full path): `n` sequential fake sessions numbered from
            `start`, each with 12 s of pushed frames (announced window), a `people`-person SAM focus (tracks spread across the 640x360
            frame), 4 attrib calls and 2 confirms, then closed through `SessionManager.release` (what the WebSocket close handler calls).
            After each close: torch allocated and reserved, device-wide `nvidia-smi memory.used` (the vLLM engines are other processes),
            seconds taken. Also returns `container_id`, so a client that makes several calls can check they ran in one container."""
            import cv2
            import numpy as np
            import torch
            gb = 1024 ** 3
            rng = np.random.default_rng(0)
            base = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
            jp = [cv2.imencode(".jpg", np.roll(base, 3 * k, axis=1))[1].tobytes() for k in range(8)]
            qs = [self.vp.prompt_yesno(self.vp.phrase(x)) for x in ("Opening a door", "Closing a door")]
            tracks = selftest_people(people)
            if self.attrib is not None:
                t0 = time.time()
                while self.attrib.status == "loading" and time.time() - t0 < 900:
                    time.sleep(1.0)
            skipped = []
            if self.focus is None:
                skipped.append("SAM focus (LV_SAM=1)")
            if self.attrib is None or self.attrib.status != "ready":
                skipped.append("attrib (LV_ATTRIB=bac)")
            rows, steps0 = [], self.focus.steps if self.focus is not None else 0
            for i in range(start, start + n):
                t_sess = time.time()
                s = f"selftest-sessions-{int(time.time())}-{i}"
                self.sessions.touch(s)
                frames = [(k * 0.25, jp[k % len(jp)]) for k in range(48)]               # 12 s at 4 Hz
                self._ws_push(s, frames, [8.0, 12.0 - 0.25])
                if self.focus is not None:
                    for p, tr in tracks.items():
                        self.focus.start(s, p, 0.0, tr[0][1:], [640, 360])
                    d = time.time() + 20
                    while time.time() < d and self.focus._g.get(s, {}).get("state") is None:
                        time.sleep(0.1)
                    time.sleep(1.0)                                                    # a few steps on the group
                if self.attrib is not None and self.attrib.status == "ready":
                    for _ in range(4):
                        self.attrib.run(s, {"t_end": 11.5, "phrase": "is moving", "size": [640, 360], "people": tracks})
                for _ in range(2):
                    confirm_clip(self.vp, self.model, self.lease, self.model_lock, None, None, qs, s, "mp4", "shared", False,
                                 [8.0, 11.75], self.rings, self.evcache, self.scorer, VJLM_PREP)
                self.sessions.release(s)
                torch.cuda.synchronize()
                dev = gpu_used_mib()
                rows.append({"session": i + 1, "allocated_gib": round(torch.cuda.memory_allocated() / gb, 3),
                             "reserved_gib": round(torch.cuda.memory_reserved() / gb, 3),
                             "device_gib": round(dev / 1024, 3) if dev is not None else None, "seconds": round(time.time() - t_sess, 1)})
                print(f"[sessions_selftest] session {i + 1}: {rows[-1]}", flush=True)
            return {"container_id": container_id(), "start": start, "n": n, "people": people, "rows": rows, "skipped": skipped,
                    "sam_steps": (self.focus.steps - steps0) if self.focus is not None else None,
                    "live_sessions_after": self.sessions.live(), "evidence_cached_after": len(self.evcache.cache)}

        @modal.method()
        def device_peak(self, start: bool) -> dict:
            """T141 (plain selftest): `start` True begins sampling the device-wide `nvidia-smi memory.used` (the vLLM engines are separate
            processes: torch's counters do not see them); False stops it. -> {"vjlm_mode", "gpu_used_mib_now", and on stop "peak_gpu_used_mib"}."""
            if start:
                if getattr(self, "_peak", None) is not None:
                    self._peak.stop()
                self._peak = GpuPeak().start()
            res = {"vjlm_mode": VJLM_MODE, "gpu_used_mib_now": gpu_used_mib()}
            if not start and getattr(self, "_peak", None) is not None:
                res["peak_gpu_used_mib"] = self._peak.stop()
                self._peak = None
            return res

        @modal.method()
        def echo(self, payload: bytes) -> int:
            """T71: no model work, no model lock; times an upload of a given size. Counts as a lease renewal."""
            self.lease.renew()
            return len(payload)

    @app.local_entrypoint()
    def selftest(source: str = "data/charades/sample20/00ZCA.mp4", start: float = 10.0, end: float = 17.0,
                 selftest_sam_multi: bool = False, selftest_attrib: bool = False, selftest_sessions: int = 0,
                 selftest_chunk: int = 8, selftest_attrib_parity: bool = False):
        """32 frames of 00ZCA 10 to 17 s with the two door questions; prints the answer and the timings, and (T163) the p50 / p95 of every
        server-side stage (decode, resize, encoder, lm_score, sam_step, person_check).
        `--selftest-attrib-parity` (T163, deploy with LV_ATTRIB=bac_vllm; LV_ATTRIB_BATCH has no effect on it): the per-person check on
        synthetic inputs, one call per person against all people in one call; prints max |p_yes difference| and the decision flips at 0.8.
        `--selftest-sam-multi` (T94, deploy with LV_SAM=1 LV_GPU=A10 and run with the same env): only the SAM multi-object check.
        `--selftest-attrib` (T104, same env plus LV_ATTRIB=bac or bac_vllm): only the BAC-4B + V-JEPA-LM + SAM memory and timing check.
        `--selftest-sessions N [--selftest-chunk C]` (T121/T154, same env): N sequential fake sessions of 4 people, in calls of C
        (each under the 600 s class timeout, all in one container); torch and device memory after each close. Exit 1 if not ok."""
        if selftest_sam_multi:
            print({"load_info": Confirmer().load_info.remote()}, flush=True)        # T152: modes and the free GPU memory after each load
            print(json.dumps(Confirmer().sam_multi_selftest.remote(4, 100), indent=1), flush=True)
            return
        if selftest_attrib:
            print(json.dumps(Confirmer().attrib_selftest.remote(), indent=1), flush=True)
            return
        if selftest_attrib_parity:      # T163
            res = Confirmer().attrib_parity_selftest.remote(4, 3)
            print(json.dumps(res, indent=1), flush=True)
            if "error" not in res:
                print(f"max |p_yes difference| {res['max_abs_p_yes_diff']:.6f}, decision flips at {res['threshold']}: "
                      f"{res['decision_flips']} of {res['comparisons']} comparisons", flush=True)
            return
        if selftest_sessions:       # T154: N sessions in chunks, one container; exit code 1 if not ok (see selftest_verdict)
            rows, ids, errors = [], [], []
            for st, cnt in selftest_chunks(selftest_sessions, selftest_chunk):
                try:
                    res = Confirmer().sessions_selftest.remote(cnt, st, 4)
                except Exception as e:  # noqa: BLE001  a call that raised (timeout, OOM, ...) ends the check
                    errors.append(f"call start={st} n={cnt}: {type(e).__name__}: {e}")
                    break
                ids.append(res["container_id"])
                rows += res["rows"]
                for r in res["rows"]:
                    print(f"session {r['session']}: allocated {r['allocated_gib']} GiB, reserved {r['reserved_gib']} GiB, "
                          f"device {r['device_gib']} GiB, {r['seconds']} s", flush=True)
            v = selftest_verdict(rows, ids, errors)
            if not v["same_container"]:
                print(f"container ids differ: {v['container_ids']}", flush=True)
            print(json.dumps(v, indent=1), flush=True)
            print(f"device first {v['device_first_gib']} GiB, last {v['device_last_gib']} GiB, max {v['device_max_gib']} GiB, "
                  f"growth {v['device_growth_gib']} GiB; allocated growth {v['allocated_growth_gib']} GiB; ok {v['ok']}", flush=True)
            raise SystemExit(0 if v["ok"] else 1)
        sys.path.insert(0, str(ROOT / "src"))
        import cv2

        from secondlook.eval import vlmprobe as vp
        cap = cv2.VideoCapture(str(ROOT / source))
        times = [start + (end - start) * i / 31 for i in range(32)]
        jpegs = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, bgr = cap.read()
            if not ok:
                raise SystemExit(f"cannot read {source} at {t:.2f} s")
            jpegs.append(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        from secondlook.watch import confirm as C
        big = C.payload_bytes(jpegs, times, [])
        jpegs = [C.resize_jpeg(j) for j in jpegs]
        print({"payload_bytes_before": big, "payload_bytes_after": C.check_payload(jpegs, times, [])}, flush=True)
        qs = [vp.prompt_yesno(vp.phrase(n)) for n in ("Opening a door", "Closing a door")]
        c = Confirmer()
        print({"load_info": c.load_info.remote()}, flush=True)       # T143: modes and the free GPU memory after each load
        for i in range(2):                  # the first call may load the model; the second is the warm one
            t0 = time.time()
            res = c.confirm.remote(jpegs, times, qs, None, "mp4", "separate", True)
            print({"call": i, "round_trip_sec": round(time.time() - t0, 2)}, flush=True)
            if i == 0:
                c.device_peak.remote(True)           # T141: the peak is sampled from the warm call on
        cmp = res.pop("compare")
        print({"questions": qs, **res}, flush=True)
        fresh = c.confirm.remote(jpegs, times, qs, None, "mp4", "shared", False)       # T143: one fresh window, the stages in seconds
        print({"fresh_confirm_split_sec": {k: fresh.get(f"{k}_sec") for k in ("prep", "encoder", "bridge", "score")} | {"total": fresh["sec"]},
               "vjlm_enc": VJLM_ENC, "vjlm_prep": VJLM_PREP}, flush=True)
        print({"confirm_fresh_sec": res["sec"], "score_sec": res["score_sec"], "gate_wait_s": res["gate_wait_s"]}, flush=True)
        for name, r in cmp.items():
            print({"max_abs_diff": r} if name == "max_abs_diff" else {"combination": name, **r}, flush=True)
        parity = preencode_parity(c, jpegs, times, qs)
        print({"preencode_parity": parity}, flush=True)
        print({"confirm_sec": {"fresh": parity["fresh_sec"], "preencoded": parity["cached_sec"]}}, flush=True)       # T141
        qs5 = [*qs, *(vp.prompt_yesno(vp.phrase(n)) for n in ("Drinking from a cup", "Taking a box", "Opening a laptop"))]
        print({"nquestion_parity": nquestion_parity(c, jpegs, times, qs5)}, flush=True)       # T76
        t0 = time.time()
        n = c.echo.remote(os.urandom(C.payload_bytes(jpegs, times, qs)))
        print({"echo_bytes": n, "echo_sec": round(time.time() - t0, 3)}, flush=True)
        print({"device": c.device_peak.remote(False)}, flush=True)      # T141: nvidia-smi memory.used of the device, peak since the warm call
        for stage, v in c.stage_times.remote().items():                  # T163: server-side seconds per stage
            print(f"stage {stage}: n {v['n']}, p50 {v['p50']}, p95 {v['p95']}", flush=True)
