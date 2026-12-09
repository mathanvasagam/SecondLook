"""T321: input fidelity of the confirm stack. Reproducers ported from the audit's verification record (logs/audit_verify/F06/test_f06.py,
test_f06_recheck.py; logs/audit_verify/F13/test_f13.py): a test named *_defect asserts the correct behaviour (it fails on the code before
T321); the others pin what must not change. No GPU, no Modal run, no network.

Per-model resize of what the confirm stack sends (requirement 4):
- V-JEPA-LM: no enlargement by this code. `confirm.resize_jpeg` only shrinks (INTER_AREA) to short side 384; the model's own
  `processing_jepa_llm.preprocess_frames` (kkt94/Llama-V-JEPA-LM-Qwen3-1.7B, revision 46acea21) resizes the short side to 384 (bicubic,
  antialias) and centre-crops 384 x 384; `preprocess_frames` / `preprocess_gpu` here are that function (parity test below).
- SAM 3: no enlargement by this code. The whole ring frame goes to the processor, which resizes every frame to 1008 x 1008 itself
  (transformers `Sam3ImageProcessor`: size 1008 x 1008, resample BILINEAR).
- BAC-4B: the person crop is brought to long side 448 here (`modal_vjlm_confirm.resize_crop`): INTER_AREA when shrinking, INTER_CUBIC
  when enlarging. Its processor (Qwen3-VL, transformers `Qwen2VLImageProcessor`: `smart_resize` to multiples of 32, resample BICUBIC) does
  not bring a small crop up to that size, so the enlargement stays here, with the processor's bicubic kernel.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from secondlook.watch import confirm as C
from secondlook.watch import ingest as I
from secondlook.watch.loop import FrameBuffer

HF_PROC = pathlib.Path.home() / (".local/share/huggingface/hub/models--kkt94--Llama-V-JEPA-LM-Qwen3-1.7B/snapshots/"
                                 "46acea21e14fa86b67d2b5787db1d77fea01699a/processing_jepa_llm.py")


def _script(name: str):
    """A script module, imported with the Modal GPU guard satisfied for the import only (it registers its app; nothing runs)."""
    if name in sys.modules:
        return sys.modules[name]
    old = os.environ.get("LV_MODAL_GPU_OK")
    os.environ["LV_MODAL_GPU_OK"] = "1"
    try:
        return importlib.import_module(name)
    finally:
        if old is None:
            os.environ.pop("LV_MODAL_GPU_OK", None)
        else:
            os.environ["LV_MODAL_GPU_OK"] = old


M = _script("modal_vjlm_confirm")
T = _script("modal_vjepa_trt")
L = _script("modal_live")


def scene(w: int, h: int, seed: int = 0) -> np.ndarray:
    """A synthetic BGR picture with edges, texture and gradients (JPEG losses show on it); the record's `scene`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx * 255 / w), (yy * 255 / h), ((xx + yy) % 64) * 4], -1).astype(np.float32)
    for _ in range(40):
        x0, y0 = rng.integers(0, w - 20), rng.integers(0, h - 20)
        img[y0:y0 + rng.integers(5, 60), x0:x0 + rng.integers(5, 60)] = rng.integers(0, 255, 3)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpeg(w: int, h: int, seed: int = 0) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (h, w, 3)).astype(np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _official():
    spec = importlib.util.spec_from_file_location("processing_jepa_llm_t321", HF_PROC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- requirement 1 (F06 1b): no needless re-encode
@pytest.mark.parametrize("w,h", [(640, 360), (640, 480)])        # 16:9 and 4:3 phone frames -> ring 448x252 / 448x336
def test_f06_1b_resize_jpeg_passes_small_frames_through_defect(w, h):
    src = scene(w, h)
    phone = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()               # encode 1 (the phone)
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(phone, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    stored = I.to_jpeg(rgb)                                                                        # encode 2 (Ingest)
    sent = C.resize_jpeg(stored, quality=75)                                                       # was encode 3 (q75)
    assert min(cv2.imdecode(np.frombuffer(stored, np.uint8), cv2.IMREAD_COLOR).shape[:2]) <= C.MODEL_SHORT_SIDE
    assert sent == stored


def test_resize_jpeg_still_shrinks_large_frames_with_inter_area():
    big = cv2.imencode(".jpg", scene(640, 480), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    out = C.resize_jpeg(big, quality=75)
    dec = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape[:2] == (384, 512)
    want = cv2.resize(cv2.imdecode(np.frombuffer(big, np.uint8), cv2.IMREAD_COLOR), (512, 384), interpolation=cv2.INTER_AREA)
    assert out == cv2.imencode(".jpg", want, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
    png = cv2.imencode(".png", scene(64, 48))[1].tobytes()                # not a JPEG: still encoded as one
    assert C.resize_jpeg(png)[:3] == b"\xff\xd8\xff"


# ---------------------------------------------------------------- requirement 2 (F06 2b): real frame times for V-JEPA-LM
def _ring(phase: float, jitter: float, seed: int, n: int = 60):
    """Kept frames at the Ingest rate (KEEP_EVERY_S) with optional arrival jitter: (times, distinct small JPEGs)."""
    rng = np.random.default_rng(seed)
    ts = [phase + k * I.KEEP_EVERY_S + (float(rng.uniform(0, jitter)) if jitter else 0.0) for k in range(n)]
    js = [_jpeg(32, 24, k) for k in range(n)]
    return ts, js


CASES = [(0.0, 0.0), (0.1, 0.0), (0.05, 0.08), (0.2, 0.12)]


def _window(phase, jitter, seed, t1=10.0):
    """One live window over a ring, picked by the server ring (`SessionRings.select`) -> (jpegs, times sent, true capture times
    of those frames from the first one)."""
    ts, js = _ring(phase, jitter, seed)
    ring = C.SessionRings(keep_s=60.0)
    ring.push("s", list(zip(ts, js, strict=True)))
    jpegs, times = ring.select("s", (t1 - C.SPAN_S, t1))
    true = [ts[js.index(j)] for j in jpegs]
    return jpegs, times, [t - true[0] for t in true]


@pytest.mark.parametrize("phase,jitter", CASES)
def test_f06_2b_ring_sends_the_frames_own_times_defect(phase, jitter):
    jpegs, times, true = _window(phase, jitter, 0)
    assert len(jpegs) > 8
    assert max(abs(a - b) for a, b in zip(times, true, strict=True)) < 1e-9


@pytest.mark.parametrize("phase,jitter", CASES)
def test_f06_2b_client_pick_sends_the_frames_own_times_defect(phase, jitter):
    ts, js = _ring(phase, jitter, 1)
    buf = FrameBuffer(keep_s=60.0)
    for t, j in zip(ts, js, strict=True):
        buf.add(t, j)
    jpegs, times = C.pick_frames(buf, 0.0, 10.0)
    true = [ts[js.index(j)] for j in jpegs]
    assert max(abs(a - (b - true[0])) for a, b in zip(times, true, strict=True)) < 1e-9
    ring = C.SessionRings(keep_s=60.0)                     # the client and the server ring still pick the same frames and times
    ring.push("s", list(zip(ts, js, strict=True)))
    assert ring.select("s", (10.0 - C.SPAN_S, 10.0)) == (jpegs, times)


class _PickOnly:
    """A test double: `pick` without `since`."""

    def pick(self, at):
        return [b"j%d" % round(t * 4) for t in at]


def test_pick_frames_without_since_warns_once_naming_the_buffer(monkeypatch, capsys):
    """Review fix: the wanted-time fallback stays for test doubles, but the first use in the process prints one warning naming the
    buffer type; later calls print nothing."""
    monkeypatch.setitem(C._NO_SINCE, "warned", False)
    jpegs, times = C.pick_frames(_PickOnly(), 0.0, 10.0)
    assert jpegs and len(times) == len(jpegs)
    C.pick_frames(_PickOnly(), 0.0, 10.0)
    out = capsys.readouterr().out
    assert out.count("pick_frames: buffer") == 1 and "_PickOnly" in out and "no `since`" in out
    buf = FrameBuffer(keep_s=60.0)                         # a real buffer has `since`: no warning
    monkeypatch.setitem(C._NO_SINCE, "warned", False)
    buf.add(1.0, b"x")
    C.pick_frames(buf, 0.0, 10.0)
    assert "pick_frames: buffer" not in capsys.readouterr().out


def _prep_paths():
    """Every preparation that feeds V-JEPA-LM from (jpegs, times): -> {name: fn(jpegs, times) -> (frame times, source indices)}."""
    return {
        "confirm.direct_frames": lambda j, t: M.direct_frames(j, t)[1:3],
        "trt.direct_frames": lambda j, t: T.direct_frames(j, t)[1:3],
        "trt.cpu_decode_frames": lambda j, t: T.cpu_decode_frames(j, t)[1:3],
        "trt.gpu_frames(cpu)": lambda j, t: T.gpu_frames(j, t, device="cpu")[1:3],
    }


@pytest.mark.parametrize("path", sorted(_prep_paths()))
@pytest.mark.parametrize("phase,jitter", CASES)
def test_f06_2b_model_frame_times_are_the_chosen_frames_real_times_defect(path, phase, jitter):
    """The record's claim 2b: each model frame's time must be the real time of the frame that slot took (the card: the real frame
    timestamps are encoded into the video tokens); the uniform idx * span / n times were off by up to 0.357 s."""
    jpegs, times, true = _window(phase, jitter, 2)
    ft, idx = _prep_paths()[path](jpegs, times)
    assert len(idx) == 32 and len(ft) == 32
    err = max(abs(float(ft[i]) - true[int(k)]) for i, k in enumerate(idx))
    assert err < 1e-5, f"model frame times off the real ones by up to {err:.3f} s"


@pytest.mark.parametrize("n", (9, 17, 33))
def test_f06_2b_perfect_cadence_fencepost_defect(n):
    """The record's recheck: a perfectly regular window (frame k at k * span / (n - 1)) got idx * span / n; correct: real times."""
    span = 4.0
    real = [k * span / (n - 1) for k in range(n)]
    jpegs = [_jpeg(32, 24, k) for k in range(n)]
    for path, fn in sorted(_prep_paths().items()):
        ft, idx = fn(jpegs, real)
        err = max(abs(float(ft[i]) - real[int(k)]) for i, k in enumerate(idx))
        assert err < 1e-6, path


def _load_video_indices(n: int, fps: float, num_frames: int = 32):
    """The official load_video rule on a constant-rate video of `n` frames at `fps` (processing_jepa_llm.py, revision 46acea21,
    lines 63-64; `sample_times` from the cached file when it is there): the clip lasts n frame intervals."""
    sample_times = _official().sample_times if HF_PROC.is_file() else (
        lambda duration, k: (np.arange(k) + 0.5) * duration / k)
    times = sample_times(n / fps, num_frames)
    return np.clip(np.round(np.asarray(times) * fps).astype(int), 0, n - 1)


@pytest.mark.parametrize("n", (8, 17, 32, 40))
@pytest.mark.parametrize("dt,t0", [(I.KEEP_EVERY_S, 0.0), (0.125, 3.0), (0.5, 12.25)])
def test_slot_frames_is_load_video_on_a_constant_rate_clip(n, dt, t0):
    """Review fix: on a constant-rate clip (frame k at t0 + k * dt) `slot_frames` (both copies) picks exactly the indices of the official
    load_video and of `select_indices` (the mp4 path: `write_mp4` at fps n / span, then load_video(0, n / fps)), and the frame times
    are the chosen frames' own times; the mp4 and the direct / gpu_resize paths report the same frames. (The old rule, slots over
    [t[0], t[n-1]], i.e. n - 1 intervals, differed in 15 of the 32 indices at n = 17.)"""
    ref = _load_video_indices(n, 1.0 / dt)
    clip = [t0 + k * dt for k in range(n)]
    span = clip[-1] - clip[0]
    assert list(M.select_indices(n, span)[0]) == list(ref)
    for fn in (M.slot_frames, T.slot_frames):
        idx, ft = fn(clip)
        assert list(idx) == list(ref)
        assert np.allclose(ft.numpy(), np.asarray(clip)[ref].astype(np.float32), atol=1e-6)
    for path, prep in (("mp4", "cpu"), ("mp4", "gpu_resize"), ("direct", "cpu"), ("direct", "gpu_resize")):
        assert list(M.model_frames(path, prep, n, span, clip)[0]) == list(ref), (path, prep)
    jpegs = [_jpeg(32, 24, k) for k in range(n)]
    for name, fn in sorted(_prep_paths().items()):
        assert list(fn(jpegs, clip)[1]) == list(ref), name


@pytest.mark.parametrize("n", (8, 17, 32, 40))
@pytest.mark.parametrize("dt", (0.1, 0.2, 0.3, 1 / 3))
def test_slot_frames_ties_round_half_to_even_at_any_rate(n, dt):
    """At n = 32 every slot centre falls halfway between two frames; load_video's np.round takes the even one. `slot_frames` does so
    whatever the frame interval (no float noise decides), as the exact index rule round((i + 0.5) * n / 32) (exact in floats)."""
    exact = np.clip(np.round((np.arange(32) + 0.5) * n / 32).astype(int), 0, n - 1)
    for fn in (M.slot_frames, T.slot_frames):
        assert list(fn([5.0 + k * dt for k in range(n)])[0]) == list(exact)


def test_slot_frames_edges():
    idx, ft = M.slot_frames([0.7])
    assert list(idx) == [0] * 32 and float(ft[0]) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        M.slot_frames([0.0, 0.5, 0.25])
    with pytest.raises(ValueError):
        M.direct_frames([_jpeg(32, 24)], [0.0, 1.0])


def test_confirm_reply_reports_the_frames_the_model_got():
    real = [0.0, 0.3, 0.45, 0.9, 1.4, 2.0, 2.6, 3.9]
    idx, ft = M.model_frames("direct", "cpu", len(real), real[-1], real)
    assert (list(idx), ft.tolist()) == (list(M.slot_frames(real)[0]), M.slot_frames(real)[1].tolist())
    idx, ft = M.model_frames("mp4", "gpu_resize", len(real), real[-1], real)
    assert list(idx) == list(M.slot_frames(real)[0])
    idx, ft = M.model_frames("mp4", "cpu", len(real), real[-1], real)            # the mp4 reference: the loader's uniform times
    assert list(idx) == list(M.select_indices(len(real), real[-1])[0])


@pytest.mark.skipif(not HF_PROC.is_file(), reason="V-JEPA-LM processor (revision 46acea21) not in the HF cache")
@pytest.mark.parametrize("w,h", [(448, 252), (448, 336), (512, 384)])
def test_centre_crop_and_resize_are_bit_identical_to_the_official_processor(w, h):
    """F06 2a is not a defect: the 384 x 384 centre crop is the model's own preprocessing. On a fixed frame every preparation gives
    exactly the official `processing_jepa_llm.preprocess_frames` output (max |difference| 0)."""
    off = _official()
    jpeg = cv2.imencode(".jpg", scene(w, h, 3), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw = torch.from_numpy(rgb).permute(2, 0, 1)[None].repeat(32, 1, 1, 1).contiguous()           # [T, 3, H, W] uint8
    ref = off.preprocess_frames(raw.permute(1, 0, 2, 3).float() / 255)
    assert tuple(ref.shape) == (3, 32, 384, 384)
    got = {"trt.preprocess_gpu": T.preprocess_gpu(raw), "trt.preprocess_frames": T.preprocess_frames(raw.permute(1, 0, 2, 3).float() / 255),
           "confirm.preprocess_frames": M.preprocess_frames(raw.permute(1, 0, 2, 3).float() / 255),
           "confirm.direct_frames": M.direct_frames([jpeg, jpeg], [0.0, 1.0])[0],
           "trt.cpu_decode+resize": T.resize_on_gpu(T.cpu_decode_frames([jpeg, jpeg], [0.0, 1.0])[0], device="cpu")}
    for name, v in got.items():
        assert float((v - ref).abs().max()) == 0.0, name


# ---------------------------------------------------------------- requirement 3 (F13 C1): two-axis box scaling
def test_f13_c1_person_crops_scales_y_by_height_defect(monkeypatch):
    seen = []
    real = M.crop_box
    monkeypatch.setattr(M, "crop_box", lambda b, w, h, *a: (seen.append(list(b)), real(b, w, h, *a))[1])
    # tracker frame 640x320 (client px), ring frame 448x448: kx = 0.7, ky = 1.4
    M.person_crops([_jpeg(448, 448)], [0.0], {"P1": [[0.0, 100, 100, 200, 200]]}, size=[640, 320])
    assert seen[0] == pytest.approx([70, 140, 140, 280])


class _Proc:
    """Sam3TrackerVideoProcessor stand-in: records the boxes, returns the mask it was given."""

    def __init__(self, mask):
        self.mask, self.boxes = mask, []

    def init_video_session(self, **k):
        return object()

    def add_inputs_to_inference_session(self, inference_session, frame_idx, obj_ids, input_boxes, original_size):
        self.boxes.append(input_boxes)

    def post_process_masks(self, masks, original_sizes):
        return [torch.from_numpy(self.mask[None])]


def _stepper(mask):
    st = M.Sam3Stepper.__new__(M.Sam3Stepper)
    st.torch, st.prune, st.processor = torch, False, _Proc(mask)
    st.dev, st.dtype = "cpu", torch.float32
    st.model = lambda **k: types.SimpleNamespace(pred_masks=None, object_score_logits=None)
    st.pixels = lambda img: (None, [img.size[1], img.size[0]])
    return st


def test_f13_c1_sam_steps_scale_x_and_y_apart_defect():
    """SAM `_step` / `_step_group` (record: lines 336, 381, one factor w / size[0]): the seed box goes in by (kx, ky) and the mask's
    box and outline come back by (1 / kx, 1 / ky). Ring 448x448, client 640x320: kx 0.7, ky 1.4."""
    mask = np.zeros((448, 448), bool)
    mask[140:280, 70:140] = True                          # the person in ring pixels
    back = [70 / 0.7, 140 / 1.4, 140 / 0.7, 280 / 1.4]    # mask_to_xyxy's box is end-exclusive: [70, 140, 140, 280]
    jpeg = _jpeg(448, 448)
    s1 = _stepper(mask)
    box, score = s1._step({"session": object(), "box": [100, 100, 200, 200], "size": [640, 320], "n": 0}, jpeg)
    assert s1.processor.boxes[0] == [[pytest.approx([70, 140, 140, 280])]]
    assert box == pytest.approx(back) and score == 1.0
    xs, ys = [p[0] for p in s1.poly], [p[1] for p in s1.poly]
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx((100, 100, 139 / 0.7, 279 / 1.4), abs=0.1)
    s2 = _stepper(mask)
    res = s2._step_group({"session": None, "size": [640, 320], "people": [], "n": 0}, jpeg, {"P1": [100, 100, 200, 200]})
    assert s2.processor.boxes[0] == [[pytest.approx([70, 140, 140, 280])]]
    assert res["P1"][0] == pytest.approx(back)
    xs, ys = [p[0] for p in s2.polys["P1"]], [p[1] for p in s2.polys["P1"]]
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx((100, 100, 139 / 0.7, 279 / 1.4), abs=0.1)


def test_sam_step_without_a_client_size_and_with_equal_axes_is_unchanged():
    mask = np.zeros((252, 448), bool)
    mask[50:150, 100:200] = True
    s = _stepper(mask)
    box, _ = s._step({"session": object(), "box": [100, 50, 200, 150], "size": None, "n": 0}, _jpeg(448, 252))
    assert s.processor.boxes[0] == [[[100.0, 50.0, 200.0, 150.0]]] and box == [100.0, 50.0, 200.0, 150.0]
    s = _stepper(mask)                                     # client 896x504 -> ring 448x252: both factors 0.5, as the one factor was
    box, _ = s._step({"session": object(), "box": [200, 100, 400, 300], "size": [896, 504], "n": 0}, _jpeg(448, 252))
    assert s.processor.boxes[0] == [[[100.0, 50.0, 200.0, 150.0]]] and box == [200.0, 100.0, 400.0, 300.0]


def test_box_scale_and_mask_polygon_axes():
    assert M.box_scale(None, 448, 252) == (1.0, 1.0)
    assert M.box_scale([640, 320], 448, 448) == (0.7, 1.4)
    assert M.scale_box_xy([1, 2, 3, 4], 2.0, 10.0) == [2.0, 20.0, 6.0, 40.0]
    m = np.zeros((40, 60), np.uint8)
    m[10:30, 20:50] = 1
    one, two = C.mask_polygon(m, 0.5), C.mask_polygon(m, (0.5, 2.0))
    assert [p[0] for p in one] == [p[0] for p in two] and [p[1] * 4 for p in one] == pytest.approx([p[1] for p in two])


# ---------------------------------------------------------------- requirement 4 (F13 C2): enlarge with INTER_CUBIC, shrink with INTER_AREA
def _resize_calls(monkeypatch):
    calls = []
    real = cv2.resize
    monkeypatch.setattr(cv2, "resize", lambda im, sz, interpolation=None, **k: (calls.append((im.shape[:2], sz, interpolation)),
                                                                                real(im, sz, interpolation=interpolation, **k))[1])
    return calls


def test_f13_c2_person_crops_enlarges_small_crop_with_cubic_defect(monkeypatch):
    calls = _resize_calls(monkeypatch)
    M.person_crops([_jpeg(448, 252)], [0.0], {"P1": [[0.0, 150, 60, 230, 200]]}, size=None)
    (ih, iw), (nw, nh), interp = calls[-1]
    assert max(nw, nh) == M.LONG_SIDE > max(iw, ih)
    assert interp == cv2.INTER_CUBIC


def test_person_crop_shrinks_with_inter_area_and_matches_opencv(monkeypatch):
    calls = _resize_calls(monkeypatch)
    img = scene(960, 540, 5)
    j = cv2.imencode(".jpg", img)[1].tobytes()
    out = M.person_crops([j], [0.0], {"P1": [[0.0, 100, 20, 500, 520]]}, size=None)["P1"][0]
    (ih, iw), (nw, nh), interp = calls[-1]
    assert max(nw, nh) == M.LONG_SIDE < max(iw, ih) and interp == cv2.INTER_AREA
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x1, y1, x2, y2 = M.crop_box([100, 20, 500, 520], 960, 540)
    want = cv2.resize(rgb[y1:y2, x1:x2], M.fit_long_side(x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    assert np.array_equal(np.asarray(out), want)
    c = np.zeros((448, 200, 3), np.uint8)
    assert M.resize_crop(c) is c                            # already at the size: left as it is


# ---------------------------------------------------------------- requirement 5 (F13 C3): crop_box edge guard
def test_f13_c3_crop_box_edge_box_inside_the_frame_defect():
    w, h = 448, 252
    x1, y1, x2, y2 = M.crop_box([w, 0, w, 10], w, h)
    assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h


def test_f13_c3_person_crops_edge_box_does_not_crash_defect():
    out = M.person_crops([_jpeg(448, 252)], [0.0], {"P1": [[0.0, 448, 0, 448, 10]], "P2": [[0.0, 0, 252, 30, 252]]}, size=None)
    assert all(np.asarray(im).size > 0 for ims in out.values() for im in ims)


def test_crop_box_is_always_a_non_empty_crop_inside_the_frame():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        w, h = int(rng.integers(2, 700)), int(rng.integers(2, 700))
        x, y = rng.uniform(-50, w + 50, 2), rng.uniform(-50, h + 50, 2)
        box = [min(x), min(y), max(x), max(y)]
        x1, y1, x2, y2 = M.crop_box(box, w, h, float(rng.uniform(0.5, 2.5)))
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, (box, w, h)
    assert M.crop_box([100, 100, 200, 300], 640, 360) == (60, 20, 240, 360)     # an inside box at CROP_SCALE=1.8


# ---------------------------------------------------------------- requirement 6 (F06 1a): the decode-once / push-on-frame switch
def test_decode_push_switch_is_off_by_default_and_turns_both_on():
    import run_watch
    cfg = L.config_from_env({})
    assert L.live_argv(cfg, {}) == list(L.LIVE_ARGV)                                 # the live default: unchanged
    a = run_watch.make_parser().parse_args(L.live_argv(cfg, {}))
    assert (a.decode_once, a.push_on_frame) == ("off", "on") or os.environ.get("LV_DECODE_ONCE")      # latency study: push on frame live
    for v in ("1", "on", "true", "YES"):
        a = run_watch.make_parser().parse_args(L.live_argv(cfg, {L.DECODE_PUSH_SWITCH: v}))
        assert (a.decode_once, a.push_on_frame) == ("on", "on")
    for v in ("", "0", "off", "no"):
        assert L.live_argv(cfg, {L.DECODE_PUSH_SWITCH: v}) == list(L.LIVE_ARGV)
    with pytest.raises(ValueError):
        L.live_argv(cfg, {L.DECODE_PUSH_SWITCH: "maybe"})
    assert L.DECODE_PUSH_SWITCH == "LV_DECODE_PUSH" and L.DECODE_PUSH_SWITCH in L.ARM_SWITCHES
    assert L.arm_env({"LV_DECODE_PUSH": "1"}) == {"LV_DECODE_PUSH": "1"}            # copied into the live container when set at deploy


# ---------------------------------------------------------------- requirement 7 (F06 4a): the caption request
class _Gate:
    def stage(self, s):
        import contextlib
        return contextlib.nullcontext()

    def try_speculative(self):
        return True

    def release_speculative(self):
        pass


def _scorer():
    from secondlook.watch import vllm_backend as V

    class Proc:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "".join("<img>" if x["type"] == "image" else x["text"] for x in msgs[0]["content"])

    sc = V.VllmScorer.__new__(V.VllmScorer)
    sc.proc, sc.long_side = Proc(), V.LONG_SIDE
    sc._sp = lambda **kw: kw
    sc._structured = lambda schema: ("json", schema)
    sc.gate = None
    sc._tls = __import__("threading").local()
    sent = []

    def gen(reqs, sp, **k):
        sent.append((reqs, sp))
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text='{"action": "x", "object": null, "posture": "other"}')])]
    sc._generate = gen
    return sc, sent


def test_f06_4a_captioner_sends_no_frames_note_on_one_crop_defect():
    from secondlook.watch import memory as MEM
    sc, sent = _scorer()
    jpeg = cv2.imencode(".jpg", scene(96, 192))[1].tobytes()
    L.make_captioner(types.SimpleNamespace(be=types.SimpleNamespace(sc=sc)), _Gate())(jpeg)
    (reqs, sp), = sent
    assert "frames from the last" not in reqs[0]["prompt"]
    old = sc._requests([jpeg], [MEM.CAPTION_JSON_Q])[0]          # the request before T321
    note = old["prompt"][len("<img>"):-len(MEM.CAPTION_JSON_Q)]
    print("caption prompt:", reqs[0]["prompt"][:90], "| note removed:", repr(note))
    assert reqs[0]["prompt"] == "<img>" + MEM.CAPTION_JSON_Q and old["prompt"] == "<img>" + note + MEM.CAPTION_JSON_Q
    new_imgs, old_imgs = reqs[0]["multi_modal_data"]["image"], old["multi_modal_data"]["image"]
    assert len(new_imgs) == len(old_imgs) == 1
    assert new_imgs[0].size == old_imgs[0].size and np.array_equal(np.asarray(new_imgs[0]), np.asarray(old_imgs[0]))
    assert sp == {"max_tokens": MEM.CAPTION_JSON_MAX_TOKENS, "temperature": 0.0, "structured_outputs": ("json", MEM.CAPTION_SCHEMA)}


def test_record_numbers_are_still_what_the_audit_measured():
    """The record's claim 1c numbers (unchanged here): V-JEPA-LM 1.52x bicubic of a 448x252 ring frame, SAM 3 2.25x x 4.0x."""
    sam = _script("modal_sam3_trt")
    h, w = I.shrink(np.zeros((360, 640, 3), np.uint8)).shape[:2]
    assert (w, h) == (448, 252) and round(T.IMAGE_SIZE / min(h, w), 2) == 1.52
    assert (sam.IMAGE_SIZE / w, sam.IMAGE_SIZE / h) == (2.25, 4.0)
    assert math.isclose(M.SAM_IMAGE_SIZE, sam.IMAGE_SIZE)
