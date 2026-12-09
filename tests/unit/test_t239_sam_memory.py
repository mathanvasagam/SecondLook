"""T239: the SAM 3 session keeps only what a later step reads (`confirm.prune_sam_session`), no restarts by step count, and the SAM
state size on the per-minute memory line. Fake sessions shaped as transformers' `Sam3TrackerVideoInferenceSession`, a fake model whose
step reads only the last N outputs, and (when transformers has it) a tiny random Sam3TrackerVideoModel on the CPU."""
import importlib.util
import io
import math
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import modal_live as L
from secondlook.watch import confirm as C
from secondlook.watch import held as H

STEPS = 2000


# ------------------------------------------------------------------------------------------------ fakes of the transformers session
class FakeCache:
    def __init__(self) -> None:
        self._vision_features: dict = {}

    def clear_all(self) -> None:
        self._vision_features.clear()


class FakeSession:
    """The attributes of `Sam3TrackerVideoInferenceSession` that hold per-frame data."""

    def __init__(self) -> None:
        self.processed_frames = None
        self.cache = FakeCache()
        self.output_dict_per_obj: dict = {}
        self.frames_tracked_per_obj: dict = {}

    def add_object(self, obj: int) -> None:
        self.output_dict_per_obj[obj] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.frames_tracked_per_obj[obj] = {}


class ReadsLastN:
    """A model whose step on frame f reads what transformers' does: every conditioning frame, maskmem_features / maskmem_pos_enc of
    f-1 .. f-(num_maskmem-1), object_pointer of f-1 .. f-(max_object_pointers_in_encoder-1); the frame's pixels via `processed_frames`
    and the vision cache of size 1. `reach` also reads the pointer of f-reach (a frame further back: the negative control). It stores all
    six keys of an output, as `store_output` + `_batch_encode_memories` do. Numbers in float64, so equal reads give equal bits."""

    def __init__(self, num_maskmem: int = 7, ptrs: int = 16, reach: int | None = None) -> None:
        self.config = types.SimpleNamespace(num_maskmem=num_maskmem, max_object_pointers_in_encoder=ptrs)
        self.reach = reach
        self.frame_idxs: list = []

    def __call__(self, inference_session, frame, frame_idx=None):
        s, cfg = inference_session, self.config
        if frame_idx is None:
            frame_idx = len(s.processed_frames) if s.processed_frames is not None else 0
        self.frame_idxs.append(frame_idx)
        s.processed_frames = {} if s.processed_frames is None else s.processed_frames
        s.processed_frames[frame_idx] = frame
        feats = s.cache._vision_features.get(frame_idx)
        if feats is None:
            if s.cache._vision_features:
                s.cache._vision_features.pop(min(s.cache._vision_features))
            feats = s.cache._vision_features[frame_idx] = s.processed_frames[frame_idx] * 2.0 + 1.0
        vals = []
        for obj, od in s.output_dict_per_obj.items():
            cond, nc = od["cond_frame_outputs"], od["non_cond_frame_outputs"]
            acc = feats.mean() + 0.1 * obj
            for c in cond.values():
                acc = acc + c["maskmem_features"].mean() + c["object_pointer"].mean()
            for d in range(1, cfg.num_maskmem):
                o = nc.get(frame_idx - d)
                if o is not None:
                    acc = acc + o["maskmem_features"].mean() * 0.5 ** d + o["maskmem_pos_enc"].mean() * 0.01
            for d in range(1, cfg.max_object_pointers_in_encoder):
                o = nc.get(frame_idx - d)
                if o is not None:
                    acc = acc + o["object_pointer"].mean() * 0.7 ** d
            if self.reach is not None and nc.get(frame_idx - self.reach) is not None:
                acc = acc + nc[frame_idx - self.reach]["object_pointer"].mean()
            v = torch.tanh(acc)
            store = nc if cond else cond
            edge = float(feats.mean()) - 2.0 + 0.01 * float(v)          # the mask's left edge follows the frame (and the memory)
            store[frame_idx] = {"pred_masks": torch.full((1, 1, 8, 8), edge, dtype=torch.float64) + torch.linspace(-1, 1, 8, dtype=torch.float64),
                                "high_res_masks": torch.full((1, 1, 32, 32), float(v), dtype=torch.float64),
                                "object_score_logits": v.reshape(1, 1), "object_pointer": torch.full((1, 16), float(v) + obj, dtype=torch.float64),
                                "maskmem_features": torch.full((64, 1, 8), float(v) * 0.9, dtype=torch.float64),
                                "maskmem_pos_enc": torch.full((64, 1, 8), float(frame_idx % 7), dtype=torch.float64)}
            if store is nc:
                s.frames_tracked_per_obj[obj][frame_idx] = {"reverse": False}
            vals.append(v)
        pred = torch.cat([s.output_dict_per_obj[o][k][frame_idx]["pred_masks"] for o in s.output_dict_per_obj
                          for k in ("cond_frame_outputs", "non_cond_frame_outputs") if frame_idx in s.output_dict_per_obj[o][k]])
        return types.SimpleNamespace(pred_masks=pred, object_score_logits=torch.stack(vals).reshape(-1, 1))


def frame(k: int):
    return torch.full((3, 4, 4), math.sin(k / 7.0), dtype=torch.float64)


def run_session(model: ReadsLastN, prune: bool, steps: int = STEPS, objects: int = 2, explicit: bool = True, every: int = 100):
    """-> (output of every step, {step: session tensor bytes} every `every` steps)."""
    s = FakeSession()
    for o in range(objects):
        s.add_object(o)
    keep = C.sam_keep_frames(model.config)
    outs, sizes = [], {}
    for k in range(steps):
        out = model(inference_session=s, frame=frame(k), frame_idx=k if explicit else None)
        if prune:
            C.prune_sam_session(s, k, keep)
        outs.append((out.pred_masks.clone(), out.object_score_logits.clone()))
        if k % every == every - 1:
            sizes[k + 1] = C.tensor_bytes(s)
    return outs, sizes, s


# ------------------------------------------------------------------------------------------------ item 1 / 4: pruning
def test_keep_frames_come_from_the_config():
    assert C.sam_keep_frames(types.SimpleNamespace(num_maskmem=7, max_object_pointers_in_encoder=16)) == 18
    assert C.sam_keep_frames(types.SimpleNamespace(num_maskmem=9, max_object_pointers_in_encoder=4)) == 11


def test_pruned_and_unpruned_give_the_same_outputs_over_2000_steps_and_the_state_stays_flat():
    ref, ref_sizes, _ = run_session(ReadsLastN(), prune=False, explicit=False, every=500)      # the session as transformers numbers it
    got, sizes, s = run_session(ReadsLastN(), prune=True)
    assert len(ref) == len(got) == STEPS
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, got, strict=True))
    assert len(set(sizes.values())) == 1                              # the same bytes at step 100, 200, ..., 2000
    assert ref_sizes[2000] > 10 * sizes[2000] and ref_sizes[2000] > ref_sizes[1000] > ref_sizes[500]
    keep = C.sam_keep_frames(ReadsLastN().config)
    for o, od in s.output_dict_per_obj.items():
        assert sorted(od["non_cond_frame_outputs"]) == list(range(STEPS - keep, STEPS))
        assert list(od["cond_frame_outputs"]) == [0] and set(od["cond_frame_outputs"][0]) >= {"pred_masks", "high_res_masks"}
        assert all(set(d) == {"object_pointer", "maskmem_features", "maskmem_pos_enc"} for d in od["non_cond_frame_outputs"].values())
        assert sorted(s.frames_tracked_per_obj[o]) == list(range(STEPS - keep, STEPS))
    assert not s.processed_frames and not s.cache._vision_features


def test_a_step_reading_further_back_than_kept_would_differ():
    keep = C.sam_keep_frames(ReadsLastN().config)
    ref, _, _ = run_session(ReadsLastN(reach=keep + 1), prune=False, steps=60)
    got, _, _ = run_session(ReadsLastN(reach=keep + 1), prune=True, steps=60)
    same = [torch.equal(a[1], b[1]) for a, b in zip(ref, got, strict=True)]
    assert all(same[:keep + 2]) and not all(same)                   # the test sees a pruned frame that is read


def test_pruning_keeps_the_conditioning_frames_and_counts_what_it_dropped():
    s = FakeSession()
    s.add_object(0)
    s.output_dict_per_obj[0]["cond_frame_outputs"][0] = {"maskmem_features": torch.zeros(4)}
    for f in range(1, 31):
        s.output_dict_per_obj[0]["non_cond_frame_outputs"][f] = {"pred_masks": torch.zeros(4), "object_pointer": torch.zeros(2)}
    s.processed_frames = {29: torch.zeros(3), 30: torch.zeros(3)}
    assert C.prune_sam_session(s, 30, 18) == 12 + 2                  # frames 1..12, two stored pixels
    assert sorted(s.output_dict_per_obj[0]["non_cond_frame_outputs"]) == list(range(13, 31))
    assert list(s.output_dict_per_obj[0]["cond_frame_outputs"]) == [0]
    assert C.prune_sam_session(s, 30, 18) == 0


# ------------------------------------------------------------------------------------------------ item 1 / 2 / 4: the live stepper
@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    import modal_vjlm_confirm
    return modal_vjlm_confirm


class FakeProcessor:
    """What `Sam3Stepper.step_group` calls of `Sam3TrackerVideoProcessor`."""

    def init_video_session(self, **kw):
        return FakeSession()

    def add_inputs_to_inference_session(self, inference_session, frame_idx, obj_ids, input_boxes, original_size):
        for o in obj_ids:
            inference_session.add_object(o)

    def post_process_masks(self, masks, original_sizes):
        h, w = original_sizes[0]
        m = masks[0]
        return [torch.nn.functional.interpolate(m.float(), size=(h, w), mode="nearest") > 0]


def stepper(mv, model: ReadsLastN, prune: bool):
    st = mv.Sam3Stepper.__new__(mv.Sam3Stepper)
    st.torch, st.dev, st.dtype = torch, "cpu", torch.float64
    st.processor, st.model = FakeProcessor(), model
    st._pixels = lambda s, img: (torch.full((3, 4, 4), float(np.asarray(img).mean()) / 255.0), [img.size[1], img.size[0]])
    st._prune, st.keep, st.prune = C.prune_sam_session, C.sam_keep_frames(model.config), prune
    return st


def gray_jpeg(k: int) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (32, 24), (int(127 + 120 * math.sin(k / 9.0)),) * 3).save(b, "JPEG")
    return b.getvalue()


def keeper_run(mv, prune: bool, steps: int = STEPS):
    model = ReadsLastN()
    rings, sent = C.SessionRings(), []
    keeper = C.FocusKeeper(rings, C.ModelGate(), stepper(mv, model, prune), period_s=0.1, max_lag_s=100.0)
    keeper.sink = sent.append
    jpegs = [gray_jpeg(k) for k in range(64)]
    rings.push("s", [(0.0, jpegs[0])])
    keeper.start("s", "P1", 0.0, [4, 4, 20, 20], (32, 24))
    keeper.start("s", "P2", 0.0, [6, 2, 28, 18], (32, 24))
    sizes = {}
    for k in range(1, steps + 1):
        rings.push("s", [(round(0.1 * k, 3), jpegs[k % 64])])
        keeper.step_once()
        if k % 250 == 0:
            sizes[k] = keeper.state_bytes()
    return keeper, model, sent, sizes


def test_live_stepper_pruned_matches_unpruned_over_2000_steps_with_no_restart(mv):
    k_ref, m_ref, sent_ref, sizes_ref = keeper_run(mv, prune=False)
    k, m, sent, sizes = keeper_run(mv, prune=True)
    assert k.session_steps == C.SAM_SESSION_STEPS == 0 and k.capped == 0
    assert k.restarts == k_ref.restarts == 1                          # the seed only: no restart by step count
    assert k.steps == k_ref.steps >= STEPS - 1 and k.errors == 0
    assert m.frame_idxs == list(range(k.steps)) == m_ref.frame_idxs   # the stepper numbers the frames itself
    timing = ("sam_step_s", "frame_wait_s")
    strip = [{x: v for x, v in o.items() if x not in timing} for o in sent]
    assert strip == [{x: v for x, v in o.items() if x not in timing} for o in sent_ref] and len(strip) == 2 * k.steps
    assert len({tuple(o["box"]) for o in strip}) > 3 and len({o["score"] for o in strip}) > 10      # the boxes follow the frames
    assert len(set(list(sizes.values())[1:])) == 1 and sizes_ref[STEPS] > 10 * sizes[STEPS]


def test_stepper_reads_the_keep_from_the_loaded_model_config(mv, monkeypatch):
    cfg = types.SimpleNamespace(num_maskmem=7, max_object_pointers_in_encoder=16)
    fake_model = types.SimpleNamespace(to=lambda *a, **k: fake_model, eval=lambda: fake_model, config=cfg)
    fake_tf = types.ModuleType("transformers")
    fake_tf.Sam3TrackerVideoModel = types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_model)
    fake_tf.Sam3TrackerVideoProcessor = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeProcessor())
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    st = mv.Sam3Stepper(enc="eager", prep="cpu")
    assert st.keep == 18 and st.prune is True and st._prune is C.prune_sam_session


# ------------------------------------------------------------------------------------------------ item 4: the real transformers code
def test_tiny_random_sam3_model_gives_identical_logits_pruned_and_unpruned():
    """A Sam3TrackerVideoModel with a 2-layer, 64-wide backbone at 224 px and random weights (CPU, float32), 24 streamed frames, two
    objects: the pruned session's mask and score logits equal the unpruned ones bit for bit, and its state stops growing."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Sam3TrackerVideoModel"):
        pytest.skip("this transformers has no Sam3TrackerVideoModel")
    from transformers.models.sam3_tracker_video import modeling_sam3_tracker_video as mst
    size, n = 224, 24
    torch.manual_seed(0)
    cfg = tf.Sam3TrackerVideoConfig(
        vision_config={"model_type": "sam3_vision_model", "backbone_config": {
            "model_type": "sam3_vit_model", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
            "image_size": size, "window_size": 8, "global_attn_indexes": [1], "pretrain_image_size": size}}, image_size=size)
    model = tf.Sam3TrackerVideoModel(cfg).eval()
    keep = C.sam_keep_frames(model.config)
    frames = [torch.randn(3, size, size, generator=torch.Generator().manual_seed(k)) * 0.5 for k in range(n)]

    def run(prune: bool):
        s = mst.Sam3TrackerVideoInferenceSession(inference_device="cpu", video_storage_device="cpu", dtype=torch.float32)
        for oid, box in ((0, [20, 30, 120, 200]), (1, [100, 40, 200, 180])):
            idx = s.obj_id_to_idx(oid)
            s.add_point_inputs(idx, 0, {"point_coords": torch.tensor([[[[box[0], box[1]], [box[2], box[3]]]]], dtype=torch.float32),
                                        "point_labels": torch.tensor([[[2, 3]]], dtype=torch.int32)})
            s.obj_with_new_inputs.append(oid)
        outs, sizes = [], []
        for k, fr in enumerate(frames):
            with torch.no_grad():
                out = model(inference_session=s, frame=fr, frame_idx=k if prune else None)
            if prune:
                C.prune_sam_session(s, k, keep)
            outs.append((out.pred_masks.clone(), out.object_score_logits.clone()))
            sizes.append(C.tensor_bytes(s))
        return outs, sizes
    ref, ref_sizes = run(False)
    got, sizes = run(True)
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, got, strict=True))
    assert sizes[keep + 1] == sizes[-1] and ref_sizes[-1] > ref_sizes[keep + 1] > sizes[-1]


# ------------------------------------------------------------------------------------------------ item 4: the GPU parity's helpers
@pytest.fixture
def sam():
    old = os.environ.get("LV_MODAL_GPU_OK")
    os.environ["LV_MODAL_GPU_OK"] = "1"
    try:
        spec = importlib.util.spec_from_file_location("modal_sam3_trt_t239", ROOT / "scripts" / "modal_sam3_trt.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if old is None:
            os.environ.pop("LV_MODAL_GPU_OK", None)
        else:
            os.environ["LV_MODAL_GPU_OK"] = old


def test_prune_parity_gate(sam):
    m = np.zeros((2, 4, 4), bool)
    m[:, 1:3, 1:3] = True
    t = torch.zeros(2, 1, 4, 4)
    same = sam.prune_frame(m, m.copy(), t, t.clone(), torch.zeros(2), torch.zeros(2))
    assert same == {"iou": [1.0, 1.0], "logit_diff": 0.0, "score_diff": 0.0}
    s = sam.prune_summary([same] * 600)
    assert s["identical"] and s["enough_steps"] and s["first_differing_step"] is None
    moved = m.copy()
    moved[1, 0, 0] = True
    off = sam.prune_frame(m, moved, t, t + 0.5, torch.zeros(2), torch.zeros(2))
    bad = sam.prune_summary([same, off, same])
    assert not bad["identical"] and bad["first_differing_step"] == 1 and bad["worst_iou"] == 0.8 and not bad["enough_steps"]
    rep = {"summary": bad, "memory": {"pruned": {"peak_allocated_mib": 3000.4, "smi_peak_mib": 5000, "state_mib_end": 104.6, "state_mib_max": 104.6}}}
    lines = sam.prune_gate_lines(rep)
    assert lines[0].startswith("FAIL masks pruned vs keep_all over 3 steps (fewer than 600: the clip ended)")
    assert "pruned: peak torch allocated 3000 MiB, nvidia-smi peak 5000 MiB, session state at the end 104.6 MiB" in lines[1]
    assert sam.PRUNE_STEPS == 600 and sam.PRUNE_PERIOD_S == 1 / C.SAM_MAX_FPS and sam.PRUNE_ARMS == ("keep_all", "pruned")
    assert len(sam.cadence_frames(1, 20.0, range(1, 800), sam.PRUNE_STEPS, sam.PRUNE_PERIOD_S)) == 600      # 750 frames of 20 fps video


# ------------------------------------------------------------------------------------------------ item 3: the memory line
class Tensors:
    """A FocusKeeper model whose group state holds real tensors (CPU): `n` bytes per step, kept or not."""
    multi = True

    def __init__(self, keep_all: bool) -> None:
        self.keep_all = keep_all

    def open_group(self, size=None):
        return {"session": {"frames": {}}, "n": 0}

    def step_group(self, g, jpeg, seeds=None):
        frames = g["session"]["frames"]
        frames[g["n"]] = torch.zeros(1024, dtype=torch.uint8)
        if not self.keep_all:
            for f in [f for f in frames if f <= g["n"] - 3]:
                del frames[f]
        g["n"] += 1
        return {p: ([10.0, 10.0, 50.0, 90.0], 0.9) for p in (seeds or {"P1": None})}


def stepped_keeper(model, steps: int):
    rings = C.SessionRings()
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.1, max_lag_s=100.0)
    rings.push("s", [(0.0, b"j")])
    keeper.start("s", "P1", 0.0, [10, 10, 50, 90], (100, 100))
    for k in range(1, steps + 1):
        rings.push("s", [(round(0.1 * k, 3), b"j")])
        keeper.step_once()
    return keeper


def test_state_bytes_sums_the_tensors_of_every_session():
    k = stepped_keeper(Tensors(keep_all=True), 10)
    assert k.steps >= 9 and k.state_bytes() == k.steps * 1024           # one tensor of 1 KiB per step, all kept
    assert stepped_keeper(Tensors(keep_all=False), 10).state_bytes() == 3 * 1024
    assert C.FocusKeeper(C.SessionRings(), C.ModelGate(), Tensors(True)).state_bytes() == 0


def test_tensor_bytes_counts_a_storage_once_and_walks_objects():
    base = torch.zeros(4, 256, dtype=torch.float32)                      # 4 KiB
    holder = types.SimpleNamespace(a={"x": base[0:1], "y": base[1:2]}, b=[base], c=(None, "s", 3))
    assert C.tensor_bytes(holder) == 4096
    assert C.tensor_bytes([torch.zeros(10, dtype=torch.bfloat16), torch.zeros(10, dtype=torch.bfloat16)]) == 40


def test_memory_line_has_the_sam_state():
    keeper = stepped_keeper(Tensors(keep_all=True), 4)
    w = types.SimpleNamespace(inproc=types.SimpleNamespace(stack=types.SimpleNamespace(focus=keeper)))
    assert L.sam_state(w) == {"mib": keeper.steps * 1024 / 2**20, "people": 1}
    line = L.gpu_memory_line(None, None, [], None, L.sam_state(w))
    assert "| SAM state 0.0 MiB for 1 person |" in line
    assert "SAM state 2.5 MiB for 3 people" in L.gpu_memory_line(sam={"mib": 2.5, "people": 3})
    assert L.sam_state(None) is None and "SAM state n/a" in L.gpu_memory_line()
    broken = types.SimpleNamespace(state_bytes=lambda: 1 / 0, active=list)
    assert L.sam_state(types.SimpleNamespace(inproc=types.SimpleNamespace(stack=types.SimpleNamespace(focus=broken)))) is None


# ------------------------------------------------------------------------------------------------ T246 (C-43, C-48): back-off, size check
class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class Flaky:
    """A group model whose step raises `error` while `failing` is set; counts every step call."""
    multi = True

    def __init__(self, error: Exception) -> None:
        self.error, self.failing, self.calls, self.opened = error, True, 0, 0

    def open_group(self, size=None):
        self.opened += 1
        return {"n": 0}

    def step_group(self, g, jpeg, seeds=None):
        self.calls += 1
        if self.failing:
            raise self.error
        g["n"] += 1
        return {"P1": ([10.0, 10.0, 50.0, 90.0], 0.9)}


class FlakyOne:
    """The per-person interface (`open` / `step`) of Flaky."""

    def __init__(self, error: Exception) -> None:
        self.error, self.failing, self.calls, self.opened = error, True, 0, 0

    def open(self, box, size=None):
        self.opened += 1
        return {"box": box}

    def step(self, state, jpeg):
        self.calls += 1
        if self.failing:
            raise self.error
        return [10.0, 10.0, 50.0, 90.0], 0.9


def flaky_keeper(model, clock):
    rings = C.SessionRings()
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.02, max_lag_s=100.0, clock=clock)
    rings.push("s", [(0.0, b"j")])
    keeper.start("s", "P1", 0.0, [10, 10, 50, 90], (100, 100))
    return keeper, rings


def tick(keeper, rings, clock, until: float, dt: float = 0.02) -> None:
    """The keeper's thread on a fake clock: a new frame and one cycle every `dt` up to `until`."""
    while clock.t < until - 1e-9:
        clock.t = round(clock.t + dt, 6)
        rings.push("s", [(clock.t, b"j")])
        keeper.step_once()


@pytest.mark.parametrize("make", [Flaky, FlakyOne])
def test_a_failing_sam_step_backs_off_then_recovers(make, monkeypatch):
    monkeypatch.setattr(C, "warn_limited", lambda *a, **k: False)
    clock = FakeClock()
    model = make(RuntimeError("a broken session"))
    keeper, rings = flaky_keeper(model, clock)
    model.failing = False
    tick(keeper, rings, clock, 0.2)                         # seeded and stepping
    model.failing, model.calls, steps = True, 0, keeper.steps
    tick(keeper, rings, clock, 1.2)
    assert 1 <= model.calls <= 3, model.calls              # was up to 50 a second (every poll)
    assert keeper.paused and keeper.note() == "Outlines paused" and keeper.stats()["outlines_paused"]
    tick(keeper, rings, clock, 16.2)
    assert model.calls <= 7                                 # 0.5, 1, 2, 4, 8 s apart: at most 7 tries in 16 s
    model.failing = False
    tick(keeper, rings, clock, 32.2)
    assert keeper.steps > steps and not keeper.paused and keeper.note() == "" and keeper.stats()["backoff_s"] == 0.0
    before = keeper.steps
    tick(keeper, rings, clock, 33.0)
    assert keeper.steps > before + 10                       # back at the full rate after one success


def test_three_cuda_errors_in_a_row_drop_the_group_session_and_seed_again(monkeypatch):
    monkeypatch.setattr(C, "warn_limited", lambda *a, **k: False)
    clock = FakeClock()
    model = Flaky(RuntimeError("CUDA error: an illegal memory access was encountered"))
    keeper, rings = flaky_keeper(model, clock)
    model.failing = False
    tick(keeper, rings, clock, 0.2)                         # a running session with boxes
    opened = model.opened
    freed = []
    keeper.on_free = lambda: freed.append(1)
    model.failing = True
    tick(keeper, rings, clock, 2.0)                         # three tries: 0, +0.5, +1.5 s
    assert keeper.reseeds == 1 and keeper._g["s"]["state"] is None and keeper._g["s"]["dirty"]
    model.failing = False
    tick(keeper, rings, clock, 20.0)
    assert model.opened > opened and keeper._g["s"]["state"] is not None and keeper.steps > 10    # seeded again, stepping
    assert keeper.stats()["reseeds"] == 1


class Leaky:
    """A group model whose session gains `n` bytes per step (stand-ins with `nbytes`, no memory used)."""
    multi = True

    class T:
        def __init__(self, n: int) -> None:
            self.nbytes = n

        def element_size(self) -> int:
            return 1

    def __init__(self, n: int, keep: int | None = None) -> None:
        self.n, self.keep, self.opened = n, keep, 0

    def open_group(self, size=None):
        self.opened += 1
        return {"session": {"frames": []}}

    def open(self, box, size=None):
        return self.open_group(size)

    def step_group(self, g, jpeg, seeds=None):
        frames = g["session"]["frames"]
        frames.append(Leaky.T(self.n))
        if self.keep is not None:
            del frames[:-self.keep]
        return {"P1": ([10.0, 10.0, 50.0, 90.0], 0.9)}

    def step(self, state, jpeg):
        self.step_group(state, jpeg)
        return [10.0, 10.0, 50.0, 90.0], 0.9


def test_a_session_over_the_size_limit_restarts_and_is_logged(capsys):
    clock = FakeClock()
    model = Leaky(1024)
    keeper, rings = flaky_keeper(model, clock)
    keeper.state_max_bytes = 20 * 1024
    keeper.step_once()
    tick(keeper, rings, clock, 0.02 * 70)
    assert keeper.state_restarts == 2 and model.opened == 3         # at steps 30 and 60 (30 KiB > 20 KiB each time)
    assert "restarting it from the latest boxes" in capsys.readouterr().out
    flat = Leaky(1024, keep=5)
    clock = FakeClock()
    keeper, rings = flaky_keeper(flat, clock)
    keeper.state_max_bytes = 20 * 1024
    keeper.step_once()
    tick(keeper, rings, clock, 0.02 * 70)
    assert keeper.state_restarts == 0 and flat.opened == 1


def test_the_start_up_self_check_finds_a_leak():
    ok = C.sam_memory_selfcheck(Leaky(4 << 20, keep=18), b"j", [10, 10, 50, 90])
    assert ok["ok"] and len(ok["bytes"]) == C.SAM_SELFCHECK_STEPS and ok["growth"] == 0
    bad = C.sam_memory_selfcheck(Leaky(4 << 20), b"j", [10, 10, 50, 90])
    assert not bad["ok"] and bad["growth"] == 9 * (4 << 20)
    leaky = Leaky(4 << 20)
    one = types.SimpleNamespace(open=leaky.open, step=leaky.step)      # the per-person interface
    assert not C.sam_memory_selfcheck(one, b"j", [10, 10, 50, 90])["ok"]


def test_a_failed_self_check_switches_the_step_cap_on(mv):
    lines = []

    def log(s):      # T250: one argument, as the log of ConfirmStack and of modal_live.load_confirm_stack
        lines.append(s)
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), Leaky(4 << 20))
    assert keeper.session_steps == 0
    assert not mv.sam_selfcheck(keeper, Leaky(4 << 20), keeper.gate, log)["ok"]
    assert keeper.session_steps == C.SAM_SELFCHECK_CAP and "self-check failed" in lines[-1]
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), Leaky(4 << 20, keep=18))
    assert mv.sam_selfcheck(keeper, Leaky(4 << 20, keep=18), keeper.gate, log)["ok"] and keeper.session_steps == 0
    assert "flat over the last" in lines[-1]

    class Broken(Leaky):
        def step_group(self, g, jpeg, seeds=None):
            raise RuntimeError("renamed attribute")
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), Broken(1))
    assert not mv.sam_selfcheck(keeper, Broken(1), keeper.gate, log)["ok"] and keeper.session_steps == C.SAM_SELFCHECK_CAP


def test_sam_steps_hold_the_lock_under_their_own_stage():
    """T246 (C-53): the queued path (a stale frame) and the free-lock path both record under "sam" (the queued one was "background")."""
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    keeper = C.FocusKeeper(C.SessionRings(), gate, Leaky(1), held=H.OFF)      # T266: the lock path (C-47 off)
    assert keeper._take_gate(5.0)
    gate.release_speculative()
    assert keeper._take_gate(0.0)
    gate.release_speculative()
    assert set(waits.summary()) == {"sam"}
