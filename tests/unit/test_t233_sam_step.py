"""T233 arm A3 of scripts/modal_sam3_trt.py (`step_bench`): the lock sections, the noise-floor gate, the compile wrapper, and the timed
step with a fake tracker and a fake torch (no GPU, no TensorRT, no Modal run)."""
import contextlib
import io
import os
import pathlib
import sys
import types

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))


def test_the_file_imports_without_the_gpu_flag(monkeypatch):
    """T233: the guard moved into the local entrypoints, so `import modal_sam3_trt` works for the acceptance import check."""
    import importlib
    monkeypatch.delenv("LV_MODAL_GPU_OK", raising=False)
    sys.modules.pop("modal_sam3_trt", None)
    mod = importlib.import_module("modal_sam3_trt")
    assert hasattr(mod, "_step_bench_body") and os.environ.get("LV_MODAL_GPU_OK") is None
    with pytest.raises(RuntimeError):
        mod._step_bench_body(False, "x")      # the container body still refuses without the flag


import modal_sam3_trt as S


def test_lock_sections_of_the_arms():
    parts = {"decode": 0.004, "prep": 0.003, "model": 0.040, "post": 0.006, "box_outline": 0.002}
    assert S.lock_section(parts, "a") == pytest.approx(0.055)
    assert S.lock_section(parts, "b") == pytest.approx(0.043) == S.lock_section(parts, "c")
    assert S.STEP_ARMS == ("a", "a_repeat", "b", "c")


def summ(worst, mism=()):
    return {"worst_iou": worst, "presence_mismatch_frames": list(mism)}


def test_floor_gate_uses_the_noise_floor_when_it_is_below_the_gate():
    floor = {"P1": summ(0.90), "P2": summ(0.99, [7])}
    g = S.floor_gate({"P1": summ(0.91), "P2": summ(0.96, [7])}, floor)
    assert g["pass"] and g["objects"]["P1"]["gate"] == 0.90 and g["objects"]["P2"]["gate"] == S.IOU_GATE
    assert not S.floor_gate({"P1": summ(0.89), "P2": summ(0.99)}, floor)["pass"]               # below the floor
    assert not S.floor_gate({"P1": summ(0.95), "P2": summ(0.99, [7, 8])}, floor)["pass"]       # more presence mismatches
    assert not S.floor_gate({}, floor)["pass"]


def test_compare_masks_labels_in_mask_order():
    a = np.zeros((2, 4, 4), bool)
    a[0, :2] = True
    a[1, 2:] = True
    b = a.copy()
    b[1, 3:] = False
    objs = S.compare_masks([a, a], [a, b], S.mask_order([12, 3]), [1, 2])
    assert list(objs) == ["P12", "P3"]      # "P12" < "P3" as strings: mask 0 is person 12
    assert objs["P12"]["worst_iou"] == 1.0 and objs["P3"]["worst_iou"] == pytest.approx(0.5)


def test_compile_tracker_wraps_present_modules_only():
    model = types.SimpleNamespace(mask_decoder=lambda x: x, memory_attention=lambda x: x, prompt_encoder=lambda x: x)

    def fake_compile(m, dynamic=False):
        if m is model.prompt_encoder:
            raise RuntimeError("no")
        return ("compiled", m)
    r = S.compile_tracker(model, fake_compile)
    assert r["compiled"] == ["mask_decoder", "memory_attention"] and r["absent"] == ["memory_encoder"]
    assert "prompt_encoder" in r["errors"] and model.mask_decoder[0] == "compiled"


class FakeTensor:
    def __init__(self, arr):
        self.arr = arr

    def to(self, *a, **k):
        return self

    def cpu(self):
        return self.arr


def fake_tracker(log, lock_of):
    def model(inference_session, frame):
        log.append(("model", lock_of().locked()))
        return types.SimpleNamespace(pred_masks="raw")

    def post(masks, original_sizes):
        log.append(("post", lock_of().locked()))
        h, w = original_sizes[0]
        m = np.zeros((2, h, w), bool)
        m[:, : h // 2] = True
        return [FakeTensor(m)]
    proc = types.SimpleNamespace(init_video_session=lambda **k: {"s": 1}, add_inputs_to_inference_session=lambda **k: None,
                                 post_process_masks=post)
    return types.SimpleNamespace(model=model, processor=proc, params={}, dev="cuda", dtype="bf16",
                                 open=lambda size: {"session": None, "size": size, "people": [], "n": 0})


def jpeg(w=32, h=24):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(b, "JPEG")
    return b.getvalue()


@pytest.mark.parametrize("arm, inside", [("a", {"model": True, "post": True, "outline": True}),
                                         ("b", {"model": True, "post": False, "outline": False})])
def test_part_step_holds_the_lock_only_around_the_arms_parts(monkeypatch, arm, inside):
    monkeypatch.setattr(S, "gpu_pixel_values", lambda rgb, params: FakeTensor(rgb))
    log: list = []
    ps = S.PartStep.__new__(S.PartStep)
    ps.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None), no_grad=contextlib.nullcontext,
                                     tensor=lambda x: x)
    import threading
    ps.lock = threading.Lock()
    ps.t = fake_tracker(log, lambda: ps.lock)
    ps.outline = lambda m, k: log.append(("outline", ps.lock.locked()))
    clip = {"size": [32, 24], "jpegs": [jpeg(), jpeg()], "boxes": {1: [0, 0, 10, 10], 2: [5, 5, 20, 20]}}
    masks, times = S.step_replay(ps, clip, [1, 2], arm)
    assert len(masks) == 2 and masks[0].shape == (2, 24, 32)
    seen = {k: v for k, v in log[:4]}
    assert seen == inside
    assert not ps.lock.locked()
    t = times[1]
    assert set(t) == {*S.STEP_PARTS, "lock", "total"} and t["lock"] <= t["total"]
    stats = S.part_stats(times, warm=0)
    assert stats["lock"]["n"] == 2
    assert S.part_stats(times, warm=5) == {}
