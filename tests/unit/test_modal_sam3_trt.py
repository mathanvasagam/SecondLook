"""T144: pure helpers of scripts/modal_sam3_trt.py. No GPU, no TensorRT, no Modal run."""
import ast
import importlib.util
import os
import pathlib
import sys

import numpy as np
import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    """Imports a script by path with the Modal GPU guard satisfied for the duration of the import (the guard runs at import)."""
    old = os.environ.get("LV_MODAL_GPU_OK")
    os.environ["LV_MODAL_GPU_OK"] = "1"
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if old is None:
            os.environ.pop("LV_MODAL_GPU_OK", None)
        else:
            os.environ["LV_MODAL_GPU_OK"] = old


S = _load("modal_sam3_trt")


def _body(path: pathlib.Path, name: str) -> str:
    """AST dump of the top-level function or class `name` without its docstring."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:] or [ast.Pass()]
            return ast.dump(node)
    raise AssertionError(f"{name} not found in {path.name}")


def test_import_loads_no_torch_or_tensorrt():
    assert "torch_tensorrt" not in sys.modules and "tensorrt" not in sys.modules


@pytest.mark.parametrize("name", ["percentile", "fallback_nodes", "_smi_used", "UsedPeak"])
def test_copies_of_the_vjepa_script(name):
    assert _body(SCRIPTS / "modal_sam3_trt.py", name) == _body(SCRIPTS / "modal_vjepa_trt.py", name)


def test_scale_box_is_a_copy_of_the_confirm_script():
    assert _body(SCRIPTS / "modal_sam3_trt.py", "scale_box") == _body(SCRIPTS / "modal_vjlm_confirm.py", "scale_box")


def test_hf_id_matches_the_confirm_script():
    assert f'HF_SAM3_ID = "{S.HF_SAM3_ID}"' in (SCRIPTS / "modal_vjlm_confirm.py").read_text()


# ---- IoU rule
def _m(*cells, shape=(4, 4)):
    a = np.zeros(shape, bool)
    for y, x in cells:
        a[y, x] = True
    return a


def test_iou_both_empty_is_one():
    assert S.mask_iou(_m(), _m()) == 1.0


def test_iou_one_empty_is_zero():
    assert S.mask_iou(_m(), _m((0, 0))) == 0.0
    assert S.mask_iou(_m((1, 1)), _m()) == 0.0


def test_iou_overlap_and_identity():
    assert S.mask_iou(_m((0, 0), (0, 1)), _m((0, 0), (0, 1))) == 1.0
    assert S.mask_iou(_m((0, 0), (0, 1)), _m((0, 1), (0, 2))) == pytest.approx(1 / 3)
    assert S.mask_iou(_m((0, 0)), _m((3, 3))) == 0.0


def test_iou_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        S.mask_iou(_m(), _m(shape=(2, 2)))


def test_presence_is_non_empty():
    assert S.presence(_m((2, 2))) and not S.presence(_m())


# ---- cadence frame selection
def test_cadence_at_20_fps_takes_every_fifth_frame():
    assert S.cadence_frames(1, 20.0, range(1, 1001), n=5) == [1, 6, 11, 16, 21]


def test_cadence_at_25_fps_and_non_integer_steps():
    # 0.25 s * 25 fps = 6.25 frames: the newest frame at each tick is the floor
    assert S.cadence_frames(1, 25.0, range(1, 1001), n=5) == [1, 7, 13, 19, 26]


def test_cadence_stops_at_the_last_frame_and_at_n():
    assert S.cadence_frames(1, 20.0, range(1, 13), n=10) == [1, 6, 11]
    assert len(S.cadence_frames(1, 20.0, range(1, 10**4))) == S.N_FRAMES == 120


def test_cadence_over_odd_frames_takes_newest_stored():
    # fake folder of odd frames 101-299, as the Volume cut of DanceTrack 0004
    odd = list(range(101, 300, 2))
    assert S.cadence_frames(101, 20.0, odd, n=6) == [101, 105, 111, 115, 121, 125]
    full = S.cadence_frames(101, 20.0, odd)
    assert set(full) <= set(odd) and len(full) == len(set(full)) and full[-1] <= 299


def test_cadence_skips_repeated_frames():
    # 1.25 frames per tick over frames every 4: ticks would repeat, repeats are dropped
    assert S.cadence_frames(0, 5.0, [0, 4, 8], n=20) == [0, 4, 8]


def test_cadence_rejects_bad_rates():
    with pytest.raises(ValueError):
        S.cadence_frames(1, 0.0, [1])


def test_parse_frame_rate():
    assert S.parse_frame_rate("[Sequence]\nname=0004\nframeRate=20\nseqLength=1000\n") == 20.0
    assert S.parse_frame_rate("frameRate = 25") == 25.0
    assert S.parse_frame_rate("") == S.DEFAULT_FPS
    assert S.parse_frame_rate("frameRate=abc") == S.DEFAULT_FPS
    assert S.parse_frame_rate("frameRate=0") == S.DEFAULT_FPS


# ---- per-object summary and gate
FR = [1, 6, 11, 16]


def test_object_summary_worst_first_below_and_mean():
    s = S.object_summary([1.0, 0.99, 0.90, 0.80], [True] * 4, [True] * 4, FR)
    assert s["worst_iou"] == 0.80 and s["worst_frame"] == 16
    assert s["first_frame_below"] == 11 and s["n_below"] == 2
    assert s["mean_iou"] == pytest.approx(0.9225) and s["presence_mismatch_frames"] == []


def test_object_summary_none_below_and_threshold_is_inclusive():
    s = S.object_summary([1.0, 0.95], [True, True], [True, True], [1, 6])
    assert s["first_frame_below"] is None and s["n_below"] == 0


def test_object_summary_presence_mismatch_frames():
    s = S.object_summary([1.0, 1.0, 0.0], [True, False, True], [True, True, False], [1, 6, 11])
    assert s["presence_mismatch_frames"] == [6, 11]


def test_object_summary_divergence_and_carry_forward():
    s = S.object_summary([1.0, 0.90, 0.97, 0.80], [True] * 4, [True] * 4, FR)
    assert s["first_frame_diverged"] == 6 and s["worst_iou_after_diverged"] == 0.80
    s = S.object_summary([1.0, 0.97, 0.99, 0.94], [True] * 4, [True] * 4, FR)    # 0.94 is the first one beyond 0.05
    assert s["first_frame_diverged"] == 16 and s["worst_iou_after_diverged"] is None
    s = S.object_summary([1.0, 0.95, 0.96], [True] * 3, [True] * 3, [1, 6, 11])   # exactly 0.05 apart is not a divergence
    assert s["first_frame_diverged"] is None and s["worst_iou_after_diverged"] is None


def test_repeat_arm_is_second_reported_not_gated():
    assert S.ARMS[1] == S.REPEAT_ARM == "reference_repeat" and S.ARM_SETUP[S.REPEAT_ARM] == S.ARM_SETUP[S.ARMS[0]]
    arms = {S.REPEAT_ARM: {"objects": {"P1": _obj(0.5)}}, "b": {"objects": {"P1": _obj()}}}
    rep = S.make_report("s", {}, FR, 20.0, 1, {}, arms, 1.0)
    assert rep["gates"] == {"b": True} and rep["all_gates_pass"] is True
    lines = S.gate_lines(rep)
    assert lines[0].startswith("reference_repeat: worst IoU 0.5000") and lines[0].endswith("not gated")
    assert "pairs < 0.95: 1" in lines[0] and lines[1].endswith("PASS")


def test_numerics_are_the_configured_values():
    torch = pytest.importorskip("torch")
    got = S.set_numerics()
    assert got == {"cudnn_deterministic": S.CUDNN_DETERMINISTIC, "cudnn_allow_tf32": S.ALLOW_TF32, "matmul_allow_tf32": S.ALLOW_TF32}
    assert torch.backends.cudnn.deterministic is S.CUDNN_DETERMINISTIC


def test_object_summary_rejects_empty_or_ragged_input():
    with pytest.raises(ValueError):
        S.object_summary([], [], [], [])
    with pytest.raises(ValueError):
        S.object_summary([1.0], [True, True], [True], [1])


def _obj(worst=1.0, mismatch=()):
    return {"worst_iou": worst, "presence_mismatch_frames": list(mismatch), "n_below": int(worst < 0.95), "worst_iou_after_diverged": None}


def test_gate_passes_when_every_object_is_at_or_above_threshold_with_same_presence():
    assert S.arm_passes({"P1": _obj(0.95), "P2": _obj(1.0)})


def test_gate_fails_on_low_iou_or_presence_or_no_objects():
    assert not S.arm_passes({"P1": _obj(0.9499), "P2": _obj()})
    assert not S.arm_passes({"P1": _obj(1.0, [6])})
    assert not S.arm_passes({})


def test_report_gate_per_arm_and_all():
    arms = {"a": {"objects": {"P1": _obj()}}, "b": {"objects": {"P1": _obj(0.5)}}}
    rep = S.make_report("s", {}, FR, 20.0, 1, {}, arms, 1.0)
    assert rep["gates"] == {"a": True, "b": False} and rep["all_gates_pass"] is False and rep["n_frames"] == 4
    assert [ln.endswith("PASS") for ln in S.gate_lines(rep)] == [True, False]
    assert S.make_report("s", {}, FR, 20.0, 1, {}, {"a": arms["a"]}, 1.0)["all_gates_pass"] is True
    assert S.make_report("s", {}, FR, 20.0, 1, {}, {}, 1.0)["all_gates_pass"] is False


# ---- fallback check
def test_fallback_check_flags_pytorch_nodes():
    nodes = [("placeholder", "x", "x"), ("call_module", "_run_on_acc_0", "TorchTensorRTModule"),
             ("call_function", "getitem", "<built-in function getitem>"), ("output", "output", "output")]
    assert S.fallback_nodes(nodes) == []
    assert S.fallback_nodes(nodes + [("call_function", "add", "aten.add.Tensor"), ("call_module", "m", "Linear"),
                                     ("call_method", "view", "view")]) == ["add", "m", "view"]


def test_check_build_and_record():
    assert S.check_build([]) == []
    assert "2 node(s)" in S.check_build(["a", "b"])[0]
    assert S.build_record({}, 1.0, 10, [], 1, (1, 3, 1008, 1008), 5, [[1]])["ok"] is True
    assert S.build_record({}, 1.0, 10, ["a"], 0, (1, 3, 1008, 1008), None, [])["ok"] is False


def test_stage_stats_and_shapes():
    st = S.stage_stats([1.0, 2.0, 3.0, 4.0])
    assert st["p50"] == 2.5 and st["min"] == 1.0 and st["max"] == 4.0 and st["n"] == 4
    assert S.ENCODER_INPUT == (1, 3, 1008, 1008) and S.ARMS[0] == "reference" and set(S.ARM_SETUP) == set(S.ARMS)


# ---- load_clip on a clip cut that starts at frame 101
def test_load_clip_starts_at_first_frame_present(tmp_path, monkeypatch):
    from PIL import Image
    (tmp_path / "img1").mkdir()
    for f in range(101, 300):
        Image.new("RGB", (64, 32)).save(tmp_path / "img1" / f"{f:08d}.jpg")
    rows = [f"{f},{i},{10 * i},5,20,30,1,1,1" for f in range(101, 300) for i in range(1, 6)]
    rows += ["1,9,0,0,1,1,1,1,1"]  # a GT row for a frame with no image must not set the start
    (tmp_path / "gt.txt").write_text("\n".join(rows) + "\n")
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nframeRate=20\n")
    monkeypatch.setattr(S, "CLIP_DIR", str(tmp_path))
    clip = S.load_clip()
    assert clip["frames"][0] == 101 and clip["frames"][1] == 106
    assert len(clip["frames"]) == len(clip["jpegs"]) == 40 and clip["frames"][-1] <= 299
    assert clip["ids"] == [5, 4, 3, 2] and clip["boxes"][5] == [50, 5, 70, 35]
    rep = S.make_report("s", {}, clip["frames"], clip["fps"], 4, {}, {}, 1.0)
    assert (rep["first_frame"], rep["last_frame"], rep["n_frames"]) == (101, clip["frames"][-1], 40)


def test_fp32_transposed_convs_cast_in_and_out_and_leave_others():
    torch = pytest.importorskip("torch")

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.neck = torch.nn.Sequential(torch.nn.Conv2d(2, 2, 1), torch.nn.ConvTranspose2d(2, 2, 2, stride=2))

    m = Toy().to(torch.bfloat16)
    conv_before = m.neck[0]
    assert S.fp32_transposed_convs(m) == ["neck.1"]
    assert m.neck[0] is conv_before and m.neck[0].weight.dtype == torch.bfloat16
    inner = m.neck[1].inner
    assert isinstance(inner, torch.nn.ConvTranspose2d)
    assert inner.weight.dtype == torch.float32 and inner.bias.dtype == torch.float32
    seen = []
    inner.register_forward_hook(lambda mod, i, o: seen.append((i[0].dtype, o.dtype)))
    y = m.neck[1](torch.zeros(1, 2, 3, 3, dtype=torch.bfloat16))
    assert seen == [(torch.float32, torch.float32)] and y.dtype == torch.bfloat16 and y.shape == (1, 2, 6, 6)


def test_trt_error_lines_keep_the_node_name():
    lines = ["ok", "Could not find any implementation for node {ForeignNode[a...b]}", "Could not infer output types for operation: x/convolution_5"]
    assert S.trt_error_lines(lines) == lines[1:]


# ---- T149: tracking accuracy against the GT boxes
def _box_mask(x0, y0, x1, y1, shape=(10, 10)):
    a = np.zeros(shape, bool)
    a[y0:y1, x0:x1] = True
    return a


def test_mask_to_xyxy_is_a_copy_of_the_confirm_script():
    assert _body(SCRIPTS / "modal_sam3_trt.py", "mask_to_xyxy") == _body(SCRIPTS / "modal_vjlm_confirm.py", "mask_to_xyxy")


def test_box_iou_toy_boxes():
    assert S.box_iou([0, 0, 2, 2], [0, 0, 2, 2]) == 1.0
    assert S.box_iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    assert S.box_iou([0, 0, 1, 1], [5, 5, 6, 6]) == 0.0
    assert S.box_iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_gt_summary_hits_and_mean():
    masks = [_box_mask(0, 0, 4, 4), _box_mask(0, 0, 4, 4), _box_mask(6, 6, 10, 10)]
    gt = [[0, 0, 4, 4], [0, 0, 4, 8], [0, 0, 4, 4]]
    s = S.gt_summary(masks, gt)
    assert s["hits"] == 2 and s["n_compared"] == 3 and s["n_no_mask"] == 0 and s["n_skipped"] == 0
    assert s["mean_box_iou"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_gt_summary_scales_mask_box_to_client_pixels():
    m = _box_mask(2, 3, 6, 9, shape=(12, 640))
    k = S.client_scale(1920, m)
    assert k == 3.0
    s = S.gt_summary([m], [[6, 9, 18, 27]], scale=k)
    assert s["mean_box_iou"] == 1.0 and s["hits"] == 1


def test_gt_summary_threshold_is_inclusive():
    assert S.gt_summary([_box_mask(0, 0, 4, 4)], [[0, 0, 4, 8]])["hits"] == 1


def test_gt_summary_skips_frames_without_gt():
    s = S.gt_summary([_box_mask(0, 0, 4, 4), _box_mask(0, 0, 4, 4)], [None, [0, 0, 4, 4]])
    assert s["n_skipped"] == 1 and s["n_compared"] == 1 and s["hits"] == 1 and s["mean_box_iou"] == 1.0


def test_gt_summary_empty_mask_counts_as_miss_and_no_mask():
    s = S.gt_summary([_box_mask(0, 0, 0, 0), _box_mask(0, 0, 4, 4)], [[0, 0, 4, 4], [0, 0, 4, 4]])
    assert s["n_no_mask"] == 1 and s["hits"] == 1 and s["mean_box_iou"] == 0.5


def test_gt_summary_empty_mask_without_gt_is_not_counted_as_no_mask():
    s = S.gt_summary([_box_mask(0, 0, 0, 0)], [None])
    assert s["n_no_mask"] == 0 and s["n_skipped"] == 1 and s["mean_box_iou"] is None


def test_gt_summary_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        S.gt_summary([_box_mask(0, 0, 4, 4)], [])


def test_gt_objects_pairs_each_mask_with_its_own_gt_id():
    ids = [3, 2, 1, 0]  # load_clip order; the session (and the masks) are in sorted P-label order
    assert S.mask_order(ids) == [0, 1, 2, 3]
    boxes = {0: (0, 0, 2, 2), 1: (2, 2, 4, 4), 2: (4, 4, 6, 6), 3: (6, 6, 8, 8)}
    frame = [_box_mask(*boxes[i], shape=(8, 8)) for i in S.mask_order(ids)]
    gt = {i: [list(boxes[i])] for i in ids}
    objs = S.gt_objects([frame], gt, ids)
    assert set(objs) == {"P0", "P1", "P2", "P3"}
    assert all(s["hits"] == 1 and s["mean_box_iou"] == 1.0 for s in objs.values())


def test_gt_total_and_line():
    a = S.gt_summary([_box_mask(0, 0, 4, 4)], [[0, 0, 4, 4]])
    b = S.gt_summary([_box_mask(0, 0, 0, 0), _box_mask(0, 0, 4, 4)], [[0, 0, 4, 4], None])
    t = S.gt_total({"P1": a, "P2": b})
    assert t == {"hits": 1, "n_compared": 2, "mean_box_iou": 0.5, "n_no_mask": 1, "n_skipped": 1}
    assert "hits (box IoU >= 0.5) 1/2" in S.gt_line(t) and "skipped (no GT box) 1" in S.gt_line(t)
    assert "n/a" in S.gt_line(S.gt_total({"P1": S.gt_summary([], [])}))


# ---- T158: LV_TRT_GPU and the engine folder per GPU
def _load_with_gpu(monkeypatch, value):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    if value is None:
        monkeypatch.delenv("LV_TRT_GPU", raising=False)
    else:
        monkeypatch.setenv("LV_TRT_GPU", value)
    spec = importlib.util.spec_from_file_location("modal_sam3_trt_t158", SCRIPTS / "modal_sam3_trt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["gpu_choice", "gpu_record", "write_gpu_record"])
def test_gpu_helpers_are_copies_of_the_vjepa_script(name):
    assert _body(SCRIPTS / "modal_sam3_trt.py", name) == _body(SCRIPTS / "modal_vjepa_trt.py", name)


def test_gpu_tags_are_those_of_the_vjepa_script():
    assert S.GPU_TAGS == {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}
    node = next(n for n in ast.parse((SCRIPTS / "modal_vjepa_trt.py").read_text()).body
                if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "GPU_TAGS" for t in n.targets))
    assert ast.literal_eval(node.value) == S.GPU_TAGS


def test_lv_trt_gpu_picks_the_modal_gpu(monkeypatch):
    assert _load_with_gpu(monkeypatch, None).GPU == "A10" and _load_with_gpu(monkeypatch, "").GPU == "A10"
    assert _load_with_gpu(monkeypatch, "L40S").GPU == "L40S"
    assert _load_with_gpu(monkeypatch, "A100-40GB").GPU == "A100-40GB"
    for bad in ("T4", "A100", "a10"):
        with pytest.raises(ValueError, match="LV_TRT_GPU"):
            _load_with_gpu(monkeypatch, bad)


def test_the_engine_goes_to_a_folder_per_gpu_and_a10_reads_the_flat_one(monkeypatch, tmp_path):
    m = _load_with_gpu(monkeypatch, "L40S")
    monkeypatch.setattr(m, "ENGINE_DIR", str(tmp_path))
    assert m.engine_dir() == tmp_path / "l40s" and m.engine_dir("A100-40GB") == tmp_path / "a100-40"
    assert m.engine_path() == tmp_path / "l40s" / m.ENGINE_FILE
    (tmp_path / m.ENGINE_FILE).write_bytes(b"x")                                    # the first build, flat
    assert m.engine_path() == tmp_path / "l40s" / m.ENGINE_FILE and m.engine_path("A100-40GB") == tmp_path / "a100-40" / m.ENGINE_FILE
    assert m.engine_path("A10") == tmp_path / m.ENGINE_FILE
    with pytest.raises(FileNotFoundError, match="LV_TRT_GPU=L40S"):
        m._engine_path()
    (tmp_path / "a10").mkdir()
    (tmp_path / "a10" / m.ENGINE_FILE).write_bytes(b"y")
    assert m.engine_path("A10") == tmp_path / "a10" / m.ENGINE_FILE
