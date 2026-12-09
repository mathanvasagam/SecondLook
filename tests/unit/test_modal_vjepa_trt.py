"""T136: pure helpers of scripts/modal_vjepa_trt.py. No GPU, no TensorRT, no Modal run."""
import ast
import importlib.util
import math
import os
import pathlib
import sys

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
CONFIRM = SCRIPTS / "modal_vjlm_confirm.py"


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


T = _load("modal_vjepa_trt")
CONFIRM_MOD = _load("modal_vjlm_confirm")
COPIED_FUNCTIONS = ("select_indices", "slot_frames", "preprocess_frames", "direct_frames", "shared_scores", "percentile")
COPIED_CONSTANTS = ("SPAN_S", "OPTIONS", "IMAGENET_MEAN", "IMAGENET_STD", "NUM_FRAMES", "IMAGE_SIZE")


def _tree(path):
    return ast.parse(pathlib.Path(path).read_text())


def _func(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _const(tree, name):
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets))
    return ast.literal_eval(node.value)


def test_no_gpu_libraries_at_load():
    assert "tensorrt" not in sys.modules and "torch_tensorrt" not in sys.modules


@pytest.mark.parametrize("name", COPIED_FUNCTIONS)
def test_copied_function_matches_confirm_script(name):
    assert ast.dump(_func(_tree(T.__file__), name)) == ast.dump(_func(_tree(CONFIRM), name))


@pytest.mark.parametrize("name", COPIED_CONSTANTS)
def test_copied_constant_matches_confirm_script(name):
    assert _const(_tree(T.__file__), name) == _const(_tree(CONFIRM), name)


@pytest.mark.parametrize("n", [1, 7, 20, 31, 32, 33, 40, 120])
def test_frame_sampling_is_the_confirm_scripts(n):
    pytest.importorskip("torch")
    ref_idx, ref_t = CONFIRM_MOD.select_indices(n, 2.0)
    idx, ft = T.select_indices(n, 2.0)
    assert list(idx) == list(ref_idx) and ft.tolist() == ref_t.tolist()
    assert len(idx) == 32 and idx.min() >= 0 and idx.max() <= n - 1


def test_gpu_preprocess_arithmetic_equals_cpu_preprocess():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    for h, w in ((480, 640), (384, 384), (360, 640)):
        raw = torch.randint(0, 256, (32, 3, h, w), generator=g, dtype=torch.uint8)
        cpu = T.preprocess_frames(raw.permute(1, 0, 2, 3).float() / 255)
        assert (T.preprocess_gpu(raw) - cpu).abs().max().item() < 1e-6
        assert tuple(cpu.shape) == (3, 32, 384, 384)


def test_gate_logic():
    assert T.gate(0.125, 0) and T.gate(0.0, 0)
    assert not T.gate(0.1251, 0)
    assert not T.gate(0.0, 1)


def test_logit_error_and_flips_at_cutoff():
    ref = [[2.0, 0.0], [0.0, 3.0]]                      # p_yes 0.88, 0.047
    assert T.logit_error(ref, ref) == 0.0
    assert T.logit_error(ref, [[2.1, 0.0], [0.0, 2.5]]) == pytest.approx(0.5)
    assert T.count_flips(ref, ref, 0.8) == 0
    assert T.count_flips(ref, [[1.0, 0.0], [0.0, 3.0]], 0.8) == 1       # p_yes 0.73 falls under 0.8
    assert T.p_yes_of([0.0, 0.0]) == pytest.approx(0.5)


def test_arm_names_cover_the_t140_arms():
    assert len(set(T.ARM_NAMES)) == len(T.ARM_NAMES) and set(T.ARM_INPUTS) == set(T.ARM_NAMES)
    for n in ("cpu_prep+trt_enc", "cpu_decode+gpu_resize+eager_enc", "cpu_decode+gpu_resize+trt_enc"):
        assert n in T.ARM_NAMES
    assert T.ARM_INPUTS["cpu_prep+trt_enc"] == ("cpu", True)
    assert T.ARM_INPUTS["cpu_decode+gpu_resize+eager_enc"] == ("cdgr", False)
    assert T.ARM_INPUTS[T.ARM_NAMES[0]] == ("cpu", False)


def test_precision_names_and_files():
    assert T.PRECISIONS == ("fp16", "bf16", "fp16_fp32acc", "fp8")      # T296: + fp8
    assert T.engine_file("fp16") == "encoder_fp16.pt2"
    engines = {T.engine_file(p) for p in T.PRECISIONS}
    records = {T.record_file(p) for p in T.PRECISIONS}
    assert len(engines) == 4 and len(records) == 4 and not engines & records
    assert T.record_file("bf16") == "build_record_bf16.json"
    for bad in ("fp32", "", "FP16", "bf16 "):
        for fn in (T.check_precision, T.engine_file, T.record_file, T.precision_spec):
            with pytest.raises(ValueError):
                fn(bad)


def test_precision_spec_arguments():
    assert T.precision_spec("fp16") == {"model": "fp16", "dtype": "float16", "compile": {}}      # the M105 build, unchanged
    bf = T.precision_spec("bf16")
    assert bf["model"] == "bf16" and bf["dtype"] == "bfloat16" and bf["compile"]["enabled_precisions"] == ("bfloat16",)
    acc = T.precision_spec("fp16_fp32acc")
    assert acc["model"] == "fp16" and acc["dtype"] == "float16" and acc["compile"]["use_fp32_acc"] is True
    assert acc["compile"]["enabled_precisions"] == ("float16",) and acc["compile"]["use_explicit_typing"] is True
    assert "use_fp32_acc" not in bf["compile"]


def test_parity_arms_use_cpu_decode_gpu_resize_for_tensorrt():
    assert T.PARITY_ARMS[0] == T.ARM_NAMES[0]
    assert [T.ARM_INPUTS[a] for a in T.PARITY_ARMS] == [("cpu", False), ("cdgr", False), ("cdgr", True)]


def test_error_counting_and_cutoff_distance():
    ref = [[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]]            # p_yes 0.881, 0.047, 0.5
    other = [[2.0, 0.0], [0.0, 2.8], [1.0, 1.5]]
    errs = T.pair_errors(ref, other)
    assert errs == pytest.approx([0.0, 0.2, 0.5])
    assert T.count_above(errs) == 2 and T.count_above(errs, 0.3) == 1 and T.count_above(errs, 0.5) == 0     # strictly above
    assert T.min_cutoff_distance(ref, 0.8) == pytest.approx(T.p_yes_of(ref[0]) - 0.8)
    st = T.arm_stats(ref, other, 0.8)
    assert st["n_pairs"] == 3 and st["n_err_above_tol"] == 2 and st["max_abs_logit_err"] == pytest.approx(0.5)
    assert st["flips"] == 0 and st["min_ref_p_yes_distance_to_cutoff"] == pytest.approx(0.0808, abs=1e-3)


def test_gate_lines_show_the_error_count():
    arms = {T.ARM_NAMES[1]: {"max_abs_logit_err": 0.2, "flips": 0, "n_err_above_tol": 3, "n_pairs": 150}}
    rep = T.make_report("s", "A10", {}, 0.8, 30, 5, {}, {}, arms, 1.0)
    assert "3/150" in T.gate_lines(rep)[0]


def test_worst_token_and_window_summary():
    cos = [1.0] * T.N_TOKENS
    cos[T.TOKENS_PER_SLOT * 3 + 5] = 0.27
    w = T.worst_token(cos)
    assert w["token"] == 1733 and w["slot"] == 3 and w["slot_token_range"] == [1728, 2303] and w["cosine"] == 0.27
    a = {"window": "a@1.0s", "cosine_min": 0.9, "cosine_mean": 0.99, "relative_l2": 0.05, "worst": T.worst_token([0.9, 1.0])}
    b = {"window": "b@2.0s", "cosine_min": 0.27, "cosine_mean": 0.95, "relative_l2": 0.21, "worst": w}
    s = T.summarise_windows([a, b])
    assert s["cosine_min"] == 0.27 and s["worst_window"] == "b@2.0s" and s["worst_token"]["token"] == 1733
    assert s["relative_l2_max"] == 0.21 and s["cosine_mean"] == pytest.approx(0.97)


def test_overflow_check_flags_inf_nan_and_large_values():
    torch = pytest.importorskip("torch")
    clean = torch.tensor([1.0, -59999.0, 0.5])
    c = T.overflow_check(clean)
    assert c["n_nonfinite"] == 0 and c["n_above_limit"] == 0 and c["max_abs_finite"] == 59999.0
    assert not T.overflow_flag([c])
    big = T.overflow_check(torch.tensor([60001.0, -61000.0, 2.0]))
    assert big["n_above_limit"] == 2 and big["n_nonfinite"] == 0 and T.overflow_flag([c, big])
    bad = T.overflow_check(torch.tensor([float("inf"), float("nan"), 3.0], dtype=torch.float16))
    assert bad["n_nonfinite"] == 2 and bad["n_above_limit"] == 1 and bad["max_abs_finite"] == 3.0
    assert T.overflow_flag([bad])
    assert not T.overflow_flag([])


def test_encoder_compare_identical_and_scaled():
    torch = pytest.importorskip("torch")
    r = torch.randn(1, 8, 4, generator=torch.Generator().manual_seed(1))
    same = T.encoder_compare(r, r)
    assert same["cosine_min"] == pytest.approx(1.0) and same["relative_l2"] == 0.0
    flipped = T.encoder_compare(r, -r)
    assert flipped["cosine_min"] == pytest.approx(-1.0) and flipped["relative_l2"] == pytest.approx(2.0)


def test_cpu_decode_then_gpu_resize_equals_the_cpu_path_on_cpu():
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    rng = np.random.default_rng(0)
    jpegs = [cv2.imencode(".jpg", rng.integers(0, 256, (96, 128, 3), dtype=np.uint8))[1].tobytes() for _ in range(40)]
    times = [k / 10 for k in range(40)]
    raw, _, idx = T.cpu_decode_frames(jpegs, times)
    assert raw.dtype == torch.uint8 and tuple(raw.shape) == (32, 3, 96, 128)
    video, _, idx2 = T.cpu_decode_gpu_resize(jpegs, times, device="cpu")
    ref, _, idx3 = T.direct_frames(jpegs, times)
    assert idx == idx2 == idx3 and (video - ref).abs().max().item() < 1e-5


def test_cutoff_is_the_live_min_p():
    assert T.live_cutoff() == pytest.approx(0.8)


def test_report_fields_and_gates():
    arms = {T.ARM_NAMES[1]: {"max_abs_logit_err": 0.01, "flips": 0}, T.ARM_NAMES[2]: {"max_abs_logit_err": 0.2, "flips": 0}}
    rep = T.make_report("s", "A10", {"torch": "2.14.0"}, 0.8, 30, 5, {}, {}, arms, 12.0)
    assert set(rep) == set(T.REPORT_FIELDS)
    assert rep["gates"] == {T.ARM_NAMES[1]: True, T.ARM_NAMES[2]: False} and rep["all_gates_pass"] is False
    lines = T.gate_lines(rep)
    assert len(lines) == 2 and "PASS" in lines[0] and "FAIL" in lines[1]
    ok = T.make_report("s", "A10", {}, 0.8, 30, 5, {}, {}, {T.ARM_NAMES[1]: arms[T.ARM_NAMES[1]]}, 1.0)
    assert ok["all_gates_pass"] is True
    assert T.make_report("s", "A10", {}, 0.8, 0, 0, {}, {}, {}, 0.0)["all_gates_pass"] is False


def test_fallback_layers_fail_the_build():
    all_trt = [("placeholder", "x", "x"), ("call_module", "_run_on_acc_0", "TorchTensorRTModule"),
               ("call_function", "getitem", "<built-in function getitem>"), ("output", "output", "output")]
    assert T.fallback_nodes(all_trt) == []
    assert T.check_build([], []) == []
    mixed = [*all_trt, ("call_module", "_run_on_gpu_1", "GraphModule"), ("call_function", "add", "aten.add.Tensor")]
    fb = T.fallback_nodes(mixed)
    assert fb == ["_run_on_gpu_1", "add"]
    why = T.check_build(fb, [])
    assert len(why) == 1 and "fall back to PyTorch" in why[0]
    rec = T.build_record({}, 1.0, 10, fb, 1, (1, 3, 32, 384, 384), [], None, T.MODEL_REVISION)
    assert rec["ok"] is False and rec["layers_not_in_tensorrt"] == fb and rec["revision_matches_pin"] is True


def test_materialised_attention_is_rejected():
    n = T.N_TOKENS
    assert n == 9216
    assert T.attention_materialised([(1, 16, n, 64), (1, n, 1024)]) == []
    wide = T.attention_materialised([(1, 16, n, 64), (1, 4, n, n)])
    assert wide == [(1, 4, n, n)]
    assert "materialised" in T.check_build([], wide)[0]
    rec = T.build_record({}, 1.0, 10, [], 1, (1, 3, 32, 384, 384), wide, None, None)
    assert rec["ok"] is False and rec["revision_matches_pin"] is False


def test_build_record_fields():
    rec = T.build_record({"torch": "2.14.0"}, 41.234, 900, [], 1, (1, 3, 32, 384, 384), [], 123, T.MODEL_REVISION)
    for k in ("versions", "build_seconds", "workspace_cap_gib", "layer_count_exported_graph", "layers_not_in_tensorrt", "bridge"):
        assert k in rec
    assert rec["ok"] is True and rec["workspace_cap_gib"] == T.WORKSPACE_GIB and rec["build_seconds"] == 41.2


def test_stage_stats_and_window_starts():
    s = T.stage_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["p50"] == 3.0 and s["p95"] == pytest.approx(4.8) and s["n"] == 5
    starts = T.window_starts(20.0)
    assert len(starts) == 3 and all(0 <= t <= 18.0 for t in starts) and starts == sorted(starts)
    assert T.window_starts(1.0) == [0.0, 0.0, 0.0]
    assert math.isfinite(T.N_TOKENS)


def test_gpu_guard_refuses_without_flag():
    with pytest.raises(RuntimeError):
        T.require_gpu_ok(False)
    T.require_gpu_ok(True)


def test_captured_encoder_input_is_contiguous():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = torch.nn.Identity()

        def encode_video(self, video, ftimes):
            return self.vision_encoder(video.permute(0, 2, 1, 3))      # a non-contiguous view

    video = torch.zeros(2, 3, 4, 5)
    args, kwargs, out = T._capture_encoder_call(Model(), video, None)
    assert len(args) == 1 and args[0].is_contiguous() and tuple(args[0].shape) == (2, 4, 3, 5)
    assert not out.is_contiguous() and not kwargs


# ---- T158: LV_TRT_GPU and the engine folder per GPU
def _load_with_gpu(monkeypatch, value):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    if value is None:
        monkeypatch.delenv("LV_TRT_GPU", raising=False)
    else:
        monkeypatch.setenv("LV_TRT_GPU", value)
    spec = importlib.util.spec_from_file_location("modal_vjepa_trt_t158", SCRIPTS / "modal_vjepa_trt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lv_trt_gpu_picks_the_modal_gpu(monkeypatch):
    assert _load_with_gpu(monkeypatch, None).GPU == "A10" and _load_with_gpu(monkeypatch, "").GPU == "A10"
    assert _load_with_gpu(monkeypatch, "L40S").GPU == "L40S"
    assert _load_with_gpu(monkeypatch, "A100-40GB").GPU == "A100-40GB"
    for bad in ("T4", "A100", "a10", "A10G"):
        with pytest.raises(ValueError, match="LV_TRT_GPU"):
            _load_with_gpu(monkeypatch, bad)
    assert T.GPU == "A10"                                          # the default of the shipped module


def test_engines_go_to_a_folder_per_gpu(monkeypatch, tmp_path):
    m = _load_with_gpu(monkeypatch, "L40S")
    monkeypatch.setattr(m, "ENGINE_DIR", str(tmp_path))
    assert m.engine_dir() == tmp_path / "l40s" and m.engine_dir("A100-40GB") == tmp_path / "a100-40" and m.engine_dir("A10") == tmp_path / "a10"
    assert m.engine_path("bf16") == tmp_path / "l40s" / "encoder_bf16.pt2"
    assert m.engine_path("fp16", "A100-40GB") == tmp_path / "a100-40" / "encoder_fp16.pt2"
    with pytest.raises(ValueError, match="precision"):
        m.engine_path("int8")


def test_a10_still_reads_the_flat_engines_of_the_first_builds(monkeypatch, tmp_path):
    m = _load_with_gpu(monkeypatch, None)
    monkeypatch.setattr(m, "ENGINE_DIR", str(tmp_path))
    assert m.engine_path("bf16") == tmp_path / "a10" / "encoder_bf16.pt2"          # nothing built: the tagged path
    (tmp_path / "encoder_bf16.pt2").write_bytes(b"x")
    assert m.engine_path("bf16") == tmp_path / "encoder_bf16.pt2"                  # the flat file is used, no rebuild needed
    assert m.engine_path("bf16", "L40S") == tmp_path / "l40s" / "encoder_bf16.pt2"  # other GPUs never read it
    (tmp_path / "a10").mkdir()
    (tmp_path / "a10" / "encoder_bf16.pt2").write_bytes(b"y")
    assert m.engine_path("bf16") == tmp_path / "a10" / "encoder_bf16.pt2"          # a rebuilt A10 engine wins


def test_gpu_record_holds_the_device_name_and_capability():
    rec = T.gpu_record("L40S", "NVIDIA L40S", (8, 9))
    assert rec == {"modal_gpu": "L40S", "tag": "l40s", "gpu": "NVIDIA L40S", "capability": [8, 9]}
    assert T.gpu_record("A100-40GB", "NVIDIA A100-SXM4-40GB", (8, 0))["tag"] == "a100-40"


def test_the_record_file_sits_next_to_the_engine_and_the_service_reads_it(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "NVIDIA L40S")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (8, 9))
    engine = tmp_path / "l40s" / "encoder_bf16.pt2"
    engine.parent.mkdir()
    engine.write_bytes(b"x")
    T.write_gpu_record(engine, "L40S")
    assert (tmp_path / "l40s" / "encoder_bf16.pt2.gpu.json").is_file()
    CONFIRM_MOD.check_engine_gpu(engine, tmp_path, "L40S", "NVIDIA L40S", (8, 9))
    with pytest.raises(RuntimeError, match="built on NVIDIA L40S"):
        CONFIRM_MOD.check_engine_gpu(engine, tmp_path, "L40S", "NVIDIA A10", (8, 6))
