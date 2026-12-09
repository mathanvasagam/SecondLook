"""T143: the TensorRT BF16 encoder and the GPU resize inside the confirm service (scripts/modal_vjlm_confirm.py,
LV_VJLM_ENC=trt, LV_VJLM_PREP=gpu_resize). No GPU, no TensorRT: the engine loader and the preparation functions are fakes."""
import importlib.util
import json
import pathlib
import sys
import types

import pytest
import torch

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_vjlm_confirm.py"


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    for k in ("LV_VJLM", "LV_VJLM_ENC", "LV_VJLM_PREP"):
        monkeypatch.delenv(k, raising=False)
    import modal_vjlm_confirm
    monkeypatch.setattr(modal_vjlm_confirm, "GPU_NAME", "A10")        # T158: an A10 deployment on an A10 device
    monkeypatch.setattr(modal_vjlm_confirm, "TRT_PRECISION", "bf16")    # T296: these tests cover the BF16 opt-out engines
    monkeypatch.setattr(modal_vjlm_confirm, "running_gpu", lambda: ("NVIDIA A10", (8, 6)))
    return modal_vjlm_confirm


def fresh_module(monkeypatch, **env):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    for k in ("LV_VJLM", "LV_VJLM_ENC", "LV_VJLM_PREP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LV_GPU", "A10")          # T158: the TensorRT engines are per GPU
    monkeypatch.setenv("LV_TRT_PRECISION", "bf16")       # T296: the BF16 opt-out engines
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t143", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ fakes
class FakeEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        self.register_buffer("pos", torch.ones(8, dtype=torch.bfloat16))

    def forward(self, x):
        return self.lin(x)


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_encoder = FakeEncoder()
        self.bridge = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        self.loaded: list = []

    def encode_video(self, video, ftimes):
        return self.bridge(self.vision_encoder(video))

    def load_video(self, path, start_sec, end_sec):
        self.loaded.append(path)
        return torch.zeros(1, 4, dtype=torch.bfloat16), [0.0]


class FakeVp:
    @staticmethod
    def sync(device):
        return None


class FakeTrtEncoder:
    """Stands for modal_vjepa_trt.TrtEncoder: `use(True)` swaps the engine in."""

    def __init__(self, model, engine, precision) -> None:
        self.model, self.engine, self.precision, self.on = model, engine, precision, False

    def use(self, flag: bool) -> None:
        self.on = flag


def fake_trt(tmp_path, engine_exists=True, load_error=None):
    calls: list = []
    if engine_exists:
        (tmp_path / "encoder_bf16.pt2").write_bytes(b"x")

    def _load_trt(path):
        calls.append(path)
        if load_error:
            raise load_error
        return "engine"
    return types.SimpleNamespace(
        ENGINE_DIR=str(tmp_path), engine_file=lambda p: f"encoder_{p}.pt2", _load_trt=_load_trt, TrtEncoder=FakeTrtEncoder,
        PIP_TRT=["torch-tensorrt==2.14.0", "tensorrt==11.1.0.106"], calls=calls,
        cpu_decode_gpu_resize=lambda jpegs, times: ("video-gpu", "ft", [0]))


# ------------------------------------------------------------------------------------------------ env selection
def test_defaults_are_the_reference_arm(mv):
    assert mv.VJLM_ENC == "eager" and mv.VJLM_PREP == "cpu"
    assert mv.vjlm_enc(None) == "eager" and mv.vjlm_enc("") == "eager"
    assert mv.vjlm_prep(None) == "cpu" and mv.vjlm_prep("") == "cpu"


def test_env_selection(mv, monkeypatch):
    m = fresh_module(monkeypatch, LV_VJLM="vllm", LV_VJLM_ENC="trt", LV_VJLM_PREP="gpu_resize")
    assert (m.VJLM_ENC, m.VJLM_PREP) == ("trt", "gpu_resize")
    with pytest.raises(ValueError, match="torch 2.14"):         # the image check runs at import when Modal is installed
        fresh_module(monkeypatch, LV_VJLM_ENC="trt")
    m = fresh_module(monkeypatch, LV_VJLM_ENC="eager", LV_VJLM_PREP="cpu")
    assert (m.VJLM_ENC, m.VJLM_PREP) == ("eager", "cpu")


@pytest.mark.parametrize("env", [{"LV_VJLM_ENC": "fp16"}, {"LV_VJLM_PREP": "gpu"}])
def test_unknown_values_are_errors(mv, monkeypatch, env):
    with pytest.raises(ValueError, match="must be one of"):
        fresh_module(monkeypatch, **env)


def test_trt_needs_the_torch_214_image(mv):
    mv.check_trt_image("trt", True)
    mv.check_trt_image("eager", False)
    with pytest.raises(ValueError, match="torch 2.14"):
        mv.check_trt_image("trt", False)


def test_pins_match_the_build_script(mv, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import modal_vjepa_trt
    assert mv.PIP_TRT == modal_vjepa_trt.PIP_TRT
    assert mv.trt_precision(None) == "bf16" and set(mv.TRT_PRECISIONS) <= set(modal_vjepa_trt.PRECISIONS)      # T296


def test_no_tensorrt_import_at_module_load(mv):
    assert "torch_tensorrt" not in sys.modules and "tensorrt" not in sys.modules


# ------------------------------------------------------------------------------------------------ prep per mode
def test_prep_function_per_mode(mv, tmp_path):
    trt = fake_trt(tmp_path)
    assert mv.prep_function("cpu") is mv.direct_frames
    assert mv.prep_function("gpu_resize", trt) is trt.cpu_decode_gpu_resize
    with pytest.raises(ValueError):
        mv.prep_function("nvjpeg", trt)


def test_evidence_gpu_resize_skips_the_mp4_loader(mv, monkeypatch, tmp_path):
    monkeypatch.setattr(mv, "_trt", lambda: fake_trt(tmp_path))
    model = FakeModel()
    model._lv_enc_timer = mv.EncoderTimer(model, lambda: None)
    monkeypatch.setattr(mv, "write_mp4", lambda *a, **k: pytest.fail("the mp4 path was used"))
    video = torch.zeros(1, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(mv, "prep_function", lambda prep, trt=None: lambda j, t: (video, [0.0], [0]))
    ev, st = mv._evidence(FakeVp, model, "mp4", [b"j"], [0.0], 8.0, "gpu_resize")
    assert ev.shape == (1, 4) and model.loaded == []
    assert {"prep_sec", "encoder_sec", "bridge_sec", "encode_sec", "decode_sec"} <= set(st)
    assert st["bridge_sec"] == pytest.approx(st["encode_sec"] - st["encoder_sec"], abs=1e-6)


def test_evidence_cpu_mp4_keeps_the_model_loader(mv, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(mv, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 4))
    _, st = mv._evidence(FakeVp, model, "mp4", [b"j"], [0.0], 8.0)
    assert len(model.loaded) == 1 and {"mp4_sec", "load_sec", "prep_sec"} <= set(st)
    assert "encoder_sec" not in st                    # no EncoderTimer on this model


def test_encode_window_passes_the_prep(mv, monkeypatch):
    seen: list = []
    monkeypatch.setattr(mv, "_evidence", lambda vp, model, kind, jpegs, times, fps, prep="cpu": seen.append(prep) or ("ev", {}))
    mv.encode_window(None, None, [b"a", b"b"], [0.0, 1.0], "gpu_resize")
    mv.encode_window(None, None, [b"a", b"b"], [0.0, 1.0])
    assert seen == ["gpu_resize", "cpu"]


def test_confirm_clip_rejects_an_unknown_prep(mv):
    with pytest.raises(ValueError, match="prep"):
        mv.confirm_clip(None, None, None, None, [b"a"], [0.0], ["q"], prep="gpu")


# ------------------------------------------------------------------------------------------------ the engine at start
def test_missing_engine_fails_closed(mv, tmp_path):
    model = FakeModel()
    trt = fake_trt(tmp_path, engine_exists=False)
    before = model.vision_encoder.lin.weight.clone()
    with pytest.raises(FileNotFoundError, match="encoder_bf16.pt2"):
        mv.start_trt_encoder(model, trt, log=lambda s: None, warmup=lambda m: pytest.fail("warm-up ran"),
                             free=lambda m, log: pytest.fail("weights freed"))
    assert trt.calls == []                            # not even a load attempt
    assert torch.equal(model.vision_encoder.lin.weight, before)


def test_unloadable_engine_fails_closed(mv, tmp_path):
    model = FakeModel()
    trt = fake_trt(tmp_path, load_error=OSError("bad file"))
    with pytest.raises(RuntimeError, match="failed to load.*bad file"):
        mv.start_trt_encoder(model, trt, log=lambda s: None, warmup=lambda m: 0.0, free=lambda m, log: pytest.fail("weights freed"))


def test_failed_warmup_undoes_the_swap_and_keeps_the_weights(mv, tmp_path):
    model = FakeModel()
    trt = fake_trt(tmp_path)
    holder: dict = {}
    orig = FakeTrtEncoder.__init__

    def keep(self, *a):
        orig(self, *a)
        holder["enc"] = self
    trt.TrtEncoder = type("E", (FakeTrtEncoder,), {"__init__": keep})

    def boom(m):
        raise RuntimeError("engine blew up")
    with pytest.raises(RuntimeError, match="warm-up window failed.*engine blew up"):
        mv.start_trt_encoder(model, trt, log=lambda s: None, warmup=boom, free=lambda m, log: pytest.fail("weights freed"))
    assert holder["enc"].on is False


def test_start_runs_the_warmup_before_freeing(mv, tmp_path):
    model, order = FakeModel(), []
    trt = fake_trt(tmp_path)
    enc, info = mv.start_trt_encoder(model, trt, log=order.append, warmup=lambda m: order.append("warmup") or 0.25,
                                     free=lambda m, log: order.append("free") or {"param_mib": 1.0})
    assert enc.on is True and enc.precision == "bf16" and enc.engine == "engine"
    assert [o for o in order if o in ("warmup", "free")] == ["warmup", "free"]
    assert info["warmup_sec"] == 0.25 and info["engine"].endswith("encoder_bf16.pt2") and info["freed"] == {"param_mib": 1.0}


def test_free_hf_encoder_keeps_the_bridge(mv):
    model, lines = FakeModel(), []
    bridge = model.bridge.weight.clone()
    out = mv.free_hf_encoder(model, log=lines.append, allocated=lambda: None)
    for t in (*model.vision_encoder.parameters(), *model.vision_encoder.buffers()):
        assert t.numel() == 0 and t.dtype == torch.bfloat16
    assert torch.equal(model.bridge.weight, bridge)
    assert out["param_mib"] == pytest.approx((16 + 4 + 8) * 2 / 2 ** 20)
    assert lines and "eager encoder freed" in lines[0]


def test_encoder_timer_counts_only_the_encoder(mv):
    model = FakeModel()
    ticks = iter(range(100))
    t = mv.EncoderTimer(model, lambda: None)
    t.reset()
    model.encode_video(torch.zeros(2, 4, dtype=torch.bfloat16), None)
    assert t.total_s > 0.0
    first = t.total_s
    model.encode_video(torch.zeros(2, 4, dtype=torch.bfloat16), None)
    assert t.total_s > first                          # accumulates until `reset`
    t.reset()
    assert t.total_s == 0.0
    del ticks


def test_model_steps_puts_the_engine_after_the_model(mv):
    def f():
        return None
    assert [n for n, _ in mv.model_steps("none", f, f, f)] == ["vjlm", "sam3"]
    steps = mv.model_steps("bac_vllm", f, f, f, "vllm", f, "trt", f)
    assert [n for n, _ in steps] == ["bac_vllm", "vjlm_vllm", "vjlm", "trt_encoder", "sam3"]
    with pytest.raises(ValueError, match="load_trt"):
        mv.model_steps("none", f, f, None, "hf", None, "trt")


# ------------------------------------------------------------------------------------------------ T158: one engine folder per GPU
def write_engine(root, tag, name="encoder_bf16.pt2", record=None):
    d = root / tag if tag else root
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(b"x")
    if record is not None:
        (d / f"{name}.gpu.json").write_text(json.dumps({"gpu": record[0], "capability": list(record[1])}))
    return d / name


def fresh_module_no_gpu(monkeypatch, **env):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    for k in ("LV_VJLM", "LV_VJLM_ENC", "LV_VJLM_PREP", "LV_GPU"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LV_TRT_PRECISION", "bf16")       # T296: the BF16 opt-out engines
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t158", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gpu_tags_follow_the_build_scripts(mv, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import modal_sam3_trt
    import modal_vjepa_trt
    assert mv.GPU_TAGS == modal_vjepa_trt.GPU_TAGS == modal_sam3_trt.GPU_TAGS == {"A10": "a10", "L40S": "l40s", "A100-40GB": "a100-40"}
    assert [mv.gpu_tag(g) for g in ("A10", "L40S", "A100-40GB")] == ["a10", "l40s", "a100-40"]
    for bad in ("T4", "A10G", "", "l40s"):
        with pytest.raises(ValueError, match="LV_GPU"):
            mv.gpu_tag(bad)


def test_lv_gpu_is_read_at_deploy_and_trt_needs_a_known_gpu(mv, monkeypatch):
    assert fresh_module(monkeypatch, LV_GPU="L40S").GPU_NAME == "L40S"
    assert fresh_module(monkeypatch, LV_GPU="A100-40GB").GPU_NAME == "A100-40GB"
    m = fresh_module(monkeypatch, LV_GPU="L40S", LV_VJLM="vllm", LV_VJLM_ENC="trt")
    assert (m.GPU_NAME, m.VJLM_ENC) == ("L40S", "trt")
    assert fresh_module_no_gpu(monkeypatch).GPU_NAME == "T4"                  # unchanged default without TensorRT
    with pytest.raises(ValueError, match="LV_GPU 'T4'"):                      # the default GPU has no engine
        fresh_module_no_gpu(monkeypatch, LV_VJLM="vllm", LV_VJLM_ENC="trt")


def test_engine_location_per_gpu(mv, tmp_path):
    root, f = tmp_path, "encoder_bf16.pt2"
    assert mv.engine_location(root, f, "L40S") == root / "l40s" / f              # missing: the tagged path, for the message
    flat = write_engine(root, None)
    assert mv.engine_location(root, f, "A10") == flat                            # the first builds: flat, A10 only
    assert mv.engine_location(root, f, "L40S") == root / "l40s" / f and mv.engine_location(root, f, "A100-40GB") == root / "a100-40" / f
    tagged = write_engine(root, "a10")
    assert mv.engine_location(root, f, "A10") == tagged                          # the tagged file wins over the flat one
    assert mv.engine_location(root, f, "L40S") == root / "l40s" / f
    assert write_engine(root, "a100-40") == mv.engine_location(root, f, "A100-40GB")


def test_the_build_scripts_write_where_the_service_reads(mv, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import modal_sam3_trt
    import modal_vjepa_trt
    monkeypatch.setattr(modal_vjepa_trt, "ENGINE_DIR", str(tmp_path / "v"))
    monkeypatch.setattr(modal_sam3_trt, "ENGINE_DIR", str(tmp_path / "s"))
    for gpu in ("A10", "L40S", "A100-40GB"):
        assert mv.engine_location(tmp_path / "v", "encoder_bf16.pt2", gpu) == modal_vjepa_trt.engine_path("bf16", gpu)
        assert mv.engine_location(tmp_path / "s", modal_sam3_trt.ENGINE_FILE, gpu) == modal_sam3_trt.engine_path(gpu)
        assert modal_vjepa_trt.engine_path("bf16", gpu).parent == modal_vjepa_trt.engine_dir(gpu)
    write_engine(tmp_path / "v", None)           # the flat A10 build is found by both sides, for an A10 only
    assert mv.engine_location(tmp_path / "v", "encoder_bf16.pt2", "A10") == modal_vjepa_trt.engine_path("bf16", "A10") == tmp_path / "v" / "encoder_bf16.pt2"
    assert modal_vjepa_trt.engine_path("bf16", "L40S") == tmp_path / "v" / "l40s" / "encoder_bf16.pt2"


def test_matching_record_is_accepted(mv, tmp_path):
    p = write_engine(tmp_path, "l40s", record=("NVIDIA L40S", (8, 9)))
    rec = mv.check_engine_gpu(p, tmp_path, "L40S", "NVIDIA L40S", (8, 9))
    assert rec["gpu"] == "NVIDIA L40S"


@pytest.mark.parametrize("name,cc", [("NVIDIA A10", (8, 6)), ("NVIDIA L40S", (8, 6)), ("NVIDIA A100-SXM4-40GB", (8, 0))])
def test_engine_of_another_gpu_is_refused(mv, tmp_path, name, cc):
    p = write_engine(tmp_path, "l40s", record=("NVIDIA L40S", (8, 9)))
    with pytest.raises(RuntimeError, match=r"built on NVIDIA L40S \(sm_89\).*runs on"):
        mv.check_engine_gpu(p, tmp_path, "L40S", name, cc)


def test_engine_without_a_record_is_refused_unless_it_is_the_flat_a10_build(mv, tmp_path):
    tagged = write_engine(tmp_path, "l40s")
    with pytest.raises(RuntimeError, match="no GPU record"):
        mv.check_engine_gpu(tagged, tmp_path, "L40S", "NVIDIA L40S", (8, 9))
    flat = write_engine(tmp_path, None)
    assert mv.check_engine_gpu(flat, tmp_path, "A10", "NVIDIA A10", (8, 6)) == {"legacy_flat_a10": True}
    for name, cc in (("NVIDIA L40S", (8, 9)), ("NVIDIA A10G", (8, 6)), ("NVIDIA A10", (8, 9))):
        with pytest.raises(RuntimeError, match="no GPU record"):
            mv.check_engine_gpu(flat, tmp_path, "A10", name, cc)
    with pytest.raises(RuntimeError, match="no GPU record"):                      # a tagged A10 engine has no legacy exemption
        mv.check_engine_gpu(write_engine(tmp_path, "a10"), tmp_path, "A10", "NVIDIA A10", (8, 6))


def test_start_refuses_an_engine_built_for_another_gpu_before_loading_it(mv, tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "GPU_NAME", "L40S")
    write_engine(tmp_path, "l40s", record=("NVIDIA L40S", (8, 9)))
    trt = types.SimpleNamespace(ENGINE_DIR=str(tmp_path), engine_file=lambda p: f"encoder_{p}.pt2",
                                _load_trt=lambda p: pytest.fail("loaded"), TrtEncoder=FakeTrtEncoder)
    model = FakeModel()
    before = model.vision_encoder.lin.weight.clone()
    with pytest.raises(RuntimeError, match="built on NVIDIA L40S"):                # the fixture's device is an A10
        mv.start_trt_encoder(model, trt, log=lambda s: None, warmup=lambda m: pytest.fail("warm-up ran"),
                             free=lambda m, log: pytest.fail("weights freed"))
    assert torch.equal(model.vision_encoder.lin.weight, before)
    monkeypatch.setattr(mv, "running_gpu", lambda: ("NVIDIA L40S", (8, 9)))        # the same engine on its own GPU starts
    trt._load_trt = lambda p: "engine"
    enc, info = mv.start_trt_encoder(model, trt, log=lambda s: None, warmup=lambda m: 0.1, free=lambda m, log: {})
    assert enc.on is True and info["engine"] == str(tmp_path / "l40s" / "encoder_bf16.pt2")
