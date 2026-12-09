"""T152: the SAM 3 TensorRT BF16 image encoder and the GPU frame preparation inside the confirm service (scripts/modal_vjlm_confirm.py,
LV_SAM_ENC=trt, LV_SAM_PREP=gpu). No GPU, no TensorRT: the engine loader, the encoder swap and the preparation are fakes."""
import importlib.util
import json
import pathlib
import sys
import types

import pytest
import torch
from PIL import Image

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_vjlm_confirm.py"
ENV_KEYS = ("LV_VJLM", "LV_VJLM_ENC", "LV_VJLM_PREP", "LV_SAM", "LV_SAM_ENC", "LV_SAM_PREP", "LV_ATTRIB")


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    import modal_vjlm_confirm
    monkeypatch.setattr(modal_vjlm_confirm, "GPU_NAME", "A10")        # T158: an A10 deployment on an A10 device
    monkeypatch.setattr(modal_vjlm_confirm, "TRT_PRECISION", "bf16")    # T296: these tests cover the BF16 opt-out engines
    monkeypatch.setattr(modal_vjlm_confirm, "running_gpu", lambda: ("NVIDIA A10", (8, 6)))
    return modal_vjlm_confirm


def fresh_module(monkeypatch, **env):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LV_GPU", "A10")          # T158: the TensorRT engines are per GPU
    monkeypatch.setenv("LV_TRT_PRECISION", "bf16")       # T296: the BF16 opt-out engines
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t152", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ fakes
class FakeEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        self.neck = torch.nn.Linear(4, 4, dtype=torch.bfloat16)


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_encoder = FakeEncoder()
        self.decoder = torch.nn.Linear(4, 4, dtype=torch.bfloat16)


class FakeSwap:
    """Stands for modal_sam3_trt.EncoderSwap."""

    def __init__(self, model, engine) -> None:
        self.model, self.engine, self.on = model, engine, False

    def use(self, flag: bool) -> None:
        self.on = flag


def fake_sam(tmp_path, engine_exists=True, load_error=None):
    calls: list = []
    if engine_exists:
        (tmp_path / "image_encoder_bf16.pt2").write_bytes(b"x")

    def _load_trt(path):
        calls.append(path)
        if load_error:
            raise load_error
        return "engine"
    return types.SimpleNamespace(
        ENGINE_DIR=str(tmp_path), ENGINE_FILE="image_encoder_bf16.pt2", engine_file=lambda p: f"image_encoder_{p}.pt2", IMAGE_SIZE=1008, _load_trt=_load_trt, EncoderSwap=FakeSwap,
        fp32_transposed_convs=lambda root: calls.append("wrap") or ["neck.0"], gpu_pixel_values=lambda rgb, params: ("gpu", rgb.shape, params),
        prep_params=lambda ip: {"height": 1008}, calls=calls)


# ------------------------------------------------------------------------------------------------ env selection
def test_defaults_are_the_reference_arm(mv):
    assert mv.SAM_ENC == "eager" and mv.SAM_PREP == "cpu"
    assert mv.sam_enc(None) == "eager" and mv.sam_enc("") == "eager"
    assert mv.sam_prep(None) == "cpu" and mv.sam_prep("") == "cpu"


def test_env_selection(mv, monkeypatch):
    m = fresh_module(monkeypatch, LV_SAM="1", LV_VJLM="vllm", LV_SAM_ENC="trt", LV_SAM_PREP="gpu")
    assert (m.SAM_ENC, m.SAM_PREP) == ("trt", "gpu")
    m = fresh_module(monkeypatch, LV_ATTRIB="bac_vllm", LV_SAM="1", LV_SAM_ENC="trt")      # either vLLM engine gives the torch 2.14 image
    assert (m.SAM_ENC, m.SAM_PREP) == ("trt", "cpu")
    m = fresh_module(monkeypatch, LV_SAM_ENC="eager", LV_SAM_PREP="cpu")
    assert (m.SAM_ENC, m.SAM_PREP) == ("eager", "cpu")
    m = fresh_module(monkeypatch, LV_SAM_PREP="gpu")        # the GPU preparation needs neither the engine nor the vLLM image
    assert m.SAM_PREP == "gpu"


def test_trt_needs_the_torch_214_image(mv, monkeypatch):
    mv.check_trt_image("trt", True, "LV_SAM_ENC")
    mv.check_trt_image("eager", False, "LV_SAM_ENC")
    with pytest.raises(ValueError, match="LV_SAM_ENC=trt needs the torch 2.14"):
        mv.check_trt_image("trt", False, "LV_SAM_ENC")
    with pytest.raises(ValueError, match="LV_VJLM_ENC=trt needs the torch 2.14"):      # the default name is unchanged
        mv.check_trt_image("trt", False)
    with pytest.raises(ValueError, match="LV_SAM_ENC=trt needs the torch 2.14"):       # the image check runs at import when Modal is installed
        fresh_module(monkeypatch, LV_SAM="1", LV_SAM_ENC="trt")


def test_trt_needs_the_sam_service(mv, monkeypatch):
    mv.check_sam_trt("trt", True)
    mv.check_sam_trt("eager", False)
    with pytest.raises(ValueError, match="LV_SAM=1"):
        mv.check_sam_trt("trt", False)
    with pytest.raises(ValueError, match="LV_SAM=1"):
        fresh_module(monkeypatch, LV_VJLM="vllm", LV_SAM_ENC="trt")


@pytest.mark.parametrize("env", [{"LV_SAM_ENC": "fp16"}, {"LV_SAM_PREP": "gpu_resize"}])
def test_unknown_values_are_errors(mv, monkeypatch, env):
    with pytest.raises(ValueError, match="must be one of"):
        fresh_module(monkeypatch, **env)


def test_shipped_file_constants_match(mv, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import modal_sam3_trt
    assert mv.PIP_TRT == modal_sam3_trt.PIP_TRT
    assert mv.SAM_IMAGE_SIZE == modal_sam3_trt.IMAGE_SIZE
    assert mv.HF_SAM3_ID == modal_sam3_trt.HF_SAM3_ID


def test_no_tensorrt_import_at_module_load(mv):
    assert "torch_tensorrt" not in sys.modules and "tensorrt" not in sys.modules


# ------------------------------------------------------------------------------------------------ prep per mode
def test_prep_function_per_mode(mv, tmp_path):
    sam = fake_sam(tmp_path)
    assert mv.sam_prep_function("cpu") is mv.cpu_pixels
    gpu = mv.sam_prep_function("gpu", sam)
    assert gpu is not mv.cpu_pixels
    with pytest.raises(ValueError, match="must be one of"):
        mv.sam_prep_function("nvjpeg", sam)


def test_gpu_prep_uses_gpu_pixel_values_not_the_processor(mv, tmp_path):
    sam = fake_sam(tmp_path)
    stepper = types.SimpleNamespace(params={"height": 1008}, processor=lambda **k: pytest.fail("the processor was used"), dev="cpu")
    pixels, original = mv.sam_prep_function("gpu", sam)(stepper, Image.new("RGB", (64, 48)))
    assert pixels == ("gpu", (48, 64, 3), {"height": 1008})
    assert original.tolist() == [48, 64]


def test_cpu_prep_uses_the_processor(mv):
    seen: dict = {}

    def processor(images, device, return_tensors):
        seen.update(size=images.size, device=device, rt=return_tensors)
        return types.SimpleNamespace(pixel_values=["pix"], original_sizes=["orig"])
    stepper = types.SimpleNamespace(processor=processor, dev="cuda")
    assert mv.cpu_pixels(stepper, Image.new("RGB", (64, 48))) == ("pix", "orig")
    assert seen == {"size": (64, 48), "device": "cuda", "rt": "pt"}


def test_stepper_pixels_move_to_device_and_dtype(mv):
    stepper = mv.Sam3Stepper.__new__(mv.Sam3Stepper)
    stepper.dev, stepper.dtype = "cpu", torch.bfloat16
    stepper._pixels = lambda s, img: (torch.zeros(3, 2, 2), "orig")
    pixels, original = stepper.pixels(Image.new("RGB", (4, 4)))
    assert pixels.dtype == torch.bfloat16 and original == "orig"


# ------------------------------------------------------------------------------------------------ the engine at start
def test_missing_engine_fails_closed(mv, tmp_path):
    model = FakeModel()
    sam = fake_sam(tmp_path, engine_exists=False)
    before = model.vision_encoder.lin.weight.clone()
    with pytest.raises(FileNotFoundError, match="image_encoder_bf16.pt2.*does not fall back"):
        mv.start_sam_trt(model, sam, log=lambda s: None, warmup=lambda m: pytest.fail("warm-up ran"),
                         free=lambda m, log: pytest.fail("weights freed"))
    assert sam.calls == []                            # not even a load attempt, the model untouched
    assert torch.equal(model.vision_encoder.lin.weight, before)
    with pytest.raises(FileNotFoundError, match="build_main"):
        mv.sam_engine_path(sam)


def test_unloadable_engine_fails_closed(mv, tmp_path):
    sam = fake_sam(tmp_path, load_error=OSError("bad file"))
    with pytest.raises(RuntimeError, match="failed to load.*bad file"):
        mv.start_sam_trt(FakeModel(), sam, log=lambda s: None, warmup=lambda m: 0.0, free=lambda m, log: pytest.fail("weights freed"))


def test_failed_warmup_undoes_the_swap_and_keeps_the_weights(mv, tmp_path):
    sam = fake_sam(tmp_path)
    holder: dict = {}

    class Keep(FakeSwap):
        def __init__(self, *a) -> None:
            super().__init__(*a)
            holder["swap"] = self
    sam.EncoderSwap = Keep

    def boom(m):
        raise RuntimeError("engine blew up")
    with pytest.raises(RuntimeError, match="warm-up frame failed.*engine blew up"):
        mv.start_sam_trt(FakeModel(), sam, log=lambda s: None, warmup=boom, free=lambda m, log: pytest.fail("weights freed"))
    assert holder["swap"].on is False


def test_start_runs_the_warmup_before_freeing(mv, tmp_path):
    model, order = FakeModel(), []
    sam = fake_sam(tmp_path)
    swap, info = mv.start_sam_trt(model, sam, log=order.append, warmup=lambda m: order.append("warmup") or 0.25,
                                  free=lambda m, log: order.append("free") or {"param_mib": 1.0})
    assert swap.on is True and swap.engine == "engine" and swap.model is model
    assert sam.calls[0] == "wrap" and sam.calls[1].endswith("image_encoder_bf16.pt2")      # FP32 neck first, then the engine
    assert [o for o in order if o in ("warmup", "free")] == ["warmup", "free"]
    assert info["warmup_sec"] == 0.25 and info["engine"].endswith("image_encoder_bf16.pt2") and info["freed"] == {"param_mib": 1.0}


def test_default_free_prints_the_memory_freed(mv, tmp_path):
    model, lines = FakeModel(), []
    mv.start_sam_trt(model, fake_sam(tmp_path), log=lines.append, warmup=lambda m: 0.0)
    assert any("eager encoder freed" in ln for ln in lines)
    assert all(t.numel() == 0 for t in model.vision_encoder.parameters())
    assert model.decoder.weight.numel() == 16          # only the vision encoder goes


def test_stepper_with_trt_stops_on_a_missing_engine_before_loading_weights(mv, tmp_path, monkeypatch):
    sam = fake_sam(tmp_path, engine_exists=False)
    fake_tf = types.ModuleType("transformers")
    fake_tf.Sam3TrackerVideoModel = fake_tf.Sam3TrackerVideoProcessor = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: pytest.fail("the weights were loaded"))
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    with pytest.raises(FileNotFoundError, match="image_encoder_bf16.pt2"):
        mv.Sam3Stepper(enc="trt", prep="cpu", sam=sam)
    with pytest.raises(ValueError, match="must be one of"):
        mv.Sam3Stepper(enc="fp16", prep="cpu", sam=sam)


# ------------------------------------------------------------------------------------------------ T158: one engine folder per GPU
def write_sam_engine(root, tag, record=None):
    d = root / tag if tag else root
    d.mkdir(parents=True, exist_ok=True)
    (d / "image_encoder_bf16.pt2").write_bytes(b"x")
    if record is not None:
        (d / "image_encoder_bf16.pt2.gpu.json").write_text(json.dumps({"gpu": record[0], "capability": list(record[1])}))
    return d / "image_encoder_bf16.pt2"


def test_sam_engine_path_per_gpu(mv, tmp_path):
    sam = fake_sam(tmp_path, engine_exists=False)
    with pytest.raises(FileNotFoundError, match=r"l40s.*LV_TRT_GPU=L40S"):
        mv.sam_engine_path(sam, "L40S")
    write_sam_engine(tmp_path, None)                                              # the first build: flat
    assert mv.sam_engine_path(sam, "A10") == tmp_path / "image_encoder_bf16.pt2"
    assert mv.sam_engine_path(sam) == tmp_path / "image_encoder_bf16.pt2"         # the fixture deploys on an A10
    with pytest.raises(FileNotFoundError):
        mv.sam_engine_path(sam, "A100-40GB")
    assert write_sam_engine(tmp_path, "a100-40") == mv.sam_engine_path(sam, "A100-40GB")


def test_sam_start_checks_the_recorded_gpu_before_loading(mv, tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "GPU_NAME", "L40S")
    write_sam_engine(tmp_path, "l40s", record=("NVIDIA L40S", (8, 9)))
    sam = fake_sam(tmp_path, engine_exists=False)
    model = FakeModel()
    before = model.vision_encoder.lin.weight.clone()
    with pytest.raises(RuntimeError, match=r"built on NVIDIA L40S \(sm_89\).*runs on NVIDIA A10 \(sm_86\)"):
        mv.start_sam_trt(model, sam, log=lambda s: None, warmup=lambda m: pytest.fail("warm-up ran"),
                         free=lambda m, log: pytest.fail("weights freed"))
    assert sam.calls == [] and torch.equal(model.vision_encoder.lin.weight, before)       # nothing wrapped, nothing loaded
    monkeypatch.setattr(mv, "running_gpu", lambda: ("NVIDIA L40S", (8, 9)))
    swap, info = mv.start_sam_trt(model, sam, log=lambda s: None, warmup=lambda m: 0.1, free=lambda m, log: {})
    assert swap.on is True and info["engine"] == str(tmp_path / "l40s" / "image_encoder_bf16.pt2")


def test_sam_flat_a10_engine_without_a_record_runs_on_an_a10_only(mv, tmp_path, monkeypatch):
    sam = fake_sam(tmp_path)                                                      # flat engine, no record
    swap, _ = mv.start_sam_trt(FakeModel(), sam, log=lambda s: None, warmup=lambda m: 0.1, free=lambda m, log: {})
    assert swap.on is True
    monkeypatch.setattr(mv, "running_gpu", lambda: ("NVIDIA L40S", (8, 9)))
    with pytest.raises(RuntimeError, match="no GPU record"):
        mv.start_sam_trt(FakeModel(), sam, log=lambda s: None, warmup=lambda m: 0.1, free=lambda m, log: {})
