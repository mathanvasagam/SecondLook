"""T296: FP8 weights are the default of every cloud model (BAC-4B, proposer, V-JEPA-LM LM, the two TensorRT encoders, Whisper); BF16 only
behind an explicit opt-out; the engine reports are plain types."""
import json
import sys
import types

import pytest
from test_attrib_bac import FakeProc
from test_modal_vjepa_trt import T as VT  # imported with the Modal GPU guard satisfied

import modal_bac_vllm as MB
import modal_live as L
import modal_sam3_trt as S3
from secondlook.watch import speech
from secondlook.watch.vllm_backend import VllmScorer


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm
    return modal_vjlm_confirm


def fake_vllm(made: list):
    class Llm:
        def __init__(self, **kw):
            made.append(kw)

    class Sampling:
        def __init__(self, **kw):
            self.kw = kw
    return types.SimpleNamespace(LLM=Llm, SamplingParams=Sampling)


# ------------------------------------------------------------------------------------------------ BAC-4B (confirm stack)
def test_bac_quant_default_is_bf16(mv):
    """BF16 by default: no FP8 checkpoint of BAC-4B exists outside the self-quantised T269 copy, which lost 3 dev hits (T296)."""
    assert mv.DEFAULT_BAC_QUANT == "none" and mv.bac_quant(None) == mv.bac_quant("") == mv.bac_quant(" ") == "none"
    assert mv.ATTRIB_QUANT == "none"           # nothing set in the test environment
    assert mv.bac_quant("fp8_ckpt") == "fp8_ckpt"
    assert set(mv.BAC_QUANTS) == set(MB.ENGINE_QUANTS)
    for bad in ("bf16", "FP8", "int8"):
        with pytest.raises(ValueError, match="LV_ATTRIB_QUANT"):
            mv.bac_quant(bad)


def test_bac_paths_and_kwargs_are_those_of_modal_bac_vllm(mv):
    assert mv.MERGED_FP8_PATH == f"{mv.V}{MB.MERGED_FP8_DIR}" and mv.MERGED_PATH == f"{mv.V}{MB.MERGED_DIR}"
    for q in MB.ENGINE_QUANTS:
        assert mv.bac_quant_kwargs(q) == MB.quant_kwargs(q)
        assert mv.bac_model_path(q).removeprefix(mv.V) == MB.model_path(q).removeprefix(MB.V)


@pytest.mark.parametrize("quant", ["", "fp8_ckpt", "fp8", "none"])
def test_bac_engine_settings_match_modal_bac_vllm(mv, monkeypatch, quant):
    made: list = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(made))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=types.SimpleNamespace(
        from_pretrained=lambda path: FakeProc())))
    mv.make_engine(0.4, quant=quant)
    q = quant or "none"
    MB.make_engine(q, 0.4, 4, 0)
    mine, ref = made
    assert mine.pop("model") == mv.bac_model_path(q) and ref.pop("model") == MB.model_path(q)
    # T322: the live engine allows no video; by default (LV_BATCHED_PREFILL off) its batched tokens are MB's; the rest is MB's
    assert mine.pop("max_num_batched_tokens") == ref.pop("max_num_batched_tokens")
    assert mine.pop("limit_mm_per_prompt") == {"image": 8, "video": 0} and ref.pop("limit_mm_per_prompt")["image"] == 8
    assert mine == ref
    assert ("quantization" in mine) == (q == "fp8") and mine["dtype"] == "bfloat16"


def test_bac_default_engine_loads_the_bf16_folder(mv, monkeypatch):
    made: list = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(made))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=types.SimpleNamespace(
        from_pretrained=lambda path: FakeProc())))
    mv.make_engine(0.4)
    assert made[0]["model"] == mv.MERGED_PATH and "quantization" not in made[0]


# ------------------------------------------------------------------------------------------------ V-JEPA-LM LM and the TensorRT encoders
def test_vjlm_and_trt_defaults_are_bf16_without_an_fp8_checkpoint(mv):
    """Project rule: FP8 only from an existing FP8 checkpoint (official or community); none exists for the V-JEPA-LM LM, V-JEPA 2
    or SAM 3, so BF16 is the default and FP8 is opt-in."""
    assert mv.VJLM_QUANT == "none" and mv.vjlm_quant(None) == "none" and mv.vjlm_quant("fp8") == "fp8"
    assert mv.TRT_PRECISION == "bf16" and mv.trt_precision("") == "bf16" and mv.trt_precision("fp8") == "fp8"
    for fn, bad in ((mv.vjlm_quant, "bf16"), (mv.trt_precision, "fp16"), (mv.trt_precision, "FP8")):
        with pytest.raises(ValueError):
            fn(bad)
    assert set(mv.TRT_PRECISIONS) <= set(VT.PRECISIONS) and set(mv.TRT_PRECISIONS) == set(S3.PRECISIONS)


@pytest.mark.parametrize("quant,arg", [("fp8", "fp8"), ("none", None)])
def test_vjlm_engine_gets_online_fp8(mv, monkeypatch, quant, arg):
    got = {}
    vv = types.SimpleNamespace(
        load_processing=lambda: ("mod", "tok", {"num_frames": 4, "evidence_cells": 2}), QUESTION_CLASSES=["a"],
        scoring_examples=lambda mod, tok, qs, n: [{"first": 10}], prompt_len_limit=lambda firsts: 74,
        make_engine=lambda util, limit, quantization=None: got.update(util=util, limit=limit, q=quantization) or ("llm", "s", [1, 2], 1.0))
    vp = types.SimpleNamespace(prompt_yesno=lambda p: p, phrase=lambda n: n)
    monkeypatch.setattr(mv, "VJLM_QUANT", quant)
    assert mv.make_vjlm_engine(vp, 0.11, vv) == ("llm", "s", [1, 2], 74, 1.0)
    assert got == {"util": 0.11, "limit": 74, "q": arg}


@pytest.mark.parametrize("q", [None, "fp8"])
def test_vjlm_vllm_make_engine_passes_the_quantization(monkeypatch, q):
    import modal_vjlm_vllm as VV
    made: list = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(made))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
        from_pretrained=lambda p: types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [ord(s)]))))
    VV.make_engine(0.2, 100, quantization=q)
    assert made[0].get("quantization") == q and made[0]["dtype"] == "bfloat16" and made[0]["enable_prompt_embeds"] is True


def test_trt_fp8_precision_names():
    spec = VT.precision_spec("fp8")
    assert spec["quant"] == "fp8" and spec["model"] == "bf16" and spec["dtype"] == "bfloat16"
    assert spec["compile"] == VT.precision_spec("bf16")["compile"]          # same compile arguments; FP8 comes from the Q/DQ nodes
    assert all("quant" not in VT.precision_spec(p) for p in VT.PRECISIONS if p != "fp8")
    assert VT.engine_file("fp8") == "encoder_fp8.pt2" and VT.record_file("fp8") == "build_record_fp8.json"
    assert S3.engine_file("bf16") == S3.ENGINE_FILE == "image_encoder_bf16.pt2" and S3.record_file("bf16") == S3.RECORD_FILE
    assert S3.engine_file("fp8") == "image_encoder_fp8.pt2" and S3.record_file("fp8") == "build_record_fp8.json"
    for bad in ("fp16", "", "FP8"):
        with pytest.raises(ValueError):
            S3.engine_file(bad)
    assert S3.PIP_FP8 == VT.PIP_FP8 and S3.PIP_TORCH == VT.PIP_TORCH and VT.PIP_FP8[0].startswith("nvidia-modelopt==")


def test_fp8_helpers_are_the_same_in_both_build_scripts():
    torch = pytest.importorskip("torch")

    class FakeMtq:
        def __init__(self):
            self.FP8_DEFAULT_CFG = {"quant_cfg": {"*weight_quantizer": {"num_bits": (4, 3)}, "default": {"enable": False}},
                                    "algorithm": "max"}
            self.calls = []

        def quantize(self, module, cfg, forward_loop):
            self.calls.append(cfg)
            forward_loop(module)
            module.lin.weight_quantizer = types.SimpleNamespace(is_enabled=True)
            return module

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.seen = 0

        def forward(self, x):
            self.seen += 1
            return self.lin(x)
    recs = []
    for mod, disabled in ((VT, VT.FP8_DISABLED), (S3, S3.FP8_DISABLED)):
        mtq, net = FakeMtq(), Net()
        cfg = mod.fp8_quant_cfg(mtq, disabled)
        assert all(cfg["quant_cfg"][p] == {"enable": False} for p in disabled)
        assert not set(disabled) & set(mtq.FP8_DEFAULT_CFG["quant_cfg"])      # a copy: the library's config is not changed
        rec = mod.fp8_quantize(net, [torch.zeros(1, 4)] * 3, ("*x*",), mtq=mtq)
        assert net.seen == 3 and mtq.calls[0]["quant_cfg"]["*x*"] == {"enable": False}
        json.dumps(rec)                                                       # plain types
        recs.append(rec)
        with mod.fp8_export_mode(False):
            pass
    assert recs[0] == recs[1] == {"scheme": "FP8_DEFAULT_CFG", "calibration_inputs": 3, "quantized_weight_layers": 1, "disabled": ["*x*"]}


# ------------------------------------------------------------------------------------------------ proposer (live app)
def test_proposer_default_is_qwens_fp8_checkpoint():
    assert L.DEFAULT_MODEL == "Qwen/Qwen3-VL-4B-Instruct-FP8" and L.BF16_MODEL == "Qwen/Qwen3-VL-4B-Instruct"
    assert L.MODEL_WEIGHTS_GIB[L.DEFAULT_MODEL] == 5.61 and L.MODEL_WEIGHTS_GIB["Qwen/Qwen3-VL-8B-Instruct-FP8"] == 9.86
    L.check_proposer_budget(L.DEFAULT_MODEL, L.DEFAULT_GIB)
    assert L.DEFAULT_GIB == 10.2 and L.BF16_DEFAULT_GIB == 12.8
    assert L.config_from_env({"LV_PROPOSER_MODEL": L.BF16_MODEL, "LV_LIVE_CONFIRM": "remote"}).proposer_gib == 12.8
    assert L.engine_kind(L.DEFAULT_MODEL, L.DEFAULT_MODEL) == "proposer" and L.engine_label(L.DEFAULT_MODEL) == "proposer"
    assert L.engine_kind(speech.STT_FP8_MODEL, L.DEFAULT_MODEL) == "stt" and L.engine_kind("/vol/models/bac4b_merged_fp8", "x") == "bac"
    assert L.config_from_env({}).model == L.DEFAULT_MODEL


def test_proposer_quantization():
    q = L.proposer_quantization
    assert q(L.DEFAULT_MODEL, {}) is None                                    # the checkpoint's own FP8
    assert q(L.BF16_MODEL, {}) is None and q("Qwen/Qwen3-VL-8B-Instruct", {"LV_PROPOSER_QUANT": "auto"}) is None   # BF16: no FP8 ckpt
    assert q(L.BF16_MODEL, {"LV_PROPOSER_QUANT": "fp8"}) == "fp8"            # online FP8, opt-in only
    assert q(L.BF16_MODEL, {"LV_PROPOSER_QUANT": "none"}) is None             # the explicit BF16 opt-out
    with pytest.raises(ValueError, match="BF16 model"):
        q(L.DEFAULT_MODEL, {"LV_PROPOSER_QUANT": "none"})
    with pytest.raises(ValueError, match="LV_PROPOSER_QUANT"):
        q(L.DEFAULT_MODEL, {"LV_PROPOSER_QUANT": "bf16"})
    with pytest.raises(ValueError, match="LV_PROPOSER_QUANT"):
        L.config_from_env({"LV_PROPOSER_QUANT": "int8"})


def test_quant_switches_reach_the_container(monkeypatch):
    for k in L.QUANT_SWITCHES:
        monkeypatch.delenv(k, raising=False)
    cfg = L.config_from_env({})
    assert not set(L.QUANT_SWITCHES) & set(L.container_env(cfg))             # unset: every module's FP8 default
    monkeypatch.setenv("LV_ATTRIB_QUANT", "none")
    monkeypatch.setenv("LV_TRT_PRECISION", "bf16")
    env = L.container_env(cfg)
    assert env["LV_ATTRIB_QUANT"] == "none" and env["LV_TRT_PRECISION"] == "bf16" and "LV_VJLM_QUANT" not in env


@pytest.mark.parametrize("q", [None, "fp8"])
def test_proposer_engine_passes_the_quantization(monkeypatch, q):
    made: list = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(made))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=types.SimpleNamespace(
        from_pretrained=lambda path: FakeProc())))
    VllmScorer._start_engine("m", 0.3, 2560, 8, 8, 20, q)
    VllmScorer._start_engine("m", 0.3, 2560, 8, 8, 20)                       # the T236 six-argument form still works
    assert made[0].get("quantization") == q and "quantization" not in made[1]
    assert {k: v for k, v in made[0].items() if k != "quantization"} == made[1]


def test_engine_weights_are_plain():
    mc = types.SimpleNamespace(quantization="compressed-tensors", dtype=types.SimpleNamespace(__str__=lambda s: "torch.bfloat16"))
    llm = types.SimpleNamespace(llm_engine=types.SimpleNamespace(vllm_config=types.SimpleNamespace(model_config=mc)))
    rec = L.engine_weights(llm, {"quantization": None})
    assert rec["quantization_arg"] is None and rec["quantization"] == "compressed-tensors" and isinstance(rec["dtype"], str)
    assert L.engine_weights(object(), {"quantization": "fp8"}) == {"quantization_arg": "fp8", "quantization": None, "dtype": None}
    json.dumps(rec)


# ------------------------------------------------------------------------------------------------ Whisper
def test_stt_model_is_fp8_unless_opted_out(monkeypatch):
    assert speech.STT_MODEL == speech.STT_FP8_MODEL == "RedHatAI/whisper-large-v3-turbo-FP8-dynamic"
    assert speech.stt_model({}) == speech.STT_FP8_MODEL and speech.stt_model({"LV_STT_QUANT": "none"}) == speech.STT_BF16_MODEL
    with pytest.raises(ValueError, match="LV_STT_QUANT"):
        speech.stt_model({"LV_STT_QUANT": "fp8"})
    made: list = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(made))
    monkeypatch.delenv("LV_STT_QUANT", raising=False)
    assert speech.VllmWhisper(0.05).model == speech.STT_FP8_MODEL and made[-1]["model"] == speech.STT_FP8_MODEL
    monkeypatch.setenv("LV_STT_QUANT", "none")
    assert speech.VllmWhisper(0.05).model == speech.STT_BF16_MODEL


def test_fp8_quant_cfg_list_format_modelopt_048():
    """ModelOpt 0.48 `quant_cfg` is an ordered list of entries (last match wins); the disabled patterns are appended, the library's
    config is not changed (first L40S build: TypeError on dict-style assignment)."""
    base = [{"quantizer_name": "*weight_quantizer", "num_bits": (4, 3)}, {"quantizer_name": "*input_quantizer", "num_bits": (4, 3)}]
    mtq = types.SimpleNamespace(FP8_DEFAULT_CFG={"quant_cfg": base, "algorithm": "max"})
    cfg = VT.fp8_quant_cfg(mtq, ("*head*", "*pos*"))
    assert cfg["quant_cfg"][:2] == base and cfg["quant_cfg"][2:] == [{"quantizer_name": "*head*", "enable": False},
                                                                     {"quantizer_name": "*pos*", "enable": False}]
    assert len(mtq.FP8_DEFAULT_CFG["quant_cfg"]) == 2
