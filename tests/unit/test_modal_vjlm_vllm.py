"""T137: pure helpers of scripts/modal_vjlm_vllm.py. No GPU, no Modal run, no vLLM import."""
import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from import_probe import heavy_after_import

import modal_vjlm_vllm as M


def test_no_heavy_import_at_load():
    # T304: a fresh interpreter (the suite's sys.modules holds what earlier tests imported; the Setup image has vLLM)
    assert heavy_after_import(['modal_vjlm_vllm']) == []


# ---- weight-name mapping

def test_map_language_model_names():
    assert M.map_weight_name("language_model.model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert M.map_weight_name("language_model.model.layers.27.mlp.down_proj.weight") == "model.layers.27.mlp.down_proj.weight"
    assert M.map_weight_name("language_model.model.norm.weight") == "model.norm.weight"
    assert M.map_weight_name("language_model.lm_head.weight") == "lm_head.weight"


def test_map_drops_encoder_and_bridge_and_rejects_unknown():
    assert M.map_weight_name("vision_encoder.blocks.0.attn.qkv.weight") is None
    assert M.map_weight_name("bridge.spectral.basis") is None
    with pytest.raises(ValueError):
        M.map_weight_name("language_model.something.weight")
    with pytest.raises(ValueError):
        M.map_weight_name("other.weight")


def test_expected_names_tied_and_untied():
    tied = M.expected_lm_names(28, tied=True)
    assert len(tied) == 2 + 28 * len(M.LAYER_TENSORS) == 310
    assert "lm_head.weight" not in tied
    assert M.expected_lm_names(2, tied=False) - M.expected_lm_names(2, tied=True) == {"lm_head.weight"}


def test_standalone_config():
    cfg = {"tie_word_embeddings": True, "text_config": {"model_type": "qwen3", "hidden_size": 2048, "tie_word_embeddings": True}}
    out = M.standalone_config(cfg)
    assert out["architectures"] == ["Qwen3ForCausalLM"] and out["tie_word_embeddings"] is True and out["hidden_size"] == 2048
    assert "architectures" not in cfg["text_config"]
    with pytest.raises(ValueError):
        M.standalone_config({"text_config": {"model_type": "llama"}})


# ---- splice positions on a toy config: 6 text ids around 4 visual placeholders, hidden size 3

def toy():
    vocab, hidden = 10, 3
    table = torch.arange(vocab * hidden, dtype=torch.float32).view(vocab, hidden)
    input_ids = torch.tensor([1, 2, 0, 0, 0, 0, 3, 4, 5, 6])          # 0 = pad id at the visual positions
    vis = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0, 0]).bool()
    ev = -torch.arange(1, 13, dtype=torch.float32).view(4, hidden)
    return table, input_ids, vis, ev


def test_visual_positions():
    _, _, vis, _ = toy()
    assert M.visual_positions(vis.int().tolist()) == [2, 3, 4, 5]
    assert M.visual_positions([0, 0]) == []


def test_splice_puts_evidence_rows_in_order_and_keeps_text():
    table, ids, vis, ev = toy()
    out = M.splice_embeddings(table[ids], vis, ev)
    assert out.shape == (10, 3)
    for k, pos in enumerate(M.visual_positions(vis.int().tolist())):
        assert torch.equal(out[pos], ev[k])
    for pos in (0, 1, 6, 7, 8, 9):
        assert torch.equal(out[pos], table[ids[pos]])


def test_splice_casts_to_text_dtype_and_checks_count():
    table, ids, vis, ev = toy()
    out = M.splice_embeddings(table[ids].to(torch.bfloat16), vis, ev)
    assert out.dtype == torch.bfloat16
    with pytest.raises(ValueError):
        M.splice_embeddings(table[ids], vis, ev[:3])


def test_prompt_is_cut_at_first_answer_token():
    labels = [-100] * 8 + [65, 7, 8]
    assert M.first_answer_index(labels) == 8
    with pytest.raises(ValueError):
        M.first_answer_index([-100, -100])
    table, ids, vis, ev = toy()
    prompt = M.splice_embeddings(table[ids], vis, ev)[: M.first_answer_index([-100] * 7 + [1, 2, 3])]
    assert prompt.shape[0] == 7 and torch.equal(prompt[5], ev[3])


def test_prompt_len_limit():
    assert M.prompt_len_limit([1100, 1180, 1150]) == 1180 + M.LEN_MARGIN
    with pytest.raises(ValueError):
        M.prompt_len_limit([])


# ---- A/B token ids

def test_a_b_ids():
    table = {"A": [32], "B": [33]}
    assert M.a_b_ids(lambda s: table[s]) == [32, 33]
    with pytest.raises(RuntimeError):
        M.a_b_ids(lambda s: [1, 2])
    assert M.OPTIONS == ["yes", "no"] and M.LETTER_NAMES == ("A", "B")


# ---- gate logic

def test_margin_and_p_yes():
    assert M.margin_ab([3.0, 1.0]) == 2.0
    assert M.p_yes_from_margin(0.0) == 0.5
    assert math.isclose(M.p_yes_from_margin(math.log(4)), 0.8)
    assert M.p_yes_from_margin(-800.0) == pytest.approx(0.0) and M.p_yes_from_margin(800.0) == 1.0


def test_flip_at_the_live_cutoff():
    cut = math.log(M.MIN_P / (1 - M.MIN_P))
    assert M.MIN_P == 0.8
    assert not M.is_flip(cut + 0.5, cut + 0.1)
    assert M.is_flip(cut + 0.01, cut - 0.01)
    assert not M.is_flip(-3.0, -2.0)


def test_gate_pass():
    ref = [[5.0, 1.0], [0.0, 2.0]]
    new = [[5.05, 1.0], [0.0, 2.1]]
    g = M.gate(ref, new)
    assert g["ok"] and g["flips"] == 0 and g["n"] == 2 and g["max_abs_margin_error"] == pytest.approx(0.1)


def test_gate_fails_on_margin_error_and_on_flip():
    assert not M.gate([[2.0, 0.0]], [[2.2, 0.0]])["ok"]                       # 0.2 > 0.125
    g = M.gate([[1.40, 0.0]], [[1.35, 0.0]])                                  # error 0.05, but across ln 4 = 1.386
    assert g["max_abs_margin_error"] <= M.MARGIN_TOL and g["flips"] == 1 and not g["ok"]
    assert M.gate([[2.0, 0.0]], [[2.125, 0.0]])["ok"]                         # the tolerance itself passes


def test_gate_rejects_bad_input():
    with pytest.raises(ValueError):
        M.gate([], [])
    with pytest.raises(ValueError):
        M.gate([[0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]])


def test_windows_and_times():
    starts = M.window_starts(30.0)
    assert len(starts) == 3 and starts == sorted(starts) and starts[0] >= 0 and starts[-1] <= 30.0 - M.WINDOW_S
    assert M.window_starts(1.0) == [0.0, 0.0, 0.0]                            # shorter than a window: clamped to 0
    t = M.window_times(5.0)
    assert len(t) == 32 and t[0] == 5.0 and t[-1] == pytest.approx(7.0)


def test_cache_hit_rate_and_stats():
    assert M.cache_hit_rate([0, 96], [100, 100]) == pytest.approx(0.48)
    assert M.cache_hit_rate([None, 1], [10, 10]) is None
    assert M.cache_hit_rate([], []) is None
    s = M.latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["p50_s"] == 3.0 and s["n"] == 5 and s["p95_s"] == pytest.approx(4.8)


def test_gpu_peak_with_fake_reader():
    vals = iter([100, 300, 200, 50, 50, 50, 50])
    p = M.GpuPeak(read=lambda: next(vals, 50), period_s=0.001)
    p.start()
    assert p.stop() >= 300


def test_gpu_guard():
    with pytest.raises(RuntimeError):
        M.require_gpu_ok(False)
    M.require_gpu_ok(True)


# ---- T139: CPU image packages, missing-checkpoint check

def test_check_checkpoint_names_missing_files(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError) as e:
        M.check_checkpoint(str(tmp_path))
    msg = str(e.value)
    assert "model.safetensors" in msg and "tokenizer.json" in msg and "extract_main" in msg
    assert "'config.json'" not in msg


def test_check_checkpoint_passes_when_complete(tmp_path):
    for fn in ("model.safetensors", "config.json", *M.TOKENIZER_FILES):
        (tmp_path / fn).write_text("x")
    M.check_checkpoint(str(tmp_path))


def test_cpu_image_packages_cover_extract_lm_imports():
    import ast
    import inspect
    import textwrap
    mods = set()
    for fn in (M.extract_lm, M.tensor_sha256):
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add(node.module.split(".")[0])
    third_party = mods - set(sys.stdlib_module_names)
    pins = {p.split("==")[0] for p in [M.TORCH_CPU, *M.PIP_CPU]}
    assert third_party <= pins, third_party - pins
    assert "numpy" in pins                      # `.numpy()` in tensor_sha256 and safetensors.torch need it
    assert M.TORCH_CPU == "torch==2.14.0"
