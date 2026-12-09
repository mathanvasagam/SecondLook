"""T141: V-JEPA-LM scoring on vLLM inside the confirm service (scripts/modal_vjlm_confirm.py, LV_VJLM=vllm).
No GPU, no vLLM import: the engine, the model and its remote code are fakes."""
import importlib.util
import math
import pathlib
import sys
import threading
import types

import pytest
import torch

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_vjlm_confirm.py"
H, N_VIS, VOCAB = 8, 4, 100
LETTER_IDS = [3, 4]                          # A, B in the fake vocabulary


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    monkeypatch.delenv("LV_VJLM", raising=False)
    import modal_vjlm_confirm
    return modal_vjlm_confirm


@pytest.fixture
def vv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    import modal_vjlm_vllm
    return modal_vjlm_vllm


def fresh_module(monkeypatch, vjlm: str | None):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    if vjlm is None:
        monkeypatch.delenv("LV_VJLM", raising=False)
    else:
        monkeypatch.setenv("LV_VJLM", vjlm)
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t141", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ fakes
class FakeRemote(types.ModuleType):
    """The model's remote code (processing_jepa_llm): `build_scoring_example`, `mc_prompt`, `VIS`, `IGNORE` as `shared_scores` uses them."""
    VIS = "<|vis|>"
    IGNORE = -100

    def mc_prompt(self, q, options):
        return f"{q}|{','.join(options)}"

    def build_scoring_example(self, tok, text, n_vis):
        body = text[len(self.VIS) + 1:]
        ids = [1, 2] + [9] * n_vis + [20 + ord(ch) % 50 for ch in body] + [5, 6]       # 5, 6: the answer tokens
        return {"input_ids": ids, "labels": [-100] * (len(ids) - 2) + [5, 6], "vis_mask": [int(i == 9) for i in ids]}


REMOTE_NAME = "fake_jepa_remote_t141"


@pytest.fixture
def remote(monkeypatch):
    mod = FakeRemote(REMOTE_NAME)
    monkeypatch.setitem(sys.modules, REMOTE_NAME, mod)
    return mod


def _table():
    g = torch.Generator().manual_seed(0)
    return torch.randn(VOCAB, H, generator=g)


def scores_of(emb) -> list:
    """The fake LM: the two letter scores are fixed functions of the prompt embeddings (the same for the engine and the reference)."""
    return [float(emb.sum()), float(emb[:, 0].sum()) - 0.5]


class FakeModel:
    """Stand-in of the Transformers model: the splice `_embed` of the checkpoint, the loader and the encoder."""
    device = "cpu"
    tokenizer = object()
    table = _table()

    def __init__(self, ev):
        self.ev, self.encoded, self.loaded = ev, 0, 0

    def _embed(self, ids, vis, ev):
        emb = self.table[ids]
        return emb.masked_scatter(vis.unsqueeze(-1), ev.to(emb.dtype))

    def load_video(self, path, start_sec=None, end_sec=None):
        self.loaded += 1
        return "video", "times"

    def encode_video(self, video, ft):
        self.encoded += 1
        return self.ev

    def choose(self, video, q, options, evidence=None):
        return 0, reference_scores(self, evidence, [q])[0]


FakeModel.__module__ = REMOTE_NAME


def reference_scores(model, ev, questions) -> list:
    """What `shared_scores` computes in the Transformers arm: the LM scores at the first answer position, built independently of vllm_prompts."""
    mod = sys.modules[REMOTE_NAME]
    out = []
    for q in questions:
        e = mod.build_scoring_example(None, f"{mod.VIS}\n{mod.mc_prompt(q, ['yes', 'no'])}", ev.shape[1])
        first = next(i for i, lab in enumerate(e["labels"]) if lab != mod.IGNORE)
        emb = model._embed(torch.tensor([e["input_ids"]]), torch.tensor([e["vis_mask"]]).bool(), ev)[0, :first]
        out.append(scores_of(emb))
    return out


class FakeLlm:
    """vLLM engine stand-in: one entry of `calls` (the number of prompts) per `generate`; the letters' log-probs come from `scores_of`."""

    def __init__(self):
        self.calls, self.prompts = [], []

    def generate(self, prompts, sampling, use_tqdm=True):
        self.calls.append(len(prompts))
        outs = []
        for p in prompts:
            self.prompts.append(p["prompt_embeds"])
            a, b = scores_of(p["prompt_embeds"])
            top = {LETTER_IDS[0]: types.SimpleNamespace(logprob=a), LETTER_IDS[1]: types.SimpleNamespace(logprob=b),
                   7: types.SimpleNamespace(logprob=-9.0)}
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])], num_cached_tokens=0))
        return outs


class Vp:
    sync = staticmethod(lambda d: None)
    finite_scores = staticmethod(lambda s: all(math.isfinite(x) for x in s))
    softmax_scores = staticmethod(lambda s: [1 / (1 + pow(2.718281828459045, s[1] - s[0])), 0.0])


class Lease:
    def renew(self, s=None):
        pass


class EvCache:
    """A pre-encoded window (T73): `lookup` hits."""

    def __init__(self, ev):
        self.entry = {"ev": ev, "n": 8, "span": 3.5, "stages": {}}

    def lookup(self, session, window):
        return "cached", self.entry

    def stats(self):
        return {"hits": 1}


def scorer_for(mv, vv, llm, max_model_len=4096):
    return mv.VjlmVllmScorer((llm, object(), LETTER_IDS, max_model_len, 0.0), vv=vv)


def run(mv, monkeypatch, model, scorer, qs, **kw):
    monkeypatch.setattr(mv, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    monkeypatch.setattr(mv, "direct_frames", lambda j, t: ("video", "times", list(range(32))))
    monkeypatch.setattr(mv, "shared_scores", lambda m, ev, questions: reference_scores(m, ev, questions))
    args = (Vp, model, Lease(), threading.Lock(), [b"x"] * 8, [i * 0.5 for i in range(8)], qs)
    return mv.confirm_clip(*args, **kw, scorer=scorer)


QS = ["Is it true that the person is opening a door?", "Is it true that the person is closing a door?", "Does the person drink?"]


def make_ev():
    return torch.randn(1, N_VIS, H, generator=torch.Generator().manual_seed(1))


# ------------------------------------------------------------------------------------------------ env and order
def test_env_selection_default_is_hf_and_vllm_loads_no_vllm(monkeypatch):
    assert fresh_module(monkeypatch, None).VJLM_MODE == "hf"
    assert fresh_module(monkeypatch, "").VJLM_VLLM is False
    assert fresh_module(monkeypatch, "hf").VJLM_VLLM is False
    before = "vllm" in sys.modules
    m = fresh_module(monkeypatch, "vllm")
    assert (m.VJLM_MODE, m.VJLM_VLLM) == ("vllm", True) and ("vllm" in sys.modules) == before     # no vLLM import at load
    with pytest.raises(ValueError, match="LV_VJLM"):
        fresh_module(monkeypatch, "vlm")


def test_gpu_util_default_and_range(mv):
    assert mv.vjlm_gpu_util({}) == 0.15 and mv.vjlm_gpu_util({"LV_VJLM_GPU_UTIL": "0.2"}) == 0.2
    for bad in ("0", "1", "1.5", "-0.1"):
        with pytest.raises(ValueError, match="LV_VJLM_GPU_UTIL"):
            mv.vjlm_gpu_util({"LV_VJLM_GPU_UTIL": bad})
    assert [mv.vjlm_mode(v) for v in (None, "", "hf", "vllm")] == ["hf", "hf", "hf", "vllm"]


def test_start_order_puts_the_vjlm_engine_before_the_transformers_model_and_prints_free_memory(mv):
    order, lines = [], []
    free = iter([20000, 9000, 6000, 5500, 2500])

    def step(name):
        return lambda: order.append(name) or f"<{name}>"
    steps = mv.model_steps("bac_vllm", step("bac"), step("vjlm"), step("sam"), "vllm", step("vengine"))
    out = mv.load_models(steps, lambda: next(free), lines.append)
    assert order == ["bac", "vengine", "vjlm", "sam"] and list(out) == ["bac_vllm", "vjlm_vllm", "vjlm", "sam3"]
    assert [ln.split("free GPU memory ")[1] for ln in lines] == ["before any load: 20000 MiB", "after bac_vllm: 9000 MiB",
                                                                "after vjlm_vllm: 6000 MiB", "after vjlm: 5500 MiB", "after sam3: 2500 MiB"]
    assert [n for n, _ in mv.model_steps("off", step("b"), step("v"), step("s"), "vllm", step("e"))] == ["vjlm_vllm", "vjlm", "sam3"]
    assert [n for n, _ in mv.model_steps("bac_vllm", step("b"), step("v"), step("s"))] == ["bac_vllm", "vjlm", "sam3"]      # hf: as before
    with pytest.raises(ValueError):
        mv.model_steps("off", step("b"), step("v"), None, "vllm")


# ------------------------------------------------------------------------------------------------ scoring
def test_one_generate_per_confirm_and_the_reply_equals_the_transformers_arm(mv, vv, remote, monkeypatch):
    ev = make_ev()
    hf = run(mv, monkeypatch, FakeModel(ev), None, QS, path="direct", prefill="shared")
    llm = FakeLlm()
    vl = run(mv, monkeypatch, FakeModel(ev), scorer_for(mv, vv, llm), QS, path="direct", prefill="shared")
    assert llm.calls == [len(QS)]                                           # all questions in one generate
    assert set(hf) == set(vl) and vl["scores"] == hf["scores"] and vl["p_yes"] == hf["p_yes"]
    assert len(vl["p_yes"]) == len(QS) and all(len(s) == 2 for s in vl["scores"])
    for k in ("path", "prefill", "frames", "from_ring", "selected_index", "frame_times", "evidence", "nonfinite_scores"):
        assert vl[k] == hf[k]
    for k in ("sec", "score_sec", "gate_wait_s"):
        assert isinstance(vl[k], float)
    m1 = run(mv, monkeypatch, FakeModel(ev), scorer_for(mv, vv, llm), QS[:1], path="mp4", prefill="shared")
    assert llm.calls == [len(QS), 1] and len(m1["p_yes"]) == 1


def test_separate_prefill_and_the_mp4_reference_path_use_the_engine_too(mv, vv, remote, monkeypatch):
    ev = make_ev()
    llm = FakeLlm()
    model = FakeModel(ev)
    out = run(mv, monkeypatch, model, scorer_for(mv, vv, llm), QS, path="mp4", prefill="separate")     # hf: VjlmScorer.choose per question
    assert llm.calls == [len(QS)] and out["scores"] == reference_scores(model, ev, QS) and out["load_sec"] is not None


def test_compare_has_the_same_keys_in_both_modes_and_scores_each_path_once(mv, vv, remote, monkeypatch):
    ev = make_ev()
    hf = run(mv, monkeypatch, FakeModel(ev), None, QS, compare=True)
    llm = FakeLlm()
    vl = run(mv, monkeypatch, FakeModel(ev), scorer_for(mv, vv, llm), QS, compare=True)
    assert set(vl["compare"]) == set(hf["compare"]) and set(vl["compare"]["max_abs_diff"]) == set(hf["compare"]["max_abs_diff"])
    assert llm.calls == [len(QS), len(QS)] and vl["scores"] == hf["scores"]       # mp4 and direct, one generate each
    assert vl["compare"]["max_abs_diff"]["shared_vs_separate_mp4"] == 0.0


def test_preencoded_evidence_feeds_the_embedding_matrix(mv, vv, remote, monkeypatch):
    ev = make_ev()
    model = FakeModel(torch.zeros(1, N_VIS, H))          # a model that would encode zeros: the cache must win
    llm = FakeLlm()
    monkeypatch.setattr(mv, "shared_scores", lambda *a: pytest.fail("the Transformers LM must not run"))
    out = mv.confirm_clip(Vp, model, Lease(), threading.Lock(), None, None, QS, "s", "mp4", "shared", False, [0.0, 3.5], object(),
                          EvCache(ev), scorer_for(mv, vv, llm))
    assert out["evidence"] == "cached" and model.encoded == 0 and model.loaded == 0 and llm.calls == [len(QS)]
    assert out["scores"] == reference_scores(FakeModel(ev), ev, QS)
    for emb in llm.prompts:                              # the visual positions hold the cached evidence rows, in order
        assert torch.equal(emb[2:2 + N_VIS], ev[0]) and emb.shape[1] == H


def test_a_prompt_longer_than_the_engine_limit_is_a_clear_error(mv, vv, remote):
    with pytest.raises(ValueError, match="max_model_len"):
        scorer_for(mv, vv, FakeLlm(), max_model_len=10).scores(FakeModel(make_ev()), make_ev(), QS)


def test_nonfinite_scores_count_and_score_as_uninformative(mv, vv, remote, monkeypatch):
    llm = FakeLlm()
    sc = scorer_for(mv, vv, llm)
    monkeypatch.setattr(sc, "scores", lambda model, ev, qs: [[float("nan"), 1.0], [2.0, 0.0]][:len(qs)])
    sc_, _sec, bad = mv._score(Vp, FakeModel(make_ev()), make_ev(), QS[:2], "shared", sc)
    assert bad == 1 and sc_ == [[0.0, 0.0], [2.0, 0.0]]


# ------------------------------------------------------------------------------------------------ engine and memory
def test_engine_settings_follow_modal_vjlm_vllm_with_the_service_defaults(mv, vv, monkeypatch):
    made = []

    class Llm:
        def __init__(self, **kw):
            made.append(kw)

    class Sampling:
        def __init__(self, **kw):
            self.kw = kw
    tok = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [3 if s == "A" else 4])
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=Llm, SamplingParams=Sampling))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
        from_pretrained=lambda path: tok)))
    fake_vv = types.SimpleNamespace(QUESTION_CLASSES=("Opening a door",), load_processing=lambda: ("mod", "tok", {"num_frames": 8, "evidence_cells": 2}),
                                    scoring_examples=lambda mod, t, qs, n_vis: [{"first": 100 * n_vis + len(q)} for q in qs],
                                    prompt_len_limit=vv.prompt_len_limit, make_engine=vv.make_engine)
    vp = types.SimpleNamespace(prompt_yesno=lambda p: f"Q:{p}", phrase=lambda n: n)
    _llm, sampling, ids, limit, _sec = mv.make_vjlm_engine(vp, mv.vjlm_gpu_util({}), fake_vv)
    kw = made[0]
    assert limit == 100 * 16 + len("Q:Opening a door") + vv.LEN_MARGIN                # n_vis = (8 // 2) * 2 ** 2 = 16
    assert kw["model"] == vv.LM_PATH and kw["gpu_memory_utilization"] == 0.15 and kw["max_num_seqs"] == vv.MAX_NUM_SEQS == 8
    assert kw["max_model_len"] == limit and kw["enable_prompt_embeds"] is True and kw["dtype"] == "bfloat16"
    assert ids == [3, 4] and sampling.kw == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": [3, 4]}


def test_free_hf_lm_drops_the_layers_keeps_the_embedding_and_prints_the_memory(mv):
    torch_nn = torch.nn

    class Lm(torch_nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch_nn.Module()
            self.model.embed_tokens = torch_nn.Embedding(50, 16)
            self.model.layers = torch_nn.ModuleList([torch_nn.Linear(16, 16, bias=False) for _ in range(4)])
            self.lm_head = torch_nn.Linear(16, 50, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight          # tied, as in the checkpoint

        def get_input_embeddings(self):
            return self.model.embed_tokens
    model = types.SimpleNamespace(language_model=Lm())
    lines, allocated = [], iter([300.0, 120.0])
    out = mv.free_hf_lm(model, lines.append, lambda: next(allocated))
    lm = model.language_model
    assert len(lm.model.layers) == 0 and lm.model.embed_tokens.weight.shape == (50, 16) and lm.lm_head.weight is lm.model.embed_tokens.weight
    assert out["param_mib"] == pytest.approx(4 * 16 * 16 * 4 / 2 ** 20) and (out["allocated_before_mib"], out["allocated_after_mib"]) == (300.0, 120.0)
    assert len(lines) == 1 and "freed" in lines[0] and "180 MiB" in lines[0]
    untied = Lm()
    untied.lm_head = torch_nn.Linear(16, 50, bias=False)
    mv.free_hf_lm(types.SimpleNamespace(language_model=untied), lines.append, lambda: 0.0)
    assert isinstance(untied.lm_head, torch_nn.Identity)                      # an untied output head is freed too


# ------------------------------------------------------------------------------------------------ T158: vLLM memory in GiB
A10_GIB, L40S_GIB, A100_GIB = 22.6, 44.5, 39.4          # total memory as a card reports it (GiB); only the ratios matter


def test_gib_defaults_are_todays_shares_of_an_a10(mv):
    assert (mv.BAC_DEFAULT_GIB, mv.VJLM_DEFAULT_GIB) == (11.3, 5.65)
    assert mv.bac_util_for_card(A10_GIB, {}) == (0.5, "LV_ATTRIB_GIB", 11.3)
    assert mv.vjlm_util_for_card(A10_GIB, {}) == (0.25, "LV_VJLM_GIB", 5.65)


def test_the_same_gib_is_a_smaller_share_on_a_bigger_card(mv):
    bac = [mv.bac_util_for_card(t, {})[0] for t in (A10_GIB, A100_GIB, L40S_GIB)]
    assert bac == [0.5, round(11.3 / 39.4, 4), round(11.3 / 44.5, 4)] and bac[0] > bac[1] > bac[2]
    assert mv.vjlm_util_for_card(L40S_GIB, {})[0] == round(5.65 / 44.5, 4)
    assert mv.bac_util_for_card(A10_GIB, {"LV_ATTRIB_GIB": "9"})[0] == round(9 / 22.6, 4)
    assert mv.vjlm_util_for_card(A10_GIB, {"LV_VJLM_GIB": "4.5", "LV_ATTRIB_GIB": "9"})[::2] == (round(4.5 / 22.6, 4), 4.5)


def test_the_fraction_variables_still_win_when_set(mv):
    assert mv.bac_util_for_card(L40S_GIB, {"LV_BAC_GPU_UTIL": "0.4", "LV_ATTRIB_GIB": "30"}) == (0.4, "LV_BAC_GPU_UTIL", round(0.4 * L40S_GIB, 2))
    assert mv.vjlm_util_for_card(L40S_GIB, {"LV_VJLM_GPU_UTIL": "0.2", "LV_VJLM_GIB": "30"}) == (0.2, "LV_VJLM_GPU_UTIL", round(0.2 * L40S_GIB, 2))
    assert mv.bac_util_for_card(A10_GIB, {"LV_BAC_GPU_UTIL": ""})[1] == "LV_ATTRIB_GIB"       # empty = unset
    with pytest.raises(ValueError, match="LV_BAC_GPU_UTIL"):                                   # the old range check stays
        mv.bac_util_for_card(A10_GIB, {"LV_BAC_GPU_UTIL": "1.2"})
    with pytest.raises(ValueError, match="LV_VJLM_GPU_UTIL"):
        mv.vjlm_util_for_card(A10_GIB, {"LV_VJLM_GPU_UTIL": "0"})


def test_gib_settings_out_of_range_are_errors(mv):
    for bad in ("0", "-1", "nan"):
        with pytest.raises(ValueError, match="LV_ATTRIB_GIB"):
            mv.bac_util_for_card(A10_GIB, {"LV_ATTRIB_GIB": bad})
    with pytest.raises(ValueError, match="LV_VJLM_GIB.*between 0 and 1"):       # the card is too small for the setting
        mv.vjlm_util_for_card(15.0, {"LV_VJLM_GIB": "15"})
    with pytest.raises(ValueError, match="LV_ATTRIB_GIB"):
        mv.bac_util_for_card(15.0, {"LV_ATTRIB_GIB": "20"})


def test_memory_plan_and_the_start_line_print_both_values(mv):
    plan = mv.memory_plan(A10_GIB, True, True, {})
    assert plan == {"card_gib": 22.6, "bac": {"util": 0.5, "source": "LV_ATTRIB_GIB", "gib": 11.3},
                    "vjlm": {"util": 0.25, "source": "LV_VJLM_GIB", "gib": 5.65}}
    line = mv.memory_line(plan)
    assert "22.6 GiB" in line and "11.3 GiB = gpu_memory_utilization 0.5" in line and "5.65 GiB = gpu_memory_utilization 0.25" in line
    only_vjlm = mv.memory_plan(L40S_GIB, False, True, {"LV_VJLM_GPU_UTIL": "0.1"})
    assert only_vjlm["bac"] is None and only_vjlm["vjlm"]["util"] == 0.1 and "BAC-4B off" in mv.memory_line(only_vjlm)
    assert mv.memory_plan(0.0, False, False, {}) == {"card_gib": 0.0, "bac": None, "vjlm": None}      # no vLLM engine: nothing computed


def test_the_fraction_functions_keep_their_old_behaviour(mv):
    assert mv.bac_gpu_util({}) == 0.50 and mv.vjlm_gpu_util({}) == 0.15
    assert mv.bac_gpu_util({"LV_BAC_GPU_UTIL": "0.4"}) == 0.4 and mv.vjlm_gpu_util({"LV_VJLM_GPU_UTIL": "0.2"}) == 0.2
