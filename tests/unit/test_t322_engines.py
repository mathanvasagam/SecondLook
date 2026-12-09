"""T322: engines and prompts as their authors use them. Reproducers ported from the audit verification record (logs/audit_verify/F06,
F15, F16; audit/AUDIT_20261128.md F06 3a/3b, F15, F16). Each `*_defect` test asserts the correct behaviour and fails on main. No GPU, no
vLLM, no Modal: `vllm` and `transformers` are fakes that record the engine and sampling arguments; stored logs are read only (a test that
needs one skips when it is absent).

vLLM 0.34.0 sources the settings are checked against (tag v0.34.0 of github.com/vllm-project/vllm):
- vllm/sampling_params.py lines 367-372 (`logprob_token_ids`: "logprobs for exactly these token IDs will be returned ... useful for
  scoring tasks"), 943-972 (`_validate_logprobs`: at most MAX_LOGPROB_TOKEN_IDS = 128 ids, line 36; not capped by max_logprobs).
- vllm/config/multimodal.py lines 699-712 (`get_limit_per_prompt`: an unspecified modality is allowed 999 items).
- vllm/config/scheduler.py lines 47-52 (max_num_batched_tokens: tokens processed in one iteration), 350-351 (the encoder budget follows it),
  391-397 (above max_num_seqs x max_model_len: a warning).
- vllm/multimodal/encoder_budget.py `_get_max_items` (items in the encoder profile: min(budget // tokens per item, seqs x items per prompt)).
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest

from secondlook.eval.vlmprobe import SPAN_S, frames_note
from secondlook.watch import confirm as C
from secondlook.watch import tts as T
from secondlook.watch import vllm_backend as vb

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
APPLOGS = LOGS / "live_final/applogs.out"     # the 22 Nov live start: both confirm engines' vLLM settings as logged


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm
    return modal_vjlm_confirm


# ------------------------------------------------------------------------------------------------ fakes
class _Sampling:
    def __init__(self, **kw):
        self.kw = kw


def fake_vllm(monkeypatch, request_tokens: int = 1645, letter_ids=(3, 4, 5)):
    """`vllm` and `transformers` stand-ins; -> the list the LLM(...) keyword arguments go to. The processor counts `request_tokens` for a
    full BAC-4B request (1,645 = the logged 1,709 less PHRASE_MARGIN) and keeps the Qwen3-VL default size."""
    made: list = []

    class LLM:
        def __init__(self, *a, **kw):
            made.append(kw)

    tok = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [letter_ids["ABC".index(s)]] if s in "ABC" and s
                                else [abs(hash(s)) % 1000 + 10])

    class Proc:
        tokenizer = tok
        image_processor = types.SimpleNamespace(size={"longest_edge": 16777216, "shortest_edge": 65536})

        def apply_chat_template(self, *a, **k):
            return "chat"

        def __call__(self, text=None, images=None, return_tensors=None, **k):
            return {"input_ids": [[0] * request_tokens]}

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=_Sampling))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *a, **k: Proc()),
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: types.SimpleNamespace(
            encode=lambda s, add_special_tokens=False: [ord(s)]))))
    return made


def jpg(v=100, w=160, h=90):
    return cv2.imencode(".jpg", np.full((h, w, 3), (v, v, v), np.uint8))[1].tobytes()


def ring(t_last, step=0.25, session="s"):
    rings = C.SessionRings()
    rings.push(session, [(k * step, jpg()) for k in range(round(t_last / step) + 1)])
    return rings


LETTER_IDS = [3, 4, 5]


class JsonProc:
    """BAC-4B processor stand-in: the chat template returns the JSON of the messages, so the question text is readable."""

    def __init__(self):
        self.tokenizer = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [LETTER_IDS["ABC".index(s)]])
        self.image_processor = types.SimpleNamespace(size={"shortest_edge": 64, "longest_edge": 10 ** 9})

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        return json.dumps(msgs)


class LetterLlm:
    def __init__(self):
        self.requests, self.sampling = [], []

    def generate(self, reqs, sampling, use_tqdm=True):
        self.sampling.append(sampling)
        outs = []
        for r in reqs:
            self.requests.append(r)
            top = {i: types.SimpleNamespace(logprob=math.log(1 / 8)) for i in range(8)}
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])]))
        return outs


def question_text(request) -> str:
    msgs = json.loads(request["prompt"])
    return next(p["text"] for p in msgs[0]["content"] if p["type"] == "text")


def stated_span(text: str) -> float:
    m = re.search(r"spanning ([0-9.]+) seconds", text)
    assert m, text
    return float(m.group(1))


class YesNoTok:
    def encode(self, s, add_special_tokens=False):
        ids = {"yes": 1, "Yes": 2, "YES": 3, "no": 4, "No": 5, "NO": 6, "A": 7, "B": 8, "C": 9, "D": 10, "E": 11,
               " yes": 12, " Yes": 13, " YES": 14, " no": 15, " No": 16, " NO": 17}      # 1c54b0c: leading-space variants
        return [ids.get(s, 500 + len(s))]


class TextProc:
    tokenizer = YesNoTok()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join("<img>" if p["type"] == "image" else p["text"] for p in messages[0]["content"])


class YesNoLlm:
    def __init__(self):
        self.prompts, self.sampling = [], []

    def generate(self, requests, sampling, use_tqdm=True):
        self.prompts += [r["prompt"] for r in requests]
        self.sampling.append(sampling)
        probs = {1: 0.3, 4: 0.6, 7: 0.05, 8: 0.05}
        ids = sampling.get("logprob_token_ids") if isinstance(sampling, dict) else None
        if ids:      # as vLLM 0.34.0: exactly these ids (plus the sampled token, id 4)
            probs = {i: probs.get(i, 1e-6) for i in [*ids, 4]}
        lp = {i: types.SimpleNamespace(logprob=math.log(p)) for i, p in probs.items()}
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="x", logprobs=[lp])]) for _ in requests]


def text_scorer(llm, **kw):
    return vb.VllmScorer("fake/model", llm=llm, processor=TextProc(), sampling_factory=lambda **k: k,
                         structured_factory=lambda schema: ("json", schema), **kw)


# ------------------------------------------------------------------------------------------------ F06 3a: exact yes/no ids (requirement 1)
def test_f06_3a_yes_no_ids_are_read_exactly_by_default_defect():
    """F06 3a (logs/audit_verify/F06/test_f06.py::test_c3a_token_masses_floor_defect): EXACT_YES_NO True; every yes/no read of the proposer
    (the window batch, the null prior, the warm-up) asks for exactly the yes and no ids."""
    assert vb.EXACT_YES_NO is True
    llm = YesNoLlm()
    sc = text_scorer(llm)
    ids = sorted({1, 2, 3, 12, 13, 14}) + sorted({4, 5, 6, 15, 16, 17})      # 1c54b0c: with the leading-space variants
    (_y, _n, miss), = sc.yes_no_batch([jpg()], ["Is someone sitting?"])
    assert llm.sampling[-1] == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": ids} and miss == 0
    sc.yes_no_null([jpg()], "Is someone sitting?", "grey")
    assert llm.sampling[-1]["logprob_token_ids"] == ids
    sc.warm()
    assert llm.sampling[-1] == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": ids}
    sc.letters([jpg()], "pick", 2)                 # the option and tag reads keep the top list
    assert llm.sampling[-1] == {"max_tokens": 1, "temperature": 0.0, "logprobs": vb.LOGPROBS}
    assert sc.stats()["exact_yes_no"] is True


def test_f06_3a_the_rule_check_verifier_follows_the_scorer():
    """modal_live.verify_requests reads `scorer.exact_yes_no`: with the default scorer it asks for the exact ids too."""
    import modal_live as L
    sc = text_scorer(YesNoLlm())
    _reqs, sp = L.verify_requests(sc, [{"frames": [jpg()], "question": "Is the cup red?"}])
    assert sp == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": sc.yes_ids + sc.no_ids}


def test_f06_3a_off_switch_keeps_the_top_list():
    llm = YesNoLlm()
    text_scorer(llm, exact_yes_no=False).yes_no_batch([jpg()], ["Q?"])
    assert llm.sampling[-1] == {"max_tokens": 1, "temperature": 0.0, "logprobs": vb.LOGPROBS}


# ------------------------------------------------------------------------------------------------ F06 3b: BAC-4B reads its ids (requirement 2)
def test_f06_3b_bac_live_read_asks_for_the_letter_ids_defect(mv, monkeypatch):
    """F06 3b (logs/audit_verify/F06/test_f06.py::test_c3b_bac_engine_reads_top20_defect): make_engine's sampling reads the three letter
    ids with logprob_token_ids, the sampling `warm_label_ids` compiles."""
    fake_vllm(monkeypatch)
    _llm, sampling, ids, _proc, _s = mv.make_engine(0.1, path="/x", quant="none")
    assert ids == LETTER_IDS and sampling.kw == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": LETTER_IDS}
    warmed = []
    mv.warm_label_ids([("BAC-4B", types.SimpleNamespace(generate=lambda reqs, sp, use_tqdm=True: warmed.append(sp) or [None]),
                        ids, {})], log=lambda *a: None, make_sampling=lambda i: _Sampling(max_tokens=1, temperature=0.0,
                                                                                          logprob_token_ids=list(i)))
    assert warmed[0].kw == sampling.kw


def test_f06_3b_restart_warm_request_uses_the_live_sampling(mv):
    llm = LetterLlm()
    sp = _Sampling(max_tokens=1, temperature=0.0, logprob_token_ids=LETTER_IDS)
    vl = mv.BacVllmAttrib(engine=(llm, sp, LETTER_IDS, JsonProc(), 0.0), rebuild=lambda: (llm, sp, LETTER_IDS, JsonProc(), 0.0))
    vl.restart()
    assert llm.sampling[-1] is sp


# ------------------------------------------------------------------------------------------------ F15 1: the scorer's long_side (requirement 3)
def test_f15_1_processor_size_follows_the_scorer_long_side_defect(monkeypatch):
    """F15 claim 1 (logs/audit_verify/F15/test_f15_verify.py::test_c1_*): the processor cap is long_side squared, also on a restart."""
    made = fake_vllm(monkeypatch)
    sc = vb.VllmScorer("Qwen/Qwen3-VL-4B-Instruct", long_side=640)
    assert sc.long_side == 640 and made[0]["mm_processor_kwargs"]["size"]["longest_edge"] == 640 * 640
    assert sc._engine_args[-1] == 640
    sc.warm = lambda: None
    sc.restart()
    assert made[1]["mm_processor_kwargs"]["size"]["longest_edge"] == 640 * 640
    vb.VllmScorer("Qwen/Qwen3-VL-4B-Instruct")
    assert made[2]["mm_processor_kwargs"]["size"]["longest_edge"] == vb.LONG_SIDE ** 2        # the default is unchanged


# ------------------------------------------------------------------------------------------------ F15 2: video 0 (requirement 4)
def test_f15_2_proposer_image_only_engine_sets_video_zero_defect(monkeypatch):
    """F15 claim 2 (test_c2_proposer_image_only_engine_sets_video_zero): vLLM 0.34.0 allows 999 videos when the modality is unset."""
    made = fake_vllm(monkeypatch)
    vb.VllmScorer("Qwen/Qwen3-VL-4B-Instruct")
    assert made[0]["limit_mm_per_prompt"] == {"image": vb.MAX_FRAMES, "video": 0}


def test_f15_2_bac4b_image_only_engine_sets_video_zero_defect(mv, monkeypatch):
    """F15 claim 2 (test_c2_bac4b_image_only_engine_sets_video_zero), on the LLM(...) arguments instead of the source text."""
    made = fake_vllm(monkeypatch)
    mv.make_engine(0.1, path="/x", quant="none")
    assert made[0]["limit_mm_per_prompt"] == {"image": mv.N_FRAMES, "video": 0}


# ------------------------------------------------------------------------------------------------ F15 3: batched tokens (requirement 5)
def _logged_mnbt(model_rx: str) -> int:
    """max_num_batched_tokens logged just before the engine whose `model=` matches (as test_f15_verify._logged)."""
    last = None
    for ln in APPLOGS.read_text(errors="replace").splitlines():
        m = re.search(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", ln)
        if m:
            last = int(m.group(1))
        if re.search(rf"Initializing a V1 LLM engine \(v0\.34\.0\) with config: model='{model_rx}'", ln):
            return last
    raise AssertionError(f"{model_rx} not in {APPLOGS}")


def test_f15_3_batched_prefill_is_off_by_default_and_keeps_the_logged_values(mv, monkeypatch):
    """Send-back: the larger budgets are opt-in (LV_BATCHED_PREFILL=1); unset, both engines get the values the 22 Nov log shows."""
    import modal_vjlm_vllm as VV
    monkeypatch.delenv("LV_BATCHED_PREFILL", raising=False)
    assert mv.batched_prefill() is False and VV.batched_prefill() is False
    made = fake_vllm(monkeypatch, request_tokens=1709 - mv.PHRASE_MARGIN)
    mv.make_engine(0.1, path="/x", quant="none")
    VV.make_engine(0.1, 1136)
    assert made[0]["max_num_batched_tokens"] == 1709 and made[1]["max_num_batched_tokens"] == 1136 == made[1]["max_model_len"]
    monkeypatch.setenv("LV_BATCHED_PREFILL", "0")
    assert mv.bac_batched_tokens(1645) == 1709 and VV.batched_tokens(1136) == 1136


@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), (" 1 ", True), ("1", True)])
def test_f15_3_the_three_switch_readers_agree(mv, value, on):
    import modal_live as L
    import modal_vjlm_vllm as VV
    env = {} if value is None else {"LV_BATCHED_PREFILL": value}
    assert mv.batched_prefill(env) is VV.batched_prefill(env) is L.batched_prefill(env) is on
    assert mv.BATCHED_PREFILL_ENV == VV.BATCHED_PREFILL_ENV == L.BATCHED_PREFILL_ENV == "LV_BATCHED_PREFILL"
    assert mv.BAC_BATCHED_TOKENS_CAP == VV.BATCHED_TOKENS_CAP == 8192


@pytest.mark.parametrize("bad", ["yes", "on", "2"])
def test_f15_3_a_bad_switch_value_is_an_error(mv, bad):
    import modal_live as L
    import modal_vjlm_vllm as VV
    for read in (mv.batched_prefill, VV.batched_prefill, L.batched_prefill):
        with pytest.raises(ValueError, match="LV_BATCHED_PREFILL"):
            read({"LV_BATCHED_PREFILL": bad})


def test_f15_3_bac4b_four_person_check_is_one_prefill_step_defect(mv, monkeypatch):
    """F15 claim 3 (test_c3_bac4b_four_person_check_is_one_prefill_step): with LV_BATCHED_PREFILL=1 and the logged request size (1,709 =
    request + PHRASE_MARGIN), BAC_MAX_NUM_SEQS people fit one scheduler step."""
    if not APPLOGS.is_file():
        pytest.skip(f"stored log {APPLOGS} absent")
    logged = _logged_mnbt("/vol/models/bac4b_merged")
    assert logged == 1709
    monkeypatch.setenv("LV_BATCHED_PREFILL", "1")
    made = fake_vllm(monkeypatch, request_tokens=logged - mv.PHRASE_MARGIN)
    mv.make_engine(0.1, path="/x", quant="none")
    mnbt = made[0]["max_num_batched_tokens"]
    assert mnbt == 4 * 1709 == 6836 and mnbt <= 8192 and mnbt <= mv.BAC_MAX_NUM_SEQS * mv.MAX_MODEL_LEN
    assert math.ceil(mv.BAC_MAX_NUM_SEQS * logged / mnbt) == 1
    assert mv.bac_batched_tokens(3000) == 8192                       # the cap
    assert mv.bac_batched_tokens(9000) == 9064 == mv.batched_tokens(9000)      # never below one request


def test_f15_3_vjlm_multi_question_call_is_one_prefill_step_defect(monkeypatch):
    """F15 claim 3 (test_c3_vjlm_mnbt_equals_max_model_len): max_num_batched_tokens was max_model_len (1,136 logged); with
    LV_BATCHED_PREFILL=1 it is MAX_NUM_SEQS x max_model_len capped at 8192 (the BAC-4B rule): a window's questions (QUESTION_CLASSES, five)
    fit one step and a full batch of MAX_NUM_SEQS two (it took eight)."""
    import modal_vjlm_vllm as VV
    if not APPLOGS.is_file():
        pytest.skip(f"stored log {APPLOGS} absent")
    mml = _logged_mnbt("/vol/models/vjlm_lm_qwen3")
    assert mml == 1136
    monkeypatch.setenv("LV_BATCHED_PREFILL", "1")
    made = fake_vllm(monkeypatch)
    VV.make_engine(0.1, mml)
    mnbt = made[0]["max_num_batched_tokens"]
    assert made[0]["max_model_len"] == mml and mnbt == min(8192, VV.MAX_NUM_SEQS * mml) == 8192
    assert math.ceil(len(VV.QUESTION_CLASSES) * (mml - VV.LEN_MARGIN) / mnbt) == 1
    assert math.ceil(VV.MAX_NUM_SEQS * (mml - VV.LEN_MARGIN) / mnbt) == 2 < VV.MAX_NUM_SEQS
    assert VV.batched_tokens(9000, on=True) == 9000                  # never below max_model_len


# Engine sizes (config.json of Qwen/Qwen3-VL-4B-Instruct and Qwen/Qwen3-1.7B, the V-JEPA-LM language model).
QWEN3VL4B = {"H": 2560, "I": 9728, "vis_H": 1024, "vis_I": 4096, "patch": 16, "merge": 2, "temporal": 2, "deepstack": 3}
QWEN3_17B = {"H": 2048, "I": 6144}
GIB = 2 ** 30


def lm_token_bytes(H: int, I: int) -> int:
    """One token at the MLP stage of a decoder layer (bf16): gate_up [2I], its activation [I], the residual and normed hidden [2H]."""
    return (3 * I + 2 * H) * 2


def vision_patch_bytes(c=QWEN3VL4B) -> int:
    """One patch in the vision tower (bf16): the MLP stage (fc1 and activation [2 vis_I], residual and normed [2 vis_H]), its float32 pixels
    (3 x temporal x patch^2), and its share of the merged output features (1 + deepstack outputs of H per merge^2 patches)."""
    pixels = 3 * c["temporal"] * c["patch"] ** 2 * 4
    return (2 * c["vis_I"] + 2 * c["vis_H"]) * 2 + pixels + (1 + c["deepstack"]) * c["H"] * 2 // c["merge"] ** 2


def bac_profile_gib(mnbt: int, seqs: int = 4, per_item: int = 196, limit: int = 8, mml: int = 2560) -> float:
    """Peak of BAC-4B's profile run: the encoder pass over the profiled images (encoder_budget._get_max_items) or the LM pass over mnbt
    tokens with those images' features cached, whichever is larger."""
    items = max(1, min(mnbt // per_item, seqs * min(limit, mml // per_item)))
    vision = items * per_item * QWEN3VL4B["merge"] ** 2 * vision_patch_bytes()
    lm = mnbt * lm_token_bytes(QWEN3VL4B["H"], QWEN3VL4B["I"]) + items * per_item * QWEN3VL4B["H"] * 2 * (1 + QWEN3VL4B["deepstack"])
    return max(vision, lm) / GIB


def vjlm_profile_gib(mnbt: int) -> float:
    """V-JEPA-LM's LM pass over mnbt prompt-embeds tokens plus the inputs_embeds buffer of mnbt x H (bf16)."""
    return mnbt * (lm_token_bytes(QWEN3_17B["H"], QWEN3_17B["I"]) + QWEN3_17B["H"] * 2) / GIB


def test_r5_activation_estimate_matches_the_logged_peaks_and_the_plan():
    """The estimate reproduces the logged profile peaks (22 Nov: BAC-4B 0.18 GiB at 1,709 tokens with 8 images, V-JEPA-LM 0.05 GiB at
    1,136) and gives the extra memory the plan adds with LV_BATCHED_PREFILL=1 (0.56 and 0.33 GiB)."""
    assert bac_profile_gib(1709) == pytest.approx(0.18, abs=0.01) and vjlm_profile_gib(1136) == pytest.approx(0.05, abs=0.005)
    import modal_live as L
    bac_extra = bac_profile_gib(4 * 1709) - bac_profile_gib(1709)
    vjlm_extra = vjlm_profile_gib(min(8192, 8 * 1136)) - vjlm_profile_gib(1136)
    assert bac_extra == pytest.approx(0.556, abs=0.001) and vjlm_extra == pytest.approx(0.323, abs=0.001)
    assert L.BAC_BATCH_EXTRA_GIB == math.ceil(bac_extra * 100) / 100 == 0.56
    assert L.VJLM_BATCH_EXTRA_GIB == math.ceil(vjlm_extra * 100) / 100 == 0.33
    assert bac_profile_gib(8192) == pytest.approx(bac_profile_gib(6836))     # the cap of 8192 would cost the same (32 images either way)


ALL_ON = {"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"}      # everything on: the largest plan


def test_r5_default_keeps_todays_budgets_and_plan():
    import modal_live as L
    assert (L.BAC_GIB, L.VJLM_GIB) == L.engine_gib(False) == (10.7, 4.95)
    c = L.config_from_env(ALL_ON)
    assert (c.attrib_gib, c.vjlm_gib, c.batched_prefill) == (10.7, 4.95, False)
    p = L.memory_plan(c)
    assert p["total_gib"] == pytest.approx(37.80) and p["limit_gib"] == pytest.approx(41.42)
    assert "LV_BATCHED_PREFILL" not in "\n".join(L.plan_lines(p, c))
    assert L.memory_plan(L.config_from_env({}))["total_gib"] == pytest.approx(31.30)
    assert "LV_BATCHED_PREFILL" not in L.container_env(c)


def test_r5_switch_on_budgets_grow_by_the_extra_and_the_l40s_plan_still_fits():
    import modal_live as L
    assert L.engine_gib(True) == (L.BATCHED_BAC_GIB, L.BATCHED_VJLM_GIB) == (11.26, 5.28)
    # each engine keeps its KV cache and margin: weights + non-torch, activations (+ the extra), graphs, KV (KV_CACHE_BYTES)
    assert 8.49 + 0.47 + 0.56 + 0.06 + L.KV_CACHE_BYTES["bac"] / GIB + 0.27 <= L.BATCHED_BAC_GIB + 1e-9
    assert 3.3 + 0.35 + 0.33 + 0.06 + L.KV_CACHE_BYTES["vjlm"] / GIB + 0.26 <= L.BATCHED_VJLM_GIB + 1e-9
    c = L.config_from_env({**ALL_ON, "LV_BATCHED_PREFILL": "1"})
    assert (c.attrib_gib, c.vjlm_gib, c.batched_prefill) == (11.26, 5.28, True)
    p = L.memory_plan(c)
    assert p["total_gib"] == pytest.approx(37.80 + 0.56 + 0.33) == pytest.approx(38.69) and p["limit_gib"] == pytest.approx(41.42)
    L.check_plan(p, c)
    assert "LV_BATCHED_PREFILL=1" in "\n".join(L.plan_lines(p, c))
    d = L.config_from_env({"LV_BATCHED_PREFILL": "1"})
    assert L.memory_plan(d)["total_gib"] == pytest.approx(31.30 + 0.89)
    L.check_plan(L.memory_plan(d), d)
    e = L.container_env(c)
    assert e["LV_ATTRIB_GIB"] == "11.26" and e["LV_VJLM_GIB"] == "5.28"
    # an explicit budget still wins
    assert L.config_from_env({"LV_BATCHED_PREFILL": "1", "LV_ATTRIB_GIB": "10.7"}).attrib_gib == 10.7


def test_r5_the_switch_reaches_the_container_env():
    """T317 harness: modal_live imported with LV_BATCHED_PREFILL=1 bakes it (and the larger budgets) into the image env; the container's
    import from that env declares the same app and env; unset, the image is unchanged."""
    from test_modal_deploy_switches_t317 import _import, defs_by_target, deploy_and_container

    import modal_live as L
    assert "LV_BATCHED_PREFILL" in L.DEPLOY_SWITCHES
    assert L.deploy_switch_env({"LV_BATCHED_PREFILL": "1"}) == {"LV_BATCHED_PREFILL": "1"} and L.deploy_switch_env({}) == {}
    deployed, container = deploy_and_container("modal_live", {"LV_BATCHED_PREFILL": "1"})
    assert deployed["env"]["LV_BATCHED_PREFILL"] == "1" and container["env"] == deployed["env"]
    assert (deployed["env"]["LV_ATTRIB_GIB"], deployed["env"]["LV_VJLM_GIB"]) == ("11.26", "5.28")
    assert defs_by_target(container) == defs_by_target(deployed)
    base = _import(ROOT, "modal_live", {})["env"]
    assert "LV_BATCHED_PREFILL" not in base and (base["LV_ATTRIB_GIB"], base["LV_VJLM_GIB"]) == ("10.7", "4.95")
    assert set(deployed["env"]) - set(base) == {"LV_BATCHED_PREFILL"}


def test_r5_the_confirm_and_offline_images_copy_the_switch():
    """modal_vjlm_confirm (the remote confirm service) and modal_vjlm_vllm (its offline arms) bake the switch into their image env when set."""
    from test_modal_deploy_switches_t317 import _import
    for name in ("modal_vjlm_confirm", "modal_vjlm_vllm"):
        env_on = {"LV_BATCHED_PREFILL": "1", "LV_MODAL_GPU_OK": "1"}
        try:
            on, off = _import(ROOT, name, env_on)["env"], _import(ROOT, name, {"LV_MODAL_GPU_OK": "1"})["env"]
        except AssertionError as e:
            pytest.skip(f"{name} does not import under the T317 stand-in: {str(e)[-300:]}")
        assert on.get("LV_BATCHED_PREFILL") == "1" and "LV_BATCHED_PREFILL" not in off
        assert set(on) - set(off) == {"LV_BATCHED_PREFILL"}


# ------------------------------------------------------------------------------------------------ F15 4: Kokoro one text at a time (req. 7)
class _NotReady:
    def ready(self):
        return False


class _CountingKokoro:
    def __init__(self):
        self.active = self.max_active = 0
        self.lock = threading.Lock()

    def synth(self, text, voice):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.2)
        with self.lock:
            self.active -= 1
        return np.zeros(240, dtype=np.float32)


def test_f15_4_kokoro_never_runs_two_texts_at_once_defect():
    """F15 claim 4 (test_c4_kokoro_never_runs_two_texts_at_once): a stream (outside Synth.run_lock) and a plain request on the Parler
    configuration, Parler not ready: both fall back to Kokoro, one text at a time."""
    k = _CountingKokoro()
    s = T.Synth(T.HybridEngine(_NotReady(), k, log=lambda *a, **kw: None), log=lambda *a, **kw: None)
    errs = []

    def run(fn, text):
        try:
            r = fn(text, "in_thoma")
            if isinstance(r, tuple):
                list(r[1])
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=run, args=(s.stream, "Hello there.")), threading.Thread(target=run, args=(s.synth, "Someone fell."))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    assert k.max_active == 1, f"KokoroEngine.synth ran {k.max_active} texts at once"


def test_f15_4_cuda_recovery_does_not_break_a_concurrent_synth_defect(monkeypatch):
    """F15 claim 4 (test_c4_cuda_recovery_breaks_a_concurrent_synth): the real KokoroEngine.synth recovery (CUDA error -> reload on the CPU)
    clears `pipes`; a second text waits for it instead of reading the cleared pipes."""
    eng = object.__new__(T.KokoroEngine)
    eng.root, eng.device = "/opt/kokoro", "cuda"
    in_reload, go_on = threading.Event(), threading.Event()

    def pipe(text, voice=None, speed=1.0):
        if text == "fail":
            raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED")
        yield None, None, np.zeros(10, dtype=np.float32)

    eng.pipes, eng.model = {"a": pipe, "b": pipe}, object()

    def slow_load(device):
        eng.device = device
        in_reload.set()
        go_on.wait(2)
        eng.pipes = {"a": pipe, "b": pipe}

    monkeypatch.setattr(eng, "_load", slow_load)
    monkeypatch.setattr(T, "print", lambda *a, **k: None, raising=False)
    out: dict = {}
    tb = threading.Thread(target=lambda: out.setdefault("b", _call(eng, "fail")))
    tb.start()
    assert in_reload.wait(2)
    ta = threading.Thread(target=lambda: out.setdefault("a", _call(eng, "ok")))
    ta.start()
    ta.join(0.3)
    assert ta.is_alive(), "the second text ran during the recovery"
    go_on.set()
    tb.join(5)
    ta.join(5)
    assert isinstance(out["a"], np.ndarray), f"concurrent synth during the CUDA recovery raised {out['a']!r}"
    assert isinstance(out["b"], Exception) and eng.device == "cpu"      # "fail" fails on the CPU too: raised, as before


def _call(eng, text):
    try:
        return eng.synth(text, "hm_psi")
    except Exception as e:  # noqa: BLE001
        return e


# ------------------------------------------------------------------------------------------------ F16: the span the text states (req. 6)
@pytest.mark.parametrize("t_last", [1.0, 1.5, 2.5])
def test_f16_1_bac4b_prompt_states_the_clamped_span_defect(mv, t_last):
    """F16 claim 1 (logs/audit_verify/F16/test_f16_span_and_format.py::test_c1_bac4b_prompt_states_the_clamped_span)."""
    llm = LetterLlm()
    vl = mv.BacVllmAttrib(engine=(llm, object(), LETTER_IDS, JsonProc(), 0.0))
    svc = C.AttribService(ring(t_last), C.ModelGate(), vl)
    res = svc.run("s", {"t_end": t_last, "phrase": "is opening a door",
                        "people": {"P1": [[0.0, 10, 10, 50, 80], [t_last, 20, 10, 60, 80]]}, "size": [160, 90]})
    assert res.get("clamped") is True and res["span_s"] == pytest.approx(t_last)
    text = question_text(llm.requests[0])
    assert f"spanning {t_last:g} seconds" in text and stated_span(text) == pytest.approx(res["span_s"], abs=0.05)


def test_f16_2_bac4b_prompt_with_gap_crops_states_the_span_of_the_frames_sent_defect(mv):
    """F16 claim 2 (test_c2_bac4b_prompt_with_gap_crops_states_the_span_of_the_frames_it_sees)."""
    llm = LetterLlm()
    vl = mv.BacVllmAttrib(engine=(llm, object(), LETTER_IDS, JsonProc(), 0.0))
    svc = C.AttribService(ring(6.0), C.ModelGate(), vl, gap_crops=True)
    track = [[t, 20, 10, 60, 80] for t in (4.5, 5.0, 5.5, 6.0)]        # the person is tracked only in the last 1.5 s
    seen = []
    orig = vl.__call__

    def spy(jpegs, times, people, size, phrase):
        seen.append(list(times))
        return orig(jpegs, times, people, size, phrase)
    svc.score = spy
    res = svc.run("s", {"t_end": 6.0, "phrase": "is opening a door", "people": {"P1": track}, "size": [160, 90]})
    assert "p_yes" in res and "clamped" not in res
    real_span = max(seen[0]) - min(seen[0])
    assert real_span < 2.0 and len(set(seen[0])) == 4
    assert stated_span(question_text(llm.requests[0])) == pytest.approx(real_span, abs=0.05)


def test_f16_full_window_and_no_times_keep_the_4_s_text(mv):
    """Default behaviour: a full 4 s window states 4 (as every stored row), and so does a request built without a span."""
    llm = LetterLlm()
    vl = mv.BacVllmAttrib(engine=(llm, object(), LETTER_IDS, JsonProc(), 0.0))
    res = C.AttribService(ring(6.0), C.ModelGate(), vl).run(
        "s", {"t_end": 6.0, "phrase": "is opening a door",
              "people": {"P1": [[k * 0.5, 10, 10, 50, 80] for k in range(13)]}, "size": [160, 90]})
    assert "clamped" not in res and "spanning 4 seconds" in question_text(llm.requests[0])
    assert mv.question("crop", "x") == mv.question("crop", "x", 4.0) == mv.question("crop", "x", 3.999)
    assert [mv.span_text(s) for s in (None, 4.0, 1.5, 1.75, 2.4649, 3.75)] == ["4", "4", "1.5", "1.75", "2.46", "3.75"]
    assert mv.frames_span([2.0, 3.0, 2.5]) == pytest.approx(1.0) and mv.frames_span([]) is None


def test_f16_both_request_copies_state_the_same_span(mv):
    """The two copies of the BAC-4B request (modal_vjlm_confirm.make_request, modal_bac_vllm.make_request) give the same text with a span,
    and without one the text of modal_attrib.question."""
    import modal_attrib as MA
    import modal_bac_vllm as MB
    proc = JsonProc()
    imgs = [object()] * 8
    for span in (None, 1.5, 2.46, 4.0):
        assert mv.make_request(proc, imgs, "is opening a door", span) == MB.make_request(proc, imgs, "is opening a door", span_s=span)
    assert question_text(MB.make_request(proc, imgs, "x")) == MA.question("crop", "x")
    assert "spanning 2.46 seconds" in question_text(mv.make_request(proc, imgs, "x", 2.4649))


def test_f16_transformers_path_states_the_span_too(mv):
    """BacAttrib (the Transformers reference arm) builds the same question from the same times."""
    hf = object.__new__(mv.BacAttrib)
    texts = []
    hf.batched, hf.oom = False, 0
    hf._logits = lambda imgs, text: texts.append(text) or [[0.0, 0.0, 0.0]]
    hf([jpg()] * 8, [4.5 + k * 0.25 for k in range(8)], {"P1": [[5.0, 10, 10, 50, 80]]}, [160, 90], "is opening a door")
    assert stated_span(texts[0]) == pytest.approx(1.75)


def test_f16_3_proposer_methods_take_span_s_and_default_to_4_defect():
    """F16 claim 3 (test_c3a_proposer_methods_take_no_span_argument_fact, the fix): score_yes_batch, score_options, score_tags and describe
    take `span_s` like score_yes; not given, the note says SPAN_S (4 s)."""
    llm = YesNoLlm()
    be = vb.VllmWatchBackend(text_scorer(llm))
    frames = [jpg(v) for v in range(8)]
    calls = [lambda **k: be.score_yes_batch(frames, ["Is someone sitting?", "Is someone standing?"], **k),
             lambda **k: be.score_options(frames, "What happens?", ["sitting", "standing"], **k),
             lambda **k: be.score_tags(frames, "Which?", ["A", "B"], **k),
             lambda **k: be.describe(frames, **k)]
    for call in calls:
        n0 = len(llm.prompts)
        call()
        assert all(frames_note(8, SPAN_S) in p for p in llm.prompts[n0:])
        n1 = len(llm.prompts)
        call(span_s=1.5)
        assert llm.prompts[n1:] and all(frames_note(8, 1.5) in p for p in llm.prompts[n1:])
        assert "from the last 1.5 seconds" in llm.prompts[-1]


def test_f16_yes_no_null_still_mirrors_the_window_request():
    """Not reproduced in the audit (test_c3d): yes_no_null keeps the 4 s window text (unchanged)."""
    llm = YesNoLlm()
    sc = text_scorer(llm)
    frames = [jpg(v) for v in range(8)]
    real = sc._requests(frames, [sc._yn_prompt("Is someone sitting?")])[0]["prompt"]      # 636dbf2: as yes_no_batch sends it
    assert sc.null_requests(frames, "Is someone sitting?", "grey")[0]["prompt"] == real
