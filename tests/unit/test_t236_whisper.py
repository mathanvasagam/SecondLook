"""T236 item 5: Whisper's scheduler arguments no longer trip vLLM's `max_num_batched_tokens exceeds max_num_seqs * max_model_len` warning,
and one 30 s input (1500 encoder positions) still fits one step."""
import sys
import types

from secondlook.watch import speech as S


def test_batched_tokens_fit_the_sequences_and_one_encoder_input():
    assert S.ENGINE_MAX_BATCHED_TOKENS <= S.ENGINE_MAX_NUM_SEQS * S.ENGINE_MAX_MODEL_LEN      # the condition of the warning (line 326)
    assert S.ENGINE_MAX_BATCHED_TOKENS >= S.WHISPER_ENCODER_TOKENS
    assert S.ENGINE_MAX_MODEL_LEN == 448                                                      # Whisper's decoder limit


def test_the_engine_is_built_with_those_arguments(monkeypatch):
    seen = {}

    class FakeLLM:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw))
    S.VllmWhisper(0.05)
    assert (seen["max_num_seqs"], seen["max_model_len"], seen["max_num_batched_tokens"]) == (4, 448, 1792)
