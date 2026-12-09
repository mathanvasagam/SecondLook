"""T233 arms A1 (batched person checks) and A2 (BAC-4B as a LoRA) of scripts/modal_bac_vllm.py: the parity maths and the loops, with a
fake vLLM engine. No GPU, no Modal run, no vLLM."""
import json
import math
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_bac_vllm as B

IDS = [10, 11, 12]      # token ids of A, B, C


def test_tick_groups_keeps_order_and_groups_people_per_tick():
    jobs = [(2.0, "a"), (2.0, "b"), (4.0, "a"), (6.0, "b"), (6.0, "a")]
    assert B.tick_groups(jobs) == [(2.0, ["a", "b"]), (4.0, ["a"]), (6.0, ["b", "a"])]
    assert B.tick_groups([]) == []


def test_phrase_true_needs_target_and_overlap():
    assert B.phrase_true({"is_target": True, "overlap_s": 1.0})
    assert not B.phrase_true({"is_target": True, "overlap_s": 0.5})
    assert not B.phrase_true({"is_target": False, "overlap_s": 4.0})


def test_flip_report_splits_true_and_false_rows():
    pairs = [(0.81, 0.79, True),      # flip on a true row
             (0.95, 0.94, True),
             (0.10, 0.10, False),
             (0.79, 0.80, False),     # flip on a false row (>= is above)
             (0.60, 0.70, False)]
    r = B.flip_report(pairs)
    assert (r["rows"], r["rows_phrase_true"], r["rows_phrase_false"]) == (5, 2, 3)
    assert (r["flips"], r["flips_phrase_true"], r["flips_phrase_false"]) == (2, 1, 1)
    assert r["max_abs_dp"] == pytest.approx(0.10)
    assert r["max_abs_dp_p_ge_0.5"] == pytest.approx(0.10) and r["rows_p_ge_0.5"] == 4
    assert r["rows_within_0.1_of_threshold"] == 2 and r["rows_above_threshold"] == 2
    assert r["parity"] is False


def test_parity_needs_both_kinds_of_row():
    assert B.flip_report([(0.9, 0.9, True), (0.1, 0.1, False)])["parity"] is True
    assert B.flip_report([(0.001, 0.0013, False)] * 60)["parity"] is False      # M151: all false, never near the cutoff
    assert B.flip_report([])["max_abs_dp"] is None


def test_faster_needs_p50_and_p95_below():
    cur = {"n": 50, "p50_s": 0.20, "p95_s": 0.25}
    assert B.faster(cur, {"n": 50, "p50_s": 0.08, "p95_s": 0.10}) is True
    assert B.faster(cur, {"n": 50, "p50_s": 0.08, "p95_s": 0.30}) is False
    assert B.faster(cur, {"n": 0}) is None


class FakeLLM:
    """generate -> one output per request; the letter logprobs come from the request's `score` (and a batch effect when asked)."""

    def __init__(self, batch_shift: float = 0.0) -> None:
        self.calls, self.resets, self.shift = [], 0, batch_shift

    def reset_prefix_cache(self):
        self.resets += 1

    def generate(self, reqs, sampling, lora_request=None):
        self.calls.append((len(reqs), lora_request))
        outs = []
        for r in reqs:
            p = min(1.0 - 1e-9, max(1e-9, r["score"] + (self.shift if len(reqs) > 1 else 0.0)))
            lp = {IDS[0]: math.log(p), IDS[1]: math.log(1 - p), IDS[2]: -50.0}
            top = {k: types.SimpleNamespace(logprob=v) for k, v in lp.items()}
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])], prompt_token_ids=[0] * 7))
        return outs


def test_single_vs_batched_one_call_per_person_then_one_for_all():
    llm = FakeLLM()
    single, batched = B.single_vs_batched(llm, None, IDS, [{"score": 0.9}, {"score": 0.2}])
    assert [n for n, _ in llm.calls] == [1, 1, 2] and llm.resets == 3
    assert single == pytest.approx([0.9, 0.2], abs=1e-6) and batched == pytest.approx(single, abs=1e-6)


def fake_walk(plan_volume, limit, proc, each_clip):
    def item(pid, score, target, ov):
        base = {"clip": "c1", "film": "f", "person": pid, "is_target": target, "t": 4.0, "overlap_s": ov, "phrase": "waves"}
        return pid, {"score": score}, base
    each_clip("c1", [(4.0, [item("p1", 0.85, True, 2.0), item("p2", 0.05, False, 0.0)]), (6.0, [item("p1", 0.5, True, 2.0)])])
    return ["c1"]


def test_run_batch_parity_with_a_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "T233_DIR", str(tmp_path))
    monkeypatch.setattr(B, "_gpu_used_mib", lambda: None)
    llm = FakeLLM(batch_shift=-0.06)      # the batched call lowers p_yes: the 0.85 target row flips below 0.8
    s = B.run_batch_parity("/plan.json", "st", engine=(llm, None, IDS, None, 1.0), walk=fake_walk)
    assert s["parity"]["rows"] == 3 and s["parity"]["flips_phrase_true"] == 1 and s["parity"]["parity"] is False
    assert s["adopt"] is False and s["clips"] == 1
    assert set(s["latency_s"]) == {"1", "2", "4"} and s["latency_s"]["1"]["one_call"]["n"] == B.BENCH_CALLS
    rows = [json.loads(x) for x in (tmp_path / "a1" / "st" / "rows.jsonl").read_text().splitlines()]
    assert [r["people_in_call"] for r in rows] == [2, 2, 1] and rows[0]["phrase_true"] and not rows[1]["phrase_true"]
    assert json.loads((tmp_path / "a1" / "st" / "summary.json").read_text())["stamp"] == "st"


BAC_CFG = {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct", "r": 16, "lora_alpha": 32, "use_dora": False,
           "target_modules": ["q_proj", "k_proj", "up_proj", "v_proj", "gate_proj", "down_proj", "o_proj"], "modules_to_save": None,
           "rank_pattern": {}, "alpha_pattern": {}}      # the hub's 4b/adapter_config.json (read 23 Nov 2026)


def test_lora_check_accepts_the_bac_adapter():
    c = B.lora_check(BAC_CFG, "Qwen/Qwen3-VL-4B-Instruct")
    assert c["loadable"] and c["rank"] == 16 and c["max_lora_rank"] == 16 and c["vision_targets"] == []


@pytest.mark.parametrize("change, why", [({"peft_type": "IA3"}, "peft_type"), ({"use_dora": True}, "DoRA"),
                                         ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
                                         ({"base_model_name_or_path": "Qwen/Qwen3-VL-8B-Instruct"}, "base"),
                                         ({"target_modules": ["visual.blocks.0.attn.qkv", "q_proj"]}, "vision"),
                                         ({"r": 1024}, "above"), ({"r": None}, "rank")])
def test_lora_check_refuses_what_vllm_cannot_load(change, why):
    c = B.lora_check({**BAC_CFG, **change}, "Qwen/Qwen3-VL-4B-Instruct")
    assert not c["loadable"] and any(why in w for w in c["why"])


def test_lora_check_rounds_the_rank_up_to_a_vllm_choice():
    assert B.lora_check({**BAC_CFG, "r": 24}, "Qwen/Qwen3-VL-4B-Instruct")["max_lora_rank"] == 32
    assert B.lora_check({**BAC_CFG, "rank_pattern": {"q_proj": 48}}, "Qwen/Qwen3-VL-4B-Instruct")["max_lora_rank"] == 64


def test_engine_kwargs_adds_lora_only_when_asked():
    kw = B.engine_kwargs(0.3, 1700, {"longest_edge": 200704})
    assert "enable_lora" not in kw and kw["limit_mm_per_prompt"] == {"image": 8, "video": 1} and kw["max_logprobs"] == B.LOGPROBS
    kl = B.engine_kwargs(0.3, 1700, {}, lora_rank=16)
    assert (kl["enable_lora"], kl["max_loras"], kl["max_lora_rank"]) == (True, 1, 16)


def test_score_fresh_passes_one_lora_request_per_request():
    llm = FakeLLM()
    res, _ = B.score_fresh(llm, None, [{"score": 0.7}, {"score": 0.3}], IDS, lora="LR")
    assert llm.calls == [(2, ["LR", "LR"])] and llm.resets == 1
    assert B.p_yes_from_logprobs(res[0][0]) == pytest.approx(0.7, abs=1e-6)


def test_proposer_requests_share_the_frames_and_differ_in_the_question():
    class Proc:
        def apply_chat_template(self, msgs, **kw):
            c = msgs[0]["content"]
            return f"{sum(x['type'] == 'image' for x in c)}|{c[-1]['text']}"
    reqs = B.proposer_requests(Proc(), ["f"] * 8, 5)
    assert len(reqs) == 5 and len({r["prompt"] for r in reqs}) == 5 and all(r["prompt"].startswith("8|") for r in reqs)
    assert all(r["multi_modal_data"]["image"] == ["f"] * 8 for r in reqs)
