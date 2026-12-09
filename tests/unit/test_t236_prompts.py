"""T236 item 4: prompts that fit the proposer's max_model_len. Long and many instructions never fail a call: the plan prompts drop the
oldest labels of the listed context, more questions than max_num_seqs go in several calls, the decision quotes a long instruction cut, and
an instruction too long on its own gets a clear message. Fakes only (a tokenizer of about 4 characters a token)."""
import io
import math
from types import SimpleNamespace

import pytest
from PIL import Image

from secondlook.watch import plan as P
from secondlook.watch import vllm_backend as vb
from secondlook.watch.loop import DECISION_INSTRUCTION_CHARS, decision_question
from secondlook.watch.plan import Decide, PlanError

IDS = {"A": 100, "B": 101, "C": 102, "D": 103, "E": 104, "yes": 1, "Yes": 2, "YES": 3, "no": 4, "No": 5, "NO": 6}


class CountTok:
    """About 4 characters a token (English prompt text); the special markers of the chat template are one token each."""

    def encode(self, s, add_special_tokens=False):
        if s in IDS:
            return [IDS[s]]
        n = s.count("<img>") + math.ceil(len(s.replace("<img>", "")) / 4)
        return [7] * max(1, n)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"


class CountProc:
    tokenizer = CountTok()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join("<img>" if p["type"] == "image" else p["text"] for p in messages[0]["content"])


class LLM:
    def __init__(self, text='{"mode": "replace"}'):
        self.calls, self.text = [], text

    def generate(self, requests, sampling, use_tqdm=True):
        self.calls.append(len(requests))
        lp = {i: SimpleNamespace(logprob=math.log(0.1)) for i in (1, 4, 100, 101, 102)}
        return [SimpleNamespace(outputs=[SimpleNamespace(text=self.text, logprobs=[lp])]) for _ in requests]


def scorer(llm=None):
    return vb.VllmScorer("fake/model", llm=llm or LLM(), processor=CountProc(), sampling_factory=lambda **k: k,
                         structured_factory=lambda schema: ("json", schema))


def jpeg(w=448, h=448) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


def test_engine_limits():
    assert (vb.MAX_MODEL_LEN, vb.MAX_NUM_SEQS, vb.MAX_FRAMES) == (2560, 8, 8)


def test_image_tokens_follow_the_processor_resize():
    assert vb.image_tokens(448, 448) == 196 + 2
    assert vb.image_tokens(448, 252) == 14 * 8 + 2                   # a 16:9 phone frame after fit_long_side
    assert vb.image_tokens(1920, 1080) <= 196 + 2                   # the pixel cap of image_size_limits


def test_the_longest_window_prompt_fits_and_an_impossible_one_is_refused_before_vllm():
    llm = LLM()
    sc = scorer(llm)
    frames = [jpeg()] * vb.MAX_FRAMES                                 # 8 square frames: the most image tokens a window has
    q = "Is a person opening a door, closing a window or putting a cup on the kitchen table?"
    reqs = sc._requests(frames, [q])
    assert 1600 < sc.request_tokens(reqs[0]) < vb.MAX_MODEL_LEN - 300
    sc.yes_no(frames, q)
    with pytest.raises(vb.PromptTooLong, match="too long for the model"):
        sc.yes_no(frames, "Is it " + "very " * 2000 + "late?")
    assert llm.calls == [1]                                           # the long one never reached the engine
    assert isinstance(vb.PromptTooLong(1, 1), ValueError)            # an input error: the engine guard does not count it


def test_more_questions_than_max_num_seqs_go_in_several_calls():
    llm = LLM()
    sc = scorer(llm)
    out = sc.yes_no_batch([jpeg()] * 8, [f"Is someone doing thing {i}?" for i in range(12)])
    assert len(out) == 12 and llm.calls == [8, 4]


def test_decision_quotes_a_long_instruction_cut_and_its_prompt_fits():
    words = "when the post arrives tell me where it was left " * 200
    q = decision_question(Decide(["post arriving"], ["porch", "garage", "hall"], words))
    assert len(q) < DECISION_INSTRUCTION_CHARS + 150 and '..."' in q
    short = decision_question(Decide(["post"], ["porch", "garage"], "tell me where: porch or garage"))
    assert '"tell me where: porch or garage"' in short                    # unchanged when short
    llm = LLM()
    sc = scorer(llm)
    be = vb.VllmWatchBackend(sc)
    be.score_options([jpeg()] * 8, q, ["porch", "garage", "hall", "kitchen"])
    assert llm.calls == [1]


def plans_seen():
    """A backend whose engine records the system prompt of every plan step and answers it."""
    systems = []
    answers = {"mode": '{"mode": "add"}', "choice": '{"asks_choice": false, "options": []}',
               "events": '{"events": [{"label": "waving", "question": "Is someone waving?"}]}'}
    sc = scorer()

    def json_call(system, user, schema, max_tokens=vb.JSON_MAX_TOKENS):
        sc.check_fits([{"prompt": sc.proc.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}])}], {"max_tokens": max_tokens})
        systems.append(system)
        step = "mode" if "classify" in system else "choice" if "WHICH" in system else "events"
        if step == "mode" and "watch list: (empty)" in system:
            return '{"mode": "replace"}'
        return answers[step]
    sc.json = json_call
    return vb.VllmWatchBackend(sc), systems


def test_a_long_current_list_drops_its_oldest_labels_from_the_prompt():
    be, systems = plans_seen()
    current = [f"rule {i:02d} " + "about a long and detailed situation in the room " * 12 for i in range(30)]
    plan = be.plan("also tell me when someone waves", current)
    assert plan.mode == "add" and [w.label for w in plan.watch] == ["waving"]
    mode_prompt = systems[0]
    assert "rule 29" in mode_prompt and "rule 00" not in mode_prompt     # the newest kept, the oldest left out
    assert any("newest" in n and "of 30 rules" in n for n in plan.notes)


def test_an_instruction_too_long_on_its_own_gets_a_clear_message():
    be, systems = plans_seen()
    with pytest.raises(PlanError, match="too long for the model.*Say it shorter, or give it in parts"):
        be.plan("tell me when " + "someone waves and then sits down and stands up again " * 300, [])
    assert systems == []                                                  # no call was made


def test_long_and_many_instructions_through_the_loop_never_fail_a_call():
    from test_watch import Buf, FakeClock

    from secondlook.watch.loop import WatchCfg, WatchLoop
    be, _ = plans_seen()
    clock, events = FakeClock(), []
    loop = WatchLoop(be, clock, Buf(), events.append, WatchCfg())
    loop._instruct("tell me when someone waves", 0.0)
    for i in range(12):                                                    # many instructions: each its own plan, each fits
        loop._instruct(f"also tell me when someone waves number {i} " + "in the hall near the door " * 3, 0.0)
    loop._instruct("tell me when " + "someone waves and then sits down " * 400, 0.0)
    errors = [e for e in events if e["type"] == "plan_error"]
    assert len(errors) == 1 and "too long for the model" in errors[0]["error"] and "plan call failed" not in errors[0]["error"]
    assert sum(e["type"] == "instruction" for e in events) == 13


def test_fit_prompts_without_room_is_the_old_prompts():
    assert P.fit_prompts(["a", "b"], "x", None) == (P.step_prompts(["a", "b"]), [])
