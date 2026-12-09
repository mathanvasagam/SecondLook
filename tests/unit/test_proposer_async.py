"""LV_PROPOSER_ASYNC: the proposer on an async, priority-scheduled engine (`vllm_backend.AsyncProposerEngine`), with an asyncio fake
of vLLM's `AsyncLLM.generate`. No vLLM, no GPU."""
import asyncio
import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from PIL import Image

from secondlook.watch import confirm as C
from secondlook.watch import engines as E
from secondlook.watch import vllm_backend as vb

# ---------------------------------------------------------------- fakes of the offline engine and the processor
IDS = {"A": 100, "B": 101, "C": 102, "D": 103, "E": 104, "yes": 1, "Yes": 2, "YES": 3, "no": 4, "No": 5, "NO": 6}


def jpeg(w=800, h=600) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "JPEG")
    return buf.getvalue()


class Tok:
    def encode(self, s, add_special_tokens=False):
        if s == "multi" or s.startswith(" "):
            return [500, 501]
        if s == "empty":
            return []
        return [IDS.get(s, 500 + len(s))]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "TEXTCHAT|" + "|".join(f"{m['role']}:{m['content']}" for m in messages)


class Proc:
    tokenizer = Tok()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = messages[0]["content"]
        return "".join("<img>" if p["type"] == "image" else p["text"] for p in parts)


class FakeLLM:
    """`script(prompt text) -> {token id: probability}` for the first position; `text(prompt)` for generated text."""

    def __init__(self, script=None, text="  hello  "):
        self.script, self.text, self.calls, self.reset = script or (lambda p: {}), text, [], 0

    def generate(self, requests, sampling, use_tqdm=True):
        self.calls.append((requests, sampling))
        return [SimpleNamespace(outputs=[SimpleNamespace(
            text=self.text, logprobs=[{t: SimpleNamespace(logprob=math.log(p)) for t, p in self.script(r["prompt"]).items()}])])
            for r in requests]

    def reset_prefix_cache(self):
        self.reset += 1


class FakeAsyncLLM:
    """vLLM 0.34.0 `AsyncLLM.generate(prompt, sampling_params, request_id, *, priority)`: an async generator; sleeps `delay` per request,
    records the requests in flight at once and the priorities; yields two cumulative outputs (the last one is the answer)."""

    def __init__(self, delay: float = 0.05, fail=None) -> None:
        self.delay, self.fail = delay, fail
        self.active = self.max_active = 0
        self.seen: list[tuple[str, int]] = []      # (prompt, priority) in arrival order
        self.ids: list[str] = []
        self.resets = 0
        self.shut = False

    async def generate(self, prompt, sampling_params, request_id, *, priority=0):
        self.seen.append((prompt["prompt"], priority))
        self.ids.append(request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            if self.fail is not None and self.fail(prompt["prompt"]):
                raise RuntimeError("request failed in the engine")
            p = 0.9 if "wav" in prompt["prompt"] else 0.2
            lp = {IDS["yes"]: SimpleNamespace(logprob=math.log(p)), IDS["no"]: SimpleNamespace(logprob=math.log(1 - p))}
            yield SimpleNamespace(outputs=[SimpleNamespace(text="", logprobs=[lp])])
            await asyncio.sleep(0)
            yield SimpleNamespace(outputs=[SimpleNamespace(text=prompt["prompt"][-12:], logprobs=[lp])])
        finally:
            self.active -= 1

    async def reset_prefix_cache(self):
        self.resets += 1
        return True

    def shutdown(self):
        self.shut = True


def async_scorer(eng, **kw):
    return vb.VllmScorer("fake/model", async_llm=eng, processor=Proc(), sampling_factory=lambda **k: k,
                         structured_factory=lambda schema: ("json", schema), **kw)


@pytest.fixture
def eng():
    return FakeAsyncLLM()


def test_flag_reads_the_environment():
    assert not vb.async_from_env({}) and not vb.async_from_env({"LV_PROPOSER_ASYNC": "0"})
    assert vb.async_from_env({"LV_PROPOSER_ASYNC": "1"}) and vb.async_from_env({"LV_PROPOSER_ASYNC": "on"})


def test_flag_off_keeps_the_offline_engine_and_the_lock(monkeypatch):
    monkeypatch.setenv("LV_PROPOSER_ASYNC", "1")
    taken = []

    class Gate:
        def __enter__(self):
            taken.append(1)

        def __exit__(self, *exc):
            return None
    sc = vb.VllmScorer("fake/model", llm=FakeLLM(), processor=Proc(), sampling_factory=lambda **k: k)
    assert not sc.async_mode      # a given offline engine stays offline whatever the switch says
    sc.gate = Gate()
    sc.yes_no([jpeg()], "Is someone waving?")
    assert taken == [1] and sc.async_stats.total() == 0


def test_concurrent_calls_from_threads_run_together_in_order(eng):
    sc = async_scorer(eng)
    assert sc.async_mode
    qs = [[f"q{t}-{i} wave?" if i % 2 else f"q{t}-{i}?" for i in range(3)] for t in range(6)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda q: sc.yes_no_batch([jpeg()], q), qs))
    wall = time.perf_counter() - t0
    assert eng.max_active == 18            # every request of every thread in flight at once (no lock)
    assert wall < 18 * eng.delay / 2       # far below the serial time
    for q, res in zip(qs, got, strict=True):
        assert [y > n for y, n, _m in res] == ["wave" in x for x in q]      # outputs in request order
    assert len(set(eng.ids)) == 18 and sc.calls == 6
    assert sc.async_stats.summary()["proposer"]["n"] == 18


def test_priority_comes_from_the_stage_and_the_planner_call(eng):
    sc = async_scorer(eng)
    gate = C.ModelGate()
    sc.gate = gate
    with gate.stage("proposer"):
        sc.yes_no([jpeg()], "proposer?")
    with gate.stage("person_check"):
        sc.yes_no([jpeg()], "person?")
    with gate.stage("caption"):
        sc.describe([jpeg()], "caption?")
    with gate.stage("scene_caption"):
        sc.describe([jpeg()], "scene?")
    with gate.stage("proposer"):
        sc.json("sys", "plan this", {"type": "object"})
    with gate.stage("proposer"), sc.priority(vb.PRIORITY_MID):
        sc.describe([jpeg()], "relook?")
    prio = [p for _t, p in eng.seen]
    assert prio == [0, 0, 5, 5, 1, 1]
    assert not gate._lock.locked() and gate.waits is None      # the gate was never taken
    s = sc.async_stats.summary()
    assert set(s) == {"proposer", "person_check", "caption", "scene_caption"}
    assert all(d["first"]["p50"] <= d["done"]["p50"] for d in s.values())
    assert "caption n=1" in sc.async_stats.line()


def test_ungated_is_a_no_op_in_async_mode(eng):
    sc = async_scorer(eng)
    sc.gate = C.ModelGate()
    with sc.ungated():
        assert sc.describe([jpeg()], "x?")
    assert eng.seen


def test_a_failing_request_raises_in_the_caller_and_the_guard_counts_it():
    eng = FakeAsyncLLM(fail=lambda p: "bad" in p)
    sc = async_scorer(eng)
    sc.guard = E.EngineGuard("proposer", None, log=lambda m, **k: None, registry=None, fails=5)
    with pytest.raises(RuntimeError, match="request failed in the engine"):
        sc.yes_no_batch([jpeg()], ["fine?", "bad?", "fine too?"])
    assert sc.guard.fails == 1 and "request failed" in sc.guard.last_error
    sc.yes_no([jpeg()], "fine?")
    assert sc.guard.fails == 0


def test_restart_builds_a_new_async_engine_and_warms_it(eng, monkeypatch):
    sc = async_scorer(eng)
    old = sc.llm
    new_eng = FakeAsyncLLM()
    built = []

    def start(*args):
        built.append(args)
        return vb.AsyncProposerEngine(lambda: new_eng), Proc()
    sc._engine_args = ("fake/model", 0.29, 2560, 8, 8, 20)
    monkeypatch.setattr(sc, "_start_async_engine", start)
    monkeypatch.setattr(sc, "_start_engine", lambda *a: pytest.fail("the offline engine must not be built in async mode"))
    monkeypatch.setattr(E, "empty_cuda_cache", lambda: None)
    sc.restart()
    assert built == [("fake/model", 0.29, 2560, 8, 8, 20)] and eng.shut and not old.thread.is_alive()
    assert sc.llm is not old and len(new_eng.seen) == 1 and new_eng.seen[0][1] == 0      # one warm call
    y, n = sc.yes_no([jpeg()], "Is someone waving?")
    assert y > n and len(new_eng.seen) == 2
    sc.reset_prefix_cache()
    assert new_eng.resets == 1
    sc.llm.shutdown()


def test_engine_is_built_on_the_loop_thread():
    seen = []

    def make():
        seen.append(threading.current_thread().name)
        asyncio.get_running_loop()      # vLLM's output handler binds to the running loop
        return FakeAsyncLLM()
    run = vb.AsyncProposerEngine(make, name="proposer-async-test")
    assert seen == ["proposer-async-test"]
    run.shutdown()
    assert not run.thread.is_alive() and run.loop.is_closed()


def test_caption_path_takes_no_lock_in_async_mode(eng, monkeypatch):
    import modal_live as L
    sc = async_scorer(eng)
    gate = C.ModelGate()
    sc.gate = gate
    loop = SimpleNamespace(be=SimpleNamespace(sc=sc))
    describe = L.make_describer(loop, gate, L.CAPTION_STAGE, 8, "what is there?")
    with gate:                 # another engine holds the lock: the caption does not wait for it, nor is it skipped
        assert describe(jpeg()) is not None
    assert eng.seen[-1][1] == vb.PRIORITY_LOW
    caption = L.make_captioner(loop, gate)
    with gate:
        assert caption(jpeg()) is not None
    assert eng.seen[-1][1] == vb.PRIORITY_LOW and "caption" in sc.async_stats.summary()


def test_waits_reporter_prints_the_async_line(eng):
    import modal_live as L
    sc = async_scorer(eng)
    sc.yes_no([jpeg()], "x?")
    lines = []
    rep = L.WaitsReporter(C.GateWaits(), say=lambda s, **k: lines.append(s), async_stats=sc.async_stats)
    rep.report()
    assert any(s.startswith("[lv-live] proposer async requests") and "proposer n=1" in s for s in lines)
