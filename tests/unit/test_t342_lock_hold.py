"""T342 (F21 C1b & C2): GPU lock holds only the generate call; attrib prep and verifier chunks run off the lock."""
import io
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "tests" / "unit", ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from secondlook.watch import confirm as C
from secondlook.watch import memory as M


def _jpg(w: int = 320, h: int = 240, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "JPEG")
    return b.getvalue()


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    import modal_vjlm_confirm as m
    return m


# ---------------------------------------------------------------- F21 C1b: attrib prep outside the GPU lock
def test_c1b_person_crops_and_make_request_run_outside_the_gpu_lock(mv, monkeypatch):
    """Ported F21 C1b reproducer: person_crops and make_request run before the GPU lock is taken; only llm.generate holds it."""
    gate = C.ModelGate()
    crop_holders, req_holders, gen_holders = [], [], []
    real_crops = mv.person_crops

    def rec_crops(*a, **k):
        crop_holders.append(gate.holder)
        return real_crops(*a, **k)

    def rec_req(proc, crops, phrase, span_s=None):
        req_holders.append(gate.holder)
        return {"n": len(crops), "phrase": phrase, "span": span_s}

    monkeypatch.setattr(mv, "person_crops", rec_crops)
    monkeypatch.setattr(mv, "make_request", rec_req)
    monkeypatch.setattr(mv, "scores_from_outputs", lambda names, outs, ids: ({n: 0.5 for n in names}, 0))

    def fake_gen(reqs, sp, use_tqdm=False):
        gen_holders.append(gate.holder)
        return [None] * len(reqs)

    llm = SimpleNamespace(generate=fake_gen)
    score = mv.BacVllmAttrib(engine=(llm, None, [1, 2, 3], None, 0.0))
    rings = C.SessionRings()
    rings.push("s", [(round(k * 0.1, 3), _jpg()) for k in range(41)])
    svc = C.AttribService(rings, gate, score)
    tr = [[round(k * 0.1, 3), 10, 10, 50, 90] for k in range(41)]
    out = svc.run("s", {"t_end": 4.0, "phrase": "drinks", "people": {"P1": tr, "P2": tr}})
    assert set(out["p_yes"]) == {"P1", "P2"}
    assert crop_holders == [None, None], f"person_crops ran under lock {crop_holders}"
    assert req_holders == [None, None], f"make_request ran under lock {req_holders}"
    assert gen_holders == ["person_check", "person_check"]


def test_c1b_bac_attrib_hf_prepare_runs_outside_the_gpu_lock(mv, monkeypatch):
    """BacAttrib (Transformers fallback) also runs person_crops outside the lock and _logits under it."""
    gate = C.ModelGate()
    crop_holders, logit_holders = [], []
    real_crops = mv.person_crops

    def rec_crops(*a, **k):
        crop_holders.append(gate.holder)
        return real_crops(*a, **k)

    monkeypatch.setattr(mv, "person_crops", rec_crops)
    hf = object.__new__(mv.BacAttrib)
    hf.batched = False
    hf.oom = 0

    def fake_logits(imgs_per_person, text):
        logit_holders.append(gate.holder)
        return [[1.0, 0.0, 0.0] for _ in imgs_per_person]

    hf._logits = fake_logits
    rings = C.SessionRings()
    rings.push("s", [(round(k * 0.1, 3), _jpg()) for k in range(41)])
    svc = C.AttribService(rings, gate, hf)
    tr = [[round(k * 0.1, 3), 10, 10, 50, 90] for k in range(41)]
    out = svc.run("s", {"t_end": 4.0, "phrase": "waves", "people": {"P1": tr, "P2": tr}})
    assert set(out["p_yes"]) == {"P1", "P2"}
    assert crop_holders == [None, None]
    assert logit_holders == ["person_check", "person_check"]


def test_prepare_produces_identical_model_inputs(mv):
    """Requests built by BacVllmAttrib.prepare and BacAttrib.prepare match the direct person_crops + make_request/question output."""
    class DummyProc:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "|".join(c["type"] if c["type"] == "image" else c["text"] for c in msgs[0]["content"])

    proc = DummyProc()
    jpegs = C.JpegList([_jpg(640, 480, (20 * k, 40, 100)) for k in range(8)])
    times = [round(k * 0.5, 2) for k in range(8)]
    people = {"P1": [[t, 20, 30, 180, 300] for t in times]}
    size = [640, 480]
    phrase = "sits down"

    # Reference single-call construction
    ref_crops = mv.person_crops(jpegs, times, people, size)
    ref_span = mv.frames_span(times)
    ref_reqs = [mv.make_request(proc, ref_crops["P1"], phrase, ref_span)]

    llm = SimpleNamespace(generate=lambda reqs, sp, use_tqdm=False: [])
    vllm_score = mv.BacVllmAttrib(engine=(llm, None, [1, 2, 3], proc, 0.0))
    names, reqs = vllm_score.prepare(jpegs, times, people, size, phrase)
    assert names == ["P1"] and len(reqs) == 1
    assert reqs[0]["prompt"] == ref_reqs[0]["prompt"]
    for a, b in zip(reqs[0]["multi_modal_data"]["image"], ref_reqs[0]["multi_modal_data"]["image"], strict=True):
        assert a.size == b.size
        assert np.array_equal(np.asarray(a), np.asarray(b))

    hf = object.__new__(mv.BacAttrib)
    hf_names, hf_crops, hf_text = hf.prepare(jpegs, times, people, size, phrase)
    assert hf_names == ["P1"]
    assert hf_text == mv.question("crop", phrase, ref_span)
    for a, b in zip(hf_crops["P1"], ref_crops["P1"], strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------- F21 C2: make_verifier chunks and releases lock
def test_c2_verifier_must_not_block_a_confirm_for_the_whole_batch():
    """Ported F21 C2 reproducer: 120 items chunked to <= 16 (and <= max_num_seqs); confirm wait is at most one chunk."""
    TV = pytest.importorskip("test_vllm_backend")

    import modal_live as L

    gate = C.ModelGate()
    sizes = []

    class Slow(TV.FakeLLM):
        def generate(self, requests, sampling, use_tqdm=True):
            sizes.append(len(requests))
            time.sleep(0.002 * len(requests))
            return super().generate(requests, sampling, use_tqdm)

    sc = TV.scorer(Slow())
    sc.gate = gate
    verify = L.make_verifier(SimpleNamespace(be=SimpleNamespace(sc=sc)), gate)
    f = _jpg()
    items = [{"frames": [f], "question": "Does this picture show someone sitting? Answer yes or no."}
             for _ in range(M.VERIFY_MAX_FRAMES)]
    wait = {}

    def confirm():
        while gate.holder != L.VERIFY_STAGE:
            time.sleep(0.001)
        time.sleep(0.02)
        t0 = time.perf_counter()
        with gate:
            wait["s"] = time.perf_counter() - t0

    th = threading.Thread(target=confirm)
    th.start()
    out = verify(items)
    th.join()
    assert len(out) == M.VERIFY_MAX_FRAMES
    assert max(sizes) <= 16, f"one lock hold covered {max(sizes)} requests"
    assert wait["s"] < 0.08, f"confirm waited {wait['s']:.3f} s behind {max(sizes)}-request hold"


def test_c2_verifier_chunked_scores_equal_single_call_scores():
    """Chunking in make_verifier preserves vLLM sampling and produces identical scores to a single-call verify."""
    TV = pytest.importorskip("test_vllm_backend")

    import modal_live as L
    from secondlook.slice.alerts import token_masses
    from secondlook.watch.vllm_backend import first_token_probs

    f = _jpg()
    items = [
        {"frames": [f], "question": f"Item {i}: Does this picture show a person? Answer yes or no."}
        for i in range(45)
    ]

    class DeterministicLLM(TV.FakeLLM):
        def __init__(self, yes_id: int, no_id: int) -> None:
            super().__init__()
            self.yes_id, self.no_id = yes_id, no_id
            self.calls: list[int] = []

        def generate(self, requests, sampling, use_tqdm=True):
            self.calls.append(len(requests))
            return [
                SimpleNamespace(outputs=[SimpleNamespace(logprobs=[{
                    self.yes_id: SimpleNamespace(logprob=-0.2 - 0.01 * (len(r["prompt"]) % 7)),
                    self.no_id: SimpleNamespace(logprob=-1.5),
                }])])
                for r in requests
            ]

    gate = C.ModelGate()
    sc = TV.scorer(DeterministicLLM(1, 4))
    sc.gate = gate
    sc.llm.yes_id, sc.llm.no_id = sc.yes_ids[0], sc.no_ids[0]
    verify = L.make_verifier(SimpleNamespace(be=SimpleNamespace(sc=sc)), gate)
    chunked_scores = verify(items)
    assert sc.llm.calls == [8, 8, 8, 8, 8, 5]

    # Compare against a single-call generate over all 45 requests
    reqs, sp = L.verify_requests(sc, items)
    outs = sc._generate(reqs, sp)
    single_scores = []
    for o in outs:
        y, n, _ = token_masses(first_token_probs(o), sc.yes_ids, sc.no_ids)
        single_scores.append(y / (y + n) if y + n > 0 else None)
    assert chunked_scores == single_scores


def test_paired_fake_engine_lock_hold_microbenchmark(mv, monkeypatch):
    """Fake-engine micro-benchmark: measures lock hold time and concurrent confirm wait for attrib + verify."""
    TV = pytest.importorskip("test_vllm_backend")

    import modal_live as L

    gate = C.ModelGate()
    hold_times = []

    class TimedLLM(TV.FakeLLM):
        def generate(self, requests, sampling, use_tqdm=True):
            t0 = time.perf_counter()
            time.sleep(0.002 * len(requests))
            outs = super().generate(requests, sampling, use_tqdm)
            hold_times.append(time.perf_counter() - t0)
            return outs

    sc = TV.scorer(TimedLLM())
    sc.gate = gate
    verify = L.make_verifier(SimpleNamespace(be=SimpleNamespace(sc=sc)), gate)
    f = _jpg()
    items = [{"frames": [f], "question": "Does this picture show someone standing? Answer yes or no."} for _ in range(32)]

    confirm_waits = []
    stop = threading.Event()

    def concurrent_confirms():
        while not stop.is_set():
            t0 = time.perf_counter()
            with gate:
                confirm_waits.append(time.perf_counter() - t0)
                time.sleep(0.003)
            time.sleep(0.01)

    th = threading.Thread(target=concurrent_confirms)
    th.start()
    t_verify0 = time.perf_counter()
    res = verify(items)
    verify_s = time.perf_counter() - t_verify0
    stop.set()
    th.join()

    assert len(res) == 32
    assert verify_s > 0
    assert max(hold_times) < 0.03
    assert confirm_waits and max(confirm_waits) < 0.05
