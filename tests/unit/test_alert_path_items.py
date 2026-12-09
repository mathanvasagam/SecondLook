"""Alert path audit (docs/LATENCY_STUDY.md, "Audit of serial waits on the alert path"): the decision-neutral items, on the CPU."""
from __future__ import annotations

import threading
import time

from secondlook.watch import confirm as C


def _until(cond, timeout: float = 5.0) -> None:
    t_end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < t_end, "timed out"
        time.sleep(0.005)


class _Rings:
    def select(self, session, window):
        return [b"j"] * 4, [0.0, 1.0, 2.0, 3.0]


# ------------------------------------------------------------------ item 1: the confirm keeps its turn at the evidence hand-off
def _hand_off_order(reserve: bool) -> list[str]:
    gate = C.ModelGate(age_s=100.0)
    started, release = threading.Event(), threading.Event()

    def encode(jpegs, times):
        started.set()
        release.wait(5)
        return {"ev": "x"}

    ev = C.WindowEvidence(_Rings(), gate, encode)
    ev.start()
    order: list[str] = []
    try:
        ev.announce("s", (0.0, 4.0))
        assert started.wait(5)                     # the pre-encoder holds the lock (the holder)

        def person_check() -> None:
            with gate.stage("person_check"):
                assert gate.acquire_speculative(threading.Event())
            order.append("person_check")
            gate.release_speculative()

        def confirm() -> None:
            with gate.stage("confirm"):
                hit = C.lookup_reserved(ev, gate, "s", (0.0, 4.0), reserve=reserve)
                assert hit is not None and hit[0] == "waited"
                with gate:
                    order.append("confirm")

        tp = threading.Thread(target=person_check)
        tp.start()
        _until(lambda: len(gate._q) == 1)          # the person check is queued
        tc = threading.Thread(target=confirm)
        tc.start()
        if reserve:
            _until(lambda: gate.waiting == 1)      # the confirm is queued while it waits for the evidence
        else:
            time.sleep(0.05)
        release.set()
        tp.join(5)
        tc.join(5)
    finally:
        ev.stop()
    return order


def test_item1_confirm_goes_next_after_the_preencoder():
    assert _hand_off_order(reserve=True) == ["confirm", "person_check"]


def test_item1_a_miss_gives_the_reserved_place_back():
    gate = C.ModelGate()
    ev = C.WindowEvidence(_Rings(), gate, lambda j, t: {"ev": 1})
    assert C.lookup_reserved(ev, gate, "s", (0.0, 4.0), reserve=True) is None
    assert gate.waiting == 0 and not gate._q
    with gate.stage("proposer"), gate:            # nothing left behind blocks a lower stage
        pass


# ------------------------------------------------------------------ item 2: the ordered alert finisher
class _ReplayConfirm:
    def __init__(self):
        self.pairs, self.min_p = C.load_pairs(), C.MIN_P
        self.calls = self.skipped_superseded = 0
        self.jobs, self.ready = [], []

    def submit(self, token, key, jpegs, times, questions, end=None):
        self.jobs.append((token, len(questions)))

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def outstanding(self):
        return 0

    def queue_summary(self):
        return None


DECISION_KINDS = {"alert", "vetoed", "confirm_superseded", "attrib_veto", "ground_veto", "alert_suppressed", "alert_quiet",
                  "event_update", "window_error", "decision"}
DECISION_KEYS = ("type", "label", "t", "reason", "p_x", "opposite")


def _replay(finisher: bool, seed: int, slow_s: float = 0.0, n_win: int = 40) -> tuple[list, dict]:
    """A deterministic replay: two scene rules, scripted proposer reads and confirm answers (some one window late, so a newer window
    supersedes an older one). -> (the decision events projected on the fields that carry a decision, the loop's counters)."""
    import random

    from test_t344_loop_confirms import ClearBuf
    from test_watch import FakeClock, Stub, WatchCfg, js

    from secondlook.watch import held as H
    from secondlook.watch.loop import WatchLoop

    rng = random.Random(seed)
    rules = [("drinking", "Is someone drinking?"), ("eating", "Is someone eating?")]
    reads = {q: [rng.choice((0.1, 0.9, 0.9)) for _ in range(n_win)] for _, q in rules}
    answers = [rng.choice((0.3, 0.95)) for _ in range(4 * n_win)]
    delays = [rng.choice((1, 1, 2)) for _ in range(n_win)]
    clock = FakeClock()
    cur = {"k": 0}
    st = Stub(clock, {"w": js("replace", rules)}, yes=lambda q, k: reads[q][cur["k"]])
    ev: list = []
    sc = _ReplayConfirm()
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=3.0, held=H.Held())
    loop.finisher_on = finisher
    if slow_s:
        real = loop._attrib_gate

        def slow_gate(*a, **k):
            time.sleep(slow_s)                     # the BAC wait of a real gate, on whichever thread finishes
            return real(*a, **k)
        loop._attrib_gate = slow_gate
    loop.submit("w")
    loop._apply_pending()
    assert loop.start_finisher() is finisher
    out: list = []                                 # (token, questions, window index it is answered before)
    n_ans = 0
    for k in range(n_win):
        keep = []
        for tok, nq, due in out:
            if due <= k:
                sc.ready.append((tok, {"p_yes": answers[n_ans:n_ans + nq]}, None))
                n_ans += nq
            else:
                keep.append((tok, nq, due))
        out = keep
        cur["k"] = k
        end = 4.0 + 2.0 * k
        clock.t = loop.t0 + end
        loop._window(end)
        out += [(tok, nq, k + delays[k]) for tok, nq in sc.jobs]
        sc.jobs = []
    for tok, nq, _ in out:
        sc.ready.append((tok, {"p_yes": answers[n_ans:n_ans + nq]}, None))
        n_ans += nq
    loop.poll_confirms()
    assert loop.finisher_drain(30)
    loop.stop_finisher()
    seq = [tuple(e.get(x) for x in DECISION_KEYS) for e in ev if e["type"] in DECISION_KINDS]
    stats = {"confirm": dict(loop.confirm_stats), "drop": dict(loop.drop_stats), "disarmed": sorted(loop._disarmed),
             "events": sorted(loop._events)}
    return seq, stats


def test_item2_the_finisher_replays_the_same_decisions():
    kinds: set = set()
    for seed in range(8):
        a = _replay(False, seed)
        b = _replay(True, seed, slow_s=0.002)
        assert a == b, seed
        kinds |= {x[0] for x in a[0]}
    assert {"alert", "vetoed", "confirm_superseded", "event_update"} <= kinds, kinds


def test_item2_the_finisher_runs_the_chain_off_the_polling_thread():
    from test_t344_loop_confirms import _wloop
    loop, sc, ev, win = _wloop()
    assert loop.start_finisher()
    seen: list = []
    real = loop._attrib_gate

    def gate(*a, **k):
        seen.append(threading.current_thread().name)
        return real(*a, **k)
    loop._attrib_gate = gate
    win(4, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    assert loop.finisher_drain(5)
    loop.stop_finisher()
    assert seen == ["alert-finisher"]
    assert [e["t"] for e in ev if e["type"] == "alert"] == [4]


# ------------------------------------------------------------------ item 3: the suppression embedding starts at `_hold`
def _suppressed_alert(prefetch: bool, embed_s: float, deadline_s: float = 0.05):
    import numpy as np
    from test_suppress import A, bank_with, sup
    from test_t344_loop_confirms import _wloop

    from secondlook.watch import loop as L
    loop, sc, ev, win = _wloop()
    bank = bank_with(5)
    bank.rules[loop.rule_id(loop.items[0])] = bank.rules.pop("r1")      # test_suppress's rated alerts, under the loop's rule id
    calls: list = []

    def embed(js):
        calls.append(len(js))
        time.sleep(embed_s)
        return np.stack([A for _ in js])
    s = sup(bank, embed=embed, deadline_s=deadline_s)
    loop.suppressor = s
    old = L.SUPPRESS_PREFETCH
    L.SUPPRESS_PREFETCH = prefetch
    try:
        win(4, 0.9)
        n_at_hold = len(calls)
        time.sleep(embed_s + 0.05)                 # the confirm round trip
        sc.answer(sc.jobs[-1]["token"], 0.95)
        loop.poll_confirms()
    finally:
        L.SUPPRESS_PREFETCH = old
        s.close()
    out = [e for e in ev if e["type"] in ("alert", "alert_suppressed")]
    return out, n_at_hold, len(calls)


def test_item3_prefetched_embedding_gives_the_same_verdict_without_the_wait():
    ref, _, _ = _suppressed_alert(prefetch=False, embed_s=0.0, deadline_s=5.0)       # the check as before, given all the time it needs
    assert len(ref) == 1 and ref[0]["suppress"]["action"] in ("tag", "suppress")
    late, _, _ = _suppressed_alert(prefetch=False, embed_s=0.2)                      # as before: the embedding misses the deadline
    assert late[0]["suppress"] == {"action": "unchecked", "reason": "deadline"}
    got, at_hold, total = _suppressed_alert(prefetch=True, embed_s=0.2)              # started at `_hold`: ready when the alert leaves
    assert at_hold == 1 and total == 1
    assert [(e["type"], e["suppress"]) for e in got] == [(e["type"], e["suppress"]) for e in ref]


def test_item3_other_frames_are_embedded_again():
    import numpy as np
    from test_suppress import A, bank_with, sup
    calls: list = []
    s = sup(bank_with(5), embed=lambda js: calls.append(len(js)) or np.stack([A for _ in js]), deadline_s=5.0)
    try:
        pre = s.prefetch("r1", [b"x", b"y"])
        pre[1].result(5)
        assert s.check_alert("r1", [b"x", b"y"], None, False, pre=pre)["action"] != "unchecked" and len(calls) == 1
        assert s.check_alert("r1", [b"x", b"z"], None, False, pre=pre) is not None and len(calls) == 2      # other frames: embedded again
    finally:
        s.close()


# ------------------------------------------------------------------ item 4: the alert's attribution, its own thread pool and rank
def _gate_order(stages: list[str], age_s: float = 100.0) -> list[str]:
    """Each stage queues (in this order) while a holder has the lock; -> the order they get it once it is free."""
    gate = C.ModelGate(age_s=age_s)
    order: list[str] = []
    with gate.stage("proposer"):
        assert gate.acquire_speculative(threading.Event())     # the holder

    def take(stage: str) -> None:
        with gate.stage(stage):
            if stage == "confirm":
                with gate:
                    order.append(stage)
                return
            assert gate.acquire_speculative(threading.Event())
        order.append(stage)
        gate.release_speculative()

    threads = []
    for k, st in enumerate(stages):
        t = threading.Thread(target=take, args=(st,))
        t.start()
        threads.append(t)
        _until(lambda k=k: len(gate._q) == k + 1)
    gate.release_speculative()
    for t in threads:
        t.join(5)
    return order


def test_item4_alert_attribution_ranks_between_the_confirm_and_the_person_checks():
    assert _gate_order(["proposer", "person_check", "alert_attrib", "confirm"]) == \
        ["confirm", "alert_attrib", "person_check", "proposer"]
    # ageing: a long-waiting person check or proposer reaches level 1, never the alert attribution's 0.5
    assert _gate_order(["person_check", "proposer", "alert_attrib"], age_s=1e-4) == ["alert_attrib", "person_check", "proposer"]


def test_item4_the_request_is_the_same_and_only_the_stage_differs():
    from test_attrib_bac import TRACKS, ring_with_frames

    class Gate(C.ModelGate):
        def __init__(self):
            super().__init__()
            self.stages: list = []

        def acquire_speculative(self, stop, superseded=None, since=None):
            self.stages.append(getattr(self._tls, "stage", None))
            return super().acquire_speculative(stop, superseded, since)

    calls: list = []
    score = C.StubAttribScore(delay_s=0.0)
    gate = Gate()
    svc = C.AttribService(ring_with_frames(), gate, lambda *a: calls.append(a) or score(*a))
    hdr = {"t_end": 6.0, "phrase": "is opening a door", "people": TRACKS, "size": [160, 90]}
    a = svc.run("s", dict(hdr))
    b = svc.run("s", {**hdr, "kind": "alert"})
    assert a["p_yes"].keys() == b["p_yes"].keys()
    assert len(calls) == 4 and [repr(x) for x in calls[:2]] == [repr(x) for x in calls[2:]]
    assert gate.stages == ["person_check", "person_check", "alert_attrib", "alert_attrib"]


def test_item4_the_loop_marks_only_alert_requests():
    from secondlook.watch.loop import alert_attrib_call

    def plain(t_end, phrase, people, size):
        return "plain"

    def marked(t_end, phrase, people, size=None, timeout=1.0, kind=None):
        return kind
    assert alert_attrib_call(plain) is plain and alert_attrib_call(None) is None
    assert alert_attrib_call(marked)(1.0, "x", {}, None) == "alert"
    assert C.attrib_stage({"kind": "alert"}) == "alert_attrib" and C.attrib_stage({}) == "person_check"


# ------------------------------------------------------------------ item 6: V-JEPA-LM prompt embeddings built at pre-encode
class _FakeLM:
    """Stands for the V-JEPA-LM model: `type(model).__module__` names this module (the scorer reads the remote code from it)."""


class _FakeVV:
    """`vllm_prompts` / `vllm_scores` of modal_vjlm_vllm.py: one prompt per question, a pure function of (evidence, question)."""

    def __init__(self):
        self.built: list = []
        self.sent: list = []

    def vllm_prompts(self, model, mod, ev, questions):
        import torch
        self.built.append(list(questions))
        out = [{"prompt_embeds": torch.full((3 + len(q) % 4, 2), float(ev) + len(q), dtype=torch.bfloat16)} for q in questions]
        return out, [o["prompt_embeds"].shape[0] for o in out]

    def vllm_scores(self, llm, sampling, prompts, ids):
        self.sent.append(prompts)
        return [[float(p["prompt_embeds"].float().sum()), 0.0] for p in prompts], {}


def _scorer(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm as mv
    vv = _FakeVV()
    return mv, mv.VjlmVllmScorer((object(), None, [1, 2], 4096, 0.0), vv=vv), vv


def test_item6_cached_prompts_are_the_tensors_the_confirm_would_build(monkeypatch):
    import torch
    mv, sc, vv = _scorer(monkeypatch)
    qs = ["Is someone drinking?", "Is someone eating?", "Is someone falling?"]
    ref = sc.scores(_FakeLM(), 7, qs)
    ref_sent = vv.sent[-1]
    ent = {"ev": 7}
    mv.add_prompts(sc, _FakeLM(), ent, qs[:2])                 # the pre-encoder knew two of the questions
    vv.built.clear()
    got = sc.scores(_FakeLM(), 7, qs, ent["prompts"])
    assert got == ref and vv.built == [qs[2:]]                   # only the third is built at confirm time
    assert all(torch.equal(a["prompt_embeds"], b["prompt_embeds"]) for a, b in zip(ref_sent, vv.sent[-1], strict=True))
    mv.add_prompts(sc, _FakeLM(), ent, None)                     # no questions yet: nothing changes
    assert set(ent["prompts"]) == set(qs[:2])


def test_item6_the_preencoder_extends_the_entry_in_its_lock_hold():
    gate = C.ModelGate()
    seen: list = []

    def extend(session, ent):
        seen.append((session, gate.holder))
        ent["prompts"] = {q: q for q in ev.questions.get(session, ())}
    ev = C.WindowEvidence(_Rings(), gate, lambda j, t: {"ev": 1}, extend=extend)
    ev.note_questions("s", ["a", "b"])
    ev.note_questions("s", ["b", "c"])
    assert ev.questions["s"] == ("a", "b", "c")
    ev.start()
    try:
        ev.announce("s", (0.0, 4.0))
        _until(lambda: ev.encoded == 1)
    finally:
        ev.stop()
    assert seen == [("s", "background")]
    assert ev.lookup("s", (0.0, 4.0))[1]["prompts"] == {"a": "a", "b": "b", "c": "c"}
    ev.drop("s")
    assert "s" not in ev.questions


# ------------------------------------------------------------------ item 7: the inline picture is made at `_hold`, not in the emit
def test_item7_the_inline_picture_is_made_after_the_submit_and_looked_up_at_emit():
    import types

    from test_t344_loop_confirms import _wloop

    from secondlook.watch.live_server import Live
    loop, sc, ev, win = _wloop()
    made: list = []

    def thumb(jpeg):
        made.append((jpeg, loop._plock._is_owned()))
        return f"data:image/jpeg;base64,{len(made)}"
    loop.inline_thumb = thumb
    win(4, 0.9)
    assert len(sc.jobs) == 1 and len(made) == 1 and made[0][1] is False      # after the submit, outside the emit lock
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    al = [e for e in ev if e["type"] == "alert"]
    assert len(al) == 1 and "thumb_inline" not in al[0]                       # the loop's event is unchanged
    t = al[0]["timing"]["frame_newest_capture"]
    assert loop.thumbs[t] == "data:image/jpeg;base64,1"
    fake = types.SimpleNamespace(system=types.SimpleNamespace(loop=loop, buffer=types.SimpleNamespace(
        pick=lambda ts: (_ for _ in ()).throw(AssertionError("picked at emit time")))))
    assert Live.inline_thumb(fake, al[0]) == "data:image/jpeg;base64,1"
    assert made[0][0] == loop.buf.pick([loop.t0 + t])[0]                       # the frame the emit-time path would have picked
