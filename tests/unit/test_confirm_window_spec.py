"""The confirm worker and the announced window (a confirm is scored on the window announced for its end, and the answer names it),
the speculative jobs' rank, the per-engine route of the asker's verify call, the async proposer engine's bounded waits and its
shutdown, and the bench's arm switches. CPU fakes only."""
import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from test_watch_confirm import _fed, _wait

from secondlook.watch import confirm as C
from secondlook.watch import engines as E
from secondlook.watch import vllm_backend as vb


def _async_pusher(buf, t0):
    """A pusher whose pushes are acknowledged when the test resolves their futures (push_async, several in flight)."""
    futs = []

    def push_async(frames, **kw):
        f = Future()
        futs.append((f, kw.get("announce")))
        return f
    return C.FramePusher(buf, None, lambda: t0, resize=lambda j: j, push_async=push_async, max_inflight=2), futs


# ---------------------------------------------------------------- the announced window
def test_wait_ack_waits_for_the_announce_of_its_end_not_for_any_ack():
    buf, _fr, t0 = _fed(n_s=6.25)
    p, futs = _async_pusher(buf, t0)
    p.until = 5.9      # a fresh ack: without the pending announce no wait at all
    assert p.push_once(6.0) and futs[0][1] is not None      # the announce of end 6.0 is sent, not acknowledged
    threading.Timer(0.3, futs[0][0].set_result, ({},)).start()
    waited = p.wait_ack(6.0, max_s=3.0)
    assert 0.2 < waited < 2.5 and 6.0 in p.announced


def test_wait_ack_ends_when_the_announce_fails_or_is_replaced():
    buf, _fr, t0 = _fed(n_s=6.25)
    p, futs = _async_pusher(buf, t0)
    p.until = 5.9
    assert p.push_once(6.0)
    threading.Timer(0.2, futs[0][0].set_exception, (OSError("down"),)).start()
    assert p.wait_ack(6.0, max_s=3.0) < 2.0 and 6.0 not in p.announced
    p.request(8.0)      # requested, not sent (no pusher thread): a newer request replaces it
    threading.Timer(0.2, p.request, (10.0,)).start()
    assert p.wait_ack(8.0, max_s=3.0) < 2.0


def test_the_confirm_is_scored_on_the_announced_window_and_names_it():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub, ack_wait_s=3.0)
    buf, _fr, t0 = _fed(n_s=6.25)
    svc.pusher, futs = _async_pusher(buf, t0)
    svc.pusher.until = 5.9
    assert svc.pusher.push_once(6.0)
    svc.submit("k", 1, [b"a"], [0.0], ["q"], end=6.0)      # submitted before the announce is acknowledged (a speculative job's case)
    time.sleep(0.2)
    futs[0][0].set_result({})
    assert _wait(lambda: svc.rows)
    ann = svc.pusher.announced[6.0]
    assert stub.calls[0]["window"] == ann and svc.rows[0]["window"] == [ann[0], ann[1]]
    svc.submit("k", 2, [b"a"], [0.0], ["q"])      # no window: scored on the frames sent
    assert _wait(lambda: len(svc.rows) == 2) and svc.rows[1]["window"] is None
    svc.stop()


# ---------------------------------------------------------------- speculative jobs
def _blocked_service():
    gate = threading.Event()
    stub = C.StubConfirmer(gate=gate)
    svc = C.ConfirmService(stub)
    svc.submit("first", 1, [b"a"], [0.0], ["first"])
    assert _wait(lambda: stub.calls)      # the worker is busy with job 1
    return stub, svc, gate


def test_a_real_job_goes_before_a_speculative_one_of_a_later_window():
    stub, svc, gate = _blocked_service()
    svc.submit("s", 2, [b"a"], [0.0], ["spec"], end=8.0, speculative=True)
    svc.submit("r", 3, [b"a"], [0.0], ["real"], end=6.0)
    gate.set()
    assert _wait(lambda: len(stub.calls) == 3)
    assert [c["questions"] for c in stub.calls] == [["first"], ["real"], ["spec"]]
    svc.stop()


def test_a_speculative_job_is_dropped_once_a_real_job_of_a_later_window_is_submitted_unless_adopted():
    stub, svc, gate = _blocked_service()
    svc.submit("s", 2, [b"a"], [0.0], ["spec"], end=8.0, speculative=True)
    svc.submit("t", 3, [b"a"], [0.0], ["adopted"], end=8.0, speculative=True)
    svc.adopt(3)      # the loop's `_hold` took it: a real request now
    svc.submit("r", 4, [b"a"], [0.0], ["real"], end=10.0)
    gate.set()
    assert _wait(lambda: len(stub.calls) == 3)
    time.sleep(0.1)
    assert [c["questions"] for c in stub.calls] == [["first"], ["real"], ["adopted"]] and svc.skipped_spec == 1
    got = {t: e for t, _r, e in svc.poll()}
    assert got.get(2) == "superseded before it was sent"
    svc.stop()


# ---------------------------------------------------------------- the per-engine route of the asker's verify call
def test_the_verify_call_takes_the_proposer_lock_only_with_engine_locks(monkeypatch):
    import modal_live as ML
    gates = C.EngineGates()
    held = []

    class Scorer:
        max_num_seqs, yes_ids, no_ids, missing_tokens = 4, [1], [2], 0

        def _generate(self, reqs, sp):
            with gates:      # as VllmScorer._generate: the scorer's gate
                held.append(sorted(e for e, g in gates.gates.items() if g.holder is not None))
            return [SimpleNamespace(outputs=[SimpleNamespace(logprobs=[{}])]) for _ in reqs]
    sc = Scorer()
    monkeypatch.setattr(ML, "proposer_scorer", lambda lp: sc)
    monkeypatch.setattr(ML, "verify_requests", lambda scorer, items: ([object() for _ in items], {}))
    ML.make_verifier(SimpleNamespace(), gates)([{"frames": [b"x"], "question": "q"}])
    assert held == [["proposer"]]      # VERIFY_STAGE ("background") alone would take every engine's lock


# ---------------------------------------------------------------- the async proposer engine
class HangingLLM:
    def __init__(self):
        self.started = threading.Event()

    async def generate(self, prompt, sampling_params, request_id, *, priority=0):
        self.started.set()
        await asyncio.sleep(3600)
        yield None


def test_a_hung_async_engine_fails_after_the_bound_and_the_guard_counts_it():
    """A hung (open) engine: RuntimeError after `result_s`, not EngineUnavailable, so EngineGuard counts it toward a restart."""
    run = vb.AsyncProposerEngine(HangingLLM, result_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out") as ei:
        run.generate_many([{"prompt": "p"}], {})
    assert not isinstance(ei.value, E.EngineUnavailable)
    assert time.monotonic() - t0 < 2.0
    guard = E.EngineGuard("proposer", None, log=lambda *_: None, fails=3, registry=None)
    with pytest.raises(RuntimeError):
        guard.call(run.generate_many, [{"prompt": "p"}], {})
    assert guard.fails == 1 and "timed out" in guard.last_error
    run.shutdown()


def test_shutdown_cancels_the_requests_in_flight_and_later_calls_fail_at_once():
    eng = HangingLLM()
    run = vb.AsyncProposerEngine(lambda: eng)
    out = {}

    def call():
        try:
            run.generate_many([{"prompt": "p"}], {})
        except BaseException as e:  # noqa: BLE001 - recorded for the assert
            out["err"] = e
    th = threading.Thread(target=call)
    th.start()
    assert eng.started.wait(2.0)
    run.shutdown()
    th.join(5.0)
    assert not th.is_alive() and isinstance(out.get("err"), E.EngineUnavailable)
    assert not run.thread.is_alive() and run.loop.is_closed()
    with pytest.raises(E.EngineUnavailable):
        run.generate_many([{"prompt": "p"}], {})


# ---------------------------------------------------------------- the bench's arm switches
def test_the_bench_sets_and_clears_every_arm_switch():
    import bench_charades as bc
    import modal_live as ML
    env = {"LV_SPEC_CONFIRM": "1", "LV_ENGINE_LOCKS": "1", "LV_STEP_S": "0.5", "OTHER": "x"}
    got = bc.apply_flags({"LV_TRIGGER_TICK": "1"}, env, arm={"LV_ENGINE_LOCKS": "1"})
    assert env == {"OTHER": "x", "LV_ENGINE_LOCKS": "1", "LV_TRIGGER_TICK": "1"}
    assert got == {"LV_ENGINE_LOCKS": "1", "LV_TRIGGER_TICK": "1"} and ML.arm_env(env) == got
