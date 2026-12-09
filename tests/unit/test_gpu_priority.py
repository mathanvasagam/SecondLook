"""T189: the priority GPU lock (secondlook.watch.confirm.ModelGate): order, ageing, superseded pre-encodes, no deadlock. No GPU."""
import pathlib
import random
import sys
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L
from secondlook.watch import confirm as C


def _until(cond, secs=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.005)
    return False


def _caller(gate, kind, order, hold_s=0.0, stop=None):
    """A thread body: queue as `kind`, record the kind when served, hold the lock `hold_s`."""
    def run():
        if kind == "background":
            assert gate.acquire_speculative(stop or threading.Event())
            order.append(kind)
            time.sleep(hold_s)
            gate.release_speculative()
        else:
            with gate.stage(kind), gate:
                order.append(kind)
                time.sleep(hold_s)
    return run


def _start(gate, kinds, order, **kw):
    """Start one thread per kind, each queued (in the order given) before the next starts."""
    ths = []
    for k in kinds:
        n = len(gate._q)
        th = threading.Thread(target=_caller(gate, k, order, **kw), name=f"gp-{k}")
        th.start()
        ths.append(th)
        assert _until(lambda n=n: len(gate._q) == n + 1)
    return ths


# ---------------------------------------------------------------- ordering

def test_the_lock_goes_confirm_person_check_proposer_pre_encode():
    gate = C.ModelGate(age_s=60.0)
    order = []
    assert gate.acquire_speculative(threading.Event())              # someone holds the lock
    ths = _start(gate, ["background", "proposer", "person_check", "confirm"], order)    # the worst arrives first
    gate.release_speculative()
    for th in ths:
        th.join(5)
    assert order == ["confirm", "person_check", "proposer", "background"]


def test_equal_priority_is_served_in_arrival_order():
    gate = C.ModelGate(age_s=60.0)
    order = []
    with gate:
        ths = []
        for i in range(4):
            def run(i=i):
                with gate.stage("proposer"), gate:
                    order.append(i)
            ths += _start_fn(gate, run)
    for th in ths:
        th.join(5)
    assert order == [0, 1, 2, 3]


def _start_fn(gate, fn):
    n = len(gate._q)
    th = threading.Thread(target=fn)
    th.start()
    assert _until(lambda: len(gate._q) == n + 1)
    return [th]


def test_waiting_counts_the_queued_confirms_only():
    gate = C.ModelGate(age_s=60.0)
    order = []
    gate.acquire_speculative(threading.Event())
    ths = _start(gate, ["proposer", "confirm", "background", "confirm"], order)
    assert gate.waiting == 2
    gate.release_speculative()
    for th in ths:
        th.join(5)
    assert gate.waiting == 0 and gate._q == [] and not gate._lock.locked()


def test_the_sam_try_never_queues_and_yields_to_every_waiter():
    gate = C.ModelGate(age_s=60.0)
    assert gate.try_speculative()
    assert not gate.try_speculative()                                # held
    order = []
    ths = _start(gate, ["background"], order)
    gate.release_speculative()
    assert _until(lambda: order == ["background"] or gate._q == [])
    for th in ths:
        th.join(5)
    assert gate.try_speculative()                                    # free and nobody waits
    gate.release_speculative()


def test_a_waiting_call_records_its_queue_time_under_its_stage():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    order = []
    with gate:
        ths = _start(gate, ["person_check"], order)
        time.sleep(0.1)
    ths[0].join(5)
    assert waits.summary()["person_check"]["max"] >= 0.09


# ---------------------------------------------------------------- ageing

def test_a_waiter_rises_one_level_per_age_and_is_not_starved():
    gate = C.ModelGate(age_s=0.05)
    order = []
    gate.acquire_speculative(threading.Event())
    ths = _start(gate, ["background"], order)                        # level 3 now; level 1 after 0.1 s (T215: never 0)
    time.sleep(0.25)
    ths += _start(gate, ["confirm"], order)                          # a fresh confirm arrives later and still goes first
    gate.release_speculative()
    for th in ths:
        th.join(5)
    assert order == ["confirm", "background"]


def test_a_fresh_waiter_below_the_age_does_not_overtake():
    gate = C.ModelGate(age_s=0.3)
    order = []
    gate.acquire_speculative(threading.Event())
    ths = _start(gate, ["background"], order)
    time.sleep(0.1)                                                  # under one age: still level 3
    ths += _start(gate, ["proposer"], order)
    gate.release_speculative()
    for th in ths:
        th.join(5)
    assert order == ["proposer", "background"]


def test_one_level_of_age_lets_a_proposer_pass_a_later_person_check_only_after_its_age():
    gate = C.ModelGate(age_s=0.1)
    order = []
    gate.acquire_speculative(threading.Event())
    ths = _start(gate, ["proposer"], order)
    time.sleep(0.15)                                                 # proposer: level 2 -> 1, arrival earlier
    ths += _start(gate, ["person_check"], order)                     # level 1, later
    gate.release_speculative()
    for th in ths:
        th.join(5)
    assert order == ["proposer", "person_check"]


def test_a_queued_pre_encode_is_served_as_soon_as_the_stream_of_confirms_ends():
    """T215 (B-A6): a non-confirm stage never ages above a confirm; it is served once no confirm is queued."""
    gate = C.ModelGate(age_s=0.05)
    done, stop = threading.Event(), threading.Event()
    served = []

    def pre_encode():
        assert gate.acquire_speculative(threading.Event())
        served.append(time.monotonic())
        gate.release_speculative()
        done.set()

    def confirms():
        while not stop.is_set():
            with gate:
                time.sleep(0.01)
    feeders = [threading.Thread(target=confirms) for _ in range(3)]
    for f in feeders:
        f.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    threading.Thread(target=pre_encode).start()
    time.sleep(0.3)
    stop.set()
    ok = done.wait(3)
    for f in feeders:
        f.join(5)
    assert ok and served[0] - t0 < 1.5


# ---------------------------------------------------------------- superseded pre-encodes

def test_a_superseded_queued_call_returns_false_without_the_lock_or_a_record():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    flag, out = threading.Event(), []
    gate.acquire_speculative(threading.Event())
    th = threading.Thread(target=lambda: out.append(gate.acquire_speculative(threading.Event(), superseded=flag.is_set)))
    th.start()
    assert _until(lambda: len(gate._q) == 1)
    flag.set()
    th.join(3)
    assert out == [False] and gate._q == [] and gate._lock.locked()
    assert "background" not in waits.summary() or waits.summary()["background"]["n"] == 1     # only the holder's own wait
    gate.release_speculative()


def _ring(session="s", n=40):
    ring = C.SessionRings()
    ring.push(session, [(i * 0.1, b"j%d" % i) for i in range(n)])
    return ring


def test_the_pre_encoder_skips_a_window_when_a_newer_one_of_the_session_is_queued():
    gate = C.ModelGate(age_s=60.0)
    seen = []
    we = C.WindowEvidence(_ring(), gate, lambda jpegs, times: seen.append(times[0]) or {"ev": len(seen)})
    gate.acquire_speculative(threading.Event())                       # the GPU is busy
    we.start()
    try:
        we.announce("s", (0.0, 2.0))
        assert _until(lambda: len(gate._q) == 1)                      # the worker queues for the first window
        we.announce("s", (0.5, 2.5))                                  # a newer window of the session
        assert _until(lambda: we.dropped == 1)
        time.sleep(0.2)
        assert seen == []
        gate.release_speculative()
        assert _until(lambda: we.encoded == 1)
        time.sleep(0.2)
    finally:
        we.stop()
    assert we.encoded == 1 and [k[1:] for k in we.cache] == [(0.5, 2.5)] and we.stats()["dropped"] == 1
    assert gate._q == [] and not gate._lock.locked()


def test_a_confirm_that_takes_the_pending_window_cancels_the_queued_pre_encode():
    gate = C.ModelGate(age_s=60.0)
    seen = []
    we = C.WindowEvidence(_ring(), gate, lambda jpegs, times: seen.append(1) or {"ev": 1})
    gate.acquire_speculative(threading.Event())
    we.start()
    try:
        we.announce("s", (0.0, 2.0))
        assert _until(lambda: len(gate._q) == 1)
        assert we.lookup("s", (0.0, 2.0)) is None                     # the confirm encodes it itself
        assert _until(lambda: gate._q == [])                          # the pre-encode left the queue
        gate.release_speculative()
        time.sleep(0.2)
    finally:
        we.stop()
    assert seen == [] and we.encoded == 0


def test_the_pre_encoder_keeps_its_age_across_a_superseded_window():
    gate = C.ModelGate(age_s=0.05)
    we = C.WindowEvidence(_ring(), gate, lambda jpegs, times: {"ev": 1})
    gate.acquire_speculative(threading.Event())
    we.start()
    try:
        we.announce("s", (0.0, 2.0))
        assert _until(lambda: len(gate._q) == 1)
        t_first = gate._q[0].t0
        time.sleep(0.1)
        we.announce("s", (0.5, 2.5))
        assert _until(lambda: len(gate._q) == 1 and gate._q[0].t0 == t_first)     # the new entry carries the first arrival
    finally:
        gate.release_speculative()
        we.stop()


# ---------------------------------------------------------------- no deadlock

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_concurrent_callers_of_every_kind_all_finish_and_never_share_the_lock(seed):
    rnd = random.Random(seed)
    gate = C.ModelGate(C.GateWaits(), age_s=0.02)
    state = {"in": 0, "max": 0, "done": 0}
    mu = threading.Lock()
    plans = []
    for i in range(14):
        plans.append((["confirm", "person_check", "proposer", "background", "sam"][i % 5],
                      [rnd.uniform(0, 0.004) for _ in range(6)], [rnd.uniform(0.0, 0.006) for _ in range(6)]))

    def holder(secs):
        with mu:
            state["in"] += 1
            state["max"] = max(state["max"], state["in"])
        time.sleep(secs)                       # a fake model call
        with mu:
            state["in"] -= 1

    def body(kind, gaps, holds):
        for gap, hold in zip(gaps, holds, strict=True):
            time.sleep(gap)
            if kind == "background":
                assert gate.acquire_speculative(threading.Event())
                try:
                    holder(hold)
                finally:
                    gate.release_speculative()
            elif kind == "sam":
                if gate.try_speculative():
                    try:
                        holder(hold)
                    finally:
                        gate.release_speculative()
            else:
                with gate.stage(kind), gate:
                    holder(hold)
        with mu:
            state["done"] += 1

    ths = [threading.Thread(target=body, args=p, daemon=True) for p in plans]
    for th in ths:
        th.start()
    for th in ths:
        th.join(20)
    assert not any(th.is_alive() for th in ths), "deadlock"
    assert state["done"] == len(plans) and state["max"] == 1
    assert gate.waiting == 0 and gate._q == [] and not gate._lock.locked()
    assert set(gate.waits.summary()) == {"confirm", "person_check", "proposer", "background"}


def test_an_exception_in_the_lock_body_releases_the_lock_for_the_next_waiter():
    gate = C.ModelGate()
    with pytest.raises(RuntimeError), gate.stage("proposer"), gate:
        raise RuntimeError("boom")
    assert gate.acquire_speculative(threading.Event())
    gate.release_speculative()


def test_stop_ends_a_queued_speculative_call():
    gate = C.ModelGate()
    stop, out = threading.Event(), []
    with gate:
        th = threading.Thread(target=lambda: out.append(gate.acquire_speculative(stop)))
        th.start()
        assert _until(lambda: len(gate._q) == 1)
        stop.set()
        th.join(3)
    assert out == [False] and gate._q == []


# ---------------------------------------------------------------- hold times per caller

def test_hold_p50_p95_per_caller_are_in_the_hold_line():
    waits = C.GateWaits()
    gate = L.hold_timed_gate(C, waits)
    for _ in range(3):
        with gate.stage("person_check"), gate:
            time.sleep(0.005)
    assert gate.acquire_speculative(threading.Event(), superseded=lambda: False)
    gate.release_speculative()
    line = L.holds_line(gate.holds)
    assert line.startswith("[lv-live] GPU lock hold times") and "person_check n=3 p50=" in line and "p95=" in line
    assert "background n=1" in line
