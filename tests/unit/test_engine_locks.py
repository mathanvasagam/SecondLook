"""Alert path item 8 (LV_ENGINE_LOCKS=1, off by default): one GPU lock per engine. The gate's routing and priority, and the loop's pipelining (announce at the top of
the window, the grounding request sent with the confirm) replayed against the loop without it."""
from __future__ import annotations

import pathlib
import sys
import threading
import time

import pytest

from secondlook.watch import confirm as C
from secondlook.watch import ground as G
from secondlook.watch import held as H

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))


def _until(cond, timeout: float = 5.0) -> None:
    t_end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < t_end, "timed out"
        time.sleep(0.005)


def test_switch_is_off_by_default_and_strict():
    assert C.engine_locks_on({}) is False and C.engine_locks_on({"LV_ENGINE_LOCKS": "0"}) is False
    assert C.engine_locks_on({"LV_ENGINE_LOCKS": "1"}) is True
    with pytest.raises(ValueError):
        C.engine_locks_on({"LV_ENGINE_LOCKS": "yes"})
    assert isinstance(C.make_gate(env={}), C.ModelGate) and isinstance(C.make_gate(env={"LV_ENGINE_LOCKS": "1"}), C.EngineGates)


def test_each_stage_takes_its_engine_and_two_engines_run_at_once():
    g = C.EngineGates()
    held: dict = {}
    with g.stage("proposer"), g:
        held["proposer"] = [e for e, x in g.gates.items() if x.holder is not None]
        with g.stage("person_check"):                   # another engine: free while the proposer runs
            assert g.acquire_speculative(threading.Event())
            held["both"] = sorted(e for e, x in g.gates.items() if x.holder is not None)
            g.release_speculative()
    assert held == {"proposer": ["proposer"], "both": ["bac", "proposer"]}
    with g.engine("vjepa_enc"):
        assert g.acquire_speculative(threading.Event())       # the pre-encoder names its engine (its stage is "background")
    assert [e for e, x in g.gates.items() if x.holder is not None] == ["vjepa_enc"]
    g.release_speculative()
    with g:                                                    # no stage, no engine: every engine, as the one gate
        assert all(x.holder is not None for x in g.gates.values())
    assert all(x.holder is None for x in g.gates.values()) and g.holds.summary()


def test_priority_inside_an_engine_is_the_one_gates():
    g = C.EngineGates(age_s=100.0)
    order: list = []
    with g.stage("person_check"):
        assert g.acquire_speculative(threading.Event())     # holds the BAC engine

    def take(stage: str) -> None:
        with g.stage(stage):
            assert g.acquire_speculative(threading.Event())
        order.append(stage)
        g.release_speculative()
    ts = []
    for k, st in enumerate(["person_check", "alert_attrib"]):
        t = threading.Thread(target=take, args=(st,))
        t.start()
        ts.append(t)
        _until(lambda k=k: len(g.gates["bac"]._q) == k + 1)
    with g.stage("proposer"), g:                            # the proposer is not behind the BAC queue
        order.append("proposer")
    g.release_speculative()
    for t in ts:
        t.join(5)
    assert order == ["proposer", "alert_attrib", "person_check"]


def test_the_reservation_is_not_taken_with_engine_locks():
    g = C.EngineGates()

    class Ev:
        def lookup(self, session, window):
            assert not any(x._q for x in g.gates.values())
            return "cached", {}
    with g.stage("confirm"):
        assert C.lookup_reserved(Ev(), g, "s", (0.0, 4.0), reserve=True) == ("cached", {})


# ------------------------------------------------------------------ the loop: announce at the top, grounding sent with the confirm
def _loop_replay(pipeline: bool, seed: int, n_win: int = 30):
    import random

    from test_watch import FakeClock, Stub, WatchCfg, js

    from secondlook.watch.loop import FrameBuffer, WatchLoop
    rng = random.Random(seed)
    rules = [("drinking", "Is someone drinking?"), ("eating", "Is someone eating?")]
    reads = {q: [rng.choice((0.1, 0.9, 0.9)) for _ in range(n_win)] for _, q in rules}
    answers = [rng.choice((0.3, 0.95)) for _ in range(4 * n_win)]
    clock = FakeClock()
    cur = {"k": 0}
    log: list = []

    class Be(Stub):
        def score_yes(self, frames, q):
            log.append(("score", cur["k"]))
            return super().score_yes(frames, q)

        def ground(self, jpegs, phrase):
            log.append(("ground", cur["k"]))
            time.sleep(0.001)
            k = sum(len(j) for j in jpegs) + len(phrase)
            return [] if k % 3 == 0 else [[10 + k % 7, 10, 60, 90]]

    st = Be(clock, {"w": js("replace", rules)}, yes=lambda q, k: reads[q][cur["k"]])
    ev: list = []

    class Confirm:
        def __init__(self):
            self.pairs, self.min_p = C.load_pairs(), C.MIN_P
            self.calls = self.skipped_superseded = 0
            self.jobs, self.ready = [], []

        def announce(self, end):
            log.append(("announce", cur["k"]))
            return True

        def submit(self, token, key, jpegs, times, questions, end=None):
            self.jobs.append((token, len(questions)))

        def poll(self, wait_s=0.0):
            out, self.ready = self.ready, []
            return out

        def outstanding(self):
            return 0

        def queue_summary(self):
            return None
    sc = Confirm()
    buf = FrameBuffer(keep_s=1e6)
    for i in range(4 * (2 * n_win + 8)):
        buf.add(clock.now() + 0.25 * i, f"frame {i}".encode())
    loop = WatchLoop(st, clock, buf, ev.append, WatchCfg(need_yes=1), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=3.0, held=H.Held())
    loop.ground_cfg = G.GroundCfg(label=True, gate=True)
    loop.pipeline = pipeline
    loop.submit("w")
    loop._apply_pending()
    out: list = []
    n_ans = 0
    for k in range(n_win):
        for tok, nq in out:
            sc.ready.append((tok, {"p_yes": answers[n_ans:n_ans + nq]}, None))
            n_ans += nq
        out = []
        cur["k"] = k
        end = 4.0 + 2.0 * k
        clock.t = loop.t0 + end
        loop._window(end)
        out, sc.jobs = list(sc.jobs), []
    keys = ("type", "label", "t", "reason", "p_x", "status", "who_box", "passed")
    seq = [tuple(e.get(x) for x in keys) for e in ev if e["type"] in ("alert", "vetoed", "confirm_superseded", "ground", "ground_veto",
                                                                      "event_update")]
    return seq, log


def test_loop_pipelining_keeps_the_decisions():
    for seed in range(4):
        a, log_a = _loop_replay(False, seed)
        b, log_b = _loop_replay(True, seed)
        assert a == b, seed
        assert any(x[0] == "alert" for x in a) and any(x[0] == "ground" for x in a)
        # pipelined: the window is announced before the proposer scores it; the grounding call was made earlier (with the confirm)
        first = {}
        for kind, k in log_b:
            first.setdefault((kind, k), len(first))
        assert all(first[("announce", k)] < first[("score", k)] for _kind, k in log_b if ("announce", k) in first)
        assert sum(1 for x in log_b if x[0] == "ground") >= sum(1 for x in log_a if x[0] == "ground")
