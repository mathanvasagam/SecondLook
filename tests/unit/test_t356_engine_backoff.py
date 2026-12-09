"""T356 (audit F28-4a, 4b): failed engine restart cycles back off, and after DOWN_CYCLES_MAX cycles the engine is down for good."""
from __future__ import annotations

import itertools

import pytest

import secondlook.watch.engines as E


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def failing_guard(clk, tries, reg=None, **kw):
    """Defaults only unless `kw` asks for more, so the two defect tests run unchanged against the code before T356."""
    def fail():
        tries.append(clk.t)
        raise RuntimeError("boom")
    return E.EngineGuard("proposer", restart_fn=fail, log=lambda *a, **k: None, registry=reg, background=False,
                         sleep=lambda s: setattr(clk, "t", clk.t + s), clock=clk, **kw)


def test_f28_4a_engine_restart_cycles_back_off():
    """Ported from logs/audit_verify/F28/test_f28.py (test_4b_engine_restart_cycles_back_off): on main 21 cycles, 63 attempts, gaps 90 s."""
    clk, tries = Clock(), []
    g = failing_guard(clk, tries)
    g.restart("test")
    starts = [tries[0]]
    for _ in range(20):
        clk.t = g._retry_at
        with pytest.raises(E.EngineUnavailable):
            g.check()
        starts.append(tries[-3])
    gaps = [round(b - a, 1) for a, b in itertools.pairwise(starts)]
    assert len(tries) < 63 or gaps[-1] > gaps[0], f"{len(tries)} restart attempts in 21 cycles, cycle gaps {sorted(set(gaps))} s"


def test_cycle_delays_are_exact_with_injected_jitter():
    clk, tries = Clock(), []
    g = failing_guard(clk, tries, jitter=lambda: 0.5)
    g.restart("test")
    assert tries == [0.0, 30.0, 60.0]                        # first cycle as before: 3 attempts, 30 s apart
    delays = []
    while g.state == E.DOWN:
        delays.append(g._retry_at - clk.t)
        clk.t = g._retry_at
        with pytest.raises(E.EngineUnavailable):
            g.check()
    f = 1.0 - E.RESTART_JITTER * 0.5
    assert delays == [pytest.approx(min(E.RESTART_RETRY_MAX_S, 30.0 * E.RESTART_BACKOFF ** k) * f) for k in range(E.DOWN_CYCLES_MAX - 1)]
    assert g.retry_delay(50) == pytest.approx(E.RESTART_RETRY_MAX_S * f)      # capped


def test_f28_4b_terminal_down_state_stops_attempts_and_says_so():
    clk, tries = Clock(), []
    reg = E.Registry()
    g = failing_guard(clk, tries, reg=reg)
    g.restart("test")
    for _ in range(100_000):
        clk.t += 10.0
        with pytest.raises(E.EngineUnavailable):
            g.check()
    assert len(tries) <= 15, f"{len(tries)} restart attempts in 1e6 s, state {g.state}"     # attempts stop (on main: they never do)
    assert g.state == "failed" and len(tries) == 3 * E.DOWN_CYCLES_MAX
    assert reg.note() == "down for good proposer"
    with pytest.raises(E.EngineUnavailable, match="down for good"):
        g.check()


def test_status_texts_differ():
    clk, tries = Clock(), []
    reg = E.Registry()
    g = failing_guard(clk, tries, reg=reg)
    g.restart("test")
    assert reg.note() == "down proposer"
    g.state = E.RESTARTING
    assert reg.note() == "restarting proposer"


def test_explicit_restart_works_after_down_for_good_and_resets_count():
    clk, tries = Clock(), []
    ok = [False]

    def restart():
        tries.append(clk.t)
        if not ok[0]:
            raise RuntimeError("boom")
    g = E.EngineGuard("x", restart_fn=restart, log=lambda *a, **k: None, registry=None, background=False,
                      sleep=lambda s: setattr(clk, "t", clk.t + s), clock=clk, jitter=lambda: 0.0, cycles_max=2)
    g.restart("test")
    clk.t = g._retry_at
    with pytest.raises(E.EngineUnavailable):
        g.check()
    assert g.state == E.FAILED and g.down_cycles == 2
    assert g.restart("by hand") is True                      # explicit restart runs although down for good, and the count starts again
    assert g.state == E.DOWN and g.down_cycles == 1 and len(tries) == 9
    ok[0] = True
    clk.t += 1e6
    assert g.restart("by hand") is True
    assert g.state == E.OK and g.down_cycles == 0 and g.restarts == 1
