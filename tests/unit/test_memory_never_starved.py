"""4 Dec 2026, live log of a session with continuous checks (LV_STEP_S=auto): "scene captions: periods 263, done 1, deferred (check due)
262" and "captions: attempted 0": a check was always due within CAPTION_DUE_S, so the memory kept only the alerts and questions about
the past found nothing. A memory timer deferred for MAX_DEFER_S now runs anyway, waiting up to FORCED_WAIT_S for the GPU lock."""
from types import SimpleNamespace

from secondlook.watch import memory as M


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_defer_limit():
    clk = Clock()
    d = M.DeferLimit(clk, max_s=10.0)
    assert d.ok(True) and not d.forced
    assert not d.ok(False)
    clk.t = 9.9
    assert not d.ok(False)
    clk.t = 10.0
    assert d.ok(False) and d.forced and d.n_forced == 1
    assert not d.ok(False)                       # the next run waits its own MAX_DEFER_S again
    assert d.ok(True) and not d.forced and d.since is None


def test_person_captions_run_when_a_check_is_always_due():
    clk, waits = Clock(), []
    mem = SimpleNamespace(clock=lambda: 0.0, observe_caption=lambda **kw: True)
    timer = M.CaptionTimer(mem, lambda: [("P1", 1, b"j")], lambda j, wait_s=0.0: waits.append(wait_s) or "{}", lambda: "S", every_s=6.0,
                           ready=lambda: False, clock=clk)
    timer.appear = lambda *a, **k: False
    assert timer.tick() is False and waits == []
    clk.t = M.MAX_DEFER_S
    assert timer.tick() is True and waits == [M.FORCED_WAIT_S] and timer.n_done == 1


def test_scene_captions_run_when_a_check_is_always_due():
    clk, waits = Clock(), []
    mem = SimpleNamespace(clock=lambda: 0.0, observe_scene=lambda **kw: True)
    t = M.SceneTimer(mem, lambda: (b"j", [], 100), lambda j, q, wait_s=0.0: waits.append(wait_s) or "A room.", lambda: "S", every_s=4.0,
                     ready=lambda: False, clock=clk)
    assert t.tick() == "deferred"
    clk.t = M.MAX_DEFER_S + 0.1
    assert t.tick() == "done" and waits == [M.FORCED_WAIT_S]
