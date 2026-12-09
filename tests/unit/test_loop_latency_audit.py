"""Watch loop correctness under the latency switches: a speculative confirm is adopted only when it was scored on the server window
`_hold` wants, the window is announced once, the finisher queues an answer under the lock that took it and never stalls the window
thread for long, the L1 stamps are the real submit and arrival, the seconds-mode runs break on gaps, and the build makes a schedule
only for LV_STEP_S."""
from __future__ import annotations

import concurrent.futures as cf
import threading
import time

import pytest

from secondlook.watch import loop as L
from secondlook.watch import tick as TK
from secondlook.watch.plan import WatchItem

Q = "Is someone at the door?"


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1e-6)


class Buf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"

    def last_time(self):
        return None


class PushConfirm:
    """A confirmer with a pusher: `window_for(end)` is the server window of `end`; answers are put in by the test."""
    min_p = 0.8
    joint_gate = True
    calls = skipped_superseded = 0

    def __init__(self):
        self.pairs: dict = {}
        self.pusher = object()
        self.jobs: list = []
        self.ready: list = []
        self.announces: list = []

    def window_for(self, end):
        return (end - 4.0, end - 0.25)

    def announce(self, end):
        self.announces.append(end)
        return True

    def submit(self, key, token, jpegs, times, questions, end=None):
        self.jobs.append((token, list(questions), end))

    def answer(self, token, window, p=0.95):
        res = {"p_yes": [p]}
        if window is not None:
            res["window"] = list(window)
        self.ready.append((token, res, None))

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def redeliver(self, token, res, err):
        self.ready.append((token, res, err))

    def outstanding(self):
        return 0

    def queue_summary(self):
        return None


class Be:
    def __init__(self, hook=None):
        self.hook = hook

    def score_yes(self, frames, q):
        if self.hook:
            self.hook()
        return 0.9, 0.1


def spec_loop(hook_kind=None):
    clk, ev, sc = Clock(), [], PushConfirm()
    state = {}

    def hook():                       # the speculative job answers while the proposer scores
        if hook_kind and sc.jobs and "done" not in state:
            state["done"] = True
            tok, _q, end = sc.jobs[0]
            sc.answer(tok, sc.window_for(end) if hook_kind == "same" else (end - 5.0, end - 1.0))
    wl = L.WatchLoop(Be(hook), clk, Buf(), ev.append, L.WatchCfg(need_yes=1), confirm=sc, confirm_scope="all", policy="while")
    wl.spec_on = True
    wl.items = [WatchItem("door", Q)]
    wl._last_p["door"] = 0.9
    clk.t = wl.t0 + 4.0
    return wl, clk, ev, sc


def alerts(ev):
    return [e for e in ev if e["type"] == "alert"]


def test_a_speculative_answer_on_the_wanted_window_is_used():
    wl, _clk, ev, sc = spec_loop("same")
    wl._window(4.0)
    wl.poll_confirms()
    assert len(sc.jobs) == 1 and wl.spec_stats["spec_used"] == 1 and len(alerts(ev)) == 1


def test_a_speculative_answer_on_another_window_is_not_used():
    wl, _clk, ev, sc = spec_loop("other")
    wl._window(4.0)
    assert len(sc.jobs) == 2 and wl.spec_stats["spec_used"] == 0      # a fresh confirm for the wanted window
    wl.poll_confirms()
    assert alerts(ev) == []
    sc.answer(sc.jobs[1][0], sc.window_for(4.0))
    wl.poll_confirms()
    assert len(alerts(ev)) == 1


@pytest.mark.parametrize("window", ["other", None])
def test_an_adopted_job_answered_on_another_window_or_without_one_is_asked_again(window):
    wl, _clk, ev, sc = spec_loop(None)
    wl._window(4.0)
    assert len(sc.jobs) == 1 and wl.spec_stats["spec_used"] == 1
    tok = sc.jobs[0][0]
    sc.answer(tok, None if window is None else (0.0, 3.0))
    wl.poll_confirms()
    assert alerts(ev) == [] and len(sc.jobs) == 2 and wl.spec_stats["spec_resubmit"] == 1
    assert sc.jobs[1][1] == [Q] and sc.jobs[1][2] == 4.0
    sc.answer(sc.jobs[1][0], (99.0, 99.5))            # the resubmitted job is an ordinary confirm: its answer is acted on
    wl.poll_confirms()
    assert len(alerts(ev)) == 1


def test_an_adopted_job_answered_on_the_wanted_window_is_acted_on():
    wl, _clk, ev, sc = spec_loop(None)
    wl._window(4.0)
    sc.answer(sc.jobs[0][0], sc.window_for(4.0))
    wl.poll_confirms()
    assert len(sc.jobs) == 1 and len(alerts(ev)) == 1


def test_the_window_is_announced_once_with_the_pipeline_on():
    wl, _clk, _ev, sc = spec_loop(None)
    wl.spec_on = False
    wl.pipeline = True
    wl._window(4.0)
    assert sc.announces == [4.0]


def test_submit_is_stamped_at_the_real_submit_and_confirm_done_at_the_arrival():
    wl, clk, ev, sc = spec_loop(None)
    wl.spec_on = False
    t_scored = clk.t
    orig = wl._attrib_prefetch

    def slow_prefetch(label, end):                    # hold work between the end of the scoring and the submit
        clk.t += 0.5
        return orig(label, end)
    wl._attrib_prefetch = slow_prefetch
    wl._window(4.0)
    gate = threading.Event()
    assert wl.start_finisher()
    wl._fin_submit(lambda: gate.wait(10.0), ["other"], {})      # the finisher is busy when the answer arrives
    sc.answer(sc.jobs[0][0], sc.window_for(4.0))
    clk.t += 1.0
    arrival = clk.t - wl.t0
    wl.poll_confirms()
    clk.t += 2.0                                      # acted on later
    gate.set()
    assert wl.finisher_drain(5.0)
    wl.stop_finisher()
    (a,) = alerts(ev)
    tm = a["timing"]
    assert tm["submit"] == pytest.approx(t_scored - wl.t0 + 0.5, abs=1e-3)      # the real submit, not the end of the scoring
    assert tm["confirm_done"] == pytest.approx(arrival, abs=1e-3)


def test_finisher_answers_are_queued_under_the_lock_that_took_them():
    wl, _clk, ev, sc = spec_loop(None)
    wl.spec_on = False
    seen = []
    real = wl._fin_enqueue

    def enq(job, labels, pend):
        seen.append(wl._plock._is_owned())
        return real(job, labels, pend)
    wl._fin_enqueue = enq
    assert wl.start_finisher()
    wl._window(4.0)
    sc.answer(sc.jobs[0][0], sc.window_for(4.0))
    wl.poll_confirms()
    assert wl.finisher_drain(5.0)
    wl.stop_finisher()
    assert seen == [True] and len(alerts(ev)) == 1


def test_the_window_waits_at_most_about_one_step_for_a_slow_finish():
    clk, ev, sc = Clock(), [], PushConfirm()
    wl = L.WatchLoop(Be(), clk, Buf(), ev.append, L.WatchCfg(need_yes=1, step_s=0.2), confirm=sc, confirm_scope="all",
                     policy="while")
    wl.items = [WatchItem("door", Q)]
    clk.t = wl.t0 + 4.0
    gate = threading.Event()
    assert wl.start_finisher()
    wl._fin_submit(lambda: gate.wait(10.0), ["door"], {})
    t0 = time.monotonic()
    wl._window(4.0)
    took = time.monotonic() - t0
    gate.set()
    wl.stop_finisher()
    assert took < 2.0


def test_stop_finisher_keeps_a_thread_that_did_not_stop_until_it_does():
    wl, _clk, _ev, _sc = spec_loop(None)
    gate = threading.Event()
    assert wl.start_finisher()
    th = wl._fin_thread
    wl._fin_submit(lambda: gate.wait(10.0), ["door"], {})
    wl.stop_finisher(timeout_s=0.05)
    assert wl._fin_thread is th and wl._fin_q is None and wl.start_finisher()      # no second finisher while it runs
    ran = []
    wl._fin_submit(lambda: ran.append(1), ["door"], {})                           # later answers: inline
    assert ran == [1]
    gate.set()
    th.join(5.0)
    assert wl._fin_thread is None


class Focus:
    def __init__(self):
        self.bound = {"P1": 1}

    def attrib_tracks(self, t0, end):
        return {"P1": [0, 0, 10, 10]}, (100, 100)

    def active(self):
        return {"P1": 1}

    def track_id(self, label):
        return 1


def test_a_prefetched_attribution_that_never_answers_times_out(monkeypatch):
    monkeypatch.setattr(L, "PREFETCH_WAIT_S", 0.05)
    clk, ev = Clock(), []
    conf = type("C", (), {"backend": type("B", (), {"attrib": staticmethod(lambda *a, **k: {"p_yes": {"P1": 0.9}})})()})()
    wl = L.WatchLoop(Be(), clk, Buf(), ev.append, L.WatchCfg(), confirm=conf, attrib="bac", focus=Focus())
    it = WatchItem("drinks (P1)", "Is P1 drinking?", scope="P1", scene_q="Is someone drinking?")
    wl.items = [it]
    phrase = L.rule_phrase(it)
    t0 = time.monotonic()
    got = wl._attrib_gate("drinks (P1)", 4.0, pre=(cf.Future(), phrase, frozenset({"P1"})))
    assert time.monotonic() - t0 < 2.0 and got is None and wl.attrib_stats["fallbacks"] == 1


class TimedBuf(Buf):
    def __init__(self, t0):
        self.frames = [(t0 + 3.5, b"a"), (t0 + 4.2, b"b")]

    def pick_timed(self, times):
        return [min(self.frames, key=lambda f: abs(f[0] - t)) for t in times]

    def since(self, t):
        return [f for f in self.frames if f[0] > t]


def test_the_person_check_capture_is_not_newer_than_its_end():
    clk = Clock()
    wl = L.WatchLoop(Be(), clk, Buf(), lambda e: None, L.WatchCfg())
    wl.buf = TimedBuf(wl.t0)
    assert wl._newest_at(wl.t0 + 4.0) == pytest.approx(wl.t0 + 3.5)      # the nearest (4.2) came after the end


def test_seconds_mode_runs_break_on_gaps():
    sc = TK.Schedule(step_s=1.0)
    gap = TK.max_gap_s(sc)
    assert gap == 2.0
    h = [(10.0, 0.9, 0.1), (20.0, 0.9, 0.1)]          # two yes reads 10 s apart: not a 12 s yes run
    assert TK.while_gate_s(h, False, TK.yes_s(2), max_gap_s=gap) == (False, False)
    assert TK.while_gate_s(h, False, TK.yes_s(2)) == (True, False)      # without the gap rule (as before)
    h = [(10.0, 0.9, 0.1), (11.0, 0.9, 0.1)]
    assert TK.while_gate_s(h, False, TK.yes_s(2), max_gap_s=gap)[0] is False
    h.append((12.0, 0.9, 0.1))
    assert TK.while_gate_s(h, False, TK.yes_s(2), max_gap_s=gap)[0] is True
    no = [(2.0, 0.1, 0.9), (30.0, 0.1, 0.9)]          # a disarmed rule does not re-arm over a gap
    assert TK.while_gate_s(no, True, 4.0, max_gap_s=gap) == (False, True)
    assert TK.alert_times_s([(10.0, 0.9, 0.1), (20.0, 0.9, 0.1)], TK.yes_s(2), max_gap_s=gap) == []
    assert TK.alert_times_s([(10.0, 0.9, 0.1), (20.0, 0.9, 0.1)], TK.yes_s(2)) == [20.0]


def test_the_loop_gate_uses_the_gap_rule_in_seconds_mode():
    wl = L.WatchLoop(Be(), Clock(), Buf(), lambda e: None, L.WatchCfg(need_yes=2))
    wl.schedule = TK.Schedule(step_s=1.0)
    h = [(10.0, 0.9, 0.1), (20.0, 0.9, 0.1)]
    assert wl._candidate("r", h, 20.0, WatchItem("r", "Is r?")) is False


@pytest.mark.parametrize("env,step", [({}, None), ({"LV_STEP_MIN_S": "0.5"}, None), ({"LV_PROPOSER_DUTY": "0.5"}, None),
                                      ({"LV_STEP_S": "1"}, 1.0), ({"LV_STEP_S": "auto", "LV_STEP_MIN_S": "0.5"}, 0.5)])
def test_the_build_makes_a_schedule_only_for_lv_step_s(env, step):
    from secondlook.watch import build as B
    sc = B.loop_schedule(env)
    assert (sc is None) == (step is None) and (sc is None or sc.step_s == step)
    with pytest.raises(ValueError):
        B.loop_schedule({"LV_PROPOSER_DUTY": "7"})      # a bad value still fails at the start


def test_wait_fresh_frame_reads_the_loop_clock():
    class B:
        def last_time(self):
            return 1.0
    clk = Clock(0.0)
    wl = L.WatchLoop(Be(), clk, Buf(), lambda e: None, L.WatchCfg())
    wl.buf = B()
    t0 = time.monotonic()
    wl._wait_fresh_frame()                            # the test clock advances on sleep: no real waiting
    assert time.monotonic() - t0 < 0.05 and clk.t >= L.FRAME_SYNC_MAX_S
