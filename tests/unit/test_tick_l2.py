"""Latency study L2 (secondlook.watch.tick): the flags (all off by default), the seconds gate against the window-count gate, the
decisions at steps 2 / 1 / 0.5 / 0.25 on slow-changing score streams, the continuous scheduler, the trigger detector on synthetic box
sequences, the loop with a triggered window, and the bench flags."""
import itertools
import random

import pytest
from test_watch import FakeClock, Stub, WatchCfg, js
from test_watch_confirm import OPEN, DistinctBuf

import bench_charades as bc
from secondlook.slice import alerts as A
from secondlook.watch import tick as TK
from secondlook.watch.loop import WatchLoop, while_gate


# ---------------------------------------------------------------- flags
def test_flags_are_off_by_default_and_checked():
    sc = TK.schedule({})
    assert sc == TK.Schedule() and sc.step_s == A.STEP_S and not sc.auto and not sc.seconds_mode and not sc.smooth
    assert not TK.trigger_on({}) and TK.keep_every_s({}) is None
    assert TK.schedule({"LV_STEP_S": "1"}).seconds_mode and not TK.schedule({"LV_STEP_S": "1"}).smooth
    assert TK.schedule({"LV_STEP_S": "0.25"}).smooth and TK.schedule({"LV_STEP_S": "0.1"}).step_s == 0.1
    au = TK.schedule({"LV_STEP_S": "auto", "LV_STEP_MIN_S": "0.3", "LV_PROPOSER_DUTY": "0.5"})
    assert au.auto and au.step_s == 0.3 and au.duty == 0.5 and au.smooth and au.seconds_mode
    assert TK.trigger_on({"LV_TRIGGER_TICK": "1"}) and TK.keep_every_s({"LV_KEEP_FPS": "8"}) == 0.125
    for bad in ({"LV_STEP_S": "0.05"}, {"LV_STEP_S": "5"}, {"LV_STEP_S": "fast"}, {"LV_PROPOSER_DUTY": "1"}):
        with pytest.raises(ValueError):
            TK.schedule(bad)
    with pytest.raises(ValueError):
        TK.trigger_on({"LV_TRIGGER_TICK": "maybe"})
    with pytest.raises(ValueError):
        TK.keep_every_s({"LV_KEEP_FPS": "40"})


def test_bench_flags():
    assert bc.latency_flags() == {} and bc.flags_suffix({}) == ""
    f = bc.latency_flags("auto", True, 8, 0.25, 0.75)
    assert f == {"LV_STEP_S": "auto", "LV_TRIGGER_TICK": "1", "LV_KEEP_FPS": "8", "LV_STEP_MIN_S": "0.25", "LV_PROPOSER_DUTY": "0.75"}
    assert bc.flags_suffix({"LV_STEP_S": "1", "LV_TRIGGER_TICK": "1"}) == "-step1-trig"
    env = {"LV_STEP_S": "0.5", "OTHER": "x"}
    bc.apply_flags({"LV_TRIGGER_TICK": "1"}, env)
    assert env == {"OTHER": "x", "LV_TRIGGER_TICK": "1"}
    with pytest.raises(ValueError):
        bc.latency_flags("0.01")


# ---------------------------------------------------------------- the seconds gate is the count gate at 2 s
def _random_history(rng, n, step=2.0):
    return [(4.0 + k * step, rng.random(), rng.random()) for k in range(n)]


def test_seconds_gate_equals_the_count_gate_at_the_2_s_step():
    rng = random.Random(7)
    for _ in range(400):
        h = _random_history(rng, rng.randint(0, 9))
        need = rng.choice((1, 2))
        for disarmed in (False, True):
            after = None if not h or rng.random() < 0.5 else rng.choice(h)[0]
            assert TK.while_gate_s(h, disarmed, TK.yes_s(need), TK.REARM_S, after=after) == \
                while_gate(h, disarmed, need, A.REARM_NO, after=after), (h, need, disarmed, after)
        assert TK.alert_times_s(h, TK.yes_s(need)) == A.alert_times(h, need)


def _stream(step, segments, end_s=80.0, lag=0.5):
    """Windows ending every `step` s from 4 s: yes while the action has been on for `lag` s and until `lag` s after it stopped."""
    out, t = [], 4.0
    while t <= end_s + 1e-9:
        on = any(s + lag <= t <= e + lag for s, e in segments)
        out.append((round(t, 4), 0.9 if on else 0.1, 0.1 if on else 0.9))
        t += step
    return out


@pytest.mark.parametrize("need", [1, 2])
def test_slow_streams_decide_the_same_at_every_step(need):
    """Actions lasting >= 6 s with gaps of < 1.5 s (no re-arm) or > 6 s (re-arm): the same alerts at steps 2, 1, 0.5, 0.25, each within
    one 2 s step (plus the smoothing read) of the 2 s alert."""
    cases = [[(10.0, 20.0)], [(10.0, 20.0), (21.0, 30.0)], [(10.0, 20.0), (28.0, 40.0)], [(10.0, 17.0), (26.0, 33.0), (34.0, 50.0)]]
    for segs in cases:
        base = A.alert_times(_stream(2.0, segs), need)
        for step in (2.0, 1.0, 0.5, 0.25):
            sc = TK.Schedule(step)
            got = TK.alert_times_s(_stream(step, segs), TK.yes_s(need), TK.REARM_S, smooth=sc.smooth)
            assert len(got) == len(base), (segs, step, got, base)
            assert all(b - 2.0 - 1e-6 <= g <= b + step + 1e-6 for g, b in zip(got, base, strict=True)), (segs, step, got, base)


def test_smoothing_needs_two_close_yes_reads():
    h = [(4.0, 0.1, 0.9), (4.25, 0.9, 0.1)]
    assert TK.while_gate_s(h, False, TK.yes_s(1), smooth=False)[0]
    assert not TK.while_gate_s(h, False, TK.yes_s(1), smooth=True)[0]
    assert TK.while_gate_s([*h, (4.5, 0.9, 0.1)], False, TK.yes_s(1), smooth=True)[0]
    assert not TK.while_gate_s([(4.0, 0.9, 0.1), (5.0, 0.9, 0.1)], False, TK.yes_s(1), smooth=True)[0]      # reads 1 s apart
    flicker = [(4.0 + 0.25 * k, *((0.9, 0.1) if k % 2 else (0.1, 0.9))) for k in range(40)]      # one-read blips
    assert TK.alert_times_s(flicker, TK.yes_s(1), smooth=True) == []


def test_seconds_rearm_needs_four_seconds_of_no():
    yes = [(4.0, 0.9, 0.1)]
    no = [(4.0 + 0.5 * k, 0.1, 0.9) for k in range(1, 5)]      # no reads 4.5 .. 6.0: lasts 3.5 s
    assert TK.while_gate_s(yes + no, True, TK.yes_s(1))[1] is True
    assert TK.while_gate_s([*yes, *no, (6.5, 0.1, 0.9)], True, TK.yes_s(1))[1] is False      # 4 s


# ---------------------------------------------------------------- the continuous scheduler
def test_auto_next_keeps_the_floor_and_the_duty():
    assert TK.auto_next(10.0, 10.1, [0.1]) == pytest.approx(10.25)                 # the floor
    assert TK.auto_next(10.0, 10.4, [0.1]) == pytest.approx(10.4)                  # at once after a slow window
    assert TK.auto_next(10.0, 10.3, [0.3, 0.3], duty=0.75) == pytest.approx(10.4)  # 0.3 / 0.75
    assert TK.auto_next(10.0, 10.0, []) == pytest.approx(10.25)
    assert TK.duty_at(2.0) == pytest.approx(0.05) and TK.duty_at(0.25) == pytest.approx(0.4)


def test_auto_loop_runs_back_to_back_within_the_duty():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.1, cost=0.1)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), [].append, WatchCfg())
    loop.schedule = TK.schedule({"LV_STEP_S": "auto"})
    loop.submit("w")
    loop.run(until_s=10.0)
    ends = [w["end"] for w in loop.windows]
    gaps = [b - a for a, b in itertools.pairwise(ends)]
    assert len(ends) > 15 and min(gaps) >= 0.25 - 1e-6 and max(gaps[1:]) < 0.5
    busy = sum(w["qwen_s"] for w in loop.windows)
    assert busy / (ends[-1] - ends[0] + gaps[-1]) <= 0.75 + 0.05


def test_default_loop_keeps_the_2_s_grid_and_counts():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.9)
    ev = []
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg())
    loop.submit("w")
    loop.run(until_s=9.0)
    assert [round(w["end"]) for w in loop.windows] == [4, 6, 8] and "schedule" not in loop.state()
    assert [e["t"] for e in ev if e["type"] == "alert"] == [pytest.approx(6.0, abs=0.1)]      # need_yes 2 = 2 windows


# ---------------------------------------------------------------- the trigger detector
def _feed(det, seq, fps=16.0):
    out = []
    for k, persons in enumerate(seq):
        out += [(k / fps, r) for r in det.update(k / fps, persons)]
    return out


def stand(pid=1, h=300.0):
    return {"id": pid, "box": [100, 400 - h, 220, 400]}


def lie(pid=1):
    return {"id": pid, "box": [60, 320, 300, 400]}


def test_a_fall_fires_once_soon_after_it():
    seq = [[stand()]] * 16 + [[stand(h=300 - 40 * k)] for k in range(1, 5)] + [[lie()]] * 32
    got = _feed(TK.TriggerDetector(), seq)
    kinds = [r[0] for _, r in got]
    assert kinds[0] == "appear" and "drop" in kinds and kinds.count("drop") == 1
    t_drop = next(t for t, r in got if r[0] == "drop")
    assert 1.0 <= t_drop <= 1.0 + 4 / 16 + 1e-6


def test_a_flip_without_a_big_drop_fires():
    seq = [[{"id": 1, "box": [100, 100, 200, 260]}]] * 8 + [[{"id": 1, "box": [60, 170, 280, 270]}]] * 8      # h/w 1.6 -> 0.45, h -37%
    kinds = [r[0] for _, r in _feed(TK.TriggerDetector(drop_frac=0.9), seq)]
    assert "flip" in kinds


def test_slow_sitting_and_box_jitter_do_not_fire():
    rng = random.Random(3)
    seq = [[stand(h=300 - 90 * k / 48 + rng.uniform(-4, 4))] for k in range(48)]      # -30 % over 3 s
    kinds = [r[0] for _, r in _feed(TK.TriggerDetector(), seq)]
    assert kinds == ["appear"]


def test_appear_disappear_and_flicker():
    det = TK.TriggerDetector()
    seq = [[stand()]] * 8 + [[]] * 4 + [[stand()]] * 8 + [[]] * 12 + [[stand(2)]] * 4
    got = [(round(t, 4), r) for t, r in _feed(det, seq)]
    kinds = [r for _, r in got]
    assert kinds == [("appear", 1), ("disappear", 1), ("appear", 2)]      # a 0.25 s gap is a flicker (no event)
    assert TK.TriggerDetector().update(0.0, [{"id": None, "box": [0, 0, 1, 1]}, {"id": 3, "box": [0, 0, 0, 0]}]) == []
    gone = TK.TriggerDetector(forget_s=1.0)
    _feed(gone, [[stand()]] * 2 + [[]] * 40 + [[stand()]])
    assert gone.fired["appear"] == 2      # forgotten after forget_s, then it appears again


# ---------------------------------------------------------------- a triggered window in the loop
class Tracks:
    """Tracker stand-in: a standing person until loop second `fall_at`, lying after it; results every 1/16 s."""

    def __init__(self, clock, fall_at):
        self.clock, self.fall_at, self.t0 = clock, fall_at, clock.now()

    def _p(self, t):
        return [stand() if t - self.t0 < self.fall_at else lie()]

    def trail_since(self, t):
        now = self.clock.now()
        k0 = int(max(t - self.t0, now - self.t0 - 2.0) * 16) + 1
        return [(self.t0 + k / 16, self._p(self.t0 + k / 16)) for k in range(max(k0, 0), int((now - self.t0) * 16) + 1)]

    def persons(self):
        return self._p(self.clock.now())

    def latest(self):
        return {"t": self.clock.now(), "w": 640, "h": 480, "persons": self.persons()}


def test_a_trigger_runs_a_window_at_once_and_restarts_the_grid():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.1)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), [].append, WatchCfg(), tracks=Tracks(clock, 7.03))
    loop.trigger = TK.TriggerDetector()
    loop.submit("w")
    loop.run(until_s=12.0)
    ends = [round(w["end"], 2) for w in loop.windows]
    trig = [w for w in loop.windows if w.get("trigger")]
    assert len(trig) == 1 and 7.03 <= trig[0]["end"] <= 7.2, ends
    assert ends[:2] == [4.0, 6.0] and any(abs(e - (trig[0]["end"] + 2.0)) < 0.06 for e in ends)
    assert loop.state()["schedule"]["trigger"]["ticks"] == 1


def test_a_trigger_inside_the_gap_waits_for_it():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.1, cost=0.05)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), [].append, WatchCfg(), tracks=Tracks(clock, 6.1))
    loop.trigger = TK.TriggerDetector()
    loop.submit("w")
    loop.run(until_s=8.0)
    trig = [w for w in loop.windows if w.get("trigger")]
    assert len(trig) == 1 and trig[0]["end"] >= 6.0 + TK.MIN_GAP_S - 1e-6


def test_a_triggered_window_replaces_the_previous_history_entry_at_2_s():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [OPEN])}, yes=lambda q, k: 0.9)
    ev = []
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(), tracks=Tracks(clock, 7.03))
    loop.trigger = TK.TriggerDetector()
    loop.submit("w")
    loop.run(until_s=7.5)
    h = loop.hist[OPEN[0]]
    assert [round(t) for t, _, _ in h] == [4, 7]      # 6 was replaced by the triggered 7.0x: entries stay >= one step apart
    assert all(b[0] - a[0] >= 2.0 - 1e-6 for a, b in itertools.pairwise(h))
