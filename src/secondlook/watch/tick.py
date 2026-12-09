"""Latency study L2: when the watch loop runs a window, and what a run of windows means in seconds. Every flag is off by default (the
2 s grid, the window-count gate and the 4 fps store, as before).

Flags (read here only):
- `LV_STEP_S`: the window step, a number in STEP_RANGE (seconds) or `auto`. `auto` = continuous: the next window starts as soon as
  the previous one returned, at least `LV_STEP_MIN_S` (default STEP_MIN_S) after its start, and late enough that the proposer's time
  stays at most `LV_PROPOSER_DUTY` (default DUTY) of the wall time (`auto_next`): the confirm, attribution and SAM, which take the GPU
  lock first, keep the rest.
- `LV_TRIGGER_TICK=1`: a sudden change of a person in the tracker's boxes runs a window at once (`TriggerDetector`), at least
  MIN_GAP_S after the previous window.
- `LV_KEEP_FPS`: frames stored per second for the windows (default 4 = ingest.KEEP_EVERY_S 0.25 s; 8 for the continuous mode). A
  window still picks 8 frames over its 4 s, anchored at its end (= now), so its newest frame is the newest stored frame.

Seconds, not window counts (`seconds_mode`: any step other than STEP_S, or auto). Each window counts for the STEP_S (2 s) it was tuned
at: a run of consecutive windows with ends e_1 .. e_k lasts `e_k - e_1 + STEP_S` seconds. need_yes n -> yes for at least
`yes_s(n)` = n x 2 s (need_yes 1: one yes window at any step; 2: ends 2 s apart); REARM_NO -> no for at least `REARM_S` = 4 s (ends
2 s apart). At the 2 s step these are exactly the counts. A gap between two consecutive windows longer than `max_gap_s` (two steps,
at least STEP_S: windows skipped, the rule out of its hours, the loop busy) ends the run: the time nobody looked is neither yes nor no. Smoothing (`smooth_on`, steps below SMOOTH_STEP_S and auto): a yes run must
also hold 2 yes reads whose ends are at most SMOOTH_S apart, so more frequent reads of a noisy proposer do not alert on one read.

A triggered window: in seconds mode nothing special (the run's length is measured in seconds). At the 2 s step (count mode) it is
the grid's next window moved earlier: the grid restarts at it, and in a rule's history it replaces the previous entry when that
entry ended less than one step before it, so consecutive entries stay at least one step apart (a fresher reading, never an extra yes
or no).

Proposer duty (one proposer call per window, about 0.10 s per tick at p50 (M205), 0.38 s p95): step 2 s 5 %, 1 s 10 %, 0.5 s 20 %,
0.25 s 40 %; auto with the 0.25 s floor 40 % at p50 and the 0.75 cap (0.38 / 0.75 = one window per 0.51 s) at p95.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

from secondlook.slice import alerts as A

TRIGGER_ENV, STEP_ENV, STEP_MIN_ENV, DUTY_ENV, KEEP_FPS_ENV = (
    "LV_TRIGGER_TICK", "LV_STEP_S", "LV_STEP_MIN_S", "LV_PROPOSER_DUTY", "LV_KEEP_FPS")
STEP_RANGE = (0.1, 4.0)
STEP_MIN_S = 0.25             # auto: shortest time between two window starts
DUTY = 0.75                   # auto: the proposer's largest share of the wall time
DUTY_RANGE = (0.05, 0.95)
DUTY_WINDOWS = 5              # auto: the proposer seconds of this many recent windows give its duty (their mean)
KEEP_FPS = 4.0
KEEP_FPS_RANGE = (1.0, 16.0)
REARM_S = A.REARM_NO * A.STEP_S      # 4 s
SMOOTH_STEP_S = 0.5           # below this step (and in auto) the smoothing is on
SMOOTH_S = 0.5                # ... two yes reads at most this far apart
EPS = 1e-6

MIN_GAP_S = 0.5               # trigger: shortest time between two windows (a trigger inside it waits until it has passed)
DROP_FRAC = 0.35              # a box height below (1 - this) x its highest of the last DROP_SPAN_S ...
DROP_SPAN_S = 0.5
TALL = 1.3                    # ... or height / width >= TALL within FLIP_SPAN_S and <= WIDE now
WIDE = 0.8
FLIP_SPAN_S = 0.5
GONE_S = 0.5                  # a person not in any result for this long has disappeared (once)
FORGET_S = 2.0                # a track id unseen this long is forgotten: seen again, it appears
COOL_S = 1.0                  # one drop or flip per person per this many seconds (a fall fires once, not per frame)


@dataclass(frozen=True)
class Schedule:
    step_s: float = A.STEP_S      # the grid step; in auto the floor (step_min_s)
    auto: bool = False
    step_min_s: float = STEP_MIN_S
    duty: float = DUTY

    @property
    def seconds_mode(self) -> bool:
        return self.auto or abs(self.step_s - A.STEP_S) > EPS

    @property
    def smooth(self) -> bool:
        return smooth_on(self.step_s, self.auto)


def _on(name: str, v: str | None) -> bool:
    v = str(v or "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"{name} {v!r}: use 1 or 0")


def _num(env, name: str, default: float, lo: float, hi: float) -> float:
    v = str(env.get(name) or "").strip()
    if not v:
        return default
    x = float(v)
    if not lo <= x <= hi:
        raise ValueError(f"{name} {v!r}: a value in [{lo}, {hi}]")
    return x


def trigger_on(env=None) -> bool:
    """LV_TRIGGER_TICK: 1 / on / true / yes = on; unset, empty, 0 / off / false / no = off (the default); anything else is an error."""
    return _on(TRIGGER_ENV, (os.environ if env is None else env).get(TRIGGER_ENV))


def schedule(env=None) -> Schedule:
    """LV_STEP_S (a number in STEP_RANGE, or `auto`; unset: STEP_S), LV_STEP_MIN_S, LV_PROPOSER_DUTY. Bad values are errors."""
    env = os.environ if env is None else env
    step_min = _num(env, STEP_MIN_ENV, STEP_MIN_S, *STEP_RANGE)
    duty = _num(env, DUTY_ENV, DUTY, *DUTY_RANGE)
    v = str(env.get(STEP_ENV) or "").strip().lower()
    if v == "auto":
        return Schedule(step_min, True, step_min, duty)
    return Schedule(_num(env, STEP_ENV, A.STEP_S, *STEP_RANGE), False, step_min, duty)


def keep_every_s(env=None) -> float | None:
    """LV_KEEP_FPS -> the ingest's keep interval (1 / fps); None when unset (the ingest's own default, KEEP_EVERY_S)."""
    env = os.environ if env is None else env
    if not str(env.get(KEEP_FPS_ENV) or "").strip():
        return None
    return 1.0 / _num(env, KEEP_FPS_ENV, KEEP_FPS, *KEEP_FPS_RANGE)


def flags_env(step: str = "", trigger: bool = False, keep_fps: float = 0.0, step_min_s: float = 0.0, duty: float = 0.0) -> dict:
    """The environment of a benchmark arm (only the flags given; validated here, so a bad arm fails before any run starts)."""
    env = {}
    if str(step).strip():
        env[STEP_ENV] = str(step).strip()
    if trigger:
        env[TRIGGER_ENV] = "1"
    if keep_fps:
        env[KEEP_FPS_ENV] = f"{float(keep_fps):g}"
    if step_min_s:
        env[STEP_MIN_ENV] = f"{float(step_min_s):g}"
    if duty:
        env[DUTY_ENV] = f"{float(duty):g}"
    schedule(env)
    trigger_on(env)
    keep_every_s(env)
    return env


def auto_next(started: float, now: float, busy_recent: list[float], step_min_s: float = STEP_MIN_S, duty: float = DUTY) -> float:
    """Auto: the loop second the next window may start after a window that started at `started` and returned at `now`, with
    `busy_recent` the proposer seconds of the recent windows: not before `now`, not before `started + step_min_s`, and one window per
    mean(busy) / duty at most (so the proposer holds the GPU at most `duty` of the time)."""
    busy = [b for b in busy_recent[-DUTY_WINDOWS:] if b is not None and b >= 0]
    period = (sum(busy) / len(busy)) / duty if busy else 0.0
    return max(now, started + step_min_s, started + period)


def smooth_on(step_s: float, auto: bool = False) -> bool:
    return auto or step_s < SMOOTH_STEP_S - EPS


def yes_s(need_yes: int) -> float:
    """need_yes windows at the 2 s step, as seconds of yes."""
    return max(1, int(need_yes)) * A.STEP_S


def run_seconds(ends: list[float]) -> float:
    """How long a run of consecutive windows lasts: from one STEP_S before its first end to its last end."""
    return ends[-1] - ends[0] + A.STEP_S if ends else 0.0


def max_gap_s(sc: Schedule) -> float:
    """The longest gap between two window ends that still counts as one run: two steps, at least STEP_S."""
    return max(2.0 * sc.step_s, A.STEP_S)


def _gap(prev: float | None, t: float, max_gap: float | None) -> bool:
    return max_gap is not None and prev is not None and abs(t - prev) > max_gap + EPS


def _trailing(h: list, max_gap: float | None = None) -> tuple[bool | None, list[float]]:
    """(is the trailing run yes, its ends oldest first); (None, []) for no history. A gap longer than `max_gap` ends the run."""
    if not h:
        return None, []
    kind = h[-1][1] > h[-1][2]
    ends: list[float] = []
    for t, y, n in reversed(h):
        if (y > n) != kind or _gap(ends[-1] if ends else None, t, max_gap):
            break
        ends.append(t)
    return kind, ends[::-1]


def yes_ok(ends: list[float], need_s: float, smooth: bool, smooth_gap_s: float = SMOOTH_S) -> bool:
    if not ends or run_seconds(ends) < need_s - EPS:
        return False
    return not smooth or (len(ends) >= 2 and ends[-1] - ends[-2] <= smooth_gap_s + EPS)


def while_gate_s(h: list, disarmed: bool, need_s: float, rearm_s: float = REARM_S, after: float | None = None,
                 smooth: bool = False, max_gap_s: float | None = None) -> tuple[bool, bool]:
    """`loop.while_gate` in seconds: -> (candidate at the last window, disarmed after it). A disarmed rule re-arms after a no run lasting
    `rearm_s` (the trailing run, or with `after` any such run of windows ending after `after`); an armed rule is a candidate when the
    trailing yes run lasts `need_s` (and, with `smooth`, ends with 2 yes reads at most `max(SMOOTH_S, max_gap_s)` apart). `max_gap_s`:
    a longer gap between two windows ends a run (None: never)."""
    kind, ends = _trailing(h, max_gap_s)
    if disarmed and kind is False and run_seconds(ends) >= rearm_s - EPS:
        disarmed = False
    if disarmed and after is not None:
        run: list[float] = []
        for t, y, n in h:
            if t <= after:
                continue
            if _gap(run[-1] if run else None, t, max_gap_s):
                run = []
            run = [] if y > n else [*run, t]
            if run and run_seconds(run) >= rearm_s - EPS:
                disarmed = False
                break
    sg = max(SMOOTH_S, max_gap_s) if max_gap_s is not None else SMOOTH_S
    return (not disarmed and kind is True and yes_ok(ends, need_s, smooth, sg)), disarmed


def alert_times_s(scores: list, need_s: float, rearm_s: float = REARM_S, smooth: bool = False,
                  max_gap_s: float | None = None) -> list[float]:
    """`alerts.alert_times` in seconds (no gate): the end of each window where an armed rule's yes run reaches `need_s`; then silent
    until a no run has lasted `rearm_s`. `max_gap_s`: a longer gap between two windows ends both runs (None: never)."""
    out: list[float] = []
    armed, yes, no = True, [], []
    sg = max(SMOOTH_S, max_gap_s) if max_gap_s is not None else SMOOTH_S
    prev = None
    for t, y, n in sorted(scores, key=lambda s: s[0]):
        if _gap(prev, t, max_gap_s):
            yes, no = [], []
        prev = t
        if y > n:
            yes, no = [*yes, t], []
        else:
            yes, no = [], [*no, t]
            if not armed and run_seconds(no) >= rearm_s - EPS:
                armed = True
        if armed and yes and yes_ok(yes, need_s, smooth, sg):
            out.append(float(t))
            armed, yes = False, []
    return out


def _hw(box) -> tuple[float, float] | None:
    try:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
    except (TypeError, ValueError):
        return None
    h, w = y2 - y1, x2 - x1
    return (h, w) if h > 0 and w > 0 else None


class TriggerDetector:
    """Per track id: the recent (t, height, width) of its box. `update(t, persons)` -> the reasons of this result, [(kind, id)] with kind
    "drop" | "flip" | "appear" | "disappear" (empty: nothing sudden). `t` is the frame time in seconds (any base, increasing). CPU: a
    few comparisons per person per tracker result."""

    def __init__(self, drop_frac: float = DROP_FRAC, drop_span_s: float = DROP_SPAN_S, tall: float = TALL, wide: float = WIDE,
                 flip_span_s: float = FLIP_SPAN_S, gone_s: float = GONE_S, forget_s: float = FORGET_S, cool_s: float = COOL_S) -> None:
        self.drop_frac, self.drop_span_s, self.tall, self.wide = drop_frac, drop_span_s, tall, wide
        self.flip_span_s, self.gone_s, self.forget_s, self.cool_s = flip_span_s, gone_s, forget_s, cool_s
        self._hist: dict = {}          # id -> [(t, h, w)] of the last max(drop_span_s, flip_span_s)
        self._seen: dict = {}          # id -> last t seen
        self._gone: set = set()        # ids whose disappearance was reported
        self._cool: dict = {}          # (kind, id) -> t of the last report
        self.fired: dict[str, int] = {"drop": 0, "flip": 0, "appear": 0, "disappear": 0}

    def _report(self, out: list, kind: str, pid, t: float) -> None:
        last = self._cool.get((kind, pid))
        if kind in ("drop", "flip") and last is not None and t - last < self.cool_s:
            return
        self._cool[(kind, pid)] = t
        self.fired[kind] += 1
        out.append((kind, pid))

    def update(self, t: float, persons) -> list[tuple[str, object]]:
        t = float(t)
        out: list[tuple[str, object]] = []
        span = max(self.drop_span_s, self.flip_span_s)
        now_ids = set()
        for p in persons or []:
            pid = p.get("id")
            hw = _hw(p.get("box") or ())
            if pid is None or hw is None:
                continue
            now_ids.add(pid)
            h, w = hw
            last = self._seen.get(pid)
            if last is None or t - last > self.forget_s:
                self._hist[pid] = []
                self._report(out, "appear", pid, t)
            self._gone.discard(pid)
            hist = [x for x in self._hist.get(pid, []) if t - x[0] <= span and x[0] < t]
            recent = [x for x in hist if t - x[0] <= self.drop_span_s]
            if recent and h < (1.0 - self.drop_frac) * max(x[1] for x in recent):
                self._report(out, "drop", pid, t)
            if h / w <= self.wide and any(x[1] / x[2] >= self.tall for x in hist if t - x[0] <= self.flip_span_s):
                self._report(out, "flip", pid, t)
            hist.append((t, h, w))
            self._hist[pid] = hist
            self._seen[pid] = t
        for pid, last in list(self._seen.items()):
            if pid in now_ids:
                continue
            if t - last > self.forget_s:
                self._seen.pop(pid, None)
                self._hist.pop(pid, None)
                self._gone.discard(pid)
                for k in [k for k in self._cool if k[1] == pid]:
                    self._cool.pop(k, None)
            elif t - last >= self.gone_s and pid not in self._gone:
                self._gone.add(pid)
                self._report(out, "disappear", pid, t)
        return out


def duty_at(step_s: float, tick_s: float = 0.10) -> float:
    """The proposer's share of the wall time at a fixed step with one `tick_s` proposer call per window."""
    return min(1.0, tick_s / step_s) if step_s > 0 else math.inf
