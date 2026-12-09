"""T197: per-person state memory (event ledger). Pure logic, no model calls (research m12, item 1).

A ledger holds, per (person, action), a state machine fed in time order by judge scores p (the P(yes) of one tick).
Only state-type actions (sit, stand, lie, hold, carry, watch, talk to, listen to; `configs/ledger.json`) are held;
a transition action (open, drink, pick up, ...) passes its score through and never has a row.

State machine of one (person, action), per observation (t, p):
  enter    p >= hi on `k_enter` consecutive fresh observations.
  stay     while p >= lo, and while nothing contradicts it (a tick without observation is not contrary evidence).
  exit     p < lo on `m_exit` consecutive observations (contrary); a gap since the last observation longer than `gap_s`
           (track loss); a re-identification similarity below `reid_min`; more than `hold_s` since the last fresh support.
Fresh support is an observation with p >= hi that was NOT conditioned on the ledger. A memory-conditioned observation
(the judge was shown the remembered state) can only be contrary evidence: it never enters a state, never refreshes
the hold timer, never resets the contrary count (no self-refresh). The ledger's own held state is never an observation.

Rows are immutable: LedgerRow(person, action, start, end, ticks). `start` = the first observation of the entering run,
`end` = the last tick at which the state was active (the exit tick is not included), `ticks` = the fresh supporting ticks.
Causal: the result of a tick depends on that tick and the earlier ones only.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "configs" / "ledger.json"
PARAM_KEYS = ("hi", "lo", "k_enter", "m_exit", "gap_s", "reid_min", "hold_s")
CONFIG_KEYS = ("state_actions", "grid", *PARAM_KEYS)


@dataclass(frozen=True)
class LedgerParams:
    hi: float = 0.8
    lo: float = 0.5
    k_enter: int = 1
    m_exit: int = 1
    gap_s: float = 4.0
    reid_min: float = 0.6
    hold_s: float = 10.0

    def __post_init__(self):
        if not 0.0 <= self.lo <= self.hi <= 1.0:
            raise ValueError(f"need 0 <= lo <= hi <= 1, got lo={self.lo} hi={self.hi}")
        if self.k_enter < 1 or self.m_exit < 1:
            raise ValueError("k_enter and m_exit are at least 1")
        if self.gap_s < 0 or self.hold_s < 0 or not 0.0 <= self.reid_min <= 1.0:
            raise ValueError("gap_s and hold_s are >= 0 and reid_min is in [0, 1]")


@dataclass(frozen=True)
class LedgerConfig:
    state_actions: tuple[str, ...]
    params: LedgerParams
    grid: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LedgerRow:
    person: object
    action: str
    start: float
    end: float
    ticks: tuple[float, ...]


@dataclass(frozen=True)
class TickResult:
    active: bool            # the state is held after this tick
    score: float | None     # p, or max(p, p of the last fresh support) while held; None without observation and without state
    row: LedgerRow | None   # the row closed by this tick (exit), if any
    reason: str = ""        # why the state ended at this tick: contrary, gap, reid, timeout


def load_config(path=CONFIG_PATH) -> LedgerConfig:
    """configs/ledger.json; an unknown key is an error."""
    raw = json.loads(pathlib.Path(path).read_text())
    extra = sorted(set(raw) - set(CONFIG_KEYS))
    if extra:
        raise ValueError(f"{path}: unknown keys {extra}")
    missing = sorted(set(CONFIG_KEYS) - set(raw))
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    grid = raw["grid"]
    bad = sorted(set(grid) - set(PARAM_KEYS))
    if bad:
        raise ValueError(f"{path}: unknown grid keys {bad}")
    return LedgerConfig(tuple(raw["state_actions"]), LedgerParams(**{k: raw[k] for k in PARAM_KEYS}), grid)


def action_key(action: str) -> list[str]:
    """Parts of an action phrase: parenthetical dropped, split on '/', lower case ('lie/sleep' -> ['lie', 'sleep'])."""
    base = action.split("(")[0].strip().lower()
    return [p.strip() for p in base.split("/") if p.strip()]


def is_state_action(action: str, state_actions: tuple[str, ...]) -> bool:
    """True when a part of the action equals a configured state action ('carry/hold (an object)' -> carry; 'stand up' is not 'stand')."""
    return any(part in state_actions for part in action_key(action))


class StateTracker:
    """The state machine of one (person, action). `step` is called in time order."""

    def __init__(self, person, action: str, params: LedgerParams):
        self.person, self.action, self.params = person, action, params
        self.active = False
        self._start = 0.0
        self._ticks: list[float] = []         # fresh supporting ticks of the current state
        self._pending: list[float] = []       # the consecutive fresh p >= hi ticks before entry
        self._contrary = 0
        self._last_seen: float | None = None  # last tick with an observation
        self._last_support: float | None = None
        self._support_p = 0.0
        self._last_active: float | None = None

    def _close(self) -> LedgerRow:
        row = LedgerRow(self.person, self.action, self._start, self._last_active, tuple(self._ticks))
        self.active = False
        self._ticks, self._pending, self._contrary = [], [], 0
        self._last_support = self._last_active = None
        return row

    def step(self, t: float, p: float | None = None, reid_sim: float | None = None, memory_conditioned: bool = False) -> TickResult:
        """One tick. p None: the person was not observed at t (track absent). reid_sim: similarity of the re-identification
        that gave this observation to the person (None = not checked). memory_conditioned: the judge saw the held state."""
        if self._last_seen is not None and t < self._last_seen:
            raise ValueError(f"tick {t} is before the last tick {self._last_seen}")
        q, row, reason = self.params, None, ""
        gap_lost = self._last_seen is not None and t - self._last_seen > q.gap_s
        reid_bad = p is not None and reid_sim is not None and reid_sim < q.reid_min
        if gap_lost or reid_bad:
            # identity or continuity is doubtful: the state expires to unknown and the observation starts again
            reason = "gap" if gap_lost else "reid"
            row = self._close() if self.active else None
            self._pending, self._contrary = [], 0
        if p is None:
            return self._unobserved(t, row, reason)
        self._last_seen = t
        if reid_bad:
            return TickResult(False, p, row, reason)       # a doubtful observation is not evidence for anyone
        fresh = p >= q.hi and not memory_conditioned
        if self.active:
            if fresh:
                self._contrary = 0
                self._last_support, self._support_p = t, p
                self._ticks.append(t)
            elif p < q.lo:
                self._contrary += 1
            elif not memory_conditioned:
                self._contrary = 0
            if self._contrary >= q.m_exit:
                return TickResult(False, p, self._close(), "contrary")
            if not fresh and t - self._last_support > q.hold_s:
                return TickResult(False, p, self._close(), "timeout")
            self._last_active = t
            return TickResult(True, max(p, self._support_p), None)
        self._pending = self._pending + [t] if fresh else []
        if len(self._pending) >= q.k_enter:
            self.active, self._start, self._ticks = True, self._pending[0], list(self._pending)
            self._pending, self._contrary = [], 0
            self._last_support, self._support_p, self._last_active = t, p, t
            return TickResult(True, p, row)
        return TickResult(False, p, row, reason)

    def _unobserved(self, t: float, row: LedgerRow | None, reason: str) -> TickResult:
        """A tick without observation: no contrary evidence; only the hold timer and the gap can end the state."""
        if self.active and t - self._last_support > self.params.hold_s:
            return TickResult(False, None, self._close(), "timeout")
        if self.active:
            self._last_active = t
            return TickResult(True, self._support_p, row)
        return TickResult(False, None, row, reason)


class Ledger:
    """Trackers per (person, action) and the immutable rows closed so far. State actions only; others pass through."""

    def __init__(self, params: LedgerParams | None = None, state_actions: tuple[str, ...] | None = None):
        cfg = load_config() if params is None or state_actions is None else None
        self.params = params or cfg.params
        self.state_actions = state_actions if state_actions is not None else cfg.state_actions
        self._trackers: dict = {}
        self.rows: list[LedgerRow] = []

    def step(self, person, action: str, t: float, p: float | None = None, reid_sim: float | None = None,
             memory_conditioned: bool = False) -> TickResult:
        if not is_state_action(action, self.state_actions):
            return TickResult(False, p, None)               # a transition action never holds
        tr = self._trackers.get((person, action))
        if tr is None:
            tr = self._trackers[(person, action)] = StateTracker(person, action, self.params)
        res = tr.step(t, p, reid_sim, memory_conditioned)
        if res.row is not None:
            self.rows.append(res.row)
        return res

    def active(self, person, action: str) -> bool:
        tr = self._trackers.get((person, action))
        return bool(tr and tr.active)

    def close_all(self) -> list[LedgerRow]:
        """End of stream: the rows of the states still held (end = their last active tick)."""
        out = [tr._close() for tr in self._trackers.values() if tr.active]
        self.rows.extend(out)
        return out
