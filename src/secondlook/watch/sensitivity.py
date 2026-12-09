"""Per-rule sensitivity tiers and an online threshold calibrated from alert ratings (CPU only).

Tiers set the gates a rule's alert must pass:

- `balanced`: today's numbers (proposer `need_yes` from the build, confirm `min_p` of the service, joint gate 0.55 / 0.90).
- `high_recall`: one proposer yes window, confirm `min_p` 0.6. Chosen from the logged confirm-threshold sweep on PaSBench-Video
  (docs/MEASURED.md M213): at 0.6 any_hit rose from 19 / 80 to 44 / 80 risk clips at precision 0.80 (0.83 at 0.8), false positives
  on safe clips from 4 / 50 to 11 / 50.
- `high_precision`: two proposer yes windows in a row and no joint-gate bypass (the confirm score alone must reach `min_p`). No new
  threshold value is introduced, because none was measured.

`suggest_tier(text)` picks a tier from the rule text: life-safety wording -> `high_recall`, an explicit "only if sure" ->
`high_precision`, else `balanced`.

`Calibrator` is adaptive conformal inference (Gibbs and Candes 2021) on the rated alerts of one rule: the confirm threshold moves in
logit space by `eta * (err - alpha)` after each rating (err = 1 for a false alarm), and decays toward the tier default. What it
controls: the long-run share of false alarms among RATED alerts tends to `alpha` while the offset stays inside its band. It does not
observe misses, so it says nothing about recall. On a life-safety rule the offset may only go down (more alerts), never up. Mode
`shadow` (the default) records the offset and the threshold it would apply but leaves the gate as the tier sets it.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

TIER_NAMES = ("high_recall", "balanced", "high_precision")
DEFAULT_TIER = "balanced"
JOINT_PX = 0.55            # loop.py joint gate: px >= 0.55 and proposer p >= 0.90 passes without min_p
JOINT_PPROP = 0.90


@dataclass(frozen=True)
class Tier:
    name: str
    need_yes: int | None          # None: the loop's configured value
    min_p: float | None           # None: the confirm service's min_p (--confirm-tau, 0.8)
    joint: bool                   # the joint-gate bypass is allowed
    alpha: float                  # target share of false alarms among rated alerts (Calibrator)


TIERS = {
    "high_recall": Tier("high_recall", need_yes=1, min_p=0.6, joint=True, alpha=0.5),
    "balanced": Tier("balanced", need_yes=None, min_p=None, joint=True, alpha=0.2),
    "high_precision": Tier("high_precision", need_yes=2, min_p=None, joint=False, alpha=0.05),
}

LIFE_SAFETY = re.compile(
    r"\b(?:fall|falls|fell|fallen|falling|collaps\w*|faint\w*|unconscious|unresponsive|not moving|motionless|seizure|convuls\w*|"
    r"chok\w*|not breathing|stops? breathing|blood|bleed\w*|injur\w*|hurt|fire|smoke|flames?|burning|gas leak|drown\w*|"
    r"lying on the floor|on the ground|on the floor|weapon|knife|gun|fight\w*|attack\w*|intruder|break[- ]in|help|emergency|"
    r"wander\w* off|leaves? the house|out of bed|gets? out of bed|"
    # absence rules ("no one in the room for 2 hours", "P1 has not moved for 30 minutes"): watch/temporal.py ABSENCE_CUE
    r"no one|nobody|no person|no people|no motion|no movement|no activity|nothing moves|(?:has|hasn't|has not|hasnt) moved|"
    r"(?:doesn't|does not) move|not moved|(?:hasn't|has not) been seen)\b",
    re.IGNORECASE,
)
STRICT_CUE = re.compile(r"\b(?:only if (?:you are |you're )?(?:sure|certain|confident)|be strict|strictly|no false alarms?|"
                        r"high precision)\b", re.IGNORECASE)
LOOSE_CUE = re.compile(r"\b(?:even if (?:you are |you're )?(?:unsure|not sure)|any chance|err on the side of caution|"
                       r"high sensitivity|be sensitive|don't miss|do not miss|never miss)\b", re.IGNORECASE)


def is_life_safety(text: str) -> bool:
    return bool(LIFE_SAFETY.search(text or ""))


LEVELS = ("urgent", "notice")      # UI redesign section 4: Urgent repeats and escalates, Notice is pushed once


def default_level(text: str) -> str:
    """The alert level of a new rule from its words: "urgent" for life-safety wording, else "notice"."""
    return "urgent" if is_life_safety(text) else "notice"


CERTAINTY_WORDS = {"looks": "Looks like", "probably": "Probably", "possibly": "Possibly"}
LOOKS_P = 0.9      # a confirm score at or above max(LOOKS_P, min_p) reads "Looks like"


def _num(v) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) else None


def certainty(confirm: dict | None) -> dict:
    """UI redesign section 4: certainty in words from the gate an alert passed (`confirm` = the alert's {p_x, gate: {min_p, path}}):
    score >= max(0.9, min_p) "looks", >= min_p "probably"; the joint path, no confirm or no numbers "possibly" (with "please check").
    -> {"key", "words", "check"}."""
    key = "possibly"
    if isinstance(confirm, dict):
        gate = confirm.get("gate") if isinstance(confirm.get("gate"), dict) else None
        p = _num(confirm.get("p_x"))
        if p is None:
            p = _num(confirm.get("p"))
        min_p = _num(gate.get("min_p")) if gate else None
        if gate is not None and gate.get("path") != "joint" and p is not None and min_p is not None:
            if p >= max(LOOKS_P, min_p):
                key = "looks"
            elif p >= min_p:
                key = "probably"
    return {"key": key, "words": CERTAINTY_WORDS[key], "check": key == "possibly"}


def suggest_tier(text: str) -> str:
    """The tier for a rule from its words: explicit cues first, then life-safety wording."""
    t = text or ""
    if STRICT_CUE.search(t):
        return "high_precision"
    if LOOSE_CUE.search(t) or is_life_safety(t):
        return "high_recall"
    return DEFAULT_TIER


def strip_cues(text: str) -> str:
    """The instruction without the sensitivity cue words, so the planner and the proposer question do not carry them."""
    t = STRICT_CUE.sub(" ", text or "")
    t = LOOSE_CUE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s+([,.;!?])", r"\1", t).rstrip(" ,;")


def tier(name: str | None) -> Tier:
    return TIERS.get(name or DEFAULT_TIER, TIERS[DEFAULT_TIER])


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class Gates:
    """The gates one alert is checked against (what `loop._finish_entry` reads)."""
    min_p: float
    joint: bool
    joint_px: float
    joint_pprop: float
    need_yes: int
    tier: str
    offset: float = 0.0            # the calibrator's logit offset that was applied (0 in shadow mode)
    shadow_min_p: float | None = None   # what the calibrator would set (shadow mode), for the log

    def passes(self, px: float, p_prop: float) -> bool:
        return px >= self.min_p or (self.joint and px >= self.joint_px and p_prop >= self.joint_pprop)


def gates_for(tier_name: str | None, base_min_p: float, base_need_yes: int, offset: float = 0.0,
              joint_enabled: bool = True) -> Gates:
    """The gates of a tier on top of the service defaults, with a logit `offset` applied to both confirm floors."""
    t = tier(tier_name)
    mp = base_min_p if t.min_p is None else t.min_p
    jx = JOINT_PX
    if offset:
        mp = sigmoid(logit(mp) + offset)
        jx = sigmoid(logit(jx) + offset)
    return Gates(min_p=mp, joint=t.joint and joint_enabled, joint_px=jx, joint_pprop=JOINT_PPROP,
                 need_yes=base_need_yes if t.need_yes is None else t.need_yes, tier=t.name, offset=offset)


# ---------------------------------------------------------------------------------------------------------------- calibrator
CAL_MODES = ("off", "shadow", "on")
ETA = 0.08                  # logit step per rating (about 0.013 in p near 0.8)
BAND = (-1.0, 1.0)          # offset limits in logit (0.8 -> about 0.60 .. 0.92)
HALF_LIFE_S = 7 * 24 * 3600.0


@dataclass
class RuleCal:
    offset: float = 0.0
    t: float = 0.0                 # wall time of the last update
    rated: int = 0
    false: int = 0
    true: int = 0
    life_safety: bool = False
    tier: str = DEFAULT_TIER
    history: list[list] = field(default_factory=list)      # [[wall, verdict, offset_after]], newest last, at most 50


def _decayed(off: float, dt: float) -> float:
    if dt <= 0 or off == 0:
        return off
    return off * 0.5 ** (dt / HALF_LIFE_S)


class Calibrator:
    """Per-rule ACI state keyed by a stable rule id, persisted as JSON. Thread-safe."""

    def __init__(self, path: str | Path | None = None, mode: str | None = None, clock=time.time) -> None:
        mode = (mode or os.environ.get("LV_ACI", "shadow")).lower()
        self.mode = mode if mode in CAL_MODES else "shadow"
        self.path = Path(path) if path else None
        self.clock = clock
        self.lock = threading.Lock()
        self.rules: dict[str, RuleCal] = {}
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for k, v in (raw.get("rules") or {}).items():
                self.rules[k] = RuleCal(**{f: v[f] for f in RuleCal.__dataclass_fields__ if f in v})
        except (OSError, ValueError, TypeError):
            self.rules = {}

    def _save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"rules": {k: asdict(v) for k, v in self.rules.items()}}), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def offset(self, rule_id: str) -> float:
        """The current (decayed) logit offset of a rule; 0 when unknown or the mode is off."""
        if self.mode == "off":
            return 0.0
        with self.lock:
            r = self.rules.get(rule_id)
            return 0.0 if r is None else _decayed(r.offset, self.clock() - r.t)

    def gates(self, rule_id: str, tier_name: str | None, base_min_p: float, base_need_yes: int,
              joint_enabled: bool = True) -> Gates:
        """The gates to apply: in `on` mode with the offset, in `shadow` mode without it (the would-be min_p is attached)."""
        off = self.offset(rule_id)
        if self.mode == "on":
            return gates_for(tier_name, base_min_p, base_need_yes, off, joint_enabled)
        g = gates_for(tier_name, base_min_p, base_need_yes, 0.0, joint_enabled)
        if self.mode == "shadow" and off:
            g.shadow_min_p = gates_for(tier_name, base_min_p, base_need_yes, off, joint_enabled).min_p
        return g

    def rate(self, rule_id: str, verdict: str, tier_name: str | None = None, life_safety: bool = False,
             prev: str | None = None) -> RuleCal:
        """One explicit rating ("true" or "false") of an alert of the rule: the ACI step, clipped to the band; a life-safety rule's
        offset never goes above 0. `prev`: the alert's earlier verdict (a changed rating): its step and its count are taken back
        first, so one alert counts once."""
        if verdict not in ("true", "false") or prev not in (None, "true", "false"):
            raise ValueError("verdict must be 'true' or 'false'")
        now = self.clock()
        with self.lock:
            r = self.rules.setdefault(rule_id, RuleCal(t=now))
            if tier_name:
                r.tier = tier_name
            r.life_safety = r.life_safety or life_safety
            alpha = tier(r.tier).alpha
            err = 1.0 if verdict == "false" else 0.0
            off = _decayed(r.offset, now - r.t) + ETA * (err - alpha)
            if prev is not None and r.rated > 0:      # undo the earlier verdict's step and count
                off -= ETA * ((1.0 if prev == "false" else 0.0) - alpha)
                r.rated -= 1
                if prev == "false":
                    r.false = max(0, r.false - 1)
                else:
                    r.true = max(0, r.true - 1)
            hi = 0.0 if r.life_safety else BAND[1]
            r.offset = min(max(off, BAND[0]), hi)
            r.t = now
            r.rated += 1
            if err:
                r.false += 1
            else:
                r.true += 1
            r.history.append([now, verdict, round(r.offset, 4)])
            del r.history[:-50]
            self._save()
            return RuleCal(**asdict(r))

    def summary(self) -> dict:
        now = self.clock()
        with self.lock:
            return {"mode": self.mode, "rules": {k: {"offset": round(_decayed(v.offset, now - v.t), 4), "rated": v.rated,
                                                     "false": v.false, "true": v.true,
                                                     "tier": v.tier, "life_safety": v.life_safety}
                                                 for k, v in self.rules.items()}}
