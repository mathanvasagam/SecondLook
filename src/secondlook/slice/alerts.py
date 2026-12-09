"""T46 slice 1: watch-list alerts on replayed video. Pure logic: no model, no video, no file reading.

A source (a video or an idle file) is cut into causal windows; each watch item gets a yes/no score per window;
a rule turns the scores of one item into alert times; the alerts are scored against annotations.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field

import numpy as np

WINDOW_S = 4.0       # a window covers the last 4 s ...
STEP_S = 2.0         # ... a new one every 2 s ...
FIRST_END_S = 4.0    # ... and the first one ends at 4 s
N_FRAMES = 8
LIST_SIZE = 6        # watch-list size on Charades (annotated classes are always kept)
GRACE_S = 2.0        # an alert counts for an instance up to this long after the annotated end
REARM_NO = 2         # consecutive no windows needed before an item can alert again
RULES = {"R1": 1, "R2": 2, "R2G": 2}   # consecutive yes windows needed
GATED_RULES = {"R2G"}        # these also need the object question to be yes in one of the windows of the alert
MAX_ANNOTATED = 4            # watch list with --absent: at most this many annotated classes (seeded choice)
ABSENT_DEFAULT = 6
IDLE_OBJECTS = {"opening a door": "door", "drinking from a cup": "cup", "putting on shoes": "shoes",
                "using a laptop": "laptop", "eating": "food", "talking on a phone": "phone"}   # others: ungated
OPEN_ITEM = "any_action"     # the open idle question: asked and reported, never alerts under R2G
OBJECT_PREFIX = "obj:"       # item name of an object question in windows.jsonl
TARGETS = {"idle_false_per_hour": 1.0, "absent_false_rate": 0.05, "recall": 0.70}


# ------------------------------------------------------------------ windows

def window_ends(duration_s: float, step: float = STEP_S, first: float = FIRST_END_S) -> list[float]:
    """End times first, first+step, ... that do not pass the end of the source."""
    out, k = [], 0
    while first + k * step <= duration_s + 1e-9:
        out.append(round(first + k * step, 2))
        k += 1
    return out


def window_frame_times(end: float, n: int = N_FRAMES, span: float = WINDOW_S) -> list[float]:
    """n times evenly spaced over [end - span, end], clipped at 0. Never later than `end` (causal)."""
    if n < 2:
        return [round(float(end), 2)]
    out = [round(max(0.0, end - span + span * i / (n - 1)), 2) for i in range(n)]
    return [min(x, round(float(end), 2)) for x in out]


# ------------------------------------------------------------------ object questions

def object_prompt(obj: str) -> str:
    return f"Is there a {obj} visible in these frames? Answer yes or no."


def object_item(obj: str) -> str:
    return OBJECT_PREFIX + obj


def is_object_item(item: str) -> bool:
    return item.startswith(OBJECT_PREFIX)


# ------------------------------------------------------------------ watch lists

def build_watchlist(video: str, annotated: list[str], available: set[str], pairs: list[dict],
                    size: int = LIST_SIZE, absent: int | None = None, max_annotated: int = MAX_ANNOTATED) -> list[dict]:
    """[{"class", "kind"}]: annotated classes that have a question (kind "annotated"), then absent classes: the
    opposite of an annotated class when the pairs have one ("opposite"), then random unrelated classes ("unrelated").
    Seeded per video id, so the list is the same on every run.
    absent=None: every annotated class is kept and the list is filled up to `size` items (slice 1).
    absent=N: at most `max_annotated` annotated classes (seeded choice when there are more), then N absent items.
    Annotated classes that were not chosen are never used as absent items."""
    rng = random.Random(f"0:{video}")
    all_ann = sorted({c for c in annotated if c in available})
    ann = all_ann
    if absent is not None and len(ann) > max_annotated:
        ann = sorted(random.Random(f"1:{video}").sample(ann, max_annotated))
    out = [{"class": c, "kind": "annotated"} for c in ann]
    have = set(ann)
    target = size if absent is None else len(ann) + absent
    opp = {}
    for p in pairs:
        f, b = p["forward"]["id"], p["backward"]["id"]
        opp[f], opp[b] = b, f
    banned = set(annotated)
    for c in ann:
        o = opp.get(c)
        if len(out) >= target:
            break
        if o is not None and o in available and o not in have and o not in banned:
            out.append({"class": o, "kind": "opposite"})
            have.add(o)
    rest = sorted(available - have - banned)
    rng.shuffle(rest)
    for c in rest:
        if len(out) >= target:
            break
        out.append({"class": c, "kind": "unrelated"})
    return out


# ------------------------------------------------------------------ rules

def alert_times(scores: list[tuple[float, float, float]], need_yes: int, need_no: int = REARM_NO,
                gate: dict[float, bool] | None = None) -> list[float]:
    """scores: (end_time, yes_prob, no_prob) in time order. A window is yes when yes_prob > no_prob. The item alerts
    at the end time of the window that completes `need_yes` consecutive yes windows; after that it is silent until
    it has had `need_no` consecutive no windows.
    gate (rule R2G): {window end: object question was yes}. The alert needs the gate to be true in at least one of the
    `need_yes` windows that completed it (a missing window counts as false). A blocked alert leaves the item armed,
    so it can still alert on the next yes window."""
    out: list[float] = []
    armed, yes_run, no_run = True, 0, 0
    recent: list[float] = []
    for t, y, n in sorted(scores, key=lambda s: s[0]):
        if y > n:
            yes_run, no_run = yes_run + 1, 0
            recent = (recent + [t])[-need_yes:]
        else:
            yes_run, no_run = 0, no_run + 1
            recent = []
            if not armed and no_run >= need_no:
                armed = True
        if armed and yes_run >= need_yes:
            if gate is not None and not any(gate.get(w, False) for w in recent):
                continue
            out.append(float(t))
            armed, yes_run = False, 0
    return out


def rule_r1(scores) -> list[float]:
    return alert_times(scores, 1)


def rule_r2(scores) -> list[float]:
    return alert_times(scores, 2)


def rule_r2g(scores, gate: dict[float, bool] | None) -> list[float]:
    return alert_times(scores, 2, gate=gate)


# ------------------------------------------------------------------ answer-token probabilities

def token_masses(by_id: dict[int, float], yes_ids: list[int], no_ids: list[int]) -> tuple[float, float, int]:
    """(yes mass, no mass, number of wanted tokens missing from the returned list). A missing token gets the
    smallest returned probability (an upper bound: it was not in the list because it was smaller)."""
    floor = min(by_id.values()) if by_id else 0.0
    miss = 0

    def mass(ids):
        nonlocal miss
        total = 0.0
        for i in ids:
            if i in by_id:
                total += by_id[i]
            else:
                miss += 1
                total += floor
        return total

    return mass(yes_ids), mass(no_ids), miss


# ------------------------------------------------------------------ scoring

@dataclass
class Series:
    source: str                  # video id, or "idle:<name>"
    item: str                    # class id, or an idle question
    kind: str                    # annotated | opposite | unrelated | idle
    dur: float                   # seconds of the source that were replayed
    scores: list = field(default_factory=list)   # (end, yes, no)
    obj: str | None = None       # the object the item names; None = ungated
    gate: dict = field(default_factory=dict)     # window end -> object question was yes (only when obj is set)


def is_idle(source: str) -> bool:
    return source.startswith("idle:")


def gate_of(obj_scores: list[tuple[float, float, float]]) -> dict[float, bool]:
    return {t: y > n for t, y, n in obj_scores}


def score_source(series: list[Series], intervals: dict, rule: int, grace: float = GRACE_S,
                 gated: bool = False) -> dict:
    """Counts for ONE source. intervals: {(video, class): [(start, end)]} of annotated instances.
    An annotated (video, class) is a hit when some alert falls in [start, end + grace] of one of its intervals;
    its delay is that alert minus that start (earliest hit). An absent item is a false alert when it alerts at
    all. For idle sources every alert counts and the hours are the replayed time.
    gated=True is R2G: an item with an object (s.obj) alerts only through its gate. Items without one are not gated.
    "gated_*" counts are the false alerts of items that have an object, "ungated_*" of the others."""
    c = {"inst": 0, "hits": 0, "delays": [], "n_unrelated": 0, "fa_unrelated": 0, "n_opposite": 0, "fa_opposite": 0,
         "idle_alerts": 0, "hours": 0.0, "false_alerts": [], "idle_alerts_gated": 0, "idle_alerts_ungated": 0,
         "fa_pairs_gated": 0, "fa_pairs_ungated": 0, "idle_alerts_open": 0}
    seen_idle = False
    for s in series:
        al = alert_times(s.scores, rule, gate=s.gate if gated and s.obj else None)
        has_obj = bool(s.obj)
        if s.kind == "idle":
            if s.item == OPEN_ITEM:
                c["idle_alerts_open"] += len(al)
            if not (gated and s.item == OPEN_ITEM):
                c["idle_alerts"] += len(al)
                c["idle_alerts_gated" if has_obj else "idle_alerts_ungated"] += len(al)
                c["false_alerts"] += [(s.source, s.item, t) for t in al]
            if not seen_idle:
                c["hours"] += s.dur / 3600.0
                seen_idle = True
        elif s.kind == "annotated":
            iv = intervals.get((s.source, s.item), [])
            if not iv:
                continue
            c["inst"] += 1
            best = None
            for t in al:
                for a, b in iv:
                    if a <= t <= b + grace:
                        best = t - a if best is None else min(best, t - a)
            if best is not None:
                c["hits"] += 1
                c["delays"].append(best)
        elif s.kind in ("unrelated", "opposite"):
            c["n_" + s.kind] += 1
            if al:
                c["fa_" + s.kind] += 1
                c["fa_pairs_gated" if has_obj else "fa_pairs_ungated"] += 1
                c["false_alerts"] += [(s.source, s.item, t) for t in al]
    return c


def _sum(parts: list[dict], key: str):
    return sum(p[key] for p in parts)


def _stats(parts: list[dict]) -> dict:
    inst, absent = _sum(parts, "inst"), _sum(parts, "n_unrelated") + _sum(parts, "n_opposite")
    delays = sorted(d for p in parts for d in p["delays"])
    hours = _sum(parts, "hours")
    return {
        "recall": _sum(parts, "hits") / inst if inst else None,
        "median_delay_s": statistics.median(delays) if delays else None,
        "false_rate_unrelated": _sum(parts, "fa_unrelated") / _sum(parts, "n_unrelated")
        if _sum(parts, "n_unrelated") else None,
        "false_rate_opposite": _sum(parts, "fa_opposite") / _sum(parts, "n_opposite")
        if _sum(parts, "n_opposite") else None,
        "false_rate_absent": (_sum(parts, "fa_unrelated") + _sum(parts, "fa_opposite")) / absent if absent else None,
        "idle_false_per_hour": _sum(parts, "idle_alerts") / hours if hours > 0 else None,
    }


def _ci(vals: list[float]) -> list[float] | None:
    v = [x for x in vals if x is not None and not math.isnan(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def score_run(series: list[Series], intervals: dict, n_boot: int = 200, seed: int = 0,
              grace: float = GRACE_S) -> dict:
    """{rule: {"counts": {...}, **statistics, "ci95": {statistic: [lo, hi]}, "false_alerts": [...]}} for R1, R2, R2G.
    The bootstrap resamples whole sources (videos, idle files) with replacement; the Charades statistics resample
    the videos and the idle statistic resamples the idle files."""
    by_src: dict[str, list[Series]] = {}
    for s in series:
        by_src.setdefault(s.source, []).append(s)
    srcs = sorted(by_src)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(srcs), len(srcs)) for _ in range(n_boot)] if srcs else []
    out = {}
    for name, need in RULES.items():
        parts = {k: score_source(v, intervals, need, grace, name in GATED_RULES) for k, v in by_src.items()}
        allp = [parts[k] for k in srcs]
        res = _stats(allp)
        res["counts"] = {"instances": _sum(allp, "inst"), "hits": _sum(allp, "hits"),
                         "absent_pairs_unrelated": _sum(allp, "n_unrelated"),
                         "absent_pairs_opposite": _sum(allp, "n_opposite"),
                         "false_pairs_unrelated": _sum(allp, "fa_unrelated"),
                         "false_pairs_opposite": _sum(allp, "fa_opposite"),
                         "idle_alerts": _sum(allp, "idle_alerts"), "idle_hours": _sum(allp, "hours"),
                         "idle_alerts_open": _sum(allp, "idle_alerts_open"),
                         "idle_alerts_gated": _sum(allp, "idle_alerts_gated"),
                         "idle_alerts_ungated": _sum(allp, "idle_alerts_ungated"),
                         "false_pairs_gated": _sum(allp, "fa_pairs_gated"),
                         "false_pairs_ungated": _sum(allp, "fa_pairs_ungated"),
                         "videos": sum(not is_idle(k) for k in srcs), "idle_files": sum(is_idle(k) for k in srcs)}
        boots = []
        for d in draws:
            boots.append(_stats([allp[i] for i in d]))
        res["ci95"] = {k: _ci([b[k] for b in boots]) for k in res if k not in ("counts", "ci95")}
        res["false_alerts"] = [fa for p in allp for fa in p["false_alerts"]]
        out[name] = res
    return out


def sample_false_alerts(false_alerts: list, k: int = 20, seed: int = 0) -> list:
    fa = sorted(false_alerts)
    return random.Random(seed).sample(fa, min(k, len(fa)))


def against_targets(res: dict) -> dict:
    """The four targets for one rule's statistics: value, target, and whether it is met (None = no data)."""
    def row(val, target, ok):
        return {"value": val, "target": target, "met": None if val is None else ok(val)}
    return {
        "idle_false_per_hour": row(res["idle_false_per_hour"], f"<= {TARGETS['idle_false_per_hour']}",
                                   lambda v: v <= TARGETS["idle_false_per_hour"]),
        "absent_false_rate": row(res["false_rate_absent"], f"<= {TARGETS['absent_false_rate']}",
                                 lambda v: v <= TARGETS["absent_false_rate"]),
        "recall": row(res["recall"], f">= {TARGETS['recall']}", lambda v: v >= TARGETS["recall"]),
        "median_delay_s": {"value": res["median_delay_s"], "target": "reported", "met": None},
    }
