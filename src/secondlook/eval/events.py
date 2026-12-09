"""T291: the one event scorer for live and offline person-rule alerts, the one re-arm function, and the statistics helpers.

Definitions (every scorer uses these; `docs/RESCORE_T291.md` compares them with the rules they replace)
- An alert has a window [t - WINDOW_S, t] (t = the window end; WINDOW_S = 4 s, the judge's 8 frames over 4 s). Its overlap is the
  seconds of that window inside the target's labelled span [start, end] (`window_overlap`).
- Person identity: where a box is logged for the alert (live runs: the tracked box of the alert's label nearest the alert time,
  within TRACE_MAX_GAP_S), the alert counts for the GT person whose box (linear between keyframes, `gt_box_at`) has IoU >= IOU_MIN
  with it, the best one when several do (AVA practice: Gu et al., CVPR 2018, frame-mAP at IoU 0.5). A logged box that matches no GT
  person counts for nobody ("unmatched": never the target). Without a logged box the alert's label decides ("label", flagged in the
  output). Offline rows are asked per GT person on the GT box, so the person is known ("gt"). The GT interpolation is the
  harness's own (`scripts/ava_person_eval.gt_box_at`), passed in.
- Per clip, every alert is exactly one of:
  - hit alert: a target alert with overlap >= OVERLAP_MIN_S (1 s, the offline rule);
  - false_target: a target alert with overlap below OVERLAP_MIN_S (no usable overlap with its span; the sub-count
    `false_target_partial` holds those with 0 < overlap < 1 s);
  - wrong_person: a non-target alert while the target acts (its window overlaps the target's span by >= OVERLAP_MIN_S);
  - false_other: a non-target alert while the target does not act.
  A clip is a hit when it has at least one hit alert. A non-target person who also does the action is still counted as an error:
  the dev / test sets label one target per clip.
- Re-arm: `pc_decide` is `WatchLoop._pc_decide` (src/secondlook/watch/loop.py) as a pure function over the same per-label state, and
  `Rearm` adds the live event layer (`_emit_alert` / `_event_seen`: a sighting inside the gap grows the ongoing event, also one
  that fires, which then gives no alert; only an after_alert re-arm can fire inside an open event). Forms: REARM_AFTER_ALERT_4S (the offline replays before T291, `modal_bac_vllm.alerts`), REARM_BATCH
  (run_watch batch runs: below the threshold for 4 s, no event layer), REARM_LIVE (lv-live: below the threshold for the 6 s event
  gap; = REARM_LIVE_BELOW_T292). T343 opt-in arms (F05 C1, not adopted under Decision 53): REARM_AFTER_ALERT_GROW (re-armed after
  every alert; a fire inside an open event grows it, as the loop does) and REARM_AFTER_ALERT_DROP (the same, but such a fire is
  dropped without growing the event; replay only). C-6 (quiet period) and
  C-15 (scene events by person) are not reproduced: they are off in every form scored here.
- Statistics: Wilson 95% interval for every rate (Brown, Cai, DasGupta 2001, Stat. Sci. 16:101); clip-level percentile bootstrap
  (seed BOOT_SEED, BOOT_N resamples of whole clips); exact two-sided sign test on discordant clips for A-vs-B on the same clips.
  With b discordant clips all one way p = 2 x 0.5^b, so on 40 clips the smallest resolvable paired difference at p < 0.05 is 6
  clips with none the other way (`min_resolvable`); every discordant clip against raises it (`resolvable_table`).

The old offline rule (`legacy_offline_counts`) is kept only so stored numbers can be reproduced before new ones are reported (T291
constraint); new scoring does not use it. The old live rule stays in `scripts/ava_person_eval.score_pair` / `in_span` for the same
reason.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

WINDOW_S = 4.0                 # judge window: 8 frames over 4 s (scripts/modal_attrib.py N_FRAMES, WINDOW_S)
OVERLAP_MIN_S = 1.0            # hit / "target acts": >= 1 s of the window inside the target's span (scripts/modal_attrib.py)
IOU_MIN = 0.5                  # box identity (AVA frame-level practice)
TRACE_MAX_GAP_S = 0.5          # a logged box counts for an alert only this close in time (scripts/ava_person_eval.py)
Z95 = 1.959963984540054        # two-sided 95% normal quantile
BOOT_N = 2000
BOOT_SEED = 291
ALPHA = 0.05
KINDS = ("hit", "false_target", "wrong_person", "false_other")
IDENTITY = ("gt", "box", "unmatched", "label")


# ------------------------------------------------------------------ geometry and GT
def window_overlap(t: float, start: float, end: float, window_s: float = WINDOW_S) -> float:
    """Seconds of [t - window_s, t] inside [start, end] (= scripts/modal_attrib.overlap_s)."""
    return max(0.0, min(t, end) - max(t - window_s, start))


def iou(a, b) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def gt_people(gt: dict) -> list:
    return sorted({p["id"] for kf in gt["keyframes"] for p in kf["persons"]}, key=str)


def box_person(box, t: float, gt: dict, gt_box_at, iou_min: float = IOU_MIN):
    """The GT person whose box at t has the highest IoU >= iou_min with `box`; None when none does. gt_box_at(gt, t, pid) -> box or
    None: the harness's GT interpolation (`scripts/ava_person_eval.gt_box_at`, linear between keyframes; passed in so there is one
    copy, which Modal images that ship scripts/ only can still import)."""
    best, best_iou = None, -1.0
    for pid in gt_people(gt):
        g = gt_box_at(gt, t, pid)
        v = iou(box, g) if g is not None else 0.0
        if v >= iou_min and v > best_iou:
            best, best_iou = pid, v
    return best


def logged_box(t: float, label: str, trace_rows: list[dict] | None, max_gap_s: float = TRACE_MAX_GAP_S):
    """The box of `label` in a run's trace nearest to t (within max_gap_s), else None."""
    rows = [r for r in (trace_rows or []) if not r.get("header") and r.get("person", "P1") == label]
    if not rows:
        return None
    r = min(rows, key=lambda r: abs(r["t"] - t))
    return r.get("box") if abs(r["t"] - t) <= max_gap_s else None


# ------------------------------------------------------------------ the definitions
def classify(is_target: bool, overlap: float, min_overlap: float = OVERLAP_MIN_S) -> str:
    """One alert -> 'hit' | 'false_target' | 'wrong_person' | 'false_other' (module docstring)."""
    acts = overlap >= min_overlap
    if is_target:
        return "hit" if acts else "false_target"
    return "wrong_person" if acts else "false_other"


def live_alert(clip: str, t: float, label: str, target_label: str | None, gt: dict, gt_box_at,
               trace_rows: list[dict] | None = None, window_s: float = WINDOW_S) -> dict:
    """A live alert (window end t, person label) as a scorer alert. Identity by the logged box when there is one (IoU >= IOU_MIN
    with a GT person's box at t, `box_person`), else by the label (`target_label` = the label that follows the target; None = no
    label follows it)."""
    tg = gt["target"]
    box = logged_box(t, label, trace_rows)
    if box is not None:
        who = box_person(box, t, gt, gt_box_at)
        how = "box" if who is not None else "unmatched"
        is_target = who == tg["person"]
    else:
        who, how = None, "label"
        is_target = label == target_label
    return {"clip": clip, "t": float(t), "label": label, "person": who, "is_target": bool(is_target),
            "overlap_s": window_overlap(t, tg["start"], tg["end"], window_s), "identity": how}


def offline_alert(row: dict) -> dict:
    """An offline alerting row (asked on one GT person's box; `overlap_s` = its window's overlap with the target's span)."""
    return {"clip": row["clip"], "t": float(row["t"]), "person": row["person"], "is_target": bool(row["is_target"]),
            "overlap_s": float(row["overlap_s"]), "identity": "gt"}


def _empty() -> dict:
    return {"alerts": 0, "hit": False, "hit_alerts": 0, "false_target": 0, "false_target_partial": 0, "wrong_person": 0,
            "false_other": 0}


def count(alerts: list[dict], clips, min_overlap: float = OVERLAP_MIN_S) -> dict:
    """Totals and per-clip counts of scorer alerts (`live_alert` / `offline_alert`) over `clips` (every clip scored, also those
    without an alert). An alert of a clip outside `clips` is an error."""
    per = {c: _empty() for c in sorted(set(clips))}
    ident = dict.fromkeys(IDENTITY, 0)
    for a in alerts:
        if a["clip"] not in per:
            raise ValueError(f"alert of clip {a['clip']!r} outside the scored clips")
        c = per[a["clip"]]
        k = classify(a["is_target"], a["overlap_s"], min_overlap)
        c["alerts"] += 1
        c["hit_alerts" if k == "hit" else k] += 1
        c["hit"] = c["hit"] or k == "hit"
        if k == "false_target" and a["overlap_s"] > 0:
            c["false_target_partial"] += 1
        ident[a.get("identity", "label")] += 1
    tot = {k: sum(c[k] for c in per.values()) for k in ("alerts", "hit_alerts", "false_target", "false_target_partial",
                                                          "wrong_person", "false_other")}
    used = [k for k, n in ident.items() if n]
    return {"clips": len(per), "hits": sum(c["hit"] for c in per.values()), **tot,
            "errors": tot["false_target"] + tot["wrong_person"] + tot["false_other"],
            "identity": ident, "identity_mode": used[0] if len(used) == 1 else ("mixed" if used else "none"),
            "label_matched": ident["label"], "per_clip": per}


# ------------------------------------------------------------------ tick positives and the matched operating point
def is_positive(row: dict, min_overlap: float = OVERLAP_MIN_S) -> bool:
    """Tick positive: the target, acting for >= min_overlap of the window (the tick AUC / TP definition)."""
    return bool(row["is_target"]) and float(row["overlap_s"]) >= min_overlap


def matched_cutoff(neg: list[float], rate: float) -> float:
    """Lowest cutoff c (alert when p_yes >= c) whose false-positive rate on `neg` is at most `rate`. Ties are never split: when the
    scores at the limit are equal the cutoff moves above them. A cutoff above every negative is the next float over the maximum
    (it can exceed 1.0: then nothing alerts)."""
    if not neg:
        return math.inf
    allowed = math.floor(rate * len(neg) + 1e-9)
    s = sorted(neg, reverse=True)
    best = math.nextafter(s[0], math.inf)
    i = 0
    while i < len(s):                  # walk the distinct values downwards; i + run = how many are >= that value
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        if j > allowed:
            break
        best, i = s[i], j
    return best


def clip_scores(rows: list[dict]) -> dict:
    """{clip: (positive scores, negative scores)} of tick rows."""
    out: dict = {}
    for r in rows:
        pos, neg = out.setdefault(r["clip"], ([], []))
        (pos if is_positive(r) else neg).append(float(r["p_yes"]))
    return out


def tp_at_matched_fp(arm: dict, ref: dict, clips: list, ref_thr: float, is_ref: bool = False) -> tuple[int, float]:
    """(TP, cutoff) of an arm at the reference's tick FP rate (reference at ref_thr), over `clips` (repeats allowed: a bootstrap
    sample). arm / ref: `clip_scores` output. The reference itself is read at ref_thr."""
    a_pos = [x for c in clips for x in arm.get(c, ([], []))[0]]
    if is_ref:
        cut = ref_thr
    else:
        r_neg = [x for c in clips for x in ref.get(c, ([], []))[1]]
        rate = sum(x >= ref_thr for x in r_neg) / len(r_neg) if r_neg else 0.0
        cut = matched_cutoff([x for c in clips for x in arm.get(c, ([], []))[1]], rate)
    return sum(x >= cut for x in a_pos), cut


# ------------------------------------------------------------------ re-arm (WatchLoop._pc_decide + the event layer)
@dataclass(frozen=True)
class RearmCfg:
    """The WatchLoop settings that decide when a person rule alerts again (names as in `WatchLoop.__init__`)."""
    rearm_s: float = 4.0
    event_gap_s: float | None = None
    rearm_mode: str = "below"
    min_alert_gap_s: float = 0.0
    # T343: a fire inside an open event: "grow" (the loop: the event grows, `event_update`, no alert) or "drop" (replay arm only:
    # neither alert nor growth; the first T343 form). Equal for "below" re-arms, which never fire inside an open event.
    in_event: str = "grow"
    c9_gap_rearm: bool = False
    c14_two_checks: bool = False
    person_check_s: float = 2.0


LIVE_EVENT_GAP_S = 6.0         # = secondlook.watch.loop.EVENT_GAP_S (tested)
REARM_AFTER_ALERT_4S = RearmCfg(rearm_s=4.0, rearm_mode="after_alert", min_alert_gap_s=4.0)
REARM_BATCH = RearmCfg(rearm_s=4.0)
# The live rule (= `WatchLoop` defaults with the live event gap). T343: neither after_alert arm passed Decision 53 against it (grow
# fails calib4 selection, drop is not confirmed on dev; tickets/T343.md, Send-back 1), so it stays the below form;
# REARM_LIVE_BELOW_T292 names it for the stored T291-T292 numbers. REARM_FORMS keeps its T291 keys and meanings (scripts report
# them); the T343 arms are listed apart in REARM_ARMS_T343.
REARM_LIVE = RearmCfg(rearm_s=4.0, event_gap_s=LIVE_EVENT_GAP_S)
REARM_LIVE_BELOW_T292 = REARM_LIVE
REARM_AFTER_ALERT_GROW = RearmCfg(rearm_s=4.0, event_gap_s=LIVE_EVENT_GAP_S, rearm_mode="after_alert")
REARM_AFTER_ALERT_DROP = RearmCfg(rearm_s=4.0, event_gap_s=LIVE_EVENT_GAP_S, rearm_mode="after_alert", in_event="drop")
REARM_FORMS = {"after_alert_4s": REARM_AFTER_ALERT_4S, "batch_below_4s": REARM_BATCH, "live_gap_6s": REARM_LIVE_BELOW_T292}
REARM_ARMS_T343 = {"after_alert_gap_6s_grow": REARM_AFTER_ALERT_GROW, "after_alert_gap_6s_drop": REARM_AFTER_ALERT_DROP}


def pc_decide(st: dict, end: float, p: float, thr: float, cfg: RearmCfg) -> bool:
    """`WatchLoop._pc_decide` on one label's state dict `st` (keys armed, below_t, last_t, hits, alert_t; start with
    {"armed": True, "below_t": None}): alert at p >= thr; once per event, re-armed after p stayed below thr for the gap."""
    gap_s = cfg.rearm_s if cfg.event_gap_s is None else cfg.event_gap_s
    last = st.get("last_t")
    st["last_t"] = end
    if cfg.c9_gap_rearm and last is not None and end - last > gap_s:
        st["armed"], st["below_t"] = True, None
    if p >= thr:
        st["below_t"] = None
        if cfg.c14_two_checks:
            near = last is not None and end - last <= 1.5 * cfg.person_check_s
            st["hits"] = st.get("hits", 0) + 1 if near else 1
            if st["hits"] < 2:
                return False
        fire = st["armed"] or cfg.rearm_mode == "after_alert"
        if fire and cfg.min_alert_gap_s > 0 and st.get("alert_t") is not None and end - st["alert_t"] < cfg.min_alert_gap_s:
            return False
        st["armed"] = False
        if fire:
            st["alert_t"] = end
        return fire
    st["hits"] = 0
    if not st["armed"]:
        if st["below_t"] is None:
            st["below_t"] = end
        if end - st["below_t"] >= gap_s:
            st["armed"], st["below_t"] = True, None
    return False


class Rearm:
    """Per-label decide state plus the live event layer of `WatchLoop` (`_event_ongoing`, `_event_seen`, `_emit_alert`)."""

    def __init__(self, thr: float, cfg: RearmCfg = REARM_LIVE):
        if cfg.rearm_mode not in ("below", "after_alert"):
            raise ValueError(f"rearm_mode {cfg.rearm_mode!r}")
        if cfg.in_event not in ("grow", "drop"):
            raise ValueError(f"in_event {cfg.in_event!r}")
        self.thr, self.cfg = thr, cfg
        self.state: dict = {}
        self.events: dict = {}

    def _ongoing(self, label, t: float) -> bool:
        ev = self.events.get(label)
        return self.cfg.event_gap_s is not None and ev is not None and t - ev["t_end"] <= self.cfg.event_gap_s

    def step(self, label, t: float, p: float) -> bool:
        """One check of `label` ending at t with score p -> True when the loop emits an alert."""
        st = self.state.setdefault(label, {"armed": True, "below_t": None})
        fire = pc_decide(st, t, p, self.thr, self.cfg)
        if p >= self.thr and self._ongoing(label, t):
            if not (fire and self.cfg.in_event == "drop"):      # T343: a fire inside an open event grows it (loop `_pc_request`)
                ev = self.events[label]
                ev["t_end"], ev["count"] = max(ev["t_end"], t), ev["count"] + 1
            return False
        if fire:
            self.events[label] = {"t_start": t, "t_end": t, "count": 1}
        return fire


def replay_rows(rows: list[dict], score_of, thr: float, cfg: RearmCfg = REARM_LIVE) -> list[dict]:
    """The alerting rows of one arm: each (clip, person) is its own rule label, walked in tick order through `Rearm`."""
    rr = Rearm(thr, cfg)
    return [r for r in sorted(rows, key=lambda r: (r["clip"], str(r["person"]), r["t"]))
            if rr.step((r["clip"], str(r["person"])), float(r["t"]), float(score_of(r)))]


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval of k successes in n trials; (None, None) for n = 0."""
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(xs: list[float], q: float) -> float:
    """q-th percentile (0-100) with linear interpolation between order statistics (numpy's default)."""
    s = sorted(xs)
    if not s:
        raise ValueError("percentile of nothing")
    h = (len(s) - 1) * q / 100.0
    lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def bootstrap(units: list, stat, n_boot: int = BOOT_N, seed: int = BOOT_SEED, level: float = 0.95) -> dict:
    """Percentile bootstrap over whole units (clips): stat(list of units, repeats allowed) -> number. Fixed seed."""
    units = list(units)
    rng = random.Random(seed)
    vals = [stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(n_boot)] if units else []
    a = (1 - level) / 2 * 100
    return {"point": stat(units), "lo": percentile(vals, a) if vals else None, "hi": percentile(vals, 100 - a) if vals else None,
            "n_boot": n_boot, "seed": seed, "units": len(units)}


def sign_test(a: int, b: int) -> float:
    """Exact two-sided sign test: a clips favour arm A, b favour arm B (ties dropped). p = P(|X - n/2| >= |a - n/2|), X ~ Bin(n, 0.5)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a: dict, b: dict) -> dict:
    """A-vs-B on the clips both scored: a / b = {clip: bool (hit)}. Discordant clips and the exact sign-test p."""
    common = sorted(set(a) & set(b))
    a_only = [c for c in common if a[c] and not b[c]]
    b_only = [c for c in common if b[c] and not a[c]]
    return {"clips": len(common), "a": sum(bool(a[c]) for c in common), "b": sum(bool(b[c]) for c in common),
            "a_only": len(a_only), "b_only": len(b_only), "discordant": len(a_only) + len(b_only),
            "p": sign_test(len(a_only), len(b_only)), "a_only_clips": a_only, "b_only_clips": b_only}


def min_resolvable(n_clips: int = 40, alpha: float = ALPHA, against: int = 0) -> int | None:
    """Smallest number of discordant clips for one arm that reaches p < alpha with `against` the other way (None if none fits)."""
    for d in range(n_clips - against + 1):
        if sign_test(d, against) < alpha:
            return d
    return None


def resolvable_table(n_clips: int = 40, alpha: float = ALPHA, max_against: int = 3) -> list[tuple[int, int | None]]:
    """[(clips against, smallest clips for needed)] for against = 0..max_against."""
    return [(k, min_resolvable(n_clips, alpha, k)) for k in range(max_against + 1)]


# ------------------------------------------------------------------ legacy rules (reproduction only)
def legacy_offline_counts(rows: list[dict], alert_rows: list[dict]) -> dict:
    """The old offline counts (`modal_bac_vllm.event_counts` before T291): hit alert = target alert at overlap >= 1 s;
    wrong-person = another person alerting at a tick where the target row acts; false = any alert at a tick where it does not."""
    clips = {r["clip"] for r in rows}
    hit_alerts = [r for r in alert_rows if is_positive(r)]
    during = {(r["clip"], round(float(r["t"]), 6)) for r in rows if is_positive(r)}
    wrong = [r for r in alert_rows if not r["is_target"] and (r["clip"], round(float(r["t"]), 6)) in during]
    false = [r for r in alert_rows if (r["clip"], round(float(r["t"]), 6)) not in during]
    return {"clips": len(clips), "hits": len({r["clip"] for r in hit_alerts}), "hit_alerts": len(hit_alerts),
            "wrong_person": len(wrong), "false": len(false)}
