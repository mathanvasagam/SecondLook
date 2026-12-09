"""T95: does a per-person alert name the right person? Runs run_watch.py --track on AVA clips (scripts/modal_ava.py).

    python-ml scripts/ava_person_eval.py logs/ava/clips --out logs/ava/eval [--confirm modal] [--limit N]
    python-ml scripts/ava_person_eval.py --synthetic logs/ava/synthetic      (black clip + GT, plumbing check only)

Per clip two runs (no confirmer unless --confirm is given):
  focus: --focus-box = the target's box at keyframe 0; instruction "0 P1: tell me when someone <phrase>"
  scene: no selection; instruction "0 tell me when someone <phrase>"
T96 pair: P1 and P2 both selected in one run (target and the focus_other person, label alternates by clip index), same
  rule for both; alert scored by its person label: right / wrong_person / false; windows with alerts for both counted.
T96 third run, focus_other: --focus-box = a non-target person labelled at every keyframe who never has the target action
  (largest mean box area; clip skipped if none); every alert is a wrong-person alert, counted in total and while the
  target is doing the action; identity = P1's box vs that person's GT box.
An alert (event type "alert", time `t` = end of its window, seconds since the run started, taken as clip seconds) is
  right         inside the target's interval +- --slack seconds
  other_person  outside it, and another labelled person has that action at a keyframe within +- --slack of the alert
  false         neither
Per clip and in total: hit (the target interval got a right alert), false alerts per minute (other_person + false per
clip minute). In focus mode also identity: P1's trace box nearest the alert time vs the target's GT box (linearly
interpolated between keyframes), IoU >= 0.5 = right; no trace row / no box = nobox.
"""
import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys

import _path  # noqa: F401
from focus_id_eval import iou, load_trace
from modal_attrib import tick_times as offline_ticks  # T290: the offline scorer's ticks (4, 6, ..., end)

try:
    from secondlook.eval import events as EV  # T291: the one scorer
except ImportError:      # a Modal image that ships scripts/ only (modal_attrib._ae imports this file for gt_box_at / choose_other)
    EV = None

HERE = pathlib.Path(__file__).resolve().parent
SLACK_S = 1.0
IOU_OK = 0.5
TRACE_MAX_GAP_S = 0.5
SAME_WINDOW_S = 0.5      # alerts of two labels closer than this count as the same window
# T290 --rule-at defaults. A "P1:" rule sent before the tracker has bound P1 is refused (T95), so the rule waits; in deterministic
# mode a rule's first check is the first grid time >= arrival + DET_SETTLE_S (1.5 s), so 3.0 gave 6 s and the offline 4 s tick
# was never asked (review E1). 2.0 gives 4 s for any arrival above 0.5 and up to 2.5 s media; P1 / P2 are bound on the first tracker
# frame (SAM seeds at once, focus.py `_resolve_pending`), and a clip where they are not is caught (plan_error, missing ticks).
DET_RULE_AT_S = 2.0
WALL_RULE_AT_S = 3.0      # --no-deterministic: as before T290


# ------------------------------------------------------------------ pure scoring (tested)

def gt_box_at(gt: dict, t: float, pid=None) -> list[float] | None:
    """Person `pid`'s (default: the target's) GT box at clip time t: linear between the two keyframes around t, held
    outside; None if absent. T291: also the GT interpolation of the one scorer (passed to `events.live_alert`)."""
    pid = gt["target"]["person"] if pid is None else pid
    pts = []
    for kf in gt["keyframes"]:
        for p in kf["persons"]:
            if p["id"] == pid:
                pts.append((kf["t"], p["box"]))
    if not pts:
        return None
    pts.sort(key=lambda x: x[0])
    if t <= pts[0][0]:
        return list(pts[0][1])
    for (t0, b0), (t1, b1) in itertools.pairwise(pts):
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return [a + f * (b - a) for a, b in zip(b0, b1)]
    return list(pts[-1][1])


def in_span(t: float, tg: dict, slack: float = SLACK_S, lead: float = 0.0) -> bool:
    """Is `t` inside the target's interval +- slack? T175 `lead` (default 0 = as before): extra label-timing tolerance BEFORE the
    interval start (the AVA labels mark the start of an action late), so the span opens at start - slack - lead. One rule for every
    arm (focus, scene, focus_other, pair). T291: the rule before T291, kept so stored numbers reproduce; the T291 counts of
    `secondlook.eval.events` are in each result's "t291"."""
    return tg["start"] - slack - lead <= t <= tg["end"] + slack


def t291_counts(alerts: list[tuple[float, str]], gt: dict, target_label: str | None, trace_rows: list[dict] | None) -> dict:
    """T291 counts of one clip's labelled alerts (`events.live_alert` / `events.count`): window [t - 4, t] overlap >= 1 s with the
    target's span; person by the logged box (IoU >= 0.5 with a GT box), else by label (`label_matched`). None where the scorer
    cannot be imported (a scripts-only Modal image)."""
    if EV is None:
        return None
    al = [EV.live_alert("clip", t, lab, target_label, gt, gt_box_at, trace_rows) for t, lab in alerts]
    c = EV.count(al, ["clip"])
    c.pop("per_clip")
    return c


T291_KEYS = ("hits", "alerts", "hit_alerts", "false_target", "false_target_partial", "wrong_person", "false_other", "label_matched")


def t291_totals(per_clip: list[dict]) -> dict | None:
    """Sums of the "t291" counts over the clips that ran, with the Wilson 95% interval of the hit rate; None without any."""
    cs = [c["t291"] for c in per_clip if not c.get("failed") and not c.get("skipped") and c.get("t291")]
    if not cs or EV is None:
        return None
    out = {k: sum(c[k] for c in cs) for k in T291_KEYS}
    out["clips"] = len(cs)
    out["hits_ci95"] = EV.wilson(out["hits"], len(cs))
    return out


def classify_alert(t: float, gt: dict, slack: float = SLACK_S, lead: float = 0.0) -> str:
    tg = gt["target"]
    if in_span(t, tg, slack, lead):
        return "right"
    for kf in gt["keyframes"]:
        if abs(kf["t"] - t) <= 0.5 + slack and any(
                p["id"] != tg["person"] and tg["action"] in p["actions"] for p in kf["persons"]):
            return "other_person"
    return "false"


def identity_at(t: float, trace_rows: list[dict], gt: dict, person: str = "P1", gt_person=None) -> str:
    """'right' | 'wrong' | 'nobox' for P1's box nearest in time to t against the GT box of gt_person (default: the target)."""
    rows = [r for r in trace_rows if not r.get("header") and r.get("person", "P1") == person]
    if not rows:
        return "nobox"
    r = min(rows, key=lambda r: abs(r["t"] - t))
    gb = gt_box_at(gt, t, gt_person)
    if abs(r["t"] - t) > TRACE_MAX_GAP_S or r.get("box") is None or gb is None:
        return "nobox"
    return "right" if iou(r["box"], gb) >= IOU_OK else "wrong"


def choose_other(gt: dict):
    """A non-target person labelled at every keyframe who never has the target action; largest mean box area. None if none."""
    tg = gt["target"]
    kfs = gt["keyframes"]
    best, best_area = None, -1.0
    ids = {p["id"] for kf in kfs for p in kf["persons"]} - {tg["person"]}
    for pid in sorted(ids, key=str):
        ps = [next((p for p in kf["persons"] if p["id"] == pid), None) for kf in kfs]
        if not kfs or any(p is None or tg["action"] in p["actions"] for p in ps):
            continue
        area = sum((p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]) for p in ps) / len(ps)
        if area > best_area:
            best, best_area = pid, area
    return best


def score_other(alert_ts: list[float], gt: dict, other, trace_rows: list[dict], slack: float = SLACK_S, lead: float = 0.0) -> dict:
    """focus_other: every alert is a wrong-person alert. during_target = alert inside the target's interval +- slack;
    identity = P1's box at alert time vs the chosen other person's GT box (right = P1 is that person)."""
    tg = gt["target"]
    ids = [identity_at(t, trace_rows, gt, gt_person=other) for t in alert_ts]
    return {"person": other, "alerts": len(alert_ts), "any_alert": bool(alert_ts), "minutes": gt["duration"] / 60.0,
            "during_target": sum(in_span(t, tg, slack, lead) for t in alert_ts),
            "identity": {k: ids.count(k) for k in ("right", "wrong", "nobox")},
            "t291": t291_counts([(t, "P1") for t in alert_ts], gt, None, trace_rows)}


def other_totals(per_clip: list[dict]) -> dict:
    ran = [c for c in per_clip if not c.get("failed") and not c.get("skipped")]
    ids = [c["identity"] for c in ran]
    return {"clips": len(per_clip), "skipped": sum(bool(c.get("skipped")) for c in per_clip),
            "failed": sum(bool(c.get("failed")) for c in per_clip), "ran": len(ran),
            "clips_with_alert": sum(c["any_alert"] for c in ran), "alerts": sum(c["alerts"] for c in ran),
            "during_target": sum(c["during_target"] for c in ran),
            "identity": {k: sum(i[k] for i in ids) for k in ("right", "wrong", "nobox")}, "t291": t291_totals(per_clip)}


def score_pair(alerts: list[tuple[float, str]], gt: dict, target_label: str, other_label: str, other,
               trace_rows: list[dict], slack: float = SLACK_S, same_window_s: float = SAME_WINDOW_S, lead: float = 0.0) -> dict:
    """pair: both people selected in one run. alerts = [(t, "P1"|"P2")]. right = target's label inside its interval +- slack;
    wrong_person = the other label (during_target = also inside that interval); false = target's label outside it.
    both_windows = alerts of the target label that have an alert of the other label within same_window_s (one count per
    target-label alert). identity: each label's box at alert time vs the GT box of the person it should follow."""
    tg = gt["target"]

    def inside(t: float) -> bool:
        return in_span(t, tg, slack, lead)

    mine = [t for t, lab in alerts if lab == target_label]
    theirs = [t for t, lab in alerts if lab == other_label]
    right = sum(inside(t) for t in mine)
    ids = [identity_at(t, trace_rows, gt, person=lab, gt_person=tg["person"] if lab == target_label else other)
           for t, lab in alerts if lab in (target_label, other_label)]
    return {"target_label": target_label, "person": other, "alerts": len(mine) + len(theirs), "right": right,
            "false": len(mine) - right, "wrong_person": len(theirs), "wrong_during_target": sum(inside(t) for t in theirs),
            "hit": right > 0, "any_wrong": bool(theirs), "minutes": gt["duration"] / 60.0,
            "both_windows": sum(any(abs(t - u) <= same_window_s for u in theirs) for t in mine),
            "identity": {k: ids.count(k) for k in ("right", "wrong", "nobox")},
            "t291": t291_counts([(t, lab) for t, lab in alerts if lab in (target_label, other_label)], gt, target_label, trace_rows)}


def pair_totals(per_clip: list[dict]) -> dict:
    ran = [c for c in per_clip if not c.get("failed") and not c.get("skipped")]
    ids = [c["identity"] for c in ran]
    return {"clips": len(per_clip), "skipped": sum(bool(c.get("skipped")) for c in per_clip),
            "failed": sum(bool(c.get("failed")) for c in per_clip), "ran": len(ran),
            "hits": sum(c["hit"] for c in ran), "hit_rate": sum(c["hit"] for c in ran) / len(ran) if ran else None,
            "right": sum(c["right"] for c in ran), "false": sum(c["false"] for c in ran),
            "wrong_person": sum(c["wrong_person"] for c in ran),
            "wrong_during_target": sum(c["wrong_during_target"] for c in ran),
            "clips_with_wrong": sum(c["any_wrong"] for c in ran), "both_windows": sum(c["both_windows"] for c in ran),
            "clips_with_both_windows": sum(c["both_windows"] > 0 for c in ran),
            "identity": {k: sum(i[k] for i in ids) for k in ("right", "wrong", "nobox")}, "t291": t291_totals(per_clip)}


def score_clip(alert_ts: list[float], gt: dict, trace_rows: list[dict] | None = None, slack: float = SLACK_S, lead: float = 0.0) -> dict:
    kinds = [classify_alert(t, gt, slack, lead) for t in alert_ts]
    n = {k: kinds.count(k) for k in ("right", "other_person", "false")}
    res = {"alerts": len(alert_ts), **n, "hit": n["right"] > 0, "minutes": gt["duration"] / 60.0,
           "false_per_min": (n["other_person"] + n["false"]) / (gt["duration"] / 60.0)}
    if trace_rows is not None:
        ids = [identity_at(t, trace_rows, gt) for t in alert_ts]
        res["identity"] = {k: ids.count(k) for k in ("right", "wrong", "nobox")}
        res["identity_right_alerts"] = sum(1 for k, i in zip(kinds, ids) if k == "right" and i == "right")
    return res


def totals(per_clip: list[dict]) -> dict:
    ok = [c for c in per_clip if not c.get("failed") and not c.get("skipped")]      # T252: scene_other skips a clip with no other person
    mins = sum(c["minutes"] for c in ok)
    out = {"clips": len(per_clip), "failed": sum(bool(c.get("failed")) for c in per_clip), "skipped": sum(bool(c.get("skipped")) for c in per_clip), "hits": sum(c["hit"] for c in ok),
           "hit_rate": sum(c["hit"] for c in ok) / len(ok) if ok else None,
           "alerts": sum(c["alerts"] for c in ok), "right": sum(c["right"] for c in ok),
           "other_person": sum(c["other_person"] for c in ok), "false": sum(c["false"] for c in ok),
           "false_per_min": (sum(c["other_person"] + c["false"] for c in ok) / mins) if mins else None}
    ids = [c["identity"] for c in ok if "identity" in c]
    if ids:
        out["identity"] = {k: sum(i[k] for i in ids) for k in ("right", "wrong", "nobox")}
        known = out["identity"]["right"] + out["identity"]["wrong"]
        out["identity_rate"] = out["identity"]["right"] / known if known else None
    return out


# ------------------------------------------------------------------ running

def read_alerts(events: pathlib.Path) -> list[float]:
    if not events.exists():
        return []
    evs = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()]
    return sorted(float(e["t"]) for e in evs if e.get("type") == "alert")


def read_labelled_alerts(events: pathlib.Path) -> list[tuple[float, str]]:
    if not events.exists():
        return []
    evs = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()]
    return sorted((float(e["t"]), e.get("person") or "P1") for e in evs if e.get("type") == "alert")


def read_attrib(events: pathlib.Path) -> dict:
    """T104: what `--attrib bac` did in one run: alerts, alerts with a BAC answer (`attrib_p`), `attrib_veto` events, whether
    `attrib_fallback` was logged, and the server seconds (`attrib_s`) of every call that was answered."""
    evs = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()] if events.exists() else []
    al = [e for e in evs if e.get("type") == "alert"]
    vt = [e for e in evs if e.get("type") == "attrib_veto"]
    secs = [float(e["attrib_s"]) for e in al + vt if e.get("attrib_s")]
    fb = [e for e in evs if e.get("type") == "attrib_fallback"]
    return {"alerts": len(al), "bac_alerts": sum("attrib_p" in e for e in al), "vetoes": len(vt),
            "fallback": bool(fb), "secs": secs,
            "fallback_by_reason": _count(e.get("kind") or e.get("reason") or "unknown" for e in fb),     # T108
            "veto_by_reason": _count(e.get("reason") or "unknown" for e in vt)}


def read_person_checks(events: pathlib.Path) -> tuple[list[dict], int]:
    """T109: the `person_check` events of one run and the number of `person_check_skipped` events."""
    evs = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()] if events.exists() else []
    return ([e for e in evs if e.get("type") == "person_check"],
            sum(e.get("type") == "person_check_skipped" for e in evs))


GROUND_GATE_ENV = "LV_GROUND_GATE"     # T301: the gate arm of the watch loop (src/secondlook/watch/ground.py reads it)


def read_grounds(events: pathlib.Path) -> tuple[list[dict], int]:
    """T301: the `ground` events (one per fired alert that asked the proposer for the box) and the number of `ground_veto` events."""
    evs = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()] if events.exists() else []
    return [e for e in evs if e.get("type") == "ground"], sum(e.get("type") == "ground_veto" for e in evs)


def _gt_scale(box: list[float], size, gt: dict) -> list[float]:
    """A box in the tracker frame's pixels ([w, h] = `size`) -> the GT's pixels (gt width / height); unchanged when either is unknown."""
    if not size or not gt.get("width") or not gt.get("height"):
        return list(box)
    kx, ky = float(gt["width"]) / float(size[0]), float(gt["height"]) / float(size[1])
    return [box[0] * kx, box[1] * ky, box[2] * kx, box[3] * ky]


def ground_score(grounds: list[dict], vetoes: int, gt: dict, rule_of=None, thr: float = IOU_OK) -> dict:
    """T301: of the fired windows (every `ground` event, whatever its answer: an error or an empty answer counts as no match), how many
    grounded boxes (`who_box`, the one the alert carries) match the target's GT box at the event time at IoU >= thr. `rule_of(scope)` ->
    "target" / "other" splits the count by the rule that fired (pair mode). Also the answers by status and the call seconds."""
    out = {"n": 0, "match": 0, "vetoes": vetoes, "by_status": {}, "secs": [], "by_rule": {}}
    for e in grounds:
        gtb = gt_box_at(gt, float(e["t"]))
        wb = e.get("who_box")
        ok = bool(wb is not None and gtb is not None and iou(_gt_scale(wb, e.get("size"), gt), gtb) >= thr)
        out["n"] += 1
        out["match"] += ok
        out["by_status"][e.get("status") or "?"] = out["by_status"].get(e.get("status") or "?", 0) + 1
        if e.get("frames"):
            out["secs"].append(float(e.get("ground_s") or 0.0))
        if rule_of is not None:
            k, n = out["by_rule"].get(rule_of(e.get("scope")), (0, 0))
            out["by_rule"][rule_of(e.get("scope"))] = (k + ok, n + 1)
    out["by_rule"] = {r: list(v) for r, v in sorted(out["by_rule"].items())}
    return out


def ground_totals(per_clip: list[dict]) -> dict | None:
    """T301: over the clips with `ground` events: fired windows, matches, the Wilson 95% interval of the share, the per-clip shares,
    the answers by status, gate vetoes and the call seconds p50 / p95 (the added latency per fired window)."""
    rs = [c["ground"] for c in per_clip if c.get("ground") and c["ground"]["n"]]
    if not rs:
        return None
    n, k = sum(r["n"] for r in rs), sum(r["match"] for r in rs)
    secs = sorted(x for r in rs for x in r["secs"])
    status: dict = {}
    for r in rs:
        for st, v in r["by_status"].items():
            status[st] = status.get(st, 0) + v
    by_rule: dict = {}
    for r in rs:
        for rule, (kk, nn) in r.get("by_rule", {}).items():
            a, b = by_rule.get(rule, (0, 0))
            by_rule[rule] = (a + kk, b + nn)

    def pick(q: float) -> float | None:
        return secs[min(len(secs) - 1, int(q * len(secs)))] if secs else None
    lo, hi = EV.wilson(k, n) if EV is not None else (None, None)
    return {"clips": len(rs), "fired": n, "match": k, "share": k / n, "wilson95": [lo, hi], "by_status": dict(sorted(status.items())),
            "by_rule": {r: list(v) for r, v in sorted(by_rule.items())}, "vetoes": sum(r["vetoes"] for r in rs),
            "clips_share_ge_half": sum(r["match"] >= 0.5 * r["n"] for r in rs),
            "ground_s_p50": pick(0.5), "ground_s_p95": pick(0.95), "calls": len(secs)}


def ground_lines(mode: str, g: dict | None) -> list[str]:
    if not g:
        return []
    lo, hi = g["wilson95"]
    ci = "-" if lo is None else f"{lo:.2f}-{hi:.2f}"
    p50 = "-" if g["ground_s_p50"] is None else f"{g['ground_s_p50']:.3f}"
    p95 = "-" if g["ground_s_p95"] is None else f"{g['ground_s_p95']:.3f}"
    rules = ", ".join(f"{r} {k}/{n}" for r, (k, n) in g["by_rule"].items())
    return [f"## Grounding ({mode}, T301): grounding-match share (who_box vs the target's GT box, IoU >= {IOU_OK}) {g['match']}/"
            f"{g['fired']} fired windows = {g['share']:.2f} (Wilson 95% {ci}) over {g['clips']} clips; clips with share >= 0.5 "
            f"{g['clips_share_ge_half']}/{g['clips']}" + (f"; by rule {rules}" if rules else "") + f"; answers {g['by_status']}; "
            f"ground_veto {g['vetoes']}; ground_s p50 {p50} p95 {p95} over {g['calls']} calls", ""]


def person_check_totals(per_clip: list[dict]) -> dict | None:
    """T109: over the clips that ran with `--person-check periodic`: events, skipped ticks, p50 / p95 of `attrib_s`."""
    rs = [c["person_check"] for c in per_clip if c.get("person_check")]
    if not rs:
        return None
    secs = sorted(x for r in rs for x in r["secs"])

    def pick(q: float) -> float | None:
        return secs[min(len(secs) - 1, int(q * len(secs)))] if secs else None
    return {"clips": len(rs), "person_check": sum(r["n"] for r in rs), "person_check_skipped": sum(r["skipped"] for r in rs),
            "attrib_s_p50": pick(0.5), "attrib_s_p95": pick(0.95)}


def asked_ticks(checks: list[dict], labels: dict) -> dict[str, list[float]]:
    """T290: the grid times (`t` of the `person_check` events; media seconds in deterministic mode) asked per selected label.
    `labels` = {label: GT person id}; a label never asked has []; other labels are left out; one entry per time."""
    out: dict[str, set] = {lab: set() for lab in labels}
    for e in checks:
        if e.get("person") in out:
            out[e["person"]].add(round(float(e["t"]), 6))
    return {lab: sorted(ts) for lab, ts in out.items()}


def tick_invariant(asked: dict[str, list[float]], offline: list[float]) -> dict:
    """T290 (review Q6): the (label, tick) pairs the offline scorer asks (every person at every tick of `offline`) that the run
    did not ask (`missing`) and the ones it asked beyond them (`extra`), as sorted [label, t] lists."""
    want = {(lab, round(t, 6)) for lab in asked for t in offline}
    got = {(lab, round(t, 6)) for lab, ts in asked.items() for t in ts}
    return {"missing": [list(x) for x in sorted(want - got)], "extra": [list(x) for x in sorted(got - want)]}


def tick_totals(per_clip: list[dict]) -> dict | None:
    """T290: over the clips with an asked-tick record: offline (person, tick) pairs, missing and extra pairs, clips missing any."""
    rs = [c["ticks"] for c in per_clip if c.get("ticks")]
    if not rs:
        return None
    return {"clips": len(rs), "pairs": sum(len(r["offline"]) * len(r["asked"]) for r in rs),
            "missing": sum(len(r["missing"]) for r in rs), "extra": sum(len(r["extra"]) for r in rs),
            "clips_missing": sum(bool(r["missing"]) for r in rs)}


def tick_lines(mode: str, tt: dict | None) -> list[str]:
    """T290: the summary line of the asked-tick invariant, and a WARNING line when a (person, tick) pair was not asked."""
    if not tt:
        return []
    lines = [(f"## Asked ticks ({mode}): {tt['clips']} clips, offline (person, tick) pairs {tt['pairs']}, missing {tt['missing']} "
              f"(in {tt['clips_missing']} clips), extra {tt['extra']}")]
    if tt["missing"]:
        lines.append(f"WARNING: {tt['missing']} (person, tick) pairs the offline scorer asks were not asked in {mode} "
                     f"({tt['clips_missing']} clips; per clip: report.json `ticks`); live and offline are not comparable on them")
    return lines


def rule_at(a) -> float:
    """T290: the clip second the person rules are sent at: --rule-at when given, else DET_RULE_AT_S (deterministic) or
    WALL_RULE_AT_S (wall clock, as before)."""
    if a.rule_at is not None:
        return a.rule_at
    return DET_RULE_AT_S if a.deterministic else WALL_RULE_AT_S


def _count(keys) -> dict:
    out: dict = {}
    for k in keys:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def attrib_totals(per_clip: list[dict]) -> dict | None:
    """T104: over the clips that ran with `--attrib bac`: share of alerts that went through BAC (of alerts + vetoes, i.e. of the
    alerts that reached the attribution step or passed it) and p50 / p95 of `attrib_s`."""
    rs = [c["attrib"] for c in per_clip if c.get("attrib")]
    if not rs:
        return None
    secs = sorted(x for r in rs for x in r["secs"])

    def pick(q: float) -> float | None:
        return secs[min(len(secs) - 1, int(q * len(secs)))] if secs else None
    alerts, bac, vetoes = (sum(r[k] for r in rs) for k in ("alerts", "bac_alerts", "vetoes"))
    fb_by, vt_by = {}, {}
    for r in rs:       # T108: counts by reason over the runs (reports from before T108 have none)
        for tot, key in ((fb_by, "fallback_by_reason"), (vt_by, "veto_by_reason")):
            for k, n in r.get(key, {}).items():
                tot[k] = tot.get(k, 0) + n
    return {"clips": len(rs), "alerts": alerts, "bac_alerts": bac, "vetoes": vetoes,
            "fallback_by_reason": dict(sorted(fb_by.items())), "veto_by_reason": dict(sorted(vt_by.items())),
            "share_through_bac": (bac + vetoes) / (alerts + vetoes) if alerts + vetoes else None,
            "clips_with_fallback": sum(r["fallback"] for r in rs), "attrib_s_p50": pick(0.5), "attrib_s_p95": pick(0.95),
            "calls": len(secs)}


def target_phrase(gt: dict, phrase_map_path: str | None = None) -> str:
    """T119: the clip's own target.phrase, or with a phrase map file the mapped phrase of target.action (the AVA label name)."""
    if not phrase_map_path:
        return gt["target"]["phrase"]
    from modal_ava import phrase_for
    return phrase_for(gt["target"]["action"], json.loads(pathlib.Path(phrase_map_path).read_text()))


def asd_times(stem: str, gt: dict, a, pid) -> list[float]:
    """T183: alert times from the speaking half of the "talk to" rule for GT person `pid` of the clip (scores of
    modal_asd.py eval_main in a.asd/<stem>.asd.json; a.asd_s is the speaking threshold). [] with --asd off, for a clip
    whose target action is not "talk to", or when no scores file exists for the clip."""
    if not getattr(a, "asd", None) or not gt["target"]["action"].lower().startswith("talk to"):
        return []
    f = pathlib.Path(a.asd) / f"{stem}.asd.json"
    if not f.exists():
        return []
    from secondlook.watch.asd import asd_alert_times
    d = json.loads(f.read_text())
    if str(pid) not in d["scores"]:
        return []
    return asd_alert_times(d["ticks"], d["scores"][str(pid)], d["n_present"], a.asd_s, a.asd_k, a.rearm_s)


def merge_labelled(al: list[tuple[float, str]], extra: dict[str, list[float]], rearm_s: float) -> list[tuple[float, str]]:
    """T183: labelled alerts plus extra alert times per label (an extra within rearm_s of a kept alert of that label is dropped)."""
    from secondlook.watch.asd import merge_alerts
    out = []
    for lab in sorted({lab for _, lab in al} | set(extra)):
        out += [(t, lab) for t in merge_alerts([t for t, lb in al if lb == lab], extra.get(lab, []), rearm_s)]
    return sorted(out)


def run_env(a) -> dict:
    """T172: the environment of run_watch.py. --deterministic sets SECONDLOOK_DETERMINISTIC=1 (the watch loop reads it: the
    periodic person checks follow media time and none is skipped); --no-deterministic removes it (wall-clock scheduling)."""
    from secondlook.watch.loop import DET_ENV, SMOOTH_ENV
    env = {k: v for k, v in os.environ.items() if k not in (DET_ENV, SMOOTH_ENV)}
    if getattr(a, "deterministic", False):
        env[DET_ENV] = "1"
    if getattr(a, "pc_smooth", 1) > 1:      # T175: K instants per periodic check, the mean decides (the watch loop reads SMOOTH_ENV)
        env[SMOOTH_ENV] = str(a.pc_smooth)
    if getattr(a, "ground_gate", False):    # T301: the gate arm (otherwise the environment's value, default off)
        env[GROUND_GATE_ENV] = "1"
    return env


def event_gap_args(a) -> list[str]:
    """T343 (F05 C1, requirement 6): run_watch.py --event-gap-s, the live server's event gap (loop.EVENT_GAP_S = 6 s unless
    --event-gap-s says otherwise), so a batch run uses the live re-arm and not the rearm_s fallback."""
    gap = getattr(a, "event_gap_s", None)
    if gap is None:
        from secondlook.watch.loop import EVENT_GAP_S
        gap = EVENT_GAP_S
    return ["--event-gap-s", f"{float(gap):g}"]


def run_mode(mode: str, mp4: pathlib.Path, gt: dict, out: pathlib.Path, a, idx: int = 0) -> dict:
    stem = mp4.stem
    other = None
    target_label = other_label = None
    if mode in ("focus_other", "pair", "scene_other"):      # T252 (C-2): scene_other = a scene rule while the non-target is selected
        other = choose_other(gt)
        if other is None:
            return {"skipped": "no non-target person labelled at every keyframe without the target action"}
    instr = out / f"{stem}.{mode}.instr.txt"
    phrase = f"tell me when someone {target_phrase(gt, getattr(a, 'phrase_map', None))}"
    # a "P1:" rule sent before the tracker has bound P1 is rejected (seen on the synthetic clip), so focus waits --rule-at s
    if mode == "pair":      # the target's label alternates by clip index so the label is not a cue
        target_label, other_label = ("P1", "P2") if idx % 2 == 0 else ("P2", "P1")
        instr.write_text("".join(f"{rule_at(a):g} {lab}: {phrase}\n" for lab in ("P1", "P2")))
    else:
        instr.write_text(f"{rule_at(a):g} P1: {phrase}\n" if mode not in ("scene", "scene_other") else f"0 {phrase}\n")
    ev = out / f"{stem}.{mode}.events.jsonl"
    ev.unlink(missing_ok=True)
    trace = out / f"{stem}.{mode}.trace.jsonl"
    cmd = [sys.executable, str(HERE / "run_watch.py"), "--source", str(mp4), "--instructions", str(instr), "--events", str(ev),
           "--no-web", "--track", "--max-seconds", str(gt["duration"] + a.tail_s), "--confirm", a.confirm]
    if mode != "scene":
        whos = ([gt["target"]["person"] if target_label == lab else other for lab in ("P1", "P2")] if mode == "pair"
                else [gt["target"]["person"] if other is None else other])
        for who in whos:
            b = next(p["box"] for p in gt["keyframes"][0]["persons"] if p["id"] == who)
            cmd += ["--focus-box", ",".join(f"{v:.1f}" for v in b)]
        cmd += ["--focus-trace", str(trace), "--track-rate", str(a.track_rate)]
    if mode in ("pair", "focus_other", "scene_other") and a.attrib != "outline":
        cmd += ["--attrib", a.attrib]
        if a.attrib == "bac":
            cmd += ["--attrib-thr", str(a.attrib_thr), "--attrib-on-error", a.attrib_on_error]
            if a.person_check != "alert":
                cmd += ["--person-check", a.person_check, "--person-check-s", str(a.person_check_s), "--rearm-s", str(a.rearm_s),
                        "--person-shadow", a.person_shadow]
    cmd += event_gap_args(a)
    cmd += a.extra
    log = out / f"{stem}.{mode}.log"
    try:
        with open(log, "w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False, timeout=a.timeout_s, env=run_env(a))
    except subprocess.TimeoutExpired:
        return {"failed": f"timeout {a.timeout_s} s", "log": str(log)}
    if not pathlib.Path(str(ev) + ".windows.json").exists():       # run_watch.py died (e.g. no tracker box for --focus-box)
        return {"failed": "run_watch.py wrote no windows file", "log": str(log)}
    if mode != "scene" and "focus-box: {}" in log.read_text():
        return {"failed": "no tracker box for --focus-box (P1 not bound)", "log": str(log)}
    if mode == "pair" and "'P2'" not in next((ln for ln in log.read_text().splitlines() if ln.startswith("focus-box:")), ""):
        return {"failed": "P2 not bound", "log": str(log)}
    rows = load_trace(trace.read_text()) if mode != "scene" and trace.exists() else ([] if mode != "scene" else None)
    bac = {"attrib": read_attrib(ev)} if a.attrib == "bac" and mode in ("pair", "focus_other") else {}
    if a.person_check == "periodic" and a.attrib == "bac" and mode in ("pair", "focus_other"):
        checks, skipped = read_person_checks(ev)
        bac["person_check"] = {"n": len(checks), "skipped": skipped, "secs": [float(e["attrib_s"]) for e in checks]}
        # T290 (Q6): the grid times asked per selected person against the offline tick set of the clip
        labels = ({target_label: gt["target"]["person"], other_label: other} if mode == "pair" else {"P1": other})
        asked, offline = asked_ticks(checks, labels), offline_ticks(float(gt["duration"]))
        bac["ticks"] = {"offline": offline, "asked": asked, "person_of": {k: str(v) for k, v in labels.items()},
                        **tick_invariant(asked, offline)}
        with open(out / "person_checks.jsonl", "a") as f:
            for e in checks:
                lab = ("target" if e["person"] == target_label else "other") if mode == "pair" else "other"
                f.write(json.dumps({"clip": stem, "mode": mode, "label": lab, **e}) + "\n")
    grounds, g_vetoes = read_grounds(ev)       # T301: who did it, per fired window
    if grounds:
        rule_of = (lambda sc: "target" if sc == target_label else "other" if sc == other_label else "scene") if mode == "pair" else None
        bac["ground"] = ground_score(grounds, g_vetoes, gt, rule_of)
    if mode == "pair":
        al = read_labelled_alerts(ev)
        extra = {target_label: asd_times(stem, gt, a, gt["target"]["person"]), other_label: asd_times(stem, gt, a, other)}
        al = merge_labelled(al, extra, a.rearm_s) if any(extra.values()) else al
        return {**score_pair(al, gt, target_label, other_label, other, rows, a.slack, lead=a.label_lead_s), "log": str(log),
                "alert_times": [[t, lab] for t, lab in al], **bac}
    if mode == "focus_other":
        from secondlook.watch.asd import merge_alerts
        al = merge_alerts(read_alerts(ev), asd_times(stem, gt, a, other), a.rearm_s)
        return {**score_other(al, gt, other, rows, a.slack, a.label_lead_s), "log": str(log), "alert_times": al, **bac}
    return {**score_clip(read_alerts(ev), gt, rows, a.slack, a.label_lead_s), "log": str(log), "alert_times": read_alerts(ev),
            **({"ground": bac["ground"]} if "ground" in bac else {})}


def cell(c: dict) -> tuple[str, str]:
    return ("FAILED", "-") if c.get("failed") else (str(c["hit"]), f"{c['right']}/{c['other_person']}/{c['false']}")


def other_cell(c: dict | None) -> tuple[str, str]:
    if c is None:
        return "-", "-"
    if c.get("failed"):
        return "FAILED", "-"
    if c.get("skipped"):
        return "skipped", "-"
    i = c["identity"]
    return f"{c['alerts']} ({c['during_target']})", f"{i['right']}/{i['wrong']}/{i['nobox']}"


def hits_str(rs: list[dict], mode: str) -> str:
    ok = [r[mode] for r in rs if mode in r and "hit" in r[mode]]
    return f"{sum(c['hit'] for c in ok)}/{len(ok)}" if ok else "-"


def t291_line(t: dict | None) -> list[str]:
    """The T291 counts of a mode's totals as one report line ([] when the totals have none)."""
    if not t:
        return []
    lo, hi = t["hits_ci95"]
    ci = "-" if lo is None else f"{lo:.2f}-{hi:.2f}"
    return [(f"T291 scorer (window overlap >= 1 s, person by box IoU >= 0.5, label where no box): hits {t['hits']}/{t['clips']} "
             f"(Wilson 95% {ci}), false_target {t['false_target']}, wrong_person {t['wrong_person']}, false_other "
             f"{t['false_other']}; alerts matched by label (no box) {t['label_matched']}")]


def report_md(results: list[dict], tot: dict, slack: float = SLACK_S, lead: float = 0.0, pc_smooth: int = 1) -> str:
    def f(v, nd=2):
        return "-" if v is None else f"{v:.{nd}f}"
    lines = ["# T95/T96 AVA per-person alert test", ""]
    if lead or pc_smooth > 1:       # T175: the scoring tolerance and the check smoothing are part of the numbers below
        lines.append(f"Scoring: a span opens {slack:g} s + label lead {lead:g} s before its start and closes {slack:g} s after "
                     f"its end; periodic checks average {pc_smooth} instant(s).")
        lines.append("")
    for mode in ("focus", "scene", "scene_other"):
        if mode not in tot:
            continue
        t = tot[mode]
        lines.append(f"## {mode}: hit {t['hits']}/{t['clips'] - t['failed'] - t.get('skipped', 0)} (rate {f(t['hit_rate'])}), failed runs {t['failed']}, "
                     f"alerts {t['alerts']} (right {t['right']}, other_person {t['other_person']}, false {t['false']}), "
                     f"false/min {f(t['false_per_min'])}")
        if "identity" in t:
            i = t["identity"]
            lines.append(f"identity (P1 box vs target GT, IoU >= {IOU_OK}): right {i['right']}, wrong {i['wrong']}, "
                         f"nobox {i['nobox']}, rate {f(t.get('identity_rate'))}")
        lines.append("")
    if "pair" in tot:
        o = tot["pair"]
        i = o["identity"]
        lines.append(f"## pair (P1 and P2 selected at once, target label alternates): ran {o['ran']}/{o['clips']}, skipped "
                     f"{o['skipped']}, failed {o['failed']}; target hit {o['hits']}/{o['ran']} (rate {f(o['hit_rate'])}), right "
                     f"{o['right']}, false {o['false']}; wrong-person alerts {o['wrong_person']} in {o['clips_with_wrong']} clips "
                     f"({o['wrong_during_target']} while the target acts); windows with alerts for both people "
                     f"{o['both_windows']} (in {o['clips_with_both_windows']} clips)")
        lines.append(f"identity (each label's box vs its person's GT): right {i['right']}, wrong {i['wrong']}, nobox {i['nobox']}")
        lines += t291_line(o.get("t291"))
        lines.append("")
    if "focus_other" in tot:
        o = tot["focus_other"]
        i = o["identity"]
        lines.append(f"## focus_other (P1 = a person who never does the action): ran {o['ran']}/{o['clips']}, "
                     f"skipped (no such person) {o['skipped']}, failed {o['failed']}; clips with any alert "
                     f"{o['clips_with_alert']}, alerts {o['alerts']}, alerts while the target acts {o['during_target']}")
        lines.append(f"P1 identity at alert time (vs chosen person's GT): right {i['right']}, wrong {i['wrong']}, "
                     f"nobox {i['nobox']}")
        lines += t291_line(o.get("t291"))
        lines.append("")
    for mode in ("pair", "focus_other"):         # T104: --attrib bac
        ab = attrib_totals([r[mode] for r in results if mode in r])
        if ab:
            lines.append(f"## BAC attribution ({mode}): {ab['bac_alerts']} of {ab['alerts']} alerts carry a BAC answer, "
                         f"{ab['vetoes']} attrib_veto; share of alerts through BAC {f(ab['share_through_bac'])}; clips with "
                         f"attrib_fallback {ab['clips_with_fallback']}/{ab['clips']}; attrib_s p50 {f(ab['attrib_s_p50'], 3)} "
                         f"p95 {f(ab['attrib_s_p95'], 3)} over {ab['calls']} calls; attrib_fallback by reason "
                         f"{ab['fallback_by_reason'] or 'none'}; attrib_veto by reason {ab['veto_by_reason'] or 'none'}")
            lines.append("")
    for mode in ("pair", "focus_other"):         # T109: --person-check periodic
        pc = person_check_totals([r[mode] for r in results if mode in r])
        if pc:
            lines.append(f"## Person checks ({mode}): {pc['person_check']} person_check events over {pc['clips']} clips, "
                         f"person_check_skipped {pc['person_check_skipped']}; attrib_s p50 {f(pc['attrib_s_p50'], 3)} "
                         f"p95 {f(pc['attrib_s_p95'], 3)}")
            lines.append("")
    for mode in ("pair", "focus", "scene", "focus_other", "scene_other"):         # T301: grounding-match share
        lines += ground_lines(mode, ground_totals([r[mode] for r in results if mode in r]))
    for mode in ("pair", "focus_other"):         # T290: the asked-tick invariant
        tl = tick_lines(mode, tick_totals([r[mode] for r in results if mode in r]))
        lines += tl + ([""] if tl else [])
    lines.append("| clip | action | focus hit | focus alerts r/o/f | id r/w/n | scene hit | scene alerts r/o/f "
                 "| other alerts (during target) | other id r/w/n | pair hit | pair right/wrong/false | pair both |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        fh, fa = cell(r["focus"]) if "focus" in r else ("-", "-")
        sh, sa = cell(r["scene"]) if "scene" in r else ("-", "-")
        idc = r.get("focus", {}).get("identity")
        ids = f"{idc['right']}/{idc['wrong']}/{idc['nobox']}" if idc else "-"
        oc, oi = other_cell(r.get("focus_other"))
        pc = r.get("pair")
        if pc is None:
            ph = pa = pb = "-"
        elif pc.get("failed") or pc.get("skipped"):
            ph, pa, pb = ("FAILED" if pc.get("failed") else "skipped"), "-", "-"
        else:
            ph, pa, pb = str(pc["hit"]), f"{pc['right']}/{pc['wrong_person']}/{pc['false']}", str(pc["both_windows"])
        lines.append(f"| {r['clip']} | {r['action']} | {fh} | {fa} | {ids} | {sh} | {sa} | {oc} | {oi} | {ph} | {pa} | {pb} |")
    lines += ["", "## per action", "", "| action | n | focus hit | scene hit | focus_other alerts | pair hit | pair wrong-person alerts |",
              "|---|---|---|---|---|---|---|"]
    for act in sorted({r["action"] for r in results}):
        rs = [r for r in results if r["action"] == act]

        oth = [r["focus_other"] for r in rs if "focus_other" in r
               and not r["focus_other"].get("failed") and not r["focus_other"].get("skipped")]
        oa = f"{sum(c['alerts'] for c in oth)} in {len(oth)} clips" if oth else "-"
        pr = [r["pair"] for r in rs if "pair" in r and not r["pair"].get("failed") and not r["pair"].get("skipped")]
        pw = f"{sum(c['wrong_person'] for c in pr)} in {len(pr)} clips" if pr else "-"
        lines.append(f"| {act} | {len(rs)} | {hits_str(rs, 'focus')} | {hits_str(rs, 'scene')} | {oa} | {hits_str(rs, 'pair')} | {pw} |")
    return "\n".join(lines) + "\n"


def make_synthetic(d: pathlib.Path) -> None:
    """A 12 s black clip with a GT file; no person, so it only checks the plumbing (the focus run will find no box)."""
    import cv2
    import numpy as np
    d.mkdir(parents=True, exist_ok=True)
    w, h, fps = 640, 360, 10
    vw = cv2.VideoWriter(str(d / "synthetic_0.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(12 * fps):
        vw.write(np.zeros((h, w, 3), np.uint8))
    vw.release()
    box = [200.0, 80.0, 320.0, 340.0]
    kfs = [{"t": k, "persons": [{"id": 1, "box": box, "actions": ["stand"] + (["dance"] if 5 <= k <= 7 else [])},
                                {"id": 2, "box": [400.0, 80.0, 520.0, 340.0], "actions": ["stand"]}]} for k in range(12)]
    gt = {"film": "synthetic", "t0": 0, "duration": 12, "width": w, "height": h, "fps": fps,
          "target": {"person": 1, "action": "dance", "phrase": "dances", "start": 4.5, "end": 7.5}, "keyframes": kfs}
    (d / "synthetic_0.json").write_text(json.dumps(gt, indent=1))


def make_parser() -> argparse.ArgumentParser:
    # T290: the per-person defaults are the frozen live configuration. Imported here, not at the top: Modal images ship scripts/
    # without secondlook.watch and import this file only for gt_box_at / choose_other (modal_attrib._ae; T294 smoke failure).
    from secondlook.watch.build import NEW_PERSON
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="?", help="directory of <film>_<t0>.mp4 + .json from modal_ava.py")
    ap.add_argument("--out", default="logs/ava/eval")
    ap.add_argument("--synthetic", metavar="DIR", help="write a black clip + GT into DIR and exit")
    ap.add_argument("--confirm", default="off", help="run_watch.py --confirm (default off)")
    ap.add_argument("--slack", type=float, default=SLACK_S)
    ap.add_argument("--tail-s", dest="tail_s", type=float, default=3.0, help="seconds run past the clip end (window latency)")
    ap.add_argument("--rule-at", dest="rule_at", type=float, default=None,
                    help=f"clip second at which the focus rule is sent (P1 must be bound); T290 default {DET_RULE_AT_S:g} with "
                         f"--deterministic (first check at the 4 s offline tick), {WALL_RULE_AT_S:g} with --no-deterministic")
    ap.add_argument("--track-rate", type=float, default=10.0)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    # T290 (review Q2): the per-person defaults are the frozen live configuration, build.NEW_PERSON (modal_live.LIVE_ARGV)
    ap.add_argument("--attrib", choices=("outline", "crop", "choice", "crop_verify", "bac"), default=NEW_PERSON["attrib"],
                    help="T97: run_watch.py --attrib for the pair and focus_other modes (T104 bac: BAC-4B on the confirm server; "
                         "needs --confirm modal); default: the live value")
    ap.add_argument("--attrib-thr", type=float, default=NEW_PERSON["attrib_thr"],
                    help="T104: run_watch.py --attrib-thr (--attrib bac); default: the live value")
    ap.add_argument("--attrib-on-error", choices=("hold", "open"), default="hold",
                    help="T108: run_watch.py --attrib-on-error (--attrib bac)")
    ap.add_argument("--person-check", dest="person_check", choices=("alert", "periodic"), default=NEW_PERSON["person_check"],
                    help="T109: run_watch.py --person-check (periodic needs --attrib bac); default: the live value")
    ap.add_argument("--person-check-s", dest="person_check_s", type=float, default=2.0, help="T109: run_watch.py --person-check-s")
    ap.add_argument("--rearm-s", dest="rearm_s", type=float, default=NEW_PERSON["rearm_s"],
                    help="T109: run_watch.py --rearm-s; default: the live value")
    ap.add_argument("--event-gap-s", dest="event_gap_s", type=float, default=None, metavar="S",
                    help="T343: run_watch.py --event-gap-s; default: the live value (secondlook.watch.loop.EVENT_GAP_S, 6 s)")
    ap.add_argument("--person-shadow", dest="person_shadow", choices=("on", "off"), default=NEW_PERSON["person_shadow"],
                    help="T111: run_watch.py --person-shadow (with --person-check periodic); default: the live value")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                    help="T172 (default on): periodic person checks follow media time, wait for every check, alert times are "
                         "media time; results depend on the video and the models only (docs/DETERMINISM.md). "
                         "--no-deterministic = the wall-clock scheduling of T109")
    ap.add_argument("--pc-smooth", dest="pc_smooth", type=int, default=1, metavar="K",
                    help="T175 (default 1 = off): each periodic check scores K instants over the last 1 s (windows ending at t, "
                         "t - 1/K, ...) and uses the mean p_yes; sets SECONDLOOK_PC_SMOOTH for run_watch.py")
    ap.add_argument("--label-lead-s", dest="label_lead_s", type=float, default=0.0, metavar="S",
                    help="T175 (default 0 = off): extra label-timing tolerance before the labelled span start, on top of --slack, "
                         "for every arm; the value is written to report.json and report.md so the numbers are read with it")
    ap.add_argument("--phrase-map", dest="phrase_map", metavar="PATH",
                    help="T119: JSON phrase map (configs/ava_phrases_v2.json); the instruction uses the mapped phrase of the clip's action")
    ap.add_argument("--asd", metavar="DIR", help="T183: DIR of <clip>.asd.json from modal_asd.py eval_main; for 'talk to' clips the "
                    "speaking half of the rule adds alerts (rule: judge p >= cutoff OR speaking >= --asd-s with another person present)")
    ap.add_argument("--asd-s", dest="asd_s", type=float, help="T183: speaking threshold s (fixed on dev; required with --asd)")
    ap.add_argument("--asd-k", dest="asd_k", type=int, default=1, help="T183: ticks (0.2 s each) averaged before the threshold")
    ap.add_argument("--modes", default="pair,focus_other", help="comma list of pair, focus, scene, focus_other, scene_other (T252: a scene rule while the non-target is selected)")
    ap.add_argument("--reuse", metavar="DIR", help="load per-clip results from DIR/report.json; only modes missing there run")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ground-gate", dest="ground_gate", action="store_true",
                    help="T301: the grounding gate arm (sets LV_GROUND_GATE=1 for run_watch.py): a per-person alert leaves only when "
                         "the proposer's box matches the selected person; default off (label only)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="everything after this goes to run_watch.py")
    return ap


def main() -> None:
    ap = make_parser()
    a = ap.parse_args()
    if a.pc_smooth < 1:
        ap.error("--pc-smooth is at least 1")
    if a.label_lead_s < 0:
        ap.error("--label-lead-s is not negative")
    if a.asd and a.asd_s is None:
        ap.error("--asd needs --asd-s")
    if a.asd_k < 1:
        ap.error("--asd-k is at least 1")
    if a.synthetic:
        make_synthetic(pathlib.Path(a.synthetic))
        print(f"wrote {a.synthetic}")
        return
    if not a.clips:
        ap.error("clips directory required")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(pathlib.Path(a.clips).glob("*.mp4"))[: a.limit]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    bad = set(modes) - {"pair", "focus", "scene", "focus_other", "scene_other"}
    if bad:
        ap.error(f"unknown modes {sorted(bad)}")
    old = {}
    if a.reuse:
        old = {c["clip"]: c for c in json.loads((pathlib.Path(a.reuse) / "report.json").read_text())["clips"]}
    results = []
    (out / "person_checks.jsonl").unlink(missing_ok=True)      # T109: rebuilt from the clips run now
    for idx, mp4 in enumerate(mp4s):
        gt = json.loads(mp4.with_suffix(".json").read_text())
        r = {"clip": mp4.stem, "action": gt["target"]["action"], "person": gt["target"]["person"]}
        for mode in modes:
            if mode in old.get(mp4.stem, {}):
                r[mode] = old[mp4.stem][mode]
                continue
            r[mode] = run_mode(mode, mp4, gt, out, a, idx)
            x = r[mode]
            if x.get("failed") or x.get("skipped"):
                msg = x.get("failed") or x["skipped"]
            elif mode == "pair":
                msg = (f"hit={x['hit']} right={x['right']} wrong_person={x['wrong_person']} (during target {x['wrong_during_target']}) "
                       f"false={x['false']} both_windows={x['both_windows']}")
            elif mode == "focus_other":
                msg = f"alerts={x['alerts']} during_target={x['during_target']}"
            else:
                msg = f"hit={x['hit']} right={x['right']} other={x['other_person']} false={x['false']}"
            if x.get("ground"):       # T301: grounded box on the target's GT box / fired windows
                msg += f" ground={x['ground']['match']}/{x['ground']['n']}"
            if x.get("ticks"):        # T290: (person, tick) pairs of the offline set not asked / asked beyond it
                msg += f" ticks_missing={len(x['ticks']['missing'])} ticks_extra={len(x['ticks']['extra'])}"
            print(f"{mp4.stem} {mode}: {msg}", flush=True)
        results.append(r)
    tot = {m: {"pair": pair_totals, "focus_other": other_totals}.get(m, totals)([r[m] for r in results]) for m in modes}
    (out / "report.json").write_text(json.dumps({"clips": results, "totals": tot, "slack_s": a.slack,
                                                 "label_lead_s": a.label_lead_s, "pc_smooth": a.pc_smooth,
                                                 "deterministic": a.deterministic, "rule_at": rule_at(a),
                                                 "ground_gate": run_env(a).get(GROUND_GATE_ENV, "0"),
                                                 "ground": {m: ground_totals([r[m] for r in results if m in r]) for m in modes},
                                                 "ticks": {m: tick_totals([r[m] for r in results if m in r])
                                                           for m in modes if m in ("pair", "focus_other")}}, indent=1))
    md = report_md(results, tot, a.slack, a.label_lead_s, a.pc_smooth)
    (out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
