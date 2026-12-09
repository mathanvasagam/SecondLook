"""Paired comparison of two stored benchmark runs (CPU only, no Modal), for the two-stage ablations.

    python-ml scripts/bench_compare.py falls <run_a> <run_b> --set configs/bench_urfd_v1.json
    python-ml scripts/bench_compare.py pasbench <run_a> <run_b> [--max-clip-s 60] [--with-timeouts]
    python-ml scripts/bench_compare.py thresholds <pasbench_run> [--max-clip-s 60]

Both runs are scored by the harness's own rules (`bench_charades.score_pair` on the set's intervals; `bench_pasbench.score_clip`)
on the INTERSECTION of the items scored in both runs (a row with an error or no window is out of that run), so the two arms see
the same clips. Per binary outcome: k / n per arm, the discordant counts (a only, b only) and the exact two-sided McNemar p.

PaSBench, latency: an alert's media time is its window end. `emit` adds the measured delay of that alert: with a confirm stage
the `t_apply` of the gate_log "pass" entry of that window (the confirm answer applied), else the clip's median window seconds
(`ticks_s`). `pre_accident_emit` / `lead_time_emit_s` use the emit times. `first_hit_ceiling`: risk clips whose accident comes
before the first window end can ever be (`--first-end-s`, default 4 s), so no causal alert could be a pre-accident First-Hit.

Thresholds (a PaSBench run WITH the confirm stage): the run logs the confirm score `p_x` of every window the proposer passed on
(gate_log, "pass" and "veto"), so the alerts at another confirm threshold can be rebuilt without a GPU. `gap` replay, per rule
label in time order: a logged window within `event_gap_s` of the label's last logged window only extends the open event (no
alert); otherwise it alerts when p_x >= the threshold and opens an event. Every logged window counts as a sighting, so this replay
leans to fewer alerts. `nogap` replay: every window with p_x >= the threshold alerts (an upper bound). `replay_matches` counts the
scored clips whose gap replay at the run's own threshold gives exactly the logged alert times (as a set).
"""
import argparse
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_charades as bc
import bench_pasbench as bp

FIRST_END_S = 4.0


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p for discordant counts b and c (binomial(b + c, 0.5)); 1.0 when there is no discordant pair."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


def paired(a: dict, b: dict, outcomes: list[str]) -> dict:
    """a, b: {item id: {outcome: bool or None}}; None (outcome not defined for the item) is skipped."""
    ids = sorted(set(a) & set(b))
    out = {"items": len(ids), "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a))}
    for o in outcomes:
        both = [i for i in ids if a[i].get(o) is not None and b[i].get(o) is not None]
        ka = sum(bool(a[i][o]) for i in both)
        kb = sum(bool(b[i][o]) for i in both)
        a_only = sum(bool(a[i][o]) and not b[i][o] for i in both)
        b_only = sum(bool(b[i][o]) and not a[i][o] for i in both)
        out[o] = {"n": len(both), "a": ka, "b": kb, "a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}
    return out


# ------------------------------------------------------------------ fall / Charades runs


def falls_outcomes(rows: list[dict], the_set: dict) -> dict:
    """{video|rule: {"caught", "caught_tight" (positives), "neg_alert" (negatives)}} for the scored rows of one run."""
    sc = the_set["scoring"]
    by_key = {(r["video"], r["rule"]): r for r in rows}
    out = {}
    for p in the_set["pairs"]:
        r = by_key.get((p["video"], p["rule"]))
        if r is None or r.get("error") or bc.unscored(r):
            continue
        al = r.get("alerts", [])
        pos = p["label"] == "pos"
        out[f"{p['video']}|{p['rule']}"] = {
            "caught": bc.score_pair(al, p["intervals"], sc["before_s"], sc["after_s"])["caught"] if pos else None,
            "caught_tight": bc.score_pair(al, p["intervals"], 0.0, 0.0)["caught"] if pos else None,
            "neg_alert": (len(al) >= 1) if not pos else None}
    return out


# ------------------------------------------------------------------ PaSBench runs


def emit_times(row: dict) -> list[float]:
    """The alert times plus their measured delay (see the module text), sorted."""
    passes = {round(float(g["end"]), 6): float(g["t_apply"]) for g in row.get("gate_log") or []
              if g.get("kind") == "pass" and g.get("t_apply") is not None and g.get("end") is not None}
    ticks = [float(x) for x in row.get("ticks_s") or []]
    tick = statistics.median(ticks) if ticks else 0.0
    out = []
    for t in row.get("alerts") or []:
        t = float(t)
        out.append(max(t, passes[round(t, 6)]) if round(t, 6) in passes else t + tick)
    return sorted(out)


def pasbench_outcomes(rows: list[dict], max_clip_s: float = 0.0, first_end_s: float = FIRST_END_S) -> dict:
    """{sample_id: outcomes} for the scored rows (bench_pasbench.scored) of length <= max_clip_s (0: all)."""
    out = {}
    for r in bp.cap_items([r for r in rows if bp.scored(r)], max_clip_s):
        s = bp.score_clip(r)
        if r["risk_status"] != "risk":
            out[r["sample_id"]] = {"false_positive": s["false_positive"], "domain": r["domain"]}
            continue
        acc = r.get("accident_s")
        acc = float(acc) if acc is not None else float(r.get("length_s") or math.inf)
        lo = max(0.0, float(r.get("risk_start_s") or 0.0) - bp.BEFORE_S)
        pre = [t for t in emit_times(r) if lo <= t <= acc]
        out[r["sample_id"]] = {"any_hit": s["any_hit"], "pre_accident_hit": s["pre_accident_hit"], "first_hit_1s": s["first_hit_1s"],
                               "pre_accident_emit": bool(pre), "lead_time_s": s["lead_time_s"],
                               "lead_time_emit_s": round(acc - pre[0], 3) if pre and math.isfinite(acc) else None,
                               "first_hit_ceiling": acc >= first_end_s, "domain": r["domain"]}
    return out


STEP_S = 2.0          # the window step of the live grid


def timeout_complete(row: dict) -> bool:
    """A row the harness failed with its per-video timeout whose scoring window had closed before the stop: a risk clip whose
    last window end passed accident + AFTER_S, a no_risk clip whose last window end reached its length less one step."""
    if not str(row.get("error") or "").startswith("timeout") or not row.get("ticks_s") or row.get("last_end") is None:
        return False
    end = float(row["last_end"])
    if row["risk_status"] == "risk":
        acc = row.get("accident_s")
        return acc is not None and end >= float(acc) + bp.AFTER_S
    return end >= float(row.get("length_s") or math.inf) - STEP_S


def with_complete_timeouts(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """The rows with `timeout_complete` rows kept as scored (error cleared), and their sample ids (a sensitivity line only)."""
    kept = [r["sample_id"] for r in rows if timeout_complete(r)]
    return [{**r, "error": None} if r["sample_id"] in kept else r for r in rows], kept


def pasbench_report(a_rows: list[dict], b_rows: list[dict], max_clip_s: float = 0.0) -> dict:
    a, b = pasbench_outcomes(a_rows, max_clip_s), pasbench_outcomes(b_rows, max_clip_s)
    rep = {"max_clip_s": max_clip_s, "unscored": {"a": sum(not bp.scored(r) for r in a_rows), "b": sum(not bp.scored(r) for r in b_rows)},
           "paired": paired(a, b, ["any_hit", "pre_accident_hit", "pre_accident_emit", "first_hit_1s", "false_positive"])}
    ids = sorted(set(a) & set(b))
    risk = [i for i in ids if "any_hit" in a[i]]
    rep["first_hit_ceiling"] = {"possible": sum(a[i]["first_hit_ceiling"] for i in risk), "risk": len(risk)}
    for arm, d in (("a", a), ("b", b)):
        leads = [d[i]["lead_time_s"] for i in risk if d[i]["lead_time_s"] is not None]
        leads_e = [d[i]["lead_time_emit_s"] for i in risk if d[i]["lead_time_emit_s"] is not None]
        rep[f"lead_median_{arm}"] = {"window_end_s": round(statistics.median(leads), 3) if leads else None,
                                     "emit_s": round(statistics.median(leads_e), 3) if leads_e else None}
    return rep


RUN_MIN_P = 0.8          # confirm.MIN_P, the threshold the logged runs used
THRESHOLDS = (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.0)


def replay_alerts(row: dict, thr: float, gap_s: float | None) -> list[float]:
    """The alert media times of `row` at confirm threshold `thr` (see the module text); gap_s None = the nogap replay."""
    by_label: dict[str, list[dict]] = {}
    for g in row.get("gate_log") or []:
        if g.get("p_x") is not None and g.get("end") is not None:
            by_label.setdefault(g.get("label"), []).append(g)
    out = set()
    for gs in by_label.values():
        last = None
        for g in sorted(gs, key=lambda g: float(g["end"])):
            end = float(g["end"])
            if gap_s is not None and last is not None and end - last <= gap_s:
                last = end
                continue
            if float(g["p_x"]) >= thr:
                out.add(round(end, 6))
                last = end
    return sorted(out)


def clip_auc(rows: list[dict]) -> dict:
    """Rank AUC of the clip's highest logged p_x, risk against no_risk (ties count half): all scored clips (no logged window =
    -1) and only the clips with one logged window or more."""
    def best(r):
        return max([float(g["p_x"]) for g in r.get("gate_log") or [] if g.get("p_x") is not None] or [-1.0])

    def auc(rs):
        pos = [best(r) for r in rs if r["risk_status"] == "risk"]
        neg = [best(r) for r in rs if r["risk_status"] != "risk"]
        if not pos or not neg:
            return None
        return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)
    return {"all": auc(rows), "fired": auc([r for r in rows if r.get("gate_log")])}


def threshold_sweep(rows: list[dict], max_clip_s: float = 0.0, thresholds=THRESHOLDS, gap_s: float = 6.0) -> dict:
    sc = bp.cap_items([r for r in rows if bp.scored(r)], max_clip_s)
    match = sum(set(replay_alerts(r, RUN_MIN_P, gap_s)) == {round(float(t), 6) for t in r.get("alerts") or []} for r in sc)
    table = []
    for thr in thresholds:
        line = {"thr": thr}
        for name, g in (("gap", gap_s), ("nogap", None)):
            s = bp.score_pasbench([{**r, "alerts": replay_alerts(r, thr, g)} for r in sc])["Overall"]
            line[name] = {"any_hit": s["recall_any_hit"]["k"], "pre_accident": s["recall_pre_accident"]["k"],
                          "first_hit_1s": s["recall_first_hit_1s"]["k"], "false_positive": s["fpr"]["k"],
                          "risk": s["risk"], "no_risk": s["no_risk"], "precision": s["precision"], "f1": s["f1"]}
        table.append(line)
    return {"clips": len(sc), "max_clip_s": max_clip_s, "gap_s": gap_s, "replay_matches": f"{match} / {len(sc)}",
            "auc": clip_auc(sc), "table": table}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=("falls", "pasbench", "thresholds"))
    ap.add_argument("run_a")
    ap.add_argument("run_b", nargs="?")
    ap.add_argument("--set", help="falls: the set file both runs used")
    ap.add_argument("--max-clip-s", type=float, default=0.0)
    ap.add_argument("--with-timeouts", action="store_true", help="pasbench: also score `timeout_complete` rows (sensitivity)")
    a = ap.parse_args(argv)

    def rows(d):
        return [json.loads(ln) for ln in pathlib.Path(d, "rows.jsonl").read_text().splitlines() if ln.strip()]
    if a.kind == "thresholds":
        print(json.dumps({"run": a.run_a, **threshold_sweep(rows(a.run_a), a.max_clip_s)}, indent=1))
        return
    if a.run_b is None:
        ap.error(f"{a.kind} needs run_b")
    if a.kind == "falls":
        the_set = bc.load_set(a.set)
        ra, _ = bc.read_run(a.run_a)
        rb, _ = bc.read_run(a.run_b)
        rep = paired(falls_outcomes(ra, the_set), falls_outcomes(rb, the_set), ["caught", "caught_tight", "neg_alert"])
    else:
        ra, rb = rows(a.run_a), rows(a.run_b)
        kept = {}
        if a.with_timeouts:
            (ra, kept["a"]), (rb, kept["b"]) = with_complete_timeouts(ra), with_complete_timeouts(rb)
        rep = {**pasbench_report(ra, rb, a.max_clip_s), "timeouts_scored": kept,
               "score_a": bp.score_pasbench(bp.cap_items(ra, a.max_clip_s)), "score_b": bp.score_pasbench(bp.cap_items(rb, a.max_clip_s))}
    print(json.dumps({"a": a.run_a, "b": a.run_b, **rep}, indent=1))


if __name__ == "__main__":
    main()
