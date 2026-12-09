"""PaSBench-Video draw and scoring (scripts/bench_pasbench.py). No Modal call, no network, no GPU."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "scripts"))      # index 1: a module already imported as bench_charades is kept

import bench_pasbench as bp

HEADER = ("﻿file_name,sample_id,eval_split,risk_status,domain,dataset,fps,num_frames,risk_start_frame,accident_frame,"
          "risk_start_time_sec,accident_time_sec,warning_lead_time_sec,risk_reason,recommended_user_action")


def _csv(n_health=33, daily=(("smarthome", 30, 30), ("oops", 30, 0), ("other", 10, 40)), extra_domains=True) -> str:
    lines = [HEADER]
    k = 0
    for i in range(n_health):
        lines.append(f"hc/h{i}.mp4,H{i:03d},test,risk,Healthcare,hcset,30,300,60,240,2.0,8.0,6.0,fall,help")
    for ds, n_risk, n_no in daily:
        for status, n in (("risk", n_risk), ("no_risk", n_no)):
            for _ in range(n):
                k += 1
                times = "30,450,90,300,3.0,10.0,7.0" if status == "risk" else "25,250,,,,,"
                lines.append(f"videos/{ds}/d{k}.mp4,D{k:04d},test,{status},Daily Life,{ds},{times},r,a")
    if extra_domains:
        lines.append("drv/x.mp4,X1,test,risk,Driving,dota,30,300,30,60,1.0,2.0,1.0,r,a")
        lines.append("ind/y.mp4,Y1,test,no_risk,Industrial,ind,30,300,,,,,,r,a")
    return "\n".join(lines) + "\n"


def test_select_counts_bom_and_fields():
    got = bp.select_pasbench_rows(_csv())
    assert len(got) == 133
    assert sum(r["domain"] == "Healthcare" for r in got) == 33
    daily = [r for r in got if r["domain"] == "Daily Life"]
    assert sum(r["risk_status"] == "risk" for r in daily) == 50
    assert sum(r["risk_status"] == "no_risk" for r in daily) == 50
    assert {r["domain"] for r in got} == {"Healthcare", "Daily Life"}
    h = got[0]
    assert h["file_name"] == "hc/h0.mp4"              # the BOM-prefixed column is read
    assert h["length_s"] == 10.0 and h["risk_start_s"] == 2.0 and h["accident_s"] == 8.0
    assert h["path"] == "pasbench/videos/hc/h0.mp4"
    neg = next(r for r in daily if r["risk_status"] == "no_risk")
    assert neg["risk_start_s"] is None and neg["accident_s"] is None and neg["length_s"] == 10.0
    assert neg["path"].startswith("pasbench/videos/") and "/videos/videos/" not in neg["path"]


def test_select_deterministic_and_stratified():
    a = bp.select_pasbench_rows(_csv(), seed=2026)
    b = bp.select_pasbench_rows(_csv(), seed=2026)
    c = bp.select_pasbench_rows(_csv(), seed=7)
    assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]
    assert [r["sample_id"] for r in a] != [r["sample_id"] for r in c]
    risk = [r for r in a if r["domain"] == "Daily Life" and r["risk_status"] == "risk"]
    assert [r["dataset"] for r in risk[:3]] == ["smarthome", "oops", "other"]       # priority datasets first, round-robin
    assert sum(r["dataset"] == "other" for r in risk) == 10                         # the small stratum is taken whole


def test_select_length_fallback_and_shortage():
    text = HEADER + "\nv.mp4,H1,test,risk,Healthcare,h,,,,,,,,r,a\n"
    got = bp.select_pasbench_rows(text, 0, 0)
    assert got[0]["length_s"] == 15.0 and got[0]["risk_start_s"] is None
    with pytest.raises(ValueError):
        bp.select_pasbench_rows(_csv(), n_daily_risk=500)


def _row(domain, status, alerts, rs=4.0, acc=10.0, ticks=(0.5, 1.0), error=None):
    return {"sample_id": f"{domain}{status}{alerts}", "domain": domain, "risk_status": status, "risk_start_s": rs,
            "accident_s": acc, "length_s": 15.0, "alerts": list(alerts), "ticks_s": list(ticks), "error": error}


def test_score_clip_windows():
    s = bp.score_clip(_row("Healthcare", "risk", [5.0]))
    assert s["any_hit"] and s["pre_accident_hit"] and s["first_hit_1s"] and s["lead_time_s"] == 5.0
    s = bp.score_clip(_row("Healthcare", "risk", [11.5]))         # after the accident, inside the +2 s tail
    assert s["any_hit"] and not s["pre_accident_hit"] and not s["first_hit_1s"] and s["lead_time_s"] is None
    s = bp.score_clip(_row("Healthcare", "risk", [9.5]))          # before the accident but inside its last second
    assert s["any_hit"] and s["pre_accident_hit"] and not s["first_hit_1s"] and s["lead_time_s"] == 0.5
    s = bp.score_clip(_row("Healthcare", "risk", [1.0, 6.0]))     # the first alert is early: first-hit fails, any-hit holds
    assert s["any_hit"] and s["pre_accident_hit"] and not s["first_hit_1s"] and s["lead_time_s"] == 4.0
    s = bp.score_clip(_row("Healthcare", "risk", [3.0]))          # risk_start - 1 is inside
    assert s["any_hit"] and s["first_hit_1s"]
    s = bp.score_clip(_row("Healthcare", "risk", [13.0]))
    assert not s["any_hit"]
    assert bp.score_clip(_row("Daily Life", "no_risk", [2.0]))["false_positive"]
    assert not bp.score_clip(_row("Daily Life", "no_risk", []))["false_positive"]


def test_score_pasbench_totals():
    rows = [_row("Healthcare", "risk", [5.0]), _row("Healthcare", "risk", []),
            _row("Daily Life", "risk", [6.0]), _row("Daily Life", "risk", [11.0]),
            _row("Daily Life", "no_risk", [1.0]), _row("Daily Life", "no_risk", []),
            _row("Daily Life", "no_risk", []), _row("Daily Life", "no_risk", []),
            _row("Daily Life", "risk", [5.0], error="timeout"), _row("Daily Life", "risk", [5.0], ticks=())]
    s = bp.score_pasbench(rows)
    assert len(s["unscored"]) == 2
    h, d, o = s["Healthcare"], s["Daily Life"], s["Overall"]
    assert h["recall_any_hit"]["k"] == 1 and h["recall_any_hit"]["n"] == 2
    assert h["fpr"]["rate"] is None and h["f1"] is None
    assert d["recall_any_hit"]["rate"] == 1.0 and d["recall_pre_accident"]["k"] == 1
    assert d["fpr"]["rate"] == 0.25 and d["specificity"]["rate"] == 0.75
    assert d["f1"] == round(2 * (2 / 3) * 1.0 / (2 / 3 + 1.0), 4)        # tp 2, fp 1, fn 0
    assert o["risk"] == 4 and o["no_risk"] == 4
    assert o["f1"] == round(2 * 0.75 * 0.75 / 1.5, 4)                   # tp 3, fp 1, fn 1
    assert o["lead_time_median_s"] == 4.5                               # leads 5.0 and 4.0
    lo, hi = o["recall_any_hit"]["ci95"]
    assert 0.0 < lo < 0.75 < hi <= 1.0
    assert o["tick_p50_s"] == 0.5 and o["tick_p95_s"] == 1.0
    assert "Overall" in bp.summary_lines(s)


def test_limit_items_stratified_and_instruction():
    items = bp.select_pasbench_rows(_csv())
    got = bp.limit_items(items, 6)
    assert [bp.stratum(x) for x in got] == ["Healthcare", "Daily Life risk", "Daily Life no_risk"] * 2
    assert bp.limit_items(items, 0) == items
    assert bp.pasbench_instruction(bp.SENTENCE) == "0 tell me when a safety hazard or dangerous situation occurs\n"
    p = bp.to_pair({**items[0], "sample_id": "a/b c"})
    assert p["video"] == "a_b_c" and p["label"] == "pos" and p["path"] == items[0]["path"]


def test_cap_items_by_length():
    items = [{"sample_id": "a", "length_s": 12.0}, {"sample_id": "b", "length_s": 61.0}, {"sample_id": "c", "length_s": 60.0},
             {"sample_id": "d"}]
    assert [it["sample_id"] for it in bp.cap_items(items, 60.0)] == ["a", "c", "d"]
    assert bp.cap_items(items, 0.0) == items


def test_pick_clips_by_id_keeps_set_order():
    items = [{"sample_id": s, "length_s": n} for s, n in (("a", 10.0), ("b", 400.0), ("c", 500.0))]
    assert bp.pick_clips(items, "") == items
    assert [it["sample_id"] for it in bp.pick_clips(items, " c, b ")] == ["b", "c"]
    with pytest.raises(ValueError, match="unknown clip"):
        bp.pick_clips(items, "b,zz")


def test_video_timeout_default_and_refusal():
    items = [{"sample_id": "b", "length_s": 397.9}, {"sample_id": "c", "length_s": 526.5}]
    assert bp.video_timeout(items, 0.0, 300.0) == 300.0      # the default is unchanged (M213's run)
    assert bp.video_timeout(items, 900.0) == 900.0
    with pytest.raises(ValueError, match="below the longest clip"):
        bp.video_timeout(items, 550.0)
