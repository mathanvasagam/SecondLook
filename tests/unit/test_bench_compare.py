"""bench_compare: exact McNemar, paired intersection, fall and PaSBench outcomes, latency-adjusted emit times."""
import pathlib
import sys

import pytest

sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))      # index 1, as the other bench tests

import bench_compare as C


def test_mcnemar_exact():
    assert C.mcnemar_exact(0, 0) == 1.0
    assert C.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert C.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert C.mcnemar_exact(2, 3) == 1.0
    assert C.mcnemar_exact(1, 9) == pytest.approx(0.021484, abs=1e-6)


def test_paired_uses_the_intersection_and_skips_none():
    a = {"x": {"hit": True}, "y": {"hit": False}, "z": {"hit": True}, "n": {"hit": None}}
    b = {"x": {"hit": False}, "y": {"hit": False}, "w": {"hit": True}, "n": {"hit": None}}
    rep = C.paired(a, b, ["hit"])
    assert (rep["items"], rep["only_in_a"], rep["only_in_b"]) == (3, 1, 1)
    assert rep["hit"] == {"n": 2, "a": 1, "b": 0, "a_only": 1, "b_only": 0, "mcnemar_p": 1.0}


def test_falls_outcomes():
    the_set = {"scoring": {"before_s": 1.0, "after_s": 2.0},
               "pairs": [{"video": "f1", "rule": "falls", "label": "pos", "intervals": [[3.0, 5.0]]},
                         {"video": "a1", "rule": "falls", "label": "neg", "intervals": []},
                         {"video": "f2", "rule": "falls", "label": "pos", "intervals": [[3.0, 5.0]]},
                         {"video": "f3", "rule": "falls", "label": "pos", "intervals": [[3.0, 5.0]]}]}
    rows = [{"video": "f1", "rule": "falls", "alerts": [6.5], "ticks_s": [0.1], "last_end": 8.0},
            {"video": "a1", "rule": "falls", "alerts": [2.0], "ticks_s": [0.1], "last_end": 8.0},
            {"video": "f2", "rule": "falls", "alerts": [], "ticks_s": [], "last_end": None},        # unscored
            {"video": "f3", "rule": "falls", "error": "boom"}]
    out = C.falls_outcomes(rows, the_set)
    assert set(out) == {"f1|falls", "a1|falls"}
    assert out["f1|falls"] == {"caught": True, "caught_tight": False, "neg_alert": None}
    assert out["a1|falls"]["neg_alert"] is True and out["a1|falls"]["caught"] is None


def _risk(sid, alerts, gate_log=(), acc=8.0, rs=2.0, length=12.0):
    return {"sample_id": sid, "domain": "Healthcare", "risk_status": "risk", "risk_start_s": rs, "accident_s": acc,
            "length_s": length, "alerts": list(alerts), "ticks_s": [0.1, 0.3, 0.2], "gate_log": list(gate_log)}


def test_emit_times_use_confirm_apply_else_median_tick():
    r = _risk("a", [4.0, 6.0], gate_log=[{"kind": "pass", "end": 4.0, "t_apply": 4.4}, {"kind": "veto", "end": 6.0, "t_apply": 6.3}])
    assert C.emit_times(r) == pytest.approx([4.4, 6.2])


def test_pasbench_outcomes_emit_can_lose_a_pre_accident_hit():
    late = _risk("a", [8.0], gate_log=[{"kind": "pass", "end": 8.0, "t_apply": 8.5}])
    o = C.pasbench_outcomes([late])["a"]
    assert o["pre_accident_hit"] is True and o["pre_accident_emit"] is False and o["lead_time_emit_s"] is None
    assert o["first_hit_ceiling"] is True
    early = _risk("b", [], acc=3.0)
    assert C.pasbench_outcomes([early])["b"]["first_hit_ceiling"] is False


def test_pasbench_report_pairs_and_caps():
    neg = {"sample_id": "n", "domain": "Daily Life", "risk_status": "no_risk", "risk_start_s": None, "accident_s": None,
           "length_s": 70.0, "alerts": [1.0], "ticks_s": [0.1]}
    a = [_risk("a", [4.0], [{"kind": "pass", "end": 4.0, "t_apply": 4.3}]), neg, {**_risk("u", []), "ticks_s": []}]
    b = [_risk("a", []), {**neg, "alerts": []}]
    rep = C.pasbench_report(a, b)
    assert rep["unscored"] == {"a": 1, "b": 0}
    assert rep["paired"]["any_hit"]["a_only"] == 1 and rep["paired"]["false_positive"]["a_only"] == 1
    assert rep["lead_median_a"] == {"window_end_s": 4.0, "emit_s": 3.7}
    capped = C.pasbench_report(a, b, max_clip_s=60.0)
    assert capped["paired"]["items"] == 1 and capped["paired"]["false_positive"]["n"] == 0


def test_timeout_complete_rows():
    risk = {**_risk("r", [5.0], acc=248.0), "error": "timeout 300 s", "last_end": 298.0}
    late = {**_risk("l", [], acc=297.0), "error": "timeout 300 s", "last_end": 298.0}
    neg = {"sample_id": "n", "risk_status": "no_risk", "length_s": 291.0, "error": "timeout 300 s", "last_end": 290.0, "ticks_s": [0.1]}
    other = {**_risk("o", []), "error": "RuntimeError: x", "last_end": 20.0}
    assert [C.timeout_complete(r) for r in (risk, late, neg, other)] == [True, False, True, False]
    rows, kept = C.with_complete_timeouts([risk, late, neg, other])
    assert kept == ["r", "n"] and rows[0]["error"] is None and rows[1]["error"] == "timeout 300 s"


def _g(label, end, p, kind="veto"):
    return {"label": label, "end": end, "p_x": p, "kind": kind}


def test_replay_alerts_threshold_and_event_gap():
    row = {"gate_log": [_g("hazard", 4.0, 0.5), _g("hazard", 6.0, 0.9, "pass"), _g("hazard", 8.0, 0.95),
                        _g("hazard", 20.0, 0.6), _g("danger", 6.0, 0.85, "pass"), {"label": "hazard", "end": 30.0}]}
    assert C.replay_alerts(row, 0.8, 6.0) == [6.0]                 # 8.0 lies inside the event opened at 6.0; danger shares 6.0
    assert C.replay_alerts(row, 0.8, None) == [6.0, 8.0]
    assert C.replay_alerts(row, 0.4, 6.0) == [4.0, 6.0, 20.0]      # hazard: the event opened at 4.0 grows at 6 and 8; 6.0 is danger
    assert C.replay_alerts(row, 0.4, None) == [4.0, 6.0, 8.0, 20.0]
    assert C.replay_alerts({"gate_log": None}, 0.0, 6.0) == []


def test_threshold_sweep_reproduces_the_run_and_ranks_clips():
    risk = {"sample_id": "r", "risk_status": "risk", "domain": "Healthcare", "risk_start_s": 3.0, "accident_s": 9.0, "length_s": 12.0,
            "ticks_s": [0.1], "last_end": 12.0, "alerts": [], "gate_log": [_g("hazard", 6.0, 0.6)]}
    safe = {"sample_id": "s", "risk_status": "no_risk", "domain": "Daily Life", "length_s": 12.0, "ticks_s": [0.1], "last_end": 12.0,
            "alerts": [], "gate_log": [_g("hazard", 4.0, 0.3)]}
    rep = C.threshold_sweep([risk, safe], thresholds=(0.8, 0.5, 0.0))
    assert rep["replay_matches"] == "2 / 2"
    assert rep["auc"] == {"all": 1.0, "fired": 1.0}
    hits = [(line["thr"], line["gap"]["any_hit"], line["gap"]["false_positive"]) for line in rep["table"]]
    assert hits == [(0.8, 0, 0), (0.5, 1, 0), (0.0, 1, 1)]
