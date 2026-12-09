"""Deployed-configuration benchmark helpers (scripts/bench_deployed.py). No Modal call, no network, no GPU."""
import itertools
import json
import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "scripts"))      # index 1: modules already imported (bench_charades, modal_live) are kept

import bench_charades as bc
import bench_deployed as bd
import modal_live as L

MD = {"LV_MEMORY_SECRET": "1", "LV_MEMORY_V2": "1", "LV_BATCHED_PREFILL": "1"}


# ------------------------------------------------------------------ deployed env and cfg


def test_memory_deploy_is_jobs_definition():
    from secondlook.control.jobs import FEATURE_DEPLOY, MEMORY_DEPLOY
    assert MEMORY_DEPLOY == MD and bd.memory_deploy() == {**MD, **FEATURE_DEPLOY}      # the system as every Start deploys it


def test_deployed_cfg_from_clean_env():
    env, cfg = bd.deployed_cfg({}, MD, L.config_from_env)
    assert env == MD
    assert cfg.memory_v2 and cfg.batched_prefill and cfg.tts and not cfg.stt
    assert cfg.caption_s == L.CAPTION_S and cfg.scene_caption_s == L.SCENE_CAPTION_S and cfg.keyframe_s == L.KEYFRAME_S
    assert (cfg.attrib_gib, cfg.vjlm_gib) == L.engine_gib(True) == (11.26, 5.28)
    assert cfg.inproc and cfg.gpu == "L40S" and cfg.tts_engine == "kokoro"
    assert bd.check_deployed(cfg) == []


def test_deployed_cfg_switches_override_base():
    env, cfg = bd.deployed_cfg({"LV_MEMORY_V2": "0", "LV_TTS": "1"}, MD, L.config_from_env)
    assert env["LV_MEMORY_V2"] == "1" and cfg.memory_v2


def test_check_deployed_names_each_problem():
    cfg = L.config_from_env({"LV_STT": "1", "LV_TTS": "0"})
    probs = bd.check_deployed(cfg)
    assert any("memory_v2" in p for p in probs) and any("batched_prefill" in p for p in probs)
    assert any("tts off" in p for p in probs) and any("stt on" in p for p in probs)


def test_env_problems_lists_missing_switches():
    assert bd.env_problems(MD, MD) == []
    assert bd.env_problems({"LV_MEMORY_V2": "1"}, MD) == ["LV_MEMORY_SECRET=1", "LV_BATCHED_PREFILL=1"]
    assert bd.env_problems({**MD, "LV_BATCHED_PREFILL": "0"}, MD) == ["LV_BATCHED_PREFILL=1"]


def test_env_to_apply_sets_what_the_deployed_image_holds(monkeypatch):
    for k in (*MD, "LV_ATTRIB_GIB", "LV_VJLM_GIB"):
        monkeypatch.delenv(k, raising=False)
    _, cfg = bd.deployed_cfg({}, MD, L.config_from_env)
    for k, v in MD.items():      # container_env reads the deploy switches from os.environ (as the deploy does)
        monkeypatch.setenv(k, v)
    target = L.container_env(cfg)
    current = {k: v for k, v in target.items() if k not in ("LV_MEMORY_V2", "LV_ATTRIB_GIB", "LV_VJLM_GIB")} | {"LV_VJLM_GIB": "4.95"}
    got = bd.env_to_apply(target, current)
    assert got["LV_MEMORY_V2"] == "1" and got["LV_ATTRIB_GIB"] == "11.26" and got["LV_VJLM_GIB"] == "5.28"
    assert target["LV_BATCHED_PREFILL"] == "1" and "LV_BATCHED_PREFILL" not in got
    assert bd.env_to_apply(target, target) == {}


def test_safe_env_drops_keys_and_tokens():
    d = {"LV_MEMORY_SECRET": "1", "LV_MEMORY_KEY": "x", "LV_FACE_KEY": "y", "LV_CONFIRM_TOKEN": "z", "HF_TOKEN": "t", "HF_HOME": "/h",
         "LV_ATTRIB_GIB": "11.26", "VLLM_CACHE_ROOT": "/v"}
    assert bd.safe_env(d) == {"LV_ATTRIB_GIB": "11.26", "LV_MEMORY_SECRET": "1", "VLLM_CACHE_ROOT": "/v"}


def test_cfg_fields_record_effective_values():
    _, cfg = bd.deployed_cfg({}, MD, L.config_from_env)
    f = bd.cfg_fields(cfg)
    assert f["memory_v2"] is True and f["batched_prefill"] is True and f["inproc"] is True and f["attrib_gib"] == 11.26
    json.dumps(f)


# ------------------------------------------------------------------ Poisson bound


def test_poisson_upper_matches_m212():
    assert bd.poisson_upper(0) == pytest.approx(-math.log(0.05), abs=1e-6)
    assert bd.rate_upper_per_hour(0, 15 * 60) == 11.98      # M212 reports 12.0 / h
    assert bd.poisson_upper(1) == pytest.approx(4.7439, abs=1e-3)
    assert bd.poisson_upper(5) == pytest.approx(10.5130, abs=1e-3)
    assert bd.rate_upper_per_hour(0, 0) is None
    with pytest.raises(ValueError):
        bd.poisson_upper(-1)


# ------------------------------------------------------------------ clip scheduling and isolation timing


def test_clip_deadline_as_bench_charades():
    for n in (1.833, 4.0, 5.333, 13.333):
        assert bd.clip_deadline_s(n) == pytest.approx(bc.run_seconds({"length_s": n}, None, 4.0, 2.0))
    assert bd.clip_deadline_s(1.0) == 4.0 + 2.0 + bc.TAIL_S


def test_clip_timeline_orders_and_gaps():
    tl = bd.clip_timeline([5.0, 2.0], gap_s=2.0, plan_s=1.0, drain_s=2.0, reset_s=1.0)
    assert tl[0] == {"start_s": 0.0, "push_s": 4.0, "last_frame_s": 9.0, "deadline_s": 4.0 + 5.0 + 2.0 + bc.TAIL_S,
                     "done_s": 4.0 + 5.0 + 2.0 + bc.TAIL_S + 2.0}
    assert tl[1]["start_s"] == tl[0]["done_s"]
    for a, b in itertools.pairwise(tl):
        assert b["push_s"] - a["deadline_s"] >= 2.0 + 2.0     # drain + gap: no frame of one clip near the next one's windows
    for x in tl:
        assert x["start_s"] < x["push_s"] < x["last_frame_s"] < x["deadline_s"] <= x["done_s"]
    assert bd.clip_timeline([]) == []


# ------------------------------------------------------------------ push-stream time -> clip time


def test_assign_and_clip_time():
    spans = [(100.0, 112.0), (120.0, 128.0)]
    per, outside = bd.assign([101.0, 119.0, 112.0, 125.5, 99.0, 130.0], spans)
    assert per == [[101.0, 112.0], [125.5]] and outside == [99.0, 119.0, 130.0]
    assert bd.to_clip_time([101.0, 112.0], 100.0) == [1.0, 12.0]


def test_clip_row_maps_to_clip_time_and_scores_like_m210():
    pair = {"video": "fall-01-cam0", "rule": "fall", "label": "pos", "length_s": 5.333, "intervals": [[0.0, 5.333]]}
    span = (200.0, 212.0)
    wins = [{"end": 198.0, "seconds": 9.0}, {"end": 202.0, "seconds": 0.1}, {"end": 204.0, "seconds": 0.2},
            {"end": 206.5, "seconds": 0.3}, {"end": 214.0, "seconds": 9.0}]
    row = bd.clip_row(pair, span, [204.0, 208.0], wins, 5.3, {"gpu_mib_peak": 30000.0})
    assert row["alerts"] == [4.0, 8.0] and row["alerts_inside_clip"] == 1 and row["alerts_after_clip"] == 1
    assert row["ticks_s"] == [0.1, 0.2, 0.3] and row["last_end"] == 6.5 and row["window_ends_s"] == [2.0, 4.0, 6.5]
    neg = {"video": "adl-01-cam0", "rule": "fall", "label": "neg", "length_s": 5.0, "intervals": []}
    nrow = bd.clip_row(neg, (300.0, 310.0), [303.0], [{"end": 304.0, "seconds": 0.1}], None)
    the_set = {"name": "t", "scoring": {"before_s": 1.0, "after_s": 2.0}, "pairs": [pair, neg]}
    t = bc.totals([row, nrow], the_set)
    assert t["caught"] == 1 and t["pos"] == 1 and t["neg_alert"] == 1 and t["false"] == 1 + 1     # 8.0 > 5.333 + 2 is false
    s = bd.urfd_summary([row, nrow], the_set, "sha", between=2)
    assert s["alerts_inside_clip"] == 2 and s["alerts_after_clip"] == 1 and s["alerts_between_clips"] == 2
    assert s["caught_ci95"] == bc.wilson(1, 1) and s["false_per_min"] == pytest.approx(2 / ((5.333 + 5.0) / 60))


def test_clip_row_without_window_is_unscored():
    pair = {"video": "v", "rule": "fall", "label": "neg", "length_s": 2.0, "intervals": []}
    row = bd.clip_row(pair, (10.0, 15.0), [], [], 2.0)
    assert row["last_end"] is None and bc.unscored(row)


# ------------------------------------------------------------------ counters


def test_activity_and_frames_delta():
    before = {"mv2": {"scene": {"done": 2, "periods": 3}, "keyframe_timer": {"taken": 10}, "keyframes": {"added": 10}},
              "captions": {"done": 1}, "memory": None}
    after = {"mv2": {"scene": {"done": 7, "periods": 9}, "keyframe_timer": {"taken": 40, "embedded": 30},
                     "keyframes": {"added": 40, "written": 35}},
             "captions": {"done": 4, "attempted": 5, "appearance": {"done": 2}}, "memory": {"records": 12, "scenes": 5}}
    a = bd.activity(before, after)
    assert a["scene_captions_done"] == 5 and a["keyframes_taken"] == 30 and a["person_captions_done"] == 3
    assert a["keyframes_embedded"] == 30 and a["appearance_captions_done"] == 2 and a["memory_records"] == 12
    assert bd.activity({}, {"mv2": None, "captions": None, "memory": None})["scene_captions_done"] is None
    f = bd.frames_delta({"received": 5, "replaced": 1}, {"received": 105, "replaced": 3, "dropped_order": 1, "decode_errors": 0})
    assert f == {"received": 100, "dropped": 3, "replaced": 2, "dropped_order": 1, "decode_errors": 0}


def test_idle_summary_fields():
    s = bd.idle_summary(["falls"], 900.0, [], [0.1, 0.12, 0.2], 29000.0, {"dropped": 0}, {"scene_captions_done": 3}, True)
    assert s["false_alerts"] == 0 and s["poisson_upper_per_hour"] == 11.98 and s["tts_loaded"] is True
    assert s["tick_p50_s"] == 0.12 and s["ticks"] == 3 and s["stream_min"] == 15.0
    assert all(k in s for k in bd.IDLE_KEYS)


# ------------------------------------------------------------------ summary schema and plan


def test_summary_schema():
    assert set(bd.summary_problems({})) >= set(bd.SUMMARY_KEYS)
    s = {k: None for k in bd.SUMMARY_KEYS} | {"deployed": {k: 1 for k in bd.DEPLOYED_KEYS},
                                              "idle": {k: 1 for k in bd.IDLE_KEYS}, "urfd": {"error": "x"}}
    assert bd.summary_problems(s) == []
    s["idle"].pop("frames")
    assert bd.summary_problems(s) == ["idle.frames"]


def test_plan_full_set_and_estimate():
    pl = bd.plan(15.0, 0, bd.SET_PATH, MD)
    assert pl["urfd"]["pairs"] == 70 and pl["urfd"]["subset"] == {"pairs": 70, "pos": 30, "neg": 40, "rules": 1}
    assert pl["urfd"]["scoring"] == {"before_s": 1.0, "after_s": 2.0} and pl["urfd"]["video_s"] == pytest.approx(397.9, abs=0.1)
    assert pl["idle"]["rules"] == list(bd.bi.RULES_4) and pl["idle"]["seed"] == 2026 and pl["memory_deploy"] == MD
    e = pl["estimate"]
    assert e["container_s"] > 900 + 397 and e["usd"] == pytest.approx(bc.usd(e["container_s"]), abs=0.01)
    assert e["worst_case_usd"] == round(bc.usd(bd.TIMEOUT_S), 2) and e["container_s"] < bd.TIMEOUT_S
    small = bd.plan(1.0, 4, bd.SET_PATH, MD)
    assert small["urfd"]["pairs"] == 4 and small["estimate"]["container_s"] < e["container_s"]
    json.dumps(pl)


def test_cli_plan_prints_without_modal(capsys):
    bd.main(["plan", "--idle-minutes", "15"])
    out = capsys.readouterr().out
    assert '"pairs": 70' in out and "estimate:" in out
    with pytest.raises(SystemExit):
        bd.main(["run"])
