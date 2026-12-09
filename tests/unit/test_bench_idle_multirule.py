"""Idle multi-rule benchmark helpers (scripts/bench_idle_multirule.py). No Modal call, no network, no GPU."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "scripts"))      # index 1: a module already imported as bench_charades is kept

import bench_idle_multirule as bi

FOLDERS = {"Kitchen no_action": ["a.mp4", "b.avi"], "Living Watching TV": ["c.MOV", "d.mp4"], "falling down": ["f.mp4"],
           "eating": ["e.mp4"], "cleaning": ["x.mp4"], "no_action_extra": ["y.mp4"]}


def _tree(tmp_path: pathlib.Path) -> pathlib.Path:
    for folder, names in FOLDERS.items():
        d = tmp_path / "idle_full" / "room" / folder
        d.mkdir(parents=True)
        for n in names:
            (d / n).write_bytes(b"x")
        (d / "notes.txt").write_text("not a video")
    return tmp_path


def _probe(path: str) -> float:
    return 10.0


def test_pick_idle_clips_only_idle_folders(tmp_path):
    clips = bi.pick_idle_clips(_tree(tmp_path), 35.0, probe=_probe)
    folders = {c["folder"] for c in clips}
    assert folders <= {"Kitchen no_action", "Living Watching TV"}
    for c in clips:
        assert not any(w in c["path"].lower() for w in ("falling", "eating", "cleaning", "extra"))
    assert {pathlib.Path(c["path"]).name for c in clips} == {"a.mp4", "b.avi", "c.MOV", "d.mp4"}
    assert sum(c["length_s"] for c in clips) >= 35.0
    assert set(clips[0]) == {"path", "folder", "length_s"}


def test_pick_idle_clips_cycles_and_is_deterministic(tmp_path):
    root = _tree(tmp_path)
    clips = bi.pick_idle_clips(root, 95.0, probe=_probe)
    assert len(clips) == 10      # 4 clips of 10 s, cycled to reach 95 s
    assert [c["path"] for c in clips[4:8]] == [c["path"] for c in clips[:4]]
    assert clips == bi.pick_idle_clips(root, 95.0, probe=_probe)
    other = [c["path"] for c in bi.pick_idle_clips(root, 95.0, seed=1, probe=_probe)]
    assert sorted(other[:4]) == sorted(c["path"] for c in clips[:4])


def test_pick_idle_clips_skips_unreadable_and_rejects_empty(tmp_path):
    root = _tree(tmp_path)
    clips = bi.pick_idle_clips(root, 5.0, probe=lambda p: None if p.endswith("a.mp4") else 10.0)
    assert all(not c["path"].endswith("a.mp4") for c in clips)
    with pytest.raises(ValueError):
        bi.pick_idle_clips(root, 5.0, probe=lambda p: None)
    with pytest.raises(ValueError):
        bi.pick_idle_clips(tmp_path / "empty", 5.0, probe=_probe)


def test_build_rule_sets():
    s = bi.build_rule_sets()
    assert {k: len(v) for k, v in s.items()} == {"1_rule": 1, "4_rules": 4, "8_rules": 8}
    assert s["1_rule"] == ["falls"]
    assert s["4_rules"] == ["falls", "drinks from a cup, glass or bottle", "smokes", "opens a door"]
    assert s["8_rules"][:4] == s["4_rules"]
    assert s["8_rules"][4:] == ["eats something", "turns on a light", "is holding a phone", "puts on shoes"]


def test_summarize_idle_run():
    ticks = [float(x) for x in range(1, 21)]      # 1..20
    s = bi.summarize_idle_run("live_4rules_idle", bi.RULES_4, 1800.0, [{"t": 5.0}, {"t": 9.0}, {"t": 70.0}], ticks, 9000.0)
    assert s["false_alerts"] == 3
    assert s["false_alerts_per_hour"] == 6.0
    assert s["tick_p50_s"] == 10.0
    assert s["tick_p95_s"] == 19.0
    assert s["ticks"] == 20 and s["stream_min"] == 30.0 and s["rules_count"] == 4 and s["gpu_mib_peak"] == 9000.0


def test_summarize_idle_run_empty():
    s = bi.summarize_idle_run("x", ["falls"], 0.0, [], [], None)
    assert s["false_alerts_per_hour"] == 0.0
    assert s["tick_p50_s"] is None and s["tick_p95_s"] is None and s["ticks"] == 0


def test_arm_argv_push_source():
    live = ["--confirm", "inproc"]
    a = bi.arm_argv(live, False, 180.0)
    assert a[a.index("--source") + 1] == "push"
    assert "--no-web" in a and a[a.index("--max-seconds") + 1] == "190.0"
    assert "--focus-sam" not in a
    b = bi.arm_argv(live, True, 180.0)
    assert b[b.index("--focus-sam") + 1] == "off"
    assert b[len(live):len(live) + 2] == ["--confirm", "off"]      # after the live options: the later value wins


def test_arm_argv_parses_with_run_watch():
    import run_watch
    a = run_watch.make_parser().parse_args(bi.arm_argv([], True, 60.0))
    assert a.source == "push" and a.max_seconds == 70.0 and a.no_web


def test_plan_dry_run():
    p = bi.plan(30.0, 3.0)
    assert [x["label"] for x in p["arms"]] == ["live_4rules_idle", "proposer_only_4rules_idle", "scale_1rule", "scale_4rules",
                                               "scale_8rules"]
    assert [x["stream_s"] for x in p["arms"]] == [1800.0, 1800.0, 180.0, 180.0, 180.0]
    assert p["arms"][1]["confirm_off"] and not p["arms"][0]["confirm_off"]
    assert p["estimate"]["container_s"] < bi.TIMEOUT_S
    assert p["estimate"]["usd"] > 0
    assert "live_4rules_idle" in bi.summary_table([bi.summarize_idle_run("live_4rules_idle", bi.RULES_4, 60.0, [], [1.0], None)])


def test_arm_argv_need_yes():
    assert "--need-yes" not in bi.arm_argv([], True, 60.0)
    import run_watch
    a = run_watch.make_parser().parse_args(bi.arm_argv(["--confirm", "modal"], True, 60.0, need_yes=1))
    assert a.need_yes == 1 and a.confirm == "off" and a.focus_sam == "off" and a.source == "push"


def test_arm_set_proposer_only_n1():
    a = bi.arms(15.0, 2.0, "proposer_only_n1")
    assert a == [{"label": "proposer_only_n1_4rules_idle", "stream_s": 900.0, "rules": "4_rules", "confirm_off": True,
                  "need_yes": 1, "warm": True}]
    p = bi.plan(15.0, 2.0, "proposer_only_n1")
    assert p["arm_set"] == "proposer_only_n1" and len(p["arms"]) == 1 and p["arms"][0]["need_yes"] == 1
    assert p["estimate"]["container_s"] < bi.plan(15.0, 2.0)["estimate"]["container_s"]
    with pytest.raises(ValueError):
        bi.arms(15.0, 2.0, "nope")


def test_default_arm_set_unchanged():
    a = bi.arms(30.0, 3.0)
    assert all(x["need_yes"] is None for x in a)
    assert [x["warm"] for x in a] == [True, False, False, False, False]
    assert bi.arms(30.0, 3.0, "default") == a
