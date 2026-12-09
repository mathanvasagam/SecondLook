"""T95: AVA segment selection on a synthetic label table, and alert scoring on synthetic alerts. No model, no network."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import ava_person_eval as E
import modal_ava as M

PBTXT = "".join(f'label {{\n  name: "{k}"\n  label_id: {i}\n  label_type: PERSON_MOVEMENT\n}}\n'
                for i, k in enumerate(M.ACTIONS, start=1))
IDS = {k: i for i, k in enumerate(M.ACTIONS, start=1)}
DANCE, STAND = IDS["dance"], IDS["stand"]
BOX = "0.1,0.1,0.3,0.9"


def table(film="f1", t0=1000, people=(1, 2), target=1, action=DANCE, run=(5, 6, 7), others=(), n=12, extra=()):
    """CSV rows: every keyframe has `people`; the target does `action` at keyframes `run`; `others` = (pid, k) also do it."""
    rows = []
    for k in range(n):
        for p in people:
            rows.append(f"{film},{t0 + k},{BOX},{STAND},{p}")
            if (p == target and k in run) or (p, k) in others:
                rows.append(f"{film},{t0 + k},{BOX},{action},{p}")
    rows += list(extra)
    return "\n".join(rows)


def cands(text, film="f1"):
    films = M.load_rows(text)
    return M.find_segments(film, films[film], M.target_actions(M.parse_label_map(PBTXT)))


def test_label_map_and_actions():
    lm = M.parse_label_map(PBTXT)
    assert lm[DANCE] == "dance" and len(M.target_actions(lm)) == len(M.ACTIONS)


def test_clean_segment_is_found():
    c = [x for x in cands(table()) if x["action"] == DANCE]
    assert {(x["t0"], x["person"], x["first"], x["last"]) for x in c} == {(1000, 1, 5, 7)}


def test_rejects_other_person_doing_it():
    assert not [x for x in cands(table(others=[(2, 9)])) if x["action"] == DANCE]


def test_rejects_wrong_run_length_start_and_gaps():
    assert not [x for x in cands(table(run=(5,))) if x["action"] == DANCE]          # 1 s
    assert not [x for x in cands(table(run=tuple(range(4, 11)))) if x["action"] == DANCE]  # 7 s
    assert not [x for x in cands(table(run=(2, 3, 4))) if x["action"] == DANCE]     # starts before keyframe 4
    assert not [x for x in cands(table(run=(5, 6, 8, 9))) if x["action"] == DANCE]  # not contiguous


def test_rejects_wrong_people_count_or_missing_keyframe():
    assert not cands(table(people=(1,)))
    assert not cands(table(people=(1, 2, 3, 4, 5)))
    assert not cands(table(n=11))      # a keyframe is missing
    one_missing = table().replace(f"f1,1003,{BOX},{STAND},2\n", "")
    assert not cands(one_missing)      # only one person labelled at one keyframe


def test_selection_caps_and_is_deterministic():
    text = "\n".join(table(film=f"f{i}", t0=t0) for i in range(30) for t0 in (1000, 1020, 1040))
    films = M.load_rows(text)
    am = M.target_actions(M.parse_label_map(PBTXT))
    allc = [c for f in sorted(films) for c in M.find_segments(f, films[f], am)]
    sel = M.select_segments(allc)
    assert sel == M.select_segments(list(reversed(allc)))
    assert len(sel) <= M.MAX_SEGMENTS
    assert max(sum(s["film"] == f for s in sel) for f in films) <= M.MAX_PER_FILM
    assert all(sum(s["action"] == a for s in sel) <= M.MAX_PER_ACTION for a in am)
    for f in films:
        t = [s["t0"] for s in sel if s["film"] == f]
        assert all(abs(a - b) >= M.SEG_S for a in t for b in t if a != b)


def test_clip_gt_boxes_in_pixels():
    films = M.load_rows(table())
    lm = M.parse_label_map(PBTXT)
    seg = next(x for x in cands(table()) if x["action"] == DANCE)
    gt = M.clip_gt(seg, films["f1"], lm, M.target_actions(lm), 640, 360)
    assert gt["target"]["start"] == 4.5 and gt["target"]["end"] == 7.5 and gt["target"]["phrase"] == "dances"
    assert gt["keyframes"][0]["persons"][0]["box"] == [64.0, 36.0, 192.0, 324.0]
    assert "dance" in next(p for p in gt["keyframes"][6]["persons"] if p["id"] == 1)["actions"]


# ---------------------------------------------------------------- scoring

def gt_clip():
    box1, box2 = [100.0, 50.0, 200.0, 300.0], [400.0, 50.0, 500.0, 300.0]
    kfs = [{"t": k, "persons": [{"id": 1, "box": [v + 10 * k * (i % 2 == 0) for i, v in enumerate(box1)],
                                 "actions": ["dance"] if 5 <= k <= 7 else ["stand"]},
                                {"id": 2, "box": box2, "actions": ["stand"] if k != 11 else ["dance"]}]} for k in range(12)]
    return {"duration": 12, "target": {"person": 1, "action": "dance", "phrase": "dances", "start": 4.5, "end": 7.5}, "keyframes": kfs}


def test_classify_alert():
    gt = gt_clip()
    assert E.classify_alert(6.0, gt) == "right"
    assert E.classify_alert(8.4, gt) == "right"        # +1 s slack
    assert E.classify_alert(8.6, gt) == "false"
    assert E.classify_alert(10.2, gt) == "other_person"    # person 2 dances at keyframe 11
    assert E.classify_alert(2.0, gt) == "false"


def test_gt_box_interpolates():
    gt = gt_clip()
    b = E.gt_box_at(gt, 2.5)
    assert abs(b[0] - (100 + 25)) < 1e-6 and b[1] == 50.0


def test_identity_at():
    gt = gt_clip()
    good = E.gt_box_at(gt, 6.0)
    rows = [{"header": True}, {"t": 5.9, "box": good, "person": "P1"}]
    assert E.identity_at(6.0, rows, gt) == "right"
    assert E.identity_at(6.0, [{"t": 5.9, "box": [400.0, 50.0, 500.0, 300.0]}], gt) == "wrong"
    assert E.identity_at(6.0, [{"t": 5.9, "box": None}], gt) == "nobox"
    assert E.identity_at(9.0, rows, gt) == "nobox"      # nearest row is 3 s away
    assert E.identity_at(6.0, [], gt) == "nobox"


def test_score_and_totals():
    gt = gt_clip()
    rows = [{"t": 6.0, "box": E.gt_box_at(gt, 6.0)}, {"t": 2.0, "box": [400.0, 50.0, 500.0, 300.0]}]
    s = E.score_clip([2.0, 6.0, 10.0], gt, rows)
    assert (s["right"], s["false"], s["other_person"], s["hit"]) == (1, 1, 1, True)
    assert abs(s["false_per_min"] - 2 / 0.2) < 1e-9
    assert s["identity"] == {"right": 1, "wrong": 1, "nobox": 1} and s["identity_right_alerts"] == 1
    miss = E.score_clip([], gt, [])
    assert miss["hit"] is False and miss["false_per_min"] == 0
    tot = E.totals([s, miss, {"failed": "x"}])
    assert tot["clips"] == 3 and tot["failed"] == 1 and tot["hits"] == 1 and tot["hit_rate"] == 0.5
    assert abs(tot["false_per_min"] - 2 / 0.4) < 1e-9 and tot["identity_rate"] == 0.5


# ---------------------------------------------------------------- T96 focus_other

def gt_three():
    """P1 target dances 5-7; P2 small, never dances; P3 large, never dances; P4 larger but missing at keyframe 3."""
    def box(w, x=100.0):
        return [x, 50.0, x + w, 50.0 + 2 * w]
    kfs = []
    for k in range(12):
        ps = [{"id": 1, "box": box(100), "actions": ["dance"] if 5 <= k <= 7 else ["stand"]},
              {"id": 2, "box": box(50), "actions": ["stand"]}, {"id": 3, "box": box(80, 400.0), "actions": ["stand"]}]
        if k != 3:
            ps.append({"id": 4, "box": box(120), "actions": ["stand"]})
        kfs.append({"t": k, "persons": ps})
    return {"duration": 12, "target": {"person": 1, "action": "dance", "phrase": "dances", "start": 4.5, "end": 7.5},
            "keyframes": kfs}


def test_choose_other_largest_complete_non_actor():
    assert E.choose_other(gt_three()) == 3          # 4 is larger but not labelled at every keyframe
    gt = gt_three()
    gt["keyframes"][9]["persons"][2]["actions"].append("dance")     # 3 dances once -> excluded; 2 remains
    assert E.choose_other(gt) == 2


def test_choose_other_none():
    gt = gt_three()
    gt["keyframes"] = [{"t": kf["t"], "persons": kf["persons"][:1]} for kf in gt["keyframes"]]
    assert E.choose_other(gt) is None


def test_score_other_and_totals():
    gt = gt_three()
    rows = [{"t": 6.0, "box": E.gt_box_at(gt, 6.0, 3), "person": "P1"},
            {"t": 10.0, "box": E.gt_box_at(gt, 10.0), "person": "P1"}]
    s = E.score_other([6.0, 10.0, 2.0], gt, 3, rows)
    assert s["alerts"] == 3 and s["any_alert"] and s["during_target"] == 1       # only t=6 is in 3.5..8.5
    assert s["identity"] == {"right": 1, "wrong": 1, "nobox": 1}
    quiet = E.score_other([], gt, 3, [])
    assert not quiet["any_alert"] and quiet["during_target"] == 0
    t = E.other_totals([s, quiet, {"skipped": "x"}, {"failed": "y"}])
    assert (t["clips"], t["ran"], t["skipped"], t["failed"]) == (4, 2, 1, 1)
    assert (t["clips_with_alert"], t["alerts"], t["during_target"]) == (1, 3, 1)
    assert t["identity"]["right"] == 1


def test_report_with_only_focus_other():
    gt = gt_three()
    r = {"clip": "c", "action": "dance", "focus_other": E.score_other([6.0], gt, 3, [])}
    md = E.report_md([r], {"focus_other": E.other_totals([r["focus_other"]])})
    assert "## focus_other" in md and "| dance | 1 | - | - | 1 in 1 clips | - | - |" in md


def test_score_pair_labels_and_windows():
    gt = gt_clip()      # target person 1 dances 4.5..7.5; person 2 is the other
    rows = [{"t": 6.0, "box": E.gt_box_at(gt, 6.0, 1), "person": "P2"}, {"t": 6.0, "box": E.gt_box_at(gt, 6.0, 2), "person": "P1"}]
    # target = P2 (odd clip): P2 alerts at 6.0 (right) and 11.0 (false); P1 alerts at 6.2 (wrong person, during target)
    al = [(6.0, "P2"), (6.2, "P1"), (11.0, "P2")]
    s = E.score_pair(al, gt, "P2", "P1", 2, rows)
    assert (s["right"], s["false"], s["wrong_person"], s["wrong_during_target"]) == (1, 1, 1, 1)
    assert s["hit"] and s["any_wrong"] and s["both_windows"] == 1 and s["alerts"] == 3
    assert s["identity"]["right"] == 2 and s["identity"]["nobox"] == 1        # the t=11 alert has no trace row near it
    quiet = E.score_pair([(6.0, "P1")], gt, "P1", "P2", 2, [])
    assert quiet["hit"] and not quiet["any_wrong"] and quiet["both_windows"] == 0
    t = E.pair_totals([s, quiet, {"skipped": "x"}, {"failed": "y"}])
    assert (t["clips"], t["ran"], t["skipped"], t["failed"], t["hits"]) == (4, 2, 1, 1, 2)
    assert (t["wrong_person"], t["wrong_during_target"], t["clips_with_wrong"], t["both_windows"]) == (1, 1, 1, 1)


def test_report_with_pair():
    gt = gt_clip()
    r = {"clip": "c", "action": "dance", "pair": E.score_pair([(6.0, "P1"), (6.1, "P2")], gt, "P1", "P2", 2, [])}
    md = E.report_md([r], {"pair": E.pair_totals([r["pair"]])})
    assert "## pair" in md and "windows with alerts for both people 1" in md and "| dance | 1 | - | - | - | 1/1 | 1 in 1 clips |" in md


def test_report_with_skipped_clips_only():
    r = {"clip": "c", "action": "dance", "person": 1, "pair": {"skipped": "no other"}, "focus_other": {"skipped": "x"}}
    md = E.report_md([r], {"pair": E.pair_totals([r["pair"]]), "focus_other": E.other_totals([r["focus_other"]])})
    assert "skipped" in md


def test_plan_excludes_films_and_takes_a_seed():
    text = table("fa") + "\n" + table("fb")
    cs = cands(text, "fa") + cands(text, "fb")
    assert {c["film"] for c in M.select_segments(cs)} == {"fa", "fb"}
    assert {c["film"] for c in M.select_segments(cs, 2, {"fa"})} == {"fb"}


def test_plan_split_train_reads_train_csv(tmp_path):
    """T98: --split train reads ava_train_v2.2.csv (not the val csv), its own excluded-timestamps file, and --exclude-plan still works."""
    (tmp_path / "ava_action_list_v2.2.pbtxt").write_text(PBTXT)
    (tmp_path / "ava_val_v2.2.csv").write_text(table("fv"))
    (tmp_path / "ava_train_v2.2.csv").write_text(table("ft") + "\n" + table("ft2", t0=1300))
    (tmp_path / "ava_train_excluded_timestamps_v2.2.csv").write_text("ft2,1305\n")   # ft2's only window has this keyframe
    (tmp_path / M.FILE_LIST).write_text("fv.mkv\nft.mkv\nft2.mkv\n")

    segs, _, _ = M.plan_segments(tmp_path, split="train")
    assert [s["film"] for s in segs] == ["ft"]          # ft2 is dropped by the TRAIN excluded-timestamps file
    assert segs[0]["file"] == "ft.mkv" and segs[0]["url"].endswith("/ft.mkv")
    assert [s["film"] for s in M.plan_segments(tmp_path, split="val")[0]] == ["fv"]    # val csv, no val exclusions
    assert not M.plan_segments(tmp_path, split="train", exclude_films={"ft"})[0]
    with pytest.raises(ValueError):
        M.plan_segments(tmp_path, split="test")

    # CLI: --split train, then a second train run with --exclude-plan on the first plan leaves nothing
    first, second = tmp_path / "dev_plan.json", tmp_path / "dev_plan2.json"
    M.main(["plan", "--labels", str(tmp_path), "--out", str(first), "--split", "train"])
    assert json.loads(first.read_text())["split"] == "train"
    assert [s["film"] for s in json.loads(first.read_text())["segments"]] == ["ft"]
    M.main(["plan", "--labels", str(tmp_path), "--out", str(second), "--split", "train", "--exclude-plan", str(first)])
    assert json.loads(second.read_text())["segments"] == []


def test_target_phrase_uses_map_file(tmp_path):
    g = {"target": {"action": "sit", "phrase": "sits down"}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"_note": "n", "sit": "is sitting"}))
    assert E.target_phrase(g) == "sits down"
    assert E.target_phrase(g, str(p)) == "is sitting"
    assert f"tell me when someone {E.target_phrase(g, str(p))}" == "tell me when someone is sitting"
