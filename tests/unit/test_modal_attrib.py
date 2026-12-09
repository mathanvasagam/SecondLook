"""T99: pure helpers of scripts/modal_attrib.py on synthetic data. No GPU, no Modal, no network."""
import ast
import itertools
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_attrib as A


def gt(start=5.5, end=7.5, duration=12.0):
    def kf(t, b1, b2):
        return {"t": t, "persons": [{"id": 1, "box": b1, "actions": ["x"]}, {"id": 2, "box": b2, "actions": []}]}
    return {"duration": duration, "target": {"person": 1, "action": "x", "phrase": "dances", "start": start, "end": end},
            "keyframes": [kf(0, [0, 0, 100, 200], [300, 0, 400, 100]), kf(1, [10, 20, 110, 220], [300, 0, 400, 100]),
                          kf(2, [10, 20, 110, 220], [300, 0, 400, 100])]}


def test_box_interpolation():
    g = gt()
    assert A.person_box(g, 1, 0.5) == pytest.approx([5, 10, 105, 210])
    assert A.person_box(g, 1, 0.0) == [0, 0, 100, 200]
    assert A.person_box(g, 1, 99) == [10, 20, 110, 220]      # held outside the keyframes
    assert A.person_box(g, 7, 1.0) is None


def test_other_person():
    assert A.other_person(gt()) == 2


def test_window_times():
    ts = A.window_times(8.0, 12.0)
    assert len(ts) == 8 and ts[0] == pytest.approx(4.0) and ts[-1] == pytest.approx(8.0)
    assert all(b > a for a, b in itertools.pairwise(ts))
    early = A.window_times(1.0, 12.0)
    assert early[0] == 0.0 and min(early) >= 0.0
    assert max(A.window_times(11.5, 12.0)) <= 12.0


def test_probe_times():
    p = A.probe_times(gt(5.5, 7.5))
    assert p["pos"] == 6.5     # start - 2 = 3.5 < 4 (window would clamp at 0): the after side is used
    assert p["neg_side"] == "after" and p["neg"] == pytest.approx(9.5)
    p = A.probe_times(gt(7.0, 8.0))
    assert p["neg_side"] == "before" and p["neg"] == pytest.approx(5.0)
    p = A.probe_times(gt(4.0, 11.0))                            # after: 13 > 12; before: 2.0 >= 2 -> clamped window
    assert p["neg_side"] == "before" and p["neg"] == pytest.approx(2.0)
    p = A.probe_times(gt(3.0, 11.5))
    assert p["neg"] is None and p["neg_side"] is None
    for g in (gt(5.5, 7.5), gt(7.0, 8.0), gt(4.0, 11.0)):
        pr = A.probe_times(g)
        t = g["target"]
        assert pr["neg"] <= t["start"] - 2 or pr["neg"] >= t["end"] + 2


def test_crop_geometry():
    x1, y1, x2, y2 = A.crop_box([100, 100, 200, 300], 640, 360)
    assert (x1, x2) == (60, 240) and y1 == 20 and y2 == 360        # 1.8 x, clipped at the frame
    assert A.crop_box([0, 0, 10, 10], 640, 360)[:2] == (0, 0)
    x1, y1, x2, y2 = A.crop_box([639, 359, 640, 360], 640, 360)
    assert x2 > x1 and y2 > y1
    assert A.fit_long_side(180, 360) == (224, 448)
    assert A.fit_long_side(640, 360) == (448, 252)


def test_question_and_pyes():
    assert "outlined" in A.question("outline", "dances") and "centre" in A.question("crop", "dances")
    assert "this person dances in this interval" in A.question("crop", "dances")
    assert A.p_yes([0.0, 0.0, 0.0]) == pytest.approx(0.5)
    assert A.p_yes([1000.0, 0.0, 0.0]) == pytest.approx(1.0)       # no overflow


def test_stats():
    assert A.percentile([1, 2, 3, 4], 50) == 2 and A.percentile([1, 2, 3, 4], 95) == 4 and A.percentile([], 50) is None
    assert A.auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and A.auc([0.5], [0.5]) == 0.5 and A.auc([], [1]) is None


def row(clip, time, person, p, view="outline", s=1.0):
    return {"clip": clip, "time": time, "person": person, "view": view, "p_yes": p, "seconds": s}


def test_summarize():
    rows = [row("a", "pos", "actor", 0.9), row("a", "pos", "other", 0.2), row("a", "neg", "actor", 0.1),
            row("b", "pos", "actor", 0.4), row("b", "pos", "other", 0.6), row("b", "neg", "actor", 0.7),
            row("c", "pos", "actor", 0.8), row("c", "pos", "other", 0.8),
            row("a", "pos", "actor", 0.5, view="crop", s=9.0)]
    s = A.summarize(rows, warmup=3)
    v = s["views"]["outline"]
    assert v["hit"] == pytest.approx(2 / 3) and v["wrong_person"] == pytest.approx(2 / 3) and v["false_alarm"] == 0.5
    assert v["pairs"] == 3 and v["pair_right"] == 1
    assert v["auc_actor_vs_other"] == pytest.approx(6.5 / 9)      # pooled Mann-Whitney over all actor/other pairs
    assert s["views"]["crop"]["hit"] == 1.0 and s["views"]["crop"]["wrong_person"] is None
    assert s["timing"]["calls"] == 9 and s["timing"]["warm_calls"] == 6 and s["timing"]["p95_s"] == 9.0


def test_plan_numbers():
    assert A.calls_per_model(40) == (480, 240)
    assert A.TIMEOUT_S == 1500
    assert 0.5 < A.worst_case_usd() < 0.7


def test_who_helpers():
    assert [A.actor_letter(i) for i in range(4)] == ["A", "B", "A", "B"]
    assert A.choice_of([0.1, 2.0, 1.0]) == "B"
    q = A.who_question("walk")
    assert "P1" in q and "P2" in q and "walk" in q and "C:" in q


def test_summarize_who_and_mixed_rows():
    def w(time, choice, al):
        return {"clip": "c", "time": time, "person": "both", "view": "who", "choice": choice, "actor_letter": al,
                "p_yes": None, "seconds": 1.0}
    rows = [w("pos", "A", "A"), w("pos", "A", "B"), w("pos", "C", "A"), w("pos", "B", "B"),
            w("neg", "C", "A"), w("neg", "B", "A")]
    s = A.summarize_who(rows)
    assert (s["n_pos"], s["n_neg"]) == (4, 2)
    assert s["right"] == 0.5 and s["wrong_person"] == 0.25 and s["none"] == 0.25 and s["false_alert"] == 0.5
    full = A.summarize(rows + [row("c", "pos", "actor", 0.9), row("c", "pos", "other", 0.2)])
    assert full["views"]["outline"]["pair_right"] == 1 and "who" not in full["views"] and full["who"]["n_pos"] == 4


def test_import_modal_ava_from_directory(tmp_path, monkeypatch):
    """T120: with scripts/ off sys.path, the helper imports modal_ava from the directory it is given."""
    scripts = str(pathlib.Path(A.__file__).resolve().parent)
    (tmp_path / "modal_ava.py").write_text("MARK = 'from-tmp'\n")
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != scripts])
    saved = sys.modules.pop("modal_ava", None)
    try:
        mod = A._import_modal_ava(str(tmp_path))
        assert mod.MARK == "from-tmp" and pathlib.Path(mod.__file__).parent == tmp_path
        assert sys.path[0] == str(tmp_path)
    finally:
        sys.modules.pop("modal_ava", None)
        if saved is not None:
            sys.modules["modal_ava"] = saved


def test_top_level_imports_are_stdlib_or_modal():
    src = pathlib.Path(A.__file__).read_text()
    allowed = set(sys.stdlib_module_names) | {"modal"}
    for node in ast.parse(src).body:
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module]
        elif isinstance(node, ast.Try):      # the `try: import modal` block
            mods = [a.name for n in node.body if isinstance(n, ast.Import) for a in n.names]
        for m in mods:
            assert m.split(".")[0] in allowed, m


def test_models_listed():
    assert set(A.MODELS) == {"qwen3vl2b", "qwen35_4b", "qwen35_4b_fast", "qwen35_4b_awq", "bac4b", "bac8b"}
    assert A.MODELS["bac4b"][1:3] == ("momentslab/beyond-anonymous-captions", "4b")
    assert A.MODELS["bac8b"] == ("Qwen/Qwen3-VL-8B-Instruct", "momentslab/beyond-anonymous-captions", "8b", "base")
    assert set(A.GPU_DENSE) == set(A.DENSE_MODELS) == {"bac4b", "bac8b"}
    assert A.MODELS["qwen35_4b_awq"][3] == "ct" and A.MODELS["qwen35_4b_fast"][3] == "fast"
    assert "compressed-tensors>=0.15.0" in A.PIP_CT and not any("awq" in x for x in A.PIP_CT + A.PIP_COMMON)


def test_bac_helpers():
    assert A.bac_names(0) == {"actor": "Alex", "other": "Sam"} and A.bac_names(1)["actor"] == "Sam"
    s = A.bac_boxes_string([{"t": 0.0, "boxes": {"Alex": [1, 2, 3, 4], "Sam": [5.4, 6, 7, 8]}}], 448, 252)
    assert "Alex: [1, 2, 3, 4]; Sam: [5, 6, 7, 8]" in s and "448x252" in s
    p = A.bac_prompt("B {input_boxes_string} Q {questions_string} {json}", "BOXES", "sit")
    assert p == "B BOXES Q Q1: Who sit? {json}"
    assert A.parse_bac_answer('{"answers": [{"id": "Q1", "answer": "Sam"}]}') == "Sam"
    assert A.parse_bac_answer('x {"answers": [{"id": "Q1", "answer": "UNIDENTIFIED"}]}') is None
    assert A.parse_bac_answer("Alex, I think") == "Alex" and A.parse_bac_answer("nothing") is None
    assert [A.bac_choice(x) for x in ("Alex", "Sam", None)] == ["A", "B", "C"]


def test_summarize_has_who_bac():
    r = {"clip": "c", "time": "pos", "person": "both", "view": "who_bac", "choice": "A", "actor_letter": "A",
         "p_yes": None, "seconds": 1.0}
    s = A.summarize([r])
    assert s["who_bac"]["right"] == 1.0 and "who_bac" not in s["views"]


def test_assign_faces():
    bodies = {"Alex": [0, 0, 100, 200], "Sam": [300, 0, 400, 200]}
    f_a, f_s = [30, 10, 60, 50, 0.9], [330, 20, 350, 40, 0.8]
    out = A.assign_faces([f_s, f_a], bodies)
    assert out == {"Alex": [30, 10, 60, 50], "Sam": [330, 20, 350, 40]}
    low = [30, 120, 60, 160, 0.9]                                # centre at y=140 > 45% of 200: not a face of Alex
    assert A.assign_faces([low], bodies) == {"Alex": None, "Sam": None}
    outside = [150, 10, 180, 40, 0.9]
    assert A.assign_faces([outside], bodies) == {"Alex": None, "Sam": None}
    big, small = [10, 5, 90, 85, 0.7], [40, 10, 60, 30, 0.95]    # both in Alex: the largest wins, the small one is dropped
    assert A.assign_faces([small, big], bodies)["Alex"] == [10, 5, 90, 85]
    shared = {"P": [0, 0, 100, 200], "Q": [50, 0, 150, 200]}     # one face in both boxes: used by one person only
    out = A.assign_faces([[60, 10, 80, 40, 0.9]], shared)
    assert sorted(v is None for v in out.values()) == [False, True]


def test_face_mode_drops_faceless_persons():
    bodies = {"Alex": [0, 0, 100, 200], "Sam": [300, 0, 400, 200]}
    faces = {"Alex": [30, 10, 60, 50], "Sam": None}
    assert A.bac_frame_boxes("face", bodies, faces) == {"Alex": [30, 10, 60, 50]}
    assert A.bac_frame_boxes("face_or_body", bodies, faces) == {"Alex": [30, 10, 60, 50], "Sam": [300, 0, 400, 200]}
    assert A.bac_frame_boxes("body", bodies, faces) == bodies
    none = {"Alex": None, "Sam": None}
    s = A.bac_boxes_string([{"t": 0.0, "boxes": A.bac_frame_boxes("face", bodies, faces)},
                            {"t": 0.5, "boxes": A.bac_frame_boxes("face", bodies, none)}], 448, 252)
    assert "Alex: [30, 10, 60, 50]" in s and "Sam" not in s and s.rstrip().endswith("none")
    with pytest.raises(ValueError):
        A.bac_frame_boxes("nose", bodies, faces)


def test_modes_share_and_kinds():
    assert A.bac_modes("bac4b") == ("body", "face", "face_or_body") and A.bac_modes("qwen3vl2b") == ("body",)
    assert A.bac_modes("bac4b", "face") == ("face",) and A.bac_modes("qwen35_4b", "face") == ("body",)
    rows = [{"clip": "a", "view": "who_bac_face", "n_face": 8, "slots": 16}, {"clip": "a", "view": "who_bac_face", "n_face": 0, "slots": 16},
            {"clip": "b", "view": "who_bac_face", "n_face": 16, "slots": 16}, {"clip": "a", "view": "who_bac", "n_face": 0, "slots": 16}]
    fs = A.face_share(rows)
    assert fs["per_clip"] == {"a": 0.25, "b": 1.0} and fs["overall"] == pytest.approx(24 / 48)
    assert A.wanted_kinds(["x", "--models", "bac4b,qwen3vl2b"]) == {"base"}
    assert A.wanted_kinds(["--models=qwen35_4b_fast"]) == {"fast"} and A.wanted_kinds([]) == {"base", "ct", "fast"}
    full = [dict(r, time="pos", person="both", choice="A", actor_letter="A", p_yes=None, seconds=1.0) for r in rows]
    s = A.summarize(full)
    assert s["who_bac_face"]["right"] == 1.0 and s["face_share"]["overall"] == pytest.approx(0.5)


# ---- T116: dense per-person scoring

def test_tick_times():
    assert A.tick_times(12.0) == [4.0, 6.0, 8.0, 10.0, 12.0]
    assert A.tick_times(11.9) == [4.0, 6.0, 8.0, 10.0]
    assert A.tick_times(4.0) == [4.0] and A.tick_times(3.9) == []
    assert A.tick_times(8.0, 1.5) == pytest.approx([4.0, 5.5, 7.0])
    assert A.tick_times(5.0, 0.1)[-1] <= 5.0 + 1e-9
    with pytest.raises(ValueError):
        A.tick_times(12.0, 0)


def test_live_window_matches_confirm():
    from secondlook.watch.confirm import attrib_times
    for t in (4.0, 6.5, 12.0):
        assert A.live_times(t) == pytest.approx(attrib_times(t))


def test_overlap_s():
    assert A.overlap_s(8.0, 5.5, 7.5) == pytest.approx(2.0)       # [4, 8] contains the whole interval
    assert A.overlap_s(6.0, 5.5, 7.5) == pytest.approx(0.5)
    assert A.overlap_s(4.0, 5.5, 7.5) == 0.0
    assert A.overlap_s(12.0, 5.5, 7.5) == 0.0                     # [8, 12] is after it
    assert A.overlap_s(9.0, 5.0, 20.0) == pytest.approx(4.0)


def test_dense_people_and_crops():
    g = gt()
    assert A.dense_people(g) == [1, 2]
    for kf in g["keyframes"]:
        kf["persons"] += [{"id": i, "box": [0, 0, 1, 1], "actions": []} for i in (3, 4, 5)]
    assert A.dense_people(g) == [1, 2, 3, 4]                       # target first, at most 4
    assert A.parse_crops("1.6,2.2") == [1.6, 2.2]
    with pytest.raises(ValueError):
        A.parse_crops("0.5")


def test_dense_row_schema():
    g = gt()
    boxes = [[0, 0, 100, 200]] * 6 + [None, None]
    r = A.dense_row("f_10", g, "f", 1, 2, 8.0, 1.6, [2.0, 0.0, 0.0], boxes, 400, 400, 0.12345)
    assert tuple(r) == ("clip", "film", "person", "is_target", "t", "target_t0", "target_t1", "overlap_s", "p_yes", "logit_a",
                        "logit_b", "logit_c", "crop_scale", "box_area_frac", "box_frames", "n_people", "action", "phrase", "forward_s", "view", "model", "phrase_map")
    assert (r["view"], r["model"], r["crop_scale"]) == ("crop", "bac4b", 1.6)
    o = A.dense_row("f_10", g, "f", 1, 2, 8.0, None, [0, 0, 0], boxes, 400, 400, 0, "outline", "bac8b")
    assert (o["view"], o["model"], o["crop_scale"]) == ("outline", "bac8b", None)
    json.dumps(o)
    assert r["is_target"] is True and r["overlap_s"] == pytest.approx(2.0) and r["box_frames"] == 6
    assert r["box_area_frac"] == pytest.approx(100 * 200 / (400 * 400)) and r["phrase"] == "dances" and r["forward_s"] == 0.123
    assert r["p_yes"] == pytest.approx(A.p_yes([2.0, 0.0, 0.0]))
    assert A.dense_row("f_10", g, "f", 2, 2, 8.0, 1.6, [0, 0, 0], [None], 4, 4, 0)["box_area_frac"] == 0.0
    json.dumps(r)


def test_dense_row_phrase_override_and_map_name():
    g = gt()
    r = A.dense_row("f_10", g, "f", 1, 2, 8.0, 1.6, [0, 0, 0], [None], 4, 4, 0)
    assert (r["phrase"], r["phrase_map"]) == ("dances", "")
    r = A.dense_row("f_10", g, "f", 1, 2, 8.0, 1.6, [0, 0, 0], [None], 4, 4, 0, "crop", "bac4b", "is sitting", "ava_phrases_v2.json")
    assert (r["phrase"], r["phrase_map"]) == ("is sitting", "ava_phrases_v2.json")
    json.dumps(r)


def test_dense_summary():
    def r(clip, tgt, ov, p, sc=1.6, view="crop", model="bac4b", action="talk"):
        return {"clip": clip, "is_target": tgt, "overlap_s": ov, "p_yes": p, "crop_scale": sc, "view": view, "model": model,
                "action": action}
    rows = [r("a", True, 2.0, 0.9), r("a", True, 0.5, 0.2), r("a", False, 2.0, 0.1), r("b", True, 1.0, 0.8),
            r("a", True, 2.0, 0.3, 2.2), r("a", False, 0.0, 0.6, 2.2),
            r("a", True, 2.0, 0.95, None, "outline"), r("a", False, 2.0, 0.1, None, "outline", "bac8b")]
    s = A.dense_summary(rows)
    c = s["groups"]["bac4b/crop/1.6"]
    assert (c["rows"], c["n_pos"], c["n_neg"], c["n_target_rows"]) == (4, 2, 2, 3) and c["auc"] == 1.0
    assert s["groups"]["bac4b/crop/2.2"]["auc"] == 0.0 and s["clips"] == 2 and s["rows"] == 8
    assert s["groups"]["bac4b/outline/none"]["auc"] is None and s["groups"]["bac8b/outline/none"]["n_neg"] == 1
    assert c["ceiling"] == {"talk": {"clips": 2, "hit": 2}}              # a: 0.9, b: 0.8 (>= 0.8 counts)
    assert s["groups"]["bac4b/crop/2.2"]["ceiling"] == {"talk": {"clips": 1, "hit": 0}}


def test_dense_views_and_keys():
    assert A.parse_views("crop,outline") == ["crop", "outline"] and A.parse_views("outline") == ["outline"]
    for bad in ("", "crop,crop", "full"):
        with pytest.raises(ValueError):
            A.parse_views(bad)
    assert A.dense_key({"clip": "c"}) == ("c", "bac4b", "crop")
    assert A.dense_key({"clip": "c", "view": "outline", "model": "bac8b"}) == ("c", "bac8b", "outline")


def test_dense_outline_uses_view_images():
    src = pathlib.Path(A.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "run_dense")
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_view_images"]
    assert len(calls) == 1 and calls[0].args[-1].value == "outline"


def test_view_images_outline_shape():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(30)]
    imgs = A._view_images(frames, 10.0, gt(), 1, 8.0, "outline")
    assert len(imgs) == A.N_FRAMES and all(max(i.size) == A.LONG_SIDE for i in imgs)
    assert np.asarray(imgs[0]).sum() > 0                                # the outline was drawn on the black frame


def test_prompt_equals_live(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")          # the module registers its Modal app on import (nothing is run)
    monkeypatch.delitem(sys.modules, "modal_vjlm_confirm", raising=False)
    import modal_vjlm_confirm as L
    for ph in ("dances", "walks with a bag"):
        assert A.question("crop", ph) == L.question("crop", ph)
    assert (A.N_FRAMES, A.WINDOW_S, A.CROP_SCALE, A.LONG_SIDE, A.LETTERS) == (L.N_FRAMES, L.WINDOW_S, L.CROP_SCALE, L.LONG_SIDE, L.LETTERS)
    assert A.p_yes([0.3, 1.0, -2.0]) == L.p_yes([0.3, 1.0, -2.0])
    assert A.crop_box([100, 100, 200, 300], 640, 360, 2.2) == L.crop_box([100, 100, 200, 300], 640, 360, 2.2)
    assert A.fit_long_side(100, 300) == L.fit_long_side(100, 300)
    assert A.MODELS["bac4b"][:3] == (L.BAC_BASE, L.BAC_ADAPTER, L.BAC_SUB)


def test_resume_safe_rows(tmp_path):
    p = tmp_path / "rows.jsonl"
    assert A.read_rows(p) == []
    A.append_rows(p, [{"clip": "a", "x": 1}, {"clip": "a", "x": 2}])
    A.append_rows(p, [{"clip": "b", "x": 3}])
    assert [r["x"] for r in A.read_rows(p)] == [1, 2, 3]
    with open(p, "a") as fh:
        fh.write('{"clip": "c", "x"')                              # torn line from a crash
    assert [r["clip"] for r in A.read_rows(p)] == ["a", "a", "b"]


def test_dense_plan_and_entry(tmp_path, capsys):
    plan = tmp_path / "p.json"
    plan.write_text(json.dumps({"segments": [{"film": "f", "t0": i} for i in range(3)]}))
    A._dense_plan(str(plan), "1.6,2.2", 2.0)
    out = capsys.readouterr().out
    assert "3 clips" in out and str(A.dense_calls(3)) in out and "worst case" in out
    assert A.dense_calls(1) == 4 * 5 * 2 and 1.0 < A.dense_worst_case_usd() < 2.0
    assert A.wanted_kinds(["scripts/modal_attrib.py::dense_main"]) == set()
