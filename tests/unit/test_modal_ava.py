"""T115: AVA plan options and the cut skip logic, on a synthetic label directory (no Modal, no network)."""
import importlib.util
import json
import pathlib
import sys

import pytest

_spec = importlib.util.spec_from_file_location("modal_ava", pathlib.Path(__file__).parents[2] / "scripts" / "modal_ava.py")
ava = importlib.util.module_from_spec(_spec)
sys.modules["modal_ava"] = ava
_spec.loader.exec_module(ava)

N_FILMS = 12


def _make_labels(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "labels"
    d.mkdir()
    keys = list(ava.ACTIONS)
    (d / "ava_action_list_v2.2.pbtxt").write_text(
        "".join(f'item {{\n  name: "{k}"\n  label_id: {i + 1}\n}}\n' for i, k in enumerate(keys)))
    films = [f"film{i:02d}" for i in range(N_FILMS)]
    (d / ava.FILE_LIST).write_text("\n".join(f"{f}.mp4" for f in films))
    # each film: persons 1 and 2 present at 902..1000; person 1 does action (film index) at 910..912
    rows = []
    for i, f in enumerate(films):
        for ts in range(902, 1001):
            rows.append(f"{f},{ts},0.1,0.1,0.4,0.9,99,2")
            rows.append(f"{f},{ts},0.5,0.1,0.9,0.9,{(i % len(keys)) + 1 if 910 <= ts <= 912 else 99},1")
    for split in ("val", "train"):
        (d / f"ava_{split}_v2.2.csv").write_text("\n".join(rows))
    return d


@pytest.fixture(scope="module")
def labels(tmp_path_factory):
    return _make_labels(tmp_path_factory.mktemp("ava"))


def test_defaults_match_previous_behaviour(labels):
    old = ava.plan_segments(labels, split="val")[0]
    new = ava.plan_segments(labels, ava.SEED, frozenset(), "val", 40, 4, 2, frozenset())[0]
    assert old == new
    assert 0 < len(old) <= 40
    assert max(sum(1 for s in old if s["film"] == f) for f in {s["film"] for s in old}) <= 2
    # default plan text keeps the old cap wording
    assert "(cap 40)" in ava.plan_text(old, {})


def test_caps_are_options(labels):
    segs = ava.plan_segments(labels, max_total=5, max_per_action=1, max_per_film=1)[0]
    assert len(segs) == 5
    assert len({s["action"] for s in segs}) == 5
    assert len({s["film"] for s in segs}) == 5
    big = ava.plan_segments(labels, max_total=100, max_per_film=2, max_per_action=100)[0]
    assert len(big) > len(ava.plan_segments(labels)[0]) - 1


def test_exclude_films_and_segments(labels, tmp_path):
    base = ava.plan_segments(labels, max_total=6, max_per_film=1)[0]
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    p1.write_text(json.dumps({"segments": base[:3]}))
    p2.write_text(json.dumps({"segments": base[3:]}))
    films, segs = ava.read_exclusions(f"{p1},{p2}", "films")
    assert films == {s["film"] for s in base} and not segs
    out = ava.plan_segments(labels, exclude_films=films)[0]
    assert not {s["film"] for s in out} & films

    films, segs = ava.read_exclusions(str(p1), "segments")
    assert not films and segs == {(s["film"], s["t0"]) for s in base[:3]}
    out = ava.plan_segments(labels, max_total=100, max_per_film=2, max_per_action=100, exclude_segments=segs)[0]
    for s in out:
        assert all(s["film"] != f or abs(s["t0"] - t) >= ava.SEG_S for f, t in segs)
    # segments mode keeps the film available for non-overlapping segments (films mode would drop it)
    cands = [{"film": "f", "t0": t, "person": 1, "action": 1} for t in (902, 910, 914, 930)]
    kept = ava.select_segments(cands, exclude_segments={("f", 902)}, max_per_film=10)
    assert [c["t0"] for c in kept] == [914, 930]
    assert ava.select_segments(cands, exclude_films={"f"}) == []
    with pytest.raises(ValueError):
        ava.read_exclusions(None, "bogus")


def test_build_plan_shape(labels):
    plan, text = ava.build_plan(labels, max_total=3)
    assert plan["split"] == "val" and len(plan["segments"]) == 3 and "(cap 3)" in text
    json.dumps(plan)


def test_pending_segments_skips_finished_clips(tmp_path):
    segs = [{"film": "f", "t0": t} for t in (902, 920, 940, 960)]
    (tmp_path / "f_902.mp4").write_bytes(b"x")
    (tmp_path / "f_902.json").write_text("{}")           # finished
    (tmp_path / "f_920.mp4").write_bytes(b"x")           # no JSON -> redo
    (tmp_path / "f_940.json").write_text("{}")           # no mp4 -> redo
    (tmp_path / "f_960.mp4").write_bytes(b"")
    (tmp_path / "f_960.json").write_text("{}")           # empty mp4 -> redo
    assert [s["t0"] for s in ava.pending_segments(segs, tmp_path)] == [920, 940, 960]


def test_phrase_for_prefix_note_and_fallback():
    pm = {"_note": "ignored", "sit": "is sitting", "carry/hold": "is holding"}
    assert ava.phrase_for("sit", pm) == "is sitting"
    assert ava.phrase_for("carry/hold (an object)", pm) == "is holding"
    assert ava.phrase_for("stand", pm) == ava.ACTIONS["stand"]      # not in the map -> ACTIONS
    assert ava.phrase_for("sit", None) == ava.ACTIONS["sit"]
    with pytest.raises(ValueError):
        ava.phrase_for("_note", {"_note": "x"})


def _kf(spec):
    """{ts: {pid: {"box": ..., "acts": set}}} from {ts: {pid: acts}}."""
    return {ts: {pid: {"box": [0.1, 0.1, 0.4, 0.9], "acts": set(a)} for pid, a in people.items()} for ts, people in spec.items()}


def _train_film(acts_of):
    """Window 902..913, persons 1 and 2; acts_of(ts, pid) -> set of action ids."""
    return _kf({ts: {pid: acts_of(ts, pid) for pid in (1, 2)} for ts in range(902, 914)})


def test_train_sampler_finds_what_eval_rejects():
    import random
    actions = {7: "sits down"}
    # action from the first second, both people do it: the eval rules reject this
    kf = _train_film(lambda ts, pid: {7} if ts <= 906 else set())
    assert ava.find_segments("f", kf, actions) == []
    got = ava.find_segments_train("f", kf, actions, random.Random(1))
    assert len(got) == 1
    g = got[0]
    assert (g["film"], g["t0"], g["action"], g["first"], g["last"]) == ("f", 902, 7, 0, 4)
    assert g["person"] in (1, 2)


def test_train_sampler_window_rules():
    import random
    actions = {1: "x"}
    rng = random.Random(0)
    five = _kf({ts: {p: ({1} if p == 1 else set()) for p in range(5)} for ts in range(902, 914)})
    assert ava.find_segments_train("f", five, actions, rng) == []            # 5 people
    gap = _train_film(lambda ts, pid: {1})
    del gap[905]
    assert ava.find_segments_train("f", gap, actions, rng) == []             # a missing keyframe
    none = _train_film(lambda ts, pid: set())
    assert ava.find_segments_train("f", none, actions, rng) == []            # nobody acts


def test_train_sampler_deterministic_by_seed(labels):
    kw = {"sampler": "train", "max_total": 100, "max_per_action": 100, "max_per_film": 100}
    a = ava.plan_segments(labels, seed=3, **kw)[0]
    b = ava.plan_segments(labels, seed=3, **kw)[0]
    assert a == b and a
    assert all(s["t0"] == 902 for s in a)          # non-overlapping 12 s windows from KF_FIRST
    with pytest.raises(ValueError):
        ava.plan_segments(labels, sampler="nope")
    assert ava.plan_segments(labels)[0] == ava.plan_segments(labels, sampler="eval")[0]


def test_train_sampler_pair_choice_depends_on_rng():
    import random
    kf = _train_film(lambda ts, pid: {1, 2, 3})
    acts = {1: "a", 2: "b", 3: "c"}
    picks = {(g["person"], g["action"]) for s in range(30) for g in ava.find_segments_train("f", kf, acts, random.Random(s))}
    assert len(picks) > 1
