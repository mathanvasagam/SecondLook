import json
import pathlib
import random

import numpy as np

from secondlook.eval import vlmprobe as vp

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAIRS = [{"forward": {"id": "c1", "name": "Opening a door"}, "backward": {"id": "c2", "name": "Closing a door"}},
         {"forward": {"id": "c3", "name": "Opening a box"}, "backward": {"id": "c4", "name": "Closing a box"}}]
ALL = [f"c{i}" for i in range(1, 21)]


def world():
    labels = {"v0": [("c1", 0.0, 10.0), ("c2", 5.0, 10.0), ("c3", 0.0, 6.0), ("c9", 3.0, 8.0)],
              "v1": [("c2", 0.0, 12.0), ("c4", 6.0, 12.0)]}
    return labels, {"v0": 12.0, "v1": 12.0}


def test_direction_exactly_one_side_and_cap():
    labels, lengths = world()
    for seed in range(5):
        its = vp.select_direction(["v0", "v1"], labels, lengths, PAIRS, random.Random(seed))
        assert len(its) <= 4
        for v in ("v0", "v1"):
            assert sum(i["video"] == v for i in its) <= 2
        for i in its:
            f, b = vp.pair_ids(PAIRS[i["pair"]])
            act = vp.active_at(labels[i["video"]], i["t"])
            assert (f in act) != (b in act)
            assert i["label_fwd"] == int(f in act)
            assert i["t"] >= vp.MIN_T


def test_options_never_active_and_held_out():
    labels, lengths = world()
    its = vp.select_options(["v0", "v1"], labels, lengths, ALL, {"c1"}, random.Random(0), 100)
    assert its
    for i in its:
        seen = {c for c, _, _ in labels[i["video"]]}
        right = i["options"][i["answer"]]
        assert right in vp.active_at(labels[i["video"]], i["t"])
        assert not (set(i["options"]) - {right}) & seen
        assert len(set(i["options"])) == 5
        assert i["held_out"] == (right == "c1")
    assert sum(i["video"] == "v0" for i in its) <= 2


def test_verify_and_hard_negatives():
    labels, lengths = world()
    its = vp.select_verify(["v0", "v1"], labels, lengths, ALL, random.Random(0), 10, 10)
    for i in its:
        act = vp.active_at(labels[i["video"]], i["t"])
        seen = {c for c, _, _ in labels[i["video"]]}
        if i["group"] == "pos":
            assert i["class"] in act
        else:
            assert i["class"] not in seen
    a = vp.select_direction(["v0", "v1"], labels, lengths, PAIRS, random.Random(0))
    for h, it in zip(vp.hard_negatives(a, PAIRS), a, strict=True):
        f, b = vp.pair_ids(PAIRS[it["pair"]])
        assert h["class"] == (b if it["label_fwd"] else f)


def test_swap_and_position_bias():
    o = vp.ab_orders(PAIRS[0])
    assert o[0]["phrases"] == ["opening a door", "closing a door"]
    assert o[1]["phrases"] == ["closing a door", "opening a door"] and o[1]["fwd_letter"] == "B"
    # a model that is right in both orders: picks A then B
    good = [{"fwd_letter": "A", "p": [0.9, 0.1]}, {"fwd_letter": "B", "p": [0.2, 0.8]}]
    assert vp.score_direction(good) == (0.9 + 0.8) / 2 and not vp.followed_position(good)
    # always answers A: follows the position
    biased = [{"fwd_letter": "A", "p": [0.9, 0.1]}, {"fwd_letter": "B", "p": [0.9, 0.1]}]
    assert vp.score_direction(biased) == 0.5 and vp.followed_position(biased)


def test_letter_and_yes_no_scoring():
    lg = np.full(20, -10.0)
    lg[3], lg[4] = 2.0, 0.0
    p = vp.letter_probs(lg, [3, 4])
    assert abs(sum(p) - 1) < 1e-9 and p[0] > p[1]
    assert abs(p[0] - 1 / (1 + np.exp(-2.0))) < 1e-9
    lg2 = np.full(20, -10.0)
    lg2[5], lg2[6], lg2[7] = 1.0, 1.0, 1.0
    assert abs(vp.p_yes(lg2, [5, 6], [7]) - 2 / 3) < 1e-9


def test_frame_times():
    for t in (0.5, 2.0, 7.3, 30.0):
        for n in (8, 16):
            ts = vp.frame_times(t, n)
            assert len(ts) == n and max(ts) <= round(t, 2) and min(ts) >= 0
            assert ts == sorted(ts) and ts[-1] == round(t, 2)
            assert ts[0] >= max(0.0, t - 4.0) - 0.01
    assert vp.frame_times(10.0, 8)[0] == 6.0
    assert len(set(vp.frame_times(10.0, 8))) == 8


def test_budget_and_task_order():
    now = [0.0]
    b = vp.Budget(10, clock=lambda: now[0])
    seen = []

    def h(task):
        def f(it):
            seen.append((task, it))
            now[0] += 3.0
        return f

    items = {t: [1, 2, 3] for t in "ABCDE"}
    res = vp.run_tasks(items, {t: h(t) for t in "ABCDE"}, b)
    assert [s[0] for s in seen[:3]] == ["A", "A", "A"]
    assert len(seen) == 4 and seen[3][0] == "C"              # order A, C, ...; stops at 10 s
    assert res["status"]["A"] == "done" and res["status"]["C"] == "time_budget"
    assert res["counts"] == {"A": 3, "C": 1}
    assert res["status"]["B"] == "done" or res["status"]["B"] == "time_budget"


def test_metrics_on_fake_scores():
    rng = np.random.default_rng(0)
    recs = []
    for k in (0, 1):
        for i in range(30):
            for lab in (0, 1):
                p = 0.8 if lab else 0.2
                recs.append({"task": "A", "video": f"v{k}_{i}_{lab}", "t": 3.0, "pair": k, "label_fwd": lab,
                             "orders": [{"fwd_letter": "A", "p": [p, 1 - p]}, {"fwd_letter": "B", "p": [1 - p, p]}]})
    m = vp.metrics_direction(recs, PAIRS, n_boot=20)
    assert m["mean_auroc"] == 1.0 and m["position_bias_share"] == 0.0 and len(m["pairs_used"]) == 2
    assert m["mean_auroc_ci95"] == [1.0, 1.0]
    opt = [{"task": "B", "video": f"v{i}", "options": list("abcde"), "answer": i % 5, "held_out": i % 2 == 0,
            "p": np.eye(5)[i % 5].tolist()} for i in range(40)]
    mo = vp.metrics_options(opt, n_boot=20)
    assert mo["accuracy"] == 1.0 and mo["chance"] == 0.2 and mo["held_out"]["n_items"] == 20
    ver = ([{"group": "pos", "p_yes": float(x)} for x in rng.uniform(0.6, 1, 20)]
           + [{"group": "easy", "p_yes": float(x)} for x in rng.uniform(0, 0.4, 20)]
           + [{"group": "hard", "p_yes": float(x)} for x in rng.uniform(0.6, 1, 20)])
    mv = vp.metrics_verify(ver)
    assert mv["auroc_pos_vs_easy"] == 1.0 and 0.2 < mv["auroc_pos_vs_hard"] < 0.8
    assert mv["yes_rate"]["easy"] == 0.0 and mv["yes_rate"]["pos"] == 1.0


def test_build_items_real_manifests_smoke():
    csv = ROOT / "data" / "charades" / "Charades_v1_all.csv"
    if not csv.exists():
        import pytest
        pytest.skip("Charades csv not on this machine")
    labels, lengths = vp.load_lengths_labels(csv)
    subset = json.loads((ROOT / "assets/manifests/probe_subset.json").read_text())
    pairs = json.loads((ROOT / "assets/manifests/pairs.json").read_text())["direction_pairs"]
    held = json.loads((ROOT / "assets/manifests/heldout_classes.json").read_text())["held_out"]
    ids = sorted(f"c{i:03d}" for i in range(157))
    items = vp.build_items(subset, labels, lengths, pairs, ids, held, limit=4)
    assert len(items["A"]) == 4 and len(items["B"]) == 4 and len(items["D"]) == 4
    assert {i["group"] for i in items["C"]} == {"pos", "easy", "hard"}
    want = vp.wanted_times(items)
    assert all(v in subset["val"] for v in want)


# ------------------------------------------------------------------ T43: batching and the smoke cap (stand-ins)

V = 12


def fake_logits(frames, prompt) -> np.ndarray:
    """Deterministic per-row logits that depend on the frames and the prompt only."""
    seed = (sum(int(f) for f in frames) * 31 + sum(map(ord, prompt))) % 10007
    return np.random.default_rng(seed).normal(size=V)


class FakeBatch:
    def __init__(self, max_rows: int = 10**9):
        self.calls, self.max_rows = [], max_rows

    def __call__(self, rows):
        if len(rows) > self.max_rows:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        self.calls.append(len(rows))
        return [fake_logits(*r) for r in rows]


def rows_mixed():
    out = []
    for i in range(23):
        n = 8 if i % 3 else 16                    # two frame counts: they must not share a batch
        out.append(([i + k for k in range(n)], f"prompt {i}"))
    return out


def test_batched_equals_one_at_a_time():
    rows = rows_mixed()
    single = [fake_logits(*r) for r in rows]
    f = FakeBatch()
    sc = vp.BatchScorer(f, batch=5)
    lgs, secs = sc.score(rows)
    assert len(lgs) == len(rows) == len(secs)
    for a, b in zip(lgs, single, strict=True):      # same order, same numbers
        assert np.array_equal(a, b)
    assert max(f.calls) <= 5 and sum(f.calls) == len(rows)
    assert vp.BatchScorer(FakeBatch(), batch=1).score(rows)[0][3].tolist() == single[3].tolist()


def test_same_frame_count_per_batch():
    seen = []

    def fn(rows):
        seen.append({len(r[0]) for r in rows})
        return [fake_logits(*r) for r in rows]
    vp.BatchScorer(fn, batch=8).score(rows_mixed())
    assert all(len(s) == 1 for s in seen)


def test_latency_is_batch_time_over_batch_size():
    t = [0.0]

    def fn(rows):
        t[0] += 2.0
        return [fake_logits(*r) for r in rows]
    _, secs = vp.BatchScorer(fn, batch=4, clock=lambda: t[0]).score([([1, 2], f"p{i}") for i in range(4)])
    assert secs == [0.5] * 4


def test_oom_halves_and_keeps_results():
    import pytest
    rows = [([1, 2, 3], f"p{i}") for i in range(16)]
    freed = []
    sc = vp.BatchScorer(FakeBatch(max_rows=3), batch=8, on_oom=lambda: freed.append(1))
    lgs, _ = sc.score(rows)
    assert sc.batch == 2 and sc.oom_events == 2 and len(freed) == 2   # 8 -> 4 -> 2
    for a, r in zip(lgs, rows, strict=True):
        assert np.array_equal(a, fake_logits(*r))
    with pytest.raises(RuntimeError, match="out of memory"):         # at batch 1 the error is not swallowed
        vp.BatchScorer(FakeBatch(max_rows=0), batch=1).score(rows)

    def bad(_rows):
        raise ValueError("x")
    with pytest.raises(ValueError):                                  # other errors are never retried
        vp.BatchScorer(bad, batch=4).score(rows)


def test_selfcheck_reports_difference():
    import pytest
    rows = rows_mixed()
    ids = [0, 3, 5]
    assert vp.BatchScorer(FakeBatch(), batch=4).selfcheck(rows, ids)["max_abs_diff"] == 0.0

    def noisy(rs):                                   # batched calls are off by 1e-3, single calls exact
        return [fake_logits(*r) + (1e-3 if len(rs) > 1 else 0.0) for r in rs]
    d = vp.BatchScorer(noisy, batch=4).selfcheck(rows, ids)
    assert d["n"] == 16 and d["max_abs_diff"] == pytest.approx(1e-3)


def test_run_tasks_batches_only_batched_tasks():
    seen = []
    items = {"A": list(range(5)), "D": [1, 2, 3]}
    res = vp.run_tasks(items, {"A": lambda x: seen.append(("A", x)), "D": lambda x: seen.append(("D", x))},
                       vp.Budget(1e9), order=("A", "D"), batch=2, batched=("A",))
    assert seen == [("A", [0, 1]), ("A", [2, 3]), ("A", [4]), ("D", 1), ("D", 2), ("D", 3)]
    assert res["counts"] == {"A": 5, "D": 3}


def _cap_items():
    c = ([{"task": "C", "group": "pos", "i": i} for i in range(10)]
         + [{"task": "C", "group": "easy", "i": i} for i in range(10)]
         + [{"task": "C", "group": "hard", "i": i} for i in range(7)])
    e = [{"group": g, "clip": f"{g}{i}"} for g in ("no_action", "watching_tv", "action") for i in range(9)]
    return {"A": [{"i": i} for i in range(20)], "B": [{"i": i} for i in range(20)], "C": c, "D": [{"i": i} for i in range(20)],
            "E": e}


def test_cap_applies_to_every_task_and_balances_groups():
    out = vp.cap_items(_cap_items(), 4)
    assert len(out["A"]) == len(out["B"]) == len(out["D"]) == 4
    for task, groups in (("C", ("pos", "easy", "hard")), ("E", ("no_action", "watching_tv", "action"))):
        for g in groups:
            assert sum(x["group"] == g for x in out[task]) == 4
        assert len(out[task]) == 12
    out = vp.cap_items(_cap_items(), 8)       # hard has 7: keeps what exists
    assert sum(x["group"] == "hard" for x in out["C"]) == 7
    assert out["A"] == _cap_items()["A"][:8]
    assert vp.cap_items(_cap_items(), 0)["C"] == _cap_items()["C"]
