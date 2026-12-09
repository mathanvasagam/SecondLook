"""The pure helpers of scripts/bench_ovobench.py: the draw, the video limit, the answer -> option map, the scoring."""
import importlib.util
import json
import pathlib

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "bench_ovobench.py"
_spec = importlib.util.spec_from_file_location("bench_ovobench_under_test", _PATH)
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OPTS = ["A red cup", "A blue towel", "A green book", "A yellow phone"]


def item(i, task, video, realtime=30, gt=0, options=None):
    return {"id": i, "task": task, "video": video, "realtime": realtime, "question": f"q{i}",
            "options": list(OPTS if options is None else options), "gt": gt, "answer": "x"}


def corpus():
    out, n = [], 0
    for task in ("EPM", "ASI", "HLD"):
        for v in range(30):
            for rt in (40, 20):
                n += 1
                out.append(item(n, task, f"{task}/v{v:02d}.mp4", rt))
    return out


# ------------------------------------------------------------------ select_ovobench_queries


def test_select_filters_tasks_realtime_and_validity():
    items = [item(1, "EPM", "a.mp4"), item(2, "FPD", "b.mp4"), item(3, "ASI", "c.mp4", realtime=700),
             item(4, "HLD", "d.mp4", realtime=0), item(5, "HLD", "e.mp4", realtime=None), item(6, "EPM", "f.mp4", gt=4),
             item(7, "ASI", "g.mp4", options=["only one"]), item(8, "HLD", "h.mp4", realtime=600), item(9, "EPM", "i.mp4", gt=True)]
    got = B.select_ovobench_queries(items)
    assert sorted(q["id"] for q in got) == [1, 8]


def test_select_respects_videos_per_task_and_sorts():
    got = B.select_ovobench_queries(corpus(), videos_per_task=5)
    for t in ("EPM", "ASI", "HLD"):
        assert len({q["video"] for q in got if q["task"] == t}) == 5
    assert len(got) == 30      # both queries of every drawn video
    keys = [(q["video"], q["realtime"], str(q["id"])) for q in got]
    assert keys == sorted(keys)


def test_select_max_realtime_drops_late_queries():
    got = B.select_ovobench_queries(corpus(), videos_per_task=3, max_realtime_s=30)
    assert got and all(q["realtime"] <= 30 for q in got)


def test_select_deterministic_and_seeded():
    a = B.select_ovobench_queries(corpus(), videos_per_task=4, seed=7)
    b = B.select_ovobench_queries(list(reversed(corpus())), videos_per_task=4, seed=7)
    c = B.select_ovobench_queries(corpus(), videos_per_task=4, seed=8)
    assert [q["id"] for q in a] == [q["id"] for q in b]
    assert {q["video"] for q in a} != {q["video"] for q in c}


def test_select_avoids_shared_videos_unless_needed():
    shared = [item(i, t, f"s{i % 4}.mp4") for i, t in enumerate(["EPM", "ASI"] * 4)] + [item(100, "ASI", "only_asi.mp4")]
    got = B.select_ovobench_queries(shared, videos_per_task=2)
    epm = {q["video"] for q in got if q["task"] == "EPM"}
    asi = {q["video"] for q in got if q["task"] == "ASI"}
    assert len(epm) == 2 and len(asi) == 2
    assert len(epm & asi) <= 1 and "only_asi.mp4" in asi      # a fresh video first, then a reused one to fill
    one = B.select_ovobench_queries([item(1, "EPM", "x.mp4"), item(2, "ASI", "x.mp4")], videos_per_task=1)
    assert {q["task"] for q in one} == {"EPM", "ASI"}      # reuse when nothing else exists


# ------------------------------------------------------------------ limit_ovobench_videos


def test_limit_round_robin_across_tasks():
    items = ([item(i, "EPM", f"e{i}.mp4") for i in range(3)] + [item(10 + i, "ASI", f"a{i}.mp4") for i in range(3)]
             + [item(20 + i, "HLD", f"h{i}.mp4") for i in range(3)] + [item(30, "EPM", "e0.mp4", realtime=50)])
    got = B.limit_ovobench_videos(items, 4)
    assert {q["video"] for q in got} == {"e0.mp4", "a0.mp4", "h0.mp4", "e1.mp4"}
    assert sum(q["video"] == "e0.mp4" for q in got) == 2      # every query of a chosen video
    assert B.limit_ovobench_videos(items, 0) == items
    assert len({q["video"] for q in B.limit_ovobench_videos(items, 99)}) == 9


# ------------------------------------------------------------------ match_mcq_option


def test_not_observed_maps_only_to_a_dont_know_option():
    opts = ["He picked up a cup", "He opened the door", "He did not do anything", "He sat down"]
    assert B.match_mcq_option("Not observed: no record of that. [used: none]", opts) == -1      # a content claim, not "unknown"
    assert B.match_mcq_option("not observed", ["Yes, twice", "None of the above", "Once", "No idea"]) == 3
    assert B.match_mcq_option("Not observed.", ["yes", "no"]) == -1
    assert B.match_mcq_option("Not observed.", ["There is no patio door in the video.", "Cannot tell from the video."]) == 1
    assert B.map_mcq("Not observed.", ["Unable to answer", "on the table"]) == (0, "not_observed", None)


def test_not_observed_without_absence_option_abstains():
    assert B.match_mcq_option("Not observed: no record of a green book.", OPTS) == -1


def test_not_observed_maps_to_unable_to_answer():
    opts = ["Unable to answer", "on the counter", "in the drawer", "on the table"]
    assert B.match_mcq_option("Not observed: no chopsticks seen. [used: none]", opts) == 0
    assert B.match_mcq_option("They were on the counter.", opts) == 1


def test_overlap_fallback():
    assert B.match_mcq_option("The person held a blue towel near the sink. [used: 10:01, P1]", OPTS) == 1
    assert B.match_mcq_option("", OPTS) == -1
    assert B.match_mcq_option("anything", []) == -1


def test_cosine_with_embed_fn_and_used_note_stripped():
    vocab = ["red", "blue", "green", "yellow"]
    seen = []

    def embed(texts):
        seen.extend(texts)
        return [[float(w in t.lower()) + 1e-3 for w in vocab] for t in texts]
    assert B.match_mcq_option("It was yellow. [used: red]", OPTS, embed_fn=embed) == 3
    assert "[used" not in seen[0]


def test_embed_fn_failure_uses_overlap():
    def boom(texts):
        raise RuntimeError("no model")
    assert B.match_mcq_option("a green book", OPTS, embed_fn=boom) == 2


# ------------------------------------------------------------------ score_ovobench


def res(task, pred, gt, seconds=1.0, error=None):
    return {"task": task, "pred": pred, "gt": gt, "seconds": seconds, "error": error}


def test_score_per_task_overall_and_wilson():
    rows = ([res("EPM", 0, 0), res("EPM", 1, 0)] + [res("ASI", 2, 2)] * 3 + [res("HLD", 0, 1), res("HLD", 1, 1, error="x")])
    s = B.score_ovobench(rows)
    assert (s["EPM"]["correct"], s["EPM"]["n"], s["EPM"]["accuracy_pct"]) == (1, 2, 50.0)
    assert (s["ASI"]["correct"], s["ASI"]["accuracy_pct"]) == (3, 100.0)
    assert (s["HLD"]["correct"], s["HLD"]["n"]) == (0, 2)      # an error is wrong
    assert (s["Overall"]["correct"], s["Overall"]["n"]) == (4, 7)
    assert s["mean_of_tasks_pct"] == pytest.approx(50.0)
    lo, hi = s["EPM"]["wilson95_pct"]
    assert lo == pytest.approx(9.5, abs=0.1) and hi == pytest.approx(90.5, abs=0.1)
    assert s["ASI"]["wilson95_pct"][1] == 100.0 and s["HLD"]["wilson95_pct"][0] == 0.0
    assert s["errors"] == 1 and s["ask_latency"]["n"] == 6 and s["ask_latency"]["p50_s"] == 1.0
    ref = s["reference_cvpr2025"]
    assert ref["GPT-4o"]["HLD"] == 48.66 and ref["Flash-VStream-7B"]["EPM"] == 39.06 and ref["Qwen2-VL-7B"]["ASI"] == 35.48
    assert ref["Qwen2-VL-7B"]["mean_of_tasks_pct"] == 46.5 and B.REFERENCE_SOURCE.endswith("v2 Table 1")


def test_score_empty():
    s = B.score_ovobench([])
    assert s["Overall"]["n"] == 0 and s["Overall"]["accuracy_pct"] is None and s["mean_of_tasks_pct"] is None


def test_tar_target_suffix_match():
    wanted = {"Ego4D/clips/a.mp4"}
    assert B.tar_target("src_videos/Ego4D/clips/a.mp4", wanted) == "Ego4D/clips/a.mp4"
    assert B.tar_target("./Ego4D/clips/a.mp4", wanted) == "Ego4D/clips/a.mp4"
    assert B.tar_target("src_videos/Ego4D/clips/b.mp4", wanted) is None


def test_score_answer_kinds():
    rows = [{**res("HLD", 0, 0), "answer": "Not observed: none. [used: none]"},
            {**res("EPM", -1, 0), "answer": "Not observed: no record."},
            {**res("EPM", -1, 1), "answer": ""},
            {**res("EPM", None, 0, error="x"), "answer": ""}]
    s = B.score_ovobench(rows)
    assert (s["HLD"]["not_observed"], s["HLD"]["abstained"], s["HLD"]["correct"]) == (1, 0, 1)
    assert (s["EPM"]["not_observed"], s["EPM"]["abstained"], s["EPM"]["gt_is_option0"], s["EPM"]["correct"]) == (1, 2, 2, 0)
    assert s["Overall"]["abstained"] == 2 and s["errors"] == 1


def test_ties_abstain_and_methods():
    assert B.map_mcq("a cup", ["a cup", "a cup"])[0] == -1                       # overlap tie: no lowest-index guess
    assert B.map_mcq("", ["x", "y"]) == (-1, "empty", None)
    idx, method, margin = B.map_mcq("It was yellow.", OPTS, embed_fn=lambda ts: [[float("yellow" in t.lower()), 1.0] for t in ts])
    assert (idx, method) == (3, "embed") and margin > 0
    assert B.map_mcq("x", OPTS, embed_fn=lambda ts: [[1.0, 0.0] for _ in ts])[:2] == (-1, "embed")      # all equal: a tie


def test_score_baselines_and_false_abstention():
    rows = [{**res("HLD", 0, 0), "answer": "Not observed.", "options": ["Unable to answer", "a", "b", "c"], "map_method": "not_observed"},
            {**res("EPM", -1, 1), "answer": "Not observed.", "options": ["yes", "no"], "map_method": "not_observed"},
            {**res("EPM", 1, 1), "answer": "no", "options": ["yes", "no"], "map_method": "embed"},
            {**res("ASI", 0, 0), "answer": "x", "options": ["x", "y", "z", "w"], "map_method": "embed"}]
    s = B.score_ovobench(rows)
    assert s["HLD"]["baseline_not_observed_pct"] == 100.0 and s["HLD"]["baseline_chance_pct"] == 25.0
    assert s["EPM"]["baseline_option0_pct"] == 0.0 and s["EPM"]["baseline_chance_pct"] == 50.0
    assert (s["false_abstention"]["correct"], s["false_abstention"]["n"]) == (1, 3)
    assert s["hld_balanced_pct"] == round((100.0 + 100.0 - 33.3) / 2, 1)
    assert s["map_methods"] == {"embed": 2, "not_observed": 2}
    assert "false abstention" in B.summary_lines(s)


# ------------------------------------------------------------------ the P1 / P2 protocols


def test_parse_letter():
    assert B.parse_letter("(B) He was drinking. [used: 1 frame]", 4) == (1, "letter")
    assert B.parse_letter("C. on the floor", 4) == (2, "letter")
    assert B.parse_letter("Answer: (D) on a chair", 4) == (3, "letter")
    assert B.parse_letter("A person picks up the cup.", 4) == (None, "no_letter")      # the article is never a letter
    assert B.parse_letter("It is on the table, option (B) here.", 4) == (1, "letter_inline")
    assert B.parse_letter("(A) or (B)", 4) == (0, "letter")
    assert B.parse_letter("Either (A) or (B).", 4) == (None, "no_letter")
    assert B.parse_letter("(E) none", 4) == (None, "no_letter")


def _judge_fn(pick_text):
    """A fake judge: picks the letter whose shown option equals pick_text, else none; records the prompts."""
    seen = []

    def model_json(system, user, schema):
        seen.append((system, user, schema))
        lines = [ln for ln in user.splitlines() if ln.startswith("(")]
        for ln in lines:
            if ln[4:] == pick_text:
                return json.dumps({"choice": ln[1]})
        return json.dumps({"choice": "none"})
    return model_json, seen


def test_judge_both_orders_and_disagreement():
    opts = ["on a chair", "on the table", "on the floor"]
    fn, seen = _judge_fn("on the table")
    assert B.judge(fn, "Where is it?", "On the desk. [used: x]", opts) == (1, "judge")
    assert len(seen) == 2 and "(A) on the floor" in seen[1][1] and "[used" not in seen[0][1]
    assert "gt" not in seen[0][1].lower() and seen[0][2]["properties"]["choice"]["enum"] == ["A", "B", "C", "none"]
    calls = iter([json.dumps({"choice": "A"}), json.dumps({"choice": "A"})])       # A forward = chair, A reversed = floor
    assert B.judge(lambda s, u, sch: next(calls), "q", "a", opts) == (-1, "judge_disagree")

    def boom(s, u, sch):
        raise RuntimeError("down")
    assert B.judge(boom, "q", "a", opts) == (-1, "judge_error")


def test_map_p1_and_p2():
    opts = ["Unable to answer", "on the counter", "in the drawer"]
    fn, _ = _judge_fn("in the drawer")
    assert B.map_p1("Not observed: none.", opts, "q", fn) == (0, "not_observed")
    assert B.map_p1("(B) The pictures show a counter.", opts, "q", fn) == (1, "letter")
    assert B.map_p1("They are in the drawer.", opts, "q", fn) == (2, "fallback_judge")
    assert B.map_p2("They are in the drawer.", opts, "q", fn) == (2, "judge")
    assert B.map_p2("Not observed.", ["yes", "no"], "q", fn) == (-1, "not_observed")
    assert B.map_p2("", opts, "q", fn) == (-1, "empty")
    assert B.map_p1(" [used: x]", opts, "q", fn) == (-1, "empty")


def test_views_score_each_protocol():
    row = {"task": "HLD", "gt": 0, "options": ["Unable to answer", "x"], "answer": "It was x.", "pred": 1, "map_method": "embed",
           "pred_judge": 1, "method_judge": "judge", "error": None, "seconds": 1.0,
           "answer_mcq": "(A) cannot tell", "pred_mcq": 0, "method_mcq": "letter", "error_mcq": None, "seconds_mcq": 2.0}
    s = {k: B.score_ovobench(B.view([row], k)) for k in B.PROTOCOLS}
    assert s["mcq"]["HLD"]["correct"] == 1 and s["judge"]["HLD"]["correct"] == 0 and s["embed"]["HLD"]["correct"] == 0
    assert s["mcq"]["ask_latency"]["p50_s"] == 2.0 and s["judge"]["ask_latency"]["p50_s"] == 1.0
    assert B.score_ovobench(B.view([{**row, "error_mcq": "boom"}], "mcq"))["HLD"]["correct"] == 0
    assert B.protocol_doc()["primary"] == "mcq" and "close synonym" in B.protocol_doc()["judge_system"]
    assert s["mcq"]["by_method"]["letter"] == {"correct": 1, "n": 1, "accuracy_pct": 100.0, "wilson95_pct": [20.7, 100.0]}
