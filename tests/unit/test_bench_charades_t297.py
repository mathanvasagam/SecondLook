"""T297: the Charades benchmark set builder and scorer (no Modal, no GPU)."""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_charades as bc

RULES = (("sit", ("c151",), "sits down", ("c059",)),
         ("drink", ("c106", "c107"), "drinks", ()))


def row(vid, actions, scene="Kitchen", length=30.0, verified="Yes"):
    return {"id": vid, "actions": actions, "scene": scene, "length": str(length), "verified": verified}


def synthetic_rows():
    rows = []
    for i in range(6):
        rows.append(row(f"S{i}", f"c151 {i}.0 {i + 3}.0", scene="Bedroom" if i % 2 else "Kitchen"))
    for i in range(6):
        rows.append(row(f"D{i}", "c106 1.0 4.0;c107 10.0 12.0;c106 20.0 22.0"))
    for i in range(6):
        rows.append(row(f"N{i}", "c009 1.0 2.0", scene="Bedroom" if i < 3 else "Garage"))
    rows.append(row("C0", "c059 1.0 9.0"))                 # near class of sit: never a sit negative
    rows.append(row("U0", "c009 1.0 2.0", verified="No"))  # not verified: never used
    rows.append(row("E0", ""))                             # no labelled action: never used
    return rows


# ------------------------------------------------------------------ the set


def test_parse_actions_groups_and_sorts():
    assert bc.parse_actions("c092 11.90 21.20;c147 0.00 12.60;c092 1.0 2.0") == {
        "c092": [[1.0, 2.0], [11.9, 21.2]], "c147": [[0.0, 12.6]]}
    assert bc.parse_actions("") == {}
    assert bc.parse_actions("c001 1.0") == {}


def test_usable_needs_verified_actions_and_length():
    assert bc.usable(row("A", "c001 1 2"))
    assert not bc.usable(row("A", "c001 1 2", verified="No"))
    assert not bc.usable(row("A", ""))
    assert not bc.usable(row("A", "c001 1 2", length=0))
    assert not bc.usable({**row("A", "c001 1 2"), "length": "x"})


def test_interleave_puts_a_negative_every_third_place():
    out = bc.interleave(list("PPPPPPPPPP"), list("nnnnn"))
    assert "".join(out) == "PnPPnPPnPPnPPnP"
    assert "".join(bc.interleave(list("PP"), list("nnn"))) == "PnPnn"      # leftovers at the end


def test_build_set_rules_and_video_use():
    pairs = bc.build_set(synthetic_rows(), RULES, seed=1, n_pos=3, n_neg=2)
    assert len(pairs) == 10
    vids = [p["video"] for p in pairs]
    assert len(set(vids)) == len(vids)                      # each video once
    assert not {"U0", "E0"} & set(vids)                     # unverified / unlabelled never used
    acts = {r["id"]: bc.parse_actions(r["actions"]) for r in synthetic_rows()}
    for p in pairs:
        cls = {"sit": {"c151"}, "drink": {"c106", "c107"}}[p["rule"]]
        near = {"sit": {"c059"}, "drink": set()}[p["rule"]]
        if p["label"] == "pos":
            assert cls & set(acts[p["video"]])
            assert p["intervals"] == sorted(iv for c in cls for iv in acts[p["video"]].get(c, []))
        else:
            assert not (cls | near) & set(acts[p["video"]])
            assert p["intervals"] == []
    assert not any(p["video"] == "C0" and p["rule"] == "sit" for p in pairs)
    # slot-major order over RULES: one pair per rule per slot, the second slot negative
    assert [p["rule"] for p in pairs] == ["sit", "drink"] * 5
    assert [p["label"] for p in pairs[:4]] == ["pos", "pos", "neg", "neg"]


def test_build_set_drink_intervals_union_of_classes():
    pairs = bc.build_set(synthetic_rows(), RULES, seed=1, n_pos=3, n_neg=2)
    d = next(p for p in pairs if p["rule"] == "drink" and p["label"] == "pos")
    assert d["intervals"] == [[1.0, 4.0], [10.0, 12.0], [20.0, 22.0]]


def test_build_set_negatives_follow_positive_scenes():
    rows = [row(f"S{i}", "c151 1 2", scene="Bedroom") for i in range(3)]
    rows += [row(f"K{i}", "c009 1 2", scene="Kitchen") for i in range(5)]
    rows += [row(f"B{i}", "c009 1 2", scene="Bedroom") for i in range(2)]
    pairs = bc.build_set(rows, RULES[:1], seed=3, n_pos=3, n_neg=3)
    negs = [p for p in pairs if p["label"] == "neg"]
    assert sorted(p["scene"] for p in negs) == ["Bedroom", "Bedroom", "Kitchen"]   # same scene while there is one, then any


def test_build_set_is_seeded_and_deterministic():
    a = bc.build_set(synthetic_rows(), RULES, seed=5, n_pos=3, n_neg=2)
    assert a == bc.build_set(list(reversed(synthetic_rows())), RULES, seed=5, n_pos=3, n_neg=2)
    others = [bc.build_set(synthetic_rows(), RULES, seed=s, n_pos=3, n_neg=2) for s in range(6, 12)]
    assert any(o != a for o in others)


def test_build_set_refuses_too_few_videos():
    with pytest.raises(ValueError, match="positive videos"):
        bc.build_set(synthetic_rows(), RULES, n_pos=7, n_neg=1)
    with pytest.raises(ValueError, match="negative"):
        bc.build_set(synthetic_rows(), RULES, n_pos=3, n_neg=20)


def test_committed_set_shape():
    s = bc.load_set()
    assert s["name"] == bc.SET_NAME
    assert len(s["pairs"]) == 300 and len(s["rules"]) == 20
    assert sum(p["label"] == "pos" for p in s["pairs"]) == 200
    assert len({p["video"] for p in s["pairs"]}) == 300
    assert s["scoring"] == {"before_s": 1.0, "after_s": 2.0}
    assert [r["id"] for r in s["rules"]] == [r[0] for r in bc.RULES_V1]
    assert all(r["class_names"] and all(r["class_names"]) for r in s["rules"])


@pytest.mark.skipif(not bc.CSV_PATH.exists(), reason="data/charades/Charades_v1_test.csv not present")
def test_committed_set_rebuilds_from_the_csv():
    doc = bc.set_doc(bc.read_csv(bc.CSV_PATH), bc.sha256_file(bc.CSV_PATH))
    assert json.dumps(doc, indent=1) + "\n" == bc.SET_PATH.read_text()


def test_build_refuses_to_change_an_existing_set(tmp_path, monkeypatch):
    out = tmp_path / "set.json"
    out.write_text("{}\n")
    csv = tmp_path / "v.csv"
    csv.write_text("id,subject,scene,quality,relevance,verified,script,objects,descriptions,actions,length\n"
                   + "".join(f"S{i},x,Kitchen,6,7,Yes,,,,c151 1.0 3.0,20.0\n" for i in range(12))
                   + "".join(f"N{i},x,Kitchen,6,7,Yes,,,,c009 1.0 3.0,20.0\n" for i in range(12)))
    monkeypatch.setattr(bc, "RULES_V1", RULES[:1])
    monkeypatch.setattr(bc.set_doc, "__defaults__", (RULES[:1], 297, 10, 5))
    with pytest.raises(SystemExit, match="never changes"):
        bc.main(["build", "--csv", str(csv), "--out", str(out)])
    out.unlink()
    bc.main(["build", "--csv", str(csv), "--out", str(out)])
    bc.main(["build", "--csv", str(csv), "--out", str(out)])      # same content: allowed
    assert len(json.loads(out.read_text())["pairs"]) == 15


def test_instruction_is_the_scene_mode_line():
    assert bc.instruction_line("sits down") == "0 tell me when someone sits down\n"


def test_make_shards_balances_and_keeps_order():
    pairs = [{"video": str(i), "length_s": float(x)} for i, x in enumerate([30, 10, 20, 40, 5, 25])]
    sh = bc.make_shards(pairs, 3)
    assert sorted(p["video"] for s in sh for p in s) == sorted(p["video"] for p in pairs)
    loads = [sum(p["length_s"] for p in s) for s in sh]
    assert max(loads) - min(loads) <= 10
    for s in sh:
        assert [int(p["video"]) for p in s] == sorted(int(p["video"]) for p in s)
    assert len(bc.make_shards(pairs[:2], 5)) == 2


def test_n_containers_auto_and_caps():
    assert bc.n_containers(300) == 12
    assert bc.n_containers(10) == 1
    assert bc.n_containers(10, 4) == 4
    assert bc.n_containers(3, 8) == 3
    assert bc.n_containers(1000, 99) == bc.MAX_CONTAINERS


# ------------------------------------------------------------------ scoring


def test_score_pair_window_edges():
    iv = [[10.0, 20.0]]
    assert bc.score_pair([9.0], iv) == {"alerts": 1, "caught": True, "false": 0}       # start - 1 inclusive
    assert bc.score_pair([22.0], iv)["caught"]                                         # end + 2 inclusive
    assert bc.score_pair([8.99], iv) == {"alerts": 1, "caught": False, "false": 1}
    assert bc.score_pair([22.01], iv)["false"] == 1
    assert bc.score_pair([], iv) == {"alerts": 0, "caught": False, "false": 0}
    assert bc.score_pair([15.0, 30.0, 40.0], iv) == {"alerts": 3, "caught": True, "false": 2}
    assert bc.score_pair([15.0], [[1.0, 2.0], [14.0, 16.0]])["caught"]


def test_score_pair_negative_never_caught():
    assert bc.score_pair([5.0, 6.0], []) == {"alerts": 2, "caught": False, "false": 2}


def test_wilson_matches_the_project_scorer():
    from secondlook.eval import events as EV
    for k, n in ((0, 10), (7, 10), (10, 10), (150, 200)):
        assert bc.wilson(k, n) == pytest.approx(EV.wilson(k, n))
    assert bc.wilson(0, 0) == (None, None)


def test_pctl_nearest_rank():
    assert bc.pctl([], 0.5) is None
    assert bc.pctl([3.0, 1.0, 2.0], 0.5) == 2.0
    assert bc.pctl(list(range(1, 101)), 0.95) == 95
    assert bc.pctl([4.0], 0.95) == 4.0


def small_set():
    return {"name": "t", "scoring": {"before_s": 1.0, "after_s": 2.0}, "rules": [], "pairs": [
        {"video": "A", "rule": "sit", "label": "pos", "length_s": 60.0, "intervals": [[10.0, 20.0]]},
        {"video": "B", "rule": "sit", "label": "pos", "length_s": 30.0, "intervals": [[5.0, 8.0]]},
        {"video": "C", "rule": "sit", "label": "neg", "length_s": 30.0, "intervals": []},
        {"video": "D", "rule": "sit", "label": "neg", "length_s": 60.0, "intervals": []},
        {"video": "E", "rule": "sit", "label": "pos", "length_s": 30.0, "intervals": [[1.0, 2.0]]},
        {"video": "F", "rule": "sit", "label": "neg", "length_s": 30.0, "intervals": []}]}


def test_totals_counts_and_rates():
    rows = [{"video": "A", "rule": "sit", "alerts": [12.0, 50.0], "ticks_s": [0.5, 0.7], "last_end": 60.0, "gpu_mib_peak": 30000},
            {"video": "B", "rule": "sit", "alerts": [], "ticks_s": [0.6], "last_end": 28.0, "gpu_mib_peak": 31000},
            {"video": "C", "rule": "sit", "alerts": [3.0], "ticks_s": [0.9], "last_end": 20.0},
            {"video": "D", "rule": "sit", "alerts": [], "ticks_s": [], "last_end": 58.0},
            {"video": "E", "rule": "sit", "error": "timeout 300 s", "alerts": [1.0]},
            {"video": "X", "rule": "sit", "alerts": [1.0]}]                       # not in the set: ignored
    t = bc.totals(rows, small_set())
    # T315: D ran no window (ticks_s == []): unscored, out of every count and minute total
    assert (t["pairs"], t["ran"], t["failed"], t["missing"], t["unscored"]) == (6, 3, 1, 1, 1)
    assert t["unscored_pairs"] == [{"video": "D", "rule": "sit", "label": "neg"}]
    assert (t["pos"], t["caught"], t["caught_tight"]) == (2, 1, 1)
    assert t["caught_ci95"] == bc.wilson(1, 2)
    assert (t["neg"], t["neg_alert"]) == (1, 1)
    assert t["false"] == 2                                  # A at 50 s, C at 3 s
    assert t["minutes"] == pytest.approx(2.0)               # A, B, C: 120 s; D unscored, E failed, F missing
    assert t["false_per_min"] == pytest.approx(1.0)
    assert t["short"] == 1                                  # C ended at 20 of 30 s
    assert (t["ticks"], t["tick_p50_s"], t["tick_p95_s"]) == (4, 0.6, 0.9)
    assert t["gpu_mib_peak"] == 31000
    assert t["per_rule"]["sit"] == {"pos": 2, "caught": 1, "neg": 1, "neg_alert": 1, "false": 2}


def test_totals_reads_intervals_from_the_set_not_the_row():
    rows = [{"video": "A", "rule": "sit", "alerts": [12.0], "intervals": [[40.0, 41.0]], "ticks_s": [0.1], "last_end": 60.0}]
    assert bc.totals(rows, small_set())["caught"] == 1


def test_totals_empty():
    t = bc.totals([], small_set())
    assert t["ran"] == 0 and t["false_per_min"] is None and t["tick_p50_s"] is None and t["caught_ci95"] == (None, None)


def test_bench_row_and_append(tmp_path):
    t = bc.totals([{"video": "A", "rule": "sit", "alerts": [12.0], "ticks_s": [0.5], "last_end": 60.0, "gpu_mib_peak": 1234}],
                  small_set())
    meta = {"date": "2026-11-26", "commit": "0123456789abcdef", "dirty": False, "config": "live", "limit": 10, "wall_s": 150.0,
            "cost_usd": 0.42, "set": "bench_charades_v1", "subset": {"pairs": 10}}
    r = bc.bench_row(t, meta)
    assert " tight [s, e] 1 |" in r
    assert "| live limit 10 class-skewed |" in bc.bench_row(t, {k: v for k, v in meta.items() if k != "subset"})
    assert r.startswith("| 2026-11-26 | 0123456789 | live limit 10 | bench_charades_v1 | 1 / 0 / 0 | 100.0% (1/1; ")
    assert r.count("|") == bc.BENCH_HEADER.count("|")
    assert "| 0.00 (0 in 1.0 min) |" in r and "| 0.50 / 0.50 (1) | 1234 | 2.5 | 0.42 |" in r
    md = tmp_path / "BENCH.md"
    table = [bc.BENCH_HEADER, bc.BENCH_RULE, "| old |"]
    md.write_text("\n".join(["# x", "", "## Results: bench_charades_v1", "", *table, "", "## Results: bench_falls_v1", "",
                             *table[:2]]) + "\n")
    bc.append_row(r, "bench_charades_v1", md)
    lines = md.read_text().splitlines()
    assert lines[lines.index("| old |") + 1] == r                  # under its own table, not at the end of the file
    bc.append_row("| fall row |", "bench_falls_v1", md)
    assert md.read_text().splitlines()[-1] == "| fall row |"
    with pytest.raises(ValueError, match="no '## Results: other'"):
        bc.append_row(r, "other", md)


def test_bench_md_has_a_table_per_set():
    if not bc.BENCH_MD.is_file():
        pytest.skip("internal docs/BENCH.md excluded from release")
    lines = bc.BENCH_MD.read_text().splitlines()
    for name in (bc.SET_NAME, bc.FALL_SET_NAME, bc.FALL_SET_V2):
        i = lines.index(f"## Results: {name}")
        assert lines[i + 2] == bc.BENCH_HEADER and lines[i + 3] == bc.BENCH_RULE


def test_pair_path():
    assert bc.pair_path({"video": "YSKX3"}) == "charades/Charades_v1_480/YSKX3.mp4"
    assert bc.pair_path({"video": "s1_fall_01", "path": "falls/gmdcsa24/Subject 1/Fall/01.mp4"}).endswith("Fall/01.mp4")


# ------------------------------------------------------------------ the fall set (GMDCSA-24)

FALL_CSV = ("File Name,Length (seconds),Time of Recording,Attire,Description, Classes\n"
            "01.mp4,06, Day (Light On),Light,Walks then falls sideways., Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]\n"
            "05.mp4,05, Night,Dark,Walks; falls., Falling (SW)[1.8 to 5]:; Walking[0 to 1.8]\n"
            "14.mp4,05, Day,Light,Falls backward., Falling (BW) [0.3 to 5]\n"
            "16.mp4,06, Day,Light,Falls, then lies still, Falling (FW)[ 2.8 to 6]; Standing[0 to 2.8]\n"
            "17.mp4,, Day,Light,No length., Falling (FW)[1 to 2]\n"
            "18.mp4,06, Day,Light,No fall label., Sitting[0 to 6]\n")
ADL_CSV = ("File Name,Length (seconds),Time of Recording,Attire,Description, Classes\n"
           "01.mp4,08, Day,Light,Sits down., Walking[0 to 3]; Sitting[3 to 8]\n"
           "02.mp4,07, Day,Light,Odd row., Falling (SW)[1 to 2]\n")


def test_parse_segments_quirks():
    segs = bc.parse_segments("Falling (SW)[1.8 to 5]:; Walking[0 to 1.8]")
    assert segs == [{"label": "Falling", "code": "SW", "start": 1.8, "end": 5.0},
                    {"label": "Walking", "code": None, "start": 0.0, "end": 1.8}]
    assert bc.parse_segments("Falling (BW) [0.3 to 5]")[0]["start"] == 0.3
    assert bc.parse_segments("Falling (FW)[ 2.8 to 6]")[0]["end"] == 6.0
    assert bc.parse_segments("Lying Down[1 to 2]")[0]["label"] == "Lying Down"
    assert bc.parse_segments("") == []


def test_read_gmdcsa_csv_rows_and_skips():
    v, sk = bc.read_gmdcsa_csv(FALL_CSV, "falls/gmdcsa24/Subject 1/Fall.csv")
    assert [x["video"] for x in v] == ["s1_fall_01", "s1_fall_05", "s1_fall_14", "s1_fall_16"]
    assert v[0] == {"video": "s1_fall_01", "path": "falls/gmdcsa24/Subject 1/Fall/01.mp4", "subject": "Subject 1", "kind": "Fall",
                    "length_s": 6.0, "falls": [[3.4, 6.0]], "segments": [
                        {"label": "Falling", "code": "SW", "start": 3.4, "end": 6.0},
                        {"label": "Sitting", "code": None, "start": 0.0, "end": 3.4}]}
    assert v[3]["falls"] == [[2.8, 6.0]]               # unquoted comma in Description: Classes is the last field
    assert len(sk) == 2 and "17.mp4: no length" in sk[0] and "18.mp4: no fall span" in sk[1]
    a, ska = bc.read_gmdcsa_csv(ADL_CSV, "falls/gmdcsa24/Subject 1/ADL.csv")
    assert [x["video"] for x in a] == ["s1_adl_01"] and a[0]["falls"] == []
    assert "ADL row with a fall segment" in ska[0]


def fall_videos(n_subj=4, n_fall=10, n_adl=10):
    out = []
    for s in range(1, n_subj + 1):
        for kind, n in (("Fall", n_fall), ("ADL", n_adl)):
            for i in range(1, n + 1):
                out.append({"video": f"s{s}_{kind.lower()}_{i:02d}", "path": f"Subject {s}/{kind}/{i:02d}.mp4",
                            "subject": f"Subject {s}", "kind": kind, "length_s": 6.0,
                            "falls": [[2.0, 6.0]] if kind == "Fall" else []})
    return out


def test_build_fall_set_strata_order_and_seed():
    pairs = bc.build_fall_set(fall_videos(), seed=297, n_fall=30, n_adl=30)
    assert len(pairs) == 60 and len({p["video"] for p in pairs}) == 60
    assert [p["label"] for p in pairs[:4]] == ["pos", "neg", "pos", "neg"]
    for lab, kind in (("pos", "fall"), ("neg", "adl")):
        sel = [p for p in pairs if p["label"] == lab]
        assert all(f"_{kind}_" in p["video"] for p in sel)
        counts = {s: sum(p["scene"] == s for p in sel) for s in {p["scene"] for p in sel}}
        assert sorted(counts.values()) == [7, 7, 8, 8]            # round robin over 4 subjects
    assert all(p["intervals"] == [[2.0, 6.0]] for p in pairs if p["label"] == "pos")
    assert all(p["intervals"] == [] and p["rule"] == "fall" for p in pairs if p["label"] == "neg")
    assert pairs == bc.build_fall_set(list(reversed(fall_videos())), seed=297, n_fall=30, n_adl=30)
    assert pairs != bc.build_fall_set(fall_videos(), seed=1, n_fall=30, n_adl=30)


def test_build_fall_set_uneven_subjects_and_too_few():
    vids = [v for v in fall_videos() if not (v["subject"] == "Subject 1" and v["kind"] == "Fall")] + fall_videos(1, 2, 0)
    pairs = bc.build_fall_set(vids, n_fall=30, n_adl=30)
    assert sum(p["scene"] == "Subject 1" and p["label"] == "pos" for p in pairs) == 2
    with pytest.raises(ValueError, match="Fall: 32 videos, 33 needed"):
        bc.build_fall_set(vids, n_fall=33, n_adl=30)


def test_fall_doc_and_csv_dir_round_trip(tmp_path):
    d = tmp_path / "gmdcsa24"
    for s in (1, 2):
        (d / f"Subject {s}").mkdir(parents=True)
        (d / f"Subject {s}" / "Fall.csv").write_text(FALL_CSV)
        (d / f"Subject {s}" / "ADL.csv").write_text(ADL_CSV)
    csvs = bc.read_csv_dir(d)
    assert sorted(csvs) == [f"falls/gmdcsa24/Subject {s}/{k}.csv" for s in (1, 2) for k in ("ADL", "Fall")]
    doc = bc.fall_doc(csvs, {"files": 10}, n_fall=8, n_adl=2)
    assert doc["name"] == bc.FALL_SET_V2 and doc["rules"][0]["sentence"] == "falls"
    assert doc["source"]["excluded_no_span"] == 2 and doc["source"]["spans"]["url"] == bc.FALL_REF_URL
    assert len(doc["pairs"]) == 10 and len(doc["source"]["rows_skipped"]) == 6
    assert doc["source"]["csv_sha256"]["falls/gmdcsa24/Subject 1/Fall.csv"] == bc.hashlib.sha256(FALL_CSV.encode()).hexdigest()
    assert set(doc) == {"name", "source", "draw", "scoring", "rules", "pairs"}
    out = tmp_path / "falls.json"
    bc.write_set(doc, out)
    bc.write_set(doc, out)
    with pytest.raises(SystemExit, match="never changes"):
        bc.write_set(bc.fall_doc(csvs, None, n_fall=8, n_adl=2), out)
    assert bc.load_set(out)["pairs"] == doc["pairs"]
    assert bc.instruction_line(doc["rules"][0]["sentence"]) == "0 tell me when someone falls\n"


def test_score_run_refuses_another_set(tmp_path):
    s = tmp_path / "set.json"
    s.write_text(json.dumps(small_set()))
    d = tmp_path / "run"
    d.mkdir()
    (d / "rows.jsonl").write_text(json.dumps({"video": "A", "rule": "sit", "alerts": [12.0], "ticks_s": [0.5], "last_end": 60}) + "\n")
    (d / "meta.json").write_text(json.dumps({"set_sha256": "0" * 64, "config": "live"}))
    with pytest.raises(ValueError, match="another set"):
        bc.score_run(d, s)
    (d / "meta.json").write_text(json.dumps({"set_sha256": bc.sha256_file(s), "config": "live", "date": "2026-11-26"}))
    assert "| live |" in bc.score_run(d, s)
    assert json.loads((d / "totals.json").read_text())["caught"] == 1


def test_plan_formula():
    pairs = [{"video": str(i), "length_s": 100.0} for i in range(4)]
    p = bc.plan(pairs, 2)
    assert p["containers"] == 2 and p["video_s"] == 400.0 and p["largest_shard_video_s"] == 200.0
    assert p["estimate"]["container_s"] == round(2 * bc.ASSUME_START_S + 400)
    assert p["estimate"]["usd"] == round(bc.usd(2 * bc.ASSUME_START_S + 400), 2)


def test_unknown_config_and_set_keys(tmp_path):
    with pytest.raises(SystemExit):
        bc.check_arm("nope")
    assert bc.check_arm("live")["event_gap_s"] == "live"
    f = tmp_path / "s.json"
    f.write_text(json.dumps({**small_set(), "extra": 1}))
    with pytest.raises(ValueError, match="unknown keys"):
        bc.load_set(f)


def test_gmdcsa_csv_without_classes_column_takes_spans_or_excludes():
    """T315: the Kaggle mirror's CSVs stop at Description (no Classes). A Fall row takes its span from the original CSVs
    (`spans`); without one it is skipped as "no fall span", never given the whole clip."""
    text = "File Name,Length (seconds),Time of Recording,Attire,Description\n01.mp4,3,Day,Full T-shirt & Trouser,falling forward.\n"
    v, skipped = bc.read_gmdcsa_csv(text, "falls/gmdcsa24/x/Subject 1/Fall.csv")
    assert v == [] and skipped == ["falls/gmdcsa24/x/Subject 1/Fall.csv 01.mp4: no fall span"]
    v, skipped = bc.read_gmdcsa_csv(text, "falls/gmdcsa24/x/Subject 1/Fall.csv", {("Subject 1", "Fall", "01.mp4"): [[1.2, 2.5]]})
    assert skipped == [] and v[0]["falls"] == [[1.2, 2.5]] and v[0]["path"] == "falls/gmdcsa24/x/Subject 1/Fall/01.mp4"
    a, _ = bc.read_gmdcsa_csv(text, "falls/gmdcsa24/x/Subject 1/ADL.csv")
    assert a[0]["falls"] == [] and a[0]["kind"] == "ADL"


def test_settings_fields_records_deploy_switches():
    import modal_live as L
    cfg = L.config_from_env({"LV_MEMORY_V2": "1", "LV_BATCHED_PREFILL": "1"})
    s = bc.settings_fields(cfg, {"LV_BATCHED_PREFILL": "1", "LV_ATTRIB_GIB": "11.26", "HF_TOKEN": "x"})
    assert s["memory_v2"] is True and s["batched_prefill"] is True and (s["attrib_gib"], s["vjlm_gib"]) == (11.26, 5.28)
    assert s["env"] == {"LV_MEMORY_V2": None, "LV_BATCHED_PREFILL": "1", "LV_ATTRIB_GIB": "11.26", "LV_VJLM_GIB": None}
    assert "HF_TOKEN" not in json.dumps(s)
    off = bc.settings_fields(L.config_from_env({}), {})
    assert off["batched_prefill"] is False and off["attrib_gib"] == 10.7
