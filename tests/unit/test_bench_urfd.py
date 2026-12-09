"""URFD set builder (scripts/bench_urfd.py) and the proposer_only arm of bench_charades. No Modal call, no network, no GPU."""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "scripts"))      # index 1: a module already imported as bench_charades is kept

import bench_charades as bc
import bench_urfd as bu

HTML = """<html><body>
<a href="./data/fall-01-cam1.mp4">fall 1</a>
<a href='./data/adl-01-cam0.mp4'>adl 1</a>
<a href="./data/fall-01-cam1.mp4">again</a>
<a href="./data/fall-01-cam0-d.zip">depth</a>
<a href="./data/other.mp4">other</a>
</body></html>"""


def _manifest(n_fall=30, n_adl=40) -> list[dict]:
    out = []
    for kind, n in (("fall", n_fall), ("adl", n_adl)):
        for i in range(1, n + 1):
            v = f"{kind}-{i:02d}-cam0"
            out.append({"kind": "Fall" if kind == "fall" else "ADL", "video": v, "url": f"https://x/{v}.mp4",
                        "path": f"falls/urfd/{v}.mp4", "length_s": 3.0 + i / 10})
    return out


def test_parse_urfd_links_relative_and_dedup():
    got = bu.parse_urfd_links(HTML)
    assert [d["video"] for d in got] == ["fall-01-cam1", "adl-01-cam0"]
    assert got[0] == {"kind": "Fall", "video": "fall-01-cam1", "url": "https://fenix.ur.edu.pl/mkepski/ds/data/fall-01-cam1.mp4",
                      "path": "falls/urfd/fall-01-cam1.mp4"}
    assert got[1]["kind"] == "ADL"
    assert got[1]["url"] == "https://fenix.ur.edu.pl/mkepski/ds/data/adl-01-cam0.mp4"


def test_parse_urfd_links_sorted_by_number():
    html = "".join(f'<a href="data/{n}.mp4">x</a>' for n in ("adl-10-cam0", "fall-02-cam0", "adl-02-cam0", "fall-10-cam0"))
    assert [d["video"] for d in bu.parse_urfd_links(html)] == ["fall-02-cam0", "fall-10-cam0", "adl-02-cam0", "adl-10-cam0"]


def test_build_urfd_doc_counts_schema_and_order(tmp_path):
    doc = bu.build_urfd_doc(_manifest())
    pairs = doc["pairs"]
    assert len(pairs) == 70
    assert sum(p["label"] == "pos" for p in pairs) == 30
    assert sum(p["label"] == "neg" for p in pairs) == 40
    assert [p["label"] for p in pairs[:60]] == ["pos", "neg"] * 30
    assert all(p["label"] == "neg" for p in pairs[60:])
    for p in pairs:
        assert p["rule"] == "fall" and p["scene"] == "urfd" and p["path"] == f"falls/urfd/{p['video']}.mp4"
        assert p["intervals"] == ([[0.0, p["length_s"]]] if p["label"] == "pos" else [])
    assert doc["rules"] == [{"id": "fall", "classes": ["Falling"], "class_names": ["Falling (clip-level)"],
                             "sentence": "falls", "near": []}]
    assert doc["scoring"] == {"before_s": 1.0, "after_s": 2.0}
    assert doc["name"] == "bench_urfd_v1"
    assert "clip-level" in json.dumps(doc["source"])
    f = tmp_path / "set.json"
    f.write_text(json.dumps(doc))
    assert bc.load_set(f) == doc
    assert bc.pair_path(pairs[0]) == "falls/urfd/fall-01-cam0.mp4"


def test_build_urfd_doc_rejects_empty_and_wrong_counts():
    with pytest.raises(ValueError):
        bu.build_urfd_doc([])
    with pytest.raises(ValueError):
        bu.build_urfd_doc(_manifest(n_fall=29))


def test_proposer_only_arm():
    arm = bc.check_arm("proposer_only")
    argv = arm["argv"]
    assert argv[argv.index("--confirm") + 1] == "off"
    assert argv[argv.index("--focus-sam") + 1] == "off"
    assert arm["event_gap_s"] == "live"
