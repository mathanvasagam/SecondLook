"""T349 (tickets/T349.md): chooser anchor spans from every passing item, replayable diag via p_raw, false-positive arms."""
import io
import json
import math
import pathlib
import sys

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import bench_memory_t305 as BM
from secondlook.watch import keyframes as K
from secondlook.watch import memory as M

FIX = json.loads((ROOT / "tests" / "unit" / "m195_plans_t311.json").read_text())
PLANS = {q["id"]: q for q in FIX["M195"]}
WALL0 = FIX["M195_q01_verify"]["wall0_ms"]
NOW = WALL0 + 600_000
S = "s1"
M198_DIR = ROOT / "logs" / "t305" / "20261128T115619"


class Clock:
    def __call__(self):
        return NOW / 1000.0


def jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (120, 80, 40)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def store(lo_ms, hi_ms, step_ms=1000):
    st = K.KeyframeStore(None, None, ram_mb=60)
    j = jpeg()
    for t in range(int(lo_ms), int(hi_ms), step_ms):
        st.add(S, int(t), j, [])
    return st


def row(lo_ms, hi_ms, rid):
    return {"rid": rid, "session": S, "person": "scene", "person_id": None, "source": "scene", "start_ms": int(lo_ms),
            "end_ms": int(hi_ms), "text": "Someone does something.", "kind": "row", "lists": ["fts"], "rrf": 0.01}


class PVerifier:
    """p(yes) of an item from its first frame's time: `p(t_ms)`."""

    def __init__(self, p):
        self.p, self.calls = p, []

    def __call__(self, items):
        self.calls.append(items)
        return [self.p(it["t_ms"][0]) for it in items]


@pytest.fixture
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=Clock(), tick_s=0.05)
    yield m
    m.close()


def asker(mem, plan, hits, verify, st):
    a = M.PastAsker(mem, lambda s, u, sch, p=plan: json.dumps(p), keyframes=st, clock=Clock(), verify=verify)
    a.candidates = lambda *x, **k: hits
    a.net = lambda *x, **k: hits
    return a


# ------------------------------------------------------------------ Ported F02 defect tests

def test_DEFECT_after_window_starts_after_the_last_frame_that_showed_the_anchor(mem):
    """Anchor [50, 56] s, passing pairs at 50/52/54 s (p 0.9): run_ms = [50, 55] s, after-window = [55, 75] s (1c54b0c: 20 s)."""
    t = WALL0
    st = store(t, t + 120_000)
    v = PVerifier(lambda ms: 0.9 if t + 50_000 <= ms <= t + 54_000 else 0.01)
    res = asker(mem, PLANS["q02"]["plan"], [row(t + 50_000, t + 56_000, "r")], v, st).ask(PLANS["q02"]["text"], tz="UTC")
    assert res["verify"]["run_ms"] == [t + 50_000, t + 55_000]
    assert (res["from_ms"], res["to_ms"]) == (t + 55_000, t + 75_000)


def test_DEFECT_before_window_ends_at_the_first_frame_that_showed_the_anchor(mem):
    """Anchor [50, 56] s, p rising 0.6 -> 0.8 -> 0.95 at 50/52/54 s: run_ms = [50, 55] s, before-window = [30, 50] s (1c54b0c: 20 s)."""
    t = WALL0
    st = store(t, t + 120_000)
    ps = {t + 50_000: 0.6, t + 52_000: 0.8, t + 54_000: 0.95}
    v = PVerifier(lambda ms: ps.get(ms, 0.01))
    res = asker(mem, PLANS["q01"]["plan"], [row(t + 50_000, t + 56_000, "r")], v, st).ask(PLANS["q01"]["text"], tz="UTC")
    assert res["verify"]["run_ms"] == [t + 50_000, t + 55_000]
    assert (res["from_ms"], res["to_ms"]) == (t + 30_000, t + 50_000)


def test_DEFECT_chooser_diag_replays_the_live_choice(mem):
    """Rounded p ties at 1.0 (0.99996 vs 0.99999): chooser_diag must replay the live choice via p_raw. Since 1c54b0c (item 6) the
    live rule ranks runs by p rounded to 2 decimals, so this tie goes to the best rank (0; was 1, the higher raw p)."""
    t = WALL0
    st = store(t, t + 120_000)
    hits = [row(t + 10_000, t + 12_000, "r0"), row(t + 50_000, t + 52_000, "r1")]
    ps = {t + 10_000: 0.99996, t + 50_000: 0.99999}
    v = PVerifier(lambda ms: ps.get(ms, 0.01))
    res = asker(mem, PLANS["q01"]["plan"], hits, v, st).ask(PLANS["q01"]["text"], tz="UTC")
    assert res["verify"]["p"] == [1.0, 1.0]
    assert res["verify"]["p_raw"] == [0.99996, 0.99999]
    assert res["verify"]["used"] == 0
    stream = [{"video": "v1", "offset_s": 0.0, "length_s": 120.0, "actions": [{"cls": "c1", "start": 49.0, "end": 53.0}]}]
    q = {"kind": "before", "expected": {"cls": "c4", "start": 39.0, "end": 49.0, "anchor": "c1"}}
    cd = BM.chooser_diag(q, res, t, stream)
    assert cd["strongest"]["rank"] == res["verify"]["used"] == 0


def test_DEFECT_m198_anchor_runs_have_a_duration(mem):
    """Replay M198 multi-second anchor spans through PastAsker.choose: runs span > PAIR_S, not 0 or 1 pair."""
    ans_path = M198_DIR / "answers.json"
    if not ans_path.is_file():
        pytest.skip("stored M198 folder is absent")
    ans = json.loads(ans_path.read_text())
    multi = [a for a in ans if a["kind"] in ("before", "after") and a["verify"].get("run_ms")
             and (a["verify"]["spans"][a["verify"]["used"]][1] - a["verify"]["spans"][a["verify"]["used"]][0]) >= 4000]
    assert len(multi) == 6
    for a in multi:
        lo, hi = a["verify"]["spans"][a["verify"]["used"]]
        st = store(lo - 1000, hi + 3000)
        v = PVerifier(lambda ms: 0.9)
        _, vi = asker(mem, PLANS["q02"]["plan"], [row(lo, hi, a["id"])], v, st).choose("opening", [row(lo, hi, a["id"])], [], pairs=True)
        assert vi["run_ms"][1] - vi["run_ms"][0] > int(M.PAIR_S * 1000), a["id"]


# ------------------------------------------------------------------ Additional T349 checks

def test_single_moment_with_gap_gt_3s_splits_into_two_runs(mem):
    t = WALL0
    st = store(t, t + 40_000)
    v = PVerifier(lambda ms: 0.9 if ms in (t + 10_000, t + 20_000) else 0.01)
    hits = [row(t + 10_000, t + 22_000, "r")]
    _, vi = asker(mem, PLANS["q11"]["plan"], hits, v, st).choose("opening", hits, [], every=True, pairs=True)
    assert vi["run_ms"] == [t + 10_000, t + 11_000]
    assert vi["also_ms"] == [t + 20_000]


def test_chooser_diag_reads_stored_m198_without_p_raw():
    ans_path = M198_DIR / "answers.json"
    if not ans_path.is_file():
        pytest.skip("stored M198 folder is absent")
    ans = json.loads(ans_path.read_text())
    plan = BM.plan(rule="t310")
    by_id = {r["id"]: r for r in BM.read_rows()}
    stream = BM.stream_of([by_id[v["video"]] for v in plan["videos"]])
    bad = []
    for a in ans:
        cd = BM.chooser_diag(a, a, a["wall0_ms"], stream)
        if cd and cd["strongest"] and cd["strongest"]["rank"] != a["verify"]["used"]:
            bad.append((a["id"], a["verify"]["used"], cd["strongest"]["rank"]))
    assert bad == [("q13", 4, 2), ("q16", 6, 5), ("q17", 0, 2)]


def test_false_positive_arm_require_adjacent_default_off(mem):
    t = WALL0
    st = store(t, t + 40_000)
    hits = [row(t + 10_000, t + 16_000, "r0"), row(t + 20_000, t + 26_000, "r1")]
    # r0 has one isolated passing pair (10 s); r1 has two adjacent passing pairs (20 s, 22 s)
    ps = {t + 10_000: 0.95, t + 20_000: 0.8, t + 22_000: 0.85}
    a = asker(mem, PLANS["q02"]["plan"], hits, PVerifier(lambda ms: ps.get(ms, 0.01)), st)
    _, vi_default = a.choose("opening", hits, [], pairs=True)
    assert vi_default["used"] == 0 and not vi_default["uncertain"]
    _, vi_adj = a.choose("opening", hits, [], pairs=True, require_adjacent=True)
    assert vi_adj["used"] == 1 and vi_adj["passed"] == 1 and not vi_adj["uncertain"]


def test_false_positive_arm_prior_d0_default_off(mem):
    t = WALL0
    st = store(t, t + 20_000)
    hits = [row(t + 10_000, t + 12_000, "r0")]
    p = 0.85
    d = math.log(p / (1.0 - p))
    a = asker(mem, PLANS["q02"]["plan"], hits, PVerifier(lambda ms: p), st)
    _, vi_default = a.choose("opening", hits, [], pairs=True)
    assert not vi_default["uncertain"] and vi_default["p_raw"][0] == pytest.approx(p)
    _, vi_prior = a.choose("opening", hits, [], pairs=True, prior_d0=d + 1.0, prior_alpha=1.0)
    assert vi_prior["uncertain"] and vi_prior["passed"] == 0 and vi_prior["p_raw"][0] < M.VERIFY_P
