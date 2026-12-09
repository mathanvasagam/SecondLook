"""T311: memory v2 harness defects found in the M195 answers (logs/t305/20261128T051631/answers.json; fixture
tests/unit/m195_plans_t311.json): (1) a person label the question does not name, (2) one frame per long moment, (3) an event phrase
that is not a picture, (4) malformed objects, (5) the other defects of that kind (a filler verb)."""
import io
import json
import pathlib
import sys

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from secondlook.watch import keyframes as K
from secondlook.watch import memory as M

FIX = json.loads((ROOT / "tests" / "unit" / "m195_plans_t311.json").read_text())
M195 = {q["id"]: q for q in FIX["M195"]}
M194 = {q["id"]: q for q in FIX["M194"]}
V01 = FIX["M195_q01_verify"]
WALL0 = V01["wall0_ms"]
NOW = WALL0 + 600_000
S = "s1"


class Clock:
    def __call__(self):
        return NOW / 1000.0


def jpeg(size=(640, 360), color=(120, 80, 40)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def planner(plan: dict):
    return lambda system, text, schema: json.dumps(plan)


@pytest.fixture
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=Clock(), tick_s=0.05)
    yield m
    m.close()


def caption(m, person, text, t_s):
    assert m.observe_caption(session=S, person=person, text=text, t_ms=WALL0 + int(t_s * 1000))


def row(lo_ms, hi_ms, rid, person="scene", source="scene"):
    return {"rid": rid, "session": S, "person": person, "person_id": None if person == "scene" else f"{person}@{S}", "source": source,
            "start_ms": int(lo_ms), "end_ms": int(hi_ms), "text": "P1 fixes their hair.", "kind": "row", "lists": ["fts"], "rrf": 0.01}


class Verifier:
    """p(yes) of each item's one frame by its time: `yes(t_ms)` -> bool."""

    def __init__(self, yes=lambda t: False):
        self.yes, self.calls = yes, []

    def __call__(self, items):
        self.calls.append(items)
        return [0.9 if self.yes(it["t_ms"][0]) else 0.01 for it in items]


def asker(mem, plan, hits, verify, st, relook=None):
    a = M.PastAsker(mem, planner(plan), keyframes=st, clock=Clock(), verify=verify, relook=relook)
    seen = {"candidates": [], "net": []}

    def cands(phrase, *x, **k):
        seen["candidates"].append(phrase)
        return hits

    def net(phrase, *x, **k):
        seen["net"].append(phrase)
        return hits
    a.candidates, a.net = cands, net
    a.seen = seen
    return a


def store(lo_ms, hi_ms, step_ms=1000, size=(640, 360), tracks=()):
    st = K.KeyframeStore(None, None, ram_mb=60)
    j = jpeg(size)
    for t in range(int(lo_ms), int(hi_ms), step_ms):
        st.add(S, t, j, list(tracks))
    return st


# ---------------------------------------------------------------- 1: no invented person label

@pytest.mark.parametrize("qid", [f"q{i:02d}" for i in range(1, 11)])
def test_the_m195_before_after_plans_keep_no_label(mem, qid):
    q = M195[qid]
    assert q["plan"]["person"] == "P1" and "P1" not in q["text"]      # the stored defect
    for run in (M195, M194):
        p = M.PastAsker(mem, planner(run[qid]["plan"]), clock=Clock()).plan2(run[qid]["text"])
        assert p.person is None and p.who is None


def test_a_label_is_used_only_when_the_question_names_it(mem):
    plan = dict(M195["q02"]["plan"])
    p = M.PastAsker(mem, planner(plan), clock=Clock()).plan2("What was P23 doing after they finished putting groceries somewhere?")
    assert p.person == "P23" and p.who is None
    assert M.label_in_text("what did p 7 do") == "P7" and M.label_in_text("What was the person doing?") is None
    who = dict(plan, person=None, who="P4")      # a label as `who` without the question naming it: no one
    assert M.PastAsker(mem, planner(who), clock=Clock()).plan2(M195["q02"]["text"]).person is None


@pytest.mark.parametrize("who, text, kept", [
    ("the man in the red shirt", "What was the man in the red shirt doing before the bus arrived?", True),
    ("person holding a blue bag", "When did the person holding a blue bag sit down?", True),
    ("the person", "What was the person doing before they started fixing their hair?", False),
    ("someone", "When was someone holding a shoe?", False),
    ("they", "What did they do after opening the door?", False),
    ("the woman in green", "What was the person doing after they finished putting a dish somewhere?", False),      # not asked
])
def test_who_is_kept_only_when_the_question_describes_someone(mem, who, text, kept):
    plan = dict(M195["q01"]["plan"], person=None, who=who)
    p = M.PastAsker(mem, planner(plan), clock=Clock()).plan2(text)
    assert (p.who == who) is kept and (p.who is None) is not kept and p.person is None


def test_with_no_label_the_check_the_notes_and_the_relook_see_everyone(mem):
    """M195 q02: P1 named by the planner; the stream's person there was another label. No crop to P1, P23's rows in the notes."""
    caption(mem, "P23", "putting groceries on the counter", 100)
    caption(mem, "P23", "opening the fridge", 108)
    caption(mem, "P1", "holding a clipboard", 5)
    assert mem.flush(5)
    box = [10, 10, 200, 300]
    st = store(WALL0 + 95_000, WALL0 + 130_000, tracks=[{"label": "P1", "id": 1, "box": box}, {"label": "P23", "id": 2, "box": box}])
    seen = {}

    def relook(frames, prompt, span_s):
        seen.update(prompt=prompt, sizes=[Image.open(io.BytesIO(f)).size for f in frames])
        return "They opened the fridge."
    hits = [row(WALL0 + 100_000, WALL0 + 104_000, "r100")]
    v = Verifier(lambda t: t == WALL0 + 102_000)
    a = asker(mem, M195["q02"]["plan"], hits, v, st, relook)
    res = a.ask(M195["q02"]["text"], tz="UTC")
    assert res["plan"]["person"] is None and res["people"] == []
    assert all(Image.open(io.BytesIO(it["frames"][0])).size == (640, 360) for it in v.calls[0])      # whole frames, not P1's crop
    assert "opening the fridge" in seen["prompt"] and "cut out of the frame" not in seen["prompt"]
    assert all(s == (640, 360) for s in seen["sizes"])


# ---------------------------------------------------------------- 2: every span at a 2 s stride, the best frame

def test_stride_pick_takes_the_first_then_every_frame_2_s_on():
    fr = [K.Keyframe(S, t, b"", ()) for t in (0, 900, 2000, 2500, 3999, 4100, 7000)]
    assert [k.t_ms for k in M.stride_pick(fr)] == [0, 2000, 4100, 7000] and M.stride_pick([]) == []
    assert (M.VERIFY_STRIDE_S, M.VERIFY_MAX_FRAMES, M.VERIFY_LONG_SIDE) == (2.0, 120, 448)


def test_m195_q01_spans_are_checked_on_every_2_s_frame_and_the_best_frame_times_the_event(mem):
    spans = V01["spans"]
    hits = [row(lo, hi, f"r{i}") for i, (lo, hi) in enumerate(spans)]
    st = store(min(s[0] for s in spans) - 2000, max(s[1] for s in spans) + 2000)
    anchor_at = WALL0 + int(V01["expected"]["anchor_start"] * 1000)      # fixing hair from 12.2 s (rank 0's span starts at 14.7 s)
    v = Verifier(lambda t: anchor_at <= t <= anchor_at + 5000)
    a = asker(mem, M195["q01"]["plan"], hits, v, st)
    res = a.ask(M195["q01"]["text"], tz="UTC")
    vi = res["verify"]
    # a span with no keyframe inside (under 1 s long) is checked on the nearest one within +-1 s, as before
    expect = [len(M.stride_pick(st.window(lo, hi, S, M.SPAN_ALL))) or len(st.window(lo - 1000, hi + 1000, S, 1)) for lo, hi in spans]
    # T312: an anchor is checked on frame pairs (each strided keyframe and the one 1 s on): two pictures per item, at most 120
    # images (60 pairs) in rank order
    left, want = M.VERIFY_MAX_FRAMES, []
    for n in expect:
        want.append(2 * min(n, left // 2))
        left -= want[-1]
    assert vi["frames"] == want and vi["images"] == sum(want) == 120 and vi["items"] == 60 == len(v.calls[0])
    assert expect[0] == 11 and max(expect) > 1      # the 22 s rank-0 span: 11 items, not one
    assert len(v.calls) == 1 and all(len(it["frames"]) == 2 for it in v.calls[0])      # one batched call, a pair per item
    assert all(max(Image.open(io.BytesIO(f)).size) == 640 for it in v.calls[0] for f in it["frames"])
    assert vi["used"] == 0 and vi["p_used"] == 0.9
    first = spans[0][0]
    assert vi["frame_ms"][0] == first and V01["frame_ms"][0] - first == 12_000      # M195 checked one frame 12 s into the span
    assert res["anchor_ms"] == first and (res["from_ms"], res["to_ms"]) == (first - 20_000, first)      # 1c54b0c: 20 s


def test_the_cap_is_120_frames_in_rank_order(mem):
    t = WALL0
    hits = [row(t + i * 60_000, t + i * 60_000 + 40_000, f"r{i}") for i in range(10)]      # 10 moments of 40 s: 21 frames each
    st = store(t, t + 10 * 60_000)
    v = Verifier(lambda ms: ms == t + 9 * 60_000)      # only the last-ranked moment shows it: never checked
    a = asker(mem, dict(M195["q11"]["plan"]), hits, v, st)
    res = a.ask(M195["q11"]["text"], tz="UTC")
    vi = res["verify"]
    # T312: a "when" moment on frame pairs: the cap is 120 images, 60 pairs (21 pairs of 42 images per 40 s moment)
    assert len(v.calls[0]) == 60 and vi["images"] == 120 and vi["frames"] == [42, 42, 36] + [0] * 7 and vi["checked"] == 3
    assert vi["p"][3:] == [None] * 7 and vi["uncertain"]
    assert [it["t_ms"][0] for it in v.calls[0][:3]] == [t, t + 2000, t + 4000]


def test_the_strongest_frame_sets_the_moment_and_ties_take_the_longer_run(mem):
    t = WALL0
    hits = [row(t + 10_000, t + 30_000, "long"), row(t + 100_000, t + 100_000, "point")]
    st = store(t, t + 200_000)
    p = {t + 22_000: 0.95, t + 24_000: 0.7, t + 100_000: 0.95, t + 14_000: 0.6}

    class PV(Verifier):
        def __call__(self, items):
            self.calls.append(items)
            return [p.get(it["t_ms"][0], 0.0) for it in items]
    a = asker(mem, dict(M195["q11"]["plan"]), hits, PV(), st)
    res = a.ask(M195["q11"]["text"], tz="UTC")
    vi = res["verify"]
    assert vi["p"] == [0.95, 0.95] and vi["frame_ms"] == [t + 22_000, t + 100_000]
    # T349: every passing item counts; 14 s passes (0.6), its pair ends 7 s before 22 s so it forms its own run (1c54b0c: the run
    # gap is 6 s from a pair's last frame; was 16 s under the 3 s gap). 22 s ties 100 s at 0.95 and its run (22, 24 s) is the longer
    # (1c54b0c item 6). "Also seen" names only runs with p >= max(0.65, 0.95 - 0.15): 100 s, not 14 s (0.6)
    assert vi["used"] == 0 and res["at_ms"] == t + 22_000 and vi["also_ms"] == [t + 100_000]


@pytest.mark.parametrize("size, box, want", [((640, 360), None, None), ((320, 240), None, None),
                                             ((640, 360), [100, 50, 200, 300], (130, 326)),      # box + 15% each side
                                             ((1280, 720), [100, 100, 900, 600], (448, 285))])      # 1020 x 650 cut, then 448
def test_checked_pictures_are_at_most_448_px_on_the_long_side(size, box, want):
    j = jpeg(size)
    out = M.check_jpeg(j, box)
    if want is None:
        assert out == j      # small and uncut: the keyframe as stored (no extra JPEG generation)
    else:
        assert Image.open(io.BytesIO(out)).size == want


# ---------------------------------------------------------------- 3: the event as a picture shows it

@pytest.mark.parametrize("phrase, want", [
    ("they finished throwing food somewhere", "someone throwing food somewhere"),
    ("they finished putting a box somewhere", "someone putting a box somewhere"),
    ("they were putting a box somewhere", "someone putting a box somewhere"),
    ("she was walking", "someone walking"),
    ("the person was on the phone", "someone on the phone"),
    ("after he stopped eating", "someone eating"),
    ("the bus arrived", "the bus arrived"),
])
def test_the_event_is_a_present_tense_action(phrase, want):
    assert M.event_text(phrase) == want


def test_every_m195_anchor_is_checked_and_searched_as_the_same_present_tense_phrase(mem):
    st = store(WALL0, WALL0 + 10_000)
    for qid in [f"q{i:02d}" for i in range(1, 11)]:
        q = M195[qid]
        v = Verifier()
        a = asker(mem, q["plan"], [row(WALL0 + 2000, WALL0 + 4000, "r")], v, st)
        a.ask(q["text"], tz="UTC")
        ev = v.calls[0][0]["event"]
        assert ev.startswith("someone ") and not any(w in ev.split() for w in ("they", "started", "finished", "was", "were")), ev
        assert v.calls[0][0]["question"] == f"Do these pictures show {ev}? Answer yes or no."      # T312: a frame pair
        assert a.seen["net"] == [ev] and a.seen["candidates"] == [ev]      # the same phrase feeds the net


def test_a_when_question_feeds_the_net_the_checked_phrase(mem):
    st = store(WALL0, WALL0 + 10_000)
    v = Verifier()
    a = asker(mem, M195["q14"]["plan"], [row(WALL0 + 2000, WALL0 + 4000, "r")], v, st)
    a.ask(M195["q14"]["text"], tz="UTC")
    assert v.calls[0][0]["event"] == "someone putting a sandwich" and a.seen["net"] == ["someone putting a sandwich"]


# ---------------------------------------------------------------- 4: malformed objects

@pytest.mark.parametrize("obj, want", [("on?", None), ("with", None), ("a sandwich somewhere", "a sandwich"), ("something", None),
                                       ("a book", "a book"), ("the door.", "the door"), ("  ", None), (None, None),
                                       ("on the table?", "on the table")])
def test_objects_lose_punctuation_and_filler_and_a_bare_preposition_is_none(obj, want):
    assert M.clean_object(obj) == want


@pytest.mark.parametrize("qid, obj, event", [("q17", None, "someone playing"), ("q18", None, "someone playing"),
                                             ("q14", "a sandwich", "someone putting a sandwich")])
def test_the_m195_object_plans_check_the_action_or_the_clean_object(mem, qid, obj, event):
    q = M195[qid]
    assert M.PastAsker(mem, planner(q["plan"]), clock=Clock()).plan2(q["text"]).object == obj
    v = Verifier()
    a = asker(mem, q["plan"], [row(WALL0 + 2000, WALL0 + 4000, "r")], v, store(WALL0, WALL0 + 10_000))
    a.ask(q["text"], tz="UTC")
    assert v.calls[0][0]["event"] == event


# ---------------------------------------------------------------- 5: a filler verb

@pytest.mark.parametrize("qid", ["q02", "q04", "q06", "q07", "q08", "q10"])
def test_the_filler_verb_doing_is_no_verb(mem, qid):
    for run in (M195, M194):
        assert run[qid]["plan"]["verb"] == "doing"
        assert M.PastAsker(mem, planner(run[qid]["plan"]), clock=Clock()).plan2(run[qid]["text"]).verb is None
    assert M.clean_verb("turning on") == "turning on" and M.clean_verb("Doing?") is None


def test_the_chooser_diagnostic_replays_t311_records_on_their_event_times():
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_memory_t305 as BM
    t0 = WALL0
    stream = [{"video": "v1", "offset_s": 0.0, "length_s": 60.0, "description": "", "objects": [],
               "actions": [{"cls": "c1", "start": 28.0, "end": 31.0}, {"cls": "c4", "start": 20.0, "end": 27.0}]}]
    q = {"kind": "before", "expected": {"cls": "c4", "start": 20.0, "end": 27.0, "anchor": "c1"}}
    old = {"verify": {"status": "ok", "used": 0, "spans": [[t0 + 5_000, t0 + 40_000]], "p": [0.9]}}
    new = {"verify": dict(old["verify"], frame_ms=[t0 + 29_000], images=18, frames=[18])}
    assert BM.chooser_diag(q, old, t0, stream)["run"]["s"] == [5.0, 40.0]      # a stored record: its spans, as before
    d = BM.chooser_diag(q, new, t0, stream)
    assert d["run"]["s"] == [29.0, 29.0] and d["strongest_run"]["in_window"] and d["expected_in_checked"]
