"""T350: memory v2 search — no-time plans, kept objects, one search per phrase, RRF floor, whole-frame JPEG passthrough."""
import io
import json
import pathlib
import re
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from secondlook.watch import keyframes as K
from secondlook.watch import memory as M
from secondlook.watch import vllm_backend as VB

RUNS = {"M191": "20261128T020353", "M194": "20261128T042031", "M195": "20261128T051631", "M198": "20261128T115619"}
TIME_CUES = re.compile(r"\b(last|ago|earlier|today|yesterday|minutes?|hours?|seconds?|morning|evening|tonight|am|pm|\d+)\b", re.IGNORECASE)


def _answers(run: str) -> list[dict]:
    p = ROOT / "logs/t305" / RUNS[run] / "answers.json"
    if not p.exists():
        pytest.skip(f"stored run {p} is absent")
    return json.loads(p.read_text())


def _keyframe(w: int = 640, h: int = 360) -> bytes:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([x * 255 / w, y * 255 / h, (x + y) * 127 / (w + h)], -1)
    img = np.clip(base + rng.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="JPEG", quality=85)
    return b.getvalue()


@pytest.fixture
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=lambda: 1_800_000.0, tick_s=0.05)
    yield m
    m.close()


# ---------------------------------------------------------------- Req 1 (F23 C1a): no-time plans normalised to none
@pytest.mark.parametrize("run", list(RUNS))
def test_c1a_relative_null_without_time_cue_normalised_to_none(mem, run):
    for x in _answers(run):
        if not TIME_CUES.search(x["text"]):
            raw = json.dumps(x["plan"])
            a = M.PastAsker(mem, lambda *_, r=raw: r, clock=lambda: 1_800_000.0)
            p = a.plan2(x["text"])
            assert p.time.kind == "none", (x["id"], x["text"])
            res = a.ask(x["text"], tz="UTC")
            assert res["time_note"] is None and a.counts["time_ignored"] == 0


def test_c1a_parse_relative_fallback_kept_for_real_cues(mem):
    raw = {"intent": "when", "person": None, "who": None, "verb": "holding", "object": "a book",
           "anchor": None, "relation": None, "time": {"kind": "relative", "amount": None, "unit": None, "start": None, "end": None}}
    a = M.PastAsker(mem, lambda *_: json.dumps(raw), clock=lambda: 1_800_000.0)
    p = a.plan2("When was someone holding a book in the last 10 minutes?")
    assert p.time.kind == "none"
    lo, hi, why = M.resolve_time2(p.time, 1_800_000_000_000, 0, "When was someone holding a book in the last 10 minutes?")
    assert why is None and lo == 1_800_000_000_000 - 600_000 and hi == 1_800_000_000_000


# ---------------------------------------------------------------- Req 2 & 8 (F23 C2a, F31 B8): kept objects & when fallback
def test_b8_clean_object_keeps_remaining_phrase_and_drops_bare_indefinite():
    assert M.clean_object("something") is None
    assert M.clean_object("something on a table") == "on a table"


def test_c2a_m198_q13_when_fallback_keeps_table_in_event(mem):
    q13 = next(x for x in _answers("M198") if x["id"] == "q13")
    st = K.KeyframeStore(None, None, ram_mb=10)
    now = 1_800_000_000_000
    mem.observe_scene(session="s", text="P1 puts a cup on a table.", t_ms=now - 5000, labels=["P1"])
    assert mem.flush(5)
    st.add("s", now - 5000, _keyframe(), [])
    calls = []

    def verify(items):
        calls.append(items)
        return [0.9] * len(items)

    a = M.PastAsker(mem, lambda *_: json.dumps(q13["plan"]), keyframes=st, clock=lambda: now / 1000.0, verify=verify)
    a.ask(q13["text"], tz="UTC")
    assert calls and "table" in calls[0][0]["event"]


# ---------------------------------------------------------------- Req 3 (F23 C3c): STOPWORDS includes somewhere / something
def test_c3c_stopwords_filter_somewhere_and_something():
    for w in ("somewhere", "something", "someone", "person"):
        assert w in M.STOPWORDS
    assert M.fts_query("someone putting something on a table") == '"putting" OR "table"'
    assert M.fts_query("putting a bag somewhere") == '"putting" OR "bag"'


# ---------------------------------------------------------------- Req 4 (F21 C3a): one search per phrase
class _FakeMem:
    def __init__(self):
        self.n = {"search": 0, "search_meaning": 0}

    def search(self, phrase, **k):
        self.n["search"] += 1
        return [{"rid": 1, "session": "s", "person": None, "person_id": None, "start_ms": 1000, "end_ms": 2000, "text": "x",
                 "source": "caption"}]

    def search_meaning(self, phrase, **k):
        self.n["search_meaning"] += 1
        return []

    def query(self, **k):
        return {"rows": []}


class _FakeKF:
    def __init__(self):
        self.nearest_n = 0

    def nearest(self, q, lo, hi, session, k):
        self.nearest_n += 1
        return []

    def window(self, lo, hi, session, n):
        return []


class _FakeClip:
    ready = True

    def __init__(self):
        self.n = 0

    def embed_texts(self, texts):
        self.n += 1
        return [[1.0, 0.0]]


def _fake_asker(mem, kf, clip):
    a = M.PastAsker.__new__(M.PastAsker)
    a.memory, a.keyframes, a.clip, a.verify = mem, kf, clip, (lambda items: [0.9] * len(items))
    a.keep_days = 30.0
    a.frames = M.RELOOK_FRAMES
    a.relook = None
    a.clock = lambda: 100.0
    a.counts = {k: 0 for k in ("asked", "v1", "relook", "text_only", "no_frames", "relook_failed", "time_ignored",
                               "search_failed", "verified", "verify_passed", "verify_uncertain", "verify_no_frames",
                               "verify_failed")}
    return a


def test_c3a_anchor_of_and_when_path_search_each_list_once():
    mem, kf, clip = _FakeMem(), _FakeKF(), _FakeClip()
    a = _fake_asker(mem, kf, clip)
    a.anchor_of("someone sitting down", 0, 10_000, "s", [])
    assert (mem.n["search"], mem.n["search_meaning"], clip.n, kf.nearest_n) == (1, 1, 1, 1)

    mem2, kf2, clip2 = _FakeMem(), _FakeKF(), _FakeClip()
    a2 = _fake_asker(mem2, kf2, clip2)
    plan = M.AskPlan2(intent="when", verb="sitting", object="down", time=M.TimeSpec(kind="none"))
    a2._ask2(plan, "When was someone sitting down?", 100_000, lambda *_: 0, None, None, "s", 0.0, 0.0)
    assert (mem2.n["search"], mem2.n["search_meaning"], clip2.n, kf2.nearest_n) == (1, 1, 1, 1)


# ---------------------------------------------------------------- Req 5 (F23 C5): cosine floor keeps rank-1 word hit ahead
def _row(rid, s, e):
    return {"rid": rid, "text": rid, "session": "s", "person": None, "person_id": None, "source": "scene", "start_ms": s,
            "end_ms": e, "score": 0.0}


def test_c5_fuse_and_net_keep_rank1_word_match_ahead_of_low_sim_meaning():
    asker = object.__new__(M.PastAsker)
    exact, noisy, x = _row("exact", 0, 1000), _row("noisy", 5000, 9000), _row("x", 20000, 21000)
    lists = {"fts": [exact], "meaning": [noisy, x, exact], "pictures": [{"session": "s", "t_ms": 6000, "score": 0.2}]}
    fused = asker._fuse(lists)
    assert fused[0]["rid"] == "exact"

    asker._text_lists = lambda *a, **k: {"fts": [exact], "meaning": [noisy, x, exact]}
    asker._picture_hits = lambda *a, **k: [{"session": "s", "t_ms": 6000, "score": 0.2}]
    net = asker.net("putting a cup", M.ANCHOR_SOURCES, 0, 10**9, None)
    assert net[0].get("rid") == "exact"


# ---------------------------------------------------------------- Req 6 (F23 C6): check_jpeg whole-frame passthrough
def test_c6_whole_frame_unchanged_and_decode_frames_size_matches():
    j = _keyframe(640, 360)
    assert M.check_jpeg(j) == j
    a = VB.decode_frames([j], VB.LONG_SIDE)[0]
    b = VB.decode_frames([M.check_jpeg(j)], VB.LONG_SIDE)[0]
    assert a.size == b.size == (448, 252)
    cropped = M.check_jpeg(j, box=[100, 50, 200, 300])
    assert cropped != j
    assert Image.open(io.BytesIO(cropped)).size == (130, 326)
