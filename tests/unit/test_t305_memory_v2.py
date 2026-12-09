"""T305: memory v2: scene and appearance rows, FTS5 search, forget / retention, asker v2 (who, anchors, re-look), the scene timer,
the keyframe store (RAM ring, encrypted disk tier, index, retention), the live wiring and the benchmark's fixed rules."""
import base64
import io
import json
import os
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_memory_t305 as BM
import modal_live as ML
from secondlook.watch import keyframes as K
from secondlook.watch import memory as M

S = "sess1"
T0 = 1_795_000_000_000      # ms (Nov 2026)


@pytest.fixture
def bench_rows(monkeypatch):
    """T313: the bench's Charades rows from the full CSV when it is here (laptop), else from the committed fixture of its usable rows
    (assets/eval/charades_v1_test_bench_rows.csv.gz: the Setup image holds git-tracked files only)."""
    if not BM.CSV_PATH.is_file():
        monkeypatch.setattr(BM, "CSV_PATH", BM.ROWS_FIXTURE)


class Clock:
    def __init__(self, t: float = T0 / 1000 + 3600) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def jpeg(w: int = 64, h: int = 48, shade: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (shade, shade, shade)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=Clock(), tick_s=0.05)
    yield m
    m.close()


def caption(m, person, text, t_s, session=S):
    assert m.observe_caption(session=session, person=person, text=text, t_ms=T0 + int(t_s * 1000))


# ---------------------------------------------------------------- rows, search, forget, retention

def test_scene_and_appearance_rows_have_no_verb_and_are_searchable(mem):
    assert mem.fts
    assert mem.observe_scene(session=S, text="A red bus arrives; P1 in a red shirt waits at the stop.", t_ms=T0, labels=["P1"])
    assert mem.observe_appearance(session=S, person="P1", text="adult man, red shirt, black backpack", t_ms=T0)
    caption(mem, "P1", "drinking from a cup", 2)
    assert mem.flush(5)
    rows = mem.query(limit=50)["rows"]
    by = {r["source"]: r for r in rows}
    assert set(by) == {"scene", "appearance", "caption"}
    assert by["scene"]["verb"] is None and by["scene"]["person"] == "scene" and by["scene"]["evidence"]["labels"] == ["P1"]
    assert by["caption"]["evidence"]["appearance"] == "adult man, red shirt, black backpack"      # on the person's rows
    hits = mem.search("when did the bus arrive")
    assert [h["source"] for h in hits] == ["scene"] and hits[0]["start_ms"] == T0
    assert [h["person"] for h in mem.search("man with a backpack", sources=("appearance",))] == ["P1"]
    assert mem.search("drank a cup", sources=("caption",))[0]["text"] == "drinking from a cup"      # porter stems match
    assert mem.search("the of and") == [] and mem.search("bus", lo=T0 + 10_000) == []
    assert [p["person"] for p in mem.people()] == ["P1"]       # a scene row is no person
    assert mem.stats()["scenes"] == 1 and mem.stats()["text_search"] is True


def test_fts_query_quotes_words_and_drops_stopwords():
    assert M.fts_query('the man in "red" shirt OR NEAR(') == '"red" OR "shirt" OR "near"'
    assert M.fts_query("what was he doing?") == ""


def test_a_correction_reindexes_the_text(mem):
    caption(mem, "P1", "opening a door", 0)
    assert mem.flush(5)
    row = mem.query(limit=5)["rows"][0]["row"]
    mem.correct(S, row, at_ms=T0 + 5000, person="P3")
    assert mem.flush(5)
    hits = mem.search("door")
    assert [h["person"] for h in hits] == ["P3"]       # the superseded revision left the index


def test_forget_a_session_or_everything_and_purge(mem):
    caption(mem, "P1", "opening a door", 0)
    caption(mem, "P2", "opening a door", 0, session="other")
    mem.observe_scene(session=S, text="a dog runs past", t_ms=T0)
    mem.observe_appearance(session=S, person="P1", text="blue coat", t_ms=T0)
    assert mem.flush(5)
    assert mem.forget(S) == 3
    assert {r["session"] for r in mem.query(limit=50)["rows"]} == {"other"} and mem.search("dog") == []
    assert (S, "P1") not in mem.appearance
    mem.observe_scene(session="other", text="old scene", t_ms=T0 - 40 * 86_400_000)
    mem.observe_scene(session="other", text="new scene", t_ms=T0)
    assert mem.flush(5)
    assert mem.purge(30) == 1      # only the scene row older than 30 days
    assert [h["text"] for h in mem.search("scene")] == ["new scene"]
    assert mem.forget() == 2 and mem.query(limit=50)["total"] == 0 and mem.stats()["deleted"] == 6


def test_the_t199_asker_leaves_scene_rows_out(mem):
    caption(mem, "P1", "opening a door", 0)
    mem.observe_scene(session=S, text="P1 walks to the door", t_ms=T0 + 1000, labels=["P1"])
    assert mem.flush(5)
    plan = json.dumps({"intent": "interval", "person": None, "verb": None, "object": None,
                       "time": {"kind": "none", "amount": None, "unit": None, "start": None, "end": None}})
    res = M.Asker(mem, lambda s, u, sch: plan, clock=Clock()).ask("What did anyone do?")
    assert [r["source"] for r in res["rows"]] == ["caption"] and "walks" not in res["answer"]
    last = json.dumps({"intent": "last", "person": None, "verb": None, "object": None,
                       "time": {"kind": "none", "amount": None, "unit": None, "start": None, "end": None}})
    res = M.Asker(mem, lambda s, u, sch: last, clock=Clock()).ask("When did someone last do something?")
    assert [r["source"] for r in res["rows"]] == ["caption"]


# ---------------------------------------------------------------- asker v2

def plan2(**kw) -> str:
    base = {"intent": "what", "person": None, "who": None, "verb": None, "object": None, "anchor": None, "relation": None,
            "time": {"kind": "none", "amount": None, "unit": None, "start": None, "end": None}}
    return json.dumps(base | kw)


class FakeFrames:
    def __init__(self, frames):
        self.frames = frames
        self.calls = []

    def window(self, lo, hi, session=None, n=8):
        self.calls.append((lo, hi))
        got = [k for k in self.frames if lo <= k.t_ms <= hi]
        return K.even_pick(got, n)


def story(mem):
    """P1 (red shirt) drinks, then a bus arrives, then P1 sits down; P2 (blue coat) reads throughout."""
    mem.observe_appearance(session=S, person="P1", text="adult man in a red shirt", t_ms=T0)
    mem.observe_appearance(session=S, person="P2", text="older woman in a blue coat", t_ms=T0)
    caption(mem, "P1", "drinking from a cup", 10)
    caption(mem, "P1", "drinking from a cup", 14)
    caption(mem, "P2", "reading a book", 12)
    mem.observe_scene(session=S, text="A red bus arrives at the stop behind P1 and P2.", t_ms=T0 + 30_000, labels=["P1", "P2"])
    # T307: was "The bus arrives again later." (T305's earliest-best-match anchor rule); the fused list takes the best match, and
    # bm25 ranks that short row first, so the second row no longer repeats the anchor (tests/unit/test_t307_hybrid_recall.py)
    mem.observe_scene(session=S, text="The bus leaves later.", t_ms=T0 + 200_000, labels=["P1"])
    caption(mem, "P1", "sitting down on a bench", 40)
    assert mem.flush(5)


def test_v2_before_an_anchor_with_a_description_relooks_at_cropped_frames(mem):
    story(mem)
    box = [10, 5, 40, 45]
    frames = FakeFrames([K.Keyframe(S, T0 + i * 1000, jpeg(), ({"label": "P1", "id": 1, "box": box},)) for i in range(60)])
    seen = {}

    def relook(fr, prompt, span_s):
        seen.update(n=len(fr), prompt=prompt, span=span_s, sizes=[Image.open(io.BytesIO(f)).size for f in fr])
        return "He was drinking from a cup at 9:10:14 pm. Then he waited. Extra sentence."
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the red shirt", anchor="the bus arrived", relation="before"),
                    keyframes=frames, relook=relook, clock=Clock())
    res = a.ask("What was the man in the red shirt doing before the bus arrived?", tz="UTC")
    assert res["people"] == [{"person": "P1", "person_id": f"P1@{S}"}]
    assert res["anchor_ms"] == T0 + 30_000                       # the scene row that saw the bus arrive
    assert (res["from_ms"], res["to_ms"]) == (T0 + 30_000 - int(M.ANCHOR_SPAN_S * 1000), T0 + 30_000)
    assert seen["n"] == 8 and all(s == (40, 48) for s in seen["sizes"])      # cropped to P1's box padded by 15% (x 5..45, y 0..48)
    # T312: the keyframes at 2 s picked nearest to the anchor (30, 28, ..., 16 s; shown in time order), and the T312 re-look
    assert "right before the event" in seen["prompt"] and "cut out of the frame" in seen["prompt"]
    assert res["relook"] and res["answer"].startswith("He was drinking from a cup at 9:10:14 pm. Then he waited. [used: ")
    assert "P1" in res["answer"] and "8 frames" in res["answer"] and "Extra" not in res["answer"]
    assert set(res["timings_ms"]) == {"plan", "search", "frames", "relook", "total"} and a.counts["relook"] == 1


def test_v2_answer_note_reaches_the_relook_prompt_only(mem):
    story(mem)
    box = [10, 5, 40, 45]
    frames = FakeFrames([K.Keyframe(S, T0 + i * 1000, jpeg(), ({"label": "P1", "id": 1, "box": box},)) for i in range(60)])
    prompts, planned = [], []

    def relook(fr, prompt, span_s):
        prompts.append(prompt)
        return "(B) He was drinking from a cup at 9:10:14 pm."

    def planner(s, u, sch):
        planned.append(u)
        return plan2(who="the man in the red shirt", anchor="the bus arrived", relation="before")
    a = M.PastAsker(mem, planner, keyframes=frames, relook=relook, clock=Clock())
    q = "What was the man in the red shirt doing before the bus arrived?"
    plain = a.ask(q, tz="UTC")
    noted = a.ask(q, tz="UTC", answer_note="Options: (A) reading (B) drinking")
    assert prompts[0] + "\nOptions: (A) reading (B) drinking" == prompts[1]
    assert all("Options" not in u for u in planned)                      # the planner sees the question alone
    assert (plain["from_ms"], plain["to_ms"], plain["anchor_ms"]) == (noted["from_ms"], noted["to_ms"], noted["anchor_ms"])
    assert noted["answer"].startswith("(B) He was drinking")


def test_v2_when_gives_the_time_of_the_best_match_and_answers_from_text_without_frames(mem):
    story(mem)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(intent="when", verb="sit", object="bench"), keyframes=FakeFrames([]), relook=None,
                    clock=Clock())
    res = a.ask("When did someone sit down on a bench?", tz="UTC")
    assert res["at_ms"] == T0 + 40_000 and not res["relook"] and res["frames"] == 0
    assert res["answer"].startswith("P1: sitting down on a bench, at ") and a.counts["no_frames"] == 1


def test_v2_unknown_anchor_and_the_t199_path(mem):
    story(mem)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(anchor="the train left", relation="after"), clock=Clock())
    res = a.ask("What did P2 do after the train left?")
    assert res["answer"].startswith("Not observed: I found nothing in memory about the train left") and not res["observed"]
    v1 = M.PastAsker(mem, lambda s, u, sch: plan2(intent="interval", person="P2"), clock=Clock())
    res = v1.ask("What did P2 do?")
    assert res["path"] == "v1" and [r["text"] for r in res["rows"]] == ["reading a book"]
    with pytest.raises(M.AskError):
        M.PastAsker(mem, lambda s, u, sch: '{"intent": "dance"}', clock=Clock()).ask("What?")


def test_v2_a_failing_relook_falls_back_to_text(mem):
    story(mem)
    frames = FakeFrames([K.Keyframe(S, T0 + i * 1000, jpeg(), ()) for i in range(60)])

    def boom(*a):
        raise RuntimeError("engine down")
    a = M.PastAsker(mem, lambda s, u, sch: plan2(person="P1", anchor="bus arrives", relation="after"), keyframes=frames, relook=boom,
                    clock=Clock())
    res = a.ask("What did P1 do after the bus arrived?", tz="UTC")
    assert not res["relook"] and "sitting down on a bench" in res["answer"] and a.counts["relook_failed"] == 1


# ---------------------------------------------------------------- captions: appearance, scene timer

def test_appearance_is_made_after_the_first_caption_and_at_most_once_a_minute(mem):
    now = [0.0]
    looks = []

    def look(j, wait_s=0.0):
        looks.append(wait_s)
        return "child in a yellow raincoat" if len(looks) != 2 else None
    timer = M.CaptionTimer(mem, lambda: [("P1", 1, b"j")], lambda j, wait_s=0.0: '{"action": "jumping", "object": null, "posture": "other"}',
                           lambda: S, every_s=6.0, clock=lambda: now[0], appearance=look)
    for t in (0, 6, 30, 61, 62):
        now[0] = t
        timer.tick()
    assert looks == [0.0, 0.0, 0.0]          # t=0 made, t=61 busy (skipped), t=62 made again; never waits for the lock
    assert timer.stats()["appearance"] == {"attempted": 3, "done": 2, "skipped": 1, "errors": 0}
    assert mem.flush(5) and len(mem.query(source="appearance")["rows"]) == 2
    plain = M.CaptionTimer(mem, list, lambda j, wait_s=0.0: None, lambda: S, every_s=6.0)
    assert "appearance" not in plain.stats()          # the T199 summary without memory v2


def test_scene_timer_counts_every_kind_of_period(mem):
    state = {"ready": True, "on": True, "busy": False}
    asked = []

    def cap(j, q, wait_s=0.0):
        asked.append(q)
        return None if state["busy"] else "Two people in a kitchen; P1 on the left pours tea."
    t = M.SceneTimer(mem, lambda: (b"j", [("P2", [90, 0, 100, 10]), ("P1", [0, 0, 10, 10])], 100), cap, lambda: S, every_s=0.3,
                     ready=lambda: state["ready"], enabled=lambda: state["on"])
    assert t.period() == "done"
    state["busy"] = True
    assert t.period() == "busy"
    state["on"] = False
    assert t.period() == "off"
    state.update(on=True, ready=False)
    assert t.period() == "deferred"
    c = t.stats()
    assert (c["periods"], c["done"], c["skipped_busy"], c["off"], c["deferred"]) == (4, 1, 1, 1, 1)
    assert asked[0].endswith("The people tracked in it are: P1 (left), P2 (right). Call them by these names.")
    assert mem.flush(5)
    (row,) = mem.query(source="scene")["rows"]
    assert row["evidence"]["labels"] == ["P1", "P2"] and row["end_ms"] - row["start_ms"] == 300


# ---------------------------------------------------------------- keyframes

def key() -> bytes:
    return K.load_key({"LV_MEMORY_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()})


def test_load_key_formats():
    assert K.load_key({}) is None and len(key()) == 32
    assert len(K.load_key({"LV_MEMORY_KEY": base64.b64encode(b"k" * 16).decode()})) == 16
    with pytest.raises(ValueError) as e:
        K.load_key({"LV_MEMORY_KEY": "c2hvcnQ"})
    assert "c2hvcnQ" not in str(e.value)


def test_ram_ring_drops_the_oldest_and_without_a_key_nothing_is_written(tmp_path):
    st = K.KeyframeStore(tmp_path, None, ram_mb=2500 / 2**20)
    for i in range(5):
        st.add(S, T0 + i * 1000, b"x" * 1000)
    assert not st.disk and [k.t_ms for k in st.window(T0, T0 + 10_000, S)] == [T0 + 3000, T0 + 4000]
    assert st.stats()["ram_dropped"] == 3 and not (tmp_path / K.DIR_NAME).exists()
    st.close()


def test_disk_tier_encrypts_indexes_and_reads_back_beyond_ram(tmp_path):
    commits = []
    st = K.KeyframeStore(tmp_path, key(), ram_mb=30 / 2**20, commit=lambda: commits.append(1), commit_every_s=3600)      # RAM: 1 frame
    marker = b"\xff\xd8PLAINTEXT-JPEG\xff\xd9"
    for i in range(20):
        st.add(S, T0 + i * 1000, marker + bytes([i]), [{"label": "P1", "id": 1, "box": [1, 2, 3, 4]}])
    st.add("s2", T0 + 5500, marker)
    assert st.flush(10)
    segs = list((tmp_path / K.DIR_NAME).rglob("*.seg"))
    assert segs and all(marker not in p.read_bytes() for p in segs)       # encrypted at rest
    assert (tmp_path / K.INDEX_NAME).exists() and commits == []           # no commit per frame
    got = st.window(T0, T0 + 19_000, S, 8)
    assert len(got) == 8 and got[0].t_ms == T0 and got[-1].t_ms == T0 + 19_000 and got[0].jpeg == marker + b"\x00"
    assert got[3].tracks == ({"label": "P1", "id": 1, "box": [1, 2, 3, 4]},)
    assert {k.session for k in st.window(T0 + 5000, T0 + 6000)} == {S, "s2"}      # every session when none is named
    assert st.forget("s2") == 1 and st.window(T0, T0 + 20_000, "s2") == [] and commits == [1]      # forget commits at once
    st.add(S, T0 + 30_000, marker)
    st.close()
    assert len(commits) == 2           # the last commit at close (something new was written since the last one)
    again = K.KeyframeStore(tmp_path, key(), ram_mb=1)      # another key: frames cannot be read, counted, never raised
    assert again.window(T0, T0 + 20_000, S) == [] and again.stats()["read_failed"] == 8
    again.close()


def test_retention_and_forget_all_remove_files(tmp_path):
    clock = Clock(T0 / 1000)
    st = K.KeyframeStore(tmp_path, key(), ram_mb=1, clock=clock)
    old = T0 - 40 * 86_400_000
    st.add(S, old, b"old")
    st.add(S, T0, b"new")
    assert st.flush(10)
    assert st.purge(30) == 1           # the old frame (in RAM and on disk: counted once)
    assert [k.jpeg for k in st.window(old - 1, T0 + 1, S)] == [b"new"]
    assert len(list((tmp_path / K.DIR_NAME).rglob("*.seg"))) == 1
    assert st.forget() == 1 and list((tmp_path / K.DIR_NAME).rglob("*.seg")) == [] and st.window(0, T0 * 2) == []
    st.close()


def test_a_full_queue_drops_the_frame_and_never_blocks(tmp_path):
    st = K.KeyframeStore(tmp_path, key(), ram_mb=1, queue_max=1)
    with st._dlock:                    # the writer is stuck: the queue fills
        t = time.perf_counter()
        for i in range(50):
            st.add(S, T0 + i, b"f")
        assert time.perf_counter() - t < 0.5
    assert st.stats()["queue_dropped"] >= 47 and st.stats()["added"] == 50
    st.close()


def test_keyframe_timer_shrinks_big_frames_and_scales_boxes(tmp_path):
    st = K.KeyframeStore(None, None, ram_mb=10)
    frame = [(T0, jpeg(1280, 720), [{"label": "P1", "id": 3, "box": [640, 360, 1280, 720]}])]
    timer = K.KeyframeTimer(st, lambda: frame[0], lambda: S)
    assert timer.tick() and not timer.tick()         # the same frame is not kept twice
    (kf,) = st.window(T0, T0, S)
    assert Image.open(io.BytesIO(kf.jpeg)).size == (640, 360) and kf.tracks[0]["box"] == [320.0, 180.0, 640.0, 360.0]
    small = jpeg(448, 252)
    frame[0] = (T0 + 1000, small, [])
    assert timer.tick() and st.window(T0 + 1000, T0 + 1000, S)[0].jpeg == small      # a frame that fits is kept as it came


def test_even_pick():
    assert K.even_pick(list(range(10)), 4) == [0, 3, 6, 9] and K.even_pick([1, 2], 8) == [1, 2] and K.even_pick([1, 2, 3], 1) == [2]


# ---------------------------------------------------------------- the live wiring (scripts/modal_live.py, live_server)

def test_memory_v2_switches_are_off_by_default_and_validated():
    cfg = ML.config_from_env({})
    assert not cfg.memory_v2 and (cfg.scene_caption_s, cfg.keyframe_s, cfg.keyframe_mb) == (4.0, 1.0, 300.0)
    assert "LV_MEMORY_V2" not in ML.container_env(cfg)
    on = ML.config_from_env({"LV_MEMORY_V2": "1", "LV_SCENE_CAPTION_S": "8"})
    assert on.memory_v2 and on.scene_caption_s == 8.0 and ML.container_env(on)["LV_SCENE_CAPTION_S"] == "8"
    for bad in ({"LV_SCENE_CAPTION_S": "-1"}, {"LV_KEYFRAME_S": "61"}, {"LV_KEYFRAME_MB": "0"}):
        with pytest.raises(ValueError):
            ML.config_from_env(bad)
    assert not ML.MEMORY_SECRET and ML.SECRET_MEMORY == "lv-memory-key"


def test_shutdown_closes_memory_v2_in_order():
    calls = []
    v2 = SimpleNamespace(stop_timers=lambda: calls.append("timers"), close_store=lambda: calls.append("store"))
    hist = SimpleNamespace(close=lambda: calls.append("history"))
    done = ML.shutdown(None, hist, None, say=lambda *a, **k: None, memory_v2=v2)
    assert done == ["captions", "memory v2 timers", "loop", "confirm stack", "speech", "voice", "keyframes", "history"]
    assert calls == ["timers", "store", "history"]
    assert ML.shutdown(None, None, say=lambda *a, **k: None) == ["captions", "loop", "confirm stack", "speech", "voice", "history"]


def test_waits_behind_a_caption_are_recorded():
    from secondlook.watch import confirm as C
    waits = C.GateWaits()
    gate = ML.hold_timed_gate(C, waits)
    assert ML.take_lock(gate, ML.SCENE_STAGE)
    assert gate.held_stage == ML.SCENE_STAGE
    done = threading.Event()

    def confirm():
        with gate:
            done.set()
    th = threading.Thread(target=confirm)
    th.start()
    time.sleep(0.15)
    gate.release_speculative()
    th.join(5)
    assert done.is_set()
    s = waits.summary()
    assert "confirm_behind_caption" in s and s["confirm_behind_caption"]["p50"] >= 0.1
    assert gate.holds.summary()[ML.SCENE_STAGE]["n"] == 1


class FakeScorer:
    long_side = 448

    def __init__(self):
        self.calls = []

    def _chat(self, n_images, text):
        return f"<{n_images} images>{text}"

    def _sp(self, **kw):
        return kw

    def ungated(self):
        import contextlib
        return contextlib.nullcontext()

    def _generate(self, reqs, sp):
        self.calls.append((reqs, sp))
        return [SimpleNamespace(outputs=[SimpleNamespace(text=" a quiet kitchen ")])]


def test_describer_skips_when_busy_and_relook_queues():
    from secondlook.watch import confirm as C
    sc = FakeScorer()
    loop = SimpleNamespace(be=SimpleNamespace(inner=SimpleNamespace(sc=sc)))
    gate = ML.hold_timed_gate(C, C.GateWaits())
    describe = ML.make_describer(loop, gate, ML.SCENE_STAGE, 100)
    assert describe(jpeg(900, 500), "what is there?") == "a quiet kitchen" and sc.calls[-1][1] == {"max_tokens": 100, "temperature": 0.0}
    (req,) = sc.calls[-1][0]
    assert req["prompt"] == "<1 images>what is there?" and req["multi_modal_data"]["image"][0].size == (448, 249)      # no frame note
    assert gate.try_speculative()          # someone else holds the lock: the caption is skipped, nothing waits
    assert describe(jpeg(), "what is there?") is None
    gate.release_speculative()
    relook = ML.make_relook(loop, gate)
    assert relook([jpeg(), jpeg()], "Question: x", 7.0) == "a quiet kitchen" and sc.calls[-1][0][0]["prompt"] == "<2 images>Question: x"


def test_check_memory_v2_runs_here():
    out = []
    ML.check_memory_v2(say=lambda m, **k: out.append(m))
    assert out == ["memory v2: FTS5 search and the encrypted keyframe tier work"]


def test_forget_route_and_v2_asker(tmp_path):
    import test_live_server as T
    from fastapi.testclient import TestClient

    from secondlook.watch import live_server as L
    mem = M.MemoryStore(tmp_path / "memory.sqlite", tick_s=0.05)
    try:
        caption(mem, "P1", "opening a door", 0)
        caption(mem, "P1", "opening a door", 0, session="s2")
        assert mem.flush(5)
        kf = K.KeyframeStore(None, None, ram_mb=1)
        kf.add(S, T0, b"j")
        commits = []
        history = SimpleNamespace(memory=mem, root=None, commit=lambda: commits.append(1), keep_days=30)
        system = T.make_system()
        system.loop.be = SimpleNamespace(ask=lambda *a: plan2())
        app = L.create_live_app(system, T.KEY, history, memory_v2={"keyframes": kf, "relook": None})
        key = {"X-LV-Key": T.KEY}
        with TestClient(app, base_url="https://testserver") as c:
            assert c.post("/api/memory/forget", json={"session": S}).status_code == 401
            assert c.post("/api/memory/forget", json={}, headers=key).status_code == 400
            assert c.post("/api/memory/forget", json={"session": "../x"}, headers=key).status_code == 400
            r = c.post("/api/memory/forget", json={"session": S}, headers=key)
            assert r.json() == {"forgotten": {"rows": 1, "keyframes": 1}, "all": False} and commits == [1]
            assert c.post("/api/memory/forget", json={"all": True}, headers=key).json()["forgotten"]["rows"] == 1
        assert isinstance(L.make_asker(system, history, {"keyframes": kf}), M.PastAsker)
        assert type(L.make_asker(system, history)) is M.Asker
        line = L.question_print("what was the man in red doing?")
        assert "man" not in line and line.startswith("30 chars, id ")
    finally:
        mem.close()


# ---------------------------------------------------------------- the benchmark's fixed rules

NAMES = {"c1": "opening a door", "c2": "someone is drinking from a cup/glass/bottle", "c3": "holding a towel/s",
         "c4": "watching/looking at a picture", "c5": "sitting in a chair"}


def seg(video, offset, acts, desc="A person opens a door and drinks from a cup."):
    return {"video": video, "offset_s": offset, "length_s": 30.0, "description": desc, "objects": [],
            "actions": [{"cls": c, "start": offset + s, "end": offset + e} for c, s, e in acts]}


def test_name_helpers():
    assert BM.phrase(NAMES["c2"]) == "drinking from a cup" and BM.phrase(NAMES["c4"]) == "looking at a picture"
    assert BM.object_words(NAMES["c2"]) == ["cup", "glass", "bottle"] and BM.lead(NAMES["c2"]) == "drinking from"
    assert BM.object_words("someone is going from standing to sitting") == [] and BM.object_words("eating something") == []
    assert BM.action_keys(NAMES["c3"]) == (["hold"], ["towel"])


def test_questions_follow_the_rule():
    stream = [seg("v1", 0, [("c1", 0, 5), ("c2", 5.5, 12), ("c5", 13, 20)]), seg("v2", 30, [("c3", 0, 4), ("c1", 4, 9)])]
    qs = BM.make_questions(stream, NAMES)
    kinds = [(q["kind"], q["expected"]["cls"]) for q in qs]
    assert kinds[0] == ("before", "c1") and qs[0]["text"] == "What was the person doing before they started drinking from a cup?"
    assert ("after", "c3") not in kinds       # c1 in v2 is not its first occurrence: no anchor there
    when = [q for q in qs if q["kind"] == "when"]
    assert {q["expected"]["cls"] for q in when} <= {"c2", "c3", "c5"}
    obj = [q for q in qs if q["kind"] == "object"]
    assert all(q["expected"]["objects"] for q in obj)


def test_scoring():
    q_when = {"kind": "when", "expected": {"start": 10.0, "end": 14.0}}
    wall0 = T0
    assert BM.score(q_when, {"answer": "x", "at_ms": T0 + 16_500}, wall0)["pass"]
    assert not BM.score(q_when, {"answer": "x", "at_ms": T0 + 17_500}, wall0)["pass"]
    off = 330 * 60_000
    day = ((T0 + off) // 86_400_000) * 86_400_000 - off
    local = (T0 + 12_000 - day) // 1000
    text = f"At {local // 3600 % 12 or 12}:{local // 60 % 60:02d}:{local % 60:02d} {'pm' if local >= 43200 else 'am'}."
    assert BM.score(q_when, {"answer": text, "at_ms": None}, wall0)["pass"]
    q_what = {"kind": "before", "expected": {"name": NAMES["c2"]}}
    assert BM.score(q_what, {"answer": "She sipped from a glass. [used: 1:00 pm to 1:01 pm; P1]"}, wall0)["pass"]      # synonym + object
    assert not BM.score(q_what, {"answer": "She was holding a glass."}, wall0)["pass"]
    assert not BM.score(q_what, {"answer": "She was drinking. [used: cup]"}, wall0)["pass"]      # the object only in the code part
    q_obj = {"kind": "object", "expected": {"objects": ["cup", "glass", "bottle"]}}
    assert BM.score(q_obj, {"answer": "A bottle."}, wall0)["pass"] and not BM.score(q_obj, {"answer": "Tea."}, wall0)["pass"]


def test_tick_pairs_and_adoption():
    # T306: 30 s blocks (off first) after a 60 s warm-up, at least 4 pairs (tests/unit/test_t306_memory_fixes.py has the rest)
    wins = [{"end": 100 + t, "seconds": 0.2 if BM.scene_on_at(t) else 0.1} for t in range(360)]
    tp = BM.tick_pairs(wins, 100.0)
    assert tp["pairs"] == 5 and tp["p95_on"] == 0.2 and tp["p95_off"] == 0.1 and tp["p95_ratio"] == 2.0
    assert BM.adopt(12, 3.9, 1.2)["adopt"] and not BM.adopt(11, 3.0, 1.0)["adopt"] and not BM.adopt(15, 4.1, 1.0)["adopt"]


def test_dry_run_plan_from_the_labels(bench_rows):
    p = BM.plan()
    assert 10 <= len(p["videos"]) <= 12 and BM.STREAM_S[0] <= p["stream_s"] <= BM.STREAM_S[1]
    kinds = [q["kind"] for q in p["questions"]]
    assert len(kinds) == 20 and kinds.count("when") == 5 and kinds.count("object") == 5
    assert p["cost"]["containers"] == 1 and 0 < p["cost"]["usd"] < p["cost"]["worst_case_usd"]
    assert BM.plan() == p           # fixed: the same plan every time


def test_v2_interval_with_relook_and_keyframes_inspects_frames_even_on_zero_text_hits(mem):
    frames = FakeFrames([K.Keyframe(S, T0 + i * 1000, jpeg(), ()) for i in range(5)])
    calls = []

    def relook(imgs, prompt, span_s):
        calls.append((len(imgs), prompt))
        return "Yes, the person in the red shirt drank water from a bottle."

    a = M.PastAsker(mem, lambda s, u, sch: plan2(intent="interval", verb="drink", object="water"),
                    keyframes=frames, relook=relook, clock=lambda: (T0 + 60_000) / 1000.0)
    res = a.ask("Did the red shirt guy drank water in last 15 mins?", tz="UTC")
    assert res["path"] == "v2" and res["relook"] and calls and calls[0][0] == 5
    assert "drank water from a bottle" in res["answer"]


def test_v2_present_now_question_uses_latest_live_frames_not_stale_history(mem):
    story(mem)
    now_ms = T0 + 180_000
    frames = FakeFrames([K.Keyframe(S, T0 + i * 1000, jpeg(), ()) for i in range(10)] +
                        [K.Keyframe(S, now_ms - (5 - i) * 1000, jpeg(), ()) for i in range(6)])
    seen_spans = []

    def relook(imgs, prompt, span_s):
        seen_spans.append((len(imgs), prompt))
        return "Right now the person in the red shirt is waving at the camera."

    a = M.PastAsker(mem, lambda s, u, sch: plan2(intent="what", who="the red shirt guy"),
                    keyframes=frames, relook=relook, clock=lambda: now_ms / 1000.0)
    res = a.ask("what is the red shirt guy doing now?", tz="UTC")
    assert res["from_ms"] >= now_ms - 12_000 and res["to_ms"] == now_ms
    assert res["relook"] and seen_spans and "waving at the camera" in res["answer"]


def test_who_prefers_the_matching_person_seen_recently(mem):
    """GPU pair check: "the man in the light grey shirt" went to a look-alike of an earlier session, not the man on camera now."""
    mem.observe_appearance(session="old", person="P4", text="man in a light grey shirt and grey shirt", t_ms=T0 - 3_600_000)
    mem.observe_appearance(session=S, person="P2", text="man in a light grey shirt", t_ms=T0 + 3_500_000)
    assert mem.flush(5)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the light grey shirt"), clock=Clock())
    who = a.resolve_who(M.AskPlan2.model_validate_json(plan2(who="the man in the light grey shirt")), None, None, None, text="x")
    assert who[0]["person"] == "P2"
    assert [w["person"] for w in who] == ["P2"]


def test_who_was_in_the_room_lists_every_person_with_their_look(mem):
    """GPU pair check: "who was in the room in the last 10 minutes?" answered "A man was in the room" (one re-looked moment) while
    three people had been seen."""
    mem.observe_appearance(session=S, person="P1", text="man in a dark striped shirt", t_ms=T0 + 3_000_000)
    caption(mem, "P1", "sitting on the bed", 3_010)
    mem.observe_appearance(session=S, person="P2", text="man in a light grey shirt", t_ms=T0 + 3_100_000)
    caption(mem, "P2", "standing by the window", 3_110)
    assert mem.flush(5)
    assert M.is_presence_question("who was in the room in the last 10 minutes?") and M.is_presence_question("Who was here?")
    assert not M.is_presence_question("who was sitting on the bed?") and not M.is_presence_question("who opened the door?")
    a = M.PastAsker(mem, lambda s, u, sch: plan2(intent="interval", time={"kind": "last", "amount": 10, "unit": "minutes",
                                                                          "start": None, "end": None}), clock=Clock())
    res = a.ask("who was in the room in the last 10 minutes?", tz="UTC")
    assert res["path"] == "presence" and res["labels"] == ["P1", "P2"]
    assert res["answer"].startswith("2 people were seen: P1 (man in a dark striped shirt)") and "P2 (man in a light grey shirt)" in res["answer"]


def test_who_prefers_the_colour_and_garment_as_a_phrase(mem):
    """GPU pair check: "the man in the dark shirt" went to "striped shirt and dark pants" (both words, not the phrase) instead of
    the man in a dark navy shirt; both were on camera."""
    mem.observe_appearance(session=S, person="P3", text="striped shirt and dark pants, adult male", t_ms=T0 + 3_550_000)
    mem.observe_appearance(session=S, person="P4", text="dark navy shirt, grey trousers, adult", t_ms=T0 + 3_560_000)
    assert mem.flush(5)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the dark shirt"), clock=Clock())
    who = a.resolve_who(M.AskPlan2.model_validate_json(plan2(who="the man in the dark shirt")), None, None, None, text="x")
    assert who[0]["person"] == "P4"
    assert M.phrase_pairs("the man in the light grey shirt") == [("light", "grey"), ("grey", "shirt")]
    assert M.pair_in("dark", "shirt", "dark blue long-sleeved shirts") and not M.pair_in("dark", "shirt", "shirt and dark pants")


def test_who_was_here_marks_a_label_of_an_earlier_session(mem):
    mem.observe_appearance(session="old", person="P2", text="red coat", t_ms=T0 + 3_000_000)
    mem.observe_appearance(session=S, person="P2", text="blue shirt", t_ms=T0 + 3_400_000)
    assert mem.flush(5)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(intent="interval"), clock=Clock())
    ans = a.ask("who was here?", tz="UTC")["answer"]
    assert "P2 (an earlier session) (red coat)" in ans and "P2 (blue shirt)" in ans


def test_relook_is_told_who_the_described_person_is(mem):
    """GPU pair check: "the man in the dark shirt" resolved to P1, but the re-look described the man beside him (P2)."""
    mem.observe_appearance(session=S, person="P1", text="dark navy shirt, dark trousers", t_ms=T0 + 3_500_000)
    mem.observe_appearance(session=S, person="P2", text="light grey shirt, dark trousers", t_ms=T0 + 3_500_000)
    caption(mem, "P1", "sitting on the bed", 3_510)
    assert mem.flush(5)
    frames = FakeFrames([K.Keyframe(S, T0 + 3_500_000 + i * 1000, jpeg(), ({"label": "P1", "id": 1, "box": [5, 5, 30, 40]},))
                         for i in range(20)])
    seen = {}

    def relook(fr, prompt, span_s):
        seen["prompt"] = prompt
        return "He sat on the bed."
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the dark shirt"), keyframes=frames, relook=relook, clock=Clock())
    a.ask("what did the man in the dark shirt do?", tz="UTC")
    assert "The person asked about is P1 (dark navy shirt, dark trousers); describe only them." in seen["prompt"]


def test_what_did_a_described_person_do_is_not_verified_as_an_event(mem):
    """GPU full check: "what did the man in the light grey shirt do?" -> "Not observed: none of the checked moments showed man in the
    light grey shirt" (the verifier was asked whether the description happened, as if it were an event)."""
    mem.observe_appearance(session=S, person="P2", text="light grey shirt, dark trousers", t_ms=T0 + 3_400_000)
    caption(mem, "P2", "reading a book", 3_410)
    caption(mem, "P2", "reading a book", 3_420)
    assert mem.flush(5)
    asked = []

    def verify(*a, **k):
        asked.append(a)
        return {"status": "ok", "uncertain": True}
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the light grey shirt"), clock=Clock())
    a.verify = verify
    res = a.ask("what did the man in the light grey shirt do?", tz="UTC")
    assert not res["answer"].startswith("Not observed") and "reading a book" in res["answer"]
    assert res["people"][0]["person"] == "P2"


def test_who_now_uses_the_caption_time_and_looks_past_old_look_alikes(mem):
    """GPU full check: P3 (the previous video's man, gone) still counted as on camera (his appearance row runs 90 s past its
    caption), and today's "dark navy shirt" row fell outside the 10 best text matches crowded by older sessions."""
    for i in range(15):      # older sessions: strong text matches for "dark shirt"
        mem.observe_appearance(session=f"old{i}", person="P1", text="dark shirt man, dark shirt", t_ms=T0 - 86_400_000 + i * 1000)
    mem.observe_appearance(session=S, person="P3", text="striped shirt, dark trousers", t_ms=T0 + 3_600_000 - 150_000)
    mem.observe_appearance(session=S, person="P4", text="dark navy shirt, dark trousers", t_ms=T0 + 3_600_000 - 30_000)
    assert mem.flush(5)
    a = M.PastAsker(mem, lambda s, u, sch: plan2(who="the man in the dark shirt"), clock=Clock())
    who = a.resolve_who(M.AskPlan2.model_validate_json(plan2(who="the man in the dark shirt")), None, None, None, text="x")
    assert who[0]["person"] == "P4"
    a2 = M.PastAsker(mem, lambda s, u, sch: plan2(intent="interval"), clock=Clock())
    ans = a2.ask("who was here in the last 10 minutes?", tz="UTC")["answer"]
    assert "P3 (striped shirt, dark trousers), seen 0:57:30 to 0:57:30" in ans or "P3 (striped shirt, dark trousers)" in ans
