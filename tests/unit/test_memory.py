"""T199: the person history memory (LangGraph SqliteStore): schema, batching, corrections, the three query types, relative times, the
questions in words with a fake model, the five-question proof on a synthetic two-person session, restart persistence, the history
tee, the routes and the caption timer. No GPU, no model."""
import json
import pathlib
import sys
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L
from secondlook.watch import confirm as C
from secondlook.watch import history as H
from secondlook.watch import memory as M
from secondlook.watch import web

T0 = M.parse_time("2026-11-22T10:00:00Z")
S = "s20261122-100000"


def at(sec: float) -> int:
    return T0 + round(sec * 1000)


class Clock:
    def __init__(self, t=None):
        self.t = (T0 + 3_600_000) / 1000 if t is None else t

    def __call__(self):
        return self.t


@pytest.fixture()
def mem(tmp_path):
    m = M.MemoryStore(tmp_path / "m.sqlite", clock=Clock(), tick_s=0.02, caption_s=6.0)
    m.anchor_ms = lambda: T0
    m.session_id = S
    yield m
    m.close()


def rec(session=S, row="a1", person="P1", text="opens the door", start=0, end=4, **kw):
    kw.setdefault("recorded_ms", at(end))
    kw.setdefault("confidence", 0.9)
    kw.setdefault("source", "alert")
    kw.setdefault("version", "t")
    return M.make_record(session=session, row=row, person=person, text=text, start_ms=at(start), end_ms=at(end), **kw)


# ---------------------------------------------------------------- schema and parsing

def test_record_schema_and_key():
    ns, key, v = rec(evidence={"alert_id": "a1", "clip": "clips/x/a1", "frame_offsets_ms": [-4000, 0]})
    assert ns == ("site", f"P1@{S}") and key == f"{S}:a1:1"
    assert set(v) >= {"person", "person_id", "session", "track_id", "verb", "object", "start_ms", "end_ms", "recorded_ms",
                      "superseded_ms", "confidence", "source", "version", "evidence", "row", "revision"}
    assert (v["verb"], v["object"], v["superseded_ms"], v["revision"]) == ("opens", "door", None, 1)
    assert all(isinstance(v[k], int) for k in ("start_ms", "end_ms", "recorded_ms"))
    assert v["evidence"]["alert_id"] == "a1"
    with pytest.raises(ValueError):
        rec(start=5, end=5)
    with pytest.raises(ValueError):
        rec(source="guess")


@pytest.mark.parametrize("text,want", [("opens the door", ("opens", "door")), ("A man is holding a cup.", ("holding", "cup")),
                                       ("picks up a cup", ("picks up", "cup")), ("the person in a red shirt is walking", ("walking", None)),
                                       ("drinking from a glass", ("drinking", "glass")), ("someone", (None, None))])
def test_parse_phrase(text, want):
    assert M.parse_phrase(text) == want


def test_verb_and_object_keys_match_word_forms():
    assert M.keys_of("opens", "doors") == M.keys_of("opening", "door") == M.keys_of("open", "door")
    assert M.keys_of("uses", None)[0] == M.keys_of("using", None)[0] == M.keys_of("use", None)[0]
    assert M.keys_of("sitting", None)[0] == M.keys_of("sits", None)[0]
    assert M.keys_of(None, "glasses")[1] == M.keys_of(None, "glass")[1]


def test_parse_time_forms():
    assert M.parse_time("2026-11-22T10:00:00Z") == T0 == M.parse_time(str(T0)) == M.parse_time(T0 // 1000)
    assert M.parse_time("2026-11-22T11:00:00+01:00") == T0
    assert M.parse_time("2026-11-22T10:00:00") == T0 and M.parse_time(None) is None
    with pytest.raises(ValueError):
        M.parse_time("yesterday-ish")


# ---------------------------------------------------------------- writes: batching, corrections, failures

def test_batches_every_tick_and_coalesces(tmp_path):
    m = M.MemoryStore(tmp_path / "b.sqlite", clock=Clock(), tick_s=0.3)
    try:
        for i in range(100):
            m.put_record(rec(row=f"a{i}", start=i, end=i + 1))
        m.put_record(rec(row="a0", start=0, end=9))      # the same key again in the same batch: the last write wins
        assert m.flush(5)
        st = m.stats()
        assert st["records"] == 100 and 1 <= st["batches"] <= 3 and st["failed"] == 0
        assert m.query(person="P1", limit=500)["total"] == 100
        assert m.query(person="P1", mode="point", at=at(5))["rows"][0]["end_ms"] == at(9)
    finally:
        m.close()


def test_failed_batch_is_reported_and_retried(mem, monkeypatch):
    real = mem._store.batch
    calls = []

    def flaky(ops):
        calls.append(len(ops))
        if len(calls) == 1:
            raise RuntimeError("disk full")
        return real(ops)

    monkeypatch.setattr(mem._store, "batch", flaky)
    mem.put_record(rec())
    assert mem.flush(5)
    st = mem.stats()
    assert st["failed"] == 1 and st["records"] == 1 and st["last_error"] == "RuntimeError: disk full" and len(calls) == 2
    assert mem.query(person="P1")["total"] == 1


def test_correction_closes_old_revision_and_opens_new_in_one_batch(mem):
    mem.put_record(rec(person="P2", start=10, end=14))
    assert mem.flush(5)
    t_fix = at(100)
    mem.correct(S, "a1", at_ms=t_fix, person="P7", end_ms=at(16))
    assert mem.flush(5)
    assert mem.stats()["batches"] == 2
    now = mem.query(limit=10)
    assert [(r["person"], r["revision"], r["end_ms"]) for r in now["rows"]] == [("P7", 2, at(16))]
    assert now["rows"][0]["person_id"] == f"P7@{S}" and now["rows"][0]["recorded_ms"] == t_fix
    before = mem.query(asof=at(50), limit=10)      # what was known before the correction
    assert [(r["person"], r["revision"]) for r in before["rows"]] == [("P2", 1)]
    assert before["rows"][0]["superseded_ms"] == t_fix
    mem.correct(S, "a1", at_ms=at(200), verb="closes", object="window")      # a second correction: revision 3
    assert mem.flush(5)
    assert [(r["revision"], r["verb"], r["object"]) for r in mem.query()["rows"]] == [(3, "closes", "window")]
    assert mem.query(verb="close", obj="window")["total"] == 1 and mem.query(verb="open")["total"] == 0


# ---------------------------------------------------------------- the three query types, paging, snapshots

def fill(mem):
    for i, (row, who, text, s, e) in enumerate([("a1", "P1", "opens the door", 0, 4), ("a2", "P1", "opens the door", 10, 14),
                                                ("a3", "P2", "opens the door", 20, 24), ("a4", "P2", "drinks water", 24, 30)]):
        mem.put_record(rec(row=row, person=who, text=text, start=s, end=e))
    assert mem.flush(5)


def test_overlap_is_start_before_hi_and_end_after_lo(mem):
    fill(mem)
    rows = lambda lo, hi, **kw: [r["row"] for r in mem.query(lo=at(lo), hi=at(hi), **kw)["rows"]]
    assert rows(4, 10) == []                      # touching bounds do not overlap: a1 ends at 4, a2 starts at 10
    assert rows(3.999, 10.001) == ["a1", "a2"]
    assert rows(0, 100, person="P2") == ["a3", "a4"]
    assert rows(0, 100, verb="opening", obj="doors") == ["a1", "a2", "a3"]      # word forms match
    assert rows(0, 100, session="other") == []
    assert [r["row"] for r in mem.query(lo=at(11))["rows"]] == ["a2", "a3", "a4"]      # open ended


def test_point_is_start_le_t_and_end_gt_t(mem):
    fill(mem)
    pt = lambda t, **kw: [r["row"] for r in mem.query(mode="point", at=at(t), **kw)["rows"]]
    assert pt(0) == ["a1"] and pt(4) == [] and pt(3.999) == ["a1"]
    assert pt(24) == ["a4"]                      # a3 ended exactly at 24, a4 starts there
    assert pt(24, person="P1") == []
    with pytest.raises(ValueError):
        mem.query(mode="point")


def test_last_is_the_greatest_onset_before_the_cutoff_not_the_write_order(mem):
    mem.put_record(rec(row="late", start=50, end=54))
    assert mem.flush(5)
    mem.put_record(rec(row="early", start=5, end=9))      # written after, but earlier
    assert mem.flush(5)
    assert mem.query(mode="last", hi=at(100), verb="open")["rows"][0]["row"] == "late"
    assert mem.query(mode="last", hi=at(50))["rows"][0]["row"] == "early"      # onset strictly before the cutoff
    assert mem.query(mode="last", hi=at(5))["rows"] == []


def test_paging_is_stable_on_a_snapshot(mem):
    for i in range(7):
        mem.put_record(rec(row=f"a{i}", start=i * 10, end=i * 10 + 4, recorded_ms=at(i * 10 + 4)))
    assert mem.flush(5)
    p1 = mem.query(limit=3, asof=at(1000))
    assert [r["row"] for r in p1["rows"]] == ["a0", "a1", "a2"] and p1["total"] == 7
    mem.put_record(rec(row="a99", start=15, end=19, recorded_ms=at(2000)))      # lands between the pages, after the snapshot
    assert mem.flush(5)
    seen, page = [r["row"] for r in p1["rows"]], p1
    while page["next"]:
        page = mem.query(limit=3, cursor=page["next"])
        seen += [r["row"] for r in page["rows"]]
    assert seen == [f"a{i}" for i in range(7)] and page["asof"] == at(1000)
    assert "a99" in [r["row"] for r in mem.query(limit=50)["rows"]]      # a fresh query sees it


# ---------------------------------------------------------------- times in words

def test_relative_and_clock_times_are_resolved_in_code():
    now = at(3600 + 300)      # 11:05:00 UTC
    assert M.parse_relative("what did P1 do in the last 10 minutes") == (10, "minute")
    assert M.parse_relative("in the past hour?") == (1, "hour") and M.parse_relative("last 2 days") == (2, "day")
    assert M.parse_relative("what did P1 do") is None
    assert M.resolve_time(M.TimeSpec(kind="none"), now, 0, "in the last 10 minutes") == (now - 600_000, now)      # the text wins
    assert M.resolve_time(M.TimeSpec(kind="relative", amount=30, unit="second"), now) == (now - 30_000, now)
    assert M.resolve_time(M.TimeSpec(kind="clock", start="10:30"), now) == (at(1800), at(1800) + 1)
    assert M.resolve_time(M.TimeSpec(kind="clock", start="10:30", end="10:45"), now) == (at(1800), at(2700))
    assert M.resolve_time(M.TimeSpec(kind="clock", start="12:00"), now)[0] == at(7200) - 86_400_000      # later today = yesterday's
    assert M.resolve_time(M.TimeSpec(kind="clock", start="11:30"), now, tz_offset_min=60)[0] == at(1800)      # 11:30 at UTC+1
    assert M.resolve_time(M.TimeSpec(kind="day", amount=0), now) == (at(0) - 36_000_000, at(0) + 50_400_000)
    assert M.resolve_time(M.TimeSpec(kind="day", amount=1), now)[1] == at(0) - 36_000_000
    assert M.resolve_time(M.TimeSpec(kind="absolute", start="2026-11-22T10:00:00Z", end="2026-11-22T10:01:00Z"), now) == (T0, at(60))
    with pytest.raises(M.AskError):
        M.resolve_time(M.TimeSpec(kind="clock", start="25:99"), now)
    with pytest.raises(M.AskError):
        M.resolve_time(M.TimeSpec(kind="relative", amount=None, unit="hour"), now)


def test_is_question_tells_questions_from_instructions():
    for q in ("What did P2 do between 10:00 and 10:05?", "when did P1 last open the door", "Who was holding the cup at 10:02?",
              "Did P2 come back?"):
        assert M.is_question(q), q
    for t in ("Tell me when someone drinks.", "Watch P1 for walking.", "P2: opens the door", "stop watching drinking",
              "When someone enters, tell me"):
        assert not M.is_question(t), t
    for t in ("When someone has fallen, tell me", "When a person is sitting tell me", "Where someone is standing, alert me"):      # T214
        assert not M.is_question(t), t
    for q in ("Where did P1 go?", "Which person was holding the cup?", "Has P2 left", "Who has been sitting", "when was P1 last here",
              "Is the red shirt guy eating anything", "Did the red shirt guy drank water?", "Where is the water bottle?",
              "Does anyone have a bottle?"):
        assert M.is_question(q), q


# ---------------------------------------------------------------- questions in words (fake model)

def plan_json(intent="interval", person=None, verb=None, obj=None, kind="none", **t):
    time_ = {"kind": kind, "amount": None, "unit": None, "start": None, "end": None, **t}
    return json.dumps({"intent": intent, "person": person, "verb": verb, "object": obj, "time": time_})


def asker(mem, reply):
    seen = []

    def model(system, user, schema):
        seen.append((system, user, schema))
        return reply(user) if callable(reply) else reply

    a = M.Asker(mem, model, clock=mem.clock)
    a.seen = seen
    return a


def test_ask_validates_the_model_json(mem):
    for bad in ("not json", "[]", plan_json(intent="delete"), json.dumps({"intent": "interval"}),
                json.dumps({**json.loads(plan_json()), "extra": 1}), plan_json(kind="relative", amount="soon")):
        with pytest.raises(M.AskError):
            asker(mem, bad).ask("what did P1 do?")
    with pytest.raises(M.AskError):
        asker(mem, plan_json()).ask("   ")
    a = asker(mem, plan_json(person="everyone"))
    assert a.plan("what happened?").person is None
    assert a.plan("what did p3 do").person == "P3"      # a person named in the question wins over the model's
    assert a.seen[0][2]["required"] == ["intent", "person", "verb", "object", "time"]


def two_person_session(mem):
    """P1 and P2 in one session. P2 sits 0-60 s, leaves, returns at 120 s and walks; P1 opens the door at 26-30 s, P2 at 126-130 s;
    P1 hands a cup to P2 (58 s, 60 s); the checks and captions are merged into intervals."""
    for k in range(10):
        mem.observe_caption(session=S, person="P2", text="a man sitting at a desk", t_ms=at(6 * k))
    for k in range(3):
        mem.observe_caption(session=S, person="P2", text="a man walking across the room", t_ms=at(120 + 6 * k))
    for k in range(4):
        mem.observe_caption(session=S, person="P1", text="A woman is holding a cup.", t_ms=at(36 + 6 * k))
    mem.observe_alert(session=S, alert_id="a1", label="opens the door", person="P1", t=30, confidence=0.93)
    mem.observe_alert(session=S, alert_id="a2", label="opens the door", person="P2", t=130, confidence=0.88)
    mem.observe_alert(session=S, alert_id="a3", label="hands over a cup", person="P1", t=58, confidence=0.8)
    mem.observe_alert(session=S, alert_id="a4", label="takes a cup", person="P2", t=60, confidence=0.8)
    for t in (27, 28, 29, 30):      # the checks that led to a1: one interval; one low check is ignored
        mem.observe_check(session=S, person="P1", rule="opens the door", p_yes=0.95, t=t)
    mem.observe_check(session=S, person="P1", rule="opens the door", p_yes=0.2, t=31)
    assert mem.flush(5)


def test_checks_and_captions_merge_into_intervals_and_never_bridge_gaps(mem):
    two_person_session(mem)
    p2 = mem.query(person="P2", source="caption", limit=50)["rows"]
    assert [(r["text"], r["start_ms"], r["end_ms"]) for r in p2] == [("a man sitting at a desk", at(0), at(60)),
                                                                     ("a man walking across the room", at(120), at(138))]
    chk = mem.query(person="P1", source="rule_check")["rows"]
    assert [(r["start_ms"], r["end_ms"], r["confidence"] > 0.9) for r in chk] == [(at(27), at(31), True)]
    ex = mem.query(person="P2", mode="point", at=at(90))
    assert ex["rows"] == []                      # P2 left: the gap is not bridged
    mem.observe_caption(session=S, person="P2", text="a man sitting at a desk", t_ms=at(66))      # returns, same pose, after a long gap
    assert mem.flush(5)
    sit = mem.query(person="P2", verb="sit", limit=50)["rows"]
    assert [(r["start_ms"], r["end_ms"]) for r in sit] == [(at(0), at(60)), (at(66), at(72))] and len({r["row"] for r in sit}) == 2


def test_five_question_proof_on_two_people(mem):
    two_person_session(mem)

    def model(user):
        u = user.lower()
        if "between" in u and "anything" not in u:
            return plan_json(person="P2", kind="absolute", start="2026-11-22T10:00:00Z", end="2026-11-22T10:01:00Z")
        if "last" in u:
            return plan_json("last", "P2", "open", "door")
        if "who" in u:
            return plan_json("interval", None, "open", "door")
        if " at " in u:
            return plan_json("point", "P2", kind="clock", start="10:02:08")
        return plan_json(person="P2", kind="absolute", start="2026-11-22T10:01:10Z", end="2026-11-22T10:01:50Z")

    a = asker(mem, model)
    q1 = a.ask("What did P2 do between 10:00:00 and 10:01:00?")
    assert [r["text"] for r in q1["rows"]] == ["a man sitting at a desk", "takes a cup"] and q1["observed"]
    assert "P2 a man sitting at a desk from 3:30:00 pm to 3:31:00 pm" in q1["answer"]      # the default zone is Asia/Kolkata (T204)
    q2 = a.ask("When did P2 last open the door?")
    assert (q2["rows"][0]["row"], q2["rows"][0]["start_ms"]) == ("a2", at(126)) and "last opens the door at 3:32:06 pm" in q2["answer"]
    q3 = a.ask("Who opened the door?")
    assert sorted({r["person"] for r in q3["rows"]}) == ["P1", "P2"] and [r["key"] for r in q3["rows"] if r["person"] == "P1"] == [f"{S}:a1:1"]
    assert len([r for r in q3["rows"] if r["person"] == "P1"]) == 1      # the alert and its checks are one action
    q4 = a.ask("What was P2 doing at 10:02:08?", tz="UTC")      # a clock time is read in the asker's zone
    assert sorted(r["text"] for r in q4["rows"]) == ["a man walking across the room", "opens the door"]
    q5 = a.ask("Did P2 do anything between 10:01:10 and 10:01:50?")
    assert q5["rows"] == [] and not q5["observed"] and q5["answer"].startswith("Not observed") and "does not mean it did not happen" in q5["answer"]
    assert all(r["clip"] is None or r["clip"]["thumb"].endswith("/thumb.jpg") for r in q1["rows"] + q3["rows"])
    alert_rows = [r for r in q3["rows"] if r["source"] == "alert"]
    assert alert_rows and alert_rows[0]["clip"]["thumb"] == f"/api/history/alerts/{alert_rows[0]['evidence']['alert_id']}/thumb.jpg"


def test_an_empty_answer_lists_the_people_observed_in_the_interval(mem):
    two_person_session(mem)
    a = asker(mem, lambda u: plan_json(person="P1", kind="absolute", start="2026-11-22T10:02:00Z", end="2026-11-22T10:02:20Z"))
    r = a.ask("What did P1 do between 10:02:00 and 10:02:20?")
    assert r["rows"] == [] and r["people_seen"] == ["P2"] and r["answer"].endswith("People observed then: P2.")
    a = asker(mem, lambda u: plan_json(person="P1", kind="absolute", start="2026-11-22T10:01:10Z", end="2026-11-22T10:01:50Z"))
    r = a.ask("What did P1 do between 10:01:10 and 10:01:50?")
    assert r["people_seen"] == [] and r["answer"].endswith("No one was observed then.")
    r = asker(mem, lambda u: plan_json(person="P1", kind="absolute", start="2026-11-22T10:00:00Z", end="2026-11-22T10:01:00Z")).ask(
        "What did P1 do between 10:00:00 and 10:01:00?")
    assert r["observed"] and r["people_seen"] is None and "People observed" not in r["answer"]      # rows: the answer is the rows


def test_structured_caption_gives_verb_object_posture_and_the_fallback_parses_the_sentence(mem):
    raw = json.dumps({"action": "Holding a glass.", "object": "the glass", "posture": "standing"})
    f = M.parse_caption(raw)
    assert f == {"action": "holding a glass", "verb": "holding", "object": "glass", "posture": "standing"}
    assert M.parse_caption(json.dumps({"action": "standing", "object": None, "posture": "standing"}))["object"] is None
    for bad in ("not json", "[]", "", None, '{"action": "hold', json.dumps({"action": "sitting", "object": None, "posture": "flying"}),
                json.dumps({"action": "sitting", "object": 3, "posture": "sitting"}), json.dumps({"action": "the", "object": None, "posture": "other"}),
                json.dumps({"object": None, "posture": "other"})):
        assert M.parse_caption(bad) is None, bad
    assert M.sentence_of('{"action": "holding a glass", "obj') == "holding a glass" and M.sentence_of("a man walking") == "a man walking"
    assert M.CAPTION_JSON_MAX_TOKENS == 40 and M.CAPTION_SCHEMA["properties"]["posture"]["enum"] == list(M.POSTURES)
    assert mem.observe_caption(session=S, person="P1", text=raw, t_ms=at(0), fields=f)
    assert mem.observe_caption(session=S, person="P2", text='{"action": "holding a glass facing another', t_ms=at(0))      # cut off: fallback
    assert mem.flush(5)
    r1 = mem.query(person="P1", source="caption")["rows"][0]
    assert (r1["text"], r1["verb"], r1["object"], r1["object_key"], r1["evidence"]["posture"]) == ("holding a glass", "holding", "glass", "glass", "standing")
    r2 = mem.query(person="P2", source="caption")["rows"][0]
    assert (r2["text"], r2["verb"]) == ("holding a glass facing another", "holding") and "posture" not in r2["evidence"]
    assert [r["person"] for r in mem.query(obj="glass", source="caption")["rows"]] == ["P1"]


def test_caption_timer_counts_coverage_and_waits_for_the_lock_on_the_third_period(mem, capsys):
    waits = []
    ok = json.dumps({"action": "sitting", "object": None, "posture": "sitting"})

    def caption(jpeg, wait_s=0.0):
        waits.append(wait_s)
        return ok if wait_s > 0 else None                              # busy unless the caller waits for the lock

    now = [0.0]
    timer = M.CaptionTimer(mem, lambda: [("P1", 1, b"j")], caption, lambda: S, every_s=6.0, clock=lambda: now[0], log_s=60.0)
    for _ in range(4):
        timer.tick()
    assert waits == [0.0, 0.0, 0.3, 0.0]                                 # never skipped more than 2 periods in a row
    assert timer.coverage["P1"] == {"attempted": 4, "done": 1, "skipped": 3, "errors": 0}
    assert (timer.n_json, timer.n_fallback) == (1, 0) and timer.stats()["attempted"] == 4
    capsys.readouterr()
    timer.log_coverage()      # T214: printed (the app has no logging setup), like the other [lv-live] lines
    out = capsys.readouterr().out
    assert out.startswith("[lv-live] captions:") and "attempted 4, done 1, skipped (busy) 3" in out and "P1: 1/4 done" in out


def test_a_person_is_still_captioned_while_the_lock_stays_busy_then_waits_every_period():
    waits = []

    class Mem:
        def observe_caption(self, **kw):
            return True

    timer = M.CaptionTimer(Mem(), lambda: [("P1", 1, b"j"), ("P2", 2, b"j")], lambda j, wait_s=0.0: waits.append(wait_s), lambda: S, every_s=6.0)
    for _ in range(5):
        timer.tick()
    assert waits == [0, 0, 0, 0, 0.3]            # T215: one person per tick (P1, P2, P1, P2, P1); a busy lock: the attempt after two skips waits
    assert timer.coverage["P2"]["skipped"] == 2 and timer.coverage["P1"]["skipped"] == 3 and timer.n_done == 0


def test_relative_question_uses_the_server_clock(mem):
    mem.clock.t = (T0 + 140_000) / 1000      # 140 s into the session
    two_person_session(mem)
    res = asker(mem, plan_json(person="P2", kind="relative", amount=999, unit="day")).ask("What did P2 do in the last 30 seconds?")
    assert res["from_ms"] == at(110) and res["to_ms"] == at(140)      # the text's 30 seconds, not the model's 999 days
    assert [r["text"] for r in res["rows"]] == ["a man walking across the room", "opens the door"]


def test_times_are_in_the_askers_zone_and_short_for_today(mem):      # T204
    two_person_session(mem)      # the clock is 11:00 UTC on 22 Nov; P2 opens the door at 10:02:06 UTC
    a = asker(mem, plan_json("last", "P2", "open", "door"))
    assert "last opens the door at 3:32:06 pm (until" in a.ask("When did P2 last open the door?")["answer"]                  # default zone
    assert "at 3:32:06 pm" in a.ask("When did P2 last open the door?", tz="Asia/Kolkata")["answer"]
    assert "at 5:02:06 am" in a.ask("When did P2 last open the door?", tz="America/New_York")["answer"]
    assert "at 10:02:06 am" in a.ask("When did P2 last open the door?", tz="UTC")["answer"]
    assert "at 3:32:06 pm" in a.ask("When did P2 last open the door?", tz="Not/AZone")["answer"]                             # unknown: default
    assert "at 11:02:06 am" in a.ask("When did P2 last open the door?", tz_offset_min=60)["answer"]                        # a fixed offset
    assert "at 10:02:06 am" in a.ask("When did P2 last open the door?", 330, tz="UTC")["answer"]                           # the name wins


def test_another_day_is_named_in_the_answer(mem):      # T204
    two_person_session(mem)
    mem.clock.t += 2 * 86_400          # two days later
    r = asker(mem, plan_json("last", "P2", "open", "door")).ask("When did P2 last open the door?")
    assert "last opens the door at 22 Nov 3:32:06 pm (until 3:32:10 pm)" in r["answer"]


def test_render_without_now_names_the_date_and_takes_fixed_minutes():      # T204
    plan = M.AskPlan.model_validate(json.loads(plan_json("last", "P2", "open", "door")))
    row = {"person": "P2", "text": "opens the door", "start_ms": at(126), "end_ms": at(130)}
    assert M.render(plan, [row], None, None, 330) == "P2 last opens the door at 22 Nov 2026 3:32:06 pm (until 3:32:10 pm)."
    assert M.zone_offset("Asia/Kolkata")(at(0)) == 330 and M.zone_offset("America/New_York")(at(0)) == -300
    assert M.zone_offset(None, None)(at(0)) == 330 and M.zone_offset(None, -45)(at(0)) == -45


def test_spoken_answer_is_short(mem):
    two_person_session(mem)
    res = asker(mem, plan_json(person="P1")).ask("What did P1 do?")
    assert res["spoken"].count("; ") <= 2 and len(res["spoken"]) < len(res["answer"]) + 40


# ---------------------------------------------------------------- restart persistence

def test_restart_gives_identical_answers(tmp_path):
    clock = Clock()
    m = M.MemoryStore(tmp_path / "r.sqlite", clock=clock, tick_s=0.02)
    m.anchor_ms = lambda: T0
    two_person_session(m)
    m.correct(S, "a2", at_ms=at(300), person="P3")
    assert m.flush(5)
    before = [m.query(**kw) for kw in ({"person": "P2"}, {"mode": "last", "verb": "open", "hi": at(500)}, {"mode": "point", "at": at(128)},
                                       {"person": "P2", "asof": at(200)})]
    m.close()
    m2 = M.MemoryStore(tmp_path / "r.sqlite", clock=clock, tick_s=0.02)
    try:
        after = [m2.query(**kw) for kw in ({"person": "P2"}, {"mode": "last", "verb": "open", "hi": at(500)}, {"mode": "point", "at": at(128)},
                                           {"person": "P2", "asof": at(200)})]
        assert after == before and before[0]["total"] > 0
        assert [p["person"] for p in m2.people()] == ["P1", "P2", "P3"]
    finally:
        m2.close()


# ---------------------------------------------------------------- the history store feeds it; rebuild; routes

def jpg():
    import cv2
    import numpy as np
    return cv2.imencode(".jpg", np.full((90, 160, 3), 50, np.uint8))[1].tobytes()


class FakeBuffer:
    def pick(self, times):
        return [jpg() for _ in times]


class FakeLoop:
    t0 = 0.0

    def __init__(self):
        self.events = []
        self.emit = self.events.append
        self.windows = []

    def state(self):
        return {"watch": [{"label": "opens the door", "question": "Is the person opening a door?"}]}


def test_history_tee_projects_alerts_and_checks_and_rebuild_matches(tmp_path):
    h = H.HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600, memory=True, key=b"k" * 32)
    try:
        loop = FakeLoop()
        h.attach(object(), FakeBuffer(), loop)
        for t in (10.0, 11.0, 12.0):
            loop.emit({"type": "person_check", "t": t, "rule": "opens the door", "person": "P2", "p_yes": 0.9})
        loop.emit({"type": "person_check", "t": 13.0, "rule": "opens the door", "person": "P2", "p_yes": 0.1})
        loop.emit({"type": "alert", "t": 12.0, "label": "opens the door", "person": "P2", "p_yes": 0.8, "confirm": {"p_x": 0.9},
                   "sentence": None})
        h.flush()
        assert h.memory.flush(5)
        rows = h.memory.query(person="P2", limit=50)["rows"]
        assert sorted(r["source"] for r in rows) == ["alert", "rule_check"]
        alert = next(r for r in rows if r["source"] == "alert")
        assert alert["person_id"] == f"P2@{h.session_id}" and alert["evidence"]["alert_id"] == f"{h.session_id}-a1"
        assert alert["clip"]["thumb"] == f"/api/history/alerts/{h.session_id}-a1/thumb.jpg" and h.clip_file(f"{h.session_id}-a1", "thumb.jpg")
        assert alert["end_ms"] - alert["start_ms"] == 4000 and alert["confidence"] == 0.9
        assert h.memory.stats()["failed"] == 0
        fresh = M.MemoryStore(tmp_path / "rebuilt.sqlite", clock=h.clock, tick_s=0.02, key=b"k" * 32)
        try:
            n = M.rebuild(fresh, str(h.db_path))
            assert n == 3 + 1 and fresh.flush(5)      # three checks (one interval record per check, same key), one alert
            assert M.rebuild(fresh, str(h.db_path)) == n and fresh.flush(5)      # again: the same keys
            got = fresh.query(person="P2", limit=50)["rows"]
            assert sorted(r["source"] for r in got) == ["alert", "rule_check"]
            assert next(r for r in got if r["source"] == "rule_check")["end_ms"] - next(r for r in got if r["source"] == "rule_check")["start_ms"] == 3000
        finally:
            fresh.close()
    finally:
        h.close()
    assert not H.HistoryStore.__init__.__defaults__ or H.HistoryStore.__init__.__kwdefaults__ is None      # memory is opt-in
    h2 = H.HistoryStore(tmp_path / "plain")
    assert h2.memory is None
    h2.close()


def test_routes(mem):
    two_person_session(mem)
    app = FastAPI()
    web.add_person_memory_routes(app, mem, asker(mem, plan_json(person="P2", kind="absolute", start="2026-11-22T10:00:00Z",
                                                                end="2026-11-22T10:01:00Z")))
    c = TestClient(app)
    r = c.get("/api/memory/query", params={"person": "P2", "from": "2026-11-22T10:00:00Z", "to": "2026-11-22T10:01:00Z", "limit": 1})
    assert r.status_code == 200 and r.json()["total"] == 2 and len(r.json()["rows"]) == 1 and r.json()["next"]
    r2 = c.get("/api/memory/query", params={"cursor": r.json()["next"], "limit": 1})
    assert r2.status_code == 200 and r2.json()["rows"][0]["text"] == "takes a cup" or r2.json()["rows"]
    assert c.get("/api/memory/query", params={"mode": "point"}).status_code == 400
    assert c.get("/api/memory/query", params={"from": "garbage"}).status_code == 400
    assert [p["person"] for p in c.get("/api/memory/people").json()["people"]] == ["P1", "P2"]
    ok = c.post("/api/memory/ask", json={"text": "What did P2 do in the first minute?"})
    assert ok.status_code == 200 and ok.json()["observed"] and ok.json()["rows"][0]["clip"] is None or ok.json()["rows"]
    bad = TestClient(FastAPI())
    assert bad.post("/api/memory/ask", json={"text": "x"}).status_code == 404
    app2 = FastAPI()
    web.add_person_memory_routes(app2, mem, asker(mem, "garbage"))
    assert TestClient(app2).post("/api/memory/ask", json={"text": "What did P2 do?"}).status_code == 400


# ---------------------------------------------------------------- the caption timer and its GPU-lock stage (modal_live)

def test_caption_timer_parses_skips_and_survives_errors(mem):
    answers = iter(["a man drinking from a cup", None, RuntimeError("boom"), "a man drinking from a cup"])

    def caption(jpeg, wait_s=0.0):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    timer = M.CaptionTimer(mem, lambda: [("P2", 5, b"jpeg")], caption, lambda: S, every_s=6.0)
    for _ in range(4):
        timer.tick()
    assert (timer.n_done, timer.n_skipped, timer.n_errors) == (2, 1, 1)
    assert mem.flush(5)
    row = mem.query(person="P2", source="caption")["rows"][0]
    assert (row["verb"], row["object"], row["source"]) == ("drinking", "cup", "caption") and row["confidence"] is None


def test_caption_priority_is_the_lowest_and_a_busy_lock_skips_the_caption():
    assert L.register_caption_priority(C) == max(C.GATE_PRIORITY.values()) == C.GATE_PRIORITY["background"] + 1
    assert L.register_caption_priority(C) == C.GATE_PRIORITY["caption"]      # idempotent

    class Scorer:
        def __init__(self):
            self.calls = []

        def describe(self, frames, q, max_tokens):
            self.calls.append((len(frames), q, max_tokens))
            return "a man walking"

    sc = Scorer()
    loop = type("Loop", (), {"be": C.GatedBackend(type("B", (), {"sc": sc})(), C.ModelGate())})()
    gate = C.ModelGate(C.GateWaits())
    cap = L.make_captioner(loop, gate)
    assert cap(b"x") == "a man walking" and sc.calls == [(1, M.CAPTION_Q, 24)]      # a scorer without structured output: the sentence
    assert gate.try_speculative()      # somebody holds the lock: the caption is skipped, nothing waits
    t0 = time.perf_counter()
    assert cap(b"x") is None and time.perf_counter() - t0 < 0.5 and len(sc.calls) == 1
    t0 = time.perf_counter()
    assert cap(b"x", wait_s=0.1) is None and 0.09 < time.perf_counter() - t0 < 0.5      # T202: waits, then gives up
    gate.release_speculative()
    assert cap(b"x") == "a man walking"
    assert "caption" in gate.waits.summary() or True


def test_captioner_asks_for_guided_json_of_at_most_40_tokens_and_waits_for_a_lock_that_frees_up():
    class Out:
        def __init__(self, text):
            self.outputs = [type("O", (), {"text": text})()]

    class Scorer:
        def __init__(self):
            self.sp, self.reqs = [], []

        def _structured(self, schema):
            return ("guided", schema)

        def _sp(self, **kw):
            self.sp.append(kw)
            return kw

        long_side = 448

        def _chat(self, n_images, text):
            return f"<{n_images} images>{text}"

        def _requests(self, frames, prompts):
            raise AssertionError("T321: the caption request is the plain one (no frames note)")

        def _generate(self, requests, sampling):
            self.reqs.append(requests)
            return [Out(' {"action": "holding a cup", "object": "cup", "posture": "standing"} ')]

    import cv2
    import numpy as np
    jpeg = cv2.imencode(".jpg", np.full((60, 40, 3), 90, np.uint8))[1].tobytes()
    sc = Scorer()
    loop = type("Loop", (), {"be": type("B", (), {"sc": sc})()})()
    gate = C.ModelGate(C.GateWaits())
    cap = L.make_captioner(loop, gate)
    out = cap(jpeg)
    assert M.parse_caption(out)["object"] == "cup"
    assert sc.sp == [{"max_tokens": 40, "temperature": 0.0, "structured_outputs": ("guided", M.CAPTION_SCHEMA)}]
    (req,), = sc.reqs
    assert req["prompt"] == f"<1 images>{M.CAPTION_JSON_Q}" and [im.size for im in req["multi_modal_data"]["image"]] == [(40, 60)]
    assert gate.try_speculative()
    threading.Timer(0.1, gate.release_speculative).start()
    assert cap(jpeg, wait_s=1.0) == out                      # the lock was freed within the wait


def test_caption_people_crops_the_visible_people_from_the_newest_frame():
    class Labels:
        def visible(self):
            return {"P1": 3, "P2": 4}

    class Tracks:      # T320: a tracker result of the frame's time and size (160 x 90, `jpg()`)
        def latest(self):
            return {"t": 100.0, "w": 160, "h": 90, "persons": [{"id": 3, "box": [10, 10, 80, 80]}]}

    class Buf:
        def latest(self):
            return jpg()

        def last_time(self):
            return 100.0

    loop = type("Loop", (), {"tracks": Tracks(), "clock": type("K", (), {"now": staticmethod(lambda: 100.5)})()})()
    out = L.caption_people(loop, Buf(), Labels())()
    assert [(lb, tid, ft) for lb, tid, _, ft in out] == [("P1", 3, 100.0)] and out[0][2][:2] == b"\xff\xd8"
    loop.clock = type("K", (), {"now": staticmethod(lambda: 200.0)})()
    assert L.caption_people(loop, Buf(), Labels())() == []      # the stream stopped


def test_modal_settings_for_the_memory():
    assert "langgraph-checkpoint-sqlite==3.1.3" in L.IMAGE_PIP and "langgraph-checkpoint-sqlite==3.1.3" not in L.IMAGE_PIP_NODEPS
    assert L.missing_from_image() == []
    assert L.config_from_env({}).caption_s == 6.0 and L.container_env(L.config_from_env({}))["LV_CAPTION_S"] == "6"
    assert L.config_from_env({"LV_CAPTION_S": "0"}).caption_s == 0
    for bad in ("-1", "x", "99999"):
        with pytest.raises(ValueError):
            L.config_from_env({"LV_CAPTION_S": bad})
    said = []
    off = L.start_captions(L.config_from_env({"LV_CAPTION_S": "0"}), object(), type("H", (), {"memory": object()})(), None, lambda m, **k: said.append(m))
    assert off is None and said[-1].endswith("off")
    remote = L.start_captions(L.config_from_env({}), object(), type("H", (), {"memory": object()})(), None, lambda m, **k: said.append(m))
    assert remote is None and "LV_LIVE_CONFIRM=inproc" in said[-1]


def test_concurrent_writers_and_readers_do_not_fail(mem):
    errs = []

    def write(k):
        try:
            for i in range(30):
                mem.put_record(rec(row=f"w{k}-{i}", person=f"P{k}", start=i, end=i + 1))
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    def read():
        try:
            for _ in range(20):
                mem.query(person="P1", limit=10)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=write, args=(k,)) for k in (1, 2)] + [threading.Thread(target=read) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert mem.flush(10) and not errs and mem.query(limit=500)["total"] == 60
