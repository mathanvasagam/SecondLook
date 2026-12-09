"""Audit fixes of the daily-use features: routine counting (whole action, own camera, midnight, unknown names), retention and forget
(history, notifier rows, false-alarm bank, routines), the notifier (expiry, send-then-mark, held counts, test pool, control
characters, thumbnails, level 2 only, Unsure tags), camera health (frozen vs a still noisy scene, dark_ok kept), names (P-labels,
forget of an earlier label), the calibrator's changed verdict and the picture count of a named person."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.unit.test_live_server import KEY, make_system
from tests.unit.test_notify import ALERT, ENV, Clock, make_notifier, wait_for

from secondlook.watch import face as F
from secondlook.watch import health as HL
from secondlook.watch import history as H
from secondlook.watch import live_server as LS
from secondlook.watch import memory as M
from secondlook.watch import notify as NT
from secondlook.watch import routines as RT
from secondlook.watch import sensitivity as SENS
from secondlook.watch import suppress as SUP
from secondlook.watch import temporal as TM

DAY = 86400.0
D0 = 20_000 * DAY


# ------------------------------------------------------------------------------------------------ routines
@pytest.fixture
def served(tmp_path):
    mem = M.MemoryStore(tmp_path / "memory.sqlite", clock=lambda: D0 + 22 * 3600)
    mem.anchor_ms = lambda: 0
    sessions = {"": ["s1"], "cam1": ["s2"]}
    history = SimpleNamespace(root=tmp_path, memory=mem, session_id="s1",
                              camera_session_ids=lambda key, lo, hi: sessions.get(key, []))
    system = make_system()
    app = LS.create_live_app(system, KEY, history=history)
    with TestClient(app, headers={"X-LV-Key": KEY}) as c:
        yield system, c, mem
    mem.close()


def alert(mem, session, i, label, person, hour):
    mem.observe_alert(session=session, alert_id=f"{session}-a{i}", label=label, person=person, t=D0 + hour * 3600, confidence=0.9)


def test_a_routine_counts_rows_with_every_word_not_one_shared_word(served):
    """R5 H1: "take medicine" is not met by "someone takes a phone" (one shared word)."""
    _system, c, mem = served
    alert(mem, "s1", 1, "someone takes a phone", "P1", 9)
    alert(mem, "s1", 2, "someone takes medicine", "P1", 12)
    mem.flush(5.0)
    r = RT.Routine(what="take medicine", by_min=21 * 60, person="P1")
    assert c.app.state.routines["count"](r, int(D0 * 1000), int((D0 + DAY) * 1000)) == 1
    r2 = RT.Routine(what="took medicine", by_min=21 * 60, person="P1")      # an irregular past tense still matches
    assert c.app.state.routines["count"](r2, int(D0 * 1000), int((D0 + DAY) * 1000)) == 1


def test_a_routine_counts_only_its_own_camera(served):
    """R3 item 8: P1 of camera 1 is not P1 of camera 0; the routine keeps the slot it was made from (older files: slot 0)."""
    _system, c, mem = served
    alert(mem, "s1", 1, "someone drinks water", "P1", 9)
    alert(mem, "s2", 1, "someone drinks water", "P1", 10)
    alert(mem, "s2", 2, "someone drinks water", "P1", 11)
    mem.flush(5.0)
    count = c.app.state.routines["count"]
    lo, hi = int(D0 * 1000), int((D0 + DAY) * 1000)
    assert count(RT.Routine(what="drink water", by_min=20 * 60, person="P1"), lo, hi) == 1
    assert count(RT.Routine(what="drink water", by_min=20 * 60, person="P1", slot=1), lo, hi) == 2
    made = c.post("/api/routines", json={"text": "remind me if P1 has not drunk water by 8 PM"}).json()["routine"]
    assert made["slot"] == 0
    assert c.post("/api/routines?cam=7", json={"text": "remind me if P1 has not drunk water by 8 PM"}).status_code == 404
    old = {k: v for k, v in RT.Routine(what="walk", by_min=600).__dict__.items() if k != "slot"}
    assert RT.Routine(**old).slot == 0


def test_a_routine_for_an_unknown_name_is_refused(served):
    """R5 L13: a name nobody has would count 0 and be reported missed every day."""
    system, c, _mem = served
    r = c.post("/api/routines", json={"text": "remind me if Grandpa has not eaten lunch by 2 PM"})
    assert r.status_code == 400 and "Grandpa" in r.json()["detail"]
    assert system.loop.submit("remind me if Grandpa has not eaten lunch by 2 PM") == "instruction"
    assert c.app.state.live.routines.list() == []
    assert any(e.get("type") == "plan_error" and "Grandpa" in e.get("say", "") for e in system.hub.recent())


def test_a_midnight_deadline_is_the_end_of_the_day():
    """R1 M2: "by midnight" was by_min 0, always past: reported missed every day at 00:0x."""
    r = RT.parse_routine("remind me if P1 has not taken medicine by midnight")
    assert r.by_min == TM.DAY_MIN and RT.parse_routine("remind me if P1 has not walked by 12 am").by_min == TM.DAY_MIN
    assert RT.Routine(what="walk", by_min=0).by_min == TM.DAY_MIN and r.name.endswith("by midnight")
    st = RT.RoutineStore(None)
    st.add(r, now_s=D0 + 10 * 3600)
    seen = []

    def count(rr, lo, hi):
        seen.append((lo, hi))
        return 0
    assert st.due(D0 + 23 * 3600, count) == [] and seen == []      # the same day: not decided yet
    evs = st.due(D0 + DAY + 60, count)
    assert [e["by"] for e in evs] == ["midnight"] and seen == [(int(D0 * 1000), int((D0 + DAY) * 1000))]      # the day before
    assert st.due(D0 + DAY + 120, count) == []
    assert st.due(D0 + 2 * DAY + 60, lambda *_: 1) == []      # met


def test_forgetting_a_name_drops_its_routines(tmp_path):
    st = RT.RoutineStore(tmp_path / RT.FILE)
    st.add(RT.Routine(what="walk", by_min=600, person="Mom"), now_s=D0)
    keep = st.add(RT.Routine(what="walk", by_min=600, person="P1"), now_s=D0)
    assert len(st.drop_person("mom")) == 1 and [r.id for r in RT.RoutineStore(tmp_path / RT.FILE).list()] == [keep.id]


def test_delete_is_origin_checked_by_the_guard(served):
    """R2 L9: the Guard refused a foreign Origin for POST only; DELETE /api/routines is state-changing too."""
    _system, c, _mem = served
    sid = c.app.state.auth.new_session()
    bare = TestClient(c.app)
    bare.cookies.set(LS.SESSION_COOKIE, sid)
    assert bare.delete("/api/routines?id=x", headers={"origin": "https://evil.example"}).status_code == 403
    assert bare.delete("/api/routines?id=x").status_code == 404


# ------------------------------------------------------------------------------------------------ history retention and forget
def emit_alert(store, loop, t, person="P1"):
    loop.emit({"type": "alert", "t": t, "label": "opens the door", "p_yes": 0.8, "confirm": {"p_x": 0.9}, "person": person,
               "t_window_end": t + 0.5, "t_emit": t + 1.0})
    loop.emit({"type": "person_check", "t": t, "person": person, "rule": "waves (P1)", "p_yes": 0.3})


def test_retention_keeps_the_live_session_and_purges_by_alert_time(tmp_path):
    """R5 M3: a session running past the retention keeps its checks and its recent clips; an alert older than the retention loses its
    clip whatever session it is in; listeners hear the pass and a new retention."""
    from tests.unit.test_history import attached
    now = [1_700_000_000.0]
    s = H.HistoryStore(tmp_path, clock=lambda: now[0], stats_every_s=3600, commit_every_s=3600, keep_days=30, key=b"k" * 32)
    heard: list = []
    s.on_purge.append(lambda n: heard.append(("purge", n)))
    s.on_keep_days.append(lambda n: heard.append(("keep", n)))
    try:
        loop, _ = attached(s)
        emit_alert(s, loop, 10.0)
        s.flush()
        now[0] += 40 * 86400
        emit_alert(s, loop, 20.0)
        s.flush()
        old_aid, new_aid = (f"{s.session_id}-a1", f"{s.session_id}-a2")
        s.purge_now()
        assert not (tmp_path / "clips" / s.session_id / old_aid).exists()
        assert (tmp_path / "clips" / s.session_id / new_aid).is_dir()
        with s._ro() as db:
            assert db.execute("SELECT COUNT(*) FROM checks WHERE session=?", (s.session_id,)).fetchone()[0] == 2
        s.set_keep_days(40)
        assert ("purge", 30) in heard and ("keep", 40) in heard
    finally:
        s.close()


def test_forget_person_blanks_their_alerts_and_clips(tmp_path):
    """R5 M4: a forgotten person's alerts lose clip, person, sentence and evidence; their checks go; others stay."""
    from tests.unit.test_history import attached
    s = H.HistoryStore(tmp_path, stats_every_s=3600, commit_every_s=3600, key=b"k" * 32)
    try:
        loop, _ = attached(s)
        emit_alert(s, loop, 10.0, "P1")
        emit_alert(s, loop, 11.0, "P2")
        s.flush()
        sid = s.session_id
        assert s.forget_person([f"P1@{sid}"]) == [f"{sid}-a1"]
        assert not (tmp_path / "clips" / sid / f"{sid}-a1").exists() and (tmp_path / "clips" / sid / f"{sid}-a2").is_dir()
        with s._ro() as db:
            assert [r[0] for r in db.execute("SELECT person FROM alerts ORDER BY id")] == [None, "P2"]
            assert [r[0] for r in db.execute("SELECT person FROM checks")] == ["P2"]
    finally:
        s.close()


def test_alert_lists_leave_out_suppressed_alerts(tmp_path):
    """R5 M8: alerts_between (the digest) and timeline left suppressed alerts in."""
    from tests.unit.test_history import attached
    s = H.HistoryStore(tmp_path, stats_every_s=3600, commit_every_s=3600)
    try:
        loop, _ = attached(s)
        loop.emit({"type": "alert", "t": 1.0, "label": "opens the door", "p_yes": 0.8})
        loop.emit({"type": "alert_suppressed", "t": 2.0, "label": "opens the door", "p_yes": 0.8})
        s.flush()
        now = int(time.time() * 1000)
        assert len(s.alerts_between(now - 60_000, now + 60_000)) == 1
        assert sum(len(lane["alerts"]) if "alerts" in lane else lane.get("n", 0)
                   for lane in s.timeline(now - 60_000, now + 60_000)["lanes"]) <= 1
        with s._ro() as db:
            assert db.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 2
    finally:
        s.close()


def test_camera_session_ids(tmp_path):
    s = H.HistoryStore(tmp_path, stats_every_s=3600, commit_every_s=3600)
    try:
        cs = s.camera_session("cam1")
        assert s.camera_session_ids("") == [s.session_id] and s.camera_session_ids("cam1") == [cs.session_id]
        assert s.camera_session_ids("", time.time() - 60, time.time() + 60) == [s.session_id]
        assert s.camera_session_ids("", None, time.time() - 86400) == []
    finally:
        s.close()


def test_the_bank_drops_ratings_of_a_session_an_alert_or_the_retention():
    bank = SUP.AlarmBank(clock=lambda: 1000.0)
    v = np.ones(4, np.float32)
    for aid in ("s1-a1", "s1-a2", "s2-a1"):
        bank.add("r", aid, v, "false")
    assert bank.purge(session="s1") == 2 and bank.verdict("s2-a1") == "false"
    assert bank.purge(aids=["s2-a1"]) == 1 and bank.counts() == {}
    bank.add("r", "s3-a1", v, "true")
    assert bank.purge(before_wall=999.0) == 0 and bank.purge(before_wall=1001.0) == 1


# ------------------------------------------------------------------------------------------------ the notifier
def test_an_old_pending_row_expires_instead_of_escalating(tmp_path):
    """R2 M3: a row found days later (a long restart) must not escalate."""
    clock = Clock()
    NT.NotifyDB(tmp_path / NT.DB_FILE).add("s1-a1", "fall", clock.t, "pending", {"label": "fall"}, clock.t)      # an older version's row
    n, _calls = make_notifier(tmp_path, clock)
    clock.t += NT.ESCALATE_MAX_AGE_S + 60
    assert n.escalate_due() == 0 and n.db.get("s1-a1")["state"] == "expired"
    n.stop()


def test_a_row_is_marked_escalated_only_after_its_send(tmp_path):
    """R2 M3: a stop between taking a row and sending it left it marked sent; now it goes back to pending at the next start."""
    clock = Clock()
    db = NT.NotifyDB(tmp_path / NT.DB_FILE)
    db.add("s1-a1", "fall", clock.t, "pending", {"label": "fall"}, clock.t)
    assert [r["aid"] for r in db.take_due(clock.t + 1)] == ["s1-a1"] and db.get("s1-a1")["state"] == "sending"
    assert NT.NotifyDB(tmp_path / NT.DB_FILE).get("s1-a1")["state"] == "pending"      # a restart: sent at the next check
    n, calls = make_notifier(tmp_path, clock)
    assert n.escalate_due() == 1 and wait_for(lambda: n.db.get("s1-a1")["state"] == "escalated") and len(calls) == 1
    assert n.db.get("s1-a1")["info"] == {}      # only a pending row keeps the message fields
    n.stop()


def test_quiet_hour_counts_survive_a_restart(tmp_path):
    clock = SimpleNamespace(t=1_800_000_000.0)      # 08:00 UTC
    n, _calls = make_notifier(tmp_path, lambda: clock.t)
    n.settings.set({"quiet": [[7 * 60, 9 * 60]]})
    n.handle({**ALERT, "id": "n1", "level": "notice"})
    n.stop()
    n2, calls2 = make_notifier(tmp_path, lambda: clock.t)
    assert n2.held["alerts"] == {"fall": 1}
    clock.t += 3600
    assert n2.flush_held() and wait_for(lambda: len(calls2) == 1) and n2.held["alerts"] == {}
    assert NT.Notifier(tmp_path, b"k" * 32, env={}, clock=lambda: clock.t).held["alerts"] == {}
    n2.stop()


def test_forget_and_retention_drop_notifier_rows(tmp_path):
    clock = Clock()
    n, _calls = make_notifier(tmp_path, clock)
    for aid in ("s1-a1", "s1-a2", "s2-a1"):
        n.handle({**ALERT, "id": aid})
    assert n.forget(session="s1") == 2 and n.db.get("s2-a1") is not None
    assert n.forget(aids=["s2-a1"]) == 1 and n.db.get("s2-a1") is None
    n.handle({**ALERT, "id": "s3-a1"})
    assert n.forget(before=clock.t + 1) == 1
    n.stop()


def test_test_sends_have_their_own_pool_and_a_rate_limit(tmp_path):
    """R2 M6: test presses never hold an alert behind them, and at most one test goes out per 30 s."""
    release = threading.Event()
    sent: list[str] = []

    def handle(req):
        if b"test from the SecondLook" in req.content:
            release.wait(5)
        sent.append(req.content.decode(errors="replace")[:20])
        return httpx.Response(200)
    clock = Clock()
    n = NT.Notifier(tmp_path, b"k" * 32, env=ENV, client=httpx.Client(transport=httpx.MockTransport(handle)), clock=clock,
                    sleep=lambda s: None)
    n.settings.set({"level1": ["ntfy"], "level2": []})
    presses = [threading.Thread(target=n.test) for _ in range(5)]
    for t in presses:
        t.start()
    time.sleep(0.2)
    n.handle(dict(ALERT))
    assert wait_for(lambda: any("Who: P1" in x for x in sent), 2.0)      # not behind the tests
    release.set()
    for t in presses:
        t.join(5)
    assert sum(1 for x in sent if x.startswith("This is a test")) == 1
    got = n.test()
    assert got["ntfy"]["ok"] is False and got["ntfy"]["error"].startswith("try again in")
    n.stop()


def test_headers_carry_no_control_characters():
    """R2 L8: a CR in a label broke the ntfy Title header and the email Subject."""
    out = NT._ascii("fall\rX-Evil: 1\x00\x1b end")
    assert not any(ord(ch) < 32 or ord(ch) == 127 for ch in out) and "fall / X-Evil" in out


def test_the_thumbnail_is_waited_for_briefly(tmp_path):
    """R2 L9: the thumb is written after the alert event; an alert with include_image waits for it a little."""
    clock = Clock()
    n, calls = make_notifier(tmp_path, clock)
    n.settings.set({"include_image": True, "level2": []})
    asks = []
    n.image_fn = lambda aid: (asks.append(aid), b"\xff\xd8jpeg" if len(asks) >= 3 else None)[1]
    n.handle(dict(ALERT))
    assert wait_for(lambda: len(calls) == 1) and calls[0].method == "PUT" and calls[0].content == b"\xff\xd8jpeg"
    n.image_fn = lambda aid: None
    n.handle({**ALERT, "id": "s1-a2"})
    assert wait_for(lambda: len(calls) == 2) and calls[1].method == "POST"      # never written: the text goes alone
    n.stop()


def test_level2_only_urgent_goes_out_at_once(tmp_path):
    clock = Clock()
    n, calls = make_notifier(tmp_path, clock)
    n.settings.set({"level1": [], "level2": ["sms"]})
    n.handle(dict(ALERT))
    assert wait_for(lambda: len(calls) == 1) and "api.twilio.com" in str(calls[0].url) and b"NOT+ACKNOWLEDGED" not in calls[0].content
    assert n.db.get("s1-a1")["state"] == "escalated" and n.escalate_due() == 0
    n.stop()


def test_old_rows_are_pruned(tmp_path):
    clock = Clock()
    db = NT.NotifyDB(tmp_path / NT.DB_FILE)
    db.add("s1-a1", "fall", clock.t, "none", {}, clock.t)
    db.add("s1-a2", "fall", clock.t, "none", {}, clock.t + NT.KEEP_ROWS_S + 1)
    assert db.get("s1-a1") is None and db.get("s1-a2") is not None


def test_a_tagged_alert_is_unsure_unless_life_safety(tmp_path):
    """R1 docs: suppress.action == "tag" on a rule that is not life-safety: one low-priority "Unsure" push, no escalation; a
    life-safety rule's tagged alert goes to every chosen app at once (5 Dec 2026: no waiting for an acknowledgement)."""
    clock = Clock()
    n, calls = make_notifier(tmp_path, clock)
    tag = {"action": "tag", "sim_false": 0.9}
    n.handle({**ALERT, "id": "u1", "label": "drinks water", "question": "Is someone drinking water?", "suppress": tag})
    assert wait_for(lambda: len(calls) == 1)
    assert calls[0].headers["Priority"] == str(NT.UNSURE_PRIORITY) and calls[0].headers["Title"].startswith("Maybe a false alarm: ")
    assert n.db.get("u1")["state"] == "none"
    n.handle({**ALERT, "id": "f1", "suppress": tag})      # "fall": life-safety
    assert wait_for(lambda: len(calls) == 3) and n.db.get("f1")["state"] == "escalated"
    assert next(r for r in calls[1:] if "ntfy.example" in str(r.url)).headers["Priority"] == "5"
    assert any("api.twilio.com" in str(r.url) for r in calls[1:])
    n.stop()


# ------------------------------------------------------------------------------------------------ camera health
def test_a_still_scene_with_light_noise_is_not_frozen():
    """R5 L10: an RTSP heartbeat of an empty room changes by a little noise; only byte-identical or about-zero-difference frames
    count as frozen."""
    rng = np.random.default_rng(1)
    base = rng.integers(40, 220, size=(120, 160, 3), dtype=np.uint8)

    def noisy(i):
        f = base.copy()
        m = np.random.default_rng(100 + i).random((120, 160)) < 0.03      # mean grey difference about 0.06
        f[m] = np.clip(f[m].astype(int) + 1, 0, 255).astype(np.uint8)
        return f
    h = HL.CameraHealth()
    t = 0.0
    while t < 120:
        h.feed(noisy(int(t * 4)), t)
        h.tick(t)
        t = round(t + 0.25, 6)
    assert h.state == HL.OK
    h2 = HL.CameraHealth()
    t = 0.0
    while t < 70:
        h2.feed(base.copy(), t)      # byte-identical copies: frozen
        h2.tick(t)
        t = round(t + 0.25, 6)
    assert h2.state == HL.FROZEN


def test_dark_ok_is_kept_next_to_the_zones(tmp_path):
    path = tmp_path / LS.HEALTH_FILE
    assert LS.load_dark_ok(path, ["", "cam1"]) == [False, False]
    LS.save_dark_ok(path, "cam1", True)
    assert LS.load_dark_ok(path, ["", "cam1"]) == [False, True]
    path.write_text("{broken")
    assert LS.load_dark_ok(path, [""]) == [False]


# ------------------------------------------------------------------------------------------------ names and calibration
def test_a_name_cannot_look_like_a_label():
    assert F.LABEL_LIKE.match("P2") and F.LABEL_LIKE.match("p 12") and not F.LABEL_LIKE.match("Pat")


def test_the_calibrator_counts_a_changed_verdict_once():
    """R1 m11: true then false on one alert was two ratings (both counts and both steps)."""
    cal = SENS.Calibrator(mode="on", clock=lambda: 1000.0)
    once = SENS.Calibrator(mode="on", clock=lambda: 1000.0)
    fc = LS.FeedbackCalibration(SimpleNamespace(items=[]), cal)
    assert fc.apply({"id": "a1", "verdict": "true", "rule_id": "r", "label": "waves"})
    assert fc.apply({"id": "a1", "verdict": "false", "rule_id": "r", "label": "waves"})
    once.rate("r", "false")
    a, b = cal.rules["r"], once.rules["r"]
    assert (a.rated, a.true, a.false) == (1, 0, 1) and abs(a.offset - b.offset) < 1e-9
    fc.stop()


def test_a_named_count_looks_only_at_that_persons_moments():
    """R5 M5: the picture fallback of a count of "Mom" searched everyone."""
    calls = []
    a = M.PastAsker.__new__(M.PastAsker)
    a.memory = SimpleNamespace(query=lambda **kw: {"rows": [], "next": None})
    a.keep_days, a.verify = 30.0, object()
    a.named = lambda text: [{"person_ids": ["P2@s1"]}]
    a.candidates = lambda phrase, sources, lo, hi, session, person=None, **k: calls.append((session, person)) or []
    plan = M.AskPlan2(intent="when", verb="drink", object="water", time=M.TimeSpec(kind="none"))
    out = a._count(plan, "how many times did Mom drink water", int(D0 * 1000), 0, None, None, None, 0.0, 0.0)
    assert calls == [("s1", "P2@s1")] and out["count"] == 0


def test_json_of_routines_stays_readable(tmp_path):
    path = tmp_path / RT.FILE
    path.write_text(json.dumps({"routines": [{"what": "walk", "by_min": 0, "min_count": 1, "tz_offset_min": 0, "person": None,
                                              "name": "someone: walk by 00:00", "id": "abc"}], "reported": {}}))
    (r,) = RT.RoutineStore(path).list()
    assert r.slot == 0 and r.by_min == TM.DAY_MIN
