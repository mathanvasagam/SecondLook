"""Item 10: routine checks (routines.py), their timer and routes in the live server, the notifier's routine message, the 24 h
timeline (history.timeline_lanes, GET /api/history/timeline) and the dashboard's pure helpers for counts, timeline and routines."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.unit.test_live_server import KEY, make_system
from tests.unit.test_notify import Clock as NClock
from tests.unit.test_notify import make_notifier, wait_for

from secondlook.watch import history as H
from secondlook.watch import live_server as LS
from secondlook.watch import memory as M
from secondlook.watch import routines as RT

ROOT = Path(__file__).resolve().parents[2]
DASH_JS = (ROOT / "src/secondlook/watch/static/dash.js").read_text(encoding="utf-8")
DAY = 86400.0
D0 = 20_000 * DAY                    # a UTC midnight (2024-10-04)


# ------------------------------------------------------------------------------------------------ parsing and evaluation
@pytest.mark.parametrize("text,person,what,n,by", [
    ("remind me if P1 has not taken medicine by 9 PM", "P1", "taken medicine", 1, 21 * 60),
    ("tell me if someone drank water fewer than 3 times by 8 PM", None, "drank water", 3, 20 * 60),
    ("Remind me if Mom hasn't eaten lunch by 2:30 pm", "Mom", "eaten lunch", 1, 14 * 60 + 30),
    ("remind me if Grandpa Joe did not take his pills by noon.", "Grandpa Joe", "take his pills", 1, 12 * 60),
    ("let me know if person 2 has not walked twice by 18:00", "P2", "walked", 2, 18 * 60),
])
def test_parse_routine(text, person, what, n, by):
    r = RT.parse_routine(text, -330)
    assert (r.person, r.what, r.min_count, r.by_min, r.tz_offset_min) == (person, what, n, by, -330)


@pytest.mark.parametrize("text", ["tell me when P2 opens the door", "remind me if P1 has not taken medicine by 25:00",
                                  "how many times did P1 drink water today?", ""])
def test_not_a_routine(text):
    assert RT.parse_routine(text) is None


def test_evaluate_due_met_missed_in_local_time():
    r = RT.Routine(what="drink water", by_min=20 * 60, min_count=3, tz_offset_min=-330)      # India: 20:00 IST = 14:30 UTC
    assert RT.evaluate(r, 1, D0 + 14 * 3600) == "due"
    assert RT.evaluate(r, 1, D0 + 14.5 * 3600) == "missed"
    assert RT.evaluate(r, 3, D0 + 10 * 3600) == "met"
    assert RT.local_day(D0 + 19 * 3600, -330) == RT.local_day(D0, 0) + 1                  # 00:30 IST is the next local day
    assert RT.day_start_s(D0 + 19 * 3600, -330) == D0 + 18.5 * 3600
    with pytest.raises(ValueError):
        RT.Routine(what="", by_min=10)
    with pytest.raises(ValueError):
        RT.Routine(what="x", by_min=10, min_count=0)


def test_store_reports_a_missed_routine_once_per_day_and_persists(tmp_path):
    path = tmp_path / RT.FILE
    st = RT.RoutineStore(path)
    r = st.add(RT.Routine(what="take medicine", by_min=21 * 60, person="P1"), now_s=D0 + 8 * 3600)
    counts = {"n": 0}
    assert st.due(D0 + 20 * 3600, lambda *_: counts["n"]) == []                         # before the deadline
    evs = st.due(D0 + 21 * 3600 + 30, lambda *_: counts["n"])
    assert [e["type"] for e in evs] == ["routine_missed"] and evs[0]["routine"] == r.id and evs[0]["by"] == "21:00"
    assert st.due(D0 + 22 * 3600, lambda *_: 0) == []                                    # once per day
    st2 = RT.RoutineStore(path)                                                         # a restart remembers it
    assert st2.due(D0 + 23 * 3600, lambda *_: 0) == []
    counts["n"] = 1
    assert st2.due(D0 + DAY + 21 * 3600 + 5, lambda *_: counts["n"]) == []               # the next day: met
    assert st2.delete(r.id) and not st2.delete(r.id) and RT.RoutineStore(path).list() == []


def test_a_routine_added_after_its_deadline_waits_for_the_next_day():
    st = RT.RoutineStore(None)
    st.add(RT.Routine(what="walk", by_min=9 * 60), now_s=D0 + 10 * 3600)
    assert st.due(D0 + 11 * 3600, lambda *_: 0) == []
    assert len(st.due(D0 + DAY + 9 * 3600 + 1, lambda *_: 0)) == 1


def test_a_count_failure_is_tried_again_at_the_next_tick():
    st = RT.RoutineStore(None)
    st.add(RT.Routine(what="walk", by_min=9 * 60), now_s=D0)

    def broken(*_):
        raise OSError("store busy")
    assert st.due(D0 + 9 * 3600 + 5, broken) == []
    assert len(st.due(D0 + 9 * 3600 + 65, lambda *_: 0)) == 1


# ------------------------------------------------------------------------------------------------ live server: routes and timer
@pytest.fixture
def served(tmp_path):
    mem = M.MemoryStore(tmp_path / "memory.sqlite", clock=lambda: D0 + 22 * 3600)
    mem.anchor_ms = lambda: 0
    history = SimpleNamespace(root=tmp_path, memory=mem, session_id="s1")
    system = make_system()
    app = LS.create_live_app(system, KEY, history=history)
    with TestClient(app, headers={"X-LV-Key": KEY}) as c:
        yield system, c, mem
    mem.close()


def test_routine_tick_counts_memory_rows_and_emits_once(served):
    system, c, mem = served
    for i, hour in enumerate((9, 9.001, 12)):          # two rows 3.6 s apart are one occurrence
        mem.observe_alert(session="s1", alert_id=f"s1-a{i}", label="someone drinks water", person="P1", t=D0 + hour * 3600,
                          confidence=0.9)
    mem.observe_alert(session="s1", alert_id="s1-a9", label="someone opens the door", person="P1", t=D0 + 13 * 3600, confidence=0.9)
    mem.flush(5.0)
    r = c.post("/api/routines", json={"text": "tell me if someone drank water fewer than 3 times by 8 PM", "tz_offset_min": 0})
    assert r.status_code == 200 and r.json()["routine"]["min_count"] == 3
    rid = r.json()["routine"]["id"]
    tick = c.app.state.routines["tick"]
    routine = c.app.state.live.routines.list()[0]
    assert c.app.state.routines["count"](routine, int(D0 * 1000), int((D0 + DAY) * 1000)) == 2
    evs = tick(D0 + 20 * 3600 + 10)
    assert [(e["type"], e["count"], e["min_count"]) for e in evs] == [("routine_missed", 2, 3)]
    assert any(e.get("type") == "routine_missed" for e in system.hub.recent())
    assert tick(D0 + 21 * 3600) == []
    listed = c.get("/api/routines").json()["routines"]
    assert listed[0]["id"] == rid and listed[0]["by"] == "20:00" and "state" in listed[0]
    assert c.post("/api/routines", json={"text": "watch the door"}).status_code == 400
    assert c.post("/api/routines", json={"what": "walk", "by": "7:30", "min_count": 2}).json()["routine"]["by"] == "07:30"
    assert c.post("/api/routines", json={"what": "walk", "by": "27:30"}).status_code == 400
    assert c.delete(f"/api/routines?id={rid}").status_code == 200 and c.delete(f"/api/routines?id={rid}").status_code == 404


def test_a_spoken_routine_is_added_not_planned(served):
    system, c, _mem = served
    assert system.loop.submit("remind me if P1 has not taken medicine by 9 PM") == "instruction"
    (r,) = c.app.state.live.routines.list()
    assert r.person == "P1" and r.what == "taken medicine"
    assert any(e.get("type") == "routine_added" for e in system.hub.recent())


def test_the_notifier_sends_a_routine_message_without_a_name(tmp_path):
    n, calls = make_notifier(tmp_path, NClock())
    n.handle({"type": "routine_missed", "what": "take medicine", "person": "Mom", "count": 0, "min_count": 1, "by": "21:00"})
    assert wait_for(lambda: len(calls) == 1)
    body = calls[0].content.decode()
    assert "Routine missed" in calls[0].headers["Title"] and "a named person" in body and "Mom" not in body and "21:00" in body
    ev = {"type": "routine_missed", "what": "walk", "person": "P2", "count": 1, "min_count": 2, "by": "18:00"}
    n.on_event(ev)
    assert n.q.qsize() == 1                       # the hub event is queued for the push thread
    n.handle(ev)
    assert wait_for(lambda: len(calls) == 2) and "P2" in calls[1].content.decode()
    n.stop()


# ------------------------------------------------------------------------------------------------ timeline
def test_timeline_lanes_merge_events_and_rate():
    al = [{"id": "a1", "t_ms": 1000, "rule": "fall", "verdict": None}, {"id": "a2", "t_ms": 4000, "rule": "fall", "verdict": "true"},
          {"id": "a3", "t_ms": 60_000, "rule": "fall", "verdict": "false"}, {"id": "a4", "t_ms": 2000, "rule": "door", "verdict": None}]
    lanes = H.timeline_lanes(al, 6000)
    assert [ln["rule"] for ln in lanes] == ["fall", "door"] and lanes[0]["n"] == 3
    assert lanes[0]["marks"] == [{"t_ms": 1000, "end_ms": 4000, "count": 2, "id": "a1", "rating": "true"},
                                 {"t_ms": 60_000, "end_ms": 60_000, "count": 1, "id": "a3", "rating": "false"}]


def test_timeline_route_on_the_history_store(tmp_path):
    from tests.unit.test_history import alert_ev, attached

    from secondlook.watch import web
    s = H.HistoryStore(tmp_path / "h", stats_every_s=0.05, commit_every_s=3600, key=b"k" * 32)
    loop, _ = attached(s)
    loop.emit(alert_ev(person="P1", sentence="x"))
    time.sleep(0.3)
    s.flush()
    c = TestClient(web.create_app(loop, None, None, history=s))
    tl = c.get("/api/history/timeline").json()
    assert tl["to_ms"] - tl["from_ms"] == 86_400_000 and len(tl["lanes"]) == 1 and tl["lanes"][0]["marks"][0]["count"] == 1
    assert c.get("/api/history/timeline?from_ms=10&to_ms=5").status_code == 400
    s.close()


# ------------------------------------------------------------------------------------------------ dashboard helpers (node)
NODE = shutil.which("node")


def helpers() -> str:
    m = re.search(r"// ==== recall helpers[^\n]*\n(.*?)// ==== end recall helpers", DASH_JS, re.DOTALL)
    assert m, "recall helpers block is missing"
    return m.group(1)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dash_recall_helpers():
    js = helpers() + """
const tl = {from_ms: 0, to_ms: 1000, lanes: [{rule: "fall", n: 3, marks: [{t_ms: 0, end_ms: 500, count: 2, id: "a1", rating: "false"},
  {t_ms: 900, end_ms: 900, count: 1, id: "a2", rating: null}]}]};
const out = {
  c1: countView({path: "count", count: 1, times_ms: [5, "x", 7], thumbs: ["/api/history/alerts/s1-a2/thumb.jpg", 3]}),
  c0: countView({path: "count", count: 0}), other: countView({path: "when", count: 2}),
  aid: [alertIdOfThumb("/api/history/alerts/s1-a2/thumb.jpg"), alertIdOfThumb("/x.jpg")],
  lay: timelineLayout(tl, 1100, 20, 100),
  r: [routineLine({name: "P1: walk by 09:00", count: 0, min_count: 1, state: "missed"}), routineLine({what: "walk", count: null})],
  names: [personName({names: {P1: "Mom"}}, "P1"), personName({names: {}}, "P1"), personName(null, "P1")],
};
console.log(JSON.stringify(out));
"""
    out = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["c1"] == {"count": 1, "head": "1 time", "times": [5, 7], "thumbs": ["/api/history/alerts/s1-a2/thumb.jpg"]}
    assert out["c0"]["head"] == "0 times" and out["other"] is None
    assert out["aid"] == ["s1-a2", None]
    lay = out["lay"]
    m1, m2 = lay["lanes"][0]["marks"]
    assert lay["n"] == 3 and m1["x"] == 100 and m1["w"] == 496 and m1["cls"] == "tl-false" and m2["w"] == 3 and m2["cls"] == "tl-none"
    assert [t["x"] for t in lay["ticks"]] == [100, 348, 596, 844, 1092] and lay["height"] == 6 + 20 + 18
    assert out["r"] == ["P1: walk by 09:00 - 0 of 1 today (missed)", "walk"]
    assert out["names"] == ["Mom", "", ""]


def test_the_history_page_has_the_timeline_and_routines_in_order():
    html = (ROOT / "src/secondlook/watch/static/dash.html").read_text(encoding="utf-8")
    assert html.index('id="tl-panel"') < html.index('id="rt-panel"') < html.index('id="mem-panel"')
    assert html.index('id="m-answer"') < html.index('id="m-proof"') < html.index('id="m-timeline"')
    assert "createElementNS" in DASH_JS and "innerHTML" not in DASH_JS
