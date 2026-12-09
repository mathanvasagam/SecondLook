"""Item 11 wired end to end: the face memory's session, the alias and forget-name routes of the live server (the memory rows of the
person go too), rule scope by name in the watch loop and in the server's submit, and the page's name controls."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.unit.test_live_server import KEY, make_system_with
from tests.unit.test_t229_face import crop, memory

from secondlook.watch import live_server as LS
from secondlook.watch import loop as L
from secondlook.watch import memory as M
from secondlook.watch.plan import PlanError, parse_plan

ROOT = Path(__file__).resolve().parents[2]
NOW = 1_800_000_000.0
C = {"by": "the person", "date": "2026-12-02"}      # a consent record (needed with every name)


@pytest.fixture
def served(tmp_path):
    faces = memory(tmp_path)
    mem = M.MemoryStore(tmp_path / "memory.sqlite", clock=lambda: NOW)
    mem.anchor_ms = lambda: 0
    history = SimpleNamespace(memory=mem, session_id="s7", root=tmp_path)
    tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    emb = SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 512), np.float32))
    system = make_system_with(tracks)
    app = LS.create_live_app(system, KEY, history=history, embedder=emb, faces=faces)
    with TestClient(app, headers={"X-LV-Key": KEY}) as c:
        yield system, c, faces, mem
    mem.close()


def test_the_face_memory_records_the_history_session_and_the_loop_reads_names(served):
    system, _c, faces, _mem = served
    assert faces.session_id == "s7"
    assert system.loop.named == faces.named_in


def test_alias_route_is_opt_in_unique_and_validated(served):
    _system, c, faces, _mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P1")
    faces.process((2, crop(6), 0.0))
    faces.bind(2, "P2")
    r = c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": C})
    assert r.status_code == 200 and r.json()["alias"] == "Mom" and faces.pid_of_alias("mom") == r.json()["pid"]
    assert c.post("/api/faces/alias", json={"ref": "P2", "name": "MOM", "consent": C}).status_code == 400        # taken
    assert c.post("/api/faces/alias", json={"ref": "P2", "name": "1nvalid", "consent": C}).status_code == 400
    assert c.post("/api/faces/alias", json={"ref": "P9", "name": "Dad", "consent": C}).status_code == 404
    assert c.post("/api/faces/alias", json={"name": "Dad", "consent": C}).status_code == 400
    extra = c.app.state.live.state_extra()["faces"]
    assert extra["names"] == {"P1": "Mom"} and extra["named"] == ["Mom"]
    assert faces.aliases()["Mom"]["person_ids"] == ["P1@s7"]


def test_forget_name_removes_the_face_and_every_memory_row(served):
    _system, c, faces, mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P1")
    c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": C})
    for i, who in enumerate(("P1", "P1", "P2")):
        mem.observe_alert(session="s7", alert_id=f"s7-a{i}", label="someone drinks water", person=who, t=NOW - 3600 + 600 * i,
                          confidence=0.9)
    mem.flush(5.0)
    assert c.post("/api/faces/forget_name", json={"name": "nobody"}).status_code == 404
    r = c.post("/api/faces/forget_name", json={"name": "mom"})
    assert r.status_code == 200 and {k: r.json()[k] for k in ("forgotten", "sessions", "rows")} == {"forgotten": "Mom", "sessions": 1,
                                                                                                    "rows": 2}
    assert faces.pid_of_alias("Mom") is None and faces.aliases() == {}
    left = mem.query(lo=0, hi=int(NOW * 1000) + 1, limit=50)["rows"]
    assert [r["person"] for r in left] == ["P2"]
    assert c.post("/api/faces/forget_name", json={"name": "Mom"}).status_code == 404


def test_forget_name_drops_routines_scene_rows_and_label_like_names(served):
    """R5 M4, L13, L14: forgetting "Mom" also drops the routine naming her and the scene rows of her sessions; a routine for a name
    nobody has is refused; a name that looks like a label is refused."""
    _system, c, faces, mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P1")
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "P2", "consent": C}).status_code == 400
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": C}).status_code == 200
    assert c.post("/api/routines", json={"text": "remind me if Dad has not eaten lunch by 2 PM"}).status_code == 400
    assert c.post("/api/routines", json={"text": "remind me if Mom has not eaten lunch by 2 PM"}).status_code == 200
    mem.observe_scene(session="s7", text="P1 sits on the sofa", t_ms=int(NOW * 1000) - 60_000)
    mem.observe_scene(session="s8", text="P1 reads", t_ms=int(NOW * 1000) - 60_000)
    mem.flush(5.0)
    r = c.post("/api/faces/forget_name", json={"name": "Mom"}).json()
    assert r["routines"] == 1 and c.app.state.live.routines.list() == []
    left = mem.query(lo=0, hi=int(NOW * 1000) + 1, limit=50)["rows"]
    assert [x["session"] for x in left if x["source"] == "scene"] == ["s8"]


def test_forget_pid_blocks_a_label_only_while_it_is_live(served):
    """R5 L12: forgetting a stored person who had P2 in an earlier session must not block today's (different) P2."""
    _system, _c, faces, _mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P2")
    pid = faces.pid_of_label("P2")
    faces.release("P2")
    assert faces.forget_pid(pid) and "P2" not in faces.blocked


def test_submit_answers_a_named_person_who_is_not_in_view(served):
    system, _c, faces, _mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P1")
    faces.set_alias("P1", "Mom", C)
    with faces._lock:
        for p in faces.people.values():
            p.live = False                     # Mom is known but not in view now
    assert system.loop.submit("watch Mom for falls") == "instruction"
    err = [e for e in system.hub.recent() if e.get("type") == "plan_error"]
    assert err and err[-1]["error"] == "Mom is not in view right now"
    assert system.loop.submitted == []


# ------------------------------------------------------------------------------------------------ the loop
class Clock:
    def now(self):
        return 100.0


class Buf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return None

    def last_time(self):
        return None


class Be:
    def __init__(self):
        self.texts = []

    def plan(self, text, current):
        self.texts.append(text)
        return parse_plan(json.dumps({"mode": "add", "watch": [{"label": "falls", "question": "Is the person falling?"}]}), text, current)


def test_name_scope_rewrites_whole_words_and_refuses_a_person_not_in_view():
    hits = [{"name": "Al", "label": "P3"}]
    assert L.name_scope("watch Al for falls; al's cup too", hits) == "watch P3 for falls; al's cup too"
    assert L.name_scope("the alarm rang", hits) == "the alarm rang"
    with pytest.raises(PlanError, match="Mom is not in view right now"):
        L.name_scope("watch Mom", [{"name": "Mom", "label": None}])


def test_the_loop_plans_a_named_rule_on_the_live_label():
    ev, be = [], Be()
    wl = L.WatchLoop(be, Clock(), Buf(), ev.append, L.WatchCfg())
    live = {"Mom": "P1"}
    wl.named = lambda text: [{"name": n, "label": lb} for n, lb in live.items() if n.lower() in text.lower()]
    wl._instruct("watch Mom for falls", 0.0)
    assert be.texts == ["watch P1 for falls"]
    live["Mom"] = None
    wl._instruct("tell me if Mom falls", 0.0)
    assert ev[-1]["type"] == "plan_error" and ev[-1]["error"] == "Mom is not in view right now" and len(be.texts) == 1


# ------------------------------------------------------------------------------------------------ the page
def test_the_page_has_name_controls_and_a_forget_confirm():
    html = (ROOT / "src/secondlook/watch/static/dash.html").read_text(encoding="utf-8")
    js = (ROOT / "src/secondlook/watch/static/dash.js").read_text(encoding="utf-8")
    for ident in ("name-note", "pv-names", "pv-names-list", "pv-name-confirm", "pv-name-yes", "pv-name-no"):
        assert f'id="{ident}"' in html, ident
    assert "encrypted face data and can be forgotten at any time" in html
    assert '"/api/faces/alias"' in js and '"/api/faces/forget_name"' in js and "prompt(" not in js
    assert html.index('id="set-pop"') < html.index('id="voice"') < html.index('id="face-set"') < html.index('id="pv-names"')


def test_alias_route_requires_consent_and_lists_it(served):
    _system, c, faces, _mem = served
    faces.process((1, crop(3), 0.0))
    faces.bind(1, "P1")
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom"}).status_code == 400
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": {"by": "x", "date": "2026-12-02"}}).status_code == 400
    r = c.post("/api/faces/alias", json={"ref": "P1", "name": "Mom", "consent": {"by": "guardian", "date": "2026-12-02"}})
    assert r.status_code == 200 and r.json()["consent"] == {"by": "guardian", "date": "2026-12-02"}
    extra = c.app.state.live.state_extra()["faces"]
    assert extra["people_named"] == [{"name": "Mom", "label": "P1", "consent": {"by": "guardian", "date": "2026-12-02"}}]
    assert c.post("/api/faces/alias", json={"ref": "P1", "name": None}).status_code == 200      # clearing needs no consent
    assert c.app.state.live.state_extra()["faces"]["people_named"] == []
