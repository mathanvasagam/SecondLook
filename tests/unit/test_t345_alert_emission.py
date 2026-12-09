"""T345: alert emission — events from confirmed sightings, names kept, sync with zero rules.

Ported defect tests from logs/audit_verify/{F05,F18,F20,F31} plus T345 unit coverage.
"""
from __future__ import annotations

import os
import types

import pytest
from test_attrib_bac import attrib_loop
from test_attrib_bac import of as bac_of
from test_attrib_bac import run as bac_run
from test_watch import FakeClock, Stub, js
from test_watch_confirm import DistinctBuf
from test_watch_focus import PLANS, ColorEmbedder, JBuf, MemTracks, Rec, Tracks, person, return_clip

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch import held as H
from secondlook.watch import history as HI
from secondlook.watch import speech as S
from secondlook.watch.loop import EVENT_GAP_S, WatchCfg, WatchLoop
from secondlook.watch.reid import MemoryService

DRINK = ("drinking", "Is someone drinking?")
OPEN = ("door opening", "Is someone opening a door?")
CLOSE = ("door closing", "Is someone closing a door?")
Q_OPEN = C.yes_no_question("Opening a door")
Q_CLOSE = C.yes_no_question("Closing a door")
DOOR = "tell me when the door opens"
PLANS_F18 = {**PLANS, DOOR: js("add", [("door opening", "Is the door opening?")])}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("LV_", "SECONDLOOK_")):
            monkeypatch.delenv(k, raising=False)


class SyncConfirm:
    """Synchronous ConfirmService stand-in: answers are released by the test."""

    def __init__(self):
        self.pairs, self.min_p = C.load_pairs(), C.MIN_P
        self.jobs, self.ready = [], []

    def submit(self, token, key, jpegs, times, questions, end=None):
        self.jobs.append({"token": token, "questions": list(questions), "end": end})

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def outstanding(self):
        return 0

    def answer(self, token, p):
        self.ready.append((token, {"p_yes": [p]}, None))


class ClearBuf(DistinctBuf):
    def clear(self):
        pass


def _wloop(held=None, gap=EVENT_GAP_S):
    clock = FakeClock()
    cur = {"p": 0.1}
    st = Stub(clock, {"w": js("replace", [DRINK])}, yes=lambda q, k: cur["p"])
    ev: list = []
    sc = SyncConfirm()
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1), confirm=sc, confirm_scope="all",
                     policy="while", event_gap_s=gap, held=held or H.Held())
    loop.submit("w")
    loop._apply_pending()

    def win(end, p):
        cur["p"] = p
        clock.t = loop.t0 + end
        loop._window(end)

    return loop, sc, ev, win


def _of(ev, kind):
    return [e for e in ev if e["type"] == kind]


def _chain():
    loop, sc, ev, win = _wloop()
    win(4, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    t = 4
    while t < 136:
        win(t + 2, 0.1)
        win(t + 4, 0.9)
        t += 4
    win(138, 0.1)
    win(140, 0.1)
    win(142, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.2)
    loop.poll_confirms()
    win(144, 0.1)
    win(146, 0.1)
    win(148, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    return loop, sc, ev


# ------------------------------------------------------------------ F05 C7, C8, C9, C10
def test_c7_event_update_from_an_unconfirmed_and_vetoed_yes_defect():
    _loop, _sc, ev = _chain()
    assert [e["t"] for e in _of(ev, "vetoed")] == [142]
    assert not _of(ev, "event_update")


def test_c8_later_confirmed_alert_suppressed_by_unconfirmed_chain_defect():
    loop, _sc, ev = _chain()
    al = [e["t"] for e in _of(ev, "alert")]
    assert loop.confirm_stats["confirmed"] == 2 and loop.confirm_stats["vetoed"] == 1
    assert al == [4, 148]


def test_c9_consolidate_ghost_event_defect():
    _loop, _sc, ev = _chain()
    pts = [{"kind": "alert" if e["type"] == "alert" else "update", "rule": e["label"], "person": None, "t": e["t"],
            "p": e.get("p_yes"), "wall": f"{e['t']:08.2f}", "id": f"a{i}" if e["type"] == "alert" else None}
           for i, e in enumerate(ev) if e["type"] in ("alert", "event_update")]
    evs = HI.consolidate(pts, gap_s=EVENT_GAP_S, max_event_s=120)
    assert not [e for e in evs if e["n_alerts"] == 0]


def test_c10_c15_event_seen_never_matches_named_key_defect():
    loop, _sc, ev, _win = _wloop(held=H.Held(c15_event_by_person=True))

    def alert(t):
        w = {"end": t, "frames": [], "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
        loop._emit_alert({"t": t, "label": "drinking", "p_yes": 0.9, "people": ["P1"]},
                         {"sentence": None, "t_window_end": t, "_win": w})

    alert(10.0)
    grew = [loop._event_seen("drinking", t, 0.9) for t in (12.0, 14.0, 16.0)]
    alert(18.0)
    assert next(iter(loop._events)) == "drinking [P1]"
    assert all(grew) and len(_of(ev, "alert")) == 1


# ------------------------------------------------------------------ F20 1 (_decision)
def _run_decide(answers):
    clock = FakeClock()
    text = "which: w left right"
    plans = {text: js("replace", [OPEN, CLOSE], {"when": "door opening", "question": "Which?", "options": ["left", "right"]})}
    st = Stub(clock, plans, yes=lambda q, k: 0.9 if "opening" in q else 0.05)
    ev: list = []
    stub = C.StubConfirmer(answers)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(), confirm=C.ConfirmService(stub))
    loop.submit(text)
    loop.run(until_s=6.5)
    loop.finish_confirms(5.0)
    ins = next(e for e in ev if e["type"] == "instruction")
    assert ins["decide"] is not None and ins["decide"]["when"] == ["door opening"]
    return ev


def test_c1_decision_not_emitted_for_vetoed_alert():
    ev = _run_decide({Q_OPEN: 0.1, Q_CLOSE: 0.93})
    kinds = [(e["type"], e.get("label")) for e in ev]
    assert ("vetoed", "door opening") in kinds and ("alert", "door opening") not in kinds
    assert [e for e in ev if e["type"] == "decision"] == []


def test_c1_decision_precedes_confirmation():
    ev = _run_decide({Q_OPEN: 0.93, Q_CLOSE: 0.1})
    types_ = [e["type"] for e in ev]
    assert "alert" in types_ and "decision" in types_
    assert types_.index("alert") < types_.index("decision")


# ------------------------------------------------------------------ F18 3b, 3c, 3d, 4a, 4b & F31 B9
def _bac_loop(rules, answers, select=(7, 9), frames=None, plans=PLANS_F18):
    clk = FakeClock()
    fr = frames or [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)]
    tr = Tracks(clk, fr)
    be = C.StubConfirmer(default=0.9)
    be.attrib_answers, be.attrib_default, be.attrib_fail, be.attrib_fail_n = answers, 0.5, None, None
    st = Stub(clk, plans, yes=lambda q, k: 0.9)
    ev: list = []
    sp = F.SessionPeople(tr)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=C.ConfirmService(be), attrib="bac",
                     attrib_thr=0.5, policy="once", attrib_on_error="open")
    for i in select:
        sp.select_id(i, check=False)
    for r in rules:
        loop.submit(r)
    return be, ev, loop, sp


def _scene_alert():
    _be, ev, loop, _sp = _bac_loop(["tell me when someone opens the door"], {"P1": 0.2, "P2": 0.9})
    loop.run(until_s=10.0)
    loop.finish_confirms(5.0)
    al = _of(ev, "alert")
    assert al and al[0]["people"] == ["P2"]
    return al[0]


def test_c3_defect_history_row_drops_the_attributed_person(tmp_path):
    a = _scene_alert()
    hs = HI.HistoryStore(tmp_path / "h")
    hs.session_id = "s1"
    row = hs._alert_fields(dict(a))

    # T301 who_label path through _emit_alert
    loop, _sc, ev, _win = _wloop()
    w = {"end": 3.0, "frames": [], "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
    loop._emit_alert({"t": 3.0, "label": "door", "p_yes": 0.9, "who_label": "P2", "who_box": [1, 2, 3, 4]},
                     {"sentence": None, "t_window_end": 3.0, "_win": w})
    a2 = _of(ev, "alert")[0]
    hs2 = HI.HistoryStore(tmp_path / "h2")
    hs2.session_id = "s2"
    row2 = hs2._alert_fields(dict(a2))
    assert (row[6], row2[6]) == ("P2", "P2")


def test_c3_defect_spoken_sentence_names_nobody():
    a = _scene_alert()
    assert "P2" in S.alert_text(a), S.alert_text(a)


def test_c3_defect_t300_events_merge_two_people():
    pts = [{"kind": "alert", "rule": "door", "person": None, "people": ["P1"], "t": 1.0, "p": 0.9, "wall": "w", "id": "a1"},
           {"kind": "alert", "rule": "door", "person": None, "people": ["P2"], "t": 2.0, "p": 0.9, "wall": "w", "id": "a2"}]
    evs = HI.consolidate(pts, gap_s=6.0, max_event_s=60.0)
    assert len(evs) == 2


def test_c4_defect_zero_rules_no_sync_and_a_lost_selection_goes_unnoticed():
    fr = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150))] if k < 8 else [person(9, (200, 40, 260, 150))]) for k in range(80)]
    _be, ev, loop, sp = _bac_loop([], {}, select=(7,), frames=fr)
    calls = []
    orig = sp.sync
    sp.sync = lambda: calls.append(1) or orig()
    loop.run(until_s=15.0)
    loop.finish_confirms(5.0)
    assert calls and _of(ev, "person_lost")


def test_r5_defect_zero_rules_memory_never_suggests_p1_back():
    clk = FakeClock()
    tr = MemTracks(clk, return_clip(t_end=140.0))
    st = Rec(clk, PLANS, yes=lambda q, k: 0.9)
    ev: list = []
    sp = F.SessionPeople(tr, lost_s=3.0)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp)
    clk.t = 100.0
    sp.select_id(1, check=False)
    svc = MemoryService(sp, tr, ColorEmbedder(), ev.append, t0=lambda: loop.t0)
    for k in range(160):
        clk.at(100.5 + k * 0.25, svc.step)
    loop.run(until_s=38.0)
    types_ = [e["type"] for e in ev]
    assert "person_suggested" in types_, (sorted(set(types_)), sp.lost)


def test_B_scene_alert_names_who_did_it():
    _be, ev, loop = attrib_loop({"P1": 0.2, "P2": 0.9}, rules=(None,))
    bac_run(loop)
    al = bac_of(ev, "alert")
    assert al and al[0]["people"] == ["P2"] and al[0]["person"] == "P2"
    assert "P2" in S.alert_text(al[0]), S.alert_text(al[0])


# ------------------------------------------------------------------ additional T345 unit coverage
def test_multi_person_bac_leaves_person_unset():
    _be, ev, loop = attrib_loop({"P1": 0.9, "P2": 0.8}, rules=(None,))
    bac_run(loop)
    al = bac_of(ev, "alert")
    assert al and al[0]["people"] == ["P1", "P2"]
    assert "person" not in al[0]


def test_c15_confirmed_sighting_extends_named_event():
    loop, sc, ev, win = _wloop(held=H.Held(c15_event_by_person=True))
    loop.attrib = "bac"
    loop.focus = types.SimpleNamespace(attrib_tracks=lambda t0, end: ({"P1": []}, (640, 360)), active=lambda: {"P1": 7},
                                       sync=list)
    loop.confirm.backend = types.SimpleNamespace(attrib=lambda *a, **k: {"p_yes": {"P1": 0.9}, "attrib_s": 0.01})
    win(4.0, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    for t in (5.0, 6.0, 7.0):
        win(t, 0.1)
    win(8.0, 0.9)
    sc.answer(sc.jobs[-1]["token"], 0.95)
    loop.poll_confirms()
    assert len(_of(ev, "alert")) == 1
    ups = _of(ev, "event_update")
    assert len(ups) == 1 and ups[0]["person"] == "P1" and ups[0]["t_end"] == 8.0
