"""T109: periodic per-person BAC-4B checks (`person_check="periodic"`), driven tick by tick with a fake clock and stubs."""
from __future__ import annotations

import itertools
import threading

from test_attrib_bac import of
from test_watch import FakeClock, Stub
from test_watch_focus import PLANS, JBuf, Tracks, person

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch.loop import WatchCfg, WatchLoop


class LiveBuf(JBuf):
    def __init__(self, clk):
        super().__init__()
        self.clk = clk

    def last_time(self):
        return self.clk.now()


class Gated(C.StubConfirmer):
    """attrib() blocks on `gate` when set, so a request can be kept in flight."""
    gate: threading.Event | None = None

    def attrib(self, *a, **kw):
        if self.gate is not None:
            self.gate.wait(5)
        return super().attrib(*a, **kw)


def pc_loop(answers=None, rules=("P1",), qwen_yes=0.9, thr=0.5, rearm_s=4.0, every_s=2.0, mode="periodic", shadow=True,
            texts=None):
    clk = FakeClock()
    fr = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(200)]
    tr = Tracks(clk, fr)
    be = Gated(default=0.9)
    be.attrib_answers, be.attrib_default = answers or {}, 0.0
    st = Stub(clk, PLANS, yes=lambda q, k: qwen_yes)
    ev: list = []
    sp = F.SessionPeople(tr)
    loop = WatchLoop(st, clk, LiveBuf(clk), ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=C.ConfirmService(be), attrib="bac",
                     attrib_thr=thr, person_check=mode, person_check_s=every_s, rearm_s=rearm_s,
                     person_shadow=shadow)
    for i in (7, 9):
        sp.select_id(i, check=False)
    for r in texts or [f"{r}: tell me when someone opens the door" if r else "tell me when someone opens the door" for r in rules]:
        loop.submit(r)
    clk.t = 100.0 + 5.0
    loop._apply_pending()
    sp.sync()
    return be, ev, loop, clk


def tick(loop, clk, dt=0.0):
    clk.t += dt
    loop.person_check_tick()
    for f in list(loop._pc_inflight.values()):
        f.result(5)


def test_cadence_is_person_check_s_and_every_event_has_its_fields():
    be, ev, loop, clk = pc_loop({"P1": 0.2})
    for _ in range(10):
        tick(loop, clk, 0.5)
    pcs = of(ev, "person_check")
    assert len(pcs) == len(be.attrib_calls) == 3          # ticks at 0, 2, 4 s of 5 s
    assert [round(b["t"] - a["t"], 1) for a, b in itertools.pairwise(pcs)] == [2.0, 2.0]
    e = pcs[0]
    assert set(e) == {"type", "t", "t_end", "person", "rule", "p_yes", "attrib_s", "box_src"}
    assert e["person"] == "P1" and e["p_yes"] == 0.2 and e["attrib_s"] == 0.01 and e["box_src"] in ("sam", "tracker")
    assert not of(ev, "alert")


def test_one_request_per_person_and_phrase_and_only_for_boxes_in_the_window():
    be, _ev, loop, clk = pc_loop({"P1": 0.2, "P2": 0.2}, rules=("P1", "P2"))
    tick(loop, clk)
    assert sorted(sorted(c["people"]) for c in be.attrib_calls) == [["P1"], ["P2"]]
    assert {c["phrase"] for c in be.attrib_calls} == {"is opening a door"}
    be, _ev, loop, clk = pc_loop({"P1": 0.2, "P2": 0.2}, rules=("P1", "P2"))
    loop.focus.tracks.latest = lambda: {"w": 320, "h": 180}
    loop.focus.attrib_tracks = lambda t0, end, **kw: ({"P1": [[1.0, 0, 0, 5, 5]]}, [320, 180])     # P2: no box
    tick(loop, clk)
    assert [sorted(c["people"]) for c in be.attrib_calls] == [["P1"]]


def test_alert_once_per_event_and_rearm_after_rearm_s_below_thr():
    be, ev, loop, clk = pc_loop({"P1": 0.9}, rearm_s=4.0)
    for _ in range(3):
        tick(loop, clk, 2.0)
    al = of(ev, "alert")
    assert len(al) == 1 and al[0]["source"] == "person_check" and al[0]["person"] == "P1" and al[0]["attrib_p"] == 0.9
    be.attrib_answers["P1"] = 0.1
    for _ in range(2):                    # below for 2 s and 4 s - 2 s: at t_end of the third below-check it is 4 s
        tick(loop, clk, 2.0)
    be.attrib_answers["P1"] = 0.9
    tick(loop, clk, 2.0)
    assert len(of(ev, "alert")) == 1      # only 2 s below: still not re-armed
    be.attrib_answers["P1"] = 0.1
    for _ in range(4):
        tick(loop, clk, 2.0)
    be.attrib_answers["P1"] = 0.9
    tick(loop, clk, 2.0)
    assert len(of(ev, "alert")) == 2


def test_threshold_is_inclusive():
    _, ev, loop, clk = pc_loop({"P1": 0.5}, thr=0.5)
    tick(loop, clk)
    assert len(of(ev, "alert")) == 1


def test_a_request_still_out_at_the_next_tick_is_skipped_and_counted():
    be, ev, loop, clk = pc_loop({"P1": 0.9})
    be.gate = threading.Event()
    loop.person_check_tick()
    clk.t += 2.0
    loop.person_check_tick()
    assert len(of(ev, "person_check_skipped")) == 1 and loop.pc_stats["skipped"] == 1
    be.gate.set()
    for f in list(loop._pc_inflight.values()):
        f.result(5)
    assert len(of(ev, "person_check")) == 1 and len(be.attrib_calls) == 1
    tick(loop, clk, 2.0)
    assert len(of(ev, "person_check")) == 2


def test_qwen_and_vjlm_do_not_gate_person_rules():
    # BAC says no: Qwen (0.9) and the confirm (0.9) never produce an alert; their decisions are logged
    _, ev, loop, clk = pc_loop({"P1": 0.1})
    loop.run(until_s=8.0)
    loop.finish_confirms(5.0)
    assert not of(ev, "alert")
    assert of(ev, "shadow_alert")
    # BAC says yes while Qwen says no: the alert comes
    _, ev, loop, clk = pc_loop({"P1": 0.9}, qwen_yes=0.1)
    tick(loop, clk)
    assert len(of(ev, "alert")) == 1 and not of(ev, "shadow_alert")


def test_scene_rules_keep_the_window_path():
    _be, ev, loop, _clk = pc_loop({"P1": 0.2, "P2": 0.9}, rules=(None,))
    loop.run(until_s=10.0)
    loop.finish_confirms(5.0)
    al = of(ev, "alert")
    assert al and all(a["people"] == ["P2"] and "source" not in a for a in al)
    assert not of(ev, "person_check") and not of(ev, "shadow_alert")


def test_alert_mode_is_today_and_makes_no_checks():
    be, ev, loop, clk = pc_loop({"P1": 0.9}, mode="alert")
    tick(loop, clk)
    assert not be.attrib_calls and not of(ev, "person_check")


MIXED = ["tell me when someone opens the door", "P1: also tell me when someone drinks"]


def test_shadow_off_person_only_rules_make_no_qwen_call_and_no_confirm_request():
    be, ev, loop, clk = pc_loop({"P1": 0.9}, shadow=False)
    loop.run(until_s=8.0)
    loop.finish_confirms(5.0)
    assert not loop.be.calls and not be.calls and not of(ev, "shadow_alert") and not loop.windows
    tick(loop, clk)
    assert len(of(ev, "alert")) == 1


def test_shadow_off_mixed_set_sends_only_the_scene_rule_to_qwen():
    _be, ev, loop, _clk = pc_loop({"P1": 0.2, "P2": 0.9}, shadow=False, texts=MIXED)
    assert sorted(w.label for w in loop.items) == ["door", "drinking (P1)"]
    loop.run(until_s=10.0)
    loop.finish_confirms(5.0)
    assert set(loop.be.calls) == {"Is someone opening a door?"}
    assert not of(ev, "shadow_alert")


def test_shadow_on_is_unchanged():
    _be, ev, loop, _clk = pc_loop({"P1": 0.2}, shadow=True, texts=MIXED)
    loop.run(until_s=8.0)
    loop.finish_confirms(5.0)
    assert len(loop.be.calls) == 2 and of(ev, "shadow_alert")


# ------------------------------------------------------------------------------------------ T113: window clamp
def test_t113_check_window_start_is_clamped_to_the_oldest_stored_frame():
    _be, _ev, loop, _clk = pc_loop({"P1": 0.2})
    assert loop._pc_start(5.0) == 1.0                       # no first_t: end - 4 s
    loop.buf.first_t = loop.t0 + 3.5
    assert loop._pc_start(5.0) == 3.5                       # the oldest frame is younger than end - 4 s
    loop.buf.first_t = loop.t0 - 2.0
    assert loop._pc_start(5.0) == 1.0
    assert loop._pc_start(2.0) == 0.0                       # never below 0


def test_t113_check_is_skipped_under_one_second_and_sent_from_one_second():
    be, _ev, loop, clk = pc_loop({"P1": 0.2})
    end = loop._pc_end()
    loop.buf.first_t = loop.t0 + end - 0.5                  # 0.5 s of frames
    tick(loop, clk)
    assert be.attrib_calls == [] and loop.pc_stats["short"] == 1
    loop.buf.first_t = loop.t0 + end - 1.0                  # exactly 1.0 s
    loop._pc_next = None
    tick(loop, clk)
    assert len(be.attrib_calls) == 1 and loop.pc_stats["short"] == 1


# ------------------------------------------------------------------------------------------ T113: run_watch defaults
def rw():
    import run_watch
    return run_watch


NONE = dict.fromkeys(("attrib", "person_check", "attrib_thr", "rearm_s", "person_shadow"))
OLD = {"attrib": "outline", "person_check": "alert", "attrib_thr": 0.5, "rearm_s": 4.0, "person_shadow": "off"}


def test_t113_defaults_apply_only_with_a_selection_and_a_ws_confirmer():
    opts, on = rw().person_defaults(NONE, True, True)
    assert on and opts == {"attrib": "bac", "person_check": "periodic", "attrib_thr": 0.8, "rearm_s": 4.0, "person_shadow": "off"}
    for sel, ws in ((False, True), (True, False)):
        opts, on = rw().person_defaults(NONE, sel, ws)
        assert not on and opts == OLD


def test_t113_explicit_flags_win():
    opts, _ = rw().person_defaults({**NONE, "attrib": "outline", "attrib_thr": 0.6, "rearm_s": 2.0}, True, True)
    assert opts["attrib"] == "outline" and opts["person_check"] == "alert"          # periodic needs bac
    assert opts["attrib_thr"] == 0.6 and opts["rearm_s"] == 2.0
    opts, _ = rw().person_defaults({**NONE, "person_check": "alert", "person_shadow": "on"}, True, True)
    assert opts["attrib"] == "bac" and opts["person_check"] == "alert" and opts["person_shadow"] == "on"


def test_t113_fallback_when_attribution_is_not_served():
    assert rw().attrib_not_served("off")
    assert not any(rw().attrib_not_served(s) for s in ("ready", "loading", None))
    opts, on = rw().person_defaults({**NONE, "attrib_thr": 0.7}, False, False)      # what the fallback applies
    assert not on and opts == {**OLD, "attrib_thr": 0.7}



def test_a_scoped_rule_with_no_person_phrase_is_left_to_the_window_path():
    import dataclasses

    from secondlook.watch.loop import rule_phrase
    be, ev, loop, clk = pc_loop({"P1": 0.9})
    w = loop.items[0]
    assert w.scope == "P1" and rule_phrase(w) and loop._pc_rule(w.label)
    loop.items[0] = dataclasses.replace(w, phrase="the camera pans to the ocean")       # routed to P1, no person subject
    assert rule_phrase(loop.items[0]) == ""
    tick(loop, clk)
    assert not be.attrib_calls and not of(ev, "attrib_fallback") and not loop._pc_rule(w.label)
