"""T344: loop pending confirms (F05 C6/C11/C12), scoped direction confirm (F20 2a-2c), MemoryService reset (F03 C5b),
posture pair (F31 B9), and per-window drop-reason stats."""
from __future__ import annotations

import dataclasses
import types

import pytest
from test_attrib_periodic import pc_loop, tick
from test_watch import FakeClock, Stub, WatchCfg, js
from test_watch_confirm import CLOSE, DRINK, OPEN, DistinctBuf

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch import ground as G
from secondlook.watch import held as H
from secondlook.watch import reid as R
from secondlook.watch.loop import WatchLoop
from secondlook.watch.plan import WatchItem


class SyncConfirm:
    """Synchronous ConfirmService stand-in for deterministic window-path tests."""

    def __init__(self):
        self.pairs, self.min_p = C.load_pairs(), C.MIN_P
        self.jobs, self.ready = [], []
        self.calls = 0
        self.skipped_superseded = 0

    def submit(self, token, key, jpegs, times, questions, end=None):
        self.jobs.append({"token": token, "questions": list(questions), "end": end})

    def poll(self, wait_s=0.0):
        out, self.ready = self.ready, []
        return out

    def outstanding(self):
        return 0

    def queue_summary(self):
        return {"n": 0, "p50": 0.0, "max": 0.0}

    def answer(self, token, p):
        self.ready.append((token, {"p_yes": [p]}, None))


class ClearBuf(DistinctBuf):
    def clear(self):
        pass


def _wloop(held=None, gap=6.0):
    clock = FakeClock()
    cur = {"p": 0.1}
    st = Stub(clock, {"w": js("replace", [DRINK])}, yes=lambda q, k: cur["p"])
    ev: list = []
    sc = SyncConfirm()
    loop = WatchLoop(
        st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1),
        confirm=sc, confirm_scope="all", policy="while", event_gap_s=gap, held=held or H.Held(),
    )
    loop.submit("w")
    loop._apply_pending()

    def win(end, p):
        cur["p"] = p
        clock.t = loop.t0 + end
        loop._window(end)

    return loop, sc, ev, win


def _of(ev, kind):
    return [e for e in ev if e["type"] == kind]


def _last_token(sc):
    return sc.jobs[-1]["token"]


# ------------------------------------------------------------------ F05 C6: frozen pusher.until
def test_c6_frozen_pusher_until_is_skipped():
    be, ev, loop, clk = pc_loop({"P1": 0.9}, thr=0.8)
    loop.cfg = dataclasses.replace(loop.cfg, stale_s=2.0)
    loop.confirm.pusher = types.SimpleNamespace(until=4.0)
    for _ in range(3):
        tick(loop, clk, 2.0)
    ends = [c["t_end"] for c in be.attrib_calls]
    assert len(ends) == 1
    assert len(set(ends)) == len(ends)
    assert len(_of(ev, "person_check")) == 1
    assert loop.drop_stats["unmoved_end"] == 2
    assert loop.pc_stats["unmoved_end"] == 2


# ------------------------------------------------------------------ F05 C11: ghost alerts after remove_rule / drop_scope / reset
def test_c11_gates_return_none_for_missing_rule():
    loop, _sc, _ev, _win = _wloop()
    loop.attrib, loop.focus = "bac", types.SimpleNamespace()
    assert loop._attrib_gate("no such rule", 4.0) is None
    loop.ground_cfg = G.GroundCfg(label=True, gate=True)
    loop.be.ground = lambda *a, **k: []
    assert loop.ground_cfg.on and loop._ground("no such rule", 4.0) is None


def test_c11_remove_rule_drops_pending_confirm():
    loop, sc, ev, win = _wloop()
    win(4, 0.9)
    tok = _last_token(sc)
    assert loop.remove_rule("drinking")
    assert tok not in loop.pending
    sc.answer(tok, 0.95)
    loop.poll_confirms()
    assert not _of(ev, "alert")
    assert loop.drop_stats["removed_rule"] >= 1


def test_c11_drop_scope_drops_pending_confirm():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [("drinking (P1)", "Is P1 drinking?")])}, yes=lambda q, k: 0.9)
    ev: list = []
    sc = SyncConfirm()
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), ev.append, WatchCfg(need_yes=1),
                     confirm=sc, confirm_scope="all", policy="while")
    loop.items = [WatchItem("drinking (P1)", "Is P1 drinking?", scope="P1")]
    loop.t0 = clock.now()
    clock.t = loop.t0 + 4.0
    loop._window(4.0)
    tok = _last_token(sc)
    assert tok in loop.pending
    loop.drop_scope("P1")
    assert tok not in loop.pending
    sc.answer(tok, 0.95)
    loop.poll_confirms()
    assert not _of(ev, "alert")
    assert loop.drop_stats["removed_rule"] >= 1


def test_c11_reset_drops_pending_confirm_and_counts_stale_session():
    loop, sc, ev, win = _wloop()
    win(4, 0.9)
    tok = _last_token(sc)
    loop.reset()
    assert tok not in loop.pending
    sc.answer(tok, 0.95)
    loop.poll_confirms()
    assert not _of(ev, "alert")
    assert loop.drop_stats["stale_session"] >= 1


# ------------------------------------------------------------------ F05 C12: superseded passing confirm
def test_c12_superseded_passing_confirm_still_emits():
    loop, sc, ev, win = _wloop()
    win(4, 0.9)
    t1 = _last_token(sc)
    win(6, 0.9)
    t2 = _last_token(sc)
    assert t2 != t1 and [e["t"] for e in _of(ev, "confirm_superseded")] == [4]
    assert loop._token_live(t1) and loop._token_live(t2)
    sc.answer(t1, 0.95)
    sc.answer(t2, 0.30)
    loop.poll_confirms()
    assert [e["t"] for e in _of(ev, "alert")] == [4]
    assert [e["t"] for e in _of(ev, "vetoed")] == [6]


def test_c12_newer_answer_cleans_up_unanswered_older_superseded():
    loop, sc, ev, win = _wloop()
    win(4, 0.9)
    t1 = _last_token(sc)
    win(6, 0.9)
    t2 = _last_token(sc)
    sc.answer(t2, 0.95)
    loop.poll_confirms()
    assert t1 not in loop.pending and not loop.pending
    assert [e["t"] for e in _of(ev, "alert")] == [6]


# ------------------------------------------------------------------ F20 2a-2c & F31 B9: scoped direction confirm & posture pair
def test_f20_2a_find_opposite_respects_scope():
    p1 = WatchItem("door opening (P1)", F.scoped_question("P1", OPEN[1]), scope="P1", scene_q=OPEN[1])
    p2 = WatchItem("door closing (P2)", F.scoped_question("P2", CLOSE[1]), scope="P2", scene_q=CLOSE[1])
    assert C.find_opposite(p1.label, [p1, p2], C.load_pairs()) is None


def test_f20_2b_person_scoped_rule_skips_direction_confirm():
    clock = FakeClock()
    st = Stub(clock, {})
    stub = C.StubConfirmer({})
    svc = C.ConfirmService(stub)
    try:
        loop = WatchLoop(st, clock, DistinctBuf(clock.now()), lambda e: None, WatchCfg(), confirm=svc)
        p1 = WatchItem("door opening (P1)", F.scoped_question("P1", OPEN[1]), scope="P1", scene_q=OPEN[1])
        p1c = WatchItem("door closing (P1)", F.scoped_question("P1", CLOSE[1]), scope="P1", scene_q=CLOSE[1])
        loop.items = [p1, p1c]
        loop.t0 = clock.now()
        held = loop._hold([b"f"], [(p1, 0.9)], 4.0, {})
        assert held == set()
        assert not loop.pending
        assert not stub.calls
    finally:
        svc.stop()


@pytest.mark.parametrize("label, question, side", [
    ("standing up", "Is someone standing up?", "f"),
    ("sitting down", "Is someone sitting down?", "b"),
    ("standing up", "Is someone standing up from the chair?", "f"),
    ("someone standing up", "Is someone standing up?", "f"),
    ("someone sitting down", "Is someone sitting down?", "b"),
])
def test_f20_2c_and_f31_b9_posture_phrases_match_pairs(label, question, side):
    m = C.match_item(label, question, C.load_pairs())
    assert m == (14, side)


def test_f20_2c_forward_posture_side_matches_with_body():
    pairs = C.load_pairs()
    p = pairs[14]
    assert C._side_matches(C._words("body standing up Is someone standing up with their body?"), p["f"], p["b"], p["objects"])
    assert C._side_matches(C._words("body sitting Is someone sitting their body down?"), p["b"], p["f"], p["objects"])


# ------------------------------------------------------------------ F03 C5b loop half: WatchLoop.reset resets MemoryService
def test_f03_c5b_reset_resets_memory_service():
    class _Runner:
        def latest(self):
            return {"t": 0.0, "persons": [], "frame": None}

    class _Emb:
        def embed(self, crops):
            raise AssertionError("not called")

    import contextlib
    ppl = types.SimpleNamespace(_lock=contextlib.nullcontext(), suggestion="P1", lost=set(), active=dict)
    svc = R.MemoryService(ppl, _Runner(), _Emb(), emit=lambda e: None, n=1)
    svc._done.update({1, 2, 3})
    svc._first[1] = 0.0
    svc._seen[1] = 1
    svc.rejected[2] = "P1"
    svc.pending = {"track_id": 1}

    clock = FakeClock()
    st = Stub(clock, {})
    loop = WatchLoop(st, clock, ClearBuf(clock.now()), lambda e: None, WatchCfg())
    loop.memory = svc
    loop.reset()

    assert not svc._done
    assert not svc._first
    assert not svc._seen
    assert not svc.rejected
    assert svc.pending is None
    assert ppl.suggestion is None


# ------------------------------------------------------------------ Requirement 10: drop_stats exposed in state() & confirm_summary()
def test_drop_stats_exposed_in_state_and_confirm_summary():
    loop, _sc, _ev, win = _wloop()
    win(4, 0.9)
    loop.remove_rule("drinking")
    win(4, 0.9)
    loop.reset()
    st = loop.state()
    cs = loop.confirm_summary(10.0)
    assert st["drop_stats"] == loop.drop_stats
    assert cs["drop_stats"] == loop.drop_stats
    assert set(loop.drop_stats) == {"removed_rule", "stale_session", "unmoved_end"}
