"""Multi-camera, commit 2 (docs/MULTICAM_DESIGN.md): several InprocConfirmers on one confirm stack. FakeStack, no GPU, no Modal."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L
from secondlook.watch import confirm as C


class FakeFocus:
    """The FocusKeeper calls InprocConfirmer makes: a sink, people keyed (session, person), start / stop / active."""

    def __init__(self) -> None:
        self.sink = None
        self.people: dict = {}
        self.starts = self.stops = 0

    def start(self, session, person, t, box, size=None) -> dict:
        self.starts += 1
        self.people[(session, person)] = t
        return {"ok": True, "pending": True}

    def stop(self, session, person) -> dict:
        self.stops += 1
        return {"ok": self.people.pop((session, person), None) is not None}

    def active(self) -> list:
        return list(self.people)


def _stack(cameras=2):
    return L.FakeStack(C.ModelGate(C.GateWaits()), max_sessions=C.session_limit(cameras))


def _frames(t0=0.0, n=8, step=0.1):
    return [(t0 + k * step, bytes([k])) for k in range(n)]


def test_session_limit_is_n_plus_two_never_below_the_default():
    assert C.session_limit() == C.session_limit(1) == C.session_limit(2) == C.MAX_SESSIONS == 4
    assert C.session_limit(3) == 5 and C.session_limit(4) == 6
    s = _stack(4)
    assert s.rings.max_sessions == 6 and s.sessions.max_sessions == 6
    d = L.FakeStack(C.ModelGate())
    assert d.rings.max_sessions == 4 and d.sessions.max_sessions == C.MAX_SESSIONS      # defaults unchanged


def test_two_confirmers_get_distinct_sessions_and_rings():
    s = _stack()
    a, b = C.InprocConfirmer(s), C.InprocConfirmer(s, attach_focus=False)
    try:
        assert a.session != b.session
        a.push(_frames(0.0), announce=(0.0, 0.7))
        b.push(_frames(5.0, n=4), announce=(5.0, 5.3))
        assert s.rings.span(a.session) == pytest.approx((0.0, 0.7))
        assert s.rings.span(b.session) == pytest.approx((5.0, 5.3))
        assert set(s.sessions.live()) == {a.session, b.session}
    finally:
        a.close()
        b.close()


def test_closing_one_leaves_the_others_rings_and_people_alone():
    s = _stack()
    s.focus = FakeFocus()
    a, b = C.InprocConfirmer(s), C.InprocConfirmer(s, attach_focus=False)
    try:
        a.push(_frames(0.0))
        b.push(_frames(5.0))
        s.focus.people[(a.session, "P1")] = 1.0
        s.focus.people[(b.session, "P2")] = 2.0
        s.focus.people[("other", "P3")] = 3.0
        a.close()
        assert s.rings.span(a.session) is None and s.rings.span(b.session) == pytest.approx((5.0, 5.7))
        assert set(s.focus.people) == {(b.session, "P2"), ("other", "P3")}      # only the closed confirmer's own people stopped
        assert s.focus.sink is None and s.sessions.live() == [b.session]
        b.push(_frames(6.0, n=2))
        b.close()
        assert s.rings.span(b.session) is None
        assert set(s.focus.people) == {(b.session, "P2"), ("other", "P3")}      # the unattached one never stops SAM people
        assert s.focus.stops == 1
    finally:
        a.close()
        b.close()


def test_only_the_attached_confirmer_owns_the_sink_and_serves_focus():
    s = _stack()
    s.focus = FakeFocus()
    a = C.InprocConfirmer(s)
    b = C.InprocConfirmer(s, attach_focus=False)
    try:
        assert s.focus.sink == a._sink and a.attach_focus and not b.attach_focus
        with pytest.raises(ValueError, match="no SAM focus"):
            b._call({"op": "focus_start", "person": "P1", "t": 1.0, "box": [0, 0, 2, 2]})
        with pytest.raises(ValueError, match="no SAM focus"):
            b._call({"op": "focus_stop", "person": "P1"})
        assert s.focus.starts == 0 and s.focus.stops == 0
        b.heartbeat()
        assert b.sam_ok is False
        a._call({"op": "focus_start", "person": "P1", "t": 1.0, "box": [0, 0, 2, 2]})
        assert s.focus.active() == [(a.session, "P1")]
        b.close()
        assert s.focus.sink == a._sink and s.focus.active() == [(a.session, "P1")]
    finally:
        a.close()
        b.close()
    assert s.focus.sink is None and s.focus.active() == []


def test_inproc_confirmer_context_passes_attach_focus():
    s = _stack()
    s.focus = FakeFocus()
    with L.inproc_confirmer(s, attach_focus=False):
        b = C.WsConfirmer(None, url="ws://x", token="t")
    with L.inproc_confirmer(s):
        a = C.WsConfirmer(None, url="ws://x", token="t")
    try:
        assert isinstance(b, C.InprocConfirmer) and not b.attach_focus
        assert isinstance(a, C.InprocConfirmer) and a.attach_focus and s.focus.sink == a._sink
    finally:
        a.close()
        b.close()
