"""Two bugs seen live with two people on camera.

1. Person memory: the friend was P5, another person was followed as P6, and "track the friend again" gave the friend P7. A returning
   person selected before the stable labels had decided on their new track got a fresh number (`PersonLabels.install`'s bind minted
   one and adopted it, which took the track out of the gallery matching for good). `StableLabels.claim` now decides that track at
   selection time against the people who can come back. `same_person_as` no longer names a lost person the gallery rules out.
2. Outlines: with two people followed only one had a SAM outline. A person SAM's server left out of a group restart (or stopped, or
   lost) waited for a fresh `focus_start` that the focus keeper never sent. `SessionPeople._sam_reseed` sends it.
"""
import json
import time
from types import SimpleNamespace

import pytest
from test_live_t203 import LEFT, RIGHT, World
from test_live_t203 import Focus as FocusStub
from test_watch_focus import FakeClock, H, W, person
from test_watch_focus import Sam as SamStub
from test_watch_focus import Tracks as FocusTracks

from secondlook.watch import focus as F
from secondlook.watch import live_server as L
from secondlook.watch import overlay as O

FRIEND, OTHER, STRANGER = 1, 2, 4      # who a crop shows (the stand-in embedder reads it from the pixels)


def _world():
    w = World()
    w.loop.focus = FocusStub()
    w.loop.following = {}
    w.labels.install()
    return w


def _follow(w, tid):
    label = w.loop.focus._bind(tid)
    w.loop.following[label] = {"text": "track this person", "how": "pointing", "since": 0.0}
    return label


def test_friend_followed_then_another_person_then_the_friend_again_gets_the_old_label():
    w = _world()
    w.run(3.0, {1: LEFT}, {1: FRIEND})
    p_friend = _follow(w, 1)
    w.run(3.0, {1: LEFT, 2: RIGHT}, {1: FRIEND, 2: OTHER})
    p_other = _follow(w, 2)
    assert p_friend != p_other
    w.run(5.0, {2: RIGHT}, {2: OTHER})                               # the friend walks out
    w.run(0.5, {2: RIGHT, 7: LEFT}, {2: OTHER, 7: FRIEND})           # and back in under a new tracker id: 2 crops, no decision yet
    assert w.labels.name(7) is None
    assert w.loop.focus._bind(7) == p_friend                         # "track the friend again": the old label, not a new number
    assert w.labels.name(7) == p_friend and w.labels.stable.next_no == 3
    w.run(3.0, {2: RIGHT, 7: LEFT}, {2: OTHER, 7: FRIEND})
    assert w.labels.visible() == {p_friend: 7, p_other: 2}           # and it stays so


def test_friend_unfollowed_still_comes_back_under_the_old_label_within_the_window():
    w = _world()
    w.run(3.0, {1: LEFT, 2: RIGHT}, {1: FRIEND, 2: OTHER})
    _follow(w, 1)
    w.loop.following.clear()                                         # "stop following": the memory stays for the window
    w.loop.focus.bound.clear()
    w.run(20.0, {2: RIGHT}, {2: OTHER})
    w.run(0.25, {2: RIGHT, 9: LEFT}, {2: OTHER, 9: FRIEND})
    assert w.loop.focus._bind(9) == "P1"


def test_a_stranger_selected_at_once_is_not_given_a_lost_persons_label():
    w = _world()
    w.run(3.0, {1: LEFT, 2: RIGHT}, {1: FRIEND, 2: OTHER})
    _follow(w, 1)
    w.run(5.0, {2: RIGHT}, {2: OTHER})
    w.run(0.5, {2: RIGHT, 8: LEFT}, {2: OTHER, 8: STRANGER})
    assert w.loop.focus._bind(8) == "P3"                             # no merge: a new person gets a new number


def test_claim_without_crops_or_eligible_people_says_nothing():
    w = _world()
    w.run(3.0, {1: LEFT}, {1: FRIEND})
    assert w.labels.stable.claim(1) == "P1"                          # already decided: its label
    assert w.labels.stable.claim(99) is None                         # not in view, no crops


def test_same_person_as_skips_a_lost_label_the_gallery_rules_out():
    focus = SimpleNamespace(bound={"P5": -1, "P6": -1}, lost={"P5", "P6"}, last_seen={"P5": 9.0, "P6": 9.0}, last_box={},
                            appearance=lambda lb, tid: lb == "P5")
    tracks = SimpleNamespace(latest=lambda: {"t": 10.0, "persons": []})
    loop = SimpleNamespace(focus=focus, tracks=tracks)
    fn = _closure(L, "same_person_as")
    assert fn(loop, {"id": 7, "box": [0, 0, 10, 10]}) == "P5"        # before: two recent lost labels -> None -> a new number
    focus.appearance = lambda lb, tid: None                          # no gallery evidence: as before
    assert fn(loop, {"id": 7, "box": [0, 0, 10, 10]}) is None


def _closure(mod, name):
    """`same_person_as` is a closure inside `make_app`: compile its source on its own (it only reads `F`, `LOST_SAME_S`)."""
    import inspect
    import textwrap
    src = inspect.getsource(mod)
    start = src.index(f"    def {name}(")
    end = src.index("\n    def ", start + 10)
    ns = {"F": F, "LOST_SAME_S": mod.LOST_SAME_S}
    exec(textwrap.dedent(src[start:end]), ns)  # noqa: S102 - test-only: the function's own source
    return ns[name]


# ---------------------------------------------------------------------------------------------- bug 2: every followed person outlined
A, B = (20, 40, 80, 150), (150, 40, 210, 150)


def _two_followed(monkeypatch):
    monkeypatch.setattr(F, "SAM_RESEED_EVERY_S", 0.0)
    clk = FakeClock()
    clk.t = 101.0
    sam = SamStub()
    frames = [(100.0 + 0.25 * i, [person(1, A), person(2, B)]) for i in range(40)]
    sp = F.SessionPeople(FocusTracks(clk, frames), sam=sam, sam_t0=lambda: 100.0)
    sp.select_id(1)
    sp.select_id(2)
    return clk, sam, sp


def test_a_followed_person_sam_dropped_is_seeded_again(monkeypatch):
    clk, sam, sp = _two_followed(monkeypatch)
    assert [s[0] for s in sam.starts] == ["P1", "P2"]
    clk.t = 103.0
    sam.put("P1", 2.9, A)                                            # SAM gives P1's mask; P2 was left out of the group restart
    sp.sync()
    assert [s[0] for s in sam.starts] == ["P1", "P2", "P2"] and sp.sam_reseeds == 1
    assert sam.starts[-1][2] == list(map(float, B)) and sam.starts[-1][3] == (W, H)
    sam.put("P2", 2.95, B)                                           # now both have masks: nothing more is sent
    sp.sync()
    assert len(sam.starts) == 3


def test_reseed_is_rate_limited_and_skips_people_out_of_view(monkeypatch):
    clk, sam, sp = _two_followed(monkeypatch)
    monkeypatch.setattr(F, "SAM_RESEED_EVERY_S", 3600.0)
    clk.t = 103.0
    sp.sync()
    assert len(sam.starts) == 2                                      # a start was just sent: SAM gets time to answer
    monkeypatch.setattr(F, "SAM_RESEED_EVERY_S", 0.0)
    sp.tracks.frames = [f for f in sp.tracks.frames if f[0] <= 103.0] + [(103.25, [person(1, A)])]
    clk.t = 103.25
    sam.put("P1", 3.2, A)
    sp.sync()
    assert len(sam.starts) == 2                                      # P2 is not in the tracker's frame: no box to seed with


def test_an_old_sam_record_counts_as_no_mask(monkeypatch):
    clk, sam, sp = _two_followed(monkeypatch)
    sam.put("P1", 2.9, A)
    sam.put("P2", 2.9, B)
    sam.latest["P2"]["recv"] = time.monotonic() - 10.0
    clk.t = 103.0
    sp.sync()
    assert [s[0] for s in sam.starts][2:] == ["P2"]


def test_tracks_message_carries_every_followed_persons_outline_within_the_cap():
    t228 = pytest.importorskip("test_overlay_t228")      # the overlay test's fakes (not in every checkout)
    People, Sam, Tracks, ring_poly = t228.People, t228.Sam, t228.Tracks, t228.ring_poly

    persons = [{"id": i, "box": [400.0 * i, 40.0, 400.0 * i + 300.0, 1000.0], "conf": 0.9} for i in range(1, 5)]
    hist = {f"P{i}": [{"t": 10.0 - 100.0 - 0.1, "box": persons[i - 1]["box"], "score": 0.9, "poly": ring_poly(400 * i + 150, 520, r=400)}]
            for i in range(1, 5)}

    class Pub(People):
        def masks(self):
            return {lb: tuple(h) for lb, h in hist.items() if lb in self.bound}

    for n in (2, 4):
        loop = SimpleNamespace(tracks=Tracks(persons), focus=Pub({f"P{i}": i for i in range(1, n + 1)}, Sam(hist)))
        msg = O.OverlayBuilder(loop, SimpleNamespace(annotate=lambda r: r)).tracks_message()
        assert [m["label"] for m in msg["masks"]] == [f"P{i}" for i in range(1, n + 1)]
        assert all(len(m["poly"]) >= O.MIN_POLY_POINTS for m in msg["masks"])
        assert len(json.dumps({"masks": msg["masks"]}, separators=(",", ":"))) <= O.TRACKS_MASK_BYTES
