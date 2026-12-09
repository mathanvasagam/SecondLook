"""A followed person the tracker splits into a new id moves to the track the stable labels name like them (GPU pair check: the man in
the dark shirt went 9 -> 10 -> 11 while SAM kept him alive, so the binding stayed on a vanished id and no box was selected)."""
from __future__ import annotations

from test_watch import FakeClock
from test_watch_focus import Tracks, person

from secondlook.watch import focus as F

A, B, C = (20, 40, 80, 150), (200, 40, 260, 150), (400, 42, 460, 151)


def setup(names):
    clk = FakeClock()
    frames = [(100.0, [person(2, A), person(9, B)]), (100.25, [person(2, A), person(10, C)])]
    sp = F.SessionPeople(Tracks(clk, frames))
    assert sp.select_id(9, check=False) == "P1"
    assert sp.select_id(2, check=False) == "P2"
    sp.sync()
    clk.t = 100.25
    sp.label_names = lambda: names
    return sp


def test_rebinds_to_the_track_with_the_same_stable_label():
    sp = setup({2: "P2", 10: "P1"})
    assert ("relinked", "P1") in sp.sync()
    assert sp.bound == {"P1": 10, "P2": 2}
    assert sp.relink_via["P1"] == "label"
    assert sp.active() == {"P1": 10, "P2": 2}


def test_no_rebind_without_a_name_or_onto_another_persons_track():
    sp = setup({2: "P1"})                 # the only P1-named track belongs to P2: never taken
    sp.sync()
    assert sp.bound["P1"] == 9
    sp = setup({})
    sp.sync()
    assert sp.bound["P1"] == 9


def test_a_bound_track_still_in_view_is_kept():
    sp = setup({2: "P2", 10: "P1"})
    sp.label_names = lambda: {2: "P1"}
    sp.sync()
    assert sp.bound["P2"] == 2


A2 = (22, 41, 82, 152)      # the same person's second (lasting) track, nearly the same box


def spot(frames2, names, last_t=100.25):
    clk = FakeClock()
    frames = [(100.0, [person(3, A), person(2, A2)]), (last_t, frames2)]
    sp = F.SessionPeople(Tracks(clk, frames))
    assert sp.select_id(3, check=False) == "P1"      # "track this person" took the short-lived duplicate track
    sp.sync()
    clk.t = last_t
    sp.label_names = lambda: names
    return sp


def test_the_duplicate_track_dies_and_the_follow_moves_to_the_lasting_track_where_they_stand():
    """GPU single check (5 Dec 2026): the one person had tracks 3 and 2 for a moment; the selection took 3 (P2), track 2 was named P3,
    then 3 ended: the follow stayed on the gone track, no box was selected and "track this person" added P3 as a second person."""
    sp = spot([person(2, A2)], {2: "P3"})
    assert ("relinked", "P1") in sp.sync()
    assert sp.bound == {"P1": 2} and sp.relink_via["P1"] == "spot"


def test_no_spot_relink_far_away_or_late():
    sp = spot([person(5, B)], {5: "P3"})      # someone else, elsewhere
    sp.sync()
    assert sp.bound["P1"] == 3
    sp = spot([person(2, A2)], {2: "P3"}, last_t=104.0)      # the followed track was last seen 4 s ago: not a duplicate's end
    sp.sync()
    assert sp.bound["P1"] == 3


def test_no_spot_relink_when_the_clothes_say_it_is_someone_else():
    sp = spot([person(2, A2)], {2: "P3"})
    sp.appearance = lambda label, tid: False
    sp.sync()
    assert sp.bound["P1"] == 3
