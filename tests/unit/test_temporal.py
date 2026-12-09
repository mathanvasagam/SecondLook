"""Time conditions of a watch rule (watch/temporal.py)."""
from __future__ import annotations

import pytest

from secondlook.watch import temporal as T


@pytest.mark.parametrize("text,hold,absent,kind,hours,rest", [
    ("tell me if someone fell and stayed on the floor for more than 15 seconds", 15, 0, "", [],
     "tell me if someone fell and stayed on the floor"),
    ("alert me when the stove is on and unattended for 5 min", 300, 0, "", [], "alert me when the stove is on and unattended"),
    ("tell me if no one is in the room for 2 hours", 0, 7200, "person", [], "tell me if no one is in the room"),
    ("alert me if there is no motion for 30 minutes", 0, 1800, "motion", [], "alert me if there is no motion"),
    ("watch the front door between 11 PM and 6 AM", 0, 0, "", [(23 * 60, 6 * 60)], "watch the front door"),
    ("tell me when someone opens the door from 22:00 to 06:30", 0, 0, "", [(22 * 60, 6 * 60 + 30)],
     "tell me when someone opens the door"),
    ("tell me when someone enters the kitchen at night", 0, 0, "", [T.NIGHT], "tell me when someone enters the kitchen"),
    ("tell me if someone is lying down for over a minute after 10 pm", 60, 0, "", [(22 * 60, T.DAY_MIN)],
     "tell me if someone is lying down"),
    ("tell me when someone drinks water", 0, 0, "", [], "tell me when someone drinks water"),
])
def test_parse_temporal(text, hold, absent, kind, hours, rest):
    t = T.parse_temporal(text)
    assert t.hold_s == hold
    assert t.absent_s == absent
    assert t.absent_kind == kind
    assert t.hours == hours
    assert t.text == rest


def test_bare_number_range_is_not_hours():
    t = T.parse_temporal("tell me when between 2 and 3 people are in the room")
    assert t.hours == [] and "between 2 and 3" in t.text


def test_in_hours_wraps_midnight():
    h = [(23 * 60, 6 * 60)]
    assert T.in_hours(h, 23 * 60 + 30) and T.in_hours(h, 2 * 60) and not T.in_hours(h, 12 * 60)
    assert T.in_hours([], 5) and T.in_hours(None, 5)
    assert T.in_hours([(9 * 60, 17 * 60)], 9 * 60) and not T.in_hours([(9 * 60, 17 * 60)], 17 * 60)


def test_local_minutes_uses_js_offset():
    # 00:00 UTC is 05:30 in India (getTimezoneOffset() = -330)
    assert T.local_minutes(86400 * 10, -330) == pytest.approx(330)
    assert T.local_minutes(86400 * 10, 300) == pytest.approx(T.DAY_MIN - 300)


def test_held_for_tolerates_one_miss():
    assert T.held_for([]) == 0 and T.held_for([(4, True), (6, False)]) == 0
    assert T.held_for([(4, True), (6, True), (8, False), (10, True)]) == 8      # run from 2 (one STEP_S before the end 4)
    assert T.held_for([(4, True), (6, False), (8, False), (10, True)]) == 2      # two misses end the older run
    assert T.held_for([(2, False), (4, True), (6, True)]) == 4


def test_hold_convention_is_tick_run_seconds():
    """One hold convention: a run of yes windows lasts as `tick.run_seconds` counts it (each window counts for STEP_S)."""
    from secondlook.watch import tick as TK
    for ends in ([4.0], [4.0, 6.0, 8.0], [3.0, 3.5, 4.0, 4.5]):
        assert T.held_for([(e, True) for e in ends]) == pytest.approx(TK.run_seconds(ends))


@pytest.mark.parametrize("text,hours", [
    ("tell me when someone opens the door from 9 to 5:30", [(9 * 60, 17 * 60 + 30)]),
    ("tell me when someone opens the door from 9 am to 5", [(9 * 60, 17 * 60)]),
    ("watch the door between 11 and 2:30", [(11 * 60, 14 * 60 + 30)]),
    ("watch the door from 10 pm to 6", [(22 * 60, 6 * 60)]),          # still overnight: 18:00 would end before 22:00
    ("watch the door from 22:00 to 06:00", [(22 * 60, 6 * 60)]),
    ("watch the door from 9:00 to 5:30", [(9 * 60, 5 * 60 + 30)]),     # both sides on the 24-hour clock: as written
    ("watch the door from 9 pm to 5 am", [(21 * 60, 5 * 60)]),
])
def test_an_end_without_am_pm_reads_as_the_later_time(text, hours):
    assert T.parse_temporal(text).hours == hours


def test_absence_followed_by_another_condition_is_a_hold():
    t = T.parse_temporal("tell me if no one is in the room and the light is on for 10 minutes")
    assert t.hold_s == 600 and t.absent_s == 0
    t = T.parse_temporal("tell me if nobody is home while the oven is on for 5 minutes")
    assert t.hold_s == 300 and t.absent_s == 0
    assert T.parse_temporal("tell me if no one is in the room for 2 hours").absent_s == 7200


def test_still_clock_and_box_moved():
    assert not T.box_moved([0, 0, 100, 200], [3, 2, 103, 202])           # jitter
    assert T.box_moved([0, 0, 100, 200], [40, 0, 140, 200])              # walked
    assert T.box_moved([0, 0, 100, 200], [0, 120, 200, 200])             # lay down (same corner, other shape)
    c = T.StillClock()
    assert c.update(0.0, {"P1": [0, 0, 100, 200]}) == {"P1": 0.0}
    assert c.update(30.0, {"P1": [2, 1, 102, 201]}) == {"P1": 30.0}
    for k in range(1, 30):                                               # slow drift adds up against the box the still period began with
        got = c.update(30.0 + k, {"P1": [2 + 2 * k, 1, 102 + 2 * k, 201]})
    assert got["P1"] < 30.0
    assert c.update(100.0, {}) == {} and c.ref == {}                     # out of view is not still


def test_absence_clock():
    a = T.AbsenceClock(need_first=True)
    assert a.absent_for(0) is None
    a.seen(5)
    assert a.absent_for(65) == 60
    b = T.AbsenceClock()
    assert b.absent_for(10) == 0 and b.absent_for(70) == 60


def test_absence_joined_to_another_condition_is_a_hold():
    t = T.parse_temporal("tell me if the stove is on and nobody is near it for more than 5 minutes")
    assert t.hold_s == 300 and t.absent_s == 0 and t.text == "tell me if the stove is on and nobody is near it"
