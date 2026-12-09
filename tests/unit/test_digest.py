"""Activity digests from hour rollups (watch/digest.py)."""
from __future__ import annotations

from secondlook.watch import digest as D

H = D.HOUR_MS
T0 = 1_800_000_000_000 - (1_800_000_000_000 % H)       # an hour start in UTC


def row(person, verb, obj, s, e, source="caption"):
    return {"person": person, "verb": verb, "object": obj, "text": "", "start_ms": s, "end_ms": e, "source": source}


ALERTS = [{"id": "s-a1", "wall": (T0 + 10 * 60_000) / 1000, "rule": "someone falls", "person": None, "p": 0.9},
          {"id": "s-a2", "wall": (T0 + 3 * H + 60_000) / 1000, "rule": "someone drinks", "person": "P1", "p": 0.8},
          {"id": "s-a3", "wall": (T0 + 3 * H + 120_000) / 1000, "rule": "someone drinks", "person": "P1", "p": 0.8}]
ROWS = [row("P1", "sit", "chair", T0, T0 + 40 * 60_000), row("P1", "drink", "cup", T0 + 3 * H, T0 + 3 * H + 5 * 60_000),
        row(None, "", "", T0, T0 + H, source="scene")]


def fetch_from(alerts, rows, calls):
    def f(lo, hi):
        calls.append(lo)
        return ([a for a in alerts if lo <= a["wall"] * 1000 < hi],
                [r for r in rows if r["start_ms"] < hi and r["end_ms"] > lo])
    return f


def test_rollup_hour_counts_and_people():
    r = D.rollup_hour(T0, ALERTS, ROWS)
    assert r["alerts"] == {"someone falls": 1} and r["first_alert"]["someone falls"]["id"] == "s-a1"
    assert r["people"]["P1"]["active_ms"] == 40 * 60_000 and r["people"]["P1"]["top"] == ["sit chair"]
    assert "unassigned" not in r["people"]          # scene rows are not a person


def test_digest_bullets_and_quiet_period():
    calls = []
    d = D.digest(T0, T0 + 4 * H, now_ms=T0 + 5 * H, fetch=fetch_from(ALERTS, ROWS, calls))
    texts = [b["text"] for b in d["bullets"]]
    assert texts[0].startswith("3 alert(s): someone drinks x2, someone falls x1")
    assert any(t.startswith("P1 seen 00:00-") or "P1 seen" in t for t in texts)
    assert any(t.startswith("No one seen") for t in texts)          # hours 1 and 2 are empty
    assert d["totals"] == {"alerts": 3, "people": ["P1"]}


def test_closed_hours_are_cached_open_hour_is_not():
    cache, calls = D.DigestCache(), []
    f = fetch_from(ALERTS, ROWS, calls)
    now = T0 + H + D.CLOSE_LAG_MS
    D.digest(T0, T0 + 2 * H, now_ms=now, fetch=f, cache=cache)
    D.digest(T0, T0 + 2 * H, now_ms=now, fetch=f, cache=cache)
    assert calls.count(T0) == 1 and calls.count(T0 + H) == 2
    cache.clear()
    assert cache.get(T0) is None


def test_an_hour_just_ended_is_not_closed_yet():
    """R5 M9: an alert or row written a minute after the hour ended still reaches that hour's rollup."""
    cache, calls = D.DigestCache(), []
    late = list(ALERTS)
    D.digest(T0, T0 + H, now_ms=T0 + H + 60_000, fetch=fetch_from(late, ROWS, calls), cache=cache)
    assert cache.get(T0) is None
    late.append({"id": "s-a9", "wall": (T0 + 50 * 60_000) / 1000, "rule": "someone falls", "person": None, "p": 0.9})
    d = D.digest(T0, T0 + H, now_ms=T0 + H + D.CLOSE_LAG_MS, fetch=fetch_from(late, ROWS, calls), cache=cache)
    assert d["totals"]["alerts"] == 2 and cache.get(T0)["alerts"] == {"someone falls": 2}


def test_a_partial_hour_is_not_cached_and_is_marked():
    """R5 M7: an hour whose rows were cut at the page limit is shown as partial and read again next time."""
    cache = D.DigestCache()
    d = D.digest(T0, T0 + H, now_ms=T0 + 5 * H, fetch=lambda lo, hi: ([], ROWS, False), cache=cache)
    assert d["partial"] is True and d["hours"][0]["partial"] is True and cache.get(T0) is None


def test_people_are_kept_apart_by_person_id_and_long_ranges_carry_the_day():
    """R5 L15: P1 of two sessions is two people; a digest over more than a day writes the day with each time."""
    rows = [{**row("P1", "sit", "chair", T0, T0 + 30 * 60_000), "person_id": "P1@s1"},
            {**row("P1", "read", "book", T0 + 26 * H, T0 + 26 * H + 30 * 60_000), "person_id": "P1@s2"}]
    roll = D.rollup_hour(T0, [], rows)
    assert list(roll["people"]) == ["P1@s1"] and roll["people"]["P1@s1"]["label"] == "P1"
    d = D.digest(T0, T0 + 27 * H, now_ms=T0 + 30 * H, fetch=fetch_from([], rows, []))
    seen = [b["text"] for b in d["bullets"] if b["text"].startswith("P1 seen ")]
    assert len(seen) == 2
    assert D.fmt_when(T0, 0, True) in seen[0] or D.fmt_when(T0 + 26 * H, 0, True) in seen[0]
    assert d["totals"]["people"] == ["P1"]


def test_local_hours_follow_the_time_zone():
    # India (+05:30): local hours start at :30 UTC
    hs = D.hours_in(T0, T0 + 2 * H, tz_offset_min=-330)
    assert all((h + 330 * 60_000) % H == 0 for h in hs)
    assert D.fmt_hm(T0, -330) == D.fmt_hm(T0 + 330 * 60_000, 0)


def test_empty_range():
    d = D.digest(T0, T0 + H, now_ms=T0 + 2 * H, fetch=lambda lo, hi: ([], []))
    assert [b["text"] for b in d["bullets"]] == ["No alerts.", "No one was seen in this period."]
