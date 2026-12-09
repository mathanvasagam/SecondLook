"""T154: the pure helpers of the long-session memory check in scripts/modal_vjlm_confirm.py (no Modal, no GPU)."""
import pytest


@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm
    return modal_vjlm_confirm


def rows_of(alloc, dev):
    return [{"session": i + 1, "allocated_gib": a, "reserved_gib": a, "device_gib": d, "seconds": 1.0}
            for i, (a, d) in enumerate(zip(alloc, dev, strict=True))]


def test_chunks_cover_all_sessions_once(mv):
    assert mv.selftest_chunks(60, 8) == [(0, 8), (8, 8), (16, 8), (24, 8), (32, 8), (40, 8), (48, 8), (56, 4)]
    assert mv.selftest_chunks(16, 8) == [(0, 8), (8, 8)]
    assert mv.selftest_chunks(5, 8) == [(0, 5)]
    assert mv.selftest_chunks(0, 8) == []
    for n, c in ((60, 8), (7, 3), (30, 30), (31, 1)):
        ch = mv.selftest_chunks(n, c)
        assert sum(k for _, k in ch) == n and all(0 < k <= c for _, k in ch)
        assert [s for s, _ in ch] == [sum(k for _, k in ch[:j]) for j in range(len(ch))]
    with pytest.raises(ValueError):
        mv.selftest_chunks(10, 0)


def test_people_are_four_tracks_spread_across_the_frame(mv):
    p = mv.selftest_people(4)
    assert sorted(p) == ["P1", "P2", "P3", "P4"]
    boxes = [p[k][0][1:] for k in sorted(p)]
    for (x0, y0, x1, y1) in boxes:
        assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 360
    assert all(boxes[j][2] <= boxes[j + 1][0] for j in range(3))          # no overlap, left to right
    assert len(p["P1"]) == 48 and p["P1"][4][0] == 1.0


def test_flat_memory_is_ok(mv):
    v = mv.selftest_verdict(rows_of([5.0, 5.1, 5.0], [21.0, 21.2, 21.3]), ["a", "a", "a"])
    assert v["ok"] and v["same_container"] and v["device_growth_gib"] == pytest.approx(0.3)
    assert (v["device_first_gib"], v["device_last_gib"], v["device_max_gib"]) == (21.0, 21.3, 21.3)


def test_growth_on_either_counter_fails(mv):
    assert not mv.selftest_verdict(rows_of([5.0, 5.6], [21.0, 21.0]), ["a"])["ok"]         # torch allocated grew
    assert not mv.selftest_verdict(rows_of([5.0, 5.0], [21.0, 21.6]), ["a"])["ok"]         # device grew
    assert mv.selftest_verdict(rows_of([5.0, 5.5], [21.0, 21.5]), ["a"])["ok"]              # exactly at the limit
    assert mv.selftest_verdict(rows_of([5.0, 4.0], [21.0, 20.0]), ["a"])["ok"]              # shrinking is fine


def test_container_id_mismatch_fails(mv):
    v = mv.selftest_verdict(rows_of([5.0, 5.0], [21.0, 21.0]), ["h1:1", "h2:7"])
    assert not v["ok"] and not v["same_container"] and v["container_ids"] == ["h1:1", "h2:7"]


def test_raised_call_missing_device_reading_or_no_sessions_fails(mv):
    ok_rows = rows_of([5.0, 5.0], [21.0, 21.0])
    assert not mv.selftest_verdict(ok_rows, ["a"], ["call start=8 n=8: TimeoutError"])["ok"]
    assert not mv.selftest_verdict(rows_of([5.0, 5.0], [None, None]), ["a"])["ok"]
    assert not mv.selftest_verdict([], [])["ok"]


def test_container_id_is_stable_within_a_process(mv):
    assert mv.container_id() == mv.container_id() and ":" in mv.container_id()
