from secondlook.clock import StrictlyIncreasing, now_ms


def test_now_ms_monotonic_int():
    a = now_ms()
    b = now_ms()
    assert isinstance(a, int) and b >= a


def test_strictly_increasing_bumps_duplicates_and_regressions():
    s = StrictlyIncreasing()
    assert [s(t) for t in (10, 10, 10, 9, 20, 15)] == [10, 11, 12, 13, 20, 21]
