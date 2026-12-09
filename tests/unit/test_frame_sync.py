"""LV_FRAME_SYNC: a continuous window starts right after a new frame is stored (loop._wait_fresh_frame)."""
from __future__ import annotations

import threading
import time

from secondlook.watch import loop as L


class Buf:
    def __init__(self):
        self.t = 1.0

    def last_time(self):
        return self.t


def make():
    wl = L.WatchLoop.__new__(L.WatchLoop)
    wl.buf = Buf()
    wl.stop_flag = threading.Event()
    return wl


def test_returns_soon_after_a_new_frame():
    wl = make()
    threading.Timer(0.02, lambda: setattr(wl.buf, "t", 2.0)).start()
    t0 = time.monotonic()
    wl._wait_fresh_frame()
    took = time.monotonic() - t0
    assert 0.015 <= took < 0.06


def test_gives_up_after_the_cap_without_frames():
    wl = make()
    t0 = time.monotonic()
    wl._wait_fresh_frame()
    assert L.FRAME_SYNC_MAX_S - 0.005 <= time.monotonic() - t0 < L.FRAME_SYNC_MAX_S + 0.05


def test_no_times_no_wait():
    wl = make()
    wl.buf = object()
    t0 = time.monotonic()
    wl._wait_fresh_frame()
    assert time.monotonic() - t0 < 0.01
