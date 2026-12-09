"""T61: person tracks in the watch loop, with a stub tracker (no model)."""
import time

import numpy as np
from test_watch import DOOR, FakeClock, Stub, js

from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg, WatchLoop
from secondlook.watch.track import TrackRunner

PLANS = {"watch the door": js("replace", [DOOR])}
PERSON = [{"id": 3, "box": [1.0, 2.0, 30.0, 60.0], "conf": 0.8}]


class FixedTracks:
    """Stands in for a TrackRunner inside the loop (same two methods the loop uses)."""

    def persons(self):
        return list(PERSON)

    def latest(self):
        return {"t": 1.0, "w": 64, "h": 48, "persons": list(PERSON)}


class SlowTracks(FixedTracks):
    """A real TrackRunner whose tracker takes 2 s per frame."""

    def __init__(self):
        buf = FrameBuffer()
        buf.add(0.0, b"x")
        self.runner = TrackRunner(_SlowTracker(), buf, RealClock(), rate=100.0, decode=lambda b: np.zeros((48, 64, 3)))
        self.runner.start()

    def persons(self):
        return self.runner.persons()


class _SlowTracker:
    def __init__(self):
        self.calls = 0

    def update(self, t, frame):
        self.calls += 1
        time.sleep(2.0)
        return list(PERSON)


class Buf:
    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"


def run_loop(tracks):
    clock = FakeClock()
    st = Stub(clock, PLANS, yes=lambda q, k: 0.9 if 3 <= k <= 6 else 0.1)
    ev: list = []
    loop = WatchLoop(st, clock, Buf(), ev.append, WatchCfg(), tracks=tracks)
    loop.submit("watch the door")
    loop.run(until_s=14.0)
    return loop, ev


def times_and_text(ev):
    return [(e["type"], e.get("t"), e.get("label"), e.get("chosen")) for e in ev if e["type"] in ("alert", "decision")]


def test_same_alerts_with_and_without_tracks():
    _, ev_off = run_loop(None)
    _, ev_on = run_loop(FixedTracks())
    assert times_and_text(ev_off),"the stub must produce at least one alert"
    assert times_and_text(ev_off) == times_and_text(ev_on)
    assert ev_off == ev_on                       # events are untouched by --track


def test_persons_only_with_track():
    off, _ = run_loop(None)
    on, _ = run_loop(FixedTracks())
    assert off.windows and all("persons" not in w for w in off.windows)
    assert "tracks" not in off.state()
    assert on.windows and all(w["persons"] == PERSON for w in on.windows)
    assert on.state()["tracks"]["persons"] == PERSON


def test_slow_tracker_does_not_delay_windows():
    off, _ = run_loop(None)
    tracks = SlowTracks()
    try:
        t0 = time.monotonic()
        on, _ = run_loop(tracks)
        wall = time.monotonic() - t0
    finally:
        tracks.runner.stop_flag.set()
    assert wall < 1.5                             # one tracker call lasts 2 s; the loop never waits for it
    assert [w["seconds"] for w in on.windows] == [w["seconds"] for w in off.windows]
    assert [w["end"] for w in on.windows] == [w["end"] for w in off.windows]


def test_runner_keeps_latest_and_ids():
    buf = FrameBuffer()
    got = []

    class T:
        def update(self, t, frame):
            got.append(t)
            return [{"id": int(t) + 1, "box": [0, 0, 1, 1], "conf": 0.5}]

    r = TrackRunner(T(), buf, RealClock(), rate=200.0, decode=lambda b: np.zeros((4, 8, 3)))
    r.start()
    try:
        for k in range(3):
            buf.add(float(k), b"x")
            deadline = time.monotonic() + 2
            while len(got) <= k and time.monotonic() < deadline:
                time.sleep(0.005)
    finally:
        r.stop()
    assert got == [0.0, 1.0, 2.0]                 # each new frame once, never the same frame twice
    assert r.ids == {1, 2, 3}
    lat = r.latest()
    assert (lat["w"], lat["h"]) == (8, 4) and lat["persons"][0]["id"] == 3
    assert not r.thread.is_alive()
