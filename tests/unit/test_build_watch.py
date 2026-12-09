"""T155: build.build_watch (the construction moved out of scripts/run_watch.py), resolve_opts, FanoutHub."""
import time

import numpy as np
import pytest

import run_watch
from secondlook.types import Frame
from secondlook.watch import build as B
from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg
from secondlook.watch.plan import Plan, WatchItem


class GenSource:
    """start/read/stop like the real sources: a frame every 50 ms."""

    def __init__(self) -> None:
        self.n = 0
        self.started = self.stopped = False

    def start(self) -> None:
        self.started = True

    def read(self, timeout_s: float = 1.0):
        time.sleep(0.05)
        self.n += 1
        return Frame(self.n - 1, int(time.monotonic() * 1000), np.full((36, 64, 3), self.n % 256, np.uint8))

    def stop(self) -> None:
        self.stopped = True


class Backend:
    def plan(self, instruction, current):
        return Plan(mode="add", watch=[WatchItem(instruction, f"Is this happening: {instruction}?")])

    def score_yes(self, frames, question):
        return 0.1, 0.9

    def score_options(self, frames, question, options):
        return [1.0 / (len(options) + 1)] * (len(options) + 1)

    def score_tags(self, frames, question, tokens):
        return [1.0 / len(tokens)] * len(tokens)

    def describe(self, frames, label=None):
        return "x"


def opts(*argv: str):
    ap = run_watch.make_parser()
    a = ap.parse_args(list(argv))
    B.resolve_opts(a, ap.error)
    return a


def test_run_watch_keeps_its_names():
    assert run_watch.person_defaults is B.person_defaults and run_watch.attrib_not_served is B.attrib_not_served
    assert run_watch.OLD_PERSON == B.OLD_PERSON and run_watch.NEW_PERSON == B.NEW_PERSON


def test_resolve_opts_defaults_and_errors(capsys):
    a = opts()
    assert (a.attrib, a.person_check, a.focus_sam, a.memory) == ("outline", "alert", "off", "off")
    assert a.ws_confirm is False and a.per_person is False and a.person_given["attrib"] is None
    a = opts("--track", "--confirm", "stub-ws")
    assert (a.attrib, a.person_check, a.attrib_thr) == ("bac", "periodic", 0.8) and a.per_person and a.ws_confirm
    for bad in (["--focus-id", "1"], ["--focus-id", "x", "--track"], ["--memory", "on"], ["--person-check", "periodic"],
                ["--focus-box", "1,2,3,4"], ["--focus-sam", "on"]):
        with pytest.raises(SystemExit):
            opts(*bad)


def test_fanout_hub_calls_subscribers_and_survives_a_failing_one():
    hub = B.FanoutHub(None)
    got: list[dict] = []
    hub.subscribe(lambda ev: 1 / 0)
    hub.subscribe(got.append)
    hub({"type": "x", "t": 1.0})
    assert got == [{"type": "x", "t": 1.0}] and hub.recent() == got
    hub.unsubscribe(got.append)
    hub({"type": "y", "t": 2.0})
    assert len(got) == 1 and len(hub.recent()) == 2


def test_build_start_frames_and_stop():
    src = GenSource()
    w = B.build_watch(opts(), src, Backend(), hub=B.FanoutHub(None), watch_cfg=WatchCfg(first_end_s=0.5))
    assert w.loop is not None and w.confirm is None and w.people is None and w.runner is None and w.memory is None
    assert w.buffer is not None and w.hub is not None and w.ingest.src is src
    assert w.loop.cfg.first_end_s == 0.5 and w.loop.cfg.need_yes == WatchCfg().need_yes
    w.start(run_loop=True)
    try:
        assert src.started
        for _ in range(100):
            if w.buffer.latest() is not None:
                break
            time.sleep(0.05)
        assert w.buffer.latest() is not None
        w.loop.submit("watch the door")
        for _ in range(100):
            if w.loop.items:
                break
            time.sleep(0.05)
        assert [i.label for i in w.loop.items] == ["watch the door"]
    finally:
        w.stop()
    assert src.stopped and w.stop_event.is_set() and not w.run_thread.is_alive()


def test_need_yes_is_one_with_a_confirm_service_and_the_flag_wins():
    w = B.build_watch(opts("--confirm", "stub", "--no-confirm-keep-warm"), GenSource(), Backend())
    assert w.confirm is not None and w.loop.cfg.need_yes == 1 and w.loop.confirm is w.confirm
    w.close_confirm(0.1)
    w2 = B.build_watch(opts("--need-yes", "3"), GenSource(), Backend())
    assert w2.loop.cfg.need_yes == 3


def test_backend_factory_runs_after_the_confirm_service_exists():
    order: list[str] = []

    def factory():
        order.append("backend")
        return Backend()

    real = B.Watch.make_confirm

    def spy(self):
        order.append("confirm")
        real(self)
    B.Watch.make_confirm = spy
    try:
        w = B.build_watch(opts("--confirm", "stub", "--no-confirm-keep-warm"), GenSource(), factory)
    finally:
        B.Watch.make_confirm = real
    assert order == ["confirm", "backend"]
    w.close_confirm(0.1)


def test_a_failed_build_stops_what_was_built_and_raises():
    src = GenSource()
    def factory():
        raise RuntimeError("llama-server did not start")

    with pytest.raises(RuntimeError, match="did not start"):
        B.build_watch(opts(), src, factory, clock=RealClock(), buffer=FrameBuffer())
    assert src.stopped


def test_default_hub_is_a_fanout_hub_that_closes_with_the_system():
    w = B.build_watch(opts(), GenSource(), Backend())
    assert isinstance(w.hub, B.FanoutHub) and w.own_hub
    w.stop(drain_s=0.1)
