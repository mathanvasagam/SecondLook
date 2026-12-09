"""T222: no event-loop stall on a camera switch (the session release runs in a worker thread); the Parler warm-up runs at the lowest
priority on one thread; the container's CPU count and load are logged."""
import asyncio
import importlib.util
import os
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from test_live_server import KEY, make_system

from secondlook.watch import live_server as L
from secondlook.watch import loop as LP
from secondlook.watch import parler_server as PS
from secondlook.watch.loop import FrameBuffer, WatchLoop

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"


class Clock:
    def now(self):
        return 0.0


def slow_loop(delay_s: float, released: list, gate: threading.Event | None = None) -> WatchLoop:
    def release(session, owner):
        if gate is not None:
            gate.wait(5.0)
        time.sleep(delay_s)
        released.append((session, threading.current_thread().name))

    loop = WatchLoop(None, Clock(), FrameBuffer(), lambda e: None)
    sessions = SimpleNamespace(release=release)
    loop.confirm = SimpleNamespace(backend=SimpleNamespace(session="s-old", owner=object(), stack=SimpleNamespace(sessions=sessions)))
    return loop


class FakeWs:
    async def send_json(self, *_a, **_k):
        pass


def wait_until(pred, secs: float = 5.0) -> bool:
    deadline = time.monotonic() + secs
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(pred())


def test_add_camera_returns_at_once_with_a_slow_release():
    released: list = []
    system = make_system()
    system.loop = slow_loop(0.6, released)
    live = L.Live(system, KEY, None)
    first, second = L.Conn(FakeWs(), "cam"), L.Conn(FakeWs(), "cam")
    first.device, second.device = "a", "b"

    async def go() -> list[float]:
        out = []
        t0 = time.perf_counter()
        await live.add_camera(first)      # no active camera: it becomes active and the loop is reset
        out.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        await live.add_camera(second)
        out.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        live.activate(second.id, explicit=True)      # a switch: the loop is reset again
        out.append(time.perf_counter() - t0)
        return out

    took = asyncio.run(go())
    assert max(took) < 0.02, took
    assert system.loop.confirm.backend.session != "s-old"      # the new camera already has its own session
    assert wait_until(lambda: len(released) >= 1)
    assert released[0][0] == "s-old" and released[0][1] == "session-release"      # released later, in a worker thread


def test_releases_run_one_at_a_time_and_an_error_is_not_raised(capsys):
    running, peak, done = [0], [0], []

    def work(i):
        def fn():
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            running[0] -= 1
            done.append(i)
            if i == 0:
                raise RuntimeError("boom")
        return fn

    threads = [LP._release_in_background(work(i)) for i in range(3)]
    for t in threads:
        t.join(5)
    assert sorted(done) == [0, 1, 2] and peak[0] == 1
    assert "session release: RuntimeError: boom" in capsys.readouterr().out


def test_the_loop_state_is_cleared_before_the_release_finishes():
    gate = threading.Event()
    released: list = []
    loop = slow_loop(0.0, released, gate)
    loop.hist["x"] = [(1.0, 2, 1)]
    loop.reset()
    assert not loop.hist and not released      # cleared; the release is waiting
    gate.set()
    assert wait_until(lambda: released)


def test_the_parler_warm_up_is_the_lowest_priority_on_one_compile_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(PS.os, "nice", lambda n: calls.append(n) or n)
    monkeypatch.setenv("LV_PARLER_NICE", "10")
    for k in ("TORCHINDUCTOR_COMPILE_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "2")
    PS.lower_priority(lambda *a, **k: None)
    assert calls == [PS.WARM_NICE] == [19]
    assert (os.environ["TORCHINDUCTOR_COMPILE_THREADS"], os.environ["OMP_NUM_THREADS"]) == ("1", "1")
    calls.clear()
    monkeypatch.setenv("LV_PARLER_NICE", "0")
    PS.lower_priority(lambda *a, **k: None)
    assert calls == [0]      # unset or 0: nothing changes


@pytest.fixture(scope="module")
def ML():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("modal_live_t222", SCRIPTS / "modal_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cpu_line_names_the_cpus_the_quota_and_the_load(ML, tmp_path):
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text("800000 100000\n")
    assert ML.cgroup_cpus(str(cpu_max)) == 8.0
    cpu_max.write_text("max 100000\n")
    assert ML.cgroup_cpus(str(cpu_max)) is None and ML.cgroup_cpus(str(tmp_path / "none")) is None
    line = ML.cpu_line(loadavg=lambda: (1.5, 1.0, 0.5), cpus=lambda: 8, quota=lambda: 8.0)
    assert line == "[lv-live] cpu: 8 cpus visible, cgroup quota 8.0, load average 1.50/1.00/0.50"


def test_the_process_cpu_line_reads_proc(ML):
    rows = ML.process_cpu()
    assert rows and any(r["pid"] == os.getpid() for r in rows)
    assert all({"pid", "name", "cpu_s", "nice", "threads"} <= set(r) for r in rows)
    assert [r["cpu_s"] for r in rows] == sorted((r["cpu_s"] for r in rows), reverse=True)
    line = ML.process_cpu_line(rows=[{"pid": 7, "name": "parler", "cpu_s": 12.5, "nice": 19, "threads": 9}])
    assert "parler[7] 12.5 s nice 19 threads 9" in line


def test_the_reporter_prints_the_cpu_line_every_period(ML):
    lines = []
    waits = SimpleNamespace(summary=dict, line=lambda: "waits")
    r = ML.WaitsReporter(waits, lambda m, **k: lines.append(m), period_s=0.02)
    r.start()
    assert wait_until(lambda: sum(m.startswith("[lv-live] cpu:") for m in lines) >= 2)
    r.stop()
