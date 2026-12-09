"""T223: the event-loop lag diagnosis (the busy threads in the watchdog report, garbage-collection pauses), the work moved off the event
loop (the loop reset of a camera switch, the JSON of history and memory routes), and the audit findings closed here."""
import asyncio
import gc
import json
import os
import pathlib
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_live_server import KEY, frame_bytes, make_system
from test_server_t214 import hello, wait_for

from secondlook.watch import live_server as L
from secondlook.watch import web

linux_only = pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs /proc/self/task (Linux)")


# ------------------------------------------------------------------------------------------------ 3: the watchdog report
@linux_only
def test_thread_cpu_reads_the_cpu_time_of_every_thread():
    stop = threading.Event()
    ready = threading.Event()

    def burn_cpu():
        ready.set()
        while not stop.is_set():
            sum(range(2000))

    th = threading.Thread(target=burn_cpu, name="burner", daemon=True)
    th.start()
    ready.wait(2.0)
    before = L.thread_cpu()
    time.sleep(0.3)
    after = L.thread_cpu()
    stop.set()
    hz = os.sysconf("SC_CLK_TCK")
    used_ms = (after[th.native_id][0] - before[th.native_id][0]) * 1000 / hz
    assert used_ms >= 100, used_ms      # it ran for most of the 300 ms
    assert threading.get_native_id() in after and before[th.native_id][1]      # the main thread is listed; each has its kernel name


def test_the_watchdog_names_the_busiest_threads_and_their_stacks():
    out = []
    stop = threading.Event()
    started = threading.Event()

    def spin_in_python():
        started.set()
        stop.wait(10.0)

    spinner = threading.Thread(target=spin_in_python, name="spinner", daemon=True)
    spinner.start()
    started.wait(2.0)
    other = threading.Thread(target=stop.wait, args=(10.0,), name="other", daemon=True)
    other.start()
    # readings as /proc would give them: while the loop was blocked the spinner used 600 ms of CPU, another thread 50 ms, a native one 20 ms
    # (CPU clock ticks of 10 ms), the watchdog's own thread a lot (it must not be listed; it is not the suspect), a quiet thread nothing
    first = {spinner.native_id: (100, "spinner"), other.native_id: (10, "other"), 424242: (5, "cuda-evt"), 1: (7, "quiet")}
    later = {spinner.native_id: (160, "spinner"), other.native_id: (15, "other"), 424242: (7, "cuda-evt"), 1: (7, "quiet")}
    blocked = []

    def blocker(s):
        blocked.append(1)      # from here on /proc shows `later`
        time.sleep(s)

    async def scenario():
        wd = L.LoopWatchdog(asyncio.get_running_loop(), threading.get_ident(), period_s=0.02, stall_s=0.1, sample_every_s=0.05,
                            log=lambda m, **k: out.append(m), cpu=lambda: later if blocked else first)
        wd.start()
        first[wd.thread.native_id], later[wd.thread.native_id] = (1, "loop-watchdog"), (9000, "loop-watchdog")
        await asyncio.sleep(0.15)
        blocker(0.4)
        for _ in range(100):
            if out:
                break
            await asyncio.sleep(0.05)
        wd.stop()
        return wd

    try:
        wd = asyncio.run(scenario())
    finally:
        stop.set()
    assert wd.stalls >= 1 and out, (wd.stalls, wd.thread.is_alive())
    rep = out[0]
    lines = [line for line in rep.splitlines() if line.startswith("  - ")]
    assert "busiest threads" in rep and "blocker" in rep      # the loop thread's own stack is there too
    assert lines[0].startswith("  - spinner") and "600 ms CPU" in lines[0] and "spin_in_python" in rep      # the Python thread, with its stack
    assert lines[1].startswith("  - other") and "50 ms CPU" in lines[1]
    assert lines[2].startswith("  - cuda-evt") and "20 ms CPU" in lines[2] and "native thread" in rep      # no Python frame: named by the kernel
    assert len(lines) == 3 and "quiet" not in rep      # three at most; a thread under 10 ms is not listed


def test_the_watchdog_says_when_no_thread_used_cpu():
    readings = iter([{1: (100, "a"), 2: (50, "b")}] * 50)      # the same ticks at every look: nobody ran
    out = []

    def blocker(s):
        time.sleep(s)

    async def scenario():
        wd = L.LoopWatchdog(asyncio.get_running_loop(), threading.get_ident(), period_s=0.02, stall_s=0.1, sample_every_s=0.05,
                            log=lambda m, **k: out.append(m), cpu=lambda: next(readings)).start()
        await asyncio.sleep(0.15)
        blocker(0.4)
        await asyncio.sleep(0.1)
        wd.stop()
    asyncio.run(scenario())
    assert len(out) == 1 and "not scheduled" in out[0] and "busiest threads" not in out[0]


def test_the_report_marks_a_loop_thread_that_is_idle_in_select():
    async def scenario():
        wd = L.LoopWatchdog(asyncio.get_running_loop(), threading.get_ident(), log=lambda m, **k: None, cpu=dict)
        # the report is made in a worker thread, as in production, while the loop thread waits in its selector for that thread
        await asyncio.get_running_loop().run_in_executor(None, int)      # the executor's thread exists now (starting it is not idle time)
        return await asyncio.get_running_loop().run_in_executor(None, wd.report, 0.4)
    rep = asyncio.run(scenario())
    assert "event loop blocked 400 ms" in rep and "idle (select)" in rep


def test_gc_pauses_are_timed_logged_and_reported():
    t = [0.0]
    out = []
    pauses = L.GcPauses(log_s=0.05, log=lambda m, **k: out.append(m), clock=lambda: t[0])
    pauses.callback("start", {"generation": 2})
    t[0] = 0.43
    pauses.callback("stop", {"generation": 2, "collected": 1234})
    pauses.callback("start", {"generation": 0})
    t[0] = 0.431
    pauses.callback("stop", {"generation": 0, "collected": 3})
    assert len(out) == 1 and "generation 2 took 430 ms" in out[0] and "collected 1234" in out[0]      # the short one is not printed
    assert pauses.recent(2.0) == [(0.43, 2, pytest.approx(0.43), 1234)]      # nor listed (under 10 ms)


def test_gc_pauses_install_on_the_real_collector_and_uninstall():
    pauses = L.GcPauses(log=lambda *a, **k: None).install()
    try:
        gc.collect()
        assert pauses.pauses and pauses.pauses[-1][1] == 2
    finally:
        pauses.uninstall()
    assert pauses.callback not in gc.callbacks


def test_freeze_gc_collects_then_freezes(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append("collect") or 0)
    monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
    L.freeze_gc()
    assert calls == ["collect", "freeze"]


def test_the_server_gives_the_watchdog_the_gc_pauses():
    system = make_system()
    app = L.create_live_app(system, KEY)
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}):
        live = c.app.state.live
        try:
            assert live.watchdog is not None and live.watchdog.gc_pauses is live.gc_pauses and live.gc_pauses.installed
        finally:
            live.watchdog.stop()
            live.gc_pauses.uninstall()


# ------------------------------------------------------------------------------------------------ 3: off the event loop
def test_a_camera_switch_does_not_wait_for_the_loop_reset():
    gate = threading.Event()
    started = []
    system = make_system()

    def slow_reset():
        started.append(threading.current_thread().name)
        gate.wait(5.0)
    system.loop.reset = slow_reset
    live = L.Live(system, KEY, None)
    a, b = L.Conn(SimpleNamespace(), "cam"), L.Conn(SimpleNamespace(), "cam")
    live.cams = {a.id: a, b.id: b}
    t0 = time.perf_counter()
    live.activate(a.id)
    took = time.perf_counter() - t0
    try:
        assert took < 0.05, took      # the reset blocks for seconds; the switch returns at once
        assert live.active == a.id and live.resetting == 1
        assert wait_for(lambda: started == ["loop-reset"])
        live.activate(b.id, explicit=True)      # another switch meanwhile: its reset waits for the first (one at a time)
        time.sleep(0.1)
        assert started == ["loop-reset"] and live.resetting == 2
    finally:
        gate.set()
    assert wait_for(lambda: live.resetting == 0 and len(started) == 2)


def test_a_failed_loop_reset_is_reported_and_does_not_stay_marked(capsys):
    system = make_system()

    def bad():
        raise RuntimeError("boom")
    system.loop.reset = bad
    live = L.Live(system, KEY, None)
    conn = L.Conn(SimpleNamespace(), "cam")
    live.cams = {conn.id: conn}
    live.activate(conn.id)
    assert wait_for(lambda: live.resetting == 0)
    assert "loop reset: RuntimeError: boom" in capsys.readouterr().out


def test_frames_of_the_new_camera_are_dropped_while_the_loop_resets():
    gate = threading.Event()
    system = make_system()
    system.loop.reset = lambda: gate.wait(5.0)
    with TestClient(L.create_live_app(system, KEY)) as c, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as ws:
        hello(ws, "laptop")
        try:
            ws.send_bytes(frame_bytes(0, 100.0))
            ws.send_bytes(frame_bytes(1, 200.0))
            time.sleep(0.3)
            assert system.ingest.src.received == 0      # the reset is still running: nothing reaches the buffer
        finally:
            gate.set()
        assert wait_for(lambda: c.app.state.live.resetting == 0)
        ws.send_bytes(frame_bytes(2, 300.0))
        assert wait_for(lambda: system.ingest.src.received == 1)


def test_history_and_memory_routes_encode_their_json_off_the_event_loop(monkeypatch):
    big = {"sessions": [{"id": f"s{i}", "stats": list(range(50))} for i in range(200)]}
    history = SimpleNamespace(sessions=lambda: big, session=lambda sid: big, alert=lambda aid: big, summary=lambda days: big)
    memory = SimpleNamespace(query=lambda **k: big, people=list, stats=lambda: big)
    app = FastAPI()
    web.add_history_routes(app, history)
    web.add_person_memory_routes(app, memory)
    where = {}

    @app.get("/loop-thread")
    async def loop_thread() -> dict:
        where["loop"] = threading.get_ident()
        return {}

    real = web.json.dumps
    seen = []
    monkeypatch.setattr(web.json, "dumps", lambda *a, **k: seen.append(threading.get_ident()) or real(*a, **k))
    with TestClient(app) as c:
        c.get("/loop-thread")
        seen.clear()      # the response of that route was encoded on the loop; the history and memory routes are what is checked
        paths = ["/api/history/sessions", "/api/history/sessions/x", "/api/history/alerts/x", "/api/history/summary", "/api/memory/query",
                 "/api/memory/people", "/api/memory/stats"]
        for p in paths:
            r = c.get(p)
            assert r.status_code == 200 and r.headers["content-type"].startswith("application/json"), p
            assert json.loads(r.content) == ({"people": []} if p.endswith("people") else big), p
    assert len(seen) >= len(paths) and where["loop"] not in seen      # no encoding on the thread of the event loop


def test_the_deployed_app_freezes_the_collector_after_start_up():
    src = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_live.py").read_text()
    start = src.index("def web(self):")
    web_fn = src[start:src.index("def close(self)", start)]
    assert web_fn.index("start_captions(") < web_fn.index("freeze_gc()") < web_fn.index("return app")
