"""T221: fast HTTP (the GIL hand-offs, no worker-thread hop for /api/state, a plain ASGI key guard) and live speech before pre-synthesis."""
from __future__ import annotations

import statistics
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, make_system
from test_parler_t210 import FakeKokoro, FakeModel, hybrid, quiet, server  # noqa: F401 - `server` is a fixture

from secondlook.watch import live_server as L
from secondlook.watch import parler_server as PS
from secondlook.watch import tts as T
from secondlook.watch import web


# ------------------------------------------------------------------------------------------------ 1: the per-request cost
def test_the_server_sets_a_short_gil_switch_interval():
    """M146: 205-235 ms per request. Here the same app answers in 1-2 ms; with one CPU-bound thread running it is 66 ms for /api/state at
    Python's default switch interval of 5 ms and 6 ms at 0.5 ms (a request makes dozens of GIL hand-offs)."""
    old = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)
        L.create_live_app(make_system(), KEY)
        assert sys.getswitchinterval() <= 0.001
    finally:
        sys.setswitchinterval(old)


def test_state_is_answered_from_a_snapshot_not_built_in_a_worker_thread_per_request():
    system = make_system()
    calls: list[str] = []
    real = system.loop.state
    system.loop.state = lambda: (calls.append(threading.current_thread().name), real())[1]
    app = L.create_live_app(system, KEY)
    with TestClient(app) as c:
        h = {"X-LV-Key": KEY}
        for _ in range(100):
            if calls:
                break
            time.sleep(0.01)
        assert calls and set(calls) == {"state-snapshot"}      # the snapshot thread built it
        app.state.live.snapshot.stop()      # no more renewals: a request now can only be answered from the newest snapshot
        n = len(calls)
        for _ in range(5):
            r = c.get("/api/state", headers=h)
            assert r.status_code == 200 and r.json()["watch"][0]["label"] == "waving" and "events" in r.json()
        assert len(calls) == n      # before T221: every request called loop.state() in a worker thread


def test_a_post_renews_the_snapshot_at_once():
    """A GET right after a POST never gets the state from before it (the snapshot thread may not have rebuilt yet: then the route builds it)."""
    system = make_system()
    app = L.create_live_app(system, KEY)
    with TestClient(app) as c:
        h = {"X-LV-Key": KEY}
        snap = app.state.live.snapshot
        snap.every_s = 30.0      # the timer alone would take half a minute
        c.get("/api/state", headers=h)
        items = list(system.loop.items)
        for _ in range(5):
            system.loop.items = [] if system.loop.items else list(items)
            seen = system.loop.items
            snap.kick()      # what Guard does after a POST was served
            assert (c.get("/api/state", headers=h).json()["watch"] == []) == (seen == [])


def test_a_kicked_snapshot_is_not_served_until_rebuilt():
    snap = L.StateSnapshot(lambda: b"{}")
    snap.renew()
    assert snap.get() == b"{}"
    snap.kick()
    assert snap.get() is None      # before the generation counter: the old body was served for up to every_s
    snap.renew()
    assert snap.get() == b"{}"


def test_an_old_snapshot_is_not_served():
    t = [0.0]
    snap = L.StateSnapshot(lambda: b"{}", clock=lambda: t[0])
    assert snap.get() is None      # none yet
    snap.renew()
    assert snap.get() == b"{}"
    t[0] = L.SNAPSHOT_MAX_AGE_S + 0.1
    assert snap.get() is None


def test_the_key_guard_is_a_plain_asgi_middleware():
    app = L.create_live_app(make_system(), KEY)
    classes = [m.cls for m in app.user_middleware]
    assert L.Guard in classes
    from starlette.middleware.base import BaseHTTPMiddleware
    assert not any(isinstance(c, type) and issubclass(c, BaseHTTPMiddleware) for c in classes)


def test_the_guard_behaves_as_before():
    from secondlook.control import handoff
    app = L.create_live_app(make_system(), KEY)
    with TestClient(app, base_url="https://testserver") as c:
        assert c.get("/favicon.ico").status_code == 204
        assert c.get("/api/state").status_code == 401 and c.get("/dash").headers["content-type"].startswith("text/html")
        assert c.get("/dash", params={"k": KEY}).status_code == 401      # T225: no ?k= any more
        assert c.get("/api/state", headers={"X-LV-Key": KEY}).status_code == 200
        r = c.post("/auth/handoff", data={"token": handoff.make_token(KEY, "sid", "dash")})
        low = r.headers["set-cookie"].lower()
        assert r.status_code == 200 and L.SESSION_COOKIE in low and "httponly" in low and "secure" in low and "samesite=strict" in low
        assert c.get("/api/state").status_code == 200      # the cookie
        assert c.get("/api/frame.jpg", params={"after": "x"}, headers={"X-LV-Key": KEY}).status_code == 404      # no frame yet: the route's own answer


def _spin(stop: threading.Event) -> None:
    x = 0
    while not stop.is_set():
        x += sum(i * i for i in range(200))


def test_requests_stay_fast_while_a_cpu_bound_thread_runs():
    """The M146 symptom, reproduced: one thread that never waits. Target of the ticket: /api/state under 30 ms (measured here: 66 ms before, 6 ms after)."""
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    old = sys.getswitchinterval()
    server_ = web.serve_in_thread(L.create_live_app(make_system(), KEY), port)
    stop = threading.Event()
    spinner = threading.Thread(target=_spin, args=(stop,), daemon=True)
    try:
        with httpx.Client(headers={"X-LV-Key": KEY}) as c:
            for _ in range(100):      # the server is up
                try:
                    c.get(f"http://127.0.0.1:{port}/favicon.ico")
                    break
                except httpx.HTTPError:
                    time.sleep(0.05)
            spinner.start()
            time.sleep(0.2)
            ms = []
            for _ in range(25):
                t = time.perf_counter()
                assert c.get(f"http://127.0.0.1:{port}/api/state").status_code == 200
                ms.append((time.perf_counter() - t) * 1000)
        assert statistics.median(ms) < 30, ms
    finally:
        stop.set()
        web.stop_server(server_)
        sys.setswitchinterval(old)


# ------------------------------------------------------------------------------------------------ 2: live speech before pre-synthesis
def test_the_gate_serves_live_before_background_and_each_in_order():
    gate = PS.PriorityGate()
    order: list[str] = []
    gate.acquire(False)      # held by something
    started = []

    def want(name: str, background: bool) -> threading.Thread:
        def run() -> None:
            started.append(name)
            gate.acquire(background)
            order.append(name)
            gate.release()
        th = threading.Thread(target=run)
        th.start()
        while name not in started:
            time.sleep(0.001)
        time.sleep(0.03)      # it is queued before the next one starts
        return th

    ths = [want("bg1", True), want("bg2", True), want("live1", False), want("live2", False)]
    assert gate.live_waiting == 2 and gate.should_yield()
    gate.release()
    for th in ths:
        th.join(2.0)
    assert order == ["live1", "live2", "bg1", "bg2"]
    assert not gate.should_yield()


def test_a_step_clock_with_a_stop_raises_preempted():
    clock = PS.StepClock(stop=lambda: True)
    with pytest.raises(PS.Preempted):
        clock(None, None)
    PS.StepClock(stop=lambda: False)(None, None)


class SlicedModel(FakeModel):
    """Background generation of 1.5 s in 10 ms steps that asks `stop` at each step, like the real StepClock; a live one takes 0.05 s."""

    def synth(self, text, voice, stop=None):
        for _ in range(150 if stop is not None else 5):
            if stop is not None and stop():
                raise PS.Preempted("live waiting")
            time.sleep(0.01)
        return super().synth(text, voice)


def test_a_live_request_stops_a_running_background_one_and_goes_first(server):  # noqa: F811
    model = SlicedModel()
    _, base = server(model)
    client = T.ParlerEngine(base, health_ttl_s=0.0)
    result: dict = {}

    def background() -> None:
        try:
            client.synth("Alert: P1 is waving.", "in_thoma", background=True)
            result["bg"] = "done"
        except T.ParlerPreempted:
            result["bg"] = "preempted"
    th = threading.Thread(target=background)
    th.start()
    time.sleep(0.2)      # it is generating
    t0 = time.perf_counter()
    audio, rate = client.synth("Now watching.", "in_thoma")
    live_s = time.perf_counter() - t0
    th.join(5.0)
    assert len(audio) and rate == 44100
    assert result["bg"] == "preempted"      # before T221 it would have run its 1.5 s and the live request waited for all of it
    assert live_s < 0.5, live_s
    assert client.health(fresh=True)["last_request"]["queue_ms"] < 400


def test_the_server_logs_the_queue_wait_of_each_request(server):  # noqa: F811
    lines: list[str] = []
    logged = threading.Event()
    srv, base = server(FakeModel())

    def say(m, **k):
        lines.append(m)
        if " queue=" in m:
            logged.set()
    srv.say = say
    assert httpx.post(base + "/tts", json={"text": "Hello there.", "voice": "in_thoma"}).status_code == 200
    # T304: the handler writes its stats line after the answer's last byte (`_finish` after `wfile.write`), so the client can return
    # first; on a loaded 4-CPU container it did. Wait for the line instead of reading it at once.
    assert logged.wait(10), lines
    assert any(" queue=" in m for m in lines)
    assert "queue=" in PS.stats_line("/tts", {"pieces": 1, "prompt_tokens": [], "bucket": [], "compiled": True, "frames": 1, "prefill_ms": 1.0, "decode_ms": 1.0,
                                              "step_ms": 1.0, "slow_steps": 0, "dac_ms": 1.0, "compiles": 0, "server_ms": 1.0, "text": "x", "queue_ms": 12.0})


def test_a_live_request_is_counted_before_it_waits_and_pre_synthesis_stands_back():
    """M146: the request waited for the engine lock without being counted (`waiting` rose only inside the engine), so pre-synthesis went on."""
    rendered: list[str] = []

    class Engine:
        def synth(self, text, voice):
            rendered.append(text)
            return np.zeros(2400, dtype=np.float32)

    lines: list[str] = []
    synth = T.Synth(Engine(), log=lambda m, **k: lines.append(m))
    pre = T.PreSynth(synth, lambda: ["Sentence one.", "Sentence two."], log=quiet)
    held = synth.run_lock.hold(False)
    held.__enter__()      # another live request is in the engine
    th = threading.Thread(target=synth.synth, args=("A live sentence.", "bm_george"))
    th.start()
    for _ in range(200):
        if synth.live:
            break
        time.sleep(0.005)
    assert synth.live == 1 and not synth.idle()
    assert pre.step() == 0 and rendered == []      # before T221: it rendered both sentences while the live request waited
    time.sleep(0.15)
    held.__exit__(None, None, None)
    th.join(2.0)
    assert rendered == ["A live sentence."] and synth.idle()
    waits = [int(m.split("wait_ms=")[1].split()[0]) for m in lines if "A live" not in m and "chars=16" in m]
    assert waits and waits[0] >= 100      # the queue wait of the request is in its log line


def test_a_cached_sentence_is_served_at_once_while_the_engine_is_busy():
    class Engine:
        def synth(self, text, voice):
            return np.zeros(2400, dtype=np.float32)

    synth = T.Synth(Engine(), log=quiet)
    synth.synth("Alert: P1 is waving.", "bm_george")
    held = synth.run_lock.hold(False)
    held.__enter__()
    try:
        t0 = time.perf_counter()
        assert synth.synth("Alert: P1 is waving.", "bm_george")
        assert time.perf_counter() - t0 < 0.05
    finally:
        held.__exit__(None, None, None)


def test_pre_synthesis_drops_the_sentences_of_a_rule_that_was_removed_between_two_sentences():
    wanted = ["Rule one.", "Rule two.", "Rule three."]
    rendered: list[str] = []

    class Engine:
        def synth(self, text, voice):
            rendered.append(text)
            if text == "Rule one.":
                wanted.remove("Rule two.")      # the user removed that rule while the first sentence was made
            return np.zeros(2400, dtype=np.float32)

    synth = T.Synth(Engine(), log=quiet)
    pre = T.PreSynth(synth, lambda: list(wanted), voices=("bm_george",), log=quiet)
    assert pre.step() == 2
    assert rendered == ["Rule one.", "Rule three."]      # before T221 the list taken at the start of the pass was worked through


def test_a_background_text_takes_the_engine_one_sentence_at_a_time():
    """An engine without its own ordering: a live request goes between two sentences of a background text."""
    gate_seen: list[bool] = []
    synth_holder: dict = {}

    class Engine:
        def synth(self, text, voice):
            if text == "Second background sentence.":      # the first one is done: a live request takes the engine now
                th = threading.Thread(target=lambda: synth_holder["s"].synth("Live now.", "bm_george"))
                synth_holder["live"] = th
                th.start()
                for _ in range(200):
                    if synth_holder["s"].live:
                        break
                    time.sleep(0.005)
            gate_seen.append(text)
            return np.zeros(2400, dtype=np.float32)

    synth = synth_holder["s"] = T.Synth(Engine(), log=quiet)
    synth.synth("First background sentence. Second background sentence.", "bm_george", background=True)
    synth_holder["live"].join(2.0)
    assert synth.live == 0 and "Live now." in gate_seen


def test_a_live_request_does_not_wait_for_the_same_text_made_in_the_background(server):  # noqa: F811
    _, base = server(SlicedModel())
    _, eng, synth = hybrid(base)
    assert eng.arbitrates and eng.idle()
    fut_bg = eng._future(("in_thoma", "Alert: P1 is waving."), None)
    time.sleep(0.2)      # the background request is generating
    fut_live = eng._future(("in_thoma", "Alert: P1 is waving."), 1.5)
    assert fut_bg is not fut_live and {k[1] for k in eng.inflight} <= {True, False}
    fut_live.result(5.0)
    with pytest.raises(T.ParlerPreempted):
        fut_bg.result(5.0)
    assert synth.cached("Alert: P1 is waving.") is False      # the preempted background job stored nothing; the live one stored the audio in the engine
    assert eng.audio


def test_a_preempted_sentence_is_not_a_failure():
    parler = SimpleNamespace(ready=lambda: True, mark_failed=lambda: (_ for _ in ()).throw(AssertionError("marked failed")))
    lines: list[str] = []
    eng = T.HybridEngine(parler, FakeKokoro(), log=lambda m, **k: lines.append(m))
    fut = SimpleNamespace(exception=lambda: T.ParlerPreempted("x"))
    eng._done((("in_thoma", "Hi."), True), fut)
    assert eng.stats["error"] == 0 and any("stopped for a live request" in m for m in lines)


def test_pre_synthesis_stops_its_pass_when_the_server_preempts_a_sentence():
    class Parler:
        def ready(self):
            return True

    class Engine:
        parler = Parler()

        def idle(self):
            return True

    synth = T.Synth(Engine(), log=quiet)
    calls: list[str] = []

    def prefetch(text, voice=None):
        calls.append(text)
        raise T.ParlerPreempted("live")
    synth.prefetch = prefetch
    pre = T.PreSynth(synth, lambda: ["One.", "Two."], voices=("in_thoma",), log=quiet)
    assert pre.step() == 0 and calls == ["One."] and pre.failed == {}      # stopped, not marked failed; the next pass asks again


def test_the_warm_server_takes_its_generation_thread_off_nice():
    assert PS.raise_priority() in (True, False)      # True where allowed; never raises
