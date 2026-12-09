"""T210: Indic Parler-TTS (voice Thoma) in the live container. No model and no GPU here: the Parler server (parler_server.py) runs in this process
with a fake model on a local port; the client, the hybrid engine with its Kokoro fallback, the streaming route, the pre-synthesis, the process
supervisor, the plan row, the GPU-lock hold, the image build and the GPU self-test run for real against it."""
import concurrent.futures
import io
import json
import pathlib
import threading
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, make_system

import modal_live
from secondlook.watch import confirm as C
from secondlook.watch import live_server as L
from secondlook.watch import parler_server as PS
from secondlook.watch import tts as T

RATE_P = 44100


class FakeModel:
    """The engine of parler_server: 0.5 s of tone per call at 44.1 kHz, two chunks when streamed; delay / failure on demand."""
    rate = RATE_P

    def __init__(self, delay: float = 0.0, fail: bool = False, first_delay: float = 0.0) -> None:
        self.delay, self.fail, self.first_delay, self.calls, self.streams = delay, fail, first_delay, [], []

    def info(self) -> dict:
        return {"load_s": 1.0, "compiled": True, "peak_gib": 1.5}

    def synth(self, text, voice, stop=None):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model broke")
        self.calls.append((text, voice))
        return (0.2 * np.sin(2 * np.pi * 220 * np.arange(RATE_P // 2) / RATE_P)).astype(np.float32)

    def stream(self, text, voice):
        time.sleep(self.first_delay)
        if self.fail:
            raise RuntimeError("model broke")
        self.streams.append((text, voice))
        a = self.synth(text, voice)
        yield a[: len(a) // 2]
        yield a[len(a) // 2:]


class FakeKokoro:
    def __init__(self) -> None:
        self.calls = []

    def synth(self, text, voice):
        self.calls.append((text, voice))
        return (0.2 * np.sin(2 * np.pi * 440 * np.arange(T.RATE // 4) / T.RATE)).astype(np.float32)

    def close(self) -> None:
        self.calls.append("closed")


@pytest.fixture
def server():
    made = []

    def make(model=None, ready=True):
        srv = PS.ParlerHttp(("127.0.0.1", 0), model if ready else None)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"
    yield make
    for s in made:
        s.shutdown()
        s.server_close()


def quiet(*a, **k):
    pass


def read_wav(b: bytes) -> dict:
    with wave.open(io.BytesIO(b)) as f:
        return {"rate": f.getframerate(), "channels": f.getnchannels(), "width": f.getsampwidth(), "frames": f.getnframes()}


def hybrid(base, kokoro=None, hold=None, first_audio_s=1.5):
    parler = T.ParlerEngine(base, health_ttl_s=0.0)
    eng = T.HybridEngine(parler, kokoro or FakeKokoro(), first_audio_s=first_audio_s, log=quiet, **({"hold": hold} if hold else {}))
    return parler, eng, T.Synth(eng, log=quiet)


# ------------------------------------------------------------------------------------------------ the server
def test_server_health_wav_stream_and_errors(server):
    import httpx
    model = FakeModel()
    srv, base = server(None, ready=False)
    assert httpx.get(base + "/health").json()["ready"] is False
    assert httpx.post(base + "/tts", json={"text": "hi", "voice": "in_thoma"}).status_code == 503
    srv.engine = model
    h = httpx.get(base + "/health").json()
    assert h["ready"] is True and h["rate"] == RATE_P and h["voices"] == ["in_thoma"] and h["peak_gib"] == 1.5
    r = httpx.post(base + "/tts", json={"text": "Alert now.", "voice": "in_thoma"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.headers["x-sample-rate"] == str(RATE_P)
    assert read_wav(r.content) == {"rate": RATE_P, "channels": 1, "width": 2, "frames": RATE_P // 2}
    s = httpx.post(base + "/stream", json={"text": "Alert now.", "voice": "in_thoma"})
    assert s.status_code == 200 and s.headers["x-sample-rate"] == str(RATE_P) and len(s.content) == RATE_P // 2 * 2      # 16-bit PCM, both chunks
    assert httpx.post(base + "/tts", json={"text": "hi", "voice": "nobody"}).status_code == 400
    assert httpx.post(base + "/tts", json={"text": "  ", "voice": "in_thoma"}).status_code == 400
    assert httpx.post(base + "/tts", content=b"not json").status_code == 400
    assert httpx.get(base + "/nope").status_code == 404
    model.fail = True
    assert httpx.post(base + "/tts", json={"text": "hi", "voice": "in_thoma"}).status_code == 500
    assert httpx.get(base + "/health").json()["ready"] is True      # one failed request does not stop the server


class StatsModel(FakeModel):
    """A FakeModel that keeps the stats of the last request of the calling thread like `ParlerModel.take_stats`."""

    def __init__(self) -> None:
        super().__init__()
        self.tls = threading.local()

    def rec(self, **k) -> dict:
        return {"tokens": 9, "bucket": 32, "compiled": True, "frames": 40, "prefill_ms": 3.0, "decode_ms": 20.0, "dac_ms": 5.0, "step_ms": 0.5, "slow_steps": 0,
                "compiles": 0} | k

    def synth(self, text, voice, stop=None):
        t0 = time.perf_counter()
        a = super().synth(text, voice)
        self.tls.st = PS.request_stats("/tts", text, [text], [self.rec()], t0)
        return a

    def stream(self, text, voice):
        t0 = time.perf_counter()
        yield from super().stream(text, voice)
        self.tls.st = PS.request_stats("/stream", text, [text], [self.rec(first_chunk_ms=12.0, first_decode_at_ms=8.0, first_decode_ms=2.0, chunks=2)], t0)

    def take_stats(self):
        st, self.tls.st = getattr(self.tls, "st", None), None
        return st


def test_every_request_returns_and_logs_its_stats_and_the_socket_has_no_nagle(server, monkeypatch):
    """T218: X-Stats on /tts, "last_request" in /health after either path, one [parler] line each; TCP_NODELAY on the accepted socket."""
    import socket as _socket
    opts = []
    real = _socket.socket.setsockopt
    monkeypatch.setattr(_socket.socket, "setsockopt", lambda self, *a: (opts.append(a[:3]), real(self, *a))[1])
    lines = []
    srv = PS.ParlerHttp(("127.0.0.1", 0), StatsModel(), say=lambda m, **k: lines.append(m))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        client = T.ParlerEngine(base, health_ttl_s=0.0)
        audio, _rate = client.synth("Alert: P1 is drinking from a cup.", "in_thoma")
        st = client.last_stats
        assert len(audio) == RATE_P // 2 and (st["kind"], st["pieces"], st["prompt_tokens"], st["bucket"], st["compiled"], st["frames"]) == ("/tts", 1, [9], [32], True, 40)
        assert (st["prefill_ms"], st["decode_ms"], st["dac_ms"]) == (3.0, 20.0, 5.0) and st["http_ms"] >= 0 and st["server_ms"] >= 0
        assert client.last_request()["kind"] == "/tts" and client.health(fresh=True)["last_request"]["text"] == "Alert: P1 is drinking from a cup."
        _rate, chunks = client.stream("P3: puts on a jacket", "in_thoma")
        assert sum(len(c) for c in chunks) == RATE_P // 2
        ls = client.last_request("/stream", "P3: puts on a jacket")
        assert ls["kind"] == "/stream" and ls["first_chunk_ms"] == 12.0 and ls["first_write_ms"] >= 0 and ls["http_ms"] >= 0
        assert len(lines) == 2 and "/tts pieces=1 tokens=[9] bucket=[32] compiled=True" in lines[0] and "first_chunk=12ms" in lines[1] and PS.text_tag("P3: puts on a jacket") in lines[1]
        assert "jacket" not in lines[1]      # T245 (C-30)
        assert (_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1) in opts
        srv.engine = FakeModel()      # an engine without stats: the times are still there, the compiled flag is unknown
        client.synth("Alert now.", "in_thoma")
        assert client.last_stats["compiled"] is None and client.last_stats["kind"] == "/tts" and client.last_stats["http_ms"] >= 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_last_request_asks_again_until_the_stream_has_finished():
    seen = iter([{"kind": "/tts", "text": "a"}, {"kind": "/stream", "text": "old"}, {"kind": "/stream", "text": "b"}])
    c = T.ParlerEngine("http://127.0.0.1:1", health_ttl_s=0.0)
    c.health = lambda fresh=False: {"last_request": next(seen)}
    assert c.last_request("/stream", "b", sleep=lambda s: None)["text"] == "b"
    c.health = lambda fresh=False: {"last_request": {"kind": "/tts", "text": "a"}}
    assert c.last_request("/stream", "b", tries=3, sleep=lambda s: None)["kind"] == "/tts"      # gives up after `tries`: the last answer
    assert T._stats_header(None) is None and T._stats_header("not json") is None and T._stats_header('{"a": 1}') == {"a": 1}


def test_server_loads_in_a_thread_and_reports_a_failed_load(server):
    gate = threading.Event()
    srv = PS.serve(lambda: (gate.wait(5), FakeModel())[1], "127.0.0.1", 0, say=quiet)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert srv.ready is False
        gate.set()
        for _ in range(100):
            if srv.ready:
                break
            time.sleep(0.02)
        assert srv.ready
    finally:
        srv.shutdown()
        srv.server_close()

    def boom():
        raise RuntimeError("no gpu")
    bad = PS.serve(boom, "127.0.0.1", 0, say=quiet)
    try:
        for _ in range(100):
            if bad.error:
                break
            time.sleep(0.02)
        assert bad.ready is False and "no gpu" in bad.error
    finally:
        bad.server_close()


def test_prompt_buckets_and_the_voice_description():
    assert PS.PROMPT_BUCKETS == (32,)      # T218: one prompt shape = one CUDA-graph pool
    assert [PS.bucket_for(n) for n in (1, 32)] == [32, 32] and [PS.bucket_for(n, (32, 64)) for n in (1, 32, 33, 64)] == [32, 32, 64, 64]
    with pytest.raises(ValueError):
        PS.bucket_for(33)      # longer prompts are split into pieces first
    assert set(PS.VOICES) == set(T.PARLER_VOICES) and PS.VOICES["in_thoma"].startswith("Thoma speaks in a clear, warm Indian English accent")
    assert PS.SEED == 0 and PS.MAX_NEW_TOKENS > 0 and 321 > T.MAX_CHARS >= 300


# ------------------------------------------------------------------------------------------------ the client and the hybrid engine
def test_client_synth_stream_and_readiness(server):
    srv, base = server(FakeModel())
    c = T.ParlerEngine(base, health_ttl_s=0.0)
    assert c.ready()
    audio, rate = c.synth("Alert.", "in_thoma")
    assert rate == RATE_P and len(audio) == RATE_P // 2 and audio.dtype == np.float32
    rate, chunks = c.stream("Alert.", "in_thoma")
    parts = list(chunks)
    assert rate == RATE_P and len(parts) >= 1 and sum(len(p) for p in parts) == RATE_P // 2
    with pytest.raises(T.ParlerError):
        c.synth("x", "nobody")
    srv.engine = None
    assert c.ready() is False
    dead = T.ParlerEngine("http://127.0.0.1:9", health_ttl_s=0.0)
    assert dead.ready() is False
    with pytest.raises(T.ParlerError):
        dead.synth("x", "in_thoma")


def test_thoma_speaks_at_44k_and_the_second_request_comes_from_the_cache(server):
    model = FakeModel()
    _, base = server(model)
    kokoro = FakeKokoro()
    _, eng, synth = hybrid(base, kokoro)
    wav = synth.synth("Alert: P1 is drinking.")
    assert read_wav(wav)["rate"] == RATE_P and kokoro.calls == [] and model.calls == [("Alert: P1 is drinking.", "in_thoma")]
    assert synth.synth("Alert: P1 is drinking.") == wav and len(model.calls) == 1 and synth.hits == 1
    two = synth.synth("One. Two.")      # two sentences: one Parler call each, joined with a gap
    assert read_wav(two)["frames"] > RATE_P and len(model.calls) == 3
    assert read_wav(synth.synth("Hello there.", "hm_psi"))["rate"] == T.RATE      # a Kokoro voice never touches Parler
    assert len(model.calls) == 3 and kokoro.calls == [("Hello there.", "hm_psi")]
    assert eng.stats["parler"] == 3


def test_a_slow_parler_is_spoken_by_psi_not_cached_and_the_late_result_serves_the_next_request(server):
    model = FakeModel(delay=0.6)
    _, base = server(model)
    kokoro = FakeKokoro()
    _, eng, synth = hybrid(base, kokoro, first_audio_s=0.15)
    t0 = time.perf_counter()
    wav = synth.synth("Alert: P2 is waving.")
    assert time.perf_counter() - t0 < 0.5 and read_wav(wav)["rate"] == T.RATE      # Psi, within the budget
    assert kokoro.calls == [("Alert: P2 is waving.", "hm_psi")] and not synth.cached("Alert: P2 is waving.") and eng.stats["late"] == 1
    for _ in range(100):      # the job goes on and lands in the engine's cache
        if not eng.inflight:
            break
        time.sleep(0.02)
    wav2 = synth.synth("Alert: P2 is waving.")
    assert read_wav(wav2)["rate"] == RATE_P and synth.cached("Alert: P2 is waving.") and len(kokoro.calls) == 1


def test_an_error_or_a_server_that_is_not_ready_falls_back_at_once_and_one_voice_per_text(server):
    model = FakeModel(fail=True)
    srv, base = server(model)
    kokoro = FakeKokoro()
    parler, eng, synth = hybrid(base, kokoro)
    assert read_wav(synth.synth("Alert now."))["rate"] == T.RATE and eng.stats["error"] == 1 and not synth.cached("Alert now.")
    assert parler.ready() is False      # cooling down: the next sentences do not wait for a broken Parler
    t0 = time.perf_counter()
    synth.synth("Next one.")
    assert time.perf_counter() - t0 < 0.5 and eng.stats["fallback"] == 2
    model.fail, parler._down_until = False, 0.0
    srv.engine = None      # not ready
    assert read_wav(synth.synth("Third."))["rate"] == T.RATE and eng.stats["fallback"] == 3
    srv.engine = model
    kokoro.calls.clear()
    slow = FakeModel(delay=0.0)
    srv.engine = slow
    orig = slow.synth

    def second_is_slow(text, voice):
        if text == "Second sentence.":
            time.sleep(0.5)
        return orig(text, voice)
    slow.synth = second_is_slow
    parler._health = (-1e9, None)
    eng.first_audio_s = 0.2
    wav = synth.synth("First sentence. Second sentence.")
    assert read_wav(wav)["rate"] == T.RATE and [c[1] for c in kokoro.calls][-2:] == ["hm_psi", "hm_psi"]      # both sentences by Psi: one voice per text


def test_the_gpu_lock_that_is_not_free_in_time_means_psi(server):
    _, base = server(FakeModel())
    kokoro = FakeKokoro()
    taken = []

    class Hold:
        def __init__(self, got): self.got = got
        def __enter__(self): taken.append("in"); return self.got
        def __exit__(self, *a): taken.append("out")
    _, eng, synth = hybrid(base, kokoro, hold=lambda budget: Hold(False))
    assert read_wav(synth.synth("Alert one."))["rate"] == T.RATE and not synth.cached("Alert one.") and eng.parler.ready()      # busy lock is not a broken Parler
    _, _, synth2 = hybrid(base, kokoro, hold=lambda budget: Hold(True))
    assert read_wav(synth2.synth("Alert two."))["rate"] == RATE_P and taken == ["in", "out", "in", "out"]


def test_streaming_first_chunk_cache_and_fallback(server):
    model = FakeModel()
    srv, base = server(model)
    kokoro = FakeKokoro()
    _, eng, synth = hybrid(base, kokoro)
    rate, chunks = synth.stream("Now watching for waving.")
    got = list(chunks)
    assert rate == RATE_P and len(got) >= 1 and sum(len(g) for g in got) == RATE_P // 2 and model.streams
    assert synth.cached("Now watching for waving.")      # a stream that ran to its end is cached as a WAV
    rate2, chunks2 = synth.stream("Now watching for waving.")
    assert rate2 == RATE_P and len(list(chunks2)) == 1 and len(model.streams) == 1
    rate3, chunks3 = synth.stream("Hello.", "hm_psi")
    assert rate3 == T.RATE and len(list(chunks3)) == 1
    model.first_delay = 0.6
    eng.first_audio_s = 0.15
    t0 = time.perf_counter()
    rate4, chunks4 = synth.stream("A slow one.")
    assert time.perf_counter() - t0 < 0.5 and rate4 == T.RATE and len(list(chunks4)) == 1 and not synth.cached("A slow one.")
    srv.engine = None
    rate5, _ = synth.stream("Not ready.")
    assert rate5 == T.RATE


def test_a_stream_that_is_closed_early_is_not_cached_and_gives_the_lock_back(server):
    _, base = server(FakeModel())
    state = {"held": 0}

    class Hold:
        def __init__(self, b): pass
        def __enter__(self): state["held"] += 1; return True
        def __exit__(self, *a): state["held"] -= 1
    _, eng, synth = hybrid(base, hold=Hold)
    _rate, chunks = synth.stream("Closed early.")
    next(chunks)
    chunks.close()
    for _ in range(250):
        if state["held"] == 0 and ("in_thoma", "Closed early.") in eng.audio:
            break
        time.sleep(0.02)
    # T245 (C-36): the stream is read to its end by its own thread (the server generates it to the end anyway), so the lock goes back when the
    # generation ends, not when the reader leaves, and the whole sentence is in the engine's cache; the closed reader's WAV is not cached
    assert state["held"] == 0 and not synth.cached("Closed early.") and ("in_thoma", "Closed early.") in eng.audio


# ------------------------------------------------------------------------------------------------ pre-synthesis
def test_presynth_renders_the_wanted_sentences_in_the_background_only(server):
    model = FakeModel()
    srv, base = server(model)
    _, eng, synth = hybrid(base)
    wanted = ["P1 is drinking", "Alert: door opens", "P1 is drinking", "", "x" * 400]
    pre = T.PreSynth(synth, lambda: wanted, log=quiet)
    assert [t for _, t in pre.pending()] == ["P1 is drinking", "Alert: door opens"]
    assert pre.step() == 2 and synth.cached("P1 is drinking") and synth.cached("Alert: door opens") and pre.pending() == []
    assert synth.count == 0 and len(model.calls) == 2      # background work is not a spoken request
    t0 = time.perf_counter()
    synth.synth("P1 is drinking")
    assert time.perf_counter() - t0 < 0.1 and len(model.calls) == 2      # the real alert plays from the cache
    eng.waiting = 1      # a spoken request is waiting for Parler: pre-synthesis stands back
    wanted.append("P2 is waving")
    assert pre.step() == 0 and not synth.cached("P2 is waving")
    eng.waiting = 0
    srv.engine = None      # Parler not ready (T216: still compiling): nothing is cached from the fallback voice, nothing is marked failed, no call is made
    wanted.append("P3 is sitting")
    n_calls = len(model.calls)
    assert pre.step() == 0 and not synth.cached("P3 is sitting") and pre.failed == {} and len(model.calls) == n_calls
    assert ("in_thoma", "P3 is sitting") in pre.pending()      # it is made as soon as Parler is ready
    srv.engine = model
    assert pre.step() == 2 and synth.cached("P3 is sitting") and synth.cached("P2 is waving")      # and what had to wait before
    assert synth.engine.stats["fallback"] == 0


def test_presynth_thread_wakes_on_kick_and_stops(server):
    model = FakeModel()
    _, base = server(model)
    _, _, synth = hybrid(base)
    wanted = []
    pre = T.PreSynth(synth, lambda: list(wanted), poll_s=30.0, log=quiet).start()
    try:
        time.sleep(0.2)
        wanted.append("P1 is waving")
        pre.kick()
        for _ in range(100):
            if synth.cached("P1 is waving"):
                break
            time.sleep(0.03)
        assert synth.cached("P1 is waving")
    finally:
        pre.stop()
    assert not pre.thread.is_alive()


def test_presynth_survives_a_broken_wanted():
    synth = T.Synth(FakeKokoro(), log=quiet)

    def boom():
        raise RuntimeError("nobody home")
    lines = []
    pre = T.PreSynth(synth, boom, log=lambda m, **k: lines.append(m))
    assert pre.pending() == [] and "nobody home" in lines[0]


# ------------------------------------------------------------------------------------------------ loading and the process
def test_load_tts_engines(server):
    _, base = server(FakeModel())
    lines = []
    say = lambda m, **k: lines.append(m)

    def factory(env, say):
        return T.ParlerEngine(base, health_ttl_s=0.0), None
    s = T.load_tts({}, say=say, engine_factory=FakeKokoro, parler_factory=factory)
    assert isinstance(s.engine, T.HybridEngine) and s.presynth is not None and s.presynth.thread.is_alive()
    assert any("warm-up" in m for m in lines) and s.engine.stats["parler"] == 1      # the warm-up sentence went through Thoma
    s.close()
    assert not s.presynth.thread.is_alive()
    k = T.load_tts({"LV_TTS_ENGINE": "kokoro"}, say=say, engine_factory=FakeKokoro, parler_factory=lambda e, s: pytest.fail("started"))
    assert isinstance(k.engine, FakeKokoro) and k.presynth is None
    assert read_wav(k.synth("Hello there.", "in_thoma"))["rate"] == T.RATE      # Thoma's request is answered by the Kokoro engine
    bad = T.load_tts({}, say=say, engine_factory=FakeKokoro, parler_factory=lambda e, s: (_ for _ in ()).throw(RuntimeError("no venv")))
    assert isinstance(bad.engine, FakeKokoro) and any("Parler FAILED to start" in m for m in lines)
    with pytest.raises(ValueError, match="LV_TTS_ENGINE"):
        T.tts_engine({"LV_TTS_ENGINE": "piper"})
    assert T.tts_engine({}) == "parler" and T.tts_engine({"LV_TTS_ENGINE": " Kokoro "}) == "kokoro"
    assert T.load_tts({"LV_TTS": "0"}, say=say, engine_factory=lambda: pytest.fail("built")) is None
    assert not T.parler_gate_on({}) and not T.parler_gate_on({"LV_PARLER_GATE": "0"}) and T.parler_gate_on({"LV_PARLER_GATE": "1"})      # T220: no lock by default


def test_kokoro_engine_speaks_thomas_requests_as_psi():
    class Pipe:
        def __init__(self): self.voices = []
        def __call__(self, text, voice, speed): self.voices.append(voice); yield None, None, np.zeros(10, dtype=np.float32)
    eng = T.KokoroEngine.__new__(T.KokoroEngine)
    eng.root, eng.pipes = "/k", {"a": Pipe()}
    eng.synth("Hi.", "in_thoma")
    assert eng.pipes["a"].voices == ["/k/voices/hm_psi.pt"]


def test_process_supervisor_waits_for_health_and_stops():
    started = []

    class Proc:
        def __init__(self, cmd, **kw): started.append((cmd, kw)); self.code = None; self.stopped = []
        def poll(self): return self.code
        def terminate(self): self.stopped.append("terminate"); self.code = -15
        def wait(self, t): return self.code
        def kill(self): self.stopped.append("kill")
    p = T.ParlerProcess(python="/opt/parler/bin/python", env={"HF_HUB_OFFLINE": "1"}, compile_mode="none", popen=Proc, say=quiet).start()
    cmd, kw = started[0]
    assert cmd[:2] == ["/opt/parler/bin/python", str(T.PARLER_SERVER)] and "--port" in cmd and cmd[-2:] == ["--compile-mode", "none"]
    assert kw["env"]["HF_HUB_OFFLINE"] == "1" and p.url == f"http://127.0.0.1:{p.port}" and p.alive()
    ready = iter([False, False, True])
    client = SimpleNamespace(_health=None, ready=lambda: next(ready))
    ticks = iter(range(100))
    assert p.wait_ready(client, 30, sleep=lambda s: None, clock=lambda: next(ticks)) is True
    p.proc.code = 3      # the process died
    assert p.wait_ready(SimpleNamespace(_health=None, ready=lambda: False), 30, sleep=lambda s: None) is False
    p.proc.code = None
    assert p.wait_ready(SimpleNamespace(_health=None, ready=lambda: False), 3, sleep=lambda s: None, clock=iter([0, 1, 2, 3, 4, 5]).__next__) is False
    p.stop()
    assert p.proc.stopped == ["terminate"]


def test_the_real_server_script_runs_as_a_process(tmp_path):
    """parler_server.py as the container runs it (a child process, `--port`): it listens and answers /health with ready false (no torch here)."""
    import subprocess
    import sys

    p = T.ParlerProcess(python=sys.executable, compile_mode="none", say=quiet, popen=lambda cmd, **kw: subprocess.Popen(cmd, **kw)).start()
    try:
        c = T.ParlerEngine(p.url, health_ttl_s=0.0)
        info = None
        for _ in range(100):
            info = c.health()
            if info is not None:
                break
            time.sleep(0.1)
        assert info is not None and info["voices"] == ["in_thoma"]
        for _ in range(100):      # no parler_tts / torch in this python: the load fails and /health says why
            info = c.health()
            if info and info.get("error"):
                break
            time.sleep(0.1)
        assert info["ready"] is False and info["error"]
    finally:
        p.stop()


# ------------------------------------------------------------------------------------------------ the live server
def make_app(synth, system=None):
    return L.create_live_app(system or make_system(), KEY, tts=synth)


def test_stream_route_sends_pcm_chunks_with_the_rate(server):
    model = FakeModel()
    _, base = server(model)
    _, _, synth = hybrid(base)
    with TestClient(make_app(synth)) as c:
        assert c.post("/api/tts_stream", json={"text": "Hello there."}).status_code == 401
        r = c.post("/api/tts_stream", json={"text": "Hello there.", "voice": "in_thoma"}, headers={"X-LV-Key": KEY})
        assert r.status_code == 200 and r.headers["x-sample-rate"] == str(RATE_P) and len(r.content) == RATE_P // 2 * 2
        r2 = c.post("/api/tts_stream", json={"text": "Hello there.", "voice": "in_thoma"}, headers={"X-LV-Key": KEY})      # cached now: one chunk
        assert r2.content == r.content[: len(r2.content)] and len(model.streams) == 1
        assert c.post("/api/tts_stream", json={"text": ""}, headers={"X-LV-Key": KEY}).status_code == 422
        assert c.post("/api/tts_stream", json={"text": "hi", "voice": "nobody"}, headers={"X-LV-Key": KEY}).status_code == 422
        wav = c.post("/api/tts", json={"text": "Hello there.", "voice": "in_thoma"}, headers={"X-LV-Key": KEY})
        assert wav.status_code == 200 and read_wav(wav.content)["rate"] == RATE_P
    with TestClient(make_app(None)) as c:
        assert c.post("/api/tts_stream", json={"text": "hi"}, headers={"X-LV-Key": KEY}).status_code == 503
    with TestClient(make_app(T.Synth(FakeKokoro(), log=quiet))) as c:      # a Kokoro-only Synth: one chunk at 24 kHz
        r = c.post("/api/tts_stream", json={"text": "Hello.", "voice": "in_thoma"}, headers={"X-LV-Key": KEY})
        assert r.status_code == 200 and r.headers["x-sample-rate"] == str(T.RATE)


def test_a_rule_created_queues_the_alert_sentences_of_its_people(server):
    _, base = server(FakeModel())
    _, _, synth = hybrid(base)
    synth.presynth = T.PreSynth(synth, list, log=quiet)
    system = make_system()
    system.loop.items = [SimpleNamespace(label="waving", scope="everyone", question="q"), SimpleNamespace(label="drinking", scope="P2", question="q")]
    kicks = []
    synth.presynth.kick = lambda: kicks.append(1)
    app = make_app(synth, system)
    live = app.state.live
    assert synth.presynth.wanted == live.likely_alert_texts
    texts = live.likely_alert_texts()
    assert texts == ["Someone is waving", "P2 is drinking"]      # T251: only the sentences the pages speak
    live.on_event({"type": "instruction", "t": 0.0, "labels": ["waving"]})      # a rule was created
    assert kicks == [1]
    live.on_event({"type": "alert", "id": "a", "label": "waving", "t": 1.0})      # an alert is not a rule
    assert kicks == [1]
    assert all(T.clean_text(t) for t in texts)


def test_the_spoken_alert_text_is_the_one_that_was_made_ahead(server):
    """The sentence the pages speak is `speech.alert_text(alert)`; the text made ahead is built with the same function from the rule's fields."""
    from secondlook.watch import speech
    _, base = server(FakeModel())
    _, _, synth = hybrid(base)
    system = make_system()
    system.loop.items = [SimpleNamespace(label="opens the door", scope="P1", question="q")]
    live = make_app(synth, system).state.live
    alert = {"rule": "opens the door", "scope": "P1", "person": "P1"}
    assert speech.alert_text(alert) in live.likely_alert_texts()


# ------------------------------------------------------------------------------------------------ the container
def test_plan_with_parler_is_40_45_and_kokoro_only_is_38_45():
    on = {"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"}      # T282: speech is off by default; these are the plans with it on
    c = modal_live.config_from_env(on)
    p = modal_live.memory_plan(c)
    rows = {n: (g, w) for n, g, w in p["rows"]}
    assert c.tts_engine == "parler" and rows[modal_live.PARLER_ROW][0] == modal_live.PARLER_GIB == 4.3
    assert p["total_gib"] == pytest.approx(37.80) and p["limit_gib"] == 41.42      # T357: FP8 proposer; T239: SAM state 0.10
    k = modal_live.config_from_env({**on, "LV_TTS_ENGINE": "kokoro"})
    assert modal_live.memory_plan(k)["total_gib"] == pytest.approx(33.50) and modal_live.container_env(k)["LV_TTS_ENGINE"] == "kokoro"
    assert modal_live.memory_plan(modal_live.config_from_env({**on, "LV_TTS": "0"}))["total_gib"] == pytest.approx(33.10)      # T236: Kokoro is 0.4
    assert modal_live.container_env(c)["LV_TTS_ENGINE"] == "parler" and modal_live.container_env(c)["LV_PARLER_CACHE_DIR"] == "/vol/cache/parler" == modal_live.PARLER_CACHE      # T216: on the lv-bench Volume
    assert modal_live.container_env(modal_live.config_from_env({"LV_LIVE_CONFIRM": "remote"}))["LV_PARLER_CACHE_DIR"].endswith("/parler-cache")
    with pytest.raises(ValueError, match="LV_TTS_ENGINE"):
        modal_live.config_from_env({"LV_TTS_ENGINE": "piper"})
    assert modal_live.TTS_ENGINES == T.PARLER_ENGINES and modal_live.PARLER_HF == T.PARLER_HF and modal_live.PARLER_VENV + "/bin/python" == T.PARLER_PY


def test_the_image_has_its_own_parler_venv_and_the_weights():
    cmds = modal_live.parler_build_commands()
    text = "\n".join(cmds)
    assert cmds[0] == "python -m venv /opt/parler" and "/opt/parler/bin/pip install" in cmds[1]
    assert "transformers==4.46.1" in cmds[1] and "protobuf>=5.29" in cmds[2] and "parler-tts.git" in cmds[1]
    assert "freeze > /opt/parler/freeze.txt" in text and "ai4bharat/indic-parler-tts" in text and "text_encoder" in text and "/opt/parler-hf" in text
    main = {modal_live.spec_key(s) for s in modal_live.IMAGE_PIP + modal_live.IMAGE_PIP_NODEPS}
    assert not main & {"parler-tts", "huggingface/parler-tts", "sentencepiece"}      # nothing of it in the main venv
    assert modal_live.B.TRANSFORMERS_VLLM == "transformers==5.20.2"
    assert "secondlook.watch.parler_server" in modal_live.CHECK_IMPORTS and modal_live.missing_from_image() == []
    src = pathlib.Path(modal_live.__file__).read_text()
    assert "run_commands(*parler_build_commands(), secrets=[modal.Secret.from_name(SECRET_HF)])" in src and '"git", "gcc"' in src


def test_parler_server_module_needs_only_the_standard_library_and_numpy_at_import():
    import ast
    tree = ast.parse(pathlib.Path(PS.__file__).read_text())
    top = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)}
    assert top <= {"__future__", "argparse", "collections", "contextlib", "dataclasses", "gc", "hashlib", "io", "itertools", "json", "os", "re", "shlex", "socket", "statistics", "sys",
                   "threading", "time", "wave", "http", "concurrent", "numpy"}


def test_the_hold_takes_the_lock_at_the_lowest_priority(server):
    gate = C.ModelGate()
    assert modal_live.register_tts_priority(C) == C.GATE_PRIORITY[modal_live.TTS_STAGE] and C.GATE_PRIORITY[modal_live.TTS_STAGE] >= max(C.GATE_PRIORITY.values())
    hold = modal_live.parler_hold(C, gate)
    with hold(1.0) as got:
        assert got is True and not gate._lock.acquire(blocking=False)      # held while Parler runs
    assert gate._lock.acquire(blocking=False)      # released
    gate.release_speculative()
    with gate:      # a confirm holds the lock: a spoken request gives up after its budget, pre-synthesis after PARLER_HOLD_S
        t0 = time.perf_counter()
        with hold(0.15) as got:
            assert got is False and 0.1 < time.perf_counter() - t0 < 1.0
        ticks = iter(range(1000))
        with modal_live.parler_hold(C, gate, sleep=lambda s: None, clock=lambda: next(ticks) * 0.5)(None) as got:
            assert got is False
    with hold(None) as got:      # free right now
        assert got is True


def test_a_confirm_that_arrives_goes_before_a_waiting_parler_call():
    gate = C.ModelGate()
    modal_live.register_tts_priority(C)
    hold = modal_live.parler_hold(C, gate)
    order = []
    gate._lock.acquire()      # something holds the GPU
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        def tts_call():
            with hold(5.0) as got:
                order.append(("tts", got))

        def confirm():
            with gate:
                order.append(("confirm", True))
        f1 = ex.submit(tts_call)
        time.sleep(0.2)
        f2 = ex.submit(confirm)
        time.sleep(0.2)
        gate._lock.release()
        f1.result(5)
        f2.result(5)
    assert order[0][0] == "confirm"


def test_load_voice_passes_the_gate_and_the_engine_and_a_failure_is_not_fatal():
    seen = {}

    def fake_load(env, say, gate=None, **kw):
        seen.update(env=env, gate=gate)
        return "voice"
    real = T.load_tts
    T.load_tts = fake_load
    try:
        cfg = modal_live.config_from_env({"LV_TTS_ENGINE": "kokoro"})
        gate = C.ModelGate()
        assert modal_live.load_voice(cfg, {"LV_PARLER_PY": "/x/python"}, quiet, gate=gate) == "voice"
        assert seen["gate"] is None      # T220: no lock by default
        assert modal_live.load_voice(cfg, {"LV_PARLER_PY": "/x/python", "LV_PARLER_GATE": "1"}, quiet, gate=gate) == "voice"
        assert seen["env"]["LV_TTS_ENGINE"] == "kokoro" and seen["env"]["LV_PARLER_PY"] == "/x/python" and callable(seen["gate"])
        assert modal_live.load_voice(cfg, {"LV_PARLER_GATE": "0"}, quiet, gate=gate) == "voice" and seen["gate"] is None
        assert modal_live.load_voice(cfg, {}, quiet) == "voice" and seen["gate"] is None
    finally:
        T.load_tts = real


def test_the_cpu_check_runs_the_parler_path():
    res = modal_live.check_parler(quiet)
    assert res["rate"] == RATE_P


def test_tts_bench_reports_cold_and_cached_from_a_fake_server(server):
    _, base = server(FakeModel())
    stops, commits = [], []

    def start(label):
        proc = SimpleNamespace(stop=lambda: stops.append(label))
        return T.ParlerEngine(base, health_ttl_s=0.0), proc
    lines = []
    res = modal_live.tts_bench_run(lambda m, **k: lines.append(m), start=start, commit=lambda: commits.append(stops[:]))
    assert set(res["runs"]) == {"cold", "cached"} and stops == ["cold", "cached"] and commits == [["cold"]]      # the Volume is committed after the cold run
    for run in res["runs"].values():
        assert len(run["per_sentence"]) == 2 * len(modal_live.BENCH_SENTENCES) and len(run["stream_first_ms"]) == len(modal_live.BENCH_SENTENCES)
        assert all(r["audio_s"] == 0.5 and r["wall_s"] >= 0 for r in run["per_sentence"]) and run["info"]["peak_gib"] == 1.5
        assert run["recompiles"] is None      # the fake process has no stderr file: not measured
    import base64
    assert len(res["wavs_b64"]) == 2 * len(modal_live.BENCH_SENTENCES) and all(base64.b64decode(b)[:4] == b"RIFF" for b in res["wavs_b64"].values())
    assert any("tts_bench cached" in m for m in lines)
    t = res["targets"]["cold"]
    assert t["recompiles_after_ready"] == (None, None) and t["stream_first_ms"][1] is True      # the fake's first chunk is fast; a number that was not measured is (None, None)
    src = pathlib.Path(modal_live.__file__).read_text()
    assert "def tts_bench(save_wavs: bool = False):" in src and "def tts_bench_remote()" in src and "volumes={BENCH: bench_vol}" in src


def test_recompile_lines_are_counted_and_targets_compare_the_measurements():
    text = "x\ntorch._dynamo.convert_frame: [WARNING] Recompiling function forward in /a.py\n   triggered by the following guard failure(s):\nhit config.cache_size_limit (8)\n"
    c = modal_live.count_recompiles(text)
    assert c["n"] == 2 and "Recompiling function forward" in c["lines"][0]
    runs = {"cold": {"recompiles": c, "stream_first_ms": [200, 390]}, "cached": {"recompiles": {"n": 0, "lines": []}, "stream_first_ms": [420]}}
    t = modal_live.bench_targets(runs, {"cold": 3500, "cached": 2900})
    assert t["cold"] == {"recompiles_after_ready": (2, False), "gpu_used_mib_after_ready": (3500, False), "stream_first_ms": (390, True)}
    assert t["cached"] == {"recompiles_after_ready": (0, True), "gpu_used_mib_after_ready": (2900, True), "stream_first_ms": (420, False)}


def test_scan_logs_picks_recompiles_cudagraph_skips_and_graph_breaks():
    text = ("W1123 torch._dynamo.convert_frame: Recompiling function forward in /a.py\n"
            "skipping cudagraphs due to mutated inputs (2 instances). Found from : File a.py\n"
            "torch._dynamo.symbolic_convert: [WARNING] Graph break in user code at a.py:3\n" + "x\n" * 30)
    r = modal_live.scan_logs(text, 20)
    assert (r["recompiles"]["n"], r["cudagraph_skips"]["n"], r["graph_breaks"]["n"], r["stderr_lines"]) == (1, 1, 1, 33)
    assert "mutated inputs" in r["cudagraph_skips"]["lines"][0]
    many = modal_live.scan_logs("Recompiling function f\n" * 30, 20)
    assert many["recompiles"]["n"] == 30 and len(many["recompiles"]["lines"]) == 20 and modal_live.scan_logs("")["stderr_bytes"] == 0


def test_the_matrix_has_the_seven_configurations_each_with_its_own_cache_folder():
    cfgs = modal_live.matrix_configs()
    labels = [c[0] for c in cfgs]
    assert labels == ["a_t210", "b_t216", "c_t216_no_dynamo", "d_t216_decoder", "e_decoder_nodynamo_512", "f_e_no_marks", "g_e_step_marks"]
    sp = {label: s for label, s, _ in cfgs}
    assert not sp["a_t210"].dynamo and sp["a_t210"].max_new_tokens == 1024 and sp["a_t210"].warm_order == "ascending" and sp["a_t210"].buckets == (16, 32)
    assert sp["a_t210"].compile_target == "forward" and sp["a_t210"].step_marks == "off"
    assert sp["b_t216"].dynamo and sp["b_t216"].compile_target == "forward" and sp["b_t216"].max_new_tokens == 768 and sp["b_t216"].buckets == (32,)
    assert not sp["c_t216_no_dynamo"].dynamo and sp["d_t216_decoder"].compile_target == "decoder" and sp["d_t216_decoder"].dynamo
    assert sp["e_decoder_nodynamo_512"] == PS.Speed(buckets=(32,)) == PS.Speed()      # T218: e IS the default
    assert sp["f_e_no_marks"].step_marks == "off" and sp["g_e_step_marks"].step_marks == "step" and sp["f_e_no_marks"].compile_target == "decoder"
    assert len({s.key() for s in sp.values()}) == 7 and all(c[2] for c in cfgs)
    assert modal_live.matrix_configs((32, 64))[4][1] == PS.Speed(buckets=(32, 64))      # a second bucket on request
    assert modal_live.parler_cache_dir(modal_live.PARLER_CACHE) == f"/vol/cache/parler/{PS.Speed().key()}" and modal_live.parler_cache_dir("/x", sp["a_t210"]) == f"/x/{sp['a_t210'].key()}"
    assert modal_live.MATRIX_TORCH_LOGS == "recompiles,graph_breaks,perf_hints"


def test_the_matrix_sentences_are_twelve_alert_like_texts_that_each_fit_one_piece():
    s = modal_live.MATRIX_SENTENCES
    assert len(s) == 12 and len(set(s)) == 12 and {"Alert: P1 is drinking from a cup.", "P3: puts on a jacket"} <= set(s)
    fits = lambda p: len(p) <= PS.PIECE_CHARS and len(p.split()) <= PS.PROMPT_BUCKETS[0]      # words are fewer than tokens: a loose check
    assert all(PS.split_pieces(t, fits) == [t] for t in s)      # one piece each: a colon or "P1" does not split a sentence
    # the longest piece's audio (at CHARS_PER_S, plus the 9 frames of the delay pattern) fits the static cache
    assert PS.PIECE_CHARS / PS.CHARS_PER_S * PS.FRAME_RATE + 9 < PS.MAX_NEW_TOKENS


def test_select_configs_takes_labels_or_their_letter():
    cfgs = modal_live.matrix_configs()
    assert [c[0] for c in modal_live.select_configs(cfgs, "e")] == ["e_decoder_nodynamo_512"]
    assert [c[0] for c in modal_live.select_configs(cfgs, "e, f_e_no_marks,e")] == ["e_decoder_nodynamo_512", "f_e_no_marks"]
    assert modal_live.select_configs(cfgs, "") == cfgs
    with pytest.raises(ValueError, match="no such configuration"):
        modal_live.select_configs(cfgs, "z")


def test_tts_matrix_runs_every_configuration_and_survives_a_failing_and_a_skipped_one(server):
    _, base = server(FakeModel())
    started, commits = [], []

    def start(label):
        started.append(label)
        if label == "c_t216_no_dynamo":
            raise RuntimeError("the Parler server (c) did not become ready")
        return T.ParlerEngine(base, health_ttl_s=0.0), SimpleNamespace(stop=lambda: None)
    t = iter(range(0, 10_000, 300))      # the clock: 300 s per reading: a, b, c, d start with 1200 .. 300 s of the 1500 left, e, f, g with none
    lines = []
    res = modal_live.tts_matrix_run(lambda m, **k: lines.append(m), start=start, commit=lambda: commits.append(1), budget_s=1500, clock=lambda: next(t))
    assert list(res["runs"]) == [c[0] for c in modal_live.matrix_configs()] and len(commits) == 7
    ok = [x for x in res["summary"] if "error" not in x]
    assert [x["label"] for x in ok] == ["a_t210", "b_t216", "d_t216_decoder"] and all(len(x["rtf_pass2"]) == 12 and x["stream_first_ms"] for x in ok)
    assert ok[0]["recompiles_after_ready"] is None and ok[0]["compiled"] is True      # the fake has no stderr file: not measured
    assert "did not become ready" in next(x for x in res["summary"] if x["label"] == "c_t216_no_dynamo")["error"]
    for label in ("e_decoder_nodynamo_512", "f_e_no_marks", "g_e_step_marks"):
        assert "skipped" in next(x for x in res["summary"] if x["label"] == label)["error"] and label not in started      # the budget ran out
    for c in res["configs"].values():
        assert c["cache_dir"] == f"/vol/cache/parler/{c['key']}" and c["speed"]["compile_target"] in ("forward", "decoder") and c["cache_before"] == c["cache_after"] == {"files": 0, "mib": 0.0}
    assert len(res["sentences"]) == 12 and len(res["wavs_b64"]) == 3 * 12
    s = ok[0]      # T218: pass 1 against pass 2, the server's account of every request, the stages of the first chunk
    assert len(s["rtf_pass1"]) == 12 and s["pass1_over_pass2_max"] > 0 and len(s["slowest_pass2"]) == 3 and len(s["pieces"]) == 24 and s["slow_steps"] == 0
    assert s["stream_first_stages_worst"]["client_ms"] == max(s["stream_first_ms"])
    run = res["runs"]["a_t210"]
    assert len(run["stream_requests"]) == 12 and all(q["server"] and q["server"]["kind"] == "/stream" for q in run["stream_requests"])
    assert all(x["server"]["kind"] == "/tts" for x in run["per_sentence"])
    src = pathlib.Path(modal_live.__file__).read_text()
    assert "def tts_matrix(buckets: str" in src and "only: str" in src and "tts_matrix_remote.remote(buckets, only)" in src and "def tts_matrix_remote(" in src and "logs\" / \"t217\"" in src


def test_the_real_matrix_starter_passes_the_speed_by_flags_and_the_log_switches(monkeypatch):
    seen = {}

    class Proc:
        def __init__(self, **kw):
            seen.update(kw)
            self.url, self.stderr_path = "http://127.0.0.1:1", kw["stderr_path"]

        def start(self): return self
        def wait_ready(self, client, timeout_s): seen["timeout"] = timeout_s; return True
        def stop(self): pass
        def stderr_size(self): return 0
        def stderr_since(self, mark=0): return ""
    monkeypatch.setattr(T, "ParlerProcess", Proc)
    monkeypatch.setattr(T, "ParlerEngine", lambda url: SimpleNamespace(
        synth=lambda text, voice: (np.zeros(4410, dtype=np.float32), 44100), stream=lambda text, voice: (44100, iter([np.zeros(10, dtype=np.float32)])), health=dict))
    monkeypatch.setattr(modal_live, "bench_gpu_used_mib", lambda: None)
    cfg = [c for c in modal_live.matrix_configs() if c[0] == "d_t216_decoder"]
    res = modal_live.tts_matrix_run(lambda m, **k: None, configs=cfg, commit=lambda: None)
    env = seen["env"]
    assert env["TORCH_LOGS"] == "recompiles,graph_breaks,perf_hints" and env["TORCHINDUCTOR_CACHE_DIR"] == f"{res['configs']['d_t216_decoder']['cache_dir']}/inductor"
    assert "--compile-target decoder" in env["LV_PARLER_ARGS"] and "--dynamo on" in env["LV_PARLER_ARGS"] and seen["stderr_path"] == "/tmp/parler_d_t216_decoder.err"
    assert res["runs"]["d_t216_decoder"]["logs"]["stderr_lines"] == 0 and res["summary"][0]["stderr_lines"] == 0      # the logs were captured (empty), not "not measured"


def test_the_service_gives_parler_the_folder_of_its_speed_settings(monkeypatch):
    seen = {}
    monkeypatch.setattr(T, "load_tts", lambda env, say, gate=None: seen.update(env) or None)
    modal_live.load_voice(modal_live.config_from_env({}), {"LV_PARLER_CACHE_DIR": modal_live.PARLER_CACHE}, say=lambda *a, **k: None)
    assert seen["LV_PARLER_CACHE_DIR"] == f"/vol/cache/parler/{PS.Speed().key()}"


def test_resample_and_wav_helpers():
    x = np.sin(np.linspace(0, 20, 2400)).astype(np.float32)
    y = T.resample(x, 24000, 48000)
    assert len(y) == 4800 and T.resample(x, 24000, 24000) is x or np.array_equal(T.resample(x, 24000, 24000), x)
    s, r = T.wav_samples(T.wav_bytes(x, 24000))
    assert r == 24000 and len(s) == 2400 and np.max(np.abs(s - x)) < 1e-3


# ------------------------------------------------------------------------------------------------ T216
def words_fit(max_chars=40, max_words=6):
    return lambda piece: len(piece) <= max_chars and len(piece.split()) <= max_words


def test_split_pieces_makes_every_piece_fit_and_keeps_the_words():
    fits = words_fit()
    assert PS.split_pieces("P1 is drinking.", fits) == ["P1 is drinking."]
    assert PS.split_pieces("One is here. Two is there!  Three?\nFour", fits) == ["One is here.", "Two is there!", "Three?", "Four"]
    long = "The rule is now active, I will tell you when someone picks up a phone, opens the door; or waves at the camera."
    pieces = PS.split_pieces(long, fits)
    assert len(pieces) > 1 and all(fits(p) for p in pieces) and " ".join(pieces) == long      # clauses first: no word is lost or cut
    assert pieces[0] == "The rule is now active,"
    nowhere = "x" * 300      # no space, no punctuation: halves
    cut = PS.split_pieces(nowhere, fits)
    assert all(fits(p) for p in cut) and "".join(cut) == nowhere
    assert PS.split_pieces("   ", fits) == [] and PS.split_pieces("a", lambda p: False) == ["a"]      # nothing to split: the text as it is


def test_dynamo_settings_set_only_the_keys_this_torch_has():
    cfg = SimpleNamespace(cache_size_limit=8, automatic_dynamic_shapes=True)
    torch = SimpleNamespace(_dynamo=SimpleNamespace(config=cfg))
    applied = PS.dynamo_settings(torch)
    assert applied == {"cache_size_limit": 64, "automatic_dynamic_shapes": False} and cfg.cache_size_limit == 64 and not hasattr(cfg, "accumulated_cache_size_limit")


def test_speed_settings_are_options_with_the_config_e_defaults_and_a_stable_cache_key():
    d = PS.Speed()
    assert (d.compile_mode, d.compile_target, d.dynamo, d.buckets, d.max_new_tokens, d.stream_chunks_s, d.piece_chars, d.step_marks) == (
        "reduce-overhead", "decoder", False, (32,), 512, (0.25, 0.5, 1.0), PS.PIECE_CHARS, "call") and (PS.MAX_NEW_TOKENS, PS.PROMPT_BUCKETS) == (512, (32,))
    assert PS.Speed(dynamo=True).dynamo and PS.DYNAMO["cache_size_limit"] == 64      # the T216 dynamo settings stay an option
    import argparse
    ap = argparse.ArgumentParser()
    PS.Speed.add_arguments(ap)
    assert PS.Speed.from_args(ap.parse_args([])) == d and PS.Speed.from_args(ap.parse_args(d.cli_args())) == d
    other = PS.Speed(compile_mode="default", compile_target="forward", dynamo=True, buckets=(16, 32), max_new_tokens=768, stream_chunks_s=(0.5,), piece_chars=90,
                     warm_order="ascending", step_marks="step")
    assert PS.Speed.from_args(ap.parse_args(other.cli_args())) == other
    assert d.key() == PS.Speed().key() and len(d.key()) == 10 and len({d.key(), other.key(), PS.Speed(dynamo=True).key(), PS.Speed(compile_target="forward").key(),
                                                                       PS.Speed(step_marks="off").key()}) == 5
    assert json.loads(json.dumps(other.to_json()))["buckets"] == [16, 32] and PS.Speed(compile_mode="none").eager and not d.eager
    with pytest.raises(ValueError):
        PS.Speed(compile_target="encoder")
    with pytest.raises(ValueError):
        PS.Speed(step_marks="always")
    assert PS.bucket_for(20) == 32 and PS.bucket_for(20, (16, 32)) == 32 and PS.bucket_for(10, (16, 32)) == 16


def test_the_server_script_takes_the_speed_flags_and_lv_parler_args(monkeypatch):
    seen = []
    monkeypatch.setattr(PS, "serve", lambda factory, host, port, say=print: seen.append(factory) or SimpleNamespace(
        server_address=("127.0.0.1", 1), serve_forever=lambda: None))
    monkeypatch.setattr(PS, "ParlerModel", lambda repo, speed: SimpleNamespace(repo=repo, speed=speed))
    monkeypatch.setenv("LV_PARLER_ARGS", "--dynamo on --compile-target forward --buckets 16,32 --step-marks off")
    assert PS.main(["--port", "1", "--compile-mode", "default", "--max-new-tokens", "768"]) == 0
    sp = seen[0]().speed
    assert (sp.compile_mode, sp.compile_target, sp.dynamo, sp.buckets, sp.max_new_tokens, sp.step_marks) == ("default", "forward", True, (16, 32), 768, "off")
    seen.clear()
    monkeypatch.delenv("LV_PARLER_ARGS")
    assert PS.main(["--port", "1"]) == 0 and seen[0]().speed == PS.Speed()      # no flags: config e


def fake_model(calls):
    """A ParlerModel without torch weights: the bucket of every generation, the synths and the streams are recorded."""
    m = object.__new__(PS.ParlerModel)
    m.tok = lambda text, **k: SimpleNamespace(input_ids=text.split())
    m.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: calls.append("sync"), empty_cache=lambda: calls.append("empty_cache")))
    m.say = quiet
    m._kwargs = lambda text, voice, bucket=None: {"text": text, "bucket": bucket}
    m._generate = lambda kw, rec=None, **extra: calls.append(("generate", kw["bucket"], kw["text"]))
    m.synth = lambda text, voice: calls.append(("synth", text))
    m.stream = lambda text, voice: iter(calls.append(("stream", text)) or [])
    return m


def test_warm_up_runs_the_largest_bucket_first_then_the_real_sentences_in_both_paths_twice_then_trims_memory():
    calls = []
    fake_model(calls)._warm()
    gens = [c[1] for c in calls if isinstance(c, tuple) and c[0] == "generate"]
    assert gens == [32] * 4      # config e: one bucket (one CUDA-graph pool): a short and a filling text, each twice
    synths = [c[1] for c in calls if isinstance(c, tuple) and c[0] == "synth"]
    streams = [c[1] for c in calls if isinstance(c, tuple) and c[0] == "stream"]
    assert synths == list(PS.WARM_SENTENCES) * 2 and "Alert: P1 is drinking from a cup." in synths and "P3: puts on a jacket" in synths
    assert streams == [fake_model([])._filler(32), PS.WARM_SENTENCES[0]] * 2      # a text long enough for every chunk size, and the Alert sentence; two passes
    assert calls.count("sync") == 2 and calls[-1] == "empty_cache"
    kinds = [c[0] if isinstance(c, tuple) else c for c in calls]
    assert max(i for i, k in enumerate(kinds) if k == "generate") < min(i for i, k in enumerate(kinds) if k == "synth")
    two = []
    m = fake_model(two)
    m.opts = PS.Speed(buckets=(32, 64))
    m._warm()
    assert [c[1] for c in two if isinstance(c, tuple) and c[0] == "generate"] == [64] * 4 + [32] * 4      # the static cache is allocated once, at its longest
    filler = fake_model([])._filler(32)
    assert len(filler.split()) <= 32 - 1 and len(filler) <= PS.PIECE_CHARS + 1 and filler.endswith(".")


def piece_model(tokens=lambda t: len(t.split())):
    m = fake_model([])
    m.rate, m.lock, m.compiled = 1000, threading.Lock(), True
    m.tok = lambda text, **k: SimpleNamespace(input_ids=[0] * tokens(text))
    m._fits = lambda piece: len(piece.split()) <= 3
    m._kwargs = lambda text, voice, bucket=None: {"text": text}
    for name in ("_generate", "synth", "stream"):      # the real ones (fake_model stubs them for the warm-up test)
        m.__dict__.pop(name, None)
    return m


def test_a_long_text_is_synthesised_piece_by_piece_with_a_gap_and_its_stats_are_kept():
    m = piece_model()

    def generate(kw, rec=None, **extra):
        rec.update(frames=10, prefill_ms=5.0, decode_ms=40.0, dac_ms=7.0, step_ms=4.0, slow_steps=0, compiles=0)
        return SimpleNamespace(float=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.ones(len(kw["text"].split()) * 100))))
    m._generate = generate
    audio = m.synth("One two. Three four five six seven.", "in_thoma")
    gap = int(PS.PIECE_GAP_S * 1000)
    assert m.pieces("One two. Three four five six seven.") == ["One two.", "Three four five", "six seven."]
    assert len(audio) == (200 + 300 + 200) + 2 * gap
    st = m.take_stats()
    assert (st["kind"], st["pieces"], st["prompt_tokens"], st["bucket"], st["compiled"], st["frames"]) == ("/tts", 3, [2, 3, 2], [32, 32, 32], True, 30)
    assert (st["prefill_ms"], st["decode_ms"], st["dac_ms"], st["slow_steps"], st["compiles"]) == (15.0, 120.0, 21.0, 0, 0) and st["server_ms"] >= 0 and "lock_ms" in st
    assert m.take_stats() is None      # taken once


def test_a_prompt_over_the_bucket_or_an_unwarmed_bucket_is_not_the_compiled_path():
    m = piece_model(tokens=lambda t: 40 if "long" in t else 10)
    assert m._piece_rec("short")["compiled"] is True and m._piece_rec("short")["bucket"] == 32
    with pytest.raises(ValueError):
        m._piece_rec("long text")      # 40 tokens: `split_pieces` never lets this through
    m.compiled = False
    assert m._piece_rec("short")["compiled"] is False      # eager fallback (the compile failed)
    m.compiled, m.opts = True, PS.Speed(buckets=(16, 32))
    assert m._piece_rec("short") == {"tokens": 10, "bucket": 16, "compiled": True}


def test_every_generation_runs_in_one_worker_thread_not_the_callers():
    """T218: CUDA-graph trees are thread-local: warm-up, /tts and /stream must generate in the same thread, whichever thread asks."""
    m = piece_model()
    seen = []

    def gen(kw, rec, extra, stop=None):
        seen.append(threading.current_thread())
        return SimpleNamespace(float=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.ones(100))))
    m._generate_here = gen
    m._fits = lambda piece: True
    callers = []

    def call():
        callers.append(threading.current_thread())
        m.synth("One two.", "in_thoma")
    for _ in range(3):      # three different caller threads (as three HTTP connections are)
        th = threading.Thread(target=call)
        th.start()
        th.join()
    m.synth("Three four.", "in_thoma")
    assert len({t.ident for t in seen}) == 1 and seen[0].name.startswith(PS.GEN_THREAD) and seen[0] not in callers and seen[0] is not threading.current_thread()
    assert m._executor().submit(lambda: m._on_worker(threading.current_thread)).result() is seen[0]      # asked on the worker itself: inline, no deadlock
    m._executor().shutdown()


def test_step_clock_splits_a_generation_into_prefill_decode_and_the_rest_and_finds_slow_steps():
    now = iter([10.0, 10.5, 10.504, 10.508, 10.512, 10.700, 10.704, 10.708])
    clock = PS.StepClock(clock=lambda: next(now))      # t0 = 10.0
    marks = []
    clock.mark = lambda: marks.append(1)
    for _ in range(7):
        assert clock(None, "scores") == "scores"      # the scores go through unchanged
    st = clock.stats(t_end=10.9)
    assert (st["frames"], st["prefill_ms"], st["decode_ms"], st["dac_ms"]) == (7, 500.0, 208.0, 192.0) and len(marks) == 7
    assert st["step_ms"] == 4.0 and st["slow_steps"] == 1      # one 188 ms step among 4 ms steps: a graph recorded again
    assert PS.StepClock(clock=lambda: 1.0).stats(t_end=1.2) == {"frames": 0, "prefill_ms": 0.0, "decode_ms": 0.0, "dac_ms": 200.0, "step_ms": 0.0, "slow_steps": 0}


def test_generate_marks_the_step_begin_per_call_and_passes_the_clock_as_a_logits_processor():
    m = piece_model()
    marks, seen = [], []
    m.torch = SimpleNamespace(compiler=SimpleNamespace(cudagraph_mark_step_begin=lambda: marks.append(1)), manual_seed=lambda s: seen.append(("seed", s)),
                              _dynamo=SimpleNamespace(utils=SimpleNamespace(counters={"stats": {"unique_graphs": 3}})))

    def generate(**kw):
        seen.append(sorted(kw))
        for p in kw["logits_processor"]:
            p(None, None)
            p(None, None)
        return "out"
    m.model = SimpleNamespace(generate=generate)
    for marks_mode, expected in (("call", 1), ("step", 3), ("off", 0)):      # "step": one at the start and one after each of the 2 steps
        marks.clear()
        m.opts = PS.Speed(step_marks=marks_mode)
        rec = {}
        assert m._generate({"input_ids": 1}, rec=rec, streamer="s") == "out"
        assert len(marks) == expected and rec["frames"] == 2 and rec["compiles"] == 0
    assert ("seed", PS.SEED) in seen and ["do_sample", "input_ids", "logits_processor", "max_new_tokens", "streamer"] in seen
    m.torch = SimpleNamespace(manual_seed=lambda s: None)      # a torch without torch.compiler / dynamo counters: no mark, no compile count
    m.opts = PS.Speed()
    rec = {}
    m._generate({"input_ids": 1}, rec=rec)
    assert rec["compiles"] == 0 and rec["frames"] == 2
    m._executor().shutdown()


def test_the_stats_line_and_the_request_stats_name_every_part_of_a_request():
    recs = [{"tokens": 12, "bucket": 32, "compiled": True, "frames": 300, "prefill_ms": 40.0, "decode_ms": 1400.0, "dac_ms": 60.0, "step_ms": 4.6, "slow_steps": 0,
             "compiles": 0, "first_chunk_ms": 310.0, "first_decode_at_ms": 250.0, "first_decode_ms": 30.0, "chunks": 4}]
    st = PS.request_stats("/stream", "Alert: P1 is drinking from a cup.", ["Alert: P1 is drinking from a cup."], recs, 1.0, now=2.5)
    assert st["server_ms"] == 1500.0 and st["prompt_tokens"] == [12] and st["bucket"] == [32] and st["compiled"] is True and st["first_chunk_ms"] == 310.0
    line = PS.stats_line("/stream", st | {"http_ms": 3.0})
    for part in ("pieces=1", "tokens=[12]", "bucket=[32]", "compiled=True", "prefill=40ms", "decode=1400ms", "dac=60ms", "http=3ms", "first_chunk=310ms", "chars=33 text#="):
        assert part in line, part
    assert "Alert" not in line and "drinking" not in line      # T245 (C-30): the length and a hash, never the words
    assert PS.text_tag("Alert: P1 is drinking from a cup.") == PS.text_tag("Alert: P1 is drinking from a cup.") != PS.text_tag("other")
    assert PS.request_stats("/tts", "x", [], [], 0.0, now=0.1)["compiled"] is False      # nothing generated: not the compiled path


def test_c74_parler_allocator_is_capped_after_its_warm_up():
    import types as _t

    class Cuda:
        fraction = None

        def is_available(self):
            return True

        def get_device_properties(self, i):
            return _t.SimpleNamespace(total_memory=40 * 2**30)

        def memory_reserved(self):
            return 3 * 2**30

        def set_per_process_memory_fraction(self, f):
            Cuda.fraction = f
    torch, lines = _t.SimpleNamespace(cuda=Cuda()), []
    assert PS.cap_memory(torch, env={}, say=lambda m, **k: lines.append(m)) == 3.5 and Cuda.fraction == round(3.5 / 40, 4)
    assert PS.cap_memory(torch, env={"LV_PARLER_GROWTH_GIB": "1"}, say=lambda m, **k: lines.append(m)) == 4.0
    assert PS.cap_memory(torch, env={"LV_PARLER_GPU_CAP": "0"}, say=lambda m, **k: lines.append(m)) is None and "not capped" in lines[-1]
    src = pathlib.Path(PS.__file__).read_text()
    assert src.index("self.warm_s = time.time() - t1") < src.index("self.cap_gib = cap_memory(torch")


def fake_parler_tts(monkeypatch, torch):
    """`parler_tts.ParlerTTSStreamer` with the interface PS relies on: 2 codebooks, 10 samples a frame, the delay pattern makes the audio of n
    frames (n - 2) frames long, `stride` 128 samples (12.8 frames: the real one is 6,570 samples = 12.8 frames), a queue that the consumer iterates. -> (model with `_streamer`, list of (frames, samples) per chunk)."""
    import queue
    sent = []

    class Base:
        def __init__(self, model, device=None, play_steps=10, stride=None, timeout=None):
            self.decoder = SimpleNamespace(num_codebooks=2)
            self.play_steps, self.stride, self.token_cache, self.to_yield = play_steps, 128, None, 0
            self.q = queue.Queue()

        def apply_delay_pattern_mask(self, cache):
            return np.arange((cache.shape[-1] - 2) * 10, dtype=np.float32)

        def on_finalized_audio(self, audio, stream_end=False):
            sent.append((self.token_cache.shape[-1], len(audio)))
            self.q.put(audio)
            if stream_end:
                self.q.put(None)

        def end(self):
            self.on_finalized_audio(self.apply_delay_pattern_mask(self.token_cache)[self.to_yield:], stream_end=True)

        def __iter__(self):
            return self

        def __next__(self):
            v = self.q.get(timeout=10)
            if v is None:
                raise StopIteration
            return v
    monkeypatch.setitem(__import__("sys").modules, "parler_tts", SimpleNamespace(ParlerTTSStreamer=Base))
    m = object.__new__(PS.ParlerModel)
    m.torch, m.device = torch, "cpu"
    m.model = SimpleNamespace(audio_encoder=SimpleNamespace(config=SimpleNamespace(frame_rate=86, sampling_rate=860)))
    return m, sent


def token(torch, n):
    return torch.zeros(2, 1, dtype=torch.long) if n == 1 else torch.zeros(2, dtype=torch.long)      # the first put is the start token (parler-tts)


def test_the_streamer_sends_a_small_first_chunk_then_larger_ones(monkeypatch):
    torch = pytest.importorskip("torch")
    m, sent = fake_parler_tts(monkeypatch, torch)
    streamer = m._streamer()
    first, second, third = (max(1, int(86 * s)) for s in PS.STREAM_CHUNKS_S)
    for n in range(1, first + 15 + second + 2 * third + 10):
        streamer.put(token(torch, n))
    # the first chunk is due when 0.25 s of audio is decoded beyond the held-back overlap: first + the 2 delay frames + the 13 frames of the stride
    assert [n for n, _ in sent] == [first + 15, first + 15 + second, first + 15 + second + third, first + 15 + second + 2 * third]
    assert first * 10 <= sent[0][1] < (first + 1) * 10 and all(k > 0 for _, k in sent)      # 0.25 s of audio in the first chunk, no empty chunk
    assert sum(k for _, k in sent) == (sent[-1][0] - 2) * 10 - 128     # the overlap (stride) is held back, nothing is repeated or lost


def test_the_streamer_waits_for_the_next_frame_when_the_decode_has_nothing_final_to_send(monkeypatch):
    torch = pytest.importorskip("torch")
    m, sent = fake_parler_tts(monkeypatch, torch)
    m.opts = PS.Speed(stream_chunks_s=(0.02, 0.5))      # 1 frame: the audio is shorter than the delay and the stride at the first decode
    streamer = m._streamer()
    for n in range(1, 30):
        streamer.put(token(torch, n))
    assert sent and all(k > 0 for _, k in sent) and sent[0][0] <= 16     # no negative to_yield, no empty chunk, the first sound after the first frames


def test_stream_yields_the_first_chunk_while_the_model_is_still_generating(monkeypatch):
    """T217: a fake model that records when each frame is generated and when each chunk reaches the consumer: the first chunk (0.25 s of audio) is
    yielded within a few frames of being decodable, long before the generation ends."""
    torch = pytest.importorskip("torch")
    m, _ = fake_parler_tts(monkeypatch, torch)
    m.lock, m.rate, m.opts = threading.Lock(), 860, PS.Speed()
    m.pieces = lambda text: [text]
    m._kwargs = lambda text, voice, bucket=None: {}
    m.tok = lambda text, **k: SimpleNamespace(input_ids=text.split())
    m._trim = lambda: None
    frames, events, threads = 200, [], []

    def generate(kw, rec=None, streamer=None):
        threads.append(threading.current_thread().name)
        for n in range(1, frames + 1):
            time.sleep(0.003)      # one decoder step
            events.append(("frame", n))
            streamer.put(token(torch, n))
        streamer.end()
    m._generate = generate
    sizes = []
    for chunk in m.stream("Alert: P1 is drinking from a cup.", "in_thoma"):
        events.append(("chunk", len(chunk)))
        sizes.append(len(chunk))
    first_chunk_at = next(i for i, e in enumerate(events) if e[0] == "chunk")
    frames_before = sum(1 for e in events[:first_chunk_at] if e[0] == "frame")
    assert frames_before < 21 + 15 + 20 and first_chunk_at < len(events) - 10      # decodable at frame 36; the consumer is at most a few frames late
    assert sizes[0] >= 210 and sum(sizes) == (frames - 2) * 10      # 0.25 s first, all the audio in the end
    assert threads[0].startswith(PS.GEN_THREAD)      # T218: the generation thread, not a thread made for this stream
    st = m.take_stats()      # T218: where the time to the first chunk went
    assert st["kind"] == "/stream" and st["chunks"] >= 3 and 0 < st["first_decode_at_ms"] <= st["first_chunk_ms"] <= st["server_ms"] and st["first_decode_ms"] >= 0
    assert st["first_decode_frames"] == 21 + 15 and st["chunk_dac_ms"] >= st["first_decode_ms"] and st["prompt_tokens"] == [7] and st["lock_ms"] >= 0
    m._executor().shutdown()


def test_parler_env_has_the_persistent_compile_caches_only_with_a_folder():
    assert "TORCHINDUCTOR_CACHE_DIR" not in T.parler_env({}) and T.parler_env({})["HF_HUB_OFFLINE"] == "1"
    e = T.parler_env({"LV_PARLER_CACHE_DIR": "/vol/cache/parler"})
    assert e["TORCHINDUCTOR_CACHE_DIR"] == "/vol/cache/parler/inductor" and e["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1" and e["TRITON_CACHE_DIR"] == "/vol/cache/parler/triton"


def test_the_process_keeps_its_stderr_in_a_file_for_the_recompile_count(tmp_path):
    seen = []

    class Proc:
        def __init__(self, cmd, **kw):
            seen.append(kw)
            kw["stderr"].write(b"before\n")
            kw["stderr"].flush()

        def poll(self): return 0
    path = str(tmp_path / "err.txt")
    p = T.ParlerProcess(popen=Proc, say=quiet, stderr_path=path).start()
    mark = p.stderr_size()
    assert mark == 7 and seen[0]["stderr"] is not None
    seen[0]["stderr"].write(b"Recompiling function forward\n")
    seen[0]["stderr"].flush()
    assert p.stderr_since(mark) == "Recompiling function forward\n" and p.stderr_since(0).startswith("before")
    p.stop()
    assert p._stderr is None and T.ParlerProcess(popen=Proc, say=quiet).stderr_since(0) == ""


def test_the_service_does_not_wait_for_parler_and_psi_speaks_until_it_is_ready(server, monkeypatch):
    """T216: `load_tts` with the real starter returns while Parler compiles; Psi speaks; when /health says ready the pre-synthesis is kicked."""
    srv, base = server(None, ready=False)
    model = FakeModel()

    class Proc:
        def __init__(self, **kw):
            self.port, self.url = int(base.rsplit(":", 1)[1]), base
            self.proc = SimpleNamespace(poll=lambda: None)

        def start(self): return self
        def alive(self): return True
        def stop(self): pass

        def wait_ready(self, client, timeout_s=0, sleep=time.sleep, clock=time.monotonic):
            while not client.ready():
                sleep(0.01)
            return True
    monkeypatch.setattr(T, "ParlerProcess", Proc)
    lines = []
    t0 = time.monotonic()
    s = T.load_tts({"LV_PARLER_CACHE_DIR": "/vol/cache/parler"}, say=lambda m, **k: lines.append(m), engine_factory=FakeKokoro)
    assert time.monotonic() - t0 < 5 and isinstance(s.engine, T.HybridEngine) and not any("Parler server ready" in m for m in lines)
    s.engine.parler.health_ttl_s = 0.0
    assert read_wav(s.synth("Alert: P1 is drinking.", "in_thoma"))["rate"] == T.RATE and s.engine.stats["fallback"] >= 1      # Psi, at once
    assert not s.cached("Alert: P1 is drinking.", "in_thoma")      # a Psi voice is not cached under Thoma's key
    kicks = []
    s.presynth.kick = lambda: kicks.append(1)
    srv.engine = model      # the compile finished
    deadline = time.monotonic() + 5
    while not kicks and time.monotonic() < deadline:
        time.sleep(0.02)
    assert kicks == [1] and any("Parler server ready" in m for m in lines)
    s.close()


def test_presynth_queues_each_rules_spoken_sentence_only_and_keeps_them_over_a_camera_switch(server):
    # T251 (T244 left it): an everyone rule's alert has no person, so its one spoken sentence is "Someone is ..."; the per-person forms
    # ("P1 is waving") and "everyone is waving" were made ahead but never spoken
    model = FakeModel()
    _, base = server(model)
    _, _, synth = hybrid(base)
    system = make_system()
    system.loop.items = [SimpleNamespace(label="waving", scope="everyone", question="q"), SimpleNamespace(label="drinking", scope="P2", question="q")]
    live = make_app(synth, system).state.live
    people = {"P1": 1, "P3": 3}
    live.labels.visible = lambda: dict(people)
    texts = live.likely_alert_texts()
    assert texts == ["Someone is waving", "P2 is drinking"]
    pre = T.PreSynth(synth, live.likely_alert_texts, log=quiet)
    assert {t for _, t in pre.pending()} == set(texts)
    while pre.pending():
        assert pre.step() > 0
    assert all(synth.cached(t, "in_thoma") for t in texts)
    before = len(model.calls)
    people.clear()      # the camera was switched: other people (or none) are in view
    people["P7"] = 7
    assert not list(pre.pending())      # nothing new to make: the sentences do not depend on who is in view
    assert all(synth.cached(t, "in_thoma") for t in texts)
    t0 = time.perf_counter()
    synth.synth("Someone is waving")
    assert time.perf_counter() - t0 < 0.1 and len(model.calls) == before      # and plays at once


# ------------------------------------------------------------------------------------------------ T218 revision 1: CPU, fallback, lock
def test_the_parler_child_gets_cpu_limits_for_its_compile_and_runs_nice(monkeypatch):
    e = T.parler_env({})
    assert e["TORCHINDUCTOR_COMPILE_THREADS"] == "2" and e["OMP_NUM_THREADS"] == "1" and e["MKL_NUM_THREADS"] == "1" and e["LV_PARLER_NICE"] == "10"
    o = T.parler_env({"LV_PARLER_COMPILE_THREADS": "1", "LV_PARLER_OMP_THREADS": "2", "LV_PARLER_NICE": "5"})
    assert (o["TORCHINDUCTOR_COMPILE_THREADS"], o["OMP_NUM_THREADS"], o["LV_PARLER_NICE"]) == ("1", "2", "5")
    calls, lines = [], []
    monkeypatch.setattr(PS.os, "nice", lambda n: calls.append(n) or 10 + n)
    for k in ("TORCHINDUCTOR_COMPILE_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "2")      # restored after the test: `lower_priority` sets them (T222)
    monkeypatch.setenv("LV_PARLER_NICE", "10")
    assert PS.lower_priority(lambda m, **k: lines.append(m)) == 29 and calls == [19] and "nice 29" in lines[0]      # T222: the warm-up runs at 19
    assert PS.os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "1" and PS.os.environ["OMP_NUM_THREADS"] == "1"
    monkeypatch.setenv("LV_PARLER_NICE", "0")
    calls.clear()
    assert PS.lower_priority(quiet) == 10 and calls == [0]      # unset or 0: unchanged (os.nice(0) only reads it)

    def refuse(n):
        raise PermissionError("no")
    monkeypatch.setattr(PS.os, "nice", refuse)
    monkeypatch.setenv("LV_PARLER_NICE", "10")
    assert PS.lower_priority(quiet) is None and PS.cpu_limits()["nice"] is None
    assert {"compile_threads", "omp_threads", "cpus"} <= set(PS.cpu_limits())


def test_a_ready_check_never_waits_for_a_server_that_is_busy_compiling():
    """T218 (M143: /api/tts first byte 2.6-3.0 s): with a poller `ready()` answers from the last /health at once."""
    c = T.ParlerEngine("http://127.0.0.1:1", poll_s=0.05)
    c._fetch = lambda: (time.sleep(0.6), {"ready": True})[1]      # the starved server answers after 0.6 s
    t0 = time.perf_counter()
    assert c.ready() is False and time.perf_counter() - t0 < 0.2      # not ready (yet): Psi speaks at once
    for _ in range(100):
        if c.ready():
            break
        time.sleep(0.05)
    assert c.ready() is True and c.health(fresh=False)["ready"] is True
    p = T.ParlerProcess(popen=lambda *a, **k: SimpleNamespace(poll=lambda: None), say=quiet)
    p.proc = SimpleNamespace(poll=lambda: None)
    assert p.wait_ready(c, 5, sleep=lambda s: None) is True      # the poller's answer is read, not reset
    c.close()
    assert c._stop.is_set()


def test_the_wait_before_psi_is_the_measured_time_not_a_fixed_second_and_a_half():
    parler = T.ParlerEngine("http://127.0.0.1:1", health_ttl_s=0.0)
    eng = T.HybridEngine(parler, FakeKokoro(), log=quiet)
    assert eng.budget("stream") == T.FIRST_AUDIO_S and eng.budget("stream", 0.7) == 0.7      # nothing measured: the cap; a caller's budget as it is
    parler._health = (0.0, {"ready": True, "first_chunk_ms": 300.0, "synth_ms": 900.0})      # what the server measured at its warm-up
    assert eng.budget("stream") == pytest.approx(0.3 * T.FIRST_MARGIN + T.FIRST_SLACK_S) and eng.budget("tts") == T.FIRST_AUDIO_S      # 0.8 s; 2.0 s capped to 1.5
    parler._health = (0.0, {"ready": True, "first_chunk_ms": 60.0})
    assert eng.budget("stream") == T.FIRST_MIN_S      # a very fast one still gets a floor
    eng.seen["stream"].extend([500.0, 520.0])
    assert eng.budget("stream") == T.FIRST_MIN_S      # two samples are not enough: still the server's figure
    eng.seen["stream"].append(510.0)
    assert eng.budget("stream") == pytest.approx(0.51 * T.FIRST_MARGIN + T.FIRST_SLACK_S)      # our own median now
    eng.seen["stream"].extend([5000.0] * 20)      # a slow Parler: capped
    assert eng.budget("stream") == T.FIRST_AUDIO_S


def test_the_engine_records_its_own_first_chunk_times_from_real_answers(server):
    _, base = server(FakeModel())
    _, eng, synth = hybrid(base)
    for i in range(3):
        _rate, chunks = synth.stream(f"Alert {i}.")
        list(chunks)
    synth.synth("Someone is waving.")
    assert len(eng.seen["stream"]) == 3 and len(eng.seen["tts"]) == 1 and all(x > 0 for x in eng.seen["stream"])


def test_pre_synthesis_asks_for_the_lock_again_and_a_spoken_request_does_not():
    """T218: "the GPU lock was not free in time" must not fail a pre-synthesis; a spoken request still falls back to Psi when its budget is gone."""
    tries = []

    class Hold:
        def __init__(self, got): self.got = got
        def __enter__(self): return self.got
        def __exit__(self, *a): pass

    class Parler:
        def ready(self): return True
        def mark_failed(self): pass
        def synth(self, text, voice, background=False): return np.zeros(100, dtype=np.float32), 1000

    def hold(budget):
        tries.append(budget)
        return Hold(len(tries) >= 4)      # free at the fourth try
    eng = T.HybridEngine(Parler(), FakeKokoro(), hold=hold, log=quiet)
    audio, _rate = eng._job(("in_thoma", "P1 is waving"), None)      # pre-synthesis
    assert len(audio) == 100 and tries == [None] * 4 and ("in_thoma", "P1 is waving") in eng.audio
    tries.clear()
    with pytest.raises(T.ParlerError, match="lock was not free"):
        eng._job(("in_thoma", "P2 is waving"), 0.1)      # spoken: one try, then Psi
    assert tries == [0.1]
    busy = T.HybridEngine(Parler(), FakeKokoro(), hold=lambda b: Hold(False), log=quiet)
    busy._closed = True      # the service is shutting down: a pre-synthesis stops asking
    with pytest.raises(T.ParlerError):
        busy._job(("in_thoma", "x"), None)
    assert modal_live.PARLER_HOLD_S >= 30.0 and T.PRESYNTH_LOCK_S >= 300.0


def test_the_warm_up_keeps_what_a_warm_request_costs_for_the_clients_wait():
    m = fake_model([])
    answers = iter([{"server_ms": 800.0}] * 4 + [{"first_chunk_ms": 400.0}] * 2 + [{"server_ms": 900.0}] * 4 + [{"first_chunk_ms": 350.0}, {"first_chunk_ms": 250.0}])
    m.take_stats = lambda: next(answers)
    m._warm()
    assert m.synth_ms == 900.0 and m.first_chunk_ms == 250.0      # the second pass; the long filler text is left out of the first-chunk figure
