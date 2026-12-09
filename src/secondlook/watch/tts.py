"""T208, T210: spoken output from the server instead of the browser's speechSynthesis. `Synth.synth(text, voice) -> WAV bytes` (16-bit
mono) for GET /api/tts of live_server; `Synth.stream(text, voice)` -> (rate, float32 chunks) for GET /api/tts_stream.

T210: the default voice is `in_thoma` (Indic Parler-TTS, speaker Thoma, Indian English, 44.1 kHz): `ParlerEngine` is the client of
`parler_server.py`, a process of its own venv that the container starts (`ParlerProcess`). Kokoro-82M (24 kHz, T208) stays as the
fallback voice: `HybridEngine` speaks a sentence with Psi (`hm_psi`) when Parler is not ready, errors, is not free within the budget, or
would make the user wait more than FIRST_AUDIO_S for the first audio; a text that fell back is NOT cached under the Thoma key, and a
Parler result that arrives late is kept for the next request. `PreSynth` renders the likely alert sentences of the rules and people
in the background (lowest priority, only when no spoken request is waiting and the GPU lock is free) so real alerts play from the cache.
`LV_TTS_ENGINE=kokoro` keeps Kokoro only; `LV_TTS=0` turns all of it off.

GPU lock (T220, replaces the T210 choice): Parler runs in its own process and does NOT take the in-process `ModelGate` (`parler_gate_on`
is off unless `LV_PARLER_GATE=1`). With the lock (T210) a generation held it for a whole sentence (M145: tts holds p50 1,026 ms, max 1,698 ms)
and a confirm that arrived meanwhile waited for it (up to 1,695 ms: one alert took 1.87 s instead of 0.14 s); the gate cannot preempt.
Slicing the generation (give the lock back between slices) would need the Parler server to hold a generation's state across requests and
would still make a confirm wait for a slice; running Parler outside the lock makes the confirm wait caused by speech zero by construction and
leaves live replies at their own speed (first audio is Parler's own time, no queue). The price is that the two processes share the GPU
concurrently (the driver time-slices them): a confirm may run slower while a sentence is generated. That is for the GPU run to measure
("confirm_behind_tts" in the GPU lock queue waits line is the confirm wait that speech caused; it stays absent or 0 without the lock).
Pre-synthesis also stands back while a confirm is in flight (`PreSynth.defer`). Kokoro never takes the lock (tiny; T208).
Each Kokoro or Parler call logs its milliseconds. No audio of a person is involved: the texts are the product's own sentences.
"""
from __future__ import annotations

import collections
import collections.abc
import concurrent.futures
import contextlib
import functools
import io
import itertools
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import wave

import numpy as np

from secondlook.watch import parler_server as PS  # T221: its PriorityGate
from secondlook.watch.engines import is_cuda_error  # T236

RATE = 24000                         # Hz: Kokoro's output
MAX_CHARS = 300                      # longer texts are refused (the route answers 422)
CACHE_SIZE = 256                     # texts kept (voice + text -> WAV)
GAP_S = 0.12                         # silence between two sentences
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_DIR = "/opt/kokoro"           # the weights, fetched when the image is built (the HF cache of the container is a Volume)
KOKORO_VOICES = ("hm_psi", "hf_alpha", "af_heart", "am_michael", "bf_emma", "bm_george")      # T209: Indian (h*, English text), American, British
PARLER_VOICES = ("in_thoma",)        # T210: Indic Parler-TTS, speaker Thoma (the description is in parler_server.VOICES)
VOICES = PARLER_VOICES + KOKORO_VOICES
PIPE_LANG = {"h": "a"}               # T209: pipeline of a voice = its first letter, except the Indian voices (English, not Hindi G2P)
DEFAULT_VOICE = PARLER_VOICES[0]
FALLBACK_VOICE = "hm_psi"            # T210: Psi speaks what Thoma cannot (and Kokoro-only mode speaks Thoma's requests with it)
FIRST_AUDIO_S = 1.5                  # T210: a request that Parler cannot answer in this long is spoken by Psi (T218: the cap; see `HybridEngine.budget`)
FIRST_MARGIN, FIRST_SLACK_S, FIRST_MIN_S, FIRST_SAMPLES = 2.0, 0.2, 0.4, 3      # T218: the wait = margin x the measured time + slack, at least FIRST_MIN_S; FIRST_SAMPLES to trust our own
PRESYNTH_LOCK_S = 600.0              # T218: pre-synthesis keeps asking for the GPU lock this long (it is on nobody's critical path) before it gives up
PARLER_POLL_S = 1.0                  # T218: the client asks /health from its own thread this often (a request never waits for it)
COMPILE_THREADS, OMP_THREADS, PARLER_NICE = 2, 1, 10      # T218: the Parler child's CPU limits while it compiles (M143: the web server starved)
PARLER_ENGINES = ("parler", "kokoro")
PARLER_PY = "/opt/parler/bin/python"            # T210: the python of the Parler venv (scripts/modal_live.py builds it)
PARLER_HF = "/opt/parler-hf"                    # T210: the Parler weights, fetched when the image is built
PARLER_SERVER = pathlib.Path(__file__).with_name("parler_server.py")
PARLER_LOAD_S = 600.0                # the watcher waits this long for the Parler process (load 27.6 s + the compile warm-up of every bucket; T216: the service does not wait)
COOLDOWN_S = 5.0                     # after an error Parler is skipped (Psi speaks at once) this long
PARLER_CUDA_PAUSE_S = 60.0           # T236: after a CUDA error (out of memory, CUBLAS) this long instead
PRESYNTH_MAX = 64                    # sentences waiting for pre-synthesis
PRESYNTH_POLL_S = 2.0                # the rules and people are looked at again this often
WARMUP_TEXT = "Ready."
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


class TtsError(ValueError):
    """A request that cannot be served; the message is shown in the JSON error of the route."""


def tts_enabled(env) -> bool:
    """`LV_TTS=0` (or off / false / no) turns the server voice off; unset or empty means on."""
    return (env.get("LV_TTS") or "").strip().lower() not in ("0", "off", "false", "no")


def split_sentences(text: str) -> list[str]:
    """Sentences at . ! ? followed by a space, and at line breaks; empty pieces dropped, no sentence is cut inside."""
    return [s.strip() for s in _SENTENCE_END.split(text or "") if s and s.strip()]


def tts_engine(env) -> str:
    """T210: `LV_TTS_ENGINE` = parler (default) | kokoro."""
    e = (env.get("LV_TTS_ENGINE") or "").strip().lower() or PARLER_ENGINES[0]
    if e not in PARLER_ENGINES:
        raise ValueError(f"LV_TTS_ENGINE {e!r}: choose from {', '.join(PARLER_ENGINES)}")
    return e


def parler_gate_on(env) -> bool:
    """T220: Parler runs OUTSIDE the GPU lock of the confirm stack (default); `LV_PARLER_GATE=1` (or on / true / yes) puts it back inside, at the
    lowest priority (T210). Inside, a generation of about a second held the lock and a confirm waited for it (M145: up to 1,695 ms)."""
    return (env.get("LV_PARLER_GATE") or "").strip().lower() in ("1", "on", "true", "yes")


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Linear resampling of mono float32 samples (only a fallback sentence next to a Parler one is resampled)."""
    x = np.asarray(x, dtype=np.float32)
    if src == dst or len(x) == 0:
        return x
    n = max(1, round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def wav_samples(wav: bytes) -> tuple[np.ndarray, int]:
    """16-bit mono WAV bytes -> (float32 samples, rate)."""
    with wave.open(io.BytesIO(wav)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32767.0, f.getframerate()


def clean_voice(voice: str | None) -> str:
    v = (voice or "").strip() or DEFAULT_VOICE
    if v not in VOICES:
        raise TtsError(f"unknown voice {v!r}: choose from {', '.join(VOICES)}")
    return v


def clean_text(text: str | None) -> str:
    t = " ".join((text or "").split())
    if not t:
        raise TtsError("no text")
    if len(t) > MAX_CHARS:
        raise TtsError(f"text is {len(t)} characters; at most {MAX_CHARS}")
    if not re.search(r"\w", t):
        raise TtsError("no words to say")
    return t


def wav_bytes(samples: np.ndarray, rate: int = RATE) -> bytes:
    """float32 samples in [-1, 1] -> a 16-bit mono WAV file."""
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())
    return buf.getvalue()


class KokoroEngine:
    """Kokoro-82M through the `kokoro` package; the weights and voices are read from `root` (no network). Needs the image of
    scripts/modal_live.py (`kokoro`, espeak-ng); never imported on the laptop (tests use a fake engine).

    T322 (audit F15): `synth` runs one text at a time, its CUDA-to-CPU recovery included (`run_lock`, one per class: the process holds one
    Kokoro): `Synth.stream` and `HybridEngine`'s fallback reach it outside `Synth.run_lock`, and a recovery that clears `pipes` while another
    thread is inside `_synth` broke that thread's sentence."""

    run_lock = threading.RLock()

    def __init__(self, device: str | None = None, root: str = KOKORO_DIR) -> None:
        import torch
        self.root = root
        self._load(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _load(self, device: str) -> None:
        from kokoro import KModel, KPipeline
        root = self.root
        self.device = device
        self.model = KModel(repo_id=KOKORO_REPO, config=f"{root}/config.json", model=f"{root}/kokoro-v1_0.pth").to(self.device).eval()
        self.pipes = {lang: KPipeline(lang_code=lang, repo_id=KOKORO_REPO, model=self.model) for lang in ("a", "b")}

    def synth(self, text: str, voice: str) -> np.ndarray:
        """T236: a CUDA error on the GPU (24 Nov: CUBLAS_STATUS_ALLOC_FAILED on every sentence once the card was full) moves Kokoro to the
        CPU for good and speaks the sentence there; a second failure raises (the page then uses the browser's voice). T322: under `run_lock`."""
        with self.run_lock:
            try:
                return self._synth(text, voice)
            except Exception as e:
                if self.device == "cpu" or not is_cuda_error(e):
                    raise
                print(f"[lv-live] tts: Kokoro on {self.device} failed ({type(e).__name__}: {e}); it speaks on the CPU from now on", flush=True)
                self.pipes, self.model = {}, None
                self._load("cpu")
                return self._synth(text, voice)

    def _synth(self, text: str, voice: str) -> np.ndarray:
        """One sentence -> float32 samples at RATE. A Parler voice (T210: `LV_TTS_ENGINE=kokoro`, or the fallback) is spoken as Psi."""
        voice = FALLBACK_VOICE if voice in PARLER_VOICES else voice
        pipe = self.pipes[PIPE_LANG.get(voice[0], voice[0])]
        parts = [np.asarray(a.detach().cpu() if hasattr(a, "detach") else a, dtype=np.float32)
                 for _, _, a in pipe(text, voice=f"{self.root}/voices/{voice}.pt", speed=1.0) if a is not None]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        self.pipes, self.model = {}, None


class ParlerError(RuntimeError):
    """The Parler process is not ready, failed, or answered nonsense; the caller falls back to Kokoro."""


class ParlerPreempted(ParlerError):
    """T221: the Parler server stopped a background request because a live one was waiting (HTTP 409); the caller asks again later."""


class ParlerEngine:
    """T210: client of parler_server.py (HTTP on 127.0.0.1). `synth(text, voice) -> (float32 samples, rate)`; `stream(text, voice) ->
    (rate, iterator of float32 chunks)` (returns after the server started to answer, i.e. after the first chunk was produced). `ready()` is
    the server's /health, asked at most every `health_ttl_s`, and False for COOLDOWN_S after an error."""

    def __init__(self, base_url: str, timeout_s: float = 60.0, health_ttl_s: float = 1.0, clock=time.monotonic, poll_s: float = 0.0) -> None:
        import httpx
        self.httpx, self.base_url, self.clock, self.health_ttl_s, self.poll_s = httpx, base_url.rstrip("/"), clock, health_ttl_s, poll_s
        self.client = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout_s, connect=2.0))
        self._health: tuple[float, dict | None] = (-1e9, None)
        self._down_until = -1e9
        self.last_stats: dict | None = None      # T218: the server's X-Stats of the last /tts answer (tokens, bucket, pieces, compiled path, prefill/decode/DAC/HTTP ms)
        self._stop = threading.Event()
        self._poller: threading.Thread | None = None

    def _fetch(self) -> dict | None:
        try:
            r = self.client.get("/health", timeout=2.0)
            return r.json() if r.status_code == 200 else None
        except (self.httpx.HTTPError, ValueError):
            return None

    def _poll(self) -> None:
        while not self._stop.is_set():
            self._health = (self.clock(), self._fetch())
            self._stop.wait(self.poll_s)

    def health(self, fresh: bool = False) -> dict | None:
        """T218: with `poll_s` > 0 a thread asks /health every `poll_s` seconds and this returns its last answer at once (None before the first): a
        request never waits for a server whose CPU is taken by its own compile (M143: 2 s of waiting before Psi). `fresh` asks now."""
        if self.poll_s > 0 and not fresh:
            if self._poller is None:
                self._poller = threading.Thread(target=self._poll, name="parler-health", daemon=True)
                self._poller.start()
            return self._health[1]
        now = self.clock()
        if not fresh and now - self._health[0] < self.health_ttl_s:
            return self._health[1]
        info = self._fetch()
        self._health = (now, info)
        return info

    def measured_ms(self, kind: str) -> float | None:
        """T218: the server's own measurement of a warm request (from /health, taken at its warm-up): "stream" = the first chunk, else the whole sentence."""
        v = ((self._health[1] or {}).get("first_chunk_ms" if kind == "stream" else "synth_ms"))
        return float(v) if isinstance(v, int | float) and v > 0 else None

    def ready(self) -> bool:
        if self.clock() < self._down_until:
            return False
        h = self.health()
        return bool(h and h.get("ready"))

    def mark_failed(self) -> None:
        self._down_until = self.clock() + COOLDOWN_S

    def pause(self, seconds: float = PARLER_CUDA_PAUSE_S) -> None:
        """T236: after a CUDA error Parler is left alone this long (Psi speaks), then tried again: not one failed request per sentence.
        T245 (C-37): each one is also counted (`cuda_errors`, their times) for the supervisor's restart rule."""
        self._down_until = max(self._down_until, self.clock() + seconds)
        self.cuda_errors.append(self.clock())

    @property
    def cuda_errors(self) -> collections.deque:
        d = self.__dict__.get("_cuda_errors")
        if d is None:
            d = self._cuda_errors = collections.deque(maxlen=32)
        return d

    def retarget(self, base_url: str) -> None:
        """T245 (C-37): a restarted server listens on a new port: a new HTTP client for it, its health and error counts forgotten."""
        old = self.client
        self.base_url = base_url.rstrip("/")
        self.client = self.httpx.Client(base_url=self.base_url, timeout=old.timeout)
        self._health, self._down_until = (-1e9, None), -1e9
        self.cuda_errors.clear()
        with contextlib.suppress(Exception):
            old.close()

    def synth(self, text: str, voice: str, background: bool = False) -> tuple[np.ndarray, int]:
        """`background` (T221, pre-synthesis): the server serves it after every live request and stops it when one arrives (ParlerPreempted)."""
        try:
            r = self.client.post("/tts", json={"text": text, "voice": voice, **({"background": True} if background else {})})
        except self.httpx.HTTPError as e:
            raise ParlerError(f"{type(e).__name__}: {e}") from e
        if r.status_code == 409:
            raise ParlerPreempted("preempted by a live request")
        if r.status_code != 200:
            raise ParlerError(f"HTTP {r.status_code}: {r.text[:200]}")
        self.last_stats = _stats_header(r.headers.get("X-Stats"))
        try:
            return wav_samples(r.content)
        except (wave.Error, EOFError) as e:
            raise ParlerError(f"bad WAV: {e}") from e

    def stream(self, text: str, voice: str) -> tuple[int, collections.abc.Iterator[np.ndarray]]:
        try:
            resp = self.client.send(self.client.build_request("POST", "/stream", json={"text": text, "voice": voice}), stream=True)
        except self.httpx.HTTPError as e:
            raise ParlerError(f"{type(e).__name__}: {e}") from e
        if resp.status_code != 200:
            body = resp.read()[:200]
            resp.close()
            raise ParlerError(f"HTTP {resp.status_code}: {body!r}")
        rate = int(resp.headers.get("X-Sample-Rate") or 0)
        if rate <= 0:
            resp.close()
            raise ParlerError("no X-Sample-Rate")

        def chunks():
            carry = b""
            try:
                for data in resp.iter_bytes():
                    data = carry + data
                    n = len(data) - len(data) % 2
                    carry = data[n:]
                    if n:
                        yield np.frombuffer(data[:n], dtype="<i2").astype(np.float32) / 32767.0
            except self.httpx.HTTPError as e:
                raise ParlerError(f"stream broke: {type(e).__name__}: {e}") from e
            finally:
                resp.close()
        return rate, chunks()

    def last_request(self, kind: str | None = None, text: str = "", tries: int = 10, sleep=time.sleep) -> dict | None:
        """T218: the server's stats of its last finished request (a streamed one has no header: its stats exist just after its last chunk, so with
        `kind` ("/stream") and `text` this asks again, 50 ms apart, until the last request is that one)."""
        st = None
        for _ in range(max(1, tries)):
            st = (self.health(fresh=True) or {}).get("last_request")
            if kind is None or ((st or {}).get("kind") == kind and (st or {}).get("text") == text[:80]):
                return st
            sleep(0.05)
        return st

    def close(self) -> None:
        self._stop.set()
        self.client.close()


def _stats_header(value: str | None) -> dict | None:
    """The JSON of the server's X-Stats header; None when it is missing or not JSON."""
    try:
        return json.loads(value) if value else None
    except ValueError:
        return None


class ParlerProcess:
    """T210: the Parler server as a child process of the container (the python of its own venv). `start()` returns at once; `wait_ready()`
    polls /health. `stop()` terminates it (then kills)."""

    def __init__(self, python: str = PARLER_PY, script: pathlib.Path = PARLER_SERVER, env: dict | None = None, compile_mode: str = "reduce-overhead",
                 popen=subprocess.Popen, say=print, stderr_path: str | None = None) -> None:
        self.python, self.script, self.env, self.compile_mode, self.popen, self.say = python, script, env, compile_mode, popen, say
        self.stderr_path = stderr_path      # T216: the child's stderr goes to this file (TORCH_LOGS=recompiles writes there); None = the container's
        self.port: int | None = None
        self.proc = None
        self._stderr = None
        self.supervisor: ParlerSupervisor | None = None      # T245 (C-37): set by `_start_parler`

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> ParlerProcess:
        with socket.socket() as sk:      # a free port (the window until the child binds it is tiny and local)
            sk.bind(("127.0.0.1", 0))
            self.port = sk.getsockname()[1]
        cmd = [self.python, str(self.script), "--port", str(self.port), "--compile-mode", self.compile_mode]
        self.say(f"[lv-live] Parler server: {' '.join(cmd)}", flush=True)
        extra = {}
        if self.stderr_path:
            self._stderr = open(self.stderr_path, "ab")  # noqa: SIM115 - closed by stop()
            extra["stderr"] = self._stderr
        self.proc = self.popen(cmd, env={**os.environ, **(self.env or {})}, stdin=subprocess.DEVNULL, **extra)
        return self

    def stderr_size(self) -> int:
        """Bytes of the stderr file so far (0 without one): a mark for `stderr_since`."""
        try:
            return os.path.getsize(self.stderr_path) if self.stderr_path else 0
        except OSError:
            return 0

    def stderr_since(self, mark: int = 0) -> str:
        """The stderr text written after byte `mark`."""
        if not self.stderr_path:
            return ""
        try:
            with open(self.stderr_path, "rb") as f:
                f.seek(mark)
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait_ready(self, client: ParlerEngine, timeout_s: float = PARLER_LOAD_S, sleep=time.sleep, clock=time.monotonic) -> bool:
        """True when /health says ready; False when the process exited or the time ran out (the reason is printed)."""
        t_end = clock() + timeout_s
        while clock() < t_end:
            if not self.alive():
                self.say(f"[lv-live] Parler server exited with code {self.proc.poll() if self.proc else None}", flush=True)
                return False
            if not getattr(client, "poll_s", 0):      # T218: a client with a poller is read as it is (resetting it would hide the poller's answer)
                client._health = (-1e9, None)
            if client.ready():
                return True
            sleep(1.0)
        self.say(f"[lv-live] Parler server not ready after {timeout_s:g} s", flush=True)
        return False

    def stop(self) -> None:
        try:
            if self.proc is None or self.proc.poll() is not None:
                return
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        finally:
            if self._stderr is not None:
                self._stderr.close()
                self._stderr = None


def _no_hold(budget_s):
    """The default `hold`: no lock (T220: the default of the live server; LV_PARLER_GATE=1 takes the lock)."""
    return contextlib.nullcontext(True)


class HybridEngine:
    """T210: Parler for the Parler voices with Kokoro as the fallback, behind the engine interface of `Synth`.

    `synth_rate(text, voice, budget_s, background) -> (samples, rate, exact)`: `exact` is False when Psi spoke instead of Thoma (the caller
    must not cache that under the Thoma key). Sentence results of Parler are kept in `self.audio` (also the ones that arrive after the budget
    ran out), and a sentence that is being made is shared by every caller that wants it (`self.inflight`).
    `hold(budget_s)` is a context manager that yields True when the GPU lock was taken (budget None: only when it is free right now) and
    False when it was not free in time. `background=True` (pre-synthesis) never falls back: it raises ParlerError when Parler cannot do it."""

    arbitrates = True      # T221: the Parler server puts live requests before background ones; a background sentence needs no turn of the caller's own

    def __init__(self, parler, kokoro, hold=_no_hold, first_audio_s: float = FIRST_AUDIO_S, log=print, cache_size: int = CACHE_SIZE) -> None:
        self.parler, self.kokoro, self.hold, self.first_audio_s, self.log = parler, kokoro, hold, first_audio_s, log
        self.audio: collections.OrderedDict[tuple[str, str], tuple[np.ndarray, int]] = collections.OrderedDict()
        self.inflight: dict[tuple[tuple[str, str], bool], concurrent.futures.Future] = {}      # ((voice, text), background) -> future: a live request never waits for a background job
        self.lock = threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="parler-call")
        self.cache_size = cache_size
        self.waiting = 0            # spoken requests that wait for Parler right now (pre-synthesis stands back while it is above 0)
        self.stats = {"parler": 0, "fallback": 0, "late": 0, "error": 0, "shared": 0}
        self.streams: dict[tuple[str, str], concurrent.futures.Future] = {}      # T245 (C-36): (voice, text) -> the future of its _SharedStream
        self._closed = False
        self.seen: dict[str, collections.deque] = {"stream": collections.deque(maxlen=20), "tts": collections.deque(maxlen=20)}      # ms of Parler's own answers
        self.kokoro_lock = threading.Lock()      # T322 (audit F15): one Kokoro text at a time (`_kokoro`), whatever the Kokoro engine is

    def budget(self, kind: str, budget_s: float | None = None) -> float:
        """T218: how long a spoken request waits for Parler before Psi speaks: a budget given by the caller as it is; else the time Parler needs (the
        median of its last answers of this kind, or what the server measured at its warm-up) times FIRST_MARGIN plus FIRST_SLACK_S, between FIRST_MIN_S
        and `first_audio_s`; without a measurement `first_audio_s`. kind: "stream" (the first chunk) or "tts" (the whole sentence)."""
        if budget_s is not None:
            return budget_s
        seen = self.seen[kind]
        ms = statistics.median(seen) if len(seen) >= FIRST_SAMPLES else getattr(self.parler, "measured_ms", lambda k: None)(kind)
        if not ms:
            return self.first_audio_s
        return min(self.first_audio_s, max(FIRST_MIN_S, ms / 1000 * FIRST_MARGIN + FIRST_SLACK_S))

    def synth(self, text: str, voice: str) -> np.ndarray:      # the plain interface: samples at RATE
        audio, rate, _ = self.synth_rate(text, voice)
        return resample(audio, rate, RATE)

    def idle(self) -> bool:
        return self.waiting == 0

    def _store(self, key, audio: np.ndarray, rate: int) -> None:
        with self.lock:
            self.audio[key] = (audio, rate)
            self.audio.move_to_end(key)
            while len(self.audio) > self.cache_size:
                self.audio.popitem(last=False)

    def _job(self, key, budget_s: float | None, t_sub: float | None = None) -> tuple[np.ndarray, int]:
        """In a pool thread: the lock, then Parler. The result is stored whether or not anyone still waits for it. T221: `budget_s` None is a
        background job (it asks the server for the background turn); `wait_ms` in the log line is the time from the request to the call."""
        t0 = time.monotonic()
        background = budget_s is None
        while True:
            with self.hold(budget_s) as got:
                if got:
                    t1 = time.monotonic()
                    audio, rate = self.parler.synth(key[1], key[0], background=True) if background else self.parler.synth(key[1], key[0])
                    self.seen["tts"].append((time.monotonic() - t1) * 1000)
                    break
            # T218: a spoken request gives up when its budget is gone (Psi speaks); pre-synthesis (budget None) is on nobody's critical path and
            # asks for the lock again, up to PRESYNTH_LOCK_S, as long as Parler is there
            if budget_s is not None or time.monotonic() - t0 > PRESYNTH_LOCK_S or self._closed or not self.parler.ready():
                raise ParlerError("the GPU lock was not free in time")
            time.sleep(0.05)
        self._store(key, audio, rate)
        wait_ms = (t1 - (t0 if t_sub is None else t_sub)) * 1000
        self.log(f"[lv-live] parler {key[0]} chars={len(key[1])} ms={(time.monotonic() - t0) * 1000:.0f} wait_ms={wait_ms:.0f} "
                 f"audio_s={len(audio) / rate:.2f}" + (" background" if background else ""), flush=True)
        return audio, rate

    def _future(self, key, budget_s: float | None) -> concurrent.futures.Future:
        ikey = (key, budget_s is None)
        with self.lock:
            fut = self.inflight.get(ikey)
            new = fut is None
            if new:
                fut = self.inflight[ikey] = self.pool.submit(self._job, key, budget_s, time.monotonic())
        if new:      # outside the lock: a job that has already ended runs the callback here, and the callback takes the lock
            fut.add_done_callback(lambda f, k=ikey: self._done(k, f))
        return fut

    def _done(self, ikey, fut) -> None:
        key = ikey[0]
        with self.lock:
            self.inflight.pop(ikey, None)
        err = fut.exception()
        if isinstance(err, ParlerPreempted):      # T221: a live request went first; nothing failed
            self.log(f"[lv-live] parler {key[0]} background sentence stopped for a live request", flush=True)
        elif err is not None:
            self.stats["error"] += 1
            self.log(f"[lv-live] parler {key[0]} failed: {type(err).__name__}: {err}", flush=True)
            if not (isinstance(err, ParlerError) and "lock" in str(err)):      # a busy lock is not a broken Parler
                self._failed(err)

    def _failed(self, err: BaseException) -> None:
        """T236: a CUDA error pauses Parler for PARLER_CUDA_PAUSE_S (when the client can), any other error the short cooldown."""
        pause = getattr(self.parler, "pause", None)
        if is_cuda_error(err) and callable(pause):
            self.log(f"[lv-live] parler paused for {PARLER_CUDA_PAUSE_S:g} s after a CUDA error; Psi speaks meanwhile", flush=True)
            pause(PARLER_CUDA_PAUSE_S)
        else:
            self.parler.mark_failed()

    def _kokoro(self, text: str, voice: str) -> np.ndarray:
        """T322 (audit F15): Kokoro's samples of one text; the stream, the plain request and the fallback reach Kokoro from different threads
        (`Synth.stream` does not take `Synth.run_lock`), so every call goes through this lock."""
        with self.kokoro_lock:
            return np.asarray(self.kokoro.synth(text, voice), dtype=np.float32)

    def _fallback(self, text: str, why: str) -> tuple[np.ndarray, int, bool]:
        self.stats["fallback"] += 1
        self.log(f"[lv-live] tts fallback to {FALLBACK_VOICE}: {why}", flush=True)
        return self._kokoro(text, FALLBACK_VOICE), RATE, False

    def synth_rate(self, text: str, voice: str, budget_s: float | None = None, background: bool = False) -> tuple[np.ndarray, int, bool]:
        if voice not in PARLER_VOICES:
            return self._kokoro(text, voice), RATE, True
        key = (voice, text)
        with self.lock:
            hit = self.audio.get(key)
            if hit is not None:
                self.audio.move_to_end(key)
        if hit is not None:
            return hit[0], hit[1], True
        if background:
            if not self.parler.ready():
                raise ParlerError("not ready")
            audio, rate = self._future(key, None).result()
            return audio, rate, True
        if not self.parler.ready():
            return self._fallback(text, "Parler is not ready")
        budget = self.budget("tts", budget_s)
        self.waiting += 1
        try:
            fut = self._future(key, budget)
            try:
                audio, rate = fut.result(timeout=max(0.0, budget))
                self.stats["parler"] += 1
                return audio, rate, True
            except concurrent.futures.TimeoutError:
                self.stats["late"] += 1
                return self._fallback(text, f"Parler did not answer in {budget:.1f} s (it goes on; the next request gets it)")
            except Exception as e:  # noqa: BLE001 - any Parler failure is a spoken fallback
                return self._fallback(text, f"{type(e).__name__}: {e}")
        finally:
            self.waiting -= 1

    def stream_rate(self, text: str, voice: str, budget_s: float | None = None):
        """-> (rate, iterator of float32 chunks, exact). The first chunk of Parler's stream must arrive within the budget, else Psi speaks the
        whole text as one chunk. A cached sentence, a Kokoro voice and a fallback come as one chunk."""
        key = (voice, text)
        with self.lock:
            hit = self.audio.get(key)
        if hit is not None:
            return hit[1], iter([hit[0]]), True
        if voice not in PARLER_VOICES:
            return RATE, iter([self._kokoro(text, voice)]), True
        if not self.parler.ready():
            audio, rate, exact = self._fallback(text, "Parler is not ready")
            return rate, iter([audio]), exact
        budget = self.budget("stream", budget_s)
        self.waiting += 1
        try:
            # T245 (C-36): one stream per sentence: a second caller reads the same chunks (from the first one), and a stream whose first chunk
            # came after the budget is read to its end into `self.audio` (the server generates it to the end anyway), not thrown away
            with self.lock:
                fut = self.streams.get(key)
                new = fut is None
                if new:
                    fut = self.streams[key] = self.pool.submit(self._open_shared, key, budget)
                else:
                    self.stats["shared"] += 1
            if new:
                fut.add_done_callback(lambda f, k=key: f.exception() is not None and self._drop_stream(k, f))
            try:
                shared = fut.result(timeout=max(0.0, budget))
            except concurrent.futures.TimeoutError:
                self.stats["late"] += 1
                audio, rate, exact = self._fallback(text, f"Parler's first chunk took more than {budget:.1f} s (it goes on into the cache)")
                return rate, iter([audio]), exact
            except Exception as e:  # noqa: BLE001
                if new:
                    self._failed(e)
                audio, rate, exact = self._fallback(text, f"{type(e).__name__}: {e}")
                return rate, iter([audio]), exact
            self.stats["parler"] += 1
            return shared.rate, shared.reader(), True
        finally:
            self.waiting -= 1

    def _drop_stream(self, key, fut) -> None:
        with self.lock:
            if self.streams.get(key) is fut:
                self.streams.pop(key, None)

    def _open_shared(self, key, budget: float) -> _SharedStream:
        """Pool thread: the stream opened (`_open_stream`) and handed to a `_SharedStream` that reads it to its end in a thread of its own; a
        stream that ended whole is stored in `self.audio`, and the sentence leaves `self.streams` either way."""
        rate, held = self._open_stream(key[1], key[0], budget)
        with self.lock:      # the caller put this future in `self.streams` while holding the lock
            me = self.streams.get(key)

        def ended(chunks: list, ok: bool) -> None:
            if ok and chunks:
                self._store(key, np.concatenate(chunks), rate)
            with self.lock:
                if self.streams.get(key) is me:
                    self.streams.pop(key, None)
        return _SharedStream(rate, held, ended)

    def _open_stream(self, text: str, voice: str, budget: float):
        """Pool thread: take the lock, open the stream, read its first chunk; -> (rate, generator): the generator yields that chunk and the
        rest, and gives the lock back when it ends or is closed (also when it was never started: `close()` of a fresh generator does not run
        its `finally`, so the lock is given back by `Gen.close`)."""
        t_sub = time.monotonic()
        cm = self.hold(budget)
        got = cm.__enter__()
        try:
            if not got:
                raise ParlerError("the GPU lock was not free in time")
            t1 = time.monotonic()
            rate, chunks = self.parler.stream(text, voice)
            first = next(chunks, None)
            self.seen["stream"].append((time.monotonic() - t1) * 1000)
            self.log(f"[lv-live] parler stream {voice} chars={len(text)} wait_ms={(t1 - t_sub) * 1000:.0f} first_ms={(time.monotonic() - t1) * 1000:.0f}", flush=True)
        except BaseException:
            cm.__exit__(*sys.exc_info())
            raise
        return rate, _HeldStream(first, chunks, lambda: cm.__exit__(None, None, None))

    def close(self) -> None:
        self._closed = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        for part in (self.parler, self.kokoro):
            close = getattr(part, "close", None)
            if close is not None:
                close()


class _HeldStream:
    """An iterator over `first` and then `rest` that runs `release` exactly once: when the stream ends, fails, or is closed."""

    def __init__(self, first, rest, release) -> None:
        self.first, self.rest, self.release, self.released = first, rest, release, False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            if self.first is not None:
                c, self.first = self.first, None
                return c
            return next(self.rest)
        except BaseException:      # StopIteration included: the stream is over
            self.close()
            raise

    def close(self) -> None:
        if not self.released:
            self.released = True
            try:
                close = getattr(self.rest, "close", None)
                if close is not None:
                    close()
            finally:
                self.release()


class _SharedStream:
    """T245 (C-36): one Parler stream read by any number of callers. A thread of its own reads `source` (a _HeldStream: the GPU lock goes back
    when it ends) to its end, whether or not anybody still listens; `reader()` yields every chunk from the first one, waiting for the next as it
    comes. `ended(chunks, ok)` runs once at the end (`ok`: the stream ran to its end without an error). A reader of a stream that broke gets
    the error, as a single stream did."""

    def __init__(self, rate: int, source, ended=None) -> None:
        self.rate, self.source, self.ended = rate, source, ended
        self.chunks: list[np.ndarray] = []
        self.done, self.error = False, None
        self.cv = threading.Condition()
        self.thread = threading.Thread(target=self._drain, name="parler-stream", daemon=True)
        self.thread.start()

    def _drain(self) -> None:
        try:
            for c in self.source:
                with self.cv:
                    self.chunks.append(c)
                    self.cv.notify_all()
        except BaseException as e:  # noqa: BLE001 - handed to the readers
            self.error = e
        finally:
            with contextlib.suppress(Exception):
                self.source.close()
            with self.cv:
                self.done = True
                self.cv.notify_all()
            if self.ended is not None:
                try:
                    self.ended(list(self.chunks), self.error is None)
                except Exception as e:  # noqa: BLE001 - a cache write must not kill the thread
                    print(f"[lv-live] parler stream end: {type(e).__name__}: {e}", flush=True)

    def reader(self):
        i = 0
        while True:
            with self.cv:
                while i >= len(self.chunks) and not self.done:
                    self.cv.wait()
                if i < len(self.chunks):
                    c = self.chunks[i]
                elif self.error is not None:
                    raise self.error if isinstance(self.error, ParlerError) else ParlerError(f"stream broke: {type(self.error).__name__}: {self.error}")
                else:
                    return
            i += 1
            yield c


class Synth:
    """Text -> WAV through `engine.synth(sentence, voice) -> float32 samples at RATE` (T210: or `engine.synth_rate(...)`, see HybridEngine,
    for samples at another rate and the fallback). Thread-safe; caches CACHE_SIZE texts."""

    def __init__(self, engine, clock=time.perf_counter, log=print, cache_size: int = CACHE_SIZE) -> None:
        self.engine, self.clock, self.log, self.cache_size = engine, clock, log, cache_size
        self.cache: collections.OrderedDict[tuple[str, str], bytes] = collections.OrderedDict()
        self.cache_lock = threading.Lock()
        self.run_lock = PS.PriorityGate()      # one text in the engine at a time; T221: a live request goes before a background one
        self.live = 0      # T221: live requests (not pre-synthesis) being served or waiting; pre-synthesis starts nothing while it is above 0
        self.live_lock = threading.Lock()
        self.tls = threading.local()
        self.count = 0
        self.hits = 0
        self.last_ms: float | None = None
        self.presynth: PreSynth | None = None      # T210
        self.parler_process: ParlerProcess | None = None

    @contextlib.contextmanager
    def serving(self, background: bool = False):
        """T221: counts a live request from its first line, BEFORE it waits for anything (M146: it waited for the lock without being counted, so
        pre-synthesis went on with its queue and the request took 16 s)."""
        if background:
            yield
            return
        with self.live_lock:
            self.live += 1
        try:
            yield
        finally:
            with self.live_lock:
                self.live -= 1

    def idle(self) -> bool:
        """No live request is being served or waits (and the engine has none waiting either)."""
        engine_idle = getattr(self.engine, "idle", None)
        return self.live == 0 and (engine_idle is None or engine_idle())

    def _get(self, key) -> bytes | None:
        with self.cache_lock:
            wav = self.cache.get(key)
            if wav is not None:
                self.cache.move_to_end(key)
        return wav

    def _put(self, key, wav: bytes) -> None:
        with self.cache_lock:
            self.cache[key] = wav
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def cached(self, text: str, voice: str | None = None) -> bool:
        with self.cache_lock:
            return (clean_voice(voice), clean_text(text)) in self.cache

    def synth(self, text: str, voice: str | None = None, background: bool = False) -> bytes:
        """-> WAV bytes. TtsError: no text, longer than MAX_CHARS, unknown voice, nothing to say (no words). `background` (pre-synthesis):
        ParlerError instead of a fallback voice when Parler cannot do it."""
        text, voice = clean_text(text), clean_voice(voice)
        t0 = self.clock()
        key = (voice, text)
        wav = self._get(key)
        if wav is not None:
            self.hits += 1
        cached = wav is not None
        if wav is None:
            with self.serving(background):
                wav, exact = self._render(text, voice, background)
            if exact:
                self._put(key, wav)
        ms = (self.clock() - t0) * 1000.0
        if not background:
            self.last_ms = ms
            self.count += 1
        wait_ms = 0.0 if cached else getattr(self.tls, "wait_ms", 0.0)
        self.log(f"[lv-live] tts {voice} chars={len(text)} cached={cached} ms={ms:.0f} wait_ms={wait_ms:.0f}" + (" background" if background else ""), flush=True)
        return wav

    def _sentence(self, s: str, voice: str, budget_s, background: bool) -> tuple[np.ndarray, int, bool]:
        sr = getattr(self.engine, "synth_rate", None)
        if sr is None:
            return np.asarray(self.engine.synth(s, voice), dtype=np.float32), RATE, True
        return sr(s, voice, budget_s, background)

    def _render(self, text: str, voice: str, background: bool = False) -> tuple[bytes, bool]:
        """-> (WAV, exact): `exact` False when a fallback voice spoke (not to be cached under `voice`). One budget (`first_audio_s` of the
        engine) covers all sentences of the text; when one misses it, the whole text is spoken by the fallback voice (one voice per text)."""
        sentences = split_sentences(text)
        if not sentences:
            raise TtsError("no words to say")
        first_audio_s = getattr(self.engine, "first_audio_s", None)
        t0 = self.clock()
        parts: list[tuple[np.ndarray, int]] = []
        exact = True
        own_order = background and getattr(self.engine, "arbitrates", False)      # the engine's server orders it behind the live requests
        with contextlib.ExitStack() as stack:
            # T221: a live text holds the engine for all its sentences; a background text takes it one sentence at a time (a live request goes between
            # two), and not at all when the engine's server does the ordering (a live request must not wait here for a sentence the server could stop)
            self.tls.wait_ms = 0.0 if background else stack.enter_context(self.run_lock.hold(False))
            missed: tuple[int, np.ndarray, int] | None = None      # the sentence the fallback voice already spoke
            for i, s in enumerate(sentences):
                left = None if (first_audio_s is None or background) else first_audio_s - (self.clock() - t0)
                with contextlib.nullcontext() if (not background or own_order) else self.run_lock.hold(True):
                    audio, rate, ok = self._sentence(s, voice, left, background)
                if not ok:
                    exact, missed = False, (i, audio, rate)
                    break
                if len(audio):
                    parts.append((audio, rate))
            if missed is not None:      # one voice for the whole text
                parts = []
                for i, s in enumerate(sentences):
                    audio, rate = (missed[1], missed[2]) if i == missed[0] else self._sentence(s, FALLBACK_VOICE, None, False)[:2]
                    if len(audio):
                        parts.append((audio, rate))
        if not parts:
            raise TtsError("no words to say")
        rate = parts[0][1]
        gap = np.zeros(int(GAP_S * rate), dtype=np.float32)
        out: list[np.ndarray] = []
        for audio, r in parts:
            out += [resample(audio, r, rate), gap]
        return wav_bytes(np.concatenate(out[:-1]), rate), exact

    def prefetch(self, text: str, voice: str | None = None) -> bool:
        """Pre-synthesis of one text (T210): True when it is in the cache afterwards; False when Parler could not do it now."""
        try:
            self.synth(text, voice, background=True)
        except ParlerPreempted:      # T221: a live request went first: not a failure, the caller stops and asks again at its next pass
            raise
        except ParlerError:
            return False
        return self.cached(text, voice)

    def stream(self, text: str, voice: str | None = None) -> tuple[int, collections.abc.Iterator[np.ndarray]]:
        """T210: -> (rate, iterator of float32 chunks) for GET /api/tts_stream; the first chunk is already made when this returns. A cached
        text, a Kokoro voice and a fallback come as one chunk. A Parler stream that ran to its end is cached as a WAV like a normal request."""
        text, voice = clean_text(text), clean_voice(voice)
        t0 = self.clock()
        key = (voice, text)
        wav = self._get(key)
        streamed = False
        if wav is not None:
            self.hits += 1
            audio, rate = wav_samples(wav)
            chunks, exact = iter([audio]), True
        elif getattr(self.engine, "stream_rate", None) is not None:
            with self.serving():
                rate, chunks, exact = self.engine.stream_rate(text, voice)
            streamed = True
        else:
            with self.serving():
                wav, exact = self._render(text, voice)
            audio, rate = wav_samples(wav)
            chunks = iter([audio])
        first = next(chunks, None)
        self.count += 1
        self.last_ms = (self.clock() - t0) * 1000.0
        self.log(f"[lv-live] tts stream {voice} chars={len(text)} cached={not streamed} first_ms={self.last_ms:.0f}", flush=True)

        def out():
            parts = []
            try:
                for c in itertools.chain([] if first is None else [first], chunks):
                    parts.append(c)
                    yield c
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
            if streamed and exact and parts:      # only a stream that ran to its end gets here (a closed generator does not)
                self._put(key, wav_bytes(np.concatenate(parts), rate))
        return rate, out()

    def warm_up(self) -> float:
        """One sentence through the engine (kernels, G2P); not cached. -> seconds taken."""
        t0 = self.clock()
        with self.run_lock.hold(False):
            self.engine.synth(WARMUP_TEXT, DEFAULT_VOICE)
        return self.clock() - t0

    def voice_status(self) -> dict:
        """T245 (C-37): {"voice", "state", "speaking", "text", "restarts"} of the server voice for the status message: the Parler supervisor's
        (`ParlerSupervisor.status`), or Kokoro alone ("kokoro"), for the pages ("Voice: Psi (Thoma is restarting)")."""
        sup = getattr(self.parler_process, "supervisor", None)
        if sup is not None:
            return sup.status()
        return {"voice": FALLBACK_VOICE, "state": "kokoro", "speaking": FALLBACK_VOICE, "text": "Voice: Psi", "restarts": 0}

    def close(self) -> None:
        sup = getattr(self.parler_process, "supervisor", None)
        if sup is not None:
            sup.stop()      # T245: before the process is stopped, so it is not restarted
        if self.presynth is not None:
            self.presynth.stop()
        close = getattr(self.engine, "close", None)
        if close is not None:
            close()
        if self.parler_process is not None:
            self.parler_process.stop()


class PreSynth:
    """T210: pre-synthesis of the sentences an alert will probably speak. `wanted()` -> the texts (called every `poll_s` and after `kick()`: a
    rule was created, a person appeared); the worker thread renders the ones not cached, one at a time (`Synth.prefetch`): only while no
    spoken request waits for Parler (`engine.idle()`), and the GPU lock is taken only when it is free right now."""

    def __init__(self, synth: Synth, wanted, voices=PARLER_VOICES, poll_s: float = PRESYNTH_POLL_S, log=print) -> None:
        self.synth, self.wanted, self.voices, self.poll_s, self.log = synth, wanted, tuple(voices), poll_s, log
        self.cv = threading.Condition()
        self.stop_ev = threading.Event()
        self.defer = None      # T220: a function -> True while a confirm is in flight: no sentence is started then (the live server sets it)
        self.kicked = True
        self.failed: dict[tuple[str, str], float] = {}      # (voice, text) -> when the last try failed (tried again after COOLDOWN_S)
        self.done = 0
        self.thread = threading.Thread(target=self._run, name="tts-presynth", daemon=True)

    def start(self) -> PreSynth:
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        if self.thread.is_alive():
            self.thread.join(5.0)

    def kick(self) -> None:
        with self.cv:
            self.kicked = True
            self.cv.notify_all()

    def pending(self) -> list[tuple[str, str]]:
        """The (voice, text) pairs that `wanted()` names and the cache lacks (at most PRESYNTH_MAX)."""
        now = time.monotonic()
        texts = []
        try:
            for t in self.wanted():
                try:
                    texts.append(clean_text(t))
                except TtsError:      # too long or no words: not worth a voice
                    pass
        except Exception as e:  # noqa: BLE001 - a broken `wanted` must not kill the worker
            self.log(f"[lv-live] tts presynth wanted(): {type(e).__name__}: {e}", flush=True)
        out = []
        for v in self.voices:
            for t in dict.fromkeys(texts):
                if not self.synth.cached(t, v) and now - self.failed.get((v, t), -1e9) > COOLDOWN_S:
                    out.append((v, t))
        return out[:PRESYNTH_MAX]

    def _idle(self) -> bool:
        idle = getattr(self.synth, "idle", None)      # Synth.idle: no live request served or waiting, and the engine has none waiting
        if idle is not None:
            return idle()
        engine_idle = getattr(self.synth.engine, "idle", None)
        return engine_idle is None or engine_idle()

    def step(self) -> int:
        """One pass over `pending()`; -> how many texts were rendered. Stops early when a spoken request starts waiting."""
        n = 0
        parler = getattr(self.synth.engine, "parler", None)
        if parler is not None and not parler.ready():      # T216: Parler is still compiling: nothing fails, nothing is marked; `kick()` comes when it is ready
            return 0
        todo = self.pending()
        for v, t in todo:
            if self.stop_ev.is_set():
                break
            if not self._idle():      # T221: a live request is being served or waits (counted from its first line): it goes first
                break
            if self.defer is not None and self.defer():      # T220: a confirm is in flight: the GPU is for it; the next pass (poll_s) tries again
                break
            if (v, t) not in self.pending():      # T221: between two sentences the rules are looked at again: the sentence of a removed rule is dropped
                continue
            try:
                ok = self.synth.prefetch(t, v)
            except ParlerPreempted:      # T221: the server stopped it for a live request; the next pass asks again
                break
            if ok:
                n += 1
                self.done += 1
            else:
                self.failed[(v, t)] = time.monotonic()
        return n

    def _run(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - never kill the thread
                self.log(f"[lv-live] tts presynth: {type(e).__name__}: {e}", flush=True)
            with self.cv:
                if not self.kicked and not self.stop_ev.is_set():
                    self.cv.wait(self.poll_s)
                self.kicked = False


def load_tts(env, say=print, engine_factory=KokoroEngine, warm_up: bool = True, gate=None, parler_factory=None, wanted=None) -> Synth | None:
    """Build the engine and warm it up with one sentence; None when `LV_TTS=0`. Failures raise (no half-ready container).
    T210: with `LV_TTS_ENGINE=parler` (default) the Parler process is started (`parler_factory(env, say) -> (ParlerEngine, ParlerProcess | None)`;
    the default one starts parler_server.py with PARLER_PY). T216: it is NOT waited for: this returns once Kokoro is warm, Psi speaks every sentence
    until the Parler server reports ready (`HybridEngine` asks its /health), and the pre-synthesis starts when it does. When it never becomes
    ready the Kokoro voice serves alone and the reason is printed. `gate`: the `hold` of HybridEngine (None = no lock). `wanted`: PreSynth's
    `wanted()` (default: nothing until the live server sets it)."""
    if not tts_enabled(env):
        say("[lv-live] text-to-speech: off (LV_TTS=0)", flush=True)
        return None
    kokoro = engine_factory()
    engine, proc = kokoro, None
    box: dict = {}      # the Synth, for the callback that the Parler start gets before the Synth exists

    def parler_ready() -> None:
        pre = getattr(box.get("synth"), "presynth", None)
        if pre is not None:
            pre.kick()
    if tts_engine(env) == "parler":
        try:
            parler, proc = (parler_factory or functools.partial(_start_parler, on_ready=parler_ready))(env, say)
            engine = HybridEngine(parler, kokoro, hold=gate or _no_hold, log=say)
        except Exception as e:  # noqa: BLE001 - optional: Kokoro serves alone
            say(f"[lv-live] Parler FAILED to start, Kokoro serves alone: {type(e).__name__}: {e}", flush=True)
            proc = None
    else:
        say("[lv-live] text-to-speech engine: kokoro (LV_TTS_ENGINE=kokoro)", flush=True)
    synth = box["synth"] = Synth(engine, log=say)
    synth.parler_process = proc
    try:
        if warm_up:
            say(f"[lv-live] text-to-speech warm-up (one sentence): {synth.warm_up():.2f} s", flush=True)
        if isinstance(engine, HybridEngine):      # the live server gives it its `wanted` (Live.likely_alert_texts) when it is built
            synth.presynth = PreSynth(synth, wanted or list, log=say).start()
    except BaseException:
        synth.close()
        raise
    return synth


def parler_env(env) -> dict:
    """T216: the environment of the Parler child: its own offline weights and, with LV_PARLER_CACHE_DIR (a path on the lv-bench Volume,
    /vol/cache/parler), the persistent compile caches: the inductor cache and its FX graph cache, and the triton cache. A later start loads the
    compiled kernels from there instead of building them."""
    penv = {"HF_HUB_OFFLINE": "1", "HF_HOME": PARLER_HF, "HF_HUB_CACHE": f"{PARLER_HF}/hub"}      # its own cache, in the image (the container's HF cache is a Volume)
    penv["PYTORCH_CUDA_ALLOC_CONF"] = ""      # T236: the container's expandable segments are not for Parler (its CUDA graphs were measured without)
    # T218 (M143: the compile took every core of the container, phone RTT 18.6 s): inductor's compile workers and the CPU math libraries get few threads,
    # and the process itself runs nice (parler_server.main, LV_PARLER_NICE)
    penv |= {"TORCHINDUCTOR_COMPILE_THREADS": str(env.get("LV_PARLER_COMPILE_THREADS") or COMPILE_THREADS), "OMP_NUM_THREADS": str(env.get("LV_PARLER_OMP_THREADS") or OMP_THREADS),
             "MKL_NUM_THREADS": str(env.get("LV_PARLER_OMP_THREADS") or OMP_THREADS), "LV_PARLER_NICE": str(env.get("LV_PARLER_NICE") or PARLER_NICE)}
    cache = env.get("LV_PARLER_CACHE_DIR")
    if cache:
        penv |= {"TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor", "TORCHINDUCTOR_FX_GRAPH_CACHE": "1", "TRITON_CACHE_DIR": f"{cache}/triton"}
    return penv


SUPERVISE_S = 5.0                    # T245 (C-37): the supervisor looks at the Parler process this often
RESTART_CUDA_N, RESTART_CUDA_WINDOW_S = 3, 300.0      # T245: this many CUDA failures within this many seconds mean a restart
RESTARTS_MAX, RESTARTS_WINDOW_S = 3, 3600.0          # T245: at most this many restarts within this many seconds; then Psi serves alone


class ParlerSupervisor:
    """T245 (C-37): the watcher of the Parler process, for the whole session (it used to end at the first "ready"). The process gone, or
    RESTART_CUDA_N CUDA failures within RESTART_CUDA_WINDOW_S (the client's `cuda_errors`), means: stop it, start it again on a new port, point
    the client there and wait for ready (71.4 s on 24 Nov); at most RESTARTS_MAX times in RESTARTS_WINDOW_S. Meanwhile Psi speaks (the client is
    not ready). `state`: "starting" | "ready" | "restarting" | "failed" (no more restarts, or it never got ready); `status()` is for the pages."""

    def __init__(self, proc: ParlerProcess, client: ParlerEngine, say=print, on_ready=None, clock=time.monotonic, sleep=time.sleep,
                 wait_ready=None, period_s: float = SUPERVISE_S) -> None:
        self.proc, self.client, self.say, self.on_ready, self.clock, self.sleep, self.period_s = proc, client, say, on_ready, clock, sleep, period_s
        self.wait_ready = wait_ready or (lambda: proc.wait_ready(client))
        self.state = "starting"
        self.restarts: collections.deque = collections.deque()
        self.reason: str | None = None
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None

    def status(self) -> dict:
        """{"voice", "state", "speaking", "text"}: the voice the pages pick (Thoma) and who speaks now; "text" as the pages show it."""
        speaking = DEFAULT_VOICE if self.state == "ready" else FALLBACK_VOICE
        text = {"ready": "Voice: Thoma", "starting": "Voice: Psi (Thoma is starting)", "restarting": "Voice: Psi (Thoma is restarting)",
                "failed": "Voice: Psi (Thoma is not available)"}[self.state]
        return {"voice": DEFAULT_VOICE, "state": self.state, "speaking": speaking, "text": text, "restarts": len(self.restarts)}

    def _became_ready(self, t0: float) -> bool:
        if self.wait_ready():
            self.state = "ready"
            self.say(f"[lv-live] Parler server ready in {self.clock() - t0:.1f} s", flush=True)
            if self.on_ready is not None:
                self.on_ready()
            return True
        self.say("[lv-live] Parler server did not become ready: Psi (Kokoro) speaks every sentence", flush=True)
        return False

    def why_restart(self) -> str | None:
        """The reason to restart now, or None."""
        if not self.proc.alive():
            return f"the process exited (code {self.proc.proc.poll() if self.proc.proc is not None else None})"
        now = self.clock()
        recent = [t for t in self.client.cuda_errors if now - t <= RESTART_CUDA_WINDOW_S]
        if len(recent) >= RESTART_CUDA_N:
            return f"{len(recent)} CUDA failures in {RESTART_CUDA_WINDOW_S:g} s"
        return None

    def check(self) -> str | None:
        """One look (state "ready" only): -> "restarted", "gave up" or None."""
        if self.state not in ("ready", "restarting"):      # "restarting" here: the last start failed, the process is not alive
            return None
        why = self.why_restart()
        if why is None:
            return None
        now = self.clock()
        while self.restarts and now - self.restarts[0] > RESTARTS_WINDOW_S:
            self.restarts.popleft()
        if len(self.restarts) >= RESTARTS_MAX:
            self.state, self.reason = "failed", why
            self.say(f"[lv-live] Parler: {why}; {RESTARTS_MAX} restarts in the last {RESTARTS_WINDOW_S / 60:g} min already, so no more: "
                     "Psi speaks every sentence", flush=True)
            with contextlib.suppress(Exception):
                self.proc.stop()
            return "gave up"
        self.restarts.append(now)
        self.state, self.reason = "restarting", why
        self.say(f"[lv-live] Parler: {why}; restarting it (restart {len(self.restarts)} of at most {RESTARTS_MAX} an hour; Psi speaks meanwhile)",
                 flush=True)
        t0 = self.clock()
        with contextlib.suppress(Exception):
            self.proc.stop()
        try:
            self.proc.start()
            self.client.retarget(self.proc.url)
        except Exception as e:  # noqa: BLE001 - reported; the next look tries again (the process is not alive)
            self.say(f"[lv-live] Parler restart failed: {type(e).__name__}: {e}", flush=True)
            return "restarted"      # still "restarting": the next look sees no process and counts another restart
        if not self._became_ready(t0):
            self.state = "failed"
        return "restarted"

    def run(self) -> None:
        if not self._became_ready(self.clock()):
            self.state = "failed"
            return
        while not self.stop_ev.is_set():
            self.stop_ev.wait(self.period_s)
            if self.stop_ev.is_set():
                return
            try:
                self.check()
            except Exception as e:  # noqa: BLE001 - the watcher must not die
                self.say(f"[lv-live] Parler supervisor: {type(e).__name__}: {e}", flush=True)
            if self.state == "failed":
                return

    def start(self) -> ParlerSupervisor:
        self.thread = threading.Thread(target=self.run, name="parler-supervisor", daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_ev.set()


def _start_parler(env, say, on_ready=None) -> tuple[ParlerEngine, ParlerProcess]:
    """The real Parler: the child process of the venv's python. Returns at once (T216); a daemon thread waits for /health (PARLER_LOAD_S), prints
    the seconds to ready, and calls `on_ready()`. A server that never gets ready is reported there; the hybrid engine keeps speaking with Psi.
    T245 (C-37): that thread is a `ParlerSupervisor` (`proc.supervisor`): it restarts a dead or CUDA-broken server for the rest of the session."""
    mode = (env.get("LV_PARLER_COMPILE_MODE") or "").strip() or "reduce-overhead"
    proc = ParlerProcess(python=(env.get("LV_PARLER_PY") or PARLER_PY), env=parler_env(env), compile_mode=mode, say=say).start()
    client = ParlerEngine(proc.url, poll_s=PARLER_POLL_S)
    proc.supervisor = ParlerSupervisor(proc, client, say, on_ready).start()
    return client, proc
