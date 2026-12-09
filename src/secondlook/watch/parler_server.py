"""T210: Indic Parler-TTS (ai4bharat/indic-parler-tts, Apache-2.0, 0.9 B) as a small local HTTP process, run by the live container with
the python of its OWN venv (/opt/parler: parler-tts needs transformers==4.46.1 and protobuf>=5.29, the main image has transformers 5.x for
vLLM). This file imports only the standard library and numpy at the top level; torch and parler_tts are imported by `ParlerModel`.
The server listens first and loads in a thread, so `GET /health` answers `{"ready": false}` while the model loads and warms up.

    GET  /health                    -> {"ready", "rate", "voices", "load_s", "compiled", "last_request", ...}
    POST /tts     {"text","voice"}  -> a 16-bit mono WAV (whole sentence); X-Sample-Rate, X-Gen-Ms, X-Stats (JSON, see `request_stats`)
    POST /stream  {"text","voice"}  -> chunked raw 16-bit little-endian mono PCM, one chunk per `play_steps` of tokens; X-Sample-Rate

The model: bf16, SDPA attention; static cache + `torch.compile` (parler-tts README, "inference speed") with the prompt length padded to
PROMPT_BUCKETS and the description to DESC_LEN so a compiled shape is reused; every bucket is warmed before `ready`. A fixed seed is set
before every generation: the same text is spoken the same way every time. A compile that fails is reported and the eager model is used.
One generation runs at a time (`lock`). Nothing here is measured on the laptop: the GPU entrypoint `tts_bench` of scripts/modal_live.py is
the measurement.

T216 (no recompiles, less memory, faster first audio): a text is split into pieces (`split_pieces`: sentences, then clauses, then words) that
each fit the largest bucket and PIECE_CHARS, so the prompt shapes are the warmed buckets and one static-cache length (MAX_NEW_TOKENS) exists; the
buckets are warmed largest first (transformers allocates a new static cache when a larger one is needed, which would invalidate the graphs of
the buckets warmed before it); streaming runs the same compiled `generate` and sends a small first chunk (STREAM_CHUNKS_S) so the first sound is
early; after the warm-up the allocator's free blocks are returned to the driver.

T217 (why the compiled model ran at eager speed): every speed setting is a field of `Speed` (constructor `ParlerModel(speed=...)`, CLI flags, or the
environment variable LV_PARLER_ARGS = extra CLI flags, which is how the process starter of tts.py passes them). `tts_matrix` of scripts/modal_live.py
runs several `Speed`s in one container. The streamer sends its first chunk when 0.25 s of audio is decoded.

T218 (config e is the default; the open slow paths). M142: the T216 dynamo settings caused the slowdown; the defaults are now config e (decoder-only
compile, reduce-overhead, no dynamo settings, one bucket of 32, 512 new tokens; the dynamo settings stay an option, `--dynamo on`). Open in M142:
the sentence "Alert: P1 is drinking from a cup." at RTF 1.4-1.9 in every config, a first streamed chunk of ~0.9 s although the decode needs ~0.25 s,
a slow first call of some sentences after ready. Found from the code, NOT measured (no GPU in the ticket; `tts_matrix --only e` says):
 (a) torch's CUDA-graph trees are THREAD-LOCAL. Generation ran in the thread of the HTTP connection (`/tts`) and in a NEW thread per streamed piece,
     never in the thread that had warmed the graphs, so those requests warmed and recorded their graphs again (a first chunk of ~0.9 s in every
     config; the slow first calls). Now ALL generation (warm-up, `/tts`, `/stream`) runs in ONE worker thread (`_on_worker`).
 (b) a generation that starts while the outputs of the previous one are alive continues that tree path instead of replaying the warmed one;
     `cudagraph_mark_step_begin()` at the start of each generation (`Speed.step_marks`: off | call | step; default call).
 (c) the Alert sentence is the longest of the four (313 steps, the others 160-195), so a path that is warmed only to the length of the warm-up
     texts is slow beyond it: the warm-up now generates the alert sentences themselves (WARM_SENTENCES), twice, in both paths.
 Every request logs (one `[parler]` line) and returns its prompt tokens, bucket, pieces, whether the warmed compiled path ran, steps, prefill / decode /
 DAC / HTTP milliseconds, slow steps (a step over 3x the median: a graph recorded again) and the dynamo compiles during it; for a stream the stages of
 the first chunk (to the first decode, the decode, the delivery). A piece never exceeds PIECE_CHARS (so its audio fits MAX_NEW_TOKENS) and the
 largest bucket in tokens. The socket has TCP_NODELAY; generation memory goes back to the driver after each request (`_trim`).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import gc
import hashlib
import io
import itertools
import json
import os
import re
import shlex
import socket
import statistics
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

REPO = "ai4bharat/indic-parler-tts"
SEED = 0
MAX_BODY = 4096
PROMPT_BUCKETS = (32,)                  # prompt token lengths that are compiled and warmed (T218: alerts are 10-25 tokens; a longer text is split into pieces; one bucket = one CUDA-graph pool)
DESC_LEN = 64                           # description tokens (padded): the one shape of the encoder input
CHARS_PER_S = 14.0                      # M140: the voice speaks about 14 characters a second (60 characters = 4.3 s)
PIECE_CHARS = 72                        # a piece is at most this long: 5.1 s of audio at CHARS_PER_S, inside MAX_NEW_TOKENS (T216 had 110 for 768 tokens)
MAX_NEW_TOKENS = 512                    # audio frames (86 per second at 44.1 kHz): 5.9 s; the one static-cache length (M142 config e)
FRAME_RATE = 86                         # audio frames per second (DAC at 44.1 kHz)
STREAM_CHUNKS_S = (0.25, 0.5, 1.0)      # streaming: seconds of audio per chunk, the last one repeats (the first chunk is the latency of the first sound)
PIECE_GAP_S = 0.12                      # silence between two pieces of one text (= tts.GAP_S)
STEP_MARKS = ("off", "call", "step")    # cudagraph_mark_step_begin(): never, at the start of each generation, before every decoding step
TRIM_BYTES = 64 << 20                   # after a request the allocator's free blocks go back to the driver when more than this is cached and unused
GEN_THREAD = "parler-gen"               # the one thread that runs every generation (CUDA-graph trees are thread-local)
WARM_NICE = 19                          # T222: the niceness of the process while it loads, compiles and warms (`lower_priority`; 19 = lowest)
WARM_COMPILE_THREADS = 1                # T222: TORCHINDUCTOR_COMPILE_THREADS while it warms
SLOW_STEP = 3.0                         # a decoding step this many times the median is a slow step (a graph recorded again, a compile)
WARM_SENTENCES = ("Alert: P1 is drinking from a cup.", "P3: puts on a jacket", "Now watching for waving.", "Someone is sitting down.")      # warmed twice, in both paths
DYNAMO = {"cache_size_limit": 64, "accumulated_cache_size_limit": 512, "automatic_dynamic_shapes": False}      # torch._dynamo.config (default limit is 8); an option since M142
WARM_TEXT = "Ready."
GROWTH_GIB = 0.5                        # T245 (C-74): what the allocator may add after the warm-up (LV_PARLER_GROWTH_GIB); LV_PARLER_GPU_CAP=0: no cap
FILLER_WORDS = ("the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "and", "then", "walks", "home")      # the warm-up text that fills a bucket
DESC_TAIL = "with natural expression. The recording is very high quality, close-sounding, with no background noise."
VOICES = {      # the id of the voice as the client sends it -> the description Parler is conditioned on (speaker name = Thoma)
    "in_thoma": "Thoma speaks in a clear, warm Indian English accent at a moderate pace, " + DESC_TAIL,
}


COMPILE_TARGETS = ("forward", "decoder")      # what torch.compile wraps: the whole `model.forward`, or `model.decoder.forward` (the 0.9 B transformer) only
WARM_ORDERS = ("largest_first", "ascending")


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip())


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


@dataclasses.dataclass(frozen=True)
class Speed:
    """T217: every setting that decides how fast the voice is. T218: the defaults are config e of M142. `key()` names the compile cache folder."""
    compile_mode: str = "reduce-overhead"      # torch.compile mode: reduce-overhead | max-autotune | max-autotune-no-cudagraphs | default; "none" = eager
    compile_target: str = "decoder"            # COMPILE_TARGETS
    dynamo: bool = False                       # apply DYNAMO (cache limits, static shapes) to torch._dynamo.config (T216: the slowdown of M141, M142)
    buckets: tuple[int, ...] = PROMPT_BUCKETS
    max_new_tokens: int = MAX_NEW_TOKENS
    stream_chunks_s: tuple[float, ...] = STREAM_CHUNKS_S
    piece_chars: int = PIECE_CHARS
    warm_order: str = "largest_first"          # WARM_ORDERS (T210 warmed the buckets in ascending order)
    step_marks: str = "call"                   # STEP_MARKS: torch.compiler.cudagraph_mark_step_begin() never / per generation / per step

    def __post_init__(self) -> None:
        if self.compile_target not in COMPILE_TARGETS or self.warm_order not in WARM_ORDERS or self.step_marks not in STEP_MARKS:
            raise ValueError(f"compile_target {self.compile_target!r} / warm_order {self.warm_order!r} / step_marks {self.step_marks!r}: "
                             f"expected {COMPILE_TARGETS} / {WARM_ORDERS} / {STEP_MARKS}")
        if not self.buckets or not self.stream_chunks_s or self.max_new_tokens < 1 or self.piece_chars < 1:
            raise ValueError(f"bad speed settings {self}")

    @property
    def eager(self) -> bool:
        return self.compile_mode in ("", "none")

    def to_json(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(self).items()}

    def key(self) -> str:
        """A short hash of every setting: the folder of the compile caches of this configuration (a second start with the same settings reuses it)."""
        return hashlib.sha1(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:10]

    def cli_args(self) -> list[str]:
        return ["--compile-mode", self.compile_mode, "--compile-target", self.compile_target, "--dynamo", "on" if self.dynamo else "off",
                "--buckets", ",".join(map(str, self.buckets)), "--max-new-tokens", str(self.max_new_tokens),
                "--stream-chunks", ",".join(f"{x:g}" for x in self.stream_chunks_s), "--piece-chars", str(self.piece_chars), "--warm-order", self.warm_order,
                "--step-marks", self.step_marks]

    @classmethod
    def add_arguments(cls, ap: argparse.ArgumentParser) -> None:
        d = cls()
        ap.add_argument("--compile-mode", default=d.compile_mode, help="torch.compile mode; 'none' = eager")
        ap.add_argument("--compile-target", default=d.compile_target, choices=COMPILE_TARGETS)
        ap.add_argument("--dynamo", default="on" if d.dynamo else "off", choices=("on", "off"), help="apply the torch._dynamo.config settings (DYNAMO)")
        ap.add_argument("--buckets", default=",".join(map(str, d.buckets)), help="prompt token buckets, comma separated")
        ap.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
        ap.add_argument("--stream-chunks", default=",".join(f"{x:g}" for x in d.stream_chunks_s), help="seconds of audio per streamed chunk, the last repeats")
        ap.add_argument("--piece-chars", type=int, default=d.piece_chars)
        ap.add_argument("--warm-order", default=d.warm_order, choices=WARM_ORDERS)
        ap.add_argument("--step-marks", default=d.step_marks, choices=STEP_MARKS, help="cudagraph_mark_step_begin: never, per generation, per step")

    @classmethod
    def from_args(cls, a: argparse.Namespace) -> Speed:
        return cls(compile_mode=a.compile_mode, compile_target=a.compile_target, dynamo=a.dynamo == "on", buckets=_ints(a.buckets),
                   max_new_tokens=a.max_new_tokens, stream_chunks_s=_floats(a.stream_chunks), piece_chars=a.piece_chars, warm_order=a.warm_order,
                   step_marks=a.step_marks)


def bucket_for(n_tokens: int, buckets: tuple[int, ...] = PROMPT_BUCKETS) -> int:
    """The padded prompt length for a prompt of `n_tokens`: the smallest warmed bucket that fits. A longer prompt is split first (`split_pieces`)."""
    for b in buckets:
        if n_tokens <= b:
            return b
    raise ValueError(f"prompt of {n_tokens} tokens is longer than {buckets[-1]}")


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE = re.compile(r"(?<=[,;:])\s+")
_WORD = re.compile(r"\s+")


def split_pieces(text: str, fits) -> list[str]:
    """T216: `text` as pieces that each satisfy `fits(piece) -> bool` (at most the largest bucket in tokens and PIECE_CHARS): sentences first; a
    sentence that does not fit is packed from its clauses, then from its words, and a word that does not fit is cut in halves."""
    def pack(parts: list[str]) -> list[str]:
        out, cur = [], ""
        for p in parts:
            trial = f"{cur} {p}".strip()
            if cur and not fits(trial):
                out.append(cur)
                cur = p
            else:
                cur = trial
        return out + [cur] if cur else out

    def fit(s: str) -> list[str]:
        if fits(s) or len(s) < 2:
            return [s]
        for rx in (_CLAUSE, _WORD):
            parts = [p for p in rx.split(s) if p]
            if len(parts) > 1:
                return [q for piece in pack(parts) for q in fit(piece)]
        half = len(s) // 2
        return fit(s[:half]) + fit(s[half:])
    return [q for sent in _SENTENCE.split(text.strip()) if sent.strip() for q in fit(sent.strip())]


def dynamo_settings(torch, settings: dict = DYNAMO) -> dict:
    """T216: set the `torch._dynamo.config` keys of `settings` that this torch has (a key it does not know is skipped). -> {key: value set}."""
    cfg, applied = torch._dynamo.config, {}
    for k, v in settings.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
            applied[k] = v
    return applied


def pcm16(samples) -> bytes:
    """float32 samples in [-1, 1] -> little-endian 16-bit PCM bytes."""
    return (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wav16(samples, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm16(samples))
    return buf.getvalue()


def lower_priority(say=print) -> int | None:
    """T218 (M143: the compile took every core of the container and starved the web server): the process runs nice by LV_PARLER_NICE (set by
    tts.parler_env; 0 or unset = unchanged). The compile workers and threads started later inherit it. -> the niceness now (None: not available)."""
    try:
        n = int(os.environ.get("LV_PARLER_NICE") or 0)
    except ValueError:
        n = 0
    if n > 0:
        # T222 (M147: the first clip after ready ran at 3.7 fps with a 5.7 s round trip while this process warmed at nice 10 with 2 compile
        # threads): the warm-up is the lowest priority there is, on one compile thread; `raise_priority` undoes it for the generation thread
        # when the warm-up is over, and each handler thread raises itself. The warm-up takes longer; the live service does not wait for it.
        n = max(n, WARM_NICE)
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(WARM_COMPILE_THREADS)
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    try:
        now = os.nice(max(0, n))
    except (OSError, AttributeError) as e:
        say(f"[parler] nice({n}) not possible: {e}", flush=True)
        return None
    if n > 0:
        say(f"[parler] nice {now}, compile threads {os.environ.get('TORCHINDUCTOR_COMPILE_THREADS')}, OMP threads {os.environ.get('OMP_NUM_THREADS')}", flush=True)
    return now


def raise_priority() -> bool:
    """T221: the compile ran nice (`lower_priority`, M143), and the generation thread and the handler threads keep that niceness when the
    server is warm, so under a busy container the first chunk of a stream waits for the CPU. Linux niceness is per thread: the calling thread
    goes back to 0 (a raise needs the privilege; root in the container has it). -> True when it worked; False (nothing changed) when not allowed."""
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 0)
        return True
    except (OSError, AttributeError):
        return False


def cpu_limits() -> dict:
    """The CPU limits this process runs with (reported by /health and the benches, with the compile time they gave)."""
    try:
        nice = os.nice(0)
    except (OSError, AttributeError):
        nice = None
    return {"nice": nice, "compile_threads": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"), "omp_threads": os.environ.get("OMP_NUM_THREADS"), "cpus": os.cpu_count()}


# ------------------------------------------------------------------------------------------------ T218: per-request measurements
class Preempted(RuntimeError):
    """T221: a background (pre-synthesis) generation stopped because a live request is waiting; nothing is wrong, the client asks again later."""


class PriorityGate:
    """T221 (M146: `/api/tts` waited 16-18 s behind pre-synthesis although Parler needed 0.6-1.1 s; the lock was a plain `threading.Lock`: no order,
    so a stream of background requests could take it again and again): one request generates at a time; a live request (the default) goes before
    every background one, live requests among themselves and background ones among themselves in order of arrival. `should_yield()` is True for a
    background request while a live one waits: the engine checks it between pieces and between decoding steps and raises `Preempted`, so a live request
    waits for one step (a few ms), not for a whole sentence. `acquire` returns the milliseconds waited."""

    def __init__(self, clock=time.perf_counter) -> None:
        self.clock = clock
        self.cv = threading.Condition()
        self.held = False
        self.live: collections.deque = collections.deque()
        self.background: collections.deque = collections.deque()

    @property
    def live_waiting(self) -> int:
        return len(self.live)

    def should_yield(self) -> bool:
        return bool(self.live)

    def acquire(self, background: bool = False) -> float:
        t0 = self.clock()
        ticket = object()
        queue = self.background if background else self.live
        with self.cv:
            queue.append(ticket)
            try:
                while self.held or queue[0] is not ticket or (background and self.live):
                    self.cv.wait()
            except BaseException:
                queue.remove(ticket)
                self.cv.notify_all()
                raise
            queue.popleft()
            self.held = True
        return (self.clock() - t0) * 1000.0

    def release(self) -> None:
        with self.cv:
            self.held = False
            self.cv.notify_all()

    @contextlib.contextmanager
    def hold(self, background: bool = False):
        wait = self.acquire(background)
        try:
            yield wait
        finally:
            self.release()


class StepClock:
    """A logits processor that changes nothing: it stamps the time of every decoding step (it is called once per step, after the model's forward),
    so one `generate` gives the prefill (start to the first step), the decode (first to last step) and the rest (after the last step: the audio decoder,
    DAC) of that generation, and the time of every step. `mark` (torch.compiler.cudagraph_mark_step_begin) is called before each next step.
    T221: `stop` (a function -> bool, for a background request) is asked at every step; True raises `Preempted`."""

    def __init__(self, mark=None, clock=time.perf_counter, stop=None) -> None:
        self.clock, self.mark, self.stop = clock, mark, stop
        self.t0 = clock()
        self.times: list[float] = []

    def __call__(self, input_ids, scores):
        if self.stop is not None and self.stop():
            raise Preempted("a live request is waiting")
        self.times.append(self.clock())
        if self.mark is not None:
            self.mark()
        return scores

    def stats(self, t_end: float | None = None) -> dict:
        """{"frames", "prefill_ms", "decode_ms", "dac_ms", "step_ms", "slow_steps"}: step_ms is the median, slow_steps the steps over SLOW_STEP x median."""
        t_end = self.clock() if t_end is None else t_end
        ts = self.times
        if not ts:
            return {"frames": 0, "prefill_ms": 0.0, "decode_ms": 0.0, "dac_ms": round((t_end - self.t0) * 1000, 1), "step_ms": 0.0, "slow_steps": 0}
        steps = [(b - a) * 1000 for a, b in itertools.pairwise(ts)]
        med = statistics.median(steps) if steps else 0.0
        return {"frames": len(ts), "prefill_ms": round((ts[0] - self.t0) * 1000, 1), "decode_ms": round((ts[-1] - ts[0]) * 1000, 1),
                "dac_ms": round((t_end - ts[-1]) * 1000, 1), "step_ms": round(med, 2),
                "slow_steps": sum(1 for x in steps if med > 0 and x > SLOW_STEP * med and x > 20.0)}


def request_stats(kind: str, text: str, pieces: list[str], recs: list[dict], t0: float, now: float | None = None) -> dict:
    """T218: what one request did, from the per-piece records `recs` of `ParlerModel._piece_rec` (+ the generation's `StepClock.stats`): prompt tokens,
    bucket and compiled-path flag per piece, the sums of the milliseconds, the steps, the dynamo compiles during it. `server_ms` is the engine time
    (lock wait included)."""
    now = time.perf_counter() if now is None else now

    def total(k: str) -> float:
        return round(sum(r.get(k, 0.0) for r in recs), 1)
    out = {"kind": kind, "text": text[:80], "pieces": len(pieces), "prompt_tokens": [r.get("tokens") for r in recs], "bucket": [r.get("bucket") for r in recs],
           "compiled": bool(recs) and all(r.get("compiled") for r in recs), "frames": int(total("frames")), "prefill_ms": total("prefill_ms"),
           "decode_ms": total("decode_ms"), "dac_ms": total("dac_ms"), "step_ms": round(statistics.median([r.get("step_ms", 0.0) for r in recs]), 2) if recs else 0.0,
           "slow_steps": int(total("slow_steps")), "compiles": int(total("compiles")), "server_ms": round((now - t0) * 1000, 1)}
    for k in ("lock_ms", "first_decode_at_ms", "first_decode_ms", "first_decode_frames", "first_chunk_ms", "chunks", "chunk_dac_ms"):
        for r in recs:
            if k in r:
                out.setdefault(k, r[k])      # the first piece's: the one the listener waits for
    return out


def stats_line(path: str, st: dict) -> str:
    """The one `[parler]` log line of a request."""
    line = (f"{path} pieces={st['pieces']} tokens={st['prompt_tokens']} bucket={st['bucket']} compiled={st['compiled']} frames={st['frames']} "
            f"prefill={st['prefill_ms']:.0f}ms decode={st['decode_ms']:.0f}ms step={st['step_ms']}ms slow_steps={st['slow_steps']} dac={st['dac_ms']:.0f}ms "
            f"compiles={st['compiles']} server={st['server_ms']:.0f}ms http={st.get('http_ms', 0):.0f}ms")
    if "queue_ms" in st:      # T221: the wait for the engine (live requests before background ones)
        line += f" queue={st['queue_ms']:.0f}ms" + (" background" if st.get("background") else "")
    if "first_chunk_ms" in st:
        line += (f" first_chunk={st['first_chunk_ms']:.0f}ms (to first decode {st.get('first_decode_at_ms', 0):.0f}, decode {st.get('first_decode_ms', 0):.0f}, "
                 f"chunks {st.get('chunks', 0)})")
    return f"[parler] {line} {text_tag(st['text'])}"


def text_tag(text: str) -> str:
    """T245 (C-30): what the log says of a spoken text: its length and a short hash (the same text gives the same tag), never the words
    (docs/LIVE_CLOUD_DESIGN.md: spoken commands and answers are not written to a log)."""
    t = str(text or "")
    return f"chars={len(t)} text#={hashlib.sha256(t.encode()).hexdigest()[:8]}"


def cap_memory(torch, env=None, say=print) -> float | None:
    """T245 (C-74): after the warm-up, this process's torch allocator is capped at what it reserved then plus GROWTH_GIB
    (`set_per_process_memory_fraction`): a growth past it fails one request here (the client's fallback voice speaks it) instead of taking the
    memory the plan leaves free for the vLLM engines. -> the cap in GiB, or None (LV_PARLER_GPU_CAP=0, no CUDA, or it could not be set)."""
    env = os.environ if env is None else env
    if (env.get("LV_PARLER_GPU_CAP") or "1").strip().lower() in ("0", "off", "false", "no"):
        say("[parler] allocator: not capped (LV_PARLER_GPU_CAP=0)", flush=True)
        return None
    try:
        cuda = torch.cuda
        if not cuda.is_available():
            return None
        growth = float(env.get("LV_PARLER_GROWTH_GIB") or GROWTH_GIB)
        total = cuda.get_device_properties(0).total_memory
        cap = cuda.memory_reserved() + growth * 2**30
        cuda.set_per_process_memory_fraction(round(min(1.0, cap / total), 4))
    except Exception as e:  # noqa: BLE001 - a guard; the voice runs without it
        say(f"[parler] allocator: cap not set: {type(e).__name__}: {e}", flush=True)
        return None
    say(f"[parler] allocator capped at {cap / 2**30:.2f} GiB (reserved after the warm-up + {growth:g})", flush=True)
    return round(cap / 2**30, 2)


class ParlerModel:
    """The real engine (GPU, torch + parler_tts of the venv). `synth(text, voice) -> float32 samples at self.rate`;
    `stream(text, voice)` yields float32 chunks. `take_stats()` -> the `request_stats` of the last request of the calling thread. Never imported by
    the tests (they use a fake with the same methods)."""

    opts = Speed()      # the settings of this engine (an instance sets its own in `__init__`)
    compiled = False
    synth_ms: float | None = None      # T218: a warm /tts of an alert sentence and a warm first streamed chunk, measured at the end of the warm-up
    first_chunk_ms: float | None = None

    def __init__(self, repo: str = REPO, device: str = "cuda", speed: Speed | None = None, say=print) -> None:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.torch, self.device, self.say = torch, device, say
        self.opts = speed or Speed()
        t0 = time.time()
        # SDPA is the decoder default (parler-tts INFERENCE.md); an explicit "sdpa" fails on its T5 encoder
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.dtok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.rate = int(self.model.config.sampling_rate)
        self.lock = threading.Lock()
        self.compiled = False
        self.compile_error: str | None = None
        self.load_s = time.time() - t0
        self.warm_s = 0.0
        self.desc = {}
        for voice, text in VOICES.items():
            d = self.dtok(text, return_tensors="pt", padding="max_length", max_length=DESC_LEN, truncation=False)
            if d.input_ids.shape[1] != DESC_LEN:
                raise ValueError(f"description of {voice} has {d.input_ids.shape[1]} tokens; DESC_LEN is {DESC_LEN}")
            self.desc[voice] = (d.input_ids.to(device), d.attention_mask.to(device))
        say(f"[parler] model loaded in {self.load_s:.1f} s ({self.rate} Hz)", flush=True)
        self._eager_forward, self._eager_decoder_forward = self.model.forward, self.model.decoder.forward
        self.model.generation_config.cache_implementation = "static"
        self.dynamo: dict = {}
        say(f"[parler] speed settings {self.opts.key()}: {self.opts.to_json()}", flush=True)
        t1 = time.time()
        if not self.opts.eager:
            self.dynamo = dynamo_settings(torch) if self.opts.dynamo else {}
            say(f"[parler] torch._dynamo.config: {self.dynamo}", flush=True)
            self._compile_and_warm(self.opts.compile_mode)
        else:
            self._warm()
        self.warm_s = time.time() - t1
        self.cap_gib = cap_memory(torch, say=say)      # T245 (C-74): after the warm-up, so its peak is inside what was reserved
        if self._on_worker(raise_priority):      # T221: warm: the generation thread no longer runs nice (the handler threads: `_Handler.setup`)
            say("[parler] generation thread: nice 0", flush=True)

    # -------------------------------------------------------------- the one generation thread
    def _executor(self) -> ThreadPoolExecutor:
        pool = self.__dict__.get("_gen_pool")
        if pool is None:
            pool = self._gen_pool = ThreadPoolExecutor(1, thread_name_prefix=GEN_THREAD)
        return pool

    def _on_worker(self, fn, *args, **kwargs):
        """Run `fn` in the generation thread and wait for it (inline when this IS that thread). T218: CUDA-graph trees are thread-local; a generation in
        any other thread records its graphs again."""
        if threading.current_thread().name.startswith(GEN_THREAD):
            return fn(*args, **kwargs)
        return self._executor().submit(fn, *args, **kwargs).result()

    def take_stats(self) -> dict | None:
        """The stats of the last request that this thread made (and forget them)."""
        tls = self.__dict__.get("_tls")
        st = getattr(tls, "last", None) if tls is not None else None
        if tls is not None:
            tls.last = None
        return st

    def _remember(self, st: dict) -> None:
        tls = self.__dict__.get("_tls")
        if tls is None:
            tls = self._tls = threading.local()
        tls.last = st

    # -------------------------------------------------------------- inputs
    def _ntokens(self, piece: str) -> int:
        return len(self.tok(piece).input_ids)

    def _fits(self, piece: str) -> bool:
        return len(piece) <= self.opts.piece_chars and self._ntokens(piece) <= self.opts.buckets[-1]

    def _kwargs(self, text: str, voice: str, bucket: int | None = None) -> dict:
        """The inputs of one piece (at most the largest bucket in tokens: `split_pieces` made sure)."""
        n = self._ntokens(text)
        p = self.tok(text, return_tensors="pt", padding="max_length", max_length=bucket or bucket_for(n, self.opts.buckets), truncation=True).to(self.device)
        ids, mask = self.desc[voice]
        return {"input_ids": ids, "attention_mask": mask, "prompt_input_ids": p.input_ids, "prompt_attention_mask": p.attention_mask}

    def _compiles(self) -> int:
        """Graphs dynamo has compiled so far in this process (0 when it cannot be read): a rise during a request is a compile in that request."""
        try:
            return int(self.torch._dynamo.utils.counters["stats"]["unique_graphs"])
        except Exception:  # noqa: BLE001 - a diagnostic only
            return 0

    def _mark(self):
        return getattr(getattr(self.torch, "compiler", None), "cudagraph_mark_step_begin", None)

    def _generate(self, kwargs: dict, rec: dict | None = None, stop=None, **extra):
        """One `generate` in the generation thread. `rec` (a dict) receives the `StepClock.stats` of it and the dynamo compiles during it."""
        return self._on_worker(self._generate_here, kwargs, rec, extra, stop)

    def _generate_here(self, kwargs: dict, rec: dict | None, extra: dict, stop=None):
        mark = self._mark() if self.opts.step_marks != "off" else None
        if mark is not None:
            mark()      # a new iteration: the outputs of the previous generation are dead, the warmed graph path is replayed from its root
        clock = StepClock(mark if self.opts.step_marks == "step" else None, stop=stop)
        try:
            from transformers import LogitsProcessorList
            processors = LogitsProcessorList([clock])
        except ImportError:
            processors = [clock]
        c0 = self._compiles()
        self.torch.manual_seed(SEED)      # the same sentence sounds the same every time
        out = self.model.generate(**kwargs, do_sample=True, max_new_tokens=self.opts.max_new_tokens, logits_processor=processors, **extra)
        if rec is not None:
            rec.update(clock.stats(), compiles=self._compiles() - c0)
        return out

    def _piece_rec(self, piece: str, bucket: int | None = None) -> dict:
        n = self._ntokens(piece)
        b = bucket or bucket_for(n, self.opts.buckets)
        return {"tokens": n, "bucket": b, "compiled": bool(self.compiled and b in self.opts.buckets and n <= b)}

    def _filler(self, bucket: int) -> str:
        """A text of about `bucket` tokens (and at most `piece_chars`): the longest prompt the bucket gets, to warm its longest generation."""
        text = ""
        for w in FILLER_WORDS * 4:
            trial = f"{text} {w}".strip()
            if len(trial) > self.opts.piece_chars or self._ntokens(trial) > bucket - 1:
                break
            text = trial
        return text + "."

    def _trim(self) -> None:
        """T218: the allocator's cached-but-unused blocks (the audio decoder's activations of the last request) go back to the driver."""
        cuda = self.torch.cuda
        try:
            if cuda.memory_reserved() - cuda.memory_allocated() > TRIM_BYTES:
                cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 - memory trimming is never worth a failed request
            self.say(f"[parler] trim skipped: {type(e).__name__}: {e}", flush=True)

    # -------------------------------------------------------------- warm-up
    def _warm(self) -> None:
        """Everything a real first request uses, so the first one is as fast as the second. Largest bucket first: transformers allocates a NEW static cache
        when a call needs a longer one than the cache it holds, and the graphs compiled against the old cache would be recompiled. Per bucket: a short
        text and a bucket-filling text (different generation lengths), each twice (compile, then the CUDA graphs of reduce-overhead). Then, twice, the
        alert sentences themselves (`WARM_SENTENCES`) through `synth` and through `stream` (the audio decoder at every chunk size, the streamer, the
        pieces and buckets of a real request); each logs its steps and ms per step. All of it runs in the generation thread of the requests."""
        voice = next(iter(VOICES))
        for b in sorted(self.opts.buckets, reverse=self.opts.warm_order == "largest_first"):
            for text in (WARM_TEXT, self._filler(b)):
                kw = self._kwargs(text, voice, bucket=b)
                for _ in range(2):
                    self._generate(kw)
            self.torch.cuda.synchronize()
            self.say(f"[parler] warmed bucket {b}", flush=True)
        long_text = self._filler(self.opts.buckets[0])
        synth_ms, first_ms = [], []      # the second pass: what a warm request costs (the clients' wait before Psi speaks is derived from it)
        for pass_no in (1, 2):
            for text in WARM_SENTENCES:
                t0 = time.perf_counter()
                self.synth(text, voice)
                st = self.take_stats() or {}
                if pass_no == 2 and st.get("server_ms"):
                    synth_ms.append(st["server_ms"])
                self.say(f"[parler] warm {pass_no} /tts {text!r}: {(time.perf_counter() - t0) * 1000:.0f} ms, {st.get('frames')} frames at {st.get('step_ms')} ms, "
                         f"slow steps {st.get('slow_steps')}, compiles {st.get('compiles')}", flush=True)
            for text in (long_text, WARM_SENTENCES[0]):      # a text long enough for every chunk size, and the Alert sentence
                t0 = time.perf_counter()
                n = sum(1 for _ in self.stream(text, voice))
                st = self.take_stats() or {}
                if pass_no == 2 and text != long_text and st.get("first_chunk_ms"):
                    first_ms.append(st["first_chunk_ms"])
                self.say(f"[parler] warm {pass_no} /stream {text!r}: {(time.perf_counter() - t0) * 1000:.0f} ms, {n} chunks, first chunk {st.get('first_chunk_ms')} ms, "
                         f"{st.get('frames')} frames", flush=True)
        self.synth_ms = round(statistics.median(synth_ms), 1) if synth_ms else None
        self.first_chunk_ms = round(statistics.median(first_ms), 1) if first_ms else None
        self.torch.cuda.synchronize()
        gc.collect()
        self.torch.cuda.empty_cache()      # the free blocks of the allocator go back to the driver: `nvidia-smi` shows what is held (graphs, cache, weights)

    def _compile_and_warm(self, mode: str) -> None:
        t0 = time.time()
        try:
            if self.opts.compile_target == "decoder":
                self.model.decoder.forward = self.torch.compile(self.model.decoder.forward, mode=mode)
            else:
                self.model.forward = self.torch.compile(self.model.forward, mode=mode)
            self._warm()
            self.compiled = True
            self.say(f"[parler] torch.compile({mode}, {self.opts.compile_target}) warm-up: {time.time() - t0:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001 - a slow eager voice is better than none; the client's 1.5 s rule falls back to Kokoro
            self.compile_error = f"{type(e).__name__}: {e}"
            self.say(f"[parler] torch.compile FAILED, using the eager model: {self.compile_error}", flush=True)
            self.model.forward, self.model.decoder.forward = self._eager_forward, self._eager_decoder_forward
            self.model.generation_config.cache_implementation = None
            self._warm()

    # -------------------------------------------------------------- generation
    def pieces(self, text: str) -> list[str]:
        return split_pieces(text, self._fits) or [text]

    def synth(self, text: str, voice: str, stop=None) -> np.ndarray:
        t0 = time.perf_counter()
        with self.lock:
            lock_ms = (time.perf_counter() - t0) * 1000
            gap = np.zeros(int(PIECE_GAP_S * self.rate), dtype=np.float32)
            parts: list[np.ndarray] = []
            pieces, recs = self.pieces(text), []
            for piece in pieces:
                rec = self._piece_rec(piece)
                if stop is not None and stop():      # T221: a background request gives way between two pieces (and, in `_generate`, between two steps)
                    raise Preempted("a live request is waiting")
                out = self._generate(self._kwargs(piece, voice), rec=rec, stop=stop)
                recs.append(rec)
                parts += [out.float().cpu().numpy().reshape(-1).astype(np.float32), gap]
            audio = np.concatenate(parts[:-1])
            self._trim()
            self._remember(request_stats("/tts", text, pieces, recs, t0) | {"lock_ms": round(lock_ms, 1)})
            return audio

    def _streamer(self):
        """`ParlerTTSStreamer` with a small first chunk (T217: the first chunk holds 0.25 s of audio and goes out as soon as it is decoded). The
        parler-tts streamer decodes the whole token cache every `play_steps` frames and sends all of it but the last `stride` samples (the
        decoder's tail is not final). The audio of n frames is (n - num_codebooks) frames long (the delay pattern), so a chunk of
        STREAM_CHUNKS_S[i] seconds is due at n = (frames sent so far) + that chunk + num_codebooks + the frames of `stride`; a decode that has
        nothing to send yet is repeated at the next frame. T218: it times each decode (`dac_ms`, the first one's start `first_decode_t` and length)."""
        from parler_tts import ParlerTTSStreamer
        cfg = self.model.audio_encoder.config
        frame_rate = cfg.frame_rate
        steps = [max(1, int(frame_rate * s)) for s in self.opts.stream_chunks_s]
        hop = max(1, int(cfg.sampling_rate // frame_rate))      # samples of one frame
        torch = self.torch

        class Streamer(ParlerTTSStreamer):
            def __init__(me, *a, **k):
                super().__init__(*a, **k)
                me.n_chunks = 0
                me.next_at = steps[0] + me.decoder.num_codebooks + -(-me.stride // hop)
                me.dac_ms: list[float] = []
                me.first_decode_t: float | None = None      # perf_counter when the first decode that sent audio began
                me.first_decode_ms = 0.0
                me.first_decode_frames = 0

            def put(me, value):
                if value.shape[0] // me.decoder.num_codebooks > 1:
                    raise ValueError("only batch size 1 is supported")
                me.token_cache = value if me.token_cache is None else torch.concatenate([me.token_cache, value[:, None]], dim=-1)
                n = me.token_cache.shape[-1]
                if n < me.next_at:
                    return
                t = time.perf_counter()
                audio = me.apply_delay_pattern_mask(me.token_cache)
                ms = (time.perf_counter() - t) * 1000
                me.dac_ms.append(ms)
                end = len(audio) - me.stride
                if end <= me.to_yield:      # nothing final to send yet: decode again at the next frame
                    me.next_at = n + 1
                    return
                if me.first_decode_t is None:
                    me.first_decode_t, me.first_decode_ms, me.first_decode_frames = t, ms, n
                me.on_finalized_audio(audio[me.to_yield: end])
                me.to_yield = end
                me.n_chunks += 1
                me.next_at = n + steps[min(me.n_chunks, len(steps) - 1)]
        return Streamer(self.model, device=self.device, play_steps=steps[-1])

    def _stream_piece(self, piece: str, voice: str, rec: dict | None = None, t0: float | None = None):
        streamer = self._streamer()
        errors: list[BaseException] = []
        rec = {} if rec is None else rec

        def run() -> None:
            try:
                self._generate(self._kwargs(piece, voice), rec=rec, streamer=streamer)
            except BaseException as e:  # noqa: BLE001 - the consumer must not wait for an end that never comes
                errors.append(e)
                streamer.on_finalized_audio(np.zeros(0, dtype=np.float32), stream_end=True)
        done = self._executor().submit(run)      # T218: the generation thread of the warm-up, not a new thread (CUDA-graph trees are thread-local)
        try:
            for chunk in streamer:
                if "first_chunk_ms" not in rec and t0 is not None and len(chunk):
                    rec["first_chunk_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                yield np.asarray(chunk, dtype=np.float32).reshape(-1)
        finally:
            done.result()
            rec["chunks"], rec["chunk_dac_ms"] = streamer.n_chunks, round(sum(streamer.dac_ms), 1)
            if streamer.first_decode_t is not None and t0 is not None:
                rec["first_decode_at_ms"] = round((streamer.first_decode_t - t0) * 1000, 1)      # request start to the start of the first decode that sent audio
                rec["first_decode_ms"], rec["first_decode_frames"] = round(streamer.first_decode_ms, 1), streamer.first_decode_frames
        if errors:
            raise errors[0]

    def stream(self, text: str, voice: str):
        """Float32 chunks as the model produces them, piece after piece (a gap between two). The lock is held until the generator ends."""
        t0 = time.perf_counter()
        with self.lock:
            lock_ms = (time.perf_counter() - t0) * 1000
            gap = np.zeros(int(PIECE_GAP_S * self.rate), dtype=np.float32)
            pieces, recs = self.pieces(text), []
            try:
                for i, piece in enumerate(pieces):
                    if i:
                        yield gap
                    rec = self._piece_rec(piece)
                    recs.append(rec)
                    yield from self._stream_piece(piece, voice, rec, t0 if i == 0 else None)
            finally:
                self._trim()
                self._remember(request_stats("/stream", text, pieces, recs, t0) | {"lock_ms": round(lock_ms, 1)})

    def info(self) -> dict:
        t = self.torch.cuda
        return {"load_s": round(self.load_s, 1), "warm_s": round(self.warm_s, 1), "compiled": self.compiled, "compile_error": self.compile_error,
                "dynamo": self.dynamo, "synth_ms": self.synth_ms, "first_chunk_ms": self.first_chunk_ms, "cpu": cpu_limits(),
                "peak_gib": round(t.max_memory_allocated() / 2**30, 2), "allocated_gib": round(t.memory_allocated() / 2**30, 2),
                "reserved_gib": round(t.memory_reserved() / 2**30, 2), "cap_gib": getattr(self, "cap_gib", None), "max_new_tokens": self.opts.max_new_tokens, "buckets": list(self.opts.buckets),
                "speed": self.opts.to_json(), "speed_key": self.opts.key()}


# ------------------------------------------------------------------------------------------------ HTTP
class ParlerHttp(ThreadingHTTPServer):
    """`engine` is None until the model is loaded (`ready` False); then an object with `rate`, `synth(text, voice)`, `stream(text, voice)`
    and `info()` (and, optionally, `take_stats()`). `error` holds the text of a failed load; `last_request` the stats of the last finished request."""
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, engine=None, say=print) -> None:
        super().__init__(addr, _Handler)
        self.engine = engine
        self.error: str | None = None
        self.requests = 0
        self.last_request: dict | None = None
        self.say = say
        self.gate = PriorityGate()      # T221: live requests before background ones; the engine is asked for one request at a time

    @property
    def ready(self) -> bool:
        return self.engine is not None

    def handle_error(self, request, client_address) -> None:
        """A client that went away mid-answer (the container gave up on a slow stream) is not an error worth a traceback."""
        if not isinstance(sys.exc_info()[1], ConnectionError | TimeoutError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ParlerHttp

    def setup(self) -> None:
        super().setup()
        if not _NO_NICE:
            raise_priority()      # T221: a handler thread inherits the niceness of the main thread (the compile's)
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)      # T218: a small chunk is sent at once, not after the peer's delayed ACK
        except OSError:
            pass

    def log_message(self, *a) -> None:      # one line per request is `_finish` (the client, tts.py, logs its own)
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._json(404, {"detail": "not found"})
            return
        eng = self.server.engine
        info = {"ready": eng is not None, "voices": list(VOICES), "error": self.server.error, "requests": self.server.requests,
                "last_request": self.server.last_request}
        if eng is not None:
            info |= {"rate": eng.rate, **eng.info()}
        self._json(200, info)

    def _request(self) -> tuple[str, str] | None:
        """(text, voice) of a POST body, or None after the error answer was sent."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY:
                raise ValueError("bad body size")
            body = json.loads(self.rfile.read(n))
            text, voice = str(body["text"]).strip(), str(body.get("voice") or next(iter(VOICES)))
            self.background = body.get("background") is True      # T221: pre-synthesis: it gives way to every live request
        except (ValueError, KeyError, TypeError):
            self._json(400, {"detail": "expected a JSON body with text and voice"})
            return None
        if not text:
            self._json(400, {"detail": "no text"})
        elif voice not in VOICES:
            self._json(400, {"detail": f"unknown voice {voice!r}"})
        elif self.server.engine is None:
            self._json(503, {"detail": "not ready"})
        else:
            return text, voice
        return None

    def _stats(self, eng, t_req: float, text: str, extra: dict | None = None) -> dict:
        """The engine's stats of this request (an engine without them: just the times) with `http_ms` = the handler's time not spent in the engine."""
        take = getattr(eng, "take_stats", None)
        st = (take() if take else None) or {"kind": self.path, "text": text[:80], "server_ms": 0.0, "pieces": 1, "prompt_tokens": [], "bucket": [], "compiled": None,
                                           "frames": 0, "prefill_ms": 0.0, "decode_ms": 0.0, "dac_ms": 0.0, "step_ms": 0.0, "slow_steps": 0, "compiles": 0}
        st |= extra or {}
        st["http_ms"] = round(max(0.0, (time.perf_counter() - t_req) * 1000 - st["server_ms"]), 1)
        return st

    def _finish(self, st: dict) -> None:
        self.server.last_request = st
        self.server.say(stats_line(self.path, st), flush=True)

    def do_POST(self) -> None:
        if self.path not in ("/tts", "/stream"):
            self._json(404, {"detail": "not found"})
            return
        t_req = time.perf_counter()
        self.background = False
        req = self._request()
        if req is None:
            return
        eng, (text, voice) = self.server.engine, req
        self.server.requests += 1
        gate = self.server.gate
        try:
            if self.path == "/tts":
                with gate.hold(self.background) as queue_ms:      # T221: the wait for the engine, in the stats line
                    t0 = time.perf_counter()
                    audio = eng.synth(text, voice, stop=gate.should_yield) if self.background else eng.synth(text, voice)
                wav = wav16(audio, eng.rate)
                st = self._stats(eng, t_req, text, {"queue_ms": round(queue_ms, 1), "background": self.background})
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.send_header("X-Sample-Rate", str(eng.rate))
                self.send_header("X-Gen-Ms", f"{(time.perf_counter() - t0) * 1000:.0f}")
                self.send_header("X-Stats", json.dumps(st, separators=(",", ":")))
                self.end_headers()
                self.wfile.write(wav)
                self._finish(st)
            else:
                with gate.hold(False) as queue_ms:
                    self._stream(eng, text, voice, t_req, round(queue_ms, 1))
        except Preempted:      # T221: a live request is waiting; the client (pre-synthesis) asks again later
            self._json(409, {"detail": "preempted"})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - one request failed, the server goes on
            print(f"[parler] {self.path} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            self.close_connection = True      # mid-stream: no end chunk, the client sees an incomplete body
            try:
                self._json(500, {"detail": f"{type(e).__name__}: {e}"})
            except OSError:
                pass

    def _stream(self, eng, text: str, voice: str, t_req: float, queue_ms: float = 0.0) -> None:
        chunks = eng.stream(text, voice)
        first = next(chunks, None)      # the headers go out with the first sound: a failure before it is a plain 500
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Sample-Rate", str(eng.rate))
        self.end_headers()
        first_write_ms = None
        try:
            for c in _chain(first, chunks):
                data = pcm16(c)
                if data:
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                    if first_write_ms is None:
                        first_write_ms = round((time.perf_counter() - t_req) * 1000, 1)
            self.wfile.write(b"0\r\n\r\n")
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
        self._finish(self._stats(eng, t_req, text, {"first_write_ms": first_write_ms, "queue_ms": queue_ms}))


_NO_NICE = int(os.environ.get("LV_PARLER_NICE") or 0) <= 0      # nothing to undo without a nice level


def _chain(first, rest):
    if first is not None:
        yield first
    yield from rest


def serve(engine_factory, host: str = "127.0.0.1", port: int = 0, say=print) -> ParlerHttp:
    """Start the HTTP server (in this thread's caller: `serve_forever` is the caller's) and load the engine in a daemon thread."""
    srv = ParlerHttp((host, port), say=say)

    def load() -> None:
        try:
            srv.engine = engine_factory()
            say("[parler] ready", flush=True)
        except BaseException as e:  # noqa: BLE001 - reported by /health; the parent decides
            srv.error = f"{type(e).__name__}: {e}"
            say(f"[parler] load FAILED: {srv.error}", flush=True)

    threading.Thread(target=load, name="parler-load", daemon=True).start()
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--repo", default=REPO)
    Speed.add_arguments(ap)
    # LV_PARLER_ARGS: more flags from the environment (the process starter of tts.py has no flags for them); they come last and win
    a = ap.parse_args([*(sys.argv[1:] if argv is None else argv), *shlex.split(os.environ.get("LV_PARLER_ARGS", ""))])
    speed = Speed.from_args(a)
    lower_priority()
    srv = serve(lambda: ParlerModel(a.repo, speed=speed), a.host, a.port)
    print(f"[parler] listening on {a.host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
