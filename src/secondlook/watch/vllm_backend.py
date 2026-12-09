"""T156: the proposer VLM on vLLM (cloud). `VllmScorer` is the engine side (frames first, question last, prefix caching on,
first-token log-probabilities); `VllmWatchBackend` has the five methods of `backend.LlamaWatchBackend`.

vLLM is imported only inside `VllmScorer._start_engine` / `_start_async_engine` and the two default factories, so this module loads
on a machine without it. Tests pass `llm` (or `async_llm`), `processor`, `sampling_factory` and `structured_factory` instead.
LV_PROPOSER_ASYNC=1 (off by default) runs the proposer on vLLM's async engine with priority scheduling (`AsyncProposerEngine`).

The text of every question is the one of the llama path (`frames_note` + prompt), so answers are comparable. Several
questions on one window go in ONE `generate` call: the images come first, so the requests share the image prefix and
prefix caching encodes the frames once. Nothing here is measured; vLLM 0.34 argument names are as in
`scripts/modal_bac_vllm.py` (structured outputs: `SamplingParams(structured_outputs=StructuredOutputsParams(json=...))`,
not checked against 0.34 offline).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import io
import itertools
import math
import os
import threading
import time
from collections import deque

from secondlook.eval.vlmlocal import letter_distribution
from secondlook.eval.vlmprobe import LETTERS, NO_WORDS, SPAN_S, YES_WORDS, frames_note
from secondlook.slice.alerts import token_masses
from secondlook.vlm import mcq
from secondlook.watch import ground as G
from secondlook.watch.backend import DESCRIBE_Q, SENTENCE_TOKENS
from secondlook.watch.engines import DOWN, EngineGuard, EngineUnavailable, shutdown_llm
from secondlook.watch.plan import Plan, plan_chain

LONG_SIDE = int(os.environ.get("LV_PROPOSER_LONG_SIDE") or 448)      # frames are resized so the long side is at most this (0 = as given); latency study: fewer image tokens
GPU_UTIL = 0.85
# T236: 4096 -> 2,560 and 16 -> 8, the real need: the longest image prompt is 8 frames x (196 merged tokens of a 448 x 448 frame + 2 vision
# markers) = 1,584 + the frame note, the question and the chat template (about 150) = about 1,740 tokens; a window asks at most plan.MAX_ITEMS
# = 8 questions in one generate call, and the GPU lock serves one call at a time. KV = 8 x 2,560 tokens (modal_live.DEFAULT_GIB has the math).
MAX_MODEL_LEN = 2560
MAX_FRAMES = 8
MAX_NUM_SEQS = 8
LOGPROBS = 20          # candidates per generated token (the vLLM engine cap `max_logprobs` is set to the same)
# T273 (T5): yes/no read with vLLM 0.34.0 `logprob_token_ids` (the yes and no ids read exactly, not capped by max_logprobs; the field as
# in scripts/modal_vjlm_vllm.py) instead of the top LOGPROBS list. T322 (audit F06 3a): on. vLLM 0.34.0 vllm/sampling_params.py lines 367-372:
# "When set, logprobs for exactly these token IDs will be returned, in addition to the sampled token. This is useful for scoring tasks";
# `_validate_logprobs` (lines 943-972) checks only the list length (MAX_LOGPROB_TOKEN_IDS = 128, line 36) and the vocabulary range, not
# max_logprobs. The top-20 read added the smallest listed probability for every absent yes/no variant (`alerts.token_masses`); on the stored
# T273 rows that moved no decision beyond run-to-run noise (4B: 0 flips in 16,296 rows), so the switch is hygiene, not an accuracy change.
EXACT_YES_NO = True
JSON_MAX_TOKENS = 300
MAX_NUM_BATCHED_TOKENS = 8192   # T215 (B-A23): pinned, not left to the engine default (it is the vLLM default for a 48 GB GPU; not measured)
SECS_KEEP = 2000


def image_size_limits(size: dict, long_side: int) -> dict:
    """The processor's `size` dict with `longest_edge` (a pixel count for Qwen-VL processors) capped to a long_side square
    (same rule as `scripts/modal_bac_vllm.image_size_limits`)."""
    out = dict(size)
    cap = long_side * long_side
    out["longest_edge"] = min(int(out["longest_edge"]), cap) if out.get("longest_edge") else cap
    return out


def fit_long_side(img, long_side: int):
    """PIL image shrunk (aspect kept) so its long side is at most `long_side`; unchanged when smaller or `long_side` is 0."""
    w, h = img.size
    if long_side <= 0 or max(w, h) <= long_side:
        return img
    k = long_side / max(w, h)
    return img.resize((max(1, round(w * k)), max(1, round(h * k))))


def decode_frames(frames: list[bytes], long_side: int = LONG_SIDE) -> list:
    """JPEG (or PNG) bytes -> RGB PIL images, long side at most `long_side`."""
    from PIL import Image
    return [fit_long_side(Image.open(io.BytesIO(f)).convert("RGB"), long_side) for f in frames]


def image_only_limits(n_images: int) -> dict:
    """T322 (audit F15): `limit_mm_per_prompt` of an engine that is only sent images: video 0. vLLM 0.34.0 vllm/config/multimodal.py
    `get_limit_per_prompt` (lines 699-712): "Unspecified modality is set to 999 by default"; vllm/multimodal/encoder_budget.py (lines 75-80)
    treats every modality with a limit above 0 as one that passes the encoder tower (its dummy inputs are built and profiled). The Qwen3-VL
    recipe of vLLM sets video 0 for image-only serving."""
    return {"image": int(n_images), "video": 0}


PATCH_PX = 32          # T236: Qwen3-VL turns every 32 x 32 px (16 px patches, merged 2 x 2) into one token
FIT_MARGIN = 16        # T236: tokens kept free below max_model_len (the count of an image is an estimate of the processor's resize)


class PromptTooLong(ValueError):
    """T236: a prompt that does not fit the engine; the message is shown to the user."""

    def __init__(self, tokens: int, room: int) -> None:
        super().__init__(f"the request is too long for the model ({tokens} tokens, at most {room}): say it shorter")
        self.tokens, self.room = tokens, room


def image_tokens(w: int, h: int, long_side: int = LONG_SIDE) -> int:
    """T236: the tokens of one image after the Qwen-VL processor's resize (each side to a multiple of PATCH_PX, the area at most
    `long_side` squared, as `image_size_limits` sets it), plus its two vision markers. An estimate: the check keeps FIT_MARGIN."""
    p = PATCH_PX
    hb, wb = max(p, round(h / p) * p), max(p, round(w / p) * p)
    cap = (long_side or max(w, h)) ** 2
    if hb * wb > cap:
        beta = math.sqrt(h * w / cap)
        hb, wb = max(p, math.floor(h / beta / p) * p), max(p, math.floor(w / beta / p) * p)
    return (hb // p) * (wb // p) + 2


def _max_tokens(sampling) -> int:
    """The answer length of a SamplingParams (or of the dict a test passes)."""
    v = sampling.get("max_tokens") if isinstance(sampling, dict) else getattr(sampling, "max_tokens", None)
    return int(v or 0)


WARM_STAGE = "warmup"       # T246 (C-53): the GPU-lock stage of a restarted engine's warm-up call


def blank_jpeg(size: tuple[int, int] = (64, 48)) -> bytes:
    """T236: one grey JPEG (the warm-up frame of a restarted engine)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, (128, 128, 128)).save(buf, format="JPEG")
    return buf.getvalue()


def first_token_probs(out) -> dict[int, float]:
    """{token id: probability} of the first generated position of one vLLM RequestOutput (needs `logprobs` in the sampling)."""
    try:
        top = out.outputs[0].logprobs[0]
        return {int(tid): math.exp(float(lp.logprob)) for tid, lp in top.items()}
    except (AttributeError, IndexError, TypeError) as e:
        raise RuntimeError(f"unexpected vLLM output shape: {e!r}") from e


# ---------------------------------------------------------------- the async, priority-scheduled engine (LV_PROPOSER_ASYNC=1)
# Why: with the offline `vllm.LLM` (not safe to call from several threads) every proposer call holds the in-process GPU lock
# (`confirm.ModelGate`), so a one-token live check (prefill only, about 0.1 s) waits behind a whole caption (about 0.37 s of decoding)
# or a planner call. vLLM's async engine takes requests from many callers at once: continuous batching puts a check into the next
# engine step next to a caption that is still decoding, chunked prefill splits long prompts so a running decode is not stalled, and the
# "priority" scheduling policy (vLLM 0.34.0 vllm/config/scheduler.py: lower value first, ties by arrival) serves the checks first.
# Same-engine requests therefore no longer need the global lock: the engine itself orders and batches them. The other engines (V-JEPA-LM
# confirm, BAC-4B attribution, SAM, Whisper, Parler) still take the ModelGate as before. The remaining contention: a proposer engine step
# and a kernel of another engine are no longer serialised, so they interleave on the one GPU (both slow down while they overlap); the
# lock only kept them apart, it never made either faster. Off by default: the flag off keeps the offline engine and the lock unchanged.
ASYNC_ENV = "LV_PROPOSER_ASYNC"
PRIORITY_TOP, PRIORITY_MID, PRIORITY_LOW = 0, 1, 5      # live checks / proposer / person checks; planner and memory answers; captions
# gate stage of the calling thread -> vLLM request priority (a stage not listed: PRIORITY_TOP, as the proposer)
STAGE_PRIORITY = {"confirm": PRIORITY_TOP, "person_check": PRIORITY_TOP, "proposer": PRIORITY_TOP, "warmup": PRIORITY_TOP,
                  "planner": PRIORITY_MID, "answer": PRIORITY_MID, "background": PRIORITY_MID,
                  "caption": PRIORITY_LOW, "scene_caption": PRIORITY_LOW, "tts": PRIORITY_LOW}
DEFAULT_STAGE = "proposer"      # the stats label of a call made outside any gate stage


def async_from_env(env=None) -> bool:
    """LV_PROPOSER_ASYNC: "1", "on", "true" or "yes" = the async engine; anything else (unset) = the offline engine."""
    return str((os.environ if env is None else env).get(ASYNC_ENV, "0")).strip().lower() in ("1", "on", "true", "yes")


def stage_priority(stage: str | None) -> int:
    return STAGE_PRIORITY.get(stage or DEFAULT_STAGE, PRIORITY_TOP)


class AsyncStats:
    """Per stage: seconds from submit to the first output (the queue plus the prefill) and from submit to the finished request, of the
    async engine's requests. Thread-safe; the newest `keep` samples of a stage are kept, `n` counts every request."""

    def __init__(self, keep: int = 500) -> None:
        self.keep = keep
        self._lock = threading.Lock()
        self._first: dict[str, deque] = {}
        self._done: dict[str, deque] = {}
        self._n: dict[str, int] = {}

    def record(self, stage: str, first_s: float, done_s: float) -> None:
        with self._lock:
            self._first.setdefault(stage, deque(maxlen=self.keep)).append(float(first_s))
            self._done.setdefault(stage, deque(maxlen=self.keep)).append(float(done_s))
            self._n[stage] = self._n.get(stage, 0) + 1

    @staticmethod
    def _pcts(v) -> dict:
        s = sorted(v)
        return {"p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1]}

    def summary(self) -> dict:
        """{stage: {"n", "first": {"p50", "p95", "max"}, "done": {...}}} in seconds."""
        with self._lock:
            return {k: {"n": self._n[k], "first": self._pcts(self._first[k]), "done": self._pcts(self._done[k])} for k in sorted(self._n)}

    def total(self) -> int:
        with self._lock:
            return sum(self._n.values())

    def line(self) -> str:
        parts = [f"{k} n={d['n']} first p50={d['first']['p50'] * 1000:.0f} ms p95={d['first']['p95'] * 1000:.0f} ms "
                 f"done p50={d['done']['p50'] * 1000:.0f} ms p95={d['done']['p95'] * 1000:.0f} ms" for k, d in self.summary().items()]
        return "[lv-live] proposer async requests (submit -> first token / finish): " + ("; ".join(parts) if parts else "none yet")


ASYNC_RESULT_S = 180.0      # AsyncProposerEngine.generate_many: the longest wait for one call's answers (then RuntimeError)


class AsyncProposerEngine:
    """A vLLM async engine (`AsyncLLM`, or a fake with the same `generate`) driven from synchronous threads: its asyncio loop runs on
    one dedicated thread; `generate_many` submits each request with `asyncio.run_coroutine_threadsafe` (safe from any thread, any number
    of threads at once) and waits for all of them, at most `result_s`: then RuntimeError("proposer request timed out"), so a hung engine
    does not hang its callers and EngineGuard counts it as a failure (restart after `max_fails` in a row; EngineUnavailable would be
    skipped by the guard and a hung engine would never restart).
    `make()` builds the engine ON the loop thread (vLLM's output handler task binds to the running loop); it may return the engine or an
    awaitable of it. `shutdown` cancels the requests in flight (their callers get EngineUnavailable) before the loop stops; a call after
    it raises EngineUnavailable at once."""

    def __init__(self, make, name: str = "proposer-async", result_s: float = ASYNC_RESULT_S) -> None:
        self.loop = asyncio.new_event_loop()
        self._ids = itertools.count()
        self.result_s = result_s
        self.closed = False
        self._tasks: set = set()      # the `_one` tasks running on the loop (cancelled by `shutdown`)
        self.engine = None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()
        try:
            self.engine = asyncio.run_coroutine_threadsafe(self._build(make), self.loop).result()
        except BaseException:
            self._stop_loop()
            raise

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    @staticmethod
    async def _build(make):
        eng = make()
        return await eng if inspect.isawaitable(eng) else eng

    async def _one(self, request, sampling, priority: int, t_submit: float):
        """(final RequestOutput, seconds submit -> first output, seconds submit -> finished). The sampling's default output kind
        (cumulative) makes the last output the whole answer."""
        rid = f"lv-{next(self._ids)}"
        first = final = None
        task = asyncio.current_task()
        self._tasks.add(task)
        try:
            async for out in self.engine.generate(request, sampling, rid, priority=priority):
                if first is None:
                    first = time.perf_counter() - t_submit
                final = out
        finally:
            self._tasks.discard(task)
        if final is None:
            raise RuntimeError(f"vLLM returned no output for request {rid}")
        return final, first, time.perf_counter() - t_submit

    def generate_many(self, requests: list, sampling, priority: int = PRIORITY_TOP) -> list[tuple]:
        """[(output, first_s, done_s)] in request order. The first failing request's error is raised in the caller; the other requests
        of the call are cancelled (vLLM aborts a cancelled request)."""
        if self.closed or not self.loop.is_running():
            raise EngineUnavailable("proposer", DOWN)
        t0 = time.perf_counter()
        deadline = time.monotonic() + self.result_s
        futs = [asyncio.run_coroutine_threadsafe(self._one(r, sampling, priority, t0), self.loop) for r in requests]
        out, err = [], None
        for f in futs:
            try:
                out.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
            except BaseException as e:  # noqa: BLE001 - re-raised below, after the others are cancelled
                if err is None:
                    if isinstance(e, concurrent.futures.TimeoutError):
                        err = EngineUnavailable("proposer", DOWN) if self.closed else RuntimeError("proposer request timed out")
                    elif isinstance(e, concurrent.futures.CancelledError):
                        err = EngineUnavailable("proposer", DOWN) if self.closed else RuntimeError("proposer request cancelled")
                    else:
                        err = e
                    for g in futs:
                        g.cancel()
                    break
        if err is not None:
            raise err
        return out

    def reset_prefix_cache(self):
        async def reset():
            r = self.engine.reset_prefix_cache()
            return await r if inspect.isawaitable(r) else r
        return asyncio.run_coroutine_threadsafe(reset(), self.loop).result()

    def _stop_loop(self) -> None:
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(10.0)
        if not self.loop.is_running() and not self.loop.is_closed():
            self.loop.close()

    async def _cancel(self, tasks) -> None:
        tasks = [t for t in tasks if t is not asyncio.current_task() and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def shutdown(self) -> None:
        """The requests in flight are cancelled (their callers get EngineUnavailable), the engine's own `shutdown` (sync in vLLM 0.34.0)
        is run on the loop thread, every task left on the loop is cancelled and awaited, then the loop stopped. A dead engine's error is
        ignored."""
        self.closed = True
        if self.loop.is_running():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self._cancel(list(self._tasks)), self.loop).result(10.0)
        fn = getattr(self.engine, "shutdown", None)
        if callable(fn) and self.loop.is_running():
            async def stop():
                r = fn()
                if inspect.isawaitable(r):
                    await r
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(stop(), self.loop).result(60.0)
        if self.loop.is_running():
            async def rest():
                await self._cancel(asyncio.all_tasks())
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(rest(), self.loop).result(10.0)
        self.engine = None
        self._stop_loop()


def engine_kwargs(model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization, size) -> dict:
    """The arguments of the proposer engine, the same for `vllm.LLM` and the async engine's `AsyncEngineArgs`."""
    return dict(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_util,
                max_num_seqs=max_num_seqs, max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, mm_processor_kwargs={"size": size},
                limit_mm_per_prompt=image_only_limits(max_frames), enable_prefix_caching=True,
                enforce_eager=False, seed=0, max_logprobs=logprobs,
                **({"quantization": quantization} if quantization else {}))


def _default_sampling(**kw):
    from vllm import SamplingParams
    return SamplingParams(**kw)


def _default_structured(schema: dict):
    from vllm.sampling_params import StructuredOutputsParams
    return StructuredOutputsParams(json=schema)


class VllmScorer:
    def __init__(self, model: str, gpu_util: float = GPU_UTIL, max_model_len: int = MAX_MODEL_LEN, *,
                 long_side: int = LONG_SIDE, max_frames: int = MAX_FRAMES, max_num_seqs: int = MAX_NUM_SEQS,
                 logprobs: int = LOGPROBS, llm=None, processor=None, sampling_factory=None,
                 structured_factory=None, exact_yes_no: bool = EXACT_YES_NO, quantization: str | None = None,
                 async_engine: bool | None = None, async_llm=None) -> None:
        # T296: `quantization` is vLLM's online quantisation argument ("fp8"); None for a prequantised checkpoint (vLLM reads its
        # own quantization_config, e.g. Qwen/Qwen3-VL-4B-Instruct-FP8) or for BF16 weights (the opt-out)
        # LV_PROPOSER_ASYNC: `async_engine` None = the environment switch; `async_llm` = an engine with vLLM's async `generate` (tests),
        # wrapped in an AsyncProposerEngine. A given offline `llm` keeps the offline path whatever the switch says.
        self.async_mode = async_llm is not None or (llm is None and (async_from_env() if async_engine is None else bool(async_engine)))
        self.async_stats = AsyncStats()
        if async_llm is not None:
            llm = AsyncProposerEngine(lambda: async_llm)
        self.model, self.long_side, self.logprobs = model, long_side, logprobs
        self.exact_yes_no = bool(exact_yes_no)       # T273: yes/no ids read with logprob_token_ids (engine unchanged)
        self._sp = sampling_factory or _default_sampling
        self._structured = structured_factory or _default_structured
        self.engine_start_s = 0.0
        self.max_model_len, self.max_num_seqs = max_model_len, max_num_seqs      # T236: the prompt check and the batch split
        # T236: the arguments the engine was built with (None when it was given): `restart` builds it again with them
        self._engine_args = None
        if llm is None:
            # T322 (audit F15): `long_side` is passed on, so the processor cap matches the frames `decode_frames` cuts (it read LONG_SIDE)
            self._engine_args = (model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization, long_side)
            t0 = time.perf_counter()
            llm, processor = self._start(*self._engine_args)
            self.engine_start_s = round(time.perf_counter() - t0, 1)
        self.llm, self.proc = llm, processor
        self.guard = EngineGuard("proposer", self.restart if self._engine_args is not None else None)      # T236
        tok = processor.tokenizer
        self.letter_ids = [self._first_id(tok, x) for x in LETTERS]
        self.yes_ids = self._single_ids(tok, YES_WORDS)
        self.no_ids = self._single_ids(tok, NO_WORDS)
        self.calls = 0                   # generate calls
        self.missing_tokens = 0          # wanted tokens absent from the returned candidates
        self.empty_calls = 0             # requests where no wanted token was listed at all
        self.secs: deque[float] = deque(maxlen=SECS_KEEP)    # wall seconds of each generate call (T215, B-A17: the newest only)
        self.last_call_s = 0.0
        self.gate = None                 # T215: a ModelGate (context manager) taken around each generate call, None = no lock
        self._tls = threading.local()

    @staticmethod
    def _first_id(tok, s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"expected single token for {s!r}, got {len(ids)}: {ids}")
        return int(ids[0])

    @staticmethod
    def _single_ids(tok, words) -> list[int]:
        out = {int(ids[0]) for w in words if len(ids := tok.encode(w, add_special_tokens=False)) == 1}
        if not out:
            raise RuntimeError(f"no single-token encoding found for any of {words!r}")
        return sorted(out)

    @staticmethod
    def _yn_prompt(p: str) -> str:
        return p if "yes or no" in p.lower() else p.rstrip() + " Answer yes or no."

    @staticmethod
    def _start_engine(model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization=None, long_side=LONG_SIDE):
        from transformers import AutoProcessor
        from vllm import LLM
        proc = AutoProcessor.from_pretrained(model)
        # T215 (B-A23): the batch budget and the processor size are pinned (frames are already cut to `long_side` by `fit_long_side`;
        # T322: the scorer's own long_side, not the module default)
        size = image_size_limits(dict(proc.image_processor.size), long_side)
        llm = LLM(**engine_kwargs(model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization, size))
        return llm, proc

    @staticmethod
    def _start_async_engine(model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization=None, long_side=LONG_SIDE):
        """LV_PROPOSER_ASYNC: the same engine arguments as `_start_engine`, on vLLM 0.34.0's V1 `AsyncLLM.from_engine_args(AsyncEngineArgs)`
        (vllm/v1/engine/async_llm.py; vllm/engine/arg_utils.py `AsyncEngineArgs(EngineArgs)`), plus `scheduling_policy="priority"`
        (`SchedulerPolicy = Literal["fcfs", "priority"]`), chunked prefill on, and no periodic stats log (as the offline `LLM`)."""
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model)
        size = image_size_limits(dict(proc.image_processor.size), long_side)
        kw = engine_kwargs(model, gpu_util, max_model_len, max_frames, max_num_seqs, logprobs, quantization, size)

        def make():
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
            return AsyncLLM.from_engine_args(AsyncEngineArgs(**kw, scheduling_policy="priority", enable_chunked_prefill=True,
                                                             disable_log_stats=True))
        return AsyncProposerEngine(make), proc

    def _start(self, *args):
        return self._start_async_engine(*args) if self.async_mode else self._start_engine(*args)

    @contextlib.contextmanager
    def priority(self, prio: int):
        """The vLLM priority of this thread's async requests inside the block (over the stage's); no effect on the offline engine."""
        prev = getattr(self._tls, "prio", None)
        self._tls.prio = int(prio)
        try:
            yield
        finally:
            self._tls.prio = prev

    def _priority_set(self) -> bool:
        return getattr(self._tls, "prio", None) is not None

    def _stage(self) -> str | None:
        """The gate stage of the calling thread (the gate is only read for it in async mode, never taken)."""
        fn = getattr(self.gate, "current_stage", None)
        if callable(fn):
            return fn()
        return getattr(getattr(self.gate, "_tls", None), "stage", None)

    @contextlib.contextmanager
    def ungated(self):
        """T215 (B-A10): the calling thread already holds the GPU lock (the caption path): `_generate` does not take it again. In async
        mode a no-op (the lock is never taken for this engine's requests)."""
        prev = getattr(self._tls, "ungated", False)
        self._tls.ungated = True
        try:
            yield
        finally:
            self._tls.ungated = prev

    # ---------------------------------------------------------------- requests

    def _chat(self, n_images: int, text: str) -> str:
        content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]
        return self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    def _requests(self, frames: list[bytes], prompts: list[str], span_s: float | None = None) -> list[dict]:
        """One request per prompt: the same images (decoded once) first, then `frames_note` + the prompt. T303: `span_s` = the seconds
        the frames span, for the note (None = SPAN_S, the window's 4 s)."""
        imgs = decode_frames(frames, self.long_side)
        span = SPAN_S if span_s is None else span_s
        return [{"prompt": self._chat(len(imgs), frames_note(len(imgs), span) + p),
                 "multi_modal_data": {"image": imgs}} for p in prompts]

    # ---------------------------------------------------------------- T236: prompts that fit max_model_len

    def text_tokens(self, text: str) -> int:
        return len(self.proc.tokenizer.encode(text, add_special_tokens=False))

    def request_tokens(self, request: dict) -> int:
        """The prompt tokens of one request: its text (each image is one placeholder token there) plus what vLLM expands every image to."""
        n = self.text_tokens(request.get("prompt", ""))
        for img in (request.get("multi_modal_data") or {}).get("image", []):
            n += image_tokens(*img.size, long_side=self.long_side) - 1
        return n

    def check_fits(self, requests: list, sampling) -> None:
        """PromptTooLong (a ValueError: an input error, not an engine failure) before vLLM is called, when a prompt plus its answer does not
        fit max_model_len; vLLM's own error would fail the whole call with a message the user cannot act on."""
        room = self.max_model_len - _max_tokens(sampling) - FIT_MARGIN
        for r in requests:
            n = self.request_tokens(r)
            if n > room:
                raise PromptTooLong(n, room)

    def json_room(self, system: str, user: str, max_tokens: int = JSON_MAX_TOKENS) -> int:
        """Tokens left for a text-only structured call (`json`) with this system and user text; negative = over max_model_len."""
        chat = self.proc.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return self.max_model_len - max_tokens - FIT_MARGIN - self.text_tokens(chat)

    def _generate(self, requests: list, sampling, guarded: bool = True, priority: int | None = None) -> list:
        """T215 (B-A10): with a `gate` (the in-process GPU lock) only this call holds it; the decoding of the frames and the chat template
        were made by the caller before. A thread that holds the lock itself runs inside `ungated()`. T236: while the engine restarts the call
        raises EngineUnavailable before it waits for the lock; a failure is counted by the guard (`guarded` False: the restart's own warm-up);
        a prompt over max_model_len raises PromptTooLong first. Async mode (LV_PROPOSER_ASYNC): no lock; the requests go to the async
        engine with the priority of `priority()` if set, else `priority` if given, else the caller's gate stage (`STAGE_PRIORITY`)."""
        self.check_fits(requests, sampling)
        if guarded:
            self.guard.check()
        if getattr(self, "async_mode", False):
            return self._generate_async(requests, sampling, guarded, priority)
        gate = None if getattr(self._tls, "ungated", False) else self.gate
        t0 = time.perf_counter()
        try:
            with gate if gate is not None else contextlib.nullcontext():
                t1 = time.perf_counter()
                outs = self.llm.generate(requests, sampling, use_tqdm=False)      # T223 (A-A17): no progress bar line per call in the log
        except Exception as e:
            if guarded:
                self.guard.failed(e)
            raise
        if guarded:
            self.guard.ok()
        self.last_call_s = time.perf_counter() - t1
        self.secs.append(time.perf_counter() - t0)
        self.calls += 1
        if len(outs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(requests)} requests")
        return list(outs)

    def _generate_async(self, requests: list, sampling, guarded: bool, priority: int | None) -> list:
        """The async engine's side of `_generate`: every request submitted at once from this thread (other threads submit theirs at the
        same time), outputs in request order, per-stage first-token and finish seconds in `async_stats`."""
        stage = self._stage()
        override = getattr(self._tls, "prio", None)
        prio = override if override is not None else priority if priority is not None else stage_priority(stage)
        t0 = time.perf_counter()
        try:
            res = self.llm.generate_many(requests, sampling, prio)
        except Exception as e:
            if guarded:
                self.guard.failed(e)
            raise
        if guarded:
            self.guard.ok()
        label = stage or DEFAULT_STAGE
        for _out, first_s, done_s in res:
            self.async_stats.record(label, first_s, done_s)
        self.last_call_s = time.perf_counter() - t0
        self.secs.append(self.last_call_s)
        self.calls += 1
        if len(res) != len(requests):
            raise RuntimeError(f"vLLM returned {len(res)} outputs for {len(requests)} requests")
        return [r[0] for r in res]

    def _first_tokens(self, frames: list[bytes], prompts: list[str], token_ids: list[int] | None = None,
                      span_s: float | None = None) -> list[dict[int, float]]:
        """T236: more questions than the engine's max_num_seqs go in several generate calls of at most max_num_seqs (the frames are
        decoded once; the image prefix stays in the prefix cache between the calls). T273: `token_ids` given = read exactly these ids
        (`logprob_token_ids`) instead of the top `logprobs` candidates."""
        # T303: the span only when given (scripts/modal_molmo2.py overrides `_requests` with the two-argument form)
        reqs = self._requests(frames, prompts) if span_s is None else self._requests(frames, prompts, span_s)
        if token_ids:
            sp = self._sp(max_tokens=1, temperature=0.0, logprob_token_ids=list(token_ids))
        else:
            sp = self._sp(max_tokens=1, temperature=0.0, logprobs=self.logprobs)
        step = max(1, self.max_num_seqs)
        outs = [o for i in range(0, len(reqs), step) for o in self._generate(reqs[i:i + step], sp)]
        return [first_token_probs(o) for o in outs]

    def reset_prefix_cache(self) -> None:
        self.llm.reset_prefix_cache()

    def restart(self) -> None:
        """T236: the engine again (EngineGuard calls this in its own thread): the old one freed, a new one with the same arguments, one warm
        call (a yes/no on one blank frame, without the guard: the guard says "restarting" until this returns)."""
        old, self.llm = self.llm, None
        shutdown_llm(old)
        del old
        self.llm, self.proc = self._start(*self._engine_args)
        self.warm()

    def warm(self) -> None:
        """T246 (C-53): the warm-up holds the lock under the stage `warmup`, not as a "confirm" (a bare `with gate:` counted it there)."""
        stage = getattr(self.gate, "stage", None)
        with stage(WARM_STAGE) if stage is not None else contextlib.nullcontext():
            self._generate(self._requests([blank_jpeg()], [self._yn_prompt("Is anyone there?")]), self._yes_no_sampling(), guarded=False)

    # ---------------------------------------------------------------- answers

    def _yes_no_ids(self) -> list[int] | None:
        """The ids every yes/no read asks for (`logprob_token_ids`), None = the top `logprobs` list (exact_yes_no off)."""
        return list(self.yes_ids + self.no_ids) if self.exact_yes_no else None

    def _yes_no_sampling(self):
        """T322: the sampling of a yes/no read (and of the warm-up, so its first live read compiles nothing new)."""
        ids = self._yes_no_ids()
        if ids:
            return self._sp(max_tokens=1, temperature=0.0, logprob_token_ids=ids)
        return self._sp(max_tokens=1, temperature=0.0, logprobs=self.logprobs)

    def yes_no_batch(self, frames: list[bytes], questions: list[str], span_s: float | None = None) -> list[tuple[float, float, int]]:
        """[(p_yes, p_no, missing yes/no tokens)] per question, in question order, from ONE generate call. The masses are
        sums over the Yes/No token variants (`alerts.token_masses`); a variant outside the candidates counts as the
        smallest candidate probability and is counted in `missing`. T273: with `exact_yes_no` every variant is read exactly
        (`logprob_token_ids`), so none can be missing."""
        if not questions:
            return []
        out = []
        yn_qs = [self._yn_prompt(q) for q in questions]
        for by_id in self._first_tokens(frames, yn_qs, self._yes_no_ids(), span_s):
            y, n, miss = token_masses(by_id, self.yes_ids, self.no_ids)
            self.missing_tokens += miss
            self.empty_calls += miss == len(self.yes_ids) + len(self.no_ids)
            out.append((y, n, miss))
        return out

    def yes_no(self, frames: list[bytes], q: str, span_s: float | None = None) -> tuple[float, float]:
        y, n, _miss = self.yes_no_batch(frames, [q], span_s)[0]
        return y, n

    def null_requests(self, frames: list[bytes], q: str, null: str) -> list[dict]:
        """T299: the request of `q` with no image content, in the token layout of the window request `_requests(frames, [_yn_prompt(q)])`. grey: as many mid-grey
        frames as `frames`, each of its frame's size (the same image tokens); text: the same text (frame note + question) and no image."""
        q = self._yn_prompt(q)
        if null == "grey":
            imgs = decode_frames([blank_jpeg(im.size) for im in decode_frames(frames, self.long_side)], self.long_side)
            return [{"prompt": self._chat(len(imgs), frames_note(len(imgs), SPAN_S) + q), "multi_modal_data": {"image": imgs}}]
        if null == "text":
            return [{"prompt": self._chat(0, frames_note(len(frames), SPAN_S) + q)}]
        raise ValueError(f"null is grey or text, not {null!r}")

    def yes_no_null(self, frames: list[bytes], q: str, null: str) -> tuple[float, float]:
        """T299: (p_yes, p_no) of `q` on a null input (`null_requests`): the rule's content-free prior."""
        out = self._generate(self.null_requests(frames, q, null), self._yes_no_sampling())[0]
        y, n, miss = token_masses(first_token_probs(out), self.yes_ids, self.no_ids)
        self.missing_tokens += miss
        return y, n

    def text_yes_no(self, prompt: str) -> tuple[float, float]:
        """Auto-select route: (p_yes, p_no) of a text-only yes/no question (no image, no frame note), from the first token's logprobs as
        every yes/no read; nothing is generated beyond that token."""
        out = self._generate([{"prompt": self._chat(0, self._yn_prompt(prompt))}], self._yes_no_sampling())[0]
        y, n, miss = token_masses(first_token_probs(out), self.yes_ids, self.no_ids)
        self.missing_tokens += miss
        return y, n

    def letters(self, frames: list[bytes], prompt: str, n: int, span_s: float | None = None) -> list[float]:
        """Probabilities of the first `n` option letters, renormalised over the letters found (a missing one gets 0). T322: `span_s` as in
        `yes_no_batch` (None = SPAN_S)."""
        by_id = self._first_tokens(frames, [prompt], None, span_s)[0]
        p, miss = letter_distribution(by_id, self.letter_ids[:n])
        self.missing_tokens += miss
        self.empty_calls += miss == n
        return list(p)

    def pick_letters(self, room: bytes, closeups: list[bytes], prompt: str, n: int, room_side: int = 640) -> list[float]:
        """Follow without a tap (auto_select.pick): the probabilities of the first `n` option letters for one picture of the room
        (long side `room_side`: people are small in it) and a close-up of each marked person (the proposer's long side). Not a
        time window: no frame note."""
        imgs = decode_frames([room], max(self.long_side, room_side)) + (decode_frames(closeups, self.long_side) if closeups else [])
        req = {"prompt": self._chat(len(imgs), prompt), "multi_modal_data": {"image": imgs}}
        out = self._generate([req], self._sp(max_tokens=1, temperature=0.0, logprobs=self.logprobs))[0]
        p, miss = letter_distribution(first_token_probs(out), self.letter_ids[:n])
        self.missing_tokens += miss
        self.empty_calls += miss == n
        return list(p)

    def image_yes(self, image: bytes, prompt: str) -> float:
        """Follow without a tap: P(yes) of a yes/no question about ONE picture (a person's close-up), no frame note."""
        imgs = decode_frames([image], self.long_side)
        out = self._generate([{"prompt": self._chat(1, self._yn_prompt(prompt)), "multi_modal_data": {"image": imgs}}],
                             self._yes_no_sampling())[0]
        y, n, miss = token_masses(first_token_probs(out), self.yes_ids, self.no_ids)
        self.missing_tokens += miss
        return y / (y + n) if y + n > 0 else 0.0

    def tags(self, frames: list[bytes], q: str, tokens: list[str], span_s: float | None = None) -> list[float]:
        """Probability of each answer token as the first generated token, renormalised over `tokens`. T322: `span_s` as in `yes_no_batch`."""
        by_id = self._first_tokens(frames, [q], None, span_s)[0]
        p, miss = letter_distribution(by_id, [self._first_id(self.proc.tokenizer, t) for t in tokens])
        self.missing_tokens += miss
        self.empty_calls += miss == len(tokens)
        return list(p)

    def describe(self, frames: list[bytes], q: str, max_tokens: int = 12, span_s: float | None = None) -> str:
        """T322: `span_s` as in `yes_no_batch` (None = SPAN_S)."""
        reqs = self._requests(frames, [q]) if span_s is None else self._requests(frames, [q], span_s)
        out = self._generate(reqs, self._sp(max_tokens=max_tokens, temperature=0.0))[0]
        return str(out.outputs[0].text).strip()

    def json(self, system: str, user: str, schema: dict, max_tokens: int = JSON_MAX_TOKENS) -> str:
        """One text-only call, temperature 0, the answer constrained to `schema` by vLLM structured outputs."""
        chat = self.proc.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        sp = self._sp(max_tokens=max_tokens, temperature=0.0, structured_outputs=self._structured(schema))
        # async mode: the planner's and the memory asker's structured calls rank below the live checks (PRIORITY_MID)
        with contextlib.nullcontext() if self._priority_set() else self.priority(PRIORITY_MID):
            out = self._generate([{"prompt": chat}], sp)[0]
        return str(out.outputs[0].text)

    def ground(self, frames: list[bytes], text: str, schema: dict, max_tokens: int) -> str:
        """T301: one grounding call: the images (the newest 1-2 frames of a fired window, long side LONG_SIDE as every proposer call),
        then the text alone (no frames note: the cookbook's form is image + instruction), temperature 0, the answer constrained to
        `schema` (guided JSON). -> the answer text."""
        imgs = decode_frames(frames, self.long_side)
        sp = self._sp(max_tokens=max_tokens, temperature=0.0, structured_outputs=self._structured(schema))
        out = self._generate([{"prompt": self._chat(len(imgs), text), "multi_modal_data": {"image": imgs}}], sp)[0]
        return str(out.outputs[0].text)

    def stats(self) -> dict:
        return {"calls": self.calls, "missing_tokens": self.missing_tokens,
                "calls_without_any_wanted_token": self.empty_calls, "engine_start_s": self.engine_start_s,
                "exact_yes_no": self.exact_yes_no}


class VllmWatchBackend:
    """The interface of `LlamaWatchBackend`: plan, score_yes, score_options, score_tags, describe."""

    span_note = True     # T303: score_yes takes `span_s` (the second look's clip spans 2 or 6 s, not the window's 4 s)

    def __init__(self, scorer: VllmScorer) -> None:
        self.sc = scorer

    def ask(self, system: str, user: str, schema: dict, step: str) -> str:
        return self.sc.json(system, user, schema)

    def plan(self, instruction: str, current: list[str]) -> Plan:
        """T236: the prompts are built to fit the engine (`VllmScorer.json_room`)."""
        room = getattr(self.sc, "json_room", None)
        return plan_chain(self.ask, instruction, current, room=room if callable(room) else None)

    def score_yes(self, frames: list[bytes], question: str, span_s: float | None = None) -> tuple[float, float]:
        """T303: `span_s` (None = the window's 4 s) only changes the frame note of the prompt (the second look's anchored clip)."""
        return self.sc.yes_no(frames, question, span_s)

    def score_yes_batch(self, frames: list[bytes], questions: list[str], span_s: float | None = None) -> list[tuple[float, float]]:
        """T215 (B-A8): the (yes, no) of every question of a window from ONE generate call (the frames are decoded once, the image prefix
        is shared through the prefix cache). T322: `span_s` as in `score_yes` (None = the window's 4 s)."""
        return [(y, n) for y, n, _miss in self.sc.yes_no_batch(frames, questions, span_s)]

    def score_yes_null(self, frames: list[bytes], question: str, null: str) -> tuple[float, float]:
        """T299: the (yes, no) of `question` with no image content (`VllmScorer.null_requests`); `frames` give the count and size."""
        return self.sc.yes_no_null(frames, question, null)

    def score_options(self, frames: list[bytes], question: str, options: list[str], span_s: float | None = None) -> list[float]:
        """T322: `span_s` as in `score_yes` (None = the window's 4 s)."""
        return self.sc.letters(frames, mcq.build_prompt(options, question), len(options) + 1, span_s)

    def pick_people(self, room: bytes, closeups: list[bytes], question: str, options: list[str]) -> list[float]:
        """Follow without a tap: which marked person `question` means (`VllmScorer.pick_letters`); the last value is "none"."""
        return self.sc.pick_letters(room, closeups, mcq.build_prompt(options, question), len(options) + 1)

    def person_matches(self, closeup: bytes, question: str) -> float:
        """Follow without a tap: P(yes) that the person in `closeup` is the one `question` asks about (the second, independent read)."""
        return self.sc.image_yes(closeup, question)

    def score_tags(self, frames: list[bytes], question: str, tokens: list[str], span_s: float | None = None) -> list[float]:
        """T322: `span_s` as in `score_yes` (None = the window's 4 s)."""
        return self.sc.tags(frames, question, tokens, span_s)

    def describe(self, frames: list[bytes], span_s: float | None = None) -> str:
        """T322: `span_s` as in `score_yes` (None = the window's 4 s)."""
        return self.sc.describe(frames, DESCRIBE_Q, SENTENCE_TOKENS, span_s)

    def ground(self, frames: list[bytes], phrase: str) -> list[list[float]]:
        """T301: 0-1000 boxes of "the person who <phrase>" in the newest of `frames` ([] = nobody); GroundParseError on an answer
        that is not a list of boxes."""
        return G.parse(self.sc.ground(frames, G.prompt(phrase, len(frames)), G.SCHEMA, G.MAX_TOKENS))

    def route_yes(self, prompt: str) -> tuple[float, float]:
        """Auto-select route (`auto_select.route`): (p_yes, p_no) of a text-only yes/no question."""
        return self.sc.text_yes_no(prompt)

    def ground_text(self, frames: list[bytes], prompt: str) -> list[list[float]]:
        """Auto-select locate: 0-1000 boxes for a full grounding `prompt` (`auto_select.LOCATE_Q`) in the newest of `frames`."""
        return G.parse(self.sc.ground(frames, prompt, G.SCHEMA, G.MAX_TOKENS))
