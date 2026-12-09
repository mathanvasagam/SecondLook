"""T236: engines that die are restarted in place.

24 Nov: the proposer's vLLM EngineCore ran out of GPU memory and died; every later window failed with `EngineDeadError` and the user saw
"plan call failed: EngineDeadError" until the container was stopped. An `EngineGuard` sits in front of one engine (the proposer, BAC-4B,
V-JEPA-LM, Whisper): a call that raises EngineDeadError, or the second failure in a row of any other kind (input errors, ValueError, do not
count), starts a restart in a thread of its own: `restart()` of the engine frees it (`shutdown_llm`), builds it again with the same arguments
and warms it up. Meanwhile every call raises `EngineUnavailable` at once (the window loop skips the engine, a plan call says it is
restarting), and `REGISTRY.note()` is the "restarting <engine>" status the dashboard and the phone show (not spoken). A restart that fails is
tried again after `retry_s`, up to `tries` times; after that the engine is "down" and the next call after the cycle's delay tries once more.
T356 (F28-4a/4b): the delay grows with each consecutive down cycle (`retry_s` x RESTART_BACKOFF**(k-1), at most RESTART_RETRY_MAX_S, less
up to RESTART_JITTER of it at random), and after DOWN_CYCLES_MAX down cycles in a row the engine is "down for good" (FAILED): calls are
refused and nothing restarts it on its own; an explicit `restart()` still does and starts the count again, as does a restart that works.

No vLLM import here; `shutdown_llm` only calls what the object has.
"""
from __future__ import annotations

import contextlib
import gc
import random
import sys
import threading
import time

DEAD_ERRORS = ("EngineDeadError",)       # vLLM v1: the engine core process is gone; nothing on this engine works until it is rebuilt
FAILS_TO_RESTART = 2                     # any other failure this many times in a row restarts the engine too
RESTART_TRIES = 3
RESTART_RETRY_S = 30.0
RESTART_BACKOFF = 2.0                    # T356: growth factor of the delay between consecutive down cycles
RESTART_RETRY_MAX_S = 600.0              # T356: cap of that delay
RESTART_JITTER = 0.1                     # T356: up to this fraction of the delay is taken off at random (cycles of engines spread out)
DOWN_CYCLES_MAX = 5                      # T356: after this many down cycles in a row the engine is down for good
CUDA_MARKERS = ("cuda", "cublas", "cudnn", "out of memory", "outofmemoryerror", "nccl")
OK, RESTARTING, DOWN, FAILED = "ok", "restarting", "down", "failed"


class EngineUnavailable(RuntimeError):
    """A call to an engine that is restarting (or down) was skipped; the message is readable."""

    def __init__(self, engine: str, state: str) -> None:
        what = {RESTARTING: "restarting", FAILED: "down for good (it needs an explicit restart)"}.get(state, "down (it is tried again shortly)")
        super().__init__(f"the {engine} engine is {what}; try again in a moment")
        self.engine, self.state = engine, state


def is_dead(e: BaseException) -> bool:
    """True for vLLM's EngineDeadError (by class name, so this module needs no vLLM), also when it is the cause of `e`."""
    seen = 0
    while e is not None and seen < 5:
        if any(c.__name__ in DEAD_ERRORS for c in type(e).__mro__):
            return True
        e, seen = e.__cause__ or e.__context__, seen + 1
    return False


def is_cuda_error(e: BaseException) -> bool:
    """True for a CUDA failure (out of memory, CUBLAS_STATUS_ALLOC_FAILED, ...): by the class name and the message."""
    text = f"{type(e).__name__} {e}".lower()
    return any(m in text for m in CUDA_MARKERS)


def counts_as_failure(e: BaseException) -> bool:
    """A failure of the engine, not of the request: ValueError / TypeError (a prompt too long, a bad argument) do not count."""
    return is_dead(e) or not isinstance(e, ValueError | TypeError)


def empty_cuda_cache() -> None:
    """gc, then the torch allocator's free blocks back to the driver (only when torch is loaded and has a CUDA context)."""
    gc.collect()
    torch = sys.modules.get("torch")
    with contextlib.suppress(Exception):
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def shutdown_llm(llm, after=empty_cuda_cache) -> None:
    """Free a vLLM `LLM`: its engine core is shut down (a dead one is already gone: errors are ignored), then `after()` (gc + empty_cache).
    The caller drops its own reference first."""
    if llm is None:
        return
    eng = getattr(llm, "llm_engine", None)
    for obj in (getattr(eng, "engine_core", None), eng, llm):
        fn = getattr(obj, "shutdown", None) if obj is not None else None
        if callable(fn):
            with contextlib.suppress(Exception):
                fn()
            break
    del llm, eng
    after()


class Registry:
    """The guards of this process: `states()` -> {engine: state} of the engines that are not ok; `note()` -> "restarting proposer" or ""."""

    def __init__(self) -> None:
        self._guards: list[EngineGuard] = []
        self._notes: dict[str, object] = {}      # T246 (C-43): name -> callable() -> a status text or "" (e.g. "Outlines paused")
        self._lock = threading.Lock()

    def add_note(self, name: str, fn) -> None:
        """T246: one more status source of `note()`; a second one of the same name replaces it."""
        with self._lock:
            self._notes[name] = fn

    def remove_note(self, name: str) -> None:
        with self._lock:
            self._notes.pop(name, None)

    def add(self, guard: EngineGuard) -> None:
        with self._lock:
            self._guards = [g for g in self._guards if g.name != guard.name] + [guard]      # a rebuilt object replaces the old one

    def clear(self) -> None:
        with self._lock:
            self._guards = []
            self._notes = {}

    def states(self) -> dict[str, str]:
        with self._lock:
            return {g.name: g.state for g in self._guards if g.state != OK}

    def note(self) -> str:
        st = self.states()
        text = {RESTARTING: "restarting", FAILED: "down for good"}
        parts = [f"{text.get(s, 'down')} {n}" for n, s in st.items()]
        with self._lock:
            notes = list(self._notes.values())
        for fn in notes:
            try:
                text = fn()
            except Exception:  # noqa: BLE001 - a status reading must not break the status line
                text = ""
            if text:
                parts.append(str(text))
        return ", ".join(parts)


REGISTRY = Registry()


class EngineGuard:
    """One engine's calls (`call(fn, ...)`, or `check()` before and `failed(e)` / `ok()` after) and its restart (`restart_fn()`: free,
    rebuild with the same arguments, warm up). `restart_fn` None: the engine cannot be rebuilt here (a test double, a remote engine), its
    failures are only counted. `background` False runs a restart in the caller's thread (tests)."""

    def __init__(self, name: str, restart_fn=None, log=print, fails: int = FAILS_TO_RESTART, tries: int = RESTART_TRIES,
                 retry_s: float = RESTART_RETRY_S, registry: Registry | None = REGISTRY, background: bool = True,
                 sleep=time.sleep, clock=time.monotonic, jitter=random.random, cycles_max: int = DOWN_CYCLES_MAX) -> None:
        self.name, self.restart_fn, self.log = name, restart_fn, log
        self.max_fails, self.tries, self.retry_s, self.background = max(1, int(fails)), max(1, int(tries)), retry_s, background
        self.sleep, self.clock, self.jitter, self.cycles_max = sleep, clock, jitter, max(1, int(cycles_max))
        self.down_cycles = 0             # T356: down cycles in a row (reset by a restart that works and by an explicit restart())
        self.state = OK
        self.fails = 0                   # failures in a row
        self.restarts = 0                # restarts that worked
        self.last_error: str | None = None
        self._retry_at = 0.0
        self._lock = threading.Lock()
        self.thread: threading.Thread | None = None
        if registry is not None and restart_fn is not None:
            registry.add(self)

    def check(self) -> None:
        """Raises EngineUnavailable while the engine is restarting or down (a down engine is tried again once the cycle's delay has
        passed; one down for good is not)."""
        if self.state == OK:
            return
        if self.state == DOWN and self.clock() >= self._retry_at:
            self.restart("retry after a failed restart", explicit=False)
        raise EngineUnavailable(self.name, self.state)

    def ok(self) -> None:
        self.fails = 0

    def failed(self, e: BaseException) -> bool:
        """Count one failed call; -> True when it started a restart."""
        if not counts_as_failure(e) or isinstance(e, EngineUnavailable):
            return False
        with self._lock:
            self.fails += 1
            self.last_error = f"{type(e).__name__}: {e}"[:300]
            due = is_dead(e) or self.fails >= self.max_fails
        if not due:
            return False
        why = "EngineDeadError" if is_dead(e) else f"{self.fails} failures in a row"
        return self.restart(f"{why} (last: {self.last_error})")

    def call(self, fn, *args, **kw):
        self.check()
        try:
            out = fn(*args, **kw)
        except EngineUnavailable:
            raise
        except Exception as e:
            self.failed(e)
            raise
        self.ok()
        return out

    def retry_delay(self, cycle: int) -> float:
        """Delay after down cycle `cycle` (1-based): `retry_s` x RESTART_BACKOFF**(cycle-1), capped, less up to RESTART_JITTER of it."""
        base = min(RESTART_RETRY_MAX_S, self.retry_s * RESTART_BACKOFF ** max(0, cycle - 1))
        return base * (1.0 - RESTART_JITTER * float(self.jitter()))

    def restart(self, why: str, explicit: bool = True) -> bool:
        """Start a restart (one at a time); -> False when one is running already or the engine cannot be rebuilt. `explicit` (any caller
        but the guard's own retry) starts the down-cycle count again, also for an engine that is down for good."""
        if self.restart_fn is None:
            self.log(f"[engines] {self.name}: would restart ({why}) but it has no restart here", flush=True)
            return False
        with self._lock:
            if self.state == RESTARTING:
                return False
            self.state = RESTARTING
            if explicit:
                self.down_cycles = 0
        self.log(f"[engines] restarting {self.name}: {why}", flush=True)
        if self.background:
            self.thread = threading.Thread(target=self._run, name=f"restart-{self.name}", daemon=True)
            self.thread.start()
        else:
            self._run()
        return True

    def _run(self) -> None:
        for attempt in range(1, self.tries + 1):
            t0 = self.clock()
            try:
                self.restart_fn()
            except Exception as e:  # noqa: BLE001 - reported, tried again
                self.log(f"[engines] {self.name}: restart {attempt}/{self.tries} failed: {type(e).__name__}: {e}", flush=True)
                if attempt < self.tries:
                    self.sleep(self.retry_s)
                continue
            with self._lock:
                self.state, self.fails, self.down_cycles = OK, 0, 0
                self.restarts += 1
            self.log(f"[engines] {self.name} restarted in {self.clock() - t0:.1f} s (restart {self.restarts})", flush=True)
            return
        with self._lock:
            self.down_cycles += 1
            cycle = self.down_cycles
            if cycle >= self.cycles_max:
                self.state = FAILED
            else:
                delay = self.retry_delay(cycle)
                self.state, self._retry_at = DOWN, self.clock() + delay
        if cycle >= self.cycles_max:
            self.log(f"[engines] {self.name} is down for good after {cycle} down cycles of {self.tries} failed restarts; "
                     "only an explicit restart tries again", flush=True)
            return
        self.log(f"[engines] {self.name} is down after {self.tries} failed restarts (down cycle {cycle}/{self.cycles_max}); "
                 f"the next call after {delay:.1f} s tries again", flush=True)
