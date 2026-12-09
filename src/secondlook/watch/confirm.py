"""T67: a second opinion on direction (opening / closing, taking / putting) from V-JEPA-LM on Modal.

When the watch loop would alert for item X and the active watches also hold its opposite Y, the alert is held back and
the last 4 s of frames go to a confirmer with one yes/no question for X and one for Y. A worker thread owns the call; the
loop never waits for it and collects answers with `poll()`.

Matching a watch item to a direction pair (`assets/manifests/pairs.json` `direction_pairs`): the planner's label and
question of the item are searched as words. A side of a pair matches when (1) one of the pair's object words (the
`object` field split on "/", plus a plural s) occurs and (2) every word that tells the side from its opposite (the
verb: "opening" against "closing"), reduced to a stem, is the start of an item word that is not an object word.
An item that matches both sides of a pair, or sides of two pairs, is not matched (no confirm, the alert fires as before).
An item has an opposite only when exactly one other watch item matches the other side of the same pair.
"""
from __future__ import annotations

import asyncio
import bisect
import collections
import contextlib
import hmac
import itertools
import json
import math
import os
import pickle
import queue
import re
import statistics
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

MIN_P = 0.8                  # p_yes(X) needed to emit the alert
SPAN_S = 4.0                 # the confirmer sees the last 4 s ...
MAX_FRAMES = 32              # ... as up to 32 frames (the model reads 32)
MODEL_SHORT_SIDE = 384       # V-JEPA-LM input: short side 384, centre crop (vlmprobe.py note); not re-checked on HF
JPEG_QUALITY = 75           # T72: 85 -> 75 (frames are small; the push has to keep up)
MAX_PAYLOAD = int(1.9 * 1024 * 1024)   # Modal sends inputs over 2 MiB through object storage; stay under with margin
ECHO_BYTES = 700_000         # T71: size of an echo payload, about one confirm (32 JPEGs at the model's input size)
LEASE_S = 300.0             # the container lowers the floor itself when nothing renewed the lease for this long
HEARTBEAT_S = 60.0           # the client renews every this many seconds during a session
LEASE_CHECK_S = 30.0
RING_KEEP_S = 8.0            # T72: the server ring keeps the last this many seconds of pushed frames
RING_TOL_S = 0.6             # a wanted time with no stored frame this close is a ring miss
PUSH_PERIOD_S = 2.0          # T72: the client pushes new frames this often (one call per 2 s halves the overhead)
ACK_LAG_S = 0.5              # at an alert, an acknowledged frame older than the window end by more than this -> wait
ACK_WAIT_S = 1.5             # ... up to this long for the next push acknowledgement
PREENCODE_KEEP = 4           # T73: windows whose evidence the server keeps
PROMPT_QUESTIONS = 8         # alert path item 6: questions per session whose prompt embeddings the pre-encoder builds
PUSH_STALE_S = 3.0          # no confirm by window when the newest pushed frame is older than this
_STOP = {"a", "an", "the", "their", "some", "somewhere", "from", "someone", "is", "to", "up", "down", "going", "off", "on"}
_DIR_WORDS = {"up", "down", "off", "on"}
_POSTURE_STEMS = ("stand", "sit", "fall", "lie", "lying")
WS_IDLE_S = 180.0            # T74: the server closes a socket that sent nothing for this long (clients ping every 60 s)
WS_CONFIRM_THREADS = 2       # confirms have threads of their own (a slow pre-encode cannot starve one)
WS_PUSH_THREADS = 2          # ... and so have pushes
WS_AUTH_S = 10.0             # ... and one that has not authenticated this soon
WS_CONFIRM_TIMEOUT_S = 300.0  # client: longest wait for a confirm reply (a cold container loads the model first)
WS_PUSH_TIMEOUT_S = 60.0
WS_PING_TIMEOUT_S = 30.0
WS_OPEN_TIMEOUT_S = 120.0    # a cold container has to start before the upgrade is answered
WS_BACKOFF_MAX_S = 30.0
SAM_PERIOD_S = 0.25          # T86: poll interval of the SAM thread; every person is stepped on the NEWEST ring frame when it is new
SAM_MAX_PEOPLE = 4
# T236 restarted a group's SAM 3 session every 120 steps (the session kept every tracked frame's memory on the GPU, the growth that filled the
# card on 24 Nov). T239: the model prunes its session after every step to what the next step reads (`prune_sam_session`), so the state is
# bounded without a restart: 0 = never restart by step count; a session restarts only when a person is added or removed (T94). A positive
# value still restarts the group after that many steps (tests).
SAM_SESSION_STEPS = 0
POLY_MAX_POINTS = 64         # T228: points of a person's mask outline sent with the SAM box (the live view draws it)
SAM_QUEUE_AGE_S = 0.5       # T215 (B-A21): a SAM step whose frame is older than this queues for the lock (background priority) instead of yielding
STATS_KEEP = 2000            # T215 (B-A17): timing samples kept per list
WARN_EVERY_S = 10.0         # T215 (B-A16): at most one line per source and this many seconds for an error a worker thread swallows
SAM_MAX_LAG_S = 1.0         # T86: pushes arrive in ~1 s batches; step through a batch one period apart, but never on a frame older than this behind the newest
SAM_SEED_WAIT_S = 3.0        # a focus_start whose frame is not in the ring after this long is dropped
SEED_HIST_S = 1.0            # T339 sb1: a restart seeds a person from its newest box only if the mask was there this close to the last step
# T238: the adaptive mask rate (`SamRate`). SAM steps may hold the GPU lock this share of each second: a VLM call that arrives during a step
# waits the rest of it, so the expected extra wait is (duty - duty today) x step / 2; 0.5 keeps every VLM call within 10% of its latency
# today at 1 and at 4 people (budget in docs/DECISIONS.md, T238). The masks are never more frequent than the camera, never rarer than today.
SAM_DUTY = 0.5
SAM_MAX_FPS = 16.0           # the camera's rate (M153)
SAM_POLL_S = 0.02            # the adaptive keeper looks at the ring this often (the fixed one: every period)
SAM_RATE_KEEP = 16           # step times kept per people count (their median sets the rate)
SAM_RATE_MIN_N = 3           # steps measured before the rate leaves the fixed period
SAM_RATE_LOG_S = 10.0        # at most one rate line per this many seconds (and one at every change of the people count)
SAM_FPS_WINDOW_S = 3.0
# T246 (C-43): after a failed SAM step the keeper waits this long before the next one (doubled per failure in a row, reset by a success);
# after SAM_CUDA_RESEED CUDA errors in a row the group's model session is dropped and seeded again from the newest boxes
SAM_BACKOFF_MIN_S = 0.5
SAM_BACKOFF_MAX_S = 8.0
SAM_CUDA_RESEED = 3
# T246 (C-48): every SAM_STATE_CHECK_STEPS steps of a session its tensors are counted; above SAM_STATE_MAX_BYTES it restarts (logged)
SAM_STATE_MAX_BYTES = 200 * 2 ** 20
SAM_STATE_CHECK_STEPS = 30
SAM_SELFCHECK_STEPS = 30     # T246 (C-48): start-up check: steps on one frame; the last SAM_SELFCHECK_TAIL must not grow
SAM_SELFCHECK_TAIL = 10
SAM_SELFCHECK_CAP = 120      # ... when they do, the step cap of T236 is switched back on with this many steps
SAM_STAGE = "sam"            # T246 (C-53): the gate stage of a SAM step (queued or not)
ATTRIB_FRAMES = 8            # T104: ring frames per attribution call, evenly over [t_end - ATTRIB_SPAN_S, t_end]
ATTRIB_SPAN_S = 4.0
ATTRIB_MIN_S = 1.0           # T114: shortest clamped span the server still answers
ATTRIB_MAX_PEOPLE = 4
ATTRIB_TIMEOUT_S = 5.0       # client: no answer by then -> behave as "outline"
ATTRIB_CHECK_ROOM_S = 1.0    # T246 (C-52): the client's wait minus the server's: room for the check itself (87 ms p50 per person)
# server: longest an attribution job waits for the GPU lock (confirms keep priority). T246 (C-52): counted from its arrival, queue
# included, for all its people together: a job past it is dropped, not computed; shorter than the client's wait (was 5.0 = equal)
ATTRIB_WAIT_S = ATTRIB_TIMEOUT_S - ATTRIB_CHECK_ROOM_S
ATTRIB_THR = 0.5             # p_yes a person needs
ATTRIB_BOX_GAP_S = 0.6       # T246 (C-42, switch LV_ATTRIB_GAP_CROPS): a frame is covered by a track box this close (= focus.BOX_MAX_GAP_S) ...
ATTRIB_MIN_COVERED = 4       # ... and a person needs this many covered frames of ATTRIB_FRAMES for a check
TOKEN_PATH = Path.home() / ".config" / "secondlook" / "confirm_token"
PAIRS_PATH = Path(__file__).resolve().parents[3] / "assets" / "manifests" / "pairs.json"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _stem(w: str) -> str:
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2]:
            w = w[:-1]
    return w


def load_pairs(path: str | Path = PAIRS_PATH) -> list[dict]:
    """[{"f": forward class name, "b": backward class name, "objects": set of object words}] from direction_pairs."""
    out = []
    for p in json.loads(Path(path).read_text())["direction_pairs"]:
        objs = set()
        for o in re.split(r"[/ ]+", p["object"].lower()):
            if o:
                objs |= {o, o + "s"}
        out.append({"f": p["forward"]["name"], "b": p["backward"]["name"], "objects": objs})
    return out


def _side_matches(words: set[str], side: str, other: str, objects: set[str]) -> bool:
    has_obj = bool(words & objects) or (
        "body" in objects and any(w.startswith(v) for w in words for v in _POSTURE_STEMS)
    )
    if not has_obj:
        return False
    mine = {_stem(w) for w in _words(side) - _STOP} - {_stem(w) for w in _words(other) - _STOP}
    mine -= {_stem(w) for w in objects}
    if not mine:
        stop = _STOP - _DIR_WORDS
        mine = {_stem(w) for w in _words(side) - stop} - {_stem(w) for w in _words(other) - stop}
        mine -= {_stem(w) for w in objects}
    if not mine:
        return False
    cand = [w for w in words if w not in objects]
    return all(any(w.startswith(s) for w in cand) for s in mine)


def match_item(label: str, question: str, pairs: list[dict]) -> tuple[int, str] | None:
    """(pair index, "f" or "b") of a watch item, or None when it matches no side, both sides, or two pairs."""
    words = _words(f"{label} {question}")
    hits = []
    for i, p in enumerate(pairs):
        f = _side_matches(words, p["f"], p["b"], p["objects"])
        b = _side_matches(words, p["b"], p["f"], p["objects"])
        if f != b:
            hits.append((i, "f" if f else "b"))
        elif f and b:
            return None
    return hits[0] if len(hits) == 1 else None


def yes_no_question(class_name: str) -> str:
    """The wording the slice-3 V-JEPA-LM backend used (T57: vlmprobe.prompt_yesno(phrase(class name)))."""
    from secondlook.eval import vlmprobe as vp
    return vp.prompt_yesno(vp.phrase(class_name))


@dataclass
class Opposite:
    key: int                 # pair index
    x_side: str              # "f" or "b": the side of the alerting item
    y_label: str             # the label of the opposite watch item


def find_opposite(label: str, items, pairs: list[dict]) -> Opposite | None:
    """`items`: the active WatchItems. The opposite item of `label`, or None (no match, or not exactly one opposite)."""
    me = next((w for w in items if w.label == label), None)
    if me is None:
        return None
    m = match_item(me.label, me.question, pairs)
    if m is None:
        return None
    key, side = m
    other = "b" if side == "f" else "f"
    opp = [
        w.label for w in items
        if w.label != label and w.scope == me.scope and match_item(w.label, w.question, pairs) == (key, other)
    ]
    return Opposite(key, side, opp[0]) if len(opp) == 1 else None


def window_times(t0: float, t1: float, n: int = MAX_FRAMES) -> list[float]:
    """The `n` times, evenly spaced over [t0, t1], at which a confirm wants a frame (client and server use this rule)."""
    return [t0 + (t1 - t0) * i / (n - 1) for i in range(n)]


def nearest_pick(ts: list[float], js: list, times: list[float]) -> list:
    """For each wanted time the stored item whose time is nearest (`ts` sorted, non-empty)."""
    out = []
    for x in times:
        i = bisect.bisect_left(ts, x)
        c = [j for j in (i - 1, i) if 0 <= j < len(ts)]
        out.append(js[min(c, key=lambda j: abs(ts[j] - x))])
    return out


def dedupe_frames(want: list[float], got: list, got_t: list[float]) -> tuple[list, list[float]]:
    """Drop consecutive repeats of the same stored frame. `got_t` holds the capture time of each frame of `got` (the stored frame's
    own time). -> (frames, their capture times in seconds from the first kept frame's capture time). T321: the times are the frames'
    own, not the wanted times: V-JEPA-LM receives the real frame times (its card: they are encoded into the video tokens)."""
    jpegs, times = [], []
    if len(got) != len(want) or len(got_t) != len(got):   # T219: an empty buffer (the camera was just switched) gives no frames at all
        return jpegs, times
    for j, t in zip(got, got_t, strict=True):
        if jpegs and j is jpegs[-1]:
            continue
        jpegs.append(j)
        times.append(float(t) - float(got_t[0]))
    return jpegs, times


_NO_SINCE = {"warned": False, "lock": threading.Lock()}       # T321: whether `pick_frames` warned about a buffer without `since`


def _warn_no_since(buf) -> None:
    """T321: one warning per process that `pick_frames` used the wanted times as frame times (the buffer has `pick` but no `since`)."""
    with _NO_SINCE["lock"]:
        if _NO_SINCE["warned"]:
            return
        _NO_SINCE["warned"] = True
    print(f"[lv-live] pick_frames: buffer {type(buf).__module__}.{type(buf).__qualname__} has no `since`: the wanted times stand in "
          "for the frames' capture times (warned once per process)", flush=True)


def pick_frames(buf, t0: float, end: float, n: int = MAX_FRAMES, span: float = SPAN_S) -> tuple[list[bytes], list[float]]:
    """Up to `n` frames evenly spaced over [end - span, end] (seconds since the loop start); consecutive repeats of the
    same stored frame (the buffer keeps about 4 per second) are dropped. -> (jpegs, capture times from the first frame).
    T321: a buffer with `since` (loop.FrameBuffer) is read once, as (time, jpeg) pairs, and the frames are picked from that one snapshot
    by the rule of `buf.pick` (`nearest_pick`), so each frame comes with its own capture time. A buffer with `pick` only (test doubles)
    has no times to give: the wanted times stand in for them, and the first such call in the process prints one warning naming the
    buffer type (`_warn_no_since`), so a real buffer that lost `since` does not pass unnoticed."""
    want = window_times(max(0.0, end - span), end, n)
    at = [t0 + x for x in want]
    since = getattr(buf, "since", None)
    if since is None:
        _warn_no_since(buf)
        got = buf.pick(at)
        return dedupe_frames(want, got, at if got else [])
    pairs = since(float("-inf"))
    if not pairs:
        return [], []
    ts = [float(t) for t, _ in pairs]
    picked = nearest_pick(ts, pairs, at)
    return dedupe_frames(want, [j for _, j in picked], [t for t, _ in picked])


class SessionRings:
    """T72, server side: per session the frames pushed so far (time in seconds since the client's loop start, JPEG),
    the last `keep_s` seconds. `select` applies the client's rule (`window_times`, nearest frame, `dedupe_frames`)."""

    def __init__(self, keep_s: float = RING_KEEP_S, tol_s: float = RING_TOL_S, max_sessions: int = 4) -> None:
        self.keep_s, self.tol_s, self.max_sessions = keep_s, tol_s, max_sessions
        self._r: dict[str, tuple[list[float], list[bytes]]] = {}
        self._a: dict[str, tuple[list[float], list[bytes]]] = {}   # T238: every frame, kept or not (SAM steps on these)
        self._recv: dict[str, dict[float, float]] = {}          # T86: session -> frame time -> server monotonic receive time
        self._lock = threading.Lock()

    @staticmethod
    def _insert(ts: list, js: list, t: float, j) -> bool:
        i = bisect.bisect_left(ts, t)
        if i < len(ts) and ts[i] == t:
            return False                                         # a re-sent frame
        ts.insert(i, t)
        js.insert(i, j)
        return True

    def _prune(self, ts: list, js: list) -> None:
        if ts:
            k = bisect.bisect_left(ts, ts[-1] - self.keep_s)
            if k:
                del ts[:k], js[:k]

    def push(self, session: str, frames: list) -> dict:
        """`frames` [(t, jpeg)] or, T238, [(t, jpeg, kept)]: a frame with kept False (one between two the client's 4 fps rule keeps) goes
        to the every-frame list only (`after`, `nearest(every=True)`: SAM), never to the frames `select`, `nearest`, `span` and `newest`
        read (the windows and the person checks), so those are the same as without it. -> the kept frames' {"n", "first", "last"}."""
        with self._lock:
            ts, js = self._r.pop(session, ([], []))
            self._r[session] = (ts, js)                         # most recently used last
            at, aj = self._a.pop(session, ([], []))
            self._a[session] = (at, aj)
            while len(self._r) > self.max_sessions:
                old = next(iter(self._r))
                self._recv.pop(old, None)       # T121: the receive times go with the frames
                self._a.pop(old, None)
                del self._r[old]
            for f in frames:
                t, j = float(f[0]), f[1]
                kept = len(f) < 3 or bool(f[2])
                new = self._insert(at, aj, t, j)
                if kept:
                    new = self._insert(ts, js, t, j) or new
                if new:
                    self._recv.setdefault(session, {})[t] = time.monotonic()
            self._prune(ts, js)
            self._prune(at, aj)
            rec = self._recv.get(session)
            if rec and at:
                cut = min(at[0], ts[0]) if ts else at[0]
                for tt in [x for x in rec if x < cut]:
                    del rec[tt]
            return {"ok": True, "n": len(ts), "first": ts[0] if ts else None, "last": ts[-1] if ts else None, "n_all": len(at)}

    def drop(self, session) -> bool:
        """T121: forget the session's frames and receive times; True when it held any."""
        with self._lock:
            self._recv.pop(session, None)
            self._a.pop(session, None)
            return self._r.pop(session, None) is not None

    def newest(self, session) -> tuple[float, bytes] | None:
        """T84: the newest stored frame (t, jpeg) of the session, or None."""
        with self._lock:
            ts, js = self._r.get(session, ([], []))
            return (ts[-1], js[-1]) if ts else None

    def span(self, session) -> tuple[float, float] | None:
        """T114: (oldest, newest) stored frame time of the session, or None when it holds none."""
        with self._lock:
            ts = self._r.get(session, ([], []))[0]
            return (ts[0], ts[-1]) if ts else None

    def recv_age(self, session, t: float) -> float | None:
        """T86: seconds since the server received the frame of time `t` (None if unknown)."""
        with self._lock:
            r = self._recv.get(session, {}).get(float(t))
        return None if r is None else time.monotonic() - r

    def after(self, session, t: float, max_lag_s: float = 2.5) -> tuple[float, bytes] | None:
        """T84: the first stored frame (t', jpeg) with t' > `t`, or None. When that frame is more than `max_lag_s` older
        than the newest one (a backlog), the frame `max_lag_s` before the newest is returned instead. T238: of every frame, kept or not."""
        with self._lock:
            ts, js = self._a.get(session) or self._r.get(session, ([], []))
            if not ts or ts[-1] <= t:
                return None
            i = max(bisect.bisect_right(ts, t), bisect.bisect_left(ts, ts[-1] - max_lag_s))
            return ts[i], js[i]

    def nearest(self, session, t: float, tol_s: float | None = None, every: bool = False) -> tuple[float, bytes] | None:
        """T84: the stored frame (t, jpeg) nearest to `t` within `tol_s` (default the ring tolerance), or None. T238: of the kept frames;
        with `every`, of every frame (SAM's seed)."""
        with self._lock:
            ts, js = (self._a.get(session) if every else None) or self._r.get(session, ([], []))
            if not ts:
                return None
            i = bisect.bisect_left(ts, t)
            k = min((j for j in (i - 1, i) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - t))
            return (ts[k], js[k]) if abs(ts[k] - t) <= (self.tol_s if tol_s is None else tol_s) else None

    def select(self, session, window) -> tuple[list[bytes], list[float]] | dict:
        """(jpegs, times) for `window` = (t0, t1), or {"error": "ring_miss", ...} when the ring does not cover it."""
        with self._lock:
            ts, js = self._r.get(session, ([], []))
            ts, js = list(ts), list(js)
        miss = {"error": "ring_miss", "window": [float(window[0]), float(window[1])], "have": [ts[0], ts[-1]] if ts else None}
        if not ts:
            return miss
        want = window_times(float(window[0]), float(window[1]))
        got = nearest_pick(ts, list(zip(ts, js, strict=True)), want)       # (capture time, jpeg) of each wanted time's nearest frame
        if any(min(abs(t - x) for t in ts) > self.tol_s for x in want):
            return miss
        return dedupe_frames(want, [j for _, j in got], [t for t, _ in got])


def announce_window(end: float, until: float, span: float = SPAN_S) -> tuple[float, float]:
    """The (t0, t1) of a confirm at loop time `end` when the newest frame the server holds is at `until`: t1 is the
    older of the two, t0 is `span` before it (not below 0), both rounded to ms (`window_key`)."""
    t1 = min(end, until)
    return window_key((max(0.0, t1 - span), t1))


def window_key(window) -> tuple[float, float]:
    """T73: the cache key of a window, (t0, t1) in seconds rounded to milliseconds. The client rounds the windows it
    announces and asks for with this function and the server keys with it again, so both sides agree to the bit."""
    return (round(float(window[0]), 3), round(float(window[1]), 3))


class GateWaits:
    """T171: seconds spent queueing for the GPU lock, per stage ("proposer", "confirm", "person_check", "background" for the
    pre-encoder and the SAM thread). Thread-safe; the newest `keep` samples of a stage are kept."""

    def __init__(self, keep: int = 500, clock=time.monotonic) -> None:
        self.keep = keep
        self.clock = clock
        self._lock = threading.Lock()
        self._secs: dict[str, list[float]] = {}
        self._total: dict[str, int] = {}
        self._when: collections.deque = collections.deque(maxlen=4096)      # T238: (clock time, stage) of every record

    def record(self, stage: str, secs: float) -> None:
        with self._lock:
            v = self._secs.setdefault(stage, [])
            v.append(float(secs))
            del v[:-self.keep]
            self._total[stage] = self._total.get(stage, 0) + 1
            self._when.append((self.clock(), stage))

    def rate(self, stages=None, window_s: float = 3.0) -> float:
        """T238: records per second over the last `window_s` seconds, of `stages` (None: all)."""
        now = self.clock()
        with self._lock:
            n = sum(1 for t, s in self._when if now - t <= window_s and (stages is None or s in stages))
        return n / window_s

    def summary(self) -> dict:
        """{stage: {"n", "p50", "p95", "max"}} in seconds; n counts every wait since the start."""
        with self._lock:
            out = {}
            for k, v in sorted(self._secs.items()):
                s = sorted(v)
                out[k] = {"n": self._total[k], "p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1]}
            return out

    def line(self) -> str:
        parts = [f"{k} n={d['n']} p50={d['p50'] * 1000:.0f} ms p95={d['p95'] * 1000:.0f} ms max={d['max'] * 1000:.0f} ms"
                 for k, d in self.summary().items()]
        return "[lv-live] GPU lock queue waits: " + ("; ".join(parts) if parts else "none yet")


_WARNED: dict[str, float] = {}


def warn_limited(source: str, msg: str, every_s: float = WARN_EVERY_S, clock=time.monotonic) -> bool:
    """T215 (B-A16): print `msg` unless `source` printed within `every_s` seconds. -> whether it was printed."""
    now = clock()
    if now - _WARNED.get(source, -1e18) < every_s:
        return False
    _WARNED[source] = now
    print(f"[lv-live] {source}: {msg}", flush=True)
    return True


GATE_PRIORITY = {"confirm": 0, "person_check": 1, "proposer": 2, "background": 3,     # T189: lower number goes first
                 "warmup": 1, "sam": 3,      # T246 (C-53): stages of their own (an engine's warm-up, a SAM step), not counted as others
                 "alert_attrib": 0.5}     # alert path item 4: an alert's attribution, between the confirm and the periodic checks
ALERT_ATTRIB_STAGE = "alert_attrib"
ALERT_ATTRIB = os.environ.get("LV_ALERT_ATTRIB_RANK", "1") != "0"    # alert path item 4 (default on): own thread pool and gate rank
TTS_STAGE = "tts"            # T220: the gate stage of a speech generation (scripts/modal_live.py takes the lock under it)
CONFIRM_RESERVE = os.environ.get("LV_CONFIRM_RESERVE", "1") != "0"     # alert path item 1 (default on): see `lookup_reserved`
GATE_AGE_S = 0.3            # T189: a waiter moves up one level for every this many seconds in the queue (no starvation)


class _Waiter:
    __slots__ = ("confirm", "prio", "seq", "t0")

    def __init__(self, seq: int, prio: int, t0: float, confirm: bool) -> None:
        self.seq, self.prio, self.t0, self.confirm = seq, prio, t0, confirm


class ModelGate:
    """T73, T189: the model lock with a priority rule. Callers queue and the lock goes to the best waiter: the alert confirm
    (`confirm`), then the per-person checks (`person_check`), then the proposer (`proposer`), then the pre-encoder (`background`);
    equal ranks go in arrival order. The level is the stage of the calling thread (`stage()`); without one `with gate:` is a
    confirm and `acquire_speculative()` is the pre-encoder. A waiter moves up one level per `age_s` in the queue, but (T215) only a confirm
    can reach level 0: every other stage stops at level 1, and equal levels go to the confirm first, then by arrival. `waiting` counts the
    confirms queued; a caller below the confirm level is not served while it is above zero. `try_speculative` (the SAM
    thread) never queues: it takes the lock only when it is free and nobody waits."""

    def __init__(self, waits: GateWaits | None = None, age_s: float = GATE_AGE_S) -> None:
        self._lock = threading.Lock()    # held by the caller that has the GPU
        self._cv = threading.Condition()
        self._q: list[_Waiter] = []
        self._seq = itertools.count()
        self.age_s = age_s
        self.waiting = 0
        self.waits = waits               # T171: queue seconds per stage, when given (the in-process live system)
        self._tls = threading.local()
        self.holder: str | None = None   # T220: the stage of the caller that holds the lock now (None: free)

    @contextlib.contextmanager
    def stage(self, name: str):
        """T171: waits of the `with gate:` / `acquire_speculative` calls made by this thread inside the block count under `name`
        (T189: and take the priority of `name`, see `GATE_PRIORITY`)."""
        prev = getattr(self._tls, "stage", None)
        self._tls.stage = name
        try:
            yield
        finally:
            self._tls.stage = prev

    def current_stage(self) -> str | None:
        """The stage of the calling thread (None outside a `stage()` block); the async proposer reads it for its request priority."""
        return getattr(self._tls, "stage", None)

    def _note(self, t0: float, default: str) -> None:
        if self.waits is not None:
            self.waits.record(getattr(self._tls, "stage", None) or default, time.perf_counter() - t0)

    def _eff(self, w: _Waiter, now: float) -> float:
        # T215 (B-A6): only a confirm can reach level 0; every other stage ages down to 1 at the lowest (alert path item 4: a stage
        # ranked between, the alert attribution at 0.5, stays there)
        return max(0 if w.confirm else min(w.prio, 1), w.prio - int((now - w.t0) / self.age_s))

    def _may_go(self, w: _Waiter, now: float) -> bool:
        """Under `_cv`: `w` is the best waiter and the confirm rule lets it take the lock."""
        if min(self._q, key=lambda x: (self._eff(x, now), not x.confirm, x.seq)) is not w:
            return False
        return w.confirm or not self.waiting

    def reserve(self, default: str = "confirm") -> None:
        """Alert path item 1: queue this thread's next `with gate:` / `acquire_speculative` NOW, before the caller is ready to take the
        lock (a confirm that waits for its pre-encoded evidence). The waiter ranks as any other of its stage from this moment: a
        confirm keeps `waiting` above zero, so the lock the pre-encoder gives back is not taken by a person check or the proposer in
        between. The thread's next acquire uses this place in the queue; `unreserve` gives it back when no acquire follows."""
        self.unreserve()
        stage = getattr(self._tls, "stage", None) or default
        confirm = stage == "confirm"
        w = _Waiter(next(self._seq), GATE_PRIORITY.get(stage, GATE_PRIORITY[default]), time.perf_counter(), confirm)
        with self._cv:
            self._q.append(w)
            self.waiting += confirm
        self._tls.reserved = (w, stage)

    def unreserve(self) -> None:
        """Give back a `reserve` place that no acquire used (nothing happens without one)."""
        res = getattr(self._tls, "reserved", None)
        if res is None:
            return
        self._tls.reserved = None
        with self._cv:
            self._q.remove(res[0])
            self.waiting -= res[0].confirm
            self._cv.notify_all()

    def _queue(self, default: str, stop=None, superseded=None, since: float | None = None) -> bool:
        """Wait for the lock; True with it held. False (nothing held, nothing recorded) when `stop` was set or `superseded()` was true.
        A place this thread reserved (`reserve`) is used: its rank and age count from the reservation, the recorded wait from now."""
        t0 = time.perf_counter() if since is None else since
        res = getattr(self._tls, "reserved", None)
        if res is not None:
            self._tls.reserved = None
            w, stage = res
            confirm = w.confirm
        else:
            stage = getattr(self._tls, "stage", None) or default
            confirm = stage == "confirm"
            w = _Waiter(next(self._seq), GATE_PRIORITY.get(stage, GATE_PRIORITY[default]), t0, confirm)
            with self._cv:
                self._q.append(w)
                self.waiting += confirm
        got = False
        behind_tts = False      # T220: a confirm that found the lock held by a speech generation (stage "tts") while it waited
        try:
            while True:
                if stop is not None and stop.is_set():
                    break
                if superseded is not None and superseded():
                    break
                with self._cv:
                    if self._may_go(w, time.perf_counter()) and self._lock.acquire(blocking=False):
                        got = True
                        self.holder = stage
                        break
                    behind_tts = behind_tts or (confirm and self.holder == TTS_STAGE)
                    self._cv.wait(0.05)
        finally:
            with self._cv:
                self._q.remove(w)
                self.waiting -= confirm
                if not got:
                    self._cv.notify_all()      # the others rank again without this waiter
        if got:
            self._note(t0, default)
            if behind_tts and self.waits is not None:      # T220: kept apart from "confirm": the waits that speech caused
                self.waits.record("confirm_behind_tts", time.perf_counter() - t0)
        return got

    def __enter__(self):
        self._queue("confirm")
        return self

    def __exit__(self, *exc) -> None:
        self.holder = None
        self._lock.release()
        with self._cv:
            self._cv.notify_all()

    def acquire_speculative(self, stop: threading.Event, superseded=None, since: float | None = None) -> bool:
        """True with the lock held (call `release_speculative`); False when `stop` was set first, or when `superseded()` (called
        about every 50 ms while queued; the pre-encoder passes "a newer window is announced") became true. `since` (a
        `time.perf_counter()` value) is when the caller started waiting: for the ageing and the wait record when it queues
        again after a superseded entry."""
        return self._queue("background", stop, superseded, since)

    def try_speculative(self) -> bool:
        """T84: True with the lock held (call `release_speculative`) when nobody waits and the lock is free right now;
        False at once otherwise. Never blocks."""
        with self._cv:
            if self.waiting or self._q:
                return False
            got = self._lock.acquire(blocking=False)
            if got:
                self.holder = "background"
            return got

    def release_speculative(self) -> None:
        self.holder = None
        self._lock.release()
        with self._cv:
            self._cv.notify_all()


ENGINE_LOCKS_ENV = "LV_ENGINE_LOCKS"      # alert path item 8: "1" = one lock per engine (`EngineGates`); unset / "0" = the one ModelGate
ENGINES = ("proposer", "vjepa_enc", "vjepa_lm", "bac", "sam", "tts")      # alert path item 8: in the order a caller of all takes them
STAGE_ENGINE = {"proposer": "proposer", "caption": "proposer", "scene_caption": "proposer", "warmup": "proposer",
                "confirm": "vjepa_lm", "person_check": "bac", ALERT_ATTRIB_STAGE: "bac", SAM_STAGE: "sam", TTS_STAGE: "tts"}


def engine_locks_on(env=None) -> bool:
    """Alert path item 8: LV_ENGINE_LOCKS -> on ("1") or off (unset, empty or "0", the default); anything else is an error."""
    v = ((os.environ if env is None else env).get(ENGINE_LOCKS_ENV) or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"{ENGINE_LOCKS_ENV} is 0 or 1, not {v!r}")
    return v == "1"


def engine_of(gate, name: str):
    """Alert path item 8: the context naming the engine the calls of this thread inside it use (`EngineGates.engine`); nothing for a
    gate without engines (the one ModelGate, a plain lock)."""
    eng = getattr(gate, "engine", None)
    return eng(name) if eng is not None else contextlib.nullcontext()


def engine_hold(gate, name: str):
    """Alert path item 8: with per-engine locks, a context that holds engine `name`'s lock (queued as this thread's stage); with the one
    gate nothing (the caller already holds it, or takes it around the whole call)."""
    if not getattr(gate, "split", False):
        return contextlib.nullcontext()
    return _EngineHold(gate, name)


class _EngineHold:
    def __init__(self, gate, name: str) -> None:
        self.gate, self.name = gate, name

    def __enter__(self):
        with self.gate.engine(self.name):
            self.gate.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.gate.__exit__(*exc)


class EngineGates:
    """Alert path item 8 (LV_ENGINE_LOCKS=1, off by default): the interface of `ModelGate` over ONE ModelGate per engine (ENGINES). A call
    takes the lock of its engine only: the one `engine(name)` names for this thread, else its stage's (STAGE_ENGINE); a call with neither
    (a bare `with gate:` of a start-up check, a stage no engine is known for) takes every engine's lock, in ENGINES order, as the one
    gate would have held the GPU for it. Within an engine the priority rule is the ModelGate's own (stages, ageing, the confirm rule),
    so each engine still runs one call at a time, in the same order of ranks; two engines no longer wait for each other. `holds` records
    the hold seconds per stage (as modal_live's hold-timed gate). Acquires and releases nest per thread (last taken, first given back)."""

    split = True

    def __init__(self, waits: GateWaits | None = None, age_s: float = GATE_AGE_S, holds: GateWaits | None = None) -> None:
        self.gates = {e: ModelGate(waits, age_s) for e in ENGINES}
        self.waits, self.age_s = waits, age_s
        self.holds = holds if holds is not None else GateWaits()
        self._tls = threading.local()

    # ---------------------------------------------------------------- the stage and the engine of this thread
    @contextlib.contextmanager
    def stage(self, name: str):
        prev = getattr(self._tls, "stage", None)
        self._tls.stage = name
        try:
            yield
        finally:
            self._tls.stage = prev

    @contextlib.contextmanager
    def engine(self, name: str):
        if name not in self.gates:
            raise ValueError(f"engine is one of {ENGINES}, not {name!r}")
        prev = getattr(self._tls, "engine", None)
        self._tls.engine = name
        try:
            yield
        finally:
            self._tls.engine = prev

    def _route(self) -> tuple[str, ...]:
        eng = getattr(self._tls, "engine", None)
        if eng is not None:
            return (eng,)
        st = getattr(self._tls, "stage", None)
        if st in STAGE_ENGINE:
            return (STAGE_ENGINE[st],)
        return ENGINES

    def _stack(self) -> list:
        st = getattr(self._tls, "held", None)
        if st is None:
            st = self._tls.held = []
        return st

    @property
    def holder(self) -> str | None:
        """The stage of a holder of any engine (the one-gate attribute; T220's TTS check reads each engine's own)."""
        return next((g.holder for g in self.gates.values() if g.holder is not None), None)

    @property
    def waiting(self) -> int:
        return sum(g.waiting for g in self.gates.values())

    def _take(self, engines: tuple[str, ...], take) -> bool:
        """`take(gate)` -> bool on each engine's gate in turn, under this thread's stage; all or nothing."""
        st = getattr(self._tls, "stage", None)
        got: list = []
        for e in engines:
            g = self.gates[e]
            with g.stage(st) if st is not None else contextlib.nullcontext():
                ok = take(g)
            if not ok:
                for h in reversed(got):
                    h.release_speculative()
                return False
            got.append(g)
        self._stack().append((got, st or "?", time.perf_counter()))
        return True

    def _give(self) -> None:
        got, st, t0 = self._stack().pop()
        self.holds.record(st, time.perf_counter() - t0)
        for g in reversed(got):
            g.release_speculative()

    # ---------------------------------------------------------------- the ModelGate interface
    def __enter__(self):
        def take(g):
            g.__enter__()
            return True
        self._take(self._route(), take)
        return self

    def __exit__(self, *exc) -> None:
        self._give()

    def acquire_speculative(self, stop: threading.Event, superseded=None, since: float | None = None) -> bool:
        return self._take(self._route(), lambda g: g.acquire_speculative(stop, superseded, since))

    def try_speculative(self) -> bool:
        return self._take(self._route(), lambda g: g.try_speculative())

    def release_speculative(self) -> None:
        self._give()


def make_gate(waits: GateWaits | None = None, env=None):
    """Alert path item 8: the GPU gate of an in-process stack: `EngineGates` with LV_ENGINE_LOCKS=1, else one `ModelGate`."""
    return EngineGates(waits) if engine_locks_on(env) else ModelGate(waits)


class WindowEvidence:
    """T73, server side: one background worker encodes the visual evidence of announced windows before a confirm asks.
    `announce` keeps only the NEWEST window that has not started (older pending ones are dropped). The evidence of the
    last `keep` windows is cached by (session, t0, t1). `encode(jpegs, times)` returns the cache entry (a dict with the
    evidence); it runs under the model gate as a speculative holder, so a waiting confirm always goes first.
    `lookup` serves a confirm: ("cached", entry), ("waited", entry) when the window is being encoded right now, or None."""

    def __init__(self, rings, gate: ModelGate, encode, keep: int = PREENCODE_KEEP, wait_s: float = 30.0, prepare=None,
                 extend=None) -> None:
        self.rings, self.gate, self.encode, self.keep, self.wait_s = rings, gate, encode, keep, wait_s
        self.prepare = prepare               # T215 (B-A10): optional `prepare(jpegs, times)` run outside the lock; `encode(jpegs, times, prepared)`
        # alert path item 6: optional `extend(session, entry)`, run in the same lock hold right after `encode` (the confirm stack adds the
        # V-JEPA-LM prompt embeddings of the session's questions, `questions`); a failure leaves the entry as `encode` made it
        self.extend = extend
        self.questions: dict = {}            # alert path item 6: session -> the questions of its newest confirm (`note_questions`)
        self.cache: dict = {}                # insertion order = age
        self.announced = self.encoded = self.dropped = self.misses = self.errors = 0
        self.error: str | None = None
        self._pending: tuple | None = None   # (key, session, window), not started
        self._busy: tuple | None = None      # (key, done event) being encoded
        self._gen: dict = {}                 # T215 (B-A19): session -> number of `drop`s (an encode started before one is not cached)
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="preencode", daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None

    def busy(self) -> bool:
        """T84: a window is announced and not started, or being encoded."""
        with self._cv:
            return self._pending is not None or self._busy is not None

    def stats(self) -> dict:
        return {"announced": self.announced, "encoded": self.encoded, "dropped": self.dropped, "misses": self.misses,
                "errors": self.errors, "cached": len(self.cache)}

    def announce(self, session, window) -> None:
        key = (session, *window_key(window))
        with self._cv:
            self.announced += 1
            if key in self.cache or (self._busy is not None and self._busy[0] == key):
                return
            if self._pending is not None and self._pending[0] != key:
                self.dropped += 1
            self._pending = (key, session, (key[1], key[2]))
            self._cv.notify_all()

    def note_questions(self, session, questions) -> None:
        """Alert path item 6: the questions a confirm of `session` asked; the next windows of the session are extended for them (the
        newest PROMPT_QUESTIONS distinct questions of the session's confirms, newest last)."""
        with self._cv:
            old = [q for q in self.questions.get(session, ()) if q not in questions]
            self.questions[session] = tuple([*old, *dict.fromkeys(questions)][-PROMPT_QUESTIONS:])

    def drop(self, session) -> int:
        """T121: remove the cached evidence (GPU tensors) of the session and any window of it not started; -> entries removed."""
        with self._cv:
            self.questions.pop(session, None)
            self._gen[session] = self._gen.get(session, 0) + 1     # T215 (B-A19): an encode running now must not cache its result
            keys = [k for k in self.cache if k[0] == session]
            for k in keys:
                del self.cache[k]
            if self._pending is not None and self._pending[1] == session:
                self._pending = None
            return len(keys)

    def lookup(self, session, window):
        key = (session, *window_key(window))
        with self._cv:
            if key in self.cache:
                return "cached", self.cache[key]
            if self._pending is not None and self._pending[0] == key:
                self._pending = None            # not started: the confirm encodes it itself
                return None
            busy = self._busy if self._busy is not None and self._busy[0] == key else None
        if busy is None:
            return None
        busy[1].wait(self.wait_s)
        with self._cv:
            ent = self.cache.get(key)
        return ("waited", ent) if ent is not None else None

    def _superseded(self, key) -> bool:
        """T189: `key` is no longer the pending window (a newer one was announced, a confirm took it, or its session was dropped)."""
        with self._cv:
            return self._pending is None or self._pending[0] != key

    def _prepare_pending(self, key):
        """T215 (B-A10): the CPU work of the pending window (`self.prepare(jpegs, times)`: the JPEG decode), done BEFORE the GPU lock is queued
        for, so the hold is the GPU work only. -> (key, selection, prepared) or None (no longer pending, ring miss, or the step failed:
        `encode` then does everything itself under the lock, as before)."""
        with self._cv:
            pend = self._pending
        if pend is None or pend[0] != key:
            return None
        try:
            sel = self.rings.select(pend[1], pend[2])
            if isinstance(sel, dict):
                return None
            return key, sel, self.prepare(*sel)
        except Exception as e:  # noqa: BLE001 - the encode under the lock does it again and reports its own error
            warn_limited("pre-encode prepare", f"{type(e).__name__}: {e}")
            return None

    def _run(self) -> None:
        since = None                         # when the worker began to wait for the lock (kept across superseded windows)
        pre = pre_key = None                 # T215: the prepared window and the key it was prepared for
        while not self._stop.is_set():
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._stop.is_set(), timeout=0.2)
                if self._pending is None or self._stop.is_set():
                    since = None
                    continue
                key = self._pending[0]
            pre = self._prepare_pending(key) if self.prepare is not None and pre_key != key else pre
            pre_key = key
            since = since or time.perf_counter()
            with engine_of(self.gate, "vjepa_enc"):      # alert path item 8: the encoder's own lock with LV_ENGINE_LOCKS=1
                got = self.gate.acquire_speculative(self._stop, superseded=lambda k=key: self._superseded(k), since=since)
            if not got:
                if self._stop.is_set():
                    return
                continue                                 # T189: a newer window (or a confirm) took this one: queue for the newest
            since = None
            released = False
            try:
                with self._cv:
                    job, self._pending = self._pending, None     # the newest, taken only now that the lock is ours
                    if job is None:
                        continue
                    done = threading.Event()
                    self._busy = (job[0], done)
                    gen = self._gen.get(job[1], 0)
                key, session, window = job
                try:
                    got_pre = pre is not None and pre[0] == key
                    sel = pre[1] if got_pre else self.rings.select(session, window)
                    if isinstance(sel, dict):
                        self.misses += 1
                    else:
                        ent = self.encode(*sel, pre[2]) if got_pre else self.encode(*sel)
                        if self.extend is not None:
                            try:
                                self.extend(session, ent)
                            except Exception as e:  # noqa: BLE001 - the confirm builds what is missing itself
                                warn_limited("pre-encode extend", f"{type(e).__name__}: {e}")
                        with self._cv:
                            if gen != self._gen.get(session, 0):
                                self.dropped += 1            # T215 (B-A19): the session was dropped while this window was encoded
                            else:
                                self.cache[key] = ent
                                while len(self.cache) > self.keep:
                                    del self.cache[next(iter(self.cache))]
                                self.encoded += 1
                except Exception as e:  # noqa: BLE001 - a failed speculation only costs the confirm a fresh encode
                    self.errors += 1
                    self.error = f"{type(e).__name__}: {e}"
                    warn_limited("pre-encode", f"{self.errors} errors, the last: {self.error}")      # T215 (B-A16)
                finally:
                    with self._cv:
                        self._busy = None
                    # alert path item 1: the lock goes back BEFORE the waiting confirm is woken: the confirm (queued by
                    # `lookup_reserved`) is then the best waiter when the lock frees, not a person check that queued meanwhile
                    self.gate.release_speculative()
                    released = True
                    done.set()
            finally:
                if not released:
                    self.gate.release_speculative()


def lookup_reserved(evcache: WindowEvidence, gate, session, window, reserve: bool | None = None):
    """Alert path item 1: `evcache.lookup` for a confirm, with the confirm's place in the gate queue taken FIRST (`ModelGate.reserve`),
    so the hand-off from the pre-encoder (which holds the lock while it encodes this window) goes to the confirm. A miss (None) gives
    the place back: the confirm encodes itself and queues when it is ready, as before. A hit keeps it for the caller's next
    `with gate:`. `reserve` None = CONFIRM_RESERVE; a gate without `reserve` (a plain lock) is only looked up."""
    # alert path item 8: with per-engine locks the pre-encoder holds the encoder's lock, not the V-JEPA-LM's the confirm takes next, so
    # there is no hand-off to keep (and a place reserved on the LM would block the pre-encoder's own prompt building: `extend_prompts`)
    split = getattr(gate, "split", False)
    res = getattr(gate, "reserve", None) if (CONFIRM_RESERVE if reserve is None else reserve) and not split else None
    if res is None:
        return evcache.lookup(session, window)
    res()
    try:
        hit = evcache.lookup(session, window)
    except BaseException:
        gate.unreserve()
        raise
    if hit is None:
        gate.unreserve()
    return hit


def mask_polygon(mask, scale=1.0, max_points: int = POLY_MAX_POINTS) -> list[list[float]] | None:
    """T228: the outline of a bool mask the SAM step already made (no model work): its largest outer contour, simplified to at most
    `max_points` points ([[x, y], ...] in mask pixels times `scale`); None for an empty mask. T321: `scale` is one factor for both axes
    or (x factor, y factor)."""
    sx, sy = (float(scale[0]), float(scale[1])) if isinstance(scale, (tuple, list)) else (float(scale), float(scale))
    import cv2
    import numpy as np
    contours, _ = cv2.findContours(np.ascontiguousarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    eps, per = 0.0, cv2.arcLength(c, True)
    pts = c
    for eps in (0.002 * per, 0.004 * per, 0.008 * per, 0.016 * per, 0.03 * per, 0.06 * per):
        pts = cv2.approxPolyDP(c, eps, True)
        if len(pts) <= max_points:
            break
    pts = pts.reshape(-1, 2)
    if len(pts) > max_points:      # still too many (a ragged mask): an even subset
        pts = pts[np.linspace(0, len(pts) - 1, max_points).round().astype(int)]
    if len(pts) < 3:
        return None
    return [[round(float(x) * sx, 1), round(float(y) * sy, 1)] for x, y in pts]


class SamRate:
    """T238: how often SAM steps. `interval(n, slowest)` -> seconds between two steps for `n` people: the median of the last steps' lock
    holds for `n` people (`record`; one forward for the group, or n forwards for a per-person model) divided by `duty`, never below one
    camera frame (1 / `max_fps`) and never above `slowest` (the fixed period: today's rate). Until SAM_RATE_MIN_N steps were measured for
    `n`, `slowest`. A change of the target is logged (one line per people count and at most every SAM_RATE_LOG_S otherwise)."""

    def __init__(self, duty: float = SAM_DUTY, max_fps: float = SAM_MAX_FPS, keep: int = SAM_RATE_KEEP, log=print,
                 clock=time.monotonic) -> None:
        if not 0 < duty <= 1:
            raise ValueError("duty is in (0, 1]")
        self.duty, self.max_fps, self.keep, self.log, self.clock = duty, max_fps, keep, log, clock
        self._secs: dict[int, collections.deque] = {}
        self._lock = threading.Lock()
        self._logged: tuple[int, float, bool] | None = None      # (people, target fps, measured) of the last line
        self._logged_at = -math.inf
        self.target: dict[int, float] = {}                 # people -> the last target fps

    def record(self, n: int, secs: float) -> None:
        with self._lock:
            self._secs.setdefault(int(n), collections.deque(maxlen=self.keep)).append(float(secs))

    def step_p50(self, n: int) -> float | None:
        with self._lock:
            v = sorted(self._secs.get(int(n), ()))
        return v[len(v) // 2] if len(v) >= SAM_RATE_MIN_N else None

    def interval(self, n: int, slowest: float, per_person: bool = False) -> float:
        p50 = self.step_p50(n)
        if p50 is None or n <= 0:
            out = slowest
        else:
            out = min(slowest, max(1.0 / self.max_fps, p50 * (n if per_person else 1) / self.duty))
        self._note(n, 1.0 / out, p50)
        return out

    def _note(self, n: int, fps: float, p50: float | None) -> None:
        self.target[n] = fps
        now = self.clock()
        last = self._logged      # (people, fps, measured) of the last line
        if last is not None and last[0] == n and last[2] == (p50 is not None) and (
                abs(last[1] - fps) < 0.5 or now - self._logged_at < SAM_RATE_LOG_S):
            return
        self._logged, self._logged_at = (n, fps, p50 is not None), now
        step = "not measured yet" if p50 is None else f"step p50 {p50 * 1000:.0f} ms"
        self.log(f"[lv-live] SAM mask rate: up to {fps:.1f}/s for {n} {'person' if n == 1 else 'people'} ({step}, lock share "
                 f"{self.duty:.0%}, camera {self.max_fps:g} fps)", flush=True)


# T239: what a SAM 3 streaming step reads of earlier frames (transformers 5.20.2 = 5.23.0 `modeling_sam3_tracker_video.py`, notes in
# logs/T239_sam3_reads.md): the conditioning frames (the seed; `max_cond_frame_num` closest), maskmem_features / maskmem_pos_enc of the last
# `num_maskmem` - 1 non-conditioning frames and object_pointer of the last `max_object_pointers_in_encoder` - 1. Nothing reads pred_masks,
# high_res_masks or object_score_logits of a non-conditioning frame, the pixels of a past frame (`processed_frames`, only the current one is
# encoded) or the vision features of a past frame (the cache holds the current frame only). `prune_sam_session` drops all of that after a step.
SAM_KEEP_MARGIN = 2                  # frames kept beyond the newest max(num_maskmem, max_object_pointers_in_encoder)
SAM_UNREAD_KEYS = ("pred_masks", "high_res_masks", "object_score_logits")     # of a non-conditioning frame: never read again


def sam_keep_frames(config) -> int:
    """T239: the non-conditioning frames kept per object, from the loaded model's config: the newest max(num_maskmem,
    max_object_pointers_in_encoder) + SAM_KEEP_MARGIN (7, 16 -> 18 with the defaults)."""
    return max(int(config.num_maskmem), int(config.max_object_pointers_in_encoder)) + SAM_KEEP_MARGIN


def prune_sam_session(session, frame_idx: int, keep: int) -> int:
    """T239: after the step on `frame_idx`, drop from a Transformers SAM 3 video session what no later step reads: every object's
    non-conditioning outputs at or before `frame_idx - keep` (and the unread keys of the kept ones), the same frames of
    `frames_tracked_per_obj`, every stored frame's pixels and the vision features cache. The conditioning frames (the seed) stay.
    The caller passes `frame_idx` to the model itself (the session numbers a frame `len(processed_frames)` otherwise). -> entries dropped."""
    cut = int(frame_idx) - int(keep)
    dropped = 0
    for out in list(session.output_dict_per_obj.values()):
        nc = out["non_cond_frame_outputs"]
        for f in [f for f in nc if f <= cut]:
            del nc[f]
            dropped += 1
        for d in nc.values():
            for k in SAM_UNREAD_KEYS:
                d.pop(k, None)
    for tracked in list(session.frames_tracked_per_obj.values()):
        for f in [f for f in tracked if f <= cut]:
            del tracked[f]
    frames = session.processed_frames
    if frames:
        dropped += len(frames)
        frames.clear()
    session.cache.clear_all()
    return dropped


def _storage_key(t):
    """(key, bytes) of a tensor's storage (views of one storage count once); a stand-in with `nbytes` only counts by identity."""
    try:
        st = t.untyped_storage()
        return (str(t.device), st.data_ptr()), int(st.nbytes())
    except AttributeError:
        return id(t), int(t.nbytes)


def tensor_bytes(obj, _seen=None, _depth: int = 0) -> int:
    """T239: bytes of the tensor storages held by `obj` (dicts, lists, tuples and plain objects such as a model session, walked; each
    storage counted once). A tensor is anything with `nbytes` and `element_size`."""
    seen = set() if _seen is None else _seen
    if _depth > 12 or obj is None or isinstance(obj, str | bytes | int | float | bool):
        return 0
    if hasattr(obj, "nbytes") and hasattr(obj, "element_size"):
        key, n = _storage_key(obj)
        if key in seen:
            return 0
        seen.add(key)
        return n
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, list | tuple | set):
        items = list(obj)
    elif hasattr(obj, "__dict__") and not callable(obj):
        items = list(vars(obj).values())
    else:
        return 0
    return sum(tensor_bytes(v, seen, _depth + 1) for v in items)


def sam_memory_selfcheck(model, jpeg: bytes, box, size=None, steps: int = SAM_SELFCHECK_STEPS, tail: int = SAM_SELFCHECK_TAIL) -> dict:
    """T246 (C-48): `steps` steps of a fresh session of `model` (group or per-person interface) on one frame, the session's tensor bytes
    after each. -> {"ok": the last `tail` steps did not grow (at most 5% + 1 MiB over the first of them), "bytes": [...], "growth": bytes}.
    The pruning of T239 bounds the session after max(num_maskmem, max_object_pointers) + SAM_KEEP_MARGIN (18) frames, so 30 steps show a
    flat tail; a session that keeps growing there (an attribute renamed by an upgrade, a new cache) fails."""
    group = hasattr(model, "step_group")
    state = model.open_group(size) if group else model.open(box, size)
    sizes = []
    for i in range(int(steps)):
        if group:
            model.step_group(state, jpeg, {"P1": box} if i == 0 else None)
        else:
            model.step(state, jpeg)
        sizes.append(tensor_bytes(state))
    ref = sizes[-tail] if len(sizes) >= tail else sizes[0]
    growth = max(sizes[-tail:]) - ref
    return {"ok": growth <= 0.05 * ref + 2 ** 20, "bytes": sizes, "growth": growth}


class FocusKeeper:
    """T84, server side: SAM 3 keeps WHO a selected person is. `model.open(box)` -> a session state (cheap, no GPU work);
    `model.step(state, jpeg)` -> (xyxy box or None, score 0..1); the first step of a state is on the seed frame, where the
    box is given as the prompt. One background thread advances every active person on the newest ring frame every
    `period_s` and calls `sink(obj)` with {"op": "focus_box", "person", "t", "box", "score", "sam_step_s"}. Each step takes
    the model gate for the step only, so a confirm waits for at most one step. At most `max_people` at a time."""

    def __init__(self, rings, gate: ModelGate, model, period_s: float = SAM_PERIOD_S, max_people: int = SAM_MAX_PEOPLE,
                 seed_wait_s: float = SAM_SEED_WAIT_S, clock=time.monotonic, busy=None, max_lag_s: float = SAM_MAX_LAG_S,
                 session_steps: int = SAM_SESSION_STEPS, on_free=None, rate: SamRate | None = None, held=None) -> None:
        """T238: with `rate` (a SamRate) the time between two steps adapts to the measured step times (at most `period_s`, at least one
        camera frame) and the ring is looked at every SAM_POLL_S; without it every `period_s` as before (the deterministic evaluation)."""
        self.rings, self.gate, self.model = rings, gate, model
        # T236: steps of one model session before it restarts from the latest boxes (0 = never, the default since T239: the model prunes its
        # session); `on_free()` (gc + empty_cache) runs in a thread of its own when a group's model session was dropped (its GPU tensors go
        # back to the driver, for the other processes)
        self.session_steps, self.on_free = int(session_steps), on_free
        self.capped = 0                          # T236: restarts made by the step cap
        self.rate = rate
        self._step_times: collections.deque = collections.deque(maxlen=256)      # T238: clock time of every step (mask fps)
        self.max_lag_s = max_lag_s
        self.busy = busy                         # callable() -> True while an announced window is pending or encoding
        self.skipped_for_confirm = 0
        self.boxes_sent = 0
        self.period_s, self.max_people, self.seed_wait_s, self.clock = period_s, max_people, seed_wait_s, clock
        self.sink = None                         # callable(dict), set per socket (thread-safe)
        self.step_secs: list[float] = []
        self.steps = self.errors = self.starts = self.expired = self.restarts = 0
        self.dropped_seeds = 0                   # T339 (F17-2b): people left out of a restart (no box for its frame; they wait for a fresh seed)
        self.error: str | None = None
        self._backoff_s = 0.0                    # T246 (C-43): the current back-off (0: the last step succeeded)
        self._paused_until = -math.inf
        self._cuda_run = 0                       # CUDA errors in a row
        self.reseeds = 0                         # sessions dropped after SAM_CUDA_RESEED CUDA errors
        self.state_restarts = 0                  # T246 (C-48): restarts because a session held more than SAM_STATE_MAX_BYTES
        self.state_max_bytes = SAM_STATE_MAX_BYTES
        self._p: dict[tuple, dict] = {}          # (session, person) -> {"t", "box", "born", "state", "last"}
        self._g: dict = {}                       # T94: session -> the group state of a multi-object model
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None
        # T252: the held switches C-47 (no lock) and C-49 (wait for separated boxes before a group restart); off by default
        from secondlook.watch import held as H  # lazy, as the other package imports of this module
        hd = H.from_env() if held is None else held
        self.no_lock, self.sep_wait_s = hd.c47_sam_no_lock, hd.c49_sep_wait_s
        self.unlocked_steps = 0                  # C-47: steps taken without the lock
        self.sep_waits = 0                       # C-49: cycles a restart waited for the boxes to separate
        self.sep_timeouts = 0                    # C-49: restarts made after the whole wait with the boxes still overlapping

    def _take_gate(self, frame_age_s: float | None) -> bool:
        """T215 (B-A21): True with the lock held. A fresh frame: only when the lock is free and nothing is queued (never delays a confirm).
        A frame older than `SAM_QUEUE_AGE_S` (the boxes are going stale): queue at background priority, behind every confirm."""
        if getattr(self, "no_lock", False):  # T252 (C-47, `LV_C47_SAM_NO_LOCK`): SAM steps beside the judges, as the tracker does
            self.unlocked_steps += 1
            return True
        stage = getattr(self.gate, "stage", None)      # a stand-in gate of a test may have none
        with stage(SAM_STAGE) if stage is not None else contextlib.nullcontext():      # T246 (C-53): both paths count as "sam" (the queued one counted as "background")
            if frame_age_s is not None and frame_age_s > SAM_QUEUE_AGE_S:
                return self.gate.acquire_speculative(self._stop)
            return not (self.busy is not None and self.busy()) and self.gate.try_speculative()

    def _release(self) -> None:
        """The lock `_take_gate` took (nothing to give back with T252's C-47 switch on)."""
        if not getattr(self, "no_lock", False):
            self.gate.release_speculative()

    @property
    def paused(self) -> bool:
        """T246 (C-43): True while the keeper waits after a failed step (the page shows "Outlines paused")."""
        return self.clock() < self._paused_until

    def _failed(self, e: Exception) -> bool:
        """T246 (C-43): a failed step: counted, logged (rate limited), the next step waits the back-off (0.5 s doubling to 8 s).
        -> True when this was the SAM_CUDA_RESEED-th CUDA error in a row (the caller drops the model session; the count starts again)."""
        self.errors += 1
        self.error = f"{type(e).__name__}: {e}"
        self._backoff_s = min(SAM_BACKOFF_MAX_S, max(SAM_BACKOFF_MIN_S, self._backoff_s * 2))
        self._paused_until = self.clock() + self._backoff_s
        warn_limited("sam-focus", f"{self.errors} errors, the last: {self.error}; outlines paused {self._backoff_s:g} s")   # T215 (B-A16)
        from secondlook.watch.engines import is_cuda_error
        self._cuda_run = self._cuda_run + 1 if is_cuda_error(e) else 0
        if self._cuda_run >= SAM_CUDA_RESEED:
            self._cuda_run = 0
            self.reseeds += 1
            return True
        return False

    def note(self) -> str:
        """T246 (C-43): the status text of `engines.REGISTRY.add_note` (the health strip): "Outlines paused" during a back-off."""
        return "Outlines paused" if self.paused else ""

    def _ok(self) -> None:
        self._backoff_s, self._paused_until, self._cuda_run = 0.0, -math.inf, 0

    def _too_big(self, state, steps: int) -> bool:
        """T246 (C-48): every SAM_STATE_CHECK_STEPS steps: does `state` hold more tensor bytes than `state_max_bytes`? (logged, counted)"""
        if steps <= 0 or steps % SAM_STATE_CHECK_STEPS:
            return False
        try:
            n = tensor_bytes(state)
        except RuntimeError:
            return False
        if n <= self.state_max_bytes:
            return False
        self.state_restarts += 1
        print(f"[lv-live] sam-focus: a session holds {n / 2 ** 20:.0f} MiB after {steps} steps (limit "
              f"{self.state_max_bytes / 2 ** 20:.0f} MiB): restarting it from the latest boxes", flush=True)
        return True

    def start_thread(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="sam-focus", daemon=True)
            self.thread.start()

    def stop_thread(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None

    def start(self, session, person, t: float, box, size=None) -> dict:
        """Queue a seed: the box of `person` on the ring frame nearest `t` (taken at the next cycle, once such a frame is
        there). `size` [w, h] is the frame size `box` is in (the client's tracker frame; the ring holds smaller JPEGs, so the
        model maps the box in and out). A second start for the same person replaces it."""
        box = [float(v) for v in box]
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("focus_start needs a box [x0, y0, x1, y1]")
        with self._lock:
            key = (session, person)
            if key not in self._p and len(self._p) >= self.max_people:
                raise ValueError(f"at most {self.max_people} people")
            self._p[key] = {"t": float(t), "box": box, "born": self.clock(), "state": None, "last": None,
                              "size": None if size is None else [float(size[0]), float(size[1])]}
            self.starts += 1
        return {"ok": True, "pending": True}

    def stop(self, session, person) -> dict:
        with self._lock:
            ok = self._p.pop((session, person), None) is not None
            dropped = None
            if not any(k[0] == session for k in self._p):
                dropped = self._g.pop(session, None)          # T121: the last person gone -> the group's model session goes too
        if dropped is not None and dropped.get("state") is not None:
            self._freed()
        return {"ok": ok}

    def _freed(self) -> None:
        """T236: a model session was dropped: `on_free` (gc + empty_cache, hundreds of ms) in a daemon thread, never on the caller's."""
        if self.on_free is not None:
            threading.Thread(target=self.on_free, name="sam-free", daemon=True).start()

    def active(self) -> list:
        with self._lock:
            return list(self._p)

    def drop_session(self, session) -> int:
        """T121: stop every person of the session AND drop its group state (the model's inference session, GPU tensors). `stop`
        alone left `_g[session]` alive: the group is only popped inside `_step_group`, which runs for sessions that still have
        people. -> people stopped."""
        with self._lock:
            keys = [k for k in self._p if k[0] == session]
            for k in keys:
                del self._p[k]
            dropped = self._g.pop(session, None)
        if dropped is not None and dropped.get("state") is not None:
            self._freed()
        return len(keys)

    def sessions(self) -> set:
        with self._lock:
            return {k[0] for k in self._p} | set(self._g)

    def state_bytes(self) -> int:
        """T239: bytes of the tensors the model's sessions hold (every group's and every person's state; `tensor_bytes`). Read from another
        thread while the SAM thread steps: a walk that meets a dict changing size is tried again (at most 3 times, then -1)."""
        with self._lock:
            states = [g.get("state") for g in self._g.values()] + [p.get("state") for p in self._p.values()]
        for _ in range(3):
            try:
                return tensor_bytes(states)
            except RuntimeError:
                continue
        return -1

    def interval(self, n: int) -> float:
        """T238: seconds between two steps of a group of `n` people (or of one person of `n`, per-person model)."""
        if self.rate is None:
            return self.period_s
        return self.rate.interval(n, self.period_s, per_person=not hasattr(self.model, "step_group"))

    def fps(self, window_s: float = SAM_FPS_WINDOW_S) -> float:
        """T238: SAM steps per second over the last `window_s` seconds."""
        now = self.clock()
        return sum(1 for x in list(self._step_times) if now - x <= window_s) / window_s

    def _stepped(self, n: int, sec: float) -> None:
        self._step_times.append(self.clock())
        if self.rate is not None:
            self.rate.record(n, sec)

    def stats(self) -> dict:
        s = sorted(self.step_secs)
        pick = (lambda q: s[min(len(s) - 1, int(q * len(s)))]) if s else (lambda q: None)
        return {"starts": self.starts, "steps": self.steps, "errors": self.errors, "expired": self.expired, "restarts": self.restarts,
                "sam_skipped_for_confirm": self.skipped_for_confirm, "boxes_sent": self.boxes_sent, "sam_step_s": {"p50": pick(0.5), "p95": pick(0.95)}, "error": self.error,
                "mask_fps": round(self.fps(), 2), "mask_fps_target": dict(self.rate.target) if self.rate is not None else None,
                # T246 (C-43, C-48): the page's "Outlines paused" while the back-off runs; sessions dropped and restarted for size
                "outlines_paused": self.paused, "backoff_s": self._backoff_s, "reseeds": self.reseeds,
                "state_restarts": self.state_restarts,
                # T252 (C-47, C-49): steps without the lock; restarts that waited for separated boxes / gave up waiting
                "sam_unlocked_steps": self.unlocked_steps, "sep_waits": self.sep_waits, "sep_timeouts": self.sep_timeouts,
                "dropped_seeds": self.dropped_seeds}

    def _emit(self, obj: dict) -> None:
        sink = self.sink
        if sink is not None:
            try:
                sink(obj)
            except Exception as e:  # noqa: BLE001 - a gone socket must not stop the keeper
                self.error = f"sink: {type(e).__name__}: {e}"

    def _seed_frame(self, session, t: float):
        """T238: the ring frame nearest the seed time `t`, of every frame (the tracker's frame itself at the camera rate)."""
        if isinstance(self.rings, SessionRings):
            return self.rings.nearest(session, t, every=True)
        return self.rings.nearest(session, t)      # a stand-in ring without the every-frame list

    @staticmethod
    def _seed_box(p: dict, t: float, last: float | None = None, tol_s: float = RING_TOL_S) -> list | None:
        """The restart seed of one person for the frame at time `t`: its own seed while pending, else its box nearest in
        time from the boxes the model returned. T339 (F17-2b): a SAM prompt belongs to the frame it was drawn on, so a box more
        than `tol_s` (RING_TOL_S) from `t` is no seed: -> None. T339 sb1: the newest box still seeds a restart that only went
        forward past steps that did not run (a C-43 back-off, a CUDA reseed, steps skipped for a confirm): the person's mask was
        there within SEED_HIST_S of the session's last step `last`, and the frame is not before that box. A mask empty for longer
        than the hist window, or a frame earlier than the box, gets no seed (no fallback to an aged box)."""
        if p["state"] is None:
            return p["box"] if abs(p["t"] - t) <= tol_s else None
        hist = p.get("hist", [])
        near = min(((abs(ht - t), b) for ht, b in hist), key=lambda x: x[0], default=None)
        if near is not None and near[0] <= tol_s:
            return near[1]
        if hist and last is not None and hist[-1][0] <= t and hist[-1][0] >= last - SEED_HIST_S:
            return hist[-1][1]
        return None

    def _step_group(self, session) -> int:
        """T94: one model forward for every person of `session` (the model has `open_group` / `step_group`): -> boxes sent.
        A person added or removed marks the group dirty and the next step restarts the model's session seeded with the
        others' latest boxes plus the new box (Transformers has no remove-object call); one forward per frame returns all boxes."""
        with self._lock:
            keys = [k for k in self._p if k[0] == session]
            g = self._g.setdefault(session, {"state": None, "last": None, "dirty": True, "size": None, "n": 0})
            if not keys:
                self._g.pop(session, None)
                return 0
            ps = {k[1]: self._p[k] for k in keys}
            # T339 sb1: a person a restart left out (no box near its frame) waits outside the model session for a fresh seed (a new
            # `start`, which replaces the entry); after `seed_wait_s` without one it is stopped with a focus_error
            waiting = [q for q, p in ps.items() if p.get("wait_since") is not None]
            expired = [q for q in waiting if self.clock() - ps[q]["wait_since"] > self.seed_wait_s]
            ps = {q: p for q, p in ps.items() if q not in waiting}
            keys = [k for k in keys if k[1] in ps]
        for person in expired:
            self.stop(session, person)
            self.expired += 1
            self._emit({"op": "focus_error", "person": person, "error": "no box near the restart frame"})
        if not ps:
            return 0
        with self._lock:
            member = any(p["state"] is None for p in ps.values()) or g["n"] != len(keys)    # T252 (C-49): someone added / removed
            if any(p["state"] is None for p in ps.values()):
                g["dirty"] = True
            if g["n"] != len(keys):
                g["dirty"], g["n"] = True, len(keys)
            if not g["dirty"] and self.session_steps > 0 and g.get("steps", 0) >= self.session_steps:
                g["dirty"] = True                # T236: restart after `session_steps` steps (off by default since T239)
                self.capped += 1
        pending = [p for p in ps.values() if p["state"] is None]
        iv = self.interval(len(ps))      # T238: adaptive with a SamRate, else the fixed period
        hold = self._sep_hold(g, ps, member)
        if hold:                         # T252 (C-49): the people it has go on in the old session; the restart waits
            ps = {person: p for person, p in ps.items() if p["state"] is not None}
        if g["dirty"] and not hold:
            got = self._seed_frame(session, max(p["t"] for p in pending)) if pending else self.rings.after(   # T339: newest seed
                session, (g["last"] or 0.0) + iv - 1e-6, max_lag_s=self.max_lag_s)
            if got is None:
                born = min(p["born"] for p in ps.values())
                if pending and self.clock() - born > self.seed_wait_s:
                    for person, p in ps.items():
                        if p["state"] is None:
                            self.stop(session, person)
                            self.expired += 1
                            self._emit({"op": "focus_error", "person": person, "error": "no ring frame at the seed time"})
                return 0
        else:
            got = self.rings.after(session, g["last"] + iv - 1e-6, max_lag_s=self.max_lag_s)
            if got is None:
                return 0
        t, jpeg = got
        seeds = None
        if g["dirty"] and not hold:
            # T94 sb1: a restart on the frame of a late seed (older than the others' newest boxes) seeds the others with their box AT
            # THAT FRAME. T339 (F17-2b): the restart is on the newest pending seed; a person with no box for that frame (an earlier
            # pending seed, a mask empty for longer) is left out of the restart. T339 sb1: it stays selected and waits (pending) for
            # a fresh seed; the focus_error comes only when none arrives within `seed_wait_s`
            seeds = {person: self._seed_box(p, t, g["last"]) for person, p in ps.items()}
            for person in [q for q, b in seeds.items() if b is None]:
                del seeds[person]
                q = ps.pop(person)
                with self._lock:
                    q["wait_since"] = q["born"] if q["state"] is None else self.clock()
                    q["state"] = None
                self.dropped_seeds += 1
            if not ps:
                return 0
            g["n"] = len(ps)
        wait = self.rings.recv_age(session, t)
        if not self._take_gate(wait):
            self.skipped_for_confirm += 1
            return 0
        try:
            t0 = time.perf_counter()
            if seeds is not None:
                g.pop("sep_since", None)
                self.restarts += 1
                sizes = [p["size"] for p in ps.values() if p["size"] is not None]
                g["state"] = self.model.open_group(sizes[0] if sizes else None)
                g["steps"] = 0
            out = self.model.step_group(g["state"], jpeg, seeds)
            g["steps"] = g.get("steps", 0) + 1
            sec = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            if self._failed(e):          # T246 (C-43): CUDA errors in a row: the session goes, the next step seeds from the newest boxes
                dropped, g["state"], g["dirty"] = g.get("state"), None, True
                if dropped is not None:
                    self._freed()
            return 0
        finally:
            self._release()
        self._ok()
        g["dirty"], g["last"] = hold or self._too_big(g["state"], g["steps"]), t      # T246 (C-48); T252 (C-49): a held restart stays due
        self.steps += 1
        self.step_secs.append(sec)
        del self.step_secs[:-500]
        self._stepped(len(ps), sec)
        sent = 0
        prev_last = {person: p["last"] for person, p in ps.items()}
        prev_last = {k: (v if v is not None else float("-inf")) for k, v in prev_last.items()}
        for person, p in ps.items():
            p["state"] = p["state"] or {"box": p["box"]}
            p["last"] = max(t, prev_last[person])
            box, score = out.get(person, (None, 0.0))
            if box is not None:
                p["state"]["box"] = [float(v) for v in box]          # the restart seed after the next add / remove
                p.setdefault("hist", []).append((t, p["state"]["box"]))
                del p["hist"][:-60]
                if t <= prev_last[person]:
                    continue                    # a restart went back in time: this person is already ahead of that frame
                self.boxes_sent += 1
                sent += 1
                self._emit({"op": "focus_box", "person": person, "t": t, "box": [float(v) for v in box],
                            "score": float(score), "sam_step_s": sec, "frame_wait_s": wait, **self._poly(person)})
        return 1

    def _sep_hold(self, g: dict, ps: dict, member: bool) -> bool:
        """T252 (C-49, `LV_C49_SEP_WAIT_S` > 0): should a due group restart wait? Only a restart for an added or removed person,
        while the group has a session and a person to step in it, and only while some boxes overlap (IoU >= C49_IOU_MAX), for at
        most `sep_wait_s` seconds from the first wait. Off (0): never."""
        if getattr(self, "sep_wait_s", 0.0) <= 0 or not g["dirty"] or g["state"] is None or not (member or "sep_since" in g):
            return False
        if not any(p["state"] is not None for p in ps.values()):
            return False
        from secondlook.watch import held as H
        boxes = [p["box"] if p["state"] is None else p["state"]["box"] for p in ps.values()]
        if H.separated(boxes):
            return False
        since = g.setdefault("sep_since", self.clock())
        if self.clock() - since >= self.sep_wait_s:
            self.sep_timeouts += 1
            return False
        self.sep_waits += 1
        return True

    def _poly(self, person: str) -> dict:
        """T228: {"poly": [[x, y], ...]} when the model made an outline of `person`'s mask in its last step (`model.polys`, `model.poly`), else {}."""
        polys = getattr(self.model, "polys", None)
        poly = polys.get(person) if isinstance(polys, dict) else getattr(self.model, "poly", None)
        return {"poly": poly} if poly else {}

    def _reseed_person(self, p: dict) -> None:
        """T246: a per-person model: its session is dropped; the next step seeds it with its newest box on the newest frame."""
        box = p.get("latest_box") or p["box"]
        p.update({"state": None, "box": [float(v) for v in box], "t": p["last"] if p["last"] is not None else p["t"],
                  "born": self.clock(), "steps": 0})
        self._freed()

    def step_once(self) -> int:
        """One cycle over the active people; -> steps done. (The thread calls this every period; tests call it directly.)
        T246 (C-43): nothing while the back-off of a failed step runs."""
        if self.paused:
            return 0
        if hasattr(self.model, "step_group"):
            return sum(self._step_group(s) for s in sorted({k[0] for k in self.active()}, key=str))
        done = 0
        for key in self.active():
            with self._lock:
                p = self._p.get(key)
            if p is None:
                continue
            session, person = key
            if p["state"] is None:
                got = self._seed_frame(session, p["t"])
                if got is None:
                    if self.clock() - p["born"] > self.seed_wait_s:
                        self.stop(session, person)
                        self.expired += 1
                        self._emit({"op": "focus_error", "person": person, "error": "no ring frame at the seed time"})
                    continue
            else:
                # T86: only ONE box per push batch came out when stepping on the newest frame alone (a push of ~11
                # frames lands every ~1 s). Step through the frames of the batch one period apart; a backlog beyond max_lag_s
                # behind the newest frame is skipped (M76: boxes 3 s old).
                got = self.rings.after(session, p["last"] + self.interval(len(self._p)) - 1e-6, max_lag_s=self.max_lag_s)
                if got is None:
                    continue
            t, jpeg = got
            wait = self.rings.recv_age(session, t)       # T86: how long the frame sat on the server before this step
            if not self._take_gate(wait):
                self.skipped_for_confirm += 1      # a confirm or an announced-window encode is pending or running: it goes first
                continue
            try:
                t0 = time.perf_counter()           # the gate is held: the SAM step only
                if p["state"] is None:
                    p["state"] = self.model.open(p["box"], p["size"])
                box, score = self.model.step(p["state"], jpeg)
                sec = time.perf_counter() - t0
            except Exception as e:  # noqa: BLE001
                if p["last"] is None:
                    p["state"] = None            # T246: the seed step failed: seed again (a state without a step has no `last`)
                if self._failed(e) and p["state"] is not None:     # T246 (C-43): seed this person again from its newest box
                    self._reseed_person(p)
                return done                      # T246 (C-43): the back-off holds for every person
            finally:
                self._release()
            self._ok()
            p["steps"] = p.get("steps", 0) + 1
            if self._too_big(p["state"], p["steps"]):      # T246 (C-48)
                self._reseed_person(p)
            p["last"] = t
            self.steps += 1
            done += 1
            self.step_secs.append(sec)
            del self.step_secs[:-500]
            self._stepped(len(self._p), sec)
            if box is not None:
                p["latest_box"] = [float(v) for v in box]
                self.boxes_sent += 1
                self._emit({"op": "focus_box", "person": person, "t": t, "box": [float(v) for v in box],
                            "score": float(score), "sam_step_s": sec, "frame_wait_s": wait, **self._poly(person)})
        return done

    def _run(self) -> None:
        poll = self.period_s if self.rate is None else min(self.period_s, SAM_POLL_S)      # T238: adaptive: look often, step when due
        while not self._stop.wait(poll):
            while self.step_once() and not self._stop.is_set():      # T86: newer frames waiting -> step again at once
                pass


# ---------------------------------------------------------------------------------------------- T104: attribution
def attrib_times(t_end: float, n: int = ATTRIB_FRAMES, span: float = ATTRIB_SPAN_S) -> list[float]:
    """The `n` frame times of an attribution call: evenly over [t_end - span, t_end]."""
    return window_times(t_end - span, t_end, n)


def nearest_box(track: list, t: float, max_gap: float | None = ATTRIB_BOX_GAP_S) -> list[float] | None:
    """The box of `track` ([[t, x1, y1, x2, y2], ...], any order) whose time is nearest to `t` within `max_gap` s;
    None for an empty track or when the nearest row is further than `max_gap`."""
    if not track:
        return None
    row = min(track, key=lambda r: abs(float(r[0]) - t))
    if max_gap is not None and abs(float(row[0]) - t) > max_gap:
        return None
    return [float(v) for v in row[1:5]]


def covered_frames(track: list, times: list, max_gap: float = ATTRIB_BOX_GAP_S) -> list[int]:
    """T246 (C-42): indices of `times` that have a box of `track` within `max_gap` seconds."""
    ts = [float(r[0]) for r in track]
    return [i for i, t in enumerate(times) if ts and min(abs(x - t) for x in ts) <= max_gap]


def attrib_decision(p_yes: dict, scope: str | None, thr: float = ATTRIB_THR) -> tuple[bool, list[str]]:
    """T104: (send the alert?, people who did it). Person rule (`scope` "P1"): sent only if p_yes[scope] >= thr. Scene rule
    (scope None): the people with p_yes >= thr, sent when there is at least one."""
    who = sorted((p for p, v in p_yes.items() if float(v) >= thr), key=lambda p: (len(p), p))
    if scope is not None:
        return scope in who, [scope] if scope in who else []
    return bool(who), who


def attrib_stage(hdr: dict) -> str:
    """Alert path item 4: the gate stage of an attribution request: `alert_attrib` for an alert's (header "kind": "alert", a field the
    model never sees) while ALERT_ATTRIB is on, else `person_check` (the periodic checks, and every request before the item)."""
    return ALERT_ATTRIB_STAGE if ALERT_ATTRIB and hdr.get("kind") == "alert" else "person_check"


class AttribService:
    """T104, server side: `attrib {t_end, phrase, people {P1: [[t, x1, y1, x2, y2], ...]}, size}` -> {"p_yes": {P1: ..}, "attrib_s"}.
    `score(jpegs, times, people, size, phrase) -> {person: p_yes}` is the model (the Confirmer's BAC-4B). `status` is "off", "loading"
    or "ready" (a `load` thread sets it). The GPU lock is taken the way the pre-encoder takes it: never while a confirm waits, and (T106) once per
    person, released between persons, so a queued confirm runs before the next person. People are asked in the order of `people`."""

    def __init__(self, rings, gate: ModelGate, score=None, wait_s: float = ATTRIB_WAIT_S, max_people: int = ATTRIB_MAX_PEOPLE,
                 batched: bool = False, gap_crops: bool = False) -> None:
        self.rings, self.gate, self.score, self.wait_s, self.max_people = rings, gate, score, wait_s, max_people
        self.batched = batched             # T106: all people in one forward under one lock hold (default: one person per forward)
        self.status = "ready" if score is not None else "off"
        self.error: str | None = None
        self.calls = 0
        self.expired = 0                   # T246 (C-52): jobs dropped at their deadline
        self.gap_crops = bool(gap_crops)   # T246 (C-42): the switch LV_ATTRIB_GAP_CROPS (off by default until its arm)

    def _covered_calls(self, people: dict, jp, tm: list) -> tuple[list, list]:
        """T246 (C-42): per person, the frames whose time has a box of its track within BOX_MAX_GAP_S; a frame without one uses the
        nearest covered frame of the same person (its pixels and box), so no frame is cropped where the person was not. A person with
        fewer than ATTRIB_MIN_COVERED covered frames is skipped. -> ([(group, jpegs, times)], skipped people); one person per group."""
        calls, skipped = [], []
        for person, track in people.items():
            idx = covered_frames(track, tm)
            if len(idx) < ATTRIB_MIN_COVERED:
                skipped.append(person)
                continue
            src = [min(idx, key=lambda j, i=i: (abs(tm[j] - tm[i]), j)) for i in range(len(tm))]
            sub = JpegList(jp[j] for j in src)
            if jp.rgb is not None:
                sub.rgb = [jp.rgb[j] for j in src]
            boxes = {j: nearest_box(track, tm[j]) for j in idx}
            calls.append(({person: [[tm[j], *boxes[j]] for j in sorted(set(src))]}, sub, [tm[j] for j in src]))
        return calls, skipped

    def load(self, loader) -> None:
        """Background thread: `loader()` returns the score function; status "loading" until then (a failure -> "off", `error`)."""
        self.status = "loading"

        def run() -> None:
            try:
                self.score = loader()
                self.status = "ready"
            except Exception as e:  # noqa: BLE001 - the confirmer goes on without attribution
                self.error, self.status = f"{type(e).__name__}: {e}", "off"
        threading.Thread(target=run, name="attrib-load", daemon=True).start()

    def run(self, session, hdr: dict) -> dict:
        if self.status != "ready":
            raise ValueError(f"attrib is {self.status}")
        people = hdr.get("people")
        if not isinstance(people, dict) or not people or len(people) > self.max_people or not all(people.values()):
            raise ValueError(f"people is a dict of 1 to {self.max_people} persons, each with boxes")
        phrase = str(hdr.get("phrase") or "").strip()
        if not phrase:
            raise ValueError("phrase is empty")
        # T246 (C-52): the job's deadline counts from its arrival (`recv_s`, time.monotonic, set by the server): a job that waited in
        # the queue past it (a lock stall) is dropped, not computed for a client that stopped waiting
        wait_s = min(self.wait_s, float(hdr.get("max_wait_s") or self.wait_s))
        deadline = float(hdr.get("recv_s") or time.monotonic()) + wait_s
        if time.monotonic() >= deadline:
            self.expired += 1
            return {"error": "expired"}
        t_end = float(hdr["t_end"])
        times = attrib_times(t_end)
        got = [self.rings.nearest(session, t) for t in times]
        clamped, span_s = False, 0.0
        if any(g is None for g in got):      # T114: the ring holds less than the span: use what it holds
            sp = self.rings.span(session)
            tol = getattr(self.rings, "tol_s", RING_TOL_S)
            if sp is None or t_end > sp[1] + tol or t_end - max(t_end - ATTRIB_SPAN_S, sp[0]) < ATTRIB_MIN_S:
                return {"error": "ring_miss", "window": [times[0], times[-1]]}
            start = max(t_end - ATTRIB_SPAN_S, sp[0])
            times = window_times(start, t_end, ATTRIB_FRAMES)
            got = [self.rings.nearest(session, t) for t in times]
            if any(g is None for g in got):
                return {"error": "ring_miss", "window": [times[0], times[-1]]}
            clamped, span_s = True, t_end - start
        t0 = time.perf_counter()
        jp, tm, p, wait = JpegList(j for _, j in got), [t for t, _ in got], {}, 0.0
        if getattr(self.score, "uses_decoded", False):
            jp.decode()                  # T215 (B-A9): decoded ONCE here, outside the lock, for every person of the request
        skipped: list = []
        if self.gap_crops:               # T246 (C-42): each person's frames are those its track covers
            calls, skipped = self._covered_calls(people, jp, tm)
            if not calls:
                return {"error": "track_short", "skipped": skipped}
        else:                            # T341 (F04 C2a/C2b): still drop people with too few covered frames (unknown, never p_yes 0.0)
            kept = {}
            for person, track in people.items():
                if len(covered_frames(track, tm)) < ATTRIB_MIN_COVERED:
                    skipped.append(person)
                else:
                    kept[person] = track
            if not kept:
                return {"error": "track_short", "skipped": skipped}
            calls = [(grp, jp, tm) for grp in ([kept] if self.batched else [{k: v} for k, v in kept.items()])]   # T106
        for grp, g_jp, g_tm in calls:    # the GPU lock is taken per group and released between them: a queued confirm goes first
            if time.monotonic() >= deadline:
                self.expired += 1
                return {"error": "expired"}
            # T342 (F21 C1b): crop/resize/chat-template prep runs before the lock so only the generate call holds it
            prep = (self.score.prepare(g_jp, g_tm, grp, hdr.get("size"), phrase)
                    if hasattr(self.score, "prepare") and hasattr(self.score, "run") else None)
            stop, t_w = threading.Event(), time.perf_counter()
            left = deadline - time.monotonic()
            if left <= 0:
                self.expired += 1
                return {"error": "expired"}
            timer = threading.Timer(left, stop.set)
            timer.start()
            try:
                with self.gate.stage(attrib_stage(hdr)):       # T189: the per-person checks rank above the proposer and the pre-encoder
                    held = self.gate.acquire_speculative(stop)
            finally:
                timer.cancel()
            if not held:
                return {"error": "busy"}
            wait += time.perf_counter() - t_w
            try:
                p.update(self.score.run(prep) if prep is not None else self.score(g_jp, g_tm, grp, hdr.get("size"), phrase))
            finally:
                self.gate.release_speculative()
        self.calls += 1
        out = {"p_yes": {k: float(v) for k, v in p.items()}, "attrib_s": time.perf_counter() - t0, "gate_wait_s": wait,
               "frames": len(got)}
        if skipped:      # T341 (F04 C2b): people whose track covered too few frames: unknown (skipped), never p_yes 0.0
            out["skipped"] = skipped
        if clamped:
            out.update({"clamped": True, "span_s": span_s})
        return out


class JpegList(list):
    """T215 (B-A9): the JPEG bytes of one attribution request. `decode()` decodes them once (RGB arrays) and keeps the result in `rgb`, so
    the people of the request share it: `person_crops` used to decode all 8 frames again for each person, inside the GPU lock."""

    rgb: list | None = None

    def decode(self) -> list:
        if self.rgb is None:
            import cv2
            import numpy as np
            out = []
            for j in self:
                im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    raise ValueError("a frame could not be decoded")
                out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            self.rgb = out
        return self.rgb


class StubAttribScore:
    """Stand-in for the model (tests, `run_stub_server`): the answers cycle through `cycle` (one value per person per call)."""

    def __init__(self, cycle=(0.2, 0.9), delay_s: float = 0.2) -> None:
        self.cycle, self.delay_s, self.n = tuple(cycle), delay_s, 0
        self.calls: list[dict] = []

    def __call__(self, jpegs, times, people, size, phrase) -> dict:
        self.calls.append({"n_frames": len(jpegs), "people": sorted(people), "phrase": phrase, "size": size})
        time.sleep(self.delay_s)
        out = {}
        for person in sorted(people):
            out[person] = self.cycle[self.n % len(self.cycle)]
            self.n += 1
        return out


def run_stub_server(port: int, token: str, delay: float = 1.0, attrib_delay: float = 0.2, sam_delay: float = 0.3,
                    cycle=(0.2, 0.9)) -> None:
    """T104: like scripts/ws_stub_server.py plus the `attrib` op (answers from `StubAttribScore`). Blocks."""
    import uvicorn
    rings, gate = SessionRings(), ModelGate()

    class StubSam:
        def open(self, box, size=None):
            return {"box": box}

        def step(self, state, jpeg):
            time.sleep(sam_delay)
            return state["box"], 0.9

    keeper = FocusKeeper(rings, gate, StubSam())
    keeper.start_thread()

    def confirm(jpegs, times, questions, session, path, prefill, compare, window, preencode):
        with gate:
            time.sleep(delay)
        return {"p_yes": [0.9 for _ in questions], "sec": delay}

    app = make_ws_app(token, lambda s, f, a: rings.push(s, f), confirm, lambda s: None, focus=keeper,
                      attrib=AttribService(rings, gate, StubAttribScore(cycle, attrib_delay)))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


_WARM = "__warmup__"


def _blank_clip(n: int = MAX_FRAMES, span: float = SPAN_S) -> tuple[list[bytes], list[float]]:
    import cv2
    import numpy as np
    j = cv2.imencode(".jpg", np.full((224, 224, 3), 127, np.uint8))[1].tobytes()
    return [j] * n, [span * i / (n - 1) for i in range(n)]


def resize_jpeg(j: bytes, short: int = MODEL_SHORT_SIDE, quality: int = JPEG_QUALITY) -> bytes:
    """The short side scaled down to `short` (aspect kept; INTER_AREA, never enlarged) and re-encoded at `quality`. T321: a JPEG that
    needs no resize is returned as it is (the same bytes): a re-encode would only add a lossy pass (F06: about 2.1 dB PSNR at q75)."""
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("a frame could not be decoded")
    h, w = im.shape[:2]
    if min(h, w) <= short and bytes(j[:3]) == b"\xff\xd8\xff":
        return j
    if min(h, w) > short:
        s = short / min(h, w)
        im = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def payload_bytes(jpegs: list[bytes], times: list[float], questions: list[str], session: str | None = None) -> int:
    """Size of the pickled argument tuple (what Modal measures against its 2 MiB inline limit)."""
    return len(pickle.dumps((jpegs, times, questions, session), protocol=4))


def check_payload(jpegs: list[bytes], times: list[float], questions: list[str], session: str | None = None) -> int:
    n = payload_bytes(jpegs, times, questions, session)
    if n >= MAX_PAYLOAD:
        raise ValueError(f"confirm payload {n} bytes is not under {MAX_PAYLOAD}")
    return n


class LeaseGuard:
    """Server-side dead-man switch. `renew()` is called by every heartbeat and confirm. A daemon thread checks every
    `check_s`; once nothing has renewed for `lease_s` it calls `lower()` exactly once (until the next renewal)."""

    def __init__(self, lower, lease_s: float = LEASE_S, check_s: float = LEASE_CHECK_S, clock=time.monotonic,
                 on_expire=None) -> None:
        self.lower, self.lease_s, self.check_s, self.clock = lower, lease_s, check_s, clock
        self.on_expire = on_expire          # T121: callable() run once when the lease expires (release every session's state)
        self.last = clock()
        self.session: str | None = None
        self.fired = False
        self.lowered = 0
        self.error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def renew(self, session: str | None = None) -> None:
        with self._lock:
            self.last, self.fired = self.clock(), False
            if session is not None:
                self.session = session

    def check(self) -> bool:
        """One check; True when it lowered the floor."""
        with self._lock:
            if self.fired or self.clock() - self.last < self.lease_s:
                return False
            self.fired = True
        if self.on_expire is not None:
            try:
                self.on_expire()
            except Exception as e:  # noqa: BLE001 - lowering the floor still has to happen
                self.error = f"on_expire: {type(e).__name__}: {e}"
        try:
            self.lower()
            self.lowered += 1
            print(f"[confirmer] lease expired (no heartbeat for {self.lease_s:.0f} s): min_containers -> 0", flush=True)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            with self._lock:
                self.fired = False                  # try again at the next check
            print(f"[confirmer] lease expired but lowering the floor failed: {self.error}", flush=True)
            return False
        return True

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="lease-guard", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.check_s):
            self.check()

    def stop(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


MAX_SESSIONS = 4             # T121: sessions with state on the server (LV_MAX_SESSIONS); the oldest idle one is released first


def session_limit(cameras: int = 1) -> int:
    """docs/MULTICAM_DESIGN.md: the SessionRings / SessionManager limit for `cameras` confirmers on one stack, N + 2 (room for a reconnect
    and a check client), never below MAX_SESSIONS (so one camera keeps today's limit)."""
    return max(MAX_SESSIONS, int(cameras) + 2)


class SessionManager:
    """T121, server side: which sessions hold state (SAM group, cached evidence, ring) and the one place that releases it.
    `touch(session)` marks a session used (every message); a new session beyond `max_sessions` releases the least recently
    used others first. `release(session)` drops the SAM people and group, the cached evidence and the ring of that session, then
    calls `after()` (the server passes gc + `torch.cuda.empty_cache()`; it is called here, outside the GPU gate). `release_all`
    is the lease-expiry path. `focus`, `evcache`, `rings` may be None."""

    def __init__(self, rings, evcache=None, focus=None, max_sessions: int = MAX_SESSIONS, after=None,
                 clock=time.monotonic) -> None:
        self.rings, self.evcache, self.focus = rings, evcache, focus
        self.max_sessions, self.after, self.clock = max(1, int(max_sessions)), after, clock
        self._last: dict = {}                    # session -> last touch
        self._owner: dict = {}                   # session -> the socket that touched it last (a reconnect takes it over)
        self._lock = threading.Lock()
        self.released = self.evicted = 0

    def live(self) -> list:
        with self._lock:
            return sorted(self._last, key=self._last.get)

    def touch(self, session, owner=None) -> list:
        """-> the sessions released to make room (usually none)."""
        if session is None:
            return []
        with self._lock:
            new = session not in self._last
            self._last[session] = self.clock()
            self._owner[session] = owner
            old = sorted((s for s in self._last if s != session), key=self._last.get)
            over = old[:max(0, len(self._last) - self.max_sessions)] if new else []
        for s in over:
            self.evicted += 1
            self.release(s)
        return over

    def release(self, session, owner=None) -> dict:
        """With `owner`, only if that socket still owns the session (a client that reconnected with the same id keeps it)."""
        with self._lock:
            if owner is not None and self._owner.get(session, owner) is not owner:
                return {"known": True, "skipped": "taken over"}
            known = self._last.pop(session, None) is not None
            self._owner.pop(session, None)
        out = {"known": known, "focus": 0, "evidence": 0, "ring": False}
        if self.focus is not None:
            out["focus"] = self.focus.drop_session(session)
        if self.evcache is not None:
            out["evidence"] = self.evcache.drop(session)
        if self.rings is not None:
            out["ring"] = self.rings.drop(session)
        self.released += 1
        if self.after is not None:
            self.after()
        return out

    def release_all(self) -> int:
        with self._lock:
            sessions = set(self._last)
        if self.focus is not None:
            sessions |= self.focus.sessions()
        for s in sessions:
            self.release(s)
        return len(sessions)


class Heartbeat:
    """Client side: calls `beat()` every `period_s` on a daemon thread between `start()` and `stop()`."""

    def __init__(self, beat, period_s: float = HEARTBEAT_S) -> None:
        self.beat, self.period_s = beat, period_s
        self.count = 0
        self.secs: list[float] = []          # round trip of every successful beat
        self.error: str | None = None
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self._stop.clear()
        self.thread = threading.Thread(target=self._run, name="confirm-heartbeat", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                t0 = time.perf_counter()
                self.beat()
                self.secs.append(time.perf_counter() - t0)
                self.count += 1
            except Exception as e:  # noqa: BLE001 - the server lease is the backstop
                self.error = f"{type(e).__name__}: {e}"

    def stop(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None


def median_min_max(v: list[float]) -> dict | None:
    return {"median": statistics.median(v), "min": min(v), "max": max(v)} if v else None


def timing_summary(rows: list[dict]) -> dict:
    """(median, max) of every timing field the confirms returned."""
    out = {}
    for k in ("client_sec", "payload_bytes", "mp4_sec", "load_sec", "decode_sec", "encode_sec", "score_sec", "server_sec"):
        v = [float(r[k]) for r in rows if r.get(k) is not None]
        out[k] = {"median": statistics.median(v), "max": max(v)} if v else None
    return out


class FramePusher:
    """T72, client side: every `period_s` on a daemon thread, send the frames the buffer got since the last successful
    push (resized, JPEG quality 85) in one `push(frames)` call, frames as (seconds since the loop start, jpeg). A slow
    push never blocks the watch loop; frames that arrived meanwhile are merged into the next push. A failed push is
    retried with the next one. Frames older than `keep_s` before the newest are dropped (the server ring would drop
    them); so are the oldest frames of a batch that would not fit under MAX_PAYLOAD (both counted in `dropped`).

    T238: with `every` the frames BETWEEN the kept ones (`FrameBuffer.since_all`) go too, flagged `keep` False in the call (SAM steps on
    them; the server's windows never see them). Everything about the kept frames is what it was: the same frames, `until` (the newest KEPT
    frame acknowledged: the announced windows) and the horizons measured from the newest kept frame; a batch over MAX_PAYLOAD sheds the
    in-between frames first."""

    def __init__(self, buf, push, t0, resize=resize_jpeg, period_s: float = PUSH_PERIOD_S, keep_s: float = RING_KEEP_S,
                 max_bytes: int = MAX_PAYLOAD, push_async=None, max_inflight: int = 1, max_behind_s: float | None = None,
                 every: bool = False) -> None:
        self.buf, self.push, self.t0, self.resize = buf, push, t0, resize     # t0: callable -> loop start on the buf clock
        self.every = every and hasattr(buf, "since_all")
        # T87: `push_async(frames, announce=None) -> concurrent future` sends without waiting for the ack; up to `max_inflight`
        # pushes are out at once (acks may come back out of order). T348: `max_behind_s` sheds only non-kept (SAM / latest-frame)
        # frames older than `max_behind_s` behind the newest; kept frames inside `keep_s` are always pushed.
        self.push_async, self.max_inflight, self.max_behind_s = push_async, max(1, int(max_inflight)), max_behind_s
        self._inflight = 0
        self._push_seq = 0
        self._inflight_pushes: dict[int, float | None] = {}
        self._acked_kts: list[float] = []
        self._failed_kt: float | None = None
        self._last_submit: float | None = None
        self.gaps: list[float] = []             # T87: seconds between two consecutive push submits
        self.period_s, self.keep_s, self.max_bytes = period_s, keep_s, max_bytes
        self.sent_abs = float("-inf")           # buffer time of the newest frame pushed
        self.until: float | None = None         # loop-relative time of the newest frame the server acknowledged
        self.pushes: list[dict] = []            # {"n", "bytes", "sec"} per successful push
        self.dropped = 0
        self.kept_in_horizon = 0                # T348: kept frames saved from max_behind_s shedding inside keep_s
        self.errors = 0
        self.announces = 0                      # T73: pushes that carried an announce
        self.error: str | None = None
        self._announce_end: float | None = None
        self._inflight_end: float | None = None
        self.announced: dict[float, tuple[float, float]] = {}   # loop `end` -> the window announced for it (last 8)
        self._announcing: set[float] = set()                    # ends whose announce is sent and not acknowledged (push_async)
        self._wake = threading.Event()
        self._ack = threading.Condition()
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def reset(self) -> None:
        """Clear session-scoped timestamps and announce state when the camera/session resets."""
        with self._ack:
            self.sent_abs = float("-inf")
            self.until = None
            self._acked_kts.clear()
            self._failed_kt = None
            self._announce_end = None
            self._inflight_end = None
            self.announced.clear()
            self._announcing.clear()
            self._ack.notify_all()

    def _pending(self, end: float) -> bool:
        """(under `_ack`) The announce of `end` is requested, being sent, or sent and not acknowledged."""
        return end in (self._announce_end, self._inflight_end) or end in self._announcing

    def wait_ack(self, end: float, lag_s: float = ACK_LAG_S, max_s: float = ACK_WAIT_S) -> float:
        """Wait (up to `max_s`) until the window of `end` can be asked for: while the announce of `end` is pending, until it is
        acknowledged (`end in announced`; another push's ack is not enough: the window would end at an older frame), or dropped (a
        newer request replaced it, or its push failed); else, when the newest acknowledged frame is older than `end` by more than
        `lag_s`, for the next push acknowledgement (one is enough). -> seconds waited."""
        t = time.perf_counter()
        with self._ack:
            if end in self.announced:
                return 0.0
            if self._pending(end):
                self._ack.wait_for(lambda: end in self.announced or not self._pending(end) or self._stop.is_set(), timeout=max_s)
                return time.perf_counter() - t
            if self.until is not None and end - self.until <= lag_s:
                return 0.0
            seen = len(self.pushes)
            self._ack.wait_for(lambda: len(self.pushes) > seen or self._stop.is_set(), timeout=max_s)
        return time.perf_counter() - t

    def notify(self) -> None:
        """T246 (C-46, switch --push-on-frame): a frame was stored: push now instead of at the next period (Ingest.on_store)."""
        self._wake.set()

    def request(self, end: float) -> None:
        """T73: push right now (instead of at the next period) and announce the window a confirm at loop time `end` would
        use. Never blocks; a newer request replaces an older one that has not been sent."""
        with self._ack:
            self._announce_end = end
            self._ack.notify_all()      # a wait for the announce this one replaces ends (`wait_ack`)
        self._wake.set()

    def push_once(self, announce_end: float | None = None) -> bool:
        """One push of everything new; False when there was nothing or the call failed. With `announce_end` the push also
        carries `announce=(t0, t1)`, the window `window_for(announce_end)` gives once the push is acknowledged (it may be
        sent with no new frames)."""
        if self.push_async is not None and self.max_inflight > 1:
            return self._push_async(announce_end)
        fr = self._fresh()
        if not fr and (announce_end is None or self.until is None):
            return False
        newest = fr[-1][0] if fr else None
        keep = [f for f in fr if f[0] >= self._ref(fr) - self.keep_s] if fr else []
        self.dropped += len(fr) - len(keep)
        t_enc = time.perf_counter()
        try:
            enc = [(t - self.t0(), self.resize(j), k) for t, j, k in keep]
            enc_s = time.perf_counter() - t_enc
            self._trim(enc)
            n = sum(len(j) for _, j, _ in enc)
            kt = self._kept_until(enc)
            u = kt if kt is not None else self.until
            ann = None if announce_end is None else announce_window(announce_end, u)
            t = time.perf_counter()
            self._call(self.push, enc, ann)
            sec = time.perf_counter() - t
        except Exception as e:  # noqa: BLE001 - the confirm falls back to sending frames
            self.errors += 1
            self.error = f"{type(e).__name__}: {e}"
            return False
        with self._ack:
            self.pushes.append({"n": len(enc), "bytes": n, "sec": sec, "encode_sec": enc_s, "kept": sum(k for _, _, k in enc)})
            del self.pushes[:-STATS_KEEP]
            if enc:
                self.sent_abs = newest
                if kt is not None:
                    self.until = kt
            self.announces += ann is not None
            if ann is not None:
                self.announced[announce_end] = tuple(ann)
                while len(self.announced) > 8:
                    self.announced.pop(next(iter(self.announced)))
            self._ack.notify_all()
        return True

    def _fresh(self) -> list:
        """(buffer time, jpeg, kept) of the frames not pushed yet (T238: with `every` the ones between the kept frames too)."""
        if self.every:
            return self.buf.since_all(self.sent_abs)
        return [(t, j, True) for t, j in self.buf.since(self.sent_abs)]

    @staticmethod
    def _ref(fr: list) -> float:
        """T238: the time the horizons count back from: the newest KEPT frame (as when only kept frames were pushed), else the newest."""
        kt = [t for t, _, k in fr if k]
        return kt[-1] if kt else fr[-1][0]

    @staticmethod
    def _kept_until(enc: list) -> float | None:
        kt = [t for t, _, k in enc if k]
        return kt[-1] if kt else None

    def _trim(self, enc: list) -> None:
        """The oldest frames go until the batch fits under `max_bytes` (T238: the in-between ones before any kept one)."""
        while len(enc) > 1 and sum(len(j) + 40 for _, j, _ in enc) >= self.max_bytes:
            enc.pop(next((i for i, f in enumerate(enc) if not f[2]), 0))
            self.dropped += 1

    @staticmethod
    def _call(fn, enc: list, ann):
        """`fn(frames[, announce][, keep])` with (t, jpeg) pairs; `keep` only when a frame is not kept (a plain backend never sees it)."""
        kw = {} if ann is None else {"announce": list(ann)}
        if not all(k for _, _, k in enc):
            kw["keep"] = [bool(k) for _, _, k in enc]
        return fn([(t, j) for t, j, _ in enc], **kw)

    def _push_async(self, announce_end: float | None) -> bool:
        """T87: prepare one push and send it without waiting for the ack; False when nothing is new, `max_inflight` are out,
        or it failed to start. The bookkeeping (`until`, `pushes`, `announced`) happens when the ack arrives."""
        with self._ack:
            if self._inflight >= self.max_inflight:
                return False
        fr = self._fresh()
        if not fr and (announce_end is None or self.until is None):
            return False
        newest = fr[-1][0] if fr else None
        horizon = self.keep_s if self.max_behind_s is None else min(self.keep_s, self.max_behind_s)
        ref = self._ref(fr) if fr else 0.0
        keep = [f for f in fr if f[0] >= ref - (self.keep_s if f[2] else horizon)] if fr else []
        self.dropped += len(fr) - len(keep)
        if horizon < self.keep_s:
            self.kept_in_horizon += sum(1 for t, _, k in keep if k and t < ref - horizon)
        now = time.perf_counter()
        prev_sent = self.sent_abs
        pid = None
        try:
            enc = [(t - self.t0(), self.resize(j), k) for t, j, k in keep]
            enc_s = time.perf_counter() - now
            self._trim(enc)
            n = sum(len(j) for _, j, _ in enc)
            first_kt = next((t for t, _, k in enc if k), None)
            kt = self._kept_until(enc)
            u = kt if kt is not None else self.until
            ann = None if announce_end is None else announce_window(announce_end, u)
            if enc:
                self.sent_abs = newest                  # claimed now: the next push must not resend these frames
            t = time.perf_counter()
            with self._ack:
                self._inflight += 1
                self._push_seq += 1
                pid = self._push_seq
                if ann is not None:
                    self._announcing.add(announce_end)
                self._inflight_pushes[pid] = first_kt
                if first_kt is not None and self._failed_kt is not None:
                    self._failed_kt = None
            try:
                fut = self._call(self.push_async, enc, ann)
            except Exception:
                with self._ack:
                    self._inflight -= 1
                    self._inflight_pushes.pop(pid, None)
                    self._announcing.discard(announce_end)
                    self._ack.notify_all()
                raise
        except Exception as e:  # noqa: BLE001
            self.sent_abs = prev_sent
            self.errors += 1
            self.error = f"{type(e).__name__}: {e}"
            return False
        if self._last_submit is not None:
            self.gaps.append(t - self._last_submit)
            del self.gaps[:-500]
        self._last_submit = t

        def done(f) -> None:
            exc = RuntimeError("cancelled") if f.cancelled() else f.exception()
            sec = time.perf_counter() - t
            with self._ack:
                self._inflight -= 1
                self._inflight_pushes.pop(pid, None)
                if ann is not None:
                    self._announcing.discard(announce_end)
                if exc is None:
                    self.pushes.append({"n": len(enc), "bytes": n, "sec": sec, "encode_sec": enc_s, "kept": sum(k for _, _, k in enc)})
                    del self.pushes[:-STATS_KEEP]
                    if kt is not None:
                        self._acked_kts.append(kt)
                    unacked = [fk for fk in self._inflight_pushes.values() if fk is not None]
                    if self._failed_kt is not None:
                        unacked.append(self._failed_kt)
                    if unacked:
                        floor = min(unacked)
                        below = [at for at in self._acked_kts if at < floor]
                        if below:
                            u_new = max(below)
                            self.until = u_new if self.until is None else max(self.until, u_new)
                    elif self._acked_kts:
                        u_new = max(self._acked_kts)
                        self.until = u_new if self.until is None else max(self.until, u_new)
                    if self.until is not None:
                        self._acked_kts = [at for at in self._acked_kts if at > self.until]
                    self.announces += ann is not None
                    if ann is not None:
                        self.announced[announce_end] = tuple(ann)
                        while len(self.announced) > 8:
                            self.announced.pop(next(iter(self.announced)))
                else:
                    self.errors += 1
                    self.error = f"{type(exc).__name__}: {exc}"
                    if keep:
                        self.sent_abs = min(self.sent_abs, keep[0][0] - 1e-6)    # resent with the next push (the ring dedupes)
                    if first_kt is not None:
                        self._failed_kt = first_kt if self._failed_kt is None else min(self._failed_kt, first_kt)
                self._ack.notify_all()
        fut.add_done_callback(done)
        return True

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="confirm-push", daemon=True)
            self.thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.period_s)
            if self._stop.is_set():
                break
            self._wake.clear()
            with self._ack:
                end, self._announce_end = self._announce_end, None
                self._inflight_end = end
            try:
                self.push_once(end)
            finally:
                with self._ack:
                    self._inflight_end = None
                    self._ack.notify_all()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._ack:
            self._ack.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None

    def summary(self) -> dict:
        secs = [p["sec"] for p in self.pushes]
        size = [p["bytes"] for p in self.pushes]
        return {"count": len(self.pushes), "frames": sum(p["n"] for p in self.pushes), "bytes": sum(size),
                "bytes_median": statistics.median(size) if size else None, "bytes_max": max(size, default=None),
                "sec_median": statistics.median(secs) if secs else None, "sec_max": max(secs, default=None),
                "backlog_drops": self.dropped, "backlog_kept": self.kept_in_horizon,
                "errors": self.errors, "error": self.error,
                "announces": self.announces, "max_inflight": self.max_inflight,
                "submit_gap_s": median_min_max(self.gaps) if self.gaps else None,
                "encode_sec_total": sum(p["encode_sec"] for p in self.pushes)}


# ---------------------------------------------------------------------------------------------- backends
class StubConfirmer:
    """Tests and the dry run. `answers`: question -> p_yes (default `default`); `delay_s` real seconds per call;
    `gate`: a threading.Event the call waits for; `fail`: raise instead of answering."""

    def __init__(self, answers: dict | None = None, default: float = 0.5, delay_s: float = 0.0, gate=None,
                 fail: Exception | None = None) -> None:
        self.answers, self.default, self.delay_s, self.gate, self.fail = answers or {}, default, delay_s, gate, fail
        self.calls: list[dict] = []
        self.min_calls: list[int] = []       # every set_min_containers(n), in order
        self.beats = 0                       # heartbeat() calls
        self.echoes: list[int] = []          # size of every echo() payload
        self.pushed: list = []               # T72: every frame (t, jpeg) pushed
        self.push_gate = None                # a threading.Event every push waits for
        self.announces: list = []            # T73: the announce of every push that had one
        self.miss = 0                        # answer the next this-many window confirms with ring_miss
        self.attrib_calls: list[dict] = []   # T104: every attrib() call
        self.attrib_answers: dict = {}
        self.attrib_default = 0.5
        self.attrib_fail: Exception | None = None
        self.attrib_fail_n: int | None = None     # T108: fail only the first n calls (None = every call)

    def echo(self, payload: bytes) -> int:
        self.echoes.append(len(payload))
        return len(payload)

    def set_min_containers(self, n: int) -> None:
        self.min_calls.append(n)

    def heartbeat(self) -> None:
        self.beats += 1

    def push(self, frames: list, announce=None) -> None:
        if self.push_gate is not None:
            self.push_gate.wait(30)
        self.pushed.extend(frames)
        if announce is not None:
            self.announces.append(tuple(announce))

    def attrib(self, t_end: float, phrase: str, people: dict, size=None, timeout: float = ATTRIB_TIMEOUT_S) -> dict:
        """T104: p_yes per person from `attrib_answers` {person: p} (default `attrib_default`); a failure when `attrib_fail`."""
        self.attrib_calls.append({"t_end": t_end, "phrase": phrase, "people": people, "size": size})
        if self.attrib_fail is not None and (self.attrib_fail_n is None or len(self.attrib_calls) <= self.attrib_fail_n):
            raise self.attrib_fail
        return {"p_yes": {p: float(self.attrib_answers.get(p, self.attrib_default)) for p in people}, "attrib_s": 0.01}

    def confirm(self, jpegs, times, questions: list[str], window=None) -> dict:
        self.calls.append({"n_frames": None if jpegs is None else len(jpegs), "questions": list(questions),
                           "window": window})
        if window is not None and self.miss > 0:
            self.miss -= 1
            return {"error": "ring_miss"}
        if self.gate is not None:
            self.gate.wait(30)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail is not None:
            raise self.fail
        return {"p_yes": [float(self.answers.get(q, self.default)) for q in questions], "sec": self.delay_s,
                "encode_sec": 0.0, "mp4_sec": 0.0, "load_sec": 0.0, "score_sec": 0.0}


class ModalConfirmer:
    """The deployed class `lv-vjlm-confirm` / `Confirmer` (scripts/modal_vjlm_confirm.py). Needs `modal` and a login."""

    def __init__(self, app: str = "lv-vjlm-confirm", cls: str = "Confirmer", path: str = "mp4",
                 prefill: str = "shared", compare: bool = False, jpeg_q: int = JPEG_QUALITY) -> None:
        import modal
        self.jpeg_q = jpeg_q
        self.obj = modal.Cls.from_name(app, cls)()
        self.session = uuid.uuid4().hex[:12]
        self.opts = {"path": path, "prefill": prefill, "compare": compare}     # T71; the server default is shared (T72)

    def echo(self, payload: bytes) -> int:
        return self.obj.echo.remote(payload)

    def push(self, frames: list, announce=None) -> None:
        """T72: frames [(t, jpeg)] into this session's ring on the server. T73: `announce` (t0, t1) asks the server to
        encode that window now."""
        if announce is None:
            self.obj.push.remote(self.session, frames)
        else:
            self.obj.push.remote(self.session, frames, announce=[float(x) for x in announce])

    def confirm(self, jpegs, times, questions: list[str], window=None) -> dict:
        """With `window` (t0, t1) the server picks the frames from the ring (no pixels sent; may answer ring_miss).
        Otherwise frames are shrunk to the model's input size first (T68); the session id renews the lease."""
        t0 = time.perf_counter()
        if window is not None:
            res = dict(self.obj.confirm.remote(None, None, questions, self.session, window=[float(x) for x in window],
                                               **self.opts))
            res["payload_bytes"] = payload_bytes([], [], questions, self.session)
            res["client_sec"] = time.perf_counter() - t0
            return res
        small = [resize_jpeg(j, quality=self.jpeg_q) for j in jpegs]
        n = check_payload(small, times, questions, self.session)
        print(f"[confirm] payload {n} bytes ({n / 1048576:.2f} MiB), {len(small)} frames", flush=True)
        res = dict(self.obj.confirm.remote(small, times, questions, self.session, **self.opts))
        res["payload_bytes"] = n
        res["client_sec"] = time.perf_counter() - t0
        return res

    def heartbeat(self) -> None:
        self.obj.heartbeat.remote(self.session)

    def set_min_containers(self, n: int) -> None:
        """Keep `n` containers warm (1 for the length of a session) or let it scale to zero (0). Client >= 1.5
        (modal/cls.py:284 `update_autoscaler`, which also takes `scaledown_window`); 0 also sets a 2 s window."""
        if n == 0:
            self.obj.update_autoscaler(min_containers=0, scaledown_window=2)
        else:
            self.obj.update_autoscaler(min_containers=n)


# ---------------------------------------------------------------------------------------------- T74: WebSocket transport
# One socket per session. Every client -> server message is ONE binary frame: u32 big-endian header length, the JSON
# header (utf-8), then the blob (the JPEGs of the message back to back; the header's "sizes" cut it). Server -> client
# messages are JSON text: {"id", "ok": true, "result": {...}} or {"id", "ok": false, "error": "..."}.
# Headers: {"op": "auth", "token"} first (reply {"id": 0, "ok": true}; else the server closes with code 4401);
# {"op": "push", "id", "session", "times", "sizes", "announce"} + frames -> the ring's answer;
# {"op": "confirm", "id", "session", "questions", "window", "path", "prefill", "compare", "preencode", "times", "sizes"}
# (+ frames when `window` is null) -> the same result dict as `Confirmer.confirm`; {"op": "ping", "id"} -> {"ok": true};
# every reply also has "srv_recv" / "srv_send" (container time.monotonic at receipt of the message / at sending the reply);
# {"op": "echo", "id"} + blob -> its size; {"op": "bye"} -> the server closes. Every message renews the lease.
def pack_msg(header: dict, blobs=()) -> bytes:
    h = json.dumps(header).encode()
    return struct.pack(">I", len(h)) + h + b"".join(blobs)


def unpack_msg(data: bytes) -> tuple[dict, bytes]:
    (n,) = struct.unpack(">I", data[:4])
    if n > len(data) - 4:
        raise ValueError("truncated message")
    return json.loads(data[4:4 + n]), data[4 + n:]


def _split_frames(hdr: dict, blob: bytes) -> list[bytes]:
    out, pos = [], 0
    for n in hdr.get("sizes") or []:
        out.append(blob[pos:pos + n])
        pos += n
    if pos != len(blob) and op_has_frames(hdr):
        raise ValueError("frame sizes do not add up to the blob")
    return out


def op_has_frames(hdr: dict) -> bool:
    return hdr.get("op") in ("push", "confirm")


def ws_dispatch(hdr: dict, blob: bytes, push, confirm, renew, focus=None, attrib=None) -> dict:
    """The result dict of one message (blocking). `push(session, frames, announce)`, `confirm(jpegs, times, questions,
    session, path, prefill, compare, window, preencode)`, `renew(session)` are the server's own functions. T84: `focus`
    (a FocusKeeper) serves `focus_start {person, t, box}` and `focus_stop {person}`; without it they are errors."""
    op, session = hdr.get("op"), hdr.get("session")
    renew(session)
    if op == "ping":
        return {"ok": True, "sam": focus is not None, "attrib": "off" if attrib is None else attrib.status}   # T88, T104
    if op == "attrib":                  # T104: BAC-4B attribution (an AttribService)
        if attrib is None:
            raise ValueError("attrib is off (deploy with LV_ATTRIB=bac)")
        return attrib.run(session, hdr)
    if op == "echo":
        return {"n": len(blob)}
    if op in ("focus_start", "focus_stop"):
        if focus is None:
            raise ValueError("this server has no SAM focus (deploy with LV_SAM=1)")
        if op == "focus_start":
            return focus.start(session, hdr["person"], hdr["t"], hdr["box"], hdr.get("size"))
        return focus.stop(session, hdr["person"])
    jpegs = _split_frames(hdr, blob)
    if op == "push":
        keep = hdr.get("keep")      # T238: per frame 1 (kept: the windows read it) or 0 (between two kept ones: SAM only); absent = all kept
        frames = (list(zip(hdr["times"], jpegs, strict=True)) if keep is None else
                  [(t, j, bool(k)) for t, j, k in zip(hdr["times"], jpegs, keep, strict=True)])
        return push(session, frames, hdr.get("announce"))
    if op == "confirm":
        w = hdr.get("window")
        return confirm(jpegs if w is None else None, hdr.get("times") if w is None else None, hdr["questions"], session,
                       hdr.get("path", "mp4"), hdr.get("prefill", "shared"), bool(hdr.get("compare")), w,
                       bool(hdr.get("preencode", True)))
    raise ValueError(f"unknown op {op!r}")


def make_ws_app(token: str, push, confirm, renew, idle_s: float = WS_IDLE_S, auth_s: float = WS_AUTH_S, focus=None,
                attrib=None, sessions=None):
    """The FastAPI app with the `/ws` route (T74). The token is compared in constant time and never logged. Blocking work
    runs in two small thread pools (confirms; pushes and echo), a ping in the event loop itself; a push is finished before the next message is read (so a confirm that
    follows a push sees it), a confirm runs as a task (pushes and pings go on meanwhile). No message for `idle_s` closes
    the socket, so a vanished client never holds the container."""
    from fastapi import FastAPI, WebSocket

    app = FastAPI()
    confirm_pool = ThreadPoolExecutor(max_workers=WS_CONFIRM_THREADS, thread_name_prefix="ws-confirm")
    push_pool = ThreadPoolExecutor(max_workers=WS_PUSH_THREADS, thread_name_prefix="ws-push")
    attrib_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ws-attrib")      # T104: one at a time, behind no confirm
    alert_attrib_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ws-alert-attrib")      # alert path item 4

    async def ws(sock) -> None:
        await sock.accept()
        loop = asyncio.get_running_loop()
        try:
            hdr, _ = unpack_msg(await asyncio.wait_for(sock.receive_bytes(), auth_s))
            ok = hdr.get("op") == "auth" and hmac.compare_digest(str(hdr.get("token", "")).encode(), token.encode())
        except Exception:  # noqa: BLE001 - anything but a well-formed auth message
            ok = False
        if not ok:
            await sock.close(code=4401)
            return
        renew(None)
        lock = asyncio.Lock()
        tasks: set = set()

        async def send(obj: dict, t_recv: float | None = None) -> None:
            async with lock:
                if t_recv is not None:                       # container clock; the client splits network from server wait
                    obj["srv_recv"], obj["srv_send"] = t_recv, time.monotonic()
                await sock.send_text(json.dumps(obj))

        async def run(h: dict, b: bytes, t_recv: float, pool) -> None:
            def timed() -> tuple:
                e0 = time.monotonic()
                r = ws_dispatch(h, b, push, confirm, renew, focus, attrib)
                return r, e0, time.monotonic()

            try:
                res, e0, e1 = await loop.run_in_executor(pool, timed)
                await send({"id": h.get("id"), "ok": True, "result": res, "srv_exec": [e0, e1]}, t_recv)
            except Exception as e:  # noqa: BLE001 - the client sees the error and may fall back
                with contextlib.suppress(Exception):             # the socket may be gone
                    await send({"id": h.get("id"), "ok": False, "error": f"{type(e).__name__}: {e}"}, t_recv)

        await send({"id": 0, "ok": True, "result": {"auth": True}})

        def sink(obj: dict) -> None:                 # T84: called from the keeper's thread; the client reads op "focus_box"
            asyncio.run_coroutine_threadsafe(send(dict(obj)), loop)

        if focus is not None:
            focus.sink = sink
        mine: set = set()                            # T121: the sessions this socket used; released when it ends

        me = object()

        async def release(ss) -> None:
            for s in list(ss):
                await loop.run_in_executor(None, sessions.release, s, me)

        try:
            with contextlib.suppress(Exception):     # disconnect, idle timeout or a malformed message: end the connection
                while True:
                    data = await asyncio.wait_for(sock.receive_bytes(), idle_s)
                    t_recv = time.monotonic()
                    h, b = unpack_msg(data)
                    op = h.get("op")
                    sid = h.get("session")
                    if sessions is not None and sid is not None and op != "bye":
                        if sid not in mine:          # a new session id on this socket replaces the old ones
                            await release(mine)
                            mine.clear()
                            mine.add(sid)
                        sessions.touch(sid, me)
                    if op == "bye":
                        break
                    if op == "ping":                     # answered here: no executor, no lock, nothing to wait for
                        renew(h.get("session"))
                        pong = {"ok": True, "sam": focus is not None, "attrib": "off" if attrib is None else attrib.status}
                        await send({"id": h.get("id"), "ok": True, "result": pong}, t_recv)   # T89, T104: same as ws_dispatch
                    elif op == "confirm":
                        t = asyncio.create_task(run(h, b, t_recv, confirm_pool))
                        tasks.add(t)
                        t.add_done_callback(tasks.discard)
                    elif op == "attrib":                 # T104: a task and a pool of its own (it may wait for the GPU)
                        h["recv_s"] = t_recv             # T246 (C-52): the job's deadline counts from here
                        t = asyncio.create_task(run(h, b, t_recv, alert_attrib_pool if attrib_stage(h) == ALERT_ATTRIB_STAGE
                                                    else attrib_pool))
                        tasks.add(t)
                        t.add_done_callback(tasks.discard)
                    else:                                # push, echo: a pool of their own, never behind a confirm
                        await run(h, b, t_recv, push_pool)
        finally:
            try:
                if focus is not None and focus.sink is sink:
                    focus.sink = None
                    for key in focus.active():       # a vanished client must not keep SAM busy
                        focus.stop(*key)
            finally:
                if sessions is not None:             # T121: group state, cached evidence and ring of this socket's sessions
                    # The server may cancel this handler as soon as the socket is gone (ASGI server shutdown, the
                    # Starlette test client): the release runs as a task of its own so a cancel cannot skip it.
                    rel = asyncio.ensure_future(release(set(mine)))
                    with contextlib.suppress(Exception):
                        await asyncio.shield(rel)
        with contextlib.suppress(Exception):
            await sock.close()

    ws.__annotations__ = {"sock": WebSocket}        # a real class: this module's `from __future__ import annotations` would
    app.websocket("/ws")(ws)                        # make it a string FastAPI cannot resolve (fastapi is imported lazily)
    return app


def read_token(path: str | Path = TOKEN_PATH) -> str:
    return Path(path).read_text().strip()


class WsConfirmer:
    """T74: the same interface as ModalConfirmer over one WebSocket. A background thread runs an asyncio loop that owns the
    socket; callers block on a future. Reconnects with back-off (1, 2, 4 ... 30 s; during the back-off a call fails at
    once); a failed call is repeated on `fallback` (a ModalConfirmer: one `.remote()` call) and counted. `url` None: looked
    up from the deployed class (`Cls.from_name(app, "Confirmer")().ws_app.get_web_url()`), "/ws" appended."""

    def __init__(self, fallback=None, url: str | None = None, token: str | None = None, app: str = "lv-vjlm-confirm",
                 path: str = "mp4", prefill: str = "shared", compare: bool = False, jpeg_q: int = JPEG_QUALITY,
                 connect=None) -> None:
        self.fallback, self.url, self._token, self.app = fallback, url, token, app
        self.session = getattr(fallback, "session", None) or uuid.uuid4().hex[:12]
        self.opts = {"path": path, "prefill": prefill, "compare": compare}
        self.jpeg_q = jpeg_q
        self._connect = connect                  # tests: an async callable (url) -> websocket
        self.fallbacks = 0
        self.connects = 0
        self.last_error: str | None = None
        self.ping_secs: list[float] = []
        self.push_parts: list[dict] = []          # T87: per push, see push_parts_summary
        self.splits: dict[str, dict[str, list[float]]] = {}      # op -> {"rtt", "server", "network"} seconds
        self.focus_boxes: dict[str, dict] = {}    # T84: person -> the latest {"t", "box", "score", "sam_step_s", "recv"}
        self.focus_counts = {"starts": 0, "stops": 0, "boxes": 0, "errors": 0}
        self.focus_ages: list[float] = []         # seconds from the server's frame time to the client's receipt, when known
        self.focus_waits: list[float] = []        # T86: server-side wait of each SAM frame before its step
        self.focus_hist: dict[str, list] = {}     # T86: person -> the last boxes received (oldest first)
        self.focus_bound: dict[str, float] = {}   # T246 (C-50): person -> boxes of frames before this time are ignored
        self.focus_hold: list[float] = []         # frame captured -> push started
        self._push_start: dict[float, float] = {} # frame time -> monotonic time its push began
        self.focus_push_lag: list[float] = []     # T86: box age minus server wait minus SAM step (push lag + return trip)
        self.focus_step_secs: list[float] = []
        self.focus_error: str | None = None
        self.attrib_state: str | None = None  # T104: the server's last ping says off | loading | ready
        self.sam_ok: bool | None = None      # T88: the server's ping reply says whether it serves SAM focus
        self.t0 = None                            # callable -> loop start on the monotonic clock (run_watch sets it), for box ages
        self._fails = 0
        self._retry_at = 0.0
        self._ids = itertools.count(1)
        self._pending: dict = {}
        self._ws = None
        self._reader = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._conn_lock: asyncio.Lock | None = None

    # -- loop thread
    def _start(self) -> None:
        with self._start_lock:
            if self._thread is None:
                ready = threading.Event()

                def run() -> None:
                    self._loop = asyncio.new_event_loop()
                    self._conn_lock = asyncio.Lock()
                    ready.set()
                    self._loop.run_forever()

                self._thread = threading.Thread(target=run, name="confirm-ws", daemon=True)
                self._thread.start()
                ready.wait()

    def _lookup_url(self) -> str:
        import modal
        base = modal.Cls.from_name(self.app, "Confirmer")().ws_app.get_web_url()
        if not base:
            raise ConnectionError("the deployed class has no web url (deploy scripts/modal_vjlm_confirm.py)")
        return base.replace("https://", "wss://", 1).replace("http://", "ws://", 1).rstrip("/") + "/ws"

    async def _open(self):
        if self.url is None:
            self.url = await self._loop.run_in_executor(None, self._lookup_url)
        if self._connect is not None:
            return await self._connect(self.url)
        from websockets.asyncio.client import connect
        return await connect(self.url, max_size=None, open_timeout=WS_OPEN_TIMEOUT_S,
                             compression=None)       # T80: JPEG blobs do not deflate; no zlib on the client loop thread

    async def _ensure(self) -> None:
        async with self._conn_lock:
            if self._ws is not None:
                return
            now = time.monotonic()
            if now < self._retry_at:
                raise ConnectionError(f"backing off {self._retry_at - now:.0f} s after: {self.last_error}")
            try:
                ws = await self._open()
                tok = self._token if self._token is not None else read_token()
                await ws.send(pack_msg({"op": "auth", "id": 0, "token": tok}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), WS_AUTH_S))
                if not reply.get("ok"):
                    raise ConnectionError("authentication refused")
            except Exception as e:  # noqa: BLE001
                self._fails += 1
                self._retry_at = time.monotonic() + min(WS_BACKOFF_MAX_S, 2.0 ** (self._fails - 1))
                self.last_error = f"{type(e).__name__}: {e}"
                raise ConnectionError(self.last_error) from None
            self._fails = 0
            self.connects += 1
            self._ws = ws
            self._reader = asyncio.ensure_future(self._read(ws))

    async def _read(self, ws) -> None:
        err = "connection closed"
        try:
            async for msg in ws:
                m = json.loads(msg)
                if m.get("op") == "focus_box":
                    self._on_focus_box(m)
                    continue
                if m.get("op") == "focus_error":
                    self.focus_counts["errors"] += 1
                    self.focus_error = f"{m.get('person')}: {m.get('error')}"
                    continue
                fut = self._pending.get(m.get("id"))
                if fut is not None and not fut.done():
                    fut.set_result(m)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        if self._ws is ws:
            self._ws = None
        self.last_error = err
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(ConnectionError(err))

    async def _request(self, header: dict, blobs, timeout: float) -> dict:
        await self._ensure()
        ws, rid = self._ws, next(self._ids)
        if ws is None:
            raise ConnectionError("connection closed")
        fut = self._loop.create_future()
        self._pending[rid] = fut
        t0 = time.perf_counter()
        try:
            await ws.send(pack_msg({**header, "id": rid, "session": self.session}, blobs))
            m = await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(rid, None)
        self._record_split(header.get("op", "?"), time.perf_counter() - t0, m, header)
        if not m.get("ok"):
            raise RuntimeError(m.get("error") or "server error")
        return m["result"]

    def _record_split(self, op: str, rtt: float, m: dict, header: dict | None = None) -> None:
        """Server wait = srv_send - srv_recv (one container clock); network and client = the rest of the round trip."""
        if "srv_recv" not in m or "srv_send" not in m:
            return
        srv = max(float(m["srv_send"]) - float(m["srv_recv"]), 0.0)
        d = self.splits.setdefault(op, {"rtt": [], "server": [], "network": []})
        d["rtt"].append(rtt)
        d["server"].append(srv)
        d["network"].append(max(rtt - srv, 0.0))
        ex = m.get("srv_exec")
        if op == "push" and ex:          # T87: where the push time went; all on the container clock except rtt / network
            e0, e1 = float(ex[0]), float(ex[1])
            self.push_parts.append({"rtt": rtt, "network": max(rtt - srv, 0.0), "srv_queue": max(e0 - float(m["srv_recv"]), 0.0),
                                    "srv_insert": max(e1 - e0, 0.0), "srv_ack": max(float(m["srv_send"]) - e1, 0.0),
                                    "bytes": float(sum((header or {}).get("sizes", ()))), "frames": float(len((header or {}).get("sizes", ())))})
            del self.push_parts[:-500]

    def push_parts_summary(self) -> dict:
        """T87: p50 / p95 of each part of a push: network (rtt minus server time), srv_queue (message read -> handler starts),
        srv_insert (ring insert), srv_ack (handler done -> ack sent), rtt, bytes, frames."""
        def pick(v, q):
            v = sorted(v)
            return v[min(len(v) - 1, int(q * len(v)))]
        keys = ("rtt", "network", "srv_queue", "srv_insert", "srv_ack", "bytes", "frames")
        return {"n": len(self.push_parts)} | {k: {"p50": pick([r[k] for r in self.push_parts], 0.5),
                                                  "p95": pick([r[k] for r in self.push_parts], 0.95)}
                                              for k in keys if self.push_parts}

    def split_summary(self) -> dict:
        """Per message type (push, ping, confirm, echo): median / min / max of the round trip, the server wait and the rest."""
        return {op: {k: median_min_max(v) for k, v in d.items()} | {"n": len(d["rtt"])} for op, d in self.splits.items()}

    def _call(self, header: dict, blobs=(), timeout: float = WS_CONFIRM_TIMEOUT_S) -> dict:
        self._start()
        return asyncio.run_coroutine_threadsafe(self._request(header, blobs, timeout), self._loop).result(timeout + 5)

    def _failed(self, e: Exception) -> None:
        self.fallbacks += 1
        self.last_error = f"{type(e).__name__}: {e}"

    push_keeps = True      # T238: `push` / `push_async` take `keep` (the FramePusher sends the frames between the kept ones only then)

    @staticmethod
    def push_header(frames: list, announce=None, keep=None) -> dict:
        """The push message's header. T238: `keep` (one bool per frame) is sent as "keep" [1/0] when a frame is not kept."""
        h = {"op": "push", "times": [float(t) for t, _ in frames], "sizes": [len(j) for _, j in frames],
             "announce": None if announce is None else [float(x) for x in announce]}
        if keep is not None and not all(keep):
            if len(keep) != len(frames):
                raise ValueError("push: one keep flag per frame")
            h["keep"] = [1 if k else 0 for k in keep]
        return h

    # -- the backend interface
    def push(self, frames: list, announce=None, keep=None) -> None:
        h = self.push_header(frames, announce, keep)
        ps = time.monotonic()
        for t, _ in frames:
            self._push_start[float(t)] = ps
        for k in list(self._push_start)[:-400]:
            del self._push_start[k]
        try:
            self._call(h, [j for _, j in frames], WS_PUSH_TIMEOUT_S)
        except Exception as e:
            if self.fallback is None:
                raise
            self._failed(e)
            kept = frames if keep is None else [f for f, k in zip(frames, keep, strict=True) if k]      # T238: its ring has no other list
            self.fallback.push(kept, announce)

    def push_async(self, frames: list, announce=None, keep=None):
        """T87: send a push without waiting for the ack -> a concurrent future. Messages leave in call order; the server
        handles pushes in the order it reads them. No fallback (the pusher resends the frames with its next push)."""
        h = self.push_header(frames, announce, keep)
        ps = time.monotonic()
        for t, _ in frames:
            self._push_start[float(t)] = ps
        for k in list(self._push_start)[:-400]:
            del self._push_start[k]
        self._start()
        return asyncio.run_coroutine_threadsafe(self._request(h, [j for _, j in frames], WS_PUSH_TIMEOUT_S), self._loop)

    def confirm(self, jpegs, times, questions: list[str], window=None) -> dict:
        t0 = time.perf_counter()
        h = {"op": "confirm", "questions": questions, **self.opts,
             "window": None if window is None else [float(x) for x in window]}
        blobs: list = []
        if window is None:
            small = [resize_jpeg(j, quality=self.jpeg_q) for j in jpegs]
            n = check_payload(small, times, questions, self.session)
            h |= {"times": [float(t) for t in times], "sizes": [len(j) for j in small]}
            blobs = small
        else:
            n = payload_bytes([], [], questions, self.session)
        try:
            res = dict(self._call(h, blobs))
            res["transport"] = "ws"
        except Exception as e:  # one `.remote()` call for this confirm
            if self.fallback is None:
                raise
            self._failed(e)
            res = dict(self.fallback.confirm(jpegs, times, questions, window=window))
            res["transport"] = "remote"
        res["payload_bytes"] = n
        res["client_sec"] = time.perf_counter() - t0
        return res

    def attrib(self, t_end: float, phrase: str, people: dict, size=None, timeout: float = ATTRIB_TIMEOUT_S, kind: str | None = None) -> dict:
        """T104: {"p_yes": {person: p}, "attrib_s", ...} from the server's BAC-4B for `people` {P1: [[t, x1, y1, x2, y2], ...]}
        over the window ending at `t_end`. Raises when the server has no attribution (off, loading), answers an error or does
        not answer within `timeout` s: the caller falls back. No `.remote()` fallback. Alert path item 4: `kind` "alert" marks an
        alert's request (its own thread pool and gate rank; the model request is the same)."""
        res = self._call({"op": "attrib", "t_end": float(t_end), "phrase": phrase, "people": people,
                          "size": None if size is None else [float(size[0]), float(size[1])],
                          "max_wait_s": ATTRIB_WAIT_S,      # T246 (C-52): the server drops the job after this
                          **({"kind": kind} if kind else {})}, (), timeout)
        if res.get("error"):
            raise RuntimeError(f"attrib: {res['error']}")
        return res

    def sam_available(self) -> bool:
        """T88: does the server serve SAM focus (its ping reply says `sam`)? One ping, remembered; False when it fails."""
        if self.sam_ok is None:
            try:
                self.sam_ok = bool(self._call({"op": "ping"}, (), WS_PING_TIMEOUT_S).get("sam"))
            except Exception as e:  # noqa: BLE001
                self.focus_error = f"sam_available: {type(e).__name__}: {e}"
                return False
        return self.sam_ok

    def heartbeat(self) -> None:
        t0 = time.perf_counter()
        try:
            pong = self._call({"op": "ping"}, (), WS_PING_TIMEOUT_S)
            self.sam_ok = bool(pong.get("sam"))
            self.attrib_state = pong.get("attrib", "off")          # T104: off | loading | ready
            self.ping_secs.append(time.perf_counter() - t0)
        except Exception as e:
            if self.fallback is None:
                raise
            self._failed(e)
            self.fallback.heartbeat()

    def echo(self, payload: bytes) -> int:
        try:
            return int(self._call({"op": "echo"}, [payload], WS_PUSH_TIMEOUT_S)["n"])
        except Exception as e:
            if self.fallback is None:
                raise
            self._failed(e)
            return self.fallback.echo(payload)

    def set_min_containers(self, n: int) -> None:
        if self.fallback is not None:
            self.fallback.set_min_containers(n)

    # -- T84: SAM identity keeper (no fallback: a failed call is counted and the tracker alone decides)
    def _on_focus_box(self, m: dict) -> None:
        if float(m["t"]) < getattr(self, "focus_bound", {}).get(m["person"], -math.inf):
            self.focus_counts["stale"] = self.focus_counts.get("stale", 0) + 1      # T246 (C-50): a box of the previous binding
            return
        now = time.monotonic()
        rec = {"t": float(m["t"]), "box": [float(v) for v in m["box"]], "score": float(m["score"]),
               "sam_step_s": m.get("sam_step_s"), "recv": now, "frame_wait_s": m.get("frame_wait_s")}
        if m.get("poly"):      # T228: the outline of SAM's mask (the live view draws it); a server without it sends none
            rec["poly"] = m["poly"]
        self.focus_boxes[m["person"]] = rec
        h = self.focus_hist.setdefault(m["person"], [])
        h.append(rec)
        del h[:-60]
        self.focus_counts["boxes"] += 1
        if m.get("sam_step_s") is not None:
            self.focus_step_secs.append(float(m["sam_step_s"]))
        if self.t0 is not None:
            age = now - (self.t0() + float(m["t"]))
            self.focus_ages.append(age)
            ps = self._push_start.get(float(m["t"]))
            if ps is not None:                           # T86: capture -> push start (client hold), rest = upload + return
                self.focus_hold.append(ps - (self.t0() + float(m["t"])))
            if m.get("frame_wait_s") is not None:       # T86: age = push lag + wait on the server + SAM step + return trip
                self.focus_waits.append(float(m["frame_wait_s"]))
                self.focus_push_lag.append(age - float(m["frame_wait_s"]) - float(m.get("sam_step_s") or 0.0))
        for lst in (self.focus_step_secs, self.focus_ages, self.focus_hold, self.focus_waits, self.focus_push_lag):
            del lst[:-STATS_KEEP]              # T215 (B-A17): about 4 boxes a second per person: the newest only

    def focus_history(self, person: str) -> list:
        return list(self.focus_hist.get(person, ()))

    def focus_fps(self, window_s: float = 3.0) -> float:
        """T238: SAM boxes (masks) received per second over the last `window_s` seconds, for the person who got the most."""
        now = time.monotonic()
        counts = [sum(1 for r in list(h) if now - r["recv"] <= window_s) for h in list(self.focus_hist.values())]
        return max(counts, default=0) / window_s

    def focus_latest(self, person: str) -> dict | None:
        return self.focus_boxes.get(person)

    def _focus_call(self, header: dict) -> None:
        def go() -> None:
            try:
                self._call(header, (), WS_PUSH_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001
                self.focus_counts["errors"] += 1
                self.focus_error = f"{type(e).__name__}: {e}"
        threading.Thread(target=go, name="focus-call", daemon=True).start()     # never blocks the caller (web thread)

    def focus_start(self, person: str, t: float, box, size=None) -> None:
        """Seed SAM with `box` (xyxy px of the frame at loop time `t`, `size` = [w, h] of that frame) for `person`; returns at
        once. SAM's boxes come back in the same pixels."""
        self.focus_counts["starts"] += 1
        self._focus_forget(person, float(t) - RING_TOL_S)      # T246 (C-50): the seed frame is within the ring tolerance of `t`
        self._focus_call({"op": "focus_start", "person": person, "t": float(t), "box": [float(v) for v in box],
                         "size": None if size is None else [float(size[0]), float(size[1])]})

    def focus_stop(self, person: str) -> None:
        self.focus_counts["stops"] += 1
        self._focus_forget(person, math.inf)      # T246 (C-50): boxes still in flight for the old person are ignored
        self._focus_call({"op": "focus_stop", "person": person})

    def _focus_forget(self, person: str, bound_t: float) -> None:
        """T246 (C-50): a label given again must not inherit the previous person's SAM boxes: the latest box and the history of
        `person` go, and a box with a frame time before `bound_t` (the moment of binding; inf after a stop) is ignored."""
        self.focus_boxes.pop(person, None)
        self.focus_hist.pop(person, None)
        if not hasattr(self, "focus_bound"):      # a client built without __init__ (tests)
            self.focus_bound = {}
        self.focus_bound[person] = bound_t

    def focus_summary(self) -> dict:
        def p(v, q):
            s = sorted(v)
            return s[min(len(s) - 1, int(q * len(s)))] if s else None
        return {"starts": self.focus_counts["starts"], "boxes_received": self.focus_counts["boxes"],
                "errors": self.focus_counts["errors"], "error": self.focus_error,
                "sam_step_s": {"p50": p(self.focus_step_secs, 0.5), "p95": p(self.focus_step_secs, 0.95)},
                "box_age_s": {"p50": p(self.focus_ages, 0.5), "p95": p(self.focus_ages, 0.95)},
                "frame_wait_s": {"p50": p(self.focus_waits, 0.5)},
                "client_hold_s": {"p50": p(self.focus_hold, 0.5)},
                "push_lag_plus_return_s": {"p50": p(self.focus_push_lag, 0.5)}}

    def close(self) -> None:
        """Say bye (the server closes) and stop the loop thread. Idempotent."""
        if self._thread is None:
            return

        async def bye() -> None:
            ws, self._ws = self._ws, None
            if ws is not None:
                with contextlib.suppress(Exception):
                    await ws.send(pack_msg({"op": "bye"}))
                    await ws.close()

        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(bye(), self._loop).result(5)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=2)
        self._thread = None


# ---------------------------------------------------------------------------------------------- T171: one container
# the proposer's entry points (vllm_backend); T299: `score_yes_null`; T301: `ground` (who did it)
GATED_CALLS = ("plan", "score_yes", "score_yes_batch", "score_yes_null", "score_options", "score_tags", "describe", "ask", "ground")


class GatedBackend:
    """T171: a watch backend (the proposer) whose model calls take the GPU lock of the confirm stack, so the proposer, the confirms and
    the per-person checks of one container queue on one lock. The policy is the one of `ModelGate`: proposer, confirm and person check
    are served one at a time; the pre-encoder and the SAM thread (speculative) wait for all of them. The queue wait of every call is
    recorded under `stage`. The wrapped calls do not call each other through this object (no nested acquire)."""

    def __init__(self, inner, gate: ModelGate, stage: str = "proposer") -> None:
        self.inner, self.gate, self.stage = inner, gate, stage
        # T215 (B-A10): a scorer that takes the lock itself, around each generate call only (decoding and the chat template stay
        # outside it), is given the gate; the calls below then only name the stage. `plan` is three structured calls: three holds.
        sc = getattr(inner, "sc", None)
        self.inner_gated = sc is not None and hasattr(sc, "gate")
        if self.inner_gated:
            sc.gate = gate

    def __getattr__(self, name: str):
        attr = getattr(self.inner, name)
        if name not in GATED_CALLS or not callable(attr):
            return attr
        if self.inner_gated:
            def staged(*args, **kw):
                with self.gate.stage(self.stage):
                    return attr(*args, **kw)
            return staged

        def gated(*args, **kw):
            with self.gate.stage(self.stage), self.gate:
                return attr(*args, **kw)
        return gated


class InprocConfirmer(WsConfirmer):
    """T171: the interface of `WsConfirmer` on a `ConfirmStack` (scripts/modal_vjlm_confirm.py) loaded in this process: no WebSocket, no
    second copy of the frames beyond the ring push the `FramePusher` already does. Every call is the same message the socket would
    carry, run through `ws_dispatch` (so the ops, the session rules and the errors are the server's) on thread pools like the server's:
    one for confirms (2), one for pushes and echo (1, in call order), one for per-person checks (1). No fallback: a failed call raises.
    docs/MULTICAM_DESIGN.md: several confirmers may share one stack, each with its own session. Only one with `attach_focus` True (the
    primary camera's) takes the FocusKeeper's sink and serves focus_start / focus_stop; the others answer those as a server without SAM."""

    def __init__(self, stack, fallback=None, url=None, token=None, app: str = "inproc", path: str = "mp4", prefill: str = "shared",
                 compare: bool = False, jpeg_q: int = JPEG_QUALITY, connect=None, attach_focus: bool = True) -> None:
        super().__init__(None, "inproc", "", app, path, prefill, compare, jpeg_q)
        self.stack = stack
        self.gate = stack.model_lock
        self.owner = object()
        self.pools = {"confirm": ThreadPoolExecutor(max_workers=WS_CONFIRM_THREADS, thread_name_prefix="inproc-confirm"),
                      "push": ThreadPoolExecutor(max_workers=1, thread_name_prefix="inproc-push"),
                      "attrib": ThreadPoolExecutor(max_workers=1, thread_name_prefix="inproc-attrib"),
                      "alert_attrib": ThreadPoolExecutor(max_workers=1, thread_name_prefix="inproc-alert-attrib")}      # item 4
        self.closed = False
        self.connects = 1
        self.attach_focus = bool(attach_focus)
        if self.attach_focus and stack.focus is not None:
            stack.focus.sink = self._sink

    def _sink(self, obj: dict) -> None:
        """The FocusKeeper's thread calls this with what the socket would send: focus_box, focus_error."""
        if obj.get("op") == "focus_box":
            self._on_focus_box(obj)
        elif obj.get("op") == "focus_error":
            self.focus_counts["errors"] += 1
            self.focus_error = f"{obj.get('person')}: {obj.get('error')}"

    def _start(self) -> None:
        return None

    def _run(self, h: dict, blob: bytes, t_sub: float) -> dict:
        s, op = self.stack, h.get("op")
        stage = {"confirm": "confirm", "attrib": attrib_stage(h)}.get(op, "background")
        if h.get("session") is not None:
            s.sessions.touch(h["session"], self.owner)
        e0 = time.monotonic()
        with self.gate.stage(stage):
            res = ws_dispatch(h, blob, s.push, s.confirm, s.lease.renew, s.focus if self.attach_focus else None, s.attrib)
        e1 = time.monotonic()
        self._record_split(op or "?", e1 - t_sub, {"srv_recv": t_sub, "srv_send": e1, "srv_exec": [e0, e1]}, h)
        return res

    def _submit(self, header: dict, blobs=()):
        if self.closed:
            raise ConnectionError("the in-process confirmer is closed")
        op = header.get("op")
        pool = self.pools["confirm" if op == "confirm" else ("alert_attrib" if attrib_stage(header) == ALERT_ATTRIB_STAGE else "attrib")
                          if op == "attrib" else "push"]
        t_sub = time.monotonic()
        extra = {"recv_s": t_sub} if op == "attrib" else {}      # T246 (C-52): a job still queued after its deadline is dropped
        return pool.submit(self._run, {**header, "id": 0, "session": self.session, **extra}, b"".join(blobs), t_sub)

    def _call(self, header: dict, blobs=(), timeout: float = WS_CONFIRM_TIMEOUT_S) -> dict:
        return self._submit(header, blobs).result(timeout)

    def push_async(self, frames: list, announce=None, keep=None):
        h = self.push_header(frames, announce, keep)
        ps = time.monotonic()
        for t, _ in frames:
            self._push_start[float(t)] = ps
        for k in list(self._push_start)[:-400]:
            del self._push_start[k]
        return self._submit(h, [j for _, j in frames])

    def confirm(self, jpegs, times, questions: list[str], window=None) -> dict:
        res = super().confirm(jpegs, times, questions, window)
        res["transport"] = "inproc"
        return res

    def close(self) -> None:
        """Release this client's session, detach from the focus keeper, stop the pools. Idempotent. The stack stays loaded. Only the
        people of this client's own session are stopped: other confirmers on the same stack keep theirs."""
        if self.closed:
            return
        self.closed = True
        s = self.stack
        if s.focus is not None and s.focus.sink == self._sink:
            s.focus.sink = None
            for key in s.focus.active():
                if key[0] == self.session:
                    with contextlib.suppress(Exception):
                        s.focus.stop(*key)
        with contextlib.suppress(Exception):
            s.sessions.release(self.session, self.owner)
        for p in self.pools.values():
            p.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------------------------- service
class ConfirmService:
    """Pairs, the backend and the worker thread. `submit` returns at once; `poll()` returns finished requests as
    (token, result or None, error or None). A request replaced by a newer one for the same key is dropped if the worker
    has not started it, and reported by the loop as superseded when its answer arrives."""

    def __init__(self, backend, pairs: list[dict] | None = None, min_p: float = MIN_P, ping_n: int = 0,
                 echo_n: int = 0, echo_bytes: int = ECHO_BYTES, ack_wait_s: float = ACK_WAIT_S) -> None:
        self.ack_wait_s = ack_wait_s     # T72: longest wait for a push acknowledgement before a window confirm
        self.backend, self.pairs, self.min_p = backend, pairs if pairs is not None else load_pairs(), min_p
        self.ping_n = ping_n             # T70: heartbeat round trips measured right after the warm-up call
        self.ping_secs: list[float] = []
        self.ping_error: str | None = None
        self.echo_n, self.echo_bytes = echo_n, echo_bytes    # T71: uploads of a clip-sized payload, no model work
        self.echo_secs: list[float] = []
        self.echo_error: str | None = None
        self.calls = 0                   # requests that reached the backend
        self.skipped_superseded = 0      # T82: jobs dropped by the worker without a backend call
        self.skipped_spec = 0            # speculative jobs dropped because a newer real job was submitted
        self._spec_tokens: set = set()   # speculative confirm: tokens submitted with `speculative` and not adopted yet
        self._real_newest: tuple[float | None, int | None] = (None, None)      # (end, token) of the newest real job
        self.queue_secs: list[float] = []   # T82: submit to worker pick-up, per answered job
        self.is_live = None              # T82: callable(token) -> bool, set by the watch loop
        self.ring_misses = 0             # T72: confirms by window the server could not serve (sent again with frames)
        self.by_window = 0               # T72: confirms answered from the server ring
        self.pusher: FramePusher | None = None
        self.preencode = True            # T73: announce windows to the server (only with a pusher)
        self._q: queue.Queue = queue.Queue()
        self._done: queue.Queue = queue.Queue()
        self._t_submit: dict = {}        # T75: token -> monotonic time of submit
        self._latest: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._busy = 0
        self.rtts: list[float] = []      # seconds per answered confirm (backend call only)
        self.warm_sec: float | None = None   # the warm-up call, once it has answered
        self.warm_error: str | None = None
        self.warming = False                 # T81: True from warm_up() until the warm-up confirm has returned
        self._raised = False
        self.rows: list[dict] = []       # every answered confirm's result (timings)
        self.hb: Heartbeat | None = None
        self.thread = threading.Thread(target=self._run, name="confirm", daemon=True)
        self.thread.start()

    def submit(self, key, token: int, jpegs: list[bytes], times: list[float], questions: list[str],
               window=None, end: float | None = None, speculative: bool = False) -> None:
        """`jpegs`/`times` always go along: they are what a ring_miss falls back to. `window`: see `window_for`. With
        `end` (loop time of the alert) and no `window`, the confirm thread waits for the announce of `end` (or, without one pending, a fresh
        push acknowledgement if needed; `ack_wait_s` at most) and then takes `window_for(end)`; the answer names the window it was
        scored on (`window`: [t0, t1], None when it was scored on the sent frames). `speculative` (LV_SPEC_CONFIRM): the job ranks
        below the real ones and is dropped once a real job of a later window is submitted, until `adopt(token)` makes it real."""
        with self._lock:
            self._latest[key] = token
            self._busy += 1
            if speculative:
                self._spec_tokens.add(token)
            else:
                ne, nt = self._real_newest
                self._real_newest = (end if ne is None or (end is not None and end > ne) else ne,
                                     token if nt is None or token > nt else nt)
        self._t_submit[token] = time.monotonic()
        self._q.put((key, token, jpegs, times, questions, (window, end)))

    def adopt(self, token) -> None:
        """Speculative confirm: the job `token` is a real request now (`WatchLoop._hold` took it): ranked and kept as one."""
        with self._lock:
            self._spec_tokens.discard(token)

    def _spec_stale(self, j) -> bool:
        """(under `_lock`) A speculative job a real job of a later window (else a newer token) was submitted after."""
        if j[1] not in self._spec_tokens:
            return False
        ne, nt = self._real_newest
        end = j[5][1]
        if end is not None and ne is not None:
            return ne > end
        return nt is not None and nt > j[1]

    def window_for(self, end: float, span: float = SPAN_S) -> tuple[float, float] | None:
        """The (t0, t1) to ask the server for at loop time `end`, or None (no pusher, nothing pushed, or the newest pushed
        frame is more than PUSH_STALE_S old). t1 is the newest frame the server holds, so up to one push period before
        `end`; the server selects exactly as `pick_frames` would for that end."""
        if self.pusher is not None:
            ann = self.pusher.announced.get(end)        # T76: exactly the window pre-encoded for this tick
            if ann is not None:
                return ann
        u = None if self.pusher is None else self.pusher.until
        if u is None or end - u > PUSH_STALE_S:
            return None
        return announce_window(end, u, span)

    def announce(self, end: float) -> bool:
        """T73: the Qwen tick ending at loop time `end` has direction watches; push the new frames now and announce the
        window a confirm for this tick would use. False when there is no pusher or pre-encoding is off."""
        if self.pusher is None or not self.preencode:
            return False
        self.pusher.request(end)
        return True

    def evidence_summary(self) -> dict:
        """T73: how the answered confirms got their evidence, and the server's counters from the newest answer."""
        ev = [r.get("evidence") for r in self.rows]
        pre = next((r["preencode"] for r in reversed(self.rows) if r.get("preencode")), None)
        return {"cached": ev.count("cached"), "waited": ev.count("waited"), "fresh": ev.count("fresh"),
                "announced": self.pusher.announces if self.pusher else 0, "server": pre,
                # T74: per confirm, where the alert-to-answer time went: waiting for the newest frame ack, the confirm round
                # trip itself (wall minus that wait), and how the server got its evidence
                "split": [{"ack_wait_sec": r.get("ack_wait_sec"),
                           "rtt_sec": r["wall_sec"] - (r.get("ack_wait_sec") or 0.0) if "wall_sec" in r else None,
                           "evidence": r.get("evidence")} for r in self.rows]}

    def _live(self, key, token) -> bool:
        """T82: a job is worth a backend call unless a newer job for its key was submitted, or the loop (`is_live`) has
        dropped it (a newer window for the same item replaced it, or it was answered)."""
        with self._lock:
            if self._latest.get(key) != token:
                return False
        return self.is_live is None or bool(self.is_live(token))

    def _drain(self, jobs: list) -> None:
        """Move everything waiting in the queue into `jobs`; a warm-up job is run at once (the others keep waiting)."""
        while True:
            try:
                j = self._q.get_nowait()
            except queue.Empty:
                return
            if j[0] == _WARM:
                self._warm_call(j[2], j[3], j[4])
            else:
                jobs.append(j)

    def _run(self) -> None:
        jobs: list = []
        while not self._stop.is_set():
            if not jobs:
                try:
                    j = self._q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if j[0] == _WARM:
                    self._warm_call(j[2], j[3], j[4])
                else:
                    jobs.append(j)
            self._drain(jobs)
            t_deq = time.monotonic()
            live = []
            for j in jobs:                   # T82: superseded jobs never reach the backend
                with self._lock:
                    stale = self._spec_stale(j)
                if not stale and self._live(j[0], j[1]):
                    live.append(j)
                else:
                    self._t_submit.pop(j[1], None)
                    self.skipped_superseded += 1
                    self.skipped_spec += stale
                    with self._lock:
                        self._spec_tokens.discard(j[1])
                    self._done.put((j[1], None, "superseded before it was sent"))
            jobs = []
            if not live:
                continue
            with self._lock:
                spec = {j[1] for j in live if j[1] in self._spec_tokens}
            live.sort(key=lambda j: (j[1] not in spec, j[1]), reverse=True)       # real jobs first, newest window first
            head = live[0]
            t0 = time.perf_counter()
            waited = None
            window = head[5][0]
            end = head[5][1]
            try:
                if window is None and end is not None and self.pusher is not None:
                    waited = self.pusher.wait_ack(end, max_s=self.ack_wait_s)
                    window = self.window_for(end)
            except Exception as e:  # noqa: BLE001
                self._done.put((head[1], None, f"{type(e).__name__}: {e}"))
                jobs = live[1:]
                continue
            group = [head]
            rest = []
            for j in live[1:]:               # T82: jobs for the same window go in one call
                w = None
                if window is not None:
                    w = j[5][0] if j[5][0] is not None else (
                        self.window_for(j[5][1]) if j[5][1] is not None and self.pusher is not None else None)
                (group if window is not None and w == window else rest).append(j)
            jobs = rest
            self._send_group(group, window, waited, t0, t_deq)

    def _send_group(self, group: list, window, waited, t0: float, t_deq: float) -> None:
        questions: list[str] = []
        idx = []
        for j in group:
            ix = []
            for q in j[4]:
                if q not in questions:
                    questions.append(q)
                ix.append(questions.index(q))
            idx.append(ix)
        head = group[0]
        jpegs, times = head[2], head[3]
        try:
            self.calls += 1
            by_window = False
            if window is not None:
                res = dict(self.backend.confirm(None, None, questions, window=window))
                if res.get("error") == "ring_miss":
                    self.ring_misses += 1
                    res = dict(self.backend.confirm(jpegs, times, questions))
                else:
                    self.by_window += 1
                    by_window = True
            else:
                res = dict(self.backend.confirm(jpegs, times, questions))
        except Exception as e:  # noqa: BLE001 - a cloud failure must not stop the watch
            with self._lock:
                self._spec_tokens.difference_update(j[1] for j in group)
            for j in group:
                self._t_submit.pop(j[1], None)
                self._done.put((j[1], None, f"{type(e).__name__}: {e}"))
            return
        if waited is not None:
            res["ack_wait_sec"] = waited
        res["window"] = [float(window[0]), float(window[1])] if by_window else None      # the window scored (None: the sent frames)
        res["wall_sec"] = time.perf_counter() - t0
        res["t_done"] = time.monotonic()
        self.rtts.append(res["wall_sec"])
        del self.rtts[:-STATS_KEEP]
        with self._lock:
            self._spec_tokens.difference_update(j[1] for j in group)
        for j, ix in zip(group, idx, strict=True):
            r = dict(res)
            r["p_yes"] = [res["p_yes"][i] for i in ix]
            r["queue_sec"] = t_deq - self._t_submit.pop(j[1], t_deq)
            r["batched"] = len(group)
            self.queue_secs.append(r["queue_sec"])
            self.rows.append(r)
            del self.rows[:-STATS_KEEP], self.queue_secs[:-STATS_KEEP]      # T215 (B-A17)
            self._done.put((j[1], r, None))

    def _warm_call(self, jpegs, times, questions) -> None:
        t0 = time.perf_counter()
        try:
            self.backend.confirm(jpegs, times, questions)
            self.warm_sec = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            self.warm_error = f"{type(e).__name__}: {e}"
            return
        finally:
            self.warming = False
        if hasattr(self.backend, "heartbeat"):
            for _ in range(self.ping_n):
                t1 = time.perf_counter()
                try:
                    self.backend.heartbeat()
                except Exception as e:  # noqa: BLE001
                    self.ping_error = f"{type(e).__name__}: {e}"
                    break
                self.ping_secs.append(time.perf_counter() - t1)
        if self.echo_n and hasattr(self.backend, "echo"):
            payload = os.urandom(self.echo_bytes)           # incompressible, like JPEGs
            for _ in range(self.echo_n):
                t1 = time.perf_counter()
                try:
                    self.backend.echo(payload)
                except Exception as e:  # noqa: BLE001
                    self.echo_error = f"{type(e).__name__}: {e}"
                    break
                self.echo_secs.append(time.perf_counter() - t1)

    def warm_up(self) -> None:
        """Session start: ask for one warm container, then send one throw-away confirm in the background (it loads the
        model; real confirms queue behind it). Pair with `release()` in a finally."""
        try:
            self.backend.set_min_containers(1)
            self._raised = True
            if hasattr(self.backend, "heartbeat"):
                self.hb = Heartbeat(self.backend.heartbeat)
                self.hb.start()
        except Exception as e:  # noqa: BLE001 - the watch still runs; scaledown_window stays the backstop
            self.warm_error = f"set_min_containers(1): {type(e).__name__}: {e}"
        jpegs, times = _blank_clip()
        self.warming = True
        self._q.put((_WARM, 0, jpegs, times, ["Is someone opening a door?"], (None, None)))

    def release(self) -> None:
        """Back to min_containers=0 (idempotent; a no-op if `warm_up` never raised it)."""
        if self.hb is not None:
            self.hb.stop()
        if not self._raised:
            return
        self._raised = False
        try:
            self.backend.set_min_containers(0)
        except Exception as e:  # noqa: BLE001
            self.warm_error = f"set_min_containers(0): {type(e).__name__}: {e}"

    def timings(self) -> dict:
        return timing_summary(self.rows)

    def ping_summary(self) -> dict | None:
        return median_min_max(self.ping_secs)

    def echo_summary(self) -> dict | None:
        return median_min_max(self.echo_secs)

    def queue_summary(self) -> dict | None:
        q = self.queue_secs
        return {"n": len(q), "p50": statistics.median(q), "max": max(q)} if q else None

    def heartbeat_summary(self) -> dict | None:
        s = self.hb.secs if self.hb else []
        return {"median": statistics.median(s), "max": max(s)} if s else None

    def poll(self, wait_s: float = 0.0) -> list[tuple]:
        out = []
        try:
            out.append(self._done.get(timeout=wait_s) if wait_s > 0 else self._done.get_nowait())
            while True:
                out.append(self._done.get_nowait())
        except queue.Empty:
            pass
        with self._lock:
            self._busy -= len(out)
        return out

    def redeliver(self, token, res, err) -> None:
        """Speculative confirm (loop `_spec_redeliver`): put an answer the loop took too early back, as if it had just arrived."""
        with self._lock:
            self._busy += 1
        self._done.put((token, res, err))

    def outstanding(self) -> int:
        with self._lock:
            return self._busy

    def stop(self) -> None:
        self._stop.set()
        if self.pusher is not None:
            self.pusher.stop()
        close = getattr(self.backend, "close", None)
        if close is not None:
            close()
