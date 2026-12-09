"""T53: the live watch loop. One thread runs windows; instructions arrive from any thread through `submit`.

Backend (injectable): plan(instruction, current labels) -> Plan (raises PlanError); score_yes(frames, question) -> (yes, no);
score_options(frames, question, options) -> probabilities of options + "none of these";
describe(frames) -> one neutral sentence about what the person is doing (no mention of any watch item). Clock (injectable): now() seconds, sleep(s). Frames are JPEG bytes.
"""
from __future__ import annotations

import bisect
import contextlib
import inspect
import itertools
import json
import math
import os
import pathlib
import queue
import re
import statistics
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from secondlook.slice import alerts as A
from secondlook.watch import focus as F
from secondlook.watch import ground as G
from secondlook.watch import held as H
from secondlook.watch import sensitivity as SENS
from secondlook.watch import temporal as TM
from secondlook.watch import tick as TK
from secondlook.watch import zones as ZN
from secondlook.watch.engines import EngineUnavailable
from secondlook.watch.plan import (
    NOT_INSTRUCTION,
    PRIOR_NULLS,
    SECOND_ARMS,
    Decide,
    LookalikeCache,
    Lookalikes,
    Plan,
    PlanError,
    PriorCache,
    WatchItem,
    add_by_default,
    apply_plan,
    prior_cfg,
    rule_id,
    second_cfg,
)

NONE_OPTION = "none of these"
_UNSET = object()


ATTRIB_SPAN_S = 4.0            # T113: span of a periodic check (the server's ATTRIB_SPAN_S)
ATTRIB_MIN_S = 1.0            # T113: a periodic check needs at least this many seconds of acknowledged frames
ATTRIB_RETRY_WAIT_S = 1.5     # T108: after a ring_miss, the longest wait for the next push acknowledgement before the one retry
DET_ENV = "SECONDLOOK_DETERMINISTIC"   # T172: "1" = periodic person checks driven by media time (scripts/ava_person_eval.py sets it)
DET_SETTLE_S = 1.5            # T172: a person rule is first checked at the first grid time at least this long after it arrived
DET_MARGIN_S = 0.3            # T172: a check at media time m runs once frames up to m + this are in the buffer and the ring
DET_WAIT_S = 120.0            # T172: longest wait for the ring to hold the frames of a check (then `det_wait_timeout`)
DET_READY_WAIT_S = 5.0        # T172: longest wait for the tracker and SAM to reach a check's time (then `det_wait_timeout`)
DET_RETRIES = 5               # T172: a failed check (busy, timeout, ring miss) is asked again this many times
DET_STAMP_SLACK_S = 0.05      # T290: after the stream ends, frame-stamp delay allowed on top of one kept-frame interval (see det_due)
SMOOTH_ENV = "SECONDLOOK_PC_SMOOTH"    # T175: K (int >= 1) = instants scored per periodic check (scripts/ava_person_eval.py --pc-smooth sets it)
REARM_MODES = ("below", "after_alert")   # T262: person-rule re-arm forms of `WatchLoop(rearm_mode=...)`; "below" is the default
SUPPRESS_PREFETCH = os.environ.get("LV_SUPPRESS_PREFETCH", "1") != "0"   # alert path item 3 (default on): see `_suppress_prefetch`
SHADOW_AFTER_SUBMIT = os.environ.get("LV_SECOND_SHADOW_AFTER", "1") != "0"   # alert path item 5 (default on): see `_window`
THUMBS_KEEP = 32             # alert path item 7: inline pictures kept (one per window with alerts)
# alert path item 8 (off by default): with LV_ENGINE_LOCKS=1 (one GPU lock per engine, confirm.EngineGates) the window is announced at the
# top of `_window` too (the encoder runs beside the proposer) and the grounding request of a held alert goes out with its confirm
PIPELINE = os.environ.get("LV_ENGINE_LOCKS", "").strip() == "1"
# latency: LV_FRAME_SYNC=1 (off by default) starts each continuous window right after a new frame is stored (`_wait_fresh_frame`)
FRAME_SYNC = os.environ.get("LV_FRAME_SYNC", "").strip() == "1"
FRAME_SYNC_MAX_S = 0.08          # at most this long (more than one frame interval at 16 stored frames a second)
FRAME_SYNC_POLL_S = 0.002
# speculative confirm (off by default): LV_SPEC_CONFIRM=1 submits a window's confirm before the proposer for the armed rules whose last
# proposer read had p_yes >= LV_SPEC_P; a rule that becomes a candidate reuses that job, the others drop it (see `_spec_submit`)
SPEC_ENV, SPEC_P_ENV, SPEC_P_DEFAULT = "LV_SPEC_CONFIRM", "LV_SPEC_P", 0.3
FINISHER_ENV = "LV_ALERT_FINISHER"   # alert path item 2: "0" = the post-confirm chain runs in the thread that polled (as before)
FINISHER_WAIT_S = 60.0       # alert path item 2: longest wait for the queued finishes (finisher_drain, stop_finisher)
PREFETCH_WAIT_S = 20.0       # longest wait for an attribution or grounding request sent with the confirm (then the error path)
EVENT_GAP_S = 6.0            # T176: the live default of `event_gap_s`: seconds the action must be absent before a rule alerts again
SMOOTH_SPAN_S = 1.0          # T175: the K instants of a check are spread over the last second: end, end - 1/K, ..., end - (K-1)/K
ATTRIB_MODES = ("outline", "crop", "choice", "crop_verify", "bac")
LAPTOP_ATTRIB = ("crop", "choice", "crop_verify")     # T97: the modes that change how a window is scored; "bac" (T104) gates alerts
ABSENCE_RULE = re.compile(
    r"\b(?:out of (?:the )?(?:frame|view|camera|sight|screen)|not (?:in|on|within) (?:the )?(?:frame|view|camera|screen)|"
    r"left (?:the )?(?:frame|view|camera|room)|disappear(?:s|ed|ing)? from (?:the )?(?:frame|view|camera|screen)|"
    r"go(?:es|ne)? out of (?:the )?(?:frame|view|camera|screen))\b",
    re.IGNORECASE,
)
NO_ONE_RULE = re.compile(r"\b(?:no one|nobody|empty room|everyone leaves|everyone left|no person|no people)\b", re.IGNORECASE)


def is_absence_rule(it: WatchItem) -> bool:
    """True when a watch rule asks whether a tracked person left view or whether the frame has no people, or carries an absence
    time ("no one in the room for 2 hours", "no motion for 30 minutes": watch/temporal.py)."""
    if getattr(it, "absent_s", 0) > 0:
        return True
    text = f"{it.label} {it.question}"
    if it.scope != F.EVERYONE:
        return bool(ABSENCE_RULE.search(text))
    return bool(NO_ONE_RULE.search(text))


def is_zone_rule(it: WatchItem) -> bool:
    """Item 9: a zone rule ("someone enters the door zone") is decided by the tracker boxes and the drawn zones, never by a model."""
    return bool(getattr(it, "zone", ""))


def is_tracker_rule(it: WatchItem) -> bool:
    """Rules the tracker decides (absence and zone rules): no proposer question, no confirm, no person check, no attribution."""
    return is_absence_rule(it) or is_zone_rule(it)


_LABEL_RE = re.compile(r"^P\d+$")
ZONE_VERB = {"enter": "enters", "exit": "leaves", "inside": "is in"}


def name_scope(text: str, hits: list[dict]) -> str:
    """Item 11: each named person of `hits` (face.FaceMemory.named_in) in `text` replaced by their live label ("watch Mom for falls"
    -> "watch P1 for falls"). Raises PlanError when a named person has no live label (not in view)."""
    for h in hits or ():
        name = str(h.get("name") or "")
        if not name:
            continue
        if not h.get("label"):
            raise PlanError(f"{name} is not in view right now")
        text = re.sub(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", str(h["label"]), text, flags=re.IGNORECASE)
    return text


def zone_sentence(ev: dict, it: WatchItem) -> str:
    """The alert sentence of a zone firing: "P1 entered the door zone." (a person without a label is "Someone")."""
    key = str(ev.get("person") or "")
    who = key if _LABEL_RE.match(key) else "Someone"
    z = ev.get("zone") or getattr(it, "zone", "")
    if ev.get("type") == "zone_enter":
        return f"{who} entered the {z} zone."
    if ev.get("type") == "zone_exit":
        return f"{who} left the {z} zone."
    hold = float(getattr(it, "hold_s", 0.0) or 0.0)
    if hold > 0:
        return f"{who} has been in the {z} zone for {TM.fmt_s(hold)}."
    return f"{who} is in the {z} zone."


# ------------------------------------------------------------------ T299: the scene gate as pure functions (scripts/replay_prior_t299.py)
LOGIT_EPS = 1e-300           # a zero mass is read as this, so d stays finite


def yes_logit(y: float, n: float) -> float:
    """T299: the yes-no logit d = log(yes / no) of one read (masses as score_yes returns them)."""
    return math.log(max(float(y), LOGIT_EPS)) - math.log(max(float(n), LOGIT_EPS))


def calibrated_logit(d: float, d0: float, alpha: float) -> float:
    """T299: d_cal = (1 + alpha) d - alpha d0: the rule's content-free prior d0 taken out of the read d (alpha 0 = d)."""
    return (1.0 + alpha) * d - alpha * d0


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def calibrated_read(y: float, n: float, d0: float | None, alpha: float) -> tuple[float, float]:
    """T299: the (yes, no) the scene gate reads: (y, n) unchanged when alpha is 0 or there is no prior; else (p, 1 - p) with
    p = sigmoid(d_cal)."""
    if alpha == 0 or d0 is None:
        return y, n
    p = sigmoid(calibrated_logit(yes_logit(y, n), d0, alpha))
    return p, 1.0 - p


def gate_yes(y: float, n: float) -> bool:
    """A window is yes for the scene gate when yes > no (as A.alert_times)."""
    return y > n


def while_gate(h: list, disarmed: bool, need: int, rearm_no: int = A.REARM_NO, after: float | None = None) -> tuple[bool, bool]:
    """Policy "while" (T76) on the history `h` [(end, yes, no)] of one rule: -> (candidate at the last window, disarmed after it).
    A disarmed rule re-arms after `rearm_no` no windows in a row; an armed rule is a candidate after `need` yes windows in a row.
    T343 (F05 C13): `after` = the end of the window whose alert disarmed the rule; then any run of `rearm_no` no windows ending after
    it re-arms, also one that ran before the disarm was recorded (a late confirm answer). None: the trailing run only, as before."""
    yes_run = no_run = 0
    for _t, y, n in reversed(h):
        if gate_yes(y, n):
            if no_run:
                break
            yes_run += 1
        else:
            if yes_run:
                break
            no_run += 1
    if disarmed and no_run >= rearm_no:
        disarmed = False
    if disarmed and after is not None:
        run = 0
        for t, y, n in h:
            if t <= after:
                continue
            run = 0 if gate_yes(y, n) else run + 1
            if run >= rearm_no:
                disarmed = False
                break
    return (not disarmed and yes_run >= need), disarmed


TIMING_KEYS = ("tick_start", "end_sched", "proposer_done", "frame_newest_capture", "frame_newest_recv", "submit", "confirm_done",
               "attrib_done", "emit")


def alert_timing(tick: dict | None, stamps: dict | None, emit: float, wall_now: float | None) -> dict:
    """Latency study L1: the `timing` of an alert, loop seconds: tick_start (the window started), end_sched (its grid time),
    proposer_done (= the older `t_window_end`), frame_newest_capture (capture time of the newest frame of the window, server clock),
    frame_newest_recv (when the server received that frame; None without a push source), submit (confirm sent), confirm_done (its
    answer acted on), attrib_done (attribution and grounding over), emit; None where a stage did not run. `mono_to_wall` = wall
    seconds (epoch) - loop seconds, so wall = loop + mono_to_wall. `trigger` (L2) and `check` (a periodic person check) when set; `spec`
    (LV_SPEC_CONFIRM) when the alert's confirm was submitted before the proposer: that submit minus proposer_done (negative)."""
    tick, stamps = tick or {}, stamps or {}
    out = {k: None for k in TIMING_KEYS}
    out.update({k: v for k, v in tick.items() if k in TIMING_KEYS or k in ("trigger", "check", "frame_capture_ms", "frame_seq", "spec")})
    out.update({k: v for k, v in stamps.items() if k in TIMING_KEYS})
    out["t_window_end"] = out["proposer_done"]
    out["emit"] = emit
    for k, v in list(out.items()):
        if isinstance(v, float):
            out[k] = round(v, 4)
    out["mono_to_wall"] = None if wall_now is None else round(wall_now - emit, 4)
    return out


def same_window(res: dict | None, want) -> bool:
    """Speculative confirm: did the answer `res` say it was scored on the server window `want` (t0, t1)? False without a `window`."""
    w = res.get("window") if isinstance(res, dict) else None
    if want is None or not isinstance(w, list | tuple) or len(w) != 2:
        return False
    try:
        return abs(float(w[0]) - want[0]) < 1e-6 and abs(float(w[1]) - want[1]) < 1e-6
    except (TypeError, ValueError):
        return False


def event_ongoing(ev: dict | None, t: float, gap: float | None) -> bool:
    """T176: is the event `ev` ({"t_end", ...} or None) still going at `t` with the gap `gap` (None = never)?"""
    return gap is not None and ev is not None and t - ev["t_end"] <= gap


# ------------------------------------------------------------------ T303: second look and look-alike options (scripts/replay_second_t303.py)
SECOND_BEFORE_S = 2.0        # a state-change rule's clip: this many seconds before the window plus the window (VSS "start" anchor)
SECOND_NEWEST_S = 2.0        # an ongoing action's clip: the newest this many seconds of the window (VSS "end" anchor)
OPTIONS_Q = "Which of these is happening in these frames?"
REPLAY_ARMS = ("control", *SECOND_ARMS)      # control = no check (LV_SECOND off or shadow)


def anchor_times(kind: str, end: float, n: int, window_s: float, before_s: float = SECOND_BEFORE_S,
                 newest_s: float = SECOND_NEWEST_S) -> tuple[list[float], float]:
    """T303: (n frame times, span) of the second look at the window ending at `end`. state: evenly over [end - window_s - before_s, end],
    so the frames span before and after the change; ongoing (and any other kind): evenly over the newest `newest_s` seconds."""
    span = window_s + before_s if kind == "state" else min(newest_s, window_s)
    return A.window_frame_times(end, n, span), span


def option_order(n: int, k: int) -> list[int]:
    """T303: the order the n options are shown in at the k-th window: rotated by k (against a letter bias); index 0 is the rule."""
    return [(i + k) % n for i in range(n)] if n else []


def options_ok(probs, rule_pos: int) -> bool | None:
    """T303: does the rule's option (shown at `rule_pos`) have the highest probability among the options and "none of these"? A tie with
    any other option is not a win. None when there is no read (no probabilities)."""
    if not probs or not 0 <= rule_pos < len(probs):
        return None
    p = float(probs[rule_pos])
    return all(p > float(q) for j, q in enumerate(probs) if j != rule_pos)


def _verb(phrase: str) -> str:
    """"someone drinks water" -> "drinks water" (the look-alikes are written in the rule's form)."""
    return re.sub(r"^(?:someone|somebody|anyone|anybody|a person|the person|people)\s+", "", phrase.strip(), flags=re.IGNORECASE)


def look_question(question: str, lookalikes) -> str:
    """T303: the second look's forced yes/no question: the rule's question, with the no answer defined in words."""
    alts = [_verb(x) for x in lookalikes if x.strip()]
    if len(alts) > 1:
        only = f"the person only {', '.join(alts[:-1])} or {alts[-1]}, or if "
    elif alts:
        only = f"the person only {alts[0]}, or if "
    else:
        only = ""
    return f"{question.strip()} Answer yes only if it clearly happens in these frames. Answer no if {only}nothing of this kind happens."


def second_pass(arm: str, rec: dict | None) -> bool:
    """T303: does a would-fire scene alert go on (to the confirm hold) under `arm`? control: always. options / look: that check's `ok` is
    not False; both: neither is False. A check that could not run (`ok` None: no look-alikes, a failed read) does not stop the alert."""
    if arm == "control":
        return True
    if arm not in SECOND_ARMS:
        raise ValueError(f"arm is one of {REPLAY_ARMS}, not {arm!r}")
    need = ("options", "look") if arm == "both" else (arm,)
    rec = rec or {}
    return all((rec.get(k) or {}).get("ok") is not False for k in need)


def det_grid_time(k: int, step_s: float) -> float:
    """T172: media time (seconds since the first frame) of the k-th periodic check; k counts from 1."""
    return k * step_s


def det_first_index(arrival_media_s: float, step_s: float, settle_s: float = DET_SETTLE_S) -> int:
    """T172: index of the first grid check of a rule that arrived at media time `arrival_media_s`: the first grid time that
    is at least `settle_s` after the arrival (the arrival is wall-clock; the settle time keeps the grid point it lands on
    stable against small shifts of the arrival)."""
    return max(1, math.ceil((max(0.0, arrival_media_s) + settle_s) / step_s - 1e-9))


def det_due(m: float, newest: float, final: bool, kept_gap: float) -> bool:
    """T290: is the grid check at media time `m` due, with the newest kept frame at media time `newest`?

    While frames still come (T172, unchanged): when a kept frame DET_MARGIN_S later than m is in the buffer.
    Once the stream has ended (`final`): when m lies within one kept-frame interval (`kept_gap`, FrameBuffer.kept_gap) after
    the newest kept frame, plus DET_STAMP_SLACK_S. The newest kept frame stands for the media up to the next frame that never
    came, as the offline scorer's `frame_at` clamps a tick past the last frame to that frame (docs/CLOCK_AUDIT_T195.md:34-36).
    Arithmetic of an AVA dev clip: 120 frames at 10 fps, frame i at i / 10 s, the last at 11.9 s; Ingest keeps a frame once it
    is >= KEEP_EVERY_S = 0.25 s after the last kept one, so every third: 0.0, 0.3, ..., 11.7 (40 kept). Frames are stamped
    with the clock when Ingest reads them and the first one comes late by the file open and first decode (0.011 s in the
    traces of logs/t252/gpu/d0_control), so newest = 11.689 s. The T172 rule (m <= newest) never made 12 due; one kept
    interval gives 11.689 + 0.300 = 11.989, still 0.011 s short; with the slack 12.039 >= 12. A 121-frame clip keeps frame
    120 (12.0 s). Every frame kept (10 fps): 11.9 + 0.1 + 0.05. A 4 fps kept stream: 11.75 + 0.25 + 0.05. The next grid
    time (14 s) is never reached: the tolerance is at most one kept interval + 0.05 s, far below the 2 s step."""
    if final:
        return m <= newest + kept_gap + DET_STAMP_SLACK_S + 1e-9
    return m <= newest - DET_MARGIN_S + 1e-9


_PERSON_SUBJ = (
    r"(?:someone|anyone|somebody|anybody|people|he|she|they|P\d+|"
    r"(?:the |a |an )?(?:person|man|woman|child|kid|boy|girl|guy|lady|gentleman|"
    r"baby|toddler|teen|teenager|adult|individual|human))"
)
_TRUE_THAT = re.compile(rf"^is it true that\s+{_PERSON_SUBJ}\s+(.+)$", re.IGNORECASE)
_IS_PERSON = re.compile(rf"^(?:is|are)\s+{_PERSON_SUBJ}\s+(.+)$", re.IGNORECASE)
_LEAD_PERSON_SUBJ = re.compile(rf"^{_PERSON_SUBJ}\s+(?P<body>.+)$", re.IGNORECASE)
_NON_PERSON_SUBJ = re.compile(r"^(?:the|a|an|this|that|these|those|my|your|its|our|their|it|there)\s+", re.IGNORECASE)


def alert_attrib_call(call):
    """Alert path item 4: an alert's attribution call, marked `kind="alert"` when the confirmer's `attrib` takes that keyword (its own
    thread pool and gate rank on the server; the request to the model is the same). Any other callable is returned as it is."""
    if call is None:
        return None
    try:
        import inspect
        if "kind" not in inspect.signature(call).parameters:
            return call
    except (TypeError, ValueError):
        return call
    import functools
    return functools.partial(call, kind="alert")


def attrib_phrase(question: str) -> str:
    """T104/T346: verb phrase whose subject is a person, or "" when the subject is not a person (never the raw question)."""
    act = F.scene_action(question)
    if act:
        return f"is {act}"
    q = question.strip().rstrip("?")
    m = _IS_PERSON.match(q)
    if m:
        return f"is {m.group(1)}"
    m = _TRUE_THAT.match(q)          # T242 (C-1): "Is it true that someone drinks" -> "drinks" (the judge says "this person ...")
    return m.group(1) if m else ""


def rule_phrase(w: WatchItem) -> str:
    """T242/T346: verb phrase of a rule's person check, or "" when the rule has no person subject."""
    if w.phrase:
        p = " ".join(w.phrase.split()).rstrip(" .!?")
        m = _LEAD_PERSON_SUBJ.match(p)
        if m:
            body = m.group("body")
            return body if not _NON_PERSON_SUBJ.match(body) else ""
        if _NON_PERSON_SUBJ.match(p):
            return ""
        q = (w.scene_q or w.question or "").strip()
        if q.lower().startswith(("is ", "are ")) and not attrib_phrase(q):
            return ""
        return p
    return attrib_phrase(w.scene_q or w.question)


# T236: the decision prompt quotes the user's instruction next to 8 frames (about 1,600 tokens of the proposer's 2,560); a longer instruction
# is quoted up to this many characters (about 300 tokens) and "..." so the prompt still fits. Shorter ones are quoted unchanged.
DECISION_INSTRUCTION_CHARS = 1200


def decision_question(decide: Decide, max_chars: int = DECISION_INSTRUCTION_CHARS) -> str:
    """Fixed template: the user's own words (unchanged) and the options; the model writes no question. T236: words beyond `max_chars`
    are cut (at a space) and marked with "..."."""
    words = decide.instruction
    if len(words) > max_chars:
        words = words[:max_chars].rsplit(" ", 1)[0].rstrip() + " ..."
    return (f'The user asked: "{words}". Looking at what just happened in these frames, '
            f'which of the following is the answer?')


@dataclass
class Interpretation:
    """An instruction as read by `WatchLoop.interpret`: the text, the text the planner saw, the person scope, the plan (its rules
    decorated with the time conditions, tier and zone) and the time reading; `zoned`: a drawn-zone rule (no planner call)."""
    text: str
    ptext: str
    scope: str
    plan: Plan
    tm: TM.Temporal
    zoned: bool = False


def describe_interpretation(ip: Interpretation) -> dict:
    """The preview answer of an interpretation: {mode, rules: [{label, question, scope, tier, level, conditions, zone}], notes,
    time_notes}. For a remove plan the rules are the ones named for removal."""
    rules = [{"label": w.label, "question": w.question, "scope": w.scope, "tier": w.tier or SENS.DEFAULT_TIER, "level": w.alert_level(),
              "conditions": w.conditions(), "zone": w.zone} for w in ip.plan.watch]
    return {"mode": ip.plan.mode, "rules": rules, "notes": list(ip.plan.notes), "time_notes": list(ip.tm.notes)}


class RealClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, s: float) -> None:
        time.sleep(max(0.0, s))


@dataclass
class WatchCfg:
    window_s: float = A.WINDOW_S
    step_s: float = A.STEP_S
    first_end_s: float = A.FIRST_END_S
    n_frames: int = A.N_FRAMES
    need_yes: int = A.RULES["R2"]
    sentence_est_s: float = 1.5      # until a sentence has been timed
    poll_s: float = 0.05
    phrase_max_chars: int = 120      # T215 (B-A20): longest action phrase of a new rule (the confirm engine is sized for the selftest phrases + 64 tokens)
    stale_s: float | None = None     # T173: a window is skipped when the newest frame is older than this (None = never)


class FrameBuffer:
    """Recent JPEG frames by time; `pick` returns the frame nearest each wanted time.

    T238: two views of one stream. The KEPT frames (`add(t, jpeg)`, or `keep=True`) are the ones the 4 fps rule of `Ingest` stores: every
    method below except `newest_frame` and `since_all` reads only them, so the windows, the pusher's ring frames, the clips and the stale
    checks are what they were. `add(t, jpeg, keep=False)` stores a frame between two kept ones (the camera's own rate, up to 16 fps): the
    tracker (`newest_frame`) and the SAM ring (`since_all`, through the pusher) read those as well."""

    def __init__(self, keep_s: float = 12.0) -> None:
        self.keep_s = keep_s
        self._t: list[float] = []
        self._j: list[bytes] = []
        self._at: list[float] = []      # T238: every frame (kept or not), with its flag
        self._aj: list[bytes] = []
        self._ak: list[bool] = []
        self._lock = threading.Lock()
        self.first_t: float | None = None      # T85: time of the first frame ever stored (video frame index = (t - first_t) * fps)

    def add(self, t: float, jpeg: bytes, keep: bool = True) -> None:
        with self._lock:
            if keep:
                if self.first_t is None:
                    self.first_t = t
                self._t.append(t)
                self._j.append(jpeg)
                k = bisect.bisect_left(self._t, t - self.keep_s)
                if k:
                    del self._t[:k], self._j[:k]
            self._at.append(t)
            self._aj.append(jpeg)
            self._ak.append(bool(keep))
            k = bisect.bisect_left(self._at, t - self.keep_s)
            if k:
                del self._at[:k], self._aj[:k], self._ak[:k]

    def clear(self) -> None:
        """T214: forget every frame (the camera changed)."""
        with self._lock:
            self._t.clear()
            self._j.clear()
            self._at.clear()
            self._aj.clear()
            self._ak.clear()
            self.first_t = None

    def newest_frame(self) -> tuple[float, bytes] | None:
        """T238: (time, jpeg) of the newest frame of either kind (the tracker steps on it), under one lock."""
        with self._lock:
            return (self._at[-1], self._aj[-1]) if self._at else None

    def since_all(self, t: float) -> list[tuple[float, bytes, bool]]:
        """T238: (time, jpeg, kept) of every frame newer than `t`, kept or not (the pusher: SAM reads them all, the windows the kept ones)."""
        with self._lock:
            i = bisect.bisect_right(self._at, t)
            return list(zip(self._at[i:], self._aj[i:], self._ak[i:], strict=True))

    def kept_gap(self) -> float:
        """T290: median seconds between consecutive kept frames (0.0 with fewer than two); deterministic mode's end-of-stream rule."""
        with self._lock:
            gaps = sorted(b - a for a, b in itertools.pairwise(self._t))
        return gaps[len(gaps) // 2] if gaps else 0.0

    def latest(self) -> bytes | None:
        with self._lock:
            return self._j[-1] if self._j else None

    def last_time(self) -> float | None:
        with self._lock:
            return self._t[-1] if self._t else None

    def newest(self) -> tuple[float, bytes] | None:
        """T215 (B-A18): (time, jpeg) of the newest frame, read under ONE lock (`latest` and `last_time` apart can belong to two frames)."""
        with self._lock:
            return (self._t[-1], self._j[-1]) if self._t else None

    def since(self, t: float) -> list[tuple[float, bytes]]:
        """(time, jpeg) of every stored frame newer than `t` (T72: what the pusher has not sent yet)."""
        with self._lock:
            i = bisect.bisect_right(self._t, t)
            return list(zip(self._t[i:], self._j[i:], strict=True))

    def pick(self, times: list[float]) -> list[bytes]:
        return [j for _, j in self.pick_timed(times)]

    def pick_timed(self, times: list[float]) -> list[tuple[float, bytes]]:
        """T319: (capture time, jpeg) of the kept frame nearest each wanted time, under one lock (the rule of `pick`). The capture time
        is the one the tracker and SAM boxes of that frame carry; the wanted time can be up to `stale_s` or more away from it."""
        from secondlook.watch.confirm import nearest_pick  # one rule for the client and the server ring (T72)
        with self._lock:
            if not self._t:
                return []
            return [(self._t[i], self._j[i]) for i in nearest_pick(self._t, range(len(self._t)), times)]


def _own_pick_timed(buf) -> bool:
    """T319: True when `buf.pick_timed` is at least as specific as `buf.pick` (set on the instance, or defined by the same or a more
    derived class); False when `pick` is overridden below the `pick_timed` it would otherwise bypass, or there is no `pick_timed`."""
    own = vars(buf) if hasattr(buf, "__dict__") else {}
    if "pick_timed" in own:
        return True
    if "pick" in own:
        return False
    for cls in type(buf).__mro__:
        if "pick_timed" in cls.__dict__:
            return True
        if "pick" in cls.__dict__:
            return False
    return False


def pick_timed(buf, times: list[float]) -> list[tuple[float, bytes]]:
    """T319: `buf.pick_timed(times)`; a buffer whose own `pick` overrides it (a stand-in with `pick` only, or a FrameBuffer subclass
    that overrides `pick`) gives the frames of that `pick`, at the wanted times."""
    if _own_pick_timed(buf):
        return buf.pick_timed(times)
    return list(zip(times, buf.pick(times), strict=False))


def _frame_size(tracks, t_box: float | None, jpeg: bytes | None) -> list | None:
    """T319: [w, h] of the tracker's frame at time `t_box` (`tracks.recent_frames()`, the frame those boxes came from), else of the
    decoded `jpeg`, else None."""
    if t_box is not None:
        frames = getattr(tracks, "recent_frames", None)
        for tt, fr in (frames() if frames is not None else ()):
            if tt == t_box and getattr(fr, "shape", None) is not None and len(fr.shape) >= 2:
                return [int(fr.shape[1]), int(fr.shape[0])]
    if jpeg:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return [int(img.shape[1]), int(img.shape[0])]
    return None


MAX_SENTENCE_WINDOWS = 8      # T81: frames of this many alert windows are kept for the sentence
HIST_KEEP = 16                # T215: score entries kept per rule under the "while" policy
STATS_KEEP = 2000            # T215: timing samples kept per list
CAPTION_DUE_S = 0.5           # T215 (B-A3): no caption starts when a window or a person check is due within this many seconds



_RELEASE_LOCK = threading.Lock()      # T222: the background releases of old camera sessions run one at a time


def _release_in_background(fn) -> threading.Thread:
    """T222: runs `fn` (a session release: it frees GPU memory, which took 440 ms on the event loop in M147) in a daemon thread, one release at
    a time. An error is printed, never raised. -> the thread (tests join it)."""
    def run() -> None:
        with _RELEASE_LOCK:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - a failed release must not stop anything else
                print(f"live: session release: {type(e).__name__}: {e}", flush=True)

    t = threading.Thread(target=run, name="session-release", daemon=True)
    t.start()
    return t



# a removal said about a zone rule (the planner removes it): the sentence starts with a removal verb, or says "no longer" / "stop
# alerting|telling|watching|notifying"; a rule that only mentions "ignore the cat" or "don't wake me unless ..." is still a zone rule
ZONE_REMOVAL = re.compile(r"^\s*(?:please\s+)?(?:stop|remove|drop|delete|cancel|clear|forget|ignore|don'?t|do\s+not)\b|\bno\s+longer\b|"
                          r"\bstop\s+(?:alerting|telling|watching|notifying|warning)\b", re.IGNORECASE)

class WatchLoop:
    def __init__(self, backend, clock, buffer, emit: Callable[[dict], None], cfg: WatchCfg | None = None,
                 tracks=None, confirm=None, on_error: str = "open", pump_confirms: bool = False,
                 confirm_scope: str = "direction", policy: str = "once", focus=None,
                 attrib: str = "outline", attrib_thr: float = 0.5, attrib_on_error: str = "hold",
                 person_check: str = "alert", person_check_s: float = 2.0, rearm_s: float = 4.0,
                 person_shadow: bool = False, deterministic: bool | None = None, pc_smooth: int | None = None,
                 event_gap_s: float | None = None, held: H.Held | None = None, rearm_mode: str = "below",
                 min_alert_gap_s: float = 0.0) -> None:
        # T252: the held audit-C switches (C-2, C-6, C-9, C-14, C-15, C-44), all off by default; None = from the environment
        self.held = H.from_env() if held is None else held
        # T301: who did it, from the proposer's own box on fired alerts (label on, gate off by default; LV_GROUND* in ground.py)
        self.ground_cfg = G.from_env()
        self.ground_stats = {"calls": 0, G.OK: 0, G.EMPTY: 0, G.MALFORMED: 0, G.ERROR: 0, "named": 0, "vetoed": 0}
        self.ground_secs: deque[float] = deque(maxlen=STATS_KEEP)
        # T262: how a person rule re-arms. "below" (default, = `events.REARM_LIVE`): after p stayed below attrib_thr for the gap;
        # "after_alert" (opt-in arm, = `events.REARM_AFTER_ALERT_GROW` with the 6 s gap): always armed, only `min_alert_gap_s` and
        # the event layer (`event_gap_s`) limit it (T224 / M122's form): a fire inside an open event grows it (T343). Without an
        # event gap every check at or above the threshold alerts. `min_alert_gap_s` > 0: at least this many seconds between two
        # alerts of one label (0 = no limit). T343 (F05 C1): neither after_alert form passed Decision 53 (tickets/T343.md).
        if rearm_mode not in REARM_MODES:
            raise ValueError(f"rearm_mode is one of {REARM_MODES}")
        if min_alert_gap_s < 0:
            raise ValueError("min_alert_gap_s is >= 0")
        self.rearm_mode, self.min_alert_gap_s = rearm_mode, float(min_alert_gap_s)
        self._last_alert: dict[str, float] = {}   # T252 (C-6): rule label -> time of its last alert
        if person_check not in ("alert", "periodic"):
            raise ValueError("person_check is alert or periodic")
        # T175: K >= 1 instants per periodic check, the mean of their p_yes decides (1 = off, the default); None = from SMOOTH_ENV
        self.pc_smooth = int(os.environ.get(SMOOTH_ENV) or 1) if pc_smooth is None else int(pc_smooth)
        if self.pc_smooth < 1:
            raise ValueError("pc_smooth is at least 1")
        if attrib not in ATTRIB_MODES:
            raise ValueError(f"attrib is one of {ATTRIB_MODES}")
        if attrib_on_error not in ("hold", "open"):
            raise ValueError("attrib_on_error is hold or open")
        self.attrib_on_error = attrib_on_error    # T108: on an attribution failure `hold` vetoes the alert, `open` sends it unattributed
        self.attrib = attrib                      # T97: how a scoped question learns which person it is about
        self.attrib_thr = attrib_thr              # T104: p_yes BAC-4B needs for a person
        self.attrib_stats = {"calls": 0, "passed": 0, "vetoed": 0, "fallbacks": 0}
        self._attrib_off = False
        self.person_check = person_check          # T109: periodic = BAC-4B decides person rules on a fixed cadence
        self.person_check_s, self.rearm_s = person_check_s, rearm_s
        # T176: one ongoing event per rule label ("<rule> (<person>)" for a person rule): its alert is emitted once; while the action
        # is seen again within `event_gap_s` seconds of the last sighting the event only grows (`event_update`). None = `rearm_s`
        # (the batch runs); the live server sets EVENT_GAP_S.
        self.event_gap_s = event_gap_s
        self.calibrator: SENS.Calibrator | None = None     # per-rule thresholds from alert ratings (set by the live server)
        self.suppressor = None                             # item 2: suppress.Suppressor (false-alarm memory), set by the live server
        self.tz_offset_min: int | None = None              # the dashboard's getTimezoneOffset(); rule hours are local time
        self.camera_id = ""                                # part of the stable rule id (plan.rule_id)
        self.phase_s = 0.0      # docs/MULTICAM_DESIGN.md step 9: this camera's windows start this much later on the grid (build.stagger_cameras)
        # step 9: the clock time (monotonic) every camera's grid counts from; None (one camera): the grid starts at the first frame
        self.phase_epoch: float | None = None
        self.zone_store: ZN.ZoneStore | None = None        # item 9: the drawn zones (set by the live server); None = no zone rules
        self.zone_key = ""                                 # item 9: the camera key of the zones (one camera for now)
        self.named: Callable[[str], list[dict]] | None = None      # item 11: face.FaceMemory.named_in (set by the live server)
        self._zone_watch = ZN.ZoneWatch()
        self._zone_rules: dict[str, ZN.ZoneRule] = {}
        self._absence: dict[str, TM.AbsenceClock] = {}     # absence rules with a time: label -> when the subject was last seen
        self._still: dict[str, TM.StillClock] = {}         # motion absence rules: label -> the boxes of the present people, still since
        self._still_who: dict[str, str] = {}               # motion absence rules: label -> the person still longest at the last window
        self._seen_scopes: set[str] = set()                # people seen active at least once (a scoped absence waits for the first)
        self._events: dict[str, dict] = {}        # label -> {"t_start", "t_end", "count"} (loop or media seconds, one base per run)
        self.person_shadow = person_shadow        # T111: False = periodic person rules are not scored by Qwen / confirmed by V-JEPA-LM
        self.pc_stats = {"checks": 0, "skipped": 0, "alerts": 0, "errors": 0, "short": 0, "unknown": 0, "unmoved_end": 0}
        self._pc_next: float | None = None
        self._pc_state: dict[str, dict] = {}      # rule label -> {"armed", "below_t"}
        self._pc_inflight: dict[tuple, object] = {}   # (person, phrase) -> future of the request still out
        self._pc_last_end: dict[tuple, float] = {}    # (person, phrase) -> last window end checked
        self._pc_pool = None
        # T172: deterministic = the periodic person checks sit on a media-time grid (k * person_check_s seconds after the first
        # frame), each asks for exactly that time once the frames are in, none is skipped, and the alert time is media time.
        self.deterministic = os.environ.get(DET_ENV) == "1" if deterministic is None else deterministic
        self._det_k: int | None = None            # next grid index (set when the first person rule is known)
        self._det_first: dict[str, int] = {}      # rule label -> grid index of its first check
        self._det_final = threading.Event()       # the run is over: check what is due, then stop
        self._det_sub: list[float] = []           # clock time of pending/recent submitted instructions (in order)
        self._det_done = 0                        # instructions applied (or rejected) so far
        self._det_base = 0                        # T348 (F22.1d): count of applied entries trimmed from _det_sub
        self._det_lock = threading.Lock()
        self.be, self.clock, self.buf, self.emit = backend, clock, buffer, emit
        self.confirm = confirm                    # T67: optional ConfirmService; None = behaviour as before
        if confirm is not None and hasattr(confirm, "is_live"):
            confirm.is_live = self._token_live   # T82: the worker skips jobs the loop has superseded
        if on_error not in ("open", "hold"):
            raise ValueError("on_error must be 'open' or 'hold'")
        self.on_error = on_error                  # a failed confirm: emit the alert anyway (open) or hold it (hold)
        self.pump_confirms = pump_confirms        # T75: a thread emits answers while Qwen is busy (live runs only)
        if confirm_scope not in ("all", "direction") or policy not in ("while", "once"):
            raise ValueError("confirm_scope is 'all' or 'direction'; policy is 'while' or 'once'")
        self.scope = confirm_scope                # T76: all = every alert is held; direction = only items with an opposite
        self.policy = policy                      # T76: while = a vetoed item stays armed and is asked again; once = as before
        self._disarmed: set[str] = set()          # policy "while": items that emitted and wait for REARM_NO no windows
        self._disarm_end: dict[str, float] = {}   # T343 (F05 C13): label -> end of the window whose alert disarmed it
        self.scope_stats = {k: {"held": 0, "confirmed": 0, "vetoed": 0} for k in ("direction", "single")}
        self.veto_reasons: dict[str, int] = {}
        self.sentence_mode = "after"              # T81: "off" = no sentence at all
        self._wins: dict = {}                     # window end -> alert window (frames for the sentence), last few
        self._sentence_q: list = []
        # T215 (B-A17): the newest samples only (a process runs for hours)
        self.warm_delays: deque[float] = deque(maxlen=STATS_KEEP)   # emit delays of the alerts that waited for the cloud warm-up
        self.emit_delays: deque[float] = deque(maxlen=STATS_KEEP)   # T81: window end to alert emit, seconds, one per alert
        self.delays: deque[float] = deque(maxlen=STATS_KEEP)        # alert-to-answer seconds, one per answered confirm
        self._attrib_pre_pool = None              # T215 (B-A4): the BAC requests sent together with a confirm
        self._removed: set[str] = set()           # T215 (B-A12): labels of rules taken off the watch list (their late check results are dropped)
        self._sched: float | None = None         # T215: loop second the next window ends (set by `_run`)
        self._plock = threading.RLock()          # pending / stats / emit of confirm results
        # alert path item 2: the ordered alert finisher. `poll_confirms` keeps the pop / supersede bookkeeping in the calling thread and
        # hands the post-confirm chain (`_finish`: attribution, grounding, the suppression check, the emit) to ONE thread, in arrival
        # order. `_fin_labels` counts the queued finishes per rule label: the window thread waits for a label's finishes before it
        # reads that label's gate (`_candidate`), so the disarm an alert sets is seen exactly as when the finish ran inline.
        self.finisher_on = os.environ.get(FINISHER_ENV, "1") != "0"
        self._fin_q: queue.Queue | None = None
        self._fin_thread: threading.Thread | None = None
        self._fin_cv = threading.Condition()
        self._fin_labels: dict[str, int] = {}
        self._fin_n = 0
        self.finisher_errors = 0
        self.pending: dict = {}                   # token -> pending confirm; _latest: pair key -> newest token
        self._latest: dict = {}
        self._seq = 0
        self._session_epoch = 0
        # speculative confirm (LV_SPEC_CONFIRM): `_spec` token -> the window's speculative job until `_hold` adopts it or it is dropped;
        # `_last_p` the newest proposer p_yes per rule label; `spec_stats` the only counters a dropped job touches (spec_wasted)
        self.spec_on = os.environ.get(SPEC_ENV, "").strip() == "1"
        self.spec_p = float(os.environ.get(SPEC_P_ENV) or SPEC_P_DEFAULT)
        self._spec: dict[int, dict] = {}
        self._spec_ready: list = []
        self._last_p: dict[str, float] = {}
        self.spec_stats = {"spec_sent": 0, "spec_used": 0, "spec_wasted": 0}
        self.confirm_stats = {"held": 0, "sent": 0, "confirmed": 0, "vetoed": 0, "superseded": 0, "errors": 0, "abandoned": 0}
        self.drop_stats = {"removed_rule": 0, "stale_session": 0, "unmoved_end": 0}
        self.person_counts: dict[str, dict] = {}      # T93: scope -> {"questions", "alerts"}
        self.focus = focus                        # T77: optional focus.SessionPeople (needs tracks)
        # follow rules: label -> {"text", "since"} for each person the user asked to follow (words or a tap). A follow is a standing
        # instruction bound to the person's label (the stable labels' identity), not to a tracker id: it is selected again after a
        # tracker id switch or a loss (`_reselect`), its status is in the state ("following" / "lost" / "waiting"), until Stop
        self.following: dict[str, dict] = {}
        self.memory = None                        # T92: optional reid.MemoryService (its own thread; the loop never calls it)
        self.labels = None                        # T242 (C-5): optional people labels (live_server.PersonLabels): reset on a camera switch
        self.record_p = False                    # T79: windows records carry p_yes per question (scripts/focus_ab.py)
        # T299: per-rule content-free prior of the scene read; alpha 0 (the default) = no prior pass, the raw read. `prior_record` (the
        # bench) computes d0 for every null type without using it. With `record_p` the windows also carry d, t_gate and t_hold, and
        # `gate_log` holds the confirm outcome of every held scene alert (scripts/replay_prior_t299.py reads them).
        self.prior = prior_cfg()
        self.prior_record = False
        self.priors = PriorCache()
        self.gate_log: list[dict] = []
        # T303: the checks before a scene alert leaves (LV_SECOND: off by default; shadow = computed and logged in the window record, the
        # alert unchanged; on = the arm LV_SECOND_ARM gates it). `_second_failed`: scene rules with a failed check so far (shadow: their
        # disarmed yes windows are checked too, the windows an arm would still be armed at; see `_second_extra`)
        self.second = second_cfg()
        self.lookalikes = LookalikeCache()
        self._second_failed: set[str] = set()
        self.second_secs: deque[float] = deque(maxlen=STATS_KEEP)    # seconds of the checks of one would-fire alert
        self.focus_dump: str | None = None       # T77: directory for the marked-frame contact sheets
        self.tracks = tracks                      # T61: optional TrackRunner; only read, never waited for
        self.cfg = cfg or WatchCfg()
        # Latency study L2 (LV_TRIGGER_TICK, off by default): a TriggerDetector set by the build; a sudden change of a person runs a
        # window at once (see `_trigger_due` and the trigger module's docstring for what such a window counts as)
        self.trigger: TK.TriggerDetector | None = None
        self.trigger_min_gap_s = TK.MIN_GAP_S
        self.schedule: TK.Schedule | None = None   # L2 (LV_STEP_S, auto): None = the grid of cfg.step_s
        self.trigger_stats = {"ticks": 0}
        self._trig_t: float | None = None         # frame time of the newest tracker result the detector has seen
        self._trig_pending: list | None = None     # reasons seen inside the minimum gap: they run the window once the gap has passed
        self._last_tick_at: float | None = None   # loop second the last window started
        self._tick_trigger: list | None = None     # the reasons of the window being run (None: a grid window)
        self._tick: dict = {}                      # latency study L1: the stage times of the window being run (loop seconds)
        # frame time -> {"recv", "capture_ms", "seq"} (PushSource.frame_info): receive time and the camera's own capture time
        self.frame_info: Callable[[float], dict | None] | None = None
        # alert path item 7: `inline_thumb(jpeg) -> data URL or None` (the live server sets latency.thumb_data_url); the picture of a
        # window with alerts is made right after its confirm is submitted and kept in `thumbs` by `frame_newest_capture`, so the
        # emit (under `_plock`) only looks it up
        self.inline_thumb: Callable[[bytes], str | None] | None = None
        self.pipeline = PIPELINE                   # alert path item 8: see PIPELINE
        self._ground_pool = None                   # alert path item 8: the grounding requests sent with a confirm
        self.thumbs: dict[float, str | None] = {}
        self.add_rules = False                    # T173: True = a new instruction adds a rule unless the user says replace (live server)
        self.survive_errors = False               # T219: True = an exception in one window is reported (`window_error`) and the loop goes on (live server)
        self.items: list[WatchItem] = []
        self.decide: Decide | None = None
        self.hist: dict[str, list] = {}           # label -> [(end, yes, no)]
        self.windows: list[dict] = []             # T214: trimmed to the newest `max_windows` when that is set (the live server sets it)
        self.max_windows: int | None = None
        self.n_windows = 0                        # windows run so far (`windows` may hold fewer)
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.t0 = clock.now()
        self.sentence_est = self.cfg.sentence_est_s
        self.plan_secs: list[float] = []          # the newest 50 (T215)
        self.starts: deque[float] = deque(maxlen=STATS_KEEP)

    # ------------------------------------------------------------------ instructions
    def submit(self, text: str) -> None:
        text = text.strip()
        if text:
            now = self.clock.now()
            with self._det_lock:
                trim = self._det_done - self._det_base
                if trim > 0:
                    del self._det_sub[:trim]
                    self._det_base += trim
                self._det_sub.append(now)
            self.q.put((text, now))

    def _rel(self) -> float:
        return self.clock.now() - self.t0

    def _apply_pending(self) -> bool:
        did = False
        while True:
            try:
                text, arrived = self.q.get_nowait()
            except queue.Empty:
                return did
            did = True
            try:
                self._instruct(text, arrived)
            finally:
                with self._det_lock:
                    self._det_done += 1
                    trim = self._det_done - self._det_base
                    if trim > 0:
                        del self._det_sub[:trim]
                        self._det_base += trim

    def _read_time(self, text: str) -> TM.Temporal:
        """The time condition of `text`: one constrained call of the planner model (TM.TIME_SCHEMA) merged with the code's reading of the
        clear forms (TM.merge_time). A backend without `ask` (tests) or a failed call: the code's reading."""
        code = TM.parse_temporal(text)
        ask = getattr(self.be, "ask", None)
        if not callable(ask) or not TM.needs_time_read(text):      # no length of time in the words: nothing for the model to read
            return code
        try:
            model = json.loads(ask(TM.TIME_SYSTEM, text, TM.TIME_SCHEMA, "time"))
        except Exception as e:  # noqa: BLE001 - the code's reading
            print(f"[watch] time read failed ({type(e).__name__}); the code's reading is used", flush=True)
            return code
        return TM.merge_time(text, code, model)

    def interpret(self, text: str, preview: bool = False, tz_offset_min: int | None = None, box: dict | None = None) -> Interpretation:
        """The reading of an instruction without applying it (UI redesign section 8): names to live labels, a drawn-zone rule (no
        planner call), the person scope, the time clauses and sensitivity cue (read by code), then the planner (`be.plan`) and the
        scoped labels. Raises PlanError (readable), EngineUnavailable or the planner's own failure. `preview`: a person named by label
        need not be selected yet (the apply path selects them first). `box["scope"]` holds the scope read so far (the apply path's
        error handling releases a person it selected for this instruction)."""
        box = {} if box is None else box
        box["scope"] = scope = F.EVERYONE
        ptext = text
        named = getattr(self, "named", None)
        if named is not None:      # item 11: "watch Mom for falls" -> the live label of Mom
            ptext = name_scope(ptext, named(ptext))
        zoned = self._zone_item(ptext)      # item 9: a zone rule is a tracker rule: no planner call
        if zoned is not None:
            w_zone, tm = zoned
            box["scope"] = scope = w_zone.scope
            cue = SENS.suggest_tier(ptext) if (SENS.STRICT_CUE.search(ptext) or SENS.LOOSE_CUE.search(ptext)) else ""
            plan = Plan("add", [w_zone], steps=["zone rule: planned by code"])
            self._decorate(plan, tm, cue, text, tz_offset_min)
            w_zone.absent_s, w_zone.absent_kind = 0.0, ""
        else:
            if self.focus is not None:
                if len(F.named_people(ptext)) > 1:      # T242 (C-16): "watch P1 and P2 ..." kept only P1
                    raise PlanError(F.ONE_PERSON)
                try:
                    scope, ptext = F.split_scope(ptext, self.focus.selected)
                except F.FocusError as e:
                    raise PlanError(str(e)) from e
                box["scope"] = scope
                if scope != F.EVERYONE and scope not in self.focus.bound and not preview:
                    raise PlanError(f"{scope} is not selected; click or drag a person on the page first")
            with self.lock:
                current = [w.label for w in self.items]
            tm = self._read_time(ptext)                # the time condition: the planner model reads it (any wording), code checks it
            cue = SENS.suggest_tier(ptext) if (SENS.STRICT_CUE.search(ptext) or SENS.LOOSE_CUE.search(ptext)) else ""
            plan = self.be.plan(SENS.strip_cues(tm.text) or ptext, current)       # outside the lock: the model path takes seconds
            self._decorate(plan, tm, cue, text, tz_offset_min)
            if scope != F.EVERYONE:
                self._scope_plan(plan, scope)
            self._needs_tracker(plan)
        return Interpretation(text, ptext, scope, plan, tm, zoned is not None)

    def _resolve(self, ip: Interpretation) -> tuple[list[WatchItem], Decide | None]:
        """The watch list and decision `ip` leads to from the rules as they are now (needs `self.lock`; the rules are not changed). A
        rule said again keeps its chosen level and snooze, and its tier unless the new words carry a sensitivity cue. Raises PlanError when the plan does not fit."""
        if self.add_rules and not ip.zoned:
            add_by_default(ip.plan, ip.ptext, self.items, ip.scope)
        items, decide = apply_plan(ip.plan, self.items, self.decide, ip.scope)
        old = {w.label: w for w in self.items}
        cue = bool(SENS.STRICT_CUE.search(ip.text) or SENS.LOOSE_CUE.search(ip.text))
        for w in items:
            o = old.get(w.label)
            if o is not None and o is not w and o.question == w.question:
                w.level = w.level or o.level
                w.paused_until = w.paused_until or o.paused_until
                if not cue and o.tier:
                    w.tier = o.tier          # a tier chosen in the menu stays unless the new words carry a sensitivity cue
        for w in items:     # T215 (B-A20): a phrase longer than the confirm engine was sized for would fail every grouped job
            o = old.get(w.label)
            if (o is None or o.question != w.question) and len(rule_phrase(w)) > self.cfg.phrase_max_chars:
                raise PlanError(f"the rule {w.label!r} is too long ({len(rule_phrase(w))} characters; "
                                f"at most {self.cfg.phrase_max_chars}): say it shorter")
        return items, decide

    def preview(self, text: str, tz_offset_min: int | None = None) -> dict:
        """POST /api/instruct/preview: what `text` would do, without applying it -> {mode, rules: [{label, question, scope, tier,
        level, conditions, zone}], notes, time_notes}. Raises as `interpret` and `_resolve` do."""
        ip = self.interpret(text.strip(), preview=True, tz_offset_min=tz_offset_min)
        with self.lock:
            self._resolve(ip)
        return describe_interpretation(ip)

    def _instruct(self, text: str, arrived: float) -> None:
        """An instruction applied: the preview's reading (`interpret`, `_resolve`), then the commit."""
        t_plan = self.clock.now()
        box: dict = {"scope": F.EVERYONE}
        try:
            ip = self.interpret(text, box=box)
            plan, tm, scope = ip.plan, ip.tm, ip.scope
            with self.lock:     # T242 (C-13): applied to the rules as they are NOW (a Remove during the planning stays removed)
                items, decide = self._resolve(ip)
                before = list(self.items)
                had = self._commit(items, decide, arrived)
        except PlanError as e:
            scope = box["scope"]
            self.plan_secs.append(self.clock.now() - t_plan)
            say = {"say": str(e)} if str(e) in (NOT_INSTRUCTION, F.ONE_PERSON) else {}
            self.emit({"type": "plan_error", "t": self._rel(), "text": text, "error": str(e), **say, "steps": e.notes})
            auto = getattr(self, "_auto_selected", None)
            if auto and scope != F.EVERYONE and scope in auto:
                auto.discard(scope)
                if self.focus is not None and not any(w.scope == scope for w in self.items):
                    remove = getattr(self.focus, "remove", None)
                    if remove is not None and scope in self.focus.bound:
                        with contextlib.suppress(F.FocusError):
                            remove(scope)
                            self.emit({"type": "person_released", "t": self._rel(), "person": scope, "reason": "plan_error"})
            return
        except EngineUnavailable as e:      # T236: "the proposer engine is restarting; try again in a moment"
            self.plan_secs.append(self.clock.now() - t_plan)
            self.emit({"type": "plan_error", "t": self._rel(), "text": text, "error": str(e)})
            return
        except Exception as e:  # noqa: BLE001 - a model failure must not kill the loop
            self.plan_secs.append(self.clock.now() - t_plan)
            self.emit({"type": "plan_error", "t": self._rel(), "text": text,
                       "error": f"plan call failed: {type(e).__name__}: {e}"})
            return
        now = self.clock.now()
        self.plan_secs.append(now - t_plan)
        del self.plan_secs[:-50]
        self.emit({"type": "instruction", "t": self._rel(), "text": text, "mode": plan.mode,
                   "conditions": {w.label: w.conditions() for w in items}, "time_notes": tm.notes,
                   "plan": plan.to_dict(), **({} if scope == F.EVERYONE else {"scope": scope}), "labels": [w.label for w in items],
                   "questions": {w.label: w.question for w in items},
                   "decide": None if decide is None else {"when": list(decide.when), "options": decide.options,
                                                          "instruction": decide.instruction},
                   "repairs": plan.notes, "plan_s": now - t_plan, "delay_s": now - arrived})
        if plan.mode == "remove" and had is not None and decide is None:
            self.emit({"type": "decision_dropped", "t": self._rel(), "reason":
                       f"every label of the decision {had.when} was removed from the watch list"})
        auto = getattr(self, "_auto_selected", None)
        if auto and scope != F.EVERYONE:
            auto.discard(scope)
        self._release_unwatched(before, items)
        latest = getattr(self.buf, "latest", lambda: None)() if self._prior_nulls() else None
        if latest is not None:          # T299: the prior of each new scene rule at plan time (no frame yet: at its first window)
            self._ensure_priors([it for it in items if not is_zone_rule(it)], [latest] * self.cfg.n_frames)
        if self.second.mode != "off":   # T303: the look-alikes and kind of each new scene rule, one planner call per rule key
            for it in items:
                if it.scope == F.EVERYONE and not is_zone_rule(it):
                    self._lookalikes(it)

    def _zone_item(self, text: str) -> tuple[WatchItem, TM.Temporal] | None:
        """Item 9: the zone rule of an instruction that names a drawn zone ("tell me when someone enters the door zone"), with its time
        conditions; None when the text names no zone (or names an "area" that is not a drawn zone: the planner reads it then).
        Raises PlanError for an unknown "... zone" or more than one person."""
        store = getattr(self, "zone_store", None)
        if store is None:
            return None
        if ZONE_REMOVAL.search(text or ""):      # "stop alerting when someone enters the door zone": a removal, for the planner
            return None
        tm = TM.parse_temporal(text)
        got = ZN.parse_zone_rule(tm.text) or ZN.parse_zone_rule(text)
        if got is None:
            return None
        kind, name = got
        known = {z.name for z in store.get(getattr(self, "zone_key", "")) if z.kind == "zone"}
        if name not in known:
            if not re.search(re.escape(name) + r"\s+zone\b", text, re.IGNORECASE):
                return None
            raise PlanError(f"no zone named {name!r}; draw it first")
        people = F.named_people(text)
        if len(people) > 1:
            raise PlanError(F.ONE_PERSON)
        scope = F.EVERYONE
        if people:
            scope = people[0]
            if scope == "selected":
                scope = getattr(self.focus, "selected", None) or ""
                if not scope:
                    raise PlanError("no person is selected; name the person (P1) or click one first")
        who = "someone" if scope == F.EVERYONE else scope
        question = {"enter": f"Does {who} enter the {name} zone?", "exit": f"Does {who} leave the {name} zone?",
                    "inside": f"Is {who} in the {name} zone?"}[kind]
        label = f"{ZONE_VERB[kind]} the {name} zone" + ("" if scope == F.EVERYONE else f" ({scope})")
        return WatchItem(label=label, question=question, scope=scope, zone=name, zone_kind=kind), tm

    def _commit(self, items: list[WatchItem], decide: Decide | None, arrived: float) -> Decide | None:
        """The new watch list takes effect (needs `self.lock`). -> the decision before it."""
        keep = {w.label: w.question for w in items}
        old = {w.label: w.question for w in self.items}
        self.hist = {k: v for k, v in self.hist.items() if k in keep and old.get(k) == keep[k]}
        self._drop_rule_state([k for k in old if k not in keep or old[k] != keep[k]])
        with self._plock:
            self._disarmed &= set(self.hist)
            self._disarm_end = {k: v for k, v in self._disarm_end.items() if k in self._disarmed}
        self._second_failed &= set(self.hist)
        had = self.decide
        new_labels = {w.label for w in items}
        self._removed = (self._removed | {w.label for w in self.items}) - new_labels      # T215 (B-A12)
        self.items, self.decide = items, decide
        if self.deterministic:      # T172: the grid index of a new rule's first check, from its arrival in media time
            first = self.buf.first_t
            arr = 0.0 if first is None else arrived - first
            for w in items:
                self._det_first.setdefault(w.label, det_first_index(arr, self.person_check_s))
        return had

    def _release_unwatched(self, before: list[WatchItem], after: list[WatchItem]) -> None:
        """T242 (C-12): a selected person whose last rule went ("stop watching P1", Remove) is released, so the slot is free for the next
        person rule (at most F.MAX_PEOPLE are selected)."""
        remove = getattr(self.focus, "remove", None)
        if remove is None:
            return
        gone = {w.scope for w in before if w.scope != F.EVERYONE} - {w.scope for w in after} - self._followed()      # followed: kept
        for lb in sorted(gone):
            if lb in self.focus.bound:
                with contextlib.suppress(F.FocusError):
                    remove(lb)
                    self.emit({"type": "person_released", "t": self._rel(), "person": lb, "reason": "no_rules"})

    def _decorate(self, plan, tm: TM.Temporal, cue: str, text: str, tz_offset_min: int | None = None) -> None:
        """The new rules of an add/replace plan get the instruction's time conditions, its tier (an explicit cue, else from the
        rule's words) and the time zone (`tz_offset_min` of a preview, else the dashboard's). The level stays "" (from the words)."""
        if plan.mode not in ("replace", "add"):
            return
        for w in plan.watch:
            w.hold_s, w.absent_s, w.absent_kind = tm.hold_s, tm.absent_s, tm.absent_kind
            w.hours = [tuple(h) for h in tm.hours]
            if getattr(tm, "due_s", 0):      # a deadline from now: the clock starts when the rule is made
                w.due_s, w.due_at = tm.due_s, self._rel() + tm.due_s
            w.tz_offset_min = self.tz_offset_min if tz_offset_min is None else tz_offset_min
            w.tier = cue or SENS.suggest_tier(f"{w.label} {w.question} {text}")

    def _item(self, label: str) -> WatchItem | None:
        with self.lock:
            return next((w for w in self.items if w.label == label), None)

    def _need_yes(self, it: WatchItem | None) -> int:
        """The proposer yes windows of a rule: its gates' `need_yes` (the tier's, else the configured value)."""
        return self.cfg.need_yes if it is None else self._item_gates(it).need_yes

    @property
    def _sc(self) -> TK.Schedule:
        """L2: the scheduling flags (LV_STEP_S, auto). None set: the 2 s defaults (count mode; the grid steps by cfg.step_s)."""
        return self.schedule if self.schedule is not None else TK.Schedule()

    def _gate(self, h: list, disarmed: bool, need: int, after: float | None = None) -> tuple[bool, bool]:
        """Policy "while" on one history: `while_gate` (window counts) at the 2 s step, `tick.while_gate_s` (seconds, see tick.py)
        at any other step or in auto."""
        sc = self._sc
        if sc.seconds_mode:
            return TK.while_gate_s(h, disarmed, TK.yes_s(need), TK.REARM_S, after=after, smooth=sc.smooth,
                                   max_gap_s=TK.max_gap_s(sc))
        return while_gate(h, disarmed, need, A.REARM_NO, after=after)

    def _step_s(self) -> float:
        """The window step now (the schedule's, else the configured one)."""
        return max(self._sc.step_s if self.schedule is not None else self.cfg.step_s, 0.1)

    def _hist_keep(self, it: WatchItem) -> int:
        """History entries a "while" rule keeps: enough for its yes and re-arm runs (and its hold) at the configured step."""
        step = max(self._sc.step_s if self.schedule is not None else self.cfg.step_s, 0.1)
        if self._sc.seconds_mode:
            return max(HIST_KEEP, math.ceil((TK.yes_s(self._need_yes(it)) + TK.REARM_S + it.hold_s) / step) * 2 + 8)
        return max(HIST_KEEP, 2 * (self._need_yes(it) + A.REARM_NO), int(it.hold_s / max(step, 0.5)) + 8)

    def _in_hours(self, it: WatchItem, wall: float | None = None) -> bool:
        """Is the rule watched now? Not while it is snoozed (`paused_until`); rules without hours always are; hours are local time of
        the page that made the rule. A rule not watched is not scored and its run starts again."""
        wall = time.time() if wall is None else wall
        if getattr(it, "paused_until", 0.0) > wall:
            return False
        if not getattr(it, "hours", None):
            return True
        tz = it.tz_offset_min if it.tz_offset_min is not None else (self.tz_offset_min or 0)
        return TM.in_hours(it.hours, TM.local_minutes(wall, tz))

    def is_paused(self, label: str, wall: float | None = None) -> bool:
        it = self._item(label)
        return it is not None and it.paused_until > (time.time() if wall is None else wall)

    def _absence_read(self, it: WatchItem, gone: bool, end: float) -> tuple[float, float]:
        """(yes, no) of an absence rule: at once without `absent_s`; with it, yes only after the subject was last seen
        `absent_s` ago (counted from the first window the rule was read when it has not been seen yet)."""
        if it.absent_s <= 0:
            return (1.0, 0.0) if gone else (0.0, 1.0)
        clk = self._absence.setdefault(it.label, TM.AbsenceClock())
        if not gone:
            clk.seen(end)
        gap = clk.absent_for(end)
        return (1.0, 0.0) if gone and gap is not None and gap >= it.absent_s else (0.0, 1.0)

    def _motion_read(self, it: WatchItem, persons: list, end: float) -> tuple[float, float] | None:
        """(yes, no) of a motion absence rule ("P1 has not moved for 30 min"): yes when a present person (the rule's person, or anyone)
        has a tracker box that has barely moved (`TM.box_moved`) for `absent_s`; no person present is a no. None when the rule's person
        has no track (not selected)."""
        if it.scope != F.EVERYONE:
            tid = self.focus.track_id(it.scope) if self.focus is not None else None
            if tid is None:
                return None
            mine = [p["box"] for p in persons if p.get("id") == tid and p.get("box") is not None]
            boxes = {it.scope: mine[0]} if mine else {}
        else:
            names = self._person_names()
            boxes = {str(names.get(p.get("id")) or f"#{p.get('id')}"): p["box"] for p in persons if p.get("box") is not None}
        still = self._still.setdefault(it.label, TM.StillClock()).update(end, boxes)
        if not still:
            self._still_who.pop(it.label, None)
            return 0.0, 1.0
        who, secs = max(still.items(), key=lambda kv: kv[1])
        self._still_who[it.label] = who
        return (1.0, 0.0) if secs >= it.absent_s else (0.0, 1.0)

    def _drop_rule_state(self, labels) -> None:
        """The runtime state of the rules `labels` (absence and motion clocks, zone rule state, the newest proposer read, failed
        checks): a rule removed, re-said with another question, snoozed, out of its hours or moved to another camera starts afresh."""
        for lb in labels:
            self._absence.pop(lb, None)
            self._still.pop(lb, None)
            self._still_who.pop(lb, None)
            self._zone_rules.pop(lb, None)
            self._last_p.pop(lb, None)
            self._second_failed.discard(lb)

    def _needs_tracker(self, plan) -> None:
        """An absence rule is decided by the tracker (a scoped one by the selected people as well): without it the rule could only be
        answered by the proposer, with no confirm and no absence time, so it is refused. Raises PlanError."""
        if plan.mode not in ("replace", "add"):
            return
        for w in plan.watch:
            if not is_tracker_rule(w):      # (no zone rule reaches here: they are planned by code before the planner)
                continue
            if self.tracks is None:
                raise PlanError(f"the rule {w.label!r} needs the person tracker, which is off on this camera")
            if w.scope != F.EVERYONE and self.focus is None:
                raise PlanError(f"the rule {w.label!r} needs the selected people, which are off on this camera")

    def rule_id(self, it: WatchItem) -> str:
        return rule_id(it.question, it.scope, self.camera_id)      # the same key history.py stores with alerts and ratings

    def _gates(self, label: str) -> SENS.Gates:
        """The confirm gates of one rule: its tier on top of the service's min_p, with the calibrator's offset (mode `on`) or its
        would-be threshold attached (mode `shadow`)."""
        return self._item_gates(self._item(label))

    def _item_gates(self, it: WatchItem | None) -> SENS.Gates:
        base = float(getattr(self.confirm, "min_p", 0.8))
        joint = bool(getattr(self.confirm, "joint_gate", True))
        tier_name = getattr(it, "tier", "") if it is not None else ""
        if self.calibrator is not None and it is not None:
            return self.calibrator.gates(self.rule_id(it), tier_name, base, self.cfg.need_yes, joint)
        return SENS.gates_for(tier_name, base, self.cfg.need_yes, 0.0, joint)

    @staticmethod
    def _scope_plan(plan, scope: str) -> None:
        """T77: the new items of a replace/add plan belong to `scope`: the label gets " (P1)", the question names the person."""
        if plan.mode == "remove":
            for w in plan.watch:
                w.scope = scope
            return
        if plan.mode not in ("replace", "add"):
            return
        ren = {}
        for w in plan.watch:
            old, w.label, w.scope = w.label, f"{w.label} ({scope})", scope
            w.scene_q = w.question
            w.question = F.scoped_question(scope, w.question)
            ren[old] = w.label
        if plan.decide is not None:
            plan.decide.when = [ren.get(x, x) for x in plan.decide.when]

    def _count(self, scope: str, what: str) -> None:
        d = self.person_counts.setdefault(scope, {"questions": 0, "alerts": 0})
        d[what] += 1

    def _event_ongoing(self, label: str, t: float) -> bool:
        """T176: has `label` an event whose last sighting is within the gap of `t`? Always False without `event_gap_s` (batch runs)."""
        if self.event_gap_s is None:
            return False
        with self._plock:
            return event_ongoing(self._events.get(label), t, self.event_gap_s)

    def _event_seen(self, label: str, t: float, p: float | None, people=_UNSET) -> bool:
        """T176: the action of `label` is seen at `t`. An ongoing event grows (end time, count) and `event_update` is emitted -> True.
        No ongoing event -> False (the caller alerts, which opens one)."""
        hd = getattr(self, "held", H.OFF)
        with self._plock:
            if hd.c15_event_by_person:
                if people is not _UNSET:
                    keys = [H.event_key(label, people)]
                else:
                    keys = [k for k in self._events if k == label or k.startswith(label + " [")]
                keys = [k for k in keys if self._event_ongoing(k, t)]
            else:
                keys = [label] if self._event_ongoing(label, t) else []
            if not keys:
                return False
            who = self._who(label)
            if not who and people is not _UNSET and isinstance(people, (list, tuple)) and len(people) == 1:
                who = {"person": people[0]}
            for key in keys:
                ev = self._events[key]
                ev["t_end"], ev["count"] = max(ev["t_end"], t), ev["count"] + 1
                self.emit({"type": "event_update", "t": t, "label": label, **who, "t_start": ev["t_start"],
                           "t_end": ev["t_end"], "count": ev["count"], "p_yes": None if p is None else round(p, 4)})
            return True

    def _event_open(self, label: str, t: float) -> None:
        with self._plock:
            self._events[label] = {"t_start": t, "t_end": t, "count": 1}

    def _drop_events(self, label: str) -> None:
        """The events of rule `label`, also the per-person ones of T252 (C-15: "<label> [P1,P2]")."""
        with self._plock:
            self._last_alert.pop(label, None)
            for k in [k for k in list(self._events) if k == label or k.startswith(label + " [")]:
                self._events.pop(k, None)

    def person_summary(self) -> dict:
        """T93: per person (and "everyone"): rules now, questions asked, alerts emitted."""
        out = {}
        for sc in {w.scope for w in self.items} | set(self.person_counts):
            out[sc] = {"rules": sum(w.scope == sc for w in self.items), **self.person_counts.get(sc, {"questions": 0, "alerts": 0})}
        return dict(sorted(out.items()))

    def _purge_pending(self, labels: set[str]) -> None:
        """Drop pending confirms and `_latest` pointers for removed rules `labels`."""
        if not labels:
            return
        with self._plock:
            for tok in list(self.pending):
                pend = self.pending[tok]
                kept = []
                for e in pend["entries"]:
                    rem = [(lb, p) for lb, p in e["alerts"] if lb not in labels]
                    dropped = len(e["alerts"]) - len(rem)
                    if dropped:
                        self.drop_stats["removed_rule"] += dropped
                    if rem:
                        e["alerts"] = rem
                        kept.append(e)
                    elif self._latest.get(e["key"]) == tok:
                        self._latest.pop(e["key"], None)
                if kept:
                    pend["entries"] = kept
                else:
                    self.pending.pop(tok, None)

    def drop_scope(self, scope: str) -> None:
        """T93: a person was removed: their rules go (a decision that named them is dropped too)."""
        with self.lock:
            gone = {w.label for w in self.items if w.scope == scope}
            self.items = [w for w in self.items if w.scope != scope]
            self.hist = {k: v for k, v in self.hist.items() if k not in gone}
            self._drop_rule_state(gone)
            self._disarmed -= gone
            for k in gone:
                self._disarm_end.pop(k, None)
            for k in gone:
                self._drop_events(k)
            if self.decide is not None and gone & set(self.decide.when):
                self.decide = None
        self._purge_pending(gone)

    def _check_deadlines(self) -> None:
        """Deadline rules: met ones are removed; one whose time passed without the action raises a missed check (as a routine's)."""
        now = self._rel()
        with self.lock:
            due = [w for w in self.items if w.due_at and (w.due_at < 0 or now >= w.due_at)]
        for w in due:
            if w.due_at > 0:      # the time passed: missed
                who = w.scope if w.scope != F.EVERYONE else None
                self.emit({"type": "routine_missed", "routine": f"due:{w.label}", "name": f"{who + ' ' if who else ''}{w.label}",
                           "what": w.label, "person": who, "count": 0, "min_count": 1, "by": f"within {TM.fmt_s(w.due_s)}",
                           "t": now, "deadline": True})
            self.remove_rule(w.label)

    def remove_rule(self, label: str) -> bool:
        """T159: the dashboard's Remove button: drop the rule `label` directly, without asking the planner. False when
        there is no such rule. A decision that named it is dropped too (as in `drop_scope`)."""
        with self.lock:
            gone = next((w for w in self.items if w.label == label), None)
            if gone is None:
                return False
            before = list(self.items)
            self.items = [w for w in self.items if w.label != label]
            self._removed.add(label)          # T242 (C-13): a person check still out for it is dropped as well
            self.hist.pop(label, None)
            self._drop_rule_state([label])
            self._disarmed.discard(label)
            self._disarm_end.pop(label, None)
            self._pc_state.pop(label, None)
            self._drop_events(label)
            if self.decide is not None and label in self.decide.when:
                self.decide = None
        self._purge_pending({label})
        self.emit({"type": "rule_removed", "t": self._rel(), "label": label, "scope": gone.scope})
        self._release_unwatched(before, self.items)
        return True

    def set_tier(self, label: str, tier: str) -> bool:
        """The dashboard's tier menu: the sensitivity tier of the rule `label` (one of `sensitivity.TIER_NAMES`; a life-safety rule may
        be changed too). False when there is no such rule; ValueError for an unknown tier. Emits `rule_tier`."""
        if tier not in SENS.TIER_NAMES:
            raise ValueError(f"tier must be one of {', '.join(SENS.TIER_NAMES)}")
        with self.lock:
            it = next((w for w in self.items if w.label == label), None)
            if it is None:
                return False
            it.tier = tier
        self.emit({"type": "rule_tier", "t": self._rel(), "label": label, "tier": tier})
        return True

    def set_level(self, label: str, level: str) -> bool:
        """The alert level of the rule `label` ("urgent" escalates, "notice" is pushed once). False when there is no such rule;
        ValueError for an unknown level. Emits `rule_level`."""
        if level not in SENS.LEVELS:
            raise ValueError(f"level must be one of {', '.join(SENS.LEVELS)}")
        with self.lock:
            it = next((w for w in self.items if w.label == label), None)
            if it is None:
                return False
            it.level = level
        self.emit({"type": "rule_level", "t": self._rel(), "label": label, "level": level})
        return True

    def set_pause(self, label: str, until_wall: float) -> bool:
        """Snooze the rule `label` until the wall time `until_wall` (0 or a past time resumes it). A snoozed rule is handled as outside
        its hours (`_in_hours`: not scored, its run starts again) and alerts nothing. False when there is no such rule. Emits
        `rule_paused`."""
        until = max(0.0, float(until_wall))
        if until <= time.time():
            until = 0.0
        with self.lock:
            it = next((w for w in self.items if w.label == label), None)
            if it is None:
                return False
            it.paused_until = until
            if until:
                self.hist.pop(label, None)
                self._drop_rule_state([label])
        self.emit({"type": "rule_paused", "t": self._rel(), "label": label, "paused_until": until or None})
        return True

    def _who(self, label: str) -> dict:
        """T77: person and track id for the alert event of a scoped item; nothing for an everyone item."""
        it = next((w for w in self.items if w.label == label), None)
        if it is None or it.scope == F.EVERYONE or self.focus is None:
            return {}
        return {"person": it.scope, "track_id": self.focus.track_id(it.scope)}

    def _confirm_note(self, label: str) -> dict:
        if self.confirm is None or not self._who(label):
            return {}
        return {"confirm_scope": "scene",      # T93: the confirmer sees plain frames, never the outlines
                "confirm_note": "the confirmer saw the same full-frame window; it does not know the person"}

    # ------------------------------------------------------------------ windows
    def _sync_focus(self, end: float) -> float:
        """Sync selected people with the tracker and release any who were lost or switched. -> seconds spent."""
        if self.focus is None:
            return 0.0
        t_f = time.perf_counter()
        for kind, who in self.focus.sync():
            extra = {}
            if kind == "relinked":
                extra = {"from_track_id": self.focus.relinks[who][0]}
                if self.focus.relink_via.get(who) == "sam":      # T84
                    extra["via"] = "sam"
            self.emit({"type": f"person_{kind}", "t": end, "person": who, "track_id": self.focus.track_id(who), **extra})
        self._release_lost(end)
        self._release_switched(end)
        return time.perf_counter() - t_f

    def _window(self, end_sched: float) -> None:
        c = self.cfg
        self._check_deadlines()      # deadline rules: met ones end, passed ones raise a missed check
        t_start = self.clock.now()
        end = self._rel()
        times = [self.t0 + x for x in A.window_frame_times(end, c.n_frames, c.window_s)]
        picked = pick_timed(self.buf, times)
        frames = [j for _, j in picked]
        f_times = [t for t, _ in picked]     # T319: the capture times of the frames picked (the boxes are looked up at these)
        if not frames:
            return
        newest = max(f_times)
        info = self._frame_info(newest)
        recv = info.get("recv")
        # L1: the stage times every alert of this window carries (`_emit_alert` adds the rest), loop seconds
        self._tick = {"tick_start": round(t_start - self.t0, 4), "end_sched": round(float(end_sched), 4),
                      "frame_newest_capture": round(newest - self.t0, 4),
                      "frame_newest_recv": None if recv is None else round(recv - self.t0, 4),
                      "frame_capture_ms": info.get("capture_ms"), "frame_seq": info.get("seq"),
                      **({"trigger": [list(x) for x in self._tick_trigger]} if self._tick_trigger else {})}
        if c.stale_s is not None:       # T173: the stream stopped: the buffer keeps its last frames, `pick` would reuse them
            newest = self.buf.last_time()
            if newest is None or t_start - newest > c.stale_s:
                return
        persons = None if self.tracks is None else self.tracks.persons()   # at the window end
        with self.lock:
            items = list(self.items)
            zone_all = [it for it in items if is_zone_rule(it)]
            off = {it.label for it in items if not self._in_hours(it)}
            if off:                              # outside its hours a rule is not scored (no GPU work) and its run starts again
                items = [it for it in items if it.label not in off]
                for lb in off:
                    self.hist.pop(lb, None)
                self._drop_rule_state(off)
        announced = False
        if self.pipeline and self.confirm is not None:      # alert path item 8: the encoder starts while the proposer scores
            announced = self._announce([it for it in items if not is_zone_rule(it) and self._scored(it.label)], end)
        if zone_all or self._zone_rules:      # item 9: tracker rules on the drawn zones (CPU, no model)
            # the occupancy keeps updating while any zone rule exists (also one out of its hours or snoozed), so a rule that comes
            # back does not read the people's moves meanwhile as entries and exits
            firings = self._zone_step([it for it in items if is_zone_rule(it)], end, watch=bool(zone_all))
            if firings:
                self._zone_alerts(frames, firings, end)
            items = [it for it in items if not is_zone_rule(it)]
        n_q, cut, alerts = 0, False, []
        marked, paused, p_yes = None, set(), {}
        d_log, t_gate = {}, {}
        extra_checks: list[WatchItem] = []     # T303 (shadow): disarmed scene rules an arm would still be armed for
        use_marked = False      # T77: someone selected -> ONE frame set (the marked one) for every question of the window
        focus_s = qwen_s = 0.0
        if self.focus is not None:
            focus_s = self._sync_focus(end)
            t_f = time.perf_counter()
            if self._reselect(items, end):
                with self.lock:
                    items = [it for it in self.items if not is_zone_rule(it) and it.label not in off]
            focus_s += time.perf_counter() - t_f
            active = self.focus.active()
            seen_scopes = self._seen_scopes
            seen_scopes.update(active)
            paused = {it.scope for it in items if it.scope != F.EVERYONE and it.scope not in active}      # (zone rules are out by now)
            use_marked = bool(active) and any(it.scope != F.EVERYONE and it.scope not in paused for it in items)
            if not any(self._scored(it.label) for it in items):
                # T111: only periodic person rules: the window loop idles (no model call). T242 (C-7): the sentences of their alerts are
                # still written here (this branch returned before `sentence_step`, so they waited for ever)
                self.sentence_step(end_sched)
                return
            if use_marked:
                t_f = time.perf_counter()
                marked = self.focus.mark(frames, f_times) or False     # a new list; `frames` is not touched
                focus_s += time.perf_counter() - t_f
                if marked and self.focus_dump:
                    self._dump(marked, f_times, end)
        att, attrib_s, att_log = {}, 0.0, []
        if self.attrib in LAPTOP_ATTRIB and use_marked and marked is not False:
            t_a = time.perf_counter()
            att = self._attrib_scores(items, paused, frames, marked, f_times, att_log)
            attrib_s = time.perf_counter() - t_a
            qwen_s += attrib_s
        if self.confirm is not None and not announced:      # one announce per window (a second one could move the window it names)
            self._announce([it for it in items if self._scored(it.label)], end)       # T74: before the Qwen scoring, so the server encodes while Qwen runs
        # T215 (B-A8): the questions of the window that go to the proposer are scored in ONE call per frame set (the plain frames, the
        # marked frames), not one call each: one wait for the GPU lock, one decode, the image prefix shared by the prefix cache
        if self.spec_on and self.confirm is not None:
            self._spec_submit(items, end)        # speculative confirm: before the proposer, for the rules likely to be candidates
        t_p = self.clock.now()
        self._ensure_priors(items, frames)
        prior_s = self.clock.now() - t_p       # T299: not part of the window's seconds (the bench's tick times stay comparable)
        batch: dict[str, tuple[float, float]] = {}
        if self.q.empty():
            t_b = time.perf_counter()
            batch = self._score_batch(items, att, paused, frames, marked, use_marked)
            qwen_s += time.perf_counter() - t_b
        for it in items:
            if not self.q.empty():
                cut = True
                break
            if not self._scored(it.label):
                continue                     # T111: decided by the periodic check alone
            self.poll_confirms()             # T75: a confirm answered during the last question is emitted now, not after the window
            absence = is_absence_rule(it)
            if absence and getattr(it, "absent_kind", "") == "motion" and it.absent_s > 0:
                if persons is None or (it.scope != F.EVERYONE and self.focus is None):
                    continue                 # no tracker: never asked of the proposer (an instruction for it is refused)
                got = self._motion_read(it, persons, end)
                if got is None:
                    continue
                y, n = got
            elif absence and it.scope != F.EVERYONE and self.focus is not None:
                if it.scope not in seen_scopes:
                    continue
                y, n = self._absence_read(it, it.scope not in active, end)
            elif absence and it.scope == F.EVERYONE and persons is not None:
                y, n = self._absence_read(it, len(persons) == 0, end)
            elif absence:
                continue                     # no tracker (or no selected people): an absence rule is not asked of the proposer
            else:
                if it.scope != F.EVERYONE and it.scope in paused:     # LOST or unbound: its rules pause, no question, no alert
                    continue
                if use_marked and marked is False and it.scope != F.EVERYONE:
                    continue                        # marked frames could not be made: scoped rules skip this window
                fr = marked if use_marked and marked is not False else frames
                t_q = time.perf_counter()
                if it.label in att:
                    y, n = att[it.label]         # T97: answered by _attrib_scores (timed there)
                elif self.attrib in LAPTOP_ATTRIB and it.scope != F.EVERYONE and it.scene_q:
                    continue                     # T97: no crop for this person in this window
                elif it.label in batch:
                    y, n = batch[it.label]
                else:
                    y, n = self.be.score_yes(fr, it.question)
                    qwen_s += time.perf_counter() - t_q
            with self.lock:
                if not any(w.label == it.label for w in self.items):
                    continue                 # T215 (B-A12): the rule was removed while it was scored: no history entry, no alert
            n_q += 1
            self._count(it.scope, "questions")
            if self.record_p:
                p_yes[it.label] = round(y / (y + n), 4) if y + n > 0 else None
                if it.scope == F.EVERYONE:
                    d_log[it.label] = yes_logit(y, n)
                    t_gate[it.label] = self._rel()
            if it.scope == F.EVERYONE and self.prior.alpha != 0:      # T299: the scene read with the rule's prior taken out
                y, n = calibrated_read(y, n, self.priors.get(it.question, self.prior.null), self.prior.alpha)
            if y + n > 0:
                self._last_p[it.label] = y / (y + n)      # speculative confirm: the rule's newest proposer read
            h = self.hist.setdefault(it.label, [])
            if self._tick_trigger and not self._sc.seconds_mode and h and end - h[-1][0] < c.step_s - 1e-6:
                h[-1] = (end, y, n)          # L2: a triggered window is the grid's next window moved earlier, not an extra one
            else:
                h.append((end, y, n))
            if self.confirm is not None and self.policy == "while":
                # T215 (B-A17): `_candidate` reads the yes/no runs at the end only (need_yes yes, REARM_NO no): the older entries change
                # nothing, so they go (the list grew for the life of the process and `alert_times` sorted it every window)
                keep = self._hist_keep(it)
                if len(h) > keep:
                    del h[:-keep]
            # alert path item 2: this label's queued finishes (its disarm) first, as when they ran inline; at most about one step, so a
            # slow finish (attribution, grounding, suppression) does not stall the window thread
            self._fin_wait(it.label, max(self._step_s(), 1.0))
            if self._candidate(it.label, h, end, it):
                alerts.append((it, y / (y + n) if y + n > 0 else 0.5))
            elif self._second_extra(it, h):
                extra_checks.append(it)
        second_log: dict[str, dict] = {}
        second_s = 0.0
        # alert path item 5: shadow checks change no alert, so the confirm is submitted first and they run after it (on: before, they gate)
        shadow_after = self.second.mode == "shadow" and SHADOW_AFTER_SUBMIT
        if self.second.mode != "off" and (alerts or extra_checks) and not shadow_after:
            t_s = self.clock.now()
            alerts = self._second(frames, alerts, extra_checks, end, second_log)
            second_s = self.clock.now() - t_s
        self.poll_confirms()
        t_hold = self._rel()
        n_held = self._alerts(frames, alerts, end, end_sched) if alerts else 0
        if self._spec:
            self._spec_drop()                    # the speculative job no candidate took: no event, no stat but spec_wasted
        if shadow_after and (alerts or extra_checks):
            t_s = self.clock.now()
            self._second(frames, alerts, extra_checks, end, second_log)      # shadow: returns `alerts` unchanged
            second_s = self.clock.now() - t_s
        sentence_s = self.sentence_step(end_sched)      # T81: only for alerts already emitted; after the scoring
        self.starts.append(t_start)
        # T303: shadow checks are measurement only: kept out of the window's seconds (as the prior pass); with LV_SECOND=on they count
        shadow_s = second_s if self.second.mode == "shadow" else 0.0
        rec = {"end": end, "questions": n_q, "seconds": self.clock.now() - t_start - prior_s - shadow_s, "cut": cut,
               "sentence_s": round(sentence_s, 4), "held": n_held}
        if prior_s:
            rec["prior_s"] = round(prior_s, 4)
        if second_log:                                       # T303: the checks of this window's would-fire scene alerts
            rec["second"], rec["second_s"] = second_log, round(second_s, 4)
        rec["qwen_s"] = round(qwen_s, 4)                     # T80: time inside score_yes; seconds - qwen_s is the rest
        if self.focus is not None:
            rec["focus_ms"] = round(focus_s * 1000, 2)       # sync + mark, once per window, in this thread
        if self.attrib in LAPTOP_ATTRIB:
            rec["attrib_s"] = round(attrib_s, 4)             # T97: extra seconds spent on attribution
            rec["attrib"] = att_log
        if self.record_p:                                    # T79: Qwen p(yes) per question and the bytes it was given
            rec["p_yes"] = p_yes
            rec["frame_bytes"] = [len(j) for j in (marked if use_marked and marked else frames)]
            rec["frame_t"] = [round(t - self.t0, 3) for t in f_times]     # T319: capture times of those frames (loop seconds)
            if d_log:                                        # T299: the scene reads, and when the gate and the hold ran (loop seconds)
                rec["d"], rec["t_gate"], rec["t_hold"] = d_log, t_gate, t_hold
        if persons is not None:
            rec["persons"] = persons
        if self._tick_trigger:
            rec["trigger"] = [list(x) for x in self._tick_trigger]       # L2: a window run by a sudden change
        self.windows.append(rec)
        self.n_windows += 1
        if self.max_windows is not None and len(self.windows) > self.max_windows:
            del self.windows[:-self.max_windows]

    def _frame_info(self, t: float) -> dict:
        """L1: `frame_info(t)` of the frame stored at buffer time `t` ({} without a push source or when unknown)."""
        if self.frame_info is None:
            return {}
        try:
            return self.frame_info(t) or {}
        except Exception:  # noqa: BLE001 - timing never stops an alert
            return {}

    def _prior_nulls(self) -> tuple[str, ...]:
        if self.prior_record:
            return PRIOR_NULLS
        return (self.prior.null,) if self.prior.alpha != 0 else ()

    def _ensure_priors(self, items, frames) -> None:
        """T299: d0 of every scene rule that has none yet, once per question and null type: at plan time (`_instruct`, the newest frame
        n_frames times) or, with no frame buffered then, at the rule's first window (its frames). `frames` give the grey null's count and
        size. Nothing when alpha is 0 and `prior_record` is off (the default)."""
        nulls = self._prior_nulls()
        score = getattr(self.be, "score_yes_null", None)
        if not nulls or score is None or not frames:
            return
        for it in items:
            if it.scope == F.EVERYONE and not all(self.priors.has(it.question, x) for x in nulls):
                self.priors.ensure(score, frames, it.question, nulls)

    # ------------------------------------------------------------------ T303: second look and look-alike options
    def _lookalikes(self, it: WatchItem) -> Lookalikes:
        """The rule's look-alikes and kind (cached by rule key): one structured planner call through the backend's `ask` (gated)."""
        ask = getattr(self.be, "ask", None)
        if ask is None:
            return Lookalikes(error="the backend has no planner call (ask)")
        return self.lookalikes.ensure(ask, it.label)

    def _second_extra(self, it: WatchItem, h: list) -> bool:
        """Shadow only: a disarmed scene rule with a failed check so far whose last `need_yes` windows are yes. Here an arm that stopped an
        alert the control emitted would still be armed (a candidate), so the replay needs the checks of this window too."""
        if (self.second.mode != "shadow" or it.scope != F.EVERYONE or self._pc_rule(it.label) or self.confirm is None
                or self.policy != "while" or it.label not in self._second_failed or it.label not in self._disarmed):
            return False
        return self._gate(h, False, self._need_yes(it))[0]

    def _second(self, frames, alerts, extra: list[WatchItem], end: float, log: dict) -> list:
        """The checks of every would-fire scene alert of the window (and, shadow, of `extra`), logged in `log` by label. off / shadow:
        `alerts` unchanged; on: only the alerts that pass the arm `second.arm` (`second_pass`) go on to the hold; the others stay armed."""
        out = []
        for it, p in alerts:
            if it.scope != F.EVERYONE or self._pc_rule(it.label):
                out.append((it, p))
                continue
            rec = self._second_rec(it, frames, end)
            rec["armed"] = True
            log[it.label] = rec
            self.second_secs.append(rec["s"])
            if not all(second_pass(a, rec) for a in SECOND_ARMS):
                self._second_failed.add(it.label)
            if self.second.mode == "on" and not second_pass(self.second.arm, rec):
                self.emit({"type": "second_veto", "t": end, "label": it.label, "p_yes": p, "arm": self.second.arm,
                           "options_ok": (rec.get("options") or {}).get("ok"), "look_ok": (rec.get("look") or {}).get("ok")})
                continue
            out.append((it, p))
        for it in extra:
            rec = self._second_rec(it, frames, end)
            rec["armed"] = False
            log[it.label] = rec
        return out

    def _second_rec(self, it: WatchItem, frames, end: float) -> dict:
        """Both reads of one rule at the window ending at `end` (loop seconds): the options on the window's own frames (the rule, its
        look-alikes, "None of these"; order rotated per window) and the forced yes/no on the clip anchored by the rule's kind. With
        LV_SECOND=on and one arm only that arm's read is made."""
        t0 = self.clock.now()
        la = self._lookalikes(it)
        rec: dict = {"kind": la.kind}
        arm = self.second.arm if self.second.mode == "on" else "both"
        if arm in ("options", "both"):
            self._options_read(rec, it, la, frames)
        if arm in ("look", "both"):
            self._look_read(rec, it, la, end)
        rec["s"] = round(self.clock.now() - t0, 4)
        return rec

    def _options_read(self, rec: dict, it: WatchItem, la: Lookalikes, frames) -> None:
        if la.options:
            opts = [it.label, *la.options]
            order = option_order(len(opts), self.n_windows)
            shown = [opts[i] for i in order]
            pos = order.index(0)
            try:
                probs = [float(x) for x in self.be.score_options(frames, OPTIONS_Q, shown)]
                rec["options"] = {"shown": shown, "rule": pos, "probs": probs, "ok": options_ok(probs, pos)}
            except Exception as e:  # noqa: BLE001 - no read: the check does not stop the alert (second_pass)
                rec["options"] = {"shown": shown, "rule": pos, "ok": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        else:
            rec["options"] = {"ok": None, "error": la.error or "no look-alikes"}

    def _look_read(self, rec: dict, it: WatchItem, la: Lookalikes, end: float) -> None:
        times, span = anchor_times(la.kind, end, self.cfg.n_frames, self.cfg.window_s)
        picked = pick_timed(self.buf, [self.t0 + x for x in times])
        clip = [j for _, j in picked]
        look: dict = {"times": times, "frame_t": [round(t - self.t0, 3) for t, _ in picked], "span_s": span}     # T319: wanted, captured
        try:
            if not clip:
                raise RuntimeError("no frames for the clip")
            kw = {"span_s": span} if getattr(self.be, "span_note", False) else {}
            y, n = self.be.score_yes(clip, look_question(it.question, la.options), **kw)
            look.update(yes=float(y), no=float(n), ok=gate_yes(float(y), float(n)))
        except Exception as e:  # noqa: BLE001 - as above
            look.update(ok=None, error=f"{type(e).__name__}: {str(e)[:200]}")
        rec["look"] = look

    def second_summary(self) -> dict:
        """T303: the mode, the planner calls and the seconds of the checks per would-fire alert (p50 / p95, nearest rank)."""
        s = sorted(self.second_secs)

        def q(f: float):
            return s[max(0, math.ceil(f * len(s)) - 1)] if s else None
        return {"mode": self.second.mode, "arm": self.second.arm, "planner_calls": self.lookalikes.calls, "checked": len(s),
                "p50_s": q(0.5), "p95_s": q(0.95)}

    def _gate_note(self, label: str, pend: dict, kind: str, **more) -> None:
        """T299 (with `record_p`): the outcome of one held scene alert. kind: pass (confirmed, or an error with on_error open, and the BAC
        gate passed; the alert may still fall inside an ongoing event), veto, attrib_veto, error_held or superseded. Loop seconds."""
        if not self.record_p or self._who(label):
            return
        with self._plock:
            self.gate_log.append({"label": label, "end": pend["end"], "t_submit": pend["sent_at"] - self.t0, "t_apply": self._rel(),
                                  "kind": kind, **more})

    def _release_lost(self, end: float) -> None:
        """T242 (C-12): a selected person lost for longer than F.LOST_RELEASE_S (their label is gone from the stable labels by then) is
        released and their rules go: they held one of the F.MAX_PEOPLE slots for nobody."""
        lost_longer = getattr(self.focus, "lost_longer", None)
        if lost_longer is None:
            return
        for lb in lost_longer(F.LOST_RELEASE_S):
            with contextlib.suppress(F.FocusError):
                self.focus.remove(lb)
            self.drop_scope(lb)
            self.emit({"type": "person_released", "t": end, "person": lb, "reason": "lost"})

    def _release_switched(self, end: float) -> None:
        """T242 (C-3): the stable labels took a label off a track (the tracker gave the id to someone else). A selection bound to that
        track follows the label, not the track: it is released, its rules wait, and `_reselect` binds it again once the label is found."""
        take = getattr(getattr(getattr(self, "labels", None), "stable", None), "take_switches", None)
        if take is None:
            return
        for tid, lb, _t in take():
            if self.focus.bound.get(lb) == tid:
                if lb in self._followed() and self._sam_still_on(lb, tid):
                    # a followed person: SAM's own mask still covers this track (SAM follows the pixels, not the tracker's ids or the
                    # appearance gallery), so the appearance check was wrong (a new pose, light, distance): the follow stays on them
                    # and the selection re-asserts the label on the track (PersonLabels.observe adopts it)
                    self.emit({"type": "person_switch_kept", "t": end, "person": lb, "track_id": tid})
                    continue
                with contextlib.suppress(F.FocusError):
                    self.focus.remove(lb)
                self.emit({"type": "person_switched", "t": end, "person": lb, "track_id": tid})

    def _sam_still_on(self, label: str, tid: int, min_iou: float = 0.5, max_age_s: float = 1.0) -> bool:
        """True when the newest SAM record of `label` (at most `max_age_s` old) overlaps the tracker's current box of `tid`."""
        try:
            res = self.tracks.latest() or {}
            box = next((p["box"] for p in res.get("persons") or () if p["id"] == tid), None)
            recs = [r for r in (self.focus.masks().get(label) or ()) if r is not None and r.get("box") is not None]
            if box is None or not recs or res.get("t") is None:
                return False
            r = max(recs, key=lambda x: x["t"])
            t0 = self.focus.sam_t0() if callable(getattr(self.focus, "sam_t0", None)) else 0.0
            return abs(res["t"] - (r["t"] + t0)) <= max_age_s and F.iou(r["box"], box) >= min_iou
        except Exception:  # noqa: BLE001 - no evidence: the selection is released as before
            return False

    def follow(self, label: str, text: str = "", how: str = "") -> None:
        """A follow rule for `label` (a tap, "track this person"): it is selected again after a tracker id switch or a loss, like a
        person with rules (`_reselect`), until `unfollow`. A second follow of the same person keeps the first one's time."""
        with self.lock:
            cur = dict(getattr(self, "following", None) or {})
            old = cur.get(label) or {}
            cur[label] = {"text": text or old.get("text", ""), "how": how or old.get("how", ""), "since": old.get("since", time.time())}
            self.following = cur

    def unfollow(self, label: str) -> None:
        with self.lock:
            self.following = {k: v for k, v in (getattr(self, "following", None) or {}).items() if k != label}

    def _followed(self) -> set[str]:
        """The labels of the follow rules (not the waiting ones, "look:<n>": nobody to select yet)."""
        return {k for k in (getattr(self, "following", None) or ()) if not k.startswith("look:")}

    def follow_state(self) -> list[dict]:
        """The follow rules with their status: "following" (selected, in view), "lost" (selected, not seen for a moment), "waiting"
        (not selected now: out of view; selected again when the stable labels see them)."""
        rules = dict(getattr(self, "following", None) or {})
        if not rules or self.focus is None:
            return []
        people = {p["label"]: p for p in (self.focus.state().get("people") or ())} if callable(getattr(self.focus, "state", None)) else {}
        out = []
        for lb, r in sorted(rules.items()):
            if lb.startswith("look:"):      # someone described who has not appeared yet
                out.append({"label": None, "key": lb, "text": r.get("text", ""), "how": r.get("how", ""), "since": r.get("since"),
                            "status": "looking", "track_id": None})
                continue
            p = people.get(lb)
            status = "waiting" if p is None else "lost" if p.get("lost") else "following"
            out.append({"label": lb, "key": lb, "text": r.get("text", ""), "how": r.get("how", ""), "since": r.get("since"),
                        "status": status, "track_id": None if p is None else p.get("track_id")})
        return out

    def waiting(self) -> list[str]:
        """T242 (C-5): the people with rules who are not selected now (after a camera switch): their rules wait for them."""
        if self.focus is None:
            return []
        with self.lock:
            scopes = {w.scope for w in self.items if w.scope != F.EVERYONE and not is_zone_rule(w)}      # zone rules need no selection
        return sorted((scopes | self._followed()) - set(self.focus.bound))

    def _reselect(self, items: list[WatchItem], end: float) -> bool:
        """T242 (C-5): a person whose rules wait (`waiting`) is selected again as soon as the stable labels name a person in view with
        that label (the galleries outlive a camera switch). -> True when somebody was selected."""
        labels = getattr(self, "labels", None)
        visible = getattr(labels, "visible", None)
        if visible is None or self.focus is None:
            return False
        want = ({it.scope for it in items if it.scope != F.EVERYONE and not is_zone_rule(it)} | self._followed()) - set(self.focus.bound)
        if not want:
            return False
        try:
            seen = visible()
        except Exception:  # noqa: BLE001 - the next window tries again
            return False
        did = False
        for lb in sorted(want & set(seen)):
            had = set(self.focus.bound)
            try:
                got = self.focus.select_id(seen[lb])
            except F.FocusError:
                continue
            if got == lb:
                did = True
                self.emit({"type": "person_reselected", "t": end, "person": lb, "track_id": seen[lb]})
            elif got not in had:          # the selection took another name: it is not this person's
                with contextlib.suppress(F.FocusError):
                    self.focus.remove(got)
        return did

    def _score_batch(self, items, att, paused, frames, marked, use_marked) -> dict[str, tuple[float, float]]:
        """T215 (B-A8): label -> (yes, no) of the window's questions that the proposer scores on the window's frames, from one
        `score_yes_batch` call per frame set. Empty when the backend has none or fewer than two questions are due (`score_yes` is
        used then, as before). A failed batch is not an answer: the questions are asked one by one."""
        batch_fn = getattr(self.be, "score_yes_batch", None)
        if batch_fn is None:
            return {}
        groups: dict[int, tuple[list, list]] = {}
        for it in items:
            if (not self._scored(it.label) or is_tracker_rule(it) or it.label in att
                    or (it.scope != F.EVERYONE and it.scope in paused)
                    or (use_marked and marked is False and it.scope != F.EVERYONE)
                    or (self.attrib in LAPTOP_ATTRIB and it.scope != F.EVERYONE and it.scene_q)):
                continue
            fr = marked if use_marked and marked is not False else frames
            groups.setdefault(id(fr), (fr, []))[1].append(it)
        out: dict[str, tuple[float, float]] = {}
        for fr, its in groups.values():
            if len(its) < 2:
                continue
            try:
                res = batch_fn(fr, [it.question for it in its])
            except Exception:  # noqa: BLE001, S112 - the serial path asks again and reports its own error
                continue
            if len(res) == len(its):
                out.update({it.label: (float(y), float(n)) for it, (y, n) in zip(its, res, strict=True)})
        return out

    def reset(self) -> None:
        """T214: the camera changed: nothing of the old camera's picture may reach a window of the new one. Clears the frame buffer, the
        score history, the ongoing events, the periodic person checks' state, the tracker's trail and tracks and the people the focus
        holds; releases the confirm session (its ring, cached evidence and SAM group) and starts a new one."""
        self.buf.clear()
        with self.lock:
            self.hist = {}
            self._clear_rule_runtime()
        with self._plock:
            self._events.clear()
            self._last_alert.clear()
            self._pc_state.clear()
            self._disarmed.clear()
            self._disarm_end.clear()
            self._session_epoch += 1
            self.drop_stats["stale_session"] += sum(len(p["entries"]) for p in self.pending.values())
            self.pending.clear()
            self._latest.clear()
            self._spec.clear()
            self._spec_ready.clear()
            self._pc_last_end.clear()
        tr = self.tracks
        if tr is not None:
            if hasattr(tr, "_trail"):
                with tr._lock:
                    tr._trail.clear()
                    tr._frames.clear()
                    tr._latest = {"t": None, "w": None, "h": None, "persons": []}
            tracker = getattr(tr, "tracker", None)
            if tracker is not None and hasattr(tracker, "first"):
                tracker.first = True              # the next frame starts a new tracking run (persist=False)
                getattr(tracker, "recent", {}).clear()
        if self.focus is not None:
            for label in list(self.focus.bound):
                with contextlib.suppress(F.FocusError):
                    self.focus.remove(label)
        self._reset_labels()
        if self.memory is not None and hasattr(self.memory, "reset"):
            self.memory.reset()
        be = getattr(self.confirm, "backend", None)
        pusher = getattr(self.confirm, "pusher", None)
        if pusher is not None and hasattr(pusher, "reset"):
            pusher.reset()
        if be is not None and getattr(be, "session", None) is not None:
            old, owner = be.session, getattr(be, "owner", None)
            be.session = uuid.uuid4().hex[:12]      # the new camera's frames use the new session from here on
            stack = getattr(be, "stack", None)
            if stack is not None:
                # T222: the release ends in gc.collect() + empty_cache() (440 ms on the event loop in M147): it runs in a worker thread, one at a
                # time and in order; the old session's state is not touched by the new camera (another session id)
                _release_in_background(lambda: stack.sessions.release(old, owner))

    def _clear_rule_runtime(self) -> None:
        """The runtime state of every rule that belongs to the picture of one camera (needs `self.lock`): absence and motion clocks,
        the people seen so far, the zone occupancy and zone rule state, the newest proposer reads and failed checks."""
        self._absence.clear()
        self._still.clear()
        self._still_who.clear()
        self._seen_scopes.clear()
        self._zone_watch = ZN.ZoneWatch()
        self._zone_rules = {}
        self._last_p.clear()
        self._second_failed.clear()

    def clear_rules(self) -> None:
        """The slot changed camera and its rules do not carry over: every rule, the decision and their state go (pending confirms of
        them are dropped). Emits nothing; the caller says so."""
        with self.lock:
            labels = {w.label for w in self.items}
            self._removed |= labels
            self.items, self.decide = [], None
            self.hist = {}
            self._disarmed.clear()
            self._disarm_end.clear()
            self._pc_state.clear()
            for lb in labels:
                self._drop_events(lb)
            self._clear_rule_runtime()
        self._purge_pending(labels)

    def _reset_labels(self) -> None:
        """T242 (C-5): the new tracking run reuses track ids, so the track -> label table of the people labels (`self.labels`, the live
        server's PersonLabels, when set) is cleared; the stable labels keep their galleries, so the same people are found again by
        appearance and their rules resume (`_reselect`)."""
        labels = getattr(self, "labels", None)
        if labels is None:
            return
        stable = getattr(labels, "stable", None)
        if stable is not None:
            stable.reset()
        else:
            with getattr(labels, "_lock", contextlib.nullcontext()):
                labels.of_track.clear()

    def _attrib_scores(self, items, paused, frames, marked, times, log: list) -> dict[str, tuple[float, float]]:
        """T97: label -> (yes, no) of the scoped items, for the modes other than "outline". crop: the item's scene question
        on that person's crop. choice: the scene question on the plain frames; on a yes for a phrase several people share,
        ONE question on the outlined frames names the person, everyone else is a no. crop_verify: the scene question first;
        on a yes the crop question for every person with that rule. A person without a crop gets no entry (skipped)."""
        scoped = [it for it in items if it.scope != F.EVERYONE and it.scope not in paused and it.scene_q and not is_tracker_rule(it)]
        out: dict[str, tuple[float, float]] = {}
        if self.attrib == "crop":
            for it in scoped:
                cr = self.focus.crops(frames, times, it.scope)
                if cr is not None:
                    out[it.label] = self.be.score_yes(cr, it.scene_q)
            return out
        groups: dict[str, list] = {}
        for it in scoped:
            groups.setdefault(it.scene_q, []).append(it)
        for q, grp in groups.items():
            y, n = self.be.score_yes(frames, q)
            for it in grp:
                out[it.label] = (y, n)
            if y <= n:
                continue
            if self.attrib == "crop_verify":
                for it in grp:
                    cr = self.focus.crops(frames, times, it.scope)
                    out[it.label] = self.be.score_yes(cr, q) if cr is not None else (0.0, 1.0)
            elif len(grp) >= 2:
                tags = list(dict.fromkeys(it.scope for it in grp))
                probs = self.be.score_tags(marked, F.choice_question(q, tags), F.choice_tokens(tags))
                who = F.parse_choice(probs, tags)
                log.append({"question": q, "tags": tags, "probs": [round(x, 4) for x in probs], "answer": who or "none"})
                for it in grp:
                    if it.scope != who:
                        out[it.label] = (0.0, 1.0)
        return out

    def _dump(self, marked: list[bytes], times: list[float], end: float) -> None:
        """--focus-dump: the marked frames of this window as one contact sheet."""
        from secondlook.watch.track import contact_sheet
        d = pathlib.Path(self.focus_dump)
        d.mkdir(parents=True, exist_ok=True)
        contact_sheet([(round(t - self.t0, 2), j, []) for t, j in zip(times, marked, strict=False)],
                      str(d / f"window_{end:07.2f}.jpg"))

    def _candidate(self, label: str, h: list, end: float, it: WatchItem | None = None) -> bool:
        """Does the item alert at the window ending at `end`? Policy "while" (T76): armed and `need_yes` yes windows in a
        row; the item is disarmed only when an alert is emitted (not when it is held or vetoed) and re-armed after
        REARM_NO no windows. Otherwise the rule of A.alert_times. `need_yes` comes from the rule's tier; a rule with `hold_s` is a
        candidate only once its yes run (one missed window tolerated) has lasted that long, so one confirm is asked at the end of
        the hold, not one per window."""
        need = self._need_yes(it)
        hold = getattr(it, "hold_s", 0.0) if it is not None else 0.0
        if not (self.confirm is not None and self.policy == "while"):
            sc = self._sc
            al = (TK.alert_times_s(h, TK.yes_s(need), TK.REARM_S, smooth=sc.smooth, max_gap_s=TK.max_gap_s(sc)) if sc.seconds_mode
                  else A.alert_times(h, need))
            ok = bool(al) and al[-1] == end
        else:
            with self._plock:
                was_disarmed = label in self._disarmed
                after = self._disarm_end.get(label)
            ok, disarmed = self._gate(h, was_disarmed, need, after=after)
            if not disarmed:
                with self._plock:
                    self._disarmed.discard(label)
                    self._disarm_end.pop(label, None)
        if hold > 0:
            runs = [(t, gate_yes(y, n)) for t, y, n in h]
            mg = TK.max_gap_s(self._sc)
            held = TM.held_for(runs, max_gap_s=mg) >= hold          # the hold convention of temporal.py (= tick.run_seconds)
            if self.confirm is not None and self.policy == "while":
                ok = ok and held                  # the gate's disarm keeps it to one alert per run
            else:                                 # A.alert_times fires at a run's start only: here the window the hold is reached
                ok = held and TM.held_for(runs[:-1], max_gap_s=mg) < hold
        return ok

    def _emitted(self, label: str, end: float | None = None) -> None:
        """Policy "while": `label` alerted for the window ending at `end` and is disarmed. T343 (F05 C13): the disarm counts from
        that end, not from when the confirm answer arrived, so no windows that ran while the answer was out re-arm it."""
        if self.confirm is not None and self.policy == "while":
            with self._plock:
                self._disarmed.add(label)
                if end is None:
                    self._disarm_end.pop(label, None)
                else:
                    self._disarm_end[label] = float(end)

    def _alert_win(self, frames, end: float) -> dict:
        """The window record of the alerts of one window (for its sentence) and the `extra` fields they carry."""
        win = {"end": end, "frames": frames, "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
        with self._plock:
            self._wins[end] = win
            while len(self._wins) > MAX_SENTENCE_WINDOWS:
                self._wins.pop(next(iter(self._wins)))
        extra: dict = {"sentence": None, "t_window_end": self._rel(), "_win": win}   # scoring of this window is over
        extra["_tick"] = {**self._tick, "proposer_done": extra["t_window_end"]}
        self.poll_confirms()
        extra["t_submit"] = self._rel()      # L1: the timing's `submit` is stamped by `_hold` at the confirm's real submit
        return extra

    def _prepare_thumb(self, tick: dict | None) -> None:
        """Alert path item 7: the inline picture of a window's alerts (`inline_thumb` of the frame at the window's
        `frame_newest_capture`, the frame the live server would pick at emit time), kept in `thumbs` (the newest THUMBS_KEEP)."""
        fn = self.inline_thumb
        t = (tick or {}).get("frame_newest_capture")
        if fn is None or not isinstance(t, int | float) or t in self.thumbs:
            return
        try:
            got = self.buf.pick([self.t0 + float(t)])
            url = fn(got[0]) if got else None
        except Exception:  # noqa: BLE001 - the live server makes it at emit time, as before
            return
        with self._plock:
            self.thumbs[t] = url
            while len(self.thumbs) > THUMBS_KEEP:
                self.thumbs.pop(next(iter(self.thumbs)))

    def _person_names(self) -> dict:
        """Tracker id -> stable P-label: the people labels of the live server, else the selected people."""
        names: dict = {}
        if self.focus is not None:
            with contextlib.suppress(Exception):
                names.update({tid: lb for lb, tid in self.focus.active().items()})
        fn = getattr(getattr(self, "labels", None), "names", None)
        if fn is not None:
            with contextlib.suppress(Exception):
                names.update(fn())
        return names

    def _zone_step(self, rules: list[WatchItem], end: float, watch: bool | None = None) -> list[tuple[WatchItem, dict]]:
        """Item 9: one ZoneWatch step on the tracker's newest persons (key: the stable P-label, else the track id) and the firings
        [(rule, event)] of the zone rules `rules` (enter / exit / inside with `hold_s`). A few point-in-polygon tests per person.
        `watch` (default: any rule in `rules`): the occupancy is updated even when no rule is watched now (hours, snooze); the state of
        a rule not in `rules` is dropped, so it starts afresh when it is watched again."""
        store = getattr(self, "zone_store", None)
        watch = bool(rules) if watch is None else watch
        if not watch or store is None or self.tracks is None:
            self._zone_rules = {}
            self._zone_watch = ZN.ZoneWatch()      # nothing updates the occupancy now: it would be stale when a rule comes back
            return []
        latest_fn = getattr(self.tracks, "latest", None)
        latest = latest_fn() if latest_fn is not None else {"persons": self.tracks.persons()}
        w, h = latest.get("w"), latest.get("h")
        if not w or not h:
            return []
        zones = [z for z in store.get(getattr(self, "zone_key", "")) if z.kind == "zone"]
        names = self._person_names()
        people = [{"key": names.get(p.get("id")) or str(p.get("id")), "box": p["box"]}
                  for p in latest.get("persons") or [] if p.get("box") is not None]
        events = self._zone_watch.update(zones, people, int(w), int(h), end)
        keep: dict[str, ZN.ZoneRule] = {}
        out = []
        for it in rules:
            person = None if it.scope == F.EVERYONE else it.scope
            zr = self._zone_rules.get(it.label)
            if zr is None or (zr.zone, zr.kind, zr.hold_s, zr.person) != (it.zone, it.zone_kind, float(it.hold_s), person):
                zr = ZN.ZoneRule(it.zone, it.zone_kind, float(it.hold_s), person)
            keep[it.label] = zr
            out.extend((it, ev) for ev in zr.check(events, self._zone_watch, end))
        self._zone_rules = keep
        return out

    def _zone_alerts(self, frames, firings: list[tuple[WatchItem, dict]], end: float) -> None:
        """Item 9: zone firings leave like the other tracker alerts: no confirm, no attribution, source "zone"."""
        extra = self._alert_win(frames, end)
        for it, ev in firings:
            key = str(ev.get("person") or "")
            sentence = zone_sentence(ev, it)
            who = {"person": key, "people": [key]} if _LABEL_RE.match(key) else {}
            base = {"t": end, "label": it.label, "p_yes": 1.0, "zone": it.zone, "zone_event": ev.get("type"), **who}
            if ev.get("dwell_s") is not None:
                base["dwell_s"] = round(float(ev["dwell_s"]), 1)
            self._count(it.scope, "alerts")
            self._deliver_alert({**base, "sentence": sentence, "source": "zone"}, {**extra, "sentence": sentence})

    def _alerts(self, frames, alerts, end: float, end_sched: float) -> int:
        """T81: confirms are submitted first and alerts are emitted without waiting for the sentence. The neutral
        sentence (it never mentions the watch item) is written only for a window with an EMITTED alert, later, by
        `sentence_step` in the loop's free time; a vetoed or pending alert costs none. Returns the number held."""
        extra = self._alert_win(frames, end)
        win = extra["_win"]
        tracker_alerts = [(it, p) for it, p in alerts if is_absence_rule(it)]
        vlm_alerts = [(it, p) for it, p in alerts if not is_absence_rule(it)]
        held = self._hold(frames, vlm_alerts, end, extra) if (self.confirm is not None and vlm_alerts) else set()
        self._prepare_thumb(extra.get("_tick"))      # alert path item 7: after the submit, before any alert of the window leaves
        for it, p in tracker_alerts:
            base = {"t": end, "label": it.label, "p_yes": p, **self._who(it.label), **self._confirm_note(it.label)}
            if getattr(it, "absent_kind", "") == "motion" and it.absent_s > 0:
                key = self._still_who.get(it.label, "")
                who = it.scope if it.scope != F.EVERYONE else (key if _LABEL_RE.match(key) else "Someone")
                if _LABEL_RE.match(who):
                    base = {**base, "person": who}
                sentence = f"{who} has not moved for {TM.fmt_s(it.absent_s)}."
            elif it.scope != F.EVERYONE:
                sentence = f"{it.scope} went out of frame."
            else:
                sentence = "No one is in the frame."
            self._emitted(it.label, end)
            self._count(it.scope, "alerts")
            self._deliver_alert({**base, "sentence": sentence, "source": "tracker"}, {**extra, "sentence": sentence})
        for it, p in vlm_alerts:
            if it.label not in held:
                base = {"t": end, "label": it.label, "p_yes": p, **self._who(it.label), **self._confirm_note(it.label)}
                if self._pc_rule(it.label):
                    self.emit({"type": "shadow_alert", **base, "by": "qwen", "reason": "person_check decides"})
                    continue
                att = self._attrib_gate(it.label, end)
                if att is None:
                    continue
                who = self._ground(it.label, end)          # T301
                if who is None:
                    continue
                self._emitted(it.label, end)
                self._count(it.scope, "alerts")
                self._deliver_alert({**base, **att, **who}, extra, _stamps={"attrib_done": self._rel()})
        if not held:
            self._maybe_decision(win)
        return len(held)

    def _attrib_prefetch(self, label: str, end: float):
        """T215 (B-A4): the BAC request of an alert whose confirm was just submitted, sent now so both run at once. -> (future, phrase,
        people's names) or None when the gate would not ask (no selection, off, no box); `_attrib_gate` uses it only when the request it
        would make is the same one."""
        try:
            if self.attrib != "bac" or self.focus is None or self._attrib_off or self._pc_rule(label):
                return None
            it = next((w for w in self.items if w.label == label), None)
            call = alert_attrib_call(getattr(getattr(self.confirm, "backend", None), "attrib", None))
            if it is None or call is None:
                return None
            phrase = rule_phrase(it)
            if not phrase:
                return None
            people, size = self.focus.attrib_tracks(self.t0, end)
            scope = None if it.scope == F.EVERYONE else it.scope
            if not people or (scope is not None and scope not in people):
                return None
            if scope is not None:
                people = {scope: people[scope]}
            if self._attrib_pre_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._attrib_pre_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="attrib-pre")
            return self._attrib_pre_pool.submit(call, end, phrase, people, size), phrase, frozenset(people)
        except Exception:  # noqa: BLE001 - the gate asks by itself
            return None

    def _attrib_gate(self, label: str, end: float, pre=None) -> dict | None:
        """T104 (`--attrib bac`): an alert that passed the confirm goes through BAC-4B when people are selected. -> {} (nobody
        selected, or the server cannot attribute: behave as "outline"), the fields the alert carries (`attrib_p`, `attrib_s`, and
        `people` for a scene rule), or None when the alert is vetoed (an `attrib_veto` event is emitted). Person rule: sent only
        if p_yes(person) >= thr. Scene rule: the people with p_yes >= thr; none -> vetoed."""
        if self.attrib != "bac" or self.focus is None or self._attrib_off:
            return {}
        it = next((w for w in self.items if w.label == label), None)
        if it is None:
            return None
        phrase = rule_phrase(it)
        if not phrase:
            return {}
        people, size = self.focus.attrib_tracks(self.t0, end)
        scope = None if it.scope == F.EVERYONE else it.scope
        if not people and not (scope is not None and scope in self.focus.active()):
            return {}                      # nobody selected: unchanged
        call = alert_attrib_call(getattr(getattr(self.confirm, "backend", None), "attrib", None))
        if call is None:
            return self._attrib_fallback("the confirmer has no attribution", label, end)
        if scope is not None and scope not in people:     # selected, but no box in the window: cannot be attributed
            self.attrib_stats["vetoed"] += 1
            self.emit({"type": "attrib_veto", "t": end, "label": label, **self._who(label), "reason": "no_box",
                       "thr": self.attrib_thr, "attrib_p": None, "p_yes": {}, "attrib_s": 0.0})
            return None
        if scope is not None:              # T106: ask only who is needed: the scoped person (scene rules: every selected person)
            people = {scope: people[scope]}
        t_call = time.perf_counter()
        try:
            try:
                if pre is not None and pre[1] == phrase and pre[2] == frozenset(people):
                    res = pre[0].result(timeout=PREFETCH_WAIT_S)      # T215 (B-A4): sent with the confirm; same errors as a direct call
                else:
                    res = call(end, phrase, people, size)
            except RuntimeError as e:
                if "ring_miss" not in str(e):
                    raise
                self._attrib_wait_ring(end)        # T108: the ring lags the loop by about 1 s: wait for a push, ask once more
                res = call(end, phrase, people, size)
            p = {k: float(v) for k, v in res["p_yes"].items()}
        except Exception as e:  # noqa: BLE001 - off, loading, timeout, error: `hold` vetoes, `open` sends as with outlines
            if "attrib is off" in str(e) and self.attrib_on_error == "open":
                self._attrib_off = True
            return self._attrib_fallback(f"{type(e).__name__}: {e}", label, end)
        rtt = time.perf_counter() - t_call
        s = round(float(res.get("attrib_s") or rtt), 4)
        self.attrib_stats["calls"] += 1
        from secondlook.watch import confirm as C
        ok, who = C.attrib_decision(p, scope, self.attrib_thr)
        if not ok and scope is None and getattr(self, "held", H.OFF).c2_unnamed:
            # T252 (C-2): nobody selected did it, but people who are not selected are in view: send the alert without a name
            seen = getattr(self.focus, "unselected_in_view", None)
            n_other = seen() if seen is not None else 0
            if n_other:
                self.attrib_stats["passed"] += 1
                return {"attrib_p": p, "attrib_s": s, "attrib_rtt_s": round(rtt, 4), "people": [], "unnamed": True,
                        "unselected_in_view": n_other}
        if not ok:
            self.attrib_stats["vetoed"] += 1
            self.emit({"type": "attrib_veto", "t": end, "label": label, **self._who(label),
                       "reason": "low_p" if scope is not None else "none_above_thr", "thr": self.attrib_thr,
                       "attrib_p": p.get(scope) if scope is not None else p, "p_yes": p, "attrib_s": s})
            return None
        self.attrib_stats["passed"] += 1
        out = {"attrib_p": p[scope] if scope is not None else p, "attrib_s": s, "attrib_rtt_s": round(rtt, 4)}
        if scope is None:
            out["people"] = who
        return out

    # ------------------------------------------------------------------ T301: who did it (the proposer's own box)
    def _ground_frames(self, end: float, n: int) -> list[tuple[float, bytes]]:
        """The newest `n` kept frames at or before loop second `end` (within the last 2 s), oldest first."""
        t_end = self.t0 + end + 1e-6
        return [x for x in self.buf.since(t_end - 2.0) if x[0] <= t_end][-n:]

    def _ground_people(self, t_abs: float, jpeg: bytes | None = None) -> tuple[dict, list | None]:
        """{label: tracker box} of the tracker result nearest the frame time `t_abs` (within focus.BOX_MAX_GAP_S); a selected person's
        label is their name ("P1"), anyone else's "track <id>". -> (people, [w, h] or None). T319 (audit F13 C4): [w, h] is the size of
        the frame those boxes were computed on (the tracker's frame of that result), else of the grounded frame `jpeg`; never the newest
        tracker result's size (a camera or resolution change in between scaled the boxes by another frame's size)."""
        if self.tracks is None:
            return {}, None
        trail = self.tracks.trail_since(t_abs - F.BOX_MAX_GAP_S - 0.01)
        near = [(abs(tt - t_abs), tt, pp) for tt, pp in trail if abs(tt - t_abs) <= F.BOX_MAX_GAP_S]
        t_box, persons = min(near, key=lambda x: x[0])[1:] if near else (None, [])
        names = {tid: lb for lb, tid in self.focus.active().items()} if self.focus is not None else {}
        people = {names.get(p.get("id"), f"track {p.get('id')}"): p["box"] for p in persons if p.get("box") is not None}
        sam_box_fn = getattr(self.focus, "_sam_primary_box", None) if self.focus is not None else None
        if callable(sam_box_fn):
            for lb in self.focus.active():
                sb = sam_box_fn(lb, t_abs)
                if sb is not None:
                    people[lb] = sb
        return people, _frame_size(self.tracks, t_box, jpeg)

    def _ground_prefetch(self, label: str, end: float):
        """Alert path item 8 (pipeline): the grounding request `_ground` would make for an alert of `label` at the window ending at `end`,
        sent now (with the confirm) so the proposer engine answers it while the confirm runs. -> (future, phrase, the frames' bytes) or
        None. `_ground` uses it only for the same phrase and the same frames; it emits and decides exactly as without it."""
        try:
            g = getattr(self, "ground_cfg", G.OFF)
            call = getattr(self.be, "ground", None)
            if not self.pipeline or not g.on or call is None:
                return None
            it = next((w for w in self.items if w.label == label), None)
            phrase = rule_phrase(it) if it is not None else ""
            picked = self._ground_frames(end, g.frames)
            if not phrase or not picked:
                return None
            if self._ground_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._ground_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ground-pre")
            jpegs = [j for _, j in picked]
            return self._ground_pool.submit(call, jpegs, phrase), phrase, tuple(jpegs)
        except Exception:  # noqa: BLE001 - `_ground` asks by itself
            return None

    def _ground(self, label: str, end: float, t_event: float | None = None, pre=None) -> dict | None:
        """T301: one grounding call for an alert of `label` about to leave (window ending at loop second `end`; `t_event` = the event
        time when it differs, deterministic media time). -> {} (off, no `ground` on the backend, rule gone, or the event is still open so
        no alert would leave), the alert's fields (`who_box`, `who_label`, `who_iou`, `ground_s`, `ground_status`), or None when the gate
        arm vetoes it (a `ground_veto` event). Every call emits a `ground` event. A failed or malformed answer changes nothing."""
        g = getattr(self, "ground_cfg", G.OFF)
        call = getattr(self.be, "ground", None)
        if not g.on or call is None:
            return {}
        it = next((w for w in self.items if w.label == label), None)
        if it is None:
            return None
        phrase = rule_phrase(it)
        if not phrase:
            return {}
        t_ev = end if t_event is None else t_event
        if not getattr(self, "held", H.OFF).c15_event_by_person and self._event_ongoing(label, t_ev):
            return {}                    # T176: `_emit_alert` will not send it: no call
        scope = None if it.scope == F.EVERYONE else it.scope
        picked = self._ground_frames(end, g.frames)
        boxes: list = []
        err = None
        secs = 0.0
        people, size, t_frame = {}, None, None
        if not picked:
            status = G.NO_FRAME
        else:
            t_frame = picked[-1][0]
            people, size = self._ground_people(t_frame, picked[-1][1])
            t_call = time.perf_counter()
            jpegs = [j for _, j in picked]
            try:
                if pre is not None and not pre[0].cancelled() and pre[1] == phrase and len(pre[2]) == len(jpegs) and all(
                        a is b or a == b for a, b in zip(pre[2], jpegs, strict=True)):
                    boxes = pre[0].result(timeout=PREFETCH_WAIT_S)      # alert path item 8: the same request, sent with the confirm
                else:
                    boxes = call(jpegs, phrase)
                status = G.OK if boxes else G.EMPTY
            except G.GroundParseError as e:
                status, err = G.MALFORMED, str(e)
            except Exception as e:  # noqa: BLE001 - busy, restarting, HTTP error: the alert is not changed
                status, err = G.ERROR, f"{type(e).__name__}: {e}"
            secs = time.perf_counter() - t_call
            if status == G.OK and size is None:
                status = G.NO_SIZE
        if status == G.OK:
            m = G.match([G.to_pixels(b, *size) for b in boxes], people, g.iou)
        else:
            m = {"who_box": None, "who_label": None, "iou": 0.0, "matched": []}
        passed = G.gate_pass(scope, status, m["matched"]) if g.gate else True
        with self._plock:
            st = self.ground_stats
            if picked:
                st["calls"] += 1
                st[G.ERROR if status in (G.ERROR, G.NO_SIZE) else status] += 1
                self.ground_secs.append(secs)
            st["named"] += m["who_label"] is not None
            st["vetoed"] += not passed
        ev = {"type": "ground", "t": t_ev, "label": label, "scope": scope, "status": status, "boxes": boxes,
              "who_box": m["who_box"], "who_label": m["who_label"], "who_iou": m["iou"], "matched": m["matched"],
              "people": people, "size": size, "frame_t": None if t_frame is None else round(t_frame - self.t0, 3),
              "frames": len(picked), "ground_s": round(secs, 4), "gate": g.gate, "passed": passed}
        if err is not None:
            ev["error"] = err
        self.emit(ev)
        if not passed:
            self.emit({"type": "ground_veto", "t": t_ev, "label": label, **self._who(label), "status": status,
                       "who_label": m["who_label"], "matched": m["matched"], "ground_s": round(secs, 4)})
            return None
        if status not in (G.OK, G.EMPTY):
            return {"ground_status": status, "ground_s": round(secs, 4)}
        return {"who_box": m["who_box"], "who_label": m["who_label"], "who_iou": m["iou"], "ground_s": round(secs, 4),
                "ground_status": status}

    def ground_summary(self) -> dict:
        """T301: grounding calls by status, alerts named, gate vetoes, call seconds p50 / p95 (the newest STATS_KEEP calls)."""
        g = getattr(self, "ground_cfg", G.OFF)
        with self._plock:
            secs = sorted(getattr(self, "ground_secs", ()))
            out = {**getattr(self, "ground_stats", {}), "label": g.label, "gate": g.gate, "iou": g.iou}
        out["ground_s_p50"] = secs[len(secs) // 2] if secs else None
        out["ground_s_p95"] = secs[min(len(secs) - 1, math.ceil(0.95 * len(secs)) - 1)] if secs else None
        return out

    # ------------------------------------------------------------------ T109: periodic per-person checks
    def _pc_rule(self, label: str) -> bool:
        """Is `label` a person rule decided by the periodic BAC-4B check (not by the window path)?"""
        if self.person_check != "periodic" or self.attrib != "bac" or self.focus is None:
            return False
        # an absence rule ("P1 left the frame") is decided by the tracker in the window path: the periodic check asks only people
        # with a box, so it never asked about the person who had left and the rule never fired
        # a scoped rule with no person verb phrase ("the camera pans to the ocean", routed to a picked person) cannot be asked of
        # one person: the periodic check would send an empty phrase and the rule would never fire; the window path decides it
        return any(w.label == label and w.scope != F.EVERYONE and not is_tracker_rule(w) and rule_phrase(w) for w in self.items)

    def _scored(self, label: str) -> bool:
        """T111: does the window path (Qwen, then the confirm) score this rule? Not a periodic person rule without shadow."""
        return self.person_shadow or not self._pc_rule(label)

    def _pc_end(self) -> float | None:
        """Window end of a check: the newest frame the ring acknowledged (loop seconds)."""
        pusher = getattr(self.confirm, "pusher", None)
        if pusher is not None:
            return pusher.until
        last = self.buf.last_time()
        return None if last is None else min(self._rel(), last - self.t0)

    def person_check_tick(self) -> None:
        """One request per (person, phrase) of the person rules every `person_check_s`; a person whose previous request is
        still out is skipped (`person_check_skipped`); a person with no box in the window is not asked."""
        if self.person_check != "periodic" or self.attrib != "bac" or self.focus is None or self._attrib_off:
            return
        if self.cfg.stale_s is not None:       # T242 (C-8): the stream stopped: the same frames would be asked again ("still doing it")
            newest = self.buf.last_time()
            if newest is None or self.clock.now() - newest > self.cfg.stale_s:
                return
        now = self._rel()
        if self._pc_next is None:
            self._pc_next = now
        if now < self._pc_next:
            return
        with self.lock:
            rules = [w for w in self.items if w.scope != F.EVERYONE and not is_tracker_rule(w)      # absence, zone: the tracker (window path)
                     and rule_phrase(w) and self._in_hours(w)]                                   # no person phrase: window path
        period = self.person_check_s
        if getattr(self, "held", H.OFF).c44_adaptive:      # T252 (C-44): the period follows the GPU share of the checks
            period = H.check_period(max(1, len({(w.scope, rule_phrase(w)) for w in rules})), self.person_check_s)
        self._pc_next = max(self._pc_next + period, now)
        with self._plock:        # T215 (B-A12): pruned in place under the lock the workers use (a replaced dict lost their writes)
            for k in [k for k in self._pc_state if not any(w.label == k for w in rules)]:
                del self._pc_state[k]
        groups: dict[tuple, list] = {}
        for w in rules:
            groups.setdefault((w.scope, rule_phrase(w)), []).append(w.label)
        if not groups:
            self._pc_last_end.clear()
            return
        for k in [k for k in self._pc_last_end if k not in groups]:
            del self._pc_last_end[k]
        end = self._pc_end()
        if end is None:
            return
        start = self._pc_start(end)
        if end - start < ATTRIB_MIN_S:          # T113: the first seconds of a run: too little in the server ring yet
            self.pc_stats["short"] += 1
            return
        people, size = self.focus.attrib_tracks(self.t0, end)
        call = getattr(getattr(self.confirm, "backend", None), "attrib", None)
        if call is None:
            return
        if self._pc_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pc_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="person-check")
        for (scope, phrase), labels in groups.items():
            fut = self._pc_inflight.get((scope, phrase))
            if fut is not None and not fut.done():
                self.pc_stats["skipped"] += 1
                self.emit({"type": "person_check_skipped", "t": now, "person": scope, "rule": labels[0], "phrase": phrase})
                continue
            if scope not in people:
                continue
            last_end = self._pc_last_end.get((scope, phrase))
            if last_end is not None and end <= last_end:
                self.pc_stats["unmoved_end"] += 1
                self.drop_stats["unmoved_end"] += 1
                continue
            self._pc_last_end[(scope, phrase)] = end
            self._pc_inflight[(scope, phrase)] = self._pc_pool.submit(
                self._pc_request, call, now, end, scope, phrase, labels, {scope: people[scope]}, size)

    def _pc_start(self, end: float) -> float:
        """T113: start of the periodic check window: `end` minus the 4 s span, clamped to the oldest frame this client has
        stored (loop seconds, never below 0). The attrib request carries only `end`; the server derives the span."""
        first = getattr(self.buf, "first_t", None)
        oldest = 0.0 if first is None else max(0.0, first - self.t0)
        return max(oldest, end - ATTRIB_SPAN_S)

    def _pc_request(self, call, t: float, end: float, scope: str, phrase: str, labels: list[str], people: dict, size,
                    media: float | None = None) -> None:
        """`media` (T172, deterministic mode): the media time of the check; it is asked again when it fails and its events
        carry media time."""
        for attempt in range(1 if media is None else DET_RETRIES):
            try:
                p, res, s, parts = self._pc_score(call, end, phrase, scope, people, size, media is not None)
                break
            except Exception as e:  # noqa: BLE001 - a failed check is logged; the next tick asks again
                if media is not None and attempt < DET_RETRIES - 1:
                    self.emit({"type": "person_check_retry", "t": media, "person": scope, "attempt": attempt + 1,
                               "error": f"{type(e).__name__}: {e}"})
                    self.clock.sleep(0.5)
                    continue
                self.pc_stats["errors"] += 1
                self._attrib_fallback(f"{type(e).__name__}: {e}")
                return
        s = round(s, 4)
        if p is None:     # T343 (F04 C2b): unknown (too few frames, skipped): not a below check, no re-arm, no alert, no event
            reason = (res or {}).get("unknown") or "skipped"
            with self._plock:
                self.pc_stats["unknown"] += 1
            for label in labels:
                if self._rule_exists(label):
                    self.emit({"type": "person_check_unknown", "t": t if media is None else media,
                               "t_end": end if media is None else media, "person": scope, "rule": label, "reason": reason,
                               "attrib_s": s})
            return
        src = "tracker"
        sam = getattr(self.focus, "_sam_primary_box", None)
        if sam is not None:
            try:
                src = "sam" if sam(scope, self.t0 + end) is not None else "tracker"
            except Exception:  # noqa: BLE001 - the label is informative only
                src = "tracker"
        for label in labels:
            if not self._rule_exists(label):
                continue                 # T215 (B-A12): the rule was removed while its check was out: no state, no event, no alert
            fire = self._pc_decide(label, end, p)
            with self._plock:
                self.pc_stats["checks"] += 1
                extra = {"clamped": True, "span_s": round(float(res.get("span_s") or 0.0), 3)} if res.get("clamped") else {}
                if len(parts) > 1:                  # T175: --pc-smooth: the instants that were averaged, newest first
                    extra["p_parts"] = [round(x, 4) for x in parts]
                if media is not None:               # T175: the boxes the check sent (rows [t, x1, y1, x2, y2]); the crops follow from them
                    extra["boxes"] = people.get(scope)
                self.emit({"type": "person_check", "t": t if media is None else media, "t_end": end if media is None else media,
                           "person": scope, "rule": label, "p_yes": round(p, 4), "attrib_s": s, "box_src": src, **extra})
            # T176: the action goes on: an open event grows (the time base of the alert's `t`); T343: also when the check fires
            # (rearm_mode "after_alert"): `event_update`, no new alert. A new alert only once the event has closed.
            if p >= self.attrib_thr and self._event_seen(label, end if media is None else media, p):
                continue
            if fire:
                self._pc_alert(label, scope, end, p, s, media)

    def _pc_call(self, call, end: float, phrase: str, people: dict, size) -> dict:
        """One attribution request ending at loop second `end`; after a ring_miss it waits for the next push acknowledgement and asks once more.
        T343 (F04 C2b): a `track_short` answer (no person had enough covered frames) is not an error: every person of the request
        is returned as skipped (unknown)."""
        try:
            try:
                return call(end, phrase, people, size)
            except RuntimeError as e:
                if "ring_miss" not in str(e):
                    raise
                self._attrib_wait_ring(end)
                return call(end, phrase, people, size)
        except RuntimeError as e:
            if "track_short" not in str(e):
                raise
            return {"p_yes": {}, "skipped": list(people), "unknown": "track_short", "attrib_s": 0.0}

    def _pc_score(self, call, end: float, phrase: str, scope: str, people: dict, size, causal: bool) -> tuple[float, dict, float, list]:
        """T175: p_yes of `scope` at a check ending at `end` -> (p, the answer of the request at `end`, server seconds, [p of each
        instant, newest first]). K = `pc_smooth` instants end, end - 1/K, ... (spread over the last SMOOTH_SPAN_S seconds), each
        with its own 4 s window and the boxes of that window (`attrib_tracks`, `causal` = only rows up to the instant); p is
        their mean. K = 1: the one request of before. An instant too early for a window (< ATTRIB_MIN_S of frames) is left out.
        T343 (F04 C2b): an instant where `scope` was skipped (too few covered frames, `track_short`) is unknown and left out too, not
        read as p = 0; when every instant is unknown, p is None."""
        k = self.pc_smooth
        parts: list[float] = []
        secs, first = 0.0, None
        for j in range(k):
            e = end - j * SMOOTH_SPAN_S / k
            ppl, sz = people, size
            if j:
                if e - self._pc_start(e) < ATTRIB_MIN_S:
                    continue
                got, sz2 = self.focus.attrib_tracks(self.t0, e, causal=causal)
                if scope in got:
                    ppl, sz = {scope: got[scope]}, sz2 or size
            t_call = time.perf_counter()
            res = self._pc_call(call, e, phrase, ppl, sz)
            secs += float(res.get("attrib_s") or time.perf_counter() - t_call)
            first = res if first is None else first
            if scope in (res.get("skipped") or ()):
                continue
            parts.append(float(res["p_yes"][scope]))      # a reply without `scope` (not skipped) stays an error (KeyError)
        return (sum(parts) / len(parts) if parts else None), first, secs, parts

    def _pc_decide(self, label: str, end: float, p: float) -> bool:
        """Alert at p >= attrib_thr; once per event: re-armed after p stayed below the threshold for `rearm_s`. T175: the state is
        per `label`, and a label of a person rule is "<rule> (<person>)" (`_scope_plan`), so it is per (rule, person): another
        person's alert never disarms it; only this person's own alert does, until p has stayed below the threshold for `rearm_s`."""
        hd = getattr(self, "held", H.OFF)
        with self._plock:
            st = self._pc_state.setdefault(label, {"armed": True, "below_t": None})
            gap = getattr(self, "event_gap_s", None)      # T176: the live event gap, else rearm_s
            gap_s = self.rearm_s if gap is None else gap
            last = st.get("last_t")
            st["last_t"] = end
            if hd.c9_gap_rearm and last is not None and end - last > gap_s:
                st["armed"], st["below_t"] = True, None   # T252 (C-9): away longer than the event gap: a new event
            if p >= self.attrib_thr:
                st["below_t"] = None
                # T252 (C-14): checks at or above the threshold in a row (a check more than 1.5 periods after the previous breaks it)
                if hd.c14_two_checks:
                    near = last is not None and end - last <= 1.5 * self.person_check_s
                    st["hits"] = st.get("hits", 0) + 1 if near else 1
                    if st["hits"] < 2:
                        return False
                fire = st["armed"] or getattr(self, "rearm_mode", "below") == "after_alert"
                gap_min = getattr(self, "min_alert_gap_s", 0.0)
                if fire and gap_min > 0 and st.get("alert_t") is not None and end - st["alert_t"] < gap_min:
                    return False                          # T262: too soon after this label's last alert (stays armed)
                st["armed"] = False
                if fire:
                    st["alert_t"] = end
                return fire
            st["hits"] = 0
            if not st["armed"]:
                if st["below_t"] is None:
                    st["below_t"] = end
                if end - st["below_t"] >= gap_s:
                    st["armed"], st["below_t"] = True, None
            return False

    def _rule_exists(self, label: str) -> bool:
        """T215 (B-A12): False once the rule was removed from the watch list (a check of it may still be out)."""
        with self.lock:
            return label not in self._removed

    def _pc_alert(self, label: str, scope: str, end: float, p: float, s: float, media: float | None = None) -> None:
        from secondlook.watch import confirm as C
        if not self._rule_exists(label):
            return                       # T215 (B-A12): the rule was removed while the check was out
        who = self._ground(label, end, media)       # T301
        if who is None:
            with self._plock:            # T301: vetoed by the gate: the rule stays armed (no alert left), the next check may alert
                st = self._pc_state.get(label)
                if st is not None:
                    st["armed"] = True
            return
        try:
            frames, _ = C.pick_frames(self.buf, self.t0, end)
        except Exception:  # noqa: BLE001 - only the sentence needs them
            frames = []
        win = {"end": end, "frames": frames, "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
        with self._plock:
            self._wins[end] = win
            while len(self._wins) > MAX_SENTENCE_WINDOWS:
                self._wins.pop(next(iter(self._wins)))
        newest = self._newest_at(self.t0 + float(end))      # L1: the newest stored frame the check could have seen
        info = self._frame_info(newest) if newest is not None else {}
        extra = {"sentence": None, "t_window_end": self._rel(), "_win": win,
                 "_tick": {"tick_start": None, "end_sched": None,
                           "frame_newest_capture": round((newest - self.t0) if newest is not None else float(end), 4),
                           "frame_newest_recv": None if info.get("recv") is None else round(info["recv"] - self.t0, 4),
                           "frame_capture_ms": info.get("capture_ms"), "frame_seq": info.get("seq"),
                           "proposer_done": None, "submit": None, "check": "person_check"}}
        if self._emit_alert({"t": end if media is None else media, "label": label, "p_yes": p, **self._who(label),
                             "attrib_p": p, "attrib_s": s, "source": "person_check", **who}, extra):
            with self._plock:            # T343: only an alert that was emitted counts (not one the event layer dropped)
                self.pc_stats["alerts"] += 1
                self._count(scope, "alerts")

    def _newest_at(self, t_abs: float) -> float | None:
        """L1: the capture time of the newest stored frame at or before `t_abs` (a frame stored after the check's end was not in it);
        None when unknown."""
        try:
            got = pick_timed(self.buf, [t_abs])
            t = got[0][0] if got else None
            if t is not None and t > t_abs:
                since = getattr(self.buf, "since", None)
                older = [x for x, _j in since(float("-inf")) if x <= t_abs] if since is not None else []
                t = max(older) if older else None
            return t
        except Exception:  # noqa: BLE001 - timing never stops an alert
            return None

    def _pc_loop(self, stop: threading.Event) -> None:
        if self.deterministic:
            self._det_loop(stop)
            return
        while not stop.wait(0.05):
            try:
                self.person_check_tick()
            except Exception as e:  # noqa: BLE001 - never kill the loop
                self.emit({"type": "person_check_error", "t": self._rel(), "error": f"{type(e).__name__}: {e}"})

    # ------------------------------------------------------------------ T172: deterministic periodic checks
    def _det_off(self) -> float | None:
        """Loop seconds of the first frame (loop time = media time + this); None before the first frame."""
        first = self.buf.first_t
        return None if first is None else first - self.t0

    def _det_loop(self, stop: threading.Event) -> None:
        """One thread, one check at a time, in grid order. After the run is over (`_det_final`) what is still due is checked
        (up to the newest frame), then the thread ends."""
        while not stop.is_set():
            try:
                did = self.det_step(self._det_final.is_set())
            except Exception as e:  # noqa: BLE001 - never kill the loop
                self.emit({"type": "person_check_error", "t": self._rel(), "error": f"{type(e).__name__}: {e}"})
                did = False
                if self._det_final.is_set():
                    return
            if not did:
                if self._det_final.is_set():
                    return
                stop.wait(0.05)

    def _det_wait(self, cond: Callable[[], bool], max_s: float) -> bool:
        """Poll `cond` until true or `max_s` seconds; the answer."""
        t = time.perf_counter()
        while not cond():
            if time.perf_counter() - t > max_s:
                return False
            time.sleep(0.02)
        return True

    def det_step(self, final: bool = False) -> bool:
        """T172: run the next grid check if it is due; True when one was done (or passed over). The check at grid index k asks
        BAC-4B about media time k * person_check_s: due when the buffer holds a frame DET_MARGIN_S later (`final`: T290, within
        one kept-frame interval after the newest frame, `det_due`), run when the ring and the tracker / SAM hold the frames up
        to it (or up to the newest frame). Every person rule whose first
        check index has been reached is asked, one request at a time; none is skipped for a slow answer."""
        if self.person_check != "periodic" or self.attrib != "bac" or self.focus is None or self._attrib_off:
            return False
        off, last = self._det_off(), self.buf.last_time()
        if off is None or last is None:
            return False
        with self.lock:
            rules = [w for w in self.items if w.scope != F.EVERYONE]
        if not rules:
            return False
        if self._det_k is None:
            self._det_k = max(math.ceil(ATTRIB_MIN_S / self.person_check_s - 1e-9), 1)
        k = self._det_k
        m = det_grid_time(k, self.person_check_s)
        newest = last - self.buf.first_t
        if not det_due(m, newest, final, self.buf.kept_gap() if final else 0.0):       # T290: the end-of-stream rule
            return False
        # every instruction that arrived early enough to be due at this check has been applied (planning time is wall time)
        with self._det_lock:
            n_need = self._det_base + sum(a - self.buf.first_t + DET_SETTLE_S <= m + 1e-9 for a in self._det_sub)
        if not self._det_wait(lambda: (final and self._apply_pending(), self._det_done >= n_need)[1], DET_WAIT_S):
            self.emit({"type": "det_wait_timeout", "t": m, "what": "instructions"})
        with self.lock:
            rules = [w for w in self.items if w.scope != F.EVERYONE]
        self._det_k = k + 1
        end = m + off                                   # loop seconds of the check (the ring and the server use loop time)
        due = [w for w in rules if self._det_first.get(w.label, k) <= k]
        pusher = getattr(self.confirm, "pusher", None)
        need = (newest if final else m + DET_MARGIN_S) + off
        if pusher is not None and not self._det_wait(lambda: pusher.until is not None and pusher.until >= need - 1e-6, DET_WAIT_S):
            self.emit({"type": "det_wait_timeout", "t": m, "what": "ring", "until": pusher.until, "need": need})
        ready_at = self.t0 + min(end, newest + off)     # T290: a check past the newest frame (end of stream) waits for that frame
        if not self._det_wait(lambda: self.focus.det_ready(ready_at), DET_READY_WAIT_S):
            self.emit({"type": "det_wait_timeout", "t": m, "what": "tracker_or_sam"})
        groups: dict[tuple, list] = {}
        for w in due:
            groups.setdefault((w.scope, rule_phrase(w)), []).append(w.label)
        if not groups:
            return True
        people, size = self.focus.attrib_tracks(self.t0, end, causal=True)
        call = getattr(getattr(self.confirm, "backend", None), "attrib", None)
        if call is None:
            return True
        for (scope, phrase), labels in groups.items():
            if scope in people:
                self._pc_request(call, m, end, scope, phrase, labels, {scope: people[scope]}, size, media=m)
        return True

    def _attrib_wait_ring(self, end: float) -> None:
        """T108: until the ring holds frames up to `end` (the next push acknowledgement), at most ATTRIB_RETRY_WAIT_S."""
        pusher = getattr(self.confirm, "pusher", None)
        if pusher is not None:
            pusher.wait_ack(end, lag_s=0.0, max_s=ATTRIB_RETRY_WAIT_S)

    @staticmethod
    def _attrib_kind(why: str) -> str:
        for key, kind in (("ring_miss", "ring_miss"), ("is loading", "loading"), ("is off", "off"),
                          ("TimeoutError", "timeout"), ("no attribution", "no_attribution")):
            if key in why:
                return kind
        return "error"

    def _attrib_fallback(self, why: str, label: str | None = None, end: float | None = None) -> dict | None:
        """The server could not attribute: log it; then `open` -> {} (the alert goes unattributed), `hold` -> None (vetoed)."""
        self.attrib_stats["fallbacks"] += 1
        self.emit({"type": "attrib_fallback", "t": self._rel(), "reason": why, "kind": self._attrib_kind(why)})
        if self.attrib_on_error == "open" or label is None:
            return {}
        self.attrib_stats["vetoed"] += 1
        self.emit({"type": "attrib_veto", "t": end, "label": label, **self._who(label), "reason": "attrib_error",
                   "thr": self.attrib_thr, "attrib_p": None, "p_yes": {}, "attrib_s": 0.0})
        return None

    def sentence_step(self, end_sched: float) -> float:
        """Write the sentence of the oldest window with an emitted alert, if the skip rule allows; seconds spent."""
        if self.sentence_mode == "off":
            return 0.0
        with self._plock:
            win = next((w for w in self._sentence_q if not w["ready"]), None)
            if win is None:
                return 0.0
            self._sentence_q.remove(win)
        step = max(self.cfg.step_s, A.STEP_S)      # L2: at a faster step the sentence keeps the 2 s allowance
        late = self._rel() + self.sentence_est - (end_sched + step)
        if late > step:
            win["skipped"] = f"would delay the next window by {late:.1f}s (> one step)"
            with self._plock:
                win["ready"] = True
            self.emit({"type": "alert_sentence_skipped", "t": win["end"], "labels": list(win["labels"]),
                       "reason": win["skipped"]})
            return 0.0
        t = self.clock.now()
        sentence = None
        try:
            sentence = self.be.describe(win["frames"]) or None
        except Exception as e:  # noqa: BLE001
            win["skipped"] = f"sentence call failed: {type(e).__name__}"
        spent = self.clock.now() - t
        self.sentence_est = spent or self.sentence_est
        with self._plock:
            win["sentence"], win["ready"] = sentence, True
            self._flush_sentence(win)
        return spent

    def _emit_alert(self, base: dict, extra: dict, **more) -> bool:
        """Emit an alert with its timing; queue its window's sentence job (the alert is out, so the sentence is wanted).
        -> True when the alert was emitted (False: inside an ongoing event, or a C-6 quiet `alert_quiet`)."""
        win = extra["_win"]
        stamps = more.pop("_stamps", None) or {}
        hd = getattr(self, "held", H.OFF)
        label = base["label"]
        it = self._item(label)
        if self._unwatched_now(it):      # snoozed or out of its hours while its check was out: no alert, no push
            return False
        if it is not None and it.due_at:      # a deadline rule: the action happened in time, so no alert; the rule is done
            if it.due_at > 0:
                it.due_at = -1.0      # met: `_check_deadlines` removes it
                who = base.get("person") or (it.scope if it.scope != F.EVERYONE else "")
                self.emit({"type": "deadline_met", "t": self._rel(), "label": label, "person": who or None,
                           "say": f"{who + ': ' if who else ''}{label}, in time. No alert."})
            return False
        # UI redesign section 4: the rule's level and the certainty words of the gate this alert passed, so every client says the same
        base = {**base, "level": it.alert_level() if it is not None else SENS.default_level(label),
                "certainty": SENS.certainty(more.get("confirm"))}
        if not base.get("person"):
            people = base.get("people")
            if isinstance(people, (list, tuple)) and len(people) == 1:
                base = {**base, "person": people[0]}
            elif not people and base.get("who_label"):
                base = {**base, "person": base["who_label"]}
        # T252 (C-15): a scene rule's event keyed by the people its attribution named (off: by the rule)
        key = H.event_key(label, base.get("people")) if hd.c15_event_by_person else label
        with self._plock:
            if self._event_ongoing(key, base["t"]):      # T176: the event of this rule and person is still going
                return False
            self._event_open(key, base["t"])
            last = self._last_alert.get(label)
            if hd.c6_quiet_s > 0 and last is not None and 0 <= base["t"] - last < hd.c6_quiet_s:
                # T252 (C-6): inside the rule's quiet period: shown as "still happening", not an alert (no sentence, not spoken)
                self.emit({"type": "alert_quiet", **base, "quiet_s": hd.c6_quiet_s, "since_alert_s": round(base["t"] - last, 3),
                           "t_emit": self._rel()})
                return False
            self._last_alert[label] = base["t"]
            now = self._rel()
            body = {k: v for k, v in extra.items() if not k.startswith("_")}
            # mono_to_wall only on the real clock (loop seconds are then time.monotonic() - t0); a test clock has no wall time
            wall = time.time() - time.monotonic() + self.t0 + now if isinstance(self.clock, RealClock) else None
            timing = alert_timing(extra.get("_tick"), stamps, now, wall)
            lat = {} if timing.get("frame_newest_capture") is None else {
                "capture_to_emit_s": round(now - timing["frame_newest_capture"], 4)}
            for k in ("frame_capture_ms", "frame_seq"):      # L1: the camera's own clock value (and seq) of the newest frame used
                if timing.get(k) is not None:
                    lat[k] = timing[k]
            self.emit({"type": "alert", **base, **body, **more, "t_emit": now, "timing": timing, **lat})
            self.emit_delays.append(now - extra["t_window_end"])
            if "waited_warmup_s" in more.get("confirm", {}):
                self.warm_delays.append(now - extra["t_window_end"])
            win["labels"].append(base["label"])
            if not win["queued"] and not win["ready"]:
                win["queued"] = True
                self._sentence_q.append(win)
                while len(self._sentence_q) > MAX_SENTENCE_WINDOWS:      # T242 (C-7): the oldest waiting sentence is given up
                    old = self._sentence_q.pop(0)
                    old["ready"], old["skipped"] = True, "too many sentences waiting"
                    self.emit({"type": "alert_sentence_skipped", "t": old["end"], "labels": list(old["labels"]),
                               "reason": old["skipped"]})
            self._flush_sentence(win)
        return True

    def _unwatched_now(self, it: WatchItem | None) -> bool:
        """An alert of the rule `it` about to leave is dropped when the rule is snoozed (`drop_stats["paused"]`) or out of its hours
        (`drop_stats["off_hours"]`) now: its confirm or check may answer after either began."""
        if it is None:
            return False
        wall = time.time()
        if it.paused_until > wall:
            self._bump(self.drop_stats, "paused")
            return True
        if not self._in_hours(it, wall):
            self._bump(self.drop_stats, "off_hours")
            return True
        return False

    def _flush_sentence(self, win: dict) -> None:
        """Send `alert_sentence` for the emitted alerts of a window that have not had it yet (needs _plock)."""
        if not win["ready"] or not win["sentence"]:
            return
        new = [lb for lb in win["labels"] if lb not in win["sent"]]
        if new:
            win["sent"].update(new)
            self.emit({"type": "alert_sentence", "t": win["end"], "labels": new, "sentence": win["sentence"],
                       "t_emit": self._rel()})

    # ------------------------------------------------------------------ T67: direction confirmer
    def _announce(self, items, end: float) -> bool:
        """T73: a tick with a watch the confirmer may be asked about tells it to encode its window in advance. Scope
        "direction": a watch that has an opposite; scope "all" (T76): any watch at all. -> True when the window was announced."""
        announce = getattr(self.confirm, "announce", None)
        if announce is None:
            return False
        from secondlook.watch import confirm as C
        if (self.scope == "all" and items) or any(
                C.find_opposite(it.label, items, self.confirm.pairs) is not None for it in items):
            announce(end)
            return True
        return False

    def _hold(self, frames, alerts, end: float, extra: dict) -> set[str]:
        """Held alerts are not emitted. ONE request per window goes to the confirmer with the last 4 s of frames: two
        questions per pair (its two sides) and, scope "all", one question (the item's own) per item without an opposite.
        A newer entry for the same pair or item replaces the older one. Speculative confirm: when this window's speculative job
        asked every question of these entries on the same frames, it becomes the window's request (`_spec_take`), nothing is submitted."""
        from secondlook.watch import confirm as C
        entries, questions = self._hold_entries(alerts)
        if not entries:
            return set()
        jpegs, times = C.pick_frames(self.buf, self.t0, end)
        if not jpegs:                             # T219: no frame to confirm on (the buffer was just cleared): the error path decides
            pend = {"end": end, "sent_at": self.clock.now(), "extra": extra, "warming": False, "attrib": {}}
            for e in entries:
                self._finish_entry(e, pend, None, "no frames to confirm on", "error")
            return {lb for e in entries for lb, _p in e["alerts"]}
        pre = {}                                  # T215 (B-A4): BAC requests go out with the confirm, not after its answer
        for e in entries:
            for lb, _p in e["alerts"]:
                got = self._attrib_prefetch(lb, end)
                if got is not None:
                    pre[lb] = got
        spec = None
        with self._plock:
            spec = self._spec_take(end, entries, questions, jpegs, times) if self._spec else None
            if spec is None:
                self._seq += 1
                token = self._seq
            else:
                token = spec["token"]
                extra = {**extra, "t_submit": spec["t_rel"], "_tick": {**(extra.get("_tick") or {}), "submit": spec["t_rel"],
                                                                        "spec": round(spec["t_rel"] - extra["t_window_end"], 4)}}
            for e in entries:
                old = self._latest.get(e["key"])
                op = self.pending.get(old) if old is not None else None
                if op is not None:
                    for x in op["entries"]:
                        if x["key"] == e["key"]:
                            self._finish_entry(x, op, None, None, "superseded")
                self._latest[e["key"]] = token
            if spec is None:
                t_sub = self._rel()               # L1: the real submit
                extra = {**extra, "t_submit": t_sub, "_tick": {**(extra.get("_tick") or {}), "submit": t_sub}}
                self.pending[token] = {"entries": entries, "end": end, "sent_at": self.clock.now(), "extra": extra,
                                       "warming": bool(getattr(self.confirm, "warming", False)), "attrib": pre,
                                       "epoch": self._session_epoch}
                self.confirm.submit(token, token, jpegs, times, questions,
                                    end=end if getattr(self.confirm, "pusher", None) is not None else None)
            else:                                 # the job is already out (its answer may be in): sent_at is its real submit
                self.pending[token] = {"entries": entries, "end": end, "sent_at": spec["sent_at"], "extra": extra,
                                       "warming": spec["warming"], "attrib": pre, "epoch": self._session_epoch, "spec": True,
                                       "spec_job": (spec["questions"], spec["jpegs"], spec["times"])}
                if "want_window" in spec:
                    self.pending[token]["spec_window"] = spec["want_window"]
                if spec.get("t_ans") is not None:
                    self.pending[token]["t_answer"] = spec["t_ans"]
            for e in entries:
                self.confirm_stats["held"] += len(e["alerts"])
                self.scope_stats[e["scope"]]["held"] += len(e["alerts"])
        if spec is not None and spec["ans"] is not None:
            self._spec_redeliver(token, *spec["ans"])      # answered before the proposer finished: acted on as a fresh answer
        sup, gro = {}, {}                         # alert path item 3: the suppression embeddings start now, after the submit
        for e in entries:
            for lb, _p in e["alerts"]:
                got = self._suppress_prefetch(lb, end)
                if got is not None:
                    sup[lb] = got
                got = self._ground_prefetch(lb, end)      # item 8 (pipeline only)
                if got is not None:
                    gro[lb] = got
        if sup or gro:
            with self._plock:                     # an answer that was already taken finishes without them (the check embeds then)
                pend = self.pending.get(token)
                if pend is not None:
                    pend.update({k: v for k, v in (("suppress", sup), ("ground", gro)) if v})
        return {lb for e in entries for lb, _p in e["alerts"]}

    def _hold_entries(self, alerts) -> tuple[list[dict], list[str]]:
        """The entries and the question list of `_hold`'s request for `alerts` [(item, proposer p)] (speculative confirm: also the
        speculative request, with p None)."""
        from secondlook.watch import confirm as C
        items = list(self.items)
        questions: list[str] = []

        def qi(q: str) -> int:
            if q not in questions:
                questions.append(q)
            return questions.index(q)
        groups: dict = {}
        singles = []
        for it, p in alerts:
            opp = None if it.scope != F.EVERYONE else C.find_opposite(it.label, items, self.confirm.pairs)
            if opp is not None:
                groups.setdefault(opp.key, []).append((it, p, opp))
            elif self.scope == "all":
                singles.append((it, p))
        entries = []
        for key, grp in groups.items():
            labels = {}
            for it, _p, opp in grp:
                labels[opp.x_side] = it.label
                labels["b" if opp.x_side == "f" else "f"] = opp.y_label
            names = self.confirm.pairs[key]
            entries.append({"key": key, "labels": labels, "alerts": [(it.label, p) for it, p, _ in grp], "scope": "direction",
                            "qi": {"f": qi(C.yes_no_question(names["f"])), "b": qi(C.yes_no_question(names["b"]))}})
        for it, p in singles:
            entries.append({"key": ("s", it.label), "labels": None, "alerts": [(it.label, p)], "scope": "single",
                            "qi": qi(it.question)})
        return entries, questions

    # ------------------------------------------------------------------ speculative confirm (LV_SPEC_CONFIRM)
    def _spec_submit(self, items, end: float) -> None:
        """Before the proposer: the confirm `_hold` would send for this window end if every scored scene or person rule that is armed
        and whose newest proposer read had p_yes >= `spec_p` were a candidate (same frames, questions, opposite pairs and grouping).
        The job is not pending (no `_latest`, no stats but `spec_sent`): `_hold` adopts it (`_spec_take`) or `_spec_drop` drops it."""
        from secondlook.watch import confirm as C
        self._spec_drop()                         # a window that ended early (an error) left its job
        likely = [(it, None) for it in items
                  if self._scored(it.label) and not is_tracker_rule(it)
                  and it.label not in self._disarmed and self._last_p.get(it.label, 0.0) >= self.spec_p]
        if not likely:
            return
        entries, questions = self._hold_entries(likely)
        if not entries:
            return
        jpegs, times = C.pick_frames(self.buf, self.t0, end)
        if not jpegs:
            return
        with self._plock:
            self._seq += 1
            token = self._seq
            self._spec[token] = {"token": token, "end": end, "keys": {e["key"] for e in entries}, "questions": list(questions),
                                 "jpegs": jpegs, "times": times, "sent_at": self.clock.now(), "t_rel": self._rel(),
                                 "warming": bool(getattr(self.confirm, "warming", False)), "epoch": self._session_epoch,
                                 "ans": None}
            self.spec_stats["spec_sent"] += 1
            kw = {"end": end if getattr(self.confirm, "pusher", None) is not None else None}
            if "speculative" in inspect.signature(self.confirm.submit).parameters:      # ranks below real jobs (confirm side, R6 item 2)
                kw["speculative"] = True
            self.confirm.submit(token, token, jpegs, times, questions, **kw)

    def _spec_take(self, end: float, entries: list[dict], questions: list[str], jpegs, times) -> dict | None:
        """(under `_plock`) `_hold`'s request for `entries` is this window's speculative job when the job was asked for the same end,
        session and frames and holds every entry and question: -> the job (out of `_spec`; the entries' question indices now point
        into its question list), else None (today's path; the job is dropped). All or nothing: one request per window, as before."""
        spec = None
        for tok, rec in list(self._spec.items()):
            if rec["end"] == end and rec["epoch"] == self._session_epoch and spec is None:
                spec = rec
            else:
                self._spec.pop(tok)
                self.spec_stats["spec_wasted"] += 1
        if spec is None:
            return None
        sq = spec["questions"]
        ok = (all(e["key"] in spec["keys"] for e in entries) and all(q in sq for q in questions)
              and spec["times"] == times and spec["jpegs"] == jpegs)
        want = self._spec_want(end)
        if ok and want is not False:      # a pusher: the job is the window's request only when it was scored on window_for(end)
            if want is None or (spec["ans"] is not None and not same_window(spec["ans"][0], want)):
                ok = False
            else:
                spec["want_window"] = want        # an answer still out is checked when it arrives (`poll_confirms`)
        self._spec.pop(spec["token"])
        if not ok:
            self.spec_stats["spec_wasted"] += 1
            return None
        for e in entries:
            e["qi"] = ({sd: sq.index(questions[i]) for sd, i in e["qi"].items()} if isinstance(e["qi"], dict)
                       else sq.index(questions[e["qi"]]))
        self.spec_stats["spec_used"] += 1
        adopt = getattr(self.confirm, "adopt", None)
        if adopt is not None:
            adopt(spec["token"])          # the job is this window's real request now: ranked and kept as one
        return spec

    def _spec_want(self, end: float):
        """The server window `_hold` would have its confirm scored on for `end` (the confirmer's `window_for(end)` now), None when
        it has none, or False for a confirmer without a pusher (the frames go inline; the client frames decide)."""
        if getattr(self.confirm, "pusher", None) is None or not hasattr(self.confirm, "window_for"):
            return False
        try:
            w = self.confirm.window_for(end)
        except Exception:  # noqa: BLE001 - unknown: resubmit
            return None
        return None if w is None else (float(w[0]), float(w[1]))

    def _spec_resubmit(self, token, pend: dict) -> None:
        """(under `_plock`) An adopted speculative job whose answer was not scored on the window `_hold` wanted: the same request goes
        out again as a normal confirm (a new token in place of the old one), so the alert is decided on the wanted window."""
        self._seq += 1
        tok = self._seq
        qs, jpegs, times = pend["spec_job"]
        new = {k: v for k, v in pend.items() if k not in ("spec", "spec_window", "spec_job", "t_answer")}
        t_sub = self._rel()
        new["sent_at"] = self.clock.now()
        new["extra"] = {**pend["extra"], "t_submit": t_sub, "_tick": {**(pend["extra"].get("_tick") or {}), "submit": t_sub}}
        for e in new["entries"]:
            if self._latest.get(e["key"]) == token:
                self._latest[e["key"]] = tok
        self.pending[tok] = new
        self.spec_stats["spec_resubmit"] = self.spec_stats.get("spec_resubmit", 0) + 1
        self.confirm.submit(tok, tok, jpegs, times, qs, end=pend["end"])

    def _spec_drop(self) -> None:
        """Drop the speculative jobs no candidate took: no event, no stat but `spec_wasted`; a job not yet sent is skipped by the
        confirmer (`_token_live` is False), a late answer is ignored by `poll_confirms`."""
        with self._plock:
            self.spec_stats["spec_wasted"] += len(self._spec)
            self._spec.clear()

    def _spec_redeliver(self, token, res, err) -> None:
        """A speculative answer taken before `_hold` adopted its job goes back to the confirmer's answer queue (or, for a confirmer
        without one, to `_spec_ready`), so the next `poll_confirms` acts on it exactly as on an answer arriving then."""
        rd = getattr(self.confirm, "redeliver", None)
        if rd is not None:
            rd(token, res, err)
        else:
            with self._plock:
                self._spec_ready.append((token, res, err))

    def _token_live(self, token) -> bool:
        with self._plock:
            pend = self.pending.get(token)
            if pend is None:                      # speculative confirm: a job not yet adopted or dropped is worth its call
                rec = self._spec.get(token)
                return rec is not None and rec["epoch"] == self._session_epoch
            return pend.get("epoch") == self._session_epoch

    def _warm(self, pend: dict) -> dict:
        """An alert whose confirm was submitted during the cloud warm-up says how long it waited."""
        return {"waited_warmup_s": self.clock.now() - pend["sent_at"]} if pend.get("warming") else {}

    def _deliver_alert(self, base: dict, extra: dict, **more) -> bool:
        """After confirm, BAC and grounding pass: grow an ongoing event or emit a new alert. Item 2: with a suppressor, an alert that
        looks like a rated false alarm of its rule carries `suppress` (tag), or leaves as `alert_suppressed` instead (suppress)."""
        pre = more.pop("_sup_pre", None)
        if self._event_seen(base["label"], base["t"], base.get("p_yes"), people=base.get("people") or ()):
            return False
        sup = self._suppress_check(base, pre)
        if sup is not None and sup.get("action") == "suppress":
            return self._emit_suppressed(base, extra, sup, **more)
        if sup is not None:
            more = {**more, "suppress": sup}
        return self._emit_alert(base, extra, **more)

    def _suppress_frames(self, end: float) -> list:
        """Item 2: the frames of a suppression check of the window ending at `end` (start, middle, end of its last 4 s)."""
        lo = max(0.0, end - 4.0)
        try:
            return list(self.buf.pick([self.t0 + lo, self.t0 + (lo + end) / 2, self.t0 + end]))
        except Exception:  # noqa: BLE001 - no frames: the check reports "unchecked"
            return []

    def _suppress_prefetch(self, label: str, end: float):
        """Alert path item 3: the suppression embedding of a held alert, started with its confirm (same frames as the check at alert
        time, which uses it only when they are still the same bytes and no box is named). -> the suppressor's handle or None."""
        sp = self.suppressor
        if sp is None or not hasattr(sp, "prefetch") or not SUPPRESS_PREFETCH:
            return None
        try:
            it = self._item(label)
            if it is None or not sp.wants(self.rule_id(it)):
                return None
            return sp.prefetch(self.rule_id(it), self._suppress_frames(float(end)))
        except Exception:  # noqa: BLE001 - the check embeds by itself
            return None

    def _suppress_check(self, base: dict, pre=None) -> dict | None:
        """Item 2: the suppressor's verdict on an alert about to leave, or None (no suppressor, an unknown rule, or a rule with no rated
        false alarm: no embedding). Waits at most the suppressor's deadline; its embedding runs on the suppressor's own thread.
        Alert path item 3: `pre` is the embedding `_suppress_prefetch` started at `_hold`."""
        sp = self.suppressor
        if sp is None:
            return None
        try:
            it = self._item(base["label"])
            if it is None:
                return None
            rid = self.rule_id(it)
            if not sp.wants(rid):
                return None
            jpegs = self._suppress_frames(float(base["t"]))
            life = SENS.is_life_safety(f"{it.label} {it.question}") or getattr(it, "tier", "") == "high_recall"
            if pre is not None:
                return sp.check_alert(rid, jpegs, base.get("who_box"), life, pre=pre)
            return sp.check_alert(rid, jpegs, base.get("who_box"), life)
        except Exception as e:  # noqa: BLE001 - the false-alarm memory never holds an alert back
            return {"action": "unchecked", "reason": type(e).__name__}

    def _emit_suppressed(self, base: dict, extra: dict, sup: dict, **more) -> bool:
        """Item 2: a suppressed alert: not emitted as `alert` (no sound, no push), but as `alert_suppressed` with the same fields, so it
        is stored with an undo. Its event is opened like an alert's (its later sightings only grow it) and it is counted in
        `drop_stats["suppressed"]`; the rule was disarmed by the caller (`_emitted`). -> False (no alert left)."""
        more.pop("_stamps", None)
        label = base["label"]
        if self._unwatched_now(self._item(label)):
            return False
        key = H.event_key(label, base.get("people")) if getattr(self, "held", H.OFF).c15_event_by_person else label
        with self._plock:
            if self._event_ongoing(key, base["t"]):
                return False
            self._event_open(key, base["t"])
        body = {k: v for k, v in extra.items() if not k.startswith("_")}
        self._bump(self.drop_stats, "suppressed")
        self.emit({"type": "alert_suppressed", **base, **body, **more, "suppress": sup, "t_emit": self._rel()})
        return False

    def _finish(self, pend: dict, res: dict | None, err: str | None, kind: str) -> None:
        """Emit what a pending confirm leads to, entry by entry: alerts (confirmed or, on a cloud error, as before),
        vetoed, superseded."""
        for e in pend["entries"]:
            self._finish_entry(e, pend, res, err, kind)
        win = pend["extra"].get("_win")
        if win is not None:
            self._maybe_decision(win)

    def _bump(self, d: dict, key: str) -> None:
        with self._plock:
            d[key] = d.get(key, 0) + 1

    def _finish_entry(self, e: dict, pend: dict, res: dict | None, err: str | None, kind: str) -> None:
        st = self.confirm_stats
        sc = self.scope_stats[e["scope"]]
        t_conf = pend.get("t_answer", self._rel())          # L1: the confirm answer arrived (`poll_confirms` took it)
        for label, p in e["alerts"]:
            if kind != "superseded" and not self._rule_exists(label):
                self._bump(self.drop_stats, "removed_rule")
                continue
            base = {"t": pend["end"], "label": label, "p_yes": p, **self._who(label), **self._confirm_note(label)}
            if kind == "superseded":
                self._gate_note(label, pend, "superseded")
                self._bump(st, "superseded")
                self.emit({"type": "confirm_superseded", **base, "reason": "a newer window asked about the same item"})
                continue
            if err is not None:
                self._bump(st, "abandoned" if kind == "abandoned" else "errors")
                info = {"error": err, "delay_s": self.clock.now() - pend["sent_at"], **self._warm(pend)}
                if self._pc_rule(label):
                    self.emit({"type": "shadow_alert", **base, "by": "vjlm", "reason": "person_check decides", "confirm": info})
                elif self.on_error == "open":
                    att = self._attrib_gate(label, pend["end"], (pend.get("attrib") or {}).get(label))
                    if att is None:
                        self._gate_note(label, pend, "attrib_veto", error=err)
                        continue
                    who = self._ground(label, pend["end"], pre=(pend.get("ground") or {}).get(label))      # T301
                    if who is None:
                        continue
                    self._emitted(label, pend["end"])
                    self._deliver_alert({**base, **att, **who}, pend["extra"], confirm=info,
                                        _stamps={"confirm_done": t_conf, "attrib_done": self._rel()},
                                        _sup_pre=(pend.get("suppress") or {}).get(label))
                    self._gate_note(label, pend, "pass", error=err)
                else:
                    self.emit({"type": "confirm_error_held", **base, **info})
                    self._gate_note(label, pend, "error_held", error=err)
                continue
            pyes = res["p_yes"]
            timing = {"sec": res.get("sec"), "delay_s": self.clock.now() - pend["sent_at"], "queue_sec": res.get("queue_sec"),
                      "wall_sec": res.get("wall_sec"), "emit_lag_sec": res.get("emit_lag_sec"),
                      "evidence": res.get("evidence")}
            p_prop = float(p) if p is not None else 0.0
            g = self._gates(label)                   # the rule's tier: min_p and the joint gate (px >= 0.55 and proposer p >= 0.90)
            if e["labels"] is None:                  # an item without an opposite: its own question against min_p (or strong joint agreement)
                px, py, other, reason = float(pyes[e["qi"]]), None, None, "low_p_yes"
                ok = g.passes(px, p_prop)
            else:
                side = next(sd for sd, lb in e["labels"].items() if lb == label)
                other = "b" if side == "f" else "f"
                px, py = float(pyes[e["qi"][side]]), float(pyes[e["qi"][other]])
                ok = g.passes(px, p_prop) and px > py
                reason = "low_p_yes" if not g.passes(px, p_prop) else "opposite_higher"
            gate = {"tier": g.tier, "min_p": round(g.min_p, 4), "path": "min_p" if px >= g.min_p else "joint",
                    **({"offset": round(g.offset, 4)} if g.offset else {}),
                    **({"shadow_min_p": round(g.shadow_min_p, 4)} if g.shadow_min_p is not None else {})}
            info = {"p_x": px, "p_y": py, "gate": gate, **timing, **self._warm(pend)}
            if self._pc_rule(label):       # T109: logged, not gating
                self.emit({"type": "shadow_alert", **base, "by": "vjlm", "confirm_ok": ok, "reason": "person_check decides", **info})
                continue
            if ok:
                self._bump(st, "confirmed")
                self._bump(sc, "confirmed")
                att = self._attrib_gate(label, pend["end"], (pend.get("attrib") or {}).get(label))   # T104: after the confirm, before the alert leaves
                if att is None:
                    self._gate_note(label, pend, "attrib_veto", p_x=px)
                    continue
                who = self._ground(label, pend["end"], pre=(pend.get("ground") or {}).get(label))      # T301
                if who is None:
                    continue
                self._emitted(label, pend["end"])
                self._deliver_alert({**base, **att, **who}, pend["extra"], confirm=info,
                                    _stamps={"confirm_done": t_conf, "attrib_done": self._rel()},
                                    _sup_pre=(pend.get("suppress") or {}).get(label))
                self._gate_note(label, pend, "pass", p_x=px)
            else:
                self._gate_note(label, pend, "veto", p_x=px)
                self._bump(st, "vetoed")
                self._bump(sc, "vetoed")
                self._bump(self.veto_reasons, reason)
                self.emit({"type": "vetoed", **base, "opposite": None if e["labels"] is None else e["labels"][other],
                           "reason": reason, **info})

    def confirm_summary(self, duration_s: float) -> dict:
        """T76: per scope counts, confirm calls per hour of video, alert-to-answer seconds, vetoes by reason."""
        d = sorted(self.delays)
        e = sorted(self.emit_delays)
        warm = list(self.warm_delays)
        x = list(e)
        for w in warm:
            with contextlib.suppress(ValueError):      # the newest samples only: an old warm-up delay may be gone from `e`
                x.remove(w)
        return {"scope": self.scope, "policy": self.policy, "need_yes": self.cfg.need_yes, "per_scope": self.scope_stats,
                "confirms_per_hour": (self.confirm_stats["sent"] * 3600.0 / duration_s) if duration_s > 0 else None,
                "alert_to_answer_sec": {"n": len(d), "median": statistics.median(d), "max": d[-1]} if d else None,
                "window_end_to_emit_sec": ({"n": len(e), "p50": statistics.median(e), "max": e[-1]} if e else None),
                "window_end_to_emit_sec_excl_warmup": (
                    {"n": len(x), "p50": statistics.median(x), "max": max(x)} if x else None),
                "alerts_waited_warmup": len(self.warm_delays),
                "backend_calls": self.confirm.calls, "skipped_superseded": self.confirm.skipped_superseded,
                "queue_sec": self.confirm.queue_summary(),
                "vetoes_by_reason": dict(self.veto_reasons),
                "drop_stats": dict(self.drop_stats),
                **({"spec": dict(self.spec_stats)} if self.spec_on else {})}

    def poll_confirms(self, wait_s: float = 0.0) -> None:
        """Collect finished confirms and emit their events. Never blocks unless `wait_s` > 0."""
        if self.confirm is None:
            return
        with self._plock:
            got, self._spec_ready = self._spec_ready, []
        got = got + list(self.confirm.poll(0.0 if got else wait_s))
        for token, res, err in got:
            done_wins: list[dict] = []
            with self._plock:                     # T215 (B-A11): the answer is taken under the lock ...
                pend = self.pending.pop(token, None)
                if pend is None:                  # replaced while in flight: its answer is not used
                    rec = self._spec.get(token)
                    if rec is not None:           # speculative confirm: kept until `_hold` adopts the job (or drops it)
                        rec["ans"] = (res, err)
                        rec["t_ans"] = self._rel()
                    continue
                if pend.get("epoch", self._session_epoch) != self._session_epoch:
                    self.drop_stats["stale_session"] += len(pend["entries"])
                    continue
                if "spec_window" in pend and not same_window(res, pend["spec_window"]):
                    self._spec_resubmit(token, pend)      # scored on another server window (or no window said): asked again
                    continue
                pend.setdefault("t_answer", self._rel())      # L1: confirm_done is when the answer arrived, not when it is acted on
                for e in pend["entries"]:
                    if self._latest.get(e["key"]) == token:
                        self._latest.pop(e["key"], None)
                        for otok in list(self.pending):
                            if otok >= token:
                                continue
                            op = self.pending[otok]
                            op["entries"] = [x for x in op["entries"] if x["key"] != e["key"]]
                            if not op["entries"]:
                                self.pending.pop(otok)
                                w = op["extra"].get("_win")
                                if w is not None:
                                    done_wins.append(w)
                if res is not None or err is not None:
                    self.confirm_stats["sent"] += 1
                if res is not None and "t_done" in res:  # T75: monotonic gap between the worker queuing the answer and now
                    res["emit_lag_sec"] = time.monotonic() - res["t_done"]
                self.delays.append(self.clock.now() - pend["sent_at"])
                labels = [lb for e in pend["entries"] for lb, _p in e["alerts"]]

                def job(pend=pend, res=res, err=err, done_wins=done_wins) -> None:
                    for w in done_wins:
                        self._maybe_decision(w)
                    self._finish(pend, res, err, "answer")     # ... and acted on without it: the BAC call of the gate must not stall `_hold`
                # alert path item 2: queued (and counted per label) under the lock that popped it, so a window reading the label's gate
                # waits for it and two polling threads queue their answers in the order they took them
                queued = self._fin_enqueue(job, labels, pend)
            if not queued:
                job()                                      # no finisher thread: here, outside the lock

    # ------------------------------------------------------------------ alert path item 2: the ordered alert finisher
    def start_finisher(self) -> bool:
        """Start the finisher thread (once; only with a confirmer and `finisher_on`). -> whether it runs."""
        if self._fin_thread is not None:
            return True
        if self.confirm is None or not self.finisher_on:
            return False
        self._fin_q = queue.Queue()
        self._fin_thread = threading.Thread(target=self._fin_run, args=(self._fin_q,), name="alert-finisher", daemon=True)
        self._fin_thread.start()
        return True

    def stop_finisher(self, timeout_s: float = FINISHER_WAIT_S) -> None:
        """Finish what is queued, then stop the thread; later answers are finished inline again."""
        th, q = self._fin_thread, self._fin_q
        if th is None or q is None:
            return
        q.put(None)
        th.join(timeout_s)
        with self._fin_cv:
            self._fin_q = None                    # later answers are finished inline
            if not th.is_alive():
                self._fin_thread = None
            # else: the thread still works through its queue; it clears `_fin_thread` itself when it reaches the stop mark, so no
            # second finisher starts while it runs
            self._fin_cv.notify_all()

    def _fin_submit(self, job: Callable[[], None], labels: list[str], pend: dict) -> None:
        if not self._fin_enqueue(job, labels, pend):
            job()

    def _fin_enqueue(self, job: Callable[[], None], labels: list[str], pend: dict) -> bool:
        """Queue `job` on the finisher thread and count it for `labels`. -> False (nothing queued) when the finisher does not run or
        this is the finisher thread itself: the caller runs the job."""
        q = self._fin_q
        if q is None or threading.current_thread() is self._fin_thread:
            return False
        epoch = pend.get("epoch", self._session_epoch)

        def guarded() -> None:
            if epoch != self._session_epoch:      # a reset after the answer was taken: dropped, as `poll_confirms` drops one
                self._bump(self.drop_stats, "stale_session")
                return
            job()
        with self._fin_cv:
            self._fin_n += 1
            for lb in labels:
                self._fin_labels[lb] = self._fin_labels.get(lb, 0) + 1
        q.put((guarded, labels))
        return True

    def _fin_run(self, q: queue.Queue) -> None:
        while True:
            item = q.get()
            if item is None:
                with self._fin_cv:
                    if self._fin_thread is threading.current_thread():
                        self._fin_thread = None
                    self._fin_cv.notify_all()
                return
            fn, labels = item
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - one failed finish must not stop the later alerts
                self.finisher_errors += 1
                print(f"loop: alert finish failed: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
                self.emit({"type": "window_error", "t": self._rel(), "error": f"alert finish: {type(e).__name__}: {e}"})
            finally:
                with self._fin_cv:
                    self._fin_n -= 1
                    for lb in labels:
                        k = self._fin_labels.get(lb, 0) - 1
                        if k > 0:
                            self._fin_labels[lb] = k
                        else:
                            self._fin_labels.pop(lb, None)
                    self._fin_cv.notify_all()

    def _fin_wait(self, label: str | None = None, timeout_s: float = FINISHER_WAIT_S) -> bool:
        """Wait until no finish of `label` (None: none at all) is queued or running. -> True when that holds. Returns at once on the
        finisher thread itself or when it does not run."""
        if self._fin_thread is None or threading.current_thread() is self._fin_thread:
            return True
        with self._fin_cv:
            return self._fin_cv.wait_for(
                lambda: self._fin_thread is None or (self._fin_n == 0 if label is None else not self._fin_labels.get(label)), timeout_s)

    def finisher_drain(self, timeout_s: float = FINISHER_WAIT_S) -> bool:
        """Every queued finish is done (tests, and the end of a run)."""
        return self._fin_wait(None, timeout_s)

    def _pump(self, stop: threading.Event) -> None:
        """T75: emit confirm answers the moment they arrive, also while the loop thread is inside a Qwen call."""
        while not stop.is_set():
            self.poll_confirms(0.02)
            if self.confirm.outstanding() == 0:
                stop.wait(0.02)

    def finish_confirms(self, timeout_s: float = 20.0) -> None:
        """After the run: wait (real time, up to `timeout_s`) for the confirms still out and emit their events. Those
        still out after that are abandoned: counted, and handled like an error (alert if on_error is open)."""
        t_end = time.monotonic() + timeout_s
        while self.pending and time.monotonic() < t_end:
            self.poll_confirms(0.2)
        for token in list(self.pending):
            self._finish(self.pending.pop(token), None, f"abandoned: no answer within {timeout_s:g} s of the end", "abandoned")

    def _maybe_decision(self, win: dict) -> None:
        """Run `_decision` once per window over the labels actually emitted, using the window's stored frames."""
        if win.get("decided"):
            return
        with self.lock:
            decide = self.decide
        if decide is None:
            return
        firing = [lb for lb in win["labels"] if lb in decide.when and not self._pc_rule(lb)]
        if not firing:
            return
        win["decided"] = True
        self._decision(win["frames"], firing, decide, win["end"])

    def _decision(self, frames, firing: list[str], decide: Decide, end: float) -> None:
        """ONE decision per window, however many of its labels alerted."""
        names = [*decide.options, NONE_OPTION]
        question = decision_question(decide)
        probs = self.be.score_options(frames, question, decide.options)
        best = max(range(len(names)), key=lambda i: probs[i])
        self.emit({"type": "decision", "t": end, "label": firing[0], "labels": firing, "question": question,
                   "instruction": decide.instruction,
                   "chosen": names[best], "probs": dict(zip(names, probs, strict=True))})

    # ------------------------------------------------------------------ run
    def run(self, until_s: float | None = None, finished: Callable[[], bool] | None = None) -> None:
        """Windows end at first_end_s, +step_s, ...; late windows run at once. Stops at `until_s` seconds, when
        `finished()` is true and no frame is newer than the last window, or on stop()."""
        stop = threading.Event()
        pump = None
        if self.spec_on and self.confirm is not None:
            from secondlook.watch import confirm as C
            try:
                locks = C.engine_locks_on()
            except ValueError:
                locks = False
            print(f"loop: speculative confirm on (p_yes >= {self.spec_p:g})" + (
                "" if locks else "; LV_ENGINE_LOCKS is off: the confirm waits behind the proposer on the one gate, no overlap"),
                flush=True)
        if self.pump_confirms and self.confirm is not None:
            self.start_finisher()             # alert path item 2: live runs (with the pump), as the pump itself
            pump = threading.Thread(target=self._pump, args=(stop,), name="confirm-pump", daemon=True)
            pump.start()
        pc = None
        if self.person_check == "periodic":
            pc = threading.Thread(target=self._pc_loop, args=(stop,), name="person-check-tick", daemon=True)
            pc.start()
        try:
            self._run(until_s, finished)
            if pc is not None and self.deterministic:      # T172: the checks still due at the end of the video are made
                self._det_final.set()
                pc.join(DET_WAIT_S)
        finally:
            stop.set()
            if pc is not None:
                pc.join(1.0)
            if self._pc_pool is not None:
                self._pc_pool.shutdown(wait=True)
            if self._attrib_pre_pool is not None:
                self._attrib_pre_pool.shutdown(wait=False, cancel_futures=True)
            if self._ground_pool is not None:
                self._ground_pool.shutdown(wait=False)      # queued requests still run: a finish after the run uses them
            if pump is not None:
                pump.join(1.0)
            self.stop_finisher()              # alert path item 2: the queued finishes are emitted before `run` returns

    def _run(self, until_s, finished) -> None:
        c = self.cfg
        self.t0 = self.clock.now()
        sched = c.first_end_s
        anchored = False
        self._sched = sched
        while not self.stop_flag.is_set():
            trig = None
            while self._rel() < sched and not self.stop_flag.is_set():
                if not anchored:
                    # T215 (B-A4): the grid starts at the first frame, not at the loop start: the first window ends `first_end_s` after
                    # it (a camera that connects late is not asked about seconds it never sent)
                    first = getattr(self.buf, "first_t", None)
                    if first is not None:
                        anchored = True
                        sched = max(sched, self._first_end(first))
                        self._sched = sched
                self._apply_pending()
                self.poll_confirms()
                if until_s is not None and self._rel() >= until_s:
                    return
                if finished and finished():
                    return
                trig = self._trigger_due()
                if trig:
                    break                        # L2: a sudden change runs the window now
                self.clock.sleep(min(c.poll_s, max(0.0, sched - self._rel())))
            if self.stop_flag.is_set() or (until_s is not None and self._rel() >= until_s):
                return
            if self._sc.auto and FRAME_SYNC and not trig and anchored:
                self._wait_fresh_frame()     # latency: start on a frame stored just now, not on one up to a frame interval old
            self._apply_pending()
            run_at = sched if not trig else self._rel()      # L2: a triggered window ends now and the grid restarts from it
            self._tick_trigger = trig or None
            self._trig_pending = None
            self._last_tick_at = self._rel()
            if trig:
                self.trigger_stats["ticks"] += 1
            if self.items:
                self._window_safe(run_at)
            else:
                self._sync_focus(self._rel())
            self._tick_trigger = None
            self._apply_pending()
            self.poll_confirms()
            sc = self._sc
            if sc.auto:      # L2: continuous: the next window once this one returned, within the floor and the proposer duty cap
                busy = [w.get("qwen_s") for w in self.windows[-TK.DUTY_WINDOWS:]]
                sched = TK.auto_next(self._last_tick_at, self._rel(), busy, sc.step_min_s, sc.duty)
            else:
                sched = max(run_at + (sc.step_s if self.schedule is not None else c.step_s), self._rel())
            self._sched = sched

    def _first_end(self, first: float) -> float:
        """The loop second the first window ends, given the first frame's clock time `first`: `first_end_s` after it, plus the phase.
        Step 9: with a shared `phase_epoch`, that end is moved up to the next point of the grid epoch + k * step, then the phase is
        added, so every camera's windows sit on one grid whatever its first frame, offset by its phase."""
        base = first - self.t0 + self.cfg.first_end_s
        if self.phase_epoch is None:
            return base + self.phase_s          # 0.0 for one camera
        step = self._step_s()
        e = self.phase_epoch - self.t0
        k = math.ceil((base - e) / step - 1e-9)
        return e + k * step + self.phase_s

    def _wait_fresh_frame(self) -> None:
        """LV_FRAME_SYNC=1 with continuous windows: wait (at most FRAME_SYNC_MAX_S) until the buffer stores a frame newer than the one
        it holds now, so the window's newest frame is fresh when the proposer starts. The window and its decision rule are unchanged;
        only its start moves by under one frame interval."""
        last = getattr(self.buf, "last_time", None)
        if last is None:
            return
        try:
            seen = last()
        except Exception:  # noqa: BLE001 - a buffer without times: no wait
            return
        clock = getattr(self, "clock", None) or RealClock()
        t_end = clock.now() + FRAME_SYNC_MAX_S
        while clock.now() < t_end and not self.stop_flag.is_set():
            try:
                now = last()
            except Exception:  # noqa: BLE001
                return
            if now is not None and (seen is None or now > seen):
                return
            clock.sleep(FRAME_SYNC_POLL_S)

    def _trigger_due(self) -> list | None:
        """L2 (LV_TRIGGER_TICK): the tracker results since the last look go through the detector; -> its reasons when a window should
        run now (one ran at least `trigger_min_gap_s` ago, or none yet ran), else None. Reasons seen inside the gap wait for it. Only
        after the first window (the grid's first window still ends `first_end_s` after the first frame)."""
        if self.trigger is None or self.tracks is None or self._last_tick_at is None or not self.items:
            return None
        trail = getattr(self.tracks, "trail_since", None)
        if trail is None:
            return None
        start = self._trig_t if self._trig_t is not None else -math.inf
        try:
            results = trail(start)
        except Exception:  # noqa: BLE001 - the tracker never stops the grid
            return None
        first = self._trig_t is None
        for t, persons in results:
            self._trig_t = t
            got = self.trigger.update(t, persons)
            if got and not first:         # the first look only learns who is there (they did not just appear)
                self._trig_pending = (self._trig_pending or []) + list(got)
        if not self._trig_pending:
            return None
        if self._rel() - self._last_tick_at < self.trigger_min_gap_s:
            return None
        return self._trig_pending

    def _window_safe(self, sched: float) -> None:
        """T219: one failed window must not end the live loop (M143: a `zip()` error in `_hold` killed the thread, and with it every later
        instruction: voice commands transcribed but no rule appeared). With `survive_errors` the error is printed and emitted."""
        if not self.survive_errors:
            self._window(sched)
            return
        try:
            self._window(sched)
        except EngineUnavailable as e:      # T236: an engine is restarting: this window is skipped, quietly (the status line says so)
            self.engine_skips = getattr(self, "engine_skips", 0) + 1
            if self.engine_skips == 1 or self.engine_skips % 50 == 0:
                print(f"loop: window skipped ({self.engine_skips} so far): {e}", flush=True)
        except Exception as e:  # noqa: BLE001 - the next window goes on
            print(f"loop: window failed: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
            self.emit({"type": "window_error", "t": self._rel(), "error": f"{type(e).__name__}: {e}"})

    def due_in(self) -> float:
        """T215 (B-A3): seconds until the loop next needs the GPU for an alert: the next window end or the next periodic person check;
        0 while a confirm is in flight."""
        if self.pending:
            return 0.0
        now = self._rel()
        due = [x - now for x in (self._sched, self._pc_next) if x is not None]
        return max(0.0, min(due)) if due else float("inf")

    def stop(self) -> None:
        self.stop_flag.set()

    # ------------------------------------------------------------------ state for the web page
    def state(self) -> dict:
        waiting = set(self.waiting())          # T242 (C-5): "waiting for P1" after a camera switch
        wall = time.time()
        with self.lock:
            watch = [{"label": w.label, "question": w.question, **({} if w.scope == F.EVERYONE else {"scope": w.scope}),
                      **w.conditions(), **({"paused_until": w.paused_until} if w.paused_until > wall else {}),
                      **({"waiting": True} if w.scope in waiting and not is_tracker_rule(w) else {})}
                     for w in self.items]
            dec = None if self.decide is None else {"when": list(self.decide.when), "options": self.decide.options}
        starts = list(self.starts)
        gaps = [b - a for a, b in itertools.pairwise(starts)]
        secs = [w["seconds"] for w in self.windows]
        extra = {} if self.tracks is None else {"tracks": self.tracks.latest()}
        if self.focus is not None:
            extra["focus"] = self.focus.state()
            extra["following"] = self.follow_state()
        if self.confirm is not None:
            extra["confirm"] = {**self.confirm_stats, "pending": len(self.pending), "backend_calls": self.confirm.calls}
        if self.trigger is not None or self.schedule is not None:      # L2: the scheduling flags in use
            sc = self._sc
            extra["schedule"] = {"step_s": sc.step_s, "auto": sc.auto, "seconds_mode": sc.seconds_mode, "smooth": sc.smooth,
                                 "trigger": None if self.trigger is None else {**self.trigger_stats, "fired": dict(self.trigger.fired)}}
        return {**extra, "t": self._rel(), "watch": watch, "decide": dec, "windows": self.windows[-20:],
                "n_windows": self.n_windows,
                "drop_stats": dict(self.drop_stats),
                "window_period_s": statistics.median(gaps[-20:]) if gaps else None,
                "window_seconds_median": statistics.median(secs) if secs else None,
                "plan_seconds": self.plan_secs[-5:]}


def run_with_server(server, make_loop: Callable[[], WatchLoop], **kw) -> None:
    """Start the llama-server, build the loop (its backend needs the server), run it, always stop the server
    (exceptions and Ctrl-C included)."""
    try:
        server.start()
        make_loop().run(**kw)
    finally:
        server.stop()
