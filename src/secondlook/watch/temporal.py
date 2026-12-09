"""Time conditions of a watch rule, read from the instruction text without a model call.

`parse_temporal(text)` strips the time clauses from an instruction and returns them as fields:

- `hold_s`: the condition must hold this long before an alert ("fell and stayed on the floor for more than 15 seconds",
  "stove on for 5 min").
- `absent_s`: an absence must last this long ("no one in the room for 2 hours", "no motion for 30 minutes").
- `hours`: local-time windows [(start_min, end_min)] in which the rule is watched ("between 11 PM and 6 AM", "at night",
  "from 22:00 to 06:00"); a window may wrap past midnight. Empty = always.

The text left after stripping goes to the planner, so the proposer question carries no time words. The per-rule
rules the loop applies on the CPU: an unbroken yes run (one missed window tolerated, `held_for`) must last `hold_s`; an absence must
last `absent_s` from the last time the subject was seen (`AbsenceClock`); a motion absence ("has not moved for 10 min") must last
`absent_s` from the last time a present person's tracker box moved (`StillClock`); outside `hours` the rule is not scored (`in_hours`).

Hold convention (one for the whole loop, the same as `tick.run_seconds`): each window counts for the STEP_S (2 s) it was tuned at,
so a yes run of windows ending at e_1 .. e_k lasts `e_k - e_1 + STEP_S` seconds.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from secondlook.slice.alerts import STEP_S

DAY_MIN = 24 * 60
NIGHT = (22 * 60, 6 * 60)
NAMED_HOURS = {          # phrase -> (start_min, end_min), local time
    "at night": NIGHT, "overnight": NIGHT, "during the night": NIGHT, "at nighttime": NIGHT,
    "during the day": (8 * 60, 20 * 60), "in the daytime": (8 * 60, 20 * 60), "during daytime": (8 * 60, 20 * 60),
    "in the morning": (6 * 60, 12 * 60), "in the afternoon": (12 * 60, 18 * 60), "in the evening": (18 * 60, 22 * 60),
    "during work hours": (9 * 60, 17 * 60), "during business hours": (9 * 60, 17 * 60),
    "after hours": (18 * 60, 8 * 60), "outside business hours": (17 * 60, 9 * 60),
}
_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60, "ninety": 90,
             "half an": 0.5, "half a": 0.5, "a couple of": 2, "a few": 3}
_UNIT_S = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
           "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600}
_NUM = r"(?P<num>\d+(?:\.\d+)?|half an?|a couple of|a few|forty-five|an?|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|sixty|ninety)"
_UNIT = r"(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)"
DURATION = re.compile(
    rf"\b(?P<lead>(?:for|lasting|longer than|more than|over|at least|exceeding)\s+(?:more than\s+|longer than\s+|over\s+|at least\s+)?|>\s*)"
    rf"{_NUM}\s*-?\s*{_UNIT}\b(?:\s+or (?:more|longer))?",
    re.IGNORECASE,
)
_CLOCK = r"(?:(?P<{p}h>\d{{1,2}})(?::(?P<{p}m>\d{{2}}))?\s*(?P<{p}ap>a\.?m\.?|p\.?m\.?)?|(?P<{p}w>midnight|noon))"
HOURS_RANGE = re.compile(
    r"\b(?:only\s+)?(?:between|from)\s+" + _CLOCK.format(p="a") + r"\s+(?:and|to|until|till|-)\s+" + _CLOCK.format(p="b") + r"\b",
    re.IGNORECASE,
)
HOURS_DASH = re.compile(r"\b" + _CLOCK.format(p="a") + r"\s*-\s*" + _CLOCK.format(p="b") + r"(?=\W|$)", re.IGNORECASE)
HOURS_AFTER = re.compile(r"\b(?:after|past)\s+" + _CLOCK.format(p="a") + r"\b", re.IGNORECASE)
HOURS_BEFORE = re.compile(r"\bbefore\s+" + _CLOCK.format(p="a") + r"\b", re.IGNORECASE)
NAMED = re.compile(r"\b(?:only\s+)?(" + "|".join(re.escape(k) for k in sorted(NAMED_HOURS, key=len, reverse=True)) + r")\b",
                   re.IGNORECASE)
ABSENCE_CUE = re.compile(
    r"\b(?:no one|nobody|no person|no people|no motion|no movement|no activity|nothing moves|hasn't moved|has not moved|"
    r"doesn't move|does not move|not moved|empty room|room is empty|out of (?:the )?(?:frame|view|room|sight)|"
    r"not seen|hasn't been seen|has not been seen|absent|no sign of)\b",
    re.IGNORECASE,
)
MOTION_CUE = re.compile(r"\b(?:no motion|no movement|no activity|nothing moves|hasn't moved|has not moved|doesn't move|"
                        r"does not move|not moved)\b", re.IGNORECASE)
MAX_S = 24 * 3600
# a deadline: "if P1 doesn't drink water within 5 minutes / in 10 s / after 30 seconds (from now)", "... 5 minutes from now"
_N_ANY, _U_ANY = re.sub(r"\(\?P<\w+>", "(?:", _NUM), re.sub(r"\(\?P<\w+>", "(?:", _UNIT)      # unnamed copies (used twice below)
DEADLINE = re.compile(
    rf"\b(?:(?:within|in|after|before|by|over|during)\s+(?:(?:the\s+)?next\s+)?{_N_ANY}\s*-?\s*{_U_ANY}\b(?:\s+from\s+now)?"
    rf"|{_N_ANY}\s*-?\s*{_U_ANY}\s+from\s+now)\b",
    re.IGNORECASE,
)
NEGATION = re.compile(r"\b(?:does\s*n[o']?t|doesnt|did\s*n[o']?t|didnt|has\s*n[o']?t|hasnt|have\s*n[o']?t|havent|is\s*n[o']?t|isnt|"
                      r"do\s*n[o']?t|dont|won'?t|wont|fails?\s+to|never|not)\s+", re.IGNORECASE)


@dataclass
class Temporal:
    text: str                                   # the instruction with the time clauses taken out
    hold_s: float = 0.0
    absent_s: float = 0.0
    absent_kind: str = ""                       # "" | "person" | "motion"
    due_s: float = 0.0                          # a deadline: alert when the action has NOT happened this long from now
    hours: list[tuple[int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _num(s: str) -> float:
    s = s.lower().strip()
    if s in _WORD_NUM:
        return float(_WORD_NUM[s])
    return float(s)


def _clock(m: re.Match, p: str) -> int | None:
    """Minutes after midnight of one clock match group set, or None when it does not read as a time."""
    w = m.group(f"{p}w")
    if w:
        return 0 if w.lower() == "midnight" else 12 * 60
    h = m.group(f"{p}h")
    if h is None:
        return None
    hh = int(h)
    mm = int(m.group(f"{p}m") or 0)
    ap = (m.group(f"{p}ap") or "").lower().replace(".", "")
    if mm > 59:
        return None
    if ap:
        if not 1 <= hh <= 12:
            return None
        hh = hh % 12 + (12 if ap == "pm" else 0)
    elif hh > 24:
        return None
    return (hh % 24) * 60 + mm


def _strip(text: str, m: re.Match) -> str:
    return (text[: m.start()] + " " + text[m.end():])


def _tidy(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\s+([,.;!?])", r"\1", t)
    t = re.sub(r"(?:\b(?:and|but|only)\s*)+$", "", t, flags=re.IGNORECASE).strip()
    return t.rstrip(" ,;")


def parse_temporal(text: str) -> Temporal:
    """The time conditions of `text` and the text without them. Only clear forms are read; anything else stays in the text."""
    t = " " + (text or "") + " "
    out = Temporal(text="")
    for rx in (HOURS_RANGE, HOURS_DASH):
        m = rx.search(t)
        if m:
            a, b = _clock(m, "a"), _clock(m, "b")
            if a is not None and b is not None:
                b = _day_end(m, a, b)
            if a is not None and b is not None and a != b and _has_clock_cue(m):
                out.hours.append((a, b))
                t = _strip(t, m)
                break
    if not out.hours:
        m = HOURS_AFTER.search(t)
        if m and _clock(m, "a") is not None and _has_clock_cue(m):
            out.hours.append((_clock(m, "a"), DAY_MIN))
            t = _strip(t, m)
        else:
            m = HOURS_BEFORE.search(t)
            if m and _clock(m, "a") is not None and _has_clock_cue(m):
                out.hours.append((0, _clock(m, "a")))
                t = _strip(t, m)
    if not out.hours:
        m = NAMED.search(t)
        if m:
            out.hours.append(NAMED_HOURS[m.group(1).lower()])
            t = _strip(t, m)
    m = DEADLINE.search(t)
    neg = NEGATION.search(t)
    if m and neg and neg.start() < m.start():      # "alert if P1 doesn't drink water within 5 s": watch the action, alert if missing
        mm = re.search(rf"{_NUM}\s*-?\s*{_UNIT}", m.group(0), re.IGNORECASE)
        secs = min(_num(mm.group("num")) * _UNIT_S[mm.group("unit").lower()], MAX_S) if mm else 0
        if secs > 0:
            out.due_s = secs
            t = _strip(t, m)
            n2 = NEGATION.search(t)
            if n2:
                t = t[:n2.start()] + t[n2.end():]
    m = DURATION.search(t) if not out.due_s else None
    if m:
        secs = min(_num(m.group("num")) * _UNIT_S[m.group("unit").lower()], MAX_S)
        if secs > 0:
            a = ABSENCE_CUE.search(t)
            if a and (re.search(r"\band\b", t[: a.start()], re.IGNORECASE)
                      or re.search(r"\b(?:and|while|but)\b", t[a.end():], re.IGNORECASE)):
                a = None              # "the stove is on and nobody is near it", "no one is home and the light is on": a condition
                                      # with the absence in it, read by the proposer and held
            if a:
                out.absent_s = secs
                out.absent_kind = "motion" if MOTION_CUE.search(t) else "person"
            else:
                out.hold_s = secs
            t = _strip(t, m)
    out.text = _tidy(t)
    if out.hours:
        out.notes.append("watched only " + ", ".join(f"{fmt_min(a)}-{fmt_min(b)}" for a, b in out.hours) + " (local time)")
    if out.hold_s:
        out.notes.append(f"alerts only after it lasts {fmt_s(out.hold_s)}")
    if out.absent_s:
        out.notes.append(f"alerts after {fmt_s(out.absent_s)} of absence ({out.absent_kind})")
    if out.due_s:
        out.notes.append(f"alerts if it has not happened within {fmt_s(out.due_s)} from now")
    return out


def _day_end(m: re.Match, a: int, b: int) -> int:
    """"from 9 to 5:30", "from 9 am to 5": an end without am/pm on the 12-hour clock that reads earlier than the start is read as the
    afternoon one (17:30) when that ends after the start; an end with am/pm, a 24-hour pair ("22:00 to 06:00"), an end written with a
    leading zero ("06:00") or one that still ends before the start ("from 10 pm to 6") keeps the overnight reading."""
    if b >= a or m.group("bap") or m.group("bw"):
        return b
    bh = m.group("bh") or ""
    if bh.startswith("0") or not 1 <= int(bh) <= 11:
        return b
    if m.group("am") and m.group("bm") and not m.group("aap"):
        return b                  # both sides written on the 24-hour clock
    return b + 12 * 60 if b + 12 * 60 > a else b


def _has_clock_cue(m: re.Match) -> bool:
    """A bare number range ("between 2 and 3") is not a time unless one side has am/pm, a colon or a named time."""
    s = m.group(0).lower()
    return bool(re.search(r"a\.?m\.?|p\.?m\.?|:|midnight|noon", s))


def fmt_min(m: int) -> str:
    m %= DAY_MIN
    return f"{m // 60:02d}:{m % 60:02d}"


def fmt_s(s: float) -> str:
    if s >= 3600 and s % 3600 == 0:
        return f"{int(s // 3600)} h"
    if s >= 60 and s % 60 == 0:
        return f"{int(s // 60)} min"
    return f"{s:g} s"


def in_hours(hours: list[tuple[int, int]] | None, local_min: float) -> bool:
    """Is the local time `local_min` (minutes after midnight) inside any window? No windows = always."""
    if not hours:
        return True
    x = local_min % DAY_MIN
    for a, b in hours:
        if a < b and a <= x < b:
            return True
        if a > b and (x >= a or x < b):          # wraps past midnight
            return True
    return False


def local_minutes(wall_s: float, tz_offset_min: int) -> float:
    """Local minutes after midnight of the epoch seconds `wall_s`, where `tz_offset_min` is JavaScript's getTimezoneOffset()
    (minutes to add to local time to get UTC; India = -330)."""
    return ((wall_s / 60.0) - tz_offset_min) % DAY_MIN


def held_for(runs: list[tuple[float, bool]], lead_s: float = STEP_S, miss_ok: int = 1,
             max_gap_s: float | None = None) -> float:
    """Seconds the trailing yes run of a rule has lasted, from its per-window results [(window_end, yes)] in time order. The newest
    window must be yes (else 0). Up to `miss_ok` no windows in a row inside the run are tolerated (one missed read of a person lying
    still). A time gap > `max_gap_s` between consecutive windows ends the run (prevents camera stalls from inflating hold duration).
    The hold convention of the module docstring: the run starts `lead_s` (STEP_S) before its first yes window's end, as
    `tick.run_seconds` counts."""
    if not runs or not runs[-1][1]:
        return 0.0
    first_yes = runs[-1][0]
    prev_end: float | None = None
    misses = 0
    for end, yes in reversed(runs):
        if max_gap_s is not None and prev_end is not None and abs(prev_end - end) > max_gap_s + 1e-6:
            break
        prev_end = end
        if yes:
            first_yes = end
            misses = 0
        else:
            misses += 1
            if misses > miss_ok:
                break
    return max(0.0, runs[-1][0] - (first_yes - lead_s))


@dataclass
class AbsenceClock:
    """Seconds since the subject was last seen. `seen(t)` marks a sighting; `absent_for(t)` reads the gap (None before any
    sighting when `need_first` is set, so a rule about a person who has not arrived yet does not fire)."""
    need_first: bool = False
    start_t: float | None = None
    last_seen: float | None = None

    def seen(self, t: float) -> None:
        self.last_seen = t

    def absent_for(self, t: float) -> float | None:
        if self.start_t is None:
            self.start_t = t
        if self.last_seen is None:
            return None if self.need_first else t - self.start_t
        return max(0.0, t - self.last_seen)


MOVE_FRAC = 0.10        # StillClock: a box centre that moved more than this share of the box diagonal ...
MOVE_IOU = 0.6          # ... or a box whose IoU with the box at the start of the still period fell below this: the person moved


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_moved(ref, box, frac: float = MOVE_FRAC, min_iou: float = MOVE_IOU) -> bool:
    """Has a person moved from the box `ref` to the box `box` (x1, y1, x2, y2)? The centre displacement against the diagonal of `ref`
    and the IoU of the two boxes; slow drift adds up against the fixed `ref` until it counts as a move."""
    a = [float(v) for v in ref[:4]]
    b = [float(v) for v in box[:4]]
    diag = math.hypot(a[2] - a[0], a[3] - a[1])
    d = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0)
    return diag <= 0 or d > frac * diag or _iou(a, b) < min_iou


@dataclass
class StillClock:
    """Motion absence ("has not moved for 30 min"): per present person (a key), the box at the start of the period it has been still
    and that start. `update(t, boxes)` -> {key: seconds still}; a person not in `boxes` is forgotten (out of view is not still)."""
    ref: dict = field(default_factory=dict)        # key -> (box, since)

    def update(self, t: float, boxes: dict) -> dict:
        out = {}
        for key, box in boxes.items():
            got = self.ref.get(key)
            if got is None or box_moved(got[0], box):
                got = (list(box[:4]), t)
                self.ref[key] = got
            out[key] = t - got[1]
        for key in [k for k in self.ref if k not in boxes]:
            self.ref.pop(key)
        return out


# ---------------------------------------------------------------- the time condition read by the planner model (any wording)
TIME_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["none", "hold", "absence", "deadline"]},
    "seconds": {"type": "number", "minimum": 0},
    "from": {"type": "string"}, "to": {"type": "string"},
    "rest": {"type": "string"}},
    "required": ["kind", "seconds", "from", "to", "rest"]}
TIME_SYSTEM = (
    "You read the time condition of an instruction for a home camera. Answer JSON only.\n"
    "kind (ask: is the thing EXPECTED to happen and missing, or is it HAPPENING and going on too long?):\n"
    "- deadline: something should happen but has NOT happened within some time from now (\"if the person doesn't drink water in 5 minutes\", "
    "\"give him 10 minutes to take his pills, otherwise tell me\", \"unless she eats within the hour\", \"if he still hasn't sat "
    "down after 30 seconds\").\n"
    "- hold: something IS happening and must go on for some time before an alert (\"stays on the floor for more than a minute\", "
    "\"the stove is on for 5 min\", \"the door stays open for over 30 seconds\", \"keeps lying on the sofa longer than 20 minutes\", "
    "\"has been sitting on the stairs for 2 minutes\"). Words like stays, keeps, is on, has been, for more than, longer than mean hold.\n"
    "- absence: nobody or nothing seen for some time (\"no one in the kitchen for 2 hours\", \"has not moved for 10 minutes\").\n"
    "- none: no such time condition.\n"
    "seconds: the length of that time in seconds (0 for none).\n"
    "from, to: a time-of-day window in 24-hour HH:MM if the instruction limits the hours (\"at night\" is 22:00 to 06:00, "
    "\"between 9 and 5\" is 09:00 to 17:00), else empty strings.\n"
    "rest: the instruction rewritten without the time words. For a deadline, say the action positively, as the thing to watch for "
    "(\"tell me if the person drinks water\"). Keep the person exactly as the instruction names them (a label such as P2 only if it is "
    "in the instruction) and every other word of the action.")
_MISSING = re.compile(r"n't|\bnot\b|\bnever\b|\bunless\b|\botherwise\b|\bskips?\b|\bwithout\b|\bfails?\b|\bstill\b|\bnobody\b|"
                      r"\bno one\b|\bhasnt\b|\bdoesnt\b|\bdidnt\b|\bwithin\b", re.IGNORECASE)
_HHMM = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def _hhmm(s) -> int | None:
    m = _HHMM.match(str(s or ""))
    if not m or int(m.group(1)) > 24 or int(m.group(2)) > 59:
        return None
    return (int(m.group(1)) * 60 + int(m.group(2))) % DAY_MIN


_REST_OK = {"the", "tell", "person", "someone", "does", "not", "and", "for", "when"}      # words a rewrite may add


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2}


DURATION_WORD = re.compile(r"\b(?:sec|secs|second|seconds|min|mins|minute|minutes|hr|hrs|hour|hours|s|m|h)\b", re.IGNORECASE)


def needs_time_read(text: str) -> bool:
    """A length of time is in the words: the model reads what it means (otherwise there is no deadline, hold or absence to read)."""
    return bool(DURATION_WORD.search(text or ""))


def merge_time(text: str, code: Temporal, model: dict | None) -> Temporal:
    """The time condition of `text`: the planner model's reading (`model`, TIME_SCHEMA; any wording), checked against the code's
    (`code`, parse_temporal: the clear forms). The model decides the KIND (it understands "give him 5 minutes, otherwise ..."); when
    the code read the same kind, its number wins (a literal "5 minutes" is never misread); when the model saw nothing, the code's
    reading stands. The model's rewritten text is used only when it adds no content word that is not in the instruction."""
    if not isinstance(model, dict) or model.get("kind") not in ("none", "hold", "absence", "deadline"):
        return code
    kind = model["kind"]
    try:
        secs = min(max(float(model.get("seconds") or 0), 0.0), MAX_S)
    except (TypeError, ValueError):
        secs = 0.0
    out = Temporal(text=code.text, hours=list(code.hours), notes=[])
    code_kind = "deadline" if code.due_s else "hold" if code.hold_s else "absence" if code.absent_s else "none"
    if not DURATION_WORD.search(text):
        kind = "none"      # no length of time in the words at all ("between 9 pm and 6 am" is hours, not a duration)
    if kind == "deadline" and code_kind == "hold" and not _MISSING.search(text):
        kind = "hold"      # nothing in the words says it is missing ("stays open for over 30 s"): a hold, as the code read it
    lit = [m for m in re.finditer(rf"\b{_N_ANY}\s*-?\s*{_U_ANY}\b", text, re.IGNORECASE)]
    if len(lit) == 1:      # the one duration the words give: its number, never the model's guess ("half an hour" is 1800 s)
        mm = re.search(rf"{_NUM}\s*-?\s*{_UNIT}", lit[0].group(0), re.IGNORECASE)
        if mm:
            secs = min(_num(mm.group("num")) * _UNIT_S[mm.group("unit").lower()], MAX_S) if kind != "none" else secs
    if kind == "none" or secs <= 0:
        out = code      # the model saw no time condition: the clear forms the code read stand
    else:
        code_secs = code.due_s or code.hold_s or code.absent_s
        n = code_secs if code_kind == kind and code_secs else secs
        if kind == "deadline":
            out.due_s = n
        elif kind == "hold":
            out.hold_s = n
        else:
            out.absent_s, out.absent_kind = n, ("motion" if MOTION_CUE.search(text) else "person")
        rest = " ".join(str(model.get("rest") or "").split())
        for lab in set(re.findall(r"\bP\d+\b", rest)) - set(re.findall(r"\bP\d+\b", text, re.IGNORECASE)):
            rest = re.sub(rf"\b{lab}\b", "the person", rest)      # a label the instruction did not name (copied from an example)
        rw, tw = _words(rest), _words(text)
        shared = {w for w in rw if w in tw or any(w[:3] == x[:3] for x in tw)}      # "stands" for "stood", "drinks" for "drink"
        if rest and rw and not rw - shared - _REST_OK:      # 5 Dec 2026: no content word the user did not say ("drink" -> "drinks water")
            out.text = rest
        elif code_kind != kind:
            out.text = text      # the code's text was cut for another kind: plan the whole instruction
    if out.due_s:      # a deadline watches the action itself: never a negative ("nobody has opened" -> "someone has opened")
        t2 = re.sub(r"\b(?:nobody|no one|noone)\b", "someone", out.text, flags=re.IGNORECASE)
        t2 = NEGATION.sub("", t2)
        out.text = " ".join(re.sub(r"\b(?:still|yet)\b", "", t2, flags=re.IGNORECASE).split())
    if not out.hours:
        a, b = _hhmm(model.get("from")), _hhmm(model.get("to"))
        if a is not None and b is not None and a != b:
            out.hours = [(a, b)]
    out.notes = []
    if out.hours:
        out.notes.append("watched only " + ", ".join(f"{fmt_min(a)}-{fmt_min(b)}" for a, b in out.hours) + " (local time)")
    if out.hold_s:
        out.notes.append(f"alerts only after it lasts {fmt_s(out.hold_s)}")
    if out.absent_s:
        out.notes.append(f"alerts after {fmt_s(out.absent_s)} of absence ({out.absent_kind})")
    if out.due_s:
        out.notes.append(f"alerts if it has not happened within {fmt_s(out.due_s)} from now")
    return out
