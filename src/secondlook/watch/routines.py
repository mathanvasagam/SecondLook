"""Routine checks ("remind me if P1 has not taken medicine by 9 PM", "tell me if someone drank water fewer than 3 times by 8 PM").

A routine names an action (a rule label or action words), a person (a P-label, an opt-in name, or None = anyone), the number of times
it should happen in a local day (`min_count`) and a local deadline (`by_min`, minutes after midnight in the page's time zone). At
the deadline the live server counts today's occurrences (counting.count_from_rows over the memory rows of the day) and `evaluate`
says met / missed; a missed routine is reported once per local day (`RoutineStore.due`). CPU only, deterministic regex parsing.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from secondlook.watch import temporal as TM

MAX_ROUTINES = 32
FILE = "routines.json"
_NUM_WORDS = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10}
_NUM = r"\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten"
_CLOCK = r"(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>a\.?m\.?|p\.?m\.?)?|(?P<w>noon|midnight)"
_NEG = (r"(?:(?:has|have|had|did|does|do)\s*(?:not|n't)|hasn't|haven't|hadn't|didn't|doesn't|don't|not)\s+"
        r"(?:yet\s+)?")
ROUTINE = re.compile(
    r"^\W*(?:please\s+)?(?:remind me|tell me|let me know|alert me|notify me|warn me)\s+(?:if|when)\s+"
    r"(?P<who>P\d+|person\s+\d+|someone|somebody|anyone|anybody|[A-Za-z][A-Za-z'.-]{0,31}(?:\s(?-i:[A-Z])[A-Za-z'.-]{0,31})?)\s+"
    r"(?P<neg>" + _NEG + r")?(?P<what>[a-z][a-z' -]{1,60}?)"
    r"(?:\s+(?:(?P<fewer>fewer than|less than|under)\s+(?P<n>" + _NUM + r")\s+times?|(?P<n2>once|twice)|"
    r"(?:at least\s+)?(?P<n3>" + _NUM + r")\s+times?))?"
    r"\s+(?:by|before)\s+(?:" + _CLOCK + r")(?:\s+(?:today|tonight|every day|each day|daily))?\W*$",
    re.IGNORECASE,
)
ANYONE = re.compile(r"^(?:someone|somebody|anyone|anybody)$", re.IGNORECASE)
LABEL = re.compile(r"^P\d+$")


@dataclass
class Routine:
    what: str                       # action words or a rule label ("take medicine", "drinks water")
    by_min: int                     # local deadline, minutes after midnight
    min_count: int = 1
    tz_offset_min: int = 0          # JavaScript getTimezoneOffset() of the page that made it (India = -330)
    person: str | None = None       # "P1", an opt-in name, or None (anyone)
    name: str = ""                  # the sentence shown in the list
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    slot: int = 0                   # the camera slot it was made from: only that camera's sessions are counted (older files: 0)

    def __post_init__(self) -> None:
        self.what = " ".join(str(self.what or "").split())[:80]
        if not self.what:
            raise ValueError("a routine needs an action")
        self.by_min = int(self.by_min)
        if not 0 <= self.by_min <= TM.DAY_MIN:
            raise ValueError("the deadline must be a time of day")
        if self.by_min == 0:      # "by midnight" / "by 12 am": the end of the day, not its first minute (always past)
            self.by_min = TM.DAY_MIN
        self.slot = int(self.slot or 0)
        if not 0 <= self.slot < 64:
            raise ValueError("slot out of range")
        self.min_count = int(self.min_count)
        if not 1 <= self.min_count <= 50:
            raise ValueError("the count must be 1-50")
        self.tz_offset_min = int(self.tz_offset_min or 0)
        if not -14 * 60 <= self.tz_offset_min <= 14 * 60:
            raise ValueError("tz_offset_min out of range")
        self.person = (" ".join(str(self.person).split()) or None) if self.person else None
        if self.person and LABEL.match(self.person.upper()):
            self.person = self.person.upper()
        if not self.name:
            who = self.person or "someone"
            times = "" if self.min_count == 1 else f" at least {self.min_count} times"
            self.name = f"{who}: {self.what}{times} by {by_text(self.by_min)}"


def by_text(by_min: int) -> str:
    """The deadline as words in the list: "21:00", or "midnight" for the end of the day."""
    return "midnight" if by_min >= TM.DAY_MIN else TM.fmt_min(by_min)


def _num(s: str | None) -> int | None:
    if not s:
        return None
    s = s.lower()
    return int(s) if s.isdigit() else _NUM_WORDS.get(s)


def _clock(m: re.Match) -> int | None:
    if m.group("w"):
        return 12 * 60 if m.group("w").lower() == "noon" else 0
    h, mi = int(m.group("h")), int(m.group("m") or 0)
    ap = (m.group("ap") or "").lower().replace(".", "")
    if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
        return None
    if ap == "pm" and h != 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    return h * 60 + mi


def parse_routine(text: str, tz_offset_min: int = 0) -> Routine | None:
    """The routine of an instruction, or None when the text is not one."""
    m = ROUTINE.match(text or "")
    if m is None or not (m.group("neg") or m.group("fewer")):
        return None
    by = _clock(m)
    if by is None:
        return None
    who = " ".join(m.group("who").split())
    if re.match(r"^person\s+\d+$", who, re.IGNORECASE):
        who = "P" + who.split()[-1]
    elif LABEL.match(who.upper()):
        who = who.upper()
    person = None if ANYONE.match(who) else who
    n = _num(m.group("n")) or _num(m.group("n2")) or _num(m.group("n3")) or 1
    what = re.sub(r"\b(?:yet|already)\b", " ", m.group("what")).strip()
    if not what:
        return None
    return Routine(what=what, by_min=by, min_count=n, tz_offset_min=tz_offset_min, person=person)


def local_day(wall_s: float, tz_offset_min: int) -> int:
    """The local day number (days since 1970-01-01 in the page's zone) of epoch seconds."""
    return int((wall_s / 60.0 - tz_offset_min) // TM.DAY_MIN)


def day_start_s(wall_s: float, tz_offset_min: int) -> float:
    """Epoch seconds of the local midnight that starts the day of `wall_s`."""
    return (local_day(wall_s, tz_offset_min) * TM.DAY_MIN + tz_offset_min) * 60.0


def decide_day(r: Routine, now_s: float) -> int | None:
    """The local day whose deadline has passed at `now_s` and is to be decided: today once its deadline passed; for a midnight
    deadline (by_min = DAY_MIN) the day before, decided from the next local midnight; None before today's deadline."""
    if r.by_min >= TM.DAY_MIN:
        return local_day(now_s, r.tz_offset_min) - 1
    if TM.local_minutes(now_s, r.tz_offset_min) >= r.by_min:
        return local_day(now_s, r.tz_offset_min)
    return None


def evaluate(r: Routine, occurrences_today: int, now_s: float) -> str:
    """"met" (enough times today), "missed" (the deadline passed without enough), else "due"."""
    if occurrences_today >= r.min_count:
        return "met"
    if TM.local_minutes(now_s, r.tz_offset_min) >= r.by_min:
        return "missed"
    return "due"


class RoutineStore:
    """The routines and the day each was last reported missed, as JSON under the history root."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.items: dict[str, Routine] = {}
        self.reported: dict[str, int] = {}       # routine id -> local day it was reported missed (or checked met)
        if self.path is not None and self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                for d in raw.get("routines", []):
                    r = Routine(**d)
                    self.items[r.id] = r
                self.reported = {k: int(v) for k, v in (raw.get("reported") or {}).items() if k in self.items}
            except (OSError, ValueError, TypeError, AttributeError):
                self.items, self.reported = {}, {}

    def list(self) -> list[Routine]:
        with self.lock:
            return list(self.items.values())

    def add(self, r: Routine, now_s: float | None = None) -> Routine:
        """Add a routine. One made after today's deadline is first decided tomorrow (today is not reported as missed at once)."""
        now_s = time.time() if now_s is None else now_s
        with self.lock:
            if len(self.items) >= MAX_ROUTINES:
                raise ValueError(f"at most {MAX_ROUTINES} routines")
            self.items[r.id] = r
            day = decide_day(r, now_s)
            if day is not None:
                self.reported[r.id] = day
            self._save()
        return r

    def delete(self, rid: str) -> bool:
        with self.lock:
            had = self.items.pop(rid, None) is not None
            self.reported.pop(rid, None)
            self._save()
        return had

    def due(self, now_s: float, count_fn) -> list[dict]:
        """The routines whose deadline passed today and that were not decided today: each is counted (`count_fn(routine, lo_ms,
        hi_ms) -> int`, the occurrences between local midnight and now) and decided once per local day. -> the missed ones as
        `routine_missed` events."""
        out = []
        with self.lock:
            todo = [(r, d) for r in self.items.values()
                    if (d := decide_day(r, now_s)) is not None and self.reported.get(r.id) != d]
        for r, day in todo:
            lo_s = (day * TM.DAY_MIN + r.tz_offset_min) * 60.0
            hi_s = min(now_s, lo_s + TM.DAY_MIN * 60.0)
            try:
                n = int(count_fn(r, int(lo_s * 1000), int(hi_s * 1000)))
            except Exception:  # noqa: BLE001, S112 - a store failure: tried again at the next tick
                continue
            with self.lock:
                if r.id not in self.items:
                    continue
                self.reported[r.id] = day
                self._save()
            if n < r.min_count:      # the day's deadline has passed: too few is missed
                out.append({"type": "routine_missed", "routine": r.id, "name": r.name, "what": r.what, "person": r.person,
                            "count": n, "min_count": r.min_count, "by": by_text(r.by_min)})
        return out

    def drop_person(self, name: str) -> list[str]:
        """The routines that name `name` (case-insensitive) are deleted (a forgotten name). -> their ids."""
        key = " ".join(str(name or "").split()).lower()
        with self.lock:
            gone = [rid for rid, r in self.items.items() if r.person and r.person.lower() == key]
            for rid in gone:
                self.items.pop(rid, None)
                self.reported.pop(rid, None)
            if gone:
                self._save()
        return gone

    def to_dict(self, r: Routine) -> dict:
        return {**asdict(r), "by": by_text(r.by_min)}

    def _save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"routines": [asdict(r) for r in self.items.values()], "reported": self.reported}),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass
