"""5 Dec 2026: one structured call of the planner model reads what the user meant, in any wording, before any rule is made.

`read(ask, text)` -> an Intent (or None when there is no model or the call fails: the code's readings are used then):

- kind "rule": something to be told about live from now on. `instruction` is the request said again in the clear form the rest of
  the pipeline reads best ("tell me if Ashok does not drink water within 5 seconds"); `use_instruction` checks it keeps the person,
  the content words and the mode words of what was said before it replaces the text.
- kind "routine": something that should happen (N times) by a time of day -> `to_routine`.
- kind "question": a question about the past (the memory asker answers it).
- kind "chatter": not a request; the text goes on unchanged (the planner's own check answers it).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

KINDS = ("rule", "routine", "question", "chatter")
SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": list(KINDS)},
    "instruction": {"type": "string"},
    "person": {"type": "string"},
    "action": {"type": "string"},
    "by_time": {"type": "string"},
    "min_count": {"type": "integer", "minimum": 1, "maximum": 10}},
    "required": ["kind", "instruction", "person", "action", "by_time", "min_count"]}

SYSTEM = """You read what a user said to a home camera assistant and turn it into JSON. Reply with JSON only.
kind:
- rule: the user wants to be told about something seen live from now on: an event, something going on too long, nobody seen for \
a while, or something that does NOT happen within some seconds, minutes or hours from now. Asking to stop, remove or change \
rules is also a rule.
- routine: something should happen (maybe a number of times) by a TIME OF DAY (by 9 PM, before noon, by 21:00) and the user \
wants to know if it did not.
- question: the user asks about what already happened (what did P1 do, when did someone come in, how many times did she drink).
- chatter: not a request (thanks, noise, half a sentence).
instruction (rule only, else ""): the request said again as one clear sentence, "tell me when ..." or "tell me if ...":
- keep the person exactly as said (P2, Ashok, someone, the man in the red shirt); never invent a label;
- keep every action, object, place and alternative; keep the words also, stop, only, instead, no longer;
- write every length of time as digits and a unit ("within 5 seconds", "for more than 2 minutes", "for 1 hour");
- write hours of the day as "between 22:00 and 06:00" ("at night" is between 22:00 and 06:00);
- something that should happen but might not: "tell me if <who> does not <action> within <time>";
- something that goes on too long: "tell me if <who> <action> for more than <time>";
- no movement or nobody seen for some time: "tell me if <who> has not moved for <time>", "tell me if nobody is in <place> for <time>";
- keep every condition ("and nobody is near it", "while the baby sleeps").
person, action, by_time, min_count (routine only, else "", "", "", 1): who ("" for anyone), the action in a few words \
("take medicine"), the time of day in 24-hour HH:MM, and how many times (1 if not said).
Examples:
User: tell me if ashok doesnt drink within next 5 seconds
{"kind":"rule","instruction":"tell me if ashok does not drink within 5 seconds","person":"","action":"","by_time":"","min_count":1}
User: give P2 ten minutes to take his pills, otherwise let me know
{"kind":"rule","instruction":"tell me if P2 does not take his pills within 10 minutes","person":"","action":"","by_time":"","min_count":1}
User: if grandma lies on the floor more than half a minute I need to know
{"kind":"rule","instruction":"tell me if grandma lies on the floor for more than 30 seconds","person":"","action":"","by_time":"","min_count":1}
User: at night ping me when the front door opens
{"kind":"rule","instruction":"tell me when the front door opens between 22:00 and 06:00","person":"","action":"","by_time":"","min_count":1}
User: ashok hasn't moved for 10 minutes, tell me
{"kind":"rule","instruction":"tell me if ashok has not moved for 10 minutes","person":"","action":"","by_time":"","min_count":1}
User: remind me if P1 has not taken medicine by 9 PM
{"kind":"routine","instruction":"","person":"P1","action":"take medicine","by_time":"21:00","min_count":1}
User: make sure mom drinks water twice before 9 pm
{"kind":"routine","instruction":"","person":"mom","action":"drink water","by_time":"21:00","min_count":2}
User: how many times did P1 drink water today
{"kind":"question","instruction":"","person":"","action":"","by_time":"","min_count":1}
User: thank you for watching
{"kind":"chatter","instruction":"","person":"","action":"","by_time":"","min_count":1}"""

MODE_WORDS = ("also", "stop", "only", "instead", "no longer", "remove", "clear", "forget", "drop", "ignore", "too")
_HHMM = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")
_ANYONE = re.compile(r"^(?:|someone|somebody|anyone|anybody|any one|a person|the person|people|everyone)$", re.IGNORECASE)


@dataclass
class Intent:
    kind: str
    instruction: str = ""
    person: str = ""
    action: str = ""
    by_time: str = ""
    min_count: int = 1


def read(ask, text: str) -> Intent | None:
    """The model's reading of `text`, or None (no `ask`, a failed call or an answer that is not the schema)."""
    if not callable(ask) or not (text or "").strip():
        return None
    try:
        got = json.loads(ask(SYSTEM, " ".join(text.split()), SCHEMA, "intent"))
    except Exception as e:  # noqa: BLE001 - the code's readings are used
        print(f"[intent] read failed ({type(e).__name__}); the code's reading is used", flush=True)
        return None
    if not isinstance(got, dict) or got.get("kind") not in KINDS:
        return None
    try:
        n = min(max(int(got.get("min_count") or 1), 1), 10)
    except (TypeError, ValueError):
        n = 1
    return Intent(kind=got["kind"], instruction=" ".join(str(got.get("instruction") or "").split()),
                  person=" ".join(str(got.get("person") or "").split()), action=" ".join(str(got.get("action") or "").split()),
                  by_time=str(got.get("by_time") or "").strip(), min_count=n)


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (s or "").lower()) if len(w) > 2}


def _labels(s: str) -> set[str]:
    return {x.upper() for x in re.findall(r"\bP\d+\b", s or "", re.IGNORECASE)}


# words a clear sentence may add or drop without changing what is watched (request words, time words, numbers in words)
FILLER = set("""tell when does not within for more than between and the seconds second secs sec minutes minute mins min hours hour hrs
let know alert notify someone somebody anyone doesn didn don isn hasn doesnt didnt dont isnt hasnt has have had did will would
next otherwise unless give please need want ping warn inform message you can could just right now from after before until longer
over least half couple few night morning evening afternoon day daytime overnight one two three four five six seven eight nine ten
fifteen twenty thirty forty sixty ninety still yet him her them his its their she they should must needs make sure keep eye watch""".split())  # noqa: SIM905


def use_instruction(intent: Intent, text: str) -> str:
    """The text the rule pipeline plans: the model's clear sentence when it keeps what was said, else `text` unchanged."""
    new = intent.instruction
    if intent.kind != "rule" or not new or new.lower() == " ".join(text.split()).lower():
        return text
    said = text.lower()
    if _labels(new) - _labels(text):
        return text      # a label the user did not say
    for w in MODE_WORDS:
        if re.search(rf"\b{w}\b", said) and not re.search(rf"\b{w}\b", new.lower()):
            return text  # "also", "stop", "instead" decide add/remove/replace: never lost
    nw, tw = _words(new) - FILLER, _words(text)
    if not nw:
        return text
    kept = {w for w in nw if w in tw or any(w[:4] == x[:4] for x in tw if len(x) >= 4)}
    if len(kept) < 0.7 * len(nw):
        return text      # the model added content the user did not say
    if _words(text) - FILLER - {w for w in tw if any(w[:4] == x[:4] for x in nw)}:
        return text      # the model dropped content the user said
    return new


def by_min(intent: Intent) -> int | None:
    m = _HHMM.match(intent.by_time or "")
    if not m or int(m.group(1)) > 24 or int(m.group(2)) > 59:
        return None
    return (int(m.group(1)) * 60 + int(m.group(2))) % (24 * 60)


def person_of(intent: Intent) -> str | None:
    """None for anyone, "P<n>" for a label ("person 2" -> "P2"), else the name as said."""
    p = " ".join(intent.person.split())
    if _ANYONE.match(p):
        return None
    m = re.match(r"^(?:p|person\s*)(\d+)$", p, re.IGNORECASE)
    return f"P{m.group(1)}" if m else p
