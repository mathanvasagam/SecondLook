"""T53/T56: an instruction in plain language -> a validated plan -> a new watch list. The model is reached
only through the `ask` function given to plan_chain."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

MODES = ("replace", "add", "remove", "clear")
MAX_OPTIONS = 4          # option letters of vlm/mcq.py go A.. ; one more letter is "none of these"
MAX_ITEMS = 8

# ---- T56: the plan is a chain of small constrained text-only calls; structure is enforced by schema and code
MODE_DEFS = {
    "replace": "replace: the user names new things to watch for, without saying also.",
    "add": 'add: the user says also, too, in addition or "and also" about new things to watch for.',
    "remove": "remove: the user says stop, drop, ignore or no longer for SOME named items of the current list.",
    "clear": "clear: the user wants to stop everything: nothing more, forget it all, that is enough.",
}
# T293: the mode step answers only MODES. T242 (C-4) had added a "none" mode ("the text is not an instruction ... a half sentence ...");
# the planner models answered it for valid short instructions at temperature 0 ("tell me when someone is standing", "... is reading",
# "... is writing" in logs/t252/gpu and logs/t290/gpu/smoke2; docs/PLAN_T293.md). Text that is not an instruction is rejected by code
# (`is_instruction`, before any model call in FastPlanner.plan), never by the model.
CHAIN_MODES = MODES
NOT_INSTRUCTION = "I did not catch an instruction. Try: tell me when someone sits down."
# T242 (C-4): an instruction has one of these words (or starts with a person, "P1: drinking"); anything else never reaches the planner
_INSTRUCTION_CUE = re.compile(
    r"\b(?:tell|alert|notify|let me know|warn|inform|ping|watch|track|monitor|follow|observe|update|report|check|detect|spot|flag|keep an eye|look out|stop|clear|forget|remove|drop|ignore|only|also|add|no longer)\b"
    r"|^\W*(?:P\d+|person\s+\d+|the selected person|the person)\b", re.IGNORECASE)      # "the person": a P<n> after split_scope


def is_instruction(text: str) -> bool:
    """T242 (C-4): does `text` look like an instruction at all? Noise and chatter from push-to-talk ("Thank you for watching.", "you",
    another language) have none of the cue words and are answered with NOT_INSTRUCTION instead of becoming (or clearing) a rule."""
    return bool(_INSTRUCTION_CUE.search(" ".join((text or "").split())))
MODE_SYSTEM = """You classify an instruction about what to watch for in a live camera. Current watch list: {current}
Answer with one mode:
{defs}
If the instruction stops something AND names new events to be told about, answer replace.
Reply with JSON only."""
REMOVE_SYSTEM = """The user wants to stop watching some items of the current watch list: {current}
List ONLY the items of the list that the instruction asks to stop. Reply with JSON only."""
EVENTS_SYSTEM = """You list the events a user wants to be told about when they happen in a live camera.
List ONLY the events the user wants to be told about, each as an object with "label" (a short name) and "question" \
(a yes/no question about the last few seconds of video).
The question keeps EVERY action, alternative ("or"), object and person of the user's wording; never drop or generalise one.
The label may be short, but it must not drop an alternative (opening or closing a window -> "window opened or closed").
Never list something the user asks to stop watching.
If the user asks to track, monitor, or update on any action by a person or object, produce a concrete yes/no watch item (e.g. "Is the red shirt guy performing a noticeable action or activity?").
Things offered as choices ("which: a, b", "whether it is a, b or c", "where: a, b or c", "is it a or b") are not events.
Examples:
User: tell me when the kettle boils over or a cat jumps on the shelf
{"events":[{"label":"kettle boiling over","question":"Is the kettle boiling over?"},{"label":"cat on shelf","question":"Is a cat jumping on the shelf?"}]}
User: tell me when a car arrives, and say whether it is red or blue
{"events":[{"label":"car arriving","question":"Is a car arriving?"}]}
Reply with JSON only."""
CHOICE_SYSTEM = """Does the user ask to be told WHICH of several alternatives applies (words like which, whether, where, \
"is it a or b")? Reply with "asks_choice" (true or false) and "options" (the alternatives the user named, in the user's own words).
A request to be told WHEN something happens is not a choice; then options is empty.
Examples:
User: when the post arrives, tell me where: porch, garage or hall
{"asks_choice":true,"options":["porch","garage","hall"]}
User: tell me when the kettle boils over
{"asks_choice":false,"options":[]}
Reply with JSON only."""

EVENTS_SCHEMA = {"type": "object", "properties": {"events": {"type": "array", "minItems": 1, "maxItems": MAX_ITEMS, "items": {
    "type": "object", "properties": {"label": {"type": "string"}, "question": {"type": "string"}},
    "required": ["label", "question"]}}}, "required": ["events"]}
CHOICE_SCHEMA = {"type": "object", "properties": {"asks_choice": {"type": "boolean"},
                                                  "options": {"type": "array", "items": {"type": "string"},
                                                              "maxItems": MAX_OPTIONS + 2}},
                 "required": ["asks_choice", "options"]}


def mode_schema(modes) -> dict:
    return {"type": "object", "properties": {"mode": {"type": "string", "enum": list(modes)}}, "required": ["mode"]}


def remove_schema(labels) -> dict:
    return {"type": "object", "properties": {"remove": {"type": "array", "items": {"type": "string", "enum": list(labels)},
                                                        "minItems": 1, "maxItems": MAX_ITEMS}}, "required": ["remove"]}


def events_system(options: list[str]) -> str:
    """The events prompt; the alternatives the user named (from the choice step) are listed as not-events."""
    if not options:
        return EVENTS_SYSTEM
    return EVENTS_SYSTEM.replace("Examples:", f"The user's alternatives, which are NOT events: {', '.join(options)}.\nExamples:", 1)


def chain_modes(current: list[str]) -> tuple[str, ...]:
    """The modes the mode step may answer: every one with a current list, else replace / clear (T293: no "none")."""
    return CHAIN_MODES if current else ("replace", "clear")


def step_prompts(current: list[str], shown: list[str] | None = None) -> dict[str, str]:
    """The system prompt of every step for a current list. T236: `shown` (default `current`) is the part of the list written into the
    prompts when all of it does not fit the model (the newest labels); the modes still follow `current`."""
    cur = "; ".join(current if shown is None else shown) or "(empty)"
    modes = chain_modes(current)
    return {"mode": MODE_SYSTEM.replace("{current}", cur).replace("{defs}", "\n".join(MODE_DEFS[m] for m in modes)),
            "remove": REMOVE_SYSTEM.replace("{current}", cur), "events": EVENTS_SYSTEM, "choice": CHOICE_SYSTEM}


class PlanError(ValueError):
    """The instruction could not be turned into a usable plan; the message is readable. `notes`: the step outputs."""

    def __init__(self, msg: str, notes: list[str] | None = None) -> None:
        super().__init__(msg)
        self.notes = list(notes or [])


@dataclass
class WatchItem:
    label: str
    question: str
    scope: str = "everyone"      # T77: everyone | P<n> (a session person)
    scene_q: str = ""            # T97: the question about the scene, before it was scoped to a person
    phrase: str = ""             # T242 (C-1): the action phrase the person check asks about ("drinks", "is standing up"); "" = from the question
    tier: str = ""               # sensitivity tier (watch/sensitivity.py): high_recall | balanced | high_precision; "" = balanced
    hold_s: float = 0.0          # the condition must hold this long before an alert (watch/temporal.py)
    absent_s: float = 0.0        # an absence rule fires after this many seconds without the subject; 0 = at once
    absent_kind: str = ""        # "person" | "motion" (motion is read as no person in view)
    hours: list = field(default_factory=list)      # [(start_min, end_min)] local-time windows; empty = always
    tz_offset_min: int | None = None               # the page's getTimezoneOffset() when the rule was made (None = UTC)
    zone: str = ""               # item 9: a zone rule's zone name (watch/zones.py); "" = not a zone rule
    zone_kind: str = ""          # item 9: enter | exit | inside
    level: str = ""              # UI redesign section 4: "urgent" | "notice"; "" = from the rule's words (sensitivity.default_level)
    paused_until: float = 0.0    # per-rule snooze: wall time (epoch s) until which the rule is not watched; 0 = not paused
    due_s: float = 0.0           # a deadline rule ("doesn't drink water within 5 s"): the action is watched; alert if it is missing
    due_at: float = 0.0          # ... at this loop time (set when the rule is made); 0 = not a deadline rule

    def alert_level(self) -> str:
        """The rule's alert level: its own, else Urgent for life-safety wording, else Notice."""
        from secondlook.watch.sensitivity import LEVELS, default_level
        return self.level if self.level in LEVELS else default_level(f"{self.label} {self.question}")

    def conditions(self) -> dict:
        """The time, sensitivity and level fields that are set, for events, the rule list and history."""
        out: dict = {"tier": self.tier or "balanced", "level": self.alert_level()}
        if self.hold_s:
            out["hold_s"] = self.hold_s
        if self.absent_s:
            out["absent_s"], out["absent_kind"] = self.absent_s, self.absent_kind or "person"
        if self.hours:
            out["hours"] = [list(h) for h in self.hours]
        if self.due_s:
            out["due_s"], out["due_at"] = self.due_s, self.due_at
        if self.zone:
            out["zone"], out["zone_kind"] = self.zone, self.zone_kind
        return out


@dataclass
class Decide:
    when: list[str]
    options: list[str]
    instruction: str = ""      # the user's own words; the loop builds the question from them


@dataclass
class Plan:
    mode: str
    watch: list[WatchItem] = field(default_factory=list)
    decide: Decide | None = None
    notes: list[str] = field(default_factory=list)     # repairs made by the code (parse_plan, plan_chain), readable; T220: only repairs
    steps: list[str] = field(default_factory=list)     # T220: the raw answer of every model call of plan_chain ("mode: {...}"), or "fast path ..."

    def to_dict(self) -> dict:
        return {"mode": self.mode, "watch": [{"label": w.label, "question": w.question, **w.conditions()} for w in self.watch],
                "decide": None if self.decide is None else
                {"when": list(self.decide.when), "options": list(self.decide.options),
                 "instruction": self.decide.instruction}}


_ASKS = re.compile(r"\b(which|where|whether|what|how|who|say if|tell me if|let me know if)\b", re.IGNORECASE)


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def rule_id(question: str, scope: str = "everyone", camera: str = "") -> str:
    """A rule's identity across sessions and label rewrites: 12 hex of the sha1 of the camera id, the scope and the normalised
    question (lowercase, whitespace collapsed, trailing punctuation removed). Ratings of alerts are keyed by it."""
    q = re.sub(r"[\s.,;:!?]+$", "", _norm(question or ""))
    key = "\x1f".join((str(camera or "").strip(), _norm(scope or "everyone"), q))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def match_label(name: str, labels: list[str]) -> str | None:
    """The existing label that `name` means: exact (case-insensitive), then one contains the other."""
    n = _norm(name)
    if not n:
        return None
    for lab in labels:
        if _norm(lab) == n:
            return lab
    hits = [lab for lab in labels if n in _norm(lab) or _norm(lab) in n]
    if len(hits) == 1:
        return hits[0]
    words = set(n.split())
    hits = [lab for lab in labels if words & set(_norm(lab).split())]
    return hits[0] if len(hits) == 1 else None


_ALSO = re.compile(r"\b(add|adding|added|also|too|in addition|as well|plus|another|along with|and also|additionally|besides)\b",
                   re.IGNORECASE)
_NEW_EVENTS = re.compile(r"\b(tell me|let me know|alert me|notify me|watch for|which|whether)\s+(when|if|which|whether|where|for|a|an|the|someone|anyone)\b", re.IGNORECASE)
_ARTICLES = {"the", "a", "an", "for", "and"}
_CUE = re.compile(r"\b(which|whether)\b", re.IGNORECASE)
_CLEAR_CUE = re.compile(r"\b(stop|clear|forget|cancel|no longer|enough|nothing|quit|turn off|remove|drop|ignore|reset)\b|"
                        r"\b(?:do not|don't|dont)\s+(?:tell|alert|notify|watch)", re.IGNORECASE)
_LEAD_ALSO = re.compile(r"^\W*(also|and also|add|adding|in addition|additionally|plus)\b", re.IGNORECASE)


def stems(text: str) -> set[str]:
    return {w[:4] for w in re.findall(r"[a-z]{3,}", text.lower())}


def parse_plan(text: str, instruction: str | None = None, current: list[str] | None = None) -> Plan:
    """Raw model text -> Plan. Raises PlanError (readable) on bad JSON, unknown mode, empty label or question.
    Repairs (listed in Plan.notes): options that also are watch items (exact label) leave the watch list; with the
    user's `instruction`, a decision none of whose options the user wrote is dropped (an invented decision), unless
    ALL its options occur in the instruction (stem match; never dropped). Options the user did not write, with two or
    more `when` labels, are replaced by those labels. Mode remove without labels is clear when the instruction names
    no label of `current`."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError) as e:
        raise PlanError(f"the plan is not valid JSON ({e})") from e
    if not isinstance(d, dict):
        raise PlanError("the plan is not a JSON object")
    mode = d.get("mode")
    if mode not in MODES:
        raise PlanError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    raw = d.get("watch") or []
    if not isinstance(raw, list):
        raise PlanError("'watch' is not a list")
    watch = []
    for w in raw:
        if not isinstance(w, dict):
            raise PlanError("a watch item is not an object")
        label = str(w.get("label") or "").strip()
        question = str(w.get("question") or "").strip()
        if not label:
            raise PlanError("a watch item has an empty label")
        if mode in ("replace", "add") and not question:
            raise PlanError(f"watch item {label!r} has an empty question")
        watch.append(WatchItem(label, question))
    dec = d.get("decide")
    decide = None
    options_from_when = False
    notes: list[str] = []
    if dec is not None:
        if not isinstance(dec, dict):
            raise PlanError("'decide' is not an object")
        opts = dec.get("options")
        if not isinstance(opts, list):
            raise PlanError("decide.options is not a list")
        options = [str(o).strip() for o in opts]
        if not options or any(not o for o in options):
            raise PlanError("decide.options is empty or has an empty option")
        if len(options) > MAX_OPTIONS:
            raise PlanError(f"decide has {len(options)} options; at most {MAX_OPTIONS}")
        w = dec.get("when")
        when = [str(x).strip() for x in w] if isinstance(w, list) else [str(w or "").strip()]
        when = [x for x in dict.fromkeys(when) if x]
        if not when:
            raise PlanError("decide needs 'when'")
        decide = Decide(when, options, instruction or "")
        if instruction is not None:
            ist = stems(instruction)
            in_ins = [bool(stems(o)) and stems(o) <= ist for o in options]
            asks = bool(_ASKS.search(instruction))
            if all(in_ins):
                pass                                  # the user wrote every option: never dropped
            elif asks and any(_norm(o) in _norm(instruction) for o in options):
                pass
            elif asks and not any(in_ins) and len(when) >= 2:
                options_from_when = True
                notes.append(f"options {options} are not in the instruction; used the when labels {when} as options")
            else:
                decide = None
                notes.append(f"dropped a decision the instruction does not ask for (options {options})")
    if decide is not None and mode in ("replace", "add"):
        opt = {_norm(o) for o in decide.options}
        kept = [x for x in watch if _norm(x.label) not in opt]
        if len(kept) < len(watch):
            notes.append(f"removed watch items that are decision options: {[x.label for x in watch if x not in kept]}")
            watch = kept
    if decide is not None and options_from_when:
        decide.options = list(decide.when)[:MAX_OPTIONS]
    if decide is not None and instruction is not None and mode in ("replace", "add"):
        ins = {w[:4] for w in re.findall(r"[a-z]{4,}", instruction.lower())}
        made_up = [x for x in watch if not ({w[:4] for w in re.findall(r"[a-z]{4,}", x.label.lower())} & ins)]
        if made_up and len(made_up) < len(watch):
            notes.append(f"removed watch items the instruction does not mention: {[x.label for x in made_up]}")
            watch = [x for x in watch if x not in made_up]
            gone = {_norm(x.label) for x in made_up}
            decide.when = [x for x in decide.when if _norm(x) not in gone] or [watch[0].label]
    if (mode == "remove" and not watch and current is not None and instruction is not None
            and not any(stems(lab) & stems(instruction) for lab in current)):
        raise PlanError(f"nothing on the watch list matches {instruction!r}")
    if mode == "replace" and not watch and decide is None:
        mode = "clear"          # "replace with nothing" is "forget everything"
    if mode in ("replace", "add") and not watch:
        raise PlanError(f"mode {mode!r} needs at least one watch item")
    if mode == "remove" and not watch:
        raise PlanError("mode 'remove' needs the labels to remove")
    if len(watch) > MAX_ITEMS:
        raise PlanError(f"too many watch items ({len(watch)} > {MAX_ITEMS})")
    return Plan(mode, watch, decide, notes)


_STOP = {"the", "and", "for", "that", "this", "then", "with"}


_CUE_PHRASE = re.compile(r"\b(?:tell me|let me know|alert me|notify me|inform me|ping me|warn me)\s+(?:when|whenever|if|as soon as)\s+(.+)",
                         re.IGNORECASE | re.DOTALL)
_PHRASE_END = re.compile(r"[;:.!?]|,\s*(?:and\s+)?(?:say|tell|let|which|whether|where)\b|\s+and\s+(?:say|tell me|let me)\b", re.IGNORECASE)
_PHRASE_SPLIT = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.IGNORECASE)
_SUBJECT = re.compile(r"^(?:someone|anyone|somebody|anybody|a person|the person)\s+(?:is|are)?\s*", re.IGNORECASE)
_NO_CONTENT = {"the", "and", "for", "that", "this", "then", "with", "who", "was", "are", "has", "any", "one", "some", "someone",
               "anyone", "somebody", "anybody", "person", "people", "does", "did", "its", "his", "her", "their", "when", "while"}
_KEEP_SHORT = {"no", "not", "up", "on", "in", "off", "out", "at"}
_INDEF_PRON = {"nothing", "something", "anything", "everything", "nobody"}
_WATCH_APPEAR_RE = re.compile(r"^(?:only\s+)?watch\s+(?:only\s+)?(?P<subj>.+?)\s+for\s+(?P<act>.+)$", re.IGNORECASE)
_APPEARANCE_RE = re.compile(r"\b(?:in|with|wearing)\s+(?:a\s+|an\s+|the\s+)?[a-z]+", re.IGNORECASE)


def _content_words(text: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _NO_CONTENT}
    words |= set(re.findall(r"\b(?:no|up|on|in|at|p\d+)\b", text.lower()))
    return words


def _has_word(word: str, words: set[str]) -> bool:
    """`word` or an inflection of it (carry/carrying/carries: a shared 4-letter start; run/running)."""
    if len(word) <= 2 or word in _KEEP_SHORT or re.fullmatch(r"p\d+", word):
        return word in words
    k = word[:4]
    return any(len(w) > 2 and w not in _KEEP_SHORT and not re.fullmatch(r"p\d+", w)
               and (w.startswith(k) or word.startswith(w[:4])) for w in words)


def action_phrase(instruction: str) -> str:
    """The text the user wrote after "tell me when ...", cut at a choice clause; "" when the instruction has no such cue."""
    m = _CUE_PHRASE.search(instruction)
    if m is None:
        return ""
    end = _PHRASE_END.search(m.group(1))
    return (m.group(1)[:end.start()] if end else m.group(1)).strip()


def _as_question(phrase: str) -> str:
    """"Is someone <phrase>?" when the phrase (after a leading "someone is") starts with an -ing word, else "Is it true that <phrase>?"."""
    p = _SUBJECT.sub("", phrase, count=1)
    first = p.split(" ", 1)[0]
    return f"Is someone {p}?" if _ing(first) else f"Is it true that {phrase}?"


_PHRASE_SUBJ = re.compile(
    r"^(?:someone|anyone|somebody|anybody|a person|the person|people|P\d+|"
    r"a man|the man|a woman|the woman|a child|the child|a boy|the boy|a girl|the girl|"
    r"he|she|they)\s+(?:(?:is|are)\s+)?",
    re.IGNORECASE,
)


def action_of(phrase: str) -> str:
    """T242 (C-1): the action phrase a person check asks about, from the user's phrase: "someone drinks" -> "drinks", "someone is
    standing up" / "standing up" -> "is standing up". The judge's prompt puts "this person" in front of it."""
    p = " ".join(phrase.split()).rstrip(" .!?")
    m = _PHRASE_SUBJ.match(p)
    if m is None:
        first = p.split(" ", 1)[0]
        return f"is {p}" if _ing(first) else ""
    body = p[m.end():]
    return f"is {body}" if _ing(body.split(" ", 1)[0]) else body


def keep_user_wording(events: list[WatchItem], instruction: str) -> list[str]:
    """T204: an event question that lost a content word of the user's action phrase (an "or" alternative, an object) is replaced
    by "Is someone <phrase>?" (the user's own words). One event: the whole phrase. Several: only when the phrase splits (", " or
    " and ") into as many clauses as events and every event matches its own clause. Returns the notes of the repairs."""
    phrase = action_phrase(instruction)
    if not phrase and _APPEARANCE_RE.search(instruction or ""):
        m = _WATCH_APPEAR_RE.match(" ".join((instruction or "").split()).rstrip(" .!?"))
        if m:
            subj, act = m.group("subj").strip(), m.group("act").strip()
            phrase = f"{subj} is {act}" if _ing(act.split(" ", 1)[0]) else f"{subj} {act}"
    if not phrase or not events:
        return []
    if len(events) == 1:
        pairs = [(events[0], phrase)]
    else:
        clauses = [c for c in _PHRASE_SPLIT.split(phrase) if c.strip()]
        if len(clauses) != len(events):
            return []
        best = [max(range(len(clauses)), key=lambda i, e=e: len(_content_words(clauses[i]) & _content_words(e.label))) for e in events]
        if len(set(best)) < len(events) or any(not _content_words(clauses[b]) & _content_words(e.label) for b, e in zip(best, events)):
            return []
        pairs = [(e, clauses[b]) for b, e in zip(best, events)]
    notes = []
    for e, text in pairs:
        have = _content_words(e.question)
        missing = sorted(w for w in _content_words(text) if not _has_word(w, have))
        if missing:
            new = _as_question(text)
            notes.append(f"question {e.question!r} lacks {missing} of the user's wording; used {new!r}")
            e.question, e.phrase = new, action_of(text)
    return notes


def _toks(text: str) -> set[str]:
    return {w[:4] for w in re.findall(r"[a-z]{2,}", text.lower()) if w not in _STOP}


def _options_cover_events(options: list[str], events: list[WatchItem]) -> bool:
    """Every option is a phrase containing one event label (best word overlap, one event per option)."""
    used = set()
    for o in options:
        ot = _toks(o)
        score = [len(ot & _toks(e.label)) for e in events]
        best = max(score)
        top = [i for i, sc in enumerate(score) if sc == best]
        if best == 0 or len(top) != 1 or top[0] in used or not _toks(events[top[0]].label) < ot:
            return False
        used.add(top[0])
    return True


def too_long_message(over: int) -> str:
    """T236: what the user is told when an instruction alone does not fit the model."""
    return (f"That instruction is too long for the model ({over} tokens over its limit). Say it shorter, or give it in parts, "
            f"one rule at a time.")


def fit_prompts(current: list[str], instruction: str, room) -> tuple[dict[str, str], list[str]]:
    """T236: the step prompts that fit the model. `room(system, user) -> tokens left` (negative = over). The oldest labels of the current
    list are left out of the prompts first (their rules stay); an instruction that does not fit with the fixed steps (choice, events) raises
    PlanError with `too_long_message`. -> (prompts, notes)."""
    prompts = step_prompts(current)
    if room is None:
        return prompts, []
    over = -min(room(CHOICE_SYSTEM, instruction), room(EVENTS_SYSTEM, instruction))
    if over > 0:
        raise PlanError(too_long_message(over))
    shown = list(current)
    while shown and min(room(prompts["mode"], instruction), room(prompts["remove"], instruction)) < 0:
        shown = shown[1:]                   # the oldest label first
        prompts = step_prompts(current, shown)
    over = -min(room(prompts["mode"], instruction), room(prompts["remove"], instruction))
    if over > 0:
        raise PlanError(too_long_message(over))
    notes = [] if len(shown) == len(current) else [
        f"the prompt lists the newest {len(shown)} of {len(current)} rules (the whole list does not fit the model)"]
    return prompts, notes


def plan_chain(ask, instruction: str, current: list[str], room=None) -> Plan:
    """The instruction -> Plan by small constrained calls. `ask(system, user, schema, step) -> raw JSON text`.
    T220: the raw answer of every call goes to Plan.steps and every code repair to Plan.notes (the "repairs" of the instruction event;
    before T220 the step outputs were in the notes too, so every answer looked like a repair although each one parsed at the first
    try). A PlanError carries both. T236: `room(system, user) -> tokens left` (the model's max_model_len less the prompt and the answer):
    the prompts are made to fit (`fit_prompts`), and a call that would still not fit is a PlanError with a readable message."""
    notes: list[str] = []
    steps: list[str] = []

    def call(step: str, system: str, schema: dict) -> dict:
        if room is not None and room(system, instruction) < 0:
            raise PlanError(too_long_message(-room(system, instruction)), steps + notes)
        raw = ask(system, instruction, schema, step)
        steps.append(f"{step}: {raw}")
        try:
            d = json.loads(raw)
        except (TypeError, ValueError) as e:
            raise PlanError(f"step {step}: the answer is not valid JSON ({e})", steps + notes) from e
        if not isinstance(d, dict):
            raise PlanError(f"step {step}: the answer is not a JSON object", steps + notes)
        return d

    prompts, fit_notes = fit_prompts(current, instruction, room)
    notes.extend(fit_notes)
    modes = chain_modes(current)
    mode = call("mode", prompts["mode"], mode_schema(modes)).get("mode")
    if mode not in modes:
        raise PlanError(f"step mode: unknown mode {mode!r}; expected one of {', '.join(modes)}", steps + notes)
    if mode == "clear" and _NEW_EVENTS.search(instruction) and not _CLEAR_CUE.search(instruction):
        mode = "replace"      # 5 Dec 2026: the 4B model answered clear for "tell me if P1 drinks" (GPU probe); no stop word: a new rule
        notes.append("mode clear but the instruction names an event to be told about and no stop word: treated as replace")
    if mode == "clear":
        return Plan("clear", [], None, notes, steps)
    ist = stems(instruction)
    if mode == "replace" and current and _LEAD_ALSO.search(instruction):
        mode = "add"
        notes.append("the instruction starts with an additive cue: treated as add")
    if mode == "add" and not _ALSO.search(instruction):
        mode = "replace"
        notes.append("mode add without an additive cue (add, also, too, as well, plus, another, ...): treated as replace")
    if mode == "remove" and _NEW_EVENTS.search(instruction):
        mode = "replace"
        notes.append("mode remove but the instruction also names new events to be told about: treated as replace")
    if mode == "remove":
        named = [lab for lab in current if stems(lab) & ist]
        if not named:
            raise PlanError(f"nothing on the watch list matches {instruction!r}", steps + notes)
        picked = call("remove", prompts["remove"], remove_schema(current)).get("remove")
        picked = [x for x in dict.fromkeys(picked) if x in current] if isinstance(picked, list) else []
        keep = [x for x in picked if x in named]
        if not keep:
            keep = named
            notes.append(f"the labels picked {picked} are not named in the instruction; used {named}")
        elif len(keep) < len(picked):
            notes.append(f"dropped labels the instruction does not name: {[x for x in picked if x not in keep]}")
        return Plan("remove", [WatchItem(x, "") for x in keep], None, notes, steps)
    # replace / add: first the choice (so the events step can be told which words are alternatives), then the events
    ch = call("choice", prompts["choice"], CHOICE_SCHEMA)
    asks, raw_opts = ch.get("asks_choice"), ch.get("options")
    good: list[str] = []
    if asks is True and isinstance(raw_opts, list):
        opts = [o for o in dict.fromkeys(str(o).strip() for o in raw_opts) if o]
        good = [o for o in opts if stems(o) and stems(o) <= ist and not _ASKS.search(o) and not re.search(r"\b(when|if)\b", o, re.IGNORECASE)]
        if len(good) < len(opts):
            notes.append(f"discarded options the instruction does not contain: {[o for o in opts if o not in good]}")
    given = good if len(good) >= 2 else []
    raw_ev = call("events", events_system(given), EVENTS_SCHEMA).get("events")
    if not isinstance(raw_ev, list):
        raise PlanError("step events: 'events' is not a list", steps + notes)
    events: list[WatchItem] = []
    for e in raw_ev:
        label = str(e.get("label") or "").strip() if isinstance(e, dict) else ""
        question = str(e.get("question") or "").strip() if isinstance(e, dict) else ""
        if not label or not question:
            raise PlanError("step events: an event has an empty label or question", steps + notes)
        if _norm(label) not in {_norm(x.label) for x in events}:
            events.append(WatchItem(label, question))
    if not events:
        raise PlanError("step events: no event", steps + notes)
    notes.extend(keep_user_wording(events, instruction))      # T204
    decide = None
    if asks is True:
        restating = [x for x in events if len(given) >= 2 and sum(stems(o) <= stems(x.question) for o in given) >= 2]
        if restating and len(restating) < len(events):
            notes.append(f"removed events that restate the choice: {[x.label for x in restating]}")
            events = [x for x in events if x not in restating]
        coincide = False        # the options are the events themselves (or phrases for them)
        if given:
            names = {_norm(o) for o in given}
            allo = set().union(*(stems(o) for o in given))
            kept = [x for x in events if _norm(x.label) not in names
                    and not (stems(x.label) - _ARTICLES and stems(x.label) - _ARTICLES <= allo)]
            # every option matches an event and every event matches an option: the options ARE the events
            coincide = len(events) >= 2 and (not kept or (
                all(any(_toks(o) & _toks(x.label) for x in events) for o in given)
                and all(any(_toks(o) & _toks(x.label) for o in given) for x in events)))
            if not coincide and kept and len(kept) < len(events):
                notes.append(f"removed events that are options: {[x.label for x in events if x not in kept]}")
                events = kept
            elif not kept and not coincide:
                notes.append("every event is an option word: kept the events, no decision")
                given = []
        elif len(events) >= 2:
            coincide = True
        if coincide:
            if len(events) >= 2 and _CUE.search(instruction):
                given = [x.label for x in events]
                notes.append(f"the options coincide with the events and the instruction asks which: options {given}")
            else:
                given = []
                notes.append("the options coincide with the events and the instruction has no which/whether: "
                             "a plain list of events, no decision")
        if len(given) > MAX_OPTIONS:
            notes.append(f"more than {MAX_OPTIONS} options; kept the first {MAX_OPTIONS}")
            given = given[:MAX_OPTIONS]
        if len(given) >= 2:
            decide = Decide([x.label for x in events], given, instruction)
        else:
            notes.append(f"fewer than two usable options {given}: no decision")
    if len(events) > MAX_ITEMS:
        raise PlanError(f"too many watch items ({len(events)} > {MAX_ITEMS})", steps + notes)
    return Plan(mode, events, decide, notes, steps)


_REPLACE_CUE = re.compile(
    r"(?:^|[;.,]\s*)(?:instead|only|just|replace|replacing|rather|forget|no longer|stop|drop|ignore|from now on|switch to watching)\b"
    r"|\b(?:instead|from now on|no longer|replace|replacing|switch to watching)\b",
    re.IGNORECASE,
)      # T220: "just" added; T347: anchored to clause starts / watch-list wording
_WATCH_REPLACE_CUE = re.compile(r"\b(?:instead|from now on|no longer|replace|replacing|switch to watching)\b", re.IGNORECASE)


def add_by_default(plan: Plan, instruction: str, items: list[WatchItem], scope: str = "everyone") -> Plan:
    """T173: a new instruction ADDS a rule. A replace plan stays a replace only when the user says so (instead, only,
    replace, stop, ...) or when `scope` has no rule yet. The same label replaces itself in apply_plan."""
    ph = action_phrase(instruction)
    cue_text = instruction.replace(ph, " ") if ph else instruction
    if (plan.mode == "replace" and plan.watch and any(w.scope == scope for w in items)
            and not _REPLACE_CUE.search(cue_text) and not _WATCH_REPLACE_CUE.search(instruction)):
        plan.mode = "add"
        plan.notes.append("replace without a replace cue (instead, only, replace, stop, ...): treated as add (T173)")
    return plan


def apply_plan(plan: Plan, items: list[WatchItem], decide: Decide | None,
               scope: str = "everyone") -> tuple[list[WatchItem], Decide | None]:
    """The watch list and decision after the plan. Raises PlanError and changes nothing when it does not fit.
    T77: clear and replace touch only the rules of `scope` (everyone replaces everyone; P1 replaces P1)."""
    cur = list(items)
    if plan.mode in ("clear", "replace"):
        kept = [w for w in cur if w.scope != scope]
        new = kept + (list(plan.watch) if plan.mode == "replace" else [])
        dec = None
        if decide is not None and kept:
            keep_labels = {w.label for w in kept}
            left = [x for x in decide.when if x in keep_labels]
            if left:
                dec = Decide(left, decide.options, decide.instruction)
    elif plan.mode == "add":
        new = list(cur)
        for w in plan.watch:
            same = next((i for i, x in enumerate(new) if _norm(x.label) == _norm(w.label)), None)
            if same is not None:
                new[same] = w               # the same rule (same label) is replaced, any other is added
                continue
            dup = next((x for x in new if same_rule(x, w)), None)
            if dup is not None:             # T242 (C-6): "anyone drinking" after "someone drinking": one rule, one alert
                plan.notes.append(f"{w.label!r} is the same rule as {dup.label!r}: kept {dup.label!r}")
                continue
            new.append(w)
        dec = decide
        if len(new) > MAX_ITEMS:
            raise PlanError(f"too many active rules ({len(new)} > {MAX_ITEMS}); remove one first")
    else:  # remove
        scoped = cur if scope == "everyone" else [w for w in cur if w.scope == scope]
        labels = [w.label for w in scoped]
        gone = {m for w in plan.watch if (m := match_label(w.label, labels)) is not None}
        if not gone:
            raise PlanError(f"nothing on the watch list matches {[w.label for w in plan.watch]}")
        new = [w for w in cur if not ((scope == "everyone" or w.scope == scope) and w.label in gone)]
        dec = None
        if decide is not None:
            left = [x for x in decide.when if x not in gone]
            if left:
                dec = Decide(left, decide.options, decide.instruction)
    if plan.decide is not None:
        labels = [w.label for w in new]
        mine = [w.label for w in plan.watch if w.label in labels]        # items of this instruction
        when = []
        for x in plan.decide.when:
            m = _resolve_when(x, labels)
            if m is None:
                m = mine
                if m:
                    plan.notes.append(f"decide.when {x!r} is not a label; used the items of this instruction {m}")
            elif _norm(m) != _norm(x):
                plan.notes.append(f"decide.when {x!r} read as the label {m!r}")
            when.extend(m if isinstance(m, list) else [m])
        when = list(dict.fromkeys(when))
        if not when:
            raise PlanError(f"decide.when {plan.decide.when!r} is not on the watch list {labels}")
        dec = Decide(when, plan.decide.options, plan.decide.instruction)
    return new, dec


_KEY_SUBJ = {"someone", "anyone", "somebody", "anybody", "people", "person", "everyone", "everybody"}
_KEY_DROP = {"is", "are", "a", "an", "the"}


def rule_key(label: str) -> str:
    """T242 (C-6): the canonical form of a rule label: the subject is "someone", is/are and articles go, every other word is stemmed
    ("anyone drinking", "someone is drinking" and "someone drinks" are one key)."""
    from secondlook.watch.memory import stem
    words = [x for x in re.findall(r"[a-z0-9]+", label.lower()) if x not in _KEY_DROP]
    return " ".join("someone" if x in _KEY_SUBJ else x if re.search(r"\d", x) else stem(x) for x in words)      # "door2" stays "door2"


def same_rule(a: WatchItem, b: WatchItem) -> bool:
    """T242 (C-6): two rules of one scope that ask the same thing: the same canonical label or the same question."""
    if a.scope != b.scope:
        return False
    return rule_key(a.label) == rule_key(b.label) or (bool(a.question.strip()) and _norm(a.question) == _norm(b.question))


def _resolve_when(name: str, labels: list[str]) -> str | None:
    """A label of the watch list: exact after lower-casing, else the single best word-overlap match, else None."""
    n = _norm(name)
    for lab in labels:
        if _norm(lab) == n:
            return lab
    ws = stems(n)
    score = {lab: len(ws & stems(lab)) for lab in labels}
    best = max(score.values(), default=0)
    top = [lab for lab, s in score.items() if s == best]
    return top[0] if best > 0 and len(top) == 1 else None


# ---- T220: the fast path. Common instructions are parsed by code, with the user's own words (T204), no model call.
_SUBJ_WORDS = r"someone|anyone|somebody|anybody|a person|the person|people|P\d+"
_CLEAR_FAST = re.compile(r"^(?:clear (?:all|everything)|stop (?:everything|all|watching everything)|forget (?:everything|it all))$", re.IGNORECASE)
_CUE_FAST = re.compile(rf"^(?:tell me|alert me|let me know|notify me)\s+(?:when|whenever|if)\s+(?P<ph>(?:{_SUBJ_WORDS})\s+.+)$", re.IGNORECASE)
_WATCH_FAST = re.compile(rf"^(?P<only>only\s+)?watch\s+(?P<only2>only\s+)?(?:(?:{_SUBJ_WORDS})\s+)?for\s+(?P<ph>.+)$", re.IGNORECASE)
_ONLY_CUE_FAST = re.compile(rf"^only\s+(?:tell me|alert me|let me know|notify me)\s+(?:when|if)\s+(?P<ph>(?:{_SUBJ_WORDS})\s+.+)$", re.IGNORECASE)
_STOP_FAST = re.compile(r"^stop(?:\s+(?:watching|telling me|alerting me))?(?:\s+(?:for|about))?\s+(?P<ph>.+)$", re.IGNORECASE)
_STOP_PERSON_FAST = re.compile(r"^stop(?:\s+(?:watching|telling me about|alerting me about|following))?\s+the person$",
                               re.IGNORECASE)
_LEAD_FAST = re.compile(r"^(?:please|ok|okay|hey)\W+", re.IGNORECASE)
_SUBJ_FAST = re.compile(rf"^(?P<subj>{_SUBJ_WORDS})\s+(?P<rest>.+)$", re.IGNORECASE)
_NOT_FAST = re.compile(r"\b(which|whether|where|what|how|who|also|too|instead|and|then|but|after|before|until|unless)\b|[,;:?]", re.IGNORECASE)
FAST_MAX_CHARS = 120


def _ing(word: str) -> bool:
    w = word.lower()
    return w.endswith("ing") and len(w) > 4 and w not in _INDEF_PRON


def fast_event(phrase: str) -> WatchItem | None:
    """One event from the user's own phrase ("someone drinks", "people walking", "walking"), or None when the shape is not one the code
    knows. The label and the question keep the words: "Is someone <phrase>?" for an -ing phrase ("someone is walking", "walking"), else
    "Is it true that <phrase>?" (the T204 form). A "the person" (the text of a P<n> instruction after split_scope) reads as "someone"."""
    phrase = " ".join(phrase.split()).rstrip(" .!")
    if not phrase or len(phrase) > FAST_MAX_CHARS or _NOT_FAST.search(phrase):
        return None
    m = _SUBJ_FAST.match(phrase)
    if m is None:
        first = phrase.split(" ", 1)[0]
        if not _ing(first):
            return None
        return WatchItem(f"someone {phrase}", f"Is someone {phrase}?", phrase=f"is {phrase}")
    subj, rest = m.group("subj"), m.group("rest")
    subj = "someone" if subj.lower() in ("the person", "a person") else subj
    body = re.sub(r"^(?:is|are)\s+", "", rest, flags=re.IGNORECASE)
    if _ing(body.split(" ", 1)[0]):
        return WatchItem(f"{subj} {body}", f"Is someone {body}?", phrase=f"is {body}")
    return WatchItem(f"{subj} {rest}", f"Is it true that {subj} {rest}?", phrase=rest)


def fast_plan(text: str, current: list[str]) -> Plan | None:
    """T220: a Plan for the common instructions, without the model; None for everything else (the model path runs). `current`: the labels
    now on the watch list. The mode is `add` (a new instruction adds; the same label replaces itself) and `replace` only for "only ..."
    (T173); "stop watching <phrase>" is `remove` of the labels that share a content word with the phrase (none: None); "clear all" /
    "stop everything" is `clear`. Patterns (case-insensitive, a final . ! ? is ignored):
      tell me | alert me | let me know | notify me  when | whenever | if  <someone|anyone|somebody|anybody|a person|people|P<n>> <phrase>
      watch [P<n>|someone|anyone|the person] for <phrase>        only watch for <phrase>     watch only for <phrase>
      only tell me when <someone ...> <phrase>
      stop watching <phrase>       stop <phrase>       clear all | clear everything | stop everything | forget everything"""
    t = " ".join((text or "").split()).rstrip(" .!?")
    t = _LEAD_FAST.sub("", t, count=1)
    if not t or len(t) > FAST_MAX_CHARS + 40:
        return None
    if _CLEAR_FAST.match(t):
        return Plan("clear", [], None, [], ["fast path: clear"])
    if _STOP_PERSON_FAST.match(t):      # T242 (C-12): "stop watching P1" (after split_scope): P1's rules go (clear touches one scope)
        return Plan("clear", [], None, [], ["fast path: clear (the person's rules)"])
    mode, phrase = "add", None
    m = _CUE_FAST.match(t)
    if m:
        phrase = m.group("ph")
    elif (m := _ONLY_CUE_FAST.match(t)):
        mode, phrase = "replace", m.group("ph")
    elif (m := _WATCH_FAST.match(t)):
        mode, phrase = ("replace" if m.group("only") or m.group("only2") else "add"), m.group("ph")
    if phrase is not None:
        item = fast_event(phrase)
        return None if item is None else Plan(mode, [item], None, [], [f"fast path: {mode} {item.label!r}"])
    m = _STOP_FAST.match(t)
    if m and not _NEW_EVENTS.search(t):
        words = _content_words(m.group("ph"))
        p_toks = {w for w in words if re.fullmatch(r"p\d+", w)}
        pool = [lab for lab in current if p_toks <= _content_words(lab)] if p_toks else current
        score = {lab: sum(_has_word(w, _content_words(lab)) for w in words) for lab in pool}
        best = max(score.values(), default=0)
        named = [lab for lab, s in score.items() if s == best and best > 0]
        if named:
            return Plan("remove", [WatchItem(x, "") for x in named], None, [], [f"fast path: remove {named}"])
    return None


class FastPlanner:
    """T220: the backend of the live loop with the fast path in front of `plan`; every other attribute is the inner backend's. One log line
    per instruction: the path, the model calls, the repairs made by the code, the seconds."""

    def __init__(self, inner, log=print, clock=None) -> None:
        import time
        self.inner, self.log, self.clock = inner, log, clock or time.perf_counter

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def plan(self, instruction: str, current: list[str]) -> Plan:
        t0 = self.clock()
        if not is_instruction(instruction):      # T242 (C-4): before any model call: noise never makes or clears a rule
            self.log(f"[lv-live] plan gate: not an instruction ({len(instruction)} characters)", flush=True)
            raise PlanError(NOT_INSTRUCTION)
        p = fast_plan(instruction, current)
        path = "fast"
        if p is None:
            path = "model"
            p = self.inner.plan(instruction, current)
        self.log(f"[lv-live] plan {path}: mode={p.mode} model_calls={sum(s.split(':', 1)[0] in ('mode', 'remove', 'choice', 'events') for s in p.steps)} "
                 f"repairs={len(p.notes)} {(self.clock() - t0) * 1000:.0f} ms", flush=True)
        return p


# ---- T299: per-rule content-free prior of the scene yes/no read (docs/RESEARCH_T298.md Draft A; arXiv 2403.05262)
PRIOR_ALPHA_ENV = "LV_PRIOR_ALPHA"   # alpha of d_cal = (1 + alpha) d - alpha d0 (loop.calibrated_logit); 0 = off, the default
PRIOR_NULL_ENV = "LV_PRIOR_NULL"     # which null input gives d0: one of PRIOR_NULLS; default "grey"
PRIOR_NULLS = ("grey", "text")       # grey: mid-grey frames of the window's size and count; text: the same prompt text, no image


@dataclass(frozen=True)
class PriorCfg:
    alpha: float = 0.0
    null: str = "grey"

    def __post_init__(self) -> None:
        if self.null not in PRIOR_NULLS:
            raise ValueError(f"{PRIOR_NULL_ENV} is one of {PRIOR_NULLS}, not {self.null!r}")
        if not isinstance(self.alpha, (int, float)) or self.alpha != self.alpha:
            raise ValueError(f"{PRIOR_ALPHA_ENV} is a number")


def prior_cfg(env=None) -> PriorCfg:
    """T299: the one place alpha and the null type are read (LV_PRIOR_ALPHA, LV_PRIOR_NULL). Unset = PriorCfg() (alpha 0: off)."""
    import os
    env = os.environ if env is None else env
    raw = (env.get(PRIOR_ALPHA_ENV) or "").strip()
    try:
        alpha = float(raw) if raw else 0.0
    except ValueError:
        raise ValueError(f"{PRIOR_ALPHA_ENV}={raw!r} is not a number") from None
    return PriorCfg(alpha, (env.get(PRIOR_NULL_ENV) or "").strip() or "grey")


class PriorCache:
    """T299: the prior d0 = log(p_yes / p_no) of a rule's question on a null input, computed once per (question, null type) and kept.
    `score(frames, question, null)` is the backend's `score_yes_null` (frames give the count and size of a grey null; text ignores them).
    A failed pass is remembered as None (the read of that rule stays raw) and its error is kept in `errors`."""

    def __init__(self) -> None:
        self.d0: dict[tuple[str, str], float | None] = {}
        self.errors: dict[tuple[str, str], str] = {}
        self.calls = 0

    def has(self, question: str, null: str) -> bool:
        return (question, null) in self.d0

    def get(self, question: str, null: str) -> float | None:
        return self.d0.get((question, null))

    def ensure(self, score, frames: list[bytes], question: str, nulls) -> None:
        from secondlook.watch.loop import yes_logit  # the one definition of d
        for null in nulls:
            key = (question, null)
            if key in self.d0:
                continue
            self.calls += 1
            try:
                y, n = score(frames, question, null)
                self.d0[key] = yes_logit(float(y), float(n))
            except Exception as e:  # noqa: BLE001 - no prior: the raw read is used for this rule
                self.d0[key] = None
                self.errors[key] = f"{type(e).__name__}: {str(e)[:200]}"

    def table(self, items) -> dict[str, dict[str, float | None]]:
        """{rule label: {null type: d0}} of the rules in `items` (WatchItem) that have a prior."""
        out: dict[str, dict] = {}
        for w in items:
            got = {null: v for (q, null), v in self.d0.items() if q == w.question}
            if got:
                out[w.label] = got
        return out


# ---- T303: second look and look-alike options before a scene alert (docs/RESEARCH_T298.md Drafts B and C)
SECOND_ENV = "LV_SECOND"             # off (the default) | shadow (both checks computed and logged, the alert unchanged) | on (applied)
SECOND_ARM_ENV = "LV_SECOND_ARM"     # with LV_SECOND=on: which check gates the alert; default "both"
SECOND_MODES = ("off", "shadow", "on")
SECOND_ARMS = ("options", "look", "both")
RULE_KINDS = ("state", "ongoing")    # state: a change that happens once (sits down, wakes up); ongoing: an action that goes on (drinks)
LOOKALIKE_MIN = 2
LOOKALIKE_MAX = 3                    # the options read has the letters A-E (vlmprobe.LETTERS): the rule, up to 3 look-alikes, "None of these"


@dataclass(frozen=True)
class SecondCfg:
    mode: str = "off"
    arm: str = "both"

    def __post_init__(self) -> None:
        if self.mode not in SECOND_MODES:
            raise ValueError(f"{SECOND_ENV} is one of {SECOND_MODES}, not {self.mode!r}")
        if self.arm not in SECOND_ARMS:
            raise ValueError(f"{SECOND_ARM_ENV} is one of {SECOND_ARMS}, not {self.arm!r}")


def second_cfg(env=None) -> SecondCfg:
    """T303: the one place LV_SECOND and LV_SECOND_ARM are read. Unset = SecondCfg() (off: no planner call, no read, as before)."""
    import os
    env = os.environ if env is None else env
    return SecondCfg((env.get(SECOND_ENV) or "").strip().lower() or "off",
                     (env.get(SECOND_ARM_ENV) or "").strip().lower() or "both")


LOOKALIKE_SYSTEM = """A home camera watches for one event. You help it avoid false alarms.
List 2 or 3 other everyday actions that a camera could easily mistake for the event: similar motion, pose or objects, but not the event
itself, not a part of it and not a more general form of it. Write each one in the same form as the event, starting with "someone".
Also give the event's kind: "state" when it is a change that happens once (sits down, stands up, wakes up, turns on a light, puts on
shoes, opens a door), "ongoing" when it is an action that goes on while it happens (drinks, eats, runs, reads, takes medicine).
Answer in JSON only."""
LOOKALIKE_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": list(RULE_KINDS)},
    "lookalikes": {"type": "array", "items": {"type": "string"}, "minItems": LOOKALIKE_MIN, "maxItems": LOOKALIKE_MAX}},
    "required": ["kind", "lookalikes"]}


@dataclass(frozen=True)
class Lookalikes:
    kind: str = "ongoing"
    options: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "options": list(self.options)}
        if self.error:
            d["error"] = self.error
        return d


def lookalike_user(label: str) -> str:
    return f'The event: "{label}".'


def parse_lookalikes(text: str, label: str) -> Lookalikes:
    """T303: the planner's answer -> Lookalikes. Look-alikes are stripped, deduplicated (case, spaces and `rule_key`), the rule itself
    dropped, at most LOOKALIKE_MAX kept. Fewer than LOOKALIKE_MIN left, a bad kind or bad JSON: an error (no options are asked then)."""
    try:
        d = json.loads(text)
        kind, raw = d["kind"], d["lookalikes"]
        if kind not in RULE_KINDS or not isinstance(raw, list):
            raise ValueError(f"kind {kind!r}, lookalikes {type(raw).__name__}")
    except (ValueError, KeyError, TypeError) as e:
        return Lookalikes(error=f"bad answer: {type(e).__name__}: {str(e)[:120]}")
    seen = {_norm(label), rule_key(label)}
    out: list[str] = []
    for x in raw:
        s = " ".join(str(x).split()).strip(" .")
        if s and _norm(s) not in seen and rule_key(s) not in seen:
            seen |= {_norm(s), rule_key(s)}
            out.append(s)
    out = out[:LOOKALIKE_MAX]
    if len(out) < LOOKALIKE_MIN:
        return Lookalikes(kind, tuple(out), f"{len(out)} usable look-alikes (at least {LOOKALIKE_MIN})")
    return Lookalikes(kind, tuple(out))


class LookalikeCache:
    """T303: the look-alikes and kind of a scene rule, from ONE planner call (`ask(system, user, schema, step)`, the backend's structured
    call) per rule key (`rule_key`: "someone drinks" and "someone is drinking" share it). A failed call is kept with its error and not
    asked again."""

    def __init__(self) -> None:
        self.by_key: dict[str, Lookalikes] = {}
        self.calls = 0

    def has(self, label: str) -> bool:
        return rule_key(label) in self.by_key

    def get(self, label: str) -> Lookalikes | None:
        return self.by_key.get(rule_key(label))

    def ensure(self, ask, label: str) -> Lookalikes:
        key = rule_key(label)
        if key not in self.by_key:
            self.calls += 1
            try:
                got = parse_lookalikes(ask(LOOKALIKE_SYSTEM, lookalike_user(label), LOOKALIKE_SCHEMA, "lookalikes"), label)
            except Exception as e:  # noqa: BLE001 - no look-alikes: the options read is not asked for this rule
                got = Lookalikes(error=f"{type(e).__name__}: {str(e)[:200]}")
            self.by_key[key] = got
        return self.by_key[key]

    def table(self, items) -> dict[str, dict]:
        """{rule label: Lookalikes.to_dict()} of the rules in `items` that have an entry."""
        return {w.label: self.by_key[rule_key(w.label)].to_dict() for w in items if rule_key(w.label) in self.by_key}

