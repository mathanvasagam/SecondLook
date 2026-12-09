"""Counting questions about the past ("how many times did P1 drink water today?").

Order of evidence, strongest first:

1. `rule`: the action is (or was) a watch rule: its alert and rule-check rows (memory.py sources "alert" and "rule_check", already
   checked by the proposer and the confirm stage) merged into occurrences when they are within `RULE_GAP_MS` of each other.
2. `notes`: activity notes (source "caption", one person per caption tick) with the same verb, merged with the wider
   `NOTE_GAP_MS`; an approximation, said so in the answer.
   When a rule's rows begin part-way through the range (the rule was added at 14:00), the notes still count the part before its
   first row (basis `mixed`).
3. `look`: neither exists: the caller's picture check (memory.py `choose(every=True)`) gives the passing runs.

Every answer says what it counted and that moments the camera did not see are not counted.
"""
from __future__ import annotations

import re

COUNT_Q = re.compile(r"\b(?:how many times|how often|number of times|count (?:the )?(?:times|how many))\b", re.IGNORECASE)
RULE_GAP_MS = 6_000          # memory.py VERIFY_RUN_GAP_S: two rule rows closer than this are one occurrence
NOTE_GAP_MS = 60_000         # caption ticks are sparse: notes closer than a minute are one occurrence
RULE_SOURCES = ("alert", "rule_check")
NOTE_SOURCES = ("caption",)
MAX_TIMES = 12
BASIS_TEXT = {
    "rule": "counted from the watch rule's checked sightings",
    "notes": "counted from activity notes (approximate)",
    "mixed": "counted from the watch rule's checked sightings, and before the rule's first sighting from activity notes "
             "(approximate)",
    "look": "counted from the moments a picture check confirmed",
}


def is_count_question(text: str) -> bool:
    return bool(COUNT_Q.search(text or ""))


def merge_runs(rows: list[dict], gap_ms: int) -> list[dict]:
    """Rows with start_ms/end_ms -> occurrences [{start_ms, end_ms, n, rows}] (a row within `gap_ms` of the open occurrence's end
    joins it), oldest first."""
    out: list[dict] = []
    for r in sorted(rows, key=lambda r: (int(r["start_ms"]), int(r["end_ms"]))):
        s, e = int(r["start_ms"]), int(r["end_ms"])
        if out and s - out[-1]["end_ms"] <= gap_ms:
            cur = out[-1]
            cur["end_ms"] = max(cur["end_ms"], e)
            cur["n"] += 1
            cur["rows"].append(r)
        else:
            out.append({"start_ms": s, "end_ms": e, "n": 1, "rows": [r]})
    return out


def thumb_of(run: dict) -> str | None:
    """The first alert clip of an occurrence, when one of its rows came from an alert."""
    for r in run["rows"]:
        ev = r.get("evidence") or {}
        if ev.get("alert_id"):
            return f"/api/history/alerts/{ev['alert_id']}/thumb.jpg"
    return None


def count_from_rows(rows: list[dict]) -> tuple[list[dict], str | None]:
    """(occurrences, basis) from memory rows that already match the action: rule rows where they exist; notes for the time before the
    first rule row (basis "mixed" when they add any), or for all of it without rule rows; ([], None) when neither."""
    rule = [r for r in rows if r.get("source") in RULE_SOURCES]
    notes = [r for r in rows if r.get("source") in NOTE_SOURCES]
    if rule:
        runs = merge_runs(rule, RULE_GAP_MS)
        first = runs[0]["start_ms"]
        before = merge_runs([r for r in notes if int(r["end_ms"]) < first - RULE_GAP_MS], NOTE_GAP_MS)
        return (before + runs, "mixed") if before else (runs, "rule")
    if notes:
        return merge_runs(notes, NOTE_GAP_MS), "notes"
    return [], None


def count_answer(runs: list[dict], basis: str, what: str, when_text: str, fmt) -> dict:
    """The answer of a count question. `fmt(ms) -> str` writes a local time; `what` is the action ("drink water"), `when_text`
    the range in words ("today")."""
    n = len(runs)
    times = [fmt(r["start_ms"]) for r in runs[:MAX_TIMES]]
    more = f" and {n - MAX_TIMES} more" if n > MAX_TIMES else ""
    head = f"{n} time{'s' if n != 1 else ''}" + (f" {when_text}" if when_text else "")
    if n == 0:
        text = f"Not seen {when_text}: no checked moment of {what}. Moments the camera did not see are not counted.".replace("  ", " ")
    else:
        text = (f"{head}: " + ", ".join(times) + more + f" ({BASIS_TEXT[basis]}; moments the camera did not see are not counted).")
    return {"count": n, "times_ms": [r["start_ms"] for r in runs], "basis": basis, "answer": text,
            "thumbs": [t for t in (thumb_of(r) for r in runs) if t][:MAX_TIMES]}
