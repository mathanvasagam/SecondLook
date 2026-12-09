"""Activity digests: what happened in a period nobody watched, built without a model call.

Hierarchical rollup: the range is cut into local-time hours; each hour is summarised from the alerts (history.sqlite) and the
memory rows (memory.sqlite: captions, rule checks, alerts) that overlap it. An hour that ended more than CLOSE_LAG_MS ago (late rows
have arrived by then) and was read in full is closed and never changes, so `DigestCache` keeps its rollup in RAM (nothing new is
written to disk; `clear()` after a forget or a retention pass); an hour whose rows were cut at the page limit is not cached. A day digest reads 24 hour rollups, so a week costs 168
small summaries, not a scan of every row. `bullets()` turns the rollups into at most a handful of plain sentences, each with the
time it points to (the dashboard jumps there). An optional summary by the proposer is left to the caller.

Inputs are plain dicts:
- alert: {"id", "wall" (epoch s), "rule", "person" (or None), "p"}
- memory row: {"person", "person_id", "verb", "object", "text", "start_ms", "end_ms", "source"} (memory.py value fields). People are
  kept apart by `person_id` (a label is only meaningful in its session: P1 of two sessions or cameras is two people).
"""
from __future__ import annotations

import datetime as dt
import threading
from collections import Counter, defaultdict

HOUR_MS = 3_600_000
CLOSE_LAG_MS = 5 * 60_000      # an hour is closed (cached) only this long after it ended: alerts and memory rows arrive late
PERSON_SOURCES = ("caption", "rule_check", "alert")
MAX_BULLETS = 6
QUIET_MIN_HOURS = 2


def hour_floor(ms: int, tz_offset_min: int = 0) -> int:
    """Start (epoch ms) of the local hour holding `ms`; `tz_offset_min` is JavaScript's getTimezoneOffset()."""
    off = -tz_offset_min * 60_000
    return ((ms + off) // HOUR_MS) * HOUR_MS - off


def hours_in(lo_ms: int, hi_ms: int, tz_offset_min: int = 0) -> list[int]:
    h = hour_floor(lo_ms, tz_offset_min)
    out = []
    while h < hi_ms:
        out.append(h)
        h += HOUR_MS
    return out


def _clip(row: dict, lo: int, hi: int) -> int:
    return max(0, min(int(row["end_ms"]), hi) - max(int(row["start_ms"]), lo))


def rollup_hour(start_ms: int, alerts: list[dict], rows: list[dict]) -> dict:
    """The summary of one hour [start_ms, start_ms + 1 h)."""
    lo, hi = start_ms, start_ms + HOUR_MS
    al = [a for a in alerts if lo <= int(float(a["wall"]) * 1000) < hi]
    by_rule = Counter(a["rule"] for a in al)
    first_alert = {}
    for a in sorted(al, key=lambda a: a["wall"]):
        first_alert.setdefault(a["rule"], {"id": a.get("id"), "t_ms": int(float(a["wall"]) * 1000)})
    people: dict[str, dict] = {}
    acts: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("source") not in PERSON_SOURCES:
            continue
        ms = _clip(r, lo, hi)
        if ms <= 0:
            continue
        label = r.get("person") or "unassigned"
        p = r.get("person_id") or label
        d = people.setdefault(p, {"label": label, "first_ms": None, "last_ms": None, "active_ms": 0})
        s, e = max(int(r["start_ms"]), lo), min(int(r["end_ms"]), hi)
        d["first_ms"] = s if d["first_ms"] is None else min(d["first_ms"], s)
        d["last_ms"] = e if d["last_ms"] is None else max(d["last_ms"], e)
        if r.get("source") == "caption":
            d["active_ms"] += ms
            act = " ".join(x for x in (r.get("verb"), r.get("object")) if x)
            if act:
                acts[p][act] += ms
    for p, d in people.items():
        d["top"] = [a for a, _ in acts[p].most_common(3)]
    return {"start_ms": start_ms, "alerts": dict(by_rule), "first_alert": first_alert, "people": people,
            "seen": bool(people)}


class DigestCache:
    """Closed-hour rollups by (hour start, tz); thread-safe; RAM only."""

    def __init__(self, max_hours: int = 24 * 31) -> None:
        self.lock = threading.Lock()
        self.data: dict[int, dict] = {}
        self.max_hours = max_hours

    def get(self, start_ms: int) -> dict | None:
        with self.lock:
            return self.data.get(start_ms)

    def put(self, start_ms: int, roll: dict) -> None:
        with self.lock:
            self.data[start_ms] = roll
            while len(self.data) > self.max_hours:
                self.data.pop(min(self.data))

    def clear(self) -> None:
        with self.lock:
            self.data.clear()


def rollups(lo_ms: int, hi_ms: int, now_ms: int, fetch, tz_offset_min: int = 0, cache: DigestCache | None = None) -> list[dict]:
    """Rollups of every local hour in [lo_ms, hi_ms). `fetch(lo, hi) -> (alerts, rows)` or `(alerts, rows, complete)` reads the
    stores for one hour (`complete` False: the rows were cut at a page limit; the roll is marked "partial"). Closed hours (ended at
    least CLOSE_LAG_MS before `now_ms`) read in full come from `cache` when present and are stored there."""
    out = []
    for h in hours_in(lo_ms, hi_ms, tz_offset_min):
        closed = h + HOUR_MS + CLOSE_LAG_MS <= now_ms
        roll = cache.get(h) if (cache is not None and closed) else None
        if roll is None:
            got = fetch(h, h + HOUR_MS)
            alerts, rows = got[0], got[1]
            complete = bool(got[2]) if len(got) > 2 else True
            roll = rollup_hour(h, alerts, rows)
            if not complete:
                roll["partial"] = True
            if cache is not None and closed and complete:
                cache.put(h, roll)
        out.append(roll)
    return out


def fmt_hm(ms: int, tz_offset_min: int = 0) -> str:
    m = ((ms // 60_000) - tz_offset_min) % (24 * 60)
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def fmt_when(ms: int, tz_offset_min: int = 0, with_day: bool = False) -> str:
    """A local time "HH:MM", or "Mon 02 Dec HH:MM" when the digest spans more than a day."""
    if not with_day:
        return fmt_hm(ms, tz_offset_min)
    t = dt.datetime.fromtimestamp(ms / 1000.0 - tz_offset_min * 60, dt.UTC)
    return t.strftime("%a %d %b ") + fmt_hm(ms, tz_offset_min)


def _dur(ms: int) -> str:
    m = round(ms / 60_000)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def bullets(rolls: list[dict], tz_offset_min: int = 0) -> list[dict]:
    """At most MAX_BULLETS plain sentences [{"text", "t_ms"}] from hour rollups (oldest first). Times carry the day when the rollups
    span more than a day."""
    out: list[dict] = []
    days = bool(rolls) and rolls[-1]["start_ms"] - rolls[0]["start_ms"] >= 24 * HOUR_MS

    def when(ms: int) -> str:
        return fmt_when(ms, tz_offset_min, days)
    alerts = Counter()
    first: dict[str, dict] = {}
    for r in rolls:
        alerts.update(r["alerts"])
        for k, v in r["first_alert"].items():
            first.setdefault(k, v)
    if alerts:
        parts = [f"{rule} x{n}" for rule, n in alerts.most_common(4)]
        top = alerts.most_common(1)[0][0]
        out.append({"text": f"{sum(alerts.values())} alert(s): " + ", ".join(parts) + f" (first {top} at "
                    f"{when(first[top]['t_ms'])}).", "t_ms": first[top]["t_ms"], "alert_id": first[top]["id"]})
    else:
        out.append({"text": "No alerts.", "t_ms": rolls[0]["start_ms"] if rolls else None})
    people: dict[str, dict] = {}
    for r in rolls:
        for p, d in r["people"].items():
            a = people.setdefault(p, {"label": d.get("label", p), "first_ms": d["first_ms"], "last_ms": d["last_ms"], "active_ms": 0,
                                      "top": Counter()})
            a["first_ms"], a["last_ms"] = min(a["first_ms"], d["first_ms"]), max(a["last_ms"], d["last_ms"])
            a["active_ms"] += d["active_ms"]
            for i, act in enumerate(d["top"]):
                a["top"][act] += 3 - i
    for _p, a in sorted(people.items(), key=lambda kv: -kv[1]["active_ms"])[:3]:
        acts = ", ".join(x for x, _ in a["top"].most_common(3))
        txt = (f"{a['label']} seen {when(a['first_ms'])}-{when(a['last_ms'])}"
               + (f", about {_dur(a['active_ms'])} of activity" if a["active_ms"] >= 60_000 else "")
               + (f"; mostly {acts}" if acts else "") + ".")
        out.append({"text": txt, "t_ms": a["first_ms"]})
    run, best = [], []
    for r in rolls + [{"seen": True, "start_ms": None}]:
        if not r["seen"]:
            run.append(r["start_ms"])
            continue
        if len(run) > len(best):
            best = run
        run = []
    if len(best) >= QUIET_MIN_HOURS and people:
        out.append({"text": f"No one seen for about {len(best)} h ({when(best[0])}-{when(best[-1] + HOUR_MS)}).", "t_ms": best[0]})
    elif not people:
        out.append({"text": "No one was seen in this period.", "t_ms": None})
    return out[:MAX_BULLETS]


def digest(lo_ms: int, hi_ms: int, now_ms: int, fetch, tz_offset_min: int = 0, cache: DigestCache | None = None) -> dict:
    rolls = rollups(lo_ms, hi_ms, now_ms, fetch, tz_offset_min, cache)
    return {"from_ms": lo_ms, "to_ms": hi_ms, "hours": rolls, "bullets": bullets(rolls, tz_offset_min),
            "totals": {"alerts": sum(sum(r["alerts"].values()) for r in rolls),
                       "people": sorted({d.get("label", p) for r in rolls for p, d in r["people"].items()})},
            "partial": any(r.get("partial") for r in rolls)}
