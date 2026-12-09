"""T199: person history memory (docs/LIVE_CLOUD_DESIGN.md, "History memory"): "what did P2 do between t1 and t2".

A rebuildable projection of the history store (`history.py`: alerts, checks) plus periodic per-person captions, kept in LangGraph's
embedded `SqliteStore` (langgraph-checkpoint-sqlite; logs/m13_REPORT.md). Only the store is used: no LangMem manager (it swallows
write failures), no embedder (`index=False`), no extraction model. Times are integer milliseconds of UTC capture time.

Record = one observation interval of one person, namespace (site, person_id), key `<session>:<source row>:<revision>`. A correction
closes the old revision (`superseded_ms`) and opens the next one in the same batch. One writer thread writes one batch per tick.
Queries are exact (code, not a model): overlap `start < hi AND end > lo`, point `start <= t AND end > t`, last = the greatest onset
before a cutoff; all of them read the records visible at one recorded-time snapshot (`asof`) and are paged by (start, key).
`Asker` turns a question in words into one of them: a model returns validated JSON, code runs the query and a template writes the
answer from the rows ("not observed" when there are none).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import itertools
import json
import logging
import math
import re
import sqlite3
import threading
import time
import zoneinfo
from collections.abc import Callable

from langgraph.store.base import PutOp
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, ConfigDict, ValidationError

from secondlook.watch import counting, recall
from secondlook.watch import keyframes as KF

log = logging.getLogger("secondlook.memory")

SITE = "site"
SCHEMA_VERSION = 1
TICK_S = 1.0                  # the writer writes one batch per tick
WINDOW_S = 4.0                # an alert's window: the 4 s before the alert (history.WINDOW_S)
N_FRAMES = 8                  # frames an alert keeps (history.N_FRAMES)
CHECK_CUTOFF = 0.8            # a per-person rule check counts as "doing it" above this p_yes (the live --attrib-thr)
CHECK_GAP_S = 4.0             # checks closer than this are one interval
CHECK_PAD_S = 1.0             # a single supporting check covers this long
CAPTION_MAX_TOKENS = 24
CAPTION_JSON_MAX_TOKENS = 40  # T202: the structured caption {"action", "object", "posture"} is at most this long
POSTURES = ("standing", "sitting", "lying", "walking", "other")
CAPTION_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["action", "object", "posture"],
                  "properties": {"action": {"type": "string", "maxLength": 60}, "object": {"type": ["string", "null"], "maxLength": 30},
                                 "posture": {"type": "string", "enum": list(POSTURES)}}}
CAPTION_JSON_Q = ('Describe the person in the picture as JSON: "action" is a verb phrase of at most 6 words for what they do now '
                  '(for example "drinking from a cup"), "object" is the one thing they handle as a noun, or null, and "posture" is one '
                  "of standing, sitting, lying, walking, other.")
CAPTION_WAIT_S = 0.3          # T202: on the third period in a row without a caption the person's turn waits this long for the GPU lock
CAPTION_MAX_SKIPS = 2         # T202: skipped periods in a row before the next attempt waits for the lock
CAPTION_RETRY_S = 0.25        # T215: a caption tick deferred because a confirm or a person check is due is tried again after this
# 4 Dec 2026: with continuous checks (LV_STEP_S=auto) a check is always due within CAPTION_DUE_S: the memory timers were deferred for
# good (live log: scene captions done 1 of 263 periods, person captions attempted 0; memory kept the alerts only). A timer deferred this
# long runs anyway, waiting up to FORCED_WAIT_S for the GPU lock (one caption holds it about 0.4 s).
MAX_DEFER_S = 10.0
FORCED_WAIT_S = 1.0


class DeferLimit:
    """`ok(ready)` -> True when the timer may run now: `ready`, or it has been deferred for `max_s` (then `forced` is True)."""

    def __init__(self, clock: Callable[[], float], max_s: float = MAX_DEFER_S) -> None:
        self.clock, self.max_s, self.since, self.forced, self.n_forced = clock, max_s, None, False, 0

    def ok(self, ready: bool) -> bool:
        self.forced = False
        if ready:
            self.since = None
            return True
        now = self.clock()
        if self.since is None:
            self.since = now
        if now - self.since < self.max_s:
            return False
        self.since, self.forced = None, True
        self.n_forced += 1
        return True
COVERAGE_LOG_S = 60.0        # T202: how often the caption coverage is logged
CAPTION_Q = ("What is the person in the picture doing right now? Answer with one short phrase of at most 8 words, "
             "for example: drinking from a cup.")
MAX_PAGE = 500
RETRY_CAP = 1000              # T351 (F22-1h): cap on coalesced _retry ops; puts are refused past this until drained
SOURCES = ("alert", "rule_check", "caption", "scene", "appearance")      # T305: scene and appearance rows (text only, no verb)
TEXT_SOURCES = ("scene", "appearance")      # T305: rows that describe rather than name one action; not shown by the T199 asker
STAGE = "caption"             # the GPU-lock stage of the captions (lowest priority)
SCENE_STAGE = "scene_caption"      # T305: the GPU-lock stage of the scene captions (lowest priority, with the captions)

# T305: appearance and scene captions (plain text from the resident proposer), and the text index of the rows
APPEARANCE_Q = ("Describe how the person in the picture looks, in at most 15 words: their top and their bottom garment, each with its "
                "colour (for example: dark navy shirt, light grey trousers), anything they carry, and their apparent age group (child, "
                "adult or older adult). Never just say dark clothing. Do not describe what they are doing.")
APPEARANCE_MAX_TOKENS = 32
APPEARANCE_REFRESH_S = 60.0   # a person's appearance caption is made again at most this often
APPEARANCE_SPAN_S = 90.0      # an appearance row covers this long from its caption
SCENE_CAPTION_S = 4.0         # LV_SCENE_CAPTION_S default (0 = off)
SCENE_MAX_TOKENS = 100        # about 60 words
SCENE_Q = ("Describe this camera picture in at most 60 words: where each person is and how they look (clothing, colours), what each "
           "one is doing as plain action verbs with the object they handle or touch (for example: drinking from a cup, putting a "
           "blanket on, opening a door, throwing a bag), any vehicles, animals and notable objects, and anyone or anything arriving "
           "or leaving.")      # T306: the T305 captions named postures, not actions (replay: 9 action stems in 0 of 120 rows)
FTS_TABLE = "lv_text"         # T305: SQLite FTS5 (porter stemmer, bm25 rank) over the text of every row, in memory.sqlite
_STOP = ("a an the and or of to in on at by for with from is are was were be been being it its this that these those what when who "
         "whom which where why how did do does done doing someone somebody anyone person people man woman he she they them his her "
         "their there here then than as into onto up down out over again very just somewhere something any some enough")
STOPWORDS = frozenset(_STOP.split())      # T305: words left out of a text-search query

SUBJECT = {"someone", "somebody", "person", "man", "woman", "he", "she", "they", "people", "the", "a", "an", "is", "are", "being",
           "was", "who", "that", "currently", "now", "just"}
ARTICLES = {"a", "an", "the", "his", "her", "their", "some", "its", "my", "your", "one", "another"}
PREPOSITIONS = {"on", "in", "at", "with", "to", "from", "into", "onto", "of", "for", "by", "near", "through", "over", "under", "off"}
PARTICLES = {"up", "down", "out", "away", "off", "over", "back"}


def now_ms(clock: Callable[[], float] = time.time) -> int:
    return round(clock() * 1000)


def iso_ms(ms: float | None) -> str | None:
    if ms is None:
        return None
    return dt.datetime.fromtimestamp(ms / 1000.0, dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(ms) % 1000:03d}Z"


def parse_time(v, now: int | None = None) -> int | None:
    """A time as given on the API: epoch milliseconds (int or digits), epoch seconds (below 1e11), or an ISO 8601 string (no zone = UTC)."""
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        raise TypeError("not a time")
    if isinstance(v, int | float) or (isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v.strip())):
        x = float(v)
        return round(x * 1000) if abs(x) < 1e11 else round(x)
    s = str(v).strip().replace("Z", "+00:00").replace("z", "+00:00")
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError as e:
        raise ValueError(f"not a time: {v!r}") from e
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.UTC)
    return round(d.timestamp() * 1000)


# ------------------------------------------------------------------ verb / object by rule (no model)

IRREGULAR_VERBS: dict[str, str] = {
    "drank": "drink", "drunk": "drink", "sat": "sit", "fell": "fall", "fallen": "fall",
    "ate": "eat", "eaten": "eat", "held": "hold", "took": "take", "taken": "take",
    "stood": "stand", "wore": "wear", "worn": "wear", "came": "come", "went": "go",
    "gone": "go", "gave": "give", "given": "give", "got": "get",
    "gotten": "get", "ran": "run", "slept": "sleep", "woke": "wake", "woken": "wake",
    "spoke": "speak", "spoken": "speak", "wrote": "write", "written": "write",
    "threw": "throw", "thrown": "throw", "caught": "catch", "broke": "break",
    "broken": "break", "shook": "shake", "shaken": "shake", "drove": "drive",
    "driven": "drive", "rode": "ride", "ridden": "ride", "swept": "sweep",
    "fed": "feed", "bent": "bend", "lit": "light", "lay": "lie", "lain": "lie",
    "brought": "bring", "bought": "buy", "found": "find", "kept": "keep",
    "made": "make", "paid": "pay", "said": "say", "saw": "see", "seen": "see",
    "sent": "send", "spent": "spend", "told": "tell", "thought": "think",
}


def stem(word: str) -> str:
    """A crude stem so "opens", "opening", "open", and irregular past tenses ("drank" -> "drink") compare equal."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = IRREGULAR_VERBS.get(w, w)
    for suf in ("ing", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 2 and not (suf == "s" and w.endswith("ss")):
            w = w[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":
        w = w[:-1]                       # running -> runn -> run
    if len(w) > 2 and w.endswith("e"):
        w = w[:-1]                       # use / uses / using -> us
    return w


def parse_phrase(text: str) -> tuple[str | None, str | None]:
    """"opens the door" -> ("opens", "door"); "A man is holding a cup." -> ("holding", "cup"); "picks up a cup" -> ("picks up", "cup").
    (verb, object) as written, lower case; (None, None) when no verb is found."""
    words = re.findall(r"[a-z][a-z'-]*", text.lower())
    i = next((j + 1 for j in range(min(len(words), 9)) if words[j] in ("is", "are")), 0)      # "the person in a red shirt is walking"
    while i < len(words) and words[i] in SUBJECT:
        i += 1
    if i >= len(words):
        return None, None
    verb, rest = words[i], words[i + 1:]
    if rest and rest[0] in PARTICLES:
        verb, rest = f"{verb} {rest[0]}", rest[1:]
    while rest and (rest[0] in ARTICLES or rest[0] in PREPOSITIONS):
        rest = rest[1:]
    return verb, (" ".join(rest[:3]) or None)


def parse_caption(raw: str | None) -> dict | None:
    """T202: the model's structured caption -> {"action", "verb", "object", "posture"}; None when it is not valid JSON of the schema
    (`CAPTION_SCHEMA`), so the caller falls back to `parse_phrase` on the raw text. The verb is the first word(s) of the action."""
    try:
        d = json.loads(raw or "")
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("action"), str) or d.get("posture") not in POSTURES:
        return None
    obj = d.get("object")
    if obj is not None and not isinstance(obj, str):
        return None
    action = d["action"].strip().rstrip(".").lower()
    verb = parse_phrase(action)[0]
    if not verb:
        return None
    words = [w for w in re.findall(r"[a-z][a-z'-]*", (obj or "").lower()) if w not in ARTICLES]
    return {"action": action, "verb": verb, "object": " ".join(words[:3]) or None, "posture": d["posture"]}


def sentence_of(raw: str) -> str:
    """T202: the text of a caption that is not valid JSON: the raw text, or the "action" of a JSON cut off by the token limit ("" when
    the cut came before it)."""
    if not raw.lstrip().startswith("{"):
        return raw
    m = re.search(r'"action"\s*:\s*"([^"]+)', raw)
    return m.group(1).strip() if m else ""


def keys_of(verb: str | None, obj: str | None) -> tuple[str | None, str | None]:
    """The matching keys of a verb and an object: stems of the verb words, the singular of the object's last word."""
    vk = " ".join(stem(w) for w in verb.split()) if verb else None
    ok = stem(obj.split()[-1]) if obj else None
    return vk or None, ok or None


# ------------------------------------------------------------------ records

def canonical_id(session: str, label: str | None) -> str:
    """A person's id in the store. A label is only meaningful inside its session (P2 of one session is not P2 of the next one
    without re-identification evidence), so the default id carries the session."""
    return f"{label or 'unassigned'}@{session}"


def make_record(*, session: str, row: str, revision: int = 1, person: str | None, track_id: int | None = None, text: str,
                start_ms: int, end_ms: int, recorded_ms: int, confidence: float | None, source: str, version: str,
                evidence: dict | None = None, verb: str | None = None, obj: str | None = None,
                person_id: str | None = None, site: str = SITE) -> tuple[tuple[str, str], str, dict]:
    """-> (namespace, key, value). The verb and object are parsed from `text` unless given."""
    if source not in SOURCES:
        raise ValueError(f"source {source!r}: choose from {', '.join(SOURCES)}")
    if end_ms <= start_ms:
        raise ValueError("end_ms must be greater than start_ms")
    if verb is None and source not in TEXT_SOURCES:
        verb, obj = parse_phrase(text)
    if not verb and source not in TEXT_SOURCES:
        raise ValueError(f"no verb in {text!r}")
    vk, ok = keys_of(verb, obj)
    pid = person_id or canonical_id(session, person)
    value = {"schema": SCHEMA_VERSION, "person": person or "unassigned", "person_id": pid, "session": session, "track_id": track_id,
             "verb": verb, "object": obj, "verb_key": vk, "object_key": ok, "text": text, "start_ms": int(start_ms),
             "end_ms": int(end_ms), "recorded_ms": int(recorded_ms), "superseded_ms": None,
             "confidence": None if confidence is None else round(float(confidence), 4), "source": source, "version": version,
             "row": row, "revision": revision,
             "evidence": {"alert_id": None, "clip": None, "frame_offsets_ms": [], **(evidence or {})}}
    return (site, pid), key_of(session, row, revision), value


def key_of(session: str, row: str, revision: int) -> str:
    return f"{session}:{row}:{revision}"


class IntervalMerger:
    """Samples of one (session, person, source, verb, object) merged into intervals: a sample within `gap_s` of the interval's last
    sample extends it, a later one opens a new interval. A sample at t covers [t, t + pad_s). `feed` -> (row id, start_ms, end_ms,
    is_new); the row id is stable while the interval grows."""

    def __init__(self, gap_s: float, pad_s: float, exclusive: bool = False) -> None:
        self.gap_ms, self.pad_ms, self.exclusive = int(gap_s * 1000), int(pad_s * 1000), exclusive
        self.open: dict[tuple, dict] = {}
        self.n = 0

    def feed(self, key: tuple, t_ms: int) -> tuple[str, int, int, bool]:
        if self.exclusive:      # one state at a time per (session, person, source): a different one ends the others
            for k in [k for k in self.open if k[:3] == key[:3] and k != key]:
                del self.open[k]
        cur = self.open.get(key)
        if cur is not None and t_ms - cur["last"] <= self.gap_ms and t_ms >= cur["last"]:
            cur["last"] = t_ms
            return cur["row"], cur["start"], t_ms + self.pad_ms, False
        self.n += 1
        row = f"{key[3]}{self.n}" if len(key) > 3 else f"m{self.n}"
        self.open[key] = {"row": row, "start": t_ms, "last": t_ms}
        return row, t_ms, t_ms + self.pad_ms, True


# ------------------------------------------------------------------ the store

class MemoryStore:
    """The LangGraph SqliteStore with one writer thread. `put`, `correct` and `observe_*` only enqueue; `flush()` waits until the queue
    is written. A batch that fails is kept and retried at the next tick (`stats()["failed"]`, `last_error`), never dropped silently."""

    def __init__(self, path, site: str = SITE, clock: Callable[[], float] = time.time, tick_s: float = TICK_S,
                 version: str = "live-v1", cutoff: float = CHECK_CUTOFF, caption_s: float = 6.0,
                 key: bytes | None = None) -> None:
        self.path, self.site, self.clock, self.tick_s, self.version, self.cutoff = str(path), site, clock, tick_s, version, cutoff
        self.caption_s = caption_s
        self._key = KF.load_key() if key is None else key
        self._envelope = KF.EncryptedSqlite(self.path, self._key)
        self._q: list[tuple] = [("reconcile",)]
        self._cv = threading.Condition()
        self._db_lock = threading.Lock()
        self._retry: list[PutOp] = []
        self._inflight = 0
        self._closed = False
        self.batches = 0
        self.records_written = 0
        self.deleted = 0      # T305: records removed by forget / purge
        self.failed = 0
        self.last_error: str | None = None
        self.last_batch_s = 0.0
        self.max_batch_s = 0.0
        self.checks = IntervalMerger(CHECK_GAP_S, CHECK_PAD_S)
        self.captions = IntervalMerger(max(CHECK_GAP_S, 1.5 * caption_s), max(CHECK_PAD_S, caption_s), exclusive=True)
        self._obs = threading.Lock()
        self.anchor_ms: Callable[[], int] = lambda: now_ms(self.clock)      # wall ms of loop time 0 (set by `history.attach`)
        self.loop_t0: Callable[[], float] = lambda: 0.0      # T306: the loop clock's reading at loop time 0 (`loop.t0`, set by `history.attach`)
        self.session_id: str | None = None
        # docs/MULTICAM_DESIGN.md step 4: session id -> (anchor_ms, loop_t0) of another camera's session (`add_session`); the
        # primary camera's session uses `anchor_ms` and `loop_t0` above
        self.sessions_clock: dict[str, tuple[Callable[[], int], Callable[[], float]]] = {}
        self.appearance: dict[tuple[str, str], str] = {}      # T305: (session, label) -> the newest appearance caption
        self.scenes = 0
        self._conn = self._connect()
        self._store = SqliteStore(self._conn)
        self._store.setup()
        self.fts = self._setup_fts()
        # T307: the meaning vectors of the rows (recall.VEC_TABLE), written by the writer thread once an embedder is set
        self.embedder = None
        self.vindex: recall.VecIndex | None = None      # the vectors in RAM (loaded by the writer after the backfill)
        recall.setup_table(self._conn)
        self._checkpoint()
        self._envelope.seal()
        self.vec_counts = {"embedded": 0, "failed": 0, "backfilled": 0, "searches": 0, "vec_missing": 0}
        self._thread = threading.Thread(target=self._run, name="memory", daemon=True)
        self._thread.start()

    def set_embedder(self, embedder) -> None:
        """T307: `embedder.embed(texts) -> (n, d)` unit rows (recall.TextEmbedder). From now on every row with text gets its vector
        when it is written; the rows already indexed without one are embedded by the writer thread (one backfill, in order)."""
        self.embedder = embedder
        self.vindex = recall.VecIndex(int(getattr(embedder, "dim", recall.TEXT_DIM)))
        with self._cv:
            self._q.append(("backfill",))
            self._cv.notify_all()

    def _setup_fts(self) -> bool:
        """T305: the FTS5 table of the rows' text (one row per record id; superseded revisions are removed). False when this SQLite
        has no FTS5: `search` then answers [] and the asker uses the time and person queries alone."""
        try:
            self._conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE} USING fts5(text, rid UNINDEXED, session UNINDEXED, "
                               "person UNINDEXED, person_id UNINDEXED, source UNINDEXED, start_ms UNINDEXED, end_ms UNINDEXED, "
                               "tokenize='porter unicode61')")
            return True
        except sqlite3.OperationalError as e:
            log.warning("memory: no FTS5 in this SQLite (%s); text search off", e)
            return False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._envelope.work_path, check_same_thread=False, isolation_level=None, timeout=30)
        # T351 (F24-5c): set auto_vacuum=INCREMENTAL before tables exist; one-time VACUUM for pre-existing files.
        if conn.execute("PRAGMA auto_vacuum").fetchone()[0] != 2:
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            if conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is not None:
                conn.execute("VACUUM")
        # T351 (F22-2a, F22-2c): WAL + synchronous=NORMAL so readers never block writer commits and vice versa.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @contextlib.contextmanager
    def _reader(self):
        with self._envelope.read_path() as path:
            conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
            try:
                yield SqliteStore(conn)
            finally:
                conn.close()

    # ------------------------------------------------------------ writes
    def put(self, namespace: tuple[str, str], key: str, value: dict) -> None:
        """Queue one record (a later put of the same key in the same batch wins). Refused when `_retry` is at `RETRY_CAP`."""
        with self._cv:
            if len(self._retry) >= RETRY_CAP:
                self.failed += 1
                self.last_error = f"retry overflow: backlog at cap ({RETRY_CAP}), put refused"
                log.warning("memory: put refused; retry backlog at cap (%d)", RETRY_CAP)
                return
            self._q.append(("put", namespace, key, value))
            self._cv.notify_all()

    def put_record(self, rec: tuple) -> None:
        self.put(*rec)

    def correct(self, session: str, row: str, *, at_ms: int | None = None, **changes) -> None:
        """Close the open revision of (session, row) at `at_ms` (now) and open the next one with `changes` (any value field, e.g.
        `person`, `person_id`, `verb`, `object`, `start_ms`, `end_ms`, `confidence`). Both writes go in one batch."""
        with self._cv:
            self._q.append(("correct", session, row, at_ms if at_ms is not None else now_ms(self.clock), changes))
            self._cv.notify_all()

    def _checkpoint(self) -> None:
        """T351 (F22-2a): fold -wal into the main .sqlite file so copies and Volume commits are self-contained."""
        try:
            self._conn.execute("PRAGMA busy_timeout=2000")
            try:
                busy = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            finally:
                self._conn.execute("PRAGMA busy_timeout=30000")
            if busy:
                log.warning("memory: wal checkpoint incomplete (a reader is still open)")
        except sqlite3.Error:
            log.exception("memory: wal checkpoint failed")

    def flush(self, timeout: float = 30.0) -> bool:
        """Wait until everything queued is written (or `timeout`) and checkpoint WAL. False when a batch is still failing."""
        end = time.monotonic() + timeout
        with self._cv:
            self._cv.notify_all()
            while self._q or self._retry or self._inflight:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.05))
        with self._db_lock:
            self._checkpoint()
            self._envelope.seal()
        return True

    def close(self) -> None:
        self.flush(10.0)
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=15)
        with self._db_lock:
            self._checkpoint()
            with contextlib.suppress(Exception):
                self._conn.close()
            self._envelope.seal()
            self._envelope.cleanup()

    def stats(self) -> dict:
        return {"batches": self.batches, "records": self.records_written, "failed": self.failed, "last_error": self.last_error,
                "queued": len(self._q) + len(self._retry), "last_batch_s": round(self.last_batch_s, 4),
                "max_batch_s": round(self.max_batch_s, 4), "deleted": self.deleted, "scenes": self.scenes, "text_search": self.fts,
                "vec_missing": self.vec_counts["vec_missing"],
                "meaning": {"on": self.embedder is not None, "in_ram": len(self.vindex) if self.vindex is not None and self.vindex.loaded
                            else None, **self.vec_counts,
                            "embedder": self.embedder.stats() if hasattr(self.embedder, "stats") else None}}

    @staticmethod
    def _coalesce_ops(ops: list[PutOp]) -> list[PutOp]:
        """Coalesce ops by (namespace, key), keeping the latest op at the end."""
        by_key: dict[tuple, PutOp] = {}
        for op in ops:
            k = (op.namespace, op.key)
            by_key.pop(k, None)
            by_key[k] = op
        return list(by_key.values())

    def _run(self) -> None:
        while True:
            with self._cv:
                if not self._q and not self._retry and not self._closed:
                    self._cv.wait(self.tick_s)
                if not self._q and not self._retry and self._closed:
                    return
                items, self._q = self._q, []
                ops: list[PutOp] = list(self._retry)
                self._retry = []
                self._inflight = 1
            t0 = time.perf_counter()
            try:
                seg: list[tuple] = []
                for it in items:      # T305: a delete runs after what was queued before it and before what came after it
                    if it[0] not in ("delete", "backfill", "reconcile"):
                        seg.append(it)
                        continue
                    ops = self._coalesce_ops(ops + self._ops(seg))
                    seg = []
                    if ops:
                        with self._db_lock:
                            self._write_ops(ops)
                        ops = []
                    try:
                        with self._db_lock:
                            if it[0] == "reconcile":
                                self._reconcile()
                            elif it[0] == "backfill":      # T307
                                self._backfill()
                            else:
                                self._delete(*it[1:])
                    except Exception as e:      # counted; the caller's forget / purge raises (no "n"); the rest of the batch goes on
                        self.failed += 1
                        self.last_error = f"{type(e).__name__}: {e}"
                        log.exception("memory: %s failed", it[0])
                ops = self._coalesce_ops(ops + self._ops(seg))
                if ops:
                    with self._db_lock:
                        self._write_ops(ops)
                if self.failed == 0:
                    self.last_error = None
                self.last_batch_s = time.perf_counter() - t0
                self.max_batch_s = max(self.max_batch_s, self.last_batch_s)
            except Exception as e:      # not swallowed: counted, reported by `stats`, the batch is retried at the next tick
                self.failed += 1
                ops = self._coalesce_ops(ops)
                if len(ops) > RETRY_CAP:
                    overflow = len(ops) - RETRY_CAP
                    ops = ops[overflow:]
                    self.failed += overflow
                    self.last_error = f"retry overflow: {overflow} oldest op(s) dropped ({type(e).__name__}: {e})"
                    log.error("memory: retry queue overflow, dropped %d oldest op(s) (cap %d)", overflow, RETRY_CAP)
                elif len(ops) == RETRY_CAP and self.last_error and "overflow" in self.last_error:
                    self.last_error = f"retry overflow: backlog at cap ({RETRY_CAP}) ({type(e).__name__}: {e})"
                else:
                    self.last_error = f"{type(e).__name__}: {e}"
                log.exception("memory: batch failed, kept for the next tick")
                with self._cv:
                    self._retry = ops
                time.sleep(min(self.tick_s, 0.2))
            finally:
                with self._cv:
                    self._inflight = 0
                    self._cv.notify_all()

    def _write_ops(self, ops: list[PutOp]) -> None:
        self._store.batch(ops)
        self.batches += 1
        self.records_written += len(ops)
        self._index(ops)

    @staticmethod
    def _indexed(v: dict | None) -> bool:
        return v is not None and v.get("superseded_ms") is None and bool(v.get("text"))

    def _vectors(self, texts: list[str]) -> list | None:
        """T307: the meaning vectors of `texts` (None: no embedder, or it failed: counted in `vec_missing`; the rows are written
        without one and a later `set_embedder` backfills them)."""
        if self.embedder is None or not texts:
            return None
        try:
            return list(self.embedder.embed(texts))
        except Exception as e:  # noqa: BLE001 - the text rows must not wait for the meaning index
            self.vec_counts["failed"] += len(texts)
            self.vec_counts["vec_missing"] += len(texts)
            log.warning("memory: %d row(s) written without vectors (%s)", len(texts), type(e).__name__)
            return None

    def _index(self, ops: list[PutOp]) -> None:
        """T305: the FTS rows of a written batch: a current revision is (re)indexed, a superseded or deleted one removed. T307: the
        same for the rows' meaning vectors (recall.VEC_TABLE, same rid), embedded before the transaction."""
        c = self._conn
        rid_of = [f"{op.namespace[-1]}|{op.key}" for op in ops]
        keep = [i for i, op in enumerate(ops) if self._indexed(op.value)]
        vecs = self._vectors([ops[i].value["text"] for i in keep])
        vec_of = dict(zip(keep, vecs, strict=True)) if vecs is not None else {}
        gone: list[str] = []
        put: list[tuple] = []
        c.execute("BEGIN")
        try:
            for i, op in enumerate(ops):
                rid, v = rid_of[i], op.value
                if self.fts:
                    c.execute(f"DELETE FROM {FTS_TABLE} WHERE rid = ?", (rid,))
                c.execute(f"DELETE FROM {recall.VEC_TABLE} WHERE rid = ?", (rid,))
                if not self._indexed(v) or i not in vec_of:
                    gone.append(rid)
                if not self._indexed(v):
                    continue
                row = (rid, v["session"], v["person"], v["person_id"], v["source"], int(v["start_ms"]), int(v["end_ms"]))
                if self.fts:
                    c.execute(f"INSERT INTO {FTS_TABLE} (text, rid, session, person, person_id, source, start_ms, end_ms) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (v["text"], *row))
                if i in vec_of:
                    c.execute(f"INSERT INTO {recall.VEC_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (*row, recall.to_blob(vec_of[i])))
                    put.append((row, vec_of[i]))
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        if self.vindex is not None:      # after the commit: RAM never holds what the file does not
            for rid in gone:
                self.vindex.drop(rid)
            for row, vec in put:
                self.vindex.put(row, vec)
        self.vec_counts["embedded"] += len(vec_of)

    def _backfill(self, chunk: int = 256) -> None:
        """T307: vectors for the FTS rows that have none (rows written before the embedder was set, or by an older version)."""
        if self.embedder is None:
            return
        c = self._conn
        while self.fts:
            got = c.execute(f"SELECT text, rid, session, person, person_id, source, start_ms, end_ms FROM {FTS_TABLE} WHERE rid NOT IN "
                            f"(SELECT rid FROM {recall.VEC_TABLE}) LIMIT ?", (chunk,)).fetchall()
            if not got:
                break
            vecs = self._vectors([g[0] for g in got])
            if vecs is None:
                break
            c.execute("BEGIN")
            try:
                c.executemany(f"INSERT OR REPLACE INTO {recall.VEC_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                              [(*g[1:6], int(g[6]), int(g[7]), recall.to_blob(v)) for g, v in zip(got, vecs, strict=True)])
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
            self.vec_counts["backfilled"] += len(got)
            self.vec_counts["vec_missing"] = max(0, self.vec_counts["vec_missing"] - len(got))
        if self.vindex is not None and not self.vindex.loaded:      # in the writer thread: no write can slip between load and use
            self.vindex.load(c)

    def _reconcile(self) -> None:
        """T351 (F24-2): reconcile store and FTS/vector indexes on start-up (re-index unindexed current rows, drop stale index rows)."""
        c = self._conn
        indexed_rids: set[str] = set()
        indexed_ops: list[PutOp] = []
        page = 0
        while True:
            got = self._store.search((self.site,), limit=500, offset=page * 500)
            for r in got:
                if self._indexed(r.value):
                    rid = f"{r.namespace[-1]}|{r.key}"
                    indexed_rids.add(rid)
                    indexed_ops.append(PutOp(r.namespace, r.key, r.value, index=False))
            if len(got) < 500:
                break
            page += 1
        fts_rids = {r[0] for r in c.execute(f"SELECT rid FROM {FTS_TABLE}")} if self.fts else set()
        vec_rids = {r[0] for r in c.execute(f"SELECT rid FROM {recall.VEC_TABLE}")}
        stale = (fts_rids | vec_rids) - indexed_rids
        if stale:
            c.execute("BEGIN")
            try:
                for rid in stale:
                    if self.fts:
                        c.execute(f"DELETE FROM {FTS_TABLE} WHERE rid = ?", (rid,))
                    c.execute(f"DELETE FROM {recall.VEC_TABLE} WHERE rid = ?", (rid,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
            if self.vindex is not None:
                for rid in stale:
                    self.vindex.drop(rid)
        if self.fts:
            missing_ops = [op for op in indexed_ops if f"{op.namespace[-1]}|{op.key}" not in fts_rids]
            if missing_ops:
                self._index(missing_ops)

    def _delete(self, session: str | None, before_ms: int | None, sources: tuple | None, out: dict,
                person_id: str | None = None) -> None:
        """T305: every record of `session` (None: any), ending before `before_ms` (None: any time), of `sources` (None: all) removed
        from the store and the text index; `person_id` narrows it to one person ("P2@<session>"). The count goes to `out["n"]`."""
        n = 0
        for src in sources or (None,):
            flt: dict = {} if person_id is None else {"person_id": person_id}
            if session is not None:
                flt["session"] = session
            if src is not None:
                flt["source"] = src
            if before_ms is not None:
                flt["end_ms"] = {"$lt": int(before_ms)}
            while True:
                got = self._store.search((self.site,), filter=flt or None, limit=500)
                if not got:
                    break
                ops = [PutOp(r.namespace, r.key, None) for r in got]
                self._store.batch(ops)
                self._index(ops)
                n += len(ops)
        if person_id is not None:
            self.appearance = {k: v for k, v in self.appearance.items() if canonical_id(k[0], k[1]) != person_id}
        elif session is None and before_ms is None and sources is None:
            self.appearance.clear()
        elif session is not None and before_ms is None:
            self.appearance = {k: v for k, v in self.appearance.items() if k[0] != session}
        if n:
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("PRAGMA incremental_vacuum").fetchall()
        self.deleted += n
        out["n"] = n

    def _queue_delete(self, session: str | None, before_ms: int | None, sources: tuple | None, timeout: float,
                      person_id: str | None = None) -> int:
        out: dict = {}
        with self._cv:
            self._q.append(("delete", session, before_ms, sources, out, person_id))
            self._cv.notify_all()
        if not self.flush(timeout):
            raise TimeoutError("memory: the delete did not finish in time")
        if "n" not in out:
            raise RuntimeError(f"memory: the delete failed: {self.last_error}")
        return out["n"]

    def forget(self, session: str | None = None, timeout: float = 30.0) -> int:
        """T305: every record of `session` (None: every record of every session), from the store and the text index. -> records removed."""
        return self._queue_delete(session, None, None, timeout)

    def forget_person(self, person_id: str, timeout: float = 30.0) -> int:
        """Every record of one person id ("P2@<session>") from the store and the text index (a named person forgotten)."""
        return self._queue_delete(None, None, None, timeout, person_id=person_id)

    def forget_sources(self, session: str, sources: tuple, timeout: float = 30.0) -> int:
        """Every record of `sources` of one session (a forgotten person's sessions lose their scene rows, which may describe them)."""
        return self._queue_delete(session, None, tuple(sources), timeout)

    def purge(self, keep_days: float, sources: tuple = TEXT_SOURCES, timeout: float = 60.0) -> int:
        """T305/T351 (F24-5b): retention of `sources` older than `keep_days`. Defaults to `TEXT_SOURCES` (`scene`, `appearance`);
        `alert`, `caption`, and `rule_check` rows are kept by design (like `history.sqlite` alerts) unless `sources=SOURCES` is
        passed explicitly. -> records removed."""
        return self._queue_delete(None, now_ms(self.clock) - int(keep_days * 86_400_000), tuple(sources), timeout)

    def search(self, text: str, *, sources: tuple | None = None, lo: int | None = None, hi: int | None = None, session: str | None = None,
               person: str | None = None, limit: int = 20, all_words: bool = False) -> list[dict]:
        """T305: rows whose text matches the words of `text` (FTS5 with the porter stemmer, any of the words; bm25 order, best first),
        overlapping [lo, hi] when given; `all_words`: only rows with every content word (fts_query).
        -> [{"rid", "text", "session", "person", "person_id", "source", "start_ms", "end_ms", "score"}]."""
        q = fts_query(text, all_words=all_words)
        if not self.fts or not q:
            return []
        where, args = [f"{FTS_TABLE} MATCH ?"], [q]
        if sources:
            where.append(f"source IN ({', '.join('?' * len(sources))})")
            args += list(sources)
        if session:
            where.append("session = ?")
            args.append(session)
        if person:
            where.append("person = ?" if "@" not in person else "person_id = ?")
            args.append(person)
        if hi is not None:
            where.append("CAST(start_ms AS INTEGER) < ?")
            args.append(int(hi))
        if lo is not None:
            where.append("CAST(end_ms AS INTEGER) > ?")
            args.append(int(lo))
        sql = (f"SELECT rid, text, session, person, person_id, source, start_ms, end_ms, bm25({FTS_TABLE}) FROM {FTS_TABLE} "
               f"WHERE {' AND '.join(where)} ORDER BY bm25({FTS_TABLE}), CAST(start_ms AS INTEGER) LIMIT ?")
        with self._envelope.read_path() as path:
            conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
            try:
                got = conn.execute(sql, [*args, max(1, min(int(limit), MAX_PAGE))]).fetchall()
            finally:
                conn.close()
        names = ("rid", "text", "session", "person", "person_id", "source", "start_ms", "end_ms", "score")
        return [dict(zip(names, (*r[:6], int(r[6]), int(r[7]), round(float(r[8]), 4)), strict=True)) for r in got]

    def search_meaning(self, text: str, *, sources: tuple | None = None, lo: int | None = None, hi: int | None = None,
                       session: str | None = None, person: str | None = None, limit: int = 20) -> list[dict]:
        """T307: the rows nearest to `text` in meaning (the embedder's cosine, no threshold: the nearest rows come back even when none
        is close), with the filters of `search`. [] without an embedder or text. -> the dicts of `search`, "score" = cosine."""
        if self.embedder is None or not (text or "").strip():
            return []
        q = self.embedder.embed([text])[0]
        self.vec_counts["searches"] += 1
        limit = max(1, min(int(limit), MAX_PAGE))
        flt = {"sources": sources, "lo": lo, "hi": hi, "session": session, "person": person}
        with self._envelope.read_path() as path:
            conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
            try:
                if self.vindex is not None and self.vindex.loaded:
                    got = self.vindex.search(q, limit, **flt)
                else:      # before the writer has loaded the RAM index: the same scores from the file (numpy)
                    got = recall.nearest_rows(conn, q, use_vec=False, limit=limit, **flt)
                texts = {}
                if got and self.fts:
                    rids = [g["rid"] for g in got]
                    texts = dict(conn.execute(f"SELECT rid, text FROM {FTS_TABLE} WHERE rid IN ({', '.join('?' * len(rids))})", rids))
            finally:
                conn.close()
        return [{**g, "text": texts.get(g["rid"], ""), "start_ms": int(g["start_ms"]), "end_ms": int(g["end_ms"])} for g in got]

    def _ops(self, items: list[tuple]) -> list[PutOp]:
        """The batch: puts coalesced by key (last wins), corrections as close + open (read from this batch first, then the store)."""
        puts: dict[tuple, dict] = {}
        for it in items:
            if it[0] == "put":
                _, ns, key, value = it
                puts[(ns, key)] = value
                continue
            _, session, row, at_ms, changes = it
            try:
                found = self._open_revision(session, row, puts)
                if found is None:
                    log.warning("memory: no open record %s:%s to correct", session, row)
                    continue
                ns, key, old = found
                new = {**old, **changes, "revision": old["revision"] + 1, "recorded_ms": at_ms, "superseded_ms": None}
                if "person_id" not in changes and "person" in changes:
                    new["person_id"] = canonical_id(session, changes["person"])
                if "verb" in changes or "object" in changes:
                    new["verb_key"], new["object_key"] = keys_of(new["verb"], new["object"])
                if new["end_ms"] <= new["start_ms"]:
                    raise ValueError("a correction must keep end_ms > start_ms")
                puts[(ns, key)] = {**old, "superseded_ms": at_ms}
                puts[((self.site, new["person_id"]), key_of(session, row, new["revision"]))] = new
            except Exception as e:
                self.failed += 1
                self.last_error = f"{type(e).__name__}: {e}"
                log.exception("memory: correction %s:%s dropped; keeping other %d queued put(s)", session, row, len(puts))
        return [PutOp(ns, key, value, index=False) for (ns, key), value in puts.items()]

    def _open_revision(self, session: str, row: str, pending: dict) -> tuple | None:
        best = None
        for (ns, key), v in pending.items():
            if v["session"] == session and v["row"] == row and v["superseded_ms"] is None \
                    and (best is None or v["revision"] > best[2]["revision"]):
                best = (ns, key, v)
        if best is None:
            with self._reader() as st:
                for r in st.search((self.site,), filter={"session": session, "row": row, "superseded_ms": None}, limit=50):
                    if best is None or r.value["revision"] > best[2]["revision"]:
                        best = (r.namespace, r.key, r.value)
        return best

    # ------------------------------------------------------------ the sources
    def add_session(self, session: str, anchor_ms: Callable[[], int], loop_t0: Callable[[], float]) -> None:
        """docs/MULTICAM_DESIGN.md step 4: the rows of `session` (another camera's) are placed on that camera's loop clock: its
        `anchor_ms` (wall ms of its loop time 0) and `loop_t0` (its loop clock at loop time 0)."""
        self.sessions_clock[session] = (anchor_ms, loop_t0)

    def wall_ms(self, t: float | None, session: str | None = None) -> int:
        """Wall-clock ms (UTC capture time) of loop time `t` seconds (of the loop of `session` when it was added by `add_session`)."""
        clk = self.sessions_clock.get(session) if session is not None else None
        anchor = clk[0] if clk is not None else self.anchor_ms
        return round(anchor() + (0.0 if t is None else t) * 1000)

    def clock_ms(self, t_clock: float, session: str | None = None) -> int:
        """T306: wall-clock ms of a reading of the loop's clock (`loop.clock.now()`: the frame buffer's times). Event times (`t`) are
        loop time, `clock.now() - loop.t0`; the buffer's are the clock itself, so they are shifted by `loop.t0` first. Keyframes are
        stamped through this, so a row and the keyframes taken at its moment share one time base."""
        clk = self.sessions_clock.get(session) if session is not None else None
        t0 = clk[1] if clk is not None else self.loop_t0
        return self.wall_ms(float(t_clock) - float(t0()), session)

    def observe_alert(self, *, session: str, alert_id: str, label: str, person: str | None, t: float | None, confidence: float | None,
                      clip: str | None = None, track_id: int | None = None) -> None:
        """A confirmed alert: interval = the alert's window (the 4 s before `t`)."""
        end = self.wall_ms(t, session)
        offsets = [round(-WINDOW_S * 1000 * (1 - i / (N_FRAMES - 1))) for i in range(N_FRAMES)]
        ev = {"alert_id": alert_id, "clip": clip, "frame_offsets_ms": offsets}
        self.put_record(make_record(session=session, row=alert_id, person=person, track_id=track_id, text=label,
                                    start_ms=end - int(WINDOW_S * 1000), end_ms=end, recorded_ms=now_ms(self.clock),
                                    confidence=confidence, source="alert", version=self.version, evidence=ev, site=self.site))

    def observe_check(self, *, session: str, person: str | None, rule: str, p_yes: float | None, t: float | None,
                      track_id: int | None = None) -> None:
        """One per-person rule check; above the cutoff it extends (or opens) an interval of that person and rule."""
        if person is None or p_yes is None or p_yes < self.cutoff or t is None:
            return
        t_ms = self.wall_ms(t, session)
        with self._obs:
            row, start, end, _new = self.checks.feed((session, person, "rule_check", "k", rule), t_ms)
        self.put_record(make_record(session=session, row=row, person=person, track_id=track_id, text=rule, start_ms=start, end_ms=end,
                                    recorded_ms=now_ms(self.clock), confidence=p_yes, source="rule_check", version=self.version,
                                    evidence={"frame_offsets_ms": [0]}, site=self.site))

    def observe_caption(self, *, session: str, person: str | None, text: str, t_ms: int | None = None,
                        track_id: int | None = None, fields: dict | None = None, delay_ms: int | None = None) -> bool:
        """One caption of a tracked person. `fields` (T202, `parse_caption`) give the verb, object and posture; without them the
        verb and object are parsed from the text by rule. False when it has no verb. T320: `t_ms` is the frame's capture time;
        `delay_ms` (optional, in the evidence) the ms from that capture to the model's answer."""
        extra: dict = {}
        if fields:
            text, verb, obj, extra = fields["action"], fields["verb"], fields["object"], {"posture": fields["posture"]}
        else:
            text = sentence_of(text)
            verb, obj = parse_phrase(text)
        if delay_ms is not None:
            extra["delay_ms"] = int(delay_ms)
        if not verb or person is None:
            return False
        t_ms = now_ms(self.clock) if t_ms is None else t_ms
        look = self.appearance.get((session, person))
        if look:
            extra["appearance"] = look      # T305: the person's newest appearance caption, on their caption rows
        with self._obs:
            row, start, end, _new = self.captions.feed((session, person, "caption", "c", keys_of(verb, obj)), t_ms)
        self.put_record(make_record(session=session, row=row, person=person, track_id=track_id, text=text.strip().rstrip("."),
                                    start_ms=start, end_ms=end, recorded_ms=now_ms(self.clock), confidence=None, source="caption",
                                    version=self.version, evidence={"frame_offsets_ms": [0], **extra}, verb=verb, obj=obj, site=self.site))
        return True

    def observe_appearance(self, *, session: str, person: str | None, text: str | None, t_ms: int | None = None,
                           track_id: int | None = None, delay_ms: int | None = None) -> bool:
        """T305: one appearance caption of a tracked person (clothing, colours, carried items, age group): a row of the person with
        source `appearance` over APPEARANCE_SPAN_S, and the text on the person's next caption rows. False when empty."""
        text = re.sub(r"\s+", " ", (text or "")).strip().rstrip(".")
        if not text or person is None:
            return False
        t_ms = now_ms(self.clock) if t_ms is None else t_ms
        self.appearance[(session, person)] = text
        with self._obs:
            self.captions.n += 1
            row = f"a{self.captions.n}"
        self.put_record(make_record(session=session, row=row, person=person, track_id=track_id, text=text, start_ms=t_ms,
                                    end_ms=t_ms + int(APPEARANCE_SPAN_S * 1000), recorded_ms=now_ms(self.clock), confidence=None,
                                    source="appearance", version=self.version, site=self.site,
                                    evidence={"frame_offsets_ms": [0], **({} if delay_ms is None else {"delay_ms": int(delay_ms)})}))
        return True

    def observe_scene(self, *, session: str, text: str | None, t_ms: int | None = None, labels=(), span_s: float = SCENE_CAPTION_S,
                      delay_ms: int | None = None) -> bool:
        """T305: one caption of the whole frame: a row with source `scene` (person "scene", one namespace per session) over `span_s`,
        with the track labels in view in its evidence. False when empty."""
        text = re.sub(r"\s+", " ", (text or "")).strip()
        if not text:
            return False
        t_ms = now_ms(self.clock) if t_ms is None else t_ms
        with self._obs:
            self.scenes += 1
            row = f"s{self.scenes}"
        self.put_record(make_record(session=session, row=row, person="scene", text=text, start_ms=t_ms,
                                    end_ms=t_ms + max(1, int(span_s * 1000)), recorded_ms=now_ms(self.clock), confidence=None,
                                    source="scene", version=self.version,
                                    evidence={"frame_offsets_ms": [0], "labels": sorted(labels),
                                              **({} if delay_ms is None else {"delay_ms": int(delay_ms)})},
                                    person_id=f"scene@{session}", site=self.site))
        return True

    # ------------------------------------------------------------ queries
    def _visible(self, v: dict, asof: int) -> bool:
        return v["recorded_ms"] <= asof and (v["superseded_ms"] is None or v["superseded_ms"] > asof)

    def query(self, *, mode: str = "overlap", person: str | None = None, lo: int | None = None, hi: int | None = None,
              at: int | None = None, verb: str | None = None, obj: str | None = None, session: str | None = None,
              source: str | None = None, asof: int | None = None, limit: int = 100, cursor: str | None = None) -> dict:
        """-> {"rows", "next", "asof", "total"}.
        overlap: rows with start < hi AND end > lo. point: start <= at AND end > at. last: the single row with the greatest onset
        (start) before `hi` (default now); ties by key. `person` is a label ("P2": every session), a person id ("P2@<session>"), or
        None (everyone). Rows are visible as recorded at `asof` (default: now, i.e. current revisions) and ordered by (start, key);
        `cursor` (from "next") continues the same snapshot."""
        if mode not in ("overlap", "point", "last"):
            raise ValueError("mode must be overlap, point or last")
        limit = max(1, min(int(limit), MAX_PAGE))
        offset = 0
        if cursor:
            c = json.loads(cursor)
            asof, offset = c["asof"], c["offset"]
        asof = now_ms(self.clock) if asof is None else int(asof)
        flt: dict = {}
        ns: tuple = (self.site,)
        if person:
            if "@" in person:
                ns = (self.site, person)
            else:
                flt["person"] = person
        if session:
            flt["session"] = session
        if source:
            flt["source"] = source
        if verb:
            flt["verb_key"] = keys_of(verb, None)[0]
        if obj:
            flt["object_key"] = keys_of(None, obj)[1]
        if mode == "overlap":
            if hi is not None:
                flt["start_ms"] = {"$lt": int(hi)}
            if lo is not None:
                flt["end_ms"] = {"$gt": int(lo)}
        elif mode == "point":
            if at is None:
                raise ValueError("point needs a time")
            flt["start_ms"] = {"$lte": int(at)}
            flt["end_ms"] = {"$gt": int(at)}
        else:
            flt["start_ms"] = {"$lt": int(now_ms(self.clock) if hi is None else hi)}
        rows: list[dict] = []
        with self._reader() as st:
            page = 0
            while True:
                got = st.search(ns, filter=flt or None, limit=500, offset=page * 500)
                rows += [dict(r.value, key=r.key) for r in got if self._visible(r.value, asof)]
                if len(got) < 500:
                    break
                page += 1
        rows.sort(key=lambda v: (v["start_ms"], v["key"]))
        total = len(rows)
        if mode == "last":
            rows, total = rows[-1:], min(total, 1)
        out = rows[offset: offset + limit]
        nxt = None
        if offset + limit < total:
            nxt = json.dumps({"asof": asof, "offset": offset + limit})
        return {"rows": [row_view(r) for r in out], "next": nxt, "asof": asof, "total": total}

    def people(self) -> list[dict]:
        """Every person label seen: [{person, sessions, n, first_ms, last_ms}] ordered by label."""
        agg: dict[str, dict] = {}
        with self._reader() as st:
            page = 0
            while True:
                got = st.search((self.site,), limit=500, offset=page * 500)
                for r in got:
                    v = r.value
                    if v["superseded_ms"] is not None or v.get("source") in TEXT_SOURCES:      # T305: scene rows are no person
                        continue
                    a = agg.setdefault(v["person"], {"person": v["person"], "sessions": set(), "n": 0, "first_ms": v["start_ms"],
                                                     "last_ms": v["end_ms"]})
                    a["sessions"].add(v["session"])
                    a["n"] += 1
                    a["first_ms"], a["last_ms"] = min(a["first_ms"], v["start_ms"]), max(a["last_ms"], v["end_ms"])
                if len(got) < 500:
                    break
                page += 1
        return [{**a, "sessions": sorted(a["sessions"])} for a in sorted(agg.values(), key=lambda a: (len(a["person"]), a["person"]))]


def fts_query(text: str, max_terms: int = 12, all_words: bool = False) -> str:
    """T305: an FTS5 query of the content words of `text`: each word quoted (no FTS syntax reaches the engine), joined by OR (bm25
    ranks rows with more and rarer words first). Expands irregular past-tense verbs to their base lemma ("drank" -> "drink").
    `all_words`: every content word must match (a word and its lemma are one OR group; the groups are joined by AND)."""
    words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOPWORDS and len(w) > 1]
    if all_words:
        groups: list[str] = []
        for w in dict.fromkeys(words):
            alts = [w] + ([IRREGULAR_VERBS[w]] if IRREGULAR_VERBS.get(w) and IRREGULAR_VERBS[w] != w else [])
            groups.append("(" + " OR ".join(f'"{a}"' for a in alts) + ")")
        return " AND ".join(groups[:max_terms])
    seen: list[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
        base = IRREGULAR_VERBS.get(w)
        if base and base not in seen:
            seen.append(base)
    return " OR ".join(f'"{w}"' for w in seen[:max_terms])


# Words that name no event of their own: an open question ("What happened?", "What was going on yesterday?") made of only these
# (and STOPWORDS, numbers) names nothing to check by looking.
_OPEN = ("happen happens happened happening go goes going went gone occur occurs occurred occurring on anything everything nothing else "
         "new today yesterday tonight now earlier recently ago last minute minutes hour hours second seconds morning afternoon evening night")
OPEN_EVENT_WORDS = frozenset(_OPEN.split())


def names_event(text: str) -> bool:
    """True when `text` has a content word (not a stop word, a number or an OPEN_EVENT_WORDS word) that can name an event."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    return any(w not in STOPWORDS and w not in OPEN_EVENT_WORDS and len(w) > 1 for w in words)


def row_view(v: dict) -> dict:
    """A record as the API shows it: the value, ISO times, and the clip links of its evidence."""
    ev = v["evidence"]
    aid = ev.get("alert_id")
    clip = None if not aid else {"alert_id": aid, "thumb": f"/api/history/alerts/{aid}/thumb.jpg", "path": ev.get("clip"),
                                 "frames": [f"/api/history/alerts/{aid}/frame/{k}.jpg" for k in range(len(ev.get("frame_offsets_ms", [])))]}
    return {**v, "start": iso_ms(v["start_ms"]), "end": iso_ms(v["end_ms"]), "clip": clip}


def coalesce(rows: list[dict]) -> list[dict]:
    """Rows of one person with the same verb and object that overlap or touch become one (an alert and the checks that led to it are
    one action): the earliest start, the latest end, the evidence of the alert when there is one."""
    out: list[dict] = []
    for r in sorted(rows, key=lambda x: (x["person"], x["session"], x["verb_key"], x["object_key"] or "", x["start_ms"])):
        p = out[-1] if out else None
        if p and (p["person"], p["session"], p["verb_key"], p["object_key"]) == (r["person"], r["session"], r["verb_key"], r["object_key"]) \
                and r["start_ms"] <= p["end_ms"]:
            p["end_ms"] = max(p["end_ms"], r["end_ms"])
            p["end"] = iso_ms(p["end_ms"])
            if r["source"] == "alert" and p["source"] != "alert":
                p.update(clip=r["clip"], evidence=r["evidence"], text=r["text"], confidence=r["confidence"], source="alert", key=r["key"])
            continue
        out.append(dict(r))
    return sorted(out, key=lambda x: (x["start_ms"], x["key"]))


# ------------------------------------------------------------------ rebuild from the history store

def rebuild(memory: MemoryStore, history_db: str, key: bytes | None = None) -> int:
    """Project the alerts and the rule checks of a history database into `memory` (deterministic keys: running it again, or over a
    live store, writes the same records). -> number of records queued. Captions are not in the history tables and are not rebuilt."""
    n = 0
    k = getattr(memory, "_key", None) if key is None else key
    if k is None:
        k = KF.load_key()
    env = KF.EncryptedSqlite(history_db, k)
    db = sqlite3.connect(env.work_path)
    db.row_factory = sqlite3.Row
    try:
        # T320 (F12): the session's anchor as the live store fixed it (`sessions.anchor_ms`); `started` for a file or row without one
        cols = {r[1] for r in db.execute("PRAGMA table_info(sessions)")}
        pick = "anchor_ms" if "anchor_ms" in cols else "NULL AS anchor_ms"
        starts = {r["id"]: int(r["anchor_ms"]) if r["anchor_ms"] is not None else parse_time(r["started"])
                  for r in db.execute(f"SELECT id, started, {pick} FROM sessions")}
        for a in db.execute("SELECT * FROM alerts ORDER BY rowid"):
            if "suppressed" in a.keys() and a["suppressed"]:  # noqa: SIM118 - item 2: held back by the false-alarm memory (Row `in` reads values)
                continue
            wall = parse_time(a["wall"])
            t = a["t"]
            end = starts[a["session"]] + round(t * 1000) if t is not None and a["session"] in starts else wall
            clip = f"clips/{a['session']}/{a['id']}"
            ev = {"alert_id": a["id"], "clip": clip,
                  "frame_offsets_ms": [round(-WINDOW_S * 1000 * (1 - i / (N_FRAMES - 1))) for i in range(N_FRAMES)]}
            memory.put_record(make_record(session=a["session"], row=a["id"], person=a["person"], text=a["rule"],
                                          start_ms=end - int(WINDOW_S * 1000), end_ms=end, recorded_ms=wall,
                                          confidence=a["confirm_p"] if a["confirm_p"] is not None else a["p"], source="alert",
                                          version=memory.version, evidence=ev, site=memory.site))
            n += 1
        merger = IntervalMerger(CHECK_GAP_S, CHECK_PAD_S)
        for c in db.execute("SELECT * FROM checks ORDER BY rowid"):
            if c["person"] is None or c["p"] is None or c["p"] < memory.cutoff or c["t"] is None or c["session"] not in starts:
                continue
            t_ms = starts[c["session"]] + round(c["t"] * 1000)
            row, s, e, _ = merger.feed((c["session"], c["person"], "rule_check", "k", c["rule"]), t_ms)
            memory.put_record(make_record(session=c["session"], row=row, person=c["person"], text=c["rule"], start_ms=s, end_ms=e,
                                          recorded_ms=min(t_ms, now_ms(memory.clock)), confidence=c["p"], source="rule_check", version=memory.version,
                                          evidence={"frame_offsets_ms": [0]}, site=memory.site))
            n += 1
    finally:
        db.close()
        env.cleanup()
    return n


# ------------------------------------------------------------------ questions in words

class AskError(ValueError):
    """The question could not be turned into a query; the message is shown to the user."""


class TimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str                         # none | relative | day | clock | absolute
    amount: float | None = None       # relative: how many `unit`s back; day: days ago (0 today, 1 yesterday)
    unit: str | None = None           # second | minute | hour | day
    start: str | None = None          # clock "HH:MM" / absolute ISO
    end: str | None = None


class AskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: str                       # interval | point | last
    person: str | None = None
    verb: str | None = None
    object: str | None = None
    time: TimeSpec


ASK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["intent", "person", "verb", "object", "time"],
    "properties": {
        "intent": {"enum": ["interval", "point", "last"]},
        "person": {"type": ["string", "null"]}, "verb": {"type": ["string", "null"]}, "object": {"type": ["string", "null"]},
        "time": {"type": "object", "additionalProperties": False, "required": ["kind", "amount", "unit", "start", "end"],
                 "properties": {"kind": {"enum": ["none", "relative", "day", "clock", "absolute"]},
                                "amount": {"type": ["number", "null"]}, "unit": {"enum": ["second", "minute", "hour", "day", None]},
                                "start": {"type": ["string", "null"]}, "end": {"type": ["string", "null"]}}}}}
ASK_SYSTEM = (
    "You turn a question about what people did on camera into JSON. intent: interval = what did somebody do (between or during "
    "times), point = what was somebody doing / who did X at one moment, last = when did somebody last do X. person: P1, P2, ... or null. "
    "verb and object: the action as base-form words (open, door), null when not asked. time: kind none (no time named), relative "
    "(amount and unit, e.g. last 10 minutes), day (amount = days ago: today 0, yesterday 1), clock (start and end as HH:MM, end null "
    "for one moment), absolute (ISO 8601 start and end). Do not compute dates. Answer with the JSON only.")
UNITS_S = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}
REL_RE = re.compile(r"\b(?:last|past|previous)\s+(?:(\d+(?:\.\d+)?|an?|one)\s*)?(second|sec|minute|min|hour|hr|day)s?\b")


def parse_relative(text: str) -> tuple[float, str] | None:
    """"in the last 10 minutes" -> (10, "minute"); None when the text names no such span. Code, not the model, decides."""
    m = REL_RE.search(text.lower())
    if not m:
        return None
    n = 1.0 if m.group(1) in (None, "a", "an", "one") else float(m.group(1))
    return n, {"sec": "second", "min": "minute", "hr": "hour"}.get(m.group(2), m.group(2))


WHO_NOW_MS = 90_000          # ... and those described in the last 90 s (on camera now) before them
WHO_SEARCH_LIMIT = 60          # appearance rows looked at for a description (old sessions' look-alikes must not crowd out today's)
WHO_RECENT_MS = 10 * 60_000     # people described in the question: those seen this recently come first


def resolve_time(spec: TimeSpec, now: int, tz_offset_min: int = 0, text: str = "") -> tuple[int | None, int | None]:
    """-> (lo_ms, hi_ms); (None, None) for no time. Relative and clock times are resolved here, in the user's zone (minutes east of UTC)."""
    rel = parse_relative(text) if text else None
    if rel is not None:
        n, unit = rel
        return now - int(n * UNITS_S[unit] * 1000), now
    off = tz_offset_min * 60_000
    day0 = ((now + off) // 86_400_000) * 86_400_000 - off      # local midnight of today, as UTC ms
    if spec.kind == "none":
        return None, None
    if spec.kind == "relative":
        if spec.amount is None or spec.unit not in UNITS_S or spec.amount < 0:
            raise AskError("I did not understand the time span.")
        return now - int(spec.amount * UNITS_S[spec.unit] * 1000), now
    if spec.kind == "day":
        d = int(spec.amount or 0)
        return day0 - d * 86_400_000, day0 - d * 86_400_000 + 86_400_000
    if spec.kind == "clock":
        def hm(s: str | None) -> int | None:
            if s is None:
                return None
            m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", s.strip())
            if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
                raise AskError(f"I did not understand the time {s!r}.")
            t = day0 + (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3) or 0)) * 1000
            return t - 86_400_000 if t > now else t           # a clock time in the future is yesterday's
        a, b = hm(spec.start), hm(spec.end)
        if a is None:
            raise AskError("I did not understand the time.")
        if b is not None and b <= a:
            b += 86_400_000
        return a, b if b is not None else a + 1
    if spec.kind == "absolute":
        try:
            start_s = (spec.start or "").strip() if spec.start else ""
            if spec.end is None and re.fullmatch(r"\d{4}-\d{2}-\d{2}", start_s):
                d = dt.date.fromisoformat(start_s)
                a = int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp() * 1000) - off
                return a, a + 86_400_000
            a, b = parse_time(spec.start), parse_time(spec.end)
        except ValueError as e:
            raise AskError(str(e)) from e
        if a is None:
            raise AskError("I did not understand the time.")
        return a, b if b is not None else a + 1
    raise AskError("I did not understand the time.")


DEFAULT_TZ = "Asia/Kolkata"      # T204: the zone of the viewers when the page names none
_FALLBACK_OFFSET_MIN = {DEFAULT_TZ: 330}      # when the system has no tz database


def zone_offset(tz: str | None = None, tz_offset_min: int | None = None) -> Callable[[int], int]:
    """T204: `offset(ms) -> minutes east of UTC` of the asker's zone: the IANA name `tz` (an unknown name is ignored), else the
    fixed `tz_offset_min`, else DEFAULT_TZ. A named zone follows its daylight-saving changes."""
    names = [(tz or "").strip()] + ([DEFAULT_TZ] if tz_offset_min is None else [])
    for name in names:
        if not name:
            continue
        try:
            zone = zoneinfo.ZoneInfo(name)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError, OSError):
            if name in _FALLBACK_OFFSET_MIN:
                return lambda ms, fixed=_FALLBACK_OFFSET_MIN[name]: fixed
            continue
        return lambda ms, zone=zone: round(dt.datetime.fromtimestamp(ms / 1000.0, zone).utcoffset().total_seconds() / 60)
    return lambda ms, fixed=int(tz_offset_min or 0): fixed


def _local(ms: int, offset: Callable[[int], int]) -> dt.datetime:
    return dt.datetime.fromtimestamp((ms + offset(ms) * 60_000) / 1000.0, dt.UTC)


def local_text(ms: int, offset: Callable[[int], int], now: int | None = None, with_date: bool | None = None) -> str:
    """T204: a time as people say it: "4:14:54 pm" on the same local day as `now`, else "21 Nov 4:14:54 pm" (with the year when it is
    another year, or when `now` is None). `with_date` True/False forces the choice."""
    d = _local(ms, offset)
    clock = f"{d.hour % 12 or 12}:{d.minute:02d}:{d.second:02d} {'pm' if d.hour >= 12 else 'am'}"
    n = None if now is None else _local(now, offset)
    if with_date is None:
        with_date = n is None or d.date() != n.date()
    if not with_date:
        return clock
    return f"{d.day} {d.strftime('%b')}{' ' + str(d.year) if n is None or d.year != n.year else ''} {clock}"


QUESTION_START = re.compile(r"^\s*(?:hey\s+|please\s+|ok\s+)?(what|when|who|where|which|did|do|does|is|are|was|were|has|have|can|could|how many|how long|how often)\b", re.IGNORECASE)


STRONG_START = re.compile(r"^\s*(?:hey\s+|please\s+|ok\s+)?(?:what|who|did|does|is|are|was|were|has|have|can|could|how many|how long|how often)\b", re.IGNORECASE)
WEAK_AUX = re.compile(r"^\s*(?:hey\s+|please\s+|ok\s+)?(?:when|where|which)\s+(?:did|do|does|was|were|has|have|is|are)\b", re.IGNORECASE)
INSTRUCTION_LEAD = re.compile(r"^\s*(?:tell me|alert me|notify me|let me know|watch for|stop watching)\b", re.IGNORECASE)


def is_question(text: str) -> bool:
    """T199: spoken or typed text that asks about the past ("what did P2 do ...") instead of giving an instruction. T214: "When someone has
    fallen, tell me" is an instruction: a sentence starting with when/where/which is a question only when it ends in "?" or its next word is
    an auxiliary ("when did P1 ..."); one starting with what/who/did/does/is/are/was/were/has/have/can/could/how many/how long (or ending
    in "?" without an instruction cue) is a question."""
    t = text.strip()
    if t.endswith("?") and not INSTRUCTION_LEAD.match(t):
        return True
    if not QUESTION_START.match(t):
        return False
    return bool(STRONG_START.match(t)) or bool(WEAK_AUX.match(t))


class Asker:
    """`ask(text)` -> {"answer", "spoken", "plan", "rows", "observed"}. `model_json(system, user, schema) -> str` is the resident
    Qwen3-VL (any callable in tests); its output is validated (`AskPlan`) and the query is run by code. The answer is a template over
    the returned rows: the model never decides which rows match."""

    def __init__(self, memory: MemoryStore, model_json: Callable[[str, str, dict], str], clock: Callable[[], float] = time.time) -> None:
        self.memory, self.model_json, self.clock = memory, model_json, clock

    def plan(self, text: str) -> AskPlan:
        try:
            raw = self.model_json(ASK_SYSTEM, text, ASK_SCHEMA)
            data = json.loads(raw)
            plan = AskPlan.model_validate(data)
        except (ValueError, ValidationError, TypeError) as e:
            raise AskError("I could not understand that question.") from e
        if plan.intent not in ("interval", "point", "last"):
            raise AskError("I could not understand that question.")
        if plan.person is not None:
            m = re.fullmatch(r"\s*p\s*(\d+)\s*", plan.person, re.IGNORECASE)
            plan.person = f"P{m.group(1)}" if m else None
        m = re.search(r"\bP\s?(\d+)\b", text, re.IGNORECASE)      # a person named in the question is the one asked about
        if m:
            plan.person = f"P{m.group(1)}"
        return plan

    def ask(self, text: str, tz_offset_min: int | None = None, session: str | None = None, tz: str | None = None) -> dict:
        """`tz`: the asker's IANA zone ("Asia/Kolkata"); else `tz_offset_min` (minutes east of UTC); else DEFAULT_TZ (T204)."""
        text = check_question(text)
        return self.answer(self.plan(text), text, tz_offset_min, session, tz)

    def answer(self, plan: AskPlan, text: str, tz_offset_min: int | None = None, session: str | None = None, tz: str | None = None) -> dict:
        """The T199 answer of a validated plan: the exact query, then the template. T305: scene and appearance rows are left out."""
        now = now_ms(self.clock)
        offset = zone_offset(tz, tz_offset_min)
        lo, hi = resolve_time(plan.time, now, offset(now), text)
        q: dict = {"person": plan.person, "verb": plan.verb, "obj": plan.object, "session": session}
        if plan.intent == "interval":
            res = self.memory.query(mode="overlap", lo=lo, hi=hi, limit=MAX_PAGE, **q)
        elif plan.intent == "point":
            at = lo if lo is not None else now
            res = self.memory.query(mode="point", at=at, limit=MAX_PAGE, **q)
            lo, hi = at, at
        else:
            res = self.memory.query(mode="last", lo=lo, hi=hi if hi is not None else now, **q)
            if res["rows"] and res["rows"][0].get("source") in TEXT_SOURCES:      # T305: the newest action row, not a scene/appearance row
                best: list[dict] = []
                for src in ("caption", "alert", "rule_check"):
                    cand = self.memory.query(mode="last", lo=lo, hi=hi if hi is not None else now, source=src, **q)["rows"]
                    best.extend(cand)
                res["rows"] = sorted(best, key=lambda r: (r["end_ms"], r["start_ms"]))[-1:]
        res["rows"] = [r for r in res["rows"] if r.get("source") not in TEXT_SOURCES]
        rows = res["rows"] if plan.intent == "last" else coalesce(res["rows"])
        seen = None if rows or plan.intent == "last" else self.people_seen(plan.intent, lo, hi, now, session)
        answer = render(plan, rows, lo, hi, offset, seen, now)
        return {"answer": answer, "spoken": spoken(answer), "plan": plan.model_dump(), "rows": rows, "observed": bool(rows),
                "people_seen": seen, "asof": res["asof"], "from_ms": lo, "to_ms": hi}

    def people_seen(self, intent: str, lo: int | None, hi: int | None, now: int, session: str | None) -> list[str]:
        """T202: the people with any record in the interval (or at the moment), whatever the question asked about."""
        if intent == "point":
            res = self.memory.query(mode="point", at=lo if lo is not None else now, limit=MAX_PAGE, session=session)
        else:
            res = self.memory.query(mode="overlap", lo=lo, hi=hi, limit=MAX_PAGE, session=session)
        names = {r["person"] for r in res["rows"] if r.get("person") and r["person"] not in ("unassigned", "scene")}
        return sorted(names, key=lambda n: (len(n), n))


_PRESENCE = re.compile(r"^\s*(who|which people|what people)\s+(was|were|is|are|has been|have been|came|showed up|appeared)\b"
                       r"(\s+(here|there|around|present|in|at|on|inside|seen|visible|by)\b.*)?\s*\??\s*$", re.IGNORECASE)
_PRESENCE_ACTION = re.compile(r"\b(doing|did|holding|wearing|sitting|standing|walking|running|lying|talking|eating|drinking|"
                              r"carrying|using|opened|closed|left|entered|fell|before|after|when)\b", re.IGNORECASE)


_WORD = re.compile(r"[a-z]+")
_PAIR_STOP = {"the", "a", "an", "in", "with", "and", "of", "on", "who", "man", "woman", "person", "guy", "girl", "boy", "lady", "one",
              "wearing", "did", "do", "was", "is", "what", "that", "this", "someone", "people"}


def phrase_pairs(who: str | None) -> list[tuple[str, str]]:
    """The adjacent content-word pairs of a description ("the man in the dark shirt" -> [("dark", "shirt")])."""
    words = [w for w in _WORD.findall((who or "").lower()) if w not in _PAIR_STOP]
    return list(itertools.pairwise(words))


def pair_in(a: str, b: str, text: str, gap: int = 3) -> bool:
    """`a` comes before `b` in `text` with at most `gap` words between them ("dark blue long-sleeved shirt" has "dark ... shirt")."""
    words = _WORD.findall(text.lower())
    stem = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") else w
    words = [stem(w) for w in words]
    a, b = stem(a), stem(b)
    return any(w == a and b in words[i + 1:i + 2 + gap] for i, w in enumerate(words))


def is_presence_question(text: str) -> bool:
    """"Who was in the room?", "who was here in the last 10 minutes?", "who came?": the answer is the people recorded, not one moment."""
    return bool(_PRESENCE.match(text or "")) and not _PRESENCE_ACTION.search(text or "")


def check_question(text: str | None) -> str:
    text = (text or "").strip()
    if not text or len(text) > 400:
        raise AskError("Ask a question of up to 400 characters.")
    return text


def describe_row(r: dict, offset: Callable[[int], int], now: int | None = None) -> str:
    same_day = _local(r["start_ms"], offset).date() == _local(r["end_ms"], offset).date()
    return (f"{r['person']} {r['text']} from {local_text(r['start_ms'], offset, now)} to "
            f"{local_text(r['end_ms'], offset, now, with_date=False if same_day else None)}")


def render(plan: AskPlan, rows: list[dict], lo: int | None, hi: int | None, offset: Callable[[int], int] | int = 0,
           seen: list[str] | None = None, now: int | None = None) -> str:
    """The answer in words; times in the asker's zone (`offset(ms)` -> minutes east of UTC, or a fixed number of minutes), short
    ("4:14:54 pm") for the local day of `now`."""
    if not callable(offset):
        offset = zone_offset(None, int(offset))
    who = plan.person or "anyone"
    what = " ".join(x for x in (plan.verb, plan.object) if x)
    if not rows:
        when = "" if lo is None and hi is None else (f" at {local_text(lo, offset, now)}" if plan.intent == "point" else
                                                      f" between {local_text(lo, offset, now)} and {local_text(hi, offset, now)}"
                                                      if lo and hi else "")
        who_seen = "" if seen is None else (f" People observed then: {', '.join(seen)}." if seen else " No one was observed then.")
        return (f"Not observed: no record of {who}{' ' + what if what else ' doing anything'}{when}. "
                f"This does not mean it did not happen.{who_seen}")
    if plan.intent == "last":
        r = rows[0]
        return f"{r['person']} last {r['text']} at {local_text(r['start_ms'], offset, now)} (until {local_text(r['end_ms'], offset, now, False)})."
    head = "At that moment: " if plan.intent == "point" else ""
    lines = [describe_row(r, offset, now) for r in rows[:20]]
    more = f" And {len(rows) - 20} more." if len(rows) > 20 else ""
    return head + "; ".join(lines) + "." + more


def spoken(answer: str) -> str:
    """The reply as spoken: at most the first three sentences' worth (the list stays on screen)."""
    parts = [p for p in answer.split("; ") if p]
    return answer if len(parts) <= 3 else "; ".join(parts[:3]) + f". And {len(parts) - 3} more on screen."


# ------------------------------------------------------------------ T305: asker v2 (free descriptions, event anchors, re-look)

# T312 (design B): "before / after X": the window of this many seconds before X starts / after it ends. T312 set 10 s (the median
# Charades action length, Charades_v1_train.csv: 49,809 action instances, median 9.0 s); pipeline audit v2 (1c54b0c, item 7) widened
# it to 20 s, still at most RELOOK_FRAMES keyframes (near_pick at ANCHOR_RELOOK_STRIDE_S)
ANCHOR_SPAN_S = 20.0
HIT_PAD_S = 3.0               # the re-look window around a matching row: its interval padded by this
SHORT_SPAN_S = 120.0          # a named time span up to this long is looked at directly (no text match needed)
MAX_ANCHOR_HITS = 50          # T305 (replaced in T307 by the fused list): the bm25 matches an anchor looked at
FUSE_HITS = 20                # T307: hits taken from each list (words, meaning, pictures) before the fusion
RELOOK_FRAMES = 8             # keyframes of a re-look at most (at least RELOOK_MIN when there are that many)
RELOOK_MIN = 4
RELOOK_MAX_TOKENS = 160       # concise direct answer (one to three sentences)
NOTES_MAX = 12                # memory rows quoted to the re-look
CROP_PAD = 0.15               # a resolved person's crop: the box grown by this share of its size on every side
ANCHOR_SOURCES = ("scene", "caption", "alert", "rule_check")
RELATIONS = ("before", "after", "during")
# T308: an anchor or a "when" moment is checked by looking (tickets/T308.md, design A; fixed, not tuned)
VERIFY_K = 48                 # T309 (was 6): distinct moments of the candidate net checked at most
VERIFY_MERGE_S = 3.0          # candidates closer than this (same session) are one moment
VERIFY_P = 0.5                # p(yes) at or above: the moment shows the event
VERIFY_RUN_GAP_S = 6.0        # passing moments at most this far apart are one run (avoids 2s-stride single-miss fragmentation)
VERIFY_Q1 = "Does this picture show {event}? Answer yes or no."
# T311 (tickets/T311.md item 2; fixed, not tuned; replaces T309's one keyframe per moment, VERIFY_FRAMES / VERIFY_POOL): every
# moment's span is checked on its keyframes at this stride, one picture per check, at most VERIFY_MAX_FRAMES per question in rank order
VERIFY_STRIDE_S = 2.0
VERIFY_MAX_FRAMES = 120
VERIFY_LONG_SIDE = 448        # a checked picture's long side at most this (the verifier's own LONG_SIDE: vllm_backend.LONG_SIDE)
# T312 (design A; fixed, not tuned): an anchor (before / after) and a "when" moment are checked on frame pairs: each checked item is the
# keyframe at the stride and the one PAIR_S after it (the nearest within PAIR_TOL_S of that; else the next keyframe, at most
# PAIR_NEXT_S later; the last keyframe of a stream: the one before it), both in one request. The cap stays VERIFY_MAX_FRAMES images
# (60 pairs). Object questions keep one picture per item (VERIFY_Q1).
VERIFY_Q2 = "Do these pictures show {event}? Answer yes or no."
PAIR_S = 1.0
PAIR_TOL_S = 0.5
PAIR_NEXT_S = 10.0
# T312 (design B): the re-look of a before / after window: its keyframes at this stride, picked nearest to the anchor first
# (shown in time order since 1c54b0c)
ANCHOR_RELOOK_STRIDE_S = 2.0
SPAN_ALL = 100_000            # keyframes a span read returns at most (all of them: the stride picks among them)
# T309: the wider candidate net (tickets/T309.md, design A; fixed, not tuned)
NET_FRAMES = 48               # the picture index's top keyframes for the event phrase (CLIP text -> frame)
NET_ROWS = 24                 # the fused text list's (words + meaning) top rows
UNCERTAIN = "The match is uncertain: none of the frames checked clearly showed it."


class AskPlan2(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: str                       # what | when | interval | point | last
    person: str | None = None         # a label (P1)
    who: str | None = None            # a free description ("the man in the red shirt")
    verb: str | None = None
    object: str | None = None
    anchor: str | None = None         # an event phrase ("the bus arrived")
    relation: str | None = None       # before | after | during (of the anchor)
    time: TimeSpec


ASK2_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["intent", "person", "who", "verb", "object", "anchor", "relation", "time"],
    "properties": {
        "intent": {"enum": ["what", "when", "interval", "point", "last"]},
        "person": {"type": ["string", "null"]}, "who": {"type": ["string", "null"], "maxLength": 120},
        "verb": {"type": ["string", "null"]}, "object": {"type": ["string", "null"]},
        "anchor": {"type": ["string", "null"], "maxLength": 120}, "relation": {"enum": [*RELATIONS, None]},
        "time": ASK_SCHEMA["properties"]["time"]}}
ASK2_SYSTEM = (
    "You turn a question about what happened on camera into JSON. intent: what = what was somebody doing, holding or wearing, present/"
    "state questions (\"Is the red shirt guy eating anything?\"), or general object/scene questions (\"Where is the water bottle?\", "
    "\"What is on the table?\"); when = when did somebody do X, when did X happen, or yes/no past action questions (\"Did the red shirt "
    "guy drink water?\", \"Did anyone open the door?\"); interval = what did a person do between or during times; point = who did what "
    "at one moment; last = when did somebody last do X. person: a label such as P1, P2 only if explicitly named, else null. who: the "
    "person as described in the question when there is no label (for example \"the man in the red shirt\"), else null; for objects, "
    "pets, or the room (not a specific person) keep person: null and who: null and never invent P1 or P2. verb and object: the action "
    "or thing asked about as base-form words (drink, water), null when not asked. anchor: an event the question refers to, in its own "
    "words (\"the bus arrived\", \"he sat down\"), with relation before, after or during, else both null. time: kind none (no time "
    "named), relative (amount and unit, e.g. last 10 minutes), day (amount = days ago: today 0, yesterday 1), clock (start and end as "
    "HH:MM, end null for one moment), absolute (ISO 8601 start and end). Do not compute dates. Answer with the JSON only.")
RELOOK_Q = ("Question: {question}\n"
            "The pictures are camera frames taken at: {times}.{crop}\n"
            "Notes written from the camera at the time (they may be incomplete):\n{notes}\n"
            "Answer the question directly from the pictures first (using the notes as supporting context), covering any person, object, "
            "or scene detail asked about, and say the time it happened if relevant. Do not assume an object or subject is a person label "
            "(P1, P2) unless it actually is one. If the pictures clearly show it, answer yes/no or describe it concisely; if not, say so.")
# T312 (design B): the re-look of a before / after question: the window right next to the anchor, its frames picked nearest to it
# first; 1c54b0c (item 3) shows them in time order (`near_pick`), so the prompt says so (it said "the nearest to the event first")
RELOOK_ANCHOR_Q = ("Question: {question}\n"
                   "The pictures are camera frames taken at: {times} (in time order).{crop}\n"
                   "Notes written from the camera at the time (they may be incomplete):\n{notes}\n"
                   "The event: {event}. Say what the person did right {relation} the event, in one or two sentences from the pictures "
                   "and the notes, and say the time it happened. If the pictures do not show it, say so.")


NOW_WORDS = re.compile(r"\b(?:right now|currently|at the moment|at this moment|just now|presently)\b|\bnow\s*[?.!]*$", re.IGNORECASE)
PAST_CUES = re.compile(r"\b(?:did|was|were|had|earlier|before|after|ago|last|yesterday|today|minute|minutes|mins|hour|hours|second|seconds)\b", re.IGNORECASE)
PRESENT_START = re.compile(r"^\s*(?:(?:what|who|where)\s+(?:is|are)\b|(?:is|are)\s+(?:the|a|an|someone|anyone|he|she|they|there|P\d+)\b)", re.IGNORECASE)


def is_present_now(text: str, spec: TimeSpec) -> bool:
    """True when the question asks about what is happening live right now (not a past span)."""
    return (spec.kind == "none" and parse_relative(text) is None and not PAST_CUES.search(text)
            and bool(NOW_WORDS.search(text) or PRESENT_START.match(text)))


_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_PAT = "|".join(_MONTHS)
_MD_RE = re.compile(rf"\b({_MONTH_PAT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.IGNORECASE)
_DM_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_PAT})(?:,?\s+(\d{{4}}))?\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def parse_calendar_time(text: str, now: int, tz_offset_min: int = 0) -> tuple[int, int] | None:
    """Deterministic parser for natural calendar dates and day parts in local time -> (lo_ms, hi_ms) or None."""
    if not text:
        return None
    low = text.lower()
    off = tz_offset_min * 60_000
    day0 = ((now + off) // 86_400_000) * 86_400_000 - off
    local_now = dt.datetime.fromtimestamp((now + off) / 1000.0, dt.UTC)

    def _local_day(y: int, m: int, d: int) -> tuple[int, int] | None:
        try:
            start = int(dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp() * 1000) - off
        except ValueError:
            return None
        return start, start + 86_400_000

    m = _ISO_DATE_RE.search(low)
    if m:
        return _local_day(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _MD_RE.search(low)
    if m:
        mo, dy, yr = _MONTHS[m.group(1)], int(m.group(2)), int(m.group(3)) if m.group(3) else local_now.year
        if not m.group(3) and (mo, dy) > (local_now.month, local_now.day):
            yr -= 1
        return _local_day(yr, mo, dy)
    m = _DM_RE.search(low)
    if m:
        dy, mo, yr = int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)) if m.group(3) else local_now.year
        if not m.group(3) and (mo, dy) > (local_now.month, local_now.day):
            yr -= 1
        return _local_day(yr, mo, dy)
    if re.search(r"\blast\s+night\b", low):
        return day0 - 6 * 3_600_000, day0 + 6 * 3_600_000
    if re.search(r"\bthis\s+morning\b", low):
        return day0 + 5 * 3_600_000, day0 + 12 * 3_600_000
    if re.search(r"\bthis\s+afternoon\b", low):
        return day0 + 12 * 3_600_000, day0 + 17 * 3_600_000
    if re.search(r"\bthis\s+evening\b", low):
        return day0 + 17 * 3_600_000, day0 + 21 * 3_600_000
    if re.search(r"\btonight\b", low):
        return day0 + 18 * 3_600_000, day0 + 24 * 3_600_000
    if re.search(r"\byesterday\b", low):
        return day0 - 86_400_000, day0
    if re.search(r"\b(?:today|earlier\s+today)\b", low):
        return day0, day0 + 86_400_000
    return None


CURRENT_PERSON_RE = re.compile(
    r"\b(?:(?:the\s+)?(?:person|man|woman|guy|someone)\s+(?:visible|shown|seen|here|present|standing|sitting)?\s*"
    r"(?:right\s+now|now|currently|on\s+camera|in\s+view|in\s+front\s+of\s+(?:the\s+)?camera)"
    r"|currently\s+visible\s+(?:person|man|woman|guy)"
    r"|this\s+person)\b",
    re.IGNORECASE,
)


def is_current_person_ref(text: str | None) -> bool:
    """True when the question refers deictically to the person currently visible on camera."""
    return bool(CURRENT_PERSON_RE.search(text or ""))


_CLOCK_TOK = r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?"
_CLOCK_RANGE_RE = re.compile(
    rf"\b(?:between|from)\s+{_CLOCK_TOK}\s+(?:and|to|-)\s+{_CLOCK_TOK}\b",
    re.IGNORECASE,
)


def _clock_to_ms(h: int, m: int, s: int, ampm: str | None, day0: int, now: int, explicit_day: bool = False) -> int | None:
    if ampm:
        ap = ampm.lower()
        if h < 1 or h > 12 or m > 59 or s > 59:
            return None
        h = (0 if h == 12 else h) if ap == "am" else (12 if h == 12 else h + 12)
    elif h > 23 or m > 59 or s > 59:
        return None
    t = day0 + (h * 3600 + m * 60 + s) * 1000
    return t if explicit_day else (t - 86_400_000 if t > now + 60_000 else t)


def parse_clock_range(text: str, now: int, tz_offset_min: int = 0, day0: int | None = None) -> tuple[int, int] | None:
    """Deterministic parser for explicit clock ranges ('between 13:59:51 and 14:00:03', 'from 2:10 to 2:15 pm')."""
    if not text:
        return None
    m = _CLOCK_RANGE_RE.search(text)
    if not m:
        return None
    explicit_day = day0 is not None
    if day0 is None:
        off = tz_offset_min * 60_000
        day0 = ((now + off) // 86_400_000) * 86_400_000 - off
    h1, h2 = int(m.group(1)), int(m.group(5))
    ap1, ap2 = m.group(4), m.group(8)
    if ap1 is None and ap2 is not None and 1 <= h1 <= 12:
        ap1 = ap2
    a = _clock_to_ms(h1, int(m.group(2)), int(m.group(3) or 0), ap1, day0, now, explicit_day=explicit_day)
    b = _clock_to_ms(h2, int(m.group(6)), int(m.group(7) or 0), ap2, day0, now, explicit_day=explicit_day)
    if a is None or b is None:
        return None
    if b <= a:
        b += 86_400_000
    return a, b


def resolve_time2(spec: TimeSpec, now: int, tz_offset_min: int = 0, text: str = "") -> tuple[int | None, int | None, str | None]:
    """T306 (asker v2 only; `resolve_time` and the T199 asker are unchanged): -> (lo_ms, hi_ms, why). A time the plan names but that
    cannot be used is no time, (None, None, why): the asker then searches the whole retention instead of failing. Unusable: a
    relative span without a positive finite amount or a known unit (T305 bench: 15 of 20 questions named no time and got
    `relative` with a null amount), a day without a whole non-negative amount, a clock or absolute time that does not parse, a
    non-finite amount, or an empty span. A span written in the question ("in the last 10 minutes", "in december 1") wins."""
    if text and parse_relative(text) is not None:
        lo, hi = resolve_time(spec, now, tz_offset_min, text)
        return lo, hi, None
    cal = parse_calendar_time(text, now, tz_offset_min) if text else None
    cal_day0 = cal[0] if cal is not None and (cal[1] - cal[0]) == 86_400_000 else None
    clk = parse_clock_range(text, now, tz_offset_min, day0=cal_day0) if text else None
    if clk is not None:
        return clk[0], clk[1], None
    if cal is not None:
        return cal[0], cal[1], None
    if spec.kind == "none":
        return None, None, None
    a = spec.amount
    if a is not None and not math.isfinite(a):
        return None, None, f"{spec.kind} time with a non-finite amount"
    if spec.kind == "relative" and (a is None or a <= 0 or spec.unit not in UNITS_S):
        return None, None, "relative time without a usable amount and unit"
    if spec.kind == "day" and (a is None or a < 0 or a != int(a)):
        return None, None, "day without a whole number of days"
    try:
        lo, hi = resolve_time(spec, now, tz_offset_min, "")
    except (AskError, ValueError, OverflowError):
        return None, None, f"{spec.kind} time that does not parse"
    if lo is None or (hi is not None and hi <= lo):
        return None, None, f"{spec.kind} time with an empty span"
    return lo, hi, None


def _label(s: str | None) -> str | None:
    m = re.fullmatch(r"\s*p\s*(\d+)\s*", s or "", re.IGNORECASE)
    return f"P{m.group(1)}" if m else None


LABEL_IN_TEXT = re.compile(r"\bP\s?(\d+)\b", re.IGNORECASE)
# T311 item 1: words that name no one in particular ("the person", "someone", "they"); a `who` made only of these (and stop words)
# describes no one
_PERSON_WORDS = ("person persons people someone somebody anyone anybody everyone everybody one ones man men woman women guy lady boy "
                 "girl child kid individual human subject he she they them him her his hers their theirs")
PERSON_WORDS = frozenset(_PERSON_WORDS.split())


def label_in_text(text: str | None) -> str | None:
    """T311 item 1: the person label the question names ("P3", "p 3"), else None. A label the planner gives without the question
    naming it is not used (M195: "P1" for all 10 before / after questions; the stitched stream's people were P23, P29, ...)."""
    m = LABEL_IN_TEXT.search(text or "")
    return f"P{m.group(1)}" if m else None


def description_of(who: str | None, text: str) -> str | None:
    """T311 item 1: the plan's `who` when the question describes someone (a colour, clothing, a carried item: a word that is neither
    a stop word nor a word for a person, and that the question itself has), else None ("the person", "someone", "they")."""
    if not who or not who.strip():
        return None
    asked = {stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower())}
    words = [w for w in re.findall(r"[a-z0-9]+", who.lower()) if w not in STOPWORDS and w not in PERSON_WORDS]
    return who.strip() if any(stem(w) in asked for w in words) else None


FILLER_VERBS = frozenset({"do", "does", "did", "doing", "done", "happen", "happens", "happened", "happening"})
NOT_OBJECTS = frozenset({"somewhere", "something"})


def clean_verb(verb: str | None) -> str | None:
    """T311 item 5: no verb for a filler ("doing": M194 / M195 planned "What was the person doing ...?" with verb "doing")."""
    v = re.sub(r"[\s?.!,;:]+$", "", verb or "").strip()
    return None if not v or v.lower() in FILLER_VERBS else v


def clean_object(obj: str | None) -> str | None:
    """T311 item 4: the object without trailing punctuation and the words "somewhere" / "something"; None when only prepositions or
    stop words are left (M195: "on?", "with", "a sandwich somewhere" -> None, None, "a sandwich")."""
    words = [w for w in re.sub(r"[\s?.!,;:]+$", "", obj or "").split() if w.lower().strip("?.!,;:") not in NOT_OBJECTS]
    o = re.sub(r"[\s?.!,;:]+$", "", " ".join(words)).strip()
    if not o or all(w.lower() in STOPWORDS | PREPOSITIONS | ARTICLES for w in re.findall(r"[A-Za-z0-9']+", o)):
        return None
    return o


def check_jpeg(jpeg: bytes, box=None, long_side: int = VERIFY_LONG_SIDE) -> bytes:
    """T311 item 2 / T350: a checked picture: the person's part of a keyframe when `box` is given (as `crop_jpeg`) with its long
    side at most `long_side`, in one JPEG encode (quality 90, as the crops); a whole frame is returned unchanged so
    `vllm_backend.decode_frames` does the single resize (448x252, 114 tokens; re-encoding cuts bytes 99.6 -> 43.8 KB only for a
    remote verifier)."""
    if box is None:
        return jpeg
    import io

    from PIL import Image

    from secondlook.watch.vllm_backend import fit_long_side

    with Image.open(io.BytesIO(jpeg)) as im:
        w, h = im.size
        x1, y1, x2, y2 = crop_box(box, w, h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return jpeg
        out = fit_long_side(im.convert("RGB").crop((x1, y1, x2, y2)), long_side)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def stride_pick(frames: list, stride_s: float = VERIFY_STRIDE_S) -> list:
    """T311 item 2: keyframes (time order, `.t_ms`) at a stride: the first, then each next one at least `stride_s` after the last
    one taken."""
    out: list = []
    for k in frames:
        if not out or k.t_ms - out[-1].t_ms >= stride_s * 1000.0:
            out.append(k)
    return out


def pair_of(k, frames: list):
    """T312 (design A): the keyframe checked together with `k` (of `frames`: one session, time order, `.t_ms`): the one nearest to
    k + PAIR_S within PAIR_TOL_S; else the next one after k, at most PAIR_NEXT_S later; else (k ends the stream) the one before k,
    at most PAIR_NEXT_S earlier. -> the partner (the earlier one first in the pair is the caller's), or None (k stands alone)."""
    want = k.t_ms + PAIR_S * 1000.0
    near = [f for f in frames if abs(f.t_ms - want) <= PAIR_TOL_S * 1000.0 and f.t_ms > k.t_ms]
    if near:
        return min(near, key=lambda f: (abs(f.t_ms - want), f.t_ms))
    after = [f for f in frames if k.t_ms < f.t_ms <= k.t_ms + PAIR_NEXT_S * 1000.0]
    if after:
        return min(after, key=lambda f: f.t_ms)
    before = [f for f in frames if k.t_ms - PAIR_NEXT_S * 1000.0 <= f.t_ms < k.t_ms]
    return max(before, key=lambda f: f.t_ms) if before else None


def near_pick(frames: list, at_ms: float, n: int, stride_s: float = ANCHOR_RELOOK_STRIDE_S) -> list:
    """T312 (design B): at most `n` keyframes (`.t_ms`) at a stride of `stride_s`, selected nearest to `at_ms` first,
    then sorted in ascending chronological order so the VLM never sees a reversed video."""
    out: list = []
    for k in sorted(frames, key=lambda f: (abs(f.t_ms - at_ms), f.t_ms)):
        if len(out) == n:
            break
        if not out or abs(k.t_ms - out[-1].t_ms) >= stride_s * 1000.0:
            out.append(k)
    return sorted(out, key=lambda f: f.t_ms)


def crop_box(box, w: int, h: int, pad: float = CROP_PAD) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(w, int(x2 + dx + 0.5)), min(h, int(y2 + dy + 0.5))


def crop_jpeg(jpeg: bytes, box) -> bytes:
    """The person's part of a keyframe (box padded by CROP_PAD); the frame itself when the box is empty."""
    import io

    from PIL import Image
    with Image.open(io.BytesIO(jpeg)) as im:
        x1, y1, x2, y2 = crop_box(box, *im.size)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return jpeg
        buf = io.BytesIO()
        im.convert("RGB").crop((x1, y1, x2, y2)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def found_of(c: dict | None) -> dict | None:
    """T307: a fused candidate as an answer records it: kind, source, the lists that found it, its interval (no text)."""
    if c is None:
        return None
    return {"kind": c.get("kind", "row"), "source": c.get("source"), "lists": c.get("lists"), "start_ms": c.get("start_ms"),
            "end_ms": c.get("end_ms")}


def moments_of(hits: list[dict], k: int = VERIFY_K, merge_s: float = VERIFY_MERGE_S) -> list[dict]:
    """T308: the first `k` distinct moments of a fused list (best first). A candidate less than `merge_s` from a moment of its session
    (the gap between the intervals; 0 when they overlap) joins it; the moment is its best-ranked candidate ("hit"), its span grows to
    hold every member. -> [{"hit", "rank" (0 = best), "session", "lo", "hi", "members"}]."""
    gap_ms = merge_s * 1000.0
    out: list[dict] = []
    for h in hits:
        s, e = int(h["start_ms"]), int(h["end_ms"])
        m = next((m for m in out if m["session"] == h["session"] and max(s - m["hi"], m["lo"] - e, 0) < gap_ms), None)
        if m is not None:
            m["lo"], m["hi"], m["members"] = min(m["lo"], s), max(m["hi"], e), m["members"] + 1
            continue
        if len(out) == k:
            break
        out.append({"hit": h, "rank": len(out), "session": h["session"], "lo": s, "hi": e, "members": 1})
    for m in out:      # T309: the keyframe a moment is checked on: the best picture hit among its members (by rank), if any
        m["frame_ms"] = next((int(h["frame_ms"]) for h in hits if h.get("frame_ms") is not None and h["session"] == m["session"]
                              and m["lo"] <= int(h["frame_ms"]) <= m["hi"]), None)
    return out


def passing_runs(ms: list[dict], p_of, gap_s: float = VERIFY_RUN_GAP_S) -> list[list[dict]]:
    """T310 (design B): the contiguous runs of passing moments (p_of(moment) >= VERIFY_P): per session, by start (then rank), a moment
    joins the run before it when the gap between them (its "lo" minus the run's latest "hi"; overlap is 0) is at most `gap_s`.
    Moments that failed or were not checked are not part of any run. -> runs, each in time order, the runs by start."""
    ok = sorted((m for m in ms if p_of(m) is not None and p_of(m) >= VERIFY_P), key=lambda m: (m["session"], m["lo"], m["rank"]))
    runs: list[list[dict]] = []
    for m in ok:
        last = runs[-1] if runs else None
        if last is not None and last[0]["session"] == m["session"] and m["lo"] - max(x["hi"] for x in last) <= gap_s * 1000.0:
            last.append(m)
        else:
            runs.append([m])
    return sorted(runs, key=lambda r: (r[0]["lo"], r[0]["rank"]))


def strongest_run(ms: list[dict], p_of, latest: bool = False) -> tuple[dict | None, list[dict]]:
    """T310 (design B, fixed, not tuned): the strongest passing run and its strongest moment. Pipeline audit v2 (1c54b0c, item 6): runs
    are ranked by their peak p(yes) rounded to 2 decimals, then the longer run, then the best retrieval rank, then the earliest; a run
    ending >= 1 h after it and within 0.03 of its p(yes) replaces it (def004a / 636dbf2 cross-day recency tie-break). The strongest
    moment of a run: the highest p(yes) (ties: the earliest, then the best rank). `latest` (a "last" question): the passing run with
    the latest end, and its strongest moment. (None, []) when no moment passes (the answer is then marked uncertain)."""
    runs = passing_runs(ms, p_of)
    if not runs:
        return None, []

    def best(ms_: list[dict]) -> dict:
        return min(ms_, key=lambda m: (-float(p_of(m)), m["lo"], m["rank"]))
    if latest:
        run = max(runs, key=lambda r: (max(m["hi"] for m in r), r[0]["lo"]))
        return best(run), run
    # Rank passing runs by rounded peak p(yes), then multi-frame support len(run), then best retrieval rank.
    def run_key(r: list[dict]) -> tuple:
        rb = best(r)
        return (-round(float(p_of(rb)), 2), -len(r), min(m["rank"] for m in r), rb["lo"])
    top_run = min(runs, key=run_key)
    top = best(top_run)
    orig_p = float(p_of(top))
    orig_end = max(m["hi"] for m in top_run)
    # Cross-session / cross-day recency tie-break: when a much newer passing run (>= 1 h later) is within 0.03 of orig_p, prefer the latest such run.
    newer = [
        (max(m["hi"] for m in r), float(p_of(best(r))), best(r), r)
        for r in runs
        if r is not top_run and max(m["hi"] for m in r) - orig_end >= 3_600_000 and float(p_of(best(r))) >= orig_p - 0.03
    ]
    if newer:
        _, _, top, top_run = max(newer, key=lambda x: (x[0], x[1]))
    return top, top_run


RELATION_LEAD = re.compile(r"^\s*(?:before|after|during|while|when)\s+", re.IGNORECASE)


def anchor_from_text(text: str) -> str | None:
    """T309: the event after "before" / "after" in a question ("What was the person doing before they started fixing their hair?" ->
    "they started fixing their hair"); None when the question has none."""
    m = re.search(r"\b(?:before|after)\s+(.+?)[\s?.!]*$", text or "", re.IGNORECASE)
    if not m or not m.group(1).strip():
        return None
    ev = m.group(1).strip()      # a time is not an event ("before 5 pm", "after lunch time yesterday")
    if re.search(r"\d|\b(?:am|pm|noon|midnight|today|yesterday|tonight|morning|afternoon|evening|night|o'clock)\b", ev, re.IGNORECASE):
        return None
    return ev


_ANCHOR_STOP = {"the", "a", "an", "this", "that", "person", "someone", "somebody", "they", "he", "she", "his", "her", "their", "them",
                "was", "were", "is", "did", "do", "does", "started", "finished", "began", "stopped", "of", "to", "in", "on", "at"}


def _content_words(s: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", (s or "").lower()) if w not in _ANCHOR_STOP}


def anchor_in_question(text: str, anchor: str) -> bool:
    """An anchor stands where the question names an event: after "before / after / during / while / when / since / until" (the words
    of the anchor, stems of 5 letters, at least half of them there). The planner put the asked action itself there ("did this person
    scratch their head before 8pm": anchor "this person scratched their head"): that is no anchor."""
    want = _content_words(anchor)
    if not want:
        return False
    for m in re.finditer(r"\b(?:before|after|during|while|when|since|until)\b", text or "", re.IGNORECASE):
        if len(want & _content_words(text[m.end():])) * 2 >= len(want):
            return True
    return False


def verb_of_phrase(phrase: str) -> str | None:
    """The first content word of an event phrase as a verb ("this person scratched their head" -> "scratched")."""
    for w in re.findall(r"[A-Za-z]+", phrase or ""):
        if w.lower() not in _ANCHOR_STOP:
            return w.lower()
    return None


def object_of_phrase(phrase: str) -> str | None:
    """The last content word of an event phrase ("this person scratched their head" -> "head"); None when it is the verb."""
    ws = [w.lower() for w in re.findall(r"[A-Za-z]+", phrase or "") if w.lower() not in _ANCHOR_STOP]
    return ws[-1] if len(ws) > 1 else None


def event_text(phrase: str) -> str:
    """T308: the event as the yes / no question says it: "they started fixing their hair" -> "someone fixing their hair", "holding book"
    -> "someone holding book"; any other phrase as it is ("the bus arrived"). T309: a leading relation word goes ("after they finished
    putting a box somewhere" -> "someone putting a box somewhere"; M194's anchors kept it and the question read "show after ...")."""
    # T311 item 3: a present-tense action: a leading subject pronoun and "started / finished / began / stopped / was / were" go
    # ("they were putting a box somewhere", "the person was on the phone" -> "someone putting a box somewhere", "someone on the phone")
    src = RELATION_LEAD.sub("", phrase.strip())
    p = re.sub(r"^\s*(?:(?:they|he|she|the person|a person|someone|somebody)\s+)?(?:(?:started|finished|began|stopped|was|were)\s+)+",
               "", src, flags=re.IGNORECASE)
    stripped = p != src
    p = re.sub(r"^\s*(?:they|he|she|the person|a person|someone|somebody)\s+(?=\w+ing\b)", "", p, flags=re.IGNORECASE)
    return f"someone {p}" if re.match(r"\w+ing\b", p) or (stripped and p) else p


def inner_pick(items: list, n: int) -> list:
    """`n` items at the inner fractions 1/(n+1) .. n/(n+1) of `items` (a 2-frame look at a long interval skips its edges), in order."""
    if len(items) <= n:
        return list(items)
    return [items[round((i + 1) * (len(items) - 1) / (n + 1))] for i in range(n)]


def first_sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return " ".join(p for p in parts[:n] if p)


class PastAsker(Asker):
    """T305: asker v2. The plan adds `who` (a free description: matched against the appearance rows to labels), `anchor` with
    `relation` (the earliest well-matching scene or caption row gives its time) and the intents what / when. Retrieval is SQLite FTS5
    over every row's text (`MemoryStore.search`) and the exact time queries, across every session within retention. Then a re-look:
    up to RELOOK_FRAMES keyframes of the resolved window (crops of the resolved person when their box is known) with the question and
    the rows go to `relook(frames, prompt, span_s) -> text | None` (the resident proposer); a text-only answer when there is no frame
    or the re-look gave nothing. The answer ends with the times and the labels used, written by code. Plans with no who and no anchor
    of the T199 intents are answered as before (`Asker.answer`). T307: the anchor and the moment of a "when" / "what" question come
    from one fused list (`candidates`: FTS5 words, meaning over the rows, CLIP pictures over the keyframes; RRF k = 60)."""

    def __init__(self, memory: MemoryStore, model_json: Callable[[str, str, dict], str], keyframes=None,
                 relook: Callable[[list[bytes], str, float], str | None] | None = None, clock: Callable[[], float] = time.time,
                 keep_days: float = 30.0, frames: int = RELOOK_FRAMES, clip=None,
                 verify: Callable[[list[dict]], list[float | None]] | None = None) -> None:
        super().__init__(memory, model_json, clock)
        self.keyframes, self.relook, self.keep_days, self.frames = keyframes, relook, keep_days, frames
        self.clip = clip      # T307: recall.ClipEmbedder (picture search over the keyframes) or None
        # T308: verify(items) -> p(yes) per item (None: no answer), one batched call; item = {"frames": [jpeg], "t_ms": [ms], "session",
        # "question", "event"}. None: the T307 rule (the best fused candidate).
        self.verify = verify
        # opt-in names (face.py FaceMemory.named_in): text -> [{"name", "person_ids": ["P2@<session>", ...]}]; None = no names
        self.named: Callable[[str], list[dict]] | None = None
        self.counts = {"asked": 0, "v1": 0, "relook": 0, "text_only": 0, "no_frames": 0, "relook_failed": 0, "time_ignored": 0,
                       "search_failed": 0, "verified": 0, "verify_passed": 0, "verify_uncertain": 0, "verify_no_frames": 0,
                       "verify_failed": 0}

    def plan2(self, text: str) -> AskPlan2:
        try:
            plan = AskPlan2.model_validate(json.loads(self.model_json(ASK2_SYSTEM, text, ASK2_SCHEMA)))
        except (ValueError, ValidationError, TypeError) as e:
            raise AskError("I could not understand that question.") from e
        if plan.intent not in ("what", "when", "interval", "point", "last") or (plan.relation and plan.relation not in RELATIONS):
            raise AskError("I could not understand that question.")
        if plan.time.kind == "relative" and plan.time.amount is None:      # T350 (F23 C1a): normalise no-time relative/null to none
            plan.time = TimeSpec(kind="none")
        # T311 item 1: a label only when the question names one (the planner's own label is dropped: M195 gave "P1" to all ten
        # "What was the person doing ...?" questions); `who` only when the question describes someone
        plan.person = label_in_text(text)
        for f in ("who", "anchor", "verb", "object"):
            v = getattr(plan, f)
            setattr(plan, f, v.strip() if isinstance(v, str) and v.strip() else None)
        plan.who = None if plan.person else description_of(plan.who, text)
        plan.verb, plan.object = clean_verb(plan.verb), clean_object(plan.object)      # T311 items 4 and 5
        # T309 (M194: the planner kept "after ..." in 9 anchors, dropped one anchor whose relation it gave, and planned all five
        # "When was someone ...?" questions as "what", so the "when" verify never ran): the event without its relation word, the
        # question's own "before / after X" when the plan names the relation only, and "when" for a "what" plan of a "When ...?"
        if plan.anchor:
            plan.anchor = RELATION_LEAD.sub("", plan.anchor).strip() or None
        if plan.anchor and not anchor_in_question(text, plan.anchor):
            # 4 Dec 2026: "did this person scratch their head before 8pm" was planned with the asked action as the anchor (searched
            # for what happened before a head scratch: "Not observed"). An anchor is an event the question puts after before / after
            # / during / while / when; the action asked about is the verb and object, the time is the time.
            if not plan.verb:
                plan.verb, plan.object = clean_verb(plan.verb or verb_of_phrase(plan.anchor)), plan.object or object_of_phrase(plan.anchor)
            plan.anchor, plan.relation = None, None
        if not plan.anchor and plan.relation in ("before", "after"):
            plan.anchor = anchor_from_text(text)
        elif not plan.anchor and plan.relation is None:
            cand = anchor_from_text(text)
            if cand and len(cand.split()) >= 2 and parse_relative(cand) is None and parse_calendar_time(cand, now_ms(self.clock)) is None:
                m_rel = re.search(r"\b(before|after)\b", text or "", re.IGNORECASE)
                if m_rel:
                    plan.relation = m_rel.group(1).lower()
                    plan.anchor = cand
        if plan.intent == "what" and not plan.anchor and re.match(r"\s*when\b", text, re.IGNORECASE):
            plan.intent = "when"
        if plan.anchor and not plan.relation:
            plan.relation = "during"
        return plan

    # ------------------------------------------------------------ retrieval
    def _current_people(self, now: int, session: str | None) -> list[dict]:
        """Resolve deictic references ("the person visible now") to the label(s) currently in view (last 15 s)."""
        lo_now = now - 15_000
        labels: list[str] = []
        if self.keyframes is not None:
            kfs = self.keyframes.window(lo_now, now, session, 16)
            for k in reversed(kfs):
                labs = sorted({t.get("label") for t in k.tracks if t.get("label") and _label(t.get("label"))},
                              key=lambda n: (len(n), n))
                if labs:
                    labels = labs
                    break
        if not labels:
            res = self.memory.query(mode="overlap", lo=lo_now, hi=now, limit=50, session=session)
            rows = [r for r in res["rows"] if r.get("person") and _label(r.get("person"))]
            if rows:
                latest_end = max(r["end_ms"] for r in rows)
                labels = sorted({r["person"] for r in rows if r["end_ms"] >= latest_end - 6_000},
                                key=lambda n: (len(n), n))
        return [{"person": lab, "person_id": None} for lab in labels]

    def resolve_who(self, plan: AskPlan2, lo: int, hi: int, session: str | None, *, text: str = "", now: int | None = None) -> list[dict]:
        """-> [{"person", "person_id"}]: the label asked about, the currently visible person(s) for deictic references,
        or the people whose appearance rows match the description best (then the labels named in matching scene rows). A name the
        operator gave a person ("Mom") comes first: every session label that person had."""
        named = self._named_people(text)
        if named:
            return named
        if plan.person:
            return [{"person": plan.person, "person_id": None}]
        if is_current_person_ref(text):
            return self._current_people(now if now is not None else now_ms(self.clock), session)
        if not plan.who:
            return []
        out: list[dict] = []
        hits = self.memory.search(plan.who, sources=("appearance",), lo=lo, hi=hi, session=session, limit=WHO_SEARCH_LIMIT)
        t_now = now if now is not None else now_ms(self.clock)
        # an appearance row covers APPEARANCE_SPAN_S after its caption (it is not "last seen"); a person in view gets a new one at
        # least every APPEARANCE_REFRESH_S, so the caption's own time says who is on camera now
        now_in = [h for h in hits if (h.get("start_ms") or 0) >= t_now - WHO_NOW_MS]
        recent = [h for h in hits if (h.get("start_ms") or 0) >= t_now - WHO_RECENT_MS]
        pool = now_in or recent or hits      # a description asked live means the person on camera, not a look-alike from an old session
        pairs = phrase_pairs(plan.who)
        pool = sorted(pool, key=lambda h: -sum(pair_in(a, b, h.get("text") or "") for a, b in pairs))      # "dark ... shirt" first
        for h in pool:
            if h["person_id"] not in [o["person_id"] for o in out]:
                out.append({"person": h["person"], "person_id": h["person_id"]})
        if not out:
            for h in self.memory.search(plan.who, sources=("scene",), lo=lo, hi=hi, session=session, limit=5):
                for lab in re.findall(r"\bP\d+\b", h["text"]):
                    pid = canonical_id(h["session"], lab)
                    if pid not in [o["person_id"] for o in out]:
                        out.append({"person": lab, "person_id": pid})
        return out[:2]

    def _named_people(self, text: str) -> list[dict]:
        named = getattr(self, "named", None)      # an asker built without __init__ (tests) has no names
        if named is None or not text:
            return []
        try:
            hits = named(text)
        except Exception:  # noqa: BLE001 - a name lookup failure leaves the question as it was
            return []
        return [{"person": pid.split("@", 1)[0], "person_id": pid} for h in hits for pid in h.get("person_ids") or []]

    def resolve_anchor(self, phrase: str, lo: int, hi: int, session: str | None) -> dict | None:
        """T307: the best candidate of the fused list (`candidates`) for `phrase`, or None when no list found anything. (T305 took the
        earliest FTS match with the most query words; the fused list replaces that rule.)"""
        hits = self.candidates(phrase, ANCHOR_SOURCES, lo, hi, session)
        return hits[0] if hits else None

    def _search_lists(self, phrase: str, sources: tuple, lo: int, hi: int, session: str | None, person: str | None = None,
                      text_limit: int = NET_ROWS, pic_limit: int = NET_FRAMES) -> dict[str, list[dict]]:
        """T350 (F21 C3a): run FTS5, meaning and CLIP picture searches once per phrase at the larger limits."""
        lists = self._text_lists(phrase, sources, lo, hi, session, person, max(text_limit, FUSE_HITS))
        lists["pictures"] = self._picture_hits(phrase, lo, hi, session, max(pic_limit, FUSE_HITS), person=person)
        return lists

    def candidates(self, phrase: str, sources: tuple, lo: int, hi: int, session: str | None, person: str | None = None,
                   limit: int = FUSE_HITS, *, lists: dict[str, list[dict]] | None = None) -> list[dict]:
        """T307: the moments that may answer `phrase`, best first: FTS5 hits (words), meaning hits (the text embedder over the rows)
        and picture hits (CLIP: the phrase as `recall.CLIP_PROMPT` against the keyframes of [lo, hi]), `limit` of each, merged by
        reciprocal-rank fusion (recall.rrf, k = 60, no weights). Candidates are moments: a row found by words and by meaning is one
        candidate (same rid); a keyframe inside the interval of a row of the other two lists counts for that row (the same moment;
        the best-ranked such row); a keyframe outside every such row is its own candidate (a moment no row describes; the meaning
        list has no threshold, so without this a picture could never add to a row). `person` narrows the row lists. Each:
        the row's fields ("kind": "row") or {"kind": "frame", "source": "frame", "start_ms" = "end_ms" = the frame's time, "text": ""},
        plus "rrf" and "lists" (which lists found it). A list that fails is left out (counted), never the question."""
        if lists is None:
            lists = self._text_lists(phrase, sources, lo, hi, session, person, limit)
            lists["pictures"] = self._picture_hits(phrase, lo, hi, session, limit, person=person)
        else:
            lists = {k: v[:limit] for k, v in lists.items()}
        return self._fuse(lists)

    def _text_lists(self, phrase: str, sources: tuple, lo: int, hi: int, session: str | None, person: str | None,
                    limit: int) -> dict[str, list[dict]]:
        """T307: the word (FTS5) and meaning lists, `limit` hits each; a list that fails is left out (counted)."""
        lists: dict[str, list[dict]] = {}
        try:
            lists["fts"] = self.memory.search(phrase, sources=sources, lo=lo, hi=hi, session=session, person=person, limit=limit)
        except Exception as e:  # noqa: BLE001
            self.counts["search_failed"] += 1
            log.warning("memory: text search failed (%s)", type(e).__name__)
        try:
            lists["meaning"] = self.memory.search_meaning(phrase, sources=sources, lo=lo, hi=hi, session=session, person=person,
                                                          limit=limit)
        except Exception as e:  # noqa: BLE001
            self.counts["search_failed"] += 1
            log.warning("memory: meaning search failed (%s)", type(e).__name__)
        return lists

    def net(self, phrase: str, sources: tuple, lo: int, hi: int, session: str | None, person: str | None = None,
            *, lists: dict[str, list[dict]] | None = None) -> list[dict]:
        """T309 (design A): the wider candidate net the verify step looks at. The fused text list (words and meaning, NET_ROWS hits
        each, RRF) cut to its top NET_ROWS rows, plus the picture index's top NET_FRAMES keyframes for the phrase; the two ranked
        lists are fused by RRF the way `candidates` fuses its three (a keyframe inside a row's interval counts for that row and becomes
        the frame the row's moment is checked on, "frame_ms"; a keyframe outside every row is its own candidate). `moments_of` merges
        the result into at most VERIFY_K moments. Same candidate fields as `candidates`, plus "frame_ms" (None: no picture hit)."""
        if lists is None:
            lists = self._search_lists(phrase, sources, lo, hi, session, person, NET_ROWS, NET_FRAMES)
        text_lists = {k: lists[k][:NET_ROWS] for k in ("fts", "meaning") if k in lists}
        text = self._fuse(text_lists)[:NET_ROWS]
        pics = lists.get("pictures", [])[:NET_FRAMES]
        items: dict = {("row", c["rid"]): {**c, "lists": list(c["lists"]), "frame_ms": None} for c in text}
        pic_ids = []
        for h in pics:
            key = self._moment(h, items)
            if key not in items:
                items[key] = {"kind": "frame", "source": "frame", "session": h["session"], "person": None, "person_id": None,
                              "start_ms": int(h["t_ms"]), "end_ms": int(h["t_ms"]), "text": "", "score": h["score"], "lists": []}
            c = items[key]
            if "pictures" not in c["lists"]:
                c["lists"].append("pictures")
            if c.get("frame_ms") is None:      # the best picture hit inside the candidate (the list is best first)
                c["frame_ms"] = int(h["t_ms"])
            pic_ids.append(key)
        ranked = recall.rrf([[("row", c["rid"]) for c in text], pic_ids])
        out = [{**items[key], "rrf": round(s, 6)} for key, s in ranked]
        if lists.get("fts"):      # T350 (F23 C5): keep the rank-1 exact word hit ahead
            top_rid = lists["fts"][0]["rid"]
            out.sort(key=lambda c: 0 if c.get("kind") == "row" and c.get("rid") == top_rid else 1)
        return out

    def _fuse(self, lists: dict[str, list[dict]]) -> list[dict]:
        """T307: `candidates`' reciprocal-rank fusion of its lists ("pictures" hits are keyframes; the others rows)."""
        items: dict = {}
        ranked = []
        for name, hits in lists.items():
            ids = []
            for h in hits:
                key = ("row", h["rid"]) if name != "pictures" else self._moment(h, items)
                if key not in items:
                    items[key] = ({**h, "kind": "row"} if name != "pictures" else
                                  {"kind": "frame", "source": "frame", "session": h["session"], "person": None, "person_id": None,
                                   "start_ms": int(h["t_ms"]), "end_ms": int(h["t_ms"]), "text": "", "score": h["score"]})
                    items[key]["lists"] = []
                if name not in items[key]["lists"]:
                    items[key]["lists"].append(name)
                ids.append(key)
            ranked.append(ids)
        out = [{**items[key], "rrf": round(s, 6)} for key, s in recall.rrf(ranked)]
        if lists.get("fts"):      # T350 (F23 C5): keep the rank-1 exact word hit ahead
            top_rid = lists["fts"][0]["rid"]
            out.sort(key=lambda c: 0 if c.get("kind") == "row" and c.get("rid") == top_rid else 1)
        return out

    @staticmethod
    def _moment(frame: dict, items: dict) -> tuple:
        """The candidate a keyframe hit counts for: the first row (in list order: the word hits, then the meaning-only hits) of its
        session whose interval holds the frame's time, else the frame itself."""
        for key, c in items.items():
            if key[0] == "row" and c["session"] == frame["session"] and c["start_ms"] <= frame["t_ms"] <= c["end_ms"]:
                return key
        return ("frame", frame["session"], frame["t_ms"])

    def _picture_hits(self, phrase: str, lo: int, hi: int, session: str | None, limit: int,
                      person: str | None = None) -> list[dict]:
        """T307: [{"session", "t_ms", "score"}] of the keyframes nearest to the phrase by CLIP; [] when there is no CLIP or keyframe
        store, the model is still loading (the question does not wait for it), or the search fails (counted). When `person` is a
        specific label (e.g. "P3"), filters to keyframes where that person is present in tracks."""
        if self.clip is None or self.keyframes is None or not hasattr(self.keyframes, "nearest") or not getattr(self.clip, "ready", True):
            return []
        try:
            q = self.clip.embed_texts([recall.CLIP_PROMPT.format(phrase.strip())])[0]
            target = _label(person.split("@", 1)[0]) if person else None
            raw_limit = min(limit * 4, 200) if target else limit
            hits = self.keyframes.nearest(q, lo, hi, session, raw_limit)
            if not target:
                return hits
            filtered: list[dict] = []
            for h in hits:
                kfs = self.keyframes.window(int(h["t_ms"]) - 1, int(h["t_ms"]) + 1, h.get("session"), 1)
                if kfs and any(t.get("label") == target for t in kfs[0].tracks):
                    filtered.append(h)
                    if len(filtered) >= limit:
                        break
            return filtered
        except Exception as e:  # noqa: BLE001
            self.counts["search_failed"] += 1
            log.warning("memory: picture search failed (%s)", type(e).__name__)
            return []

    # ------------------------------------------------------------ T308: the candidates checked by looking
    def moment_frames(self, m: dict, target: str | None, limit: int = VERIFY_MAX_FRAMES) -> list[tuple[int, bytes]]:
        """[(t_ms, jpeg)] of a moment, at most `limit`. T311 item 2 (was T309's one keyframe: the picture hit's, else the middle of
        the best candidate's interval): the keyframes inside the moment's whole span [lo, hi] at a stride of VERIFY_STRIDE_S
        (`stride_pick`); the middle keyframe of the span +-1 s when it holds none. Cut to the person when known (the best
        candidate's own label, else `target`) and at most VERIFY_LONG_SIDE on the long side (`check_jpeg`)."""
        if self.keyframes is None or limit <= 0:
            return []
        h = m["hit"]
        lo, hi = int(m["lo"]), int(m["hi"])
        kfs = stride_pick(self.keyframes.window(lo, hi, m["session"], SPAN_ALL))[:limit]
        if not kfs:
            kfs = self.keyframes.window(lo - 1000, hi + 1000, m["session"], 1)
        label = h.get("person") if h.get("source") != "scene" and _label(h.get("person")) else target
        out = []
        for k in kfs:
            if target and k.tracks and not any(t.get("label") == target for t in k.tracks):
                continue
            box = next((t["box"] for t in k.tracks if label and t.get("label") == label and t.get("box")), None)
            out.append((k.t_ms, check_jpeg(k.jpeg, box)))
        return out

    def moment_pairs(self, m: dict, target: str | None, limit: int = VERIFY_MAX_FRAMES) -> list[list[tuple[int, bytes]]]:
        """T312 (design A): the items of a moment checked on frame pairs, at most `limit` images: each keyframe `moment_frames` takes
        (the span at VERIFY_STRIDE_S, else the middle keyframe +-1 s) with its partner (`pair_of`, from the keyframes up to
        PAIR_NEXT_S around the span), the earlier first; a keyframe without a partner is an item of one picture. The same crop and
        size rule as `moment_frames`. -> [[(t_ms, jpeg), ...]]."""
        if self.keyframes is None or limit <= 0:
            return []
        h = m["hit"]
        lo, hi = int(m["lo"]), int(m["hi"])
        reach = int(PAIR_NEXT_S * 1000)
        around = self.keyframes.window(lo - reach, hi + reach, m["session"], SPAN_ALL)
        starts = stride_pick([k for k in around if lo <= k.t_ms <= hi])
        if not starts:
            starts = self.keyframes.window(lo - 1000, hi + 1000, m["session"], 1)
        label = h.get("person") if h.get("source") != "scene" and _label(h.get("person")) else target

        def pic(k) -> tuple[int, bytes]:
            box = next((t["box"] for t in k.tracks if label and t.get("label") == label and t.get("box")), None)
            return k.t_ms, check_jpeg(k.jpeg, box)
        out: list[list[tuple[int, bytes]]] = []
        used = 0
        for k in starts:
            if target and k.tracks and not any(t.get("label") == target for t in k.tracks):
                continue
            p = pair_of(k, around)      # one session: the window is read for the moment's session
            if p is not None and target and p.tracks and not any(t.get("label") == target for t in p.tracks):
                p = None
            group = [k] if p is None else sorted([k, p], key=lambda f: f.t_ms)
            if used + len(group) > limit:
                break
            out.append([pic(f) for f in group])
            used += len(group)
        return out

    def choose(self, phrase: str, hits: list[dict], people: list[dict], every: bool = False, pool: list[dict] | None = None,
               latest: bool = False, event: str | None = None, span_run: bool = True, pairs: bool = False,
               require_adjacent: bool = False, prior_d0: float | list[float] | None = None,
               prior_alpha: float = 0.0) -> tuple[dict, dict]:
        """T308 (design A): the moment an anchor or a "when" question uses. The first VERIFY_K distinct moments of `pool` (T309: the
        candidate net, `net`; the fused list `hits` when no pool is given or it is empty) are looked at (`moments_of`): their keyframes
        and one forced-choice question each ("Does this picture show <event>? Answer yes or no."; `event` defaults to
        `event_text(phrase)`), all in one `verify` call. T310 (design B; was the earliest with p(yes) >= VERIFY_P): the moment used
        is the strongest (highest p(yes), `strongest_run`); the event is the contiguous run of passing moments that holds it, and the
        candidate returned spans that run (its start = the run's earliest moment, its end = the run's end: "before" looks before
        the start, "after" after the end, "when" reports both, `run_ms`); `latest` (a "last" question): the passing run with the
        latest end. `span_run` False (an object question): the strongest moment's own candidate. None passes (the strongest is
        below VERIFY_P): the fused list's best candidate, marked uncertain. -> (the moment's candidate, info:
        status, the p of each moment in rank order, which was used, `also_ms` (every = True, a "when" question: T310: the start of
        every other passing run, earliest first), the verify ms; T309 (design D): the candidate count, each moment's span and checked
        frame time, the p of the one used; T310: the run's moment ranks `run` and its [start, end] `run_ms`). Without a verifier, without frames for any moment, or when the call fails: the best
        candidate (T307's rule), never uncertain. T311 (item 2): each moment is checked on its span's keyframes at a 2 s stride
        (`moment_frames`, one picture per item, at most VERIFY_MAX_FRAMES per question in rank order); its p is its best frame's and
        its event time that frame's time ("frame_ms"; "frames": the frames checked per moment, "images": the items); the run and the
        candidate returned span those event times. T312 (design A): `pairs` (an anchor, a "when" question): each item is a frame pair
        (`moment_pairs`, VERIFY_Q2; the cap counts images); an item's event time is its first frame's ("frame_ms", the run's start)
        and its last frame's (the run's end); "pairs" and "items" say so."""
        info: dict = {"status": "off", "moments": 0, "checked": 0, "passed": 0, "p": [], "p_raw": [], "used": 0, "uncertain": False,
                      "also_ms": [], "ms": 0}
        if self.verify is None or not hits:
            return hits[0], info
        t0 = time.perf_counter()
        pool = pool or hits
        ms = moments_of(pool)
        event = event or event_text(phrase)
        items, owners = [], []      # T311 item 2: one item per checked keyframe (one picture each), its moment in `owners`
        n_frames: dict[int, int] = {}
        images = 0
        for m in ms:
            target = self._target_for_session(people, m.get("session"))
            if pairs:      # T312 (design A): one item per frame pair, the cap in images, in rank order
                groups = self.moment_pairs(m, target, VERIFY_MAX_FRAMES - images)
            else:
                groups = [[f] for f in self.moment_frames(m, target, VERIFY_MAX_FRAMES - images)]
            for g in groups:
                q = (VERIFY_Q2 if len(g) > 1 else VERIFY_Q1).format(event=event)
                items.append({"frames": [j for _, j in g], "t_ms": [t for t, _ in g], "session": m["session"], "event": event,
                              "question": q})
                owners.append(m)
                images += len(g)
            if groups:
                n_frames[id(m)] = sum(len(g) for g in groups)
        info |= {"moments": len(ms), "checked": len(n_frames), "images": images, "candidates": len(pool), "latest": latest,
                 "spans": [[m["lo"], m["hi"]] for m in ms], "frames": [n_frames.get(id(m), 0) for m in ms],
                 "frame_ms": [None] * len(ms), "p_used": None, "pairs": pairs, "items": len(items)}
        if not items:
            self.counts["verify_no_frames"] += 1
            info |= {"status": "no_frames", "ms": round(1000 * (time.perf_counter() - t0))}
            return hits[0], info
        try:
            ps = list(self.verify(items))
            if len(ps) != len(items):
                raise ValueError(f"{len(ps)} answers for {len(items)} questions")
        except Exception as e:  # noqa: BLE001 - the T307 rule stands in
            self.counts["verify_failed"] += 1
            log.warning("memory: verify failed (%s)", type(e).__name__)
            info |= {"status": "failed", "ms": round(1000 * (time.perf_counter() - t0))}
            return hits[0], info
        if prior_alpha and prior_d0 is not None:      # T349 (F02-3a): optional content-free prior subtraction (d - alpha * d0)
            d0s = prior_d0 if isinstance(prior_d0, list) else [prior_d0] * len(ps)
            if len(d0s) != len(ps):
                raise ValueError(f"{len(d0s)} priors for {len(ps)} items")
            adj = []
            for p, d0 in zip(ps, d0s, strict=True):
                if p is None:
                    adj.append(None)
                else:
                    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
                    d = math.log(pc / (1.0 - pc)) - float(prior_alpha) * float(d0)
                    adj.append(1.0 / (1.0 + math.exp(-d)))
            ps = adj
        # T311 item 2: a moment's p is its best frame's (ties: the earliest frame) and its event time that frame's time; the runs
        # (T310) are built over those event times, so the event's start and end are frame times, not the edges of a merged span
        # T312: an item's event time spans its frames (one frame: a point; a pair: its first to its last frame)
        best_frame: dict[int, tuple[float, int, int]] = {}
        by_moment: dict[int, list[tuple[dict, float | None]]] = {}
        for m, it, p in zip(owners, items, ps, strict=True):
            fp = None if p is None else float(p)
            by_moment.setdefault(id(m), []).append((it, fp))
            if fp is not None and (id(m) not in best_frame or fp > best_frame[id(m)][0]):
                best_frame[id(m)] = (fp, it["t_ms"][0], it["t_ms"][-1])
        info["frame_ms"] = [best_frame[id(m)][1] if id(m) in best_frame else None for m in ms]
        p_of = {key: p for key, (p, _, _) in best_frame.items()}
        info["p_raw"] = [None if p_of.get(id(m)) is None else float(p_of[id(m)]) for m in ms]
        info["p"] = [None if p_of.get(id(m)) is None else round(float(p_of[id(m)]), 4) for m in ms]
        if require_adjacent:      # T349 (F02-3a): optional adjacent-passing-items gate (default off)
            adj_ok = {id(m) for m in ms if any(a is not None and b is not None and a >= VERIFY_P and b >= VERIFY_P
                                               for (_, a), (_, b) in zip(by_moment.get(id(m), []), by_moment.get(id(m), [])[1:]))}
        else:
            adj_ok = {id(m) for m in ms}
        ok = [m for m in ms if id(m) in adj_ok and p_of.get(id(m)) is not None and p_of[id(m)] >= VERIFY_P]
        # T349 (F02-1a, 1b): every passing item counts toward the run, not only each moment's best one; its first frame enters the
        # T310 3 s gap check and its last frame extends the run's end.
        at = [{**m, "lo": it["t_ms"][0], "hi": it["t_ms"][-1], "end": it["t_ms"][-1], "p": p, "moment": m}
              for m in ms if id(m) in adj_ok for it, p in by_moment.get(id(m), []) if p is not None and p >= VERIFY_P]
        strong, run = strongest_run(at, lambda e: e["p"], latest=latest)      # T310 (design B)
        self.counts["verified"] += 1
        info |= {"status": "ok", "passed": len(ok), "ms": round(1000 * (time.perf_counter() - t0)), "run": [], "run_ms": None}
        if strong is None:
            self.counts["verify_uncertain"] += 1
            info["uncertain"] = True
            h0 = hits[0]      # the fused list's best (T307's rule); the moment that holds it, when the net has one
            best = next((m for m in ms if m["session"] == h0["session"] and m["lo"] <= int(h0["start_ms"]) <= m["hi"]), None)
            info |= {"used": None if best is None else best["rank"], "p_used": None if best is None else info["p"][best["rank"]]}
            return h0, info
        self.counts["verify_passed"] += 1
        lo, hi = min(e["lo"] for e in run), max(e["end"] for e in run)
        run_ranks = list(dict.fromkeys(e["rank"] for e in run))
        info |= {"used": strong["rank"], "p_used": info["p"][strong["rank"]], "run": run_ranks, "run_ms": [lo, hi]}
        if every:      # a "when" question: the start of every other high-confidence passing run, earliest first
            top_p = float(strong["p"])
            min_also = max(0.65, top_p - 0.15)
            info["also_ms"] = [
                r[0]["lo"] for r in passing_runs(at, lambda e: e["p"])
                if not any(e is strong for e in r) and max(float(e["p"]) for e in r) >= min_also
            ]
        if not span_run:      # T311: the strongest moment's own event time (its best frame), not its candidate's interval
            return {**strong["hit"], "start_ms": strong["lo"], "end_ms": strong["lo"]}, info
        return {**strong["hit"], "start_ms": lo, "end_ms": hi}, info

    def anchor_of(self, phrase: str, lo: int, hi: int, session: str | None, people: list[dict]) -> tuple[dict | None, dict]:
        """T308: the anchor: `resolve_anchor` (T307) without a verifier, else `choose` over the candidate net (T309)."""
        if self.verify is None:
            return self.resolve_anchor(phrase, lo, hi, session), {"status": "off"}
        ev = event_text(phrase)      # T311 item 3: the event as checked ("someone putting a box somewhere") feeds the net too
        lists = self._search_lists(ev, ANCHOR_SOURCES, lo, hi, session)
        hits = self.candidates(ev, ANCHOR_SOURCES, lo, hi, session, lists=lists)
        if not hits:
            return None, {"status": "no_candidates"}
        return self.choose(ev, hits, people, pool=self.net(ev, ANCHOR_SOURCES, lo, hi, session, lists=lists), event=ev, pairs=True)      # T312

    def context(self, lo: int, hi: int, people: list[dict], session: str | None,
                include_appearance: bool = False) -> list[dict]:
        """The rows of [lo, hi]: the resolved people's rows (everyone's when none) and the scene rows, by time.
        Excludes 90s appearance rows unless `include_appearance` is True so stale appearance records never evict window notes."""
        res = self.memory.query(mode="overlap", lo=lo, hi=hi, limit=MAX_PAGE, session=session)
        ids = {p["person_id"] for p in people if p["person_id"]}
        labels = {p["person"] for p in people}
        rows = [r for r in res["rows"] if (include_appearance or r["source"] != "appearance") and (
            r["source"] == "scene" or not people or r["person_id"] in ids or (r["person"] in labels and not ids))]
        return sorted(rows, key=lambda r: (r["start_ms"], r["key"]))

    # ------------------------------------------------------------ the answer
    def ask(self, text: str, tz_offset_min: int | None = None, session: str | None = None, tz: str | None = None,
            answer_note: str | None = None) -> dict:
        """`answer_note`: text appended to the re-look prompt only (planning, retrieval, anchors and time use `text` alone), e.g. the
        options of a multiple-choice benchmark; None (the default) leaves every prompt as before."""
        t0 = time.perf_counter()
        text = check_question(text)
        self.counts["asked"] += 1
        plan = self.plan2(text)
        t_plan = time.perf_counter()
        now = now_ms(self.clock)
        offset = zone_offset(tz, tz_offset_min)
        lo, hi, why = resolve_time2(plan.time, now, offset(now), text)      # T306: an unusable time is no time, never an AskError
        if why is not None:
            self.counts["time_ignored"] += 1
            log.info("memory: asker v2: the plan's time is not usable (%s); the whole retention is searched", why)
        if counting.is_count_question(text):      # "how many times ...": every occurrence, not the strongest one
            return {**self._count(plan, text, now, offset, lo, hi, session, t0, t_plan), "time_note": why}
        if is_presence_question(text) and not plan.anchor:
            floor = now - int(self.keep_days * 86_400_000)
            plo, phi = (floor, now) if lo is None else (max(lo, floor), max(hi if hi is not None else now, floor + 1))
            res = self._presence(plan, text, now, offset, plo, phi, session, t0, t_plan)
            if res is not None:
                return {**res, "time_note": why}
        # T309 (design B): with a verifier, a "last" question that names an event is answered on the v2 path (checked by looking)
        last_v2 = plan.intent == "last" and self.verify is not None and bool(plan.verb or plan.object)
        has_v2_vision = self.relook is not None or self.verify is not None
        if plan.intent in ("interval", "point", "last") and not plan.anchor and not plan.who and not last_v2 and not has_v2_vision:
            self.counts["v1"] += 1
            v1 = AskPlan(intent=plan.intent, person=plan.person, verb=plan.verb, object=plan.object,
                         time=plan.time if why is None else TimeSpec(kind="none"))
            res = self.answer(v1, text, tz_offset_min, session, tz)
            return {**res, "plan": plan.model_dump(), "time_note": why, "version": 2, "path": "v1",
                    "timings_ms": {"plan": round(1000 * (t_plan - t0)), "total": round(1000 * (time.perf_counter() - t0))}}
        return {**self._ask2(plan, text, now, offset, lo, hi, session, t0, t_plan, answer_note), "time_note": why}

    def _count(self, plan: AskPlan2, text: str, now: int, offset, lo: int | None, hi: int | None, session: str | None, t0: float,
               t_plan: float) -> dict:
        """A count question (watch/counting.py): rule rows, else activity notes, else the picture check's passing runs."""
        floor = now - int(self.keep_days * 86_400_000)
        lo, hi = (floor, now) if lo is None else (max(lo, floor), max(hi if hi is not None else now, floor + 1))
        what = " ".join(x for x in (plan.verb, plan.object) if x) or "that"
        rows: list[dict] = []
        named_people = self._named_people(text)
        named = [p["person_id"] for p in named_people if p.get("person_id")]
        who_people = named_people
        if not named and not plan.person and plan.who:
            who_people = self.resolve_who(plan, lo, hi, session, text=text, now=now)
            named = [p["person_id"] for p in who_people if p.get("person_id")]
        for who in named or [plan.person]:
            if not plan.verb:
                break
            cursor = None
            for _ in range(20):
                res = self.memory.query(mode="overlap", lo=lo, hi=hi, verb=plan.verb, obj=plan.object, person=who, session=session,
                                        limit=MAX_PAGE, cursor=cursor)
                rows.extend(res["rows"])
                cursor = res.get("next")
                if not cursor:
                    break
        runs, basis = counting.count_from_rows(rows)
        if basis is None and self.verify is not None and (plan.verb or plan.object):
            ev = event_text(what)
            if named:      # R5 M5: a named person's own sessions and labels only (never everyone)
                hits = []
                for pid in named:
                    sid = pid.split("@", 1)[1] if "@" in pid else session
                    if session and sid != session:
                        continue
                    hits += self.candidates(ev, ANCHOR_SOURCES, lo, hi, sid, person=pid)
                hits.sort(key=lambda h: -float(h.get("rrf") or 0.0))
            else:
                hits = self.candidates(ev, ANCHOR_SOURCES, lo, hi, session, person=plan.person)
            if hits:
                hit, info = self.choose(ev, hits, who_people, every=True, event=ev)
                if info.get("status") == "ok" and info.get("passed") and not info.get("uncertain"):
                    starts = sorted([int(hit["start_ms"]), *[int(x) for x in info.get("also_ms") or []]])
                    runs, basis = [{"start_ms": x, "end_ms": x, "n": 1, "rows": []} for x in starts], "look"
        rng = "" if plan.time.kind == "none" else "in that time"
        out = counting.count_answer(runs, basis or "rule", what, rng, lambda ms: local_text(ms, offset, now))
        t_end = time.perf_counter()
        return {"answer": out["answer"], "spoken": first_sentences(out["answer"]), "plan": plan.model_dump(), "rows": rows[:50],
                "observed": out["count"] > 0, "count": out["count"], "times_ms": out["times_ms"], "basis": basis,
                "thumbs": out["thumbs"], "from_ms": lo, "to_ms": hi, "version": 2, "path": "count",
                "timings_ms": {"plan": round(1000 * (t_plan - t0)), "total": round(1000 * (t_end - t0))}}

    def _ask2(self, plan: AskPlan2, text: str, now: int, offset, lo: int | None, hi: int | None, session: str | None, t0: float,
              t_plan: float, answer_note: str | None = None) -> dict:
        floor = now - int(self.keep_days * 86_400_000)
        if lo is None:
            lo, hi = floor, now
        else:      # T306: never before the retention (a huge relative amount stays a valid SQLite integer)
            lo, hi = max(lo, floor), max(hi if hi is not None else now, floor + 1)
        named = getattr(self, "named", None)      # set in __init__; a test stub built with __new__ may lack it
        raw_named = named(text) if named is not None else []
        strict_person = bool(plan.person or is_current_person_ref(text) or raw_named)
        people = self.resolve_who(plan, lo, hi, session, text=text, now=now)
        if strict_person and not people:
            if raw_named:
                msg = f"Not observed: no recorded sessions for {raw_named[0]['name']}."
            else:
                msg = "Not observed: no person is currently visible on camera."
            return self._result(plan, msg, [], lo, hi, None, None, people, 0, False, t0, t_plan)
        vinfo: dict = {"status": "off"}
        anchor = None
        if plan.anchor:
            anchor, vinfo = self.anchor_of(plan.anchor, lo, hi, session, people)      # T308: checked by looking when a verifier is set
        if plan.anchor and (anchor is None or (vinfo.get("status") == "ok" and vinfo.get("uncertain"))):
            msg = f"Not observed: I found nothing in memory about {plan.anchor}. This does not mean it did not happen."
            res = self._result(plan, msg, [], lo, hi, None, None, people, 0, False, t0, t_plan)
            res["labels"] = []
            res["found"] = found_of(anchor)
            res["verify"] = vinfo
            res["timings_ms"]["verify"] = vinfo.get("ms", 0)
            return res
        hit = None
        live_now = False
        if anchor is None and is_present_now(text, plan.time) and self.keyframes is not None and self.relook is not None:
            for span_ms in (12_000, 30_000):
                cand_lo = max(floor, now - span_ms)
                if self.keyframes.window(cand_lo, now, None, 1):
                    wlo, whi = cand_lo, now
                    live_now = True
                    break
        if anchor is not None:
            if plan.relation == "before":
                wlo, whi = anchor["start_ms"] - int(ANCHOR_SPAN_S * 1000), anchor["start_ms"]
            elif plan.relation == "after":
                wlo, whi = anchor["end_ms"], anchor["end_ms"] + int(ANCHOR_SPAN_S * 1000)
            else:
                wlo, whi = anchor["start_ms"], anchor["end_ms"]
        elif live_now:
            pass
        elif hi - lo <= SHORT_SPAN_S * 1000 and plan.intent not in ("when", "last"):
            wlo, whi = lo, hi
        else:
            timed = plan.intent in ("when", "last")
            phrase = " ".join(x for x in (plan.verb, plan.object) if x) if timed else ""
            if timed and plan.object is None:
                clean_t = re.sub(r"(?:[?.!]\s*)?\b(?:give\s+every\s+time|list\s+all(?:\s+times)?|show\s+all(?:\s+times)?)\b.*$", "", text, flags=re.IGNORECASE).strip()
                skip = STOPWORDS | PREPOSITIONS | ARTICLES
                c_q = {stem(w) for w in re.findall(r"[a-z0-9]+", clean_t.lower()) if w not in skip and len(w) > 1}
                c_p = {stem(w) for w in re.findall(r"[a-z0-9]+", phrase.lower()) if w not in skip and len(w) > 1}
                if c_q - c_p:
                    phrase = event_text(re.sub(r"[\s?.!]+$", "", clean_t))
            phrase = phrase or " ".join(x for x in (plan.verb, plan.object, plan.who) if x) or re.sub(r"[\s?.!]+$", "", text)
            # "what did the man in the grey shirt do?": the description names WHO (resolved to people above, best first), not an event
            who_only = bool(plan.who and people and not plan.verb and not plan.object)
            person = (people[0]["person_id"] or people[0]["person"]) if len(people) == 1 or who_only else None
            multi_pids = [p["person_id"] for p in people if p.get("person_id")] if len(people) > 1 and strict_person else []
            # verify even when the planner drops verb/object (1c54b0c item 5), but only when the question still names an event:
            # an open "What happened?" names none and is not checked (T309), it is answered from the window's rows
            named = bool(plan.verb or plan.object or (plan.intent == "what" and names_event(phrase) and not who_only))
            checked = self.verify is not None and (named or plan.intent == "when")
            search_phrase = event_text(phrase) if checked else phrase
            if multi_pids:
                raw = None
                hits = []
                for pid in multi_pids:
                    sid = pid.split("@", 1)[1] if "@" in pid else session
                    if session and sid != session:
                        continue
                    hits += self.candidates(search_phrase, ANCHOR_SOURCES, lo, hi, sid, person=pid)
                hits.sort(key=lambda h: -float(h.get("rrf") or 0.0))
            else:
                raw = self._search_lists(search_phrase, ANCHOR_SOURCES, lo, hi, session, person=person) if checked else None
                hits = self.candidates(search_phrase, ANCHOR_SOURCES, lo, hi, session, person=person, lists=raw)      # T307: the fused list
            if who_only and person is not None:      # their latest activity in the window (not the description's words)
                got = self.memory.query(mode="overlap", lo=lo, hi=hi, person=person, limit=MAX_PAGE, session=session)
                acts = [r for r in got["rows"] if r.get("source") not in ("appearance",)]
                hits = sorted(acts, key=lambda r: -r["end_ms"])[:1] or hits
            if not hits and person is not None and not strict_person:
                person = None
                raw = self._search_lists(search_phrase, ANCHOR_SOURCES, lo, hi, session) if checked else None
                hits = self.candidates(search_phrase, ANCHOR_SOURCES, lo, hi, session, lists=raw)
            if not hits:
                has_kfs = (not strict_person and self.keyframes is not None and self.relook is not None
                           and bool(self.keyframes.window(lo, hi, None, 1)))
                if has_kfs:
                    wlo, whi = lo, hi
                else:
                    who_txt = f"{people[0]['person']} " if strict_person and people else ""
                    what = phrase if timed else "that"
                    msg = f"Not observed: no record of {who_txt}{what}. This does not mean it did not happen."
                    return self._result(plan, msg, [], lo, hi, None, None, people, 0, False, t0, t_plan)
            elif checked:      # a "when" is checked as in T308
                if multi_pids:
                    pool = []
                    for pid in multi_pids:
                        sid = pid.split("@", 1)[1] if "@" in pid else session
                        if session and sid != session:
                            continue
                        pool += self.net(search_phrase, ANCHOR_SOURCES, lo, hi, sid, person=pid)
                else:
                    pool = self.net(search_phrase, ANCHOR_SOURCES, lo, hi, session, person=person, lists=raw)      # T311 item 3: as checked
                is_who = bool(re.match(r"^\s*who\b", text, re.IGNORECASE))
                # "when": every passing moment is named (T308); "who": verify the full action on frame pairs;
                # "last": the latest passing one; "what" (an object question): the object in view when the plan names one
                event = None if is_who else (plan.object if plan.intent == "what" and plan.object else None)
                hit, vinfo = self.choose(phrase, hits, people, every=plan.intent == "when", pool=pool, latest=plan.intent == "last",
                                         event=event, span_run=is_who or plan.intent != "what",      # T310: an object question: the strongest moment
                                         pairs=is_who or plan.intent == "when")      # T312 (design A): "when" and "who" on frame pairs
                if vinfo.get("status") == "ok" and vinfo.get("uncertain"):
                    what = phrase if timed else (search_phrase or "that")
                    msg = f"Not observed: none of the checked moments showed {what}. This does not mean it did not happen."
                    res = self._result(plan, msg, [], lo, hi, None, None, people, 0, False, t0, t_plan)
                    res["labels"] = []
                    res["found"] = found_of(hit)
                    res["verify"] = vinfo
                    res["timings_ms"]["verify"] = vinfo.get("ms", 0)
                    return res
            else:
                hit = hits[0]
            if hits:
                pad = int(HIT_PAD_S * 1000)
                wlo, whi = hit["start_ms"] - pad, hit["end_ms"] + pad
        wants_app = bool(re.search(r"\b(?:wear(?:ing|s)?|wore|cloth(?:es|ing)|shirt|jacket|dress|hat|glasses|hair|look(?:s|ed)?\s+like|appearance|describe)\b", text, re.IGNORECASE))
        rows = self.context(wlo, whi, people, session, include_appearance=wants_app)
        t_search = time.perf_counter()
        side = plan.relation if anchor is not None and plan.relation in ("before", "after") else None
        if side is not None:      # T312 (design B): the window's keyframes at 2 s, picked nearest to the anchor, in time order
            near = whi if side == "before" else wlo
            frames, labels_seen, crop = self._frames(wlo, whi, people, near_ms=near, session=anchor.get("session"))
        else:
            frames, labels_seen, crop = self._frames(wlo, whi, people)
        t_frames = time.perf_counter()
        at = hit["start_ms"] if hit is not None else None
        model = None
        if frames and self.relook is not None:
            times = ", ".join(local_text(t, offset, now) for t, _ in frames)
            crop_note = " They show the person asked about, cut out of the frame." if crop else ""
            notes = self._notes(rows, offset, now) or "(none)"
            if side is not None:
                tl_rows = self.context(wlo - 45_000, whi + 45_000, people, anchor.get("session"))
                seen_keys = {r["key"] for r in rows}
                extra_tl = [r for r in tl_rows if r["key"] not in seen_keys]
                if extra_tl:
                    notes = notes + "\nBroader timeline around this moment:\n" + self._notes(extra_tl, offset, now)
                prompt = RELOOK_ANCHOR_Q.format(question=text, times=times, crop=crop_note, notes=notes,
                                                event=event_text(plan.anchor), relation=side)
            else:
                if re.match(r"^\s*who\b", text, re.IGNORECASE) and labels_seen:
                    vis = ", ".join(sorted(labels_seen, key=lambda n: (len(n), n)))
                    notes = f"People visible in these frames: {vis}\n" + notes
                notes = self._asked_about(plan, people, session) + notes
                prompt = RELOOK_Q.format(question=text, times=times, crop=crop_note, notes=notes)
            if answer_note:
                prompt += "\n" + answer_note
            span_s = (max(t for t, _ in frames) - min(t for t, _ in frames)) / 1000.0
            try:
                model = self.relook([j for _, j in frames], prompt, max(1.0, span_s))
            except Exception as e:  # noqa: BLE001 - the text-only answer stands in
                self.counts["relook_failed"] += 1
                log.warning("memory: re-look failed (%s)", type(e).__name__)
            model = first_sentences(model or "")
        if model:
            self.counts["relook"] += 1
            body = model
        else:
            self.counts["text_only" if frames else "no_frames"] += 1
            body = self._text_answer(plan, rows, hit, offset, now)
        if vinfo.get("also_ms") and not re.match(r"^\s*(?:no\b|not\s+(?:observed|visible|shown)|did\s+not\b)", body, re.IGNORECASE):
            body += f" Also seen at {', '.join(local_text(t, offset, now) for t in vinfo['also_ms'])}."
        if vinfo.get("uncertain"):
            body += f" {UNCERTAIN}"
        names = sorted({p["person"] for p in people} | labels_seen | {r["person"] for r in rows if r["source"] not in TEXT_SOURCES
                                                                       and r["person"] != "unassigned"}, key=lambda n: (len(n), n))
        used = (f" [used: {local_text(wlo, offset, now)} to {local_text(whi, offset, now, False)}"
                f"{'; ' + ', '.join(names) if names else ''}; {len(frames)} frame{'s' if len(frames) != 1 else ''}]")
        res = self._result(plan, body + used, rows, wlo, whi, at, anchor, people, len(frames), bool(model), t0, t_plan,
                           (t_search, t_frames), spoken_text=body)
        res["labels"] = names
        res["found"] = found_of(anchor if anchor is not None else hit)      # T307: what the fused list gave (no text)
        res["verify"] = vinfo      # T308: counts, p values, times: no text
        if vinfo.get("status") != "off":
            res["timings_ms"]["verify"] = vinfo.get("ms", 0)      # part of "search"
        return res

    @staticmethod
    def _target_for_session(people: list[dict], session: str | None) -> str | None:
        if not people:
            return None
        if len(people) == 1:
            return people[0]["person"]
        if session:
            for p in people:
                pid = p.get("person_id") or ""
                if pid.endswith("@" + session):
                    return p["person"]
        labels = {p["person"] for p in people if p.get("person")}
        return next(iter(labels)) if len(labels) == 1 else None

    def _frames(self, lo: int, hi: int, people: list[dict], near_ms: int | None = None,
                session: str | None = None) -> tuple[list[tuple[int, bytes]], set, bool]:
        """[(t_ms, jpeg)] of the window (RELOOK_MIN..RELOOK_FRAMES when there are that many), cut to the one resolved person where
        their box is in the frame; the labels in view; whether crops were used. T312 (design B): `near_ms` (a before / after window,
        the anchor's edge): the window's keyframes (of `session`) at ANCHOR_RELOOK_STRIDE_S, picked nearest to `near_ms` first and
        returned in time order, at most RELOOK_FRAMES, never widened (`near_pick`)."""
        if self.keyframes is None:
            return [], set(), False
        if near_ms is not None:
            kfs = near_pick(self.keyframes.window(lo, hi, session, SPAN_ALL), near_ms, self.frames)
        else:
            kfs = self.keyframes.window(lo, hi, None, self.frames)
        if near_ms is None and len(kfs) < RELOOK_MIN:      # a short window: widen it to reach the minimum when the frames exist
            mid, half = (lo + hi) // 2, max(hi - lo, 1000)
            wider = self.keyframes.window(mid - 2 * half, mid + 2 * half, None, self.frames)
            kfs = wider if len(wider) > len(kfs) else kfs
        seen = {t.get("label") for k in kfs for t in k.tracks if t.get("label")}
        out, cropped = [], False
        for k in kfs:
            target = self._target_for_session(people, getattr(k, "session", None) or session)
            box = next((t["box"] for t in k.tracks if target and t.get("label") == target and t.get("box")), None)
            if box is not None:
                out.append((k.t_ms, crop_jpeg(k.jpeg, box)))
                cropped = True
            else:
                out.append((k.t_ms, k.jpeg))
        return out, seen, cropped

    @staticmethod
    def _notes(rows: list[dict], offset, now: int) -> str:
        ordered = sorted(rows, key=lambda r: (1 if r["source"] == "appearance" else 0, r["start_ms"], r["key"]))
        lines = []
        for r in ordered[:NOTES_MAX]:
            who = "scene" if r["source"] == "scene" else r["person"]
            lines.append(f"- {local_text(r['start_ms'], offset, now)} {who}: {r['text']}")
        return "\n".join(lines)

    @staticmethod
    def _text_answer(plan: AskPlan2, rows: list[dict], hit: dict | None, offset, now: int) -> str:
        if hit is not None and plan.intent in ("when", "last") and hit.get("kind") == "frame":      # T307: found by look, described by no row
            return f"The keyframe at {local_text(hit['start_ms'], offset, now)} looks most like it (picture search; no note describes it)."
        if hit is not None and plan.intent in ("when", "last"):
            who = hit["person"] if hit["source"] != "scene" else "Someone"
            return f"{who}: {hit['text']}, at {local_text(hit['start_ms'], offset, now)}."
        acts = [r for r in rows if r["source"] not in TEXT_SOURCES] or rows
        if not acts:
            return "Not observed: no record of that time. This does not mean it did not happen."
        return "; ".join(f"{'Scene' if r['source'] == 'scene' else r['person']}: {r['text']} at {local_text(r['start_ms'], offset, now)}"
                         for r in acts[:4]) + "."

    def _asked_about(self, plan, people: list[dict], session: str | None) -> str:
        """With a described person resolved ("the man in the dark shirt" -> P1): who that is and how they look, so the re-look
        describes them and not the other person in the same frame. "" otherwise."""
        if not plan.who or not people:      # the best match first (resolve_who's order)
            return ""
        p = people[0]
        look = ""
        if p.get("person_id"):
            got = self.memory.query(mode="overlap", person=p["person_id"], source="appearance", limit=MAX_PAGE, session=session)
            rows = sorted(got["rows"], key=lambda r: r["start_ms"])
            look = (rows[-1].get("text") or "").strip().rstrip(".") if rows else ""
        return f"The person asked about is {p['person']}" + (f" ({look})" if look else "") + "; describe only them.\n"

    def _presence(self, plan, text, now, offset, lo, hi, session, t0, t_plan) -> dict | None:
        """"Who was in the room / here / around ...": every person with a record in the window, each with their newest look (an
        appearance row), first and last seen. None when nobody was recorded (the picture path then looks instead)."""
        res = self.memory.query(mode="overlap", lo=lo, hi=hi, limit=MAX_PAGE, session=session)
        rows = [r for r in res["rows"] if _label(r.get("person") or "")]
        if not rows:
            return None
        seen: dict[str, dict] = {}
        for r in rows:
            pid = r.get("person_id") or canonical_id(r.get("session") or "", r["person"])
            d = seen.setdefault(pid, {"person": r["person"], "person_id": pid, "first": r["start_ms"], "last": r["start_ms"],
                                      "look": None, "look_t": -1})
            last = r["start_ms"] if r.get("source") == "appearance" else r["end_ms"]      # an appearance row's span is not presence
            d["first"], d["last"] = min(d["first"], r["start_ms"]), max(d["last"], last)
            if r.get("source") == "appearance" and r["start_ms"] > d["look_t"]:
                d["look"], d["look_t"] = (r.get("text") or "").strip().rstrip("."), r["start_ms"]
        people = sorted(seen.values(), key=lambda d: d["first"])
        newest = {}
        for d in people:      # labels restart with every Start: an older session's P2 is somebody else
            newest[d["person"]] = d["person_id"]
        parts = []
        for d in people:
            look = f" ({d['look']})" if d["look"] else ""
            earlier = " (an earlier session)" if newest[d["person"]] != d["person_id"] else ""
            parts.append(f"{d['person']}{earlier}{look}, seen {local_text(d['first'], offset, now)} to {local_text(d['last'], offset, now)}")
        n = len(people)
        head = "1 person was seen" if n == 1 else f"{n} people were seen"
        answer = f"{head}: " + "; ".join(parts) + "."
        who = [{"person": d["person"], "person_id": d["person_id"]} for d in people]
        out = self._result(plan, answer, rows[:MAX_PAGE], lo, hi, None, None, who, 0, False, t0, t_plan)
        out["labels"] = [d["person"] for d in people]
        out["path"] = "presence"
        return out

    def _result(self, plan, answer, rows, lo, hi, at, anchor, people, n_frames, relooked, t0, t_plan, marks=None, spoken_text=None):
        t_end = time.perf_counter()
        t_search, t_frames = marks or (t_end, t_end)
        return {"answer": answer, "spoken": first_sentences(spoken_text or answer), "plan": plan.model_dump(), "rows": rows,
                "observed": bool(rows) or relooked, "people_seen": None, "from_ms": lo, "to_ms": hi, "at_ms": at,
                "anchor_ms": None if anchor is None else anchor["start_ms"], "people": people, "frames": n_frames, "relook": relooked,
                "version": 2, "path": "v2",
                "timings_ms": {"plan": round(1000 * (t_plan - t0)), "search": round(1000 * (t_search - t_plan)),
                               "frames": round(1000 * (t_frames - t_search)), "relook": round(1000 * (t_end - t_frames)),
                               "total": round(1000 * (t_end - t0))}}


# ------------------------------------------------------------------ periodic captions

def pairing_note(p: dict | None) -> str:
    """T320: the frame / box pairing counters in a coverage line ("" without them)."""
    if not p:
        return ""
    return (f", boxes: {p.get('no_result', 0)} frame(s) with no tracker result at their time, {p.get('skipped_people', 0)} person "
            f"skip(s), {p.get('scaled', 0)} scaled")


class CaptionTimer(threading.Thread):
    """Every `every_s` seconds one short caption per tracked person: `people()` -> [(label, track_id, crop_jpeg)] or, T320, [(label,
    track_id, crop_jpeg, frame_t)] with the crop's frame time (a loop-clock reading, as the frame buffer's): the caption and appearance
    rows are then stamped with that capture time (`memory.clock_ms`) and carry the ms to the model's answer as `delay_ms`; without it
    they are stamped when the answer comes (T199 as before). `caption(jpeg, wait_s=0.0)`
    -> the model's text or None (the GPU lock stayed busy for `wait_s`: skipped). The text goes to `memory.observe_caption`: a valid
    structured caption (`parse_caption`) gives verb, object and posture, anything else is parsed by rule (T202).
    Coverage (T202): per person the captions attempted, done, skipped (busy) and failed, logged every `log_s` seconds. A person is not
    skipped more than `max_skips` periods in a row: the next attempt waits up to `wait_s` for the lock."""

    def __init__(self, memory: MemoryStore, people: Callable[[], list[tuple]], caption: Callable[..., str | None], session: Callable[[], str],
                 every_s: float, sleep: Callable[[float], None] | None = None, clock: Callable[[], float] = time.monotonic,
                 log_s: float = COVERAGE_LOG_S, max_skips: int = CAPTION_MAX_SKIPS, wait_s: float = CAPTION_WAIT_S,
                 ready: Callable[[], bool] | None = None, appearance: Callable[..., str | None] | None = None,
                 appearance_s: float = APPEARANCE_REFRESH_S) -> None:
        super().__init__(name="captions", daemon=True)
        # T305: `appearance(jpeg, wait_s=0.0)` -> the appearance caption or None (lock busy); made after a person's first caption and
        # again at most every `appearance_s` seconds, never waiting for the lock. None: no appearance captions (T199 as before).
        self.appearance, self.appearance_s = appearance, appearance_s
        self._appear_at: dict[str, float] = {}
        self.appearance_counts = {"attempted": 0, "done": 0, "skipped": 0, "errors": 0}
        self.ready = ready                                 # T215 (B-A3): False while a confirm or a person check is due: the tick is deferred
        self._defer = DeferLimit(clock)                    # 4 Dec 2026: never deferred for good
        self.n_deferred = 0
        self._last: str | None = None                      # label captioned by the previous tick (one person per tick, in turn)
        self._n_people = 1
        self.memory, self.people, self.caption, self.session, self.every_s = memory, people, caption, session, every_s
        self.clock, self.log_s, self.max_skips, self.wait_s = clock, log_s, max_skips, wait_s
        self.stop_event = threading.Event()
        self.n_done = self.n_skipped = self.n_errors = self.n_json = self.n_fallback = 0
        self.coverage: dict[str, dict[str, int]] = {}      # label -> attempted, done, skipped, errors
        self._streak: dict[str, int] = {}                  # label -> periods skipped in a row
        self._logged = clock()

    def stats(self) -> dict:
        out = {"attempted": sum(c["attempted"] for c in self.coverage.values()), "done": self.n_done, "skipped": self.n_skipped,
               "errors": self.n_errors, "structured": self.n_json, "fallback": self.n_fallback,
               "people": {k: dict(v) for k, v in self.coverage.items()}}
        pairing = getattr(self.people, "counts", None)
        if isinstance(pairing, dict):      # T320: the frame / box pairing of `people()` (people skipped for a tick: no box at the frame's time)
            out["pairing"] = dict(pairing)
        if self.appearance is not None:      # T305: only with appearance captions on (the T199 summary is unchanged without)
            out["appearance"] = dict(self.appearance_counts)
            out["deferred"] = self.n_deferred
        return out

    def log_coverage(self) -> None:
        st = self.stats()
        per = ", ".join(f"{k}: {v['done']}/{v['attempted']} done, {v['skipped']} skipped, {v['errors']} failed"
                        for k, v in sorted(st["people"].items())) or "no one tracked"
        print(f"[lv-live] captions: attempted {st['attempted']}, done {st['done']}, skipped (busy) {st['skipped']}, failed {st['errors']}, "
              f"json {st['structured']}, fallback {st['fallback']}, deferred {self.n_deferred} (run anyway {self._defer.n_forced})"
              f"{pairing_note(st.get('pairing'))} | {per}", flush=True)      # T214: the app has no logging setup, log.info was dropped

    def tick(self) -> bool:
        """T215 (B-A3): ONE person per tick, in turn (a caption holds the GPU lock for a whole generate call), and only when `ready()`
        says no confirm or person check is due soon. -> False when the tick was deferred (the caller tries again soon)."""
        if self.ready is not None and not self._defer.ok(self.ready()):
            self.n_deferred += 1
            return False
        people = sorted(self.people(), key=lambda x: x[0])
        self._n_people = max(1, len(people))
        if people:
            nxt = [x for x in people if self._last is None or x[0] > self._last]
            people = [(nxt or people)[0]]
            self._last = people[0][0]
        for item in people:
            label, track_id, jpeg = item[:3]
            frame_ms = self.memory.clock_ms(item[3]) if len(item) > 3 and item[3] is not None else None      # T320: capture time
            if self.stop_event.is_set():
                return True
            cov = self.coverage.setdefault(label, {"attempted": 0, "done": 0, "skipped": 0, "errors": 0})
            cov["attempted"] += 1
            wait = FORCED_WAIT_S if self._defer.forced else self.wait_s if self._streak.get(label, 0) >= self.max_skips else 0.0
            try:
                text = self.caption(jpeg, wait_s=wait)
            except Exception:      # a failed caption is counted and logged; the timer goes on
                self.n_errors += 1
                cov["errors"] += 1
                log.exception("captions: %s failed", label)
                continue
            if text is None:
                self.n_skipped += 1
                cov["skipped"] += 1
                self._streak[label] = self._streak.get(label, 0) + 1
                continue
            self._streak[label] = 0
            fields = parse_caption(text)
            delay = None if frame_ms is None else now_ms(self.memory.clock) - frame_ms
            if self.memory.observe_caption(session=self.session(), person=label, text=text, track_id=track_id, fields=fields,
                                           **({} if frame_ms is None else {"t_ms": frame_ms, "delay_ms": delay})):
                self.n_done += 1
                cov["done"] += 1
                if fields:
                    self.n_json += 1
                else:
                    self.n_fallback += 1
                self.appear(label, track_id, jpeg, frame_ms)
        return True

    def appear(self, label: str, track_id: int | None, jpeg: bytes, frame_ms: int | None = None) -> bool:
        """T305: the person's appearance caption when it is due (`appearance_s` since the last one, or never made). -> made.
        T320: `frame_ms` (the crop's capture time, wall ms) is the row's time, the ms to the answer its `delay_ms`."""
        if self.appearance is None or self.clock() - self._appear_at.get(label, -1e18) < self.appearance_s:
            return False
        c = self.appearance_counts
        c["attempted"] += 1
        try:
            text = self.appearance(jpeg, wait_s=0.0)
        except Exception:      # counted and logged (no caption text in the log); the timer goes on
            c["errors"] += 1
            log.exception("captions: appearance of %s failed", label)
            return False
        if text is None:
            c["skipped"] += 1
            return False
        extra = {} if frame_ms is None else {"t_ms": frame_ms, "delay_ms": now_ms(self.memory.clock) - frame_ms}
        if self.memory.observe_appearance(session=self.session(), person=label, text=text, track_id=track_id, **extra):
            c["done"] += 1
            self._appear_at[label] = self.clock()
            return True
        return False

    def run(self) -> None:
        wait = self.every_s
        while not self.stop_event.wait(wait):
            # every person keeps a caption every `every_s` seconds: the ticks come `every_s / people` apart (one person each)
            wait = min(self.every_s, max(0.5, self.every_s / self._n_people)) if self.tick() else min(CAPTION_RETRY_S, self.every_s)
            if self.clock() - self._logged >= self.log_s:
                self._logged = self.clock()
                self.log_coverage()

    def stop(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=5)


# ------------------------------------------------------------------ T305: scene captions

def place_of(box, width: float) -> str:
    """"left", "centre" or "right" of a box's centre in a frame `width` pixels wide."""
    cx = (float(box[0]) + float(box[2])) / 2.0
    return "left" if cx < width / 3 else "right" if cx > 2 * width / 3 else "centre"


def scene_question(people, width: float | None = None) -> str:
    """SCENE_Q, with the track labels in view and where each one is, so the caption can name them (P1, P2)."""
    if not people:
        return SCENE_Q
    parts = [f"{lab} ({place_of(box, width)})" if width and box is not None else lab for lab, box in sorted(people, key=lambda p: p[0])]
    return f"{SCENE_Q} The people tracked in it are: {', '.join(parts)}. Call them by these names."


class SceneTimer(threading.Thread):
    """T305: every `every_s` seconds one caption of the whole frame. `frame()` -> (jpeg, [(label, box)], width) of the newest frame or
    None (T320: or (jpeg, [(label, box)], width, frame_t) with the frame's loop-clock time: the row is then stamped with that capture
    time through `memory.clock_ms` and carries the ms to the answer as `delay_ms`; without it, the time of the try as before); `caption(jpeg, question, wait_s=0.0)` -> the text, or None when the GPU lock was busy (the period is skipped, nothing
    queues). `ready()` False (a window or a person check is due) defers the try within the period; a period that ends deferred is
    counted. `enabled()` False: the period is counted as off (the benchmark switches it every minute). Counts only, never the text."""

    def __init__(self, memory: MemoryStore, frame: Callable[[], tuple | None], caption: Callable[..., str | None],
                 session: Callable[[], str | None], every_s: float = SCENE_CAPTION_S, ready: Callable[[], bool] | None = None,
                 enabled: Callable[[], bool] | None = None, clock: Callable[[], float] = time.monotonic, log_s: float = COVERAGE_LOG_S) -> None:
        super().__init__(name="scene-captions", daemon=True)
        self.memory, self.frame, self.caption, self.session, self.every_s = memory, frame, caption, session, every_s
        self.ready, self.enabled, self.clock, self.log_s = ready, enabled, clock, log_s
        self._defer = DeferLimit(clock)      # 4 Dec 2026: never deferred for good
        self.stop_event = threading.Event()
        self.counts = {"periods": 0, "done": 0, "skipped_busy": 0, "deferred": 0, "off": 0, "no_frame": 0, "empty": 0, "errors": 0}
        self.hold_s: list[float] = []      # seconds of each caption call (lock held), the newest 500
        self._logged = clock()

    def tick(self) -> str:
        """One try: "done", "busy", "deferred", "off", "no_frame", "empty" or "error"."""
        if self.enabled is not None and not self.enabled():
            return "off"
        if self.ready is not None and not self._defer.ok(self.ready()):
            return "deferred"
        got = self.frame()
        sess = self.session()
        if got is None or not sess:
            return "no_frame"
        jpeg, people, width = got[:3]
        frame_t = got[3] if len(got) > 3 else None
        t_ms = now_ms(self.memory.clock) if frame_t is None else self.memory.clock_ms(frame_t)      # T320: the capture time
        t0 = time.perf_counter()
        try:
            text = self.caption(jpeg, scene_question(people, width), wait_s=FORCED_WAIT_S if self._defer.forced else 0.0)
        except Exception:      # counted and logged without the text
            log.exception("scene captions: a caption failed")
            return "error"
        if text is None:
            return "busy"
        self.hold_s = (self.hold_s + [time.perf_counter() - t0])[-500:]
        extra = {} if frame_t is None else {"delay_ms": now_ms(self.memory.clock) - t_ms}
        ok = self.memory.observe_scene(session=sess, text=text, t_ms=t_ms, labels=[lab for lab, _ in people], span_s=self.every_s, **extra)
        return "done" if ok else "empty"

    def period(self) -> str:
        """One period: tries until done or the period ends (a deferred try is repeated every CAPTION_RETRY_S)."""
        end = self.clock() + self.every_s
        while True:
            r = self.tick()
            if r != "deferred" or self.clock() + CAPTION_RETRY_S >= end or self.stop_event.wait(CAPTION_RETRY_S):
                break
        key = {"done": "done", "busy": "skipped_busy", "deferred": "deferred", "off": "off", "no_frame": "no_frame", "empty": "empty",
               "error": "errors"}[r]
        self.counts["periods"] += 1
        self.counts[key] += 1
        return r

    def stats(self) -> dict:
        h = sorted(self.hold_s)
        out = {**self.counts, "hold_p50_ms": round(1000 * h[len(h) // 2]) if h else None,
               "hold_p95_ms": round(1000 * h[min(len(h) - 1, int(0.95 * len(h)))]) if h else None}
        pairing = getattr(self.frame, "counts", None)
        if isinstance(pairing, dict):      # T320: the frame / box pairing of `frame()`
            out["pairing"] = dict(pairing)
        return out

    def log_coverage(self) -> None:
        c = self.stats()
        print(f"[lv-live] scene captions: periods {c['periods']}, done {c['done']}, skipped (busy) {c['skipped_busy']}, deferred "
              f"(check due) {c['deferred']} (run anyway {self._defer.n_forced}), off {c['off']}, no frame {c['no_frame']}, failed {c['errors']}, hold p50 {c['hold_p50_ms']} ms "
              f"p95 {c['hold_p95_ms']} ms{pairing_note(c.get('pairing'))}", flush=True)

    def run(self) -> None:
        nxt = self.clock() + self.every_s
        while not self.stop_event.wait(max(0.0, nxt - self.clock())):
            nxt = max(nxt + self.every_s, self.clock())
            self.period()
            if self.clock() - self._logged >= self.log_s:
                self._logged = self.clock()
                self.log_coverage()

    def stop(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=5)
