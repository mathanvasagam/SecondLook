"""T159: history store of the live system (docs/LIVE_CLOUD_DESIGN.md, "History").

SQLite at `<root>/history.sqlite`, alert clips (8 frames + a 320 px thumbnail) under `<root>/clips/<session>/<alert>/`.
Events are taken from the watch loop (`attach` puts a tee on `loop.emit`); every write goes through one background
thread in batches; `commit` (the Modal Volume commit) runs every `commit_every_s` after a write and at `close()`.
Each start of the store is a new session; old sessions stay. The read methods return exactly the shapes of the
`/api/history/*` routes of `scripts/dash_mock_server.py` (the dashboard's contract).
T199: with `memory=True` the same events also feed `memory.MemoryStore` (`<root>/memory.sqlite`, a rebuildable projection: alerts and
per-person checks); `self.memory` is None otherwise. These tables stay the evidence (clips, raw checks).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import math
import os
import pathlib
import queue
import re
import sqlite3
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from secondlook.watch import keyframes as KF
from secondlook.watch.plan import rule_id as make_rule_id

log = logging.getLogger("secondlook.history")

CFG_PATH = pathlib.Path(__file__).resolve().parents[3] / "configs" / "history.yaml"
_CFG_KEYS = {"keep_days": int, "max_inter_alert_gap_s": (int, float, type(None)), "max_event_s": (int, float)}


def load_cfg(path=None) -> dict:
    """T243 (C-25): configs/history.yaml; an unknown or missing key, or a keep_days below 1, is an error.
    T300: `max_inter_alert_gap_s` (null = the loop's event gap) and `max_event_s` (> 0), the limits of an event (`consolidate`)."""
    import yaml
    data = yaml.safe_load(pathlib.Path(path or CFG_PATH).read_text()) or {}
    if not isinstance(data, dict):
        raise TypeError("history config: the root must be a mapping")
    for k in data:
        if k not in _CFG_KEYS:
            raise ValueError(f"history config: unknown key {k}")
    for k, kind in _CFG_KEYS.items():
        if k not in data:
            raise ValueError(f"history config: missing key {k}")
        if not isinstance(data[k], kind) or isinstance(data[k], bool):
            raise TypeError(f"history config: bad value for {k}")
        if k == "keep_days" and data[k] < 1:
            raise ValueError("history config: keep_days must be at least 1")
        if k in ("max_inter_alert_gap_s", "max_event_s") and data[k] is not None and data[k] <= 0:
            raise ValueError(f"history config: {k} must be above 0")
    return data

N_FRAMES = 8              # frames kept per alert
WINDOW_S = 4.0            # they span the last 4 s before the alert (the confirmer's window)
THUMB_W = 320
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")      # T354 (F29-C5c): a leading alphanumeric; ".", ".." and "..." are refused
BUSY_TIMEOUT_S = 30.0     # the writer's busy timeout (sqlite3.connect `timeout`)
CLOSE_RETRY_S = 20.0      # T354: at close(), a batch still failing is retried this long, then dropped (counted, logged)
RETRY_MAX_BATCHES = 64    # T354 (F22-E1): failed batches kept for the next tick (up to 64 x 500 ops); past it the oldest is dropped
# T354: SQLite primary result codes of a failure that can pass (busy, locked, I/O, full disk, cannot open, protocol)
TRANSIENT_CODES = {5, 6, 10, 13, 14, 15}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, started TEXT NOT NULL, ended TEXT, device TEXT);
CREATE TABLE IF NOT EXISTS rules(session TEXT NOT NULL, label TEXT NOT NULL, question TEXT, scope TEXT NOT NULL,
                                 added TEXT NOT NULL, removed TEXT);
CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY, session TEXT NOT NULL, t REAL, wall TEXT NOT NULL, rule TEXT NOT NULL,
                                  scope TEXT NOT NULL, person TEXT, p REAL, confirm_p REAL, sentence TEXT, latency_s REAL);
CREATE TABLE IF NOT EXISTS checks(session TEXT NOT NULL, t REAL, person TEXT, rule TEXT, p REAL);
CREATE TABLE IF NOT EXISTS stats(session TEXT NOT NULL, t REAL, fps_in REAL, rtt_ms REAL, window_s REAL);
CREATE TABLE IF NOT EXISTS event_updates(session TEXT NOT NULL, t REAL, rule TEXT NOT NULL, person TEXT, p REAL, wall TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback(aid TEXT PRIMARY KEY, session TEXT, rule_id TEXT, label TEXT,
                                    verdict TEXT NOT NULL CHECK (verdict IN ('true', 'false')), note TEXT, wall REAL);
CREATE INDEX IF NOT EXISTS i_rules ON rules(session);
CREATE INDEX IF NOT EXISTS i_alerts_s ON alerts(session);
CREATE INDEX IF NOT EXISTS i_alerts_w ON alerts(wall);
CREATE INDEX IF NOT EXISTS i_checks ON checks(session);
CREATE INDEX IF NOT EXISTS i_stats ON stats(session);
CREATE INDEX IF NOT EXISTS i_evup_s ON event_updates(session);
CREATE INDEX IF NOT EXISTS i_evup_w ON event_updates(wall);
CREATE INDEX IF NOT EXISTS i_feedback_r ON feedback(rule_id);
CREATE TABLE IF NOT EXISTS clip_views(aid TEXT NOT NULL, wall REAL NOT NULL, viewer TEXT, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS i_clip_views_w ON clip_views(wall);
"""
TABLES = ("sessions", "rules", "alerts", "checks", "stats", "event_updates", "feedback", "clip_views")
CLIP_VIEW_REPEAT_S = 60.0     # UI section 10 (privacy): the same viewer opening the same clip again within this is one view
CLIP_VIEWS_MAX = 500          # the clip-view log route returns at most this many, newest first
VIEWER_RE = re.compile(r"[\x20-\x7e]{1,32}")     # a viewer name: 1-32 printable ASCII characters (as an acknowledgement's `by`)
ALERT_COLS = ("id", "session", "t", "wall", "rule", "scope", "person", "p", "confirm_p", "sentence", "latency_s", "detail", "rule_id",
              "suppressed")
ALERT_KINDS = ("alert", "alert_suppressed")      # item 2: a suppressed alert is stored too (`suppressed` = 1), with its undo
VERDICTS = ("true", "false")
MAX_NOTE_CHARS = 200
RETENTION_EVERY_S = 6 * 3600.0      # the retention pass runs again this often while a session is open
RETENTION_FILE = "retention.json"      # {"keep_days": n}: the Settings page's retention, over configs/history.yaml
KEEP_DAYS_RANGE = (1, 90)              # the retention the Settings page may set
RATE_WAIT_S = 5.0         # `rate` waits this long for the writer thread to commit the rating
# the decision evidence an alert event carries, kept in `alerts.detail` (JSON); the last three come from later decision layers
DETAIL_KEYS = ("p_yes", "attrib_p", "people", "who_label", "ground_status", "source", "unnamed", "sensitivity", "gate", "suppress",
               "who_box", "timing", "capture_to_emit_s",      # latency study L1: the alert's stage times
               "level", "certainty")                          # UI: the alert's level and certainty words, as sent
CONFIRM_KEYS = ("p_x", "p_y", "error")


def alert_detail(ev: dict) -> dict:
    """The decision evidence of an alert event (`loop._emit_alert`): proposer `p_yes`, the confirmer's `p_x`/`p_y`/`error` under
    `confirm`, attribution `attrib_p`, `people`, `who_label`, `ground_status`, `source`, and `sensitivity`/`gate`/`suppress` when given.
    Keys the event lacks are left out; `confirm` is None when the event carries a confirm without any of those keys."""
    out = {k: ev[k] for k in DETAIL_KEYS if ev.get(k) is not None}
    conf = ev.get("confirm")
    if isinstance(conf, dict):
        c = {k: conf[k] for k in CONFIRM_KEYS if conf.get(k) is not None}
        out["confirm"] = c or None
    return out


def consolidate(points: list[dict], gap_s: float, max_event_s: float) -> list[dict]:
    """T300 (VSS: "chunks are not events"): the alerts and `event_update`s of one session -> events, oldest first. A point
    is {"kind": "alert"|"update", "rule", "person", "t", "p", "wall", "id", "question", "sentence"}. Per (rule, person), in time order, a
    point joins the open event while its gap to the event's end is <= `gap_s` and its distance to the event's start is
    <= `max_event_s`; else a new event starts, `split` = "gap" or "outer" (the span limit). A point without a time is its own event.
    An event's `count` is its sightings (alerts + updates, as the loop counts them), `n_alerts` the raw alerts, `alert_id` the
    first alert's (a continuation after "outer" has no alert of its own and shows the thumbnail of the alert before it)."""
    groups: dict[tuple, list[dict]] = {}
    for pt in points:
        who = pt.get("person")
        key_who = who if who is not None else (tuple(sorted(pt["people"])) if pt.get("people") else None)
        groups.setdefault((pt["rule"], key_who), []).append(pt)
    out: list[dict] = []
    for (rule, key_who), pts in groups.items():
        person = key_who if not isinstance(key_who, tuple) else None
        pts.sort(key=lambda x: (x["t"] is None, x["t"] or 0.0, x["kind"] != "alert"))
        cur, last_alert, n_cont = None, None, 0
        for pt in pts:
            t = pt["t"]
            split = None
            if cur is not None:
                if t is None or cur["t_end"] is None or t - cur["t_end"] > gap_s:
                    split = "gap"
                elif t - cur["t_start"] > max_event_s:
                    split = "outer"
                else:
                    cur["t_end"], cur["wall_end"], cur["count"] = max(cur["t_end"], t), max(cur["wall_end"], pt["wall"]), cur["count"] + 1
            if cur is None or split is not None:
                ref = pt if pt["kind"] == "alert" else last_alert
                if pt["kind"] != "alert":
                    n_cont += 1
                aid = ref["id"] if ref is not None else None
                eid = "e-" + (aid or "none") + ("" if pt["kind"] == "alert" else f".{n_cont}")
                cur = {"id": eid, "rule": rule, "person": person, "question": (ref or pt).get("question") or "",
                       "scope": (ref or pt).get("scope") or person or "everyone", "t_start": t, "t_end": t, "wall_start": pt["wall"],
                       "wall_end": pt["wall"], "count": 1, "n_alerts": 0, "peak_p": None, "alert_id": aid, "split": split,
                       "sentence": ref.get("sentence") if ref is not None else None}
                out.append(cur)
            if pt["kind"] == "alert":
                cur["n_alerts"] += 1
                last_alert = pt
                if cur["alert_id"] is None:
                    cur["alert_id"], cur["sentence"] = pt["id"], pt.get("sentence")
            if pt.get("p") is not None:
                cur["peak_p"] = pt["p"] if cur["peak_p"] is None else max(cur["peak_p"], pt["p"])
    out.sort(key=lambda e: (e["wall_start"], e["t_start"] is None, e["t_start"] or 0.0, e["id"]))
    for e in out:
        e["thumb"] = f"/api/history/alerts/{e['alert_id']}/thumb.jpg" if e["alert_id"] else None
    return out


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def thumbnail(jpeg: bytes, width: int = THUMB_W) -> bytes:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a JPEG")
    h = max(1, round(img.shape[0] * width / img.shape[1]))
    small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


def is_transient(e: BaseException) -> bool:
    """T354: a SQLite failure that can pass (the batch is kept and retried): busy, locked, I/O, full disk, cannot open, protocol."""
    if not isinstance(e, sqlite3.OperationalError):
        return False
    code = getattr(e, "sqlite_errorcode", None)
    if code is not None:
        return (code & 0xFF) in TRANSIENT_CODES
    msg = str(e).lower()
    return "locked" in msg or "busy" in msg


class HistoryStore:
    def __init__(self, root, commit: Callable[[], None] | None = None, camera: Callable[[], dict] | None = None,
                 stats_every_s: float = 10.0, commit_every_s: float = 30.0, clock: Callable[[], float] = time.time,
                 memory: bool = False, keep_days: int | None = None, max_inter_alert_gap_s: float | None = None,
                 max_event_s: float | None = None, key: bytes | None = None) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "clips").mkdir(exist_ok=True)
        self.db_path = self.root / "history.sqlite"
        self._key = KF.load_key() if key is None else key
        if self._key is not None:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self._aead = AESGCM(self._key)
        else:
            self._aead = None
        self._envelope = KF.EncryptedSqlite(self.db_path, self._key)
        self.commit, self.camera, self.clock = commit, camera, clock
        self.stats_every_s, self.commit_every_s = stats_every_s, commit_every_s
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._purge_lock = threading.Lock()
        self._active: dict[str, tuple[str, str]] = {}      # label -> (question, scope) of the rules that are on now
        self._alert_ids: dict[tuple, str] = {}             # (rule, t) -> alert id, for the sentence that comes later
        self._n_alert = 0
        self._recent: dict[str, tuple[str, str, str]] = {}      # alert id -> (session, rule_id, label): a rating may come before the row
        self.camera_id = ""      # one camera per container for now; part of `rule_id`
        self._loop = None
        self._buffer = None
        self._closed = False
        self._close_by = math.inf
        self._device: str | None = None
        self.on_clip: Callable[[str], None] | None = None      # T214: called with the alert id once its clip files are written
        cfg = load_cfg()
        self.keep_days = int(keep_days) if keep_days is not None else cfg["keep_days"]      # T243 (C-25)
        if keep_days is None:      # the retention set on the Settings page (`set_keep_days`) wins over the config file
            self.keep_days = self.read_keep_override() or self.keep_days
        self._purge_thread: threading.Thread | None = None
        self.on_keep_days: list[Callable[[int], None]] = []      # called with a new retention (`set_keep_days`)
        self.on_purge: list[Callable[[int], None]] = []          # called after each retention pass (`purge_now`) with keep_days
        self._retention_stop = threading.Event()
        self._gap_s = max_inter_alert_gap_s if max_inter_alert_gap_s is not None else cfg["max_inter_alert_gap_s"]      # T300
        self.max_event_s = float(max_event_s if max_event_s is not None else cfg["max_event_s"])      # T300
        # T243 (C-25): the store's own stats. T354: `retried_batches` (a transient failure, kept for the next tick), `dropped_batches`
        # and `dropped_rows` (past RETRY_MAX_BATCHES, or still failing at close), `skipped_commits` (memory not flushed)
        self.counts = {"failed_rows": 0, "purged_sessions": 0, "purged_clips": 0, "retried_batches": 0, "dropped_batches": 0,
                       "dropped_rows": 0, "skipped_commits": 0}
        db = sqlite3.connect(self._envelope.work_path, timeout=30)
        self._wal(db)      # T354 (F22-2a): an older rollback-journal file is converted here, its rows kept
        with db:
            db.executescript(SCHEMA)
            self._add_anchor_column(db)
            self._add_evidence_columns(db)
            self._add_camera_columns(db)
            self._close_orphans(db)
            self._purge(db)
            self.session_id = self._new_session(db)
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        db.close()
        self._envelope.seal()
        self.started = self.clock()
        self._anchor: int | None = None      # T320: wall ms of loop time 0, fixed once per session (`anchor_ms`)
        self._anchor_lock = threading.Lock()
        self._cams: list[CameraSession] = []      # docs/MULTICAM_DESIGN.md step 4: the sessions of the other cameras (`camera_session`)
        self.memory = None
        if memory:
            from secondlook.watch.memory import MemoryStore
            self.memory = MemoryStore(self.root / "memory.sqlite", clock=clock, key=self._key)
            self.memory.session_id = self.session_id
            self.memory.anchor_ms = self.anchor_ms
        self._thread = threading.Thread(target=self._run, name="history", daemon=True)
        self._thread.start()
        threading.Thread(target=self._retention_timer, name="history-retention", daemon=True).start()

    # ------------------------------------------------------------------ sessions
    @staticmethod
    def _wal(db: sqlite3.Connection) -> None:
        """T354 (F22-2a, https://www.sqlite.org/wal.html): WAL (it persists in the file; readers no longer hold up the writer's COMMIT)
        and synchronous=NORMAL (per connection; in WAL a power cut may lose the last commits, never the file's consistency)."""
        mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            log.warning("history: journal_mode is %s, not wal", mode)
        db.execute("PRAGMA synchronous=NORMAL")

    @staticmethod
    def _add_anchor_column(db: sqlite3.Connection) -> None:
        """T320: `sessions.anchor_ms` (wall ms of the session's loop time 0), added to a file made before it; NULL in old rows."""
        if "anchor_ms" not in {r[1] for r in db.execute("PRAGMA table_info(sessions)")}:
            db.execute("ALTER TABLE sessions ADD COLUMN anchor_ms INTEGER")

    def anchor_ms(self) -> int:
        """T320 (F12): wall ms of loop time 0. Fixed once per session, when the loop is attached (`attach`; or at the first call with a
        loop), as the wall clock minus the loop time at that moment, then reused: a later wall-clock step (NTP) does not move the rows.
        It is stored in `sessions.anchor_ms`, so `memory.rebuild` places the rows where the live store did. Before a loop is attached:
        the store's start (not fixed)."""
        if self._anchor is None and self._loop is not None:
            with self._anchor_lock:
                if self._anchor is None:
                    self._store_anchor(round(self.clock() * 1000 - 1000.0 * self._rel()))
        return self._anchor if self._anchor is not None else round(self.started * 1000)

    def _store_anchor(self, anchor: int) -> None:
        self._anchor = anchor
        try:
            db = sqlite3.connect(self._envelope.work_path, timeout=30)
            try:
                with db:
                    db.execute("UPDATE sessions SET anchor_ms=? WHERE id=?", (anchor, self.session_id))
            finally:
                db.close()
        except sqlite3.Error:      # the live rows keep the anchor; only a rebuild falls back to `sessions.started`
            log.exception("history: the session's anchor was not stored")

    @staticmethod
    def _add_evidence_columns(db: sqlite3.Connection) -> None:
        """`alerts.detail` (the decision evidence, JSON) and `alerts.rule_id` (`plan.rule_id`), added to a file made before them;
        NULL in old rows."""
        have = {r[1] for r in db.execute("PRAGMA table_info(alerts)")}
        for col in ("detail", "rule_id"):
            if col not in have:
                db.execute(f"ALTER TABLE alerts ADD COLUMN {col} TEXT")
        if "suppressed" not in have:      # item 2: 1 for an alert the false-alarm memory held back
            db.execute("ALTER TABLE alerts ADD COLUMN suppressed INTEGER NOT NULL DEFAULT 0")
        db.execute("CREATE INDEX IF NOT EXISTS i_alerts_r ON alerts(rule_id)")

    @staticmethod
    def _add_camera_columns(db: sqlite3.Connection) -> None:
        """docs/MULTICAM_DESIGN.md step 4: `sessions.camera` (the camera key of a session made by `camera_session`) and
        `sessions.camera_name` (its shown name), added to a file made before them; NULL for the primary camera's session and old rows."""
        have = {r[1] for r in db.execute("PRAGMA table_info(sessions)")}
        for col in ("camera", "camera_name"):
            if col not in have:
                db.execute(f"ALTER TABLE sessions ADD COLUMN {col} TEXT")

    @staticmethod
    def _close_orphans(db: sqlite3.Connection) -> None:
        """A session left open by a crash ends at its last recorded stats row (or its start)."""
        for sid, started in db.execute("SELECT id, started FROM sessions WHERE ended IS NULL").fetchall():
            last = db.execute("SELECT MAX(t) FROM stats WHERE session=?", (sid,)).fetchone()[0] or 0.0
            t0 = dt.datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
            db.execute("UPDATE sessions SET ended=? WHERE id=?", (iso(t0 + last), sid))

    def _live_sessions(self) -> set[str]:
        """The sessions being written now (this store's and every camera's); empty before the first one is made."""
        sid = getattr(self, "session_id", None)
        return ({sid} if sid else set()) | {c.session_id for c in list(getattr(self, "_cams", []))}

    def _purge(self, db: sqlite3.Connection) -> None:
        """T243 (C-25): the retention pass (at start-up, every RETENTION_EVERY_S, and when the retention is lowered). Every alert whose
        wall time is more than `keep_days` ago loses its clip (the 8 frames and the thumbnail), whatever session it is in; a session that
        ended (not a live one) and started before the cutoff also loses its person-check and stats rows and its clip folder. The session,
        rule and alert rows stay (small: the History list and Analytics keep their counts; such an alert has no picture any more)."""
        cutoff = iso(self.clock() - self.keep_days * 86400)
        import shutil
        db.execute("DELETE FROM clip_views WHERE wall < ?", (self.clock() - self.keep_days * 86400,))     # the clip-view log too
        live = self._live_sessions()
        n_clips = 0
        for aid, sid in db.execute("SELECT id, session FROM alerts WHERE wall < ?", (cutoff,)).fetchall():
            d = self.root / "clips" / sid / aid
            if SAFE_ID.fullmatch(sid) and SAFE_ID.fullmatch(aid) and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
                n_clips += 1
        old = [sid for (sid,) in db.execute("SELECT id FROM sessions WHERE started < ?", (cutoff,)) if sid not in live]
        for sid in old:
            d = self.root / "clips" / sid
            if SAFE_ID.fullmatch(sid) and d.is_dir():
                n_clips += sum(1 for p in d.iterdir() if p.is_dir())
                shutil.rmtree(d, ignore_errors=True)
            db.execute("DELETE FROM checks WHERE session=?", (sid,))
            db.execute("DELETE FROM stats WHERE session=?", (sid,))
        self.counts["purged_clips"] += n_clips
        self.counts["purged_sessions"] = len(old)
        if old or n_clips:
            log.info("history: retention %d days: %d old session(s), %d clip(s) cleared", self.keep_days, len(old), n_clips)

    def read_keep_override(self) -> int | None:
        """The retention stored by `set_keep_days` (`<root>/retention.json`), or None when absent or not valid."""
        try:
            n = json.loads((self.root / RETENTION_FILE).read_text()).get("keep_days")
        except (OSError, ValueError, AttributeError):
            return None
        lo, hi = KEEP_DAYS_RANGE
        return n if isinstance(n, int) and not isinstance(n, bool) and lo <= n <= hi else None

    def set_keep_days(self, n: int) -> dict:
        """Store a new retention (days, KEEP_DAYS_RANGE) under the history root; it holds across restarts. A value lower than before
        also runs the retention pass now, in a background thread (`purge_now`). -> {"keep_days", "purging"}."""
        lo, hi = KEEP_DAYS_RANGE
        if not isinstance(n, int) or isinstance(n, bool) or not lo <= n <= hi:
            raise ValueError(f"keep_days must be a whole number from {lo} to {hi}")
        path = self.root / RETENTION_FILE
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"keep_days": n}))
        os.replace(tmp, path)
        lowered = n < self.keep_days
        self.keep_days = n
        for fn in list(self.on_keep_days):      # the asker's search floor and the other stores' timers follow
            try:
                fn(n)
            except Exception:
                log.exception("history: a retention listener failed")
        if lowered:
            self._purge_thread = threading.Thread(target=self.purge_now, name="history-purge", daemon=True)
            self._purge_thread.start()
        else:
            self._commit_volume()
        return {"keep_days": n, "purging": lowered}

    def purge_now(self) -> None:
        """The retention pass (`_purge`) on a connection of its own, then the memory store's (`MemoryStore.purge`) and every
        `on_purge` listener (`fn(keep_days)`: the notifier's rows, the false-alarm bank, the picture and digest caches), then a seal
        and a Volume commit."""
        with self._purge_lock:
            try:
                db = sqlite3.connect(self._envelope.work_path, timeout=BUSY_TIMEOUT_S)
                try:
                    with db:
                        self._purge(db)
                    if self.memory is not None:
                        try:
                            self.memory.purge(self.keep_days)
                        except Exception:
                            log.exception("history: memory retention failed")
                    for fn in list(self.on_purge):
                        try:
                            fn(self.keep_days)
                        except Exception:
                            log.exception("history: a retention listener failed")
                    self._do_commit(db)
                finally:
                    db.close()
            except Exception:
                log.exception("history: retention pass failed")

    def _retention_timer(self) -> None:
        """The retention pass every RETENTION_EVERY_S while the store is open (a long session ages past the retention too)."""
        while not self._retention_stop.wait(RETENTION_EVERY_S):
            if self._closed:
                return
            self.purge_now()

    def _new_session(self, db: sqlite3.Connection, camera: str | None = None, camera_name: str | None = None) -> str:
        base = "s" + time.strftime("%Y%m%d-%H%M%S", time.gmtime(self.clock()))
        sid, n = base, 1
        while db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
            n += 1
            sid = f"{base}-{n}"
        if camera is None:
            db.execute("INSERT INTO sessions(id, started, ended, device) VALUES(?,?,NULL,NULL)", (sid, iso(self.clock())))
        else:
            db.execute("INSERT INTO sessions(id, started, ended, device, camera, camera_name) VALUES(?,?,NULL,NULL,?,?)",
                       (sid, iso(self.clock()), camera, camera_name))
        return sid

    def camera_session(self, key: str, name: str | None = None) -> CameraSession:
        """docs/MULTICAM_DESIGN.md step 4: the session of one more camera in this store (`sessions.camera` = `key`, `camera_name` =
        `name`). It has its own buffer, loop, rules, alert counter, stats and anchor (`CameraSession.attach`), and shares this store's
        writer thread, database file, encryption seal, clips folder and memory store. Its alert ids carry its own session id, so they
        never collide with another camera's. A key is used once per store."""
        if not isinstance(key, str) or not SAFE_ID.fullmatch(key):
            raise ValueError(f"camera key {key!r}: letters, digits, '_', '.', '-'")
        if any(c.camera_key == key for c in self._cams):
            raise ValueError(f"camera key {key!r} has a session already")
        db = sqlite3.connect(self._envelope.work_path, timeout=BUSY_TIMEOUT_S)
        try:
            with db:
                sid = self._new_session(db, key, name)
        finally:
            db.close()
        cs = CameraSession(self, sid, key, name)
        self._cams.append(cs)
        return cs

    def camera_sessions(self) -> list[CameraSession]:
        """The sessions made by `camera_session`, in the order made."""
        return list(self._cams)

    def rename_camera(self, key: str, name: str | None) -> bool:
        """The shown name of camera `key` ("" = the primary camera) in its current session, written by the writer thread. -> False for
        an unknown key."""
        sid = self.session_id if key == self.camera_id else next((c.session_id for c in self._cams if c.camera_key == key), None)
        if sid is None:
            return False
        self._q.put(("camera_name", (sid, name)))
        return True

    def gap_s(self) -> float:
        """T300: the largest gap that keeps two sightings of a rule in one event: the setting, else the loop's own `event_gap_s`
        (so the history groups as the loop does), else loop.EVENT_GAP_S."""
        if self._gap_s is not None:
            return float(self._gap_s)
        g = getattr(self._loop, "event_gap_s", None)
        if isinstance(g, int | float) and not isinstance(g, bool) and g > 0:
            return float(g)
        from secondlook.watch.loop import EVENT_GAP_S
        return float(EVENT_GAP_S)

    def _rel(self) -> float:
        """Seconds of loop time now (the `t` of the events); the store's own age when there is no loop (tests)."""
        rel = getattr(self._loop, "_rel", None)
        return rel() if callable(rel) else self.clock() - self.started

    # ------------------------------------------------------------------ events in
    def attach(self, hub, buffer, loop) -> None:
        """Take the events of `loop` (a tee on `loop.emit`; the hub still gets every event, alerts completed with the
        fields the dashboard needs), the frames of alert windows from `buffer`, and the rules on now from `loop`."""
        self._buffer, self._loop = buffer, loop
        self._hub = hub
        self.anchor_ms()      # T320: fixed at the loop's start, reused for the whole session
        if self.memory is not None:      # T306: the buffer's frame times are the loop clock; loop time is that minus loop.t0
            self._bind_memory()
        try:
            watch = loop.state()["watch"]
        except Exception:  # noqa: BLE001 - the rules are learnt from the next instruction instead
            watch = []
        self.sync_rules(watch)
        original = loop.emit

        def tee(ev: dict) -> None:
            # T267 (C4, W41): the alert gets its id and fields first (cheap), the hub hands it to the sockets and the speaking page,
            # then the history takes the event (a queue put; the frames are picked and the rows written by the "history" thread)
            prepared = None
            try:
                prepared = self.prepare(ev)
            except Exception:    # history must never stop the loop
                log.exception("history: event not prepared")
            try:
                original(ev)
            finally:
                try:
                    self.record(ev, prepared)
                except Exception:
                    log.exception("history: event not recorded")

        loop.emit = tee

    def _bind_memory(self) -> None:
        """T306: the memory store's loop clock is this session's loop."""
        self.memory.loop_t0 = lambda: float(getattr(self._loop, "t0", 0.0) or 0.0)

    def on_event(self, ev: dict) -> None:
        """`prepare` and `record` at once (callers without the tee)."""
        self.record(ev, self.prepare(ev))

    def prepare(self, ev: dict):
        """T267 (C4): what must happen before the event reaches the sockets, in the emitting thread: an alert gets its id and the
        dashboard's fields (no file, no frame). -> what `record` needs (the alert's row), else None."""
        if ev.get("type") in ALERT_KINDS:
            return self._alert_fields(ev)
        return None

    def record(self, ev: dict, prepared=None) -> None:
        """T267 (C4): the event into the history, after the sockets: queue puts only (the "history" thread picks the alert's frames and
        writes the rows, in the order of the events)."""
        kind = ev.get("type")
        if kind in ALERT_KINDS:
            self._alert_record(ev, prepared if prepared is not None else self._alert_fields(ev))
        elif kind == "alert_sentence":
            for label in ev.get("labels", []):
                aid = self._alert_ids.get((label, ev.get("t")))
                if aid and ev.get("sentence"):
                    self._q.put(("sentence", (aid, ev["sentence"])))
        elif kind == "event_update":      # T300: the action of an alerted rule goes on: one more sighting of its event
            self._q.put(("event_update", (self.session_id, ev.get("t"), ev.get("label") or ev.get("rule") or "", ev.get("person"),
                                          ev.get("p_yes"), iso(self.clock()))))
        elif kind == "person_check":
            self._q.put(("check", (self.session_id,ev.get("t"), ev.get("person"), ev.get("rule"), ev.get("p_yes"))))
            if self.memory is not None:
                self.memory.observe_check(session=self.session_id, person=ev.get("person"), rule=ev.get("rule") or "", p_yes=ev.get("p_yes"),
                                          t=ev.get("t"))
        elif kind == "instruction":
            qs = ev.get("questions") or {}
            with self._lock:
                known = dict(self._active)
            self.sync_rules([{"label": lb, "question": qs.get(lb, ""),
                              "scope": known[lb][1] if lb in known else ev.get("scope", "everyone")}
                             for lb in ev.get("labels", [])])
        elif kind == "rule_removed":
            self._remove_rule(ev.get("label"))

    def sync_rules(self, watch: list[dict]) -> None:
        """Make the recorded rules equal `watch` (`loop.state()["watch"]` form): new labels are added, missing ones removed."""
        now = iso(self.clock())
        want = {w["label"]: (w.get("question", ""), w.get("scope", "everyone")) for w in watch}
        with self._lock:
            gone = [lb for lb in self._active if lb not in want]
            new = [lb for lb in want if lb not in self._active]
            for lb in gone:
                del self._active[lb]
            for lb in new:
                self._active[lb] = want[lb]
        for lb in gone:
            self._q.put(("rule_off", (self.session_id, lb, now)))
        for lb in new:
            self._q.put(("rule_on", (self.session_id,lb, want[lb][0], want[lb][1], now)))

    def _remove_rule(self, label: str | None) -> None:
        if label is None:
            return
        with self._lock:
            if self._active.pop(label, None) is None:
                return
        self._q.put(("rule_off", (self.session_id, label,iso(self.clock()))))

    def _alert_fields(self, ev: dict) -> tuple:
        """The alert's id and the dashboard's fields (into `ev`) -> its row."""
        label = ev.get("rule") or ev.get("label") or ""
        with self._lock:
            self._n_alert += 1
            aid = f"{self.session_id}-a{self._n_alert}"
            question, rscope = self._active.get(label, ("", "everyone"))
            self._alert_ids[(label, ev.get("t"))] = aid
            if len(self._alert_ids) > 64:
                self._alert_ids.pop(next(iter(self._alert_ids)))
        rid = make_rule_id(ev.get("question") or question or label, rscope, self.camera_id)
        with self._lock:
            self._recent[aid] = (self.session_id, rid, label)
            if len(self._recent) > 256:
                self._recent.pop(next(iter(self._recent)))
        person = ev.get("person")
        scope = ev.get("scope") or person or rscope
        p = ev.get("p") if ev.get("p") is not None else ev.get("p_yes")
        conf = ev.get("confirm") or {}
        cp = conf.get("p") if conf.get("p") is not None else conf.get("p_x")
        lat = ev.get("latency_s")
        if lat is None and ev.get("t_emit") is not None and ev.get("t_window_end") is not None:
            lat = round(ev["t_emit"] - ev["t_window_end"], 3)
        wall = ev.get("wall") or iso(self.clock())
        suppressed = ev.get("type") == "alert_suppressed"
        try:
            detail = json.dumps({**alert_detail(ev), **({"suppressed": True} if suppressed else {})}, default=str)
        except (TypeError, ValueError):      # evidence that cannot be written must not lose the alert
            log.exception("history: alert detail not encoded")
            detail = None
        ev.update(id=aid, wall=wall, rule=label, question=ev.get("question") or question, scope=scope, person=person,
                  p=p, latency_s=lat, thumb=f"/api/history/alerts/{aid}/thumb.jpg", rule_id=rid)
        if ev.get("confirm") is not None and "p" not in conf and cp is not None:
            ev["confirm"] = {**conf, "p": cp}
        return (aid, self.session_id,ev.get("t"), wall, label, scope, person, p, cp, ev.get("sentence"), lat, detail, rid,
                1 if suppressed else 0)

    def _alert_record(self, ev: dict, row: tuple) -> None:
        aid, label, person, p, cp = row[0], row[4], row[6], row[7], row[8]
        self._q.put(("alert_frames", (row, ev.get("t"), self)))      # T267 (C4): `buffer.pick` in the history thread (step 4: of `self`)
        if self.memory is not None and not (len(row) > 13 and row[13]):      # a suppressed alert is not a memory of the person
            self.memory.observe_alert(session=self.session_id, alert_id=aid, label=label, person=person, t=ev.get("t"),
                                      confidence=cp if cp is not None else p, clip=f"clips/{self.session_id}/{aid}")

    def _window_frames(self, end: float | None) -> list[bytes]:
        if self._buffer is None or self._loop is None or end is None:
            return []
        t0 = self._loop.t0
        lo = max(0.0, end - WINDOW_S)
        want = [t0 + lo + (end - lo) * i / (N_FRAMES - 1) for i in range(N_FRAMES)]
        try:
            return list(self._buffer.pick(want))
        except Exception:    # an alert without frames is still an alert
            log.exception("history: no frames for the alert window")
            return []

    # ------------------------------------------------------------------ writer thread
    def _write_batch(self, db: sqlite3.Connection, batch: list) -> None:
        """T243 (C-25): one transaction per batch, one SAVEPOINT per row: a row that fails is rolled back alone and counted
        (`counts["failed_rows"]`); the other rows of the batch, alerts included, are kept. An alert row that fails takes its clip with it."""
        db.execute("BEGIN IMMEDIATE")      # T354: the write lock first, so a busy database fails the batch before any row
        try:
            for op in batch:
                kind, payload = op[0], op[1]
                db.execute("SAVEPOINT row")
                try:
                    self._apply(db, kind, payload)
                    db.execute("RELEASE row")
                except Exception as e:      # one bad row must not lose the batch
                    if is_transient(e):      # T354: the database, not the row: the whole batch is retried
                        raise
                    db.execute("ROLLBACK TO row")
                    db.execute("RELEASE row")
                    self.counts["failed_rows"] += 1
                    log.exception("history: a %s row failed (%d so far); the others are kept", kind, self.counts["failed_rows"])
                    if kind == "alert":
                        import shutil
                        d = self.root / "clips" / payload[0][1] / payload[0][0]
                        shutil.rmtree(d, ignore_errors=True)
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise

    def _run(self) -> None:
        db = sqlite3.connect(self._envelope.work_path, timeout=BUSY_TIMEOUT_S, isolation_level=None)      # T243: transactions by hand
        self._wal(db)      # T354: synchronous is per connection
        mono = time.monotonic
        next_stats = mono() + self.stats_every_s
        next_commit = mono() + self.commit_every_s
        dirty = False
        pending: list[list] = []      # T354 (F22-E1): batches not written yet, oldest first (a transient failure keeps them here)
        while True:
            batch = []
            try:
                batch.append(self._q.get(timeout=0.2))
                while len(batch) < 500:
                    batch.append(self._q.get_nowait())
            except queue.Empty:
                pass
            drained = self._closed and self._q.empty() and not batch
            if self._loop is not None and mono() >= next_stats and not drained:
                next_stats = mono() + self.stats_every_s
                batch.append(("stats", None))
                batch += [("stats", c) for c in list(self._cams) if c._loop is not None]      # step 4: each camera's own row
            batch = [self._with_frames(op) for op in batch]
            if batch:
                pending.append(batch)
            wrote = self._write_pending(db, pending)
            while len(pending) > RETRY_MAX_BATCHES:      # never silent: counted and logged
                self._drop(pending.pop(0), "the retry list is full")
            if drained and pending and mono() >= self._close_by:
                while pending:
                    self._drop(pending.pop(0), "still failing at close")
            stop = drained and not pending
            dirty = dirty or wrote
            if dirty and mono() >= next_commit:
                if self._do_commit(db):
                    dirty = False
                next_commit = mono() + self.commit_every_s
            if stop:
                try:
                    for sid in [self.session_id, *(c.session_id for c in list(self._cams))]:
                        db.execute("UPDATE sessions SET ended=? WHERE id=?", (iso(self.clock()), sid))      # autocommit
                except sqlite3.Error:
                    log.exception("history: the session's end was not written")
                self._do_commit(db)
                db.close()
                return

    def _write_pending(self, db: sqlite3.Connection, pending: list[list]) -> bool:
        """T354 (F22-E1): write the pending batches oldest first. A transient SQLite failure (`is_transient`: database is locked, busy,
        I/O, full disk) rolls the batch back whole and keeps it, with every later batch, for the next tick: in order, no row twice.
        Another failure drops the batch, counted and logged. -> True when a batch was written."""
        wrote = False
        while pending:
            batch = pending[0]
            try:
                self._write_batch(db, batch)
            except Exception as e:    # keep the thread alive (the database itself failed: locked, full disk)
                if is_transient(e):
                    self.counts["retried_batches"] += 1
                    log.warning("history: batch of %d op(s) failed (%s); kept for the next tick (%d batch(es) pending)",
                                len(batch), e, len(pending))
                    return wrote
                log.exception("history: batch failed")
                self._drop(pending.pop(0), "not transient")
                continue
            pending.pop(0)
            wrote = True
            self._done(batch)
        return wrote

    def _drop(self, batch: list, why: str) -> None:
        n = sum(1 for op in batch if op[0] != "stats")
        self.counts["dropped_batches"] += 1
        self.counts["dropped_rows"] += n
        log.error("history: a batch of %d row(s) dropped (%s); %d batch(es), %d row(s) dropped so far", n, why,
                  self.counts["dropped_batches"], self.counts["dropped_rows"])
        self._done(batch)

    def _done(self, batch: list) -> None:
        for op in batch:
            if op[0] != "stats":
                self._q.task_done()
            if len(op) > 2 and op[2] is not None:      # a caller waits for this op (`rate`)
                op[2].set()

    def _with_frames(self, op: tuple) -> tuple:
        """T267 (C4): an alert queued by `record` gets the frames of its window here, in the history thread."""
        if op[0] != "alert_frames":
            return op
        row, end, src = op[1]
        return ("alert", (row, src._window_frames(end)))

    def _do_commit(self, db: sqlite3.Connection | None = None) -> bool:
        """The Volume commit. T354: not while `memory.flush` returns False (F24-4: a memory batch still in flight or failing; the next
        tick tries again); before it, `wal_checkpoint(TRUNCATE)` on the writer connection `db`, so the Volume holds one self-contained
        `history.sqlite` with no -wal content outstanding (as keyframes.py does). -> False when the commit was skipped."""
        if self.memory is not None and not self.memory.flush(5.0):      # the Volume holds a memory file with no batch in flight
            self.counts["skipped_commits"] += 1
            log.warning("history: memory not flushed; volume commit skipped (%d so far)", self.counts["skipped_commits"])
            return False
        if db is not None:
            try:
                db.execute("PRAGMA busy_timeout=2000")      # a long reader holds the checkpoint 2 s at most, not the writer's 30 s
                try:
                    busy = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
                finally:
                    db.execute(f"PRAGMA busy_timeout={round(BUSY_TIMEOUT_S * 1000)}")
                if busy:
                    log.warning("history: wal checkpoint incomplete (a reader is still open); the -wal file goes with the commit")
            except sqlite3.Error:
                log.exception("history: wal checkpoint failed")
        self._envelope.seal()
        self._commit_volume()
        return True

    def _commit_volume(self) -> None:
        if self.commit is not None:
            try:
                self.commit()
            except Exception:
                log.exception("history: volume commit failed")

    def _apply(self, db: sqlite3.Connection, kind: str, payload) -> None:
        if kind == "alert":
            row, frames = payload
            self._write_clip(row[1], row[0], frames)
            if frames and self._aead is not None and self.on_clip is not None:
                try:
                    self.on_clip(row[0])
                except Exception:      # a listener must not stop the history writer
                    log.exception("history: on_clip listener failed")
            db.execute(f"INSERT OR REPLACE INTO alerts({', '.join(ALERT_COLS)}) VALUES({', '.join('?' * len(ALERT_COLS))})", row)
        elif kind == "clip_view":
            db.execute("INSERT INTO clip_views(aid, wall, viewer, kind) VALUES(?,?,?,?)", payload)
        elif kind == "feedback":
            db.execute("INSERT INTO feedback(aid, session, rule_id, label, verdict, note, wall) VALUES(?,?,?,?,?,?,?) "
                       "ON CONFLICT(aid) DO UPDATE SET verdict=excluded.verdict, note=excluded.note, wall=excluded.wall, "
                       "rule_id=COALESCE(excluded.rule_id, feedback.rule_id), label=excluded.label", payload)
        elif kind == "sentence":
            db.execute("UPDATE alerts SET sentence=? WHERE id=?", (payload[1], payload[0]))
        elif kind == "check":
            db.execute("INSERT INTO checks VALUES(?,?,?,?,?)", payload)
        elif kind == "event_update":
            db.execute("INSERT INTO event_updates VALUES(?,?,?,?,?,?)", payload)
        elif kind == "rule_on":
            db.execute("INSERT INTO rules VALUES(?,?,?,?,?,NULL)", payload)
        elif kind == "rule_off":
            sid, label, when = payload
            db.execute("UPDATE rules SET removed=? WHERE session=? AND label=? AND removed IS NULL", (when, sid, label))
        elif kind == "stats":
            (payload if payload is not None else self)._write_stats(db)      # step 4: a camera session writes its own row
        elif kind == "camera_name":
            db.execute("UPDATE sessions SET camera_name=? WHERE id=?", (payload[1], payload[0]))

    def _write_stats(self, db: sqlite3.Connection) -> None:
        cam: dict = {}
        if self.camera is not None:
            try:
                cam = self.camera() or {}
            except Exception:  # noqa: BLE001
                cam = {}
        secs = [w["seconds"] for w in list(getattr(self._loop, "windows", []))[-20:] if "seconds" in w]
        win = round(sorted(secs)[len(secs) // 2], 3) if secs else None
        db.execute("INSERT INTO stats VALUES(?,?,?,?,?)",
                   (self.session_id, round(self.clock() - self.started, 1), cam.get("fps_in"), cam.get("rtt_ms"), win))
        if cam.get("device") and cam["device"] != self._device:
            self._device = cam["device"]
            db.execute("UPDATE sessions SET device=? WHERE id=?", (self._device, self.session_id))

    def _write_clip(self, session: str, aid: str, frames: list[bytes]) -> None:
        if not frames or self._aead is None:
            return
        d = self.root / "clips" / session / aid
        d.mkdir(parents=True, exist_ok=True)
        for k, j in enumerate(frames):
            nonce = os.urandom(KF.NONCE_BYTES)
            (d / f"{k}.jpg").write_bytes(nonce + self._aead.encrypt(nonce, j, f"{session}:{aid}:{k}".encode()))
        try:
            thumb = thumbnail(frames[-1])
            nonce = os.urandom(KF.NONCE_BYTES)
            (d / "thumb.jpg").write_bytes(nonce + self._aead.encrypt(nonce, thumb, f"{session}:{aid}:thumb".encode()))
        except Exception:    # the frames are kept; the thumb route falls back to the last frame
            log.exception("history: no thumbnail")

    def flush(self) -> None:
        """Wait until every queued event is written (tests, shutdown)."""
        self._q.join()
        if self._key is not None:
            try:
                db = sqlite3.connect(self._envelope.work_path, timeout=10)
                try:
                    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    db.close()
            except sqlite3.Error:
                log.exception("history: flush checkpoint failed")
            self._envelope.seal()

    def close(self) -> None:
        """Write what is queued, end the session, commit the Volume. T354 (F24-4, F31 B8): with a memory store, the Volume is committed
        once more after `memory.close()` has written its last batch (the writer thread's last commit may come before it)."""
        if self._closed:
            return
        self._close_by = time.monotonic() + CLOSE_RETRY_S      # T354: pending batches are retried until then
        self._closed = True
        self._retention_stop.set()
        self._thread.join(timeout=30)
        if self.memory is not None:
            self.memory.close()
            self._commit_volume()
        self._envelope.seal()
        self._envelope.cleanup()

    # ------------------------------------------------------------------ reads (shapes of the dashboard mock)
    @contextlib.contextmanager
    def _ro(self):
        with self._envelope.read_path() as path:
            db = sqlite3.connect(path, timeout=10)
            db.row_factory = sqlite3.Row
            try:
                yield db
            finally:
                db.close()

    def _alert_dict(self, r: sqlite3.Row, question: str) -> dict:
        keys = r.keys()
        rating = None
        if "fv" in keys and r["fv"] is not None:
            rating = {"verdict": r["fv"], "note": r["fnote"]}
        return {"type": "alert", "id": r["id"], "t": r["t"], "wall": r["wall"], "rule": r["rule"], "question": question,
                "scope": r["scope"], "person": r["person"], "p": r["p"],
                "confirm": None if r["confirm_p"] is None else {"p": r["confirm_p"]}, "sentence": r["sentence"],
                "latency_s": r["latency_s"], "thumb": f"/api/history/alerts/{r['id']}/thumb.jpg",
                "rule_id": r["rule_id"] if "rule_id" in keys else None, "rating": rating, **self._suppress_fields(r, keys),
                **self._level_fields(r, keys)}

    @staticmethod
    def _level_fields(r: sqlite3.Row, keys) -> dict:
        """The `level` ("urgent" / "notice") and `certainty` ({key, words, check}) the alert was sent with, from `alerts.detail`
        ({} for a row stored before they were kept: the page derives them then)."""
        raw = r["detail"] if "detail" in keys else None
        if not raw or ('"level"' not in raw and '"certainty"' not in raw):
            return {}
        try:
            d = json.loads(raw)
        except ValueError:
            return {}
        if not isinstance(d, dict):
            return {}
        out = {}
        if d.get("level") in ("urgent", "notice"):
            out["level"] = d["level"]
        if isinstance(d.get("certainty"), dict):
            out["certainty"] = d["certainty"]
        return out

    @staticmethod
    def _suppress_fields(r: sqlite3.Row, keys) -> dict:
        """Item 2: `suppressed` and the false-alarm memory's `suppress` note of a stored alert ({} for an older row or no note)."""
        out = {"suppressed": True} if "suppressed" in keys and r["suppressed"] else {}
        raw = r["detail"] if "detail" in keys else None
        if raw and '"suppress"' in raw:
            try:
                sup = json.loads(raw).get("suppress")
            except (ValueError, AttributeError):
                sup = None
            if isinstance(sup, dict):
                out["suppress"] = sup
        return out

    # the alert's rating, next to `a.*`
    _F = "(SELECT verdict FROM feedback WHERE aid=a.id) fv, (SELECT note FROM feedback WHERE aid=a.id) fnote"

    _Q = ("COALESCE((SELECT question FROM rules WHERE session=a.session AND label=a.rule ORDER BY added DESC, rowid DESC "
          "LIMIT 1), '')")

    @staticmethod
    def _points(alerts, updates) -> list[dict]:
        """T300: alert rows (with `q`, the question) and event_update rows -> the points `consolidate` takes."""
        pts = [{"kind": "alert", "rule": r["rule"], "person": r["person"], "t": r["t"], "p": r["p"], "wall": r["wall"], "id": r["id"],
                "question": r["q"], "scope": r["scope"], "sentence": r["sentence"], "session": r["session"]} for r in alerts
               if not ("suppressed" in r.keys() and r["suppressed"])]  # noqa: SIM118 - item 2: a suppressed alert is no event (Row `in` reads values)
        pts += [{"kind": "update", "rule": r["rule"], "person": r["person"], "t": r["t"], "p": r["p"], "wall": r["wall"],
                 "id": None, "session": r["session"]} for r in updates]
        return pts

    def _events(self, alerts, updates) -> list[dict]:
        """T300: the events of the rows given, newest first (grouped per session: the loop's `t` restarts with each session)."""
        by: dict[str, list[dict]] = {}
        for pt in self._points(alerts, updates):
            by.setdefault(pt["session"], []).append(pt)
        gap, out = self.gap_s(), []
        for sid, pts in by.items():
            for e in consolidate(pts, gap, self.max_event_s):
                out.append({**e, "session": sid})
        out.sort(key=lambda e: (e["wall_start"], e["t_start"] is None, e["t_start"] or 0.0, e["id"]), reverse=True)
        return out

    def sessions(self) -> dict:
        """T243 (C-28): a session with no alert, no rule and no camera (an idle container start) is not listed; the current one is."""
        current = [self.session_id, *(c.session_id for c in list(self._cams))]      # step 4: every camera's current session is listed
        with self._ro() as db:
            rows = db.execute("SELECT s.*, (SELECT COUNT(*) FROM alerts WHERE session=s.id AND suppressed=0) n "
                              f"FROM sessions s WHERE s.id IN ({', '.join('?' * len(current))}) OR s.device IS NOT NULL "
                              "OR EXISTS(SELECT 1 FROM alerts WHERE session=s.id) "
                              "OR EXISTS(SELECT 1 FROM rules WHERE session=s.id) ORDER BY s.rowid DESC", current).fetchall()
        return {"sessions": [{"id": r["id"], "started": r["started"], "ended": r["ended"], "device": r["device"],
                              "n_alerts": r["n"], **self._camera_of(r)} for r in rows]}

    def forget_person(self, person_ids: list[str]) -> list[str]:
        """Item 11 forget: for each person id "P2@<session>", the alerts of that person in that session lose their clip (frames and
        thumbnail), person, sentence and evidence; their person-check and event-update rows are deleted. -> the alert ids touched."""
        import shutil
        self.flush()
        aids: list[str] = []
        with self._purge_lock:
            db = sqlite3.connect(self._envelope.work_path, timeout=BUSY_TIMEOUT_S)
            try:
                with db:
                    for pid in person_ids:
                        label, _, sid = str(pid).partition("@")
                        if not label or not sid:
                            continue
                        got = [r[0] for r in db.execute("SELECT id FROM alerts WHERE session=? AND person=?", (sid, label))]
                        for aid in got:
                            d = self.root / "clips" / sid / aid
                            if SAFE_ID.fullmatch(sid) and SAFE_ID.fullmatch(aid) and d.is_dir():
                                shutil.rmtree(d, ignore_errors=True)
                        db.execute("UPDATE alerts SET person=NULL, sentence=NULL, detail=NULL, "
                                   "scope=CASE WHEN scope=? THEN 'someone' ELSE scope END WHERE session=? AND person=?", (label, sid, label))
                        db.execute("DELETE FROM checks WHERE session=? AND person=?", (sid, label))
                        db.execute("DELETE FROM event_updates WHERE session=? AND person=?", (sid, label))
                        db.executemany("DELETE FROM clip_views WHERE aid=?", [(a,) for a in got])
                        aids += got
                self._do_commit(db)
            finally:
                db.close()
        return aids

    def camera_session_ids(self, key: str, lo_s: float | None = None, hi_s: float | None = None) -> list[str]:
        """The sessions of camera `key` ("" = the primary camera: `sessions.camera` NULL; else the key `camera_session` was given)
        that overlap [lo_s, hi_s] (epoch seconds; an open session runs to now). R3 item 8: a routine counts its own camera only."""
        hi_iso = iso(hi_s) if hi_s is not None else None
        lo_iso = iso(lo_s) if lo_s is not None else None
        with self._ro() as db:
            has_cam = "camera" in [c[1] for c in db.execute("PRAGMA table_info(sessions)")]
            where = ("camera IS NULL" if not key else "camera = ?") if has_cam else ("1" if not key else "0")
            args: list = [key] if key and has_cam else []
            if hi_iso is not None:
                where += " AND started <= ?"
                args.append(hi_iso)
            if lo_iso is not None:
                where += " AND (ended IS NULL OR ended >= ?)"
                args.append(lo_iso)
            return [r[0] for r in db.execute(f"SELECT id FROM sessions WHERE {where} ORDER BY rowid", args)]

    @staticmethod
    def _camera_of(r: sqlite3.Row) -> dict:
        """step 4: {"camera": key, "camera_name": name} of a camera session, or of the primary camera's session once it was renamed
        (key None); {} for the primary camera's session never renamed, and old rows."""
        keys = r.keys()
        name = r["camera_name"] if "camera_name" in keys else None
        if ("camera" not in keys or r["camera"] is None) and name is None:
            return {}
        return {"camera": r["camera"], "camera_name": name}

    def session(self, sid: str) -> dict | None:
        with self._ro() as db:
            s = db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if s is None:
                return None
            rules = db.execute("SELECT label, question, scope, added, removed FROM rules WHERE session=? ORDER BY rowid",
                               (sid,)).fetchall()
            stats = db.execute("SELECT t, fps_in, rtt_ms, window_s FROM stats WHERE session=? ORDER BY rowid", (sid,)).fetchall()
            alerts = db.execute(f"SELECT a.*, {self._Q} q, {self._F} FROM alerts a WHERE session=? ORDER BY wall DESC, rowid DESC",
                                (sid,)).fetchall()
            ups = db.execute("SELECT * FROM event_updates WHERE session=?", (sid,)).fetchall()
        events = self._events(alerts, ups)      # T300: an old session (no event_updates) has the events of its alerts alone
        return {"id": s["id"], "started": s["started"], "ended": s["ended"], "device": s["device"], **self._camera_of(s),
                "n_alerts": len(alerts), "n_events": len(events), "rules": [dict(r) for r in rules], "stats": [dict(r) for r in stats],
                "alerts": [self._alert_dict(r, r["q"]) for r in alerts], "events": [self._event_out(e) for e in events]}

    @staticmethod
    def _event_out(e: dict) -> dict:
        keep = ("id", "rule", "question", "scope", "person", "t_start", "t_end", "wall_start", "wall_end", "count", "n_alerts", "peak_p",
                "alert_id", "thumb", "split", "sentence")
        return {k: e[k] for k in keep}

    def alert(self, aid: str) -> dict | None:
        with self._ro() as db:
            r = db.execute(f"SELECT a.*, {self._Q} q, {self._F} FROM alerts a WHERE id=?", (aid,)).fetchone()
            fb = db.execute("SELECT verdict, note, wall FROM feedback WHERE aid=?", (aid,)).fetchone() if r is not None else None
        if r is None:
            return None
        n = len(list((self.root / "clips" / r["session"] / aid).glob("[0-9]*.jpg")))
        detail = None
        if r["detail"]:
            try:
                detail = json.loads(r["detail"])
            except ValueError:
                detail = None
        rating = None if fb is None else {"verdict": fb["verdict"], "note": fb["note"], "wall": fb["wall"]}
        return {**self._alert_dict(r, r["q"]), "detail": detail, "rating": rating,
                "frames": [f"/api/history/alerts/{aid}/frame/{k}.jpg" for k in range(n)]}

    # ------------------------------------------------------------------ ratings
    def _alert_key(self, aid: str) -> tuple[str, str | None, str] | None:
        """(session, rule_id, label) of an alert: from the alerts of this session not written yet, else from the table; None if unknown."""
        with self._lock:
            got = self._recent.get(aid)
        if got is not None:
            return got
        if not SAFE_ID.fullmatch(aid or ""):
            return None
        with self._ro() as db:
            r = db.execute("SELECT session, rule_id, rule FROM alerts WHERE id=?", (aid,)).fetchone()
        return None if r is None else (r["session"], r["rule_id"], r["rule"])

    def log_clip_view(self, aid: str, viewer: str | None = None, kind: str = "clip") -> bool:
        """UI section 10 (privacy): record that the clip of alert `aid` was opened (`kind` "clip" = the animated clip, "frame" = a
        stored still), by `viewer` (the name the page sends, or None). A repeat by the same viewer within CLIP_VIEW_REPEAT_S is not
        recorded again. -> True when recorded."""
        if not SAFE_ID.fullmatch(str(aid)):
            return False
        viewer = viewer if isinstance(viewer, str) and VIEWER_RE.fullmatch(viewer) else None
        now_m = time.monotonic()
        key = (str(aid), viewer)
        seen = self.__dict__.setdefault("_clip_view_seen", {})
        with self.__dict__.setdefault("_clip_view_lock", threading.Lock()):
            if now_m - seen.get(key, -1e9) < CLIP_VIEW_REPEAT_S:
                return False
            seen[key] = now_m
            if len(seen) > 4096:      # bounded: forget the oldest half
                for k in sorted(seen, key=seen.get)[:2048]:
                    seen.pop(k, None)
        self._q.put(("clip_view", (str(aid), float(self.clock()), viewer, "frame" if kind == "frame" else "clip")))
        return True

    def clip_views(self, limit: int = 100) -> list[dict]:
        """The clip-view log, newest first: [{aid, wall (epoch s), viewer, kind, rule, session}] (rule and session None once the
        alert row is gone)."""
        limit = max(1, min(int(limit), CLIP_VIEWS_MAX))
        with self._ro() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='clip_views'").fetchone():
                return []
            rows = db.execute("SELECT v.aid, v.wall, v.viewer, v.kind, a.rule, a.session FROM clip_views v "
                              "LEFT JOIN alerts a ON a.id = v.aid ORDER BY v.wall DESC LIMIT ?", (limit,)).fetchall()
        return [{"aid": r[0], "wall": r[1], "viewer": r[2], "kind": r[3], "rule": r[4], "session": r[5]} for r in rows]

    def rate(self, aid: str, verdict: str, note: str | None = None) -> dict | None:
        """An operator's rating of an alert ("true": a real event, "false": a false alarm), one per alert (a new rating replaces the old
        one). Written by the writer thread; waits up to RATE_WAIT_S for its commit. -> the rating, or None for an unknown alert.
        A bad verdict or a note over MAX_NOTE_CHARS raises ValueError."""
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        note = (note or "").strip() or None
        if note is not None and len(note) > MAX_NOTE_CHARS:
            raise ValueError(f"note longer than {MAX_NOTE_CHARS} characters")
        if self._closed:
            raise RuntimeError("history store is closed")
        key = self._alert_key(aid)
        if key is None:
            return None
        session, rid, label = key
        wall = self.clock()
        done = threading.Event()
        self._q.put(("feedback", (aid, session, rid, label, verdict, note, wall), done))
        if not done.wait(RATE_WAIT_S):
            log.warning("history: rating of %s not committed within %.0f s (still queued)", aid, RATE_WAIT_S)
        return {"id": aid, "verdict": verdict, "note": note, "rule_id": rid, "label": label, "wall": wall}

    def ratings(self, rule_id: str | None = None, limit: int = 200) -> list[dict]:
        """The stored ratings, newest first; only those of `rule_id` when given."""
        limit = max(1, min(int(limit), 5000))
        where, args = ("WHERE rule_id=?", [rule_id]) if rule_id else ("", [])
        with self._ro() as db:
            rows = db.execute(f"SELECT aid, session, rule_id, label, verdict, note, wall FROM feedback {where} "
                              "ORDER BY wall DESC, rowid DESC LIMIT ?", [*args, limit]).fetchall()
        return [{"id": r["aid"], **{k: r[k] for k in ("session", "rule_id", "label", "verdict", "note", "wall")}} for r in rows]

    def clip_file(self, aid: str, name: str) -> pathlib.Path | None:
        """Path of `thumb.jpg` or `<k>.jpg` of an alert, None when the alert or the file does not exist."""
        if not SAFE_ID.fullmatch(aid) or not re.match(r"^(thumb|\d+)\.jpg$", name):
            return None
        with self._ro() as db:
            r = db.execute("SELECT session FROM alerts WHERE id=?", (aid,)).fetchone()
        if r is None:
            return None
        d = self.root / "clips" / r["session"] / aid
        p = d / name
        if not p.exists() and name == "thumb.jpg":
            p = d / f"{N_FRAMES - 1}.jpg"
        return p if p.exists() else None

    def clip_bytes(self, aid: str, name: str) -> bytes | None:
        """Decrypted JPEG bytes of `thumb.jpg` or `<k>.jpg` of an alert, None when missing or undecryptable."""
        if not SAFE_ID.fullmatch(aid) or not re.match(r"^(thumb|\d+)\.jpg$", name):
            return None
        with self._ro() as db:
            r = db.execute("SELECT session FROM alerts WHERE id=?", (aid,)).fetchone()
        if r is None:
            return None
        session = r["session"]
        d = self.root / "clips" / session / aid
        p = d / name
        aad_name = name[:-4]
        if not p.exists() and name == "thumb.jpg":
            aad_name = str(N_FRAMES - 1)
            p = d / f"{aad_name}.jpg"
        if not p.exists():
            return None
        raw = p.read_bytes()
        if self._aead is not None:
            from cryptography.exceptions import InvalidTag
            try:
                if len(raw) < KF.NONCE_BYTES + 16:
                    raise ValueError("clip blob too short")
                return self._aead.decrypt(raw[:KF.NONCE_BYTES], raw[KF.NONCE_BYTES:], f"{session}:{aid}:{aad_name}".encode())
            except (InvalidTag, ValueError):
                if raw.startswith(b"\xff\xd8\xff"):
                    return raw
                log.warning("history: clip decryption failed for %s/%s", aid, name)
                return None
        return raw if raw.startswith(b"\xff\xd8\xff") else None

    def summary(self, days: int) -> dict:
        lo = iso(self.clock() - days * 86400)
        with self._ro() as db:
            n_sessions = db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            margin = iso(self.clock() - days * 86400 - self.max_event_s - self.gap_s())      # T300: an event may start before `lo`
            alerts = db.execute(f"SELECT a.*, {self._Q} q FROM alerts a WHERE wall>=? AND suppressed=0", (margin,)).fetchall()
            ups = db.execute("SELECT * FROM event_updates WHERE wall>=?", (margin,)).fetchall()
            per_person = db.execute("SELECT COALESCE(person,'unassigned') who, COUNT(*) n FROM alerts WHERE wall>=? AND suppressed=0 "
                                    "GROUP BY who ORDER BY n DESC, MIN(rowid)", (lo,)).fetchall()
            per_hour = db.execute("SELECT substr(wall,1,13)||':00:00Z' h, COUNT(*) n FROM alerts WHERE wall>=? AND suppressed=0 GROUP BY h "
                                  "ORDER BY h", (lo,)).fetchall()
            lat = [r[0] for r in db.execute("SELECT latency_s FROM alerts WHERE wall>=? AND suppressed=0 AND latency_s IS NOT NULL", (lo,))]
        events = [e for e in reversed(self._events(alerts, ups)) if e["wall_start"] >= lo]      # oldest first: the order of first sight
        per_rule: dict[str, list[int]] = {}
        for e in events:
            n = per_rule.setdefault(e["rule"], [0, 0])
            n[0] += 1
            n[1] += e["n_alerts"]
        ranked = sorted(per_rule.items(), key=lambda kv: -kv[1][0])      # stable: ties keep the order of first sight
        return {"days": days, "n_alerts": sum(1 for r in alerts if r["wall"] >= lo), "n_events": len(events), "n_sessions": n_sessions,
                "per_rule": [{"rule": r, "count": n[0], "raw": n[1]} for r, n in ranked],
                "per_person": [{"person": r["who"], "count": r["n"]} for r in per_person],
                "per_hour": [{"hour": r["h"], "count": r["n"]} for r in per_hour],
                "latency": {"p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95), "n": len(lat)}}

    def alerts_between(self, lo_ms: int, hi_ms: int, limit: int = 20000) -> list[dict]:
        """Alerts with wall time in [lo_ms, hi_ms), oldest first: [{"id", "wall" (epoch s), "rule", "person", "p", "session"}]
        (digest.py). An alert the false-alarm memory suppressed is left out, as in every other list."""
        with self._ro() as db:
            rows = db.execute("SELECT id, wall, rule, person, p, session FROM alerts WHERE wall >= ? AND wall < ? AND suppressed=0 "
                              "ORDER BY wall, rowid LIMIT ?",
                              (iso(lo_ms / 1000.0), iso(hi_ms / 1000.0), int(limit))).fetchall()
        out = []
        for r in rows:
            try:
                wall = dt.datetime.strptime(r["wall"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
            except (TypeError, ValueError):
                continue
            out.append({"id": r["id"], "wall": wall, "rule": r["rule"], "person": r["person"], "p": r["p"], "session": r["session"]})
        return out

    def timeline(self, lo_ms: int, hi_ms: int, limit: int = 5000) -> dict:
        """Item 10: the alerts of [lo_ms, hi_ms] (whole seconds) as one lane per rule (`timeline_lanes`), with each alert's rating."""
        with self._ro() as db:
            rows = db.execute("SELECT a.id, a.wall, a.rule, a.person, f.verdict AS fv FROM alerts a LEFT JOIN feedback f ON f.aid = a.id "
                              "WHERE a.wall >= ? AND a.wall <= ? AND a.suppressed=0 ORDER BY a.wall, a.rowid LIMIT ?",      # `to` inclusive
                              (iso(lo_ms / 1000.0), iso(hi_ms / 1000.0), int(limit))).fetchall()
        out = []
        for r in rows:
            try:
                wall = dt.datetime.strptime(r["wall"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
            except (TypeError, ValueError):
                continue
            out.append({"id": r["id"], "t_ms": int(wall * 1000), "rule": r["rule"], "person": r["person"], "verdict": r["fv"]})
        return {"from_ms": int(lo_ms), "to_ms": int(hi_ms), "lanes": timeline_lanes(out, int(self.gap_s() * 1000))}

    def search(self, *, q: str | None = None, person: str | None = None, rule: str | None = None,
               from_ms: int | None = None, to_ms: int | None = None, limit: int = 50) -> list[dict]:
        """Search alerts by free-text query (lemma/substring on rule, sentence, person), person, rule, and wall-time range."""
        from secondlook.watch.memory import stem
        limit = max(1, min(int(limit), 200))
        where, args = ["a.suppressed = 0"], []
        if person:
            where.append("LOWER(COALESCE(a.person, '')) = LOWER(?)")
            args.append(person.strip())
        if rule:
            where.append("LOWER(a.rule) LIKE ?")
            args.append(f"%{rule.strip().lower()}%")
        if from_ms is not None:
            where.append("a.wall >= ?")
            args.append(iso(from_ms / 1000.0))
        if to_ms is not None:
            where.append("a.wall < ?")
            args.append(iso(to_ms / 1000.0))
        with self._ro() as db:
            if q and q.strip():
                rows = db.execute(
                    f"SELECT a.*, {self._Q} q, {self._F} FROM alerts a WHERE {' AND '.join(where)} ORDER BY a.wall DESC",
                    args,
                ).fetchall()
            else:
                rows = db.execute(
                    f"SELECT a.*, {self._Q} q, {self._F} FROM alerts a WHERE {' AND '.join(where)} ORDER BY a.wall DESC LIMIT ?",
                    [*args, limit],
                ).fetchall()
        out = [self._alert_dict(r, r["q"] or "") for r in rows]
        if q and q.strip():
            q_terms = {stem(w) for w in re.findall(r"[a-z0-9]+", q.lower()) if len(w) > 1}
            q_low = q.strip().lower()
            matched = []
            for a in out:
                hay = f"{a.get('rule', '')} {a.get('sentence', '')} {a.get('person', '')}".lower()
                if q_low in hay or (q_terms and q_terms <= {stem(w) for w in re.findall(r"[a-z0-9]+", hay)}):
                    matched.append(a)
                    if len(matched) >= limit:
                        break
            return matched
        return out[:limit]


class CameraSession:
    """docs/MULTICAM_DESIGN.md step 4: the session of one more camera in a HistoryStore (`HistoryStore.camera_session`). The events of
    that camera's loop go in through the same methods as the primary's (`attach`, `prepare`, `record`, `sync_rules`, `rate` through the
    store), with this session's id, buffer, loop, rules, alert counter, stats source (`camera`), device and anchor; the rest (the
    writer thread and its queue, the database file, the encryption seal, the clips folder, the memory store, the recent alert ids for
    ratings) is the store's. Memory rows carry this session's id and are placed on this camera's loop clock (`MemoryStore.add_session`)."""

    _OWN = ("attach", "on_event", "prepare", "record", "sync_rules", "_remove_rule", "_alert_fields", "_alert_record", "_window_frames",
            "_write_stats", "anchor_ms", "_store_anchor", "gap_s", "_rel")

    def __init__(self, store: HistoryStore, session_id: str, key: str, name: str | None) -> None:
        self._store = store
        self.session_id, self.camera_key, self.camera_name = session_id, key, name
        self.camera_id = key      # part of `rule_id`: the same key the camera's loop uses (loop.camera_id)
        self.camera: Callable[[], dict] | None = None      # the stats source of this camera (fps_in, rtt_ms, device), set by the caller
        self._loop = None
        self._buffer = None
        self._hub = None
        self._active: dict[str, tuple[str, str]] = {}
        self._alert_ids: dict[tuple, str] = {}
        self._n_alert = 0
        self._device: str | None = None
        self.started = store.clock()
        self._anchor: int | None = None
        self._anchor_lock = threading.Lock()

    def __getattr__(self, name: str):      # only for what this object does not hold itself: the store's shared parts
        if name.startswith("__") or name == "_store":
            raise AttributeError(name)
        return getattr(self._store, name)

    def _bind_memory(self) -> None:
        """This session's rows on this camera's clock: its anchor and loop t0, keyed by its session id (the primary's stay the default)."""
        self.memory.add_session(self.session_id, self.anchor_ms, lambda: float(getattr(self._loop, "t0", 0.0) or 0.0))

    def rename(self, name: str | None) -> None:
        self.camera_name = name
        self._store.rename_camera(self.camera_key, name)


for _name in CameraSession._OWN:      # the store's own code, run on the camera session's state
    setattr(CameraSession, _name, getattr(HistoryStore, _name))
del _name


MAX_LANES = 24


def timeline_lanes(alerts: list[dict], gap_ms: int) -> list[dict]:
    """Item 10: alerts [{"id", "t_ms", "rule", "person", "verdict"}] -> lanes [{"rule", "n", "marks": [{"t_ms", "end_ms", "count", "id",
    "rating"}]}]: alerts of one rule closer than `gap_ms` are one mark (as the history's events); a mark's rating is "false" when one
    of its alerts was rated a false alarm, "true" when one was confirmed, else None. Busiest lanes first, at most MAX_LANES."""
    by: dict[str, list[dict]] = {}
    for a in sorted(alerts, key=lambda a: a["t_ms"]):
        marks = by.setdefault(str(a.get("rule") or "rule"), [])
        v = a.get("verdict")
        if marks and a["t_ms"] - marks[-1]["end_ms"] <= gap_ms:
            m = marks[-1]
            m["end_ms"], m["count"] = a["t_ms"], m["count"] + 1
            if v == "false" or (v == "true" and m["rating"] is None):
                m["rating"] = v
        else:
            marks.append({"t_ms": a["t_ms"], "end_ms": a["t_ms"], "count": 1, "id": a["id"],
                          "rating": v if v in ("true", "false") else None})
    lanes = [{"rule": r, "n": sum(m["count"] for m in ms), "marks": ms} for r, ms in by.items()]
    lanes.sort(key=lambda ln: (-ln["n"], ln["rule"]))
    return lanes[:MAX_LANES]
