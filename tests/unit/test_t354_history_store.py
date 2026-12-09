"""T354: HistoryStore in WAL mode, transient batch failures retried, the Volume committed after memory.close(), strict SAFE_ID.
Ported from the verification record (logs/audit_verify/F22, F24, F29, F31); each defect test fails on the code before T354."""
import json
import logging
import sqlite3
import threading
import time

from secondlook.watch import history as H
from secondlook.watch import memory as M


def _hold_read(path, secs, started):
    """A reader that keeps a read transaction open (a slow reader of the history file)."""
    r = sqlite3.connect(path, timeout=10, isolation_level=None)
    r.execute("BEGIN")
    cur = r.execute("SELECT * FROM sessions")
    cur.fetchone()
    started.set()
    time.sleep(secs)
    r.execute("COMMIT")
    r.close()


def _rules_off(path) -> list[str]:
    db = sqlite3.connect(path)
    try:
        return [lb for (lb,) in db.execute("SELECT label FROM rules ORDER BY rowid")]
    finally:
        db.close()


def _rule_on(hs, label):
    return ("rule_on", (hs.session_id, label, "", "everyone", "2026-11-28T00:00:00Z"))


# ---------------------------------------------------------------- requirement 1: WAL (F22-2a, F22-1f)
def test_f22_2a_history_file_is_in_wal_mode(tmp_path):
    hs = H.HistoryStore(tmp_path)
    hs.flush()
    with hs._ro() as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
    hs.close()
    assert mode == "wal"


def test_f22_1f_a_reader_does_not_stall_the_writer(tmp_path):
    hs = H.HistoryStore(tmp_path, commit_every_s=3600)
    hs.flush()
    started = threading.Event()
    th = threading.Thread(target=_hold_read, args=(hs.db_path, 4.0, started))
    th.start()
    started.wait()
    # sampled after each pause (a burst of 1000 puts outruns one writer tick even with no reader: 999 right after it, measured)
    samples = []
    for k in range(5000):
        hs._q.put(("rule_off", (hs.session_id, f"r{k}", "2026-11-28T00:00:00Z")))
        if k % 1000 == 999:
            time.sleep(0.3)
            samples.append(hs._q.qsize())
    peak = max(samples)
    assert th.is_alive(), "the reader must still hold its transaction while the queue is sampled"
    th.join()
    hs.flush()
    hs.close()
    assert peak < 500, f"history queue peaked at {peak} while a reader held a read transaction"


# ---------------------------------------------------------------- requirement 2: checkpoint before the Volume commit
def test_volume_commit_sees_no_outstanding_wal_content(tmp_path):
    seen = []
    hs = None

    def commit():
        wal = hs.db_path.with_name(hs.db_path.name + "-wal")
        seen.append(wal.stat().st_size if wal.exists() else 0)
    hs = H.HistoryStore(tmp_path, commit=commit, commit_every_s=0.05)
    for k in range(20):
        hs._q.put(_rule_on(hs, f"r{k}"))
    hs.flush()
    end = time.monotonic() + 5
    while not seen and time.monotonic() < end:
        time.sleep(0.05)
    hs.close()
    assert seen and all(n == 0 for n in seen), f"-wal size at each commit: {seen}"
    assert len(_rules_off(hs.db_path)) == 20


# ---------------------------------------------------------------- requirement 3: transient failures retried (F22-E1)
def test_f22_e1_no_batch_lost_when_a_reader_outlasts_the_busy_timeout(tmp_path, caplog):
    hs = H.HistoryStore(tmp_path, commit_every_s=3600)
    hs.flush()
    started = threading.Event()
    th = threading.Thread(target=_hold_read, args=(hs.db_path, 32.0, started))
    th.start()
    started.wait()
    with caplog.at_level(logging.WARNING, logger="secondlook"):
        hs._q.put(_rule_on(hs, "kept"))
        th.join()
        hs.flush()
    hs.close()
    locked = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert not locked, locked[:2]
    assert _rules_off(hs.db_path) == ["kept"]


def test_a_locked_batch_is_retried_in_order_without_duplicates(tmp_path):
    hs = H.HistoryStore(tmp_path, commit_every_s=3600)
    hs.flush()
    real, fails = hs._write_batch, {"n": 0}

    def flaky(db, batch):
        if fails["n"] < 2:
            fails["n"] += 1
            raise sqlite3.OperationalError("database is locked")
        real(db, batch)
    hs._write_batch = flaky
    for k in range(3):
        hs._q.put(_rule_on(hs, f"a{k}"))
        time.sleep(0.3)      # separate ticks: separate batches
    hs.flush()
    hs.close()
    assert fails["n"] == 2 and hs.counts["retried_batches"] >= 2
    assert _rules_off(hs.db_path) == ["a0", "a1", "a2"]
    assert hs.counts["dropped_batches"] == 0


def test_a_row_failing_on_a_locked_database_fails_the_whole_batch_not_the_row(tmp_path):
    hs = H.HistoryStore(tmp_path, commit_every_s=3600)
    hs.flush()
    real, fails = hs._apply, {"n": 0}

    def apply(db, kind, payload):
        if kind == "rule_on" and payload[1] == "b1" and fails["n"] == 0:
            fails["n"] += 1
            raise sqlite3.OperationalError("database is locked")
        real(db, kind, payload)
    hs._apply = apply
    for k in range(3):
        hs._q.put(_rule_on(hs, f"b{k}"))
    hs.flush()
    hs.close()
    assert hs.counts["failed_rows"] == 0 and hs.counts["retried_batches"] == 1
    assert _rules_off(hs.db_path) == ["b0", "b1", "b2"]


def test_the_retry_list_is_bounded_and_a_drop_is_counted_and_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(H, "RETRY_MAX_BATCHES", 2)
    hs = H.HistoryStore(tmp_path, commit_every_s=3600)
    hs.flush()
    real, broken = hs._write_batch, threading.Event()
    broken.set()

    def write(db, batch):
        if broken.is_set():
            raise sqlite3.OperationalError("database is locked")
        real(db, batch)
    hs._write_batch = write
    with caplog.at_level(logging.ERROR, logger="secondlook"):
        for k in range(5):
            hs._q.put(_rule_on(hs, f"c{k}"))
            time.sleep(0.35)
        broken.clear()
        hs.flush()
    hs.close()
    rows = _rules_off(hs.db_path)
    assert hs.counts["dropped_batches"] == 5 - len(rows) and hs.counts["dropped_rows"] == 5 - len(rows) >= 1
    assert rows == [f"c{k}" for k in range(5 - len(rows), 5)]      # the oldest are dropped, the rest kept in order
    assert len(rows) <= 3 and any("dropped" in r.getMessage() for r in caplog.records)


def test_transient_errors_are_told_apart():
    assert H.is_transient(sqlite3.OperationalError("database is locked"))
    assert not H.is_transient(sqlite3.IntegrityError("UNIQUE constraint failed"))
    assert not H.is_transient(ValueError("locked"))


# ---------------------------------------------------------------- requirements 4, 5: commit after memory.close (F24-4, F31 B8)
def test_f31_b8_history_close_commits_the_volume_after_memory_close(tmp_path):
    order = []
    hs = H.HistoryStore(tmp_path / "h", commit=lambda: order.append("commit"), memory=True, commit_every_s=3600.0)
    mem = hs.memory
    rf, rc = mem.flush, mem.close
    mem.flush = lambda *a, **k: (order.append("memory.flush"), rf(*a, **k))[1]
    mem.close = lambda: (order.append("memory.close"), rc())[1]
    hs.close()
    assert order and order[-1] == "commit", order
    assert order.index("memory.close") < len(order) - 1


def _store_rows(path):
    c = sqlite3.connect(path)
    try:
        return [json.loads(v) for (v,) in c.execute("SELECT value FROM store")]
    finally:
        c.close()


def test_f24_4_the_last_volume_commit_sees_every_memory_row(tmp_path):
    events = []
    hs = None

    def commit():
        events.append(("commit", len(_store_rows(hs.root / "memory.sqlite"))))
    hs = H.HistoryStore(tmp_path, commit=commit, memory=True)
    real_batch, slow = hs.memory._store.batch, {"n": 0}

    def slow_batch(ops):      # one memory batch that takes longer than `_do_commit`'s flush(5.0)
        if slow["n"] == 0:
            slow["n"] = 1
            time.sleep(6.0)
        return real_batch(ops)
    hs.memory._store.batch = slow_batch
    real_close = hs.memory.close
    hs.memory.close = lambda: (events.append(("memory.close", None)), real_close())[1]
    t = int(time.time() * 1000)
    hs.memory.put_record(M.make_record(session=hs.session_id, row="s1", person="scene", text="tail memory", start_ms=t,
                                       end_ms=t + 5000, recorded_ms=t, confidence=None, source="scene", version="v", evidence={},
                                       person_id=f"scene@{hs.session_id}", site=hs.memory.site))
    time.sleep(0.1)
    hs.close()
    rows_after = len(_store_rows(hs.root / "memory.sqlite"))
    names = [e[0] for e in events]
    assert names.index("memory.close") < len(names) - 1 - names[::-1].index("commit"), f"order {names}"
    assert events[-1][0] == "commit" and events[-1][1] == rows_after == 1, f"last commit saw {events}, file has {rows_after}"


def test_no_volume_commit_while_memory_flush_fails(tmp_path):
    calls = []
    hs = H.HistoryStore(tmp_path, commit=lambda: calls.append(1), memory=True, commit_every_s=3600.0)
    hs.flush()
    real = hs.memory.flush
    hs.memory.flush = lambda *a, **k: False
    try:
        assert hs._do_commit() is False
        assert calls == [] and hs.counts["skipped_commits"] == 1
    finally:
        hs.memory.flush = real
        hs.close()
    assert calls      # close() commits after memory.close()


# ---------------------------------------------------------------- requirement 6: SAFE_ID (F29-C5c)
def test_f29_c5c_safe_id_refuses_dot_ids():
    for bad in (".", "..", "...", ".hidden", "-a", "_a", "a1\n", ""):
        assert not H.SAFE_ID.fullmatch(bad), bad
    assert not H.SAFE_ID.match("..") and not H.SAFE_ID.match(".")
    for good in ("s20261128-120000-a1", "s20261128-120000-2", "a.b_c-d"):
        assert H.SAFE_ID.fullmatch(good), good


def test_dot_ids_are_refused_at_every_use(tmp_path):
    root = tmp_path / "h"
    hs = H.HistoryStore(root, keep_days=1)
    hs.flush()
    (root / "clips" / "0.jpg").write_bytes(b"x")
    db = sqlite3.connect(hs.db_path)
    with db:
        db.execute("INSERT INTO alerts(id, session, wall, rule, scope) VALUES('..', 'clips', '2026-01-01T00:00:00Z', 'r', 'x')")
        db.execute("INSERT INTO sessions(id, started, ended) VALUES('..', '2000-01-01T00:00:00Z', '2000-01-01T00:00:01Z')")
    db.close()
    assert hs.clip_file("..", "0.jpg") is None and hs.clip_file(".", "thumb.jpg") is None
    hs.close()
    marker = root / "keep.txt"
    marker.write_text("x")
    again = H.HistoryStore(root, keep_days=1)      # the retention pass sees the old session ".." and must not clear `clips/..`
    again.close()
    assert marker.exists() and (root / "clips" / "0.jpg").exists()


# ---------------------------------------------------------------- requirement 7: an older rollback-journal file
def test_a_rollback_journal_file_is_converted_without_data_loss(tmp_path):
    path = tmp_path / "history.sqlite"
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.executescript(H.SCHEMA)
    with db:
        db.execute("INSERT INTO sessions(id, started, ended, device) VALUES('s20261101-100000', '2099-01-01T00:00:00Z', "
                   "'2099-01-01T00:10:00Z', 'Pixel')")
        db.execute("INSERT INTO alerts VALUES('s20261101-100000-a1', 's20261101-100000', 1.0, '2099-01-01T00:00:01Z', 'door', "
                   "'everyone', NULL, 0.9, NULL, 'a door opened', 0.5)")
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    db.close()
    hs = H.HistoryStore(tmp_path)
    hs.flush()
    try:
        with hs._ro() as ro:
            assert ro.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert hs.alert("s20261101-100000-a1")["sentence"] == "a door opened"
        assert "s20261101-100000" in [s["id"] for s in hs.sessions()["sessions"]]
    finally:
        hs.close()
