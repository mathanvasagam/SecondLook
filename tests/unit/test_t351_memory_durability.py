"""T351: MemoryStore durability — WAL, checkpoint, reconciliation, per-item failures, bounded coalesced retry, retention."""
import ast
import json
import logging
import pathlib
import shutil
import sqlite3
import threading
import time

import numpy as np

from secondlook.watch import memory as M
from secondlook.watch import recall as R

ROOT = pathlib.Path(__file__).resolve().parents[2]
DAY = 86_400_000


def _scene(ms, session, row, text, t_ms):
    return M.make_record(
        session=session, row=row, person="scene", text=text, start_ms=t_ms, end_ms=t_ms + 5000,
        recorded_ms=t_ms, confidence=None, source="scene", version="v", evidence={},
        person_id=f"scene@{session}", site=ms.site,
    )


def _store_rows(path):
    c = sqlite3.connect(path)
    try:
        return [json.loads(v) for (v,) in c.execute("SELECT value FROM store")]
    finally:
        c.close()


# ---- F22-2a / F22-2c: WAL + synchronous=NORMAL + non-blocking reader/writer + checkpoint
def test_memory_wal(tmp_path):
    ms = M.MemoryStore(tmp_path / "m.sqlite")
    mode = ms._conn.execute("PRAGMA journal_mode").fetchone()[0]
    sync = ms._conn.execute("PRAGMA synchronous").fetchone()[0]
    ms.close()
    assert mode == "wal"
    assert sync == 1  # NORMAL


def test_memory_reader_does_not_block_writer_commit(tmp_path):
    p = tmp_path / "m.sqlite"
    ms = M.MemoryStore(p, tick_s=0.02)
    t = int(time.time() * 1000)
    ms.put_record(_scene(ms, "s1", "r0", "initial row", t))
    assert ms.flush(5)

    started = threading.Event()
    release = threading.Event()

    def hold_reader():
        r = sqlite3.connect(p, timeout=0, isolation_level=None)
        r.execute("BEGIN")
        r.execute("SELECT COUNT(*) FROM store").fetchone()
        started.set()
        release.wait(5)
        r.execute("COMMIT")
        r.close()

    th = threading.Thread(target=hold_reader)
    th.start()
    assert started.wait(2)
    try:
        ms.put_record(_scene(ms, "s1", "r1", "committed while reader open", t + 1000))
        assert ms.flush(2.0), "writer commit blocked by open read transaction"
        assert ms.stats()["records"] == 2
    finally:
        release.set()
        th.join(timeout=5)
        ms.close()


def test_flush_checkpoints_wal_truncate(tmp_path):
    p = tmp_path / "m.sqlite"
    ms = M.MemoryStore(p, tick_s=0.02)
    t = int(time.time() * 1000)
    for i in range(20):
        ms.put_record(_scene(ms, "s1", f"r{i}", f"wal row {i}", t + i))
    assert ms.flush(5)
    wal = tmp_path / "m.sqlite-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    copy_p = tmp_path / "copy.sqlite"
    shutil.copy2(p, copy_p)
    assert len(_store_rows(copy_p)) == 20
    ms.close()


# ---- F22-1h: _retry bounded and coalesced under persistent failure
def test_memory_retry_bounded_under_failure(tmp_path):
    ms = M.MemoryStore(tmp_path / "m.sqlite", tick_s=0.02)
    ms.flush(5)

    def boom(ops):
        raise sqlite3.OperationalError("disk I/O error")

    ms._write_ops = boom
    for k in range(3000):
        ms.put(("site", "P1"), f"k{k}", {"text": "x"})
        if k % 100 == 0:
            time.sleep(0.03)
    time.sleep(0.3)
    n = len(ms._retry)
    st = ms.stats()
    ms._retry.clear()
    ms.close()
    assert n <= 1000
    assert st["failed"] > 0
    assert st["last_error"] and "overflow" in st["last_error"].lower()


def test_memory_retry_same_keys_coalesced(tmp_path):
    ms = M.MemoryStore(tmp_path / "m.sqlite", tick_s=0.02)
    ms.flush(5)

    def boom(ops):
        raise sqlite3.OperationalError("disk I/O error")

    ms._write_ops = boom
    for k in range(3000):
        ms.put(("site", "P1"), f"k{k % 10}", {"text": str(k)})
        if k % 100 == 0:
            time.sleep(0.03)
    time.sleep(0.3)
    n = len(ms._retry)
    ms._retry.clear()
    ms.close()
    assert n <= 50


# ---- F24-2: store / index reconciliation on startup (both directions)
def test_c2_crash_between_store_and_index_reconciled(tmp_path):
    p = tmp_path / "memory.sqlite"
    ms = M.MemoryStore(p, tick_s=0.02)
    ms.flush(5)

    def crash(ops):
        raise SystemExit("simulated crash")

    ms._index = crash
    ms.put_record(_scene(ms, "s1", "s1", "a red umbrella on the table", int(time.time() * 1000)))
    ms.flush(2)
    time.sleep(0.1)
    ms._conn.close()
    assert len(_store_rows(p)) == 1
    ms2 = M.MemoryStore(p, tick_s=0.02)
    ms2.flush(5)
    hits = ms2.search("umbrella")
    ms2.close()
    assert hits, "store row has no FTS row after restart: no reconciliation between _store and _index"


def test_r2_forget_crash_reconciled(tmp_path):
    p = tmp_path / "memory.sqlite"
    ms = M.MemoryStore(p, tick_s=0.02)
    ms.put_record(_scene(ms, "s1", "s1", "a red umbrella on the table", int(time.time() * 1000)))
    ms.flush(5)
    assert ms.search("umbrella")

    def crash(ops):
        raise SystemExit("simulated crash")

    ms._index = crash
    with ms._cv:
        ms._q.append(("delete", "s1", None, None, {}))
        ms._cv.notify_all()
    time.sleep(0.3)
    ms._conn.close()
    c = sqlite3.connect(p)
    n_store = c.execute("SELECT COUNT(*) FROM store").fetchone()[0]
    c.close()
    ms2 = M.MemoryStore(p, tick_s=0.02)
    ms2.flush(5)
    hits = ms2.search("umbrella")
    ms2.close()
    assert n_store == 0
    assert not hits, f"forgotten row still searchable: {len(hits)} FTS hit(s) with no store row"


# ---- F24-3: per-item failures in _ops & persistent last_error
def test_c3_bad_correction_keeps_other_queued_records(tmp_path, caplog):
    p = tmp_path / "memory.sqlite"
    ms = M.MemoryStore(p, tick_s=0.02)
    t = int(time.time() * 1000)
    with caplog.at_level(logging.ERROR, logger="secondlook.memory"):
        with ms._cv:
            ms.put_record(_scene(ms, "s1", "s1", "first unrelated row", t))
            ms.put_record(_scene(ms, "s1", "s2", "second row", t))
            ms.correct("s1", "s2", end_ms=t - 1)
        ms.flush(5)
    rows = _store_rows(p)
    failed, err = ms.failed, ms.last_error
    ms.close()
    assert failed == 1 and err and "ValueError" in err
    assert {r["row"] for r in rows} >= {"s1", "s2"}
    assert any("dropped" in r.getMessage() and "keeping" in r.getMessage() for r in caplog.records)


def test_r3_last_error_persists_across_good_batch_while_failed_nonzero(tmp_path):
    ms = M.MemoryStore(tmp_path / "memory.sqlite", tick_s=0.02)
    t = int(time.time() * 1000)
    with ms._cv:
        ms.put_record(_scene(ms, "s1", "s1", "row one", t))
        ms.correct("s1", "s1", end_ms=t - 1)
    ms.flush(5)
    err1 = ms.last_error
    ms.put_record(_scene(ms, "s1", "s3", "later row", t))
    ms.flush(5)
    err2, failed = ms.last_error, ms.failed
    ms.close()
    assert err1 and "ValueError" in err1 and failed == 1
    assert err2 == err1


# ---- F24-1 effect: 600-row batch written without vectors is visible in stats()
def test_r1_effect_600_row_batch_reports_vec_missing(tmp_path, caplog):
    class FailingOver512:
        dim = R.TEXT_DIM

        def embed(self, texts):
            if len(texts) > 512:
                raise KeyError(texts[0])
            return np.ones((len(texts), R.TEXT_DIM), dtype=np.float32)

    ms = M.MemoryStore(tmp_path / "memory.sqlite", tick_s=0.02)
    ms.set_embedder(FailingOver512())
    ms.flush(5)
    t = int(time.time() * 1000)
    with caplog.at_level(logging.WARNING, logger="secondlook.memory"):
        with ms._cv:
            for i in range(600):
                ms.put_record(_scene(ms, "s1", f"r{i}", f"unique scene text {i}", t + i))
        ok = ms.flush(30)
    c = sqlite3.connect(tmp_path / "memory.sqlite")
    n_store = c.execute("SELECT COUNT(*) FROM store").fetchone()[0]
    n_vec = c.execute(f"SELECT COUNT(*) FROM {R.VEC_TABLE}").fetchone()[0]
    c.close()
    st = ms.stats()
    ms.close()
    assert ok and n_store == 600 and st["failed"] == 0 and n_vec == 0
    assert st["vec_missing"] == 600
    assert st["meaning"]["vec_missing"] == 600
    assert sum(1 for r in caplog.records if "without vectors" in r.getMessage()) == 1


# ---- F24-5a / F24-5b: periodic purge timer + retention decision
def test_c5a_purge_runs_in_timer_loop():
    calls = []
    for f in [ROOT / "scripts" / "modal_live.py"]:
        tree = ast.parse(f.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "purge"
                    and fn.name != "purge"
                ):
                    in_loop = any(
                        isinstance(x, ast.While | ast.For) and node in list(ast.walk(x))
                        for x in ast.walk(fn)
                    )
                    calls.append((f.name, fn.name, node.lineno, in_loop))
    assert calls and any(c[3] or c[1] in ("run", "tick") for c in calls), f"purge only at start-up: {calls}"


def test_c5a_purge_timer_fires_periodically():
    import modal_live as ML

    calls = []

    class Dummy:
        def purge(self, keep_days):
            calls.append(keep_days)
            return 1

    stop = ML._start_purge_timer(Dummy(), 30, "test", say=lambda *a, **k: None, interval_s=0.05)
    try:
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(calls) >= 2
    finally:
        stop.set()


def test_c5b_purge_keeps_alert_caption_rule_check_by_default(tmp_path):
    now = time.time()
    ms = M.MemoryStore(tmp_path / "memory.sqlite", clock=lambda: now, tick_s=0.02)
    old = int(now * 1000) - 60 * DAY
    for src, text in (("alert", "falls"), ("caption", "holding a cup"), ("rule_check", "falls")):
        ms.put_record(
            M.make_record(
                session="s0", row=f"{src}1", person="P1", text=text, start_ms=old, end_ms=old + 5000,
                recorded_ms=old, confidence=0.9, source=src, version="v",
                verb="falls" if src != "caption" else "hold", site=ms.site,
            )
        )
    ms.put_record(_scene(ms, "s0", "sc1", "old scene", old))
    ms.flush(5)
    assert ms.purge(30) == 1
    left = sorted(r["source"] for r in _store_rows(tmp_path / "memory.sqlite"))
    assert left == ["alert", "caption", "rule_check"]
    assert ms.purge(30, sources=M.SOURCES) == 3
    assert _store_rows(tmp_path / "memory.sqlite") == []
    ms.close()


# ---- Req 8 & 9: auto_vacuum=INCREMENTAL and existing non-WAL file upgrade
def test_auto_vacuum_incremental_and_existing_file_upgrade(tmp_path):
    p = tmp_path / "legacy.sqlite"
    c = sqlite3.connect(p, isolation_level=None)
    from langgraph.store.sqlite import SqliteStore

    st = SqliteStore(c)
    st.setup()
    t = int(time.time() * 1000)
    ns, key, val = M.make_record(
        session="s1", row="r1", person="scene", text="legacy umbrella row",
        start_ms=t, end_ms=t + 5000, recorded_ms=t, confidence=None, source="scene",
        version="v", person_id="scene@s1", site="site",
    )
    st.put(ns, key, val, index=False)
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert c.execute("PRAGMA auto_vacuum").fetchone()[0] == 0
    c.close()

    ms = M.MemoryStore(p, tick_s=0.02)
    assert ms.flush(5)
    assert ms._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert ms._conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    assert ms.search("umbrella")
    ms.close()
