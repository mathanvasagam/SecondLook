"""T353: KeyframeStore lock and rollback fixes (audit F24 items 6a, 6b, 5c keyframes side; 6c control).

The `test_f24_*` tests are ported from the verification record (`logs/audit_verify/F24/test_f24.py`); they need no stored log
folder. Each `defect` test asserts the correct behaviour and fails on the code before T353; the 6c control passes on both."""
import datetime as dt
import os
import sqlite3
import threading
import time

import numpy as np

from secondlook.watch import keyframes as K

VEC = np.ones(4, dtype="<f2").tobytes()
DAY_MS = 86_400_000


class _FailDB:
    """The index connection with `executemany` failing (a simulated disk error inside the index transaction)."""

    def __init__(self, db):
        self._db = db

    def executemany(self, *a, **k):
        raise sqlite3.OperationalError("disk I/O error (simulated)")

    def __getattr__(self, n):
        return getattr(self._db, n)


class _HookLock:
    """The ring lock; `after_release` runs once, in the releasing thread, right after the lock is released."""

    def __init__(self):
        self._l = threading.Lock()
        self.after_release = None

    def __enter__(self):
        self._l.acquire()

    def __exit__(self, *a):
        self._l.release()
        hook, self.after_release = self.after_release, None
        if hook:
            hook()


def _stopped_disk_store(root, ram_mb, **kw):
    ks = K.KeyframeStore(root, key=os.urandom(32), ram_mb=ram_mb, **kw)
    ks._closed.set()
    ks._thread.join(5)      # the writer stopped: the test drives `_write` itself
    return ks


def _segs(root):
    return list((root / K.DIR_NAME).rglob("*.seg"))


# ---------------------------------------------------------------- 6a
def test_f24_c6a_defect_ghost_vector_and_leaked_ram_only_key_race(tmp_path):
    ks = _stopped_disk_store(tmp_path, ram_mb=1000 / 2**20)      # cap ~1000 bytes: two 800-byte frames do not fit
    ks._rlock = _HookLock()
    ks.add("s1", 1000, b"x" * 800, vec=VEC)                    # X: in the ring, its disk write pending
    kf = ks._ram[0]
    ks._db = _FailDB(ks._db)
    # the race: right after the writer's failure path releases the ring lock, add() evicts X from the ring
    ks._rlock.after_release = lambda: ks.add("s1", 2000, b"y" * 800, vec=VEC)
    ks._write([kf])
    print("ring", [(k.session, k.t_ms) for k in ks._ram], "pindex", len(ks.pindex), "ram_only", ks._ram_only_keys)
    assert ("s1", 1000) not in {(k.session, k.t_ms) for k in ks._ram}
    assert len(ks.pindex) == 1, "X is nowhere (not in RAM, not on disk) but still a picture candidate"
    assert ("s1", 1000) not in ks._ram_only_keys, "X's key leaked in _ram_only_keys"


def test_t353_queue_full_frame_evicted_right_after_add_leaves_no_ghost(tmp_path):
    """The queue-full branch of `add`: the key is set in the same ring-lock section as the append, so the next add that evicts the
    frame drops its vector."""
    ks = _stopped_disk_store(tmp_path, ram_mb=1000 / 2**20, queue_max=1)
    ks._closed.clear()      # writer stopped, queue open: the second add finds it full
    ks.add("s1", 1000, b"a" * 100, vec=VEC)                     # takes the one queue slot
    ks.add("s1", 2000, b"x" * 800, vec=VEC)                     # queue full: RAM only
    assert ("s1", 2000) in ks._ram_only_keys and ks.counts["queue_dropped"] == 1
    ks._q.get_nowait()
    ks.add("s1", 3000, b"y" * 800, vec=VEC)                     # evicts both earlier frames
    ram = {(k.session, k.t_ms) for k in ks._ram}
    assert ram == {("s1", 3000)}
    assert ("s1", 2000) not in ks._ram_only_keys
    assert len(ks.pindex) == 2      # ("s1", 1000) still has its disk write pending; ("s1", 2000) is nowhere and gone


def test_t353_concurrent_failed_writes_and_adds_keep_ring_index_keys_consistent(tmp_path):
    """Threaded variant: a failing writer races with adders that evict. At the end every RAM-only key is in the ring and the picture
    index holds exactly the ring's frames (nothing was written to disk)."""
    ks = _stopped_disk_store(tmp_path, ram_mb=4000 / 2**20, queue_max=10_000)
    ks._closed.clear()
    ks._db = _FailDB(ks._db)
    stop = threading.Event()

    def writer():
        while not stop.is_set() or not ks._q.empty():
            batch = []
            while len(batch) < 8:
                try:
                    batch.append(ks._q.get_nowait())
                except Exception:  # noqa: BLE001 - queue.Empty
                    break
            if batch:
                ks._write(batch)
            else:
                time.sleep(0.0005)

    def adder(j):
        for i in range(300):
            ks.add(f"t{j}", 1000 * i, b"p" * 400, vec=VEC)

    w = threading.Thread(target=writer)
    w.start()
    th = [threading.Thread(target=adder, args=(j,)) for j in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    stop.set()
    w.join(30)
    ram = {(k.session, k.t_ms) for k in ks._ram}
    print("ring", len(ram), "pindex", len(ks.pindex), "ram_only", len(ks._ram_only_keys), "failed", ks.counts["write_failed"])
    assert ks.counts["write_failed"] == 1200
    assert ks._ram_only_keys <= ram
    assert ks._ram_only_keys == ram
    assert len(ks.pindex) == len(ram)


# ---------------------------------------------------------------- 6b
def test_f24_c6b_defect_rollback_leaves_orphan_seg_ciphertext(tmp_path):
    ks = _stopped_disk_store(tmp_path, ram_mb=10)
    ks.add("s1", 60_000, b"z" * 5000, vec=VEC)
    ks._db = _FailDB(ks._db)
    ks._write([ks._ram[0]])
    sizes = [s.stat().st_size for s in _segs(tmp_path)]
    n_rows = ks._db._db.execute("SELECT COUNT(*) FROM kf").fetchone()[0]
    print("write_failed", ks.counts["write_failed"], "index rows", n_rows, "seg sizes", sizes)
    assert ks.counts["write_failed"] == 1
    assert n_rows == 0
    assert sum(sizes) == 0, f"{sum(sizes)} ciphertext bytes on disk with no index row"


def test_t353_rollback_truncates_existing_segment_back_to_its_offset(tmp_path):
    """A failed batch appended to a segment file that already holds a written frame: the file goes back to its size before the batch
    and the written frame still reads."""
    ks = _stopped_disk_store(tmp_path, ram_mb=10)
    ks.add("s1", 60_000, b"a" * 3000, vec=VEC)
    ks._write([ks._ram[0]])
    [seg] = _segs(tmp_path)
    before = seg.stat().st_size
    real = ks._db
    ks.add("s1", 61_000, b"b" * 3000, vec=VEC)                  # the same minute: the same file
    ks._db = _FailDB(real)
    ks._write([ks._ram[1]])
    ks._db = real
    print("size before", before, "after rollback", seg.stat().st_size)
    assert ks.counts["written"] == 1 and ks.counts["write_failed"] == 1
    assert seg.stat().st_size == before
    ks._ram.clear()
    got = ks.window(0, 120_000, "s1")
    assert [(k.t_ms, k.jpeg) for k in got] == [(60_000, b"a" * 3000)]


def test_t353_purge_deletes_old_segment_without_index_row(tmp_path):
    """Requirement 4: a `.seg` file of a minute older than the retention window with no index row (left by a crash or by a rollback
    before T353) is deleted by `purge`; a newer one and a non-minute file are kept."""
    now = 1_790_000_000.0
    ks = K.KeyframeStore(tmp_path, key=os.urandom(32), ram_mb=10, clock=lambda: now)
    old_t = round(now * 1000) - 40 * DAY_MS
    new_t = round(now * 1000) - 1 * DAY_MS
    d = tmp_path / K.DIR_NAME / "s9"
    d.mkdir(parents=True)
    old_seg, new_seg, other = d / f"{K.minute_of(old_t)}.seg", d / f"{K.minute_of(new_t)}.seg", d / "notes.seg"
    for p in (old_seg, new_seg, other):
        p.write_bytes(b"\0" * 64)
    ks.add("s1", new_t + 120_000, b"k" * 100, vec=VEC)          # a kept frame (another minute) with an index row
    ks.flush(5)
    ks.purge(30)
    left = sorted(p.name for p in _segs(tmp_path))
    ks.close()
    print("left", left)
    assert not old_seg.exists()
    assert new_seg.exists() and other.exists()
    assert len(left) == 3      # new_seg, notes.seg and the kept frame's file


def test_t353_purge_keeps_old_minute_file_with_index_row_until_rows_go(tmp_path):
    """A file of an old minute that an index row still names (a row with t_ms >= cutoff can only be of a newer minute, so this is the
    index-driven path) is deleted with its rows, as before."""
    t_now = [1_790_000_000.0]
    ks = K.KeyframeStore(tmp_path, key=os.urandom(32), ram_mb=10, clock=lambda: t_now[0])
    t0 = round(t_now[0] * 1000)
    ks.add("s1", t0, b"q" * 100, vec=VEC)
    ks.flush(5)
    assert ks.purge(30) == 0 and len(_segs(tmp_path)) == 1
    t_now[0] += 31 * 86400
    ks._ram.clear()
    assert ks.purge(30) == 1
    assert _segs(tmp_path) == []
    ks.close()


# ---------------------------------------------------------------- 5c (keyframes side)
def test_f24_c5c_defect_keyframes_index_has_no_auto_vacuum(tmp_path):
    ks = K.KeyframeStore(tmp_path, key=os.urandom(32))
    ks.close()
    c = sqlite3.connect(tmp_path / K.INDEX_NAME)
    mode = c.execute("PRAGMA auto_vacuum").fetchone()[0]
    c.close()
    print("auto_vacuum", mode)
    assert mode == 2, f"keyframes.sqlite auto_vacuum {mode} (2 = INCREMENTAL)"


def test_t353_existing_index_file_keeps_its_auto_vacuum_mode(tmp_path):
    """An index file created before T353 (auto_vacuum NONE, a table present) is not converted by the pragma in `_connect`."""
    c = sqlite3.connect(tmp_path / K.INDEX_NAME)
    c.execute("CREATE TABLE kf (session TEXT NOT NULL, t_ms INTEGER NOT NULL, file TEXT NOT NULL, off INTEGER NOT NULL, "
              "len INTEGER NOT NULL, tracks TEXT NOT NULL, PRIMARY KEY (session, t_ms))")
    c.commit()
    c.close()
    ks = K.KeyframeStore(tmp_path, key=os.urandom(32))
    mode = ks._db.execute("PRAGMA auto_vacuum").fetchone()[0]
    ks.add("s1", 1000, b"r" * 50, vec=VEC)
    ks.flush(5)
    ks.purge(0)      # incremental_vacuum on a NONE file is a no-op, not an error
    ks.close()
    assert mode == 0


def test_t353_purge_returns_freed_index_pages(tmp_path):
    now = 1_790_000_000.0
    ks = K.KeyframeStore(tmp_path, key=os.urandom(32), ram_mb=0.001, clock=lambda: now, queue_max=5000)
    t0 = round(now * 1000) - 40 * DAY_MS
    for i in range(2000):
        ks.add("s1", t0 + 1000 * i, b"v" * 20, tracks=[{"label": "person", "id": i, "box": [0, 0, 1, 1]}], vec=os.urandom(1024))
    ks.flush(30)
    pages_full = ks._db.execute("PRAGMA page_count").fetchone()[0]
    assert ks.purge(30) == 2000
    pages_after = ks._db.execute("PRAGMA page_count").fetchone()[0]
    free_after = ks._db.execute("PRAGMA freelist_count").fetchone()[0]
    ks.close()
    print("page_count full", pages_full, "after purge", pages_after, "freelist", free_after)
    assert free_after == 0
    assert pages_after < pages_full // 4


# ---------------------------------------------------------------- 6c control (not reproduced: unchanged)
def test_f24_c6c_ok_added_while_loading_no_duplicate_vectors(tmp_path):
    key = os.urandom(32)
    ks = K.KeyframeStore(tmp_path, key=key, ram_mb=10)
    for i in range(50):
        ks.add("s1", 1000 * i, b"a" * 100, vec=VEC)
    ks.close()
    ks2 = K.KeyframeStore(tmp_path, key=key, ram_mb=10)
    ks2.pindex = K.PicIndex()      # back to "index not loaded yet" (loaded False), as during a background load
    for i in range(50, 80):
        ks2.add("s1", 1000 * i, b"b" * 100, vec=VEC)
    ks2.flush(5)
    ks2.load_index()
    ks2.close()
    ks3 = K.KeyframeStore(tmp_path, key=key, ram_mb=10, index_load="background")
    for i in range(80, 400):
        ks3.add("s1", 1000 * i, b"c" * 100, vec=VEC)
    ks3._loader.join(10)
    ks3.flush(5)
    rows3 = ks3._db.execute("SELECT COUNT(*) FROM kf").fetchone()[0]
    ram_keys = {(k.session, k.t_ms) for k in ks3._ram}
    print("pindex", len(ks2.pindex), "| background pindex", len(ks3.pindex), "disk rows", rows3)
    assert len(ks2.pindex) == 80
    assert len(ks3.pindex) == len(ram_keys | {("s1", 1000 * i) for i in range(rows3)}) == 400
    ks3.close()


def test_t353_minute_of_matches_purge_parse():
    """The orphan purge reads a segment's minute back from its file name; the round trip is exact."""
    t = 1_790_000_123_456
    start = dt.datetime.strptime(K.minute_of(t), "%Y%m%d%H%M").replace(tzinfo=dt.UTC)
    ms = round(start.timestamp() * 1000)
    assert ms <= t < ms + 60_000
