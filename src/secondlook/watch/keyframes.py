"""T305: keyframes of the live stream, kept so a question about the past can look at the frames of its moment again.

One JPEG (long side at most LONG_SIDE) every `LV_KEYFRAME_S` seconds with the tracker boxes and labels in view. Two tiers:

- RAM: a ring for the live session, capped at `LV_KEYFRAME_MB` (oldest dropped).
- Disk (persistent, on the history root next to `memory.sqlite`): only with a key (`LV_MEMORY_KEY`, Modal Secret `lv-memory-key`);
  without it the disk tier is off and only RAM is used. Every JPEG is encrypted with AES-GCM (`cryptography`), associated data
  `<session>:<t_ms>`. Layout (chosen by `micro_bench`, see the ticket's Result): the frames of one session-minute go into one
  append-only segment file `keyframes/<session>/<YYYYmmddHHMM>.seg` (records: 4-byte length, 12-byte nonce, ciphertext) and an index
  table in `keyframes.sqlite` (WAL) holds (session, t_ms, file, offset, length, tracks). A closed minute's file never changes again,
  so a Volume commit uploads only the newest file and the small index, never one growing blob database.
- Writes never block the live loop: one writer thread and a bounded queue; a full queue drops the frame and counts it.
- The Volume `commit` is called at most every COMMIT_EVERY_S seconds (when something was written) and at close.
- Retention: `purge(keep_days)` (configs/history.yaml `keep_days`, passed in by the caller); `forget(session)` / `forget()` remove
  frames from RAM and disk.
- T308: picture search runs over a RAM index of the frames' CLIP vectors (`PicIndex`, float16 as stored), loaded from the encrypted
  disk tier at start, appended on `add`, trimmed by `purge` and `forget`. The vectors in RAM are plain, as the RAM ring's JPEGs are.

Nothing here logs a frame, a key or a box: log lines and `stats()` carry counts, sizes and timings only.
"""
from __future__ import annotations

import base64
import binascii
import collections
import contextlib
import dataclasses
import datetime as dt
import io
import json
import logging
import os
import pathlib
import queue
import re
import shutil
import sqlite3
import struct
import tempfile
import threading
import time
from collections.abc import Callable

log = logging.getLogger("secondlook.keyframes")

KEYFRAME_S = 1.0             # LV_KEYFRAME_S default: one keyframe per this many seconds
KEYFRAME_MB = 300.0          # LV_KEYFRAME_MB default: the RAM ring's cap
LONG_SIDE = 640              # a keyframe's long side at most this (never enlarged)
JPEG_QUALITY = 85            # only when a frame has to be shrunk (a frame that fits is kept as it came: no extra JPEG generation)
QUEUE_MAX = 64               # frames waiting for the disk writer; a full queue drops the frame (counted)
COMMIT_EVERY_S = 30.0        # Volume commits at most this often (and at close)
NONCE_BYTES = 12
KEY_ENV = "LV_MEMORY_KEY"
DB_MAGIC = b"LVENCv1\x00"
DIR_NAME = "keyframes"
INDEX_NAME = "keyframes.sqlite"
MAX_WINDOW = 8               # frames a window read returns at most (the re-look takes 4-8)
_HEADER = struct.Struct(">I")


VEC_DTYPE = "<f2"            # T307: a keyframe's CLIP vector as stored (float16: 1 KB for 512-d; scored in float32)
SCORE_CHUNK = 50_000         # T307: picture search scores this many vectors at a time (memory bound: ~150 MB, not all frames at once)
PIC_BLOCK = 65_536           # T308: rows per block of the RAM picture index (grows a block at a time: no doubling copy at 30 days)
PIC_MARGIN = 2e-3            # T308: |float16 product - float32 product| bound for unit vectors (measured worst 2.7e-4 at 512-d,
#                              cache/t308/f16_err.py); the coarse pass keeps every row within this of the k-th, then scores exactly
LOAD_CHUNK = 20_000          # T308: index rows read and decrypted per step of the index load (the disk lock is released between steps)


@dataclasses.dataclass(frozen=True)
class Keyframe:
    session: str
    t_ms: int                 # UTC capture time, ms
    jpeg: bytes
    tracks: tuple = ()        # ({"label", "id", "box": [x1, y1, x2, y2] in pixels of this JPEG}, ...)
    vec: bytes | None = None  # T307: the frame's CLIP vector (VEC_DTYPE bytes) or None; encrypted on disk like the JPEG


def vec_bytes(v) -> bytes:
    import numpy as np
    return np.asarray(v, dtype=np.float32).reshape(-1).astype(VEC_DTYPE).tobytes()


def load_key(env=None) -> bytes | None:
    """The AES-GCM key from `LV_MEMORY_KEY` (url-safe or standard base64 of 16, 24 or 32 bytes; a Fernet key is 32 bytes and works);
    None when unset. A key that does not decode is an error (the message never contains it)."""
    env = os.environ if env is None else env
    raw = (env.get(KEY_ENV) or "").strip()
    if not raw:
        return None
    for dec in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            k = dec(raw + "=" * (-len(raw) % 4))
        except (binascii.Error, ValueError):
            continue
        if len(k) in (16, 24, 32):
            return k
    raise ValueError(f"{KEY_ENV} is not base64 of a 16, 24 or 32 byte key")


class EncryptedSqlite:
    """At-rest AES-GCM envelope around a SQLite file so WAL and FTS5 run on a private 0700 temp file.

    When `key` is None, `work_path` is `db_path` directly and `seal`/`cleanup` are no-ops.
    """

    def __init__(self, db_path, key: bytes | None = None) -> None:
        self.db_path = pathlib.Path(db_path)
        self._lock = threading.Lock()
        self._closed = False
        self._migrated_legacy = False
        self._tmp_dir: pathlib.Path | None = None
        if key is None:
            self._aead = None
            self._aad = b""
            self.work_path = self.db_path
            return
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self._aead = AESGCM(key)
        self._aad = self.db_path.name.encode()
        self._tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="lv-db-"))
        os.chmod(self._tmp_dir, 0o700)
        self.work_path = self._tmp_dir / self.db_path.name
        if self.db_path.exists():
            raw = self.db_path.read_bytes()
            if raw.startswith(DB_MAGIC):
                n_off = len(DB_MAGIC)
                pt = self._aead.decrypt(raw[n_off:n_off + NONCE_BYTES], raw[n_off + NONCE_BYTES:], self._aad)
                self.work_path.write_bytes(pt)
            elif raw.startswith(b"SQLite format 3\x00"):
                wal = pathlib.Path(f"{self.db_path}-wal")
                if wal.exists():
                    tmp = sqlite3.connect(str(self.db_path), timeout=10)
                    try:
                        tmp.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    finally:
                        tmp.close()
                    raw = self.db_path.read_bytes()
                self.work_path.write_bytes(raw)
                self._migrated_legacy = True
            elif len(raw) > 0:
                raise ValueError(f"Unrecognized database envelope in {self.db_path.name}")

    def seal(self) -> None:
        """Encrypt `work_path` with a fresh 12-byte nonce and atomically replace `db_path`."""
        if self._aead is None:
            return
        with self._lock:
            if self._closed or not self.work_path.exists():
                return
            pt = self.work_path.read_bytes()
            nonce = os.urandom(NONCE_BYTES)
            blob = DB_MAGIC + nonce + self._aead.encrypt(nonce, pt, self._aad)
            tmp = self.db_path.with_name(f"{self.db_path.name}.enc.tmp")
            tmp.write_bytes(blob)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.db_path)
            if self._migrated_legacy:
                for ext in ("-wal", "-shm"):
                    pathlib.Path(f"{self.db_path}{ext}").unlink(missing_ok=True)
                self._migrated_legacy = False

    def cleanup(self) -> None:
        """Remove the private temp directory after the store is closed."""
        with self._lock:
            self._closed = True
            if self._tmp_dir is not None:
                shutil.rmtree(self._tmp_dir, ignore_errors=True)
                self._tmp_dir = None

    @contextlib.contextmanager
    def read_path(self):
        """Yield a readable SQLite path, decrypting into a transient 0700 dir if already closed."""
        with self._lock:
            if not self._closed or self._aead is None:
                yield self.work_path
                return
        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="lv-db-ro-"))
        os.chmod(tmp_dir, 0o700)
        try:
            p = tmp_dir / self.db_path.name
            raw = self.db_path.read_bytes()
            if raw.startswith(DB_MAGIC):
                n_off = len(DB_MAGIC)
                pt = self._aead.decrypt(raw[n_off:n_off + NONCE_BYTES], raw[n_off + NONCE_BYTES:], self._aad)
                p.write_bytes(pt)
            else:
                p.write_bytes(raw)
            yield p
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def fit_jpeg(jpeg: bytes, long_side: int = LONG_SIDE) -> tuple[bytes, float]:
    """-> (jpeg, scale): the frame as it is when its long side fits (scale 1.0), else shrunk (INTER_AREA) and encoded once."""
    from PIL import Image
    with Image.open(io.BytesIO(jpeg)) as im:
        w, h = im.size
        if max(w, h) <= long_side:
            return jpeg, 1.0
        k = long_side / max(w, h)
        small = im.convert("RGB").resize((max(1, round(w * k)), max(1, round(h * k))), Image.Resampling.BOX)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue(), k


def safe_name(session: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(session))[:120] or "_"


def minute_of(t_ms: int) -> str:
    return dt.datetime.fromtimestamp(t_ms / 1000.0, dt.UTC).strftime("%Y%m%d%H%M")


def even_pick(items: list, n: int) -> list:
    """`n` items spread evenly over `items` (first and last kept), in order; all of them when there are at most `n`."""
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


class _Block:
    __slots__ = ("alive", "mat", "n", "sess", "t")

    def __init__(self, dim: int) -> None:
        import numpy as np
        self.mat = np.zeros((PIC_BLOCK, dim), dtype=VEC_DTYPE)
        self.t = np.zeros(PIC_BLOCK, dtype=np.int64)
        self.sess = np.zeros(PIC_BLOCK, dtype=np.int32)
        self.alive = np.zeros(PIC_BLOCK, dtype=bool)
        self.n = 0


class PicIndex:
    """T308: the keyframes' CLIP vectors in RAM (float16, as stored), so a picture search over 30 days is one pass over a matrix instead
    of a scan of the encrypted disk index (T307, M192: ~14 s at 30 days). Rows live in blocks of PIC_BLOCK (session code, time,
    alive flag next to each vector); dropped rows are masked, empty blocks freed, and the blocks compacted when a quarter is dead.
    A search scores the window's rows with a float16 product (torch on the CPU; numpy float32 when torch is missing), keeps every row
    within PIC_MARGIN of the k-th score, and scores those again in float32 exactly as `KeyframeStore.nearest_disk` does, so the result
    is the disk scan's (ties: in index order). One lock; nothing here logs a vector or a time."""

    def __init__(self) -> None:
        self.dim: int | None = None
        self.loaded = False
        self._lock = threading.Lock()
        self._blocks: list[_Block] = []
        self._vocab: dict[str, int] = {}
        self._names: list[str] = []
        self.n_alive = 0
        self.n_bad = 0            # vectors of another length than the first (not indexed)

    def __len__(self) -> int:
        return self.n_alive

    def nbytes(self) -> int:
        return sum(b.mat.nbytes + b.t.nbytes + b.sess.nbytes + b.alive.nbytes for b in self._blocks)

    def put(self, session: str, t_ms: int, vec: bytes) -> None:
        self.put_many([(session, t_ms, vec)])

    def put_many(self, items: list[tuple[str, int, bytes]]) -> int:
        """[(session, t_ms, VEC_DTYPE bytes)] appended (the caller never puts a frame twice). -> rows added."""
        import numpy as np
        with self._lock:
            if items and self.dim is None:
                self.dim = len(items[0][2]) // 2
            ok = [x for x in items if len(x[2]) == 2 * self.dim]
            self.n_bad += len(items) - len(ok)
            if not ok:
                return 0
            codes = []
            for s, _t, _v in ok:
                code = self._vocab.get(s)
                if code is None:
                    code = self._vocab[s] = len(self._names)
                    self._names.append(s)
                codes.append(code)
            mat = np.frombuffer(b"".join(v for _s, _t, v in ok), dtype=VEC_DTYPE).reshape(len(ok), self.dim)
            self._append(mat, np.array([int(t) for _s, t, _v in ok], dtype=np.int64), np.array(codes, dtype=np.int32))
            self.n_alive += len(ok)
            return len(ok)

    def _append(self, mat, t, sess) -> None:
        """Under the lock: rows onto the tail block (new blocks as they fill)."""
        at = 0
        while at < len(t):
            if not self._blocks or self._blocks[-1].n == PIC_BLOCK:
                self._blocks.append(_Block(self.dim))
            b = self._blocks[-1]
            take = min(len(t) - at, PIC_BLOCK - b.n)
            lo, hi = b.n, b.n + take
            b.mat[lo:hi], b.t[lo:hi], b.sess[lo:hi], b.alive[lo:hi] = mat[at: at + take], t[at: at + take], sess[at: at + take], True
            b.n = hi
            at += take

    def _drop_where(self, mask_of) -> int:
        """Under the lock: rows where `mask_of(block)` (over its first n rows) is true are dropped. -> rows dropped."""
        gone = 0
        for b in self._blocks:
            m = mask_of(b) & b.alive[: b.n]
            k = int(m.sum())
            if k:
                b.alive[: b.n][m] = False
                gone += k
        self.n_alive -= gone
        self._blocks = [b for b in self._blocks if b.alive[: b.n].any() or (b is self._blocks[-1] and b.n < PIC_BLOCK)]
        slots = sum(b.n for b in self._blocks)
        if slots > PIC_BLOCK and self.n_alive < 0.75 * slots:
            self._compact()
        return gone

    def _compact(self) -> None:
        """Under the lock: the live rows into new blocks, in order, one old block at a time (the peak is one block, not a copy of all)."""
        old, self._blocks = self._blocks, []
        for b in old:
            idx = b.alive[: b.n].nonzero()[0]
            self._append(b.mat[idx], b.t[idx], b.sess[idx])

    def drop(self, session: str, t_ms: int) -> int:
        with self._lock:
            code = self._vocab.get(session)
            if code is None:
                return 0
            return self._drop_where(lambda b: (b.t[: b.n] == int(t_ms)) & (b.sess[: b.n] == code))

    def drop_session(self, session: str | None) -> int:
        """Every row of `session`; None: every row."""
        with self._lock:
            if session is None:
                n, self._blocks, self.n_alive = self.n_alive, [], 0
                return n
            code = self._vocab.get(session)
            return 0 if code is None else self._drop_where(lambda b: b.sess[: b.n] == code)

    def drop_before(self, cutoff_ms: int) -> int:
        with self._lock:
            return self._drop_where(lambda b: b.t[: b.n] < int(cutoff_ms))

    def search(self, q, lo_ms: int, hi_ms: int, session: str | None = None, k: int = 20) -> list[dict]:
        """The `k` rows of [lo_ms, hi_ms] (of `session` when given) nearest to `q` by cosine, best first: [{"session", "t_ms",
        "score"}] (the shape of `KeyframeStore.nearest`)."""
        import numpy as np

        from secondlook.watch import recall
        qv = recall.unit(q)[0]
        with self._lock:
            if k <= 0 or not self._blocks or self.dim is None or len(qv) != self.dim:
                return []
            code = self._vocab.get(session) if session is not None else None
            if session is not None and code is None:
                return []
            parts = []      # (block, row indices, coarse scores)
            for b in self._blocks:
                t = b.t[: b.n]
                m = b.alive[: b.n] & (t >= int(lo_ms)) & (t <= int(hi_ms))
                if code is not None:
                    m &= b.sess[: b.n] == code
                idx = m.nonzero()[0]
                if len(idx):
                    whole = 4 * len(idx) >= b.n      # most of the block: score it all and pick, else gather the rows first
                    c = _coarse(b.mat[: b.n] if whole else b.mat[idx], qv)
                    parts.append((b, idx, c[idx] if whole else c))
            if not parts:
                return []
            coarse = np.concatenate([c for _, _, c in parts])
            if len(coarse) > k:
                kth = float(np.partition(-coarse, k - 1)[k - 1]) * -1.0
                keep = coarse >= kth - PIC_MARGIN
            else:
                keep = np.ones(len(coarse), dtype=bool)
            rows, meta, at = [], [], 0
            for b, idx, c in parts:
                sel = idx[keep[at: at + len(c)]]
                at += len(c)
                if len(sel):
                    rows.append(b.mat[sel])
                    meta += [(int(tt), int(ss)) for tt, ss in zip(b.t[sel], b.sess[sel], strict=True)]
            mat = np.concatenate(rows).astype(np.float32)
            hits = recall.top_k(mat, qv, k)
            return [{"session": self._names[meta[i][1]], "t_ms": meta[i][0], "score": round(s, 4)} for i, s in hits]

    def stats(self) -> dict:
        with self._lock:
            return {"loaded": self.loaded, "frames": self.n_alive, "blocks": len(self._blocks), "mb": round(self.nbytes() / 2**20, 1),
                    "bad_dim": self.n_bad}


def _coarse(mat, qv):
    """Scores of the float16 rows `mat` against the unit vector `qv`: a float16 product (torch, CPU; within PIC_MARGIN of the float32
    one), or float32 with numpy when torch is missing."""
    import numpy as np
    try:
        import torch
    except ImportError:
        return mat.astype(np.float32) @ qv
    return torch.mv(torch.from_numpy(np.ascontiguousarray(mat)), torch.from_numpy(np.ascontiguousarray(qv)).half()).float().numpy()


class KeyframeStore:
    """The two tiers. `root` None or `key` None: RAM only. `commit()` is the Volume commit (or nothing)."""

    def __init__(self, root=None, key: bytes | None = None, ram_mb: float = KEYFRAME_MB, commit: Callable[[], None] | None = None,
                 commit_every_s: float = COMMIT_EVERY_S, queue_max: int = QUEUE_MAX, clock: Callable[[], float] = time.time,
                 mono: Callable[[], float] = time.monotonic, index_load: str = "now") -> None:
        """T308: `index_load` = how the RAM picture index (`PicIndex`) gets the disk tier's vectors: "now" (in this call) or
        "background" (a thread; `nearest` scans the disk until it is done: the live service, which must not wait at start)."""
        self.ram_cap = int(ram_mb * 1024 * 1024)
        self.clock, self.mono = clock, mono
        self.commit_fn, self.commit_every_s = commit, commit_every_s
        self._ram: collections.deque[Keyframe] = collections.deque()
        self._ram_bytes = 0
        self._rlock = threading.Lock()
        self.counts = {"added": 0, "ram_dropped": 0, "queue_dropped": 0, "written": 0, "write_failed": 0, "commits": 0,
                       "commit_failed": 0, "disk_reads": 0, "read_failed": 0, "forgotten": 0, "purged": 0}
        self.write_s: collections.deque[float] = collections.deque(maxlen=500)
        self.disk = root is not None and key is not None
        self.root = pathlib.Path(root) if root is not None else None
        self._q: queue.Queue = queue.Queue(maxsize=max(1, queue_max))
        self._dlock = threading.RLock()          # the disk tier: writer, forget, purge
        self._closed = threading.Event()
        self._dirty = False
        self._last_commit = mono()
        self._thread: threading.Thread | None = None
        if self.disk:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self._aead = AESGCM(key)
            (self.root / DIR_NAME).mkdir(parents=True, exist_ok=True)
            self._db = self._connect()
            self._db.executescript(
                "CREATE TABLE IF NOT EXISTS kf (session TEXT NOT NULL, t_ms INTEGER NOT NULL, file TEXT NOT NULL, off INTEGER NOT NULL, "
                "len INTEGER NOT NULL, tracks TEXT NOT NULL, PRIMARY KEY (session, t_ms));"
                "CREATE INDEX IF NOT EXISTS kf_t ON kf (t_ms);")
            if "vec" not in [r[1] for r in self._db.execute("PRAGMA table_info(kf)")]:      # T307: an index written before T307
                self._db.execute("ALTER TABLE kf ADD COLUMN vec BLOB")
            self._thread = threading.Thread(target=self._run, name="keyframes", daemon=True)
            self._thread.start()
        # T308: the picture index in RAM. RAM only: it holds the ring's vectors (a frame leaving the ring leaves it). With the disk tier:
        # every stored vector, loaded once here; frames the disk never got (queue full, write failed) leave it with the ring.
        self.pindex = PicIndex()
        self.index_load_s: float | None = None
        self._ram_only_keys: set[tuple] = set()
        self._added_while_loading: set[tuple] = set()
        self._loader: threading.Thread | None = None
        if not self.disk:
            self.pindex.loaded = True
        elif index_load == "background":
            self._loader = threading.Thread(target=self.load_index, name="keyframes-index", daemon=True)
            self._loader.start()
        else:
            self.load_index()

    # ------------------------------------------------------------ writes
    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.root / INDEX_NAME), check_same_thread=False, isolation_level=None, timeout=10)
        # T353 (F24 5c): a new index file is created with auto_vacuum=INCREMENTAL, so `purge` can hand freed pages back with
        # `PRAGMA incremental_vacuum`. SQLite applies this pragma only before the first table exists (or at a VACUUM): an index file
        # created before T353 keeps auto_vacuum=NONE (its free pages are reused, the file stays at its peak size).
        db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        return db

    def add(self, session: str, t_ms: int, jpeg: bytes, tracks=(), vec: bytes | None = None) -> None:
        """One keyframe: into the RAM ring (oldest out past the cap) and, with the disk tier, onto the writer's queue (never blocks).
        T307: `vec` (VEC_DTYPE bytes) is the frame's CLIP vector, kept and removed with it."""
        kf = Keyframe(str(session), int(t_ms), bytes(jpeg), tuple(dict(t) for t in tracks), None if vec is None else bytes(vec))
        # T353 (F24 6a): the ring, the picture index and `_ram_only_keys` change in one `_rlock` section, so another thread (the
        # writer's failure path, forget, purge) never sees a frame that is in one of them and not in the others. The queue put is in
        # the same section (it never blocks): a frame the queue refuses gets its key before any later add can evict it.
        with self._rlock:
            self._ram.append(kf)
            self._ram_bytes += len(kf.jpeg)
            while self._ram_bytes > self.ram_cap and len(self._ram) > 1:
                old = self._ram.popleft()
                self._ram_bytes -= len(old.jpeg)
                self.counts["ram_dropped"] += 1
                key = (old.session, old.t_ms)
                if not self.disk or key in self._ram_only_keys:      # T308: a frame that is nowhere any more is no picture candidate
                    if old.vec is not None:
                        self.pindex.drop(*key)
                    self._ram_only_keys.discard(key)
            self.counts["added"] += 1
            if kf.vec is not None:      # T308: under the ring's lock, so the index load sees it in `_added_while_loading`
                self.pindex.put(kf.session, kf.t_ms, kf.vec)
                if not self.pindex.loaded:
                    self._added_while_loading.add((kf.session, kf.t_ms))
            if self.disk and not self._closed.is_set():
                try:
                    self._q.put_nowait(kf)
                except queue.Full:
                    self.counts["queue_dropped"] += 1
                    self._ram_only_keys.add((kf.session, kf.t_ms))

    def _run(self) -> None:
        while True:
            try:
                first = self._q.get(timeout=1.0)
            except queue.Empty:
                first = None
            batch = [first] if first is not None else []
            while len(batch) < 256:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            if batch:
                self._write(batch)
            self._maybe_commit(force=False)
            if self._closed.is_set() and self._q.empty():
                return

    def _write(self, batch: list[Keyframe]) -> None:
        t0 = time.perf_counter()
        with self._dlock:
            rows = []
            files: dict[pathlib.Path, io.BufferedWriter] = {}
            starts: dict[pathlib.Path, int] = {}      # T353 (F24 6b): each segment file's size before this batch, for the rollback
            try:
                for kf in batch:
                    rel = f"{DIR_NAME}/{safe_name(kf.session)}/{minute_of(kf.t_ms)}.seg"
                    path = self.root / rel
                    fh = files.get(path)
                    if fh is None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        fh = files[path] = open(path, "ab")      # noqa: SIM115 - closed below
                        starts[path] = fh.tell()
                    nonce = os.urandom(NONCE_BYTES)
                    blob = nonce + self._aead.encrypt(nonce, kf.jpeg, f"{kf.session}:{kf.t_ms}".encode())
                    off = fh.tell()
                    fh.write(_HEADER.pack(len(blob)) + blob)
                    vec = None
                    if kf.vec is not None:      # T307: encrypted like the frame (its own nonce; associated data <session>:<t_ms>:vec)
                        n2 = os.urandom(NONCE_BYTES)
                        vec = n2 + self._aead.encrypt(n2, kf.vec, f"{kf.session}:{kf.t_ms}:vec".encode())
                    n3 = os.urandom(NONCE_BYTES)
                    tracks_blob = (
                        n3 + self._aead.encrypt(n3, json.dumps(list(kf.tracks)).encode(), f"{kf.session}:{kf.t_ms}:tracks".encode())
                    ).hex()
                    rows.append((kf.session, kf.t_ms, rel, off + _HEADER.size, len(blob), tracks_blob, vec))
                for fh in files.values():
                    fh.flush()
                self._db.execute("BEGIN")
                self._db.executemany("INSERT OR REPLACE INTO kf (session, t_ms, file, off, len, tracks, vec) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                     rows)
                self._db.execute("COMMIT")
                self.counts["written"] += len(rows)
                self._dirty = True
            except Exception as e:  # noqa: BLE001 - counted; the live loop never sees it
                with contextlib.suppress(Exception):
                    self._db.execute("ROLLBACK")
                # T353 (F24 6b): the batch's bytes come off its segment files (closed first, so no buffered write lands after the
                # truncate), so no ciphertext stays on disk without an index row; a file the batch created is removed.
                truncated = True
                for path, fh in files.items():
                    with contextlib.suppress(Exception):
                        fh.close()
                    try:
                        if starts.get(path, 0) == 0:
                            path.unlink(missing_ok=True)
                        else:
                            os.truncate(path, starts[path])
                    except OSError:
                        truncated = False
                self.counts["write_failed"] += len(batch)
                log.warning("keyframes: a batch of %d was not written (%s)%s", len(batch), type(e).__name__,
                            "" if truncated else "; a segment file was not truncated back")
                # T308: these frames live in the ring only (or nowhere: then out of the picture index). T353 (F24 6a): the snapshot,
                # the keys and the index drops in one `_rlock` section, so a frame `add` evicts meanwhile gets neither key nor vector.
                with self._rlock:
                    in_ring = {(k.session, k.t_ms) for k in self._ram}
                    for kf in batch:
                        if (kf.session, kf.t_ms) in in_ring:
                            self._ram_only_keys.add((kf.session, kf.t_ms))
                        elif kf.vec is not None:
                            self.pindex.drop(kf.session, kf.t_ms)
            finally:
                for fh in files.values():
                    with contextlib.suppress(Exception):
                        fh.close()
        self.write_s.append(time.perf_counter() - t0)

    def _maybe_commit(self, force: bool) -> None:
        if self.commit_fn is None or not self._dirty:
            return
        if not force and self.mono() - self._last_commit < self.commit_every_s:
            return
        with self._dlock:
            with contextlib.suppress(Exception):
                self._db.execute("PRAGMA wal_checkpoint(PASSIVE)")
            self._dirty = False
            self._last_commit = self.mono()
        try:
            self.commit_fn()
            self.counts["commits"] += 1
        except Exception as e:  # noqa: BLE001
            self.counts["commit_failed"] += 1
            self._dirty = True
            log.warning("keyframes: Volume commit failed (%s)", type(e).__name__)

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until the writer's queue is empty (or `timeout`)."""
        end = time.monotonic() + timeout
        while self.disk and not self._q.empty() and time.monotonic() < end:
            time.sleep(0.02)
        with self._dlock:      # a batch in flight finishes before this returns
            pass
        return self._q.empty()

    def close(self) -> None:
        """The queue written, the last Volume commit, the writer stopped."""
        if self._thread is not None:
            self.flush(15.0)
            self._closed.set()
            self._thread.join(timeout=15)
            self._maybe_commit(force=True)
            with contextlib.suppress(Exception):
                self._db.close()
        self._closed.set()

    def load_index(self) -> int:
        """T308: every vector of the disk tier into the picture index, LOAD_CHUNK index rows at a time under the disk lock (a forget or
        purge runs between two steps and sees a consistent index); frames added meanwhile are in it already and are skipped. A vector
        that does not decrypt is skipped and counted (`read_failed`). -> vectors loaded."""
        t0 = time.perf_counter()
        n, last = 0, 0
        try:
            while True:
                with self._dlock:
                    rows = self._db.execute("SELECT rowid, session, t_ms, vec FROM kf WHERE rowid > ? AND vec IS NOT NULL ORDER BY rowid "
                                            "LIMIT ?", (last, LOAD_CHUNK)).fetchall()
                    if not rows:
                        break
                    last = rows[-1][0]
                    items = []
                    for _rid, s, t, blob in rows:
                        if (s, int(t)) in self._added_while_loading:
                            continue
                        try:
                            items.append((s, int(t), self._aead.decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], f"{s}:{t}:vec".encode())))
                        except Exception:  # noqa: BLE001 - a damaged vector (or another key) is skipped and counted
                            self.counts["read_failed"] += 1
                    n += self.pindex.put_many(items)
        except Exception as e:  # noqa: BLE001 - the index stays unloaded: `nearest` keeps scanning the disk
            log.warning("keyframes: the picture index did not load (%s); picture search scans the disk", type(e).__name__)
            return n
        with self._rlock:
            self.pindex.loaded = True
            self._added_while_loading.clear()
        self.index_load_s = round(time.perf_counter() - t0, 2)
        log.info("keyframes: picture index loaded: %d vectors in %.2f s", n, self.index_load_s)
        return n

    # ------------------------------------------------------------ reads
    def _ram_window(self, lo: int, hi: int, session: str | None) -> list[Keyframe]:
        with self._rlock:
            return [k for k in self._ram if lo <= k.t_ms <= hi and (session is None or k.session == session)]

    def _disk_index(self, lo: int, hi: int, session: str | None) -> list[tuple]:
        db = sqlite3.connect(str(self.root / INDEX_NAME), check_same_thread=False, isolation_level=None, timeout=10)
        try:
            if session is None:
                cur = db.execute("SELECT session, t_ms, file, off, len, tracks FROM kf WHERE t_ms BETWEEN ? AND ? ORDER BY t_ms", (lo, hi))
            else:
                cur = db.execute("SELECT session, t_ms, file, off, len, tracks FROM kf WHERE session = ? AND t_ms BETWEEN ? AND ? "
                                 "ORDER BY t_ms", (session, lo, hi))
            return cur.fetchall()
        finally:
            db.close()

    def _decode_tracks(self, session: str, t_ms: int, raw) -> tuple:
        if isinstance(raw, bytes):
            pt = self._aead.decrypt(raw[:NONCE_BYTES], raw[NONCE_BYTES:], f"{session}:{t_ms}:tracks".encode())
            return tuple(json.loads(pt))
        if isinstance(raw, str):
            if raw.lstrip().startswith("["):
                return tuple(json.loads(raw))
            try:
                blob = bytes.fromhex(raw)
            except ValueError:
                blob = base64.b64decode(raw)
            pt = self._aead.decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], f"{session}:{t_ms}:tracks".encode())
            return tuple(json.loads(pt))
        raise ValueError("unexpected tracks value")

    def _read(self, rows: list[tuple]) -> list[Keyframe]:
        out = []
        handles: dict[str, io.BufferedReader] = {}
        try:
            for session, t_ms, rel, off, n, tracks in rows:
                try:
                    fh = handles.get(rel)
                    if fh is None:
                        fh = handles[rel] = open(self.root / rel, "rb")      # noqa: SIM115 - closed below
                    fh.seek(off)
                    blob = fh.read(n)
                    jpeg = self._aead.decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], f"{session}:{t_ms}".encode())
                    out.append(Keyframe(session, int(t_ms), jpeg, self._decode_tracks(session, int(t_ms), tracks)))
                    self.counts["disk_reads"] += 1
                except Exception:  # noqa: BLE001 - a missing or damaged frame is skipped and counted
                    self.counts["read_failed"] += 1
        finally:
            for fh in handles.values():
                fh.close()
        return out

    def window(self, lo_ms: int, hi_ms: int, session: str | None = None, n: int = MAX_WINDOW) -> list[Keyframe]:
        """Up to `n` keyframes of [lo_ms, hi_ms] spread evenly, in time order: RAM first, the disk tier for what RAM no longer (or
        never: another session) holds. Only the chosen frames are read from disk and decrypted."""
        lo, hi = int(lo_ms), int(hi_ms)
        ram = self._ram_window(lo, hi, session)
        have = {(k.session, k.t_ms) for k in ram}
        idx = [r for r in self._disk_index(lo, hi, session) if (r[0], r[1]) not in have] if self.disk else []
        merged = sorted([(k.t_ms, k.session, k) for k in ram] + [(r[1], r[0], r) for r in idx], key=lambda x: (x[0], x[1]))
        chosen = even_pick(merged, n)
        disk = self._read([x[2] for x in chosen if not isinstance(x[2], Keyframe)]) if self.disk else []
        got = {(k.session, k.t_ms): k for k in disk}
        out = []
        for t, s, item in chosen:
            k = item if isinstance(item, Keyframe) else got.get((s, t))
            if k is not None:
                out.append(k)
        return out

    def nearest(self, q, lo_ms: int, hi_ms: int, session: str | None = None, k: int = 20) -> list[dict]:
        """T307: picture search. The `k` keyframes of [lo_ms, hi_ms] whose CLIP vectors are nearest to `q` (a unit vector in the same
        space, e.g. a text's CLIP embedding) by cosine, best first: [{"session", "t_ms", "score"}]. Frames without a vector are not
        candidates. T308: from the RAM picture index (`PicIndex`) once it is loaded; before that, `nearest_disk`."""
        if self.pindex.loaded:
            return self.pindex.search(q, lo_ms, hi_ms, session, k)
        return self.nearest_disk(q, lo_ms, hi_ms, session, k)

    def nearest_disk(self, q, lo_ms: int, hi_ms: int, session: str | None = None, k: int = 20) -> list[dict]:
        """T307's picture search: RAM vectors are used as they are; the disk tier's (frames RAM no longer holds) are decrypted from the
        index (no JPEG is read). Scored SCORE_CHUNK vectors at a time (the same result as one matrix; memory stays bounded)."""
        import numpy as np

        from secondlook.watch import recall
        lo, hi = int(lo_ms), int(hi_ms)
        qv = recall.unit(q)[0]
        with self._rlock:
            ram = [(k_.session, k_.t_ms, k_.vec) for k_ in self._ram if lo <= k_.t_ms <= hi and k_.vec is not None
                   and (session is None or k_.session == session)]
        have = {(s, t) for s, t, _ in ram}
        keys, vecs = [(s, t) for s, t, _ in ram], [v for _, _, v in ram]
        best: list[tuple[float, int, tuple]] = []      # (-score, candidate number, key) of the chunks scored so far
        done = 0

        def score_chunk() -> None:
            nonlocal keys, vecs, best, done
            if vecs:
                mat = np.frombuffer(b"".join(vecs), dtype=VEC_DTYPE).reshape(len(vecs), -1).astype(np.float32)
                best = sorted(best + [(-s, done + i, keys[i]) for i, s in recall.top_k(mat, qv, k)])[:k]
                done += len(vecs)
            keys, vecs = [], []
        if self.disk:
            db = sqlite3.connect(str(self.root / INDEX_NAME), check_same_thread=False, isolation_level=None, timeout=10)
            try:
                sql = "SELECT session, t_ms, vec FROM kf WHERE vec IS NOT NULL AND t_ms BETWEEN ? AND ?"
                args: list = [lo, hi]
                if session is not None:
                    sql += " AND session = ?"
                    args.append(session)
                for s, t, blob in db.execute(sql, args):
                    if (s, t) in have:
                        continue
                    try:
                        vecs.append(self._aead.decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], f"{s}:{t}:vec".encode()))
                        keys.append((s, int(t)))
                    except Exception:  # noqa: BLE001 - a damaged vector is skipped and counted
                        self.counts["read_failed"] += 1
                    if len(vecs) >= SCORE_CHUNK:
                        score_chunk()
            finally:
                db.close()
        score_chunk()
        return [{"session": key[0], "t_ms": key[1], "score": round(-neg, 4)} for neg, _, key in best]

    def stats(self) -> dict:
        with self._rlock:
            ram_n, ram_b = len(self._ram), self._ram_bytes
        w = sorted(self.write_s)
        return {"disk": self.disk, "ram_frames": ram_n, "ram_mb": round(ram_b / 2**20, 2), "queued": self._q.qsize(),
                "write_p50_ms": round(1000 * w[len(w) // 2], 2) if w else None, **self.counts,
                "picture_index": {**self.pindex.stats(), "load_s": self.index_load_s}}

    # ------------------------------------------------------------ retention, forget
    def _ram_only(self, keys: list[tuple]) -> int:
        """How many of these RAM frames have no disk copy (a frame in both tiers counts once)."""
        if not self.disk or not keys:
            return len(keys)
        with self._dlock:
            return sum(1 for s, t in keys if not self._db.execute("SELECT 1 FROM kf WHERE session = ? AND t_ms = ?", (s, t)).fetchone())

    def forget(self, session: str | None = None) -> int:
        """Every keyframe of `session` (None: all of them) out of RAM and off the disk. -> frames removed."""
        if self.disk:
            self.flush(5.0)
        with self._rlock:      # T353 (F24 6a): ring, RAM-only keys and their vectors change together
            keep = [k for k in self._ram if session is not None and k.session != session]
            gone = [(k.session, k.t_ms) for k in self._ram if not (session is not None and k.session != session)]
            self._ram = collections.deque(keep)
            self._ram_bytes = sum(len(k.jpeg) for k in keep)
            if not self.disk:
                self.pindex.drop_session(session)
            else:
                for key in gone:
                    if key in self._ram_only_keys:      # held nowhere else: out of the picture index now, not after the disk step
                        self.pindex.drop(*key)
            self._ram_only_keys = {x for x in self._ram_only_keys if session is not None and x[0] != session}
        n = self._ram_only(gone)
        if self.disk:
            with self._dlock:
                if session is None:
                    n += self._db.execute("SELECT COUNT(*) FROM kf").fetchone()[0]
                    self._db.execute("DELETE FROM kf")
                    target = self.root / DIR_NAME
                    shutil.rmtree(target, ignore_errors=True)
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    n += self._db.execute("SELECT COUNT(*) FROM kf WHERE session = ?", (session,)).fetchone()[0]
                    self._db.execute("DELETE FROM kf WHERE session = ?", (session,))
                    shutil.rmtree(self.root / DIR_NAME / safe_name(session), ignore_errors=True)
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._dirty = True
                self.pindex.drop_session(session)      # T308: under the disk lock (an index load in progress stays consistent)
            self._maybe_commit(force=True)
        self.counts["forgotten"] += n
        return n

    def purge(self, keep_days: float) -> int:
        """Frames older than `keep_days` out of RAM and off the disk (segment files of older minutes deleted). -> frames removed."""
        cutoff = round((self.clock() - keep_days * 86400) * 1000)
        files: list[str] = []
        with self._rlock:      # T353 (F24 6a): ring, RAM-only keys and their vectors change together
            gone = []
            while self._ram and self._ram[0].t_ms < cutoff:
                k = self._ram.popleft()
                self._ram_bytes -= len(k.jpeg)
                gone.append((k.session, k.t_ms))
            if not self.disk:
                self.pindex.drop_before(cutoff)
            else:
                for key in gone:
                    if key in self._ram_only_keys:
                        self.pindex.drop(*key)
            self._ram_only_keys = {x for x in self._ram_only_keys if x[1] >= cutoff}
        n = self._ram_only(gone)
        if self.disk:
            changed = False
            with self._dlock:
                files = [r[0] for r in self._db.execute("SELECT DISTINCT file FROM kf WHERE t_ms < ?", (cutoff,))]
                n += self._db.execute("SELECT COUNT(*) FROM kf WHERE t_ms < ?", (cutoff,)).fetchone()[0]
                self._db.execute("DELETE FROM kf WHERE t_ms < ?", (cutoff,))
                for rel in files:
                    if not self._db.execute("SELECT 1 FROM kf WHERE file = ? LIMIT 1", (rel,)).fetchone():
                        with contextlib.suppress(OSError):
                            (self.root / rel).unlink()
                changed = bool(files) | self._purge_orphan_segments(cutoff)
                for d in (self.root / DIR_NAME).iterdir():
                    if d.is_dir() and not any(d.iterdir()):
                        with contextlib.suppress(OSError):
                            d.rmdir()
                if files:      # T353 (F24 5c): the freed index pages go back to the file system (a no-op on a file without
                    with contextlib.suppress(sqlite3.Error):      # auto_vacuum=INCREMENTAL, see `_connect`)
                        self._db.execute("PRAGMA incremental_vacuum").fetchall()      # one page per step: run to the end
                if changed:
                    self._dirty = True
                self.pindex.drop_before(cutoff)      # T308: under the disk lock, as in `forget`
            if changed:
                self._maybe_commit(force=True)
        self.counts["purged"] += n
        return n

    def _purge_orphan_segments(self, cutoff: int) -> bool:
        """T353 (F24 6b): under the disk lock. Segment files whose whole minute is older than `cutoff` and that no index row names
        are deleted (a batch that failed before T353's rollback truncate, or a crash between the append and the index commit, leaves
        such a file; the index-driven delete in `purge` never sees it). A file whose name is no minute is left alone. -> any deleted."""
        deleted = False
        for seg in (self.root / DIR_NAME).glob("*/*.seg"):
            try:
                start = dt.datetime.strptime(seg.stem, "%Y%m%d%H%M").replace(tzinfo=dt.UTC)
            except ValueError:
                continue
            if round(start.timestamp() * 1000) + 60_000 > cutoff:
                continue
            rel = f"{DIR_NAME}/{seg.parent.name}/{seg.name}"
            if self._db.execute("SELECT 1 FROM kf WHERE file = ? LIMIT 1", (rel,)).fetchone():
                continue
            with contextlib.suppress(OSError):
                seg.unlink()
                deleted = True
        return deleted


class KeyframeTimer(threading.Thread):
    """Every `every_s` seconds: `frame()` -> (t_ms, jpeg, tracks) of the newest frame or None (no stream), shrunk by `fit_jpeg` and the
    boxes scaled with it, then `store.add(session(), ...)`. Runs on its own thread: the encode never runs on the live loop."""

    def __init__(self, store: KeyframeStore, frame: Callable[[], tuple | None], session: Callable[[], str | None], every_s: float = KEYFRAME_S,
                 enabled: Callable[[], bool] | None = None, embed: Callable[[bytes], bytes | None] | None = None) -> None:
        super().__init__(name="keyframe-timer", daemon=True)
        self.store, self.frame, self.session, self.every_s, self.enabled = store, frame, session, every_s, enabled
        self.embed = embed      # T307: jpeg -> the frame's CLIP vector (VEC_DTYPE bytes), None while the model loads; CPU, this thread
        self.stop_event = threading.Event()
        self.n_taken = self.n_none = self.n_errors = 0
        self.n_embedded = self.n_embed_skipped = self.n_embed_errors = 0
        self.embed_ms: collections.deque[float] = collections.deque(maxlen=500)
        self._last_t: int | None = None

    def tick(self) -> bool:
        if self.enabled is not None and not self.enabled():
            return False
        got = self.frame()
        sess = self.session()
        if got is None or not sess:
            self.n_none += 1
            return False
        t_ms, jpeg, tracks = got
        if self._last_t is not None and t_ms <= self._last_t:      # the same frame again (the stream paused): not kept twice
            self.n_none += 1
            return False
        jpeg, k = fit_jpeg(jpeg)
        if k != 1.0:
            tracks = [dict(t, box=[round(v * k, 1) for v in t["box"]]) for t in tracks]
        vec = None
        if self.embed is not None:      # T307: a failed or skipped vector never costs the frame
            t0 = time.perf_counter()
            try:
                vec = self.embed(jpeg)
            except Exception as e:  # noqa: BLE001
                self.n_embed_errors += 1
                log.warning("keyframes: embedding failed (%s)", type(e).__name__)
            if vec is None:
                self.n_embed_skipped += 1
            else:
                self.n_embedded += 1
                self.embed_ms.append((time.perf_counter() - t0) * 1000)
        self.store.add(sess, t_ms, jpeg, tracks, vec)
        self._last_t = t_ms
        self.n_taken += 1
        return True

    def run(self) -> None:
        """T307: one tick per `every_s` on a fixed schedule (the embedding's time is not added to the period; a tick that overran
        starts the next one at once and the schedule catches up from there)."""
        nxt = self.mono() + self.every_s
        while not self.stop_event.wait(max(0.0, nxt - self.mono())):
            nxt = max(nxt + self.every_s, self.mono())
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - counted, the timer goes on
                self.n_errors += 1
                log.warning("keyframes: tick failed (%s)", type(e).__name__)

    @staticmethod
    def mono() -> float:
        return time.monotonic()

    def stats(self) -> dict:
        e = sorted(self.embed_ms)
        return {"taken": self.n_taken, "no_frame": self.n_none, "errors": self.n_errors, "embedded": self.n_embedded,
                "embed_skipped": self.n_embed_skipped, "embed_errors": self.n_embed_errors,
                "embed_ms_p50": round(e[len(e) // 2], 1) if e else None,
                "embed_ms_p95": round(e[min(len(e) - 1, int(0.95 * len(e)))], 1) if e else None}

    def stop(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=5)


# ------------------------------------------------------------------ the layout choice (local micro-benchmark)

def micro_bench(folder, n_frames: int = 1800, frame_bytes: int = 30_000, reads: int = 200, window: int = 8, seed: int = 305) -> dict:
    """The two disk layouts the ticket allows, same frames, same key, same index: A = segment file per session-minute + SQLite index
    (this module), B = the ciphertext as a BLOB column of the index table. Writes `n_frames` frames of `frame_bytes` random bytes (one
    per second), then `reads` reads of `window` frames spread over a random 8 s range. -> write s, read ms p50 / p95, bytes on disk."""
    import random
    import statistics

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    folder = pathlib.Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rng = random.Random(seed)
    key = AESGCM.generate_key(bit_length=256)
    t0_ms = 1_790_000_000_000
    frames = [rng.randbytes(frame_bytes) for _ in range(16)]
    out: dict = {"n_frames": n_frames, "frame_bytes": frame_bytes, "reads": reads, "window": window}

    a = KeyframeStore(folder / "a", key, ram_mb=0.001, queue_max=n_frames + 1)
    t = time.perf_counter()
    for i in range(n_frames):
        a.add("s1", t0_ms + i * 1000, frames[i % 16])
    a.flush(120)
    out["a_write_s"] = round(time.perf_counter() - t, 3)
    a._ram.clear()

    aead = AESGCM(key)
    db = sqlite3.connect(str(folder / "b.sqlite"), isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE kf (session TEXT, t_ms INTEGER, tracks TEXT, data BLOB, PRIMARY KEY (session, t_ms))")
    t = time.perf_counter()
    db.execute("BEGIN")
    for i in range(n_frames):
        nonce = os.urandom(NONCE_BYTES)
        db.execute("INSERT INTO kf VALUES (?, ?, ?, ?)", ("s1", t0_ms + i * 1000, "[]",
                                                         nonce + aead.encrypt(nonce, frames[i % 16], f"s1:{t0_ms + i * 1000}".encode())))
        if i % 64 == 63:
            db.execute("COMMIT")
            db.execute("BEGIN")
    db.execute("COMMIT")
    out["b_write_s"] = round(time.perf_counter() - t, 3)

    def read_b(lo: int, hi: int) -> int:
        c = sqlite3.connect(str(folder / "b.sqlite"), isolation_level=None)
        try:
            ts = [r[0] for r in c.execute("SELECT t_ms FROM kf WHERE session = ? AND t_ms BETWEEN ? AND ? ORDER BY t_ms", ("s1", lo, hi))]
            n = 0
            for tm in even_pick(ts, window):
                blob = c.execute("SELECT data FROM kf WHERE session = ? AND t_ms = ?", ("s1", tm)).fetchone()[0]
                aead.decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], f"s1:{tm}".encode())
                n += 1
            return n
        finally:
            c.close()

    ta, tb = [], []
    for _ in range(reads):
        lo = t0_ms + rng.randrange(0, (n_frames - 8) * 1000)
        for arm in ("a", "b") if rng.random() < 0.5 else ("b", "a"):      # both arms on the same range, order drawn
            t = time.perf_counter()
            got = len(a.window(lo, lo + 8000, "s1", window)) if arm == "a" else read_b(lo, lo + 8000)
            (ta if arm == "a" else tb).append((time.perf_counter() - t) * 1000)
            if got != min(window, 9):
                raise RuntimeError(f"arm {arm} read {got} frames")
    a.close()
    db.close()

    def pct(v: list[float], q: float) -> float:
        s = sorted(v)
        return round(s[min(len(s) - 1, int(q * len(s)))], 3)
    out |= {"a_read_ms_p50": pct(ta, 0.5), "a_read_ms_p95": pct(ta, 0.95), "b_read_ms_p50": pct(tb, 0.5), "b_read_ms_p95": pct(tb, 0.95),
            "a_read_ms_mean": round(statistics.fmean(ta), 3), "b_read_ms_mean": round(statistics.fmean(tb), 3),
            "a_disk_bytes": sum(f.stat().st_size for f in (folder / "a").rglob("*") if f.is_file()),
            "b_disk_bytes": sum(f.stat().st_size for f in folder.glob("b.sqlite*") if f.is_file())}
    return out
