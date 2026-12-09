"""T307: hybrid retrieval for memory v2: meaning search over the memory rows, picture search over the keyframes, and
reciprocal-rank fusion (RRF) of those two with the FTS5 hits.

- Meaning (A): one small text-embedding model, `TEXT_MODEL` (sentence-transformers/all-MiniLM-L6-v2: 22.7 M parameters, 384-d, mean
  pooling; chosen over BAAI/bge-small-en-v1.5, 33.4 M, for speed: 10.4 / 20.2 ms vs 19.8 / 40.0 ms per short / scene row on 2 CPU
  threads, cache/t307/model_speed.py). It runs on the CPU in the memory's writer thread (every row with text, when it is written)
  and at ask time (the question). The vectors are float32 BLOBs in `VEC_TABLE` of memory.sqlite, one per FTS row (same rid), and go
  with their rows (supersede, forget, retention). Search is one numpy matrix product over a RAM mirror of that table (`VecIndex`):
  sqlite-vec is in the image but its brute-force scans were 7-10x slower at the 30-day size (`micro_bench`, VecIndex docstring), so
  it is not used at run time.
- Pictures (B): CLIP ViT-B/32 (`CLIP_MODEL`, transformers `CLIPModel`). The image has no CLIP image tower: YOLOE's text model is
  MobileCLIP2-B as a TorchScript text encoder only (models/yoloe/mobileclip2_b.ts has `forward` only) and the `clip` package has no
  weights in the image. So this is the one model added; it runs on the CPU (no GPU lock) in the keyframe timer's thread. Each
  keyframe's vector travels with the frame: plain in the RAM ring (as the JPEG is), AES-GCM encrypted in the disk index next to the
  frame (keyframes.py), removed with it.
- Fusion (C): `rrf`, k = 60, no weights.

Nothing here logs a text, a question, a frame or a vector: counts and timings only.
"""
from __future__ import annotations

import collections
import io
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np

log = logging.getLogger("secondlook.recall")

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"      # the snapshot measured (HF cache)
TEXT_DIM = 384
TEXT_MAX_TOKENS = 256           # the model's max_seq_length (sentence-transformers config); a scene row is about 80 tokens
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_DIM = 512
CLIP_PROMPT = "a photo of {}"   # the CLIP paper's default prompt template (Radford et al. 2021, section 3.1.4); not tuned
RRF_K = 60                      # Cormack et al. 2009; fixed by the ticket
VEC_TABLE = "lv_vec"
CACHE_TEXTS = 512               # a row re-put with the same text (an interval that grows) is not embedded again


def unit(x) -> np.ndarray:
    """Rows of `x` as float32 unit vectors (a zero row stays zero)."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return (a / np.where(n > 0, n, 1.0)).astype(np.float32)


def to_blob(v) -> bytes:
    return np.asarray(v, dtype="<f4").reshape(-1).tobytes()


def from_blobs(blobs: Sequence[bytes], dim: int) -> np.ndarray:
    if not blobs:
        return np.zeros((0, dim), dtype=np.float32)
    return np.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(blobs), dim)


def rrf(lists: Sequence[Sequence], k: int = RRF_K) -> list[tuple[object, float]]:
    """Reciprocal-rank fusion: every id scores sum(1 / (k + rank)) over the lists it is in (rank 1 = first; a repeat within one list
    counts once, at its best rank). -> [(id, score)] best first; ties by the best single rank, then by first appearance."""
    score: dict = {}
    best: dict = {}
    order: dict = {}
    for lst in lists:
        seen = set()
        for r, item in enumerate(lst, start=1):
            if item in seen:
                continue
            seen.add(item)
            score[item] = score.get(item, 0.0) + 1.0 / (k + r)
            best[item] = min(best.get(item, r), r)
            order.setdefault(item, len(order))
    return sorted(score.items(), key=lambda x: (-x[1], best[x[0]], order[x[0]]))


def top_k(mat: np.ndarray, q: np.ndarray, k: int) -> list[tuple[int, float]]:
    """[(row index, cosine)] of the `k` rows of `mat` (unit rows) nearest to `q` (a unit vector), best first; ties by index."""
    if len(mat) == 0 or k <= 0:
        return []
    s = mat @ np.asarray(q, dtype=np.float32).reshape(-1)
    k = min(k, len(s))
    idx = np.argpartition(-s, k - 1)[:k]
    idx = sorted(idx.tolist(), key=lambda i: (-float(s[i]), i))
    return [(i, float(s[i])) for i in idx]


class _Timed:
    def __init__(self) -> None:
        self.ms: collections.deque[float] = collections.deque(maxlen=500)
        self.calls = self.items = self.errors = 0
        self.load_s: float | None = None
        self._model = None

    @property
    def ready(self) -> bool:
        """The model is loaded (a call now does not wait for the load)."""
        return self._model is not None

    def stats(self) -> dict:
        s = sorted(self.ms)
        return {"ready": self.ready, "calls": self.calls, "items": self.items, "errors": self.errors, "load_s": self.load_s,
                "ms_p50": round(s[len(s) // 2], 1) if s else None, "ms_p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 1) if s else None}


class TextEmbedder(_Timed):
    """`embed(texts)` -> (n, TEXT_DIM) float32 unit rows: MiniLM-L6 with mean pooling over the attention mask, then L2 (the
    sentence-transformers recipe of this model: modules.json = Transformer, Pooling(mean), Normalize). CPU, loaded on first use;
    one call at a time (a lock: the writer thread and the asker share it). A text seen recently comes from a small cache."""

    dim = TEXT_DIM

    def __init__(self, model_id: str = TEXT_MODEL, revision: str | None = TEXT_REVISION, max_tokens: int = TEXT_MAX_TOKENS,
                 batch: int = 32) -> None:
        super().__init__()
        self.model_id, self.revision, self.max_tokens, self.batch = model_id, revision, max_tokens, batch
        self._lock = threading.Lock()
        self._tok = self._model = None
        self._cache: collections.OrderedDict[str, np.ndarray] = collections.OrderedDict()

    def load(self) -> None:
        with self._lock:
            self._load()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        t = time.perf_counter()
        self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self._model = AutoModel.from_pretrained(self.model_id, revision=self.revision).eval()
        self._torch = torch
        self.load_s = round(time.perf_counter() - t, 2)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(t or "") for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            t0 = time.perf_counter()
            try:
                self._load()
                # this call's rows are kept in a local dict, so a text the bounded cache evicts within the call is still returned
                got = {t: self._cache[t] for t in dict.fromkeys(texts) if t in self._cache}
                todo = [t for t in dict.fromkeys(texts) if t not in got]
                for i in range(0, len(todo), self.batch):
                    part = todo[i: i + self.batch]
                    got.update(zip(part, self._forward(part), strict=True))
                out = np.stack([got[t] for t in texts])
                for t, v in got.items():
                    self._cache[t] = v
                    self._cache.move_to_end(t)
                while len(self._cache) > CACHE_TEXTS:
                    self._cache.popitem(last=False)
            except Exception:
                self.errors += 1
                raise
            self.calls += 1
            self.items += len(texts)
            self.ms.append((time.perf_counter() - t0) * 1000)
            return out

    def _forward(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            b = self._tok(texts, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt")
            h = self._model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return unit(v.float().numpy())


class ClipEmbedder(_Timed):
    """CLIP ViT-B/32 on the CPU: `embed_images(jpegs)` and `embed_texts(texts)` -> (n, CLIP_DIM) float32 unit rows in one space. The
    image goes through the model's own processor (shortest side 224, centre crop 224, CLIP mean / std: its intended input; a 16:9
    frame loses its left and right fifths). Loaded on first use; one call at a time."""

    dim = CLIP_DIM

    def __init__(self, model_id: str = CLIP_MODEL, revision: str | None = CLIP_REVISION) -> None:
        super().__init__()
        self.model_id, self.revision = model_id, revision
        self._lock = threading.Lock()
        self._model = self._proc = None

    def load(self) -> None:
        with self._lock:
            self._load()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor
        t = time.perf_counter()
        self._proc = CLIPProcessor.from_pretrained(self.model_id, revision=self.revision)
        self._model = CLIPModel.from_pretrained(self.model_id, revision=self.revision).eval()
        self._torch = torch
        self.load_s = round(time.perf_counter() - t, 2)

    @staticmethod
    def _features(out):
        """transformers 5 returns a model output (the projected embedding is `pooler_output`); 4.x returned the tensor."""
        return out if hasattr(out, "shape") else out.pooler_output

    def _run(self, fn: Callable, n: int) -> np.ndarray:
        with self._lock:
            t0 = time.perf_counter()
            try:
                self._load()
                with self._torch.inference_mode():
                    v = unit(self._features(fn()).float().numpy())
            except Exception:
                self.errors += 1
                raise
            self.calls += 1
            self.items += n
            self.ms.append((time.perf_counter() - t0) * 1000)
            return v

    def embed_images(self, jpegs: Sequence[bytes]) -> np.ndarray:
        from PIL import Image
        if not jpegs:
            return np.zeros((0, self.dim), dtype=np.float32)
        ims = []
        for j in jpegs:
            with Image.open(io.BytesIO(j)) as im:
                ims.append(im.convert("RGB"))
        return self._run(lambda: self._model.get_image_features(**self._proc(images=ims, return_tensors="pt")), len(ims))

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._run(lambda: self._model.get_text_features(**self._proc(text=list(texts), return_tensors="pt", padding=True,
                                                                             truncation=True)), len(texts))


# ------------------------------------------------------------------ the vectors of the memory rows (memory.sqlite)

def load_vec(conn: sqlite3.Connection) -> bool:
    """sqlite-vec into this connection (its `vec_distance_cosine`); False when the extension cannot load (then numpy scores)."""
    try:
        import sqlite_vec
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return True
    except Exception as e:  # noqa: BLE001 - AttributeError (no extension support in this build), ImportError, OperationalError
        log.info("recall: sqlite-vec not loaded (%s); numpy cosine", type(e).__name__)
        return False


def setup_table(conn: sqlite3.Connection) -> None:
    conn.execute(f"CREATE TABLE IF NOT EXISTS {VEC_TABLE} (rid TEXT PRIMARY KEY, session TEXT, person TEXT, person_id TEXT, "
                 "source TEXT, start_ms INTEGER, end_ms INTEGER, v BLOB NOT NULL)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS {VEC_TABLE}_t ON {VEC_TABLE} (start_ms)")


def where_of(sources=None, lo=None, hi=None, session=None, person=None) -> tuple[str, list]:
    where, args = [], []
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
        where.append("start_ms < ?")
        args.append(int(hi))
    if lo is not None:
        where.append("end_ms > ?")
        args.append(int(lo))
    return (" WHERE " + " AND ".join(where)) if where else "", args


COLS = ("rid", "session", "person", "person_id", "source", "start_ms", "end_ms")


def nearest_rows(conn: sqlite3.Connection, q: np.ndarray, *, use_vec: bool, limit: int, **flt) -> list[dict]:
    """The `limit` rows of VEC_TABLE nearest to `q` by cosine (filters as `MemoryStore.search`), best first:
    [{"rid", "session", "person", "person_id", "source", "start_ms", "end_ms", "score" (cosine)}]."""
    w, args = where_of(**flt)
    qb = to_blob(unit(q)[0])
    if use_vec:
        got = conn.execute(f"SELECT {', '.join(COLS)}, vec_distance_cosine(v, ?) AS d FROM {VEC_TABLE}{w} ORDER BY d, start_ms, rid "
                           "LIMIT ?", [qb, *args, int(limit)]).fetchall()
        return [dict(zip(COLS, r[:7], strict=True), score=round(1.0 - float(r[7]), 4)) for r in got]
    got = conn.execute(f"SELECT {', '.join(COLS)}, v FROM {VEC_TABLE}{w}", args).fetchall()
    if not got:
        return []
    mat = from_blobs([r[7] for r in got], len(qb) // 4)
    return [dict(zip(COLS, got[i][:7], strict=True), score=round(s, 4)) for i, s in top_k(mat, unit(q)[0], limit)]


class VecIndex:
    """T307: the rows' vectors in RAM (a float32 matrix with the rows' fields as arrays), mirrored from VEC_TABLE, so a search is one
    matrix product: 30 days (1,296,000 x 384, 1.9 GB) 319 ms vs 2.16 s for sqlite-vec's vec0 KNN and 3.4 s for its SQL scan
    (cache/t307/vec0_bench.py, vec_bench.py). VEC_TABLE stays the persistent copy. Only the memory's writer thread changes it
    (`load`, `put`, `drop`), so it never misses a write; searches run under the same lock. Dropped rows are masked and compacted
    when they are a quarter of the matrix."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.loaded = False
        self._lock = threading.Lock()
        self._reset(1024)

    def _reset(self, cap: int) -> None:
        self.mat = np.zeros((cap, self.dim), dtype=np.float32)
        self.start = np.zeros(cap, dtype=np.int64)
        self.end = np.zeros(cap, dtype=np.int64)
        self.alive = np.zeros(cap, dtype=bool)
        self.codes = np.zeros((cap, 4), dtype=np.int32)      # session, person, person_id, source as codes of `self.vocab`
        self.meta: list[tuple] = []      # (rid, session, person, person_id, source) per slot
        self.slot: dict[str, int] = {}
        self.vocab: dict[str, int] = {}
        self.n = 0

    def __len__(self) -> int:
        return len(self.slot)

    def load(self, conn: sqlite3.Connection) -> int:
        """Every row of VEC_TABLE (the writer's own connection). -> rows loaded."""
        rows = conn.execute(f"SELECT {', '.join(COLS)}, v FROM {VEC_TABLE}").fetchall()
        with self._lock:
            self._reset(max(1024, int(len(rows) * 1.25)))
            for r in rows:
                self._put(r[:7], np.frombuffer(r[7], dtype="<f4"))
            self.loaded = True
        return len(rows)

    def put(self, row: tuple, vec) -> None:
        """(rid, session, person, person_id, source, start_ms, end_ms) and its vector; a rid already there is replaced."""
        if not self.loaded:
            return
        with self._lock:
            self._put(row, np.asarray(vec, dtype=np.float32))
            self._maybe_compact()

    def drop(self, rid: str) -> None:
        if not self.loaded:
            return
        with self._lock:
            self._drop(rid)
            self._maybe_compact()

    def _maybe_compact(self) -> None:
        """Compacts when dropped or replaced slots are a quarter of a matrix over 4096 slots (`drop` and `put`)."""
        if self.n > 4096 and len(self.slot) < 0.75 * self.n:
            self._compact()

    def _drop(self, rid: str) -> None:
        i = self.slot.pop(rid, None)
        if i is not None:
            self.alive[i] = False

    def _put(self, row: tuple, vec: np.ndarray) -> None:
        self._drop(row[0])
        if self.n == len(self.alive):
            self._grow(2 * len(self.alive))
        i = self.n
        self.mat[i] = vec.reshape(-1)
        self.start[i], self.end[i] = int(row[5]), int(row[6])
        self.alive[i] = True
        self.codes[i] = [self.vocab.setdefault(str(x), len(self.vocab) + 1) for x in row[1:5]]
        self.meta.append(tuple(row[:5]))
        self.slot[row[0]] = i
        self.n += 1

    def _grow(self, cap: int) -> None:
        for name in ("mat", "start", "end", "alive", "codes"):
            a = getattr(self, name)
            b = np.zeros((cap, *a.shape[1:]), dtype=a.dtype)
            b[: len(a)] = a
            setattr(self, name, b)

    def _compact(self) -> None:
        keep = [i for i in range(self.n) if self.alive[i]]
        mat, start, end, codes, meta = self.mat[keep], self.start[keep], self.end[keep], self.codes[keep], [self.meta[i] for i in keep]
        vocab = self.vocab
        self._reset(max(1024, int(len(keep) * 1.25)))
        self.vocab = vocab
        self.mat[: len(keep)], self.start[: len(keep)], self.end[: len(keep)], self.codes[: len(keep)] = mat, start, end, codes
        self.alive[: len(keep)] = True
        self.meta = meta
        self.slot = {m[0]: i for i, m in enumerate(meta)}
        self.n = len(keep)

    def search(self, q, limit: int, sources=None, lo=None, hi=None, session=None, person=None) -> list[dict]:
        """The filters of `nearest_rows`, the same result."""
        with self._lock:
            n = self.n
            ok = self.alive[:n].copy()
            if hi is not None:
                ok &= self.start[:n] < int(hi)
            if lo is not None:
                ok &= self.end[:n] > int(lo)
            c = self.codes[:n]
            if sources:
                ok &= np.isin(c[:, 3], [self.vocab.get(str(x), -1) for x in sources])
            if session:
                ok &= c[:, 0] == self.vocab.get(str(session), -1)
            if person:
                ok &= c[:, 2 if "@" in person else 1] == self.vocab.get(str(person), -1)
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                return []
            hits = top_k(self.mat[idx], unit(q)[0], limit)
            out = []
            for j, s in hits:
                i = int(idx[j])
                rid, sess, pers, pid, source = self.meta[i]
                out.append({"rid": rid, "session": sess, "person": pers, "person_id": pid, "source": source,
                            "start_ms": int(self.start[i]), "end_ms": int(self.end[i]), "score": round(s, 4)})
            return out


# ------------------------------------------------------------------ the micro-benchmark of the 30-day size (ticket item A)

def micro_bench(path, n_rows: int = 1_296_000, dim: int = TEXT_DIM, queries: int = 12, limit: int = 20, seed: int = 307,
                chunk: int = 50_000) -> dict:
    """Search time over `n_rows` random unit vectors in VEC_TABLE (30 days x 1 row / 2 s = 1,296,000), the whole retention (no time
    filter: what a question without a time searches) and a 1-hour window: sqlite-vec's SQL scan vs numpy over the BLOBs. Queries
    alternate the arms (A B B A ...). -> ms p50 / max per arm, the file size and the write time."""
    import os
    import pathlib
    path = pathlib.Path(path)
    for p in (path, pathlib.Path(f"{path}-wal"), pathlib.Path(f"{path}-shm")):
        if p.exists():
            p.unlink()
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    has_vec = load_vec(conn)
    setup_table(conn)
    t0_ms = 1_790_000_000_000
    t = time.perf_counter()
    for c0 in range(0, n_rows, chunk):
        n = min(chunk, n_rows - c0)
        v = unit(rng.standard_normal((n, dim), dtype=np.float32))
        conn.execute("BEGIN")
        conn.executemany(f"INSERT INTO {VEC_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         ((f"r{c0 + i}", "s1", "scene", "scene@s1", "scene", t0_ms + (c0 + i) * 2000, t0_ms + (c0 + i) * 2000 + 4000,
                           v[i].tobytes()) for i in range(n)))
        conn.execute("COMMIT")
    write_s = time.perf_counter() - t
    qs = unit(rng.standard_normal((queries, dim), dtype=np.float32))
    hour = (t0_ms + (n_rows // 2) * 2000, t0_ms + (n_rows // 2) * 2000 + 3_600_000)
    res: dict = {"n_rows": n_rows, "dim": dim, "limit": limit, "sqlite_vec": has_vec, "write_s": round(write_s, 1),
                 "file_mb": round(os.path.getsize(path) / 2**20, 1)}
    arms = ["vec", "numpy"] if has_vec else ["numpy"]
    for name, flt in (("all", {}), ("hour", {"lo": hour[0], "hi": hour[1]})):
        ms: dict[str, list[float]] = {a: [] for a in arms}
        tops: dict[str, list] = {a: [] for a in arms}
        nearest_rows(conn, qs[0], use_vec=False, limit=limit, **flt)      # warm-up (page cache), not counted
        for i, q in enumerate(qs):
            order = arms if i % 2 == 0 else arms[::-1]
            for a in order:
                t = time.perf_counter()
                got = nearest_rows(conn, q, use_vec=(a == "vec"), limit=limit, **flt)
                ms[a].append((time.perf_counter() - t) * 1000)
                tops[a].append([g["rid"] for g in got])
        for a in arms:
            s = sorted(ms[a])
            res[f"{name}_{a}_ms_p50"] = round(s[len(s) // 2], 1)
            res[f"{name}_{a}_ms_max"] = round(s[-1], 1)
        if has_vec:
            res[f"{name}_same_top"] = sum(x == y for x, y in zip(tops["vec"], tops["numpy"], strict=True))
    conn.close()
    return res
