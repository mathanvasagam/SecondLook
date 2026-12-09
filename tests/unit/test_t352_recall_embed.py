"""T352: TextEmbedder over CACHE_TEXTS texts in one call; VecIndex compaction on put.

Ported reproducers: F24 1a, 1b, 5d (logs/audit_verify/F24/test_f24.py) and F31 B8 (logs/audit_verify/F31/test_f31_repro.py), read-only.
Each asserts the correct behaviour; they skip when the stored verification folder is absent."""

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from secondlook.watch import recall as R

F24 = ROOT / "logs" / "audit_verify" / "F24"
F31 = ROOT / "logs" / "audit_verify" / "F31"


def need(d: pathlib.Path) -> None:
    if not d.is_dir():
        pytest.skip(f"the stored verification folder ({d.relative_to(ROOT)}) is not here")


def fake_embedder(rows=None):
    """A TextEmbedder with a stand-in forward pass: each text gets a distinct unit row (or ones)."""
    te = R.TextEmbedder()
    te._model = object()       # _load() is then a no-op
    calls = []

    def fwd(part):
        calls.append(list(part))
        if rows == "ones":
            return np.ones((len(part), R.TEXT_DIM), dtype=np.float32)
        v = np.zeros((len(part), R.TEXT_DIM), dtype=np.float32)
        for j, t in enumerate(part):
            v[j, hash(t) % R.TEXT_DIM] = 1.0
            v[j, (len(t) * 7) % R.TEXT_DIM] += 0.5
        return v
    te._forward = fwd
    te.fwd_calls = calls
    return te


# ---------------------------------------------------------------- ported reproducers
def test_c1a_defect_embed_600_unique():
    need(F24)
    out = fake_embedder("ones").embed([f"t{i}" for i in range(600)])      # > CACHE_TEXTS (512)
    assert out.shape == (600, R.TEXT_DIM)


def test_c1b_defect_embed_cached_text_evicted_in_same_call():
    need(F24)
    te = fake_embedder("ones")
    te.embed(["old"])
    out = te.embed(["old"] + [f"n{i}" for i in range(R.CACHE_TEXTS)])      # 513 texts, "old" evicted mid-call on main
    assert out.shape == (R.CACHE_TEXTS + 1, R.TEXT_DIM)


def test_c5d_defect_vecindex_put_never_compacts():
    need(F24)
    vi = R.VecIndex(4)
    vi.loaded = True
    row = ("site|k", "s1", "P1", "P1@s1", "caption", 0, 1)
    for i in range(20_000):      # a caption interval that grows is re-put under the same rid
        vi.put((row[0], *row[1:6], i + 1), np.ones(4, dtype=np.float32))
    assert vi.n <= 4096 + 4 * len(vi), f"{vi.n} slots for {len(vi)} live row(s)"


def test_B_text_embedder_takes_more_than_cache_texts():
    need(F31)
    te = fake_embedder("ones")
    texts = [f"t{i}" for i in range(R.CACHE_TEXTS + 2)]
    assert te.embed(texts).shape == (len(texts), R.TEXT_DIM)


# ---------------------------------------------------------------- requirements 1-3
def test_rows_in_input_order_with_duplicates_over_cache_size():
    te = fake_embedder()
    texts = [f"t{i}" for i in range(700)] + ["t3", "t650", "t0"]
    out = te.embed(texts)
    ref = fake_embedder()
    want = np.stack([ref._forward([t])[0] for t in texts])
    assert out.shape == (len(texts), R.TEXT_DIM)
    assert np.array_equal(out, want)
    assert len(te._cache) == R.CACHE_TEXTS
    assert all(len(p) <= te.batch for p in te.fwd_calls)


def test_cached_text_evicted_in_same_call_keeps_its_row_and_is_not_recomputed():
    te = fake_embedder()
    first = te.embed(["old"])[0]
    out = te.embed(["old"] + [f"n{i}" for i in range(R.CACHE_TEXTS)])
    assert np.array_equal(out[0], first)
    assert all("old" not in p for p in te.fwd_calls[1:])      # served from the cache, not embedded again
    assert len(te._cache) == R.CACHE_TEXTS


def test_cache_still_serves_repeats():
    te = fake_embedder()
    te.embed(["a", "b"])
    n = len(te.fwd_calls)
    te.embed(["b", "a"])
    assert len(te.fwd_calls) == n


def test_put_compaction_keeps_search_results():
    rng = np.random.default_rng(0)
    a, b = R.VecIndex(8), R.VecIndex(8)
    a.loaded = b.loaded = True
    vecs = {f"r{i}": R.unit(rng.normal(size=8))[0] for i in range(50)}
    for k, v in vecs.items():
        a.put((k, "s1", "P1", "P1@s1", "caption", 0, 10), v)
        b.put((k, "s1", "P1", "P1@s1", "caption", 0, 10), v)
    grow = R.unit(rng.normal(size=8))[0]
    for i in range(6000):
        a.put(("g", "s1", "P1", "P1@s1", "caption", 0, i + 1), grow)
    b.put(("g", "s1", "P1", "P1@s1", "caption", 0, 6000), grow)
    assert len(a) == len(b) == 51
    assert a.n <= 4096 + 4 * len(a)
    q = R.unit(rng.normal(size=8))[0]
    assert a.search(q, 20) == b.search(q, 20)
