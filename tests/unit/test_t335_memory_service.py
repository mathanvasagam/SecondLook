"""T335: MemoryService bounded state, error survival, reset(), and single re-ID service (F03 C5a/C5b, F22 1a-1c, F28 5b)."""
from __future__ import annotations

import collections
import threading
import time
import types

import numpy as np

from secondlook.watch import build as WB
from secondlook.watch import reid
from secondlook.watch.ingest import PushSource

BOUND = 2000


class _Emb:
    def __init__(self):
        self.calls: list[int] = []

    def embed(self, crops, batch=32):
        self.calls.append(len(crops))
        out = np.zeros((len(crops), reid.EMBED_DIM), np.float32)
        out[:, 0] = 1.0
        return out


class _Tracks:
    def __init__(self):
        self.t, self.persons = None, []
        self.frame = np.zeros((240, 320, 3), np.uint8)

    def latest(self):
        return {"t": self.t, "persons": self.persons}

    def recent_frames(self):
        return [(self.t, self.frame)]

    def trail_since(self, t):
        return [(self.t, self.persons)] if self.t is not None and self.t > t else []


def _people(bound=None, lost=()):
    return types.SimpleNamespace(_lock=threading.RLock(), bound=dict(bound or {}), lost=set(lost), suggestion=None,
                                 resume=lambda who, tid: None)


# --------------------------------------------------------------------------- F22 1a, 1b, 1c
def test_embed_ms_bounded():
    tr = _Tracks()
    svc = reid.MemoryService(_people({"P1": 1}), tr, _Emb(), emit=lambda e: None)
    assert isinstance(svc.embed_ms, collections.deque) and svc.embed_ms.maxlen == reid.STATS_KEEP
    for k in range(10_000):
        tr.t = k * 0.5
        tr.persons = [{"id": 1, "box": (10, 10, 100, 200)}]
        svc.step()
    assert len(svc.embed_ms) <= BOUND
    s = svc.summary()
    assert s["embed_ms_p50"] is not None and s["embed_ms_p95"] is not None


def test_decisions_and_done_bounded():
    tr = _Tracks()
    mem = reid.PersonMemory()
    mem.observe("P1", 0.0, _Emb().embed([0])[0], (10, 10, 100, 200))
    svc = reid.MemoryService(_people({}, {"P1"}), tr, _Emb(), emit=lambda e: None, memory=mem, test_answer="no")
    for k in range(10_000):
        for j, dt in enumerate((0.0, 0.5, 1.5, 2.5)):
            tr.t = k * 3.0 + dt
            tr.persons = [{"id": 1000 + k, "box": (10, 10, 100, 200)}] if j < 1 else []
            svc.step()
    assert len(svc.decisions) <= BOUND
    assert len(svc.decisions) <= reid.LABEL_MAX_DECISIONS


def test_done_bounded():
    tr = _Tracks()
    mem = reid.PersonMemory()
    mem.observe("P1", 0.0, _Emb().embed([0])[0], (10, 10, 100, 200))
    svc = reid.MemoryService(_people({}, {"P1"}), tr, _Emb(), emit=lambda e: None, memory=mem, test_answer="no", n=1)
    for k in range(5_000):
        for dt in (0.0, 0.75, 1.5, 4.0 - 1e-3):
            tr.t = k * 4.0 + dt
            tr.persons = [{"id": 1000 + k, "box": (10, 10, 100, 200)}] if dt <= 1.5 else []
            svc.step()
            if svc.pending is not None:
                svc.answer(False)
    assert len(svc._done) <= BOUND


def test_done_never_drops_track_still_in_view():
    tr = _Tracks()
    mem = reid.PersonMemory()
    mem.observe("P1", 0.0, _Emb().embed([0])[0], (10, 10, 100, 200))
    svc = reid.MemoryService(_people({}, {"P1"}), tr, _Emb(), emit=lambda e: None, memory=mem, test_answer="no", n=1)
    for k in range(4):
        tr.t = float(k)
        tr.persons = [{"id": 7, "box": (10, 10, 100, 200)}]
        svc.step()
    assert 7 in svc._done
    tr.t = 10_000.0
    tr.persons = [{"id": 7, "box": (10, 10, 100, 200)}]
    svc.step()
    assert 7 in svc._done


# --------------------------------------------------------------------------- F28 5b
def test_5b_memory_service_survives_one_failing_step():
    m = reid.MemoryService(people=None, tracks=None, embedder=None, emit=lambda *a, **k: None, poll_s=0.01)
    n = {"steps": 0}

    def step():
        n["steps"] += 1
        if n["steps"] == 1:
            raise RuntimeError("simulated transient error")

    m.step = step
    m.start()
    time.sleep(0.3)
    alive, steps = m.thread.is_alive(), n["steps"]
    m.stop()
    assert alive and steps > 1, f"thread alive={alive} after {steps} step(s); error={m.error!r}"
    assert m.errors == 1 and m.error == "RuntimeError: simulated transient error"
    assert m.summary()["errors"] == 1


# --------------------------------------------------------------------------- F03 C5b
def test_defect_c5_camera_switch_resets_memory_service():
    tr = _Tracks()
    tr.t = 0.0
    tr.persons = [{"id": 1, "box": (10, 10, 100, 200)}]
    emb = _Emb()
    ppl = _people({}, lost={"P1"})
    svc = reid.MemoryService(ppl, tr, emb, emit=lambda e: None, n=1)
    svc.memory.observe("P1", -10.0, emb.embed([tr.frame])[0], (10, 10, 100, 200))
    svc._done.update({1, 2, 3})
    svc._first[2] = 1.0
    svc._seen[2] = 1.0
    svc.rejected["P1"] = {99}
    svc.pending = {"person": "P1", "track_id": 2, "score": 0.9, "t": 1.0, "seen": 1.0}
    ppl.suggestion = {"person": "P1", "track_id": 2, "score": 0.9}

    svc.reset()
    assert not svc._done and not svc._first and not svc._seen and not svc.rejected
    assert svc.pending is None and ppl.suggestion is None

    for k in range(12):
        tr.t = 0.25 * k
        svc.step()
    assert any(d["track_id"] == 1 for d in svc.decisions)


# --------------------------------------------------------------------------- F03 C5a
class _FakeProposer:
    def plan(self, instruction, current):
        return None

    def score_yes(self, frames, question):
        return 0.5, 0.5


def test_defect_c5_one_crop_is_embedded_once(tmp_path, monkeypatch):
    import modal_live as ML
    import run_watch
    from secondlook.watch import track as TK

    weights = tmp_path / "osnet.pth"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(WB, "REID_WEIGHTS", weights)
    monkeypatch.setattr(TK, "PersonTracker", lambda forget_s=None: types.SimpleNamespace(update=lambda *a, **k: []))

    emb = _Emb()
    monkeypatch.setattr(reid, "ReidEmbedder", lambda *a, **k: emb)

    ap = run_watch.make_parser()
    a = ap.parse_args(list(ML.LIVE_ARGV) + ["--confirm", "stub", "--no-confirm-keep-warm", "--focus-sam", "off",
                                          "--person-check", "alert", "--attrib", "outline"])
    a.source = "push"
    WB.resolve_opts(a, ap.error, say=lambda *x, **k: None)

    w = WB.build_watch(a, PushSource(), _FakeProposer())
    try:
        tr = _Tracks()
        tr.t = 1.0
        tr.persons = [{"id": 1, "box": (10, 10, 100, 200)}]
        if w.memory is not None:
            w.memory.tracks = tr
            w.people.bind = None
            with w.people._lock:
                w.people.bound["P1"] = 1
            w.memory.step()

        lbl_emb = ML.label_embedder(w)
        assert lbl_emb is not None
        sl = reid.StableLabels(tr, lbl_emb)
        sl.of_track[1] = "P1"
        sl.step()
        assert sum(emb.calls) == 1
    finally:
        w.stop_pipeline()


def test_label_embedder_returns_none_when_weights_missing(tmp_path, monkeypatch):
    import modal_live as ML

    monkeypatch.setattr(WB, "REID_WEIGHTS", tmp_path / "missing.pth")
    assert ML.label_embedder(types.SimpleNamespace(memory=None)) is None
