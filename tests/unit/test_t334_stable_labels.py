"""T334: StableLabels gallery check, full decision crops, adopt rebinding, combine, and appearance hook."""
from __future__ import annotations

import copy
import threading
import types

import numpy as np

from secondlook.watch import face as FC
from secondlook.watch import focus as FO
from secondlook.watch import live_server as LS
from secondlook.watch import reid as R

DIM = FC.EMBED_DIM
DT = 0.25
BOX1 = (50, 50, 150, 350)


def fcfg():
    c = copy.deepcopy(FC.load_cfg())
    c["capture"].update({"min_quality": 0.0, "min_face_px": 10, "stable_s": 1.0})
    return c


def unit(i: int, dim: int = DIM) -> np.ndarray:
    v = np.zeros(dim, np.float32)
    v[i] = 1.0
    return v


def fsample(emb, wall: float = 0.0) -> FC.FaceSample:
    return FC.FaceSample(np.asarray(emb, np.float32), 0.8, "frontal", 0.0, wall)


class FakeDetector:
    def detect(self, bgr):
        h, w = bgr.shape[:2]
        kps = np.array(
            [[w * .35, h * .4], [w * .65, h * .4], [w * .5, h * .55], [w * .38, h * .7], [w * .62, h * .7]],
            np.float32,
        )
        return [FC.Face((w * .2, h * .2, w * .8, h * .8), 0.95, kps)]


class FakeFaceEmbedder:
    def embed_aligned(self, crops):
        return np.stack([unit(int(c.mean()) // 10) for c in crops]).astype(np.float32)


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def fmem() -> FC.FaceMemory:
    return FC.FaceMemory(FakeDetector(), FakeFaceEmbedder(), None, fcfg(), Clock())


def fcrop(identity: int) -> np.ndarray:
    return np.full((80, 60, 3), identity * 10, np.uint8)


class OsnetEmbedder:
    """Body embeddings: the clothes (bottom rows' pixel value) decide."""

    def __init__(self):
        self.calls = []

    def embed(self, crops):
        out = np.zeros((len(crops), 8), np.float32)
        for k, c in enumerate(crops):
            out[k, int(c[-1, 0, 0]) // 10 % 8] = 1.0
        self.calls.append(len(crops))
        return out


class World:
    def __init__(self, window_s: float = 300.0, faces: bool = True, **kw):
        self.fm = fmem() if faces else None
        if self.fm is not None:
            self.fm.submit = lambda tid, crop_, t: (self.fm.process((tid, crop_, t)), True)[1]
        self.sl = R.StableLabels(None, OsnetEmbedder(), window_s=window_s, faces=self.fm, **kw)
        self.t = 0.0

    def frame(self, persons, face_id, clothes):
        f = np.zeros((400, 700, 3), np.uint8)
        for p in persons:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            f[y1:y2, x1:x2] = clothes[p["id"]] * 10
            f[y1:y1 + (y2 - y1) * 45 // 100, x1:x2] = face_id[p["id"]] * 10
        return f

    def run(self, seconds: float, tracks: dict, face_id: dict, clothes: dict) -> None:
        for _ in range(round(seconds / DT)):
            persons = [{"id": i, "box": b} for i, b in tracks.items()]
            self.sl.update(self.t, persons, self.frame(persons, face_id, clothes))
            self.t += DT


# ------------------------------------------------------------------ Req 1 (C6a): robust gallery score in _own_check
def test_defect_c6_max_mode_lets_one_bad_crop_whitelist_an_impostor():
    """One stray impostor crop in a full gallery (19 own + 1 impostor) does not make the impostor 'same'."""
    sl = R.StableLabels(None, OsnetEmbedder())
    for k in range(19):
        sl.memory.observe("P1", float(k), unit(1, 8), list(BOX1))
    sl.memory.observe("P1", 19.0, unit(5, 8), list(BOX1))
    sl.of_track[1] = "P1"
    v = [sl._own_check(1, "P1", unit(5, 8)) for _ in range(5)]
    assert "same" not in v


# ------------------------------------------------------------------ Req 2 (C6b): young gallery below n is checked
def test_defect_c6_own_check_rejects_an_impostor_on_a_young_label():
    """A labelled track whose crop has cosine 0 against a young gallery of 3 is rejected."""
    sl = R.StableLabels(None, OsnetEmbedder())
    for k in range(3):
        sl.memory.observe("P1", float(k), unit(1, 8), list(BOX1))
    sl.of_track[1] = "P1"
    assert sl._own_check(1, "P1", unit(5, 8)) != "same"
    assert sl._own_check(1, "P1", unit(1, 8)) == "same"


# ------------------------------------------------------------------ Req 3 (C6c): _label keeps all decision crops
def test_defect_c6_label_keeps_all_decision_crops():
    """All 5 pending decision crops enter the gallery; subsequent observe calls still respect min_interval_s."""
    sl = R.StableLabels(None, OsnetEmbedder())
    sl._pending[1] = [(0.25 * k, unit(1, 8), list(BOX1)) for k in range(5)]
    sl._label(1, None, 1.0, None)
    assert sl.memory.count("P1") == 5
    assert not sl.memory.observe("P1", 1.25, unit(1, 8), list(BOX1))
    assert sl.memory.observe("P1", 1.5, unit(1, 8), list(BOX1))
    assert sl.memory.count("P1") == 6


# ------------------------------------------------------------------ Req 4 (C6e, re-ID side): reset / _unlabel bump face epoch
def test_defect_c6_queued_face_of_a_forgotten_track_is_dropped():
    """A face crop queued before StableLabels.reset is dropped and never reaches the new camera's P1 gallery."""
    fm = fmem()
    assert fm.submit(1, fcrop(2), 10.0)
    sl = R.StableLabels(None, OsnetEmbedder(), faces=fm)
    sl.reset()
    fm.process(fm._q.get_nowait())
    fm.add_sample(1, fsample(unit(5)))
    fm.bind(1, "P1")
    g = fm.people[fm.pid_of_label("P1")].gallery.matrix()
    assert all(int(np.argmax(e)) == 5 for e in g)


def test_defect_c6_queued_face_before_unlabel_is_dropped():
    """A face crop queued before StableLabels._unlabel is dropped and never lands on the unbound track."""
    fm = fmem()
    sl = R.StableLabels(None, OsnetEmbedder(), faces=fm)
    sl.of_track[1] = "P1"
    fm.bind(1, "P1")
    fm.submit(1, fcrop(2), 10.0)
    sl._unlabel(1, 10.5, unit(3, 8), list(BOX1))
    fm.process(fm._q.get_nowait())
    assert fm.n_samples(1) == 0


# ------------------------------------------------------------------ Req 5 (C6f): adopt rebinds faces, clears strikes, drops duplicate
def test_defect_c6_adopt_rebinds_faces_and_clears_strikes():
    """adopt binds the face track to the adopted label, clears _strikes, and drops any other track holding the label."""
    fm = fmem()
    sl = R.StableLabels(None, OsnetEmbedder(), faces=fm)
    sl._pending[5] = [(0.0, unit(1, 8), list(BOX1))]
    sl._label(5, "P1", 0.0, None)
    sl._pending[7] = [(0.0, unit(3, 8), list(BOX1))]
    sl._label(7, "P3", 0.0, None)
    sl._strikes[7] = 2

    sl.adopt(7, "P1")
    fm.add_sample(7, fsample(unit(4)))

    assert sl.of_track == {7: "P1"}
    assert fm.tracks[7].label == "P1"
    assert fm.tracks[5].label is None
    assert 7 not in sl._strikes


# ------------------------------------------------------------------ Req 6 (C6g): _decide_faces when body_pid is None
def _body_label_without_faces():
    w = World()
    w.fm.submit = lambda tid, crop_, t: True
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(2.0, {}, {}, {})
    assert w.sl.label_of(1) == "P1" and w.fm.pid_of_label("P1") is None
    return w


def _arrive(w, with_faces: bool, *, live: bool = False):
    w.sl._pending[9] = [(w.t + DT * k, unit(1, 8), list(BOX1)) for k in range(5)]
    w.sl._born[9] = w.sl._first[9] = w.sl._seen[9] = w.t
    if with_faces:
        x = FC.Person("f-earlier", w.fm._gallery(), label="P5", live=live)
        x.gallery.add(fsample(unit(2)))
        w.fm.people[x.pid] = x
        w.fm.tracks[9] = FC._Track(samples=[fsample(unit(2)), fsample(unit(2))])
    w.sl._decide(w.t + 1.25, {9})
    return w.sl.label_of(9), w.sl.decisions[-1]


def test_defect_c6_combine_without_body_face_does_not_abstain():
    """Body accepts P1 (no face person), face accepts non-live earlier-session person X -> matches P1 and binds X to P1."""
    w = _body_label_without_faces()
    label, d = _arrive(w, with_faces=True, live=False)
    assert label == "P1" and not d["abstained"]
    assert w.fm.pid_of_label("P1") == "f-earlier"


def test_c6_combine_without_body_face_abstains_when_face_is_live_elsewhere():
    """When body_pid is None and fpid is live under a different label, _decide_faces abstains."""
    w = _body_label_without_faces()
    label, d = _arrive(w, with_faces=True, live=True)
    assert label != "P1" and d["abstained"] is True


def test_ok_c6_combine_body_only_still_matches():
    """Control: with body_pid None and no accepted face, the body match goes through (P1)."""
    w = _body_label_without_faces()
    label, _ = _arrive(w, with_faces=False)
    assert label == "P1"


def _return_with_face(face_first: bool):
    w = _body_label_without_faces()
    x = FC.Person("f-earlier", w.fm._gallery(), label="P5", live=False)
    x.gallery.add(fsample(unit(2)))
    w.fm.people[x.pid] = x
    w.fm.submit = lambda tid, crop_, t: (w.fm.process((tid, crop_, t)), True)[1]
    if face_first:
        w.fm.tracks[9] = FC._Track(samples=[fsample(unit(2)), fsample(unit(2))])
    w.run(8.0, {9: BOX1}, {9: 2}, {9: 1})
    ds = [d for d in w.sl.decisions if d.get("track_id") == 9]
    return w.sl.label_of(9), ds


def test_ok_c6g_natural_order_body_first_matches_p1():
    """Control: body decides first and track 9 is P1."""
    label, _ = _return_with_face(face_first=False)
    assert label == "P1"


def test_ok_c6g_natural_order_face_first_does_not_abstain():
    """Control: faces on track before body crops -> face-only branch decides first, no abstain."""
    label, ds = _return_with_face(face_first=True)
    assert ds and not any(d.get("abstained") for d in ds) and label == "P5"


# ------------------------------------------------------------------ Revision 1: SessionPeople.appearance wired to StableLabels
def test_revision1_appearance_hook_wired_to_relink():
    """StableLabels.appearance returns True/False/None and refuses mismatched relinks when wired into SessionPeople."""
    A, N = [20.0, 40.0, 80.0, 150.0], [30.0, 40.0, 90.0, 150.0]
    fr = [(100.0 + 0.25 * i, [{"id": 1, "box": A, "conf": 0.9}]) for i in range(6)]
    fr += [(101.5 + 0.25 * i, [{"id": 4, "box": N, "conf": 0.9}]) for i in range(8)]
    t_now = [100.5]

    class Tracks:
        def latest(self):
            seen = [(t, p) for t, p in fr if t <= t_now[0]]
            return {"t": seen[-1][0], "w": 320, "h": 180, "persons": seen[-1][1]}

        def trail_since(self, t):
            return [(tt, pp) for tt, pp in fr if t < tt <= t_now[0]]

    tr = Tracks()
    sl = R.StableLabels(tr, OsnetEmbedder())
    # No embedding yet -> None
    assert sl.appearance("P1", 4) is None

    # Wire via PersonLabels.install() and verify _relink refuses the mismatched track
    sp = FO.SessionPeople(tr)
    loop = types.SimpleNamespace(tracks=tr, focus=sp)
    pl = LS.PersonLabels(loop, OsnetEmbedder())
    pl.stable = sl
    pl.of_track = sl.of_track
    pl.install()
    assert sp.appearance == sl.appearance

    sp.select_id(1)
    sp.sync()
    # Populate P1 gallery with clothes 1, and track 4 pending with clothes 5 (mismatch -> False)
    for k in range(3):
        sl.memory.observe("P1", float(k), unit(1, 8), A)
    sl._pending[4] = [(101.5, unit(5, 8), N)]
    assert sl.appearance("P1", 4) is False

    t_now[0] = 103.0
    assert sp.sync() == [] and sp.bound == {"P1": 1} and sp.relink_refused[-1]["why"] == "appearance"

    # Matching embedding -> True -> relink succeeds on a fresh SessionPeople
    sp2 = FO.SessionPeople(tr)
    sp2.appearance = sl.appearance
    t_now[0] = 100.5
    sp2.select_id(1)
    sp2.sync()
    sl._pending[4] = [(101.5, unit(1, 8), N)]
    assert sl.appearance("P1", 4) is True
    t_now[0] = 103.0
    assert sp2.sync() == [("relinked", "P1")] and sp2.bound == {"P1": 4}
    assert threading.active_count() >= 1
