"""5 Dec 2026: a name given to a person (Settings, People) is the person's on every camera. Another camera's labels are its own, so
face.FaceNamer matches the faces of its labelled people against the named people's galleries; the live server then names that camera's
alerts, chips and rules with it."""
import copy
import pathlib
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from secondlook.watch import face as FC

DIM = FC.EMBED_DIM


def unit(i):
    v = np.zeros(DIM, np.float32)
    v[i] = 1.0
    return v


class FakeDetector:
    def detect(self, bgr):
        h, w = bgr.shape[:2]
        kps = np.array([[w * .35, h * .4], [w * .65, h * .4], [w * .5, h * .55], [w * .38, h * .7], [w * .62, h * .7]], np.float32)
        return [FC.Face((w * .2, h * .2, w * .8, h * .8), 0.95, kps)]


class FakeEmbedder:
    def embed_aligned(self, crops):
        return np.stack([unit(int(c.mean()) // 10) for c in crops]).astype(np.float32)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def memory():
    c = copy.deepcopy(FC.load_cfg())
    c["capture"].update({"min_quality": 0.0, "min_face_px": 10})
    m = FC.FaceMemory(FakeDetector(), FakeEmbedder(), None, c, Clock())
    for pid, i, alias in (("f1", 1, "Ashok"), ("f2", 2, None)):
        p = FC.Person(pid, FC.FaceGallery(c["gallery"]["quota"]), label=f"P{i}", alias=alias)
        p.gallery.add(FC.FaceSample(unit(i), 0.9, "frontal", 0.0, 0.0))
        m.people[pid] = p
    return m


def crop(identity):
    return np.full((120, 120, 3), identity * 10 + 5, np.uint8)      # FakeEmbedder: mean // 10 -> unit(identity)


def test_a_named_face_names_the_label_after_two_agreeing_verdicts():
    n = FC.FaceNamer(memory(), clock=Clock())
    assert n.match(unit(1)) == "Ashok" and n.match(unit(2)) is None and n.match(unit(7)) is None      # unnamed and unknown: no name
    assert n.process(("P3", crop(1), 1.0)) is None      # one verdict is not enough
    assert n.process(("P3", crop(1), 2.0)) == "Ashok"
    assert n.names() == {"P3": "Ashok"} and n.label_of("ashok") == "P3"
    assert n.named_in("tell me when Ashok drinks water") == [{"name": "Ashok", "label": "P3"}]
    n.process(("P3", crop(7), 3.0))
    n.process(("P3", crop(7), 4.0))      # two of the last three name nobody: the name goes
    assert n.name_of("P3") is None


def test_one_name_one_label_and_offer_is_rate_limited_and_needs_a_named_person():
    m = memory()
    n = FC.FaceNamer(m, clock=Clock())
    n.vote("P1", "Ashok")
    n.vote("P1", "Ashok")
    n.vote("P4", "Ashok")
    n.vote("P4", "Ashok")
    assert n.names() == {"P4": "Ashok"}
    frame = np.full((300, 300, 3), 15, np.uint8)
    assert n.offer("P5", frame, (10, 10, 200, 290), 1.0) is True
    assert n.offer("P5", frame, (10, 10, 200, 290), 1.5) is False      # at most one crop per second per label
    m.people["f1"].alias = None
    assert n.offer("P5", frame, (10, 10, 200, 290), 3.0) is False      # nobody is named: nothing to match


def test_a_label_not_seen_for_long_loses_its_name():
    clock = Clock()
    n = FC.FaceNamer(memory(), clock=clock)
    n.offer("P2", np.zeros((10, 10, 3), np.uint8), (0, 0, 5, 5), 1.0)
    n.vote("P2", "Ashok")
    n.vote("P2", "Ashok")
    clock.t += FC.NAMER_FORGET_S + 1
    assert n.names() == {}


def test_the_worker_matches_queued_crops():
    n = FC.FaceNamer(memory(), clock=Clock()).start()
    try:
        frame = np.full((300, 300, 3), 15, np.uint8)
        for t in (1.0, 2.5):
            assert n.offer("P2", frame, (0, 0, 300, 300), t)
            end = time.time() + 3
            while not n._q.empty() and time.time() < end:
                time.sleep(0.01)
        end = time.time() + 3
        while n.name_of("P2") is None and time.time() < end:
            time.sleep(0.02)
        assert n.name_of("P2") == "Ashok"
    finally:
        n.stop()


def test_the_live_server_names_another_cameras_people():
    from secondlook.watch import live_server as L
    slot1 = SimpleNamespace(index=1, namer=SimpleNamespace(names=lambda: {"P3": "Ashok"}))
    live = SimpleNamespace(slots=[SimpleNamespace(index=0, namer=None)], faces=SimpleNamespace(aliases=lambda: {"Ashok": {"label": "P1"}}))
    assert L.Live.names_on(live, slot1) == {"P3": "Ashok"}
    assert L.Live.names_on(live, live.slots[0]) == {"P1": "Ashok"}
    assert L.Live.names_on(SimpleNamespace(slots=live.slots, faces=None), live.slots[0]) == {}
