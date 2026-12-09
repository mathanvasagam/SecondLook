"""T203: `live_server.PersonLabels` asks `reid.StableLabels` first: a person who leaves and returns keeps their label, two people keep
P1/P2 across a 3 s loss of one track, no embedder gives the T192 numbers; selection ("watch P2") and the label readers agree.
The embedder is a stand-in (a crop's pixel value says who it shows); the stable labels are driven by `update`, no thread, no model."""
import pathlib
import sys
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from secondlook.watch import focus as F
from secondlook.watch import live_server as L

DT = 0.25
A, B = 1, 2          # who a track shows (identity), not the track id
LEFT, RIGHT = (50, 50, 110, 200), (300, 50, 360, 200)


class Embedder:
    def __init__(self):
        self.rng = np.random.default_rng(3)

    def embed(self, crops):
        out = np.zeros((len(crops), 8), np.float32)
        for k, c in enumerate(crops):
            out[k, int(c[0, 0, 0]) // 10] = 1.0
            out[k] += self.rng.normal(0, 0.03, 8).astype(np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class Tracks:
    """A tracker stand-in: `latest()`, `trail_since()` and `recent_frames()` of what `World.run` fed."""

    def __init__(self):
        self.d = {"t": None, "persons": []}
        self.trail: list = []
        self.frames: list = []

    def latest(self):
        return self.d

    def trail_since(self, t):
        return [e for e in self.trail if e[0] > t]

    def recent_frames(self):
        return self.frames[-8:]


class World:
    def __init__(self, embedder="stand-in"):
        self.tracks = Tracks()
        self.loop = SimpleNamespace(tracks=self.tracks, focus=None)
        self.labels = L.PersonLabels(self.loop, Embedder() if embedder == "stand-in" else embedder)
        self.t = 0.0

    def run(self, seconds, tracks, who):
        for _ in range(round(seconds / DT)):
            persons = [{"id": i, "box": b} for i, b in tracks.items()]
            f = np.zeros((300, 600, 3), np.uint8)
            for p in persons:
                x1, y1, x2, y2 = (int(v) for v in p["box"])
                f[y1:y2, x1:x2] = who[p["id"]] * 10
            self.tracks.d = {"t": self.t, "persons": persons}
            self.tracks.trail.append((self.t, persons))
            self.tracks.frames.append((self.t, f))
            if self.labels.stable is not None:
                self.labels.stable.update(self.t, persons, f)
            self.labels.observe()
            self.t += DT

    def name(self, tid):
        return self.labels.name(tid)


def test_exit_and_return_keeps_p1():
    w = World()
    w.run(3.0, {1: LEFT}, {1: A})
    assert w.name(1) == "P1"
    w.run(10.0, {}, {})
    w.run(3.0, {6: LEFT}, {6: A})                                   # a new tracker id, the same person
    assert w.name(6) == "P1" and w.labels.stable.next_no == 2


def test_two_people_keep_p1_p2_across_a_3_s_loss_of_one_track():
    w = World()
    who = {1: A, 2: B}
    w.run(3.0, {1: LEFT, 2: RIGHT}, who)
    assert (w.name(1), w.name(2)) == ("P1", "P2")
    w.run(3.0, {2: RIGHT}, who)                                     # P1's track is lost for 3 s
    assert w.name(2) == "P2"
    w.run(3.0, {2: RIGHT, 9: LEFT}, {2: B, 9: A})                   # and comes back under a new id
    assert (w.name(2), w.name(9)) == ("P2", "P1") and w.labels.stable.next_no == 3
    seen = w.labels.annotate(w.tracks.latest())
    assert {p["id"]: p["label"] for p in seen["persons"]} == {2: "P2", 9: "P1"}
    assert w.labels.visible() == {"P2": 2, "P1": 9}


def test_without_an_embedder_the_numbers_are_the_t192_ones():
    w = World(embedder=None)
    assert w.labels.stable is None
    w.run(1.0, {1: LEFT}, {1: A})
    w.run(1.0, {}, {})
    w.run(1.0, {6: LEFT}, {6: A})                                   # a new track id: a new number, as before
    assert (w.name(1), w.name(6)) == ("P1", "P2")
    w.labels.start()
    w.labels.stop()                                                 # no thread in this mode: both are no-ops


def test_no_tracker_means_no_stable_labels():
    labels = L.PersonLabels(SimpleNamespace(tracks=None, focus=None), Embedder())
    assert labels.stable is None and labels.visible() == {}


class Focus:
    """The part of `focus.SessionPeople` that `PersonLabels.install` and the selection touch."""
    MAX = F.MAX_PEOPLE

    def __init__(self):
        self.bound: dict[str, int] = {}
        self._lock = __import__("threading").RLock()

    def _bind(self, track_id, label=None, seed=None):
        self.bound[label] = track_id
        return label


def test_selecting_a_returning_person_binds_the_stable_label():
    w = World()
    w.loop.focus = Focus()
    w.labels.install()
    who = {1: A, 2: B}
    w.run(3.0, {1: LEFT, 2: RIGHT}, who)
    w.run(5.0, {2: RIGHT}, who)
    w.run(3.0, {2: RIGHT, 7: LEFT}, {2: B, 7: A})
    assert w.loop.focus._bind(7) == "P1"                            # "watch P1": the person at track 7 is P1, not a new number
    assert w.loop.focus.bound == {"P1": 7}
    assert w.labels.visible()["P1"] == 7


def test_a_person_selected_before_the_labels_decide_gets_the_next_free_number():
    w = World()
    w.loop.focus = Focus()
    w.labels.install()
    w.run(3.0, {1: LEFT}, {1: A})
    w.run(2.0, {}, {})                                              # P1 is out of view, so a new track has to wait to be compared
    w.run(0.25, {4: RIGHT}, {4: B})                                 # listed, not labelled yet (too few crops)
    assert w.name(4) is None
    assert w.loop.focus._bind(4) == "P2" and w.name(4) == "P2"
    w.run(6.0, {4: RIGHT, 5: LEFT}, {4: B, 5: 3})
    assert (w.name(4), w.name(5)) == ("P2", "P3")                   # the stable labels go on from the selected person's number


def test_a_bound_label_on_a_new_track_is_adopted():
    w = World()
    w.loop.focus = Focus()
    w.labels.install()
    w.run(3.0, {1: LEFT}, {1: A})
    w.loop.focus.bound["P1"] = 8                                    # a relink / "P1 back?" moved P1 to track 8
    w.run(0.5, {8: LEFT}, {8: A})
    assert w.name(8) == "P1"
