"""T202: stable person labels (`reid.StableLabels`) on synthetic tracks: exit and return, short loss, two people crossing, new people
get new labels, the window, the label is never given twice. The embedder is a stand-in (a crop's pixel value says who it shows); no model."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from secondlook.watch import reid as R

DT = 0.25
A, B, C = 1, 2, 3          # who a track shows (identity), not the track id


class Embedder:
    """crop -> a unit vector of its identity (pixel value / 10) plus a little noise."""

    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.calls = 0

    def embed(self, crops):
        out = np.zeros((len(crops), 8), np.float32)
        for k, c in enumerate(crops):
            out[k, int(c[0, 0, 0]) // 10] = 1.0
            out[k] += self.rng.normal(0, 0.03, 8).astype(np.float32)
        self.calls += len(crops)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class World:
    """Tracker results over time: `who` maps a track id to its identity, `box` to where it stands."""

    def __init__(self, **kw):
        self.sl = R.StableLabels(None, Embedder(), **kw)
        self.t = 0.0

    def frame(self, persons, who):
        f = np.zeros((300, 600, 3), np.uint8)
        for p in persons:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            f[y1:y2, x1:x2] = who[p["id"]] * 10
        return f

    def run(self, seconds, tracks, who):
        """`tracks`: track id -> box (x1, y1, x2, y2), constant over the period; [] / {} = nobody in view."""
        for _ in range(round(seconds / DT)):
            persons = [{"id": i, "box": b} for i, b in tracks.items()]
            self.sl.update(self.t, persons, self.frame(persons, who))
            self.t += DT

    def label(self, tid):
        return self.sl.label_of(tid)


LEFT, RIGHT = (50, 50, 110, 200), (300, 50, 360, 200)


def two_people(w):
    who = {1: A, 2: B}
    w.run(3.0, {1: LEFT, 2: RIGHT}, who)
    assert (w.label(1), w.label(2)) == ("P1", "P2")
    return who


def test_first_people_get_the_first_labels_at_once():
    w = World()
    w.run(0.5, {5: LEFT, 9: RIGHT}, {5: A, 9: B})
    assert sorted(w.sl.of_track.values()) == ["P1", "P2"] and all(d["new"] for d in w.sl.decisions)


def test_a_person_who_left_and_returns_gets_the_old_label_with_new_track_ids():
    w = World()
    two_people(w)
    w.run(10.0, {}, {})                                          # both leave the view
    w.run(3.0, {7: RIGHT, 8: LEFT}, {7: A, 8: B})               # they come back with new tracks, in the other places
    assert (w.label(7), w.label(8)) == ("P1", "P2")
    assert w.sl.next_no == 3 and not [d for d in w.sl.decisions[2:] if d["new"]]
    assert all(d["score"] >= R.GATE_TAU for d in w.sl.decisions[2:])


def test_a_short_loss_with_a_new_track_id_keeps_the_label():
    w = World()
    two_people(w)
    w.run(1.0, {2: RIGHT}, {2: B})                              # P1 is lost for a second
    w.run(3.0, {2: RIGHT, 6: LEFT}, {2: B, 6: A})               # a new track at the same place
    assert (w.label(2), w.label(6)) == ("P2", "P1")
    assert w.sl.next_no == 3


def test_one_person_only_returning_keeps_the_label():
    w = World()
    w.run(3.0, {1: LEFT}, {1: A})
    w.run(2.0, {}, {})
    w.run(3.0, {4: LEFT}, {4: A})
    assert (w.label(1), w.label(4)) == ("P1", "P1") and w.sl.next_no == 2


def test_a_new_person_gets_a_new_label_never_a_lost_ones():
    w = World()
    two_people(w)
    w.run(3.0, {}, {})
    w.run(6.0, {9: LEFT}, {9: C})                               # nobody P1 or P2 looks like: waits, then is new
    assert w.label(9) == "P3" and w.sl.decisions[-1]["new"]
    w.run(3.0, {9: LEFT, 10: RIGHT}, {9: C, 10: A})             # P1 returns while P3 is in view
    assert (w.label(9), w.label(10)) == ("P3", "P1")


def test_the_window_ends_and_the_same_looking_person_is_new():
    w = World(window_s=20.0)
    w.run(3.0, {1: LEFT}, {1: A})
    w.run(30.0, {}, {})
    w.run(3.0, {2: LEFT}, {2: A})
    # T242 (C-10): after the window the same-looking person is new, with a NEW number (T214 gave P1 again, so P1's history mixed two
    # people); the old track is forgotten
    assert w.label(2) == "P2" and w.label(1) is None


def test_a_label_in_view_is_never_given_to_a_second_track():
    w = World()
    w.run(3.0, {1: LEFT}, {1: A})
    w.run(4.5, {1: LEFT, 2: RIGHT}, {1: A, 2: A})               # a second track that looks the same, P1 is still in view
    assert (w.label(1), w.label(2)) == ("P1", "P2")


def test_two_new_tracks_for_one_lost_person_only_one_gets_the_label():
    w = World()
    w.run(3.0, {1: LEFT}, {1: A})
    w.run(2.0, {}, {})
    w.run(5.0, {5: LEFT, 6: RIGHT}, {5: A, 6: A})
    assert sorted([w.label(5), w.label(6)]) == ["P1", "P2"]


def test_people_crossing_with_stable_ids_keep_labels_and_overlap_adds_no_samples():
    w = World()
    who = two_people(w)
    n1, n2 = w.sl.memory.count("P1"), w.sl.memory.count("P2")
    w.run(2.0, {1: (150, 50, 250, 200), 2: (170, 50, 270, 200)}, who)      # standing in each other's boxes
    assert (w.sl.memory.count("P1"), w.sl.memory.count("P2")) == (n1, n2)
    w.run(2.0, {1: RIGHT, 2: LEFT}, who)                                   # on the other side now
    assert (w.label(1), w.label(2)) == ("P1", "P2")


def test_people_crossing_that_lose_both_tracks_get_their_labels_back_swapped_ids():
    w = World()
    two_people(w)
    w.run(1.0, {}, {})                                          # the tracker loses both while they cross
    w.run(3.0, {11: LEFT, 12: RIGHT}, {11: B, 12: A})           # ... and returns them in the other order
    assert (w.label(11), w.label(12)) == ("P2", "P1") and w.sl.next_no == 3


def test_step_reads_the_tracker_and_visible_lists_labels():
    class Tracks:
        def __init__(self):
            self.d = {"t": None, "persons": []}
            self.fr = []

        def latest(self):
            return self.d

        def recent_frames(self):
            return self.fr

    tr = Tracks()
    sl = R.StableLabels(tr, Embedder())
    w = World()
    persons = [{"id": 4, "box": LEFT}]
    for k in range(4):
        tr.d = {"t": k * DT, "persons": persons}
        tr.fr = [(k * DT, w.frame(persons, {4: A}))]
        sl.step()
        sl.step()                                               # the same result twice is read once
    # a labelled person is sampled every 0.5 s; T242 (C-10): a new number needs two crops (0.25 s apart), so three crops in all
    assert sl.visible(persons) == {"P1": 4} and sl.embedder.calls == 3
    sl.adopt(20, "P7")
    assert sl.label_of(20) == "P7" and sl.next_no == 8


def test_decide_is_unchanged_by_ranked():
    m = R.PersonMemory(min_interval_s=0.0)
    m.observe("P1", 0.0, [1, 0, 0], (0, 0, 1, 1))
    m.observe("P2", 0.0, [0, 1, 0], (0, 0, 1, 1))
    q = np.array([[1, 0.1, 0]] * 5, np.float32)
    assert m.ranked(q)[0][0] == "P1" and m.decide(q)[0] == "P1" and m.decide(q[:3])[0] is None
