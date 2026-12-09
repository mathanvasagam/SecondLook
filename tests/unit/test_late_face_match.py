"""5 Dec 2026: a person who walks in turned away gets a new label before any face is seen ("track 42 -> new face none" in the live
log). When their face shows a moment later and matches a stored (named) person, the track becomes that person: same name, their old
label when it is free."""
from tests.unit.test_t229_face import BOX1, BOX2, World

from secondlook.watch import reid as R


def hide_faces(w):
    real = w.fm.detector.detect
    w.fm.detector.detect = lambda bgr: []
    return lambda: setattr(w.fm.detector, "detect", real)


def test_a_late_face_gives_back_the_named_person_after_a_clothes_change():
    w = World()
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    pid = w.fm.pid_of_label("P1")
    w.fm.set_alias("P1", "Ashok", {"by": "the person", "date": "2026-12-05"})
    w.run(12.0, {}, {}, {})                                   # gone past the window: the label is free, the face stays stored
    show = hide_faces(w)
    w.run(7.0, {9: BOX1}, {9: 2}, {9: 3})                     # back in other clothes, face not visible: a new number
    assert w.sl.decisions[-1]["new"] is True
    show()
    w.run(3.0, {9: BOX1}, {9: 2}, {9: 3})                     # the face turns to the camera
    assert w.sl.label_of(9) == "P1" and w.sl.decisions[-1]["late_face"] is True
    assert w.fm.aliases()["Ashok"]["label"] == "P1" and w.fm.pid_of_label("P1") == pid
    assert len(w.fm.people) == 1                              # the person made for the new number was merged, not kept as a twin


def test_a_late_face_keeps_the_new_label_when_the_old_one_is_taken():
    w = World(window_s=300.0)
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.fm.set_alias("P1", "Ashok", {"by": "the person", "date": "2026-12-05"})
    w.run(2.0, {}, {}, {})
    show = hide_faces(w)
    w.run(7.0, {9: BOX1, 5: BOX2}, {9: 2, 5: 6}, {9: 3, 5: 7})
    new = w.sl.label_of(9)
    assert new != "P1"
    w.sl.of_track[5] = "P1"                                   # somebody else holds P1 now
    show()
    w.run(3.0, {9: BOX1}, {9: 2}, {9: 3})
    assert w.sl.label_of(9) == new and w.fm.aliases()["Ashok"]["label"] == new


def test_a_stranger_stays_new_and_the_check_ends():
    w = World()
    w.run(4.0, {1: BOX1}, {1: 2}, {1: 1})
    w.run(12.0, {}, {}, {})
    show = hide_faces(w)
    w.run(7.0, {9: BOX1}, {9: 5}, {9: 3})
    show()
    lb = w.sl.label_of(9)
    w.run(R.LATE_FACE_S + 2, {9: BOX1}, {9: 5}, {9: 3})       # another face: never matched; the late check expires
    assert w.sl.label_of(9) == lb and 9 not in w.sl._late and len(w.fm.people) == 2
