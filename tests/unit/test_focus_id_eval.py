"""T85: the focus-id evaluator on a synthetic GT and trace, and the SessionPeople trace / pending_box hooks. No model."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import focus_id_eval as E
from secondlook.watch import focus as F

# two dancers; GT frames 101, 103, 105, 107 (video frames 0..3); scale 0.5 -> A at x 0..100, B at x 200..300 (after scaling)
GT = "\n".join(
    f"{101 + 2 * k},{i},{x},0,200,400,1,1,1" for k in range(4) for i, x in ((1, 0), (2, 400))
)


def row(k, box, events=()):
    return {"t": k * 0.2, "frame": k, "id": 7, "box": box, "sam_box": None, "events": list(events)}


A, B = [0, 0, 100, 200], [200, 0, 300, 200]


def test_load_and_seed_box():
    gt = E.load_gt(GT)
    assert sorted(gt[101]) == [1, 2]
    assert E.gt_box(gt, 101, 2, 0, 2, 0.5) == [200.0, 0.0, 300.0, 200.0]
    assert E.gt_box(gt, 101, 2, 0, 9, 0.5) is None


def test_all_correct():
    r = E.evaluate([row(k, A) for k in range(4)], E.load_gt(GT), 1, 0.5, 101, 2)
    assert r["correct"] == 1.0 and r["wrong"] == 0 and r["tracker_gap"] == 0 and r["missing_rows"] == 0 and r["first_wrong_frame"] is None


def test_swap_lost_and_relinks():
    rows = [row(0, A), row(1, A), row(2, B, ["relinked"]), row(3, None, ["lost"])]
    r = E.evaluate(rows, E.load_gt(GT), 1, 0.5, 101, 2)
    assert (r["correct"], r["wrong"], r["tracker_gap"], r["unbound"]) == (0.5, 0.25, 0.25, 0)
    assert r["first_wrong_frame"] == 2
    assert (r["relinks"], r["relinks_right"], r["relinks_wrong"]) == (1, 0, 1)


def test_right_relink_and_box_on_nobody():
    rows = [row(0, [500, 0, 600, 200]), row(1, A, ["relinked"])]
    r = E.evaluate(rows, E.load_gt(GT), 1, 0.5, 101, 2)
    assert r["wrong"] == 0.5 and r["first_wrong_frame"] == 0
    assert (r["relinks_right"], r["relinks_wrong"]) == (1, 0)


def test_unbound_missing_rows_and_header():
    rows = [{"header": True, "seed_iou": 0.8}, row(0, A), {**row(1, None), "lost": True}, row(3, A)]
    r = E.evaluate(rows, E.load_gt(GT), 1, 0.5, 101, 2)
    assert (r["unbound"], r["tracker_gap"], r["missing_rows"], r["seed_iou"]) == (1 / 3, 0, 1, 0.8)
    assert r["frames"] == 3 and r["gt_frames"] == 4


def test_frames_without_gt_are_skipped():
    r = E.evaluate([row(50, A)], E.load_gt(GT), 1, 0.5, 101, 2)
    assert r["frames"] == 0


class Tracks:
    def __init__(self, frames):
        self.frames = frames

    def latest(self):
        t, p = self.frames[-1]
        return {"t": t, "w": 960, "h": 540, "persons": list(p)}

    def trail_since(self, t):
        return [(tt, pp) for tt, pp in self.frames if tt > t]


def test_session_pending_box_and_trace():
    frames = [(1.0, [{"id": 5, "box": A}, {"id": 6, "box": B}]), (1.25, [{"id": 5, "box": A}]),
              (1.5, [{"id": 5, "box": A}, {"id": 6, "box": B}])]
    p = F.SessionPeople(Tracks(frames), relink="off")
    p.pending_box = [205, 0, 305, 200]
    got = []
    p.trace = got.append
    p.sync()
    assert p.bound == {"P1": 6} and p.pending_box is None
    assert [g["box"] for g in got] == [B, None, B]
    assert got[0]["id"] == 6 and got[0]["sam_box"] is None and got[0]["events"] == []


def test_pending_box_stays_when_nothing_overlaps():
    p = F.SessionPeople(Tracks([(1.0, [{"id": 5, "box": A}])]), relink="off")
    p.pending_box = [800, 400, 900, 500]
    p.sync()
    assert p.bound == {} and p.pending_box is not None


def test_pending_box_without_a_match_becomes_untracked_after_wait():
    p = F.SessionPeople(Tracks([(1.0, [{"id": 5, "box": A}]), (2.5, [{"id": 5, "box": A}])]), relink="off")
    p.pending_box = [800, 400, 900, 500]
    p.sync()
    assert p.pending_box is None and p.bound == {"P1": F.NO_TRACK}


def test_pending_box_needs_iou_half():
    p = F.SessionPeople(Tracks([(1.0, [{"id": 5, "box": [0, 0, 100, 200]}]), (1.25, [{"id": 5, "box": [0, 0, 100, 200]}])]),
                        relink="off")
    p.pending_box = [40, 0, 140, 200]       # IoU 0.43 with id 5
    p.sync()
    assert p.bound == {} and p.pending_box is not None


def test_sam_filled_rows_are_counted_and_scored_by_the_box_used():
    gt = {101: {3: [0, 0, 10, 10], 4: [50, 0, 60, 10]}, 103: {3: [0, 0, 10, 10], 4: [50, 0, 60, 10]}}
    rows = [{"frame": 0, "box": [0, 0, 10, 10], "box_src": "tracker"}, {"frame": 1, "box": [0, 0, 10, 10], "box_src": "sam"}]
    res = E.evaluate(rows, gt, 3, 1.0, 101, 2)
    assert res["sam_filled"] == 0.5 and res["sam_filled_correct"] == 1.0 and res["correct"] == 1.0


def test_per_person_rows_are_scored_separately():
    """T94: a trace has one row per person per frame; `person` picks the rows scored (rows without it are P1)."""
    rows = []
    for k in range(4):
        rows.append({"frame": k, "person": "P1", "box": A})
        rows.append({"frame": k, "person": "P2", "box": B if k < 2 else A})      # P2 slips onto dancer 1 from frame 2
    gt = E.load_gt(GT)
    p1 = E.evaluate(rows, gt, 1, 0.5, 101, 2, person="P1")
    p2 = E.evaluate(rows, gt, 2, 0.5, 101, 2, person="P2")
    assert p1["frames"] == 4 and p1["correct"] == 1.0
    assert p2["frames"] == 4 and p2["correct"] == 0.5 and p2["first_wrong_frame"] == 2
    assert E.evaluate([row(k, A) for k in range(4)], gt, 1, 0.5, 101, 2)["correct"] == 1.0      # old traces: P1


def test_session_trace_has_one_row_per_bound_person():
    frames = [(1.0, [{"id": 5, "box": A}, {"id": 6, "box": B}]), (1.25, [{"id": 5, "box": A}])]
    p = F.SessionPeople(Tracks(frames), relink="off")
    p.select_id(5, check=False)
    p.select_id(6, check=False)
    got = []
    p.trace = got.append
    p.sync()
    assert [(g["person"], g["box"]) for g in got] == [("P1", A), ("P2", B), ("P1", A), ("P2", None)]
