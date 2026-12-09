"""T339 (audit F17): the overlap relink refuses when another track ended beside the person on the same frame; a group SAM restart
seeds each person only with a box drawn near the restart frame; `resume()` forgets the old SAM seed. Ported from the verification
record (logs/audit_verify/F17/test_f17.py, test_f17_recheck.py). Stand-ins only: no model, no GPU."""
from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch import held as H

W, HH = 320, 180


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t


class Tracks:
    """Stand-in TrackRunner: `frames` = [(t, persons)]; only frames with t <= clock.now() exist."""

    def __init__(self, clock, frames):
        self.clock, self.frames = clock, frames

    def _seen(self):
        return [(t, p) for t, p in self.frames if t <= self.clock.now()]

    def latest(self):
        s = self._seen()
        return {"t": s[-1][0] if s else None, "w": W, "h": HH, "persons": list(s[-1][1]) if s else []}

    def trail_since(self, t):
        return [(tt, pp) for tt, pp in self._seen() if tt > t]


class Sam:
    def __init__(self):
        self.starts, self.stops = [], []

    def focus_start(self, person, t, box, size=None):
        self.starts.append((person, t, list(box)))

    def focus_stop(self, person):
        self.stops.append(person)

    def focus_latest(self, person):
        return None


def p(i, box):
    return {"id": i, "box": [float(v) for v in box], "conf": 0.9}


def run_relink(frames, select, t_bind=100.5, t_end=103.0, **kw):
    clk = Clock(t_bind)
    sp = F.SessionPeople(Tracks(clk, frames), **kw)
    for tid in select:
        sp.select_id(tid)
    sp.sync()
    clk.t = t_end
    return sp, sp.sync()


# ------------------------------------------------------------------ requirement 1 (F17-1b, F17-1c): the overlap relink
def test_bystander_fragment_is_not_taken_when_both_tracks_end_together():
    """P1 (id 1) and an unselected bystander (id 3) end on the same frame; one new id 4 overlaps both last boxes: refused."""
    A, U, N = [20, 40, 80, 150], [50, 40, 110, 150], [40, 40, 100, 150]
    fr = [(100.0 + 0.25 * i, [p(1, A), p(3, U)]) for i in range(6)]
    fr += [(101.5 + 0.25 * i, [p(4, N)]) for i in range(8)]
    assert F._overlaps(A, N) and F._overlaps(U, N)
    sp, ch = run_relink(fr, [1])
    assert sp.bound == {"P1": 1}, f"P1 took id 4 (could be the bystander): {ch} {sp.relinks}"
    assert sp.relink_refused and sp.relink_refused[0]["candidate"] == 4 and sp.relink_refused[0]["ended"] == [3]


def test_crossing_with_both_tracks_ending_on_one_frame_does_not_swap_p1_and_p2():
    """P1 and P2 both end on the same frame; two new ids appear, each where the other person stood: no P1/P2 swap."""
    A, B = [20, 40, 80, 150], [100, 40, 160, 150]
    P2_AT_A, P1_AT_B = [30, 40, 90, 150], [110, 40, 170, 150]
    assert F.iou(B, P2_AT_A) == 0 and not F._overlaps(B, P2_AT_A) and F._overlaps(A, P2_AT_A)
    assert not F._overlaps(A, P1_AT_B) and F._overlaps(B, P1_AT_B)
    fr = [(100.0 + 0.25 * i, [p(1, A), p(2, B)]) for i in range(6)]
    fr += [(101.5 + 0.25 * i, [p(6, P2_AT_A), p(5, P1_AT_B)]) for i in range(8)]   # id 5 = real P1, id 6 = real P2
    sp, ch = run_relink(fr, [1, 2])
    assert sp.bound != {"P1": 6, "P2": 5}, f"P1<->P2 swapped: {ch} {sp.relinks}"
    assert sp.bound == {"P1": 1, "P2": 2} and not [c for c in ch if c[0] == "relinked"]


def test_single_drop_beside_a_bound_p2_stays_without_a_hijack():
    A, B = [20, 40, 80, 150], [85, 40, 145, 150]             # adjacent, IoU 0
    fr = [(100.0 + 0.25 * i, [p(1, A), p(2, B)]) for i in range(6)]
    fr += [(101.5, [p(2, B)]), (101.75, [p(2, B)])]          # P1 drops for 2 frames
    fr += [(102.0 + 0.25 * i, [p(1, A), p(2, B)]) for i in range(6)]
    sp, ch = run_relink(fr, [1, 2])
    assert sp.bound == {"P1": 1, "P2": 2} and not [c for c in ch if c[0] == "relinked"]
    fr2 = fr[:8] + [(102.0 + 0.25 * i, [p(3, A), p(2, B)]) for i in range(6)]   # P1 back as a new id; P2's track goes on
    sp, ch = run_relink(fr2, [1, 2])
    assert sp.bound == {"P1": 3, "P2": 2}
    fr3 = [(100.0 + 0.25 * i, [p(1, A), p(2, [90, 40, 150, 150])]) for i in range(6)]   # P2 walks onto P1's spot
    fr3 += [(101.5, [p(2, [30, 40, 90, 150])]), (101.75, [p(2, [25, 40, 85, 150])])]
    fr3 += [(102.0 + 0.25 * i, [p(1, A), p(2, [60, 40, 120, 150])]) for i in range(6)]
    sp, ch = run_relink(fr3, [1, 2])
    assert sp.bound == {"P1": 1, "P2": 2} and not [c for c in ch if c[0] == "relinked"]


def test_a_lone_fragment_still_relinks_and_a_track_ending_far_away_does_not_block_it():
    A, N, FAR = [20, 40, 80, 150], [30, 40, 90, 150], [250, 40, 310, 150]
    fr = [(100.0 + 0.25 * i, [p(1, A), p(3, FAR)]) for i in range(6)]
    fr += [(101.5 + 0.25 * i, [p(4, N)]) for i in range(8)]       # id 3 ended on the same frame, far from P1
    sp, ch = run_relink(fr, [1])
    assert ch == [("relinked", "P1")] and sp.bound == {"P1": 4}


def test_an_appearance_mismatch_refuses_the_relink_and_no_embedding_keeps_it():
    A, N = [20, 40, 80, 150], [30, 40, 90, 150]
    fr = [(100.0 + 0.25 * i, [p(1, A)]) for i in range(6)] + [(101.5 + 0.25 * i, [p(4, N)]) for i in range(8)]
    clk = Clock(100.5)
    sp = F.SessionPeople(Tracks(clk, fr))
    sp.appearance = lambda label, tid: False
    sp.select_id(1)
    sp.sync()
    clk.t = 103.0
    assert sp.sync() == [] and sp.bound == {"P1": 1} and sp.relink_refused[-1]["why"] == "appearance"
    clk = Clock(100.5)
    sp = F.SessionPeople(Tracks(clk, fr))
    sp.appearance = lambda label, tid: None
    sp.select_id(1)
    sp.sync()
    clk.t = 103.0
    assert sp.sync() == [("relinked", "P1")] and sp.bound == {"P1": 4}


# ------------------------------------------------------------------ requirements 2-3 (F17-2b): group restart seeds
class GroupModel:
    """Stand-in group SAM: a seeds dict restarts; `lose` = people whose mask is empty (box None) on non-seed steps."""

    def __init__(self, lose=()):
        self.restarts, self.lose = [], set(lose)

    def open_group(self, size=None):
        return {"boxes": {}}

    def step_group(self, g, jpeg, seeds=None):
        if seeds:
            self.restarts.append((jpeg, dict(seeds)))
            g["boxes"] = {k: list(b) for k, b in seeds.items()}
            return {k: (list(b), 0.9) for k, b in g["boxes"].items()}
        return {k: ((None, 0.0) if k in self.lose else (list(b), 0.9)) for k, b in g["boxes"].items()}


def keeper_with_frames(model, n=16, held=H.OFF, clock=None):
    rings = C.SessionRings()
    rings.push("s", [(0.25 * k, bytes([k])) for k in range(n)])
    clock = clock or Clock(0.0)
    return C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25, clock=clock.now, held=held), rings


def test_mismatched_seed_times_put_no_box_on_a_frame_far_from_its_own_time():
    model, got = GroupModel(), []
    k, _ = keeper_with_frames(model)
    k.sink = got.append
    k.start("s", "P1", 0.0, [0, 0, 10, 10])
    k.start("s", "P2", 2.0, [100, 0, 110, 10])
    k.step_once()
    jpeg, seeds = model.restarts[0]
    frame_t = 0.25 * jpeg[0]
    seed_t = {"P1": 0.0, "P2": 2.0}
    assert frame_t == 2.0 and seeds == {"P2": [100.0, 0.0, 110.0, 10.0]}       # the restart runs at the newest seed time
    assert all(abs(seed_t[q] - frame_t) <= C.RING_TOL_S for q in seeds), f"seed off its frame t={frame_t}: {seeds}"
    assert k.stats()["dropped_seeds"] == 1
    # T339 sb1: P1 is left out of the restart but stays selected (pending), with no focus_error yet
    assert ("s", "P1") in k._p and k._p[("s", "P1")]["state"] is None
    assert not [e for e in got if e.get("op") == "focus_error"]


def test_a_person_left_out_of_a_restart_stays_selected_and_is_seeded_when_its_fresh_box_arrives():
    """Freshly selected P1 at t=0 with P2 at t=2: P1 waits outside the restart; its fresh box (a new start) seeds it."""
    model, got, clk = GroupModel(), [], Clock(0.0)
    k, _ = keeper_with_frames(model, clock=clk)
    k.sink = got.append
    k.start("s", "P1", 0.0, [0, 0, 10, 10])
    k.start("s", "P2", 2.0, [100, 0, 110, 10])
    k.step_once()
    assert len(model.restarts) == 1 and sorted(model.restarts[0][1]) == ["P2"]
    clk.t = 1.0
    k.step_once()                                         # P1 still waiting: no restart for it, P2 goes on
    assert len(model.restarts) == 1 and ("s", "P1") in k._p
    k.start("s", "P1", 2.25, [5, 0, 15, 10])              # the fresh box of P1
    k.step_once()
    jpeg, seeds = model.restarts[-1]
    frame_t = 0.25 * jpeg[0]
    assert frame_t == 2.25 and seeds["P1"] == [5.0, 0.0, 15.0, 10.0] and sorted(seeds) == ["P1", "P2"]
    assert abs(frame_t - 2.0) <= C.RING_TOL_S                       # P2 from its hist box of t=2.0
    assert any(e.get("op") == "focus_box" and e["person"] == "P1" for e in got)
    assert not [e for e in got if e.get("op") == "focus_error"] and k._p[("s", "P1")]["state"] is not None


def test_a_person_left_out_of_a_restart_gets_a_focus_error_only_after_the_seed_timeout():
    model, got, clk = GroupModel(), [], Clock(0.0)
    k, _ = keeper_with_frames(model, clock=clk)
    k.sink = got.append
    k.start("s", "P1", 0.0, [0, 0, 10, 10])
    k.start("s", "P2", 2.0, [100, 0, 110, 10])
    k.step_once()
    clk.t = C.SAM_SEED_WAIT_S - 0.1
    k.step_once()
    assert ("s", "P1") in k._p and not [e for e in got if e.get("op") == "focus_error"]
    clk.t = C.SAM_SEED_WAIT_S + 0.1
    k.step_once()
    assert ("s", "P1") not in k._p and ("s", "P2") in k._p
    assert {"op": "focus_error", "person": "P1", "error": "no box near the restart frame"} in got


def test_an_earlier_started_person_is_reseeded_from_the_hist_box_nearest_the_restart_frame():
    model = GroupModel()
    k, rings = keeper_with_frames(model, n=1)
    k.start("s", "P1", 0.0, [0, 0, 10, 10])
    for i in range(1, 7):
        k.step_once()                                     # P1 at 0.0 .. 1.25, one ring frame at a time
        rings.push("s", [(0.25 * i, bytes([i]))])
    assert [t for t, _ in k._p[("s", "P1")]["hist"]] == [0.25 * i for i in range(6)]
    k.start("s", "P2", 1.0, [100, 0, 110, 10])
    k.step_once()
    jpeg, seeds = model.restarts[-1]
    assert 0.25 * jpeg[0] == 1.0 and sorted(seeds) == ["P1", "P2"] and k.stats()["dropped_seeds"] == 0


def test_a_stale_lost_box_is_not_reseeded():
    """P1's mask is empty from t=0.25; at t=3.0 P2 is added: P1 is not re-seeded with its box of t=0.0."""
    model, got, clk = GroupModel(lose={"P1"}), [], Clock(0.0)
    k, _ = keeper_with_frames(model, clock=clk)
    k.sink = got.append
    k.start("s", "P1", 0.0, [0, 0, 10, 10])
    for _ in range(12):
        k.step_once()
    model.lose.clear()
    k.start("s", "P2", 3.0, [100, 0, 110, 10])
    k.step_once()
    jpeg, seeds = model.restarts[-1]
    frame_t = 0.25 * jpeg[0]
    assert frame_t == 3.0 and "P1" not in seeds and seeds == {"P2": [100.0, 0.0, 110.0, 10.0]}
    assert k.stats()["dropped_seeds"] == 1 and ("s", "P1") in k._p           # T339 sb1: P1 waits for a fresh seed
    k.step_once()
    assert len(model.restarts) == 2                       # the group holds P2 alone: no further restart for the waiting person
    assert all(e["person"] != "P1" for e in got if e.get("op") == "focus_box" and e["t"] > 0.0)
    clk.t = C.SAM_SEED_WAIT_S + 0.1
    k.step_once()
    assert ("s", "P1") not in k._p and {"op": "focus_error", "person": "P1", "error": "no box near the restart frame"} in got


class CudaGroupModel(GroupModel):
    """GroupModel whose steps raise a CUDA error while `fail` > 0 (one per call)."""

    fail = 0

    def step_group(self, g, jpeg, seeds=None):
        if self.fail > 0:
            self.fail -= 1
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return super().step_group(g, jpeg, seeds)


def test_a_cuda_reseed_after_a_two_second_back_off_keeps_tracking_the_person(monkeypatch):
    """C-43: 3 CUDA errors drop the session; after the back-off the restart frame lies seconds after the newest hist box. The
    person's mask was there on the last step, so its newest box still seeds the restart (no stale-seed drop)."""
    monkeypatch.setattr(C, "warn_limited", lambda *a, **kw: False)
    model, got, clk = CudaGroupModel(), [], Clock(0.0)
    rings = C.SessionRings()
    k = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25, clock=clk.now, held=H.OFF)
    k.sink = got.append
    k.start("s", "P1", 0.0, [0, 0, 10, 10])

    def tick(until):
        while clk.t < until - 1e-9:
            clk.t = round(clk.t + 0.25, 6)
            rings.push("s", [(clk.t, b"j")])
            k.step_once()

    rings.push("s", [(0.0, b"j")])
    k.step_once()
    tick(1.0)
    last_box_t = max(t for t, _ in k._p[("s", "P1")]["hist"])
    model.fail = 3
    tick(5.0)
    assert k.reseeds == 1 and model.fail == 0
    tick(6.0)
    assert len(model.restarts) == 2, model.restarts
    _jpeg, seeds = model.restarts[-1]
    frame_t = min(t for t, _ in k._p[("s", "P1")]["hist"] if t > last_box_t)      # the restart frame
    assert frame_t - last_box_t > 2.0 and seeds == {"P1": [0.0, 0.0, 10.0, 10.0]}
    assert ("s", "P1") in k._p and k._p[("s", "P1")]["state"] is not None and k.stats()["dropped_seeds"] == 0
    assert not [e for e in got if e.get("op") == "focus_error"]
    assert [e for e in got if e.get("op") == "focus_box" and e["t"] > last_box_t + 2.0]


# ------------------------------------------------------------------ requirement 4 (F17-3): resume() and the SAM seed
def resume_setup():
    A, B = [20, 40, 80, 150], [200, 40, 260, 150]
    fr = [(100.0 + 0.25 * i, [p(1, A)]) for i in range(5)]           # P1 at A until 101.0
    fr += [(101.25 + 0.25 * i, []) for i in range(16)]                # gone
    fr += [(105.25 + 0.25 * i, [p(5, B)]) for i in range(12)]         # someone at B (memory says: P1)
    clk = Clock(100.0)
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, fr), sam=sam, sam_t0=lambda: 100.0)
    sp.select_box(100.0, 18, 38, 82, 152)                             # dragged box: a user seed (box, t=100.0)
    clk.t = 106.0
    sp.sync()
    assert "P1" in sp.lost
    return clk, sam, sp, B


def test_resume_drops_the_user_seed_and_sam_history():
    _clk, _sam, sp, _B = resume_setup()
    assert "P1" in sp._seed_user
    sp.resume("P1", 5)
    assert "P1" not in sp._seed_user and "P1" not in sp._sam_hist and "P1" not in sp._sam_seen


def test_resume_restarts_sam_with_the_new_tracks_box_at_the_latest_tracker_frame():
    _clk, sam, sp, B = resume_setup()
    n = len(sam.starts)
    sp.resume("P1", 5)
    sp.sync()
    assert len(sam.starts) == n + 1
    person, t, box = sam.starts[-1]
    assert (person, t, box) == ("P1", 6.0, B), f"SAM restarted with {box} at loop time {t}"


# ------------------------------------------------------------------ requirement 5: not changed here
def test_c49_wait_stays_off_by_default():
    assert H.Held().c49_sep_wait_s == 0.0 and H.from_env({}).c49_sep_wait_s == 0.0
