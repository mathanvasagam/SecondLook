"""Multi-camera, step 9 (docs/MULTICAM_DESIGN.md): the phase stagger of the camera loops, the tracker rate cap of the other cameras, and
the primary-only parts (captions, periodic person checks, face memory) on fakes (CPU)."""
from types import SimpleNamespace

import pytest

from secondlook.watch import build as B
from secondlook.watch import tick as TK
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchLoop
from secondlook.watch.plan import WatchItem


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1e-6)


class Buf(FrameBuffer):
    """A frame buffer whose first frame came at the loop start."""

    def __init__(self, t0):
        super().__init__()
        self.first_t = t0

    def pick(self, times):
        return [b"f"] * len(times)

    def latest(self):
        return b"f"

    def last_time(self):
        return self.first_t + 100.0


class Backend:
    def plan(self, text, current):
        raise AssertionError("no plan")

    def score_yes(self, frames, q):
        return 0.7, 0.3

    def score_yes_batch(self, frames, qs):
        return [(0.7, 0.3) for _ in qs]


def loop_with(phase_s: float, schedule=None) -> WatchLoop:
    clk = FakeClock()
    lp = WatchLoop(Backend(), clk, Buf(clk.t), lambda e: None, WatchCfg())
    lp.items = [WatchItem(label="door", question="Is someone opening a door?")]
    lp.phase_s = phase_s
    if schedule is not None:
        lp.schedule = schedule
    return lp


def test_one_camera_has_no_phase_and_its_grid_is_unchanged():
    lp = loop_with(0.0)
    assert WatchLoop(Backend(), FakeClock(), Buf(100.0), lambda e: None, WatchCfg()).phase_s == 0.0
    lp.run(until_s=6.5)
    assert [round(w["end"], 1) for w in lp.windows][:2] == [4.0, 6.0]


def test_a_phase_moves_the_whole_grid():
    lp = loop_with(1.0)
    lp.run(until_s=9.5)
    assert [round(w["end"], 1) for w in lp.windows][:3] == [5.0, 7.0, 9.0]


def test_stagger_offsets_are_k_step_over_n():
    def fake(step, sched=None):
        return SimpleNamespace(loop=SimpleNamespace(cfg=SimpleNamespace(step_s=step), schedule=sched, phase_s=0.0))
    assert B.stagger_cameras([fake(2.0)]) == [0.0]
    assert B.stagger_cameras([fake(2.0), fake(2.0)]) == [0.0, 1.0]
    ws = [fake(2.0) for _ in range(4)]
    assert B.stagger_cameras(ws) == [0.0, 0.5, 1.0, 1.5] and [w.loop.phase_s for w in ws] == [0.0, 0.5, 1.0, 1.5]
    sc = TK.Schedule(step_s=1.2)
    assert B.stagger_cameras([fake(2.0, sc), fake(2.0, sc), fake(2.0, sc)]) == [0.0, 0.4, 0.8]      # the schedule's step wins


def test_the_other_cameras_track_at_most_8_per_second():
    a = SimpleNamespace(confirm_keep_warm=True, wait_warm=False, focus_sam="on", person_check="periodic", events="e.jsonl",
                        focus_trace=None, person_given={}, track_rate=16.0)
    assert B.secondary_opts(a).track_rate == B.SECONDARY_TRACK_HZ == 8.0 and a.track_rate == 16.0
    a.track_rate = None      # TrackRunner's default rate (4/s) stays under the cap
    assert B.secondary_opts(a).track_rate == 4.0
    a.track_rate = 6.0
    assert B.secondary_opts(a).track_rate == 6.0


@pytest.mark.parametrize("name", ["start_captions", "start_memory_v2"])
def test_captions_and_memory_v2_run_on_the_primary_camera_only(name, monkeypatch):
    """The Modal class passes `start_service`'s first return (camera 0, whose `others` are the other cameras' systems): the timers read
    that camera's loop and buffer only."""
    import dataclasses

    import modal_live as ML
    from secondlook.watch import memory as M
    used = []
    monkeypatch.setattr(ML, "caption_people", lambda loop, buffer, labels: used.append((loop, buffer)) or (list))
    monkeypatch.setattr(ML, "make_captioner", lambda loop, gate: used.append((loop, None)) or (lambda *a, **k: None))
    monkeypatch.setattr(ML, "scene_frame", lambda loop, buffer, labels: used.append((loop, buffer)) or (lambda: None))
    monkeypatch.setattr(ML, "make_describer", lambda loop, gate, *a: used.append((loop, None)) or (lambda *a, **k: None))
    monkeypatch.setattr(M.CaptionTimer, "start", lambda self: None)
    monkeypatch.setattr(M.SceneTimer, "start", lambda self: None)

    def cam():
        return SimpleNamespace(loop=SimpleNamespace(due_in=lambda: 99.0), buffer=FrameBuffer(), inproc=SimpleNamespace(gate=object()))
    primary, other = cam(), cam()
    primary.others, primary.cameras = [other], [primary, other]
    cfg = dataclasses.replace(ML.CFG, caption_s=30.0, scene_caption_s=30.0, memory_v2=True)
    history = SimpleNamespace(memory=SimpleNamespace(), session_id="s", keep_days=None)
    got = getattr(ML, name)(cfg, primary, history, None, say=lambda *a, **k: None)
    assert got is not None and used
    assert all(lp is primary.loop and (buf is None or buf is primary.buffer) for lp, buf in used)


def test_two_cameras_with_different_first_frames_sit_on_one_staggered_grid():
    """Step 9: the stagger counts from one shared epoch, not from each loop's own first frame: camera 0's windows end on epoch + k * 2,
    camera 1's on epoch + 1 + k * 2, though camera 1's first frame came 0.7 s after camera 0's and neither on the grid."""
    loops = []
    for first in (100.3, 101.0):
        clk = FakeClock()
        lp = WatchLoop(Backend(), clk, Buf(first), lambda e: None, WatchCfg())
        lp.items = [WatchItem(label="door", question="Is someone opening a door?")]
        loops.append(lp)
    assert B.stagger_cameras([SimpleNamespace(loop=lp) for lp in loops], epoch=100.0) == [0.0, 1.0]
    for lp in loops:
        lp.run(until_s=12.5)
    ends = [[round(lp.t0 + w["end"] - 100.0, 3) for w in lp.windows] for lp in loops]
    assert ends[0][:3] == [6.0, 8.0, 10.0] and ends[1][:3] == [7.0, 9.0, 11.0]
    assert all(e >= f - 100.0 + 4.0 for lp, es, f in zip(loops, ends, (100.3, 101.0), strict=True) for e in es)


def test_one_camera_gets_no_epoch():
    lp = loop_with(0.0)
    assert B.stagger_cameras([SimpleNamespace(loop=lp)]) == [0.0] and lp.phase_epoch is None
