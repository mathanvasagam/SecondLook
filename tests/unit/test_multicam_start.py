"""Multi-camera, step 5 (docs/MULTICAM_DESIGN.md): `start_service` builds N camera systems with LV_MULTI_CAM = N > 1 (fakes, CPU)."""
import pytest
from test_modal_live import _fake_service, _FakeVllm, _inproc_opts

import modal_live as L
from secondlook.watch import confirm as C


class Hist:
    """The history store's calls `_start_service` makes: attach (primary) and one camera_session per other camera."""

    def __init__(self, order):
        self.order, self.attached, self.sessions = order, [], []

    def attach(self, hub, buffer, loop):
        self.attached.append(loop)

    def camera_session(self, key, name):
        hist = self

        class S:
            def attach(self, hub, buffer, loop):
                hist.sessions.append((key, name, loop))
        return S()

    def close(self):
        self.order.append("history closed")


def _start(monkeypatch, n, order, stacks, track_rate=None):
    v = _FakeVllm()
    _fake_service(monkeypatch, order, v)
    if track_rate is not None:      # the primary's tracker rate (the fakes build no tracker: the options carry the rate)
        def opts(cfg, say=print):
            a = _inproc_opts()
            a.track_rate = track_rate
            return a
        monkeypatch.setattr(L, "live_opts", opts)
    hist = Hist(order)
    monkeypatch.setattr(L, "make_history", lambda root, commit: hist)

    def load_stack(gate, reload, commit, say, cameras=1):
        stacks.append(cameras)
        return L.FakeStack(gate, max_sessions=C.session_limit(cameras) if cameras > 1 else None)
    env = {"LV_MULTI_CAM": str(n)} if n > 1 else {}
    w, h = L.start_service(L.config_from_env(env), {}, say=lambda *a, **k: None, load_stack=load_stack, load_stt=lambda *a: None,
                           load_tts=lambda *a, **k: None, parallel=False, warm=lambda *a, **k: {}, vllm_mod=v)
    return w, h


def test_one_camera_builds_one_system_and_loads_the_stack_as_before(monkeypatch):
    order, stacks = [], []
    w, h = _start(monkeypatch, 1, order, stacks)
    try:
        assert stacks == [1] and not hasattr(w, "others") and not hasattr(w, "cameras") and h.sessions == []
        assert [n for n, *_ in L.memory_plan(L.config_from_env({}))["rows"] if n == "YOLOE"] == ["YOLOE"]
    finally:
        L.shutdown(w, None)
    assert w.loop.stop_flag.is_set()


def test_three_cameras_share_the_engines_and_have_their_own_systems(monkeypatch):
    order, stacks = [], []
    w, h = _start(monkeypatch, 3, order, stacks, track_rate=16.0)
    try:
        assert stacks == [3] and len(w.others) == 2 and w.cameras == [w, *w.others]
        keys = [(o.cam_key, o.primary) for o in w.cameras]
        assert keys == [("", True), ("cam1", False), ("cam2", False)]
        assert len({id(o.confirm) for o in w.cameras}) == 3 and len({id(o.buffer) for o in w.cameras}) == 3
        assert len({id(o.loop.be) for o in w.cameras}) == 1      # one proposer backend (gated) for every camera
        assert isinstance(w.confirm.backend, C.InprocConfirmer) and w.confirm.backend.attach_focus
        assert all(isinstance(o.confirm.backend, C.InprocConfirmer) and not o.confirm.backend.attach_focus for o in w.others)
        assert len({o.confirm.backend.session for o in w.cameras}) == 3      # a confirm session per camera on the one stack
        assert [s[:2] for s in h.sessions] == [("cam1", "Camera 2"), ("cam2", "Camera 3")] and h.attached == [w.loop]
        assert all(o.run_thread is not None and o.run_thread.is_alive() for o in w.cameras)
        ph = [o.loop.phase_s for o in w.cameras]      # step 9: camera k's grid at k * step / 3
        assert ph[0] == 0.0 and 0.0 < ph[1] < ph[2] and ph[2] == pytest.approx(2 * ph[1], abs=0.002)
        assert w.opts.track_rate == 16.0 and [o.opts.track_rate for o in w.others] == [8.0, 8.0]      # step 9: the others' cap
    finally:
        done = L.shutdown(w, h)
        L.close_inproc(w, say=lambda *a, **k: None)
    assert "loop" in done and all(o.loop.stop_flag.is_set() for o in w.cameras)


def test_the_memory_plan_scales_only_the_tracker_row_with_several_cameras():
    one, four = L.memory_plan(L.config_from_env({})), L.memory_plan(L.config_from_env({"LV_MULTI_CAM": "4"}))
    r1, r4 = {n: g for n, g, _ in one["rows"]}, {n: g for n, g, _ in four["rows"]}
    assert r4["YOLOE"] == 4 * r1["YOLOE"] and {k: v for k, v in r4.items() if k != "YOLOE"} == {k: v for k, v in r1.items() if k != "YOLOE"}
    assert round(four["total_gib"] - one["total_gib"], 3) == round(3 * r1["YOLOE"], 3)
    assert L.main_plan_gib(L.config_from_env({"LV_MULTI_CAM": "2"})) == round(L.main_plan_gib(L.config_from_env({})) + r1["YOLOE"], 2)


def test_the_other_cameras_stop_together_then_the_primary():
    import threading
    import time
    order, lock = [], threading.Lock()

    class Sys:
        def __init__(self, key, delay):
            self.cam_key, self.delay, self.loop = key, delay, None

        def stop(self, timeout):
            time.sleep(self.delay)
            with lock:
                order.append(self.cam_key)
    primary = Sys("", 0.0)
    primary.others = [Sys(f"cam{k}", 0.4) for k in (1, 2, 3)]
    t0 = time.monotonic()
    L.stop_cameras(primary, say=lambda *a, **k: None)
    assert time.monotonic() - t0 < 1.0      # three 0.4 s stops in parallel, not 1.2 s in a row
    assert order[-1] == "" and sorted(order[:-1]) == ["cam1", "cam2", "cam3"]
