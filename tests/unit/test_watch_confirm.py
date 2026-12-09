"""T67: the direction confirmer behind the watch loop, with StubConfirmer (no Modal, no GPU)."""
# ruff: noqa: RUF059
import json
import threading
import time

import pytest
from test_watch import FakeClock, Stub, WatchCfg, js

from secondlook.watch import confirm as C
from secondlook.watch import held as H
from secondlook.watch.loop import WatchLoop
from secondlook.watch.plan import WatchItem

OPEN = ("door opening", "Is someone opening a door?")
CLOSE = ("door closing", "Is someone closing a door?")
DRINK = ("drinking", "Is someone drinking?")
Q_OPEN = C.yes_no_question("Opening a door")
Q_CLOSE = C.yes_no_question("Closing a door")


class DistinctBuf:
    """A buffer whose frames are distinct objects, one per quarter second from 0 s."""

    def __init__(self, t0):
        self.t0 = t0
        self.frames = [bytes([i % 251, i // 251]) for i in range(400)]

    def pick(self, times):
        return [self.frames[max(0, min(399, round((t - self.t0) * 4)))] for t in times]

    def latest(self):
        return b"f"


def build(backend, watch=(OPEN, CLOSE), yes=lambda q, k: 0.9, with_confirm=True):
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", list(watch))}, yes=yes)
    ev = []
    svc = C.ConfirmService(backend) if with_confirm else None
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(), confirm=svc)
    loop.submit("w")
    return clock, st, ev, loop, svc


def run_and_drain(loop, until=6.5):
    loop.run(until_s=until)
    loop.finish_confirms(5.0)


def kinds(ev, t):
    return [e["label"] for e in ev if e["type"] == t]


def test_matching_names_the_pairs():
    pairs = C.load_pairs()
    assert C.match_item(*OPEN, pairs) == C.match_item("door open", "Is the door being opened?", pairs) == (0, "f")
    assert C.match_item(*OPEN, pairs)[1] == "f" and C.match_item(*CLOSE, pairs)[1] == "b"
    assert C.match_item(*DRINK, pairs) is None
    assert C.match_item("closet opening", "Is someone opening the closet?", pairs)[0] != C.match_item(*OPEN, pairs)[0]
    assert C.match_item("door", "Is someone opening or closing a door?", pairs) is None      # both sides: not matched
    items = [WatchItem(*OPEN), WatchItem(*CLOSE), WatchItem(*DRINK)]
    assert C.find_opposite("door opening", items, pairs).y_label == "door closing"
    assert C.find_opposite("drinking", items, pairs) is None
    assert C.find_opposite("door opening", items[:1], pairs) is None


def test_matching_posture_pair_both_directions():
    pairs = C.load_pairs()
    stand = ("standing up", "Is someone standing up?")
    sit = ("sitting down", "Is someone sitting down?")
    assert C.match_item(*stand, pairs) == (14, "f")
    assert C.match_item(*sit, pairs) == (14, "b")
    assert C.match_item("someone standing up", "Is someone standing up?", pairs) == (14, "f")
    assert C.match_item("someone sitting down", "Is someone sitting down?", pairs) == (14, "b")
    items = [WatchItem(*stand), WatchItem(*sit)]
    assert C.find_opposite("standing up", items, pairs).y_label == "sitting down"
    assert C.find_opposite("sitting down", items, pairs).y_label == "standing up"


def test_off_is_identical():
    stub = C.StubConfirmer()
    a = build(stub, with_confirm=False)
    run_and_drain(a[3])
    b = build(stub, with_confirm=False)
    b[3].confirm = None
    run_and_drain(b[3])
    assert a[2] == b[2] and kinds(a[2], "alert") == ["door opening", "door closing"]
    assert not stub.calls and all("confirm" not in e for e in a[2])
    assert "confirm" not in a[3].state()


def test_confirmed_alert_carries_scores():
    stub = C.StubConfirmer({Q_OPEN: 0.93, Q_CLOSE: 0.1})
    clock, st, ev, loop, svc = build(stub, watch=(OPEN, CLOSE))
    run_and_drain(loop)
    assert kinds(ev, "alert") == ["door opening"]               # closing is vetoed: 0.1 < 0.8
    assert kinds(ev, "vetoed") == ["door closing"]
    a = next(e for e in ev if e["type"] == "alert")
    assert a["confirm"]["p_x"] == 0.93 and a["confirm"]["p_y"] == 0.1 and "sec" in a["confirm"] and a["confirm"]["delay_s"] >= 0
    v = next(e for e in ev if e["type"] == "vetoed")
    assert v["p_x"] == 0.1 and v["p_y"] == 0.93 and v["opposite"] == "door opening"
    assert len(stub.calls) == 1 and stub.calls[0]["questions"] == [Q_OPEN, Q_CLOSE]       # one call for the pair
    assert loop.confirm_stats["confirmed"] == 1 and loop.confirm_stats["vetoed"] == 1


def test_vetoed_when_not_sure_or_not_higher():
    for ans in ({Q_OPEN: 0.5, Q_CLOSE: 0.1}, {Q_OPEN: 0.9, Q_CLOSE: 0.95}):
        stub = C.StubConfirmer({**ans})
        clock, st, ev, loop, svc = build(stub, watch=(OPEN, CLOSE), yes=lambda q, k: 0.9 if "opening" in q else 0.1)
        run_and_drain(loop)
        assert kinds(ev, "alert") == [] and kinds(ev, "vetoed") == ["door opening"]


def test_items_without_opposite_are_untouched():
    stub = C.StubConfirmer()
    clock, st, ev, loop, svc = build(stub, watch=(OPEN, DRINK), yes=lambda q, k: 0.9)
    run_and_drain(loop)
    assert kinds(ev, "alert") == ["door opening", "drinking"] or kinds(ev, "alert") == ["drinking"]
    assert "confirm" not in next(e for e in ev if e.get("label") == "drinking")
    assert not stub.calls and kinds(ev, "vetoed") == []
    # and exactly the events the loop gives without a confirmer
    c2 = build(stub, watch=(OPEN, DRINK), yes=lambda q, k: 0.9, with_confirm=False)
    run_and_drain(c2[3])
    assert ev == c2[2]


def test_newer_pending_replaces_older_and_loop_does_not_block():
    gate = threading.Event()
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.0}, gate=gate)
    clock, st, ev, loop, svc = build(stub, watch=(OPEN, CLOSE), yes=lambda q, k: 0.9 if (k in (1, 2, 5, 6) and "opening" in q) else 0.1)
    t0 = time.monotonic()
    loop.run(until_s=15.5)                       # the first confirm stays blocked in the backend the whole time
    assert time.monotonic() - t0 < 5.0 and len(loop.windows) >= 6
    assert kinds(ev, "alert") == [] and len(loop.pending) == 2            # superseded stays pending until newer answers
    assert loop.confirm_stats["superseded"] >= 1 and kinds(ev, "confirm_superseded")
    gate.set()
    loop.finish_confirms(5.0)
    assert not loop.pending
    assert kinds(ev, "alert") == ["door opening"]                         # only the newest answer is used
    assert svc.outstanding() == 0


def test_cloud_error_lets_the_alert_through():
    stub = C.StubConfirmer(fail=RuntimeError("no network"))
    clock, st, ev, loop, svc = build(stub, watch=(OPEN, CLOSE), yes=lambda q, k: 0.9 if "opening" in q else 0.1)
    run_and_drain(loop)
    a = [e for e in ev if e["type"] == "alert"]
    assert a and all("no network" in e["confirm"]["error"] for e in a) and loop.confirm_stats["errors"] >= 1


def test_pick_frames_is_up_to_32_evenly_spaced():
    buf = DistinctBuf(100.0)
    jpegs, times = C.pick_frames(buf, 100.0, 10.0)
    assert len(jpegs) == 17 and times[0] == 0.0 and abs(times[-1] - 4.0) < 1e-9     # the buffer holds 4 frames per second
    assert len(set(jpegs)) == len(jpegs)


# ---------------------------------------------------------------- warm, drain, fail mode, counters
def test_warm_up_raises_then_releases_min_containers():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub)
    svc.warm_up()
    t_end = time.monotonic() + 5
    while svc.warm_sec is None and time.monotonic() < t_end:
        time.sleep(0.02)
    assert stub.min_calls == [1] and svc.warm_sec is not None and svc.warm_error is None
    assert len(stub.calls) == 1 and stub.calls[0]["n_frames"] == 32 and svc.calls == 0   # not a real confirm
    assert svc.rtts == [] and svc.outstanding() == 0
    svc.release()
    svc.release()                                                  # idempotent
    assert stub.min_calls == [1, 0]
    svc.stop()


def test_release_without_warm_up_does_nothing():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub)
    svc.release()
    assert stub.min_calls == []
    svc.stop()


def test_warm_up_survives_a_failing_autoscaler():
    class Bad(C.StubConfirmer):
        def set_min_containers(self, n):
            raise RuntimeError("old client")
    svc = C.ConfirmService(Bad())
    svc.warm_up()
    assert "old client" in svc.warm_error
    svc.release()                                                  # never raised: nothing to undo
    svc.stop()


def test_drain_waits_then_emits_and_abandons_the_rest():
    gate = threading.Event()
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.0}, gate=gate)
    clock, st, ev, loop, svc = build(stub)
    loop.run(until_s=6.5)
    assert len(loop.pending) == 1 and kinds(ev, "alert") == []
    threading.Timer(0.3, gate.set).start()
    loop.finish_confirms(5.0)                                      # answer comes during the drain
    assert kinds(ev, "alert") == ["door opening"] and loop.confirm_stats["abandoned"] == 0
    # nothing answers within the drain: abandoned, counted, alert fails open
    stub2 = C.StubConfirmer(gate=threading.Event())
    clock, st, ev, loop, svc = build(stub2)
    loop.run(until_s=6.5)
    loop.finish_confirms(0.3)
    assert not loop.pending and loop.confirm_stats["abandoned"] == 2 and loop.confirm_stats["errors"] == 0
    assert all("abandoned" in e["confirm"]["error"] for e in ev if e["type"] == "alert")
    stub2.gate.set()


def test_on_error_hold_emits_no_alert_and_counts():
    stub = C.StubConfirmer(fail=RuntimeError("no network"))
    clock, st, ev, loop, svc = build(stub, yes=lambda q, k: 0.9 if "opening" in q else 0.1)
    loop.on_error = "hold"
    run_and_drain(loop)
    assert kinds(ev, "alert") == [] and kinds(ev, "confirm_error_held") == ["door opening"]
    assert loop.confirm_stats["errors"] == 1
    try:
        WatchLoop(st, clock, DistinctBuf(0.0), ev.append, WatchCfg(), on_error="maybe")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_round_trip_seconds_are_recorded():
    stub = C.StubConfirmer({Q_OPEN: 0.93, Q_CLOSE: 0.1}, delay_s=0.05)
    clock, st, ev, loop, svc = build(stub)
    run_and_drain(loop)
    assert len(svc.rtts) == 1 and svc.rtts[0] >= 0.05


# ---------------------------------------------------------------- T68: lease, heartbeat, smaller uploads, timings
class Clk:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _load_script(monkeypatch, **env):
    import importlib.util
    import pathlib
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    for k in ("LV_CONFIRM_APP", "LV_ROUTING_REGION", "LV_COMPUTE_REGION"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_vjlm_confirm.py"
    spec = importlib.util.spec_from_file_location("modal_vjlm_confirm_t69", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lease_guard_lowers_the_configured_app(monkeypatch):
    m = _load_script(monkeypatch, LV_CONFIRM_APP="lv-vjlm-confirm-mumbai", LV_ROUTING_REGION="ap-south")
    assert m.APP == "lv-vjlm-confirm-mumbai" and m.ROUTING_REGION == "ap-south" and "ap-south" in m.ROUTING_REGIONS
    seen = []

    class Obj:
        def update_autoscaler(self, **kw):
            seen.append(kw)

    m.lower_floor_for(m.APP, lambda app, cls: (lambda: (seen.append((app, cls)), Obj())[1]))()
    assert seen == [("lv-vjlm-confirm-mumbai", "Confirmer"), {"min_containers": 0}]


def test_defaults_are_the_virginia_copy_and_bad_region_is_refused(monkeypatch):
    import pytest
    m = _load_script(monkeypatch)
    assert m.APP == "lv-vjlm-confirm" and m.ROUTING_REGION is None
    if m.modal is not None:
        with pytest.raises(ValueError):
            _load_script(monkeypatch, LV_ROUTING_REGION="mars")


def test_server_region_comes_from_the_container_env(monkeypatch):
    m = _load_script(monkeypatch)

    class Lease:
        def renew(self, s=None):
            pass

    class VP:
        class VjlmScorer:
            encode_s, first_s, later_s, nonfinite_scores = [], [], [], 0

            def __init__(self, *a, **k):
                pass

            def yes_no(self, *a):
                return (0.5,)

        @staticmethod
        def sync(_):
            pass

    monkeypatch.setattr(m, "write_mp4", lambda *a: (1, 1))
    monkeypatch.setenv("MODAL_REGION", "ap-south-1")
    out = m.confirm_clip(VP, object(), Lease(), threading.Lock(), [b"x"], [0.0], ["q"])
    assert out["server_region"] == "ap-south-1"
    monkeypatch.delenv("MODAL_REGION")
    assert m.confirm_clip(VP, object(), Lease(), threading.Lock(), [b"x"], [0.0], ["q"])["server_region"] is None


def test_compute_region_is_optional_and_reported(monkeypatch):
    m = _load_script(monkeypatch)
    assert m.COMPUTE_REGION is None
    m = _load_script(monkeypatch, LV_COMPUTE_REGION="ap")
    assert m.COMPUTE_REGION == "ap"

    class Lease:
        def renew(self, s=None):
            pass

    class VP:
        class VjlmScorer:
            encode_s, first_s, later_s, nonfinite_scores = [], [], [], 0

            def __init__(self, *a, **k):
                pass

            def yes_no(self, *a):
                return (0.5,)

        @staticmethod
        def sync(_):
            pass

    monkeypatch.setattr(m, "write_mp4", lambda *a: (1, 1))
    monkeypatch.setenv("LV_COMPUTE_REGION", "ap")
    assert m.confirm_clip(VP, object(), Lease(), threading.Lock(), [b"x"], [0.0], ["q"])[
        "compute_region_requested"] == "ap"
    monkeypatch.delenv("LV_COMPUTE_REGION")
    assert m.confirm_clip(VP, object(), Lease(), threading.Lock(), [b"x"], [0.0], ["q"])[
        "compute_region_requested"] is None


def test_ping_after_warm_up_and_heartbeat_timings():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub, ping_n=3)
    svc.warm_up()
    t_end = time.monotonic() + 5
    while len(svc.ping_secs) < 3 and time.monotonic() < t_end:
        time.sleep(0.02)
    assert len(svc.ping_secs) == 3 and stub.beats >= 3 and len(stub.calls) == 1
    s = svc.ping_summary()
    assert s["min"] <= s["median"] <= s["max"]
    svc.hb.stop()
    svc.hb = C.Heartbeat(stub.heartbeat, period_s=0.02)
    svc.hb.start()
    t_end = time.monotonic() + 5
    while len(svc.hb.secs) < 2 and time.monotonic() < t_end:
        time.sleep(0.02)
    hs = svc.heartbeat_summary()
    assert hs is not None and hs["median"] <= hs["max"]
    svc.release()
    svc.stop()
    off = C.ConfirmService(C.StubConfirmer())
    assert off.ping_summary() is None and off.heartbeat_summary() is None
    off.stop()


def test_lease_expiry_lowers_the_floor_exactly_once():
    clk, lowered = Clk(), []
    g = C.LeaseGuard(lambda: lowered.append(1), lease_s=300, clock=clk)
    clk.t = 299
    assert not g.check() and lowered == []
    clk.t = 301
    assert g.check() and not g.check()
    clk.t = 900
    assert not g.check() and lowered == [1]
    g.renew("s1")                                          # a late client re-arms it
    clk.t = 1300
    assert g.check() and lowered == [1, 1]


def test_renewals_keep_the_floor_and_a_failed_lowering_is_retried():
    clk, lowered = Clk(), []
    g = C.LeaseGuard(lambda: lowered.append(1), lease_s=300, clock=clk)
    for t in range(0, 3000, 60):
        clk.t = t
        g.renew("s")
        assert not g.check()
    assert lowered == [] and g.session == "s"
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("net")
    g2 = C.LeaseGuard(flaky, lease_s=10, clock=clk)
    clk.t += 11
    assert not g2.check() and "net" in g2.error
    assert g2.check() and calls == [1, 1] and g2.lowered == 1


def test_lease_thread_runs_and_stops():
    done = threading.Event()
    g = C.LeaseGuard(done.set, lease_s=0.05, check_s=0.02)
    g.start()
    assert done.wait(3)
    g.stop()
    assert not g.thread.is_alive()


def test_heartbeat_thread_starts_and_stops_with_the_session():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub)
    svc.warm_up()
    svc.hb.stop()
    svc.hb = C.Heartbeat(stub.heartbeat, period_s=0.02)    # fast beats for the test
    svc.hb.start()
    t_end = time.monotonic() + 5
    while stub.beats < 3 and time.monotonic() < t_end:
        time.sleep(0.02)
    assert stub.beats >= 3 and svc.hb.thread.is_alive()
    th = svc.hb.thread
    svc.release()
    assert not th.is_alive()
    n = stub.beats
    time.sleep(0.1)
    assert stub.beats == n
    svc.stop()


def _jpeg(h, w, seed=0):
    import cv2
    import numpy as np
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(x + seed) % 256, (y * 2) % 256, ((x + y) // 2) % 256], axis=2).astype(np.uint8)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def test_resize_keeps_aspect_and_never_enlarges():
    import cv2
    import numpy as np

    def shape(b):
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    assert shape(C.resize_jpeg(_jpeg(480, 640))) == (384, 512)
    assert shape(C.resize_jpeg(_jpeg(640, 480))) == (512, 384)
    assert shape(C.resize_jpeg(_jpeg(300, 400))) == (300, 400)
    assert len(C.resize_jpeg(_jpeg(480, 640))) < len(_jpeg(480, 640))


def test_resize_leaves_the_timestamps_alone_and_payload_assert_fires():
    times = [i * 0.125 for i in range(32)]
    small = [C.resize_jpeg(_jpeg(480, 640, i)) for i in range(32)]
    n = C.check_payload(small, times, ["q"], "sess")
    assert n == C.payload_bytes(small, times, ["q"], "sess") and n < C.MAX_PAYLOAD
    try:
        C.check_payload([bytes([i]) * 100_000 for i in range(32)], times, ["q"])    # distinct: pickle shares repeats
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "not under" in str(e)


def test_timing_summary_and_service_rows():
    stub = C.StubConfirmer({Q_OPEN: 0.93, Q_CLOSE: 0.1}, delay_s=0.01)
    clock, st, ev, loop, svc = build(stub)
    run_and_drain(loop)
    assert len(svc.rows) == 1
    s = svc.timings()
    assert s["mp4_sec"] == {"median": 0.0, "max": 0.0} and s["payload_bytes"] is None
    t = C.timing_summary([{"client_sec": 4.0, "payload_bytes": 100}, {"client_sec": 6.0, "payload_bytes": 300},
                          {"client_sec": 5.0}])
    assert t["client_sec"] == {"median": 5.0, "max": 6.0} and t["payload_bytes"] == {"median": 200.0, "max": 300.0}


def test_server_confirms_never_overlap_but_heartbeats_do_not_wait(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm as M
    monkeypatch.setattr(M, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    monkeypatch.setattr(M, "direct_frames", lambda jpegs, times, size=M.IMAGE_SIZE: ("vid", [0.0, 4.0], list(range(len(jpegs)))))
    state = {"in": 0, "overlap": False}
    guard = threading.Lock()

    class StubScorer:
        encode_s, first_s, later_s, nonfinite_scores = [0.0], [0.0], [0.0], 0

        def __init__(self, model, sync=None):
            pass

        def yes_no(self, path, t0, t1, q):
            with guard:
                state["in"] += 1
                state["overlap"] |= state["in"] > 1
            time.sleep(0.05)
            with guard:
                state["in"] -= 1
            return (0.5,)

    class StubVp:
        VjlmScorer = StubScorer
        sync = staticmethod(lambda d: None)

    class Lease:
        renewals = 0

        def renew(self, s=None):
            self.renewals += 1

    lease, lock, out = Lease(), threading.Lock(), []

    def go():
        out.append(M.confirm_clip(StubVp, object(), lease, lock, [b"x"] * 4, [0, 1, 2, 3], ["q1", "q2"], "s"))

    ts = [threading.Thread(target=go) for _ in range(3)]
    for t in ts:
        t.start()
    time.sleep(0.02)
    t0 = time.perf_counter()
    lease.renew("s")                         # the heartbeat path takes no lock
    assert time.perf_counter() - t0 < 0.04
    for t in ts:
        t.join()
    assert len(out) == 3 and not state["overlap"] and out[0]["p_yes"] == [0.5, 0.5]


# ---------------------------------------------------------------------------------------------- T71
def _script_module():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import modal_vjlm_confirm as M
    return M


def test_echo_is_timed_after_warm_up_and_summarised():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub, echo_n=3, echo_bytes=1000)
    svc.warm_up()
    t_end = time.monotonic() + 5
    while len(svc.echo_secs) < 3 and time.monotonic() < t_end:
        time.sleep(0.02)
    assert stub.echoes == [1000, 1000, 1000] and len(stub.calls) == 1
    s = svc.echo_summary()
    assert s["min"] <= s["median"] <= s["max"]
    svc.release()
    svc.stop()
    off = C.ConfirmService(C.StubConfirmer())
    assert off.echo_summary() is None and off.echo_n == 0
    off.stop()


def test_timing_summary_has_decode_sec():
    t = C.timing_summary([{"decode_sec": 0.1}, {"decode_sec": 0.3}, {"mp4_sec": None}])
    assert t["decode_sec"] == {"median": 0.2, "max": 0.3} and t["mp4_sec"] is None


def test_select_indices_and_times_match_the_loader_rule(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()
    idx, ft = M.select_indices(16, 4.0)             # 16 frames at 4 fps, 32 slots: every frame twice
    assert list(idx) == [min(15, round((i + 0.5) * 16 / 32)) for i in range(32)]
    assert abs(float(ft[-1]) - idx[-1] / 4.0) < 1e-6 and len(ft) == 32


def _jpegs(n, h, w):
    import cv2
    import numpy as np
    rng = np.random.default_rng(1)
    return [cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))[1].tobytes() for _ in range(n)]


def test_direct_frames_shape_crop_and_normalisation(monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()
    js = _jpegs(12, 400, 500)                        # short side 400 -> resized to 384, then centre crop
    video, ft, idx = M.direct_frames(js, [i * 0.25 for i in range(12)])
    assert tuple(video.shape) == (3, 32, 384, 384) and tuple(ft.shape) == (32,)
    # T321: the 12 frames 0.25 s apart last 12 intervals (3.0 s, as the official load_video); each slot centre of [0, 3.0] s takes the
    # nearest frame, and the model gets that frame's own time
    assert idx == [min(11, round((i + 0.5) * 3.0 / 32 / 0.25)) for i in range(32)]
    assert all(abs(float(ft[i]) - idx[i] * 0.25) < 1e-6 for i in range(32))
    exact = _jpegs(2, 384, 384)                      # no resize when the short side is already 384
    v2, _, i2 = M.direct_frames(exact, [0.0, 1.0])
    raw = cv2.cvtColor(cv2.imdecode(np.frombuffer(exact[i2[0]], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mean, std = np.array(M.IMAGENET_MEAN), np.array(M.IMAGENET_STD)
    want = ((raw / 255.0 - mean) / std).transpose(2, 0, 1)
    assert np.abs(v2[:, 0].numpy() - want).max() < 1e-5


def test_preprocess_matches_the_models_processor_when_cached(monkeypatch):
    import importlib.util

    import pytest
    import torch
    from huggingface_hub import try_to_load_from_cache
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    f = try_to_load_from_cache("kkt94/Llama-V-JEPA-LM-Qwen3-1.7B", "processing_jepa_llm.py",
                               revision="46acea21e14fa86b67d2b5787db1d77fea01699a")
    if not isinstance(f, str):
        pytest.skip("processing_jepa_llm.py (revision 46acea21) is not in the Hugging Face cache")
    spec = importlib.util.spec_from_file_location("processing_jepa_llm_ref", f)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    M = _script_module()
    g = torch.Generator().manual_seed(0)
    for h, w in ((400, 500), (384, 512), (720, 1280), (384, 384)):
        x = torch.rand(3, 5, h, w, generator=g)
        assert torch.equal(M.preprocess_frames(x), ref.preprocess_frames(x))
    assert M.IMAGENET_MEAN == ref.IMAGENET_MEAN and M.IMAGENET_STD == ref.IMAGENET_STD


class _FakeModel:
    def __init__(self):
        self.calls = []

    def load_video(self, path, start_sec=None, end_sec=None):
        self.calls.append("load")
        return "video", "times"

    def encode_video(self, video, ft):
        self.calls.append("encode")
        return "ev"

    def choose(self, video, q, options, evidence=None):
        self.calls.append("choose")
        return 0, [2.0, 0.0]


class _FakeVp:
    sync = staticmethod(lambda d: None)
    finite_scores = staticmethod(lambda s: True)
    softmax_scores = staticmethod(lambda s: [0.9, 0.1])


class _Lease:
    def renew(self, s=None):
        pass


def test_confirm_clip_options_pick_the_path_and_prefill(monkeypatch):
    import pytest
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()
    monkeypatch.setattr(M, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    monkeypatch.setattr(M, "direct_frames", lambda jpegs, times, size=M.IMAGE_SIZE: ("vid", [0.0, 4.0], list(range(len(jpegs)))))
    monkeypatch.setattr(M, "direct_frames", lambda j, t: ("video", "times", list(range(32))))
    monkeypatch.setattr(M, "shared_scores", lambda m, ev, qs: [[2.0, 0.0] for _ in qs])
    rest = (_Lease(), threading.Lock(), [b"x"] * 8, [i * 0.5 for i in range(8)], ["a", "b"])
    for path, prefill, want in (("direct", "separate", ["encode", "choose", "choose"]),
                                ("direct", "shared", ["encode"]), ("mp4", "shared", ["load", "encode"])):
        m = _FakeModel()
        out = M.confirm_clip(_FakeVp, m, *rest, path=path, prefill=prefill)
        assert m.calls == want and out["path"] == path and out["prefill"] == prefill
        assert out["p_yes"] == [0.9, 0.9] and len(out["frame_times"]) == 32 and len(out["selected_index"]) == 32
        assert (out["decode_sec"] is not None) == (path == "direct") and (out["mp4_sec"] is not None) == (path == "mp4")
    m = _FakeModel()
    out = M.confirm_clip(_FakeVp, m, *rest, compare=True)
    assert set(out["compare"]) == {"mp4/separate", "mp4/shared", "direct/separate", "direct/shared", "max_abs_diff"}
    assert out["compare"]["max_abs_diff"]["shared_vs_separate_direct"] == 0.0 and m.calls.count("encode") == 2
    with pytest.raises(ValueError):
        M.confirm_clip(_FakeVp, m, *rest, path="gif")


# ---------------------------------------------------------------- T72: frames pushed during the session
def _fed(n_s=12.0, fps=4.0, t0=100.0):
    from secondlook.watch.loop import FrameBuffer
    buf = FrameBuffer(keep_s=60.0)
    fr = [(t0 + i / fps, bytes([i % 251, i // 251, 7])) for i in range(int(n_s * fps))]
    for t, j in fr:
        buf.add(t, j)
    return buf, fr, t0


def _wait(cond, s=3.0):
    t = time.monotonic() + s
    while not cond() and time.monotonic() < t:
        time.sleep(0.01)
    return cond()


def test_ring_keeps_the_last_8_seconds():
    ring = C.SessionRings()
    ring.push("s", [(i * 0.25, bytes([i % 251, i // 251])) for i in range(80)])        # 0 to 19.75 s
    ring.push("s", [(19.75, b"dup")])                                                    # a re-sent frame changes nothing
    ts = ring._r["s"][0]
    assert ts[-1] == 19.75 and ts[0] >= 19.75 - 8.0 and len(ts) == 33 and ring._r["s"][1][-1] != b"dup"
    assert isinstance(ring.select("s", (3.0, 7.0)), dict)                     # too old: gone
    assert not isinstance(ring.select("s", (15.0, 19.0)), dict)


def test_ring_and_client_pick_the_same_frames():
    buf, fr, t0 = _fed()
    for end in (3.0, 6.0, 8.0, 10.5):
        ring = C.SessionRings()
        ring.push("s", [(t - t0, j) for t, j in fr if t - t0 <= end])
        want = C.pick_frames(buf, t0, end)
        got = ring.select("s", (max(0.0, end - C.SPAN_S), end))
        assert got == want and len(want[0]) > 8
    assert C.window_times(1.0, 5.0)[0] == 1.0 and len(C.window_times(1.0, 5.0)) == 32


def test_ring_miss_when_empty_unknown_or_gappy_and_the_server_answers_it():
    ring = C.SessionRings()
    assert ring.select("nobody", (0.0, 4.0))["error"] == "ring_miss"
    ring.push("s", [(0.0, b"a"), (0.25, b"b"), (7.0, b"c")])
    assert ring.select("s", (0.0, 4.0))["error"] == "ring_miss"                # a hole in the window
    M = _script_module()
    out = M.confirm_clip(_FakeVp, _FakeModel(), _Lease(), threading.Lock(), None, None, ["q"], "s",
                         window=(0.0, 4.0), rings=ring)
    assert out["error"] == "ring_miss" and out["have"] == [0.0, 7.0]


def test_service_falls_back_to_frames_on_ring_miss():
    stub = C.StubConfirmer({"q": 0.7})
    stub.miss = 1
    svc = C.ConfirmService(stub)
    svc.submit("k", 1, [b"a", b"b"], [0.0, 1.0], ["q"], window=(0.0, 4.0))
    out = []
    assert _wait(lambda: out.extend(svc.poll()) or out)
    _tok, res, err = out[0]
    assert err is None and res["p_yes"] == [0.7] and svc.ring_misses == 1 and svc.by_window == 0
    assert [c["n_frames"] for c in stub.calls] == [None, 2] and stub.calls[0]["window"] == (0.0, 4.0)
    svc.submit("k", 2, [b"a", b"b"], [0.0, 1.0], ["q"], window=(0.0, 4.0))          # served from the ring this time
    assert _wait(lambda: svc.poll() or svc.by_window == 1) and svc.ring_misses == 1
    svc.stop()


def test_window_for_needs_a_fresh_push():
    svc = C.ConfirmService(C.StubConfirmer())
    assert svc.window_for(10.0) is None                                       # no pusher
    svc.pusher = C.FramePusher(None, lambda f: None, lambda: 0.0)
    assert svc.window_for(10.0) is None                                       # nothing pushed yet
    svc.pusher.until = 9.5
    assert svc.window_for(10.0) == (5.5, 9.5) and svc.window_for(2.0) == (0.0, 2.0)
    assert svc.window_for(13.0) is None                                       # newest push older than 3 s
    svc.stop()


def test_pusher_sends_new_frames_once_and_merges_the_backlog():
    buf, fr, t0 = _fed(n_s=6.0)
    sent = []

    def slow_push(frames):                       # frames arrive while the push is in flight
        sent.append(list(frames))
        if len(sent) == 1:
            buf.add(t0 + 6.0, b"late1")
            buf.add(t0 + 6.25, b"late2")

    p = C.FramePusher(buf, slow_push, lambda: t0, resize=lambda j: j)
    assert p.push_once() and len(sent[0]) == 24 and sent[0][0][0] == 0.0
    buf.add(t0 + 6.5, b"late3")
    assert p.push_once() and [j for _, j in sent[1]] == [b"late1", b"late2", b"late3"]       # merged into one call
    assert not p.push_once() and p.until == 6.5
    s = p.summary()
    assert s["count"] == 2 and s["bytes"] == sum(len(j) for f in sent for _, j in f) and s["backlog_drops"] == 0
    for i in range(80):                          # a backlog longer than the ring keeps: the old frames are dropped, counted
        buf.add(t0 + 7.0 + i * 0.25, b"x%d" % i)
    assert p.push_once() and p.dropped == 80 - 33 and sent[2][0][0] >= 26.75 - 8.0 - 1e-9
    p.push = lambda f: (_ for _ in ()).throw(OSError("down"))
    buf.add(t0 + 40.0, b"y")
    assert not p.push_once() and p.errors == 1 and p.until == 26.75         # not advanced: retried next time


def test_qwen_loop_never_waits_on_a_push():
    gate = threading.Event()
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.0})
    stub.push_gate = gate
    clock, st, ev, loop, svc = build(stub, watch=(OPEN, CLOSE), yes=lambda q, k: 0.9 if (k in (1, 2) and "opening" in q) else 0.1)
    buf, _fr, _t0 = _fed(n_s=2.0, t0=loop.t0)
    svc.pusher = C.FramePusher(buf, stub.push, lambda: loop.t0, resize=lambda j: j, period_s=0.01)
    svc.pusher.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    loop.run(until_s=15.5)                       # the pusher thread sits blocked inside stub.push the whole time
    assert time.monotonic() - t0 < 5.0 and len(loop.windows) >= 6
    assert stub.pushed == [] and svc.pusher.pushes == []
    gate.set()
    loop.finish_confirms(5.0)
    assert _wait(lambda: stub.pushed)
    svc.pusher.stop()
    svc.stop()


def test_defaults_q75_push_2s_ack_wait_and_no_upscale():
    import cv2
    import numpy as np
    assert C.JPEG_QUALITY == 75 and C.PUSH_PERIOD_S == 2.0 and C.ACK_WAIT_S == 1.5 and C.ACK_LAG_S == 0.5
    small = _jpeg(270, 480)                                   # below the model's short side: sent as is in size
    out = C.resize_jpeg(small)
    assert cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (270, 480)
    assert C.resize_jpeg(small, quality=75) == small == C.resize_jpeg(small, quality=95)      # T321: no resize -> the bytes as they are
    big = _jpeg(480, 640)
    assert len(C.resize_jpeg(big, quality=75)) < len(C.resize_jpeg(big, quality=95))         # a resized frame is encoded at `quality`


def test_wait_ack_waits_for_the_next_push_only_when_the_ack_is_old():
    buf, _fr, t0 = _fed(n_s=2.0)
    p = C.FramePusher(buf, lambda f: None, lambda: t0, resize=lambda j: j)
    p.until = 9.8
    assert p.wait_ack(10.0) == 0.0                            # within 0.5 s: no wait
    p.until = 5.0
    t = time.monotonic()
    assert p.wait_ack(10.0, max_s=0.2) >= 0.19 and time.monotonic() - t < 2.0     # nothing arrives: gives up
    threading.Timer(0.1, p.push_once).start()
    w = p.wait_ack(10.0, max_s=3.0)
    assert 0.05 < w < 2.0 and len(p.pushes) == 1              # released by the acknowledgement


def test_confirm_waits_for_an_ack_then_asks_by_window_and_records_the_wait():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub, ack_wait_s=3.0)
    buf, _fr, t0 = _fed(n_s=6.0)
    svc.pusher = C.FramePusher(buf, stub.push, lambda: t0, resize=lambda j: j)
    svc.pusher.until = 2.0                                    # old: alert window ends at 6.0
    threading.Timer(0.2, svc.pusher.push_once).start()
    svc.submit("k", 1, [b"a"], [0.0], ["q"], end=6.0)
    assert _wait(lambda: svc.rows)
    r = svc.rows[0]
    assert r["ack_wait_sec"] >= 0.1 and stub.calls[0]["window"] is not None and stub.calls[0]["n_frames"] is None
    assert stub.calls[0]["window"][1] == svc.pusher.until
    svc.stop()
    svc.pusher.stop()


def test_confirm_ack_wait_times_out_and_falls_back_to_jpegs():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub, ack_wait_s=0.2)
    svc.pusher = C.FramePusher(None, stub.push, lambda: 0.0)
    svc.submit("k", 1, [b"a"], [0.0], ["q"], end=6.0)         # nothing was ever acknowledged
    assert _wait(lambda: svc.rows)
    assert stub.calls[0]["n_frames"] == 1 and stub.calls[0]["window"] is None and svc.rows[0]["ack_wait_sec"] >= 0.19
    svc.stop()


# ---------------------------------------------------------------- T73: encode each window as soon as it is announced
def _ring_with(n_s=8.0, fps=4.0):
    ring = C.SessionRings()
    ring.push("s", [(i / fps, bytes([i % 251, i // 251, 3])) for i in range(int(n_s * fps))])
    return ring


def test_window_key_rounds_to_milliseconds_and_both_sides_use_it():
    assert C.window_key([1.00049, 5.0006]) == (1.0, 5.001)
    svc = C.ConfirmService(C.StubConfirmer())
    svc.pusher = C.FramePusher(None, lambda f: None, lambda: 0.0)
    svc.pusher.until = 9.0004
    assert svc.window_for(10.0) == C.announce_window(10.0, 9.0004) == (5.0, 9.0)
    svc.stop()


def test_newest_announce_wins_and_older_unstarted_ones_are_dropped():
    gate, started, release = C.ModelGate(), threading.Event(), threading.Event()
    seen = []

    def encode(jpegs, times):
        seen.append(len(jpegs))
        started.set()
        release.wait(5)
        return {"ev": len(seen)}

    we = C.WindowEvidence(_ring_with(), gate, encode)
    we.start()
    we.announce("s", (0.0, 4.0))
    assert started.wait(3)
    for w in ((1.0, 5.0), (2.0, 6.0), (3.0, 7.0)):         # three arrive while the first is encoding
        we.announce("s", w)
    release.set()
    assert _wait(lambda: we.encoded == 2)
    assert we.announced == 4 and we.dropped == 2 and {k[1:] for k in we.cache} == {(0.0, 4.0), (3.0, 7.0)}
    we.stop()


def test_cache_keeps_four_windows_and_an_announced_key_is_not_encoded_twice():
    we = C.WindowEvidence(_ring_with(), C.ModelGate(), lambda j, t: {"ev": 1})
    we.start()
    for i in range(6):
        we.announce("s", (i * 0.25, i * 0.25 + 4.0))
        assert _wait(lambda i=i: we.encoded == i + 1)
    assert [k[1] for k in we.cache] == [0.5, 0.75, 1.0, 1.25]           # the oldest two were evicted
    we.announce("s", (1.0000001, 5.0000001))                              # same key after rounding
    time.sleep(0.2)
    assert we.encoded == 6 and we.lookup("s", (1.0, 5.0))[0] == "cached" and we.lookup("s", (0.0, 4.0)) is None
    we.stop()


def test_a_waiting_confirm_goes_before_a_speculative_encode():
    gate, order = C.ModelGate(), []
    we = C.WindowEvidence(_ring_with(), gate, lambda j, t: order.append("encode") or {"ev": 1})
    assert gate.acquire_speculative(threading.Event())                   # someone holds the lock
    we.start()

    def confirm():
        with gate:
            order.append("confirm")

    th = threading.Thread(target=confirm)
    th.start()
    assert _wait(lambda: gate.waiting == 1)
    we.announce("s", (0.0, 4.0))                                          # announced while a confirm is waiting
    time.sleep(0.4)
    assert order == []                                                    # still nothing: the lock is held
    gate.release_speculative()
    th.join(3)
    assert _wait(lambda: order == ["confirm", "encode"])                  # the confirm first, then the speculation
    we.stop()


def _server_bits(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()
    monkeypatch.setattr(M, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    monkeypatch.setattr(M, "direct_frames", lambda jpegs, times, size=M.IMAGE_SIZE: ("vid", [0.0, 4.0], list(range(len(jpegs)))))
    monkeypatch.setattr(M, "shared_scores", lambda m, ev, qs: [[2.0, 0.0] for _ in qs])
    return M


def test_confirm_uses_cached_waited_or_fresh_evidence(monkeypatch):
    M = _server_bits(monkeypatch)
    model, gate, ring = _FakeModel(), C.ModelGate(), _ring_with()
    we = C.WindowEvidence(ring, gate, lambda j, t: M.encode_window(_FakeVp, model, j, t))
    we.start()

    def ask(w, cache=True):
        return M.confirm_clip(_FakeVp, model, _Lease(), gate, None, None, ["a", "b"], "s", "mp4", "shared", False, w, ring,
                              we if cache else None)

    we.announce("s", (1.0, 5.0))
    assert _wait(lambda: we.encoded == 1)
    model.calls.clear()
    out = ask((1.0, 5.0))                                                 # cached: no mp4, no load, no encode
    assert out["evidence"] == "cached" and model.calls == [] and out["p_yes"] == [0.9, 0.9]
    assert out["mp4_sec"] is None and out["encode_sec"] is None and out["frames"] > 8
    fresh = ask((1.0, 5.0), cache=False)
    assert fresh["evidence"] == "fresh" and model.calls == ["load", "encode"]
    assert fresh["scores"] == out["scores"] and fresh["selected_index"] == out["selected_index"]
    assert fresh["frames"] == out["frames"] and fresh["frame_times"] == out["frame_times"]
    assert ask((0.0, 4.0))["evidence"] == "fresh"                         # never announced
    # a window being encoded right now: the confirm waits for it
    inside, go = threading.Event(), threading.Event()
    real = we.encode
    we.encode = lambda j, t: (inside.set(), go.wait(5), real(j, t))[2]
    we.announce("s", (2.0, 6.0))
    assert inside.wait(3)
    threading.Timer(0.2, go.set).start()
    model.calls.clear()
    w = ask((2.0, 6.0))
    assert w["evidence"] == "waited" and w["evidence_wait_sec"] >= 0.1 and model.calls == ["encode"]
    assert w["preencode"]["announced"] == 2 and w["preencode"]["encoded"] == 2
    we.stop()


def test_a_pending_window_that_has_not_started_is_encoded_by_the_confirm_itself(monkeypatch):
    M = _server_bits(monkeypatch)
    model, gate, ring = _FakeModel(), C.ModelGate(), _ring_with()
    we = C.WindowEvidence(ring, gate, lambda j, t: M.encode_window(_FakeVp, model, j, t))     # worker not started
    we.announce("s", (1.0, 5.0))
    out = M.confirm_clip(_FakeVp, model, _Lease(), gate, None, None, ["a"], "s", prefill="shared", window=(1.0, 5.0), rings=ring, evcache=we)
    assert out["evidence"] == "fresh" and we._pending is None


def test_cached_and_fresh_scores_are_compared_by_the_selftest_helper(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()
    a, b = {"scores": [[2.0, 0.0], [1.0, 1.0]]}, {"scores": [[2.0, 0.0005], [1.0, 1.0]]}
    assert abs(M.max_score_diff(a, b) - 0.0005) < 1e-12


def _announcing(watch):
    stub = C.StubConfirmer()
    clock, st, ev, loop, svc = build(stub, watch=watch)
    buf, _fr, _t0 = _fed(n_s=20.0, t0=loop.t0)
    svc.pusher = C.FramePusher(buf, stub.push, lambda: loop.t0, resize=lambda j: j, period_s=60.0)
    svc.pusher.start()
    return stub, loop, svc


def test_ticks_with_direction_watches_announce_their_window_and_the_confirm_asks_for_the_same_key():
    stub, loop, svc = _announcing((OPEN, CLOSE))
    loop.run(until_s=6.5)
    assert _wait(lambda: len(stub.announces) >= 1)
    first = stub.announces[0]
    assert first == C.window_key(first) and first[1] - first[0] <= C.SPAN_S
    svc.submit("k", 1, [b"a"], [0.0], ["q"], end=first[1])                # an alert at that tick's end
    assert _wait(lambda: stub.calls)
    assert stub.calls[0]["window"] == first == svc.window_for(first[1])
    assert svc.evidence_summary()["announced"] == len(stub.announces)
    svc.stop()


def test_confirm_uses_the_announced_window_even_after_pushes_moved_on():
    stub = C.StubConfirmer()
    buf, _fr, t0 = _fed(n_s=6.0)
    svc = C.ConfirmService(stub, ack_wait_s=1.0)
    p = svc.pusher = C.FramePusher(buf, stub.push, lambda: t0, resize=lambda j: j)
    assert p.push_once(announce_end=6.0)
    first = stub.announces[0]
    for i in range(1, 5):                                     # pushes continue: the newest frame moves on
        buf.add(t0 + 6.0 + i * 0.25, b"n%d" % i)
        assert p.push_once()
    assert p.until > first[1] and svc.window_for(6.0) == first      # today's rule alone would give a newer key
    assert svc.window_for(6.25) != first and p.wait_ack(6.0) == 0.0
    svc.submit("k", 1, [b"a"], [0.0], ["q"], end=6.0)
    assert _wait(lambda: stub.calls)
    assert stub.calls[0]["window"] == first
    for i in range(10):                                       # only the last 8 announces are remembered
        p.push_once(announce_end=10.0 + i)
    assert len(p.announced) == 8 and 6.0 not in p.announced
    svc.stop()


def test_announce_reaches_the_confirmer_before_a_slow_qwen_scores_the_window():
    order = []
    stub = C.StubConfirmer()
    clock, st, ev, loop, svc = build(stub)
    orig = st.score_yes

    def slow_yes(frames, q):
        order.append("score")
        clock.sleep(1.0)                                            # 1 s of Qwen per question
        return orig(frames, q)

    st.score_yes = slow_yes
    svc.announce = lambda end: order.append("announce") or True
    loop.emit = lambda e: order.append("alert") if e["type"] == "alert" else None
    loop.run(until_s=6.5)
    loop.finish_confirms(5.0)
    assert "announce" in order and order[0] == "announce"
    first_score = order.index("score")
    assert order.index("announce") < first_score
    if "alert" in order:
        assert order.index("announce") < order.index("alert")


def test_no_announces_without_direction_watches_or_with_preencode_off():
    stub, loop, svc = _announcing((DRINK,))
    loop.run(until_s=6.5)
    time.sleep(0.3)
    assert stub.announces == [] and svc.pusher.announces == 0
    svc.stop()
    stub2, loop2, svc2 = _announcing((OPEN, CLOSE))
    svc2.preencode = False
    loop2.run(until_s=6.5)
    time.sleep(0.3)
    assert stub2.announces == []
    svc2.stop()


def test_announce_without_new_frames_still_goes_out_once_something_was_pushed():
    from secondlook.watch.loop import FrameBuffer
    stub = C.StubConfirmer()
    buf, _fr, t0 = _fed(n_s=2.0)
    assert not C.FramePusher(FrameBuffer(), stub.push, lambda: 0.0).push_once(announce_end=5.0)    # nothing pushed ever
    p = C.FramePusher(buf, stub.push, lambda: t0, resize=lambda j: j)
    assert p.push_once() and p.push_once(announce_end=5.0) and stub.announces == [(0.0, 1.75)]


# ---------------------------------------------------------------------------------------------- T74: WebSocket transport
TOKEN = "t74-test-token"


class _Srv:
    """A real uvicorn server on a free local port running `make_ws_app` with recording stand-ins for the model side."""

    def __init__(self, idle_s: float = 30.0, push_fn=None, confirm_fn=None, focus=None) -> None:
        import socket

        import uvicorn
        self.pushes, self.confirms, self.renewed = [], [], []

        def push(session, frames, announce):
            if push_fn is not None:
                return push_fn(session, frames, announce)
            self.pushes.append((session, [(t, bytes(j)) for t, j in frames], announce))
            return {"ok": True, "n": len(frames)}

        def confirm(jpegs, times, questions, session, path, prefill, compare, window, preencode):
            if confirm_fn is not None:
                return confirm_fn(jpegs, times, questions, session, path, prefill, compare, window, preencode)
            self.confirms.append({"jpegs": jpegs, "times": times, "questions": questions, "window": window})
            if window is not None and window[0] < 0:
                return {"error": "ring_miss"}
            return {"p_yes": [0.9 for _ in questions], "sec": 0.0, "q": questions[0]}

        self.app = C.make_ws_app(TOKEN, push, confirm, lambda s: self.renewed.append(s), idle_s=idle_s, focus=focus)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        t0 = time.time()
        while not self.server.started and time.time() - t0 < 10:
            time.sleep(0.02)
        assert self.server.started
        self.url = f"ws://127.0.0.1:{self.port}/ws"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def srv():
    s = _Srv()
    yield s
    s.stop()


def _drop(be) -> None:
    """Close the client's socket from its own loop (the server sees a disconnect), then wait until the client noticed."""
    import asyncio
    be._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(be._ws.close()))
    for _ in range(100):
        if be._ws is None:
            return
        time.sleep(0.02)


def test_ws_message_roundtrip_and_frame_split():
    data = C.pack_msg({"op": "push", "sizes": [2, 3]}, [b"ab", b"cde"])
    h, blob = C.unpack_msg(data)
    assert h["op"] == "push" and C._split_frames(h, blob) == [b"ab", b"cde"]
    with pytest.raises(ValueError):
        C._split_frames({"op": "push", "sizes": [9]}, b"ab")


def test_ws_auth_reject_closes_and_never_reaches_the_model():
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    calls = []
    app = C.make_ws_app(TOKEN, lambda *a: calls.append(a), lambda *a: calls.append(a), lambda s: None)
    with TestClient(app) as tc:
        with tc.websocket_connect("/ws") as ws:
            ws.send_bytes(C.pack_msg({"op": "auth", "token": "wrong"}))
            with pytest.raises(WebSocketDisconnect) as e:
                ws.receive_text()
            assert e.value.code == 4401
        with tc.websocket_connect("/ws") as ws:                 # a push before auth is refused too
            ws.send_bytes(C.pack_msg({"op": "push", "id": 1, "times": [], "sizes": []}))
            with pytest.raises(WebSocketDisconnect):
                ws.receive_text()
    assert calls == []


def test_ws_bad_token_on_the_client_falls_back_to_remote(srv):
    fb = C.StubConfirmer()
    be = C.WsConfirmer(fb, url=srv.url, token="nope")
    try:
        r = be.confirm(None, None, ["q"], window=(0.0, 4.0))
        assert r["transport"] == "remote" and be.fallbacks == 1
        assert fb.calls and not srv.confirms
    finally:
        be.close()


def test_ws_push_is_acknowledged_and_confirm_replies_match_by_id(srv):
    be = C.WsConfirmer(C.StubConfirmer(), url=srv.url, token=TOKEN)
    try:
        be.push([(0.0, b"aa"), (0.5, b"bbb")], announce=(0.0, 4.0))
        assert srv.pushes == [(be.session, [(0.0, b"aa"), (0.5, b"bbb")], [0.0, 4.0])]
        out = {}

        def ask(k):                          # several confirms in flight at once on one socket
            out[k] = be.confirm(None, None, [f"question {k}"], window=(0.0, 4.0))
        ts = [threading.Thread(target=ask, args=(k,)) for k in range(5)]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
        assert {k: r["q"] for k, r in out.items()} == {k: f"question {k}" for k in range(5)}
        assert all(r["transport"] == "ws" and r["client_sec"] > 0 for r in out.values()) and be.fallbacks == 0
        assert be.connects == 1 and be.session in srv.renewed       # one socket; messages renew the lease
        be.heartbeat()
        assert len(be.ping_secs) == 1
        assert be.echo(b"x" * 1000) == 1000
    finally:
        be.close()


def test_ws_confirm_with_frames_sends_them_in_the_same_message(srv):
    import cv2
    import numpy as np
    j = cv2.imencode(".jpg", np.full((64, 64, 3), 90, np.uint8))[1].tobytes()
    be = C.WsConfirmer(None, url=srv.url, token=TOKEN)
    try:
        r = be.confirm([j, j, j], [0.0, 0.5, 1.0], ["q"])
        assert r["transport"] == "ws" and len(srv.confirms[0]["jpegs"]) == 3 and srv.confirms[0]["times"] == [0.0, 0.5, 1.0]
    finally:
        be.close()


def test_ws_ring_miss_is_a_result_and_the_service_resends_the_frames(srv):
    import cv2
    import numpy as np
    j = cv2.imencode(".jpg", np.full((64, 64, 3), 90, np.uint8))[1].tobytes()
    be = C.WsConfirmer(C.StubConfirmer(), url=srv.url, token=TOKEN)
    svc = C.ConfirmService(be, pairs=[])
    try:
        svc.submit("k", 1, [j], [0.0], ["q"], window=(-1.0, 3.0))
        got = svc.poll(10.0)
        assert svc.ring_misses == 1 and got and got[0][1] is not None       # answered after the resend with frames
    finally:
        svc.stop()


def test_ws_reconnects_after_a_drop_then_falls_back_and_backs_off():
    s = _Srv()
    be = C.WsConfirmer(C.StubConfirmer(), url=s.url, token=TOKEN)
    try:
        be.push([(0.0, b"a")])
        assert be.connects == 1
        _drop(be)
        assert be._ws is None
        be.push([(1.0, b"b")])                         # connects again
        assert be.connects == 2 and len(s.pushes) == 2 and be.fallbacks == 0
        s.stop()                                       # server gone
        _drop(be)
        r = be.confirm(None, None, ["q"], window=(0.0, 4.0))
        assert r["transport"] == "remote" and be.fallbacks == 1 and be._fails == 1
        t = time.monotonic()
        be.confirm(None, None, ["q"], window=(0.0, 4.0))
        assert time.monotonic() - t < 1.0 and be.fallbacks == 2 and "backing off" in be.last_error
    finally:
        be.close()


def test_ws_idle_socket_is_closed_by_the_server():
    s = _Srv(idle_s=0.3)
    be = C.WsConfirmer(C.StubConfirmer(), url=s.url, token=TOKEN)
    try:
        be.heartbeat()
        for _ in range(100):
            if be._ws is None:
                break
            time.sleep(0.05)
        assert be._ws is None                            # nothing sent for idle_s: the server hung up
    finally:
        be.close()
        s.stop()


def test_ws_service_stop_says_bye_and_stops_the_loop_thread(srv):
    be = C.WsConfirmer(C.StubConfirmer(), url=srv.url, token=TOKEN)
    be.heartbeat()
    svc = C.ConfirmService(be, pairs=[])
    svc.stop()
    assert be._thread is None and be._ws is None


def test_ws_ping_and_push_are_answered_while_a_confirm_holds_the_model_lock():
    """A ping never waits (event loop), a push never waits for the model lock or a running encode, and every
    reply carries the server's receive and send timestamps."""
    gate = C.ModelGate()
    rings = C.SessionRings()
    started, release = threading.Event(), threading.Event()

    def encode(jpegs, times):
        started.set()
        release.wait(15)
        return {"ev": None}

    ev = C.WindowEvidence(rings, gate, encode)
    ev.start()

    def push(session, frames, announce):
        out = rings.push(session, frames)
        if announce is not None:
            ev.announce(session, announce)
        return out

    def confirm(*a):
        with gate:                                  # a confirm that is waiting for / holding the model lock
            release.wait(15)
        return {"p_yes": [0.9], "sec": 0.0}

    s = _Srv(push_fn=push, confirm_fn=confirm)
    be = C.WsConfirmer(url=s.url, token=TOKEN)
    try:
        frames = [(0.1 * i, b"x" * 100) for i in range(60)]
        be.push(frames, announce=(0.0, 4.0))        # the pre-encoder takes the lock and sits in `encode`
        assert started.wait(5)
        r = {}
        th = threading.Thread(target=lambda: r.update(be.confirm(None, None, ["q"], window=(0.0, 4.0))))
        th.start()                                  # queues behind the encode on the gate
        time.sleep(0.3)
        t0 = time.perf_counter()
        be.heartbeat()
        ping_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        be.push([(6.0, b"y" * 100)], announce=None)
        push_s = time.perf_counter() - t0
        assert ping_s < 1.0 and push_s < 1.0 and th.is_alive()
        sp = be.split_summary()
        assert sp["ping"]["n"] == 1 and sp["push"]["n"] == 2
        assert sp["ping"]["server"]["median"] < 0.5 and sp["ping"]["network"]["median"] >= 0.0
        release.set()
        th.join(10)
        assert r["p_yes"] == [0.9] and r["transport"] == "ws"
        assert sp["push"]["rtt"]["median"] >= sp["push"]["server"]["median"]
    finally:
        release.set()
        be.close()
        ev.stop()
        s.stop()


def test_ws_replies_carry_server_timestamps(srv):
    import asyncio

    from websockets.asyncio.client import connect

    async def go():
        async with connect(srv.url) as w:
            await w.send(C.pack_msg({"op": "auth", "token": TOKEN}))
            await w.recv()
            await w.send(C.pack_msg({"op": "ping", "id": 5}))
            return json.loads(await w.recv())

    m = asyncio.run(go())
    assert m["id"] == 5 and m["ok"] and 0 <= m["srv_send"] - m["srv_recv"] < 1.0


class _RealClock:
    def now(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(max(0.0, s))


class _SlowStub(Stub):
    """Qwen that really takes `qwen_s` per question."""

    def __init__(self, qwen_s, *a, **kw):
        super().__init__(*a, **kw)
        self.qwen_s = qwen_s

    def score_yes(self, frames, q):
        k = self.calls[q] = self.calls.get(q, 0) + 1
        time.sleep(self.qwen_s)
        p = self.yes(q, k)
        return p, 1 - p

    def describe(self, frames, label=None):
        return "x"


def test_answer_is_emitted_while_qwen_scores_the_next_window():
    """T75: a confirm answering in 0.3 s is emitted within 0.45 s of submit although each Qwen question takes 1 s."""
    clock = _RealClock()
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.0}, delay_s=0.3)
    st = _SlowStub(1.0, clock, {"w": js("replace", [OPEN, CLOSE])},
                   yes=lambda q, k: 0.9 if "opening" in q else 0.1)
    ev = []
    svc = C.ConfirmService(stub)
    cfg = WatchCfg(first_end_s=0.0, step_s=0.0, window_s=1.0, poll_s=0.01)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, cfg, confirm=svc, pump_confirms=True)
    loop.submit("w")
    loop.run(until_s=9.0)
    svc.stop()
    done = [e for e in ev if e["type"] == "alert" and "confirm" in e]
    assert done and done[0]["confirm"]["delay_s"] < 0.45, done[:1]
    assert done[0]["confirm"]["queue_sec"] < 0.05


# ---------------------------------------------------------------- T76: every alert is confirmed
def build76(backend, watch, yes, scope="all", policy="while", need_yes=1, tau=0.8):
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", list(watch))}, yes=yes)
    ev = []
    svc = C.ConfirmService(backend, min_p=tau)
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg(need_yes=need_yes), confirm=svc,
                     confirm_scope=scope, policy=policy)
    loop.submit("w")
    return clock, st, ev, loop, svc


Q_DRINK = DRINK[1]


def test_item_without_opposite_is_emitted_only_when_its_own_question_is_confirmed():
    for p, want_alert in ((0.95, True), (0.5, False)):
        stub = C.StubConfirmer({Q_DRINK: p})
        clock, st, ev, loop, svc = build76(stub, (DRINK,), yes=lambda q, k: 0.9 if k == 1 else 0.1)
        run_and_drain(loop)
        assert (kinds(ev, "alert") == ["drinking"]) == want_alert and (kinds(ev, "vetoed") == ["drinking"]) != want_alert
        assert stub.calls[0]["questions"] == [Q_DRINK]
        if want_alert:
            assert next(e for e in ev if e["type"] == "alert")["confirm"]["p_x"] == p
        else:
            v = next(e for e in ev if e["type"] == "vetoed")
            assert v["reason"] == "low_p_yes" and v["opposite"] is None
            assert loop.veto_reasons == {"low_p_yes": 1} and loop.scope_stats["single"]["vetoed"] == 1


def test_scope_direction_leaves_items_without_opposite_alone():
    stub = C.StubConfirmer()
    clock, st, ev, loop, svc = build76(stub, (DRINK,), yes=lambda q, k: 0.9 if k == 1 else 0.1, scope="direction")
    run_and_drain(loop)
    assert kinds(ev, "alert") == ["drinking"] and not stub.calls and "confirm" not in ev[-1]


def test_all_alerts_of_one_window_go_in_one_confirm_call():
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.1, Q_DRINK: 0.9})
    clock, st, ev, loop, svc = build76(stub, (OPEN, CLOSE, DRINK), yes=lambda q, k: 0.9 if k == 1 else 0.1)
    run_and_drain(loop)
    assert len(stub.calls) == 1 and stub.calls[0]["questions"] == [Q_OPEN, Q_CLOSE, Q_DRINK]
    assert sorted(kinds(ev, "alert")) == ["door opening", "drinking"] and kinds(ev, "vetoed") == ["door closing"]
    assert loop.scope_stats["direction"] == {"held": 2, "confirmed": 1, "vetoed": 1}
    assert loop.scope_stats["single"] == {"held": 1, "confirmed": 1, "vetoed": 0}
    assert loop.veto_reasons == {"low_p_yes": 1}
    s = loop.confirm_summary(3600.0)
    assert s["confirms_per_hour"] == 1.0 and s["alert_to_answer_sec"]["n"] == 1 and s["scope"] == "all"


def test_vetoed_item_is_asked_again_while_qwen_says_yes_then_disarmed():
    answers = iter([0.3, 0.3, 0.97])
    stub = C.StubConfirmer()
    orig = stub.confirm

    def confirm(jpegs, times, questions, window=None):
        stub.answers = {questions[0]: next(answers, 0.97)}
        return orig(jpegs, times, questions, window)
    stub.confirm = confirm
    clock, st, ev, loop, svc = build76(stub, (DRINK,), yes=lambda q, k: 0.9 if k <= 5 else 0.1)
    def settle(q, k):                                 # the answer arrives (and is emitted) within the window
        _wait(lambda: svc.outstanding() == 0 or not svc._done.empty())
        loop.poll_confirms()
    st.on_score = settle
    run_and_drain(loop, until=12.5)
    assert kinds(ev, "vetoed") == ["drinking", "drinking"] and kinds(ev, "alert") == ["drinking"]
    assert len(stub.calls) == 3                       # asked at three consecutive yes windows, then disarmed
    assert loop.scope_stats["single"] == {"held": 3, "confirmed": 1, "vetoed": 2}


def test_policy_once_disarms_at_the_qwen_alert():
    stub = C.StubConfirmer({Q_DRINK: 0.1})
    clock, st, ev, loop, svc = build76(stub, (DRINK,), yes=lambda q, k: 0.9 if k <= 5 else 0.1, policy="once", need_yes=2)
    run_and_drain(loop, until=12.5)
    assert len(stub.calls) == 1 and kinds(ev, "vetoed") == ["drinking"]


def test_every_window_with_any_watch_is_announced_in_scope_all_only():
    for scope, want in (("all", True), ("direction", False)):
        stub = C.StubConfirmer()
        clock, st, ev, loop, svc = build76(stub, (DRINK,), yes=lambda q, k: 0.1, scope=scope)
        got = []
        svc.announce = lambda end, got=got: got.append(end) or True
        run_and_drain(loop)
        assert bool(got) == want


def test_confirm_off_keeps_the_two_yes_rule():
    clock = FakeClock()
    st = Stub(clock, {"w": js("replace", [DRINK])}, yes=lambda q, k: 0.9 if k == 1 else 0.1)
    ev = []
    loop = WatchLoop(st, clock, DistinctBuf(clock.now()), ev.append, WatchCfg())
    loop.submit("w")
    loop.run(until_s=6.5)
    assert kinds(ev, "alert") == []                   # one yes window never alerts with the default need_yes of 2


def test_n_question_scores_equal_separate_calls(monkeypatch):
    """Stub level: N questions in one shared call answer like N separate calls (real logits: the Modal selftest)."""
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    M = _script_module()

    def score(q):
        return [float(len(q) % 7), float(len(q) % 3)]

    class Model(_FakeModel):
        def choose(self, video, q, options, evidence=None):
            return 0, score(q)

    class Vp(_FakeVp):
        softmax_scores = staticmethod(lambda s: [1 / (1 + 2.718281828 ** (s[1] - s[0])), 0.0])

    monkeypatch.setattr(M, "write_mp4", lambda jpegs, path, fps: (len(jpegs), 1))
    monkeypatch.setattr(M, "direct_frames", lambda jpegs, times, size=M.IMAGE_SIZE: ("vid", [0.0, 4.0], list(range(len(jpegs)))))
    monkeypatch.setattr(M, "direct_frames", lambda j, t: ("video", "times", list(range(32))))
    monkeypatch.setattr(M, "shared_scores", lambda m, ev, qs: [score(q) for q in qs])
    qs = ["is a", "is bb", "is ccc", "is dddd", "is eeeee"]
    rest = (_Lease(), threading.Lock(), [b"x"] * 8, [i * 0.5 for i in range(8)])
    n = M.confirm_clip(Vp, Model(), *rest, qs, path="direct", prefill="shared")["p_yes"]
    one = [M.confirm_clip(Vp, Model(), *rest, [q], path="direct", prefill="separate")["p_yes"][0] for q in qs]
    assert len(n) == 5 and max(abs(a - b) for a, b in zip(n, one, strict=True)) < 1e-2


# ---------------------------------------------------------------------------------------------- T81: sentence after alert
class _RealClock:
    def now(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(max(0.0, s))


class _SlowBe:
    """score_yes answers at once; describe takes 1 s of real time."""

    def __init__(self, describe_s=1.0):
        self.describe_s = describe_s

    def plan(self, text, current):
        from secondlook.watch.plan import parse_plan
        return parse_plan(js("replace", [OPEN, CLOSE]), text, current)

    def score_yes(self, frames, q):
        return 0.9, 0.1

    def score_options(self, frames, q, options):
        return [1.0]

    def describe(self, frames, label=None):
        time.sleep(self.describe_s)
        return "A person stands by the door."


def _real_window(confirm, **kw):
    ev, stamps = [], []

    def emit(e):
        ev.append(e)
        stamps.append(time.monotonic())
    be = _SlowBe()
    svc = C.ConfirmService(confirm) if confirm is not None else None
    loop = WatchLoop(be, _RealClock(), DistinctBuf(time.monotonic()), emit, WatchCfg(), confirm=svc, pump_confirms=True, **kw)
    loop.items = [WatchItem(OPEN[0], OPEN[1]), WatchItem(CLOSE[0], CLOSE[1])]
    return loop, ev, stamps


def _one_window(loop):
    """The loop thread is inside the sentence call while the pump thread emits the confirm answer (as in a live run)."""
    stop = threading.Event()
    if loop.confirm is not None:
        threading.Thread(target=loop._pump, args=(stop,), daemon=True).start()
    t_end = time.monotonic()
    try:
        loop._alerts([b"f"], [(loop.items[0], 0.9)], 5.0, 5.0)
        loop.finish_confirms(5.0)
        loop.sentence_step(5.0)          # the loop's free time after the next scoring
    finally:
        stop.set()
    return t_end


def test_alert_waits_for_the_confirm_not_the_sentence_which_follows_later():
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.05}, delay_s=0.3)
    loop, ev, stamps = _real_window(stub)
    t0 = _one_window(loop)
    kinds_ = [e["type"] for e in ev]
    assert kinds_ == ["alert", "alert_sentence"]
    assert stamps[0] - t0 < 0.7                         # confirm 0.3 s (the sentence call is 1 s)
    assert stamps[1] - t0 >= 0.95 and ev[1]["labels"] == ["door opening"]
    assert ev[0]["t_emit"] - ev[0]["t_window_end"] < 0.7 and ev[0]["t_submit"] >= ev[0]["t_window_end"]
    s = loop.confirm_summary(10.0)["window_end_to_emit_sec"]
    assert s["n"] == 1 and s["max"] < 0.7 and s["p50"] == s["max"]


def test_confirm_off_alert_comes_before_the_sentence_call():
    loop, ev, stamps = _real_window(None)
    t0 = _one_window(loop)
    assert [e["type"] for e in ev] == ["alert", "alert_sentence"]
    assert stamps[0] - t0 < 0.2 and stamps[1] - t0 >= 0.95


def test_vetoed_alert_gets_no_sentence():
    stub = C.StubConfirmer({Q_OPEN: 0.1, Q_CLOSE: 0.9}, delay_s=0.1)
    loop, ev, stamps = _real_window(stub)
    _one_window(loop)
    assert [e["type"] for e in ev] == ["vetoed"]


def test_sentence_off_never_calls_describe():
    loop, ev, stamps = _real_window(None)
    loop.sentence_mode = "off"
    loop.be.describe_s = 30.0
    t0 = _one_window(loop)
    assert [e["type"] for e in ev] == ["alert"] and time.monotonic() - t0 < 1.0


class _CountBe(_SlowBe):
    def __init__(self, describe_s=0.0):
        super().__init__(describe_s)
        self.calls = 0

    def describe(self, frames, label=None):
        self.calls += 1
        return super().describe(frames, label)


def test_vetoed_alert_makes_no_describe_call():
    stub = C.StubConfirmer({Q_OPEN: 0.1, Q_CLOSE: 0.9}, delay_s=0.05)
    loop, ev, _ = _real_window(stub)
    loop.be = _CountBe()
    _one_window(loop)
    assert loop.be.calls == 0 and [e["type"] for e in ev] == ["vetoed"]


def test_confirmed_alert_makes_exactly_one_describe_call_after_the_answer():
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.05}, delay_s=0.1)
    loop, ev, _ = _real_window(stub)
    loop.be = _CountBe()
    stop = threading.Event()
    threading.Thread(target=loop._pump, args=(stop,), daemon=True).start()
    loop._alerts([b"f"], [(loop.items[0], 0.9)], 5.0, 5.0)
    assert loop.be.calls == 0
    loop.finish_confirms(5.0)
    loop.sentence_step(5.0)
    loop.sentence_step(5.0)
    stop.set()
    assert loop.be.calls == 1 and [e["type"] for e in ev] == ["alert", "alert_sentence"]


def test_window_time_stays_at_scoring_time_when_all_alerts_are_vetoed():
    stub = C.StubConfirmer({Q_OPEN: 0.1, Q_CLOSE: 0.9}, delay_s=0.05)
    loop, ev, _ = _real_window(stub, confirm_scope="all")
    loop.be = _CountBe(describe_s=1.0)
    loop.buf = DistinctBuf(time.monotonic() - 10)
    loop.items = [WatchItem(OPEN[0], OPEN[1])]
    loop.run(until_s=6.5)
    assert loop.be.calls == 0
    assert all(w["sentence_s"] == 0 and w["seconds"] < 0.5 for w in loop.windows)


def test_alert_that_waited_for_warmup_says_so_and_summary_excludes_it():
    stub = C.StubConfirmer({Q_OPEN: 0.95, Q_CLOSE: 0.05}, delay_s=0.2)
    svc_loop, ev, _ = _real_window(stub)
    svc_loop.confirm.warming = True
    _one_window(svc_loop)
    al = next(e for e in ev if e["type"] == "alert")
    assert al["confirm"]["waited_warmup_s"] >= 0.15
    s = svc_loop.confirm_summary(10.0)
    assert s["window_end_to_emit_sec"]["n"] == 1 and s["window_end_to_emit_sec_excl_warmup"] is None
    assert s["alerts_waited_warmup"] == 1


# ---------------------------------------------------------------- T82: no confirm backlog
class _SlowFirst(C.StubConfirmer):
    """The first call (the warm-up) blocks `first_s`, the rest `later_s`."""

    def __init__(self, first_s=3.0, later_s=0.3):
        super().__init__(default=0.9)
        self.first_s, self.later_s = first_s, later_s

    def confirm(self, jpegs, times, questions, window=None):
        self.delay_s = self.first_s if not self.calls else self.later_s
        return super().confirm(jpegs, times, questions, window=window)


def test_jobs_queued_during_warm_up_collapse_to_one_backend_call_and_a_new_job_does_not_wait():
    stub = _SlowFirst()
    svc = C.ConfirmService(stub)
    svc.warm_up()
    for tok in range(1, 7):                       # six windows for ONE item while the container warms
        svc.submit("item", tok, [b"j"], [0.0], ["q?"])
    t_end = time.monotonic() + 10
    got = []
    while len(got) < 6 and time.monotonic() < t_end:
        got += svc.poll(0.1)
    assert len(got) == 6 and sum(r is not None for _, r, _ in got) == 1
    assert len(stub.calls) == 2 and svc.calls == 1 and svc.skipped_superseded == 5   # warm-up + one real call
    assert [t for t, r, _ in got if r is not None] == [6]
    svc.submit("item", 7, [b"j"], [0.0], ["q?"])  # after the warm-up: straight to the worker
    out = []
    t_end = time.monotonic() + 5
    while not out and time.monotonic() < t_end:
        out = svc.poll(0.1)
    assert out[0][1]["queue_sec"] < 0.5
    q = svc.queue_summary()
    assert q["n"] == 2 and q["max"] >= q["p50"]
    svc.stop()


def test_jobs_for_the_same_window_go_in_one_call_and_others_newest_first():
    stub = C.StubConfirmer(default=0.7, answers={"b?": 0.1})
    gate = threading.Event()
    stub.gate = gate
    svc = C.ConfirmService(stub)
    svc.submit("w", 1, [b"j"], [0.0], ["a?"], window=(0.0, 4.0))     # blocks in the stub, so the rest queue up
    t_end = time.monotonic() + 3
    while not stub.calls and time.monotonic() < t_end:
        time.sleep(0.01)
    svc.submit("x", 2, [b"j"], [0.0], ["a?", "b?"], window=(1.0, 5.0))
    svc.submit("y", 3, [b"j"], [0.0], ["c?"], window=(1.0, 5.0))
    svc.submit("z", 4, [b"j"], [0.0], ["d?"], window=(2.0, 6.0))
    gate.set()
    got = []
    t_end = time.monotonic() + 5
    while len(got) < 4 and time.monotonic() < t_end:
        got += svc.poll(0.1)
    assert len(got) == 4 and svc.calls == 3
    assert [c["window"] for c in stub.calls] == [(0.0, 4.0), (2.0, 6.0), (1.0, 5.0)]       # newest window first
    assert stub.calls[2]["questions"] == ["c?", "a?", "b?"]
    byt = {t: r for t, r, _ in got}
    assert byt[2]["p_yes"] == [0.7, 0.1] and byt[3]["p_yes"] == [0.7] and byt[3]["batched"] == 2
    svc.stop()


def test_loop_superseded_job_is_not_sent():
    stub = C.StubConfirmer()
    svc = C.ConfirmService(stub)
    svc.is_live = lambda tok: tok != 1
    svc.submit(1, 1, [b"j"], [0.0], ["q?"])
    svc.submit(2, 2, [b"j"], [0.0], ["q?"])
    t_end = time.monotonic() + 3
    got = []
    while len(got) < 2 and time.monotonic() < t_end:
        got += svc.poll(0.1)
    assert len(stub.calls) == 1 and svc.skipped_superseded == 1
    svc.stop()


# ---------------------------------------------------------------------------------------------- T84: SAM identity keeper
class _SamModel:
    """Stand-in for Sam3Stepper: a step takes `delay_s` and returns the seed box moved right by 1 px per step."""

    def __init__(self, delay_s: float = 0.0, score: float = 0.9) -> None:
        self.delay_s, self.score = delay_s, score

    def open(self, box, size=None):
        return {"box": list(box), "n": 0, "size": size}

    def step(self, st, jpeg):
        time.sleep(self.delay_s)
        st["n"] += 1
        b = st["box"]
        return [b[0] + st["n"], b[1], b[2] + st["n"], b[3]], self.score


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        time.sleep(0.02)
    return cond()


def test_focus_start_box_round_trip_over_the_socket():
    rings = C.SessionRings()
    keeper = C.FocusKeeper(rings, C.ModelGate(), _SamModel(), period_s=0.05)
    s = _Srv(push_fn=lambda session, frames, announce: rings.push(session, frames), focus=keeper)
    be = C.WsConfirmer(url=s.url, token=TOKEN)
    keeper.start_thread()
    try:
        be.push([(0.0, b"a"), (0.25, b"b"), (0.5, b"c")])
        be.focus_start("P1", 0.5, [10, 10, 50, 90], size=(100, 100))
        assert _wait(lambda: be.focus_latest("P1") is not None)
        m = be.focus_latest("P1")
        assert m["box"][1] == 10 and m["box"][3] == 90 and m["box"][0] >= 11 and m["score"] == 0.9 and m["t"] == 0.5
        be.push([(1.0, b"d")])                                       # a newer frame: the next step is on it
        assert _wait(lambda: be.focus_latest("P1")["t"] == 1.0)
        assert be.focus_summary()["boxes_received"] >= 2 and keeper.stats()["sam_step_s"]["p50"] is not None
        be.focus_stop("P1")
        assert _wait(lambda: not keeper.active())
        assert be.focus_latest("P1") is None
    finally:
        keeper.stop_thread()
        be.close()
        s.stop()


def test_ws_ping_reply_says_whether_sam_is_served():
    """T89: the fast-path ping (answered by the socket loop) carries `sam`, true with a keeper and false without."""
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), _SamModel())
    s_on = _Srv(focus=keeper)
    s_off = _Srv()
    try:
        be_on = C.WsConfirmer(url=s_on.url, token=TOKEN)
        be_off = C.WsConfirmer(url=s_off.url, token=TOKEN)
        try:
            assert be_on._call({"op": "ping"}, (), 5.0).get("sam") is True and be_on.sam_available() is True
            assert be_off._call({"op": "ping"}, (), 5.0).get("sam") is False and be_off.sam_available() is False
            assert be_off._call({"op": "ping"}, (), 5.0)["ok"] is True
        finally:
            be_on.close()
            be_off.close()
    finally:
        s_on.stop()
        s_off.stop()


def test_focus_ops_are_errors_without_a_keeper_and_people_are_capped():
    with pytest.raises(ValueError, match="no SAM focus"):
        C.ws_dispatch({"op": "focus_start", "session": "s", "person": "P1", "t": 0, "box": [0, 0, 1, 1]}, b"",
                      lambda *a: {}, lambda *a: {}, lambda s: None)
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), _SamModel())
    for i in range(4):
        keeper.start("s", f"P{i + 1}", 0.0, [0, 0, 10, 10])
    with pytest.raises(ValueError, match="at most 4"):
        keeper.start("s", "P5", 0.0, [0, 0, 10, 10])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])                     # restarting a person is not a fifth
    with pytest.raises(ValueError, match="box"):
        keeper.start("s", "P1", 0.0, [5, 5, 5, 5])


def test_focus_seed_without_a_ring_frame_expires():
    now = [0.0]
    sent = []
    keeper = C.FocusKeeper(C.SessionRings(), C.ModelGate(), _SamModel(), seed_wait_s=3.0, clock=lambda: now[0])
    keeper.sink = sent.append
    keeper.start("s", "P1", 5.0, [0, 0, 10, 10])
    assert keeper.step_once() == 0 and keeper.active()
    now[0] = 3.5
    keeper.step_once()
    assert not keeper.active() and sent[0]["op"] == "focus_error" and keeper.stats()["expired"] == 1


def test_confirm_waits_at_most_about_one_sam_step():
    """A stub SAM step of 0.3 s every 0.02 s: a confirm that takes the gate is never held longer than one step."""
    rings = C.SessionRings()
    gate = C.ModelGate()
    keeper = C.FocusKeeper(rings, gate, _SamModel(delay_s=0.3), period_s=0.02)
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    rings.push("s", [(0.0, b"a")])
    keeper.start_thread()
    waits = []
    try:
        assert _wait(lambda: keeper.steps >= 1)
        for k in range(6):
            rings.push("s", [(1.0 + k, b"x")])                      # a new frame each time: SAM wants the gate again
            time.sleep(0.1)
            t0 = time.perf_counter()
            with gate:
                waits.append(time.perf_counter() - t0)
            time.sleep(0.05)
    finally:
        keeper.stop_thread()
    assert keeper.steps >= 3 and max(waits) < 0.3 + 0.25, waits
    assert keeper.stats()["sam_step_s"]["p50"] >= 0.3


def test_sam_steps_through_a_push_batch_but_never_on_a_frame_older_than_the_lag_cap():
    """T86 sb1: a 2 s push of 9 frames is stepped one period apart (not one box per push), starting no more than 1 s behind
    the newest frame; nothing new -> no step."""
    rings = C.SessionRings()
    keeper = C.FocusKeeper(rings, C.ModelGate(), _SamModel(), period_s=0.25)
    sent = []
    keeper.sink = sent.append
    rings.push("s", [(0.25 * i, b"f") for i in range(9)])           # 0.0 .. 2.0
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    assert keeper.step_once() == 1 and sent[-1]["t"] == 0.0         # the seed frame
    got = []
    while keeper.step_once():
        got.append(sent[-1]["t"])
    assert got == [1.0, 1.25, 1.5, 1.75, 2.0]                       # the 0.25..0.75 backlog is skipped, the rest in order
    assert sent[-1]["frame_wait_s"] is not None and sent[-1]["frame_wait_s"] >= 0.0
    rings.push("s", [(10.0, b"f")])
    keeper.step_once()
    assert sent[-1]["t"] == 10.0 and keeper.stats()["boxes_sent"] == len(sent) == keeper.steps


def test_sam_step_is_skipped_while_a_confirm_or_an_encode_is_pending():
    rings = C.SessionRings()
    gate = C.ModelGate()
    busy = [False]
    keeper = C.FocusKeeper(rings, gate, _SamModel(), period_s=0.5, busy=lambda: busy[0], held=H.OFF)      # T266: the lock path
    rings.push("s", [(0.0, b"f"), (1.0, b"f")])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    busy[0] = True                                                  # an announced window is waiting for the model
    assert keeper.step_once() == 0 and keeper.skipped_for_confirm == 1
    busy[0] = False
    with gate:                                                      # a confirm holds the model
        assert keeper.step_once() == 0 and keeper.skipped_for_confirm == 2
    assert keeper.step_once() == 1 and keeper.stats()["sam_skipped_for_confirm"] == 2


def test_window_evidence_busy_reports_pending_work():
    ev = C.WindowEvidence(C.SessionRings(), C.ModelGate(), lambda j, t: {})
    assert not ev.busy()
    ev.announce("s", (0.0, 2.0))
    assert ev.busy()


# ---------------------------------------------------------------------------------------------- T87: push lag with SAM on
def test_push_ack_stays_fast_while_a_sam_step_runs():
    """A stub SAM step of 0.3 s runs in its own thread: a push over the real WebSocket is acknowledged in under 0.1 s."""
    srv = _Srv()
    try:
        rings = C.SessionRings()
        keeper = C.FocusKeeper(rings, C.ModelGate(), _SamModel(delay_s=0.3), period_s=0.02)
        keeper.sink = lambda o: None
        keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
        rings.push("s", [(0.0, b"a")])
        keeper.start_thread()
        be = C.WsConfirmer(None, url=srv.url, token=TOKEN)
        try:
            be.push([(0.0, b"x")])                                  # connect first
            assert _wait(lambda: keeper.steps >= 1)
            for k in range(1, 6):
                rings.push("s", [(float(k), b"y")])                 # SAM keeps stepping meanwhile
                t0 = time.perf_counter()
                be.push([(float(k), b"x" * 5000)])
                assert time.perf_counter() - t0 < 0.1
        finally:
            be.close()
            keeper.stop_thread()
    finally:
        srv.stop()


def test_pipelined_pushes_keep_order_and_parts_are_recorded():
    got = []

    def slow(session, frames, announce):
        time.sleep(0.05)
        got.append([t for t, _ in frames])
        return {"ok": True}

    srv = _Srv(push_fn=slow)
    be = C.WsConfirmer(None, url=srv.url, token=TOKEN)
    try:
        be.push([(-1.0, bytes([0]))])
        futs = [be.push_async([(float(i), bytes([i]))]) for i in range(3)]
        for f in futs:
            f.result(5)
        assert got == [[-1.0], [0.0], [1.0], [2.0]]
        parts = be.push_parts_summary()
        assert parts["n"] == 4 and parts["srv_insert"]["p50"] >= 0.04 and parts["frames"]["p50"] == 1.0
    finally:
        be.close()
        srv.stop()


class _Futs:
    def __init__(self):
        from concurrent.futures import Future
        self.new, self.futs, self.sent = Future, [], []

    def push_async(self, frames, announce=None):
        self.sent.append(list(frames))
        f = self.new()
        self.futs.append(f)
        return f


def test_pusher_pipelines_up_to_three_and_keeps_frame_order():
    fx = _Futs()
    buf = DistinctBuf(0.0)
    cur = [0.0]
    buf.since = lambda after: [(0.25 * i, buf.frames[i]) for i in range(400) if after < 0.25 * i <= cur[0]]
    p = C.FramePusher(buf, lambda f: None, lambda: 0.0, resize=lambda j: j, push_async=fx.push_async, max_inflight=3)
    for k in range(1, 6):
        cur[0] = 0.25 * k
        p.push_once()
    assert len(fx.sent) == 3 and p._inflight == 3                   # the 4th and 5th wait for an ack
    fx.futs[0].set_result({})
    cur[0] = 2.0
    assert p.push_once() and len(fx.sent) == 4 and p.until == 0.25
    firsts = [s[0][0] for s in fx.sent]
    assert firsts == sorted(firsts) and fx.sent[3][0][0] > fx.sent[2][-1][0]            # no frame sent twice, in order
    for f in fx.futs[1:]:
        f.set_result({})
    assert p.until == 2.0 and p._inflight == 0


def test_pusher_drops_unsent_frames_older_than_max_behind_and_resends_after_failure():
    fx = _Futs()
    buf = DistinctBuf(0.0)
    buf.since = lambda after: [(0.25 * i, buf.frames[i]) for i in range(40) if 0.25 * i > after]
    p = C.FramePusher(buf, lambda f: None, lambda: 0.0, resize=lambda j: j, push_async=fx.push_async, max_inflight=3,
                      max_behind_s=1.0)
    assert p.push_once()
    # T348: kept frames inside keep_s (8.0 s) are retained even with max_behind_s=1.0; only frames older than keep_s drop.
    assert fx.sent[0][0][0] >= 9.75 - p.keep_s - 1e-9 and p.dropped == 40 - len(fx.sent[0])
    assert p.summary()["backlog_kept"] > 0
    fx.futs[0].set_exception(RuntimeError("down"))
    assert p.errors == 1 and p._inflight == 0 and p.sent_abs < fx.sent[0][0][0]          # the frames go again with the next push


# ---------------------------------------------------------------------------------------------- T94: one session, all people
class _GroupModel:
    """Stand-in for Sam3Stepper's group API: `open_group` / `step_group`; a seeds dict restarts, boxes move 1 px per step."""

    def __init__(self) -> None:
        self.opened, self.restarts, self.forwards = 0, [], 0

    def open_group(self, size=None):
        self.opened += 1
        return {"boxes": {}}

    def step_group(self, g, jpeg, seeds=None):
        self.forwards += 1
        if seeds:
            self.restarts.append(dict(seeds))
            g["boxes"] = {p: list(b) for p, b in seeds.items()}
        else:
            g["boxes"] = {p: [b[0] + 1, b[1], b[2] + 1, b[3]] for p, b in g["boxes"].items()}
        return {p: (list(b), 0.9) for p, b in g["boxes"].items()}


def test_group_model_steps_all_people_in_one_forward_and_restarts_on_add_and_remove():
    rings, model, got = C.SessionRings(), _GroupModel(), []
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25)
    keeper.sink = got.append
    rings.push("s", [(0.0, b"a"), (0.25, b"b"), (0.5, b"c"), (0.75, b"d")])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    keeper.start("s", "P2", 0.0, [50, 0, 60, 10])
    assert keeper.step_once() == 1 and model.forwards == 1                      # both seeded in ONE forward
    assert model.restarts == [{"P1": [0, 0, 10, 10], "P2": [50, 0, 60, 10]}]
    assert sorted(m["person"] for m in got) == ["P1", "P2"] and {m["t"] for m in got} == {0.0}
    assert keeper.step_once() == 1 and model.forwards == 2 and len(model.restarts) == 1      # continues, no restart
    assert [m["box"][0] for m in got[2:]] == [1.0, 51.0]
    keeper.start("s", "P3", 0.75, [100, 0, 110, 10])                            # add: restart with the others' latest boxes
    assert keeper.step_once() == 1
    assert sorted(model.restarts[-1]) == ["P1", "P2", "P3"]
    assert model.restarts[-1]["P1"] == [1.0, 0.0, 11.0, 10.0] and model.restarts[-1]["P3"] == [100.0, 0.0, 110.0, 10.0]
    keeper.stop("s", "P2")                                                      # remove: restart without it
    rings.push("s", [(1.0, b"e")])
    assert keeper.step_once() == 1
    assert sorted(model.restarts[-1]) == ["P1", "P3"] and keeper.steps == 4
    assert keeper.stats()["boxes_sent"] == len(got)


def test_group_model_keeps_the_yield_to_confirm_rule_and_the_people_cap():
    rings, model = C.SessionRings(), _GroupModel()
    busy = [True]
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25, busy=lambda: busy[0], max_people=2,
                           held=H.OFF)      # T266: the lock path (C-47 off)
    rings.push("s", [(0.0, b"a")])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    keeper.start("s", "P2", 0.0, [50, 0, 60, 10])
    with pytest.raises(ValueError, match="at most 2"):
        keeper.start("s", "P3", 0.0, [1, 1, 5, 5])
    assert keeper.step_once() == 0 and keeper.skipped_for_confirm == 1 and model.forwards == 0
    busy[0] = False
    assert keeper.step_once() == 1 and model.forwards == 1


def test_group_restart_on_a_late_seed_frame_seeds_the_others_with_their_box_at_that_frame():
    rings, model, got = C.SessionRings(), _GroupModel(), []
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25)
    keeper.sink = got.append
    rings.push("s", [(0.0, b"a"), (0.25, b"b"), (0.5, b"c"), (0.75, b"d")])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    for _ in range(4):
        keeper.step_once()                                  # P1 boxes at t 0, .25, .5, .75 -> x0 0, 1, 2, 3
    n = len(got)
    keeper.start("s", "P2", 0.25, [50, 0, 60, 10])          # the user's box is from t=0.25, the group is already at 0.75
    assert keeper.step_once() == 1
    assert model.restarts[-1]["P1"] == [1.0, 0.0, 11.0, 10.0]      # P1's box at 0.25, not its latest (x0 3)
    assert [m["person"] for m in got[n:]] == ["P2"]                 # P1 is already ahead of that frame: no old box re-sent
    assert keeper.stats()["restarts"] == 2


def test_seed_with_an_old_time_starts_on_that_ring_frame_not_the_newest_then_catches_up_forward():
    rings, model, got = C.SessionRings(), _GroupModel(), []
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25)
    keeper.sink = got.append
    rings.push("s", [(0.25 * i, b"f" + bytes([i])) for i in range(13)])      # 0 .. 3 s, newest is 3.0
    keeper.start("s", "P1", 0.5, [0, 0, 10, 10])                      # the box was drawn on the frame at 0.5 s
    assert keeper.step_once() == 1
    assert got[0]["t"] == 0.5 and model.restarts == [{"P1": [0, 0, 10, 10]}]
    assert keeper.step_once() == 1 and got[1]["t"] > 0.5              # forward in time, never back


# ---------------------------------------------------------------------------------------------- T121: session release
def _live_server_state(max_sessions=4, clock=None):
    """Rings, evidence cache, SAM keeper (group stub) and a SessionManager over them; `freed` counts `after()` calls."""
    rings, model, freed = C.SessionRings(max_sessions=99), _GroupModel(), []
    ev = C.WindowEvidence(rings, C.ModelGate(), lambda j, t: {"ev": object()})
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25)
    kw = {} if clock is None else {"clock": clock}
    mgr = C.SessionManager(rings, ev, keeper, max_sessions=max_sessions, after=lambda: freed.append(1), **kw)
    return rings, ev, keeper, mgr, freed


def _fill(rings, ev, keeper, mgr, s):
    mgr.touch(s)
    rings.push(s, [(0.0, b"a"), (0.25, b"b")])
    ev.cache[(s, 0.0, 0.25)] = {"ev": object()}
    keeper.start(s, "P1", 0.0, [0, 0, 10, 10])
    keeper.start(s, "P2", 0.0, [50, 0, 60, 10])
    assert keeper.step_once() >= 1


def _holds(rings, ev, keeper, s):
    return (rings.span(s) is not None, any(k[0] == s for k in ev.cache), s in keeper._g,
            any(k[0] == s for k in keeper.active()), s in rings._recv)


def test_release_drops_the_sam_group_cached_evidence_and_ring_of_that_session_only():
    rings, ev, keeper, mgr, freed = _live_server_state()
    _fill(rings, ev, keeper, mgr, "a")
    _fill(rings, ev, keeper, mgr, "b")
    assert all(_holds(rings, ev, keeper, "a"))
    keeper.stop("a", "P1")
    keeper.stop("a", "P2")                                  # the last person stopped: the group state goes with it
    assert "a" not in keeper._g
    _fill(rings, ev, keeper, mgr, "a")
    out = mgr.release("a")
    assert out == {"known": True, "focus": 2, "evidence": 1, "ring": True} and freed == [1]
    assert not any(_holds(rings, ev, keeper, "a"))          # SAM people, group (inference session), evidence, ring, receive times
    assert all(_holds(rings, ev, keeper, "b")) and mgr.live() == ["b"]


def test_closing_the_socket_releases_what_focus_stop_alone_left_behind():
    """Before T121 the close handler only stopped the people: `_g[session]` (the SAM inference session) stayed."""
    rings, ev, keeper, mgr, _ = _live_server_state()
    _fill(rings, ev, keeper, mgr, "a")
    for key in keeper.active():
        keeper._p.pop(key)                                  # the pre-T121 stop: people gone, group state kept
    assert "a" in keeper._g
    mgr.release("a")
    assert "a" not in keeper._g and rings.span("a") is None


def test_session_cap_releases_the_least_recently_used_session_first():
    now = [0.0]
    rings, ev, keeper, mgr, freed = _live_server_state(max_sessions=2, clock=lambda: now[0])
    for i, s in enumerate(("a", "b")):
        now[0] = float(i)
        _fill(rings, ev, keeper, mgr, s)
    now[0] = 5.0
    mgr.touch("a")                                          # a is now newer than b: b is the oldest idle one
    now[0] = 6.0
    assert mgr.touch("c") == ["b"]
    assert not any(_holds(rings, ev, keeper, "b")) and mgr.live() == ["a", "c"] and mgr.evicted == 1
    assert all(_holds(rings, ev, keeper, "a")) and len(freed) == 1
    assert mgr.touch("a") == [] and mgr.touch(None) == []   # a known session never evicts


def test_lease_expiry_releases_every_session_and_still_lowers_the_floor():
    now, lowered = [0.0], []
    rings, ev, keeper, mgr, _ = _live_server_state()
    _fill(rings, ev, keeper, mgr, "a")
    _fill(rings, ev, keeper, mgr, "b")
    g = C.LeaseGuard(lambda: lowered.append(1), lease_s=10.0, clock=lambda: now[0], on_expire=mgr.release_all)
    now[0] = 5.0
    assert g.check() is False and mgr.live() == ["a", "b"]
    now[0] = 11.0
    assert g.check() is True and lowered == [1]
    assert mgr.live() == [] and not any(_holds(rings, ev, keeper, "a")) and not any(_holds(rings, ev, keeper, "b"))
    assert keeper.sessions() == set()

    def boom():
        raise RuntimeError("x")
    g2 = C.LeaseGuard(lambda: lowered.append(2), lease_s=1.0, clock=lambda: now[0], on_expire=boom)
    now[0] = 20.0
    assert g2.check() is True and lowered == [1, 2] and "on_expire" in g2.error


def test_ws_close_and_a_new_session_id_release_the_old_session():
    from fastapi.testclient import TestClient
    rings, ev, keeper, mgr, _ = _live_server_state()
    app = C.make_ws_app(TOKEN, lambda sess, fr, an: rings.push(sess, fr), lambda *a: {"p_yes": []}, lambda x: None,
                        focus=keeper, sessions=mgr)
    with TestClient(app) as tc:
        with tc.websocket_connect("/ws") as ws:
            ws.send_bytes(C.pack_msg({"op": "auth", "token": TOKEN}))
            ws.receive_text()
            ws.send_bytes(C.pack_msg({"op": "push", "id": 1, "session": "old", "times": [0.0], "sizes": [1]}, [b"x"]))
            assert ws.receive_json()["ok"] and rings.span("old") is not None
            ws.send_bytes(C.pack_msg({"op": "push", "id": 2, "session": "new", "times": [0.0], "sizes": [1]}, [b"x"]))
            assert ws.receive_json()["ok"]
            assert rings.span("old") is None and rings.span("new") is not None       # replaced on the same socket
            keeper.start("new", "P1", 0.0, [0, 0, 10, 10])
            keeper.step_once()
            assert "new" in keeper._g
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if rings.span("new") is None and "new" not in keeper._g and mgr.live() == []:
                break
            time.sleep(0.01)
    assert rings.span("new") is None and "new" not in keeper._g and mgr.live() == []
