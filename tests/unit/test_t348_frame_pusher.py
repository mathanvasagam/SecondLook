"""T348: FramePusher keeps check-window frames, ack watermark `until` only passes acknowledged frames, and `_det_sub` is bounded.

Ported from logs/audit_verify/F20/test_f20.py, logs/audit_verify/F20/test_f20_recheck.py, F22.1d, and F31.3f.
"""
import itertools
from concurrent.futures import Future

import pytest
from test_watch import FakeClock, Stub, WatchCfg, js

from secondlook.watch import confirm as C
from secondlook.watch.loop import DET_MARGIN_S, WatchLoop


class _SimBuf:
    """Kept frames every 0.3 s over 12 s (40 frames); `now` is driven by the simulation."""

    def __init__(self, dt: float = 0.3, n: int = 40) -> None:
        self.ts = [round(i * dt, 3) for i in range(n)]
        self.now = 0.0

    def since(self, t: float) -> list[tuple[float, bytes]]:
        return [(x, b"j%d" % i) for i, x in enumerate(self.ts) if t < x <= self.now]


def _latency_profile(stall=(5.0, 6.5), base_s: float = 2.6, stall_s: float = 7.0):
    return lambda t: stall_s if stall[0] <= t < stall[1] else base_s


def _in_order_latency(base_s: float, stall_s: float, stall=(5.0, 6.5)):
    last = [0.0]

    def lat(t: float) -> float:
        d = stall_s if stall[0] <= t < stall[1] else base_s
        ack = max(last[0], t + d)
        last[0] = ack
        return ack - t

    return lat


def _simulate(max_behind_s: float | None, latency=None, period_s: float = 0.25, max_inflight: int = 3,
              horizon: float = 30.0, ends=(4.0, 6.0, 8.0, 10.0, 11.0), all_acked: bool = True):
    """Real FramePusher + real SessionRings + real AttribService."""
    if latency is None:
        latency = _latency_profile()
    rings = C.SessionRings()
    buf = _SimBuf()
    due: list = []

    def push_async(frames, **kw):
        fut = Future()
        due.append((buf.now + latency(buf.now), fut, frames))
        return fut

    pu = C.FramePusher(buf, None, lambda: 0.0, resize=lambda j: j, period_s=period_s, push_async=push_async,
                       max_inflight=max_inflight, max_behind_s=max_behind_s)
    svc = C.AttribService(rings, C.ModelGate(), score=lambda *a, **k: {"P1": 0.5})
    res, todo = {}, list(ends)
    t, next_push = 0.0, 0.0
    while t <= horizon and todo:
        buf.now = t
        for item in sorted([d for d in due if d[0] <= t + 1e-9], key=lambda d: d[0]):
            due.remove(item)
            rings.push("s", item[2])
            item[1].set_result({"ok": True})

        def ready(need: float) -> bool:
            if pu.until is None or pu.until < need - 1e-6:
                return False
            return not all_acked or not any(fr and fr[0][0] <= need for _, _, fr in due)

        while todo and ready(min(todo[0] + DET_MARGIN_S, buf.ts[-1])):
            e = todo.pop(0)
            track = [[x, 0, 0, 10, 10] for x in buf.ts if x <= e]
            r = svc.run("s", {"t_end": e, "phrase": "talks", "people": {"P1": track}, "size": [640, 360]})
            res[e] = r.get("error")
        if t + 1e-9 >= next_push:
            pu.push_once(None)
            next_push += period_s
        t = round(t + 0.05, 3)
    ts = rings._r["s"][0]
    return pu, res, ts


def _gaps(ts: list[float]) -> list[tuple[float, float]]:
    return [(round(a, 2), round(b, 2)) for a, b in itertools.pairwise(ts) if b - a > 2 * C.RING_TOL_S]


# ---------------------------------------------------------------------------- F20.3 controls & defect tests
def test_control_no_max_behind_keeps_every_frame():
    pu, res, ts = _simulate(None)
    assert pu.dropped == 0 and _gaps(ts) == []
    assert len(res) == 5 and all(v is None for v in res.values()), res


def test_control_no_stall_no_miss():
    _pu, res, ts = _simulate(1.0, latency=lambda t: 2.6)
    assert _gaps(ts) == []
    assert len(res) == 5 and all(v is None for v in res.values()), res


def test_f20_stall_7s_no_hole_no_ring_miss():
    pu, res, ts = _simulate(1.0)
    assert pu.dropped == 0, f"dropped {pu.dropped}"
    assert _gaps(ts) == [], f"holes > 2*RING_TOL_S: {_gaps(ts)}"
    assert len(res) == 5 and all(v is None for v in res.values()), res


@pytest.mark.parametrize("name,lat_args", [
    ("stall_to_sec_max_4.23", (2.6, 4.23)),
    ("audit_1.5s_stall", (2.6, 4.1)),
    ("stall_7s_in_order", (2.6, 7.0)),
])
def test_f20_recheck_in_order_stalls(name, lat_args):
    pu, res, ts = _simulate(1.0, latency=_in_order_latency(*lat_args))
    assert pu.dropped == 0, f"{name}: dropped {pu.dropped}"
    assert _gaps(ts) == [], f"{name}: holes {_gaps(ts)}"
    assert len(res) == 5 and all(v is None for v in res.values()), f"{name}: {res}"


# ---------------------------------------------------------------------------- out-of-order acks & `until`
def test_out_of_order_acks_in_sim_no_ring_miss():
    pu, res, _ts = _simulate(None, all_acked=False)
    assert pu.dropped == 0 and len(res) == 5 and all(v is None for v in res.values()), res


def test_until_stays_below_unacked_inflight_frame():
    futs: list[Future] = []
    sent: list[list[tuple[float, bytes]]] = []

    def push_async(frames, announce=None):
        sent.append(list(frames))
        f = Future()
        futs.append(f)
        return f

    class _Buf:
        def __init__(self):
            self.frames = [(0.25 * i, b"f%d" % i) for i in range(1, 7)]
            self.n = 2

        def since(self, after):
            return [(t, j) for t, j in self.frames[:self.n] if t > after]

    buf = _Buf()
    pu = C.FramePusher(buf, lambda f: None, lambda: 0.0, resize=lambda j: j, push_async=push_async, max_inflight=3)
    assert pu.push_once()   # push 0: [0.25, 0.5]
    buf.n = 4
    assert pu.push_once()   # push 1: [0.75, 1.0]
    buf.n = 6
    assert pu.push_once()   # push 2: [1.25, 1.5]
    assert len(futs) == 3

    # Ack push 2 out of order while push 0 and push 1 are still in flight
    futs[2].set_result({})
    assert pu.until is None

    # Ack push 0: push 1 (starting at 0.75) is still in flight, so until must stay below 0.75
    futs[0].set_result({})
    assert pu.until == 0.5

    # Ack push 1: now all pushes up to 1.5 are acked
    futs[1].set_result({})
    assert pu.until == 1.5


# ---------------------------------------------------------------------------- SAM path shedding & counters
def test_sam_path_sheds_non_kept_frames_and_reports_backlog_kept():
    futs: list[Future] = []
    sent: list[tuple[list[tuple[float, bytes]], list[bool] | None]] = []

    def push_async(frames, announce=None, keep=None):
        sent.append((list(frames), keep))
        f = Future()
        futs.append(f)
        return f

    class _EveryBuf:
        def since_all(self, after):
            # 10 s at 0.25 s; kept every 1.0 s (i % 4 == 0)
            return [(0.25 * i, b"x", i % 4 == 0) for i in range(40) if 0.25 * i > after]

    pu = C.FramePusher(_EveryBuf(), lambda f: None, lambda: 0.0, resize=lambda j: j,
                       push_async=push_async, max_inflight=3, max_behind_s=1.0, every=True)
    assert pu.push_once()
    frames, keep_flags = sent[0]
    assert keep_flags is not None
    kept_ts = [t for (t, _), k in zip(frames, keep_flags) if k]
    non_kept_ts = [t for (t, _), k in zip(frames, keep_flags) if not k]
    # Kept frames cover the 8.0 s keep_s window (ref=9.0 -> >= 1.0), non-kept frames are shed beyond 1.0 s (>= 8.0)
    assert min(kept_ts) == pytest.approx(1.0)
    assert min(non_kept_ts) >= 8.0 - 1e-9
    s = pu.summary()
    assert s["backlog_drops"] > 0 and s["backlog_kept"] == sum(1 for t in kept_ts if t < 8.0)


# ---------------------------------------------------------------------------- F31.3f reproducer
def test_B_frame_pusher_keeps_frames_of_a_stalled_link():
    futs: list[Future] = []
    sent: list[list[tuple[float, bytes]]] = []

    def push_async(frames, announce=None):
        sent.append(list(frames))
        f = Future()
        futs.append(f)
        return f

    class _Buf:
        def __init__(self):
            self.all = [(0.25 * i, b"f%d" % i) for i in range(1, 14)]  # 13 frames over 3.25 s
            self.n = 3

        def since(self, after):
            return [(t, j) for t, j in self.all[:self.n] if t > after]

    buf = _Buf()
    pu = C.FramePusher(buf, lambda f: None, lambda: 0.0, resize=lambda j: j,
                       push_async=push_async, max_inflight=3, max_behind_s=1.0)
    for k in range(1, 4):
        buf.n = k
        assert pu.push_once()
    assert pu._inflight == 3
    # 2.5 s of new frames arrive while 3 pushes are in flight
    buf.n = 13
    assert not pu.push_once()
    for f in futs[:3]:
        f.set_result({})
    assert pu.push_once()
    futs[3].set_result({})
    total_sent = sum(len(s) for s in sent)
    assert pu.dropped == 0 and total_sent == 13, (pu.dropped, total_sent)


# ---------------------------------------------------------------------------- F22.1d _det_sub bounded
def test_det_sub_bounded_over_10000_submits():
    class _Buf:
        first_t = 0.0

        def pick(self, times):
            return [b"f" for _ in times]

        def latest(self):
            return b"f"

        def last_time(self):
            return 10.0

        def kept_gap(self):
            return 0.25

    clock = FakeClock()
    plans = {"watch: p": js("replace", [("p", "Is someone talking?")])}
    st = Stub(clock, plans)
    loop = WatchLoop(st, clock, _Buf(), lambda e: None, WatchCfg(), deterministic=True)
    for _ in range(10000):
        loop.submit("watch: p")
        loop._apply_pending()
    assert loop._det_done == 10000
    assert len(loop._det_sub) <= 10, f"_det_sub grew unbounded: {len(loop._det_sub)}"
