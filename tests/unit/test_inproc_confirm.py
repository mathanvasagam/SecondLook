"""T171: the in-process confirmer, the GPU lock's queue waits and the gated proposer (secondlook.watch.confirm). No GPU, no Modal."""
import ast
import pathlib
import sys
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L
from secondlook.watch import confirm as C


def _stack():
    gate = C.ModelGate(C.GateWaits())
    return L.FakeStack(gate)


def _frames(t0=0.0, n=8, step=0.1):
    return [(t0 + k * step, bytes([k])) for k in range(n)]


# ---------------------------------------------------------------- queue waits

def test_gate_waits_summary_and_line():
    w = C.GateWaits(keep=3)
    assert w.line().endswith("none yet")
    for s in (0.1, 0.2, 0.3, 0.4):
        w.record("confirm", s)
    d = w.summary()["confirm"]
    assert d["n"] == 4 and d["max"] == 0.4 and d["p50"] == pytest.approx(0.3)      # the newest 3 are kept, n counts all
    assert "confirm n=4" in w.line() and "max=400 ms" in w.line()


def test_gate_records_a_wait_under_the_stage_of_the_thread():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    with gate.stage("proposer"), gate:
        pass
    with gate:
        pass
    assert set(waits.summary()) == {"proposer", "confirm"}
    stop = threading.Event()
    with gate.stage("person_check"):
        assert gate.acquire_speculative(stop)
    gate.release_speculative()
    assert waits.summary()["person_check"]["n"] == 1
    assert gate.acquire_speculative(stop)           # no stage: "background"
    gate.release_speculative()
    assert "background" in waits.summary()


def test_a_waiting_call_records_its_queue_time():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    started = threading.Event()

    def holder():
        with gate:
            started.set()
            time.sleep(0.15)
    t = threading.Thread(target=holder)
    t.start()
    started.wait()
    with gate.stage("proposer"), gate:
        pass
    t.join()
    assert waits.summary()["proposer"]["max"] >= 0.1


def test_the_gate_without_waits_is_the_old_gate():
    gate = C.ModelGate()
    with gate:
        assert gate.waiting == 0
    assert gate.waits is None


# ---------------------------------------------------------------- gated proposer

class _Inner:
    def __init__(self, gate):
        self.gate, self.held = gate, []

    def plan(self, instruction, current):
        self.held.append(self.gate._lock.locked())
        return "p"

    def score_yes(self, frames, question):
        self.held.append(self.gate._lock.locked())
        return 0.1, 0.2

    other = 7

    def helper(self):
        return self.gate._lock.locked()


def test_gated_backend_holds_the_lock_for_model_calls_only():
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    inner = _Inner(gate)
    g = C.GatedBackend(inner, gate)
    assert hasattr(g, "plan") and g.other == 7 and g.helper() is False
    assert g.plan("x", []) == "p" and g.score_yes([], "q") == (0.1, 0.2)
    assert inner.held == [True, True] and waits.summary()["proposer"]["n"] == 2
    assert gate._lock.locked() is False


def test_gated_backend_releases_the_lock_on_an_error():
    gate = C.ModelGate()

    class Bad:
        def score_yes(self, f, q):
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        C.GatedBackend(Bad(), gate).score_yes([], "q")
    assert gate._lock.locked() is False


# ---------------------------------------------------------------- InprocConfirmer

def test_inproc_push_confirm_attrib_and_heartbeat_go_through_ws_dispatch():
    s = _stack()
    c = C.InprocConfirmer(s)
    try:
        c.push(_frames(), announce=(0.0, 0.7))
        assert s.pushes == 1 and s.rings.span(c.session) == pytest.approx((0.0, 0.7))
        res = c.confirm(None, None, ["q1", "q2"], window=(0.0, 0.7))
        assert res["p_yes"] == [0.9, 0.9] and res["transport"] == "inproc" and "client_sec" in res
        assert c.attrib(0.7, "is moving", {"P1": [[0.0, 1, 1, 2, 2]]})["p_yes"] == {"P1": 0.9}
        c.heartbeat()
        assert c.attrib_state == "ready" and c.sam_ok is False and c.ping_secs
        assert c.echo(b"abc") == 3
        assert c.session in s.sessions.live()
        assert {"push", "confirm", "attrib", "ping"} <= set(c.split_summary())
        assert set(s.model_lock.waits.summary()) >= {"confirm", "person_check"}
    finally:
        c.close()
    assert s.sessions.live() == [] and s.rings.span(c.session) is None      # the sessions of this client are released


def test_inproc_confirm_with_frames_resizes_like_the_ws_client(monkeypatch):
    s = _stack()
    seen = {}
    monkeypatch.setattr(s, "confirm", lambda jpegs, times, qs, *a: seen.update(n=len(jpegs), times=times) or {"p_yes": [0.5]})
    monkeypatch.setattr(C, "resize_jpeg", lambda j, **k: j)
    c = C.InprocConfirmer(s)
    try:
        assert c.confirm([b"a", b"b"], [0.0, 1.0], ["q"])["p_yes"] == [0.5]
    finally:
        c.close()
    assert seen == {"n": 2, "times": [0.0, 1.0]}


def test_inproc_push_async_returns_a_future_and_keeps_call_order():
    s = _stack()
    got = []
    s.push = lambda session, frames, announce: got.append(frames[0][0]) or {}
    c = C.InprocConfirmer(s)
    try:
        futs = [c.push_async([(float(k), b"x")]) for k in range(5)]
        for f in futs:
            f.result(5)
        assert got == [0.0, 1.0, 2.0, 3.0, 4.0]
    finally:
        c.close()


def test_inproc_errors_are_the_servers_and_there_is_no_fallback():
    s = _stack()
    s.attrib = None
    c = C.InprocConfirmer(s)
    try:
        with pytest.raises(ValueError, match="attrib is off"):
            c.attrib(1.0, "p", {"P1": [[0, 1, 1, 2, 2]]})
        c.heartbeat()
        assert c.attrib_state == "off" and c.fallbacks == 0
    finally:
        c.close()


def test_inproc_attrib_times_out_like_the_socket():
    s = _stack()

    class Slow:
        status = "ready"

        def run(self, session, hdr):
            time.sleep(0.5)
            return {"p_yes": {}}
    s.attrib = Slow()
    c = C.InprocConfirmer(s)
    try:
        with pytest.raises(TimeoutError):
            c.attrib(1.0, "p", {"P1": [[0, 1, 1, 2, 2]]}, timeout=0.05)
    finally:
        c.close()


def test_inproc_focus_boxes_come_back_through_the_sink():
    s = _stack()
    s.focus = type("F", (), {"sink": None, "active": lambda self: [], "stop": lambda self, *k: None})()
    c = C.InprocConfirmer(s)
    assert s.focus.sink == c._sink
    s.focus.sink({"op": "focus_box", "person": "P1", "t": 1.0, "box": [1, 2, 3, 4], "score": 0.9})
    assert c.focus_latest("P1")["box"] == [1.0, 2.0, 3.0, 4.0] and c.focus_summary()["boxes_received"] == 1
    s.focus.sink({"op": "focus_error", "person": "P1", "error": "x"})
    assert c.focus_error == "P1: x"
    c.close()
    assert s.focus.sink is None


def test_a_closed_inproc_confirmer_refuses_calls_and_closes_twice():
    c = C.InprocConfirmer(_stack())
    c.close()
    c.close()
    with pytest.raises(ConnectionError):
        c.heartbeat()


# ---------------------------------------------------------------- the deployed service uses the shared loader

def test_the_confirmer_class_loads_through_confirm_stack_and_the_wiring_can_be_skipped():
    src = (ROOT / "scripts" / "modal_vjlm_confirm.py").read_text()
    tree = ast.parse(src)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    assert "ConfirmStack" in classes
    load = next(f for f in next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Confirmer").body
                if isinstance(f, ast.FunctionDef) and f.name == "load")
    assert "ConfirmStack(" in ast.get_source_segment(src, load) and len(load.body) <= 3
    assert "if modal is not None and not INPROC_IMPORT:" in src
    stack = {f.name for f in classes["ConfirmStack"].body if isinstance(f, ast.FunctionDef)}
    assert {"__init__", "_warm_up", "push", "confirm", "close"} <= stack


# ---------------------------------------------------------------- T246: person checks (C-42, C-52), labels (C-50), hub (C-27), stages (C-53)
class Recorder:
    """An attribution score that records what it is given; every person 0.9."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls, self.delay_s = [], delay_s

    def __call__(self, jpegs, times, people, size, phrase):
        self.calls.append({"jpegs": list(jpegs), "times": list(times), "people": {k: [list(r) for r in v] for k, v in people.items()}})
        time.sleep(self.delay_s)
        return {p: 0.9 for p in people}


def ring_4s():
    rings = C.SessionRings()
    rings.push("s", [(round(k * 0.1, 3), b"f%d" % k) for k in range(41)])      # 0.0 .. 4.0 s, 10 per second
    return rings


def track(t0: float, t1: float, box=(10, 10, 50, 90)):
    n = round((t1 - t0) / 0.1)
    return [[round(t0 + k * 0.1, 3), *box] for k in range(n + 1)]


def hdr(people, **kw):
    return {"t_end": 4.0, "phrase": "drinks", "people": people, **kw}


def test_person_check_crops_only_frames_the_track_covers_when_switched_on():
    """C-42: a person whose track holds only the last 2 s of the window: with the switch every frame before uses the nearest covered
    frame (its pixels and its box); off (the default) all 8 frames are cropped at the box nearest in time, as before."""
    score = Recorder()
    off = C.AttribService(ring_4s(), C.ModelGate(), score)
    assert off.gap_crops is False
    off.run("s", hdr({"P1": track(2.0, 4.0)}))
    times = score.calls[-1]["times"]
    assert len(set(times)) == 8 and score.calls[-1]["people"]["P1"] == track(2.0, 4.0)
    on = C.AttribService(ring_4s(), C.ModelGate(), score, gap_crops=True)
    res = on.run("s", hdr({"P1": track(2.0, 4.0)}))
    call = score.calls[-1]
    covered = [t for t in times if t >= 2.0 - C.ATTRIB_BOX_GAP_S]
    assert len(call["times"]) == 8 and set(call["times"]) == set(covered) and len(covered) >= C.ATTRIB_MIN_COVERED
    assert call["times"][:8 - len(covered)] == [covered[0]] * (8 - len(covered))      # the early frames: the first covered one
    assert call["jpegs"][0] == call["jpegs"][8 - len(covered)]
    assert [r[0] for r in call["people"]["P1"]] == covered and res["p_yes"] == {"P1": 0.9} and "skipped" not in res


def test_person_check_with_too_short_a_track_is_not_made():
    score = Recorder()
    on = C.AttribService(ring_4s(), C.ModelGate(), score, gap_crops=True)
    assert on.run("s", hdr({"P1": track(3.0, 4.0)})) == {"error": "track_short", "skipped": ["P1"]}
    assert score.calls == []
    on.batched = True
    res = on.run("s", hdr({"P1": track(0.0, 4.0), "P2": track(3.2, 4.0)}))
    assert res["p_yes"] == {"P1": 0.9} and res["skipped"] == ["P2"] and list(score.calls[-1]["people"]) == ["P1"]
    assert C.covered_frames(track(3.0, 4.0), [0.0, 2.5, 2.3, 4.0]) == [1, 3]
    with pytest.raises(RuntimeError, match="track_short"):      # the client: an error, so the caller falls back (no alert)
        s = _stack()
        s.attrib = C.AttribService(s.rings, s.model_lock, score, gap_crops=True)
        c = C.InprocConfirmer(s)
        try:
            c.push([(round(k * 0.1, 3), b"f") for k in range(41)])
            c.attrib(4.0, "drinks", {"P1": track(3.0, 4.0)})
        finally:
            c.close()


def test_the_switch_is_off_by_default_and_checked():
    import importlib
    import os
    os.environ.setdefault("LV_MODAL_GPU_OK", "1")
    mv = importlib.import_module("modal_vjlm_confirm")
    assert mv.attrib_gap_crops({}) is False and mv.attrib_gap_crops({"LV_ATTRIB_GAP_CROPS": "1"}) is True
    with pytest.raises(ValueError):
        mv.attrib_gap_crops({"LV_ATTRIB_GAP_CROPS": "yes"})


def test_an_expired_person_check_is_dropped_not_computed():
    """C-52: the deadline counts from the job's arrival; a job that waited in the queue past it is not computed."""
    score = Recorder()
    svc = C.AttribService(ring_4s(), C.ModelGate(), score)
    assert svc.run("s", hdr({"P1": track(0.0, 4.0)}, recv_s=time.monotonic() - 10.0)) == {"error": "expired"}
    assert score.calls == [] and svc.expired == 1
    assert "p_yes" in svc.run("s", hdr({"P1": track(0.0, 4.0)}, recv_s=time.monotonic()))
    assert C.ATTRIB_WAIT_S < C.ATTRIB_TIMEOUT_S      # the client waits longer than the server


def test_queued_checks_behind_a_lock_stall_expire_in_the_in_process_pool():
    s = _stack()
    score = Recorder()
    s.attrib = C.AttribService(s.rings, s.model_lock, score)
    c = C.InprocConfirmer(s)
    holder = threading.Event()
    release = threading.Event()

    def hold():
        with s.model_lock:
            holder.set()
            release.wait(5)
    th = threading.Thread(target=hold, daemon=True)
    try:
        c.push([(round(k * 0.1, 3), b"f") for k in range(41)])
        th.start()
        assert holder.wait(2)
        h = {"op": "attrib", "t_end": 4.0, "phrase": "drinks", "people": {"P1": track(0.0, 4.0)}, "max_wait_s": 0.2}
        first, second = c._submit(h), c._submit(h)
        assert first.result(5) == {"error": "busy"}           # waited 0.2 s for the lock
        assert second.result(5) == {"error": "expired"}       # it sat 0.2 s behind the first: dropped at once
        assert score.calls == []
    finally:
        release.set()
        th.join(2)
        c.close()


def test_the_client_sends_the_deadline_and_the_pool_the_arrival_time():
    s = _stack()
    seen = []

    class Rec:
        status = "ready"

        def run(self, session, h):
            seen.append(h)
            return {"p_yes": {"P1": 0.5}}
    s.attrib = Rec()
    c = C.InprocConfirmer(s)
    try:
        c.attrib(1.0, "p", {"P1": [[0, 1, 1, 2, 2]]})
    finally:
        c.close()
    assert seen[0]["max_wait_s"] == C.ATTRIB_WAIT_S and seen[0]["recv_s"] <= time.monotonic()


def test_a_label_given_again_does_not_inherit_the_old_boxes():
    """C-50: remove P1 and select another person: the new P1 gets none of the old person's SAM boxes (history or in flight)."""
    s = _stack()
    s.focus = type("F", (), {"sink": None, "active": lambda self: [], "stop": lambda self, *k: {"ok": True},
                             "start": lambda self, *k: {"ok": True}})()
    c = C.InprocConfirmer(s)
    try:
        def box(t):
            s.focus.sink({"op": "focus_box", "person": "P1", "t": t, "box": [1, 2, 3, 4], "score": 0.9})
        box(5.0)
        assert len(c.focus_history("P1")) == 1
        c.focus_stop("P1")
        assert c.focus_history("P1") == [] and c.focus_latest("P1") is None
        box(5.2)                                              # still in flight from the old session
        assert c.focus_history("P1") == []
        c.focus_start("P1", 10.0, [5, 5, 9, 9])
        box(9.0)                                              # a frame before the binding
        box(10.0)
        assert [r["t"] for r in c.focus_history("P1")] == [10.0] and c.focus_counts["stale"] == 2
    finally:
        c.close()


def test_the_hub_logs_a_failing_subscriber_without_the_event(capsys):
    """C-27: an event a subscriber could not take leaves one line (exception type, event type; rate limited), not its content."""
    from secondlook.watch import build as B
    hub = B.FanoutHub(None)
    got = []

    def bad(ev):
        raise TypeError("Object of type bytes is not JSON serializable")
    hub.subscribe(bad)
    hub.subscribe(got.append)
    hub({"type": "alert", "text": "secret words"})
    hub({"type": "alert", "text": "more"})
    out = capsys.readouterr().out
    assert out.count("a subscriber failed") == 1 and "alert event" in out and "TypeError" in out and "secret" not in out
    assert hub.failed == 2 and len(got) == 2


def test_the_status_note_carries_outlines_paused():
    from secondlook.watch.engines import Registry
    reg = Registry()
    reg.add_note("outlines", lambda: "Outlines paused")
    reg.add_note("broken", lambda: 1 / 0)
    assert reg.note() == "Outlines paused"
    reg.remove_note("outlines")
    assert reg.note() == ""


def test_the_engine_warm_up_is_not_counted_as_a_confirm():
    """C-53: a restarted engine's warm-up holds the lock under `warmup` (a bare `with gate:` counted it as a confirm)."""
    from secondlook.watch import vllm_backend as VB
    waits = C.GateWaits()
    gate = C.ModelGate(waits)
    sc = VB.VllmScorer.__new__(VB.VllmScorer)
    sc.gate, sc.logprobs = gate, 20
    sc.exact_yes_no, sc.yes_ids, sc.no_ids = True, [1], [2]      # T322: the warm-up compiles the yes/no read's exact-id sampling
    sc._requests = lambda frames, prompts: [{}]
    sc._sp = lambda **k: None

    def gen(reqs, sp, guarded=True):
        with gate:
            return [None]
    sc._generate = gen
    sc.warm()
    assert set(waits.summary()) == {"warmup"}
