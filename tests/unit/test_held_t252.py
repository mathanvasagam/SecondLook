"""T252: the held audit-C items behind their switches (all off by default). No GPU, no Modal."""
import pytest
from test_attrib_bac import attrib_loop, of, run
from test_attrib_periodic import pc_loop, tick
from test_watch_confirm import _GroupModel

from secondlook.watch import confirm as C
from secondlook.watch import held as H


# ------------------------------------------------------------------------------------------------ the switches
def test_every_switch_but_c47_is_off_by_default_and_read_from_the_environment():
    assert H.from_env({}) == H.DEFAULT and H.DEFAULT.on() == ["LV_C47_SAM_NO_LOCK"] and H.OFF.on() == []
    assert H.from_env({"LV_C47_SAM_NO_LOCK": "0"}) == H.OFF and H.from_env({"LV_C47_SAM_NO_LOCK": ""}) == H.DEFAULT
    on = H.from_env({"LV_C2_UNNAMED": "1", "LV_C6_QUIET_S": "60", "LV_C9_GAP_REARM": "1", "LV_C14_TWO_CHECKS": "1",
                     "LV_C15_EVENT_BY_PERSON": "1", "LV_C44_ADAPTIVE": "1", "LV_C47_SAM_NO_LOCK": "1", "LV_C49_SEP_WAIT_S": "1.0"})
    assert sorted(on.on()) == sorted(H.ALL) and on.c6_quiet_s == 60.0 and on.c49_sep_wait_s == 1.0
    assert H.from_env({"LV_C2_UNNAMED": "0", "LV_C6_QUIET_S": ""}) == H.DEFAULT


@pytest.mark.parametrize("name,value", [("LV_C2_UNNAMED", "yes"), ("LV_C14_TWO_CHECKS", "2"), ("LV_C6_QUIET_S", "-1"),
                                        ("LV_C49_SEP_WAIT_S", "soon"), ("LV_C6_QUIET_S", "inf")])
def test_a_bad_switch_value_is_an_error(name, value):
    with pytest.raises(ValueError, match=name):
        H.from_env({name: value})


def test_the_loop_and_the_keeper_default_to_c47_only(monkeypatch):
    for n in H.ALL:
        monkeypatch.delenv(n, raising=False)
    _be, _ev, loop, _clk = pc_loop({"P1": 0.9})
    assert loop.held == H.DEFAULT
    k = C.FocusKeeper(C.SessionRings(), C.ModelGate(), _GroupModel())
    assert k.no_lock and k.sep_wait_s == 0.0          # T266: SAM steps without the lock by default
    monkeypatch.setenv("LV_C47_SAM_NO_LOCK", "0")      # the switch restores the lock
    assert not C.FocusKeeper(C.SessionRings(), C.ModelGate(), _GroupModel()).no_lock


# ------------------------------------------------------------------------------------------------ C-9 and C-14: the person-check decision
def test_c9_a_person_back_after_an_absence_alerts_again_only_with_the_switch():
    for on, want in ((False, [True, False, False]), (True, [True, False, True])):
        _be, _ev, loop, _clk = pc_loop({"P1": 0.9})
        loop.event_gap_s, loop.held = 6.0, H.Held(c9_gap_rearm=on)
        got = [loop._pc_decide("r", 10.0, 0.9), loop._pc_decide("r", 12.0, 0.9),
               loop._pc_decide("r", 60.0, 0.9)]        # away from 12 s to 60 s (no checks), back already doing it
        assert got == want


def test_c9_a_gap_shorter_than_the_event_gap_does_not_rearm():
    _be, _ev, loop, _clk = pc_loop({"P1": 0.9})
    loop.event_gap_s, loop.held = 6.0, H.Held(c9_gap_rearm=True)
    assert loop._pc_decide("r", 10.0, 0.9) and not loop._pc_decide("r", 15.0, 0.9)


def test_c14_two_checks_in_a_row_are_needed():
    _be, _ev, loop, _clk = pc_loop({"P1": 0.9})
    loop.held = H.Held(c14_two_checks=True)
    assert not loop._pc_decide("r", 10.0, 0.9) and loop._pc_decide("r", 12.0, 0.9)
    assert not loop._pc_decide("s", 10.0, 0.9) and not loop._pc_decide("s", 12.0, 0.1) and not loop._pc_decide("s", 14.0, 0.9)
    assert not loop._pc_decide("u", 10.0, 0.9) and not loop._pc_decide("u", 20.0, 0.9)    # 10 s apart: not "in a row"


def test_c14_in_the_periodic_loop():
    for on, n in ((False, 1), (True, 1)):
        _be, ev, loop, clk = pc_loop({"P1": 0.9})
        loop.held = H.Held(c14_two_checks=on)
        tick(loop, clk)
        assert len(of(ev, "alert")) == (0 if on else 1)
        tick(loop, clk, 2.0)
        assert len(of(ev, "alert")) == n


# ------------------------------------------------------------------------------------------------ C-6 and C-15: events
def _alert(loop, t, label="walk", **more):
    win = {"end": t, "frames": [], "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
    loop._emit_alert({"t": t, "label": label, "p_yes": 0.9, **more}, {"sentence": None, "t_window_end": 0.0, "_win": win})


def test_c6_quiet_period_shows_a_repeat_without_alerting():
    for quiet, alerts, quiets in ((0.0, 3, 0), (60.0, 2, 1)):
        _be, ev, loop, _clk = pc_loop({"P1": 0.9})
        loop.event_gap_s, loop.held = 6.0, H.Held(c6_quiet_s=quiet)
        _alert(loop, 10.0)
        _alert(loop, 40.0)               # a new event (30 s later), inside the quiet period
        _alert(loop, 42.0)               # the same event: nothing at all
        _alert(loop, 80.0)               # after the quiet period
        assert len(of(ev, "alert")) == alerts and len(of(ev, "alert_quiet")) == quiets
    q = of(ev, "alert_quiet")[0]
    assert q["since_alert_s"] == 30.0 and q["quiet_s"] == 60.0
    assert [w["end"] for w in loop._sentence_q] == [10.0, 80.0]          # the quiet repeat writes no sentence (nothing spoken)


def test_c15_a_second_person_of_a_scene_rule_is_not_hidden():
    for on, n in ((False, 1), (True, 2)):
        _be, ev, loop, _clk = pc_loop({"P1": 0.9})
        loop.event_gap_s, loop.held = 6.0, H.Held(c15_event_by_person=on)
        _alert(loop, 10.0, people=["P1"])
        _alert(loop, 12.0, people=["P1"])      # the same person's ongoing event
        _alert(loop, 14.0, people=["P2"])
        assert len(of(ev, "alert")) == n
    assert set(loop._events) == {"walk [P1]", "walk [P2]"}
    loop._drop_events("walk")
    assert not loop._events
    assert H.event_key("walk", ["P2", "P1"]) == "walk [P1,P2]" and H.event_key("walk", []) == "walk"


# ------------------------------------------------------------------------------------------------ C-2: a scene rule after a person rule
def test_c2_unselected_person_in_view_gets_an_unnamed_alert_only_with_the_switch(monkeypatch):
    monkeypatch.setenv("LV_C2_UNNAMED", "0")
    _be, ev, loop = attrib_loop({"P1": 0.2}, rules=(None,), select=(7,))
    run(loop)
    assert not of(ev, "alert") and of(ev, "attrib_veto")[0]["reason"] == "none_above_thr"
    monkeypatch.setenv("LV_C2_UNNAMED", "1")
    _be, ev, loop = attrib_loop({"P1": 0.2}, rules=(None,), select=(7,))
    assert loop.focus.unselected_in_view() == 1
    run(loop)
    al = of(ev, "alert")
    assert al and al[0]["people"] == [] and al[0]["unnamed"] and al[0]["unselected_in_view"] == 1


def test_c2_everyone_selected_is_still_vetoed(monkeypatch):
    monkeypatch.setenv("LV_C2_UNNAMED", "1")
    _be, ev, loop = attrib_loop({"P1": 0.2, "P2": 0.3}, rules=(None,))
    run(loop)
    assert not of(ev, "alert") and of(ev, "attrib_veto")


# ------------------------------------------------------------------------------------------------ C-44: the person-check period
def test_c44_period_follows_the_gpu_share():
    assert H.check_period(1, 2.0) == 1.0 and H.check_period(2, 2.0) == 1.0
    assert H.check_period(4, 2.0) == pytest.approx(4 * 0.087 / 0.25) and H.check_period(8, 2.0) == 2.0


def test_c44_in_the_periodic_loop():
    for on, n in ((False, 3), (True, 5)):
        be, _ev, loop, clk = pc_loop({"P1": 0.2})
        loop.held = H.Held(c44_adaptive=on)
        for _ in range(5):
            tick(loop, clk, 1.0)
        assert len(be.attrib_calls) == n


# ------------------------------------------------------------------------------------------------ C-47 and C-49: the SAM keeper
class _CountGate(C.ModelGate):
    def __init__(self):
        super().__init__()
        self.taken = 0

    def try_speculative(self):
        self.taken += 1
        return super().try_speculative()


def test_c47_sam_steps_without_the_lock_only_with_the_switch():
    for on, busy, taken, steps in ((False, False, 2, 2), (False, True, 0, 0), (True, False, 0, 2), (True, True, 0, 2)):
        rings, gate = C.SessionRings(), _CountGate()
        keeper = C.FocusKeeper(rings, gate, _GroupModel(), period_s=0.25, busy=lambda b=busy: b, held=H.Held(c47_sam_no_lock=on))
        rings.push("s", [(0.0, b"a"), (0.25, b"b")])
        keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
        keeper.step_once()
        keeper.step_once()
        assert gate.taken == taken and keeper.steps == steps and keeper.stats()["sam_unlocked_steps"] == (steps if on else 0)


def _two_people(held, clock):
    rings, model, got = C.SessionRings(), _GroupModel(), []
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.25, clock=clock, held=held)
    keeper.sink = got.append
    rings.push("s", [(0.25 * k, bytes([k])) for k in range(12)])
    keeper.start("s", "P1", 0.0, [0, 0, 10, 10])
    keeper.step_once()
    return keeper, model, got


def test_c49_a_restart_waits_for_overlapping_boxes_to_separate():
    now = [0.0]
    keeper, model, got = _two_people(H.Held(c49_sep_wait_s=1.0), lambda: now[0])
    keeper.start("s", "P2", 0.25, [2, 0, 12, 10])            # overlaps P1 (IoU about 0.7)
    assert keeper.step_once() == 1 and len(model.restarts) == 1 and keeper.sep_waits == 1      # P1 goes on; no restart yet
    assert got[-1]["person"] == "P1"
    now[0] = 0.5
    assert keeper.step_once() == 1 and len(model.restarts) == 1
    now[0] = 1.2                                              # the wait is over: restart with both, boxes still overlapping
    assert keeper.step_once() == 1 and sorted(model.restarts[-1]) == ["P1", "P2"] and keeper.sep_timeouts == 1


def test_c49_separated_boxes_restart_at_once_and_off_never_waits():
    now = [0.0]
    keeper, model, _ = _two_people(H.Held(c49_sep_wait_s=1.0), lambda: now[0])
    keeper.start("s", "P2", 0.25, [100, 0, 110, 10])
    assert keeper.step_once() == 1 and sorted(model.restarts[-1]) == ["P1", "P2"] and keeper.sep_waits == 0
    keeper, model, _ = _two_people(H.OFF, lambda: now[0])
    keeper.start("s", "P2", 0.25, [2, 0, 12, 10])
    assert keeper.step_once() == 1 and sorted(model.restarts[-1]) == ["P1", "P2"]


def test_c49_separated():
    assert H.separated([[0, 0, 10, 10], [20, 0, 30, 10]]) and not H.separated([[0, 0, 10, 10], [1, 0, 11, 10]])
    assert H.separated([[0, 0, 10, 10]]) and H.separated([])


# ------------------------------------------------------------------------------------------------ the cloud side (scripts)
@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm
    return modal_vjlm_confirm


def test_stack_parallel_switch_is_off_by_default_and_needs_the_parallel_start(mv):
    assert mv.stack_together({}) == ()
    assert mv.stack_together({"LV_STACK_PARALLEL": "1", "LV_PARALLEL_START": "1"}) == ("bac_vllm", "vjlm_vllm")
    with pytest.raises(ValueError, match="needs LV_PARALLEL_START=1"):
        mv.stack_together({"LV_STACK_PARALLEL": "1"})
    with pytest.raises(ValueError, match="must be 0 or 1"):
        mv.stack_together({"LV_STACK_PARALLEL": "on"})


def test_load_models_starts_the_two_engines_together_then_the_rest_in_order(mv):
    import threading
    import time
    both = threading.Barrier(2, timeout=5)        # each engine waits for the other: only a parallel start passes
    order, lines = [], []

    def engine(name):
        def f():
            both.wait()
            order.append(name)
            return name
        return f

    def later(name):
        def f():
            order.append(name)
            return name
        return f
    steps = [("bac_vllm", engine("bac_vllm")), ("vjlm_vllm", engine("vjlm_vllm")), ("vjlm", later("vjlm")), ("sam3", later("sam3"))]
    t0 = time.perf_counter()
    out = mv.load_models(steps, lambda: 1000, lines.append, together=mv.STACK_TOGETHER)
    assert time.perf_counter() - t0 < 5 and out == {n: n for n, _ in steps} and order[2:] == ["vjlm", "sam3"]
    assert any("started together in" in ln for ln in lines) and lines[2].endswith("after bac_vllm + vjlm_vllm: 1000 MiB")
    seq = mv.load_models([(n, later(n)) for n, _ in steps], lambda: None, lines.append)      # default: in order, as before
    assert list(seq) == [n for n, _ in steps]


def test_load_models_together_raises_the_first_error(mv):
    def bad():
        raise RuntimeError("no memory")
    with pytest.raises(RuntimeError, match="no memory"):
        mv.load_models([("bac_vllm", bad), ("vjlm_vllm", lambda: 1)], lambda: None, lambda s: None, together=mv.STACK_TOGETHER)


def test_server_switches_are_the_keepers(mv):
    assert set(mv.SERVER_ARM_SWITCHES) == {"LV_C47_SAM_NO_LOCK", "LV_C49_SEP_WAIT_S"}
    assert set(mv.SERVER_ARM_SWITCHES) <= set(H.ALL)


def _ml():
    import modal_live
    return modal_live


def test_live_container_gets_only_the_arm_switches_that_are_set():
    L = _ml()
    assert set(H.ALL) <= set(L.ARM_SWITCHES) and {"LV_ATTRIB_GAP_CROPS", "LV_DECODE_ONCE", "LV_STACK_PARALLEL"} <= set(L.ARM_SWITCHES)
    assert L.arm_env({}) == {} and L.arm_env({"LV_C14_TWO_CHECKS": "1", "LV_C6_QUIET_S": "", "OTHER": "x"}) == {"LV_C14_TWO_CHECKS": "1"}


def test_held_start_arms_and_limits():
    L = _ml()
    assert list(L.HELD_START_ARMS) == ["start_seq", "start_par", "start_par_stack"]
    assert L.HELD_START_ARMS["start_seq"] == {"LV_PARALLEL_START": "0"} and L.HELD_GPU == "L40S"
    assert L.HELD_BENCH_TIMEOUT_S >= len(L.HELD_START_ARMS) * L.HELD_ARM_TIMEOUT_S
    with pytest.raises(ValueError, match="choose from"):
        L.held_bench_run(("nope",))


def test_held_frames_and_box_iou():
    L = _ml()
    jpegs, seeds = L.held_frames(3, people=2)
    assert len(jpegs) == 3 and sorted(seeds) == ["P1", "P2"] and jpegs[0] != jpegs[1]
    assert L.box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0 and L.box_iou(None, None) == 1.0 and L.box_iou(None, [0, 0, 1, 1]) == 0.0


def test_parallel_start_is_on_by_default_and_the_switch_turns_it_off():
    import os
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    code = "import sys; sys.path[:0] = ['scripts', 'src']; import modal_live as L; print(L.PARALLEL_START)"
    base = {k: x for k, x in os.environ.items() if k != "LV_PARALLEL_START"}
    out = {}
    for v in (None, "0", "1"):
        env = {**base, "LV_MODAL_GPU_OK": "1", **({} if v is None else {"LV_PARALLEL_START": v})}
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=str(root))
        out[v] = p.stdout.split()[-1]
    assert out == {None: "True", "0": "False", "1": "True"}


def test_held_bench_probes_the_lock_at_one_and_four_people():
    L = _ml()
    assert L.HELD_PROBE_PEOPLE == (1, 4) and C.SAM_MAX_PEOPLE >= 4
    assert [L.lock_probe_key(n) for n in L.HELD_PROBE_PEOPLE] == ["sam_lock", "sam_lock_4p"]


def test_healthz_needs_no_key_and_says_only_ready():
    from fastapi.testclient import TestClient
    from test_live_server import KEY, make_system

    from secondlook.watch import live_server as LS
    app = LS.create_live_app(make_system(), KEY)
    with TestClient(app) as c:
        r = c.get(LS.HEALTH_PATH)
        assert r.status_code == 200 and r.json() == {"ready": True} and r.headers["cache-control"] == "no-store"
        assert c.head(LS.HEALTH_PATH).status_code == 200
        assert c.post(LS.HEALTH_PATH).status_code == 401              # only GET / HEAD pass the Guard without a key
        assert c.get("/api/state").status_code == 401 and c.get("/cam").status_code == 401
    assert LS.HEALTH_PATH == _ml().READY_PATH


def test_timed_start_polls_until_the_page_answers_then_stops():
    L = _ml()
    now, calls = [0.0], []
    answers = iter([OSError("down"), (503, False), (200, False), (200, True)])

    def get(u):
        calls.append(u)
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    def sleep(s):
        now[0] += s
    scaled, stopped = [], []
    rec = L.timed_start_run("https://x.modal.run/", scaled.append, lambda: stopped.append(1), "s1", get=get, clock=lambda: now[0],
                            sleep=sleep)
    assert rec == {"name": "s1", "ready": True, "start_to_ready_s": 6.0, "tries": 4, "last_status": 200}
    assert scaled == [1] and stopped == [1] and calls[0] == "https://x.modal.run/healthz"
    rec = L.timed_start_run("u", scaled.append, lambda: stopped.append(1), "s2", timeout_s=5, get=lambda u: (503, False), clock=lambda: now[0],
                            sleep=sleep)
    assert not rec["ready"] and rec["start_to_ready_s"] is None and stopped == [1, 1]
