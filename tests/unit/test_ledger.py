"""T197: the event ledger (src/secondlook/watch/ledger.py). Every transition and the no-self-refresh rule."""
import dataclasses
import json
import pathlib

import pytest

from secondlook.watch.ledger import (
    Ledger,
    LedgerParams,
    LedgerRow,
    StateTracker,
    is_state_action,
    load_config,
)

P = LedgerParams(hi=0.8, lo=0.5, k_enter=1, m_exit=1, gap_s=4.0, reid_min=0.6, hold_s=6.0)


def tracker(**kw) -> StateTracker:
    return StateTracker(7, "sit", dataclasses.replace(P, **kw))


def run(tr, seq):
    """seq of (t, p) -> list of active flags."""
    return [tr.step(t, p).active for t, p in seq]


def test_enter_needs_hi():
    tr = tracker()
    assert run(tr, [(0, 0.79), (2, 0.5)]) == [False, False]
    assert tr.step(4, 0.8).active


def test_enter_needs_k_consecutive_ticks():
    tr = tracker(k_enter=2)
    assert run(tr, [(0, 0.9), (2, 0.6), (4, 0.9)]) == [False, False, False]   # the run is broken by 0.6
    assert run(tr, [(6, 0.9)]) == [True]
    res = tr.step(8, 0.2)
    assert res.row.start == 4 and res.row.ticks == (4, 6)


def test_stay_between_lo_and_hi_and_on_unobserved_ticks():
    tr = tracker()
    tr.step(0, 0.9)
    assert tr.step(2, 0.6).active          # lo <= p < hi: no contrary evidence
    assert tr.step(4, None).active         # no observation: not contrary
    assert tr.step(5, 0.5).active          # p == lo is not below lo


def test_held_score_is_the_last_support():
    tr = tracker()
    assert tr.step(0, 0.9).score == 0.9
    assert tr.step(2, 0.6).score == 0.9
    assert tr.step(4, None).score == 0.9
    assert tr.step(6, 0.95).score == 0.95


def test_exit_on_contrary_after_m_ticks():
    tr = tracker(m_exit=2)
    tr.step(0, 0.9)
    assert tr.step(2, 0.3).active                      # first contrary tick
    assert tr.step(4, 0.6).active                      # a tick back at lo or above resets the count
    assert tr.step(6, 0.3).active
    res = tr.step(8, 0.3)
    assert not res.active and res.reason == "contrary"
    assert res.row == LedgerRow(7, "sit", 0, 6, (0,))  # end = the last active tick


def test_exit_on_contrary_single_tick():
    tr = tracker()
    tr.step(0, 0.9)
    res = tr.step(2, 0.49)
    assert not res.active and res.reason == "contrary" and res.row.end == 0
    assert not tr.step(4, 0.6).active                  # needs hi to enter again


def test_exit_on_track_loss_longer_than_gap():
    tr = tracker()
    tr.step(0, 0.9)
    assert tr.step(4, None).active                     # a gap of exactly g is not a loss
    res = tr.step(4.5, None)
    assert not res.active and res.reason == "gap" and res.row.end == 4


def test_gap_closes_state_and_observation_starts_again():
    tr = tracker(k_enter=2)
    tr.step(0, 0.9)
    tr.step(0.5, 0.9)
    res = tr.step(10, 0.9)                             # lost for 9.5 s: the state is gone and one tick is not k = 2
    assert not res.active and res.reason == "gap" and res.row.ticks == (0, 0.5)
    assert tr.step(12, 0.9).active


def test_exit_on_doubtful_reid_and_the_observation_is_not_used():
    tr = tracker()
    tr.step(0, 0.9)
    res = tr.step(2, 0.95, reid_sim=0.59)
    assert not res.active and res.reason == "reid" and res.row.end == 0
    assert not tr.step(4, 0.9, reid_sim=0.2).active    # a doubtful observation cannot enter
    assert tr.step(6, 0.9, reid_sim=0.6).active        # the bar itself is fine
    assert tr.step(8, 0.9).active                      # reid not checked


def test_exit_on_timeout_without_fresh_support():
    tr = tracker(hold_s=6.0, gap_s=100.0)
    tr.step(0, 0.9)
    assert tr.step(2, 0.6).active and tr.step(4, 0.6).active and tr.step(6, 0.6).active
    res = tr.step(8, 0.6)
    assert not res.active and res.reason == "timeout" and res.row == LedgerRow(7, "sit", 0, 6, (0,))


def test_fresh_support_restarts_the_hold_timer():
    tr = tracker(hold_s=6.0, gap_s=100.0)
    tr.step(0, 0.9)
    tr.step(4, 0.6)
    tr.step(6, 0.9)                                    # fresh support
    assert tr.step(12, 0.6).active
    assert not tr.step(14, 0.6).active


def test_timeout_on_unobserved_tick():
    tr = tracker(hold_s=3.0, gap_s=100.0)
    tr.step(0, 0.9)
    assert tr.step(3, None).active
    res = tr.step(3.5, None)
    assert not res.active and res.reason == "timeout" and res.row.end == 3


def test_memory_conditioned_yes_does_not_enter():
    tr = tracker()
    assert not tr.step(0, 0.99, memory_conditioned=True).active
    assert not tr.step(2, 0.99, memory_conditioned=True).active


def test_memory_conditioned_yes_does_not_refresh_its_own_evidence():
    tr = tracker(hold_s=6.0)
    tr.step(0, 0.9)
    for t in (2, 4, 6):
        assert tr.step(t, 0.99, memory_conditioned=True).active
    res = tr.step(8, 0.99, memory_conditioned=True)    # the yeses did not restart the timer: 8 s since the support
    assert not res.active and res.reason == "timeout" and res.row.ticks == (0,)


def test_memory_conditioned_yes_does_not_reset_contrary_count():
    tr = tracker(m_exit=2)
    tr.step(0, 0.9)
    tr.step(2, 0.2)                                    # fresh contrary tick 1
    tr.step(4, 0.7, memory_conditioned=True)           # leaves the count as it is
    assert not tr.step(6, 0.2).active                  # contrary tick 2


def test_memory_conditioned_no_is_contrary_evidence():
    tr = tracker()
    tr.step(0, 0.9)
    res = tr.step(2, 0.1, memory_conditioned=True)
    assert not res.active and res.reason == "contrary"


def test_memory_conditioned_yes_is_not_a_support_tick_in_the_row():
    tr = tracker()
    tr.step(0, 0.9)
    tr.step(2, 0.95, memory_conditioned=True)
    res = tr.step(4, 0.1)
    assert res.row.ticks == (0,) and res.row.end == 2


def test_rows_are_immutable_and_hashable():
    tr = tracker()
    tr.step(0, 0.9)
    row = tr.step(2, 0.0).row
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.end = 99
    assert isinstance(row.ticks, tuple) and hash(row)


def test_time_goes_forward():
    tr = tracker()
    tr.step(4, 0.9)
    with pytest.raises(ValueError):
        tr.step(2, 0.9)


def test_causal_prefix_independence():
    seq = [(0, 0.2), (2, 0.9), (4, 0.6), (6, 0.1), (8, 0.9), (10, 0.7), (12, 0.3)]
    tr_a, tr_b = tracker(), tracker()
    out_a = [tr_a.step(t, p) for t, p in seq]
    out_b = [tr_b.step(t, p) for t, p in seq[:4]]
    assert out_a[:4] == out_b


def test_transition_action_never_holds():
    led = Ledger(P, ("sit", "stand"))
    for t in (0, 2, 4):
        res = led.step(1, "drink", t, 0.99 if t == 0 else 0.0)
        assert not res.active
    assert res.score == 0.0 and led.rows == [] and not led.active(1, "drink")


def test_ledger_keeps_people_and_actions_apart_and_collects_rows():
    led = Ledger(P, ("sit", "stand"))
    led.step(1, "sit", 0, 0.9)
    led.step(2, "sit", 0, 0.1)
    led.step(1, "stand", 0, 0.1)
    assert led.active(1, "sit") and not led.active(2, "sit") and not led.active(1, "stand")
    led.step(1, "sit", 2, 0.1)
    assert led.rows == [LedgerRow(1, "sit", 0, 0, (0,))]
    led.step(2, "sit", 2, 0.95)
    assert [r.person for r in led.close_all()] == [2]
    assert led.rows[-1] == LedgerRow(2, "sit", 2, 2, (2,))


def test_state_action_matching():
    sa = load_config().state_actions
    for a in ("sit", "stand", "lie/sleep", "carry/hold (an object)", "watch (a person)",
              "talk to (e.g., self, a person, a group)", "listen to (a person)"):
        assert is_state_action(a, sa), a
    for a in ("get up", "stand up", "drink", "eat", "read", "write", "walk", "close (e.g., a door, a box)", "open"):
        assert not is_state_action(a, sa), a


def test_params_are_validated():
    with pytest.raises(ValueError):
        LedgerParams(hi=0.4, lo=0.5)
    with pytest.raises(ValueError):
        LedgerParams(k_enter=0)


def test_config_unknown_key_is_an_error(tmp_path):
    raw = json.loads(pathlib.Path("configs/ledger.json").read_text())
    assert load_config("configs/ledger.json").params.hi == 0.8
    for bad in ({**raw, "oops": 1}, {**raw, "grid": {"nope": [1]}}):
        p = tmp_path / "c.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_config(p)
    del raw["lo"]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_config(p)
