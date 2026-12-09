"""Per-rule sensitivity tiers and the rating-driven threshold calibrator (watch/sensitivity.py)."""
from __future__ import annotations

import pytest

from secondlook.watch import sensitivity as S


@pytest.mark.parametrize("text,tier", [
    ("someone falls", "high_recall"),
    ("Is the person lying on the floor?", "high_recall"),
    ("smoke or fire in the kitchen", "high_recall"),
    ("someone drinks water", "balanced"),
    ("someone drinks water, only if you are sure", "high_precision"),
    ("someone picks up the phone, don't miss it", "high_recall"),
])
def test_suggest_tier(text, tier):
    assert S.suggest_tier(text) == tier


def test_strip_cues():
    assert S.strip_cues("tell me when someone drinks, only if you are sure") == "tell me when someone drinks"


def test_balanced_reproduces_todays_gate():
    g = S.gates_for("balanced", base_min_p=0.8, base_need_yes=1)
    assert (g.min_p, g.joint, g.joint_px, g.joint_pprop, g.need_yes) == (0.8, True, 0.55, 0.90, 1)
    assert g.passes(0.8, 0.0) and g.passes(0.56, 0.91) and not g.passes(0.56, 0.89) and not g.passes(0.79, 0.5)


def test_high_recall_and_high_precision():
    hr = S.gates_for("high_recall", 0.8, 2)
    assert hr.min_p == 0.6 and hr.need_yes == 1 and hr.passes(0.61, 0.0)
    hp = S.gates_for("high_precision", 0.8, 1)
    assert hp.min_p == 0.8 and hp.need_yes == 2 and not hp.joint and not hp.passes(0.7, 0.99)
    assert S.gates_for("nonsense", 0.8, 1).tier == "balanced"


def test_offset_moves_both_confirm_floors():
    g = S.gates_for("balanced", 0.8, 1, offset=0.5)
    assert g.min_p > 0.8 and g.joint_px > 0.55


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def test_calibrator_aci_steps_and_band(tmp_path):
    c = S.Calibrator(tmp_path / "cal.json", mode="on", clock=Clock())
    r = c.rate("r1", "false", tier_name="balanced")
    assert r.offset == pytest.approx(S.ETA * 0.8)
    r = c.rate("r1", "true")
    assert r.offset == pytest.approx(S.ETA * 0.8 - S.ETA * 0.2)
    for _ in range(100):
        c.rate("r1", "false")
    assert c.offset("r1") == pytest.approx(S.BAND[1])
    g = c.gates("r1", "balanced", 0.8, 1)
    assert g.min_p > 0.9 and g.offset == pytest.approx(S.BAND[1])


def test_life_safety_offset_never_goes_up(tmp_path):
    c = S.Calibrator(tmp_path / "cal.json", mode="on", clock=Clock())
    for _ in range(10):
        c.rate("fall", "false", tier_name="high_recall", life_safety=True)
    assert c.offset("fall") == 0.0
    c.rate("fall", "true")
    assert c.offset("fall") < 0.0


def test_shadow_mode_keeps_gate_and_reports_would_be(tmp_path):
    c = S.Calibrator(tmp_path / "cal.json", mode="shadow", clock=Clock())
    for _ in range(5):
        c.rate("r", "false")
    g = c.gates("r", "balanced", 0.8, 1)
    assert g.min_p == 0.8 and g.offset == 0.0 and g.shadow_min_p is not None and g.shadow_min_p > 0.8


def test_decay_toward_default_and_persistence(tmp_path):
    clk = Clock()
    c = S.Calibrator(tmp_path / "cal.json", mode="on", clock=clk)
    c.rate("r", "false")
    o = c.offset("r")
    clk.t += S.HALF_LIFE_S
    assert c.offset("r") == pytest.approx(o / 2)
    c2 = S.Calibrator(tmp_path / "cal.json", mode="on", clock=clk)
    assert c2.offset("r") == pytest.approx(o / 2)
    assert c2.summary()["rules"]["r"]["rated"] == 1


def test_off_mode_and_bad_verdict(tmp_path):
    c = S.Calibrator(None, mode="off", clock=Clock())
    c.rate("r", "false")
    assert c.offset("r") == 0.0
    with pytest.raises(ValueError):
        c.rate("r", "maybe")
