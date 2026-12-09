"""Watch zones and privacy masks (watch/zones.py)."""
from __future__ import annotations

import numpy as np
import pytest

from secondlook.watch import zones as Z

SQ = [(0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0.0, 1.0)]     # bottom-left quarter


def test_zone_validation_and_mode():
    assert Z.Zone("door", SQ).mode == "feet" and Z.Zone("Bed", SQ).mode == "box"
    for bad in ({"name": "", "points": SQ}, {"name": "x", "points": SQ[:2]}, {"name": "x", "points": [(0, 0), (2, 0), (1, 1)]},
                {"name": "x", "points": SQ, "kind": "other"}, {"name": "x;drop", "points": SQ}):
        with pytest.raises(ValueError):
            Z.Zone(**bad)


def test_point_in_poly_and_box_share():
    assert Z.point_in_poly(0.25, 0.75, SQ) and not Z.point_in_poly(0.75, 0.25, SQ)
    assert Z.box_share((0.0, 0.5, 0.5, 1.0), SQ) == 1.0
    assert Z.box_share((0.25, 0.25, 0.75, 0.75), SQ) == pytest.approx(0.25)


def test_inside_by_feet_and_by_box():
    floor, bed = Z.Zone("door", SQ), Z.Zone("bed", SQ)
    standing = (0.2, 0.1, 0.4, 0.8)               # feet at (0.3, 0.8): in the quarter; most of the box is not
    assert Z.inside(floor, standing) and not Z.inside(bed, standing)
    lying = (0.05, 0.55, 0.6, 0.75)
    assert Z.inside(bed, lying)


def test_paint_masks_blacks_out_only_ignore_zones():
    rgb = np.full((40, 40, 3), 200, np.uint8)
    out = Z.paint_masks(rgb, [Z.Zone("tv", SQ, kind="ignore"), Z.Zone("door", [(0.5, 0), (1, 0), (1, 0.5)])])
    assert out[35, 5].sum() == 0 and out[5, 35].sum() > 0 and rgb[35, 5].sum() > 0
    assert Z.paint_masks(rgb, [Z.Zone("door", SQ)]) is rgb


def test_zone_watch_enter_exit_with_hysteresis_and_dwell():
    zw, zs = Z.ZoneWatch(confirm=2), [Z.Zone("door", SQ)]
    p_in = [{"key": "P1", "box": [10, 40, 30, 90]}]           # 100x100 frame: feet (20, 90) inside
    assert zw.update(zs, p_in, 100, 100, 0.0) == []
    ev = zw.update(zs, p_in, 100, 100, 1.0)
    assert [e["type"] for e in ev] == ["zone_enter"] and zw.occupied("door")
    assert zw.dwell("door", "P1", 11.0) == 10.0
    zw.update(zs, [], 100, 100, 12.0)
    ev = zw.update(zs, [], 100, 100, 13.0)
    assert ev[0]["type"] == "zone_exit" and ev[0]["dwell_s"] == 12.0 and not zw.occupied("door")


@pytest.mark.parametrize("text,want", [
    ("tell me when someone enters the door zone", ("enter", "door")),
    ("alert me if someone leaves the bed zone", ("exit", "bed")),
    ("tell me if someone is in the storage zone for 5 minutes", ("inside", "storage")),
    ("tell me when someone drinks", None),
])
def test_parse_zone_rule(text, want):
    assert Z.parse_zone_rule(text) == want


def test_zone_rule_inside_hold_fires_once_per_stay():
    zw, zs = Z.ZoneWatch(confirm=1), [Z.Zone("storage", SQ)]
    r = Z.ZoneRule("storage", "inside", hold_s=300)
    p_in = [{"key": "P1", "box": [10, 40, 30, 90]}]
    fired = []
    for t in range(0, 700, 50):
        ev = zw.update(zs, p_in, 100, 100, float(t))
        fired += r.check(ev, zw, float(t))
    assert len(fired) == 1 and fired[0]["dwell_s"] >= 300
    ev = zw.update(zs, [], 100, 100, 700.0)
    r.check(ev, zw, 700.0)
    for t in (750.0, 1100.0):
        ev = zw.update(zs, p_in, 100, 100, t)
        fired += r.check(ev, zw, t)
    assert len(fired) == 2                            # a new stay fires again


def test_zone_rule_enter_and_exit():
    zw, zs = Z.ZoneWatch(confirm=1), [Z.Zone("door", SQ)]
    en, ex = Z.ZoneRule("door", "enter"), Z.ZoneRule("door", "exit")
    ev = zw.update(zs, [{"key": "P2", "box": [10, 40, 30, 90]}], 100, 100, 1.0)
    assert len(en.check(ev, zw, 1.0)) == 1 and ex.check(ev, zw, 1.0) == []
    ev = zw.update(zs, [], 100, 100, 2.0)
    assert len(ex.check(ev, zw, 2.0)) == 1


def test_zone_store_round_trip(tmp_path):
    st = Z.ZoneStore(tmp_path / "zones.json")
    st.set("cam1", [{"name": "door", "points": SQ}, {"name": "tv", "points": SQ, "kind": "ignore"}])
    st2 = Z.ZoneStore(tmp_path / "zones.json")
    assert [z.name for z in st2.get("cam1")] == ["door", "tv"] and st2.get("other") == []
    with pytest.raises(ValueError):
        st.set("cam1", [{"name": "a", "points": SQ}, {"name": "a", "points": SQ}])
