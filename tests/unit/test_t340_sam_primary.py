"""T340: SAM-primary consistency: box jump guard, overlap guard, rebind re-seed, and readers follow SAM."""
from __future__ import annotations

import json
import pathlib
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch.loop import WatchLoop
from secondlook.watch.overlay import OverlayBuilder

CLIENT_W, CLIENT_H = 448, 252
PA = (20.0, 40.0, 80.0, 150.0)
PB = (150.0, 40.0, 210.0, 150.0)


class Tracks:
    def __init__(self, frames, now):
        self.frames, self.now = frames, now

    def _seen(self):
        return [(t, p) for t, p in self.frames if t <= self.now]

    def latest(self):
        s = self._seen()
        return {"t": s[-1][0] if s else None, "w": CLIENT_W, "h": CLIENT_H, "persons": list(s[-1][1]) if s else []}

    def trail_since(self, t):
        return [(tt, pp) for tt, pp in self._seen() if tt > t]


class Sam:
    def __init__(self):
        self.starts, self.stops, self.hist = [], [], {}

    def focus_start(self, person, t, box, size=None):
        self.starts.append((person, round(t, 3), list(box)))

    def focus_stop(self, person):
        self.stops.append(person)

    def focus_latest(self, person):
        h = self.hist.get(person)
        return h[-1] if h else None

    def focus_history(self, person):
        return list(self.hist.get(person, []))

    def put(self, person, t, box, score=0.9, poly=None):
        rec = {"t": t, "box": list(map(float, box)), "score": score, "recv": time.monotonic()}
        if poly is not None:
            rec["poly"] = poly
        self.hist.setdefault(person, []).append(rec)


def person(i, box):
    return {"id": i, "box": list(map(float, box))}


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def frac_inside(box, crop):
    iw, ih = min(box[2], crop[2]) - max(box[0], crop[0]), min(box[3], crop[3]) - max(box[1], crop[1])
    a = (box[2] - box[0]) * (box[3] - box[1])
    return max(0.0, iw) * max(0.0, ih) / a if a > 0 else 0.0


def swap_frames():
    fr = [(100.0 + 0.25 * i, [person(1, PA), person(2, PB)]) for i in range(13)]
    fr += [(103.25 + 0.25 * i, [person(1, PB), person(2, PA)]) for i in range(20)]
    return fr


def swapped_people(relink="off", primary=True):
    tr = Tracks(swap_frames(), 101.0)
    sam = Sam()
    sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_relink=relink, sam_primary=primary, sam_fill_s=2.0)
    sp.select_id(1)
    sp.sync()
    poly_a = [[20, 40], [80, 40], [80, 150], [20, 150]]
    for i in range(1, 21):
        tr.now = 100.0 + 0.25 * (i + 4)
        sam.put("P1", 0.25 * (i + 4), PA, poly=poly_a)
        sp.sync()
    return tr, sam, sp


# ---- Requirement 1 (C1b, C1c): box jump guard & overlap guard
def test_named_constants_for_sam_primary_guard():
    assert F.SAM_AREA_JUMP_RATIO == 1.5
    assert F.SAM_MEDIAN_WINDOW >= 1
    assert 0.0 < F.SAM_OVERLAP_SHARE <= 1.0


def test_c1b_no_recent_median_uses_sam_box_and_area_jump_falls_back_to_tracker():
    p1_trk = (258.0, 58.0, 429.0, 252.0)
    p1_sam_ok = (256.0, 56.0, 428.0, 250.0)
    p1_sam_jump = (98.0, 32.0, 448.0, 252.0)      # ~2.3x area of p1_sam_ok
    fr = [(100.0 + 0.25 * i, [person(1, p1_trk)]) for i in range(12)]
    tr = Tracks(fr, 102.75)
    sam = Sam()
    sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_primary=True)
    sp.select_id(1)
    sp.sync()
    # First SAM frame: no recent median -> uses SAM box
    sam.put("P1", 1.0, p1_sam_ok)
    assert sp._sam_primary_box("P1", 101.0) == list(p1_sam_ok)
    # Build recent median, then jump on frame 2.5
    for k in range(2, 6):
        sam.put("P1", 0.25 * k + 0.5, p1_sam_ok)
    sam.put("P1", 2.5, p1_sam_jump)
    assert sp._sam_primary_box("P1", 102.5) is None
    getter = sp._box_getter([101.0, 102.5])
    assert getter("P1", 1, 101.0) == list(p1_sam_ok)
    assert getter("P1", 1, 102.5) == list(p1_trk)
    assert sp.sam_primary_fallbacks >= 1


def test_c1c_sam_overlap_with_other_selected_person_falls_back_to_tracker():
    p1_trk = (258.0, 58.0, 429.0, 252.0)
    p2_trk = (0.0, 16.0, 189.0, 252.0)
    # P1 SAM box reaches into P2's box (even on the very first frame with no prior median)
    p1_sam_overlap = (120.0, 32.0, 448.0, 252.0)
    fr = [(100.0 + 0.25 * i, [person(1, p1_trk), person(2, p2_trk)]) for i in range(8)]
    tr = Tracks(fr, 101.75)
    sam = Sam()
    sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_primary=True)
    sp.select_id(1)
    sp.select_id(2)
    sp.sync()
    sam.put("P1", 1.0, p1_sam_overlap)
    assert sp._sam_primary_box("P1", 101.0) is None
    assert sp._box_getter([101.0])("P1", 1, 101.0) == list(p1_trk)


def test_c1b_c1c_crlf_stored_log_falls_back_and_crops_exclude_p2():
    trace_file = ROOT / "logs/t290/gpu/base40/CrlfWnsS7ac_1449.pair.trace.jsonl"
    if not trace_file.exists():
        pytest.skip("stored log folder logs/t290/gpu/base40 is absent")

    rows = [json.loads(ln) for ln in trace_file.read_text().splitlines() if ln.strip()]
    by_t: dict[float, list[dict]] = {}
    sam_p1 = []
    sam_p2 = []
    for r in rows:
        t = round(100.0 + r["t"], 4)
        tid = r.get("id")
        tb = r.get("tracker_box") or (r["box"] if r.get("box_src") == "tracker" else None)
        if tid is not None and tb is not None:
            by_t.setdefault(t, []).append({"id": tid, "box": list(map(float, tb))})
        if r.get("person") == "P1" and r.get("sam_box") is not None:
            sam_p1.append((r["t"], r["sam_box"]))
        if r.get("person") == "P2" and r.get("sam_box") is not None:
            sam_p2.append((r["t"], r["sam_box"]))
    frames = sorted(by_t.items())
    tr = Tracks(frames, frames[-1][0])
    sam = Sam()
    sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_relink="off", sam_primary=True, sam_fill_s=2.0)
    sp.select_id(1)
    sp.select_id(2)
    sp.sync()
    for t_rel, b in sam_p1:
        sam.put("P1", t_rel, b)
    for t_rel, b in sam_p2:
        sam.put("P2", t_rel, b)
    tracks, _ = sp.attrib_tracks(100.0, 8.0)
    p1_track = tracks["P1"]
    p2_track = tracks["P2"]
    bad_crops = []
    for t in C.attrib_times(8.0):
        crop = F.expand_box(C.nearest_box(p1_track, t), CLIENT_W, CLIENT_H, F.CROP_EXPAND)
        share = frac_inside(C.nearest_box(p2_track, t), crop)
        if share > 0.5:
            bad_crops.append((round(t, 3), crop, round(share, 2)))
    assert not bad_crops
    assert sp.sam_primary_fallbacks > 0


# ---- Requirement 2 (C3d, C3c): rebind stops & reseeds SAM
def test_c3d_rebind_existing_label_stops_and_reseeds_sam():
    tr = Tracks(swap_frames(), 101.0)
    sam = Sam()
    sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_relink="off", sam_primary=True)
    sp.select_id(1)
    sp.select_id(2, "P1")
    assert sp.bound == {"P1": 2}
    assert sam.stops == ["P1"]
    assert len(sam.starts) == 2 and sam.starts[-1][2] == list(PB)


# ---- Requirement 3 (C3a, C3b): _ground_people and OverlayBuilder.masks / shift follow SAM
def test_c3a_ground_people_follows_sam_when_primary_and_tracker_when_off():
    tr, _sam, sp = swapped_people(relink="off", primary=True)
    ns = SimpleNamespace(tracks=tr, focus=sp)
    gp, _ = WatchLoop._ground_people(ns, tr.latest()["t"])
    at, _ = sp.attrib_tracks(100.0, tr.latest()["t"] - 100.0)
    assert sp.bound["P1"] == 1
    assert iou(gp["P1"], at["P1"][-1][1:]) >= 0.5

    tr_off, _sam_off, sp_off = swapped_people(relink="off", primary=False)
    gp_off, _ = WatchLoop._ground_people(SimpleNamespace(tracks=tr_off, focus=sp_off), tr_off.latest()["t"])
    assert gp_off["P1"] == list(PB)


def test_c3b_overlay_masks_and_shift_follow_sam_when_primary_and_tracker_when_off():
    tr, _sam, sp = swapped_people(relink="off", primary=True)
    ob = OverlayBuilder(None, None)
    t_now = 103.5
    # Advance tracker to 103.5 (id 1 is now at PB) while SAM record is at t=103.0 (PA)
    tr.now = t_now
    sp._sam_hist["P1"] = [r for r in sp.sam.focus_history("P1") if r["t"] <= 3.0]
    sp.sam.hist["P1"] = list(sp._sam_hist["P1"])
    masks = ob.masks(sp, t_now, sp.active(), tr, tr.latest()["persons"])
    assert len(masks) == 1
    assert masks[0]["shift"] == [0, 0]

    # When sam_primary is False, OverlayBuilder falls back to tracker box shift
    sp.sam_primary = False
    masks_off = ob.masks(sp, t_now, sp.active(), tr, tr.latest()["persons"])
    assert masks_off[0]["shift"] == [130, 0]
