"""T341 (F04 C2a, C2b, C2c): attribution crops never use stale boxes (> ATTRIB_BOX_GAP_S), SAM-filled
rows carry the SAM record's own time, and too-short tracks are reported as unknown (never p_yes 0.0).
"""
import io
import os
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from secondlook.watch import confirm as C
from secondlook.watch import focus as F

os.environ.setdefault("LV_MODAL_GPU_OK", "1")
import modal_vjlm_confirm as MV

CLIENT_W, CLIENT_H = 448, 252
A = (258, 40, 430, 252)
B = (0, 16, 189, 252)


def _person(pid: int, box) -> dict:
    return {"id": pid, "box": list(map(float, box))}


class _Tracks:
    def __init__(self, frames, now: float):
        self.frames, self.now = frames, now

    def _seen(self):
        return [(t, p) for t, p in self.frames if t <= self.now]

    def latest(self):
        s = self._seen()
        return {"t": s[-1][0] if s else None, "w": CLIENT_W, "h": CLIENT_H, "persons": list(s[-1][1]) if s else []}

    def trail_since(self, t: float):
        return [(tt, pp) for tt, pp in self._seen() if tt > t]


class _Sam:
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

    def put(self, person, t, box, score=0.9):
        self.hist.setdefault(person, []).append({"t": t, "box": list(map(float, box)), "score": score, "recv": time.monotonic()})


def _leave_frames(leave_at: float):
    fr = []
    for i in range(64):
        t = 100.0 + 0.25 * i
        fr.append((t, [_person(1, A), _person(2, B)] if t - 100.0 <= leave_at else [_person(2, A)]))
    return fr


def _run_sam_leave(leave_at: float, end: float, *, lag: float = 0.0, with_sam: bool = True):
    tr = _Tracks(_leave_frames(leave_at), 100.0)
    sam = _Sam() if with_sam else None
    kw = {"sam": sam, "sam_t0": lambda: 100.0, "sam_relink": "off", "sam_primary": True, "sam_fill_s": 2.0} if with_sam else {"sam": None}
    sp = F.SessionPeople(tr, **kw)
    sp.select_id(1, check=False)
    sp.sync()
    k = 0
    while 0.25 * k <= end - lag + 1e-9:
        tr.now = 100.0 + 0.25 * k
        if sam is not None and 0.25 * k <= leave_at:
            sam.put("P1", 0.25 * k, A)
        sp.sync()
        k += 1
    people, _ = sp.attrib_tracks(100.0, end)
    return sp, people.get("P1")


def _ring(times: list[float], leave_at: float | None = None) -> C.SessionRings:
    rings = C.SessionRings()
    frames = []
    for t in times:
        img = np.full((CLIENT_H, CLIENT_W, 3), 20, np.uint8)
        if leave_at is None or t <= leave_at:
            img[A[1]:A[3], A[0]:A[2]] = (240, 240, 240)
        else:
            img[A[1]:A[3], A[0]:A[2]] = (20, 220, 20)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        assert ok
        frames.append((t, enc.tobytes()))
    rings.push("s", frames)
    return rings


def _jpeg_bytes(img: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return enc.tobytes()


# ------------------------------------------------------------------ F04-C2a
def test_f04_c2a_nearest_box_respects_age_limit_defect():
    assert MV.attrib_gap_crops({}) is False
    assert C.nearest_box([[1.0, 0, 0, 1, 1]], 1e6) is None
    assert C.nearest_box([[1.0, 0, 0, 1, 1]], 1.0 + C.ATTRIB_BOX_GAP_S + 0.01) is None
    assert C.nearest_box([[1.0, 0, 0, 1, 1]], 1.0 + C.ATTRIB_BOX_GAP_S - 0.01) == [0.0, 0.0, 1.0, 1.0]
    assert C.nearest_box([[1.0, 0, 0, 1, 1]], 1e6, max_gap=None) == [0.0, 0.0, 1.0, 1.0]


# ------------------------------------------------------------------ F04-C2b
def test_f04_c2b_stale_box_not_cropped_after_person_left_defect():
    sp = F.SessionPeople(_Tracks(_leave_frames(6.5), 109.0), sam=None)
    sp.select_id(1, check=False)
    sp.sync()
    people, _ = sp.attrib_tracks(100.0, 9.0)
    track = people["P1"]
    times = C.attrib_times(9.0)
    stale = [t for t in times if C.nearest_box(track, t) is not None and min(abs(r[0] - t) for r in track) > C.ATTRIB_BOX_GAP_S]
    assert not stale
    assert [t for t in times if C.nearest_box(track, t) is None] == [t for t in times if t > 6.867 + C.ATTRIB_BOX_GAP_S]

    # person_crops never crops frames beyond ATTRIB_BOX_GAP_S (uncovered frames have green at A; crops stay bright/white)
    jpegs = []
    for t in times:
        img = np.full((CLIENT_H, CLIENT_W, 3), 20, np.uint8)
        img[A[1]:A[3], A[0]:A[2]] = (240, 240, 240) if t <= 6.867 + C.ATTRIB_BOX_GAP_S else (20, 220, 20)
        jpegs.append(_jpeg_bytes(img))
    crops = MV.person_crops(jpegs, times, {"P1": track}, size=[CLIENT_W, CLIENT_H])["P1"]
    assert len(crops) == len(times)
    for c in crops:
        arr = np.asarray(c)
        assert arr[:, :, 0].mean() > 135 and arr[:, :, 2].mean() > 135


# ------------------------------------------------------------------ F04-C2c
def test_f04_c2c_sam_fill_stamps_own_time_and_skips_stale_defect():
    _sp, track = _run_sam_leave(6.0, 10.0, with_sam=True)
    assert track is not None
    assert all(r[0] <= 6.0 for r in track)

    times = C.attrib_times(10.0)
    cov = C.covered_frames(track, times)
    cov_times = [round(times[i], 2) for i in cov]
    for stale_t in (7.14, 7.71, 8.29):
        assert stale_t not in cov_times
    assert len(cov) < C.ATTRIB_MIN_COVERED

    rings = _ring(times, leave_at=6.0)
    called = []
    score = lambda jp, tm, ppl, sz, ph: called.append(ppl) or {k: 0.9 for k in ppl}
    for gap_crops in (False, True):
        svc = C.AttribService(rings, C.ModelGate(), score, gap_crops=gap_crops)
        res = svc.run("s", {"t_end": 10.0, "phrase": "drinks", "people": {"P1": track}})
        assert res == {"error": "track_short", "skipped": ["P1"]}
    assert not called


def test_f04_c2c_tracker_lag_literal_case_defect():
    _, track = _run_sam_leave(6.0, 10.0, lag=1.2, with_sam=False)
    assert track is not None
    times = C.attrib_times(10.0)
    assert len(C.covered_frames(track, times)) < C.ATTRIB_MIN_COVERED
    rings = _ring(times, leave_at=6.0)
    score = lambda jp, tm, ppl, sz, ph: {k: 0.9 for k in ppl}
    for gap_crops in (False, True):
        svc = C.AttribService(rings, C.ModelGate(), score, gap_crops=gap_crops)
        res = svc.run("s", {"t_end": 10.0, "phrase": "drinks", "people": {"P1": track}})
        assert res == {"error": "track_short", "skipped": ["P1"]}


# ------------------------------------------------------------------ Req 3: skipped never p_yes 0.0
@pytest.mark.parametrize("gap_crops", [False, True])
def test_skipped_person_reported_as_unknown_never_zero(gap_crops):
    times = C.attrib_times(10.0)
    rings = _ring(times)
    fresh = [[t, *A] for t in times]
    short = [[6.0, *B]]
    score = lambda jp, tm, ppl, sz, ph: {k: 0.85 for k in ppl}
    svc = C.AttribService(rings, C.ModelGate(), score, gap_crops=gap_crops, batched=True)
    res = svc.run("s", {"t_end": 10.0, "phrase": "drinks", "people": {"P1": fresh, "P2": short}})
    assert res["skipped"] == ["P2"]
    assert "P2" not in res["p_yes"]
    assert res["p_yes"] == {"P1": 0.85}


# ------------------------------------------------------------------ Req 5: fresh boxes unchanged
def test_fresh_box_crop_bytes_unchanged():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, (CLIENT_H, CLIENT_W, 3), dtype=np.uint8)
    j = _jpeg_bytes(img)
    dec = cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    t_box, t_frame = 5.0, 5.4
    box = [100.0, 30.0, 220.0, 210.0]
    x1, y1, x2, y2 = MV.crop_box(MV.scale_box_xy(box, 1.0, 1.0), CLIENT_W, CLIENT_H)
    ref = Image.fromarray(MV.resize_crop(dec[y1:y2, x1:x2]))
    got = MV.person_crops([j], [t_frame], {"P1": [[t_box, *box]]}, size=[CLIENT_W, CLIENT_H])["P1"][0]
    buf_ref, buf_got = io.BytesIO(), io.BytesIO()
    ref.save(buf_ref, format="PNG")
    got.save(buf_got, format="PNG")
    assert buf_got.getvalue() == buf_ref.getvalue()
