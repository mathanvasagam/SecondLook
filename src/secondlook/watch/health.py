"""Camera health watchdog (product upgrade item 5): a camera that disconnects, is covered or goes dark must not silently break a
24/7 watch.

`CameraHealth` takes every stored frame (`feed(rgb, t)`, RGB uint8) and a periodic `tick(now)`. At most `SAMPLE_EVERY_S` apart it
measures a small grey copy (`SAMPLE_W` x `SAMPLE_H`, made by downscaling first, so the cost does not depend on the camera size):
mean luma, luma spread (standard deviation), variance of the Laplacian (sharpness / texture) and the mean absolute difference to the
previous sample. `tick` turns the samples into one state:

- `ok`
- `no_frames`: no frame for `NO_FRAMES_S` while a camera is expected (a frame has arrived before, or a camera socket is connected)
- `dark`: mean luma < `DARK_LUMA` for `DARK_S` (suppressed while `dark_ok` is set: a bedroom at night is legitimately dark)
- `covered`: tiny Laplacian variance and tiny luma spread on a frame that is not dark, for `COVERED_S` (a hand, cloth or tape on
  the lens: a uniform, textureless picture)
- `frozen`: identical frames for `FROZEN_S` while frames keep arriving (a stuck capture pipeline resending one picture): a sample is
  "the same" only when the frame's bytes equal the previous sample's or the grey difference is about zero (`FROZEN_DIFF`); a still
  scene with sensor or encoder noise (an RTSP heartbeat of an empty room) differs by more and is not frozen

Item 7: the same sample also gives motion, the share of the grey pixels that changed by more than `MOTION_LEVEL` grey levels since the
previous sample (the RTSP bridge's measure); above `MOTION_SHARE` the wall time is kept as `last_motion_wall` (lv-control's idle sleep
reads it through /api/state). It costs one comparison on the difference the frozen check already makes.

A bad state returns to `ok` only after `RECOVER_S` of good frames. Every state change calls `emit` with
{"type": "camera_health", "state", "prev", "since_s", "t", "detail": {...}}. Time is always passed in, so the class is
deterministic; it holds a lock because `feed` (ingest thread) and `tick` (a timer thread) run in different threads.
"""
from __future__ import annotations

import threading
import time
import zlib
from collections.abc import Callable

import cv2
import numpy as np

OK, NO_FRAMES, DARK, COVERED, FROZEN = "ok", "no_frames", "dark", "covered", "frozen"
STATES = (OK, NO_FRAMES, DARK, COVERED, FROZEN)

SAMPLE_W, SAMPLE_H = 160, 120   # the grey copy every measure is made on (downscaled first: negligible cost)
SAMPLE_EVERY_S = 0.25           # at most ~4 measures per second, whatever the stored frame rate
NO_FRAMES_S = 45.0              # no frame this long while a camera is expected -> no_frames
DARK_LUMA = 12.0                # mean luma (0-255) under this is "dark"
DARK_S = 20.0                   # dark this long -> dark
COVER_LAPVAR = 10.0             # Laplacian variance under this: no texture at all (a normal room is in the hundreds)
COVER_STD = 8.0                 # luma standard deviation under this: an almost uniform picture
COVERED_S = 20.0                # covered this long -> covered
FROZEN_DIFF = 0.01              # mean absolute grey difference under this (about zero) between two samples: the same picture; a
#                                 still scene's sensor or encoder noise is well above it (L10: 0.1 flagged quiet RTSP scenes)
FROZEN_ARRIVAL_S = 5.0          # frozen also needs a frame this recent (frames keep arriving; else it is no_frames' business)
FROZEN_S = 60.0                 # identical frames this long while frames arrive -> frozen
RECOVER_S = 5.0                 # good frames this long before a bad state returns to ok (hysteresis)
MOTION_LEVEL = 12               # item 7: a pixel changed by more than this many grey levels between two samples ...
MOTION_SHARE = 0.002            # ... and more than this share of the pixels changed (0.2 %): motion

# the order a state wins in when several conditions hold at once
_PRIORITY = (NO_FRAMES, DARK, COVERED, FROZEN)
_HOLD_S = {DARK: DARK_S, COVERED: COVERED_S, FROZEN: FROZEN_S}


def measure(rgb: np.ndarray, prev: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """-> ({"luma", "spread", "lap_var", "diff", "motion"}, the grey sample) of one RGB uint8 frame; `diff` (mean absolute grey
    difference) and `motion` (share of pixels changed by more than MOTION_LEVEL) are None without `prev`."""
    small = cv2.resize(rgb, (SAMPLE_W, SAMPLE_H), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
    luma = float(grey.mean())
    spread = float(grey.std())
    lap_var = float(cv2.Laplacian(grey, cv2.CV_32F).var())
    diff = motion = None
    if prev is not None and prev.shape == grey.shape:
        d = cv2.absdiff(grey, prev)
        diff = float(d.mean())
        motion = float(np.count_nonzero(d > MOTION_LEVEL)) / d.size
    return {"luma": round(luma, 2), "spread": round(spread, 2), "lap_var": round(lap_var, 2),
            "diff": None if diff is None else round(diff, 3), "motion": None if motion is None else round(motion, 5)}, grey


class CameraHealth:
    """See the module docstring. `emit(event)` is called from the thread that calls `tick` (or `set_dark_ok`)."""

    def __init__(self, emit: Callable[[dict], None] | None = None, dark_ok: bool = False, wall=time.time) -> None:
        self.emit = emit
        self.wall = wall                           # item 7: wall clock (epoch s) of `last_motion_wall`
        self.last_motion_wall: float | None = None
        self.dark_ok = bool(dark_ok)
        self.lock = threading.Lock()
        self.state = OK
        self.state_since: float | None = None      # when the current state's condition began
        self.last_frame_t: float | None = None
        self.expected_since: float | None = None   # a camera socket connected (before any frame) at this time
        self.last_sample_t: float | None = None
        self.prev_grey: np.ndarray | None = None
        self.prev_crc: int | None = None           # crc32 of the previous sampled frame's bytes (a byte-identical resend)
        self.detail: dict = {}
        self.onset: dict[str, float | None] = {DARK: None, COVERED: None, FROZEN: None}      # raw condition true since
        self.good_since: float | None = None       # every sample since this time was good
        self.samples = 0
        self.errors = 0

    # ------------------------------------------------------------------ input
    def feed(self, rgb, t: float) -> None:
        """One stored frame at time `t`. Measures it when the last measure is `SAMPLE_EVERY_S` old."""
        with self.lock:
            gap = self.last_frame_t is None or t - self.last_frame_t >= NO_FRAMES_S
            self.last_frame_t = t
            if gap:      # the first frame after none or after a gap: no frame-to-frame difference across the gap
                self.prev_grey = None
                self.prev_crc = None
                self.good_since = None
            if self.last_sample_t is not None and t - self.last_sample_t < SAMPLE_EVERY_S:
                return
            self.last_sample_t = t
            prev, prev_crc = self.prev_grey, self.prev_crc
        arr = np.ascontiguousarray(rgb)
        m, grey = measure(arr, prev)      # outside the lock: tick never waits for the measure
        crc = zlib.crc32(arr.data)
        same = m["diff"] is not None and (crc == prev_crc or m["diff"] < FROZEN_DIFF)
        with self.lock:
            self.prev_grey, self.prev_crc = grey, crc
            self.samples += 1
            self.detail = m
            if m["motion"] is not None and m["motion"] > MOTION_SHARE:
                self.last_motion_wall = self.wall()
            dark = m["luma"] < DARK_LUMA
            raw = {DARK: dark,
                   COVERED: not dark and m["lap_var"] < COVER_LAPVAR and m["spread"] < COVER_STD,
                   FROZEN: not dark and same}
            for k, on in raw.items():
                if not on:
                    self.onset[k] = None
                elif self.onset[k] is None:
                    self.onset[k] = t
            bad = any(on for k, on in raw.items() if not (k == DARK and self.dark_ok))
            if bad:
                self.good_since = None
            elif self.good_since is None:
                self.good_since = t

    def camera_connected(self, now: float, connected: bool) -> None:
        """A camera socket is (or is no longer) connected: frames are expected from `now` even before the first one."""
        with self.lock:
            if connected and self.expected_since is None:
                self.expected_since = now
            elif not connected:
                self.expected_since = None

    def set_dark_ok(self, on: bool, now: float | None = None) -> None:
        with self.lock:
            self.dark_ok = bool(on)
            if self.dark_ok and self.onset[DARK] is not None and self.good_since is None and self.onset[COVERED] is None \
                    and self.onset[FROZEN] is None:
                self.good_since = self.onset[DARK]      # the dark samples count as good from now on
        if now is not None:
            self.tick(now)

    # ------------------------------------------------------------------ state
    def _target(self, now: float) -> tuple[str, float | None]:
        """-> (the state the conditions ask for now, when its condition began). Called with the lock held."""
        if self.last_frame_t is not None:
            if now - self.last_frame_t >= NO_FRAMES_S:
                return NO_FRAMES, self.last_frame_t
        elif self.expected_since is not None and now - self.expected_since >= NO_FRAMES_S:
            return NO_FRAMES, self.expected_since
        for k in _PRIORITY[1:]:
            if k == DARK and self.dark_ok:
                continue
            since = self.onset[k]
            if k == FROZEN and (self.last_frame_t is None or now - self.last_frame_t > FROZEN_ARRIVAL_S):
                continue
            if since is not None and now - since >= _HOLD_S[k]:
                return k, since
        return OK, self.good_since

    def tick(self, now: float) -> dict | None:
        """Re-evaluates the state at `now`. -> the event emitted on a change, else None."""
        with self.lock:
            target, since = self._target(now)
            prev = self.state
            if target == prev:
                return None
            if target == OK:
                if prev == NO_FRAMES and self.good_since is None:
                    return None
                if self.good_since is None or now - self.good_since < RECOVER_S:      # hysteresis
                    return None
                since = self.good_since
            self.state, self.state_since = target, since
            detail = dict(self.detail)
            if self.last_frame_t is not None:
                detail["frame_age_s"] = round(now - self.last_frame_t, 1)
            ev = {"type": "camera_health", "state": target, "prev": prev,
                  "since_s": round(now - since, 1) if since is not None else 0.0, "t": now, "detail": detail}
        if self.emit is not None:
            self.emit(ev)
        return ev

    def snapshot(self, now: float) -> dict:
        """{"state", "since_s", "dark_ok", "detail"} for /api/state."""
        with self.lock:
            detail = dict(self.detail)
            if self.last_frame_t is not None:
                detail["frame_age_s"] = round(now - self.last_frame_t, 1)
            return {"state": self.state, "since_s": round(now - self.state_since, 1) if self.state_since is not None else None,
                    "dark_ok": self.dark_ok, "detail": detail}
