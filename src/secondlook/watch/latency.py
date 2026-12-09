"""Latency study L1: what the alerts' stage times and the pages' `alert_seen` reports add up to, and the inline thumbnail.

`LatencyBook` keeps the last KEEP alerts: their server times (`timing`, loop seconds) and the first page report of each
({"type": "alert_seen", "id", "clock": "wall" | "mono", "recv_ms", "render_ms", "sound_ms"}: the page's times already mapped to the
server clock with its ping offset; "wall" = epoch ms (the dashboard's pong `server_ms`), "mono" = the server's monotonic ms (the
camera page's pong)). `summary()` -> p50 / p95 / n of capture_to_emit, emit_to_client, capture_to_render and recv_to_sound (seconds),
the `latency` block of /api/state.

`thumb_data_url(jpeg)`: a small JPEG of a frame (long side THUMB_SIDE) as a data URL of at most THUMB_MAX_BYTES, for the alert event.
"""
from __future__ import annotations

import base64
import collections
import math
import threading

KEEP = 50
THUMB_SIDE = 200
THUMB_MAX_BYTES = 12000
THUMB_QUALITIES = (70, 55, 40)
CLOCKS = ("wall", "mono")
MAX_SKEW_S = 120.0       # a report further than this from the emit time is a bad clock offset: not counted


def percentile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between order statistics (numpy's default); None for no data."""
    v = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        return None
    return float(x)


class LatencyBook:
    METRICS = ("capture_to_emit", "emit_to_client", "capture_to_render", "recv_to_sound")

    def __init__(self, keep: int = KEEP) -> None:
        self.keep = keep
        self._a: collections.OrderedDict = collections.OrderedDict()      # alert id -> {"timing", "seen"}
        self._lock = threading.Lock()
        self.reports = self.rejected = 0

    def on_alert(self, aid: str, timing: dict | None) -> None:
        if not aid or not isinstance(timing, dict):
            return
        with self._lock:
            self._a[aid] = {"timing": timing, "seen": None}
            self._a.move_to_end(aid)
            while len(self._a) > self.keep:
                self._a.popitem(last=False)

    def on_seen(self, msg: dict, loop_t0: float | None = None) -> dict | None:
        """One page report -> the stage seconds it gave (None: unknown alert, bad clock, or a second report of the same alert). `loop_t0`
        is the loop's start on the monotonic clock (needed for clock "mono")."""
        aid, clock = msg.get("id"), msg.get("clock")
        if not isinstance(aid, str) or clock not in CLOCKS:
            self.rejected += 1
            return None
        with self._lock:
            rec = self._a.get(aid)
            if rec is None or rec["seen"] is not None:
                return None
            tm = rec["timing"]
            emit, cap, m2w = _num(tm.get("emit")), _num(tm.get("frame_newest_capture")), _num(tm.get("mono_to_wall"))

            def loop_s(ms):
                v = _num(ms)
                if v is None:
                    return None
                if clock == "wall":
                    return None if m2w is None else v / 1000.0 - m2w
                return None if loop_t0 is None else v / 1000.0 - loop_t0
            recv, render, sound = loop_s(msg.get("recv_ms")), loop_s(msg.get("render_ms")), loop_s(msg.get("sound_ms"))
            if emit is None or recv is None or abs(recv - emit) > MAX_SKEW_S:
                self.rejected += 1
                return None
            out = {"emit_to_client": recv - emit,
                   "capture_to_render": None if render is None or cap is None else render - cap,
                   "recv_to_sound": None if sound is None else sound - recv}
            rec["seen"] = out
            self.reports += 1
            return {k: (None if v is None else round(v, 4)) for k, v in out.items()}

    def summary(self) -> dict:
        with self._lock:
            recs = list(self._a.values())
        vals: dict[str, list[float]] = {k: [] for k in self.METRICS}
        for r in recs:
            tm = r["timing"]
            emit, cap = _num(tm.get("emit")), _num(tm.get("frame_newest_capture"))
            if emit is not None and cap is not None:
                vals["capture_to_emit"].append(emit - cap)
            for k, v in (r["seen"] or {}).items():
                if v is not None:
                    vals[k].append(v)
        out: dict = {k: {"p50": _r(percentile(v, 0.5)), "p95": _r(percentile(v, 0.95)), "n": len(v)} for k, v in vals.items()}
        out["alerts"] = len(recs)
        out["reports"], out["rejected"] = self.reports, self.rejected
        return out


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def thumb_data_url(jpeg: bytes | None, side: int = THUMB_SIDE, max_bytes: int = THUMB_MAX_BYTES) -> str | None:
    """A data URL of `jpeg` shrunk to a long side of `side` px (never enlarged), re-encoded at the first quality of THUMB_QUALITIES whose data URL
    is at most `max_bytes` characters; None when it cannot be decoded or stays too large. About 2 ms for a 448 px frame (CPU)."""
    if not jpeg:
        return None
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        s = side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        for q in THUMB_QUALITIES:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
            if url is not None and len(url) <= max_bytes:
                return url
    except Exception:  # noqa: BLE001 - the stored thumbnail route stays the fallback
        return None
    return None
