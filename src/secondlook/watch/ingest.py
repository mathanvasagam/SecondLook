"""T53: frames in (phone MJPEG URL, video file replayed in real time, camera index), instructions in (stdin, file)."""
from __future__ import annotations

import collections
import math
import re
import statistics
import sys
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np

from secondlook.config import CameraCfg, PhoneCfg
from secondlook.types import Frame
from secondlook.watch import asd
from secondlook.watch.asd import AudioRing

LONG_SIDE = 448
BACKOFF_MIN_S = 0.5      # T215 (B-A16): wait after a failed read or frame, doubled per failure in a row
BACKOFF_MAX_S = 8.0
ERROR_LOG_S = 10.0       # at most one error line per this many seconds
KEEP_EVERY_S = 0.25      # one stored frame per this many seconds (a window uses 8 frames over 4 s)
# T318: a page's measured round trip (ms) above this is not used for the clock offset (the page drops a socket silent for 3 pings of
# 2 s: a longer round trip is a stalled socket or a bad value); the last usable one stays
MAX_RTT_MS = 6000.0
# T318: the ping offset is valid for a frame while the newest ping arrived at most this many seconds before the frame (3 pings of 2 s)
OFFSET_VALID_S = 6.0
RECV_KEPT = 512      # L1: receive times kept for the newest this many pushed frames (32 s at 16 fps)


class DeviceSource:
    """A local camera by index (cv2). Same start/read/stop as the other sources. Not tested without a camera."""

    def __init__(self, index: int) -> None:
        self.index = index
        self.cap = None
        self.n = 0

    def start(self) -> None:
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.index}")

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        ok, bgr = self.cap.read()
        if not ok:
            return None
        self.n += 1
        return Frame(self.n - 1, int(time.monotonic() * 1000), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def stop(self) -> None:
        if self.cap is not None:
            self.cap.release()


class PushSource:
    """T155: frames handed in by the live server's WebSocket handler (`push`), read by Ingest like any source. Same
    start/read/stop. Keeps the NEWEST frame only (an unread older one is replaced and counted). Frame time: the phone's
    capture time mapped to the server clock with the median offset of recent pings (`ping`), never later than the receive
    time. T318: while the offset is valid (a ping arrived at most `offset_valid_s` before the frame) the mapped time is kept
    however late the frame arrives (a delay spike does not move it to the receive time); with no ping yet the receive time;
    with only older pings the T155 rule: the receive time when the mapped time is more than `max_lag_s` older than it.
    Frames out of order (seq or capture time going back within one phone session) are dropped. `now` is the server clock in
    seconds (time.monotonic, the RealClock timeline). T318: a pushed frame's time is rounded to the ms once (`last_push_t`
    is that value), and Frame.t_ms is the same ms (Ingest uses it: frame_time_is_clock)."""

    frame_time_is_clock = True
    OFFSETS_KEPT = 15

    def __init__(self, now=time.monotonic, max_lag_s: float = 2.0, audio: bool | None = None,
                 offset_valid_s: float = OFFSET_VALID_S) -> None:
        """T183: `audio` (default: env LV_AUDIO=1) keeps the phone's 16 kHz audio in an `asd.AudioRing` on the same server
        timeline as the frames (`push_audio`, `audio_window`); off, audio is ignored."""
        self.now, self.max_lag_s, self.offset_valid_s = now, max_lag_s, offset_valid_s
        self.audio = AudioRing() if (asd.audio_enabled() if audio is None else audio) else None
        self._last_audio_seq = -1
        self.audio_dropped = 0
        self._cond = threading.Condition()
        self._pending: tuple[int, float, bytes] | None = None
        self._stopped = False
        self._idx = 0
        self._offsets: collections.deque = collections.deque(maxlen=self.OFFSETS_KEPT)
        self._arrivals: collections.deque = collections.deque(maxlen=200)
        # L1: frame time (whole ms) -> (server receive time (s), the camera's own t_capture_ms as sent, its seq)
        self._recv: collections.OrderedDict = collections.OrderedDict()
        self._last_seq = -1
        self._last_capture_ms = -math.inf
        self._last_t_ms: int | None = None      # T318: the last pushed frame time, whole ms
        self._last_ping_s = -math.inf      # T318: receive time (server clock, s) of the newest ping
        self.last_push_t: float | None = None
        self.rtt_ms: float | None = None
        self.device: str | None = None
        self.received = self.dropped_order = self.replaced = self.decode_errors = self.skipped_decode = 0
        self.min_gap_s = 0.0      # T232: set by Ingest to its keep_every_s (0: every frame is decoded)
        self._kept_s = -math.inf      # Frame time (s) of the last frame read returned

    def start(self) -> None:
        with self._cond:
            self._stopped = False

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def new_session(self, device: str | None = None) -> None:
        """A new phone connected: its seq and clock are its own."""
        with self._cond:
            self._offsets.clear()
            self._last_ping_s = -math.inf
            self._last_seq, self._last_capture_ms = -1, -math.inf
            self.rtt_ms, self.device = None, device
            self._last_audio_seq = -1
            self._pending = None      # T214: a frame of the old camera that was not read yet is not the new camera's
        if self.audio is not None:
            self.audio.clear()

    def push_audio(self, seq: int, t_capture_ms: float, pcm, recv_s: float | None = None) -> bool:
        """T183: a chunk of int16 samples whose first sample was captured at `t_capture_ms` (phone clock; mapped to the server
        clock like a frame). -> True when kept. Off (no ring), out of order (seq) or entirely old chunks are dropped."""
        if self.audio is None:
            return False
        recv = self.now() if recv_s is None else recv_s
        t = self.frame_time(t_capture_ms, recv)
        with self._cond:
            if seq <= self._last_audio_seq:
                self.audio_dropped += 1
                return False
            self._last_audio_seq = seq
        if not self.audio.add(t, pcm):
            self.audio_dropped += 1
            return False
        return True

    def audio_window(self, t0_s: float, t1_s: float):
        """Audio of [t0_s, t1_s) on the frame timeline (float32, int16 units, zeros where none); None when audio is off."""
        return None if self.audio is None else self.audio.window(t0_s, t1_s)

    def ping(self, t_ms: float, rtt_ms: float | None = None, recv_s: float | None = None) -> float:
        """A ping from the phone (its clock `t_ms` when it sent it) received now; `rtt_ms` is the round trip the phone
        measured on its previous ping (optional). One sample of offset = server time - phone time - rtt/2. -> the offset in ms.
        T318: an `rtt_ms` that is not a finite number in [0, MAX_RTT_MS] is ignored (the last usable one stays); a page that sends
        none (an older page) keeps rtt 0."""
        recv = self.now() if recv_s is None else recv_s
        with self._cond:
            if (rtt_ms is not None and not isinstance(rtt_ms, bool) and isinstance(rtt_ms, int | float) and math.isfinite(rtt_ms)
                    and 0.0 <= rtt_ms <= MAX_RTT_MS):
                self.rtt_ms = float(rtt_ms)
            self._offsets.append(recv * 1000.0 - t_ms - (self.rtt_ms or 0.0) / 2.0)
            self._last_ping_s = max(self._last_ping_s, recv)
            return statistics.median(self._offsets)

    @property
    def offset_ms(self) -> float | None:
        with self._cond:
            return statistics.median(self._offsets) if self._offsets else None

    def frame_time(self, t_capture_ms: float, recv_s: float) -> float:
        """The capture time on the server clock (s); the rule is in the class docstring (T318: no snap while the offset is valid)."""
        with self._cond:
            off = statistics.median(self._offsets) if self._offsets else None
            valid = recv_s - self._last_ping_s <= self.offset_valid_s
        if off is None:
            return recv_s
        t = min((t_capture_ms + off) / 1000.0, recv_s)
        if valid:
            return t
        return recv_s if recv_s - t > self.max_lag_s else t

    def push(self, seq: int, t_capture_ms: float, jpeg: bytes, recv_s: float | None = None) -> bool:
        """-> True when the frame was accepted (it may still be replaced by a newer one before it is read)."""
        recv = self.now() if recv_s is None else recv_s
        t = self.frame_time(t_capture_ms, recv)
        with self._cond:
            if seq <= self._last_seq or t_capture_ms < self._last_capture_ms:
                self.dropped_order += 1
                return False
            self._last_seq, self._last_capture_ms = seq, t_capture_ms
            t_ms = round(t * 1000.0)      # T318: rounded once, here; Frame.t_ms and last_push_t are this same ms
            if self._last_t_ms is not None:
                t_ms = max(t_ms, self._last_t_ms + 1)      # the buffer needs strictly increasing times
            self._last_t_ms = t_ms
            t = t_ms / 1000.0
            self.last_push_t = t      # T232: the live picture's viewers get this time (the overlay matches it)
            if self._pending is not None:
                self.replaced += 1
            self._idx += 1
            self._pending = (self._idx - 1, t, jpeg)
            self.received += 1
            self._arrivals.append(recv)
            self._recv[t_ms] = (recv, float(t_capture_ms), int(seq))
            while len(self._recv) > RECV_KEPT:
                self._recv.popitem(last=False)
            self._cond.notify()
            return True

    def frame_info(self, t: float) -> dict | None:
        """L1 (latency study): of the frame whose time is `t` (Frame.t_ms / 1000, the buffer's time): {"recv": server receive time (s,
        the `now` clock), "capture_ms": the camera's t_capture_ms as it came (its own clock, before the offset mapping), "seq"}; None
        when it is not among the last RECV_KEPT frames pushed."""
        with self._cond:
            got = self._recv.get(round(float(t) * 1000.0))
        return None if got is None else {"recv": got[0], "capture_ms": got[1], "seq": got[2]}

    def recv_time(self, t: float) -> float | None:
        """L1: the server receive time (s) of the frame of time `t` (`frame_info`), None when unknown."""
        got = self.frame_info(t)
        return None if got is None else got["recv"]

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._pending is not None or self._stopped, timeout_s)
            item, self._pending = self._pending, None
        if item is None:
            return None
        idx, t, jpeg = item
        t_ms = round(t * 1000.0)      # T318: t is already whole ms (push); round, not floor, so float error never takes off 1 ms
        # T232 (B4): a frame Ingest would not store (its keep rule: Frame time minus the last stored one below `min_gap_s`, the same
        # expression) is not decoded: at 16 fps in, 12 of 16 decodes were thrown away. The frames stored are the same as before.
        if self.min_gap_s > 0 and t_ms / 1000.0 - self._kept_s < self.min_gap_s:
            with self._cond:
                self.skipped_decode += 1
            return None
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            with self._cond:
                self.decode_errors += 1
            return None
        self._kept_s = t_ms / 1000.0
        return Frame(idx, t_ms, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def fps_in(self, window_s: float = 3.0) -> float:
        """Frames received per second over the last `window_s` seconds."""
        now = self.now()
        with self._cond:
            n = sum(1 for t in self._arrivals if now - t <= window_s)
        return n / window_s

    def stats(self) -> dict:
        with self._cond:
            return {"eof": self._stopped, "received": self.received, "dropped_order": self.dropped_order,
                    "replaced": self.replaced, "decode_errors": self.decode_errors, "rtt_ms": self.rtt_ms,
                    "skipped_decode": self.skipped_decode}


def make_source(spec: str):
    """phone URL (http://host:port/path) | camera index | video file."""
    from secondlook import capture
    if spec.startswith("http://"):
        u = urlparse(spec)
        ph = PhoneCfg(host=u.hostname, port=u.port or 8080, path=u.path or "/video")
        return capture.PhoneMjpegSource(CameraCfg(source="phone_wifi", phone=ph))
    if re.fullmatch(r"\d+", spec):
        return DeviceSource(int(spec))
    return capture.VideoFileSource(spec, realtime=True, loop=False)


def shrink(rgb, long_side: int = LONG_SIDE):
    """The frame with its long side at most `long_side` (INTER_AREA; never enlarged)."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return rgb


def encode_bgr(bgr) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("jpeg encoding failed")
    return buf.tobytes()


def to_jpeg(rgb, long_side: int = LONG_SIDE) -> bytes:
    return encode_bgr(shrink(rgb, long_side)[:, :, ::-1])


class Ingest:
    """Reads the source in a thread and stores a JPEG about every KEEP_EVERY_S seconds in the buffer. T238: with `all_frames` every
    frame read is stored; the ones that rule picks are stored as KEPT (`FrameBuffer.add(..., keep=True)`, the same frames as without
    it), the others with keep=False (the tracker and SAM read them, the windows do not)."""

    def __init__(self, source, buffer, clock, keep_every_s: float = KEEP_EVERY_S, all_frames: bool = False,
                 keep_decoded: bool = False) -> None:
        """T246: `keep_decoded` (C-45, switch --decode-once) keeps the newest stored frame's array as stored (BGR, at most LONG_SIDE) for
        the tracker (`newest_decoded`), so it does not decode the JPEG again. `on_store` callables run after every stored frame (C-46,
        switch --push-on-frame: the frame pusher's wake-up)."""
        self.src, self.buf, self.clock = source, buffer, clock
        self.keep_every_s = keep_every_s      # T85: 0 stores every frame (the focus trace sweep)
        self.all_frames = all_frames
        self.keep_decoded = keep_decoded
        self._decoded: tuple[float, object] | None = None
        self._dlock = threading.Lock()
        self.on_store: list = []
        self.on_frame: list = []      # callables (rgb, t) per stored frame (the camera health watchdog); one that raises is ignored
        self.masks = None             # item 9: callable -> zones.Zone list; `ignore` polygons are painted over before anything sees a frame
        self.stored = self.kept = 0      # T238: frames stored, of them kept
        self.done = threading.Event()
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ingest", daemon=True)
        self.error: str | None = None
        self.n_errors = 0
        self._logged_error = -ERROR_LOG_S

    def start(self) -> None:
        if hasattr(self.src, "min_gap_s") and getattr(self.src, "frame_time_is_clock", False):
            # T232: the PushSource does not decode what this would not store (T238: with all_frames everything is stored)
            self.src.min_gap_s = 0.0 if self.all_frames else self.keep_every_s
        self.src.start()
        self.thread.start()

    def _run(self) -> None:
        last = last_any = -1e9
        backoff = BACKOFF_MIN_S
        try:
            while not self.stop_flag.is_set():
                try:
                    f = self.src.read(1.0)
                    if f is None:
                        if getattr(self.src, "stats", None) and self.src.stats().get("eof"):
                            break
                        continue
                    now = f.t_ms / 1000.0 if getattr(self.src, "frame_time_is_clock", False) else self.clock.now()
                    if now - last >= self.keep_every_s:
                        self._store(now, f.rgb, True)
                        last = last_any = now
                        self.stored += 1
                        self.kept += 1
                    elif self.all_frames and now > last_any:      # T238: between two kept frames, never back in time
                        self._store(now, f.rgb, False)
                        last_any = now
                        self.stored += 1
                    backoff = BACKOFF_MIN_S
                except Exception as e:  # noqa: BLE001
                    # T215 (B-A16): a bad frame or a read error does not end the thread: logged (rate limited), retried with back-off;
                    # `error` keeps the last one and `n_errors` counts them (the live server shows both)
                    self.error = f"{type(e).__name__}: {e}"
                    self.n_errors += 1
                    now_m = time.monotonic()
                    if now_m - self._logged_error >= ERROR_LOG_S:
                        self._logged_error = now_m
                        print(f"[lv-live] ingest error ({self.n_errors} so far, retrying): {self.error}", flush=True)
                    self.stop_flag.wait(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_S)
        finally:
            self.done.set()

    def _masked(self, rgb):
        """Item 9: the frame with the privacy masks painted over (the input itself when there are none)."""
        if self.masks is None:
            return rgb
        try:
            zones = self.masks()
        except Exception:  # noqa: BLE001 - a zone store failure must not stop ingest; the frame is dropped instead of leaking
            return None
        if not zones or not any(z.kind == "ignore" for z in zones):
            return rgb
        from secondlook.watch.zones import paint_masks
        return paint_masks(rgb, zones)

    def _store(self, t: float, rgb, keep: bool) -> None:
        rgb = self._masked(rgb)      # item 9: before the decoded copy, the buffer, the keyframes and every on_frame reader
        if rgb is None:
            return
        bgr = shrink(rgb)[:, :, ::-1]      # T318: one shrink per stored frame; the JPEG is the same as to_jpeg(rgb)
        if self.keep_decoded:           # T246 (C-45): the array the JPEG was made of (BGR, contiguous) before the buffer has the frame
            bgr = np.ascontiguousarray(bgr)
            with self._dlock:
                self._decoded = (t, bgr)
        jpeg = encode_bgr(bgr)
        if keep:
            self.buf.add(t, jpeg)
        else:
            self.buf.add(t, jpeg, keep=False)
        for cb in list(self.on_store):
            cb()
        for cb in list(self.on_frame):
            try:
                cb(rgb, t)
            except Exception:  # noqa: BLE001, S110 - a health check never affects ingest
                pass

    def recv_time(self, t: float) -> float | None:
        """L1: when the server received the stored frame of time `t` (a push source only; None otherwise or when unknown)."""
        fn = getattr(self.src, "recv_time", None)
        return None if fn is None else fn(t)

    def frame_info(self, t: float) -> dict | None:
        """L1: PushSource.frame_info of the stored frame of time `t` (None for another source)."""
        fn = getattr(self.src, "frame_info", None)
        return None if fn is None else fn(t)

    def newest_decoded(self, t: float | None = None):
        """T246 (C-45): the BGR array of the newest stored frame, when its time is `t` (any time when None); else None."""
        with self._dlock:
            got = self._decoded
        if got is None or (t is not None and got[0] != t):
            return None
        return got[1]

    def stop(self) -> None:
        self.stop_flag.set()
        self.src.stop()


def parse_instruction_file(text: str) -> list[tuple[float, str]]:
    """Lines '<seconds> <text>'; blank lines and lines starting with # are skipped."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        head, _, rest = line.partition(" ")
        try:
            out.append((float(head), rest.strip()))
        except ValueError as e:
            raise ValueError(f"instructions file line {n}: expected '<seconds> <text>', got {line!r}") from e
        if not rest.strip():
            raise ValueError(f"instructions file line {n}: no text after the seconds")
    return sorted(out, key=lambda x: x[0])


def feed_file(entries: list[tuple[float, str]], loop, clock, stop: threading.Event) -> threading.Thread:
    def run() -> None:
        t0 = clock.now()
        for at, text in entries:
            while clock.now() - t0 < at:
                if stop.wait(0.05):
                    return
            loop.submit(text)

    th = threading.Thread(target=run, name="instructions-file", daemon=True)
    th.start()
    return th


def feed_stdin(loop) -> threading.Thread:
    def run() -> None:
        for line in sys.stdin:
            loop.submit(line)

    th = threading.Thread(target=run, name="stdin", daemon=True)
    th.start()
    return th
