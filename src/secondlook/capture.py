"""Camera source: MJPEG over HTTP, over USB (adb forward) or Wi-Fi.

The multipart stream is parsed here, over a plain socket, so the per-frame headers (X-Frame-Id,
X-Capture-Ms) stay visible and no frame is buffered behind the consumer (latest wins).
This is the only module that reads `cfg.camera`. The `device` source belongs to T4/T9.
"""
from __future__ import annotations

import collections
import http.client
import json
import logging
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from secondlook.clock import StrictlyIncreasing, now_ms
from secondlook.config import CameraCfg
from secondlook.types import Frame

log = logging.getLogger(__name__)

_MAX_HEADER = 16384
_MAX_BODY = 32 * 1024 * 1024


class MjpegParser:
    """Incremental multipart/x-mixed-replace parser. feed(bytes) -> [(headers, jpeg_bytes)], any chunking."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[tuple[dict[str, str], bytes]]:
        self._buf += data
        out: list[tuple[dict[str, str], bytes]] = []
        while True:
            end = self._buf.find(b"\r\n\r\n")
            if end < 0:
                if len(self._buf) > _MAX_HEADER:
                    raise ValueError("no part header found")
                return out
            headers: dict[str, str] = {}
            for line in bytes(self._buf[:end]).decode("latin-1").split("\r\n"):
                if ":" in line and not line.startswith("--"):
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            if "content-length" not in headers:
                raise ValueError("part without Content-Length")
            n = int(headers["content-length"])
            if not 0 < n <= _MAX_BODY:
                raise ValueError(f"bad Content-Length {n}")
            if len(self._buf) < end + 4 + n:
                return out
            body = bytes(self._buf[end + 4:end + 4 + n])
            del self._buf[:end + 4 + n]
            out.append((headers, body))


@dataclass
class _Pending:
    rgb: np.ndarray
    t_ms: int
    meta: dict[str, int] | None


def _meta(headers: dict[str, str]) -> dict[str, int] | None:
    try:
        return {"frame_id": int(headers["x-frame-id"]), "capture_ms": int(headers["x-capture-ms"])}
    except (KeyError, ValueError):
        return None


class PhoneMjpegSource:
    def __init__(self, cam: CameraCfg) -> None:
        if cam.source not in ("phone_usb", "phone_wifi"):
            raise ValueError(f"PhoneMjpegSource needs camera.source phone_usb or phone_wifi, got {cam.source!r}")
        self._cam = cam
        self._ph = cam.phone
        if cam.source == "phone_wifi" and not self._ph.host:
            raise ValueError("camera.source phone_wifi needs camera.phone.host (the phone's address)")
        self.host = "127.0.0.1" if cam.source == "phone_usb" else str(self._ph.host)
        self.port = self._ph.port
        self.last_meta: dict[str, int] | None = None
        self._cv = threading.Condition()
        self._pending: _Pending | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._mono = StrictlyIncreasing()
        self._delivered = 0
        # stats
        self._received = 0
        self._gaps = 0
        self._last_id: int | None = None
        self._reconnects = 0
        self._stale = 0
        self._bytes = 0
        self._jpeg_bytes = 0
        self._decode_ms = 0.0
        self._recv_times: collections.deque[float] = collections.deque()
        self.size: tuple[int, int] | None = None

    # ------------------------------------------------------------------ control
    def _adb_forward(self) -> None:
        if shutil.which("adb") is None:
            raise RuntimeError(
                "adb was not found on the PATH. Either install adb (sudo apt install adb) and enable USB "
                "debugging on the phone, or turn on USB tethering on the phone and use camera.source "
                "phone_wifi with camera.phone.host set to the tethering address (shown in the app)."
            )
        subprocess.run(
            ["adb", "forward", f"tcp:{self.port}", f"tcp:{self.port}"],
            check=True, capture_output=True, timeout=10,
        )

    def _get(self, path: str, timeout: float | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self._ph.connect_timeout_s)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def _configure_phone(self) -> None:
        try:
            status, _ = self._get(f"/api/set?size={self._ph.width}x{self._ph.height}&quality={self._ph.quality}")
        except OSError as e:
            log.warning("phone /api/set failed: %s", e)
            return
        if status == 404:
            log.warning("phone app has no /api/set (old app): using its own size and quality")
        elif status != 200:
            log.warning("phone /api/set returned HTTP %d", status)

    def start(self) -> None:
        if self._thread is not None:
            return
        if self._cam.source == "phone_usb" and self._ph.adb_forward:
            self._adb_forward()
        self._configure_phone()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="phone-mjpeg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        s = self._sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None

    # ------------------------------------------------------------------ reader thread
    def _run(self) -> None:
        backoff = 0.2
        first = True
        before = 0
        while not self._stop.is_set():
            try:
                if not first:
                    self._reconnects += 1
                first = False
                before = self._received
                self._stream_once()
            except (OSError, ValueError) as e:
                if self._stop.is_set():
                    break
                log.warning("phone stream lost: %s", e)
                if self._received > before:  # the connection worked for a while: start the back-off again
                    backoff = 0.2
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, 2.0)

    def _stream_once(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self._ph.connect_timeout_s)
        self._sock = sock
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(max(2.0, 2 * self._ph.connect_timeout_s))
            sock.sendall(
                f"GET {self._ph.path} HTTP/1.0\r\nHost: {self.host}:{self.port}\r\nConnection: close\r\n\r\n".encode()
            )
            head = bytearray()
            while b"\r\n\r\n" not in head:
                chunk = sock.recv(4096)
                if not chunk:
                    raise ConnectionError("closed before HTTP headers")
                head += chunk
                if len(head) > _MAX_HEADER:
                    raise ValueError("HTTP header too long")
            h, _, rest = bytes(head).partition(b"\r\n\r\n")
            status_line = h.split(b"\r\n", 1)[0].decode("latin-1")
            if " 200" not in status_line:
                raise ConnectionError(f"HTTP status: {status_line}")
            parser = MjpegParser()
            data = rest
            while not self._stop.is_set():
                if data:
                    self._bytes += len(data)
                    for headers, body in parser.feed(data):
                        self._on_part(headers, body)
                data = sock.recv(65536)
                if not data:
                    raise ConnectionError("stream closed by the phone")
        finally:
            self._sock = None
            sock.close()

    def _on_part(self, headers: dict[str, str], body: bytes) -> None:
        t_ms = self._mono(now_ms())
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            log.warning("undecodable JPEG part (%d bytes) dropped", len(body))
            return
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        dt = (time.perf_counter() - t0) * 1000
        meta = _meta(headers)
        now = time.monotonic()
        with self._cv:
            self._received += 1
            self._jpeg_bytes += len(body)
            self._decode_ms += dt
            self.size = (rgb.shape[1], rgb.shape[0])
            self._recv_times.append(now)
            while self._recv_times and now - self._recv_times[0] > 1.0:
                self._recv_times.popleft()
            if meta is not None:
                fid = meta["frame_id"]
                if self._last_id is not None and fid > self._last_id + 1:
                    self._gaps += fid - self._last_id - 1
                self._last_id = fid
            self._pending = _Pending(rgb, t_ms, meta)   # latest wins: an unread frame is replaced
            self._cv.notify_all()

    # ------------------------------------------------------------------ consumer
    def read(self, timeout_s: float = 1.0) -> Frame | None:
        """Newest frame not yet delivered, waiting up to timeout_s; None on timeout.

        A frame older than camera.phone.stale_ms when read is discarded (counted as stale)."""
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while True:
                p = self._pending
                if p is not None:
                    self._pending = None
                    if now_ms() - p.t_ms > self._ph.stale_ms:
                        self._stale += 1
                        continue
                    f = Frame(idx=self._delivered, t_ms=p.t_ms, rgb=p.rgb)
                    self._delivered += 1
                    self.last_meta = p.meta
                    return f
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set():
                    return None
                self._cv.wait(left)

    def stats(self) -> dict[str, Any]:
        with self._cv:
            n = self._received
            now = time.monotonic()
            rate = sum(1 for t in self._recv_times if now - t <= 1.0)
            return {
                "frames_received": n,
                "frames_delivered": self._delivered,
                "frames_stale_dropped": self._stale,
                "frame_id_gaps": self._gaps,
                "reconnects": self._reconnects,
                "bytes_received": self._bytes,
                "mean_jpeg_bytes": self._jpeg_bytes / n if n else 0.0,
                "decode_ms_mean": self._decode_ms / n if n else 0.0,
                "recv_rate_1s": float(rate),
            }

    def clock_offset(self, n: int = 20) -> tuple[float, float]:
        """(phone minus laptop clock offset in ms, round-trip delay in ms) from the smallest-delay ping of n."""
        best: tuple[float, float] | None = None
        for _ in range(n):
            t0 = time.monotonic_ns() / 1e6
            status, body = self._get("/api/ping")
            t1 = time.monotonic_ns() / 1e6
            if status != 200:
                raise ConnectionError(f"/api/ping returned HTTP {status}")
            phone = float(json.loads(body)["t_ms"])
            delay = t1 - t0
            if best is None or delay < best[1]:
                best = (phone - (t0 + t1) / 2, delay)
        if best is None:
            raise ValueError("n must be >= 1")
        return best


class VideoFileSource:
    """A video file as a camera (PyAV). Same start/read/stop/stats as the phone source.

    realtime=True: frames are emitted at the file's timestamps and the newest wins. realtime=False: no pacing, and
    the decoder waits until a frame is read, so nothing is dropped. loop=True restarts at the end of the file.
    Frame.t_ms is the monotonic clock when the frame is emitted (strictly increasing across loops)."""

    def __init__(self, path: str, realtime: bool = True, loop: bool = True) -> None:
        self.path, self.realtime, self.loop = str(path), realtime, loop
        self.last_meta: dict[str, int] | None = None
        self.size: tuple[int, int] | None = None
        self._cv = threading.Condition()
        self._pending: _Pending | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mono = StrictlyIncreasing()
        self._delivered = 0
        self._received = 0
        self._replaced = 0
        self._eof = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._eof = False
        self._thread = threading.Thread(target=self._run, name="video-file", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None

    def _run(self) -> None:
        import av
        try:
            while not self._stop.is_set():
                wall0 = time.monotonic()
                n = 0
                with av.open(self.path) as c:
                    first_pts = None
                    for f in c.decode(c.streams.video[0]):
                        if self._stop.is_set():
                            return
                        pts = float(f.time) if f.time is not None else n / 30.0
                        first_pts = pts if first_pts is None else first_pts
                        if self.realtime:
                            delay = wall0 + (pts - first_pts) - time.monotonic()
                            if delay > 0 and self._stop.wait(delay):
                                return
                        self._emit(np.ascontiguousarray(f.to_ndarray(format="rgb24")))
                        n += 1
                if not self.loop or n == 0:
                    break
        except Exception:
            log.exception("video file source failed")
        finally:
            with self._cv:
                self._eof = True
                self._cv.notify_all()

    def _emit(self, rgb: np.ndarray) -> None:
        with self._cv:
            if not self.realtime:
                while self._pending is not None and not self._stop.is_set():
                    self._cv.wait(0.1)
            elif self._pending is not None:
                self._replaced += 1
            self._received += 1
            self.size = (rgb.shape[1], rgb.shape[0])
            self._pending = _Pending(rgb, self._mono(now_ms()), None)
            self._cv.notify_all()

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while True:
                p = self._pending
                if p is not None:
                    self._pending = None
                    self._cv.notify_all()
                    f = Frame(idx=self._delivered, t_ms=p.t_ms, rgb=p.rgb)
                    self._delivered += 1
                    return f
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set() or self._eof:
                    return None
                self._cv.wait(left)

    def stats(self) -> dict[str, Any]:
        with self._cv:
            return {"frames_received": self._received, "frames_delivered": self._delivered,
                    "frames_replaced_dropped": self._replaced, "eof": self._eof}


def make_source(cam: CameraCfg) -> PhoneMjpegSource | VideoFileSource:
    if cam.source == "device":
        raise NotImplementedError("device camera: T4/T9")
    if cam.source == "video":
        if not cam.video_path:
            raise ValueError("camera.source video needs camera.video_path")
        return VideoFileSource(cam.video_path)
    return PhoneMjpegSource(cam)
