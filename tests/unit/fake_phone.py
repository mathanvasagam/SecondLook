"""A fake SecondLook Cam server (stdlib sockets) for tests and scripts/phone_cam_check.py --fake."""
from __future__ import annotations

import socket
import threading
import time
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

BOUNDARY = "secondlookframe"


def make_jpeg(i: int, w: int = 160, h: int = 90, quality: int = 90) -> bytes:
    img = np.full((h, w, 3), (i * 37) % 256, np.uint8)
    img[:, : w // 2, 2] = 200   # BGR: the left half is red-ish, so channel order is checkable
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


class FakePhone:
    def __init__(self, fps: float = 30.0, send_meta: bool = True, chunk: int = 0, api: bool = True,
                 clock_offset_ms: float = 100000.0, close_first_after: int | None = None,
                 skip_ids: set[int] | None = None, size: tuple[int, int] = (160, 90),
                 ping_delay_s: float = 0.0) -> None:
        self.fps, self.send_meta, self.chunk, self.api = fps, send_meta, chunk, api
        self.clock_offset_ms = clock_offset_ms
        self.close_first_after = close_first_after
        self.skip_ids = skip_ids or set()
        self.size = size
        self.ping_delay_s = ping_delay_s
        self.requests: list[str] = []
        self.connections = 0
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        threading.Thread(target=self._accept, daemon=True).start()

    def phone_ms(self) -> int:
        return int(time.monotonic() * 1000 + self.clock_offset_ms)

    def close(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                s, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(s,), daemon=True).start()

    def _handle(self, s: socket.socket) -> None:
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                c = s.recv(4096)
                if not c:
                    return
                data += c
            target = data.split(b" ", 2)[1].decode()
            self.requests.append(target)
            u = urlparse(target)
            if u.path == "/video":
                self.connections += 1
                self._stream(s, first=self.connections == 1)
            elif u.path == "/api/ping" and self.api:
                if self.ping_delay_s:
                    time.sleep(self.ping_delay_s)
                self._send(s, "200 OK", f'{{"t_ms": {self.phone_ms()}}}'.encode())
            elif u.path == "/api/set" and self.api:
                q = parse_qs(u.query)
                if "size" in q:
                    w, h = q["size"][0].split("x")
                    self.size = (int(w), int(h))
                self._send(s, "200 OK", b"{}")
            else:
                self._send(s, "404 Not Found", b"not found")
        except OSError:
            pass
        finally:
            try:
                s.close()
            except OSError:
                pass

    @staticmethod
    def _send(s: socket.socket, status: str, body: bytes) -> None:
        s.sendall(f"HTTP/1.0 {status}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)

    def _stream(self, s: socket.socket, first: bool) -> None:
        s.sendall(f"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary={BOUNDARY}\r\n\r\n".encode())
        i = 0
        sent = 0
        period = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set():
            if i not in self.skip_ids:
                jpg = make_jpeg(i, *self.size)
                head = f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n"
                if self.send_meta:
                    head += f"X-Frame-Id: {i}\r\nX-Capture-Ms: {self.phone_ms()}\r\n"
                msg = head.encode() + b"\r\n" + jpg + b"\r\n"
                if self.chunk:
                    for k in range(0, len(msg), self.chunk):
                        s.sendall(msg[k:k + self.chunk])
                else:
                    s.sendall(msg)
                sent += 1
                if first and self.close_first_after is not None and sent >= self.close_first_after:
                    return
            i += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
