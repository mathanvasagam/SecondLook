"""lv-bridge: an IP camera (RTSP; ONVIF cameras expose an RTSP address) as a SecondLook camera, with no GPU.

Reads the stream with PyAV (FFmpeg), measures motion on the CPU and sends frames to the live service's /ws/cam with the same
messages as the camera page (scripts/fake_phone_ws.py). A still scene is sent as a heartbeat of HEARTBEAT_FPS (at least 2 frames
a second: the confirm stage needs a frame within 0.6 s of every time it asks for, confirm.py RING_TOL_S); motion switches to the
full rate for at least HOLD_S. Motion is the share of pixels that changed by more than DIFF_LEVEL grey levels on a 160x120 copy,
so a small change (a hand, smoke) still counts. The stream and the socket reconnect on their own.

    LV_LIVE_KEY=... LV_RTSP_URL=rtsp://admin:secret@192.168.1.20:554/stream1 python-ml scripts/lv_bridge.py \\
        --url https://<lv-live>.modal.run --name front-door [--fps 8]

The key is read from the environment (never from the command line, where other processes can read it); so is a camera address
with a login name and password (LV_RTSP_URL; an address given as the first argument is used instead). The live service address must
be https:// or wss:// (--insecure allows http:// and ws:// for a local test). The bridge holds the full access key: the live
service's camera socket takes nothing else, so the machine that runs it must be trusted like a signed-in device. Docker:
cloud/bridge/Dockerfile.

Wake on motion (item 7, optional): with `--wake-url https://<lv-control>` the bridge keeps measuring motion while the live service
refuses the camera (it is stopping: close code 4503) or cannot be reached (stopped by idle sleep: the app is undeployed), and on motion
calls lv-control's POST /api/c/wake with a wake token in X-LV-Key (env LV_CONTROL_TOKEN, else the token derived from LV_LIVE_KEY:
`wake_token`, the same HMAC as secondlook.control.auth.wake_token; the route takes it and no other route does), at most once per
WAKE_EVERY_S. lv-control starts a session only when idle sleep stopped the last one. The socket keeps retrying meanwhile; a wake takes
a cold start (about 2-3 minutes), so what happens in that time is not watched.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import os
import re
import sys
import time
from collections.abc import Iterator

import cv2
import numpy as np

import _path  # noqa: F401
import fake_phone_ws as FP

HEARTBEAT_FPS = 2.0
HOLD_S = 5.0
DIFF_LEVEL = 12
MOTION_SHARE = 0.002        # 0.2 % of the 160x120 pixels
SMALL = (160, 120)
LONG_SIDE = 640
RECONNECT_S = 5.0
WAKE_EVERY_S = 300.0        # item 7: at most one wake call per 5 minutes (lv-control refuses more often too)
CLOSE_STOPPING = 4503       # = live_server.CLOSE_STOPPING: the live service is stopping
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


class MotionGate:
    """Decides which frames go out: every frame while there is motion (and HOLD_S after it), else one per 1/HEARTBEAT_FPS."""

    def __init__(self, fps: float, heartbeat_fps: float = HEARTBEAT_FPS, hold_s: float = HOLD_S) -> None:
        self.fps, self.heartbeat_fps, self.hold_s = fps, max(heartbeat_fps, 2.0), hold_s
        self.prev: np.ndarray | None = None
        self.last_motion = -1e9
        self.last_sent = -1e9
        self.moving = False

    @staticmethod
    def motion_share(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.count_nonzero(cv2.absdiff(a, b) > DIFF_LEVEL)) / a.size

    def step(self, bgr: np.ndarray, t: float) -> bool:
        """True when this frame (at monotonic time `t`) is to be sent."""
        g = cv2.cvtColor(cv2.resize(bgr, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.prev is not None and self.motion_share(g, self.prev) >= MOTION_SHARE:
            self.last_motion = t
        self.prev = g
        self.moving = t - self.last_motion <= self.hold_s
        rate = self.fps if self.moving else self.heartbeat_fps
        if t - self.last_sent >= 1.0 / rate - 1e-3:
            self.last_sent = t
            return True
        return False


def jpeg_of(bgr: np.ndarray, long_side: int = LONG_SIDE, quality: int = 80) -> tuple[bytes, int, int]:
    h, w = bgr.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes(), w, h


def rtsp_frames(src: str, gate: MotionGate, stop, clock=time.monotonic) -> Iterator[tuple[bytes, int, int]]:
    """Gated frames of an RTSP (or any FFmpeg) source; reconnects after RECONNECT_S when the stream ends or fails."""
    import av
    opts = {"rtsp_transport": "tcp", "stimeout": "5000000"} if src.startswith("rtsp") else {}
    while not stop():
        try:
            with av.open(src, options=opts, timeout=10.0) as box:
                vs = box.streams.video[0]
                vs.thread_type = "AUTO"
                for fr in box.decode(vs):
                    if stop():
                        return
                    bgr = fr.to_ndarray(format="bgr24")
                    if gate.step(bgr, clock()):
                        yield jpeg_of(bgr)
        except Exception as e:  # noqa: BLE001 - a camera that reboots or drops the stream is reopened
            print(f"lv-bridge: stream error: {type(e).__name__}: {redact(str(e))}", file=sys.stderr, flush=True)
        if not stop():
            time.sleep(RECONNECT_S)


def redact(text: str) -> str:
    """An RTSP address with credentials in an error message is printed without them."""
    return re.sub(r"(rtsps?://)[^@/\s]+@", r"\1***@", text)


def wake_token(key: str) -> str:
    """The token lv-control's POST /api/c/wake takes besides the key (secondlook.control.auth.wake_token): HMAC-SHA256 of a fixed
    label with the access key. The wake call never carries the key itself."""
    return hmac.new(key.encode(), b"lv-control-wake-v1", hashlib.sha256).hexdigest()


def http_wake(url: str, token: str, timeout: float = 15.0) -> int:
    """POST <lv-control>/api/c/wake with the token in X-LV-Key. -> the status code, 0 when the request failed (any failure, a
    missing httpx included: the bridge goes on sending frames)."""
    try:
        import httpx
        return httpx.post(url.rstrip("/") + "/api/c/wake", headers={"X-LV-Key": token}, timeout=timeout).status_code
    except Exception as e:  # noqa: BLE001 - a wake that failed is tried again later, never the end of the bridge
        print(f"lv-bridge: wake failed: {type(e).__name__}", file=sys.stderr, flush=True)
        return 0


SECURE_SCHEMES = ("https://", "wss://")


WAKE_SAID = {200: "the live system is already running", 202: "a session is starting (about 2-3 minutes)",
             403: "the key was refused", 409: "refused: the live system was not stopped by idle sleep (or no budget)",
             429: "refused: too soon after the last wake", 0: "lv-control could not be reached"}


class Waker:
    """Item 7: decides when to call lv-control's wake: the live service refused the camera or could not be reached, the gate saw motion,
    and the last call is at least `every_s` old. `post(url, token) -> status` is injected in the tests."""

    def __init__(self, url: str, token: str, post=http_wake, every_s: float = WAKE_EVERY_S, log=None) -> None:
        self.url, self.token, self.post, self.every_s = url, token, post, every_s
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.last = -1e18
        self.calls = 0

    @staticmethod
    def refused(close_code: int | None, error: bool) -> bool:
        """The live service is off or going off: a connection error (an undeployed app has no endpoint) or close code 4503."""
        return error or close_code == CLOSE_STOPPING

    def maybe_wake(self, refused: bool, moving: bool, now: float) -> int | None:
        """-> the status of the wake call made now, or None when none is due."""
        if not (refused and moving) or now - self.last < self.every_s:
            return None
        self.last = now
        self.calls += 1
        self.log("lv-bridge: motion while the live service is off: asking lv-control to wake it")
        code = self.post(self.url, self.token)
        self.log(f"lv-bridge: wake: {code}: {WAKE_SAID.get(code, 'unexpected answer')}")
        return code


def watch_motion(frames: Iterator, gate: MotionGate, seconds: float, clock=time.monotonic) -> bool:
    """Item 7: reads gated frames (discarded) for about `seconds` while the socket is down. -> True when the gate saw motion."""
    end, moving = clock() + seconds, gate.moving
    while clock() < end:
        if next(frames, None) is None:
            break
        moving = moving or gate.moving
    return moving


async def run(src: str, url: str, key: str, name: str, fps: float, waker: Waker | None = None) -> None:
    stopping = asyncio.Event()
    gate = MotionGate(fps)
    frames = rtsp_frames(src, gate, stopping.is_set)
    while not stopping.is_set():
        close_code, error = None, False
        try:
            out = await FP.stream(url, key, frames, fps=fps, device=f"bridge:{name}", cam_id=f"bridge-{name}")
            close_code = out["close_code"]
            print(f"lv-bridge: connection ended: sent {out['sent']}, dropped {out['dropped']}, close {close_code}",
                  file=sys.stderr, flush=True)
            if close_code == 4401:
                print("lv-bridge: the key was refused; stopping", file=sys.stderr, flush=True)
                return
        except Exception as e:  # noqa: BLE001 - the service is starting or the network dropped: try again
            error = True
            print(f"lv-bridge: socket error: {type(e).__name__}: {redact(str(e))}", file=sys.stderr, flush=True)
        if waker is not None and Waker.refused(close_code, error):
            moving = await asyncio.to_thread(watch_motion, frames, gate, RECONNECT_S)
            waker.maybe_wake(True, moving, time.monotonic())
        else:
            await asyncio.sleep(RECONNECT_S)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", nargs="?", default="",
                    help="rtsp://... address (or a video file for a test); default: env LV_RTSP_URL (keeps a password out of the process list)")
    ap.add_argument("--url", required=True, help="the live service address (https:// or wss://)")
    ap.add_argument("--insecure", action="store_true", help="allow an http:// or ws:// live service address (a local test only)")
    ap.add_argument("--name", default="ipcam", help="camera name: letters, digits, - or _")
    ap.add_argument("--fps", type=float, default=8.0, help="frames per second while there is motion (2-16)")
    ap.add_argument("--wake-url", default="", help="lv-control address (https://...): wake the live service on motion after idle sleep")
    a = ap.parse_args(argv)
    key = os.environ.get("LV_LIVE_KEY", "")
    if not key:
        print("lv-bridge: set LV_LIVE_KEY in the environment", file=sys.stderr)
        return 2
    source = a.source or os.environ.get("LV_RTSP_URL", "")
    if not source:
        print("lv-bridge: give the camera address as LV_RTSP_URL in the environment (or as the first argument)", file=sys.stderr)
        return 2
    if not a.url.startswith(SECURE_SCHEMES) and not (a.insecure and a.url.startswith(("http://", "ws://"))):
        print("lv-bridge: --url must be an https:// or wss:// address (--insecure allows http:// for a local test)", file=sys.stderr)
        return 2
    waker = None
    if a.wake_url:
        if not a.wake_url.startswith("https://"):
            print("lv-bridge: --wake-url must be an https:// address", file=sys.stderr)
            return 2
        waker = Waker(a.wake_url, os.environ.get("LV_CONTROL_TOKEN", "") or wake_token(key))
        print("lv-bridge: wake on motion is on (lv-control starts a session only after an idle sleep)", file=sys.stderr, flush=True)
    if not NAME_RE.match(a.name):
        print("lv-bridge: --name must be 1-48 letters, digits, - or _", file=sys.stderr)
        return 2
    asyncio.run(run(source, a.url, key, a.name, min(max(a.fps, 2.0), 16.0), waker))
    return 0


if __name__ == "__main__":
    sys.exit(main())
