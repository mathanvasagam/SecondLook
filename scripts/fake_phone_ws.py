"""T155: a stand-in for the phone page: streams a video file to the live server's /ws/cam at real speed, the way
src/secondlook/watch/static/cam.html does (same message formats, docs/LIVE_CLOUD_DESIGN.md).

    python-ml scripts/fake_phone_ws.py clip.mp4 --url https://<lv-live>.modal.run --key <key> [--fps 16] [--loop]
    python-ml scripts/fake_phone_ws.py clip.mp4 --url http://127.0.0.1:8790 --key test

Prints a summary line (frames sent, pongs, alerts received, close code) at the end."""
import argparse
import asyncio
import json
import random
import struct
import sys
import time
from collections.abc import Iterator
from urllib.parse import urlparse

import cv2

import _path  # noqa: F401

PING_EVERY_S = 2.0
CLOCK_OFFSET_MS = 7_000_000.0      # the fake phone's clock is not the server's
FPS = 16.0                         # T235: the camera page's rate since T232 (was 6)
INFLIGHT_MAX = 8                   # T329: frames sent and not acked yet; a frame over this is dropped, not queued (capture.js T278)


def encode_frame(seq: int, t_capture_ms: float, jpeg: bytes, w: int, h: int) -> bytes:
    """4-byte big-endian header length, the JSON header, the JPEG bytes."""
    head = json.dumps({"type": "frame", "seq": seq, "t_capture_ms": t_capture_ms, "w": w, "h": h}).encode()
    return struct.pack(">I", len(head)) + head + jpeg


def ws_url(url: str, key: str | None = None) -> str:
    """http(s)://host[:port][/base] or ws(s)://... -> ws(s)://host[:port][/base]/ws/cam. T225: the key is not in the URL (`key_headers`)."""
    u = urlparse(url)
    scheme = {"http": "ws", "https": "wss"}.get(u.scheme, u.scheme)
    return f"{scheme}://{u.netloc}{u.path.rstrip('/')}/ws/cam"


def key_headers(key: str) -> dict[str, str]:
    return {"X-LV-Key": key}


def ack_seen(pending: set[int], seq) -> None:
    """T329: an ack for `seq` settles that frame and every earlier one (a server that acks every ACK_EVERY-th frame also clears)."""
    if isinstance(seq, int):
        pending.difference_update([s for s in pending if s <= seq])


def pace(due: float, now: float, fps: float) -> float:
    """T329: the send time of the next frame; when it is more than one frame period late the schedule skips ahead to `now`
    instead of sending the missed frames back-to-back."""
    return now if due < now - 1.0 / fps else due


def video_frames(path: str, fps: float = FPS, loop: bool = False, long_side: int = 640,
                 quality: int = 80) -> Iterator[tuple[bytes, int, int]]:
    """Frames of a video file resampled to `fps` (in video time): (jpeg, w, h). With `loop` the file repeats forever."""
    while True:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_read, next_out = 0, 0.0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                t = n_read / src_fps
                n_read += 1
                if t + 1e-9 < next_out:
                    continue
                next_out += 1.0 / fps
                h, w = bgr.shape[:2]
                s = long_side / max(h, w)
                if s < 1:
                    bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                    h, w = bgr.shape[:2]
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    yield buf.tobytes(), w, h
        finally:
            cap.release()
        if not loop:
            return


async def stream(url: str, key: str, frames: Iterator[tuple[bytes, int, int]], fps: float = FPS,
                 device: str = "fake-phone", stop: asyncio.Event | None = None, max_frames: int | None = None,
                 delay_ms: float = 0.0, drop: float = 0.0, disconnect_after_s: float | None = None,
                 rng: random.Random | None = None, cam_id: str | None = None, on_sent=None) -> dict:
    """Connect to /ws/cam, say hello, ping every 2 s, send `frames` at `fps` in real time, collect what the server sends.
    Bad-network options: `delay_ms` holds every frame and ping that long before it is sent (the capture time stays the
    original, so the server sees old frames); `drop` is the probability that a frame is not sent (its seq is skipped);
    `disconnect_after_s` closes the socket that many seconds after the start (`disconnected` is then True). `on_sent(i, t_mono,
    t_capture_ms)` is called after frame i went out (the latency study's falls mode times the fall onset by it).
    T329: the hello asks for an ack of every frame (`ack_each`); a frame due while INFLIGHT_MAX frames are un-acked is dropped
    (counted in `dropped`); a late schedule skips ahead (`pace`); compression is off (JPEGs do not deflate); the OpenCV
    generator runs in a thread (`asyncio.to_thread`).
    -> {"sent", "dropped", "disconnected", "pongs", "acks", "alerts", "status", "errors", "close_code", "rtt_ms"}"""
    from websockets.asyncio.client import connect
    out: dict = {"sent": 0, "dropped": 0, "disconnected": False, "pongs": 0, "acks": 0, "alerts": [], "status": [],
                 "errors": [], "close_code": None, "rtt_ms": []}
    stop = stop or asyncio.Event()
    rng = rng or random.Random(0)

    def phone_ms() -> float:
        return time.monotonic() * 1000.0 + CLOCK_OFFSET_MS

    pending: set[int] = set()
    async with connect(ws_url(url), max_size=None, additional_headers=key_headers(key), compression=None) as ws:
        first = await asyncio.to_thread(next, frames, None)
        w0, h0 = (first[1], first[2]) if first else (0, 0)
        hello = {"type": "hello", "device": device, "w": w0, "h": h0, "ack_each": True}
        if cam_id:
            hello["cam_id"] = cam_id      # a fixed camera (the RTSP bridge) keeps its id across reconnects
        await ws.send(json.dumps(hello))

        async def receiver() -> None:
            try:
                async for raw in ws:
                    m = json.loads(raw)
                    kind = m.get("type")
                    if kind == "pong":
                        out["pongs"] += 1
                        out["rtt_ms"].append(phone_ms() - m["t_ms"])
                    elif kind == "ack":
                        out["acks"] += 1
                        ack_seen(pending, m.get("seq"))
                    elif kind == "alert":
                        out["alerts"].append(m)
                    elif kind == "status":
                        out["status"].append(m)
                    elif kind == "error":
                        out["errors"].append(m.get("reason"))
            except Exception:  # noqa: BLE001, S110 - the socket ended; the close code is read below
                pass
            finally:
                stop.set()

        async def deliver(msg: str | bytes) -> None:
            await asyncio.sleep(delay_ms / 1000.0)
            try:
                await ws.send(msg)
            except Exception:  # noqa: BLE001, S110 - the socket closed while the message was held back
                pass

        async def send(msg: str | bytes) -> None:
            """Straight away, or (delay_ms) held back in its own task so the frame rate is unchanged."""
            if delay_ms:
                tasks.append(asyncio.create_task(deliver(msg)))
            else:
                await ws.send(msg)

        async def pinger() -> None:
            last_rtt = None
            while not stop.is_set():
                await send(json.dumps({"type": "ping", "t_ms": phone_ms(), "rtt_ms": last_rtt}))
                await asyncio.sleep(PING_EVERY_S)
                last_rtt = out["rtt_ms"][-1] if out["rtt_ms"] else None

        tasks = [asyncio.create_task(receiver()), asyncio.create_task(pinger())]
        try:
            t_start, i = time.monotonic(), 0
            due = t_start
            item = first
            while item is not None and not stop.is_set() and (max_frames is None or i < max_frames):
                due = pace(due, time.monotonic(), fps)
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                if disconnect_after_s is not None and time.monotonic() - t_start >= disconnect_after_s:
                    out["disconnected"] = True
                    await ws.close()
                    break
                jpeg, w, h = item
                if (drop > 0 and rng.random() < drop) or len(pending) >= INFLIGHT_MAX:
                    out["dropped"] += 1
                else:
                    pending.add(i)
                    t_cap = phone_ms()
                    await send(encode_frame(i, t_cap, jpeg, w, h))
                    out["sent"] += 1
                    if on_sent is not None:
                        on_sent(i, time.monotonic(), t_cap)
                i += 1
                due += 1.0 / fps
                item = await asyncio.to_thread(next, frames, None)
            if not stop.is_set():
                await asyncio.sleep(0.3 + delay_ms / 1000.0)      # let the held-back messages and the last replies arrive
        finally:
            for t in tasks:
                t.cancel()
            out["close_code"] = ws.close_code
    return out


async def stream_with_reconnect(url: str, key: str, frames: Iterator[tuple[bytes, int, int]], fps: float = FPS,
                                disconnect_after_s: float | None = None, reconnect_after_s: float = 2.0,
                                max_frames: int | None = None, **kw) -> dict:
    """`stream`, and when `disconnect_after_s` ends the first connection: wait `reconnect_after_s`, connect again and send
    the rest (`max_frames` counts both legs). The result adds the second leg's counts and lists to the first's;
    `reconnected` is True when the second connection was made."""
    first = await stream(url, key, frames, fps, max_frames=max_frames, disconnect_after_s=disconnect_after_s, **kw)
    first["reconnected"] = False
    if not first["disconnected"]:
        return first
    await asyncio.sleep(reconnect_after_s)
    left = None if max_frames is None else max(0, max_frames - first["sent"] - first["dropped"])
    second = await stream(url, key, frames, fps, max_frames=left, **kw)
    for k in ("sent", "dropped", "pongs", "acks"):
        first[k] += second[k]
    for k in ("alerts", "status", "errors", "rtt_ms"):
        first[k] += second[k]
    first.update(reconnected=True, close_code=second["close_code"], first_close_code=first["close_code"])
    return first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--url", required=True, help="http(s)://host[:port] of the live server (ws(s):// also accepted)")
    ap.add_argument("--key", required=True)
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--loop", action="store_true", help="repeat the video until Ctrl-C")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="hold every frame and ping this long before sending it")
    ap.add_argument("--drop", type=float, default=0.0, help="probability (0-1) that a frame is not sent")
    ap.add_argument("--disconnect-after-s", type=float, default=None,
                    help="close the connection after this many seconds, wait 2 s, reconnect and go on")
    a = ap.parse_args()
    frames = video_frames(a.video, a.fps, a.loop)
    try:
        res = asyncio.run(stream_with_reconnect(a.url, a.key, frames, a.fps, disconnect_after_s=a.disconnect_after_s,
                                                max_frames=a.max_frames, delay_ms=a.delay_ms, drop=a.drop))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return
    rtt = res.pop("rtt_ms")
    res["alerts"] = [{k: m.get(k) for k in ("id", "rule", "sentence")} for m in res["alerts"]]
    res["status"] = res["status"][-1:]
    res["rtt_ms_median"] = sorted(rtt)[len(rtt) // 2] if rtt else None
    print("SUMMARY " + json.dumps(res))


if __name__ == "__main__":
    main()
