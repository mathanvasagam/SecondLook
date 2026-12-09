"""T155: ingest.PushSource: newest frame kept, frame time from the phone clock mapped by ping offsets, out-of-order drops."""
import threading
import time

import cv2
import numpy as np

from secondlook.watch.ingest import Ingest, PushSource
from secondlook.watch.loop import FrameBuffer

PHONE_AHEAD_MS = 5_000_000.0      # the phone's clock reads this much more than the server's (ms)


def jpeg(i: int = 0, w: int = 32, h: int = 24) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), (i * 30) % 256, np.uint8))
    assert ok
    return buf.tobytes()


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def phone_ms(server_s: float) -> float:
    return server_s * 1000.0 + PHONE_AHEAD_MS


def ping_n(src: PushSource, server_s: float, n: int = 5, delay_s: float = 0.02, rtt_ms: float | None = 40.0) -> None:
    """n pings whose one-way delay is `delay_s`: the phone sent each at server time (s) - delay."""
    for k in range(n):
        s = server_s + k
        src.ping(phone_ms(s - delay_s), rtt_ms, recv_s=s)


def test_frame_time_is_capture_time_on_the_server_clock():
    src = PushSource(now=Clock())
    ping_n(src, 100.0, delay_s=0.02, rtt_ms=40.0)
    assert abs(src.offset_ms - (-PHONE_AHEAD_MS)) < 1e-6
    # captured at server time 105.00, arrives 0.3 s later
    assert src.push(0, phone_ms(105.0), jpeg(), recv_s=105.3)
    f = src.read(0.1)
    assert f is not None and abs(f.t_ms / 1000.0 - 105.0) < 1e-3


def test_median_ignores_one_slow_ping():
    src = PushSource(now=Clock())
    ping_n(src, 100.0, n=5)
    src.ping(phone_ms(110.0 - 0.9), 40.0, recv_s=110.0)       # one ping delayed by 0.9 s
    assert abs(src.offset_ms - (-PHONE_AHEAD_MS)) < 1e-6


def test_no_ping_yet_uses_receive_time():
    src = PushSource(now=Clock())
    assert src.push(0, phone_ms(1.0), jpeg(), recv_s=120.0)
    assert abs(src.read(0.1).t_ms / 1000.0 - 120.0) < 1e-3


def test_mapped_time_never_later_than_receive_and_stale_offsets_fall_back():
    src = PushSource(now=Clock(), max_lag_s=2.0)
    ping_n(src, 100.0)
    src.push(0, phone_ms(130.0), jpeg(), recv_s=129.0)         # "captured" after it arrived: clamped to the receive time
    assert abs(src.read(0.1).t_ms / 1000.0 - 129.0) < 1e-3
    src2 = PushSource(now=Clock(), max_lag_s=2.0)
    ping_n(src2, 100.0)
    src2.push(0, phone_ms(120.0), jpeg(), recv_s=129.5)        # 9.5 s old: the offset is not trusted, receive time
    assert abs(src2.read(0.1).t_ms / 1000.0 - 129.5) < 1e-3


def test_out_of_order_frames_are_dropped():
    src = PushSource(now=Clock())
    ping_n(src, 100.0)
    assert src.push(5, phone_ms(105.0), jpeg(), recv_s=105.1)
    assert not src.push(5, phone_ms(105.2), jpeg(), recv_s=105.3)      # same seq
    assert not src.push(4, phone_ms(105.3), jpeg(), recv_s=105.4)      # earlier seq
    assert not src.push(6, phone_ms(104.9), jpeg(), recv_s=105.5)      # later seq, earlier capture time
    assert src.push(7, phone_ms(105.6), jpeg(), recv_s=105.7)
    assert src.stats()["dropped_order"] == 3 and src.stats()["received"] == 2


def test_times_strictly_increase_even_for_equal_capture_times():
    src = PushSource(now=Clock())
    src.push(0, 1000.0, jpeg(), recv_s=100.0)
    t0 = src.read(0.1).t_ms
    src.push(1, 1000.0, jpeg(), recv_s=100.0)
    assert src.read(0.1).t_ms > t0


def test_newest_frame_is_kept():
    src = PushSource(now=Clock())
    for i in range(3):
        src.push(i, 1000.0 + i, jpeg(i), recv_s=100.0 + i)
    f = src.read(0.1)
    assert f.idx == 2 and src.stats()["replaced"] == 2
    assert src.read(0.05) is None                                       # nothing newer: times out


def test_new_session_resets_seq_and_offsets():
    src = PushSource(now=Clock())
    ping_n(src, 100.0)
    src.push(50, phone_ms(110.0), jpeg(), recv_s=110.1)
    src.read(0.1)
    src.new_session("second")
    assert src.offset_ms is None and src.device == "second"
    assert src.push(0, 5.0, jpeg(), recv_s=111.0)                       # seq 0 again, another phone clock


def test_rgb_order_and_decode_errors_and_stop():
    src = PushSource(now=Clock())
    img = np.zeros((24, 32, 3), np.uint8)
    img[:, :, 0] = 255                                                  # blue in BGR
    _ok, buf = cv2.imencode(".jpg", img)
    src.push(0, 1.0, buf.tobytes(), recv_s=100.0)
    f = src.read(0.1)
    assert f.rgb.shape == (24, 32, 3) and f.rgb[0, 0, 2] > 200 and f.rgb[0, 0, 0] < 50       # RGB: blue is the last channel
    src.push(1, 2.0, b"\xff\xd8 not a jpeg", recv_s=101.0)
    assert src.read(0.1) is None and src.stats()["decode_errors"] == 1
    t = threading.Thread(target=lambda: time.sleep(0.05) or src.stop())
    t.start()
    assert src.read(2.0) is None and src.stats()["eof"]
    t.join()


def test_fps_in_counts_the_last_seconds():
    clock = Clock(200.0)
    src = PushSource(now=clock)
    for i in range(12):
        src.push(i, 1000.0 + i * 100, jpeg(), recv_s=198.0 + i * 0.1)
    assert abs(src.fps_in(3.0) - 4.0) < 1e-9
    clock.t = 300.0
    assert src.fps_in(3.0) == 0.0


def test_ingest_stores_frames_at_their_mapped_time():
    src = PushSource()                      # the real clock: frame times are on the RealClock timeline
    buf = FrameBuffer()
    ing = Ingest(src, buf, clock=None, keep_every_s=0.0)
    ing.start()
    try:
        now = time.monotonic()
        src.ping(phone_ms(now), 0.0)
        src.push(0, phone_ms(now - 0.5), jpeg())                         # captured 0.5 s ago
        for _ in range(100):
            if buf.latest() is not None:
                break
            time.sleep(0.02)
        assert buf.latest() is not None
        assert abs(buf.last_time() - (now - 0.5)) < 0.05
    finally:
        ing.stop()
