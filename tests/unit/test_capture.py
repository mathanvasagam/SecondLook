import itertools
import time
from unittest import mock

import numpy as np
import pytest
import yaml
from fake_phone import BOUNDARY, FakePhone, make_jpeg
from pydantic import ValidationError

from secondlook import capture
from secondlook.capture import MjpegParser, PhoneMjpegSource, make_source
from secondlook.config import CameraCfg, Config, load_config


def cam(port, source="phone_wifi", **kw):
    ph = {"host": "127.0.0.1", "port": port, "stale_ms": 5000, "connect_timeout_s": 2}
    ph.update(kw)
    return CameraCfg.model_validate({"source": source, "phone": ph})


@pytest.fixture
def phone():
    made = []

    def mk(**kw):
        p = FakePhone(**kw)
        made.append(p)
        return p

    yield mk
    for p in made:
        p.close()


def read_n(src, n, timeout=5.0):
    out = []
    end = time.monotonic() + timeout
    while len(out) < n and time.monotonic() < end:
        f = src.read(0.5)
        if f is not None:
            out.append(f)
    return out


def part(i, meta=True):
    jpg = make_jpeg(i)
    h = f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n"
    if meta:
        h += f"X-Frame-Id: {i}\r\nX-Capture-Ms: {1000 + i}\r\n"
    return h.encode() + b"\r\n" + jpg + b"\r\n"


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("chunk", [1, 3, 7, 64, 1000, 10**6])
def test_parser_any_chunking(chunk):
    stream = b"".join(part(i) for i in range(4))
    p = MjpegParser()
    got = []
    for k in range(0, len(stream), chunk):
        got += p.feed(stream[k:k + chunk])
    assert [h["x-frame-id"] for h, _ in got] == ["0", "1", "2", "3"]
    assert got[2][1] == make_jpeg(2)


def test_parser_without_extra_headers():
    got = MjpegParser().feed(part(0, meta=False) + part(1, meta=False))
    assert len(got) == 2 and "x-frame-id" not in got[0][0]


def test_parser_missing_length_is_error():
    with pytest.raises(ValueError):
        MjpegParser().feed(b"--b\r\nContent-Type: image/jpeg\r\n\r\nxxxx")


# ---------------------------------------------------------------- source against the fake server
def test_frames_meta_and_rgb(phone):
    fp = phone(chunk=997)
    src = PhoneMjpegSource(cam(fp.port, width=160, height=90))
    src.start()
    try:
        fr = read_n(src, 3)
        assert len(fr) == 3
        assert [f.idx for f in fr] == [0, 1, 2]
        assert all(b.t_ms > a.t_ms for a, b in itertools.pairwise(fr))
        f = fr[0]
        assert f.rgb.dtype == np.uint8 and f.rgb.shape == (90, 160, 3) and f.rgb.flags["C_CONTIGUOUS"]
        assert f.rgb[45, 10, 0] > f.rgb[45, 10, 2] + 50   # left half red in RGB order
        assert src.last_meta is not None and src.last_meta["capture_ms"] > 0
        assert src.stats()["frames_received"] >= 3
    finally:
        src.stop()


def test_old_app_without_headers(phone):
    fp = phone(send_meta=False, api=False)
    src = PhoneMjpegSource(cam(fp.port))
    src.start()
    try:
        assert read_n(src, 2)
        assert src.last_meta is None and src.stats()["frame_id_gaps"] == 0
    finally:
        src.stop()


def test_frame_id_gaps(phone):
    fp = phone(skip_ids={3, 4, 8})
    src = PhoneMjpegSource(cam(fp.port))
    src.start()
    try:
        t_end = time.monotonic() + 5
        while src.stats()["frames_received"] < 10 and time.monotonic() < t_end:
            time.sleep(0.02)
        assert src.stats()["frame_id_gaps"] == 3
    finally:
        src.stop()


def test_latest_wins_with_slow_reader(phone):
    fp = phone(fps=50)
    src = PhoneMjpegSource(cam(fp.port))
    src.start()
    try:
        assert src.read(3) is not None
        time.sleep(0.6)   # the consumer stalls for ~30 frames
        f = src.read(1)
        assert f is not None
        assert src.last_meta["frame_id"] >= 15   # got a recent frame, not frame 1
        st = src.stats()
        assert st["frames_received"] > st["frames_delivered"] + 10   # the rest were dropped, no backlog
    finally:
        src.stop()


def test_stale_frame_is_dropped(phone):
    fp = phone(fps=30)
    src = PhoneMjpegSource(cam(fp.port, stale_ms=100))
    src.start()
    try:
        assert src.read(3) is not None
        src.stop()   # reader gone; the last unread frame gets old
        time.sleep(0.3)
        assert src.read(0.1) is None
    finally:
        src.stop()


def test_reconnect_after_close(phone):
    fp = phone(close_first_after=3)
    src = PhoneMjpegSource(cam(fp.port))
    src.start()
    try:
        fr = read_n(src, 6, timeout=8)
        assert len(fr) == 6
        assert src.stats()["reconnects"] >= 1 and fp.connections >= 2
    finally:
        src.stop()


def test_api_set_called(phone):
    fp = phone()
    src = PhoneMjpegSource(cam(fp.port, width=1920, height=1080, quality=85))
    src.start()
    try:
        assert read_n(src, 1)
        assert "/api/set?size=1920x1080&quality=85" in fp.requests
        assert fp.size == (1920, 1080)
    finally:
        src.stop()


def test_api_set_404_tolerated(phone):
    fp = phone(api=False)
    src = PhoneMjpegSource(cam(fp.port))
    src.start()
    try:
        assert read_n(src, 2)
    finally:
        src.stop()


def test_clock_offset(phone):
    fp = phone(clock_offset_ms=123456.0, ping_delay_s=0.01)
    src = PhoneMjpegSource(cam(fp.port))
    off, delay = src.clock_offset(10)
    assert abs(off - 123456.0) < 15 and 5 < delay < 200


def test_ping_unsupported_raises(phone):
    fp = phone(api=False)
    with pytest.raises(ConnectionError):
        PhoneMjpegSource(cam(fp.port)).clock_offset(2)


# ---------------------------------------------------------------- config and adb
def test_camera_defaults():
    c = Config().camera
    assert c.source == "device" and c.phone.port == 8080 and c.phone.path == "/video"
    assert (c.phone.width, c.phone.height, c.phone.quality) == (1280, 720, 95)
    assert c.phone.adb_forward is True and c.phone.connect_timeout_s == 5 and c.phone.stale_ms == 500


def test_camera_config_validation(tmp_path):
    def load(d):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(d))
        return load_config(p)

    assert load({"camera": {"source": "phone_wifi", "phone": {"host": "1.2.3.4"}}}).camera.phone.host == "1.2.3.4"
    with pytest.raises(ValidationError):
        load({"camera": {"source": "usb"}})
    with pytest.raises(ValidationError):
        load({"camera": {"phone": {"hostt": "x"}}})


def test_wifi_needs_host():
    with pytest.raises(ValueError, match="host"):
        PhoneMjpegSource(CameraCfg(source="phone_wifi"))


def test_make_source():
    with pytest.raises(NotImplementedError, match="T4/T9"):
        make_source(CameraCfg())
    assert isinstance(make_source(CameraCfg(source="phone_usb")), PhoneMjpegSource)


def test_usb_runs_adb_forward():
    src = PhoneMjpegSource(CameraCfg(source="phone_usb", phone={"port": 9090}))
    assert src.host == "127.0.0.1"
    with mock.patch.object(capture.shutil, "which", return_value="/usr/bin/adb"), \
            mock.patch.object(capture.subprocess, "run") as run, \
            mock.patch.object(src, "_configure_phone"), \
            mock.patch.object(capture.threading, "Thread"):
        src.start()
    assert run.call_args.args[0] == ["adb", "forward", "tcp:9090", "tcp:9090"]


def test_usb_adb_forward_off():
    src = PhoneMjpegSource(CameraCfg(source="phone_usb", phone={"adb_forward": False}))
    with mock.patch.object(capture.subprocess, "run") as run, \
            mock.patch.object(src, "_configure_phone"), \
            mock.patch.object(capture.threading, "Thread"):
        src.start()
    run.assert_not_called()


def test_usb_missing_adb_message():
    src = PhoneMjpegSource(CameraCfg(source="phone_usb"))
    with mock.patch.object(capture.shutil, "which", return_value=None), \
            pytest.raises(RuntimeError) as ei:
        src.start()
    msg = str(ei.value)
    assert "adb" in msg and "install" in msg and "USB tethering" in msg and "phone_wifi" in msg
