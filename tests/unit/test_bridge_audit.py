"""Audit R2 M7, R5 H2 and L17: the RTSP bridge reads the camera address from LV_RTSP_URL, refuses a plain-text live address unless
--insecure, wakes lv-control with a wake token (accepted by /api/c/wake only), survives a failed wake, and its image has httpx."""
import pathlib
import sys

from test_control_t225 import LIVE_KEY
from test_idle_sleep import asleep, wake

import lv_bridge as B
from secondlook.control import auth as CA

ROOT = pathlib.Path(__file__).resolve().parents[2]


def capture_run(monkeypatch):
    got = {}

    async def fake_run(src, url, key, name, fps, waker=None):
        got.update(src=src, url=url, waker=waker)
    monkeypatch.setattr(B, "run", fake_run)
    return got


def test_camera_address_from_the_environment(monkeypatch):
    got = capture_run(monkeypatch)
    monkeypatch.setenv("LV_LIVE_KEY", "k" * 32)
    monkeypatch.delenv("LV_RTSP_URL", raising=False)
    assert B.main(["--url", "https://live.example"]) == 2      # no address anywhere
    monkeypatch.setenv("LV_RTSP_URL", "rtsp://admin:secret@cam/s")
    assert B.main(["--url", "https://live.example"]) == 0 and got["src"] == "rtsp://admin:secret@cam/s"
    assert B.main(["rtsp://other/s", "--url", "wss://live.example"]) == 0 and got["src"] == "rtsp://other/s"


def test_plain_text_live_address_needs_insecure(monkeypatch):
    got = capture_run(monkeypatch)
    monkeypatch.setenv("LV_LIVE_KEY", "k" * 32)
    for bad in ("http://live.example", "ws://live.example", "live.example", "ftp://x"):
        assert B.main(["rtsp://cam/s", "--url", bad]) == 2, bad
    assert B.main(["rtsp://cam/s", "--url", "http://127.0.0.1:8000", "--insecure"]) == 0 and got["url"] == "http://127.0.0.1:8000"
    assert B.main(["rtsp://cam/s", "--url", "ftp://x", "--insecure"]) == 2


def test_the_bridge_wakes_with_the_wake_token_not_the_key(monkeypatch):
    got = capture_run(monkeypatch)
    monkeypatch.setenv("LV_LIVE_KEY", LIVE_KEY)
    monkeypatch.delenv("LV_CONTROL_TOKEN", raising=False)
    assert B.main(["rtsp://cam/s", "--url", "https://live.example", "--wake-url", "https://ctl.example"]) == 0
    assert got["waker"].token == CA.wake_token(LIVE_KEY) == B.wake_token(LIVE_KEY) and got["waker"].token != LIVE_KEY


def test_wake_route_takes_the_wake_token_and_no_other_route_does(tmp_path):
    e = asleep(tmp_path)
    token = CA.wake_token(LIVE_KEY)
    assert e.c.post("/api/c/live_stop", headers={"X-LV-Key": token}).status_code in (401, 403)      # not the key elsewhere
    assert wake(e, CA.wake_token(LIVE_KEY + "x")).status_code == 403
    r = wake(e, token)
    assert r.status_code == 202 and r.json()["woke"] is True
    e.mgr.stop_live("t")
    e.wait_job()


def test_a_failed_wake_never_ends_the_bridge(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)      # the image without httpx: import fails
    assert B.http_wake("https://ctl.example", "t") == 0

    class Boom:
        @staticmethod
        def post(*a, **k):
            raise RuntimeError("anything")
    monkeypatch.setitem(sys.modules, "httpx", Boom)
    assert B.http_wake("https://ctl.example", "t") == 0


def test_the_image_has_httpx_and_no_password_on_the_command_line():
    df = (ROOT / "cloud" / "bridge" / "Dockerfile").read_text()
    assert '"httpx>=' in df
    runs = [ln for ln in df.splitlines() if "docker run" in ln]
    assert runs and all("rtsp://" not in ln and "LV_LIVE_KEY=" not in ln for ln in runs)
    assert "--env-file" in runs[0]
