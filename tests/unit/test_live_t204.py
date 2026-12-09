"""T204: the camera tile's short device name (dash.js, cam.html) and the zone header the pages send. The JS functions are run with
node when it is installed (skipped otherwise)."""
import json
import re
import shutil
import subprocess

import pytest

from secondlook.watch import live_server as L

NODE = shutil.which("node")
UAS = {
    "android": ("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/12", "Android phone"),
    "iphone": ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0", "iPhone"),
    "linux chrome": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/12", "Chrome on Linux"),
    "firefox": ("Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0", "Firefox on Linux"),
    "windows edge": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Edg/120", "Edge on Windows"),
    "mac safari": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17 Safari/605", "Safari on Mac"),
}


def run_js(source: str, call: str) -> list[str]:
    out = subprocess.run([NODE, "-e", f"{source}\nconsole.log(JSON.stringify({call}));"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def dash_fn() -> str:
    js = (L.STATIC / "dash.js").read_text()
    m = re.search(r"  const deviceName = \(d\) => \{.*?\n  \};", js, re.DOTALL)
    assert m, "deviceName not found in dash.js"
    return m.group(0)


def cam_fn() -> str:
    html = (L.STATIC / "cam.html").read_text()
    m = re.search(r"function deviceName\(ua\) \{.*?\n\}", html, re.DOTALL)
    assert m, "deviceName not found in cam.html"
    return m.group(0)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_dashboard_shortens_a_user_agent_and_keeps_a_short_name():
    uas = [ua for ua, _ in UAS.values()]
    assert run_js(dash_fn(), f"{json.dumps(uas)}.map(deviceName)") == [want for _, want in UAS.values()]
    assert run_js(dash_fn(), 'deviceName("Pixel 8")') == "Pixel 8" and run_js(dash_fn(), "deviceName(null)") == ""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_camera_page_sends_the_same_short_names_and_tells_a_tablet():
    uas = [ua for ua, _ in UAS.values() if "Android" not in ua]      # the page reads the whole user agent: an Android one is checked below
    assert run_js(cam_fn(), f"{json.dumps(uas)}.map(deviceName)") == [want for ua, want in UAS.values() if "Android" not in ua]
    tablet = "Mozilla/5.0 (Linux; Android 13; SM-X700) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    phone = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
    assert run_js(cam_fn(), f"{json.dumps([tablet, phone])}.map(deviceName)") == ["Android tablet", "Android phone"]


def test_the_pages_send_the_zone_and_the_camera_sends_a_short_device_name():
    dash = (L.STATIC / "dash.js").read_text()
    cam = (L.STATIC / "cam.html").read_text()
    assert "resolvedOptions().timeZone" in dash and '"X-LV-Tz": TZ' in dash
    assert "resolvedOptions().timeZone" in cam and '"X-LV-Tz": TZ' in cam and "device: deviceName(navigator.userAgent)" in cam
    assert "deviceName(cam.device)" in dash and L.TZ_HEADER == "x-lv-tz"
