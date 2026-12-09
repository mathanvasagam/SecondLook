"""Item 5: the camera health watchdog (watch/health.py) with synthetic frames and times, its wiring in lv-live and the dashboard,
the reaper's dead-man check (fakes, no network) and the control app's alert requests (httpx replaced)."""
import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest
from test_control_t225 import LIVE_URL, Env

from secondlook.control import alerting as AL
from secondlook.control import jobs as J
from secondlook.watch import health as H

NODE = shutil.which("node")
ROOT = pathlib.Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "secondlook" / "watch" / "static"
DASH_JS = (STATIC / "dash.js").read_text()

RNG = np.random.default_rng(0)


def scene(seed: int) -> np.ndarray:
    """A textured, lit room (a fresh pattern per seed: never frozen)."""
    return np.random.default_rng(seed).integers(40, 220, size=(120, 160, 3), dtype=np.uint8)


def flat(v: int) -> np.ndarray:
    return np.full((120, 160, 3), v, dtype=np.uint8)


def run(h: H.CameraHealth, t0: float, t1: float, make, step: float = 0.25) -> float:
    """Feeds frames from t0 to t1 (make(i) -> frame), ticking at every whole second; -> t1."""
    t, i = t0, 0
    while t < t1:
        h.feed(make(i), t)
        if abs(t - round(t)) < 1e-9:
            h.tick(t)
        t, i = round(t + step, 6), i + 1
    h.tick(t1)
    return t1


@pytest.fixture
def hev():
    evs: list[dict] = []
    return H.CameraHealth(emit=evs.append), evs


def test_measure_numbers():
    m, grey = H.measure(np.zeros((480, 640, 3), np.uint8))
    assert grey.shape == (H.SAMPLE_H, H.SAMPLE_W)
    assert m["luma"] == 0 and m["lap_var"] == 0 and m["diff"] is None
    m2, _ = H.measure(scene(1), grey)
    assert m2["luma"] > 100 and m2["lap_var"] > 1000 and m2["diff"] > 50


def test_good_frames_stay_ok(hev):
    h, evs = hev
    run(h, 0, 120, scene)
    assert h.state == H.OK and evs == []


def test_dark_after_20_s_and_back_after_5_s(hev):
    h, evs = hev
    t = run(h, 0, 10, scene)
    t = run(h, t, t + 19, lambda i: flat(3 + i % 2))
    assert h.state == H.OK      # not yet 20 s
    t = run(h, t, t + 2, lambda i: flat(3 + i % 2))
    assert h.state == H.DARK
    ev = evs[-1]
    assert ev["type"] == "camera_health" and ev["prev"] == H.OK and ev["since_s"] >= 20 and ev["detail"]["luma"] < H.DARK_LUMA
    t = run(h, t, t + 4, scene)
    assert h.state == H.DARK      # hysteresis: 5 s of good frames
    run(h, t, t + 2, scene)
    assert h.state == H.OK and evs[-1]["prev"] == H.DARK and len(evs) == 2


def test_dark_ok_suppresses_dark(hev):
    h, evs = hev
    h.dark_ok = True
    run(h, 0, 60, lambda i: flat(3 + i % 2))
    assert h.state == H.OK and evs == []


def test_dark_ok_set_while_dark_returns_to_ok(hev):
    h, _evs = hev
    t = run(h, 0, 30, lambda i: flat(3 + i % 2))
    assert h.state == H.DARK
    h.set_dark_ok(True, t)
    run(h, t, t + 1, lambda i: flat(3 + i % 2))
    assert h.state == H.OK and h.snapshot(t)["dark_ok"] is True


def test_covered_is_not_dark(hev):
    h, evs = hev
    t = run(h, 0, 5, scene)
    run(h, t, t + 25, lambda i: flat(90 + i % 2))      # a hand on the lens: uniform, not dark, not frozen
    assert h.state == H.COVERED and [e["state"] for e in evs] == [H.COVERED]
    assert evs[-1]["detail"]["lap_var"] < H.COVER_LAPVAR and evs[-1]["detail"]["spread"] < H.COVER_STD


def test_frozen_after_60_s(hev):
    h, evs = hev
    t = run(h, 0, 5, scene)
    still = scene(99)
    t = run(h, t, t + 55, lambda i: still)
    assert h.state == H.OK
    t = run(h, t, t + 7, lambda i: still)
    assert h.state == H.FROZEN and evs[-1]["detail"]["diff"] == 0
    run(h, t, t + 6, scene)
    assert h.state == H.OK


def test_no_frames_after_45_s_and_back(hev):
    h, evs = hev
    t = run(h, 0, 10, scene)
    h.tick(t + 44)
    assert h.state == H.OK
    h.tick(t + 46)
    assert h.state == H.NO_FRAMES and evs[-1]["since_s"] >= 45
    assert h.snapshot(t + 52)["since_s"] == pytest.approx(52, abs=1)
    t2 = run(h, t + 60, t + 63, scene)
    assert h.state == H.NO_FRAMES      # 3 s of frames: not yet
    run(h, t2, t2 + 3, scene)
    assert h.state == H.OK and evs[-1]["prev"] == H.NO_FRAMES


def test_no_frames_needs_an_expected_camera(hev):
    h, _evs = hev
    h.tick(1000)
    assert h.state == H.OK      # no camera ever: nothing is expected
    h.camera_connected(1000, True)
    h.tick(1044)
    assert h.state == H.OK
    h.tick(1046)
    assert h.state == H.NO_FRAMES


def test_tick_is_deterministic():
    def go():
        evs = []
        h = H.CameraHealth(emit=evs.append)
        t = run(h, 0, 30, lambda i: flat(3 + i % 2))
        run(h, t, t + 10, scene)
        return evs
    assert go() == go()


# ------------------------------------------------------------------ lv-live wiring (files) and the dashboard helper

def test_live_server_and_ingest_wiring():
    src = (ROOT / "src" / "secondlook" / "watch" / "live_server.py").read_text()
    assert "HEALTH.CameraHealth(emit=self._health_emit)" in src
    assert '"camera_health": self.health.snapshot(' in src
    assert '@app.post("/api/health/settings"' in src
    ing = (ROOT / "src" / "secondlook" / "watch" / "ingest.py").read_text()
    assert "for cb in list(self.on_frame):" in ing


def test_ingest_ignores_a_failing_health_callback():
    from secondlook.watch.ingest import Ingest

    class Buf:
        def __init__(self):
            self.n = 0

        def add(self, t, jpeg, keep=True):
            self.n += 1
    buf = Buf()
    ing = Ingest(source=object(), buffer=buf, clock=None)
    ing.on_frame.append(lambda rgb, t: 1 / 0)
    ing._store(1.0, np.zeros((48, 64, 3), np.uint8), True)
    assert buf.n == 1


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dash_cam_health_text():
    m = re.search(r"// ==== camhealth helpers[^\n]*\n(.*?)// ==== end camhealth helpers", DASH_JS, re.DOTALL)
    assert m
    body = m.group(1) + """
    return [camHealthText(null), camHealthText({state: "ok"}), camHealthText({state: "no_frames", since_s: 52.4}),
            camHealthText({state: "covered"}), camHealthText({state: "dark"}), camHealthText({state: "frozen"})];"""
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(new Function(j.js)()));")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": body}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out[0] is None and out[1] is None
    assert [o["text"] for o in out[2:]] == ["No frames 52 s", "Camera covered", "Too dark", "Picture frozen"]
    assert 'e.type === "camera_health"' in DASH_JS


# ------------------------------------------------------------------ lv-control dead-man check

class DeadEnv(Env):
    def __init__(self, tmp_path):
        self.up = True
        super().__init__(tmp_path, probe=lambda url, key: self.up)
        self.sent: list[str] = []
        self.mgr.alert = self.sent.append
        self.mgr.set_live(state="ready", url=LIVE_URL, until=self.clock.t + 3600)


def test_dead_man_alerts_once_per_outage(tmp_path):
    e = DeadEnv(tmp_path)
    assert e.mgr.reap() is False and e.sent == []
    e.up = False
    e.mgr.reap()
    assert e.sent == [] and e.store.get_json(J.DEADMAN)["fails"] == 1      # one failure: not yet
    e.clock.t += 300
    e.mgr.reap()
    assert len(e.sent) == 1 and "not answering" in e.sent[0]
    rows = [r for r in e.mgr.audit_tail() if r["what"] == "service_health"]
    assert len(rows) == 1 and rows[0]["result"].startswith("down")
    evs = [x for x in e.mgr.events_since(0) if x["type"] == "service_health"]
    assert evs[-1]["data"]["type"] == "service_health" and evs[-1]["data"]["state"] == "down"
    for _ in range(3):      # the outage goes on: no more alerts
        e.clock.t += 300
        e.mgr.reap()
    assert len(e.sent) == 1
    e.up = True
    e.mgr.reap()
    assert len(e.sent) == 2 and "answers again" in e.sent[1]
    assert e.store.get_json(J.DEADMAN)["fails"] == 0
    e.up = False
    e.mgr.reap()
    e.mgr.reap()
    assert len(e.sent) == 3      # a new outage alerts again


def test_dead_man_resets_on_one_good_probe(tmp_path):
    e = DeadEnv(tmp_path)
    e.up = False
    e.mgr.reap()
    e.up = True
    e.mgr.reap()
    e.up = False
    e.mgr.reap()
    assert e.sent == [] and e.store.get_json(J.DEADMAN)["fails"] == 1


def test_dead_man_only_while_a_session_runs(tmp_path):
    e = DeadEnv(tmp_path)
    e.up = False
    e.mgr.set_live(state="stopped")
    for _ in range(3):
        e.mgr.reap()
    assert e.sent == []


def test_dead_man_never_breaks_the_reaper(tmp_path):
    e = DeadEnv(tmp_path)

    def boom(text):
        raise RuntimeError("channel down")
    e.mgr.alert = boom
    e.up = False
    e.mgr.reap()
    assert e.mgr.reap() is False


# ------------------------------------------------------------------ alerting (no network)

def test_alerting_noop_when_unset():
    calls = []
    assert AL.send_service_alert("x", environ={}, post=lambda *a, **k: calls.append(a)) == 0 and calls == []


def test_alerting_requests(monkeypatch):
    import httpx
    calls = []

    class Resp:
        status_code = 200

    def fake_post(url, headers=None, timeout=None, **kw):
        calls.append((url, headers, timeout, kw))
        return Resp()
    monkeypatch.setattr(httpx, "post", fake_post)
    env = {"LV_NTFY_URL": "https://ntfy.example/", "LV_NTFY_TOPIC": "lv-topic", "LV_NTFY_TOKEN": "tk_test",
           "LV_WEBHOOK_URL": "https://hooks.example/abc"}
    lines = []
    assert AL.send_service_alert("Service down", environ=env, log=lines.append) == 2
    (u1, h1, t1, k1), (u2, _h2, t2, k2) = calls
    assert u1 == "https://ntfy.example/lv-topic" and h1["Authorization"] == "Bearer tk_test" and h1["Priority"] == "5"
    assert k1 == {"content": b"Service down"} and t1 == AL.TIMEOUT_S
    assert u2 == "https://hooks.example/abc" and k2["json"]["text"] == "Service down" and t2 == AL.TIMEOUT_S
    assert lines == []


def test_alerting_failure_logs_no_secret():
    env = {"LV_NTFY_TOPIC": "secret-topic", "LV_NTFY_TOKEN": "tk_secret", "LV_WEBHOOK_URL": "https://hooks.example/secret"}
    lines = []

    def bad(url, **kw):
        raise OSError("refused " + url)
    assert AL.send_service_alert("x", environ=env, post=bad, log=lines.append) == 0
    assert len(lines) == 2 and not any("secret" in ln for ln in lines)
