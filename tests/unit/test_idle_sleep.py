"""Item 7: activity in lv-live's /api/state, lv-control's opt-in idle sleep and the wake route, the RTSP bridge's wake decision."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from test_control_t225 import LIVE_KEY, LIVE_URL, Clock, Env, fast_cfg, ready_env
from test_live_server import KEY, served  # noqa: F401 - the fixture

from secondlook.control import alerting as AL
from secondlook.control import jobs as J
from secondlook.watch import health as H
from secondlook.watch import track as TR

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lv_bridge as B

ROOT = Path(__file__).resolve().parents[2]
CAVEAT = ("Stops the GPU when no person or motion has been seen for this long. Waking takes about 2-3 minutes, so events while it wakes "
          "are missed. Use it for rooms that are usually empty, not for fall or safety watching.")


# ------------------------------------------------------------------ lv-live: motion and last person

def frame(v=100):
    return np.full((240, 320, 3), v, np.uint8)


def test_motion_share_is_measured_on_the_health_sample():
    m, g = H.measure(frame())
    assert m["motion"] is None
    f = frame()
    f[0:40, 0:40] = 255                  # 1600 of 76800 px = 2 % of the frame
    m2, _ = H.measure(f, g)
    assert m2["motion"] > H.MOTION_SHARE
    m3, _ = H.measure(frame(105), g)     # a 5-level change everywhere (exposure, noise): no motion
    assert m3["motion"] == 0


def test_health_keeps_the_wall_time_of_the_last_motion():
    wall = [5000.0]
    h = H.CameraHealth(wall=lambda: wall[0])
    h.feed(frame(), 0.0)
    h.feed(frame(), 1.0)
    assert h.last_motion_wall is None    # a still picture
    f = frame()
    f[100:130, 100:130] = 255
    wall[0] = 5002.0
    h.feed(f, 2.0)
    assert h.last_motion_wall == 5002.0
    wall[0] = 5003.0
    h.feed(f, 3.0)                       # the same picture again: the time stays
    assert h.last_motion_wall == 5002.0


def test_tracker_keeps_the_wall_time_of_the_last_person():
    class Buf:
        def __init__(self):
            self.n = 0

        def newest(self):
            self.n += 1
            return (float(self.n), b"jpg")

    persons = [[], [{"id": 1, "box": [0, 0, 1, 1]}], []]
    tracker = SimpleNamespace(update=lambda t, f: persons.pop(0) if persons else [])
    clock = SimpleNamespace(now=lambda: 0.0)
    r = TR.TrackRunner(tracker, Buf(), clock, decode=lambda j: np.zeros((4, 4, 3), np.uint8))
    assert r.last_person_wall is None
    r.start()
    try:
        for _ in range(200):
            if r.last_person_wall is not None and not persons:
                break
            r.stop_flag.wait(0.02)
    finally:
        r.stop(2.0)
    assert isinstance(r.last_person_wall, float)


def test_api_state_has_activity(served):  # noqa: F811
    _system, c = served
    act = c.get("/api/state", headers={"X-LV-Key": KEY}).json()["activity"]
    assert set(act) == {"last_person_wall", "last_motion_wall"}


# ------------------------------------------------------------------ lv-control: idle sleep

class IdleEnv(Env):
    def __init__(self, tmp_path, act):
        clock = Clock()
        self.act = act
        super().__init__(tmp_path, clock=clock, probe=lambda url, key: True, cfg=fast_cfg(ready_timeout_s=1e6),
                         wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
        self.sent: list[str] = []
        self.mgr.alert = self.sent.append
        self.reads = 0

        def activity(url, key):
            assert url == LIVE_URL and key == LIVE_KEY
            self.reads += 1
            return self.act(self.clock.t) if callable(self.act) else self.act
        self.mgr.activity = activity


def test_idle_setting_route_validates_and_shows_in_status(tmp_path):
    e = IdleEnv(tmp_path, {})
    ready_env(e)
    assert e.get("/api/c/status").json()["idle_sleep"] == {"minutes": 0}       # off by default
    for bad in (5, 241, True, "30"):
        assert e.post("/api/c/idle", {"minutes": bad}).status_code in (400, 422), bad
    assert e.post("/api/c/idle", {"minutes": 30}, csrf=False).status_code == 403
    r = e.post("/api/c/idle", {"minutes": 30})
    assert r.status_code == 200 and r.json() == {"idle_sleep": {"minutes": 30}}
    assert e.get("/api/c/status").json()["idle_sleep"] == {"minutes": 30}
    assert e.post("/api/c/idle", {"minutes": 0}).json() == {"idle_sleep": {"minutes": 0}}
    assert [a["result"] for a in e.mgr.audit_tail() if a["what"] == "idle_sleep"] == ["30 min", "off"]


def test_idle_sleep_stops_a_quiet_session_once(tmp_path):
    e = IdleEnv(tmp_path, lambda now: {"last_person_wall": None, "last_motion_wall": None})
    ready_env(e)
    e.post("/api/c/idle", {"minutes": 15})
    assert e.post("/api/c/start", {"minutes": 120}).status_code == 202
    e.wait_job()
    live = e.mgr.live_state()
    assert live["state"] == "stopped" and live["stop_reason"] == "idle" and live.get("error") is None
    ran = [a for a in e.mgr.audit_tail() if a["what"] == "start"][-1]
    assert ran["result"] == "ended: idle"
    rows = [a for a in e.mgr.audit_tail() if a["what"] == "idle_sleep" and a["result"].startswith("paused")]
    assert len(rows) == 1 and "15 min" in rows[0]["result"]
    assert e.sent == ["Service paused: no activity for 15 min"]
    assert any(x["type"] == "idle_sleep" for x in e.mgr.events_since(0))


def test_recent_activity_keeps_the_session_running(tmp_path):
    # a person 5 min ago at every read: never idle; the session ends at its chosen minutes
    e = IdleEnv(tmp_path, lambda now: {"last_person_wall": now - 300, "last_motion_wall": None})
    ready_env(e)
    e.post("/api/c/idle", {"minutes": 15})
    e.post("/api/c/start", {"minutes": 30})
    e.wait_job()
    assert e.mgr.live_state()["stop_reason"] is None and e.sent == [] and e.reads > 0
    assert [a for a in e.mgr.audit_tail() if a["what"] == "start"][-1]["result"] == "ended: auto-stop"


def test_idle_sleep_off_or_unreadable_never_stops(tmp_path):
    e = IdleEnv(tmp_path, {"last_person_wall": None, "last_motion_wall": None})
    ready_env(e)
    e.post("/api/c/start", {"minutes": 30})      # idle sleep off: activity is not even read
    e.wait_job()
    assert e.reads == 0 and e.mgr.live_state()["stop_reason"] is None
    e.act = None                                  # on, but lv-live's state cannot be read: not idle
    e.post("/api/c/idle", {"minutes": 15})
    e.post("/api/c/start", {"minutes": 30})
    e.wait_job()
    assert e.reads > 0 and e.mgr.live_state()["stop_reason"] is None and e.sent == []


def test_idle_since_uses_the_newest_time():
    assert J.idle_since({"last_person_wall": 50.0, "last_motion_wall": 80.0}, 10.0) == 80.0
    assert J.idle_since({"last_person_wall": None, "last_motion_wall": True}, 10.0) == 10.0


def test_http_activity_reads_the_field():
    class R:
        def __init__(self, code, body):
            self.status_code, self.body = code, body

        def json(self):
            return self.body
    seen = []

    def get(url, headers, timeout):
        seen.append((url, headers))
        return R(200, {"activity": {"last_person_wall": 1.0, "last_motion_wall": None}})
    assert J.http_activity(LIVE_URL + "/", "k", get=get) == {"last_person_wall": 1.0, "last_motion_wall": None}
    assert seen == [(LIVE_URL + "/api/state", {"X-LV-Key": "k"})]
    assert J.http_activity(LIVE_URL, "k", get=lambda *a, **k: R(503, {})) is None
    assert J.http_activity(LIVE_URL, "k", get=lambda *a, **k: R(200, {})) is None


def test_alert_title_for_the_pause():
    req = AL.requests_for("x", {"LV_NTFY_TOPIC": "t"}, title="SecondLook paused")[0]
    assert req["headers"]["Title"] == "SecondLook paused" and req["headers"]["Priority"] == "3"
    assert AL.requests_for("x", {"LV_NTFY_TOPIC": "t"})[0]["headers"]["Title"] == AL.TITLE


# ------------------------------------------------------------------ lv-control: POST /api/c/wake

def wake(e, key=LIVE_KEY):
    return e.c.post("/api/c/wake", headers={"X-LV-Key": key} if key else {})


def asleep(tmp_path):
    e = IdleEnv(tmp_path, {"last_person_wall": None, "last_motion_wall": None})
    ready_env(e)
    e.post("/api/c/idle", {"minutes": 15})
    e.post("/api/c/start", {"minutes": 120})
    e.wait_job()
    assert e.mgr.live_state()["stop_reason"] == "idle"
    return e


def test_wake_needs_the_key(tmp_path):
    e = asleep(tmp_path)
    assert wake(e, None).status_code == 403 and wake(e, "wrong").status_code == 403
    assert e.mgr.live_state()["state"] == "stopped"
    assert sum(1 for a in e.mgr.audit_tail() if a["what"] == "wake" and "wrong key" in a["result"]) == 2


def test_wake_starts_after_idle_sleep_then_is_rate_limited_and_idempotent(tmp_path):
    e = asleep(tmp_path)
    e.act = lambda now: {"last_person_wall": now, "last_motion_wall": now}      # people again: the woken session stays up
    e.mgr.wait = lambda s: e.mgr.cancel.wait(s)          # real waits, the clock still: the woken session runs until Stop
    r = wake(e)
    assert r.status_code == 202 and r.json() == {"state": "starting", "woke": True}
    assert e.mgr.live_state()["stop_reason"] is None
    again = wake(e)                                       # running (its job holds a fresh heartbeat): answered as is, nothing new
    assert again.status_code == 200 and again.json()["woke"] is False
    e.mgr.stop_live("t")
    e.wait_job()
    e.mgr.set_live(stop_reason="idle")                    # asleep again within 5 min of the last wake
    r = wake(e)
    assert r.status_code == 429
    e.clock.t += J.WAKE_GAP_S
    assert wake(e).status_code == 202
    e.mgr.stop_live("t")
    e.wait_job()
    results = [a["result"] for a in e.mgr.audit_tail() if a["what"] == "wake"]
    assert results[0].startswith("started for") and "refused: too soon" in results


def test_wake_never_undoes_a_manual_stop_or_runs_with_idle_off(tmp_path):
    e = IdleEnv(tmp_path, {})
    ready_env(e)
    e.post("/api/c/idle", {"minutes": 15})
    e.mgr.set_live(state="stopped", stop_reason=None)    # stopped by hand or by the end of its minutes
    assert wake(e).status_code == 409
    e.mgr.set_live(stop_reason="idle")
    e.post("/api/c/idle", {"minutes": 0})                  # idle sleep turned off since
    assert wake(e).status_code == 409
    assert e.mgr.live_state()["state"] == "stopped"


# ------------------------------------------------------------------ the RTSP bridge's wake decision

def test_bridge_wakes_on_motion_when_refused_at_most_every_5_min():
    calls, logs = [], []
    w = B.Waker("https://ctl.example", "secret-token", post=lambda u, t: (calls.append((u, t)), 202)[1], log=logs.append)
    assert w.maybe_wake(refused=True, moving=False, now=0.0) is None            # no motion: no wake
    assert w.maybe_wake(refused=False, moving=True, now=0.0) is None            # the service takes the camera: no wake
    assert w.maybe_wake(refused=True, moving=True, now=10.0) == 202
    assert w.maybe_wake(refused=True, moving=True, now=10.0 + 299) is None      # within 5 min
    assert w.maybe_wake(refused=True, moving=True, now=10.0 + 300) == 202
    assert calls == [("https://ctl.example", "secret-token")] * 2
    assert not any("secret-token" in m for m in logs)


def test_bridge_refused_means_stopping_or_unreachable():
    assert B.Waker.refused(4503, False) and B.Waker.refused(None, True)
    assert not B.Waker.refused(1000, False) and not B.Waker.refused(None, False)


def test_bridge_watches_motion_while_the_socket_is_down():
    g = B.MotionGate(fps=8, hold_s=2.0)
    t = iter(k / 8 for k in range(1000))
    clock_t = [0.0]

    def frames():
        still = np.full((120, 160, 3), 100, np.uint8)
        moved = still.copy()
        moved[0:40, 0:40] = 255
        for i in range(40):
            clock_t[0] = next(t)
            g.step(moved if i == 20 else still, clock_t[0])
            yield (b"", 160, 120)
    assert B.watch_motion(frames(), g, 10.0, clock=lambda: clock_t[0]) is True
    g2 = B.MotionGate(fps=8)
    t2 = iter(k / 8 for k in range(1000))

    def stills():
        for _ in range(40):
            g2.step(np.full((120, 160, 3), 100, np.uint8), next(t2))
            yield (b"", 160, 120)
    assert B.watch_motion(stills(), g2, 1e9, clock=lambda: 0.0) is False


def test_bridge_wake_url_must_be_https(monkeypatch):
    monkeypatch.setenv("LV_LIVE_KEY", "k")
    assert B.main(["rtsp://cam/s", "--url", "https://live.example", "--wake-url", "http://ctl.example"]) == 2


# ------------------------------------------------------------------ the control app's settings screen

def test_settings_screen_has_the_caveat_and_route():
    html = (ROOT / "src/secondlook/control/static/app.html").read_text()
    js = (ROOT / "src/secondlook/control/static/app.js").read_text()
    assert CAVEAT in html and 'id="idle-form"' in html and 'id="idle-min"' in html
    assert 'newRoute("idle", { minutes }' in js and 'live.stop_reason === "idle"' in js and "innerHTML" not in js
