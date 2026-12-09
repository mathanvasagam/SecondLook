"""T237 item 3: no wake-up after Stop. An open page kept reconnecting after Stop and started a new GPU container (live_full.log,
"ready: 198.3 s"). Now: (1) Stop tells the open pages (POST /api/stopping on the ready app: {"type":"stopping"}, sockets closed with
4503, new sockets refused); (2) the pages stop reconnecting on that or after N failures in a row and reconnect only on a tap
(LVSpeech.LinkGuard, run in node; the pages' wiring on the files); (3) after the containers ended, Stop stops the app itself, so no page
request can start a container, and Start deploys it again. Modal is faked throughout."""
import json
import re
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_control_t225 import LIVE_KEY, LIVE_URL, Clock, Env, fast_cfg, ready_env
from test_live_server import KEY, drain_until, make_system
from test_live_stop_t235 import ENV, Done, FakeApi, result

from secondlook.control import live_stop as LS
from secondlook.control import runner as R
from secondlook.watch import live_server as L
from secondlook.watch import speech as S

NODE = shutil.which("node")
STATIC = L.STATIC
DASH_JS = (STATIC / "dash.js").read_text()
CAM_HTML = (STATIC / "cam.html").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
HDR = {"X-LV-Key": KEY}


# ------------------------------------------------------------------------------------------------ the live server tells the pages
def test_stopping_tells_every_page_closes_the_sockets_and_refuses_new_ones():
    app = L.create_live_app(make_system(), KEY)
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers=HDR) as dash, c.websocket_connect("/ws/cam", headers=HDR) as cam:
        drain_until(dash, lambda m: m["type"] == "state")
        assert c.post(L.STOPPING_PATH).status_code == 401      # no key, no session
        assert c.post(L.STOPPING_PATH, headers={"X-LV-Key": "wrong"}).status_code == 401
        r = c.post(L.STOPPING_PATH, headers=HDR)
        assert r.status_code == 200 and r.json() == {"stopping": True, "told": 2}
        assert drain_until(dash, lambda m: m["type"] == "stopping") == {"type": "stopping"}
        assert drain_until(cam, lambda m: m["type"] == "stopping") == {"type": "stopping"}
        for ws in (dash, cam):
            with pytest.raises(WebSocketDisconnect) as e:
                for _ in range(200):
                    ws.receive_json()
            assert e.value.code == L.CLOSE_STOPPING
        for path in ("/ws/events", "/ws/cam", L.VIDEO_PATH):      # a page that reconnects is told again and closed
            with c.websocket_connect(path, headers=HDR) as ws:
                assert ws.receive_json() == {"type": "stopping"}
                with pytest.raises(WebSocketDisconnect) as e:
                    ws.receive_json()
                assert e.value.code == L.CLOSE_STOPPING
        live = app.state.live
        assert live.stopping
        live.clock = lambda: time.monotonic() + L.STOPPING_HOLD_S + 1      # a container whose stop failed takes pages again later
        assert not live.stopping
        with c.websocket_connect("/ws/events", headers=HDR) as ws:
            assert ws.receive_json()["type"] in ("cameras", "state")


def test_a_page_session_cannot_announce_the_stop():
    from secondlook.control import handoff
    app = L.create_live_app(make_system(), KEY)
    with TestClient(app, base_url="https://testserver") as c:
        assert c.post("/auth/handoff", data={"token": handoff.make_token(KEY, "s", "dash", 60.0)}).status_code == 200
        assert c.get("/api/state").status_code == 200      # signed in
        assert c.post(L.STOPPING_PATH).status_code == 403 and not app.state.live.stopping
    assert L.CLOSE_STOPPING == 4503 and f"CLOSE_STOPPING = {L.CLOSE_STOPPING}" in S.CLIENT_JS


# ------------------------------------------------------------------------------------------------ the pages
LINK = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = { setTimeout, clearTimeout, performance, Blob, TextEncoder, DataView, Uint8Array };
vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const V = ctx.LVSpeech, log = [];
let t = 0;
const g = new V.LinkGuard({ now: () => t, onStop: (w) => log.push('stop:' + w), onResume: () => log.push('resume') });
const out = { text: V.STOPPED_TEXT, giveUp: V.GIVE_UP_MS, code: V.CLOSE_STOPPING };
// T244 (C-78): failures for 9 minutes do not stop the page; the waits are 1 s, then 8 s, then 30 s after 2 minutes
out.delays = [];
out.fails = [];
for (t = 0; t < 540000; t += 8000) { out.fails.push(g.failed()); if (out.delays.length < 3 || t > 130000 && out.delays.length < 4) out.delays.push(g.nextDelay()); }
out.allowed9min = g.allowed();
g.ok(); t = 600000; out.afterOk = g.failed(); out.delayAfterOk = g.nextDelay();      // the server answered: the clock starts again
t = 1200000; out.tenMin = g.failed(); out.allowed10 = g.allowed(); out.why10 = g.why;
out.moreFails = g.failed(); out.resumed = g.resume(); out.resumedAgain = g.resume(); out.allowedAfter = g.allowed();
out.closedNormal = g.closed(1006); out.closedStopping = g.closed(4503); out.why = g.why; out.allowedStopping = g.allowed();
g.resume(); out.closedSignedOut = g.closed(4401); out.whySigned = g.why;
g.resume(); g.stopping(); g.stopping(); out.log = log;
console.log(JSON.stringify(out));
"""


@needs_node
def test_the_link_guard_stops_on_the_servers_word_or_after_ten_minutes_without_it_and_resumes_on_a_tap():
    # T244 (C-78): a network gap of 8 s stopped the page for good (5 failures); now only the server's word stops it, or 10 minutes without it
    r = subprocess.run([NODE, "-e", LINK], input=json.dumps({"js": S.CLIENT_JS}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["text"] == "Stopped. Start it again from the SecondLook app" and o["giveUp"] == 600000 and o["code"] == 4503
    assert not any(o["fails"]) and o["allowed9min"] is True
    assert o["delays"] == [1000, 8000, 8000, 30000]
    assert o["afterOk"] is False and o["delayAfterOk"] == 1000
    assert o["tenMin"] is True and o["allowed10"] is False and o["why10"] == "unreachable"
    assert o["moreFails"] is True and o["resumed"] is True and o["resumedAgain"] is False and o["allowedAfter"] is True
    assert o["closedNormal"] is False and o["closedStopping"] is True and o["why"] == "server" and o["allowedStopping"] is False
    assert o["closedSignedOut"] is True and o["whySigned"] == "signed_out"      # C-77: a lost session is not retried
    assert o["log"] == ["stop:unreachable", "resume", "stop:server", "resume", "stop:signed_out", "resume", "stop:server"]


def test_the_dashboard_reconnects_and_polls_only_while_the_link_allows_it():
    assert 'if (m.type === "stopping") { if (link) link.stopping(); return; }' in DASH_JS
    assert "function connect() {\n    if (!linkOk()) return;" in DASH_JS
    assert "if (link && link.closed(ev && ev.code)) return;" in DASH_JS      # before the back-off reconnect is scheduled
    i = DASH_JS.index("if (link && link.closed(ev && ev.code)) return;")
    assert i < DASH_JS.index("setTimeout(connect, wait)", i)
    assert "function connectVideo() {\n    if (!linkOk()) return;" in DASH_JS
    j = DASH_JS.index("if (vws === w) vws = null;")
    assert DASH_JS.index("if (!linkOk()) return;", j) < DASH_JS.index("setTimeout(connectVideo", j)
    assert "(!videoLive() || !lastNewAt) && linkOk())" in DASH_JS      # the frame poll
    assert 'if (view === "analytics" && linkOk()) anTimer' in DASH_JS
    assert "if (link && link.resume()) { connect();" in DASH_JS      # only a tap reconnects
    assert ".stopped-note" in (STATIC / "dash.css").read_text()
    # the timers that reach the server by themselves are exactly the guarded ones above
    assert sorted(set(re.findall(r"setTimeout\((connect\w*|load\w+)", DASH_JS))) == ["connect", "connectVideo", "loadAnalytics"]


def test_the_camera_page_stops_and_only_start_connects_again():
    assert 'if (m.type === "stopping") { stopLink(""); return; }' in CAM_HTML
    assert 'if (code === 4503) return STOPPED_TEXT + ".";' in CAM_HTML and 'const STOPPED_TEXT = "Stopped. Start it again from the SecondLook app";' in CAM_HTML
    k = CAM_HTML.index("function afterClose(code)")
    body = CAM_HTML[k:CAM_HTML.index("\n}\n", k)]
    assert body.index("link.closed(code)") < body.index("retryTimer = setTimeout(connect")      # T244: the guard decides first (C-78)
    assert "function stopLink(extra) {\n  if (link) link.stopping();\n  setConn(\"\", \"Stopped\"); stop(true);" in CAM_HTML
    s = CAM_HTML.index("async function start(auto)")
    assert CAM_HTML.index("if (link) link.resume();", s) < CAM_HTML.index("connect();", s)      # Start is the tap that reconnects
    # T244 (C-77, C-87): the count is reset when the server answered (a pong or a status), not by the open
    assert "guard.opened();" in CAM_HTML and "heardPong = true;\n  if (link) link.ok();" in CAM_HTML


# ------------------------------------------------------------------------------------------------ Stop stops the app; Start deploys it
class UndeployApi(FakeApi):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.app_stops: list[str] = []
        self.order: list[str] = []

    def stop(self, task):
        self.order.append("container " + task)
        super().stop(task)

    def stop_app(self, app_id):
        self.order.append("app " + app_id)
        self.app_stops.append(app_id)
        self.running = []      # Modal ends what is left


def test_the_app_is_stopped_after_the_containers_ended():
    api, lines = UndeployApi(lag=1), []
    c = Clock()
    res = LS.stop_containers("lv-live", api=api, wait_s=30.0, poll_s=3.0, sleep=lambda s: setattr(c, "t", c.t + s), clock=c, say=lines.append,
                             undeploy=True)
    assert api.order == ["container ta-1", "container ta-2", "app ap-1"]      # the exit handlers (history commit) run first
    assert res == {"app": "lv-live", "deployed": True, "stopped": ["ta-1", "ta-2"], "left": [], "undeployed": True}
    assert any("app stopped" in x for x in lines) and lines[-1] == "stop: lv-live: no container left"
    res = LS.stop_containers("lv-live", api=UndeployApi(deployed=False), say=lines.append, undeploy=True)
    assert res["deployed"] is False and "undeployed" not in res      # nothing to stop
    res = LS.stop_containers("lv-live", api=UndeployApi(lag=0), say=lambda m: None, undeploy=False, sleep=lambda s: None)
    assert "undeployed" not in res      # modal_live.py::stop keeps the deployment (T235)


def test_the_modal_api_has_the_app_stop_call_of_the_installed_client():
    pytest.importorskip("modal")
    api = LS.ModalApi()
    assert callable(api._stop_app)
    from modal_proto import api_pb2
    assert set(api_pb2.AppStopRequest.DESCRIPTOR.fields_by_name) == {"app_id", "source"}
    assert api_pb2.AppStopSource.Value("APP_STOP_SOURCE_PYTHON_CLIENT") == api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT


def test_the_runner_stop_requires_the_app_stop_and_knows_a_stopped_app():
    lines = []
    R.SubprocessRunner(run=lambda *a, **k: Done(result(["ta-1"]))).stop(ENV, lines.append)
    assert "lv-live: app stopped; a page cannot start it (Start deploys it again)" in lines
    with pytest.raises(RuntimeError, match="app was not stopped"):
        R.SubprocessRunner(run=lambda *a, **k: Done(result(["ta-1"], undeployed=False))).stop(ENV, lambda s: None)
    stopped = LS.RESULT_TAG + json.dumps({"app": "lv-live", "deployed": False, "stopped": [], "left": []})
    lines = []
    R.SubprocessRunner(run=lambda *a, **k: Done(stopped + "\n")).stop(ENV, lines.append)
    assert lines == ["lv-live: not deployed, nothing to stop"]      # a second Stop (the reaper) of a stopped app
    assert "undeploy=True" in R.CHILD_LIVE and "list_deployed_apps" in R.CHILD_LIVE
    assert 'sys.exit(0 if deployed() else 3)' in R.CHILD_LIVE      # "exists" is False for a stopped app: Start deploys


@pytest.fixture
def started(tmp_path):
    """The control service with a fake runner whose stop leaves the app not deployed (as the real one now does)."""
    clock = Clock()
    e = Env(tmp_path, clock=clock, cfg=fast_cfg(ready_timeout_s=1e6), wait=lambda s: (setattr(clock, "t", clock.t + 20), False)[1])
    real_stop = e.runner.stop

    def stop(env, log):
        real_stop(env, log)
        e.runner.deployed = False
    e.runner.stop = stop
    e.mgr.notify = lambda url, key: (e.runner.calls.append(("notify", url, key)), True)[1]
    ready_env(e)
    return e


def test_stop_tells_the_pages_first_then_start_deploys_again(started):
    e = started
    assert e.post("/api/c/start", {"minutes": 1}).status_code == 202
    e.wait_job()      # ready, then the auto-stop at the end of the minute
    calls = [c if isinstance(c, str) else c[0] for c in e.runner.calls]
    assert calls[-3:] == ["warm", "notify", "stop"] and ("notify", LIVE_URL, LIVE_KEY) in e.runner.calls
    assert e.mgr.live_state()["state"] == "stopped" and not e.runner.deployed
    assert any("the open pages were told" in line for line in e.lines)
    e.runner.calls.clear()
    assert e.post("/api/c/start", {"minutes": 1}).status_code == 202
    e.wait_job()
    calls = [c if isinstance(c, str) else c[0] for c in e.runner.calls]
    assert calls.index("deploy") < calls.index("warm") < calls.index("notify") < calls.index("stop")      # Start deploys the stopped app


def test_a_stop_of_an_app_that_is_not_ready_sends_nothing_to_it(started):
    e = started
    e.mgr.set_live(state="warming", url=LIVE_URL, until=None)      # a container may not be up: a request could start one
    assert e.mgr.reap() is True
    e.wait_job()
    assert "stop" in e.runner.calls and not any(isinstance(c, tuple) and c[0] == "notify" for c in e.runner.calls)
    e.runner.calls.clear()
    e.mgr.set_live(state="ready", url=LIVE_URL, until=e.clock.t - 1)
    e.mgr.notify = lambda url, key: (_ for _ in ()).throw(OSError("down"))      # a failed notice does not stop the stop
    assert e.mgr.reap() is True
    e.wait_job()
    assert e.runner.calls == ["stop"] and e.mgr.live_state()["state"] == "stopped"
    assert any("could not be told" in line for line in e.lines)
