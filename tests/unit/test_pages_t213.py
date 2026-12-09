"""T213: the phone page and the dashboard after audit A (docs/AUDIT_A_T211.md). The pages' pure helpers (marked blocks in cam.html and dash.js)
and the push-to-talk module run in node with fakes; the wiring is checked on the files; the mock server shows the new page features."""
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

import dash_mock_server as M
from secondlook.watch import speech

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
CAM = (STATIC / "cam.html").read_text()
DASH_HTML = (STATIC / "dash.html").read_text()
DASH_JS = (STATIC / "dash.js").read_text()
DASH_CSS = (STATIC / "dash.css").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def block(src: str, name: str) -> str:
    m = re.search(rf"// ==== {name}[^\n]*\n(.*?)// ==== end {name}", src, re.DOTALL)
    assert m, f"block {name} is missing"
    return m.group(1)


CAM_T213 = block(CAM, "t213 helpers")
DASH_T213 = block(DASH_JS, "t213 helpers")
DASH_QR = block(DASH_JS, "qr encoder")


def run_js(prelude: str, body: str, env: dict | None = None):
    """Runs `prelude` + `body` as the body of an async function; `body` returns the JSON value."""
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));const AF=Object.getPrototypeOf(async function(){}).constructor;"
            "new AF(j.js)().then(r=>console.log(JSON.stringify(r===undefined?null:r))).catch(e=>{console.error(e);process.exit(1)});")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": prelude + "\n" + body}), capture_output=True, text=True, timeout=60,
                       check=False, env={**os.environ, **(env or {})})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ------------------------------------------------------------------------------------------------ A2: the phone socket watchdog
SCHED = """
let t = 0; const timers = [];
const sched = { now: () => t, setInterval: (f, ms) => { timers.push({ f, ms, next: ms }); return timers.length; }, clearInterval: () => {} };
const advance = (to, each) => { for (t += 500; t <= to; t += 500) { for (const x of timers) if (t >= x.next) { x.next += x.ms; x.f(); } if (each) each(); } };
"""


@needs_node
def test_a2_a_socket_that_never_answers_is_closed_once_and_reopened_within_7_s():
    out = run_js(CAM_T213, SCHED + """
      let closes = 0, reconnects = 0, deadAt = null, pings = 0;
      let cur = { readyState: 1, bufferedAmount: 0, close() { closes++; } };
      const g = makeSocketGuard({ ...sched, getWs: () => cur, ping: () => pings++, pingMs: 2000, bufferedCap: 262144, stallMs: 3000,
        onDead: (w) => { w.close(); cur = null; reconnects++; deadAt = t; } });
      g.start();
      advance(7000);
      return { closes, reconnects, deadAt, pings };
    """)
    assert out["closes"] == 1 and out["reconnects"] == 1
    assert out["deadAt"] <= 7000 and out["pings"] >= 2      # pings went out while it waited


@needs_node
def test_a2_a_socket_that_answers_stays_open_and_a_stuck_buffer_is_dropped():
    out = run_js(CAM_T213, SCHED + """
      let dead = 0, cur = { readyState: 1, bufferedAmount: 0, close() {} };
      const g = makeSocketGuard({ ...sched, getWs: () => cur, ping: () => {}, pingMs: 2000, bufferedCap: 1000, stallMs: 3000, onDead: () => { dead++; cur = null; } });
      g.start();
      advance(60000, () => g.heard());      // the server answers all the time
      const alive = dead;
      cur = { readyState: 1, bufferedAmount: 5000, close() {} };      // it answers, but nothing leaves: the send buffer stays over the cap
      const t0 = t; let at = null;
      advance(t + 8000, () => { g.heard(); if (dead && at === null) at = t - t0; });
      return { alive, dead, at };
    """)
    assert out["alive"] == 0 and out["dead"] == 1 and out["at"] <= 6500


@needs_node
def test_a2_visible_sends_a_ping_at_once_and_restarts_the_clock():
    out = run_js(CAM_T213, SCHED + """
      let pings = 0, dead = 0, cur = { readyState: 1, bufferedAmount: 0 };
      const g = makeSocketGuard({ ...sched, getWs: () => cur, ping: () => pings++, pingMs: 2000, bufferedCap: 1000, stallMs: 3000, onDead: () => dead++ });
      g.start(); t = 600000;      // the phone slept for ten minutes: the timers did not run
      const before = pings; g.visible();
      g.tick();      // the first tick after waking must not kill a socket that has just been asked
      return { sent: pings - before, dead };
    """)
    assert out == {"sent": 2, "dead": 0}      # one ping from visible(), one from the tick
    assert "guard.visible()" in CAM and "makeSocketGuard({" in CAM and "guard.heard()" in CAM and "guard.stop()" in CAM
    assert "pingTimer" not in CAM      # the guard owns the ping timer


# ------------------------------------------------------------------------------------------------ A5: thumbnails try again
FAKE_IMG = """
const mk = () => { const im = { style: {}, log: [], set src(v) { this.log.push(v); }, get src() { return this.log[this.log.length - 1]; } }; return im; };
const delays = []; const timer = (f, ms) => { delays.push(ms); f(); };
"""


@needs_node
def test_a5_a_thumbnail_that_fails_once_is_tried_again_and_ends_visible():
    out = run_js(DASH_T213, FAKE_IMG + """
      const im = mk(); loadWithRetry(im, "/api/history/alerts/a1/thumb.jpg?k=x", { timer });
      im.onerror();      // the clip is not written yet
      im.onload();       // the second try works
      return { log: im.log, vis: im.style.visibility, delays };
    """)
    assert out["vis"] == "visible" and out["delays"] == [1000]
    assert out["log"] == ["/api/history/alerts/a1/thumb.jpg?k=x", "/api/history/alerts/a1/thumb.jpg?k=x&_r=1"]


@needs_node
def test_a5_after_three_more_tries_the_thumbnail_is_hidden():
    out = run_js(DASH_T213, FAKE_IMG + """
      const im = mk(); loadWithRetry(im, "/t.jpg", { timer });
      for (let i = 0; i < 4; i++) im.onerror();
      return { n: im.log.length, vis: im.style.visibility, delays };
    """)
    assert out == {"n": 4, "vis": "hidden", "delays": [1000, 1000, 1000]}
    assert "loadWithRetry(im, a.thumb)" in DASH_JS and '"alert_clip"' in DASH_JS      # the page also loads on an alert_clip event


# ------------------------------------------------------------------------------------------------ A7: who speaks
@needs_node
def test_a7_speak_on_this_screen_phone_or_both():
    for src in (CAM_T213, DASH_T213):
        rows = run_js(src, """
          return [["auto", "dash", true], ["auto", "dash", false], ["auto", "phone", false], ["auto", "phone", true],
                  ["here", "dash", true], ["other", "dash", false], ["both", "dash", true], ["other", "phone", false], ["junk", "dash", false]]
            .map(([m, r, c]) => speakHere(m, r, c));""")
        # a dashboard is silent in auto while a phone camera is active; the phone speaks in auto; "this screen" / "both" speak; "phone" is silent here
        assert rows == [False, True, True, True, True, False, True, False, True]
    named = run_js(DASH_T213, "const nm = (d) => (d === 'Mozilla/5.0 (Linux; Android 14)' ? 'Android phone' : d);"
                              "return [phoneCameraActive({connected: true, device: 'Mozilla/5.0 (Linux; Android 14)'}, nm),"
                              "phoneCameraActive({connected: true, device: 'Chrome on Linux'}, nm), phoneCameraActive({connected: false, device: 'iPhone'}, nm), phoneCameraActive(null, nm)];")
    assert named == [True, False, False, False]
    # T244 (C-83): the "Speak on" choice went; the server names the screen that speaks (speak: true | false); without it the old Auto rule
    assert 'id="speak-on"' not in DASH_HTML and 'id="speakon"' not in CAM and "!mutedHere()" in DASH_JS and "speaksHere(a)" in CAM
    assert "speaksFor(e, phoneActive())" in DASH_JS


# ------------------------------------------------------------------------------------------------ A8, S5: sound after a lock or a call
@needs_node
def test_a8_an_interrupted_context_is_resumed_and_the_tap_line_shows_until_it_runs():
    for src in (CAM_T213, DASH_T213):
        out = run_js(src, """
          const mkc = (state) => ({ state, resumed: 0, resume() { this.resumed++; return Promise.resolve(); } });
          const a = mkc("interrupted"), b = mkc("suspended"), c = mkc("running");
          return { a: resumeAudio(a), b: resumeAudio(b), c: resumeAudio(c), n: [a.resumed, b.resumed, c.resumed], none: resumeAudio(null),
                   show: [soundOverlayVisible(a, true), soundOverlayVisible(c, true), soundOverlayVisible(null, true), soundOverlayVisible(a, false)] };""")
        assert out == {"a": True, "b": True, "c": False, "n": [1, 1, 0], "none": False, "show": [True, False, True, False]}
    assert "resumeAudio(audio)" in CAM and "resumeAudio(actx)" in DASH_JS      # on visibilitychange too
    assert 'id="soundtap"' in CAM and 'id="sound-tap"' in DASH_HTML and "Tap to enable sound" in CAM + DASH_HTML


# ------------------------------------------------------------------------------------------------ A11: the microphone stays open
PTT = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let gum = 0, stops = 0; const tracks = [{ readyState: 'live', stop() { this.readyState = 'ended'; stops++; } }];
const stream = { getTracks: () => tracks };
class MR { constructor(s, o) { this.state = 'inactive'; this.mimeType = o && o.mimeType; } static isTypeSupported() { return true; }
  start() { this.state = 'recording'; } stop() { this.state = 'inactive'; this.ondataavailable({ data: { size: 3 } }); setTimeout(() => this.onstop(), 0); } }
const ctx = { setTimeout, clearTimeout, performance, Blob, TextEncoder, DataView, Uint8Array, MediaRecorder: MR,
  navigator: { mediaDevices: { getUserMedia: () => { gum++; return new Promise((r) => setTimeout(() => r(stream), 300)); } } } };
vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const button = { addEventListener() {}, setPointerCapture() {} };
(async () => {
  const log = [];
  const mk = (keepMs) => new ctx.LVSpeech.PushToTalk({ button, keepMs, onAudio: () => log.push('audio'), onError: (t) => log.push('err:' + t), onState: () => {} });
  const p = mk(1000);
  p.press(); await sleep(350); await sleep(400); p.release(); await sleep(50);      // first press: the mic opens after 300 ms, 400 ms of recording
  const afterFirst = { gum, log: log.slice() };
  p.press(); await sleep(400); p.release(); await sleep(50);      // second press: no new getUserMedia call
  const afterSecond = { gum, log: log.slice(), stops };
  await sleep(1100);      // 60 s in the real page (keepMs here): the tracks are stopped
  const afterKeep = { stops };
  log.length = 0; gum = 0; tracks[0].readyState = 'live'; stops = 0;
  const q = mk(5000);
  q.press(); await sleep(100); q.release(); await sleep(400);      // released before the mic opened
  const early = { log: log.slice(), gum, stops };
  q.press(); await sleep(50); const again = { gum };      // the next press finds the open stream
  q.release(); q.closeMic();
  console.log(JSON.stringify({ afterFirst, afterSecond, afterKeep, early, again, keep: ctx.LVSpeech.KEEP_MIC_MS, preview: ctx.LVSpeech.PREVIEW_MS }));
})();
"""


@needs_node
def test_a11_the_microphone_opens_once_and_an_early_release_says_hold_longer():
    r = subprocess.run([NODE, "-e", PTT], input=json.dumps({"js": speech.CLIENT_JS}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["afterFirst"] == {"gum": 1, "log": ["audio"]}
    assert o["afterSecond"]["gum"] == 1 and o["afterSecond"]["log"] == ["audio", "audio"] and o["afterSecond"]["stops"] == 0      # called once for two presses
    assert o["afterKeep"]["stops"] == 1      # closed after the keep time
    assert o["early"] == {"log": ["err:Hold a little longer."], "gum": 1, "stops": 0}      # the mic stays open
    assert o["again"] == {"gum": 1}      # the next press does not open it again
    assert o["keep"] == 8000 and o["preview"] == 2000      # T244 (C-41, C-34): the mic closes after 8 s; the preview is 2 s as designed


# ------------------------------------------------------------------------------------------------ A13, A14, A18, A19
@needs_node
def test_a13_the_sentence_attaches_by_the_ids_of_the_event():
    out = run_js(DASH_T213, """
      const alerts = [{ id: "a2", rule: "drinks" }, { id: "a1", rule: "drinks" }];      // newest first
      return [sentenceTargets(alerts, { ids: ["a1"], labels: ["drinks"] }).map((a) => a.id), sentenceTargets(alerts, { ids: [], labels: ["drinks"] }).map((a) => a.id),
              sentenceTargets(alerts, { labels: ["drinks"] }).map((a) => a.id), sentenceTargets([{ id: "a3", rule: "drinks", sentence: "x" }], { labels: ["drinks"] }).length];""")
    assert out == [["a1"], [], ["a2"], 0]      # by id; an event with no ids matches none; an old event (no ids): the first alert without a sentence


@needs_node
def test_a14_every_frame_url_is_released():
    out = run_js(DASH_T213, """
      const revoked = []; const tr = makeUrlTracker((u) => revoked.push(u));
      for (const u of ["u1", "u2", "u3"]) tr.add(u);      // three frames fetched while the first image still loads: onload of the older ones is overwritten
      tr.loaded("u3");      // only the last one's handler runs
      const afterLoad = { revoked: revoked.slice(), size: tr.size };
      tr.add("u4"); tr.failed("u4");      // a failed load
      tr.add("u5"); tr.failed("u9");      // an unknown url changes nothing
      return { afterLoad, revoked, size: tr.size };""")
    assert out["afterLoad"] == {"revoked": ["u1", "u2"], "size": 1}
    assert out["revoked"] == ["u1", "u2", "u4"] and out["size"] == 2
    assert "img.onerror = () => frameUrls_.failed(url)" in DASH_JS and "frameUrls_.loaded(url)" in DASH_JS


@needs_node
def test_a18_a_hidden_page_sends_paused_and_the_dashboard_shows_camera_paused():
    out = run_js(block(DASH_JS, "camera helpers"),
                 "return [cameraMeta({ active: true, paused: true, fps: 0 }), cameraMeta({ active: false, paused: true }), cameraMeta({ active: true, fps: 6 })];")
    assert out == ["Active · Camera paused", "Standby · Camera paused", "Active · 6.0 fps"]
    hidden = re.search(r'document.visibilityState === "hidden"\) \{(.*?)return;', CAM, re.DOTALL).group(1)
    assert "sendPaused(true)" in hidden and '"Camera paused"' in hidden
    assert 'type: "paused", paused: !!p' in CAM and "sendPaused(false)" in CAM and "if (paused) sendPaused(true)" in CAM      # also after a reconnect
    assert 'camText = "Camera: paused"' in DASH_JS      # T244 (C-79): the health cell in plain words


def test_a18_the_mock_state_has_paused_after_the_phone_says_so():
    with TestClient(M.create_app()) as c, c.websocket_connect("/ws/cam") as ws:
        assert c.get("/api/state").json()["camera"]["paused"] is False
        ws.send_text(json.dumps({"type": "paused", "paused": True}))
        ws.send_text(json.dumps({"type": "ping", "t_ms": 1.0}))
        while ws.receive_json()["type"] != "pong":
            pass
        st = c.get("/api/state").json()
        assert st["camera"]["paused"] is True and st["cameras"][0]["paused"] is True
        ws.send_text(json.dumps({"type": "paused", "paused": False}))
        ws.send_text(json.dumps({"type": "ping", "t_ms": 2.0}))
        while ws.receive_json()["type"] != "pong":
            pass
        assert c.get("/api/state").json()["camera"]["paused"] is False


@needs_node
def test_a19_day_buckets_start_at_local_midnight():
    out = run_js(DASH_T213, """
      const end = Date.parse("2026-11-23T20:00:00Z");      // 01:30 on 24 Nov in India
      const day = bucketStart(end, true), hour = bucketStart(Date.parse("2026-11-23T13:10:00Z"), false), s = bucketSeries(end, 30, true), h = bucketSeries(end, 1, false);
      return { day: new Date(day).toISOString(), hour: new Date(hour).toISOString(), n: s.length, last: s[s.length - 1] === day,
               steps: [...new Set(s.slice(1).map((x, i) => x - s[i]))], hn: h.length, hlast: h[h.length - 1] === bucketStart(end, false) };""",
                 env={"TZ": "Asia/Kolkata"})
    assert out["day"] == "2026-11-23T18:30:00.000Z"      # midnight in India, not 00:00 UTC
    assert out["hour"] == "2026-11-23T12:30:00.000Z"      # 18:40 local is in the 18:00 local hour
    assert out["n"] == 30 and out["last"] and out["steps"] == [86400000] and out["hn"] == 24 and out["hlast"]
    assert "bucketStart(Date.parse(r.hour), daily)" in DASH_JS and "Math.floor(Date.parse(r.hour) / bucket)" not in DASH_JS


# ------------------------------------------------------------------------------------------------ L2, L3
@needs_node
def test_l2_the_frame_poll_names_the_newest_frame_and_204_is_not_a_frame():
    out = run_js(DASH_T213, "return [framePollUrl('12.300', 5), framePollUrl('', 5), isNewFrame(200), isNewFrame(204), isNewFrame(404)];")
    assert out == ["/api/frame.jpg?after=12.300&_=5", "/api/frame.jpg?_=5", True, False, False]
    assert "r.status === 204" in DASH_JS and "performance.now() - lastNewAt > 3000" in DASH_JS      # a restarted server clock cannot freeze the picture


def test_l2_the_mock_answers_204_for_a_frame_that_is_not_newer():
    with TestClient(M.create_app()) as c:
        r = c.get("/api/frame.jpg")
        assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
        t = r.headers["x-frame-t"]
        again = c.get("/api/frame.jpg", params={"after": t})      # the same frame again: 204, unless the mock made a new one meanwhile
        assert again.status_code == 204 or (again.status_code == 200 and float(again.headers["x-frame-t"]) > float(t))
        assert c.get("/api/frame.jpg", params={"after": "-1"}).status_code == 200      # an older frame is on the page: the new one is sent
        assert c.get("/api/frame.jpg", params={"after": "junk"}).status_code == 200


@needs_node
def test_l3_added_line_names_the_rules_and_undo_removes_them():
    for src in (CAM_T213, DASH_T213):
        out = run_js(src, """
          return [instructionLabels({ type: "instruction", mode: "add", plan: { watch: [{ label: "drinking" }, { label: "waving" }] } }), instructionLabels({ type: "instruction", mode: "add", labels: ["opens"] }),
                  instructionLabels({ type: "instruction", mode: "clear" }), instructionLabels({ type: "plan_error" }), addedText(["drinking", "waving"]), addedText(["a", "b", "c"])];""")
        assert out == [["drinking", "waving"], ["opens"], [], [], "Watching for: drinking and waving", "Watching for: a, b and c"]      # T244: screen F's words
    assert "/api/rules/remove" in CAM and "/api/rules/remove" in DASH_JS and ">Undo<" in CAM + DASH_HTML
    assert "5000" in re.search(r"function offerUndo.*?\n}\n", CAM, re.DOTALL).group(0) and "setTimeout(() => row.classList.add(\"hidden\"), 5000)" in DASH_JS
    # T244 (C-34): the heard line comes from the voice module (transcriptPlan), with [Send now] [Cancel]
    assert "V.transcriptPlan(m)" in CAM and "V.transcriptPlan(m)" in DASH_JS and "Sending in" in speech.CLIENT_JS


# ------------------------------------------------------------------------------------------------ S1: the QR code
@needs_node
def test_s1_the_qr_code_of_the_camera_link_decodes():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    for text in ("https://lv-live--serve.us-east.modal.run/cam?k=" + "Ab3_-" * 6, "http://127.0.0.1:8765/cam", "https://x.run/cam?k=" + "q" * 190, "https://a.run/cam?k=é€"):
        rows = run_js(DASH_QR, f"return qrMatrix({json.dumps(text)});")
        m = np.array(rows, dtype=np.uint8)
        n, s = m.shape[0], 10
        img = np.full(((n + 8) * s,) * 2, 255, np.uint8)
        img[4 * s:(4 + n) * s, 4 * s:(4 + n) * s] = np.kron(1 - m, np.ones((s, s), np.uint8)) * 255
        got = cv2.QRCodeDetector().detectAndDecode(img)[0]
        assert got == text, (text, got)
    assert 'id="cams-qr"' in DASH_HTML and 'location.origin + "/cam")' in DASH_JS and "?k=" not in DASH_JS and "?k=" not in DASH_HTML
    assert not re.search(r"https?://", DASH_JS.replace("http://www.w3.org/2000/svg", ""))      # the encoder is inline: no CDN, no library


@needs_node
def test_s1_a_text_that_is_too_long_is_refused():
    with pytest.raises(AssertionError, match="too long"):
        run_js(DASH_QR, 'return qrMatrix("x".repeat(300));')


# ------------------------------------------------------------------------------------------------ S2 to S8
@needs_node
def test_s2_one_tap_example_chips_under_both_instruction_boxes():
    assert run_js(CAM_T213, "return EXAMPLES;") == run_js(DASH_T213, "return EXAMPLES;") == ["Tell me when someone drinks", "Stop watching everything"]
    assert 'id="chips"' in CAM and 'id="chips"' in DASH_HTML
    assert "b.onclick = () => submitInstruction(t)" in CAM and "b.onclick = () => submitInstruction(t)" in DASH_JS      # one tap sends it


@needs_node
def test_s3_the_watching_now_sentence():
    out = run_js(DASH_T213, """
      return [watchingSentence([]), watchingSentence([{ label: "drinks water", scope: "P1" }]),
              watchingSentence([{ label: "opens the door" }, { label: "uses a phone", scope: "everyone" }, { label: "waves", scope: "P2" }])];""")
    assert out[0].startswith("Not watching for anything yet")
    assert out[1] == "Watching now: drinks water (P1)."
    assert out[2] == "Watching now: opens the door (everyone), uses a phone (everyone) and waves (P2)."
    assert 'id="watching"' in DASH_HTML and "watchingSentence(watch)" in DASH_JS


@needs_node
def test_s4_clear_all_rules_has_an_undo_that_puts_them_back():
    out = run_js(DASH_T213, "return [reAddText({ label: 'drinks water', scope: 'P1' }), reAddText({ label: 'opens the door', scope: 'everyone' }), reAddText({ label: 'someone sitting' })];")
    assert out == ["P1: drinks water", "Tell me when someone opens the door", "Tell me when someone sitting"]
    clear = re.search(r'\$v\("clear-rules"\)\.onclick = async \(\) => \{(.*?)\n  \};', DASH_JS, re.DOTALL).group(1)
    assert "/api/rules/remove" in clear and "showUndo(" in clear and "/api/instruct" in clear and 'id="clear-rules"' in DASH_HTML


@needs_node
def test_s6_acknowledging_stops_the_speech_of_that_alert_only():
    for src in (CAM_T213, DASH_T213):
        out = run_js(src, """
          let resets = 0; const st = { id: "a7" };
          return [ackSpeech(st, "a1", () => resets++), resets, ackSpeech(st, "a7", () => resets++), resets, st.id, ackSpeech(st, "a7", () => resets++), resets];""")
        assert out == [False, 0, True, 1, None, False, 1]
    assert 'class="ack"' not in DASH_HTML and 'el("button", "ack"' in DASH_JS and "ackSpeech(ackState, a.id, resetSpeech)" in DASH_JS
    assert "ackSpeech(ackState, ackState.id, resetSpeech)" in CAM and "alert.acked" in DASH_CSS


@needs_node
def test_s7_fullscreen_is_hidden_where_the_browser_has_none():
    out = run_js(DASH_T213, "return [fullscreenSupported({ fullscreenEnabled: true }), fullscreenSupported({ fullscreenEnabled: false }), fullscreenSupported({}), fullscreenSupported({ webkitFullscreenEnabled: true }), fullscreenSupported(null)];")
    assert out == [True, False, False, True, False]
    assert 'id="fs"' in DASH_HTML and 'class="btn fsbtn hidden"' in DASH_HTML and "fullscreenSupported(document)" in DASH_JS and "stage-wrap:fullscreen" in DASH_CSS


@needs_node
def test_s8_phone_hints_reconnect_countdown_and_auto_lock():
    out = run_js(CAM_T213, "return [reconnectText(7400), reconnectText(500), reconnectText(0), wakeLockHint({}), wakeLockHint({ wakeLock: {} }), wakeLockHint(null)];")
    assert out[:3] == ["Reconnecting in 8 s", "Reconnecting in 1 s", "Reconnecting in 1 s"]
    assert "auto-lock" in out[3] and out[4] == "" and "auto-lock" in out[5]
    assert "reconnectText(left)" in CAM and "wakeLockHint(navigator)" in CAM


# ------------------------------------------------------------------------------------------------ a phone's layout
def test_new_controls_are_at_least_44_px_and_the_pages_still_parse():
    assert re.search(r"#chips button \{[^}]*min-height:44px", CAM) and re.search(r"#undo button \{[^}]*min-height:44px", CAM)
    assert re.search(r"select \{[^}]*min-height:52px", CAM) and re.search(r"#soundtap \{[^}]*min-height:56px", CAM)
    assert re.search(r"\.alert \.ack \{[^}]*min-height: 44px", DASH_CSS) and re.search(r"\.soundtap \{[^}]*min-height: 44px", DASH_CSS)
    assert ".chips button, .fsbtn, .undo .btn, #clear-rules, .toggle select { min-height: 44px; }" in DASH_CSS
    if NODE:
        for js in (re.findall(r"<script>(.*?)</script>", CAM, re.DOTALL)[-1], DASH_JS, speech.CLIENT_JS):
            r = subprocess.run([NODE, "--check", "--input-type=commonjs", "-"], input=js, capture_output=True, text=True, timeout=60, check=False)
            assert r.returncode == 0, r.stderr


def test_the_mock_still_serves_both_pages_with_the_new_elements():
    with TestClient(M.create_app()) as c:
        cam, dash = c.get("/cam").text, c.get("/dash").text
        for el in ('id="chips"', 'id="speak"', 'id="soundtap"', 'id="undo"', 'id="hint"', 'id="alertsbtn"', 'id="heard"'):
            assert el in cam, el
        for el in ('id="chips"', 'id="sound"', 'id="sound-tap"', 'id="undo"', 'id="watching"', 'id="clear-rules"', 'id="fs"', 'id="cams-qr"', 'id="heard"'):
            assert el in dash, el
