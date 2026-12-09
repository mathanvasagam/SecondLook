"""T276: a stalled page must not drop its own transcript. The dashboard's silence check (dash.js "t276 helpers") and the camera page's socket
guard (cam.html, makeSocketGuard) run in node with a fake clock; the server keeps a push-to-talk reply for a dashboard socket that had
closed and sends it once on the same session's next /ws/events socket (Live.keep_reply / take_replies, and the real app)."""
import threading
import time

from fastapi.testclient import TestClient
from test_live_server import KEY, make_system
from test_pages_t213 import CAM_T213, DASH_JS, SCHED, block, needs_node, run_js
from test_server_t214 import live_with, texts

from secondlook.watch import live_server as L

DASH_T276 = block(DASH_JS, "t276 helpers")

# a 500 ms interval on a fake clock; `msgAt(t)` says whether a message ran before the tick at t; `gaps` = {tick time: next tick time}
RUN = """
const run = (until, msgAt, busy, gaps) => {
  const c = makeSilenceCheck(); let lastMsg = 0, closes = [], resets = [];
  for (let t = 500; t <= until; ) {
    if (msgAt(t)) lastMsg = t;
    const r = c.tick(t, lastMsg, busy);
    if (r.act === "reset") { lastMsg = t; resets.push(t); }
    if (r.act === "close") { closes.push([t, Math.round(r.silence), r.stalled]); lastMsg = t; }
    t = (gaps && gaps[t]) || t + 500;
  }
  return { closes, resets };
};
"""


@needs_node
def test_a_stall_does_not_close_a_live_socket():
    # messages every tick until 3000; then the page stalls 6 s: the tick at 9000 runs before the queued messages (lastMsg still 3000)
    out = run_js(DASH_T276, RUN + """
      return run(20000, (t) => t <= 3000 || t >= 9500, false, { 3000: 9000 });
    """)
    assert out == {"closes": [], "resets": [9000]}


@needs_node
def test_five_seconds_of_real_silence_still_closes_and_a_stall_before_it_is_reported():
    out = run_js(DASH_T276, RUN + """
      const plain = run(8000, (t) => t <= 1000, false);
      const afterStall = run(12000, (t) => t <= 1000, false, { 1000: 4000 });      // stalled 3 s, then nothing ever arrives
      return { plain, afterStall };
    """)
    assert out["plain"] == {"closes": [[6500, 5500, False]], "resets": []}      # over 5 s, on time: closed
    assert out["afterStall"]["resets"] == [4000]
    assert out["afterStall"]["closes"] == [[9500, 5500, True]]      # the silence restarted at the stall, then 5 s more


@needs_node
def test_the_limit_is_10_s_while_a_push_to_talk_answer_is_awaited():
    out = run_js(DASH_T276, RUN + """
      return run(12000, (t) => t <= 1000, true);
    """)
    assert out == {"closes": [[11500, 10500, False]], "resets": []}


def test_the_dashboard_wiring():
    assert "Date.now() - lastMsg > 5000" not in DASH_JS      # the old check is gone
    assert "silenceCheck.tick(now, lastMsg, awaitingAnswer)" in DASH_JS
    assert 'LVLog.add("ws_silence", { silence_ms: Math.round(r.silence), stall: r.stalled, ptt: awaitingAnswer })' in DASH_JS
    i = DASH_JS.index("function onTranscript(m) {")
    assert "awaitingAnswer = false;" in DASH_JS[i:i + 120]
    j = DASH_JS.index("ws.send(V.speechFrame(")
    assert "awaitingAnswer = true;" in DASH_JS[j:j + 120]


# ------------------------------------------------------------------------------------------------ the camera page (same pattern)
@needs_node
def test_the_camera_guard_does_not_close_after_a_stall_and_still_closes_a_silent_socket():
    out = run_js(CAM_T213, SCHED + """
      let dead = [], pings = 0, cur = { readyState: 1, bufferedAmount: 0, close() {} };
      const g = makeSocketGuard({ ...sched, getWs: () => cur, ping: () => pings++, pingMs: 2000, bufferedCap: 262144, stallMs: 3000,
        onDead: (w, info) => dead.push([t, info]) });
      g.start();
      advance(4000, () => g.heard());      // answers every 500 ms
      t = 12000; const before = pings; g.tick();      // the page was stalled 8 s: the queued answers have not run yet
      const atStall = { dead: dead.length, pinged: pings - before };
      for (const x of timers) x.next = 14000;
      t -= 500; advance(20000);      // from now on nothing arrives
      return { atStall, dead };
    """)
    assert out["atStall"] == {"dead": 0, "pinged": 1}
    assert out["dead"] == [[18000, {"why": "silence", "silence_ms": 6000, "stall": True}]]


def test_the_camera_page_logs_why_it_closed():
    from test_pages_t213 import CAM
    assert 'LVLog.add("ws_silence", info)' in CAM and "onDead: (w, info) => {" in CAM


# ------------------------------------------------------------------------------------------------ step 3: the server keeps the reply
def closed_dashboard(session_key):
    c = L.Conn(None, "dashboard")
    c.session_key, c.closed = session_key, True
    return c


def test_a_reply_for_a_closed_socket_is_kept_once_for_its_session_only():
    live, _, _ = live_with()
    t = [100.0]
    live.clock = lambda: t[0]
    gone = closed_dashboard("s1")
    live.reply_transcript(gone, {"type": "transcript", "seq": 0, "text": "watch the door"})
    assert not gone.out      # nothing queued on the dead socket
    assert live.take_replies("s2") == [] and live.take_replies(None) == []      # never to another session
    assert [m["seq"] for m in live.take_replies("s1")] == [0]
    assert live.take_replies("s1") == []      # delivered once


def test_a_kept_reply_is_dropped_after_15_s_and_a_key_header_socket_keeps_nothing():
    live, (open_dash,), _ = live_with(dashboards=1)
    t = [100.0]
    live.clock = lambda: t[0]
    live.reply_transcript(closed_dashboard("s1"), {"type": "transcript", "seq": 1, "text": "x"})
    t[0] += 15.5
    assert live.take_replies("s1") == [] and live.kept_replies == {}
    assert not live.keep_reply(closed_dashboard(None), {"type": "transcript", "seq": 2})      # no session (the X-LV-Key header)
    live.reply_transcript(open_dash, {"type": "transcript", "seq": 3, "text": "y"})      # an open socket: sent at once, as before
    assert [m["seq"] for m in texts(open_dash)] == [3] and live.kept_replies == {}


def test_the_writer_keeps_a_transcript_it_could_not_send():
    import asyncio

    class WS:
        async def send_text(self, text):
            raise RuntimeError("closed")
    c = L.Conn(WS(), "dashboard")
    lost = []
    c.on_lost = lambda conn, m: lost.append(m["seq"])
    c.send({"type": "transcript", "seq": 7, "text": "a"})
    c.send({"type": "event", "event": {}})
    c.send({"type": "transcript", "seq": 8, "text": "b"})
    asyncio.run(c.writer())
    assert lost == [7, 8] and c.closed and c.lost_transcripts() == []


def wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_the_app_sends_a_missed_answer_on_the_sessions_next_socket(monkeypatch, capfd):
    monkeypatch.setattr(L.speech, "parse_speech_message", lambda data: ({"seq": 5, "mime": "audio/webm"}, b"audio"))
    go = threading.Event()

    class Stt:
        def reserve(self):
            pass

        def release(self):
            pass

        def transcribe(self, audio, mime):
            go.wait(10)      # the page closes its socket while this runs
            return {"text": "watch the front door", "stt_s": 0.09, "audio_s": 1.92}
    app = L.create_live_app(make_system(), KEY)
    live = app.state.live
    live.stt = Stt()
    sid, other = app.state.auth.new_session(), app.state.auth.new_session()
    cookie = {"Cookie": f"{L.SESSION_COOKIE}={sid}"}
    with TestClient(app) as client:
        with client.websocket_connect("/ws/events", headers=cookie) as ws:
            ws.receive_json()
            ws.send_bytes(b"speech")
        assert wait_for(lambda: not live.dashboards)      # the server saw the close
        go.set()
        assert wait_for(lambda: live.kept_replies)
        with client.websocket_connect("/ws/events", headers={"Cookie": f"{L.SESSION_COOKIE}={other}"}) as ws:
            assert all(ws.receive_json()["type"] != "transcript" for _ in range(3))      # another session gets nothing
        with client.websocket_connect("/ws/events", headers=cookie) as ws:
            got = [ws.receive_json() for _ in range(3)]
        assert [(m["seq"], m["text"]) for m in got if m["type"] == "transcript"] == [(5, "watch the front door")]
        assert live.kept_replies == {}      # delivered once
    out = capfd.readouterr()
    logs = out.out + out.err
    assert "waits 15 s" in logs and sid not in logs and other not in logs and "front door" not in logs
