"""T330 (audit F08 claim 5): the dashboard camera in static/capture.js. Ported from the verification record
(logs/audit_verify/F08/test_f08_capture_js.py and capture_probe.js), with the probe kept inline.
RC5a: pings carry rtt_ms from the last pong, so PushSource maps a frame to its capture time.
RC5b: a stalled camera (video.currentTime fixed, or requestVideoFrameCallback silent) yields at most one sent frame and one draw."""
import json
import pathlib
import shutil
import subprocess

import pytest

from secondlook.watch.ingest import PushSource

CAP = pathlib.Path(__file__).resolve().parents[2] / "src/secondlook/watch/static/capture.js"
NODE = shutil.which("node")

PROBE = r"""
"use strict";
const fs = require("fs"), vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const useVfc = process.argv[3] === "vfc";
const intervals = [];
const sent = [];
class FakeWS {
  constructor(url) { this.url = url; this.readyState = 1; this.bufferedAmount = 0; FakeWS.last = this; }
  send(m) { sent.push(m); }
  addEventListener() {}
  close() {}
}
const ctx = {
  console, TextEncoder, Blob, URL, performance, JSON, Math, Number, Promise,
  setTimeout: () => 0, clearTimeout: () => {}, clearInterval: () => {},
  setInterval: (fn, ms) => { intervals.push(fn); return intervals.length; },
  WebSocket: FakeWS, location: { protocol: "http:", host: "x" },
  navigator: { mediaDevices: { getUserMedia: async () => ({ getVideoTracks: () => [], getTracks: () => [] }) } },
};
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
const C = ctx.LVCapture;
const pings = () => sent.filter((m) => typeof m === "string" && m.includes('"ping"')).map((m) => JSON.parse(m));
(async () => {
  let draws = 0;
  const video = { videoWidth: 640, videoHeight: 480, currentTime: 5.0, play: async () => {}, srcObject: null };
  if (useVfc) video.requestVideoFrameCallback = () => 1;      // registered, never fires: no new frame presented
  const canvas = { width: 0, height: 0, getContext: () => ({ drawImage: () => { draws++; } }), toBlob: (cb) => cb(new Blob([new Uint8Array(100)])) };
  const cam = C.createCamera({ video, canvas, onState: () => {} });
  await cam.start();
  const ws = FakeWS.last;
  ws.onopen();
  const firstPing = pings().slice(-1)[0];
  const tPing = performance.now() - 120;
  ws.onmessage({ data: JSON.stringify({ type: "pong", t_ms: tPing }) });
  intervals.forEach((fn) => { try { fn(); } catch (e) {} });
  const afterPong = pings().slice(-1)[0];
  const s = cam.sender;
  const before = s.sent, d0 = s.dropped, c0 = s.capped;
  for (let i = 0; i < 4; i++) { s.grab(); s.ack(s.sent - 1); }
  console.log(JSON.stringify({ firstPing, afterPong, pings: pings(), frames_sent_while_video_stalled: s.sent - before, draws,
                               dropped: s.dropped - d0, capped: s.capped - c0, keys: Object.keys(s).sort() }));
  cam.stop();
})();
"""


def _probe(tmp_path, mode=""):
    if NODE is None:
        pytest.skip("node is not installed: the capture.js probe needs it")
    p = tmp_path / "capture_probe.js"
    p.write_text(PROBE)
    out = subprocess.run([NODE, str(p), str(CAP), mode], check=False, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr[-500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_dashboard_pings_carry_rtt(tmp_path):
    r = _probe(tmp_path)
    assert r["pings"], "no ping seen"
    assert all("rtt_ms" in p for p in r["pings"]), "capture.js pings have no rtt_ms (cam.html sends it)"
    assert r["firstPing"]["rtt_ms"] is None
    assert isinstance(r["afterPong"]["rtt_ms"], int | float) and 100 <= r["afterPong"]["rtt_ms"] < 1000


def test_frame_time_with_rtt_matches_capture():
    """One-way delay 200 ms (RTT 400), phone clock = server - 7000 s, frame captured at server time 10.0 s."""
    d, off = 0.2, -7000.0

    def run(rtt_ms):
        p = PushSource(audio=False)
        for k in range(5):
            send_server = 5.0 + k
            p.ping((send_server + off) * 1000.0, rtt_ms, recv_s=send_server + d)
        return p.frame_time((10.0 + off) * 1000.0, recv_s=10.0 + d)
    assert run(400.0) == pytest.approx(10.0, abs=1e-6)
    assert run(None) == pytest.approx(10.2, abs=1e-6)      # the bias a ping without rtt_ms leaves


@pytest.mark.parametrize("mode", ["", "vfc"])
def test_no_duplicate_frames_when_camera_stalls(tmp_path, mode):
    r = _probe(tmp_path, mode)
    assert r["frames_sent_while_video_stalled"] <= 1
    assert r["draws"] <= 1
    assert r["dropped"] == 0 and r["capped"] == 0, "a skipped duplicate is not a drop or a cap"


def test_sender_api_kept(tmp_path):
    keys = set(_probe(tmp_path)["keys"])
    assert {"grab", "ack", "start", "stop", "resetSeq", "stats", "link", "sent", "dropped", "capped"} <= keys
