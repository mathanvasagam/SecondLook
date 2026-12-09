"""Browser motion gate (capture.js, opt-in): the rule of scripts/lv_bridge.py on the frame already drawn. A still scene is a heartbeat of
2 frames a second, a small change (10x10 pixels of 160x120) is motion and holds the full rate for 5 s, the heartbeat never drops below
2 a second, and with the gate off every frame goes out. capture.js runs in node."""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
CAPTURE = (STATIC / "capture.js").read_text()
CAM = (STATIC / "cam.html").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = """
  const TICK = 62.5;           // 16 ticks a second, as the ticker
  let clock = 0, sent = [], moveFrom = -1, moveTo = -1;
  const frame = (t) => { const a = new Uint8ClampedArray(160 * 120 * 4).fill(100);
    if (t >= moveFrom && t < moveTo) { const off = Math.round(t / TICK) % 2 ? 0 : 50;       // a 10x10 patch that changes every frame
      for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) { const k = (y * 160 + x) * 4; a[k] = a[k + 1] = a[k + 2] = 120 + off; } }
    return { data: a }; };
  const gateCanvas = { width: 0, height: 0, getContext: () => ({ drawImage() {}, getImageData: () => frame(clock) }) };
  const ws = { readyState: 1, bufferedAmount: 0, send(m) { sent.push(clock); }, addEventListener() {} };
  const video = { videoWidth: 640, videoHeight: 480, currentTime: 0 };
  const canvas = { width: 640, height: 480, getContext: () => ({ drawImage() {} }), toBlob: (cb) => cb(new Blob([new Uint8Array(4)])) };
  const states = [];
  const sender = globalThis.LVCapture.createSender({ video, canvas, gateCanvas, getWs: () => ws, now: () => clock, timeOrigin: 0, talking: () => false,
                                                     gate: GATE, onGate: (s) => states.push(s) });
  function run(seconds) {
    for (let i = 0; i < seconds * 16; i++) { clock += TICK; video.currentTime += 0.0625; sender.grab(); sender.ack(sent.length - 1, clock); }
  }
  const between = (a, b) => sent.filter((t) => t > a && t <= b).length;
"""


def run_js(body: str, gate: bool = True):
    js = (CAPTURE.replace('(typeof window !== "undefined" ? window : globalThis)', "(globalThis)") + "\n"
          + HARNESS.replace("GATE", "true" if gate else "false") + body)
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));const AF=Object.getPrototypeOf(async function(){}).constructor;"
            "new AF(j.js)().then(r=>console.log(JSON.stringify(r===undefined?null:r))).catch(e=>{console.error(e);process.exit(1)});")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_still_scene_is_a_two_fps_heartbeat():
    out = run_js("run(10); return { n: sent.length, gated: sender.gated, states };")
    assert 19 <= out["n"] <= 21, out
    assert out["gated"] > 100 and out["states"] == [True]


@needs_node
def test_heartbeat_never_below_two_fps():
    out = run_js("run(10); const gaps = sent.slice(1).map((t, i) => t - sent[i]); return { max: Math.max(...gaps) };")
    assert out["max"] <= 600, out      # the confirm ring's tolerance (confirm.py RING_TOL_S = 0.6 s)


@needs_node
def test_small_change_is_motion_and_holds_full_rate_for_five_seconds():
    out = run_js("""run(3); const t0 = clock + 1; moveFrom = t0; moveTo = t0 + 62.5;
                    run(12);       // one changing frame, then still again
                    return { burst: between(t0, t0 + 4900), lastFull: between(t0 + 4500, t0 + 5000), after: between(t0 + 5300, t0 + 6300), states };""")
    assert out["burst"] >= 70, out      # near 16 fps over the 5 s hold
    assert out["lastFull"] >= 6, out
    assert 1 <= out["after"] <= 3, out      # back to the 2 fps heartbeat
    assert out["states"] == [True, False, True]


@needs_node
def test_change_below_the_share_is_not_motion():
    out = run_js("""let k = 0; gateCanvas.getContext = () => ({ drawImage() {}, getImageData: () => { const f = frame(0); f.data[0] = f.data[1] = f.data[2] = (k++ % 2) ? 255 : 0; return f; } });
                    run(8); return { n: sent.length };""")
    assert out["n"] <= 17, out      # one flickering pixel (0.005 %) never leaves the heartbeat


@needs_node
def test_gate_off_sends_everything_and_reads_no_pixels():
    out = run_js("""moveFrom = 0; moveTo = 1e9; let reads = 0; gateCanvas.getContext = () => { reads++; return { drawImage() {}, getImageData: () => frame(0) }; };
                    run(5); return { n: sent.length, reads, gated: sender.gated, states };""", gate=False)
    assert out["n"] == 80 and out["reads"] == 0 and out["gated"] == 0 and out["states"] == [], out


@needs_node
def test_helpers_share_and_decision():
    body = """const a = new Uint8Array(19200).fill(100), b = new Uint8Array(19200).fill(100);
      for (let i = 0; i < 38; i++) b[i] = 113;        // 38 / 19200 = 0.198 %: under the share
      const under = LVCapture.gateShare(a, b);
      b[38] = 113;                                    // 39 pixels: 0.203 %
      const over = LVCapture.gateShare(a, b);
      b[100] = 112;                                   // 12 levels is not more than 12
      const g = LVCapture.createGate();
      const dec = (s, t) => { const go = g.decide(s, t); if (go) g.markSent(t); return go; };      // as the sender: marked once sent
      return { under, over, same: LVCapture.gateShare(a, b) - over, d: [dec(null, 0), dec(0, 100), dec(0.5, 200), dec(0, 5100), dec(0, 5300), dec(0, 5700)],
               unsent: [g.decide(0, 6300), g.decide(0, 6400)] };"""
    out = run_js(body)
    assert out["under"] < 0.002 <= out["over"] and out["same"] == 0
    assert out["d"] == [True, False, True, True, False, True]
    assert out["unsent"] == [True, True]      # not marked sent: the next tick may still send the heartbeat


@needs_node
def test_a_dropped_heartbeat_frame_is_sent_on_the_next_tick():
    """R5 L16: the gate marked a frame sent before toBlob; a frame dropped there stretched the heartbeat gap to ~1 s (> 0.6 s)."""
    out = run_js("""let k = 0; canvas.toBlob = (cb) => cb((k++ % 3 === 0) ? null : new Blob([new Uint8Array(4)]));
                    run(10); const gaps = sent.slice(1).map((t, i) => t - sent[i]); return { max: Math.max(...gaps), n: sent.length };""")
    assert out["max"] <= 600 and out["n"] >= 19, out


def test_cam_page_option_and_note():
    assert 'q.get("gate") === "1"' in CAM and "Saving data: still scene" in CAM
    assert "innerHTML" not in CAM and "innerHTML" not in CAPTURE
    m = re.search(r"// ==== gate helpers.*?// ==== end gate helpers", CAPTURE, re.DOTALL)
    assert m and "getImageData" not in m.group(0)      # the helpers stay pure
