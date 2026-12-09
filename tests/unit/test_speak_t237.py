"""T237 item 1: a live page speaks only alerts (and the answer to a question asked by voice). Every sound goes through
LVSpeech.Announcer (the allow-list, the 20 s repeat rule for one rule and person); rule confirmations, errors, transcripts and status
are text only. The announcer runs in node with fakes; the pages' wiring is checked on the files; the server's `voice` flag of a
`memory_answer` runs through the live app with a fake transcriber and a fake asker."""
import json
import pathlib
import re
import shutil
import subprocess
import threading
import time

import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, drain_until, make_system
from test_speech import FakeEngine, speech_msg

from secondlook.watch import live_server as L
from secondlook.watch import speech as S

NODE = shutil.which("node")
STATIC = pathlib.Path(L.__file__).resolve().parent / "static"
DASH_JS = (STATIC / "dash.js").read_text()
CAM_HTML = (STATIC / "cam.html").read_text()
VOICE_JS = (STATIC / "voice_out.js").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

ANNOUNCER = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = { setTimeout, clearTimeout, performance, Blob, TextEncoder, DataView, Uint8Array };
vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const V = ctx.LVSpeech;
let t = 0, voiceOn = true; const said = [], chimes = [];
const an = new V.Announcer({ say: (s) => { if (!voiceOn) return false; said.push(s); return true; }, chime: () => { chimes.push(t); return true; }, now: () => t });
const out = { spoken: V.SPOKEN, repeat: V.REPEAT_MS, never: {} };
for (const k of ['transcript', 'confirm', 'removal', 'status', 'error', 'camera', 'person', 'plan_error', 'instruction', 'chime', ''])
  out.never[k] = an.announce(k, 'Now watching for waving', { rule: 'waving' });
out.saidAfterNever = said.slice();
const a1 = { rule: 'drinking', person: 'P1', scope: 'everyone' }, a2 = { rule: 'drinking', person: 'P2', scope: 'everyone' };
out.first = an.announce('alert', V.alertText(a1), a1);
t = 5000; out.sameIn5s = an.announce('alert', V.alertText(a1), a1);
out.otherPerson = an.announce('alert', V.alertText(a2), a2);
out.otherRule = an.announce('alert', 'Someone is waving', { rule: 'waving' });
t = 19999; out.sameIn20s = an.announce('alert', V.alertText(a1), a1);
t = 20000; out.sameAfter20s = an.announce('alert', V.alertText(a1), a1);
out.answer = an.announce('answer', 'P1 drank from a cup at 10:02.');
out.sample = an.announce('sample', 'This is Thoma.');
out.chimeBeforeAlert = an.chimeBefore('P1 is drinking');
out.chimeBeforeAnswer = an.chimeBefore('P1 drank from a cup at 10:02.');
voiceOn = false; t = 50000;
out.voiceOff = an.announce('alert', 'P3: opens the door', { rule: 'opens the door', person: 'P3' });
out.voiceOffAgain = an.announce('alert', 'P3: opens the door', { rule: 'opens the door', person: 'P3' });
out.answerVoiceOff = an.announce('answer', 'Nothing yet.');
const quiet = new V.Announcer({ say: () => false, chime: () => false, now: () => t });
out.unheard = quiet.announce('alert', 'x', { rule: 'x' }); t += 1; out.unheardThenHeard = (quiet.say = () => true, quiet.announce('alert', 'x', { rule: 'x' }));
out.said = said; out.chimes = chimes.length;
out.keys = [V.alertKey({ rule: 'r', scope: 'P2' }), V.alertKey({ rule: 'r', scope: 'everyone' }), V.alertKey({ label: 'r', person: 'P1' })];
console.log(JSON.stringify(out));
"""


@needs_node
def test_only_alerts_answers_and_the_picked_voice_are_heard_and_one_alert_at_most_every_20_s():
    r = subprocess.run([NODE, "-e", ANNOUNCER], input=json.dumps({"js": S.CLIENT_JS}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["spoken"] == ["alert", "answer", "sample"] and o["repeat"] == 20000
    assert all(v is False for v in o["never"].values()) and o["saidAfterNever"] == []      # not spoken, no chime
    assert o["first"] == "spoken" and o["sameIn5s"] is False and o["sameIn20s"] is False and o["sameAfter20s"] == "spoken"
    assert o["otherPerson"] == "spoken" and o["otherRule"] == "spoken"      # the limit is per rule AND person
    assert o["answer"] == "spoken" and o["sample"] == "spoken"
    assert o["chimeBeforeAlert"] is True and o["chimeBeforeAnswer"] is False      # the voices' chime callback: alerts only
    assert o["voiceOff"] == "chimed" and o["voiceOffAgain"] is False and o["answerVoiceOff"] is False      # an answer never chimes
    assert o["unheard"] is False and o["unheardThenHeard"] == "spoken"      # an alert nobody heard does not start the 20 s
    assert o["said"] == ["P1 is drinking", "P2 is drinking", "Someone is waving", "P1 is drinking", "P1 drank from a cup at 10:02.", "This is Thoma."]
    assert o["chimes"] == 1
    assert o["keys"] == ["r|P2", "r|everyone", "r|P1"]


REPEATS = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = { setTimeout, clearTimeout, performance, Blob, TextEncoder, DataView, Uint8Array };
vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const V = ctx.LVSpeech;
let t = 0; const said = [], chimes = [];
let saved = null; const store = { get: () => saved, set: (o) => { saved = JSON.parse(JSON.stringify(o)); } };
const an = new V.Announcer({ say: (s) => { said.push([t, s]); return true; }, chime: () => { chimes.push(t); return true; }, now: () => t, store });
const a = { rule: 'drinking', person: 'P1' };
const out = { heard: [] };
// C-35: the action comes back every 10 s for 10 minutes
for (t = 0; t <= 600000; t += 10000) if (an.announce('alert', 'P1 is drinking', a) === 'spoken') out.heard.push(t);
// quiet for 10 minutes: the steps start again
t = 600000 + 600000 + 10000; out.afterQuiet = an.announce('alert', 'P1 is drinking', a);
t += 25000; out.after25s = an.announce('alert', 'P1 is drinking', a);
// mute for 10 min; it survives a reload (the store)
t += 400000; out.mute = an.mute(a); out.muted = an.announce('alert', 'P1 is drinking', a);
const again = new V.Announcer({ say: () => true, chime: () => true, now: () => t, store });
out.mutedAfterReload = again.muted(a); t += V.MUTE_MS + 1; out.unmutedLater = again.muted(a);
// at most 4 alert sentences a minute overall; the fifth is a chime
const b = new V.Announcer({ say: (s) => true, chime: () => true, now: () => t });
out.burst = ['a', 'b', 'c', 'd', 'e', 'f'].map((r) => b.announce('alert', r, { rule: r }));
out.answerInBurst = b.announce('answer', 'P1 drank.');
let forced = null; const f = new V.Announcer({ say: (s, force) => { forced = force; return true; }, now: () => t });
f.announce('answer', 'x', null, true); out.forced = forced;
out.steps = V.REPEAT_STEPS_MS; out.quiet = V.QUIET_RESET_MS; out.perMin = V.MAX_PER_MIN;
// C-34: what a page does with a transcript
out.plans = [{ text: 'tell me when someone drinks', kind: 'instruction' }, { text: 'what did P1 do', kind: 'question' }, { text: 'thank you', kind: 'unclear' },
  { text: 'stop watching everything', kind: 'instruction' }, { text: 'only watch P1 for drinking', kind: 'instruction' }, { text: 'tell me when someone waves' },
  { text: '  ', kind: 'instruction' }].map((m) => { const p = V.transcriptPlan(m); return [p.act, p.kind, p.line]; });
out.sent = [V.sentLine('question', 'what did P1 do'), V.sentLine('instruction', 'x')];
// C-77: the sign-in form once per tab within 10 minutes
const mem = {}; const st = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = v; } }; const went = [];
out.signin = [V.signInOnce(st, '/dash', (p) => went.push(p), () => 1000), V.signInOnce(st, '/dash', (p) => went.push(p), () => 5000),
  V.signInOnce(st, '/dash', (p) => went.push(p), () => 1000 + V.SIGNIN_AGAIN_MS)];
out.went = went;
out.preview = (() => { const got = []; const p = V.startPreview('hi', (x) => got.push(x), 100000); return [p.now(), p.now(), p.cancel(), got]; })();
console.log(JSON.stringify(out));
"""


@needs_node
def test_t244_repeats_back_off_reset_after_quiet_mute_survives_a_reload_and_four_a_minute_at_most():
    r = subprocess.run([NODE, "-e", REPEATS], input=json.dumps({"js": S.CLIENT_JS}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["steps"] == [20000, 60000, 300000] and o["quiet"] == 600000 and o["perMin"] == 4
    # 0, +20 s, +60 s, then every 300 s: 4 sentences in 10 minutes (it was 31 at one per 20 s)
    assert o["heard"] == [0, 20000, 80000, 380000]
    assert o["afterQuiet"] == "spoken" and o["after25s"] == "spoken"      # 20 s, then 60 s again
    assert o["mute"] is True and o["muted"] is False and o["mutedAfterReload"] is True and o["unmutedLater"] is False
    assert o["burst"] == ["spoken"] * 4 + ["chimed"] * 2 and o["answerInBurst"] == "spoken" and o["forced"] is True
    assert o["plans"] == [
        ["preview", "instruction", 'Heard: "tell me when someone drinks". Sending in 2 s'],
        ["preview", "question", 'Heard: "what did P1 do". Sending in 2 s'],
        ["ask", "unclear", 'Heard: "thank you". That does not look like an instruction.'],
        ["confirm", "instruction", 'Heard: "stop watching everything". Stop watching everything?'],
        ["confirm", "instruction", 'Heard: "only watch P1 for drinking". Replace the rules you have?'],
        ["preview", "instruction", 'Heard: "tell me when someone waves". Sending in 2 s'],      # an older server: no kind
        ["none", "instruction", ""]]
    assert o["sent"] == ["Asking: what did P1 do", "Sending: x"]
    assert o["signin"] == [True, False, True] and o["went"] == ["/dash", "/dash"]
    assert o["preview"] == [True, False, False, ["hi"]]


VOICE_T244 = r"""
const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = { setTimeout, clearTimeout, AbortController, Blob };
vm.createContext(ctx); vm.runInContext(inp.js, ctx);
const V = ctx.LVVoice; const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const never = () => new Promise(() => {});
const synth = (log) => ({ getVoices: () => [], cancel() {}, speak(u) { log.push('local:' + u.text); if (u.text) setTimeout(() => u.onend && u.onend(), 5); } });
class Utt { constructor(t) { this.text = t; } }
const ctxRun = (log) => ({ state: 'running', resume() {}, destination: {}, createBuffer: () => ({}), createBufferSource() { return { connect() {}, start() { log.push('play'); }, stop() {} }; }, decodeAudioData() {} });
const out = {};
(async () => {
  // C-38: the stream never answers: one chime, the browser voice when the one deadline passes (not stream 2 s + chime + WAV 2 s)
  { const log = []; const t0 = Date.now();
    const v = V.configure({ enabled: true, stream: true, timeoutMs: 120, audioContext: () => ctxRun(log), storage: null, chime: () => { log.push('chime'); return 10; },
      fetch: (u) => { log.push(u.startsWith('/api/tts_stream') ? 'stream' : 'wav'); return never(); }, speechSynthesis: synth(log), SpeechSynthesisUtterance: Utt });
    v.speak('Hi'); await sleep(400); out.slow = { log, ms: Date.now() - t0 }; }
  // a stream that fails at once (503): the WAV route in the time left, still one chime
  { const log = [];
    const v = V.configure({ enabled: true, stream: true, timeoutMs: 600, audioContext: () => ctxRun(log), storage: null, chime: () => { log.push('chime'); return 0; },
      fetch: (u) => { const s = u.startsWith('/api/tts_stream'); log.push(s ? 'stream' : 'wav'); return s ? Promise.resolve({ ok: false, status: 503 }) : never(); },
      speechSynthesis: synth(log), SpeechSynthesisUtterance: Utt });
    v.speak('Hi'); await sleep(900); out.fast503 = log; }
  // C-39: no gesture yet: nothing is fetched; after unlock() (a tap) it speaks; a refused play() and an error release the blob
  { const log = [];
    const v = V.configure({ enabled: true, gesture: () => false, audioContext: () => null, storage: null, fetch: () => { log.push('fetch'); return Promise.resolve({ ok: true, arrayBuffer: () => Promise.resolve(new ArrayBuffer(8)) }); },
      Audio: class { constructor() {} play() { return Promise.reject(new Error('NotAllowedError')); } pause() {} },
      URL: { createObjectURL: () => 'blob:1', revokeObjectURL: (u) => log.push('revoke:' + u) }, speechSynthesis: synth(log), SpeechSynthesisUtterance: Utt });
    out.noGesture = [v.speak('one'), log.length];
    v.unlock(); out.afterTap = v.speak('two'); await sleep(100); out.refused = log;
    const log2 = [];
    const w = V.configure({ enabled: true, audioContext: () => null, storage: null, fetch: () => Promise.resolve({ ok: true, arrayBuffer: () => Promise.resolve(new ArrayBuffer(8)) }),
      Audio: class { constructor() { setTimeout(() => this.onerror && this.onerror(), 5); } play() { return new Promise(() => {}); } pause() {} },
      URL: { createObjectURL: () => 'blob:2', revokeObjectURL: (u) => log2.push('revoke:' + u) }, speechSynthesis: synth(log2), SpeechSynthesisUtterance: Utt });
    w.speak('three'); await sleep(100); out.errored = log2;
    const x = V.configure({ enabled: false, audioContext: () => null, storage: null, fetch: () => never(), speechSynthesis: synth([]), SpeechSynthesisUtterance: Utt });
    out.forced = [x.speak('answer'), x.speak('answer', true)]; }
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_t244_one_chime_one_deadline_no_sound_before_a_gesture_and_the_blob_is_always_released():
    r = subprocess.run([NODE, "-e", VOICE_T244], input=json.dumps({"js": VOICE_JS}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["slow"]["log"] == ["stream", "chime", "local:Hi"]      # within the 400 ms waited; no WAV attempt after a timed-out stream
    assert o["fast503"] == ["stream", "chime", "wav", "local:Hi"]      # one chime
    assert o["noGesture"] == [False, 0] and o["afterTap"] is True
    assert "revoke:blob:1" in o["refused"] and "local:two" in o["refused"]
    assert "revoke:blob:2" in o["errored"] and "local:three" in o["errored"]
    assert o["forced"] == [False, True]      # C-33: the asker's answer is spoken with the sound switch off


def _calls(src: str, name: str) -> list[str]:
    return re.findall(r"[^\n]*\b" + re.escape(name) + r"\([^\n]*", src)


def test_the_pages_send_every_sound_through_the_announcer():
    # the voice is called in one place per page (the announcer's say), never with a confirmation, an error or a transcript
    dash_say = [x for x in _calls(DASH_JS, "speaker.say") if "function" not in x]
    cam_say = _calls(CAM_HTML, "speaker.say")
    assert len(dash_say) == 1 and "return speaker.say(text, force)" in dash_say[0]
    assert len(cam_say) == 1 and "new V.Announcer" in cam_say[0]
    assert _calls(DASH_JS, "sayHere") == [x for x in _calls(DASH_JS, "sayHere") if "function sayHere" in x or "new V.Announcer" in x]
    for src in (DASH_JS, CAM_HTML):
        assert not re.search(r"(say|announce)\w*\([^)]*confirmText", src.replace("say(V.confirmText(m))", ""))      # cam's say() is the text line
        assert not re.search(r"speaker\.say\([^)]*confirmText", src) and not re.search(r"speaker\.say\(m\.say", src)
        assert not re.search(r"\.speak\(", src.replace("speakBox", "").replace("speaksHere", ""))
    # an answer only for a voice question; T244 (C-33): on the page that asked (asker), spoken whatever its sound switch
    assert "const mine = e.asker === true || (e.asker === undefined && e.voice);" in DASH_JS
    assert 'if (live && mine) announce("answer", e.say || e.answer, null, e.asker === true);' in DASH_JS
    assert 'announce("alert", V ? V.alertText(a)' in DASH_JS and 'announce("alert", V ? V.alertText(a)' in CAM_HTML
    # beep(): defined, the chime before an alert's sentence, the announcer's chime (and cam's fallback without speech.js); nothing else
    dash_beep = [x for x in _calls(DASH_JS, "beep") if "function beep" not in x]
    cam_beep = [x for x in _calls(CAM_HTML, "beep") if "function beep" not in x]
    assert all("chimeBefore" in x or "new V.Announcer" in x for x in dash_beep) and len(dash_beep) == 2
    assert all("chimeBefore" in x or "new V.Announcer" in x or 'kind === "alert"' in x for x in cam_beep) and len(cam_beep) == 3
    assert "if (soundBox.checked) beep()" not in DASH_JS      # no test chime when Sound is ticked
    # the voice picker says the voice's name only through the announcer
    assert "sample(\"This is \"" in VOICE_JS and "voice.speak(\"This is" not in VOICE_JS
    assert 'bindPicker($v("voice"), speaker, (t) => announce("sample", t))' in DASH_JS
    assert 'bindPicker($("voice"), speaker, (t) => announce("sample", t))' in CAM_HTML
    assert "this.chime(text)" in VOICE_JS and "this.chime(text)" in S.CLIENT_JS


@needs_node
def test_the_page_scripts_compile():
    cam = "\n".join(re.findall(r"<script>(.*?)</script>", CAM_HTML, re.DOTALL))
    code = ("const vm = require('vm'), fs = require('fs'); const inp = JSON.parse(fs.readFileSync(0, 'utf8'));"
            "for (const [n, s] of Object.entries(inp)) { try { new vm.Script(s, { filename: n }); } catch (e) { console.log(n + ': ' + e); process.exit(1); } }")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"dash.js": DASH_JS, "cam.html": cam, "voice_out.js": VOICE_JS, "speech.js": S.CLIENT_JS,
                                                            "capture.js": (STATIC / "capture.js").read_text()}),
                       capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_pre_synthesis_makes_alert_sentences_only():
    # the server's own TTS trigger (T210 pre-synthesis) asks for the alert sentences of the rules in force: nothing else is prepared
    import inspect
    src = inspect.getsource(L.Live.likely_alert_texts)
    assert "speech.alert_text(" in src and "confirm_text" not in src


# ------------------------------------------------------------------------------------------------ the server: asked by voice
class Asker:
    def __init__(self):
        self.done = threading.Event()

    def ask(self, text, tz_offset_min=None, session=None, tz=None):
        return {"answer": "P1 drank at 10:02.", "spoken": "P1 drank at ten oh two.", "observed": True, "rows": [1]}


def _wait(pred, s=5.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def test_an_answer_is_flagged_voice_only_when_the_question_was_a_transcript(monkeypatch):
    monkeypatch.setattr(L, "make_asker", lambda system, history: Asker())
    system = make_system()
    answers = []
    system.hub.subscribe(lambda ev: answers.append(ev) if ev.get("type") == "memory_answer" else None)
    app = L.create_live_app(system, KEY, stt=S.Transcriber(FakeEngine(" What did P1 do? ")))
    with TestClient(app) as c, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as phone:
        phone.send_bytes(speech_msg(1))
        assert drain_until(phone, lambda m: m["type"] == "transcript")["text"] == "What did P1 do?"
        assert c.post("/api/instruct", json={"text": "what did P1 do"}, headers={"X-LV-Key": KEY}).status_code == 200      # the page submits it
        assert _wait(lambda: len(answers) == 1)
        assert c.post("/api/instruct", json={"text": "What did P2 do?"}, headers={"X-LV-Key": KEY}).status_code == 200      # typed
        assert _wait(lambda: len(answers) == 2)
    assert answers[0]["voice"] is True and answers[1]["voice"] is False
    live = app.state.live
    live.clock = lambda: time.monotonic() + L.HEARD_MAX_AGE_S + 1      # an old transcript does not count
    assert live.asked_by_voice("What did P1 do?") is False
    assert L._norm_words("  What DID p1 do?! ") == "what did p1 do"
