"""T187: voice. Message framing and limits, the decoder, the transcriber, the server path (transcript -> instruction), LV_STT=0, the
memory plan row, the spoken texts and the speech queue (Python mirror against the browser module run in node). No GPU, no model."""
import io
import json
import pathlib
import re
import shutil
import struct
import subprocess
import types
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, drain_until, make_system

import modal_live
from secondlook.watch import live_server as L
from secondlook.watch import speech as S

NODE = shutil.which("node")


def _speechlike(n: int, rate: int, freq: float, amp: float) -> np.ndarray:
    """T244 (C-34): a tone after a quiet lead-in (the first fifth, as a press before the first word): a steady tone with no quieter
    part is noise to the speech check (`speech.voiced_seconds`)."""
    env = np.ones(n)
    env[: n // 5] = 0.01
    return np.sin(2 * np.pi * freq * np.arange(n) / rate) * amp * env


def wav_bytes(seconds: float, freq: float = 440.0, amp: float = 8000.0, rate: int = S.RATE) -> bytes:
    n = int(seconds * rate)
    x = _speechlike(n, rate, freq, amp).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(x.tobytes())
    return buf.getvalue()


def pcm_bytes(seconds: float, amp: float = 8000.0) -> bytes:
    n = int(seconds * S.RATE)
    return _speechlike(n, S.RATE, 300.0, amp).astype("<i2").tobytes()


class FakeEngine:
    def __init__(self, text: str = " watch P2 for <|en|> drinking ") -> None:
        self.text, self.calls = text, []

    def transcribe(self, samples) -> str:
        self.calls.append(len(samples))
        return self.text


# ------------------------------------------------------------------------------------------------ framing and limits
def test_speech_message_roundtrip():
    hdr, audio = S.parse_speech_message(S.encode_speech_message(4, "audio/webm;codecs=opus", 2500, b"abc"))
    assert hdr["seq"] == 4 and hdr["mime"] == "audio/webm" and hdr["dur_ms"] == 2500 and audio == b"abc"


def head(h) -> bytes:
    raw = h if isinstance(h, bytes) else json.dumps(h).encode()
    return struct.pack(">I", len(raw)) + raw


GOOD = {"type": "speech", "seq": 0, "mime": "audio/webm", "dur_ms": 3000}


@pytest.mark.parametrize("data, word", [
    (b"\x00", "length prefix"),
    (struct.pack(">I", 0) + b"x", "out of range"),
    (struct.pack(">I", 9999) + b"x" * 9999, "out of range"),
    (struct.pack(">I", 50) + b"{}", "shorter than its header"),
    (head(b"\xff\xfe") + b"a", "UTF-8 JSON"),
    (head({**GOOD, "type": "frame"}) + b"a", 'must be "speech"'),
    (head({**GOOD, "seq": -1}) + b"a", "seq"),
    (head({**GOOD, "seq": True}) + b"a", "seq"),
    (head({**GOOD, "mime": 3}) + b"a", "mime"),
    (head({**GOOD, "mime": "video/mp4"}) + b"a", "not supported"),
    (head({**GOOD, "dur_ms": 0}) + b"a", "dur_ms"),
    (head({**GOOD, "dur_ms": "3"}) + b"a", "dur_ms"),
    (head({**GOOD, "dur_ms": 10501}) + b"a", "longer than 10"),
    (head(GOOD), "audio missing"),
    (head(GOOD) + b"a" * (S.MAX_SPEECH_BYTES + 1), "too large"),
])
def test_speech_message_rejects(data, word):
    with pytest.raises(S.SpeechError, match=word):
        S.parse_speech_message(data)


def test_ten_seconds_is_accepted_and_the_limit_is_ten_and_a_half():
    S.parse_speech_message(head({**GOOD, "dur_ms": 10000}) + b"a")
    S.parse_speech_message(head({**GOOD, "dur_ms": 10500}) + b"a")      # the recorder's last chunk


def test_a_frame_is_not_taken_for_speech():
    from test_live_server import frame_bytes
    assert not L.is_speech(frame_bytes(1)) and not L.is_speech(b"") and not L.is_speech(b"\x00\x00\x00\x00")
    assert L.is_speech(S.encode_speech_message(0, "audio/webm", 1000, b"x"))


# ------------------------------------------------------------------------------------------------ decoder
def test_decode_wav_is_mono_16k_float():
    x = S.decode_audio(wav_bytes(1.0), "audio/wav")
    assert x.dtype == np.float32 and abs(len(x) / S.RATE - 1.0) < 0.02 and 0.1 < float(np.abs(x).max()) < 0.4


def test_decode_resamples_a_48k_recording():
    x = S.decode_audio(wav_bytes(1.0, rate=48000), "audio/wav")
    assert abs(len(x) / S.RATE - 1.0) < 0.02


def test_decode_raw_pcm():
    x = S.decode_audio(pcm_bytes(0.5), "audio/pcm")
    assert len(x) == 8000 and x.dtype == np.float32


def test_decode_refuses_long_odd_and_garbage_audio():
    with pytest.raises(S.SpeechError, match="longer than 10"):
        S.decode_audio(pcm_bytes(11.0), "audio/pcm")
    with pytest.raises(S.SpeechError, match="longer than 10"):
        S.decode_audio(wav_bytes(11.0), "audio/wav")
    with pytest.raises(S.SpeechError, match="odd"):
        S.decode_audio(b"abc", "audio/pcm")
    with pytest.raises(S.SpeechError, match="decode"):
        S.decode_audio(b"this is not audio at all" * 20, "audio/webm")


def test_clean_text_drops_special_tokens():
    assert S.clean_text("<|en|> Watch  P2\n for drinking <|endoftext|>") == "Watch P2 for drinking"
    assert S.clean_text("<|nospeech|>") == ""


# ------------------------------------------------------------------------------------------------ transcriber
def test_transcriber_returns_text_and_stt_s():
    ticks = iter([10.0, 10.25])
    tr = S.Transcriber(FakeEngine(), clock=lambda: next(ticks))
    res = tr.transcribe(wav_bytes(1.0), "audio/wav")
    assert res == {"text": "watch P2 for drinking", "stt_s": 0.25, "audio_s": pytest.approx(1.0, abs=0.02)}
    assert tr.last_stt_s == 0.25 and tr.count == 1


def test_transcriber_refuses_short_silent_and_empty_audio_without_calling_the_engine():
    eng = FakeEngine()
    tr = S.Transcriber(eng)
    with pytest.raises(S.SpeechError, match="too short"):
        tr.transcribe(pcm_bytes(0.1), "audio/pcm")
    with pytest.raises(S.SpeechError, match="no speech"):
        tr.transcribe(pcm_bytes(1.0, amp=0.0), "audio/pcm")
    assert eng.calls == []
    with pytest.raises(S.SpeechError, match="no speech"):
        S.Transcriber(FakeEngine("<|nospeech|>")).transcribe(pcm_bytes(1.0), "audio/pcm")


def test_t244_steady_noise_and_a_cough_are_not_speech_and_the_engine_is_not_called():
    # C-34: fan noise (loud, steady), a 0.15 s cough after silence, and noise lifted by automatic gain all have fewer than 0.3 s of frames
    # well above their own floor; a word after a quiet lead-in has many
    rng = np.random.default_rng(0)
    n = S.RATE
    fan = (rng.normal(0, 0.05, n)).astype(np.float32)
    cough = np.zeros(n, np.float32)
    cough[8000:8000 + int(0.15 * S.RATE)] = rng.normal(0, 0.3, int(0.15 * S.RATE))
    word = np.frombuffer(pcm_bytes(1.0), "<i2").astype(np.float32) / 32768.0
    assert S.voiced_seconds(fan) < S.VOICED_MIN_S and S.voiced_seconds(cough) < S.VOICED_MIN_S
    assert S.voiced_seconds(word) >= 0.7 and S.voiced_seconds(np.zeros(10, np.float32)) == 0.0
    eng = FakeEngine("thank you")
    tr = S.Transcriber(eng)
    for x in (fan, cough):
        with pytest.raises(S.SpeechError, match="no speech"):
            tr.transcribe((x * 32767).astype("<i2").tobytes(), "audio/pcm")
    assert eng.calls == []
    assert tr.transcribe(pcm_bytes(1.0), "audio/pcm")["text"] == "thank you"


def test_transcriber_queue_is_two_deep():
    tr = S.Transcriber(FakeEngine())
    tr.reserve()
    tr.reserve()
    with pytest.raises(S.SpeechError, match="busy"):
        tr.reserve()
    tr.release()
    tr.reserve()


def test_warm_up_runs_one_second_of_silence():
    eng = FakeEngine("")
    tr = S.Transcriber(eng)
    tr.warm_up()
    assert eng.calls == [S.RATE]


# ------------------------------------------------------------------------------------------------ LV_STT=0 and the plan row
@pytest.mark.parametrize("v, on", [(None, True), ("", True), ("1", True), ("0", False), ("off", False), (" False ", False)])
def test_stt_switch(v, on):
    assert S.stt_enabled({} if v is None else {"LV_STT": v}) is on


def test_load_stt_off_builds_no_engine():
    lines = []
    assert S.load_stt({"LV_STT": "0"}, 0.07, say=lambda m, **k: lines.append(m), engine_factory=lambda u: pytest.fail("built")) is None
    assert "off" in lines[0]


def test_load_stt_builds_and_warms_up():
    seen, lines = [], []

    def factory(util):
        seen.append(util)
        return FakeEngine("")
    tr = S.load_stt({}, 0.0682, say=lambda m, **k: lines.append(m), engine_factory=factory)
    assert seen == [0.0682] and tr.engine.calls == [S.RATE] and "warm-up" in lines[0]


def test_config_reads_lv_stt():
    assert modal_live.config_from_env({}).stt is False      # T282 (Decision 51): off by default
    assert modal_live.config_from_env({"LV_STT": "1"}).stt is True
    c = modal_live.config_from_env({"LV_STT": "0"})
    assert c.stt is False and modal_live.container_env(c)["LV_STT"] == "0"
    assert modal_live.container_env(modal_live.config_from_env({}))["LV_STT_GIB"] == "2.2"


def test_memory_plan_has_the_whisper_row():
    c = modal_live.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: speech is off by default; this is the plan with it on
    rows = {n: (g, w) for n, g, w in modal_live.memory_plan(c)["rows"]}
    assert rows[modal_live.STT_ROW] == (2.2, "vLLM budget (LV_STT_GIB)")
    assert modal_live.STT_GIB == S.STT_GIB
    on = modal_live.memory_plan(c)["total_gib"]
    off = modal_live.memory_plan(modal_live.config_from_env({"LV_STT": "0", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"}))
    assert on == pytest.approx(37.80) and off["total_gib"] == pytest.approx(35.60)      # T357: FP8 proposer; T239: SAM state 0.10
    assert {n: w for n, _, w in off["rows"]}[modal_live.STT_ROW] == "off (LV_STT=0)"
    modal_live.check_plan(modal_live.memory_plan(c), c)


def test_plan_over_the_card_with_whisper_is_refused():
    c = modal_live.LiveCfg("a", "L40S", "m", 14.0, "x", "inproc", 11.3, 5.65, True, 8.0)
    with pytest.raises(ValueError, match="LV_STT_GIB"):
        modal_live.check_plan(modal_live.memory_plan(c), c)


def test_the_speech_engine_loads_after_the_proposer_and_the_confirm_stack():
    src = pathlib.Path(modal_live.__file__).read_text()
    # T215 (B-A2): the engine may START beside the confirm stack, but it is only used (joined) after the confirm warm-up
    assert src.index('step("confirm warm-up")') < src.index("early_stt.result()") < src.index('step("history store")')


def test_the_image_has_the_audio_packages_and_the_check_imports_them():
    keys = {modal_live.spec_key(s) for s in modal_live.IMAGE_PIP}
    assert {"librosa", "soundfile"} <= keys
    assert "secondlook.watch.speech" in modal_live.CHECK_IMPORTS and not modal_live.missing_from_image()


def test_the_cpu_check_runs_the_speech_path():
    res = modal_live.check_speech(lambda *a, **k: None)
    assert res["text"] == "watch P2 for drinking"


# ------------------------------------------------------------------------------------------------ the server path
def speech_msg(seq=0, seconds=1.0, mime="audio/wav", dur_ms=None):
    audio = wav_bytes(seconds) if mime == "audio/wav" else pcm_bytes(seconds)
    return S.encode_speech_message(seq, mime, dur_ms or seconds * 1000, audio)


def transcript(ws):
    return drain_until(ws, lambda m: m["type"] == "transcript")


def make_app(stt):
    system = make_system()
    return system, L.create_live_app(system, KEY, stt=stt)


def test_dashboard_utterance_becomes_a_transcript_and_the_typed_text_path():
    """The page shows the transcript and, after 2 s, posts it to /api/instruct: the loop gets the words as typed text."""
    system, app = make_app(S.Transcriber(FakeEngine(" Watch P2 for drinking ")))
    system.loop.focus = types.SimpleNamespace(bound={"P2": 5}, selected="P2")      # T191: P2 exists; without it the answer is a plan_error
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        dash.send_bytes(speech_msg(7))
        t = transcript(dash)
        assert t["seq"] == 7 and t["text"] == "Watch P2 for drinking" and t["stt_s"] >= 0 and "error" not in t
        e = drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "stt")["event"]
        assert e["stt_s"] == t["stt_s"] and e["source"] == "dashboard"
        assert c.post("/api/instruct", json={"text": t["text"]}, headers={"X-LV-Key": KEY}).status_code == 200
        assert system.loop.submitted == ["Watch P2 for drinking"]


def test_phone_utterance_answers_the_phone_and_tells_the_dashboard_the_latency():
    system, app = make_app(S.Transcriber(FakeEngine("tell me when someone falls")))
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as phone:
        phone.send_bytes(speech_msg(1))
        t = transcript(phone)
        assert t["text"] == "tell me when someone falls" and t["seq"] == 1
        e = drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "stt")["event"]
        assert e["source"] == "phone" and e["audio_s"] == pytest.approx(1.0, abs=0.02)
    assert system.loop.submitted == []      # the page submits, the server does not


def test_status_and_state_say_whether_speech_is_on():
    for stt, expect in ((S.Transcriber(FakeEngine()), True), (None, False)):
        _, app = make_app(stt)
        with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as phone:
            assert drain_until(dash, lambda m: m["type"] == "state")["state"]["stt"] is expect
            assert drain_until(phone, lambda m: m["type"] == "status")["stt"] is expect


def test_lv_stt_off_answers_with_an_error_and_keeps_the_socket():
    _, app = make_app(None)
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        dash.send_bytes(speech_msg(2))
        t = transcript(dash)
        assert t["seq"] == 2 and "LV_STT=0" in t["error"] and "text" not in t
        dash.send_bytes(speech_msg(3))
        assert transcript(dash)["seq"] == 3


@pytest.mark.parametrize("data, word", [
    (head({**GOOD, "dur_ms": 20000}) + b"x", "longer than 10"),
    (head(GOOD) + b"x" * (S.MAX_SPEECH_BYTES + 1), "too large"),
    (head({**GOOD, "mime": "audio/wav"}) + b"not audio" * 30, "decode"),
])
def test_bad_utterances_get_an_error_not_a_disconnect(data, word):
    _, app = make_app(S.Transcriber(FakeEngine()))
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        dash.send_bytes(data)
        assert word in transcript(dash)["error"]
        dash.send_bytes(speech_msg(5))
        assert transcript(dash)["text"]


def test_an_engine_failure_is_an_error_message():
    class Broken:
        def transcribe(self, samples):
            raise RuntimeError("boom")
    _, app = make_app(S.Transcriber(Broken()))
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        dash.send_bytes(speech_msg(0))
        assert transcript(dash)["error"] == "speech recognition failed"


def test_the_phone_gets_rule_confirmations_but_they_are_not_kept_for_later():
    system, app = make_app(None)
    ev = {"type": "instruction", "t": 1.0, "text": "watch P2 for drinking", "mode": "add", "scope": "P2",
          "plan": {"mode": "add", "watch": [{"label": "drinking", "question": "q"}], "decide": None}, "labels": ["drinking"]}
    with TestClient(app) as c:
        with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as phone:
            system.hub(ev)
            got = drain_until(phone, lambda m: m["type"] == "instruction")
            assert got["scope"] == "P2" and S.confirm_text(got) == "Now watching P2 for drinking"
            drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "instruction")
        live = c.app.state.live
        live._keep({**ev})      # no phone connected: a message without an id is not queued
        assert not live.missed
        live._keep({"id": "a1", "type": "alert", "rule": "waving"})
        assert list(live.missed) == ["a1"]      # an alert still is


def test_the_speech_module_is_served_with_the_key_only():
    _, app = make_app(None)
    with TestClient(app) as c:
        assert c.get("/speech.js").status_code == 401
        r = c.get("/speech.js", headers={"X-LV-Key": KEY})
        assert r.status_code == 200 and "javascript" in r.headers["content-type"] and "LVSpeech" in r.text


def test_no_audio_is_logged_or_kept(capsys):
    _system, app = make_app(S.Transcriber(FakeEngine("secret words here")))
    with TestClient(app) as c, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        dash.send_bytes(speech_msg(0))
        transcript(dash)
        live = c.app.state.live
    out = capsys.readouterr().out
    assert "[lv-live] stt seq=0" in out and "stt_s=" in out and "secret" not in out
    assert not live.tasks and live.stt.in_flight == 0
    assert not any(isinstance(v, bytes | bytearray) and len(v) > 1000 for v in vars(live.stt).values())


# ------------------------------------------------------------------------------------------------ spoken texts and queue
ALERTS = [
    {"rule": "drinking", "person": "P1", "scope": "P1"},
    {"rule": "drinking", "scope": "P2"},
    {"rule": "opens the door", "person": "P3"},
    {"rule": "waving", "scope": "everyone"},
    {"label": "someone falls", "scope": "everyone"},
    {"rule": "  ", "scope": "P1"},
    {"rule": "Drinking water", "person": None},
    {"rule": "sing", "person": "P1"},
    {},
]
CONFIRMS = [
    {"type": "instruction", "mode": "add", "scope": "P2", "plan": {"mode": "add", "watch": [{"label": "drinking"}]}},
    {"type": "instruction", "mode": "replace", "plan": {"watch": [{"label": "waving"}, {"label": "falling"}, {"label": "running"}]}},
    {"type": "instruction", "mode": "add", "scope": "everyone", "plan": {"watch": [{"label": "a"}, {"label": "b"}]}},
    {"type": "instruction", "mode": "remove", "scope": "P1", "plan": {"watch": [{"label": "drinking"}]}},
    {"type": "instruction", "mode": "remove", "plan": {"watch": []}},
    {"type": "instruction", "mode": "clear", "plan": {"watch": []}},
    {"type": "instruction", "plan": {"mode": "add", "watch": [{"label": "waving"}]}},
    {"type": "instruction", "mode": "add", "plan": {"watch": []}},
    {"type": "plan_error", "error": "x"},
    {"type": "alert"},
    None,
]
QUEUE_OPS = [["offer", "a1"], ["offer", "a2"], ["offer", "a3"], ["finish"], ["finish"], ["finish"], ["offer", "b"], ["finish"], ["finish"]]


def run_queue(ops):
    q, out = S.SpeechQueue(), []
    for op in ops:
        out.append(q.offer(op[1]) if op[0] == "offer" else q.finish())
    return out, q.dropped


def test_spoken_texts():
    assert [S.alert_text(a) for a in ALERTS] == [
        "P1 is drinking", "P2 is drinking", "P3: opens the door", "Someone is waving", "Alert: someone falls", "Alert",
        "Someone is Drinking water", "P1: sing", "Alert"]
    assert [S.confirm_text(c) for c in CONFIRMS] == [
        "Now watching P2 for drinking", "Now watching for waving, falling and running", "Now watching for a and b",
        "Stopped watching drinking", "", "Stopped watching everything", "Now watching for waving", "", "Sorry, I could not do that", "", ""]


def test_the_queue_has_one_speaking_and_one_waiting_and_the_newest_wins():
    out, dropped = run_queue(QUEUE_OPS)
    assert out == ["a1", None, None, "a3", None, None, "b", None, None] and dropped == 1
    q = S.SpeechQueue()
    assert q.offer("x") == "x" and q.offer("y") is None and q.pending == "y" and q.speaking
    assert q.finish() == "y" and q.speaking and q.finish() is None and not q.speaking


def node(args: list[str], stdin: str) -> subprocess.CompletedProcess:
    r = subprocess.run([NODE, *args], input=stdin, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return r


def run_node(payload: dict) -> dict:
    code = ("const vm=require('vm'),fs=require('fs');const inp=JSON.parse(fs.readFileSync(0,'utf8'));"
            "const ctx={};vm.createContext(ctx);vm.runInContext(inp.js,ctx);const L=ctx.LVSpeech;"
            "const out={alerts:inp.alerts.map(L.alertText),confirms:inp.confirms.map(L.confirmText)};"
            "const q=L.newQueue();out.queue=inp.ops.map(o=>o[0]==='offer'?L.offer(q,o[1]):L.finish(q));out.dropped=q.dropped;"
            "out.keys=Object.keys(L).sort();console.log(JSON.stringify(out));")
    return json.loads(node(["-e", code], json.dumps({"js": S.CLIENT_JS, **payload})).stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_browser_module_agrees_with_the_python_mirror():
    out = run_node({"alerts": ALERTS, "confirms": CONFIRMS, "ops": QUEUE_OPS})
    assert out["alerts"] == [S.alert_text(a) for a in ALERTS]
    assert out["confirms"] == [S.confirm_text(c) for c in CONFIRMS]
    queue, dropped = run_queue(QUEUE_OPS)
    assert out["queue"] == queue and out["dropped"] == dropped
    assert {"Speaker", "PushToTalk", "speechFrame", "startPreview"} <= set(out["keys"])


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_browser_frame_is_the_servers_frame():
    code = ("const vm=require('vm'),fs=require('fs');const inp=JSON.parse(fs.readFileSync(0,'utf8'));const ctx={Blob,TextEncoder,DataView,"
            "Uint8Array};vm.createContext(ctx);vm.runInContext(inp.js,ctx);const b=ctx.LVSpeech.speechFrame(3,'audio/webm',2500,new Blob([Buffer.from('abc')]));"
            "b.arrayBuffer().then(a=>console.log(Buffer.from(a).toString('hex')));")
    r = node(["-e", code], json.dumps({"js": S.CLIENT_JS}))
    hdr, audio = S.parse_speech_message(bytes.fromhex(r.stdout.strip()))
    assert hdr["seq"] == 3 and hdr["mime"] == "audio/webm" and hdr["dur_ms"] == 2500 and audio == b"abc"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_preview_waits_two_seconds_and_cancel_stops_it():
    code = ("const vm=require('vm'),fs=require('fs');const inp=JSON.parse(fs.readFileSync(0,'utf8'));"
            "const ctx={setTimeout,clearTimeout};vm.createContext(ctx);vm.runInContext(inp.js,ctx);const L=ctx.LVSpeech;const got=[];"
            "const a=L.startPreview('one',t=>got.push(t),30),b=L.startPreview('two',t=>got.push(t),30);const c=b.cancel();"
            "setTimeout(()=>console.log(JSON.stringify({got,c,again:b.cancel(),late:a.cancel(),pe:L.PREVIEW_MS})),80);")
    r = node(["-e", code], json.dumps({"js": S.CLIENT_JS}))
    assert json.loads(r.stdout) == {"got": ["one"], "c": True, "again": False, "late": False, "pe": 2000}      # T244 (C-34): 2 s again, as designed (T213 had made it 0.8 s)


# ------------------------------------------------------------------------------------------------ the pages
def check_syntax(js: str) -> None:
    node(["--check", "--input-type=commonjs", "-"], js)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_script_of_the_pages_parses():
    check_syntax(S.CLIENT_JS)
    check_syntax((L.STATIC / "dash.js").read_text())
    scripts = re.findall(r"<script>(.*?)</script>", (L.STATIC / "cam.html").read_text(), re.DOTALL)
    assert len(scripts) == 1      # T225: the two document.write loaders became <script src> tags
    for s in scripts:
        check_syntax(s.replace("<\\/script>", "</script>"))


def test_the_pages_have_the_voice_controls():
    cam, dash = (L.STATIC / "cam.html").read_text(), (L.STATIC / "dash.html").read_text()
    for page in (cam, dash):
        assert 'id="mic"' in page and 'id="icancel"' in page and "/speech.js" in page
    assert 'id="speak"' in cam and 'id="sound"' in dash      # T244 (C-83): one sound switch per page
    assert 'id="h-stt"' in dash
    js = (L.STATIC / "dash.js").read_text()
    assert 'e.type === "stt"' in js and "h-stt" in js and "V.speechFrame" in js and "startPreview" in js
    assert "speaker.enabled = false" not in cam and "enabled: false" in cam      # the phone starts silent until its switch says so
    assert 'localStorage.getItem("lv-sound") !== "off"' in js and "speaker.enabled = soundBox.checked" in js      # the dashboard starts with sound
