"""T187 (Decision 46): voice for instructions and alerts.

Server side: the speech message of the sockets (framing and limits), the audio decoder, the Whisper engine (vLLM, in process)
and `Transcriber`, which turns one utterance into text. Audio is used for commands only (Decision 45); it is decoded in memory,
transcribed, and dropped: nothing of it is stored in the history or written to a log.

Browser side: `CLIENT_JS`, served by live_server at /speech.js and used by both pages (push-to-talk recorder, message framing,
the transcript preview, the spoken texts and the speech queue). The pure functions of it (`alertText`, `confirmText`, the queue)
have a Python mirror below (`alert_text`, `confirm_text`, `SpeechQueue`); tests/unit/test_speech.py runs both on the same cases.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import struct
import threading
import time

import numpy as np

RATE = 16000                         # Hz, mono float32 in [-1, 1]: Whisper's input
MAX_SPEECH_S = 10.0                  # an utterance is at most this long (the page stops recording; the server checks the audio)
DURATION_SLACK_S = 0.5               # recorders add a little at the end; longer than MAX_SPEECH_S + this is refused
MIN_SPEECH_S = 0.3                   # shorter than this is a mis-tap
MAX_SPEECH_BYTES = 2_000_000         # 10 s of 16 kHz int16 PCM is 320 kB; Opus/WebM is about 20 kB
MAX_HEADER_BYTES = 512
SILENCE_RMS = 0.002                  # below this the audio is silence: Whisper would invent a phrase for it
# T244 (C-34): one loudness value over the whole recording let fan noise or a cough through (Whisper makes a phrase of it). Speech needs
# VOICED_MIN_S of 20 ms frames whose loudness is VOICED_OVER_FLOOR times the quietest tenth of the recording (about +9.5 dB) or more:
# a steady noise has no such frames, a spoken word (with its pauses) has many.
VOICED_FRAME_S = 0.02
VOICED_MIN_S = 0.3
VOICED_OVER_FLOOR = 3.0
FLOOR_QUANTILE = 0.1
MAX_IN_FLIGHT = 2                    # utterances being transcribed or waiting for the engine; more are refused
MIME_KINDS = {"audio/webm": "container", "audio/ogg": "container", "audio/mp4": "container", "audio/x-m4a": "container",
              "audio/wav": "container", "audio/x-wav": "container", "audio/mpeg": "container",
              "audio/pcm": "pcm16", "audio/l16": "pcm16"}      # pcm16: raw little-endian int16 at RATE, mono
# T296: FP8 weights by default. OpenAI publishes no FP8 Whisper; RedHatAI/whisper-large-v3-turbo-FP8-dynamic is an llm-compressor FP8_DYNAMIC
# copy (compressed-tensors: Linear weights FP8 per channel, activations FP8 per token, dynamic; Hub sha e72a6dca, card: "ready for inference
# with vLLM >= 0.5.2"); its preprocessor and generation configs equal openai's (read 26 Nov 2026). vLLM's whisper.py passes quant_config to
# the attention and MLP Linears; the two encoder Conv1d, embeddings and LayerNorms stay fp16. LV_STT_QUANT: "fp8_ckpt" (default) | "none"
# (the BF16-era fp16 weights, the opt-out). UNVERIFIED on vLLM 0.34.0 (nothing in this repository has loaded it).
STT_BF16_MODEL = "openai/whisper-large-v3-turbo"
STT_FP8_MODEL = "RedHatAI/whisper-large-v3-turbo-FP8-dynamic"
STT_MODEL = STT_FP8_MODEL
STT_QUANTS = ("fp8_ckpt", "none")


def stt_model(env=None) -> str:
    """T296: the Whisper checkpoint for LV_STT_QUANT (unset or empty = fp8_ckpt); anything else is an error."""
    raw = (os.environ if env is None else env).get("LV_STT_QUANT")
    q = (raw or "").strip().lower() or "fp8_ckpt"
    if q not in STT_QUANTS:
        raise ValueError(f"LV_STT_QUANT {raw!r}: choose from {', '.join(STT_QUANTS)}")
    return STT_FP8_MODEL if q == "fp8_ckpt" else STT_BF16_MODEL
STT_GIB = 2.2                        # the engine's vLLM budget; M143 log: weights 1.6 GiB, KV 0.01 GiB, activations 0.04 GiB (was 3.0)
DECODER_PROMPT = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"      # English, transcription, no timestamps
# T215 (B-A23): the engine arguments. vLLM logs "max_num_batched_tokens (2048) exceeds max_num_seqs * max_model_len (896)": a warning only. The
# value that ran (the T187 retry in MODAL_COST_LOG) is kept: 896 is below the 1500 encoder positions of one 30 s Whisper input, and vLLM may
# refuse that (the T187 error text is not in this repository and no vLLM is installed here to run its check): 896 is NOT adopted until a GPU
# start shows it works.
# T236: the warning fixed without going below the 1500 encoder positions: max_num_seqs 4 (448 is Whisper's own decoder limit, it cannot grow)
# and max_num_batched_tokens = 4 x 448 = 1,792 >= 1500, so the product is no longer exceeded and one 30 s input still fits a step. The KV of
# 4 sequences is 0.19 GiB of the 0.46 the 2.2 GiB budget held (modal_live.STT_GIB). NOT RUN on a GPU yet.
ENGINE_MAX_MODEL_LEN = 448
ENGINE_MAX_NUM_SEQS = 4
ENGINE_MAX_BATCHED_TOKENS = ENGINE_MAX_NUM_SEQS * ENGINE_MAX_MODEL_LEN
WHISPER_ENCODER_TOKENS = 1500        # one 30 s window: 3000 mel frames, stride 2
MAX_NEW_TOKENS = 128                # 10 s of speech is at most about 60 tokens
WARMUP_S = 1.0                       # seconds of silence run through the engine at start-up


class SpeechError(ValueError):
    """An utterance that cannot be used; the message is shown to the user."""


# ------------------------------------------------------------------------------------------------ switches
def stt_enabled(env) -> bool:
    """`LV_STT=0` (or off / false / no) turns speech recognition off; unset or empty means on."""
    v = (env.get("LV_STT") or "").strip().lower()
    return v not in ("0", "off", "false", "no")


# ------------------------------------------------------------------------------------------------ message framing
def parse_speech_message(data: bytes) -> tuple[dict, bytes]:
    """4-byte big-endian header length N, N bytes of UTF-8 JSON {"type":"speech","seq":int,"mime":str,"dur_ms":number}, then the
    audio bytes (one utterance). -> (header with "mime" reduced to its type, audio). Raises SpeechError."""
    if len(data) < 4:
        raise SpeechError("speech message shorter than its length prefix")
    (n,) = struct.unpack(">I", data[:4])
    if n == 0 or n > MAX_HEADER_BYTES:
        raise SpeechError(f"header length {n} out of range (1..{MAX_HEADER_BYTES})")
    if len(data) < 4 + n:
        raise SpeechError("speech message shorter than its header")
    try:
        hdr = json.loads(data[4:4 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise SpeechError("header is not UTF-8 JSON") from e
    if not isinstance(hdr, dict) or hdr.get("type") != "speech":
        raise SpeechError('header type must be "speech"')
    seq = hdr.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise SpeechError("seq must be a non-negative integer")
    mime = hdr.get("mime")
    if not isinstance(mime, str):
        raise SpeechError("mime must be a string")
    mime = mime.split(";")[0].strip().lower()
    if mime not in MIME_KINDS:
        raise SpeechError(f"audio type {mime!r} is not supported")
    hdr["mime"] = mime
    dur = hdr.get("dur_ms")
    if isinstance(dur, bool) or not isinstance(dur, int | float) or not math.isfinite(dur) or dur <= 0:
        raise SpeechError("dur_ms must be a positive number")
    if dur > (MAX_SPEECH_S + DURATION_SLACK_S) * 1000.0:
        raise SpeechError(f"utterance longer than {MAX_SPEECH_S:g} s")
    audio = data[4 + n:]
    if not audio:
        raise SpeechError("audio missing")
    if len(audio) > MAX_SPEECH_BYTES:
        raise SpeechError("audio too large")
    return hdr, audio


def encode_speech_message(seq: int, mime: str, dur_ms: float, audio: bytes) -> bytes:
    """The page's framing (the same as the JS `speechFrame`); used by the tests and the fake clients."""
    head = json.dumps({"type": "speech", "seq": seq, "mime": mime, "dur_ms": dur_ms}).encode()
    return struct.pack(">I", len(head)) + head + audio


# ------------------------------------------------------------------------------------------------ audio
def decode_audio(audio: bytes, mime: str) -> np.ndarray:
    """One utterance -> mono float32 at RATE. Containers (WebM/Opus, Ogg, MP4/AAC, WAV) go through PyAV; `audio/pcm` is raw int16.
    Decoding stops with SpeechError when the audio is longer than the limit (no unbounded decode of a small, crafted file)."""
    limit = int((MAX_SPEECH_S + DURATION_SLACK_S) * RATE)
    if MIME_KINDS.get(mime) == "pcm16":
        if len(audio) % 2:
            raise SpeechError("PCM audio has an odd number of bytes")
        x = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        if len(x) > limit:
            raise SpeechError(f"utterance longer than {MAX_SPEECH_S:g} s")
        return x
    import av
    chunks, n = [], 0
    try:
        with av.open(io.BytesIO(audio)) as c:
            stream = next((s for s in c.streams if s.type == "audio"), None)
            if stream is None:
                raise SpeechError("no audio track in the recording")
            rs = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in c.decode(stream):
                for f in rs.resample(frame):
                    a = f.to_ndarray().reshape(-1)
                    chunks.append(a)
                    n += len(a)
                if n > limit:
                    raise SpeechError(f"utterance longer than {MAX_SPEECH_S:g} s")
            for f in rs.resample(None):
                chunks.append(f.to_ndarray().reshape(-1))
    except SpeechError:
        raise
    except Exception as e:      # any decoder failure is a bad recording, not a server error
        raise SpeechError(f"could not decode the recording ({type(e).__name__})") from e
    if not chunks:
        raise SpeechError("the recording is empty")
    x = np.concatenate(chunks).astype(np.float32)
    if len(x) > limit:
        raise SpeechError(f"utterance longer than {MAX_SPEECH_S:g} s")
    return x


def clean_text(text: str) -> str:
    """The engine's text without special tokens, and with one space between words."""
    t = text
    while "<|" in t and "|>" in t:
        a = t.index("<|")
        b = t.index("|>", a) + 2
        t = t[:a] + " " + t[b:]
    return " ".join(t.split())


# ------------------------------------------------------------------------------------------------ engine
class VllmWhisper:
    """Whisper large-v3-turbo on vLLM's encoder-decoder support, in this process (the confirm stack and the proposer are vLLM engines
    of this process too). The prompt is vLLM's explicit encoder/decoder form (examples/offline_inference/encoder_decoder_multimodal.py);
    UNVERIFIED on vLLM 0.34.0: nothing in this repository has run it."""

    def __init__(self, gpu_util: float, model: str | None = None) -> None:
        from vllm import SamplingParams

        from secondlook.watch.engines import EngineGuard
        self.gpu_util, self.model = gpu_util, model or stt_model()      # T296: FP8 checkpoint unless LV_STT_QUANT=none
        self.llm = self._build()
        self.params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=True)
        self.guard = EngineGuard("speech-to-text", self.restart)      # T236: a dead engine is built again

    def _build(self):
        from vllm import LLM
        return LLM(model=self.model, dtype="half", max_model_len=ENGINE_MAX_MODEL_LEN, max_num_seqs=ENGINE_MAX_NUM_SEQS,
                   max_num_batched_tokens=ENGINE_MAX_BATCHED_TOKENS, gpu_memory_utilization=self.gpu_util,
                   limit_mm_per_prompt={"audio": 1}, seed=0)

    def _run(self, samples: np.ndarray) -> str:
        prompt = {"encoder_prompt": {"prompt": "", "multi_modal_data": {"audio": (samples, RATE)}},
                  "decoder_prompt": DECODER_PROMPT}
        return self.llm.generate(prompt, self.params, use_tqdm=False)[0].outputs[0].text

    def transcribe(self, samples: np.ndarray) -> str:
        try:
            return self.guard.call(self._run, samples)
        except Exception as e:
            from secondlook.watch.engines import EngineUnavailable
            if isinstance(e, EngineUnavailable):
                raise SpeechError("speech-to-text is restarting; try again in a moment") from e
            raise

    def restart(self) -> None:
        """T236: the engine again (EngineGuard's thread): the old one freed, a new one with the same arguments, one second of silence."""
        from secondlook.watch.engines import shutdown_llm
        old, self.llm = self.llm, None
        shutdown_llm(old)
        del old
        self.llm = self._build()
        self._run(np.zeros(int(WARMUP_S * RATE), dtype=np.float32))

    def close(self) -> None:
        self.llm = None


def voiced_seconds(samples: np.ndarray, rate: int = RATE) -> float:
    """T244 (C-34): seconds of 20 ms frames that are well above the recording's own floor (its quietest tenth) and above SILENCE_RMS."""
    n = int(VOICED_FRAME_S * rate)
    k = len(samples) // n
    if k == 0:
        return 0.0
    rms = np.sqrt(np.mean(np.square(samples[:k * n].reshape(k, n).astype(np.float64)), axis=1))
    floor = float(np.quantile(rms, FLOOR_QUANTILE))
    voiced = int(np.count_nonzero(rms >= max(SILENCE_RMS, VOICED_OVER_FLOOR * floor)))
    return voiced * VOICED_FRAME_S


class Transcriber:
    """One utterance at a time through `engine.transcribe(samples float32 mono RATE) -> str`. Thread-safe; keeps no audio."""

    def __init__(self, engine, clock=time.perf_counter) -> None:
        self.engine, self.clock = engine, clock
        self.lock = threading.Lock()          # the in-flight counter
        self.run_lock = threading.Lock()      # one utterance in the engine at a time
        self.in_flight = 0
        self.count = 0
        self.last_stt_s: float | None = None

    def reserve(self) -> None:
        """Take a place in the queue (before the audio is decoded); SpeechError when MAX_IN_FLIGHT are already waiting."""
        with self.lock:
            if self.in_flight >= MAX_IN_FLIGHT:
                raise SpeechError("busy: still transcribing the last utterance")
            self.in_flight += 1

    def release(self) -> None:
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)

    def transcribe(self, audio: bytes, mime: str) -> dict:
        """-> {"text", "stt_s" (decode + engine seconds), "audio_s"}. Raises SpeechError (too short, silent, no words)."""
        t0 = self.clock()
        samples = decode_audio(audio, mime)
        audio_s = len(samples) / RATE
        if audio_s < MIN_SPEECH_S:
            raise SpeechError("too short: hold the button while you speak")
        if float(np.sqrt(np.mean(np.square(samples)))) < SILENCE_RMS or voiced_seconds(samples) < VOICED_MIN_S:
            raise SpeechError("no speech heard")
        text = self.run(samples)
        if not text:
            raise SpeechError("no speech heard")
        stt_s = self.clock() - t0
        self.last_stt_s = stt_s
        self.count += 1
        return {"text": text, "stt_s": round(stt_s, 3), "audio_s": round(audio_s, 2)}

    def run(self, samples: np.ndarray) -> str:
        with self.run_lock:
            return clean_text(self.engine.transcribe(samples))

    def warm_up(self, seconds: float = WARMUP_S) -> float:
        """One second of silence through the engine (compiles and allocates); the text is discarded. -> seconds taken."""
        t0 = self.clock()
        self.run(np.zeros(int(seconds * RATE), dtype=np.float32))
        return self.clock() - t0

    def close(self) -> None:
        close = getattr(self.engine, "close", None)
        if close is not None:
            close()


def load_stt(env, gpu_util: float, say=print, engine_factory=VllmWhisper, warm_up: bool = True) -> Transcriber | None:
    """Build the speech-to-text engine and warm it up; None when `LV_STT=0`. Failures raise (the container does not start half-ready)."""
    if not stt_enabled(env):
        say("[lv-live] speech-to-text: off (LV_STT=0)", flush=True)
        return None
    tr = Transcriber(engine_factory(gpu_util))
    try:
        if warm_up:
            say(f"[lv-live] speech-to-text warm-up ({WARMUP_S:g} s of silence): {tr.warm_up():.2f} s", flush=True)
    except BaseException:
        tr.close()
        raise
    return tr


# ------------------------------------------------------------------------------------------------ spoken texts and queue (mirror of CLIENT_JS)
def _list_text(xs: list[str]) -> str:
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def _is_ing(rule: str) -> bool:
    return re.fullmatch(r"[A-Za-z]{3,}ing", rule.split(" ")[0]) is not None


def alert_text(a: dict) -> str:
    """The sentence read for an alert: "P1 is drinking", "P2: opens the door", "Someone is waving", "Alert: door opens"."""
    rule = str(a.get("rule") or a.get("label") or "").strip()
    if not rule:
        return "Alert"
    scope = a.get("scope")
    who = a.get("person") or (scope if scope and scope != "everyone" else "")
    ing = _is_ing(rule)
    if who:
        return f"{who} is {rule}" if ing else f"{who}: {rule}"
    return f"Someone is {rule}" if ing else f"Alert: {rule}"


def confirm_text(ev: dict | None) -> str:
    """The sentence read for a rule confirmation (an `instruction` event) or a failure (`plan_error`); "" for anything else."""
    if not ev:
        return ""
    if ev.get("type") == "plan_error":
        return "Sorry, I could not do that"
    if ev.get("type") != "instruction":
        return ""
    plan = ev.get("plan") or {}
    mode = ev.get("mode") or plan.get("mode")
    labels = [str(w.get("label")) for w in (plan.get("watch") or []) if w.get("label")]
    if mode == "clear":
        return "Stopped watching everything"
    if mode == "remove":
        return "Stopped watching " + _list_text(labels) if labels else ""
    if mode in ("add", "replace") and labels:
        scope = ev.get("scope")
        who = f"{scope} " if scope and scope != "everyone" else ""
        return f"Now watching {who}for {_list_text(labels)}"
    return ""


class SpeechQueue:
    """Spoken items never overlap: one is spoken, at most one waits, and a newer item replaces the waiting one (the newest alert is
    read first; an older one that never got its turn is dropped). `offer` -> the item to speak now, or None; `finish` is called when the
    spoken item ended -> the next item to speak, or None."""

    def __init__(self) -> None:
        self.speaking = False
        self.pending = None
        self.dropped = 0

    def offer(self, item):
        if not self.speaking:
            self.speaking = True
            return item
        if self.pending is not None:
            self.dropped += 1
        self.pending = item
        return None

    def finish(self):
        if self.pending is not None:
            item, self.pending = self.pending, None
            return item
        self.speaking = False
        return None


# ------------------------------------------------------------------------------------------------ the browser module
CLIENT_JS = r"""/* SecondLook voice (T187): push-to-talk, message framing, transcript preview, spoken texts and the speech queue. */
"use strict";
(function (root) {
  // T244: the preview is 2 s as designed (C-34: 0.8 s sent noise as an instruction); the microphone closes 8 s after a press (C-41: the phone
  // showed "microphone in use" for a minute); NO_ANSWER_MS: "Transcribing..." gives up when no transcript came (the socket dropped)
  const MAX_MS = 10000, MIN_MS = 300, PREVIEW_MS = 2000, KEEP_MIC_MS = 8000, NO_ANSWER_MS = 8000, WATCHDOG_MS = 15000, CHIME_GAP_MS = 350;
  const NO_ANSWER_TEXT = "No answer. Hold to talk again.";

  function listText(xs) {
    if (xs.length <= 1) return xs.join("");
    return xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];
  }
  function isIng(rule) {
    return /^[A-Za-z]{3,}ing$/.test(rule.split(" ")[0]);      // "drinking", "waving"; not "sing" or "ring"
  }
  function alertText(a) {
    const rule = String((a && (a.rule || a.label)) || "").trim();
    if (!rule) return "Alert";
    const who = a.person || (a.scope && a.scope !== "everyone" ? a.scope : "");
    const ing = isIng(rule);
    if (who) return ing ? who + " is " + rule : who + ": " + rule;
    return ing ? "Someone is " + rule : "Alert: " + rule;
  }
  function confirmText(ev) {
    if (!ev) return "";
    if (ev.type === "plan_error") return "Sorry, I could not do that";
    if (ev.type !== "instruction") return "";
    const plan = ev.plan || {}, mode = ev.mode || plan.mode;
    const labels = (plan.watch || []).filter((w) => w.label).map((w) => String(w.label));
    if (mode === "clear") return "Stopped watching everything";
    if (mode === "remove") return labels.length ? "Stopped watching " + listText(labels) : "";
    if ((mode === "add" || mode === "replace") && labels.length) {
      const who = ev.scope && ev.scope !== "everyone" ? ev.scope + " " : "";
      return "Now watching " + who + "for " + listText(labels);
    }
    return "";
  }

  /* One item is spoken, at most one waits; a newer item replaces the waiting one. */
  function newQueue() { return { speaking: false, pending: null, dropped: 0 }; }
  function offer(q, item) {
    if (!q.speaking) { q.speaking = true; return item; }
    if (q.pending !== null) q.dropped += 1;
    q.pending = item;
    return null;
  }
  function finish(q) {
    if (q.pending !== null) { const x = q.pending; q.pending = null; return x; }
    q.speaking = false;
    return null;
  }

  /* T279: the push-to-talk legs, one row per utterance, page-wide (LVSpeech.legs, on both pages; the browser checks read legs.summary()).
     PushToTalk notes the release, the recorder's blob and the send (onAudio's return: the socket's bufferedAmount before and after the
     ws.send); speechFrame notes the seq and size; the page notes the upload drained (bufferedAmount back to 0), the reply handled
     (transcriptPlan does it too, so a page that only calls that is timed) with the server's times (t_rx_ms: the message received, t_tx_ms:
     the reply written, server wall ms; srv_ms: between them on the server's monotonic clock), and the transcript on screen. Times are
     performance.now() ms, walls timeOrigin + now. Timings only: no audio, no text. */
  function makeLegs(keep, clock, wallClock) {
    const rows = [], now = clock || (() => performance.now()), wall = wallClock || (() => performance.timeOrigin + performance.now());
    let cur = null;
    const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
    const d = (a, b) => (num(a) === null || num(b) === null ? null : Math.round(b - a));
    const bySeq = (seq) => { for (let i = rows.length - 1; i >= 0; i--) if (rows[i].seq === seq) return rows[i]; return null; };
    function summary(r) {
      const srv = num(r.srv_ms), sendToHandled = d(r.sent, r.handled);
      return { seq: r.seq == null ? null : r.seq, blob_bytes: r.blob_bytes == null ? null : r.blob_bytes, frame_bytes: r.frame_bytes == null ? null : r.frame_bytes,
        buffered_at_send: r.buffered == null ? null : r.buffered, buffered_after_send: r.buffered_after == null ? null : r.buffered_after,
        release_to_blob_ms: d(r.release, r.blob), blob_to_send_ms: d(r.blob, r.sent), send_to_drained_ms: d(r.sent, r.drained),
        send_to_rx_ms: d(r.sent_wall, num(r.t_rx_ms)), srv_ms: srv === null ? null : Math.round(srv), stt_ms: num(r.stt_s) === null ? null : Math.round(r.stt_s * 1000),
        tx_to_handled_ms: d(num(r.t_tx_ms), r.handled_wall), send_to_handled_ms: sendToHandled,
        net_ms: sendToHandled === null || srv === null ? null : Math.round(sendToHandled - srv),
        handled_to_screen_ms: d(r.handled, r.shown), release_to_handled_ms: d(r.release, r.handled), release_to_screen_ms: d(r.release, r.shown),
        release_wall_ms: num(r.release_wall) === null ? null : Math.round(r.release_wall), error: r.error === true,
        ...(r.kept != null ? { kept_ms: d(r.kept, r.sent) } : {}) };      // T280: only a row the page kept until its socket opened
    }
    let keptRow = null;      // T280: the row of a recording the page kept (its socket was not open); sentKept() times its send
    function sentAt(row, info) {
      row.sent = now(); row.sent_wall = wall();
      if (info && typeof info === "object") { row.buffered = num(info.buffered); row.buffered_after = num(info.after); }
    }
    return {
      rows,
      release() {
        cur = { release: now(), release_wall: wall() };
        rows.push(cur);
        if (rows.length > (keep || 20)) rows.shift();
        return cur;
      },
      blob(row, bytes) { if (row) { row.blob = now(); row.blob_bytes = bytes; } },
      frame(seq, bytes) { if (cur && cur.seq == null) { cur.seq = seq; cur.frame_bytes = bytes; } },
      sent(row, info) {
        if (!row) return;
        if (info && info.kept === true) { row.kept = now(); keptRow = row; return; }      // T280: sent later (sentKept)
        sentAt(row, info);
      },
      sentKept(info) { const r = keptRow; keptRow = null; if (r && r.sent == null) sentAt(r, info); },
      drained(seq) { const r = bySeq(seq); if (r && r.drained == null) r.drained = now(); },
      reply(m) {
        const r = m && typeof m.seq === "number" ? bySeq(m.seq) : null;
        if (!r || r.handled != null) return;
        r.handled = now(); r.handled_wall = wall();
        r.t_rx_ms = m.t_rx_ms; r.t_tx_ms = m.t_tx_ms; r.srv_ms = m.srv_ms; r.stt_s = m.stt_s; r.error = !!m.error;
      },
      shown(seq) { const r = bySeq(seq); if (r && r.handled != null && r.shown == null) r.shown = now(); },
      summary() { return rows.map(summary); },
    };
  }
  const legs = makeLegs();

  /* T279: the page-wide push-to-talk signal (LVSpeech.talk): on from the press until the reply arrives (legs.reply), off when nothing was
     recorded, and at the latest NO_ANSWER_MS after the release (a lost reply). The camera sender of this page (capture.js) reads on() and
     drops to its lowest level, so the speech frame and its reply do not wait behind camera frames; the dashboard also tells the server,
     which asks the cameras of other devices to do the same. subscribe(fn): fn(on) at each change. */
  function makeTalk(setT, clearT) {
    const st = setT || ((f, ms) => { const h = setTimeout(f, ms); if (h && h.unref) h.unref(); return h; }), ct = clearT || ((h) => clearTimeout(h));
    let on = false, timer = null;
    const subs = [];
    function set(v) {
      ct(timer); timer = null;
      if (v === on) return;
      on = v;
      for (const f of subs.slice()) { try { f(v); } catch (e) { /* a subscriber's error */ } }
    }
    return {
      press() { set(true); },
      released() { if (!on) return; ct(timer); timer = st(() => { timer = null; set(false); }, NO_ANSWER_MS); },
      end() { set(false); },
      on: () => on,
      subscribe(f) { subs.push(f); },
    };
  }
  const talk = makeTalk();
  const noteReply = legs.reply;
  legs.reply = (m) => { noteReply(m); if (m && m.type === "transcript") talk.end(); };      // the reply (or its error) ends the signal

  /* Binary message: 4-byte big-endian header length, JSON {type:"speech", seq, mime, dur_ms}, the recording. */
  function speechFrame(seq, mime, durMs, blob) {
    const head = new TextEncoder().encode(JSON.stringify({ type: "speech", seq: seq, mime: mime, dur_ms: durMs }));
    const prefix = new Uint8Array(4);
    new DataView(prefix.buffer).setUint32(0, head.length, false);
    const out = new Blob([prefix, head, blob]);
    legs.frame(seq, out.size);      // T279
    return out;
  }

  /* The transcript sits in the instruction box for delayMs; cancel() stops the submit, now() sends it at once ("Send now"). */
  function startPreview(text, submit, delayMs) {
    let done = false;
    const timer = setTimeout(() => { if (!done) { done = true; submit(text); } }, delayMs == null ? PREVIEW_MS : delayMs);
    return { cancel() { if (!done) { done = true; clearTimeout(timer); return true; } return false; },
      now() { if (done) return false; done = true; clearTimeout(timer); submit(text); return true; }, get pending() { return !done; } };
  }

  /* T244 (C-34): what a page does with a transcript. The server labels it (kind: instruction | question | unclear; an older server sends
     no kind: an instruction). An instruction or a question is sent after the preview; "unclear" waits for a tap; an instruction that would
     stop or replace every rule asks first (a spoken instruction never clears the rules without a tap).
     -> {act: "preview" | "ask" | "confirm" | "none", kind, text, line} */
  const KINDS = Object.freeze(["instruction", "question", "unclear"]);
  const SWEEP_CLEAR = /\b(stop|clear|cancel|forget|remove|delete|reset|end)\b.*\b(everything|all|every\s+rule|all\s+rules|anything)\b/i;
  const SWEEP_REPLACE = /\binstead\b|^\s*(only|just)\s+(watch|look|tell)\b|\breplace\b/i;
  function sweepOf(text) { return SWEEP_CLEAR.test(text) ? "clear" : SWEEP_REPLACE.test(text) ? "replace" : ""; }
  function transcriptPlan(m) {
    legs.reply(m);      // T279: the reply handled (once per utterance; the dashboard notes it earlier, at its handler's start)
    const text = String((m && m.text) || "").replace(/\s+/g, " ").trim();
    const kind = m && KINDS.indexOf(m.kind) >= 0 ? m.kind : "instruction";
    if (!text) return { act: "none", kind, text, line: "" };
    const q = '"' + text + '"';
    if (kind === "unclear") return { act: "ask", kind, text, line: "Heard: " + q + ". That does not look like an instruction." };
    const sweep = kind === "instruction" ? sweepOf(text) : "";
    if (sweep === "clear") return { act: "confirm", kind, text, line: "Heard: " + q + ". Stop watching everything?" };
    if (sweep === "replace") return { act: "confirm", kind, text, line: "Heard: " + q + ". Replace the rules you have?" };
    return { act: "preview", kind, text, line: "Heard: " + q + ". Sending in " + Math.round(PREVIEW_MS / 1000) + " s" };
  }
  /* the line after a sent text: "Asking: ..." for a question (the answer follows), else "Sending: ..." */
  const sentLine = (kind, text) => (kind === "question" ? "Asking: " : "Sending: ") + text;

  /* T237: the one gate of every sound a live page makes. announce(kind, text, alert) is heard only for a kind in SPOKEN: an alert, the
     answer to a question the user asked by voice, the voice the user just picked in the picker. Everything else (transcripts, rule
     confirmations and removals, status, errors, camera changes, person labels) is shown as text by the page and never reaches the voice.
     T244 (C-35): an alert for the same rule and person waits REPEAT_STEPS_MS between heard repeats (20 s, then 60 s, then 300 s), and the
     steps start again after QUIET_RESET_MS without that alert; over MAX_PER_MIN alert sentences in a minute an alert is a chime only;
     mute(alert) silences one rule and person for MUTE_MS (the page still lists every alert). An alert is spoken when say(text) takes it,
     else it is a chime (chime()). chimeBefore(text) is the voices' chime callback: a chime only before an alert's sentence.
     announce(kind, text, alert, force): force (the answer to the question this page asked) is passed to say. o.store: {get(), set(obj)}
     keeps the repeat table and the mutes across a reload. -> "spoken" / "chimed" / false. */
  const SPOKEN = Object.freeze(["alert", "answer", "sample"]), REPEAT_MS = 20000;
  const REPEAT_STEPS_MS = Object.freeze([20000, 60000, 300000]), QUIET_RESET_MS = 600000, MAX_PER_MIN = 4, MUTE_MS = 600000;
  function alertKey(a) {
    const x = a || {};
    return String(x.rule || x.label || "") + "|" + String(x.person || (x.scope && x.scope !== "everyone" ? x.scope : "") || "everyone");
  }
  class Announcer {
    constructor(o) {
      this.say = o.say; this.chime = o.chime || (() => false); this.now = o.now || (() => Date.now());
      this.steps = o.repeatMs != null ? [o.repeatMs] : REPEAT_STEPS_MS.slice();
      this.store = o.store || null;
      this.last = new Map();      // alertKey -> {at: last heard, n: times heard in this run, seen: last alert, heard or not}
      this.mutes = new Map();      // alertKey -> muted until
      this.recent = [];      // when alert sentences were spoken (the per-minute limit)
      this.alertTexts = new Map();      // the sentences of alerts heard lately -> when (chimeBefore)
      this._load();
    }
    _load() {
      if (!this.store) return;
      try {
        const s = this.store.get() || {}, t = this.now();
        for (const [k, v] of Object.entries(s.last || {})) if (v && t - v.seen < QUIET_RESET_MS) this.last.set(k, v);
        for (const [k, until] of Object.entries(s.mutes || {})) if (until > t) this.mutes.set(k, until);
      } catch (e) { /* a broken store: start empty */ }
    }
    _save() {
      if (!this.store) return;
      try { this.store.set({ last: Object.fromEntries(this.last), mutes: Object.fromEntries(this.mutes) }); } catch (e) { /* storage refused */ }
    }
    allows(kind) { return SPOKEN.indexOf(kind) >= 0; }
    gapAfter(n) { return this.steps[Math.min(Math.max(n, 1), this.steps.length) - 1]; }      // the wait after the n-th heard repeat
    muted(alert) { const u = this.mutes.get(alertKey(alert)); return u !== undefined && u > this.now(); }
    mute(alert, ms) { this.mutes.set(alertKey(alert), this.now() + (ms == null ? MUTE_MS : ms)); this._save(); return true; }
    unmute(alert) { const had = this.mutes.delete(alertKey(alert)); this._save(); return had; }
    announce(kind, text, alert, force) {
      if (!this.allows(kind) || !text) return false;
      if (kind !== "alert") return this.say(String(text), !!force) ? "spoken" : false;
      const k = alertKey(alert), t = this.now();
      let prev = this.last.get(k);
      if (prev && t - prev.seen >= QUIET_RESET_MS) prev = undefined;      // quiet for 10 minutes: the steps start again
      if (prev) prev.seen = t;
      if (this.muted(alert)) { this._save(); return false; }
      if (prev && t - prev.at < this.gapAfter(prev.n)) { this._save(); return false; }
      for (const [s, at] of this.alertTexts) if (t - at > 60000) this.alertTexts.delete(s);
      this.recent = this.recent.filter((x) => t - x < 60000);
      let out = false;
      if (this.recent.length < MAX_PER_MIN) {
        this.alertTexts.set(String(text), t);
        if (this.say(String(text), false)) { out = "spoken"; this.recent.push(t); }
        else this.alertTexts.delete(String(text));
      }
      if (!out && this.chime()) out = "chimed";
      if (out) this.last.set(k, { at: t, n: prev ? prev.n + 1 : 1, seen: t });
      this._save();
      return out;
    }
    chimeBefore(text) { return this.alertTexts.has(String(text)); }
  }

  /* T237: a page must not start a stopped system (an open page that kept reconnecting woke a GPU container after Stop). Every request
     a page makes by itself (a socket's reconnect, a poll) asks allowed() first. The page is stopped by the server's word: {"type":"stopping"}
     or a socket closed with CLOSE_STOPPING ("server"); a close with CLOSE_SIGNED_OUT ends the session ("signed_out"). Nothing reconnects then
     until resume(), called from a user's tap. onStop(why) / onResume() tell the page.
     T244 (C-78): a network gap is not a stop. failed() counts a failed attempt; nextDelay() is the wait before the next one (FIRST_RETRY_MS
     after the first failure, then RETRY_FAST_MS for FAST_FOR_MS, then RETRY_SLOW_MS); only after GIVE_UP_MS without the server the page stops
     ("unreachable"; a tap tries again). ok() is called when the server answered (a state or a pong, not a bare open: C-77). */
  const CLOSE_STOPPING = 4503, CLOSE_SIGNED_OUT = 4401, STOPPED_TEXT = "Stopped. Start it again from the SecondLook app";
  const SIGNED_OUT_TEXT = "Signed out", UNREACHABLE_TEXT = "No connection for 10 minutes. Tap to try again";
  const FIRST_RETRY_MS = 1000, RETRY_FAST_MS = 8000, RETRY_SLOW_MS = 30000, FAST_FOR_MS = 120000, GIVE_UP_MS = 600000;
  const offlineText = (ms) => "No connection. Trying again in " + Math.max(1, Math.ceil(ms / 1000)) + " s.";
  class LinkGuard {
    constructor(o) {
      const x = o || {};
      this.now = x.now || (() => Date.now()); this.giveUpMs = x.giveUpMs || GIVE_UP_MS;
      this.onStop = x.onStop || (() => {}); this.onResume = x.onResume || (() => {});
      this.fails = 0; this.downSince = null; this.stopped = false; this.why = null;
    }
    allowed() { return !this.stopped; }
    ok() { this.fails = 0; this.downSince = null; }
    get down() { return this.downSince !== null; }
    failed() {
      if (this.stopped) return true;
      this.fails += 1;
      if (this.downSince === null) this.downSince = this.now();
      if (this.now() - this.downSince >= this.giveUpMs) this._stop("unreachable");
      return this.stopped;
    }
    nextDelay() {
      if (this.fails <= 1) return FIRST_RETRY_MS;
      return this.downSince !== null && this.now() - this.downSince >= FAST_FOR_MS ? RETRY_SLOW_MS : RETRY_FAST_MS;
    }
    closed(code) {      // a socket's close -> stopped now?
      if (code === CLOSE_STOPPING) { this.stopping(); return true; }
      if (code === CLOSE_SIGNED_OUT) { this._stop("signed_out"); return true; }
      return this.failed();
    }
    stopping() { this._stop("server"); }
    signedOut() { this._stop("signed_out"); }
    _stop(why) { if (this.stopped) return; this.stopped = true; this.why = why; try { this.onStop(why); } catch (e) { /* the page's handler */ } }
    resume() {
      if (!this.stopped) return false;
      this.stopped = false; this.fails = 0; this.downSince = null; this.why = null;
      try { this.onResume(); } catch (e) { /* the page's handler */ }
      return true;
    }
  }
  /* T244 (C-77): a page whose session is gone goes to its own address once (the server answers the sign-in form there); a second time within
     SIGNIN_AGAIN_MS it stays and shows "Signed out. [Sign in]" (no reload loop when the form itself fails). -> true when it navigated. */
  const SIGNIN_AGAIN_MS = 600000;
  function signInOnce(storage, path, go, now) {
    const t = (now || Date.now)(), key = "lv-signin-at";
    let last = 0;
    try { last = +(storage && storage.getItem(key)) || 0; } catch (e) { last = 0; }
    if (last && t - last < SIGNIN_AGAIN_MS) return false;
    try { if (storage) storage.setItem(key, String(t)); } catch (e) { /* private mode: still once, this load */ }
    go(path);
    return true;
  }

  /* Spoken output: speechSynthesis through the queue, a chime before each item. chime(text) may return the ms to wait after it. */
  class Speaker {
    constructor(opts) {
      this.enabled = !!(opts && opts.enabled);
      this.chime = (opts && opts.chime) || (() => 0);
      this.q = newQueue();
      this.watchdog = null;
      this.held = false; this.gen = 0; this.current = null;      // T235: hold()
    }
    available() { return typeof root.speechSynthesis !== "undefined" && typeof root.SpeechSynthesisUtterance !== "undefined"; }
    setEnabled(on) {
      this.enabled = !!on;
      if (!this.available()) return;
      if (on) { try { root.speechSynthesis.speak(new root.SpeechSynthesisUtterance("")); } catch (e) { /* needs a gesture */ } }
      else { this.q = newQueue(); clearTimeout(this.watchdog); try { root.speechSynthesis.cancel(); } catch (e) { /* none */ } }
    }
    /* T235: no sound while push-to-talk records (see LVVoice.hold): the sentence being spoken stops and is said after the release. */
    hold(on) {
      on = !!on;
      if (on === !!this.held) return;
      this.held = on;
      if (on) {
        const keep = this.q.pending !== null ? this.q.pending : (this.q.speaking ? this.current : null);
        this.gen += 1;      // the callbacks of the sentence being spoken (its end, its chime gap) do nothing now
        this.q = newQueue(); this.q.pending = keep; clearTimeout(this.watchdog);
        try { if (this.available()) root.speechSynthesis.cancel(); } catch (e) { /* none */ }
        return;
      }
      const n = this.q.pending;
      this.q = newQueue();
      if (n !== null && n !== undefined) this.say(n);
    }
    say(text) {
      if (!this.enabled || !text || !this.available()) return false;
      if (this.held) { if (this.q.pending !== null) this.q.dropped += 1; this.q.pending = text; return true; }
      const first = offer(this.q, text);
      if (first !== null) this._speak(first);
      return true;
    }
    _next(gen) {
      if (gen !== this.gen) return;
      clearTimeout(this.watchdog);
      const n = finish(this.q);
      if (n !== null) this._speak(n);
    }
    _speak(text) {
      this.current = text;
      const gen = this.gen;
      let gap = 0;
      try { gap = this.chime(text) || 0; } catch (e) { gap = 0; }
      setTimeout(() => {
        if (gen !== this.gen) return;      // T235: pressed during the chime: hold() kept the sentence for after the release
        try {
          const u = new root.SpeechSynthesisUtterance(text);
          u.lang = "en-US";
          u.onend = u.onerror = () => this._next(gen);
          clearTimeout(this.watchdog);
          this.watchdog = setTimeout(() => this._next(gen), WATCHDOG_MS);      // a browser that never reports the end
          root.speechSynthesis.speak(u);
        } catch (e) { this._next(gen); }
      }, gap);
    }
  }

  /* Hold a button to record (MediaRecorder; Opus/WebM, or MP4 on Safari). onAudio(blob, mime, durMs) after the release.
     T213: the microphone stays open for keepMs after a press, so the next press records at once (and a phone page keeps one capture);
     a release before the recording started says "Hold a little longer".
     T235: onHold(true) at the press, onHold(false) when the recording ended or did not start: the page keeps its own sound off in
     between (its voice in the microphone makes the browser's echo canceller cut and garble the recording). */
  class PushToTalk {
    constructor(o) {
      this.button = o.button; this.onAudio = o.onAudio; this.onState = o.onState || (() => {}); this.onError = o.onError || (() => {});
      this.onHold = o.onHold || (() => {}); this.held = false;
      this.maxMs = o.maxMs || MAX_MS; this.keepMs = o.keepMs != null ? o.keepMs : KEEP_MIC_MS;
      this.token = 0; this.holding = false; this.rec = null; this.stream = null; this.opening = null; this.timer = null; this.keepTimer = null;
      const b = this.button;
      b.addEventListener("pointerdown", (e) => { e.preventDefault(); try { b.setPointerCapture(e.pointerId); } catch (x) { /* none */ } this.press(); });
      for (const t of ["pointerup", "pointercancel"]) b.addEventListener(t, () => this.release());
      b.addEventListener("contextmenu", (e) => e.preventDefault());
      b.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); this.press(); } });
      b.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") this.release(); });
    }
    static mime() {
      if (typeof root.MediaRecorder === "undefined") return null;
      return ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"].find((m) => root.MediaRecorder.isTypeSupported(m)) || "";
    }
    /* The open microphone stream, or the one being opened (presses that overlap share one getUserMedia call). */
    _stream() {
      if (this.stream && this.stream.getTracks().some((t) => t.readyState !== "ended")) return Promise.resolve(this.stream);
      if (!this.opening) {
        // T244 (C-34): no automatic gain: it lifts fan noise to speech level between words, and Whisper makes a phrase of it
        this.opening = navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false } }).then(
          (s) => { this.opening = null; this.stream = s; return s; }, (e) => { this.opening = null; throw e; });
      }
      return this.opening;
    }
    _keep() { clearTimeout(this.keepTimer); this.keepTimer = setTimeout(() => this.closeMic(), this.keepMs); }
    closeMic() {
      clearTimeout(this.keepTimer);
      if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    async press() {
      if (this.holding) return;
      this.holding = true;
      const token = ++this.token;
      const mime = PushToTalk.mime();
      if (mime === null) { this.holding = false; this.onError("This browser cannot record audio."); return; }
      this._hold(true);
      try {
        const stream = await this._stream();
        this._keep();
        if (this.token !== token) return;      // a newer press took over
        if (!this.holding) { this._hold(false); talk.end(); this.onError("Hold a little longer."); return; }      // released before the mic opened: it stays open, the next press is instant
        const chunks = [], t0 = performance.now();
        const rec = new root.MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
        this.rec = rec;
        rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
        rec.onstop = () => {
          clearTimeout(this.timer);
          this.rec = null;
          this._keep();
          this._hold(false);
          this.onState("idle");
          const leg = rec.leg || null;      // T279: the release's row
          const dur = performance.now() - t0, type = rec.mimeType || mime || "audio/webm";
          if (dur < MIN_MS || !chunks.length) { talk.end(); this.onError("Hold the button while you speak."); return; }
          const blob = new Blob(chunks, { type: type });
          legs.blob(leg, blob.size);
          const sent = this.onAudio(blob, type, Math.min(dur, this.maxMs));
          legs.sent(leg, sent);      // the page's onAudio sends the frame; it may return {buffered, after} (its socket's bufferedAmount)
        };
        rec.start();
        this.onState("recording");
        this.timer = setTimeout(() => this.release(), this.maxMs);
      } catch (e) {
        this.holding = false;
        this._hold(false);
        talk.end();
        this.onState("idle");
        this.onError(e && e.name === "NotAllowedError" ? "Microphone permission was refused." : "Microphone: " + ((e && e.message) || e));
      }
    }
    _hold(on) {
      if (this.held === on) return;
      this.held = on;
      if (on) talk.press(); else talk.released();      // T279: the signal lasts until the reply (legs.reply), at most NO_ANSWER_MS more
      try { this.onHold(on); } catch (e) { /* the page's handler must not stop the recording */ }
    }
    release() {
      this.holding = false;
      if (this.rec && this.rec.state === "recording") {
        if (!this.rec.leg) this.rec.leg = legs.release();      // T279: the release time (the max-length timer's too)
        try { this.rec.stop(); } catch (e) { /* stopped */ }
      }
    }
  }

  root.LVSpeech = { MAX_MS, MIN_MS, PREVIEW_MS, KEEP_MIC_MS, NO_ANSWER_MS, NO_ANSWER_TEXT, SPOKEN, REPEAT_MS, REPEAT_STEPS_MS, QUIET_RESET_MS,
    MAX_PER_MIN, MUTE_MS, alertText, alertKey, confirmText, newQueue, offer, finish, speechFrame, startPreview, KINDS, sweepOf, transcriptPlan,
    makeLegs, legs, makeTalk, talk, sentLine, Announcer, Speaker, PushToTalk, CLOSE_STOPPING, CLOSE_SIGNED_OUT, STOPPED_TEXT, SIGNED_OUT_TEXT, UNREACHABLE_TEXT, FIRST_RETRY_MS,
    RETRY_FAST_MS, RETRY_SLOW_MS, FAST_FOR_MS, GIVE_UP_MS, offlineText, LinkGuard, SIGNIN_AGAIN_MS, signInOnce };
})(globalThis);
"""
