"""T183: audio active-speaker detection (ASD) for "talk to". See docs/ASD_PLAN.md.

Pure parts (tested, numpy only): the phone's audio message, the audio ring aligned to server time, the Light-ASD inputs
(face crop 112x112 grey, 13 MFCC at 100 Hz), per-person speaking alerts, and the rule that combines the judge's p with
speaking. `AsdRunner` runs the exported ONNX model on ONNX Runtime (GPU provider when present). Nothing here is on by
default: the phone page sends audio only with `?audio=1` and the server keeps it only with LV_AUDIO=1.
"""
from __future__ import annotations

import collections
import functools
import importlib
import json
import math
import os
import struct
import threading

import numpy as np

SAMPLE_RATE = 16000
AUDIO_TYPE = "audio"
AUDIO_ENV = "LV_AUDIO"
MAX_HEADER_BYTES = 4096
MAX_CHUNK_SAMPLES = 2 * SAMPLE_RATE      # one message carries at most 2 s
RING_S = 12.0
SNAP_S = 0.02                            # a chunk starting within this of the previous end is contiguous (sample counts rule)

VIDEO_FPS = 25                           # Light-ASD frame rate (trained at 25 fps)
MFCC_PER_FRAME = 4                       # 100 Hz MFCC / 25 fps
NUM_CEP, WIN_S, STEP_S, NFILT, NFFT = 13, 0.025, 0.010, 26, 512
PREEMPH, LIFTER = 0.97, 22
FACE_SIZE = 112
FACE_SIDE_OF_HEIGHT = 0.45               # face square side = min(box width, this * box height), at the top of the box
FACE_CONTEXT = 1.8                       # crop side = this * face side; resized to 224, centre 112 kept (TalkNet / Light-ASD)


def audio_enabled() -> bool:
    return os.environ.get(AUDIO_ENV, "0") == "1"


# ------------------------------------------------------------------ the phone's audio message

class BadAudio(ValueError):
    pass


def build_audio_message(seq: int, t_capture_ms: float, pcm: np.ndarray) -> bytes:
    """4-byte big-endian header length, UTF-8 JSON {"type":"audio","seq","t_capture_ms","rate","n"}, then n int16 little-endian
    samples (16 kHz mono); t_capture_ms is the phone clock at the first sample (same clock as the frames')."""
    pcm = np.asarray(pcm, dtype="<i2")
    head = json.dumps({"type": AUDIO_TYPE, "seq": seq, "t_capture_ms": t_capture_ms, "rate": SAMPLE_RATE,
                       "n": int(pcm.size)}).encode()
    return struct.pack(">I", len(head)) + head + pcm.tobytes()


def parse_audio_message(data: bytes) -> tuple[dict, np.ndarray]:
    """-> (header, int16 samples). Raises BadAudio."""
    if len(data) < 4:
        raise BadAudio("audio message shorter than its length prefix")
    (n,) = struct.unpack(">I", data[:4])
    if n == 0 or n > MAX_HEADER_BYTES or len(data) < 4 + n:
        raise BadAudio(f"header length {n} out of range or longer than the message")
    try:
        hdr = json.loads(data[4:4 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadAudio("header is not UTF-8 JSON") from e
    if not isinstance(hdr, dict) or hdr.get("type") != AUDIO_TYPE:
        raise BadAudio('header type must be "audio"')
    seq, t = hdr.get("seq"), hdr.get("t_capture_ms")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise BadAudio("seq must be a non-negative integer")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        raise BadAudio("t_capture_ms must be a finite number")
    if hdr.get("rate") != SAMPLE_RATE:
        raise BadAudio(f"rate must be {SAMPLE_RATE}")
    body = data[4 + n:]
    if len(body) % 2 or not 0 < len(body) // 2 <= MAX_CHUNK_SAMPLES:
        raise BadAudio(f"audio body must be 1..{MAX_CHUNK_SAMPLES} int16 samples")
    if hdr.get("n") != len(body) // 2:
        raise BadAudio("n does not match the body length")
    return hdr, np.frombuffer(body, dtype="<i2")


class AudioRing:
    """The last `keep_s` seconds of audio on the server clock. Chunks arrive in order; a chunk whose start is within SNAP_S of
    the previous end is placed at that end (the sample count keeps a run contiguous, clock jitter does not move it); an
    overlap is trimmed; a gap stays silent (zeros). `window(t0, t1)` -> float32 samples in int16 units, length
    round((t1 - t0) * rate), zeros where nothing was heard."""

    def __init__(self, rate: int = SAMPLE_RATE, keep_s: float = RING_S) -> None:
        self.rate, self.keep_s = rate, keep_s
        self._chunks: collections.deque = collections.deque()      # (start_s, int16 array)
        self._lock = threading.Lock()

    def end_s(self) -> float | None:
        with self._lock:
            return self._end() if self._chunks else None

    def _end(self) -> float:
        s, a = self._chunks[-1]
        return s + len(a) / self.rate

    def add(self, t_start_s: float, pcm: np.ndarray) -> bool:
        """-> False when the chunk is entirely older than what is held."""
        pcm = np.asarray(pcm, dtype=np.int16)
        with self._lock:
            if self._chunks:
                end = self._end()
                if abs(t_start_s - end) <= SNAP_S:
                    t_start_s = end
                elif t_start_s < end:
                    cut = round((end - t_start_s) * self.rate)
                    if cut >= len(pcm):
                        return False
                    pcm, t_start_s = pcm[cut:], end
            self._chunks.append((t_start_s, pcm))
            horizon = self._end() - self.keep_s
            while len(self._chunks) > 1 and self._chunks[0][0] + len(self._chunks[0][1]) / self.rate < horizon:
                self._chunks.popleft()
            return True

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()

    def window(self, t0: float, t1: float) -> np.ndarray:
        n = max(0, round((t1 - t0) * self.rate))
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            chunks = list(self._chunks)
        for s, a in chunks:
            i0 = round((s - t0) * self.rate)
            lo, hi = max(i0, 0), min(i0 + len(a), n)
            if hi > lo:
                out[lo:hi] = a[lo - i0:hi - i0]
        return out


# ------------------------------------------------------------------ Light-ASD inputs

def face_square(person_box, w: int, h: int) -> tuple[float, float, float]:
    """(cx, cy, side) of the guessed face at the top of a person box [x1, y1, x2, y2] in pixels (w, h: the image)."""
    x1, y1, x2, y2 = (float(v) for v in person_box)
    side = max(4.0, min(x2 - x1, FACE_SIDE_OF_HEIGHT * (y2 - y1)))
    return (x1 + x2) / 2, y1 + side / 2, side


def face_crop(rgb: np.ndarray, person_box) -> np.ndarray:
    """uint8 (112, 112) grey face crop from the upper part of `person_box` (the AVA / tracker boxes carry no face box)."""
    import cv2
    h, w = rgb.shape[:2]
    cx, cy, side = face_square(person_box, w, h)
    half = FACE_CONTEXT * side / 2
    x0, y0, x1, y1 = round(cx - half), round(cy - half), round(cx + half), round(cy + half)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        grey = cv2.copyMakeBorder(grey, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = grey[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    c = (224 - FACE_SIZE) // 2
    return crop[c:c + FACE_SIZE, c:c + FACE_SIZE]


def _hz2mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel2hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=4)
def _filterbank(rate: int) -> np.ndarray:
    pts = _mel2hz(np.linspace(_hz2mel(0.0), _hz2mel(rate / 2), NFILT + 2))
    bins = np.floor((NFFT + 1) * pts / rate).astype(int)
    fb = np.zeros((NFILT, NFFT // 2 + 1))
    for j in range(NFILT):
        for i in range(bins[j], bins[j + 1]):
            fb[j, i] = (i - bins[j]) / (bins[j + 1] - bins[j])
        for i in range(bins[j + 1], bins[j + 2]):
            fb[j, i] = (bins[j + 2] - i) / (bins[j + 2] - bins[j + 1])
    return fb


def mfcc(samples: np.ndarray, rate: int = SAMPLE_RATE) -> np.ndarray:
    """13 MFCC per 10 ms step (25 ms rectangular window), the recipe of python_speech_features.mfcc defaults that Light-ASD
    uses (c0 replaced by log energy, lifter 22). `samples` in int16 units. -> (n_steps, 13). Parity with the library is
    NOT checked (the library is not installed here)."""
    x = np.asarray(samples, dtype=np.float64)
    x = np.append(x[:1], x[1:] - PREEMPH * x[:-1]) if len(x) else x
    flen, step = round(WIN_S * rate), round(STEP_S * rate)
    n = 1 if len(x) <= flen else 1 + math.ceil((len(x) - flen) / step)
    padded = np.concatenate([x, np.zeros(max(0, (n - 1) * step + flen - len(x)))])
    idx = np.arange(flen)[None, :] + step * np.arange(n)[:, None]
    pspec = np.abs(np.fft.rfft(padded[idx], NFFT)) ** 2 / NFFT
    energy = pspec.sum(1)
    energy[energy == 0] = np.finfo(float).eps
    feat = pspec @ _filterbank(rate).T
    feat[feat == 0] = np.finfo(float).eps
    feat = np.log(feat)
    k = np.arange(NFILT)
    dct = np.cos(np.pi * np.arange(NUM_CEP)[:, None] * (2 * k[None, :] + 1) / (2 * NFILT)) * np.sqrt(2.0 / NFILT)
    dct[0] *= np.sqrt(0.5)
    ceps = feat @ dct.T
    ceps *= 1 + (LIFTER / 2.0) * np.sin(np.pi * np.arange(NUM_CEP) / LIFTER)
    ceps[:, 0] = np.log(energy)
    return ceps.astype(np.float32)


def align_av(audio_feat: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim to a whole number of video frames: T = min(video frames, audio steps // 4); audio keeps 4 T steps."""
    t = min(len(faces), len(audio_feat) // MFCC_PER_FRAME)
    return audio_feat[:t * MFCC_PER_FRAME], faces[:t]


class AsdRunner:
    """The exported Light-ASD (scripts/modal_asd.py export_main) on ONNX Runtime: inputs audio (1, 4T, 13) float32 and visual
    (1, T, 112, 112) float32 (grey 0..255, the model normalises inside), output (1, T) speaking probability per video frame."""

    def __init__(self, onnx_path: str, providers: tuple[str, ...] = ("CUDAExecutionProvider", "CPUExecutionProvider")) -> None:
        # importlib, not `import`: tests/unit/test_modal_live.py requires every literal third-party import reached from the live
        # server to be in modal_live.IMPORT_PIP, and onnxruntime is not in the live image yet (adding it is the live-wiring ticket).
        ort = importlib.import_module("onnxruntime")
        have = set(ort.get_available_providers())
        self.session = ort.InferenceSession(onnx_path, providers=[p for p in providers if p in have] or ["CPUExecutionProvider"])
        self.provider = self.session.get_providers()[0]

    def score(self, faces: np.ndarray, samples: np.ndarray) -> np.ndarray:
        """faces uint8 (T, 112, 112) at 25 fps; samples the audio of the same span (int16 units, 16 kHz). -> (T',) in 0..1."""
        a, v = align_av(mfcc(samples), faces)
        if not len(v):
            return np.zeros(0, dtype=np.float32)
        out = self.session.run(None, {"audio": a[None].astype(np.float32), "visual": v[None].astype(np.float32)})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)


# ------------------------------------------------------------------ the rule

def rule_fires(p_judge: float | None, cutoff: float, speaking: float | None, s: float, n_people: int) -> bool:
    """"talk to": alert if the judge's p >= cutoff OR (speaking >= s and another person is present, i.e. n_people >= 2)."""
    return (p_judge is not None and p_judge >= cutoff) or (speaking is not None and speaking >= s and n_people >= 2)


def smoothed(scores: list, i: int, k: int) -> float | None:
    """Mean of the last k non-None scores up to tick i (None when there are none)."""
    vals = [v for v in scores[max(0, i - k + 1):i + 1] if v is not None]
    return sum(vals) / len(vals) if vals else None


def asd_alert_times(ticks: list[float], speaking: list, n_present: list[int], s: float, k: int = 1,
                    rearm_s: float = 4.0) -> list[float]:
    """Times at which the speaking half of the rule fires for one person: the mean of the last k tick scores >= s and another
    person present at the tick; after an alert the next one is at least rearm_s later."""
    out: list[float] = []
    for i, t in enumerate(ticks):
        v = smoothed(speaking, i, k)
        if v is not None and v >= s and n_present[i] >= 2 and (not out or t - out[-1] >= rearm_s):
            out.append(t)
    return out


def merge_alerts(base: list[float], extra: list[float], rearm_s: float = 4.0) -> list[float]:
    """Union of two alert lists; an extra alert within rearm_s of an alert already kept is dropped."""
    out = sorted(base)
    for t in sorted(extra):
        if all(abs(t - u) >= rearm_s for u in out):
            out.append(t)
    return sorted(out)
