"""T229: passive face memory for re-identification. Faces are taken from the live feed at any angle (no posing), remembered as
embeddings only (never images), encrypted at rest, kept for a retention the owner sets, and added to OSNet's body signal, never in its place.

    FaceDetector   YuNet on CPU ONNX Runtime: `detect(bgr)` -> [Face] (box, score, 5 landmarks)
    FaceEmbedder   a 512-d ArcFace-class ONNX model: `embed(bgr, kps)` -> L2-normalised vector
    quality / pose_bin / FaceSample / FaceGallery   the best K embeddings of a person, spread over pose bins
    FaceStore      Fernet-encrypted file (key from LV_FACE_KEY, never in code); retention and the purge
    FaceMemory     galleries + the worker thread (the live loop only submits crops); `rank_track` compares a track with the galleries
    combine        the rule that turns a body verdict and a face verdict into a label, a new person, or an abstention

Constants: configs/face.yaml (read here only). The licence of each model: docs/FACE_MEMORY_T229.md.
"""
from __future__ import annotations

import base64
import datetime
import json
import math
import os
import pathlib
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "configs" / "face.yaml"
EMBED_DIM = 512
BINS = ("frontal", "left34", "right34", "profile")
# ArcFace 112x112 landmark template (image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner)
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
                    dtype=np.float32)
RETENTION_MODES = ("hours", "days", "week", "always")
KEY_ENV = "LV_FACE_KEY"
DEFAULT_ON = True       # on for the demo by the project owner's choice (23 Nov), measured on the cloud run; LV_FACE=0 turns it off

_SCHEMA = {
    "models_dir": str,
    "detector": {"model": str, "size": int, "score": float, "nms": float, "top_frac": float},
    "embedder": {"model": str, "preprocess": str},
    "threads": int,
    "capture": {"max_per_s": float, "stable_s": float, "min_det": float, "min_face_px": float, "min_quality": float, "queue": int},
    "gallery": {"quota": dict, "duplicate_cos": float},
    "pose": {"frontal_max": float, "three_quarter_max": float},
    "match": {"min_faces": int, "tau": float, "margin": float, "reject": float, "store_floor": dict, "recent": int, "wait_s": float},
    "retention": {"default": str, "purge_every_s": float},
    "save_every_s": float,
    "log": {"summary_every_s": float},
}


def _check(data, schema, path="") -> None:
    if not isinstance(data, dict):
        raise TypeError(f"face config: {path or 'root'} must be a mapping")
    for k, v in data.items():
        if k not in schema:
            raise ValueError(f"face config: unknown key {path}{k}")
        if isinstance(schema[k], dict):
            _check(v, schema[k], f"{path}{k}.")
        elif not isinstance(v, int | float | str | dict) or (schema[k] is float and isinstance(v, bool)):
            raise ValueError(f"face config: bad value for {path}{k}")
    for k in schema:
        if k not in data:
            raise ValueError(f"face config: missing key {path}{k}")


def load_cfg(path=None) -> dict:
    """configs/face.yaml; an unknown or missing key is an error."""
    data = yaml.safe_load(pathlib.Path(path or CFG_PATH).read_text())
    _check(data, _SCHEMA)
    q = data["gallery"]["quota"]
    if set(q) != set(BINS) or any(not isinstance(v, int) or v < 0 for v in q.values()):
        raise ValueError(f"face config: gallery.quota needs the bins {', '.join(BINS)} with counts >= 0")
    m = data["match"]
    if not m["store_floor"] or any(not isinstance(v, float) or v < m["reject"] for v in m["store_floor"].values()):
        raise ValueError("face config: match.store_floor needs embedder file -> score, each a float >= match.reject")
    if m["recent"] < 1:
        raise ValueError("face config: match.recent must be >= 1")
    parse_retention(data["retention"]["default"])
    return data


_UNLISTED_WARNED: set[str] = set()                 # embedder files already warned about (one warning each per process)


def store_floor(cfg: dict, embedder_name: str | None = None) -> float:
    """T333 (F03 C6d): the score a labelled track's face needs against the label's gallery to be stored there. Per embedder file
    (`embedder_name`, default the config's embedder; LV_FACE_EMBEDDER in `build`); an embedder not in the table takes its highest value
    (one warning naming it). Read from `cfg["match"]` at each call, so it follows the matcher configuration: never below `reject`, and
    off (equal to `reject`) when `reject` <= -1.0, the lowest cosine score, where nothing is rejected (send-back 1)."""
    m = cfg["match"]
    reject = float(m["reject"])
    if reject <= -1.0:
        return reject
    table = m["store_floor"]
    name = embedder_name or cfg["embedder"]["model"]
    if name not in table:
        floor = max(table.values())
        if name not in _UNLISTED_WARNED:
            _UNLISTED_WARNED.add(name)
            print(f"[lv-live] face memory: warning: embedder {name} has no match.store_floor entry; using the highest listed floor {floor}",
                  flush=True)
        return float(max(floor, reject))
    return float(max(table[name], reject))


# ---------------------------------------------------------------------------------------------- retention
def parse_retention(v) -> float | None:
    """'6h', '1d', 'week', 'always' (also {'mode': 'hours', 'value': 6}) -> seconds, None for always. hours 1-24, days 1-6."""
    if isinstance(v, dict):
        mode, value = v.get("mode"), v.get("value")
    else:
        s = str(v).strip().lower()
        if s in ("week", "always"):
            mode, value = s, None
        elif s[-1:] in ("h", "d") and s[:-1].isdigit():
            mode, value = ("hours" if s[-1] == "h" else "days"), int(s[:-1])
        else:
            raise ValueError(f"retention {v!r}: use 1h..24h, 1d..6d, week or always")
    if mode == "always":
        return None
    if mode == "week":
        return 7 * 86400.0
    if mode == "hours" and isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 24:
        return value * 3600.0
    if mode == "days" and isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 6:
        return value * 86400.0
    raise ValueError(f"retention {v!r}: hours 1-24, days 1-6, week or always")


def retention_text(v) -> str:
    """The canonical text of a retention ('6h', '1d', 'week', 'always'); a bad value is an error."""
    parse_retention(v)
    if isinstance(v, dict):
        m, val = v["mode"], v.get("value")
        return {"hours": f"{val}h", "days": f"{val}d"}.get(m, m)
    return str(v).strip().lower()


# ---------------------------------------------------------------------------------------------- detector
@dataclass
class Face:
    box: tuple          # x1, y1, x2, y2 in the image given to detect()
    score: float
    kps: np.ndarray     # (5, 2): image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner


def _session(path, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


class FaceDetector:
    """YuNet (OpenCV Zoo, MIT) on ONNX Runtime CPU. The input is letterboxed into the network's fixed square."""

    def __init__(self, path, size: int = 640, score: float = 0.7, nms: float = 0.3, threads: int = 4) -> None:
        self.sess = _session(path, threads)
        self.size, self.score, self.nms = int(size), float(score), float(nms)
        self.input = self.sess.get_inputs()[0].name
        self.names = [o.name for o in self.sess.get_outputs()]

    def detect(self, bgr: np.ndarray) -> list[Face]:
        import cv2

        h, w = bgr.shape[:2]
        if h < 8 or w < 8:
            return []
        s = self.size
        scale = min(s / w, s / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.zeros((s, s, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = dict(zip(self.names, self.sess.run(None, {self.input: x}), strict=True))
        boxes, scores, kpss = [], [], []
        for stride in (8, 16, 32):
            cls, obj = out[f"cls_{stride}"][0, :, 0], out[f"obj_{stride}"][0, :, 0]
            bbox, kps = out[f"bbox_{stride}"][0], out[f"kps_{stride}"][0]
            sc = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
            keep = np.nonzero(sc >= self.score)[0]
            if keep.size == 0:
                continue
            cols = s // stride
            r, c = keep // cols, keep % cols
            cx, cy = (c + bbox[keep, 0]) * stride, (r + bbox[keep, 1]) * stride
            bw, bh = np.exp(bbox[keep, 2]) * stride, np.exp(bbox[keep, 3]) * stride
            for j, k in enumerate(keep):
                boxes.append([cx[j] - bw[j] / 2, cy[j] - bh[j] / 2, bw[j], bh[j]])
                scores.append(float(sc[k]))
                pts = kps[k].reshape(5, 2)
                kpss.append(np.stack([(pts[:, 0] + c[j]) * stride, (pts[:, 1] + r[j]) * stride], axis=1))
        if not boxes:
            return []
        idx = cv2.dnn.NMSBoxes(boxes, scores, self.score, self.nms)
        faces = []
        for i in np.array(idx).reshape(-1):
            x0, y0, bw, bh = boxes[i]
            box = (x0 / scale, y0 / scale, (x0 + bw) / scale, (y0 + bh) / scale)
            faces.append(Face(box, scores[i], (kpss[i] / scale).astype(np.float32)))
        faces.sort(key=lambda f: -f.score)
        return faces


# ---------------------------------------------------------------------------------------------- embedder
def align(bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    """Similarity-transform the 5 landmarks onto the ArcFace template; a size x size BGR crop."""
    import cv2

    m, _ = cv2.estimateAffinePartial2D(np.asarray(kps, dtype=np.float32), TEMPLATE * (size / 112.0), method=cv2.LMEDS)
    if m is None:
        raise ValueError("face alignment failed")
    return cv2.warpAffine(bgr, m, (size, size), borderValue=0.0)


class FaceEmbedder:
    """A 112x112 face-recognition ONNX model (AuraFace glintr100, SFace, buffalo_l w600k_r50) on CPU ONNX Runtime."""

    def __init__(self, path, preprocess: str = "arcface", threads: int = 4) -> None:
        if preprocess not in ("arcface", "sface"):
            raise ValueError(f"preprocess {preprocess!r}: arcface or sface")
        self.sess = _session(path, threads)
        self.preprocess = preprocess
        self.input = self.sess.get_inputs()[0].name

    def prep(self, aligned: list[np.ndarray]) -> np.ndarray:
        x = np.stack(aligned).astype(np.float32)               # N,112,112,3 BGR
        if self.preprocess == "arcface":
            x = (x[..., ::-1] - 127.5) / 127.5
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    def embed_aligned(self, aligned: list[np.ndarray]) -> np.ndarray:
        if not aligned:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        x = self.prep(aligned)
        if isinstance(self.sess.get_inputs()[0].shape[0], int):      # a model exported with batch 1: one call per face
            e = np.concatenate([np.asarray(self.sess.run(None, {self.input: x[i:i + 1]})[0], dtype=np.float32) for i in range(len(x))])
        else:
            e = np.asarray(self.sess.run(None, {self.input: x})[0], dtype=np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)

    def embed(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        return self.embed_aligned([align(bgr, kps)])[0]


# ---------------------------------------------------------------------------------------------- quality and pose
def yaw_ratio(kps: np.ndarray) -> float:
    """Nose offset from the eyes' midpoint over the eye distance: 0 frontal, about +-0.5 three-quarter, beyond that profile.
    Positive: the nose is to the image's right."""
    le, re, nose = kps[0], kps[1], kps[2]
    d = float(np.linalg.norm(re - le))
    if d < 1e-6:
        return 0.0
    return float((nose[0] - (le[0] + re[0]) / 2.0) / d)


def pose_bin(kps: np.ndarray, frontal_max: float = 0.18, three_quarter_max: float = 0.5) -> str:
    y = yaw_ratio(kps)
    if abs(y) <= frontal_max:
        return "frontal"
    if abs(y) <= three_quarter_max:
        return "right34" if y > 0 else "left34"
    return "profile"


def blur_score(aligned_bgr: np.ndarray) -> float:
    """Variance of the Laplacian of the aligned face, 0..1 (about 150 and more is sharp)."""
    import cv2

    g = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(min(1.0, cv2.Laplacian(g, cv2.CV_64F).var() / 150.0))


def quality(face: Face, aligned_bgr: np.ndarray) -> float:
    """0..1 from the box width (80 px and more is full), the blur of the aligned crop, the detector score and the head turn."""
    w = max(0.0, face.box[2] - face.box[0])
    size_q = min(1.0, w / 80.0)
    turn = 1.0 - 0.4 * min(1.0, abs(yaw_ratio(face.kps)))
    return float((max(size_q, 1e-3) * max(blur_score(aligned_bgr), 1e-3) * max(face.score, 1e-3)) ** (1 / 3) * turn)


@dataclass
class FaceSample:
    emb: np.ndarray
    quality: float
    bin: str
    t: float                    # tracker time
    wall: float                 # wall-clock time (retention)


class FaceGallery:
    """The best K embeddings of one person, per pose bin (`quota`). A full bin replaces its worst sample when the new one is better;
    a near duplicate (cosine > duplicate_cos) replaces its twin only when its quality is higher, so the set stays spread."""

    def __init__(self, quota: dict, duplicate_cos: float = 0.97) -> None:
        self.quota, self.duplicate_cos = dict(quota), float(duplicate_cos)
        self.items: dict[str, list[FaceSample]] = {b: [] for b in BINS}

    def __len__(self) -> int:
        return sum(len(v) for v in self.items.values())

    def add(self, s: FaceSample) -> bool:
        lst = self.items[s.bin]
        cap = int(self.quota.get(s.bin, 0))
        if cap <= 0:
            return False
        for i, o in enumerate(lst):
            if float(o.emb @ s.emb) > self.duplicate_cos:
                if s.quality > o.quality:
                    lst[i] = s
                    return True
                return False
        if len(lst) < cap:
            lst.append(s)
            return True
        worst = min(range(len(lst)), key=lambda i: lst[i].quality)
        if s.quality > lst[worst].quality:
            lst[worst] = s
            return True
        return False

    def matrix(self) -> np.ndarray:
        e = [s.emb for v in self.items.values() for s in v]
        return np.stack(e) if e else np.zeros((0, EMBED_DIM), dtype=np.float32)

    def counts(self) -> dict:
        return {b: len(v) for b, v in self.items.items()}


def face_score(query: np.ndarray, gallery: np.ndarray) -> float:
    """Median over the query faces of their best cosine to the gallery (the same shape as the OSNet vote). -1 when either is empty."""
    q = np.atleast_2d(np.asarray(query, dtype=np.float32))
    if q.size == 0 or gallery.shape[0] == 0:
        return -1.0
    return float(np.median((q @ gallery.T).max(axis=1)))


# ---------------------------------------------------------------------------------------------- the combining rule
def face_verdict(ranked: list, tau: float, margin: float) -> tuple:
    """ranked [(person, score)] best first -> (person or None, score). A match needs tau and the margin over the second."""
    if not ranked:
        return None, -1.0
    best = ranked[0][1]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    if best >= tau and best - second >= margin:
        return ranked[0][0], best
    return None, best


def combine(body: str | None, face: str | None, body_vetoed: bool = False) -> tuple[str, str | None]:
    """The rule that prefers abstaining over a wrong match. `body` and `face` are the persons (people ids) the two signals accept, or None.
    `body_vetoed`: the faces see the body's pick clearly and say it is somebody else.
        both accept the same person                  -> ("match", that person)
        both accept, but different people            -> ("abstain", None)   a new person, not a guess
        face only (clothes changed, or a long time)  -> ("match", face)     the face bar is the strict one
        body only, faces do not object               -> ("match", body)     as before T229
        body only, faces veto it                     -> ("abstain", None)
        neither                                      -> ("wait", None)      more evidence, or a new person at the time limit
    """
    if body is not None and face is not None:
        return ("match", body) if body == face else ("abstain", None)
    if face is not None:
        return "match", face
    if body is not None:
        return ("abstain", None) if body_vetoed else ("match", body)
    return "wait", None


# ---------------------------------------------------------------------------------------------- encrypted store
def cipher_from_env(env=None):
    """A Fernet from LV_FACE_KEY, or None when there is no key or no `cryptography`. The key is never generated or written here."""
    key = (env if env is not None else os.environ).get(KEY_ENV, "").strip()
    if not key:
        return None
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        return None
    return Fernet(key.encode())


class FaceStore:
    """The face galleries on disk: one file, `json` then Fernet. Only embeddings, qualities, bins and dates; never an image. Atomic write.
    `cipher` has encrypt(bytes) and decrypt(bytes). Without one nothing is written (the memory then lives for the session only)."""

    def __init__(self, path, cipher) -> None:
        self.path = pathlib.Path(path)
        self.cipher = cipher

    @property
    def enabled(self) -> bool:
        return self.cipher is not None

    def save(self, people: dict) -> bool:
        if self.cipher is None:
            return False
        raw = json.dumps({"version": 1, "people": people}, separators=(",", ":")).encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_bytes(self.cipher.encrypt(raw))
        os.replace(tmp, self.path)
        return True

    def load(self) -> dict:
        if self.cipher is None or not self.path.exists():
            return {}
        try:
            data = json.loads(self.cipher.decrypt(self.path.read_bytes()))
        except Exception as e:  # noqa: BLE001 - a wrong key or a damaged file must not stop the server
            # T242 (C-17): the file is set aside before anything can be saved over it (a wrong key must not end in an overwrite)
            bad = self.path.with_suffix(self.path.suffix + ".bad")
            try:
                os.replace(self.path, bad)
                kept = f"kept as {bad.name}"
            except OSError as e2:
                kept = f"could not keep it ({type(e2).__name__}); not saving"
                self.cipher = None
            print(f"[lv-live] face memory: cannot read {self.path.name} ({type(e).__name__}); {kept}; starting empty", flush=True)
            return {}
        return data.get("people", {}) if data.get("version") == 1 else {}

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)


def _enc(e: np.ndarray) -> str:
    return base64.b64encode(np.asarray(e, dtype=np.float16).tobytes()).decode()


def _dec(s: str) -> np.ndarray:
    e = np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)
    return e / max(float(np.linalg.norm(e)), 1e-9)


# ---------------------------------------------------------------------------------------------- the memory
ALIAS_RE = re.compile(r"^[^\W\d_][\w '.-]{0,31}$")       # letters first, then letters, digits, spaces, ' . -
LABEL_LIKE = re.compile(r"^p\s*\d+$", re.IGNORECASE)      # L14: "P2" is a session label, never a name (it would shadow the label)
CONSENT_BY = ("the person", "guardian")                  # UI redesign section 10: who agreed to a name
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_consent(raw) -> dict:
    """The consent record of a name: {"by": "the person" | "guardian", "date": "YYYY-MM-DD"}. Raises ValueError otherwise."""
    if not isinstance(raw, dict) or raw.get("by") not in CONSENT_BY or not isinstance(raw.get("date"), str):
        raise ValueError('consent must be {"by": "the person" or "guardian", "date": "YYYY-MM-DD"}')
    try:
        datetime.date.fromisoformat(raw["date"])
    except ValueError:
        raise ValueError("consent date must be YYYY-MM-DD") from None
    if not _DATE_RE.match(raw["date"]):
        raise ValueError("consent date must be YYYY-MM-DD")
    return {"by": raw["by"], "date": raw["date"]}
MAX_SESSIONS_PER_PERSON = 200      # the sessions kept per person (oldest dropped): "forget <name>" reaches only these sessions

@dataclass
class Person:
    pid: str
    gallery: FaceGallery
    label: str | None = None        # the P-number this person had last (and has now, while the label is live)
    first_seen: float = 0.0         # wall clock
    last_seen: float = 0.0
    seen_samples: int = 0           # faces stored over time (the gallery keeps the best K)
    live: bool = False              # a label of this session is bound to this person
    alias: str | None = None        # an opt-in name given by the operator ("Mom"); None = anonymous
    sessions: dict = field(default_factory=dict)      # session id -> the P-label this person had in it (for named questions)
    consent: dict | None = None     # who agreed to the name and when ({"by", "date"}, check_consent); kept with the name


@dataclass
class _Track:
    samples: list = field(default_factory=list)      # FaceSample not yet in a gallery (the track has no person yet)
    label: str | None = None
    last_submit: float = -math.inf
    recent: deque = field(default_factory=deque)     # T333 (F03 C4): the newest faces, kept also once labelled (score_vs)
    epoch: int = 0                                   # T333 (F03 C6e): queued crops carry it; unbind / forget_track change it


class FaceMemory:
    """Galleries of face embeddings by person id (`pid`), a worker thread that turns crops into samples, retention, persistence.
    The live loop only calls `due` / `submit` (never blocks) and `rank_track`; detection and embedding run on the worker."""

    def __init__(self, detector, embedder, store: FaceStore | None = None, cfg: dict | None = None, clock: Callable[[], float] = time.time,
                 retention=None, on_saved: Callable[[], None] | None = None, settings_path=None, embedder_name: str | None = None) -> None:
        self.cfg = cfg or load_cfg()
        self.embedder_name = embedder_name             # T333 (F03 C6d): the storage floor follows the embedder (`store_floor`)
        self._epochs = 0                               # T333 (F03 C6e): the last track epoch handed out (never reused)
        self.detector, self.embedder, self.store, self.clock, self.on_saved = detector, embedder, store, clock, on_saved
        self.settings_path = pathlib.Path(settings_path) if settings_path else None
        self.people: dict[str, Person] = {}
        self.session_id = ""                           # the running session (the live server sets it); labels are recorded per session
        self.tracks: dict[int, _Track] = {}
        self.blocked: set[str] = set()                 # labels the owner asked to forget while they are still in view: no capture
        self._lock = threading.RLock()
        self._q: queue.Queue = queue.Queue(maxsize=int(self.cfg["capture"]["queue"]))
        self.stop_flag = threading.Event()
        self.dirty = False
        self.error: str | None = None
        self.n_dropped = self.n_faces = self.n_crops = 0
        self.n_seen = 0                                # T230: faces found in a crop that passed the detector floors (before the quality gate)
        self.n_match = self.n_new = self.n_unsure = 0  # T230: re-entry decisions by outcome
        self.n_rejected_samples = 0                    # T242 (C-3): faces not stored because they did not match the track's person
        self.n_stale = 0                               # T333 (F03 C6e): queued faces dropped: their track was unbound, forgotten or reset
        self._cpu: list[float] = []                    # CPU ms of the decisions (newest 500)
        self._win: dict = {"base": self._counters(), "cpu": []}      # the minute window: counters at its start, CPU ms inside it
        self.last_minute: dict | None = None
        self.ms: list[float] = []
        self._next = 1
        self.retention = retention_text(retention if retention is not None else self.cfg["retention"]["default"])
        saved = self._load_settings()
        if saved is not None and retention is None:
            self.retention = saved
        self._load()
        self.purge()
        self._threads = [threading.Thread(target=self._work, name="face-worker", daemon=True),
                         threading.Thread(target=self._housekeeping, name="face-housekeeping", daemon=True)]

    # ---- settings
    def _load_settings(self) -> str | None:
        if self.settings_path is None or not self.settings_path.exists():
            return None
        try:
            return retention_text(json.loads(self.settings_path.read_text())["retention"])
        except Exception:  # noqa: BLE001 - a damaged settings file falls back to the default
            return None

    def set_retention(self, value) -> str:
        """Apply a new retention (mode/value or text) at once: people older than it are purged now. Returns the canonical text."""
        text = retention_text(value)
        with self._lock:
            self.retention = text
        wrote = False
        if self.settings_path is not None:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"retention": text}))
            os.replace(tmp, self.settings_path)
            wrote = True
        purged = self.purge()
        if wrote and not purged:
            self._saved()
        return text

    # ---- people and labels
    def _new_pid(self) -> str:
        while True:
            pid = f"f{int(self.clock())}-{self._next}-{int.from_bytes(os.urandom(3), 'big'):06x}"
            self._next += 1
            if pid not in self.people:
                return pid

    @property
    def store_floor(self) -> float:
        """T333 (F03 C6d): the storage floor now, read from `self.cfg` (a config override, e.g. `match.reject` = -1.0, applies)."""
        return store_floor(self.cfg, self.embedder_name)

    def _track(self, track_id: int) -> _Track:
        """The track's state, created with a fresh epoch and the configured recent-faces length (call under the lock)."""
        tr = self.tracks.get(track_id)
        if tr is None:
            self._epochs += 1
            tr = self.tracks[track_id] = _Track(recent=deque(maxlen=int(self.cfg["match"]["recent"])), epoch=self._epochs)
        return tr

    def _bump(self, tr: _Track) -> None:
        """Crops queued for this track until now are stale (call under the lock)."""
        self._epochs += 1
        tr.epoch = self._epochs

    def _gallery(self) -> FaceGallery:
        g = self.cfg["gallery"]
        return FaceGallery(g["quota"], g["duplicate_cos"])

    def pid_of_label(self, label: str) -> str | None:
        with self._lock:
            return next((p.pid for p in self.people.values() if p.live and p.label == label), None)

    def _record_session(self, p: Person | None, label: str | None) -> None:
        """Record this session's label for `p` (call under `self._lock`)."""
        if p is not None and self.session_id and label and p.sessions.get(self.session_id) != label:
            p.sessions[self.session_id] = label
            while len(p.sessions) > MAX_SESSIONS_PER_PERSON:
                p.sessions.pop(next(iter(p.sessions)))
            self.dirty = True

    def _person_for_label(self, label: str) -> Person:
        pid = self.pid_of_label(label)
        if pid is not None:
            p = self.people[pid]
            self._record_session(p, label)
            return p
        now = self.clock()
        p = Person(self._new_pid(), self._gallery(), label=label, first_seen=now, last_seen=now, live=True)
        self.people[p.pid] = p
        self._record_session(p, label)
        return p

    def bind(self, track_id: int, label: str, pid: str | None = None) -> None:
        """The track now has this label (a new person, a returning one, or a person found again by their face `pid`). Faces of the track
        collected so far go to that person's gallery."""
        with self._lock:
            if label in self.blocked:
                tr = self._track(track_id)
                tr.samples.clear()
                tr.recent.clear()
                tr.label = label
                return
            tr = self._track(track_id)
            if pid is not None and pid in self.people:
                for o in self.people.values():                  # a label is one person's at a time
                    if o.live and o.label == label and o.pid != pid:
                        o.live = False
                p = self.people[pid]
                p.label, p.live = label, True
            else:
                p = self._person_for_label(label) if tr.samples else None     # a person exists once they have a face
            self._record_session(p, label)
            tr.label = label
            for s in tr.samples:
                self._store_sample(p, s)
            tr.samples.clear()                                  # tr.recent is kept: score_vs reads it on the labelled track (C4)

    def release(self, label: str) -> None:
        """The label is free again (nobody within the window holds it): its person stays stored, but is no longer live."""
        with self._lock:
            for p in self.people.values():
                if p.live and p.label == label:
                    p.live = False
            self.blocked.discard(label)

    def touch(self, label: str) -> None:
        """The person with this label is in view: their retention clock restarts (at most once a minute)."""
        with self._lock:
            pid = self.pid_of_label(label)
            if pid is not None:
                p = self.people[pid]
                now = self.clock()
                if now - p.last_seen >= 60.0:
                    p.last_seen, self.dirty = now, True

    def _store_sample(self, p: Person, s: FaceSample) -> None:
        if p.gallery.add(s):
            p.seen_samples += 1
            self.dirty = True
        p.last_seen = max(p.last_seen, s.wall)

    # ---- capture
    def due(self, track_id: int, t: float) -> bool:
        """True (and the time is taken) when this track may send another crop: at most `max_per_s` per person per second."""
        gap = 1.0 / float(self.cfg["capture"]["max_per_s"])
        with self._lock:
            tr = self._track(track_id)
            if t - tr.last_submit < gap:
                return False
            tr.last_submit = t
            return True

    def head_region(self, frame: np.ndarray, box) -> tuple[np.ndarray, tuple] | None:
        """The top `top_frac` of a person's box (BGR, clipped to the frame) and its (x, y) offset; None when too small."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (round(v) for v in box)
        y2 = y1 + round((y2 - y1) * float(self.cfg["detector"]["top_frac"]))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            return None
        return frame[y1:y2, x1:x2], (x1, y1)

    def submit(self, track_id: int, crop: np.ndarray, t: float) -> bool:
        """Queue a head-region crop (a copy) for the worker; False when the queue is full (dropped: the live loop never waits).
        T333 (F03 C6e): the item carries the track's epoch, so a crop queued before an unbind, forget_track or reset is dropped."""
        with self._lock:
            epoch = self._track(track_id).epoch
        try:
            self._q.put_nowait((track_id, np.array(crop, copy=True), t, epoch))
            return True
        except queue.Full:
            self.n_dropped += 1
            return False

    def make_sample(self, crop: np.ndarray, t: float) -> FaceSample | None:
        """Detect the biggest face in a head-region crop and embed it; None when there is none or it is not good enough."""
        c = self.cfg["capture"]
        t0 = time.perf_counter()
        faces = self.detector.detect(crop)
        self.n_crops += 1
        faces = [f for f in faces if f.score >= c["min_det"] and (f.box[2] - f.box[0]) >= c["min_face_px"]]
        if not faces:
            return None
        self.n_seen += 1
        f = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        aligned = align(crop, f.kps)
        q = quality(f, aligned)
        if q < c["min_quality"]:
            return None
        pw = self.cfg["pose"]
        s = FaceSample(self.embedder.embed_aligned([aligned])[0], q, pose_bin(f.kps, pw["frontal_max"], pw["three_quarter_max"]), t, self.clock())
        self.ms.append((time.perf_counter() - t0) * 1000)
        del self.ms[:-500]
        self.n_faces += 1
        return s

    def _stale(self, track_id: int, epoch: int | None) -> bool:
        """True (and counted) when a crop stamped with `epoch` no longer belongs to the track (call under the lock)."""
        if epoch is None:
            return False
        tr = self.tracks.get(track_id)
        if tr is None or tr.epoch != epoch:
            self.n_stale += 1
            return True
        return False

    def add_sample(self, track_id: int, s: FaceSample, epoch: int | None = None) -> None:
        """File a face under the track. `epoch` (from the queue item; None: no check) must still be the track's, else the face is dropped."""
        with self._lock:
            if self._stale(track_id, epoch):
                return
            tr = self._track(track_id)
            if tr.label is None:
                tr.recent.append(s)
                tr.samples.append(s)
                del tr.samples[:-8]
            elif tr.label not in self.blocked:
                tr.recent.append(s)                     # C4: also on a labelled track, so score_vs can answer (clothes-change check)
                p = self._person_for_label(tr.label)
                g = p.gallery.matrix()
                if g.shape[0] and face_score(s.emb[None, :], g) < self.store_floor:
                    self.n_rejected_samples += 1        # T242 (C-3) / T333 (C6d): below the calibrated floor: the gallery is kept clean
                    return
                self._store_sample(p, s)

    def process(self, item) -> FaceSample | None:
        """One queued crop (public for tests): detect, embed, file the sample under the track. An item is (track_id, crop, t, epoch);
        a 3-tuple (no epoch) is filed without the stale check. A stale item is dropped before detection (and None returned)."""
        track_id, crop, t = item[:3]
        epoch = item[3] if len(item) > 3 else None
        with self._lock:
            if self._stale(track_id, epoch):
                return None
        s = self.make_sample(crop, t)
        if s is not None:
            self.add_sample(track_id, s, epoch)
        return s

    def forget_track(self, track_id: int) -> None:
        """The track is gone (or the loop reset): its state goes, and crops still queued for it are stale (a later track with the same
        id gets a new epoch)."""
        with self._lock:
            tr = self.tracks.pop(track_id, None)
            if tr is not None:
                self._bump(tr)

    def unbind(self, track_id: int) -> None:
        """T242 (C-3): the track lost its label (a tracker id switch): its new faces wait until it is decided again."""
        with self._lock:
            tr = self.tracks.get(track_id)
            if tr is not None:
                tr.label = None
                tr.samples.clear()
                tr.recent.clear()
                self._bump(tr)                          # T333 (C6e): crops queued while the track had the label are dropped

    # ---- matching
    def n_samples(self, track_id: int) -> int:
        with self._lock:
            return len(self.tracks.get(track_id, _Track()).samples)

    def rank_track(self, track_id: int, exclude_labels=()) -> list:
        """[(pid, score)] best first: the track's pending faces against every stored person except those whose label is `exclude_labels`
        (in view now). [] until the track has `min_faces` good faces."""
        with self._lock:
            tr = self.tracks.get(track_id)
            if tr is None or len(tr.samples) < int(self.cfg["match"]["min_faces"]):
                return []
            q = np.stack([s.emb for s in tr.samples])
            out = []
            for p in self.people.values():
                if p.live and p.label in exclude_labels:
                    continue
                g = p.gallery.matrix()
                if g.shape[0]:
                    out.append((p.pid, face_score(q, g)))
        return sorted(out, key=lambda x: -x[1])

    def has_candidates(self, exclude_labels=()) -> bool:
        with self._lock:
            return any(len(p.gallery) and not (p.live and p.label in exclude_labels) for p in self.people.values())

    def score_vs(self, track_id: int, label: str) -> float | None:
        """The track's recent faces (labelled or not, T333 C4) against the person who has this label now; None when the track has fewer
        than `min_faces` recent faces or the label has no gallery."""
        with self._lock:
            tr = self.tracks.get(track_id)
            pid = self.pid_of_label(label)
            if tr is None or pid is None or len(tr.recent) < int(self.cfg["match"]["min_faces"]) or not len(self.people[pid].gallery):
                return None
            return face_score(np.stack([s.emb for s in tr.recent]), self.people[pid].gallery.matrix())

    def rank_recent(self, track_id: int, exclude_labels=()) -> list:
        """5 Dec 2026: [(pid, score)] best first of a LABELLED track's recent faces against every stored person except the live ones whose
        label is in `exclude_labels` (in view now, the track's own label included). [] below `min_faces` recent faces."""
        with self._lock:
            tr = self.tracks.get(track_id)
            if tr is None or len(tr.recent) < int(self.cfg["match"]["min_faces"]):
                return []
            q = np.stack([s.emb for s in tr.recent])
            out = [(p.pid, face_score(q, p.gallery.matrix())) for p in self.people.values()
                   if len(p.gallery) and not (p.live and p.label in exclude_labels)]
        return sorted(out, key=lambda x: -x[1])

    def absorb(self, label: str, pid: str, was: str | None = None) -> bool:
        """5 Dec 2026: the person found again by their face late (`pid`) takes over `label`: the person made for the label a moment ago
        (the same face, captured after the label was given; `was`: that label, when the track moves to another) is merged into `pid` (gallery) and deleted, and `pid` is live with `label`."""
        with self._lock:
            p = self.people.get(pid)
            if p is None:
                return False
            for o in [o for o in self.people.values() if o.live and o.label in (label, was) and o.pid != pid]:
                for s in [s for v in o.gallery.items.values() for s in v]:
                    p.gallery.add(s)
                del self.people[o.pid]
            p.label, p.live = label, True
            p.last_seen = max(p.last_seen, self.clock())
            self._record_session(p, label)
            self.dirty = True
        self.save()
        return True

    def label_of_pid(self, pid: str) -> str | None:
        with self._lock:
            p = self.people.get(pid)
            return p.label if p is not None else None

    def is_live(self, pid: str) -> bool:
        with self._lock:
            p = self.people.get(pid)
            return bool(p and p.live)

    # ---- the owner's controls
    def forget(self, label: str) -> bool:
        """Delete the person with this label (gallery and dates). While their track is in view nothing more is captured for the label.
        T242 (C-17): only the person of the running session: stored people of earlier sessions who last had the same number stay."""
        with self._lock:
            pids = [p.pid for p in self.people.values() if p.label == label and p.live]
            for pid in pids:
                del self.people[pid]
            self.blocked.add(label)
            for tr in self.tracks.values():
                if tr.label == label:
                    tr.samples.clear()
                    tr.recent.clear()
            self.dirty = True
        self.save()
        return bool(pids)

    # ---- opt-in names
    def set_alias(self, ref: str, name: str | None, consent: dict | None = None) -> dict:
        """Give the person `ref` (a pid, or the P-label of a live person) the name `name` (None or "" clears it, and its consent). A
        name belongs to one person at a time and needs a consent record (`check_consent`), stored with it. -> {"pid", "alias",
        "consent"}. Raises KeyError for an unknown person, ValueError for a bad or taken name or a missing consent."""
        name = " ".join((name or "").split()) or None
        if name is not None and not ALIAS_RE.match(name):
            raise ValueError("a name is 1-32 letters, spaces, apostrophes, dots or hyphens")
        if name is not None and LABEL_LIKE.match(name):
            raise ValueError("a name cannot look like a person label (P1, P2, ...)")
        consent = check_consent(consent) if name is not None else None
        with self._lock:
            p = self.people.get(ref)
            if p is None:
                pid = self.pid_of_label(ref)
                p = self.people.get(pid) if pid is not None else None
            if p is None:
                raise KeyError(ref)
            if name is not None:
                other = self.pid_of_alias(name)
                if other is not None and other != p.pid:
                    raise ValueError(f"the name {name!r} is already given to another person")
            p.alias, p.consent = name, consent
            if p.live and p.label:
                self._record_session(p, p.label)
            self.dirty = True
        self.save()
        return {"pid": p.pid, "alias": p.alias, "consent": p.consent}

    def pid_of_alias(self, name: str) -> str | None:
        key = " ".join((name or "").split()).lower()
        with self._lock:
            return next((p.pid for p in self.people.values() if p.alias and p.alias.lower() == key), None)

    def aliases(self) -> dict[str, dict]:
        """name -> {"pid", "label" (live label or None), "person_ids" (["P2@<session>", ...]), "consent" ({"by", "date"} or None)}."""
        with self._lock:
            out = {}
            for p in self.people.values():
                if not p.alias:
                    continue
                pids = [f"{lb}@{sid}" for sid, lb in p.sessions.items()]
                if p.live and p.label and self.session_id:
                    cur = f"{p.label}@{self.session_id}"
                    if cur not in pids:
                        pids.append(cur)
                out[p.alias] = {"pid": p.pid, "label": p.label if p.live else None, "person_ids": pids, "consent": p.consent}
            return out

    def named_in(self, text: str) -> list[dict]:
        """The named people a sentence mentions (whole-word, case-insensitive): [{"name", "pid", "label", "person_ids"}]."""
        out = []
        for name, d in self.aliases().items():
            if re.search(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", text or "", re.IGNORECASE):
                out.append({"name": name, **d})
        return out

    def forget_pid(self, pid: str) -> bool:
        """Delete one person. Their label is blocked (nothing more is captured for it) only while it is live: a label they had in an
        earlier session belongs to someone else today (L12)."""
        with self._lock:
            p = self.people.pop(pid, None)
            if p is not None and p.label and p.live:
                self.blocked.add(p.label)
                for tr in self.tracks.values():
                    if tr.label == p.label:
                        tr.samples.clear()
                        tr.recent.clear()
            self.dirty = True
        self.save()
        return p is not None

    def forget_all(self) -> int:
        with self._lock:
            n = len(self.people)
            self.blocked.update(p.label for p in self.people.values() if p.label and p.live)
            self.people.clear()
            for tr in self.tracks.values():
                tr.samples.clear()
                tr.recent.clear()
            self.dirty = True
        if self.store is not None:
            self.store.delete()
        self.dirty = False
        self._saved()
        return n

    def export(self) -> dict:
        """What is stored: counts and dates only, no embeddings."""
        with self._lock:
            ppl = [{"id": p.pid, "label": p.label if p.live else None, "last_label": p.label, "alias": p.alias, "consent": p.consent,
                    "samples": len(p.gallery), "bins": p.gallery.counts(),
                    "faces_seen": p.seen_samples, "first_seen": _iso(p.first_seen), "last_seen": _iso(p.last_seen)}
                   for p in sorted(self.people.values(), key=lambda p: p.first_seen)]
        return {"retention": self.retention, "encrypted": bool(self.store is not None and self.store.enabled),
                "persisted": bool(self.store is not None and self.store.enabled), "people": ppl, "n_people": len(ppl),
                "n_samples": sum(p["samples"] for p in ppl), "images_stored": 0, "exported": _iso(self.clock())}

    def counts(self) -> dict:
        """label -> stored face samples of the live people (for the person chips)."""
        with self._lock:
            return {p.label: len(p.gallery) for p in self.people.values() if p.live and p.label and len(p.gallery)}

    # ---- retention, persistence
    def purge(self) -> int:
        """Delete the people not seen within the retention (never for 'always'); persists when something went."""
        secs = parse_retention(self.retention)
        if secs is None:
            return 0
        cut = self.clock() - secs
        with self._lock:
            gone = [pid for pid, p in self.people.items() if p.last_seen < cut and not p.live]
            for pid in gone:
                del self.people[pid]
            if gone:
                self.dirty = True
        if gone:
            self.save()
        return len(gone)

    def _dump(self) -> dict:
        with self._lock:
            return {p.pid: {"label": p.label, "first": p.first_seen, "last": p.last_seen, "seen": p.seen_samples,
                            **({"alias": p.alias} if p.alias else {}), **({"consent": dict(p.consent)} if p.alias and p.consent else {}),
                            **({"sess": dict(p.sessions)} if p.sessions else {}),
                            "s": [{"b": s.bin, "q": round(float(s.quality), 3), "t": round(s.wall, 1), "e": _enc(s.emb)}
                                  for v in p.gallery.items.values() for s in v]} for p in self.people.values() if len(p.gallery)}

    def _load(self) -> None:
        if self.store is None:
            return
        for pid, d in self.store.load().items():
            g = self._gallery()
            for s in d.get("s", []):
                g.add(FaceSample(_dec(s["e"]), float(s["q"]), s["b"], 0.0, float(s["t"])))
            if len(g):
                self.people[pid] = Person(pid, g, label=d.get("label"), first_seen=float(d.get("first", 0)),
                                          last_seen=float(d.get("last", 0)), seen_samples=int(d.get("seen", 0)), live=False,
                                          alias=d.get("alias") or None, sessions=dict(d.get("sess") or {}),
                                          consent=d.get("consent") if d.get("alias") and isinstance(d.get("consent"), dict) else None)

    def save(self) -> bool:
        if self.store is None or not self.store.enabled:
            self.dirty = False
            return False
        people = self._dump()
        if people:
            ok = self.store.save(people)
        else:
            self.store.delete()                       # nobody remembered: no file at all
            ok = True
        self.dirty = False
        self._saved()
        return ok

    def _saved(self) -> None:
        if self.on_saved is not None:
            try:
                self.on_saved()
            except Exception as e:  # noqa: BLE001 - a failed volume commit is reported, never fatal
                print(f"[lv-live] face memory: commit failed ({type(e).__name__}: {e})", flush=True)

    # ---- threads
    def start(self) -> FaceMemory:
        for t in self._threads:
            t.start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        self.stop_flag.set()
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=timeout)
        if self.dirty:
            self.save()

    def _work(self) -> None:
        while not self.stop_flag.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.process(item)
            except Exception as e:  # noqa: BLE001 - faces must never kill the watch
                self.error = f"{type(e).__name__}: {e}"

    def _housekeeping(self) -> None:
        last_purge = last_save = last_sum = time.monotonic()
        while not self.stop_flag.wait(1.0):
            now = time.monotonic()
            if now - last_sum >= float(self.cfg["log"]["summary_every_s"]):
                last_sum = now
                self.minute_summary()
            if now - last_purge >= float(self.cfg["retention"]["purge_every_s"]):
                last_purge = now
                self.purge()
            if self.dirty and now - last_save >= float(self.cfg["save_every_s"]):
                last_save = now
                self.save()

    # ---- T230: the decision log (counters and numbers only: no image, no embedding)
    def _counters(self) -> dict:
        return {"faces_seen": self.n_seen, "crops_kept": self.n_faces, "matches": self.n_match, "new": self.n_new, "unsure": self.n_unsure}

    def n_gallery(self) -> int:
        with self._lock:
            return sum(len(p.gallery) for p in self.people.values())

    def gallery_bytes(self) -> int:
        """Size of the stored gallery file on the Volume (0 when nothing is persisted)."""
        try:
            return self.store.path.stat().st_size if self.store is not None else 0
        except OSError:
            return 0

    def log_decision(self, track_id: int, outcome: str, label: str, face, body, cpu_ms: float) -> str:
        """One re-entry decision. outcome: 'match' (the person comes back as `label`), 'new', or 'unsure' (the evidence disagreed, so the
        track is a new person). -> the line printed."""
        shown = label if outcome == "match" else outcome
        fmt = (lambda v: "none" if v is None else f"{float(v):.3f}")
        line = (f"[lv-live] face decision: track {track_id} -> {shown} face {fmt(face)} body {fmt(body)} "
                f"faces_in_gallery {self.n_gallery()} ms {cpu_ms:.1f}")
        with self._lock:
            if outcome == "match":
                self.n_match += 1
            elif outcome == "new":
                self.n_new += 1
            else:
                self.n_unsure += 1
            self._cpu.append(float(cpu_ms))
            del self._cpu[:-500]
            self._win["cpu"].append(float(cpu_ms))
        print(line, flush=True)
        return line

    @staticmethod
    def _pct(vals: list[float]) -> tuple[float | None, float | None]:
        v = sorted(vals)
        return (round(v[len(v) // 2], 1), round(v[min(len(v) - 1, int(0.95 * len(v)))], 1)) if v else (None, None)

    def decision_summary(self) -> dict:
        """The counters of the face-decision log: since the start, and the last finished minute (None before the first)."""
        with self._lock:
            p50, p95 = self._pct(self._cpu)
            return {"total": {**self._counters(), "cpu_ms_p50": p50, "cpu_ms_p95": p95}, "last_minute": self.last_minute,
                    "people": len(self.people), "faces_in_gallery": self.n_gallery(), "gallery_bytes": self.gallery_bytes()}

    def minute_summary(self) -> str:
        """Close the minute window: its counters (the change since the last call), CPU p50/p95 of its decisions, the gallery size. -> the line."""
        with self._lock:
            now, base = self._counters(), self._win["base"]
            d = {k: now[k] - base[k] for k in now}
            p50, p95 = self._pct(self._win["cpu"])
            gb = self.gallery_bytes()
            self.last_minute = {**d, "cpu_ms_p50": p50, "cpu_ms_p95": p95, "gallery_bytes": gb}
            self._win = {"base": now, "cpu": []}
        fmt = (lambda v: "none" if v is None else f"{v:.1f}")
        line = (f"[lv-live] face summary (1 min): faces seen {d['faces_seen']} crops kept {d['crops_kept']} matches {d['matches']} "
                f"new {d['new']} unsure {d['unsure']} cpu_ms p50 {fmt(p50)} p95 {fmt(p95)} gallery_bytes {gb}")
        print(line, flush=True)
        return line

    def summary(self) -> dict:
        ms = sorted(self.ms)
        return {"crops": self.n_crops, "faces": self.n_faces, "dropped": self.n_dropped, "stale": self.n_stale,
                "ms_p50": round(ms[len(ms) // 2], 1) if ms else None, "ms_p95": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 1) if ms else None,
                "people": len(self.people), "error": self.error}


def _iso(ts: float) -> str | None:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)) if ts else None


def build(env=None, history_root=None, on_saved=None) -> FaceMemory | None:
    """The face memory for the live server, or None when it is off or a model file is missing. It is OFF unless LV_FACE=1 (DEFAULT_ON below:
    the combined body+face rule could not be measured on a long-term / clothes-change set, see docs/FACE_MEMORY_T229.md). Models: LV_FACE_DIR
    or the config's models_dir. LV_FACE_EMBEDDER names another embedder file. Persistence needs LV_FACE_KEY (a Fernet key) and a history root."""
    env = os.environ if env is None else env
    if env.get("LV_FACE", "1" if DEFAULT_ON else "0").lower() not in ("1", "on", "true", "yes"):
        return None
    cfg = load_cfg()
    d = pathlib.Path(env.get("LV_FACE_DIR") or (ROOT / cfg["models_dir"]))
    emb_name = env.get("LV_FACE_EMBEDDER") or cfg["embedder"]["model"]
    det_path, emb_path = d / cfg["detector"]["model"], d / emb_name
    if not det_path.exists() or not emb_path.exists():
        print(f"[lv-live] face memory: off (missing {det_path if not det_path.exists() else emb_path})", flush=True)
        return None
    th = int(env.get("LV_FACE_THREADS") or cfg["threads"])
    det = FaceDetector(det_path, cfg["detector"]["size"], cfg["detector"]["score"], cfg["detector"]["nms"], th)
    prep = "sface" if "sface" in emb_name else cfg["embedder"]["preprocess"]
    emb = FaceEmbedder(emb_path, prep, th)
    store = None
    if history_root is not None:
        cipher = cipher_from_env(env)
        if cipher is None:
            print(f"[lv-live] face memory: not saved to disk ({KEY_ENV} is not set or `cryptography` is missing)", flush=True)
        store = FaceStore(pathlib.Path(history_root) / "faces.enc", cipher)
    settings = pathlib.Path(history_root) / "face_settings.json" if history_root is not None else None
    return FaceMemory(det, emb, store, cfg, on_saved=on_saved, settings_path=settings, embedder_name=emb_name)


# ---------------------------------------------------------------------------------------------- names on every camera
NAMER_PER_S = 1.0               # face crops per label per second on another camera
NAMER_VOTES = 3                 # the newest face verdicts kept per label
NAMER_AGREE = 2                 # of them, this many naming the same person give the label that name
NAMER_FORGET_S = 120.0          # a label not offered for this long loses its name (the tracker gives it to someone else later)


class FaceNamer:
    """5 Dec 2026: a name is the person's, not one camera's. The face memory (`memory`) keeps the galleries and the names of one
    camera's labels; another camera's P-labels are its own, so this matches the faces of that camera's labelled people against the
    galleries of the NAMED people (read only: nothing is stored, no gallery changes) and keeps label -> name for that camera.
    A label is named when `NAMER_AGREE` of its newest `NAMER_VOTES` face verdicts (tau and margin of configs/face.yaml) name the same
    person, and loses the name when as many name nobody or someone else. The crops are matched on a worker thread; `offer` (the
    stable labels' thread) never waits."""

    def __init__(self, memory: FaceMemory, clock: Callable[[], float] = time.monotonic) -> None:
        self.memory, self.clock = memory, clock
        self._lock = threading.Lock()
        self._votes: dict[str, deque] = {}
        self._names: dict[str, str] = {}
        self._last: dict[str, float] = {}      # label -> tracker time of its last crop
        self._seen: dict[str, float] = {}      # label -> clock time it was last offered
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._work, name="face-namer", daemon=True)

    def start(self) -> FaceNamer:
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self.stop_flag.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass      # the worker sees stop_flag after the crops in the queue
        if self.thread.is_alive():
            self.thread.join(timeout)

    def offer(self, label: str, frame: np.ndarray, box, t: float) -> bool:
        """A labelled person in a frame of this camera: their head region is queued (at most NAMER_PER_S per label) when any person
        has a name. -> True when queued."""
        now = self.clock()
        with self._lock:
            self._seen[label] = now
            if t - self._last.get(label, -math.inf) < 1.0 / NAMER_PER_S:
                return False
            self._last[label] = t
        if not self._any_named():
            return False
        reg = self.memory.head_region(frame, box)
        if reg is None:
            return False
        try:
            self._q.put_nowait((label, np.array(reg[0], copy=True), t))
            return True
        except queue.Full:
            return False

    def _any_named(self) -> bool:
        with self.memory._lock:
            return any(p.alias and len(p.gallery) for p in self.memory.people.values())

    def match(self, emb: np.ndarray) -> str | None:
        """The named person a face embedding is (tau and margin over every stored person, named or not), else None."""
        ranked = []
        with self.memory._lock:
            for p in self.memory.people.values():
                g = p.gallery.matrix()
                if g.shape[0]:
                    ranked.append((p, face_score(emb[None, :], g)))
        ranked.sort(key=lambda x: -x[1])
        m = self.memory.cfg["match"]
        p, _score = face_verdict(ranked, float(m["tau"]), float(m["margin"]))
        return p.alias if p is not None and p.alias else None

    def process(self, item) -> str | None:
        """One queued crop (public for tests): its face's verdict is voted into the label's name. -> the label's name after it."""
        label, crop, t = item
        s = self.memory.make_sample(crop, t)
        if s is None:
            return self.name_of(label)
        self.vote(label, self.match(s.emb))
        return self.name_of(label)

    def vote(self, label: str, name: str | None) -> None:
        with self._lock:
            v = self._votes.setdefault(label, deque(maxlen=NAMER_VOTES))
            v.append(name)
            top = max(set(v), key=lambda n: list(v).count(n))
            if list(v).count(top) >= NAMER_AGREE:
                if top is None:
                    self._names.pop(label, None)
                else:
                    for other, n in list(self._names.items()):      # one name, one label on this camera: the newest wins
                        if n == top and other != label:
                            self._names.pop(other)
                    self._names[label] = top

    def name_of(self, label: str | None) -> str | None:
        with self._lock:
            return self._names.get(label) if label else None

    def names(self) -> dict[str, str]:
        """label -> name on this camera now."""
        self._prune()
        with self._lock:
            return dict(self._names)

    def label_of(self, name: str) -> str | None:
        key = " ".join((name or "").split()).lower()
        return next((lb for lb, n in self.names().items() if n.lower() == key), None)

    def named_in(self, text: str) -> list[dict]:
        """As FaceMemory.named_in, with this camera's labels: [{"name", "label"}] of the named people the sentence mentions."""
        out = []
        for name in self.memory.aliases():
            if re.search(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", text or "", re.IGNORECASE):
                out.append({"name": name, "label": self.label_of(name)})
        return out

    def forget(self, label: str) -> None:
        with self._lock:
            self._names.pop(label, None)
            self._votes.pop(label, None)

    def _prune(self) -> None:
        now = self.clock()
        with self._lock:
            for lb in [lb for lb, s in self._seen.items() if now - s > NAMER_FORGET_S]:
                self._seen.pop(lb, None)
                self._names.pop(lb, None)
                self._votes.pop(lb, None)
                self._last.pop(lb, None)

    def _work(self) -> None:
        while not self.stop_flag.is_set():
            item = self._q.get()
            if item is None:
                break
            try:
                self.process(item)
            except Exception as e:  # noqa: BLE001 - one bad crop must not stop the namer
                print(f"[face] namer: {type(e).__name__}", flush=True)
