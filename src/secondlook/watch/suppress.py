"""Item 2: false-alarm memory with contrastive prototypes (tag first; suppress only under strict guards).

A recurring look-alike (bending to tie shoes, a TV, a pet) can fire the same rule again and again. Every rated alert of a rule keeps one
CLIP vector (`AlarmBank`): the attributed person crop when the alert names a box (`who_box`, padded PAD), else the full frame; the mean
of up to three frames of the window (first, middle, last), re-normalised. A new alert of that rule is a candidate look-alike when its
vector is at least `tau` (cosine) from a rated FALSE alarm and beats the closest rated TRUE alert by MARGIN (`decide`).

`tau` is per camera (`Background`): the 99th percentile of the cosine between window vectors sampled at least PAIR_GAP_S apart (frames
of the same room that show unrelated moments), floored at TAU_FLOOR; until MIN_PAIRS such pairs exist it is the conservative TAU_COLD.

A candidate is only tagged ("looks like a past false alarm") unless all of these hold: mode `on` (env LV_SUPPRESS = off | tag | on,
default tag), the rule has at least MIN_TRUE rated TRUE alerts, and the rule is not life-safety. A suppressed alert still disarms its
rule and is stored with an undo (rating it true removes the false-alarm entry it matched).

Embeddings run on the CPU on a single background executor (`Suppressor`); the alert path waits at most `deadline_s` for its vector
and is delivered with `{"action": "unchecked"}` past it. A rule with no rated false alarm costs no embedding at all.
The bank is kept next to history.sqlite under the history store's AES-GCM key; without a key it stays in RAM only (no plain
embeddings of people on disk)."""
from __future__ import annotations

import base64
import concurrent.futures as cf
import io
import json
import logging
import os
import pathlib
import random
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np

log = logging.getLogger("secondlook.suppress")

ENV = "LV_SUPPRESS"
MODES = ("off", "tag", "on")
DEFAULT_MODE = "tag"
MAX_PER_RULE = 64          # rated vectors kept per rule, newest first
MARGIN = 0.03              # the false-alarm match must beat the closest true alert by this much
MIN_TRUE = 3               # rated true alerts a rule needs before anything of it is suppressed
TAU_FLOOR = 0.85
TAU_COLD = 0.97            # tau until MIN_PAIRS background pairs exist
TAU_Q = 0.99
MIN_PAIRS = 50
PAIR_GAP_S = 300.0         # background vectors this far apart count as unrelated moments
RESERVOIR_N = 256          # background vectors kept (reservoir sampling over the whole run)
SAMPLE_EVERY_S = 60.0      # one background frame per minute
DEADLINE_S = 0.3           # the alert path waits this long for its vector
PAD = 0.15                 # the person crop grows by this fraction of the box on each side
CLIP_FRAMES = (0, 4, 7)    # the stored clip frames (history.N_FRAMES = 8) a rating is embedded from
BANK_FILE = "suppress_bank.bin"
NONCE_BYTES = 12
AAD = b"lv-suppress-bank-v1"


def mode_from_env(env=None) -> str:
    v = ((os.environ if env is None else env).get(ENV) or DEFAULT_MODE).strip().lower()
    return v if v in MODES else DEFAULT_MODE


def unit(v) -> np.ndarray | None:
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    return None if not np.isfinite(n) or n <= 1e-12 else a / n


def pick3(items: Sequence) -> list:
    """First, middle and last of `items` (fewer when there are fewer)."""
    n = len(items)
    if n <= 3:
        return list(items)
    return [items[0], items[n // 2], items[-1]]


def crop_jpeg(jpeg: bytes, box, pad: float = PAD) -> bytes:
    """The box [x1, y1, x2, y2] (pixels) of a JPEG, padded `pad` of its size on each side and clipped to the frame -> JPEG bytes.
    A box that is missing, malformed or empty after clipping gives the full frame back."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return jpeg
    from PIL import Image
    with Image.open(io.BytesIO(jpeg)) as im:
        w, h = im.size
        dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
        l, t = max(0, int(x1 - dx)), max(0, int(y1 - dy))
        r, b = min(w, round(x2 + dx)), min(h, round(y2 + dy))
        if r - l < 4 or b - t < 4:
            return jpeg
        out = io.BytesIO()
        im.convert("RGB").crop((l, t, r, b)).save(out, format="JPEG", quality=90)
    return out.getvalue()


def alert_vector(embed_images: Callable[[Sequence[bytes]], np.ndarray], jpegs: Sequence[bytes], box=None) -> np.ndarray | None:
    """The vector of an alert: CLIP of the person crop (or the full frame), mean of up to 3 frames, re-normalised. None without frames."""
    frames = pick3([j for j in jpegs if j])
    if not frames:
        return None
    if box is not None:
        frames = [crop_jpeg(j, box) for j in frames]
    vecs = np.asarray(embed_images(frames), dtype=np.float32)
    if vecs.ndim != 2 or not len(vecs):
        return None
    return unit(vecs.mean(axis=0))


def decide(vec, false_vecs, true_vecs, tau: float, life_safety: bool, mode: str, margin: float = MARGIN,
           min_true: int = MIN_TRUE) -> dict:
    """The contrastive check of one alert. -> {"action": "none" | "tag" | "suppress", "sim_false", "sim_true", "tau", "n_true",
    "n_false", "match"}: `match` is the index of the closest false alarm. A candidate needs sim_false >= tau and sim_false > sim_true +
    margin (sim_true = -1 with no rated true alert); it is suppressed only in mode `on`, with >= min_true true alerts, on a rule that
    is not life-safety; otherwise tagged."""
    q = unit(vec)
    fv = np.asarray(false_vecs, dtype=np.float32).reshape(-1, q.shape[0]) if q is not None and len(false_vecs) else None
    tv = np.asarray(true_vecs, dtype=np.float32).reshape(-1, q.shape[0]) if q is not None and len(true_vecs) else None
    out = {"action": "none", "sim_false": None, "sim_true": None, "tau": round(float(tau), 4), "n_true": len(true_vecs),
           "n_false": len(false_vecs), "match": None}
    if q is None or fv is None or mode == "off":
        return out
    sf = fv @ q
    k = int(np.argmax(sf))
    s_false = float(sf[k])
    s_true = float(np.max(tv @ q)) if tv is not None else -1.0
    out.update(sim_false=round(s_false, 4), sim_true=round(s_true, 4), match=k)
    if s_false >= tau and s_false > s_true + margin:
        strict = mode == "on" and len(true_vecs) >= min_true and not life_safety
        out["action"] = "suppress" if strict else "tag"
    return out


def aid_hit(aid: str, wall: float, before_wall: float | None, prefix: str | None, ids: set) -> bool:
    return (before_wall is not None and wall < before_wall) or (prefix is not None and aid.startswith(prefix)) or aid in ids


class AlarmBank:
    """Per rule_id the rated vectors {aid: (verdict, vector, wall)}, at most `max_per_rule` (the oldest dropped). A new rating of the
    same alert replaces its entry. Saved AES-GCM encrypted to `path` when a key is given; RAM only otherwise."""

    def __init__(self, path=None, key: bytes | None = None, max_per_rule: int = MAX_PER_RULE, clock: Callable[[], float] = time.time):
        self.path = pathlib.Path(path) if path is not None and key is not None else None
        self.max_per_rule, self.clock = int(max_per_rule), clock
        self._aead = None
        if key is not None:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self._aead = AESGCM(key)
        self._lock = threading.Lock()
        self.rules: dict[str, dict[str, tuple[str, np.ndarray, float]]] = {}
        self.background: list[tuple[float, np.ndarray]] = []      # kept with the bank (`Background.restore`)

    # ---------------------------------------------------------------- entries
    def add(self, rule_id: str, aid: str, vec, verdict: str) -> None:
        if verdict not in ("true", "false"):
            raise ValueError("verdict must be 'true' or 'false'")
        v = unit(vec)
        if v is None or not rule_id or not aid:
            return
        with self._lock:
            rows = self.rules.setdefault(rule_id, {})
            rows.pop(aid, None)
            rows[aid] = (verdict, v, float(self.clock()))
            while len(rows) > self.max_per_rule:
                rows.pop(next(iter(rows)))

    def remove(self, aid: str) -> bool:
        with self._lock:
            for rows in self.rules.values():
                if rows.pop(aid, None) is not None:
                    return True
        return False

    def purge(self, *, before_wall: float | None = None, session: str | None = None, aids=None, everything: bool = False) -> int:
        """Privacy: drop rated entries rated before `before_wall` (the retention), of alert ids "<session>-..." (a forgotten session),
        the ids in `aids` (a forgotten person's alerts), or all of them. -> entries dropped."""
        drop_ids = set(aids or ())
        pre = f"{session}-" if session else None
        n = 0
        with self._lock:
            for rid in list(self.rules):
                rows = self.rules[rid]
                for aid in [a for a, (_v, _x, w) in rows.items() if everything or aid_hit(a, w, before_wall, pre, drop_ids)]:
                    del rows[aid]
                    n += 1
                if not rows:
                    del self.rules[rid]
        return n

    def verdict(self, aid: str) -> str | None:
        with self._lock:
            for rows in self.rules.values():
                if aid in rows:
                    return rows[aid][0]
        return None

    def split(self, rule_id: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        """(aids of the false alarms, their vectors (n, d), the true alerts' vectors (m, d)) of one rule."""
        with self._lock:
            rows = list((self.rules.get(rule_id) or {}).items())
        fa = [a for a, (v, _x, _w) in rows if v == "false"]
        fv = [x for _a, (v, x, _w) in rows if v == "false"]
        tv = [x for _a, (v, x, _w) in rows if v == "true"]
        return fa, np.asarray(fv, dtype=np.float32), np.asarray(tv, dtype=np.float32)

    def n_false(self, rule_id: str) -> int:
        with self._lock:
            return sum(1 for v, _x, _w in (self.rules.get(rule_id) or {}).values() if v == "false")

    def counts(self) -> dict:
        with self._lock:
            return {r: {"true": sum(1 for v, _x, _w in rows.values() if v == "true"),
                        "false": sum(1 for v, _x, _w in rows.values() if v == "false")} for r, rows in self.rules.items()}

    # ---------------------------------------------------------------- disk
    @staticmethod
    def _b64(v: np.ndarray) -> str:
        return base64.b64encode(np.asarray(v, dtype=np.float32).tobytes()).decode()

    @staticmethod
    def _vec(s: str) -> np.ndarray:
        return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()

    def save(self) -> bool:
        if self.path is None or self._aead is None:
            return False
        with self._lock:
            doc = {"v": 1, "rules": {r: [[a, v, w, self._b64(x)] for a, (v, x, w) in rows.items()] for r, rows in self.rules.items()},
                   "background": [[t, self._b64(x)] for t, x in self.background]}
        nonce = os.urandom(NONCE_BYTES)
        blob = nonce + self._aead.encrypt(nonce, json.dumps(doc).encode(), AAD)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, self.path)
        return True

    def load(self) -> bool:
        if self.path is None or self._aead is None or not self.path.exists():
            return False
        try:
            raw = self.path.read_bytes()
            doc = json.loads(self._aead.decrypt(raw[:NONCE_BYTES], raw[NONCE_BYTES:], AAD))
            rules = {r: {a: (v, self._vec(x), float(w)) for a, v, w, x in rows} for r, rows in doc.get("rules", {}).items()}
            bg = [(float(t), self._vec(x)) for t, x in doc.get("background", [])]
        except Exception:
            log.exception("suppress: bank not readable; starting empty")
            return False
        with self._lock:
            self.rules, self.background = rules, bg
        return True


class Background:
    """The per-camera threshold: a reservoir (Algorithm R, `cap` items) of (time, window vector); `tau()` = max(TAU_FLOOR, the TAU_Q
    quantile of the cosine between vectors >= gap_s apart), TAU_COLD until `min_pairs` such pairs exist."""

    def __init__(self, cap: int = RESERVOIR_N, gap_s: float = PAIR_GAP_S, min_pairs: int = MIN_PAIRS, seed: int = 0) -> None:
        self.cap, self.gap_s, self.min_pairs = int(cap), float(gap_s), int(min_pairs)
        self.items: list[tuple[float, np.ndarray]] = []
        self.seen = 0
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._tau: tuple[float, int] | None = None      # (tau, pairs), cached until the next add

    def add(self, t: float, vec) -> None:
        v = unit(vec)
        if v is None:
            return
        with self._lock:
            self.seen += 1
            if len(self.items) < self.cap:
                self.items.append((float(t), v))
            else:
                j = self._rng.randrange(self.seen)
                if j < self.cap:
                    self.items[j] = (float(t), v)
            self._tau = None

    def restore(self, items: list[tuple[float, np.ndarray]]) -> None:
        with self._lock:
            self.items = list(items)[-self.cap:]
            self.seen = max(self.seen, len(self.items))
            self._tau = None

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            return list(self.items)

    def tau(self) -> float:
        return self.tau_pairs()[0]

    def tau_pairs(self) -> tuple[float, int]:
        with self._lock:
            if self._tau is not None:
                return self._tau
            items = list(self.items)
        got = (TAU_COLD, 0)
        if len(items) >= 2:
            t = np.asarray([x[0] for x in items], dtype=np.float64)
            m = np.stack([x[1] for x in items])
            sims = m @ m.T
            far = np.abs(t[:, None] - t[None, :]) >= self.gap_s
            iu = np.triu_indices(len(items), k=1)
            sel = sims[iu][far[iu]]
            if len(sel) >= self.min_pairs:
                got = (max(TAU_FLOOR, float(np.quantile(sel, TAU_Q))), len(sel))
            else:
                got = (TAU_COLD, len(sel))
        with self._lock:
            self._tau = got
        return got


class Suppressor:
    """The bank, the background threshold and the executor. `embed_images(jpegs) -> (n, d)` unit rows (recall.ClipEmbedder);
    `ready()` False (the model is still loading) skips the background samples. All embedding runs on one background thread."""

    def __init__(self, embed_images: Callable[[Sequence[bytes]], np.ndarray], bank: AlarmBank | None = None,
                 background: Background | None = None, mode: str | None = None, deadline_s: float = DEADLINE_S,
                 ready: Callable[[], bool] | None = None, clock: Callable[[], float] = time.time) -> None:
        self.embed_images = embed_images
        self.bank = bank if bank is not None else AlarmBank()
        self.background = background if background is not None else Background()
        if self.bank.background:
            self.background.restore(self.bank.background)
        self.mode = mode_from_env() if mode is None else (mode if mode in MODES else DEFAULT_MODE)
        self.deadline_s = float(deadline_s)
        self.ready = ready or (lambda: True)
        self.clock = clock
        self._ex = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="suppress")
        self._busy = 0
        self._lock = threading.Lock()
        self.stats = {"checked": 0, "unchecked": 0, "tagged": 0, "suppressed": 0, "rated": 0, "samples": 0, "errors": 0}
        self._sampler: threading.Thread | None = None
        self._stop = threading.Event()

    # ---------------------------------------------------------------- the decision
    def wants(self, rule_id: str | None) -> bool:
        """A check is worth its embedding: the mode is not off and the rule has a rated false alarm."""
        return self.mode != "off" and bool(rule_id) and self.bank.n_false(rule_id) > 0

    def check(self, rule_id: str, vec, life_safety: bool) -> dict:
        """The decision for one vector (pure given the bank and the background)."""
        aids, fv, tv = self.bank.split(rule_id)
        tau, _pairs = self.background.tau_pairs()
        out = decide(vec, fv, tv, tau, life_safety, self.mode)
        k = out.pop("match")
        out["match"] = aids[k] if k is not None and k < len(aids) else None
        return out

    def _submit(self, fn, *args):
        with self._lock:
            self._busy += 1

        def run():
            try:
                return fn(*args)
            finally:
                with self._lock:
                    self._busy -= 1
        return self._ex.submit(run)

    def prefetch(self, rule_id: str | None, jpegs: Sequence[bytes]) -> tuple | None:
        """Alert path item 3: the full-frame vector of an alert's frames, started when its confirm is submitted (`_hold`), so the check
        at alert time rarely waits. -> (frames, future of the vector) for `check_alert(..., pre=...)`, or None (nothing to check, no
        frames, or the bounded backlog is full: the check embeds by itself, as before)."""
        if not self.wants(rule_id):
            return None
        frames = [j for j in jpegs if j]
        if not frames:
            return None
        with self._lock:
            if self._busy > 1:
                return None
        return frames, self._submit(lambda: alert_vector(self.embed_images, frames, None))

    def check_alert(self, rule_id: str | None, jpegs: Sequence[bytes], box, life_safety: bool, pre: tuple | None = None) -> dict | None:
        """The check at alert time. None when there is nothing to check (mode off, no rated false alarm: no embedding). Waits at most
        `deadline_s`; past it, or with the executor still busy with an earlier job, -> {"action": "unchecked"}. Alert path item 3: `pre`
        (`prefetch`) is used when it embedded exactly these frames and the alert names no box (the vector is then the same one); the
        decision itself is made here, on the bank as it is now."""
        if not self.wants(rule_id):
            return None
        frames = [j for j in jpegs if j]
        if pre is not None and box is None and frames and len(pre[0]) == len(frames) and all(
                a is b or a == b for a, b in zip(pre[0], frames, strict=True)):
            return self._decided(lambda: self.check(rule_id, pre[1].result(timeout=self.deadline_s), life_safety))
        with self._lock:
            busy = self._busy
        if busy > 1:      # one job running and one queued already: this alert is not checked (bounded backlog)
            self.stats["unchecked"] += 1
            return {"action": "unchecked", "reason": "busy"}
        if not frames:
            self.stats["unchecked"] += 1
            return {"action": "unchecked", "reason": "no frames"}
        fut = self._submit(lambda: self.check(rule_id, alert_vector(self.embed_images, frames, box), life_safety))
        return self._decided(lambda: fut.result(timeout=self.deadline_s))

    def _decided(self, get: Callable[[], dict]) -> dict:
        try:
            out = get()
        except cf.TimeoutError:
            self.stats["unchecked"] += 1
            return {"action": "unchecked", "reason": "deadline"}
        except Exception as e:  # noqa: BLE001 - a failed check never holds an alert back
            self.stats["errors"] += 1
            return {"action": "unchecked", "reason": type(e).__name__}
        self.stats["checked"] += 1
        if out["action"] == "tag":
            self.stats["tagged"] += 1
        elif out["action"] == "suppress":
            self.stats["suppressed"] += 1
        return out

    # ---------------------------------------------------------------- ratings
    def add_rating(self, rule_id: str, aid: str, verdict: str, jpegs: Sequence[bytes], box=None, unmatch: str | None = None) -> bool:
        """A rated alert into the bank (in the calling thread): its vector replaces any earlier entry of the same alert. `unmatch`:
        the false alarm a suppressed alert matched, removed when that alert is rated true (the undo)."""
        if verdict == "true" and unmatch:
            self.bank.remove(unmatch)
        vec = alert_vector(self.embed_images, jpegs, box)
        if vec is None:
            self.bank.remove(aid)      # the old verdict must not stay when the new one cannot be embedded
        else:
            self.bank.add(rule_id, aid, vec, verdict)
        self.stats["rated"] += 1
        self._save()
        return vec is not None

    def on_feedback(self, ev: dict, history) -> cf.Future | None:
        """An `alert_feedback` hub event: the alert's stored clip frames and box are read and embedded on the background thread."""
        if ev.get("type") != "alert_feedback" or ev.get("verdict") not in ("true", "false") or not ev.get("rule_id"):
            return None
        aid, rid, verdict = str(ev.get("id") or ""), ev["rule_id"], ev["verdict"]
        if not aid:
            return None

        def run() -> bool:
            frames = [history.clip_bytes(aid, f"{k}.jpg") for k in CLIP_FRAMES]
            detail = {}
            try:
                detail = (history.alert(aid) or {}).get("detail") or {}
            except Exception:
                log.exception("suppress: alert detail not read")
            sup = detail.get("suppress") if isinstance(detail.get("suppress"), dict) else {}
            unmatch = sup.get("match") if detail.get("suppressed") or sup.get("action") == "suppress" else None
            return self.add_rating(rid, aid, verdict, [f for f in frames if f], detail.get("who_box"), unmatch=unmatch)
        return self._submit(self._guard, run)

    def _guard(self, fn):
        try:
            return fn()
        except Exception:
            self.stats["errors"] += 1
            log.exception("suppress: background job failed")
            return None

    # ---------------------------------------------------------------- the background threshold
    def sample(self, t: float, jpeg: bytes | None) -> cf.Future | None:
        """One background frame (time in seconds, any clock), embedded on the background thread."""
        if not jpeg or self.mode == "off" or not self.ready():
            return None

        def run():
            v = np.asarray(self.embed_images([jpeg]), dtype=np.float32)
            if v.ndim == 2 and len(v):
                self.background.add(t, v[0])
                self.stats["samples"] += 1
                if self.stats["samples"] % 10 == 0:
                    self._save()
        return self._submit(self._guard, run)

    def start_sampler(self, latest: Callable[[], bytes | None], every_s: float = SAMPLE_EVERY_S) -> threading.Thread:
        """A daemon thread taking `latest()` (the newest stored frame) every `every_s` seconds."""
        def loop() -> None:
            while not self._stop.wait(every_s):
                try:
                    self.sample(self.clock(), latest())
                except Exception:
                    log.exception("suppress: background sample failed")
        self._sampler = threading.Thread(target=loop, name="suppress-sampler", daemon=True)
        self._sampler.start()
        return self._sampler

    def _save(self) -> None:
        self.bank.background = self.background.snapshot()
        try:
            self.bank.save()
        except OSError:
            log.exception("suppress: bank not saved")

    def forget(self, **kw) -> int:
        """`AlarmBank.purge` (same arguments), then the bank is saved. -> entries dropped."""
        n = self.bank.purge(**kw)
        if n:
            self._save()
        return n

    def summary(self) -> dict:
        tau, pairs = self.background.tau_pairs()
        return {"mode": self.mode, "tau": round(tau, 4), "pairs": pairs, "rules": self.bank.counts(), **self.stats}

    def close(self) -> None:
        self._stop.set()
        self._ex.shutdown(wait=False, cancel_futures=True)
