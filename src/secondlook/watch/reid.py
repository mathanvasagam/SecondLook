"""T90: person re-ID embedder (OSNet-AIN x1.0, CPU) and a small per-person embedding memory.

`ReidEmbedder.embed(list of BGR crops) -> (N, 512)` float32, L2-normalised. `PersonMemory` keeps up to
`max_per_person` embeddings per person and answers `match(embedding) -> (best person, score, second score)`.
Nothing here is wired into the live loop yet (later ticket); the accept threshold comes from scripts/modal_reid.py.
"""
from __future__ import annotations

import contextlib
import importlib.util
import pathlib
import sys
import threading
import time
from collections import deque

import numpy as np

INPUT_H, INPUT_W = 256, 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EMBED_DIM = 512
# T92: the T91 train pick (reid_gate_report.json["train_choice"]): 5 crops, median, tau 0.69, margin 0.05.
GATE_N, GATE_AGG, GATE_TAU, GATE_MARGIN = 5, "median", 0.69, 0.05


def _load_osnet_module():
    """Load torchreid's osnet_ain.py directly; importing `torchreid.reid.models` needs gdown, which is not installed."""
    spec = importlib.util.find_spec("torchreid")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("torchreid is not installed in this environment")
    path = pathlib.Path(next(iter(spec.submodule_search_locations))) / "reid" / "models" / "osnet_ain.py"
    mod_spec = importlib.util.spec_from_file_location("lv_osnet_ain", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["lv_osnet_ain"] = mod
    mod_spec.loader.exec_module(mod)
    return mod


def preprocess(crops_bgr) -> np.ndarray:
    """List of HxWx3 uint8 BGR crops -> (N, 3, 256, 128) float32, RGB, ImageNet-normalised."""
    import cv2

    out = np.empty((len(crops_bgr), 3, INPUT_H, INPUT_W), dtype=np.float32)
    for i, c in enumerate(crops_bgr):
        rgb = cv2.cvtColor(cv2.resize(c, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        out[i] = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    return out


class ReidEmbedder:
    def __init__(self, weights, device: str = "cpu", threads: int = 4):
        import torch

        self._torch = torch
        self.device = device
        if device == "cpu":
            torch.set_num_threads(int(threads))
        mod = _load_osnet_module()
        model = mod.osnet_ain_x1_0(num_classes=1000, pretrained=False, loss="softmax")
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        model.load_state_dict(state, strict=False)
        self.model = model.eval().to(device)

    def embed(self, crops_bgr, batch: int = 32) -> np.ndarray:
        if len(crops_bgr) == 0:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        torch = self._torch
        outs = []
        with torch.inference_mode():
            for i in range(0, len(crops_bgr), batch):
                x = torch.from_numpy(preprocess(crops_bgr[i:i + batch])).to(self.device)
                f = self.model(x)
                f = torch.nn.functional.normalize(f.float(), dim=1)
                outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)


def aggregate(per_image, agg: str = "mean") -> np.ndarray:
    """(n_images, ...) per-image scores -> (...) one score. "min" is the same as "all n above tau"."""
    a = np.asarray(per_image, dtype=np.float32)
    if agg == "mean":
        return a.mean(axis=0)
    if agg == "median":
        return np.median(a, axis=0)
    if agg == "min":
        return a.min(axis=0)
    raise ValueError(f"unknown agg {agg!r}")


def box_iou(a, b) -> float:
    """IoU of two (x1, y1, x2, y2) boxes."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


class PersonMemory:
    def __init__(self, max_per_person: int = 20, min_interval_s: float = 0.5, max_overlap_iou: float = 0.1):
        self.max_per_person = int(max_per_person)
        self.min_interval_s = float(min_interval_s)
        self.max_overlap_iou = float(max_overlap_iou)
        self._emb: dict = {}
        self._last_t: dict = {}

    def people(self) -> list:
        return list(self._emb)

    def count(self, person) -> int:
        return len(self._emb.get(person, ()))

    def observe(self, person, t: float, embedding, box, other_boxes=(), force: bool = False) -> bool:
        """Store one embedding if the person was last sampled >= min_interval_s ago (unless `force=True`) and the crop does not
        overlap another person box by IoU > max_overlap_iou. When full, the oldest embedding is dropped. True if stored."""
        last = self._last_t.get(person)
        if not force and last is not None and t - last < self.min_interval_s:
            return False
        if any(box_iou(box, o) > self.max_overlap_iou for o in other_boxes):
            return False
        e = np.asarray(embedding, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(e))
        if n > 0:
            e = e / n
        lst = self._emb.setdefault(person, [])
        lst.append(e)
        if len(lst) > self.max_per_person:
            lst.pop(0)
        self._last_t[person] = t
        return True

    def scores(self, embedding, mode: str = "max") -> dict:
        """person -> similarity. mode "max": max cosine over the stored set; "top3": mean of the 3 largest."""
        q = np.asarray(embedding, dtype=np.float32).reshape(-1)
        out = {}
        for p, lst in self._emb.items():
            sims = np.stack(lst) @ q
            if mode == "max":
                out[p] = float(sims.max())
            elif mode == "top3":
                out[p] = float(np.sort(sims)[-3:].mean())
            else:
                raise ValueError(f"unknown mode {mode!r}")
        return out

    def match(self, embedding, mode: str = "max"):
        """(best person, score, second person's score). Empty memory -> (None, -1.0, -1.0); one person -> second -1.0."""
        s = self.scores(embedding, mode)
        if not s:
            return None, -1.0, -1.0
        order = sorted(s, key=s.get, reverse=True)
        second = s[order[1]] if len(order) > 1 else -1.0
        return order[0], s[order[0]], second

    def decide(self, crop_embeddings, n: int = GATE_N, tau: float = GATE_TAU, margin: float = GATE_MARGIN,
               agg: str = GATE_AGG):
        """Vote over the last `n` crops of one returning person: a person's score is `agg` over the crops'
        max-cosine scores. Returns (person or None, best score). None when memory is empty, fewer than `n`
        crops were given, the score is below `tau`, or best minus second best is below `margin`."""
        q = np.asarray(crop_embeddings, dtype=np.float32)
        ranked = self.ranked(q, n, agg)
        if not ranked:
            return None, -1.0
        best = ranked[0][1]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if q.reshape(-1, q.shape[-1]).shape[0] < int(n) or best < tau or best - second < margin:
            return None, best
        return ranked[0][0], best

    def ranked(self, crop_embeddings, n: int = GATE_N, agg: str = GATE_AGG) -> list:
        """T202: [(person, score)] best first, the score being `agg` over the last `n` crops' max-cosine scores; [] when the memory or
        the crops are empty."""
        q = np.asarray(crop_embeddings, dtype=np.float32)
        if not self._emb or q.size == 0:
            return []
        q = q.reshape(-1, q.shape[-1])[-int(n):]
        people = list(self._emb)
        per_image = np.stack([(np.stack(self._emb[p]) @ q.T).max(axis=0) for p in people], axis=1)
        scores = aggregate(per_image, agg)
        return [(people[i], float(scores[i])) for i in np.argsort(-scores)]

    def clear(self, person=None) -> None:
        if person is None:
            self._emb.clear()
            self._last_t.clear()
        else:
            self._emb.pop(person, None)
            self._last_t.pop(person, None)


# ---------------------------------------------------------------------------------------------- T92: live memory
SAMPLE_MIN_S = 0.25         # at most 4 crops/s per person go to the embedder
CANDIDATE_STAY_S = 1.0      # a new track must stay this long (tracker time) before it is compared with a lost person
CANDIDATE_GAP_S = 1.0       # a candidate may be missing from the tracker for this long without restarting its stay
CANDIDATE_GIVE_UP_S = 4.0   # ... and is dropped if n crops could not be had by then
STATS_KEEP = 2000           # T335: timing samples kept in embed_ms (same bound as loop.py)
LABEL_MAX_DECISIONS = 200   # T214/T335: the newest decisions kept
DONE_TTL_S = 60.0           # T335: drop _done/_seen track ids not seen for this long (tracker ids only increase)
MEMORY_MAX_BACKOFF_S = 5.0  # T335: max error backoff in MemoryService._run


def crop_box(frame, box):
    """BGR crop of an (x1, y1, x2, y2) box clipped to the frame; None when it is too small."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (round(v) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2] if x2 - x1 >= 8 and y2 - y1 >= 16 else None


class MemoryService:
    """Remembers the selected people and suggests "P1 back?" when a new track looks like a lost one. Own thread: the
    embedder (CPU) never runs in the tracker or the window loop. `people` is a SessionPeople; `tracks` a TrackRunner (or a
    stand-in) with `latest()`, `trail_since(t)` and `recent_frames()` -> [(t, BGR frame)] (the frames the tracker boxes came from).
    Never rebinds without `answer(True)`, unless `auto`. `test_answer` ("yes"/"no") answers by itself (replay runs)."""

    def __init__(self, people, tracks, embedder, emit, memory: PersonMemory | None = None, auto: bool = False,
                 test_answer: str | None = None, n: int = GATE_N, agg: str = GATE_AGG, tau: float = GATE_TAU,
                 margin: float = GATE_MARGIN, poll_s: float = 0.05, t0=None) -> None:
        self.people, self.tracks, self.embedder, self.emit = people, tracks, embedder, emit
        self.memory = memory or PersonMemory()
        self.auto, self.test_answer, self.n, self.agg, self.tau, self.margin = auto, test_answer, n, agg, tau, margin
        self.poll_s, self._t0 = poll_s, t0 or (lambda: 0.0)
        self.pending: dict | None = None
        self.rejected: dict[str, set] = {}        # label -> track ids that are not that person
        self._first: dict[int, float] = {}        # candidate track id -> tracker time it was first seen
        self._seen: dict[int, float] = {}         # candidate track id -> tracker time it was last seen
        self._done: set = set()                   # candidate ids already compared
        self._last_t = None
        self._last_sample: dict[str, float] = {}
        self._lock = threading.RLock()
        self.crops = self.suggestions = self.accepted = self.rejected_n = 0
        self.embed_ms: deque[float] = deque(maxlen=STATS_KEEP)
        self.suggest_log: list[dict] = []
        self.decisions: list[dict] = []           # every candidate track compared (also those that were not suggested)
        self.stop_flag = threading.Event()
        self.error: str | None = None
        self.errors = 0
        self.error_streak = 0
        self.thread = threading.Thread(target=self._run, name="reid-memory", daemon=True)

    def start(self) -> MemoryService:
        self.thread.start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        self.stop_flag.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self.stop_flag.is_set():
            wait_s = self.poll_s
            try:
                self.step()
                self.error_streak = 0
            except Exception as e:  # noqa: BLE001 - memory must never kill the watch
                self.error = f"{type(e).__name__}: {e}"
                self.errors += 1
                self.error_streak += 1
                print(f"[lv-live] reid memory: {self.error} (error {self.errors}, {self.error_streak} in a row)", flush=True)
                wait_s = min(MEMORY_MAX_BACKOFF_S, max(self.poll_s, 0.01) * (2 ** min(self.error_streak - 1, 8)))
            self.stop_flag.wait(wait_s)

    def reset(self) -> None:
        """Clear per-track state on a camera switch so restarted tracker ids are compared again."""
        with self._lock:
            self.pending = None
            self.rejected.clear()
            self._first.clear()
            self._seen.clear()
            self._done.clear()
            self._last_t = None
            self._last_sample.clear()
            if self.people is not None:
                with self.people._lock:
                    self.people.suggestion = None

    def _record_decision(self, decision: dict) -> None:
        self.decisions.append(decision)
        if len(self.decisions) > LABEL_MAX_DECISIONS:
            del self.decisions[:-LABEL_MAX_DECISIONS]

    def _embed(self, crops) -> np.ndarray:
        t = time.perf_counter()
        e = self.embedder.embed(crops)
        self.embed_ms.append((time.perf_counter() - t) * 1000)
        self.crops += len(crops)
        return e

    def step(self) -> None:
        """One pass over the newest tracker result (a no-op when there is none). Public for tests."""
        d = self.tracks.latest()
        t, persons = d["t"], d["persons"]
        if t is None or t == self._last_t:
            return
        self._last_t = t
        frames = self.tracks.recent_frames()
        frame = next((f for tt, f in frames if tt == t), None)
        with self.people._lock:
            bound, lost = dict(self.people.bound), set(self.people.lost)
        by_id = {p["id"]: p for p in persons}
        if frame is not None:
            for lb, tid in bound.items():                        # sample the people that are bound and in view
                p = by_id.get(tid)
                gap = max(SAMPLE_MIN_S, self.memory.min_interval_s)
                if p is None or lb in lost or t - self._last_sample.get(lb, float("-inf")) < gap:
                    continue
                others = [q["box"] for q in persons if q["id"] != tid]
                if any(box_iou(p["box"], o) > self.memory.max_overlap_iou for o in others):
                    continue
                c = crop_box(frame, p["box"])
                if c is None:
                    continue
                self._last_sample[lb] = t
                self.memory.observe(lb, t, self._embed([c])[0], p["box"], others)
        self._candidates(t, persons, bound, lost, frames)

    def _candidates(self, t, persons, bound, lost, frames) -> None:
        ids = {p["id"] for p in persons}
        with self._lock:
            pend = self.pending
            if pend is not None:
                if pend["person"] not in lost:
                    self.pending = self.people.suggestion = None          # the person was found by the tracker
                elif pend["track_id"] in ids:
                    pend["seen"] = t
                    return
                elif t - pend["seen"] > CANDIDATE_STAY_S:
                    self.pending = self.people.suggestion = None          # the suggested track left
                else:
                    return
        for i in ids & (self._first.keys() | self._done):
            self._seen[i] = t
        for i in list(self._done):
            if i not in ids and t - self._seen.get(i, t) > DONE_TTL_S:
                self._done.discard(i)
                self._seen.pop(i, None)
        for i in list(self._first):               # a detection that blinks (a frame or two missing) keeps its stay timer
            if i not in ids and t - self._seen.get(i, t) > CANDIDATE_GAP_S:
                if i not in self._done:
                    self._record_decision({"track_id": i, "t": round(t - self._t0(), 3), "pick": None, "score": None,
                                           "skipped": f"gone after {self._seen[i] - self._first[i]:.2f}s, before the "
                                                      f"{CANDIDATE_STAY_S}s stay"})
                    self._seen.pop(i, None)
                del self._first[i]
        if not [lb for lb in lost if self.memory.count(lb) > 0]:
            return
        taken = set(bound.values())
        for p in persons:
            i = p["id"]
            if i in taken or i in self._done:
                continue
            first = self._first.setdefault(i, t)
            self._seen[i] = t
            if t - first < CANDIDATE_STAY_S:
                continue
            crops = []
            for tt, fr in reversed(frames):                           # the frames the boxes came from, newest first
                box = next((q["box"] for q in self._persons_at(tt) if q["id"] == i), None)
                c = None if box is None else crop_box(fr, box)
                if c is not None:
                    crops.append(c)
                if len(crops) == self.n:
                    break
            if len(crops) < self.n:
                if t - first > CANDIDATE_GIVE_UP_S:
                    self._done.add(i)
                    self._record_decision({"track_id": i, "t": round(t - self._t0(), 3), "pick": None, "score": None,
                                           "skipped": f"only {len(crops)} of {self.n} crops in {t - first:.1f}s"})
                continue
            self._done.add(i)
            who, score = self.memory.decide(self._embed(crops[::-1]), self.n, self.tau, self.margin, self.agg)
            self._record_decision({"track_id": i, "t": round(t - self._t0(), 3), "pick": who,
                                   "score": None if score is None else round(float(score), 3)})
            if who in lost and i not in self.rejected.get(who, ()):
                self._suggest(who, i, score, t)
                return

    def _persons_at(self, t):
        return next((pp for tt, pp in self.tracks.trail_since(t - 1e-6) if tt == t), [])

    def _suggest(self, who: str, track_id: int, score: float, t: float) -> None:
        with self._lock:
            self.pending = {"person": who, "track_id": track_id, "score": round(float(score), 3),
                            "t": round(t - self._t0(), 3), "seen": t}
            self.suggestions += 1
            self.suggest_log.append({k: v for k, v in self.pending.items() if k != "seen"})
            ev = {"type": "person_suggested", "t": self.pending["t"], "person": who, "track_id": track_id,
                  "score": self.pending["score"]}
            self.people.suggestion = {"person": who, "track_id": track_id, "score": self.pending["score"]}
        self.emit(ev)
        if self.auto:
            self.answer(True, via="auto")
        elif self.test_answer in ("yes", "no"):
            self.answer(self.test_answer == "yes", via="test")

    def answer(self, yes: bool, via: str = "user") -> dict | None:
        """The click. Yes: the person's label moves to the suggested track (rules resume). No: that track is not them."""
        with self._lock:
            pend, self.pending = self.pending, None
            self.people.suggestion = None
        if pend is None:
            return None
        who, tid = pend["person"], pend["track_id"]
        if yes:
            self.people.resume(who, tid)
            self.accepted += 1
            self.emit({"type": "person_resumed", "t": pend["t"], "person": who, "track_id": tid, "via": via,
                       "score": pend["score"]})
        else:
            self.rejected.setdefault(who, set()).add(tid)
            self.rejected_n += 1
            self.emit({"type": "person_suggestion_rejected", "t": pend["t"], "person": who, "track_id": tid, "via": via})
        return pend

    def summary(self) -> dict:
        ms = sorted(self.embed_ms)

        def pick(q):
            return round(ms[min(len(ms) - 1, int(q * len(ms)))], 1) if ms else None
        return {"crops_embedded": self.crops, "embed_ms_p50": pick(0.5), "embed_ms_p95": pick(0.95),
                "suggestions": self.suggestions, "accepted": self.accepted, "rejected": self.rejected_n,
                "suggestion_log": self.suggest_log, "decisions": self.decisions,
                "error": self.error, "errors": self.errors}


# ---------------------------------------------------------------------------------------------- T202: stable person labels
LABEL_WINDOW_S = 300.0      # a person who left keeps their label for this long (tracker time); later they are a new person
LATE_FACE_EVERY_S = 0.5    # ... at most this often per track
LATE_FACE_S = 90.0         # 5 Dec 2026: a person given a NEW label is still compared by face this long (their face came later)
LABEL_GIVE_UP_S = 4.0       # a new track that no lost person matched by then is a new person
LABEL_MAX_ERRORS = 20       # T214: the labels' thread gives up after this many errors in a row (one bad crop must not end it)
LABEL_PRUNE_EVERY_S = 5.0   # T214: tracker seconds between two prunings of the per-track maps
NEW_LABEL_CROPS = 2         # T242 (C-10): crops a track needs before it takes a new number (about 0.25 s at 4 crops/s)
SWITCH_K = 3             # T242 (C-3): crops in a row of a labelled track below `tau` against the label's own gallery: the label comes off


class StableLabels:
    """T202: one label per PERSON, not per tracker id. Every tracked person is sampled (OSNet crops, at most 4/s, never when boxes overlap);
    a track the labels do not know waits for `n` crops and is compared (the `PersonMemory.decide` bar: tau, margin, median of n) with the
    people who are not in view now and were last seen within `window_s`. A match gives the track the old label; otherwise the track is a
    new person with the next number (at once when nobody is eligible, else after `give_up_s`). When two new tracks claim one label the one
    with the higher score gets it. A label never goes to two people at once and never moves to a second live track (T214: a new person takes
    the smallest number that nobody seen within `window_s` uses, so a number is free again after the window and its old embeddings are
    forgotten; the per-track maps are pruned the same way; `decisions` keeps the newest LABEL_MAX_DECISIONS). `update(t, persons, frame)` is one
    tracker result (public for tests); `start()` runs it on a thread like `MemoryService` (`tracks` has `latest()` and `recent_frames()`)."""

    def __init__(self, tracks, embedder, memory: PersonMemory | None = None, window_s: float = LABEL_WINDOW_S, n: int = GATE_N,
                 agg: str = GATE_AGG, tau: float = GATE_TAU, margin: float = GATE_MARGIN, give_up_s: float = LABEL_GIVE_UP_S,
                 poll_s: float = 0.05, max_errors: int = LABEL_MAX_ERRORS, faces=None, switch_k: int = SWITCH_K) -> None:
        self.tracks, self.embedder, self.window_s, self.n, self.agg, self.tau, self.margin = tracks, embedder, window_s, n, agg, tau, margin
        self.switch_k = int(switch_k)                  # T242 (C-3): 0 = a labelled track is never checked against its gallery
        self._strikes: dict[int, int] = {}             # labelled track id -> crops in a row that did not look like its label
        self._denied: set[tuple[int, str]] = set()     # (track id, label) taken apart by a switch: `adopt` does not put them back
        self.switches: list[tuple[int, str, float]] = []   # (track id, label, t) of every switch not yet taken by the loop
        self.faces = faces                             # T229: a face.FaceMemory (None: OSNet alone, as before)
        self.namer = None                              # 5 Dec 2026: a face.FaceNamer on a camera without the face memory (names there)
        self.give_up_s, self.poll_s, self.max_errors = give_up_s, poll_s, int(max_errors)
        self.memory = memory or PersonMemory()
        self.of_track: dict[int, str] = {}
        self.last_seen: dict[str, float] = {}          # label -> tracker time it was last in view
        self.next_no = 1
        self.decisions: list[dict] = []                # every new track: its label, whether it is a new person, the match score
        self._pending: dict[int, list] = {}            # unlabelled track id -> [(t, embedding, box)]
        self._first: dict[int, float] = {}
        self._seen: dict[int, float] = {}
        self._born: dict[int, float] = {}              # T229: track id -> tracker time first seen (faces are taken once it is stable)
        self._last_sample: dict[int, float] = {}
        self._last_t = None
        self._lock = threading.RLock()
        self.stop_flag = threading.Event()
        self.error: str | None = None
        self.errors = 0                               # T214: errors of the thread so far (it goes on after each)
        self.error_streak = 0
        self.gave_up = False
        self.reserved = lambda: set()                  # T214: labels in use elsewhere (the selected people); PersonLabels sets it
        self._pruned_t = -float("inf")
        self._late_checked: dict[int, float] = {}
        self._late: dict[int, float] = {}              # 5 Dec 2026: track id -> t it was given a new label (the late face check)
        self._batch: list[tuple] = []                  # T230: the decisions of one `_decide` call, logged with that call's CPU time
        self.thread = threading.Thread(target=self._run, name="stable-labels", daemon=True)

    # ---- reading
    def label_of(self, track_id) -> str | None:
        with self._lock:
            return self.of_track.get(track_id)

    def visible(self, persons) -> dict[str, int]:
        """label -> track id of the labelled people among `persons` (a tracker result's list)."""
        with self._lock:
            return {self.of_track[p["id"]]: p["id"] for p in persons if p["id"] in self.of_track}

    def adopt(self, track_id: int, label: str) -> None:
        """A selected person (SessionPeople) already has this label on this track."""
        with self._lock:
            if (track_id, label) in self._denied:
                return                      # T242 (C-3): the track stopped looking like this person; the selection follows the label
            for other in [tid for tid, lb in self.of_track.items() if lb == label and tid != track_id]:
                del self.of_track[other]
                self._strikes.pop(other, None)
                if self.faces is not None:
                    self.faces.unbind(other)
            self.of_track[track_id] = label
            self._strikes.pop(track_id, None)
            self._pending.pop(track_id, None)
            self._first.pop(track_id, None)
            if self.faces is not None:
                self.faces.bind(track_id, label)
            if label[1:].isdigit():
                self.next_no = max(self.next_no, int(label[1:]) + 1)

    def appearance(self, label: str, track_id: int) -> bool | None:
        """T334/T339: whether `track_id` matches `label`'s body gallery (True/False), or None when either has no embedding."""
        with self._lock:
            other = self.of_track.get(track_id)
            if other is not None:
                return other == label
            if self.memory.count(label) == 0:
                return None
            pend = self._pending.get(track_id)
            if not pend:
                return None
            sims = [self.memory.scores(e, mode="top3").get(label, -1.0) for _, e, _ in pend]
            return bool(float(aggregate(sims, self.agg)) >= self.tau)

    def claim(self, track_id: int) -> str | None:
        """A person is being selected on a track the labels have not decided on yet (a returning person in their first seconds, or
        one whose box overlapped another's so no crop was taken): decide it NOW against the people who can come back (`_eligible`:
        not in view, seen within the window, or followed), from its pending crops plus one crop of the newest frame. Without this
        the selection minted a new number for the friend who was P5 a minute ago, and the new number's `adopt` took the track out
        of the matching for good. The bar is the gate's (tau, margin; faces may veto), with tau raised by the margin while fewer
        than `n` crops are known. -> the old label (the track now has it), or None (no match: the caller gives a new number)."""
        with self._lock:
            if track_id in self.of_track:
                return self.of_track[track_id]
            d = self.tracks.latest() or {}
            t, persons = d.get("t"), d.get("persons") or []
            if t is None:
                return None
            ids = {p["id"] for p in persons}
            eligible = self._eligible(t, ids)
            if not eligible:
                return None
            crops = [e for _, e, _ in self._pending.get(track_id, ())]
            me = next((p for p in persons if p["id"] == track_id), None)
            if me is not None and len(crops) < self.n and self._last_sample.get(track_id) != t:
                frame = None
                with contextlib.suppress(Exception):
                    frame = next((f for tt, f in self.tracks.recent_frames() if tt == t), None)
                others = [q["box"] for q in persons if q["id"] != track_id]
                c = crop_box(frame, me["box"]) if frame is not None else None
                if c is not None and not any(box_iou(me["box"], o) > self.memory.max_overlap_iou for o in others):
                    e = self.embedder.embed([c])[0]
                    self._last_sample[track_id] = t
                    self._first.setdefault(track_id, t)
                    buf = self._pending.setdefault(track_id, [])
                    buf.append((t, e, me["box"]))
                    del buf[:-self.n]
                    crops.append(e)
            if not crops:
                return None
            ranked = self.memory.ranked(np.stack(crops), self.n, self.agg)
            best, score = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else -1.0
            tau = self.tau if len(crops) >= self.n else self.tau + self.margin
            if best not in eligible or score < tau or score - second < self.margin:
                return None
            if self.faces is not None:
                v = self.faces.score_vs(track_id, best)
                if v is not None and v < float(self.faces.cfg["match"]["reject"]):
                    return None
            self._label(track_id, best, t, score)
            self.decisions[-1]["claimed"] = True
            return best

    # ---- thread
    def start(self) -> StableLabels:
        self.thread.start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        self.stop_flag.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self.stop_flag.is_set():
            try:
                self.step()
                self.error_streak = 0
            except Exception as e:  # noqa: BLE001 - labels must never kill the watch
                self.error = f"{type(e).__name__}: {e}"
                self.errors += 1
                self.error_streak += 1
                print(f"[lv-live] stable labels: {self.error} (error {self.errors}, {self.error_streak} in a row)", flush=True)
                if self.error_streak >= self.max_errors:
                    self.gave_up = True
                    print(f"[lv-live] stable labels: giving up after {self.error_streak} errors in a row", flush=True)
                    return
            self.stop_flag.wait(self.poll_s)

    def step(self) -> None:
        d = self.tracks.latest()
        t, persons = d["t"], d["persons"]
        if t is None or t == self._last_t:
            return
        self._last_t = t
        frame = next((f for tt, f in self.tracks.recent_frames() if tt == t), None)
        self.update(t, persons, frame)

    # ---- one tracker result
    def update(self, t: float, persons: list[dict], frame) -> None:
        with self._lock:
            ids = {p["id"] for p in persons}
            for i in ids & self.of_track.keys():
                self.last_seen[self.of_track[i]] = t
            for i in ids:
                self._seen[i] = t
                self._born.setdefault(i, t)
            if frame is not None:
                self._sample(t, persons, frame)
                if self.faces is not None:
                    self._sample_faces(t, persons, frame)
                if self.namer is not None:
                    for p in persons:
                        lb = self.of_track.get(p["id"])
                        if lb is not None and p.get("box") is not None:
                            self.namer.offer(lb, frame, p["box"], t)
            if self.faces is not None:
                for lb in {self.of_track[i] for i in ids if i in self.of_track}:
                    self.faces.touch(lb)
            for i in [i for i in self._pending if i not in ids and t - self._seen.get(i, t) > CANDIDATE_GAP_S]:
                self._pending.pop(i)                     # a candidate that left restarts its stay when it comes back
                self._first.pop(i, None)
            self._decide(t, ids)
            if self.faces is not None and self._late:
                self._late_faces(t, ids)
            self._prune(t, ids)

    def _prune(self, t: float, ids: set) -> None:
        """T214: forget tracks not seen for `window_s`, and labels nobody seen within `window_s` holds (their embeddings go too, so the
        number can be given to a new person)."""
        if t - self._pruned_t < LABEL_PRUNE_EVERY_S:
            return
        self._pruned_t = t
        for i in [i for i, ts in self._seen.items() if i not in ids and t - ts > self.window_s]:
            for d in (self._seen, self._born, self._last_sample, self._first, self._pending, self.of_track, self._strikes, self._late,
                      self._late_checked):
                d.pop(i, None)
            self._denied = {x for x in self._denied if x[0] != i}
            if self.faces is not None:
                self.faces.forget_track(i)
        keep = self._used(t)
        for lb in [lb for lb in self.last_seen if lb not in keep]:
            del self.last_seen[lb]
            self.memory.clear(lb)
            if self.faces is not None:
                self.faces.release(lb)

    def _used(self, t: float) -> set:
        """Labels held by somebody seen within `window_s`, by a known track, or by a selected person."""
        used = {lb for lb, ts in self.last_seen.items() if t - ts <= self.window_s}
        used.update(self.of_track.values())
        used.update(self.reserved())
        return used

    def reset(self) -> None:
        """T242 (C-5): the camera changed and the tracker starts a new run whose ids restart: every per-track map goes (a new track with an
        old id must not inherit that person's label); the galleries and `last_seen` stay, so the same people are matched again."""
        with self._lock:
            for d in (self.of_track, self._pending, self._first, self._seen, self._born, self._last_sample, self._strikes, self._late,
                      self._late_checked):
                d.clear()
            self._denied.clear()
            self.switches.clear()
            self._last_t = None
            if self.faces is not None:
                for i in list(getattr(self.faces, "tracks", {})):
                    self.faces.forget_track(i)

    def take_switches(self) -> list[tuple[int, str, float]]:
        """T242 (C-3): the (track id, label, t) switches since the last call (the loop releases a selection that followed the track)."""
        with self._lock:
            out, self.switches = self.switches, []
            return out

    def new_label(self, t: float | None = None) -> str:
        """T242 (C-10): the next P-number of the session: numbers only go up (T214 gave the smallest free one again after `window_s`,
        so a stranger became "P2" and the history of P2 mixed two people); a number held by somebody (`_used`) is skipped."""
        with self._lock:
            t = (self._last_t if self._last_t is not None else 0.0) if t is None else t
            used = self._used(t)
            n = self.next_no
            while f"P{n}" in used:
                n += 1
            label = f"P{n}"
            self.memory.clear(label)      # a number given again starts without the embeddings of whoever had it
            self.last_seen[label] = t
            self.next_no = max(self.next_no, n + 1)
            return label

    def _sample(self, t: float, persons: list[dict], frame) -> None:
        for p in persons:
            i = p["id"]
            gap = max(SAMPLE_MIN_S, self.memory.min_interval_s if i in self.of_track else 0.0)
            if t - self._last_sample.get(i, float("-inf")) < gap:
                continue
            others = [q["box"] for q in persons if q["id"] != i]
            if any(box_iou(p["box"], o) > self.memory.max_overlap_iou for o in others):
                continue                                  # crossing people: their crops show both
            c = crop_box(frame, p["box"])
            if c is None:
                continue
            self._last_sample[i] = t
            e = self.embedder.embed([c])[0]
            if i in self.of_track:
                verdict = self._own_check(i, self.of_track[i], e)
                if verdict == "same":
                    self.memory.observe(self.of_track[i], t, e, p["box"], others)
                elif verdict == "switch":
                    self._unlabel(i, t, e, p["box"])
            else:
                self._first.setdefault(i, t)
                buf = self._pending.setdefault(i, [])
                buf.append((t, e, p["box"]))
                del buf[:-self.n]

    def _own_check(self, i: int, label: str, e) -> str:
        """T242 (C-3): a new crop of a labelled track against the label's own gallery. "same" (stored), "doubt" (below `tau`: not stored,
        a strike) or "switch" (`switch_k` strikes in a row: the tracker gave the id to someone else). The faces, when they still say it is
        this person (>= their tau), keep the label (clothes changed)."""
        if self.switch_k <= 0 or self.memory.count(label) == 0:
            return "same"
        own = self.memory.scores(e, mode="top3").get(label, -1.0)
        if own >= self.tau:
            self._strikes.pop(i, None)
            return "same"
        if self.faces is not None:
            v = self.faces.score_vs(i, label)
            if v is not None and v >= float(self.faces.cfg["match"]["tau"]):
                self._strikes.pop(i, None)
                return "same"
        self._strikes[i] = self._strikes.get(i, 0) + 1
        return "switch" if self._strikes[i] >= self.switch_k else "doubt"

    def _unlabel(self, i: int, t: float, e, box) -> None:
        """T242 (C-3): take the label off track `i`; the track is decided again (`_decide`) from this crop on."""
        label = self.of_track.pop(i)
        self._strikes.pop(i, None)
        self._denied.add((i, label))
        self.last_seen[label] = t
        self._pending[i] = [(t, e, box)]
        self._first[i] = t
        self._born[i] = t                    # the give-up wait starts again
        if self.faces is not None:
            self.faces.unbind(i)
        self.switches.append((i, label, t))
        self.decisions.append({"track_id": i, "t": round(t, 3), "label": label, "new": False, "score": None, "switched": True})
        del self.decisions[:-LABEL_MAX_DECISIONS]

    def _eligible(self, t: float, ids: set) -> set:
        """Labels that can come back: known embeddings, not in view now, last seen within the window, or reserved (a followed person:
        a follow lasts until Stop following, so they are recognised however long they were away)."""
        in_view = {self.of_track[i] for i in ids if i in self.of_track}
        keep = self.reserved()
        return {lb for lb in self.memory.people()
                if lb not in in_view and (t - self.last_seen.get(lb, -float("inf")) <= self.window_s or lb in keep)}

    def _sample_faces(self, t: float, persons: list[dict], frame) -> None:
        """T229: a stable track (in view for `stable_s`, not overlapping another person) sends the head region of its box to the face
        worker at most `max_per_s` times a second; the worker thread detects and embeds (the live loop never waits)."""
        stable = float(self.faces.cfg["capture"]["stable_s"])
        for p in persons:
            i = p["id"]
            if t - self._born.get(i, t) < stable:
                continue
            if any(box_iou(p["box"], q["box"]) > self.memory.max_overlap_iou for q in persons if q["id"] != i):
                continue
            if not self.faces.due(i, t):
                continue
            reg = self.faces.head_region(frame, p["box"])
            if reg is not None:
                self.faces.submit(i, reg[0], t)

    def _face_label(self, pid: str, t: float) -> str | None:
        """The label a person found again by their face takes: the one they had if nobody holds it now, else the next free number."""
        old = self.faces.label_of_pid(pid)
        if old and old not in self._used(t) and not self.faces.is_live(pid):
            self.memory.clear(old)
            self.last_seen[old] = t
            if old[1:].isdigit():
                self.next_no = max(self.next_no, int(old[1:]) + 1)
            return old
        if old and self.faces.is_live(pid) and old not in set(self.of_track.values()):
            return old                       # the person is still bound to this session's label, nobody wears it now
        return None

    def _decide_faces(self, t: float, ids: set, waiting: list, eligible: set, ranks: dict) -> None:
        """T229: the body ranks (OSNet, as before) and the face ranks go through `face.combine`: both agree -> that person; they name
        different people, or the faces veto the body's pick -> a new person (abstain); the face alone (clothes changed, a long absence)
        -> that person; the body alone -> that person as before. A track that nothing decides waits `wait_s` for faces, then is new."""
        from secondlook.watch import face as F

        m = self.faces.cfg["match"]
        in_view = {self.of_track[i] for i in ids if i in self.of_track}
        franks = {i: self.faces.rank_track(i, in_view) for i in waiting}
        claimed: set = set()
        claimed_pids: set = set()

        def sure(i):
            b = ranks[i][0][1] if i in ranks else -1.0
            f = franks[i][0][1] if franks[i] else -1.0
            return max(b, f)
        for i in sorted(waiting, key=lambda k: -sure(k)):
            body, bscore = None, None
            if i in ranks:
                best, bscore = ranks[i][0]
                second = ranks[i][1][1] if len(ranks[i]) > 1 else -1.0
                if best in eligible and best not in claimed and bscore >= self.tau and bscore - second >= self.margin:
                    body = best
            fpid, fscore = F.face_verdict([r for r in franks[i] if r[0] not in claimed_pids], m["tau"], m["margin"])
            body_pid = self.faces.pid_of_label(body) if body is not None else None
            veto = False
            if body is not None and fpid is None:
                v = self.faces.score_vs(i, body)
                veto = v is not None and v < m["reject"]
                if v is None and body_pid is not None and self._age(i, t) < max(self.give_up_s, float(m["wait_s"])):
                    continue                  # the faces have not had their say yet and they could veto this body match: wait for them
            if body is not None and fpid is not None:
                if body_pid is None:
                    how, pick = ("abstain", None) if self.faces.is_live(fpid) else ("match", body)
                else:
                    how, pick = F.combine(body_pid, fpid)
                    pick = body if how == "match" else None
            else:
                how, pick = F.combine(body, fpid, veto)
            if how == "match" and pick is not None and pick == body:
                claimed.add(body)
                if fpid is not None:
                    claimed_pids.add(fpid)
                self._label(i, body, t, bscore, face=fscore if fpid is not None else None, pid=fpid)
            elif how == "match":                                          # the face alone
                label = self._face_label(pick, t)
                claimed_pids.add(pick)
                if label is not None:
                    claimed.add(label)
                self._label(i, label, t, bscore, face=fscore, pid=pick)
            elif how == "abstain":
                self._label(i, None, t, bscore, face=fscore if fpid is not None else None, abstained=True)
        wait_s = max(self.give_up_s, float(m["wait_s"]))
        nobody = not (eligible or self.faces.has_candidates(in_view))
        for i in waiting:
            if i not in self.of_track and ((nobody and self._enough(i)) or self._age(i, t) >= wait_s):
                self._label(i, None, t, ranks[i][0][1] if i in ranks else None)

    def _late_faces(self, t: float, ids: set) -> None:
        """5 Dec 2026: a person who got a NEW label before any face of theirs was seen (walked in turned away; the live log showed
        "track 42 -> new face none", then 14 faces a moment later) is compared by face for LATE_FACE_S more. A face match (tau, margin)
        with a stored person who is not in view gives the track that person: their old label when it is free (as `_face_label`), else
        the new label stays and the person (and their name) moves onto it."""
        from secondlook.watch import face as F

        m = self.faces.cfg["match"]
        in_view = {self.of_track[i] for i in ids if i in self.of_track}
        for i, born in list(self._late.items()):
            label = self.of_track.get(i)
            if label is None or t - born > LATE_FACE_S:
                self._late.pop(i, None)
                self._late_checked.pop(i, None)
                continue
            if i not in ids or t - self._late_checked.get(i, -1.0) < LATE_FACE_EVERY_S:
                continue
            self._late_checked[i] = t
            fpid, fscore = F.face_verdict(self.faces.rank_recent(i, in_view), m["tau"], m["margin"])
            if fpid is None:
                continue
            self._late.pop(i, None)
            self._late_checked.pop(i, None)
            target = self._face_label(fpid, t)
            if target is not None and target != label and target not in in_view and not any(
                    lb == target for tid, lb in self.of_track.items() if tid != i):
                self.of_track[i] = target
                self.last_seen[target] = t
                self.memory.clear(label)
                self.last_seen.pop(label, None)
                in_view = (in_view - {label}) | {target}
            else:
                target = label
            self.faces.absorb(target, fpid, was=label)
            self.faces.bind(i, target, fpid)
            self.decisions.append({"track_id": i, "t": round(t, 3), "label": target, "new": False, "score": None,
                                   "face": round(float(fscore), 3), "face_person": fpid, "late_face": True, "was": label})
            del self.decisions[:-LABEL_MAX_DECISIONS]
            print(f"[lv-live] face decision: track {i} {label} -> {target} by a late face match {fscore:.3f}", flush=True)

    def _age(self, i: int, t: float) -> float:
        """T242 (C-11): seconds since the track was born (the give-up timer starts there, not at its first crop)."""
        return t - self._born.get(i, self._first.get(i, t))

    def _enough(self, i: int) -> bool:
        """T242 (C-10): a track has the NEW_LABEL_CROPS crops a new number needs (a one-frame tracker fragment does not use one up)."""
        return len(self._pending.get(i, ())) >= min(NEW_LABEL_CROPS, self.n)

    def _decide(self, t: float, ids: set) -> None:
        """T230: `_decide_run` plus the face-decision log: one line per decision, with the CPU time of the call (this thread's, split
        evenly over the decisions it made; the face worker's detection and embedding are in the minute summary's counters instead)."""
        c0 = time.thread_time()
        self._batch = []
        try:
            self._decide_run(t, ids)
        finally:
            batch, self._batch = self._batch, []
            if batch and self.faces is not None:
                ms = (time.thread_time() - c0) * 1000.0 / len(batch)
                for b in batch:
                    self.faces.log_decision(*b, ms)

    def _decide_run(self, t: float, ids: set) -> None:
        give = max(self.give_up_s, float(self.faces.cfg["match"]["wait_s"])) if self.faces is not None else self.give_up_s
        for i in sorted(ids):
            # T242 (C-11): a track never sampled (its box always overlaps another person's) is a new person at give-up, without a crop
            if i not in self.of_track and i not in self._pending and self._age(i, t) >= give:
                self._label(i, None, t, None)
        waiting = [i for i in self._pending if i in ids and i not in self.of_track]
        if not waiting:
            return
        eligible = self._eligible(t, ids)
        if self.faces is not None:
            ranks = {i: self.memory.ranked(np.stack([e for _, e, _ in self._pending[i]]), self.n, self.agg)
                     for i in waiting if eligible and len(self._pending[i]) >= self.n}
            self._decide_faces(t, ids, waiting, eligible, ranks)
            return
        ranks = {}
        if eligible:
            for i in waiting:
                if len(self._pending[i]) >= self.n:
                    ranks[i] = self.memory.ranked(np.stack([e for _, e, _ in self._pending[i]]), self.n, self.agg)
        claimed: set[str] = set()
        for i in sorted(ranks, key=lambda k: -ranks[k][0][1]):         # the most certain track chooses first
            best, score = ranks[i][0]
            second = ranks[i][1][1] if len(ranks[i]) > 1 else -1.0
            if best in eligible and best not in claimed and score >= self.tau and score - second >= self.margin:
                claimed.add(best)
                self._label(i, best, t, score)
        for i in waiting:
            if i not in self.of_track and ((not eligible and self._enough(i)) or self._age(i, t) >= self.give_up_s):
                self._label(i, None, t, ranks[i][0][1] if i in ranks else None)

    def _label(self, track_id: int, label: str | None, t: float, score, face=None, pid=None, abstained: bool = False) -> None:
        new = label is None
        if new:
            label = self.new_label(t)
        self.of_track[track_id] = label
        self._denied.discard((track_id, label))
        self.last_seen[label] = t
        for tt, e, box in self._pending.pop(track_id, []):
            self.memory.observe(label, tt, e, box, force=True)
        self._first.pop(track_id, None)
        if self.faces is not None:
            self.faces.bind(track_id, label, pid)        # T229: the faces collected so far go to this person's gallery
        d = {"track_id": track_id, "t": round(t, 3), "label": label, "new": new, "score": None if score is None else round(float(score), 3)}
        if self.faces is not None:
            d |= {"face": None if face is None else round(float(face), 3), "face_person": pid, "abstained": abstained}
            self._batch.append((track_id, "unsure" if abstained else "new" if new else "match", label, face, score))
        self.decisions.append(d)
        del self.decisions[:-LABEL_MAX_DECISIONS]
        if new and self.faces is not None:
            self._late[track_id] = t          # 5 Dec 2026: a new person: their face (often seen only later) may still say who it is
