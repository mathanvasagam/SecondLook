"""T77: per-person focus, piece 1. A SESSION label (P1, P2, ...) is bound to a tracker id by a click, a dragged box or an
id; rules carry a scope (everyone | P<n>). Qwen sees the same full frames with a thin outline and a "P<n>" tag drawn at
the person's box of each frame time. Nothing here loads a model. Re-binding is manual: a label never moves to another
track by itself (the same track id coming back after a gap is the same person; piece 4 adds memory).

`tracks` is a TrackRunner (or a stand-in): `latest()` -> {"t","w","h","persons"} and `trail_since(t)` -> [(t, persons)].
Times are the frame-buffer times of the tracker.
"""
from __future__ import annotations

import dataclasses
import re
import statistics
import threading
import time
import zlib
from collections.abc import Mapping
from types import MappingProxyType

EVERYONE = "everyone"
LOST_S = 3.0
MIN_IOU = 0.3
RELINK_S = 1.0              # a bound track vanished and a new one appears within this long: tracker fragment
RELINK_IOU = 0.2
RELINK_NEAR_GROW = 2.0      # T339 (F17-1): a track that ended with the person counts as near when it meets the last box grown this much
RELINK_REFUSED_KEEP = 50    # T339: refused overlap relinks kept for diagnostics (newest last)
AMBIGUOUS_RATIO = 0.9       # click inside two boxes of nearly the same area: refuse
OUTLINE_PX = 2
NO_TRACK = -1               # T93 sb1: bound to a person no tracker box matches yet (SAM's box stands in for it)
NO_TRACK_WAIT_S = 3.0       # T93 sb1: without SAM such a person is kept this long (tracker time), then dropped with a warning
NO_TRACK_IOU = 0.5          # T93 sb1: IoU a tracker box needs with SAM's box (or the user's) to take the person over
MAX_PEOPLE = 4              # T93: P1..P4 at once
LOST_RELEASE_S = 300.0      # T242 (C-12): a selected person lost this long is released (reid.LABEL_WINDOW_S: their label is gone by then)
COLORS = [(0, 0, 255), (255, 128, 0), (0, 200, 255), (255, 0, 255), (0, 220, 0), (255, 255, 0)]   # BGR, one per person
JPEG_QUALITY = 90           # the quality of the plain frames (ingest.to_jpeg): marked frames are re-encoded at the same one
CACHE_FRAMES = 64           # marked JPEGs kept so a frame shared by consecutive windows is byte-identical
BOX_MAX_GAP_S = 0.6        # a box older/newer than this from the frame time is not used
CROP_EXPAND = 1.6           # T97: a crop is the box grown by this factor about its centre, clipped to the frame
CROP_SIDE = 448             # T97: long side of a crop in pixels (ingest.LONG_SIDE, the size of the plain frames)
SAM_MIN_SCORE = 0.5         # T84: a SAM box with a lower score is ignored (the tracker alone decides)
SAM_BOX_MAX_AGE_S = 1.0     # T86: a SAM box this young (tracker clock) stands in for P1's box when the tracker has none
REBIND_IOU = 0.6            # T86: a SAM relink needs the best tracker box at the SAM frame time to reach this IoU ...
REBIND_MARGIN = 0.25        # T86: ... and to beat the second best by this much (crowded scenes: keep the binding)
SAM_STALE_S = 3.0           # T88: SAM boxes stopped this long (client clock): the overlap relink is the fallback again
SAM_FRESH_S = 2.0           # T84: a SAM box this recent (client clock) replaces the overlap relink for its person
DET_SAM_SLACK_S = 0.25      # T175: the server's SAM step period (confirm.SAM_PERIOD_S): records of one person are at least this far apart
SAM_RESEED_S = 2.0          # a selected person the tracker sees with no good SAM box this long (client clock) is seeded again
SAM_RESEED_EVERY_S = 4.0    # ... at most this often per person (a seed restarts the server's group session)
SPOT_RELINK_IOU = 0.5       # 5 Dec 2026: a followed track gone, one unfollowed track in view this close to its last box takes it ...
SPOT_RELINK_S = 3.0         # ... when the followed track was seen this recently (tracker time): a duplicate track that died first
SAM_AREA_JUMP_RATIO = 1.5   # T340: SAM box area > this * recent median area falls back to the tracker box
SAM_MEDIAN_WINDOW = 8       # T340: number of prior good-score SAM records used for the recent median area
SAM_OVERLAP_SHARE = 0.2     # T340: intersection / min(area_a, area_b) >= this against another selected person falls back to tracker


class FocusError(ValueError):
    """A selection that cannot be made; the message is readable (shown on the web page)."""


@dataclasses.dataclass(frozen=True)
class FocusView:
    """T267 (C3, W36): what the readers (overlay, state, status, tracks relay) see of the session. A new object is published at the end
    of every step that holds the lock (selection, sync with its SAM work, removal); readers take the newest by reference and never wait
    for the lock. `active`: label -> tracker id of the people not lost; `state`: `SessionPeople.state()`; `masks`: label -> the SAM
    records with an outline received by the end of the step (oldest first); `at`: time.monotonic() of the publish."""
    active: Mapping[str, int]
    state: Mapping
    masks: Mapping[str, tuple]
    at: float


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _boxes_overlap(a, b, area_a: float | None = None) -> bool:
    """T340: True when `a` and `b` share at least SAM_OVERLAP_SHARE of the smaller box's area."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    min_area = min(_area(a) if area_a is None else area_a, _area(b))
    return min_area > 0 and (iw * ih) / min_area >= SAM_OVERLAP_SHARE


def iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _overlaps(last, box) -> bool:
    """IoU >= RELINK_IOU, or the centre of `box` inside `last` grown x1.5 about its centre."""
    if iou(last, box) >= RELINK_IOU:
        return True
    cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
    hw, hh = 0.75 * (last[2] - last[0]), 0.75 * (last[3] - last[1])
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return abs(bx - cx) <= hw and abs(by - cy) <= hh


def _near(last, box, grow: float = RELINK_NEAR_GROW) -> bool:
    """T339 (F17-1): `box` meets `last` grown x`grow` about its centre (a neighbour close enough to be mistaken for the person)."""
    cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
    hw, hh = grow / 2 * (last[2] - last[0]), grow / 2 * (last[3] - last[1])
    return box[0] <= cx + hw and box[2] >= cx - hw and box[1] <= cy + hh and box[3] >= cy - hh


def box_at(trail, track_id: int, t: float, max_gap: float = BOX_MAX_GAP_S):
    """The box of `track_id` in the trail entry nearest to `t` that contains it (within `max_gap` s), else None."""
    best = None
    for tt, persons in trail:
        if abs(tt - t) > max_gap:
            continue
        for p in persons:
            if p["id"] == track_id and (best is None or abs(tt - t) < best[0]):
                best = (abs(tt - t), p["box"])
    return None if best is None else best[1]


def person_number(label: str) -> int:
    return int(label[1:])


# ---------------------------------------------------------------------------------------------- text of a rule
_NOT_TIME = r"(?!\s*(?:s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b)"      # "this person 20 seconds" is a time, not P20
_REF = re.compile(rf"\b(?:(P\d+)|person\s+(\d+){_NOT_TIME}|the selected person)\b", re.IGNORECASE)
_LEAD = re.compile(rf"^\W*(?:(P\d+)|person\s+(\d+){_NOT_TIME}|the selected person)\s*[:,\-]\s*", re.IGNORECASE)


_COMMAND = re.compile(r"^(tell|let|alert|notify|watch|say|also|add|and|plus|stop|drop|ignore|forget|when|if)\b", re.IGNORECASE)


ONE_PERSON = "One person per instruction, please."


def named_people(text: str) -> list[str]:
    """T242 (C-16): the distinct people an instruction names, in order ("P1", "person 2" -> "P2"; "the selected person" -> "selected")."""
    out: list[str] = []
    for m in _REF.finditer(text):
        lb = m.group(1).upper() if m.group(1) else f"P{int(m.group(2))}" if m.group(2) else "selected"
        if lb not in out:
            out.append(lb)
    return out


def split_scope(text: str, selected: str | None) -> tuple[str, str]:
    """(scope, text for the planner). "P1: opens the door" -> ("P1", "opens the door") would not plan well alone, so a
    leading reference is replaced by "the person"; a reference inside the text too ("tell me when P1 opens the door").
    No reference: ("everyone", text unchanged). "the selected person" means the most recently selected label."""
    m = _LEAD.match(text) or _REF.search(text)
    if m is None:
        return EVERYONE, text
    if m.group(1):
        label = m.group(1).upper()
    elif m.lastindex and m.group(2):
        label = f"P{int(m.group(2))}"
    else:
        if selected is None:
            raise FocusError("no person is selected yet")
        label = selected
    lead = _LEAD.match(text)
    new = (text[lead.end():] if lead else text[:m.start()] + "the person" + text[m.end():]).strip()
    if lead and not _COMMAND.match(new):          # "P1: opens the door" is a bare action
        new = f"tell me when the person {new}"
    return label, new


_SUBJ = re.compile(r"^(?:is|are)\s+(?:the |a |an )?(?:person|man|woman|someone|somebody|anyone|child|kid)\s+(.*?)\??\s*$",
                   re.IGNORECASE)


def scene_action(question: str) -> str | None:
    """"opening a door" from "Is a person opening a door?"; None when the question has another shape."""
    m = _SUBJ.match(question.strip())
    return m.group(1) if m else None


def choice_question(scene_q: str, tags: list[str]) -> str:
    """T97/T346: ONE question on the outlined frames for a phrase several selected people share. The answer is one digit:
    position 1..len(tags) (at most MAX_PEOPLE) or 0 for none, so a single token carries it even for P10+."""
    if len(tags) > MAX_PEOPLE:
        raise ValueError(f"at most {MAX_PEOPLE} tags")
    act = scene_action(scene_q)
    head = f"Which outlined person is {act}?" if act else f"Looking at the outlined people: {scene_q.strip()} Which one?"
    legend = ", ".join(f"{t} = {i}" for i, t in enumerate(tags, 1))
    return f"{head} Answer with the number of the tag ({legend}), or 0 for none."


def choice_tokens(tags: list[str]) -> list[str]:
    """The answer tokens, in the order of `parse_choice`: the 1-based digit of each tag, then "0" (none)."""
    if len(tags) > MAX_PEOPLE:
        raise ValueError(f"at most {MAX_PEOPLE} tags")
    return [str(i) for i in range(1, len(tags) + 1)] + ["0"]


def parse_choice(probs: list[float], tags: list[str]) -> str | None:
    """Tag with the highest probability among `choice_tokens(tags)` (probs in that order); None = none (also when no
    token was among the top log-probabilities)."""
    if len(tags) > MAX_PEOPLE:
        raise ValueError(f"at most {MAX_PEOPLE} tags")
    if len(probs) != len(tags) + 1:
        raise ValueError("one probability per tag and one for none")
    best = max(range(len(probs)), key=lambda i: probs[i])
    return None if best == len(tags) or probs[best] <= 0 else tags[best]


def expand_box(box, w: int, h: int, k: float = CROP_EXPAND) -> tuple[int, int, int, int]:
    """`box` (x1, y1, x2, y2) grown by `k` about its centre and clipped to a w x h frame; at least 2 px each way."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * k / 2, (box[3] - box[1]) * k / 2
    x1, x2 = max(0, round(cx - hw)), min(w, round(cx + hw))
    y1, y2 = max(0, round(cy - hh)), min(h, round(cy + hh))
    x1, y1 = min(x1, w - 2), min(y1, h - 2)
    return x1, y1, max(x2, x1 + 2), max(y2, y1 + 2)


def crop_jpegs(jpegs: list[bytes], boxes: list, k: float = CROP_EXPAND, side: int = CROP_SIDE,
               quality: int = JPEG_QUALITY) -> list[bytes] | None:
    import cv2
    import numpy as np
    out = []
    for jpeg, box in zip(jpegs, boxes, strict=True):
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        x1, y1, x2, y2 = expand_box(box, img.shape[1], img.shape[0], k)
        c = img[y1:y2, x1:x2]
        sc = side / max(c.shape[:2])
        c = cv2.resize(c, (max(1, round(c.shape[1] * sc)), max(1, round(c.shape[0] * sc))),
                       interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        ok, enc = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        out.append(enc.tobytes())
    return out


def scoped_question(person: str, question: str) -> str:
    """"Is person P1 (outlined) <action>?" from a planner question such as "Is a person opening the door?"."""
    m = _SUBJ.match(question.strip())
    if m:
        return f"Is person {person} (outlined) {m.group(1)}?"
    return f"Looking at person {person} (outlined): {question.strip()}"


# ---------------------------------------------------------------------------------------------- the session
class SwapTracks:
    """T84 test hook (`run_watch.py --focus-test-swap T`): wraps a tracker so that from `t0() + swap_s` on, the selected person's
    tracker id (read once, at the first entry past the swap time, from `current()`) is reported as that id + 1000. Everything
    else is passed through. Only SessionPeople reads through it; drawing and the rest of the loop see the real tracker."""

    def __init__(self, tracks, swap_s: float, t0, current) -> None:
        self.tracks, self.swap_s, self.t0, self.current = tracks, swap_s, t0, current
        self.orig: int | None = None

    def _map(self, t, persons):
        if t is None or t - self.t0() < self.swap_s:
            return persons
        if self.orig is None:
            self.orig = self.current()
        if self.orig is None:
            return persons
        return [{**p, "id": p["id"] + 1000} if p["id"] == self.orig else p for p in persons]

    def latest(self) -> dict:
        d = self.tracks.latest()
        return {**d, "persons": self._map(d["t"], d["persons"])}

    def trail_since(self, t: float) -> list:
        return [(e[0], self._map(e[0], e[1]), *e[2:]) for e in self.tracks.trail_since(t)]

    def __getattr__(self, name):
        return getattr(self.tracks, name)


class SessionPeople:
    def __init__(self, tracks, lost_s: float = LOST_S, relink: str = "overlap", relink_s: float = RELINK_S,
                 sam=None, sam_t0=None, sam_min_score: float = SAM_MIN_SCORE, sam_fresh_s: float = SAM_FRESH_S,
                 sam_fill_s: float = SAM_BOX_MAX_AGE_S, sam_relink: str = "on",
                 sam_auto: bool = False, sam_stale_s: float = SAM_STALE_S, log=print,
                 sam_primary: bool = False, sam_primary_s: float = 0.6) -> None:
        """T84: `sam` (a WsConfirmer or a stand-in with focus_start(person, t, box), focus_stop(person), focus_latest(person))
        keeps who a person is; `sam_t0()` is the loop start on the tracker's clock (SAM times are loop-relative)."""
        if relink not in ("off", "overlap"):
            raise ValueError("relink is 'off' or 'overlap'")
        self.tracks, self.lost_s, self.relink, self.relink_s = tracks, lost_s, relink, relink_s
        self.sam, self.sam_t0 = sam, sam_t0 or (lambda: 0.0)
        self.sam_min_score, self.sam_fresh_s = sam_min_score, sam_fresh_s
        self.sam_primary, self.sam_primary_s = sam_primary, sam_primary_s     # T94 sb1: a fresh SAM box wins over the tracker box
        self.sam_fill_s, self.sam_relink = sam_fill_s, sam_relink   # T86 sb1: fill-gap window (s); "off" = SAM only fills gaps
        self._sam_hist: dict[str, list] = {}      # T86 sb1: label -> SAM boxes received (oldest first), kept to match by time
        self._sam_done: dict[str, int] = {}       # label -> id() of the newest history record already considered for a relink
        self.relink_log: list[dict] = []          # T86 sb1: every relink candidate: SAM t, matched tracker t, IoUs, outcome
        self._trace_q: list[dict] = []
        self.sam_filled = 0
        self._sam_fallback_frames: set[tuple[str, float]] = set()
        self.sam_relinks = 0
        self.relink_via: dict[str, str] = {}      # label -> "sam" | "overlap" of its latest relink
        self._sam_started: set[str] = set()
        self._sam_start_at: dict[str, float] = {}   # label -> client clock of its newest focus_start (the reseed rate limit)
        self.sam_reseeds = 0                         # selected people seeded again because SAM stopped giving their mask
        self.sam_auto, self.sam_stale_s, self._log = sam_auto, sam_stale_s, log
        self._sam_decided = not sam_auto          # T88 auto: decided when the first person is selected
        self._sam_live = False                    # T88: SAM boxes are arriving (fresh < sam_fresh_s; lost again after sam_stale_s)
        self._seed_user: dict[str, tuple] = {}    # T86: label -> (box in tracker pixels, frame time) the user gave: SAM's seed
        self._sam_seen: dict[str, dict] = {}
        self.last_box: dict[str, list] = {}
        self.known: set[int] = set()              # track ids seen in the trail so far
        self._id_end: dict[int, tuple[float, list]] = {}   # T339 (F17-1): track id -> (tracker time, box) of its newest frame
        self.appearance = None                    # T339: callable(label, track_id) -> True | False | None (None: no embedding)
        self.label_names = None                   # callable() -> {track id: stable label} (the names the overlay shows)
        self.relink_refused: list[dict] = []      # T339: overlap relinks refused (another track ended beside the person; appearance)
        self.relinks: dict[str, tuple[int, int]] = {}   # label -> (old id, new id) of its latest relink
        self.pending_box: list | None = None      # T85: select P1 at the first tracked frame by best IoU with this box
        self.pending_rest: list[list] = []        # T93: more boxes, taken in turn as P2, P3, P4 once pending_box is resolved
        self.src_w: float | None = None           # T85: width of the source frames (the tracker frames are smaller)
        self.pending_best: tuple | None = None    # T85: (IoU, id) of the best candidate at the last attempt (diagnostics)
        self.pending_min = 0.5                    # T85: IoU a candidate needs to be taken as the dragged person
        self.pending_wait_s = 1.0                 # T85: tracker seconds to wait for such a candidate before failing
        self.pending_t0: float | None = None
        self.pending_first_t: float | None = None   # T94 sb2: tracker time of the first frame = the time every --focus-box was drawn on
        self._nt_box: dict[str, list] = {}        # T93 sb1: label -> the user's box (tracker px) while bound to NO_TRACK
        self._nt_deadline: dict[str, float] = {}  # label -> tracker time after which it is dropped (SAM off only)
        self._nt_seen: dict[str, float] = {}      # label -> recv time of the newest SAM box already compared
        self.dropped: list[str] = []
        self.pending_failed = False
        self.seed: tuple | None = None            # T85: (IoU, id) of the selection
        self.trace = None                         # T85: callable(row) per tracked frame once P1 is bound
        self.bound: dict[str, int] = {}
        self.last_seen: dict[str, float | None] = {}
        self.lost: set[str] = set()
        self.selected: str | None = None
        self.suggestion: dict | None = None       # T92: {"person", "track_id", "score"} the page asks "P1 back?" about
        self._synced = float("-inf")
        self._lock = threading.RLock()
        self._marked: dict[tuple, bytes] = {}     # (frame crc, size, quality, rounded boxes) -> marked JPEG
        self.view: FocusView = self._make_view()  # T267 (C3): the readers' snapshot (see FocusView)

    # ---- T267 (C3): the published snapshot
    def _make_view(self) -> FocusView:
        state = {"people": tuple(MappingProxyType({"label": lb, "track_id": None if tid == NO_TRACK else tid, "lost": lb in self.lost})
                                 for lb, tid in self.bound.items()),
                 "selected": self.selected, "lost_s": self.lost_s,
                 "suggestion": None if self.suggestion is None else MappingProxyType(dict(self.suggestion))}
        masks = {lb: tuple(r for r in self._sam_hist.get(lb, ()) if r is not None and r.get("poly")) for lb in self.bound}
        return FocusView(active=MappingProxyType({lb: tid for lb, tid in self.bound.items() if lb not in self.lost}),
                         state=MappingProxyType(state), masks=MappingProxyType(masks), at=time.monotonic())

    def _publish(self) -> FocusView:
        """The end of a step (the lock held): a new view, swapped in by assignment."""
        self.view = v = self._make_view()
        return v

    def _fresh_view(self) -> FocusView:
        """A reader: the view of now when no step holds the lock (made and published here), else the one the last step published.
        Never waits."""
        if not self._lock.acquire(blocking=False):
            return self.view
        try:
            return self._publish()
        finally:
            self._lock.release()

    # ---- selection
    def _frame_entry(self, t: float | None):
        """(time, persons) of the frame the user saw (nearest trail entry to `t`), else the newest."""
        if t is not None:
            near = min(self.tracks.trail_since(t - 2.0), key=lambda e: abs(e[0] - t), default=None)
            if near is not None:
                return near[0], near[1]
        d = self.tracks.latest()
        return d["t"], d["persons"]

    def _frame(self, t: float | None):
        return self._frame_entry(t)[1]

    def _bind(self, track_id: int, label: str | None, seed: tuple | None = None) -> str:
        with self._lock:
            for lb, tid in self.bound.items():
                if track_id != NO_TRACK and tid == track_id and (label is None or label == lb):
                    self.selected = lb
                    self._publish()
                    return lb
            if label is None:
                free = [f"P{i}" for i in range(1, MAX_PEOPLE + 1) if f"P{i}" not in self.bound]
                if not free:
                    raise FocusError(f"at most {MAX_PEOPLE} people can be selected at once; remove one first")
                label = free[0]
            elif label not in self.bound:
                raise FocusError(f"{label} is not a person of this session")
            if label in self.bound and self.bound[label] != track_id:
                for d in (self.last_box, self._seed_user, self._sam_hist, self._sam_seen, self._sam_done):
                    d.pop(label, None)
                if label in self._sam_started:
                    self._sam_started.discard(label)
                    if self.sam is not None:
                        self.sam.focus_stop(label)
            self.bound[label] = track_id
            self.last_seen[label] = self.tracks.latest()["t"]
            self.lost.discard(label)
            self.selected = label
            if seed is not None:
                self._seed_user[label] = seed
            self._sam_start(label, track_id)
            self._publish()
            return label

    def bind_untracked(self, box, t: float | None, label: str | None = None) -> str:
        """T93 sb1: the user pointed at a box no tracker box matches. The person gets a label now; SAM (when on) is seeded
        with the box and its boxes stand in; the label moves to a tracker id once one matches (see _resolve_untracked).
        Without SAM it waits NO_TRACK_WAIT_S, then is dropped with a warning."""
        with self._lock:
            now = self.tracks.latest()["t"]
            label = self._bind(NO_TRACK, label, seed=None if t is None else (list(box), t))
            self._nt_box[label] = list(box)
            if self.sam is None:
                self._nt_deadline[label] = (now if now is not None else (t or 0.0)) + NO_TRACK_WAIT_S
            self._publish()
            return label

    def _resolve_untracked(self, persons: list[dict], t: float) -> None:
        """For each NO_TRACK person: a tracker box with IoU >= the threshold with the user's box takes it over; without SAM
        a person still unmatched after NO_TRACK_WAIT_S is dropped with a warning."""
        for lb in [lb for lb, tid in self.bound.items() if tid == NO_TRACK]:
            box = self._nt_box.get(lb)
            taken = set(self.bound.values())
            scored = sorted(((iou(box, p["box"]), p["id"]) for p in persons if p["id"] not in taken), reverse=True) if box else []
            if scored and scored[0][0] >= min(NO_TRACK_IOU, self.pending_min):
                self._take_over(lb, scored[0][1], t, "user box")
            elif lb in self._nt_deadline and t > self._nt_deadline[lb]:
                self._log(f"WARNING: no tracked person matches the box given for {lb} within {NO_TRACK_WAIT_S:g} s; "
                          f"continuing without {lb}")
                self.dropped.append(lb)
                self.remove(lb)

    def _take_over(self, lb: str, tid: int, t: float, how: str) -> None:
        self.bound[lb] = tid
        self.last_seen[lb] = t
        self.relink_via[lb] = how
        self._nt_box.pop(lb, None)
        self._nt_deadline.pop(lb, None)
        self._log(f"{lb} now follows tracker id {tid} (matched by {how})")

    def _untracked_from_sam(self) -> None:
        """T93 sb1: SAM's newest box of a NO_TRACK person against the tracker boxes of the frame nearest its time (the T86
        rule: IoU >= NO_TRACK_IOU and a margin over the second best, ids of other people excluded)."""
        for lb in [lb for lb, tid in self.bound.items() if tid == NO_TRACK]:
            sb = self.sam.focus_latest(lb) if self.sam is not None else None
            if sb is None or sb["score"] < self.sam_min_score or sb["recv"] <= self._nt_seen.get(lb, float("-inf")):
                continue
            t = sb["t"] + self.sam_t0()
            near = min(self.tracks.trail_since(t - BOX_MAX_GAP_S - 0.01), key=lambda e: abs(e[0] - t), default=None)
            if near is None or abs(near[0] - t) > BOX_MAX_GAP_S:
                latest_t = self.tracks.latest()["t"]
                if latest_t is not None and latest_t > t + BOX_MAX_GAP_S:
                    self._nt_seen[lb] = sb["recv"]
                continue
            self._nt_seen[lb] = sb["recv"]
            taken = set(self.bound.values())
            scored = sorted(((iou(sb["box"], p["box"]), p["id"]) for p in near[1] if p["id"] not in taken), reverse=True)
            if scored and scored[0][0] >= NO_TRACK_IOU and (len(scored) == 1 or scored[0][0] - scored[1][0] >= REBIND_MARGIN):
                self._take_over(lb, scored[0][1], near[0], "sam")

    def _sam_start(self, label: str, track_id: int) -> None:
        """Seed SAM with the box the user gave (T86: dragged / --focus-box, at its frame time), else the tracker box of
        `track_id` in the newest frame (a no-op without SAM or before the tracker saw it)."""
        if self.sam is not None and not self._sam_decided:
            self._sam_decided = True
            ok = getattr(self.sam, "sam_available", lambda: False)()
            if not ok:
                self._log("focus-sam auto: off (the confirmer does not serve SAM)")
                self.sam = None
            else:
                self._log("focus-sam auto: on")
        if self.sam is None or label in self._sam_started:
            return
        latest = self.tracks.latest()
        if latest["t"] is None:
            return
        user = self._seed_user.get(label)
        if user is not None:
            box, t = user[0], user[1]
        else:
            box = next((p["box"] for p in latest["persons"] if p["id"] == track_id), None)
            t = latest["t"]
        if box is None:
            return
        self._sam_started.add(label)
        self._sam_start_at[label] = time.monotonic()
        self.sam.focus_start(label, t - self.sam_t0(), box, size=(latest["w"], latest["h"]))

    def _sam_reseed(self) -> None:
        """Every selected person in the tracker's newest frame must have a SAM outline. SAM's server leaves a person out of its group
        when a restart (a second person followed, one removed) finds no box of theirs near the restart frame, stops them after
        `seed_wait_s` (focus_error), refuses a start beyond its people cap, or simply loses the mask; it then waits for a fresh
        `focus_start`, which nothing sent (`_sam_started` kept the label): two people followed, one outline. A person with no
        good SAM box for SAM_RESEED_S (client clock) is seeded again from the tracker box, at most every SAM_RESEED_EVERY_S."""
        latest = self.tracks.latest()
        if latest.get("t") is None:
            return
        here = {p["id"] for p in latest.get("persons") or ()}
        now = time.monotonic()
        for lb, tid in list(self.bound.items()):
            if lb not in self._sam_started or lb in self.lost or tid not in here:
                continue
            if now - self._sam_start_at.get(lb, -float("inf")) < SAM_RESEED_EVERY_S:
                continue
            r = self.sam.focus_latest(lb)
            if r is not None and r.get("score", 0.0) >= self.sam_min_score and now - r.get("recv", -float("inf")) <= SAM_RESEED_S:
                continue
            self._sam_started.discard(lb)
            self._seed_user.pop(lb, None)          # the user's box is of an old frame: the tracker box of now seeds it
            self._sam_start(lb, tid)
            if lb in self._sam_started:
                self.sam_reseeds += 1
                self._log(f"{lb}: no SAM outline for {SAM_RESEED_S:g} s while in view: SAM seeded again from the tracker box")

    def _sam_blocks_overlap(self) -> bool:
        """T88: SAM boxes are arriving (newest younger than sam_fresh_s); stays so until they stop for sam_stale_s."""
        if self.sam is None:
            return False
        ages = []
        for lb in self.bound:
            sb = self.sam.focus_latest(lb)
            if sb is not None and sb["score"] >= self.sam_min_score:
                ages.append(time.monotonic() - sb["recv"])
        age = min(ages) if ages else None
        if age is None or age >= self.sam_stale_s:
            self._sam_live = False
        elif age < self.sam_fresh_s:
            self._sam_live = True
        return self._sam_live

    def _sam_note(self, label: str) -> list:
        """T86 sb1: merge the client's received SAM boxes of `label` into the local history (oldest first)."""
        if self.sam is None:
            return []
        hist = self._sam_hist.setdefault(label, [])
        src = self.sam.focus_history(label) if hasattr(self.sam, "focus_history") else [self.sam.focus_latest(label)]
        known = {id(r) for r in hist}
        for r in src:
            if r is not None and id(r) not in known:
                hist.append(r)
        del hist[:-80]
        return hist

    def _sam_relink(self) -> list[tuple[str, str]]:
        """Every new SAM box of a bound person with score >= sam_min_score, compared with the tracker boxes of the frame
        nearest to the SAM box's own time (T86: not the current ones): the best tracker id (not bound to another person) takes
        the label when its IoU is >= REBIND_IOU and beats the second best by REBIND_MARGIN; otherwise the binding stays.
        sam_relink == "off": nothing is rebound (SAM only fills gaps). Every candidate goes to `relink_log`."""
        changes = []
        for lb, tid in list(self.bound.items()):
            for sb in self._sam_note(lb):
                if self._sam_seen.get(lb) is not None and sb["recv"] <= self._sam_seen[lb]["recv"]:
                    continue
                if sb["score"] < self.sam_min_score:
                    self._sam_seen[lb] = sb
                    continue
                t = sb["t"] + self.sam_t0()
                near = min(self.tracks.trail_since(t - BOX_MAX_GAP_S - 0.01), key=lambda e: abs(e[0] - t), default=None)
                if near is None or abs(near[0] - t) > BOX_MAX_GAP_S:
                    latest_t = self.tracks.latest()["t"]
                    if latest_t is not None and latest_t > t + BOX_MAX_GAP_S:      # no tracker frame will ever match: drop it
                        self._sam_seen[lb] = sb
                        continue
                    break                                                         # else the tracker has not got there yet
                self._sam_seen[lb] = sb
                taken = {v for k, v in self.bound.items() if k != lb}
                scored = sorted(((iou(sb["box"], p["box"]), p["id"]) for p in near[1] if p["id"] not in taken), reverse=True)
                if not scored or scored[0][1] == tid:
                    continue
                cur = next((iou(sb["box"], p["box"]) for p in near[1] if p["id"] == tid), None)
                ok = scored[0][0] >= REBIND_IOU and (len(scored) == 1 or scored[0][0] - scored[1][0] >= REBIND_MARGIN)
                self.relink_log.append({"label": lb, "sam_t": round(t, 3), "tracker_t": round(near[0], 3), "bound_id": tid,
                                        "bound_iou": None if cur is None else round(cur, 3), "best_id": scored[0][1],
                                        "best_iou": round(scored[0][0], 3), "second_iou": round(scored[1][0], 3) if len(scored) > 1 else None,
                                        "applied": bool(ok and self.sam_relink == "on")})
                if not ok or self.sam_relink != "on":
                    continue                                  # weak or ambiguous (two boxes close to SAM's): keep the binding
                new = scored[0][1]
                self.bound[lb] = tid = new
                self.relinks[lb] = (self.relink_log[-1]["bound_id"], new)
                self.relink_via[lb] = "sam"
                self.sam_relinks += 1
                self.last_seen[lb], self.last_box[lb] = near[0], next(p["box"] for p in near[1] if p["id"] == new)
                changes.append(("relinked", lb))
        return changes

    def _label_relink(self) -> list[tuple[str, str]]:
        """A followed person whose track is gone from the newest frame moves to the one track in view that the stable labels name
        like them (the tracker split them into a new id; SAM kept them alive, so they were never lost and nothing reselected them):
        without this the outline follows them but no box is theirs, and person rules miss them.
        5 Dec 2026: when no track has their label (the selection took a short-lived duplicate track of the person, so the lasting
        track got another number), the one unfollowed track in view whose box is where they were last seen (IoU >= SPOT_RELINK_IOU,
        within SPOT_RELINK_S) takes them; PersonLabels then gives that track their label."""
        if self.label_names is None:
            return []
        latest = self.tracks.latest()
        persons = latest.get("persons") or ()
        if latest.get("t") is None or not persons:
            return []
        try:
            names = dict(self.label_names())
        except Exception:  # noqa: BLE001 - the next sync tries again
            return []
        here = {p["id"]: p for p in persons}
        changes = []
        for lb, tid in list(self.bound.items()):
            if tid == NO_TRACK or tid in here:
                continue
            taken = set(self.bound.values())
            cand = [i for i in here if names.get(i) == lb and i not in taken]
            via = "label"
            if not cand:
                last, seen = self.last_box.get(lb), self.last_seen.get(lb)
                if last is not None and seen is not None and 0 <= latest["t"] - seen <= SPOT_RELINK_S:
                    cand = [i for i in here if i not in taken and names.get(i) not in self.bound and iou(here[i]["box"], last) >= SPOT_RELINK_IOU]
                    if len(cand) == 1 and self._spot_vetoed(lb, cand[0]):      # the clothes say it is someone else (as `_relink`)
                        cand = []
                    via = "spot"
            if len(cand) != 1:
                continue
            self.bound[lb] = cand[0]
            self.relinks[lb] = (tid, cand[0])
            self.relink_via[lb] = via
            self.last_seen[lb], self.last_box[lb] = latest["t"], here[cand[0]]["box"]
            changes.append(("relinked", lb))
        return changes

    def _spot_vetoed(self, label: str, track_id: int) -> bool:
        """The appearance check (`appearance(label, track) -> True/False/None`, set by PersonLabels) says this track is not them."""
        fn = getattr(self, "appearance", None)
        if not callable(fn):
            return False
        try:
            return fn(label, track_id) is False
        except Exception:  # noqa: BLE001 - no verdict is no veto
            return False

    def sam_summary(self) -> dict | None:
        """T84: the client's counters plus the relinks decided by SAM."""
        if self.sam is None:
            return None
        s = getattr(self.sam, "focus_summary", dict)()
        return {**s, "relinks_via_sam": self.sam_relinks, "sam_reseeds": self.sam_reseeds, "sam_filled_rows": self.sam_filled, "relink_candidates": len(self.relink_log)}

    def select_click(self, t: float | None, x: float, y: float, label: str | None = None) -> str:
        """Point inside a box; the smallest box wins; two boxes of nearly the same area (ratio >= 0.9) refuse."""
        hit = sorted((p for p in self._frame(t) if p["box"][0] <= x <= p["box"][2] and p["box"][1] <= y <= p["box"][3]),
                     key=lambda p: _area(p["box"]))
        if not hit:
            raise FocusError("no person at that point")
        if len(hit) > 1 and _area(hit[0]["box"]) >= AMBIGUOUS_RATIO * _area(hit[1]["box"]):
            raise FocusError(f"ambiguous: tracks {hit[0]['id']} and {hit[1]['id']} both contain that point; drag a box")
        return self._bind(hit[0]["id"], label)

    def select_box(self, t: float | None, x0: float, y0: float, x1: float, y1: float, label: str | None = None) -> str:
        """The track whose box has the best IoU with the dragged box, at least 0.3."""
        drag = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        tt, persons = self._frame_entry(t)
        scored = sorted(((iou(drag, p["box"]), p["id"]) for p in persons), reverse=True)
        if not scored or scored[0][0] < MIN_IOU:      # T93 sb1: no tracker box: SAM's (or a 3 s wait) instead of an error
            return self.bind_untracked(drag, tt if tt is not None else self.tracks.latest()["t"], label)
        return self._bind(scored[0][1], label, seed=None if tt is None else (drag, tt))

    def select_id(self, track_id: int, label: str | None = None, check: bool = True) -> str:
        """Bind to a tracker id. `check=False` (--focus-id at start): the tracker may not have seen the id yet."""
        if check and track_id not in {p["id"] for p in self.tracks.latest()["persons"]}:
            raise FocusError(f"track {track_id} is not visible now")
        return self._bind(int(track_id), label)

    # ---- lost / found
    def sync(self) -> list[tuple[str, str]]:
        """Read the tracker trail; returns the changes since the last call: [("lost"|"found", label)]. A bound track that
        has not been seen for more than lost_s (tracker time) is LOST; the same id seen again is found. Never re-binds."""
        with self._lock:
            latest_t = self.tracks.latest()["t"]
            changes = []
            rows = []
            for t, persons in self.tracks.trail_since(self._synced):
                ids = {p["id"] for p in persons}
                self._resolve_pending(persons, t)
                self._resolve_untracked(persons, t)
                ev = []
                if self.relink == "overlap" and not (self.sam_relink == "on" and self._sam_blocks_overlap()):
                    ev = self._relink(t, persons, ids)       # T84: SAM, when it is delivering, decides instead
                    changes += ev
                for lb, tid in self.bound.items():
                    if tid in ids:
                        self.last_seen[lb] = t
                        self.last_box[lb] = next(p["box"] for p in persons if p["id"] == tid)
                    elif self._sam_box(lb, t) is not None:
                        self.last_seen[lb] = t            # T86: SAM still sees the person: not lost
                self.known |= ids
                self._note_ends(t, persons)
                self._synced = max(self._synced, t)
                if self.trace is not None:           # T94: one row per bound person per frame ("person" = its label)
                    for lb, tid in self.bound.items():
                        box = next((p["box"] for p in persons if p["id"] == tid), None)
                        rows.append({"t": t, "person": lb, "id": tid, "box": box, "box_src": "tracker" if box is not None else None,
                                     "lost": lb in self.lost, "events": [k for k, lb2 in ev if lb2 == lb]})
            n_loop = len(changes)
            if self.sam is not None:
                for lb, tid in list(self.bound.items()):          # a person bound before the tracker had seen the id
                    if lb not in self._sam_started:
                        self._sam_start(lb, tid)
                self._sam_reseed()
                self._untracked_from_sam()
                changes += self._sam_relink()
            changes += self._label_relink()
            for lb in self.bound:
                seen = self.last_seen.get(lb)
                if seen is None:
                    self.last_seen[lb] = latest_t        # bound before the first frame: the grace starts now
                    continue
                gone = latest_t is not None and latest_t - seen > self.lost_s
                if gone and lb not in self.lost:
                    self.lost.add(lb)
                    changes.append(("lost", lb))
                elif not gone and lb in self.lost:
                    self.lost.discard(lb)
                    changes.append(("found", lb))
            if self.trace is not None and rows:
                last_row = {r["person"]: r for r in rows}               # SAM relinks, lost, found go on the person's last row
                for k, lb in changes[n_loop:]:
                    if lb in last_row:
                        last_row[lb]["events"].append(k)
                self._trace_q += rows
            if self.relink_log and self._trace_q and self.relink_log[-1].get("row") is None:
                for d in self.relink_log:
                    if d.get("row") is None:
                        d["row"] = True
                        self._trace_q[-1].setdefault("relink_dbg", []).append({k: v for k, v in d.items() if k != "row"})
            self._flush_trace(latest_t, hold=(self.sam_fill_s + 0.5) if self.sam is not None else 0.0)
            self._publish()      # T267 (C3): the step's bindings, lost set and SAM outlines, for the readers
            return changes

    def _flush_trace(self, latest_t, hold: float = 0.0) -> None:
        """T86 sb1: write the queued trace rows older than `hold` s (a SAM box arrives about a second after its frame, so a
        tracker gap is filled from the SAM history before the row is written); None = all of them."""
        if self.trace is None:
            return
        while self._trace_q and (latest_t is None or latest_t - self._trace_q[0]["t"] >= hold):
            r = self._trace_q.pop(0)
            if r["box"] is None and (b := self._sam_box(r["person"], r["t"])) is not None:
                r["box"], r["box_src"] = b, "sam"
                self.sam_filled += 1
            elif (b := self._sam_primary_box(r["person"], r["t"])) is not None:
                r["tracker_box"], r["box"], r["box_src"] = r["box"], b, "sam"
            r["sam_box"] = self._trace_sam_box(r["t"], r["person"])
            self.trace(r)

    def flush_trace(self) -> None:
        """Write every queued trace row (end of run)."""
        with self._lock:
            self._flush_trace(None)

    def _resolve_pending(self, persons: list[dict], t_now: float) -> None:
        """T85: --focus-box stands in for a drag: P1 = the track with the best IoU (>= MIN_IOU) with it in this frame."""
        if self.pending_box is None or not persons:
            return
        if self.pending_t0 is None:
            self.pending_t0 = t_now
        if self.pending_first_t is None:
            self.pending_first_t = t_now
        k = self.tracks.latest()["w"] / self.src_w if self.src_w else 1.0      # source pixels -> tracker frame pixels
        if self.sam is not None:
            # T94 sb2: every box carries the time of the frame it was drawn on (the first); SAM is seeded at once with all of
            # them there, and the tracker ids are matched afterwards (_resolve_untracked) instead of after a tracker wait
            boxes = [self.pending_box, *self.pending_rest]
            self.pending_box, self.pending_rest = None, []
            for b in boxes:
                try:
                    self.bind_untracked([v * k for v in b], self.pending_first_t)
                except FocusError as e:
                    self._log(f"WARNING: {e}")
            return
        while self.pending_box is not None:
            want = [v * k for v in self.pending_box]
            taken = set(self.bound.values())
            scored = sorted(((iou(want, p["box"]), p["id"]) for p in persons if p["id"] not in taken), reverse=True)
            if not scored:
                scored = [(0.0, None)]
            self.pending_best = scored[0]
            if scored[0][0] >= self.pending_min:
                self._bind(scored[0][1], None, seed=(want, self.pending_first_t))
                if self.seed is None:
                    self.seed = scored[0]
                self.pending_box = self.pending_rest.pop(0) if self.pending_rest else None
                self.pending_t0 = t_now          # T93: each further box gets its own wait
            elif t_now - self.pending_t0 > self.pending_wait_s:
                try:                            # T93 sb1: no tracker box matches: SAM's box stands in (or 3 s, then a warning)
                    self.bind_untracked(want, t_now)
                except FocusError as e:
                    self._log(f"WARNING: {e}")
                self.pending_box = self.pending_rest.pop(0) if self.pending_rest else None
                self.pending_t0 = t_now
            else:
                return

    def remove(self, label: str) -> None:
        """T93: the person leaves the session (the label is free again); SAM stops following it."""
        with self._lock:
            if label not in self.bound:
                raise FocusError(f"{label} is not a person of this session")
            del self.bound[label]
            for d in (self._nt_box, self._nt_deadline, self._nt_seen, self.last_seen, self.last_box, self._seed_user, self._sam_hist, self._sam_seen, self.relinks, self.relink_via):
                d.pop(label, None)
            self.lost.discard(label)
            self._sam_done.pop(label, None)
            if label in self._sam_started:
                self._sam_started.discard(label)
                if self.sam is not None:
                    self.sam.focus_stop(label)
            if self.selected == label:
                self.selected = next(reversed(self.bound), None)
            self._publish()

    def poll_pending(self) -> bool:
        """T85: resolve `pending_box` against the oldest tracker result (rules scoped to P1 need P1 before the first window).
        True once P1 is selected."""
        with self._lock:
            if self.pending_box is not None:
                for t, persons in self.tracks.trail_since(float("-inf")):
                    self._resolve_pending(persons, t)
                    if self.pending_box is None:
                        break
                self._publish()
            return self.pending_box is None

    def _sam_near(self, label: str, t: float, upto: float | None = None):
        """T86 sb1: the SAM record of `label` whose frame time is nearest to the tracker time `t`, within sam_fill_s.
        T172: with `upto` (tracker time) only records of frames up to `upto` count, so a record that arrived after the
        decision time cannot change a box (deterministic checks)."""
        if self.sam is None:
            return None
        t0 = self.sam_t0()
        best = min((r for r in self._sam_note(label) if r["score"] >= self.sam_min_score
                    and (upto is None or r["t"] + t0 <= upto)),
                   key=lambda r: abs(t - (r["t"] + t0)), default=None)
        return best if best is not None and abs(t - (best["t"] + t0)) <= self.sam_fill_s else None

    def _sam_box(self, label: str, t: float, upto: float | None = None):
        """T86: the SAM box of `label` taken within sam_fill_s of the tracker time `t` (before or after), good score, else None."""
        r = self._sam_near(label, t, upto)
        return None if r is None else r["box"]

    @property
    def sam_primary_fallbacks(self) -> int:
        """T340: number of unique (label, sam_t) frames whose SAM box fell back to the tracker box."""
        return len(self._sam_fallback_frames)

    def _sam_box_rejected(self, label: str, r: dict, t: float, upto: float | None = None, trail=None) -> bool:
        """T340 (C1b, C1c): True when `r`'s box jumps > SAM_AREA_JUMP_RATIO over `label`'s recent median (no recent median -> False)
        or overlaps another active selected person's box by >= SAM_OVERLAP_SHARE."""
        t0 = self.sam_t0()
        prior = [
            rec for rec in self._sam_note(label)
            if rec["score"] >= self.sam_min_score
            and rec["t"] < r["t"]
            and (upto is None or rec["t"] + t0 <= upto)
        ]
        if prior:
            med = statistics.median(_area(rec["box"]) for rec in prior[-SAM_MEDIAN_WINDOW:])
            if med > 0 and _area(r["box"]) > SAM_AREA_JUMP_RATIO * med:
                self._sam_fallback_frames.add((label, round(r["t"], 4)))
                return True
        others = [(lb, tid) for lb, tid in self.bound.items() if lb != label and lb not in self.lost]
        if others:
            if trail is None and self.tracks is not None:
                trail = self.tracks.trail_since(t - BOX_MAX_GAP_S - 0.01)
                if upto is not None:
                    trail = [row for row in trail if row[0] <= upto]
            sam_box = r["box"]
            sam_a = _area(sam_box)
            for other_lb, other_tid in others:
                other_box = box_at(trail, other_tid, t) if trail is not None else None
                if other_box is None:
                    other_r = self._sam_near(other_lb, t, upto)
                    if other_r is not None and abs(t - (other_r["t"] + t0)) <= self.sam_primary_s:
                        other_box = other_r["box"]
                if other_box is not None and _boxes_overlap(sam_box, other_box, sam_a):
                    self._sam_fallback_frames.add((label, round(r["t"], 4)))
                    return True
        return False

    def _sam_primary_box(self, label: str, t: float, upto: float | None = None):
        """T94 sb1: with sam_primary, the SAM box of `label` whose frame is within sam_primary_s of tracker time `t`, else None
        (the tracker box is then used). T340: returns None when the SAM box jumps in area or overlaps another selected person."""
        if not self.sam_primary or self.sam is None:
            return None
        r = self._sam_near(label, t, upto)
        if r is None or abs(t - (r["t"] + self.sam_t0())) > self.sam_primary_s:
            return None
        if self._sam_box_rejected(label, r, t, upto):
            return None
        return r["box"]

    def det_ready(self, upto: float, slack_s: float = DET_SAM_SLACK_S) -> bool:
        """T172: have the SAM boxes and the tracker caught up with tracker time `upto`? True without SAM / tracker, for a
        person SAM was never started for, and when SAM is not live (its boxes are not used then). Else every active person
        has a SAM record of a frame later than `upto - slack_s`, and the tracker has seen a frame at or after `upto`.
        T175: `slack_s` is the server's step period (deterministic server: consecutive records of a person are at least that
        far apart), so once such a record is here every record of a frame up to `upto` is here too and the box of a check
        (`_sam_near`, records up to `upto`) cannot change when a later record arrives."""
        fr = self.tracks.latest() if self.tracks is not None else {}
        if fr.get("t") is not None and fr["t"] < upto:
            return False
        if self.sam is None or not self.sam_primary or not self._sam_blocks_overlap():
            return True
        t0 = self.sam_t0()
        for lb in self.active():
            if lb in self._sam_started and not any(r["score"] >= self.sam_min_score and r["t"] + t0 > upto - slack_s + 1e-6
                                                   for r in self._sam_note(lb)):
                return False
        return True

    def _trace_sam_box(self, t: float | None = None, person: str = "P1"):
        r = self._sam_near(person, t) if t is not None else None
        if r is None and t is None and self.sam is not None:
            r = self.sam.focus_latest(person)
        return None if r is None else r["box"]

    def _note_ends(self, t: float, persons: list[dict]) -> None:
        """T339 (F17-1): the newest frame time and box of every track id; ids not seen for longer than relink_s are forgotten."""
        for p in persons:
            self._id_end[p["id"]] = (t, p["box"])
        for i in [i for i, (te, _) in self._id_end.items() if t - te > self.relink_s]:
            del self._id_end[i]

    def _ended_beside(self, lb: str, tid: int, box, ids: set[int]) -> list[int]:
        """T339 (F17-1): the other track ids (bound or not) that ended on the same frame as `tid` (absent now) near the person's last box."""
        end = self._id_end.get(tid)
        if end is None:
            return []
        return [i for i, (te, b) in self._id_end.items() if i != tid and i not in ids and te == end[0] and _near(box, b)]

    def _refuse(self, t: float, lb: str, cand: int, why: str, others=()) -> None:
        self.relink_refused.append({"t": t, "person": lb, "candidate": cand, "why": why, "ended": list(others)})
        del self.relink_refused[:-RELINK_REFUSED_KEEP]

    def _relink(self, t: float, persons: list[dict], ids: set[int]) -> list[tuple[str, str]]:
        """Tracker fragment: a bound track vanished (<= relink_s ago) and exactly one NEW track (never seen before) has a box
        that overlaps the last bound box (IoU >= 0.2, or its centre inside that box grown x1.5): the label follows it, unless
        two selected people would claim the same track. Not memory: only a track born right where the person vanished.
        T339 (F17-1): refused as well when another track (bound or not) ended on the same frame near the person's last box (a
        bystander's fragment or a crossing: the new track may be the other one), and when `appearance` says the new track is
        someone else."""
        new = [p for p in persons if p["id"] not in self.known and p["id"] not in self.bound.values()]
        if not new:
            return []
        claims: dict[str, list[dict]] = {}
        for lb, tid in self.bound.items():
            seen, box = self.last_seen.get(lb), self.last_box.get(lb)
            if tid in ids or seen is None or box is None or lb in self.lost or t - seen > self.relink_s:
                continue
            claims[lb] = [p for p in new if _overlaps(box, p["box"])]
        changes = []
        for lb, cand in claims.items():
            if len(cand) != 1 or sum(cand[0]["id"] == c[0]["id"] for c in claims.values() if len(c) == 1) > 1:
                continue
            others = self._ended_beside(lb, self.bound[lb], self.last_box[lb], ids)
            if others:
                self._refuse(t, lb, cand[0]["id"], "another track ended beside", others)
                continue
            if self.appearance is not None and self.appearance(lb, cand[0]["id"]) is False:
                self._refuse(t, lb, cand[0]["id"], "appearance")
                continue
            old, self.bound[lb] = self.bound[lb], cand[0]["id"]
            self.relinks[lb] = (old, cand[0]["id"])
            self.relink_via[lb] = "overlap"
            self.last_seen[lb], self.last_box[lb] = t, cand[0]["box"]
            changes.append(("relinked", lb))
        return changes

    def resume(self, label: str, track_id: int) -> None:
        """T92: the label of a LOST person moves to `track_id` (a click on "P1 back?" or --memory-auto); rules resume."""
        with self._lock:
            if label not in self.bound:
                raise FocusError(f"{label} is not a person of this session")
            if any(tid == track_id for lb, tid in self.bound.items() if lb != label):
                raise FocusError(f"track {track_id} belongs to another person")
            self.bound[label] = track_id
            self.last_seen[label] = self.tracks.latest()["t"]
            self.last_box.pop(label, None)
            for d in (self._seed_user, self._sam_hist, self._sam_seen, self._sam_done):   # T339 (F17-3): as remove() does; the
                d.pop(label, None)                # restart seeds SAM with the new track's box at the newest tracker frame
            self.lost.discard(label)
            self._sam_started.discard(label)      # SAM (when on) restarts on the new track at the next sync
            self._publish()

    def lost_longer(self, max_s: float) -> list[str]:
        """T242 (C-12): the selected people lost for more than `max_s` seconds (tracker time): they hold a slot for nobody."""
        with self._lock:
            now = self.tracks.latest()["t"]
            if now is None:
                return []
            return [lb for lb in self.bound if lb in self.lost and self.last_seen.get(lb) is not None
                    and now - self.last_seen[lb] > max_s]

    def active(self) -> dict[str, int]:
        """label -> tracker id of the people not lost. T267 (C3, W36): never waits for a step that holds the lock (SAM work, a reset):
        that step's caller sees the view the last step published (`_fresh_view`)."""
        return dict(self._fresh_view().active)

    def unselected_in_view(self) -> int:
        """T252 (C-2): people in the tracker's newest frame that are not selected (not bound to a label, or bound and lost)."""
        fr = self.tracks.latest() or {}
        bound = set(self.active().values())
        return sum(1 for p in fr.get("persons") or [] if p.get("id") not in bound)

    def track_id(self, label: str) -> int | None:
        tid = self.bound.get(label)
        return None if tid == NO_TRACK else tid

    def state(self) -> dict:
        """T267 (C3): from the view (see `active`); a new dict each call."""
        s = self._fresh_view().state
        return {"people": [dict(p) for p in s["people"]], "selected": s["selected"], "lost_s": s["lost_s"],
                "suggestion": None if s["suggestion"] is None else dict(s["suggestion"])}

    def masks(self) -> dict[str, tuple]:
        """T267 (C3): label -> the SAM records with an outline of the newest view (see `active`)."""
        return dict(self._fresh_view().masks)

    def _box_getter(self, times: list[float], upto: float | None = None, with_time: bool = False):
        trail = self.tracks.trail_since(min(times) - BOX_MAX_GAP_S - 0.01)
        if upto is not None:            # T172: tracker rows newer than the decision time are not used either
            trail = [r for r in trail if r[0] <= upto]

        def box(lb: str, tid: int, t: float):
            if self.sam_primary and self.sam is not None:
                r = self._sam_near(lb, t, upto)
                if r is not None and abs(t - (r["t"] + self.sam_t0())) <= self.sam_primary_s and not self._sam_box_rejected(lb, r, t, upto, trail=trail):
                    return (r["t"] + self.sam_t0(), r["box"]) if with_time else r["box"]
            b = box_at(trail, tid, t)
            if b is not None:
                return (t, b) if with_time else b
            r = self._sam_near(lb, t, upto)       # T86: SAM's box fills a tracker gap
            if r is None or (self.sam_primary and self._sam_box_rejected(lb, r, t, upto, trail=trail)):
                return None
            return (r["t"] + self.sam_t0(), r["box"]) if with_time else r["box"]
        return box

    # ---- T97: the crop of one person
    def crops(self, jpegs: list[bytes], times: list[float], label: str, expand: float = CROP_EXPAND,
              side: int = CROP_SIDE) -> list[bytes] | None:
        """The plain frames cut to `label`'s box of each frame time (expanded, clipped, resized); a frame without a box near
        its time uses the nearest frame's box. None when the person has no box in the window or a frame cannot be decoded."""
        tid = self.active().get(label)
        if tid is None or not jpegs:
            return None
        box = self._box_getter(times)
        boxes = [box(label, tid, t) for t in times]
        known = [i for i, b in enumerate(boxes) if b is not None]
        if not known:
            return None
        boxes = [boxes[min(known, key=lambda k: abs(k - i))] if b is None else b for i, b in enumerate(boxes)]
        return crop_jpegs(jpegs, boxes, expand, side)

    # ---- T104: the boxes sent to the attribution server
    def attrib_tracks(self, t0: float, end: float, span: float = 4.0, n: int = 16,
                      causal: bool = False) -> tuple[dict, list | None]:
        """Boxes of every active person over the window [end - span, end] (seconds since the loop start `t0`): the ones the
        outlines use (SAM or tracker). -> ({label: [[t, x1, y1, x2, y2], ...]} without the people that have no box in the window,
        [w, h] of the frame the boxes are in, or None). T172 `causal`: only SAM / tracker rows of frames up to `end` count."""
        act = self.active()
        if not act:
            return {}, None
        times = [t0 + end - span + span * i / (n - 1) for i in range(n)]
        box = self._box_getter(times, t0 + end if causal else None, with_time=True)
        out: dict = {}
        for lb, tid in act.items():
            rows = [[round(bt - t0, 3), *(round(float(v), 1) for v in b)]
                    for t in times if (res := box(lb, tid, t)) is not None for bt, b in (res,)]
            if rows:
                out[lb] = rows
        fr = self.tracks.latest()
        return out, ([fr["w"], fr["h"]] if fr.get("w") else None)

    # ---- the marked frames
    def mark(self, jpegs: list[bytes], times: list[float]) -> list[bytes] | None:
        """The frames with every active person's outline and tag drawn at their box of that frame time; None when a frame
        cannot be decoded. A person without a box near a frame time is not drawn on that frame."""
        act = self.active()
        if not act:
            return list(jpegs)
        box = self._box_getter(times)
        return draw_marks(jpegs, [{lb: box(lb, tid, t) for lb, tid in act.items()} for t in times], cache=self._marked)


def draw_marks(jpegs: list[bytes], boxes_per_frame: list[dict[str, list | None]], quality: int = JPEG_QUALITY,
               cache: dict | None = None) -> list[bytes] | None:
    """With `cache`, a frame drawn before with the same boxes returns the SAME bytes (llama.cpp's image/prompt cache keys
    on them); the cache keeps at most CACHE_FRAMES entries."""
    import cv2
    import numpy as np
    out = []
    for jpeg, boxes in zip(jpegs, boxes_per_frame, strict=True):
        key = (zlib.crc32(jpeg), len(jpeg), quality,
               tuple(sorted((lb, tuple(round(v) for v in b)) for lb, b in boxes.items() if b is not None)))
        if cache is not None and key in cache:
            out.append(cache[key])
            continue
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        for lb, box in boxes.items():
            if box is None:
                continue
            col = COLORS[(person_number(lb) - 1) % len(COLORS)]
            x1, y1, x2, y2 = (round(v) for v in box)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, OUTLINE_PX)
            scale = max(0.4, img.shape[1] / 1200)
            (tw, th), base = cv2.getTextSize(lb, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = y1 - 2 if y1 - th - base - 2 >= 0 else y1 + th + base + 2       # above the box, else just inside its top
            cv2.rectangle(img, (x1, ty - th - base), (x1 + tw + 2, ty + base), col, -1)
            cv2.putText(img, lb, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        data = enc.tobytes()
        if cache is not None:
            cache[key] = data
            while len(cache) > CACHE_FRAMES:
                del cache[next(iter(cache))]
        out.append(data)
    return out
