"""Named watch zones and privacy masks drawn on the camera picture (CPU only).

A zone is a polygon in normalised picture coordinates (0..1). Two kinds:

- `zone`: a named area for rules ("someone enters the door zone", "leaves the bed zone", "is in the storage zone for 5 min").
  A person is inside by the foot point (bottom centre of the box) for floor areas; for furniture (bed, sofa, couch, chair, desk,
  table) the feet are hidden or the person lies down, so the share of the box inside the polygon decides (`mode = "box"`).
- `ignore`: a privacy / ignore mask (a TV, a window, a neighbour's door). Its pixels are painted over before any model, keyframe,
  clip or video relay sees the frame (`paint_masks`).

`ZoneWatch` turns per-frame person boxes into enter / exit events with a small hysteresis (a reading must repeat before the state
flips) and keeps the dwell time of each person inside each zone. `parse_zone_rule` reads the zone wording of an instruction.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("zone", "ignore")
MODES = ("feet", "box")
FURNITURE = re.compile(r"\b(?:bed|sofa|couch|chair|armchair|desk|table|bench|recliner)\b", re.IGNORECASE)
BOX_SHARE = 0.4             # mode "box": inside when at least this share of the box lies in the polygon
GRID = 8                    # samples per side for the box share
MAX_ZONES = 16
MAX_POINTS = 32
NAME = re.compile(r"^[a-z0-9][a-z0-9 _-]{0,31}$")


@dataclass
class Zone:
    name: str
    points: list[tuple[float, float]]
    kind: str = "zone"
    mode: str = ""              # "" = from the name (furniture -> box, else feet)

    def __post_init__(self) -> None:
        self.name = " ".join(str(self.name).lower().split())
        if not NAME.match(self.name):
            raise ValueError(f"zone name {self.name!r}: 1-32 letters, digits, spaces, - or _")
        if self.kind not in KINDS:
            raise ValueError(f"zone kind must be one of {KINDS}")
        pts = [(float(x), float(y)) for x, y in self.points]
        if not 3 <= len(pts) <= MAX_POINTS or not all(0.0 <= v <= 1.0 for p in pts for v in p):
            raise ValueError(f"a zone needs 3-{MAX_POINTS} points inside the picture (0..1)")
        self.points = pts
        if self.mode and self.mode not in MODES:
            raise ValueError(f"zone mode must be one of {MODES}")
        if not self.mode:
            self.mode = "box" if FURNITURE.search(self.name) else "feet"


def point_in_poly(x: float, y: float, pts: list[tuple[float, float]]) -> bool:
    """Even-odd ray casting."""
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def box_share(box: tuple[float, float, float, float], pts: list[tuple[float, float]]) -> float:
    """Share of a normalised box [x1, y1, x2, y2] inside the polygon, from a GRID x GRID sample."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    hit = 0
    for i in range(GRID):
        for j in range(GRID):
            if point_in_poly(x1 + (i + 0.5) * (x2 - x1) / GRID, y1 + (j + 0.5) * (y2 - y1) / GRID, pts):
                hit += 1
    return hit / (GRID * GRID)


def norm_box(box, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1 / w, y1 / h, x2 / w, y2 / h)


def inside(zone: Zone, box_n: tuple[float, float, float, float]) -> bool:
    """Is a person with the normalised box inside the zone?"""
    if zone.mode == "box":
        return box_share(box_n, zone.points) >= BOX_SHARE
    x1, _y1, x2, y2 = box_n
    return point_in_poly((x1 + x2) / 2.0, y2, zone.points)


def paint_masks(rgb: np.ndarray, zones: list[Zone]) -> np.ndarray:
    """A copy of the frame with every `ignore` polygon filled black (the input is not changed). No ignore zones: the input."""
    masks = [z for z in zones if z.kind == "ignore"]
    if not masks:
        return rgb
    import cv2
    out = rgb.copy()
    h, w = out.shape[:2]
    for z in masks:
        poly = np.array([[round(x * (w - 1)), round(y * (h - 1))] for x, y in z.points], dtype=np.int32)
        cv2.fillPoly(out, [poly], (0, 0, 0))
    return out


@dataclass
class _State:
    inside: bool = False
    pending: int = 0
    since: float | None = None


class ZoneWatch:
    """Enter / exit events per (zone, person key) from boxes, with `confirm` repeated readings before a flip."""

    def __init__(self, confirm: int = 2) -> None:
        self.confirm = max(1, int(confirm))
        self.state: dict[tuple[str, str], _State] = {}

    def update(self, zones: list[Zone], people: list[dict], w: int, h: int, t: float) -> list[dict]:
        """`people`: [{"key": "P1" or track id, "box": [x1, y1, x2, y2] in pixels}]. -> events
        [{"type": "zone_enter"|"zone_exit", "zone", "person", "t", "dwell_s"?}]. A person missing from `people` reads as outside."""
        out = []
        seen = set()
        for z in zones:
            if z.kind != "zone":
                continue
            for p in people:
                key = str(p["key"])
                seen.add((z.name, key))
                out.extend(self._step(z.name, key, inside(z, norm_box(p["box"], w, h)), t))
        for zk in list(self.state):
            if zk not in seen:
                out.extend(self._step(zk[0], zk[1], False, t))
        return out

    def _step(self, zone: str, key: str, now_in: bool, t: float) -> list[dict]:
        st = self.state.setdefault((zone, key), _State())
        if now_in == st.inside:
            st.pending = 0
            return []
        st.pending += 1
        if st.pending < self.confirm:
            return []
        st.pending = 0
        st.inside = now_in
        if now_in:
            st.since = t
            return [{"type": "zone_enter", "zone": zone, "person": key, "t": t}]
        dwell = None if st.since is None else t - st.since
        st.since = None
        return [{"type": "zone_exit", "zone": zone, "person": key, "t": t, "dwell_s": dwell}]

    def dwell(self, zone: str, key: str | None, t: float) -> float:
        """Seconds the person (or anyone, key None: the longest) has been inside the zone at `t`; 0 when outside."""
        best = 0.0
        for (zn, k), st in self.state.items():
            if zn == zone and (key is None or k == key) and st.inside and st.since is not None:
                best = max(best, t - st.since)
        return best

    def occupied(self, zone: str) -> bool:
        return any(st.inside for (zn, _k), st in self.state.items() if zn == zone)


ZONE_RULE = re.compile(
    r"\b(?P<verb>enters?|entered|entering|goes? into|walks? into|comes? into|leaves?|left|leaving|exits?|exited|exiting|"
    r"gets? out of|is in|is inside|stays? in|stays? inside|is at|in|inside)\s+(?:the\s+)?(?P<name>[a-z0-9 _-]{1,32}?)\s+(?:zone|area)\b",
    re.IGNORECASE,
)


def parse_zone_rule(text: str) -> tuple[str, str] | None:
    """("enter" | "exit" | "inside", zone name) when the text names a zone, else None."""
    m = ZONE_RULE.search(text or "")
    if not m:
        return None
    v = m.group("verb").lower()
    if v.startswith(("ent", "go", "walk", "come")):
        kind = "enter"
    elif v.startswith(("leav", "left", "exit", "get")):
        kind = "exit"
    else:
        kind = "inside"
    return kind, " ".join(m.group("name").lower().split())


class ZoneStore:
    """The zones of each camera, as JSON under the history root (normalised polygons and names only; no image data)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.by_cam: dict[str, list[Zone]] = {}
        if self.path is not None and self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.by_cam = {c: [Zone(**z) for z in zs] for c, zs in raw.items()}
            except (OSError, ValueError, TypeError):
                self.by_cam = {}

    def get(self, cam: str = "") -> list[Zone]:
        with self.lock:
            return list(self.by_cam.get(cam, []))

    def set(self, cam: str, zones: list[dict]) -> list[Zone]:
        made = [Zone(**z) for z in zones]
        if len(made) > MAX_ZONES:
            raise ValueError(f"at most {MAX_ZONES} zones per camera")
        names = [z.name for z in made]
        if len(names) != len(set(names)):
            raise ValueError("zone names must be unique")
        with self.lock:
            self.by_cam[cam] = made
            self._save()
        return made

    def _save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({c: [asdict(z) for z in zs] for c, zs in self.by_cam.items()}), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass


@dataclass
class ZoneRule:
    """A tracker rule on a zone: `kind` enter / exit / inside, `hold_s` for "in the zone for 5 min"."""
    zone: str
    kind: str
    hold_s: float = 0.0
    person: str | None = None          # a P<n> scope, None = anyone
    fired: set = field(default_factory=set)

    def check(self, events: list[dict], watch: ZoneWatch, t: float) -> list[dict]:
        """The firings of this rule at `t` given the zone events of this frame."""
        out = []
        mine = [e for e in events if e["zone"] == self.zone and (self.person is None or e["person"] == self.person)]
        if self.kind == "enter":
            out = [e for e in mine if e["type"] == "zone_enter" and self.hold_s <= 0]
        elif self.kind == "exit":
            out = [e for e in mine if e["type"] == "zone_exit"]
        if self.kind == "inside" or (self.kind == "enter" and self.hold_s > 0):
            for e in mine:
                if e["type"] == "zone_exit":
                    self.fired.discard(e["person"])
            for (zn, k), st in watch.state.items():
                if zn != self.zone or not st.inside or st.since is None or (self.person is not None and k != self.person):
                    continue
                if t - st.since >= self.hold_s and k not in self.fired:
                    self.fired.add(k)
                    out.append({"type": "zone_inside", "zone": zn, "person": k, "t": t, "dwell_s": t - st.since})
        return out
