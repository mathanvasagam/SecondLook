"""T301: who did it, from the proposer's own box (Qwen3-VL 2D grounding).

On a fired alert the watch loop asks the proposer once "Locate the person who <phrase>. Output bbox_2d in JSON; [] if nobody" on the newest
frame(s) of the window, scales the answer from Qwen3-VL's 0-1000 grid to the frame's pixels, and matches it to the tracker boxes of that
frame by IoU. The alert then carries `who_box` / `who_label` (the label: a selected person's name, else "track <id>"). The gate arm
(LV_GROUND_GATE=1, off by default) lets a per-person alert out only when the grounded box matches the selected person; scene alerts are
never vetoed by it.

Answer format (Qwen3-VL cookbook `cookbooks/2d_grounding.ipynb`, read 27 Nov 2026 through a fetch agent; the prompt cells could not be
read, so the prompt is the ticket's): a JSON list of {"bbox_2d": [x1, y1, x2, y2], "label": ...}, coordinates relative 0-1000, converted
with `v / 1000 * width` (x) and `v / 1000 * height` (y) of the image, reversed corners swapped; no system prompt. T286 / M183 found no
coordinate offset on vLLM 0.34.0 (greedy near-ties only).

Every switch is an environment variable read here and nowhere else (`from_env`); a bad value is an error:
  LV_GROUND        0 (default) = no call (as before T301); 1 = the call runs on fired alerts and the alert carries who_box / who_label.
                   Off by default: the call sits before the alert leaves and its latency on the live 4B is not measured yet.
  LV_GROUND_GATE   0 (default) / 1 = the gate arm (implies the call)
  LV_GROUND_IOU    IoU a grounded box needs with a tracker box to name that person (default 0.3)
  LV_GROUND_FRAMES newest frames given to the model, 1 (default, the cookbook's single image) or 2
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

GRID = 1000.0          # Qwen3-VL boxes are on a 0-1000 grid of the image (cookbook)
IOU_THR = 0.3
N_FRAMES = 1
MAX_BOXES = 4          # the schema allows at most this many boxes (bounds the answer length)
MAX_TOKENS = 128       # about 25 tokens per box with its label
MATCH_IOU_EVAL = 0.5   # the eval's GT match (scripts/ava_person_eval.py), not used by the loop

# statuses of one grounding call (the `ground` event's `status`)
OK, EMPTY, MALFORMED, ERROR, NO_FRAME, NO_SIZE = "ok", "empty", "malformed", "error", "no_frame", "no_size"

SCHEMA = {
    "type": "array",
    "maxItems": MAX_BOXES,
    "items": {
        "type": "object",
        "properties": {
            "bbox_2d": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": int(GRID)},
                        "minItems": 4, "maxItems": 4},
            "label": {"type": "string"},
        },
        "required": ["bbox_2d", "label"],
        "additionalProperties": False,
    },
}


class GroundParseError(ValueError):
    """The answer is not a JSON list of boxes (the alert is not changed)."""


@dataclass(frozen=True)
class GroundCfg:
    label: bool = True
    gate: bool = False
    iou: float = IOU_THR
    frames: int = N_FRAMES

    @property
    def on(self) -> bool:
        return self.label or self.gate


OFF = GroundCfg(label=False, gate=False)


def _flag(name: str, v: str | None, default: bool) -> bool:
    if v is None or v == "":
        return default
    if v not in ("0", "1"):
        raise ValueError(f"{name} is 0 or 1, not {v!r}")
    return v == "1"


def from_env(env=None) -> GroundCfg:
    e = os.environ if env is None else env
    iou_s = e.get("LV_GROUND_IOU") or ""
    try:
        thr = float(iou_s) if iou_s else IOU_THR
    except ValueError as err:
        raise ValueError(f"LV_GROUND_IOU is a number in (0, 1], not {iou_s!r}") from err
    if not 0.0 < thr <= 1.0:
        raise ValueError(f"LV_GROUND_IOU is a number in (0, 1], not {iou_s!r}")
    n_s = e.get("LV_GROUND_FRAMES") or ""
    if n_s not in ("", "1", "2"):
        raise ValueError(f"LV_GROUND_FRAMES is 1 or 2, not {n_s!r}")
    return GroundCfg(label=_flag("LV_GROUND", e.get("LV_GROUND"), False), gate=_flag("LV_GROUND_GATE", e.get("LV_GROUND_GATE"), False),
                     iou=thr, frames=int(n_s) if n_s else N_FRAMES)


def prompt(phrase: str, n_frames: int = 1) -> str:
    """The ticket's prompt; `phrase` is the rule's action phrase ("is opening a door"). With two frames the box is asked in the last one."""
    p = phrase.strip().rstrip("?.").strip()
    where = " in the last image" if n_frames > 1 else ""
    return f"Locate the person who {p}{where}. Output bbox_2d in JSON; [] if nobody."


def parse(text: str) -> list[list[float]]:
    """0-1000 boxes [x1, y1, x2, y2] of a grounding answer; [] for an empty list. A ```json fence is allowed (the cookbook's form);
    anything else that is not a list of {"bbox_2d": 4 numbers} raises GroundParseError."""
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except ValueError as e:
        raise GroundParseError(f"not JSON: {s[:80]!r}") from e
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list):
        raise GroundParseError(f"not a list: {s[:80]!r}")
    out = []
    for it in obj:
        b = it.get("bbox_2d") if isinstance(it, dict) else None
        if not isinstance(b, list) or len(b) != 4 or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in b):
            raise GroundParseError(f"an item without 4 bbox_2d numbers: {str(it)[:80]!r}")
        out.append([float(v) for v in b])
    return out


def to_pixels(box: list[float], w: float, h: float) -> list[float]:
    """A 0-1000 box -> pixels of a w x h frame (the cookbook's scaling), clipped to the grid, reversed corners swapped."""
    x1, y1, x2, y2 = (min(max(float(v), 0.0), GRID) for v in box)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [x1 / GRID * w, y1 / GRID * h, x2 / GRID * w, y2 / GRID * h]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(boxes_px: list[list[float]], people: dict, thr: float = IOU_THR) -> dict:
    """Grounded pixel boxes against {label: tracker box}. -> {"who_box", "who_label", "iou", "matched"}: the (box, person) pair with the
    highest IoU names the person when it is >= thr (`who_box` = that box; with no match the first box and who_label None);
    `matched` = every person some box matches at >= thr (its own best person)."""
    best = (0.0, None, None)
    matched = set()
    for b in boxes_px:
        cand = max(((iou(b, pb), lb) for lb, pb in people.items() if pb is not None), default=(0.0, None))
        if cand[1] is not None and cand[0] >= thr:
            matched.add(cand[1])
        if cand[1] is not None and cand[0] > best[0]:
            best = (cand[0], cand[1], b)
    if best[1] is not None and best[0] >= thr:
        return {"who_box": [round(v, 1) for v in best[2]], "who_label": best[1], "iou": round(best[0], 4), "matched": sorted(matched)}
    return {"who_box": [round(v, 1) for v in boxes_px[0]] if boxes_px else None, "who_label": None,
            "iou": round(best[0], 4), "matched": sorted(matched)}


def gate_pass(scope: str | None, status: str, matched) -> bool:
    """The gate arm: a scene alert (scope None) always passes; a per-person alert passes when the answer could not be used (malformed,
    error, no frame or size: no alert change) or when some box matches the selected person; an empty answer or a box on someone else
    vetoes it."""
    if scope is None or status not in (OK, EMPTY):
        return True
    return scope in set(matched)
