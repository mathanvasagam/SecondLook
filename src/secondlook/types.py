"""Shared data types (blueprint 7.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels, image coordinates


@dataclass(frozen=True)
class Frame:
    idx: int
    t_ms: int
    rgb: np.ndarray  # uint8 [H, W, 3], C-contiguous RGB


@dataclass
class Hand:
    lm: np.ndarray  # float32 [21, 3]: x, y (0..1 of width/height), z
    side: str  # 'Left' | 'Right' (the subject's hands, not the viewer's)
    score: float


@dataclass
class PoseHands:
    frame_idx: int
    t_ms: int
    pose: np.ndarray | None  # float32 [33, 5]: x, y (0..1), z, visibility, presence; None if no person
    hands: list[Hand] = field(default_factory=list)
