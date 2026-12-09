"""T252: the held audit-C items (docs/AUDIT_C_T240.md section 2), each behind its own switch, all off by default.

Every switch is an environment variable read here and nowhere else (`from_env`); an unknown value is an error. The live server and
`scripts/modal_live.py` pass the environment through, so a GPU arm turns one on with `LV_C<n>_...=<value>` on the deploy command.
Nothing here changes behaviour while every switch is off; docs/HELD_ARMS_T252.md has the arms that decide adoption.
T266 (Decision 50, M164): C-47 is on by default (`DEFAULT`); `LV_C47_SAM_NO_LOCK=0` restores the lock. The others stay off.

- C-2  `LV_C2_UNNAMED` (0/1): a scene ("someone") rule whose judge names none of the selected people is still sent, without a name,
       when people who are not selected are in view. The cheaper of the audit's two variants (asking the judge about every person
       in view costs one judge call per extra person); the "ask everyone" variant is not built.
- C-6  `LV_C6_QUIET_S` (seconds, 0 = off; the audit's example is 60): after a rule's alert, another alert of the same rule within
       this many seconds is not sent as an alert; an `alert_quiet` event ("still happening", shown, not spoken) is emitted instead.
- C-9  `LV_C9_GAP_REARM` (0/1): a person rule is re-armed when the gap since its previous check is longer than the event gap
       (the person was away), so a person who comes back already doing it alerts again.
- C-14 `LV_C14_TWO_CHECKS` (0/1): a person rule alerts on the second check in a row at or above the threshold, not on one.
- C-15 `LV_C15_EVENT_BY_PERSON` (0/1): the one ongoing event of a scene rule is keyed by the rule and the people the attribution
       named, so a second person's event is not hidden by the first one's.
- C-44 `LV_C44_ADAPTIVE` (0/1): the person-check period follows the GPU share the checks need:
       max(C44_FLOOR_S, groups x C44_STEP_S / C44_SHARE), never longer than `--person-check-s`.
- C-47 `LV_C47_SAM_NO_LOCK` (0/1): SAM steps without the model lock (as the tracker does). The cheaper of the two variants (the
       TensorRT SAM image encoder on the L40S is the other, not built here).
- C-49 `LV_C49_SEP_WAIT_S` (seconds, 0 = off; the audit's value is 1.0): when people are added or removed while boxes overlap
       (IoU >= C49_IOU_MAX), the SAM group keeps stepping the people it has for up to this long, waiting for the boxes to separate,
       before it restarts everyone from boxes.

The three speed changes built earlier stay where they are: C-42 `LV_ATTRIB_GAP_CROPS` (scripts/modal_vjlm_confirm.py), C-45
`LV_DECODE_ONCE` (scripts/run_watch.py `--decode-once`), C-69 `LV_PARALLEL_START` (scripts/modal_live.py).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

C44_STEP_S = 0.087       # a person check's judge time, p50 (audit C-44, session of 24 Nov)
C44_SHARE = 0.25         # the share of the GPU lock the person checks may take
C44_FLOOR_S = 1.0        # never more often than once a second
C49_IOU_MAX = 0.1        # boxes count as separated below this IoU

FLAGS = ("LV_C2_UNNAMED", "LV_C9_GAP_REARM", "LV_C14_TWO_CHECKS", "LV_C15_EVENT_BY_PERSON", "LV_C44_ADAPTIVE", "LV_C47_SAM_NO_LOCK")
SECONDS = ("LV_C6_QUIET_S", "LV_C49_SEP_WAIT_S")
ALL = FLAGS + SECONDS


@dataclass(frozen=True)
class Held:
    c2_unnamed: bool = False          # T346 req 5: keep False until paired GPU run measures the arm
    c6_quiet_s: float = 0.0
    c9_gap_rearm: bool = False
    c14_two_checks: bool = False
    c15_event_by_person: bool = False
    c44_adaptive: bool = False
    c47_sam_no_lock: bool = False
    c49_sep_wait_s: float = 0.0

    def on(self) -> list[str]:
        """The names of the switches that are on (for the start-up log line)."""
        vals = [self.c2_unnamed, self.c9_gap_rearm, self.c14_two_checks, self.c15_event_by_person, self.c44_adaptive,
                self.c47_sam_no_lock, self.c6_quiet_s > 0, self.c49_sep_wait_s > 0]
        return [n for n, v in zip(ALL, vals, strict=True) if v]


OFF = Held()


DEFAULT = Held(c47_sam_no_lock=True)      # T266 (Decision 50, M164): C-47 is on unless LV_C47_SAM_NO_LOCK=0; OFF stays the all-off control


def _flag(name: str, v: str | None, default: bool = False) -> bool:
    if v is None or v == "":
        return default
    if v not in ("0", "1"):
        raise ValueError(f"{name} {v!r}: must be 0 or 1")
    return v == "1"


def _seconds(name: str, v: str | None) -> float:
    if v is None or v == "":
        return 0.0
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"{name} {v!r}: must be a number of seconds (0 = off)") from None
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} {v!r}: must be a number of seconds >= 0 (0 = off)")
    return x


def from_env(env=None) -> Held:
    """The switches of `env` (default os.environ). Unset or empty = the switch's default (`DEFAULT`: off, except C-47 on since T266);
    anything but 0 / 1 (flags) or seconds >= 0 is an error."""
    e = os.environ if env is None else env
    return Held(c2_unnamed=_flag("LV_C2_UNNAMED", e.get("LV_C2_UNNAMED")),
                c6_quiet_s=_seconds("LV_C6_QUIET_S", e.get("LV_C6_QUIET_S")),
                c9_gap_rearm=_flag("LV_C9_GAP_REARM", e.get("LV_C9_GAP_REARM")),
                c14_two_checks=_flag("LV_C14_TWO_CHECKS", e.get("LV_C14_TWO_CHECKS")),
                c15_event_by_person=_flag("LV_C15_EVENT_BY_PERSON", e.get("LV_C15_EVENT_BY_PERSON")),
                c44_adaptive=_flag("LV_C44_ADAPTIVE", e.get("LV_C44_ADAPTIVE")),
                c47_sam_no_lock=_flag("LV_C47_SAM_NO_LOCK", e.get("LV_C47_SAM_NO_LOCK"), DEFAULT.c47_sam_no_lock),
                c49_sep_wait_s=_seconds("LV_C49_SEP_WAIT_S", e.get("LV_C49_SEP_WAIT_S")))


def check_period(groups: int, base_s: float, step_s: float = C44_STEP_S, share: float = C44_SHARE,
                 floor_s: float = C44_FLOOR_S) -> float:
    """C-44: seconds between two periodic person checks for `groups` (person, phrase) pairs: the GPU share rule, between the floor
    and the fixed period `base_s` (1.0 s for up to two pairs at the defaults, `base_s` once the share needs it)."""
    return min(float(base_s), max(floor_s, groups * step_s / share))


def event_key(label: str, people) -> str:
    """C-15: the event key of a scene rule's alert that names `people` (the attribution's list); the label alone without names."""
    names = sorted({str(p) for p in people or ()})
    return label if not names else f"{label} [{','.join(names)}]"


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def separated(boxes, iou_max: float = C49_IOU_MAX) -> bool:
    """C-49: True when no two of `boxes` ([x0, y0, x1, y1] each) overlap with IoU >= `iou_max`."""
    bs = [[float(v) for v in b] for b in boxes if b is not None]
    return all(_iou(bs[i], bs[j]) < iou_max for i in range(len(bs)) for j in range(i + 1, len(bs)))
