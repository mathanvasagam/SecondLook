"""T85: is P1 (from `run_watch.py --focus-trace`) still the dancer the user picked? Scores a trace against MOT ground truth.

  python-ml scripts/focus_id_eval.py --gt data/dancetrack/0004_gt.txt --frame0 101 --scale 0.5 --seed-from-gt 3
  python-ml scripts/focus_id_eval.py --gt data/dancetrack/0004_gt.txt --list-ids
  python-ml scripts/focus_id_eval.py --trace T.jsonl --gt data/dancetrack/0004_gt.txt --seed-gt-id 3 --scale 0.5 --frame0 101 --step 2

Video frame k is GT frame frame0 + step * k; GT boxes are multiplied by --scale. The box scored is the one used for P1 in the row (tracker, or box_src "sam" when SAM filled a tracker gap); sam_filled = fraction of rows
with a SAM box. A trace row is CORRECT when P1's box has IoU >= 0.5
with the seeded dancer and that dancer is the GT box it overlaps best; LOST (tracker_gap, or unbound when the row says P1 is lost) when it has no box; otherwise WRONG (a box on someone else
or on nobody). A relink is judged by the row it happens on: right when that row is correct.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

IOU_OK = 0.5


def iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(text: str) -> dict[int, dict[int, list[float]]]:
    """MOT lines 'frame,id,x,y,w,h,...' -> {frame: {id: [x1,y1,x2,y2]}} in the file's pixels."""
    gt: dict[int, dict[int, list[float]]] = defaultdict(dict)
    for line in text.splitlines():
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        f, i, x, y, w, h = int(float(p[0])), int(float(p[1])), *(float(v) for v in p[2:6])
        gt[f][i] = [x, y, x + w, y + h]
    return dict(gt)


def load_trace(text: str) -> list[dict]:
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def gt_box(gt, frame0: int, step: int, k: int, gid: int, scale: float):
    b = gt.get(frame0 + step * k, {}).get(gid)
    return None if b is None else [v * scale for v in b]


def judge(box, others: dict[int, list[float]], seed: int) -> str:
    """'correct' | 'wrong' | 'lost' for P1's box against the scaled GT boxes {id: box} of that frame."""
    if box is None:
        return "lost"
    best = max(others.items(), key=lambda kv: iou(box, kv[1]), default=None)
    if best is not None and best[0] == seed and iou(box, best[1]) >= IOU_OK:
        return "correct"
    return "wrong"


def evaluate(rows: list[dict], gt, seed: int, scale: float, frame0: int, step: int, n_frames: int | None = None,
             person: str = "P1") -> dict:
    """tracker_gap = P1 bound but the tracker had no box for its id in that frame (not an identity error);
    unbound = P1 lost / paused (row flag `lost`). missing = video frames with GT but no trace row."""
    header = next((r for r in rows if r.get("header")), {})
    rows = [r for r in rows if not r.get("header") and r.get("person", "P1") == person]      # T94: one row per person per frame
    n = {"correct": 0, "wrong": 0, "tracker_gap": 0, "unbound": 0}
    relinks_right = relinks_wrong = sam_rows = sam_correct = 0
    first_wrong = None
    for r in rows:
        k = int(r["frame"])
        frame = gt.get(frame0 + step * k)
        if frame is None:
            continue
        others = {i: [v * scale for v in b] for i, b in frame.items()}
        verdict = judge(r.get("box"), others, seed)
        if verdict == "lost":
            verdict = "unbound" if r.get("lost") else "tracker_gap"
        n[verdict] += 1
        if r.get("box_src") == "sam":      # T86: the box used for P1 in this row came from SAM, not the tracker
            sam_rows += 1
            sam_correct += verdict == "correct"
        if verdict == "wrong" and first_wrong is None:
            first_wrong = k
        if any(e in ("relink", "relinked") for e in r.get("events", [])):
            if verdict == "correct":
                relinks_right += 1
            else:
                relinks_wrong += 1
    total = sum(n.values())
    have = {int(r["frame"]) for r in rows}
    last = max(have, default=-1) if n_frames is None else n_frames - 1
    gt_frames = [k for k in range(last + 1) if (frame0 + step * k) in gt]
    missing = sum(k not in have for k in gt_frames)
    frac = {k: (v / total if total else 0.0) for k, v in n.items()}
    return {"frames": total, "correct": frac["correct"], "wrong": frac["wrong"],
            "tracker_gap": frac["tracker_gap"], "unbound": frac["unbound"], "gt_frames": len(gt_frames),
            "sam_filled": sam_rows / total if total else 0.0, "sam_filled_correct": sam_correct / sam_rows if sam_rows else None,
            "missing_rows": missing, "seed_iou": header.get("seed_iou"), "last_frame": max(have, default=None),
            "relinks": relinks_right + relinks_wrong, "relinks_right": relinks_right, "relinks_wrong": relinks_wrong,
            "first_wrong_frame": first_wrong}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--seed-gt-id", type=int)
    ap.add_argument("--seed-from-gt", type=int, metavar="N", help="print the --focus-box of GT dancer N at the first frame")
    ap.add_argument("--list-ids", action="store_true", help="print the GT dancer ids present at the first frame")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--frame0", type=int, default=101)
    ap.add_argument("--n-frames", type=int, help="video frames in the clip (default: up to the last trace row)")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--person", default="P1", help="T94: score this person's rows of the trace (Pn)")
    a = ap.parse_args()
    gt = load_gt(pathlib.Path(a.gt).read_text())
    if a.list_ids:
        print(" ".join(str(i) for i in sorted(gt.get(a.frame0, {}))))
        return
    if a.seed_from_gt is not None:
        b = gt_box(gt, a.frame0, a.step, 0, a.seed_from_gt, a.scale)
        if b is None:
            raise SystemExit(f"GT dancer {a.seed_from_gt} is not in frame {a.frame0}")
        print(",".join(f"{v:.1f}" for v in b))
        return
    if not a.trace or a.seed_gt_id is None:
        ap.error("--trace and --seed-gt-id are required to score")
    res = evaluate(load_trace(pathlib.Path(a.trace).read_text()), gt, a.seed_gt_id, a.scale, a.frame0, a.step, a.n_frames, a.person)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
