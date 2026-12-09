"""Charades test replay (T19): causal windows over cached features, scored against class-name text embeddings.

Everything outside `video_scores` is numpy. A positive frame for class c has `start_s*1000 <= pts_ms < end_s*1000`
for some interval of c (start inclusive, end exclusive). Nothing here is fitted on the test split.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

# ------------------------------------------------------------------ labels


def positives(pts_ms, labels, class_index: dict, n_classes: int) -> np.ndarray:
    """[T, C] bool. Interval rule: start_s*1000 <= pts_ms < end_s*1000."""
    pts = np.asarray(pts_ms, dtype=np.float64)
    pos = np.zeros((len(pts), n_classes), dtype=bool)
    for lab in labels or []:
        c = class_index.get(lab["class_id"])
        if c is None:
            continue
        pos[:, c] |= (pts >= lab["start_s"] * 1000.0) & (pts < lab["end_s"] * 1000.0)
    return pos


# ------------------------------------------------------------------ metrics


def _groups(sorted_scores: np.ndarray) -> np.ndarray:
    if len(sorted_scores) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(sorted_scores[1:] != sorted_scores[:-1])]).astype(np.int64)


def auroc(score, pos, w=None) -> float:
    """Mann-Whitney AUROC, ties count 1/2, optional non-negative frame weights. NaN if a class is missing."""
    score = np.asarray(score, dtype=np.float64)
    pos = np.asarray(pos, dtype=bool)
    w = np.ones(len(score)) if w is None else np.asarray(w, dtype=np.float64)
    order = np.argsort(score, kind="stable")
    s, p, ww = score[order], pos[order], w[order]
    g = _groups(s)
    ng = int(g[-1]) + 1 if len(g) else 0
    wp = np.bincount(g, weights=ww * p, minlength=ng)
    wn = np.bincount(g, weights=ww * ~p, minlength=ng)
    P, N = wp.sum(), wn.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (P * N))


def average_precision(score, pos, w=None, order=None) -> float:
    """AP = mean over positives of precision at that positive's rank (descending score, stable order for ties).

    `w` are frame multiplicities (bootstrap); `order` an optional precomputed descending order."""
    score = np.asarray(score, dtype=np.float64)
    pos = np.asarray(pos, dtype=bool)
    w = np.ones(len(score)) if w is None else np.asarray(w, dtype=np.float64)
    if order is None:
        order = np.argsort(-score, kind="stable")
    p, ww = pos[order], w[order]
    tp = np.cumsum(ww * p)
    n = np.cumsum(ww)
    total = tp[-1] if len(tp) else 0.0
    if total <= 0:
        return float("nan")
    return float((ww * p * tp / np.maximum(n, 1e-12)).sum() / total)


def two_afc(score_x, score_y, pos_x, pos_y) -> tuple[float, int]:
    """Share of frames positive for X and not Y with score_x > score_y (strict), and that frame count."""
    sel = np.asarray(pos_x, dtype=bool) & ~np.asarray(pos_y, dtype=bool)
    n = int(sel.sum())
    if n == 0:
        return float("nan"), 0
    return float((np.asarray(score_x)[sel] > np.asarray(score_y)[sel]).mean()), n


# ------------------------------------------------------------------ causal replay


def build_windows(feat: np.ndarray, W: int, lo: int, hi: int, reverse: bool = False):
    """Windows for frames lo..hi-1: seq [n, W, V, D], mask [n, W]. Window t holds frames t-W+1..t (never later);
    positions before frame 0 are masked. `reverse` flips the order inside every window."""
    _, V, D = feat.shape
    n = hi - lo
    seq = np.zeros((n, W, V, D), dtype=np.float32)
    mask = np.zeros((n, W), dtype=bool)
    for i, t in enumerate(range(lo, hi)):
        a = max(0, t - W + 1)
        k = t + 1 - a
        seq[i, W - k:] = feat[a:t + 1]
        mask[i, W - k:] = True
    if reverse:
        seq, mask = seq[:, ::-1].copy(), mask[:, ::-1].copy()
    return seq, mask


def video_scores(head, feat: np.ndarray, text: np.ndarray, W: int, cols=None, reverse=False, chunk: int = 32):
    """Cosine(z_t, text) for every kept frame t: [T, C] float32 (C = len(cols) if cols is given)."""
    import torch
    T = feat.shape[0]
    tx = torch.from_numpy(np.ascontiguousarray(text if cols is None else text[cols])).float()
    out = np.zeros((T, tx.shape[0]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, T, chunk):
            hi = min(T, lo + chunk)
            seq, mask = build_windows(feat, W, lo, hi, reverse)
            z = head(torch.from_numpy(seq), torch.from_numpy(mask))["z"].float()
            out[lo:hi] = (z @ tx.T).numpy()
    return out


# ------------------------------------------------------------------ evaluation


def map_by_split(ap_c: dict, held_cols) -> dict:
    """Mean of the per-class APs (dict col -> AP, only classes with a positive) outside / inside `held_cols`."""
    held = set(held_cols)
    seen = [v for c, v in ap_c.items() if c not in held]
    out = [v for c, v in ap_c.items() if c in held]
    return {"mAP_seen": float(np.mean(seen)) if seen else float("nan"), "mAP_seen_classes": len(seen),
            "mAP_heldout": float(np.mean(out)) if out else float("nan"), "mAP_heldout_classes": len(out)}


def evaluate(S: np.ndarray, P: np.ndarray, vid: np.ndarray, pairs: dict, class_index: dict, names: list[str],
             rev: np.ndarray | None = None, rev_cols: list[int] | None = None, n_boot: int = 100, seed: int = 0,
             exact_reverse: bool = False, held_out_ids=None) -> dict:
    """S [N, C] scores, P [N, C] positives, vid [N] video index per frame.

    rev: scores for the reversed windows restricted to columns rev_cols (None: skip task d)."""
    N, C = S.shape
    ci = class_index
    has_pos = [c for c in range(C) if P[:, c].any()]
    ap_c = {c: average_precision(S[:, c], P[:, c]) for c in has_pos}
    res: dict = {"frames": int(N), "videos": int(vid.max()) + 1 if N else 0,
                 "mAP": float(np.mean(list(ap_c.values()))), "mAP_classes": len(has_pos),
                 "ap_per_class": {names[c]: ap_c[c] for c in has_pos}}
    held = heldout_ids() if held_out_ids is None else held_out_ids
    res.update(map_by_split(ap_c, [ci[h] for h in held if h in ci]))
    ss = [ci[x["id"]] for x in pairs["secondlook12"]]
    au = {names[c]: auroc(S[:, c], P[:, c]) for c in ss}
    res["secondlook12_auroc"] = au
    res["secondlook12_mean_auroc"] = float(np.nanmean(list(au.values())))
    fam = {}
    for f, members in pairs["confusable_families"].items():
        rows = []
        for x in members:
            for y in members:
                if x["id"] == y["id"]:
                    continue
                cx, cy = ci[x["id"]], ci[y["id"]]
                acc, n = two_afc(S[:, cx], S[:, cy], P[:, cx], P[:, cy])
                rows.append({"x": x["name"], "y": y["name"], "twoafc": acc, "frames": n})
        fam[f] = rows
    res["confusable"] = fam
    allacc = [r["twoafc"] for rows in fam.values() for r in rows if r["frames"] > 0]
    res["confusable_mean_twoafc"] = float(np.mean(allacc)) if allacc else float("nan")
    if rev is not None:
        rc = {c: j for j, c in enumerate(rev_cols)}
        drows = []
        for d in pairs["direction_pairs"]:
            f, b = ci[d["forward"]["id"]], ci[d["backward"]["id"]]
            row = {"object": d["object"], "forward": d["forward"]["name"], "backward": d["backward"]["name"]}
            for tag, (x, y) in {"fwd": (f, b), "bwd": (b, f)}.items():
                a1, n1 = two_afc(S[:, x], S[:, y], P[:, x], P[:, y])
                a2, _ = two_afc(rev[:, rc[x]], rev[:, rc[y]], P[:, x], P[:, y])
                row[tag] = {"twoafc": a1, "twoafc_reversed": a2, "frames": n1}
            drows.append(row)
        res["direction"] = drows
        if exact_reverse:
            full = np.array([S[:, c] for c in rev_cols]).T
            res["reverse_max_abs_score_diff"] = float(np.abs(full - rev).max())
    none = ~P.any(axis=1)
    res["unlabelled_share"] = float(none.mean()) if N else float("nan")
    if none.any():
        top = np.bincount(S[none].argmax(axis=1), minlength=C)
        k = np.argsort(-top, kind="stable")[:5]
        res["unlabelled_top1"] = [{"class": names[i], "share": float(top[i] / none.sum())} for i in k]
    else:
        res["unlabelled_top1"] = []
    res.update(bootstrap(S, P, vid, has_pos, ss, n_boot, seed))
    return res


def bootstrap(S, P, vid, has_pos, ss, n_boot: int, seed: int) -> dict:
    """95% intervals (percentile) over videos for mAP and the mean SecondLook-12 AUROC."""
    nv = int(vid.max()) + 1
    rng = np.random.default_rng(seed)
    orders = {c: np.argsort(-S[:, c].astype(np.float64), kind="stable") for c in has_pos}
    maps, aus = [], []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, nv, nv), minlength=nv).astype(np.float64)
        w = counts[vid]
        a = [average_precision(S[:, c], P[:, c], w, orders[c]) for c in has_pos]
        maps.append(np.nanmean(a))
        aus.append(np.nanmean([auroc(S[:, c], P[:, c], w) for c in ss]))
    def q(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {"mAP_ci95": q(maps), "secondlook12_mean_auroc_ci95": q(aus), "bootstrap": {"n": n_boot, "seed": seed}}


# ------------------------------------------------------------------ io


def load_texts(npy: str | pathlib.Path, js: str | pathlib.Path):
    text = np.load(npy).astype(np.float32)
    meta = json.loads(pathlib.Path(js).read_text())
    digest = hashlib.sha256(pathlib.Path(npy).read_bytes()).hexdigest()
    return text, meta, digest


def heldout_ids(path: str | pathlib.Path | None = None) -> list[str]:
    p = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parents[3] / "assets/manifests/heldout_classes.json"
    return list(json.loads(p.read_text())["held_out"])


def make_head(name: str):
    if name == "frame_mean":
        from secondlook.stream.head import FrameMeanHead
        return FrameMeanHead()
    if name.startswith("timing:"):
        import torch

        from secondlook.stream.head import TimingHead
        ck = torch.load(name[len("timing:"):], map_location="cpu", weights_only=True)
        head = TimingHead(**ck["head_args"])
        head.load_state_dict(ck["state"])
        return head.eval()
    raise ValueError(f"unknown head {name!r}; use frame_mean or timing:<checkpoint.pt>")


def run(shard_paths, head, text, ids, names, pairs, windows=(16, 64), n_boot=100, seed=0,
        id_filter: set | None = None) -> dict:
    """Replay every video in the shards for every window length; returns {W: result}."""
    from secondlook.train.shards import read_shards
    ci = {i: k for k, i in enumerate(ids)}
    pair_cols = sorted({ci[d[k]["id"]] for d in pairs["direction_pairs"] for k in ("forward", "backward")})
    vids = []
    for v in read_shards(shard_paths):
        if id_filter is not None and v["key"] not in id_filter:
            continue
        vids.append((v["key"], v["feat"], v["meta"]))
    out = {}
    exact = type(head).__name__ == "FrameMeanHead"
    for W in windows:
        Ss, Ps, Vs, Rs = [], [], [], []
        for k, (key, feat, meta) in enumerate(vids):
            s = video_scores(head, feat, text, W)
            Ss.append(s)
            Rs.append(video_scores(head, feat, text, W, cols=pair_cols, reverse=True))
            Ps.append(positives(meta["pts_ms"], meta.get("labels"), ci, len(ids)))
            Vs.append(np.full(len(s), k, dtype=np.int64))
        S, P, V, R = (np.concatenate(x) for x in (Ss, Ps, Vs, Rs))
        r = evaluate(S, P, V, pairs, ci, names, rev=R, rev_cols=pair_cols, n_boot=n_boot, seed=seed,
                     exact_reverse=exact)
        if exact:
            assert r["reverse_max_abs_score_diff"] < 1e-4, "frame mean must not depend on frame order"
            r["reverse_identical"] = True
        r["W"] = W
        out[W] = r
    return {"windows": out, "video_ids": [v[0] for v in vids]}


def to_markdown(res: dict, head: str, text_hash: str) -> str:
    L = [f"# Charades test replay: head={head}, text sha256={text_hash[:16]}", "",
         "Per-frame metrics over all kept frames, raw cosine, nothing fitted on test. 95% CI: bootstrap over videos.",
         "",
         ("| W | frames | videos | mAP (classes) | mAP 95% CI | SecondLook-12 AUROC | AUROC 95% CI | "
          "confusable 2AFC | unlabelled share |"),
         "|---|---|---|---|---|---|---|---|---|"]
    for W, r in res["windows"].items():
        L.append(f"| {W} | {r['frames']} | {r['videos']} | {r['mAP']:.4f} ({r['mAP_classes']}) | "
                 f"{r['mAP_ci95'][0]:.4f}-{r['mAP_ci95'][1]:.4f} | {r['secondlook12_mean_auroc']:.4f} | "
                 f"{r['secondlook12_mean_auroc_ci95'][0]:.4f}-{r['secondlook12_mean_auroc_ci95'][1]:.4f} | "
                 f"{r['confusable_mean_twoafc']:.4f} | {r['unlabelled_share']:.3f} |")
    L += ["", "| W | mAP seen (classes) | mAP held-out (classes) |", "|---|---|---|"]
    for W, r in res["windows"].items():
        L.append(f"| {W} | {r['mAP_seen']:.4f} ({r['mAP_seen_classes']}) | "
                 f"{r['mAP_heldout']:.4f} ({r['mAP_heldout_classes']}) |")
    for W, r in res["windows"].items():
        L += ["", f"## W={W}: direction pairs (2AFC; reversed = window frames in reversed order)", "",
              "| object | forward vs backward | frames | reversed | backward vs forward | frames | reversed |",
              "|---|---|---|---|---|---|---|"]
        for d in r["direction"]:
            f, b = d["fwd"], d["bwd"]
            L.append(f"| {d['object']} | {f['twoafc']:.3f} | {f['frames']} | {f['twoafc_reversed']:.3f} | "
                     f"{b['twoafc']:.3f} | {b['frames']} | {b['twoafc_reversed']:.3f} |")
        if r.get("reverse_identical"):
            L.append(f"\nFrame mean: reversed windows give identical scores (max abs diff "
                     f"{r['reverse_max_abs_score_diff']:.2e}); asserted.")
        L += ["", f"## W={W}: SecondLook-12 AUROC per class", ""]
        L += [f"- {k}: {v:.4f}" for k, v in r["secondlook12_auroc"].items()]
        L += ["", f"## W={W}: top-1 class on frames with no annotated action (weak: Charades is not exhaustive)", ""]
        L += [f"- {t['class']}: {t['share']:.3f}" for t in r["unlabelled_top1"]]
    return "\n".join(L) + "\n"
