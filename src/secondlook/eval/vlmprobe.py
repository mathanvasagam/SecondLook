"""T33: zero-training probe of small pretrained VLMs on raw Charades frames.

Pure logic (item selection, frame times, option swapping, letter / yes-no scoring, metrics, time budget) lives here
and is unit-tested with fake logits. Everything that needs torch, transformers or a video file is imported lazily
inside `ModelRunner` and `grab_frames`, so the module imports with numpy and the standard library only.
"""
from __future__ import annotations

import csv
import functools
import io
import json
import math
import pathlib
import random
import re
import time

import numpy as np

from secondlook.eval.charades import auroc

SPAN_S = 4.0
MIN_T = 2.0                      # earliest item time (s): the window is mostly real video
LETTERS = "ABCDE"
TASK_ORDER = ("A", "C", "B", "E", "D", "S")
YES_WORDS = ("yes", "Yes", "YES", " yes", " Yes", " YES")
NO_WORDS = ("no", "No", "NO", " no", " No", " NO")
IDLE_QUESTIONS = ["opening a door", "drinking from a cup", "putting on shoes", "using a laptop", "eating",
                  "standing up", "picking something up", "talking on a phone"]
ANY_ACTION_Q = "Is a person performing any action other than sitting or standing still? Answer yes or no."
DESCRIBE_Q = "What is the person doing right now? Answer in a few words."
MIN_VIDEOS = 20


# ------------------------------------------------------------------ prompts and times

def phrase(name: str) -> str:
    """Class name as a verb phrase: 'Opening a door' -> 'opening a door'; 'Someone is eating' -> 'eating'."""
    s = name.strip()
    low = s.lower()
    for pre in ("someone is ", "someone "):
        if low.startswith(pre):
            return low[len(pre):]
    return low


def frame_times(t: float, n: int, span: float = SPAN_S) -> list[float]:
    """n times evenly spaced over [t - span, t] (the last is t), clipped at 0, rounded to 10 ms. Never after t."""
    if n < 2:
        return [round(float(t), 2)]
    out = [round(max(0.0, t - span + span * i / (n - 1)), 2) for i in range(n)]
    return [min(x, round(float(t), 2)) for x in out]


def prompt_ab(p1: str, p2: str) -> str:
    return (f"Which is the person doing in this clip? A) {p1} B) {p2}. Answer with A or B.")


def prompt_options(phrases: list[str]) -> str:
    opts = " ".join(f"{LETTERS[i]}) {p}" for i, p in enumerate(phrases))
    return f"Which is the person doing in this clip? {opts}. Answer with one letter."


def prompt_yesno(p: str) -> str:
    return f"Is the person {p} right now? Answer yes or no."


def frames_note(n: int, span: float = SPAN_S) -> str:
    return f"These are {n} frames from the last {span:g} seconds, in time order. "


def with_note(frames, prompt: str) -> str:
    """The text of one row: the task-A frame note plus the prompt, unless the prompt brings its own (T60 FullPrompt)."""
    return prompt if isinstance(prompt, FullPrompt) else frames_note(len(frames)) + prompt


# ------------------------------------------------------------------ scoring from logits

def softmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def letter_probs(logits, letter_ids: list[int]) -> list[float]:
    """Softmax over the logits of the answer-letter tokens at the first generated position."""
    lg = np.asarray(logits, dtype=np.float64)
    return softmax(lg[list(letter_ids)]).tolist()


def p_yes(logits, yes_ids: list[int], no_ids: list[int]) -> float:
    """P(yes) = softmax mass of the yes-token variants against the no-token variants."""
    lg = np.asarray(logits, dtype=np.float64)
    m = max(lg[list(yes_ids)].max(), lg[list(no_ids)].max())
    y = np.exp(lg[list(yes_ids)] - m).sum()
    n = np.exp(lg[list(no_ids)] - m).sum()
    return float(y / (y + n))


# ------------------------------------------------------------------ item selection

def load_lengths_labels(csv_path) -> tuple[dict, dict]:
    """(labels {vid: [(class_id, start, end)]}, lengths {vid: seconds}) from Charades_v1_all.csv."""
    labels: dict = {}
    lengths: dict = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            labs = []
            for a in (row.get("actions") or "").split(";"):
                p = a.split()
                if len(p) == 3:
                    labs.append((p[0], float(p[1]), float(p[2])))
            labels[row["id"]] = labs
            try:
                lengths[row["id"]] = float(row["length"])
            except (KeyError, ValueError):
                lengths[row["id"]] = max([e for _, _, e in labs], default=0.0)
    return labels, lengths


def active_at(labs, t: float) -> set[str]:
    return {c for c, s, e in labs if s <= t < e}


def _grid(length: float) -> list[float]:
    return [float(x) for x in np.arange(MIN_T, math.floor(length) + 1e-9, 1.0) if x <= length]


def pair_ids(pair: dict) -> tuple[str, str]:
    return pair["forward"]["id"], pair["backward"]["id"]


def select_direction(vids, labels, lengths, pairs, rng: random.Random, per_video: int = 2) -> list[dict]:
    """Task A: exactly one side of a direction pair active at t; at most `per_video` items per video."""
    out = []
    for v in vids:
        cand = []
        for k, d in enumerate(pairs):
            f, b = pair_ids(d)
            for t in _grid(lengths[v]):
                act = active_at(labels[v], t)
                if (f in act) != (b in act):
                    cand.append((k, t, 1 if f in act else 0))
        for k, t, lab in rng.sample(cand, min(per_video, len(cand))):
            out.append({"task": "A", "video": v, "t": t, "pair": k, "label_fwd": lab})
    return out


def _never_active(labs, all_ids: list[str]) -> list[str]:
    seen = {c for c, _, _ in labs}
    return [c for c in all_ids if c not in seen]


def _times_with_active(labs, length: float) -> list[tuple[float, list[str]]]:
    out = []
    for t in _grid(length):
        act = sorted(active_at(labs, t))
        if act:
            out.append((t, act))
    return out


def select_options(vids, labels, lengths, all_ids, held_out, rng: random.Random, n_items: int,
                   per_video: int = 2, n_opts: int = 5) -> list[dict]:
    """Task B: one active class and n_opts-1 classes never active in the video, shuffled."""
    vids = list(vids)
    rng.shuffle(vids)
    out = []
    for v in vids:
        cand = _times_with_active(labels[v], lengths[v])
        never = _never_active(labels[v], all_ids)
        if not cand or len(never) < n_opts - 1:
            continue
        for t, act in rng.sample(cand, min(per_video, len(cand))):
            right = rng.choice(act)
            opts = [right, *rng.sample(never, n_opts - 1)]
            rng.shuffle(opts)
            out.append({"task": "B", "video": v, "t": t, "options": opts, "answer": opts.index(right),
                        "held_out": right in held_out})
    return out[:n_items]


def select_verify(vids, labels, lengths, all_ids, rng: random.Random, n_pos: int, n_neg: int,
                  per_video: int = 2) -> list[dict]:
    """Task C: positives (active class) and easy negatives (a class never active in that video)."""
    vids = list(vids)
    rng.shuffle(vids)
    pos, neg = [], []
    for v in vids:
        cand = _times_with_active(labels[v], lengths[v])
        never = _never_active(labels[v], all_ids)
        for t, act in rng.sample(cand, min(per_video, len(cand))):
            pos.append({"task": "C", "group": "pos", "video": v, "t": t, "class": rng.choice(act)})
        grid = _grid(lengths[v])
        if never and grid:
            for t in rng.sample(grid, min(per_video, len(grid))):
                neg.append({"task": "C", "group": "easy", "video": v, "t": t, "class": rng.choice(never)})
    return pos[:n_pos] + neg[:n_neg]


def hard_negatives(items_a: list[dict], pairs) -> list[dict]:
    """Task C hard negatives: every task-A item with the phrase of the side that is NOT active."""
    out = []
    for it in items_a:
        f, b = pair_ids(pairs[it["pair"]])
        out.append({"task": "C", "group": "hard", "video": it["video"], "t": it["t"],
                    "class": b if it["label_fwd"] else f})
    return out


def select_describe(vids, labels, lengths, rng: random.Random, n_items: int) -> list[dict]:
    vids = list(vids)
    rng.shuffle(vids)
    out = []
    for v in vids:
        cand = _times_with_active(labels[v], lengths[v])
        if cand:
            t, act = rng.choice(cand)
            out.append({"task": "D", "video": v, "t": t, "active": act})
        if len(out) >= n_items:
            break
    return out


def build_items(subset: dict, labels, lengths, pairs, all_ids, held_out, seed: int = 0, limit: int | None = None,
                n_b: int = 1000, n_c: int = 600, n_d: int = 100, per_video: int = 2,
                with_state: bool = False) -> dict[str, list[dict]]:
    """All items per task for the val videos. `limit` (smoke) keeps that many per task. `with_state` adds task S
    (the kept task-A items with their interval and frame times); the other tasks are the same either way."""
    vids = sorted(v for v in subset["val"] if v in labels and v in lengths)
    rng = random.Random(seed)
    a = select_direction(vids, labels, lengths, pairs, rng, per_video)
    rng.shuffle(a)
    c = select_verify(vids, labels, lengths, all_ids, rng, n_c, n_c, per_video)
    b = select_options(vids, labels, lengths, all_ids, set(held_out), rng, n_b, per_video)
    d = select_describe(vids, labels, lengths, rng, n_d)
    if limit:
        a, b, d = a[:limit], b[:limit], d[:limit]
        c = [x for x in c if x["group"] == "pos"][:limit] + [x for x in c if x["group"] == "easy"][:limit]
    c = c + hard_negatives(a[:limit] if limit else a, pairs)
    out = {"A": a, "B": b, "C": c, "D": d}
    if with_state:
        out["S"] = [state_item(it, labels, pairs, lengths) for it in a]
    return out


def wanted_times(items: dict[str, list[dict]], n: int = 8, n_dense: int = 16) -> dict[str, list[float]]:
    """{video: sorted unique frame times} for every item (A also needs the dense clip; S its two groups)."""
    want: dict[str, set] = {}
    for task, its in items.items():
        for it in its:
            s = want.setdefault(it["video"], set())
            if task == "S":
                s.update(it["early"])
                s.update(it["late"])
                continue
            s.update(frame_times(it["t"], n))
            if task == "A":
                s.update(frame_times(it["t"], n_dense))
    return {v: sorted(s) for v, s in want.items()}


# ------------------------------------------------------------------ T60 task S: state order (two readings)

STATE_N = 4                      # frames per group; 2 groups = the 8-frame budget of task A
STATE_LEAD_S = 1.0               # early group starts this long before the interval, late group ends this long after
STATE_EDGE = 0.15                # ... and reaches this share of the interval into it
STATE_SOURCES = ("manual", "generated")
STATE_SCORES = ("state_order", "post_only", "rise_single", "order_shuffled", "verb_same_frames")
STATE_FIRST_SCORES = ("state_order_first", "rise_single_first")   # secondary: early group read at its FIRST frame
STATE_FAMILIES = {"aperture": ("open_close",), "transfer": ("take_put",), "body": ("posture",)}
STATE_MIN_ITEMS = 40
P_CLIP = 1e-4
STATE_EXAMPLES = (("zipping up a jacket", "unzipping a jacket", "the jacket is zipped up", "the jacket is open"),
                  ("filling a bucket", "emptying a bucket", "the bucket is full of water", "the bucket is empty"))


def state_interval(labs, class_id: str, t: float) -> tuple[float, float]:
    """The annotated interval of `class_id` that contains t (the first one if several do)."""
    for c, s, e in labs:
        if c == class_id and s <= t < e:
            return s, e
    raise ValueError(f"class {class_id} is not active at t={t}")


def state_times(s: float, e: float, length: float, n: int = STATE_N) -> dict:
    """EARLY: n times evenly spaced in [s - 1, s + 0.15 d]; LATE: n times in [e - 0.15 d, e + 1] (d = e - s), each
    clamped to [0, length] and rounded to 10 ms. `*_clamped` = how many of the n times had to be moved."""
    d = e - s
    out: dict = {}
    for g, lo, hi in (("early", s - STATE_LEAD_S, s + STATE_EDGE * d), ("late", e - STATE_EDGE * d, e + STATE_LEAD_S)):
        raw = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        out[g] = [round(min(max(x, 0.0), length), 2) for x in raw]
        out[f"{g}_clamped"] = sum(1 for x in raw if x < 0.0 or x > length)
    return out


def state_item(a_item: dict, labels, pairs, lengths) -> dict:
    """Task S item from a task-A item (same video, t, pair, label_fwd) with its interval and the two frame groups."""
    f, b = pair_ids(pairs[a_item["pair"]])
    s, e = state_interval(labels[a_item["video"]], f if a_item["label_fwd"] else b, a_item["t"])
    return {"task": "S", "video": a_item["video"], "t": a_item["t"], "pair": a_item["pair"],
            "label_fwd": a_item["label_fwd"], "s": s, "e": e, "length": lengths[a_item["video"]],
            **state_times(s, e, lengths[a_item["video"]])}


class FullPrompt(str):
    """A prompt that already carries its own frame note: the runner must not prepend the task-A one."""


def state_note(n: int) -> str:
    return f"These are {n} frames from one video, in time order. "


def prompt_state(x: str) -> str:
    return f"Look at the last frame shown. Is this true: {x}? Answer yes or no."


def prompt_state_first(x: str) -> str:
    return f"Look at the first frame shown. Is this true: {x}? Answer yes or no."


def state_rows(it: dict, sentences: dict, frames_early: list, frames_late: list, pair: dict) -> tuple[list, list]:
    """All forward passes of one item -> (rows [(frames, FullPrompt)], keys). Keys: ("state", source, group, "F"|"B")
    or ("verb", order index). `sentences` = {source: {"F": str, "B": str}} (sources without sentences are skipped)."""
    rows, keys = [], []
    for src, st in sentences.items():
        for g, fr in (("early", frames_early), ("late", frames_late)):
            for k in ("F", "B"):
                rows.append((fr, FullPrompt(state_note(len(fr)) + prompt_state(st[k]))))
                keys.append(("state", src, g, k))
        for k in ("F", "B"):                      # secondary arm: the early group asked about its first frame
            rows.append((frames_early, FullPrompt(state_note(len(frames_early)) + prompt_state_first(st[k]))))
            keys.append(("state", src, "early_first", k))
    both = [*frames_early, *frames_late]
    for j, o in enumerate(ab_orders(pair)):
        rows.append((both, FullPrompt(state_note(len(both)) + prompt_ab(*o["phrases"]))))
        keys.append(("verb", j))
    return rows, keys


def state_prompt_generate(fwd: str, bwd: str) -> str:
    """Fixed text-only prompt that asks for the two state sentences of an action pair (two worked examples)."""
    lines = [("For each pair of opposite actions, write what a single photo would show right AFTER each action: "
              "one short sentence per action, about the state of the object or person, no mention of the action itself."),
             ""]
    for a1, a2, s1, s2 in STATE_EXAMPLES:
        lines += [f"Action 1: {a1}", f"Action 2: {a2}", f"After 1: {s1}", f"After 2: {s2}", ""]
    lines += [f"Action 1: {fwd}", f"Action 2: {bwd}", "After 1:"]
    return "\n".join(lines)


def parse_state_sentences(text: str) -> dict | None:
    """{"F": ..., "B": ...} from the model's continuation of the prompt above, or None if it has no two sentences.
    The prompt ends in 'After 1:', so the text is '<sentence 1>\\nAfter 2: <sentence 2>'."""
    parts = re.split(r"after\s*2\s*:", text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None

    def clean(x: str) -> str:
        x = x.strip().splitlines()[0].strip() if x.strip() else ""
        x = re.sub(r"^[\s*_]*after\s*[12]\s*:[\s*_]*", "", x, flags=re.IGNORECASE)     # a repeated label, markdown asterisks
        quotes = "*_\"'“”‘’ "
        return x.strip(quotes).rstrip(". ").strip(quotes)
    f, b = clean(parts[0]), clean(parts[1])
    return {"F": f, "B": b} if f and b and f.lower() != b.lower() else None


def load_pair_states(path, pairs) -> list[dict]:
    """[{"F","B"}] aligned with `pairs`; a pair without an entry is an error."""
    data = json.loads(pathlib.Path(path).read_text())["states"]
    by = {(d["forward"], d["backward"]): {"F": d["F"], "B": d["B"]} for d in data}
    out = []
    for p in pairs:
        key = pair_ids(p)
        if key not in by:
            raise KeyError(f"pair_states.json has no entry for {key}")
        out.append(by[key])
    return out


def _logit(p: float) -> float:
    p = min(max(float(p), P_CLIP), 1.0 - P_CLIP)
    return math.log(p / (1.0 - p))


def state_scores(p: dict) -> dict:
    """The four state scores (higher = forward action happened) from p = {group: {"F": p_yes, "B": p_yes}}."""
    def m(g):
        return _logit(p[g]["F"]) - _logit(p[g]["B"])
    out = {"state_order": m("late") - m("early"), "post_only": m("late"),
           "rise_single": float(p["late"]["F"]) - float(p["early"]["F"]), "order_shuffled": m("early") - m("late")}
    if "early_first" in p:                        # same formulas, early reading taken at the first frame
        out["state_order_first"] = m("late") - m("early_first")
        out["rise_single_first"] = float(p["late"]["F"]) - float(p["early_first"]["F"])
    return out


# ------------------------------------------------------------------ option swapping, position bias

def ab_orders(pair: dict) -> list[dict]:
    """The two presentations of a direction item: forward phrase first, then swapped."""
    f, b = phrase(pair["forward"]["name"]), phrase(pair["backward"]["name"])
    return [{"fwd_letter": "A", "phrases": [f, b]}, {"fwd_letter": "B", "phrases": [b, f]}]


def score_direction(orders: list[dict]) -> float:
    """Mean over the two orders of P(forward phrase). Each order has fwd_letter and p=[pA, pB]."""
    return float(np.mean([o["p"][0 if o["fwd_letter"] == "A" else 1] for o in orders]))


def followed_position(orders: list[dict]) -> bool:
    """True if the same letter won in both orders (the answer followed the position, not the content)."""
    return len({int(np.argmax(o["p"])) for o in orders}) == 1


# ------------------------------------------------------------------ metrics

def _boot_weights(videos: list[str], n_boot: int, seed: int = 0) -> list[dict]:
    uv = sorted(set(videos))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uv), len(uv))
        cnt = np.bincount(pick, minlength=len(uv))
        out.append(dict(zip(uv, cnt.tolist(), strict=True)))
    return out


def _ci(vals) -> list[float] | None:
    v = [x for x in vals if not math.isnan(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def _nan_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def metrics_direction(recs: list[dict], pairs, n_boot: int = 200) -> dict:
    """AUROC and accuracy per pair, the mean over pairs with >= MIN_VIDEOS videos per side (bootstrap over videos)."""
    if not recs:
        return {"n_items": 0}
    sc = np.array([score_direction(r["orders"]) for r in recs])
    lab = np.array([r["label_fwd"] for r in recs], dtype=bool)
    pr = np.array([r["pair"] for r in recs])
    vid = np.array([r["video"] for r in recs])
    bias = float(np.mean([followed_position(r["orders"]) for r in recs]))
    per, ok = {}, []
    for k in sorted(set(pr.tolist())):
        m = pr == k
        nf, nb = len(set(vid[m & lab])), len(set(vid[m & ~lab]))
        a = auroc(sc[m], lab[m])
        per[str(k)] = {"pair": f"{pairs[k]['forward']['name']} / {pairs[k]['backward']['name']}",
                       "n_items": int(m.sum()), "videos_fwd": nf, "videos_bwd": nb, "auroc": _nan_none(a),
                       "accuracy": float(((sc[m] > 0.5) == lab[m]).mean())}
        if nf >= MIN_VIDEOS and nb >= MIN_VIDEOS and not math.isnan(a):
            ok.append(k)

    def mean_auroc(w=None):
        vals = [auroc(sc[pr == k], lab[pr == k], None if w is None else np.array([w.get(v, 0) for v in vid[pr == k]]))
                for k in ok]
        vals = [x for x in vals if not math.isnan(x)]
        return float(np.mean(vals)) if vals else float("nan")

    out = {"n_items": len(recs), "per_pair": per, "pairs_used": [str(k) for k in ok],
           "mean_auroc": _nan_none(mean_auroc()), "position_bias_share": bias,
           "accuracy_all": float(((sc > 0.5) == lab).mean())}
    if ok and n_boot:
        out["mean_auroc_ci95"] = _ci([mean_auroc(w) for w in _boot_weights(list(vid[np.isin(pr, ok)]), n_boot)])
    return out


def metrics_options(recs: list[dict], n_boot: int = 200) -> dict:
    if not recs:
        return {"n_items": 0}
    hit = np.array([int(np.argmax(r["p"])) == r["answer"] for r in recs], dtype=float)
    vid = np.array([r["video"] for r in recs])
    held = np.array([r["held_out"] for r in recs], dtype=bool)

    def acc(x, w=None):
        if not len(x):
            return None
        ww = np.ones(len(x)) if w is None else w
        return float((x * ww).sum() / ww.sum()) if ww.sum() > 0 else None

    def boot(mask):
        vals = []
        for w in _boot_weights(list(vid[mask]), n_boot):
            a = acc(hit[mask], np.array([w.get(v, 0) for v in vid[mask]], dtype=float))
            if a is not None:
                vals.append(a)
        return _ci(vals)

    allm = np.ones(len(hit), dtype=bool)
    return {"n_items": len(recs), "chance": 1.0 / len(recs[0]["p"]), "accuracy": acc(hit),
            "accuracy_ci95": boot(allm) if n_boot else None,
            "held_out": {"n_items": int(held.sum()), "accuracy": acc(hit[held]),
                         "accuracy_ci95": boot(held) if n_boot and held.sum() else None}}


def metrics_verify(recs: list[dict]) -> dict:
    g = {k: np.array([r["p_yes"] for r in recs if r["group"] == k]) for k in ("pos", "easy", "hard")}

    def au(neg):
        if not len(g["pos"]) or not len(g[neg]):
            return None
        return _nan_none(auroc(np.concatenate([g["pos"], g[neg]]),
                               np.r_[np.ones(len(g["pos"]), bool), np.zeros(len(g[neg]), bool)]))

    return {"n": {k: len(v) for k, v in g.items()}, "auroc_pos_vs_easy": au("easy"),
            "auroc_pos_vs_hard": au("hard"),
            "yes_rate": {k: (float((v > 0.5).mean()) if len(v) else None) for k, v in g.items()}}


def state_family(pair: dict) -> str | None:
    return next((f for f, names in STATE_FAMILIES.items() if pair.get("family") in names), None)


def _state_block(rs: list[dict], sc: np.ndarray, pairs, n_boot: int) -> dict:
    """AUROC per pair (pairs with >= STATE_MIN_ITEMS items and both classes), their mean with a video-bootstrap 95%
    interval, accuracy at score > 0, and the same means per family."""
    lab = np.array([r["label_fwd"] for r in rs], dtype=bool)
    pr = np.array([r["pair"] for r in rs])
    vid = np.array([r["video"] for r in rs])
    per, ok = {}, []
    for k in sorted(set(pr.tolist())):
        m = pr == k
        a = auroc(sc[m], lab[m])
        per[str(k)] = {"pair": f"{pairs[k]['forward']['name']} / {pairs[k]['backward']['name']}",
                       "family": pairs[k].get("family"), "n_items": int(m.sum()), "auroc": _nan_none(a),
                       "accuracy": float(((sc[m] > 0) == lab[m]).mean())}
        if m.sum() >= STATE_MIN_ITEMS and not math.isnan(a):
            ok.append(k)
    groups = {"all": ok, **{f: [k for k in ok if state_family(pairs[k]) == f] for f in STATE_FAMILIES}}

    def means(w=None) -> dict:
        au = {k: auroc(sc[pr == k], lab[pr == k], None if w is None else np.array([w.get(v, 0) for v in vid[pr == k]]))
              for k in ok}
        return {g: (float(np.mean([au[k] for k in ks if not math.isnan(au[k])] or [float("nan")])) if ks else float("nan"))
                for g, ks in groups.items()}

    point = means()
    boot = [means(w) for w in _boot_weights(list(vid[np.isin(pr, ok)]), n_boot)] if ok and n_boot else []
    def acc(m):
        return float(((sc[m] > 0) == lab[m]).mean()) if m.any() else None

    out = {"n_items": len(rs), "per_pair": per, "pairs_used": [str(k) for k in ok],
           "mean_auroc": _nan_none(point["all"]), "accuracy_all": acc(np.ones(len(rs), bool)),
           "mean_auroc_ci95": _ci([b["all"] for b in boot]) if boot else None, "family": {}}
    for f in STATE_FAMILIES:
        fm = np.isin(pr, [k for k, d in enumerate(pairs) if state_family(d) == f])
        out["family"][f] = {"n_items": int(fm.sum()), "pairs_used": [str(k) for k in groups[f]],
                            "mean_auroc": _nan_none(point[f]), "accuracy": acc(fm),
                            "mean_auroc_ci95": _ci([b[f] for b in boot]) if boot else None}
    return out


def _unreadable(rs: list[dict], src: str) -> dict:
    """Share of items where both sentences get p_yes > 0.5 or both < 0.5 in a group (the readings cannot separate)."""
    out = {}
    for g in ("early", "late", "early_first"):
        if not all(g in r["p"][src] for r in rs):
            continue
        v = [((r["p"][src][g]["F"] > 0.5) == (r["p"][src][g]["B"] > 0.5)) for r in rs]
        out[g] = float(np.mean(v)) if v else None
    out["both"] = float(np.mean([x for g in ("early", "late") for x in
                                 [((r["p"][src][g]["F"] > 0.5) == (r["p"][src][g]["B"] > 0.5)) for r in rs]])) if rs else None
    return out


def state_pass(block: dict) -> dict:
    """The T60 pass rule read off `metrics.S.generated`: state_order mean AUROC >= 0.80, >= 0.10 above
    verb_same_frames, and above it in at least two families including one that is not aperture."""
    so, vb = block["state_order"], block["verb_same_frames"]
    a, v = so["mean_auroc"], vb["mean_auroc"]
    wins = [f for f in STATE_FAMILIES
            if so["family"][f]["mean_auroc"] is not None and vb["family"][f]["mean_auroc"] is not None
            and so["family"][f]["mean_auroc"] > vb["family"][f]["mean_auroc"]]
    c1 = a is not None and a >= 0.80
    c2 = a is not None and v is not None and a - v >= 0.10
    c3 = len(wins) >= 2 and any(f != "aperture" for f in wins)
    return {"state_order_auroc": a, "verb_same_frames_auroc": v, "auroc_ge_0.80": c1, "margin_ge_0.10": c2,
            "families_won": wins, "two_families_incl_non_aperture": c3, "PASS": bool(c1 and c2 and c3)}


def metrics_state(recs: list[dict], pairs, n_boot: int = 200) -> dict:
    """Task S: for each sentence source, every score of STATE_SCORES (verb_same_frames on the same items)."""
    if not recs:
        return {"n_items": 0}
    out: dict = {"n_items": len(recs)}
    for g in ("early", "late"):
        out[f"{g}_clamped"] = {"mean_frames": float(np.mean([r.get(f"{g}_clamped", 0) for r in recs])),
                               "share_items_any": float(np.mean([r.get(f"{g}_clamped", 0) > 0 for r in recs]))}
    for src in STATE_SOURCES:
        rs = [r for r in recs if (r.get("p") or {}).get(src)]
        if not rs:
            out[src] = {"n_items": 0}
            continue
        first = all("early_first" in r["p"][src] for r in rs)
        cols = {k: [] for k in (*STATE_SCORES, *(STATE_FIRST_SCORES if first else ()))}
        for r in rs:
            for k, x in state_scores(r["p"][src]).items():
                cols[k].append(x)
            cols["verb_same_frames"].append(score_direction(r["orders"]) - 0.5)
        blk = {k: _state_block(rs, np.array(v), pairs, n_boot) for k, v in cols.items()}
        blk["unreadable"] = _unreadable(rs, src)
        blk["n_items"] = len(rs)
        blk["pass_rule"] = state_pass(blk)
        out[src] = blk
    return out


def metrics_idle(recs: list[dict]) -> dict:
    out: dict = {}
    for r in recs:
        out.setdefault(r["group"], {}).setdefault(r["question"], []).append(r["p_yes"] > 0.5)
    res: dict = {g: {q: {"n": len(v), "yes_rate": float(np.mean(v))} for q, v in qs.items()} for g, qs in out.items()}
    # positive control: "any action" P(yes), action clips against each idle group
    anyq = {g: np.array([r["p_yes"] for r in recs if r["group"] == g and r["question"] == "any_action"])
            for g in {r["group"] for r in recs}}
    act = anyq.get("action", np.array([]))
    ctl = {}
    for neg in ("no_action", "watching_tv"):
        n = anyq.get(neg, np.array([]))
        if len(act) and len(n):
            ctl[f"auroc_action_vs_{neg}"] = _nan_none(auroc(np.concatenate([act, n]),
                                                            np.r_[np.ones(len(act), bool), np.zeros(len(n), bool)]))
    if ctl:
        res["positive_control"] = ctl
    return res


# ------------------------------------------------------------------ per-model task lists, idle positive control

def parse_tasks_for(specs: list[str] | None) -> dict[str, list[str]]:
    """['Qwen/X=B,E,D', ...] -> {'Qwen/X': ['B','E','D']}; unknown task letters are errors."""
    out: dict[str, list[str]] = {}
    for s in specs or []:
        model, sep, tasks = s.rpartition("=")
        ts = [t.strip() for t in tasks.split(",") if t.strip()]
        if not sep or not model or not ts or any(t not in (*TASK_ORDER, "A16") for t in ts):
            raise ValueError(f"bad --tasks-for {s!r}: expected MODEL=A,C,B,E,D letters")
        out[model] = ts
    return out


def tasks_for(model: str, per_model: dict[str, list[str]], default: str = "A,C,B,E,D") -> str:
    """Task list for a model, in TASK_ORDER (the missing, important ones are the caller's choice of letters)."""
    ts = per_model.get(model)
    return default if ts is None else ",".join(sorted(ts, key=lambda t: (TASK_ORDER + (t,)).index(t)))


def folder_phrase(folder: str) -> str | None:
    """The IDLE_QUESTIONS phrase that fits an action folder name ('standing up' -> 'standing up'), else None."""
    f = folder.lower().replace("_", " ").replace("-", " ").strip()
    return f if f in IDLE_QUESTIONS else None


def group_idle_files(names: list[str]) -> dict[str, list[str]]:
    """{folder name: files} by the immediate parent folder, names sorted."""
    out: dict[str, list[str]] = {}
    for n in sorted(names):
        parent = n.rsplit("/", 1)[0].rsplit("/", 1)[-1] if "/" in n else ""
        out.setdefault(parent, []).append(n)
    return out


def spread_clips(by_folder: dict[str, list[str]], cap: int) -> list[tuple[str, str]]:
    """Up to `cap` (folder, file) pairs spread evenly over the folders (equal quota; leftover goes to folders that
    have more), each folder's files taken with an even stride."""
    folders = sorted(f for f, v in by_folder.items() if v)
    take = {f: 0 for f in folders}
    left = cap
    while left > 0 and folders:
        grew = False
        for f in folders:
            if left > 0 and take[f] < len(by_folder[f]):
                take[f] += 1
                left -= 1
                grew = True
        if not grew:
            break
    out = []
    for f in folders:
        v, k = by_folder[f], take[f]
        out += [(f, v[int(i * len(v) / k)]) for i in range(k)] if k else []
    return out


def latency_stats(secs: list[float]) -> dict:
    if not secs:
        return {"n": 0}
    return {"n": len(secs), "median_s": float(np.median(secs)), "p95_s": float(np.percentile(secs, 95))}


def summarize(recs: list[dict], pairs, n_boot: int = 200) -> dict:
    """All task metrics from the raw per-item records (so a result can be re-scored without a GPU)."""
    by: dict = {}
    for r in recs:
        by.setdefault(r["task"], []).append(r)
    out = {"A": metrics_direction(by.get("A", []), pairs, n_boot),
           "A16": metrics_direction(by.get("A16", []), pairs, n_boot),
           "B": metrics_options(by.get("B", []), n_boot), "C": metrics_verify(by.get("C", [])),
           "E": metrics_idle(by.get("E", [])),
           "D": {"n_items": len(by.get("D", [])), "examples": [
               {"answer": r["answer"], "active": r["active"]} for r in by.get("D", [])[:10]]}}
    if "S" in by:
        out["S"] = metrics_state(by["S"], pairs, n_boot)
    out["latency"] = latency_stats([r["sec"] for r in recs if r["task"] not in ("D", "S") and "sec" in r])
    out["latency_D"] = latency_stats([r["sec"] for r in by.get("D", []) if "sec" in r])
    return out


# ------------------------------------------------------------------ smoke cap, batching

def cap_items(items: dict, cap: int) -> dict:
    """Smoke cap on EVERY task: tasks with groups (C: pos / easy / hard, E: idle groups) keep `cap` items per group,
    the others keep the first `cap`. Order is kept; cap <= 0 keeps everything."""
    if not cap or cap <= 0:
        return {k: list(v) for k, v in items.items()}
    out: dict = {}
    for task, its in items.items():
        if its and "group" in its[0]:
            seen: dict = {}
            kept = []
            for it in its:
                seen[it["group"]] = seen.get(it["group"], 0) + 1
                if seen[it["group"]] <= cap:
                    kept.append(it)
            out[task] = kept
        else:
            out[task] = list(its[:cap])
    return out


def chunks(seq: list, n: int) -> list[list]:
    n = max(1, int(n))
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class BatchScorer:
    """Scores (frames, prompt) rows N at a time. `batch_fn(rows) -> list of 1-D logits` (one per row, in order).
    Rows with different frame counts never share a batch. Per-row latency = batch time / batch size. On an
    out-of-memory error the batch is halved (down to 1) and the chunk retried; `batch` keeps the final size."""

    def __init__(self, batch_fn, batch: int = 8, sync=lambda: None, clock=time.perf_counter, on_oom=lambda: None) -> None:
        self.batch_fn, self.batch, self.sync, self.clock, self.on_oom = batch_fn, max(1, int(batch)), sync, clock, on_oom
        self.requested = self.batch
        self.oom_events = 0

    def _score_rows(self, rows: list) -> tuple[list, list]:
        res: list = [None] * len(rows)
        secs: list = [0.0] * len(rows)
        by_len: dict = {}
        for i, (fr, _p) in enumerate(rows):
            by_len.setdefault(len(fr), []).append(i)
        for idx in by_len.values():
            k = 0
            while k < len(idx):
                part = idx[k:k + self.batch]
                t0 = self.clock()
                try:
                    out = self.batch_fn([rows[i] for i in part])
                    self.sync()
                except Exception as e:
                    if not is_oom(e) or self.batch == 1:
                        raise
                    self.oom_events += 1
                    self.on_oom()
                    self.batch = max(1, self.batch // 2)   # retry the same rows with the smaller batch
                    continue
                dt = self.clock() - t0
                for i, o in zip(part, out, strict=True):
                    res[i], secs[i] = o, dt / len(part)
                k += len(part)
        return res, secs

    def score(self, rows: list) -> tuple[list, list]:
        """-> (logits per row, seconds per row), both in the order of `rows`."""
        return self._score_rows(rows)

    def selfcheck(self, rows: list, ids: list[int], n: int = 16) -> dict:
        """Max absolute difference of the answer-token logits `ids` between batched and one-at-a-time scoring of the
        first `n` rows."""
        rows = rows[:n]
        if not rows:
            return {"n": 0, "max_abs_diff": None}
        a, _ = self.score(rows)
        b = [self.batch_fn([r])[0] for r in rows]
        d = max(float(np.max(np.abs(np.asarray(x, dtype=np.float64)[ids] - np.asarray(y, dtype=np.float64)[ids])))
                for x, y in zip(a, b, strict=True))
        return {"n": len(rows), "max_abs_diff": d, "batch": self.batch}


# ------------------------------------------------------------------ time budget

class Budget:
    def __init__(self, max_seconds: float, clock=time.monotonic) -> None:
        self.max_seconds, self.clock, self.t0 = max_seconds, clock, clock()
        self.counts: dict[str, int] = {}
        self.stopped_at: str | None = None

    def exhausted(self) -> bool:
        return self.clock() - self.t0 >= self.max_seconds

    def done(self, task: str, n: int = 1) -> None:
        self.counts[task] = self.counts.get(task, 0) + n

    def stop(self, task: str) -> None:
        self.stopped_at = self.stopped_at or task


def run_tasks(items: dict, handlers: dict, budget: Budget, order=TASK_ORDER, batch: int = 1,
              batched: tuple | set = ()) -> dict:
    """Run handlers[task](item) over items[task] in `order`; stop cleanly once the budget is used up. Tasks in
    `batched` get handlers[task](list of up to `batch` items) instead. The budget is checked between calls.
    -> {"status": {task: "done"|"time_budget"|"skipped"}, "counts": {...}}"""
    status: dict = {}
    for task in order:
        its = items.get(task)
        if its is None or task not in handlers:
            status[task] = "skipped"
            continue
        status[task] = "done"
        for part in chunks(its, batch) if task in batched else [[it] for it in its]:
            if budget.exhausted():
                status[task] = "time_budget"
                budget.stop(task)
                break
            handlers[task](part if task in batched else part[0])
            budget.done(task, len(part))
    return {"status": status, "counts": dict(budget.counts)}


# ------------------------------------------------------------------ frames (needs av / cv2)

def grab_frames(path, times: list[float], long_side: int = 448) -> dict[float, bytes]:
    """JPEG bytes of the decoded frame nearest each wanted time (sorted ascending), longer side `long_side`."""
    import av
    import cv2

    def enc(frame) -> bytes:
        rgb = frame.to_ndarray(format="rgb24")
        h, w = rgb.shape[:2]
        s = long_side / max(h, w)
        if s < 1:
            rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        return buf.tobytes()

    out: dict[float, bytes] = {}
    wi, prev, prev_p = 0, None, None
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(st)):
            p = float(fr.time) if fr.time is not None else i / float(st.average_rate or 30)
            while wi < len(times) and p >= times[wi]:
                use = prev if prev is not None and times[wi] - prev_p < p - times[wi] else fr
                out[times[wi]] = enc(use)
                wi += 1
            prev, prev_p = fr, p
            if wi >= len(times):
                break
        while wi < len(times) and prev is not None:
            out[times[wi]] = enc(prev)
            wi += 1
    return out


def to_pil(jpeg: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


# ------------------------------------------------------------------ model runner (needs torch, transformers)

MODEL_KINDS = {
    "Qwen/Qwen3-VL-2B-Instruct": "qwen3vl",
    "Qwen/Qwen3-VL-4B-Instruct": "qwen3vl",
    "MCG-NJU/VideoChat3-4B": "remote",
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct": "smol",
}
THIRD_CANDIDATES = ["MCG-NJU/VideoChat3-4B", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"]


class ModelRunner:
    """One loaded model. `logits(frames, prompt)` -> 1-D logits at the first generated position;
    `describe(frames, prompt)` -> greedy text. Frames are PIL images, given as an image list in the chat format."""

    def __init__(self, model_id: str, device: str = "cuda", dtype: str = "fp16") -> None:
        import torch
        import transformers as tf

        self.torch, self.id, self.device = torch, model_id, device
        self.kind = MODEL_KINDS.get(model_id, "auto")
        dt = torch.float16 if dtype == "fp16" else torch.float32
        t0 = time.perf_counter()
        self.proc = tf.AutoProcessor.from_pretrained(model_id, trust_remote_code=self.kind == "remote")
        if self.kind == "qwen3vl":
            self.model = tf.Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=dt)
        elif self.kind == "remote":
            # its config asks for flash_attention_2 (no flash-attn on a T4 or CPU, and fp32 is refused): use sdpa
            cfg = tf.AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            for c in (cfg, *(getattr(cfg, k, None) for k in ("vision_config", "text_config"))):
                if c is not None and hasattr(c, "attn_impl"):
                    c.attn_impl = "sdpa"
            self.model = tf.AutoModelForCausalLM.from_pretrained(model_id, config=cfg, dtype=dt, trust_remote_code=True,
                                                                 attn_implementation="sdpa")
        else:
            self.model = tf.AutoModelForImageTextToText.from_pretrained(model_id, dtype=dt)
        self.model.to(device).eval()
        self.load_s = time.perf_counter() - t0
        self.nested = self.kind == "smol"
        if self.kind == "smol":      # one tile per frame: the processor call ignores a do_image_splitting kwarg
            self.proc.image_processor.do_image_splitting = False
        tok = getattr(self.proc, "tokenizer", self.proc)
        self.tok = tok
        self.letter_ids = [self._first_id(x) for x in LETTERS]
        self.yes_ids = sorted({ids[0] for w in YES_WORDS if len(ids := self.tok.encode(w, add_special_tokens=False)) == 1}) or [self._first_id("yes")]
        self.no_ids = sorted({ids[0] for w in NO_WORDS if len(ids := self.tok.encode(w, add_special_tokens=False)) == 1}) or [self._first_id("no")]

    def _first_id(self, s: str) -> int:
        return self.tok.encode(s, add_special_tokens=False)[0]

    def _inputs_video(self, frames, prompt: str):
        """VideoChat3 (remote code, transformers 4.57): the frames go in as ONE video tensor (T, C, H, W) uint8 with
        metadata, no frame sampling by the processor (the model card's own call, minus qwen_vl_utils decoding)."""
        t = self.torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0, 3, 1, 2).contiguous()
        n = len(frames)
        meta = {"total_num_frames": n, "fps": n / SPAN_S, "duration": SPAN_S, "frames_indices": list(range(n)),
                "width": t.shape[3], "height": t.shape[2]}
        content = [{"type": "video"}, {"type": "text", "text": frames_note(n) + prompt}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                             tokenize=False)
        inp = self.proc(text=[text], videos=[t], video_metadata=[meta], do_sample_frames=False, return_tensors="pt")
        inp = inp.to(self.device)
        return inp.to(self.model.dtype) if hasattr(self.model, "dtype") else inp

    def _inputs(self, frames, prompt: str):
        if self.kind == "remote":
            return self._inputs_video(frames, prompt)
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": with_note(frames, prompt)}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                             tokenize=False)
        kw: dict = {}
        imgs = [frames] if self.nested else frames
        try:
            inp = self.proc(text=[text], images=imgs, return_tensors="pt", **kw)
        except Exception:  # noqa: BLE001 (processors differ on nesting; try the other form once)
            self.nested = not self.nested
            inp = self.proc(text=[text], images=[frames] if self.nested else frames, return_tensors="pt", **kw)
        return inp.to(self.device)

    def logits(self, frames, prompt: str) -> np.ndarray:
        with self.torch.inference_mode():
            out = self.model(**self._inputs(frames, prompt))
        return out.logits[0, -1].float().cpu().numpy()

    def batching(self) -> str:
        """'ok' or 'unsupported: <reason>' (VideoChat3 takes one video tensor with metadata per call)."""
        if self.kind == "remote":
            return "unsupported: VideoChat3 remote-code processor takes one video tensor with metadata per call"
        return "ok"

    def logits_batch(self, rows: list) -> list:
        """rows = [(frames, prompt)] with the same number of frames -> one 1-D logits array per row, read at each
        row's last position (left padding puts every row's last token at the end)."""
        if len(rows) == 1 or self.kind == "remote":
            if len(rows) != 1:
                raise ValueError("batching is unsupported for this model")
            return [self.logits(*rows[0])]
        texts, imgs = [], []
        for frames, prompt in rows:
            content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": with_note(frames, prompt)}]
            texts.append(self.proc.apply_chat_template([{"role": "user", "content": content}],
                                                       add_generation_prompt=True, tokenize=False))
            imgs.append(list(frames))
        tok = self.tok
        tok.padding_side = "left"
        if getattr(tok, "pad_token", None) is None:
            tok.pad_token = tok.eos_token
        if hasattr(self.proc, "tokenizer"):
            self.proc.tokenizer.padding_side = "left"
        flat = imgs if self.nested else [im for r in imgs for im in r]
        try:
            inp = self.proc(text=texts, images=flat, padding=True, return_tensors="pt")
        except Exception:  # noqa: BLE001 (processors differ on nesting; try the other form once)
            self.nested = not self.nested
            inp = self.proc(text=texts, images=imgs if self.nested else [im for r in imgs for im in r],
                            padding=True, return_tensors="pt")
        inp = inp.to(self.device)
        with self.torch.inference_mode():
            try:
                out = self.model(**inp, logits_to_keep=1)
            except TypeError:
                out = self.model(**inp)
        last = out.logits[:, -1].float().cpu().numpy()
        return [last[i] for i in range(len(rows))]

    def describe(self, frames, prompt: str, max_new_tokens: int = 12) -> str:
        inp = self._inputs(frames, prompt)
        with self.torch.inference_mode():
            ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def generate_text(self, prompt: str, max_new_tokens: int = 60) -> str:
        """Greedy text-only continuation (no frames), used once per pair by task S to write the state sentences."""
        text = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                             add_generation_prompt=True, tokenize=False)
        inp = self.proc(text=[text], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def peak_mib(self) -> float | None:
        return self.torch.cuda.max_memory_allocated() / 2**20 if self.device.startswith("cuda") else None


# ------------------------------------------------------------------ V-JEPA-LM (choose() API, video encoded once)

VJLM_IDS = ("kkt94/Llama-V-JEPA-LM-Qwen3-1.7B",)
VJLM_Q = "Which is the person doing in this clip?"
VJLM_TASKS = "A,C,B,E"          # no free-text task D, no dense A16 (the model takes 32 frames, not 8 or 16)
VJLM_FRAMES_NOTE = ("the model's own loader reads 32 frames uniformly from the item's clip interval [t-4 s, t] "
                    "(short side 384, centre crop); the other models get 8 extracted JPEG frames from the same interval")


def shard_items(items: dict, index: int, n: int) -> dict:
    """Disjoint halves (shards) of every task's item list: item k goes to shard k % n. Order is kept."""
    if n <= 1:
        return {k: list(v) for k, v in items.items()}
    return {k: list(v[index::n]) for k, v in items.items()}


def softmax_scores(scores) -> list[float]:
    return [float(x) for x in softmax(np.asarray(scores, dtype=np.float64))]


class VjlmScorer:
    """Wraps an object with `load_video(path, start_sec, end_sec)`, `encode_video(frames, times)` and
    `choose(None, question, options, evidence=...)`. A clip is encoded once and the encoding is reused for every
    question about the same (path, start, end); `encodes` and `questions` count the work. The first question of a
    clip is timed with its encode, later ones without (`first_s` and `later_s`)."""

    def __init__(self, model, sync=lambda: None) -> None:
        self.model, self.sync = model, sync
        self.encodes = self.questions = self.nonfinite_scores = 0
        self.first_s: list[float] = []
        self.later_s: list[float] = []
        self.encode_s: list[float] = []
        self._key = None
        self._ev = None

    def ask(self, path, start: float, end: float, question: str, options: list[str]) -> tuple[list[float], float]:
        """-> (one raw score per option, seconds for this question)."""
        t0 = time.perf_counter()
        key = (str(path), round(float(start), 3), round(float(end), 3))
        first = key != self._key
        if first:
            frames, times = self.model.load_video(str(path), start_sec=float(start), end_sec=float(end))
            self.sync()
            encode_start = time.perf_counter()
            self._ev = self.model.encode_video(frames, times)
            self.sync()
            self.encode_s.append(time.perf_counter() - encode_start)
            self._key = key
            self.encodes += 1
        _, scores = self.model.choose(None, question, list(options), evidence=self._ev)
        self.sync()
        self.questions += 1
        if not finite_scores(scores):
            # fp16 can overflow: count it and score the question as uninformative (equal scores, so p_yes 0.5)
            self.nonfinite_scores += 1
            scores = [0.0] * len(options)
        sec = time.perf_counter() - t0
        (self.first_s if first else self.later_s).append(sec)
        return [float(s) for s in scores], sec

    def yes_no(self, path, start: float, end: float, question: str) -> tuple[float, list[float], float]:
        """-> (P(yes), [score yes, score no], seconds); the options are ["yes", "no"] in that order."""
        sc, sec = self.ask(path, start, end, question, ["yes", "no"])
        return softmax_scores(sc)[0], sc, sec

    def timing_samples(self) -> dict:
        return {"first_question": self.first_s, "later_question": self.later_s, "encode_only": self.encode_s}

    def latency(self) -> dict:
        return {**{k: latency_stats(v) for k, v in self.timing_samples().items()},
                "encodes": self.encodes, "questions": self.questions, "nonfinite_scores": self.nonfinite_scores}


def _vjlm_headwise(forward):
    """Bound the encoder's SDPA workspace. Each head still attends to every token in the clip."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    from torch.overrides import TorchFunctionMode

    class EncoderSDPA(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is not sdpa:
                return func(*args, **kw)
            # This encoder uses three positional tensors, no attention mask, dropout or grouped-query attention.
            if len(args) != 3 or kw.get("attn_mask") is not None or kw.get("dropout_p") or kw.get("enable_gqa"):
                raise ValueError("unexpected V-JEPA-LM encoder SDPA signature")
            q, k, v = args
            if q.ndim != 4 or not (q.shape[1] == k.shape[1] == v.shape[1]):
                raise ValueError("expected [batch, heads, tokens, width] encoder Q/K/V")
            return torch.cat([sdpa(a, b, c, **kw) for a, b, c in
                              zip(q.split(4, 1), k.split(4, 1), v.split(4, 1), strict=True)], dim=1)

    @functools.wraps(forward)
    def bounded(*args, **kwargs):
        with EncoderSDPA():
            return forward(*args, **kwargs)

    return bounded


def _vjlm_rope_compat(model):
    """Seed the upstream fp32 cache when Transformers no longer accepts its positional device argument."""
    import inspect

    import torch

    cpu = torch.device("cpu")
    for mod in model.language_model.modules():
        fn = getattr(mod, "compute_default_rope_parameters", None)
        if fn is None or getattr(mod, "rope_type", None) != "default" or hasattr(mod, "_inv_freq_fp32"):
            continue
        try:
            inspect.signature(fn).bind(mod.config, cpu)
        except TypeError:
            # Use Transformers' own initializer. The remote _prepare_rope still applies the configured bf16 rounding.
            mod._inv_freq_fp32 = fn(mod.config, device=cpu)[0].detach().float().cpu()


VJLM_PRECISIONS = ("auto", "bf16", "bf16_heads", "fp16")


def has_native_bf16(capability: tuple[int, int]) -> bool:
    """Compute capability (7, 5) (Turing, e.g. T4) and older have no native bf16."""
    return tuple(capability) > (7, 5)


def resolve_vjlm_precision(precision: str, device: str, capability: tuple[int, int] | None) -> str:
    """-> "bf16", "bf16_heads" or "fp16". "auto": bf16 with native bf16, else fp16 (CPU: bf16)."""
    if precision not in VJLM_PRECISIONS:
        raise ValueError(f"unknown V-JEPA-LM precision {precision!r}; one of {VJLM_PRECISIONS}")
    if precision != "auto":
        return precision
    if not device.startswith("cuda") or capability is None:
        return "bf16"
    return "bf16" if has_native_bf16(capability) else "fp16"


def load_vjlm(model_id: str, device: str = "cuda", precision: str = "auto"):
    """(model, load seconds). Sets `_lv_precision_requested`, `_lv_precision_used`, `_lv_encoder_sdpa` on the model."""
    import torch
    from transformers import AutoModel
    cap = torch.cuda.get_device_capability(device) if device.startswith("cuda") else None
    used = resolve_vjlm_precision(precision, device, cap)
    t0 = time.perf_counter()
    dtype = torch.float16 if used == "fp16" else torch.bfloat16
    m = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device).eval()
    _vjlm_rope_compat(m)
    m._lv_encoder_sdpa = "native"
    if used == "bf16_heads" and model_id in VJLM_IDS:
        m.vision_encoder.forward = _vjlm_headwise(m.vision_encoder.forward)
        m._lv_encoder_sdpa = "bf16_4_heads"
    m._lv_precision_requested, m._lv_precision_used = precision, used
    return m, time.perf_counter() - t0


def finite_scores(scores) -> bool:
    return bool(np.all(np.isfinite(np.asarray(scores, dtype=np.float64))))


def sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        if torch.cuda.is_available():      # a fake model on a CPU-only host (Setup's unit tests on Modal) has nothing to sync
            torch.cuda.synchronize()


def write_jsonl(path, recs: list[dict]) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)


def read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]
