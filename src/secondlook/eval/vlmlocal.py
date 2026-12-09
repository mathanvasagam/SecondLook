"""T34: the T33 probe tasks against a local llama-server (HTTP), instead of a transformers model.

`LlamaBackend` answers the same three questions as `vlmprobe.ModelRunner`: letter probabilities for an options
prompt, P(yes) for a yes/no prompt, and free text. Frames are JPEG bytes sent as images of ONE chat message, in
time order. Scoring uses one generated token and the server's top token probabilities (as `vlm.mcq` does).
A wanted token that is not in the returned list counts as probability 0, and the misses are counted.
"""
from __future__ import annotations

import base64
import math
import time

import httpx
import numpy as np

from secondlook.eval import vlmprobe as vp
from secondlook.eval.charades import auroc
from secondlook.eval.vlmprobe import LETTERS, NO_WORDS, SPAN_S, YES_WORDS, frames_note


class BackendError(RuntimeError):
    pass


def top_probs(resp: dict) -> dict[int, float]:
    """{token id: probability} from the first generated token's top log-probabilities."""
    try:
        top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        return {int(t["id"]): math.exp(float(t["logprob"])) for t in top}
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise BackendError(f"unexpected response shape: {e!r}") from e


def letter_distribution(by_id: dict[int, float], letter_ids: list[int]) -> tuple[list[float], int]:
    """Renormalised over the letters found; a missing letter gets 0. -> (probs, number of missing letters)."""
    raw = [by_id.get(i, 0.0) for i in letter_ids]
    miss = sum(i not in by_id for i in letter_ids)
    z = sum(raw)
    return ([x / z for x in raw] if z > 0 else raw), miss


def yes_probability(by_id: dict[int, float], yes_ids: list[int], no_ids: list[int]) -> tuple[float, int]:
    """P(yes) = yes mass / (yes mass + no mass); 0.5 if neither is listed. -> (p, number of missing tokens)."""
    y = sum(by_id.get(i, 0.0) for i in yes_ids)
    n = sum(by_id.get(i, 0.0) for i in no_ids)
    miss = sum(i not in by_id for i in (*yes_ids, *no_ids))
    return (y / (y + n) if y + n > 0 else 0.5), miss


class LlamaBackend:
    def __init__(self, base_url: str, span_s: float = SPAN_S, top_logprobs: int = 20, timeout_s: float = 120.0,
                 client: httpx.Client | None = None) -> None:
        self.http = client or httpx.Client(base_url=base_url, timeout=timeout_s)
        self.span_s, self.top_logprobs = span_s, top_logprobs
        self._ids: dict[str, int] = {}
        self.calls = 0
        self.missing_tokens = 0        # wanted tokens absent from the returned top list
        self.empty_calls = 0           # calls where no wanted token was listed at all
        self.secs: list[float] = []
        self.letter_ids = [self._tok(x) for x in LETTERS]
        self.yes_ids = sorted({t for w in YES_WORDS if (t := self._tok(w, single_only=True)) is not None}) or [self._tok("yes")]
        self.no_ids = sorted({t for w in NO_WORDS if (t := self._tok(w, single_only=True)) is not None}) or [self._tok("no")]

    def _tok(self, s: str, single_only: bool = False) -> int | None:
        if s not in self._ids:
            r = self.http.post("/tokenize", json={"content": s, "add_special": False}).json()
            toks = r.get("tokens")
            if not isinstance(toks, list) or not toks:
                raise BackendError(f"cannot tokenize {s!r}: {r}")
            if single_only and len(toks) != 1:
                return None
            self._ids[s] = int(toks[0])
        return self._ids[s]

    def body(self, frames: list[bytes], prompt: str, max_tokens: int, logprobs: bool) -> dict:
        """Chat request: all frames, in the given (time) order, as images, then one text part."""
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f).decode()}}
                   for f in frames]
        content.append({"type": "text", "text": frames_note(len(frames), self.span_s) + prompt})
        b: dict = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}
        if logprobs:
            b.update(logprobs=True, top_logprobs=self.top_logprobs)
        return b

    def _post(self, body: dict) -> dict:
        t0 = time.perf_counter()
        r = self.http.post("/v1/chat/completions", json=body)
        self.secs.append(time.perf_counter() - t0)
        self.calls += 1
        if r.status_code != 200:
            raise BackendError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def letters(self, frames: list[bytes], prompt: str, n: int) -> list[float]:
        by_id = top_probs(self._post(self.body(frames, prompt, 1, True)))
        p, miss = letter_distribution(by_id, self.letter_ids[:n])
        self.missing_tokens += miss
        self.empty_calls += miss == n
        return p

    def p_yes(self, frames: list[bytes], prompt: str) -> float:
        by_id = top_probs(self._post(self.body(frames, prompt, 1, True)))
        p, miss = yes_probability(by_id, self.yes_ids, self.no_ids)
        self.missing_tokens += miss
        self.empty_calls += miss == len(self.yes_ids) + len(self.no_ids)
        return p

    def describe(self, frames: list[bytes], prompt: str, max_tokens: int = 12) -> str:
        r = self._post(self.body(frames, prompt, max_tokens, False))
        try:
            return str(r["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected response shape: {e!r}") from e

    def stats(self) -> dict:
        # (latency percentiles are computed by the caller from `secs`)
        return {"calls": self.calls, "missing_tokens": self.missing_tokens, "calls_without_any_wanted_token":
                self.empty_calls}


# ------------------------------------------------------------------ the tasks

def pair_counts(items: dict[str, list[dict]], pairs) -> dict:
    """Items per task, and task-A items per pair (with the forward / backward split)."""
    per: dict = {}
    for it in items.get("A", []):
        p = pairs[it["pair"]]
        d = per.setdefault(str(it["pair"]), {"pair": f"{p['forward']['name']} / {p['backward']['name']}",
                                             "n_items": 0, "fwd": 0, "bwd": 0})
        d["n_items"] += 1
        d["fwd" if it["label_fwd"] else "bwd"] += 1
    return {"per_task": {k: len(v) for k, v in items.items()}, "A_per_pair": per}


def pooled_direction(recs: list[dict]) -> dict:
    """Task A over all pairs together: AUROC of P(forward) against the forward label, accuracy at 0.5."""
    a = [r for r in recs if r["task"] == "A"]
    if not a:
        return {"n_items": 0}
    sc = np.array([vp.score_direction(r["orders"]) for r in a])
    lab = np.array([r["label_fwd"] for r in a], dtype=bool)
    au = auroc(sc, lab)
    return {"n_items": len(a), "auroc": None if math.isnan(au) else float(au),
            "accuracy": float(((sc > 0.5) == lab).mean()),
            "position_bias_share": float(np.mean([vp.followed_position(r["orders"]) for r in a]))}


def run_items(be: LlamaBackend, items: dict, frames, classes: dict, pairs, emit, tasks: list[str],
              n_frames: int = 8, budget: vp.Budget | None = None) -> dict:
    """Answer the items in T33 order; `frames(video, t, n)` -> JPEG bytes in time order. Each record goes to emit()."""
    budget = budget or vp.Budget(1e12)

    def timed(fn, *a):
        t0 = time.perf_counter()
        r = fn(*a)
        return r, time.perf_counter() - t0

    def h_a(it):
        fr = frames(it["video"], it["t"], n_frames)
        orders, secs = [], []
        for o in vp.ab_orders(pairs[it["pair"]]):
            p, s = timed(be.letters, fr, vp.prompt_ab(*o["phrases"]), 2)
            orders.append({"fwd_letter": o["fwd_letter"], "p": p})
            secs.append(s)
        emit({"task": "A", "video": it["video"], "t": it["t"], "pair": it["pair"], "label_fwd": it["label_fwd"],
              "orders": orders, "sec": sum(secs) / 2})

    def h_c(it):
        q = vp.prompt_yesno(vp.phrase(classes[it["class"]]))
        p, s = timed(be.p_yes, frames(it["video"], it["t"], n_frames), q)
        emit({"task": "C", "group": it["group"], "video": it["video"], "t": it["t"], "class": it["class"],
              "p_yes": p, "sec": s})

    def h_b(it):
        q = vp.prompt_options([vp.phrase(classes[c]) for c in it["options"]])
        p, s = timed(be.letters, frames(it["video"], it["t"], n_frames), q, len(it["options"]))
        emit({"task": "B", "video": it["video"], "t": it["t"], "options": it["options"], "answer": it["answer"],
              "held_out": it["held_out"], "p": p, "sec": s})

    def h_d(it):
        ans, s = timed(be.describe, frames(it["video"], it["t"], n_frames), vp.DESCRIBE_Q)
        emit({"task": "D", "video": it["video"], "t": it["t"], "answer": ans,
              "active": [classes[c] for c in it["active"]], "sec": s})

    handlers = {"A": h_a, "C": h_c, "B": h_b, "D": h_d}
    order = tuple(t for t in vp.TASK_ORDER if t in tasks and t in handlers)
    return vp.run_tasks(items, handlers, budget, order)
