"""Multiple-choice client for llama-server (blueprint 3.4, 7.2).

One request = one 320x320 crop + a question + lettered options (+ a last "none" option), answered with
one token. The confidence is a softmax over the log-probabilities of the option letters only.
"""
from __future__ import annotations

import base64
import math
import string
import time
from dataclasses import dataclass, field

import httpx

from secondlook.config import VlmCfg

NONE_TEXT = "None of these"


class MCQError(RuntimeError):
    """Malformed server response or unusable server. Never swallowed into a default answer."""


@dataclass
class MCQResult:
    letter: str
    probs: dict[str, float]  # renormalised over the option letters (including the none letter)
    raw: dict = field(repr=False)
    latency_ms: float


def option_letters(n_options: int) -> list[str]:
    """Letters for n options plus the trailing 'none' option."""
    if not 1 <= n_options <= len(string.ascii_uppercase) - 1:
        raise ValueError(f"need 1..25 options, got {n_options}")
    return list(string.ascii_uppercase[: n_options + 1])


def build_prompt(options: list[str], question: str) -> str:
    letters = option_letters(len(options))
    lines = [question.strip()]
    lines += [f"{L}. {o}" for L, o in zip(letters, options)]
    lines.append(f"{letters[-1]}. {NONE_TEXT}")
    lines.append("Answer with the letter only.")
    return "\n".join(lines)


def parse_response(resp: dict, letter_ids: dict[str, int]) -> tuple[str, dict[str, float]]:
    """Raw /v1/chat/completions JSON (with logprobs) -> (best letter, probs over letter_ids).

    Raises MCQError when the shape is unexpected or none of the option letters is among the top
    log-probabilities. Option letters missing from the top list get probability 0.
    """
    try:
        top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        by_id = {int(t["id"]): float(t["logprob"]) for t in top}
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise MCQError(f"unexpected response shape: {e!r}") from e
    found = {L: by_id[i] for L, i in letter_ids.items() if i in by_id}
    if not found:
        raise MCQError("no option letter among the top log-probabilities")
    m = max(found.values())
    w = {L: math.exp(v - m) for L, v in found.items()}
    z = sum(w.values())
    probs = {L: (w[L] / z if L in w else 0.0) for L in letter_ids}
    best = max(probs, key=probs.get)
    return best, probs


class MCQClient:
    """Talks to a running llama-server. Reads the media marker and vision support from /props."""

    def __init__(self, cfg: VlmCfg, timeout_s: float = 60.0):
        self.cfg = cfg
        self.http = httpx.Client(base_url=f"http://{cfg.host}:{cfg.port}", timeout=timeout_s)
        props = self.http.get("/props").json()
        marker = props.get("media_marker")
        if not marker:
            raise MCQError("/props has no media_marker")
        if not props.get("modalities", {}).get("vision"):
            raise MCQError("server reports no vision support (modalities.vision is not true)")
        self.media_marker: str = marker  # server-specific; read, never hard-coded
        self._ids: dict[str, int] = {}

    def letter_ids(self, letters: list[str]) -> dict[str, int]:
        for L in letters:
            if L not in self._ids:
                r = self.http.post("/tokenize", json={"content": L, "add_special": False}).json()
                toks = r.get("tokens")
                if not isinstance(toks, list) or len(toks) != 1:
                    raise MCQError(f"letter {L!r} is not a single token: {r}")
                self._ids[L] = int(toks[0])
        return {L: self._ids[L] for L in letters}

    def chat(self, crop_png: bytes, prompt: str) -> dict:
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(crop_png).decode()}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": 1,
            "temperature": self.cfg.temperature,
            "logprobs": True,
            "top_logprobs": self.cfg.top_logprobs,
        }
        r = self.http.post("/v1/chat/completions", json=body)
        if r.status_code != 200:
            raise MCQError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def close(self) -> None:
        self.http.close()


def ask(client: MCQClient, crop_png: bytes, options: list[str], question: str) -> MCQResult:
    letters = option_letters(len(options))
    ids = client.letter_ids(letters)
    prompt = build_prompt(options, question)
    t0 = time.perf_counter()
    raw = client.chat(crop_png, prompt)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    letter, probs = parse_response(raw, ids)
    return MCQResult(letter=letter, probs=probs, raw=raw, latency_ms=latency_ms)
