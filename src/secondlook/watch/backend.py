"""T53: the llama-server backend of the watch loop. `scorer` is `slice1_replay.SliceLlama` (frames first, question
last, cache_prompt on; the first question of a window costs about 0.9 s and later ones about 0.05 s)."""
from __future__ import annotations

import base64

from secondlook.vlm import mcq
from secondlook.watch import ground as G
from secondlook.watch.plan import Plan, plan_chain

DESCRIBE_Q = ("In one short sentence of at most 20 words, say what the person is doing and with what, "
              "as seen in these frames.")
SENTENCE_TOKENS = 40


class LlamaWatchBackend:
    def __init__(self, scorer) -> None:
        self.sl = scorer
        self.be = scorer.be

    def ask(self, system: str, user: str, schema: dict, step: str) -> str:
        """One small text-only call, temperature 0, the answer constrained by `schema`."""
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": 300, "temperature": 0,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": f"plan_{step}", "strict": True, "schema": schema}}}
        r = self.be._post(body)
        return str(r["choices"][0]["message"]["content"])

    def plan(self, instruction: str, current: list[str]) -> Plan:
        return plan_chain(self.ask, instruction, current)

    def score_yes(self, frames: list[bytes], question: str) -> tuple[float, float]:
        y, n, _sec, _miss = self.sl._one(frames, question)
        return y, n

    def score_options(self, frames: list[bytes], question: str, options: list[str]) -> list[float]:
        return list(self.be.letters(frames, mcq.build_prompt(options, question), len(options) + 1))

    def score_tags(self, frames: list[bytes], question: str, tokens: list[str]) -> list[float]:
        """T97: probability of each answer token (first generated token), renormalised over `tokens`."""
        from secondlook.eval.vlmlocal import letter_distribution, top_probs
        by_id = top_probs(self.be._post(self.be.body(frames, question, 1, True)))
        p, _miss = letter_distribution(by_id, [self.be._tok(t) for t in tokens])
        return list(p)

    def describe(self, frames: list[bytes]) -> str:
        return self.be.describe(frames, DESCRIBE_Q, SENTENCE_TOKENS)

    def ground(self, frames: list[bytes], phrase: str) -> list[list[float]]:
        """T301: the grounding call of `vllm_backend.VllmWatchBackend.ground` on the llama-server (the model run_watch.py serves): the
        images, then the prompt alone, temperature 0, the answer constrained by `ground.SCHEMA`. -> 0-1000 boxes."""
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f).decode()}}
                   for f in frames]
        content.append({"type": "text", "text": G.prompt(phrase, len(frames))})
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": G.MAX_TOKENS, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {"name": "ground", "strict": True, "schema": G.SCHEMA}}}
        r = self.be._post(body)
        return G.parse(str(r["choices"][0]["message"]["content"]))
