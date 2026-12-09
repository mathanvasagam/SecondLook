import json
import math
import pathlib
import random
import subprocess
import sys

import httpx
import pytest

from secondlook.eval import vlmlocal as vl
from secondlook.eval import vlmprobe as vp

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOK = {"A": 10, "B": 11, "C": 12, "D": 13, "E": 14, "yes": 20, "Yes": 21, "YES": 22, "no": 30, "No": 31, "NO": 32}


def resp(probs: dict[int, float]) -> dict:
    top = [{"id": i, "token": str(i), "logprob": math.log(p)} for i, p in probs.items()]
    return {"choices": [{"message": {"content": "A"}, "logprobs": {"content": [{"top_logprobs": top}]}}]}


class Fake:
    """Fake llama-server: records the chat bodies, answers from `answer`."""

    def __init__(self, answer):
        self.answer, self.bodies = answer, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            if body["content"].startswith(" "):      # 636dbf2: leading-space yes/no variants; multi-token here, so skipped
                return httpx.Response(200, json={"tokens": [500, 501]})
            return httpx.Response(200, json={"tokens": [TOK[body["content"]]]})
        self.bodies.append(body)
        return httpx.Response(200, json=self.answer(body))


def backend(answer):
    fake = Fake(answer)
    client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(fake))
    return vl.LlamaBackend("http://fake", client=client), fake


def test_letters_parsed_and_renormalised():
    be, _ = backend(lambda b: resp({10: 0.6, 11: 0.2, 99: 0.1}))
    p = be.letters([b"x"], "q", 2)
    assert p == pytest.approx([0.75, 0.25])
    assert be.missing_tokens == 0 and be.calls == 1


def test_missing_token_counts_as_zero_and_is_counted():
    be, _ = backend(lambda b: resp({10: 0.5, 99: 0.3}))
    assert be.letters([b"x"], "q", 3) == pytest.approx([1.0, 0.0, 0.0])
    assert be.missing_tokens == 2 and be.empty_calls == 0
    be2, _ = backend(lambda b: resp({99: 0.3}))
    assert be2.letters([b"x"], "q", 2) == [0.0, 0.0]
    assert be2.empty_calls == 1


def test_p_yes_variants_and_missing():
    be, _ = backend(lambda b: resp({20: 0.3, 21: 0.1, 30: 0.4}))
    assert be.p_yes([b"x"], "q") == pytest.approx(0.5)
    assert be.missing_tokens == 3          # YES, No, NO
    be2, _ = backend(lambda b: resp({99: 0.5}))
    assert be2.p_yes([b"x"], "q") == 0.5 and be2.empty_calls == 1


def test_bad_shape_is_an_error():
    be, _ = backend(lambda b: {"choices": []})
    with pytest.raises(vl.BackendError):
        be.letters([b"x"], "q", 2)


def test_frame_order_and_one_token_in_request():
    be, fake = backend(lambda b: resp({10: 0.5, 11: 0.5}))
    be.letters([b"first", b"second", b"third"], "which?", 2)
    body = fake.bodies[0]
    content = body["messages"][0]["content"]
    urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
    import base64
    assert [base64.b64decode(u.split(",", 1)[1]) for u in urls] == [b"first", b"second", b"third"]
    assert content[-1]["type"] == "text" and content[-1]["text"].endswith("which?")
    assert body["max_tokens"] == 1 and body["logprobs"] is True


def test_run_items_uses_two_orders_and_t33_prompts():
    be, fake = backend(lambda b: resp({10: 0.7, 11: 0.3}))
    pairs = [{"forward": {"id": "c1", "name": "Opening a door"}, "backward": {"id": "c2", "name": "Closing a door"}}]
    items = {"A": [{"task": "A", "video": "v", "t": 5.0, "pair": 0, "label_fwd": 1}]}
    recs = []
    vl.run_items(be, items, lambda v, t, n: [b"a"] * n, {}, pairs, recs.append, ["A"], 4)
    assert len(fake.bodies) == 2
    texts = [b["messages"][0]["content"][-1]["text"] for b in fake.bodies]
    assert texts[0].endswith(vp.prompt_ab("opening a door", "closing a door"))
    assert texts[1].endswith(vp.prompt_ab("closing a door", "opening a door"))
    assert [o["fwd_letter"] for o in recs[0]["orders"]] == ["A", "B"]
    assert vp.score_direction(recs[0]["orders"]) == pytest.approx(0.5)


def test_item_rules_are_t33_rules():
    labels = {"v0": [("c1", 0.0, 10.0), ("c2", 5.0, 10.0), ("c9", 3.0, 8.0)]}
    lengths = {"v0": 12.0}
    pairs = [{"forward": {"id": "c1", "name": "x"}, "backward": {"id": "c2", "name": "y"}}]
    allc = [f"c{i}" for i in range(1, 21)]
    a = vp.build_items({"val": ["v0"]}, labels, lengths, pairs, allc, [], seed=0, per_video=4)
    ref = vp.select_direction(["v0"], labels, lengths, pairs, random.Random(0), 4)
    assert sorted(i["t"] for i in a["A"]) == sorted(i["t"] for i in ref)
    assert len(a["A"]) <= 4
    for i in a["A"]:
        act = vp.active_at(labels["v0"], i["t"])
        assert ("c1" in act) != ("c2" in act) and i["t"] >= vp.MIN_T


def test_dry_run_writes_items_without_a_server(tmp_path):
    if not (ROOT / "data/charades/sample20").is_dir():
        pytest.skip("sample20 videos not present")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/vlm_probe_local.py"), "--videos",
                        str(ROOT / "data/charades/sample20"), "--tasks", "A,B,C,D", "--dry-run", "--out",
                        str(tmp_path)], check=False, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("ITEMS ")
    data = json.loads((tmp_path / "items.json").read_text())
    assert data["counts"]["per_task"]["A"] > 0 and not (tmp_path / "report.json").exists()
