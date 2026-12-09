"""T50: V-JEPA-LM scorer with a stand-in model (no GPU, no download)."""
import numpy as np

from secondlook.eval import vlmprobe as vp


class Fake:
    def __init__(self):
        self.loads, self.encodes, self.chooses = [], 0, []

    def load_video(self, path, start_sec=None, end_sec=None):
        self.loads.append((path, start_sec, end_sec))
        return "frames", "times"

    def encode_video(self, frames, times):
        assert (frames, times) == ("frames", "times")
        self.encodes += 1
        return f"ev{self.encodes}"

    def choose(self, video, question, options, evidence=None):
        assert video is None and evidence is not None
        self.chooses.append((question, list(options), evidence))
        # score of option i = position of the option text "walking" if present: favours that option
        sc = [2.0 if o in ("walking", "yes") else 0.0 for o in options]
        return int(np.argmax(sc)), sc


def test_encode_once_per_clip_and_counts():
    m = Fake()
    s = vp.VjlmScorer(m)
    for q in ("q1", "q2", "q3"):
        s.ask("a.mp4", 0.0, 4.0, q, ["x", "y"])
    s.ask("b.mp4", 1.0, 5.0, "q4", ["x", "y"])
    s.ask("a.mp4", 0.0, 4.0, "q5", ["x", "y"])      # a different clip came between: encoded again
    assert m.encodes == 3 and s.encodes == 3 and s.questions == 5
    assert [c[2] for c in m.chooses][:3] == ["ev1"] * 3
    assert m.loads[0] == ("a.mp4", 0.0, 4.0)
    lat = s.latency()
    assert lat["first_question"]["n"] == 3 and lat["later_question"]["n"] == 2
    assert lat["encode_only"]["n"] == lat["encodes"] == 3


def test_yes_no_maps_scores_to_p_yes():
    m = Fake()
    s = vp.VjlmScorer(m)
    p, scores, _ = s.yes_no("a.mp4", 0, 4, "Is the person eating right now?")
    assert m.chooses[0][1] == ["yes", "no"]
    assert scores == [2.0, 0.0]
    assert abs(p - np.exp(2) / (np.exp(2) + 1)) < 1e-9


def test_option_order_control_uses_both_orders_one_encode():
    pair = {"forward": {"name": "walking"}, "backward": {"name": "running"}}
    orders = vp.ab_orders(pair)
    m = Fake()
    s = vp.VjlmScorer(m)
    out = []
    for o in orders:
        sc, _ = s.ask("a.mp4", 0, 4, vp.VJLM_Q, o["phrases"])
        out.append({"fwd_letter": o["fwd_letter"], "p": vp.softmax_scores(sc)})
    assert m.encodes == 1 and s.questions == 2
    assert [c[1] for c in m.chooses] == [o["phrases"] for o in orders]
    # the fake favours "walking" wherever it sits; scored by letter it follows the content, not the position
    assert out[0]["p"][0] > 0.5 and out[1]["p"][1] > 0.5
    assert vp.score_direction(out) > 0.5 and not vp.followed_position(out)


def test_shards_are_disjoint_and_complete():
    items = {"A": list(range(7)), "C": list(range(3))}
    parts = [vp.shard_items(items, k, 2) for k in range(2)]
    assert sorted(parts[0]["A"] + parts[1]["A"]) == list(range(7))
    assert not set(parts[0]["A"]) & set(parts[1]["A"])
    assert vp.shard_items(items, 0, 1) == items


def test_headwise_encoder_preserves_every_head_and_token(monkeypatch):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    g = torch.Generator().manual_seed(51)
    q, k, v = (torch.randn(2, 13, 9, 8, generator=g).transpose(1, 2) for _ in range(3))

    def forward(q, k, v):
        return sdpa(q, k, v, dropout_p=0.0, is_causal=False)

    cat, chunks = torch.cat, []

    def join(tensors, dim):
        chunks.append([t.shape[dim] for t in tensors])
        return cat(tensors, dim=dim)

    monkeypatch.setattr(torch, "cat", join)
    with sdpa_kernel(SDPBackend.MATH):
        actual = vp._vjlm_headwise(forward)(q, k, v)
        expected = forward(q, k, v)
    assert chunks == [[4, 4, 1]]
    torch.testing.assert_close(actual, expected)


def test_vjlm_rope_preserves_upstream_fp32_values_and_legacy_api():
    from types import SimpleNamespace

    import torch

    class Rotary(torch.nn.Module):
        config = object()
        rope_type = "default"

        def compute_default_rope_parameters(self, config, **kwargs):
            assert config is self.config and kwargs["device"] == torch.device("cpu")
            return torch.tensor([1.0, 0.001234567]), 1.0

    class Legacy(Rotary):
        def compute_default_rope_parameters(self, config, device):
            raise AssertionError("must leave compatible positional API alone")

    rotary, legacy = Rotary(), Legacy()
    vp._vjlm_rope_compat(SimpleNamespace(language_model=torch.nn.ModuleList([legacy, rotary])))
    assert not hasattr(legacy, "_inv_freq_fp32")
    assert torch.equal(rotary._inv_freq_fp32, torch.tensor([1.0, 0.001234567]))
