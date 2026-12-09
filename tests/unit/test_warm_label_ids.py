"""T194: `warm_label_ids` of scripts/modal_vjlm_confirm.py sends one logprob_token_ids request per engine. Fakes only."""
import pytest
from test_confirm_t163 import fresh_module


@pytest.fixture
def mv(monkeypatch):
    return fresh_module(monkeypatch)


class FakeLlm:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def generate(self, requests, sampling, use_tqdm=True):
        self.calls.append((requests, sampling))
        if self.fail:
            raise RuntimeError("boom")
        return [object() for _ in requests]


def test_one_request_per_engine_with_its_label_ids(mv):
    a, b = FakeLlm(), FakeLlm()
    out = mv.warm_label_ids([("BAC-4B", a, [3, 4, 5], "ra"), ("V-JEPA-LM", b, [6, 7], "rb")], log=lambda s: None,
                            make_sampling=lambda ids: ("sampling", tuple(ids)))
    assert a.calls == [(["ra"], ("sampling", (3, 4, 5)))] and b.calls == [(["rb"], ("sampling", (6, 7)))]
    assert set(out["sec"]) == {"BAC-4B", "V-JEPA-LM"} and out["errors"] == []


def test_a_failing_engine_is_recorded_and_the_next_still_runs(mv):
    bad, good = FakeLlm(fail=True), FakeLlm()
    logged = []
    out = mv.warm_label_ids([("a", bad, [1], "r"), ("b", good, [2], "r")], log=logged.append, make_sampling=lambda ids: ids)
    assert list(out["sec"]) == ["b"] and "boom" in out["errors"][0] and any("FAILED" in s for s in logged)
