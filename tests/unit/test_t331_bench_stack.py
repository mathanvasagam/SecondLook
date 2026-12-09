"""T331 (audit F07-1c, ported from the verification record logs/audit_verify/F07/test_f07.py): the bench builds the stack as
modal_live.start_service does: the confirm stack and the proposer inside `fixed_kv_cache`, then `cap_main_allocator` once."""
import contextlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ.setdefault("LV_LIVE_CONFIRM", "inproc")


def test_start_stack_builds_proposer_inside_fixed_kv_then_caps_once(monkeypatch):
    import bench_charades as B
    import modal_live as L
    from secondlook.watch import vllm_backend as VB
    state = {"fixed": False, "stack_inside": None, "scorer_inside": None, "caps": [], "kv_cfg": None}

    @contextlib.contextmanager
    def fake_fixed(cfg, vllm_mod=None, say=print):
        state["fixed"], state["kv_cfg"] = True, cfg
        try:
            yield None
        finally:
            state["fixed"] = False

    class FakeScorer:
        def __init__(self, *a, **k):
            state["scorer_inside"] = state["fixed"]

    def fake_stack(*a, **k):
        state["stack_inside"] = state["fixed"]
        return object()

    def fake_cap(cfg, say=print, **k):
        state["caps"].append((state["fixed"], state["scorer_inside"]))

    monkeypatch.setattr(VB, "VllmScorer", FakeScorer)
    monkeypatch.setattr(L, "fixed_kv_cache", fake_fixed)
    monkeypatch.setattr(L, "cap_main_allocator", fake_cap)
    monkeypatch.setattr(L, "WEIGHTS_FROM_VOLUME", False)
    monkeypatch.setattr(L, "check_plan", lambda *a, **k: None)
    monkeypatch.setattr(L, "hold_timed_gate", lambda C, waits: object())
    monkeypatch.setattr(L, "load_confirm_stack", fake_stack)
    sysm = B.start_stack(L, lambda: None, lambda: None, say=lambda *a, **k: None)
    assert state["scorer_inside"] is True, "proposer VllmScorer built without fixed_kv_cache (dynamic KV)"
    assert state["stack_inside"] is True, "confirm stack loaded without fixed_kv_cache"
    assert state["kv_cfg"] is sysm.cfg
    assert state["caps"] == [(False, True)], "cap_main_allocator must run once, after the stack is built and the block is left"


def test_modal_live_constants_unchanged():
    import modal_live as L
    assert L.DEFAULT_GIB == 10.2
    assert L.KV_CACHE_BYTES["proposer"] > 0
