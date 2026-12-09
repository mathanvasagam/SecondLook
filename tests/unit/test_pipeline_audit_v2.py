"""Unit tests for Pipeline Audit v2 fixes (Memory v2 RAG + Confirmer/BAC-4B/Proposer)."""
import datetime as dt
import math
from types import SimpleNamespace

import torch

from secondlook.eval import vlmprobe
from secondlook.watch import focus
from secondlook.watch import memory as M


def _mvc(monkeypatch):
    monkeypatch.setenv("LV_CONFIRM_INPROC", "1")
    import modal_vjlm_confirm as MVC
    return MVC


def _utc_ms(y, m, d, hh=0, mm=0, ss=0, offset_min=330) -> int:
    return int(dt.datetime(y, m, d, hh, mm, ss, tzinfo=dt.UTC).timestamp() * 1000) - offset_min * 60_000


def test_parse_clock_range_and_resolve_time2():
    now = _utc_ms(2026, 12, 1, 14, 10, 0, 330)
    lo, hi, why = M.resolve_time2(
        M.TimeSpec(kind="relative", amount=13.0, unit="second"),
        now, 330, "What was someone doing between 13:59:51 and 14:00:03?",
    )
    assert why is None
    assert lo == _utc_ms(2026, 12, 1, 13, 59, 51, 330)
    assert hi == _utc_ms(2026, 12, 1, 14, 0, 3, 330)


def test_near_pick_chronological_order():
    frames = [SimpleNamespace(t_ms=t) for t in (1000, 3000, 5000, 7000, 9000)]
    picked = M.near_pick(frames, at_ms=9000, n=4, stride_s=2.0)
    assert [f.t_ms for f in picked] == [3000, 5000, 7000, 9000]


def test_context_excludes_90s_appearance_pollution(tmp_path):
    now = _utc_ms(2026, 12, 1, 14, 10, 0, 330)
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        mem.observe_appearance(session="s1", person="P1", text="wearing a red shirt", t_ms=now - 60_000)
        mem.observe_caption(session="s2", person="P3", text="drinking water", t_ms=now - 5_000)
        mem.flush(5.0)
        asker = M.PastAsker(mem, lambda *a: "{}", clock=lambda: now / 1000.0)
        rows = asker.context(now - 10_000, now, [], None)
        assert all(r["source"] != "appearance" for r in rows)
        assert any(r["person"] == "P3" for r in rows)
    finally:
        mem.close()


def test_focus_sam_primary_s_within_attrib_gap():
    sp = focus.SessionPeople(SimpleNamespace())
    assert sp.sam_primary_s <= 0.6


def test_vjepa_preprocess_preserves_widescreen_aspect_letterbox(monkeypatch):
    MVC = _mvc(monkeypatch)
    # 16:9 widescreen frame (180x320) with bright pixels on the far-left edge (x=0..10)
    frames = torch.zeros(3, 2, 180, 320, dtype=torch.float32)
    frames[:, :, :, :10] = 1.0
    out = MVC.preprocess_frames(frames, size=384)
    assert out.shape == (3, 2, 384, 384)
    # Far-left edge must survive in the letterboxed output (center-crop would have destroyed it)
    assert out[0, 0, 192, 2].item() > out[0, 0, 192, 192].item()


def test_bac4b_conditional_softmax_and_abstain(monkeypatch):
    MVC = _mvc(monkeypatch)
    # High A over B, moderate C (< 0.5) -> conditional P(A | A or B) > 0.8
    assert MVC.p_yes([2.0, 0.0, 1.5]) > 0.85
    # High C (>= 0.5, "not enough evidence") -> abstains (0.0)
    assert MVC.p_yes([1.0, 0.0, 3.0]) == 0.0
    assert math.isclose(MVC.CROP_SCALE, 1.8)


def test_vlmprobe_leading_space_yes_no():
    assert " yes" in vlmprobe.YES_WORDS and " no" in vlmprobe.NO_WORDS


def test_loop_joint_gate_uses_entry_proposer_prob():
    """P0 regression: _finish_entry must read proposer probability `p` from e['alerts'], not pend.get('p')."""
    from secondlook.watch import loop as L

    events: list[dict] = []
    wl = L.WatchLoop.__new__(L.WatchLoop)
    wl.clock = SimpleNamespace(now=lambda: 10.0)
    wl.t0 = 0.0
    wl.confirm = SimpleNamespace(min_p=0.8, joint_gate=True)
    wl.confirm_stats = {}
    wl.scope_stats = {"everyone": {}}
    wl.drop_stats = {}
    wl.veto_reasons = {}
    wl._plock = __import__("threading").Lock()
    wl.on_error = "open"
    wl.gate_log = []
    wl.emit = events.append
    wl._rule_exists = lambda lb: True
    wl._who = lambda lb: {}
    wl._confirm_note = lambda lb: {}
    wl._warm = lambda pend: {}
    wl._pc_rule = lambda lb: False
    wl._attrib_gate = lambda lb, end, pre: {}
    wl._ground = lambda lb, end, pre=None: {}
    wl._emitted = lambda lb, end: None
    wl._deliver_alert = lambda base, extra, confirm=None, **kw: events.append({"type": "alert", **base, "confirm": confirm})
    wl._gate_note = lambda *a, **k: None
    wl._gates = lambda lb: L.SENS.Gates(min_p=0.8, joint=True, joint_px=0.55, joint_pprop=0.90, need_yes=1, tier="balanced")
    wl._record_confirm = lambda *a, **k: None
    wl._active_at = lambda *a, **k: True
    wl._suppress_check = lambda *a, **k: None
    wl._rule_of = lambda lb: None

    # Proposer p=0.95 + confirmer px=0.60 (< 0.80, >= 0.55) -> MUST pass via joint gate!
    pend = {"end": 5.0, "sent_at": 4.0, "extra": {}, "entries": []}
    entry = {"scope": "everyone", "labels": None, "qi": 0, "alerts": [("fall", 0.95)]}
    wl._finish_entry(entry, pend, {"p_yes": [0.60]}, None, "ok")
    assert any(ev["type"] == "alert" and ev["label"] == "fall" for ev in events)

    # Proposer p=0.95 + confirmer px=0.40 (< 0.55) -> MUST veto!
    events.clear()
    wl._finish_entry(entry, pend, {"p_yes": [0.40]}, None, "ok")
    assert any(ev["type"] == "vetoed" and ev["label"] == "fall" for ev in events)

    # Proposer p=0.85 (< 0.90) + confirmer px=0.60 (< 0.80) -> MUST veto!
    events.clear()
    entry_low = {"scope": "everyone", "labels": None, "qi": 0, "alerts": [("fall", 0.85)]}
    wl._finish_entry(entry_low, pend, {"p_yes": [0.60]}, None, "ok")
    assert any(ev["type"] == "vetoed" and ev["label"] == "fall" for ev in events)


def test_vllm_backend_yn_prompt_only_on_yes_no_not_describe_or_letters():
    """P0 regression: _requests() must NOT append 'Answer yes or no.' to describe()/letters()/tags()."""
    from secondlook.watch.vllm_backend import VllmScorer

    assert VllmScorer._yn_prompt("Is someone falling?") == "Is someone falling? Answer yes or no."
    assert VllmScorer._yn_prompt("Is someone falling? Answer yes or no.") == "Is someone falling? Answer yes or no."

    # Single-token filtering skips multi-token leading-space variants without crashing
    class _FakeTok:
        def encode(self, s, add_special_tokens=False):
            return [1] if s == "yes" else ([2] if s == "no" else [99, 100])

    assert VllmScorer._single_ids(_FakeTok(), vlmprobe.YES_WORDS) == [1]
    assert VllmScorer._single_ids(_FakeTok(), vlmprobe.NO_WORDS) == [2]


def test_bac4b_p_yes_from_logprobs_and_modal_attrib_parity(monkeypatch):
    """P0 regression: bac_vllm p_yes_from_logprobs & modal_attrib use conditional P(A|A or B) + C abstention."""
    MVC = _mvc(monkeypatch)
    assert MVC.p_yes_from_logprobs([2.0, 0.0, 1.5]) > 0.85
    assert MVC.p_yes_from_logprobs([1.0, 0.0, 3.0]) == 0.0
    assert MVC.p_yes_from_logprobs([-math.inf, -math.inf, -math.inf]) == 0.0


def test_vjepa_trt_preprocess_gpu_matches_letterbox_cpu(monkeypatch):
    """P0 regression: gpu_resize path (modal_vjepa_trt.preprocess_gpu) must match letterbox preprocess_frames."""
    MVC = _mvc(monkeypatch)
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    import modal_vjepa_trt as TRT

    raw = torch.zeros(2, 3, 180, 320, dtype=torch.uint8)
    raw[:, :, :, :10] = 255
    cpu = MVC.preprocess_frames(raw.permute(1, 0, 2, 3).float() / 255, size=384)
    gpu = TRT.preprocess_gpu(raw, size=384)
    assert (gpu - cpu).abs().max().item() < 1e-6
    assert gpu[0, 0, 192, 2].item() > gpu[0, 0, 192, 192].item()


def test_memory_clock_range_single_ampm_and_calendar_precedence():
    """P1 regression: single-sided AM/PM and 'yesterday between ...' must resolve accurately."""
    now = _utc_ms(2026, 12, 1, 18, 0, 0, 330)
    lo, hi, why = M.resolve_time2(M.TimeSpec(kind="none"), now, 330, "What happened between 2:10 and 2:15 pm?")
    assert why is None
    assert lo == _utc_ms(2026, 12, 1, 14, 10, 0, 330)
    assert hi == _utc_ms(2026, 12, 1, 14, 15, 0, 330)

    lo2, hi2, why2 = M.resolve_time2(M.TimeSpec(kind="none"), now, 330, "What happened yesterday between 2:10 and 2:15 pm?")
    assert why2 is None
    assert lo2 == _utc_ms(2026, 11, 30, 14, 10, 0, 330)
    assert hi2 == _utc_ms(2026, 11, 30, 14, 15, 0, 330)

    # Day-part phrase ("this afternoon") must not double-add +12h offset to the clock range
    lo3, hi3, why3 = M.resolve_time2(M.TimeSpec(kind="none"), now, 330, "What happened this afternoon between 2:10 and 2:15 pm?")
    assert why3 is None
    assert lo3 == _utc_ms(2026, 12, 1, 14, 10, 0, 330)
    assert hi3 == _utc_ms(2026, 12, 1, 14, 15, 0, 330)


def test_plan2_before_after_does_not_hijack_time_phrases(tmp_path):
    """P1 regression: 'after 2 pm' or 'before yesterday evening' must NOT become plan.anchor."""
    now = _utc_ms(2026, 12, 1, 18, 0, 0, 330)
    mem = M.MemoryStore(tmp_path / "mem.sqlite", clock=lambda: now / 1000.0)
    try:
        stub = lambda *a: '{"intent":"what","person":null,"who":null,"verb":null,"object":null,"anchor":null,"relation":null,"time":{"kind":"none"}}'
        asker = M.PastAsker(mem, stub, clock=lambda: now / 1000.0)
        for q in ("What happened after 2 pm?", "What happened before yesterday evening?", "What happened after December 1?"):
            p = asker.plan2(q)
            assert p.anchor is None, f"time phrase hijacked as anchor for {q!r}: {p.anchor!r}"
    finally:
        mem.close()


def test_strongest_run_no_transitive_drift():
    """P2 regression: cross-hour recency tie-break compares against orig_p, not mutated running p."""
    ms = [
        {"session": "s1", "lo": 0, "hi": 1000, "rank": 0, "p": 0.96},
        {"session": "s2", "lo": 4_000_000, "hi": 4_001_000, "rank": 1, "p": 0.935},
        {"session": "s3", "lo": 8_000_000, "hi": 8_001_000, "rank": 2, "p": 0.91},
    ]
    top, _ = M.strongest_run(ms, lambda m: m["p"])
    # s3 is 0.05 below orig_p (0.96), so s2 (within 0.03 of 0.96) must win, NOT s3!
    assert top["session"] == "s2"


def test_history_search_does_not_truncate_older_matches(tmp_path):
    """P2 regression: HistoryStore.search with `q` must find matching alerts older than limit * 4 rows."""
    from secondlook.watch.history import HistoryStore

    hs = HistoryStore(tmp_path / "hist.sqlite")
    try:
        # Insert 1 old matching alert + 25 newer non-matching alerts, then query with limit=5 (5*4=20 < 25)
        hs.on_event({"type": "alert", "rule": "drinking", "t": 1.0, "p_yes": 0.9,
                     "wall": "2026-11-30T10:00:00Z", "person": "P1", "sentence": "P1 drank water from a mug"})
        for i in range(25):
            hs.on_event({"type": "alert", "rule": "sitting", "t": float(i + 2), "p_yes": 0.9,
                         "wall": f"2026-11-30T11:00:{i:02d}Z", "person": "P1", "sentence": "P1 sat quietly"})
        hs.flush()
        hits = hs.search(q="water", limit=5)
        assert len(hits) == 1 and hits[0]["rule"] == "drinking"
    finally:
        hs.close()
