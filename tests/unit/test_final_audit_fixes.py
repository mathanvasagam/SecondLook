"""Regression unit tests for the final full-branch audit fixes on `product-upgrade`."""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from secondlook.control import jobs as J
from secondlook.control import runner as R
from secondlook.watch import confirm as C
from secondlook.watch import face as F
from secondlook.watch import history as H
from secondlook.watch import loop as L
from secondlook.watch import memory as M
from secondlook.watch import routines as RT
from secondlook.watch import temporal as TM
from secondlook.watch import tick as TK
from secondlook.watch import vllm_backend as VB
from secondlook.watch import zones as ZN

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "secondlook" / "control" / "static" / "ui"


def _sample(val: float = 1.0, t: float = 1.0) -> F.FaceSample:
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = val
    return F.FaceSample(emb, 0.9, "frontal", t, 1_700_000_000.0 + t)


def test_face_memory_records_session_when_bound_before_first_face(tmp_path):
    """P0 regression: bind(track, 'P1') before first face must still record session_id in aliases()['Mom']['person_ids']."""
    saved = []
    fm = F.FaceMemory(
        detector=SimpleNamespace(),
        embedder=SimpleNamespace(),
        settings_path=tmp_path / "face_settings.json",
    )
    fm._saved = lambda: saved.append(1)
    fm.session_id = "sess1"
    fm.bind(10, "P1")  # track bound BEFORE any face sample arrives (live demo order)
    fm.add_sample(10, _sample(1.0, t=2.0))
    fm.set_alias("P1", "Mom", {"by": "the person", "date": "2026-12-02"})
    al = fm.aliases()
    assert "Mom" in al
    assert "P1@sess1" in al["Mom"]["person_ids"]

    # P1: set_retention raising retention writes atomically and calls _saved even when 0 people purged
    saved.clear()
    fm.set_retention("always")
    assert saved and json.loads((tmp_path / "face_settings.json").read_text())["retention"] == "always"

    # P1: forget_all only blocks LIVE labels, not historical non-live ones
    fm.release("P1")
    fm.forget_all()
    assert "P1" not in fm.blocked


def test_history_forget_person_and_purge_checkpoint_wal_before_seal(tmp_path):
    """P0 regression: forget_person() & purge_now() must checkpoint WAL before EncryptedSqlite.seal()."""
    import shutil
    key = os.urandom(32)
    root1 = tmp_path / "r1"
    hs = H.HistoryStore(root1, key=key)
    try:
        hs.on_event({"type": "alert", "rule": "fall", "t": 1.0, "p_yes": 0.9,
                     "wall": "2026-12-01T10:00:00Z", "person": "P1", "sentence": "P1 tripped"})
        hs.flush()
        sid = hs.session_id
        touched = hs.forget_person([f"P1@{sid}"])
        assert len(touched) == 1
        # Copy ONLY the sealed encrypted history.sqlite BEFORE hs.close() to simulate container crash/restart
        root2 = tmp_path / "r2"
        root2.mkdir()
        shutil.copy2(root1 / "history.sqlite", root2 / "history.sqlite")
    finally:
        hs.close()

    hs2 = H.HistoryStore(root2, key=key)
    try:
        # "tripped" was in sentence (which forget_person must clear), and person must be None
        assert hs2.search(q="tripped", limit=10) == []
        rows = hs2.search(q="fall", limit=10)
        assert len(rows) == 1 and rows[0]["person"] is None and rows[0]["sentence"] is None
    finally:
        hs2.close()


def test_history_search_excludes_suppressed_alerts(tmp_path):
    """P1 regression: HistoryStore.search must exclude suppressed false-alarm alerts."""
    hs = H.HistoryStore(tmp_path)
    try:
        hs.on_event({"type": "alert", "rule": "fall", "t": 1.0, "p_yes": 0.9,
                     "wall": "2026-12-01T10:00:00Z", "person": "P1", "sentence": "P1 fell"})
        hs.on_event({"type": "alert_suppressed", "rule": "fall", "t": 2.0, "p_yes": 0.9,
                     "wall": "2026-12-01T10:00:05Z", "person": "P2", "sentence": "P2 false fall"})
        hs.flush()
        hits = hs.search(q="fall", limit=10)
        assert len(hits) == 1 and hits[0]["person"] == "P1"
    finally:
        hs.close()


def test_tick_auto_step_does_not_blackout_above_375ms():
    """P0 regression: LV_STEP_S=auto with 0.6s window spacing (proposer > 0.375s) must still alert."""
    sc = TK.schedule({"LV_STEP_S": "auto"})
    mg = TK.max_gap_s(sc)
    # Consecutive windows 0.6s apart (e.g. mean proposer 0.45s / 0.75 duty = 0.6s)
    h = [(4.0, 0.9, 0.1), (4.6, 0.9, 0.1)]
    ok, _ = TK.while_gate_s(h, False, TK.yes_s(1), smooth=sc.smooth, max_gap_s=mg)
    assert ok is True
    assert TK.alert_times_s(h, TK.yes_s(1), smooth=sc.smooth, max_gap_s=mg) == [4.6]


def test_modal_live_fixed_kv_cache_wraps_async_engine_args_and_feature_switches(monkeypatch):
    """P0/P1 regression: fixed_kv_cache wraps AsyncEngineArgs; container_env forwards feature switches."""
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")
    import modal_live as ML

    seen_async = {}

    class _FakeAsyncArgs:
        def __init__(self, **kw):
            seen_async.update(kw)

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = lambda *a, **kw: None
    fake_eng = types.ModuleType("vllm.engine")
    fake_au = types.ModuleType("vllm.engine.arg_utils")
    fake_au.AsyncEngineArgs = _FakeAsyncArgs
    monkeypatch.setitem(sys.modules, "vllm.engine", fake_eng)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", fake_au)

    cfg = ML.CFG
    with ML.fixed_kv_cache(cfg, vllm_mod=fake_vllm, say=lambda *a, **k: None):
        fake_au.AsyncEngineArgs(model=cfg.model)
    assert "kv_cache_memory_bytes" in seen_async
    assert fake_au.AsyncEngineArgs is _FakeAsyncArgs

    monkeypatch.setenv("LV_ACI", "on")
    monkeypatch.setenv("LV_SUPPRESS", "on")
    monkeypatch.setenv("LV_NOTIFY", "1")
    env = ML.container_env(cfg)
    assert env["LV_ACI"] == "on" and env["LV_SUPPRESS"] == "on" and env["LV_NOTIFY"] == "1"


def test_async_proposer_timeout_raises_runtime_error_not_unavailable():
    """P1 regression: hung AsyncProposerEngine raises RuntimeError so EngineGuard restarts it."""
    class _SlowEngine:
        async def generate(self, prompt, sp, rid, priority=0):
            await asyncio.sleep(5.0)
            yield None

    eng = VB.AsyncProposerEngine(lambda: _SlowEngine(), result_s=0.05)
    try:
        with pytest.raises(RuntimeError, match="timed out") as ei:
            eng.generate_many([{"prompt": "hi"}, {"prompt": "hi2"}], SimpleNamespace())
        assert not isinstance(ei.value, VB.EngineUnavailable)
    finally:
        eng.shutdown()


def test_zone_removal_not_hijacked_and_held_for_breaks_on_gap(tmp_path):
    """P1 regressions: zone removal phrasing ignored by _zone_item; held_for breaks on camera stall gaps."""
    wl = L.WatchLoop.__new__(L.WatchLoop)
    zs = ZN.ZoneStore(tmp_path / "zones.json")
    zs.set("", [{"name": "door", "kind": "zone", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    wl.zone_store = zs
    wl.zone_key = ""
    assert wl._zone_item("stop alerting when someone enters the door zone") is None
    assert wl._zone_item("remove enters the door zone") is None
    # only a removal is left to the planner: a zone rule that mentions "ignore", "clear" or "don't" later on is still a zone rule
    assert L.ZONE_REMOVAL.search("please don't tell me about the door zone")
    assert L.ZONE_REMOVAL.search("I no longer need the door zone alert")
    for keep in ("tell me when someone enters the door zone, ignore the cat", "tell me when someone stands in the clear zone",
                 "tell me when someone enters the door zone and don't repeat it"):
        assert not L.ZONE_REMOVAL.search(keep), keep

    # Camera stalled for 30s between two isolated yes windows -> must NOT report 32s hold!
    runs = [(4.0, True), (34.0, True)]
    assert TM.held_for(runs, max_gap_s=4.0) == pytest.approx(2.0)

    # FramePusher.reset() clears stale session timestamps
    fp = C.FramePusher(SimpleNamespace(), lambda *a: None, lambda: 0.0)
    fp.until = 12.0
    fp.announced[12.0] = (8.0, 12.0)
    fp._acked_kts.append(12.0)
    fp.reset()
    assert fp.until is None and fp.announced == {} and fp._acked_kts == []


def test_routines_positive_before_not_hijacked_and_lowercase_label():
    """P1 regression: positive 'before 6 AM' watch rule must NOT parse as a routine; 'p1' -> 'P1'."""
    assert RT.parse_routine("Tell me if someone opens a door before 6 AM") is None
    assert RT.parse_routine("Alert me when P1 wakes up before 7 AM") is None
    r = RT.parse_routine("Remind me if P1 has not drunk water by 8 PM")
    assert r is not None and r.person == "P1"
    r2 = RT.Routine(what="drink water", by_min=1200, person="p2")
    assert r2.person == "P2"


def test_memory_how_often_and_stopwords_and_multi_session_target():
    """P1 regressions: 'how often' is a question; 'any'/'some'/'enough' in STOPWORDS; session target mapping."""
    assert M.is_question("how often did Mom drink water today")
    assert {"any", "some", "enough"} <= M.STOPWORDS
    ppl = [{"person": "P1", "person_id": "P1@s1"}, {"person": "P3", "person_id": "P3@s2"}]
    assert M.PastAsker._target_for_session(ppl, "s1") == "P1"
    assert M.PastAsker._target_for_session(ppl, "s2") == "P3"


def test_control_deploy_preserves_notify_and_multicam_env():
    """P0 regression: lv-control runner KEEP_ENV & jobs._live_deploy_env forward LV_NOTIFY_SECRET / LV_MULTI_CAM."""
    assert "LV_NOTIFY_SECRET" in R.KEEP_ENV and "LV_NOTIFY" in R.KEEP_ENV and "LV_MULTI_CAM" in R.KEEP_ENV
    mgr = J.Manager.__new__(J.Manager)
    mgr.environ = {"LV_NOTIFY": "1", "LV_MULTI_CAM": "2"}
    mgr.control_url = None
    env = mgr._live_deploy_env()
    assert env["LV_NOTIFY_SECRET"] == "1" and env["LV_MULTI_CAM"] == "2"


def test_every_start_deploys_the_tested_features_and_each_can_be_overridden():
    """2 Dec 2026: the best measured latency setup and the false-alarm memory acting are on in every Start's deploy; a value set at
    lv-control's deploy wins, and every one of them reaches the lv-live container (modal_live ARM_SWITCHES / deploy switches)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import modal_control as MC
    import modal_live as ML
    mgr = J.Manager.__new__(J.Manager)
    mgr.control_url = None
    mgr.environ = {}
    env = mgr._live_deploy_env()
    assert {k: env[k] for k in J.FEATURE_DEPLOY} == J.FEATURE_DEPLOY
    assert env["LV_STEP_S"] == "auto" and env["LV_PROPOSER_ASYNC"] == "1" and env["LV_FRAME_SYNC"] == "1" and env["LV_SUPPRESS"] == "on"
    mgr.environ = {"LV_SUPPRESS": "tag", "LV_STEP_S": "2"}
    env = mgr._live_deploy_env()
    assert env["LV_SUPPRESS"] == "tag" and env["LV_STEP_S"] == "2" and env["LV_ENGINE_LOCKS"] == "1"
    assert set(J.FEATURE_DEPLOY) <= set(MC.DEPLOY_SWITCHES)      # an override set at lv-control's deploy reaches the manager
    forwarded = set(ML.ARM_SWITCHES) | set(ML.DEPLOY_SWITCHES)      # what modal_live copies into the lv-live container
    assert set(J.FEATURE_DEPLOY) - {"LV_MULTI_CAM"} <= forwarded      # LV_MULTI_CAM reaches it as LiveCfg.multi_cam (container_env)
    assert J.FEATURE_DEPLOY["LV_MULTI_CAM"] == "2"      # 4 Dec 2026: two cameras in every Start


def test_ui_audit_fixes_via_node():
    """P0/P1 UI regressions verified with Node ES modules."""
    script = f"""
import assert from "node:assert/strict";
import {{ alertView }} from "{(UI / 'lib' / 'model.js').as_uri()}";

// P0: acked: true from history/reload maps to ack object so alert is not unresolved
const a = alertView({{ id: "a1", rule: "fall", wall: "2026-12-01T10:00:00Z", acked: true, acked_by: "Maya" }});
assert.ok(a.ack, "acked alert must have ack object");
assert.equal(a.ack.by, "Maya");
assert.equal(a.ack.t, 0);

const b = alertView({{ id: "a2", rule: "fall", wall: "2026-12-01T10:00:00Z" }});
assert.equal(b.ack, null);
console.log("UI_AUDIT_NODE_OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert "UI_AUDIT_NODE_OK" in res.stdout
