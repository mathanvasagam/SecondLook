"""T338: ported reproducers for F28-3 (early log tail), F10-C4c / F31-B5 (face gallery saved at shutdown),
and F07-4 / F30-C6 (engine OMP_NUM_THREADS set at container entry)."""
import os
import pathlib
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import modal_live as ML
from secondlook.control import clientlog as CLOG
from secondlook.watch import face as F
from secondlook.watch import live_server as LS
from secondlook.watch.build import FanoutHub
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, WatchCfg

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
KEY = "sesame-t338"


def _make_system(with_tracks: bool = False):
    src = PushSource()
    buf = FrameBuffer(4)
    hub = FanoutHub()
    loop = SimpleNamespace(
        cfg=WatchCfg(), snapshot=list, latest_rule=lambda: None,
        state=lambda: {"rules": [], "running": False, "fps": 0.0, "seq": 0},
        instruct=lambda text: None, reset=lambda: None, stop=lambda: None,
        submit=lambda *a, **kw: None,
        add_rules=False, survive_errors=False,
    )
    if with_tracks:
        loop.tracks = SimpleNamespace(latest=lambda: {"t": None, "persons": []}, recent_frames=list)
    return SimpleNamespace(
        ingest=SimpleNamespace(src=src), buffer=buf, hub=hub, loop=loop,
        start=lambda **kw: None, stop=lambda t=5.0: None, inproc=None, stt=None, tts=None,
    )


class _FakeFaces:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.retention = SimpleNamespace(get=lambda: {"days": 30}, set=lambda d: None)

    def start(self):
        self.started += 1

    def stop(self, timeout=10.0):
        self.stopped += 1

    def list_people(self):
        return []


def _fake_embedder():
    return SimpleNamespace(embed=lambda crops: np.zeros((len(crops), 512), np.float32))


def _live_cls_methods():
    cls = ML.Live._get_user_cls()
    return cls.load._get_raw_f(), cls.web._get_raw_f()


# ---------------------------------------------------------------- F28-3: early log tail in Live.load -> Live.web
def test_f28_3_live_load_installs_tail_and_passes_server_log_to_web(monkeypatch, tmp_path):
    load_fn, web_fn = _live_cls_methods()
    monkeypatch.setenv("LV_LIVE_KEY", KEY)
    monkeypatch.setenv("MODAL_TASK_ID", "ta-t338")
    monkeypatch.setattr(ML.modal.Dict, "from_name", staticmethod(lambda *a, **kw: {}))
    monkeypatch.setattr(ML, "WEIGHTS_FROM_VOLUME", False)
    monkeypatch.setattr(ML, "start_captions", lambda *a, **kw: None)
    monkeypatch.setattr(ML, "start_memory_v2", lambda *a, **kw: None)
    monkeypatch.setattr(ML, "label_faces", lambda *a, **kw: None)
    monkeypatch.setattr(ML, "label_embedder", lambda *a, **kw: None)
    monkeypatch.setattr(ML, "make_keyframes", lambda *a, **kw: None)
    monkeypatch.setattr(ML, "make_embedders", lambda *a, **kw: None)
    monkeypatch.setattr(LS, "freeze_gc", lambda: None)

    hist = SimpleNamespace(root=str(tmp_path), commit=lambda: None,
                           recent=lambda *a, **k: [], events_since=lambda *a, **k: [])
    sys_obj = _make_system()

    def fake_start_service(cfg, env, commit_hf, commit_data, reload=None, progress=None):
        print("[lv-live] proposer: 1.2 s", flush=True)
        print("[lv-live] start (tracker, memory, ingest, loop): 0.3 s", flush=True)
        return sys_obj, hist

    monkeypatch.setattr(ML, "start_service", fake_start_service)

    inst = SimpleNamespace()
    try:
        load_fn(inst)
        app = web_fn(inst)
        slog = app.state.server_log
        tail = list(slog.tail)
        assert any("[lv-live] proposer: 1.2 s" in line for line in tail), f"load steps missing from tail: {tail}"
        assert any("[lv-live] start (" in line for line in tail), f"start step missing from tail: {tail}"
        assert isinstance(sys.stdout, CLOG.TailTee) and not isinstance(sys.stdout.inner, CLOG.TailTee)
    finally:
        slog = getattr(inst, "slog", None)
        if slog is not None:
            slog.uninstall_tail()


# ---------------------------------------------------------------- F10-C4c / F31-B5: FaceMemory.stop at shutdown
def test_f10_c4c_face_memory_stopped_on_app_shutdown():
    faces = _FakeFaces()
    app = LS.create_live_app(_make_system(with_tracks=True), KEY, embedder=_fake_embedder(), faces=faces)
    with TestClient(app):
        assert faces.started == 1
    assert faces.stopped >= 1, "PersonLabels.stop / FaceMemory.stop never runs at shutdown (dirty gallery not saved)"


def test_f10_c4c_modal_live_shutdown_stops_labels_before_history():
    order = []
    labels = SimpleNamespace(stop=lambda: order.append("labels"))
    system = SimpleNamespace(stop=lambda t: order.append("loop"), inproc=None,
                             loop=SimpleNamespace(labels=labels))
    history = SimpleNamespace(close=lambda: order.append("history"))
    done = ML.shutdown(system, history)
    assert "labels" in done and done.index("labels") < done.index("history")
    assert order == ["loop", "labels", "history"]


def test_f31_b5_live_app_shutdown_saves_dirty_face_memory():
    fm = F.FaceMemory(None, None)
    calls = []
    real_stop = fm.stop
    fm.stop = lambda timeout=10.0: (calls.append(timeout), real_stop(timeout))
    app = LS.create_live_app(_make_system(with_tracks=True), KEY, embedder=_fake_embedder(), faces=fm)
    with TestClient(app) as c:
        assert c.get("/api/faces", headers={"X-LV-Key": KEY}).status_code == 200
    assert calls, "FaceMemory.stop() was not called at app shutdown"


# ---------------------------------------------------------------- F07-4 / F30-C6: OMP_NUM_THREADS at container entry
def test_f07_4_f30_c6_live_load_sets_omp_num_threads_before_engine_start(monkeypatch):
    load_fn, _ = _live_cls_methods()
    monkeypatch.setenv("OMP_NUM_THREADS", str(ML.LIVE_CPU))
    monkeypatch.setenv("MKL_NUM_THREADS", str(ML.LIVE_CPU))
    monkeypatch.setattr(ML.modal.Dict, "from_name", staticmethod(lambda *a, **kw: {}))
    monkeypatch.setattr(ML, "WEIGHTS_FROM_VOLUME", False)

    seen = {}

    def fake_start_service(cfg, env, commit_hf, commit_data, reload=None, progress=None):
        seen["omp"] = os.environ.get("OMP_NUM_THREADS")
        seen["mkl"] = os.environ.get("MKL_NUM_THREADS")
        return _make_system(), SimpleNamespace()

    monkeypatch.setattr(ML, "start_service", fake_start_service)

    inst = SimpleNamespace()
    try:
        load_fn(inst)
    finally:
        slog = getattr(inst, "slog", None)
        if slog is not None:
            slog.uninstall_tail()

    assert seen["omp"] == str(ML.OMP_THREADS) == "2", f"engine started with OMP_NUM_THREADS={seen['omp']}"
    assert seen["mkl"] == str(ML.LIVE_CPU)


def test_f30_c6_thrashing_not_shown_in_measured_cpu():
    bench = LOGS / "t311_bench.out"
    if not bench.exists():
        pytest.skip("stored log logs/t311_bench.out absent")
    text = bench.read_text(errors="ignore")
    cores = [float(x) for x in re.findall(r"cpu use over the last 60 s, in cores: all processes ([\d.]+)", text)]
    if not cores:
        pytest.skip("no cpu use lines in t311_bench.out")
    assert max(cores) < ML.LIVE_CPU
    assert "cgroup quota none" in text
