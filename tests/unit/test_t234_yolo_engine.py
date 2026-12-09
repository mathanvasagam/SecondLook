"""T234: the live tracker loads the YOLOE TensorRT engine (M156) when the engine and its .json match the GPU and the prompts, else the .pt
with one line saying why; the engine path is on by default in the cloud image; the tracker's step ms ends the hold-times line. Fakes only
(no GPU, no ultralytics model, no Modal run)."""
import json
import pathlib
import sys
import types
import typing

import pytest

from secondlook.watch import track as T

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_live as L

GPU = "NVIDIA L40S"


class _Model:
    made: typing.ClassVar[list] = []

    def __init__(self, path, task=None):
        self.path, self.task, self.calls, self.classes = str(path), task, [], None
        _Model.made.append(self)

    def set_classes(self, names, pe):
        self.classes = names

    def get_text_pe(self, names):
        return names

    def track(self, frame, **kw):
        self.calls.append(kw)
        return [types.SimpleNamespace(boxes=None)]


class FakeYOLO(_Model):
    kind = "YOLO"


class FakeYOLOE(_Model):
    kind = "YOLOE"


@pytest.fixture
def fake_ul(monkeypatch):
    _Model.made = []
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO, YOLOE=FakeYOLOE))
    monkeypatch.setattr(T, "_local_assets", lambda: None)
    monkeypatch.setattr(T, "_gpu_name", lambda: GPU)
    monkeypatch.setattr(T, "_cuda_sync", lambda: None)
    return _Model.made


def _engine(tmp_path, gpu=GPU, prompts=T.PROMPTS, meta=True) -> pathlib.Path:
    e = tmp_path / "yoloe-26s-seg.engine"
    e.write_bytes(b"engine")
    if meta:
        T.write_engine_meta(e, T.engine_meta(gpu, prompts))
    return e


def _tracker(env):
    lines = []
    tr = T.PersonTracker(env=env, say=lambda m, **k: lines.append(m))
    return tr, lines


def test_engine_chosen_when_file_and_json_match(fake_ul, tmp_path):
    e = _engine(tmp_path)
    tr, lines = _tracker({T.ENGINE_ENV: str(e)})
    assert tr.backend == "tensorrt" and len(fake_ul) == 1
    m = fake_ul[0]
    assert m.kind == "YOLO" and m.path == str(e) and m.task == "segment" and m.classes is None
    assert lines == [f"[lv-live] tracker backend: TensorRT FP16 engine {e}"]
    tr.update(0.0, object())
    kw = m.calls[0]
    assert "quantize" not in kw and kw["conf"] == T.CONF and kw["tracker"] == "bytetrack.yaml" and kw["device"] == 0
    assert kw["persist"] is False


def test_pytorch_keeps_its_settings_without_an_engine(fake_ul):
    tr, lines = _tracker({})
    m = fake_ul[0]
    assert tr.backend == "pytorch" and m.kind == "YOLOE" and m.classes == T.PROMPTS and m.path == str(T.WEIGHTS)
    assert len(lines) == 1 and lines[0].startswith(f"[lv-live] tracker backend: PyTorch {T.WEIGHTS} (engine not used: ")
    assert "LV_YOLO_ENGINE not set" in lines[0]
    tr.update(0.0, object())
    assert m.calls[0]["quantize"] == 16 and m.calls[0]["conf"] == T.CONF


@pytest.mark.parametrize("case, why", [
    ("missing", "no engine file"),
    ("no_json", "no yoloe-26s-seg.engine.json"),
    ("gpu", "engine gpu 'NVIDIA A10' != 'NVIDIA L40S'"),
    ("prompts", "engine prompts ['person', 'dog'] != ['person']"),
    ("off", "LV_YOLO_ENGINE not set"),
])
def test_fallback_to_the_pt_says_why(fake_ul, tmp_path, case, why):
    if case == "missing":
        env = {T.ENGINE_ENV: str(tmp_path / "none.engine")}
    elif case == "off":
        _engine(tmp_path)
        env = {T.ENGINE_ENV: "0"}
    else:
        e = _engine(tmp_path, gpu="NVIDIA A10" if case == "gpu" else GPU, prompts=["person", "dog"] if case == "prompts" else T.PROMPTS,
                    meta=case != "no_json")
        env = {T.ENGINE_ENV: str(e)}
    tr, lines = _tracker(env)
    assert tr.backend == "pytorch" and [m.kind for m in fake_ul] == ["YOLOE"]
    assert len(lines) == 1 and "tracker backend: PyTorch" in lines[0] and why in lines[0]


def test_an_engine_that_does_not_load_falls_back(fake_ul, tmp_path, monkeypatch):
    e = _engine(tmp_path)

    class Broken(FakeYOLO):
        def __init__(self, *a, **k):
            raise RuntimeError("TensorRT version mismatch")
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Broken, YOLOE=FakeYOLOE))
    tr, lines = _tracker({T.ENGINE_ENV: str(e)})
    assert tr.backend == "pytorch" and "did not load: RuntimeError: TensorRT version mismatch" in lines[0]


def test_unreadable_json_is_refused(tmp_path):
    e = _engine(tmp_path, meta=False)
    T.engine_meta_path(e).write_text("{not json")
    assert "unreadable" in T.engine_problem(e, GPU)
    T.engine_meta_path(e).write_text(json.dumps({"gpu": GPU, "prompts": T.PROMPTS, "imgsz": 320}))
    assert T.engine_problem(e, GPU) == "engine imgsz 320 != 640"


def test_engine_env_is_on_by_default_in_the_cloud_image():
    inproc = L.config_from_env({})
    e = L.container_env(inproc)
    assert inproc.yolo_engine and e["LV_YOLO_ENGINE"] == "/vol/models/yoloe_trt/l40s/yoloe-26s-seg.engine"
    assert e["LV_YOLO_ENGINE"] == f"{L.YOLO_ENGINE_DIR}/{L.YOLO_ENGINE_NAME}"      # where yolo_bench put the M156 engine
    assert L.config_from_env(e) == inproc
    remote = L.config_from_env({"LV_LIVE_GPU": "A100-40GB", "LV_LIVE_CONFIRM": "remote"})
    assert L.container_env(remote)["LV_YOLO_ENGINE"] == "/hf/models/yoloe_trt/a100-40/yoloe-26s-seg.engine"
    off = L.config_from_env({"LV_YOLO_ENGINE": "0"})
    assert not off.yolo_engine and L.container_env(off)["LV_YOLO_ENGINE"] == "0" and L.config_from_env(L.container_env(off)) == off


def test_export_writes_the_json_and_rebuilds_without_a_matching_one(tmp_path, monkeypatch):
    made = tmp_path / "made.engine"
    made.write_bytes(b"engine")
    n = []

    class M:
        def export(self, **kw):
            n.append(kw)
            return str(made)
    meta = T.engine_meta(GPU)
    out = tmp_path / "vol"
    r = L.export_engine(M(), str(out), meta=meta)
    assert r["built"] and json.loads((out / "yoloe-26s-seg.engine.json").read_text()) == meta
    assert T.engine_problem(out / "yoloe-26s-seg.engine", GPU) is None
    assert not L.export_engine(M(), str(out), meta=meta)["built"] and len(n) == 1          # kept: it matches
    assert L.export_engine(M(), str(out), meta=T.engine_meta("NVIDIA A10"))["built"] and len(n) == 2      # other GPU: rebuilt
    (out / "yoloe-26s-seg.engine.json").unlink()
    assert L.export_engine(M(), str(out), meta=meta)["built"] and len(n) == 3              # no .json (the M156 engine): rebuilt


def test_tracker_ms_ends_the_hold_times_line():
    from secondlook.watch import confirm as C
    waits, lines = C.GateWaits(), []
    gate = L.hold_timed_gate(C, waits)
    runner = types.SimpleNamespace(ms=[], tracker=types.SimpleNamespace(backend="tensorrt"))
    r = L.WaitsReporter(waits, lambda m, **k: lines.append(m), period_s=3600, holds=gate.holds, tracker=runner)
    r.report()
    assert lines[1] == "[lv-live] GPU lock hold times: none yet"          # no tracker step yet: no tracker part
    runner.ms += [4.0, 6.0, 5.0]
    r.report()                                                            # a tracker step alone is a change
    assert len(lines) == 4
    assert lines[3] == "[lv-live] GPU lock hold times: none yet | tracker (tensorrt, no lock) n=3 p50=5.0 ms p95=6.0 ms max=6.0 ms"
    r.report()
    assert len(lines) == 4
    assert L.tracker_part(None) is None
