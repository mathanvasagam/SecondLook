"""T233 arm A5 of scripts/modal_live.py (`yolo_bench`): box matching, the parity gate, the time split, the tracking loop and the export
fallback, with fakes (no GPU, no TensorRT, no Modal run)."""
import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_live as L


def test_match_boxes_is_one_to_one_by_best_iou():
    a = [[0, 0, 10, 10], [20, 20, 30, 30]]
    b = [[21, 20, 31, 30], [0, 0, 10, 10], [100, 100, 110, 110]]
    m = L.match_boxes(a, b)
    assert len(m) == 2 and m[0] == 1.0 and m[1] == pytest.approx(90 / 110)
    assert L.match_boxes([[0, 0, 1, 1]], [[5, 5, 6, 6]]) == []


def test_yolo_parity_gate():
    box = [0, 0, 10, 10]
    ref = [[box]] * 100
    assert L.yolo_parity(ref, [[box]] * 100)["pass"]
    one_off = [[box]] * 99 + [[box, [50, 50, 60, 60]]]           # one frame with an extra person: 99% same count
    p = L.yolo_parity(ref, one_off)
    assert p["same_count_share"] == 0.99 and p["pass"]
    two_off = [[box]] * 98 + [[]] * 2
    p = L.yolo_parity(ref, two_off)
    assert p["same_count_share"] == 0.98 and not p["pass"] and p["worst_frame_iou"] == 0.0 and p["worst_frame"] == 98
    shifted = [[[1, 0, 11, 10]]] * 100                           # IoU 9/11 = 0.82 on every box
    assert not L.yolo_parity(ref, shifted)["pass"]
    assert L.yolo_parity([[]], [[]])["mean_iou"] is None and not L.yolo_parity([[]], [[]])["pass"]
    with pytest.raises(ValueError):
        L.yolo_parity([[]], [])


def test_split_times_puts_the_rest_on_the_tracker():
    s = L.split_times(12.0, {"preprocess": 1.0, "inference": 6.0, "postprocess": 2.0})
    assert s == {"wall_ms": 12.0, "preprocess_ms": 1.0, "model_ms": 6.0, "postprocess_ms": 2.0, "tracker_rest_ms": 3.0}
    assert L.split_times(1.0, {})["tracker_rest_ms"] == 1.0


class FakeYolo:
    def __init__(self):
        self.calls = []

    def track(self, frame, **kw):
        self.calls.append(kw)
        return [_Res({"preprocess": 0.5, "inference": 2.0, "postprocess": 0.5})]


class _Boxes:
    def __init__(self):
        self.xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([[1.0, 2, 3, 4]])))

    def __len__(self):
        return 1


class _Res:
    def __init__(self, speed):
        self.boxes, self.speed = _Boxes(), speed


def test_track_clips_persists_within_a_clip_and_drops_warmup():
    m = FakeYolo()
    clips = {"c1": [None] * (L.YOLO_WARMUP + 3), "c2": [None] * (L.YOLO_WARMUP + 1)}
    boxes, times = L.track_clips(m, clips, {"quantize": 16})
    assert [c["persist"] for c in m.calls[: L.YOLO_WARMUP + 3]] == [False] + [True] * (L.YOLO_WARMUP + 2)
    assert m.calls[L.YOLO_WARMUP + 3]["persist"] is False and m.calls[0]["quantize"] == 16 and m.calls[0]["tracker"] == "bytetrack.yaml"
    assert boxes["c1"][0] == [[1.0, 2.0, 3.0, 4.0]] and len(times) == 4
    st = L.time_stats(times)
    assert st["model_ms"]["p50"] == 2.0 and st["wall_ms"]["n"] == 4


def test_export_engine_falls_back_to_half_and_reuses_a_kept_engine(tmp_path):
    made = tmp_path / "made.engine"
    made.write_bytes(b"engine")
    tried = []

    class M:
        def export(self, **kw):
            tried.append(kw)
            if "quantize" in kw:
                raise SyntaxError("'quantize' is not a valid YOLO argument")
            return str(made)
    r = L.export_engine(M(), str(tmp_path / "vol"), say=lambda *a, **k: None)
    assert r["built"] and r["fp16_arg"] == {"half": True} and len(r["errors"]) == 1
    assert tried[1]["format"] == "engine" and tried[1]["imgsz"] == L.YOLO_IMGSZ
    assert (tmp_path / "vol" / "yoloe-26s-seg.engine").read_bytes() == b"engine"
    again = L.export_engine(M(), str(tmp_path / "vol"))
    assert not again["built"] and len(tried) == 2


def test_export_engine_raises_when_no_spelling_works(tmp_path):
    class M:
        def export(self, **kw):
            raise RuntimeError("no TensorRT")
    with pytest.raises(RuntimeError, match="export failed"):
        L.export_engine(M(), str(tmp_path), say=lambda *a, **k: None)
