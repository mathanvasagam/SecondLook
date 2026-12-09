"""lv-bridge (scripts/lv_bridge.py): motion gate, heartbeat, credential redaction, reading a video through PyAV."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lv_bridge as B


def still(v=100):
    return np.full((240, 320, 3), v, np.uint8)


def test_still_scene_is_a_2fps_heartbeat():
    g = B.MotionGate(fps=8)
    sent = [g.step(still(), i / 8) for i in range(32)]          # 4 s at 8 fps
    assert sum(sent) == 8 and not g.moving


def test_small_change_counts_as_motion_and_holds():
    g = B.MotionGate(fps=8, hold_s=2.0)
    g.step(still(), 0.0)
    f = still()
    f[100:110, 150:160] = 255                                    # a 10x10 patch: 0.13 % of a 320x240 frame
    f[0:12, 0:12] = 255
    assert g.step(f, 0.125) and g.moving
    sent = [g.step(f, 0.125 * k) for k in range(2, 25)]         # still again: full rate during the 2 s hold, then 2 fps
    assert sum(sent[:14]) == 14 and not g.moving


def test_heartbeat_never_below_2fps():
    assert B.MotionGate(fps=8, heartbeat_fps=0.2).heartbeat_fps == 2.0


def test_redact_credentials():
    assert B.redact("open rtsp://admin:secret@10.0.0.5:554/s1 failed") == "open rtsp://***@10.0.0.5:554/s1 failed"


def test_frames_from_a_file_through_pyav(tmp_path):
    pytest.importorskip("av")
    path = str(tmp_path / "clip.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (320, 240))
    for i in range(16):
        f = still()
        if i >= 8:
            f[50:150, (i * 10) % 200:(i * 10) % 200 + 60] = 255     # a moving block in the second half
        w.write(f)
    w.release()
    t = iter(k / 8 for k in range(1000))
    out = []
    for jpeg, ww, hh in B.rtsp_frames(path, B.MotionGate(fps=8), lambda: len(out) >= 200, clock=lambda: next(t)):
        out.append((ww, hh))
        if len(out) >= 9:
            break
    assert out and out[0] == (320, 240)


def test_main_needs_key_and_valid_name(monkeypatch):
    monkeypatch.delenv("LV_LIVE_KEY", raising=False)
    assert B.main(["rtsp://x", "--url", "https://x"]) == 2
    monkeypatch.setenv("LV_LIVE_KEY", "k")
    assert B.main(["rtsp://x", "--url", "https://x", "--name", "bad name!"]) == 2
