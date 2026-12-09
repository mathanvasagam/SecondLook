"""LV_MULTI_CAM (docs/MULTICAM_DESIGN.md, commit 1): LiveCfg.multi_cam and the container environment. No Modal run, no GPU."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L


def test_default_is_one_camera():
    assert L.config_from_env({}).multi_cam == 1
    assert L.config_from_env({"LV_MULTI_CAM": " "}).multi_cam == 1


@pytest.mark.parametrize("v", ["1", "2", "3", "4", " 2 "])
def test_one_to_four_cameras_are_accepted(v):
    assert L.config_from_env({"LV_MULTI_CAM": v}).multi_cam == int(v)


@pytest.mark.parametrize("v", ["0", "5", "-1", "2.5", "two"])
def test_bad_camera_counts_are_errors_at_config_time(v):
    with pytest.raises(ValueError, match="LV_MULTI_CAM"):
        L.config_from_env({"LV_MULTI_CAM": v})


def test_container_env_names_the_cameras_only_above_one():
    one = L.container_env(L.config_from_env({}))
    assert "LV_MULTI_CAM" not in one
    assert one == L.container_env(L.config_from_env({"LV_MULTI_CAM": "1"}))
    two = L.container_env(L.config_from_env({"LV_MULTI_CAM": "2"}))
    assert two.pop("LV_MULTI_CAM") == "2"
    assert two == one


def test_several_cameras_need_the_in_process_confirmer():
    assert L.config_from_env({"LV_LIVE_CONFIRM": "remote"}).multi_cam == 1
    with pytest.raises(ValueError, match="LV_MULTI_CAM=2 needs LV_LIVE_CONFIRM=inproc"):
        L.config_from_env({"LV_LIVE_CONFIRM": "remote", "LV_MULTI_CAM": "2"})
    assert L.config_from_env({"LV_LIVE_CONFIRM": "inproc", "LV_MULTI_CAM": "2"}).multi_cam == 2
