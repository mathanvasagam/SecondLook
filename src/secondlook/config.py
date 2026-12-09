"""Config loading (blueprint 7.3). Unknown keys anywhere are errors.

A file may contain `extends: other.yaml` (path relative to the file); the parent is loaded first and
the child is deep-merged over it.
"""
from __future__ import annotations

import pathlib
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PhoneCfg(_M):
    host: str | None = None
    port: int = 8080
    path: str = "/video"
    width: int = 1280
    height: int = 720
    quality: int = 95
    adb_forward: bool = True
    connect_timeout_s: float = 5
    stale_ms: int = 500


class CameraCfg(_M):
    source: Literal["device", "phone_usb", "phone_wifi", "video"] = "device"
    video_path: str | None = None
    phone: PhoneCfg = PhoneCfg()
    index: int = 0
    backend: Literal["auto", "v4l2", "dshow", "msmf"] = "auto"
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    buffer_size: int = 1


class MediaPipeCfg(_M):
    pose_model: str = "models/pose_landmarker_lite.task"
    hand_model: str = "models/hand_landmarker.task"
    num_poses: int = 1
    num_hands: int = 2
    delegate: Literal["cpu", "gpu"] = "cpu"
    min_detect: float = 0.5
    min_presence: float = 0.5
    min_track: float = 0.5
    max_queue: int = 2


class PersonViewCfg(_M):
    size: int = 224
    rate_hz: float = 10
    pad: float = 0.15


class InteractionViewCfg(_M):
    size: int = 224
    rate_hz: float = 15
    pad: float = 0.35
    min_side: int = 160


class FullViewCfg(_M):
    size: int = 224
    rate_hz: float = 2


class ViewsCfg(_M):
    person: PersonViewCfg = PersonViewCfg()
    interaction: InteractionViewCfg = InteractionViewCfg()
    full: FullViewCfg = FullViewCfg()


class EncoderCfg(_M):
    backend: Literal["open_clip", "perception_models"] = "open_clip"
    model: str = "hf-hub:timm/PE-Core-B-16"
    official_name: str = "PE-Core-B16-224"
    device: str = "cuda"
    dtype: Literal["fp16", "fp32", "bf16"] = "fp16"
    compile: bool = False
    text_device: str = "cpu"


class BankCfg(_M):
    phrases_file: str = "assets/phrases/bank_v1.tsv"
    templates: list[str] = [
        "a person {c}.",
        "a video of a person {c}.",
        "a webcam view of someone {c}.",
        "a photo of a person {c}.",
    ]
    max_tokens: int = 32
    ensemble: Literal["mean_then_normalize"] = "mean_then_normalize"
    file: str = "cache/bank.npz"


class StreamCfg(_M):
    ring_len: int = 64
    windows: list[int] = [4, 8, 16, 32, 64]
    ema_alpha: float = 0.3
    head: str = "frame_mean"  # "frame_mean" or a checkpoint path
    top_k: int = 5  # phrases returned in Scores.top (T6)


class CalibrateCfg(_M):
    idle_seconds: float = 20
    z_threshold: float = 3.5
    persistence_updates: int = 3
    clusters_file: str | None = None


class VlmCfg(_M):
    enabled: bool = True
    bin: str = "llama-server"
    model: str | None = None  # None: resolve from the Hugging Face cache (vlm.launcher)
    mmproj: str | None = None
    host: str = "127.0.0.1"
    port: int = 8081
    ngl: int = 99
    ctx: int = 2048
    parallel: int = 1
    flash_attn: Literal["auto", "on", "off"] = "off"  # G7: on/auto differ from off by up to 0.58 nats
    fit: Literal["on", "off"] = "off"
    image_max_tokens: int = 144
    crop_px: int = 320
    options_k: int = 5
    rate_limit_hz: float = 0.5
    margin: float = 0.03  # placeholder on raw cosine until calibration exists; read only by vlm.gate
    audit_hz: float = 0.05  # random audit calls per second; read only by vlm.gate
    top_logprobs: int = 10
    temperature: float = 0
    mmproj_offload: bool = True
    cache_ram_mib: int = 0  # llama-server --cache-ram; its default (8192) grew host RAM by 8.7 MiB/s (M12)


class UiCfg(_M):
    host: str = "127.0.0.1"
    port: int = 8000
    push_hz: float = 30
    panes: list[str] = ["secondlook", "vlm", "pose_baseline"]


class TelemetryCfg(_M):
    gpu_csv: str = "logs/gpu.csv"
    interval_s: float = 1
    latency_csv: str = "logs/latency.csv"


class CacheCfg(_M):
    fps: float = 8
    shard_mb: int = 1000
    out_dir: str = "shards/"
    decoder: Literal["torchcodec", "pyav", "decord"] = "torchcodec"
    workers: int = 3
    views: list[str] = ["person", "interaction", "full"]


class Config(_M):
    seed: int = 0
    camera: CameraCfg = CameraCfg()
    mediapipe: MediaPipeCfg = MediaPipeCfg()
    views: ViewsCfg = ViewsCfg()
    encoder: EncoderCfg = EncoderCfg()
    bank: BankCfg = BankCfg()
    stream: StreamCfg = StreamCfg()
    calibrate: CalibrateCfg = CalibrateCfg()
    vlm: VlmCfg = VlmCfg()
    ui: UiCfg = UiCfg()
    telemetry: TelemetryCfg = TelemetryCfg()
    cache: CacheCfg = CacheCfg()


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_raw(path: pathlib.Path, seen: tuple[pathlib.Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config 'extends' cycle at {path}")
    data = yaml.safe_load(path.read_text())
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise TypeError(f"config {path} must be a mapping at top level")
    parent = data.pop("extends", None)
    if parent is not None:
        data = _deep_merge(_load_raw(path.parent / parent, seen + (path,)), data)
    return data


def load_config(path: str | pathlib.Path) -> Config:
    """Load a YAML config; raises pydantic.ValidationError on any unknown or invalid key."""
    return Config.model_validate(_load_raw(pathlib.Path(path)))
