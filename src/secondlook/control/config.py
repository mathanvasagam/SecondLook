"""T225: configs/control.yaml, read here only; unknown keys are errors."""
from __future__ import annotations

import dataclasses
import pathlib

import yaml

PATH = pathlib.Path(__file__).resolve().parents[3] / "configs" / "control.yaml"
DEFAULT_GPU_RATES_USD_H = {
    "A10": 1.1016,
    "L40S": 1.9512,
    "A100-40GB": 2.0988,
    "RTX-PRO-6000": 3.0312,
}


@dataclasses.dataclass(frozen=True)
class ControlCfg:
    max_tries: int = 5
    window_s: float = 60.0
    lock_s: float = 900.0
    ttl_days: float = 30.0
    max_sessions: int = 20
    handoff_ttl_s: float = 60.0
    min_left_usd: float = 3.0
    default_minutes: int = 60
    max_minutes: int = 240
    ready_poll_s: float = 5.0
    ready_timeout_s: float = 480.0      # T241 (C-58): 2.2 x the measured 214 s start (was 1800)
    audit_keep: int = 100
    spend_cache_s: float = 60.0
    beat_s: float = 5.0                 # T241 (C-54, C-55): the job's heartbeat period
    beat_stale_s: float = 120.0         # a job whose heartbeat is older is taken for dead
    extend_minutes: int = 30            # T241 (C-62): POST /api/c/extend without minutes
    pair_ttl_s: float = 120.0           # T241 (C-63): a pairing code works once, this long
    pair_len: int = 8
    spend_check_s: float = 120.0        # T328: re-check live spend estimate in the ready loop
    default_gpu: str = "L40S"           # T328: fallback GPU when LV_LIVE_GPU is unset or unknown
    gpu_margin_usd_h: float = 0.15      # T328: CPU/memory margin added to the GPU hourly rate
    gpu_rates_usd_h: dict[str, float] = dataclasses.field(default_factory=lambda: dict(DEFAULT_GPU_RATES_USD_H))

    @property
    def ttl_s(self) -> float:
        return self.ttl_days * 86400.0

    def gpu_rate_usd_h(self, gpu: str | None = None) -> float:
        """Hourly GPU rate plus CPU/memory margin; missing or unknown GPU falls back to default_gpu."""
        name = (gpu or "").strip() or self.default_gpu
        base = self.gpu_rates_usd_h.get(name, self.gpu_rates_usd_h[self.default_gpu])
        return float(base) + float(self.gpu_margin_usd_h)


_MAP = {"login": {"max_tries": "max_tries", "window_s": "window_s", "lock_s": "lock_s"},
        "session": {"ttl_days": "ttl_days", "max_sessions": "max_sessions"},
        "handoff": {"ttl_s": "handoff_ttl_s"},
        "pair": {"ttl_s": "pair_ttl_s", "length": "pair_len"},
        "jobs": {"min_left_usd": "min_left_usd", "default_minutes": "default_minutes", "max_minutes": "max_minutes",
                 "ready_poll_s": "ready_poll_s", "ready_timeout_s": "ready_timeout_s", "audit_keep": "audit_keep",
                 "spend_cache_s": "spend_cache_s", "beat_s": "beat_s", "beat_stale_s": "beat_stale_s",
                 "extend_minutes": "extend_minutes", "spend_check_s": "spend_check_s",
                 "default_gpu": "default_gpu", "gpu_margin_usd_h": "gpu_margin_usd_h",
                 "gpu_rates_usd_h": "gpu_rates_usd_h"}}


def parse(raw: dict) -> ControlCfg:
    out: dict = {}
    for section, body in (raw or {}).items():
        if section not in _MAP or not isinstance(body, dict):
            raise ValueError(f"control config: unknown section {section!r}")
        for k, v in body.items():
            if k not in _MAP[section]:
                raise ValueError(f"control config: unknown key {section}.{k}")
            out[_MAP[section][k]] = v
    cfg = ControlCfg(**out)
    if cfg.max_tries < 1 or cfg.window_s <= 0 or cfg.lock_s <= 0 or cfg.ttl_days <= 0 or cfg.handoff_ttl_s <= 0:
        raise ValueError("control config: limits must be positive")
    if not 1 <= cfg.default_minutes <= cfg.max_minutes or not 1 <= cfg.extend_minutes <= cfg.max_minutes:
        raise ValueError("control config: default_minutes and extend_minutes must be in 1..max_minutes")
    if cfg.beat_s <= 0 or cfg.beat_stale_s < 3 * cfg.beat_s or cfg.pair_ttl_s <= 0 or not 6 <= cfg.pair_len <= 16:
        raise ValueError("control config: beat_stale_s must be at least 3 x beat_s; pair ttl positive, length 6..16")
    if cfg.spend_check_s <= 0 or cfg.gpu_margin_usd_h < 0:
        raise ValueError("control config: spend_check_s must be positive and gpu_margin_usd_h non-negative")
    if (not isinstance(cfg.gpu_rates_usd_h, dict) or cfg.default_gpu not in cfg.gpu_rates_usd_h
            or any(float(v) <= 0 for v in cfg.gpu_rates_usd_h.values())):
        raise ValueError("control config: gpu_rates_usd_h must be positive and contain default_gpu")
    return cfg


def load(path: pathlib.Path | str | None = None) -> ControlCfg:
    p = pathlib.Path(path) if path else PATH
    return parse(yaml.safe_load(p.read_text()) if p.is_file() else {})
