"""Owns a llama-server process (blueprint 3.3). Always stopped: context manager, atexit, explicit stop()."""
from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Self

from secondlook.config import VlmCfg

GGUF_REPO = "Qwen/Qwen3-VL-2B-Instruct-GGUF"
GGUF_FILE = "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
MMPROJ_FILE = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"


def resolve_model_paths(cfg: VlmCfg) -> tuple[str, str]:
    """Config paths win; otherwise look in the local Hugging Face cache (no download)."""
    from huggingface_hub import hf_hub_download

    def one(explicit: str | None, fname: str) -> str:
        if explicit:
            if not Path(explicit).is_file():
                raise FileNotFoundError(f"vlm file from config not found: {explicit}")
            return explicit
        try:
            return hf_hub_download(GGUF_REPO, fname, local_files_only=True)
        except Exception as e:
            raise FileNotFoundError(f"{fname} not in the Hugging Face cache ({e})") from e

    return one(cfg.model, GGUF_FILE), one(cfg.mmproj, MMPROJ_FILE)


def build_command(cfg: VlmCfg, model: str, mmproj: str) -> list[str]:
    """Flags of blueprint 3.3 plus --fit (config, default off) and --cache-ram (DECISIONS 13, default 0)."""
    cmd = [
        cfg.bin, "-m", model, "--mmproj", mmproj,
        "-ngl", str(cfg.ngl), "-c", str(cfg.ctx), "-np", str(cfg.parallel),
        "-fa", cfg.flash_attn, "--image-max-tokens", str(cfg.image_max_tokens),
        "--fit", cfg.fit, "--host", cfg.host, "--port", str(cfg.port),
        "--cache-ram", str(cfg.cache_ram_mib),
    ]
    if not cfg.mmproj_offload:
        cmd.append("--no-mmproj-offload")
    return cmd


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


GROUP_WAIT_S = 20.0


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(proc: subprocess.Popen, wait_s: float = GROUP_WAIT_S) -> None:
    """The group of `proc` (started with start_new_session, so pgid == pid): SIGTERM, wait for every member
    (reaping `proc` on the way), SIGKILL after wait_s."""
    pgid = proc.pid
    if proc.poll() is not None and not _group_alive(pgid):
        return
    for sig, limit in ((signal.SIGTERM, wait_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            proc.poll()                      # reaps the leader; a zombie would keep the group alive
            if not _group_alive(pgid):
                return
            time.sleep(0.05)


class LlamaServer:
    def __init__(self, cfg: VlmCfg, log_path: str | Path | None = "logs/llama_server.log"):
        self.cfg = cfg
        self.log_path = Path(log_path) if log_path else None
        self.proc: subprocess.Popen | None = None
        self._log = None
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self.command: list[str] = []

    def start(self, timeout_s: float = 120.0) -> LlamaServer:
        if self.proc is not None:
            raise RuntimeError("server already started")
        if _port_in_use(self.cfg.host, self.cfg.port):
            raise RuntimeError(f"port {self.cfg.port} on {self.cfg.host} is already in use; not starting")
        model, mmproj = resolve_model_paths(self.cfg)
        self.command = build_command(self.cfg, model, mmproj)
        out = subprocess.DEVNULL
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "wb")  # noqa: SIM115 - closed in stop()
            out = self._log
        self.proc = subprocess.Popen(self.command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self.stop)
        try:
            self._wait_healthy(timeout_s)
        except BaseException:
            self.stop()
            raise
        return self

    def _wait_healthy(self, timeout_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:  # not up yet (connection refused; urllib HTTPError/URLError are OSErrors)
                time.sleep(0)
            time.sleep(0.25)
        raise TimeoutError(f"llama-server not healthy after {timeout_s}s")

    def props(self) -> dict:
        with urllib.request.urlopen(self.base_url + "/props", timeout=5) as r:
            return json.loads(r.read())

    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def stop(self) -> None:
        """Return only when no process of the server's group is left (SIGTERM, wait up to 20 s, then SIGKILL)."""
        proc, self.proc = self.proc, None
        if proc is not None:
            _kill_group(proc)
        if self._log is not None:
            self._log.close()
            self._log = None
        atexit.unregister(self.stop)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
