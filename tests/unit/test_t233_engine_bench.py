"""T233 arm A4 of scripts/modal_live.py (`engine_bench`): the log scan, the vLLM wrapper, the kernel download, the per-engine requests
and the arm runner, with fakes (no GPU, no vLLM, no Modal run)."""
import json
import pathlib
import subprocess
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import modal_live as L


def test_video_zero_only_on_image_engines():
    assert L.video_zero({"image": 8}) == {"image": 8, "video": 0}
    assert L.video_zero({"image": 8, "video": 1}) == {"image": 8, "video": 0}
    assert L.video_zero({"audio": 1}) == {"audio": 1}
    assert L.video_zero(None) is None


@pytest.mark.parametrize("model, label", [("/vol/models/bac4b_merged", "BAC-4B"), ("/vol/models/vjlm_lm_qwen3", "V-JEPA-LM LM"),
                                          ("openai/whisper-large-v3-turbo", "Whisper"), ("Qwen/Qwen3-VL-4B-Instruct", "proposer"),
                                          ("/x/other", "other: other")])
def test_engine_label(model, label):
    assert L.engine_label(model) == label


LOG = """INFO Multi-modal warmup completed in 11.306s
WARNING FlashInfer kernels are disabled: flashinfer-cubin is not installed
INFO Available KV cache memory: 2.75 GiB
INFO GPU KV cache size: 16,384 tokens
INFO Model loading took 8.53 GiB and 4.1 seconds
WARNING jit_monitor: _topk_log_softmax_kernel compiled at warm-up
[engine_bench] measure begin
WARNING jit_monitor: _apply_prompt_embeds_kernel compiled
WARNING FlashInfer top-p/top-k sampling unavailable, falling back
"""


def test_scan_engine_log_splits_at_the_mark():
    s = L.scan_engine_log(LOG)
    assert s["mark_found"] and s["jit_lines_before_mark"] == 1 and s["jit_lines_after_mark"] == 1
    assert "_apply_prompt_embeds_kernel" in s["jit_examples_after_mark"][0]
    assert s["flashinfer_disabled_lines"] == 1 and s["flashinfer_sampler_fallback_lines"] == 1
    assert s["mm_warmup_s"] == [11.306] and s["kv_cache_gib"] == [2.75] and s["kv_cache_tokens"] == [16384.0]
    assert s["model_loading_gib"] == [8.53]
    assert L.scan_engine_log("no mark")["jit_lines_after_mark"] is None


def test_wrap_llm_records_starts_and_only_measured_calls():
    class FakeLLM:
        def __init__(self, model=None, limit_mm_per_prompt=None, gpu_memory_utilization=0.3):
            self.limit = limit_mm_per_prompt
            self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
                cache_config=types.SimpleNamespace(kv_cache_memory_bytes=123, num_gpu_blocks=7)))

        def generate(self, reqs, sp=None):
            return ["out"]
    ticks = iter(range(100))
    rec: dict = {}
    L.wrap_llm(FakeLLM, "video0", rec, clock=lambda: float(next(ticks)), memory=lambda: {"used_mib": 1, "free_mib": 2})
    llm = FakeLLM(model="Qwen/Qwen3-VL-4B-Instruct", limit_mm_per_prompt={"image": 8})
    whisper = FakeLLM(model="openai/whisper-large-v3-turbo", limit_mm_per_prompt={"audio": 1})
    assert llm.limit == {"image": 8, "video": 0} and whisper.limit == {"audio": 1}
    llm.generate([1])                      # not measuring: not recorded
    rec["measuring"] = True
    assert llm.generate([1]) == ["out"]
    e = rec["engines"][0]
    assert e["engine"] == "proposer" and e["start_s"] == 1.0 and e["kv_cache_memory_bytes"] == 123 and e["num_gpu_blocks"] == 7
    assert e["calls"] == [1.0] and rec["engines"][1]["calls"] == []


def test_kernel_download_stops_at_the_first_command_that_works():
    seen = []

    def run(cmd):
        seen.append(cmd)
        rc = 2 if cmd[0] == "vllm" else 0
        return types.SimpleNamespace(returncode=rc, stdout="line1\nline2\n", stderr="")
    r = L.run_kernel_download(run=run)
    assert r["ok"] and [t["cmd"] for t in r["tries"]] == ["vllm download-kernels", "flashinfer download-kernels"]
    assert r["tries"][0]["rc"] == 2 and r["tries"][1]["tail"] == ["line1", "line2"]

    def missing(cmd):
        raise FileNotFoundError(cmd[0])
    r = L.run_kernel_download(run=missing)
    assert not r["ok"] and all(t["rc"] is None for t in r["tries"])


def test_noise_windows_differ_per_seed():
    a, ta = L.noise_window(1, 4, (32, 24))
    b, _ = L.noise_window(2, 4, (32, 24))
    assert len(a) == 4 and a[0] != b[0] and ta[0] == 0.0 and ta[-1] == 3.5


def test_engine_requests_calls_every_engine_on_the_live_paths(monkeypatch):
    calls = []
    M = types.SimpleNamespace(N_FRAMES=8, selftest_people=lambda k: {"P1": [[0, 1, 2, 3, 4]]})
    monkeypatch.setattr(L, "import_confirm_module", lambda: M)
    monkeypatch.setattr(L, "noise_window", lambda seed, n: ([b"j"] * n, [0.5 * i for i in range(n)]))
    import threading
    stack = types.SimpleNamespace(model_lock=threading.Lock(),
                                  attrib=types.SimpleNamespace(score=lambda *a: calls.append(("bac", a[-1]))))
    be = types.SimpleNamespace(score_yes=lambda frames, q: calls.append(("proposer", len(frames))))
    w = types.SimpleNamespace(loop=types.SimpleNamespace(be=be, cfg=types.SimpleNamespace(n_frames=8)), inproc=types.SimpleNamespace(stack=stack),
                              confirm=types.SimpleNamespace(backend=types.SimpleNamespace(confirm=lambda j, t, q: calls.append(("confirm", len(q))))),
                              stt=types.SimpleNamespace(engine=types.SimpleNamespace(transcribe=lambda s: calls.append(("stt", len(s))))))
    monkeypatch.setattr(L, "warm_image_count", lambda w: 8)
    out = L.engine_requests(w, 1)
    assert set(out) == {"proposer", "BAC-4B", "V-JEPA-LM LM", "Whisper"} and all(isinstance(v, float) for v in out.values())
    assert ("proposer", 8) in calls and ("bac", "is waving") in calls and ("confirm", 4) in calls and ("stt", 32000) in calls


def test_engine_bench_run_runs_kernels_last_and_summarises(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ENGINE_DIR_T233", str(tmp_path))
    monkeypatch.setattr(L, "run_kernel_download", lambda: {"ok": True, "tries": []})
    order = []

    def fake_run(cmd, stdout, stderr, env, timeout, check):
        arm, res = cmd[-2], pathlib.Path(cmd[-1])
        order.append(arm)
        assert env["LV_TTS"] == "0"
        stdout.write(("FlashInfer kernels are disabled\n" if arm != "kernels" else "") + L.MEASURE_MARK + "\n")
        res.write_text(json.dumps({"ready_s": 200.0, "engines": [], "first_request_s": {"proposer": 1.5 if arm == "current" else 0.2},
                                   "second_request_s": {"proposer": 0.2}}))
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    commits = []
    rep = L.engine_bench_run(("kernels", "current", "warm"), "st", lambda: commits.append(1), say=lambda *a, **k: None)
    assert order == ["current", "warm", "kernels"] and len(commits) == 4
    s = rep["summary"]
    assert s["warm"]["first_request_minus_current_s"] == {"proposer": -1.3}
    assert s["kernels"]["flashinfer_disabled_lines"] == 0 and s["current"]["flashinfer_disabled_lines"] == 1
    assert (tmp_path / "st" / "engine_bench.json").is_file()
    with pytest.raises(ValueError):
        L.engine_bench_run(("fast",), "x")
