"""T236 item 1: the per-minute GPU memory line (nvidia-smi, the torch allocators of the main and Parler processes), with fakes."""
import subprocess
import sys
import time
import types

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import modal_live as L


def smi(outputs: dict):
    """A fake `subprocess.run` for nvidia-smi: the stdout for the first argument after the program."""
    def run(cmd, **kw):
        out = outputs.get(cmd[1])
        if out is None:
            raise subprocess.CalledProcessError(9, cmd)
        return types.SimpleNamespace(stdout=out)
    return run


def test_card_memory_and_compute_apps_parse_nvidia_smi():
    run = smi({"--query-gpu=memory.used,memory.total": "44380, 45488\n",
               "--query-compute-apps=pid,used_memory": "57, 11570\n347, 14470\nbad line\n"})
    assert L.card_memory(run) == {"used_mib": 44380, "total_mib": 45488}
    apps = L.compute_apps(run, name=lambda pid: {57: "EngineCore", 347: "EngineCore"}[pid])
    assert [a["pid"] for a in apps] == [347, 57]          # the largest first; the unparsable line is skipped
    assert apps[0] == {"pid": 347, "name": "EngineCore", "mib": 14470}


def test_readings_are_none_when_nvidia_smi_cannot_run():
    def missing(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")
    assert L.card_memory(missing) is None
    assert L.compute_apps(missing) is None
    assert L.compute_apps(smi({"--query-compute-apps=pid,used_memory": ""})) == []      # a container: the driver lists none


def test_proc_name_tells_parler_and_engines(tmp_path):
    for pid, comm, cmd in ((5, "python", b"/opt/parler/bin/python\0/repo/src/secondlook/watch/parler_server.py\0"),
                           (6, "VLLM::EngineCor", b"python\0-c\0spawn\0"), (7, "python", b"python\0-m\0x\0")):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "comm").write_text(comm + "\n")
        (d / "cmdline").write_bytes(cmd)
    assert L.proc_name(5, str(tmp_path)) == "parler"
    assert L.proc_name(6, str(tmp_path)) == "EngineCore"
    assert L.proc_name(7, str(tmp_path)) == "python"
    assert L.proc_name(8, str(tmp_path)) == "?"


class FakeCuda:
    def __init__(self, init=True):
        self.init = init

    def is_available(self):
        return True

    def is_initialized(self):
        return self.init

    def memory_allocated(self):
        return 3 * 2**30

    def memory_reserved(self):
        return 4 * 2**30

    def max_memory_allocated(self):
        return 5 * 2**30


def test_torch_memory_reads_the_allocator_only_with_a_context():
    assert L.torch_memory(types.SimpleNamespace(cuda=FakeCuda())) == {"allocated": 3.0, "reserved": 4.0, "peak": 5.0}
    assert L.torch_memory(types.SimpleNamespace(cuda=FakeCuda(init=False))) is None      # asking would create a CUDA context


def test_parler_memory_from_the_health_answer():
    parler = types.SimpleNamespace(health=lambda: {"ready": True, "allocated_gib": 2.1, "reserved_gib": 2.5, "peak_gib": 3.9})
    w = types.SimpleNamespace(tts=types.SimpleNamespace(engine=types.SimpleNamespace(parler=parler)))
    assert L.parler_memory(w) == {"allocated": 2.1, "reserved": 2.5, "peak": 3.9}
    assert L.parler_memory(types.SimpleNamespace(tts=None)) is None
    assert L.parler_memory(types.SimpleNamespace(tts=types.SimpleNamespace(engine=types.SimpleNamespace(
        parler=types.SimpleNamespace(health=lambda: None))))) is None


def test_gpu_memory_line_has_every_part():
    line = L.gpu_memory_line({"allocated": 3.0, "reserved": 4.0, "peak": 5.0}, {"allocated": 2.1, "reserved": 2.5, "peak": 3.9},
                             [{"pid": 2, "name": "python", "mib": 6000}], {"used_mib": 44032, "total_mib": 45488})
    assert line.startswith("[lv-live] gpu memory: card used 43.00 of 44.42 GiB, free 1.42")
    assert "main torch allocated 3.00 reserved 4.00 peak 5.00 GiB" in line
    assert "parler torch allocated 2.10 reserved 2.50 peak 3.90 GiB" in line
    assert "python[2] 6000 MiB" in line
    bare = L.gpu_memory_line(None, None, None, None)
    assert "card n/a" in bare and "main torch n/a" in bare and "not readable" in bare


def test_waits_reporter_prints_the_memory_line_every_period():
    from secondlook.watch import confirm as C
    lines = []
    r = L.WaitsReporter(C.GateWaits(), lambda m, **k: lines.append(m), period_s=3600, memory=lambda: "[lv-live] gpu memory: x")
    r.report_memory()
    assert lines == ["[lv-live] gpu memory: x"]

    def boom():
        raise RuntimeError("nvml")
    r.memory = boom
    r.report_memory()
    assert lines[-1] == "[lv-live] gpu memory: reading failed: RuntimeError: nvml"


def test_memory_line_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("x")
    monkeypatch.setattr(L, "torch_memory", boom)
    assert L.memory_line(None).startswith("[lv-live] gpu memory: reading failed")


# ------------------------------------------------------------------------------------------------ item 2: the plan fits with headroom
KV_TOKEN_BYTES = 36 * 8 * 128 * 2 * 2      # Qwen3-VL-4B: layers x KV heads x head dim x (K, V) x bf16 = 144 KiB (4.36 GiB / 31,744 in the log)


def test_proposer_budget_covers_its_real_batch():
    from secondlook.watch import plan as P
    from secondlook.watch import vllm_backend as VB
    assert VB.MAX_NUM_SEQS >= P.MAX_ITEMS               # one window's questions in one generate call
    image_prompt = VB.MAX_FRAMES * ((VB.LONG_SIDE // 32) ** 2 + 2) + 200      # 8 frames x 198 tokens + note, question, template
    assert image_prompt < VB.MAX_MODEL_LEN
    kv_gib = VB.MAX_NUM_SEQS * VB.MAX_MODEL_LEN * KV_TOKEN_BYTES / 2**30
    assert kv_gib == 2.8125
    measured_rest = 6.04 + 1.0 + 0.10       # FP8 load 5.84 + non-torch 0.20, transient activations, CUDA graphs
    assert measured_rest + kv_gib < L.DEFAULT_GIB < 14.0


def test_confirm_budgets_cover_their_real_batch():
    bac_kv = 4 * 2560 * KV_TOKEN_BYTES / 2**30                      # BAC_MAX_NUM_SEQS x MAX_MODEL_LEN
    assert 8.49 + 0.47 + 0.06 + bac_kv < L.BAC_GIB < 11.3
    vjlm_kv = 8 * 1136 * (1.91 * 2**30 / 17671) / 2**30             # max_num_seqs 8 x 1,136, the logged bytes per token
    assert 3.3 + 0.35 + 0.06 + vjlm_kv < L.VJLM_GIB < 5.65


def test_l40s_plan_leaves_three_gib_free_and_carries_sam_state_and_yoloe():
    cfg = L.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: speech on (off by default)
    p = L.memory_plan(cfg)
    rows = {n: g for n, g, _ in p["rows"]}
    assert p["card_gib"] == 44.42 and L.FREE_GIB == 3.0
    assert rows[L.SAM_STATE_ROW] == 0.10 == round(L.SAM_MAX_PEOPLE * L.SAM_PERSON_MIB / 1024, 2)      # T239: bounded
    assert rows["YOLOE"] == 0.5 and rows[L.MAIN_GROWTH_ROW] == L.MAIN_GROWTH_GIB
    assert p["total_gib"] == pytest.approx(10.2 + 10.7 + 4.95 + 2.2 + 0.4 + 4.3 + 1.45 + 2.5 + 0.5 + 0.10 + 0.5)
    assert p["card_gib"] - p["total_gib"] >= 3.0


def test_plan_constants_match_the_confirm_module():
    from secondlook.watch import confirm as C
    assert L.SAM_MAX_PEOPLE == C.SAM_MAX_PEOPLE and C.SAM_SESSION_STEPS == 0      # T239: no restart by step count
    defaults = types.SimpleNamespace(num_maskmem=7, max_object_pointers_in_encoder=16)
    assert L.SAM_KEEP_FRAMES == C.sam_keep_frames(defaults) == 18


def test_container_env_has_expandable_segments_and_parler_keeps_its_default():
    from secondlook.watch import tts as T
    assert L.container_env(L.config_from_env({}))["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert T.parler_env({})["PYTORCH_CUDA_ALLOC_CONF"] == ""


class CapCuda(FakeCuda):
    def __init__(self, init=True):
        super().__init__(init)
        self.fraction = None

    def get_device_properties(self, i):
        return types.SimpleNamespace(total_memory=40 * 2**30)

    def set_per_process_memory_fraction(self, f):
        self.fraction = f


def test_cap_main_allocator_is_what_ready_reserved_plus_the_growth():
    cuda = CapCuda()
    lines = []
    cfg = L.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: with the server voice (Kokoro's row) on; off by default
    f = L.cap_main_allocator(cfg, lambda m, **k: lines.append(m), types.SimpleNamespace(cuda=cuda), env={})
    assert L.main_cap_gib(cfg) == 0.6                                   # SAM state 0.10 (T239) + growth 0.5
    # T245 (C-71): 4 GiB reserved at ready is below the plan's 4.85 GiB of this process's rows, so the plan is the base
    assert f == cuda.fraction == round((4.85 + 0.6) / 40, 4)
    assert "capped at 5.45 GiB" in lines[0]
    assert L.cap_main_allocator(cfg, lambda m, **k: lines.append(m), types.SimpleNamespace(cuda=CapCuda(init=False)), env={}) is None
    assert L.cap_main_allocator(cfg, lambda m, **k: lines.append(m), types.SimpleNamespace(cuda=cuda), env={"LV_MAIN_GPU_CAP": "0"}) is None
    assert "not capped" in lines[-1]


class GroupSam:
    """A multi-person SAM stand-in: counts the sessions it opened and the frames each one tracked."""
    multi = True

    def __init__(self):
        self.opened = []

    def open_group(self, size=None):
        st = {"frames": 0}
        self.opened.append(st)
        return st

    def step_group(self, g, jpeg, seeds=None):
        g["frames"] += 1
        return {"P1": ([10.0, 10.0, 50.0, 90.0], 0.9)}


def run_keeper(steps: int, cap: int, on_free=None):
    from secondlook.watch import confirm as C
    rings, model = C.SessionRings(), GroupSam()
    keeper = C.FocusKeeper(rings, C.ModelGate(), model, period_s=0.1, max_lag_s=100.0, session_steps=cap, on_free=on_free)
    rings.push("s", [(0.0, b"j")])
    keeper.start("s", "P1", 0.0, [10, 10, 50, 90], (100, 100))
    for k in range(1, steps + 1):
        rings.push("s", [(round(0.1 * k, 3), b"j")])
        keeper.step_once()
    return keeper, model


def test_sam_session_restarts_after_its_step_cap_and_frees_when_dropped():
    freed = []
    keeper, model = run_keeper(12, 5, on_free=lambda: freed.append(1))
    assert max(st["frames"] for st in model.opened) <= 5               # no session tracks more than the cap
    assert len(model.opened) >= 3 and keeper.capped >= 2
    keeper.stop("s", "P1")
    t0 = time.time()
    while not freed and time.time() - t0 < 2:
        time.sleep(0.01)
    assert freed == [1]                                                 # the dropped session's memory goes back (in a thread)


def test_sam_session_cap_zero_never_restarts():
    keeper, model = run_keeper(12, 0)
    assert len(model.opened) == 1 and model.opened[0]["frames"] >= 10 and keeper.capped == 0
