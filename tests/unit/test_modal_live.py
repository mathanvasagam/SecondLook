"""T160: pure helpers of scripts/modal_live.py. No Modal run, no GPU, no vLLM."""
import ast
import pathlib
import re
import sys
import threading
import time
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import modal_live as L
import run_watch


def test_no_vllm_import_at_load():
    assert "vllm" not in sys.modules


# ---------------------------------------------------------------- environment

def test_env_defaults():
    c = L.config_from_env({})
    assert c.model == L.DEFAULT_MODEL == "Qwen/Qwen3-VL-4B-Instruct-FP8"      # T296: the official FP8 checkpoint
    assert c == L.LiveCfg("lv-live", "L40S", L.DEFAULT_MODEL, 10.2, "lv-vjlm-confirm-l40s", "inproc", 10.7, 4.95)      # T357: FP8 budget
    assert c.inproc


@pytest.mark.parametrize("model,gib", [("Qwen/Qwen3-VL-4B-Instruct", "11.8"), ("Qwen/Qwen3-VL-4B-Instruct", "10"),
                                       ("Qwen/Qwen3-VL-8B-Instruct", "20.4")])
def test_proposer_budget_below_weights_plus_3_is_refused(model, gib):
    with pytest.raises(ValueError, match="too small"):
        L.config_from_env({"LV_PROPOSER_MODEL": model, "LV_PROPOSER_GIB": gib, "LV_LIVE_CONFIRM": "remote"})


def test_proposer_budget_at_weights_plus_3_is_accepted():
    assert L.config_from_env({"LV_PROPOSER_GIB": "11.9", "LV_LIVE_CONFIRM": "remote"}).proposer_gib == 11.9
    assert L.config_from_env({"LV_PROPOSER_MODEL": "Qwen/Qwen3-VL-8B-Instruct", "LV_PROPOSER_GIB": "20.5",
                              "LV_LIVE_CONFIRM": "remote"}).proposer_gib == 20.5


def test_env_values_and_blank_means_default():
    c = L.config_from_env({"LV_LIVE_APP": "lv-live-test", "LV_LIVE_GPU": "A100-40GB", "LV_PROPOSER_MODEL": " X/Y ",
                           "LV_PROPOSER_GIB": "30", "LV_CONFIRM_APP": "", "LV_LIVE_CONFIRM": "remote", "LV_TTS_ENGINE": "kokoro"})
    assert (c.app, c.gpu, c.model, c.proposer_gib, c.confirm_app) == ("lv-live-test", "A100-40GB", "X/Y", 30.0, "lv-vjlm-confirm-l40s")
    assert L.config_from_env({"LV_LIVE_CONFIRM": " "}).confirm == "inproc"


@pytest.mark.parametrize("env", [{"LV_LIVE_GPU": "T4"}, {"LV_PROPOSER_GIB": "lots"}, {"LV_PROPOSER_GIB": "0"},
                                 {"LV_PROPOSER_GIB": "-3"}, {"LV_PROPOSER_GIB": "nan"},
                                 {"LV_LIVE_GPU": "A10", "LV_LIVE_CONFIRM": "remote", "LV_PROPOSER_GIB": "20"},   # no room for the tracker
                                 {"LV_PROPOSER_GIB": "44", "LV_LIVE_CONFIRM": "remote"},
                                 {"LV_LIVE_CONFIRM": "both"}, {"LV_ATTRIB_GIB": "0"}, {"LV_VJLM_GIB": "x"},
                                 {"LV_LIVE_GPU": "A10"},      # inproc: the whole stack does not fit a 24 GB card
                                 {"LV_PROPOSER_GIB": "22"}])  # inproc on the L40S: 22 + 11.3 + 5.65 + 4.5 > 44 - 2
def test_env_errors(env):
    with pytest.raises(ValueError):
        L.config_from_env(env)


def test_a10_with_a_smaller_proposer_is_accepted_with_a_remote_confirm_service():
    # T187: Whisper's 3 GiB, T210: Parler's 2 GiB: 14 GiB fits with speech on, 17 needs LV_STT=0 (T282: the default)
    assert L.config_from_env({"LV_LIVE_GPU": "A10", "LV_PROPOSER_GIB": "14", "LV_LIVE_CONFIRM": "remote", "LV_STT": "1", "LV_TTS": "1",
                              "LV_TTS_ENGINE": "kokoro"}).gpu == "A10"
    assert L.config_from_env({"LV_LIVE_GPU": "A10", "LV_PROPOSER_GIB": "17", "LV_LIVE_CONFIRM": "remote", "LV_STT": "0", "LV_TTS_ENGINE": "kokoro"}).gpu == "A10"
    assert L.config_from_env({"LV_LIVE_GPU": "A10", "LV_PROPOSER_GIB": "17", "LV_LIVE_CONFIRM": "remote"}).gpu == "A10"      # T282
    with pytest.raises(ValueError, match="GPU memory plan"):
        L.config_from_env({"LV_LIVE_GPU": "A10", "LV_PROPOSER_GIB": "17", "LV_LIVE_CONFIRM": "remote", "LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})


def test_gpus_accepted():
    assert set(L.GPU_GIB) == {"A10", "L40S", "A100-40GB", "RTX-PRO-6000"}


def test_rtx_pro_6000_needs_remote_until_engines_exist_for_it():
    with pytest.raises(ValueError, match="TensorRT engines"):
        L.config_from_env({"LV_LIVE_GPU": "RTX-PRO-6000"})
    c = L.config_from_env({"LV_LIVE_GPU": "RTX-PRO-6000", "LV_LIVE_CONFIRM": "remote", "LV_PROPOSER_GIB": "40"})
    assert c.gpu == "RTX-PRO-6000" and L.gpu_util(40, c.gpu) == round(40 / 94, 4)


def test_container_env_carries_the_settings():
    c = L.config_from_env({"LV_LIVE_GPU": "A100-40GB", "LV_PROPOSER_GIB": "24.5", "LV_LIVE_CONFIRM": "remote"})
    e = L.container_env(c)
    assert L.config_from_env(e) == c
    assert e["HF_HOME"] == "/hf" and "/repo/src" in e["PYTHONPATH"] and "LV_ATTRIB" not in e and "LV_CONFIRM_INPROC" not in e


def test_container_env_inproc_is_decision_28_on_this_card():
    c = L.config_from_env({"LV_ATTRIB_GIB": "10"})
    e = L.container_env(c)
    assert L.config_from_env(e) == c
    assert (e["LV_ATTRIB"], e["LV_VJLM"], e["LV_VJLM_ENC"], e["LV_VJLM_PREP"]) == ("bac_vllm", "vllm", "trt", "gpu_resize")
    assert (e["LV_SAM"], e["LV_SAM_ENC"], e["LV_SAM_PREP"], e["LV_GPU"]) == ("1", "trt", "gpu", "L40S")
    assert e["LV_CONFIRM_INPROC"] == "1" and e["LV_ATTRIB_GIB"] == "10" and e["LV_VJLM_GIB"] == "4.95"
    assert e["HF_HOME"] == "/vol/hf" and e["VLLM_CACHE_ROOT"] == "/vol/cache/vllm/l40s"      # the confirm service's Volume and caches


# ---------------------------------------------------------------- T171: memory plan

def test_default_plan_lists_every_engine_and_fits_the_l40s():
    c = L.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: speech is off by default; this is the plan with it on
    p = L.memory_plan(c)
    names = [n for n, _, _ in p["rows"]]
    assert [n for n in names if n.startswith("proposer")] and {"BAC-4B", "V-JEPA-LM LM", "SAM 3 (TensorRT)", "YOLOE", "OSNet (CPU)"} <= set(names)
    assert p["card_gib"] == 44.42 and p["limit_gib"] == 41.42      # T236: the measured card, 3 GiB free
    assert p["total_gib"] == pytest.approx(10.2 + 10.7 + 4.95 + 2.2 + 0.4 + 4.3 + 1.45 + 2.5 + 0.5 + 0.10 + 0.5)      # T357: 37.80 of 41.42
    L.check_plan(p, c)


def test_plan_over_the_card_less_two_gib_is_refused_and_printed():
    c = L.LiveCfg("a", "L40S", "m", 25.0, "x", "inproc", 11.3, 5.65)      # built directly: config_from_env refuses it as well
    with pytest.raises(ValueError, match=r"exceeds L40S 44.42 GiB less 3 GiB") as e:
        L.check_plan(L.memory_plan(c), c)
    assert "BAC-4B" in str(e.value) and "total" in str(e.value)


def test_remote_plan_counts_only_the_engines_of_this_container():
    c = L.config_from_env({"LV_LIVE_CONFIRM": "remote", "LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: speech on
    p = L.memory_plan(c)
    assert p["total_gib"] == pytest.approx(10.2 + 2.2 + 0.4 + 4.3 + 0.5 + 0.5)      # T187: plus Whisper; T210: plus Parler; T357: FP8 proposer
    assert any("remote (lv-vjlm-confirm-l40s)" in what for _, _, what in p["rows"])
    assert any("BAC-4B" in ln and "remote" in ln for ln in L.plan_lines(p, c))


def test_plan_lines_have_the_totals():
    c = L.config_from_env({})
    lines = L.plan_lines(L.memory_plan(c), c)
    assert lines[0].startswith("[lv-live] GPU memory plan on L40S") and "total" in lines[-1] and "free after the plan" in lines[-1]


# ---------------------------------------------------------------- GiB -> gpu_memory_utilization

def test_gpu_util():
    assert L.gpu_util(20, "L40S") == round(20 / 44.42, 4)
    assert L.gpu_util(11, "A10") == 0.5
    assert L.gpu_util(19.5, "A100-40GB") == 0.5


def test_gpu_util_is_below_one_and_keeps_room_for_the_tracker():
    for gpu, size in L.GPU_GIB.items():
        top = size - L.OTHER_MODELS_GIB
        assert 0 < L.gpu_util(top, gpu) < 1
        with pytest.raises(ValueError, match="does not fit"):
            L.gpu_util(top + 0.5, gpu)


def test_gpu_util_rejects_a_bad_gpu_and_size():
    with pytest.raises(ValueError):
        L.gpu_util(10, "H100")
    with pytest.raises(ValueError):
        L.gpu_util(0, "L40S")


# ---------------------------------------------------------------- options = the live defaults of run_watch.py

def _parse(argv):
    return run_watch.make_parser().parse_args(argv)


def test_live_argv_flags_are_flags_of_the_run_watch_parser():
    ap = run_watch.make_parser()
    known = {s for act in ap._actions for s in act.option_strings}
    assert {x for x in L.LIVE_ARGV if x.startswith("--")} <= known


def test_live_options_are_the_documented_live_defaults():
    a = L.live_opts(L.config_from_env({}), say=lambda *x, **k: None)
    assert (a.track, a.confirm, a.confirm_transport) == (True, "modal", "ws")
    assert (a.focus_sam, a.attrib, a.attrib_thr, a.rearm_s) == ("auto", "bac", 0.8, 4.0)
    assert (a.person_check, a.sentence, a.attrib_on_error) == ("periodic", "after", "hold")
    assert a.confirm_app == "lv-vjlm-confirm-a10" and a.confirm_keep_warm is True
    assert a.ws_confirm is True and a.no_web is False


def test_live_options_differ_from_the_run_watch_defaults_only_where_the_live_defaults_say_so():
    live = vars(L.live_opts(L.config_from_env({}), say=lambda *x, **k: None))
    base = vars(_parse([]))
    changed = {k for k in base if live[k] != base[k]}
    allowed = {"track", "confirm", "confirm_transport", "focus_sam", "person_check", "attrib", "attrib_thr", "rearm_s", "sentence",
               "attrib_on_error", "memory", "person_shadow", "source",
               "frames_all", "track_rate", "track_forget_s",      # T238: the tracker at the camera rate
               "push_on_frame"}      # latency study L1: the ring pushed on every stored frame
    assert changed <= allowed, changed - allowed
    # everything the ticket lists is really changed or already the default
    for k, v in {"track": True, "confirm": "modal", "attrib": "bac", "person_check": "periodic", "attrib_thr": 0.8,
                 "rearm_s": 4.0, "sentence": "after", "attrib_on_error": "hold", "focus_sam": "auto"}.items():
        assert live[k] == v
    assert set(live) - set(base) == {"ws_confirm", "per_person", "person_given"}      # added by resolve_opts


def test_memory_follows_the_osnet_weights(tmp_path, monkeypatch):
    from secondlook.watch import build as WB
    monkeypatch.setattr(WB, "REID_WEIGHTS", tmp_path / "missing.pth")
    assert L.live_opts(L.config_from_env({}), say=lambda *x, **k: None).memory == "off"
    w = tmp_path / "w.pth"
    w.write_bytes(b"x")
    monkeypatch.setattr(WB, "REID_WEIGHTS", w)
    assert L.live_opts(L.config_from_env({}), say=lambda *x, **k: None).memory == "on"


def test_confirm_app_override_reaches_the_options():
    c = L.config_from_env({"LV_CONFIRM_APP": "lv-vjlm-confirm-mumbai", "LV_LIVE_CONFIRM": "remote"})
    assert L.live_opts(c, say=lambda *x, **k: None).confirm_app == "lv-vjlm-confirm-mumbai"
    inproc = L.config_from_env({"LV_CONFIRM_APP": "lv-vjlm-confirm-mumbai"})
    assert "--confirm-app" not in L.live_argv(inproc)      # no confirm service is called


def test_remote_default_confirm_app_is_passed_explicitly():
    argv = L.live_argv(L.config_from_env({"LV_LIVE_CONFIRM": "remote"}))      # run_watch's own default is the a10 app
    assert argv[argv.index("--confirm-app") + 1] == "lv-vjlm-confirm-l40s"


# ---------------------------------------------------------------- key handling (urls)

def test_build_urls_carry_no_key():
    # T245 (C-74): the server reads no `k` parameter; a key in a link only lands in a terminal and a browser history
    u = L.build_urls("https://x--lv-live-live-web.modal.run/")
    assert u == {"cam": "https://x--lv-live-live-web.modal.run/cam", "dash": "https://x--lv-live-live-web.modal.run/dash"}
    src = pathlib.Path(L.__file__).read_text()
    assert "read_key.remote()" not in src and "?k=" not in src


@pytest.mark.parametrize("key", [None, "", "  \n", "two words"])
def test_bad_keys(key):
    with pytest.raises(ValueError):
        L.clean_key(key)


def test_urls_need_https():
    with pytest.raises(ValueError, match="https"):
        L.build_urls("http://h.modal.run")
    with pytest.raises(ValueError):
        L.build_urls("")


def test_check_minutes():
    assert L.check_minutes(30) == 30
    for bad in (0, -1, 721, 1.5, "30", True, None):
        with pytest.raises(ValueError):
            L.check_minutes(bad)


# ---------------------------------------------------------------- start helpers

def test_confirm_token_file(tmp_path):
    p = L.write_confirm_token({"LV_CONFIRM_TOKEN": " tok \n"}, tmp_path / "d" / "confirm_token")
    assert p.read_text() == "tok\n" and p.stat().st_mode & 0o777 == 0o600
    with pytest.raises(RuntimeError, match="LV_CONFIRM_TOKEN"):
        L.write_confirm_token({}, tmp_path / "x")


def test_steps_print_one_line_each_and_name_a_failure():
    lines, ticks = [], iter([0.0, 1.5, 2.0, 5.0])
    s = L.Steps(lambda m, **k: lines.append(m), clock=lambda: next(ticks))
    with s("one"):
        pass
    with pytest.raises(KeyError), s("two"):
        raise KeyError("boom")
    assert lines[0] == "[lv-live] one: 1.5 s"
    assert lines[1].startswith("[lv-live] two: FAILED after 3.0 s: KeyError") and len(lines) == 2


class _Svc:
    def __init__(self, warming_polls, error=None):
        self.n, self.warm_error = warming_polls, error

    @property
    def warming(self):
        self.n -= 1
        return self.n >= 0


def test_wait_confirm():
    L.wait_confirm(_Svc(3), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="warm-up failed: x"):
        L.wait_confirm(_Svc(0, "x"), sleep=lambda s: None)
    t = iter(range(0, 1000, 100))
    with pytest.raises(RuntimeError, match="not warm after"):
        L.wait_confirm(_Svc(10**6), timeout_s=250, sleep=lambda s: None, clock=lambda: next(t))


# ---------------------------------------------------------------- T164: image contents and the `check` path

SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"


def _imports(path: pathlib.Path, top_level_only: bool = False) -> list[str]:
    """Dotted module names imported by the file (`from a import b` also gives `a.b`, which may be a submodule)."""
    tree = ast.parse(path.read_text())
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    if top_level_only:       # also module-level try / if blocks
        nodes = [n for top in tree.body for n in ast.walk(top) if not isinstance(top, ast.FunctionDef | ast.ClassDef)]
    out = []
    for n in nodes:
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out += [n.module] + [f"{n.module}.{a.name}" for a in n.names]
    return out


def _secondlook_file(mod: str) -> pathlib.Path | None:
    p = SRC.joinpath(*mod.split("."))
    for cand in (p.with_suffix(".py"), p / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _third_party_reached(entry_modules) -> set[str]:
    """Top-level names of the non-stdlib, non-secondlook modules imported (anywhere in the file) by the secondlook modules
    reachable from `entry_modules`."""
    seen, todo, found = set(), list(entry_modules), set()
    while todo:
        mod = todo.pop()
        f = _secondlook_file(mod)
        if mod in seen or f is None:
            continue
        seen.add(mod)
        for name in _imports(f):
            top = name.split(".")[0]
            if top == "secondlook":
                todo.append(name)
            elif top not in sys.stdlib_module_names:
                found.add(top)
    return found


def test_the_image_provides_every_third_party_import_of_the_check():
    assert L.missing_from_image() == []


def test_missing_from_image_names_what_is_absent():
    specs = tuple(s for s in L.IMAGE_PIP + L.IMAGE_PIP_NODEPS if L.spec_key(s) not in ("ultralytics/clip", "ftfy", "lap"))
    assert L.missing_from_image(specs=specs) == ["clip", "ftfy", "lap"]
    assert L.missing_from_image(("somepkg:thing", "os", "secondlook.watch.build")) == ["somepkg"]


def test_the_image_lists_clip_ftfy_regex_lap():
    keys = {L.spec_key(s) for s in L.IMAGE_PIP + L.IMAGE_PIP_NODEPS}
    assert {"ultralytics/clip", "ftfy", "regex", "lap", "ultralytics", "torchreid"} <= keys
    clip = next(s for s in L.IMAGE_PIP_NODEPS if "CLIP" in s)
    assert re.search(r"/archive/[0-9a-f]{40}\.zip$", clip)      # pinned to a commit


def test_spec_key():
    assert L.spec_key("vllm==0.34.0") == "vllm"
    assert L.spec_key("Opencv_Python-Headless>=4") == "opencv-python-headless"
    assert L.spec_key("https://github.com/ultralytics/CLIP/archive/abc.zip") == "ultralytics/clip"


def test_every_third_party_import_reached_by_the_watch_code_is_in_the_import_map():
    """The imports reached from build_watch and the live server (anywhere in the files, lazy imports too) against IMPORT_PIP."""
    reached = _third_party_reached([m for m in L.CHECK_IMPORTS if m.startswith("secondlook.")])
    assert sorted(reached - set(L.IMPORT_PIP)) == []
    needed = {L.IMPORT_PIP[t] for t in reached if L.IMPORT_PIP[t] is not None}
    assert needed <= {L.spec_key(s) for s in L.IMAGE_PIP + L.IMAGE_PIP_NODEPS}


def test_check_imports_cover_the_watch_modules_modal_live_uses():
    used = {n for n in _imports(SCRIPTS / "modal_live.py") if n.startswith("secondlook.watch.")}
    used |= {"secondlook.watch.live_server", "secondlook.watch.history", "secondlook.watch.vllm_backend"}
    wanted = {n for n in used if _secondlook_file(n) is not None and _secondlook_file(n).name != "__init__.py"}
    assert wanted <= {m.split(":")[0] for m in L.CHECK_IMPORTS}, wanted - set(L.CHECK_IMPORTS)


def test_every_check_import_exists_here_or_is_known_to_the_image():
    for item in L.CHECK_IMPORTS:
        mod = item.split(":")[0]
        if mod.startswith("secondlook."):
            assert _secondlook_file(mod) is not None, mod


def test_top_level_local_modules_are_in_every_image():
    local = {p.stem for p in SCRIPTS.glob("*.py")}
    wanted = {n.split(".")[0] + ".py" for n in _imports(SCRIPTS / "modal_live.py", top_level_only=True) if n.split(".")[0] in local}
    wanted.discard("modal_live.py")
    assert wanted <= set(L.TOP_LEVEL_LOCAL), wanted
    for f in L.TOP_LEVEL_LOCAL:       # what those files import at their top level
        deps = {n.split(".")[0] + ".py" for n in _imports(SCRIPTS / f, top_level_only=True) if n.split(".")[0] in local}
        assert deps - {f} <= set(L.TOP_LEVEL_LOCAL), (f, deps)
    assert set(L.TOP_LEVEL_LOCAL) <= set(L.SCRIPT_FILES)


def test_the_cpu_image_gets_the_top_level_local_modules():
    src = (SCRIPTS / "modal_live.py").read_text()
    line = next(ln for ln in src.splitlines() if ln.strip().startswith("_cpu_image ="))
    assert "TOP_LEVEL_LOCAL" in line


def test_the_gpu_image_installs_from_the_lists():
    src = (SCRIPTS / "modal_live.py").read_text()
    assert ".pip_install(*IMAGE_PIP, *(IMAGE_PIP_INPROC if CFG.inproc else ()))" in src
    assert "IMAGE_PIP_NODEPS, extra_options=\"--no-deps\"" in src
    assert {"torch-tensorrt", "tensorrt", "accelerate", "eva-decord"} == {L.spec_key(s) for s in L.IMAGE_PIP_INPROC}


def test_import_all_reports_every_failure_together():
    assert L.import_all(("os", "json:dumps")) == 2
    with pytest.raises(ImportError) as e:
        L.import_all(("os", "no_such_module_t164", "json:no_such_name", "also_not_here_t164"))
    msg = str(e.value)
    assert "no_such_module_t164" in msg and "json:no_such_name" in msg and "also_not_here_t164" in msg


def test_fake_proposer_has_the_watch_backend_methods():
    p = L.FakeProposer()
    assert p.plan("x", []).mode == "clear"
    assert p.score_yes([b"x"], "q") == (0.5, 0.5)
    assert abs(sum(p.score_options([b"x"], "q", ["a", "b"])) - 1.0) < 1e-9
    assert abs(sum(p.score_tags([b"x"], "q", ["Yes", "No"])) - 1.0) < 1e-9
    assert isinstance(p.describe([b"x"]), str)


def test_fake_options_use_the_stub_confirmer_and_no_tracker():
    a = L.fake_opts(say=lambda *x, **k: None)
    assert (a.confirm, a.source, a.keep_every_s, a.track, a.memory) == ("stub", "push", 0, False, "off")


def test_the_fake_build_takes_ten_frames_through_the_push_source():
    lines = []
    n = L.check_build(say=lambda *x, **k: lines.append(x), sleep=lambda s: time.sleep(0.02))
    assert 1 <= n <= L.CHECK_FRAMES


def test_the_fake_build_fails_when_a_frame_is_refused(monkeypatch):
    from secondlook.watch import ingest as I
    monkeypatch.setattr(I.PushSource, "push", lambda self, *a, **k: False)
    with pytest.raises(RuntimeError, match="refused"):
        L.check_build(say=lambda *x, **k: None, sleep=lambda s: None)


def test_run_check_runs_the_steps_in_order_and_ends_with_check_ok(monkeypatch):
    calls, lines = [], []
    names = ("import_all", "check_flashinfer", "load_yoloe_cpu", "load_reid_cpu", "check_build", "import_confirm_module", "check_inproc",
             "check_speech", "check_memory_v2", "check_memory_search", "check_verify")      # T232: check_flashinfer; T305: check_memory_v2; T307; T308
    for name in names:
        monkeypatch.setattr(L, name, lambda *a, _n=name, **k: calls.append(_n))
    assert L.run_check(say=lambda m, **k: lines.append(m)) == "check ok"
    assert calls == list(names)
    assert lines[-1] == "check ok" and len(lines) == 12      # T305, T307, T308: one more step line each


def test_run_check_stops_at_the_failing_step(monkeypatch):
    def boom(*a, **k):
        raise ImportError("No module named 'clip'")
    monkeypatch.setattr(L, "import_all", boom)
    lines = []
    with pytest.raises(ImportError, match="clip"):
        L.run_check(say=lambda m, **k: lines.append(m))
    assert "check ok" not in lines and "FAILED" in lines[0]


# ---------------------------------------------------------------- T171: the in-process path

def test_check_inproc_runs_the_path_with_fakes():
    out = L.check_inproc(say=lambda *x, **k: None, sleep=lambda s: time.sleep(0.02))
    assert out["ring_frames"] >= 1 and out["confirms"] >= 1 and {"proposer", "confirm", "person_check"} <= set(out["waits"])


def test_inproc_confirmer_replaces_the_ws_client_only_inside_the_block():
    from secondlook.watch import confirm as C
    ws, modal_c = C.WsConfirmer, C.ModalConfirmer
    stack = L.FakeStack(C.ModelGate())
    with L.inproc_confirmer(stack):
        be = C.WsConfirmer(C.ModalConfirmer("app"), url=None, app="app", path="mp4", prefill="shared", compare=False, jpeg_q=75)
        assert isinstance(be, C.InprocConfirmer) and be.stack is stack and be.fallback is None
        be.close()
    assert C.WsConfirmer is ws and C.ModalConfirmer is modal_c


def test_waits_reporter_prints_only_when_something_changed():
    from secondlook.watch import confirm as C
    w, lines = C.GateWaits(), []
    r = L.WaitsReporter(w, lambda m, **k: lines.append(m), period_s=3600)
    r.report()
    r.report()
    assert len(lines) == 1 and lines[0].endswith("none yet")
    w.record("proposer", 0.01)
    r.stop()
    assert len(lines) == 2 and "proposer n=1" in lines[1]
    r.stop()
    assert len(lines) == 2


def test_start_service_refuses_a_plan_that_does_not_fit_before_loading_anything():
    c = L.LiveCfg("a", "L40S", "m", 25.0, "x", "inproc", 11.3, 5.65)
    lines = []
    with pytest.raises(ValueError, match="GPU memory plan"):
        L.start_service(c, {}, say=lambda m, **k: lines.append(m), load_stack=lambda *a: pytest.fail("loaded"))
    assert lines[0].startswith("[lv-live] GPU memory plan on L40S")


def _inproc_opts():
    """The live options without the tracker (YOLOE needs CUDA): the same confirmer and attribution flags."""
    from secondlook.watch import build as WB
    ap = run_watch.make_parser()
    a = ap.parse_args(["--confirm", "modal", "--confirm-transport", "ws", "--attrib", "bac", "--person-check", "periodic"])
    a.source, a.keep_every_s = "push", 0
    WB.resolve_opts(a, ap.error, lambda *x, **k: None)
    return a


def test_start_service_inproc_loads_the_stack_first_and_gates_the_proposer(monkeypatch):
    from secondlook.watch import confirm as C
    order, lines = [], []

    class Scorer:
        def __init__(self, model, gpu_util, quantization=None):
            order.append(("proposer", model, gpu_util))

    class Backend(L.FakeProposer):
        def __init__(self, sc):
            self.sc = sc
    fake = type(sys)("secondlook.watch.vllm_backend")
    fake.VllmScorer, fake.VllmWatchBackend = Scorer, Backend
    monkeypatch.setitem(sys.modules, "secondlook.watch.vllm_backend", fake)
    monkeypatch.setattr(L, "live_opts", lambda cfg, say=print: _inproc_opts())
    hist = type("H", (), {"attach": lambda self, *a: None, "close": lambda self: order.append("history closed")})()
    monkeypatch.setattr(L, "make_history", lambda root, commit: hist)
    box = {}

    def load_stack(gate, reload, commit, say):
        order.append("stack")
        box["stack"] = L.FakeStack(gate)
        return box["stack"]
    c = L.config_from_env({})
    w, _history = L.start_service(c, {}, say=lambda m, **k: lines.append(m), load_stack=load_stack, load_stt=lambda *a: None,
                                  parallel=False, warm=lambda *a, **k: {})      # T215: the sequential start (the parallel one is in test_infer_t215)
    try:
        assert order[0] == "stack" and order[1][0] == "proposer" and order[1][2] == round(10.2 / 44.42, 4)
        assert isinstance(w.confirm.backend, C.InprocConfirmer) and w.inproc.stack is box["stack"]
        assert w.loop.be.__class__ is C.GatedBackend and w.inproc.reporter.is_alive()
        assert any("GPU memory plan" in ln for ln in lines) and any("confirm stack" in ln for ln in lines)
    finally:
        w.stop(2.0)
        L.close_inproc(w, say=lambda *a, **k: None)
    assert box["stack"].closed and not w.inproc.reporter.is_alive()


# ------------------------------------------------------------------ T245 (audit C, ticket 5)

class _CapCuda:
    """A torch.cuda with a 44.42 GiB card whose allocator reserved `reserved_gib` at ready; `alloc` grows it and fails past the cap."""

    def __init__(self, reserved_gib):
        self.reserved, self.fraction, self.total = reserved_gib * 2**30, None, int(44.42 * 2**30)

    def is_available(self):
        return True

    def is_initialized(self):
        return True

    def get_device_properties(self, i):
        return types.SimpleNamespace(total_memory=self.total)

    def memory_reserved(self):
        return self.reserved

    def set_per_process_memory_fraction(self, f):
        self.fraction = f

    def alloc(self, nbytes):
        if self.reserved + nbytes > self.fraction * self.total:
            raise MemoryError("CUDA out of memory (cap)")
        self.reserved += nbytes


def _cap(reserved_gib, env=None):
    cuda, lines = _CapCuda(reserved_gib), []
    L.cap_main_allocator(L.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"}), lambda m, **k: lines.append(m), types.SimpleNamespace(cuda=cuda), env=env or {})
    return cuda, lines


def test_c71_main_plan_rows_are_the_engines_of_this_process():
    cfg = L.config_from_env({"LV_STT": "1", "LV_TTS": "1", "LV_TTS_ENGINE": "parler"})      # T282: with the server voice on (off by default)
    assert L.main_plan_gib(cfg) == round(L.TTS_GIB + 1.45 + 2.5 + 0.5, 2) == 4.85
    assert L.main_plan_gib(L.config_from_env({})) == 4.85      # T282 amendment: Kokoro is the default voice
    assert L.main_plan_gib(L.config_from_env({"LV_TTS": "0"})) == round(1.45 + 2.5 + 0.5, 2)      # T282: no Kokoro row
    remote = L.LiveCfg("a", "L40S", L.DEFAULT_MODEL, L.DEFAULT_GIB, "x", "remote", tts=True)
    assert L.main_plan_gib(remote) == round(L.TTS_GIB + 0.5, 2)       # encoder and SAM 3 are on the confirm service


def test_c71_a_low_reserved_at_ready_is_raised_to_the_plan_and_a_full_sam_session_fits():
    cuda, lines = _cap(1.2)              # the warm-up ran no SAM step: little reserved at ready
    assert "the plan's rows of this process" in lines[0] and "capped at 5.45 GiB" in lines[0]
    # SAM 3 steps for SAM_MAX_PEOPLE people (activations inside the 2.5 GiB SAM row), 20 steps of state each, one pre-encode batch
    sam_steps_gib = 2.3
    assert 1.2 + sam_steps_gib > 1.2 + L.main_cap_gib(L.config_from_env({}))     # the old cap (reserved + 0.6) refused this
    cuda.alloc(int(sam_steps_gib * 2**30))
    for _ in range(L.SAM_MAX_PEOPLE * 20):
        cuda.alloc(int(L.SAM_PERSON_MIB * 2**20 / 20))
    cuda.alloc(int(0.4 * 2**30))         # one pre-encode batch, inside the growth row


def test_c71_a_growth_past_the_plan_still_fails_and_a_high_reserved_stays_the_base():
    cuda, _ = _cap(1.0)
    with pytest.raises(MemoryError):
        cuda.alloc(int(5.0 * 2**30))     # 6 GiB > 4.85 + 0.6
    _, lines = _cap(6.0)
    assert "(reserved at ready;" in lines[0] and "capped at 6.60 GiB" in lines[0]


class _FakeVllm:
    """`vllm` with an `LLM` that records its keyword arguments."""

    def __init__(self):
        self.calls = []
        outer = self

        class LLM:
            def __init__(self, *a, **kw):
                outer.calls.append(kw)
        self.LLM = LLM


def test_c69_engine_kinds_and_kv_sizes_from_the_plan():
    p = L.DEFAULT_MODEL
    assert [L.engine_kind(m, p) for m in ("openai/whisper-large-v3-turbo", "/vol/models/bac4b_merged", p, "/vol/models/vjlm_lm_qwen3", "x")] == \
        ["stt", "bac", "proposer", "vjlm", None]
    gib = {k: round(v / 2**30, 2) for k, v in L.KV_CACHE_BYTES.items()}
    assert gib == {"proposer": 2.81, "bac": 1.41, "vjlm": 0.98, "stt": 0.19}
    # each fixed KV cache fits inside its engine's budget with the weights the plan names (DEFAULT_GIB, BAC_GIB, VJLM_GIB, STT_GIB comments)
    assert 6.04 + 1.0 + 0.10 + gib["proposer"] <= L.DEFAULT_GIB and 8.49 + 0.47 + 0.06 + gib["bac"] <= L.BAC_GIB
    assert 3.3 + 0.35 + 0.06 + gib["vjlm"] <= L.VJLM_GIB and 1.68 + 0.08 + gib["stt"] <= L.STT_GIB


def test_c69_fixed_kv_cache_patches_llm_only_inside_the_block():
    v, cfg = _FakeVllm(), L.config_from_env({})
    real = v.LLM
    with L.fixed_kv_cache(cfg, v, say=lambda *a, **k: None):
        v.LLM(model=cfg.model, gpu_memory_utilization=0.29)
        v.LLM(model="other/model")
        v.LLM(model="openai/whisper-large-v3-turbo", kv_cache_memory_bytes=5)      # a caller's own value wins
    v.LLM(model=cfg.model)
    assert v.LLM is real
    assert v.calls[0]["kv_cache_memory_bytes"] == L.KV_CACHE_BYTES["proposer"] and v.calls[0]["gpu_memory_utilization"] == 0.29
    assert "kv_cache_memory_bytes" not in v.calls[1] and v.calls[2]["kv_cache_memory_bytes"] == 5
    assert "kv_cache_memory_bytes" not in v.calls[3]


def _fake_service(monkeypatch, order, v):
    class Scorer:
        def __init__(self, model, gpu_util, quantization=None):
            order.append("proposer")
            v.LLM(model=model)

    class Backend(L.FakeProposer):
        def __init__(self, sc):
            self.sc = sc
    fake = type(sys)("secondlook.watch.vllm_backend")
    fake.VllmScorer, fake.VllmWatchBackend = Scorer, Backend
    monkeypatch.setitem(sys.modules, "secondlook.watch.vllm_backend", fake)
    monkeypatch.setattr(L, "live_opts", lambda cfg, say=print: _inproc_opts())
    hist = type("H", (), {"attach": lambda self, *a: None, "close": lambda self: order.append("history closed")})()
    monkeypatch.setattr(L, "make_history", lambda root, commit: hist)


def test_c69_c72_c58_the_parallel_start_fixes_every_kv_cache_starts_the_voice_first_and_reports_progress(monkeypatch):
    order, lines, prog, v = [], [], [], _FakeVllm()
    _fake_service(monkeypatch, order, v)

    def load_stack(gate, reload, commit, say):
        order.append("stack")
        v.LLM(model="/vol/models/bac4b_merged")
        v.LLM(model="/vol/models/vjlm_lm_qwen3")
        return L.FakeStack(gate)

    def load_stt(cfg, env, say):
        v.LLM(model="openai/whisper-large-v3-turbo")
        order.append("stt")

    def load_tts(cfg, env, say, gate=None):
        order.append(("voice", threading.current_thread().name, "stack" in order))
    w, _ = L.start_service(L.config_from_env({}), {}, say=lambda m, **k: lines.append(m), load_stack=load_stack, load_stt=load_stt,
                           load_tts=load_tts, parallel=True, warm=lambda *a, **k: {}, progress=prog.append, vllm_mod=v)
    try:
        assert sorted(c["kv_cache_memory_bytes"] for c in v.calls) == sorted(L.KV_CACHE_BYTES.values())      # all four engines
        voice = next(o for o in order if isinstance(o, tuple))
        assert voice[1] == "early-voice"         # its own thread, started before the confirm stack (nobody waits for it)
        assert any("text-to-speech" in ln and "[parallel]" in ln for ln in lines)
        assert prog[-1] == {"step": "ready", "index": L.START_STEPS, "of": L.START_STEPS, "failed": False, "error": None}
        assert all(p["of"] == L.START_STEPS and p["index"] <= L.START_STEPS and not p["failed"] for p in prog)
        assert {p["step"] for p in prog} >= {"confirm stack", "proposer", "speech-to-text", "text-to-speech", "history store", "ready"}
    finally:
        w.stop(2.0)
        L.close_inproc(w, say=lambda *a, **k: None)
    assert len(v.calls) == 4


def test_c58_the_sequential_start_counts_its_steps_and_a_failure_is_reported(monkeypatch):
    order, prog, v = [], [], _FakeVllm()
    _fake_service(monkeypatch, order, v)
    w, _ = L.start_service(L.config_from_env({}), {}, say=lambda *a, **k: None, load_stack=lambda gate, *a: L.FakeStack(gate),
                           load_stt=lambda *a: None, load_tts=lambda *a, **k: None, parallel=False, warm=lambda *a, **k: {},
                           progress=prog.append, vllm_mod=v)
    w.stop(2.0)
    L.close_inproc(w, say=lambda *a, **k: None)
    starts = [p for p in prog if p["step"] != "ready"]
    assert len(starts) == L.START_STEPS and [p["index"] for p in starts] == list(range(1, L.START_STEPS + 1))
    assert not any("kv_cache_memory_bytes" in c for c in v.calls)       # the sequential start sizes its engines as before

    def boom(*a):
        raise RuntimeError("no engine")
    prog.clear()
    with pytest.raises(RuntimeError):
        L.start_service(L.config_from_env({}), {}, say=lambda *a, **k: None, load_stack=boom, parallel=False, progress=prog.append)
    assert prog[-1]["failed"] is True and prog[-1]["step"] == "confirm stack" and "no engine" in prog[-1]["error"]
    assert prog[-1]["index"] == 1


def test_c58_dict_progress_writes_the_five_keys_and_a_broken_dict_never_stops_the_start():
    d = {}
    L.dict_progress(d)({"step": "options", "index": 2, "of": 11, "failed": False, "error": None, "extra": 1})
    assert d == {"step": "options", "index": 2, "of": 11, "failed": False, "error": None}
    assert L.START_DICT == "lv-live-start"
    lines = []

    def broken(state):
        raise ConnectionError("dict down")
    s = L.Steps(lambda m, **k: lines.append(m), progress=broken, of=3)
    with s("options"):
        pass
    assert any("start progress not written" in ln for ln in lines) and any("options:" in ln for ln in lines)
    assert L.short_step("proposer Qwen/Qwen3-VL-4B-Instruct (12.8 GiB on L40S) [parallel]") == "proposer"
    assert L.short_step("confirm stack (BAC-4B, V-JEPA-LM, SAM 3: engines, warm-up)") == "confirm stack"


def test_c74_shutdown_stops_the_loop_before_the_history_store_and_goes_on_after_a_failure():
    order = []
    system = types.SimpleNamespace(stop=lambda t: order.append("loop"), inproc=None,
                                   stt=types.SimpleNamespace(close=lambda: order.append("speech")),
                                   tts=types.SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("voice"))))
    history = types.SimpleNamespace(close=lambda: order.append("history"))
    captions = types.SimpleNamespace(stop=lambda: order.append("captions"))
    lines = []
    done = L.shutdown(system, history, captions, say=lambda m, **k: lines.append(m))
    assert order == ["captions", "loop", "speech", "history"]
    assert done == ["captions", "loop", "confirm stack", "speech", "history"] and "shutdown: voice" in lines[0]
    src = pathlib.Path(L.__file__).read_text()
    assert "shutdown(getattr(self, \"system\", None)" in src
    assert L.shutdown(None, None) == ["captions", "loop", "confirm stack", "speech", "voice", "history"]


def test_c57_the_control_address_reaches_the_container_and_the_server():
    cfg = L.config_from_env({"LV_CONTROL_URL": "https://ws--lv-control-web.modal.run/"})
    assert cfg.control_url == "https://ws--lv-control-web.modal.run"
    assert L.container_env(cfg)["LV_CONTROL_URL"] == cfg.control_url
    assert "LV_CONTROL_URL" not in L.container_env(L.config_from_env({}))
    for bad in ("http://h", "https://h/?k=abc", "https://u:p@h", "ftp://h"):
        with pytest.raises(ValueError, match="LV_CONTROL_URL"):
            L.config_from_env({"LV_CONTROL_URL": bad})

    def new_server(system, key, history, control_url=None):
        return None

    def old_server(system, key, history):
        return None
    env = {"LV_CONTROL_URL": "https://c.modal.run"}
    assert L.control_url_kwargs(new_server, env) == {"control_url": "https://c.modal.run"}
    assert L.control_url_kwargs(old_server, env) == {} and L.control_url_kwargs(new_server, {}) == {}


def test_c70_region_is_set_only_when_asked():
    assert L.region_options(L.config_from_env({})) == {}
    assert L.region_options(L.config_from_env({"LV_LIVE_REGION": "ap-south"})) == {"region": "ap-south"}
    assert L.config_from_env({"LV_LIVE_REGION": " AP-South-1 "}).region == "ap-south-1"
    with pytest.raises(ValueError, match="LV_LIVE_REGION"):
        L.config_from_env({"LV_LIVE_REGION": "india please"})
    assert "**region_options(CFG)" in pathlib.Path(L.__file__).read_text()


def test_c74_cpu_use_gives_the_cores_each_process_used():
    t = [0.0]
    reads = [[{"pid": 1, "name": "python", "cpu_s": 10.0}, {"pid": 2, "name": "EngineCore", "cpu_s": 5.0}],
             [{"pid": 1, "name": "python", "cpu_s": 40.0}, {"pid": 2, "name": "EngineCore", "cpu_s": 65.0}, {"pid": 3, "name": "parler", "cpu_s": 6.0}]]
    cpu = L.CpuUse(read=lambda: reads.pop(0), clock=lambda: t[0], pid=1)
    assert "first reading" in cpu.line()
    t[0] = 60.0
    line = cpu.line()
    assert "all processes 1.60" in line and "main process 0.50" in line and "EngineCore[2] 1.00" in line and "parler[3] 0.10" in line


def test_c73_weights_are_linked_from_the_volume_and_a_missing_one_names_the_upload(tmp_path):
    vol, code = tmp_path / "vol", tmp_path / "repo"
    for rel in L.WEIGHTS:
        (vol / rel).parent.mkdir(parents=True, exist_ok=True)
        (vol / rel).write_bytes(rel.encode())
    (code / "models" / "yoloe").mkdir(parents=True)
    (code / L.WEIGHTS[0]).write_bytes(b"old")              # a file of an old image is replaced by the link
    made = L.link_weights(str(vol), str(code))
    assert len(made) == len(L.WEIGHTS) and all((code / rel).read_bytes() == rel.encode() for rel in L.WEIGHTS)
    (vol / L.WEIGHTS[-1]).unlink()
    with pytest.raises(FileNotFoundError, match="upload_weights"):
        L.link_weights(str(vol), str(code))
    cfg = L.config_from_env({})
    assert L.weights_root(cfg) == "/vol/live-weights" and L.WEIGHTS_FROM_VOLUME is False       # off unless LV_WEIGHTS_VOLUME=1 at deploy
    assert "LV_WEIGHTS_VOLUME" not in L.container_env(cfg)
    src = pathlib.Path(L.__file__).read_text()
    assert "for rel in () if WEIGHTS_FROM_VOLUME else WEIGHTS:" in src and "link_weights(weights_root(CFG))" in src


def test_t338_shutdown_stops_labels_before_history():
    order = []
    labels = types.SimpleNamespace(stop=lambda: order.append("labels"))
    system = types.SimpleNamespace(stop=lambda t: order.append("loop"), inproc=None,
                                   loop=types.SimpleNamespace(labels=labels))
    history = types.SimpleNamespace(close=lambda: order.append("history"))
    done = L.shutdown(system, history)
    assert order == ["loop", "labels", "history"]
    assert done.index("labels") < done.index("history")
