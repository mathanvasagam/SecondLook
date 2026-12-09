"""T304: the fresh-interpreter probe of the "no vLLM import at load" tests sees an import when there is one (a fake `vllm` package, so
the check is not vacuous on the laptop, which has no vLLM), and is not fooled by what this process has already imported."""
import sys
import types

from import_probe import heavy_after_import


def test_the_probe_sees_a_module_that_imports_vllm_at_load(tmp_path, monkeypatch):
    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm" / "__init__.py").write_text("")
    (tmp_path / "lv_t304_eager.py").write_text("import vllm  # noqa: F401\n")
    (tmp_path / "lv_t304_lazy.py").write_text("def load():\n    import vllm  # noqa: F401\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert heavy_after_import(["lv_t304_eager"]) == ["vllm"]
    assert heavy_after_import(["lv_t304_lazy"]) == []


def test_the_probe_ignores_what_this_process_already_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))      # as after a test that ran a vLLM path in the Setup image
    assert heavy_after_import(["secondlook.watch.vllm_backend"]) == []
