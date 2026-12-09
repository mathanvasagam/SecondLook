"""T304: "no heavy import at load" checked in a fresh interpreter.

The suite's own `sys.modules` holds whatever any earlier test imported: in the Setup test image vLLM is installed (requirements.txt)
and tests of the vLLM paths (e.g. scripts/modal_live.py's `fixed_kv_cache`) import it, so `"vllm" not in sys.modules` failed there
for reasons that have nothing to do with the module under test, and passed on the laptop only because vLLM is not installed.
`heavy_after_import` imports just the given modules in a new `python -c` and reports which heavy packages that pulled in."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

_CODE = """
import importlib, json, sys
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
print("LV_LOADED " + json.dumps(sorted(h for h in json.loads(sys.argv[2]) if h in sys.modules)))
"""


def heavy_after_import(modules: list[str], heavy: tuple[str, ...] = ("vllm",)) -> list[str]:
    """The names in `heavy` that are in `sys.modules` of a fresh interpreter after importing `modules` (src/ and scripts/ on the path)."""
    path = [str(ROOT / "src"), str(ROOT / "scripts")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    r = subprocess.run([sys.executable, "-c", _CODE, json.dumps(modules), json.dumps(list(heavy))], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=300, check=False)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("LV_LOADED ")]
    assert r.returncode == 0 and lines, f"importing {modules} failed (rc {r.returncode}):\n{r.stderr[-3000:]}"
    return json.loads(lines[-1][len("LV_LOADED "):])
