"""T294 smoke failure: Modal images ship scripts/ plus secondlook/eval only, and modal_attrib._ae imports ava_person_eval for
gt_box_at / choose_other. ava_person_eval must import without secondlook.watch (its CLI defaults still come from build.NEW_PERSON:
tests/unit/test_det_ticks_t290.py)."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

CODE = """
import sys
sys.modules["secondlook.watch"] = None          # import secondlook.watch... -> ImportError, as in the Modal image
sys.path[:0] = [{scripts!r}, {src!r}]
import ava_person_eval as E
import modal_attrib as A
gt = {{"duration": 4.0, "target": {{"person": 1, "action": "drink", "phrase": "drinks", "start": 0.0, "end": 4.0}},
      "keyframes": [{{"t": 0.0, "persons": [{{"id": 1, "box": [0, 0, 10, 10], "actions": ["drink"]}}, {{"id": 2, "box": [20, 20, 40, 40], "actions": ["stand"]}}]}},
                    {{"t": 2.0, "persons": [{{"id": 1, "box": [10, 0, 20, 10], "actions": ["drink"]}}, {{"id": 2, "box": [20, 20, 40, 40], "actions": ["stand"]}}]}}]}}
assert E.gt_box_at(gt, 1.0) == [5.0, 0.0, 15.0, 10.0], E.gt_box_at(gt, 1.0)
assert A.person_box(gt, 1, 1.0) == [5.0, 0.0, 15.0, 10.0]
assert E.choose_other(gt) == 2
assert not any(m.startswith("secondlook.watch") and sys.modules[m] is not None for m in sys.modules)
print("ok")
"""


def test_ava_person_eval_imports_without_secondlook_watch():
    code = CODE.format(scripts=str(ROOT / "scripts"), src=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-I", "-c", code], check=False, capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("ok")
