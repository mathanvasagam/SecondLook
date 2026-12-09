"""T225: scripts/modal_control.py (the `lv-control` Modal app) and the key rotation helpers; nothing here talks to Modal."""
import os
import stat

import pytest
from test_control_t225 import FakeCipher

import modal_control as MC
from secondlook.control import keys

PYTEST_OUT = """\
.....F..
=========================== short test summary info ============================
FAILED tests/unit/test_a.py::test_one - assert 1 == 2
FAILED tests/unit/test_b.py::test_two[x] - boom
ERROR tests/unit/test_c.py::test_three - fixture
2 failed, 1 error, 40 passed, 3 skipped in 12.34s
"""


def test_parse_pytest_counts_and_ids():
    r = MC.parse_pytest(PYTEST_OUT)
    assert r == {"passed": 40, "failed": 3, "skipped": 3, "failing": ["tests/unit/test_a.py::test_one", "tests/unit/test_b.py::test_two[x]", "tests/unit/test_c.py::test_three"]}
    assert MC.parse_pytest("12 passed in 1.00s\n") == {"passed": 12, "failed": 0, "skipped": 0, "failing": []}
    assert MC.parse_pytest("nothing useful") == {"passed": 0, "failed": 0, "skipped": 0, "failing": []}


def test_run_unit_tests_prints_the_result_line_last(monkeypatch, tmp_path):
    lines = []

    class P:
        stdout, stderr, returncode = PYTEST_OUT, "", 1
    monkeypatch.setattr(MC.subprocess, "run", lambda *a, **k: P())
    res = MC.run_unit_tests(lambda s, **k: lines.append(s), root=str(tmp_path))
    assert res["passed"] == 40 and lines[-1].startswith(MC.RESULT_TAG)
    from secondlook.control import runner
    assert runner.RESULT_TAG == MC.RESULT_TAG


def test_check_runs_the_app_round_trip(monkeypatch):
    monkeypatch.setattr(MC, "CHECK_IMPORTS", tuple(n for n in MC.CHECK_IMPORTS if n != "cryptography.fernet"))
    out = []
    assert MC.run_check(lambda *a, **k: out.append(a[0]), cipher=FakeCipher()) == "check ok" and out[-1] == "check ok"


def test_check_imports_are_the_control_modules():
    for name in ("secondlook.control.server", "secondlook.control.jobs", "secondlook.control.store", "cryptography.fernet"):
        assert name in MC.CHECK_IMPORTS
    assert "cryptography" in MC.CONTROL_PIP and "cryptography" in MC.TEST_PIP


def test_the_app_is_defined_with_the_two_secrets_and_a_scale_to_zero_web_function():
    assert MC.modal is not None and MC.app.name == "lv-control"
    assert {"serve", "reaper", "check_remote", "unit_tests_remote", "start_job", "setup_job"} <= set(MC.app.registered_functions)
    assert {"check", "unit_tests", "deploy", "rotate_key"} <= set(MC.app.registered_entrypoints)


def test_build_manager_needs_the_secrets(monkeypatch):
    with pytest.raises(RuntimeError, match="lv-live-key"):
        MC.build_manager({"LV_CONTROL_KEY": "x"})
    monkeypatch.setattr("secondlook.control.store.DictBackend", lambda name: __import__("secondlook.control.store", fromlist=["x"]).MemoryBackend())
    with pytest.raises(ValueError, match="LV_CONTROL_KEY"):
        MC.build_manager({"LV_LIVE_KEY": "k" * 20})


def test_make_control_key_creates_once_and_never_prints(monkeypatch, capsys):
    made = {}

    class Missing(Exception):
        pass
    Missing.__name__ = "NotFoundError"

    class Sec:
        @staticmethod
        def from_name(name):
            raise Missing(name)
    monkeypatch.setattr(MC.modal, "Secret", Sec)
    assert MC.make_control_key(put=lambda n, v: made.update({n: v})) == "created"
    assert list(made) == ["lv-control-key"] and len(made["lv-control-key"]["LV_CONTROL_KEY"]) == 44
    assert capsys.readouterr().out == ""

    class Here:
        @staticmethod
        def from_name(name):
            return type("S", (), {"hydrate": lambda self: None})()
    monkeypatch.setattr(MC.modal, "Secret", Here)
    assert MC.make_control_key(put=lambda n, v: pytest.fail("created twice")) == "exists"


# ------------------------------------------------------------------ keys

def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def test_rotate_writes_the_file_mode_600_and_the_secret_and_prints_nothing(tmp_path, capsys):
    f = tmp_path / "sub" / "live_key"
    keys.write_key_file(f, "old-key-value")
    got = []
    keys.rotate(f, got.append)
    new = f.read_text().strip()
    assert got == [new] and new != "old-key-value" and len(new) >= 43 and mode(f) == 0o600
    assert not (tmp_path / "sub" / "live_key.new").exists()
    assert capsys.readouterr().out == ""
    keys.rotate(f, got.append)
    assert len({*got}) == 2      # random every time


def test_a_failed_secret_update_keeps_the_old_key(tmp_path):
    f = tmp_path / "live_key"
    keys.write_key_file(f, "old-key-value")

    def boom(_):
        raise RuntimeError("modal down")
    with pytest.raises(RuntimeError):
        keys.rotate(f, boom)
    assert f.read_text().strip() == "old-key-value" and mode(f) == 0o600 and not (tmp_path / "live_key.new").exists()


def test_fernet_key_format_without_cryptography():
    import base64
    k = keys.new_fernet_key()
    assert len(base64.urlsafe_b64decode(k)) == 32 and k != keys.new_fernet_key()


def test_put_secret_force_overwrites_without_argv_values(tmp_path):
    import modal_control as MC
    seen = {}

    def run(argv, **kw):
        seen["argv"] = argv
        path = argv[argv.index("--from-json") + 1]
        import json as _j
        import os
        import pathlib
        import stat
        seen["mode"] = stat.S_IMODE(os.stat(path).st_mode)
        seen["vals"] = _j.loads(pathlib.Path(path).read_text())

        class R:
            returncode = 0
        return R()
    MC.put_secret_force("lv-live-key", {"LV_LIVE_KEY": "secret-value-xyz"}, run=run)
    assert "--force" in seen["argv"] and "secret-value-xyz" not in " ".join(seen["argv"])
    assert seen["mode"] == 0o600 and seen["vals"] == {"LV_LIVE_KEY": "secret-value-xyz"}


def test_parse_junit_counts_passes_failures_and_errors(tmp_path):
    f = tmp_path / "j.xml"
    f.write_text('<testsuites><testsuite><testcase classname="a" name="ok"/><testcase classname="a" name="bad"><failure/></testcase>'
                 '<testcase classname="b" name="err"><error/></testcase><testcase classname="b" name="sk"><skipped/></testcase>'
                 '</testsuite></testsuites>')
    assert MC.parse_junit(f) == {"passed": 1, "failed": 2, "skipped": 1, "failing": ["a::bad", "b::err"]}
    assert MC.parse_junit(tmp_path / "missing.xml") is None


# ------------------------------------------------------------------ T241


def test_start_job_timeout_covers_the_longest_period_and_the_test_image_has_node():
    from secondlook.control import config
    assert MC.MAX_MINUTES == config.load().max_minutes                       # C-54: the spawned Start lives as long as a period
    assert MC.START_JOB_TIMEOUT_S == (config.load().max_minutes + 40) * 60
    assert "nodejs" in MC.TEST_APT                                           # C-40: the browser-voice tests run in Setup


def test_t304_select_and_tb_of_the_unit_test_run(monkeypatch, tmp_path):
    """T304: the default run is the Setup job's (all of tests/unit, --tb=line); --select takes node ids / paths or a -k expression."""
    assert MC.pytest_args() == ["-q", "tests/unit", "-p", "no:cacheprovider", "--tb=line", "-rfE"]
    ids = "tests/unit/test_t221.py::test_the_server_logs_the_queue_wait_of_each_request tests/unit/test_app_t247.py"
    assert MC.pytest_args(ids, "long") == ["-q", *ids.split(), "-p", "no:cacheprovider", "--tb=long", "-rfE"]
    assert MC.pytest_args(" test_app_t247 or test_c60 ")[:4] == ["-q", "tests/unit", "-k", "test_app_t247 or test_c60"]
    with pytest.raises(ValueError, match="--tb"):
        MC.pytest_args("", "everything")
    calls, lines = [], []

    class P:
        stdout, stderr, returncode = "~" * 5000 + PYTEST_OUT, "", 1
    monkeypatch.setattr(MC.subprocess, "run", lambda argv, **k: (calls.append(argv), P())[1])
    MC.run_unit_tests(lambda s, **k: lines.append(s), root=str(tmp_path), select="test_c60", tb="long")
    assert calls[-1][3:9] == ["-q", "tests/unit", "-k", "test_c60", "-p", "no:cacheprovider"] and "--tb=long" in calls[-1]
    assert lines[0].count("~") == 5000      # the whole output, not its last 3000 characters
    MC.run_unit_tests(lambda s, **k: lines.append(s), root=str(tmp_path))
    assert calls[-1][3:8] == ["-q", "tests/unit", "-p", "no:cacheprovider", "--tb=line"] and lines[-2].count("~") < 3000


def test_run_unit_tests_reports_the_skipped_count(monkeypatch, tmp_path):
    class P:
        stdout, stderr, returncode = PYTEST_OUT, "", 1
    monkeypatch.setattr(MC.subprocess, "run", lambda *a, **k: P())
    assert MC.run_unit_tests(lambda *a, **k: None, root=str(tmp_path))["skipped"] == 3


def test_the_web_app_spawns_the_start_job(monkeypatch):
    built = {}
    monkeypatch.setattr(MC, "build_manager", lambda env=None, spawner=None: (built.update(spawner=spawner), (None, "k"))[1])
    monkeypatch.setattr("secondlook.control.server.create_control_app", lambda mgr, key, cfg: "app")
    assert MC.build_app(spawner="S") == "app" and built["spawner"] == "S"


def test_the_web_app_spawns_setup_and_resolves_control_url(monkeypatch):
    """T327 (F31 B4): real build_app -> build_manager path wires setup_spawner and resolves LV_CONTROL_URL."""
    from secondlook.control import store as ST
    monkeypatch.setattr("secondlook.control.store.DictBackend", lambda name: ST.MemoryBackend())
    monkeypatch.setattr(MC.modal, "Function", type("F", (), {
        "from_name": staticmethod(lambda app, fn: type("Web", (), {"get_web_url": staticmethod(lambda: "https://ws--lv-control-serve.modal.run")})()),
    }))
    captured = {}
    monkeypatch.setattr("secondlook.control.server.create_control_app", lambda mgr, key, cfg, **kw: captured.update(mgr=mgr) or "app")
    assert MC.build_app(env={"LV_LIVE_KEY": "k" * 20, "LV_CONTROL_KEY": MC.keys_fernet() if hasattr(MC, "keys_fernet") else keys.new_fernet_key()},
                        spawner="S1", setup_spawner="S2") == "app"
    mgr = captured["mgr"]
    assert mgr.spawner == "S1" and mgr.setup_spawner == "S2"
    assert mgr._control_url_env() == {"LV_CONTROL_URL": "https://ws--lv-control-serve.modal.run"}


def test_check_control_url_reaches_deploy_env(monkeypatch):
    """T327 (F31 B4): real build_manager -> runner.deploy env path carries LV_CONTROL_URL."""
    from secondlook.control import store as ST
    monkeypatch.setattr("secondlook.control.store.DictBackend", lambda name: ST.MemoryBackend())
    monkeypatch.setattr(MC.modal, "Function", type("F", (), {
        "from_name": staticmethod(lambda app, fn: type("Web", (), {"get_web_url": staticmethod(lambda: "https://ws--lv-control-serve.modal.run")})()),
    }))
    mgr, _ = MC.build_manager({"LV_LIVE_KEY": "k" * 20, "LV_CONTROL_KEY": keys.new_fernet_key()})
    assert mgr._control_url_env() == {"LV_CONTROL_URL": "https://ws--lv-control-serve.modal.run"}
