"""T251 (A.4): the APK's crash/ANR file (CrashFile.java, plain Java) run with a desktop JDK, and static checks of MainActivity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "phone" / "lvapp" / "src" / "com" / "livevocab" / "app"
CRASH_FILE = SRC / "CrashFile.java"
MAIN = SRC / "MainActivity.java"

DRIVER = r"""
package com.livevocab.app;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.List;

public class Driver {
    static void out(String k, Object v) {
        System.out.println(k + "=" + String.valueOf(v).replace("\n", "\\n").replace("\t", "\\t"));
    }

    static void dump(String phase, List<CrashFile.Report> rs) {
        out(phase + "_count", rs.size());
        for (CrashFile.Report r : rs) {
            out(phase + "_kind", r.kind);
            out(phase + "_bytes_" + r.kind, r.text.getBytes(StandardCharsets.UTF_8).length);
            out(phase + "_text_" + r.kind, r.text);
        }
    }

    static StackTraceElement[] deep(int n) {
        StackTraceElement[] st = new StackTraceElement[n];
        for (int i = 0; i < n; i++) st[i] = new StackTraceElement("com.example.Deep" + i, "step", "Deep.java", i + 1);
        return st;
    }

    public static void main(String[] a) {
        File base = new File(a[0]);
        StringBuilder pad = new StringBuilder();
        for (int i = 0; i < 500; i++) pad.append('x');
        RuntimeException e = new IllegalStateException(
            "load failed https://h.example/p/q?token=SECRET1#frag and /api/x?code=SECRET2&b=1 " + pad);
        out("p1_write_crash", CrashFile.write(base, "crash", e, 1000L));
        out("p1_write_anr", CrashFile.write(base, "anr", CrashFile.stackText("blocked https://h.example/?k=SECRET3", deep(2000)), 2000L));
        out("p1_write_bad_kind", CrashFile.write(base, "../evil", e, 1L));
        out("p1_crash_exists", CrashFile.fileOf(base, "crash").isFile());
        out("p1_anr_exists", CrashFile.fileOf(base, "anr").isFile());
        dump("p1", CrashFile.readAndDelete(base));
        out("p1_crash_after", CrashFile.fileOf(base, "crash").exists());
        out("p1_anr_after", CrashFile.fileOf(base, "anr").exists());
        out("p1_again", CrashFile.readAndDelete(base).size());

        RuntimeException big = new RuntimeException("deep", new IllegalArgumentException("inner"));
        big.setStackTrace(deep(3000));
        out("p2_write", CrashFile.write(base, "crash", big, 3000L));
        out("p2_file_bytes", CrashFile.fileOf(base, "crash").length());
        dump("p2", CrashFile.readAndDelete(base));

        CrashFile.write(base, "anr", "first", 1L);
        String sent = CrashFile.read(base).get(0).text;
        CrashFile.write(base, "anr", "second", 2L);
        out("p3_delete_stale", CrashFile.deleteIfSame(base, "anr", sent));
        out("p3_kept", CrashFile.fileOf(base, "anr").isFile());
        String now = CrashFile.read(base).get(0).text;
        out("p3_delete_same", CrashFile.deleteIfSame(base, "anr", now));
        out("p3_gone", !CrashFile.fileOf(base, "anr").exists());
        out("strip_url", CrashFile.stripUrl("https://h.example/a/b?x=1#y"));
    }
}
"""


def _run_driver(tmp_path: Path) -> dict[str, list[str]]:
    javac, java = shutil.which("javac"), shutil.which("java")
    if not javac or not java:
        pytest.skip("javac/java not on PATH: the CrashFile.java unit check needs a JDK")
    pkg = tmp_path / "src" / "com" / "livevocab" / "app"
    pkg.mkdir(parents=True)
    shutil.copy(CRASH_FILE, pkg / "CrashFile.java")
    (pkg / "Driver.java").write_text(DRIVER, encoding="utf-8")
    classes = tmp_path / "classes"
    classes.mkdir()
    comp = subprocess.run(
        [javac, "-nowarn", "-encoding", "UTF-8", "-d", str(classes), str(pkg / "CrashFile.java"), str(pkg / "Driver.java")],
        check=False, capture_output=True, text=True, timeout=180,
    )
    assert comp.returncode == 0, comp.stderr
    store = tmp_path / "files"
    store.mkdir()
    run = subprocess.run(
        [java, "-cp", str(classes), "com.livevocab.app.Driver", str(store)],
        check=False, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    out: dict[str, list[str]] = {}
    for line in run.stdout.splitlines():
        k, _, v = line.partition("=")
        out.setdefault(k, []).append(v)
    return out


@pytest.fixture(scope="module")
def driver(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[str]]:
    return _run_driver(tmp_path_factory.mktemp("apk_log"))


def test_write_then_read_and_delete_two_kinds(driver):
    assert driver["p1_write_crash"] == ["true"]
    assert driver["p1_write_anr"] == ["true"]
    assert driver["p1_write_bad_kind"] == ["false"]      # only "crash" and "anr": no path from the kind
    assert driver["p1_crash_exists"] == ["true"] and driver["p1_anr_exists"] == ["true"]
    assert driver["p1_count"] == ["2"]
    assert driver["p1_kind"] == ["crash", "anr"]
    assert driver["p1_crash_after"] == ["false"] and driver["p1_anr_after"] == ["false"]
    assert driver["p1_again"] == ["0"]


def test_crash_text_message_cut_and_queries_stripped(driver):
    text = driver["p1_text_crash"][0].replace("\\n", "\n").replace("\\t", "\t")
    lines = text.split("\n")
    assert lines[0] == "kind: crash" and lines[1] == "time: 1000"
    head = lines[2]
    assert head.startswith("java.lang.IllegalStateException: load failed https://h.example/p/q and /api/x ")
    msg = head.split(": ", 1)[1]
    assert len(msg) == 200
    assert "SECRET" not in text and "token" not in text and "#frag" not in text and "?" not in text
    assert any(ln.startswith("\tat com.livevocab.app.Driver.main(Driver.java:") for ln in lines)


def test_anr_text_and_8k_cap(driver):
    anr = driver["p1_text_anr"][0].replace("\\n", "\n").replace("\\t", "\t")
    assert anr.startswith("kind: anr\ntime: 2000\nblocked https://h.example/\n\tat com.example.Deep0.step(Deep.java:1)\n")
    assert "SECRET" not in anr
    assert 8000 < int(driver["p1_bytes_anr"][0]) <= 8192


def test_big_throwable_capped(driver):
    assert driver["p2_write"] == ["true"]
    assert 8000 < int(driver["p2_file_bytes"][0]) <= 8192
    assert int(driver["p2_bytes_crash"][0]) <= 8192
    assert driver["p2_text_crash"][0].split("\\n")[2] == "java.lang.RuntimeException: deep"


def test_delete_only_the_report_that_was_sent(driver):
    assert driver["p3_delete_stale"] == ["false"]
    assert driver["p3_kept"] == ["true"]
    assert driver["p3_delete_same"] == ["true"]
    assert driver["p3_gone"] == ["true"]
    assert driver["strip_url"] == ["https://h.example/a/b"]


def test_crash_file_is_plain_java():
    src = CRASH_FILE.read_text(encoding="utf-8")
    assert "import android" not in src


def test_main_activity_logging_static():
    src = MAIN.read_text(encoding="utf-8")
    assert "public boolean onConsoleMessage(ConsoleMessage" in src
    assert "JSONObject.quote(" in src
    assert "LVLog.native(" in src and "LVLog.pageError(" in src and "LVLog.crash(" in src
    assert "window.LVLog&&" in src
    # the uncaught handler chains to the one that was there before
    assert "Thread.getDefaultUncaughtExceptionHandler()" in src
    assert "Thread.setDefaultUncaughtExceptionHandler(" in src
    assert "prev.uncaughtException(t, e)" in src
    # crash files are deleted only in the evaluateJavascript callback, and only on "true"
    assert "new ValueCallback<String>()" in src and '"true".equals(value)' in src and "CrashFile.deleteIfSame(" in src
    assert "CrashFile.stripUrl(" in src
    assert "getCookie" not in src
    assert "LOG_QUEUE_CAP = 200" in src
    assert "runOnUiThread(" in src
