"""T251: the page side of the client log (src/secondlook/watch/static/lvlog.js), run in node with fakes (tests/unit/lvlog_driver_t251.js):
redaction, the 2,000-entry cap, the cost of one entry, upload batching (at most once per 10 s, at once on an error), sendBeacon when
hidden, "Report a problem", the APK calls, and a reload keeping the buffer. Plus static checks that every page loads it."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LVLOG = ROOT / "src/secondlook/watch/static/lvlog.js"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@pytest.fixture(scope="module")
def out():
    if NODE is None:
        pytest.skip("node is not installed")
    r = subprocess.run([NODE, str(Path(__file__).with_name("lvlog_driver_t251.js")), str(LVLOG)], capture_output=True, text=True,
                       timeout=120, check=False)
    got = json.loads(r.stdout or "{}")
    assert "error" not in got, got.get("error")
    return got


@needs_node
def test_redaction_in_the_page(out):
    r = out["redacted"]
    for name in ("token", "api_key", "session_id", "password", "code", "cookie", "csrf", "image"):
        assert name not in r
    assert r["url"] == "https://h.run/a/b"
    assert r["text"].startswith("len=21 #") and "drinking" not in json.dumps(r)
    assert len(r["msg"]) == 300
    assert out["instr"]["text"].startswith("len=27 #")
    dev = out["device_entry"]
    assert dev["page_url"] == "https://lv--x.modal.run/cam" and dev["net"] == "4g" and dev["w"] == 412
    assert out["device_ok"]


@needs_node
def test_the_buffer_keeps_the_newest_2000_and_one_entry_costs_under_1_ms(out):
    assert out["buf_len"] == 2000 and out["oldest_value"] == 500      # 2,500 added: the first 500 (and the device entry) went
    assert out["ms_per_entry"] < 1.0, out["ms_per_entry"]


@needs_node
def test_uploads_are_batched_and_never_more_often_than_every_10_s(out):
    assert out["fetch_before_10s"] == 0
    assert out["uploads"] >= 2 and out["min_gap_ms"] >= 10000 and out["max_batch"] <= 300
    assert out["body_keys"] == ["device", "entries", "page", "tab", "ver"]


@needs_node
def test_an_error_is_uploaded_at_once(out):
    assert out["error_delay_ms"] is not None and out["error_delay_ms"] <= 2000 and out["error_sent_once"]


@needs_node
def test_failed_fetches_are_logged_without_query(out):
    e = out["fetch_entry"]
    assert out["fetch_rethrown"] == "TypeError"
    assert e["url"] == "https://h.run/api/x" and e["failed"] == "TypeError" and e["method"] == "POST"


@needs_node
def test_send_beacon_when_hidden_with_the_csrf_in_the_body(out):
    assert out["beacons"] == 1 and out["beacon_has_csrf"] and out["beacon_entries"] >= 1 and out["beacon_marked"] and out["beacon_no_u"]


@needs_node
def test_report_uploads_at_once_and_hashes_an_instruction_note(out):
    assert out["report_ok"] is True and out["report_upload"] == 1
    assert out["report_entry"]["marked"] is True and out["report_entry"]["note"].startswith("len=") and "sitting" not in out["report_entry"]["note"]
    assert out["report_plain"] == "the picture froze"


@needs_node
def test_a_401_pauses_the_uploads(out):
    assert out["after_401"] == 0


@needs_node
def test_apk_calls_and_crash_is_saved_at_once(out):
    n = out["native"]
    assert n["level"] == "ERROR" and n["src"] == "https://h.run/app/app.js" and "?v=1" not in n["msg"]
    assert out["crash_saved"]


@needs_node
def test_a_reload_keeps_the_buffer(out):
    assert out["restored"] == 2000 and out["restored_sent"]


def test_every_page_loads_lvlog_first_with_its_endpoint():
    cam = (ROOT / "src/secondlook/watch/static/cam.html").read_text()
    dash = (ROOT / "src/secondlook/watch/static/dash.html").read_text()
    app = (ROOT / "src/secondlook/control/static/app.html").read_text()
    assert re.search(r'<script src="/static/lvlog.js" data-endpoint="/api/clientlog" data-page="cam"', cam)
    assert cam.index("lvlog.js") < cam.index("/speech.js")
    assert re.search(r'<script src="/static/lvlog.js" data-endpoint="/api/clientlog" data-page="dash"', dash)
    assert dash.index("lvlog.js") < dash.index("/speech.js")
    assert re.search(r'<script src="lvlog.js" data-endpoint="/api/c/clientlog" data-page="app"', app)
    assert app.index("lvlog.js") < app.index('src="app.js"')
    for page in (cam, dash, app):
        assert "Report a problem" in page


def test_instructions_reach_the_log_only_hashed():
    """C-31: the pages pass an instruction to LVLog.instr (length and hash), never to a plain field."""
    for f in ("src/secondlook/watch/static/cam.html", "src/secondlook/watch/static/dash.js"):
        s = (ROOT / f).read_text()
        assert 'LVLog.instr("instruction", text)' in s
        assert not re.search(r"LVLog\.(state|add|timing)\([^)]*\btext\b", s)
