"""The dashboard's demo features: the background-tab alert count, the CSV export, OK all, the proof under a history answer and the
presenter shortcuts. The pure helpers (the "demo helpers" block of dash.js) run in node; the wiring is checked on the files."""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

NODE = shutil.which("node")
STATIC = pathlib.Path(__file__).resolve().parents[2] / "src" / "secondlook" / "watch" / "static"
DASH_JS = (STATIC / "dash.js").read_text()
DASH_HTML = (STATIC / "dash.html").read_text()
DASH_CSS = (STATIC / "dash.css").read_text()
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def block(src: str, name: str) -> str:
    m = re.search(rf"// ==== {name}[^\n]*\n(.*?)// ==== end {name}", src, re.DOTALL)
    assert m, f"block {name} is missing"
    return m.group(1)


def run_js(body: str):
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    js = block(DASH_JS, "demo helpers") + "\n" + body
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": js}), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_dash_js_parses():
    r = subprocess.run([NODE, "--check", str(STATIC / "dash.js")], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr


@needs_node
def test_csv_fields_are_quoted_and_formulas_defused():
    out = run_js("""return [csvField(null), csvField(0.84), csvField(NaN), csvField(true), csvField('a "b", c'), csvField('=HYPERLINK(1)'),
      csvField('+1'), csvField('-2'), csvField('@x'), csvField('\\tx'), csvField('line1\\nline2')];""")
    assert out[:4] == ["", "0.84", "", "true"]
    assert out[4] == '"a ""b"", c"'
    assert out[5] == "\"'=HYPERLINK(1)\"" and out[6] == "\"'+1\"" and out[7] == "\"'-2\"" and out[8] == "\"'@x\"" and out[9] == "\"'\tx\""
    assert out[10] == '"line1\nline2"'


@needs_node
def test_alerts_csv_has_the_columns_and_runs_oldest_first():
    out = run_js("""
      const list = [
        { wall: '2026-11-29T10:02:00Z', rule: 'drinking', person: 'P1', scope: 'P1', p: 0.8, confirmP: 0.91, latency: 1.2, count: 3, span: 12, sentence: 'P1 drinks', acked: true },
        { wall: '2026-11-29T10:01:00Z', rule: '=cmd', person: null, scope: 'everyone', p: 0.5, confirmP: null, latency: null, count: 1, span: 0, sentence: null },
      ];
      return [alertsCsv(list), alertsCsv([]), csvFileName(new Date(Date.UTC(2026, 10, 29, 10, 2, 3, 456)))];
    """)
    text, empty, name = out
    lines = text.split("\r\n")
    assert lines[0] == "wall,rule,person,scope,confidence,confirm_confidence,latency_s,count,span_s,sentence,acked"
    assert lines[1] == '"2026-11-29T10:01:00Z","\'=cmd",,"everyone",0.5,,,1,0,,false'
    assert lines[2] == '"2026-11-29T10:02:00Z","drinking","P1","P1",0.8,0.91,1.2,3,12,"P1 drinks",true'
    assert lines[3] == "" and len(lines) == 4
    assert empty == lines[0] + "\r\n"
    assert name == "secondlook-alerts-2026-11-29T10-02-03Z.csv"


@needs_node
def test_unread_title_and_shortcuts():
    out = run_js("""
      const k = (key, o) => Object.assign({ key }, o || {});
      return [unreadTitle(0), unreadTitle(3),
        ['/', 'f', 'a', '1', '2', '3', 'x', 'F'].map((x) => shortcutAction(k(x), { tagName: 'BODY' })),
        ['INPUT', 'TEXTAREA', 'SELECT'].map((t) => shortcutAction(k('a'), { tagName: t })),
        shortcutAction(k('a'), { tagName: 'DIV', isContentEditable: true }),
        shortcutAction(k('a', { ctrlKey: true }), null), shortcutAction(k('a', { repeat: true }), null), shortcutAction(k('a'), null),
        shortcutAction(k('toString'), null)];
    """)
    assert out[0] == "SecondLook dashboard" and out[1] == "(3) SecondLook"
    assert out[2] == ["focus", "fullscreen", "ack", "live", "history", "analytics", None, None]
    assert out[3] == [None, None, None] and out[4] is None
    assert out[5] is None and out[6] is None and out[7] == "ack" and out[8] is None


@needs_node
def test_answer_proof_takes_the_first_rows_clip():
    out = run_js("""
      const row = { person: 'P2', text: 'holding a cup', start: '2026-11-29T10:00:00Z', start_ms: 1795946400000, clip: { alert_id: 'a1', thumb: '/t.jpg' } };
      return [answerProof([row, { clip: { alert_id: 'b' } }]), answerProof([]), answerProof(null), answerProof([{ text: 'x' }]),
        answerProof([{ text: 'y', start: '2026-11-29T10:00:00Z', clip: { thumb: '/u.jpg' } }])];
    """)
    full, empty, none, noclip, nostartms = out
    assert full == {"thumb": "/t.jpg", "alertId": "a1", "text": "holding a cup", "person": "P2", "startMs": 1795946400000,
                    "start": "2026-11-29T10:00:00Z"}
    assert empty is None and none is None and noclip is None
    assert nostartms["alertId"] is None and nostartms["startMs"] == 1795946400000


def test_the_new_controls_are_wired():
    h2 = DASH_HTML[DASH_HTML.index('id="panel-alerts"'):]
    h2 = h2[h2.index("<h2>"):h2.index("</h2>")]
    assert 'id="alerts-n"' in h2 and h2.index('id="alerts-n"') < h2.index('id="alerts-ack-all"')
    assert '<button class="btn sm hidden" type="button" id="alerts-ack-all"' in h2 and ">OK all</button>" in h2
    assert 'id="alerts-export"' in h2 and ">Export CSV</button>" in h2
    assert DASH_HTML.index('id="m-answer"') < DASH_HTML.index('id="m-proof"') < DASH_HTML.index('id="m-timeline"')
    assert ".mem-proof {" in DASH_CSS
    for s in ('$v("alerts-ack-all")', '$v("alerts-export")', '$v("m-proof")', "notifyHidden(a)", "showProof(res.rows)", "showProof(e.rows)",
              "Notification.requestPermission()", "document.title = unreadTitle(0)", "shortcutAction(e, document.activeElement)"):
        assert s in DASH_JS, s
    assert "acked: !!e.acked" in DASH_JS      # an alert acknowledged before a reload stays acknowledged
    assert "innerHTML" not in DASH_JS and "innerHTML" not in DASH_HTML
    assert not re.search(r"<[^>]+\s(style|on[a-z]+)=", DASH_HTML)


def test_slow_answers_do_not_overwrite_newer_ones():
    an = DASH_JS[DASH_JS.index("async function loadAnalytics()"):DASH_JS.index("function renderAnalytics()")]
    assert "const seq = ++anSeq;" in an and "if (seq !== anSeq) return;" in an
    assert an.count("clearTimeout(anTimer);") == 2      # the refresh is set once, by the newest call
    dr = DASH_JS[DASH_JS.index("async function openDrawer("):DASH_JS.index("function closeDrawer()")]
    assert "const seq = ++drawerSeq;" in dr and "if (seq !== drawerSeq) return;" in dr and "if (!frameUrls.length) return;" in dr
    ask = DASH_JS[DASH_JS.index('$("m-ask").onsubmit'):]
    assert "const seq = ++askSeq;" in ask[:600] and "if (seq !== askSeq) return;" in ask[:900]
