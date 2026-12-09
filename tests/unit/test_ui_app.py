"""U3 (docs/UI_REDESIGN.md sections 3, 10 and 12): the app shell and views under src/secondlook/control/static/ui - the pure helpers of
ui/lib/model.js run in node, the ids the scripts look up exist in index.html, every live route the views call passes the control
proxy's allowlist and every control route exists on lv-control, the first-view script budget, and the mock's /ui/, /live/* and
lifecycle states (scripts/dash_mock_server.py)."""
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import dash_mock_server as M
from secondlook.control import proxy as PX

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "secondlook" / "control" / "static" / "ui"
APP_JS = sorted(p for p in UI.rglob("*.js") if p.name != "gallery.js")
INDEX = (UI / "index.html").read_text()
NODE = shutil.which("node")


# ---- static checks
def test_index_loads_one_module_and_the_styles():
    assert re.findall(r"<script[^>]*>", INDEX) == ['<script type="module" src="/ui/app.js">']
    for css in ("tokens.css", "base.css", "components.css", "views.css"):
        assert f'href="/ui/{css}"' in INDEX
    assert not re.search(r"\son[a-z]+\s*=|\sstyle\s*=|<style", INDEX)


def test_every_id_the_scripts_look_up_exists():
    ids = set(re.findall(r'\bid="([\w-]+)"', INDEX))
    used = set()
    for p in APP_JS:
        src = p.read_text()
        used |= set(re.findall(r'\$\("#([\w-]+)"', src)) | set(re.findall(r'getElementById\("([\w-]+)"\)', src))
    assert used, "no lookups found"
    assert used - ids == set()


def test_no_unsafe_dom_in_the_views():
    for p in APP_JS:
        src = p.read_text()
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", ".style.cssText",
                    "setAttribute(\"style\""):
            assert bad not in src, f"{p.name}: {bad}"
        assert not re.search(r"https?://(?!www\.w3\.org/)", src), f"{p.name}: third-party URL"
        assert not re.search(r"setAttribute\(\s*[\"']on", src), f"{p.name}: inline handler"


# the live and control paths the views call: live("x"), live(`x/${y}`), liveUrl("x"), ctl("x")
CALL = re.compile(r'\b(live|liveUrl|liveHas|ctl)\(\s*(["`])((?:(?!\2).)*)\2')


def calls() -> list[tuple[str, str, str]]:
    out = []
    for p in APP_JS:
        for fn, _q, path in CALL.findall(p.read_text()):
            out.append((p.name, fn, path))
    return out


def concrete(path: str) -> str:
    """A template path with sample values: `alerts/${id}/ack` -> alerts/a1/ack (the query string dropped)."""
    return re.sub(r"\$\{[^}]*\}", "a1", path).split("?")[0]


def test_every_live_path_passes_the_proxy_allowlist():
    live = [(f, p) for f, fn, p in calls() if fn in ("live", "liveUrl", "liveHas")]
    assert len(live) >= 40, len(live)
    bad = [(f, p) for f, p in live if PX.allowed_path(concrete(p)) is None]
    assert bad == []
    assert "pair" not in {concrete(p).split("/")[0] for _, p in live}      # /live/api/pair is not proxied: devices pair through the control


def control_routes() -> set[str]:
    src = (ROOT / "src" / "secondlook" / "control" / "server.py").read_text()
    return {m for m in re.findall(r'"/api/c/([a-z_/]+)"', src)}


def test_every_control_path_exists_on_lv_control():
    ctl = {concrete(p) for _f, fn, p in calls() if fn == "ctl"}
    assert {"status", "login", "start", "stop", "extend", "pair", "pair/claim", "idle", "budget", "logout", "logout_all", "audit", "me"} <= ctl
    assert ctl - control_routes() == set()


def test_model_allowlist_equals_the_proxy():
    src = (UI / "lib" / "model.js").read_text()
    exact = set(re.findall(r'"([\w.]+)"', re.search(r"LIVE_EXACT = \[([^\]]*)\]", src).group(1)))
    trees = set(re.findall(r'"([\w.]+)"', re.search(r"LIVE_TREES = \[([^\]]*)\]", src, re.DOTALL).group(1)))
    assert exact == set(PX.EXACT) and trees == set(PX.TREES)


def static_graph(entry: pathlib.Path) -> set[pathlib.Path]:
    seen: set[pathlib.Path] = set()
    todo = [entry.resolve()]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        for rel in re.findall(r'^\s*import\s[^;]*?from\s+"(\.[^"]+)"', p.read_text(), flags=re.MULTILINE):
            todo.append((p.parent / rel).resolve())
    return seen


def test_first_view_script_budget():
    """The shell and Home (the first route) with everything they import statically: under 150 KB; the other views load on use."""
    first = static_graph(UI / "app.js") | static_graph(UI / "views" / "home.js")
    total = sum(p.stat().st_size for p in first)
    assert total < 150 * 1024, total
    assert not any(p.name in ("activity.js", "rules.js", "settings.js") for p in first)      # dynamic imports only


def test_views_load_lazily_from_the_router():
    src = (UI / "router.js").read_text()
    for v in ("home", "activity", "rules", "settings", "live"):
        assert f'import("./views/{v}.js")' in src


# ---- model.js in node
SCRIPT = """
import * as M from __MODEL__;
const now = Date.UTC(2026, 11, 2, 12, 0, 0) / 1000;
let m = M.emptyModel();
const ev = (e) => { m = M.applyEvent(m, e, {names: {P1: "Dad"}, levels: {"drinks water": "urgent"}, now}); };
ev({type: "alert", id: "a1", wall: "2026-12-02T11:00:00Z", rule: "drinks water", person: "P1", confirm: {p_x: 0.95, gate: {min_p: 0.6}}, thumb: "/api/history/alerts/a1/thumb.jpg"});
ev({type: "alert", id: "a2", wall: "2026-12-02T11:30:00Z", rule: "opens the door", person: "unassigned"});
ev({type: "alert", id: "a3", wall: "2026-12-01T09:00:00Z", rule: "someone falls", scope: "everyone"});
ev({type: "alert", id: "a2", wall: "2026-12-02T11:30:00Z", rule: "dup"});
ev({type: "alert_suppressed", id: "a4", wall: "2026-12-02T10:00:00Z", rule: "opens the door"});
ev({type: "alert_sentence", ids: ["a2"], sentence: "P2 pulls the handle."});
ev({type: "alert_ack", id: "a1", by: "Anna", wall: now - 5});
ev({type: "alert_feedback", id: "a4", verdict: "true"});
ev({type: "memory_answer", question: "did Dad drink?", answer: "Yes, twice.", observed: true, times_ms: [now * 1000 - 600000]});
ev({type: "instruction", text: "tell me when someone falls", mode: "add", labels: ["falls"], conditions: {falls: {hours: [[1380, 360]], hold_s: 15}}, time_notes: ["watched only 23:00-06:00 (local time)"]});
ev({type: "plan_error", text: "x", say: "No P9 selected."});
ev({type: "routine_missed", name: "medicine"});
ev({type: "zones_changed", zones: [{name: "door", kind: "zone", points: [[0,0],[1,0],[1,1]]}]});
ev({type: "unknown_kind"});
const items = M.mergeAlerts([{id: "h1", t: now - 86400 * 2, rule: "opens the door", person: ""}], m.alerts).map((a) => ({...a, kind: "alert"}))
  .concat(m.answers.map((a) => ({...a, kind: "answer", t: now - 60})));
const vbuf = (() => { const hdr = new TextEncoder().encode(JSON.stringify({type: "frame", seq: 7, t: 1.5, w: 4, h: 3}));
  const b = new Uint8Array(4 + hdr.length + 2); new DataView(b.buffer).setUint32(0, hdr.length, false); b.set(hdr, 4); b.set([0xff, 0xd8], 4 + hdr.length); return b.buffer; })();
const th = M.makeThrottle(10000, 2000);
const out = {
  routes: ["", "#/activity", "#/settings/people", "#/settings/nope", "#/live/mock%20cam", "#/rules?new=1&pack=eldercare", "#/zzz"].map(M.parseRoute),
  allowed: ["state", "frame.jpg", "alerts/a1/ack", "history/summary?days=7", "pair", "stopping", "../x", "alerts//x", "routines?id=3", "clientlog"].map(M.liveAllowed),
  cond: [M.condWords({hours: [[1380, 360]], hold_s: 15}), M.condWords({absent_s: 7200, absent_kind: "motion"}), M.condWords(null)],
  rule: M.ruleView({label: "drinks water", scope: "P1", tier: "high_recall", hold_s: 30}, {names: {P1: "Dad"}, levels: {}, lastAlert: {"drinks water": 5}}),
  ruleFall: M.ruleView({label: "falls", question: "Is the person falling?"}),
  readd: [M.reAddText({label: "someone falls"}), M.reAddText({label: "drinks water", scope: "P1"})],
  model: {alerts: m.alerts.map((a) => [a.id, a.who, a.level, a.rating, !!a.ack, a.suppressed, a.sentence, a.thumb]), answers: m.answers.length,
    instr: m.instructions.length, err: m.planErrors[0].why, missed: m.lastMissed.name, zones: m.zones.length, tick: m.routinesTick},
  unresolved: M.unresolved(m.alerts).map((a) => a.id),
  summary: M.instructionSummary(m.instructions[0]),
  groups: M.groupByDay(items, now).map((g) => [g.label, g.items.length]),
  filters: ["attention", "all", "alerts", "answers"].map((k) => M.filterItems(items, {kind: k}).length)
    .concat([M.filterItems(items, {kind: "rule", value: "opens the door"}).length, M.filterItems(items, {kind: "person", value: "P1"}).length]),
  digest: M.localDigest(items.filter((x) => x.t > now - 86400)).map((l) => l.text),
  week: M.weekLines({days: 7, n_alerts: 32, n_sessions: 3, per_rule: [{rule: "opens the door", count: 12}, {rule: "drinks water", count: 10}],
    per_person: [{person: "P1", count: 13}, {person: "unassigned", count: 8}], per_hour: [{hour: "2026-11-29T15:00:00Z", count: 8}, {hour: "2026-11-30T16:00:00Z", count: 5}]}).map((l) => l.text),
  csv: M.toCsv([["a", "b"], ["x,y", "=cmd"], ['say "hi"', 3]]),
  grid: [M.gridRect([0]), M.gridRect([5, 10]), M.gridRect([]), M.gridRect([99])],
  nudge: M.nudge([[0.9, 0.1], [1, 0.1], [1, 0.5]], 0.05, -0.2),
  zprob: [M.zoneProblem("Front door", [[0,0],[1,0],[1,1]], []), M.zoneProblem("", [[0,0],[1,0],[1,1]], []), M.zoneProblem("door", [[0,0]], []),
    M.zoneProblem("door", [[0,0],[1,0],[1,1]], [{name: "door"}])],
  body: M.zonesBody([{name: " Front  Door ", kind: "ignore", points: [[0, 0], [1, 0], [1, 1]]}]),
  devices: ["Mozilla/5.0 (Linux; Android 14; Pixel 8) Chrome/12", "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0)", "Chrome on Linux", ""].map(M.deviceName),
  cams: M.cameraList({cameras: [{id: "c1", device: "Mozilla/5.0 (iPhone)", active: true, last_frame_age_s: 0.4}, {id: "c2", device: "x", active: false}]}, {c2: "Kitchen"}),
  noCams: M.cameraList({camera: {connected: false}}).length,
  first: [M.firstRun({}), M.firstRun({state: {cameras: [{id: "a"}], watch: [{label: "x"}]}, notify: {settings: {level1: ["ntfy"]}, configured: {ntfy: true}}})],
  answer: [M.answerView("how many?", {path: "count", count: 2, times_ms: [1000, 2000], observed: true, answer: "2 times", thumbs: ["a"]}),
    M.answerView("q", {observed: false, answer: "Not seen."}), M.answerView("q", null)],
  video: (() => { const r = M.parseVideoMessage(vbuf); return [r.hdr.seq, r.offset]; })(),
  videoBad: [M.parseVideoMessage(new ArrayBuffer(3)), M.parseVideoMessage(new Uint8Array([0, 0, 0, 0, 1]).buffer)],
  speech: Array.from(M.speechHeader(3, "audio/webm;codecs=opus", 1234.4).slice(0, 4)),
  backoff: [M.backoff(0, 0.5), M.backoff(3, 0.5), M.backoff(20, 0.5), M.backoff(20, 0.5, 30000)],
  close: [4401, 4502, 4429, 4403, 4404, 4503, 1006].map(M.closeMeaning),
  throttle: [th("a", 0), th("a", 1000), th("a", 5000), th("b", 6000), th("b", 7000), th("a", 16000)],
  what: ["Tell me when someone falls.", "please notify me if the door opens", "Let me know when Dad gets up", "someone smokes"].map(M.whatOf),
  evidence: ["GMDCSA-24 falls M205 (recall 28/30, 1/30 false) and URFD", "not measured", "Charades M206 (pooled: recall 32/40, 2/20 false)", "some set"].map(M.evidenceText),
  question: ["did Mum take her pills?", "how many times did Dad drink", "tell me when the door opens", "Watch P1 for walking", "Is anyone at the door?", "remind me at 9"].map(M.looksLikeQuestion),
  facts: M.alertFacts({id: "a1", p: 0.84, latency: 5.08, count: 2, confirm: {p_x: 0.85, gate: {min_p: 0.6, path: "min_p"}, delay_s: 1.4, backend: "mock"}}, null),
  // the server features of section 8: levels and snooze on the rule, certainty and ack by name on the alert, preview, slots, consent
  ruleServer: M.ruleView({label: "drinks water", level: "urgent", paused_until: now + 600}, {levels: {"drinks water": "notice"}, now}),
  ruleOld: M.ruleView({label: "drinks water", paused_until: now - 5}, {levels: {"drinks water": "urgent"}, now}),
  snooze: [M.snoozeBody("x", "30m"), M.snoozeBody("x", "2h"), M.snoozeBody("x", "tomorrow", -60), M.snoozeBody("x", "resume")],
  snoozeText: [M.snoozeText(now + 1800, now), M.snoozeText(Date.UTC(2026, 11, 3) / 1000, now), M.snoozeText(Date.UTC(2026, 11, 3, 9) / 1000, now)],
  camQs: [0, 1, 3, "2", -1, null].map(M.camQs).concat([M.camPath("state", 2), M.camPath("history/summary?days=7", 1), M.camPath("state", 0)]),
  ack: [M.ackBody("  Anna  "), M.ackBody(""), M.ackBody("x".repeat(33)), M.ackWho("link"), M.ackWho(""), M.ackWho("Anna")],
  certServer: (() => { const a = M.alertView({id: "c1", rule: "falls", confirm: {p_x: 0.5, gate: {min_p: 0.8, path: "joint"}}, certainty: {key: "looks", words: "Looks like"}});
    return [a.confirm.certainty, a.confirm.p_x]; })(),
  ackEvent: (() => { let x = M.applyEvent(M.emptyModel(), {type: "alert", id: "k1", rule: "falls"});
    x = M.applyEvent(x, {type: "alert_ack", id: "k1", by: "link", wall: now}); return x.alerts[0].ack; })(),
  preview: M.previewParts("tell me when Dad falls at night", {mode: "add", rules: [{label: "falls (P1)", scope: "P1", zone: "door", level: "notice",
    conditions: {hours: [[1380, 360]], hold_s: 10, level: "notice"}}]}, {names: {P1: "Dad"}}),
  previewNone: M.previewParts("tell me when someone falls", null),
  previewQ: M.previewParts("did Dad eat?", {mode: "question", rules: []}),
  previewSel: M.previewParts("track this person", {mode: "select", rules: [], say: "I will follow this person and outline them on the Live view."}).mode,
  selected: (() => { let x = M.applyEvent(M.emptyModel(), {type: "auto_select", text: "follow me", label: "P1", say: "Following you as P1.", selection_only: true}, {now});
    x = M.applyEvent(x, {type: "auto_select", text: "track the man in red and tell me when he sits", label: "P2", say: null, selection_only: false}, {now});
    return x.selections; })(),
  asked: M.applyEvent(M.emptyModel(), {type: "auto_select_ask", text: "track this person", say: "I see 2 people ... Which one?", cam: 1,
    candidates: [{track_id: 7, label: "P2", pos: "on the left"}, {track_id: 12, label: "P3", pos: "on the right"}]}, {now}).asks,
  slots: [M.slotList({cameras: [{slot: 0, name: "", device: "Mozilla/5.0 (iPhone)", connected: true, last_frame_age_s: 0.2}, {slot: 1, name: "Kitchen", connected: false},
    {slot: 2}, {slot: 3}, {slot: 4}]}), M.slotList({}), M.slotList(null)],
  camNames: M.cameraList({camera_names: {"0": "Dad's room"}, cameras: [{id: "c1", device: "x", active: true}, {id: "c2", device: "y", active: false}]}),
  alias: M.aliasBody("P1", "Mom", "guardian", "2026-12-02"),
  quiet: [M.quietText([[1320, 420]]), M.quietText([]), M.quietText(null)],
};
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def js():
    if NODE is None:
        pytest.skip("node is not installed")
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT.replace("__MODEL__", json.dumps((UI / "lib" / "model.js").as_uri()))], check=False,
                       capture_output=True, text=True, env={**os.environ, "TZ": "UTC"}, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_routes(js):
    r = js["routes"]
    assert [(x["name"], x["sub"]) for x in r] == [("home", ""), ("activity", ""), ("settings", "people"), ("settings", ""),
                                                ("live", "mock cam"), ("rules", ""), ("home", "")]
    assert r[5]["query"] == {"new": "1", "pack": "eldercare"}


def test_live_allowlist(js):
    assert js["allowed"] == [True, True, True, True, False, False, False, False, True, False]


def test_rules_in_words(js):
    assert js["cond"][0] == {"when": "23:00-06:00", "hold": "for 15 s"}
    assert js["cond"][1] == {"when": "", "hold": "after 2 h with no movement"}
    r = js["rule"]
    assert r["sentence"] == "Tell me when Dad drinks water" and r["who"] == "Dad" and r["hold"] == "for 30 s"
    assert (r["sensitivity"], r["tier"], r["level"], r["lastAlert"]) == ("More alerts", "high_recall", "notice", 5)
    assert js["ruleFall"]["sentence"] == "Tell me when someone falls" and js["ruleFall"]["level"] == "urgent"
    assert js["readd"] == ["Tell me when someone falls", "P1: drinks water"]
    s = js["summary"]
    assert s["rules"] == [{"label": "falls", "chips": ["23:00-06:00", "for 15 s"], "tier": ""}]
    assert s["notes"] == ["Watched only 23:00-06:00 (local time)"]


def test_events_fold_into_the_model(js):
    m = js["model"]
    a1, a2, a3, a4 = sorted(m["alerts"], key=lambda a: a[0])
    assert a1 == ["a1", "Dad", "urgent", None, True, False, "", "/api/history/alerts/a1/thumb.jpg"]      # level chosen on this device
    assert a2[1] == "someone" and a2[6] == "P2 pulls the handle." and a2[7] == "history/alerts/a2/thumb.jpg"
    assert a3[2] == "urgent"      # life-safety wording
    assert a4[3] == "right" and a4[5] is False      # rated right: back from the hidden group
    assert len(m["alerts"]) == 4      # the duplicate a2 is ignored
    assert (m["answers"], m["instr"], m["err"], m["missed"], m["zones"], m["tick"]) == (1, 1, "No P9 selected.", "medicine", 1, 1)
    assert js["unresolved"] == ["a3", "a2"]      # Urgent first, then newest; acknowledged and rated ones are resolved


def test_activity_helpers(js):
    assert js["groups"] == [["Today", 4], ["Yesterday", 1], ["Mon 30 Nov", 1]]
    assert js["filters"] == [3, 6, 5, 1, 3, 1]
    assert js["digest"][0] == "Opens the door: 2 times" and any(t.startswith("First at") for t in js["digest"])
    assert js["week"][0] == "32 alerts in 7 days, 3 watching sessions"
    assert js["week"][1] == "Most often: opens the door (12) and drinks water (10)"
    assert js["week"][2] == "People: P1 (13)" and js["week"][3] == "Busiest hour: 15:00-16:00"
    assert js["csv"] == 'a,b\r\n"x,y","=cmd"\r\n"say ""hi""",3\r\n'      # quoting and no spreadsheet formulas
    labels = [f[0] for f in js["facts"]]
    assert labels[:3] == ["Score", "Check score", "Gate"] and "Alert id" in labels


def test_zone_helpers(js):
    assert js["grid"][0] == [[0, 0], [0.25, 0], [0.25, 0.25], [0, 0.25]]
    assert js["grid"][1] == [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
    assert js["grid"][2] is None and js["grid"][3] is None
    assert js["nudge"] == [[0.9, 0], [1, 0], [1, 0.4]]      # clamped at the right and top edges
    assert js["zprob"][0] is None and "name" in js["zprob"][1] and "3 corners" in js["zprob"][2] and "already" in js["zprob"][3]
    assert js["body"] == {"zones": [{"name": "front door", "kind": "ignore", "points": [[0, 0], [1, 0], [1, 1]]}]}


def test_cameras_and_first_run(js):
    assert js["devices"] == ["Android phone", "iPhone", "Chrome on Linux", "Camera"]
    assert [(c["id"], c["name"], c["active"], c["ageS"]) for c in js["cams"]] == [("c1", "iPhone", True, 0.4), ("c2", "Kitchen", False, None)]
    assert js["noCams"] == 0
    assert js["first"][0]["done"] is False and js["first"][1] == {"camera": True, "rule": True, "recipient": True, "minutes": False, "done": True}


def test_answers_and_words(js):
    a = js["answer"]
    assert a[0]["times"] == [1, 2] and a[0]["clips"] == 1 and a[0]["state"] == "answered"
    assert a[1]["state"] == "none" and a[2]["state"] == "error"
    assert js["what"] == ["someone falls", "the door opens", "Dad gets up", "someone smokes"]
    assert js["evidence"] == ["Tested on recorded clips: caught 28 of 30, 1 false alarm in 30", "Not tested yet",
                              "Tested on recorded clips: caught 32 of 40, 2 false alarms in 20", "Tested on recorded clips"]
    assert js["question"] == [True, True, False, False, True, False]


def test_sockets_helpers(js):
    assert js["video"] == [7, 4 + len(json.dumps({"type": "frame", "seq": 7, "t": 1.5, "w": 4, "h": 3}, separators=(",", ":")))]
    assert js["videoBad"] == [None, None]
    assert js["speech"][:3] == [0, 0, 0] and js["speech"][3] > 20
    assert js["backoff"] == [500, 4000, 15000, 30000]
    assert js["close"] == ["signedout", "notrunning", "toomany", "refused", "refused", "stopping", "network"]
    assert js["throttle"] == [True, False, False, True, False, True]


def test_server_features_in_the_helpers(js):
    """Section 8 on the page: the server's level and snooze win over this device's, certainty and ack names from the server, the
    preview as interpretation parts, camera slots and names, consent and quiet hours."""
    r = js["ruleServer"]
    assert r["level"] == "urgent" and r["levelOnServer"] is True and r["pausedUntil"] > 0
    assert js["ruleOld"]["level"] == "urgent" and js["ruleOld"]["levelOnServer"] is False and js["ruleOld"]["pausedUntil"] is None
    assert js["snooze"] == [{"label": "x", "minutes": 30}, {"label": "x", "minutes": 120}, {"label": "x", "until": "tomorrow", "tz_offset_min": -60},
                            {"label": "x", "minutes": 0}]
    assert js["snoozeText"] == ["12:30", "midnight", "tomorrow 09:00"]
    assert js["camQs"] == ["", "cam=1", "cam=3", "cam=2", "", "", "state?cam=2", "history/summary?days=7&cam=1", "state"]
    assert js["ack"] == [{"by": "Anna"}, {}, {}, "Someone (from a message link)", "Someone", "Anna"]
    assert js["certServer"] == ["looks", 0.5]      # the server's words, not the page's own reading of the gate
    assert js["ackEvent"]["by"] == "Someone (from a message link)"
    p = js["preview"]
    assert [x["key"] for x in p["parts"]] == ["what", "who", "where", "when", "hold"] and p["parts"][0]["value"] == "falls"
    assert p["parts"][1]["value"] == "Dad" and p["level"] == "notice" and p["serverLevel"] == "notice" and p["labels"] == ["falls (P1)"]
    assert js["previewNone"]["level"] == "urgent" and js["previewNone"]["serverLevel"] is None and js["previewQ"]["mode"] == "question"
    s = js["slots"][0]
    assert [c["id"] for c in s] == ["0", "1", "2", "3"] and s[0]["name"] == "iPhone" and s[1]["name"] == "Kitchen" and s[1]["connected"] is False
    assert s[2]["name"] == "Camera 3" and js["slots"][1] is None and js["slots"][2] is None
    assert [c["name"] for c in js["camNames"]] == ["Dad's room", "y"]
    assert js["alias"] == {"ref": "P1", "name": "Mom", "consent": {"by": "guardian", "date": "2026-12-02"}}
    assert js["quiet"] == ["22:00-07:00", "", ""]


def node_check_module(path):
    """`node --check` of an ES module on any node version: a copy named .mjs is parsed as a module (older node reads .js as
    CommonJS unless a package.json says otherwise)."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        dst = pathlib.Path(d) / (pathlib.Path(path).stem + ".mjs")
        shutil.copyfile(path, dst)
        return subprocess.run([NODE, "--check", str(dst)], check=False, capture_output=True, text=True, timeout=60)


def test_every_app_module_parses():
    if NODE is None:
        pytest.skip("node is not installed")
    for p in APP_JS:
        r = node_check_module(p)
        assert r.returncode == 0, f"{p.name}: {r.stderr}"


# ---- the mock: /ui/, the proxy routes, the lifecycle states
@pytest.fixture()
def mock():
    ctl = M.Control("k" * 12, step_s=1.0)
    ctl.open_up()
    with TestClient(M.create_app(control=ctl)) as c:
        yield c, ctl


def test_ui_files_and_client_routes(mock):
    c, _ = mock
    for path in ("/ui/", "/ui/settings/cameras", "/ui/live/mock-phone"):
        r = c.get(path)
        assert r.status_code == 200 and "text/html" in r.headers["content-type"] and 'src="/ui/app.js"' in r.text, path
    assert "blob:" in c.get("/ui/").headers["content-security-policy"]
    assert c.get("/ui/app.js").headers["content-type"].startswith("text/javascript")
    assert c.get("/ui/icons.svg").status_code == 200
    assert c.get("/ui/../dash_mock_server.py").status_code == 404


@pytest.mark.parametrize(("sim", "state"), [("off", "stopped"), ("starting", "starting"), ("waking", "warming"), ("watching", "ready"),
                                            ("ending", "ready"), ("asleep", "stopped"), ("budget", "stopped"), ("stopping", "stopping")])
def test_lifecycle_switch(mock, sim, state):
    c, ctl = mock
    c.get(f"/ui/?sim={sim}")
    s = c.get("/api/c/status").json()
    assert s["live"]["state"] == state and s["csrf"] == "open-csrf"
    assert {"idle_sleep", "spend"} <= set(s) and "budget" in s["spend"]
    if sim == "asleep":
        assert s["live"]["stop_reason"] == "idle" and s["idle_sleep"]["minutes"] > 0
    if sim == "budget":
        assert s["spend"]["left"] == 0
    if sim in ("watching", "ending"):
        assert s["live"]["until"] > 0
    r = c.get("/live/api/state")
    if ctl.running():
        assert r.status_code == 200
    else:
        assert r.status_code == 503 and "state" in r.json()
    c.get("/ui/?sim=setup")
    assert c.get("/api/c/status").json()["account"]["verified"] is False


def test_proxy_routes(mock):
    c, ctl = mock
    ctl.sim = "watching"
    s = c.get("/live/api/state").json()
    assert {"watch", "cameras", "stt", "faces", "camera_health", "focus", "tracks"} <= set(s)
    assert c.get("/live/api/pair").status_code == 404 and c.get("/live/api/clientlog").status_code == 404
    assert c.post("/live/api/rules/tier", json={"label": "opens the door", "tier": "high_recall"}).status_code == 403      # no CSRF
    h = {"X-LV-CSRF": "open-csrf"}
    assert c.post("/live/api/rules/tier", json={"label": "opens the door", "tier": "high_recall"}, headers=h).status_code == 200
    for path in ("notify/settings", "history/sessions", "history/summary?days=7", "memory/people", "recipes", "routines", "zones",
                 "history/retention", "frame.jpg"):
        assert c.get(f"/live/api/{path}").status_code == 200, path
    n = c.get("/live/api/notify/settings").json()
    assert {"settings", "configured", "channels"} <= set(n)
    assert c.post("/live/api/notify/test", json={}, headers=h).json()["results"]
    assert c.post("/live/api/health/settings", json={"dark_ok": True}, headers=h).json()["dark_ok"] is True
    assert c.get("/live/api/state").json()["camera_health"]["dark_ok"] is True
    assert c.post("/live/api/faces/retention", json={"mode": "hours", "value": 6}, headers=h).json()["retention"] == "6h"
    assert c.post("/live/api/faces/forget_all", json={}, headers=h).status_code == 200
    assert "attachment" in c.get("/live/api/faces/export").headers["content-disposition"]
    assert c.post("/live/api/instruct/preview", json={"text": ""}, headers=h).status_code == 400      # feature detection: present (an empty text is refused)
    p = c.post("/live/api/instruct/preview", json={"text": "tell me when someone falls"}, headers=h).json()
    assert p["mode"] == "add" and p["rules"][0]["level"] == "urgent"
    assert c.post("/live/api/rules/pause", json={"label": "opens the door", "minutes": 30}, headers=h).json()["paused_until"] > 0
    assert c.post("/live/api/rules/level", json={"label": "opens the door", "level": "urgent"}, headers=h).status_code == 200
    assert c.get("/live/api/cameras").json()["cameras"][0]["slot"] == 0
    rid = c.post("/live/api/routines", json={"text": "remind me if P1 has not taken medicine by 9 PM", "tz_offset_min": 0}, headers=h).json()
    assert c.delete(f"/live/api/routines?id={rid['routine']['id']}", headers=h).status_code == 200


def test_proxy_sockets(mock):
    c, ctl = mock
    ctl.sim = "off"
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect("/live/ws/events") as ws:
        ws.receive_json()
    assert e.value.code == 4502
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect("/live/ws/nope") as ws:
        ws.receive_json()
    assert e.value.code == 4404
    ctl.sim = "watching"
    with c.websocket_connect("/live/ws/events") as ws:
        kinds = {ws.receive_json()["type"] for _ in range(6)}
    assert "state" in kinds


def test_proxy_needs_a_session():
    with TestClient(M.create_app(control=M.Control("k" * 12))) as c:
        assert c.get("/live/api/state").status_code == 401
        assert c.get("/api/c/status").status_code == 401


def test_control_routes_the_ui_uses(mock):
    c, ctl = mock
    h = {"X-LV-CSRF": "open-csrf"}
    assert c.post("/api/c/budget", json={"usd": 40}, headers=h).json()["budget"] == 40
    assert c.get("/api/c/status").json()["spend"]["budget"] == 40
    assert c.post("/api/c/idle", json={"minutes": 30}, headers=h).json() == {"minutes": 30}
    assert c.get("/api/c/status").json()["idle_sleep"] == {"minutes": 30}
    ctl.sim = "ending"
    assert c.post("/api/c/extend", json={"minutes": 30}, headers=h).status_code == 200 and ctl.sim == "watching"
    p = c.post("/api/c/pair", json={}, headers=h).json()
    assert len(p["code"]) == 8 and p["expires_in"] == 120
    other = TestClient(c.app)
    r = other.post("/api/c/pair/claim", json={"code": p["code"].lower()})
    assert r.status_code == 200 and r.json()["csrf"] and "lvs" in r.cookies
    assert other.post("/api/c/pair/claim", json={"code": p["code"]}).status_code == 400      # once
    assert c.post("/api/c/stop", json={}, headers=h).status_code == 200 and ctl.sim == "off"
    assert c.post("/api/c/start", json={"minutes": 30}, headers=h).status_code == 200 and ctl.sim is None


def test_a_selection_without_a_tap_is_kept_and_read_as_a_selection(js):
    """"track this person" / "follow me": the preview's select reading and the server's auto_select event (the composer's confirmation)."""
    assert js["previewSel"] == "select"
    newest, first = js["selected"]
    assert first == {"text": "follow me", "label": "P1", "say": "Following you as P1.", "selectionOnly": True, "waiting": False, "cam": 0,
                     "at": first["at"]}
    assert newest["label"] == "P2" and newest["say"] == "Following them as P2." and newest["selectionOnly"] is False


def test_a_which_one_question_is_kept_with_its_candidates(js):
    (ask,) = js["asked"]
    assert ask["say"].endswith("Which one?") and ask["cam"] == 1
    assert ask["candidates"] == [{"trackId": 7, "label": "P2", "pos": "on the left"}, {"trackId": 12, "label": "P3", "pos": "on the right"}]


def test_every_named_import_of_the_app_is_exported_by_its_module():
    """An ES module that imports a name its source does not export fails to link: the whole view is gone (a rewritten module dropped
    the exports four views used). Static check of every `import { a, b } from "./x.js"` under static/ui."""
    import re as _re
    files = sorted(UI.rglob("*.js"))
    exports = {}
    for f in files:
        src = f.read_text()
        names = set(_re.findall(r"export\s+(?:async\s+)?(?:function\*?|const|let|class)\s+([A-Za-z_$][\w$]*)", src))
        for block in _re.findall(r"export\s*\{([^}]*)\}", src):
            names |= {x.split(" as ")[-1].strip() for x in block.split(",") if x.strip()}
        exports[f.resolve()] = names
    missing = []
    for f in files:
        for names, spec in _re.findall(r"import\s*\{([^}]*)\}\s*from\s*[\"']([^\"']+)[\"']", f.read_text()):
            if not spec.startswith("."):
                continue
            target = (f.parent / spec).resolve()
            for n in (x.split(" as ")[0].strip() for x in names.split(",") if x.strip()):
                if target in exports and n not in exports[target]:
                    missing.append(f"{f.relative_to(UI)}: {n} from {spec}")
    assert not missing, missing
