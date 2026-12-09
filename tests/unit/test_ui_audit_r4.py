"""Audit R4 of the new UI (src/secondlook/control/static/ui, docs/UI_REDESIGN.md section 14): the pure helpers in node, the page
wiring as source checks, the phone camera page's camera slot, the classic dashboard's consent date."""
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest

from secondlook.watch import live_server as L

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "secondlook" / "control" / "static" / "ui"
STATIC = ROOT / "src" / "secondlook" / "watch" / "static"
NODE = shutil.which("node")


def src(rel: str) -> str:
    return (UI / rel).read_text()


SCRIPT = """
import * as M from __MODEL__;
import * as F from __FORMAT__;
const now = Date.UTC(2026, 11, 2, 12, 0, 0) / 1000;
const intl = (z) => ({ DateTimeFormat: () => ({ resolvedOptions: () => ({ timeZone: z }) }) });
const ready = {live: {state: "ready", until: now + 3600}};
const out = {
  zone: [M.browserZone(intl("Europe/Berlin")), M.browserZone(intl("")), M.browserZone(intl(undefined)), M.browserZone(null),
    M.browserZone({ DateTimeFormat: () => { throw new Error("x"); } })],
  failure: [[503, {state: "stopped"}], [503, {state: "ready", detail: "the live service was not reached"}], [503, {detail: "notify is off"}],
    [503, null], [502, {}], [504, {state: "ready", detail: "t"}], [404, {}], [200, {}]].map(([s, b]) => M.liveFailure(s, b)),
  life: [
    F.lifecycle({...ready, setup: {state: "running"}}, {now}).state,
    F.lifecycle({live: {state: "stopped"}, setup: {state: "failed"}}, {now}).state,
    F.lifecycle({live: {state: "starting", woke: true}}, {now}).state,
    F.lifecycle({live: {state: "stopped", stop_reason: "budget"}, spend: {left: 3}}, {now}).state,
    F.lifecycle({live: {state: "stopped", error: "The live system did not answer in time: not ready in time (15 minutes)."}}, {now}),
    F.lifecycle({live: {state: "stopped"}}, {now}).state,
  ],
  slots: M.slotList({cameras: [{slot: 0, connected: false, offline_since: now - 600, paused_until: null},
    {slot: 1, connected: true, paused: true, paused_until: now + 3600}]}).map((c) => [c.offlineSince, c.pausedUntil, c.paused]),
  mutes: M.liveMutes({"falls|": 2000, "drinks|P1": 500, "bad": "x", "n": NaN}, 1000),
  muteKey: [M.muteKey({rule: "falls"}), M.muteKey({rule: "drinks", person: "P1"})],
  urgent: M.urgentRules([{label: "opens the door", level: "urgent"}, {label: "someone falls", level: "notice"}, {label: "smoke"}],
    {}).map((w) => w.label),
  pair: [M.pairUntil({expires: now + 120}, now * 1000), M.pairUntil({expires_in: 60}, now * 1000), M.pairUntil({}, now * 1000),
    M.pairUntil({expires: now + 99999}, now * 1000), M.pairUntil({expires: now - 5}, now * 1000)],
  signin: [M.signinError(401, "code"), M.signinError(401, "key"), M.signinError(404, "code"), M.signinError(429, "key")],
  idle: [M.idleOptions(120), M.idleOptions(240), M.idleOptions(45), M.idleOptions(0)].map((o) => o.map(([v]) => v)),
  idleLabel: M.idleOptions(120).find(([v]) => v === 120)[1],
};
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def js():
    if NODE is None:
        pytest.skip("node is not installed")
    code = SCRIPT.replace("__MODEL__", json.dumps((UI / "lib" / "model.js").as_uri())).replace(
        "__FORMAT__", json.dumps((UI / "lib" / "format.js").as_uri()))
    r = subprocess.run([NODE, "--input-type=module", "-e", code], check=False, capture_output=True, text=True,
                       env={**os.environ, "TZ": "UTC"}, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ---- 1: the asker's zone is an IANA name, never the numeric offset
def test_the_zone_header_is_the_iana_name(js):
    assert js["zone"] == ["Europe/Berlin", "", "", "", ""]
    api = src("api.js")
    assert "getTimezoneOffset" not in api and "browserZone()" in api and 'headers["X-LV-TZ"] = zone' in api


def test_the_live_server_ignores_a_numeric_zone():
    for bad in ("-330", "330", "+05:30", "", "../etc", "-330/x"):
        assert not L._TZ_NAME.match(bad), bad
    for good in ("Asia/Kolkata", "UTC", "Etc/GMT+5", "America/Argentina/Buenos_Aires", "Europe/Berlin"):
        assert L._TZ_NAME.match(good), good


# ---- 2: a feature switched off is not "service down"
def test_a_detail_only_503_is_a_feature_off(js):
    assert js["failure"] == ["notrunning", "network", "off", "off", "network", "network", None, None]
    api = src("api.js")
    assert 'kind === "off"' in api and "hooks.liveUp();\n      throw new ApiError(503" in api
    assert "is off on this service" in api and 'e.kind === "notrunning"' in api
    app = src("app.js")
    assert 'if (m.type === "state") { api.liveUp();' in app      # every events state message clears a stale "can't reach"
    assert "e.status !== 503 || e.off" in app      # notify off: the settings say off, not stuck loading


# ---- 3: every call of a camera slot carries ?cam=<slot>
def test_the_views_send_the_camera_slot():
    live = src("components/livepanel.js")      # the live picture of Home and the Live view
    for call in ("focus/select?${camQs(camN)}", "focus/remove?${camQs(camN)}", "zones?${camQs(camN)}"):
        assert call in live, call
    assert 'api.live("focus/select"' not in live and 'api.live("zones")' not in live
    rules = src("views/rules.js")
    assert "recipes/apply?${camQs(cam)}" in rules and "memory/answer?${camQs(cam())}" in rules
    settings = src("views/settings.js")
    for call in ("zones?${camQs(n)}", "frame.jpg?${camQs(n)}", "health/settings?${camQs(n)}"):
        assert settings.count(call) >= 1, call
    assert 'api.live("zones"' not in settings and 'api.live("frame.jpg"' not in settings


def test_the_phone_camera_page_uses_its_own_slot():
    cam = (STATIC / "cam.html").read_text()
    assert 'm.type === "active") { camSlot = Number.isInteger(m.slot) && m.slot > 0 ? m.slot : 0;' in cam
    for path in ("/api/focus/select", "/api/rules/remove", "/api/instruct"):
        assert f'fetch(camApi("{path}")' in cam and f'fetch("{path}"' not in cam, path
    fn = re.search(r"let camSlot = 0;\nfunction camApi\(path\) \{.*?\n", cam).group(0)
    if NODE is not None:
        r = subprocess.run([NODE, "-e", fn + 'const a = camApi("/api/instruct"); camSlot = 2;'
                            'console.log(JSON.stringify([a, camApi("/api/instruct"), camApi("/api/x?y=1")]));'],
                           capture_output=True, text=True, check=True)
        assert json.loads(r.stdout) == ["/api/instruct", "/api/instruct?cam=2", "/api/x?y=1&cam=2"]


# ---- 5: lifecycle
def test_lifecycle_running_first_error_woke_budget(js):
    watching, setup, waking, budget, err, off = js["life"]
    assert watching == "watching" and setup == "setup" and waking == "waking" and budget == "budget" and off == "off"
    assert err["state"] == "error" and err["tone"] == "urgent" and err["action"]["id"] == "start"
    assert err["text"] == "Watching stopped because of a problem: The live system did not answer in time: not ready in time (15 minutes)."


# ---- 6-8: layout and live regions
def test_focus_clears_the_measured_app_bar_and_the_banner_is_not_sticky_when_short():
    assert "var(--appbar-h" in src("base.css")
    assert 'setProperty("--appbar-h"' in src("app.js") and "ResizeObserver" in src("app.js")
    assert "@media (max-width: 719px), (max-height: 560px)" in src("views.css")


def test_the_live_view_waits_for_ready_and_mounts_then():
    # the live picture is the dock's (on every page): it shows once the service is ready and says so before
    dock = src("components/dock.js")
    assert "const ready = () => store.get().status?.live?.state === \"ready\"" in dock and '["status", "slots", "state", "camNames"]' in dock
    assert "Start watching to see your cameras live here." in dock


def test_one_persistent_live_region_for_the_banner_and_polite_toasts():
    index = src("index.html")
    assert '<p id="banner-status" class="visually-hidden" role="status"></p>' in index
    assert 'id="toasts" role="region" aria-label="Notifications" aria-live="polite"' in index
    status = src("components/status.js")
    assert 'h("p.banner__text", { text: b.text })' in status and 'h("div.offline-banner", {},' in status
    fb = src("components/feedback.js")
    assert 'h(`div.toast.toast--${tone}`, {},' in fb and 'live: "polite"' in fb
    app = src("app.js")
    assert "if (said !== lastSaid) { lastSaid = said; bannerStatus.textContent = said; }" in app


# ---- 9: offline since, pause watching, mutes kept, Urgent by the service's level
def test_slots_carry_offline_and_paused_until(js):
    now = 1796212800
    assert js["slots"] == [[now - 600, None, False], [None, now + 3600, True]]
    home = src("views/home.js")
    assert "offlineSince: live ? c.offlineSince ?? null : null" in home and "onRetry:" in home
    assert "offlineSince: off != null" in src("components/livepanel.js")


def test_pause_watching_one_hour_in_settings():
    settings = src("views/settings.js")
    assert '"Pause watching 1 h"' in settings and "ctx.actions.pauseCamera(c.slot, 60)" in settings
    assert 'api.live("cameras/pause", { body: { cam: slot, minutes } })' in src("app.js")


def test_mutes_are_kept_on_this_device(js):
    assert js["mutes"] == {"falls|": 2000} and js["muteKey"] == ["falls|", "drinks|P1"]
    assert 'prefs.set("mutes", mutes)' in src("app.js")
    assert 'mutes: liveMutes(prefs.get("mutes", {}), Date.now())' in src("store.js")


def test_idle_sleep_warning_uses_the_service_level(js):
    assert js["urgent"] == ["opens the door", "smoke"]      # the service's level wins over the wording; no level: the wording
    settings = src("views/settings.js")
    assert "urgentOf(store.get().state?.watch, store.get().levels)" in settings and "/fall|fire|smoke|floor/i" not in settings


# ---- 10-11: sign-in words, pairing expiry, idle choices
def test_a_bad_code_is_not_a_bad_key_and_the_code_expiry_is_read(js):
    code_text = "That code is not right or has expired. Show a new code on the other device."
    assert js["signin"] == [code_text, "That key is not right. Check it and try again.", code_text, ""]
    now_ms = 1796212800 * 1000
    assert js["pair"] == [now_ms + 120000, now_ms + 60000, now_ms + 120000, now_ms + 600000, now_ms + 120000]
    ob = src("views/onboarding.js")
    assert 'fail(e, "code")' in ob and 'fail(e, "key")' in ob and "pairUntil(j, Date.now())" in ob and "expires_in" not in ob


def test_idle_picker_shows_the_value_set(js):
    assert js["idle"][0] == [0, 15, 30, 60, 120, 240] and js["idle"][1] == [0, 15, 30, 60, 120, 240]
    assert js["idle"][2] == [0, 15, 30, 60, 120, 240, 45] and js["idleLabel"] == "2 hours"
    assert "value: idle, options: idleOptions(idle)" in src("views/settings.js")


# ---- 12-13: leaks and stale state
def test_no_leaks_after_unmount_or_sign_out():
    settings = src("views/settings.js")
    assert "URL.revokeObjectURL(zoneUrl)" in settings and "box.cleanup = () => { unsub(); dropPic(); };" in settings
    home = src("views/home.js")
    assert "if (gone) return;" in home and "gone = true;" in home
    router = src("router.js")
    assert "stop: () => {" in router and "resume: () =>" in router and "if (stopped) return;" in router
    app = src("app.js")
    m = re.search(r"async function showSignin\(\) \{(.*?)\n\}", app, re.DOTALL).group(1)
    assert "router.stop()" in m and "status: null" in m and "clearInterval(statePoll)" in m
    assert "router.resume()" in app


def test_faces_and_camera_health_stay_current():
    app = src("app.js")
    assert "actions.loadState(); }, 30000)" in app
    assert 'm.type === "tracks"' not in app      # the events socket sends no tracks (the video socket does)


# ---- 14: the classic dashboard's consent date is the local day
def test_classic_dashboard_consent_date_is_local():
    dash = (STATIC / "dash.js").read_text()
    assert "date: localDay(new Date())" in dash and "toISOString().slice(0, 10)" not in dash
    fn = re.search(r"  const localDay = \(d\) => .*?;\n", dash).group(0)
    if NODE is not None:
        r = subprocess.run([NODE, "-e", fn + "console.log(JSON.stringify(localDay(new Date(2026, 11, 2, 23, 30))));"],
                           capture_output=True, text=True, check=True, env={**os.environ, "TZ": "America/New_York"})
        assert json.loads(r.stdout) == "2026-12-02"      # toISOString would say 2026-12-03 (04:30 UTC)
