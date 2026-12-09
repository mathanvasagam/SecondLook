"""One app (3 Dec 2026): no classic dashboard; Home is the live dashboard while watching; tap or drag on the picture to follow; every
followed person's outline; the Insights of Activity."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "secondlook" / "control" / "static" / "ui"
NODE = shutil.which("node")


def src(rel: str) -> str:
    return (UI / rel).read_text()


def every_js() -> str:
    return "\n".join(p.read_text() for p in UI.rglob("*.js"))


def test_no_way_back_to_the_classic_dashboard():
    js = every_js()
    assert "handoff?to=dash" not in js and "Classic dashboard" not in js and "classic dashboard" not in js


def test_the_frame_size_is_read_before_the_bitmap_is_released():
    # close() zeroes an ImageBitmap's width: read after it, every tap was ignored as "no picture yet"
    p = src("components/livepanel.js")
    on_frame = p[p.index("onFrame:"):p.index("onTracks:")]
    assert on_frame.index("frameW = bm.width") < on_frame.index("bm.close()")


def test_tap_and_drag_both_follow():
    p = src("components/livepanel.js")
    for ev in ("pointerdown", "pointermove", "pointerup", "pointercancel"):
        assert f'addEventListener("{ev}"' in p, ev
    assert "select({ box, ...size })" in p and "select({ x: d.x, y: d.y, ...size })" in p
    assert "touch-action: none" in src("views.css")      # a drag on a phone draws the box, it does not scroll the page


def test_the_layers_cover_only_the_drawn_picture_and_tags_name_people():
    p = src("components/livepanel.js")
    assert "fitLayers()" in p and "containRect(canvas.clientWidth, canvas.clientHeight, frameW, frameH)" in p
    assert "span.live-tag" in p and "style:" not in p.split("span.live-tag")[1].split("\n")[0]      # CSP: no inline style attribute


def test_every_followed_person_is_highlighted_and_outlined():
    p = src("components/livepanel.js")
    assert "t.masks.filter" in p and "p.selected" in p and "followedLabels()" in p


def test_the_live_picture_stays_on_screen_on_every_page():
    html = src("index.html")
    assert '<aside id="live-dock"' in html and html.index("live-dock") < html.index('id="main"')
    app = src("app.js")
    assert 'import("./components/dock.js")' in app and "m.liveDock($(\"#live-dock\")" in app      # loaded after the first screen
    assert "dock.stop()" in app      # signed out: its sockets and camera end
    dock = src("components/dock.js")
    assert "livePanel(ctx" in dock and "askSection(ctx)" in dock
    css = src("views.css")
    assert ".dock { position: sticky;" in css


def test_this_device_streams_from_inside_the_app():
    dock = src("components/dock.js")
    assert 'import("../capture.js")' in dock and 'wsUrl("cam")' in dock and "createCamera(" in dock
    assert (UI / "capture.js").read_text() == (UI.parents[2] / "watch" / "static" / "capture.js").read_text()      # one sender
    app = src("app.js")
    assert "dock.useThisCamera()" in app and "handoff?to=cam" not in app
    assert "useThisCamera()" in src("views/onboarding.js")


def test_activity_has_insights():
    act = src("views/activity.js")
    assert '["insights", "Insights"]' in act and "history/summary?days=${days}" in act and '"history/sessions"' in act


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_contain_rect_and_time_buckets(tmp_path):
    script = tmp_path / "t.mjs"
    script.write_text(f"""
import {{ containRect }} from {json.dumps((UI / "components" / "livepanel.js").as_uri())};
import {{ buckets, bucketOf }} from {json.dumps((UI / "components" / "charts.js").as_uri())};
const now = new Date(2026, 11, 3, 14, 30).getTime();
console.log(JSON.stringify({{
  wide: containRect(1000, 400, 1600, 900), tall: containRect(400, 800, 1600, 900), none: containRect(300, 200, 0, 0),
  hours: buckets(now, 1, false).length, days: buckets(now, 7, true).length,
  last: buckets(now, 1, false).at(-1) === bucketOf(now, false), day0: new Date(buckets(now, 7, true)[0]).getHours(),
}}));
""")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60, check=False)
    if r.returncode != 0 and "document is not defined" in r.stderr:
        pytest.skip("module touches the DOM at import")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    w = o["wide"]
    assert round(w["h"]) == 400 and round(w["w"]) == 711 and round(w["x"]) == 144 and w["y"] == 0
    t = o["tall"]
    assert t["w"] == 400 and round(t["h"]) == 225 and t["x"] == 0
    assert o["none"] == {"x": 0, "y": 0, "w": 300, "h": 200}
    assert o["hours"] == 24 and o["days"] == 7 and o["last"] and o["day0"] == 0


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_day_buckets_stay_on_local_midnight_across_daylight_saving(tmp_path):
    import os
    script = tmp_path / "d.mjs"
    script.write_text(f"""
import {{ buckets, bucketOf }} from {json.dumps((UI / "components" / "charts.js").as_uri())};
const now = new Date(2026, 10, 10, 15, 0).getTime();      // 10 Nov 2026: 30 days back crosses 1 Nov (New York)
const b = buckets(now, 30, true);
console.log(JSON.stringify({{ n: b.length, midnight: b.every((x) => new Date(x).getHours() === 0 && x === bucketOf(x, true)) }}));
""")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60, check=False,
                       env={**os.environ, "TZ": "America/New_York"})
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"n": 30, "midnight": True}


def test_history_can_be_asked_in_words():
    # the classic dashboard's "ask the history" box: on Alerts, always a question (memory/ask), never a new rule
    act = src("views/activity.js")
    assert "historyAsk(ctx)" in act and '"memory/ask"' in act and "openComposer" not in act.split("export function historyAsk")[1].split("export function mount")[0]
    assert "openAlert(ctx, aid)" in act      # every moment the answer is based on opens its clip


def test_stop_stays_when_the_service_cannot_be_reached_while_watching():
    app = src("app.js")
    assert 'b.state === "unreachable" && ["starting", "warming", "ready"].includes(st.status.live?.state)' in app and "|| lostButRunning" in app
