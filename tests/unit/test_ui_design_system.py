"""U2 (docs/UI_REDESIGN.md sections 5 and 7): the design system under src/secondlook/control/static/ui - token contrast in every theme,
the build constraints (no innerHTML, eval, inline code or third-party URLs), the icon sprite, the script budget, and the pure helpers of
ui/lib/format.js run in node."""
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "secondlook" / "control" / "static" / "ui"
TOKENS = (UI / "tokens.css").read_text()

ROLES = ("bg", "surface", "surface-2", "surface-3", "outline", "outline-strong", "text", "text-muted", "primary", "on-primary",
         "primary-soft", "focus")
STATUS = ("urgent", "notice", "ok", "info", "offline")
SURFACES = ("bg", "surface", "surface-2", "surface-3")
SPEC_ICONS = ("home", "activity", "rules", "settings", "camera", "alert-triangle", "bell", "dot", "question", "check", "x", "mic", "send",
              "play", "pause", "chevron", "more", "person", "zone", "lock", "eye-off", "clock", "wifi-off", "refresh", "phone", "plus",
              "trash", "undo", "sun", "moon", "info")


# ---- tokens
def blocks(css: str) -> dict[str, dict[str, str]]:
    """Selector -> {name: value} of every innermost rule (media wrappers are kept in the key)."""
    out: dict[str, dict[str, str]] = {}
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        sel = " ".join(m.group(1).split())
        media = css[:m.start()].rfind("@media")
        if media != -1 and css.count("{", media, m.start()) > css.count("}", media, m.start()):
            sel = " ".join(css[media:css.index("{", media)].split()) + " " + sel
        out[sel] = dict(re.findall(r"--([\w-]+)\s*:\s*([^;]+);", m.group(2)))
    return out


B = blocks(TOKENS)
THEMES = {
    "dark": B[":root"],
    "light": {**B[":root"], **B[':root[data-theme="light"]']},
    "contrast": {**B[":root"], **B[':root[data-theme="contrast"]']},
}


def lum(hex_: str) -> float:
    h = hex_.strip().lstrip("#")
    assert re.fullmatch(r"[0-9a-fA-F]{6}", h), f"colour roles must be opaque #rrggbb: {hex_}"
    def ch(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def ratio(a: str, b: str) -> float:
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def pairs() -> list[tuple[str, str, float]]:
    """(foreground, background, minimum): text 4.5:1; UI parts (outline-strong, focus) 3:1."""
    softs = ("primary-soft",) + tuple(f"{s}-soft" for s in STATUS)
    out = [(fg, bg, 4.5) for fg in ("text", "text-muted") for bg in SURFACES + softs]
    out += [("primary", bg, 4.5) for bg in SURFACES + tuple(f"{s}-soft" for s in STATUS)]       # links, quiet buttons
    out += [("on-primary", "primary", 4.5)]
    for s in STATUS:
        out += [(f"on-{s}", s, 4.5), (s, f"{s}-soft", 4.5)]                                     # solid chips, chips on soft
        out += [(s, bg, 4.5) for bg in SURFACES]                                                 # status words and icons
    out += [("outline-strong", bg, 3.0) for bg in SURFACES]
    out += [("focus", bg, 3.0) for bg in SURFACES + softs]
    return out


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_every_role_is_defined(theme):
    t = THEMES[theme]
    missing = [r for r in ROLES if r not in t] + [n for s in STATUS for n in (s, f"{s}-soft", f"on-{s}") if n not in t]
    assert missing == []


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_contrast_of_every_pair(theme):
    t = THEMES[theme]
    low = [(fg, bg, round(ratio(t[fg], t[bg]), 2)) for fg, bg, need in pairs() if ratio(t[fg], t[bg]) < need]
    assert low == [], low


def test_system_preference_blocks_copy_the_explicit_themes():
    light = next(v for k, v in B.items() if "prefers-color-scheme: light" in k)
    contrast = next(v for k, v in B.items() if "prefers-contrast: more" in k)
    assert light == B[':root[data-theme="light"]']
    assert contrast == B[':root[data-theme="contrast"]']
    assert re.search(r"@media \(prefers-color-scheme: light\).*@media \(prefers-contrast: more\)", TOKENS, re.DOTALL)      # contrast wins


def test_scales_and_options():
    t = THEMES["dark"]
    rem = [float(t[f"fs-{i}"].replace("rem", "")) * 16 for i in range(1, 6)]
    assert rem == [12, 14, 16, 20, 28]
    assert [t[f"sp-{i}"] for i in range(1, 8)] == ["4px", "8px", "12px", "16px", "24px", "32px", "48px"]
    assert (t["r-1"], t["r-2"], t["r-pill"], t["touch"]) == ("6px", "12px", "999px", "44px")
    assert (t["dur-1"], t["dur-2"]) == ("120ms", "200ms")
    assert re.search(r':root\[data-text="large"\]\s*\{\s*font-size:\s*112\.5%', TOKENS)          # 18 px body
    assert re.search(r"prefers-reduced-motion: reduce\)\s*\{\s*:root\s*\{\s*--dur-1: 0ms; --dur-2: 0ms;", TOKENS)


# ---- build constraints
FILES = sorted(p for p in UI.rglob("*") if p.is_file())
JS = [p for p in FILES if p.suffix == ".js"]


def test_no_unsafe_dom_or_inline_code():
    assert JS, "no scripts found"
    for p in FILES:
        src = p.read_text()
        rel = p.relative_to(UI)
        assert not re.search(r"https?://(?!www\.w3\.org/)", src), f"{rel}: third-party URL"
        if p.suffix == ".js":
            for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "setAttribute(\"style\""):
                assert bad not in src, f"{rel}: {bad}"
            assert not re.search(r"setAttribute\(\s*[\"']on", src), rel
        if p.suffix in (".html", ".svg"):
            assert not re.search(r"<script(?![^>]*\btype=\"module\"[^>]*\bsrc=)", src), f"{rel}: inline script"
            assert not re.search(r"\son[a-z]+\s*=", src), f"{rel}: inline handler"
            assert not re.search(r"\sstyle\s*=", src) and "<style" not in src, f"{rel}: inline style"


def test_gallery_loads_modules_only():
    html = (UI / "gallery.html").read_text()
    assert re.findall(r"<script[^>]*>", html) == ['<script type="module" src="gallery.js">']


def static_graph(entry: pathlib.Path) -> set[pathlib.Path]:
    """`entry` and every module it imports statically (`import ... from "./x.js"`), transitively; dynamic import() is not followed."""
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


def test_gallery_script_budget():
    total = sum(p.stat().st_size for p in static_graph(UI / "gallery.js"))
    assert total < 150 * 1024, total


# ---- icons
SPRITE = set(re.findall(r'<symbol id="([\w-]+)"', (UI / "icons.svg").read_text()))


def used_icons() -> set[str]:
    names: set[str] = set()
    for p in JS:
        src = p.read_text()
        for g in re.findall(r"\bicon\(([^()]*)\)", src):
            names |= set(re.findall(r'(?<!=== )"([\w-]+)"', g))
        for g in re.findall(r"\b(?:iconName|icon|actionIcon)\s*[:=]\s*([^,}\n]*)", src):
            names |= set(re.findall(r'(?<!=== )"([\w-]+)"', g))
        for g in re.findall(r"BADGE_ICON = \{([^}]*)\}", src):
            names |= set(re.findall(r':\s*"([\w-]+)"', g))
        names |= set(re.findall(r'\bmk\("\w+", "[^"]+", "([\w-]+)"', src))
        for pair in re.findall(r'\? "#([\w-]+)" : "#([\w-]+)"', src):      # the clip player's play / pause swap
            names |= set(pair)
        for g in re.findall(r"iconNames = \[([^\]]*)\]", src):
            names |= set(re.findall(r'"([\w-]+)"', g))
    return names


def test_every_icon_used_exists_and_spec_icons_are_drawn():
    used = used_icons()
    assert len(used) >= 30
    assert used - SPRITE == set()
    assert set(SPEC_ICONS) - SPRITE == set()
    svg = (UI / "icons.svg").read_text()
    assert "<image" not in svg and "href=" not in svg      # drawn here, nothing referenced


# ---- format.js in node
NODE = shutil.which("node")
FORMAT = (UI / "lib" / "format.js").as_uri()
SCRIPT = """
import * as F from %s;
const now = Date.UTC(2026, 11, 2, 12, 0, 0) / 1000;
const st = (live, extra = {}) => ({account: {verified: true}, setup: {state: "done"}, live, ...extra});
const L = (s, o = {}) => { const b = F.lifecycle(s, {now, ...o}); return [b.state, b.tone, b.text, b.action && b.action.label, b.progress && b.progress.step]; };
const out = {
  clock: F.clock(now - 3600 * 2 - 60 * 46),
  rel: [F.relTime(now - 20, now), F.relTime(now - 240, now), F.relTime(now - 3 * 3600, now), F.relTime(now - 8 * 3600, now),
        F.relTime(now - 86400, now), F.relTime(now - 4 * 86400, now), F.relTime(now + 50, now)],
  day: [F.dayLabel(now - 60, now), F.dayLabel(now - 86400, now), F.dayLabel(now - 3 * 86400, now)],
  dur: [F.duration(45), F.duration(60), F.duration(90), F.duration(-3)],
  money: [F.money(14), F.money(2.5), F.money(0)],
  badge: [F.pictureBadge({ageS: 1.2}), F.pictureBadge({ageS: 12.4}), F.pictureBadge({ageS: 150}), F.pictureBadge({ageS: 7300}),
          F.pictureBadge({offlineSince: now - 3600}), F.pictureBadge({}), F.pictureBadge({ageS: 2.99}), F.pictureBadge({ageS: 3})],
  cert: [F.certainty({p_x: 0.95, gate: {min_p: 0.6, path: "min_p"}}, "a fall"),
         F.certainty({p_x: 0.92, gate: {min_p: 0.95, path: "min_p"}}, "a fall"),
         F.certainty({p_x: 0.96, gate: {min_p: 0.95, path: "min_p"}}, "a fall"),
         F.certainty({p_x: 0.7, gate: {min_p: 0.6, path: "min_p"}}, "a fall"),
         F.certainty({p_x: 0.97, gate: {min_p: 0.6, path: "joint"}}, "a fall"),
         F.certainty(null, "a fall"), F.certainty({p: 0.9, gate: {min_p: 0.5}}),
         F.certainty({certainty: "probably", p_x: 0.1, gate: {min_p: 0.6}}, "smoke")],
  level: [F.levelFromRule({sentence: "Tell me when Dad falls"}), F.levelFromRule({question: "is there smoke or fire?"}),
          F.levelFromRule({sentence: "Tell me when someone is at the door"}), F.levelFromRule({sentence: "Dad falls", level: "notice"}),
          F.levelFromRule({label: "person lying on the floor"}), F.levelFromRule({level: "URGENT"}), F.levelFromRule(null)],
  consequence: F.levelConsequence("urgent"),
  life: {
    off: L(st({state: "stopped"}, {spend: {left: 14}}), {hoursLeft: 9.4}),
    offNoSpend: L(st({state: "stopped"})),
    starting: L(st({state: "starting"})),
    warming: L(st({state: "warming"})),
    waking: L(st({state: "warming", woke: true})),
    watching: L(st({state: "ready", until: now + 3 * 3600}), {cameras: 2}),
    alerts: L(st({state: "ready", until: now + 3 * 3600}), {cameras: 1, unresolved: 1}),
    ending: L(st({state: "ready", until: now + 12 * 60})),
    asleep: L(st({state: "stopped", stop_reason: "idle"}, {idle_sleep: {minutes: 30}})),
    budget: L(st({state: "stopped"}, {spend: {left: 0}})),
    budgetReason: L(st({state: "stopped", stop_reason: "budget"})),
    setup: L({account: {verified: true}, setup: {state: "none"}, live: {state: "stopped"}}),
    noAccount: L({account: {verified: false}, setup: {state: "done"}, live: {state: "stopped"}}),
    stopping: L(st({state: "stopping"})),
    unreachable: L(null),
    unreachableFlag: L(st({state: "ready"}), {reachable: false}),
  },
  count: [F.countLine([now - 600, now - 7200]), F.countLine([now]), F.countLine([])],
};
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def fmt():
    if NODE is None:
        pytest.skip("node is not installed")
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT % json.dumps(FORMAT)], check=False, capture_output=True, text=True,
                       env={**os.environ, "TZ": "UTC"}, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_format_times(fmt):
    assert fmt["clock"] == "09:14"
    assert fmt["rel"] == ["just now", "4 min ago", "3 h ago", "today 04:00", "yesterday 12:00", "28 Nov 12:00", "just now"]
    assert fmt["day"] == ["Today", "Yesterday", "Sun 29 Nov"]
    assert fmt["dur"] == ["45 min", "1 h", "1 h 30 min", "0 min"]
    assert fmt["money"] == ["$14", "$2.50", "$0"]
    assert fmt["count"] == ["2 times: 10:00, 11:50", "Once: 12:00", "Not seen"]


def test_picture_badge(fmt):
    kinds = [(b["kind"], b["text"], b["dim"], b["retry"]) for b in fmt["badge"]]
    assert kinds == [
        ("live", "Live", False, False), ("delayed", "Delayed 12 s", False, False), ("stale", "Last image 2 min ago", True, False),
        ("stale", "Last image 2 h ago", True, False), ("offline", "Offline since 11:00", True, True), ("none", "No picture yet", True, False),
        ("live", "Live", False, False), ("delayed", "Delayed 3 s", False, False)]


def test_certainty_words_follow_the_gate(fmt):
    assert [(c["key"], c["text"]) for c in fmt["cert"]] == [
        ("looks", "Looks like a fall"), ("possibly", "Possibly a fall - please check"), ("looks", "Looks like a fall"), ("probably", "Probably a fall"),
        ("possibly", "Possibly a fall - please check"), ("possibly", "Possibly a fall - please check"), ("looks", "Looks like"),
        ("probably", "Probably smoke")]
    assert not any(re.search(r"\d", c["text"]) for c in fmt["cert"])      # never a bare number


def test_level_from_rule(fmt):
    assert fmt["level"] == ["urgent", "urgent", "notice", "notice", "urgent", "urgent", "notice"]
    assert "at once" in fmt["consequence"] and "quiet hours" in fmt["consequence"]


def test_lifecycle_banner_copy(fmt):
    life = fmt["life"]
    assert life["off"] == ["off", "offline", "Not watching. $14 left (about 9 h)", "Start watching", None]
    assert life["offNoSpend"][2] == "Not watching."
    assert life["starting"] == ["starting", "info", "Starting, about 2 min. Alerts begin when this finishes.", None, 1]
    assert life["warming"][0] == "starting" and life["warming"][4] == 2
    assert life["waking"][0] == "waking" and life["waking"][3] is None
    assert life["watching"] == ["watching", "ok", "All quiet. Watching 2 cameras until 15:00", "Add time", None]
    assert life["alerts"][1] == "urgent" and life["alerts"][2].startswith("1 new alert.")
    assert life["ending"] == ["ending", "notice", "Watching stops in 12 min", "Add 30 min", None]
    assert life["asleep"] == ["asleep", "notice", "Asleep: no one seen for 30 min. Events are missed while it wakes.", "Wake now", None]
    assert life["budget"] == ["budget", "urgent", "Stopped: budget used up", "Change budget", None] == life["budgetReason"]
    assert life["setup"] == ["setup", "info", "Finish setup to start", "Continue setup", None] == life["noAccount"]
    assert life["stopping"][0] == "stopping"
    assert life["unreachable"][0] == "unreachable" == life["unreachableFlag"][0]
    assert life["unreachable"][2].startswith("Can't reach the service")
    assert not any(re.search(r"\bGPU\b", v[2]) for v in life.values())      # "GPU" only under Advanced


def node_check_module(path):
    """`node --check` of an ES module on any node version: a copy named .mjs is parsed as a module (older node reads .js as
    CommonJS unless a package.json says otherwise)."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        dst = pathlib.Path(d) / (pathlib.Path(path).stem + ".mjs")
        shutil.copyfile(path, dst)
        return subprocess.run([NODE, "--check", str(dst)], check=False, capture_output=True, text=True, timeout=60)


def test_every_module_parses():
    if NODE is None:
        pytest.skip("node is not installed")
    for p in JS:
        r = node_check_module(p)
        assert r.returncode == 0, f"{p.name}: {r.stderr}"
