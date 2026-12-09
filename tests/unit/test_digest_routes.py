"""GET /api/memory/digest (web.add_digest_routes) and the history retention override (history.set_keep_days, POST
/api/history/retention)."""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from secondlook.watch import digest as D
from secondlook.watch import history as H
from secondlook.watch import web

HOUR = D.HOUR_MS
NOW = int(time.time() * 1000)
T0 = D.hour_floor(NOW) - 6 * HOUR      # six closed hours before the current one


class FakeMemory:
    """`query(mode="overlap", lo, hi, limit, cursor)` over fixed rows, paged like memory.MemoryStore."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def query(self, *, mode, lo, hi, limit, cursor=None, **_):
        assert mode == "overlap"
        self.calls.append((lo, hi, cursor))
        got = [r for r in self.rows if r["start_ms"] < hi and r["end_ms"] > lo]
        off = int(cursor or 0)
        page = got[off: off + 2]      # pages of 2: the route must follow `next`
        return {"rows": page, "next": str(off + 2) if off + 2 < len(got) else None}


def row(person, verb, s, e):
    return {"person": person, "verb": verb, "object": None, "text": "", "start_ms": s, "end_ms": e, "source": "caption"}


ALERTS = [{"id": "s-a1", "wall": (T0 + 10 * 60_000) / 1000, "rule": "someone falls", "person": None, "p": 0.9},
          {"id": "s-a2", "wall": (T0 + 2 * HOUR) / 1000, "rule": "someone falls", "person": "P1", "p": 0.8}]
ROWS = [row("P1", "drink", T0, T0 + 30 * 60_000), row("P1", "read", T0 + HOUR, T0 + HOUR + 20 * 60_000),
        row("P2", "walk", T0 + 2 * HOUR, T0 + 2 * HOUR + 5 * 60_000)]


def fake_history(memory=True):
    calls = []

    def alerts_between(lo, hi):
        calls.append((lo, hi))
        return [a for a in ALERTS if lo <= a["wall"] * 1000 < hi]
    return SimpleNamespace(alerts_between=alerts_between, memory=FakeMemory(ROWS) if memory else None, calls=calls)


def client(history, ask=None):
    loop = SimpleNamespace(be=SimpleNamespace(ask=ask) if ask is not None else None)
    return TestClient(web.create_app(loop, None, None, history=history))


def test_digest_route_reads_alerts_and_pages_memory():
    h = fake_history()
    c = client(h)
    d = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + 4 * HOUR}).json()
    assert d["from_ms"] == T0 and d["to_ms"] == T0 + 4 * HOUR and not d["capped"] and d["memory"] is True
    assert len(d["hours"]) == 4 and d["totals"] == {"alerts": 2, "people": ["P1", "P2"]}
    assert d["bullets"][0]["alert_id"] == "s-a1" and d["bullets"][0]["text"].startswith("2 alert(s): someone falls x2")
    assert d["summary"] is None
    assert h.calls == [(T0 + k * HOUR, T0 + (k + 1) * HOUR) for k in range(4)]      # R5 M7: one time-bounded read per hour
    assert len(h.memory.calls) == 4 and all(c[2] is None for c in h.memory.calls)      # one page each (at most 2 rows an hour)


def test_a_crowded_hour_does_not_hide_later_hours_and_is_not_cached(monkeypatch):
    """R5 M7: the page limit applies per hour: an hour with more rows than that is marked partial and not cached, and the later
    hours of the range are still read (before, the oldest rows of the whole range used up the pages)."""
    monkeypatch.setattr(web, "DIGEST_HOUR_PAGES", 3)
    busy = [row("P1", "walk", T0 + k * 1000, T0 + k * 1000 + 500) for k in range(20)]
    h = SimpleNamespace(alerts_between=lambda lo, hi: [], memory=FakeMemory(busy + [row("P2", "read", T0 + 2 * HOUR, T0 + 2 * HOUR + 60_000)]))
    c = client(h)
    d = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + 3 * HOUR}).json()
    assert d["partial"] is True and d["hours"][0].get("partial") is True and "P2" in d["hours"][2]["people"]
    assert c.app.state.digest_cache.get(T0) is None and c.app.state.digest_cache.get(T0 + 2 * HOUR) is not None


def test_digest_route_default_range_tz_and_cap():
    c = client(fake_history())
    d = c.get("/api/memory/digest").json()
    assert d["to_ms"] - d["from_ms"] == 24 * HOUR and abs(d["to_ms"] - int(time.time() * 1000)) < 60_000
    d = c.get("/api/memory/digest", params={"from_ms": T0 - 60 * 24 * HOUR, "to_ms": T0}).json()
    assert d["capped"] is True and d["to_ms"] - d["from_ms"] == web.DIGEST_MAX_MS
    utc = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + HOUR}).json()
    ist = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + HOUR, "tz_offset_min": -330}).json()
    assert utc["hours"][0]["start_ms"] == T0 and ist["hours"][0]["start_ms"] == T0 - 30 * 60_000      # local hours of UTC+5:30
    assert D.fmt_hm(T0 + 600_000) in utc["bullets"][0]["text"]
    assert D.fmt_hm(T0 + 600_000, -330) in ist["bullets"][0]["text"]
    assert c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0}).status_code == 400
    assert c.get("/api/memory/digest", params={"tz_offset_min": 5000}).status_code == 400


def test_digest_route_with_memory_off_has_alerts_only():
    d = client(fake_history(memory=False)).get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + 4 * HOUR}).json()
    assert d["memory"] is False and d["totals"] == {"alerts": 2, "people": []}


def test_closed_hours_are_cached_per_app():
    h = fake_history()
    c = client(h)
    params = {"from_ms": T0, "to_ms": T0 + 4 * HOUR}
    c.get("/api/memory/digest", params=params)
    cache = c.app.state.digest_cache
    assert len(cache.data) == 4
    assert len(h.calls) == 4
    c.get("/api/memory/digest", params=params)
    assert len(h.calls) == 4      # every hour came from the cache: the stores were not read again


def test_summary_passes_only_the_bullets_and_falls_back():
    seen = []

    def ask(system, prompt, schema, step):
        seen.append((system, prompt, schema, step))
        return json.dumps({"summary": "Two falls were flagged. P1 was around."})
    c = client(fake_history(), ask)
    params = {"from_ms": T0, "to_ms": T0 + 4 * HOUR, "summary": 1}
    d = c.get("/api/memory/digest", params=params).json()
    assert d["summary"] == "Two falls were flagged. P1 was around."
    (system, prompt, schema, step), = seen
    assert step == "digest_summary" and schema == web.SUMMARY_SCHEMA and "only the facts" in system
    assert prompt == "Notes:\n" + "\n".join(f"- {b['text']}" for b in d["bullets"])      # nothing but the bullets

    def broken(*a):
        raise RuntimeError("model down")
    assert client(fake_history(), broken).get("/api/memory/digest", params=params).json()["summary"] is None
    assert client(fake_history(), lambda *a: "not json").get("/api/memory/digest", params=params).json()["summary"] is None
    nobe = client(fake_history()).get("/api/memory/digest", params=params).json()
    assert nobe["summary"] is None and nobe["bullets"]


def test_forget_clears_the_digest_cache(tmp_path):
    import test_live_server as T

    from secondlook.watch import live_server as L
    from secondlook.watch import memory as M
    mem = M.MemoryStore(tmp_path / "memory.sqlite", tick_s=0.05)
    try:
        assert mem.observe_caption(session="s1", person="P1", text="opening a door", t_ms=T0 + 60_000)
        assert mem.flush(5)
        history = SimpleNamespace(memory=mem, root=None, commit=lambda: None, keep_days=30)
        system = T.make_system()
        system.loop.be = SimpleNamespace(ask=lambda *a: "{}")
        app = L.create_live_app(system, T.KEY, history)
        key = {"X-LV-Key": T.KEY}
        with TestClient(app, base_url="https://testserver") as c:
            d = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + 2 * HOUR}, headers=key).json()
            assert d["totals"]["people"] == ["P1"] and len(app.state.digest_cache.data) == 2
            assert c.post("/api/memory/forget", json={"all": True}, headers=key).status_code == 200
            assert app.state.digest_cache.data == {}
            d = c.get("/api/memory/digest", params={"from_ms": T0, "to_ms": T0 + 2 * HOUR}, headers=key).json()
            assert d["totals"]["people"] == []
    finally:
        mem.close()


# ---- retention override

def test_retention_override_round_trip_and_purge(tmp_path):
    root = tmp_path / "h"
    old = H.HistoryStore(root, commit_every_s=3600, clock=lambda: time.time() - 10 * 86400, key=b"k" * 32)
    old_sid = old.session_id
    (root / "clips" / old_sid / "a1").mkdir(parents=True)
    old.close()
    s = H.HistoryStore(root, commit_every_s=3600, key=b"k" * 32)
    try:
        assert s.keep_days == 30 and s.counts["purged_sessions"] == 0 and (root / "clips" / old_sid).is_dir()
        c = TestClient(web.create_app(SimpleNamespace(), None, None, history=s))
        assert c.post("/api/history/retention", json={"keep_days": 0}).status_code == 422
        assert c.post("/api/history/retention", json={"keep_days": 91}).status_code == 422
        assert c.post("/api/history/retention", json={"keep_days": 60}).json() == {"keep_days": 60, "purging": False}
        assert c.post("/api/history/retention", json={"keep_days": 5}).json() == {"keep_days": 5, "purging": True}
        s._purge_thread.join(10)
        assert s.counts["purged_sessions"] == 1 and not (root / "clips" / old_sid).exists()
        assert c.get("/api/history/retention").json() == {"keep_days": 5}
        assert json.loads((root / H.RETENTION_FILE).read_text()) == {"keep_days": 5}
    finally:
        s.close()
    again = H.HistoryStore(root, commit_every_s=3600, key=b"k" * 32)      # read at start-up, over configs/history.yaml
    try:
        assert again.keep_days == 5
        assert H.HistoryStore.read_keep_override(again) == 5
    finally:
        again.close()
    (root / H.RETENTION_FILE).write_text('{"keep_days": 500}')      # not valid: the config value
    bad = H.HistoryStore(root, commit_every_s=3600, key=b"k" * 32)
    try:
        assert bad.keep_days == H.load_cfg()["keep_days"]
    finally:
        bad.close()


def test_alerts_between_reads_the_encrypted_store(tmp_path):
    import test_history as TH
    s = H.HistoryStore(tmp_path / "h", stats_every_s=0.05, commit_every_s=3600, key=b"k" * 32)
    try:
        loop, _ = TH.attached(s)
        loop.emit(TH.alert_ev(person="P1", sentence="x"))
        time.sleep(0.3)
        s.flush()
        now = int(time.time() * 1000)
        got = s.alerts_between(now - HOUR, now + HOUR)
        assert len(got) == 1 and set(got[0]) == {"id", "wall", "rule", "person", "p", "session"} and got[0]["person"] == "P1"
        assert abs(got[0]["wall"] * 1000 - now) < 60_000
        assert s.alerts_between(now + HOUR, now + 2 * HOUR) == []
    finally:
        s.close()


# ---- the dashboard's digest helpers (node) and the mock's routes

ROOT = pathlib.Path(__file__).resolve().parents[2]
DASH_JS = (ROOT / "src/secondlook/watch/static/dash.js").read_text()
NODE = shutil.which("node")


def run_digest_js(body: str):
    m = re.search(r"// ==== digest helpers[^\n]*\n(.*?)// ==== end digest helpers", DASH_JS, re.DOTALL)
    assert m, "digest helpers block is missing"
    code = ("const j=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "const r=new Function(j.js)();console.log(JSON.stringify(r===undefined?null:r));")
    r = subprocess.run([NODE, "-e", code], input=json.dumps({"js": m.group(1) + "\n" + body}), capture_output=True, text=True,
                       timeout=60, check=False, env={**os.environ, "TZ": "Asia/Kolkata"})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_dash_digest_helpers():
    now = 1_800_000_000_000      # 2027-01-15 08:00 UTC = 13:30 in Asia/Kolkata
    out = run_digest_js(f"""const n = {now};
      return [digestRange("today", n), digestRange("24h", n), digestRange("since", n, n - 5000), digestRange("since", n, NaN),
              digestRange("since", n, n + 1), digestRange("week", n),
              digestTarget({{text: "x", alert_id: "s-a1", t_ms: 5}}), digestTarget({{text: "x", t_ms: 7}}),
              digestTarget({{text: "x", t_ms: null}})];""")
    assert out[0] == {"from": now - (13 * 60 + 30) * 60_000, "to": now}      # local midnight
    assert out[1] == {"from": now - 86_400_000, "to": now} and out[2] == {"from": now - 5000, "to": now}
    assert out[3] is None and out[4] is None and out[5] is None
    assert out[6] == {"kind": "alert", "id": "s-a1", "t": 5} and out[7] == {"kind": "time", "t": 7} and out[8] is None


def test_dash_page_has_the_digest_card_and_privacy_section():
    html = (ROOT / "src/secondlook/watch/static/dash.html").read_text()
    assert html.index('id="view-history"') < html.index('id="digest-panel"') < html.index('id="mem-panel"')
    assert html.index('id="face-set"') < html.index('id="privacy-set"') < html.index('id="stop-row"')
    for ident in ("dg-today", "dg-24h", "dg-since", "dg-list", "pv-forget-session", "pv-forget-all", "pv-confirm", "pv-keep"):
        assert f'id="{ident}"' in html, ident
    assert "What leaves this device" in html
    assert '"/api/memory/forget"' in DASH_JS and '"/api/history/retention"' in DASH_JS and '"/api/memory/digest?"' in DASH_JS


def test_mock_mirrors_the_digest_retention_and_forget_routes():
    import dash_mock_server as MOCK
    with TestClient(MOCK.create_app()) as mock:
        d = mock.get("/api/memory/digest", params={"summary": 1}).json()
        mine = client(fake_history()).get("/api/memory/digest", params={"summary": 1}).json()
        assert set(d) == set(mine) and d["summary"] and d["bullets"]
        assert set(d["hours"][0]) == set(mine["hours"][0]) and set(d["totals"]) == set(mine["totals"])
        assert mock.get("/api/history/retention").json() == {"keep_days": 30}
        assert mock.post("/api/history/retention", json={"keep_days": 7}).json() == {"keep_days": 7, "purging": True}
        assert mock.post("/api/history/retention", json={"keep_days": 0}).status_code == 422
        assert mock.post("/api/memory/forget", json={}).status_code == 400
        r = mock.post("/api/memory/forget", json={"all": True}).json()
        assert r["all"] is True and set(r["forgotten"]) == {"rows", "keyframes"} and mock.app.state.digest_cache.data == {}
