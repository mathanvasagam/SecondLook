"""T173: fixes from the end-to-end test of lv-live: history routes, dashboard assets, instructions add rules, camera.fps_in in
/api/state, and no scoring of a stream that stopped."""
import re

import pytest
from fastapi.testclient import TestClient
from test_live_server import KEY, make_system

from secondlook.watch import live_server as L
from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg, WatchLoop
from secondlook.watch.plan import MAX_ITEMS, Plan, WatchItem


class FakeHistory:
    def sessions(self) -> dict:
        return {"sessions": [{"id": "s1"}]}

    def session(self, sid: str):
        return {"id": sid} if sid == "s1" else None

    def alert(self, aid: str):
        return None

    def clip_file(self, aid: str, name: str):
        return None

    def summary(self, days: int) -> dict:
        return {"days": days}

    def sync_rules(self, watch) -> None:
        pass


def client(history=None) -> TestClient:
    return TestClient(L.create_live_app(make_system(), KEY, history), base_url="https://testserver")


# ------------------------------------------------------------------------------------------------ 1 history routes
def test_history_routes_exist_on_the_live_app():
    with client(FakeHistory()) as c:
        h = {"X-LV-Key": KEY}
        assert c.get("/api/history/sessions", headers=h).json() == {"sessions": [{"id": "s1"}]}
        assert c.get("/api/history/sessions/s1", headers=h).json() == {"id": "s1"}
        assert c.get("/api/history/sessions/nope", headers=h).status_code == 404
        assert c.get("/api/history/summary?days=3", headers=h).json() == {"days": 3}
        assert c.get("/api/history/sessions").status_code == 401


def test_without_a_history_store_there_are_no_history_routes():
    with client(None) as c:
        assert c.get("/api/history/sessions", headers={"X-LV-Key": KEY}).status_code == 404


# ------------------------------------------------------------------------------------------------ 2 assets
def local_paths(page: str) -> set[str]:
    """Absolute local paths a page loads (script src, link href, quoted "/x.css" / "/x.js" strings)."""
    text = (L.STATIC / page).read_text()
    return set(re.findall(r"""["'`](/[A-Za-z0-9_./-]+\.(?:css|js))["'`?]""", text))


@pytest.mark.parametrize("page", ["dash.html", "cam.html"])
def test_asset_paths_of_the_pages_resolve(page):
    paths = local_paths(page)
    if page == "dash.html":
        assert {"/dash.css", "/dash.js"} <= paths
    with client() as c:
        for p in sorted(paths):
            assert c.get(p).status_code == 401, p                              # guarded like everything else
    with client() as c:
        for p in sorted(paths):
            with client() as fresh:                                            # no cookie yet: the key in the query, as the page sends it
                assert fresh.get(p, headers={"X-LV-Key": KEY}).status_code == 200, p
        from secondlook.control import handoff
        c.post("/auth/handoff", data={"token": handoff.make_token(KEY, "sid", "dash")})                  # now the session cookie is set (T225)
        for p in sorted(paths):
            assert c.get(p).status_code == 200, p


def test_dash_assets_are_the_static_files_and_the_favicon_is_not_a_404():
    with client() as c:
        css = c.get("/dash.css", headers={"X-LV-Key": KEY})
        js = c.get("/dash.js", headers={"X-LV-Key": KEY})
        assert css.headers["content-type"].startswith("text/css") and css.content == (L.STATIC / "dash.css").read_bytes()
        assert "javascript" in js.headers["content-type"] and js.content == (L.STATIC / "dash.js").read_bytes()
        assert c.get("/favicon.ico", headers={"X-LV-Key": KEY}).status_code == 204


# ------------------------------------------------------------------------------------------------ 4 fps_in
def test_api_state_has_camera_fps_in():
    with client() as c:
        cam = c.get("/api/state", headers={"X-LV-Key": KEY}).json()["camera"]
        assert cam["connected"] is False and cam["fps_in"] == 0.0


# ------------------------------------------------------------------------------------------------ 3 rules add
class PlannerBackend:
    """Like the real planner for a plain "tell me when ...": mode replace with one event."""

    def __init__(self) -> None:
        self.mode = "replace"
        self.scored: list[str] = []

    def plan(self, instruction: str, current: list[str]) -> Plan:
        label = re.sub(r"^tell me when\s+", "", instruction.strip().lower())
        return Plan(self.mode, [WatchItem(label, f"Is it true that {label}?")])

    def score_yes(self, frames, question):
        self.scored.append(question)
        return 0.9, 0.1


def make_loop(backend=None, cfg=None):
    events: list[dict] = []
    loop = WatchLoop(backend or PlannerBackend(), RealClock(), FrameBuffer(), events.append, cfg)
    loop.add_rules = True          # what create_live_app sets
    return loop, events


def test_two_instructions_give_two_rules():
    loop, events = make_loop()
    loop._instruct("tell me when someone drinks", 0.0)
    loop._instruct("tell me when someone walks", 0.0)
    assert [w.label for w in loop.items] == ["someone drinks", "someone walks"]
    assert [w["label"] for w in loop.state()["watch"]] == ["someone drinks", "someone walks"]
    assert "treated as add" in " ".join(next(e for e in events if e["type"] == "instruction" and e["text"].endswith("walks"))["repairs"])


def test_the_same_rule_twice_is_one_rule():
    loop, _ = make_loop()
    loop._instruct("tell me when someone drinks", 0.0)
    loop._instruct("tell me when someone drinks", 0.0)
    assert [w.label for w in loop.items] == ["someone drinks"]


@pytest.mark.parametrize("text", ["only tell me when someone walks", "tell me when someone walks instead",
                                  "stop that, tell me when someone walks"])
def test_the_user_can_replace(text):
    loop, _ = make_loop()
    loop._instruct("tell me when someone drinks", 0.0)
    loop._instruct(text, 0.0)
    assert len(loop.items) == 1 and "walks" in loop.items[0].label


def test_stop_watching_removes_only_the_named_rule():
    loop, _ = make_loop()
    loop._instruct("tell me when someone drinks", 0.0)
    loop._instruct("tell me when someone walks", 0.0)
    assert loop.remove_rule("someone drinks") and [w.label for w in loop.items] == ["someone walks"]


def test_up_to_eight_active_rules():
    loop, events = make_loop()
    for i in range(MAX_ITEMS):
        loop._instruct(f"tell me when thing{i} happens", 0.0)
    assert len(loop.items) == MAX_ITEMS
    loop._instruct("tell me when one more thing happens", 0.0)
    assert len(loop.items) == MAX_ITEMS
    assert events[-1]["type"] == "plan_error" and "too many active rules" in events[-1]["error"]


# ------------------------------------------------------------------------------------------------ 5 late alerts
def test_a_window_is_not_scored_when_the_stream_stopped():
    backend = PlannerBackend()
    loop, _ = make_loop(backend, WatchCfg(stale_s=1.5))
    loop._instruct("tell me when someone drinks", 0.0)
    now = loop.clock.now()
    loop.buf.add(now - 5.0, b"old")           # the last frame arrived 5 s ago: the stream is over
    loop._window(0.0)
    assert backend.scored == [] and loop.windows == []
    loop.buf.add(loop.clock.now(), b"new")    # frames flow again: the next window is scored
    loop._window(0.0)
    assert len(backend.scored) == 1 and len(loop.windows) == 1


def test_without_stale_s_the_loop_is_as_before():
    backend = PlannerBackend()
    loop, _ = make_loop(backend)
    loop._instruct("tell me when someone drinks", 0.0)
    loop.buf.add(loop.clock.now() - 5.0, b"old")
    loop._window(0.0)
    assert len(backend.scored) == 1


def test_the_live_app_turns_the_stale_check_and_add_rules_on():
    system = make_system()
    system.loop.add_rules = False
    assert system.loop.cfg.stale_s is None
    L.create_live_app(system, KEY)
    assert system.loop.cfg.stale_s == L.STALE_FRAME_S and system.loop.add_rules is True


def test_batch_loops_keep_the_replace_default():
    loop, _ = make_loop()
    loop.add_rules = False
    loop._instruct("tell me when someone drinks", 0.0)
    loop._instruct("tell me when someone walks", 0.0)
    assert [w.label for w in loop.items] == ["someone walks"]
