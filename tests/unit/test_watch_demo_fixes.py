"""Live server fixes before the demo: an absence rule with the periodic person check, the Remove of a rule while its events change,
an acknowledged alert older than the 50 kept, and `acked` on the history answers."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_live_server import KEY, make_system

from secondlook.watch import live_server as L
from secondlook.watch import loop as LP
from secondlook.watch import web


class FakeFocus:
    def __init__(self):
        self.cur = {"P1": 1}

    @property
    def bound(self):
        return self.cur

    def state(self):
        return {}

    def active(self):
        return dict(self.cur)

    def sync(self):
        return []

    def mark(self, frames, f_times):
        return frames

    def track_id(self, scope):
        return self.cur.get(scope)


class FakeTracks:
    def __init__(self):
        self.cur = [{"id": 1, "box": [0, 0, 50, 50]}]

    def persons(self):
        return list(self.cur)

    def latest(self):
        return {"persons": list(self.cur)}


class NeverBackend:
    def score_yes(self, frames, q):
        raise AssertionError("an absence rule uses the tracker, not the model")


class FakeConfirm:
    backend = None
    calls = 0

    def poll(self, wait_s=0.0):
        return []


class FakeBuf:
    def __init__(self):
        self.items = [(1.0, b"jpg")]

    def pick(self, times):
        return [self.items[0][1]] * len(times)

    def last_time(self):
        return self.items[-1][0]


class FakeClock:
    def __init__(self):
        self.t = 1.0

    def now(self):
        return self.t


def test_a_person_absence_rule_fires_with_the_periodic_person_check():
    focus, tracks, clk, buf = FakeFocus(), FakeTracks(), FakeClock(), FakeBuf()
    emitted = []
    wl = LP.WatchLoop(NeverBackend(), clk, buf, emitted.append, cfg=LP.WatchCfg(need_yes=1, stale_s=None), focus=focus, tracks=tracks,
                      confirm=FakeConfirm(), event_gap_s=0.0, attrib="bac", person_check="periodic")
    wl.items = [LP.WatchItem("person out of frame (P1)", "Is P1 out of frame?", scope="P1")]
    assert wl._scored("person out of frame (P1)")      # the window path decides it (the periodic check asks only people with a box)
    wl._window(1.0)
    assert [e for e in emitted if e["type"] == "alert"] == []
    focus.cur, tracks.cur, clk.t, buf.items = {}, [], 2.0, [(2.0, b"jpg")]
    wl._window(2.0)
    assert [e["label"] for e in emitted if e["type"] == "alert"] == ["person out of frame (P1)"]
    # pass-through: an ordinary person rule is still the periodic check's
    wl.items.append(LP.WatchItem("drinking", "Is P1 drinking?", scope="P1"))
    assert not wl._scored("drinking")


def test_drop_events_takes_the_keys_in_one_step():
    focus, tracks, clk, buf = FakeFocus(), FakeTracks(), FakeClock(), FakeBuf()
    wl = LP.WatchLoop(NeverBackend(), clk, buf, lambda e: None, cfg=LP.WatchCfg(need_yes=1, stale_s=None), focus=focus, tracks=tracks)
    wl._events.update({"waving": {}, "waving [P1,P2]": {}, "waving2": {}})
    wl._drop_events("waving")
    assert list(wl._events) == ["waving2"]
    wl._drop_events("missing")      # nothing to drop: no error
    assert list(wl._events) == ["waving2"]


def test_an_acknowledged_alert_stays_known_after_it_leaves_the_50_kept():
    system = make_system()
    with TestClient(L.create_live_app(system, KEY)) as c:
        live = c.app.state.live
        live.alerts["a1"] = {"id": "a1", "rule": "waving"}
        h = {"X-LV-Key": KEY}
        assert c.post("/api/alerts/a1/ack", headers=h).status_code == 200
        assert "a1" in live.acked_ids and live.alerts["a1"]["acked"] is True
        live.alerts.clear()      # newer alerts pushed it out of the 50
        assert c.post("/api/alerts/a1/ack", headers=h).status_code == 200
        assert c.post("/api/alerts/nope/ack", headers=h).status_code == 404


class FakeHistory:
    def session(self, sid):
        return {"id": sid, "alerts": [{"id": "x"}, {"id": "y"}]} if sid == "s1" else None

    def alert(self, aid):
        return {"id": aid, "frames": []} if aid in ("x", "y") else None


def test_history_answers_mark_the_acknowledged_alerts():
    app = FastAPI()
    web.add_history_routes(app, FakeHistory(), acked={"x"})
    c = TestClient(app)
    assert [a["acked"] for a in c.get("/api/history/sessions/s1").json()["alerts"]] == [True, False]
    assert c.get("/api/history/alerts/x").json()["acked"] is True and c.get("/api/history/alerts/y").json()["acked"] is False
    plain = FastAPI()
    web.add_history_routes(plain, FakeHistory())      # pass-through: without the set the answers are unchanged
    assert "acked" not in TestClient(plain).get("/api/history/alerts/x").json()
