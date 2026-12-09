"""T214: fixes from audits A (T211) and B (T212): a reconnecting camera keeps the slot, label numbers are reused after the window, the labels'
thread survives errors, old missed alerts are not replayed, bounded growth, the dashboard queue keeps alerts, alert_clip, frame `after`,
one question worker, the loop reset on a camera switch."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_history import FakeBuffer, FakeLoop, alert_ev
from test_labels_t202 import LEFT, A, Embedder, World
from test_live_server import KEY, drain_until, frame_bytes, jpeg, make_system

from secondlook.watch import history as H
from secondlook.watch import live_server as L
from secondlook.watch import reid as R
from secondlook.watch.loop import FrameBuffer, WatchCfg, WatchLoop


@pytest.fixture
def served():
    system = make_system()
    with TestClient(L.create_live_app(system, KEY)) as client:
        yield system, client


def hello(ws, device, cam_id=None):
    ws.send_text(json.dumps({"type": "hello", "device": device, **({} if cam_id is None else {"cam_id": cam_id})}))


def cams_of(dash, pred=lambda cams: True):
    return drain_until(dash, lambda m: m["type"] == "cameras" and pred(m["cameras"]), limit=40)["cameras"]


# ------------------------------------------------------------------------------------------------ A1: the camera slot
def test_a_reconnecting_camera_does_not_take_the_active_slot(served):
    _system, c = served
    live = c.app.state.live
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop", "tab-a")
        a.send_bytes(frame_bytes(0, 100.0))
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone", "tab-b")
            drain_until(b, lambda m: m["type"] == "standby")      # connecting while A sends: standby
            cams = cams_of(dash, lambda cs: len(cs) == 2)
            dash.send_text(json.dumps({"type": "use_camera", "id": cams[0]["id"]}))
        cams_of(dash, lambda cs: len(cs) == 1)
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b2:      # the phone wakes up and reconnects
            hello(b2, "phone", "tab-b")
            drain_until(b2, lambda m: m["type"] == "standby")
            cams = cams_of(dash, lambda cs: len(cs) == 2)
            assert [x["device"] for x in cams if x["active"]] == ["laptop"] and live.phone.device == "laptop"


def test_the_same_page_reconnecting_replaces_its_half_open_socket_and_keeps_its_role(served):
    _system, c = served
    live = c.app.state.live
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as old:
        hello(old, "phone", "tab-1")
        old.send_bytes(frame_bytes(0, 100.0))
        drain_until(old, lambda m: m["type"] == "status")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as new:
            hello(new, "phone", "tab-1")
            assert drain_until(new, lambda m: m["type"] == "active")["id"] == live.phone.id
            assert len(live.cameras()) == 1 and live.phone.cam_id == "tab-1"
            with pytest.raises(WebSocketDisconnect) as e:
                for _ in range(8):
                    old.receive_json()
            assert e.value.code == L.CLOSE_REPLACED


def test_a_page_that_left_as_the_active_camera_gets_the_role_back_when_nobody_chose_meanwhile(served):
    _system, c = served
    live = c.app.state.live
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
        hello(b, "laptop", "tab-b")
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
            hello(a, "phone", "tab-a")
            a.send_text(json.dumps({"type": "use"}))
            drain_until(b, lambda m: m["type"] == "standby")
        drain_until(b, lambda m: m["type"] == "active")      # the phone left: the laptop took over
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a2:      # the phone is back (fresh frames from the laptop: it is standby first)
            b.send_bytes(frame_bytes(0, 100.0))
            hello(a2, "phone", "tab-a")
            drain_until(a2, lambda m: m["type"] == "active")
            assert live.phone.device == "phone"


def test_hello_cam_id_must_be_a_short_word():
    assert L.parse_text_message('{"type": "hello", "device": "x", "cam_id": "c1_a-b"}')["cam_id"] == "c1_a-b"
    for bad in ('"a b"', "7", '""', '"' + "x" * 65 + '"'):
        with pytest.raises(L.BadMessage, match="cam_id"):
            L.parse_text_message('{"type": "hello", "cam_id": ' + bad + "}")


# ------------------------------------------------------------------------------------------------ A3: label numbers
def test_numbers_stay_small_when_people_come_and_go():
    w = World(window_s=10.0)
    idents = [1, 2, 3, 4, 5, 6, 7]
    for tid in range(1, 31):      # thirty different people, one after another; the look repeats every seven (more than window_s apart)
        w.run(6.0, {tid: LEFT}, {tid: idents[(tid - 1) % 7]})
    assert len(w.sl.decisions) == 30 and w.label(30) is not None      # every person was labelled; tracks gone for the window are forgotten
    # T242 (C-10): numbers only go up within a session (T214 reused the smallest free one, which merged two people's history)
    assert sorted(int(d["label"][1:]) for d in w.sl.decisions) == list(range(1, 31)) and all(d["new"] for d in w.sl.decisions)


def test_a_returning_person_keeps_their_number_and_a_new_number_is_the_smallest_free_one():
    w = World(window_s=100.0)
    who = {1: A, 2: 2}
    w.run(3.0, {1: LEFT, 2: (300, 50, 360, 200)}, who)
    assert (w.label(1), w.label(2)) == ("P1", "P2")
    w.run(5.0, {}, {})
    w.run(3.0, {7: LEFT}, {7: A})      # the first person returns: P1 again, not P3
    assert w.label(7) == "P1"
    w.run(2.0, {7: LEFT}, {7: A})
    w.run(40.0, {}, {})
    w.run(5.0, {8: LEFT}, {8: 3})      # a third person, nobody gone for the window: P3
    assert w.label(8) == "P3"


def test_pruning_keeps_the_maps_and_decisions_small():
    w = World(window_s=20.0)
    for tid in range(1, 3001):
        w.run(1.0, {tid: LEFT}, {tid: 1 + tid % 7})
    sl = w.sl
    assert len(sl.decisions) <= R.LABEL_MAX_DECISIONS
    assert max(len(sl.of_track), len(sl._seen), len(sl._last_sample), len(sl.last_seen), len(sl.memory.people())) < 200


# ------------------------------------------------------------------------------------------------ A4: the thread survives
class FakeTracks:
    """Every `latest()` call is a new tracker result with one person."""

    def __init__(self):
        self.t = 0.0
        self.frame = np.full((300, 600, 3), 10, np.uint8)

    def latest(self):
        self.t += 0.3
        return {"t": self.t, "persons": [{"id": 1, "box": LEFT}]}

    def recent_frames(self):
        return [(self.t, self.frame)]


class Flaky(Embedder):
    def __init__(self, fail):
        super().__init__()
        self.fail = fail

    def embed(self, crops):
        if self.fail > 0:
            self.fail -= 1
            raise RuntimeError("bad crop")
        return super().embed(crops)


def wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_the_labels_thread_survives_an_error_and_state_shows_the_count():
    sl = R.StableLabels(FakeTracks(), Flaky(1), poll_s=0.005, n=2).start()
    try:
        assert wait_for(lambda: sl.label_of(1) is not None)
        assert sl.thread.is_alive() and sl.errors == 1 and sl.error.startswith("RuntimeError") and not sl.gave_up
        live = L.Live(SimpleNamespace(loop=SimpleNamespace(items=[], tracks=FakeTracks(), focus=None, cfg=WatchCfg(),
                                                           state=lambda: {"t": 1.0, "watch": []}),
                                      hub=make_system().hub, buffer=FrameBuffer(), ingest=SimpleNamespace(src=make_system().ingest.src),
                                      people=None), KEY, None, embedder=Embedder())
        live.labels.stable.errors, live.labels.stable.error = 2, "RuntimeError: bad crop"
        assert live.state()["state"]["labels_error"] == {"count": 2, "last": "RuntimeError: bad crop", "gave_up": False}
        live.labels.stop()
    finally:
        sl.stop()


def test_the_labels_thread_gives_up_after_errors_in_a_row():
    sl = R.StableLabels(FakeTracks(), Flaky(10**6), poll_s=0.001, n=2, max_errors=4).start()
    assert wait_for(lambda: not sl.thread.is_alive())
    assert sl.gave_up and sl.errors == 4


# ------------------------------------------------------------------------------------------------ A6: missed alerts
def test_missed_alerts_older_than_a_minute_are_dropped_and_the_rest_are_marked_replay():
    live = L.Live(make_system(), KEY, None)
    now = [1000.0]
    live.clock = lambda: now[0]
    cam = L.Conn(None, "phone")
    live.cams[cam.id] = cam
    live._keep({"type": "alert", "id": "old"})
    now[0] += 120.0
    live._keep({"type": "alert", "id": "young"})
    now[0] += 30.0
    live.activate(cam.id)
    sent = [m for m in cam.out if m["type"] == "alert"]
    assert [m["id"] for m in sent] == ["young"] and sent[0]["replay"] is True and not live.missed


# ------------------------------------------------------------------------------------------------ A9: growth
def test_windows_are_capped_by_the_server():
    system = make_system()
    system.loop.max_windows = None
    L.Live(system, KEY, None)
    assert system.loop.max_windows == L.MAX_WINDOWS


def test_the_loop_trims_its_windows_and_counts_them():
    loop = WatchLoop(None, SimpleNamespace(now=lambda: 0.0), FrameBuffer(), lambda e: None)
    loop.max_windows = 5
    for i in range(30):
        loop.windows.append({"i": i, "seconds": 0.1})
        loop.n_windows += 1
        del loop.windows[:-loop.max_windows]
    assert len(loop.windows) == 5 and loop.n_windows == 30 and loop.state()["n_windows"] == 30


# ------------------------------------------------------------------------------------------------ A10: the dashboard queue
def test_a_stalled_dashboard_keeps_its_alert_and_only_the_newest_state():
    conn = L.Conn(None, "dashboard")
    for i in range(300):
        conn.send({"type": "state", "state": {"i": i}})
    conn.send({"type": "event", "event": {"type": "alert", "id": "a1"}})
    for i in range(300, 600):
        conn.send({"type": "state", "state": {"i": i}})
    assert [m["event"]["id"] for m in conn.out] == ["a1"] and conn.state_msg["state"]["i"] == 599


def test_a_full_queue_drops_status_messages_before_events():
    conn = L.Conn(None, "dashboard")
    conn.send({"type": "event", "event": {"id": "first"}})
    conn.send({"type": "cameras", "cameras": []})
    for _ in range(L.MAX_OUT + 50):
        conn.send({"type": "status"})
    kinds = [m["type"] for m in conn.out]
    assert len(conn.out) == L.MAX_OUT and kinds[:2] == ["event", "cameras"]


def test_the_state_is_built_once_per_tick_for_all_dashboards(served):
    system, c = served
    calls = []
    real = system.loop.state
    system.loop.state = lambda: (calls.append(1) if threading.current_thread().name != "state-snapshot" else None, real())[1]      # T221: the /api/state snapshot thread is not a dashboard tick
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as d1, c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as d2:
        a = drain_until(d1, lambda m: m["type"] == "state")
        b = drain_until(d2, lambda m: m["type"] == "state")
        n0 = len(calls)
        c1 = drain_until(d1, lambda m: m["type"] == "state")
        c2 = drain_until(d2, lambda m: m["type"] == "state")
        assert a["state"]["watch"] == b["state"]["watch"] and c1["state"] == c2["state"]
        assert len(calls) - n0 <= 2      # one build per tick, not one per dashboard


# ------------------------------------------------------------------------------------------------ A5: alert_clip
def test_the_history_writer_tells_when_the_clip_is_written(tmp_path):
    s = H.HistoryStore(tmp_path / "hist", stats_every_s=3600, commit_every_s=3600, key=b"k" * 32)
    try:
        got = []
        s.on_clip = got.append
        loop = FakeLoop()
        s.attach(object(), FakeBuffer(), loop)
        s.on_event(alert_ev())
        s.flush()
        assert len(got) == 1 and (tmp_path / "hist" / "clips" / s.session_id / got[0] / "thumb.jpg").is_file()
    finally:
        s.close()


def test_alert_clip_reaches_the_dashboards(served):
    _system, c = served
    live = c.app.state.live
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash:
        drain_until(dash, lambda m: m["type"] == "state")
        live.on_clip("s1-a1")
        ev = drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "alert_clip")["event"]
        assert ev == {"type": "alert_clip", "id": "s1-a1", "thumb": "/api/history/alerts/s1-a1/thumb.jpg"}


# ------------------------------------------------------------------------------------------------ L2: frame after
def test_frame_after_answers_204_when_there_is_no_newer_frame(served):
    system, c = served
    assert c.get("/api/frame.jpg?after=1", headers={"X-LV-Key": KEY}).status_code == 404      # no frame yet: the route's own answer
    system.buffer.add(5.0, jpeg(1))
    r = c.get("/api/frame.jpg?after=5.000", headers={"X-LV-Key": KEY})
    assert r.status_code == 204 and r.content == b"" and r.headers["x-frame-t"] == "5.000"
    assert c.get("/api/frame.jpg?after=6", headers={"X-LV-Key": KEY}).status_code == 204
    r = c.get("/api/frame.jpg?after=4.9", headers={"X-LV-Key": KEY})
    assert r.status_code == 200 and r.headers["x-frame-t"] == "5.000" and r.content == jpeg(1)
    assert c.get("/api/frame.jpg?after=abc", headers={"X-LV-Key": KEY}).status_code == 200
    assert c.get("/api/frame.jpg", headers={"X-LV-Key": KEY}).status_code == 200
    c.cookies.clear()
    assert c.get("/api/frame.jpg?after=9").status_code == 401      # the key is still needed


# ------------------------------------------------------------------------------------------------ A20: one question worker
def test_five_questions_make_at_most_two_model_calls(monkeypatch):
    calls, release = [], threading.Event()

    class SlowAsker:
        def ask(self, text, tz_offset_min=None, session=None, tz=None):
            calls.append(text)
            release.wait(5.0)
            return {"answer": "none", "spoken": "none", "observed": False, "rows": []}

    monkeypatch.setattr(L, "make_asker", lambda system, history: SlowAsker())
    system = make_system()
    answers = []
    system.hub.subscribe(lambda ev: answers.append(ev) if ev.get("type") == "memory_answer" else None)
    L.create_live_app(system, KEY)
    for i in range(5):
        system.loop.submit(f"what did P1 do at {i}?")
    assert wait_for(lambda: len(calls) == 1)
    assert [a["answer"] for a in answers] == ["I am still answering. Ask again in a moment."] * 3
    release.set()
    assert wait_for(lambda: len(answers) == 5)
    assert len(calls) == 2


# ------------------------------------------------------------------------------------------------ B-A5: camera switch
class Clock:
    def now(self):
        return 0.0


def test_the_loop_reset_clears_everything_of_the_old_camera():
    buf = FrameBuffer()
    loop = WatchLoop(None, Clock(), buf, lambda e: None)
    for k in range(5):
        buf.add(100.0 + k, jpeg(k))
    loop.hist["x"] = [(1.0, 2, 1)]
    loop._events["x"] = {"t_start": 1.0, "t_end": 2.0, "count": 3}
    loop._pc_state["x"] = {"armed": False, "below_t": 1.0}
    loop._disarmed.add("x")
    released = []
    be = SimpleNamespace(session="s-old", owner=object(), stack=SimpleNamespace(sessions=SimpleNamespace(
        release=lambda s, o: released.append((s, o)))))
    loop.confirm = SimpleNamespace(backend=be)
    owner = be.owner
    removed = []
    loop.focus = SimpleNamespace(bound={"P1": 3, "P2": 4}, remove=lambda lb: (removed.append(lb), loop.focus.bound.pop(lb)))
    loop.tracks = SimpleNamespace(_lock=threading.Lock(), _trail=[(1.0, [])], _frames=[(1.0, None)], _latest={"t": 1.0, "persons": [{"id": 3}]},
                                  tracker=SimpleNamespace(first=False, recent={3: [1]}))
    loop.reset()
    assert buf.latest() is None and buf.first_t is None and buf.pick([101.0]) == []      # a window of the new camera sees none of the old frames
    assert not loop.hist and not loop._events and not loop._pc_state and not loop._disarmed
    assert loop.tracks._trail == [] and loop.tracks._frames == [] and loop.tracks._latest["persons"] == []
    assert loop.tracks.tracker.first is True and not loop.tracks.tracker.recent
    assert removed == ["P1", "P2"] and loop.focus.bound == {}
    assert be.session != "s-old" and len(be.session) == 12
    assert wait_for(lambda: released == [("s-old", owner)])      # T222: the release runs in a worker thread
    buf.add(200.0, jpeg(9))      # the new camera: a window spanning the switch is clamped to its frames
    assert buf.pick([150.0, 200.0]) == [jpeg(9), jpeg(9)]


def test_activating_another_camera_resets_the_loop(served):
    system, c = served
    resets = []
    system.loop.reset = lambda: resets.append(1)
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "laptop")
        a.send_bytes(frame_bytes(0, 100.0))
        drain_until(a, lambda m: m["type"] == "status")
        assert wait_for(lambda: len(resets) == 1)      # T223: the reset runs in a worker thread
        with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:
            hello(b, "phone")
            drain_until(b, lambda m: m["type"] == "standby")
            assert len(resets) == 1      # standing by changes nothing
            b.send_text(json.dumps({"type": "use"}))
            drain_until(a, lambda m: m["type"] == "standby")
            assert wait_for(lambda: len(resets) == 2)


# ================================================================================================ T243 (audit C, ticket 3)
class Now:
    """An event loop stand-in for `Live.on_event`: the fan-out runs at once."""

    @staticmethod
    def call_soon_threadsafe(fn, *args):
        fn(*args)


def texts(conn):
    return [json.loads(m.text()) if isinstance(m, L.Encoded) else m for m in conn.out]


def live_with(dashboards=0, cams=0):
    live = L.Live(make_system(), KEY, None)
    live.aio = Now()
    ds = [L.Conn(None, "dashboard") for _ in range(dashboards)]
    for i, d in enumerate(ds):
        d.touched = 100.0 + i
        live.dashboards.add(d)
    cs = []
    for _ in range(cams):
        c = L.Conn(None, "phone")
        c.hello_seen = True      # an identified page (its hello arrived)
        live.cams[c.id] = c
        cs.append(c)
    return live, ds, cs


def test_c19_the_same_page_reconnecting_keeps_the_watch_loop_and_another_camera_resets_it(served):
    """C-19: a drop of the phone's socket comes back as a new connection with the same cam_id: the role, without loop.reset (selected
    people, ongoing events and windows stay). Another cam_id still resets."""
    system, c = served
    live = c.app.state.live
    resets = []
    system.loop.reset = lambda: resets.append(1)
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "phone", "tab-1")
        a.send_bytes(frame_bytes(0, 100.0))
        drain_until(a, lambda m: m["type"] == "active")
        assert wait_for(lambda: len(resets) == 1)
    assert live.active is None and live.last_cam[0] == "tab-1"
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a2:      # Wi-Fi to mobile data: the same page is back
        hello(a2, "phone", "tab-1")
        drain_until(a2, lambda m: m["type"] == "active")
        time.sleep(0.2)
        assert len(resets) == 1 and live.phone.cam_id == "tab-1"
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as b:      # another camera
        hello(b, "laptop", "tab-2")
        drain_until(b, lambda m: m["type"] == "active")
        assert wait_for(lambda: len(resets) == 2)


def test_c19_a_page_back_after_the_reclaim_time_is_a_new_camera():
    live, _, (cam,) = live_with(cams=1)
    resets = []
    live.system.loop.reset = lambda: resets.append(1)
    cam.cam_id = "tab-1"
    live.last_cam = ("tab-1", time.monotonic() - L.RECLAIM_S - 1)
    assert not live.same_camera(cam)
    live.last_cam = ("tab-1", time.monotonic() - 1)
    assert live.same_camera(cam)
    live.activate(cam.id)
    time.sleep(0.1)
    assert resets == [] and live.last_cam == ("tab-1", None)


def test_c22_a_lens_change_of_the_active_camera_resets_the_loop_and_a_standby_one_does_not():
    live, _, (a, b) = live_with(cams=2)
    resets = []
    live.system.loop.reset = lambda: resets.append(1)
    live.activate(a.id)
    assert wait_for(lambda: len(resets) == 1)
    live.video.latest = b"old view"
    live.lens_changed(b)      # standby
    time.sleep(0.1)
    assert len(resets) == 1 and live.video.latest == b"old view"
    live.lens_changed(a)
    assert wait_for(lambda: len(resets) == 2) and live.video.latest is None
    assert L.parse_text_message('{"type": "lens"}')["type"] == "lens"


def test_c22_the_lens_message_reaches_the_server(served):
    system, c = served
    resets = []
    system.loop.reset = lambda: resets.append(1)
    with c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as a:
        hello(a, "phone", "tab-l")
        drain_until(a, lambda m: m["type"] == "active")
        assert wait_for(lambda: len(resets) == 1)
        a.send_text(json.dumps({"type": "lens"}))
        drain_until(a, lambda m: m["type"] == "status")
        assert wait_for(lambda: len(resets) == 2)


def alert(live, label="waving"):
    live.on_event({"type": "alert", "t": 3.0, "label": label, "p_yes": 0.9, "id": f"a-{label}"})


def test_c32_one_connection_speaks_each_alert():
    """C-32: the active camera speaks; without one, the dashboard used last; a page whose sound is locked is passed over."""
    live, (d1, d2), (cam,) = live_with(dashboards=2, cams=1)
    live.activate(cam.id)
    alert(live)
    assert [m["speak"] for m in texts(cam) if m["type"] == "alert"] == [True]
    assert [[m["event"]["speak"] for m in texts(d) if m["type"] == "event" and m["event"]["type"] == "alert"] for d in (d1, d2)] == [[False], [False]]
    cam.sound_locked = True      # the phone's page was not tapped yet: the dashboard used last speaks
    for x in (cam, d1, d2):
        x.out.clear()
    alert(live)
    assert [m["speak"] for m in texts(cam) if m["type"] == "alert"] == [False]
    spoken = [d for d in (d1, d2) if any(m["type"] == "event" and m["event"].get("speak") for m in texts(d))]
    assert spoken == [d2]
    d2.sound_locked = True
    assert live.speaker() is d1
    d1.sound_locked = True
    assert live.speaker() is cam      # every page is locked: the camera is still named (it shows the alert)
    live.remove_camera(cam)
    d1.sound_locked = d2.sound_locked = False
    assert live.speaker() is d2
    assert L.parse_text_message('{"type": "sound", "locked": true}')["locked"] is True
    with pytest.raises(L.BadMessage):
        L.parse_text_message('{"type": "sound"}')


def test_c32_a_kept_alert_is_replayed_not_spoken():
    live, _, (cam,) = live_with(cams=1)
    alert(live)      # no active camera: kept
    live.activate(cam.id)
    (m,) = [m for m in texts(cam) if m["type"] == "alert"]
    assert m["replay"] is True and m["speak"] is False


def test_c33_the_answer_goes_to_the_camera_pages_and_the_one_that_asked_is_named():
    """C-33: memory_answer reaches every camera page (standby ones too); `asker` is true only for the connection whose voice asked."""
    live, (dash,), (cam, other) = live_with(dashboards=1, cams=2)
    live.activate(cam.id)
    live.heard.append((L._norm_words("What did P1 do?"), live.clock(), other))
    live.on_event({"type": "memory_answer", "t": 1.0, "question": "what did P1 do", "answer": "P1 waved.", "say": "P1 waved.", "voice": True})
    got = {c: [m for m in texts(c) if m["type"] == "memory_answer"] for c in (cam, other)}
    assert [m["asker"] for m in got[cam]] == [False] and [m["asker"] for m in got[other]] == [True]
    assert [m["event"]["asker"] for m in texts(dash) if m["type"] == "event"] == [False]
    assert live.asked_by_voice("what did P1 do") and not live.asked_by_voice("what did P2 do")


def test_c33_instruct_says_instruction_for_an_instruction(served):
    _system, c = served
    assert c.post("/api/instruct", json={"text": "tell me when someone waves"}, headers={"X-LV-Key": KEY}).json()["kind"] == "instruction"


def test_c33_a_question_is_answered_with_kind_question_and_an_error_answer_has_voice(monkeypatch):
    from secondlook.watch import memory as M

    class Failing:
        def ask(self, text, tz_offset_min=None, session=None, tz=None):
            raise M.AskError("No person P9 in the memory.")
    monkeypatch.setattr(L, "make_asker", lambda system, history: Failing())
    system = make_system()
    answers = []
    system.hub.subscribe(lambda ev: answers.append(ev) if ev.get("type") == "memory_answer" else None)
    with TestClient(L.create_live_app(system, KEY)) as c:
        c.app.state.live.heard.append((L._norm_words("what did P9 do?"), c.app.state.live.clock(), None))
        r = c.post("/api/instruct", json={"text": "what did P9 do?"}, headers={"X-LV-Key": KEY})
        assert r.json()["kind"] == "question"
        assert wait_for(lambda: len(answers) == 1)
    assert answers[0]["voice"] is True and answers[0]["answer"] == "No person P9 in the memory."


@pytest.mark.parametrize(("text", "kind"), [
    ("tell me when someone waves", "instruction"), ("Watch P1 for drinking.", "instruction"), ("stop watching waving", "instruction"),
    ("what did P1 do?", "question"), ("Thank you.", "unclear"), ("you", "unclear"), ("", "unclear"), ("Alert FP1 desk pull-ups.", "unclear"),
    ("stop everything", "unclear"), ("only watch for waving", "unclear"),
    ("stop watching P1", "instruction")])      # T250: T242's one-person clear (not everyone's)
def test_c34_each_transcript_is_labelled(text, kind):
    """C-34: noise Whisper turned into words, a replace and a clear are "unclear" (the page waits for a tap); questions and the shapes the
    instant planner accepts are sent by themselves."""
    live, _, _ = live_with()
    assert live.transcript_kind(text) == kind


def test_c34_the_transcript_message_carries_the_kind(monkeypatch):
    live, _, (cam,) = live_with(cams=1)
    monkeypatch.setattr(L.speech, "parse_speech_message", lambda data: ({"seq": 3, "mime": "audio/webm"}, b"audio"))

    class Stt:
        def reserve(self):
            pass

        def release(self):
            pass

        def transcribe(self, audio, mime):
            return {"text": "Thank you.", "stt_s": 0.1, "audio_s": 1.0}
    live.stt = Stt()
    import asyncio
    import struct as st
    hdr = json.dumps({"type": "speech", "seq": 3, "mime": "audio/webm", "dur_ms": 900}).encode()
    data = st.pack(">I", len(hdr)) + hdr + b"\x1aE\xdf\xa3" + b"x" * 2000
    asyncio.run(live.handle_speech(cam, data))
    msgs = [m for m in texts(cam) if m["type"] == "transcript"]
    assert [(m["seq"], m["text"], m["kind"]) for m in msgs] == [(3, "Thank you.", "unclear")]
    assert live.voice_conn("thank you") is cam


def test_c27_the_writer_skips_a_message_it_cannot_encode_and_goes_on(capfd):
    import asyncio

    class WS:
        def __init__(self):
            self.sent = []

        async def send_text(self, t):
            self.sent.append(t)

    async def run():
        ws = WS()
        conn = L.Conn(ws, "dashboard")
        task = asyncio.create_task(conn.writer())
        conn.send({"type": "event", "event": {"type": "alert", "bad": object()}})
        conn.send(L.Encoded({"type": "event", "event": {"type": "weird", "x": {1, 2}.__iter__()}}))
        conn.send({"type": "event", "event": {"type": "alert", "id": "ok"}})
        await asyncio.sleep(0.05)
        task.cancel()
        return ws.sent, conn.bad_out
    sent, bad = asyncio.run(run())
    assert [json.loads(s)["event"]["id"] for s in sent] == ["ok"] and bad == 2
    assert "event/alert message could not be encoded" in capfd.readouterr().out


def test_c76_the_tracks_message_goes_to_every_viewer_once_per_tracker_result():
    """C-76: the boxes with the frame time they belong to; a result already sent is not sent again; a paused viewer (C-86) gets nothing."""
    res = {"t": 5.25, "w": 640, "h": 360, "persons": [{"id": 3, "box": [10.4, 20.6, 100.0, 200.0]}]}
    system = make_system()
    system.loop.tracks = SimpleNamespace(latest=lambda: res, trail_since=lambda t: [(res["t"], res["persons"])])
    live = L.Live(system, KEY, None)
    msg = live.overlay.tracks_message()
    assert msg == {"type": "tracks", "t": 5.25, "w": 640, "h": 360, "persons": [{"id": 3, "label": "P1", "box": [10, 21, 100, 200], "selected": False}]}
    assert live.overlay.tracks_message(after_t=5.25) is None
    a, b = L.Viewer(None), L.Viewer(None)
    live.video.viewers |= {a, b}
    live.video.pause(b, True)
    live.video.publish_tracks(json.dumps(msg))
    assert json.loads(a.tracks)["t"] == 5.25 and b.tracks is None


def test_c76_the_tracks_relay_thread_sends_to_the_viewers():
    res = {"t": 1.0, "w": 64, "h": 48, "persons": []}
    system = make_system()
    system.loop.tracks = SimpleNamespace(latest=lambda: res, trail_since=lambda t: [])
    live = L.Live(system, KEY, None)
    live.aio = Now()
    v = L.Viewer(None)
    live.video.viewers.add(v)
    live.ensure_tracks_relay()
    try:
        assert wait_for(lambda: v.tracks is not None) and json.loads(v.tracks)["type"] == "tracks"
        v.tracks = None
        time.sleep(0.3)
        assert v.tracks is None      # the same result is not sent again
        res["t"] = 1.0625
        assert wait_for(lambda: v.tracks is not None)
    finally:
        live.tracks_stop.set()


def test_c86_a_paused_viewer_gets_no_frames_and_the_newest_one_when_it_resumes(served):
    _system, c = served
    live = c.app.state.live
    with c.websocket_connect(L.VIDEO_PATH, headers={"X-LV-Key": KEY}) as v:
        assert wait_for(lambda: len(live.video.viewers) == 1)
        (viewer,) = live.video.viewers
        v.send_text(json.dumps({"type": "vpause", "on": True}))
        assert wait_for(lambda: viewer.paused)
        live.video.publish({"seq": 1, "w": 64, "h": 48, "t_capture_ms": 1.0}, jpeg(1), 1.0)
        assert viewer.slot is None and viewer.sent == 0
        v.send_text(json.dumps({"type": "vpause", "on": False}))
        data = v.receive_bytes()
        n = int.from_bytes(data[:4], "big")
        assert json.loads(data[4:4 + n])["seq"] == 1 and not viewer.paused


def test_c84_an_alert_ack_reaches_every_page(served):
    _system, c = served
    live = c.app.state.live
    live.alerts["a1"] = {"id": "a1", "rule": "waving"}
    with c.websocket_connect("/ws/events", headers={"X-LV-Key": KEY}) as dash, c.websocket_connect("/ws/cam", headers={"X-LV-Key": KEY}) as cam:
        hello(cam, "phone", "tab-ack")
        drain_until(cam, lambda m: m["type"] == "active")
        assert c.post("/api/alerts/a1/ack", headers={"X-LV-Key": KEY}).json() == {"acked": "a1"}
        ev = drain_until(dash, lambda m: m["type"] == "event" and m["event"]["type"] == "alert_ack", limit=40)["event"]
        assert ev["id"] == "a1" and live.alerts["a1"]["acked"] is True
        assert drain_until(cam, lambda m: m["type"] == "alert_ack", limit=40)["id"] == "a1"
    assert c.post("/api/alerts/nope/ack", headers={"X-LV-Key": KEY}).status_code == 404
    assert c.post("/api/alerts/a1/ack", headers={"X-LV-Key": KEY, "Origin": "https://x.modal.run"}).status_code == 403
    assert c.post("/api/alerts/a1/ack").status_code == 401


def test_c29_instructions_have_a_length_limit_and_a_queue_limit(served):
    import queue as Q
    system, c = served
    h = {"X-LV-Key": KEY}
    r = c.post("/api/instruct", json={"text": "a" * 501}, headers=h)
    assert r.status_code == 400 and r.json()["detail"] == "Instruction too long (500 characters)"
    assert c.post("/api/instruct", json={"text": "tell me when someone " + "x" * 470}, headers=h).status_code == 200
    system.loop.q = Q.Queue()
    for i in range(L.INSTRUCT_QUEUE):
        system.loop.q.put(i)
    r = c.post("/api/instruct", json={"text": "tell me when someone sits"}, headers=h)
    assert r.status_code == 429 and r.json()["detail"] == "Still applying your earlier instructions."


def test_c30_what_the_user_said_is_not_in_the_log():
    from secondlook.watch.events import format_event
    secret = "Tell me if the person brings a chair and sits on it"
    lines = [format_event({"type": "instruction", "t": 1.0, "text": secret, "mode": "add", "labels": ["sits"], "plan_s": 0.1, "delay_s": 0.2}),
             format_event({"type": "plan_error", "t": 1.0, "text": secret, "error": f"bad: {secret}"}),
             format_event({"type": "memory_answer", "t": 1.0, "question": secret, "answer": "P1 sat at 14:02.", "n": 1})]
    assert all(secret not in x and "chair" not in x and "sat at" not in x for x in lines)
    assert f"<{len(secret)} chars #" in lines[0] and "PLAN REJECTED" in lines[1] and "MEMORY ANSWER" in lines[2]


def test_c23_the_routes_run_on_one_executor_started_at_start_up(served):
    """C-23: the executor's threads are all running once the app started (none is started on the event loop later, and none is dropped
    when idle); a blocking route runs on one of them; the pages and scripts are served from memory."""
    system, c = served
    live = c.app.state.live
    assert len(live.pool._threads) == L.WORKERS
    seen = []
    live_submit = system.loop.submit
    system.loop.submit = lambda text: (seen.append(threading.current_thread().name), live_submit(text))[1]
    assert c.post("/api/instruct", json={"text": "tell me when someone waves"}, headers={"X-LV-Key": KEY}).status_code == 200
    assert seen and seen[0].startswith("lv-work") and len(live.pool._threads) == L.WORKERS
    r = c.get("/static/tokens.css", headers={"X-LV-Key": KEY})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")
    assert c.get("/static/../live_server.py", headers={"X-LV-Key": KEY}).status_code == 404
    assert c.get("/static/nope.js", headers={"X-LV-Key": KEY}).status_code == 404
    assert c.get("/dash.js", headers={"X-LV-Key": KEY}).headers["content-type"].startswith("text/javascript")
