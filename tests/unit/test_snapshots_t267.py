"""T267 (I2, C3 and C4 of docs/ARCH_V2_T264.md): the readers of the live server (state, status, overlay, tracks relay) never wait
for a producer's lock, and an event reaches the sockets before any file write while the history still gets every event in order."""
import sqlite3
import threading
import time

import pytest

from secondlook.watch import focus as F
from secondlook.watch import live_server as L
from secondlook.watch.build import FanoutHub
from secondlook.watch.history import HistoryStore
from secondlook.watch.ingest import PushSource
from secondlook.watch.loop import FrameBuffer, WatchCfg
from secondlook.watch.plan import WatchItem

HOLD_S = 1.0
FAST_S = 0.05


class Tracks:
    """A tracker result with two people (ids 7 and 9)."""

    def __init__(self) -> None:
        self.res = {"t": 5.0, "w": 640, "h": 480, "persons": [{"id": 7, "box": [10, 10, 100, 200]}, {"id": 9, "box": [300, 10, 400, 200]}]}

    def latest(self) -> dict:
        return {**self.res, "persons": list(self.res["persons"])}

    def trail_since(self, t: float) -> list:
        return [(self.res["t"], self.res["persons"])] if self.res["t"] > t else []


class Loop:
    """What the live server reads of a WatchLoop; `state()` does what WatchLoop.state does with the producers (its own lock around a
    copy, the tracker's newest result, the focus keeper's state)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items = [WatchItem("waving", "Is someone waving?")]
        self.tracks = Tracks()
        self.focus = F.SessionPeople(self.tracks, log=lambda *a, **k: None)
        self.memory = None
        self.cfg = WatchCfg()
        self.t0 = 0.0
        self.emit = lambda ev: None

    def _rel(self) -> float:
        return 6.0

    def state(self) -> dict:
        with self.lock:
            watch = [{"label": w.label, "question": w.question} for w in self.items]
        return {"tracks": self.tracks.latest(), "focus": self.focus.state(), "t": self._rel(), "watch": watch, "windows": []}


def system(hub=None):
    from types import SimpleNamespace
    loop = Loop()
    return SimpleNamespace(loop=loop, hub=hub or FanoutHub(None), buffer=FrameBuffer(), ingest=SimpleNamespace(src=PushSource()),
                           people=loop.focus)


class Page:
    """A dashboard connection: records what it is sent."""

    def __init__(self, log: list, lock: threading.Lock) -> None:
        self.log, self.lock = log, lock
        self.touched, self.sound_locked = 0.0, False

    def send(self, msg) -> None:
        with self.lock:
            self.log.append(("socket", L.Conn._text(msg)))


class SyncLoop:
    """An event loop stand-in that runs a handed-over call at once (in the emitting thread)."""

    def call_soon_threadsafe(self, fn, *args) -> None:
        fn(*args)


def hold(lock, seconds: float) -> threading.Thread:
    """Another thread takes `lock` and keeps it for `seconds` (a SAM step, a relink, a reset, an overlay build)."""
    taken = threading.Event()

    def run() -> None:
        with lock:
            taken.set()
            time.sleep(seconds)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    assert taken.wait(2.0)
    return th


def timed(fn) -> tuple[float, object]:
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


@pytest.mark.parametrize("which", ["focus", "labels", "board"])
def test_build_state_returns_within_50_ms_while_a_producer_holds_its_lock_for_1_s(which):
    """C3 (W36, W39, W40): a producer holds its lock for 1 s; `build_state`, `status`, the overlay build and the tracks relay's message
    each come back within 50 ms, from the snapshot of the producer's last step (P1 bound to track 7 stays visible)."""
    sysm = system()
    live = L.Live(sysm, "k", None)
    try:
        sysm.loop.focus.select_id(7)
        live.build_state()      # warm: the labels P1/P2 are given, the JSON encoder is loaded
        lock = {"focus": sysm.loop.focus._lock, "labels": live.labels._lock, "board": live.board._lock}[which]
        th = hold(lock, HOLD_S)
        t0 = time.perf_counter()
        took, enc = timed(live.build_state)
        took_status, st = timed(live.status)
        took_overlay, ov = timed(lambda: live.overlay.build(force=True))
        took_tracks, tm = timed(lambda: live.overlay.tracks_message(None))
        took_event, _ = timed(lambda: live.on_event({"type": "person_check", "t": 5.0, "rule": "waving", "person": "P1", "p_yes": 0.4}))
        still_held = time.perf_counter() - t0 < HOLD_S
        th.join()
        assert still_held, "the reads ran after the producer let go: the test proves nothing"
        assert took < FAST_S, f"build_state took {took * 1000:.0f} ms while the {which} lock was held"
        for name, s in (("status", took_status), ("overlay", took_overlay), ("tracks", took_tracks), ("on_event", took_event)):
            assert s < FAST_S, f"{name} took {s * 1000:.0f} ms while the {which} lock was held"
        state = enc.msg["state"]
        assert state["focus"]["people"] == [{"label": "P1", "track_id": 7, "lost": False}]
        assert {p["id"]: p["label"] for p in state["tracks"]["persons"]}[7] == "P1"
        assert st["people"] == 1
        assert {t["id"]: t["selected"] for t in ov["tracks"]} == {7: True, 9: False}
        assert {p["id"]: p["label"] for p in tm["persons"]}[7] == "P1"
    finally:
        live.labels.stop()


def test_a_step_publishes_its_snapshot_and_a_reader_sees_the_last_one_while_the_next_step_runs():
    """C3: a reader during a step sees the bindings of the step before (staleness of one publish), and the new ones after it."""
    loop = Loop()
    people = loop.focus
    people.select_id(7)
    assert people.active() == {"P1": 7}      # no step running: made now (and published)
    v1 = people.view
    with people._lock:      # a step in progress: the binding changes, nothing is published yet
        people.bound["P1"] = 9
        got = []
        th = threading.Thread(target=lambda: got.append(people.active()))
        th.start()
        th.join(1.0)
        assert got == [{"P1": 7}] and people.view is v1
        people._publish()
    assert people.active() == {"P1": 9} and people.view is not v1
    with pytest.raises(TypeError):
        people.view.active["P2"] = 3      # the snapshot is read-only


def test_annotate_does_not_wait_for_the_stable_labels_lock():
    """C3 (W40): the stable labels hold their lock across the OSNet embedding; a reader that would adopt a selected person's label
    skips the adoption instead of waiting (the box has no name for that moment) and the next reader adopts it."""
    loop = Loop()
    labels = L.PersonLabels(loop)

    class Stable:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self.of_track: dict[int, str] = {9: "P2"}

        def adopt(self, tid: int, label: str) -> None:
            with self._lock:
                self.of_track[tid] = label
    labels.stable = stable = Stable()
    labels.of_track = stable.of_track
    loop.focus.bound["P1"] = 7      # selected, not yet adopted by the stable labels
    th = hold(stable._lock, HOLD_S)
    took, res = timed(lambda: labels.annotate(loop.tracks.latest()))
    th.join()
    assert took < FAST_S and {p["id"]: p["label"] for p in res["persons"]} == {7: None, 9: "P2"}
    assert {p["id"]: p["label"] for p in labels.annotate(loop.tracks.latest())["persons"]} == {7: "P1", 9: "P2"}


def history_system(tmp_path, order: list, lock: threading.Lock):
    """A live server and a history store on one loop, as create_live_app and the deployed app wire them; every socket send, history
    row write and hub line is put in `order`."""
    lines = []

    def out(line: str) -> None:
        with lock:
            order.append(("hub-line", line))
        lines.append(line)
    hub = FanoutHub(out, tmp_path / "events.jsonl")
    sysm = system(hub)
    loop = sysm.loop
    loop.emit = hub

    class Store(HistoryStore):
        def _write_batch(self, db, batch):
            with lock:
                order.extend(("history", kind, payload) for kind, payload in batch if kind != "stats")
            super()._write_batch(db, batch)

    store = Store(tmp_path / "hist", keep_days=30, stats_every_s=3600.0, commit_every_s=3600.0)
    store.attach(hub, sysm.buffer, loop)
    live = L.Live(sysm, "k", store)
    live.aio = SyncLoop()
    live.dashboards.add(Page(order, lock))
    return sysm, live, store, hub


def test_every_emitted_event_reaches_the_history_in_order(tmp_path):
    """C4: 30 alerts, checks and sentences from two emitting threads (watch loop and confirm): the history has every alert and every
    check, each thread's in the order it emitted them; the hub's JSONL file and ring have every event."""
    order: list = []
    sysm, live, store, hub = history_system(tmp_path, order, threading.Lock())
    try:
        emitted = {"a": [], "b": []}

        def emit_many(name: str) -> None:
            for i in range(15):
                t = float(i) + (0.5 if name == "b" else 0.0)
                if i % 3 == 0:
                    ev = {"type": "alert", "t": t, "label": "waving", "p_yes": 0.9, "sentence": None, "t_emit": t + 0.1, "t_window_end": t}
                elif i % 3 == 1:
                    ev = {"type": "person_check", "t": t, "rule": "waving", "person": "P1", "p_yes": 0.3 + i / 100 + (0.005 if name == "b" else 0.0)}
                else:      # the sentence of this thread's alert two events back (same rule, same t)
                    ev = {"type": "alert_sentence", "t": t - 2.0, "labels": ["waving"], "sentence": f"s{name}{i}"}
                emitted[name].append(ev)
                sysm.loop.emit(ev)
        threads = [threading.Thread(target=emit_many, args=(n,)) for n in emitted]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        store.flush()
        hub.flush()
        db = sqlite3.connect(store.db_path)
        alerts = [r[0] for r in db.execute("SELECT t FROM alerts ORDER BY rowid")]
        checks = [r[0] for r in db.execute("SELECT p FROM checks ORDER BY rowid")]
        sentences = {r[0] for r in db.execute("SELECT sentence FROM alerts WHERE sentence IS NOT NULL")}
        db.close()
        for name, evs in emitted.items():
            assert [x for x in alerts if (x % 1 == 0.5) == (name == "b")] == [e["t"] for e in evs if e["type"] == "alert"]
            own = [e["p_yes"] for e in evs if e["type"] == "person_check"]
            assert [x for x in checks if x in own] == own
        assert len(alerts) == 10 and len(checks) == 10
        assert sentences == {e["sentence"] for evs in emitted.values() for e in evs if e["type"] == "alert_sentence"}
        assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 30 and len(hub.recent()) == 30
        assert all(e.get("id", "").startswith(store.session_id) for evs in emitted.values() for e in evs if e["type"] == "alert")
    finally:
        store.close()
        hub.close()
        live.labels.stop()


def test_the_socket_send_happens_before_the_history_write_and_the_hub_lines(tmp_path):
    """C4 (W41): an alert is sent to the dashboard (with the history's id, its thumbnail path) before the history writes its row and
    before the hub writes its stdout and JSONL lines; the emitting thread itself does no file write."""
    order: list = []
    lock = threading.Lock()
    sysm, live, store, hub = history_system(tmp_path, order, lock)
    try:
        writer_threads = set()
        orig_write = hub._write_now

        def write_now(ev):
            writer_threads.add(threading.current_thread().name)
            orig_write(ev)
        hub._write_now = write_now
        sysm.loop.emit({"type": "alert", "t": 3.0, "label": "waving", "p_yes": 0.93, "t_emit": 3.4, "t_window_end": 3.0})
        store.flush()
        hub.flush()
        kinds = [o[0] for o in order]
        assert kinds.index("socket") < kinds.index("history") and kinds.index("socket") < kinds.index("hub-line")
        sent = next(o[1] for o in order if o[0] == "socket")
        written = next(o for o in order if o[0] == "history" and o[1] == "alert")
        aid = written[2][0][0]
        assert f'"id": "{aid}"' in sent and f"/api/history/alerts/{aid}/thumb.jpg" in sent
        assert writer_threads == {"hub-log"}
    finally:
        store.close()
        hub.close()
        live.labels.stop()
