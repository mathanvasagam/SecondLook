"""T77: person focus: selection, lost, scoped rules, the outline on Qwen's frames, the web mapping. No model."""
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_watch import FakeClock, Stub, js

from secondlook.watch import focus as F
from secondlook.watch import web
from secondlook.watch.loop import WatchCfg, WatchLoop
from secondlook.watch.reid import MemoryService

W, H = 320, 180


def person(i, box):
    return {"id": i, "box": list(map(float, box)), "conf": 0.9}


class Tracks:
    """Stand-in TrackRunner: `frames` = [(t, persons)]; only results with t <= clock.now() exist."""

    def __init__(self, clock, frames):
        self.clock, self.frames = clock, frames

    def _seen(self):
        return [(t, p) for t, p in self.frames if t <= self.clock.now()]

    def latest(self):
        s = self._seen()
        return {"t": s[-1][0] if s else None, "w": W, "h": H, "persons": list(s[-1][1]) if s else []}

    def persons(self):
        return self.latest()["persons"]

    def trail_since(self, t):
        return [(tt, pp) for tt, pp in self._seen() if tt > t]


def static(clock, persons, t=100.0):
    return Tracks(clock, [(t, persons)])


# ---------------------------------------------------------------------------------------------- selection
def test_click_smallest_box_wins():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(1, (0, 0, 200, 180)), person(2, (50, 40, 100, 120))]))
    assert sp.select_click(None, 60, 60) == "P1"
    assert sp.bound == {"P1": 2}
    assert sp.select_click(None, 60, 60) == "P1"          # the same track again is the same label
    assert sp.select_click(None, 10, 10) == "P2" and sp.bound["P2"] == 1


def test_click_ambiguous_or_empty_is_refused():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(1, (0, 0, 100, 100)), person(2, (10, 0, 110, 100))]))
    with pytest.raises(F.FocusError, match="ambiguous"):
        sp.select_click(None, 50, 50)
    with pytest.raises(F.FocusError, match="no person"):
        sp.select_click(None, 300, 170)
    assert sp.bound == {}


def test_box_best_iou_and_threshold():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(1, (0, 0, 100, 100)), person(2, (150, 0, 250, 100))]))
    assert sp.select_box(None, 155, 5, 245, 105) == "P1" and sp.bound["P1"] == 2
    assert sp.select_box(None, 100, 100, 0, 0) == "P2" and sp.bound["P2"] == 1      # corners in any order
    assert sp.select_box(None, 90, 90, 300, 180) == "P3" and sp.bound["P3"] == F.NO_TRACK    # T93 sb1: no error, untracked


def test_select_id_checks_visibility():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(5, (0, 0, 10, 10))]))
    with pytest.raises(F.FocusError, match="not visible"):
        sp.select_id(6)
    assert sp.select_id(5) == "P1"
    assert sp.select_id(9, check=False) == "P2"


def test_click_uses_the_frame_the_user_saw():
    clk = FakeClock()
    clk.t = 110.0
    tr = Tracks(clk, [(100.0, [person(1, (0, 0, 50, 50))]), (109.0, [person(2, (0, 0, 50, 50))])])
    sp = F.SessionPeople(tr)
    assert sp.select_click(100.2, 10, 10) == "P1" and sp.bound["P1"] == 1      # clicked on the older frame
    assert sp.select_click(None, 10, 10) == "P2" and sp.bound["P2"] == 2


# ---------------------------------------------------------------------------------------------- lost
def test_lost_after_gap_then_found_never_rebinds():
    clk = FakeClock()
    frames = [(100.0 + 0.25 * i, [person(7, (10, 10, 60, 100))]) for i in range(17)]            # 100 .. 104
    frames += [(104.0 + 0.25 * i, [person(8, (200, 10, 250, 100))]) for i in range(1, 29)]          # 104.25 .. 111: only id 8
    frames += [(111.25, [person(7, (10, 10, 60, 100))])]
    tr = Tracks(clk, frames)
    clk.t = 100.5
    sp = F.SessionPeople(tr, lost_s=3.0)
    assert sp.select_id(7) == "P1"
    assert sp.sync() == []
    clk.t = 106.0                                    # last seen at 104.0: 2 s ago from the newest result (106.0)
    assert sp.sync() == [] and sp.active() == {"P1": 7}
    clk.t = 107.5                                    # 3.5 s without id 7
    assert sp.sync() == [("lost", "P1")] and sp.active() == {}
    assert sp.sync() == []                           # reported once
    assert sp.bound == {"P1": 7}                     # id 8 never takes over
    clk.t = 111.3
    assert sp.sync() == [("found", "P1")] and sp.active() == {"P1": 7}


def test_bound_before_first_frame_gets_grace():
    clk = FakeClock()
    clk.t = 90.0
    tr = Tracks(clk, [(100.0, [person(1, (0, 0, 9, 9))])])
    sp = F.SessionPeople(tr, lost_s=3.0)
    sp.select_id(42, check=False)
    assert sp.sync() == []
    clk.t = 100.0
    assert sp.sync() == []
    clk.t = 100.0
    tr.frames.append((104.0, [person(1, (0, 0, 9, 9))]))
    clk.t = 104.0
    assert sp.sync() == [("lost", "P1")]


# ---------------------------------------------------------------------------------------------- text
@pytest.mark.parametrize("text, want", [
    ("tell me when someone opens the door", ("everyone", "tell me when someone opens the door")),
    ("P1: tell me when someone opens the door", ("P1", "tell me when someone opens the door")),
    ("p2: opens the door", ("P2", "tell me when the person opens the door")),
    ("person 1 opens the door", ("P1", "person 1 opens the door".replace("person 1", "the person"))),
    ("tell me when P3 drinks", ("P3", "tell me when the person drinks")),
    ("the selected person: drinks", ("P4", "tell me when the person drinks")),
])
def test_split_scope(text, want):
    assert F.split_scope(text, "P4") == want


def test_selected_person_needs_a_selection():
    with pytest.raises(F.FocusError):
        F.split_scope("the selected person drinks", None)


def test_scoped_question():
    assert F.scoped_question("P1", "Is a person opening the door?") == "Is person P1 (outlined) opening the door?"
    assert F.scoped_question("P2", "Is someone drinking?") == "Is person P2 (outlined) drinking?"
    assert F.scoped_question("P1", "Is the kettle boiling?") == "Looking at person P1 (outlined): Is the kettle boiling?"


# ---------------------------------------------------------------------------------------------- the outline
def jpeg(color=(30, 30, 30)):
    img = np.full((H, W, 3), color, np.uint8)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def decode(j):
    return cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)


def test_outline_at_the_box_of_each_frame_time():
    clk = FakeClock()
    clk.t = 110.0
    tr = Tracks(clk, [(100.0, [person(7, (20, 40, 80, 150))]), (101.0, [person(7, (120, 40, 180, 150))])])
    sp = F.SessionPeople(tr)
    sp.select_id(7, check=False)
    out = sp.mark([jpeg(), jpeg()], [100.05, 100.95])
    red = np.array(F.COLORS[0])
    a, b = decode(out[0]), decode(out[1])
    assert np.abs(a[100, 20].astype(int) - red).max() < 40 and np.abs(b[100, 120].astype(int) - red).max() < 40
    assert np.abs(a[100, 120].astype(int) - 30).max() < 12 and np.abs(b[100, 20].astype(int) - 30).max() < 12
    assert np.abs(a[100, 50].astype(int) - 30).max() < 12          # the inside of the box is untouched (hands visible)
    assert np.abs(a[100, 80].astype(int) - red).max() < 40


def test_mark_without_box_near_the_time_draws_nothing_and_unbound_is_unchanged():
    clk = FakeClock()
    clk.t = 110.0
    tr = Tracks(clk, [(100.0, [person(7, (20, 40, 80, 150))])])
    sp = F.SessionPeople(tr)
    j = jpeg()
    assert sp.mark([j], [100.0]) == [j]                              # nobody selected: the very same bytes
    sp.select_id(7, check=False)
    assert np.abs(decode(sp.mark([j], [105.0])[0]).astype(int) - 30).max() < 12
    assert sp.mark([b"not a jpeg"], [100.0]) is None


# ---------------------------------------------------------------------------------------------- the loop
class Rec(Stub):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seen = []

    def score_yes(self, frames, q):
        self.seen.append((q, list(frames)))
        return super().score_yes(frames, q)


class JBuf:
    def __init__(self):
        self.j = jpeg()

    def pick(self, times):
        return [self.j] * len(times)

    def latest(self):
        return self.j


PLANS = {
    "tell me when someone opens the door": js("replace", [("door", "Is someone opening a door?")]),
    "tell me when someone drinks": js("add", [("drinking", "Is someone drinking?")]),
    "also tell me when someone drinks": js("add", [("drinking", "Is someone drinking?")]),
    "P1: also tell me when someone drinks": js("add", [("drinking", "Is someone drinking?")]),
}


def build(tracks_frames, people=True, yes=lambda q, k: 0.9, lost_s=3.0):
    clk = FakeClock()
    tr = Tracks(clk, tracks_frames(clk) if callable(tracks_frames) else tracks_frames)
    st = Rec(clk, PLANS, yes=yes)
    ev: list = []
    sp = F.SessionPeople(tr, lost_s=lost_s) if people else None
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr if people else None, focus=sp)
    return clk, st, ev, loop, sp


def steady(t0=100.0, t1=130.0, i=7):
    n = int((t1 - t0) / 0.25)
    return [(t0 + 0.25 * k, [person(i, (20, 40, 80, 150))]) for k in range(n)]


def test_no_selection_output_identical():
    runs = []
    for people in (False, True):
        _clk, st, ev, loop, _ = build(steady(), people=people, yes=lambda q, k: 0.9 if 3 <= k <= 6 else 0.1)
        loop.submit("tell me when someone opens the door")
        loop.run(until_s=14.0)
        runs.append((ev, st.seen))
    assert any(e["type"] == "alert" for e in runs[0][0])
    assert runs[0][0] == runs[1][0]
    assert runs[0][1] == runs[1][1]                                   # same questions, byte-identical frames


def test_scoped_rule_sees_marked_frames_and_alert_carries_person():
    _clk, st, ev, loop, sp = build(steady(), yes=lambda q, k: 0.9 if 3 <= k <= 6 else 0.1)
    sp.select_id(7, check=False)
    loop.submit("P1: tell me when someone opens the door")
    loop.run(until_s=14.0)
    ins = next(e for e in ev if e["type"] == "instruction")
    assert ins["scope"] == "P1" and ins["labels"] == ["door (P1)"]
    assert ins["questions"]["door (P1)"] == "Is person P1 (outlined) opening a door?"
    q, frames = st.seen[0]
    assert q == "Is person P1 (outlined) opening a door?"
    assert frames[0] != JBuf().j and np.abs(decode(frames[0]).astype(int) - 30).max() > 100     # outline drawn
    al = [e for e in ev if e["type"] == "alert"]
    assert al and all(e["person"] == "P1" and e["track_id"] == 7 for e in al)


def test_one_frame_set_for_every_question_when_a_person_is_selected():
    _clk, st, ev, loop, sp = build(steady())
    sp.select_id(7, check=False)
    calls = []
    orig = sp.mark
    sp.mark = lambda fr, ts: (calls.append(ts[-1]), orig(fr, ts))[1]
    loop.submit("tell me when someone opens the door")
    loop.submit("P1: also tell me when someone drinks")
    loop.run(until_s=10.0)
    by_q = {}
    for q, fr in st.seen:
        by_q.setdefault(q, fr)
    assert by_q["Is someone opening a door?"] == by_q["Is person P1 (outlined) drinking?"] != [JBuf().j] * 8
    assert calls and len(calls) == len({round(c) for c in calls})     # mark() ran once per window, not once per question
    labels = next(e for e in ev if e["type"] == "instruction" and e.get("scope"))["labels"]
    assert labels == ["door", "drinking (P1)"]


def test_lost_person_pauses_scoped_rules_only():
    def frames(clk):
        out = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(33)]
        out += [(108.0 + 0.25 * k, [person(9, (200, 40, 260, 150))]) for k in range(1, 80)]
        return out
    _clk, st, ev, loop, sp = build(frames)
    sp.select_id(7, check=False)
    loop.submit("tell me when someone opens the door")
    loop.submit("P1: also tell me when someone drinks")
    loop.run(until_s=22.0)
    lost = [e for e in ev if e["type"] == "person_lost"]
    assert len(lost) == 1 and lost[0]["person"] == "P1" and lost[0]["track_id"] == 7
    t_lost = lost[0]["t"]
    scoped_alerts = [e for e in ev if e["type"] == "alert" and e.get("person") == "P1"]
    assert scoped_alerts and all(e["t"] < t_lost for e in scoped_alerts)          # none after LOST
    every = [q for q, _ in st.seen if q == "Is someone opening a door?"]
    assert len(every) == len(loop.windows)                           # the Everyone rule is asked in every window
    after = [w for w in loop.windows if w["end"] >= t_lost]
    assert after and all(w["questions"] == 1 for w in after)         # only the Everyone question after LOST
    assert any(w["questions"] == 2 for w in loop.windows if w["end"] < t_lost)
    assert sp.bound == {"P1": 7}


def test_unknown_person_is_a_plan_error():
    _clk, _st, ev, loop, _sp = build(steady())
    loop.submit("P2: tell me when someone drinks")
    loop.run(until_s=3.0)
    assert [e["type"] for e in ev] == ["plan_error"] and "P2 is not selected" in ev[0]["error"]


# ---------------------------------------------------------------------------------------------- the web page
class Hub:
    def recent(self):
        return []


def client(persons):
    _clk, _st, _ev, loop, sp = build([(100.0, persons)])
    return TestClient(web.create_app(loop, Hub(), JBuf())), sp


def test_web_click_in_display_pixels_maps_to_source():
    c, _sp = client([person(1, (200, 100, 300, 170))])          # frame is 320x180, shown at 160x90: half size
    r = c.post("/api/focus/select", json={"x": 125, "y": 60, "disp_w": 160, "disp_h": 90})
    assert r.status_code == 200 and r.json() == {"person": "P1", "track_id": 1}
    r = c.post("/api/focus/select", json={"x": 10, "y": 10, "disp_w": 160, "disp_h": 90})
    assert r.status_code == 400 and "no person" in r.json()["detail"]


def test_web_box_and_id_and_source_coordinates():
    c, _sp = client([person(1, (200, 100, 300, 170)), person(2, (10, 10, 60, 90))])
    r = c.post("/api/focus/select", json={"box": [95, 45, 155, 90], "disp_w": 160, "disp_h": 90})
    assert r.json()["track_id"] == 1
    r = c.post("/api/focus/select", json={"x": 30, "y": 50})                    # no display size: already source pixels
    assert r.json() == {"person": "P2", "track_id": 2}
    assert c.post("/api/focus/select", json={"id": 2}).json()["person"] == "P2"
    assert c.post("/api/focus/select", json={"id": 99}).status_code == 400
    assert c.post("/api/focus/select", json={}).status_code == 400


def test_web_select_needs_track_and_state_lists_people():
    _clk, _st, _ev, loop, _sp = build(steady(), people=False)
    assert TestClient(web.create_app(loop, Hub(), JBuf())).post("/api/focus/select", json={"x": 1, "y": 1}).status_code == 400
    c, _sp = client([person(1, (0, 0, 50, 50))])
    c.post("/api/focus/select", json={"x": 5, "y": 5})
    s = c.get("/api/state").json()
    assert s["focus"]["people"] == [{"label": "P1", "track_id": 1, "lost": False}]


# ---------------------------------------------------------------------------------------------- follow-up 1
def test_replace_touches_only_its_own_scope():
    PLANS["tell me when someone closes the door"] = js("replace", [("shut", "Is someone closing a door?")])
    _clk, _st, _ev, loop, sp = build(steady())
    sp.select_id(7, check=False)
    for text in ("P1: tell me when someone opens the door", "tell me when someone closes the door"):
        loop.submit(text)
        loop._apply_pending()
    assert sorted(w.label for w in loop.items) == ["door (P1)", "shut"]            # Everyone replace kept P1's rule
    loop.submit("P1: tell me when someone opens the door")
    loop._apply_pending()
    assert sorted(w.label for w in loop.items) == ["door (P1)", "shut"]            # P1 replace kept Everyone's rule
    PLANS["tell me when someone drinks"] = js("replace", [("drinking", "Is someone drinking?")])
    loop.submit("tell me when someone drinks")
    loop._apply_pending()
    assert sorted(w.label for w in loop.items) == ["door (P1)", "drinking"]


def fragment_tracks(gap=0.25, new_box=(30, 40, 90, 150), extra=()):
    """id 1 until 104.0, then (after `gap`) a new id 2 over the same place, other persons in `extra`."""
    fr = [(100.0 + 0.25 * i, [person(1, (20, 40, 80, 150))]) for i in range(17)]
    t = 104.0 + gap
    fr += [(t + 0.25 * i, [person(2, new_box), *extra]) for i in range(20)]
    return fr


def test_relink_follows_one_new_track_over_the_same_place():
    clk = FakeClock()
    tr = Tracks(clk, fragment_tracks())
    clk.t = 103.0
    sp = F.SessionPeople(tr)
    sp.select_id(1)
    sp.sync()
    clk.t = 106.0
    assert sp.sync() == [("relinked", "P1")]
    assert sp.bound == {"P1": 2} and sp.relinks["P1"] == (1, 2) and sp.active() == {"P1": 2}
    clk.t = 110.0
    assert sp.sync() == []                                                         # and it is not LOST later


def test_relink_refused_when_late_far_ambiguous_or_off():
    def run(frames, **kw):
        clk = FakeClock()
        tr = Tracks(clk, frames)
        clk.t = 103.0
        sp = F.SessionPeople(tr, **kw)
        sp.select_id(1)
        sp.sync()
        clk.t = 110.0
        return sp, sp.sync()
    sp, ch = run(fragment_tracks(gap=1.5))                                          # born 1.5 s later
    assert ch == [("lost", "P1")] and sp.bound == {"P1": 1}
    sp, ch = run(fragment_tracks(new_box=(250, 40, 310, 150)))                    # born elsewhere
    assert ch == [("lost", "P1")]
    sp, ch = run(fragment_tracks(extra=[person(3, (25, 45, 85, 150))]))           # two new tracks overlap
    assert ch == [("lost", "P1")]
    sp, ch = run(fragment_tracks(), relink="off")
    assert ch == [("lost", "P1")]


def test_relink_not_claimed_twice():
    clk = FakeClock()
    fr = [(100.0 + 0.25 * i, [person(1, (20, 40, 80, 150)), person(5, (40, 40, 100, 150))]) for i in range(17)]
    fr += [(104.25 + 0.25 * i, [person(2, (30, 40, 90, 150))]) for i in range(8)]
    tr = Tracks(clk, fr)
    clk.t = 103.0
    sp = F.SessionPeople(tr)
    sp.select_id(1)
    sp.select_id(5)
    sp.sync()
    clk.t = 106.0
    assert [c for c in sp.sync() if c[0] == "relinked"] == []                      # both would claim id 2: nobody does


def test_loop_emits_relinked_and_times_focus_work_per_window(tmp_path):
    fr = [(100.0 + 0.25 * i, [person(1, (20, 40, 80, 150))]) for i in range(24)]
    fr += [(106.0 + 0.25 * i, [person(2, (30, 40, 90, 150))]) for i in range(60)]
    _clk, _st, ev, loop, sp = build(fr)
    sp.select_id(1, check=False)
    loop.focus_dump = str(tmp_path)
    loop.submit("P1: tell me when someone opens the door")
    loop.run(until_s=16.0)
    rl = [e for e in ev if e["type"] == "person_relinked"]
    assert len(rl) == 1 and rl[0]["from_track_id"] == 1 and rl[0]["track_id"] == 2
    assert not [e for e in ev if e["type"] == "person_lost"]
    assert all("focus_ms" in w for w in loop.windows) and max(w["focus_ms"] for w in loop.windows) < 500
    sheets = sorted(tmp_path.glob("window_*.jpg"))
    assert sheets and cv2.imread(str(sheets[0])) is not None


def test_marker_does_not_touch_the_source_jpeg_list():
    clk = FakeClock()
    tr = Tracks(clk, steady())
    sp = F.SessionPeople(tr, lost_s=3.0)
    sp.select_id(7, check=False)
    sp.sync()
    src = [JBuf().j] * 3
    keep = list(src)
    out = sp.mark(src, [105.0, 105.5, 106.0])
    assert src == keep and out is not src


def test_stop_server_and_runner_join_threads():
    import threading
    import time

    from secondlook.watch import web
    from secondlook.watch.track import TrackRunner

    class T:
        def update(self, t, frame):
            return []

    class B:
        def last_time(self):
            return None

        def latest(self):
            return None

    r = TrackRunner(T(), B(), FakeClock()).start()
    r.stop()
    assert not r.thread.is_alive()

    class S:
        should_exit = False
    s = S()
    s.thread = threading.Thread(target=lambda: time.sleep(0.05))
    s.thread.start()
    web.stop_server(s)
    assert s.should_exit and not s.thread.is_alive()


def test_shared_frame_is_byte_identical_across_windows_and_matches_plain_quality():
    """T79: a frame two consecutive windows both contain gets the same marked bytes; the marked JPEG has the size of the
    plain one and the plain frames' quality (90), not a new one."""
    clk = FakeClock()
    tr = Tracks(clk, steady())
    sp = F.SessionPeople(tr, lost_s=3.0)
    sp.select_id(7, check=False)
    sp.sync()
    f = [jpeg((10, 20, 30)), jpeg((40, 50, 60)), jpeg((70, 80, 90))]
    a = sp.mark(f[:2], [105.0, 105.5])
    b = sp.mark(f[1:], [105.5, 106.0])
    assert a[1] is b[0] or a[1] == b[0]
    assert decode(a[0]).shape == decode(f[0]).shape
    plain90 = cv2.imencode(".jpg", decode(f[0]), [cv2.IMWRITE_JPEG_QUALITY, F.JPEG_QUALITY])[1].tobytes()
    assert F.JPEG_QUALITY == 90 and abs(len(a[0]) - len(plain90)) < 0.5 * len(plain90) + 2000
    c = sp.mark(f[1:], [105.5, 106.0])
    assert c[0] == b[0] and c[1] == b[1]


# ---------------------------------------------------------------------------------------------- T84: SAM identity keeper
class Sam:
    """Stand-in for the WsConfirmer's focus side."""

    def __init__(self):
        self.starts, self.stops, self.latest = [], [], {}

    def focus_start(self, person, t, box, size=None):
        self.starts.append((person, t, list(box), size))

    def focus_stop(self, person):
        self.stops.append(person)

    def focus_latest(self, person):
        return self.latest.get(person)

    def put(self, person, t, box, score=0.9):
        self.latest[person] = {"t": t, "box": list(map(float, box)), "score": score, "recv": time.monotonic()}


A, B = (20, 40, 80, 150), (150, 40, 210, 150)


def swapped_tracks():
    """ids 1 (at A) and 2 (at B) until 103.0; from 103.25 the tracker swapped them: id 1 at B, id 2 at A."""
    fr = [(100.0 + 0.25 * i, [person(1, A), person(2, B)]) for i in range(13)]
    fr += [(103.25 + 0.25 * i, [person(1, B), person(2, A)]) for i in range(20)]
    return fr


def sam_people(**kw):
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, swapped_tracks()), sam=sam, sam_t0=lambda: 100.0, **kw)
    sp.select_id(1)
    return clk, sam, sp


def test_selection_sends_focus_start_with_the_tracker_box_and_loop_relative_time():
    _clk, sam, _sp = sam_people()
    assert sam.starts == [("P1", 1.0, list(map(float, A)), (W, H))]


def test_rebind_to_the_tracker_id_that_matches_the_sam_box():
    clk, sam, sp = sam_people()
    clk.t = 105.0
    sam.put("P1", 4.0, A)                                    # the person is still at A, which the tracker now calls id 2
    assert sp.sync() == [("relinked", "P1")]
    assert sp.bound == {"P1": 2} and sp.relinks["P1"] == (1, 2) and sp.relink_via["P1"] == "sam"
    assert sp.sam_summary()["relinks_via_sam"] == 1
    assert sp.sync() == []                                   # the same SAM box is not used twice


def test_no_rebind_when_sam_score_is_low_or_the_tracker_id_already_matches():
    clk, sam, sp = sam_people()
    clk.t = 105.0
    sam.put("P1", 4.0, A, score=0.2)
    assert sp.sync() == [] and sp.bound == {"P1": 1}
    sam.put("P1", 4.0, B)                                    # SAM agrees with id 1 (now at B)
    assert sp.sync() == [] and sp.bound == {"P1": 1}
    sam.put("P1", 4.0, (300, 0, 310, 10))                    # overlaps nobody enough
    assert sp.sync() == [] and sp.bound == {"P1": 1}


def test_rebind_never_takes_an_id_bound_to_another_person():
    clk, sam, sp = sam_people()
    sp.select_id(2)                                          # P2 is id 2
    clk.t = 105.0
    sam.put("P1", 4.0, A)
    assert [c for c in sp.sync() if c[0] == "relinked"] == [] and sp.bound == {"P1": 1, "P2": 2}


def test_sam_replaces_the_overlap_relink_while_it_delivers_and_the_loop_says_via_sam():
    fr = [(100.0 + 0.25 * i, [person(1, A)]) for i in range(24)]
    fr += [(106.0 + 0.25 * i, [person(2, A)]) for i in range(60)]          # id 1 vanishes, id 2 appears over the same place
    _clk, _st, ev, loop, sp = build(fr)
    sam = Sam()
    sp.sam, sp.sam_t0 = sam, (lambda: loop.t0)
    sp.select_id(1, check=False)
    sam.put("P1", 106.5 - loop.t0, A)
    loop.submit("P1: tell me when someone opens the door")
    loop.run(until_s=16.0)
    rl = [e for e in ev if e["type"] == "person_relinked"]
    assert len(rl) == 1 and rl[0]["track_id"] == 2 and rl[0].get("via") == "sam"


def test_swap_tracks_reports_a_new_id_from_the_swap_time():
    """T84 test hook: the selected person's id becomes id + 1000 from t0 + swap_s on; others are untouched."""
    class T:
        def latest(self):
            return {"t": 5.0, "persons": [{"id": 1, "box": A}, {"id": 2, "box": B}]}

        def trail_since(self, t):
            return [(1.0, [{"id": 1, "box": A}]), (5.0, [{"id": 1, "box": A}, {"id": 2, "box": B}])]

    sw = F.SwapTracks(T(), 3.0, lambda: 0.0, lambda: 1)
    tr = sw.trail_since(0)
    assert [p["id"] for p in tr[0][1]] == [1] and [p["id"] for p in tr[1][1]] == [1001, 2]
    assert [p["id"] for p in sw.latest()["persons"]] == [1001, 2]


# ---------------------------------------------------------------------------------------------- T86
def test_old_sam_box_is_matched_against_the_tracker_boxes_of_its_own_time_not_the_current_ones():
    clk, sam, sp = sam_people()
    clk.t = 108.0                                  # the tracker swapped at 103.25; now id 1 is at B
    sam.put("P1", 1.5, A)                          # SAM box of t=101.5 (age 6.5 s): id 1 was at A then
    assert sp.sync() == [] and sp.bound == {"P1": 1}      # against the CURRENT frame it would have relinked to id 2


def test_ambiguous_match_does_not_rebind():
    fr = [(100.0 + 0.25 * i, [person(1, (20, 40, 80, 150)), person(2, (22, 40, 82, 150)), person(3, (150, 40, 210, 150))])
          for i in range(20)]
    clk = FakeClock()
    clk.t = 105.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, fr), sam=sam, sam_t0=lambda: 100.0)
    sp.select_id(3)
    sam.put("P1", 2.0, (21, 40, 81, 150))          # equally close to ids 1 and 2
    assert sp.sync() == [] and sp.bound == {"P1": 3}


def test_sam_box_fills_a_tracker_gap_in_trace_and_outline_and_is_not_lost():
    fr = [(100.0 + 0.25 * i, [person(1, A)]) for i in range(5)] + [(101.25 + 0.25 * i, []) for i in range(12)]
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, fr), lost_s=1.0, sam=sam, sam_t0=lambda: 100.0)
    rows = []
    sp.trace = rows.append
    sp.select_id(1)
    sp.sync()
    clk.t = 104.0
    sam.put("P1", 3.5, (22, 42, 82, 152))
    sp.sync()
    sp.flush_trace()                       # rows are held back ~1.5 s so a late SAM box can fill their gap
    gap = [r for r in rows if r["t"] >= 103.0]
    assert gap and all(r["box_src"] == "sam" and r["box"] == [22.0, 42.0, 82.0, 152.0] for r in gap)
    assert rows[0]["box_src"] == "tracker" and "P1" not in sp.lost
    assert sp._sam_box("P1", 103.6) is not None and sp._sam_box("P1", 105.0) is None      # farther than 1 s from the box: not used


def test_seed_box_the_user_gave_goes_to_sam_not_the_tracker_box():
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, [(100.0 + 0.25 * i, [person(1, A)]) for i in range(5)]), sam=sam, sam_t0=lambda: 100.0)
    sp.select_box(100.5, 15, 35, 85, 155)
    assert sam.starts == [("P1", 0.5, [15.0, 35.0, 85.0, 155.0], (W, H))]


def test_sam_relink_off_keeps_the_binding_and_logs_the_candidate_with_both_clocks():
    clk, sam, sp = sam_people(sam_relink="off")
    clk.t = 105.0
    sam.put("P1", 4.0, A)
    assert sp.sync() == [] and sp.bound == {"P1": 1}
    d = sp.relink_log[-1]
    assert d["sam_t"] == 104.0 and d["tracker_t"] == 104.0 and d["best_id"] == 2 and d["applied"] is False
    assert d["best_iou"] == 1.0 and d["bound_iou"] == 0.0


def test_sam_relink_needs_iou_06_and_margin_025():
    clk, sam, sp = sam_people()
    clk.t = 105.0
    sam.put("P1", 4.0, (20, 40, 80, 100))          # IoU with id 2's box (at A) = 60/110 = 0.55 < 0.6
    assert sp.sync() == [] and sp.bound == {"P1": 1} and sp.relink_log[-1]["applied"] is False


def test_sam_box_matches_the_nearest_time_in_the_history_either_side():
    _clk, sam, sp = sam_people(sam_fill_s=2.0)
    sam.put("P1", 3.0, A)
    assert sp._sam_box("P1", 104.9) is not None and sp._sam_box("P1", 105.1) is None


# ---------------------------------------------------------------------------------------------- T88: SAM by default
class AutoSam(Sam):
    def __init__(self, available):
        super().__init__()
        self.available = available

    def sam_available(self):
        return self.available


def auto_people(available, **kw):
    clk = FakeClock()
    clk.t = 101.0
    sam, logs = AutoSam(available), []
    sp = F.SessionPeople(Tracks(clk, swapped_tracks()), sam=sam, sam_t0=lambda: 100.0, sam_auto=True, log=logs.append, **kw)
    return clk, sam, sp, logs


def test_auto_is_on_when_the_server_serves_sam_and_off_otherwise_with_one_log_line():
    _c, sam, sp, logs = auto_people(True)
    assert sam.starts == [] and sp.sam is sam              # nobody selected: SAM never started
    sp.select_id(1)
    assert len(sam.starts) == 1 and sp.sam is sam and len(logs) == 1
    _c, sam, sp, logs = auto_people(False)
    sp.select_id(1)
    assert sam.starts == [] and sp.sam is None and len(logs) == 1 and "off" in logs[0]
    sp.select_id(2)
    assert len(logs) == 1 and sp.sam_summary() is None


def test_overlap_relink_waits_while_sam_is_fresh_and_resumes_after_3_s(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(F.time, "monotonic", lambda: now[0])
    _clk, sam, sp, _ = auto_people(True)
    sp.select_id(1)
    sam.put("P1", 1.0, A)
    assert sp._sam_blocks_overlap()
    now[0] += 1.9
    assert sp._sam_blocks_overlap()
    now[0] += 0.6                                          # 2.5 s: between fresh and stale, still SAM's
    assert sp._sam_blocks_overlap()
    now[0] += 0.6                                          # 3.1 s without a box: the overlap relink is back
    assert not sp._sam_blocks_overlap()
    sam.put("P1", 5.0, A)
    assert sp._sam_blocks_overlap()


def test_sync_skips_the_overlap_relink_only_while_sam_is_live():
    def run(live, relink="on"):
        clk = FakeClock()
        tr = Tracks(clk, fragment_tracks())
        sam = AutoSam(True)
        clk.t = 103.0
        sp = F.SessionPeople(tr, sam=sam, sam_t0=lambda: 100.0, sam_auto=True, log=lambda m: None, sam_relink=relink)
        sp.select_id(1)
        sp.sync()
        if live:
            sam.put("P1", 3.0, (20, 40, 80, 150))
        clk.t = 106.0
        return sp.sync()
    assert run(False) == [("relinked", "P1")]              # SAM silent: the overlap relink is the fallback
    # GPU pair check: the live config runs SAM with relink off; then nothing at all moved a split person -> the overlap rule runs
    assert run(True, relink="off") == [("relinked", "P1")]


def test_explicit_sam_flags_override(monkeypatch):
    _c, _s, sp, _ = auto_people(True, sam_relink="on", sam_fill_s=0.5)
    assert sp.sam_relink == "on" and sp.sam_fill_s == 0.5


# ---------------------------------------------------------------------------------------------- T92: person memory
COLOR_A, COLOR_B = (200, 30, 30), (30, 200, 30)


class ColorEmbedder:
    """Stand-in for OSNet: the embedding is the crop's mean colour (so a person is their shirt)."""

    def __init__(self, sleep=0.0):
        self.sleep, self.threads = sleep, set()

    def embed(self, crops):
        self.threads.add(threading.current_thread().name)
        time.sleep(self.sleep)
        out = np.zeros((len(crops), 512), np.float32)
        for i, c in enumerate(crops):
            out[i, :3] = c.reshape(-1, 3).mean(axis=0)
            out[i] /= np.linalg.norm(out[i]) or 1.0
        return out


class MemTracks(Tracks):
    """Tracks with frames(): each result has a frame where every person's box is painted in that person's colour."""

    def __init__(self, clock, spec):
        super().__init__(clock, [(t, [person(i, b) for i, b, _ in ps]) for t, ps in spec])
        self.imgs = []
        for t, ps in spec:
            img = np.zeros((H, W, 3), np.uint8)
            for _i, (x1, y1, x2, y2), col in ps:
                img[int(y1):int(y2), int(x1):int(x2)] = col
            self.imgs.append((t, img))

    def recent_frames(self):
        return [(t, im) for t, im in self.imgs if t <= self.clock.now()][-12:]


def return_clip(back_color=COLOR_A, t_end=124.0):
    """P1 (id 1, colour A) at 100-106, gone to 110; a new id 5 appears at 110 (back_color); id 2 (colour B) stays all along."""
    spec = []
    k = 0
    while 100.0 + 0.25 * k <= t_end:
        t = 100.0 + 0.25 * k
        ps = [(2, (200, 20, 280, 170), COLOR_B)]
        if t <= 106.0:
            ps.append((1, (20, 20, 100, 170), COLOR_A))
        elif t >= 110.0:
            ps.append((5, (30, 20, 110, 170), back_color))
        spec.append((t, ps))
        k += 1
    return spec


def drive(svc, sp, clk, t_end):
    """Advance the fake clock by 0.25 s: the loop-side sync, then one memory pass (what the thread does)."""
    while clk.t < t_end:
        clk.t += 0.25
        sp.sync()
        svc.step()


def memory_setup(auto=False, test_answer=None, back_color=COLOR_A):
    clk = FakeClock()
    tr = MemTracks(clk, return_clip(back_color))
    sp = F.SessionPeople(tr, lost_s=3.0)
    clk.t = 100.0
    sp.select_id(1, check=False)
    ev = []
    svc = MemoryService(sp, tr, ColorEmbedder(), ev.append, auto=auto, test_answer=test_answer)
    return clk, sp, svc, ev


def test_memory_suggests_but_never_rebinds_without_a_click():
    clk, sp, svc, ev = memory_setup()
    drive(svc, sp, clk, 120.0)
    sug = [e for e in ev if e["type"] == "person_suggested"]
    assert len(sug) == 1 and sug[0]["person"] == "P1" and sug[0]["track_id"] == 5 and sug[0]["score"] > 0.9
    assert sp.bound == {"P1": 1} and "P1" in sp.lost and sp.active() == {}
    assert sp.state()["suggestion"]["track_id"] == 5
    assert not [e for e in ev if e["type"] == "person_resumed"]
    assert svc.summary()["suggestions"] == 1 and svc.summary()["accepted"] == 0 and svc.summary()["crops_embedded"] > 5


def test_memory_yes_resumes_p1():
    clk, sp, svc, ev = memory_setup()
    drive(svc, sp, clk, 120.0)
    assert svc.answer(True)["track_id"] == 5
    assert sp.bound == {"P1": 5} and sp.active() == {"P1": 5} and sp.state()["suggestion"] is None
    res = [e for e in ev if e["type"] == "person_resumed"]
    assert len(res) == 1 and res[0]["via"] == "user" and res[0]["track_id"] == 5
    drive(svc, sp, clk, 123.0)
    assert sp.active() == {"P1": 5} and svc.summary()["accepted"] == 1          # stays resumed (no lost/found flapping)
    assert svc.answer(True) is None


def test_memory_no_blocks_resuggesting_that_track():
    clk, sp, svc, ev = memory_setup()
    drive(svc, sp, clk, 120.0)
    svc.answer(False)
    assert sp.bound == {"P1": 1} and 5 in svc.rejected["P1"]
    drive(svc, sp, clk, 124.0)
    assert len([e for e in ev if e["type"] == "person_suggested"]) == 1
    assert svc.summary()["rejected"] == 1 and sp.state()["suggestion"] is None


def test_memory_stranger_is_not_suggested():
    clk, sp, svc, ev = memory_setup(back_color=COLOR_B)       # the newcomer looks like the bystander, not like P1
    drive(svc, sp, clk, 124.0)
    assert not [e for e in ev if e["type"] == "person_suggested"] and sp.bound == {"P1": 1}


def test_memory_auto_and_test_answer():
    clk, sp, svc, ev = memory_setup(auto=True)
    drive(svc, sp, clk, 120.0)
    assert sp.bound == {"P1": 5} and [e["via"] for e in ev if e["type"] == "person_resumed"] == ["auto"]
    clk, sp, svc, ev = memory_setup(test_answer="no")
    drive(svc, sp, clk, 120.0)
    assert sp.bound == {"P1": 1} and svc.summary()["suggestion_log"][0]["score"] > 0.9 and svc.summary()["rejected"] == 1
    clk, sp, svc, ev = memory_setup(test_answer="yes")
    drive(svc, sp, clk, 120.0)
    assert sp.bound == {"P1": 5}


def test_memory_resume_restores_scoped_rules_in_the_loop():
    clk = FakeClock()
    tr = MemTracks(clk, return_clip(t_end=140.0))
    st = Rec(clk, PLANS, yes=lambda q, k: 0.9)
    ev: list = []
    sp = F.SessionPeople(tr, lost_s=3.0)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp)
    clk.t = 100.0
    sp.select_id(1, check=False)
    svc = MemoryService(sp, tr, ColorEmbedder(), ev.append, test_answer="yes", t0=lambda: loop.t0)
    loop.submit("P1: tell me when someone opens the door")
    for k in range(160):
        clk.at(100.5 + k * 0.25, svc.step)
    loop.run(until_s=38.0)
    t_lost = next(e["t"] for e in ev if e["type"] == "person_lost")
    t_res = next(e["t"] for e in ev if e["type"] == "person_resumed")
    assert t_lost < t_res + 1e-9 and sp.active() == {"P1": 5}
    late = [w for w in loop.windows if w["end"] > t_res + 3.0]
    assert late and all(w["questions"] == 1 for w in late)          # P1's rule is asked again after the resume


def test_memory_thread_does_not_slow_the_loop():
    def run(slow):
        clk = FakeClock()
        tr = MemTracks(clk, return_clip(t_end=140.0))
        st = Rec(clk, PLANS, yes=lambda q, k: 0.9)
        sp = F.SessionPeople(tr, lost_s=3.0)
        loop = WatchLoop(st, clk, JBuf(), lambda e: None, WatchCfg(), tracks=tr, focus=sp)
        clk.t = 100.0
        sp.select_id(1, check=False)
        emb = ColorEmbedder(sleep=0.5)
        svc = MemoryService(sp, tr, emb, lambda e: None) if slow else None
        loop.submit("P1: tell me when someone opens the door")
        if svc:
            svc.start()
        t0 = time.perf_counter()
        loop.run(until_s=20.0)
        wall = time.perf_counter() - t0
        if svc:
            svc.stop()
        return [w["seconds"] for w in loop.windows], wall, emb

    base, _, _ = run(False)
    with_mem, wall, emb = run(True)
    assert with_mem == base
    assert wall < 0.5 and "reid-memory" in emb.threads and "MainThread" not in emb.threads


def test_memory_candidate_that_blinks_is_still_compared():
    """T92: a new track missing from every other tracker frame keeps its 1 s stay timer."""
    clk = FakeClock()
    spec = [(t, [p for p in ps if not (p[0] == 5 and round((t - 100.0) / 0.25) % 2)]) for t, ps in return_clip()]
    tr = MemTracks(clk, spec)
    sp = F.SessionPeople(tr, lost_s=3.0)
    clk.t = 100.0
    sp.select_id(1, check=False)
    ev = []
    svc = MemoryService(sp, tr, ColorEmbedder(), ev.append)
    drive(svc, sp, clk, 122.0)
    assert [e["track_id"] for e in ev if e["type"] == "person_suggested"] == [5]


# ---------------------------------------------------------------------------------------------- T93: several people
def two_people(t0=100.0, t1=130.0):
    n = int((t1 - t0) / 0.25)
    return [(t0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(n)]


def test_two_people_with_separate_rules_and_per_person_counts():
    PLANS["tell me when someone opens the door"] = js("replace", [("door", "Is someone opening a door?")])
    _clk, st, ev, loop, sp = build(two_people(), yes=lambda q, k: 0.9 if "P2" in q and 3 <= k <= 6 else 0.1)
    sp.select_id(7, check=False)
    sp.select_id(9, check=False)
    assert sp.bound == {"P1": 7, "P2": 9}
    loop.submit("P1: tell me when someone opens the door")
    loop.submit("P2: also tell me when someone drinks")
    loop.run(until_s=14.0)
    qs = {q for q, _ in st.seen}
    assert qs == {"Is person P1 (outlined) opening a door?", "Is person P2 (outlined) drinking?"}
    al = [e for e in ev if e["type"] == "alert"]
    assert al and all(e["person"] == "P2" and e["track_id"] == 9 for e in al)       # only P2's rule fired
    summ = loop.person_summary()
    assert summ["P1"]["rules"] == 1 and summ["P2"]["rules"] == 1
    assert summ["P1"]["alerts"] == 0 and summ["P2"]["alerts"] == len(al)
    assert summ["P1"]["questions"] == summ["P2"]["questions"] == len(loop.windows)
    by_q = {}
    for q, fr in st.seen:
        by_q.setdefault(q, fr)
    assert len({tuple(v) for v in by_q.values()}) == 1           # one marked frame set for both questions


def test_scoped_replace_for_p2_leaves_p1_rules():
    PLANS["tell me when someone closes the door"] = js("replace", [("shut", "Is someone closing a door?")])
    PLANS["tell me when someone opens the door"] = js("replace", [("door", "Is someone opening a door?")])
    _clk, _st, _ev, loop, sp = build(two_people())
    sp.select_id(7, check=False)
    sp.select_id(9, check=False)
    for text in ("P1: tell me when someone opens the door", "P2: tell me when someone closes the door",
                 "P2: tell me when someone opens the door"):
        loop.submit(text)
        loop._apply_pending()
    assert sorted(w.label for w in loop.items) == ["door (P1)", "door (P2)"]       # P2's replace kept P1's rule
    loop.drop_scope("P2")
    assert [w.label for w in loop.items] == ["door (P1)"]


def test_outline_tags_are_distinct_for_four_people():
    assert len(set(F.COLORS[:F.MAX_PEOPLE])) == 4
    clk = FakeClock()
    clk.t = 110.0
    boxes = [(10, 20, 60, 90), (80, 20, 130, 90), (150, 20, 200, 90), (220, 20, 270, 90)]
    tr = Tracks(clk, [(100.0, [person(i + 1, b) for i, b in enumerate(boxes)])])
    sp = F.SessionPeople(tr)
    for i in range(4):
        sp.select_id(i + 1, check=False)
    img = decode(sp.mark([jpeg()], [100.0])[0])
    cols = [tuple(int(v) for v in img[60, b[0]]) for b in boxes]       # left edge of each outline
    for c, want in zip(cols, F.COLORS, strict=False):
        assert max(abs(a - b) for a, b in zip(c, want, strict=True)) < 40
    assert len(set(cols)) == 4


def test_fifth_person_refused_and_removed_label_is_free_again():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(i, (i * 40, 0, i * 40 + 30, 90)) for i in range(1, 7)]))
    for i in range(1, 5):
        assert sp.select_id(i, check=False) == "P" + str(i)
    with pytest.raises(F.FocusError, match="at most 4"):
        sp.select_id(5, check=False)
    sp.remove("P2")
    assert sp.select_id(5, check=False) == "P2" and sp.bound == {"P1": 1, "P3": 3, "P4": 4, "P2": 5}


def test_several_focus_boxes_bind_p1_p2_in_order():
    clk = FakeClock()
    sp = F.SessionPeople(static(clk, [person(5, (0, 0, 100, 200)), person(6, (200, 0, 300, 200))]))
    sp.pending_box, sp.pending_rest = [205, 0, 305, 200], [[0, 0, 100, 200]]
    assert sp.poll_pending() and sp.bound == {"P1": 6, "P2": 5}


def test_alert_scope_note_and_web_remove():
    _clk, _st, _ev, loop, sp = build(steady(), yes=lambda q, k: 0.9)
    sp.select_id(7, check=False)
    PLANS["tell me when someone opens the door"] = js("replace", [("door", "Is someone opening a door?")])
    loop.submit("P1: tell me when someone opens the door")
    loop._apply_pending()
    assert loop._confirm_note("door (P1)") == {}                       # no confirmer: no note
    loop.confirm = object()
    assert loop._confirm_note("door (P1)")["confirm_scope"] == "scene"
    loop.confirm = None
    c = TestClient(web.create_app(loop, Hub(), JBuf()))
    assert c.post("/api/focus/remove", json={"label": "P3"}).status_code == 400
    assert c.post("/api/focus/remove", json={"label": "P1"}).json() == {"removed": "P1"}
    assert sp.bound == {} and loop.items == []


# ---------------------------------------------------------------------------------------------- T93: untracked
class Tracks2(Tracks):
    def __init__(self, frames):
        super().__init__(FakeClock(), frames)
        self.clock.t = 1e9


def test_box_on_nobody_with_sam_seeds_sam_and_takes_the_tracker_id_when_sam_matches():
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    frames = [(100.0 + 0.25 * i, [person(1, A)] if i < 4 else [person(1, A), person(2, B)]) for i in range(12)]
    sp = F.SessionPeople(Tracks(clk, frames), sam=sam, sam_t0=lambda: 100.0)
    assert sp.select_box(100.5, 300, 0, 320, 20) == "P1"
    assert sp.bound == {"P1": F.NO_TRACK} and sp.track_id("P1") is None
    assert sam.starts == [("P1", 0.5, [300.0, 0.0, 320.0, 20.0], (W, H))]
    sp.sync()
    assert sp.bound["P1"] == F.NO_TRACK
    clk.t = 102.5
    sam.put("P1", 2.0, B)                                    # SAM follows the person, who the tracker now sees as id 2
    sp.sync()
    assert sp.bound == {"P1": 2} and sp.relink_via["P1"] == "sam"


def test_untracked_person_with_sam_gets_the_sam_box_in_the_outline_and_is_not_lost():
    clk = FakeClock()
    clk.t = 105.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, [(100.0 + 0.25 * i, [person(1, A)]) for i in range(20)]), sam=sam, sam_t0=lambda: 100.0)
    sp.select_box(100.5, 300, 0, 320, 20)
    sam.put("P1", 4.0, B)
    sp.sync()
    assert sp.active() == {"P1": F.NO_TRACK}
    jpg = cv2.imencode(".jpg", np.zeros((H, W, 3), np.uint8))[1].tobytes()
    out = sp.mark([jpg], [104.0])
    img = cv2.imdecode(np.frombuffer(out[0], np.uint8), cv2.IMREAD_COLOR)
    assert img[95, B[0]].any() and not img[95, A[0]].any()      # drawn at SAM's box


def test_untracked_person_without_sam_waits_3_s_then_is_dropped_with_a_warning():
    clk = FakeClock()
    clk.t = 101.0
    logs = []
    frames = [(100.0 + 0.5 * i, [person(1, A)]) for i in range(12)]
    sp = F.SessionPeople(Tracks(clk, frames), log=logs.append)
    sp.select_id(1)
    sp.select_box(100.0, 300, 0, 320, 20)
    assert sp.bound == {"P1": 1, "P2": F.NO_TRACK}
    clk.t = 103.9
    sp.sync()
    assert "P2" in sp.bound and not logs
    clk.t = 105.0
    sp.sync()
    assert sp.bound == {"P1": 1} and sp.dropped == ["P2"] and any("WARNING" in m for m in logs)


def test_pending_focus_box_with_no_match_does_not_fail_and_binds_untracked():
    sp = F.SessionPeople(Tracks2([(1.0, [{"id": 5, "box": [0, 0, 10, 10]}]), (2.5, [{"id": 5, "box": [0, 0, 10, 10]}])]))
    sp.pending_box = [800, 400, 900, 500]
    sp.sync()
    assert sp.bound == {"P1": F.NO_TRACK} and sp.pending_box is None


def _primary_people(primary: bool):
    fr = [(100.0 + 0.25 * i, [person(1, A)]) for i in range(20)]
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    sp = F.SessionPeople(Tracks(clk, fr), sam=sam, sam_t0=lambda: 100.0, sam_primary=primary)
    rows = []
    sp.trace = rows.append
    sp.select_id(1)
    sp.sync()
    clk.t = 104.0
    sam.put("P1", 2.0, (22, 42, 82, 152))               # SAM box at loop time 2.0 = tracker time 102.0
    sp.sync()
    sp.flush_trace()
    return sp, rows


def test_sam_primary_uses_a_fresh_sam_box_and_the_tracker_box_when_it_is_stale():
    sp, rows = _primary_people(True)
    by_t = {r["t"]: r for r in rows}
    near = by_t[102.25]                                  # 0.25 s from the SAM box
    assert near["box_src"] == "sam" and near["box"] == [22.0, 42.0, 82.0, 152.0] and near["tracker_box"] == list(map(float, A))
    far = by_t[max(by_t)]                                # >= 1.75 s from it: SAM is stale, the tracker box stays
    assert far["box_src"] == "tracker" and far["box"] == list(map(float, A))
    assert sp._sam_primary_box("P1", 102.2) is not None and sp._sam_primary_box("P1", 103.6) is None


def test_sam_primary_off_keeps_the_tracker_box_even_with_a_fresh_sam_box():
    _sp, rows = _primary_people(False)
    assert all(r["box_src"] == "tracker" for r in rows)


def test_focus_boxes_with_sam_seed_sam_at_once_at_the_first_frame_time():
    clk = FakeClock()
    clk.t = 101.0
    sam = Sam()
    frames = [(100.0 + 0.25 * i, [person(1, A)]) for i in range(5)]
    sp = F.SessionPeople(Tracks(clk, frames), sam=sam, sam_t0=lambda: 100.0)
    sp.pending_box, sp.pending_rest = [10, 30, 90, 150], [[300, 0, 320, 20]]
    assert sp.poll_pending()
    assert [s[:2] for s in sam.starts] == [("P1", 0.0), ("P2", 0.0)]      # both at the first frame time, not a later one
    assert sam.starts[0][2] == [10.0, 30.0, 90.0, 150.0]



# ---------------------------------------------------------------------------------------------- T97: attribution
def test_expand_box_grows_and_clips():
    assert F.expand_box((100, 50, 140, 150), 320, 180, 1.6) == (88, 20, 152, 180)
    assert F.expand_box((0, 0, 40, 40), 320, 180, 1.6) == (0, 0, 52, 52)
    x1, y1, x2, y2 = F.expand_box((318, 178, 320, 180), 320, 180, 1.6)
    assert x2 - x1 >= 2 and y2 - y1 >= 2 and x2 <= 320 and y2 <= 180


def test_crop_jpegs_cut_and_resized():
    img = np.full((H, W, 3), 30, np.uint8)
    img[40:150, 100:140] = (200, 50, 50)
    _ok, enc = cv2.imencode(".jpg", img)
    out = F.crop_jpegs([enc.tobytes()], [(100, 40, 140, 150)], 1.6, 448)
    c = decode(out[0])
    assert max(c.shape[:2]) == 448 and c.shape[0] > c.shape[1]
    assert F.crop_jpegs([b"junk"], [(0, 0, 10, 10)]) is None


def test_choice_answer_parsing():
    tags = ["P1", "P2"]
    assert F.choice_tokens(tags) == ["1", "2", "0"]
    assert F.parse_choice([0.1, 0.7, 0.2], tags) == "P2"
    assert F.parse_choice([0.1, 0.2, 0.7], tags) is None             # none
    assert F.parse_choice([0.0, 0.0, 0.0], tags) is None             # no answer token in the top list
    with pytest.raises(ValueError):
        F.parse_choice([0.5, 0.5], tags)
    q = F.choice_question("Is a person opening a door?", tags)
    assert q.startswith("Which outlined person is opening a door?") and "P2 = 2" in q and "0 for none" in q
    p10_tags = ["P1", "P10", "P12"]
    assert F.choice_tokens(p10_tags) == ["1", "2", "3", "0"]
    assert F.parse_choice([0.1, 0.7, 0.1, 0.1], p10_tags) == "P10"
    assert F.parse_choice([0.1, 0.1, 0.7, 0.1], p10_tags) == "P12"
    q10 = F.choice_question("Is a person opening a door?", p10_tags)
    assert "P1 = 1, P10 = 2, P12 = 3" in q10 and "= 10" not in q10 and "= 12" not in q10
    with pytest.raises(ValueError):
        F.choice_tokens(["P1", "P2", "P3", "P4", "P5"])
    with pytest.raises(ValueError):
        F.choice_question("Is a person opening a door?", ["P1", "P2", "P3", "P4", "P5"])


class Two(Rec):
    def __init__(self, *a, answer=(0.1, 0.8, 0.1), **k):
        super().__init__(*a, **k)
        self.answer, self.tag_q = answer, []

    def score_tags(self, frames, q, tokens):
        self.tag_q.append((q, tokens, frames))
        return list(self.answer)


def attrib_setup(attrib, yes, answer=(0.1, 0.8, 0.1)):
    clk = FakeClock()
    fr = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)]
    tr = Tracks(clk, fr)
    st = Two(clk, PLANS, yes=yes, answer=answer)
    ev: list = []
    sp = F.SessionPeople(tr)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp, attrib=attrib)
    sp.select_id(7, check=False)
    sp.select_id(9, check=False)
    loop.submit("P1: tell me when someone opens the door")
    loop.submit("P2: tell me when someone opens the door")
    return st, ev, loop


def test_crop_asks_the_scene_question_on_each_persons_crop():
    st, ev, loop = attrib_setup("crop",yes=lambda q, k: 0.9)
    loop.run(until_s=12.0)
    assert {q for q, _ in st.seen} == {"Is someone opening a door?"}
    w = loop.windows[-1]
    assert w["questions"] == 2 and "attrib_s" in w
    fr = st.seen[0][1]
    assert fr != [JBuf().j] * len(fr) and max(decode(fr[0]).shape[:2]) == F.CROP_SIDE
    assert {e["person"] for e in ev if e["type"] == "alert"} == {"P1", "P2"}


def test_choice_alerts_only_the_chosen_person_and_none_gives_no_alert():
    st, ev, loop = attrib_setup("choice", yes=lambda q, k: 0.9)
    loop.run(until_s=12.0)
    assert st.tag_q and st.tag_q[0][1] == ["1", "2", "0"]
    assert st.tag_q[0][2] != [JBuf().j] * len(st.tag_q[0][2])        # asked on the outlined frames
    assert {e["person"] for e in ev if e["type"] == "alert"} == {"P2"}
    assert loop.windows[-1]["attrib"][0]["answer"] == "P2"
    st, ev, loop = attrib_setup("choice", yes=lambda q, k: 0.9, answer=(0.1, 0.1, 0.8))
    loop.run(until_s=12.0)
    assert st.tag_q and not [e for e in ev if e["type"] == "alert"]


def test_crop_verify_only_runs_after_a_scene_yes():
    st, ev, loop = attrib_setup("crop_verify", yes=lambda q, k: 0.1)
    loop.run(until_s=12.0)
    assert len(st.seen) == len(loop.windows)                          # one scene question per window, no crops
    assert all(fr == [JBuf().j] * len(fr) for _, fr in st.seen)
    assert not [e for e in ev if e["type"] == "alert"]
    st, ev, loop = attrib_setup("crop_verify", yes=lambda q, k: 0.9)
    loop.run(until_s=12.0)
    assert len(st.seen) == 3 * len(loop.windows)                      # scene + a crop per person
    assert max(decode(st.seen[1][1][0]).shape[:2]) == F.CROP_SIDE
