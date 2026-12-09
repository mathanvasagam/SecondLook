"""T320 (audit F12): captions, appearance and scene rows: tracker boxes paired with the frame of the same time, rows stamped with the
frame's capture time (the inference delay as its own field), and the history anchor fixed once per session (rebuild uses it too).
The F12 defect tests are ported from the verification record (logs/audit_verify/F12/test_f12.py); they need no stored log or image:
synthetic grey JPEGs only."""
import io
import sqlite3
from types import SimpleNamespace

from PIL import Image

import modal_live as ML
from secondlook.watch import focus as F
from secondlook.watch import history as H
from secondlook.watch import memory as M
from secondlook.watch.loop import FrameBuffer

S = "sess1"
WALL0 = 1_795_000_000.0          # wall seconds at loop-clock 0 (loop.t0 = 0)
LABELS = SimpleNamespace(visible=lambda: {"P1": 1})


def jpeg(w=640, h=480, shade=90):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (shade, shade, shade)).save(b, format="JPEG")
    return b.getvalue()


class Wall:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def tracker(latest, trail=None):
    """A tracker with `latest()` and, when `trail` is given, `trail_since(t)` over [(t, persons)]."""
    ns = SimpleNamespace(latest=lambda: {**latest, "persons": list(latest["persons"])})
    if trail is not None:
        ns.trail_since = lambda t: [(tt, pp) for tt, pp in trail if tt > t]
    return ns


def fake_loop(now, track_t, box, tw=640, th=480, trail=None):
    latest = {"t": track_t, "w": tw, "h": th, "persons": [{"id": 1, "box": box}]}
    tr = trail if trail is not None else [(track_t, latest["persons"])]
    return SimpleNamespace(clock=SimpleNamespace(now=lambda: now), tracks=tracker(latest, tr), t0=0.0)


def frame_buf(t=10.0, w=640, h=480):
    buf = FrameBuffer()
    buf.add(t, jpeg(w, h))
    return buf


def _mem(tmp_path, wall):
    m = M.MemoryStore(tmp_path / "memory.sqlite", clock=wall, tick_s=0.05)
    m.anchor_ms = lambda: round(WALL0 * 1000)
    m.loop_t0 = lambda: 0.0
    return m


def cap_json(wall):
    def cap(j, wait_s=0.0):
        wall.t += 0.7                                         # the inference holds the lock 0.7 s (stored max 707 ms)
        return '{"action": "jumping", "object": null, "posture": "standing"}'
    return cap


# ---------------------------------------------------------------- requirement 1: boxes of the frame's time, scaled to the frame
def test_f12_c1a_caption_people_rejects_tracker_result_older_than_the_pairing_gap():
    """Ported F12 c1a: a tracker result 1.4 s older than the frame gives no crop; the skip is counted."""
    people = ML.caption_people(fake_loop(now=10.1, track_t=8.6, box=[100, 100, 200, 300]), frame_buf(), LABELS)
    got = people()
    assert got == [], "a crop was cut from the newest frame with tracker boxes 1.4 s older than it"
    assert people.counts == {"frames": 1, "no_result": 1, "skipped_people": 1, "scaled": 0}


def test_f12_c1b_boxes_of_another_frame_size_are_scaled_to_the_frame():
    """Ported F12 c1b (the ticket's rule: scale, not apply as is): boxes of a 1280x720 result on a 640x480 frame."""
    loop = fake_loop(now=10.0, track_t=10.0, box=[600, 100, 1200, 700], tw=1280, th=720)
    buf = frame_buf()
    _t, _j, tracks = ML.newest_view(loop, buf, LABELS)
    assert tracks == [{"label": "P1", "id": 1, "box": [300.0, 66.7, 600.0, 466.7]}]
    people = ML.caption_people(loop, buf, LABELS)
    (got,) = people()
    want = F.crop_jpegs([buf.newest_frame()[1]], [[300.0, 100 * 480 / 720, 600.0, 700 * 480 / 720]])[0]
    assert got[2] == want, "the crop was not cut at the box scaled to the frame"
    assert people.counts["scaled"] == 1


def test_f12_c1c_newest_view_rejects_stale_tracker_result():
    """Ported F12 c1c (scene and keyframe tracks)."""
    t, _j, tracks = ML.newest_view(fake_loop(now=10.1, track_t=8.6, box=[100, 100, 200, 300]), frame_buf(), LABELS)
    assert t == 10.0 and tracks == [], "scene/keyframe tracks came from a tracker result 1.4 s older than the frame"


def test_the_trail_entry_of_the_frames_time_is_used_not_the_newest_result():
    old_box, new_box = [100, 100, 300, 400], [340, 60, 600, 470]
    trail = [(9.2, [{"id": 1, "box": [0, 0, 50, 50]}]), (10.05, [{"id": 1, "box": old_box}]), (10.6, [{"id": 1, "box": new_box}])]
    loop = fake_loop(now=10.7, track_t=10.6, box=new_box, trail=trail)
    buf = frame_buf()
    _t, _j, tracks = ML.newest_view(loop, buf, LABELS)
    assert tracks == [{"label": "P1", "id": 1, "box": [100.0, 100.0, 300.0, 400.0]}]
    (got,) = ML.caption_people(loop, buf, LABELS)()
    assert got[2] == F.crop_jpegs([buf.newest_frame()[1]], [old_box])[0] and got[3] == 10.0


def test_a_person_missing_from_the_result_of_the_frames_time_is_skipped_and_counted():
    labels = SimpleNamespace(visible=lambda: {"P1": 1, "P2": 2})
    loop = fake_loop(now=10.1, track_t=10.2, box=[100, 100, 300, 400])
    people = ML.caption_people(loop, frame_buf(), labels)
    assert [x[:2] for x in people()] == [("P1", 1)]
    assert people.counts == {"frames": 1, "no_result": 0, "skipped_people": 1, "scaled": 0}
    frame = ML.scene_frame(loop, frame_buf(), labels)
    _j, ppl, width, ft = frame()
    assert ppl == [("P1", [100.0, 100.0, 300.0, 400.0])] and width == 640 and ft == 10.0
    assert frame.counts["skipped_people"] == 1


def test_a_result_of_unknown_size_that_differs_from_the_frame_gives_no_boxes():
    """The trail entry at the frame's time is not the newest result and its frame is not kept: its size is unknown, and the tracker's
    newest size (1280x720) differs from the frame's (640x480): no box is guessed."""
    trail = [(10.0, [{"id": 1, "box": [100, 100, 300, 400]}]), (11.2, [{"id": 1, "box": [100, 100, 300, 400]}])]
    loop = fake_loop(now=11.3, track_t=11.2, box=[100, 100, 300, 400], tw=1280, th=720, trail=trail)
    people = ML.caption_people(loop, frame_buf(), LABELS)
    assert people() == [] and people.counts["no_result"] == 1
    # the same entry with its decoded frame kept by the tracker (recent_frames): its size is known, the box is scaled
    loop.tracks.recent_frames = lambda: [(10.0, SimpleNamespace(shape=(720, 1280, 3)))]
    _t, _j, tracks = ML.newest_view(loop, frame_buf(), LABELS)
    assert tracks == [{"label": "P1", "id": 1, "box": [50.0, 66.7, 150.0, 266.7]}]


def test_a_frame_of_unreadable_size_gives_no_boxes_and_is_counted():
    """A frame whose JPEG size cannot be read gets no boxes, and the skip is counted under `no_result`."""
    counts = {"frames": 0, "no_result": 0, "skipped_people": 0, "scaled": 0}
    loop = fake_loop(now=10.1, track_t=10.0, box=[100, 100, 300, 400])
    assert ML.boxes_at_frame(loop.tracks, 10.0, b"not a jpeg", counts) == {}
    assert counts == {"frames": 1, "no_result": 1, "skipped_people": 0, "scaled": 0}


def test_keyframe_frame_pairs_at_the_frames_time(tmp_path):
    mem = _mem(tmp_path, Wall(WALL0 + 10.1))
    frame = ML.keyframe_frame(fake_loop(now=10.1, track_t=8.6, box=[100, 100, 200, 300]), frame_buf(), LABELS, mem)
    t_ms, _j, tracks = frame()
    mem.close()
    assert t_ms == round((WALL0 + 10.0) * 1000) and tracks == [] and frame.counts["no_result"] == 1


# ---------------------------------------------------------------- requirement 2: rows carry the frame's capture time
def test_f12_c2a_caption_row_time_is_frame_capture_time(tmp_path):
    """Ported F12 c2a; the delay to the answer is the row's `delay_ms` (0.5 s frame age + 0.7 s inference)."""
    wall = Wall(WALL0 + 10.5)                                # tick runs 0.5 s after the frame (loop-clock 10.0)
    mem = _mem(tmp_path, wall)
    fed, recs = [], []
    orig = mem.captions.feed
    mem.captions.feed = lambda key, t_ms: (fed.append(t_ms), orig(key, t_ms))[1]
    mem.put_record = recs.append
    people = ML.caption_people(fake_loop(now=10.5, track_t=10.0, box=[100, 100, 300, 400]), frame_buf(), LABELS)
    timer = M.CaptionTimer(mem, people, cap_json(wall), lambda: S, every_s=6.0, clock=lambda: 0.0)
    timer.tick()
    mem.close()
    frame_ms = round((WALL0 + 10.0) * 1000)
    assert fed == [frame_ms], "the caption row is stamped at the post-inference wall time, not the frame's capture time"
    (row,) = [v for _ns, _k, v in recs if v["source"] == "caption"]
    assert row["start_ms"] == frame_ms and row["evidence"]["delay_ms"] == 1200 and row["evidence"]["posture"] == "standing"
    assert row["recorded_ms"] == round((WALL0 + 11.2) * 1000)
    assert timer.stats()["pairing"] == {"frames": 1, "no_result": 0, "skipped_people": 0, "scaled": 0}


def test_f12_c2b_appearance_row_time_is_frame_capture_time(tmp_path):
    """Ported F12 c2b."""
    wall = Wall(WALL0 + 10.5)
    mem = _mem(tmp_path, wall)
    recs = []
    mem.put_record = recs.append

    def look(j, wait_s=0.0):
        wall.t += 0.7
        return "adult in a red coat"
    people = ML.caption_people(fake_loop(now=10.5, track_t=10.0, box=[100, 100, 300, 400]), frame_buf(), LABELS)
    timer = M.CaptionTimer(mem, people, cap_json(wall), lambda: S, every_s=6.0, clock=lambda: 0.0, appearance=look)
    timer.tick()
    mem.close()
    app = [v for _ns, _k, v in recs if v["source"] == "appearance"]
    frame_ms = round((WALL0 + 10.0) * 1000)
    assert app and app[0]["start_ms"] == frame_ms, "the appearance row is stamped after two inferences"
    assert app[0]["evidence"]["delay_ms"] == 1900


def test_f12_c3a_scene_row_time_is_frame_capture_time(tmp_path):
    """Ported F12 c3a (tick 1.2 s after the frame, 0.7 s caption)."""
    wall = Wall(WALL0 + 11.2)
    mem = _mem(tmp_path, wall)
    recs = []
    mem.put_record = recs.append

    def cap(j, q, wait_s=0.0):
        wall.t += 0.7
        return "One person stands in a room."
    frame = ML.scene_frame(fake_loop(now=11.2, track_t=10.0, box=[100, 100, 300, 400]), frame_buf(), LABELS)
    st = M.SceneTimer(mem, frame, cap, lambda: S, every_s=4.0)
    assert st.tick() == "done"
    mem.close()
    (row,) = [v for _ns, _k, v in recs if v["source"] == "scene"]
    frame_ms = round((WALL0 + 10.0) * 1000)
    assert row["start_ms"] == frame_ms, "the scene row discards the frame time"
    assert row["end_ms"] == frame_ms + 4000 and row["evidence"]["delay_ms"] == 1900 and row["evidence"]["labels"] == ["P1"]
    assert st.stats()["pairing"]["frames"] == 1


def test_timers_without_a_frame_time_stamp_as_before_and_old_rows_read(tmp_path):
    """Requirement 4: `people()` / `frame()` without the frame time (3-tuples) keep the T199 / T305 stamps, and a row without
    `delay_ms` reads back as before (the field is optional)."""
    wall = Wall(WALL0 + 20.0)
    mem = _mem(tmp_path, wall)
    timer = M.CaptionTimer(mem, lambda: [("P1", 1, b"j")], cap_json(wall), lambda: S, every_s=6.0, clock=lambda: 0.0)
    timer.tick()
    st = M.SceneTimer(mem, lambda: (b"j", [], 100), lambda j, q, wait_s=0.0: "An empty room.", lambda: S, every_s=4.0)
    assert st.tick() == "done"
    assert mem.flush(5)
    rows = {r["source"]: r for r in mem.query(limit=10)["rows"]}
    mem.close()
    assert rows["caption"]["start_ms"] == round((WALL0 + 20.7) * 1000) and "delay_ms" not in rows["caption"]["evidence"]
    assert rows["scene"]["start_ms"] == round((WALL0 + 20.7) * 1000) and "delay_ms" not in rows["scene"]["evidence"]
    assert "pairing" not in timer.stats() and "pairing" not in st.stats()


# ---------------------------------------------------------------- requirement 3: the history anchor, fixed once
def test_f12_c4_anchor_is_frozen_against_wall_clock_jumps(tmp_path):
    """Ported F12 c4."""
    wall = Wall(WALL0 + 40.0)
    hs = H.HistoryStore(tmp_path / "h", clock=wall, memory=True)
    mono = [40.0]
    hs._loop = SimpleNamespace(_rel=lambda: mono[0], t0=0.0)
    a1 = hs.memory.wall_ms(10.0)
    wall.t += 5.0                                             # NTP step of +5 s; the monotonic loop clock does not move
    a2 = hs.memory.wall_ms(10.0)
    hs.close()
    assert a1 == a2, "the same loop time maps to a different wall ms after a wall-clock step"


class Loop:
    def __init__(self, rel):
        self.t0, self._rel = 0.0, rel
        self.emit = lambda ev: None

    def state(self):
        return {"watch": []}


def test_the_anchor_is_fixed_at_attach_and_stored_with_the_session(tmp_path):
    wall = Wall(WALL0 + 42.2)
    hs = H.HistoryStore(tmp_path / "h", clock=wall, memory=True)
    try:
        hs.attach(None, FrameBuffer(), Loop(lambda: wall.t - (WALL0 + 0.7)))      # loop time 0 at wall WALL0 + 0.7
        anchor = round((WALL0 + 0.7) * 1000)
        assert hs.anchor_ms() == anchor and hs.memory.anchor_ms() == anchor
        wall.t += 3600.0                                    # a wall step after the start: the anchor stays
        assert hs.anchor_ms() == anchor
        stored = sqlite3.connect(hs.db_path).execute("SELECT anchor_ms FROM sessions WHERE id=?", (hs.session_id,)).fetchone()[0]
        assert stored == anchor
    finally:
        hs.close()


def test_f12_c5_rebuild_alert_time_matches_live_alert_time(tmp_path):
    """Ported F12 c5: the history store is made 42.2 s after loop.t0 (live_session/live_full.log); the rebuild must place the alert
    where the live row did."""
    t0_wall = WALL0 + 0.7
    gap = 0.0 + 33.6 + 3.0 + 4.6 + 1.0
    wall = Wall(t0_wall + gap)
    hs = H.HistoryStore(tmp_path / "h", clock=wall, memory=True)
    hs._loop = SimpleNamespace(_rel=lambda: wall.t - t0_wall, t0=0.0)
    live_end = hs.memory.wall_ms(60.0)                        # what observe_alert writes for an alert at loop t = 60 s
    db = sqlite3.connect(hs.db_path)
    with db:
        db.execute("INSERT INTO alerts(id, session, t, wall, rule, scope, person, p, confirm_p) VALUES(?,?,?,?,?,?,?,?,?)",
                   ("a1", hs.session_id, 60.0, H.iso(t0_wall + 60.0), "r", "all", "P1", 0.9, 0.9))
    db.close()
    recs = []
    hs.memory.put_record = recs.append
    M.rebuild(hs.memory, str(hs.db_path))
    hs.close()
    (rb,) = [v for _ns, _k, v in recs if v["source"] == "alert"]
    assert rb["end_ms"] == live_end, "rebuild puts the alert at a different time than the live row"


OLD_SESSIONS = "CREATE TABLE sessions(id TEXT PRIMARY KEY, started TEXT NOT NULL, ended TEXT, device TEXT);"
OLD_ALERTS = ("CREATE TABLE alerts(id TEXT PRIMARY KEY, session TEXT NOT NULL, t REAL, wall TEXT NOT NULL, rule TEXT NOT NULL, "
              "scope TEXT NOT NULL, person TEXT, p REAL, confirm_p REAL, sentence TEXT, latency_s REAL);")
OLD_CHECKS = "CREATE TABLE checks(session TEXT NOT NULL, t REAL, person TEXT, rule TEXT, p REAL);"


def old_db(path):
    db = sqlite3.connect(path)
    db.executescript(OLD_SESSIONS + OLD_ALERTS + OLD_CHECKS)
    db.execute("INSERT INTO sessions VALUES('s-old', '2026-11-18T11:07:22Z', '2026-11-18T11:20:00Z', 'Pixel')")
    db.execute("INSERT INTO alerts VALUES('s-old-a1', 's-old', 60.0, '2026-11-18T11:08:22Z', 'r', 'all', 'P1', 0.8, 0.9, NULL, 1.5)")
    db.commit()
    db.close()


def test_an_old_history_file_without_the_anchor_column_opens_and_rebuilds_from_started(tmp_path):
    """Requirement 4: a file made before `sessions.anchor_ms` rebuilds from `sessions.started` (as before), raw and after a
    HistoryStore added the column (its old row has NULL there)."""
    started_ms = M.parse_time("2026-11-18T11:07:22Z")
    raw = tmp_path / "raw.sqlite"
    old_db(raw)
    mem = M.MemoryStore(tmp_path / "m1.sqlite", tick_s=0.05)
    recs = []
    mem.put_record = recs.append
    assert M.rebuild(mem, str(raw)) == 1 and recs[0][2]["end_ms"] == started_ms + 60_000
    mem.close()
    (tmp_path / "h").mkdir()
    old_db(tmp_path / "h" / "history.sqlite")
    hs = H.HistoryStore(tmp_path / "h", stats_every_s=3600, commit_every_s=3600)
    try:
        assert hs.session("s-old")["started"] == "2026-11-18T11:07:22Z" and hs.session("s-old")["n_alerts"] == 1
        mem2 = M.MemoryStore(tmp_path / "m2.sqlite", tick_s=0.05)
        recs2 = []
        mem2.put_record = recs2.append
        assert M.rebuild(mem2, str(hs.db_path)) == 1 and recs2[0][2]["end_ms"] == started_ms + 60_000
        mem2.close()
    finally:
        hs.close()
