"""Auto-select (watch/auto_select.py): the proposer's yes/no route, the locate and select step, and what is said when nothing or several
are found. Fakes only."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from secondlook.watch import auto_select as A


def _jpeg(w=960, h=540) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(b, format="JPEG")
    return b.getvalue()


class Be:
    def __init__(self, p_yes=0.9, boxes=None):
        self.p_yes, self.boxes, self.prompts = p_yes, [[500, 270, 625, 870]] if boxes is None else boxes, []

    def route_yes(self, prompt):
        self.prompts.append(prompt)
        return self.p_yes, 1.0 - self.p_yes

    def ground_text(self, frames, prompt):
        self.prompts.append(prompt)
        return self.boxes


class Focus:
    def __init__(self):
        self.calls = []

    def select_box(self, t, x0, y0, x1, y1, label=None):
        self.calls.append((t, x0, y0, x1, y1))
        return "P3"


class Buf:
    def __init__(self, frames):
        self.frames = frames

    def since(self, t):
        return [f for f in self.frames if f[0] >= t]


class Clock:
    def now(self):
        return 100.0


class Loop:
    def __init__(self, be, frames, size=(960, 540)):
        self.be, self.focus, self.buf, self.clock, self.size = be, Focus(), Buf(frames), Clock(), size

    def _ground_people(self, t, jpeg):
        return {}, list(self.size)


def test_route_reads_the_proposers_yes_no_on_the_instruction():
    be = Be(p_yes=0.83)
    r = A.route(be, "track the person in the blue shirt")
    assert r["yes"] and r["p_yes"] == pytest.approx(0.83) and "track the person in the blue shirt" in be.prompts[0]
    assert be.prompts[0].endswith("Answer yes or no.")
    assert not A.route(Be(p_yes=0.2), "tell me when someone falls")["yes"]


def test_a_named_label_needs_no_route_call():
    assert not A.needs_check("tell me when P1 drinks water") and not A.needs_check("watch the selected person for falls")
    assert A.needs_check("follow the man in the red jacket") and not A.needs_check("  ")


def test_select_binds_the_located_box_in_frame_pixels():
    loop = Loop(Be(), [(99.5, _jpeg())])
    got = A.select(loop, "follow the man in the red jacket")
    assert got["label"] == "P3"
    t, x0, y0, x1, y1 = loop.focus.calls[0]
    assert t == 99.5 and (x0, y0, x1, y1) == pytest.approx((480.0, 145.8, 600.0, 469.8))     # 0-1000 grid to 960 x 540


def test_nothing_or_several_found_is_said_not_guessed():
    with pytest.raises(A.AutoSelectError, match="could not find"):
        A.select(Loop(Be(boxes=[]), [(99.5, _jpeg())]), "follow the man in the red jacket")
    with pytest.raises(A.AutoSelectError, match="Tap the one you mean"):
        A.select(Loop(Be(boxes=[[0, 0, 100, 100], [500, 0, 600, 100]]), [(99.5, _jpeg())]), "follow the man in red")
    with pytest.raises(A.AutoSelectError, match="No recent picture"):
        A.select(Loop(Be(), [(90.0, _jpeg())]), "follow the man in red")          # older than FRAME_MAX_AGE_S


def test_selection_only_is_told_apart_from_a_rule():
    assert A.selection_only("track the man in the red jacket") and A.selection_only("keep an eye on the dog")
    assert not A.selection_only("track the person in blue and tell me when he sits")
    assert not A.selection_only("watch the woman by the door for falls")


def test_switch_and_threshold_from_env():
    assert A.from_env({}).on and A.from_env({}).threshold == 0.5
    assert not A.from_env({"LV_AUTO_SELECT": "0"}).on
    with pytest.raises(ValueError):
        A.from_env({"LV_AUTO_SELECT": "yes"})
    with pytest.raises(ValueError):
        A.from_env({"LV_AUTO_SELECT_P": "1.5"})


# ---------------------------------------------------------------- through the live server (real focus, fake proposer)
_A, _B, _C = [10, 20, 110, 220], [300, 20, 400, 220], [600, 20, 700, 220]
FRAMES = [(1.0, [{"id": 7, "box": _A}, {"id": 3, "box": _B}]),
          (1.25, [{"id": 7, "box": _A}, {"id": 3, "box": _B}, {"id": 12, "box": _C}])]


class _Tracks:
    def __init__(self, frames):
        self.frames = list(frames)

    def latest(self):
        t, p = self.frames[-1]
        return {"t": t, "w": 960, "h": 540, "persons": list(p)}

    def trail_since(self, t):
        return [(tt, pp) for tt, pp in self.frames if tt > t]


def system_with(frames):
    from test_live_server import make_system

    from secondlook.watch import focus as F
    system = make_system()
    system.loop.tracks = _Tracks(frames)
    system.loop.focus = F.SessionPeople(system.loop.tracks, relink="off")
    system.people = system.loop.focus
    plain = system.loop.state
    system.loop.state = lambda: {**plain(), "tracks": system.loop.tracks.latest()}      # as WatchLoop.state does
    return system


def test_an_instruction_describing_a_person_selects_them_without_a_tap():
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    from test_live_server import KEY

    from secondlook.watch import live_server as L
    system = system_with(FRAMES)            # people at A (id 7, P2), B (id 3, P1), C (id 12, P3) in a 960 x 540 frame
    lp = system.loop
    # C = [600, 20, 700, 220] on the 0-1000 grid of a 960 x 540 frame
    lp.be = Be(p_yes=0.92, boxes=[[625.0, 37.04, 729.17, 407.41]])
    lp.buf = Buf([(1.25, _jpeg())])
    lp.clock = SimpleNamespace(now=lambda: 1.5)
    lp._ground_people = lambda t, jpeg: ({}, [960, 540])
    seen: list[dict] = []
    system.hub.subscribe(seen.append)
    h = {"X-LV-Key": KEY}
    with TestClient(L.create_live_app(system, KEY)) as c:
        c.get("/api/state", headers=h)
        assert c.post("/api/instruct", json={"text": "follow the man in the red jacket and tell me when he sits down"},
                      headers=h).status_code == 200
        assert lp.focus.bound.get("P3") == 12                                   # the person at C, selected without a tap
        assert lp.submitted == ["P3: follow the man in the red jacket and tell me when he sits down"]
        ev = next(e for e in seen if e["type"] == "auto_select")
        assert ev["label"] == "P3" and ev["p_yes"] == pytest.approx(0.92) and not ev["selection_only"]
        lp.be = Be(p_yes=0.1)                                                     # the route says no: planned as before (VLM only)
        c.post("/api/instruct", json={"text": "tell me when someone falls"}, headers=h)
        assert lp.submitted[-1] == "tell me when someone falls"
        lp.be = Be(p_yes=0.9, boxes=[])                                           # yes but nobody found: said, nothing planned
        n = len(lp.submitted)
        c.post("/api/instruct", json={"text": "track the woman in the yellow coat"}, headers=h)
        assert len(lp.submitted) == n
        assert any(e["type"] == "plan_error" and "could not find" in e["say"] for e in seen)
        c.post("/api/instruct", json={"text": "track the woman in the yellow coat"}, headers=h)
        assert len(lp.submitted) == n
        assert any(e["type"] == "plan_error" and "could not find" in e["say"] for e in seen)


def test_the_switches_reach_the_live_container():
    """LV_AUTO_SELECT / LV_AUTO_SELECT_P set at deploy are passed into the lv-live container (modal_live.ARM_SWITCHES -> arm_env)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import modal_live as ML
    assert ML.arm_env({"LV_AUTO_SELECT": "0", "LV_AUTO_SELECT_P": "0.7"}) == {"LV_AUTO_SELECT": "0", "LV_AUTO_SELECT_P": "0.7"}


# ---------------------------------------------------------------- "track this person" / "follow me": pointing, not describing
def test_pointing_is_told_apart_from_a_description_and_from_letting_go():
    for t in ("track this person", "Track this person.", "follow me", "please keep an eye on me", "watch him", "keep track of her",
              "tell me when that guy sits down", "follow the person", "track this one", "watch him for falls"):
        assert A.pointing(t), t
    for t in ("track the man in the red jacket", "tell me when someone falls", "stop following this person", "don't track me",
              "tell me when anyone sits", "watch the door", "track the person in the blue shirt",
              "follow the person who is wearing a hat", "watch the person near the door for falls",
              "when someone comes in, follow that person", "tell me if anyone takes this one"):
        assert not A.pointing(t), t
    assert A.selection_only("keep track of me")
    assert A.needs_check("never let the man in red leave") and A.needs_check("ignore the cat and track the man in red")
    assert A.says_me("follow me") and A.says_me("keep an eye on me") and A.says_me("track me and tell me when I sit")
    assert not A.says_me("track this person") and not A.says_me("tell me when this person sits")
    assert not A.needs_check("stop following the man in the red jacket") and not A.needs_check("Forget this person")


class Picker(Be):
    """A proposer whose multiple-choice read over the lettered frame answers `probs` (people left to right, then "none")."""
    def __init__(self, probs=None, **kw):
        super().__init__(**kw)
        self.probs, self.option_calls = probs, []

    def score_options(self, frames, question, options):
        self.option_calls.append((question, list(options)))
        if self.probs is None:
            raise AssertionError("no multiple-choice read expected")
        return list(self.probs)


def _people_system(persons, be=None):
    """The T192 harness with `persons` in a 960 x 540 frame at t 1.0 and 1.25, a fresh camera frame, and follow rules kept."""
    from types import SimpleNamespace

    system = system_with([(1.0, persons), (1.25, persons)])
    lp = system.loop
    lp.be = be or SimpleNamespace(route_yes=lambda p: (_ for _ in ()).throw(AssertionError("no route call expected")))
    lp.buf = Buf([(1.25, _jpeg())])
    lp.clock = SimpleNamespace(now=lambda: 1.5)
    lp.following = {}
    lp.follow = lambda label, text="", how="": lp.following.__setitem__(label, {"text": text, "how": how})
    lp.unfollow = lambda label: lp.following.pop(label, None)
    seen: list[dict] = []
    system.hub.subscribe(seen.append)
    return system, seen


def _client(system):
    from fastapi.testclient import TestClient
    from test_live_server import KEY

    from secondlook.watch import live_server as L
    c = TestClient(L.create_live_app(system, KEY))
    c.headers.update({"X-LV-Key": KEY})
    return c


LEFT, MIDDLE, RIGHT = [10, 20, 110, 220], [430, 20, 530, 220], [800, 20, 900, 220]


def test_track_this_person_follows_the_one_person_in_view_as_a_rule_with_no_model_call():
    system, seen = _people_system([{"id": 7, "box": LEFT}])
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        pre = c.post("/api/instruct/preview", json={"text": "track this person"})
        if pre.status_code != 404:
            assert pre.json()["mode"] == "select" and not lp.focus.bound                  # the preview selects no one
        c.post("/api/instruct", json={"text": "track this person"})
        assert lp.focus.bound == {"P1": 7} and lp.submitted == [] and set(lp.following) == {"P1"}
        assert [e for e in seen if e["type"] == "auto_select"][-1]["say"] == "Following them as P1."
        c.post("/api/instruct", json={"text": "follow me"})
        assert [e for e in seen if e["type"] == "auto_select"][-1]["say"] == "Following you as P1."
        c.post("/api/instruct", json={"text": "tell me when this person sits down"})
        assert lp.submitted == ["P1: tell me when this person sits down"]


def test_several_people_and_this_person_is_asked_in_words_and_answered_in_words():
    system, seen = _people_system([{"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}])
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        pre = c.post("/api/instruct/preview", json={"text": "track this person"})
        if pre.status_code != 404:
            assert pre.json()["mode"] == "select" and "ask which one" in pre.json()["say"]
        c.post("/api/instruct", json={"text": "track this person"})
        assert not lp.focus.bound and lp.submitted == []                                  # no guess
        ask = [e for e in seen if e["type"] == "auto_select_ask"][-1]
        assert [(x["track_id"], x["pos"]) for x in ask["candidates"]] == [(7, "on the left"), (12, "on the right")]
        assert "Which one?" in ask["say"] and "Tap" not in ask["say"]
        c.post("/api/instruct", json={"text": "the one on the right"})                   # the answer, in words
        assert lp.focus.bound.get(lp.focus.selected) == 12 and set(lp.following) == {lp.focus.selected}
        assert lp.submitted == []


def test_this_person_means_the_person_of_the_alert_the_page_showed():
    system, _ = _people_system([{"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}])
    lp = system.loop
    with _client(system) as c:
        st = c.get("/api/state").json()
        label = next(p["label"] for p in st["tracks"]["persons"] if p["id"] == 12) if "label" in st["tracks"]["persons"][0] else None
        label = label or system_labels(system)[12]
        c.post("/api/instruct", json={"text": "track this person", "about": label})
        assert lp.focus.bound == {label: 12} and set(lp.following) == {label}


def system_labels(system) -> dict:
    from secondlook.watch import live_server as L
    lab = L.PersonLabels(system.loop)
    lab.observe()
    return dict(lab.names())


def test_a_description_picks_among_the_tracked_people_or_asks_or_waits():
    lp_probs = [0.08, 0.86, 0.06]                                     # left, right, none
    system, seen = _people_system([{"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}], Picker(lp_probs))
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "follow the man in the red jacket"})
        q, opts = lp.be.option_calls[-1]
        assert "follow the man in the red jacket" in q and opts == ["the person marked A", "the person marked B"]
        assert lp.focus.bound.get(lp.focus.selected) == 12 and lp.submitted == []
        lp.be.probs = [0.46, 0.44, 0.10]                              # unclear: asked, not guessed
        c.post("/api/instruct", json={"text": "follow the woman with the bag"})
        assert [e for e in seen if e["type"] == "auto_select_ask"][-1]["text"] == "follow the woman with the bag"
        lp.be.probs = [0.05, 0.05, 0.90]                              # not here: a waiting follow
        c.post("/api/instruct", json={"text": "follow the man with the walking stick"})
        assert any(k.startswith("look:") and v["text"] == "follow the man with the walking stick" for k, v in lp.following.items())
        assert [e for e in seen if e["type"] == "auto_select"][-1]["waiting"] is True


def test_a_waiting_follow_starts_when_the_described_person_appears(monkeypatch):
    import time as _time

    from secondlook.watch import live_server as L
    monkeypatch.setattr(L, "WAIT_CHECK_S", 0.05)
    system, _ = _people_system([{"id": 7, "box": LEFT}], Picker([0.1, 0.9]))      # the one in view is "none"
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track the man with the walking stick"})
        assert any(k.startswith("look:") for k in lp.following) and not lp.focus.bound
        lp.be.probs = [0.05, 0.9, 0.05]                               # he walks in on the right
        lp.tracks.frames.append((1.5, [{"id": 7, "box": LEFT}, {"id": 21, "box": RIGHT}]))
        end = _time.monotonic() + 3.0
        while _time.monotonic() < end and 21 not in lp.focus.bound.values():
            _time.sleep(0.05)
        assert 21 in lp.focus.bound.values() and not any(k.startswith("look:") for k in lp.following)


def test_a_name_or_label_is_followed_now_or_when_they_come_back():
    system, seen = _people_system([{"id": 7, "box": LEFT}])
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track P5"})                            # "track Dad" arrives as "track P5"
        assert lp.following.get("P5") and not lp.focus.bound and lp.submitted == []
        assert [e for e in seen if e["type"] == "auto_select"][-1]["waiting"] is True


def test_answers_name_a_candidate_by_side_label_or_order():
    cands = [{"track_id": 7, "label": "P2", "pos": "on the left"}, {"track_id": 3, "label": "P1", "pos": "in the middle"},
             {"track_id": 12, "label": "P3", "pos": "on the right"}]
    assert A.resolve_choice("the one on the left", cands)["track_id"] == 7
    assert A.resolve_choice("right", cands)["track_id"] == 12
    assert A.resolve_choice("the middle one", cands)["track_id"] == 3
    assert A.resolve_choice("P3", cands)["track_id"] == 12
    assert A.resolve_choice("the second one", cands)["track_id"] == 3
    assert A.resolve_choice("tell me when someone falls down in the kitchen please now", cands) is None
    assert A.label_target("track P2") == "P2" and A.label_target("track P2 and tell me when he sits") is None


def test_pick_reads_the_lettered_frame_and_decides_one_several_none():
    from types import SimpleNamespace
    loop = SimpleNamespace(tracks=SimpleNamespace(latest=lambda: {"t": 1.0, "w": 960, "h": 540, "persons": [
        {"id": 12, "box": RIGHT}, {"id": 7, "box": LEFT}]}), buf=Buf([(1.0, _jpeg())]), clock=SimpleNamespace(now=lambda: 1.2),
        be=Picker([0.9, 0.05, 0.05]))
    got = A.pick(loop, "the man on the left")
    assert got["kind"] == "one" and got["person"]["id"] == 7                         # lettered left to right: A is the left one
    loop.be.probs = [0.5, 0.4, 0.1]
    assert A.pick(loop, "x")["kind"] == "several"
    loop.be.probs = [0.2, 0.2, 0.6]
    assert A.pick(loop, "x")["kind"] == "not_found"
    loop.tracks = SimpleNamespace(latest=lambda: {"t": 1.0, "w": 960, "h": 540, "persons": []})
    assert A.pick(loop, "x")["kind"] == "none_in_view"


def test_the_tracks_message_carries_the_followed_persons_sam_outline():
    """The Live view draws the SAM outline from the {"type": "tracks"} message (16 a second): each followed person's mask, thinned."""
    from types import SimpleNamespace

    from secondlook.watch.overlay import TRACKS_MASK_BYTES, OverlayBuilder, _size
    poly = [[100 + i, 50 + (i * 7) % 300] for i in range(400)]

    class People:
        sam = SimpleNamespace(focus_latest=lambda label: None)      # SAM on; its newest records are the published ones
        sam_primary = True

        def _sam_primary_box(self, label, t):      # writes the SAM history in the real keeper: the relay must not call it
            raise AssertionError("the tracks relay must not take the SAM-primary path")

        def sam_t0(self):
            return 0.0

        def active(self):
            return {"P1": 7}

        def masks(self):
            return {"P1": ({"t": 1.0, "score": 0.9, "poly": poly, "box": [100, 50, 500, 350]},)}

    class Tracks:
        def latest(self):
            return {"t": 1.0, "w": 960, "h": 540, "persons": [{"id": 7, "box": [100, 50, 500, 350]}]}

        def trail_since(self, t):
            return [(1.0, [{"id": 7, "box": [100, 50, 500, 350]}])]

    loop = SimpleNamespace(tracks=Tracks(), focus=People())
    msg = OverlayBuilder(loop, SimpleNamespace(annotate=lambda r: r)).tracks_message()
    assert msg["persons"][0]["selected"] and [m["label"] for m in msg["masks"]] == ["P1"]
    assert _size({"masks": msg["masks"]}) <= TRACKS_MASK_BYTES and len(msg["masks"][0]["poly"]) >= 8
    loop.focus.active = dict
    assert "masks" not in OverlayBuilder(loop, SimpleNamespace(annotate=lambda r: r)).tracks_message()


def test_a_failing_outline_read_never_stops_the_boxes():
    from types import SimpleNamespace

    from secondlook.watch.overlay import OverlayBuilder

    class People:
        sam = object()

        def active(self):
            return {"P1": 7}

        def masks(self):
            raise RuntimeError("dictionary changed size during iteration")

    tracks = SimpleNamespace(latest=lambda: {"t": 1.0, "w": 960, "h": 540, "persons": [{"id": 7, "box": [1, 2, 3, 4]}]})
    msg = OverlayBuilder(SimpleNamespace(tracks=tracks, focus=People()), SimpleNamespace(annotate=lambda r: r)).tracks_message()
    assert msg["persons"][0]["selected"] and "masks" not in msg


def test_a_followed_person_is_found_again_after_a_tracker_id_switch_until_stop():
    """A tap or "track this person" has no rule; before, a tracker id switch released the selection for good (no outline any more).
    Now the label is selected again when the stable labels see that person, like a person with rules, until Stop following."""
    from types import SimpleNamespace

    from test_live_fixes import make_loop
    lp, ev = make_loop()
    bound: dict[str, int] = {}
    lp.focus = SimpleNamespace(bound=bound, select_id=lambda tid: bound.setdefault("P1", tid) and "P1", remove=bound.pop)
    lp.labels = SimpleNamespace(visible=lambda: {"P1": 11})
    lp.follow("P1")
    assert lp.waiting() == ["P1"]
    assert lp._reselect([], 5.0) and bound == {"P1": 11}
    assert any(e["type"] == "person_reselected" and e["person"] == "P1" for e in ev)
    lp._release_unwatched([], [])                       # no rules before or after: a followed person stays
    assert bound == {"P1": 11}
    bound.clear()
    lp.unfollow("P1")                                   # Stop following
    assert lp.waiting() == [] and not lp._reselect([], 6.0) and bound == {}


def test_tap_follow_and_stop_following_reach_the_loop():
    from fastapi.testclient import TestClient
    from test_live_server import KEY
    BOX_A = _A

    from secondlook.watch import live_server as L
    system, _ = _people_system([{"id": 7, "box": BOX_A}])
    lp = system.loop
    lp.drop_scope = lambda label: None
    system.buffer.add(1.25, _jpeg())      # the newest camera frame: the follow rule's picture is cut from it
    h = {"X-LV-Key": KEY}
    with TestClient(L.create_live_app(system, KEY)) as c:
        c.get("/api/state", headers=h)
        assert c.post("/api/focus/select", json={"id": 7}, headers=h).json()["person"] == "P1"
        assert set(lp.following) == {"P1"} and lp.following["P1"]["how"] == "tap"
        assert c.get("/api/focus/crop.jpg?label=P1", headers=h).headers["content-type"] == "image/jpeg"
        c.post("/api/focus/remove", json={"label": "P1"}, headers=h)
        assert lp.following == {}


def test_an_open_question_does_not_swallow_a_new_rule_and_object_rules_still_get_planned():
    system, seen = _people_system([{"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}], Picker(None, p_yes=0.9))
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track this person"})                      # asks which one
        assert any(e["type"] == "auto_select_ask" for e in seen)
        lp.be.p_yes = 0.1
        c.post("/api/instruct", json={"text": "tell me when someone sits on the left sofa"})   # a rule, not an answer
        assert lp.submitted == ["tell me when someone sits on the left sofa"] and not lp.focus.bound
        lp.be.p_yes, lp.be.boxes = 0.9, []                                               # the route says the rule singles out ...
        c.post("/api/instruct", json={"text": "tell me when the dog jumps on the sofa"})  # ... an object: located, never a person pick
        assert not lp.be.option_calls and not any(k.startswith("look:") for k in lp.following)


def test_stop_following_works_for_someone_out_of_view():
    system, _ = _people_system([{"id": 7, "box": LEFT}])
    lp = system.loop
    lp.drop_scope = lambda label: None
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track P5"})                            # not in view: a follow, nobody selected
        assert "P5" in lp.following
        assert c.post("/api/focus/remove", json={"label": "P5"}).status_code == 200
        assert "P5" not in lp.following


def test_a_waiting_rule_about_a_described_person_is_planned_when_they_appear(monkeypatch):
    import time as _time

    from secondlook.watch import live_server as L
    monkeypatch.setattr(L, "WAIT_CHECK_S", 0.05)
    system, _ = _people_system([{"id": 7, "box": LEFT}], Picker([0.1, 0.9], p_yes=0.95))
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "tell me when the man with the walking stick sits down"})
        assert lp.submitted == [] and any(v["how"] == "waiting-rule" for v in lp.following.values())
        lp.be.probs = [0.05, 0.9, 0.05]
        lp.tracks.frames.append((1.5, [{"id": 7, "box": LEFT}, {"id": 21, "box": RIGHT}]))
        end = _time.monotonic() + 3.0
        while _time.monotonic() < end and not lp.submitted:
            _time.sleep(0.05)
        label = next(lb for lb, tid in lp.focus.bound.items() if tid == 21)
        assert lp.submitted == [f"{label}: tell me when the man with the walking stick sits down"]
        assert label not in lp.following                                                  # a rule keeps them selected, not a follow


def test_a_followed_label_is_recognised_however_long_they_were_away():
    from types import SimpleNamespace

    from secondlook.watch.reid import StableLabels
    st = StableLabels.__new__(StableLabels)
    st.of_track, st.window_s, st.last_seen = {}, 300.0, {"P2": 0.0, "P3": 900.0}
    st.memory = SimpleNamespace(people=lambda: ["P2", "P3"])
    st.reserved = lambda: set()
    assert st._eligible(1000.0, set()) == {"P3"}                     # P2 left 1000 s ago: a new person now ...
    st.reserved = lambda: {"P2"}
    assert st._eligible(1000.0, set()) == {"P2", "P3"}               # ... unless followed


def test_a_pick_must_pass_a_yes_no_read_on_the_close_up():
    from types import SimpleNamespace
    be = Picker([0.9, 0.05, 0.05])
    be.pick_people = lambda room, near, q, opts: (be.option_calls.append((q, opts, len(near))), list(be.probs))[1]
    be.matches = []
    def person_matches(closeup, q):
        be.matches.append(q)
        return be.verify
    be.person_matches = person_matches
    loop = SimpleNamespace(tracks=SimpleNamespace(latest=lambda: {"t": 1.0, "w": 960, "h": 540, "persons": [
        {"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}]}), buf=Buf([(1.0, _jpeg())]), clock=SimpleNamespace(now=lambda: 1.2), be=be)
    be.verify = 0.9
    got = A.pick(loop, "follow the man in the dark shirt")
    assert got["kind"] == "one" and got["person"]["id"] == 7 and got["verify_p"] == 0.9
    assert be.option_calls[-1][2] == 2 and "follow the man in the dark shirt" in be.matches[-1]      # room + 2 close-ups
    be.verify = 0.3                                          # the close-up read disagrees: asked, not guessed
    assert A.pick(loop, "follow the man in the dark shirt")["kind"] == "several"
    be.verify = 0.6                                          # passes the first bar, not the waiting follow's stricter one
    assert A.pick(loop, "x")["kind"] == "one" and A.pick(loop, "x", verify_p=A.VERIFY_P_WAITING)["kind"] == "several"


def test_a_followed_person_is_kept_through_a_reid_switch_while_sam_is_on_them():
    from types import SimpleNamespace

    from test_live_fixes import make_loop
    lp, ev = make_loop()
    bound = {"P3": 20}
    switches = [(20, "P3", 5.0)]
    lp.labels = SimpleNamespace(stable=SimpleNamespace(take_switches=lambda: [switches.pop()] if switches else []))
    sam = {"P3": ({"t": 5.0, "box": [800, 20, 900, 220], "poly": [[1, 1]] * 9},)}
    lp.focus = SimpleNamespace(bound=bound, remove=bound.pop, masks=lambda: sam, sam_t0=lambda: 0.0)
    lp.tracks = SimpleNamespace(latest=lambda: {"t": 5.2, "persons": [{"id": 20, "box": [805, 22, 902, 221]}]})
    lp.follow("P3")
    lp._release_switched(5.2)
    assert bound == {"P3": 20} and ev[-1]["type"] == "person_switch_kept"           # SAM still on them: kept
    switches.append((20, "P3", 6.0))
    sam["P3"] = ({"t": 6.0, "box": [10, 20, 110, 220], "poly": [[1, 1]] * 9},)          # SAM elsewhere: released as before
    lp._release_switched(6.2)
    assert bound == {} and ev[-1]["type"] == "person_switched"


def test_what_counts_as_an_answer_to_which_one():
    for t in ("the one on the left", "P2", "the second one", "right", "the man in the dark shirt", "him with the cap"):
        assert A.answer_shaped(t), t
    for t in ("mute alerts for an hour", "ignore the cat", "pause the kitchen rule", "cancel", "never mind",
              "tell me when someone sits on the left sofa", "track this person"):
        assert not A.answer_shaped(t), t
    assert A.cancels("cancel") and A.cancels("never mind.") and A.cancels("neither") and not A.cancels("cancel the kitchen rule now please")


def test_cancel_drops_the_question_and_other_commands_go_through():
    system, seen = _people_system([{"id": 7, "box": LEFT}, {"id": 12, "box": RIGHT}], Picker(None, p_yes=0.1))
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track this person"})
        c.post("/api/instruct", json={"text": "never mind"})
        assert [e for e in seen if e["type"] == "auto_select"][-1]["say"].startswith("OK, I will not follow")
        c.post("/api/instruct", json={"text": "the one on the right"})                  # no question open any more: not an answer
        assert not lp.focus.bound
        c.post("/api/instruct", json={"text": "track this person"})
        c.post("/api/instruct", json={"text": "mute alerts for an hour"})              # a command, not an answer: planned
        assert lp.submitted[-1] == "mute alerts for an hour" and not lp.focus.bound


def test_stop_following_ends_the_follow_by_words():
    assert A.stop_target("stop tracking this person") == "pointed" and A.stop_target("Stop following him.") == "pointed"
    assert A.stop_target("stop following P2") == "P2" and A.stop_target("unfollow everyone") == "all"
    assert A.stop_target("stop tracking") == "pointed" and A.stop_target("stop following the man in red") == "described"
    assert A.stop_target("tell me when P1 stops walking") is None and A.stop_target("track this person") is None
    system, seen = _people_system([{"id": 7, "box": LEFT}])
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track this person"})
        assert lp.focus.bound == {"P1": 7} and set(lp.following) == {"P1"}
        pre = c.post("/api/instruct/preview", json={"text": "stop tracking this person"})
        if pre.status_code != 404:
            assert pre.json()["mode"] == "select" and "stop following" in pre.json()["say"]
        c.post("/api/instruct", json={"text": "stop tracking this person"})
        assert lp.following == {} and lp.focus.bound == {} and lp.submitted == []
        assert [e for e in seen if e["type"] == "auto_select"][-1]["say"] == "Stopped following P1."
        c.post("/api/instruct", json={"text": "stop following him"})              # nobody followed: said, nothing planned
        assert any(e["type"] == "plan_error" and "Nobody is being followed" in e["say"] for e in seen) and lp.submitted == []


def test_this_person_again_after_a_tracker_switch_keeps_the_same_label():
    """The followed person P1 got a new tracker id (re-ID missed them a moment): "track this person" re-attaches P1, never a P2."""
    system, _seen = _people_system([{"id": 7, "box": LEFT}])
    lp = system.loop
    with _client(system) as c:
        c.get("/api/state")
        c.post("/api/instruct", json={"text": "track this person"})
        assert lp.focus.bound == {"P1": 7}
        lp.tracks.frames.append((1.5, [{"id": 9, "box": LEFT}]))      # the same person, a new tracker id
        lp.focus.lost.add("P1")
        c.post("/api/instruct", json={"text": "alert if this person doesnt drink water after 5 min"})
        assert lp.focus.bound == {"P1": 9} and lp.submitted[-1].startswith("P1: ")
