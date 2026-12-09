"""T104: live per-person attribution with BAC-4B: the server's `attrib` message, the client's threshold / veto / fallback logic,
the box lookup by time and the reuse of modal_attrib's crop helpers. Stubs only: no model, no Modal, no download."""
import json
import math
import sys
import threading
import types

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from test_watch import FakeClock, Stub
from test_watch_focus import PLANS, JBuf, Tracks, person

import modal_attrib as MA
from secondlook.watch import confirm as C
from secondlook.watch import focus as F
from secondlook.watch.loop import WatchCfg, WatchLoop, attrib_phrase


def jpg(w=160, h=90, color=(40, 80, 120)):
    img = np.full((h, w, 3), color, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def ring_with_frames(t_last=6.0, step=0.25, session="s"):
    rings = C.SessionRings()
    j = jpg()
    rings.push(session, [(k * step, j) for k in range(int(t_last / step) + 1)])
    return rings


TRACKS = {"P1": [[k * 0.5, 10, 10, 50, 80] for k in range(13)],
          "P2": [[k * 0.5, 100, 10, 140, 80] for k in range(13)]}


def service(**kw):
    stub = C.StubAttribScore(delay_s=0.0, **kw)
    return C.AttribService(ring_with_frames(), C.ModelGate(), stub), stub


# ---------------------------------------------------------------------------------------------- server
def test_message_format_and_reply():
    svc, stub = service(cycle=(0.8, 0.1))
    hdr = {"op": "attrib", "id": 5, "session": "s", "t_end": 6.0, "phrase": "is opening a door", "people": TRACKS, "size": [160, 90]}
    res = C.ws_dispatch(hdr, b"", None, None, lambda s: None, attrib=svc)
    assert res["p_yes"] == {"P1": 0.8, "P2": 0.1} and res["attrib_s"] >= 0 and res["frames"] == 8
    assert [c["people"] for c in stub.calls] == [["P1"], ["P2"]]       # T106: one person per forward, in the order sent
    call = stub.calls[0]
    assert call["n_frames"] == 8 and call["phrase"] == "is opening a door" and call["size"] == [160, 90]


def test_people_are_asked_in_the_order_sent_and_batched_is_an_option():
    svc, stub = service()
    svc.run("s", {"t_end": 6.0, "phrase": "x", "people": {"P2": TRACKS["P2"], "P1": TRACKS["P1"]}})
    assert [c["people"] for c in stub.calls] == [["P2"], ["P1"]]
    svc2, stub2 = service()
    svc2.batched = True
    svc2.run("s", {"t_end": 6.0, "phrase": "x", "people": TRACKS})
    assert [c["people"] for c in stub2.calls] == [["P1", "P2"]]


def test_a_confirm_queued_mid_attribution_runs_before_the_next_person():
    order, started, release = [], threading.Event(), threading.Event()

    def score(jpegs, times, people, size, phrase):
        name = next(iter(people))
        order.append(f"attrib {name}")
        if name == "P1":
            started.set()
            assert release.wait(5)
        return {name: 0.5}
    svc = C.AttribService(ring_with_frames(), C.ModelGate(), score)
    res: dict = {}
    t_a = threading.Thread(target=lambda: res.update(svc.run("s", {"t_end": 6.0, "phrase": "x", "people": TRACKS})))
    t_a.start()
    assert started.wait(5)

    def confirm():
        with svc.gate:
            order.append("confirm")
    t_c = threading.Thread(target=confirm)
    t_c.start()
    for _ in range(200):                   # the confirm is queued behind P1's forward
        if svc.gate.waiting:
            break
        threading.Event().wait(0.01)
    assert svc.gate.waiting == 1
    release.set()
    t_a.join(10)
    t_c.join(10)
    assert order == ["attrib P1", "confirm", "attrib P2"] and sorted(res["p_yes"]) == ["P1", "P2"]


def test_eight_frames_evenly_over_the_last_four_seconds():
    assert C.attrib_times(6.0) == pytest.approx([2.0 + 4.0 * i / 7 for i in range(8)])
    seen = []
    rings = ring_with_frames()
    svc = C.AttribService(rings, C.ModelGate(), lambda j, t, p, s, ph: seen.append(t) or {"P1": 0.5})
    svc.run("s", {"t_end": 6.0, "phrase": "x", "people": {"P1": TRACKS["P1"]}})
    assert len(seen[0]) == 8 and seen[0][0] == pytest.approx(2.0, abs=0.13) and seen[0][-1] == pytest.approx(6.0, abs=0.13)


def test_a_short_ring_is_clamped_and_a_tiny_one_is_a_ring_miss():
    seen = []
    svc = C.AttribService(ring_with_frames(t_last=2.5), C.ModelGate(), lambda j, t, p, s, ph: seen.append(t) or {"P1": 0.5})
    res = svc.run("s", {"t_end": 2.5, "phrase": "x", "people": {"P1": TRACKS["P1"]}})
    assert res["clamped"] is True and res["span_s"] == pytest.approx(2.5) and res["frames"] == 8
    assert len(seen[0]) == 8 and seen[0][0] == pytest.approx(0.0, abs=0.01) and seen[0][-1] == pytest.approx(2.5, abs=0.01)
    svc2 = C.AttribService(ring_with_frames(t_last=0.6), C.ModelGate(), lambda j, t, p, s, ph: {"P1": 0.5})
    assert svc2.run("s", {"t_end": 0.6, "phrase": "x", "people": {"P1": TRACKS["P1"]}})["error"] == "ring_miss"
    svc3 = C.AttribService(ring_with_frames(t_last=2.5), C.ModelGate(), lambda j, t, p, s, ph: {"P1": 0.5})
    assert svc3.run("s", {"t_end": 4.0, "phrase": "x", "people": {"P1": TRACKS["P1"]}})["error"] == "ring_miss"


def test_a_full_ring_is_not_clamped():
    svc, _ = service()
    res = svc.run("s", {"t_end": 6.0, "phrase": "x", "people": {"P1": TRACKS["P1"]}})
    assert "clamped" not in res and "span_s" not in res


def test_ping_reports_off_loading_ready():
    assert C.ws_dispatch({"op": "ping"}, b"", None, None, lambda s: None)["attrib"] == "off"
    svc = C.AttribService(C.SessionRings(), C.ModelGate())
    assert svc.status == "off"
    go, started = threading.Event(), threading.Event()

    def loader():
        started.set()
        go.wait(5)
        return lambda *a: {}
    svc.load(loader)
    started.wait(5)
    assert C.ws_dispatch({"op": "ping"}, b"", None, None, lambda s: None, attrib=svc)["attrib"] == "loading"
    with pytest.raises(ValueError, match="attrib is loading"):
        C.ws_dispatch({"op": "attrib", "t_end": 1.0, "phrase": "x", "people": TRACKS}, b"", None, None, lambda s: None, attrib=svc)
    go.set()
    for _ in range(100):
        if svc.status == "ready":
            break
        threading.Event().wait(0.02)
    assert C.ws_dispatch({"op": "ping"}, b"", None, None, lambda s: None, attrib=svc)["attrib"] == "ready"


def test_attrib_off_without_a_service_and_a_failed_load_turns_it_off():
    with pytest.raises(ValueError, match="attrib is off"):
        C.ws_dispatch({"op": "attrib", "t_end": 1.0, "phrase": "x", "people": TRACKS}, b"", None, None, lambda s: None)
    svc = C.AttribService(C.SessionRings(), C.ModelGate())

    def bad():
        raise RuntimeError("no weights")
    svc.load(bad)
    for _ in range(100):
        if svc.status != "loading":
            break
        threading.Event().wait(0.02)
    assert svc.status == "off" and "no weights" in svc.error


def test_bad_requests_ring_miss_and_busy_gate():
    svc, _ = service()
    for people in ({}, {"P1": []}, {f"P{i}": TRACKS["P1"] for i in range(5)}, "x"):
        with pytest.raises(ValueError):
            svc.run("s", {"t_end": 6.0, "phrase": "x", "people": people})
    with pytest.raises(ValueError):
        svc.run("s", {"t_end": 6.0, "phrase": " ", "people": TRACKS})
    assert svc.run("s", {"t_end": 60.0, "phrase": "x", "people": TRACKS})["error"] == "ring_miss"
    assert svc.run("other", {"t_end": 6.0, "phrase": "x", "people": TRACKS})["error"] == "ring_miss"
    svc.gate.waiting = 1                      # a confirm is queued: attribution does not take the GPU lock
    svc.wait_s = 0.2
    assert svc.run("s", {"t_end": 6.0, "phrase": "x", "people": TRACKS}) == {"error": "busy"}
    svc.gate.waiting = 0
    assert "p_yes" in svc.run("s", {"t_end": 6.0, "phrase": "x", "people": TRACKS})


def test_attrib_over_the_websocket_and_the_client_method():
    from fastapi.testclient import TestClient
    svc, _ = service(cycle=(0.7,))
    app = C.make_ws_app("tok", lambda *a: {}, lambda *a: {}, lambda s: None, attrib=svc)
    with TestClient(app) as tc, tc.websocket_connect("/ws") as ws:
        ws.send_bytes(C.pack_msg({"op": "auth", "token": "tok"}))
        assert json.loads(ws.receive_text())["ok"]
        ws.send_bytes(C.pack_msg({"op": "ping", "id": 1}))
        assert json.loads(ws.receive_text())["result"]["attrib"] == "ready"
        ws.send_bytes(C.pack_msg({"op": "attrib", "id": 2, "session": "s", "t_end": 6.0, "phrase": "is x", "people": TRACKS}))
        m = json.loads(ws.receive_text())
        assert m["id"] == 2 and m["ok"] and m["result"]["p_yes"] == {"P1": 0.7, "P2": 0.7} and "attrib_s" in m["result"]


# ---------------------------------------------------------------------------------------------- box lookup, decision
def test_box_lookup_takes_the_nearest_box_in_time():
    tr = [[0.0, 1, 1, 2, 2], [2.0, 5, 5, 6, 6], [4.0, 9, 9, 10, 10]]
    assert C.nearest_box(tr, -3.0) is None
    assert C.nearest_box(tr, 0.4) == [1, 1, 2, 2]
    assert C.nearest_box(tr, 1.5) == [5, 5, 6, 6]
    assert C.nearest_box(tr, 3.5) == [9, 9, 10, 10]
    assert C.nearest_box(list(reversed(tr)), 2.1) == [5, 5, 6, 6]
    assert C.nearest_box([], 1.0) is None
    assert C.nearest_box(tr, -3.0, max_gap=None) == [1, 1, 2, 2]


def test_decision_person_rule_and_scene_rule():
    p = {"P1": 0.5, "P2": 0.49, "P3": 0.9}
    assert C.attrib_decision(p, "P1") == (True, ["P1"])              # >= thr
    assert C.attrib_decision(p, "P2") == (False, [])
    assert C.attrib_decision(p, "P2", thr=0.4) == (True, ["P2"])
    assert C.attrib_decision(p, None) == (True, ["P1", "P3"])
    assert C.attrib_decision({"P1": 0.1, "P2": 0.2}, None) == (False, [])
    assert C.attrib_decision({"P1": 0.9}, "P2") == (False, [])        # asked about a person that was not answered


def test_attrib_tracks_use_the_boxes_of_the_outlines():
    clk = FakeClock()
    clk.t = 110.0
    tr = Tracks(clk, [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)])
    sp = F.SessionPeople(tr)
    sp.select_id(7, check=False)
    sp.select_id(9, check=False)
    people, size = sp.attrib_tracks(100.0, 8.0)
    assert sorted(people) == ["P1", "P2"] and size == [320, 180]
    rows = people["P1"]
    assert rows[0][0] == pytest.approx(4.0) and rows[-1][0] == pytest.approx(8.0) and rows[0][1:] == [20.0, 40.0, 80.0, 150.0]
    assert F.SessionPeople(tr).attrib_tracks(100.0, 8.0) == ({}, None)      # nobody selected


# ---------------------------------------------------------------------------------------------- crop helpers
@pytest.fixture
def mv(monkeypatch):
    monkeypatch.setenv("LV_MODAL_GPU_OK", "1")      # the module's deploy-time guard; nothing runs on Modal here
    import modal_vjlm_confirm
    return modal_vjlm_confirm


def test_crop_helpers_are_the_ones_of_modal_attrib(mv):
    MV = mv
    for box, w, h in (((100, 50, 140, 150), 320, 180), ((0, 0, 40, 40), 320, 180), ((318, 178, 320, 180), 320, 180)):
        assert MV.crop_box(box, w, h) == MA.crop_box(box, w, h)
    for w, h in ((300, 150), (40, 400), (448, 448), (1, 1)):
        assert MV.fit_long_side(w, h) == MA.fit_long_side(w, h)
    assert MV.question("crop", "is opening a door") == MA.question("crop", "is opening a door")
    assert (MV.N_FRAMES, MV.WINDOW_S, MV.CROP_SCALE, MV.LONG_SIDE, MV.LETTERS) == (MA.N_FRAMES, MA.WINDOW_S, MA.CROP_SCALE, MA.LONG_SIDE, MA.LETTERS)
    for lg in ([1.0, 2.0, 3.0], [5.0, -1.0, 0.0], [0.0, 0.0, 0.0]):
        assert MV.p_yes(lg) == pytest.approx(MA.p_yes(lg))


def test_person_crops_follow_the_person_box_in_ring_pixels(mv):
    MV = mv
    img = np.full((90, 160, 3), 20, np.uint8)
    img[10:80, 100:140] = (250, 250, 250)                              # P2's body in the ring frame
    j = cv2.imencode(".jpg", img)[1].tobytes()
    size = [320, 180]                                                  # the client's frame is twice as large
    people = {"P2": [[0.0, 200, 20, 280, 160]]}
    out = MV.person_crops([j, j], [0.0, 1.0], people, size)
    assert sorted(out) == ["P2"] and len(out["P2"]) == 2
    c = np.asarray(out["P2"][0])
    assert max(c.shape[:2]) == MV.LONG_SIDE and c.mean() > 110         # mostly the bright body, not the dark background


# ---------------------------------------------------------------------------------------------- the loop
def attrib_loop(answers=None, default=0.5, fail=None, rules=("P1", "P2"), select=(7, 9), thr=0.5, policy="once",
                on_error="open", fail_n=None):
    clk = FakeClock()
    fr = [(100.0 + 0.25 * k, [person(7, (20, 40, 80, 150)), person(9, (200, 40, 260, 150))]) for k in range(80)]
    tr = Tracks(clk, fr)
    be = C.StubConfirmer(default=0.9)
    be.attrib_answers, be.attrib_default, be.attrib_fail, be.attrib_fail_n = answers or {}, default, fail, fail_n
    st = Stub(clk, PLANS, yes=lambda q, k: 0.9)
    ev: list = []
    sp = F.SessionPeople(tr)
    loop = WatchLoop(st, clk, JBuf(), ev.append, WatchCfg(), tracks=tr, focus=sp, confirm=C.ConfirmService(be), attrib="bac",
                     attrib_thr=thr, policy=policy, attrib_on_error=on_error)
    for i in select:
        sp.select_id(i, check=False)
    for r in rules:
        loop.submit(f"{r}: tell me when someone opens the door" if r else "tell me when someone opens the door")
    return be, ev, loop


def run(loop, until=10.0):
    loop.run(until_s=until)
    loop.finish_confirms(5.0)


def of(ev, t):
    return [e for e in ev if e["type"] == t]


def test_person_rule_is_sent_only_for_the_person_who_acts():
    be, ev, loop = attrib_loop({"P1": 0.83, "P2": 0.12})
    run(loop)
    assert {e["person"] for e in of(ev, "alert")} == {"P1"}
    a = of(ev, "alert")[0]
    assert a["attrib_p"] == 0.83 and a["attrib_s"] == 0.01 and "people" not in a
    v = of(ev, "attrib_veto")
    assert v and {e["person"] for e in v} == {"P2"} and v[0]["reason"] == "low_p" and v[0]["attrib_p"] == 0.12
    assert v[0]["thr"] == 0.5 and v[0]["p_yes"] == {"P2": 0.12}
    assert sorted(sorted(c["people"]) for c in be.attrib_calls) == [["P1"], ["P2"]]   # T106: only the scoped person of each alert
    call = next(c for c in be.attrib_calls if "P1" in c["people"])
    assert call["phrase"] == "is opening a door" and call["size"] == [320, 180]
    assert all(len(r) == 5 for r in call["people"]["P1"]) and call["t_end"] > 0
    assert not of(ev, "attrib_fallback")


def test_threshold_is_inclusive_and_configurable():
    _, ev, loop = attrib_loop({"P1": 0.5, "P2": 0.49})
    run(loop)
    assert {e["person"] for e in of(ev, "alert")} == {"P1"}
    _, ev, loop = attrib_loop({"P1": 0.5, "P2": 0.49}, thr=0.6)
    run(loop)
    assert not of(ev, "alert") and {e["person"] for e in of(ev, "attrib_veto")} == {"P1", "P2"}


def test_scene_rule_lists_the_people_who_did_it_or_is_vetoed():
    be, ev, loop = attrib_loop({"P1": 0.2, "P2": 0.9}, rules=(None,))
    run(loop)
    al = of(ev, "alert")
    assert al and all(a["people"] == ["P2"] and a["attrib_p"] == {"P1": 0.2, "P2": 0.9} for a in al)
    assert al[0]["person"] == "P2" and sorted(be.attrib_calls[0]["people"]) == ["P1", "P2"]
    be, ev, loop = attrib_loop({"P1": 0.2, "P2": 0.3}, rules=(None,))
    run(loop)
    assert not of(ev, "alert")
    v = of(ev, "attrib_veto")
    assert v and v[0]["reason"] == "none_above_thr" and v[0]["attrib_p"] == {"P1": 0.2, "P2": 0.3}


def test_a_veto_keeps_the_rule_armed_and_asks_again():
    _be, ev, loop = attrib_loop({"P1": 0.1, "P2": 0.1}, rules=("P1",), policy="while")
    run(loop, 14.0)
    assert not of(ev, "alert") and len(of(ev, "attrib_veto")) >= 2      # policy "while": not disarmed by a veto


def test_nobody_selected_means_no_attribution():
    be, ev, loop = attrib_loop(select=(), rules=(None,))
    run(loop)
    assert of(ev, "alert") and not be.attrib_calls
    assert all("attrib_p" not in a and "people" not in a for a in of(ev, "alert")) and not of(ev, "attrib_veto")


def test_fallback_open_behaves_as_outline_and_is_logged():
    be, ev, loop = attrib_loop(fail=TimeoutError("no answer in 5 s"))
    run(loop)
    assert {e["person"] for e in of(ev, "alert")} == {"P1", "P2"}       # both go out, as with outlines
    fb = of(ev, "attrib_fallback")
    assert len(fb) == 2 and all("TimeoutError" in e["reason"] and e["kind"] == "timeout" for e in fb)
    assert all("attrib_p" not in a for a in of(ev, "alert")) and not of(ev, "attrib_veto")
    assert loop.attrib_stats["fallbacks"] == 2 and len(be.attrib_calls) == 2


def test_ring_miss_is_retried_once_after_waiting_for_a_push():
    waits: list = []

    class Pusher:
        def wait_ack(self, end, lag_s=0.5, max_s=1.5):
            waits.append((end, lag_s, max_s))
            return 0.0
    be, ev, loop = attrib_loop({"P1": 0.9}, fail=RuntimeError("attrib: ring_miss"), rules=("P1",), fail_n=1, on_error="hold")
    loop.confirm.pusher = Pusher()
    run(loop)
    assert of(ev, "alert") and not of(ev, "attrib_fallback") and not of(ev, "attrib_veto")
    assert len(be.attrib_calls) == 2 and len(waits) == 1 and waits[0][2] == 1.5 and waits[0][1] == 0.0
    assert be.attrib_calls[0]["t_end"] == be.attrib_calls[1]["t_end"] == waits[0][0]


def test_ring_miss_twice_falls_back_hold_vetoes_open_sends():
    be, ev, loop = attrib_loop(fail=RuntimeError("attrib: ring_miss"), rules=("P1",), on_error="hold")
    run(loop)
    assert not of(ev, "alert") and len(be.attrib_calls) % 2 == 0           # every alert: the call and one retry
    v = of(ev, "attrib_veto")
    assert v and all(e["reason"] == "attrib_error" and e["person"] == "P1" for e in v)
    assert all(e["kind"] == "ring_miss" for e in of(ev, "attrib_fallback")) and loop.attrib_stats["vetoed"] == len(v)
    be, ev, loop = attrib_loop(fail=RuntimeError("attrib: ring_miss"), rules=("P1",), on_error="open")
    run(loop)
    assert of(ev, "alert") and not of(ev, "attrib_veto") and of(ev, "attrib_fallback")


def test_hold_is_the_default_and_vetoes_loading_timeout_and_a_plain_confirmer():
    clk = FakeClock()
    assert WatchLoop(Stub(clk, {}), clk, JBuf(), lambda e: None, WatchCfg(), attrib="bac").attrib_on_error == "hold"
    with pytest.raises(ValueError):
        WatchLoop(Stub(clk, {}), clk, JBuf(), lambda e: None, WatchCfg(), attrib="bac", attrib_on_error="nope")
    for exc, kind in ((ValueError("attrib is loading"), "loading"), (TimeoutError("x"), "timeout")):
        _be, ev, loop = attrib_loop(fail=exc, rules=("P1",), on_error="hold")
        run(loop)
        assert not of(ev, "alert") and of(ev, "attrib_veto")[0]["reason"] == "attrib_error"
        assert of(ev, "attrib_fallback")[0]["kind"] == kind
    _be, ev, loop = attrib_loop(on_error="hold")
    loop.confirm.backend = object()
    run(loop)
    assert not of(ev, "alert") and of(ev, "attrib_veto")[0]["reason"] == "attrib_error"


def test_the_client_timeout_is_five_seconds():
    assert C.ATTRIB_TIMEOUT_S == 5.0


def test_server_off_stops_asking():
    be, ev, loop = attrib_loop(fail=RuntimeError("ValueError: attrib is off (deploy with LV_ATTRIB=bac)"), rules=("P1",))
    run(loop, 14.0)
    assert of(ev, "alert") and len(be.attrib_calls) == 1 and len(of(ev, "attrib_fallback")) == 1


def test_a_plain_confirmer_without_attribution_is_a_fallback():
    _be, ev, loop = attrib_loop()
    loop.confirm.backend = object()
    run(loop)
    assert of(ev, "alert") and len(of(ev, "attrib_fallback")) == 2      # one per alert, T108


def test_other_attrib_modes_unchanged_and_bac_is_accepted():
    clk = FakeClock()
    WatchLoop(Stub(clk, {}), clk, JBuf(), lambda e: None, WatchCfg(), attrib="bac")
    with pytest.raises(ValueError):
        WatchLoop(Stub(clk, {}), clk, JBuf(), lambda e: None, WatchCfg(), attrib="nope")
    be, ev, loop = attrib_loop({"P1": 0.1, "P2": 0.1})
    loop.attrib = "outline"
    run(loop)
    assert {e["person"] for e in of(ev, "alert")} == {"P1", "P2"} and not be.attrib_calls


def test_attrib_phrase():
    assert attrib_phrase("Is someone opening a door?") == "is opening a door"
    assert attrib_phrase("Is a person drinking?") == "is drinking"
    assert attrib_phrase("Does anyone wave?") == ""
    assert attrib_phrase("Is the door opening?") == ""
    assert attrib_phrase("Is it true that someone drinks?") == "drinks"      # T242 (C-1): not "Is it true that this person Is it true ..."
    assert attrib_phrase("Is it true that a man falls?") == "falls"
    assert attrib_phrase("Is it true that he falls?") == "falls"


# ------------------------------------------------------------------------------------------ T242: person rules in the loop (audit C)
def _pc(**kw):
    from test_attrib_periodic import pc_loop, tick
    be, ev, loop, clk = pc_loop(**kw)
    return be, ev, loop, clk, tick


def test_t242_person_only_rules_still_get_their_alert_sentence():
    _be, ev, loop, clk, tick = _pc(answers={"P1": 0.9}, shadow=False)
    tick(loop, clk)
    assert of(ev, "alert") and of(ev, "alert")[0]["source"] == "person_check"
    loop._window(loop._rel())                                 # C-7: the window path idles (no scored rule) but writes the sentence
    s = of(ev, "alert_sentence")
    assert s and s[0]["labels"] == [of(ev, "alert")[0]["label"]] and not loop._sentence_q


def test_t242_the_sentence_queue_is_capped():
    from secondlook.watch.loop import MAX_SENTENCE_WINDOWS
    _be, ev, loop, _clk, _tick = _pc(answers={"P1": 0.9}, shadow=False)
    for k in range(MAX_SENTENCE_WINDOWS + 3):
        win = {"end": float(k), "frames": [], "sentence": None, "ready": False, "sent": set(), "labels": [], "queued": False}
        loop._emit_alert({"t": 100.0 * k, "label": f"r{k}", "p_yes": 0.9}, {"_win": win, "t_window_end": 0.0})
    assert len(loop._sentence_q) == MAX_SENTENCE_WINDOWS and len(of(ev, "alert_sentence_skipped")) == 3


def test_t242_no_person_check_on_a_frozen_stream():
    be, ev, loop, clk, tick = _pc(answers={"P1": 0.9})
    loop.cfg.stale_s = 1.0
    newest = clk.now() - 5.0
    loop.buf.last_time = lambda: newest                      # C-8: the phone slept: the last frame is 5 s old
    for _ in range(4):
        tick(loop, clk, 0.5)
    assert be.attrib_calls == [] and not of(ev, "person_check")
    loop.buf.last_time = clk.now
    tick(loop, clk, 0.5)
    assert len(be.attrib_calls) == 1


def test_t242_a_person_without_rules_is_released():
    _be, ev, loop, _clk, _tick = _pc(rules=("P1",))
    label = next(w.label for w in loop.items if w.scope == "P1")
    assert loop.remove_rule(label)
    assert "P1" not in loop.focus.bound and "P2" in loop.focus.bound      # C-12: P2 had no rule: a tap selected them, they stay
    assert [e["person"] for e in of(ev, "person_released")] == ["P1"]
    loop.focus.lost_longer = lambda s: ["P2"]                 # lost for longer than the label window
    loop._release_lost(0.0)
    assert not loop.focus.bound and of(ev, "person_released")[-1]["reason"] == "lost"


def test_t242_a_camera_switch_resets_the_labels_and_rules_wait_then_resume():
    _be, ev, loop, _clk, _tick = _pc(rules=("P1",))

    class Stable:
        resets = 0

        def reset(self):
            Stable.resets += 1

        def take_switches(self):
            return []

    class Labels:
        stable = Stable()

        def visible(self):
            return {"P1": 7}
    loop.labels = Labels()
    loop.buf.clear = lambda: None                             # the stand-in buffer has no frames to forget
    loop.reset()
    assert Stable.resets == 1 and loop.waiting() == ["P1"]  # C-5: the old track -> label table is gone, P1's rule waits
    assert [w.get("waiting") for w in loop.state()["watch"]] == [True]
    assert loop._reselect(list(loop.items), 0.0) and loop.focus.bound == {"P1": 7}
    assert of(ev, "person_reselected")[0]["person"] == "P1" and loop.waiting() == []


def test_t242_an_id_switch_releases_the_selection_of_that_track():
    _be, ev, loop, _clk, _tick = _pc(rules=("P1",))

    class Labels:
        class stable:
            @staticmethod
            def take_switches():
                return [(7, "P1", 1.0), (9, "P5", 1.0)]
    loop.labels = Labels()
    loop._release_switched(0.0)
    assert "P1" not in loop.focus.bound and "P2" in loop.focus.bound       # C-3: P2 is bound to track 9, not to P5
    assert [e["person"] for e in of(ev, "person_switched")] == ["P1"] and loop.waiting() == ["P1"]


def test_t242_two_people_and_noise_are_answered_aloud():
    from secondlook.watch.plan import NOT_INSTRUCTION, FastPlanner
    _be, ev, loop, clk, _tick = _pc(rules=())
    loop.be = FastPlanner(loop.be, log=lambda *a, **k: None)
    loop._instruct("watch P1 and P2 for waving", clk.now())
    loop._instruct("Thank you for watching.", clk.now())
    errs = of(ev, "plan_error")
    assert [e["say"] for e in errs] == [F.ONE_PERSON, NOT_INSTRUCTION] and not loop.items


# ------------------------------------------------------------------------------------------ T113: server window clamp
def _ring(times):
    r = C.SessionRings()
    r.push("s", [(t, b"j%.2f" % t) for t in times])
    return r


def test_t113_server_clamps_a_window_starting_before_the_oldest_frame(mv):
    r = _ring([1.0 + 0.25 * k for k in range(13)])          # 1.0 .. 4.0
    assert isinstance(r.select("s", (0.0, 4.0)), dict)      # the unclamped select misses
    jpegs, times = mv.select_clamped(r, "s", (0.0, 4.0))
    assert len(jpegs) == len(times) > 1 and jpegs[0] == b"j1.00" and jpegs[-1] == b"j4.00"      # frames 1.0 .. 4.0


def test_t113_server_keeps_ring_miss_without_one_second_inside_or_outside_the_ring(mv):
    r = _ring([1.0 + 0.25 * k for k in range(9)])           # 1.0 .. 3.0
    assert mv.select_clamped(r, "s", (-2.0, 1.5))["error"] == "ring_miss"      # 0.5 s inside the request
    assert mv.select_clamped(r, "s", (-5.0, 0.5))["error"] == "ring_miss"      # entirely before the ring
    assert mv.select_clamped(C.SessionRings(), "s", (0.0, 4.0))["error"] == "ring_miss"      # empty ring


# ------------------------------------------------------------------------------------------ T134: BAC-4B on vLLM
# No GPU and no vllm import at module load: the engine, the processor and the model are fakes.
LETTER_IDS = [3, 4, 5]                      # A, B, C in the fake vocabulary of 8 tokens


class _Inputs(dict):
    def to(self, _device):
        return self


class FakeProc:
    """Processor stand-in: the chat template returns a string that records its arguments, so two paths that build the same request give
    the same string."""

    def __init__(self):
        self.tokenizer = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [LETTER_IDS["ABC".index(s)]],
                                               padding_side="right")
        self.image_processor = types.SimpleNamespace(size={"shortest_edge": 64, "longest_edge": 10 ** 9})

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        return json.dumps([msgs, tokenize, add_generation_prompt, enable_thinking])

    def __call__(self, text, images, padding=False, return_tensors="pt"):
        return _Inputs(chat=text, input_ids=[list(range(1000 + 7 * len(images)))], n_images=len(images))


class FakeHfModel:
    """The Transformers model: the k-th row it is asked for gets the k-th row of `table` as its logits over the fake vocabulary."""
    device = "cpu"

    def __init__(self, table):
        self.table, self.k, self.chats = table, 0, []

    def __call__(self, chat, input_ids=None, n_images=0, logits_to_keep=1):
        rows = []
        for c in chat:
            self.chats.append(c)
            rows.append(self.table[self.k])
            self.k += 1
        return types.SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32)[:, None, :])


class FakeLlm:
    """The vLLM engine: the k-th request gets the log-softmax of the k-th row of `table` over the whole vocabulary as its top log-probs."""

    def __init__(self, table, drop=()):
        self.table, self.k, self.requests, self.calls, self.drop = table, 0, [], [], drop

    def generate(self, reqs, sampling, use_tqdm=True):
        self.calls.append(len(reqs))
        outs = []
        for r in reqs:
            self.requests.append(r)
            lp = torch.log_softmax(torch.tensor(self.table[self.k], dtype=torch.float64), 0).tolist()
            self.k += 1
            top = {i: types.SimpleNamespace(logprob=x) for i, x in enumerate(lp) if i not in self.drop}
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[top])]))
        return outs


TABLE = [[0.1, -2.0, 0.3, 2.0, 0.5, 1.0, -1.0, 0.0], [0.0, 0.2, -0.4, -1.0, 1.5, 0.25, 0.9, -0.3]]


def two_people_args():
    j = jpg()
    return [j] * 8, [k * 0.5 for k in range(8)], {"P1": TRACKS["P1"], "P2": TRACKS["P2"]}, [160, 90], "is opening a door"


def test_t134_env_selection(mv):
    assert [mv.attrib_mode(v) for v in (None, "", "off", "bac", "bac_vllm", "x")] == ["off", "off", "off", "bac", "bac_vllm", "off"]
    assert mv.ATTRIB_MODES == ("off", "bac", "bac_vllm")
    assert mv.bac_gpu_util({}) == 0.50 and mv.bac_gpu_util({"LV_BAC_GPU_UTIL": "0.4"}) == 0.4
    for bad in ("0", "1.5", "-0.1"):
        with pytest.raises(ValueError, match="LV_BAC_GPU_UTIL"):
            mv.bac_gpu_util({"LV_BAC_GPU_UTIL": bad})


def test_t134_start_order_engine_then_vjlm_then_sam_and_free_memory_is_printed(mv):
    order, lines = [], []
    free = iter([20000, 9000, 6000, 2500])

    def step(name):
        return lambda: order.append(name) or f"<{name}>"
    out = mv.load_models(mv.model_steps("bac_vllm", step("engine"), step("vjlm"), step("sam")), lambda: next(free), lines.append)
    assert order == ["engine", "vjlm", "sam"] and out == {"bac_vllm": "<engine>", "vjlm": "<vjlm>", "sam3": "<sam>"}
    assert [ln.split("free GPU memory ")[1] for ln in lines] == ["before any load: 20000 MiB", "after bac_vllm: 9000 MiB",
                                                                "after vjlm: 6000 MiB", "after sam3: 2500 MiB"]
    assert [n for n, _ in mv.model_steps("bac", step("engine"), step("vjlm"), step("sam"))] == ["vjlm", "sam3"]      # reference arm
    assert [n for n, _ in mv.model_steps("off", step("engine"), step("vjlm"))] == ["vjlm"]
    out = mv.load_models([("vjlm", lambda: 1)], lambda: None, lines.append)                    # no nvidia-smi
    assert out == {"vjlm": 1} and lines[-1].endswith("after vjlm: n/a")


def test_t134_copies_match_modal_bac_vllm(mv):
    import modal_bac_vllm as MB
    proc, j = FakeProc(), jpg()
    imgs = [Image.fromarray(cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))] * 8
    assert mv.make_request(proc, imgs, "is opening a door") == MB.make_request(proc, imgs, "is opening a door")
    assert mv.full_request_tokens(proc) == MB.full_request_tokens(proc)
    for top in ({3: -0.5, 4: -1.5, 5: -3.0}, {3: -0.5, 5: -3.0}, {7: -1.0}):
        assert mv.letter_logprobs(top, LETTER_IDS) == MB.letter_logprobs(top, LETTER_IDS)
    for lps in ([-0.5, -1.5, -3.0], [-0.5, -math.inf, -3.0], [-math.inf] * 3):
        assert mv.p_yes_from_logprobs(lps) == MB.p_yes_from_logprobs(lps)
    assert mv.batched_tokens(1650) == MB.batched_tokens(1650) and mv.image_size_limits({"longest_edge": 10 ** 9, "shortest_edge": 3}, 448) \
        == MB.image_size_limits({"longest_edge": 10 ** 9, "shortest_edge": 3}, 448)
    assert (mv.VLLM_PIN, mv.TRANSFORMERS_VLLM, mv.LOGPROBS, mv.MAX_MODEL_LEN, mv.PHRASE_MARGIN) == (
        MB.VLLM_PIN, MB.TRANSFORMERS_VLLM, MB.LOGPROBS, MB.MAX_MODEL_LEN, MB.PHRASE_MARGIN)
    assert mv.MERGED_PATH == f"{mv.V}{MB.MERGED_DIR}"


def test_t134_engine_settings_match_modal_bac_vllm(mv, monkeypatch):
    import modal_bac_vllm as MB
    made = []

    class Llm:
        def __init__(self, **kw):
            made.append(kw)

    class Sampling:
        def __init__(self, **kw):
            self.kw = kw
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=Llm, SamplingParams=Sampling))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=types.SimpleNamespace(
        from_pretrained=lambda path: FakeProc())))
    llm, sampling, ids, _proc, _sec = mv.make_engine(0.4, quant="none")      # T296: the BF16 opt-out (FP8: test_fp8_t296.py)
    _llm2, sampling2, ids2, _p2, _s2 = MB.make_engine("none", 0.4, 4, 0)
    mine, ref = made[0], made[1]
    assert mine.pop("model") == mv.MERGED_PATH and ref.pop("model") == MB.MERGED_PATH
    # T322: the live engine allows no video (MB's T133 video arm is offline only); by default (LV_BATCHED_PREFILL off) it keeps MB's one
    # full request + margin; with the switch on it batches 4 full requests (test_t322_engines)
    assert ref.pop("max_num_batched_tokens") == mine.pop("max_num_batched_tokens") == 1000 + 7 * 8 + 64
    assert mine.pop("limit_mm_per_prompt") == {"image": 8, "video": 0} and ref.pop("limit_mm_per_prompt") == {"image": 8, "video": 1}
    assert mine == ref and mine["gpu_memory_utilization"] == 0.4 and mine["max_num_seqs"] == 4
    assert mine["mm_processor_kwargs"] == {"size": {"shortest_edge": 64, "longest_edge": 448 * 448}}
    assert ids == ids2 == LETTER_IDS and sampling2.kw == {"max_tokens": 1, "temperature": 0.0, "logprobs": 20}
    assert sampling.kw == {"max_tokens": 1, "temperature": 0.0, "logprob_token_ids": LETTER_IDS}      # T322: the letters read exactly
    assert isinstance(llm, Llm)


@pytest.mark.parametrize("drop", [(), (5,)])       # (5,): the letter C is not among the top log-probs
def test_t134_vllm_scorer_equals_the_transformers_path(mv, drop):
    args = two_people_args()
    hf = object.__new__(mv.BacAttrib)
    hf.model, hf.proc, hf.ids, hf.batched, hf.oom = FakeHfModel(TABLE), FakeProc(), LETTER_IDS, False, 0
    ref = hf(*args)
    llm = FakeLlm(TABLE, drop)
    vl = mv.BacVllmAttrib(engine=(llm, object(), LETTER_IDS, FakeProc(), 0.0))
    got = vl(*args)
    if drop:         # C is absent: the score is the softmax over A and B alone
        ref = {n: mv.p_yes(row[3:5] + [-1e30]) for n, row in zip(("P1", "P2"), TABLE, strict=True)}
        assert vl.missing == 2
    assert sorted(got) == sorted(ref) == ["P1", "P2"]
    assert got == pytest.approx(ref, abs=1e-9)
    assert [r["prompt"] for r in llm.requests] == hf.model.chats          # the same request text, person by person
    assert all(len(r["multi_modal_data"]["image"]) == 8 for r in llm.requests) and llm.calls == [2]
    assert not vl.batched and vl.oom == 0


def test_t134_attrib_service_calls_the_engine_once_per_person_under_the_gate(mv):
    llm = FakeLlm(TABLE * 2)
    vl = mv.BacVllmAttrib(engine=(llm, object(), LETTER_IDS, FakeProc(), 0.0))
    svc = C.AttribService(ring_with_frames(), C.ModelGate(), vl)
    res = svc.run("s", {"t_end": 6.0, "phrase": "is opening a door", "people": TRACKS, "size": [160, 90]})
    assert sorted(res["p_yes"]) == ["P1", "P2"] and res["frames"] == 8 and llm.calls == [1, 1]      # T106: one person per forward
    svc.batched = vl.batched = True
    assert sorted(svc.run("s", {"t_end": 6.0, "phrase": "x", "people": TRACKS, "size": [160, 90]})["p_yes"]) == ["P1", "P2"]
    assert llm.calls == [1, 1, 2]


def test_t134_gpu_peak_and_percentile(mv):
    assert mv.percentile([3.0, 1.0, 2.0], 50) == 2.0 and mv.percentile([1.0, 2.0], 95) == pytest.approx(1.95) and mv.percentile([5.0], 95) == 5.0
    reads = iter([100, 900, 400, None, 300, 300, 300, 300])
    pk = mv.GpuPeak(read=lambda: next(reads, 50), period_s=0.01)
    pk.sample()
    pk.sample()
    pk.sample()
    pk.sample()
    assert pk.peak == 900
