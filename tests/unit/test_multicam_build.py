"""Multi-camera, commit 3 (docs/MULTICAM_DESIGN.md): two Watches from `build_watch(..., cam_key, primary)` on the stub confirmer."""
import time

from test_build_watch import Backend, GenSource, opts

from secondlook.watch import build as B


def _two(tmp_path, *extra):
    a = opts("--confirm", "stub", "--events", str(tmp_path / "events.jsonl"), *extra)
    a.person_check = "periodic"      # as the per-person default of the live server (resolve_opts needs --track for it)
    w1 = B.build_watch(a, GenSource(), Backend())
    w2 = B.build_watch(a, GenSource(), Backend(), cam_key="cam-b", primary=False)
    return a, w1, w2


def test_each_camera_has_its_own_service_loop_and_buffer(tmp_path):
    _, w1, w2 = _two(tmp_path)
    try:
        assert w1.confirm is not w2.confirm and w1.buffer is not w2.buffer and w1.loop is not w2.loop
        assert w1.loop.confirm is w1.confirm and w2.loop.confirm is w2.confirm
        assert w1.confirm.is_live == w1.loop._token_live and w2.confirm.is_live == w2.loop._token_live
        assert w1.confirm.is_live != w2.confirm.is_live
        assert w1.confirm.pusher.buf is w1.buffer and w2.confirm.pusher.buf is w2.buffer
        assert (w1.cam_key, w1.primary, w1.loop.camera_id) == ("", True, "")
        assert (w2.cam_key, w2.primary, w2.loop.camera_id) == ("cam-b", False, "cam-b")
    finally:
        w1.stop(drain_s=0.1)
        w2.stop(drain_s=0.1)


def test_a_token_of_loop_a_is_never_delivered_to_loop_b(tmp_path):
    _, w1, w2 = _two(tmp_path, "--no-confirm-keep-warm")
    try:
        for w in (w1, w2):
            w.confirm.backend.delay_s = 0.0
        with w1.loop._plock:
            w1.loop.pending[7] = {"epoch": w1.loop._session_epoch}      # loop A holds token 7 (its run thread is not started)
        w1.confirm.submit("k", 7, [b"x"], [0.0], ["Is someone opening a door?"])
        got, t0 = [], time.monotonic()
        while not got and time.monotonic() - t0 < 5.0:
            got = w1.confirm.poll(0.1)
        assert [g[0] for g in got] == [7]
        time.sleep(0.2)
        assert w2.confirm.poll(0.1) == [] and w2.confirm.outstanding() == 0
        assert w2.confirm.backend.calls == []
    finally:
        with w1.loop._plock:
            w1.loop.pending.pop(7, None)      # the placeholder is not a real pending confirm
        w1.stop(drain_s=0.1)
        w2.stop(drain_s=0.1)


def test_primary_only_parts_are_absent_on_the_second(tmp_path):
    a, w1, w2 = _two(tmp_path)
    try:
        assert w1.confirm.warming or w1.confirm.warm_sec is not None      # the primary warms its confirm service
        assert not w2.confirm.warming and w2.confirm.warm_sec is None and w2.confirm.backend.min_calls == []
        assert w1.hub.f is not None and w2.hub.f is None                     # one events file, the primary's
        assert w1.loop.person_check == "periodic" and w2.loop.person_check == "alert"
        assert w2.opts.focus_sam == "off" and w2.opts.events is None and w2.opts.confirm_keep_warm is False
        assert w2.opts is not a and a.events and a.confirm_keep_warm and a.person_check == "periodic"      # the shared options keep theirs
    finally:
        w1.stop(drain_s=0.1)
        w2.stop(drain_s=0.1)


def test_secondary_opts_copies():
    a = opts("--confirm", "stub")
    a.focus_sam, a.person_check, a.wait_warm = "on", "periodic", True
    b = B.secondary_opts(a)
    assert (b.focus_sam, b.person_check, b.wait_warm, b.confirm_keep_warm, b.events, b.focus_trace) == ("off", "alert", False, False, None, None)
    assert (a.focus_sam, a.person_check, a.wait_warm) == ("on", "periodic", True)
    assert b.person_given == a.person_given and b.person_given is not a.person_given
