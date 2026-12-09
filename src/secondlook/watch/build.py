"""T155: building the watch system (confirm service, tracker, people, loop, memory, pusher), moved out of
scripts/run_watch.py so the laptop script and the cloud live server build it the same way.

    w = build_watch(opts, source, backend)      # opts: the namespace of run_watch.make_parser() after resolve_opts()
    w.start()                                   # memory, tracker, warm-up wait, frame pusher, ingest
    w.loop.run(...)                             # (or w.start(run_loop=True))
    w.stop()

`backend` is a watch backend (plan, score_yes, score_options, score_tags, describe) or a zero-argument function that
returns one; the function is called after the confirm service is built, so a slow start (the llama-server) overlaps the
cloud warm-up (T82).

Several cameras (docs/MULTICAM_DESIGN.md): one `build_watch` per camera, each with its own `cam_key`; only the `primary` one gets the
confirm warm-up, SAM focus, periodic person checks and the events file (`secondary_opts`). Its caller attaches face capture and the
captions to the primary Watch only (`Watch.primary`), and with the in-process confirmer builds the others under
`inproc_confirmer(stack, attach_focus=False)` (scripts/modal_live.py)."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable

from secondlook.watch import ingest as I
from secondlook.watch import tick as TK
from secondlook.watch.events import EventHub
from secondlook.watch.loop import FrameBuffer, RealClock, WatchCfg, WatchLoop

OLD_PERSON = {"attrib": "outline", "person_check": "alert", "attrib_thr": 0.5, "rearm_s": 4.0, "person_shadow": "off"}
NEW_PERSON = {"attrib": "bac", "person_check": "periodic", "attrib_thr": 0.8, "rearm_s": 4.0, "person_shadow": "off"}
REID_WEIGHTS = pathlib.Path("models/reid/osnet_ain_x1_0_msmt17.pth")
HUB_ERROR_LOG_S = 10.0       # T246 (C-27): at most one "a subscriber failed" line per this many seconds


def person_defaults(given: dict, selected: bool, ws_confirm: bool) -> tuple[dict, bool]:
    """T113 (Decision 22): the per-person options. `given` holds the command-line values (None = not given). With a person
    selected (or selectable) and a WebSocket confirmer, an option not given takes the per-person default (bac, periodic,
    thr 0.8, rearm 4 s, shadow off); otherwise the previous default. Explicit flags always win; periodic needs bac, so
    without bac an unset --person-check stays alert. -> (options, defaults_applied)."""
    new = selected and ws_confirm
    base = NEW_PERSON if new else OLD_PERSON
    out = {k: (base[k] if v is None else v) for k, v in given.items()}
    if out["attrib"] != "bac" and given["person_check"] is None:
        out["person_check"] = "alert"
    return out, new


def switch_on(opts, name: str) -> bool:
    """T246: a switch of run_watch ("on" | "off"; absent = off): `decode_once` (C-45), `push_on_frame` (C-46)."""
    return getattr(opts, name, "off") == "on"


def attrib_not_served(state: str | None) -> bool:
    """T113: does the confirm server's ping reply say attribution is not served (`attrib` "off")? None (no reply) is not."""
    return state == "off"


def resolve_opts(a, error: Callable[[str], None], say: Callable[..., None] = print) -> None:
    """The checks and derived defaults between parsing the flags and building (formerly in run_watch.main). `error(msg)`
    reports a bad combination and does not return (argparse's `ap.error`). Sets a.memory, the per-person options,
    a.focus_sam, and a.ws_confirm / a.per_person / a.person_given for build_watch."""
    if a.focus_id is not None:
        try:
            ids = [int(x) for x in a.focus_id.split(",")]
        except ValueError:
            error("--focus-id is an integer or a comma-separated list of integers")
        if len(ids) > 4 or len(a.focus_box or []) > 4 or len(ids) + len(a.focus_box or []) > 4:
            error("at most 4 people (--focus-id and --focus-box together)")
    if a.focus_id is not None and not a.track:
        error("--focus-id needs --track")
    if (a.focus_box or a.focus_trace) and not a.track:
        error("--focus-box and --focus-trace need --track")
    if a.memory == "on" and not a.track:
        error("--memory on needs --track")
    if a.memory is None:
        a.memory = "on" if a.track and REID_WEIGHTS.is_file() else "off"
        if a.track and a.memory == "off":
            say(f"memory: off ({REID_WEIGHTS} not found)", flush=True)
    elif a.memory == "on" and not REID_WEIGHTS.is_file():
        say(f"memory: off ({REID_WEIGHTS} not found)", flush=True)
        a.memory = "off"
    ws_confirm = a.confirm == "stub-ws" or (a.confirm == "modal" and a.confirm_transport == "ws")
    selected = a.focus_id is not None or bool(a.focus_box) or (a.track and not a.no_web)    # T113: a web selection is possible
    given = {k: getattr(a, k) for k in OLD_PERSON}
    opts, per_person = person_defaults(given, selected, ws_confirm)
    for k, v in opts.items():
        setattr(a, k, v)
    if a.attrib == "bac" and not ws_confirm:
        say("attrib bac: needs a WebSocket confirmer (--confirm modal --confirm-transport ws, or stub-ws); "
            "alerts go out as with outline", flush=True)
    if a.person_check == "periodic" and a.attrib != "bac":
        error("--person-check periodic needs --attrib bac")
    if a.focus_sam == "auto" and not (a.track and ws_confirm):
        a.focus_sam = "off"
        say("focus-sam auto: off (needs --track and a WebSocket confirmer)", flush=True)
    if a.focus_sam == "on" and not (a.track and ws_confirm):
        error("--focus-sam on needs --track and a WebSocket confirmer (--confirm modal --confirm-transport ws, or stub-ws)")
    a.ws_confirm, a.per_person, a.person_given = ws_confirm, per_person, given


class FanoutHub(EventHub):
    """An EventHub that also calls subscribers (the live server's WebSockets) with every event. A subscriber runs in the
    emitting thread and must not block; one that raises is ignored.

    T267 (C4, W41): the subscribers come first (the live server hands the message to the sockets and the speaking page), the
    stdout and JSONL lines after, written off the emitting thread (`defer`, on by default here) in the order of the events."""

    def __init__(self, *args, **kw) -> None:
        kw.setdefault("defer", True)
        super().__init__(*args, **kw)
        self._subs: list[Callable[[dict], None]] = []
        self.failed = 0                      # T246 (C-27): subscriber calls that raised
        self._logged_at = -HUB_ERROR_LOG_S

    def subscribe(self, cb: Callable[[dict], None]) -> None:
        with self.lock:
            self._subs.append(cb)

    def unsubscribe(self, cb: Callable[[dict], None]) -> None:
        with self.lock:
            if cb in self._subs:
                self._subs.remove(cb)

    def __call__(self, ev: dict) -> None:
        self.remember(ev)
        try:
            self._notify(ev)
        finally:
            self.write(ev)      # after the sockets: the file and the terminal line (the writer thread)

    def _notify(self, ev: dict) -> None:
        with self.lock:
            subs = list(self._subs)
        for cb in subs:
            try:
                cb(ev)
            except Exception as e:  # noqa: BLE001 - a dead socket must not stop the watch loop
                self.failed += 1
                # T246 (C-27): an event a subscriber could not take (a value the JSON encoder refuses) leaves a line in the log:
                # the exception type and the event type, at most one line per HUB_ERROR_LOG_S (no event content: it may hold user text)
                now = time.monotonic()
                if now - self._logged_at >= HUB_ERROR_LOG_S:
                    self._logged_at = now
                    print(f"[lv-live] event hub: a subscriber failed on a {ev.get('type') if isinstance(ev, dict) else '?'} event: "
                          f"{type(e).__name__} ({self.failed} so far)", flush=True)


SECONDARY_TRACK_HZ = 8.0      # docs/MULTICAM_DESIGN.md step 9: the tracker rate cap of a non-primary camera (results per second)


def stagger_cameras(watches: list, epoch: float | None = None) -> list[float]:
    """docs/MULTICAM_DESIGN.md step 9: the phase stagger of N cameras on one GPU. Camera k's window grid is offset k * step / N
    (`WatchLoop.phase_s`; the step of its schedule, else cfg.step_s) from ONE grid shared by every camera (`WatchLoop.phase_epoch`
    = `epoch`, default the first loop's clock now; the loops share the monotonic clock), so the proposer calls of the cameras
    alternate however far apart their first frames came. In continuous mode (LV_STEP_S=auto) only the first window is moved: the
    windows then follow each other's answers. One camera: [0.0], no epoch, and nothing changes. -> the offsets set, in seconds."""
    n = len(watches)
    if n > 1 and epoch is None:
        clock = getattr(watches[0].loop, "clock", None)
        epoch = clock.now() if clock is not None else time.monotonic()
    out = []
    for k, w in enumerate(watches):
        loop = w.loop
        sc = getattr(loop, "schedule", None)
        step = float(sc.step_s if sc is not None else loop.cfg.step_s)
        loop.phase_s = round(k * step / n, 3) if n > 1 else 0.0
        loop.phase_epoch = float(epoch) if n > 1 else None
        out.append(loop.phase_s)
    return out


def loop_schedule(env=None) -> TK.Schedule | None:
    """Latency study L2: the loop's schedule when LV_STEP_S is set (a step or `auto`), else None (the configured step, 2 s).
    LV_STEP_MIN_S and LV_PROPOSER_DUTY alone change nothing (they shape `auto` only); a bad value of any of them raises ValueError."""
    env = os.environ if env is None else env
    sc = TK.schedule(env)
    return sc if str(env.get(TK.STEP_ENV) or "").strip() else None


def secondary_opts(opts):
    """docs/MULTICAM_DESIGN.md: the options of a non-primary camera, a copy of `opts` (the primary's are not changed) without the
    primary-only parts: no confirm warm-up (nor the tests' warm-up wait), no SAM focus, person checks on alerts only (not periodic),
    no events JSONL file, no focus trace file."""
    a = copy.copy(opts)
    a.confirm_keep_warm = False
    a.wait_warm = False
    a.focus_sam = "off"
    if a.person_check == "periodic":
        a.person_check = "alert"
    a.events = None
    a.focus_trace = None
    a.track_rate = min(float(a.track_rate or 4.0), SECONDARY_TRACK_HZ)      # step 9: TrackRunner's default rate is 4/s
    if isinstance(getattr(a, "person_given", None), dict):
        a.person_given = dict(a.person_given)
    return a


class Watch:
    """The built system. Attributes: loop, hub, buffer, ingest, people, runner, memory, confirm (ConfirmService or None),
    web (uvicorn server set by the caller; stopped by stop_pipeline), stop_event, cam_key and primary (docs/MULTICAM_DESIGN.md)."""

    def __init__(self, opts, source, clock, buffer, hub, watch_cfg: WatchCfg | None = None, cam_key: str = "",
                 primary: bool = True) -> None:
        self.opts, self.clock, self.buffer, self.hub = opts, clock, buffer, hub
        self.watch_cfg = watch_cfg
        self.cam_key, self.primary = cam_key, primary
        keep = getattr(opts, "keep_every_s", None)
        if keep is None:
            keep = TK.keep_every_s()      # latency study L2: LV_KEEP_FPS (unset: the ingest's 4 fps)
        self.ingest = I.Ingest(source, buffer, clock, **({"keep_every_s": keep} if keep is not None else {}),
                               all_frames=bool(getattr(opts, "frames_all", False)),      # T238
                               keep_decoded=switch_on(opts, "decode_once"))              # T246 (C-45)
        self.stop_event = threading.Event()
        self.loop: WatchLoop | None = None
        self.people = None
        self.runner = None
        self.memory = None
        self.confirm = None
        self.ws_proc = None
        self.web = None
        self.trace_f = None
        self.run_thread: threading.Thread | None = None
        self.own_hub = False

    # ------------------------------------------------------------------ confirm service
    def make_confirm(self) -> None:
        """T82: built and warmed before Qwen loads, so the cloud container starts in parallel."""
        a, buf = self.opts, self.buffer
        if a.confirm == "off":
            return
        from secondlook.watch import confirm as C
        if a.confirm == "modal":
            be = C.ModalConfirmer(a.confirm_app, path=a.confirm_path, prefill=a.confirm_prefill,
                                  compare=a.confirm_compare, jpeg_q=a.confirm_jpeg_q)
            if a.confirm_transport == "ws":
                be = C.WsConfirmer(be, url=a.confirm_url, app=a.confirm_app, path=a.confirm_path,
                                   prefill=a.confirm_prefill, compare=a.confirm_compare, jpeg_q=a.confirm_jpeg_q)
        elif a.confirm == "stub-ws":     # T80: the real WsConfirmer against a local server in its own process
            import socket
            import subprocess
            import time
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            if a.attrib == "bac":      # T104: the same stub server plus the `attrib` op (answers alternate 0.2, 0.9)
                code = ("import sys; sys.path.insert(0, sys.argv[1]); from secondlook.watch import confirm as C; "
                        "C.run_stub_server(int(sys.argv[2]), 't80')")
                cmd = [sys.executable, "-c", code, str(pathlib.Path(__file__).resolve().parents[2]), str(port)]
            else:
                cmd = [sys.executable, str(pathlib.Path(__file__).resolve().parents[3] / "scripts" / "ws_stub_server.py"),
                       "--port", str(port), "--token", "t80", "--delay", "1.0"]
            self.ws_proc = subprocess.Popen(cmd)
            time.sleep(2.0)
            pairs = C.load_pairs()
            be = C.WsConfirmer(None, url=f"ws://127.0.0.1:{port}/ws", token="t80", jpeg_q=a.confirm_jpeg_q)
        else:      # fake answers: the forward side of every pair (opening, taking) 0.9, the backward side 0.2
            pairs = C.load_pairs()
            ans = {C.yes_no_question(p["f"]): 0.9 for p in pairs} | {C.yes_no_question(p["b"]): 0.2 for p in pairs}
            be = C.StubConfirmer(ans, default=0.9, delay_s=1.0)
        svc = C.ConfirmService(be, min_p=a.confirm_tau, ping_n=a.confirm_ping, echo_n=a.confirm_echo,
                               ack_wait_s=a.confirm_ack_wait_s)
        self.confirm = svc
        svc.preencode = a.confirm_preencode
        if a.confirm_push_s is None:
            a.confirm_push_s = 0.25 if a.confirm in ("stub", "stub-ws") or (a.confirm == "modal" and a.confirm_transport == "ws") else 2.0
        if a.confirm_preupload is None:
            a.confirm_preupload = a.confirm in ("modal", "stub", "stub-ws")    # T80: the stub exercises the pusher too
        inproc = isinstance(be, C.InprocConfirmer)       # T246: the service is in this process (scripts/modal_live.py)
        # T246 (C-45, --decode-once on): the in-process service gets the stored bytes as they are (no decode and re-encode per frame)
        passthrough = inproc and switch_on(a, "decode_once")
        if a.confirm_preupload:
            svc.pusher = C.FramePusher(buf, be.push, lambda: self.loop.t0,
                                       resize=(lambda j: j) if passthrough else (lambda j: C.resize_jpeg(j, quality=a.confirm_jpeg_q)),
                                       period_s=a.confirm_push_s,
                                       push_async=getattr(be, "push_async", None),      # T87: ws: up to 3 pushes in flight
                                       max_inflight=3 if hasattr(be, "push_async") else 1,
                                       max_behind_s=1.0 if hasattr(be, "push_async") else None,  # T348: SAM/non-kept frames only
                                       # T238: the frames between the kept ones go too (SAM steps on them) when the backend takes the flags
                                       every=bool(getattr(a, "frames_all", False)) and bool(getattr(be, "push_keeps", False)))
            if inproc and switch_on(a, "push_on_frame"):      # T246 (C-46): every stored frame wakes the pusher (no 0.25 s wait)
                self.ingest.on_store.append(svc.pusher.notify)
        if a.confirm_keep_warm:
            svc.warm_up()

    # ------------------------------------------------------------------ tracker, people, loop, memory
    def src_width(self) -> float | None:
        """T85: width of a video file source (the tracker sees frames of at most 448 px)."""
        import cv2
        cap = cv2.VideoCapture(self.opts.source)
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        cap.release()
        return w or None

    def _t0(self) -> float:
        return self.loop.t0 if self.loop is not None else 0.0

    def build_loop(self, backend) -> WatchLoop:
        a, buf, clock, hub, stop = self.opts, self.buffer, self.clock, self.hub, self.stop_event
        if callable(backend) and not hasattr(backend, "plan"):
            backend = backend()
        runner = None
        if a.track:
            from secondlook.watch.track import PersonTracker, TrackRunner
            tracker = PersonTracker(forget_s=a.track_forget_s)
            if a.focus_box:      # T85: first inference takes ~1.6 s; do it on a black frame so the first video frame is tracked
                import numpy as np
                tracker.update(0.0, np.zeros((252, 448, 3), np.uint8))
                tracker.first = True      # the next call starts a fresh track state
            runner = TrackRunner(tracker, buf, clock, **({"rate": a.track_rate} if a.track_rate else {}),
                                 decoded=self.ingest.newest_decoded if switch_on(a, "decode_once") else None)      # T246 (C-45)
            runner.keep = bool(a.track_sheet)
            self.runner = runner
        people = None
        if runner is not None:      # T77: person selection by click/drag on the page, or --focus-id
            from secondlook.watch.focus import SessionPeople
            sam = None
            if a.focus_sam != "off":     # T84 (T88: auto decides at the first selection): the WsConfirmer carries focus_start / focus_box
                sam = self.confirm.backend
                sam.t0 = self._t0
            tracks = runner
            if a.focus_test_swap is not None:
                from secondlook.watch.focus import SwapTracks
                tracks = SwapTracks(runner, a.focus_test_swap, self._t0,
                                    lambda: self.people.bound.get(self.people.selected))
            people = SessionPeople(tracks, lost_s=a.focus_lost_s, relink=a.focus_relink,
                                  relink_s=a.focus_relink_s, sam=sam, sam_t0=sam.t0 if sam is not None else None,
                                  sam_fill_s=2.0 if a.focus_sam_fill_s is None else a.focus_sam_fill_s,
                                  sam_relink=a.focus_sam_relink or "off", sam_auto=a.focus_sam == "auto",
                                  sam_primary=(a.focus_sam_primary == "on") if a.focus_sam_primary else a.focus_sam != "off")
            self.people = people
            if a.focus_id is not None:
                for fid in a.focus_id.split(","):
                    people.select_id(int(fid), check=False)
            if a.focus_box:
                boxes = [[float(v) for v in b.split(",")] for b in a.focus_box]
                people.pending_box, people.pending_rest = boxes[0], boxes[1:]
                people.pending_min = a.focus_box_min_iou
                people.src_w = self.src_width()

                def poll() -> None:      # the rule "P1: ..." is planned at its time and needs P1 bound by then
                    while not stop.is_set() and not people.poll_pending():
                        stop.wait(0.1)
                    print(f"focus-box: {people.bound} (best IoU, id {people.pending_best})", flush=True)
                    if self.trace_f is not None and people.seed is not None:
                        self.trace_f.write(json.dumps({"header": True, "seed_iou": round(people.seed[0], 3),
                                                       "seed_id": people.seed[1], "focus_box": a.focus_box[0]}) + "\n")
                        self.trace_f.flush()
                threading.Thread(target=poll, name="focus-box", daemon=True).start()
            if a.focus_trace:
                trace_f = open(a.focus_trace, "w")      # noqa: SIM115 - closed in stop_pipeline
                self.trace_f = trace_f
                src_w = self.src_width()

                def write_row(r: dict) -> None:
                    t0 = buf.first_t if buf.first_t is not None else r["t"]
                    k = src_w / runner.latest()["w"] if src_w else 1.0      # boxes back to source pixels
                    r = {"t": round(r["t"] - t0, 3), "frame": round((r["t"] - t0) * a.focus_trace_fps), **{
                        k_: ([round(v * k, 1) for v in b] if b is not None else None) if k_ in ("box", "sam_box") else b
                        for k_, b in r.items() if k_ != "t"}}
                    trace_f.write(json.dumps(r) + "\n")
                    trace_f.flush()
                people.trace = write_row

                def tracer() -> None:      # T85: every tracked frame goes to the trace, not only those seen at a window end
                    while not stop.wait(0.2):
                        people.sync()
                threading.Thread(target=tracer, name="focus-trace", daemon=True).start()
        svc = self.confirm
        if a.per_person and svc is not None:      # T113: the default needs attribution on the server; else the previous behaviour
            try:
                svc.backend.heartbeat()
            except Exception as e:  # noqa: BLE001 - no reply: keep the defaults, the loop's own fallback handles errors
                print(f"attrib probe: ping failed ({type(e).__name__})", flush=True)
            if attrib_not_served(getattr(svc.backend, "attrib_state", None)):
                print("WARNING: attrib is off on the confirm server: using --attrib outline --person-check alert", flush=True)
                for k, v in person_defaults(a.person_given, False, False)[0].items():      # flags that were given still win
                    setattr(a, k, v)
        need = a.need_yes if a.need_yes is not None else (1 if svc is not None else WatchCfg().need_yes)
        wcfg = dataclasses.replace(self.watch_cfg or WatchCfg(), need_yes=need)
        sched = loop_schedule()      # latency study L2: LV_STEP_S (a step or auto); unset: the configured step
        if sched is not None:
            wcfg = dataclasses.replace(wcfg, step_s=sched.step_s)
        loop = WatchLoop(backend, clock, buf, hub, cfg=wcfg, tracks=runner, confirm=svc,
                         on_error=a.confirm_on_error, pump_confirms=True,
                         confirm_scope=a.confirm_scope or "all", policy=a.confirm_policy, focus=people, attrib=a.attrib,
                         attrib_thr=a.attrib_thr, attrib_on_error=a.attrib_on_error,
                         person_check=a.person_check, person_check_s=a.person_check_s, rearm_s=a.rearm_s,
                         person_shadow=a.person_shadow == "on")
        if people is not None and a.memory == "on" and a.source != "push":
            from secondlook.watch.reid import MemoryService, ReidEmbedder
            self.memory = MemoryService(people, runner, ReidEmbedder(REID_WEIGHTS, "cpu", threads=2), hub,
                                        auto=a.memory_auto == "on", test_answer=a.memory_test_answer,
                                        t0=lambda: buf.first_t or 0.0)
            loop.memory = self.memory
        loop.camera_id = self.cam_key      # part of the stable rule id ("" for the primary camera, as with one camera)
        loop.focus_dump = a.focus_dump
        loop.record_p = a.record_p
        loop.sentence_mode = a.sentence
        loop.schedule = sched
        if TK.trigger_on() and runner is not None:      # latency study L2: LV_TRIGGER_TICK=1 (needs the tracker)
            loop.trigger = TK.TriggerDetector()
        ing = getattr(self, "ingest", None)
        if ing is not None and hasattr(ing.src, "frame_info"):      # latency study L1: receive time and camera capture time (push source)
            loop.frame_info = ing.frame_info
        self.loop = loop
        return loop

    # ------------------------------------------------------------------ start and stop
    def start(self, run_loop: bool = False) -> None:
        """Memory, tracker, (tests) warm-up wait, frame pusher, ingest, in that order; with `run_loop` the watch loop runs
        in a thread (the live server). Otherwise the caller runs `loop.run(...)`."""
        a, svc = self.opts, self.confirm
        if self.memory is not None:
            self.memory.start()
        if self.runner is not None:
            self.runner.start()
        if a.wait_warm and svc is not None:     # T84: tests only; the source starts once the warm-up call has answered
            import time as _time
            t_w = _time.monotonic()
            while svc.warming and _time.monotonic() - t_w < 180.0:
                _time.sleep(0.2)
            print(f"warm-up wait {_time.monotonic() - t_w:.1f} s (warm_sec {svc.warm_sec})", flush=True)
            if a.attrib == "bac":               # T108: BAC loads after V-JEPA-LM; the ping reply says when it is ready
                t_b = _time.monotonic()
                while _time.monotonic() - t_b < 120.0:
                    try:
                        svc.backend.heartbeat()
                    except Exception as e:  # noqa: BLE001 - a failed ping is retried until the limit
                        print(f"attrib wait: ping failed ({type(e).__name__})", flush=True)
                    if getattr(svc.backend, "attrib_state", None) == "ready":
                        break
                    _time.sleep(2.0)
                else:
                    print("WARNING: attrib did not report ready within 120 s; continuing", flush=True)
                print(f"attrib wait {_time.monotonic() - t_b:.1f} s (state {getattr(svc.backend, 'attrib_state', None)})", flush=True)
        if svc is not None and svc.pusher is not None:
            svc.pusher.start()
        self.ingest.start()
        if run_loop:
            self.run_thread = threading.Thread(target=self.loop.run, name="watch-loop", daemon=True)
            self.run_thread.start()

    def stop_pipeline(self) -> None:
        """T77: no thread may still be inside native code (torch, cv2) when the interpreter exits, or the process aborts
        with "terminate called without an active exception". Ingest, memory, tracker and web server stop first, and are joined."""
        from secondlook.watch import web
        self.stop_event.set()
        self.ingest.stop()
        if self.memory is not None:
            self.memory.stop()          # before the tracker: it reads the tracker's frames
        if self.runner is not None:
            if self.opts.focus_trace:
                import time as _t
                _t.sleep(0.6)        # T85: the tracker finishes the last frames of the clip
            self.runner.stop()
        if self.web is not None:
            web.stop_server(self.web)
        if self.trace_f is not None:
            if self.people is not None:
                self.people.sync()         # T85: the frames tracked since the last poll
                self.people.flush_trace()  # T86: rows held back for SAM gap filling
            self.trace_f.close()

    def close_confirm(self, drain_s: float = 20.0) -> None:
        """Answers still out are emitted, then the confirm service is released (min_containers back to 0) and stopped."""
        loop, svc = self.loop, self.confirm
        if loop is not None and svc is not None:
            try:
                loop.finish_confirms(drain_s)     # answers still out are emitted before the files close
            finally:
                svc.release()                     # min_containers back to 0 (also after an error here)
                svc.stop()
        if self.ws_proc is not None:
            self.ws_proc.terminate()

    def stop(self, drain_s: float = 20.0) -> None:
        if self.loop is not None:
            self.loop.stop()
        if self.run_thread is not None:
            self.run_thread.join(5.0)
        self.stop_pipeline()
        self.close_confirm(drain_s)
        if self.own_hub:
            self.hub.close()


def build_watch(opts, source, backend, *, clock=None, buffer=None, hub=None, watch_cfg: WatchCfg | None = None,
                cam_key: str = "", primary: bool = True) -> Watch:
    """Build the watch system. `opts`: resolved options (run_watch.make_parser() + resolve_opts). `source`: an
    ingest source (start/read/stop). `backend`: see the module docstring. `hub` defaults to a FanoutHub that prints and
    writes opts.events. If building fails, what was built so far is stopped and the error is raised. `cam_key` is the loop's
    camera id; with `primary` False the system is built from `secondary_opts(opts)` (docs/MULTICAM_DESIGN.md)."""
    if not primary:
        opts = secondary_opts(opts)
    clock = clock or RealClock()
    buffer = buffer or FrameBuffer()
    own_hub = hub is None
    if own_hub:
        hub = FanoutHub(print, getattr(opts, "events", None))
    w = Watch(opts, source, clock, buffer, hub, watch_cfg, cam_key, primary)
    w.own_hub = own_hub
    try:
        if w.confirm is None:
            w.make_confirm()
        w.build_loop(backend)
    except BaseException:
        try:
            w.stop_pipeline()
        except Exception as e:  # noqa: BLE001 - the original error is the one to report
            print(f"build cleanup: {type(e).__name__}: {e}", flush=True)
        if w.confirm is not None:
            try:
                w.confirm.release()
                w.confirm.stop()
            except Exception as e:  # noqa: BLE001
                print(f"build cleanup: confirm {type(e).__name__}: {e}", flush=True)
        if w.ws_proc is not None:
            w.ws_proc.terminate()
        raise
    return w
