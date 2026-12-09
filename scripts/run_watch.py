"""T53: live watch by natural-language instruction. Wires the pieces of secondlook.watch; no logic here.

    python-ml scripts/run_watch.py --source data/charades/sample20/00ZCA.mp4 --instructions instr.txt
    python-ml scripts/run_watch.py --source http://192.168.1.20:8080/video

Instructions: type a line on stdin, POST {"text": ...} to /api/instruct, or --instructions FILE (lines "<seconds> <text>").
"""
import argparse
import json
import os
import pathlib
import signal
import statistics
import sys

import _path  # noqa: F401
from secondlook.config import load_config
from secondlook.vlm.launcher import LlamaServer
from secondlook.watch import build as B
from secondlook.watch import ingest as I
from secondlook.watch import web
from secondlook.watch.backend import LlamaWatchBackend
from secondlook.watch.events import EventHub
from secondlook.watch.loop import FrameBuffer, RealClock

# T155: the construction moved to secondlook.watch.build; these names stay importable from here (tests, scripts)
OLD_PERSON, NEW_PERSON = B.OLD_PERSON, B.NEW_PERSON
person_defaults, attrib_not_served = B.person_defaults, B.attrib_not_served


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="phone URL (http://host:port/path), video file, or camera index")
    ap.add_argument("--instructions", help="file of '<seconds> <text>' lines")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--events", help="write events as JSON lines to this file")
    ap.add_argument("--config", default="configs/rtx3050.yaml")
    ap.add_argument("--max-seconds", type=float, help="stop after this many seconds")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--track", action="store_true", help="T61: person tracks (YOLOE-26s-seg) at 4/s; default off")
    ap.add_argument("--focus-id", default=None, metavar="N[,N...]",
                    help="T77/T93: with --track: bind P1 (P2.. for a list, up to 4) to tracker id N at the start (replay tests); rules written 'P1: ...' "
                         "(or 'person 1 ...') then watch that person only")
    ap.add_argument("--attrib", choices=("outline", "crop", "choice", "crop_verify", "bac"), default=None,
                    help="T97: how a person-scoped question is tied to its person: outline (the outlined frames), crop (that "
                         "person's crop), choice (scene question, then ONE which-person question), crop_verify (scene question, "
                         "then each person's crop). T104 bac: an alert that passed the confirm is checked by BAC-4B on the "
                         "confirm server (deploy with LV_ATTRIB=bac) on each selected person's crop; needs a WebSocket confirmer; "
                         "falls back to outline when the server cannot. T113: with a person selected (--focus-id, --focus-box, "
                         "the web page) and a WebSocket confirmer the default is bac (else outline)")
    ap.add_argument("--attrib-thr", type=float, default=None,
                    help="T104: p_yes BAC-4B needs for a person (--attrib bac); T113 default 0.8 with the per-person defaults, else 0.5")
    ap.add_argument("--attrib-on-error", choices=("hold", "open"), default="hold",
                    help="T108: when BAC attribution fails (ring miss after one retry, loading, timeout, error): hold = veto the alert "
                         "(attrib_veto, reason attrib_error); open = send it unattributed, as with outlines")
    ap.add_argument("--person-check", choices=("alert", "periodic"), default=None,
                    help="T109: alert = person rules alert through the window path (+ BAC gate); periodic (needs --attrib bac) = BAC-4B "
                         "is asked for every person rule every --person-check-s and decides it; Qwen / V-JEPA-LM are logged only. "
                         "T113: default periodic with the per-person defaults, else alert")
    ap.add_argument("--person-check-s", type=float, default=2.0, help="T109: seconds between periodic person checks")
    ap.add_argument("--person-shadow", choices=("on", "off"), default=None,
                    help="T111: with --person-check periodic, on = Qwen / V-JEPA-LM still score person rules and log shadow_alert; "
                         "off = they do not see person rules")
    ap.add_argument("--rearm-s", type=float, default=None,
                    help="T109: after a periodic alert, p_yes must stay below --attrib-thr this long before the rule can alert again")
    ap.add_argument("--event-gap-s", type=float, default=None, metavar="S",
                    help="T176/T192: seconds a rule's action must be absent before it alerts again; a sighting sooner only grows the "
                         "ongoing event. Default: off here (rearm_s as before); the live server uses 6 s (secondlook.watch.loop.EVENT_GAP_S) "
                         "unless LV_EVENT_GAP_S or this flag says otherwise")
    ap.add_argument("--focus-lost-s", type=float, default=3.0,
                    help="T77: a selected person not tracked for more than this many seconds is LOST: their rules pause")
    ap.add_argument("--focus-relink", choices=("off", "overlap"), default="overlap",
                    help="T77: a selected person whose track vanishes is followed to ONE new track born over the same place "
                         "within --focus-relink-s (tracker fragment); off = LOST as before")
    ap.add_argument("--focus-relink-s", type=float, default=1.0, help="T77: relink window in seconds")
    ap.add_argument("--focus-sam", choices=("auto", "on", "off"), default="auto",
                    help="T84: SAM 3 in the cloud confirmer keeps who P1 is; the laptop box is still the one drawn. Needs --track "
                         "and a WebSocket confirmer (--confirm modal with --confirm-transport ws, or stub-ws). T88 auto (default): on when a person "
                         "is selected and the confirmer's ping reply says it serves SAM; otherwise off (one log line)")
    ap.add_argument("--focus-sam-relink", choices=("on", "off"), default=None,
                    help="T86: off = a SAM box never rebinds P1 (it only fills tracker gaps); on = rebind at IoU >= 0.6 with margin 0.25. "
                         "T88 default with SAM: off")
    ap.add_argument("--focus-sam-fill-s", type=float, default=None,
                    help="T86: a SAM box within this many seconds of a tracker frame (either side) stands in for P1's missing box. T88 default with SAM: 2.0")
    ap.add_argument("--focus-sam-primary", choices=("on", "off"), default=None,
                    help="T94: on = a person's SAM box younger than 1.5 s is the box used (marks, trace); the tracker box only when "
                         "SAM is stale. off = the tracker box, SAM only fills gaps. Default (T94 sb2): on when SAM is on, else off")
    ap.add_argument("--focus-test-swap", type=float, default=None, metavar="T",
                    help="T84 test hook: from T seconds into the run the tracker reports a new id for the selected person, so "
                         "the SAM relink is exercised on a single-person clip (the selection logic only; drawing is untouched)")
    ap.add_argument("--wait-warm", action="store_true",
                    help="T84 tests only: start the source after the confirm warm-up has finished (steady-state measurements)")
    ap.add_argument("--focus-box", metavar="x1,y1,x2,y2", action="append",
                    help="T85: with --track: P1 = the tracker id with the best IoU (>= 0.3) with this box (source pixels) at the "
                         "first tracked frame; stands in for a drag. T93: repeat for P2..P4 (in order)")
    ap.add_argument("--focus-box-min-iou", type=float, default=0.5,
                    help="T93: IoU a tracker box needs with a --focus-box (0.5; the web page uses 0.3 for a drag)")
    ap.add_argument("--focus-trace", metavar="FILE",
                    help="T85: JSONL, one row per tracked frame once P1 is bound: t (s since the first frame), frame, id, box, "
                         "sam_box, events")
    ap.add_argument("--keep-every-s", type=float, help="T85: store a frame every this many seconds (default 0.25; 0 = every frame)")
    ap.add_argument("--track-rate", type=float, help="T85: tracker results per second (default 4); the trace sweep uses 10")
    ap.add_argument("--frames-all", action="store_true",
                    help="T238: store every camera frame, not only the --keep-every-s ones: the tracker steps on each (up to "
                         "--track-rate) and SAM reads them; the windows still read only the kept frames (the same ones as without it)")
    ap.add_argument("--track-forget-s", type=float, default=None,
                    help="T92: with --track: a lost track older than S seconds is dropped, so a return gets a new id (default: "
                         "ByteTrack's 30 tracker frames = 7.5 s at 4/s)")
    ap.add_argument("--focus-trace-fps", type=float, default=10.0, help="T85: fps of the source video (trace frame index)")
    ap.add_argument("--memory", choices=("on", "off"), default=None,
                    help="T92: remember selected people (OSNet-AIN on the CPU, own thread) and suggest 'P1 back?' when a new "
                         "track looks like a lost one. Default on with --track when models/reid/osnet_ain_x1_0_msmt17.pth exists")
    ap.add_argument("--memory-auto", choices=("on", "off"), default="off",
                    help="T92: on = rebind to the suggested track without asking (tests; via 'auto' in the log)")
    ap.add_argument("--memory-test-answer", choices=("yes", "no"), default=None,
                    help="T92 test hook: answer every suggestion by itself (replay runs)")
    ap.add_argument("--focus-dump", metavar="DIR",
                    help="T77: save the marked frames of every window with scoped rules as one contact-sheet JPEG in DIR")
    ap.add_argument("--record-p", action="store_true",
                    help="T79: each windows record also carries p_yes per question and the frame byte sizes")
    ap.add_argument("--track-sheet", help="with --track: write a contact sheet (8 frames, boxes, ids) to this .jpg")
    ap.add_argument("--sentence", choices=("off", "after"), default="after",
                    help="T81: after = the neutral sentence follows the alert as an alert_sentence event; off = none")
    ap.add_argument("--confirm", choices=("off", "modal", "stub", "stub-ws"), default="off",
                    help="T67: direction confirmer for items whose opposite is also watched: modal (V-JEPA-LM, deployed "
                         "lv-vjlm-confirm) or stub (fake answers, dry run); default off")
    ap.add_argument("--confirm-scope", choices=("all", "direction"), default=None,
                    help="T76: all = every alert is held and confirmed (an item without an opposite is emitted only if "
                         "p_yes >= --confirm-tau for its own question); direction = only items whose opposite is watched "
                         "(default: all when --confirm is modal or stub)")
    ap.add_argument("--confirm-tau", type=float, default=0.8, help="T76: p_yes the confirmer needs to emit an alert")
    ap.add_argument("--confirm-policy", choices=("while", "once"), default="while",
                    help="T76: while = an unconfirmed item stays armed and is asked again at the next window where Qwen "
                         "still says yes; once = disarmed at the Qwen alert as before")
    ap.add_argument("--need-yes", type=int, default=None,
                    help="T76: consecutive Qwen yes windows for an alert (default 1 with --confirm, else 2)")
    ap.add_argument("--confirm-keep-warm", action=argparse.BooleanOptionalAction, default=True,
                    help="with --confirm modal: min_containers=1 and a warm-up confirm for the session, 0 again at the end "
                         "(--no-confirm-keep-warm: the container may scale to zero between calls)")
    ap.add_argument("--confirm-app", default="lv-vjlm-confirm-a10",
                    help="with --confirm modal: deployed app name (T69: lv-vjlm-confirm-mumbai is the ap-south copy)")
    ap.add_argument("--confirm-ping", type=int, default=0, metavar="N",
                    help="T70: after the warm-up call, time N heartbeat round trips in a row (summary ping_sec)")
    ap.add_argument("--confirm-transport", choices=("ws", "remote"), default="ws",
                    help="T74: ws = one WebSocket per session (falls back to a .remote() call when it fails); remote = one "
                         ".remote() call per push and confirm (T72/T73)")
    ap.add_argument("--confirm-url", help="T74: wss://.../ws of the deployed class (default: looked up from --confirm-app)")
    ap.add_argument("--confirm-path", choices=("mp4", "direct"), default="mp4",
                    help="T71: mp4 = frames to an mp4 on the server (reference); direct = decode and preprocess in memory")
    ap.add_argument("--confirm-prefill", choices=("separate", "shared"), default="shared",
                    help="T71/T72: shared (default) = prefill the common prompt prefix once for both questions")
    ap.add_argument("--confirm-preupload", action=argparse.BooleanOptionalAction, default=None,
                    help="T72: push frames to the server every --confirm-push-s so an alert sends no pixels (default on with "
                         "--confirm modal)")
    ap.add_argument("--confirm-jpeg-q", type=int, default=75, help="T72: JPEG quality of frames sent to the confirmer")
    ap.add_argument("--confirm-push-s", type=float, default=None,
                    help="T72: seconds between frame pushes (default 0.25 with --confirm-transport ws, 2.0 with remote)")
    ap.add_argument("--push-on-frame", choices=("on", "off"), default=os.environ.get("LV_PUSH_ON_FRAME") or "off",
                    help="T246 (C-46): with the in-process confirmer, push every stored frame at once instead of every "
                         "--confirm-push-s (default env LV_PUSH_ON_FRAME, else off until the arm of C-44 has run)")
    ap.add_argument("--decode-once", choices=("on", "off"), default=os.environ.get("LV_DECODE_ONCE") or "off",
                    help="T246 (C-45): the tracker reads the array ingest stored (no second decode) and the in-process confirmer gets "
                         "the stored JPEG as it is (no re-encode); default env LV_DECODE_ONCE, else off until its parity arm has run")
    ap.add_argument("--confirm-ack-wait-s", type=float, default=1.5,
                    help="T72: at an alert, wait up to this long for a push acknowledgement when the newest acknowledged "
                         "frame is more than 0.5 s older than the alert window's end")
    ap.add_argument("--confirm-preencode", action=argparse.BooleanOptionalAction, default=True,
                    help="T73: after each Qwen tick with direction watches, announce its window so the server encodes it "
                         "before an alert asks (needs the pre-upload; default on)")
    ap.add_argument("--confirm-compare", action="store_true",
                    help="T71: the server runs all four path/prefill combinations and returns each one's scores")
    ap.add_argument("--confirm-echo", type=int, default=0, metavar="N",
                    help="T71: after the warm-up call, send N echoes of a clip-sized payload (summary echo_sec)")
    ap.add_argument("--confirm-drain-s", type=float, default=20.0,
                    help="at the end of a run wait this long for pending confirms; the rest are counted as abandoned")
    ap.add_argument("--confirm-on-error", choices=("open", "hold"), default="open",
                    help="a failed confirm: emit the alert with confirm.error (open) or hold it (hold)")
    ap.add_argument("--fake-phone", action="store_true",
                    help="developer: serve tests/unit/fake_phone.FakePhone in this process and watch its URL")
    return ap


def main() -> None:
    ap = make_parser()
    a = ap.parse_args()
    if not a.source and not a.fake_phone:
        ap.error("--source is required unless --fake-phone")
    phone = None
    if a.fake_phone:       # the same code path as a real phone URL: make_source(http://...) -> PhoneMjpegSource
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests" / "unit"))
        from fake_phone import FakePhone
        phone = FakePhone(fps=15.0, size=(640, 360))
        a.source = f"http://127.0.0.1:{phone.port}/video"
        print(f"fake phone: {a.source}", flush=True)

    B.resolve_opts(a, ap.error)
    cfg = load_config(a.config)
    entries = I.parse_instruction_file(pathlib.Path(a.instructions).read_text()) if a.instructions else []
    clock, buf, hub = RealClock(), FrameBuffer(), EventHub(print, a.events)
    w = None

    def make_backend() -> LlamaWatchBackend:
        """Called by build_watch after the confirm service exists: the llama-server starts while the cloud container warms."""
        server.start()
        from slice1_replay import SliceLlama  # the scorer of slices 1 and 2 lives in a script
        return LlamaWatchBackend(SliceLlama(f"http://{cfg.vlm.host}:{cfg.vlm.port}"))

    def finished() -> bool:
        return w.ingest.done.is_set() and w.loop.q.empty()

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)       # SIGTERM takes the same path as Ctrl-C: the finally below runs
    server = LlamaServer(cfg.vlm)
    try:
        w = B.build_watch(a, I.make_source(a.source), make_backend, clock=clock, buffer=buf, hub=hub)
        try:
            if a.event_gap_s is not None:      # T192: the live server's event gap; create_live_app keeps a value that is set
                w.loop.event_gap_s = a.event_gap_s
            w.start()
            if not a.no_web:
                w.web = web.serve_in_thread(web.create_app(w.loop, hub, buf), a.port)
                print(f"web page: http://127.0.0.1:{a.port}/", flush=True)
            I.feed_file(entries, w.loop, clock, w.stop_event)
            I.feed_stdin(w.loop)
            w.loop.run(until_s=a.max_seconds, finished=finished)
        finally:
            server.stop()
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        if w is not None:
            w.stop_pipeline()
        server.stop()
        if phone is not None:
            phone.close()
        loop = w.loop if w is not None else None
        svc = w.confirm if w is not None else None
        if w is not None:
            w.close_confirm(a.confirm_drain_s)
        hub.close()
        if loop is not None:
            ing = w.ingest
            secs = [x["seconds"] for x in loop.windows]
            summary = {"windows": len(loop.windows), "seconds_per_window_median":
                       statistics.median(secs) if secs else None, "seconds_per_window_max": max(secs, default=None),
                       "window_period_s": loop.state()["window_period_s"], "plan_seconds": loop.plan_secs,
                       "cut_windows": sum(x["cut"] for x in loop.windows), "ingest_error": ing.error}
            if svc is not None:
                rt = svc.rtts
                summary["confirm"] = {**loop.confirm_stats, "backend_calls": svc.calls, "skipped_superseded": svc.skipped_superseded,
                                      "queue_sec": svc.queue_summary(), "warm_up_sec": svc.warm_sec,
                                      "warm_error": svc.warm_error, "round_trip_sec_median":
                                      statistics.median(rt) if rt else None, "round_trip_sec_max": max(rt, default=None),
                                      "timings": svc.timings(), "heartbeats": svc.hb.count if svc.hb else 0,
                                      "heartbeat_error": svc.hb.error if svc.hb else None,
                                      "heartbeat_sec": svc.heartbeat_summary(), "ping_sec": svc.ping_summary(),
                                      "ping_error": svc.ping_error, "echo_sec": svc.echo_summary(),
                                      "echo_error": svc.echo_error, "echo_bytes": svc.echo_bytes if svc.echo_n else None,
                                      "pushes": svc.pusher.summary() if svc.pusher else None,
                                      "evidence": svc.evidence_summary(),
                                      "ring_miss": svc.ring_misses, "answered_from_ring": svc.by_window}
                summary["confirm"] |= loop.confirm_summary(loop._rel())
            if svc is not None and hasattr(svc.backend, "fallbacks"):
                summary["confirm"]["transport"] = {"name": "ws", "connects": svc.backend.connects,
                                                   "fallbacks": svc.backend.fallbacks, "last_error": svc.backend.last_error,
                                                   "per_message": svc.backend.split_summary(),
                                                   "push_parts": svc.backend.push_parts_summary(),
                                                   "answered_ws": sum(r.get("transport") == "ws" for r in svc.rows)}
            if w.people is not None and w.people.sam is not None:
                summary["focus"] = {"sam": w.people.sam_summary()}      # T84
            summary["persons"] = loop.person_summary()      # T93: rules, questions and alerts per person
            if w.memory is not None:
                summary["memory"] = w.memory.summary()      # T92
            runner = w.runner
            if runner is not None:
                runner.stop()
                ms = runner.ms
                summary["tracker"] = {"frames": len(ms), "ms_median": statistics.median(ms) if ms else None,
                                      "ms_max": max(ms, default=None), "person_ids": sorted(runner.ids),
                                      "error": runner.error}
                if a.track_sheet:
                    from secondlook.watch.track import contact_sheet
                    contact_sheet(runner.history, a.track_sheet)
            st = getattr(ing.src, "stats", None)
            if st:
                summary["source_stats"] = st()
            print("SUMMARY " + json.dumps(summary), flush=True)
            if a.events:
                with open(a.events + ".windows.json", "w") as f:
                    json.dump(loop.windows, f)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
