"""Idle-stream false alerts and multi-rule scaling (benchmark suite, phase 2).

    modal run scripts/bench_idle_multirule.py::bench_main --dry-run                (the plan and cost estimate only, no GPU)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_idle_multirule.py::bench_main        (one L40S container, five arms in sequence)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_idle_multirule.py::bench_main --arm-set proposer_only_n1 --idle-minutes 15
                                                                                   (one arm only: proposer_only_n1_4rules_idle)
    LV_MODAL_GPU_OK=1 modal run scripts/bench_idle_multirule.py::bench_main --arm-set live_idle --step auto --keep-fps 8
                                   (latency study L2: the live idle arm alone with the scheduling flags of secondlook.watch.tick:
                                   --step, --trigger-tick, --keep-fps, --step-min-s, --proposer-duty; all off by default)

Idle clips come from Volume lv-bench /idle_full, only from folders whose name ends with "no_action" or "watching tv": no clip of
a fall, eating or cleaning is ever streamed, so every alert in the idle arms is a false alert. The clips are decoded once to a
JPEG stream at STREAM_FPS and pushed at 1x real time through the push source, as the phone would push them.

Arms (one warm container):
  1. live_4rules_idle            idle_minutes, 4 rules, live confirm stack (warm-up before it, excluded from tick times)
  2. proposer_only_4rules_idle   idle_minutes, 4 rules, --confirm off --focus-sam off
  3. scale_1rule                 scale_minutes, 1 rule, live
  4. scale_4rules                scale_minutes, 4 rules, live
  5. scale_8rules                scale_minutes, 8 rules, live
Arm set "proposer_only_n1" (--arm-set) runs one arm instead:
  proposer_only_n1_4rules_idle   idle_minutes, 4 rules, --confirm off --focus-sam off --need-yes 1 (warm-up first): the live
                                 alert rule (need_yes 1) without the confirm stage, so the confirm stage is the only change
                                 against live_4rules_idle (as proposer_only_n1 in bench_charades)

Results: Volume lv-bench /runs/bench_idle/<stamp>/summary.json and logs/bench_idle/<stamp>/summary.json.
Only stdlib (+ modal) at the top level.
"""
import json
import os
import pathlib
import random
import sys
import threading
import time

try:
    import modal
except ImportError:  # the tests and the dry run need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

import bench_charades as bc

IDLE_DIR = "idle_full"
IDLE_SUFFIXES = ("no_action", "watching tv")      # folder name endings, case-insensitive
VIDEO_EXTS = (".mp4", ".avi", ".mov")
SEED = 2026
STREAM_FPS = 16.0
TAIL_S = 10.0                                     # --max-seconds past the stream end
ARM_GRACE_S = 120.0                               # one arm is stopped this long after its --max-seconds
GPU = "L40S"
TIMEOUT_S = 5400
LOCAL_RUNS = ROOT / "logs" / "bench_idle"
# Assumptions of the estimate only (not measurements): stack start as bench_charades, decode of the idle stream ~1/5 real time.
ASSUME_START_S, ASSUME_DECODE_X = bc.ASSUME_START_S, 0.2

RULES_4 = ["falls", "drinks from a cup, glass or bottle", "smokes", "opens a door"]
RULES_8 = RULES_4 + ["eats something", "turns on a light", "is holding a phone", "puts on shoes"]

# ------------------------------------------------------------------ pure helpers (tested)


def is_idle_folder(name: str) -> bool:
    """True for a folder name ending (case-insensitive, outer spaces ignored) with one of IDLE_SUFFIXES."""
    n = name.strip().lower()
    return any(n.endswith(s) for s in IDLE_SUFFIXES)


def pick_idle_clips(root: pathlib.Path, target_seconds: float, seed: int = SEED, probe=None) -> list[dict]:
    """The idle clips under `root / "idle_full"` (video files whose parent folder passes `is_idle_folder`), sorted by path,
    shuffled with random.Random(seed), then cycled in that order until the total length is at least `target_seconds`.
    `probe(path) -> seconds | None` reads a length (default: the PyAV container duration, `bench_charades.probe_seconds`); a clip
    without a positive length is left out. -> [{"path", "folder", "length_s"}]. ValueError when no usable clip is found."""
    probe = probe or bc.probe_seconds
    base = pathlib.Path(root) / IDLE_DIR
    files = sorted((p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS and is_idle_folder(p.parent.name)),
                   key=lambda p: p.as_posix())
    random.Random(seed).shuffle(files)
    clips = []
    for p in files:
        dur = probe(str(p))
        if dur is not None and float(dur) > 0:
            clips.append({"path": str(p), "folder": p.parent.name, "length_s": float(dur)})
    if not clips:
        raise ValueError(f"no idle clip with a length under {base} (folders ending with {' or '.join(IDLE_SUFFIXES)})")
    out, total, i = [], 0.0, 0
    while total < target_seconds:
        c = clips[i % len(clips)]
        out.append(dict(c))
        total += c["length_s"]
        i += 1
    return out


def build_rule_sets() -> dict[str, list[str]]:
    """The rule sentences ("tell me when someone <sentence>") per rule count."""
    return {"1_rule": ["falls"], "4_rules": list(RULES_4), "8_rules": list(RULES_8)}


def summarize_idle_run(label: str, rules: list[str], stream_s: float, alerts: list[dict], ticks_s: list[float],
                       gpu_mib_peak: float | None) -> dict:
    """One arm's summary: every alert counts as false (the stream is idle); tick percentiles are nearest-rank
    (`bench_charades.pctl`)."""
    p50, p95 = bc.pctl(ticks_s, 0.50), bc.pctl(ticks_s, 0.95)
    return {"label": label, "rules_count": len(rules), "rules": list(rules), "stream_min": round(stream_s / 60.0, 2),
            "false_alerts": len(alerts),
            "false_alerts_per_hour": round(len(alerts) / (stream_s / 3600.0), 2) if stream_s > 0 else 0.0,
            "ticks": len(ticks_s), "tick_p50_s": None if p50 is None else round(p50, 4),
            "tick_p95_s": None if p95 is None else round(p95, 4), "gpu_mib_peak": gpu_mib_peak}


def arm_argv(live: list[str], confirm_off: bool, stream_s: float, need_yes: int | None = None) -> list[str]:
    """run_watch options of one arm: the live ones, the proposer-only switches when `confirm_off`, `--need-yes` when given,
    the push source."""
    return [*live, *(["--confirm", "off", "--focus-sam", "off"] if confirm_off else []),
            *(["--need-yes", str(need_yes)] if need_yes is not None else []),
            "--source", "push", "--no-web", "--max-seconds", str(stream_s + TAIL_S)]


ARM_SETS = ("default", "proposer_only_n1", "live_idle")


def arms(idle_minutes: float, scale_minutes: float, arm_set: str = "default") -> list[dict]:
    """The arms of `arm_set` in run order: label, stream seconds, rule-set key, proposer only, need_yes (None: the build
    default), warm-up first. "default": the five arms of the module docstring; "proposer_only_n1": one idle arm, proposer
    only at need_yes 1; "live_idle": the first arm of "default" alone."""
    idle_s, scale_s = idle_minutes * 60.0, scale_minutes * 60.0
    if arm_set == "proposer_only_n1":
        return [{"label": "proposer_only_n1_4rules_idle", "stream_s": idle_s, "rules": "4_rules", "confirm_off": True,
                 "need_yes": 1, "warm": True}]
    if arm_set == "live_idle":      # latency study L2: the live idle arm alone (a scheduling-flag run against the live default)
        return [{"label": "live_4rules_idle", "stream_s": idle_s, "rules": "4_rules", "confirm_off": False, "need_yes": None,
                 "warm": True}]
    if arm_set != "default":
        raise ValueError(f"arm set {arm_set!r}: one of {', '.join(ARM_SETS)}")
    return [{"label": "live_4rules_idle", "stream_s": idle_s, "rules": "4_rules", "confirm_off": False, "need_yes": None,
             "warm": True},
            {"label": "proposer_only_4rules_idle", "stream_s": idle_s, "rules": "4_rules", "confirm_off": True, "need_yes": None,
             "warm": False},
            {"label": "scale_1rule", "stream_s": scale_s, "rules": "1_rule", "confirm_off": False, "need_yes": None, "warm": False},
            {"label": "scale_4rules", "stream_s": scale_s, "rules": "4_rules", "confirm_off": False, "need_yes": None, "warm": False},
            {"label": "scale_8rules", "stream_s": scale_s, "rules": "8_rules", "confirm_off": False, "need_yes": None, "warm": False}]


def plan(idle_minutes: float, scale_minutes: float, arm_set: str = "default") -> dict:
    """Arms and the cost estimate (assumptions, not measurements) of one run."""
    a = arms(idle_minutes, scale_minutes, arm_set)
    stream_s = sum(x["stream_s"] for x in a)
    est = ASSUME_START_S + idle_minutes * 60.0 * ASSUME_DECODE_X + stream_s + len(a) * TAIL_S
    return {"gpu": GPU, "containers": 1, "fps": STREAM_FPS, "arm_set": arm_set,
            "arms": [{k: x[k] for k in ("label", "stream_s", "rules", "confirm_off", "need_yes")} for x in a],
            "estimate": {"assumed_start_s": ASSUME_START_S, "assumed_decode_x_real_time": ASSUME_DECODE_X,
                         "container_s": round(est), "wall_min": round(est / 60.0, 1), "usd": round(bc.usd(est), 2),
                         "worst_case_usd": round(bc.usd(TIMEOUT_S), 2),
                         "note": "container seconds x (L40S + 8 cores + 32 GiB) rates; no bill read"}}


def summary_table(arm_rows: list[dict]) -> str:
    """Plain-text table of the arm summaries."""
    head = f"{'arm':<28} {'rules':>5} {'min':>6} {'alerts':>6} {'per_h':>7} {'ticks':>6} {'p50_s':>7} {'p95_s':>7} {'gpu_MiB':>8}"
    lines = [head, "-" * len(head)]
    for r in arm_rows:
        def f(v, fmt):
            return "-" if v is None else format(v, fmt)
        lines.append(f"{r['label']:<28} {r.get('rules_count', 0):>5} {f(r.get('stream_min'), '.2f'):>6} "
                     f"{f(r.get('false_alerts'), 'd'):>6} {f(r.get('false_alerts_per_hour'), '.2f'):>7} {f(r.get('ticks'), 'd'):>6} "
                     f"{f(r.get('tick_p50_s'), '.3f'):>7} {f(r.get('tick_p95_s'), '.3f'):>7} {f(r.get('gpu_mib_peak'), '.0f'):>8}"
                     + (f"  error: {r['error']}" if r.get("error") else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ the container side (needs the live image; not run by the tests)


def stream_frames(clips: list[dict], fps: float = STREAM_FPS, max_s: float | None = None) -> list[tuple[float, bytes]]:
    """The clips concatenated into one list of (stream second, jpeg) at `fps` (ingest.to_jpeg), cut at `max_s` stream seconds."""
    import cv2

    from secondlook.watch import ingest
    frames: list[tuple[float, bytes]] = []
    offset = 0.0
    for c in clips:
        cap = cv2.VideoCapture(c["path"])
        src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        i, nxt = 0, 0.0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = i / src_fps
            i += 1
            if t + 1e-6 < nxt or t >= c["length_s"]:
                continue
            nxt += 1.0 / fps
            ts = round(offset + t, 4)
            if max_s is not None and ts >= max_s:
                break
            frames.append((ts, ingest.to_jpeg(bgr[:, :, ::-1])))
        cap.release()
        offset += c["length_s"]
        if max_s is not None and offset >= max_s:
            break
    return frames


def run_stream_arm(L, sysm, frames: list[tuple[float, bytes]], stream_s: float, rules: list[str], confirm_off: bool,
                   work: pathlib.Path, label: str, warm: bool = False, say=print, need_yes: int | None = None) -> dict:
    """One arm: the watch system on the push source with the stack of `bench_charades.start_stack`, every rule submitted,
    then `frames` pushed at 1x real time from a feeder thread while the loop runs (RealClock, live timing). The loop ends once
    the feeder is done and a window has ended at or after the newest frame (`bench_charades.stream_done`), at --max-seconds, or
    ARM_GRACE_S after that. -> alerts (from events.jsonl), per-window seconds, frame and error fields."""
    from secondlook.watch import build as WB
    from secondlook.watch import confirm as C
    from secondlook.watch import ingest as ING
    from secondlook.watch.events import EventHub
    from secondlook.watch.loop import EVENT_GAP_S, FrameBuffer, RealClock
    from secondlook.watch.vllm_backend import VllmWatchBackend
    ev = work / f"{label}.events.jsonl"
    ev.unlink(missing_ok=True)
    ap = L.run_watch_module().make_parser()
    a = ap.parse_args(arm_argv(L.live_argv(sysm.cfg), confirm_off, stream_s, need_yes))
    WB.resolve_opts(a, ap.error, say)
    clock, buf, hub = RealClock(), FrameBuffer(), EventHub(None, str(ev))
    src = ING.PushSource()
    row: dict = {"label": label, "rules": list(rules), "confirm_off": confirm_off, "need_yes_arg": need_yes,
                 "frames_planned": len(frames)}
    w, timer, feeder, t0 = None, None, None, time.perf_counter()
    fed = threading.Event()
    pushed = {"n": 0}

    def make_backend():
        return C.GatedBackend(VllmWatchBackend(sysm.sc), sysm.gate)

    def feed() -> None:
        try:
            m0 = time.monotonic()
            for seq, (ts, jpeg) in enumerate(frames):
                if w.stop_event.is_set():
                    break
                delay = m0 + ts - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                src.push(seq, time.time() * 1000.0, jpeg)
                pushed["n"] += 1
        finally:
            fed.set()
    try:
        with L.inproc_confirmer(sysm.stack):
            w = WB.build_watch(a, src, make_backend, clock=clock, buffer=buf, hub=hub)
        if w.confirm is not None:     # --confirm off: no confirm stack to wait for
            L.wait_confirm(w.confirm)
        if warm:      # once per container, before the first measured arm: warm-up excluded from the tick times
            row["warm"] = L.warm_models(w, say, sysm.gate)
        w.loop.event_gap_s = EVENT_GAP_S
        w.start()
        for r in rules:
            w.loop.submit(f"tell me when someone {r}")
        feeder = threading.Thread(target=feed, name=f"feed-{label}", daemon=True)
        feeder.start()
        timer = threading.Timer(a.max_seconds + ARM_GRACE_S, w.loop.stop)
        timer.start()

        def finished() -> bool:
            last = buf.last_time()
            return bc.stream_done(fed.is_set(), w.loop.q.empty(), None if last is None else last - w.loop.t0,
                                  max((float(x["end"]) for x in w.loop.windows), default=None))
        w.loop.run(until_s=a.max_seconds, finished=finished)
        if time.perf_counter() - t0 >= a.max_seconds + ARM_GRACE_S:
            row["error"] = f"timeout {a.max_seconds + ARM_GRACE_S:g} s"
    except Exception as e:  # noqa: BLE001 - one failed arm is reported, the next arm runs
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if timer is not None:
            timer.cancel()
        if w is not None:
            try:
                w.stop_pipeline()
                w.close_confirm(a.confirm_drain_s)
            except Exception as e:  # noqa: BLE001
                row.setdefault("error", f"close: {type(e).__name__}: {str(e)[:300]}")
        if feeder is not None:
            feeder.join(5)
        hub.close()
    evs = [json.loads(ln) for ln in ev.read_text().splitlines() if ln.strip()] if ev.exists() else []
    row["alerts"] = [e for e in evs if e.get("type") == "alert"]
    wins = list(w.loop.windows) if w is not None else []
    row["ticks_s"] = [round(float(x["seconds"]), 4) for x in wins]
    row["frames_pushed"] = pushed["n"]
    row["source_stats"] = src.stats()
    row["ingest_error"] = getattr(getattr(w, "ingest", None), "error", None)
    row["need_yes"] = getattr(getattr(getattr(w, "loop", None), "cfg", None), "need_yes", None)      # the value the loop used
    row["arm_s"] = round(time.perf_counter() - t0, 2)
    return row


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-idle")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench, mounted at /vol (= modal_live BENCH)
    RUNS_DIR = f"{L.BENCH}/runs/bench_idle"
    _image = L._image      # the live image has modal_attrib.py and modal_bac_vllm.py
    for _n in ("modal_live.py", "modal_data.py", "bench_charades.py", "bench_idle_multirule.py"):
        _image = _image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")

    @app.function(image=_image, gpu=GPU, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)],
                  cpu=bc.CONTAINER_CPU, memory=bc.CONTAINER_MEM_GIB * 1024, timeout=TIMEOUT_S, retries=0, max_containers=1,
                  min_containers=0)
    def bench_remote(gpu_ok: bool, stamp: str, idle_minutes: float = 30.0, scale_minutes: float = 3.0,
                     arm_set: str = "default", flags: dict | None = None) -> dict:
        from secondlook.watch.loop import DET_ENV
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        os.environ.pop(DET_ENV, None)      # live timing: the push stream runs on the real clock
        bc.apply_flags(flags)              # latency study L2: the scheduling flags of this run (none: the live defaults)
        t0 = time.perf_counter()
        vol.reload()
        out = pathlib.Path(RUNS_DIR, stamp)
        work = out / "work"
        work.mkdir(parents=True, exist_ok=True)
        sysm = bc.start_stack(L, vol.reload, vol.commit)
        start_s = time.perf_counter() - t0
        idle_s, scale_s = idle_minutes * 60.0, scale_minutes * 60.0
        clips = pick_idle_clips(pathlib.Path(L.BENCH), idle_s)
        t_dec = time.perf_counter()
        frames = stream_frames(clips, STREAM_FPS, idle_s)
        decode_s = time.perf_counter() - t_dec
        scale_frames = [f for f in frames if f[0] < scale_s]
        print(f"[bench] {len(clips)} clips, {len(frames)} frames ({decode_s:.0f} s decode), {len(scale_frames)} for scaling",
              flush=True)
        sets = build_rule_sets()
        results = []
        try:
            for arm in arms(idle_minutes, scale_minutes, arm_set):
                rules = sets[arm["rules"]]
                peak = bc.GpuPeak().start()
                row = run_stream_arm(L, sysm, frames if arm["stream_s"] == idle_s else scale_frames, arm["stream_s"], rules,
                                     arm["confirm_off"], work, arm["label"], warm=arm["warm"], need_yes=arm["need_yes"])
                gpu = peak.stop()
                s = summarize_idle_run(arm["label"], rules, arm["stream_s"], row["alerts"], row["ticks_s"], gpu)
                s |= {k: row.get(k) for k in ("error", "need_yes", "frames_planned", "frames_pushed", "source_stats", "ingest_error",
                                              "arm_s")}
                s["alert_times_s"] = sorted(float(e["t"]) for e in row["alerts"] if "t" in e)
                (out / f"{arm['label']}.json").write_text(json.dumps(row, default=str))
                results.append(s)
                print(f"[bench] {arm['label']}: alerts {s['false_alerts']} ticks {s['ticks']} p50 {s['tick_p50_s']} "
                      f"{s.get('error') or ''}", flush=True)
                vol.commit()
        finally:
            try:
                sysm.stack.close()
            except Exception as e:  # noqa: BLE001
                print(f"[bench] stack close: {type(e).__name__}: {e}", flush=True)
        summary = {"stamp": stamp, "gpu": GPU, "fps": STREAM_FPS, "arm_set": arm_set, "idle_minutes": idle_minutes,
                   "latency_flags": dict(flags or {}),
                   "scale_minutes": scale_minutes,
                   "clips": clips, "frames": len(frames), "decode_s": round(decode_s, 1), "start_s": round(start_s, 1),
                   "container_s": round(time.perf_counter() - t0, 1), "memory_line": L.memory_line(), "arms": results}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        vol.commit()
        return summary

    @app.local_entrypoint()
    def bench_main(idle_minutes: float = 30.0, scale_minutes: float = 3.0, dry_run: bool = False, arm_set: str = "default",
                   step: str = "", trigger_tick: bool = False, keep_fps: float = 0.0, step_min_s: float = 0.0, proposer_duty: float = 0.0):
        """The plan and cost estimate; without --dry-run, the paid run on one L40S (LV_MODAL_GPU_OK=1 needed)."""
        flags = bc.latency_flags(step, trigger_tick, keep_fps, step_min_s, proposer_duty)      # L2: checked before anything starts
        print(json.dumps({**plan(idle_minutes, scale_minutes, arm_set), "latency_flags": flags}, indent=1))
        if dry_run:
            return
        if os.environ.get("LV_MODAL_GPU_OK") != "1":
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        if not L.CFG.inproc or L.CFG.gpu != GPU:
            raise SystemExit(f"bench needs LV_LIVE_CONFIRM=inproc and LV_LIVE_GPU={GPU} (have {L.CFG.confirm}, {L.CFG.gpu})")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        commit_id, dirty = bc.git_commit()
        t0 = time.time()
        summary = bench_remote.remote(True, stamp, idle_minutes, scale_minutes, arm_set, flags)
        wall = time.time() - t0
        summary |= {"commit": commit_id, "dirty": dirty, "wall_s": round(wall, 1),
                    "cost_usd": round(bc.usd(summary.get("container_s", 0.0)), 3)}
        d = LOCAL_RUNS / (stamp + bc.flags_suffix(flags))
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        print(f"run: {d}  wall {wall / 60:.1f} min  container {summary.get('container_s')} s  est. ${summary['cost_usd']:.2f}")
        print(summary_table(summary["arms"]))
