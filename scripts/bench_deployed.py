"""The alert benchmarks rerun on the system exactly as the app deploys it: one live service with every background part running.

    python-ml scripts/bench_deployed.py plan [--idle-minutes 15] [--limit 0]          (CPU: the plan and cost estimate; no Modal)
    modal run scripts/bench_deployed.py::bench_main --dry-run                          (the same plan through Modal's entrypoint; no GPU)
    LV_MEMORY_SECRET=1 LV_MEMORY_V2=1 LV_BATCHED_PREFILL=1 LV_MODAL_GPU_OK=1 \\
        modal run scripts/bench_deployed.py::bench_main [--idle-minutes 15] [--limit 0]   (the paid run, one L40S; after review)

"Deployed" (the env lv-control's Setup and Start deploy with): src/secondlook/control/jobs.py MEMORY_DEPLOY (memory v2, the keyframes'
Secret switch, batched prefill) on top of the live defaults; `modal_live.config_from_env` of that env is the config (memory_v2 on,
batched_prefill on, so the confirm engines' budgets 11.26 / 5.28 GiB; TTS on, Kokoro; STT off; person captions every 6 s; scene
captions every 4 s; keyframes every 1 s). The three switches are exported for `modal run` so that the image's environment is the
deployed one (modal_live.container_env bakes LV_MEMORY_V2, LV_ATTRIB_GIB, LV_VJLM_GIB, LV_BATCHED_PREFILL ... into it); the container
checks it again and sets any difference before an engine starts (modal_vjlm_confirm and modal_vjlm_vllm read LV_BATCHED_PREFILL, and
the confirm stack LV_ATTRIB_GIB / LV_VJLM_GIB, from os.environ when they build their engines).

The start is the live class's (modal_live.Live): load() = start_service(cfg) (confirm stack, proposer, tracker, loop, TTS, its own
model warm-up, history store); web() = make_keyframes, make_embedders, memory_v2_kwargs, create_live_app (with the TTS, re-ID labels
and face memory as web() passes them), start_captions, start_memory_v2, freeze_gc; close() = shutdown. As in bench_memory_t305 the
keyframes' disk tier and the face galleries use a throw-away key made in the container (never printed), and the history root (/data)
is the container's own disk. Not used: the HTTP / WebSocket layer (frames go straight into the service's push source, as
bench_memory_t305 and bench_idle_multirule do), the server log tail and the start-progress Dict.

Phase 1, idle: the stream of M212 / M216 (bench_idle_multirule.pick_idle_clips, seed 2026, 16 fps, 1x real time) with RULES_4. The
warm-up (start_service's warm_models, then the memory-v2 embedders loaded) is before the stream; ticks count from the stream's first
frame. Every alert is false; exact one-sided 95% Poisson upper bound per hour (M212's 12.0 / h for 0 in 15 min).

Phase 2, URFD: the 70 pairs of configs/bench_urfd_v1.json (M210) on the same running service. Per clip: every rule removed
(loop.remove_rule), push source new session, loop.reset() (the live server's camera-change reset: frame buffer, score history,
events, tracker, focus, confirm session), GAP_S, the fall rule submitted and waited for until planned, the clip pushed at 16 fps, 1x
real time, then until a window ended at or after its last frame (bench_charades.stream_done) or the clip's deadline, then the held
confirms drained (an answer after a reset is dropped as stale). Window ends and alert times are loop seconds; clip time = loop time -
the loop time of the clip's first push. Scoring: bench_charades.totals with the set's "scoring" block, rows in its format.

Differences to M210 (bench_charades, file source): M210 built a new watch system per clip, fed the file at its own frame rate in
deterministic mode (SECONDLOOK_DETERMINISTIC=1: media-time grid, every check waited for, final checks) with STT, TTS and captions off.
Here the loop runs on the real clock (live timing, as M212), windows on the loop's own 2 s schedule, a window is skipped once the
newest frame is older than live_server.STALE_FRAME_S (so the stream's end is scored only by windows ending within 1.5 s of the last
frame), the rule is planned before the clip's first frame (M210: sent at media second 0), and the captions, scene captions, keyframes,
face memory and TTS run beside the loop. Results: logs/bench_deployed/<stamp>/ (summary.json, rows.jsonl, meta.json, idle.json) and
Volume lv-bench /runs/bench_deployed/<stamp>/. `python-ml scripts/bench_charades.py score logs/bench_deployed/<stamp>` re-scores it.
Only stdlib (+ modal) at the top level.
"""
import argparse
import dataclasses
import datetime
import json
import math
import os
import pathlib
import re
import sys
import threading
import time

try:
    import modal
except ImportError:  # the tests and the plan need no Modal
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (str(HERE), "/repo/scripts"):
    if pathlib.Path(_d, "modal_attrib.py").is_file() and _d not in sys.path:
        sys.path.insert(0, _d)

import bench_charades as bc
import bench_idle_multirule as bi

GPU = "L40S"
SET_PATH = ROOT / "configs" / "bench_urfd_v1.json"      # M210's set
LOCAL_RUNS = ROOT / "logs" / "bench_deployed"
STREAM_FPS = bi.STREAM_FPS                 # 16 fps, as M212 / M216 and the phone
IDLE_MINUTES = 15.0                        # M212 / M216
IDLE_TAIL_S = bi.TAIL_S                    # seconds the idle phase runs past its last frame (10 s)
GAP_S = 2.0                                # quiet seconds between two clips, after the reset (no frame, no rule)
PLAN_WAIT_S = 30.0                         # longest wait for a submitted rule to be planned (then the clip is failed)
DRAIN_S = 20.0                             # longest wait for the held confirms of a clip (bench_charades' finish_confirms default)
LOADER_WAIT_S = 300.0                      # the memory-v2 embedders are loaded before the idle stream (bench_memory_t305)
STEP_S, FIRST_END_S = 2.0, 4.0             # = secondlook.slice.alerts STEP_S / FIRST_END_S (the live window schedule)
SAMPLE_S = 2.0                             # the window records are copied this often (the loop keeps the newest MAX_WINDOWS)
POISSON_CONF = 0.95                        # one-sided, as M212's "12.0 / h" for 0 in 15 min
TIMEOUT_S = 5400                           # the container's hard limit, no retries
# Assumptions of the estimate only (not measurements): the full service start (M216's stack start 187.8 s, plus the voice, the
# face models and the embedders), decode of the idle stream ~1/5 real time (bench_idle_multirule), per-clip overhead.
ASSUME_START_S, ASSUME_LOADER_S = 240.0, 60.0
ASSUME_DECODE_X = bi.ASSUME_DECODE_X
ASSUME_PLAN_S, ASSUME_DRAIN_S, ASSUME_RESET_S = 1.0, 2.0, 1.0
SAFE_ENV = re.compile(r"^(LV_|VLLM_|PYTORCH_|OMP_|TORCHINDUCTOR_|TRITON_)")
UNSAFE_ENV = re.compile(r"KEY|TOKEN|PASSWORD|CREDENTIAL", re.IGNORECASE)
SECRET_SWITCHES = ("LV_MEMORY_SECRET",)      # a name with SECRET whose value is a 0 / 1 switch, not a secret
SUMMARY_KEYS = ("stamp", "gpu", "deployed", "service", "idle", "urfd", "container_s", "start_s")
DEPLOYED_KEYS = ("memory_deploy", "env_applied_in_container", "cfg", "checks")
IDLE_KEYS = ("label", "rules", "stream_min", "false_alerts", "false_alerts_per_hour", "poisson_upper_per_hour", "ticks",
             "tick_p50_s", "tick_p95_s", "gpu_mib_peak", "frames", "activity", "tts_loaded")
URFD_KEYS = ("set", "set_sha256", "pairs", "caught", "pos", "caught_ci95", "neg_alert", "neg", "false_per_min",
             "alerts_inside_clip", "alerts_after_clip", "alerts_between_clips", "totals")


# ------------------------------------------------------------------ pure helpers (tested)


def memory_deploy() -> dict:
    """lv-control's deploy switches (src/secondlook/control/jobs.py MEMORY_DEPLOY and FEATURE_DEPLOY), read from the module itself (one
    definition): the run is the system as every Start deploys it."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from secondlook.control.jobs import FEATURE_DEPLOY, MEMORY_DEPLOY
    return {**MEMORY_DEPLOY, **FEATURE_DEPLOY}


def deployed_cfg(base_env, md: dict, config_from_env):
    """-> (env, cfg): `base_env` with the deploy switches `md` applied on top, and `config_from_env` of it (modal_live's)."""
    env = {**dict(base_env), **md}
    return env, config_from_env(env)


def check_deployed(cfg, gpu: str = GPU) -> list[str]:
    """What keeps `cfg` from being the deployed config of this bench; empty when it is."""
    out = []
    if not getattr(cfg, "memory_v2", False):
        out.append("memory_v2 off")
    if not getattr(cfg, "batched_prefill", False):
        out.append("batched_prefill off")
    if getattr(cfg, "confirm", None) != "inproc":
        out.append(f"confirm {getattr(cfg, 'confirm', None)!r} (needs inproc)")
    if getattr(cfg, "gpu", None) != gpu:
        out.append(f"gpu {getattr(cfg, 'gpu', None)!r} (needs {gpu})")
    if not getattr(cfg, "tts", False):
        out.append("tts off (deployed default on)")
    if getattr(cfg, "stt", False):
        out.append("stt on (deployed default off)")
    return out


def env_problems(env, md: dict) -> list[str]:
    """The deploy switches of `md` that `env` (the local environment of `modal run`) does not hold with the same value: the image's
    environment is built from it, so each one must be exported."""
    return [f"{k}={v}" for k, v in md.items() if (env.get(k) or "").strip() != v]


def env_to_apply(target: dict, current) -> dict:
    """The entries of `target` (modal_live.container_env of the deployed cfg) that `current` (os.environ) lacks or holds differently."""
    return {k: str(v) for k, v in target.items() if current.get(k) != str(v)}


def safe_env(d: dict) -> dict:
    """Only names that are settings (LV_, VLLM_, ...), never a name that holds a key, token, password or credential; for the logs."""
    return {k: v for k, v in sorted(d.items()) if SAFE_ENV.match(k) and (k in SECRET_SWITCHES or not UNSAFE_ENV.search(k))}


def cfg_fields(cfg) -> dict:
    """The effective config fields (a dataclass) plus its `inproc` property."""
    return {**dataclasses.asdict(cfg), "inproc": getattr(cfg, "inproc", None)}


def poisson_cdf(k: int, lam: float) -> float:
    term = total = math.exp(-lam)
    for i in range(1, k + 1):
        term *= lam / i
        total += term
    return total


def poisson_upper(k: int, conf: float = POISSON_CONF) -> float:
    """Exact one-sided upper confidence bound of a Poisson mean after `k` events: the lam with P(X <= k; lam) = 1 - conf (k = 0:
    -ln(1 - conf) = 2.996 at 95%)."""
    if k < 0 or not 0 < conf < 1:
        raise ValueError("k >= 0 and 0 < conf < 1")
    lo, hi = 0.0, max(10.0, 4.0 * (k + 10))
    for _ in range(200):
        mid = (lo + hi) / 2
        if poisson_cdf(k, mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rate_upper_per_hour(k: int, seconds: float, conf: float = POISSON_CONF) -> float | None:
    return None if seconds <= 0 else round(poisson_upper(k, conf) / (seconds / 3600.0), 2)


def clip_deadline_s(length_s: float) -> float:
    """Seconds after a clip's first push before it is ended in any case: as bench_charades.run_seconds (the clip, at least the first
    window end, one step and its TAIL_S)."""
    return max(float(length_s), FIRST_END_S) + STEP_S + bc.TAIL_S


def clip_timeline(lengths: list[float], gap_s: float = GAP_S, plan_s: float = ASSUME_PLAN_S, drain_s: float = ASSUME_DRAIN_S,
                  reset_s: float = ASSUME_RESET_S) -> list[dict]:
    """The planned timeline of the clip phase (seconds from its start; the plan and drain times are assumptions): per clip the reset
    and gap, the rule's planning, the push from `push_s` to `push_s + length`, the end at the deadline at the latest, the drain."""
    out, t = [], 0.0
    for n in lengths:
        start = t
        push = start + reset_s + gap_s + plan_s
        end = push + clip_deadline_s(n)
        t = end + drain_s
        out.append({"start_s": round(start, 3), "push_s": round(push, 3), "last_frame_s": round(push + n, 3),
                    "deadline_s": round(end, 3), "done_s": round(t, 3)})
    return out


def in_span(t: float, span: tuple[float, float]) -> bool:
    return span[0] - 1e-6 <= t <= span[1] + 1e-6


def assign(times: list[float], spans: list[tuple[float, float]]) -> tuple[list[list[float]], list[float]]:
    """Loop times -> per span (loop seconds [first push, end of drain]) the times inside it, and the times inside none."""
    per: list[list[float]] = [[] for _ in spans]
    outside = []
    for t in sorted(float(x) for x in times):
        i = next((j for j, s in enumerate(spans) if in_span(t, s)), None)
        (outside if i is None else per[i]).append(t)
    return per, outside


def to_clip_time(times: list[float], clip0: float) -> list[float]:
    """Loop seconds -> clip seconds (clip0: the loop time of the clip's first push)."""
    return [round(float(t) - clip0, 4) for t in times]


def clip_row(pair: dict, span: tuple[float, float], alerts_loop: list[float], windows: list[dict], decoded_s: float | None,
             extra: dict | None = None) -> dict:
    """One URFD row in bench_charades' format (`totals`): alert and last-window times in clip seconds, per-window seconds of the
    windows that ended inside `span`. Also the alerts inside the clip ([0, length]) and after it."""
    clip0 = span[0]
    wins = sorted((w for w in windows if in_span(float(w["end"]), span)), key=lambda w: float(w["end"]))
    alerts = to_clip_time(alerts_loop, clip0)
    length = float(decoded_s or pair["length_s"])
    return {"video": pair["video"], "rule": pair["rule"], "label": pair["label"], "decoded_s": decoded_s, "phase": "urfd",
            "alerts": alerts, "alerts_loop_s": [round(float(t), 4) for t in alerts_loop],
            "alerts_inside_clip": sum(-1e-6 <= t <= length + 1e-6 for t in alerts),
            "alerts_after_clip": sum(t > length + 1e-6 for t in alerts),
            "ticks_s": [round(float(w["seconds"]), 4) for w in wins],
            "last_end": round(float(wins[-1]["end"]) - clip0, 4) if wins else None,
            "window_ends_s": to_clip_time([w["end"] for w in wins], clip0),
            "clip0_loop_s": round(clip0, 4), "span_end_loop_s": round(span[1], 4), **(extra or {})}


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


ACTIVITY = {"scene_captions_done": ("mv2", "scene", "done"), "scene_periods": ("mv2", "scene", "periods"),
            "keyframes_taken": ("mv2", "keyframe_timer", "taken"), "keyframes_embedded": ("mv2", "keyframe_timer", "embedded"),
            "keyframes_added": ("mv2", "keyframes", "added"), "keyframes_written": ("mv2", "keyframes", "written"),
            "person_captions_done": ("captions", "done"), "person_captions_attempted": ("captions", "attempted"),
            "appearance_captions_done": ("captions", "appearance", "done"), "memory_records": ("memory", "records"),
            "memory_scenes": ("memory", "scenes")}


def activity(before: dict, after: dict) -> dict:
    """The background counters (memory v2, captions, history memory) gained between two snapshots ({"mv2", "captions", "memory"}:
    each part's own `stats()`); None where a part is off or lacks the counter."""
    out = {}
    for name, path in ACTIVITY.items():
        a, b = _get(after, *path), _get(before, *path)
        out[name] = None if not isinstance(a, int | float) else a - (b if isinstance(b, int | float) else 0)
    return out


def frames_delta(before: dict, after: dict) -> dict:
    """Push-source counters gained in a phase (PushSource.stats): received, dropped (replaced unread + out of order), decode errors."""
    def d(k):
        return int(after.get(k) or 0) - int(before.get(k) or 0)
    return {"received": d("received"), "dropped": d("replaced") + d("dropped_order"), "replaced": d("replaced"),
            "dropped_order": d("dropped_order"), "decode_errors": d("decode_errors")}


def idle_summary(rules: list[str], stream_s: float, alerts: list[dict], ticks_s: list[float], gpu_mib_peak, frames: dict,
                 act: dict, tts_loaded: bool, extra: dict | None = None) -> dict:
    """Phase 1: bench_idle_multirule's arm summary plus the Poisson bound, frames, background activity and the voice."""
    s = bi.summarize_idle_run("deployed_4rules_idle", rules, stream_s, alerts, ticks_s, gpu_mib_peak)
    return {**s, "poisson_upper_per_hour": rate_upper_per_hour(len(alerts), stream_s), "poisson_conf": POISSON_CONF,
            "frames": frames, "activity": act, "tts_loaded": bool(tts_loaded),
            "alert_times_s": sorted(round(float(e["t"]), 3) for e in alerts if "t" in e), **(extra or {})}


def urfd_summary(rows: list[dict], the_set: dict, set_sha: str, between: int) -> dict:
    """Phase 2: bench_charades.totals (the set's own scoring) and the alert placement counts."""
    t = bc.totals(rows, the_set)
    ok = [r for r in rows if not r.get("error")]
    return {"set": the_set["name"], "set_sha256": set_sha, "pairs": len(rows), "caught": t["caught"], "pos": t["pos"],
            "caught_ci95": t["caught_ci95"], "neg_alert": t["neg_alert"], "neg": t["neg"], "neg_alert_ci95": t["neg_alert_ci95"],
            "false_per_min": t["false_per_min"], "alerts_inside_clip": sum(r.get("alerts_inside_clip", 0) for r in ok),
            "alerts_after_clip": sum(r.get("alerts_after_clip", 0) for r in ok), "alerts_between_clips": between,
            "tick_p50_s": t["tick_p50_s"], "tick_p95_s": t["tick_p95_s"], "ticks": t["ticks"], "totals": t}


def summary_problems(s: dict) -> list[str]:
    """Missing keys of the summary schema (top level, `deployed`, `idle`, `urfd`)."""
    out = [k for k in SUMMARY_KEYS if k not in s]
    for part, keys in (("deployed", DEPLOYED_KEYS), ("idle", IDLE_KEYS), ("urfd", URFD_KEYS)):
        sub = s.get(part)
        if isinstance(sub, dict) and not sub.get("error"):
            out += [f"{part}.{k}" for k in keys if k not in sub]
    return out


def plan(idle_minutes: float = IDLE_MINUTES, limit: int = 0, set_path=SET_PATH, md: dict | None = None) -> dict:
    """Phases and the cost estimate (assumptions, not measurements) of one run."""
    s = bc.load_set(set_path)
    pairs = bc.select(s["pairs"], limit)
    tl = clip_timeline([p["length_s"] for p in pairs])
    idle_s = idle_minutes * 60.0
    urfd_s = tl[-1]["done_s"] if tl else 0.0
    est = ASSUME_START_S + ASSUME_LOADER_S + idle_s * ASSUME_DECODE_X + idle_s + IDLE_TAIL_S + DRAIN_S + urfd_s
    return {"gpu": GPU, "containers": 1, "fps": STREAM_FPS, "memory_deploy": md if md is not None else memory_deploy(),
            "idle": {"minutes": idle_minutes, "rules": list(bi.RULES_4), "seed": bi.SEED, "clips_from": f"/{bi.IDLE_DIR}",
                     "tail_s": IDLE_TAIL_S},
            "urfd": {"set": s["name"], "set_sha256": bc.sha256_file(set_path), "pairs": len(pairs), "subset": bc.subset_counts(pairs),
                     "video_s": round(sum(p["length_s"] for p in pairs), 1), "gap_s": GAP_S, "plan_wait_max_s": PLAN_WAIT_S,
                     "drain_max_s": DRAIN_S, "scoring": s["scoring"], "phase_s": round(urfd_s, 1)},
            "estimate": {"assumed_start_s": ASSUME_START_S, "assumed_loader_s": ASSUME_LOADER_S,
                         "assumed_decode_x_real_time": ASSUME_DECODE_X, "assumed_plan_s": ASSUME_PLAN_S,
                         "assumed_drain_s": ASSUME_DRAIN_S, "assumed_reset_s": ASSUME_RESET_S,
                         "container_s": round(est), "wall_min": round(est / 60.0, 1), "usd": round(bc.usd(est), 2),
                         "timeout_s": TIMEOUT_S, "worst_case_usd": round(bc.usd(TIMEOUT_S), 2),
                         "note": "container seconds x (L40S + 8 cores + 32 GiB) rates; no bill read"}}


# ------------------------------------------------------------------ the container side (needs the live image; not run by the tests)


class Collector:
    """Alert events from the service's hub (a FanoutHub subscriber: it runs in the emitting thread and only appends) and the loop's
    window records, copied every SAMPLE_S seconds by end time (the loop keeps the newest MAX_WINDOWS only)."""

    def __init__(self, loop) -> None:
        self.loop, self.alerts, self.windows = loop, [], {}
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.t = threading.Thread(target=self._run, name="bench-windows", daemon=True)

    def on_event(self, ev: dict) -> None:
        if ev.get("type") == "alert" and "t" in ev:
            with self.lock:
                self.alerts.append({k: ev.get(k) for k in ("t", "label", "p_yes", "t_emit", "person", "scope") if k in ev})

    def sample(self) -> None:
        for x in list(self.loop.windows):
            self.windows.setdefault(float(x["end"]), {"end": float(x["end"]), "seconds": float(x["seconds"])})

    def _run(self) -> None:
        while not self.stop_ev.wait(SAMPLE_S):
            self.sample()

    def start(self) -> "Collector":
        self.t.start()
        return self

    def stop(self) -> None:
        self.stop_ev.set()
        self.t.join(5)
        self.sample()

    def alert_times(self) -> list[float]:
        with self.lock:
            return [float(a["t"]) for a in self.alerts]


def snapshot(svc) -> dict:
    """The background parts' counters now (see `activity`)."""
    def safe(fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}
    mem = getattr(svc.history, "memory", None)
    return {"mv2": safe(svc.mv2.stats) if svc.mv2 is not None else None,
            "captions": safe(svc.captions.stats) if svc.captions is not None else None,
            "memory": safe(mem.stats) if mem is not None and hasattr(mem, "stats") else None}


def isolate(w) -> None:
    """Between two clips: every rule off, a new push session, the camera-change reset (buffer, history, events, tracker, focus,
    confirm session), as the live server does when another camera becomes active."""
    for it in list(w.loop.items):
        w.loop.remove_rule(it.label)
    w.ingest.src.new_session()
    w.loop.reset()


def wait_planned(loop, n: int, max_s: float = PLAN_WAIT_S) -> float | None:
    """Seconds until the loop holds `n` rules and its instruction queue is empty; None after `max_s`."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_s:
        if len(loop.items) >= n and loop.q.empty():
            return round(time.monotonic() - t0, 3)
        time.sleep(0.05)
    return None


def drain(loop, max_s: float = DRAIN_S) -> dict:
    """Wait for the held confirms (an answer that comes after the next reset is dropped as stale)."""
    t0 = time.monotonic()
    while getattr(loop, "pending", None) and time.monotonic() - t0 < max_s:
        time.sleep(0.05)
    return {"drain_s": round(time.monotonic() - t0, 3), "pending_left": len(getattr(loop, "pending", {}) or {})}


def push_frames(w, frames: list[tuple[float, bytes]], seq0: int = 0) -> tuple[float, float, int]:
    """`frames` pushed into the service's push source at 1x real time. -> (loop time of the first push, of the last, frames pushed)."""
    src, loop = w.ingest.src, w.loop
    first = last = None
    m0 = time.monotonic()
    for i, (ts, jpeg) in enumerate(frames):
        delay = m0 + ts - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        now = loop._rel()
        first = now if first is None else first
        src.push(seq0 + i, time.time() * 1000.0, jpeg)
        last = now
    return (loop._rel() if first is None else first), (loop._rel() if last is None else last), len(frames)


def wait_window_after(loop, coll: Collector, newest: float, deadline_loop: float) -> bool:
    """Until a window ended at or after `newest` (loop seconds; bench_charades.stream_done) or the loop time passes the deadline."""
    while loop._rel() < deadline_loop:
        coll.sample()
        if bc.stream_done(True, loop.q.empty(), newest, max(coll.windows, default=None)):
            return True
        time.sleep(0.1)
    return False


def start_deployed(L, cfg, reload, commit, say=print):
    """modal_live.Live's load() and web(), with throw-away keys for the keyframes and the face galleries."""
    import base64
    import secrets as pysecrets
    import types

    from secondlook.watch.live_server import create_live_app, freeze_gc
    os.environ["OMP_NUM_THREADS"] = str(L.OMP_THREADS)
    if L.WEIGHTS_FROM_VOLUME:
        L.link_weights(L.weights_root(cfg))
    w, history = L.start_service(cfg, os.environ, commit, reload=reload, say=say)
    kf = L.make_keyframes(cfg, history, env={**os.environ, "LV_MEMORY_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()}, say=say)
    emb = L.make_embedders(cfg, say=say)
    v2 = L.memory_v2_kwargs(cfg, w, kf, emb)
    faces = L.label_faces(history, None, env={**os.environ, "LV_FACE_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()})
    app = create_live_app(w, pysecrets.token_urlsafe(24), history, stt=getattr(w, "stt", None), embedder=L.label_embedder(w),
                          tts=getattr(w, "tts", None), faces=faces, **L.control_url_kwargs(create_live_app, os.environ), **v2)
    labels = app.state.live.labels
    captions = L.start_captions(cfg, w, history, labels, say=say)
    mv2 = L.start_memory_v2(cfg, w, history, labels, kf, say=say, embedders=emb)
    freeze_gc()
    return types.SimpleNamespace(w=w, history=history, app=app, captions=captions, mv2=mv2, faces=faces, kf=kf)


def run_idle(svc, frames: list[tuple[float, bytes]], stream_s: float, say=print) -> dict:
    w = svc.w
    isolate(w)
    for r in bi.RULES_4:
        w.loop.submit(f"tell me when someone {r}")
    plan_s = wait_planned(w.loop, len(bi.RULES_4), 2 * PLAN_WAIT_S)
    if svc.mv2 is not None and getattr(svc.mv2, "loader", None) is not None:
        svc.mv2.loader.join(LOADER_WAIT_S)      # warm-up: the embedders loaded before the stream (bench_memory_t305)
    coll = Collector(w.loop)
    w.hub.subscribe(coll.on_event)
    coll.start()
    src0, act0 = w.ingest.src.stats(), snapshot(svc)
    peak = bc.GpuPeak().start()
    t_first, t_last, n = push_frames(w, frames)
    wait_window_after(w.loop, coll, t_last, t_last + IDLE_TAIL_S)
    dr = drain(w.loop)
    t_end = w.loop._rel()
    gpu = peak.stop()
    coll.stop()
    w.hub.unsubscribe(coll.on_event)
    span = (t_first, t_end)
    alerts = [a for a in coll.alerts if in_span(float(a["t"]), span)]
    ticks = [x["seconds"] for e, x in sorted(coll.windows.items()) if in_span(e, span)]
    s = idle_summary(list(bi.RULES_4), stream_s, alerts, ticks, gpu, frames_delta(src0, w.ingest.src.stats()),
                     activity(act0, snapshot(svc)), getattr(w, "tts", None) is not None,
                     {"tts_engine": type(getattr(w, "tts", None)).__name__, "frames_planned": len(frames), "frames_pushed": n,
                      "plan_wait_s": plan_s, "drain": dr, "gpu_peak_error": peak.error, "need_yes": w.loop.cfg.need_yes,
                      "event_gap_s": w.loop.event_gap_s, "stale_s": w.loop.cfg.stale_s,
                      "ingest_error": getattr(w.ingest, "error", None)})
    if plan_s is None:
        s["error"] = f"the rules were not planned within {2 * PLAN_WAIT_S:g} s"
    say(f"[bench] idle: alerts {s['false_alerts']} in {s['stream_min']} min, ticks {s['ticks']} p50 {s['tick_p50_s']} "
        f"p95 {s['tick_p95_s']}, dropped {s['frames']['dropped']}", flush=True)
    return s


def run_urfd(svc, pairs: list[dict], clips: dict, sentences: dict, rows_path: pathlib.Path, commit, say=print) -> tuple[list[dict], int]:
    """Phase 2. -> (rows in bench_charades' format, alerts that fell between clips)."""
    w = svc.w
    coll = Collector(w.loop)
    w.hub.subscribe(coll.on_event)
    coll.start()
    peak = bc.GpuPeak().start()
    spans, metas = [], []
    seq = 0
    for i, p in enumerate(pairs):
        meta: dict = {}
        c = clips[p["video"]]
        try:
            isolate(w)
            time.sleep(GAP_S)
            src0 = w.ingest.src.stats()
            w.loop.submit(f"tell me when someone {sentences[p['rule']]}")
            meta["plan_wait_s"] = wait_planned(w.loop, 1)
            if meta["plan_wait_s"] is None:
                raise RuntimeError(f"the rule was not planned within {PLAN_WAIT_S:g} s")
            t_first, t_last, n = push_frames(w, c["frames"], seq)
            seq += n
            meta["frames_pushed"] = n
            meta["window_after_last_frame"] = wait_window_after(w.loop, coll, t_last, t_first + clip_deadline_s(c["length_s"]))
            meta["drain"] = drain(w.loop)
            meta["frames"] = frames_delta(src0, w.ingest.src.stats())
            spans.append((t_first, w.loop._rel()))
        except Exception as e:  # noqa: BLE001 - one failed clip is a counted failure, the next one runs
            meta["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            spans.append(None)
        meta["gpu_mib_peak"] = peak.peak
        metas.append(meta)
        say(f"[bench] urfd {i + 1}/{len(pairs)} {p['video']} {p['label']}: {meta.get('error') or 'ok'}", flush=True)
    gpu = peak.stop()
    coll.stop()
    w.hub.unsubscribe(coll.on_event)
    good = [s for s in spans if s is not None]
    per, outside = assign(coll.alert_times(), good)
    wins = list(coll.windows.values())
    rows, k = [], 0
    for p, s, m in zip(pairs, spans, metas, strict=True):
        if s is None:
            rows.append({"video": p["video"], "rule": p["rule"], "label": p["label"], "phase": "urfd", **m})
            continue
        rows.append(clip_row(p, s, per[k], wins, clips[p["video"]]["decoded_s"], {**m, "gpu_mib_peak": gpu}))
        k += 1
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    commit()
    return rows, len(outside)


def decode_clips(pairs: list[dict], vol_root: str, say=print) -> dict:
    """Each URFD clip decoded once to (clip second, jpeg) at STREAM_FPS (bench_idle_multirule.stream_frames)."""
    out = {}
    for p in pairs:
        path = f"{vol_root}/{bc.pair_path(p)}"
        dec = bc.probe_seconds(path, say, p["video"])
        n = float(dec or p["length_s"])
        out[p["video"]] = {"frames": bi.stream_frames([{"path": path, "length_s": n}], STREAM_FPS), "decoded_s": dec, "length_s": n}
    return out


def run_bench(stamp: str, md: dict, the_set: dict, set_sha: str, idle_minutes: float, limit: int, out_root: str, vol_root: str,
              reload, commit, say=print) -> dict:
    import modal_live as L
    from secondlook.watch.loop import DET_ENV
    os.environ.pop(DET_ENV, None)      # live timing (real clock), as the deployed loop
    t0 = time.perf_counter()
    os.environ.update(md)
    _, cfg = deployed_cfg(os.environ, md, L.config_from_env)
    applied = env_to_apply(L.container_env(cfg), os.environ)      # empty when the image was built with the switches exported
    os.environ.update(applied)      # before any engine starts: the confirm engines read LV_BATCHED_PREFILL / LV_*_GIB here
    problems = check_deployed(cfg)
    if problems:
        raise RuntimeError(f"not the deployed config: {', '.join(problems)}")
    out = pathlib.Path(out_root, stamp)
    out.mkdir(parents=True, exist_ok=True)
    deployed = {"memory_deploy": md, "env_applied_in_container": safe_env(applied), "cfg": cfg_fields(cfg), "checks": problems,
                "batched_prefill_readers": {"modal_live.config_from_env": cfg.batched_prefill}}
    pairs = bc.select(the_set["pairs"], limit)
    sentences = {r["id"]: r["sentence"] for r in the_set["rules"]}
    idle_s = idle_minutes * 60.0
    t_dec = time.perf_counter()
    idle_clips = bi.pick_idle_clips(pathlib.Path(vol_root), idle_s) if idle_s > 0 else []
    idle_frames = bi.stream_frames(idle_clips, STREAM_FPS, idle_s) if idle_s > 0 else []
    clips = decode_clips(pairs, vol_root, say)
    decode_s = time.perf_counter() - t_dec
    say(f"[bench] decoded {len(idle_frames)} idle frames, {len(clips)} URFD clips in {decode_s:.0f} s", flush=True)
    t_start = time.perf_counter()
    svc = start_deployed(L, cfg, reload, commit, say)
    start_s = time.perf_counter() - t_start
    try:
        import modal_vjlm_confirm as MC
        import modal_vjlm_vllm as MV
        deployed["batched_prefill_readers"] |= {"modal_vjlm_confirm.batched_prefill": MC.batched_prefill(),
                                                "modal_vjlm_vllm.batched_prefill": MV.batched_prefill()}
    except Exception as e:  # noqa: BLE001 - reported, not fatal
        deployed["batched_prefill_readers"]["error"] = f"{type(e).__name__}: {e}"
    service = {"tts_loaded": getattr(svc.w, "tts", None) is not None, "tts_engine": type(getattr(svc.w, "tts", None)).__name__,
               "stt_loaded": getattr(svc.w, "stt", None) is not None, "captions": svc.captions is not None,
               "memory_v2": svc.mv2 is not None, "keyframes_disk": getattr(svc.kf, "disk", None), "faces": svc.faces is not None,
               "memory_line_ready": L.memory_line(svc.w)}
    summary: dict = {"stamp": stamp, "gpu": GPU, "fps": STREAM_FPS, "deployed": deployed, "service": service,
                     "idle_clips": idle_clips, "decode_s": round(decode_s, 1), "start_s": round(start_s, 1)}
    try:
        try:
            summary["idle"] = run_idle(svc, idle_frames, idle_s, say) if idle_frames else {"error": "idle phase skipped (0 minutes)"}
        except Exception as e:  # noqa: BLE001 - phase 2 still runs
            summary["idle"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        (out / "idle.json").write_text(json.dumps(summary["idle"], indent=1, default=str))
        commit()
        try:
            rows, between = run_urfd(svc, pairs, clips, sentences, out / "rows.jsonl", commit, say)
            summary["urfd"] = urfd_summary(rows, the_set, set_sha, between) | {"limit": limit}
        except Exception as e:  # noqa: BLE001
            summary["urfd"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        service["memory_line_end"] = L.memory_line(svc.w)
    finally:
        service["shutdown"] = L.shutdown(svc.w, svc.history, svc.captions, say=say, memory_v2=svc.mv2)
    summary["container_s"] = round(time.perf_counter() - t0, 1)
    summary["schema_problems"] = summary_problems(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    commit()
    rows_text = (out / "rows.jsonl").read_text() if (out / "rows.jsonl").exists() else ""
    return {"summary": summary, "rows_jsonl": rows_text}


# ------------------------------------------------------------------ Modal wiring

if modal is not None:
    import modal_live as L

    app = modal.App("lv-bench-deployed")
    vol = modal.Volume.from_name(L.BENCH_VOLUME, create_if_missing=True)      # lv-bench at /vol: weights, caches, idle and URFD clips
    RUNS_DIR = f"{L.BENCH}/runs/bench_deployed"
    _image = L._image
    for _n in ("modal_live.py", "modal_data.py", "bench_charades.py", "bench_idle_multirule.py", "bench_deployed.py"):
        _image = _image.add_local_file(str(HERE / _n), f"/repo/scripts/{_n}")

    @app.function(image=_image, gpu=GPU, volumes={L.BENCH: vol}, secrets=[modal.Secret.from_name(L.SECRET_HF)], cpu=L.LIVE_CPU,
                  memory=32 * 1024, timeout=TIMEOUT_S, retries=0, max_containers=1, min_containers=0)
    def bench_remote(gpu_ok: bool, stamp: str, md: dict, the_set: dict, set_sha: str, idle_minutes: float, limit: int) -> dict:
        from modal_bac_vllm import require_gpu_ok
        require_gpu_ok(gpu_ok)
        vol.reload()
        return run_bench(stamp, md, the_set, set_sha, idle_minutes, limit, RUNS_DIR, L.BENCH, vol.reload, vol.commit)

    @app.local_entrypoint()
    def bench_main(idle_minutes: float = IDLE_MINUTES, limit: int = 0, dry_run: bool = False):
        """The plan and cost estimate; without --dry-run, the paid run on one L40S (LV_MODAL_GPU_OK=1 and the three deploy switches
        exported)."""
        md = memory_deploy()
        print(json.dumps(plan(idle_minutes, limit, SET_PATH, md), indent=1))
        if dry_run:
            return
        if os.environ.get("LV_MODAL_GPU_OK") != "1":
            raise SystemExit("LV_MODAL_GPU_OK=1 is not set")
        missing = env_problems(os.environ, md)
        if missing:
            raise SystemExit(f"export the deploy switches first (the image's environment is built from them): {' '.join(missing)}")
        problems = check_deployed(L.CFG)
        if problems:
            raise SystemExit(f"modal_live.CFG is not the deployed config: {', '.join(problems)}")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        commit_id, dirty = bc.git_commit()
        the_set = bc.load_set(SET_PATH)
        set_sha = bc.sha256_file(SET_PATH)
        t0 = time.time()
        rep = bench_remote.remote(True, stamp, md, the_set, set_sha, idle_minutes, limit)
        wall = time.time() - t0
        summary = rep["summary"] | {"commit": commit_id, "dirty": dirty, "wall_s": round(wall, 1),
                                    "cost_usd": round(bc.usd(rep["summary"].get("container_s", 0.0)), 3)}
        d = LOCAL_RUNS / stamp
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        (d / "idle.json").write_text(json.dumps(summary.get("idle"), indent=1, default=str))
        (d / "rows.jsonl").write_text(rep["rows_jsonl"])
        meta = {"ticket": "bench_deployed", "config": "deployed", "set": the_set["name"], "set_sha256": set_sha, "limit": limit,
                "stamp": stamp, "date": datetime.date.today().isoformat(), "commit": commit_id, "dirty": dirty, "gpu": GPU,
                "containers": 1, "wall_s": round(wall, 1), "container_s": summary.get("container_s"), "cost_usd": summary["cost_usd"]}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"run: {d}  wall {wall / 60:.1f} min  container {summary.get('container_s')} s  est. ${summary['cost_usd']:.2f}")
        print(json.dumps({k: summary.get(k) for k in ("idle", "service")}, indent=1, default=str))
        if rep["rows_jsonl"]:
            print(bc.BENCH_HEADER)
            print(bc.score_run(d, SET_PATH))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan",), help="plan: the phases and the cost estimate (CPU; nothing is started)")
    ap.add_argument("--idle-minutes", type=float, default=IDLE_MINUTES)
    ap.add_argument("--limit", type=int, default=0, help="URFD pairs (stratified, bench_charades.select); 0 = all 70")
    a = ap.parse_args(argv)
    pl = plan(a.idle_minutes, a.limit)
    print(json.dumps(pl, indent=1))
    e = pl["estimate"]
    print(f"estimate: {e['container_s']} s on one {GPU} = ${e['usd']:.2f} ({e['wall_min']} min; cap {e['timeout_s']} s = "
          f"${e['worst_case_usd']:.2f})")


if __name__ == "__main__":
    main()
