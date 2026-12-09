"""T61: person tracks inside the watch prototype. Nothing reads them yet except the web page and the window records.

`PersonTracker` wraps YOLOE-26s-seg (text prompt "person", ultralytics ByteTrack, fp16, conf 0.25); the loading code is
the one of scripts/seg_check.py (M45). `TrackRunner` runs any tracker with `update(t, frame)` on the newest frame of the
buffer at `rate` per second in its own thread; the window loop only reads `latest()`.
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
import time
from collections import defaultdict, deque

WEIGHTS = pathlib.Path("models/yoloe/yoloe-26s-seg.pt")
CONF = 0.25                 # the live default until the T332 adoption rule holds (scripts/track_eval_t295.py, both arms)
TRACK_CONF = 0.1            # T332 (F03 C2): ByteTrack's track_low_thresh, the conf `model.track` needs for its second
                            # association; `PersonTracker(conf=TRACK_CONF)` runs it (new tracks still need new_track_thresh 0.25)
UNTRACKED_CONF = 0.25       # T332: an id-less detection is published (`untracked`) only above this (= CONF, the old NMS floor), so a
                            # box scoring 0.1-0.25 at TRACK_CONF can only extend an existing track, never show up on its own
PROMPTS = ["person"]
RATE_HZ = 4.0
POLL_S = 0.01               # T238: the buffer is looked at this often while no new frame is there
FPS_WINDOW_S = 3.0          # T238: the window of `TrackRunner.fps`
FRAMES = 12                 # T92: decoded frames kept for re-ID crops (3 s at 4/s; T238: the same seconds at a higher rate)
RECENT = 40                # positions kept per id
MS_KEEP = 20000             # T215: tracker step times kept (about 80 min at 4/s)
RATE_HEADROOM = 1.05        # T246 (C-51): the frame-time budget grows this much faster than `rate` (a 16.1 fps camera at 16) ...
RATE_BURST = 2.0            # ... may build up to this many frames ...
RATE_GAP_SLACK = 0.5        # ... and a frame goes with this much less than one frame of budget left (camera jitter)
BACKOFF_MIN_S = 0.5         # T215 (B-A16): wait after a failed step; doubled per failure in a row
BACKOFF_MAX_S = 8.0
ERROR_LOG_S = 10.0          # T215: at most one error line per this many seconds
TRAIL = 200                # T77: results kept for the focus outline (50 s at 4/s)
# T234 (M156): a TensorRT FP16 engine of the same model, classes baked in at export. LV_YOLO_ENGINE names it; next to it
# `<engine>.json` (written by the export, scripts/modal_live.py::yolo_engine) holds the GPU it was built on and its class prompts.
ENGINE_ENV = "LV_YOLO_ENGINE"
ENGINE_IMGSZ = 640          # the export size = ultralytics' default predict size, the one the track() call below uses
OFF = ("", "0", "off", "false", "no")
PT_TRACK_KW = {"quantize": 16}     # the .pt's fp16 (8.4.215 spelling, T223 A-A17); the engine's call adds nothing (as yolo_bench, M156)
# T268 (I3, C6): LV_STREAM_PRIO=1 runs each per-frame model of the main process on its own CUDA stream with a priority, in the order
# V-JEPA encoder > tracker > SAM 3 step. Off by default (every model on the thread's current stream, as before). Priorities only order
# what the GPU picks next; a running kernel is not preempted (T263 c.5).
STREAM_PRIO_ENV = "LV_STREAM_PRIO"
STREAM_ROLES = ("encoder", "tracker", "sam")


def stream_prio_on(env=None) -> bool:
    """T268: LV_STREAM_PRIO (`env`, default os.environ) set to anything but an off value."""
    return (((os.environ if env is None else env).get(STREAM_PRIO_ENV) or "").strip().lower()) not in OFF


def stream_priority(role: str, prio_range: tuple[int, int]) -> int:
    """T268: the CUDA stream priority of `role` within `prio_range` = (lowest, highest) as `torch.cuda.Stream.priority_range()` gives it
    (a lower number is a higher priority, e.g. (0, -5)). encoder = highest, sam = lowest, tracker = one above the highest when the range
    has room (else it shares the highest with the encoder)."""
    if role not in STREAM_ROLES:
        raise ValueError(f"stream role {role!r}: choose from {', '.join(STREAM_ROLES)}")
    low, high = int(prio_range[0]), int(prio_range[1])
    if role == "encoder":
        return high
    if role == "sam":
        return low
    return high + 1 if high + 1 < low else high


def make_stream(role: str, on: bool | None = None, torch_mod=None):
    """T268: a new CUDA stream at `role`'s priority when the switch is on (`on`, default LV_STREAM_PRIO), else None (= the current stream)."""
    if not (stream_prio_on() if on is None else on):
        return None
    if torch_mod is None:
        import torch as torch_mod
    return torch_mod.cuda.Stream(priority=stream_priority(role, torch_mod.cuda.Stream.priority_range()))


def on_stream(stream, torch_mod=None):
    """T268: a context in which `stream` is the thread's current CUDA stream; None = no change. For work whose inputs come from the CPU and
    whose results are copied back to the CPU inside the context (the tracker step, the SAM step): no cross-stream waits are needed."""
    import contextlib
    if stream is None:
        return contextlib.nullcontext()
    if torch_mod is None:
        import torch as torch_mod
    return torch_mod.cuda.stream(stream)


def engine_meta_path(engine) -> pathlib.Path:
    p = pathlib.Path(engine)
    return p.with_name(p.name + ".json")


def engine_meta(gpu: str, prompts=PROMPTS, imgsz: int = ENGINE_IMGSZ) -> dict:
    """What an engine is tied to: the CUDA device name it was built on, the class prompts set before export, the input size."""
    return {"gpu": gpu, "prompts": list(prompts), "imgsz": int(imgsz)}


def write_engine_meta(engine, meta: dict) -> pathlib.Path:
    p = engine_meta_path(engine)
    p.write_text(json.dumps(meta, indent=1) + "\n")
    return p


def engine_problem(engine, gpu: str, prompts=PROMPTS) -> str | None:
    """None when `engine` can serve this device and these prompts; else why not."""
    p = pathlib.Path(engine)
    if not p.is_file():
        return f"no engine file {p}"
    mp = engine_meta_path(p)
    try:
        meta = json.loads(mp.read_text())
    except FileNotFoundError:
        return f"no {mp.name} next to the engine (build GPU and prompts unknown)"
    except (OSError, ValueError) as e:
        return f"{mp.name} unreadable: {type(e).__name__}: {e}"
    want = engine_meta(gpu, prompts)
    for key in ("gpu", "prompts", "imgsz"):
        if meta.get(key) != want[key]:
            return f"engine {key} {meta.get(key)!r} != {want[key]!r}"
    return None


def pick_engine(env, gpu: str, prompts=PROMPTS) -> tuple[str | None, str]:
    """-> (engine path, "") when LV_YOLO_ENGINE names a usable engine, else (None, why the .pt runs)."""
    value = (env.get(ENGINE_ENV) or "").strip()
    if value.lower() in OFF:
        return None, f"{ENGINE_ENV} not set"
    why = engine_problem(value, gpu, prompts)
    return (None, why) if why else (value, "")


def _gpu_name() -> str:
    import torch
    return torch.cuda.get_device_name(0)


def _cuda_sync() -> None:
    import torch
    torch.cuda.synchronize()


def _local_assets() -> None:
    """Never download: serve 'mobileclip2_b.ts' from models/yoloe/ (as scripts/seg_check.py)."""
    import ultralytics.nn.text_model as tm
    import ultralytics.utils.downloads as dl

    def local_only(file, *a, **k):
        p = pathlib.Path(str(file))
        for cand in (p, pathlib.Path("models/yoloe") / p.name):
            if cand.is_file():
                return str(cand)
        raise FileNotFoundError(f"ultralytics wanted {file!s}; looked in cwd and models/yoloe/; download refused")

    dl.attempt_download_asset = local_only
    if getattr(tm, "attempt_download_asset", None) is not None:
        tm.attempt_download_asset = local_only


class PersonTracker:
    def __init__(self, weights: pathlib.Path = WEIGHTS, conf: float = CONF, forget_s: float | None = None, env=None,
                 say=print) -> None:
        """T92: ultralytics ByteTrack keeps a lost track for `track_buffer` = 30 tracker FRAMES (not seconds: no frame-rate
        scaling in this version), i.e. 7.5 s at 4/s and 10 s at 3/s. forget_s = S keeps it for the number of tracker frames
        of the last S seconds instead (so S seconds whatever the real rate); None keeps 30.
        T234: the TensorRT engine of LV_YOLO_ENGINE (`env`, default os.environ) when `pick_engine` accepts it, else `weights`;
        one start-up line says which runs (and why not the engine).
        T332: `conf` goes to `model.track` on both backends; at TRACK_CONF a box scoring 0.1-0.25 can extend an existing track
        (ByteTrack second stage) but cannot start one. The output then holds such boxes with their own "conf"; `untracked` keeps
        only id-less boxes above UNTRACKED_CONF (0.25), as at the old conf."""
        from ultralytics import YOLO, YOLOE
        _local_assets()
        self.conf = conf
        self.forget_s = forget_s
        self._times: deque = deque(maxlen=200)
        engine, why = pick_engine(os.environ if env is None else env, _gpu_name())
        self.model = None
        if engine is not None:
            try:
                self.model = YOLO(engine, task="segment")      # = scripts/modal_live.py::yolo_bench_run (M156 parity)
            except Exception as e:  # noqa: BLE001 - a TensorRT that cannot read the engine falls back to the .pt
                why = f"engine {engine} did not load: {type(e).__name__}: {e}"
        if self.model is not None:
            self.backend, self.track_kw = "tensorrt", {}       # FP16 and the classes are in the engine
            say(f"[lv-live] tracker backend: TensorRT FP16 engine {engine}", flush=True)
        else:
            self.backend, self.track_kw = "pytorch", PT_TRACK_KW
            self.model = YOLOE(str(weights))
            self.model.set_classes(PROMPTS, self.model.get_text_pe(PROMPTS))
            say(f"[lv-live] tracker backend: PyTorch {weights} (engine not used: {why})", flush=True)
        _cuda_sync()
        self.stream = make_stream("tracker", stream_prio_on(os.environ if env is None else env))     # T268: None = the current stream
        if self.stream is not None:
            say(f"[lv-live] tracker on its own CUDA stream, priority {self.stream.priority} ({STREAM_PRIO_ENV})", flush=True)
        self.first = True
        self.recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=RECENT))   # id -> (t, box)
        self.untracked: list[list[float]] = []

    def update(self, t: float, frame) -> list[dict]:
        """frame: BGR array -> [{"id", "box": [x1,y1,x2,y2], "conf"}] (detections without a track id are dropped)."""
        with on_stream(getattr(self, "stream", None)):      # T268: the results are read back to the CPU below, inside
            return self._update(t, frame)

    def _update(self, t: float, frame) -> list[dict]:
        r = self.model.track(frame, conf=self.conf, verbose=False, device=0,
                             persist=not self.first, tracker="bytetrack.yaml", **getattr(self, "track_kw", PT_TRACK_KW))[0]
        self.first = False
        if self.forget_s is not None:
            self._times.append(t)
            n = max(1, sum(1 for x in self._times if t - x <= self.forget_s))
            for tr in getattr(self.model.predictor, "trackers", None) or []:
                tr.max_frames_lost = n
        out: list[dict] = []
        self.untracked = []      # T228: detections of this frame that got no track id (the live view marks them "not tracked")
        if r.boxes is not None and len(r.boxes) and r.boxes.id is None:
            xyxy, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            self.untracked = [[round(float(v), 1) for v in b] for b, c in zip(xyxy, cf, strict=True) if float(c) > UNTRACKED_CONF]
        if r.boxes is not None and len(r.boxes) and r.boxes.id is not None:
            xyxy, cf, ids = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()
            for b, c, i in zip(xyxy, cf, ids, strict=True):
                box = [round(float(v), 1) for v in b]
                out.append({"id": int(i), "box": box, "conf": round(float(c), 3)})
                self.recent[int(i)].append((t, box))
        return out


def decode_jpeg(jpeg: bytes):
    import cv2
    import numpy as np
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def contact_sheet(history, out: str, n: int = 8) -> None:
    """8 frames spread over the run, boxes and ids drawn, 4 per row."""
    import cv2
    import numpy as np
    if not history:
        return
    picks = history if len(history) <= n else [history[round(i * (len(history) - 1) / (n - 1))] for i in range(n)]
    tiles = []
    for t, jpeg, persons in picks:
        img = decode_jpeg(jpeg)
        for p in persons:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (60, 200, 60), 2)
            cv2.putText(img, f"#{p['id']} {p['conf']:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
        cv2.putText(img, f"t={t:.1f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        h, w = img.shape[:2]
        tiles.append(cv2.resize(img, (400, max(1, round(400 * h / w)))))
    th = max(x.shape[0] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, th - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 80])


class TrackRunner:
    """Runs `tracker.update` on the newest buffered frame in a daemon thread: T238: on every new frame (the buffer's `newest_frame`,
    which includes the frames between the kept ones), at most `rate` per second; the buffer is looked at every POLL_S between two.
    The kept histories (trail, decoded frames) hold the same SECONDS as at 4/s whatever the rate."""

    def __init__(self, tracker, buffer, clock, rate: float = RATE_HZ, decode=decode_jpeg, decoded=None) -> None:
        """T246 (C-45, switch --decode-once): `decoded(t)` -> the frame of time `t` already decoded (Ingest.newest_decoded) or None
        (then the JPEG is decoded here as before); `decodes` counts the decodes made here."""
        self.tracker, self.buf, self.clock, self.period, self.decode = tracker, buffer, clock, 1.0 / rate, decode
        self.decoded = decoded
        self.decodes = 0
        self.rate = rate
        scale = max(1.0, rate / RATE_HZ)
        self.stop_flag = threading.Event()
        self._lock = threading.Lock()
        self._latest: dict = {"t": None, "w": None, "h": None, "persons": []}
        self.ids: set[int] = set()
        self._untracked: tuple[float | None, list] = (None, [])
        self._trail: deque = deque(maxlen=round(TRAIL * scale))   # T77: (t, persons) of the last results, for the focus outline
        self._frames: deque = deque(maxlen=round(FRAMES * scale))   # T92: (t, decoded frame) of the last results, for re-ID crops
        self._done: deque = deque(maxlen=round(FPS_WINDOW_S * max(rate, RATE_HZ) * 2) + 8)   # T238: clock time of every result
        self.keep = False                   # True: remember (t, jpeg, persons) of every result, for a contact sheet
        self.history: list[tuple[float, bytes, list[dict]]] = []
        self.ms: deque[float] = deque(maxlen=MS_KEEP)    # T215 (B-A17): the newest only
        self.error: str | None = None      # the last error (T215: the thread goes on after one)
        self.n_errors = 0
        self._backoff = BACKOFF_MIN_S
        self._logged_error = -ERROR_LOG_S
        self._stepped_t: float | None = None     # T246 (C-51): frame time of the last new frame seen by `_due` ...
        self._credit = 1.0                       # ... and the frame-time budget
        self.skipped = 0                    # new frames not tracked: the budget was spent (a camera above the rate)
        self.last_person_wall: float | None = None      # item 7: wall time (epoch s) of the last result with at least one person
        self.thread = threading.Thread(target=self._run, name="tracker", daemon=True)

    def start(self) -> TrackRunner:
        self.thread.start()
        return self

    def stop(self, timeout: float = 15.0) -> None:
        self.stop_flag.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=timeout)

    def _log_error(self) -> None:
        now = time.monotonic()
        if now - self._logged_error >= ERROR_LOG_S:
            self._logged_error = now
            print(f"[lv-live] tracker error ({self.n_errors} so far, retrying): {self.error}", flush=True)

    def latest(self) -> dict:
        with self._lock:
            out = {**self._latest, "persons": list(self._latest["persons"])}
        if self.error is not None:
            out["error"] = self.error          # T215 (B-A16): the page shows it
        return out

    def persons(self) -> list[dict]:
        return self.latest()["persons"]

    def untracked(self) -> tuple[float | None, list]:
        """T228: (time, boxes) of the detections of the newest result that have no track id."""
        with self._lock:
            return self._untracked[0], list(self._untracked[1])

    def trail_since(self, t: float) -> list[tuple[float, list[dict]]]:
        """T77: (time, persons) of every kept result newer than `t`."""
        with self._lock:
            return [(tt, pp) for tt, pp in self._trail if tt > t]

    def recent_frames(self) -> list[tuple[float, object]]:
        """T92: (time, BGR frame) of the last results; the frame each result's boxes were computed on."""
        with self._lock:
            return list(self._frames)

    def fps(self, window_s: float = FPS_WINDOW_S) -> float:
        """T238: tracker results per second over the last `window_s` seconds (clock time)."""
        now = self.clock.now()
        with self._lock:
            n = sum(1 for x in self._done if now - x <= window_s)
        return n / window_s

    def _newest(self):
        # T215 (B-A18): time and frame under one lock; T238: of either kind (the frames between the kept ones too)
        for name in ("newest_frame", "newest"):
            if hasattr(self.buf, name):
                got = getattr(self.buf, name)()
                if got is not None:
                    return got
                break
        return self.buf.last_time(), self.buf.latest()

    def _due(self, t: float) -> bool:
        """T246 (C-51): the rate is a budget on FRAME times, not a sleep of a whole period after each step (which drifted against a
        16.1 fps camera at --track-rate 16: boxes up to 62 ms late, a frame in about 160 skipped). The budget grows by rate x
        RATE_HEADROOM per second of frame time (at most RATE_BURST frames ahead); a frame goes when it holds 1 - RATE_GAP_SLACK of a
        frame (camera jitter). So a camera up to 5% above the rate is tracked on every frame; a faster one is thinned to the rate + 5%."""
        if self._stepped_t is None:
            self._credit = 1.0
        else:
            self._credit = min(RATE_BURST, self._credit + max(0.0, t - self._stepped_t) * self.rate * RATE_HEADROOM)
        self._stepped_t = t
        if self._credit < 1.0 - RATE_GAP_SLACK:
            return False
        self._credit -= 1.0
        return True

    def _run(self) -> None:
        last_t = None          # the newest frame time seen (stepped or skipped)
        self._stepped_t = None
        while not self.stop_flag.is_set():
            t0 = self.clock.now()
            t, jpeg = self._newest()
            if jpeg is None or t == last_t:
                self.stop_flag.wait(POLL_S)      # T238: nothing new yet: look again soon (T246: a new frame goes at once)
                continue
            last_t = t
            if not self._due(t):
                self.skipped += 1
                continue
            if jpeg is not None:
                try:
                    frame = self.decoded(t) if self.decoded is not None else None
                    if frame is None:
                        frame = self.decode(jpeg)
                        self.decodes += 1
                    if frame is not None:
                        persons = self.tracker.update(t, frame)
                        h, w = frame.shape[:2]
                        with self._lock:
                            self._untracked = (t, list(getattr(self.tracker, "untracked", None) or []))      # T228
                            self._latest = {"t": t, "w": w, "h": h, "persons": persons}
                            if persons:
                                self.last_person_wall = time.time()
                            self.ids.update(p["id"] for p in persons)
                            self._trail.append((t, persons))
                            self._frames.append((t, frame))
                            self._done.append(self.clock.now())
                            if self.keep:
                                self.history.append((t, jpeg, persons))
                except Exception as e:  # noqa: BLE001 - tracking must never kill the watch
                    # T215 (B-A16): the thread goes on (with back-off), the error is logged (rate limited) and shown by `latest()`
                    self.error = f"{type(e).__name__}: {e}"
                    self.n_errors += 1
                    self._log_error()
                    self.stop_flag.wait(self._backoff)
                    self._backoff = min(self._backoff * 2, BACKOFF_MAX_S)
                    continue
                self._backoff = BACKOFF_MIN_S
                self.ms.append((self.clock.now() - t0) * 1000)
