"""T53: the minimal web page of the watch prototype (FastAPI + uvicorn, as ui/server.py)."""
from __future__ import annotations

import asyncio
import collections
import contextvars
import functools
import io
import json
import logging
import os
import pathlib
import threading
import time
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PAGE = pathlib.Path(__file__).resolve().parent / "static" / "watch.html"
CLIP_FPS = 4.0             # the animated clip of an alert: its 8 stored frames at 4 frames per second, looped
CLIP_LONG_SIDE = 480
CLIP_CACHE = 16            # animated clips kept in memory (most recently used)
MAX_INSTRUCTION_CHARS = 500      # T243 (C-29): a pasted page of text is refused, not carried in every event, log line and state message
RECIPE_RETRY_S = 0.5             # a recipe rule the planner queue had no room for is offered again this often (in order)
RECIPE_BACKLOG_MAX = 40          # recipe rules waiting for room; more are refused with 429
PREVIEW_MAX = 20                 # POST /api/instruct/preview: at most this many in PREVIEW_WINDOW_S (it may call the planner model)
PREVIEW_WINDOW_S = 60.0
PREVIEW_CONCURRENT = 2
MAX_PAUSE_MIN = 24 * 60          # a rule's snooze is at most a day (until tomorrow is local midnight)


def blocking(fn):
    """T243 (C-23): a route whose body blocks (a lock, the database, a file), as an `async def` that runs the body on the event loop's
    executor. A plain `def` route ran on anyio's thread pool, which drops idle threads after 10 s: the next request after a quiet spell
    made the event loop start a thread and wait for it among 75 busy ones (962 ms with no frame read or sent, 24 Nov). The live server
    sets the loop's executor to one whose threads are all started at start-up and never dropped (live_server.prestart_executor)."""
    @functools.wraps(fn)
    async def run(*args, **kwargs):      # the request's context variables go along (the asker's zone, live_server._ASKER_TZ), as with anyio
        ctx = contextvars.copy_context()
        return await asyncio.get_running_loop().run_in_executor(None, functools.partial(ctx.run, fn, *args, **kwargs))
    return run


class Instruct(BaseModel):
    """`tz_offset_min`: the page's JavaScript getTimezoneOffset() (minutes to add to local time to get UTC); the clock hours of the
    rule ("between 11 PM and 6 AM") are read in that zone. `about`: the person label the page was showing (the alert just opened):
    "track this person" means them (watch/auto_select.py ABOUT)."""
    text: str
    tz_offset_min: int | None = Field(None, ge=-840, le=840)
    about: str | None = Field(None, pattern=r"^P\d{1,2}$")


class TierBody(BaseModel):
    label: str
    tier: str


class LevelBody(BaseModel):
    label: str
    level: str


class PauseBody(BaseModel):
    """A rule's snooze: `minutes` (0 = resume) or `until: "tomorrow"` (local midnight in `tz_offset_min`, the page's
    getTimezoneOffset(); default the zone of the newest instruction)."""
    label: str
    minutes: int | None = Field(None, ge=0, le=MAX_PAUSE_MIN)
    until: Literal["tomorrow"] | None = None
    tz_offset_min: int | None = Field(None, ge=-840, le=840)


def pause_until(now: float, minutes: int | None = None, until: str | None = None, tz_offset_min: int = 0) -> float:
    """The wall time (epoch s) a snooze ends: `now` + `minutes` (0 = resume: 0.0), or the next local midnight for until="tomorrow"
    (`tz_offset_min` as getTimezoneOffset(): minutes to add to local time to get UTC)."""
    if until == "tomorrow":
        local = now - tz_offset_min * 60.0
        return local - (local % 86400.0) + 86400.0 + tz_offset_min * 60.0
    if not minutes:
        return 0.0
    return now + 60.0 * minutes


class PreviewLimit:
    """POST /api/instruct/preview may call the planner model: at most `n` previews in `window_s` and `concurrent` at once (429)."""

    def __init__(self, n: int = PREVIEW_MAX, window_s: float = PREVIEW_WINDOW_S, concurrent: int = PREVIEW_CONCURRENT,
                 clock=time.monotonic) -> None:
        self.n, self.window_s, self.clock = n, window_s, clock
        self.times: collections.deque[float] = collections.deque()
        self.free = threading.BoundedSemaphore(concurrent)
        self.lock = threading.Lock()

    def enter(self) -> bool:
        now = self.clock()
        with self.lock:
            while self.times and now - self.times[0] >= self.window_s:
                self.times.popleft()
            if len(self.times) >= self.n or not self.free.acquire(blocking=False):
                return False
            self.times.append(now)
        return True

    def leave(self) -> None:
        self.free.release()


class RecipeApply(BaseModel):
    """A recipe pack to add: `rules` are indexes into the pack's rules (default: all), in the order given."""
    id: str
    rules: list[int] | None = None
    tz_offset_min: int | None = Field(None, ge=-840, le=840)


class Answer(BaseModel):
    yes: bool


class Ask(BaseModel):
    """T199: a question about the past in words; `tz_offset_min` is the asker's zone (minutes east of UTC) for clock times."""
    text: str
    tz_offset_min: int = 0
    session: str | None = None


class Feedback(BaseModel):
    """A rating of an alert: "true" (a real event) or "false" (a false alarm), with an optional short note."""
    verdict: Literal["true", "false"]
    note: str | None = Field(None, max_length=200)


def animated_webp(frames: list[bytes], fps: float = CLIP_FPS, long_side: int = CLIP_LONG_SIDE) -> bytes:
    """JPEG frames -> one looping animated WebP (Pillow, CPU), each frame scaled so its long side is at most `long_side`."""
    from PIL import Image
    imgs = []
    for j in frames:
        with Image.open(io.BytesIO(j)) as im:
            im = im.convert("RGB")
            im.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
            imgs.append(im)
    if not imgs:
        raise ValueError("no frames")
    out = io.BytesIO()
    imgs[0].save(out, format="WEBP", save_all=True, append_images=imgs[1:], duration=round(1000 / fps), loop=0, quality=70, method=4)
    return out.getvalue()


class Retention(BaseModel):
    """The history retention in days, set on the Settings page (history.KEEP_DAYS_RANGE)."""
    keep_days: int = Field(ge=1, le=90)


DIGEST_DEFAULT_MS = 24 * 3_600_000      # the digest's range when none is given: the last 24 h
DIGEST_MAX_MS = 31 * 24 * 3_600_000     # the longest range one digest covers
DIGEST_HOUR_PAGES = 20                  # memory pages (of 500 rows) read for one hour of a digest; past it the hour is "partial"
SUMMARY_SYSTEM = ("Rewrite the activity notes as 3 to 5 short, friendly sentences for a person checking on a camera. Use only the "
                  "facts in the notes: no new events, people, times or numbers. Keep every time and count exactly as written.")
SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"],
                  "additionalProperties": False}


def digest_fetch(history, lo_ms: int, hi_ms: int):
    """`fetch(lo, hi) -> (alerts, rows, complete)` for digest.digest over [lo_ms, hi_ms): each hour reads its own time-bounded slice
    of the stores (a long range never cuts its later hours), at most DIGEST_HOUR_PAGES memory pages; `complete` is False when the
    hour had more rows than that (the digest does not cache such an hour). Whole local hours are read (the first and last may reach
    past [lo_ms, hi_ms), as the cached rollups do). With the memory off: alerts only."""

    def fetch(lo: int, hi: int):
        al = history.alerts_between(lo, hi) if hasattr(history, "alerts_between") else []
        rows: list[dict] = []
        complete = True
        mem = getattr(history, "memory", None)
        if mem is not None:
            cursor = None
            for _ in range(DIGEST_HOUR_PAGES):
                page = mem.query(mode="overlap", lo=lo, hi=hi, limit=500, cursor=cursor)
                rows += page["rows"]
                cursor = page.get("next")
                if not cursor:
                    break
            complete = not cursor
        return al, rows, complete
    return fetch


def digest_summary(ask, bullets: list[dict]) -> str | None:
    """One text-only call that rewrites the bullets (and only them) as a few sentences; None on any failure or an empty answer."""
    if ask is None or not bullets:
        return None
    notes = "\n".join(f"- {b['text']}" for b in bullets if b.get("text"))
    try:
        out = json.loads(ask(SUMMARY_SYSTEM, f"Notes:\n{notes}", SUMMARY_SCHEMA, "digest_summary"))
        text = str(out.get("summary") or "").strip()
    except Exception:  # noqa: BLE001 - any model or parse failure: the plain bullets are shown
        return None
    return text[:1200] or None


def add_digest_routes(app: FastAPI, history, ask=None) -> None:
    """GET /api/memory/digest: the activity digest (digest.py) of [from_ms, to_ms) from the alerts and, when the memory is on, the
    memory rows. `tz_offset_min` is JavaScript's getTimezoneOffset() (minutes west of UTC). `summary=1` adds `summary`, the bullets
    rewritten by one text-only call of `ask` (the backend's `ask(system, prompt, schema, step)`), or None when that fails.
    The cache of closed hours is `app.state.digest_cache`; the memory forget route clears it."""
    from secondlook.watch import digest as D
    cache = D.DigestCache()
    app.state.digest_cache = cache
    if isinstance(getattr(history, "on_purge", None), list):      # a retention pass removed rows the closed hours were built from
        history.on_purge.append(lambda *_a: cache.clear())

    @app.get("/api/memory/digest")
    @blocking
    def memory_digest(from_ms: int | None = None, to_ms: int | None = None, tz_offset_min: int = 0, summary: int = 0) -> Response:
        now = int(time.time() * 1000)
        hi = now if to_ms is None else int(to_ms)
        lo = hi - DIGEST_DEFAULT_MS if from_ms is None else int(from_ms)
        if lo >= hi:
            raise HTTPException(400, "from_ms must be before to_ms")
        if not -14 * 60 <= tz_offset_min <= 14 * 60:
            raise HTTPException(400, "tz_offset_min out of range")
        capped = hi - lo > DIGEST_MAX_MS
        if capped:
            lo = hi - DIGEST_MAX_MS
        out = D.digest(lo, hi, now, digest_fetch(history, lo, hi), tz_offset_min, cache)
        out["capped"] = capped
        out["memory"] = getattr(history, "memory", None) is not None
        out["summary"] = digest_summary(ask, out["bullets"]) if summary else None
        return json_response(out)


def person_crop(tracks, buf, t, box, height: int = 192, size: tuple | None = None) -> bytes | None:
    """JPEG of `box` (tracker pixels of a `size` = (w, h) frame) padded by 15%, `height` px high, cut from the newest FULL-resolution
    camera frame (the tracker works on a smaller copy); the tracker's own frame at time `t` when there is no camera frame."""
    import cv2
    import numpy as np
    frame = None
    j = buf.latest() if buf is not None else None
    if j is not None:
        frame = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        recent = getattr(tracks, "recent_frames", None)
        if callable(recent) and t is not None:
            frame = next((f for ft, f in reversed(recent()) if ft == t), None)
            size = None
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    if size and size[0] and size[1]:
        sx, sy = w / float(size[0]), h / float(size[1])
        x0, y0, x1, y1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
    px, py = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    x0, y0, x1, y1 = max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px)), min(h, int(y1 + py))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = frame[y0:y1, x0:x1]
    s = height / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return enc.tobytes() if ok else None


class Remove(BaseModel):
    label: str


class Select(BaseModel):
    """T77: a click (x, y), a dragged box (box = [x0, y0, x1, y1]) or a track id, in SOURCE-frame pixels. When the page
    shows the frame scaled it may send display coordinates with disp_w/disp_h (the shown size): they are mapped here."""
    x: float | None = None
    y: float | None = None
    box: list[float] | None = None
    id: int | None = None
    t: float | None = None
    label: str | None = None
    disp_w: float | None = None
    disp_h: float | None = None


def to_source(body: Select, w: float | None, h: float | None) -> Select:
    """Undo the display scaling: source = display * (frame size / displayed size)."""
    if not body.disp_w or not body.disp_h:
        return body
    if not w or not h:
        raise HTTPException(400, "no tracked frame yet; cannot map display coordinates")
    fx, fy = w / body.disp_w, h / body.disp_h
    upd: dict = {}
    if body.x is not None and body.y is not None:
        upd.update(x=body.x * fx, y=body.y * fy)
    if body.box is not None:
        upd["box"] = [body.box[0] * fx, body.box[1] * fy, body.box[2] * fx, body.box[3] * fy]
    return body.model_copy(update=upd)


def json_response(data) -> Response:
    """T223: the body encoded here. A sync route runs in a worker thread, but FastAPI encodes the returned dict (`jsonable_encoder`, then
    `json.dumps`) on the event loop: for a session with thousands of stats rows or a page of memory rows that is tens of ms in which no
    socket is served. Returned as a Response, the encoding happens in the worker thread."""
    return Response(json.dumps(jsonable_encoder(data)).encode(), media_type="application/json")


def add_history_routes(app: FastAPI, history, acked=None, emit=None) -> None:
    """T159: `/api/history/*` from a `history.HistoryStore`; the shapes are those of scripts/dash_mock_server.py.
    `acked`: optional set of acknowledged alert ids (the live server's): each alert of the answers gets `acked`, so a reloaded page
    shows them acknowledged. `emit`: optional event sink (the hub); a rating is published on it as an `alert_feedback` event, so
    every open dashboard shows it."""
    clips: collections.OrderedDict[str, bytes] = collections.OrderedDict()
    clips_lock = threading.Lock()

    def clear_clips(*_a) -> None:
        """The animated clips built so far are dropped (a retention pass or a forget removed their frames)."""
        with clips_lock:
            clips.clear()
    app.state.clear_clips = clear_clips
    if isinstance(getattr(history, "on_purge", None), list):
        history.on_purge.append(clear_clips)

    def mark(a: dict) -> dict:
        if acked is not None and isinstance(a, dict) and "id" in a:
            a["acked"] = a["id"] in acked
        return a

    @app.get("/api/history/sessions")
    @blocking
    def sessions() -> Response:
        return json_response(history.sessions())

    @app.get("/api/history/sessions/{sid}")
    @blocking
    def session(sid: str) -> Response:
        d = history.session(sid)
        if d is None:
            raise HTTPException(404, "no such session")
        for a in d.get("alerts") or []:
            mark(a)
        return json_response(d)

    @app.get("/api/history/alerts/{aid}")
    @blocking
    def alert(aid: str) -> Response:
        d = history.alert(aid)
        if d is None:
            raise HTTPException(404, "no such alert")
        return json_response(mark(d))

    def clip(aid: str, name: str) -> Response:
        if hasattr(history, "clip_bytes"):
            data = history.clip_bytes(aid, name)
            if data is None:
                raise HTTPException(404, "no such image")
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
        p = history.clip_file(aid, name)
        if p is None:
            raise HTTPException(404, "no such image")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/history/alerts/{aid}/thumb.jpg")
    @blocking
    def thumb(aid: str) -> Response:
        return clip(aid, "thumb.jpg")

    def viewed(aid: str, by: str | None, kind: str) -> None:
        """UI section 10 (privacy): the clip-view log (`HistoryStore.log_clip_view`); a store without it records nothing."""
        if hasattr(history, "log_clip_view"):
            try:
                history.log_clip_view(aid, by, kind)
            except Exception:      # the log must never stop the picture
                logging.getLogger(__name__).exception("history: clip view not logged")

    @app.get("/api/history/alerts/{aid}/frame/{k}.jpg")
    @blocking
    def frame_k(aid: str, k: int, by: str | None = Query(None, max_length=32)) -> Response:
        out = clip(aid, f"{k}.jpg")
        viewed(aid, by, "frame")
        return out

    @app.get("/api/history/clip_views")
    @blocking
    def clip_views(limit: int = Query(100, ge=1, le=500)) -> Response:
        """The clip-view log, newest first (`HistoryStore.clip_views`)."""
        rows = history.clip_views(limit) if hasattr(history, "clip_views") else []
        return json_response({"views": rows})

    @app.get("/api/history/alerts/{aid}/clip.webp")
    @blocking
    def clip_webp(aid: str, by: str | None = Query(None, max_length=32)) -> Response:
        """The alert's stored frames (decrypted) as one looping animated WebP, built once and kept in a small LRU. Each opening is
        recorded in the clip-view log (`by`: the viewer's name, optional)."""
        with clips_lock:
            data = clips.get(aid)
            if data is not None:
                clips.move_to_end(aid)
        if data is None:
            if not hasattr(history, "clip_bytes"):
                raise HTTPException(404, "no clip")
            frames = []
            for k in range(32):      # the store keeps 8; a gap ends the clip
                j = history.clip_bytes(aid, f"{k}.jpg")
                if j is None:
                    break
                frames.append(j)
            if not frames:
                raise HTTPException(404, "no clip")
            try:
                data = animated_webp(frames)
            except Exception as e:      # a frame that does not decode: no clip, the page shows the stills
                raise HTTPException(404, "clip not readable") from e
            with clips_lock:
                clips[aid] = data
                while len(clips) > CLIP_CACHE:
                    clips.popitem(last=False)
        viewed(aid, by, "clip")
        # no-cache: every opening reaches the service (and the clip-view log); the clip itself is kept in the LRU above
        return Response(data, media_type="image/webp", headers={"Cache-Control": "private, no-cache"})

    @app.post("/api/alerts/{aid}/feedback")
    @blocking
    def alert_feedback(aid: str, body: Feedback) -> Response:
        """A rating of an alert: stored in the history (one per alert, a new one replaces it) and published as `alert_feedback`."""
        if not hasattr(history, "rate"):
            raise HTTPException(404, "ratings are not stored here")
        try:
            got = history.rate(aid, body.verdict, body.note)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
        if got is None:
            raise HTTPException(404, "no such alert")
        if emit is not None:
            try:
                emit({"type": "alert_feedback", "id": aid, "verdict": got["verdict"], "rule_id": got.get("rule_id"),
                      "label": got.get("label"), "note": got.get("note")})
            except Exception:  # noqa: BLE001, S110 - the rating is stored; a page that misses the event sees it on reload
                pass
        return json_response(got)

    @app.get("/api/history/retention")
    async def retention() -> dict:
        """T243 (C-25): how long clips and check rows are kept (configs/history.yaml), for the History tab to show."""
        return {"keep_days": getattr(history, "keep_days", None)}

    @app.post("/api/history/retention")
    @blocking
    def set_retention(body: Retention) -> Response:
        """The retention (days) from the Settings page: stored under the history root (it holds across restarts); a lower value runs
        the retention pass now, in the background."""
        if not hasattr(history, "set_keep_days"):
            raise HTTPException(404, "retention is not set here")
        try:
            return json_response(history.set_keep_days(body.keep_days))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/history/summary")
    @blocking
    def summary(days: int = 7) -> Response:
        return json_response(history.summary(max(1, min(days, 90))))

    @app.get("/api/history/search")
    @blocking
    def history_search(q: str | None = None, person: str | None = None, rule: str | None = None,
                       from_: str | None = Query(None, alias="from"), to: str | None = None,
                       tz: str | None = None, tz_offset_min: int | None = None, limit: int = 50) -> Response:
        from secondlook.watch import memory as M
        now = M.now_ms()
        off = M.zone_offset(tz, tz_offset_min)(now)
        lo = hi = None
        try:
            if from_:
                cal = M.parse_calendar_time(from_, now, off)
                lo = cal[0] if cal else M.parse_time(from_, now)
                if cal and not to:
                    hi = cal[1]
            if to:
                cal = M.parse_calendar_time(to, now, off)
                hi = cal[1] if cal else M.parse_time(to, now)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        alerts = history.search(q=q, person=person, rule=rule, from_ms=lo, to_ms=hi, limit=limit)
        for a in alerts:
            mark(a)
        return json_response({"alerts": alerts, "total": len(alerts)})


def add_timeline_route(app: FastAPI, timeline) -> None:
    """Item 10: GET /api/history/timeline?from_ms&to_ms (default: the last 24 h, at most 8 days): one lane per rule of the alerts in the
    range (`timeline(lo_ms, hi_ms)` -> {"from_ms", "to_ms", "lanes"}, history.timeline_lanes)."""

    @app.get("/api/history/timeline")
    @blocking
    def history_timeline(from_ms: int | None = None, to_ms: int | None = None) -> Response:
        hi = int(time.time() * 1000) if to_ms is None else int(to_ms)
        lo = hi - 86_400_000 if from_ms is None else int(from_ms)
        if lo >= hi or hi - lo > 8 * 86_400_000:
            raise HTTPException(400, "from_ms must be before to_ms, at most 8 days apart")
        return json_response(timeline(lo, hi))


def add_person_memory_routes(app: FastAPI, memory, asker=None) -> None:
    """T199: `/api/memory/query`, `/people`, `/stats` from a `memory.MemoryStore`, `/api/memory/ask` from an `memory.Asker` (when given)."""
    from secondlook.watch import memory as M

    @app.get("/api/memory/query")
    @blocking
    def query(person: str | None = None, from_: str | None = Query(None, alias="from"), to: str | None = None, at: str | None = None,
              verb: str | None = None, object: str | None = None, session: str | None = None, source: str | None = None,
              mode: str = "overlap", asof: str | None = None, limit: int = 100, cursor: str | None = None) -> Response:
        try:
            return json_response(memory.query(mode=mode, person=person or None, lo=M.parse_time(from_), hi=M.parse_time(to), at=M.parse_time(at),
                                              verb=verb or None, obj=object or None, session=session or None, source=source or None,
                                              asof=M.parse_time(asof), limit=limit, cursor=cursor))
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/memory/people")
    @blocking
    def people() -> Response:
        return json_response({"people": memory.people()})

    @app.get("/api/memory/stats")
    @blocking
    def stats() -> Response:
        return json_response(memory.stats())

    if asker is not None:
        @app.post("/api/memory/ask")
        @blocking
        def ask(body: Ask) -> Response:
            try:
                return json_response(asker.ask(body.text, body.tz_offset_min, body.session))
            except M.AskError as e:
                raise HTTPException(400, str(e)) from e
            except Exception as e:      # the model or the store failed: the page shows it, the server goes on
                raise HTTPException(503, f"{type(e).__name__}: {e}") from e


DEBUG_DOCS_ENV = "LV_DEBUG_DOCS"


def create_app(loop, hub, buffer, history=None, state_extra=None, asker=None, acked=None, cameras=None) -> FastAPI:
    """`state_extra`: optional function -> dict merged into /api/state (T173: the live server adds `camera`).
    `acked`: the acknowledged alert ids, marked on the history answers (see `add_history_routes`).
    T199: `asker` (memory.Asker) adds POST /api/memory/ask; the memory routes exist when `history.memory` does.
    `cameras` (docs/MULTICAM_DESIGN.md step 7): `cameras(cam) -> (loop, buffer)` of the camera slot named by a request's `?cam=` (its
    raw value, None when absent), or None for an unknown slot (answered 404). The camera routes (state, frame, focus, rules, memory
    answer, instruct, recipes) act on that camera's loop (`loop_of(request)`, also on app.state). Without it every request is `loop`'s."""
    debug_docs = os.environ.get(DEBUG_DOCS_ENV) == "1"
    app = FastAPI(
        title="secondlook watch",
        docs_url="/docs" if debug_docs else None,
        redoc_url="/redoc" if debug_docs else None,
        openapi_url="/openapi.json" if debug_docs else None,
    )
    if history is not None:
        add_history_routes(app, history, acked, emit=hub if callable(hub) else None)
        if hasattr(history, "timeline"):
            add_timeline_route(app, history.timeline)
        add_digest_routes(app, history, getattr(getattr(loop, "be", None), "ask", None))
        if getattr(history, "memory", None) is not None:
            add_person_memory_routes(app, history.memory, asker)

    def camera_of(request: Request) -> tuple:
        """Step 7: (loop, buffer) of the request's `?cam=<slot>` (default: the first camera)."""
        if cameras is None:
            return loop, buffer
        got = cameras(request.query_params.get("cam"))
        if got is None:
            raise HTTPException(404, "no such camera slot")
        return got

    def loop_of(request: Request):
        return camera_of(request)[0]
    app.state.loop_of = loop_of

    @app.get("/", include_in_schema=False)
    @blocking
    def index() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/api/state")
    @blocking
    def state(request: Request) -> dict:
        lp = loop_of(request)
        return {**lp.state(), **({} if state_extra is None or lp is not loop else state_extra()), "events": hub.recent()[-60:]}

    @app.get("/api/frame.jpg")
    @blocking
    def frame(request: Request) -> Response:
        buf = camera_of(request)[1]
        j = buf.latest()
        if j is None:
            raise HTTPException(404, "no frame yet")
        t = buf.last_time()
        hdr = {"Cache-Control": "no-store", **({} if t is None else {"X-Frame-T": f"{t:.3f}"})}
        return Response(j, media_type="image/jpeg", headers=hdr)

    @app.post("/api/focus/select")
    @blocking
    def select(body: Select, request: Request) -> dict:
        from secondlook.watch.focus import FocusError
        lp = loop_of(request)
        people = getattr(lp, "focus", None)
        if people is None:
            raise HTTPException(400, "person focus is off (run with --track)")
        fr = lp.tracks.latest() if lp.tracks is not None else {}
        b = to_source(body, fr.get("w"), fr.get("h"))
        try:
            if b.id is not None:
                label = people.select_id(b.id, b.label)
            elif b.box is not None and len(b.box) == 4:
                label = people.select_box(b.t, *b.box, label=b.label)
            elif b.x is not None and b.y is not None:
                label = people.select_click(b.t, b.x, b.y, b.label)
            else:
                raise HTTPException(400, "give x and y, a box, or an id")
        except FocusError as e:
            raise HTTPException(400, str(e)) from e
        if callable(getattr(lp, "follow", None)):
            lp.follow(label, how="tap")      # a follow rule: kept across a tracker id switch until Stop following
        return {"person": label, "track_id": people.track_id(label)}

    @app.get("/api/focus/crop.jpg")
    @blocking
    def focus_crop(request: Request, label: str | None = Query(None, max_length=8), track: int | None = Query(None, ge=0)) -> Response:
        """A small picture of a person now: the followed person `label` (the follow rule's "who"), or tracker id `track` (a candidate
        of a "which one?" question): their tracker box, padded, on the frame the tracker computed it on (else the newest camera
        frame). 404 when the person is not in view."""
        lp, buf = camera_of(request)
        people, tracks = getattr(lp, "focus", None), getattr(lp, "tracks", None)
        if people is None or tracks is None:
            raise HTTPException(404, "person focus is off")
        tid = track if track is not None else people.active().get(label) if label else None
        res = tracks.latest() or {}
        box = next((p["box"] for p in res.get("persons") or () if tid is not None and p["id"] == tid), None)
        if box is None:
            raise HTTPException(404, f"{label} is not in view")
        jpeg = person_crop(tracks, buf, res.get("t"), box, size=(res.get("w"), res.get("h")))
        if jpeg is None:
            raise HTTPException(404, "no frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/focus/remove")
    @blocking
    def remove(body: Remove, request: Request) -> dict:
        """T93: P<n> leaves the session; its rules are dropped."""
        from secondlook.watch.focus import FocusError
        lp = loop_of(request)
        people = getattr(lp, "focus", None)
        if people is None:
            raise HTTPException(400, "person focus is off (run with --track)")
        was_followed = body.label in (getattr(lp, "following", None) or {})
        if callable(getattr(lp, "unfollow", None)):      # the follow rule ends first: also for someone out of view (not selected now)
            lp.unfollow(body.label)
        if body.label.startswith("look:"):      # a waiting follow: nobody selected yet
            return {"removed": body.label}
        try:
            people.remove(body.label)
        except FocusError as e:
            if not was_followed:
                raise HTTPException(400, str(e)) from e
        lp.drop_scope(body.label)
        if history is not None and lp is loop:      # step 7: another camera's rules are in its own history session (its loop's events)
            history.sync_rules(lp.state()["watch"])
        return {"removed": body.label}

    @app.post("/api/rules/remove")
    @blocking
    def rules_remove(body: Remove, request: Request) -> dict:
        """T159: remove one rule by its label, directly (no planner call)."""
        if not loop_of(request).remove_rule(body.label):
            raise HTTPException(404, f"no rule {body.label!r}")
        return {"removed": body.label}

    @app.post("/api/rules/tier")
    @blocking
    def rules_tier(body: TierBody, request: Request) -> dict:
        """The sensitivity tier of one rule (high_recall, balanced, high_precision), from the rules table's menu."""
        from secondlook.watch import sensitivity as SENS
        lp = loop_of(request)
        if body.tier not in SENS.TIER_NAMES:
            raise HTTPException(400, f"tier must be one of {', '.join(SENS.TIER_NAMES)}")
        if not hasattr(lp, "set_tier"):
            raise HTTPException(404, "tiers are not supported here")
        if not lp.set_tier(body.label, body.tier):
            raise HTTPException(404, f"no rule {body.label!r}")
        return {"label": body.label, "tier": body.tier}

    @app.post("/api/rules/level")
    @blocking
    def rules_level(body: LevelBody, request: Request) -> dict:
        """The alert level of one rule: "urgent" (repeats and escalates until acknowledged) or "notice" (pushed once)."""
        from secondlook.watch import sensitivity as SENS
        lp = loop_of(request)      # step 7: the camera of ?cam=
        if body.level not in SENS.LEVELS:
            raise HTTPException(400, f"level must be one of {', '.join(SENS.LEVELS)}")
        if not hasattr(lp, "set_level"):
            raise HTTPException(404, "levels are not supported here")
        if not lp.set_level(body.label, body.level):
            raise HTTPException(404, f"no rule {body.label!r}")
        return {"label": body.label, "level": body.level}

    @app.post("/api/rules/pause")
    @blocking
    def rules_pause(body: PauseBody, request: Request) -> dict:
        """Snooze one rule for `minutes` (0 resumes it) or until local midnight (`until: "tomorrow"`): it is not watched meanwhile
        (as outside its hours) and alerts nothing. -> {label, paused_until} (null when resumed)."""
        lp = loop_of(request)      # step 7: the camera of ?cam=
        if (body.minutes is None) == (body.until is None):
            raise HTTPException(400, 'give minutes (0 resumes) or until: "tomorrow"')
        if not hasattr(lp, "set_pause"):
            raise HTTPException(404, "snooze is not supported here")
        tz = body.tz_offset_min if body.tz_offset_min is not None else (getattr(lp, "tz_offset_min", None) or 0)
        until = pause_until(time.time(), body.minutes, body.until, tz)
        if not lp.set_pause(body.label, until):
            raise HTTPException(404, f"no rule {body.label!r}")
        return {"label": body.label, "paused_until": until or None}

    @app.post("/api/memory/answer")
    @blocking
    def memory_answer(body: Answer, request: Request) -> dict:
        """T92: the click on "P1 back? [Yes] [No]". Nothing is rebound without it."""
        mem = getattr(loop_of(request), "memory", None)
        if mem is None:
            raise HTTPException(400, "person memory is off (run with --track and --memory on)")
        done = mem.answer(body.yes)
        if done is None:
            raise HTTPException(409, "no suggestion is open")
        return {"person": done["person"], "track_id": done["track_id"], "answer": "yes" if body.yes else "no"}

    @app.post("/api/instruct")
    @blocking
    def instruct(body: Instruct, request: Request) -> dict:
        if not body.text.strip():
            raise HTTPException(400, "empty instruction")
        if len(body.text.strip()) > MAX_INSTRUCTION_CHARS:      # T243 (C-29)
            raise HTTPException(400, f"Instruction too long ({MAX_INSTRUCTION_CHARS} characters)")
        lp = loop_of(request)      # step 7: the camera of ?cam=
        if body.tz_offset_min is not None:      # the zone of the page that sent it; spoken instructions keep the newest one
            lp.tz_offset_min = body.tz_offset_min
        from secondlook.watch.auto_select import ABOUT
        tok = ABOUT.set(body.about)
        try:
            kind = lp.submit(body.text)      # the live server: "instruction", "question" or "busy"; the prototype loop: None
        finally:
            ABOUT.reset(tok)
        if kind == "busy":
            raise HTTPException(429, "Still applying your earlier instructions.")
        out = {"queued": body.text.strip()}
        if kind in ("instruction", "question"):      # T243 (C-33): the live server says which (the prototype's answer is unchanged)
            out["kind"] = kind
        return out

    preview_limit = app.state.preview_limit = PreviewLimit()

    @app.post("/api/instruct/preview")
    @blocking
    def instruct_preview(body: Instruct, request: Request) -> dict:
        """UI redesign section 8: what an instruction would do, without applying it (the same reading as /api/instruct: loop.preview)
        -> {mode, rules: [{label, question, scope, tier, level, conditions, zone}], notes, time_notes}. A rule that cannot be read
        or does not fit is 400 with the readable reason. Rate-limited (it may call the planner model)."""
        from secondlook.watch.engines import EngineUnavailable
        from secondlook.watch.plan import PlanError
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "empty instruction")
        if len(text) > MAX_INSTRUCTION_CHARS:
            raise HTTPException(400, f"Instruction too long ({MAX_INSTRUCTION_CHARS} characters)")
        preview = getattr(loop_of(request), "preview", None)      # step 7: the camera of ?cam=
        if preview is None:
            raise HTTPException(404, "preview is not supported here")
        if not preview_limit.enter():
            raise HTTPException(429, "Too many previews. Wait a moment.")
        from secondlook.watch.auto_select import ABOUT
        tok = ABOUT.set(body.about)
        try:
            return preview(text, body.tz_offset_min)
        except PlanError as e:
            raise HTTPException(400, str(e)) from e
        except EngineUnavailable as e:
            raise HTTPException(409, f"{e} Try again in a moment.") from e
        except HTTPException:
            raise
        except Exception as e:      # a planner failure is answered, the server goes on
            raise HTTPException(500, f"The rule could not be read ({type(e).__name__}). Try again.") from e
        finally:
            ABOUT.reset(tok)
            preview_limit.leave()

    # ---- recipe packs (watch/recipes.py): each chosen rule goes through loop.submit as a typed instruction would, in order. The
    # rules the planner queue has no room for ("busy") wait in `backlog` and are offered again by one thread, still in order.
    # Step 7: each waiting rule is (the camera's loop, text).
    backlog: collections.deque[tuple] = collections.deque()
    backlog_lock = threading.Lock()
    drainer: dict = {"thread": None}

    def drain() -> None:
        while True:
            with backlog_lock:
                if not backlog:
                    drainer["thread"] = None
                    return
                lp, text = backlog[0]
            if lp.submit(text) == "busy":
                time.sleep(RECIPE_RETRY_S)
                continue
            with backlog_lock:
                backlog.popleft()

    def wait_for_room(texts: list[str], lp=loop) -> None:      # needs backlog_lock
        backlog.extend((lp, t) for t in texts)
        if drainer["thread"] is None:
            drainer["thread"] = threading.Thread(target=drain, name="recipe-backlog", daemon=True)
            drainer["thread"].start()

    app.state.recipe_backlog = backlog

    @app.get("/api/recipes")
    async def recipes_list() -> dict:
        from secondlook.watch import recipes as R
        return {"recipes": R.catalog()}

    @app.post("/api/recipes/apply")
    @blocking
    def recipes_apply(body: RecipeApply, request: Request) -> dict:
        from secondlook.watch import recipes as R
        lp = loop_of(request)
        rec = R.recipe(body.id)
        if rec is None:
            raise HTTPException(404, f"no recipe {body.id!r}")
        idx = list(range(len(rec.rules))) if body.rules is None else body.rules
        if not idx or any(not 0 <= i < len(rec.rules) for i in idx) or len(set(idx)) != len(idx):
            raise HTTPException(400, f"rules must be distinct indexes 0..{len(rec.rules) - 1}")
        texts = [rec.rules[i].instruction for i in idx]
        if body.tz_offset_min is not None:
            lp.tz_offset_min = body.tz_offset_min
        with backlog_lock:
            if backlog:      # earlier recipe rules still wait: these go after them
                if len(backlog) + len(texts) > RECIPE_BACKLOG_MAX:
                    raise HTTPException(429, "Still applying your earlier instructions.")
                wait_for_room(texts, lp)
                return {"queued": len(texts)}
        for k, text in enumerate(texts):
            if lp.submit(text) == "busy":
                if k == 0:
                    raise HTTPException(429, "Still applying your earlier instructions.")
                with backlog_lock:
                    wait_for_room(texts[k:], lp)
                break
        return {"queued": len(texts)}

    return app


def serve_in_thread(app: FastAPI, port: int, host: str = "127.0.0.1") -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    th = threading.Thread(target=server.run, name="web", daemon=True)
    th.start()
    server.thread = th          # T77: the caller can stop and join it before the interpreter exits
    return server


def stop_server(server, timeout: float = 5.0) -> None:
    server.should_exit = True
    th = getattr(server, "thread", None)
    if th is not None and th.is_alive():
        th.join(timeout)
