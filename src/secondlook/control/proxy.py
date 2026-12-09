"""UI redesign section 12: the live proxy. The control origin forwards the live service's API (`/live/api/*`) and WebSockets
(`/live/ws/*`) while a session runs, adding the live access key on the server side, so the browser only ever holds the control session
cookie. docs/LIVE_CLOUD_DESIGN.md "Live proxy" has the rules; in short:

- the target is fixed: the live URL of the control state (`Manager.live_state()`), https only; the request supplies only an allowlisted
  path under `/api/` (validated segment by segment) and a re-encoded query string, so no request can name another host (no SSRF);
- request headers are an allowlist (content type, accept, the asker's time zone) plus `X-LV-Key`; the browser's cookies, Authorization,
  Origin and forwarding headers never go upstream; response headers are an allowlist as well (never Set-Cookie or Location);
- redirects are never followed; no cookie jar (upstream cookies are dropped); no proxy settings or .netrc from the environment;
- bodies are capped; responses are streamed through with their content type and status (a live 401 becomes 502: the browser's
  control session is fine, the live service refused the server-side key);
- not running (or not reached): 503 {"state": <control state>}; a WebSocket closes with CLOSE_NOT_RUNNING and the state as reason;
- per session: a request rate bucket and a cap on open sockets; the video socket relays every frame (the live service's own
  acknowledged flow control bounds them) and only past a safety cap drops the oldest, acknowledging it upstream itself.

Errors are logged with the exception type only (a message could carry a URL or a header)."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import http.cookiejar
import re
import time
import urllib.parse
from collections.abc import Awaitable, Callable

from fastapi import WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

NO_STORE = {"Cache-Control": "no-store"}
MAX_BODY_BYTES = 128_000            # the control's other uploads (clientlog.MAX_BODY_BYTES); the live JSON bodies are far smaller
MAX_WS_MESSAGE_BYTES = 5_000_000    # one camera frame (live_server.MAX_JPEG_BYTES = 4 MB) and its header
CONNECT_TIMEOUT_S, READ_TIMEOUT_S, WRITE_TIMEOUT_S = 5.0, 60.0, 15.0      # read: an answer of the memory or the voice can take tens of s
WS_OPEN_TIMEOUT_S = 10.0
TARGET_CACHE_S = 2.0                # the control state is a Store read (a Modal Dict call): read at most every 2 s
RATE_PER_S, RATE_BURST = 20.0, 120.0      # HTTP requests per session
WS_MAX_OPEN = 8                     # open sockets per session (a page holds events + video, a camera page cam + events)
VIDEO_KEEP_FRAMES = 16              # /ws/video: a safety cap only. The live service sends at most VIDEO_INFLIGHT (8) frames not yet
                                    # acknowledged by the page (its own flow control), so the relay normally keeps every frame; a frame
                                    # dropped beyond this cap is acknowledged upstream ({"type":"vack"}) so the live count stays true
VIDEO_KEEP_TEXT = 64                # and its text messages (track boxes) beyond this
CLOSE_NOT_RUNNING = 4502            # the live service is not running or not reached (reason: the control state)
CLOSE_TOO_MANY = 4429               # the session has WS_MAX_OPEN sockets open already
CLOSE_SIGNED_OUT = 4401             # the control session ended while the socket was open (sign-out, "sign out all devices", expiry)
SESSION_RECHECK_S = 30.0            # an open socket re-checks its control session this often
WS_KINDS = ("events", "video", "cam")

# The live routes the UI uses, from live_server.py: names allowed exactly, and trees (the name and everything below it). Anything
# else, e.g. stopping, revoke_all, pair, clientlog (control-to-live or page-only routes) and /ack/* (its own signed token), is 404.
EXACT = frozenset({"state", "frame.jpg", "calibration", "stop", "tts", "tts_stream"})
TREES = frozenset({"instruct", "rules", "focus", "alerts", "history", "memory", "faces", "notify", "health", "zones", "routines",
                   "recipes", "cameras"})
_SEGMENT = re.compile(r"[A-Za-z0-9_.\-]{1,128}")
FORWARD_REQUEST_HEADERS = ("content-type", "accept", "x-lv-tz")
FORWARD_RESPONSE_HEADERS = ("content-type", "content-encoding", "content-disposition", "cache-control", "retry-after", "etag",
                            "last-modified", "x-frame-t", "x-sample-rate", "x-stats")


def allowed_path(path: str) -> str | None:
    """The upstream path `/api/<path>` (each segment URL-quoted) when `path` is allowlisted, else None. Segments are letters, digits,
    `_ . -` only, never `.` or `..`; no empty segment (no `//`, no leading or trailing `/`)."""
    segs = path.split("/")
    if not segs or len(segs) > 8 or any(not _SEGMENT.fullmatch(s) or set(s) == {"."} for s in segs):
        return None
    if not ((len(segs) == 1 and segs[0] in EXACT) or segs[0] in TREES):
        return None
    return "/api/" + "/".join(urllib.parse.quote(s, safe="") for s in segs)


_CAM = re.compile(r"\d{1,2}")


def ws_query(params) -> str:
    """The query a relayed socket keeps: only `cam` (a camera slot, 1-2 digits; /live/ws/video?cam=1), else nothing."""
    cam = params.get("cam") if params is not None else None
    return f"?cam={cam}" if isinstance(cam, str) and _CAM.fullmatch(cam) else ""


def close_code_for_browser(code: int | None) -> int:
    """A live close code the browser may be sent: 1000, 1001 and 3000-4999 pass; 4401 (the live service refused the server-side
    key) becomes 1011, so a page does not take it for its own sign-out; anything else (1005, 1006, ...) becomes 1011."""
    if code in (1000, 1001) or (code is not None and 3000 <= code <= 4999 and code != 4401):
        return code
    return 1011


def close_code_for_live(code: int | None) -> int:
    return code if code is not None and (code in (1000, 1001) or 3000 <= code <= 4999) else 1000


class _Bucket:
    def __init__(self, now: float) -> None:
        self.tokens, self.t = RATE_BURST, now


class SessionLimits:
    """Per session (hashed id): a token bucket for HTTP requests and a count of open sockets. In memory (one control container)."""

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.buckets: dict[str, _Bucket] = {}
        self.open: collections.Counter[str] = collections.Counter()

    def take(self, who: str) -> float:
        """0 when the request may go, else the seconds to wait."""
        now = self.clock()
        if len(self.buckets) > 10_000:      # forget idle sessions (a full bucket is the same as none)
            self.buckets = {k: b for k, b in self.buckets.items() if now - b.t < RATE_BURST / RATE_PER_S}
        b = self.buckets.setdefault(who, _Bucket(now))
        b.tokens = min(RATE_BURST, b.tokens + (now - b.t) * RATE_PER_S)
        b.t = now
        if b.tokens < 1.0:
            return (1.0 - b.tokens) / RATE_PER_S
        b.tokens -= 1.0
        return 0.0

    def ws_enter(self, who: str) -> bool:
        if self.open[who] >= WS_MAX_OPEN:
            return False
        self.open[who] += 1
        return True

    def ws_leave(self, who: str) -> None:
        self.open[who] -= 1
        if self.open[who] <= 0:
            del self.open[who]


class _NoCookies(http.cookiejar.DefaultCookiePolicy):
    def set_ok(self, cookie, request) -> bool:
        return False

    def return_ok(self, cookie, request) -> bool:
        return False


class LiveProxy:
    """`target()` -> (control state, live base URL or None): the URL only while the live service runs. `require_https`: off in the
    tests only (a local fake live service)."""

    def __init__(self, live_key: str, target: Callable[[], tuple[str, str | None]], log_sink=print, clock=time.monotonic,
                 require_https: bool = True, connect_ws: Callable[..., Awaitable] | None = None) -> None:
        if not live_key:
            raise ValueError("an access key is required")
        self._key, self._target, self.log_sink, self.clock, self.require_https = live_key, target, log_sink, clock, require_https
        self._connect_ws = connect_ws
        self.limits = SessionLimits(clock)
        self._cached: tuple[float, tuple[str, str | None]] | None = None
        self._client = None
        self._client_loop = None

    # ---------------------------------------------------------------- target and client
    async def target(self) -> tuple[str, str | None]:
        now = self.clock()
        if self._cached is None or now - self._cached[0] > TARGET_CACHE_S:
            state, url = await asyncio.to_thread(self._target)
            ok = isinstance(url, str) and url.startswith("https://" if self.require_https else ("https://", "http://"))
            self._cached = (now, (str(state), url.rstrip("/") if ok else None))
        return self._cached[1]

    def forget_target(self) -> None:
        self._cached = None

    def client(self):
        import httpx
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S, write=WRITE_TIMEOUT_S, pool=CONNECT_TIMEOUT_S),
                follow_redirects=False, trust_env=False, cookies=http.cookiejar.CookieJar(policy=_NoCookies()),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=16))
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None

    def _log(self, what: str, e: BaseException | None = None) -> None:
        self.log_sink(f"[proxy] {what}" + (f": {type(e).__name__}" if e is not None else ""))

    # ---------------------------------------------------------------- HTTP
    @staticmethod
    def not_running(state: str, status: int = 503, detail: str | None = None) -> JSONResponse:
        body = {"state": state} if detail is None else {"state": state, "detail": detail}
        return JSONResponse(body, status_code=status, headers=NO_STORE)

    async def _read_body(self, request) -> bytes | None:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return None
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_BODY_BYTES:
                return None
        return raw

    async def http(self, request, path: str, who: str) -> Response:
        """`who`: the hashed session id (rate limit). The session and CSRF are checked by the route before this runs."""
        import httpx
        upstream_path = allowed_path(path)
        if upstream_path is None:
            return JSONResponse({"detail": "not found"}, status_code=404, headers=NO_STORE)
        wait = self.limits.take(who)
        if wait > 0:
            return JSONResponse({"detail": "too many requests"}, status_code=429,
                                headers={**NO_STORE, "Retry-After": str(int(wait) + 1)})
        body = b""
        if request.method in ("POST", "DELETE"):
            got = await self._read_body(request)
            if got is None:
                return JSONResponse({"detail": "request too large"}, status_code=413, headers=NO_STORE)
            body = got
        state, base = await self.target()
        if base is None:
            return self.not_running(state)
        params = urllib.parse.parse_qsl(request.url.query, keep_blank_values=True)[:64]
        headers = {k: request.headers[k] for k in FORWARD_REQUEST_HEADERS if k in request.headers and len(request.headers[k]) <= 256}
        headers["X-LV-Key"] = self._key
        headers["Accept-Encoding"] = "identity"
        client = self.client()
        try:
            req = client.build_request(request.method, base + upstream_path, params=params, headers=headers,
                                       content=body if request.method != "GET" else None)
            resp = await client.send(req, stream=True, follow_redirects=False)
        except httpx.TimeoutException as e:
            self.forget_target()
            self._log("live timed out", e)
            return self.not_running(state, 504, "the live service did not answer in time")
        except httpx.HTTPError as e:
            self.forget_target()
            self._log("live not reached", e)
            return self.not_running(state, 503, "the live service was not reached")
        if resp.status_code == 401:      # the server-side key was refused: not the browser's sign-in
            await resp.aclose()
            self._log("live refused the access key")
            return JSONResponse({"detail": "the live service refused the access key"}, status_code=502, headers=NO_STORE)
        out = {k: resp.headers[k] for k in FORWARD_RESPONSE_HEADERS if k in resp.headers}
        out.setdefault("cache-control", "no-store")

        async def chunks():
            try:
                async for c in resp.aiter_raw():
                    yield c
            except httpx.HTTPError as e:      # cut mid-stream: the browser sees a short body
                self._log("live stream cut", e)
        return StreamingResponse(chunks(), status_code=resp.status_code, headers=out, background=BackgroundTask(resp.aclose))

    # ---------------------------------------------------------------- WebSocket
    async def _open_upstream(self, url: str):
        if self._connect_ws is not None:
            return await self._connect_ws(url, self._key)
        from websockets.asyncio.client import connect
        # no Origin, no compression, no proxy from the environment; the key in a header only (never in the URL)
        return await connect(url, additional_headers={"X-LV-Key": self._key}, origin=None, compression=None, proxy=None,
                             user_agent_header="lv-control", open_timeout=WS_OPEN_TIMEOUT_S, max_size=MAX_WS_MESSAGE_BYTES,
                             max_queue=16)

    async def ws(self, ws: WebSocket, kind: str, who: str, session_ok: Callable[[], Awaitable[bool]] | None = None) -> None:
        """Relay a browser socket (accepted by the caller, which checked the session and the Origin) to the live `/ws/<kind>`.
        `session_ok`: re-checked every SESSION_RECHECK_S; a session that ended closes the socket with CLOSE_SIGNED_OUT."""
        if not self.limits.ws_enter(who):
            await ws.close(code=CLOSE_TOO_MANY, reason="too many sockets")
            return
        try:
            await self._relay(ws, kind, session_ok)
        finally:
            self.limits.ws_leave(who)

    async def _relay(self, ws: WebSocket, kind: str, session_ok: Callable[[], Awaitable[bool]] | None = None) -> None:
        from websockets.exceptions import ConnectionClosed
        state, base = await self.target()
        if base is None:
            await ws.close(code=CLOSE_NOT_RUNNING, reason=state[:100])
            return
        url = ("wss://" + base[len("https://"):] if base.startswith("https://") else "ws://" + base[len("http://"):]) + "/ws/" + kind + ws_query(ws.query_params)
        try:
            up = await self._open_upstream(url)
        except Exception as e:  # noqa: BLE001 - any failure to open is the same for the page: not reached
            self.forget_target()
            self._log(f"ws {kind}: live not reached", e)
            await ws.close(code=CLOSE_NOT_RUNNING, reason=state[:100])
            return

        closed_by: dict[str, int] = {}

        async def browser_to_live() -> None:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    closed_by.setdefault("browser", m.get("code") or 1000)
                    return
                data = m.get("bytes") if m.get("bytes") is not None else m.get("text")
                if data is None:
                    continue
                try:
                    await up.send(data)
                except ConnectionClosed:
                    closed_by.setdefault("live", up.close_code if up.close_code is not None else 1006)
                    return

        async def live_messages():
            try:
                async for msg in up:
                    yield msg
            except ConnectionClosed:
                pass
            closed_by.setdefault("live", up.close_code if up.close_code is not None else 1006)

        async def send_browser(msg) -> None:
            if isinstance(msg, bytes | bytearray | memoryview):
                await ws.send_bytes(bytes(msg))
            else:
                await ws.send_text(msg)

        async def live_to_browser() -> None:
            async for msg in live_messages():
                await send_browser(msg)

        async def ack_dropped() -> None:      # the page never sees a dropped frame, so its acknowledgement comes from here
            with contextlib.suppress(Exception):
                await up.send('{"type":"vack"}')

        async def video_to_browser() -> None:      # bounded by the live flow control; past the cap the oldest frame is dropped and acked
            box = _LatestFrames(on_drop=ack_dropped)
            filler = asyncio.create_task(box.fill(live_messages()))
            try:
                await box.drain(send_browser)
            finally:
                filler.cancel()
                await asyncio.gather(filler, return_exceptions=True)

        async def watch_session() -> None:
            while True:
                await asyncio.sleep(SESSION_RECHECK_S)
                if not await session_ok():
                    closed_by.setdefault("session", CLOSE_SIGNED_OUT)
                    return

        tasks = [asyncio.create_task(browser_to_live()),
                 asyncio.create_task(video_to_browser() if kind == "video" else live_to_browser())]
        if session_ok is not None:
            tasks.append(asyncio.create_task(watch_session()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if not t.cancelled() and t.exception() is not None and not closed_by:
                    self._log(f"ws {kind} relay ended", t.exception())
        finally:
            for t in tasks:
                t.cancel()
            # the close handshakes run in a task of their own: a relay cancelled from outside (server shutdown) does not cut them
            # short, and its cancellation is not swallowed or re-raised from inside them
            finish = asyncio.ensure_future(self._finish(ws, up, tasks, closed_by))
            _BACKGROUND.add(finish)
            finish.add_done_callback(_BACKGROUND.discard)
            await asyncio.shield(finish)

    @staticmethod
    async def _finish(ws: WebSocket, up, tasks: list, closed_by: dict[str, int]) -> None:
        await asyncio.gather(*tasks, return_exceptions=True)
        if "browser" not in closed_by:
            if "session" in closed_by:
                code, reason = CLOSE_SIGNED_OUT, "signed out"
            else:
                code = close_code_for_browser(closed_by.get("live"))
                reason = (getattr(up, "close_reason", None) or "")[:100] if code != 1011 else ""
            with contextlib.suppress(Exception):      # the browser may be gone already
                await ws.close(code=code, reason=reason)
        with contextlib.suppress(Exception):
            await up.close(code=close_code_for_live(closed_by.get("browser")))


_BACKGROUND: set[asyncio.Future] = set()      # running close handshakes (a reference, so they are not collected mid-way)


class _LatestFrames:
    """The /ws/video mailbox between the live reader and the browser writer: binary frames beyond VIDEO_KEEP_FRAMES and text beyond
    VIDEO_KEEP_TEXT drop the oldest of their kind; order is kept for what stays. `on_drop` (async) runs for each dropped binary frame:
    the live service counts every frame it sent as in flight until a vack, and the page cannot acknowledge a frame it never got."""

    def __init__(self, on_drop: Callable[[], Awaitable] | None = None) -> None:
        self.items: collections.deque = collections.deque()
        self.ready = asyncio.Event()
        self.ended = False
        self.dropped = 0
        self.on_drop = on_drop

    async def fill(self, source) -> None:
        async for msg in source:
            binary = not isinstance(msg, str)
            same = [i for i, m in enumerate(self.items) if (not isinstance(m, str)) == binary]
            if len(same) >= (VIDEO_KEEP_FRAMES if binary else VIDEO_KEEP_TEXT):
                del self.items[same[0]]
                self.dropped += 1
                if binary and self.on_drop is not None:
                    await self.on_drop()
            self.items.append(msg)
            self.ready.set()
        self.ended = True
        self.ready.set()

    async def drain(self, send) -> None:
        while True:
            await self.ready.wait()
            self.ready.clear()
            while self.items:
                await send(self.items.popleft())
            if self.ended:
                return
