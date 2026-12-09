"""T225: the ASGI app of `lv-control` (API of docs/CONTROL_APP_DESIGN.md). Every route but /healthz, /, /app, /ui and login needs the
session cookie; every POST also needs `X-LV-CSRF` equal to the session's CSRF token. No response contains a stored secret. `/live/*`
forwards to the running live service (proxy.py, UI redesign section 12)."""
import asyncio
import contextlib
import html
import json
import pathlib
import re
import time
import urllib.parse
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from secondlook.control import auth, clientlog, handoff, move, proxy
from secondlook.control.config import ControlCfg
from secondlook.control.headers import SecurityHeaders, add_nonce
from secondlook.control.jobs import JobError, Manager

NO_STORE = {"Cache-Control": "no-store"}
APP_STATIC = pathlib.Path(__file__).resolve().parent / "static"      # T226: the app UI
APP_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".webmanifest": "application/manifest+json",
             ".svg": "image/svg+xml", ".png": "image/png"}
UI_STATIC = APP_STATIC / "ui"      # UI redesign section 12: the new app, at /ui/; /, /app and /app/ go there (the switch, 2 Dec 2026)
UI_TYPES = {**APP_TYPES, ".json": "application/json", ".woff2": "font/woff2", ".webp": "image/webp", ".ico": "image/x-icon"}
_HOST = re.compile(r"[A-Za-z0-9.-]{1,253}(:[0-9]{1,5})?")      # a Host header that may be named in the CSP
LVLOG_JS = pathlib.Path(__file__).resolve().parents[1] / "watch" / "static" / "lvlog.js"      # T251
SSE_MAX_WAIT_S = 25.0
APP_PAGE = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>SecondLook</title>"
            "<style>body{font:18px system-ui;background:#0e1116;color:#e6e9ef;padding:24px}</style>"
            "<h1>SecondLook control</h1><p>The app UI is installed by the next release.</p>")


class LoginBody(BaseModel):
    key: str = Field(max_length=256)


class AccountBody(BaseModel):
    token_id: str = Field(max_length=256)
    token_secret: str = Field(max_length=256)
    environment: str | None = Field(default=None, max_length=64)      # T302: the target Modal environment (empty: the default one)


class EnvironmentBody(BaseModel):
    environment: str | None = Field(default=None, max_length=64)      # T302: the target Modal environment only (empty: the default)


class HfBody(BaseModel):
    token: str = Field(max_length=512)


class StartBody(BaseModel):
    minutes: StrictInt | None = None


class ExtendBody(BaseModel):
    minutes: StrictInt | None = None


class PairClaimBody(BaseModel):
    code: str = Field(max_length=64)


class ChannelsBody(BaseModel):
    values: dict[str, str | None] = Field(max_length=40)


class BudgetBody(BaseModel):
    usd: StrictFloat | StrictInt
    since: str | None = Field(default=None, max_length=10)


class IdleBody(BaseModel):      # item 7: idle sleep minutes (0 = off, else 15-240)
    minutes: StrictInt


class PushKeys(BaseModel):
    p256dh: str = Field(max_length=128)
    auth: str = Field(max_length=64)


class PushSubBody(BaseModel):      # T251 (C-54): the browser's PushSubscription.toJSON() (expirationTime is ignored)
    endpoint: str = Field(max_length=1024)
    keys: PushKeys
    expirationTime: StrictInt | StrictFloat | None = None


class PushUnsubBody(BaseModel):
    endpoint: str = Field(max_length=1024)


client_ip = auth.client_ip      # T237: in auth.py, shared with lv-live's sign-in form

# T324 (F29 C4b): the body of the sign-in and pair-claim routes, read through a capped stream before the JSON is parsed and pydantic
# runs. The largest valid body is a 256-character key (64-character code), at most 6 bytes a character as a JSON `\uXXXX` escape.
AUTH_MAX_BODY_BYTES = 4096


class CappedBodyRequest(Request):
    """A request whose `body()` (and so FastAPI's JSON parse) reads `stream()` (Starlette, https://www.starlette.io/requests/) and stops
    with 413 past AUTH_MAX_BODY_BYTES, the same way as the client log's `read_capped`."""

    async def body(self) -> bytes:
        if not hasattr(self, "_body"):
            too_large = HTTPException(413, "request too large", headers=NO_STORE)
            declared = self.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > AUTH_MAX_BODY_BYTES:
                raise too_large
            raw = b""
            async with contextlib.aclosing(self.stream()) as stream:
                async for chunk in stream:
                    raw += chunk
                    if len(raw) > AUTH_MAX_BODY_BYTES:
                        raise too_large
            self._body = raw
        return self._body


class CappedBodyRoute(APIRoute):
    """The route class of `/api/c/login` and `/api/c/pair/claim`: the handler gets a `CappedBodyRequest`. Content type, JSON errors (422)
    and the pydantic checks stay FastAPI's own, so a body under the cap is answered exactly as before."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def capped(request: Request) -> Response:
            return await handler(CappedBodyRequest(request.scope, request.receive))
        return capped


def create_control_app(manager: Manager, live_key: str, cfg: ControlCfg, clock=time.time, logs: clientlog.LogStore | None = None,
                       live_proxy: proxy.LiveProxy | None = None) -> FastAPI:
    """`logs` (T251): where the client logs go (`clientlog.LogStore`, the Volume in the cloud); None: the log routes answer 503.
    `live_proxy`: the `/live/*` forwarder (a test passes one for a local fake live service); default: the live URL of the control
    state, https only."""
    if not live_key:
        raise ValueError("an access key is required (secret lv-live-key)")
    store = manager.store
    sessions = auth.Sessions(store, cfg.ttl_s, cfg.max_sessions, clock)
    limiter = auth.RateLimiter(cfg.max_tries, cfg.window_s, cfg.lock_s, clock=clock, store=store)      # T241 (C-67): kept in the Store
    pairing = auth.Pairing(store, cfg.pair_ttl_s, cfg.pair_len, clock)
    app = FastAPI(title="lv-control", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(SecurityHeaders)
    app.state.sessions, app.state.limiter, app.state.manager, app.state.pairing = sessions, limiter, manager, pairing

    def live_target() -> tuple[str, str | None]:
        live = manager.live_state()
        return live.get("state", "stopped"), (live.get("url") if live.get("state") in ("warming", "ready") else None)
    fwd = live_proxy or proxy.LiveProxy(live_key, live_target, log_sink=manager.log_sink)
    app.state.live_proxy = fwd
    app.router.on_shutdown.append(fwd.aclose)

    @app.exception_handler(JobError)
    async def job_error(_: Request, e: JobError) -> JSONResponse:
        return JSONResponse({"detail": e.message}, status_code=e.status, headers=NO_STORE)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, e: Exception) -> JSONResponse:
        manager.log_sink(f"[control] unhandled {type(e).__name__}")      # the type only: a message could carry a value
        return JSONResponse({"detail": "internal error"}, status_code=500, headers=NO_STORE)

    def who(sid: str | None) -> str:
        return "session " + auth.hash_sid(sid)[:8] if sid else "anonymous"

    def need_session(request: Request, post: bool = False) -> tuple[str, dict]:
        sid = request.cookies.get(auth.COOKIE)
        s = sessions.get(sid)
        if s is None or sid is None:
            raise HTTPException(401, "sign in first")
        if post and not sessions.csrf_ok(s, request.headers.get(auth.CSRF_HEADER)):
            raise HTTPException(403, "missing or wrong CSRF token")
        return sid, s

    def get_auth(request: Request) -> tuple[str, dict]:
        return need_session(request)

    def post_auth(request: Request) -> tuple[str, dict]:
        return need_session(request, post=True)      # a dependency: runs before the body is validated, so a stranger learns nothing

    GetAuth = Annotated[tuple[str, dict], Depends(get_auth)]
    PostAuth = Annotated[tuple[str, dict], Depends(post_auth)]

    # ---------------------------------------------------------------- pages and health
    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict:
        return {"ok": True, "features": [move.FEATURE]}      # "forward": this app takes devices over after a move (move.py)

    def own_origin(request: Request) -> str:
        return f"https://{request.headers.get('host', '')}"

    @app.get("/api/c/moved")
    def moved(request: Request) -> JSONResponse:
        """Where this app moved to (a device that is not signed in learns the new address), or null."""
        return JSONResponse({"to": manager.moved_to(own_origin(request))}, headers=NO_STORE)

    def to_new_app(request: Request) -> Response:
        """The new app (/ui/) is the app: the root, /app and the old app's page go there, with the query kept (?open=cam|dash after a
        sign-in hand-back); a #pair=CODE fragment survives the redirect in the browser. No-store, so a phone never keeps the old page."""
        q = request.url.query
        return RedirectResponse("/ui/" + (f"?{q}" if q else ""), status_code=307, headers=NO_STORE)

    @app.get("/", include_in_schema=False)
    @app.get("/app", include_in_schema=False)
    def page(request: Request) -> Response:
        if (UI_STATIC / "index.html").is_file():
            return to_new_app(request)
        if (APP_STATIC / "app.html").is_file():
            return RedirectResponse("/app/", status_code=307)
        return HTMLResponse(add_nonce(APP_PAGE, request.state.csp_nonce), headers=NO_STORE)

    @app.get("/app/", include_in_schema=False)
    @app.get("/app/{name:path}", include_in_schema=False)
    def app_file(request: Request, name: str = "") -> Response:
        """T226's app (src/secondlook/control/static): only files inside that folder with a known type; the session is checked by the API.
        Its page (/app/, the address the phone and desktop apps open) now goes to the new app; its other files stay for old links."""
        if name == "" and (UI_STATIC / "index.html").is_file():
            return to_new_app(request)
        if name == LVLOG_JS.name:      # T251: the one copy of the client log module, shared with lv-live's pages
            return FileResponse(LVLOG_JS, media_type="text/javascript", headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})
        rel = pathlib.PurePosixPath(name or "app.html")
        path = (APP_STATIC / rel).resolve()
        if APP_STATIC.resolve() not in path.parents or not path.is_file() or path.suffix not in APP_TYPES:
            raise HTTPException(404, "not found")
        # the service worker must not be cached for long, the rest is no-store as well (a key change ships at once)
        return FileResponse(path, media_type=APP_TYPES[path.suffix], headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})

    @app.get("/ui", include_in_schema=False)
    def ui_root() -> Response:
        return RedirectResponse("/ui/", status_code=307)

    @app.get("/ui/", include_in_schema=False)
    @app.get("/ui/{name:path}", include_in_schema=False)
    def ui_file(request: Request, name: str = "") -> Response:
        """The new app (static/ui): files with a known type inside that folder; a path without a file suffix is a client-side route and
        gets index.html. The session is checked by the API. The CSP also names this origin's wss:// (connect-src) for the live sockets."""
        rel = pathlib.PurePosixPath(name or "index.html")
        if not rel.suffix:
            rel = pathlib.PurePosixPath("index.html")
        root = UI_STATIC.resolve()
        path = (UI_STATIC / rel).resolve()
        if root not in path.parents or not path.is_file() or path.suffix not in UI_TYPES:
            raise HTTPException(404, "not found")
        host = request.headers.get("host", "")
        if _HOST.fullmatch(host):
            request.scope["state"]["connect_src"] = "wss://" + host
        return FileResponse(path, media_type=UI_TYPES[path.suffix], headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})

    # ---------------------------------------------------------------- login, logout, sessions
    def locked(what: str, who_ip: str) -> JSONResponse | None:
        wait = limiter.retry_after(who_ip)
        if wait <= 0:
            return None
        manager.audit("anonymous", what, "refused: locked")
        return JSONResponse({"detail": "too many tries; try later", "retry_after": int(wait) + 1}, status_code=429,
                            headers={**NO_STORE, "Retry-After": str(int(wait) + 1)})

    def signed_in(request: Request, what: str) -> JSONResponse:
        sid, rec = sessions.create(request.headers.get("user-agent", ""))
        manager.audit(who(sid), what, "ok")
        resp = JSONResponse({"csrf": rec["csrf"], "expires": rec["expires"]}, headers=NO_STORE)
        resp.set_cookie(auth.COOKIE, sid, max_age=int(cfg.ttl_s), httponly=True, secure=True, samesite="strict", path="/")
        return resp

    capped = APIRouter(route_class=CappedBodyRoute)      # T324: the two unauthenticated JSON routes, body capped

    @capped.post("/api/c/login")
    def login(body: LoginBody, request: Request) -> Response:
        who_ip = client_ip(request)
        refused = locked("login", who_ip)
        if refused:
            return refused
        if not auth.key_ok(live_key, body.key):
            limiter.fail(who_ip)
            manager.audit("anonymous", "login", f"wrong key (client {auth.client_tag(who_ip)})")
            return JSONResponse({"detail": "wrong key", "tries_left": limiter.tries_left(who_ip)}, status_code=401, headers=NO_STORE)
        limiter.ok(who_ip)
        return signed_in(request, "login")

    # T241 (C-63): "Add a device": a signed-in device makes a single-use code; the new device claims it (same lock-out as the login)
    @app.post("/api/c/pair")
    def pair(a: PostAuth) -> JSONResponse:
        sid = a[0]
        code, exp = pairing.create(who(sid))
        manager.audit(who(sid), "pair", "code made")
        return JSONResponse({"code": code, "expires": exp, "path": f"/ui/#pair={code}"}, headers=NO_STORE)

    @capped.post("/api/c/pair/claim")
    def pair_claim(body: PairClaimBody, request: Request) -> Response:
        who_ip = client_ip(request)
        refused = locked("pair", who_ip)
        if refused:
            return refused
        if not pairing.claim(body.code):
            limiter.fail(who_ip)
            manager.audit("anonymous", "pair", f"wrong code (client {auth.client_tag(who_ip)})")
            return JSONResponse({"detail": "That code does not work. A code works once, for 2 minutes.",
                                 "tries_left": limiter.tries_left(who_ip)}, status_code=401, headers=NO_STORE)
        limiter.ok(who_ip)
        return signed_in(request, "pair")

    app.include_router(capped)

    @app.get("/api/c/me")
    def me(a: GetAuth) -> JSONResponse:
        sid, s = a
        sessions.touch(sid)
        return JSONResponse({"csrf": s["csrf"], "expires": s["expires"]}, headers=NO_STORE)

    def cleared(payload: dict) -> JSONResponse:
        resp = JSONResponse(payload, headers=NO_STORE)
        resp.delete_cookie(auth.COOKIE, path="/", secure=True, httponly=True, samesite="strict")
        return resp

    @app.post("/api/c/logout")
    def logout(a: PostAuth) -> JSONResponse:
        sid = a[0]
        sessions.delete(sid)
        manager.audit(who(sid), "logout", "ok")
        return cleared({"ok": True})

    @app.post("/api/c/logout_all")
    def logout_all(a: PostAuth) -> JSONResponse:
        sid = a[0]
        n = sessions.delete_all()
        live = manager.revoke_live()      # T241 (C-65): the camera and dashboard sessions of a running lv-live end too
        manager.audit(who(sid), "logout_all", f"{n} sessions; live: {'revoked' if live else 'not running or not reached'}")
        return cleared({"ok": True, "revoked": n, "live_revoked": live})

    @app.get("/api/c/sessions")
    def session_list(a: GetAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse({"sessions": sessions.listing(sid)}, headers=NO_STORE)

    # ---------------------------------------------------------------- state and actions
    @app.get("/api/c/status")
    def status(a: GetAuth, request: Request) -> JSONResponse:
        # T232 (B6): the session's CSRF token too, as /api/c/me gives it: the app reads it from here after a reload (its pages are no-store,
        # so every return from the live pages reloads it); without it every POST, Stop included, was refused with 403
        return JSONResponse({**manager.status(own_origin(request)), "csrf": a[1]["csrf"]}, headers=NO_STORE)

    @app.post("/api/c/forward")
    def forward(a: PostAuth, request: Request) -> JSONResponse:
        """After a move: this signed-in device goes to the new app signed in (move.py). 202 while the new app is being updated."""
        sid = a[0]
        out = manager.forward_device(own_origin(request), who(sid))
        return JSONResponse(out, status_code=202 if out["state"] != "ready" else 200, headers=NO_STORE)

    @app.post("/api/c/account")
    def account(body: AccountBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        manager.set_account(body.token_id, body.token_secret, who(sid), body.environment)
        return JSONResponse({"account": store.account_public()}, headers=NO_STORE)

    @app.post("/api/c/account/environment")
    def account_environment(body: EnvironmentBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        manager.set_environment(body.environment, who(sid))
        return JSONResponse({"account": store.account_public()}, headers=NO_STORE)

    @app.post("/api/c/hf")
    def hf(body: HfBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse(manager.set_hf(body.token, who(sid)), headers=NO_STORE)

    @app.post("/api/c/setup")
    def setup(a: PostAuth) -> JSONResponse:
        sid = a[0]
        manager.start_setup(who(sid))
        return JSONResponse({"state": "running"}, status_code=202, headers=NO_STORE)

    @app.post("/api/c/start")
    def start(a: PostAuth, body: StartBody | None = None) -> JSONResponse:
        sid = a[0]
        manager.start_live(body.minutes if body else None, who(sid))
        return JSONResponse({"state": "starting"}, status_code=202, headers=NO_STORE)

    @app.post("/api/c/stop")
    def stop(a: PostAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse({"state": manager.stop_live(who(sid))}, status_code=202, headers=NO_STORE)

    @app.post("/api/c/extend")
    def extend(a: PostAuth, body: ExtendBody | None = None) -> JSONResponse:
        sid = a[0]
        live = manager.extend(body.minutes if body else None, who(sid))
        return JSONResponse({"live": live}, headers=NO_STORE)

    @app.get("/api/c/notify/channels")
    def channels(a: GetAuth) -> JSONResponse:
        return JSONResponse(manager.notify_channels(), headers=NO_STORE)

    @app.post("/api/c/notify/channels")
    def channels_set(body: ChannelsBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse(manager.set_notify_channels(body.values, who(sid)), headers=NO_STORE)

    @app.post("/api/c/budget")
    def budget(body: BudgetBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse({"budget": manager.set_budget(body.usd, body.since, who(sid))}, headers=NO_STORE)

    @app.post("/api/c/idle")
    def idle_sleep(body: IdleBody, a: PostAuth) -> JSONResponse:
        sid = a[0]
        return JSONResponse({"idle_sleep": manager.set_idle_sleep(body.minutes, who(sid))}, headers=NO_STORE)

    # ---------------------------------------------------------------- T251 (C-54): Web Push for the ready notice (push.py)
    def pusher():
        p = getattr(manager, "pusher", None)
        if p is None or not p.enabled:
            raise HTTPException(404, "push is not configured")
        return p

    @app.get("/api/c/push/key")
    def push_key(a: GetAuth) -> JSONResponse:
        return JSONResponse({"key": pusher().public_key()}, headers=NO_STORE)

    @app.post("/api/c/push/subscribe")
    def push_subscribe(body: PushSubBody, a: PostAuth) -> JSONResponse:
        p = pusher()
        try:
            n = p.subscribe(body.endpoint, body.keys.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        manager.audit(who(a[0]), "push", "subscribed")      # never the endpoint
        return JSONResponse({"ok": True, "kept": n}, headers=NO_STORE)

    @app.post("/api/c/push/unsubscribe")
    def push_unsubscribe(body: PushUnsubBody, a: PostAuth) -> JSONResponse:
        gone = pusher().unsubscribe(body.endpoint)
        manager.audit(who(a[0]), "push", "unsubscribed" if gone else "unsubscribe: not kept")
        return JSONResponse({"ok": True, "removed": gone}, headers=NO_STORE)

    # ---------------------------------------------------------------- T251 (T244 left it): Stop from the live dashboard
    @app.post("/api/c/live_stop")
    def live_stop(request: Request) -> JSONResponse:
        """lv-live's POST /api/stop forwards the dashboard's Stop here with the access key in `X-LV-Key` (it holds the key; a page never
        does). The key is compared in constant time; wrong keys count in the login limiter."""
        who_ip = client_ip(request)
        refused = locked("live_stop", who_ip)
        if refused:
            return refused
        if not auth.key_ok(live_key, request.headers.get("x-lv-key")):
            limiter.fail(who_ip)
            manager.audit("anonymous", "live_stop", f"wrong key (client {auth.client_tag(who_ip)})")
            return JSONResponse({"detail": "the access key header is required"}, status_code=403, headers=NO_STORE)
        limiter.ok(who_ip)
        return JSONResponse({"state": manager.stop_live("live dashboard")}, status_code=202, headers=NO_STORE)

    # ---------------------------------------------------------------- item 7: wake on motion (scripts/lv_bridge.py --wake-url)
    @app.post("/api/c/wake")
    def wake(request: Request) -> JSONResponse:
        """The RTSP bridge saw motion while lv-live was off. The access key in `X-LV-Key` (the credential lv-control already takes from
        non-browser clients: /api/c/live_stop, the log reads) or its wake token (auth.wake_token, good for this route only); wrong keys count
        in the login limiter. Starts a session only after an idle
        sleep (Manager.wake), at most once per 5 minutes; a running system is answered with its state (idempotent)."""
        who_ip = client_ip(request)
        refused = locked("wake", who_ip)
        if refused:
            return refused
        given = request.headers.get("x-lv-key")
        if not (auth.key_ok(live_key, given) or auth.key_ok(auth.wake_token(live_key), given)):      # R2 M7: the key or its wake token
            limiter.fail(who_ip)
            manager.audit("anonymous", "wake", f"wrong key (client {auth.client_tag(who_ip)})")
            return JSONResponse({"detail": "the access key header is required"}, status_code=403, headers=NO_STORE)
        limiter.ok(who_ip)
        out = manager.wake("camera bridge")
        return JSONResponse(out, status_code=202 if out["woke"] else 200, headers=NO_STORE)

    @app.get("/api/c/audit")
    def audit_log(a: GetAuth) -> JSONResponse:
        return JSONResponse({"entries": manager.audit_tail()}, headers=NO_STORE)

    # ---------------------------------------------------------------- T251: client logs (clientlog.py) and the laptop's admin read
    async def read_capped(request: Request) -> bytes:
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > clientlog.MAX_BODY_BYTES:
                raise clientlog.Refused(413, "upload too large")
        return raw

    @app.exception_handler(clientlog.Refused)
    async def log_refused(_: Request, e: clientlog.Refused) -> JSONResponse:
        return JSONResponse({"detail": e.detail}, status_code=e.status, headers=NO_STORE)

    @app.post("/api/c/clientlog")
    async def clientlog_post(request: Request) -> JSONResponse:
        """A batch of the page's log (lvlog.js). The session cookie, and the CSRF token in `X-LV-CSRF` or, for sendBeacon (no headers),
        in the body's `csrf`. The session is checked before the body is read."""
        sid = request.cookies.get(auth.COOKIE)
        s = sessions.get(sid)
        if s is None or sid is None:
            raise HTTPException(401, "sign in first")
        if logs is None:
            raise HTTPException(503, "client logs are off")
        raw = await read_capped(request)
        token = request.headers.get(auth.CSRF_HEADER)
        if not token:
            try:
                got = json.loads(raw.decode("utf-8")).get("csrf")
                token = got if isinstance(got, str) else None
            except (UnicodeDecodeError, ValueError, AttributeError):
                token = None
        if not sessions.csrf_ok(s, token):
            raise HTTPException(403, "missing or wrong CSRF token")
        # T324 (F29 C4a): the rate is also counted per session, so a client that rotates its device id meets the cap all the same
        return JSONResponse(await asyncio.to_thread(logs.accept, raw, auth.hash_sid(sid)), headers=NO_STORE)

    def need_key(request: Request) -> None:
        """The laptop's `scripts/pull_logs.py`: the owner key in `X-LV-Key` (constant time; the login's lock-out on a wrong key)."""
        who_ip = client_ip(request)
        if limiter.retry_after(who_ip) > 0:
            raise HTTPException(429, "too many tries; try later")
        if not auth.key_ok(live_key, request.headers.get("x-lv-key") or ""):
            limiter.fail(who_ip)
            manager.audit("anonymous", "logs", f"wrong key (client {auth.client_tag(who_ip)})")
            raise HTTPException(401, "the access key header is required")
        if logs is None:
            raise HTTPException(503, "client logs are off")

    @app.get("/api/c/logs/index")
    async def logs_index(request: Request, since: float = 0.0) -> JSONResponse:
        need_key(request)
        return JSONResponse({"files": await asyncio.to_thread(logs.index, since)}, headers=NO_STORE)

    @app.get("/api/c/logs/file")
    async def logs_file(request: Request, day: str = "", file: str = "") -> Response:
        need_key(request)
        data = await asyncio.to_thread(logs.read, day, file)
        return Response(data, media_type="text/plain; charset=utf-8", headers=NO_STORE)

    # ---------------------------------------------------------------- events (SSE)
    @app.get("/api/c/events")
    async def events(request: Request, a: GetAuth, wait: float = SSE_MAX_WAIT_S) -> StreamingResponse:
        wait = max(0.0, min(wait, SSE_MAX_WAIT_S))
        try:
            last = int(request.headers.get("last-event-id", "0") or 0)
        except ValueError:
            last = 0

        async def gen():
            # T241 (C-61): Store reads (a Modal Dict call each) run in a worker thread, never on the event loop
            nonlocal last
            first = await asyncio.to_thread(lambda: {"live": manager.live_state(), "setup": manager.setup_state()})
            yield f"event: state\ndata: {json.dumps(first)}\n\n"
            end = time.monotonic() + wait
            while True:
                for e in await asyncio.to_thread(manager.events_since, last):
                    last = e["id"]
                    yield f"id: {e['id']}\nevent: {e['type']}\ndata: {json.dumps(e['data'])}\n\n"
                if time.monotonic() >= end or await request.is_disconnected():
                    break
                yield ": keep-alive\n\n"
                await asyncio.sleep(min(1.0, max(0.0, end - time.monotonic())))
        return StreamingResponse(gen(), media_type="text/event-stream", headers={**NO_STORE, "X-Accel-Buffering": "no"})

    # ---------------------------------------------------------------- UI redesign section 12: the live proxy (proxy.py)
    @app.api_route("/live/api/{path:path}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
    async def live_api(request: Request, path: str) -> Response:
        """The live service's `/api/<path>` (allowlisted) with the access key added here. The control session; POST and DELETE also
        the CSRF token (checked before the body is read)."""
        sid = (await asyncio.to_thread(need_session, request, request.method != "GET"))[0]
        return await fwd.http(request, path, auth.hash_sid(sid))

    @app.websocket("/live/ws/{kind}")
    async def live_ws(ws: WebSocket, kind: str) -> None:
        """The live `/ws/events`, `/ws/video` and `/ws/cam`, relayed both ways. Accepted, then closed with 4401 without the control
        session cookie and 4403 for an Origin other than this host (a cross-site page), as lv-live's own sockets do."""
        await ws.accept()
        sid = ws.cookies.get(auth.COOKIE)
        if kind not in proxy.WS_KINDS:
            await ws.close(code=4404)
            return
        if sid is None or await asyncio.to_thread(sessions.get, sid) is None:
            await ws.close(code=4401)
            return
        origin = ws.headers.get("origin")
        if origin is None or urllib.parse.urlsplit(origin).netloc.lower() != ws.headers.get("host", "").lower():
            await ws.close(code=4403)
            return
        async def still_signed_in() -> bool:      # "sign out all devices" also ends the relayed sockets
            return await asyncio.to_thread(sessions.get, sid) is not None
        await fwd.ws(ws, kind, auth.hash_sid(sid), still_signed_in)

    # ---------------------------------------------------------------- handoff to lv-live
    @app.get("/api/c/handoff")
    def handoff_page(request: Request, to: str = "cam") -> Response:
        # T241 / T247 (C-57, audit 4.1): a page load (a tap in the app, a bookmark) that cannot be handed over (signed out, lv-live
        # not running) goes to the app with ?open=..., which signs in, starts or waits and then hands over; a script keeps the JSON errors
        nav = request.headers.get("sec-fetch-mode") == "navigate" or request.headers.get("accept", "").startswith("text/html")
        back = RedirectResponse("/ui/?open=" + (to if to in handoff.TARGETS else "dash"), status_code=303, headers=NO_STORE)
        if to == "dash" and nav:      # one app (3 Dec 2026): the classic dashboard's place is the app's live view
            return RedirectResponse("/ui/#/live", status_code=303, headers=NO_STORE)
        if to not in handoff.TARGETS:      # T250: checked first, so a script gets 400 for a wrong target signed in or not (T241)
            if nav:
                return back
            raise HTTPException(400, "to must be cam or dash")
        try:
            sid = need_session(request)[0]
        except HTTPException:
            if nav:
                return back
            raise
        live = manager.live_state()
        url = live.get("url")
        if live["state"] not in ("warming", "ready") or not url or not url.startswith("https://"):
            if nav:
                return back
            raise HTTPException(409, "lv-live is not running")
        token = handoff.make_token(live_key, sid, to, cfg.handoff_ttl_s, clock())
        manager.audit(who(sid), "handoff", to)
        origin = "{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(url))
        request.scope["state"]["form_action"] = origin
        page_html = (f"<!doctype html><meta charset=utf-8><title>Opening SecondLook</title><body style='font:18px system-ui;background:#0e1116;color:#e6e9ef;padding:24px'>"
                     f"<form id=f method=post action='{html.escape(origin + '/auth/handoff', quote=True)}'>"
                     f"<input type=hidden name=token value='{html.escape(token, quote=True)}'>"
                     "<p>Opening SecondLook...</p><noscript><button>Continue</button></noscript></form>"
                     "<script>document.getElementById('f').submit()</script>")
        return HTMLResponse(add_nonce(page_html, request.state.csp_nonce), headers={**NO_STORE, "Referrer-Policy": "no-referrer"})

    return app
