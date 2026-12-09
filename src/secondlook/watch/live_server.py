"""T155: the cloud live server (docs/LIVE_CLOUD_DESIGN.md): the routes of web.create_app plus the phone page /cam, the
dashboard page /dash, the phone's frame socket /ws/cam and the dashboards' event socket /ws/events. Every route needs the
access key in the header `X-LV-Key` (scripts) or the session cookie that `POST /auth/handoff` sets from the one-time token of `lv-control`
(T225; there is no `?k=` any more)."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import dataclasses
import hashlib
import hmac
import html
import itertools
import json
import math
import os
import pathlib
import queue
import re
import secrets
import struct
import sys
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import MappingProxyType

import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.websockets import WebSocketDisconnect

from secondlook.control import auth as CAUTH
from secondlook.control import clientlog as CLOG
from secondlook.control import config as CCFG
from secondlook.control import handoff as HANDOFF
from secondlook.control.headers import SecurityHeaders, add_nonce
from secondlook.watch import auto_select as AS
from secondlook.watch import camera_names as CN
from secondlook.watch import counting as COUNT
from secondlook.watch import focus as F
from secondlook.watch import health as HEALTH
from secondlook.watch import intent as IN
from secondlook.watch import latency as LAT
from secondlook.watch import memory as M
from secondlook.watch import notify as NT
from secondlook.watch import routines as RT
from secondlook.watch import sensitivity as SENS
from secondlook.watch import speech, web
from secondlook.watch import tts as TTS
from secondlook.watch import zones as ZN
from secondlook.watch.engines import REGISTRY as ENGINES
from secondlook.watch.loop import EVENT_GAP_S, name_scope
from secondlook.watch.overlay import OVERLAY_EVERY_S, DecisionBoard, OverlayBuilder
from secondlook.watch.plan import FastPlanner, PlanError, fast_plan

STATIC = pathlib.Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "lv_session"
SESSION_TTL_S = 30 * 86400.0      # T225: the cookie that a handoff token turns into
SESSION_VERSION = "v1"      # T243 (C-20): the cookie is "v1.<expiry>.<nonce>.<mac>", checked without a table (it survives a container restart)
ZONES_FILE = "zones.json"      # item 9: the drawn zones and privacy masks, next to the history
HEALTH_FILE = "health_settings.json"      # item 5: {"dark_ok": {camera key: bool}} next to zones.json (survives a restart)
ZONE_CAM = ""                  # item 9: the camera key of the zones of slot 0 (other slots: their own key, CamSlot.cam_key)
CAM_SLOTS_FILE = "cam_slots.json"      # docs/MULTICAM_DESIGN.md step 6: slot -> camera page id, next to the history
ROUTINE_TICK_S = 60.0          # item 10: how often the routine deadlines are looked at (CPU only)
EPOCH_FILE = "live_auth_epoch.json"      # T243 (C-65): the session epoch, next to the history on the Volume; "sign out all devices" bumps it
HEARD_KEEP = 8          # T237: the newest transcripts kept to tell a question asked by voice from a typed one
HEARD_MAX_AGE_S = 120.0     # T237: a transcript older than this does not make a question "asked by voice"
KEPT_REPLY_S = 15.0         # T276: a transcript for a dashboard socket that had closed waits this long for its session's next socket
KEPT_REPLY_MAX = 4          # T276: at most this many waiting replies per session (the newest kept)
PTT_YIELD_MAX_S = 20.0      # T279: a dashboard's push-to-talk hold makes the cameras yield at most this long (the longest utterance, 10 s,
#                             and the page's 8 s wait for the reply), in case its end is lost
HANDOFF_PATH = "/auth/handoff"
LOGIN_PATH = "/auth/login"      # T237: the sign-in form of /cam and /dash posts the key here (in the body, never in a URL)
LOGIN_CSRF_TTL_S = 900      # T243 (C-26): the form's token "<expiry>.<nonce>.<mac>" checks itself (two open forms no longer cancel each other)
REVOKE_PATH = "/api/revoke_all"      # T243 (C-65): the control service's "sign out all devices" (X-LV-Key)
CHANNEL_ENV_PATH = "/api/channel_env"      # 4 Dec 2026: the alert channels saved in the app, from the control service (X-LV-Key; not proxied)
PAIR_API = "/api/pair"      # T251 (C-81): a signed-in dashboard makes a one-time code for a phone
PAIR_PAGE_PATH = "/pair"    # the QR's page (`/pair#<code>`: the code is in the fragment, never in a request line); no session needed
PAIR_AUTH_PATH = "/auth/pair"      # its script posts the code here (body); a good code gives the session cookie
STOP_API = "/api/stop"      # T251 (T244 left it): the dashboard's Stop, forwarded to the control service's /api/c/live_stop
CONTROL_STOP_PATH = "/api/c/live_stop"
PAIR_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<meta name=referrer content=no-referrer><title>SecondLook: signing in</title>
<style>body{font:18px system-ui;background:#0e1116;color:#e6e9ef;padding:24px;max-width:28em}a{color:#93c5fd}</style>
<h1>SecondLook</h1><p id=msg role=status>Signing this phone in...</p>
<script>
(function () {
  var code = (location.hash || "").replace(/^#/, ""), msg = document.getElementById("msg");
  try { history.replaceState(null, "", location.pathname); } catch (e) { /* the code stays in this tab's address only */ }
  function fail(t) { msg.textContent = t + " "; var a = document.createElement("a"); a.href = "/cam"; a.textContent = "Open the camera page"; msg.appendChild(a); }
  if (!code) { fail("This link has no code. Scan the QR code on the dashboard again."); return; }
  fetch("/auth/pair", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code: code }) })
    .then(function (r) { return r.json().catch(function () { return {}; }).then(function (j) { return [r, j]; }); })
    .then(function (x) { if (x[0].ok) location.replace(x[1].to || "/cam"); else fail(x[1].detail || "That code does not work."); })
    .catch(function () { fail("No connection. Try again."); });
})();
</script>"""


class _JsonMemory:
    """The two Store methods `control.auth.Pairing` uses, in memory (lv-live runs one container; a code lives 120 s)."""

    def __init__(self) -> None:
        self.d: dict = {}

    def get_json(self, name: str, default=None):
        return json.loads(self.d[name]) if name in self.d else default

    def put_json(self, name: str, value) -> None:
        self.d[name] = json.dumps(value)


class _JsonFileStore:
    """T336: JSON-file Store for `RateLimiter` and `handoff.Seen`, persisted next to `epoch_path` on the live Volume. R2 M2: the file
    is read once and kept in memory (writes go to both), so a lookup is no Volume read; one container serves lv-live."""

    def __init__(self, path: pathlib.Path, on_write=None) -> None:
        self.path = pathlib.Path(path)
        self.on_write = on_write
        self._lock = threading.Lock()
        self._cache: dict | None = None

    def _read(self) -> dict:
        if self._cache is None:
            d: dict = {}
            if self.path.exists():
                try:
                    got = json.loads(self.path.read_text())
                    d = got if isinstance(got, dict) else {}
                except (OSError, ValueError):
                    d = {}
            self._cache = d
        return dict(self._cache)

    def get_json(self, name: str, default=None):
        with self._lock:
            d = self._read()
            return d.get(name, default)

    def put_json(self, name: str, value) -> None:
        with self._lock:
            d = self._read()
            d[name] = value
            self._cache = d
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(d))
                tmp.replace(self.path)
                if self.on_write is not None:
                    self.on_write()
            except Exception as e:  # noqa: BLE001
                print(f"[lv-live] auth: store write failed: {type(e).__name__}", flush=True)


def http_post_key(url: str, key: str, timeout: float = 10.0) -> int | None:
    """T251: POST with the access key in X-LV-Key (the control service's live_stop); -> the status code, None when it was not reached."""
    import httpx
    try:
        return httpx.post(url, headers={"X-LV-Key": key}, timeout=timeout).status_code
    except httpx.HTTPError:
        return None
SIGN_IN_TARGETS = ("cam", "dash")
MAX_FORM_BYTES = 2000
LOOPBACK = ("127.0.0.1", "localhost", "::1")      # no Secure flag on the cookie there (plain http)
CLOSE_UNAUTHORISED = 4401
CLOSE_REPLACED = 4000
CLOSE_NO_SLOT = 4404        # docs/MULTICAM_DESIGN.md step 7: /ws/video?cam= names no camera slot
CLOSE_STOPPING = 4503       # T237: the system is stopping (Stop in the app): the pages stop reconnecting (= speech.js CLOSE_STOPPING)
STOPPING_PATH = "/api/stopping"      # T237: the control service says Stop was pressed, before it stops the containers and the app
STOPPING_HOLD_S = 600.0     # T237: new sockets are refused this long after it (the stop ends the container well within it)
MAX_HEADER_BYTES = 1024
MAX_JPEG_BYTES = 4_000_000
ACK_EVERY = 10
STATUS_EVERY_S = 2.0
STATE_EVERY_S = 0.5
MAX_CAMERAS = 8          # T207: camera pages connected at once; one more closes the oldest standby one
CAM_FPS_WINDOW_S = 3.0
RATES_WINDOW_S = 3.0     # T238: the window of `Live.rates`
AI_STAGES = ("proposer", "person_check", "confirm", "caption")      # T238: the GPU-lock stages that are model calls (captions: modal_live)
STANDBY_EVERY_S = 1.0    # T207: a standby camera that keeps sending is told to stand by at most this often
CAMERA_CMDS = ("next_lens", "start", "stop")
MAX_MISSED = 20         # T176: alerts kept for a phone that is not connected
MISSED_MAX_AGE_S = 60.0     # T214: a kept alert older than this is dropped, not read aloud on reconnect; a younger one is sent with replay=true
MAX_WINDOWS = 600       # T214: window records the loop keeps
MAX_OUT = 512           # T214: messages queued for one socket (state messages are not queued: the newest replaces the older one)
SLOW_SEND_S = 2.0       # T280: a single send_text slower than this is logged (Conn._send): a downlink stall shows in the app logs
LOST_SAME_S = 120.0         # "this person" and the one followed person lost this recently: the same person (no second label)
WAIT_CHECK_S = 3.0          # a waiting follow is read again this often (only when the people in view changed)
KEEP_TYPES = frozenset({"event", "cameras", "alert", "instruction", "plan_error", "transcript", "memory_answer", "alert_ack",
                        "auto_select", "auto_select_ask"})      # T214: never dropped from a full queue
PRIORITY_TYPES = frozenset({"pong", "ack"})      # T337: priority lane (never queued behind status/alert, never counted against MAX_OUT)
FLAG_OF = {"alert": "speak", "alert_sentence": "speak", "memory_answer": "asker"}      # T243 (C-32, C-33): the per-connection flag of these messages
INSTRUCT_QUEUE = 4      # T243 (C-29): instructions waiting for the planner; one more is answered "Still applying your earlier instructions."
WORKERS = 32            # T243 (C-23): the threads of the one executor, all started at start-up and never dropped
QUESTION_QUEUE = 2      # T214: questions being answered or waiting (one worker)
CAM_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
NAMES_PRIMARY_ONLY = "names are known on the primary camera only"      # item 11, step 6: a named person on another camera's slot
RECLAIM_S = 60.0        # T214: a page that left while it was the active camera gets the role back within this long, when it returns
FAVICON_PATH = "/favicon.ico"
HEALTH_PATH = "/healthz"      # T266: the unauthenticated readiness route (scripts/modal_live.py `timed_start_run` polls it)
SPEECH_JS_PATH = "/speech.js"      # T187: the browser module of the voice features (speech.CLIENT_JS)
NO_STORE = {"Cache-Control": "no-store"}      # T191: a page cached from an older release met the newer scripts (a broken dashboard)
TZ_HEADER = "x-lv-tz"      # T204: the asker's IANA zone ("Asia/Kolkata"), sent by the pages with every request
_TZ_NAME = re.compile(r"^(?=[^/]*[A-Za-z])[A-Za-z0-9_+\-]+(?:/[A-Za-z0-9_+\-]+){0,2}$")      # a name, never a bare number ("-330")
_ASKER_TZ: contextvars.ContextVar[str | None] = contextvars.ContextVar("lv_asker_tz", default=None)
LOOP_LAG_LOG_S = 0.3      # T219: an event loop that wakes a task this much late is logged (at most every 10 s)
STALE_FRAME_S = 1.5  # T173: a window is skipped when the newest frame is older (the stream stopped)
SWITCH_INTERVAL_S = 0.0005      # T221: the GIL switch interval (Python's default is 5 ms; env LV_SWITCH_S), see `StateSnapshot`
SNAPSHOT_EVERY_S = 0.25      # T221: /api/state is answered from a snapshot this young (the snapshot thread renews it, a POST renews it at once)
VIDEO_PATH = "/ws/video"      # T232: the pushed live picture (see VideoRelay)
VIDEO_INFLIGHT = 8      # frames sent to one viewer and not acknowledged yet: 8 carry 25 fps over the ~310 ms India to us-east round trip (4 capped the cloud run at 14.9 fps, T233)
VIDEO_ACK_TIMEOUT_S = 1.0
# T278: and at most VIDEO_CREDIT_S of frames waiting at the rate the viewer acknowledges (bytes over the last VIDEO_RATE_WINDOW_S): the
# bytes in flight stay under rate x (VIDEO_CREDIT_S + the path's round trip, the shortest ack of the last VIDEO_RTT_WINDOW_S). On a slow
# link the frames wait in the slot (the newest replaces an unsent one), not in the network in front of the transcript and the camera's
# acks. The round trip is allowed for because the acks come back through the camera's upload: a queue there delays them, and a credit of
# 0.4 s alone would then hold the picture far below what the download carries (T278 harness: 7 fps of 12). VIDEO_MIN_INFLIGHT frames may
# always be in flight (the rate is measured through the credit: below 2 it could not grow again). The rate is measured once
# VIDEO_RATE_MIN_ACKS acks are in the window; before that the frame count alone limits (as before T278).
# Latency study L1: LV_VIDEO_CREDIT_S sets it (the default stays 0.4 s until the T278 harness has run a smaller one on a slow link)
VIDEO_CREDIT_S = float(os.environ.get("LV_VIDEO_CREDIT_S") or 0.4)
VIDEO_RATE_WINDOW_S = 2.0
VIDEO_RTT_WINDOW_S = 10.0
VIDEO_RATE_MIN_ACKS = 3
VIDEO_MIN_INFLIGHT = 2
SLOG_EVENT_TYPES = frozenset({"alert", "alert_ack", "plan_error", "instruction", "memory_answer", "rule_added", "rule_removed"})      # T251
HEALTH_TICK_S = 1.0         # item 5: the camera health thread's period
SNAPSHOT_MAX_AGE_S = 1.0    # T221: an older snapshot (its thread is stuck or not running) is not served; the state is built for the request

SIGN_IN_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<meta name=referrer content=no-referrer><title>Sign in to SecondLook</title>
<style>body{{font:18px system-ui;background:#0e1116;color:#e6e9ef;padding:24px;max-width:28em}}input,button{{font:inherit;padding:10px;border-radius:8px}}
input{{width:100%;box-sizing:border-box;border:1px solid #39414d;background:#161b22;color:inherit}}button{{margin-top:12px;border:0;background:#3b82f6;color:#fff}}
.note{{color:#f59e0b}}.small{{color:#9aa4b2;font-size:15px}}</style>
<h1>SecondLook</h1><p>Enter your access key. You do this once on this device.</p>{note}
<form method=post action="{action}" autocomplete=on>
<label for=key>Access key</label><input id=key name=key type=password autocomplete=current-password required maxlength=256 autofocus>
<input type=hidden name=csrf value="{csrf}"><input type=hidden name=to value="{to}">
<button type=submit>Sign in</button></form>
<p class=small>The same access key you enter in the SecondLook app. Opening the page from the app signs you in as well.</p>"""      # T237; T243: the wording of screen A (AUDIT_C_T240 3.3)
PLACEHOLDER_DASH ="""<!doctype html><meta charset="utf-8"><title>SecondLook dashboard</title>
<body style="font-family:sans-serif;background:#111;color:#ddd;padding:2em"><h1>SecondLook dashboard</h1>
<p>The dashboard page is not installed yet. Live data: <code>/api/state</code>, <code>/api/frame.jpg</code>,
WebSocket <code>/ws/events</code>.</p>"""


class StateSnapshot:
    """T221 (M146: every HTTP request, even the favicon, took 205-235 ms in the container; here the same app answers in 1-2 ms): the cost is the
    GIL. CPU-bound Python threads (the watch loop, the trackers) keep it, and every time a request's thread gives it up (a socket read or write,
    a hop to the thread pool and back) it waits one switch interval (5 ms) per busy thread to get it again; a request makes dozens of such
    hand-offs (measured here, one spinning thread: favicon 17 ms, /api/state 66 ms; logs/t221/convoy.py). Two fixes: the switch interval is
    short (`SWITCH_INTERVAL_S`), and /api/state does not hop to a worker thread: a thread of its own builds the answer (JSON bytes) every
    `every_s` and when a POST was served (`kick`), the route returns the newest one on the event loop. `get` is None when there is none young
    enough (the thread is not running: tests without a lifespan, or it is stuck on a lock the watch loop holds): the route then builds it."""

    def __init__(self, build, every_s: float = SNAPSHOT_EVERY_S, clock=time.monotonic, log=print) -> None:
        self.build, self.every_s, self.clock, self.log = build, every_s, clock, log
        self.body: bytes | None = None
        self.at = -math.inf
        self.cv = threading.Condition()
        self.dirty = True
        self.wanted = self.built = 0      # `kick` count / the `kick` count a finished build started under: a reader after a POST never gets older state
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._run, name="state-snapshot", daemon=True)

    def start(self) -> StateSnapshot:
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        if self.thread.is_alive():
            self.thread.join(2.0)

    def kick(self) -> None:
        """Renew now (a POST changed something)."""
        with self.cv:
            self.dirty = True
            self.wanted += 1
            self.cv.notify_all()

    def get(self, max_age_s: float = SNAPSHOT_MAX_AGE_S) -> bytes | None:
        body, at = self.body, self.at
        return body if body is not None and self.built >= self.wanted and self.clock() - at <= max_age_s else None

    def renew(self) -> None:
        wanted = self.wanted
        self.body, self.at, self.built = self.build(), self.clock(), wanted

    def _run(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.renew()
            except Exception as e:  # noqa: BLE001 - one bad reading must not end the thread
                self.log(f"live: state snapshot: {type(e).__name__}: {e}", flush=True)
            with self.cv:
                if not self.dirty and not self.stop_ev.is_set():
                    self.cv.wait(self.every_s)
                self.dirty = False


def _subkey(key: str, purpose: bytes) -> bytes:
    """T243: a key of its own per use, derived from the access key (as `control/handoff.py` derives the handoff's)."""
    return hmac.new(key.encode(), purpose, hashlib.sha256).digest()


class AckNameError(ValueError):
    pass


ACK_NAME_MAX = 32


def ack_name(v) -> str | None:
    """The display name of an acknowledgement ("Anna is handling it"): None when absent, else 1-32 printable characters (spaces
    collapsed). Raises AckNameError for anything else."""
    if v is None:
        return None
    if not isinstance(v, str):
        raise AckNameError("by must be a name of 1-32 characters")
    name = " ".join(v.split())
    if not 0 < len(name) <= ACK_NAME_MAX or not name.isprintable():
        raise AckNameError("by must be a name of 1-32 characters")
    return name


def foreign_origin(origin: str | None, host: str | None) -> bool:
    """An `Origin` header that names another host than this request's `Host` (the host only: behind Modal's proxy the app may see http
    for an https page). No Origin (scripts, old browsers on a same-origin GET) is not foreign."""
    return origin is not None and urllib.parse.urlsplit(origin).netloc.lower() != (host or "").lower()


class LiveAuth:
    """T225: who may use `lv-live`: a request with the access key in `X-LV-Key` (scripts), or a browser with a session cookie. A session is
    made by `accept_handoff` (the one-time token of `lv-control`: HMAC with a subkey of the access key, 60 s, once) or by the sign-in form.
    T243 (C-20): the cookie checks itself, so it survives every container start: "v1.<expiry>.<nonce>.<mac>", mac = HMAC-SHA256 with a
    subkey of the access key over the first three fields and the session epoch. Changing the key ends every session; so does
    `revoke_all` (C-65: the epoch goes up, and it is kept in `epoch_path`, on the Volume). Nothing is kept per session. The key is
    compared in constant time."""

    def __init__(self, key: str, ttl_s: float = SESSION_TTL_S, clock=time.time, limiter=None, epoch_path=None, on_epoch=None) -> None:
        self.key, self.ttl_s, self.clock = key, ttl_s, clock
        self._locked: dict[str, float] = {}      # R2 M2: address -> lock end this container saw (the right key needs no limiter read)
        self._session_key = _subkey(key, b"lv-live-session-v1")
        self._csrf_key = _subkey(key, b"lv-live-login-csrf-v1")
        self.epoch_path = pathlib.Path(epoch_path) if epoch_path else None
        self.on_epoch = on_epoch      # called after the epoch file was written (the Volume commit)
        self.epoch = self._load_epoch()
        store = _JsonFileStore(self.epoch_path.parent / "live_auth_store.json", on_write=on_epoch) if self.epoch_path is not None else None
        self.seen = HANDOFF.Seen(store=store)
        if limiter is None:      # T237: the sign-in form has the control app's lockout (configs/control.yaml, login section)
            cfg = CCFG.load()
            limiter = CAUTH.RateLimiter(cfg.max_tries, cfg.window_s, cfg.lock_s, clock=clock, store=store)
        self.limiter = limiter

    def _load_epoch(self) -> str:
        """The stored epoch; "0" when there is none yet. A file that cannot be read gives a random epoch: every session ends (the safe
        side), never one revoked earlier coming back."""
        if self.epoch_path is None or not self.epoch_path.exists():
            return "0"
        try:
            e = json.loads(self.epoch_path.read_text())["epoch"]
            if isinstance(e, str) and 0 < len(e) <= 64:
                return e
        except (OSError, ValueError, KeyError, TypeError):
            pass
        print("[lv-live] auth: the session epoch file cannot be read; every session ends", flush=True)
        return secrets.token_hex(8)

    def _mac(self, body: str) -> str:
        return hmac.new(self._session_key, f"{body}.{self.epoch}".encode(), hashlib.sha256).hexdigest()

    def new_session(self) -> str:
        """A new session cookie value."""
        body = f"{SESSION_VERSION}.{int(self.clock() + self.ttl_s)}.{secrets.token_urlsafe(16)}"
        return f"{body}.{self._mac(body)}"

    def revoke_all(self) -> None:
        """C-65: every session cookie made so far stops working (a new epoch, written to `epoch_path` when there is one)."""
        self.epoch = secrets.token_hex(8)
        if self.epoch_path is not None:
            try:
                self.epoch_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.epoch_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"epoch": self.epoch}))
                tmp.replace(self.epoch_path)
                if self.on_epoch is not None:
                    self.on_epoch()
            except Exception as e:  # noqa: BLE001 - the sessions end in this container anyway
                print(f"[lv-live] auth: the session epoch was not saved: {type(e).__name__}", flush=True)

    def tries_left(self, who: str) -> int:
        """Wrong keys this address may still send before the lock (the limiter's window). T250: the limiter's own count; since T241 (C-67)
        it keys the failures by `client_tag(who)` and may keep them in a Store, so reading `fails[who]` here always found none."""
        return self.limiter.tries_left(who)

    def sign_in(self, given: str, who: str) -> tuple[str, str | None, float]:
        """T237: the key typed into the sign-in form -> ("ok", session id, 0), ("wrong", None, 0) or ("locked", None, seconds left).
        The control app's rule: `max_tries` failures within `window_s` from one address lock it for `lock_s`; a lock refuses even the
        right key. The key is compared in constant time and never kept or logged."""
        wait = self.limiter.retry_after(who)
        if wait > 0:
            return "locked", None, wait
        if not CAUTH.key_ok(self.key, given):
            self.limiter.fail(who)
            wait = self.limiter.retry_after(who)
            return ("locked", None, wait) if wait > 0 else ("wrong", None, 0.0)
        self.limiter.ok(who)
        return "ok", self.new_session(), 0.0

    def session_ok(self, sid: str | None) -> bool:
        if not sid or len(sid) > 200:
            return False
        parts = sid.split(".")
        if len(parts) != 4 or parts[0] != SESSION_VERSION:
            return False
        if not hmac.compare_digest(self._mac(".".join(parts[:3])).encode(), parts[3].encode()):
            return False
        try:
            return int(parts[1]) > self.clock()
        except ValueError:
            return False

    def _who(self, obj) -> str:
        xff = obj.headers.get("x-forwarded-for", "")
        if xff.strip():
            return xff.split(",")[-1].strip()[:64]
        client = getattr(obj, "client", None)
        return client.host if client else "unknown"

    def ok(self, obj) -> bool:
        """`obj`: a Request or a WebSocket. R2 M2: the key is checked first; the limiter (its store is a file on the Volume) is read and
        written only for a wrong key, so the right key (every proxied request carries it) costs no Volume I/O on the event loop. A lock
        this container saw (`_locked`, filled on the wrong-key path) still refuses the right key until it ends."""
        given = obj.headers.get("x-lv-key")
        if given is not None:
            who = self._who(obj)
            if key_ok(self.key, given):
                return self._locked.get(who, 0.0) <= self.clock()
            if self.limiter.retry_after(who) <= 0:
                self.limiter.fail(who)
            wait = self.limiter.retry_after(who)
            if wait > 0:
                if len(self._locked) > 10_000:
                    now = self.clock()
                    self._locked = {k: v for k, v in self._locked.items() if v > now}
                self._locked[who] = self.clock() + wait
            return False
        return self.session_ok(obj.cookies.get(SESSION_COOKIE))

    def accept_handoff(self, token: str) -> tuple[str, str] | None:
        """-> (target page, new session id), or None when the token is not good."""
        got = HANDOFF.verify_token(self.key, token, self.seen, self.clock())
        if got is None:
            return None
        return got[0], self.new_session()

    # T243 (C-26): the sign-in form's token checks itself: "<expiry>.<nonce>.<mac>", mac over both and the client's address. Two open
    # forms (a /dash and a /cam tab) both work; a token fetched by somebody else from their own address does not work from this one.
    def csrf_token(self, who: str) -> str:
        body = f"{int(self.clock() + LOGIN_CSRF_TTL_S)}.{secrets.token_urlsafe(12)}"
        return f"{body}.{hmac.new(self._csrf_key, f'{body}.{who}'.encode(), hashlib.sha256).hexdigest()}"

    def csrf_ok(self, token: str, who: str) -> bool:
        parts = (token or "").split(".")
        if len(parts) != 3 or len(token) > 200:
            return False
        want = hmac.new(self._csrf_key, f"{parts[0]}.{parts[1]}.{who}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(want.encode(), parts[2].encode()):
            return False
        try:
            return int(parts[0]) > self.clock()
        except ValueError:
            return False


def sign_in_response(scope, to: str, auth: LiveAuth, status: int = 401, note: str = "", retry_after: float = 0.0) -> HTMLResponse:
    """T237: the sign-in form (a page opened without a session). T243 (C-26): the form's CSRF token checks itself (`LiveAuth.csrf_token`),
    no cookie. The key field posts in the body only."""
    csrf = auth.csrf_token(CAUTH.client_ip(Request(scope)))
    to = to if to in SIGN_IN_TARGETS else "dash"
    page = SIGN_IN_PAGE.format(note=f"<p class=note role=alert>{html.escape(note)}</p>" if note else "", action=LOGIN_PATH, csrf=csrf, to=to)
    headers = dict(NO_STORE)
    if retry_after > 0:
        headers["Retry-After"] = str(int(retry_after) + 1)
    return HTMLResponse(add_nonce(page, (scope.get("state") or {}).get("csp_nonce", "")), status_code=status, headers=headers)


class Guard:
    """T221: the access key check as a plain ASGI middleware (it was `@app.middleware("http")`, i.e. BaseHTTPMiddleware: a task, two memory
    streams and a body-iterating wrapper per request, each an event-loop turn and, under load, a GIL hand-off). Same behaviour: the favicon is
    204 without a key; no key -> 401 (the key page for /cam and /dash); `/api/frame.jpg?after=` answers 204 when nothing is newer; the
    asker's zone is set for the routes. T225: `auth` (LiveAuth) decides who is in. `on_post` is called after a POST was served."""

    def __init__(self, app, auth: LiveAuth, buffer, on_post=None, buffer_of=None) -> None:
        self.app, self.auth, self.buffer, self.on_post = app, auth, buffer, on_post
        self.buffer_of = buffer_of      # docs/MULTICAM_DESIGN.md step 7: `?cam=` -> that camera's buffer (None: an unknown slot)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":      # WebSockets check the key themselves (`admit`)
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path = scope["path"]
        if path == FAVICON_PATH:      # T186: the browser asks for it without the page's key (a 401 in the console); no data
            await Response(status_code=204)(scope, receive, send)
            return
        if path in (HANDOFF_PATH, LOGIN_PATH, PAIR_AUTH_PATH) and scope["method"] == "POST":      # T225 / T237 / T251: the token, key or code in the body is the credential
            await self.app(scope, receive, send)
            return
        if path == PAIR_PAGE_PATH and scope["method"] in ("GET", "HEAD"):      # T251 (C-81): the pairing page holds no data; its code signs in
            await self.app(scope, receive, send)
            return
        if path == HEALTH_PATH and scope["method"] in ("GET", "HEAD"):      # T266: readiness only, {"ready": true|false}, no other data
            await self.app(scope, receive, send)
            return
        if path.startswith(NT.ACK_PATH) and scope["method"] in ("GET", "HEAD", "POST"):      # item 4: the single-use signed token is the credential
            await self.app(scope, receive, send)
            return
        if not self.auth.ok(request):
            if request.headers.get("x-lv-key") is not None:
                wait = self.auth.limiter.retry_after(self.auth._who(request))
                if wait > 0:
                    await JSONResponse(
                        {"detail": "too many tries; try later"},
                        status_code=429,
                        headers={**NO_STORE, "Retry-After": str(int(wait) + 1)},
                    )(scope, receive, send)
                    return
            if scope["method"] in ("GET", "HEAD") and not path.startswith("/api/"):      # T237, T243 (C-24): any page, not only /cam and /dash
                resp: Response = sign_in_response(scope, "cam" if path == "/cam" else "dash", self.auth)
            else:
                resp = JSONResponse({"detail": "access key required"}, status_code=401)
            await resp(scope, receive, send)
            return
        if (
            scope["method"] in ("POST", "DELETE", "PUT", "PATCH")      # every state-changing method (DELETE /api/routines too)
            and request.headers.get("x-lv-key") is None
            and foreign_origin(request.headers.get("origin"), request.headers.get("host"))
        ):
            await JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)(scope, receive, send)
            return
        if path == "/api/frame.jpg" and "after" in request.query_params:      # T214: nothing newer than the page's frame: 204, no body
            try:
                after = float(request.query_params["after"])
            except ValueError:
                after = None
            buf = self.buffer if self.buffer_of is None else self.buffer_of(request.query_params.get("cam"))
            newest = buf.last_time() if buf is not None else None
            if after is not None and newest is not None and round(newest, 3) <= after + 1e-6:
                await Response(status_code=204, headers={**NO_STORE, "X-Frame-T": f"{newest:.3f}"})(scope, receive, send)
                return
        tz = request.headers.get(TZ_HEADER, "").strip()
        _ASKER_TZ.set(tz if len(tz) <= 64 and _TZ_NAME.match(tz) else None)      # T204: read by the routes of this request
        await self.app(scope, receive, send)
        if self.on_post is not None and scope["method"] == "POST":
            self.on_post()


class ChunkPump:
    """T219: one TTS stream's generator, used from worker threads. A cancelled request leaves its `next()` running in a thread;
    closing the generator at that moment raised "generator already executing". Every call takes one lock, so `close` waits for the
    `next` still running, and after a close `next` answers None."""

    def __init__(self, chunks) -> None:
        self.chunks = chunks
        self._lock = threading.Lock()
        self._closed = False

    def next(self):
        with self._lock:
            return None if self._closed else next(self.chunks, None)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self.chunks, "close", None)
            if close is not None:
                close()

    def close_later(self, aio) -> None:
        """From a cancelled coroutine: close in a worker thread (waits for a running `next`), without awaiting."""
        try:
            aio.run_in_executor(None, self.close)
        except RuntimeError:      # the executor is shut down (the server is stopping)
            self.close()


def _norm_words(text: str) -> str:
    """T237: lower case, words only: the transcript and the question the page submitted after it compare equal."""
    return " ".join(re.findall(r"[a-z0-9']+", str(text or "").lower()))


def missing_person_error(text: str, bound, selected: str | None = None) -> str | None:
    """T191: an instruction that names a person ("P1: opens the door", "Watch P1 for walking.") while that label is not bound to
    anyone -> the sentence shown and spoken on both pages; None when it names nobody or the person exists. `bound`: the labels
    that have a person now; `selected`: the most recent one (for "the selected person")."""
    try:
        scope, _ = F.split_scope(text, selected)
    except F.FocusError:
        return "No person selected. Tap a person first."
    if scope != F.EVERYONE and scope not in bound:
        return f"No {scope} selected. Tap a person first."
    return None


class PersonLabels:
    """T192: ONE label space for people. The server names every tracked person P1, P2, ... in the order they first appear in a
    session (a number is never given twice); the dashboard (boxes, chips), alerts, spoken text, history and the instruction
    parser all use these names. A selected person keeps their name (`install` makes the selection take it instead of the next free
    P1..P4), also after a relink or "P1 back?" (the new track adopts the bound label). Raw tracker ids stay internal: the pages
    show `label` only.

    T203: with a re-identification embedder (`embedder`, an OSNet `reid.ReidEmbedder` or a stand-in) the names come from
    `reid.StableLabels` first: a person who leaves and returns, or whose track is lost for a moment, gets the old label back;
    a track it has not decided on yet (a second or so, at most `LABEL_GIVE_UP_S`) has no label. `of_track` is then the same dict
    as `stable.of_track`, so every reader (boxes, alerts, speech, captions) sees one name. Without an embedder, or without a
    tracker, the T192 rule above applies unchanged."""

    def __init__(self, loop, embedder=None, faces=None) -> None:
        self.loop = loop
        self.seen_t = -math.inf
        self._lock = threading.RLock()
        tracks = getattr(loop, "tracks", None)
        self.stable = None
        self.faces = faces if (embedder is not None and tracks is not None) else None      # T229: the face memory adds to the stable labels
        if embedder is not None and tracks is not None:
            from secondlook.watch.reid import StableLabels
            self.stable = StableLabels(tracks, embedder, faces=self.faces)
            # T214: a selected person's number is not reused; nor a followed one's (a follow outlives the selection: out of view)
            self.stable.reserved = lambda: set(getattr(self.people, "bound", None) or ()) | {
                k for k in (getattr(self.loop, "following", None) or ()) if not k.startswith("look:")}
        self.of_track: dict[int, str] = self.stable.of_track if self.stable is not None else {}
        self.view: Mapping[int, str] = MappingProxyType({})      # T267 (C3): the names `observe` published last
        self.next_no = 1

    def start(self) -> PersonLabels:
        """Run the stable labels' thread (a no-op in the T192 mode)."""
        if self.stable is not None and not self.stable.thread.is_alive():
            if self.faces is not None:
                self.faces.start()
            self.stable.start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        if self.stable is not None:
            self.stable.stop(timeout)
        if self.faces is not None:
            self.faces.stop(timeout)

    @property
    def people(self):
        return getattr(self.loop, "focus", None)

    def _new(self) -> str:
        if self.stable is not None:
            return self.stable.new_label()      # T214: the smallest number nobody seen within the window uses
        label = f"P{self.next_no}"
        self.next_no += 1
        return label

    def _adopt(self, tid: int, label: str) -> None:
        if self.stable is not None:
            if self.of_track.get(tid) != label:
                self.stable.adopt(tid, label)
            return
        self.of_track[tid] = label
        if label[1:].isdigit():
            self.next_no = max(self.next_no, int(label[1:]) + 1)

    def observe(self, block: bool = True) -> bool:
        """Read the tracker's newest results: new people get the next number (oldest result first, lowest tracker id first); a
        track a selected person was moved to takes that person's label. T267 (C3, W39-W40): `block=False` (the readers: state,
        status, overlay, tracks relay) never waits: when another thread holds this lock (a reset, a selection) or the stable labels'
        lock (held across the OSNet embedding), it does nothing and returns False; the names then come from `names()`."""
        tracks = getattr(self.loop, "tracks", None)
        if tracks is None:
            return True
        if not self._lock.acquire(blocking=block):
            return False
        try:
            people = self.people
            bound = dict(people.bound) if people is not None else {}
            todo = [(tid, lb) for lb, tid in bound.items() if tid >= 0]
            if self.stable is not None and not block and any(self.of_track.get(tid) != lb for tid, lb in todo):
                slock = getattr(self.stable, "_lock", None)
                if slock is not None and not slock.acquire(blocking=False):
                    return False
                try:      # held (re-entrant): `adopt` takes it again without waiting
                    for tid, lb in todo:
                        self._adopt(tid, lb)
                finally:
                    if slock is not None:
                        slock.release()
            else:
                for tid, lb in todo:
                    self._adopt(tid, lb)
            if self.stable is not None:      # T203: the other people are named by the stable labels' own thread
                return True
            try:
                trail = tracks.trail_since(self.seen_t)
            except AttributeError:
                latest = tracks.latest()
                trail = [(latest.get("t", 0.0), latest.get("persons", []))]
            for t, persons in trail:
                for p in sorted(persons, key=lambda q: q["id"]):
                    if p["id"] not in self.of_track:
                        self.of_track[p["id"]] = self._new()
                self.seen_t = max(self.seen_t, t)
            return True
        finally:
            self.view = MappingProxyType(dict(self.of_track))      # T267 (C3): the names as of this step
            self._lock.release()

    def names(self) -> Mapping[int, str]:
        """T267 (C3): tracker id -> label, taken without a lock: a copy of the table (one C-level copy: no thread switch inside it), else
        the view the last `observe` published."""
        try:
            return dict(self.of_track)
        except RuntimeError:      # changed during the copy
            return self.view

    def name(self, tid) -> str | None:
        return self.names().get(tid) if tid is not None else None

    def visible(self) -> dict[str, int]:
        """label -> tracker id of the people in the newest tracker result."""
        tracks = getattr(self.loop, "tracks", None)
        if tracks is None:
            return {}
        self.observe()
        with self._lock:
            return {self.of_track[p["id"]]: p["id"] for p in tracks.latest().get("persons", []) if p["id"] in self.of_track}

    def annotate(self, tracks: dict | None) -> dict | None:
        """A copy of a tracker result whose persons carry their `label`. T267 (C3): a reader: never waits (`observe(block=False)`,
        `names()`)."""
        if not tracks or "persons" not in tracks:
            return tracks
        self.observe(block=False)
        names = self.names()
        return {**tracks, "persons": [{**p, "label": names.get(p["id"])} for p in tracks["persons"]]}

    def install(self) -> None:
        """Make `focus.SessionPeople` bind a selected person under their name here (not P1..P4 in the order of selection)."""
        people = self.people
        if people is None or getattr(people, "_labels_installed", False) or not hasattr(people, "_bind"):
            return
        original = people._bind

        def bind(track_id: int, label: str | None = None, seed: tuple | None = None) -> str:
            with people._lock:
                if label is None and not any(tid == track_id != F.NO_TRACK for tid in people.bound.values()):
                    if len(people.bound) >= F.MAX_PEOPLE:
                        raise F.FocusError(f"at most {F.MAX_PEOPLE} people can be selected at once; remove one first")
                    self.observe()
                    with self._lock:
                        label = None if track_id == F.NO_TRACK else self.of_track.get(track_id)
                        if label is None and track_id != F.NO_TRACK and self.stable is not None:
                            label = self.stable.claim(track_id)      # a returning person not decided yet: their old label
                        if label is None:      # a person pointed at before the tracker listed them (or labelled them yet)
                            label = self._new()
                            if track_id != F.NO_TRACK:
                                self._adopt(track_id, label)
                    people.bound[label] = F.NO_TRACK      # a free slot of that name for the original to fill
                return original(track_id, label, seed)

        people._bind = bind
        if self.stable is not None:
            people.appearance = self.stable.appearance
        people.label_names = self.names
        people._labels_installed = True


class BadMessage(ValueError):
    """A phone message that does not follow the design's formats."""


def _number(v, name: str, lo: float = -math.inf) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < lo:
        raise BadMessage(f"{name} must be a finite number")
    return float(v)


MAX_FRAME_PIXELS = 4096 * 4096      # T336 (F29 C5a): 16 MP camera-sized cap
_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})


def _jpeg_sof_size(jpeg: bytes) -> tuple[int, int]:
    """Read (width, height) from the JPEG SOF marker without decoding. Raises BadMessage."""
    n = len(jpeg)
    i = 2
    while i < n:
        while i < n and jpeg[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = jpeg[i]
        i += 1
        if marker == 0x00 or marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue
        if marker in (0xD9, 0xDA):
            break
        if i + 2 > n:
            raise BadMessage("truncated JPEG segment")
        (seg_len,) = struct.unpack(">H", jpeg[i:i + 2])
        if seg_len < 2 or i + seg_len > n:
            raise BadMessage("invalid JPEG segment length")
        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 7:
                raise BadMessage("truncated JPEG SOF")
            h, w = struct.unpack(">HH", jpeg[i + 3:i + 7])
            return w, h
        i += seg_len
    raise BadMessage("JPEG missing frame size")


def parse_frame_message(data: bytes) -> tuple[dict, bytes]:
    """4-byte big-endian header length N, N bytes of UTF-8 JSON {"type":"frame","seq","t_capture_ms","w","h"}, then the
    JPEG. -> (header, jpeg). Raises BadMessage."""
    if len(data) < 4:
        raise BadMessage("frame message shorter than its length prefix")
    (n,) = struct.unpack(">I", data[:4])
    if n == 0 or n > MAX_HEADER_BYTES:
        raise BadMessage(f"header length {n} out of range (1..{MAX_HEADER_BYTES})")
    if len(data) < 4 + n:
        raise BadMessage("frame message shorter than its header")
    try:
        hdr = json.loads(data[4:4 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadMessage("header is not UTF-8 JSON") from e
    if not isinstance(hdr, dict) or hdr.get("type") != "frame":
        raise BadMessage('header type must be "frame"')
    seq = hdr.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise BadMessage("seq must be a non-negative integer")
    hdr["t_capture_ms"] = _number(hdr.get("t_capture_ms"), "t_capture_ms")
    if hdr.get("t_wall_ms") is not None:      # T232: the capture time on the page's wall clock (optional; passed to the viewers)
        hdr["t_wall_ms"] = _number(hdr["t_wall_ms"], "t_wall_ms")
    for k in ("w", "h"):
        v = hdr.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or not 0 < v <= 16384:
            raise BadMessage(f"{k} must be an integer in 1..16384")
    if hdr["w"] * hdr["h"] > MAX_FRAME_PIXELS:
        raise BadMessage("frame exceeds pixel cap")
    jpeg = data[4 + n:]
    if not jpeg or len(jpeg) > MAX_JPEG_BYTES:
        raise BadMessage("JPEG missing or too large")
    if jpeg[:2] != b"\xff\xd8":
        raise BadMessage("payload is not a JPEG")
    sof_w, sof_h = _jpeg_sof_size(jpeg)
    if sof_w <= 0 or sof_h <= 0 or sof_w * sof_h > MAX_FRAME_PIXELS:
        raise BadMessage("JPEG exceeds pixel cap")
    if (sof_w, sof_h) != (hdr["w"], hdr["h"]):
        raise BadMessage("JPEG size does not match header")
    return hdr, jpeg


def parse_text_message(text: str) -> dict:
    """The phone's text messages: {"type":"hello",...} and {"type":"ping","t_ms":float,["rtt_ms":float]}. Raises BadMessage."""
    try:
        msg = json.loads(text)
    except ValueError as e:
        raise BadMessage("text message is not JSON") from e
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise BadMessage("text message needs a string type")
    if msg["type"] == "ping":
        msg["t_ms"] = _number(msg.get("t_ms"), "t_ms")
        if msg.get("rtt_ms") is not None:
            msg["rtt_ms"] = _number(msg["rtt_ms"], "rtt_ms", 0.0)
    elif msg["type"] == "hello":
        if not isinstance(msg.get("device", ""), str):
            raise BadMessage("device must be a string")
        cam_id = msg.get("cam_id")      # T214: the page's own id (sessionStorage), the same after a reconnect
        if cam_id is not None and not (isinstance(cam_id, str) and CAM_ID_RE.match(cam_id)):
            raise BadMessage("cam_id must be 1-64 letters, digits, - or _")
    elif msg["type"] in ("use", "overlay_sub", "lens"):      # T207: a standby camera page asks to become the active one; T228: "Show how it works" on/off; T243 (C-22): the lens changed
        pass
    elif msg["type"] == "sound":      # T243 (C-32): {"type":"sound","locked":bool}: the page cannot play sound yet (no tap), or can again
        if not isinstance(msg.get("locked"), bool):
            raise BadMessage("locked must be true or false")
    elif msg["type"] == "alert_seen":      # latency study L1: when the page received, showed and sounded an alert (LatencyBook.on_seen)
        if not isinstance(msg.get("id"), str):
            raise BadMessage("id must be a string")
    elif msg["type"] == "paused":      # T232 (B7): the page was hidden (camera released) or is visible again; it was answered with an error
        if not isinstance(msg.get("paused"), bool):
            raise BadMessage("paused must be true or false")
    else:
        raise BadMessage(f"unknown message type {msg['type']!r}")
    return msg


def frame_ack(ack_each: bool, frames: int, seq: int, arrived: bool) -> dict | None:
    """The {"type":"ack","seq"} a camera frame is answered with, or None. T278: a page that asked for one per frame (`ack_each`, its hello)
    gets it as the frame arrives (`arrived`, before the frame is used or dropped: the page counts its frames in flight and their round trip
    from these); otherwise every ACK_EVERY-th frame used (`frames`, counted after it was used; `arrived` False)."""
    if ack_each:
        return {"type": "ack", "seq": seq} if arrived else None
    return {"type": "ack", "seq": seq} if not arrived and frames % ACK_EVERY == 0 else None


def is_speech(data: bytes) -> bool:
    """T187: a binary message is a speech message, not a frame, when its JSON header says so (the header follows the 4-byte length;
    a frame's header never contains the word). `speech.parse_speech_message` then checks it properly."""
    if len(data) < 4:
        return False
    (n,) = struct.unpack(">I", data[:4])
    return 0 < n <= speech.MAX_HEADER_BYTES and b'"speech"' in data[4:4 + n]


def prestart_executor(pool: ThreadPoolExecutor, n: int, timeout_s: float = 5.0) -> None:
    """T243 (C-23): start all `n` threads of `pool` now (a ThreadPoolExecutor never drops one), so no request later waits for a thread to
    start on the event loop. Each of `n` tasks waits until all have started: every submit then needs a new thread."""
    gate = threading.Barrier(n + 1, timeout=timeout_s)

    def wait() -> None:
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            pass
    for _ in range(n):
        pool.submit(wait)
    try:
        gate.wait()
    except threading.BrokenBarrierError:
        print("[lv-live] executor: not every worker thread started in time", flush=True)


def static_files(root: pathlib.Path = STATIC) -> dict[str, tuple[bytes, str]]:
    """T243 (C-23): every file under static/ (relative path -> (bytes, media type)), read once at start-up. The routes serve them from
    memory on the event loop; a name not in the dict is not served (no path is built from the request)."""
    import mimetypes
    out: dict[str, tuple[bytes, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            kind = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            out[p.relative_to(root).as_posix()] = (p.read_bytes(), "text/javascript" if p.suffix == ".js" else kind)
    return out


def key_ok(key: str, given: str | None) -> bool:
    return bool(given) and hmac.compare_digest(key.encode(), given.encode())


class Encoded:
    """T214: a message that goes to several sockets, encoded to JSON once (the first writer that needs it)."""

    def __init__(self, msg: dict) -> None:
        self.msg = msg
        self.type = msg.get("type")
        self._text: str | None = None

    def text(self) -> str:
        if self._text is None:
            self._text = json.dumps(jsonable_encoder(self.msg))
        return self._text


def _is_transcript(m) -> bool:
    return isinstance(m, dict) and m.get("type") == "transcript"


RX_MONO = "_rx_mono"      # T279: a reply's arrival on the server's monotonic clock (s); kept off the wire


class PttYield:
    """T279: who holds push-to-talk on a dashboard (its {"type":"ptt","on"} on /ws/events, from the press until its reply arrived), and the
    message for the cameras when that changes: {"type":"yield","on","ms"} (capture.js: the sender drops to its lowest level with one frame
    in flight, at most `ms`). A holder ends with its "ptt" off, its reply written, its socket's close, or PTT_YIELD_MAX_S. Older camera
    pages ignore the message; older dashboards never send "ptt" (nothing yields, as before)."""

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.holders: dict[str, float] = {}      # a dashboard socket's id -> when its hold expires
        self.on = False
        self.changes = 0

    def set(self, key: str, on: bool) -> dict | None:
        """-> the message for the cameras when the yield starts or ends (None when it does not change)."""
        now = self.clock()
        if on:
            self.holders[key] = now + PTT_YIELD_MAX_S
        else:
            self.holders.pop(key, None)
        self.holders = {k: t for k, t in self.holders.items() if t > now}
        if bool(self.holders) == self.on:
            return None
        self.on = bool(self.holders)
        self.changes += 1
        return self.message()

    def message(self) -> dict:
        left = max(self.holders.values(), default=self.clock()) - self.clock()
        return {"type": "yield", "on": self.on, "ms": round(max(0.0, left) * 1000.0) if self.on else 0}


def stamp_reply(msg: dict, mono: float | None = None, wall_ms: float | None = None) -> dict:
    """T279: the transcript as it is written to the socket: with t_tx_ms (server wall ms now) and srv_ms (its speech message's arrival ->
    now, monotonic) when it carries RX_MONO, without that key. A message without it is returned as it is (an older reply, a test's)."""
    if RX_MONO not in msg:
        return msg
    mono = time.monotonic() if mono is None else mono
    out = {k: v for k, v in msg.items() if k != RX_MONO}
    out["t_tx_ms"] = round(time.time() * 1000.0 if wall_ms is None else wall_ms, 1)
    out["srv_ms"] = round((mono - msg[RX_MONO]) * 1000.0, 1)
    return out


def pong(msg: dict) -> dict:
    """T280: the answer to a dashboard's {"type":"ping","t_ms"} on /ws/events (the camera socket's pong without the clock sync): any message
    tells the page the socket is alive; t_ms is echoed when it is a number."""
    t = msg.get("t_ms")
    ok = isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t)
    return {"type": "pong", "t_ms": t if ok else None, "server_ms": round(time.time() * 1000.0, 1)}


class Conn:
    """One WebSocket and its outgoing queue; a single writer task sends, so messages never interleave. T214: the newest `state` message
    sits in one slot that is overwritten (a slow socket gets the latest state, never a backlog of them); every other message is queued
    and, when the queue is full, a droppable one (not in KEEP_TYPES) goes first, so an alert is never lost to state traffic."""

    def __init__(self, ws: WebSocket, kind: str) -> None:
        self.ws, self.kind = ws, kind
        self.out: collections.deque = collections.deque()
        self.prio: collections.deque = collections.deque()      # T337: priority lane for pong and ack
        self.state_msg: dict | Encoded | None = None
        self.overlay_msg: dict | Encoded | None = None      # T228: like `state_msg`, the newest overlay replaces an older unsent one
        self.overlay_seen = False
        self.wake = asyncio.Event()
        self.cam_id: str | None = None      # T214: the camera page's own id, from its hello
        self.born = time.monotonic()
        self.device: str | None = None
        self.paused = False      # T232: a camera page that is hidden (its {"type":"paused"} message)
        self.frames = 0
        self.id = uuid.uuid4().hex[:8]      # T207: a camera page's id (the dashboards name it in commands)
        self.arrivals: collections.deque = collections.deque(maxlen=64)      # T207: monotonic times of the frames that arrived
        self.last_standby = -math.inf
        self.touched = self.born      # T243 (C-32): the last message the page sent (the dashboard used last speaks when no camera does)
        self.sound_locked = False      # T243 (C-32): the page said its sound is locked (no tap yet): another page speaks
        self.bad_out = 0      # T243 (C-27): messages that could not be encoded and were skipped
        self.hello_seen = False      # T243 (C-19): its hello (with the cam_id) arrived
        self.reset_pending = False      # T243 (C-19): it became the active camera before its hello: the reset is decided at the hello
        self.prev_cam: tuple | None = None      # the last active camera when it became active (for that decision)
        self.session_key: str | None = None      # T276: a hash of the dashboard's session cookie (never the cookie, never logged)
        self.closed = False      # T276: the socket has ended (set when its receive loop ends, or a send failed)
        self.on_lost = None      # T276: called with a transcript message the writer could not send (the socket had closed)
        self.ack_each = False      # T278: the camera page asked for an ack of every frame (ack_each in its hello), see `frame_ack`
        self.slow_sends = 0      # T280: sends that took over SLOW_SEND_S
        self.slot: CamSlot | None = None      # docs/MULTICAM_DESIGN.md step 6: the camera slot of a camera page (None: not given one yet)
        self.waiting = False      # step 6: several cameras, every slot taken: it stands by until one is free
        self.overlay_slot: CamSlot | None = None      # step 6: the slot whose overlay a page switched on

    def note_frame(self) -> None:
        self.arrivals.append(time.monotonic())

    def fps(self) -> float:
        now = time.monotonic()
        return round(sum(1 for t in list(self.arrivals) if now - t <= CAM_FPS_WINDOW_S) / CAM_FPS_WINDOW_S, 1)

    def frame_age_s(self) -> float | None:
        return round(time.monotonic() - self.arrivals[-1], 2) if self.arrivals else None

    def last_frame_t(self) -> float:
        return self.arrivals[-1] if self.arrivals else self.born

    def send(self, msg: dict | Encoded) -> None:
        kind = msg.type if isinstance(msg, Encoded) else msg.get("type")
        if kind == "state":
            self.state_msg = msg
        elif kind == "overlay":
            self.overlay_msg = msg
        elif kind in PRIORITY_TYPES:
            self.prio.append(msg)
        else:
            if len(self.out) >= MAX_OUT:      # a stuck client loses its droppable messages first, never blocks the others
                drop = next((i for i, m in enumerate(self.out) if (m.type if isinstance(m, Encoded) else m.get("type")) not in KEEP_TYPES), 0)
                del self.out[drop]
            self.out.append(msg)
        self.wake.set()

    @staticmethod
    def _text(msg: dict | Encoded) -> str:
        if isinstance(msg, Encoded):
            return msg.text()
        if msg.get("type") in PRIORITY_TYPES:
            return json.dumps(msg)
        return json.dumps(jsonable_encoder(msg))

    def _encode(self, msg: dict | Encoded) -> str | None:
        """T243 (C-27): a message that cannot be turned into JSON is skipped and logged (the first, then every 100th); the writer goes on."""
        try:
            return self._text(msg)
        except Exception as e:  # noqa: BLE001 - one bad message must not end the socket
            self.bad_out += 1
            if self.bad_out == 1 or self.bad_out % 100 == 0:
                kind = msg.type if isinstance(msg, Encoded) else msg.get("type")
                inner = (msg.msg if isinstance(msg, Encoded) else msg).get("event")
                sub = inner.get("type") if isinstance(inner, dict) else None
                print(f"[lv-live] {self.kind} socket: a {kind}{'/' + str(sub) if sub else ''} message could not be encoded "
                      f"({type(e).__name__}; {self.bad_out} so far); skipped", flush=True)
            return None

    async def _send(self, text: str, msg: dict | Encoded) -> None:
        """T280: one send, timed: a send that takes over SLOW_SEND_S (the downlink stalled: the socket's buffers are full) is logged in one
        line with the message's type, the time and the queue behind it; never its content."""
        t0 = time.monotonic()
        await self.ws.send_text(text)
        ms = (time.monotonic() - t0) * 1000.0
        if ms > SLOW_SEND_S * 1000.0:
            self.slow_sends += 1
            kind = msg.type if isinstance(msg, Encoded) else msg.get("type")
            print(f"[lv-live] {self.kind} socket: slow send: {kind} took {ms:.0f} ms, {len(self.out)} queued", flush=True)

    async def _drain_prio(self) -> None:
        while self.prio:
            m = self.prio.popleft()
            text = self._encode(m)
            if text is not None:
                await self._send(text, m)

    async def writer(self) -> None:
        msg = None
        try:
            while True:
                await self.wake.wait()
                self.wake.clear()
                await self._drain_prio()
                while self.out:
                    msg = self.out.popleft()
                    text = self._encode(stamp_reply(msg) if _is_transcript(msg) else msg)      # T279: the reply's server times
                    if text is not None:
                        await self._send(text, msg)
                    msg = None
                    await self._drain_prio()
                for slot in ("state_msg", "overlay_msg"):
                    await self._drain_prio()
                    m = getattr(self, slot)
                    setattr(self, slot, None)
                    text = self._encode(m) if m is not None else None
                    if text is not None:
                        await self._send(text, m)
        except Exception:  # noqa: BLE001 - a send failed: the socket is gone; the receive loop ends the connection
            self.closed = True
            if self.on_lost is not None:      # T276: a transcript that did not leave is kept for the session's next socket
                for m in ([msg] if _is_transcript(msg) else []) + self.lost_transcripts():
                    self.on_lost(self, m)

    def lost_transcripts(self) -> list[dict]:
        """T276: the transcript messages still queued (the socket ended before the writer sent them), taken out of the queue."""
        lost = [m for m in self.out if _is_transcript(m)]
        if lost:
            self.out = collections.deque(m for m in self.out if not _is_transcript(m))
        return lost

    async def close(self, code: int) -> None:
        try:
            await self.ws.close(code=code)
        except Exception:  # noqa: BLE001, S110 - already closed
            pass


class Viewer:
    """T232: one `/ws/video` socket. `slot` holds the newest frame message not sent yet: a newer frame replaces it (counted in `skipped`), so a
    slow viewer drops frames and never queues them. At most VIDEO_INFLIGHT frames are sent and not acknowledged ({"type":"vack"} from the page):
    the network buffers stay short, so the picture lags the camera by that many frames at most, not by a TCP backlog. A page that stops
    acknowledging (an old page, a lost ack) is given new credit after VIDEO_ACK_TIMEOUT_S.
    T278: frames alone did not bound the time: 8 frames of 40 KB are 2.6 s on a 1 Mbit/s link. Beyond VIDEO_MIN_INFLIGHT, a frame is sent
    only while the bytes in flight are under the acknowledged byte rate x (the path's round trip + VIDEO_CREDIT_S) (`credit_bytes`), so the
    queue in the network drains in about VIDEO_CREDIT_S whatever the link carries. `clock` is the writer's clock (a test passes its own)."""

    def __init__(self, ws, clock=time.monotonic) -> None:
        self.ws = ws
        self.clock = clock
        self.slot: bytes | None = None
        self.tracks: str | None = None      # T243 (C-76): the newest {"type":"tracks"} message not sent yet (a newer one replaces it)
        self.paused = False      # T243 (C-86): the page is hidden or not on Live ({"type":"vpause","on":true}): no frames, no tracks
        self.inflight = 0
        self.flying: collections.deque = collections.deque()      # T278: (bytes, send clock) of each frame in flight, oldest first
        self.rtts: collections.deque = collections.deque()      # T278: (clock, round trip) with increasing round trips: the window's minimum first
        self.acks: collections.deque = collections.deque()      # T278: (clock, bytes) of the acks of the last VIDEO_RATE_WINDOW_S
        self.rate: float | None = None      # T278: the acknowledged bytes a second (kept while fewer than VIDEO_RATE_MIN_ACKS are in the window)
        self.sent = self.skipped = self.acked = 0
        self.held = 0      # T278: times a frame waited for the time credit (the frame count allowed it)
        self.last_send = self.last_ack = -math.inf
        self.sends: collections.deque = collections.deque(maxlen=256)      # T238: clock time of every frame sent (the shown rate)
        self.wake = asyncio.Event()

    def offer(self, msg: bytes) -> None:
        if self.paused:
            return
        if self.slot is not None:
            self.skipped += 1
        self.slot = msg
        self.wake.set()

    def offer_tracks(self, text: str) -> None:
        if not self.paused:
            self.tracks = text
            self.wake.set()

    def pause(self, on: bool) -> None:
        self.paused = bool(on)
        if self.paused:
            self.slot = self.tracks = None

    def ack(self) -> None:
        self.acked += 1
        self.inflight = max(0, self.inflight - 1)
        now = self.last_ack = self.clock()
        if self.flying:      # T278: the acks come in order (one socket); the acknowledged bytes make the rate, its send time the round trip
            size, sent_at = self.flying.popleft()
            self.acks.append((now, size))
            rtt = now - sent_at
            while self.rtts and self.rtts[-1][1] >= rtt:
                self.rtts.pop()
            self.rtts.append((now, rtt))
        while self.acks and self.acks[0][0] < now - VIDEO_RATE_WINDOW_S:
            self.acks.popleft()
        while self.rtts and self.rtts[0][0] < now - VIDEO_RTT_WINDOW_S:
            self.rtts.popleft()
        if len(self.acks) >= VIDEO_RATE_MIN_ACKS:      # the bytes after the first ack over the time since it
            self.rate = sum(b for _, b in itertools.islice(self.acks, 1, None)) / max(self.acks[-1][0] - self.acks[0][0], 1e-3)
        self.wake.set()

    def base_rtt(self) -> float:
        """T278: the shortest ack round trip of the last VIDEO_RTT_WINDOW_S (s); 0 before any."""
        return self.rtts[0][1] if self.rtts else 0.0

    def credit_bytes(self) -> float | None:
        """T278: the bytes that may be in flight: the acknowledged rate over the path's round trip + VIDEO_CREDIT_S; None before the rate
        was measured."""
        return None if self.rate is None else self.rate * (VIDEO_CREDIT_S + self.base_rtt())

    def may_send(self) -> bool:
        """T278: at most VIDEO_INFLIGHT frames; beyond VIDEO_MIN_INFLIGHT only while the bytes in flight are under the time credit."""
        if self.inflight >= VIDEO_INFLIGHT:
            return False
        credit = self.credit_bytes()
        return credit is None or self.inflight < VIDEO_MIN_INFLIGHT or sum(b for b, _ in self.flying) < credit

    async def writer(self, clock=None) -> None:
        if clock is not None:
            self.clock = clock      # the acks are timed on the same clock
        clock = self.clock
        try:
            while True:
                try:
                    await asyncio.wait_for(self.wake.wait(), VIDEO_ACK_TIMEOUT_S)
                except TimeoutError:
                    pass
                self.wake.clear()
                tr, self.tracks = self.tracks, None
                if tr is not None:      # T243 (C-76): the boxes, small and without credit; they follow the frame they belong to (`t`)
                    await self.ws.send_text(tr)
                if self.inflight > 0 and clock() - max(self.last_send, self.last_ack) > VIDEO_ACK_TIMEOUT_S and not self.may_send():
                    self.inflight = 0      # the acks stopped: start again rather than freeze the picture
                    self.flying.clear()
                if self.slot is None:
                    continue
                if not self.may_send():
                    if self.inflight < VIDEO_INFLIGHT:
                        self.held += 1
                    continue
                msg, self.slot = self.slot, None
                self.inflight += 1
                self.flying.append((len(msg), clock()))
                self.sent += 1
                self.last_send = clock()
                self.sends.append(self.last_send)
                await self.ws.send_bytes(msg)
        except Exception:  # noqa: BLE001, S110 - the socket is gone; the receive loop ends the connection
            pass


def masked_jpeg(jpeg: bytes, zones: list) -> bytes | None:
    """Item 9: the camera JPEG for the viewers with the privacy masks painted over (decoded, painted, encoded again); the JPEG itself when
    there is no `ignore` zone; None when it cannot be decoded (nothing unmasked is sent then)."""
    if not any(getattr(z, "kind", "") == "ignore" for z in zones or ()):
        return jpeg
    import cv2
    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", ZN.paint_masks(bgr, zones), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else None


class VideoRelay:
    """T232: the active camera's frames to every viewer (the dashboards, on a computer or a phone) the moment they arrive, decoupled from
    inference (which keeps reading the 4 fps buffer of `Ingest`). The camera's JPEG is forwarded as it came: no decode, no re-encode. A
    viewer message has the camera's layout: 4-byte big-endian header length, JSON {"type":"frame","seq","t","w","h","t_capture_ms",
    ["t_wall_ms"]}, the JPEG; `t` is the frame's time on the server clock (the buffer's timeline: the overlay of T228 uses it). Event-loop
    thread only."""

    def __init__(self) -> None:
        self.viewers: set[Viewer] = set()
        self.latest: bytes | None = None
        self.received = 0

    @staticmethod
    def message(hdr: dict, jpeg: bytes, t: float) -> bytes:
        head = {"type": "frame", "seq": hdr["seq"], "t": round(t, 3), "w": hdr["w"], "h": hdr["h"], "t_capture_ms": hdr["t_capture_ms"]}
        if hdr.get("t_wall_ms") is not None:
            head["t_wall_ms"] = hdr["t_wall_ms"]
        h = json.dumps(head).encode()
        return b"".join((struct.pack(">I", len(h)), h, jpeg))

    def publish(self, hdr: dict, jpeg: bytes, t: float) -> None:
        msg = self.latest = self.message(hdr, jpeg, t)
        self.received += 1
        for v in list(self.viewers):
            v.offer(msg)

    def clear(self) -> None:
        """The active camera changed or left: a new viewer must not get the old camera's last frame."""
        self.latest = None

    def add(self, v: Viewer) -> None:
        self.viewers.add(v)
        if self.latest is not None:
            v.offer(self.latest)

    def publish_tracks(self, text: str) -> None:
        """T243 (C-76): a tracker result ({"type":"tracks","t","persons"}, already JSON) to every viewer."""
        for v in list(self.viewers):
            v.offer_tracks(text)

    def pause(self, v: Viewer, on: bool) -> None:
        """T243 (C-86): a viewer that is not shown gets nothing; when shown again it gets the newest frame at once."""
        v.pause(on)
        if not on and self.latest is not None:
            v.offer(self.latest)

    def counts(self) -> dict:
        return {"received": self.received, "viewers": len(self.viewers), "sent": sum(v.sent for v in self.viewers),
                "skipped": sum(v.skipped for v in self.viewers)}

    def fps(self, window_s: float = 3.0, clock=time.monotonic) -> float:
        """T238: frames per second sent to the viewer that got the most over the last `window_s` seconds (any thread)."""
        now = clock()
        return max((sum(1 for t in list(v.sends) if now - t <= window_s) for v in list(self.viewers)), default=0) / window_s


async def serve_viewer(ws: WebSocket, relay: VideoRelay) -> None:
    """T232: an accepted `/ws/video` socket until it closes: frames out (Viewer.writer), {"type":"vack"} in. Shared by the live server and
    scripts/dash_mock_server.py."""
    v = Viewer(ws)
    relay.add(v)
    task = asyncio.create_task(v.writer())
    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("text") and '"vack"' in m["text"]:
                v.ack()
            elif m.get("text") and '"vpause"' in m["text"]:      # T243 (C-86): {"type":"vpause","on":bool}
                try:
                    msg = json.loads(m["text"])
                except ValueError:
                    continue
                if isinstance(msg, dict) and msg.get("type") == "vpause" and isinstance(msg.get("on"), bool):
                    relay.pause(v, msg["on"])
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()
        relay.viewers.discard(v)


def thread_cpu() -> dict[int, tuple[int, str]]:
    """T223: native thread id -> (CPU clock ticks used so far, the thread's name in the kernel) for every thread of this process, from
    /proc (Linux); {} elsewhere. Python threads and the native ones (vLLM, torch, OpenMP) alike."""
    out: dict[int, tuple[int, str]] = {}
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/stat") as f:
                s = f.read()
            rest = s[s.rindex(")") + 2:].split()      # field 3 (the state) is rest[0]; utime and stime are fields 14 and 15
            out[int(tid)] = (int(rest[11]) + int(rest[12]), s[s.index("(") + 1:s.rindex(")")])
        except (OSError, ValueError, IndexError):      # the thread ended meanwhile
            continue
    return out


class GcPauses:
    """T223: the length of every garbage collection, from `gc.callbacks`. A full collection of a big heap (torch, vLLM, the stores) holds the
    GIL for its whole length: every thread stops, the event loop included, whichever thread triggered it. A pause above `log_s` is printed at
    once; `recent(within_s)` gives the newest ones for the watchdog's report."""

    def __init__(self, log_s: float = 0.05, log=print, clock=time.monotonic) -> None:
        self.log_s, self.log, self.clock = log_s, log, clock
        self.pauses: collections.deque = collections.deque(maxlen=32)      # (end time, generation, seconds, collected)
        self._t0: float | None = None
        self.installed = False

    def install(self) -> GcPauses:
        import gc
        if not self.installed:
            gc.callbacks.append(self.callback)
            self.installed = True
        return self

    def uninstall(self) -> None:
        import gc
        if self.installed and self.callback in gc.callbacks:
            gc.callbacks.remove(self.callback)
        self.installed = False

    def callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = self.clock()
            return
        t0, self._t0 = self._t0, None
        if t0 is None:
            return
        now = self.clock()
        self.pauses.append((now, info.get("generation"), now - t0, info.get("collected")))
        if now - t0 > self.log_s:
            self.log(f"[lv-live] gc: generation {info.get('generation')} took {(now - t0) * 1000:.0f} ms (collected {info.get('collected')}, "
                     f"threads: {threading.active_count()})", flush=True)

    def recent(self, within_s: float = 2.0) -> list[tuple[float, int, float, int]]:
        now = self.clock()
        return [p for p in list(self.pauses) if now - p[0] <= within_s and p[2] >= 0.01]


GC_PAUSES = GcPauses()      # the one the server installs (a collector callback is process-wide: one is enough, however many `Live` there are)


def freeze_gc() -> None:
    """T223: once, after start-up: collect, then move everything alive (the models, the engines, the stores) out of the collector's sight. Later
    full collections then walk only what the server makes afterwards: they were the one thing that stops every thread for hundreds of ms."""
    import gc
    gc.collect()
    gc.freeze()


class LoopWatchdog:
    """T220 (M145: one event-loop lag of 490 ms, found only after the fact): a thread asks the event loop for a heartbeat every
    `period_s`; when the loop has not answered for more than `stall_s` it prints the stack of the loop thread (`sys._current_frames`),
    which is where the blocker is right then, at most once per stall. `stalls` counts them; `last` is the newest report.
    T223 (M148: nine stalls of 435-486 ms, every stack was the loop thread idle in `select`, so the blocker was another thread holding the
    GIL, or the process not being scheduled): the report adds the three threads that used the most CPU since the last healthy look (name, ms,
    stack) and the garbage collections of the last seconds. Nothing used CPU: the process was not scheduled (a cgroup limit, the host)."""

    TOP = 3

    def __init__(self, aio, thread_id: int, period_s: float = 0.05, stall_s: float = 0.2, log=print, clock=time.monotonic,
                 gc_pauses: GcPauses | None = None, sample_every_s: float = 0.25, cpu=thread_cpu) -> None:
        self.aio, self.thread_id, self.period_s, self.stall_s, self.log, self.clock = aio, thread_id, period_s, stall_s, log, clock
        self.gc_pauses, self.sample_every_s, self.cpu = gc_pauses, sample_every_s, cpu
        self.beat = clock()
        self.stalls = 0
        self.last: str | None = None
        self.sample: dict[int, tuple[int, str]] = {}      # the CPU ticks at the last look while the loop was healthy
        self.sample_at = -math.inf
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._run, name="loop-watchdog", daemon=True)

    def start(self) -> LoopWatchdog:
        self.sample, self.sample_at = self.cpu(), self.clock()
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_ev.set()

    def _ping(self) -> None:
        self.beat = self.clock()

    @staticmethod
    def _tail(frame, n: int) -> str:
        import traceback
        return "".join(traceback.format_stack(frame)[-n:]) if frame is not None else "    (no Python frame: a native thread)\n"

    def busiest(self, before: dict, after: dict, hz: int) -> list[tuple[str, int, int]]:
        """-> [(kernel name, tid, cpu ms)] of the `TOP` threads with the most CPU between the two readings (only those above 10 ms)."""
        rows = []
        for tid, (ticks, comm) in after.items():
            if tid == threading.get_native_id():      # the thread that makes the report is not the suspect
                continue
            used = (ticks - before.get(tid, (0, comm))[0]) * 1000 // max(1, hz)
            if used >= 10:
                rows.append((used, tid, comm))
        rows.sort(reverse=True)
        return [(comm, tid, used) for used, tid, comm in rows[:self.TOP]]

    def report(self, late_s: float) -> str:
        import sys
        frames = sys._current_frames()
        loop_frame = frames.get(self.thread_id)
        head = f"[lv-live] event loop blocked {late_s * 1000:.0f} ms and counting; loop thread stack (threads: {threading.active_count()}):\n"
        out = [head + self._tail(loop_frame, 8)]
        last = loop_frame.f_code.co_name if loop_frame is not None else ""
        if loop_frame is not None and loop_frame.f_code.co_filename.endswith(("selectors.py", "base_events.py")) and last in ("select", "_run_once"):
            out.append("  the loop thread is idle (select): it is waiting for the GIL or for the process to be scheduled; look at the busy threads\n")
        try:
            hz = os.sysconf("SC_CLK_TCK")
        except (ValueError, OSError, AttributeError):
            hz = 100
        now_cpu = self.cpu()
        by_native = {t.native_id: t for t in threading.enumerate()}
        busy = self.busiest(self.sample, now_cpu, hz) if self.sample and now_cpu else []
        if busy:
            span = self.clock() - self.sample_at
            out.append(f"  busiest threads over the last {span:.2f} s (CPU, stack):\n")
            for comm, tid, used in busy:
                th = by_native.get(tid)
                out.append(f"  - {th.name if th is not None else comm} (tid {tid}): {used} ms CPU\n" + self._tail(frames.get(th.ident) if th else None, 5))
        elif self.sample and now_cpu:
            out.append("  no thread used 10 ms of CPU: the process was not scheduled (a CPU limit or the host), not a thread holding the GIL\n")
        pauses = self.gc_pauses.recent(max(1.0, late_s + 1.0)) if self.gc_pauses is not None else []
        if pauses:
            out.append("  garbage collections just before: " + ", ".join(f"gen {g} {s * 1000:.0f} ms (collected {c})" for _, g, s, c in pauses) + "\n")
        return "".join(out)

    def _run(self) -> None:
        reported = seen = -1.0
        while not self.stop_ev.wait(self.period_s):
            try:
                self.aio.call_soon_threadsafe(self._ping)
            except RuntimeError:      # the loop is closed
                return
            now = self.clock()
            late = now - self.beat - self.period_s
            if late > self.stall_s and self.beat != reported:
                reported = self.beat
                self.stalls += 1
                self.last = self.report(late)
                self.log(self.last, flush=True)
            elif self.beat != seen and now - self.sample_at >= self.sample_every_s:      # the loop answered since the last look: healthy
                self.sample, self.sample_at = self.cpu(), now
            seen = self.beat



class CamSlot:
    """docs/MULTICAM_DESIGN.md step 6: one camera of the container: its watch system (`system`, a build.Watch), push source, person
    labels, overlay and decisions, video relay, camera health, and the camera-page state of T207/T214/T243 that was the server's own
    with one camera: the active page (`active`), the last active camera (`last_cam`), the camera that replaced one that left
    (`auto_from`), the loop resets in flight (`resetting`), the alerts kept for its page (`missed`). Slot 0 is the primary camera
    (camera key "": rule ids, ratings, calibration and zones of a one-camera container carry over); slot k has key "cam<k>".
    `cam_id` is the camera page given this slot (cam_slots.json), `left_at` when its last page left (the slot is held RECLAIM_S).
    Its shown name is kept by camera_names.py under the key str(index) (`Live.slot_name`)."""

    def __init__(self, index: int, system, cam_key: str, embedder=None, faces=None) -> None:
        self.index, self.system, self.cam_key = index, system, cam_key
        self.src = system.ingest.src
        loop = system.loop
        if getattr(loop, "frame_info", None) is None and hasattr(self.src, "frame_info"):
            loop.frame_info = self.src.frame_info      # L1: the newest frame's receive and camera capture time on each alert
        if getattr(loop, "buf", None) is system.buffer and hasattr(loop, "inline_thumb"):
            loop.inline_thumb = LAT.thumb_data_url      # alert path item 7: made before the emit, looked up in `inline_thumb`
        self.labels = PersonLabels(loop, embedder, faces)      # T203: stable labels when there is a re-ID embedder
        self.namer = None      # 5 Dec 2026: face.FaceNamer on a camera without the face memory (Live sets it): names on every camera
        self.labels.install()
        loop.labels = self.labels      # T242 (C-5): the loop's reset clears the track -> label table; waiting rules re-select
        self.labels.start()
        for name_ in ("push", "ping", "new_session", "fps_in"):
            if not hasattr(self.src, name_):
                raise TypeError("create_live_app needs a system whose ingest source is an ingest.PushSource")
        self.video = VideoRelay()      # T232: the live picture for the viewers (/ws/video)
        self.active: str | None = None      # T207: the id of the page whose frames this slot uses
        self.last_cam: tuple[str | None, float | None] | None = None      # T243 (C-19)
        self.auto_from: tuple[str, float] | None = None      # T214
        self.resetting = 0      # T223: loop resets running in a background thread
        self._reset_count_lock = threading.Lock()
        self._reset_lock = threading.Lock()
        self.missed: collections.OrderedDict[str, tuple[float, dict]] = collections.OrderedDict()      # T176
        self.overlay = OverlayBuilder(loop, self.labels)      # T228
        self.board = DecisionBoard(loop)
        self.overlay_subs: set[Conn] = set()
        self.overlay_task: asyncio.Task | None = None
        self.tracks_thread: threading.Thread | None = None      # T243 (C-76)
        self.tracks_errors = 0
        self.health: HEALTH.CameraHealth | None = None      # item 5 (set by Live: its emit tags the slot)
        self.cam_id: str | None = None
        self.left_at: float | None = None
        if getattr(loop, "max_windows", 0) is None:      # T214: the loop keeps the newest windows only
            loop.max_windows = MAX_WINDOWS


class CameraRegistry:
    """docs/MULTICAM_DESIGN.md step 6: the camera slots and the table `cam_slots.json` under the history root ({"slots": [{"cam_id"},
    ...]}, one entry per slot). A camera page's hello `cam_id` maps to a slot: a known id gets its slot back while no other page is in
    it (else it is treated as new, and the id moves to the slot it gets); a new id gets a free slot (no page in it, and not held: a slot
    stays its camera's for RECLAIM_S after the camera's last page left, and every recorded slot is held RECLAIM_S from the start, so a
    restart does not give a camera's slot away before it reconnects), a free slot that records no camera first; the table then records
    it for that slot. No free slot: None (the page stands by). A page without an id gets a free slot (a never-recorded one first) and
    the slot's recorded id is cleared. When a slot changes camera (it recorded another one), `on_change(slot)` is called after the
    lock is released (`Live.slot_changed`: the slot's rules, zones and name go; the loop is reset by `Live.activate`). The table is
    written on a thread of its own (`flush` waits for it); without a history root it lives in memory only."""

    def __init__(self, slots: list[CamSlot], path: pathlib.Path | None = None, on_write=None, clock=time.monotonic,
                 on_change=None) -> None:
        self.slots, self.path, self.on_write, self.clock, self.on_change = slots, path, on_write, clock, on_change
        self.lock = threading.Lock()
        self._wlock = threading.Lock()
        self._dirty = False
        self._writer: threading.Thread | None = None
        now = clock()
        for s, e in zip(slots, self._read(), strict=False):
            cid = e.get("cam_id")
            s.cam_id = cid if isinstance(cid, str) and CAM_ID_RE.fullmatch(cid) else None
            if s.cam_id is not None:
                s.left_at = now      # held for its camera RECLAIM_S from the start (a restart: the pages reconnect)

    def _read(self) -> list[dict]:
        if self.path is None:
            return []
        try:
            got = json.loads(self.path.read_text())
            rows = got.get("slots") if isinstance(got, dict) else None
            return [r if isinstance(r, dict) else {} for r in rows] if isinstance(rows, list) else []
        except (OSError, ValueError):
            return []

    def save(self) -> None:
        """The table is written (and the Volume committed, `on_write`) on a writer thread: the caller is the event loop."""
        if self.path is None:
            return
        with self._wlock:
            self._dirty = True
            if self._writer is not None:
                return
            self._writer = threading.Thread(target=self._write_loop, name="cam-slots", daemon=True)
            self._writer.start()

    def _write_loop(self) -> None:
        while True:
            with self._wlock:
                if not self._dirty:
                    self._writer = None
                    return
                self._dirty = False
            with self.lock:
                rows = [{"cam_id": s.cam_id} for s in self.slots]
            try:
                tmp = self.path.with_name(self.path.name + ".tmp")
                tmp.write_text(json.dumps({"slots": rows}))
                os.replace(tmp, self.path)
                if self.on_write is not None:
                    self.on_write()
            except Exception as e:  # noqa: BLE001 - the table is a convenience: the slots work without it
                print(f"[lv-live] camera slots: not saved ({type(e).__name__})", flush=True)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait until the table is written."""
        with self._wlock:
            th = self._writer
        if th is not None:
            th.join(timeout)

    def held(self, s: CamSlot, now: float | None = None) -> bool:
        """The slot's camera left less than RECLAIM_S ago: it is kept for that camera."""
        now = self.clock() if now is None else now
        return s.cam_id is not None and s.left_at is not None and now - s.left_at <= RECLAIM_S

    def recorded(self, cam_id: str | None) -> CamSlot | None:
        """The slot the table records for `cam_id`."""
        with self.lock:
            return next((s for s in self.slots if cam_id and s.cam_id == cam_id), None)

    def _record(self, slot: CamSlot, cam_id: str | None) -> bool:
        """(under `lock`) `slot` records `cam_id` (and no other slot does) -> True when the slot recorded another camera before."""
        changed = slot.cam_id is not None and slot.cam_id != cam_id
        if cam_id:
            for s in self.slots:
                if s is not slot and s.cam_id == cam_id:
                    s.cam_id = None
        slot.cam_id = cam_id
        return changed

    def record(self, slot: CamSlot, cam_id: str | None) -> None:
        """`slot` is camera `cam_id`'s now (a page that got its slot before its hello, `Live.identify`)."""
        with self.lock:
            if slot.cam_id == cam_id:
                return
            changed = self._record(slot, cam_id)
        self.save()
        if changed and self.on_change is not None:
            self.on_change(slot)

    def slot_for(self, cam_id: str | None, busy) -> CamSlot | None:
        """The slot of camera page `cam_id` (see the class); `busy(slot)`: a page is in that slot now."""
        with self.lock:
            if cam_id:
                known = next((s for s in self.slots if s.cam_id == cam_id), None)
                if known is not None and not busy(known):
                    return known
            now = self.clock()
            free = sorted((s for s in self.slots if not busy(s) and not self.held(s, now)),
                          key=lambda s: s.cam_id is not None)      # a slot that records no camera first (then the lowest index)
            if not free:
                return None
            got = free[0]
            if got.cam_id == (cam_id or None):
                return got
            changed = self._record(got, cam_id or None)
        self.save()
        if changed and self.on_change is not None:
            self.on_change(got)
        return got


class Live:
    """State shared by the routes: the phone, the dashboards, the alert ids. docs/MULTICAM_DESIGN.md step 6: with several cameras
    (`systems`), one CamSlot per camera (`slots`, `registry`); `system`, `src`, `labels`, `overlay`, `board`, `video`, `health` and the
    camera-page state (`active`, `resetting`, ...) are those of slot 0, so a one-camera container runs exactly as before."""

    def __init__(self, system, key: str, history, stt=None, embedder=None, faces=None, systems: list | None = None) -> None:
        self.system, self.key, self.history = system, key, history
        self.faces = faces if embedder is not None else None      # T229: face.FaceMemory (only next to the OSNet labels)
        self.stt = stt      # T187: a speech.Transcriber, or None (LV_STT=0)
        self.control_url = ""      # T250/T251 (C-57, C-82): the control app's https address: the pages' "Open the app" link and QR code,
        #                            and where the dashboard's Stop goes (create_live_app sets it)
        self.tasks: set[asyncio.Task] = set()      # utterances being transcribed
        self.bad_speech = 0
        self.heard: collections.deque[tuple[str, float]] = collections.deque(maxlen=HEARD_KEEP)      # T237: (normalised transcript, when)
        self.stopping_at: float | None = None      # T237: set by POST /api/stopping; every socket is told and closed, a new one is refused
        self.tts = None      # T210: the tts.Synth (set by create_live_app); its pre-synthesis is kicked when a rule is created
        self.latency = LAT.LatencyBook()      # latency study L1: the alerts' stage times and the pages' alert_seen reports
        # step 6: slot 0 is `system` (the primary camera: face memory, the alias attributes below); the others follow `systems`
        others = [s for s in (systems or [])[1:]]
        self.slots: list[CamSlot] = [CamSlot(0, system, ZONE_CAM, embedder=embedder, faces=self.faces)]
        self.slots += [CamSlot(k, s, getattr(s, "cam_key", "") or f"cam{k}", embedder=embedder) for k, s in enumerate(others, start=1)]
        self.multi = len(self.slots) > 1
        if self.faces is not None and hasattr(self.faces, "make_sample"):      # 5 Dec 2026: a name is the person's on every camera
            from secondlook.watch.face import FaceNamer
            for s in self.slots[1:]:
                if s.labels.stable is not None:
                    s.namer = FaceNamer(self.faces).start()
                    s.labels.stable.namer = s.namer
        self.watch_paused: dict[int, float] = {}      # slot index -> wall time its "pause watching" ends (POST /api/cameras/pause)
        s0 = self.slots[0]
        self.src, self.labels, self.video, self.overlay, self.board = s0.src, s0.labels, s0.video, s0.overlay, s0.board
        self.cams: dict[str, Conn] = {}      # T207: every admitted camera page, oldest first
        self.ptt_yield = PttYield()      # T279: the cameras yield the link while a dashboard holds push-to-talk
        self.dashboards: set[Conn] = set()
        self.kept_replies: dict[str, list[tuple[float, dict]]] = {}      # T276: session hash -> (when, transcript) for its next socket
        self.aio: asyncio.AbstractEventLoop | None = None
        self.watchdog: LoopWatchdog | None = None
        self.gc_pauses = GC_PAUSES      # T223: installed by the first socket (with the watchdog)
        self.bad_messages = 0
        self.alerts: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.alert_of_label: dict = {}      # rule label -> alert id (slot k > 0: (k, label), so two cameras' rules never mix)
        self.acked_ids: set[str] = set()      # every alert acknowledged in this container (live.alerts keeps the newest 50 only)
        self.clock = time.monotonic      # T214: the missed alerts' age (a test moves it)
        self.last_state: Encoded | None = None      # T214: the state of the newest tick, shared by every dashboard
        self.state_task: asyncio.Task | None = None
        self.bg: set[asyncio.Task] = set()
        self.tracks_stop = threading.Event()
        if history is not None and hasattr(history, "on_clip"):
            history.on_clip = self.on_clip      # T214: the history writer tells when an alert's clip is on disk
        for s in self.slots:
            if not hasattr(s.system.hub, "subscribe"):
                raise TypeError("create_live_app needs a hub with subscribe() (build.FanoutHub)")
        for s in self.slots:
            s.system.hub.subscribe(self.on_event if s.index == 0 else (lambda ev, s=s: self.on_event(ev, s)))
            # item 5: camera health watchdog (fed by ingest, ticked at 1 Hz)
            s.health = (HEALTH.CameraHealth(emit=self._health_emit) if s.index == 0
                        else HEALTH.CameraHealth(emit=lambda ev, s=s: self._health_emit(ev, s)))
            frames = getattr(getattr(s.system, "ingest", None), "on_frame", None)
            if isinstance(frames, list):
                frames.append(lambda rgb, t, h=s.health: h.feed(rgb, time.monotonic()))      # one clock for frames and ticks
        self.health = s0.health
        self.health_stop = threading.Event()
        self.health_thread: threading.Thread | None = None
        self.registry = CameraRegistry(self.slots)      # create_live_app gives it the table under the history root

    # ---------------------------------------------------------------- slot 0's camera-page state, as with one camera (step 6)
    @property
    def active(self) -> str | None:
        return self.slots[0].active

    @active.setter
    def active(self, v: str | None) -> None:
        self.slots[0].active = v

    @property
    def resetting(self) -> int:
        return self.slots[0].resetting

    @resetting.setter
    def resetting(self, v: int) -> None:
        self.slots[0].resetting = v

    @property
    def last_cam(self):
        return self.slots[0].last_cam

    @last_cam.setter
    def last_cam(self, v) -> None:
        self.slots[0].last_cam = v

    @property
    def auto_from(self):
        return self.slots[0].auto_from

    @auto_from.setter
    def auto_from(self, v) -> None:
        self.slots[0].auto_from = v

    @property
    def missed(self) -> collections.OrderedDict:
        return self.slots[0].missed

    @property
    def overlay_subs(self) -> set:
        return self.slots[0].overlay_subs

    @property
    def overlay_task(self):
        return self.slots[0].overlay_task

    @property
    def tracks_thread(self):
        return self.slots[0].tracks_thread

    @property
    def tracks_errors(self) -> int:
        return self.slots[0].tracks_errors

    def slot_at(self, index) -> CamSlot | None:
        """Step 7: the slot of a `?cam=` value (an index; None or "" = slot 0), or None when there is no such slot."""
        if index is None or index == "":
            return self.slots[0]
        try:
            i = int(index)
        except (TypeError, ValueError):
            return None
        return self.slots[i] if 0 <= i < len(self.slots) else None

    def slot_of(self, conn: Conn) -> CamSlot | None:
        """The slot of a camera page: its own; with one camera always slot 0; with several, None until it is given one."""
        return conn.slot if conn.slot is not None or self.multi else self.slots[0]

    def slot_conns(self, slot: CamSlot) -> list[Conn]:
        """The camera pages given `slot`, oldest first."""
        return [c for c in list(self.cams.values()) if self.slot_of(c) is slot]

    def phone_of(self, slot: CamSlot | None) -> Conn | None:
        """The active page of `slot` (slot 0 when None)."""
        slot = slot or self.slots[0]
        return self.cams.get(slot.active) if slot.active else None

    def alert_key(self, slot: CamSlot | None, label):
        """`alert_of_label`'s key of a rule label: the label itself on slot 0, (slot, label) on the others."""
        return label if slot is None or slot.index == 0 else (slot.index, label)

    def slot_name(self, slot: CamSlot) -> str:
        """The shown name of a slot (camera_names.py, key str(index)); "" while it has none (the pages then say "Camera <n>")."""
        names = getattr(self, "cam_names", None)
        return names.get(str(slot.index)) if names is not None else ""

    def slots_info(self) -> list[dict]:
        """Step 7: GET /api/cameras: per slot {slot, name, device, connected, paused, paused_until, offline_since, last_frame_age_s,
        n_rules}: its index, its name ("" when unnamed), the active page's device, whether a page is active in it, whether that page
        or the watching of the slot is paused, when a "pause watching" ends (wall s, None when not paused), since when the slot is
        offline (wall s: its last page left, or frames stopped arriving; None when online or never connected), the age of its newest
        frame (s; None without a page) and its rules count."""
        out = []
        now_m, now_w = time.monotonic(), time.time()
        for s in self.slots:
            conn = self.phone_of(s)
            try:
                rules = len(list(s.system.loop.items))
            except Exception:  # noqa: BLE001 - a loop without rules
                rules = 0
            until = self.watch_paused.get(s.index) or 0.0
            until = until if until > now_w else None
            out.append({"slot": s.index, "name": self.slot_name(s), "device": conn.device if conn is not None else None,
                        "connected": conn is not None,
                        "paused": (bool(conn.paused) if conn is not None else False) or until is not None, "paused_until": until,
                        "offline_since": self.offline_since(s, conn, now_m, now_w),
                        "last_frame_age_s": None if conn is None else conn.frame_age_s(), "n_rules": rules})
        return out

    @staticmethod
    def offline_since(s: CamSlot, conn, now_m: float, now_w: float) -> float | None:
        """The wall time a slot went offline: its last page left (`left_at`), or its page sends no frames (camera health
        "no_frames", since that state began); None while frames arrive or when no page ever used it."""
        if conn is None:
            return None if s.left_at is None else round(now_w - (now_m - s.left_at), 1)
        try:
            snap = s.health.snapshot(now_m)
        except Exception:  # noqa: BLE001 - no health: not reported offline
            return None
        if snap.get("state") == HEALTH.NO_FRAMES and snap.get("since_s") is not None:
            return round(now_w - float(snap["since_s"]), 1)
        return None

    def pause_watching(self, s: CamSlot, until: float) -> list[str]:
        """POST /api/cameras/pause: every rule of slot `s` snoozed until the wall time `until` (0 resumes) through the per-rule pause
        path (loop.set_pause, as POST /api/rules/pause). -> the labels paused (or resumed). A rule added meanwhile is not paused."""
        lp = s.system.loop
        done = [w.label for w in list(lp.items) if lp.set_pause(w.label, until)]
        if until:
            self.watch_paused[s.index] = until
        else:
            self.watch_paused.pop(s.index, None)
        return done

    # ---------------------------------------------------------------- camera health (item 5)
    def _health_emit(self, ev: dict, slot: CamSlot | None = None) -> None:
        system = (slot or self.slots[0]).system
        rel = getattr(system.loop, "_rel", None)
        system.hub({**ev, "t": rel() if callable(rel) else 0.0})      # the hub: dashboards, history ring, log (like an alert)

    def health_tick(self, now: float | None = None) -> None:
        """One look at the camera health (the health thread, 1 Hz). Never raises: a health failure must not affect the watch.
        Step 6: each slot's health; with several cameras a page that waits for a slot is offered one that became free."""
        if self.stopping:
            return
        now = time.monotonic() if now is None else now
        for s in self.slots:
            try:
                s.health.camera_connected(now, bool(self.slot_conns(s)) if self.multi else bool(self.cams))
                s.health.tick(now)
            except Exception as e:  # noqa: BLE001
                s.health.errors += 1
                if s.health.errors <= 3:
                    print(f"[lv-live] camera health: {type(e).__name__}: {e}", flush=True)
        aio = self.aio
        if self.multi and aio is not None and any(c.slot is None for c in list(self.cams.values())):
            with contextlib.suppress(RuntimeError):      # the event loop is closed
                aio.call_soon_threadsafe(self.assign_waiting)

    def start_health(self) -> None:
        if self.health_thread is None:
            def run() -> None:
                while not self.health_stop.wait(HEALTH_TICK_S):
                    self.health_tick()
            self.health_thread = threading.Thread(target=run, name="camera-health", daemon=True)
            self.health_thread.start()

    # ---------------------------------------------------------------- events (any thread)
    def normalise_alert(self, ev: dict, slot: CamSlot | None = None) -> dict:
        """The design's alert event: the loop's own fields stay, the design's fields are added."""
        aid = ev.get("id") or uuid.uuid4().hex[:10]
        label = ev.get("label")
        question = next((w.question for w in list((slot or self.slots[0]).system.loop.items) if w.label == label), None)
        t_emit, t_end = ev.get("t_emit"), ev.get("t_window_end")
        out = {**ev, "id": aid, "wall": datetime.now(UTC).isoformat(timespec="seconds"), "rule": label,
               "t_start": ev.get("t"), "t_end": ev.get("t"), "count": 1,      # T176: grown by event_update while the action goes on
               "question": question, "scope": ev.get("person") or "everyone", "person": ev.get("person"),
               "p": ev.get("p_yes"), "confirm": ev.get("confirm"), "sentence": ev.get("sentence"),
               "latency_s": (t_emit - t_end) if isinstance(t_emit, int | float) and isinstance(t_end, int | float) else None,
               "thumb": f"/api/history/alerts/{aid}/thumb.jpg"}
        pname = self.names_on(slot).get(ev.get("person")) if isinstance(ev.get("person"), str) else None
        if pname:      # 5 Dec 2026: the name of the person on this alert's own camera (any camera)
            out["person_name"] = pname
        inline = self.inline_thumb(ev, slot)      # L1: the picture with the alert (the stored thumbnail follows when its clip is written)
        if inline is not None:
            out["thumb_inline"] = inline
        with contextlib.suppress(Exception):
            self.latency.on_alert(aid, ev.get("timing"))
        self.alerts[aid] = out
        self.alert_of_label[self.alert_key(slot, label)] = aid
        while len(self.alerts) > 50:
            self.alerts.popitem(last=False)
        return out

    def inline_thumb(self, ev: dict, slot: CamSlot | None = None) -> str | None:
        """L1: a small JPEG data URL (latency.thumb_data_url) of the newest frame of the alert's window (its `timing`), else of the
        frame nearest the alert time; None when there is no such frame. Step 6: of `slot`, else of the alert's camera (`cam`), else
        `self.system` (slot 0; also an object without slots)."""
        slots = getattr(self, "slots", None) or []
        cam = ev.get("cam")
        if slot is None and isinstance(cam, int) and not isinstance(cam, bool) and 0 <= cam < len(slots):
            slot = slots[cam]
        system = slot.system if slot is not None else self.system
        try:
            tm = ev.get("timing") or {}
            t = tm.get("frame_newest_capture")
            if not isinstance(t, int | float):
                t = ev.get("t")
            if not isinstance(t, int | float):
                return None
            made = getattr(system.loop, "thumbs", None) or {}
            if made.get(t) is not None:      # alert path item 7: made by the loop right after the window's confirm was submitted
                return made[t]
            got = system.buffer.pick([system.loop.t0 + float(t)])
            return LAT.thumb_data_url(got[0]) if got else None
        except Exception:  # noqa: BLE001 - the stored thumbnail stays the fallback
            return None

    def alert_seen(self, msg: dict, slot: CamSlot | None = None) -> dict | None:
        """L1: a page's {"type":"alert_seen",...} report (latency.LatencyBook.on_seen); logged with the server's events. Step 6: on the
        clock (loop t0) of the alert's camera (its `cam`; else `slot`, the reporting page's; else slot 0)."""
        got = self.alerts.get(str(msg.get("id") or ""))
        cam = got.get("cam") if isinstance(got, dict) else None
        if isinstance(cam, int) and 0 <= cam < len(self.slots):
            slot = self.slots[cam]
        got = self.latency.on_seen(msg, getattr((slot or self.slots[0]).system.loop, "t0", None))
        slog = getattr(self, "slog", None)
        if got is not None and slog is not None:
            slog.event("alert_seen", id=str(msg.get("id"))[:40], clock=msg.get("clock"), **got)
        return got

    def on_event(self, ev: dict, slot: CamSlot | None = None) -> None:
        """EventHub subscriber: runs in the emitting thread. T243: an alert carries `speak` (C-32: true for one connection only, see
        `speaker`), a `memory_answer` carries `asker` (C-33: true for the connection whose voice asked) and goes to every camera page too,
        as does `alert_ack` (C-84).
        T267 (C4, W41): the messages go to the event loop (the sockets, the speaking page) first; the decision board and the server
        log take the event after that (both only keep it: no lock is waited for, nothing is written here). The hub writes its stdout
        and JSONL lines and the history its rows and clip after this returns, in their own threads.
        docs/MULTICAM_DESIGN.md step 6: `slot` is the camera whose hub emitted it (None: slot 0); with several cameras the messages carry
        `cam` (the slot index)."""
        slot = slot or self.slots[0]
        if self.multi:
            ev = {**ev, "cam": self.event_cam(ev, slot)}
        try:
            self._hand_off(ev, slot)
        finally:
            try:
                slot.board.observe(ev)      # T228: the decisions panel
            except Exception as e:  # noqa: BLE001 - the panel must never stop an alert
                print(f"live: decision board: {type(e).__name__}: {e}", flush=True)
            kind = ev.get("type")
            slog = getattr(self, "slog", None)
            if slog is not None and kind in SLOG_EVENT_TYPES:      # T251: the kind and id only, never a text
                slog.event("hub", type=kind, id=str(ev.get("id") or "")[:40], speak=ev.get("speak") if isinstance(ev.get("speak"), bool) else None)

    def event_cam(self, ev: dict, slot: CamSlot) -> int:
        """Step 6: the `cam` of an event: the emitting slot's index, except a rating or acknowledgement of an alert (emitted on slot 0's
        hub by the routes), which is the alert's own camera."""
        if ev.get("type") in ("alert_feedback", "alert_ack"):
            got = self.alerts.get(str(ev.get("id") or ""))
            if isinstance(got, dict) and isinstance(got.get("cam"), int):
                return got["cam"]
        return slot.index

    def _hand_off(self, ev: dict, slot: CamSlot | None = None) -> None:
        """`on_event`'s first part: the messages of the event, made once and handed to the event loop (or kept for the next phone).
        Step 6: the alerts go to the page of the camera that saw them (`slot`)."""
        slot = slot or self.slots[0]
        kind = ev.get("type")
        phone_msgs: list[dict] = []
        every_cam: list[dict] = []
        asker = None
        shown = ev
        if kind in ("memory_answer", "alert_ack"):
            every_cam.append(dict(ev))
            if kind == "memory_answer":
                asker = self.voice_conn(ev.get("question") or "")
        if kind == "alert":
            shown = self.normalise_alert(ev, slot)
            phone_msgs.append({**shown, "type": "alert"})
        elif kind == "event_update":        # T176: the action of an alerted rule goes on: the dashboard's row grows, no new alert
            aid = self.alert_of_label.get(self.alert_key(slot, ev.get("label")))
            cur = self.alerts.get(aid) if aid else None      # one read: another emitting thread may drop the oldest meanwhile
            if cur is not None:
                self.alerts[aid] = {**cur, "t_end": ev.get("t_end"), "count": ev.get("count")}
                shown = {**ev, "id": aid}
        elif kind in ("instruction", "plan_error"):      # T187: the phone reads the rule confirmation aloud (never kept for later)
            phone_msgs.append({**ev, "type": kind})
            if kind == "instruction":
                self.kick_presynth()      # T210: a rule was created: the sentences its alerts will speak are made in the background
        elif kind == "alert_sentence":      # the sentence follows the alert: the phone gets the same alert (same id) again, filled
            ids = []
            for label in ev.get("labels", []):
                aid = self.alert_of_label.get(self.alert_key(slot, label))
                cur = self.alerts.get(aid) if aid else None
                if cur is not None:
                    self.alerts[aid] = {**cur, "sentence": ev.get("sentence")}
                    phone_msgs.append({**self.alerts[aid], "type": "alert"})
                    ids.append(aid)
            shown = {**ev, "ids": ids}      # T186: the dashboards' event names the alerts it belongs to (the loop's event has labels only)
        aio = self.aio
        if aio is not None:
            # T220: the JSON of the messages is made here, in the emitting thread, once for all sockets: a window or instruction record
            # encoded on the event loop (once per socket) was a candidate for the 490 ms lag of M145. T243: a flagged message is made in
            # both forms (flag true for one connection, false for the others).
            flag = FLAG_OF.get(kind)
            dash = self._forms(flag, lambda f: {"type": "event", "event": shown if f is None else {**shown, flag: f}})
            phone = [self._forms(flag, lambda f, m=m: m if f is None else {**m, flag: f}) for m in phone_msgs]
            cams = [self._forms(flag, lambda f, m=m: m if f is None else {**m, flag: f}) for m in every_cam]
            aio.call_soon_threadsafe(self._fan_out, flag, dash, phone, cams, phone_msgs, asker, slot)
        else:      # no socket has ever connected: nothing to fan out to, but the phone still gets the alert when it comes
            for m in phone_msgs:
                self._keep(m, slot)

    @staticmethod
    def _forms(flag: str | None, make) -> dict:
        """{flag value: Encoded}: {None: one message} without a flag, else {True: ..., False: ...}. The JSON is made now; one that cannot
        be made is left to the socket writer, which skips it and says so in the log (C-27)."""
        out = {f: Encoded(make(f)) for f in ((None,) if flag is None else (True, False))}
        for e in out.values():
            try:
                e.text()
            except Exception:  # noqa: BLE001, S110 - reported by Conn._encode
                pass
        return out

    def _keep(self, msg: dict, slot: CamSlot | None = None) -> None:
        """T176: no phone socket right now (reconnecting): the alert is kept and sent when the next phone connects."""
        if "id" not in msg:      # only alerts wait for a phone; a confirmation is useful now or not at all
            return
        missed = (slot or self.slots[0]).missed
        missed[msg["id"]] = (self.clock(), msg)
        while len(missed) > MAX_MISSED:
            missed.popitem(last=False)

    def on_clip(self, aid: str) -> None:
        """T214 (history writer thread): the alert's clip and thumbnail are on disk: the dashboards load the thumbnail now (it was blank
        when the alert arrived before the file)."""
        aio = self.aio
        if aio is not None:
            msg = {"type": "event", "event": {"type": "alert_clip", "id": aid, "thumb": f"/api/history/alerts/{aid}/thumb.jpg"}}
            aio.call_soon_threadsafe(self._fan_out, None, {None: Encoded(msg)}, [], [], [], None)

    def speaker(self, slot: CamSlot | None = None) -> Conn | None:
        """T243 (C-32): the one connection that speaks an alert: the active camera page (step 6: of the camera that saw it), else the
        dashboard that sent something last (push-to-talk, a camera choice, a switch); a page that reported its sound locked is passed
        over while another page can speak."""
        dashes = sorted(self.dashboards, key=lambda d: d.touched, reverse=True)
        phone = self.phone_of(slot)
        pages = ([phone] if phone is not None else []) + dashes
        return next((p for p in pages if not p.sound_locked), pages[0] if pages else None)

    def _fan_out(self, flag: str | None, dash: dict, phone: list[dict], cams: list[dict], raw_phone: list[dict], asker: Conn | None,
                 slot: CamSlot | None = None) -> None:
        """Event-loop thread: the messages of one event to the sockets; `speak` goes to `speaker()`, `asker` to the connection that asked."""
        chosen = self.speaker(slot) if flag == "speak" else asker if flag == "asker" else None

        def form(forms: dict, conn: Conn) -> Encoded:
            return forms[None] if flag is None else forms[conn is chosen]
        for d in list(self.dashboards):
            d.send(form(dash, d))
        page = self.phone_of(slot)
        for forms, raw in zip(phone, raw_phone, strict=True):
            if page is not None:
                page.send(form(forms, page))
            else:
                self._keep(raw, slot)
        for forms in cams:
            for c in list(self.cams.values()):
                c.send(form(forms, c))

    # ---------------------------------------------------------------- cameras (T207; event-loop thread only)
    @property
    def phone(self) -> Conn | None:
        """The active camera's connection (slot 0's)."""
        return self.phone_of(self.slots[0])

    def cameras(self) -> list[dict]:
        """The camera pages. Step 6: with several cameras each carries `slot` (its slot index, None while it waits for one)."""
        out = []
        for c in list(self.cams.values()):
            d = {"id": c.id, "device": c.device, "active": self.slot_of(c) is not None and c.id == self.slot_of(c).active, "fps": c.fps(),
                 "last_frame_age_s": c.frame_age_s()}
            if self.multi:
                d["slot"] = c.slot.index if c.slot is not None else None
            out.append(d)
        return out

    def send_cameras(self) -> None:
        msg = {"type": "cameras", "cameras": self.cameras()}
        for d in list(self.dashboards):
            d.send(msg)

    def activate(self, cid: str, explicit: bool = False) -> bool:
        """Make camera `cid` the active one: the others stand by. A new session starts only when the active camera changes, and the loop
        is reset then (T214: no window may span two cameras). `explicit`: chosen on a page (a dashboard's choice or a tap on the page).
        Step 6: within the page's slot (several cameras: a page without one is first given a slot, `assign`)."""
        conn = self.cams.get(cid)
        if conn is None:
            return False
        slot = self.slot_of(conn)
        if slot is None:
            if self.multi:
                return self.assign(conn, conn.cam_id)
            slot = conn.slot = self.slots[0]
        if explicit:
            slot.auto_from = None
        if slot.active != cid:
            old = self.cams.get(slot.active) if slot.active else None
            prev = slot.last_cam
            same = self.same_camera(conn)
            slot.active = cid
            slot.last_cam = (conn.cam_id, None)
            slot.video.clear()      # T232: a viewer that joins now must not get the old camera's last frame
            slot.src.new_session()
            slot.src.device = conn.device
            reset = getattr(slot.system.loop, "reset", None)
            if same:      # T243 (C-19): the same page back after a network blip: the socket changed, not the camera
                print(f"[lv-live] camera {cid} ({conn.cam_id}) is back: same camera, the watch loop keeps its state", flush=True)
            elif not conn.hello_seen and prev is not None and prev[0] is not None and (prev[1] is None or time.monotonic() - prev[1] <= RECLAIM_S):
                # the last camera may be this page coming back, and its cam_id is still to come (the hello is its first message): decided then
                conn.reset_pending, conn.prev_cam = True, prev
            else:
                print(f"[lv-live] camera {cid} ({conn.cam_id or 'no id'}, {conn.device or 'unknown device'}) active"
                      f"{f' in slot {slot.index}' if self.multi else ''}: watch loop reset", flush=True)
                if callable(reset):
                    self.reset_in_background(reset, slot)
            if old is not None:
                old.send({"type": "standby"})
            conn.send({"type": "active", "id": cid, **({"slot": slot.index, "name": self.slot_name(slot)} if self.multi else {})})
            now = self.clock()
            while slot.missed:
                kept, msg = slot.missed.popitem(last=False)[1]
                if now - kept <= MISSED_MAX_AGE_S:      # T214: an old alert is dropped; a young one is shown, not spoken
                    conn.send({**msg, "replay": True, "speak": False})
        self.send_cameras()
        return True

    def settle(self, conn: Conn) -> None:
        """T243 (C-19): a camera that became active before its hello: at the hello (or at its first frame, when no hello comes) the
        reset is done unless it is the page that was the active camera last. A frame never reaches the loop before this."""
        if not conn.reset_pending:
            return
        conn.reset_pending = False
        slot = self.slot_of(conn)
        if slot is None or slot.active != conn.id:      # it stands by now: the activation that replaced it decided for itself
            return
        same = self.same_camera(conn, conn.prev_cam, given=True)
        slot.last_cam = (conn.cam_id, None)
        if same:
            print(f"[lv-live] camera {conn.id} ({conn.cam_id}) is back: same camera, the watch loop keeps its state", flush=True)
            return
        print(f"[lv-live] camera {conn.id} ({conn.cam_id or 'no id'}, {conn.device or 'unknown device'}) active: watch loop reset", flush=True)
        reset = getattr(slot.system.loop, "reset", None)
        if callable(reset):
            self.reset_in_background(reset, slot)

    def same_camera(self, conn: Conn, lc: tuple | None = None, given: bool = False) -> bool:
        """T243 (C-19): `conn` is the page that was the active camera last (`lc`, given; else its slot's `last_cam`), and it left at
        most RECLAIM_S ago."""
        lc = lc if given else (self.slot_of(conn) or self.slots[0]).last_cam
        return (conn.cam_id is not None and lc is not None and lc[0] == conn.cam_id
                and (lc[1] is None or time.monotonic() - lc[1] <= RECLAIM_S))

    def lens_changed(self, conn: Conn) -> None:
        """T243 (C-22): the page opened another lens on the same socket. From the active camera: the watch loop is reset (no window
        spans two views; the tracks and the selected people of the other view go) and the video slot is cleared. A standby page: nothing."""
        slot = self.slot_of(conn)
        if slot is None or slot.active != conn.id:
            return
        slot.video.clear()
        print(f"[lv-live] camera {conn.id}: lens changed: watch loop reset", flush=True)
        reset = getattr(slot.system.loop, "reset", None)
        if callable(reset):
            self.reset_in_background(reset, slot)

    def reset_in_background(self, reset, slot: CamSlot | None = None) -> threading.Thread:
        """T223: `loop.reset` takes the loop's, the tracker's and the focus's locks, and the focus lock is held across SAM work by the watch
        loop: on the event loop that could stop every socket for as long as a SAM step. It runs in a worker thread, in order. Meanwhile
        (`resetting`) the new camera's frames are dropped (they would be cleared by the reset anyway, and none of them may reach a window
        before it has run). Step 6: per slot (`slot`, slot 0 when None): another camera's frames still flow."""
        slot = slot or self.slots[0]
        with slot._reset_count_lock:
            slot.resetting += 1

        def run() -> None:
            try:
                with slot._reset_lock:
                    reset()
            except Exception as e:  # noqa: BLE001 - a failed reset must not stop the camera switch
                print(f"live: loop reset: {type(e).__name__}: {e}", flush=True)
            finally:
                with slot._reset_count_lock:
                    slot.resetting -= 1
        th = threading.Thread(target=run, name="loop-reset", daemon=True)
        th.start()
        return th

    def active_fresh(self, slot: CamSlot | None = None) -> bool:
        """The active camera (of `slot`, slot 0 when None) sent a frame (or connected) within STALE_FRAME_S."""
        a = self.phone_of(slot)
        return a is not None and time.monotonic() - a.last_frame_t() <= STALE_FRAME_S

    async def add_camera(self, conn: Conn) -> None:
        """A camera page that pressed Start connected. T214: it becomes the active camera only when there is none or the active one has
        stopped sending; else it stands by (a reconnecting standby phone must not take the camera chosen on a page).
        Step 6: with several cameras the page is given its slot at its hello (`identify`; or its first frame, `assign`)."""
        while len(self.cams) >= MAX_CAMERAS:
            oldest = next((c for c in self.cams.values() if self.slot_of(c) is None or c.id != self.slot_of(c).active), None) or next(iter(self.cams.values()))
            self.remove_camera(oldest)
            await oldest.close(CLOSE_REPLACED)
        self.cams[conn.id] = conn
        if self.ptt_yield.on:      # T279: a camera that connects during a push-to-talk hold yields too
            conn.send(self.ptt_yield.message())
        print(f"[lv-live] camera {conn.id} ({conn.cam_id or 'no id'}, {conn.device or 'unknown device'}) connected", flush=True)
        if self.multi:
            self.send_cameras()
            return
        conn.slot = self.slots[0]
        self._admit(conn)

    def _admit(self, conn: Conn) -> None:
        """T214: the page becomes its slot's active camera when the slot has none or its active one stopped sending; else it stands by."""
        slot = self.slot_of(conn)
        if slot.active is None or not self.active_fresh(slot):
            self.activate(conn.id)
        else:
            conn.send({"type": "standby"})
            self.send_cameras()

    def assign(self, conn: Conn, cam_id: str | None) -> bool:
        """Step 6 (several cameras): give page `conn` its slot (`registry.slot_for`) and admit it there; with every slot taken it stands
        by (told once) and is offered a slot when one is free (`assign_waiting`). -> True when it has a slot."""
        if conn.slot is not None:
            return True
        slot = self.registry.slot_for(cam_id, lambda s: any(c is not conn for c in self.slot_conns(s)))
        if slot is None:
            if not conn.waiting:
                conn.waiting = True
                conn.send({"type": "standby"})
                print(f"[lv-live] camera {conn.id} ({cam_id or 'no id'}): every camera slot is in use; it stands by", flush=True)
            self.send_cameras()
            return False
        conn.slot, conn.waiting, slot.left_at = slot, False, None
        print(f"[lv-live] camera {conn.id} ({cam_id or 'no id'}) -> slot {slot.index} ({slot.cam_key or 'primary'})", flush=True)
        self._admit(conn)
        return True

    def assign_waiting(self) -> None:
        """Step 6 (event-loop thread, from the health tick): the pages that wait for a slot, oldest first, are offered one."""
        for c in list(self.cams.values()):
            if c.slot is None and (c.hello_seen or c.frames) and c.id in self.cams:
                self.assign(c, c.cam_id)

    def rehome(self, conn: Conn, cam_id: str) -> None:
        """Step 6: page `conn` got a slot before its hello (a frame came first, `assign(conn, None)`) and its hello names camera `cam_id`.
        The slot the table records for that camera, when no other page is in it: the page moves there (its activation there decides the
        reset, `activate`); else the page stays and its slot records the camera (cam_slots.json)."""
        cur = conn.slot
        target = self.registry.recorded(cam_id)
        if target is None or target is cur or any(c is not conn for c in self.slot_conns(target)):
            self.registry.record(cur, cam_id)
            return
        print(f"[lv-live] camera {conn.id} ({cam_id}): its hello names slot {target.index}: moved from slot {cur.index}", flush=True)
        conn.reset_pending = False
        if cur.active == conn.id:
            cur.active = None
            cur.video.clear()
        conn.slot = None
        if not self.slot_conns(cur):
            cur.left_at = None
        self.assign(conn, cam_id)

    def slot_changed(self, slot: CamSlot) -> None:
        """Step 6 (`CameraRegistry.on_change`): the slot is given to another camera: the rules, zones and name of the camera it had go
        (`clear_slot`), on the slot's reset thread (its frames wait meanwhile, `reset_in_background`)."""
        print(f"[lv-live] slot {slot.index}: another camera: its rules, zones and name are cleared", flush=True)
        self.reset_in_background(lambda: self.clear_slot(slot), slot)

    def clear_slot(self, slot: CamSlot) -> None:
        """The rules of the slot's loop (through `remove_rule`, as the dashboard's Remove: each one's history row is closed); create_live_app
        replaces this with one that also clears the zones and the name."""
        loop = slot.system.loop
        clear = getattr(loop, "clear_rules", None)
        if callable(clear):
            clear()
            return
        remove = getattr(loop, "remove_rule", None)
        if callable(remove):
            for label in [w.label for w in list(getattr(loop, "items", []) or [])]:
                remove(label)

    def identify(self, conn: Conn, cam_id: str) -> None:
        """T214: the page's hello carried its own id. An older socket of the same page (a half-open one after a network change) is replaced
        and its role passes to this one; a page that left as the active camera and returns soon gets the role back when nobody chose
        another camera meanwhile. Step 6: with several cameras the id picks the page's slot (`assign`)."""
        conn.cam_id = cam_id
        take = False
        for old in [c for c in self.cams.values() if c is not conn and c.cam_id == cam_id]:
            was_active = self.slot_of(old) is not None and old.id == self.slot_of(old).active
            self.remove_camera(old, promote=not was_active)
            task = asyncio.get_running_loop().create_task(old.close(CLOSE_REPLACED))
            self.bg.add(task)
            task.add_done_callback(self.bg.discard)
            take = take or was_active
        if self.multi and conn.slot is not None and conn.slot.cam_id != cam_id:
            self.rehome(conn, cam_id)
        if self.multi and conn.slot is None and not self.assign(conn, cam_id):
            return
        slot = self.slot_of(conn)
        if slot.auto_from is not None and slot.auto_from[0] == cam_id and time.monotonic() - slot.auto_from[1] <= RECLAIM_S:
            take = True
        if take and slot.active != conn.id:
            self.activate(conn.id, explicit=True)
        else:
            self.send_cameras()

    def remove_camera(self, conn: Conn, promote: bool = True) -> None:
        """A camera page left. When it was the active one, the newest remaining camera (of its slot) takes over. Step 6: a slot left
        without a page is held for its camera RECLAIM_S."""
        if self.cams.pop(conn.id, None) is None:
            return
        slot = self.slot_of(conn)
        was = slot is not None and slot.active == conn.id
        print(f"[lv-live] camera {conn.id} ({conn.cam_id or 'no id'}) left{' (it was active)' if was else ''}", flush=True)
        if was:
            slot.active = None
            slot.last_cam = (conn.cam_id, time.monotonic())      # T243 (C-19): it may come back within RECLAIM_S without a reset
            slot.video.clear()
            rest = self.slot_conns(slot)
            if rest and promote:
                slot.auto_from = (conn.cam_id, time.monotonic()) if conn.cam_id else None
                self.activate(rest[-1].id)
        if self.multi and slot is not None and not self.slot_conns(slot):
            slot.left_at = time.monotonic()
        self.send_cameras()

    def command(self, conn: Conn, msg: dict) -> None:
        """A dashboard's use_camera or camera_cmd message; an unusable one is answered with an error."""
        cid, kind = msg.get("id"), msg.get("type")
        target = self.cams.get(cid) if isinstance(cid, str) else None
        if target is None:
            conn.send({"type": "error", "reason": "unknown camera"})
        elif kind == "use_camera":
            self.activate(target.id, explicit=True)
        elif msg.get("cmd") in CAMERA_CMDS:
            target.send({"type": "camera_cmd", "cmd": msg["cmd"]})
        else:
            conn.send({"type": "error", "reason": f"camera_cmd must be one of {', '.join(CAMERA_CMDS)}"})

    # ---------------------------------------------------------------- messages built on demand
    def camera_stats(self, slot: CamSlot) -> dict:
        """Step 4: what a camera's history session records each minute (HistoryStore.camera): fps_in, rtt_ms and the device."""
        phone = self.phone_of(slot)
        return {"fps_in": round(slot.src.fps_in(), 2), "rtt_ms": getattr(slot.src, "rtt_ms", None), "device": phone.device if phone else None}

    def camera(self, slot: CamSlot | None = None) -> dict:
        slot = slot or self.slots[0]
        phone, src = self.phone_of(slot), slot.src
        return {"connected": phone is not None, "fps_in": round(src.fps_in(), 2),
                "rtt_ms": getattr(src, "rtt_ms", None), "device": phone.device if phone else None,
                "paused": bool(phone.paused) if phone else False, "viewers": len(slot.video.viewers),      # T232
                "rates": self.rates(slot)}      # T238

    def rates(self, slot: CamSlot | None = None) -> dict:
        """T238: what runs how often, each measured over the last RATES_WINDOW_S: `camera_fps` frames received from the active camera,
        `video_fps` frames sent to the viewer that got the most (the page counts what it paints itself), `tracker_fps` tracker results,
        `mask_fps` SAM masks received (the person with the most), `ai_checks_per_s` model calls that held the GPU lock (proposer, person
        checks, confirms, captions; `plan` is three). None: not measured here (no tracker, no SAM, no lock-hold stats)."""
        w = RATES_WINDOW_S
        # step 6: the parts of `slot`; None: this server's own (slot 0's aliases)
        system, src, video = (slot.system, slot.src, slot.video) if slot is not None else (self.system, self.src, self.video)
        tracks = getattr(system.loop, "tracks", None)
        be = getattr(getattr(system, "confirm", None), "backend", None)
        holds = getattr(getattr(be, "gate", None), "holds", None)

        def r(fn, nd: int = 1):
            try:
                return round(fn(), nd)
            except Exception:  # noqa: BLE001 - one reading must not break the state
                return None
        return {"camera_fps": r(lambda: src.fps_in(w)), "video_fps": r(lambda: video.fps(w)),
                "tracker_fps": r(lambda: tracks.fps(w)) if callable(getattr(tracks, "fps", None)) else None,
                "mask_fps": r(lambda: be.focus_fps(w)) if callable(getattr(be, "focus_fps", None)) else None,
                "ai_checks_per_s": r(lambda: holds.rate(AI_STAGES, w), 2) if callable(getattr(holds, "rate", None)) else None,
                "window_s": w}

    def status(self, slot: CamSlot | None = None) -> dict:
        """T267 (C3, W39): takes no producer lock: the people come from the focus keeper's snapshot. The labels are not read here (the
        message has no names), so they are not observed either: every reader that shows a name (`PersonLabels.annotate`) observes them
        without waiting, and the numbering follows the tracker's trail whenever that happens. Step 6: of the page's slot."""
        system, src = (slot.system, slot.src) if slot is not None else (self.system, self.src)
        people = getattr(system, "people", None)
        n_people = len(people.state()["people"]) if people is not None else 0
        items = list(system.loop.items)
        return {"type": "status", "rules": len(items), "people": n_people,
                "fps_in": round(src.fps_in(), 2), "stt": self.stt is not None,
                "rates": self.rates(slot) if slot is not None else self.rates(),      # T238: rates
                "engines": ENGINES.states(), "engine_note": ENGINES.note(),      # T236: "restarting proposer" (shown, not spoken)
                "watch": self.watch_list(items, slot) if slot is not None else self.watch_list(items),      # T251: the camera page's rule list
                "control_url": self.control_url}      # T250 (C-82, section 4.1): the camera page's "Open the app"; "" when unset

    def watch_list(self, items: list | None = None, slot: CamSlot | None = None) -> list[dict]:
        """T251 (T244 left it): the rules for the camera page's list, `waiting: true` (T242, C-5) for a person not in view now."""
        loop = (slot or self.slots[0]).system.loop
        items = list(loop.items) if items is None else items
        waiting_of = getattr(loop, "waiting", None)
        try:
            waiting = set(waiting_of()) if callable(waiting_of) else set()
        except Exception:  # noqa: BLE001 - the list is shown without the line
            waiting = set()
        out = []
        for w in items[:20]:
            scope = getattr(w, "scope", None) or F.EVERYONE
            out.append({"label": w.label, **({} if scope == F.EVERYONE else {"scope": scope}), **({"waiting": True} if scope in waiting else {})})
        return out

    def labels_error(self, slot: CamSlot | None = None) -> dict | None:
        """T214: the stable labels' thread errors ({"count", "last", "gave_up"}), None while there were none."""
        sl = (slot or self.slots[0]).labels.stable
        if sl is None or not sl.errors:
            return None
        return {"count": sl.errors, "last": sl.error, "gave_up": sl.gave_up}

    def state(self) -> dict:
        st = self.system.loop.state()
        if "tracks" in st:
            st["tracks"] = self.labels.annotate(st["tracks"])
        return {"type": "state", "state": {**st, "camera": self.camera(), "cameras": self.cameras(), "stt": self.stt is not None,
                                           "labels_error": self.labels_error(), "engine_note": ENGINES.note(),      # T236
                                           "control_url": self.control_url,      # T250 (C-57, C-82): the dashboard's link and QR code
                                           "ptt_yield": True,      # T279: this server takes the dashboard's {"type":"ptt"} (PttYield)
                                           **({"camera_names": self.cam_names.all()} if getattr(self, "cam_names", None) else {}),
                                           **({"slots": self.slots_info()} if self.multi else {})}}      # step 7: the camera grid

    def ensure_state_task(self) -> None:
        """T214: one task builds the state once per tick and gives the same message to every dashboard (it ends when the last one leaves)."""
        if self.state_task is None or self.state_task.done():
            self.state_task = asyncio.get_running_loop().create_task(self._state_loop())

    def build_state(self) -> Encoded:
        """A worker thread: the state message, already encoded. T219: building it takes the loop's, the focus's and the labels' locks, which
        the watch loop holds for a while (SAM, relinking); on the event loop that stalled every request and socket (M143: 0.2-0.4 s for a
        favicon). T267 (C3, W39): it no longer waits for them either: the focus keeper (`focus.FocusView`) and the labels
        (`PersonLabels.names`) answer from the snapshot of their last step while a step holds the lock; the loop's own lock guards copies
        only."""
        enc = Encoded(self.state())
        enc.text()
        return enc

    async def _state_loop(self) -> None:
        aio = asyncio.get_running_loop()
        lag_logged = -math.inf
        while self.dashboards:
            try:
                self.last_state = await aio.run_in_executor(None, self.build_state)
                for d in list(self.dashboards):
                    d.send(self.last_state)
            except Exception as e:  # noqa: BLE001 - one bad reading must not end the ticker
                print(f"live: state ticker: {type(e).__name__}: {e}", flush=True)
            t = time.monotonic()
            await asyncio.sleep(STATE_EVERY_S)
            lag = time.monotonic() - t - STATE_EVERY_S      # T219: how late the event loop woke this task
            if lag > LOOP_LAG_LOG_S and t - lag_logged > 10.0:
                lag_logged = t
                print(f"[lv-live] event loop lag {lag * 1000:.0f} ms (threads: {threading.active_count()})", flush=True)

    # ---------------------------------------------------------------- "Show how it works" (T228)
    def overlay_set(self, conn: Conn, on: bool, slot: CamSlot | None = None) -> None:
        """A page switched the overlay on or off (event-loop thread). On: it gets every row now and the overlay at the next tick.
        Step 6: the overlay of `slot` (a camera page: its own slot; a dashboard: the `cam` it names; else slot 0)."""
        if on:
            slot = slot or self.slot_of(conn) or self.slots[0]
            if conn.overlay_slot is not None and conn.overlay_slot is not slot:
                conn.overlay_slot.overlay_subs.discard(conn)
            conn.overlay_slot = slot
            conn.overlay_seen = False
            slot.overlay_subs.add(conn)
            if slot.overlay_task is None or slot.overlay_task.done():
                slot.overlay_task = asyncio.get_running_loop().create_task(self._overlay_loop(slot))
        else:
            self.overlay_drop(conn)
            conn.overlay_msg = None

    def overlay_drop(self, conn: Conn) -> None:
        """The page leaves every slot's overlay (its switch went off, or its socket closed)."""
        for s in self.slots:
            s.overlay_subs.discard(conn)
        conn.overlay_slot = None

    def build_overlay(self, force: bool, snapshot: bool, slot: CamSlot | None = None) -> tuple[dict | None, list[dict]]:
        """A worker thread: the overlay message (None when nothing changed) and the decision rows to send (`snapshot`: all of them)."""
        slot = slot or self.slots[0]
        return slot.overlay.build(force), (slot.board.snapshot() if snapshot else slot.board.changed())

    async def _overlay_loop(self, slot: CamSlot | None = None) -> None:
        """One task builds the overlay and the changed decision rows (at most OVERLAY_EVERY_S apart) for every page that switched it on; it ends
        when the last one leaves. The JSON is made once for all sockets. Step 6: one task per slot."""
        slot = slot or self.slots[0]
        aio = asyncio.get_running_loop()
        while slot.overlay_subs:
            t0 = time.monotonic()
            try:
                subs = list(slot.overlay_subs)
                new = [c for c in subs if not c.overlay_seen]
                msg, rows = await aio.run_in_executor(None, self.build_overlay, bool(new), False, slot)
                if new:
                    _, snap = await aio.run_in_executor(None, self.build_overlay, False, True, slot)
                    for c in new:
                        c.overlay_seen = True
                        for row in snap:
                            c.send({"type": "decision", "row": row})
                if msg is not None:
                    enc = Encoded(msg)
                    enc.text()
                    for c in subs:
                        c.send(enc)
                for row in rows:
                    if new and any(r["key"] == row["key"] for r in snap):      # the new pages have this row from the snapshot
                        targets = [c for c in subs if c not in new]
                    else:
                        targets = subs
                    enc = Encoded({"type": "decision", "row": row})
                    for c in targets:
                        c.send(enc)
            except Exception as e:  # noqa: BLE001 - one bad reading must not end the ticker
                print(f"live: overlay ticker: {type(e).__name__}: {e}", flush=True)
            await asyncio.sleep(max(0.0, OVERLAY_EVERY_S - (time.monotonic() - t0)))

    # ---------------------------------------------------------------- the boxes with every frame (T243, C-76)
    def ensure_tracks_relay(self, slot: CamSlot | None = None) -> None:
        """Start the thread that sends {"type":"tracks"} to every viewer (/ws/video) once per tracker result (at most OVERLAY_EVERY_S
        apart), whatever "Show how it works" says. A thread of its own, not the event loop. T267 (C3, W40): `labels.annotate` and
        `focus.active` no longer wait for the locks the watch loop and the stable labels hold (they answer from their snapshots).
        Step 6: one thread per slot."""
        slot = slot or self.slots[0]
        if getattr(slot.system.loop, "tracks", None) is None or (slot.tracks_thread is not None and slot.tracks_thread.is_alive()):
            return
        slot.tracks_thread = threading.Thread(target=self._tracks_run, args=(slot,), name="tracks-relay", daemon=True)
        slot.tracks_thread.start()

    def _tracks_run(self, slot: CamSlot | None = None) -> None:
        slot = slot or self.slots[0]
        last_t = None
        while not self.tracks_stop.wait(OVERLAY_EVERY_S):
            aio = self.aio
            if aio is None or not slot.video.viewers:
                continue
            try:
                msg = slot.overlay.tracks_message(last_t)
                if msg is None:
                    continue
                last_t = msg["t"]
                text = json.dumps(jsonable_encoder(msg))
                aio.call_soon_threadsafe(slot.video.publish_tracks, text)
            except RuntimeError:      # the event loop is closed
                return
            except Exception as e:  # noqa: BLE001 - one bad reading must not end the thread
                slot.tracks_errors += 1
                if slot.tracks_errors == 1 or slot.tracks_errors % 100 == 0:
                    print(f"[lv-live] tracks relay: {type(e).__name__}: {e} ({slot.tracks_errors} so far)", flush=True)

    # ---------------------------------------------------------------- pre-synthesis of the alert sentences (T210)
    def likely_alert_texts(self) -> list[str]:
        """Exactly the sentences the pages will speak for alerts of the rules now in force: `speech.alert_text` (= the pages' alertText) of
        the alert as `normalise_alert` sends it. The loop's alert of a scoped rule carries the scope as `person` ("P2 is drinking"); an
        everyone rule's alert has no `person` (loop._who), so its one sentence is "Someone is waving" / "Alert: door opens".
        T251 (T244 left it): the forms that are never spoken (one per person in view, "everyone is ...") are no longer made. Called by the
        pre-synthesis thread (any thread)."""
        out: list[str] = []
        for w in [it for s in self.slots for it in list(s.system.loop.items)]:      # step 6: every camera's rules
            scope = getattr(w, "scope", None) or F.EVERYONE
            person = None if scope == F.EVERYONE else scope
            text = speech.alert_text({"rule": w.label, "scope": person or F.EVERYONE, "person": person})
            if text not in out:
                out.append(text)
        return out

    def kick_presynth(self) -> None:
        pre = getattr(self.tts, "presynth", None)
        if pre is not None:
            pre.kick()

    def activity(self) -> dict:
        """Item 7, R2 M4: {"last_person_wall", "last_motion_wall"}: the newest of every camera slot (any camera seeing someone keeps
        the service awake), None when no slot has one. Whatever `?cam=` the state was asked for."""
        def newest(values) -> float | None:
            got = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            return max(got) if got else None
        return {"last_person_wall": newest(getattr(getattr(s.system.loop, "tracks", None), "last_person_wall", None) for s in self.slots),
                "last_motion_wall": newest(s.health.last_motion_wall for s in self.slots)}

    def names_on(self, slot: CamSlot | None = None) -> dict[str, str]:
        """5 Dec 2026: label -> name of the named people on camera `slot` now (slot 0: the face memory's own labels; another camera:
        its FaceNamer). {} without a face memory."""
        slot = slot or self.slots[0]
        try:
            if slot.index != 0:
                return slot.namer.names() if slot.namer is not None else {}
            if self.faces is None or not hasattr(self.faces, "aliases"):
                return {}
            return {d["label"]: n for n, d in self.faces.aliases().items() if d.get("label")}
        except Exception:  # noqa: BLE001 - no names is never an error
            return {}

    def state_extra(self, slot: CamSlot | None = None) -> dict:
        """What /api/state adds to the loop's state: the camera, and the tracker result with the people's labels. Step 7: of `slot`
        (?cam=); with several cameras also `cam` (its index), `cam_name` and `slots` (GET /api/cameras)."""
        slot = slot or self.slots[0]
        tracks = getattr(slot.system.loop, "tracks", None)
        extra: dict = {"camera": self.camera(slot), "cameras": self.cameras(), "labels_error": self.labels_error(slot),
                       "control_url": self.control_url,      # T250/T251 (C-57, section 4.1): "" when unset, as in state()
                       "stt": self.stt is not None,      # T282: as in state(); the e2e skips its push-to-talk checks when False
                       # item 5: {state, since_s, dark_ok, detail} of the slot (slot 0: `health`)
                       "camera_health": self.health.snapshot(time.monotonic()) if slot.index == 0 else slot.health.snapshot(time.monotonic()),
                       "latency": self.latency.summary(),      # latency study L1: p50 / p95 of the last 50 alerts' stages
                       # item 7: wall times (epoch s) of the last person seen and the last motion; lv-control's idle sleep reads them
                       "activity": self.activity()}
        names = getattr(self, "cam_names", None)
        if names is not None:      # camera slot key -> name ("0": slot 0, "1": slot 1, ...)
            extra["camera_names"] = names.all()
        if self.multi:
            extra.update(cam=slot.index, cam_name=self.slot_name(slot), slots=self.slots_info())
        if tracks is not None:
            extra["tracks"] = slot.labels.annotate(tracks.latest())
        if self.faces is not None:      # T229: what the face memory holds (counts only) for the chips and the Settings panel
            named = self.faces.aliases() if hasattr(self.faces, "aliases") else {}      # item 11: opt-in names, for the people chips and the privacy panel (this page only)
            extra["faces"] = {"retention": self.faces.retention, "counts": self.faces.counts(), "people": len(self.faces.people),
                              "persisted": bool(self.faces.store is not None and self.faces.store.enabled),
                              "names": self.names_on(slot), "named": sorted(named),
                              # the named people with their consent records (UI Settings, People)
                              "people_named": [{"name": n, "label": d["label"], "consent": d.get("consent")} for n, d in sorted(named.items())]}
        return extra

    # ---------------------------------------------------------------- speech (T187)
    async def handle_speech(self, conn: Conn, data: bytes, rx: tuple[float, float] | None = None) -> None:
        """One utterance from a page: parse and decode it, transcribe it off the event loop, answer `conn` with
        {"type":"transcript","seq","text","stt_s","audio_s"} or {"type":"transcript","seq","error"}, and tell the dashboards the
        latency ({"type":"event","event":{"type":"stt","stt_s",...}}). The audio is not kept: it is dropped when this returns.
        T279: `rx` = (monotonic s, wall ms) of the message's arrival: the reply carries t_rx_ms, and the writer adds t_tx_ms and srv_ms
        (`stamp_reply`); the log line has the wait for the engine and the time from the arrival to the reply."""
        rx = rx or (time.monotonic(), time.time() * 1000.0)
        timing = {"t_rx_ms": round(rx[1], 1), RX_MONO: rx[0]}
        seq = None
        reserved = False
        t_run = [None]

        def transcribe(audio: bytes, mime: str) -> dict:
            t_run[0] = time.monotonic()      # the executor started it (a full pool would show as wait_ms)
            return self.stt.transcribe(audio, mime)

        try:
            hdr, audio = speech.parse_speech_message(data)
            seq = hdr["seq"]
            if self.stt is None:
                raise speech.SpeechError("speech recognition is off (LV_STT=0)")
            self.stt.reserve()
            reserved = True
            res = await asyncio.get_running_loop().run_in_executor(None, transcribe, audio, hdr["mime"])
        except speech.SpeechError as e:
            self.bad_speech += 1
            self.reply_transcript(conn, {"type": "transcript", "seq": seq, "error": str(e), **timing})
            return
        except Exception as e:  # noqa: BLE001 - an engine failure is reported to the page, the socket stays up
            print(f"live: stt: {type(e).__name__}: {e}", flush=True)
            self.reply_transcript(conn, {"type": "transcript", "seq": seq, "error": "speech recognition failed", **timing})
            return
        finally:
            if reserved:
                self.stt.release()
        done = time.monotonic()
        wait_ms = round(((t_run[0] or rx[0]) - rx[0]) * 1000.0)
        print(f"[lv-live] stt seq={seq} {conn.kind} audio_s={res['audio_s']:.2f} stt_s={res['stt_s']:.3f} chars={len(res['text'])} "
              f"wait_ms={wait_ms} rx_to_reply_ms={round((done - rx[0]) * 1000.0)} out_queue={len(conn.out)}", flush=True)
        self.heard.append((_norm_words(res["text"]), self.clock(), conn))      # T237: an answer to this text is spoken (asked_by_voice)
        self.reply_transcript(conn, {"type": "transcript", "seq": seq, **res, "kind": self.transcript_kind(res["text"]), **timing})      # T243 (C-34)
        for d in list(self.dashboards):
            d.send({"type": "event", "event": {"type": "stt", "stt_s": res["stt_s"], "audio_s": res["audio_s"], "source": conn.kind}})

    def ptt(self, conn: Conn, on: bool) -> None:
        """T279: a dashboard holds push-to-talk (on) or its utterance is answered (off): the cameras are told when the yield changes."""
        msg = self.ptt_yield.set(conn.id, on)
        if msg is not None:
            for cam in list(self.cams.values()):
                cam.send(msg)

    def reply_transcript(self, conn: Conn, msg: dict) -> None:
        """T276: a transcript for a socket that has closed is kept for its session's next /ws/events socket; else it is sent.
        T279: the camera frames may flow again (the reply leaves before them)."""
        self.ptt(conn, False)
        if conn.closed:
            self.keep_reply(conn, msg)
        else:
            conn.send(msg)

    def keep_reply(self, conn: Conn, msg: dict) -> bool:
        """T276: keep `msg` for KEPT_REPLY_S, keyed by the dashboard's session (a key-header socket has none: the reply is dropped)."""
        if conn.kind != "dashboard" or not conn.session_key:
            return False
        now = self.clock()
        self._prune_replies(now)
        kept = self.kept_replies.setdefault(conn.session_key, [])
        kept.append((now, msg))
        del kept[:-KEPT_REPLY_MAX]
        print(f"[lv-live] stt seq={msg.get('seq')} the dashboard socket had closed: the reply waits {KEPT_REPLY_S:g} s for its next one",
              flush=True)
        return True

    def take_replies(self, session_key: str | None) -> list[dict]:
        """T276: the replies kept for this session (each delivered once), oldest first; the expired ones are dropped."""
        self._prune_replies(self.clock())
        return [m for _, m in self.kept_replies.pop(session_key, [])] if session_key else []

    def _prune_replies(self, now: float) -> None:
        for k in list(self.kept_replies):
            fresh = [(t, m) for t, m in self.kept_replies[k] if now - t <= KEPT_REPLY_S]
            if fresh:
                self.kept_replies[k] = fresh
            else:
                del self.kept_replies[k]

    def asked_by_voice(self, text: str) -> bool:
        """T237: `text` (a question being answered) is a transcript a page got in the last HEARD_MAX_AGE_S, i.e. the user said it: only then
        is the answer read aloud (the `voice` flag of the `memory_answer` event). A typed question is answered on screen only."""
        return self.voice_conn(text, any_conn=True) is not None

    def voice_conn(self, text: str, any_conn: bool = False):
        """T243 (C-33): the connection whose transcript `text` was (the newest within HEARD_MAX_AGE_S), None for a typed one. `any_conn`:
        True when the transcript was heard but the connection is not known."""
        t, now = _norm_words(text), self.clock()
        if not t:
            return None
        for h, at, conn in reversed(list(self.heard)):
            if h == t and now - at <= HEARD_MAX_AGE_S:
                return conn if conn is not None or not any_conn else True
        return None

    def transcript_kind(self, text: str) -> str:
        """T243 (C-34): "question" (a question about the past), "instruction" (a shape the instant planner accepts that adds or removes a
        rule), or "unclear" (anything else: noise Whisper made words of, a replace, a clear). The pages send the first two by themselves;
        "unclear" waits for a tap, so a mis-heard sentence never becomes a rule or clears the rules. T250: T242's "stop watching P1" (a clear
        of one person's rules) is an instruction; a clear of everyone's rules stays "unclear" (screen F asks first)."""
        t = " ".join(str(text or "").split())
        if not _norm_words(t):
            return "unclear"
        if M.is_question(t):
            return "question"
        try:
            scope, ptext = F.split_scope(t, getattr(getattr(self.system.loop, "focus", None), "selected", None))
        except F.FocusError:
            scope, ptext = F.EVERYONE, t
        try:
            plan = fast_plan(ptext, [w.label for w in list(self.system.loop.items)])
        except Exception:  # noqa: BLE001 - not plannable by code: unclear
            plan = None
        if plan is None:
            return "unclear"
        return "instruction" if plan.mode in ("add", "remove") or (plan.mode == "clear" and scope != F.EVERYONE) else "unclear"

    @property
    def stopping(self) -> bool:
        """T237: a stop was announced within STOPPING_HOLD_S (a container still up after that is one whose stop failed: pages may come back)."""
        return self.stopping_at is not None and self.clock() - self.stopping_at < STOPPING_HOLD_S

    def announce_stopping(self) -> int:
        """T237 (event-loop thread): the system is being stopped. Every camera page and dashboard gets {"type":"stopping"} and its socket
        is closed with CLOSE_STOPPING once that was sent; the video sockets are closed. The pages then show "Stopped - press Start in the
        app" and reconnect only on a tap, so no open page wakes the app after the stop. -> the number of sockets told."""
        self.stopping_at = self.clock()
        conns = [*self.cams.values(), *self.dashboards]
        for c in conns:
            c.send({"type": "stopping"})

        async def close_all() -> None:
            await asyncio.sleep(0.3)      # the writer tasks send the message first
            for c in conns:
                await c.close(CLOSE_STOPPING)
            for v in self.viewers():
                try:
                    await v.ws.close(code=CLOSE_STOPPING)
                except Exception:  # noqa: BLE001, S110 - already closed
                    pass
        task = asyncio.get_running_loop().create_task(close_all())
        self.bg.add(task)
        task.add_done_callback(self.bg.discard)
        print(f"[lv-live] stopping: {len(conns)} page(s) told, {len(self.viewers())} video socket(s) closed", flush=True)
        return len(conns)

    def viewers(self) -> list:
        """The video sockets of every slot."""
        return [v for s in self.slots for v in list(s.video.viewers)]

    async def close_cookie_sockets(self, key: str) -> int:
        """T243 (C-65): close (4401) every camera, dashboard and video socket that was opened with a session cookie, not the key header."""
        socks = [c.ws for c in [*self.cams.values(), *self.dashboards]] + [v.ws for v in self.viewers()]
        n = 0
        for ws in socks:
            if ws is None or key_ok(key, ws.headers.get("x-lv-key")):
                continue
            n += 1
            try:
                await ws.close(code=CLOSE_UNAUTHORISED)
            except Exception:  # noqa: BLE001, S110 - already closed
                pass
        return n

    def start_speech(self, conn: Conn, data: bytes) -> None:
        """Transcribe in a task, so the socket keeps receiving frames meanwhile. T279: called as the message arrives: its receive time."""
        task = asyncio.get_running_loop().create_task(self.handle_speech(conn, data, rx=(time.monotonic(), time.time() * 1000.0)))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)


class TzAsker:
    """T204: the memory asker with the zone of the request being served (header X-LV-Tz) passed through. Without a zone, the page's
    `tz_offset_min` counts when it is not the route's default 0; else the newest dashboard offset (`page_offset()`, JavaScript's
    getTimezoneOffset(), as the loop keeps it: a spoken question has no zone of its own); else the Asker's default zone."""

    def __init__(self, asker: M.Asker, page_offset=None) -> None:
        self.asker = asker
        self.page_offset = page_offset

    def ask(self, text: str, tz_offset_min: int | None = None, session: str | None = None, tz: str | None = None) -> dict:
        tz = tz or _ASKER_TZ.get()
        if tz is None and not tz_offset_min and self.page_offset is not None:
            js = self.page_offset()
            if isinstance(js, int) and not isinstance(js, bool):
                return self.asker.ask(text, -js, session, tz)      # the memory counts minutes east of UTC
        return self.asker.ask(text, None if tz is None and not tz_offset_min else tz_offset_min, session, tz)


CALIBRATION_FILE = "calibration.json"


class FeedbackCalibration:
    """Item 1: alert ratings (`alert_feedback` hub events) drive the per-rule threshold calibrator (`sensitivity.Calibrator`).
    One alert counts once: a rating that repeats the alert's verdict is skipped; a changed verdict takes the earlier step back, then
    applies the new one (`Calibrator.rate(prev=...)`). The verdicts already counted are seeded from the history's feedback table (the source of truth across restarts). The update runs
    on a thread of its own (the calibrator writes its JSON file), never on the emitting thread or the event loop."""

    def __init__(self, loop, calibrator: SENS.Calibrator, history=None) -> None:
        self.loop, self.cal = loop, calibrator
        self.loops = [loop]      # docs/MULTICAM_DESIGN.md step 6: every camera's loop (rule ids carry the camera key, so one calibrator)
        self.lock = threading.Lock()
        self.rated: dict[str, str] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lv-calib")
        ratings = getattr(history, "ratings", None)
        if callable(ratings):
            try:
                for r in reversed(ratings(limit=5000)):      # oldest first: the newest verdict of an alert stays
                    if r.get("id") and r.get("verdict") in ("true", "false"):
                        self.rated[r["id"]] = r["verdict"]
            except Exception as e:  # noqa: BLE001 - without the seed a re-rating may count again; the server goes on
                print(f"[lv-live] calibration: ratings not read ({type(e).__name__})", flush=True)

    def on_event(self, ev: dict) -> None:
        if ev.get("type") == "alert_feedback":
            self.pool.submit(self.apply, dict(ev))

    def _rule(self, rid: str):
        for loop in list(self.loops):
            rule_id = getattr(loop, "rule_id", None)
            if not callable(rule_id):
                continue
            for w in list(getattr(loop, "items", None) or []):
                try:
                    if rule_id(w) == rid:
                        return w
                except Exception:  # noqa: BLE001, S112 - a rule without the fields is skipped
                    continue
        return None

    def apply(self, ev: dict) -> bool:
        """-> True when the calibrator took the rating."""
        aid, verdict, rid = ev.get("id"), ev.get("verdict"), ev.get("rule_id")
        if not aid or not rid or verdict not in ("true", "false"):
            return False
        with self.lock:
            prev = self.rated.get(aid)
            if prev == verdict:
                return False
            self.rated[aid] = verdict
        it = self._rule(rid)
        text = " ".join(x for x in (ev.get("label"), getattr(it, "label", None), getattr(it, "question", None)) if x)
        try:      # m11: a changed verdict takes the earlier one back first (one alert counts once)
            self.cal.rate(rid, verdict, tier_name=getattr(it, "tier", None) or None, life_safety=SENS.is_life_safety(text), prev=prev)
        except Exception as e:  # noqa: BLE001 - a calibration failure must not affect the watch
            print(f"[lv-live] calibration: {type(e).__name__}", flush=True)
            return False
        return True

    def flush(self, timeout: float = 5.0) -> None:
        """Waits for the updates handed over so far (tests, shutdown)."""
        self.pool.submit(lambda: None).result(timeout)

    def stop(self) -> None:
        self.pool.shutdown(wait=False)


def make_asker(system, history, memory_v2: dict | None = None):
    """T199: the question-answerer of the person memory, on the proposer's JSON call (the resident Qwen3-VL, behind the GPU lock when the
    backend is gated); None when there is no memory or the backend cannot answer JSON. T305: with `memory_v2` ({"keyframes": a
    keyframes.KeyframeStore or None, "relook": `relook(frames, prompt, span_s)` or None}) the asker is v2 (`memory.PastAsker`): free
    descriptions, event anchors, a re-look at the keyframes; searches every session within retention (history.keep_days)."""
    mem = getattr(history, "memory", None)
    ask = getattr(getattr(system.loop, "be", None), "ask", None)
    if mem is None or not callable(ask):
        return None
    def model_json(system_prompt: str, user: str, schema: dict) -> str:
        return ask(system_prompt, user, schema, "memory_ask")
    if memory_v2 is not None:
        return M.PastAsker(mem, model_json, keyframes=memory_v2.get("keyframes"), relook=memory_v2.get("relook"),
                           keep_days=float(getattr(history, "keep_days", None) or 30), clip=memory_v2.get("clip"),      # T307: "clip"
                           verify=memory_v2.get("verify"))      # T308: the candidate moments checked by looking
    return M.Asker(mem, model_json)


def question_print(text: str) -> str:
    """T305: a question as the log may show it: its length and a short fingerprint, never the words."""
    return f"{len(text or '')} chars, id {hashlib.sha256((text or '').encode()).hexdigest()[:8]}"


ACK_LIMIT = (10, 600.0, 600.0)      # item 4: wrong or spent ack tokens: 10 in 10 min from one address lock /ack for 10 min


def load_dark_ok(path: pathlib.Path | None, keys: list[str]) -> list[bool]:
    """L11: the stored "a dark room is fine" setting of each camera key (False when absent or unreadable)."""
    try:
        got = json.loads(path.read_text()).get("dark_ok") if path is not None and path.is_file() else {}
    except (OSError, ValueError, AttributeError):
        got = {}
    got = got if isinstance(got, dict) else {}
    return [got.get(k) is True for k in keys]


def save_dark_ok(path: pathlib.Path | None, key: str, on: bool, commit=None) -> None:
    """L11: one camera's dark_ok into HEALTH_FILE (atomic), then a Volume commit. Without a history root: RAM only."""
    if path is None:
        return
    try:
        cur = json.loads(path.read_text()).get("dark_ok") if path.is_file() else {}
    except (OSError, ValueError, AttributeError):
        cur = {}
    cur = dict(cur) if isinstance(cur, dict) else {}
    cur[key] = bool(on)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps({"dark_ok": cur}))
        os.replace(tmp, path)
    except OSError as e:
        print(f"[lv-live] health settings: not saved ({type(e).__name__})", flush=True)
        return
    if commit is not None:
        try:
            commit()
        except Exception as e:  # noqa: BLE001 - the file is written; the next commit carries it
            print(f"[lv-live] health settings: commit failed ({type(e).__name__})", flush=True)


def make_notifier(live: Live, history, key: str) -> NT.Notifier | None:
    """Item 4: the notifier (watch/notify.py) when the history root exists and LV_NOTIFY is not "0", subscribed to the hub after `live`
    (so an alert without its own id gets the id `Live.normalise_alert` gave it). Its ack-link key is a subkey of the access key with a
    purpose of its own. Fail-safe: any error leaves the server without notifications (logged), never stops it."""
    hroot = getattr(history, "root", None)
    if hroot is None or os.environ.get("LV_NOTIFY", "1") == "0":
        return None
    commit = getattr(history, "commit", None)
    clip_bytes = getattr(history, "clip_bytes", None)

    def image(aid: str) -> bytes | None:
        return clip_bytes(aid, "thumb.jpg") if callable(clip_bytes) else None
    try:
        nt = NT.Notifier(pathlib.Path(hroot), _subkey(key, b"lv-live-notify-ack-v1"), image_fn=image,
                         commit=commit if callable(commit) else None)
    except Exception as e:  # noqa: BLE001 - notifications are optional; the live server runs without them
        print(f"[lv-live] notify: off ({type(e).__name__})", flush=True)
        return None

    def take(ev: dict, slot: CamSlot | None = None) -> None:
        if ev.get("type") == "alert" and not ev.get("id"):
            ev = {**ev, "id": live.alert_of_label.get(live.alert_key(slot, ev.get("label")))}
        sl = slot or live.slots[0]
        if ev.get("type") in ("alert", "routine_missed", "camera_health") and getattr(live, "multi", False):      # which camera
            ev = {**ev, "camera_name": (live.slot_name(sl) or f"Camera {sl.index + 1}")[:40]}
        elif ev.get("type") in ("alert", "routine_missed", "camera_health") and live.slot_name(sl):      # one camera with a name
            ev = {**ev, "camera_name": live.slot_name(sl)[:40]}
        tz = getattr(sl.system.loop, "tz_offset_min", None)
        if isinstance(tz, int) and "tz_offset_min" not in ev:      # 5 Dec 2026: the dashboard's time zone, for local times
            ev = {**ev, "tz_offset_min": tz}
        name = person_name(ev, slot)
        if name:
            ev = {**ev, "person_name": name}
        nt.on_event(ev)

    def person_name(ev: dict, slot: CamSlot | None) -> str | None:
        """5 Dec 2026: the name given to the alert's person (Settings, People) for the message, else None. On every camera
        (`Live.names_on`)."""
        p = ev.get("person")
        if ev.get("type") not in ("alert", "routine_missed") or not isinstance(p, str):
            return None
        return live.names_on(slot).get(p)
    for s in live.slots:      # docs/MULTICAM_DESIGN.md step 6: every camera's alerts
        s.system.hub.subscribe(take if s.index == 0 else (lambda ev, s=s: take(ev, s)))
    on = [c for c, ok in nt.configured().items() if ok]
    print(f"[lv-live] notify: channels configured: {', '.join(on) if on else 'none'}", flush=True)      # names only, never a value
    return nt


def make_suppressor(system, history, clip, env=None):
    """Item 2: the false-alarm memory (watch/suppress.py) on `system.loop.suppressor`, or None: no CLIP embedder (memory v2 off), no
    history, or LV_SUPPRESS=off. The bank is kept next to history.sqlite under the history key (RAM only without one). Rated alerts reach
    it as `alert_feedback` hub events; one background frame a minute sets the camera's threshold. Fail-safe: any error leaves it off."""
    from secondlook.watch import suppress as SUP
    mode = SUP.mode_from_env(env)
    if clip is None or history is None or mode == "off" or not hasattr(history, "clip_bytes"):
        why = "no CLIP" if clip is None else "no history" if history is None or not hasattr(history, "clip_bytes") else mode
        print(f"[lv-live] false-alarm memory: off ({why})", flush=True)
        return None
    try:
        key = getattr(history, "_key", None)
        root = getattr(history, "root", None)
        bank = SUP.AlarmBank(pathlib.Path(root) / SUP.BANK_FILE if root is not None else None, key)
        bank.load()
        sup = SUP.Suppressor(clip.embed_images, bank, mode=mode, ready=lambda: bool(getattr(clip, "ready", True)))
    except Exception as e:  # noqa: BLE001 - the server runs without the false-alarm memory
        print(f"[lv-live] false-alarm memory: off ({type(e).__name__})", flush=True)
        return None

    def take(ev: dict) -> None:
        if ev.get("type") == "alert_feedback":
            sup.on_feedback(ev, history)
    system.hub.subscribe(take)
    latest = getattr(system.buffer, "latest", None)
    if callable(latest):
        sup.start_sampler(latest)
    system.loop.suppressor = sup
    print(f"[lv-live] false-alarm memory: {mode}, bank {'encrypted on disk' if bank.path is not None else 'RAM only'}", flush=True)
    return sup


def create_live_app(system, key: str, history=None, event_gap_s: float | None = None, stt=None, embedder=None, tts=None,
                    faces=None, control_url: str | None = None, stop_post=None, memory_v2: dict | None = None,
                    server_log: CLOG.ServerLog | None = None, systems: list | None = None) -> FastAPI:
    """`system`: a build.Watch whose ingest source is a PushSource and whose hub has subscribe() (build.FanoutHub).
    `systems` (docs/MULTICAM_DESIGN.md steps 6-7): every camera's system, `system` first (default: `system.cameras` when it is a list,
    as scripts/modal_live.py sets it with LV_MULTI_CAM above 1; else `system` alone). Each is a camera slot (`CamSlot`): camera pages
    map to slots by their hello's cam_id (`CameraRegistry`, cam_slots.json under the history root), and the routes take `?cam=<slot>`.
    `control_url` (T245 / T251, C-57): the control app's https address (else env LV_CONTROL_URL): the state field `control_url`, and the
    dashboard's Stop is forwarded to its /api/c/live_stop by `stop_post(url, key) -> status code or None` (default: httpx, http_post_key).
    `history`: the history store; its /api/history routes are mounted (web.add_history_routes) and it is kept on app.state.history.
    `event_gap_s` (T176): seconds a rule's action must be absent before it alerts again (default loop.EVENT_GAP_S); an earlier
    sighting only grows the ongoing event. T192: `--event-gap-s` of scripts/run_watch.py sets it on the loop; the deployed server reads
    the env var LV_EVENT_GAP_S when the argument is None.
    `stt` (T187): a speech.Transcriber for the pages' push-to-talk, or None (speech recognition off).
    `embedder` (T203): a re-ID embedder (`embed(crops) -> (N, 512)`); with it a returning person keeps their label (`PersonLabels`).
    `tts` (T208): a tts.Synth for GET /api/tts (the spoken alerts), or None (LV_TTS=0: the route answers 503, the pages use the browser's voice).
    `faces` (T229): a face.FaceMemory (passive face memory, retention, forget); needs `embedder`; its routes are /api/faces/*.
    T250: scripts/modal_live.py passes LV_CONTROL_URL; `control_url` is sent in the state and status messages (section 4.1), "" when
    unset or not https.
    `memory_v2` (T305): {"keyframes", "relook"} for asker v2 (`make_asker`), or None (the T199 asker). POST /api/memory/forget
    ({"session": id} or {"all": true}) removes memory rows and keyframes, from RAM and disk."""
    if not key:
        raise ValueError("an access key is required")
    sys.setswitchinterval(float(os.environ.get("LV_SWITCH_S") or SWITCH_INTERVAL_S))      # T221: see StateSnapshot
    if systems is None:
        cams = getattr(system, "cameras", None)
        systems = list(cams) if isinstance(cams, list | tuple) and cams and cams[0] is system else [system]
    live = Live(system, key, history, stt, embedder, faces, systems=systems)
    hroot = getattr(history, "root", None)      # T243 (C-65): the session epoch is kept on the Volume, next to the history
    commit = getattr(history, "commit", None)
    live.registry = CameraRegistry(live.slots, pathlib.Path(hroot) / CAM_SLOTS_FILE if hroot is not None else None,
                                   on_write=commit if callable(commit) else None, on_change=live.slot_changed)      # step 6: slot -> camera page id
    auth = LiveAuth(key, epoch_path=pathlib.Path(hroot) / EPOCH_FILE if hroot is not None else None,
                    on_epoch=commit if callable(commit) else None)
    live.notifier = make_notifier(live, history, key)
    # item 9: the drawn zones (tracker rules) and privacy masks (painted in Ingest._store before any model, store or relay)
    zone_store = live.zones = ZN.ZoneStore(pathlib.Path(hroot) / ZONES_FILE if hroot is not None else None)
    health_path = pathlib.Path(hroot) / HEALTH_FILE if hroot is not None else None
    for s, on in zip(live.slots, load_dark_ok(health_path, [s.cam_key for s in live.slots]), strict=True):      # L11
        if on and getattr(s, "health", None) is not None:
            s.health.set_dark_ok(True)
    live.cam_names = CN.CameraNames(pathlib.Path(hroot) / CN.FILE if hroot is not None else None)      # UI: camera names (slot keys)
    cam_sessions = getattr(history, "camera_sessions", None)
    sessions = {"": history, **{c.camera_key: c for c in (cam_sessions() if callable(cam_sessions) else [])}} if history is not None else {}
    for s in live.slots:      # step 4: each camera's history session: its stats source and its kept name (camera_names.json)
        sess = sessions.get(s.cam_key)
        if sess is None:
            continue
        if getattr(sess, "camera", 0) is None:
            sess.camera = lambda s=s: live.camera_stats(s)
        name = live.cam_names.get(str(s.index))
        rename = getattr(history, "rename_camera", None)
        if name and callable(rename):
            rename(s.cam_key, name)
            if sess is not history:
                sess.camera_name = name
    for s in live.slots:      # step 6: each camera's zones under its camera key (slot 0: ZONE_CAM, as with one camera)
        s.system.loop.zone_store, s.system.loop.zone_key = zone_store, s.cam_key
        ingest = getattr(s.system, "ingest", None)
        if ingest is not None:
            ingest.masks = lambda k=s.cam_key: zone_store.get(k)
    # item 10: routine checks, decided at their deadline by a CPU timer
    live.routines = RT.RoutineStore(pathlib.Path(hroot) / RT.FILE if hroot is not None else None)
    # item 11: opt-in names; the face memory records each person's label per history session
    named_in = getattr(live.faces, "named_in", None)      # None without a face memory (or a stand-in without names)
    if named_in is not None:
        sid = getattr(history, "session_id", None)
        if isinstance(sid, str):
            live.faces.session_id = sid
        system.loop.named = named_in      # step 6: the face memory is the primary camera's: names are bound on slot 0 only
    # item 1: the per-rule calibrator (mode from LV_ACI, default shadow), next to the history; ratings reach it as hub events
    live.calibration = FeedbackCalibration(system.loop, SENS.Calibrator(path=pathlib.Path(hroot) / CALIBRATION_FILE if hroot is not None
                                                                         else None), history)
    live.calibration.loops = [s.system.loop for s in live.slots]      # step 6: the rule ids carry the camera key: one calibrator
    for s in live.slots:
        s.system.loop.calibrator = live.calibration.cal
        s.system.hub.subscribe(live.calibration.on_event)
    # item 2: needs memory v2's CLIP. Step 6: the primary camera's only (one bank file; the other cameras alert without it)
    live.suppressor = make_suppressor(system, history, (memory_v2 or {}).get("clip"))

    def retention_purge(keep_days: float) -> None:
        """R2 M5: each retention pass also drops the notifier's escalation rows and the false-alarm bank's ratings older than it."""
        cutoff = time.time() - float(keep_days) * 86400
        if live.notifier is not None:
            live.notifier.forget(before=cutoff)
        if live.suppressor is not None:
            live.suppressor.forget(before_wall=cutoff)
    if isinstance(getattr(history, "on_purge", None), list):
        history.on_purge.append(retention_purge)
    live.tts = tts
    live.snapshot = None
    curl = (control_url if control_url is not None else os.environ.get("LV_CONTROL_URL", "")).strip().rstrip("/")
    live.control_url = curl if curl.startswith("https://") and "?" not in curl and "#" not in curl else ""      # T251: https only
    stop_post = stop_post or http_post_key
    ccfg = CCFG.load()
    pairing = CAUTH.Pairing(_JsonMemory(), ccfg.pair_ttl_s, ccfg.pair_len)      # T251 (C-81): only the code's hash is kept
    if getattr(tts, "presynth", None) is not None:      # T210: the pre-synthesis asks the live state which sentences are likely
        tts.presynth.wanted = live.likely_alert_texts
        # T220: no sentence while a confirm is in flight (step 6: on any camera)
        tts.presynth.defer = lambda: any(bool(getattr(s.system.loop, "pending", None)) for s in live.slots)
    if event_gap_s is None and os.environ.get("LV_EVENT_GAP_S"):      # T192: the deployed server's setting (run_watch.py --event-gap-s)
        event_gap_s = float(os.environ["LV_EVENT_GAP_S"])

    def prepare_loop(loop) -> dict:
        """The live settings of one camera's loop (step 6: every slot's) -> its instruction context {"can_fast", "ticket_cv",
        "ticket_state"} for `make_submit`."""
        loop.add_rules = True      # T173: a new instruction adds a rule (the batch runs keep the replace default)
        loop.survive_errors = True      # T219: a failed window is reported; the loop thread (and every later instruction) lives on
        # T220: the common instructions are planned by code (plan.fast_plan), no model call, and applied at once on a thread of their own:
        # the loop thread applies instructions only between windows (a window takes up to seconds), a fast one need not wait for it.
        # `instruct_lock` keeps two instructions from running together (the loop thread's `_apply_pending` calls the wrapped `_instruct`).
        instruct_lock = threading.Lock()
        ticket_cv = threading.Condition()
        ticket_state = {"next": 0, "done": 0}
        can_fast = all(hasattr(loop, a) for a in ("be", "q", "_instruct", "clock")) and not getattr(loop, "deterministic", False)
        if can_fast:
            loop.be = FastPlanner(loop.be)
            raw_instruct = loop._instruct

            def locked_instruct(text: str, arrived: float, ticket: int | None = None) -> None:
                if ticket is not None:
                    with ticket_cv:
                        while ticket != ticket_state["done"]:
                            ticket_cv.wait()
                try:
                    with instruct_lock:
                        raw_instruct(text, arrived)
                finally:
                    if ticket is not None:
                        with ticket_cv:
                            ticket_state["done"] += 1
                            ticket_cv.notify_all()
            loop._instruct = locked_instruct
        if event_gap_s is not None or getattr(loop, "event_gap_s", None) is None:
            loop.event_gap_s = EVENT_GAP_S if event_gap_s is None else float(event_gap_s)      # T176
        cfg = loop.cfg      # T173: no scoring of a stream that stopped (the buffer keeps its last frames)
        if cfg.stale_s is None:
            loop.cfg = dataclasses.replace(cfg, stale_s=STALE_FRAME_S)
        return {"can_fast": can_fast, "ticket_cv": ticket_cv, "ticket_state": ticket_state, "instruct_lock": instruct_lock}

    loop_ctx = [prepare_loop(s.system.loop) for s in live.slots]
    asker = make_asker(system, history, memory_v2) if memory_v2 is not None else make_asker(system, history)      # T199 call unchanged
    if asker is not None and named_in is not None and hasattr(asker, "named"):      # item 11: "how often did Mom drink water?"
        asker.named = named_in
    if asker is not None and hasattr(asker, "keep_days") and isinstance(getattr(history, "on_keep_days", None), list):
        history.on_keep_days.append(lambda n, a=asker: setattr(a, "keep_days", float(n)))      # a new retention reaches the asker
    if asker is not None:
        asker = TzAsker(asker, page_offset=lambda: getattr(system.loop, "tz_offset_min", None))
    keyframes = (memory_v2 or {}).get("keyframes")
    def camera_parts(cam):      # step 7: web.create_app's `?cam=` resolver: (loop, buffer) of the slot, None for an unknown one
        s = live.slot_at(cam)
        return None if s is None else (s.system.loop, s.system.buffer)
    app = web.create_app(system.loop, system.hub, system.buffer, history, state_extra=live.state_extra, asker=asker, acked=live.acked_ids,
                         cameras=camera_parts)

    def answer_question(text: str, tz: str | None = None) -> None:
        """T199: a spoken or typed question about the past ("what did P2 do ..."): answered from the person memory in a thread (the
        model call takes seconds) and sent to the pages as a `memory_answer` event whose `say` the dashboard reads aloud."""
        try:
            t_ask = time.perf_counter()
            res = asker.ask(text, tz=tz)
            # T237: `voice`: the pages read the answer aloud only for a question the user asked by voice
            ev = {"answer": res["answer"], "say": res["spoken"], "observed": res["observed"], "n": len(res["rows"]), "voice": live.asked_by_voice(text)}
            if res.get("path") == "count":      # item 10: the dashboards show the count, its times and thumbnails
                ev.update({k: res.get(k) for k in ("path", "count", "times_ms", "thumbs")})
            if memory_v2 is not None:      # T305: counts and timings only (the question as length and fingerprint)
                print(f"live: memory ask v2: {question_print(text)}, {res.get('path')}, rows {len(res['rows'])}, frames "
                      f"{res.get('frames', 0)}, re-look {bool(res.get('relook'))}, {1000 * (time.perf_counter() - t_ask):.0f} ms", flush=True)
        except M.AskError as e:      # T243 (C-33): an error answer is spoken too when the question was spoken
            ev = {"answer": str(e), "say": str(e), "observed": False, "n": 0, "voice": live.asked_by_voice(text)}
        except Exception as e:  # noqa: BLE001 - a model or store failure is answered, the server goes on
            print(f"live: memory ask: {type(e).__name__}", flush=True)      # T243 (C-30): not the message (it may quote the question)
            ev = {"answer": "Sorry, I could not look that up.", "say": "Sorry, I could not look that up.", "observed": False, "n": 0,
                  "voice": live.asked_by_voice(text)}
        rel = getattr(system.loop, "_rel", None)
        system.hub({"type": "memory_answer", "t": rel() if callable(rel) else 0.0, "question": text.strip(), **ev})

    questions: queue.Queue = queue.Queue()
    q_state = {"open": 0, "worker": None}      # T214: one worker answers the questions; at most QUESTION_QUEUE are open (answering or waiting)
    q_lock = threading.Lock()

    def question_worker() -> None:
        while True:
            text, tz = questions.get()
            try:
                answer_question(text, tz)
            finally:
                with q_lock:
                    q_state["open"] -= 1

    def ask_later(text: str, tz: str | None) -> None:
        with q_lock:
            if q_state["open"] >= QUESTION_QUEUE:
                busy = True
            else:
                busy = False
                q_state["open"] += 1
                if q_state["worker"] is None:
                    q_state["worker"] = threading.Thread(target=question_worker, name="memory-ask", daemon=True)
                    q_state["worker"].start()
        if busy:
            rel = getattr(system.loop, "_rel", None)
            msg = "I am still answering. Ask again in a moment."
            system.hub({"type": "memory_answer", "t": rel() if callable(rel) else 0.0, "question": text.strip(), "answer": msg, "say": msg,
                        "observed": False, "n": 0, "voice": live.asked_by_voice(text)})
            return
        questions.put((text, tz))

    def add_routine(routine: RT.Routine, text: str | None = None, slot: int = 0) -> RT.Routine:
        """Store a routine of camera `slot`. A person that is neither a P-label nor a name given in the face memory is refused (it
        would count 0 and be reported missed every day): ValueError."""
        if routine.person and not RT.LABEL.match(routine.person):
            known = live.faces.aliases() if named_in is not None else {}
            if not any(n.lower() == routine.person.lower() for n in known):
                raise ValueError(f"no one is named {routine.person}: name a person on the People page first, or use P1, P2, ...")
        routine.slot = int(slot or 0)
        live.routines.add(routine)
        rel = getattr(system.loop, "_rel", None)
        system.hub({"type": "routine_added", "t": rel() if callable(rel) else 0.0, "routine": live.routines.to_dict(routine),
                    **({"text": text.strip()} if text else {})})
        return routine

    def routine_count(r: RT.Routine, lo_ms: int, hi_ms: int) -> int:
        """Item 10: the occurrences of the routine's action in [lo_ms, hi_ms): the memory rows that hold every word of it (watch-rule
        rows first, else activity notes; counting.count_from_rows) of its person (a P-label, an opt-in name's sessions, or anyone),
        on the routine's own camera (its slot's history sessions: P-labels of two cameras are different people)."""
        mem = getattr(history, "memory", None)
        if mem is None:
            return 0
        people: list = [None]
        if r.person and re.fullmatch(r"P\d+", r.person):
            people = [r.person]
        elif r.person:
            known = live.faces.aliases() if named_in is not None else {}
            hit = next((d for n, d in known.items() if n.lower() == r.person.lower()), None)
            people = list(hit["person_ids"]) if hit else []
        sessions: list = [None]
        of_cam = getattr(history, "camera_session_ids", None)
        if callable(of_cam):
            key = live.slots[r.slot].cam_key if r.slot < len(live.slots) else f"cam{r.slot}"
            sessions = of_cam(key, lo_ms / 1000.0, hi_ms / 1000.0)
        rows: list = []
        for sid in sessions:
            for who in people:
                if who is not None and "@" in who and sid is not None and who.split("@", 1)[1] != sid:
                    continue
                rows += mem.search(r.what, sources=COUNT.RULE_SOURCES + COUNT.NOTE_SOURCES, lo=lo_ms, hi=hi_ms, session=sid,
                                   person=who, limit=500, all_words=True)
        runs, _basis = COUNT.count_from_rows(rows)
        return len(runs)

    def routine_tick(now_s: float | None = None) -> list[dict]:
        """Item 10: the routines whose deadline passed today are decided (once per local day); a missed one is a `routine_missed` event
        (the dashboards and the notifier)."""
        evs = live.routines.due(time.time() if now_s is None else now_s, routine_count)
        rel = getattr(system.loop, "_rel", None)
        for ev in evs:
            system.hub({**ev, "t": rel() if callable(rel) else 0.0})
        return evs

    routine_stop = threading.Event()

    def routine_start() -> None:
        def run() -> None:
            while not routine_stop.wait(ROUTINE_TICK_S):
                try:
                    routine_tick()
                except Exception as e:  # noqa: BLE001 - the next tick tries again
                    print(f"[lv-live] routines: {type(e).__name__}", flush=True)
        threading.Thread(target=run, name="routines", daemon=True).start()

    app_routines = {"add": add_routine, "count": routine_count, "tick": routine_tick}

    def slot_names(slot: CamSlot, text: str) -> str:
        """Item 11 on camera `slot`: the opt-in names of `text` replaced by their live labels on that camera (5 Dec 2026: another camera's
        come from its FaceNamer; without one, a sentence there that names someone is a PlanError)."""
        if slot.index != 0:      # 5 Dec 2026: that camera's labels of the named people (its FaceNamer)
            hits = slot.namer.named_in(text) if slot.namer is not None else named_in(text)
            if hits and slot.namer is None:
                raise PlanError(NAMES_PRIMARY_ONLY)
            return name_scope(text, hits)
        return name_scope(text, named_in(text))

    auto_cfg = AS.from_env()
    follow_asks: dict[int, dict] = {}       # camera slot -> the open "which one?" question {"text", "only", "cands", "at"}
    follow_waits: dict[int, threading.Thread] = {}      # camera slot -> the thread that looks for the people of waiting follows
    plain_submits: dict[int, object] = {}      # camera slot -> the loop's own submit (the planner queue), for the watcher

    def slot_of_loop(loop):
        return next((s for s in live.slots if s.system.loop is loop), None)

    def say_event(hub, kind: str, t_rel: float, text: str, say: str, **more) -> None:
        if callable(hub):
            hub({"type": kind, "t": t_rel, "text": text.strip(), "say": say, **more})

    def auto_select_text(loop, hub, text: str) -> str | None:
        """Follow without a tap (watch/auto_select.py). Who is meant, in this order: an answer to the open "which one?" question; a
        label or a name ("track Dad" arrives as "track P1"); "this person" / "him" / "me": the person of the alert the page showed
        (ABOUT), else the one person in view, else a question in words; a description ("the man in the red jacket"): picked among the
        tracked people (one multiple-choice read over the lettered frame); an object ("the dog"): located (one grounding call).
        A follow is a standing rule (loop.follow): it survives a tracker id switch and leaving the view, until Stop following. Nobody
        fits yet: a waiting follow that starts when they appear. -> the text to plan ("P<n>: ..." for a rule about the person), or
        None when nothing is left to plan (a follow alone, a question asked, a waiting follow)."""
        rel = getattr(loop, "_rel", None)
        t_rel = rel() if callable(rel) else 0.0
        if not auto_cfg.on or getattr(loop, "focus", None) is None or getattr(loop, "tracks", None) is None:
            return text
        slot = slot_of_loop(loop)
        si = slot.index if slot is not None else 0
        ask = follow_asks.get(si)
        if ask is not None and time.monotonic() - ask["at"] <= AS.ASK_TTL_S and AS.cancels(text):
            follow_asks.pop(si, None)
            say_event(hub, "auto_select", t_rel, ask["text"], "OK, I will not follow anyone for that.", selection_only=True,
                      cancelled=True)
            return None
        if ask is not None and time.monotonic() - ask["at"] <= AS.ASK_TTL_S and AS.answer_shaped(text):
            c = AS.resolve_choice(text, ask["cands"])
            if c is None:      # "the one in red": read among the candidates only
                try:
                    got = AS.pick(loop, f'{ask["text"]} ({text.strip()})', {x["track_id"] for x in ask["cands"]})
                except Exception as e:  # noqa: BLE001 - the question stays open; said below
                    print(f"[lv-live] auto-select: answer read failed: {type(e).__name__}: {e}"[:300], flush=True)
                    got = {"kind": "failed"}
                c = next((x for x in ask["cands"] if got["kind"] == "one" and x["track_id"] == got["person"]["id"]), None)
            if c is not None:
                follow_asks.pop(si, None)
                return chosen(loop, hub, ask["text"], t_rel, ask["only"], c["track_id"], "answer")
            say_event(hub, "auto_select_ask", t_rel, ask["text"], "I could not tell which one from that. " +
                      AS.ask_text(ask["cands"]), candidates=ask["cands"])
            return None
        if ask is not None and (time.monotonic() - ask["at"] > AS.ASK_TTL_S or not AS.answer_shaped(text)):
            follow_asks.pop(si, None)      # a new instruction (or a stale question): the question is dropped
        stop = AS.stop_target(text)
        if stop is not None:      # "stop tracking this person": the follow ends (the planner does not know follows)
            return stop_following(loop, hub, text, t_rel, stop)
        only = AS.selection_only(text)
        lab = AS.label_target(text)
        if lab is not None:      # "track P2" / "track Dad": that person, now or when they come back
            return follow_label(loop, hub, text, t_rel, lab)
        if not AS.needs_check(text):
            return text
        if AS.pointing(text):
            return pointed(loop, hub, text, t_rel, only)
        person = AS.follows_a_person(text) if only else AS.describes_a_person(text)      # "tell me" is not a description
        extra: dict = {}
        if not only:      # a rule: does it single out someone by description? (the route read; a plain rule is planned as before)
            if getattr(getattr(loop, "be", None), "route_yes", None) is None:
                return text
            try:
                r = AS.route(loop.be, text, auto_cfg.threshold)
            except Exception as e:  # noqa: BLE001 - an engine restart or a bad answer: planned as before
                print(f"[lv-live] auto-select: route call failed: {type(e).__name__}: {e}"[:300], flush=True)
                return text
            if not r["yes"]:
                return text
            extra = {"p_yes": r["p_yes"], "route_s": r["secs"]}
        if person and callable(getattr(getattr(loop, "be", None), "score_options", None)):
            return described(loop, hub, text, t_rel, only, extra)
        if getattr(getattr(loop, "be", None), "ground_text", None) is not None:
            return located(loop, hub, text, t_rel, only, extra)      # an object ("the red car"), or no multiple-choice read: one grounding call
        return text

    def stop_following(loop, hub, text: str, t_rel: float, target: str) -> str | None:
        """End follows: "all", a label, or the one meant ("this person" / a description): the only follow, else the only followed
        person in view. A label that is not followed goes on to the planner as before (it may mean that person's rules)."""
        allf = list(getattr(loop, "following", None) or {})
        follows = [k for k in allf if not k.startswith("look:")]
        if target == "all":
            gone = allf
        elif target.startswith("P"):
            if target not in follows:
                return text
            gone = [target]
        elif len(allf) == 1:
            gone = allf
        else:
            slot = slot_of_loop(loop)
            seen = set(slot.labels.visible()) if slot is not None else set()
            here = [k for k in follows if k in seen]
            gone = here if len(here) == 1 else []
        if not gone:
            say = ("Nobody is being followed." if not allf else
                   f"I am following {', '.join(follows) or 'someone not seen yet'}. Say which one, for example "
                   f"'stop following {follows[0] if follows else 'everyone'}'.")
            say_event(hub, "plan_error", t_rel, text, say, error=say, steps=[])
            return None
        for lb in gone:
            loop.unfollow(lb)
            if not lb.startswith("look:"):
                with contextlib.suppress(F.FocusError):
                    loop.focus.remove(lb)
        names = [lb for lb in gone if not lb.startswith("look:")]
        say_event(hub, "auto_select", t_rel, text, f"Stopped following {', '.join(names) or 'them'}.", selection_only=True,
                  stopped=gone)
        return None

    def same_person_as(loop, person: dict) -> str | None:
        """The label of a selected person who is not in view now and is most likely `person` (the only one in view): lost in the last
        LOST_SAME_S seconds, or last seen where `person` stands (box overlap). None when there is not exactly one such label."""
        focus = loop.focus
        try:
            bound = dict(focus.bound)
            if person["id"] in bound.values():
                return None      # this track already has its label
            now = (loop.tracks.latest() or {}).get("t") or 0.0
            cands = []
            for lb, tid in bound.items():
                if tid >= 0 and lb not in getattr(focus, "lost", set()):
                    continue      # in view under its own track
                seen = (getattr(focus, "last_seen", {}) or {}).get(lb)
                box = (getattr(focus, "last_box", {}) or {}).get(lb)
                recent = seen is not None and now - seen <= LOST_SAME_S
                there = box is not None and F.iou(box, person["box"]) >= 0.3
                look = getattr(focus, "appearance", None)      # recency is no proof: the re-ID gallery may say it is someone else
                if (recent or there) and not (callable(look) and look(lb, person["id"]) is False):
                    cands.append(lb)
            return cands[0] if len(cands) == 1 else None
        except Exception:  # noqa: BLE001 - no evidence: a new label, as before
            return None

    def chosen(loop, hub, text: str, t_rel: float, only: bool, tid: int, how: str, say: str | None = None,
               extra: dict | None = None, label: str | None = None) -> str | None:
        """Select tracker id `tid` (as a tap would; under `label` when it is a person already selected), make the follow rule, tell
        the user. -> as `auto_select_text`."""
        try:
            label = loop.focus.select_id(tid, label) if label else loop.focus.select_id(tid)
        except F.FocusError as e:
            say_event(hub, "plan_error", t_rel, text, f"That person just left the picture ({e}). Say it again when they are back.",
                      error=str(e), steps=[])
            return None
        if only and callable(getattr(loop, "follow", None)):
            loop.follow(label, text=text.strip(), how=how)
        who = "you" if AS.says_me(text) else "them"
        say_event(hub, "auto_select", t_rel, text, say or (f"Following {who} as {label}." if only else None), label=label,
                  track_id=tid, how=how, selection_only=only, **(extra or {}))
        return None if only else f"{label}: {text.strip()}"

    def follow_label(loop, hub, text: str, t_rel: float, label: str) -> str | None:
        slot = slot_of_loop(loop)
        seen = slot.labels.visible() if slot is not None else {}
        if label in seen:
            return chosen(loop, hub, text, t_rel, True, seen[label], "name")
        if callable(getattr(loop, "follow", None)):
            loop.follow(label, text=text.strip(), how="name")      # `_reselect` selects them when the stable labels see them
        say_event(hub, "auto_select", t_rel, text, f"{label} is not in view now. I will follow them as soon as they come back.",
                  label=label, waiting=True, selection_only=True)
        return None

    def ask_which(loop, hub, text: str, t_rel: float, only: bool, persons: list[dict], w: int, what: str = "") -> None:
        slot = slot_of_loop(loop)
        names = slot.labels.names() if slot is not None else {}
        cands = AS.candidates_of(persons, w, names)
        follow_asks[slot.index if slot is not None else 0] = {"text": text, "only": only, "cands": cands, "at": time.monotonic()}
        say_event(hub, "auto_select_ask", t_rel, text, AS.ask_text(cands, what), candidates=cands)

    def pointed(loop, hub, text: str, t_rel: float, only: bool) -> str | None:
        """ "this person" / "him" / "me": the alert's person the page showed, else the one person in view, else a question."""
        about = AS.about_label()
        if about is not None:
            return follow_label(loop, hub, text, t_rel, about) if only else f"{about}: {text.strip()}"
        persons = AS.people_in_view(loop) or []
        if len(persons) == 1:
            same = same_person_as(loop, persons[0])      # the person already followed, lost a moment ago: no second label
            return chosen(loop, hub, text, t_rel, only, persons[0]["id"], "pointing", label=same)
        if not persons:
            say_event(hub, "plan_error", t_rel, text, "No one is in view right now. Tell me who (a name, or how they look) and I "
                      "will follow them when they appear.", error="no one in view", steps=[])
            return None
        w = (loop.tracks.latest() or {}).get("w") or 0
        ask_which(loop, hub, text, t_rel, only, persons, w)
        return None

    def described(loop, hub, text: str, t_rel: float, only: bool, extra: dict | None = None) -> str | None:
        try:
            got = AS.pick(loop, text)
        except Exception as e:  # noqa: BLE001 - a failed read: planned as before (the description stays in the question)
            print(f"[lv-live] auto-select: pick failed: {type(e).__name__}: {e}"[:300], flush=True)
            return text
        if got["kind"] == "one":
            return chosen(loop, hub, text, t_rel, only, got["person"]["id"], "description",
                          extra={**(extra or {}), "pick_p": got["p"], "verify_p": got.get("verify_p"), "pick_s": got["secs"]})
        if got["kind"] == "several":
            ask_which(loop, hub, text, t_rel, only, got["persons"], got["w"], " who could fit")
            return None
        wait_for(loop, hub, text, t_rel, only)      # not in view (yet)
        return None

    def located(loop, hub, text: str, t_rel: float, only: bool, extra: dict | None = None) -> str | None:
        """An object ("the dog"): one grounding call on the newest frame (the T301 locate)."""
        try:
            got = AS.select(loop, text)
        except AS.AutoSelectError as e:
            say_event(hub, "plan_error", t_rel, text, str(e).replace(" Tap them instead.", "").replace(" Tap the one you mean.", ""),
                      error=str(e), steps=[], **({"auto_select": extra} if extra else {}))
            return None
        except Exception as e:  # noqa: BLE001 - a failed locate: planned as before
            print(f"[lv-live] auto-select: locate failed: {type(e).__name__}: {e}"[:300], flush=True)
            return text
        if only and callable(getattr(loop, "follow", None)):
            loop.follow(got["label"], text=text.strip(), how="description")
        say_event(hub, "auto_select", t_rel, text, f"Following it as {got['label']}." if only else None, label=got["label"],
                  box=got["box"], how="locate", selection_only=only, locate_s=got["secs"], **(extra or {}))
        return None if only else f"{got['label']}: {text.strip()}"

    def wait_for(loop, hub, text: str, t_rel: float, only: bool) -> None:
        """A follow (or a rule) about someone not in view yet: kept as a waiting follow; the slot's watcher picks them when the people in
        view change, and then selects them (and plans the rule)."""
        if callable(getattr(loop, "follow", None)):
            loop.follow(f"look:{abs(hash(text.strip().lower())) % 100000}", text=text.strip(), how="waiting" if only else "waiting-rule")
        say_event(hub, "auto_select", t_rel, text, "I don't see them yet. I will start following them as soon as they appear.",
                  waiting=True, selection_only=only)
        slot = slot_of_loop(loop)
        if slot is not None:
            ensure_watcher(slot)

    follow_wait_lock = threading.Lock()

    def ensure_watcher(slot) -> None:
        """One watcher per camera; it runs while that camera has waiting follows (started under a lock: never two)."""
        with follow_wait_lock:
            th = follow_waits.get(slot.index)
            if th is not None and th.is_alive():
                return
            th = threading.Thread(target=watch_waiting, args=(slot,), name=f"follow-wait-{slot.index}", daemon=True)
            follow_waits[slot.index] = th
            th.start()

    def watch_waiting(slot) -> None:
        """Every WAIT_CHECK_S: when the tracked people changed since the last look, each waiting follow is read against them (one
        multiple-choice read each); a clear match is selected (its rule planned), the follow then lives on that person's label."""
        loop, hub = slot.system.loop, slot.system.hub
        last: frozenset = frozenset()
        while not live.tracks_stop.wait(WAIT_CHECK_S):
            with follow_wait_lock:      # ends only under the lock, so a new waiting follow either is seen here or starts a new watcher
                waiting = {k: v for k, v in (getattr(loop, "following", None) or {}).items() if k.startswith("look:")}
                if not waiting:
                    follow_waits.pop(slot.index, None)
                    return
            ids = frozenset(p["id"] for p in AS.people_in_view(loop) or [])
            if not ids or ids == last:
                continue
            last = ids
            for wkey, r in waiting.items():
                try:
                    got = AS.pick(loop, r["text"], verify_p=AS.VERIFY_P_WAITING)
                except Exception as e:  # noqa: BLE001 - tried again when the people change
                    print(f"[lv-live] follow wait: {type(e).__name__}: {e}"[:200], flush=True)
                    continue
                if got["kind"] != "one" or wkey not in (getattr(loop, "following", None) or {}):      # Stop pressed during the read
                    continue
                try:
                    loop.unfollow(wkey)
                    rel = getattr(loop, "_rel", None)
                    only = r.get("how") == "waiting"
                    out = chosen(loop, hub, r["text"], rel() if callable(rel) else 0.0, only, got["person"]["id"], "description")
                    if out is not None:      # a rule about them: planned now (the planner's own path, not the follow resolver)
                        plain = plain_submits.get(slot.index) or loop.submit
                        plain(out)
                except Exception as e:  # noqa: BLE001 - the watcher goes on for the others
                    print(f"[lv-live] follow wait: {type(e).__name__}: {e}"[:200], flush=True)

    def select_preview(loop, text: str) -> dict | None:
        """The Check reading of a follow ("track this person", "follow the man in the red jacket", "track Dad"): {"say"} of what Save
        will do, nothing selected and no model read; None for any other instruction (the rule reading)."""
        if not auto_cfg.on or getattr(loop, "focus", None) is None or getattr(loop, "tracks", None) is None:
            return None
        stop = AS.stop_target(text)
        if stop is not None and (getattr(loop, "following", None) or {}) and (not stop.startswith("P") or stop in loop.following):
            who = "everyone you follow" if stop == "all" else stop if stop.startswith("P") else "them"
            return {"say": f"I will stop following {who}."}
        slot = slot_of_loop(loop)
        ask = follow_asks.get(slot.index if slot is not None else 0)
        if ask is not None and time.monotonic() - ask["at"] <= AS.ASK_TTL_S and AS.answer_shaped(text):
            c = AS.resolve_choice(text, ask["cands"])
            who = f"{c['label'] or 'the person'} {c['pos']}" if c else "the one you describe"
            return {"say": f"That answers my question: I will follow {who}."}
        if not AS.selection_only(text):
            return None
        lab = AS.label_target(text)
        if lab is not None:
            return {"say": f"I will follow {lab}, now or when they come back into view, and outline them on the Live view."}
        if not AS.needs_check(text):
            return None
        if AS.pointing(text):
            if AS.about_label() is not None:
                return {"say": f"I will follow {AS.about_label()} (the person you were looking at) and outline them on the Live view."}
            n = len(AS.people_in_view(loop) or [])
            who = "you" if AS.says_me(text) else "this person"
            if n == 1:
                return {"say": f"I will follow {who} and outline {'you' if who == 'you' else 'them'} on the Live view."}
            return {"say": "I will ask which one you mean." if n > 1 else "No one is in view now: tell me a name or how they look."}
        if not AS.follows_a_person(text):
            return {"say": "I will find it in the picture and follow it."}
        return {"say": "I will find who you described among the people in view and follow them (and ask if two could fit). If they "
                       "are not here yet, I start when they appear."}

    def understand(loop, text: str) -> IN.Intent | None:
        """5 Dec 2026: the planner model's JSON reading of `text` (kind, a clear sentence, routine fields); None without a model."""
        return IN.read(getattr(getattr(loop, "be", None), "ask", None), text)

    def intent_routine(got: IN.Intent | None, tz: int) -> RT.Routine | None:
        """The routine the model read ("make sure mom drinks water twice before 9 pm"), or None."""
        if got is None or got.kind != "routine" or not got.action:
            return None
        by = IN.by_min(got)
        if by is None:
            return None
        try:
            return RT.Routine(what=got.action, by_min=by, min_count=got.min_count, tz_offset_min=tz, person=IN.person_of(got))
        except ValueError:
            return None

    def make_submit(slot: CamSlot, ctx: dict):
        """The `submit` of one camera's loop (step 6: every slot's; its rules, people and planner queue)."""
        loop, hub, labels, plain_submit = slot.system.loop, slot.system.hub, slot.labels, slot.system.loop.submit
        plain_submits[slot.index] = plain_submit
        can_fast, ticket_cv, ticket_state = ctx["can_fast"], ctx["ticket_cv"], ctx["ticket_state"]

        def submit(text: str) -> str:
            """T191: typed and spoken instructions come through here: a person label that does not exist is answered with a
            `plan_error` (a `say` sentence both pages show and read aloud) instead of a rule that never appears.
            T243: -> "question" (C-33: the page shows "Asking: ..."), "instruction", or "busy" (C-29: INSTRUCT_QUEUE wait already)."""
            if asker is not None and M.is_question(text):
                ask_later(text, _ASKER_TZ.get())
                return "question"
            tz = getattr(loop, "tz_offset_min", None) or 0
            routine = RT.parse_routine(text, tz)      # item 10: "remind me if P1 has not ..."
            if routine is None:      # 5 Dec 2026: any other wording: the planner model reads what was meant (JSON) and code acts on it
                got = understand(loop, text)
                if got is not None and got.kind == "question" and asker is not None:
                    ask_later(text, _ASKER_TZ.get())
                    return "question"
                routine = intent_routine(got, tz)
                if routine is None and got is not None:
                    text = IN.use_instruction(got, text)
            if routine is not None:
                try:
                    add_routine(routine, text, slot.index)
                except ValueError as e:      # an unknown name, or too many routines: said like a plan error
                    rel = getattr(loop, "_rel", None)
                    hub({"type": "plan_error", "t": rel() if callable(rel) else 0.0, "text": text.strip(), "error": str(e), "say": str(e),
                         "steps": []})
                return "instruction"
            if named_in is not None:      # item 11: "watch Mom for falls" -> the live label of Mom (before the scope is read)
                try:
                    text = slot_names(slot, text)
                except Exception as e:  # noqa: BLE001 - PlanError: the named person is not in view
                    rel = getattr(loop, "_rel", None)
                    hub({"type": "plan_error", "t": rel() if callable(rel) else 0.0, "text": text.strip(), "error": str(e), "say": str(e),
                         "steps": []})
                    return "instruction"
            q = getattr(loop, "q", None)
            if q is not None and hasattr(q, "qsize") and q.qsize() >= INSTRUCT_QUEUE:
                return "busy"
            people = getattr(loop, "focus", None)
            text = auto_select_text(loop, hub, text)      # "track the person in the blue shirt ...": selected without a tap -> "P<n>: ..."
            if text is None:
                return "instruction"                 # a selection alone, or said to the user why nothing was selected: nothing to plan
            bound = getattr(people, "bound", {}) or {}
            selected = getattr(people, "selected", None)
            in_view = labels.visible()      # T192: a person in view is named without a tap: the instruction selects them
            err = missing_person_error(text, {**in_view, **bound}, selected)
            ptext = text
            auto_selected: str | None = None
            if err is None:
                try:
                    scope, ptext = F.split_scope(text, selected)
                except F.FocusError:
                    scope = F.EVERYONE
                if scope != F.EVERYONE and scope not in bound:
                    try:
                        if people.select_id(in_view[scope]) != scope:
                            raise F.FocusError(f"{scope} could not be selected")
                        auto_selected = scope
                    except F.FocusError as e:
                        err = f"{scope}: {e}"
            if err is None:
                if auto_selected is not None:
                    lock = getattr(loop, "lock", None)
                    with (lock if lock is not None else contextlib.nullcontext()):
                        auto = getattr(loop, "_auto_selected", None)
                        if auto is None:
                            auto = set()
                            loop._auto_selected = auto
                        auto.add(auto_selected)
                # T220: nothing queued before it (order) and a shape the code plans itself: it is applied now, on its own thread
                if can_fast and loop.q.empty() and fast_plan(ptext, [w.label for w in list(loop.items)]) is not None:
                    with ticket_cv:
                        ticket = ticket_state["next"]
                        ticket_state["next"] += 1
                    threading.Thread(target=loop._instruct, args=(text.strip(), loop.clock.now(), ticket),
                                     name="instruct-fast", daemon=True).start()
                    return "instruction"
                plain_submit(text)
                return "instruction"
            rel = getattr(loop, "_rel", None)
            hub({"type": "plan_error", "t": rel() if callable(rel) else 0.0, "text": text.strip(), "error": err, "say": err, "steps": []})
            return "instruction"
        return submit

    def make_preview(slot: CamSlot, ctx: dict):
        """POST /api/instruct/preview of one camera's loop (step 6: every slot's), or None when the loop has no `preview`."""
        loop, labels, instruct_lock = slot.system.loop, slot.labels, ctx["instruct_lock"]
        raw_preview = getattr(loop, "preview", None)
        if raw_preview is None:
            return None

        def preview(text: str, tz_offset_min: int | None = None) -> dict:
            """POST /api/instruct/preview: the reading `submit` would apply, with nothing changed (no person selected, nothing queued):
            a question or a routine check is named as such; a rule goes through the loop's own reading (`WatchLoop.preview`)."""
            empty = {"rules": [], "notes": [], "time_notes": []}
            if asker is not None and M.is_question(text):
                return {"mode": "question", **empty}
            tz = tz_offset_min if tz_offset_min is not None else (getattr(loop, "tz_offset_min", None) or 0)
            routine = RT.parse_routine(text, tz)
            if routine is None:      # 5 Dec 2026: the same reading `submit` makes
                got = understand(loop, text)
                if got is not None and got.kind == "question" and asker is not None:
                    return {"mode": "question", **empty}
                routine = intent_routine(got, tz)
                if routine is None and got is not None:
                    text = IN.use_instruction(got, text)
            if routine is not None:
                return {"mode": "routine", **empty, "routine": live.routines.to_dict(routine)}
            if named_in is not None:
                text = slot_names(slot, text)      # PlanError (a named person not in view, or not slot 0): 400 with its words
            people = getattr(loop, "focus", None)
            sel = select_preview(loop, text)
            if sel is not None:
                return {"mode": "select", **empty, **sel}
            err = missing_person_error(text, {**labels.visible(), **(getattr(people, "bound", {}) or {})}, getattr(people, "selected", None))
            if err is not None:
                raise PlanError(err)
            with instruct_lock:      # one reading at a time with the applied instructions (the planner engine is shared)
                return raw_preview(text, tz_offset_min)
        return preview

    for s, ctx in zip(live.slots, loop_ctx, strict=True):
        s.system.loop.submit = make_submit(s, ctx)
        pv = make_preview(s, ctx)
        if pv is not None:
            s.system.loop.preview = pv
    app.state.live, app.state.history = live, history
    app.state.ask_later = ask_later
    app.state.routines = app_routines
    app.router.add_event_handler("startup", routine_start)
    app.router.add_event_handler("shutdown", routine_stop.set)

    # T221: /api/state is answered from a snapshot (see StateSnapshot); web.create_app's route (a worker thread per request) is replaced
    def state_body() -> bytes:
        events = system.hub.recent()[-60:]
        if live.multi:      # step 7: with several cameras slot 0's events carry their camera too (the alerts' ratings: their own)
            events = [{**e, "cam": live.event_cam(e, live.slots[0])} if isinstance(e, dict) else e for e in events]
        return json.dumps(jsonable_encoder({**system.loop.state(), **live.state_extra(), "events": events})).encode()

    def slot_state_body(slot: CamSlot) -> bytes:
        """Step 7: /api/state?cam=<k> of a slot other than 0 (built per request: the snapshot is slot 0's)."""
        s = slot.system
        events = [{**e, "cam": slot.index} if isinstance(e, dict) else e for e in s.hub.recent()[-60:]]
        return json.dumps(jsonable_encoder({**s.loop.state(), **live.state_extra(slot), "events": events})).encode()
    snapshot = live.snapshot = StateSnapshot(state_body)
    # T243 (C-24): the prototype page of web.create_app ("/") is not served here: the bare address goes to the dashboard
    app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) not in ("/api/state", "/")]
    app.router.add_event_handler("startup", snapshot.start)
    app.router.add_event_handler("shutdown", snapshot.stop)
    pool = live.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="lv-work")

    async def use_pool() -> None:      # T243 (C-23): every run_in_executor(None, ...) and every web.blocking route runs on `pool`
        asyncio.get_running_loop().set_default_executor(pool)
        prestart_executor(pool, WORKERS)
    app.router.add_event_handler("startup", use_pool)
    app.router.add_event_handler("shutdown", live.tracks_stop.set)
    app.router.add_event_handler("startup", live.start_health)      # item 5
    app.router.add_event_handler("shutdown", live.health_stop.set)
    app.router.add_event_handler("shutdown", live.calibration.stop)
    for s in live.slots:      # step 6: every camera's labels
        app.router.add_event_handler("shutdown", s.labels.stop)
        if s.namer is not None:
            app.router.add_event_handler("shutdown", s.namer.stop)
    if live.notifier is not None:      # item 4: the push thread and the escalation thread (pending escalations resume here)
        app.router.add_event_handler("startup", live.notifier.start)
        app.router.add_event_handler("shutdown", live.notifier.stop)

    started = threading.Event()      # T266: set when the app has started; the deployed app is built after `Live.load` has finished

    async def mark_started() -> None:
        started.set()
    app.router.add_event_handler("startup", mark_started)

    @app.api_route(HEALTH_PATH, methods=["GET", "HEAD"], include_in_schema=False)
    async def healthz() -> JSONResponse:      # T266: no key (the Guard lets it through); readiness and nothing else
        return JSONResponse({"ready": started.is_set()}, headers=NO_STORE)

    @app.get("/", include_in_schema=False)
    async def root() -> Response:      # signed out, the Guard shows the sign-in form instead
        return Response(status_code=303, headers={**NO_STORE, "Location": "/dash"})

    @app.get("/api/calibration")
    async def api_calibration() -> dict:      # item 1: the calibrator's mode and per-rule offsets (shadow: what it would apply)
        return live.calibration.cal.summary()

    @app.get("/api/state")
    async def api_state(cam: str | None = None) -> Response:
        slot = live.slot_at(cam)      # step 7: ?cam=<slot> (default 0)
        if slot is None:
            return JSONResponse({"detail": "no such camera slot"}, status_code=404, headers=NO_STORE)
        if slot.index > 0:
            body = await asyncio.get_running_loop().run_in_executor(None, slot_state_body, slot)
            return Response(body, media_type="application/json")
        body = snapshot.get()
        if body is None:
            body = await asyncio.get_running_loop().run_in_executor(None, state_body)
        return Response(body, media_type="application/json")

    # ---------------------------------------------------------------- docs/MULTICAM_DESIGN.md step 7: the camera slots
    @app.get("/api/cameras")
    async def api_cameras() -> JSONResponse:
        """The camera slots (the UI's camera grid): {"cameras": [{slot, name, device, connected, paused, last_frame_age_s, n_rules}],
        "max": the number of slots this container serves (LV_MULTI_CAM)}. POST /api/cameras/name {cam, name} names one."""
        return JSONResponse({"cameras": live.slots_info(), "max": len(live.slots)}, headers=NO_STORE)

    # T251: the client logs (POST /api/clientlog) and this server's own events and log tail, on the Volume next to the history
    # (`<history root>/clientlogs`, the folder lv-control reads too). The output tail is kept only in the deployed container.
    logs = CLOG.LogStore(pathlib.Path(hroot) / "clientlogs", "live", commit=commit if callable(commit) else None) if hroot is not None else None
    if server_log is not None:
        slog = live.slog = server_log
        if slog.store is None:
            slog.store = logs
    else:
        slog = live.slog = CLOG.ServerLog(logs)
        if logs is not None and (os.environ.get("MODAL_TASK_ID") or os.environ.get("LV_LOG_TAIL") == "1"):
            slog.install_tail()
    app.router.add_event_handler("startup", slog.start)
    app.router.add_event_handler("shutdown", lambda: slog.stop("shutdown"))
    app.state.server_log = slog

    @app.post("/api/clientlog", include_in_schema=False)
    async def api_clientlog(request: Request) -> JSONResponse:
        """T251: a batch of a page's log (lvlog.js). The Guard checked the session; the cookie is SameSite=Strict and an Origin, when
        sent, must be this app's. Caps per device (rate) and per upload (size, entries) are clientlog's."""
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        if logs is None:
            return JSONResponse({"detail": "client logs are off"}, status_code=503, headers=NO_STORE)
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > CLOG.MAX_BODY_BYTES:
                return JSONResponse({"detail": "upload too large"}, status_code=413, headers=NO_STORE)
        client = CAUTH.client_ip(request)
        try:
            got = await asyncio.get_running_loop().run_in_executor(None, logs.accept, raw, client)
        except CLOG.Refused as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status, headers=NO_STORE)
        return JSONResponse(got, headers=NO_STORE)

    app.add_middleware(Guard, auth=auth, buffer=system.buffer, on_post=snapshot.kick,
                       buffer_of=lambda cam: (camera_parts(cam) or (None, None))[1])      # step 7
    app.add_middleware(SecurityHeaders)      # T225: outermost, so the 401 pages carry the headers too
    app.state.auth = auth

    files = static_files()      # T243 (C-23): the pages and scripts, read once here and served from memory on the event loop

    def page_response(request: Request, name: str, fallback: str | None = None) -> HTMLResponse:
        """T225: the page with the response's CSP nonce on its inline <script> and <style> tags."""
        body = files.get(name)
        text = body[0].decode("utf-8") if body is not None else (fallback or "")
        return HTMLResponse(add_nonce(text, request.state.csp_nonce), headers=NO_STORE if body is not None else None)

    @app.get("/cam", include_in_schema=False)
    async def cam_page(request: Request) -> HTMLResponse:
        return page_response(request, "cam.html")

    @app.get("/dash", include_in_schema=False)
    async def dash_page(request: Request):
        if live.notifier is not None:      # item 4: the Guard let this request in, so its host is this app's public address
            live.notifier.learn_base(request.headers.get("host"))
        return page_response(request, "dash.html", PLACEHOLDER_DASH)

    @app.get("/static/{name:path}", include_in_schema=False)
    async def static_file(name: str) -> Response:
        got = files.get(name)
        if got is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        return Response(got[0], media_type=got[1], headers={"Cache-Control": "no-store"})

    @app.post("/api/alerts/{aid}/ack", include_in_schema=False)
    async def alert_ack(aid: str, request: Request) -> JSONResponse:
        """T243 (C-84): "OK" on an alert, on any page: every page is told ({"type":"event","event":{"type":"alert_ack","id"}} on the
        dashboards, {"type":"alert_ack","id"} on the camera pages). The session cookie is SameSite=Strict; an Origin, when sent, must be
        this app's (another *.modal.run page cannot ack)."""
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > 2000:
                return JSONResponse({"detail": "too large"}, status_code=413, headers=NO_STORE)
        try:      # an optional {"by": "<display name>"} (the UI's device name); an empty body acknowledges without a name
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            by = ack_name(body.get("by") if isinstance(body, dict) else None)
        except (UnicodeDecodeError, ValueError) as e:
            return JSONResponse({"detail": str(e) if isinstance(e, AckNameError) else "bad JSON"}, status_code=400, headers=NO_STORE)
        if await acknowledge(aid, by) is None:
            return JSONResponse({"detail": "no such alert"}, status_code=404, headers=NO_STORE)
        return JSONResponse({"acked": aid, **({"by": by} if by else {})}, headers=NO_STORE)

    async def acknowledge(aid: str, by: str | None = None) -> bool | None:
        """The one acknowledgement path (POST /api/alerts/{aid}/ack and the signed links of /ack/{token}): -> None for an unknown alert,
        else True when this was its first acknowledgement (every page is told, and the notifier cancels its escalation). The
        `alert_ack` event carries who (`by`: a display name, "link", or absent) and the wall time."""
        # one read of the alert (the emitting thread may drop the oldest of the 50 between a check and a second read: KeyError, 500).
        # An alert older than the 50 kept is still acknowledged when it is known (acknowledged before, or in the history).
        cur = live.alerts.get(aid)
        if cur is None:
            known = aid in live.acked_ids
            if not known and history is not None and hasattr(history, "alert"):
                try:
                    known = await asyncio.to_thread(history.alert, aid) is not None
                except Exception as e:  # noqa: BLE001 - a store that cannot be read: answered as unknown, the server goes on
                    print(f"live: alert ack lookup: {type(e).__name__}", flush=True)
            if not known and live.notifier is not None:      # item 4: an alert the notifier pushed (a link outliving the history row)
                known = await asyncio.to_thread(live.notifier.db.get, aid) is not None
            if not known:
                return None
            first = aid not in live.acked_ids
        else:
            first = not cur.get("acked") and aid not in live.acked_ids
            live.alerts[aid] = {**cur, "acked": True, **({"acked_by": by} if by else {})}
        live.acked_ids.add(aid)
        if first:
            rel = getattr(system.loop, "_rel", None)
            system.hub({"type": "alert_ack", "t": rel() if callable(rel) else 0.0, "id": aid, **({"by": by} if by else {}),
                        "wall": round(time.time(), 3)})
        return first

    # ---------------------------------------------------------------- item 4: notifications (watch/notify.py)
    ack_limiter = CAUTH.RateLimiter(*ACK_LIMIT, clock=time.time)

    def ack_page(status: int, title: str, body: str, request: Request) -> HTMLResponse:
        page = NT.ACK_PAGE.format(title=html.escape(title), body=body)
        return HTMLResponse(add_nonce(page, request.state.csp_nonce), status_code=status,
                            headers={**NO_STORE, "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex"})

    def ack_refused(why: str, request: Request) -> HTMLResponse:
        if why in ("expired", "used"):
            return ack_page(410, "This link no longer works", "<p>It was used already or has expired. Open the dashboard to see the alert.",
                            request)
        return ack_page(403, "This link is not valid", "<p>Open the dashboard to see the alert.", request)

    @app.api_route(NT.ACK_PATH + "{token}", methods=["GET", "HEAD", "POST"], include_in_schema=False)
    async def ack_link(token: str, request: Request) -> Response:
        """The signed link in a notification (no session: the single-use token is the credential). GET only shows a button (a link
        preview or a mail scanner that opens the link must not spend it); POST (the button, or ntfy's "Acknowledge" action) spends the
        token and acknowledges the alert through `acknowledge`. Wrong or spent tokens count in a limiter of their own per address."""
        nt = live.notifier
        if nt is None:
            return ack_page(404, "Notifications are off", "", request)
        who = CAUTH.client_ip(request)
        wait = ack_limiter.retry_after(who)
        if wait > 0:
            resp = ack_page(429, "Too many tries", "<p>Try again later.", request)
            resp.headers["Retry-After"] = str(int(wait) + 1)
            return resp
        if request.method != "POST":
            aid, why = await asyncio.to_thread(nt.tokens.check, token)
            if aid is None:
                ack_limiter.fail(who)
                return ack_refused(why, request)
            action = html.escape(NT.ACK_PATH + token, quote=True)
            return ack_page(200, "Acknowledge this alert?", f"<form method=post action='{action}'><button type=submit>Acknowledge</button></form>",
                            request)
        aid, why = await asyncio.to_thread(nt.tokens.consume, token)
        if aid is None:
            ack_limiter.fail(who)
            return ack_refused(why, request)
        if await acknowledge(aid, "link") is None:
            return ack_page(410, "This alert is gone", "<p>It is no longer in the history.", request)
        print("[lv-live] notify: alert acknowledged by link", flush=True)      # never the token
        return ack_page(200, "Acknowledged", "<p>The alert is acknowledged; escalation is cancelled.", request)

    def notify_off() -> JSONResponse:
        return JSONResponse({"detail": "notifications are off (no history store)"}, status_code=503, headers=NO_STORE)

    @app.get("/api/notify/settings", include_in_schema=False)
    async def notify_settings(request: Request) -> JSONResponse:
        """The routing settings and which channels are configured (booleans only; no secret value ever leaves the server)."""
        if live.notifier is None:
            return notify_off()
        live.notifier.learn_base(request.headers.get("host"))
        return JSONResponse(await asyncio.to_thread(live.notifier.view), headers=NO_STORE)

    @app.post("/api/notify/settings", include_in_schema=False)
    async def notify_settings_set(request: Request) -> JSONResponse:
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        if live.notifier is None:
            return notify_off()
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > 16000:
                return JSONResponse({"detail": "too large"}, status_code=413, headers=NO_STORE)
        try:
            got = json.loads(raw.decode("utf-8") or "{}")
            await asyncio.to_thread(live.notifier.settings.set, got)
        except NT.SettingsError as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        except (UnicodeDecodeError, ValueError):
            return JSONResponse({"detail": "bad JSON"}, status_code=400, headers=NO_STORE)
        return JSONResponse(await asyncio.to_thread(live.notifier.view), headers=NO_STORE)

    @app.post("/api/notify/test", include_in_schema=False)
    async def notify_test(request: Request) -> JSONResponse:
        """A test message to the level 1 channels -> {channel: {ok, error}} (errors are status codes or exception types, no secret)."""
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        if live.notifier is None:
            return notify_off()
        live.notifier.learn_base(request.headers.get("host"))
        return JSONResponse({"results": await asyncio.to_thread(live.notifier.test)}, headers=NO_STORE)

    @app.post(HANDOFF_PATH, include_in_schema=False)
    async def auth_handoff(request: Request) -> Response:
        """T225: the one-time token of `lv-control` (a form field, so in no URL) -> this app's own session cookie, then the page."""
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_FORM_BYTES:
                return HTMLResponse("<!doctype html><p>Too large.", status_code=413, headers=NO_STORE)
        token = (urllib.parse.parse_qs(raw.decode("latin-1")).get("token") or [""])[0]
        got = auth.accept_handoff(token)
        if got is None:
            return HTMLResponse("<!doctype html><meta charset=utf-8><body style='font:20px system-ui;background:#0e1116;color:#e6e9ef;padding:24px'>"
                                "<h1>This sign-in link has expired</h1><p>Open the page again from the SecondLook app.</p>",
                                status_code=403, headers=NO_STORE)
        to, sid = got
        # A meta refresh, not a 30x: the cookie is SameSite=Strict and a redirect of a cross-site POST would not send it.
        resp = HTMLResponse(f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content='0;url=/{to}'><a href='/{to}'>Continue</a>",
                            headers=NO_STORE)
        resp.set_cookie(SESSION_COOKIE, sid, max_age=int(auth.ttl_s), httponly=True, samesite="strict", path="/",
                        secure=(request.url.hostname or "") not in LOOPBACK)
        return resp

    @app.post(STOPPING_PATH, include_in_schema=False)
    async def api_stopping(request: Request) -> JSONResponse:      # T237: on the event loop (the sockets' queues)
        if not key_ok(key, request.headers.get("x-lv-key")):      # the control service's key header, not a page's session
            return JSONResponse({"detail": "the access key header is required"}, status_code=403, headers=NO_STORE)
        told = live.announce_stopping()
        await asyncio.get_running_loop().run_in_executor(None, slog.stop, "stopping")      # T251: events and the log tail, before the container ends
        return JSONResponse({"stopping": True, "told": told}, headers=NO_STORE)

    @app.post(LOGIN_PATH, include_in_schema=False)
    async def auth_login(request: Request) -> Response:
        """T237: the sign-in form of /cam and /dash. The key comes in the form body (never a URL), is checked like the control app's
        login (constant time; its lockout per address, configs/control.yaml) and gives this app's session cookie, then the page (303).
        CSRF: the form's token must equal the HttpOnly SameSite=Strict cookie set with the form, and an Origin, when sent, must be this
        app's own. Nothing of the body is logged."""
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_FORM_BYTES:
                return HTMLResponse("<!doctype html><p>Too large.", status_code=413, headers=NO_STORE)
        form = urllib.parse.parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True)
        to = (form.get("to") or ["dash"])[0]
        to = to if to in SIGN_IN_TARGETS else "dash"
        who = CAUTH.client_ip(request)
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")) or not auth.csrf_ok((form.get("csrf") or [""])[0], who):
            print("[lv-live] sign-in: refused (CSRF check)", flush=True)
            return sign_in_response(request.scope, to, auth, 403, "This form has expired. Enter the key again.")
        result, sid, wait = auth.sign_in((form.get("key") or [""])[0], who)
        print(f"[lv-live] sign-in: {result}", flush=True)      # the outcome only, never the key
        slog.event("signin", result=result)
        if result == "locked":
            mins = max(1, math.ceil(wait / 60))
            return sign_in_response(request.scope, to, auth, 429, f"Too many tries. Try again in {mins} minute{'s' if mins != 1 else ''}.", wait)
        if result != "ok":
            n = auth.tries_left(who)
            return sign_in_response(request.scope, to, auth, 401, f"That key is not right. {n} {'try' if n == 1 else 'tries'} left.")
        resp = Response(status_code=303, headers={**NO_STORE, "Location": f"/{to}"})      # same-site POST: the Strict cookie goes with the GET
        resp.set_cookie(SESSION_COOKIE, sid, max_age=int(auth.ttl_s), httponly=True, samesite="strict", path="/",
                        secure=(request.url.hostname or "") not in LOOPBACK)
        return resp

    @app.get(LOGIN_PATH, include_in_schema=False)
    async def auth_login_get() -> Response:      # T243 (C-24): a reload after a sign-in (signed out, the Guard shows the form)
        return Response(status_code=303, headers={**NO_STORE, "Location": "/dash"})

    @app.post(CHANNEL_ENV_PATH, include_in_schema=False)
    async def notify_env(request: Request) -> JSONResponse:
        """4 Dec 2026: the control service passes the channel settings saved in the app (key header only, never a page): they apply at
        once, so "Send a test" works without a new Start. -> which channels are configured (booleans only)."""
        if not key_ok(key, request.headers.get("x-lv-key")):
            return JSONResponse({"detail": "the access key header is required"}, status_code=403, headers=NO_STORE)
        try:
            body = json.loads((await request.body()).decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError):
            body = None
        values = body.get("values") if isinstance(body, dict) else None
        if not isinstance(values, dict):
            return JSONResponse({"detail": "bad JSON"}, status_code=400, headers=NO_STORE)
        changed = NT.apply_env(values)
        print(f"[lv-live] notify: {len(changed)} channel setting(s) updated by the control service", flush=True)
        return JSONResponse({"configured": NT.configured()}, headers=NO_STORE)

    @app.post(REVOKE_PATH, include_in_schema=False)
    async def api_revoke_all(request: Request) -> JSONResponse:
        """T243 (C-65): "sign out all devices" in the control app. The key header only (not a page's session); every session cookie stops
        working (here and after a restart) and the sockets opened with one are closed with 4401, so the pages show "Signed out"."""
        if not key_ok(key, request.headers.get("x-lv-key")):
            return JSONResponse({"detail": "the access key header is required"}, status_code=403, headers=NO_STORE)
        await asyncio.to_thread(auth.revoke_all)
        n = await live.close_cookie_sockets(key)
        print(f"[lv-live] auth: every session revoked; {n} socket(s) closed", flush=True)
        return JSONResponse({"revoked": True, "closed": n}, headers=NO_STORE)

    # ---------------------------------------------------------------- T251 (C-81): a one-time pairing code from the dashboard
    app.state.pairing = pairing

    @app.post(PAIR_API, include_in_schema=False)
    async def api_pair(request: Request) -> JSONResponse:
        """A signed-in page (the Guard checked the session) makes a code of `pair.length` symbols, valid `pair.ttl_s`, single use; only its
        hash is kept. The QR carries `<this origin>/pair#<code>`. Another site's page cannot ask (Origin)."""
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        code, exp = pairing.create("dashboard")
        print("[lv-live] pair: code made", flush=True)      # never the code
        return JSONResponse({"code": code, "expires": exp, "ttl_s": pairing.ttl_s, "path": f"{PAIR_PAGE_PATH}#{code}"}, headers=NO_STORE)

    @app.get(PAIR_PAGE_PATH, include_in_schema=False)
    async def pair_page(request: Request) -> HTMLResponse:
        return HTMLResponse(add_nonce(PAIR_PAGE, request.state.csp_nonce), headers={**NO_STORE, "Referrer-Policy": "no-referrer"})

    @app.post(PAIR_AUTH_PATH, include_in_schema=False)
    async def auth_pair(request: Request) -> Response:
        """The pairing page's script: {"code"} in the body. The Origin must be this app's; wrong codes count in the sign-in limiter of
        LiveAuth (a lock refuses even a good code). A good code -> this app's session cookie; the page then opens /cam."""
        origin = request.headers.get("origin")
        if origin is None or foreign_origin(origin, request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_FORM_BYTES:
                return JSONResponse({"detail": "too large"}, status_code=413, headers=NO_STORE)
        try:
            got = json.loads(raw.decode("utf-8") or "{}")
            code = got.get("code") if isinstance(got, dict) else None
        except (UnicodeDecodeError, ValueError):
            code = None
        who = CAUTH.client_ip(request)
        lim = auth.limiter
        wait = lim.retry_after(who)
        if wait > 0:
            print("[lv-live] pair: refused (locked)", flush=True)
            return JSONResponse({"detail": f"Too many tries. Try again in {max(1, math.ceil(wait / 60))} minutes."}, status_code=429,
                                headers={**NO_STORE, "Retry-After": str(int(wait) + 1)})
        if not isinstance(code, str) or not pairing.claim(code):
            lim.fail(who)
            print("[lv-live] pair: wrong code", flush=True)
            return JSONResponse({"detail": "That code does not work. A code works once, for 2 minutes.", "tries_left": lim.tries_left(who)},
                                status_code=401, headers=NO_STORE)
        lim.ok(who)
        print("[lv-live] pair: ok", flush=True)
        resp = JSONResponse({"ok": True, "to": "/cam"}, headers=NO_STORE)
        resp.set_cookie(SESSION_COOKIE, auth.new_session(), max_age=int(auth.ttl_s), httponly=True, samesite="strict", path="/",
                        secure=(request.url.hostname or "") not in LOOPBACK)
        return resp

    # ---------------------------------------------------------------- T251 (T244 left it): Stop on the dashboard
    @app.post(STOP_API, include_in_schema=False)
    async def api_stop(request: Request) -> JSONResponse:
        """The dashboard's [Stop] (a signed-in page; the Guard checked the session; Origin must be this app's): forwarded to the control
        service's POST /api/c/live_stop with the access key in X-LV-Key (the key never reaches a page). 409 without a control address."""
        if foreign_origin(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "foreign origin"}, status_code=403, headers=NO_STORE)
        if not live.control_url:
            return JSONResponse({"detail": "Stop it from the SecondLook app."}, status_code=409, headers=NO_STORE)
        try:
            code = await asyncio.get_running_loop().run_in_executor(None, stop_post, live.control_url + CONTROL_STOP_PATH, key)
        except Exception as e:  # noqa: BLE001 - reported to the page, the type only in the log
            print(f"[lv-live] stop: {type(e).__name__}", flush=True)
            code = None
        print(f"[lv-live] stop from the dashboard: control answered {code}", flush=True)
        if code not in (200, 202):
            return JSONResponse({"detail": "The control service did not take the Stop. Stop it from the SecondLook app.", "app": live.control_url},
                                status_code=502, headers=NO_STORE)
        return JSONResponse({"stopping": True}, status_code=202, headers=NO_STORE)

    # dash.html asks for /dash.css and /dash.js (the paths of scripts/dash_mock_server.py), with the key in the query.
    @app.get("/dash.css", include_in_schema=False)
    async def dash_css() -> Response:
        return await static_file("dash.css")

    @app.get("/dash.js", include_in_schema=False)
    async def dash_js() -> Response:
        return await static_file("dash.js")

    @app.get(SPEECH_JS_PATH, include_in_schema=False)
    async def speech_js() -> Response:
        return Response(speech.CLIENT_JS, media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.post("/api/tts", include_in_schema=False)
    async def api_tts(request: Request) -> Response:      # T208, T336: one sentence or two as a WAV (Kokoro-82M)
        if tts is None:
            return JSONResponse({"detail": "text-to-speech is off on the server"}, status_code=503, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        text, voice = body.get("text", ""), body.get("voice", "")
        if not isinstance(text, str) or not isinstance(voice, str):
            return JSONResponse({"detail": "text and voice must be strings"}, status_code=422, headers=NO_STORE)
        try:
            wav = await asyncio.get_running_loop().run_in_executor(None, tts.synth, text, voice)
        except TTS.TtsError as e:
            return JSONResponse({"detail": str(e)}, status_code=422, headers=NO_STORE)
        except Exception as e:  # noqa: BLE001 - a failed voice is an error body; the page speaks with the browser's voice
            print(f"live: tts: {type(e).__name__}: {e}", flush=True)
            return JSONResponse({"detail": "text-to-speech failed"}, status_code=500, headers=NO_STORE)
        return Response(wav, media_type="audio/wav", headers=dict(NO_STORE))

    @app.post("/api/tts_stream", include_in_schema=False)
    async def api_tts_stream(request: Request) -> Response:      # T210, T336: raw 16-bit mono PCM chunks, the rate in X-Sample-Rate
        if tts is None or not hasattr(tts, "stream"):
            return JSONResponse({"detail": "text-to-speech is off on the server"}, status_code=503, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        text, voice = body.get("text", ""), body.get("voice", "")
        if not isinstance(text, str) or not isinstance(voice, str):
            return JSONResponse({"detail": "text and voice must be strings"}, status_code=422, headers=NO_STORE)
        aio = asyncio.get_running_loop()
        try:
            rate, chunks = await aio.run_in_executor(None, tts.stream, text, voice)      # returns when the first chunk is made
        except TTS.TtsError as e:
            return JSONResponse({"detail": str(e)}, status_code=422, headers=NO_STORE)
        except Exception as e:  # noqa: BLE001 - the page falls back to the WAV route and then to the browser's voice
            print(f"live: tts stream: {type(e).__name__}: {e}", flush=True)
            return JSONResponse({"detail": "text-to-speech failed"}, status_code=500, headers=NO_STORE)

        pump = ChunkPump(chunks)      # T219: next() and close() of this request's generator never overlap

        async def chunks_body():
            try:
                while True:
                    c = await aio.run_in_executor(None, pump.next)
                    if c is None:
                        break
                    yield (np.clip(c, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            except Exception as e:  # noqa: BLE001 - the stream just ends; the page keeps what it has
                print(f"live: tts stream: {type(e).__name__}: {e}", flush=True)
            finally:
                pump.close_later(aio)
        return StreamingResponse(chunks_body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(rate), **NO_STORE})

    # T229: the face memory's settings. The pages send the key cookie; a POST must also be JSON (a cross-site form cannot send that), and
    # nothing here returns an embedding or an image: counts, dates and the retention only.
    def faces_off() -> JSONResponse:
        return JSONResponse({"detail": "face memory is off (LV_FACE=0, or the face models are missing)"}, status_code=503, headers=NO_STORE)

    async def json_body(request: Request) -> dict | JSONResponse:
        ct = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            return JSONResponse({"detail": "send application/json"}, status_code=415, headers=NO_STORE)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"detail": "bad JSON"}, status_code=400, headers=NO_STORE)
        return body if isinstance(body, dict) else JSONResponse({"detail": "a JSON object is expected"}, status_code=400, headers=NO_STORE)

    def faces_event(kind: str, **kw) -> None:
        rel = getattr(system.loop, "_rel", None)
        system.hub({"type": kind, "t": rel() if callable(rel) else 0.0, **kw})

    @app.post("/api/health/settings", include_in_schema=False)
    async def health_settings(request: Request, cam: str | None = None) -> Response:      # item 5: {"dark_ok": bool}: a dark room is not warned about
        slot = live.slot_at(cam)      # step 7: ?cam=<slot>
        if slot is None:
            return JSONResponse({"detail": "no such camera slot"}, status_code=404, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        if not isinstance(body.get("dark_ok"), bool):
            return JSONResponse({"detail": "dark_ok must be true or false"}, status_code=400, headers=NO_STORE)
        await asyncio.to_thread(slot.health.set_dark_ok, body["dark_ok"], time.monotonic())
        await asyncio.to_thread(save_dark_ok, health_path, slot.cam_key, body["dark_ok"], commit if callable(commit) else None)
        return JSONResponse(slot.health.snapshot(time.monotonic()), headers=NO_STORE)

    @app.get("/api/faces", include_in_schema=False)
    @web.blocking
    def faces_get() -> Response:
        if live.faces is None:
            return faces_off()
        ex = live.faces.export()
        return JSONResponse({"retention": ex["retention"], "encrypted": ex["encrypted"], "people": ex["n_people"], "samples": ex["n_samples"],
                             "counts": live.faces.counts()}, headers=NO_STORE)

    @app.get("/api/faces/summary", include_in_schema=False)
    @web.blocking
    def faces_summary() -> Response:
        """T230: the counters of the face-decision log (the same numbers as the minute summary line). Counts and sizes only."""
        if live.faces is None:
            return faces_off()
        return JSONResponse(live.faces.decision_summary(), headers=NO_STORE)

    @app.get("/api/faces/export", include_in_schema=False)
    @web.blocking
    def faces_export() -> Response:
        if live.faces is None:
            return faces_off()
        return JSONResponse(live.faces.export(), headers={**NO_STORE, "Content-Disposition": 'attachment; filename="face-memory-export.json"'})

    @app.post("/api/faces/retention", include_in_schema=False)
    async def faces_retention(request: Request) -> Response:
        if live.faces is None:
            return faces_off()
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        arg = body if "mode" in body else body.get("retention")
        try:
            text = await asyncio.to_thread(live.faces.set_retention, arg)
        except (ValueError, TypeError) as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        faces_event("faces_retention", retention=text)
        return JSONResponse({"retention": text, "people": len(live.faces.people)}, headers=NO_STORE)

    @app.post("/api/faces/forget", include_in_schema=False)
    async def faces_forget(request: Request) -> Response:
        if live.faces is None:
            return faces_off()
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        label = body.get("label")
        if not isinstance(label, str) or not re.fullmatch(r"P\d{1,4}", label):
            return JSONResponse({"detail": "label must look like P1"}, status_code=400, headers=NO_STORE)
        stable = live.labels.stable

        def run() -> bool:
            had = live.faces.forget(label)
            if stable is not None:      # the body embeddings of that person go too: "forget" means both signals
                stable.memory.clear(label)
            return had

        had = await asyncio.to_thread(run)
        faces_event("faces_forgotten", person=label)
        return JSONResponse({"forgotten": label, "had_faces": had}, headers=NO_STORE)

    @app.post("/api/faces/forget_all", include_in_schema=False)
    async def faces_forget_all(request: Request) -> Response:
        if live.faces is None:
            return faces_off()
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        stable = live.labels.stable

        def run() -> int:
            n = live.faces.forget_all()
            if stable is not None:
                stable.memory.clear()
            return n

        n = await asyncio.to_thread(run)
        faces_event("faces_forgotten", person=None, all=True)
        return JSONResponse({"forgotten": n}, headers=NO_STORE)

    # item 11: opt-in names. A name is kept with the encrypted face data, shown only on the dashboards, and can be forgotten at any time
    @app.post("/api/faces/alias", include_in_schema=False)
    async def faces_alias(request: Request) -> Response:
        if named_in is None:
            return faces_off()
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        ref, name, consent = body.get("ref"), body.get("name"), body.get("consent")
        if not isinstance(ref, str) or not 0 < len(ref) <= 64 or (name is not None and not isinstance(name, str)):
            return JSONResponse({"detail": "give ref (a person id or P1) and name"}, status_code=400, headers=NO_STORE)
        try:      # UI redesign section 10: a name needs consent {"by": "the person" | "guardian", "date"}, kept with it (encrypted)
            got = await asyncio.to_thread(live.faces.set_alias, ref, name, consent)
        except KeyError:
            return JSONResponse({"detail": "no such person in the face memory"}, status_code=404, headers=NO_STORE)
        except ValueError as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        faces_event("faces_alias", pid=got["pid"], alias=got["alias"])
        return JSONResponse(got, headers=NO_STORE)

    @app.post("/api/faces/forget_name", include_in_schema=False)
    async def faces_forget_name(request: Request) -> Response:
        """Item 11: "Forget <name>": the face person (gallery and name), their body embeddings when in view, every memory row of each
        session they were in (MemoryStore.forget_person), the scene rows and keyframes of those sessions (they may show the person),
        their alerts' clips, person and evidence in the history (`forget_person`), the notifier's rows and false-alarm ratings of those
        alerts, the cached animated clips and digest hours, and every routine naming the name. Only the last
        face.MAX_SESSIONS_PER_PERSON sessions of a person are known, so older sessions are not reached."""
        if named_in is None:
            return faces_off()
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            return JSONResponse({"detail": "give the name"}, status_code=400, headers=NO_STORE)
        hit = next(((n, d) for n, d in live.faces.aliases().items() if n.lower() == " ".join(name.split()).lower()), None)
        if hit is None:
            return JSONResponse({"detail": "nobody has that name"}, status_code=404, headers=NO_STORE)
        n, d = hit
        mem = getattr(history, "memory", None)
        stable = live.labels.stable

        def run() -> dict:
            live.faces.forget_pid(d["pid"])
            if stable is not None and d.get("label"):
                stable.memory.clear(d["label"])
            pids = list(d["person_ids"])
            sessions = sorted({pid.split("@", 1)[1] for pid in pids if "@" in pid})
            rows = sum(mem.forget_person(pid) for pid in pids) if mem is not None else 0
            if mem is not None and hasattr(mem, "forget_sources"):
                rows += sum(mem.forget_sources(sid, ("scene",)) for sid in sessions)
            frames = sum(keyframes.forget(sid) for sid in sessions) if keyframes is not None else 0
            aids = history.forget_person(pids) if hasattr(history, "forget_person") else []
            if live.notifier is not None and aids:
                live.notifier.forget(aids=aids)
            if live.suppressor is not None and aids:
                live.suppressor.forget(aids=aids)
            dropped = live.routines.drop_person(n)
            commit = getattr(history, "commit", None)
            if callable(commit):
                commit()
            return {"forgotten": n, "sessions": len(pids), "rows": rows, "keyframes": frames, "alerts": len(aids),
                    "routines": len(dropped)}

        try:
            got = await asyncio.to_thread(run)
        except Exception as e:  # noqa: BLE001 - reported to the page
            print(f"live: forget name: {type(e).__name__}", flush=True)
            return JSONResponse({"detail": "the person could not be forgotten"}, status_code=500, headers=NO_STORE)
        cache = getattr(app.state, "digest_cache", None)
        if cache is not None:
            cache.clear()
        clear_clips = getattr(app.state, "clear_clips", None)
        if callable(clear_clips):
            clear_clips()
        faces_event("faces_forgotten", person=d.get("label"), named=True)
        return JSONResponse(got, headers=NO_STORE)

    def set_camera_name(cam_key: str, name: str) -> str:
        """The name of the camera `cam_key` (the slot index as text: "0", "1", ...; stored under the history root; "" removes it); every
        page is told (`camera_named`, from that camera's hub). Docs/MULTICAM_DESIGN.md: also on the camera's current history session."""
        got = live.cam_names.set_camera_name(cam_key, name)
        slot = live.slot_at(cam_key) or live.slots[0]
        rename = getattr(history, "rename_camera", None)
        if callable(rename):
            rename(slot.cam_key, got or None)
        commit_fn = getattr(history, "commit", None)
        if callable(commit_fn):
            commit_fn()
        if slot.index == 0:
            faces_event("camera_named", cam=cam_key, name=got)
        else:      # the camera's own hub (its events carry `cam`, the slot index)
            rel = getattr(slot.system.loop, "_rel", None)
            slot.system.hub({"type": "camera_named", "t": rel() if callable(rel) else 0.0, "name": got})
        return got

    app.state.set_camera_name = set_camera_name

    def clear_slot(slot: CamSlot) -> None:
        """Step 6 (`Live.slot_changed`, a slot given to another camera): the rules, the zones and the name of the camera it had."""
        Live.clear_slot(live, slot)
        if live.zones.get(slot.cam_key):
            live.zones.set(slot.cam_key, [])
            if slot.index == 0:
                faces_event("zones_changed", zones=[])
            else:
                rel = getattr(slot.system.loop, "_rel", None)
                slot.system.hub({"type": "zones_changed", "t": rel() if callable(rel) else 0.0, "zones": []})
        if live.cam_names.get(str(slot.index)):
            set_camera_name(str(slot.index), "")
    live.clear_slot = clear_slot

    @app.post("/api/cameras/name", include_in_schema=False)
    async def cameras_name(request: Request) -> Response:
        """{cam, name}: name a camera slot ("" removes the name): slot 0 .. N-1 (docs/MULTICAM_DESIGN.md; one camera: slot 0)."""
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        cam = body.get("cam", 0)
        if isinstance(cam, bool) or not str(cam).isdigit() or live.slot_at(str(cam)) is None:
            return JSONResponse({"detail": "no such camera"}, status_code=404, headers=NO_STORE)
        cam = int(cam)
        try:
            got = await asyncio.to_thread(set_camera_name, str(cam), body.get("name"))
        except CN.CameraNameError as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        return JSONResponse({"cam": int(cam), "name": got}, headers=NO_STORE)

    @app.post("/api/cameras/pause", include_in_schema=False)
    async def cameras_pause(request: Request) -> Response:
        """{cam, minutes}: pause watching on one camera slot for `minutes` (1-1440; 0 resumes): each of its rules is snoozed through
        the per-rule pause path. -> {cam, paused_until (wall s, null when resumed), labels}. GET /api/cameras shows it (paused,
        paused_until)."""
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        cam = body.get("cam", 0)
        slot = None if isinstance(cam, bool) or not str(cam).isdigit() else live.slot_at(str(cam))
        if slot is None:
            return JSONResponse({"detail": "no such camera"}, status_code=404, headers=NO_STORE)
        minutes = body.get("minutes")
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not 0 <= minutes <= 1440:
            return JSONResponse({"detail": "minutes must be an integer in 0..1440"}, status_code=400, headers=NO_STORE)
        if not hasattr(slot.system.loop, "set_pause"):
            return JSONResponse({"detail": "pause is not supported here"}, status_code=404, headers=NO_STORE)
        until = web.pause_until(time.time(), minutes)
        labels = await asyncio.to_thread(live.pause_watching, slot, until)
        return JSONResponse({"cam": slot.index, "paused_until": until or None, "labels": labels}, headers=NO_STORE)

    # item 9: zones and privacy masks of the camera (normalised polygons)
    @app.get("/api/zones", include_in_schema=False)
    def zones_get(cam: str | None = None) -> Response:
        slot = live.slot_at(cam)      # step 7: ?cam=<slot>; the zones are kept under its camera key (slot 0: ZONE_CAM)
        if slot is None:
            return JSONResponse({"detail": "no such camera slot"}, status_code=404, headers=NO_STORE)
        return JSONResponse({"camera": slot.cam_key, "zones": [dataclasses.asdict(z) for z in live.zones.get(slot.cam_key)]}, headers=NO_STORE)

    @app.post("/api/zones", include_in_schema=False)
    async def zones_set(request: Request, cam: str | None = None) -> Response:
        slot = live.slot_at(cam)
        if slot is None:
            return JSONResponse({"detail": "no such camera slot"}, status_code=404, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        zs = body.get("zones")
        if not isinstance(zs, list) or not all(isinstance(z, dict) for z in zs):
            return JSONResponse({"detail": "zones must be a list of objects"}, status_code=400, headers=NO_STORE)
        try:
            made = await asyncio.to_thread(live.zones.set, slot.cam_key, zs)
        except (ValueError, TypeError) as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        out = [dataclasses.asdict(z) for z in made]
        if slot.index == 0:
            faces_event("zones_changed", zones=out)
        else:      # the camera's own hub: its event carries `cam`
            rel = getattr(slot.system.loop, "_rel", None)
            slot.system.hub({"type": "zones_changed", "t": rel() if callable(rel) else 0.0, "zones": out})
        return JSONResponse({"camera": slot.cam_key, "zones": out}, headers=NO_STORE)

    # item 10: routine checks
    @app.get("/api/routines", include_in_schema=False)
    @web.blocking
    def routines_get() -> Response:
        now = time.time()
        out = []
        for r in live.routines.list():
            lo = int(RT.day_start_s(now, r.tz_offset_min) * 1000)
            try:
                n = routine_count(r, lo, int(now * 1000))
            except Exception:  # noqa: BLE001 - shown without a count
                n = None
            out.append({**live.routines.to_dict(r), "count": n, "state": None if n is None else RT.evaluate(r, n, now)})
        return JSONResponse({"routines": out}, headers=NO_STORE)

    @app.post("/api/routines", include_in_schema=False)
    async def routines_post(request: Request, cam: str | None = None) -> Response:
        """{"text": "remind me if P1 has not taken medicine by 9 PM", "tz_offset_min"} or {"what", "by": "HH:MM", "min_count",
        "person", "tz_offset_min"}; `?cam=<slot>` names the camera it counts on (default 0)."""
        slot = live.slot_at(cam)
        if slot is None:
            return JSONResponse({"detail": "no such camera slot"}, status_code=404, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        tz = body.get("tz_offset_min", 0)
        if not isinstance(tz, int) or isinstance(tz, bool):
            return JSONResponse({"detail": "tz_offset_min must be an integer"}, status_code=400, headers=NO_STORE)
        try:
            if isinstance(body.get("text"), str):
                r = RT.parse_routine(body["text"], tz)
                if r is None:
                    raise ValueError("say it like: remind me if P1 has not taken medicine by 9 PM")
            else:
                m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(body.get("by") or ""))
                if m is None or int(m.group(1)) > 23 or int(m.group(2)) > 59:
                    raise ValueError("by must be HH:MM")
                r = RT.Routine(what=str(body.get("what") or ""), by_min=int(m.group(1)) * 60 + int(m.group(2)),
                               min_count=body.get("min_count") or 1, tz_offset_min=tz, person=body.get("person") or None)
            add_routine(r, slot=slot.index)
        except (ValueError, TypeError) as e:
            return JSONResponse({"detail": str(e)}, status_code=400, headers=NO_STORE)
        return JSONResponse({"routine": live.routines.to_dict(r)}, headers=NO_STORE)

    @app.delete("/api/routines", include_in_schema=False)
    def routines_delete(id: str = "") -> Response:
        if not live.routines.delete(id):
            return JSONResponse({"detail": "no such routine"}, status_code=404, headers=NO_STORE)
        return JSONResponse({"deleted": id}, headers=NO_STORE)

    @app.post("/api/memory/forget", include_in_schema=False)
    async def memory_forget(request: Request) -> Response:
        """T305: {"session": "<id>"} removes that session's memory rows (captions, scene, appearance, alerts, checks) and keyframes;
        {"all": true} removes every one. RAM and disk, then a Volume commit."""
        mem = getattr(history, "memory", None)
        if mem is None:
            return JSONResponse({"detail": "the person memory is off"}, status_code=503, headers=NO_STORE)
        body = await json_body(request)
        if isinstance(body, JSONResponse):
            return body
        session, everything = body.get("session"), body.get("all") is True
        if everything == (session is not None) or (session is not None and (not isinstance(session, str)
                                                                             or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", session))):
            return JSONResponse({"detail": "give a session id or all: true"}, status_code=400, headers=NO_STORE)
        sid = None if everything else session

        def forget() -> dict:
            rows = mem.forget(sid)
            frames = keyframes.forget(sid) if keyframes is not None else 0
            if live.notifier is not None:      # R2 M5: the escalation rows and false-alarm ratings of that session (or all) go too
                live.notifier.forget(session=sid, everything=sid is None)
            if live.suppressor is not None:
                live.suppressor.forget(session=sid, everything=sid is None)
            commit = getattr(history, "commit", None)
            if callable(commit):
                commit()
            return {"rows": rows, "keyframes": frames}
        try:
            got = await asyncio.to_thread(forget)
        except Exception as e:  # noqa: BLE001 - reported to the page; the server goes on
            print(f"live: memory forget: {type(e).__name__}", flush=True)
            return JSONResponse({"detail": "the memory could not be cleared"}, status_code=500, headers=NO_STORE)
        cache = getattr(app.state, "digest_cache", None)      # the digest's closed hours were built from the rows just removed
        if cache is not None:
            cache.clear()
        print(f"live: memory forget: {'all' if sid is None else 'one session'}: {got['rows']} rows, {got['keyframes']} keyframes", flush=True)
        return JSONResponse({"forgotten": got, "all": sid is None}, headers=NO_STORE)

    @app.get(FAVICON_PATH, include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)      # browsers ask for it on every page; no icon, and no 404 in the console

    # T243 (C-23): /static is served from memory (static_file above), not by StaticFiles (a worker thread per file)

    async def admit(ws: WebSocket) -> bool:
        """Accept, or accept and close with 4401 (a close before accept would reach the client as a bare HTTP 403)."""
        live.aio = asyncio.get_running_loop()
        if live.watchdog is None:
            live.watchdog = LoopWatchdog(live.aio, threading.get_ident(), gc_pauses=live.gc_pauses.install()).start()      # T220, T223: the stacks when it is blocked
        await ws.accept()
        if not auth.ok(ws) or foreign_origin(ws.headers.get("origin"), ws.headers.get("host")):      # T243 (C-21): no other site's page
            await ws.close(code=CLOSE_UNAUTHORISED)
            return False
        if live.stopping:      # T237: a page that reconnects after Stop is told again and closed
            try:
                await ws.send_json({"type": "stopping"})
            finally:
                await ws.close(code=CLOSE_STOPPING)
            return False
        return True

    async def ticker(conn: Conn, every_s: float, make) -> None:
        aio = asyncio.get_running_loop()
        while True:
            try:
                conn.send(await aio.run_in_executor(None, make))      # T219: `make` may wait for a lock the watch loop holds
            except Exception as e:  # noqa: BLE001 - one bad reading must not end the ticker
                print(f"live: {conn.kind} ticker: {type(e).__name__}: {e}", flush=True)
            await asyncio.sleep(every_s)

    @app.websocket("/ws/cam")
    async def ws_cam(ws: WebSocket) -> None:
        if not await admit(ws):
            return
        conn = Conn(ws, "phone")
        slog.event("ws", path="/ws/cam", ev="open")
        tasks = [asyncio.create_task(conn.writer()), asyncio.create_task(ticker(conn, STATUS_EVERY_S, lambda: live.status(live.slot_of(conn))))]
        await live.add_camera(conn)      # T207: the newest camera becomes the active one; the others stand by
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                try:
                    if m.get("bytes") is not None and is_speech(m["bytes"]):
                        live.start_speech(conn, m["bytes"])
                    elif m.get("bytes") is not None:
                        hdr, jpeg = parse_frame_message(m["bytes"])
                        conn.note_frame()
                        ack = frame_ack(conn.ack_each, conn.frames, hdr["seq"], arrived=True)      # T278: on arrival
                        if ack is not None:
                            conn.send(ack)
                        if live.multi and conn.slot is None and not conn.hello_seen and not conn.waiting:
                            live.assign(conn, None)      # step 6: a page without a hello gets a free slot at its first frame
                        slot = live.slot_of(conn)
                        if slot is None or slot.active != conn.id:      # T207: a standby camera's frames are dropped, and it is told so
                            if time.monotonic() - conn.last_standby >= STANDBY_EVERY_S:
                                conn.last_standby = time.monotonic()
                                conn.send({"type": "standby"})
                            continue
                        live.settle(conn)      # T243 (C-19): no hello came before this frame: the reset is decided now
                        if slot.resetting:      # T223: the loop is being reset for this camera (a background thread): the frame would be cleared
                            continue
                        if slot.src.push(hdr["seq"], hdr["t_capture_ms"], jpeg) is not False:      # T232: and to the viewers, as it came
                            t = getattr(slot.src, "last_push_t", None)
                            zs = live.zones.get(slot.cam_key) if live.zones is not None else []      # step 6: the slot's zones
                            if any(z.kind == "ignore" for z in zs):      # item 9: the viewers get the masked picture (raw only without masks)
                                jpeg = await asyncio.to_thread(masked_jpeg, jpeg, zs)
                            if jpeg is not None:
                                slot.video.publish(hdr, jpeg, t if t is not None else time.monotonic())
                        conn.frames += 1
                        ack = frame_ack(conn.ack_each, conn.frames, hdr["seq"], arrived=False)
                        if ack is not None:
                            conn.send(ack)
                    elif m.get("text") is not None:
                        msg = parse_text_message(m["text"])
                        if msg["type"] not in ("ping", "alert_seen"):
                            conn.touched = time.monotonic()
                        if msg["type"] == "lens":      # T243 (C-22)
                            live.lens_changed(conn)
                        elif msg["type"] == "sound":      # T243 (C-32)
                            conn.sound_locked = msg["locked"]
                        elif msg["type"] == "ping":
                            slot = live.slot_of(conn) or live.slots[0]
                            if slot.active == conn.id:      # the clock offset is the active camera's (step 6: of its slot)
                                slot.src.ping(msg["t_ms"], msg.get("rtt_ms"))
                            conn.send({"type": "pong", "t_ms": msg["t_ms"], "server_ms": slot.src.now() * 1000.0})
                        elif msg["type"] == "use":
                            live.activate(conn.id, explicit=True)
                        elif msg["type"] == "alert_seen":      # latency study L1 (clock "mono": the pong's server_ms)
                            live.alert_seen(msg, live.slot_of(conn))
                        elif msg["type"] == "paused":      # T232: the dashboards show "Camera paused" (state.camera.paused)
                            conn.paused = msg["paused"]
                        elif msg["type"] == "overlay_sub":      # T228: "Show how it works" on or off
                            live.overlay_set(conn, bool(msg.get("on")))
                        else:
                            conn.device = str(msg.get("device") or "") or None
                            conn.ack_each = msg.get("ack_each") is True      # T278
                            if live.slot_of(conn) is not None and live.slot_of(conn).active == conn.id:
                                live.slot_of(conn).src.device = conn.device
                            conn.hello_seen = True
                            if msg.get("cam_id"):      # T214: the same page after a reconnect keeps its role
                                live.identify(conn, msg["cam_id"])
                            elif live.multi and conn.slot is None:      # step 6: a page without an id gets a free slot
                                live.assign(conn, None)
                            else:
                                live.send_cameras()
                            live.settle(conn)      # T243 (C-19)
                except BadMessage as e:
                    live.bad_messages += 1
                    conn.send({"type": "error", "reason": str(e)})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            live.overlay_drop(conn)
            live.remove_camera(conn)
            slog.event("ws", path="/ws/cam", ev="close", frames=conn.frames, bad=live.bad_messages)

    @app.websocket(VIDEO_PATH)
    async def ws_video(ws: WebSocket) -> None:      # T232: the live picture, pushed (the dashboards no longer poll /api/frame.jpg)
        if not await admit(ws):
            return
        slot = live.slot_at(ws.query_params.get("cam"))      # step 7: /ws/video?cam=<slot> (default 0)
        if slot is None:
            await ws.close(code=CLOSE_NO_SLOT)
            return
        live.ensure_tracks_relay(slot)      # T243 (C-76): the boxes with every tracker result, on this socket (text messages)
        await serve_viewer(ws, slot.video)

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        if not await admit(ws):
            return
        conn = Conn(ws, "dashboard")
        cookie = ws.cookies.get(SESSION_COOKIE)      # T276: the session the page's socket already carries (admit checked it)
        if auth.session_ok(cookie):
            conn.session_key = hashlib.sha256(cookie.encode()).hexdigest()
            conn.on_lost = live.keep_reply
        slog.event("ws", path="/ws/events", ev="open")
        live.dashboards.add(conn)
        conn.send({"type": "cameras", "cameras": live.cameras()})
        tasks = [asyncio.create_task(conn.writer())]
        try:
            conn.send(live.last_state or await asyncio.get_running_loop().run_in_executor(None, live.build_state))      # T214: the page need not wait for the next tick
        except Exception as e:  # noqa: BLE001
            print(f"live: state: {type(e).__name__}: {e}", flush=True)
        live.ensure_state_task()      # T214: one state per tick for every dashboard
        for kept in live.take_replies(conn.session_key):      # T276: a push-to-talk answer that the session's previous socket missed
            conn.send(kept)
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                msg = None
                if m.get("text") is not None:
                    try:
                        msg = json.loads(m["text"])
                    except ValueError:
                        msg = None
                ping = isinstance(msg, dict) and msg.get("type") in ("ping", "alert_seen")      # T280: the liveness check; L1: a report
                if not ping:
                    conn.touched = time.monotonic()      # T243 (C-32): the dashboard used last speaks when no camera page does
                if m.get("bytes") is not None:      # T187: the dashboard's push-to-talk
                    live.start_speech(conn, m["bytes"])
                elif m.get("text") is not None:      # T207: use_camera, camera_cmd
                    if ping and msg.get("type") == "alert_seen":      # latency study L1
                        live.alert_seen(msg)
                    elif ping:
                        conn.send(pong(msg))
                    elif isinstance(msg, dict) and msg.get("type") == "sound" and isinstance(msg.get("locked"), bool):      # T243 (C-32)
                        conn.sound_locked = msg["locked"]
                    elif isinstance(msg, dict) and msg.get("type") in ("use_camera", "camera_cmd"):
                        live.command(conn, msg)
                    elif isinstance(msg, dict) and msg.get("type") == "overlay_sub":      # T228: "Show how it works" on or off
                        slot = live.slot_at(msg.get("cam"))      # step 6: {"cam": <slot>} picks the camera (default slot 0)
                        if slot is None:
                            conn.send({"type": "error", "reason": "unknown camera slot"})
                        else:
                            live.overlay_set(conn, bool(msg.get("on")), slot)
                    elif isinstance(msg, dict) and msg.get("type") == "ptt" and isinstance(msg.get("on"), bool):      # T279
                        live.ptt(conn, msg["on"])
                    else:
                        conn.send({"type": "error", "reason": "unknown message"})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            conn.closed = True      # T276: a transcript finished after this is kept for the session's next socket
            live.ptt(conn, False)      # T279: a hold ends with its socket
            for t in tasks:
                t.cancel()
            for lost in conn.lost_transcripts():      # T276: queued here but never sent
                live.keep_reply(conn, lost)
            live.dashboards.discard(conn)
            live.overlay_drop(conn)
            slog.event("ws", path="/ws/events", ev="close")

    return app
