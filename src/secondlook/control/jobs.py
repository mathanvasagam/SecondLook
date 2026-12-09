"""T225: the jobs of `lv-control`: account verification, Setup, Start (deploy if needed, warm, ready, auto-stop), Stop.

One job at a time. Progress lines and state changes go to an event list that the SSE route reads (`events_since`). Every action is
written to the audit log (who, what, when, result; no secrets). The state that must survive the container (setup result, live state with
`until`, audit log) is in the Store; `reap()` stops a warm `lv-live` whose `until` has passed (the scheduled function calls it, so the
auto-stop does not depend on this container still being up).

T241 (audit C, ticket 1):
- The running job is a record in the Store (`job`: id, kind, heartbeat) written every `beat_s` by a thread of the job (C-54, C-55). Any
  container sees it: `reap()` leaves a job alone while its heartbeat is younger than `beat_stale_s`; one job at a time holds across
  containers. With a `spawner` (the Modal function `start_job` of scripts/modal_control.py) a Start runs in its own container, not in a
  thread of the web container that scales down or is preempted.
- Stop writes `stop_req` (the job's id) and the state "stopping" at once; the job checks before and after every step, and a deploy child is
  killed (C-59).
- As a net, a "warming" state whose job is gone becomes "ready" when the ready check answers (status, in a thread, and reap).
- Events are kept in the Store with their ids (`events`), so any container serves them and ids do not restart (C-54, C-67).
- The Start job reads lv-live's start-up progress (`Runner.start_progress`, the Modal Dict `lv-live-start` with
  {step, index, of, failed, error}) into `live.warm` {done, total, label}, stops at once on `failed`, and keeps the reason in
  `live.error`; `live.last_ready_s` is the last start's time to ready (C-58).
- The account cannot be switched unless the live state is "stopped"; Start keeps the pair it used (`live_account`), and Stop and the
  reaper use that pair (C-60).
- The budget and its start date are in the Store (`budget`), set from Settings; the spend is cached and refreshed in a thread (C-61, C-66).
- `extend()` adds minutes to `until` (C-62); `revoke_live()` ends lv-live's sessions on "Sign out all devices" (C-65).

Item 7 (idle sleep, opt-in): `idle_sleep_min` in the Store (`IDLE`, 0 = off, else IDLE_MIN..IDLE_MAX minutes). While a session is ready,
the running-session loop reads lv-live's /api/state `activity` {last_person_wall, last_motion_wall} every IDLE_POLL_S and stops the
session with reason "idle" when neither a person nor motion was seen for that long (and the session has been ready that long): one
audit row, one `idle_sleep` event, one notification through alerting.py. The stopped state keeps `stop_reason` "idle"; only then does
`wake()` (POST /api/c/wake, the RTSP bridge on motion) start a session again, at most once per WAKE_GAP_S. A wake takes a cold start
(about 2-3 minutes): events in that time are missed."""
from __future__ import annotations

import datetime
import os
import re
import secrets
import threading
import time

from secondlook.control import keys, move, recovery
from secondlook.control import store as ST
from secondlook.control.config import ControlCfg
from secondlook.control.runner import AccountError, Runner

LIVE_STATES = ("stopped", "starting", "warming", "ready", "stopping")
MAX_EVENTS = 500
FLUSH_S = 1.0                  # log lines are written to the Store at most this often (state, ready and job events at once)
JOB, STOP_REQ, EVENTS, BUDGET = "job", "stop_req", "events", "budget"
DEADMAN = "deadman"                                    # item 5: {fails, alerted, since} of lv-live's /healthz, read by the reaper
DEADMAN_FAILS = 2                                      # item 5: consecutive failed reaper probes (5 min apart) before "service down"
DEADMAN_POLL_S = 300.0                                 # the Start job's own dead-man probe of a ready session (the reaper skips a
                                                       # running job, so without it the check never ran during a normal session)
NO_SPEND = {"used": None, "left": None, "budget": None, "since": None}
LIVE_DEFAULT = {"state": "stopped", "ready_at": None, "url": None, "until": None}
RUNNING_STATES = ("starting", "warming", "ready")      # T325: the states a Stop turns into "stopping"
NOTIFY_KEYS = ("notify_url", "was_ready")              # T325 (F10-C1): written by stop_live, consumed by _stop_now
IDLE = "idle_sleep"                                    # item 7: {"minutes": N} (0 = off)
MOVE = "move"                                          # {"url", "carried": [names], "at", "update_at"}: the move to another account
UPDATE_EVERY_S = 900.0                                 # the new app is redeployed for the move at most this often
IDLE_MIN, IDLE_MAX = 15, 240                           # item 7: the accepted idle times in minutes (besides 0 = off)
IDLE_POLL_S = 60.0                                     # item 7: lv-live's activity is read at most this often in a ready session
IDLE_REASON = "idle"                                   # item 7: live.stop_reason of a session stopped by idle sleep
BUDGET_REASON = "budget"                               # live.stop_reason of a session stopped early for a low budget (the UI's banner)
WAKE = "wake"                                          # item 7: {"at": t} of the last accepted wake
WAKE_GAP_S = 300.0                                     # item 7: at most one wake start per this many seconds
PROGRESS_LOG_S = 60.0                                  # T325 (F28-5a): at most one "progress not read" line per this many seconds
# T302: Setup's steps, in the order of its log lines (`step` of each, = SETUP_STEPS of static/app.js): secrets, volumes (and dicts),
# restore, deploy (lv-live), tests, cleanup (stop), control (deploy lv-control; only after a good run).
SETUP_STEP_IDS = ("secrets", "volumes", "restore", "deploy", "tests", "cleanup", "control")
SETUP_STEPS = len(SETUP_STEP_IDS)


def missing_secrets() -> dict:
    """The Secrets Setup creates only when absent, with fresh values (a new face key or control key would make stored data unreadable)."""
    return {"lv-confirm-token": {"LV_CONFIRM_TOKEN": keys.new_key()}, "lv-face-key": {"LV_FACE_KEY": keys.new_fernet_key()},
            "lv-control-key": {"LV_CONTROL_KEY": keys.new_fernet_key()},
            "lv-memory-key": {"LV_MEMORY_KEY": keys.new_fernet_key()}}      # T305: the keyframes' AES-GCM key (32 bytes, base64)


def memory_secret() -> dict:
    """T305: the keyframes' key alone, for a Start on an account whose Setup ran before T305 (created only when absent)."""
    return {"lv-memory-key": missing_secrets()["lv-memory-key"]}


MEMORY_DEPLOY = {"LV_MEMORY_SECRET": "1", "LV_MEMORY_V2": "1", "LV_BATCHED_PREFILL": "1"}      # T305+: Memory v2 + keyframes secret + batched prefill
# The tested features every Start deploys (2 Dec 2026). Latency: the best measured setup (continuous
# windows at 16 stored frames a second, the async proposer engine, a 336 px proposer input, per-engine locks, frame-synced windows;
# evidence to client p50 0.497 s, 60/60 falls). False-alarm memory acting (watch/suppress.py "on": an alert that matches a rated false
# alarm is held back, only for rules that are not life-safety and after 3 rated true alerts; held alerts stay listed with Undo).
# Each one can be overridden by setting the same variable when lv-control is deployed (e.g. LV_SUPPRESS=tag).
FEATURE_DEPLOY = {"LV_STEP_S": "auto", "LV_KEEP_FPS": "16", "LV_PROPOSER_ASYNC": "1", "LV_PROPOSER_LONG_SIDE": "336",
                  "LV_ENGINE_LOCKS": "1", "LV_FRAME_SYNC": "1", "LV_SUPPRESS": "on",
                  "LV_MULTI_CAM": "2"}      # 4 Dec 2026: two cameras on the one GPU


class JobError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


class Cancelled(Exception):
    """Stop was pressed while the Start job ran."""


class StartFailed(Exception):
    """lv-live reported a failed start-up step; the message is the reason shown in the app."""


def http_probe(url: str, key: str, timeout: float = 10.0, get=None) -> bool:
    """`lv-live`'s ready check. T302: /healthz (no key) answers {"ready": true} (the models are loaded and the server started: T266), then
    /api/state with the key in the X-LV-Key header answers 200 (the app of this key). A cold container (first Start on a new account) makes
    a request wait or fail: that is "not ready yet" and the Start job asks again until `ready_timeout_s`."""
    import httpx
    get = get or httpx.get
    base = url.rstrip("/")
    try:
        h = get(base + "/healthz", timeout=timeout)
        if h.status_code != 200 or (h.json() or {}).get("ready") is not True:
            return False
        return get(base + "/api/state", headers={"X-LV-Key": key}, timeout=timeout).status_code == 200
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def _post(url: str, path: str, key: str, timeout: float) -> bool:
    import httpx
    try:
        return httpx.post(url.rstrip("/") + path, headers={"X-LV-Key": key}, timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def http_notify_stopping(url: str, key: str, timeout: float = 5.0) -> bool:
    """T237: tell a running `lv-live` that Stop was pressed (POST /api/stopping, the key in X-LV-Key): its pages stop reconnecting. Only
    sent to a ready app (a request to a stopped one would start a container); a failure only costs the pages their N failed tries."""
    return _post(url, "/api/stopping", key, timeout)


def http_revoke_all(url: str, key: str, timeout: float = 5.0) -> bool:
    """T241 (C-65): POST /api/revoke_all on a ready `lv-live` (the key in X-LV-Key): every camera and dashboard session ends."""
    return _post(url, "/api/revoke_all", key, timeout)


CHANNEL_ENV_PATH = "/api/channel_env"      # = live_server.CHANNEL_ENV_PATH
NOTIFY_CREDS = "notify_channels"           # the alert channel settings saved in the app (encrypted in the store; Secret lv-notify)
NOTIFY_SECRET = "lv-notify"


def http_channel_env(url: str, key: str, values: dict, timeout: float = 10.0) -> dict | None:
    """4 Dec 2026: the saved channel settings to a ready `lv-live` (they apply at once) -> its configured channels, or None."""
    import httpx
    try:
        r = httpx.post(url.rstrip("/") + CHANNEL_ENV_PATH, headers={"X-LV-Key": key}, json={"values": values}, timeout=timeout)
        return (r.json() or {}).get("configured") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


def http_activity(url: str, key: str, timeout: float = 10.0, get=None) -> dict | None:
    """Item 7: lv-live's /api/state `activity` ({"last_person_wall", "last_motion_wall"}, epoch s or None), or None when it cannot be
    read (then the idle check waits: an unknown is never taken for "idle"). Only called while lv-live runs (no wake-up)."""
    import httpx
    get = get or httpx.get
    try:
        r = get(url.rstrip("/") + "/api/state", headers={"X-LV-Key": key}, timeout=timeout)
        if r.status_code != 200:
            return None
        act = (r.json() or {}).get("activity")
        return act if isinstance(act, dict) else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


def idle_since(activity: dict, ready_at: float) -> float:
    """Item 7: the time from which the room counts as quiet: the newest of the last person, the last motion and the session's ready time."""
    out = float(ready_at)
    for k in ("last_person_wall", "last_motion_wall"):
        v = activity.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out = max(out, float(v))
    return out


def first_of_month(now: float) -> str:
    return datetime.datetime.fromtimestamp(now, datetime.UTC).strftime("%Y-%m-01T00:00:00+00:00")


class Manager:
    def __init__(self, store: ST.Store, runner: Runner, cfg: ControlCfg, live_key: str, probe=http_probe, clock=time.time,
                 wait=None, log_sink=print, notify=http_notify_stopping, revoke=http_revoke_all, spawner=None, environ=None,
                 pusher=None, setup_spawner=None, control_url="", health_probe=None, alert=None, activity=http_activity) -> None:
        self.store, self.runner, self.cfg, self.live_key, self.probe, self.clock = store, runner, cfg, live_key, probe, clock
        self.notify, self.revoke, self.spawner, self.setup_spawner = notify, revoke, spawner, setup_spawner
        self.control_url = control_url
        # item 5: the dead-man check's probe (url -> bool); by default the ready check (`probe`: /healthz, then /api/state with the key)
        self.health_probe = health_probe or (lambda url: self.probe(url, self.live_key))
        self.alert = alert      # item 5: text -> None (alerting.send_service_alert when None)
        self.activity = activity      # item 7: (url, key) -> lv-live's /api/state activity dict, or None
        self.pusher = pusher      # T251 (C-54): push.Push (the ready notice by Web Push), or None (not configured)
        self.environ = os.environ if environ is None else environ
        self.remote_app = move.RemoteApp      # (url) -> move.RemoteApp: the app this one moved to (tests inject a fake)
        self.cancel = threading.Event()
        self.wait = wait or (lambda s: self.cancel.wait(s))      # -> True when cancelled
        self.log_sink = log_sink
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._pending: list[dict] = []
        self._flushed_at = 0.0
        self._step: str | None = None
        self._job: dict | None = None
        self._thread: threading.Thread | None = None
        self._spend: tuple[float, tuple, dict] | None = None
        self._spend_thread: threading.Thread | None = None
        self._net_thread: threading.Thread | None = None
        self._net_at = -1e9

    # ---------------------------------------------------------------- events, audit, log
    def emit(self, type_: str, data) -> None:
        with self._lock:
            self._pending.append({"type": type_, "data": data})
            due = type_ != "log" or time.monotonic() - self._flushed_at >= FLUSH_S
        if due:
            self.flush()

    def flush(self) -> None:
        """Pending events to the Store, numbered from its counter (so the ids go on across containers and restarts)."""
        with self._flush_lock:
            with self._lock:
                rows, self._pending = self._pending, []
            self._flushed_at = time.monotonic()
            if not rows:
                return
            try:
                with self.store.lock:
                    d = self.store.get_json(EVENTS, {})
                    n, out = int(d.get("next", 1)), list(d.get("rows", []))
                    for r in rows:
                        out.append({"id": n, **r})
                        n += 1
                    self.store.put_json(EVENTS, {"next": n, "rows": out[-MAX_EVENTS:]})
            except Exception as e:  # noqa: BLE001 - an event that cannot be written must not stop a job
                self.log_sink(f"[control] events not written: {type(e).__name__}")

    def events_since(self, last_id: int) -> list[dict]:
        self.flush()
        d = self.store.get_json(EVENTS, {})
        if last_id >= int(d.get("next", 1)):      # an id from before the list was replaced: send everything
            last_id = 0
        return [e for e in d.get("rows", []) if e["id"] > last_id]

    def scrubbed(self, text: str) -> str:
        return ST.scrub(str(text), self.store.secret_values() + [self.live_key])

    def log(self, line: str, step: str | None = None) -> None:
        """A progress line; T241 (C-56): the event's data is {text, step}, the step of the app's checklist that runs."""
        line = self.scrubbed(line)[:500]
        if step:
            self._step = step
        self.log_sink(f"[control] {line}")
        self.emit("log", {"text": line, "step": self._step})

    def audit(self, who: str, what: str, result: str) -> None:
        with self.store.lock:
            rows = self.store.get_json("audit", [])
            rows.append({"t": round(self.clock(), 1), "who": who, "what": what, "result": self.scrubbed(result)[:200]})
            self.store.put_json("audit", rows[-self.cfg.audit_keep:])
        self.log_sink(f"[control] audit {who} {what} {self.scrubbed(result)[:200]}")

    def audit_tail(self) -> list[dict]:
        return self.store.get_json("audit", [])[-self.cfg.audit_keep:]

    # ---------------------------------------------------------------- state
    def setup_state(self) -> dict:
        return self.store.get_json("setup", {"state": "none", "last_run": None, "tests": {"passed": 0, "failed": 0}})

    def live_state(self) -> dict:
        return self.store.get_json("live", {"state": "stopped", "ready_at": None, "url": None, "until": None})

    def set_live(self, **kw) -> dict:
        """T325 (F10-C2): a read-modify-write on the live state's generation (Store.update_json), so a change of another container
        between the read and the write is never overwritten; every write bumps the generation."""
        d = self.store.update_json("live", lambda cur: {**(cur or LIVE_DEFAULT), **kw}, None)
        self.emit("state", {"live": d})
        return d

    def set_setup(self, **kw) -> dict:
        with self.store.lock:
            d = {**self.setup_state(), **kw}
            self.store.put_json("setup", d)
        self.emit("state", {"setup": d})
        return d

    def job_record(self) -> dict | None:
        return self.store.get_json(JOB)

    def job_alive(self, rec=ST._UNSET) -> bool:
        """A job of any container whose heartbeat is younger than `beat_stale_s` (`rec`: a record already read, None for none)."""
        rec = self.job_record() if rec is ST._UNSET else rec
        return bool(rec) and self.clock() - float(rec.get("beat", 0)) < self.cfg.beat_stale_s

    def _running(self) -> tuple[str | None, str | None]:
        """(kind, id) of the job that runs here or in another container."""
        with self._lock:
            if self._job:
                return self._job["kind"], self._job["id"]
        rec = self.job_record()
        return (rec["kind"], rec["id"]) if self.job_alive(rec) else (None, None)

    # ---------------------------------------------------------------- budget and spend
    def budget(self) -> dict | None:
        """{"usd", "since", "source"}: the one set in Settings, else LV_BUDGET_USD of the deploy (since LV_BUDGET_START or the first of
        the month, as before), else None."""
        b = self.store.get_json(BUDGET)
        if b:
            return {**b, "source": "settings"}
        usd = (self.environ.get("LV_BUDGET_USD") or "").strip()
        if not usd:
            return None
        try:
            v = float(usd)
        except ValueError:
            return None
        since = (self.environ.get("LV_BUDGET_START") or "").strip() or first_of_month(self.clock())
        return {"usd": v, "since": since, "source": "deploy"}

    # ---------------------------------------------------------------- alert channels saved in the app (4 Dec 2026)
    def notify_channels(self) -> dict:
        """Which alert channels have their settings, and which settings are filled (names only, never a value)."""
        from secondlook.watch import notify as NT
        creds = self.store.get_secret(NOTIFY_CREDS) or {}
        return {"configured": NT.configured(creds), "filled": sorted(k for k, v in creds.items() if v)}

    def _has_channels(self) -> bool:
        st = getattr(self, "store", None)
        try:
            return bool(st is not None and st.get_secret(NOTIFY_CREDS))
        except Exception:  # noqa: BLE001 - an unreadable record is no channel (the deploy goes on)
            return False

    def set_notify_channels(self, values: dict, who: str) -> dict:
        """Merge `values` ({setting: text, or "" / None to clear}) into the saved channel settings, write them as the account's Secret
        `lv-notify` (every Start attaches it) and pass them to a running `lv-live` so they apply now. -> notify_channels() plus `live`
        (the running service's configured channels, or None when nothing runs or it was not reached)."""
        from secondlook.watch import notify as NT
        bad = [k for k in values if k not in NT.ENV_KEYS]
        if bad:
            raise JobError(400, f"unknown setting: {bad[0]}")
        creds = dict(self.store.get_secret(NOTIFY_CREDS) or {})
        for k, v in values.items():
            v = "" if v is None else str(v).strip()
            if len(v) > 2000:
                raise JobError(400, f"{k} is too long")
            if v:
                creds[k] = v
            else:
                creds.pop(k, None)
        env = self.account_env()
        try:
            self.runner.create_secrets(env, {NOTIFY_SECRET: creds or {"LV_NOTIFY_NONE": "1"}}, self.log)
        except Exception as e:
            raise JobError(502, "the channel settings could not be saved on the Modal account") from e
        self.store.put_secret(NOTIFY_CREDS, creds)
        self.audit(who, "notify_channels", f"{len(creds)} setting(s) saved")
        live = self.live_state()
        got = None
        if live.get("state") == "ready" and live.get("url"):
            got = http_channel_env(live["url"], self.live_key, {k: creds.get(k, "") for k in NT.ENV_KEYS})
        return {**self.notify_channels(), "live": got}

    def set_budget(self, usd, since: str | None, who: str) -> dict:
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not 1 <= float(usd) <= 100_000:
            raise JobError(400, "the budget must be a number of dollars from 1 to 100000")
        today = datetime.datetime.fromtimestamp(self.clock(), datetime.UTC).date()
        try:
            day = datetime.date.fromisoformat(since) if since else today
        except ValueError as e:
            raise JobError(400, "the start date must look like 2026-11-01") from e
        if day > today:
            raise JobError(400, "the start date cannot be in the future")
        b = {"usd": round(float(usd), 2), "since": f"{day.isoformat()}T00:00:00+00:00"}
        self.store.put_json(BUDGET, b)
        self._spend = None
        self.audit(who, "budget", f"${b['usd']:.2f} since {day.isoformat()}")
        return b

    # ---------------------------------------------------------------- item 7: idle sleep and wake
    def idle_minutes(self) -> int:
        d = self.store.get_json(IDLE) or {}
        try:
            n = int(d.get("minutes") or 0)
        except (TypeError, ValueError):
            return 0
        return n if IDLE_MIN <= n <= IDLE_MAX else 0

    def set_idle_sleep(self, minutes, who: str) -> dict:
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not (minutes == 0 or IDLE_MIN <= minutes <= IDLE_MAX):
            raise JobError(400, f"idle sleep must be 0 (off) or {IDLE_MIN} to {IDLE_MAX} minutes")
        d = {"minutes": minutes}
        self.store.put_json(IDLE, d)
        self.audit(who, "idle_sleep", f"{minutes} min" if minutes else "off")
        return d

    def _send_alert(self, text: str, title: str) -> None:
        send = self.alert
        if send is None:
            from secondlook.control.alerting import send_service_alert

            def send(t: str) -> None:
                send_service_alert(t, title=title)
        send(text)

    def _idle_check(self, url: str, ready_at: float, now: float) -> int | None:
        """-> the idle minutes when the session is to sleep now, else None. Never raises (a failed read is not idle)."""
        minutes = self.idle_minutes()
        if not minutes or now - ready_at < minutes * 60:
            return None
        try:
            act = self.activity(url, self.live_key)
        except Exception as e:  # noqa: BLE001 - the session goes on
            self.log_sink(f"[control] activity not read: {type(e).__name__}")
            return None
        if not isinstance(act, dict):
            return None
        return minutes if now - idle_since(act, ready_at) >= minutes * 60 else None

    def _idle_notice(self, minutes: int) -> None:
        """One audit row, one `idle_sleep` event and one notification for a session that idle sleep stopped. Never raises."""
        try:
            self.audit("idle sleep", "idle_sleep", f"paused: no person or motion for {minutes} min")
            self.emit("idle_sleep", {"type": "idle_sleep", "minutes": minutes, "t": round(self.clock(), 1)})
            self._send_alert(f"Service paused: no activity for {minutes} min", "SecondLook paused")
        except Exception as e:  # noqa: BLE001
            self.log_sink(f"[control] idle notice: {type(e).__name__}")

    def wake(self, who: str) -> dict:
        """POST /api/c/wake (the RTSP bridge saw motion while lv-live was off). Starts a session of `default_minutes` only when idle sleep
        is on and stopped the last session; a running (or starting, or stopping) system is answered as is. -> {"state", "woke"}."""
        live = self.live_state()
        state = live.get("state", "stopped")
        kind = self._running()[0]
        if state != "stopped" or kind:
            return {"state": state, "woke": False}
        if not self.idle_minutes() or live.get("stop_reason") != IDLE_REASON:
            self.audit(who, "wake", "refused: not asleep")
            raise JobError(409, "the live system was not stopped by idle sleep; wake does nothing")
        now = self.clock()
        with self.store.lock:
            last = float((self.store.get_json(WAKE) or {}).get("at") or -1e18)
            wait = int(WAKE_GAP_S - (now - last)) + 1
            if now - last >= WAKE_GAP_S:
                self.store.put_json(WAKE, {"at": round(now, 1)})
                wait = 0
        if wait > 0:
            self.audit(who, "wake", "refused: too soon")
            raise JobError(429, f"a wake was sent less than {int(WAKE_GAP_S / 60)} minutes ago; try again in {wait} s")
        try:
            self.start_live(None, who)
        except JobError as e:
            self.audit(who, "wake", f"refused: {e.message}")
            raise
        self.set_live(woke=True)      # the UI's "Waking up" banner while this session starts (cleared by the next start or stop)
        self.audit(who, "wake", f"started for {self.cfg.default_minutes} min")
        return {"state": "starting", "woke": True}

    def rate(self, gpu: str | None = None) -> float:
        """T328: hourly GPU + CPU/memory rate for LV_LIVE_GPU (falls back to cfg.default_gpu)."""
        return self.cfg.gpu_rate_usd_h(gpu if gpu is not None else self.environ.get("LV_LIVE_GPU"))

    def _live_elapsed_usd(self, now: float) -> float:
        """T328: partial-hour spend estimate for running lv-live since max(last whole hour, started_at)."""
        live = self.live_state()
        if live.get("state", "stopped") == "stopped":
            return 0.0
        started_at = live.get("started_at")
        if started_at is None:
            return 0.0
        last_hour = now - (now % 3600.0)
        elapsed = max(0.0, now - max(last_hour, float(started_at)))
        return (elapsed / 3600.0) * self.rate()

    def _spend_of(self, b: dict) -> dict:
        now = self.clock()
        used = float(self.runner.spend(self.account_env(), b["since"])["used"]) + self._live_elapsed_usd(now)
        return {"used": round(used, 2), "left": round(b["usd"] - used, 2), "budget": b["usd"], "since": b["since"]}

    def spend(self, fresh: bool = False) -> dict:
        """{"used", "left", "budget", "since"}; cached for `spend_cache_s`. Needs a verified account and a budget."""
        self.account_env()
        b = self.budget()
        if b is None:
            raise JobError(409, "No budget is set. Set a budget in Settings; nothing was started.")
        key, now = (b["usd"], b["since"]), self.clock()
        c = self._spend
        if not fresh and c and c[1] == key and now - c[0] < self.cfg.spend_cache_s:
            return c[2]
        d = self._spend_of(b)
        self._spend = (now, key, d)
        return d

    def _spend_view(self, b: dict | None) -> dict:
        """For the status: the cached spend at once; a stale or missing one is refreshed in a thread (C-61: no Modal report inside a
        status request)."""
        if b is None:
            return dict(NO_SPEND)
        key, c = (b["usd"], b["since"]), self._spend
        hit = c[2] if c and c[1] == key else None
        if hit is None or self.clock() - c[0] >= self.cfg.spend_cache_s:
            self._refresh_spend_soon()
        return dict(hit) if hit else {**NO_SPEND, "budget": b["usd"], "since": b["since"], "pending": True}

    def _refresh_spend_soon(self) -> None:
        with self._lock:
            if self._spend_thread is not None and self._spend_thread.is_alive():
                return

            def run() -> None:
                try:
                    self.spend(fresh=True)
                except Exception as e:  # noqa: BLE001 - the next status tries again
                    self.log_sink(f"[control] spend refresh failed: {type(e).__name__}")
            self._spend_thread = threading.Thread(target=run, name="spend", daemon=True)
            self._spend_thread.start()

    def _live_deploy_env(self) -> dict:
        extra = {**MEMORY_DEPLOY, **FEATURE_DEPLOY, **{k: str(self.environ[k]) for k in FEATURE_DEPLOY if self.environ.get(k)}}
        if self.environ.get("LV_NOTIFY") == "1" or self.environ.get("LV_NOTIFY_SECRET") == "1" or self._has_channels():
            extra["LV_NOTIFY_SECRET"] = "1"
        if self.environ.get("LV_MULTI_CAM"):
            extra["LV_MULTI_CAM"] = str(self.environ["LV_MULTI_CAM"])
        return {**extra, **self._control_url_env()}

    def _control_url_env(self) -> dict:
        """T327 (F10-C3): {"LV_CONTROL_URL": url} for the lv-live deploy env, or {} when unknown or invalid."""
        try:
            raw = self.control_url() if callable(self.control_url) else self.control_url
        except Exception:  # noqa: BLE001
            return {}
        url = (raw or "").strip().rstrip("/")
        if url.startswith("https://") and "?" not in url and "#" not in url:
            return {"LV_CONTROL_URL": url}
        return {}

    def _repair_dead_setup(self, setup: dict | None = None, job: str | None = ST._UNSET) -> dict | None:
        """T327 (F10-C4b): a 'running' Setup with no job of fresh heartbeat becomes 'failed' so the UI offers 'Try again'."""
        setup = self.setup_state() if setup is None else setup
        if setup.get("state") != "running":
            return None
        kind = self._running()[0] if job is ST._UNSET else job
        if kind == "setup":
            return None
        return self.set_setup(state="failed", error="Setup was interrupted")

    def status(self, own_origin: str | None = None) -> dict:
        with self.store.snapshot():
            account = self.store.account_public()
            setup, live, rec, b = self.setup_state(), self.live_state(), self.job_record(), self.budget()
            idle = self.idle_minutes()      # item 7
            mv = self.store.get_json(MOVE) or {}
        with self._lock:
            job = self._job["kind"] if self._job else (rec["kind"] if self.job_alive(rec) else None)
        setup = self._repair_dead_setup(setup, job) or setup
        spend = self._spend_view(b) if account["verified"] else dict(NO_SPEND)
        try:      # the configured hourly rate (GPU + margin), so a page can say "about N h left"
            spend["per_hour"] = round(self.rate(), 4)
        except Exception:  # noqa: BLE001 - a bad rate table leaves the hours out, never the status
            spend["per_hour"] = None
        if job is None and live.get("state") == "warming":
            self._net_soon()
        return {"account": account, "setup": setup, "live": live, "job": job, "spend": spend,
                "idle_sleep": {"minutes": idle}, "moved_to": self.moved_to(own_origin, setup, mv)}

    def account_env(self) -> dict:
        """The child-process variables of the account: the pair and, T302, MODAL_ENVIRONMENT when a target environment is set."""
        a = self.store.account()
        if not a:
            raise JobError(409, "no verified Modal account: add the token pair first")
        return recovery.modal_env(a)

    def live_env(self) -> dict:
        """T241 (C-60): the pair lv-live was started with (Stop and the reaper act on that account), else the current one. T302: with
        the environment it was started in."""
        a = self.store.get_secret(ST.LIVE_ACCOUNT)
        if a:
            return recovery.modal_env(a)
        return self.account_env()

    def guard_spend(self, minutes: float = 0) -> dict:
        """Cost guard before Setup, Start and Extend: refuse when no budget is set, the spend cannot be read or less than
        `minutes / 60 * rate + min_left_usd` is left."""
        try:
            d = self.spend(fresh=True)
        except JobError:
            raise
        except Exception as e:
            raise JobError(503, "the spend check failed; nothing was started") from e
        est = max(0.0, float(minutes)) / 60.0 * self.rate()
        need = est + self.cfg.min_left_usd
        if d["left"] < need:
            if est > 0:
                raise JobError(
                    402,
                    f"only ${d['left']:.2f} is left (need ${need:.2f}: ~${est:.2f} estimated for {int(minutes)} min + ${self.cfg.min_left_usd:.2f} minimum); nothing was started",
                )
            raise JobError(402, f"only ${d['left']:.2f} is left (the minimum is ${self.cfg.min_left_usd:.2f}); nothing was started")
        return d

    # ---------------------------------------------------------------- accounts
    def set_account(self, token_id: str, token_secret: str, who: str, environment: str | None = None) -> dict:
        """T302: `environment` (optional) is the target Modal environment of Setup, the restore, Start, Stop and the reaper (Volumes,
        Secrets, Dicts and apps are per environment); empty = the workspace's default environment."""
        token_id, token_secret = token_id.strip(), token_secret.strip()
        if not (8 <= len(token_id) <= 200 and 8 <= len(token_secret) <= 200) or any(c.isspace() for c in token_id + token_secret):
            raise JobError(400, "that does not look like a Modal token pair")
        try:
            environment = recovery.check_environment(environment)
        except ValueError as e:
            raise JobError(400, str(e)) from e
        if self.live_state().get("state", "stopped") != "stopped":      # C-60: the old account's GPU would keep billing
            raise JobError(409, "Stop the live system before switching the account.")
        kind, _ = self._running()
        if kind:
            raise JobError(409, f"a {kind} job is running")
        try:
            ws = self.runner.verify_account(token_id, token_secret, **({"environment": environment} if environment else {}))
        except AccountError as e:
            self.audit(who, "account", "rejected")
            raise JobError(400, str(e)) from e
        self.store.set_account(token_id, token_secret, ws, environment)      # only now: the old pair stayed until this verified
        self._spend = None
        self.set_setup(state="none", last_run=None, tests={"passed": 0, "failed": 0})
        self.audit(who, "account", f"workspace {ws}, token ...{token_id[-4:]}" + (f", environment {environment}" if environment else ""))
        return self.store.account_public()

    def set_environment(self, environment: str | None, who: str) -> dict:
        """T302: change only the target Modal environment of the stored, verified pair (empty = the default environment). The pair is
        verified again on that environment first, so a typo or a missing environment leaves the account as it was."""
        a = self.store.account()
        if not a:
            raise JobError(409, "no verified Modal account: add the token pair first")
        return self.set_account(a["token_id"], a["token_secret"], who, environment or None)

    def set_hf(self, token: str, who: str) -> dict:
        token = token.strip()
        if not 8 <= len(token) <= 300 or any(c.isspace() for c in token):
            raise JobError(400, "that does not look like a Hugging Face token")
        try:
            user = self.runner.verify_hf(token)
        except AccountError as e:
            self.audit(who, "hf", "rejected")
            raise JobError(400, str(e)) from e
        self.store.put_secret(ST.HF, token)
        self.audit(who, "hf", f"user {user}")
        return {"user": user, "verified": True}

    # ---------------------------------------------------------------- job plumbing
    def _begin(self, kind: str) -> str:
        with self._lock:
            if self._job:
                raise JobError(409, f"a {self._job['kind']} job is running")
            with self.store.lock:
                rec = self.job_record()
                if self.job_alive(rec):
                    raise JobError(409, f"a {rec['kind']} job is running")
                job_id = secrets.token_hex(8)
                self.store.put_json(JOB, {"id": job_id, "kind": kind, "beat": self.clock()})
            self._job = {"kind": kind, "id": job_id}
            self.cancel.clear()
            self._step = None
        return job_id

    def _beat_loop(self, job_id: str, done: threading.Event) -> None:
        while not done.wait(self.cfg.beat_s):
            try:
                with self.store.lock:
                    rec = self.job_record()
                    if rec and rec.get("id") == job_id:
                        self.store.put_json(JOB, {**rec, "beat": self.clock()})
                if self.store.get_json(STOP_REQ) == job_id:
                    self.cancel.set()
                self.flush()
            except Exception as e:  # noqa: BLE001 - the next beat tries again
                self.log_sink(f"[control] heartbeat failed: {type(e).__name__}")

    def _run_job(self, kind: str, job_id: str, fn) -> None:
        done = threading.Event()
        beat = threading.Thread(target=self._beat_loop, args=(job_id, done), name=f"beat-{kind}", daemon=True)
        beat.start()
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - reported, never raised out of the job
            self.log(f"{kind} failed: {type(e).__name__}: {e}")
        finally:
            done.set()
            with self.store.lock:
                rec = self.job_record()
                if rec and rec.get("id") == job_id:
                    self.store.put_json(JOB, None)
            with self._lock:
                self._job = None
            self.emit("job", {"kind": kind, "done": True})
            self.flush()

    def _spawn(self, kind: str, job_id: str, fn) -> None:
        self._thread = threading.Thread(target=self._run_job, args=(kind, job_id, fn), name=f"job-{kind}", daemon=True)
        self._thread.start()

    def join(self, timeout: float = 10.0) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    def _check(self, job_id: str) -> None:
        """Raise Cancelled when Stop was pressed (here, or in another container through `stop_req`)."""
        if self.cancel.is_set() or self.store.get_json(STOP_REQ) == job_id:
            self.cancel.set()
            raise Cancelled()

    # ---------------------------------------------------------------- a move to another account (move.py)
    def moved_to(self, own_origin: str | None, setup: dict | None = None, mv: dict | None = None) -> str | None:
        """The origin of the app this one moved to: the lv-control a Setup deployed on another account (Setup's `control_url`), when it
        is not this app itself AND it belongs to the Modal workspace this app is connected to now (Modal addresses start with
        "<workspace>--"): reconnecting this app's own account, or a third one, ends the move. Only the recorded address counts, never
        one from a request (`setup`: a state already read)."""
        target = move.origin_of((setup if setup is not None else self.setup_state()).get("control_url"))
        own = move.origin_of(own_origin) or move.origin_of(self.control_url)
        if not target or target == own:
            return None
        try:
            ws = ((self.store.account_public() or {}).get("workspace") or "").lower()
        except Exception:  # noqa: BLE001 - an unreadable account: no move
            return None
        host = target.split("://", 1)[1].lower()
        # "<workspace>--..." in the default environment, "<workspace>-<environment>--..." in a named one
        if not ws or not re.match(rf"{re.escape(ws)}(-[a-z0-9-]+)?--", host):
            return None
        mv = self.store.get_json(MOVE) if mv is None else mv
        if (mv or {}).get("home_from") == target:      # that app moved back here: this one is home again
            return None
        return target

    def forward_device(self, own_origin: str | None, who: str) -> dict:
        """A signed-in device opened this (old) app after a move: -> {"state": "ready", "open": <new app>/ui/#pair=CODE} (the device lands
        there signed in), {"state": "updating"} while the new app is brought to a version that can take devices over (it cleans the
        one-time code out of the address the Android app saves), or {"state": "home"} when the new app moved back here (no loop).
        The settings go over once (carry_settings, best-effort); this app's session there always ends."""
        url = self.moved_to(own_origin)
        if url is None:
            raise JobError(409, "this app has not moved to another account")
        remote = self.remote_app(url)
        own = move.origin_of(own_origin) or move.origin_of(self.control_url)
        if own and remote.moved_to() == own:      # moved back: the other app forwards here; this one is home again, for every device
            self.store.put_json(MOVE, {**(self.store.get_json(MOVE) or {}), "home_from": url})
            self.audit(who, "move", f"{url} moved back here: this app is home again")
            return {"state": "home"}
        feats = remote.features()
        if feats is None:
            raise JobError(502, "The new app did not answer. Try again in a minute.")
        if move.FEATURE not in feats:
            rec = self.store.get_json(MOVE) or {}
            if self.clock() - float(rec.get("update_at") or 0) > UPDATE_EVERY_S:
                try:
                    self.start_update_moved(url, who)
                    self.store.put_json(MOVE, {**rec, "update_at": self.clock()})
                except JobError as e:
                    if e.status != 409:
                        raise
            return {"state": "updating", "to": url}
        try:
            remote.login(self.live_key)
            try:
                rec = self.store.get_json(MOVE) or {}
                if rec.get("url") != url or "carried" not in rec:
                    carried = move.carry_settings(remote, self.store, self.budget(), self.idle_minutes())
                    self.store.put_json(MOVE, {**rec, "url": url, "carried": carried, "at": self.clock()})
                    self.audit(who, "move", f"settings carried to {url}: {', '.join(carried) or 'none needed'}")
                code = move.pair_code(remote)
            finally:
                remote.logout()
        except move.MoveError as e:
            raise JobError(502, f"The new app could not take this device: {e}.") from e
        self.audit(who, "move", f"device sent to {url}")
        return {"state": "ready", "to": url, "open": f"{url}/ui/#pair={code}"}

    def start_update_moved(self, url: str, who: str) -> None:
        """Redeploy the app this one moved to (lv-control on the connected account) from the dataset's code: a one-time job when that
        app predates the device move (its /healthz answers without the "forward" feature); at most once per UPDATE_EVERY_S."""
        env = self.account_env()
        hf = self.store.get_secret(ST.HF)
        job_id = self._begin("update")
        self.audit(who, "move", f"updating the new app at {url}")

        def body() -> None:
            self.log(f"move: updating the new app at {url} so it can take this app's devices over")
            if hf:
                self.runner.use_dataset_code(hf, self.log)
            got = self.runner.deploy_control(env, self.log)
            self.log(f"move: the new app is updated ({got or url})")
        self._spawn("update", job_id, body)

    # ---------------------------------------------------------------- Setup
    def start_setup(self, who: str) -> None:
        env = self.account_env()
        hf = self.store.get_secret(ST.HF)
        if not hf:
            raise JobError(409, "no Hugging Face token: add it first")
        self.guard_spend(0)
        job_id = self._begin("setup")
        self.audit(who, "setup", "started")
        self.set_setup(state="running", last_run=self.clock(), error=None)
        if self.setup_spawner is None:
            self._spawn("setup", job_id, lambda: self._setup_body(env, hf, who, job_id))
            return
        with self._lock:
            self._job = None      # the job runs in its own container; its record in the Store says so to everybody
        try:
            self.setup_spawner({"job_id": job_id, "who": who})
        except Exception as e:
            self.log(f"setup: the setup job could not be launched: {type(e).__name__}")
            self.store.put_json(JOB, None)
            self.set_setup(state="failed", error="The setup job could not be launched.")
            self.audit(who, "setup", "ended: not launched")
            raise JobError(503, "the setup job could not be launched; nothing was started") from e

    def run_setup_job(self, job_id: str, who: str) -> str:
        """T327 (F10-C4a): the body of the Modal function `setup_job` (its own container). -> the outcome."""
        rec = self.job_record()
        if not rec or rec.get("id") != job_id:
            self.log_sink("[control] setup job: not the job of the Store (a stale launch); nothing done")
            return "stale"
        env = self.account_env()
        hf = self.store.get_secret(ST.HF)
        if not hf:
            self.store.put_json(JOB, None)
            self.set_setup(state="failed", error="no Hugging Face token: add it first")
            return "failed"
        with self._lock:
            self._job = {"kind": "setup", "id": job_id}
            self.cancel.clear()
        out: list[str] = []
        self._run_job("setup", job_id, lambda: out.append(self._setup_body(env, hf, who, job_id)))
        return out[0] if out else "failed"

    def _setup_body(self, env: dict, hf: str, who: str, job_id: str) -> str:
        where = f" in environment {env[recovery.ENV_VAR]}" if env.get(recovery.ENV_VAR) else ""
        result, error = "done", None
        try:
            self.log(f"setup 1/{SETUP_STEPS}: secrets{where}: lv-hf and lv-live-key (overwritten), lv-confirm-token, lv-face-key, "
                     "lv-control-key and lv-memory-key (only when missing)", step="secrets")
            self.runner.create_secrets(env, {"lv-hf": {"HF_TOKEN": hf}, "lv-live-key": {"LV_LIVE_KEY": self.live_key}}, self.log)
            # Fresh values are made here but used only where the Secret is absent: a new face key would make every stored gallery
            # unreadable, a new control key the control store. Only names are logged.
            created = self.runner.create_missing_secrets(env, missing_secrets(), self.log)
            self.log(f"setup 1/{SETUP_STEPS}: created " + (", ".join(created) if created else "nothing (all exist)"))
            self.log(f"setup 2/{SETUP_STEPS}: volumes and dicts", step="volumes")
            self.runner.create_volumes(env, self.log)
            self.runner.create_dicts(env, self.log)
            # The weights first: the images of scripts/modal_hf_export.py (restore) and scripts/modal_live.py copy them from the code dir.
            self.log(f"setup 3/{SETUP_STEPS}: fetch the live weights into the code dir, then restore from the private Hugging Face "
                     "dataset (public models by id)", step="restore")
            self.runner.use_dataset_code(hf, self.log)      # the code from the cloud: the private dataset's archive
            self.runner.fetch_weights(hf, self.log)
            self.runner.restore({**env, "HF_TOKEN": hf}, self.log)      # restore reads the dataset with the HF token
            self.log(f"setup 4/{SETUP_STEPS}: build the images and deploy lv-live (no warm)", step="deploy")
            self.runner.deploy({**env, **self._live_deploy_env()}, self.log)
            self.log(f"setup 5/{SETUP_STEPS}: unit tests on Modal (CPU container)", step="tests")
            tests = self.runner.run_unit_tests(env, self.log)
            skipped = int(tests.get("skipped", 0))
            self.set_setup(tests={"passed": tests["passed"], "failed": tests["failed"], "skipped": skipped,
                                  "failing": tests.get("failing", [])})
            self.log(f"tests: {tests['passed']} passed, {tests['failed']} failed, {skipped} skipped"
                     + (f"; failing: {', '.join(tests.get('failing', [])[:10])}" if tests["failed"] else ""))
            # no test ran (collection errors) or any listed failure is a failed Setup, never "done"
            result = "done" if tests["passed"] > 0 and tests["failed"] == 0 and not tests.get("failing") else "failed"
            if result == "failed":
                error = "Unit tests failed"
        except Exception as e:  # noqa: BLE001
            self.log(f"setup error: {type(e).__name__}: {e}")
            result, error = "failed", self.scrubbed(f"{type(e).__name__}: {e}")[:200]
        finally:
            try:
                self.log(f"setup 6/{SETUP_STEPS}: stop every container it started", step="cleanup")
                self.runner.stop(env, self.log)
            except Exception as e:  # noqa: BLE001
                self.log(f"stop after setup: {type(e).__name__}: {e}")
                result, error = "failed", error or self.scrubbed(f"{type(e).__name__}: {e}")[:200]
        if result == "done":
            # T302: last, after the stop: on the control's own account and environment this replaces the running lv-control, and
            # only the result below is left to write.
            try:
                self.log(f"setup 7/{SETUP_STEPS}: deploy lv-control (the control app and its reaper){where}", step="control")
                new_url = self.runner.deploy_control(env, self.log)
                if new_url:      # the account's own lv-control: the app offers it (and "Use it on this phone" in the Android app)
                    self.set_setup(control_url=new_url)
                    self.store.put_json(MOVE, {})      # a fresh move: its settings go over again, no "moved back" mark left
                    self.log(f"setup: lv-control of this account: {new_url}")
            except Exception as e:  # noqa: BLE001
                self.log(f"setup error: {type(e).__name__}: {e}")
                result, error = "failed", self.scrubbed(f"{type(e).__name__}: {e}")[:200]
        self.set_setup(state=result, error=error)
        self.audit(who, "setup", result)
        return result

    # ---------------------------------------------------------------- Start / Stop
    def start_live(self, minutes: int | None, who: str) -> None:
        minutes = self.cfg.default_minutes if minutes is None else minutes
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= self.cfg.max_minutes:
            raise JobError(400, f"minutes must be an integer in 1..{self.cfg.max_minutes}")
        env = self.account_env()
        self.guard_spend(minutes)
        job_id = self._begin("start")
        try:
            self.audit(who, "start", f"{minutes} min")
            acc = self.store.account()
            self.store.put_secret(ST.LIVE_ACCOUNT, acc)      # C-60: Stop and the reaper use this pair
            self.set_live(state="starting", ready_at=None, url=None, until=None, warm=None, error=None, started_at=self.clock(),
                          warm_at=None, workspace=acc.get("workspace"), stop_reason=None, woke=False)
            self.store.put_json(DEADMAN, None)      # a new session counts its own failed probes (no stale "alerted" or count)
        except Exception:
            # a Store write that failed before the job ran: the job is let go, else every later Start and Setup answered 409 and
            # Stop took the "start" path and did nothing, until the container was recycled
            with self._lock:
                self._job = None
            try:
                self.store.put_json(JOB, None)
            except Exception as e:  # noqa: BLE001 - the Store is down: the record's beat goes stale and the reaper clears it
                self.log_sink(f"[control] job record not cleared: {type(e).__name__}")
            raise
        if self.spawner is None:
            self._spawn("start", job_id, lambda: self._start_body(env, minutes, who, job_id))
            return
        with self._lock:
            self._job = None      # the job runs in its own container; its record in the Store says so to everybody
        try:
            self.spawner({"job_id": job_id, "minutes": minutes, "who": who})
        except Exception as e:
            self.log(f"start: the start job could not be launched: {type(e).__name__}")
            self.store.put_json(JOB, None)
            self.set_live(state="stopped", error="The start job could not be launched. Nothing is running.")
            self.audit(who, "start", "ended: not launched")
            raise JobError(503, "the start job could not be launched; nothing was started") from e

    def run_start_job(self, job_id: str, minutes: int, who: str) -> str:
        """The body of the Modal function `start_job` (its own container). -> the outcome."""
        rec = self.job_record()
        if not rec or rec.get("id") != job_id:
            self.log_sink("[control] start job: not the job of the Store (a stale launch); nothing done")
            return "stale"
        with self._lock:
            self._job = {"kind": "start", "id": job_id}
            self.cancel.clear()
        env = self.live_env()
        out: list[str] = []
        self._run_job("start", job_id, lambda: out.append(self._start_body(env, minutes, who, job_id)))
        return out[0] if out else "failed"

    def _progress(self, env: dict, last: dict | None) -> dict | None:
        """lv-live's start-up step (C-58) into `live.warm`; raises StartFailed on a failed step."""
        try:
            p = self.runner.start_progress(env)
        except Exception as e:  # noqa: BLE001 - progress is only shown; the ready check decides
            now = time.monotonic()
            if now - getattr(self, "_progress_logged", -1e9) >= PROGRESS_LOG_S:      # T325 (F28-5a): the type only, rate-limited
                self._progress_logged = now
                self.log_sink(f"[control] start progress not read: {self.scrubbed(type(e).__name__)[:80]}")
            return last
        if not p:
            return last
        try:
            index, of = int(p.get("index") or 0), int(p.get("of") or 0)
        except (TypeError, ValueError):
            index, of = 0, 0
        step = self.scrubbed(str(p.get("step") or ""))[:80]
        if p.get("failed"):
            err = self.scrubbed(str(p.get("error") or "no reason given"))[:200]
            where = f" at step {index} of {of} ({step})" if of else (f" at {step}" if step else "")
            raise StartFailed(f"loading models failed{where}: {err}")
        warm = {"done": index, "total": of, "label": step}
        if warm != last and of > 0:
            self.set_live(warm=warm)
            self.log(f"start: step {index} of {of}: {step}", step="warm")
        return warm

    def _start_body(self, env: dict, minutes: int, who: str, job_id: str) -> str:
        outcome, error, idle, low_budget = "stopped", None, None, False
        t_start = self.live_state().get("started_at") or self.clock()
        try:
            self._check(job_id)
            if not self.runner.is_deployed(env):
                self.log("start: lv-live is not deployed; deploying (no Setup needed for this)", step="deploy")
                hf = self.store.get_secret(ST.HF)
                if hf:
                    self.runner.use_dataset_code(hf, self.log)      # the code from the cloud: the private dataset's archive
                    self.runner.fetch_weights(hf, self.log)
                self.runner.create_missing_secrets(env, memory_secret(), self.log)      # T305: accounts set up before T305
                self._check(job_id)
                try:
                    self.runner.deploy({**env, **self._live_deploy_env()}, self.log, cancel=self.cancel)
                except Exception:
                    self._check(job_id)      # a deploy killed by Stop is a stop, not a failure
                    raise
            self._check(job_id)
            url = self.runner.live_url(env)
            self._check(job_id)
            self.log("start: min_containers=1", step="containers")
            self.runner.warm(env, self.log)
            self._check(job_id)
            until = self.clock() + minutes * 60
            self.set_live(state="warming", url=url, until=until, warm_at=self.clock())
            self.log(f"start: warming for {minutes} min; waiting for the ready check", step="warm")
            t0, warm = self.clock(), None
            while True:
                self._check(job_id)
                if self.probe(url, self.live_key):
                    break
                warm = self._progress(env, warm)
                if self.wait(self.cfg.ready_poll_s):
                    raise Cancelled()
                if self.clock() - t0 > self.cfg.ready_timeout_s:
                    raise TimeoutError(f"not ready in time ({self.cfg.ready_timeout_s / 60:.0f} minutes)")
            self._check(job_id)
            now = self.clock()
            self.set_live(state="ready", ready_at=now, last_ready_s=round(now - t_start, 1))
            self.emit("ready", {"url": url, "until": until})
            self.log("ready", step="ready")
            self.push_ready()
            last_spend_check = last_idle_check = last_dead_check = self.clock()
            while True:
                self._check(job_id)
                now = self.clock()
                if now - last_spend_check >= self.cfg.spend_check_s:
                    last_spend_check = now
                    try:
                        sp = self.spend(fresh=True)
                    except Exception as e:  # noqa: BLE001 - a failed billing read does not kill a running session
                        self.log(f"start: spend check failed ({type(e).__name__})")
                    else:
                        if sp["left"] < self.cfg.min_left_usd:
                            reason = f"budget low (${sp['left']:.2f} left < ${self.cfg.min_left_usd:.2f} minimum)"
                            self.log(f"start: stopping early: {reason}")
                            outcome = f"budget exhausted (${sp['left']:.2f} left)"
                            error = f"Stopped early: {reason}."
                            low_budget = True
                            break
                if now - last_idle_check >= IDLE_POLL_S:      # item 7: idle sleep (off unless set in Settings)
                    last_idle_check = now
                    idle = self._idle_check(url, self.live_state().get("ready_at") or now, now)
                    if idle:
                        self.log(f"start: stopping: idle sleep (no person or motion for {idle} min)")
                        outcome = IDLE_REASON
                        break
                if now - last_dead_check >= DEADMAN_POLL_S:      # H1: the reaper returns early while this job runs
                    last_dead_check = now
                    self.dead_man(self.live_state(), "start job")
                until = self.live_state().get("until") or until      # C-62: extend() moves it
                left = until - now
                if left <= 0:
                    outcome = "auto-stop"
                    break
                if self.wait(min(self.cfg.ready_poll_s, left)):
                    raise Cancelled()
        except Cancelled:
            outcome = "stop requested"
        except StartFailed as e:
            outcome, error = "failed: start-up step", str(e)
            self.log(f"start error: {e}")
        except TimeoutError as e:
            outcome, error = "failed: TimeoutError", f"The live system did not answer in time: {e}."
            self.log(f"start error: {e}")
        except Exception as e:  # noqa: BLE001
            outcome = f"failed: {type(e).__name__}"
            error = self.scrubbed(f"{type(e).__name__}: {e}")[:200]
            self.log(f"start error: {type(e).__name__}: {e}")
        finally:
            self._stop_now(env, error=error, reason=IDLE_REASON if idle else BUDGET_REASON if low_budget else None)
        self.audit(who, "start", f"ended: {outcome}")
        if idle:
            self._idle_notice(idle)
        return outcome

    def _stop_now(self, env: dict, error: str | None = None, reason: str | None = None) -> None:
        # T325 (F10-C1, F28-2c): the pages are told when lv-live is "ready", or "stopping" with the url and `was_ready` that stop_live
        # recorded (a Stop of another container wrote "stopping" first). Deciding and writing "stopping" is one generation, and the
        # flags are dropped in it, so exactly one _stop_now tells the pages.
        url: list[str] = []

        def mark(cur: dict | None) -> dict:
            cur = cur or LIVE_DEFAULT
            url.clear()
            if cur.get("state") == "ready" and cur.get("url"):
                url.append(cur["url"])
            elif cur.get("state") == "stopping" and cur.get("was_ready") and cur.get("notify_url"):
                url.append(cur["notify_url"])
            return {**{k: v for k, v in cur.items() if k not in NOTIFY_KEYS}, "state": "stopping"}
        d = self.store.update_json("live", mark, None)
        self.emit("state", {"live": d})
        if url:      # T237: the open pages first (a container is up: this wakes nothing)
            try:
                told = self.notify(url[0], self.live_key)
            except Exception:  # noqa: BLE001 - the stop goes on
                told = False
            self.log("stop: the open pages were told to stop reconnecting" if told else "stop: the pages could not be told (they stop after failed tries)")
        try:
            self.runner.stop(env, self.log)
        except Exception as e:
            self.log(f"stop failed: {type(e).__name__}: {e}")
            self.set_live(state="stopping", error=error)      # not stopped: the next reap / Stop tries again
            raise
        self.set_live(state="stopped", ready_at=None, until=None, warm=None, error=error, stop_reason=reason, woke=False)      # "idle", "budget" or None
        self.store.delete_secret(ST.LIVE_ACCOUNT)
        self.store.put_json(STOP_REQ, None)
        try:      # the dead-man count is of one session: an outage alerted now is not "answers again" in the next one
            self.store.put_json(DEADMAN, None)
        except Exception as e:  # noqa: BLE001 - the session is stopped already
            self.log_sink(f"[control] dead-man reset: {type(e).__name__}")

    def stop_live(self, who: str) -> str:
        kind, job_id = self._running()
        self.audit(who, "stop", f"requested (job: {kind or 'none'})")
        if kind == "start":
            self.store.put_json(STOP_REQ, job_id)      # the job (here or in its own container) stops lv-live itself
            # C-59: "stopping" at once, not after the deploy, and BEFORE the job is woken (below): a job woken first could end its
            # deploy and be seen in "starting" by the pages before this write (audit, 2 Dec 2026). T304: only if the job has not
            # already written "stopped" (a job in its own container reads the stop request by itself and may finish first). T325 (F10-C2): the store lock holds in this container only, so the write is a
            # compare-and-set on the live state's generation, read before the state; a lost generation re-reads. Nothing is written
            # once the job consumed the stop request or left the running states. (F10-C1) The url and `was_ready` go with it, so the
            # job's _stop_now tells the pages of a ready lv-live.
            d = None
            for _ in range(ST.GEN_TRIES):
                _, gen = self.store.get_json_gen("live")
                cur = self.live_state()
                if cur.get("state", "stopped") not in RUNNING_STATES or self.store.get_json(STOP_REQ) != job_id:
                    break
                ready = cur.get("state") == "ready" and bool(cur.get("url"))
                new = {**cur, "state": "stopping", "was_ready": ready, "notify_url": cur.get("url") if ready else None}
                if self.store.put_json_if("live", new, gen):
                    d = new
                    break
            with self._lock:      # now wake the job here (its deploy child is killed, the job writes "stopped")
                if self._job and self._job["id"] == job_id:
                    self.cancel.set()
            if d is not None:
                self.emit("state", {"live": d})
            return "stopping"
        if kind == "stop":      # a second Stop (the dashboard's and the app's) while the first one runs: the same answer, not an error
            return "stopping"
        if kind:
            raise JobError(409, f"a {kind} job is running")
        env = self.live_env()
        job_id = self._begin("stop")
        self._spawn("stop", job_id, lambda: self._stop_now(env))
        return "stopping"

    def extend(self, minutes: int | None, who: str) -> dict:
        """C-62, T328: `until` later by `minutes` (at most `max_minutes` from now and from `started_at`, inside START_JOB_TIMEOUT_S - buffer)."""
        minutes = self.cfg.extend_minutes if minutes is None else minutes
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= self.cfg.max_minutes:
            raise JobError(400, f"minutes must be an integer in 1..{self.cfg.max_minutes}")
        live = self.live_state()
        if live.get("state") not in ("warming", "ready") or not live.get("until"):
            raise JobError(409, "The live system is not running.")
        now = self.clock()
        new = max(float(live["until"]), now) + minutes * 60
        max_s = self.cfg.max_minutes * 60
        started_at = live.get("started_at")
        if started_at is not None and new - float(started_at) > max_s + 1:
            raise JobError(400, f"rejected: the live system can run at most {self.cfg.max_minutes} minutes total from start")
        if new - now > max_s + 1:
            raise JobError(400, f"rejected: the live system can run at most {self.cfg.max_minutes} minutes from now")
        self.guard_spend(minutes)
        d = self.set_live(until=new)
        self.audit(who, "extend", f"+{minutes} min")
        return d

    def revoke_live(self) -> bool:
        """C-65: end lv-live's camera and dashboard sessions; only a ready app is called (a request would start a stopped one)."""
        live = self.live_state()
        if live.get("state") != "ready" or not live.get("url"):
            return False
        try:
            return bool(self.revoke(live["url"], self.live_key))
        except Exception:  # noqa: BLE001 - the control sessions are gone either way
            return False

    # ---------------------------------------------------------------- the net and the reaper
    def _net_ready(self) -> bool:
        """A "warming" state whose job is gone (its container ended) becomes "ready" when the ready check answers."""
        live = self.live_state()
        url, until = live.get("url"), live.get("until")
        if live.get("state") != "warming" or not url or not until or self.clock() >= until:
            return False
        if self._running()[0]:
            return False
        if not self.probe(url, self.live_key):
            return False
        now = self.clock()
        started = live.get("started_at")
        self.set_live(state="ready", ready_at=now, **({"last_ready_s": round(now - started, 1)} if started else {}))
        self.emit("ready", {"url": url, "until": until})
        self.log("ready (found by the status check; the start job had ended)", step="ready")
        self.push_ready()
        return True

    def push_ready(self) -> None:
        """T251 (C-54): the ready notice by Web Push to every subscribed browser (the app may be closed). Errors: their type only."""
        if self.pusher is None or not getattr(self.pusher, "enabled", False):
            return
        try:
            self.pusher.notify_ready()
        except Exception as e:  # noqa: BLE001 - the ready state stands without the notice
            self.log_sink(f"[control] push failed: {type(e).__name__}")

    def _net_soon(self) -> None:
        with self._lock:
            if (self._net_thread is not None and self._net_thread.is_alive()) or time.monotonic() - self._net_at < self.cfg.ready_poll_s:
                return
            self._net_at = time.monotonic()

            def run() -> None:
                try:
                    self._net_ready()
                except Exception as e:  # noqa: BLE001
                    self.log_sink(f"[control] ready net failed: {type(e).__name__}")
            self._net_thread = threading.Thread(target=run, name="ready-net", daemon=True)
            self._net_thread.start()

    def dead_man(self, live: dict, who: str = "scheduler") -> str | None:
        """Item 5: a session that should run (state "ready") whose lv-live /healthz fails on `DEADMAN_FAILS` consecutive reaper runs is
        "down": one `service_health` event (audit log and event list) and one alert per outage; the count resets once it answers.
        -> "down" / "up" when that was recorded now, else None. Never raises (the reaper's stop logic goes on)."""
        try:
            url = live.get("url")
            if not url:
                return None
            ok = bool(self.health_probe(url))
            with self.store.lock:
                d = self.store.get_json(DEADMAN, {}) or {}
                fails, alerted = int(d.get("fails", 0)), bool(d.get("alerted"))
                if ok:
                    if fails or alerted:
                        self.store.put_json(DEADMAN, {"fails": 0, "alerted": False, "since": None})
                    change = "up" if alerted else None
                else:
                    fails += 1
                    change = "down" if fails >= DEADMAN_FAILS and not alerted else None
                    self.store.put_json(DEADMAN, {"fails": fails, "alerted": alerted or change == "down",
                                                  "since": d.get("since") or round(self.clock(), 1)})
            if change is None:
                return None
            ev = {"type": "service_health", "state": change, "fails": fails, "t": round(self.clock(), 1)}
            self.audit(who, "service_health", f"{change}: lv-live /healthz " + (f"failed {fails} times in a row" if change == "down" else "answers again"))
            self.emit("service_health", ev)
            text = ("SecondLook: the live service is not answering (checked twice, 5 min apart). Monitoring may be off."
                    if change == "down" else "SecondLook: the live service answers again.")
            send = self.alert
            if send is None:
                from secondlook.control.alerting import send_service_alert as send
            send(text)
            return change
        except Exception as e:  # noqa: BLE001 - the dead-man check must never stop the reaper
            self.log_sink(f"[control] dead-man check: {type(e).__name__}")
            return None

    def reap(self, who: str = "scheduler") -> bool:
        """Stop `lv-live` when its warm period ended, a stop did not finish, or its Start job died; never while a job (of any container)
        has a fresh heartbeat (C-55)."""
        repaired = self._repair_dead_setup() is not None
        if repaired:
            self.audit(who, "reap", "setup interrupted")
        live = self.live_state()
        state = live.get("state", "stopped")
        if state == "stopped" or self._running()[0]:
            return repaired
        now, until, error = self.clock(), live.get("until"), live.get("error")
        if state == "warming":
            if self._net_ready():
                return False
            if until and now < until and now - float(live.get("warm_at") or 0) <= self.cfg.ready_timeout_s:
                return False      # its job died while it warms: the net above, or this reap once the time is up
            error = "The live system did not answer in time."
        elif state == "ready":
            if until and now < until:
                self.dead_man(live, who)
                return False
        elif state == "starting":
            error = "The start was interrupted (the control service restarted). Nothing is running."
        env = self.live_env()
        self.audit(who, "reap", f"state {state}")
        job_id = self._begin("stop")
        self._spawn("stop", job_id, lambda: self._stop_now(env, error=error))
        return True
