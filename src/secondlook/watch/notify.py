"""Product upgrade item 4: alerts that reach a person when no dashboard is open, with escalation and signed acknowledgement links.

Channels (each "configured" when its required env vars are set; the values come from the optional Modal Secret `lv-notify` and are never
logged, returned or written to disk): ntfy, Telegram, Slack, Discord, a generic JSON webhook, SMTP email (STARTTLS) and Twilio SMS.

- Routing (non-secret) lives in `<history root>/notify_settings.json` (`SettingsStore`, atomic write): level 1 (immediate) and level 2
  (escalation) channels, `escalate_after_s`, `include_image` (off by default: messages carry no picture), `quiet_rules`, `notify_health`.
- Escalation rows live in `<history root>/notify.sqlite` (`NotifyDB`): one row per pushed alert (aid, label, level, due_wall, state). A thread
  checks every `TICK_S`; a pending row past due goes to the level 2 channels once, and is marked escalated after its send was tried.
  Pending rows survive a restart; one older than ACK_TTL_S expires. Rows are deleted after KEEP_ROWS_S, by the retention pass and by
  the forget routes; only a pending row keeps the message fields. Acknowledgement cancels. Quiet-hour held counts are kept there too.
- A test send has a pool of its own and runs at most once per TEST_MIN_GAP_S; each channel sends on its own small pool.
- An alert the false-alarm memory tagged (`suppress.action` == "tag") on a rule that is not life-safety is pushed once at low
  priority as "Unsure - looks like a past false alarm", never escalated (`is_unsure`); a life-safety rule's alert is unchanged.
- Alert levels (UI redesign section 4): only an alert whose `level` is "urgent" (or has no level) escalates; a "notice" alert goes to the
  level 1 channels once. Quiet hours (`quiet`: [[start_min, end_min]] local time, `quiet_tz_offset_min`) hold Notice alerts, routine and
  health messages (counted); one summary push goes out when the quiet hours end. Urgent alerts are never held.
- Ack links (`AckTokens`): "v1.<aid>.<expiry>.<nonce>.<mac>", HMAC-SHA256 with a key of its own (the live server derives it from the access
  key with a separate purpose string), 24 h by default, single use (the used nonces are kept in notify.sqlite).
- `Notifier.on_event` only enqueues; every network send runs on background threads with timeouts and bounded retries, one channel's failure
  never holds the others or the watch loop.
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import hmac
import json
import os
import pathlib
import queue
import re
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage

import httpx

from secondlook.watch import sensitivity as SENS

SETTINGS_FILE = "notify_settings.json"
DB_FILE = "notify.sqlite"
TICK_S = 2.0                    # the escalation check period
HEALTH_COOLDOWN_S = 600.0       # one health push per kind (event type and state) per 10 min
ACK_TTL_S = 24 * 3600.0
SEND_TIMEOUT_S = 10.0
SEND_TRIES = 3                  # attempts per channel and message (network errors, 429 and 5xx are retried)
RETRY_BASE_S = 1.0
ESCALATE_MAX_AGE_S = ACK_TTL_S  # a pending row older than this (e.g. found after a long restart) expires instead of escalating
KEEP_ROWS_S = 7 * 86400.0       # escalation rows older than this are deleted (the retention pass may delete them sooner)
TEST_MIN_GAP_S = 30.0           # one test send per 30 s
IMAGE_WAIT_S = 2.0              # include_image: how long an alert waits for its thumbnail to be written
IMAGE_POLL_S = 0.25
UNSURE_PRIORITY = 2             # ntfy scale: a tagged ("looks like a past false alarm") alert of a rule that is not life-safety
QUEUE_MAX = 500                 # events waiting for the push thread; beyond this new events are dropped (counted), the loop never waits
ACK_PATH = "/ack/"
NTFY_DEFAULT_URL = "https://ntfy.sh"

CHANNELS = ("ntfy", "telegram", "slack", "discord", "webhook", "email", "sms", "call")
REQUIRED: dict[str, tuple[str, ...]] = {
    "ntfy": ("LV_NTFY_TOPIC",),      # 5 Dec 2026: the access token is optional (a public ntfy.sh topic takes posts without one)
    "telegram": ("LV_TELEGRAM_TOKEN", "LV_TELEGRAM_CHAT"),
    "slack": ("LV_SLACK_WEBHOOK",),
    "discord": ("LV_DISCORD_WEBHOOK",),
    "webhook": ("LV_WEBHOOK_URL",),
    "email": ("LV_SMTP_HOST", "LV_SMTP_FROM", "LV_SMTP_TO"),      # LV_SMTP_PORT (587), LV_SMTP_USER, LV_SMTP_PASS optional
    "sms": ("LV_TWILIO_SID", "LV_TWILIO_TOKEN", "LV_TWILIO_FROM", "LV_TWILIO_TO"),
    "call": ("LV_TWILIO_SID", "LV_TWILIO_TOKEN", "LV_TWILIO_FROM", "LV_TWILIO_TO"),      # 4 Dec 2026: a phone call that reads the alert
}
# every setting the app may save for the channels (the Modal Secret lv-notify; control.jobs NOTIFY_CREDS); optional ones included
OPTIONAL = ("LV_NTFY_URL", "LV_NTFY_TOKEN", "LV_SMTP_PORT", "LV_SMTP_USER", "LV_SMTP_PASS", "LV_PUBLIC_URL")
ENV_KEYS = tuple(dict.fromkeys([k for ch in CHANNELS for k in REQUIRED[ch]] + list(OPTIONAL)))
DEFAULTS = {"level1": ["ntfy", "telegram", "slack", "discord", "webhook", "email"], "level2": ["sms", "call"], "escalate_after_s": 90,
             "include_image": False, "quiet_rules": [], "notify_health": True, "quiet": [], "quiet_tz_offset_min": 0}
ESCALATE_RANGE = (15, 3600)
MAX_QUIET = 50
MAX_QUIET_HOURS = 4             # quiet-hour windows ([start_min, end_min] local time; a window may cross midnight)
LEVELS = ("urgent", "notice")    # an alert's level (UI redesign section 4); an alert without one is handled as urgent
MAX_LABEL = 80
_AID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_HOST = re.compile(r"^[A-Za-z0-9.-]{1,253}(:\d{1,5})?$")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "testserver")


def _log(text: str) -> None:
    print(f"[lv-live] notify: {text}", flush=True)


def apply_env(values: Mapping[str, object], env=None) -> list[str]:
    """4 Dec 2026: the channel settings the app saved, into the running service's environment (the Notifier reads `os.environ` at
    every send): a value sets its key, an empty one or None removes it. Only ENV_KEYS; -> the keys changed (never a value)."""
    env = os.environ if env is None else env
    changed = []
    for k, v in (values or {}).items():
        if k not in ENV_KEYS:
            continue
        v = "" if v is None else str(v).strip()
        if v:
            env[k] = v[:2000]
        else:
            env.pop(k, None)
        changed.append(k)
    return changed


def configured(env: Mapping[str, str] | None = None) -> dict[str, bool]:
    """{channel: True when every required env var is set (non-empty)}. Booleans only, never a value."""
    env = os.environ if env is None else env
    return {ch: all((env.get(k) or "").strip() for k in REQUIRED[ch]) for ch in CHANNELS}


def public_base_from_env(env: Mapping[str, str] | None = None) -> str:
    """LV_PUBLIC_URL when it is an https origin (http only for a loopback host), else ""."""
    env = os.environ if env is None else env
    return clean_base((env.get("LV_PUBLIC_URL") or "").strip())


def clean_base(url: str) -> str:
    url = url.rstrip("/")
    m = re.match(r"^(https?)://([^/?#@\s]+)$", url)
    if not m:
        return ""
    host = m.group(2).rsplit(":", 1)[0] if not m.group(2).startswith("[") else m.group(2)
    if m.group(1) == "http" and host.strip("[]") not in LOOPBACK_HOSTS:
        return ""
    return url


def base_from_host(host: str | None) -> str:
    """The public base learned from the Host header of a request the server already authenticated ("" when it does not look like a
    host name). https, except for a loopback host (local runs)."""
    host = (host or "").strip().lower()
    if not _HOST.match(host):
        return ""
    name = host.rsplit(":", 1)[0]
    return f"{'http' if name in LOOPBACK_HOSTS else 'https'}://{host}"


# ------------------------------------------------------------------------------------------------ settings
class SettingsError(ValueError):
    pass


def validate_settings(raw: object, base: dict | None = None) -> dict:
    """A full settings dict from `raw` (a partial dict merged over `base`, default DEFAULTS). Unknown keys and bad values raise."""
    if not isinstance(raw, dict):
        raise SettingsError("settings must be a JSON object")
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise SettingsError(f"unknown setting: {min(unknown)}")
    out = {**json.loads(json.dumps(base if base is not None else DEFAULTS)), **raw}
    for lv in ("level1", "level2"):
        v = out[lv]
        if not isinstance(v, list) or not all(isinstance(c, str) and c in CHANNELS for c in v):
            raise SettingsError(f"{lv} must be a list of channel names ({', '.join(CHANNELS)})")
        out[lv] = list(dict.fromkeys(v))
    v = out["escalate_after_s"]
    if isinstance(v, bool) or not isinstance(v, int | float) or not ESCALATE_RANGE[0] <= v <= ESCALATE_RANGE[1]:
        raise SettingsError(f"escalate_after_s must be a number of seconds from {ESCALATE_RANGE[0]} to {ESCALATE_RANGE[1]}")
    out["escalate_after_s"] = int(v)
    for k in ("include_image", "notify_health"):
        if not isinstance(out[k], bool):
            raise SettingsError(f"{k} must be true or false")
    q = out["quiet_rules"]
    if not isinstance(q, list) or len(q) > MAX_QUIET or not all(isinstance(x, str) and 0 < len(x.strip()) <= MAX_LABEL for x in q):
        raise SettingsError(f"quiet_rules must be a list of at most {MAX_QUIET} rule labels")
    out["quiet_rules"] = list(dict.fromkeys(x.strip() for x in q))
    qh = out["quiet"]
    ok_min = lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 1440
    if (not isinstance(qh, list) or len(qh) > MAX_QUIET_HOURS
            or not all(isinstance(w, list | tuple) and len(w) == 2 and ok_min(w[0]) and ok_min(w[1]) and w[0] != w[1] for w in qh)):
        raise SettingsError(f"quiet must be a list of at most {MAX_QUIET_HOURS} [start_min, end_min] local times (0-1439)")
    out["quiet"] = [[int(w[0]), int(w[1])] for w in qh]
    tz = out["quiet_tz_offset_min"]
    if isinstance(tz, bool) or not isinstance(tz, int) or not -840 <= tz <= 840:
        raise SettingsError("quiet_tz_offset_min must be minutes from -840 to 840 (the page's getTimezoneOffset())")
    return out


def in_quiet(settings: dict, wall: float) -> bool:
    """Is the wall time `wall` (epoch s) inside one of the quiet-hour windows (local time: `quiet_tz_offset_min` as
    getTimezoneOffset(), minutes to add to local time to get UTC)? A window [start, end] with start > end crosses midnight."""
    m = int(((wall / 60.0) - settings.get("quiet_tz_offset_min", 0)) % 1440)
    for a, b in settings.get("quiet") or []:
        if (a <= m < b) if a < b else (m >= a or m < b):
            return True
    return False


class SettingsStore:
    """`notify_settings.json` under the history root: read once, written atomically (tmp + replace). A file that cannot be read gives the
    defaults (logged)."""

    def __init__(self, path: pathlib.Path, on_write: Callable[[], None] | None = None) -> None:
        self.path, self.on_write = pathlib.Path(path), on_write
        self._lock = threading.Lock()
        self._cur = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return validate_settings({})
        try:
            return validate_settings(json.loads(self.path.read_text()))
        except (OSError, ValueError) as e:
            _log(f"settings file not used ({type(e).__name__}); defaults apply")
            return validate_settings({})

    def get(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self._cur))

    def set(self, raw: object) -> dict:
        with self._lock:
            new = validate_settings(raw, self._cur)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, indent=1))
            tmp.replace(self.path)
            self._cur = new
        if self.on_write is not None:
            try:
                self.on_write()
            except Exception as e:  # noqa: BLE001 - the file is written; the Volume commit is retried on the next write
                _log(f"settings commit failed: {type(e).__name__}")
        return self.get()


# ------------------------------------------------------------------------------------------------ storage
class NotifyDB:
    """notify.sqlite: `escalations` (one row per pushed alert) and `used_nonces` (spent ack tokens). One connection per call, one lock."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS escalations (aid TEXT PRIMARY KEY, label TEXT, level INTEGER, due_wall REAL, "
                       "state TEXT, created REAL, info TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS used_nonces (nonce TEXT PRIMARY KEY, exp REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS held (k TEXT PRIMARY KEY, v TEXT)")      # quiet-hour counts (survive a restart)
            # a row taken for escalation whose send never finished (stopped, crashed): escalated at the next check instead
            db.execute("UPDATE escalations SET state='pending' WHERE state='sending'")

    @contextlib.contextmanager
    def _db(self):
        with self._lock:
            db = sqlite3.connect(self.path, timeout=5.0)
            try:
                with db:
                    yield db
            finally:
                db.close()

    def add(self, aid: str, label: str, due_wall: float, state: str, info: dict, now: float) -> None:
        """One pushed alert. Only a row that may still escalate ("pending") keeps the message's fields (`info`); any other keeps the
        alert id and state alone (an ack link still finds it). Rows older than KEEP_ROWS_S are deleted here."""
        keep = state == "pending"
        with self._db() as db:
            db.execute("DELETE FROM escalations WHERE created<?", (now - KEEP_ROWS_S,))
            db.execute("INSERT OR IGNORE INTO escalations VALUES (?, ?, 1, ?, ?, ?, ?)",
                       (aid, label if keep else "", due_wall, state, now, json.dumps(info if keep else {})))

    def get(self, aid: str) -> dict | None:
        with self._db() as db:
            r = db.execute("SELECT aid, label, level, due_wall, state, info FROM escalations WHERE aid=?", (aid,)).fetchone()
        return None if r is None else {"aid": r[0], "label": r[1], "level": r[2], "due_wall": r[3], "state": r[4], "info": json.loads(r[5])}

    def ack(self, aid: str) -> bool:
        """-> True when a row moved to "acked" (a pending or escalated one)."""
        with self._db() as db:
            return db.execute("UPDATE escalations SET state='acked', label='', info='{}' WHERE aid=? "
                              "AND state IN ('pending', 'sending', 'escalated', 'none', 'expired')", (aid,)).rowcount > 0

    def take_due(self, now: float, max_age_s: float = ESCALATE_MAX_AGE_S) -> list[dict]:
        """The pending rows past due, marked "sending" in the same transaction (`mark_escalated` once the send was tried; a row left
        "sending" by a stop goes back to pending at the next start). A row made more than `max_age_s` ago expires instead."""
        with self._db() as db:
            db.execute("UPDATE escalations SET state='expired', label='', info='{}' WHERE state='pending' AND created<?",
                       (now - max_age_s,))
            rows = db.execute("SELECT aid, label, info FROM escalations WHERE state='pending' AND due_wall<=?", (now,)).fetchall()
            for r in rows:
                db.execute("UPDATE escalations SET state='sending', level=2 WHERE aid=?", (r[0],))
        return [{"aid": r[0], "label": r[1], "info": json.loads(r[2])} for r in rows]

    def mark_escalated(self, aid: str) -> None:
        """The escalation of `aid` was sent (or tried on every channel): its message fields are dropped."""
        with self._db() as db:
            db.execute("UPDATE escalations SET state='escalated', label='', info='{}' WHERE aid=? AND state='sending'", (aid,))

    def forget(self, *, before: float | None = None, session: str | None = None, aids: list[str] | None = None,
               everything: bool = False) -> int:
        """Delete escalation rows: made before `before` (epoch s), of alert ids starting "<session>-", the ids in `aids`, or all.
        -> rows deleted."""
        with self._db() as db:
            if everything:
                return db.execute("DELETE FROM escalations").rowcount
            n = 0
            if before is not None:
                n += db.execute("DELETE FROM escalations WHERE created<?", (before,)).rowcount
            if session:
                n += db.execute("DELETE FROM escalations WHERE substr(aid, 1, ?)=?", (len(session) + 1, session + "-")).rowcount
            for aid in aids or []:
                n += db.execute("DELETE FROM escalations WHERE aid=?", (aid,)).rowcount
            return n

    def load_held(self) -> dict | None:
        with self._db() as db:
            r = db.execute("SELECT v FROM held WHERE k='held'").fetchone()
        try:
            got = json.loads(r[0]) if r else None
        except ValueError:
            return None
        if not isinstance(got, dict) or not isinstance(got.get("alerts"), dict):
            return None
        return {"alerts": {str(k): int(v) for k, v in got["alerts"].items()}, "routines": int(got.get("routines") or 0),
                "health": int(got.get("health") or 0)}

    def save_held(self, held: dict) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO held VALUES ('held', ?)", (json.dumps(held),))

    def pending(self) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM escalations WHERE state='pending'").fetchone()[0]

    def spend_nonce(self, nonce: str, exp: float, now: float) -> bool:
        """-> True the first time a nonce is spent. Expired nonces are dropped (their tokens fail on the expiry anyway)."""
        with self._db() as db:
            db.execute("DELETE FROM used_nonces WHERE exp<?", (now,))
            return db.execute("INSERT OR IGNORE INTO used_nonces VALUES (?, ?)", (nonce, exp)).rowcount > 0

    def nonce_used(self, nonce: str) -> bool:
        with self._db() as db:
            return db.execute("SELECT 1 FROM used_nonces WHERE nonce=?", (nonce,)).fetchone() is not None


class AckTokens:
    """Single-use, expiring ack tokens: "v1.<aid>.<expiry>.<nonce>.<mac>", mac = HMAC-SHA256(key, "v1.<aid>.<expiry>.<nonce>").
    `key` must be a key of its own (derived for this purpose), never the raw access key."""

    VERSION = "v1"

    def __init__(self, key: bytes, db: NotifyDB, ttl_s: float = ACK_TTL_S, clock=time.time) -> None:
        if not key:
            raise ValueError("an ack key is required")
        self.key, self.db, self.ttl_s, self.clock = key, db, ttl_s, clock

    def _mac(self, body: str) -> str:
        return base64.urlsafe_b64encode(hmac.new(self.key, body.encode(), hashlib.sha256).digest()).decode().rstrip("=")

    def make(self, aid: str) -> str:
        if not _AID.match(aid or ""):
            raise ValueError("bad alert id")
        body = f"{self.VERSION}.{aid}.{int(self.clock() + self.ttl_s)}.{secrets.token_urlsafe(12)}"
        return f"{body}.{self._mac(body)}"

    def check(self, token: str) -> tuple[str | None, str]:
        """-> (aid, "ok") or (None, reason) with reason "bad", "expired" or "used". Does not spend the token."""
        parts = (token or "").split(".")
        if len(token or "") > 300 or len(parts) != 5 or parts[0] != self.VERSION or not _AID.match(parts[1]):
            return None, "bad"
        if not hmac.compare_digest(self._mac(".".join(parts[:4])).encode(), parts[4].encode()):
            return None, "bad"
        try:
            exp = int(parts[2])
        except ValueError:
            return None, "bad"
        if exp <= self.clock():
            return None, "expired"
        if self.db.nonce_used(parts[3]):
            return None, "used"
        return parts[1], "ok"

    def consume(self, token: str) -> tuple[str | None, str]:
        aid, why = self.check(token)
        if aid is None:
            return None, why
        parts = token.split(".")
        if not self.db.spend_nonce(parts[3], float(parts[2]), self.clock()):
            return None, "used"
        return aid, "ok"


# ------------------------------------------------------------------------------------------------ messages and channels
@dataclasses.dataclass
class Message:
    kind: str                       # "alert" | "escalation" | "health" | "test"
    title: str
    body: str
    priority: int = 3               # ntfy scale 1..5
    aid: str | None = None
    ack_url: str | None = None
    click: str | None = None
    image: bytes | None = None
    fields: dict = dataclasses.field(default_factory=dict)


class SendError(Exception):
    """A channel's failure, described without any secret (a status code or an exception type)."""


_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _ascii(s: str, n: int = 250) -> str:
    """Header-safe text (ntfy Title, email Subject): newlines become " / ", every other control character a space, ASCII only."""
    s = re.sub(r"\r\n|\r|\n", " / ", s)
    return _CTRL.sub(" ", s).encode("ascii", "replace").decode()[:n]


def _check(r: httpx.Response) -> None:
    if r.status_code >= 300:
        raise SendError(f"HTTP {r.status_code}")


def send_ntfy(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    url = f"{(env.get('LV_NTFY_URL') or NTFY_DEFAULT_URL).rstrip('/')}/{env['LV_NTFY_TOPIC'].strip()}"
    h = {"Title": _ascii(msg.title), "Priority": str(msg.priority),
         "Tags": {"alert": "rotating_light", "escalation": "rotating_light,sos", "health": "warning"}.get(msg.kind, "bell")}
    token = (env.get("LV_NTFY_TOKEN") or "").strip()
    if token:
        h["Authorization"] = f"Bearer {token}"
    if msg.click:
        h["Click"] = msg.click
    if msg.ack_url:
        h["Actions"] = f"http, Acknowledge, {msg.ack_url}, method=POST, clear=true"
    if msg.image:
        h["Filename"], h["Message"] = "alert.jpg", _ascii(msg.body, 1000)
        _check(client.put(url, content=msg.image, headers=h))
    else:
        _check(client.post(url, content=msg.body.encode("utf-8"), headers=h))


def send_telegram(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    api = f"https://api.telegram.org/bot{env['LV_TELEGRAM_TOKEN'].strip()}"
    text = f"{msg.title}\n{msg.body}"
    chat = env["LV_TELEGRAM_CHAT"].strip()
    if msg.image:
        _check(client.post(f"{api}/sendPhoto", data={"chat_id": chat, "caption": text[:1000]}, files={"photo": ("alert.jpg", msg.image, "image/jpeg")}))
    else:
        _check(client.post(f"{api}/sendMessage", json={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True}))


def send_slack(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    _check(client.post(env["LV_SLACK_WEBHOOK"].strip(), json={"text": f"*{msg.title}*\n{msg.body}", "unfurl_links": False, "unfurl_media": False}))


def send_discord(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    payload = {"content": f"**{msg.title}**\n{msg.body}"[:2000], "allowed_mentions": {"parse": []}, "flags": 4}      # 4: no link embeds
    if msg.image:
        _check(client.post(env["LV_DISCORD_WEBHOOK"].strip(), data={"payload_json": json.dumps(payload)},
                           files={"files[0]": ("alert.jpg", msg.image, "image/jpeg")}))
    else:
        _check(client.post(env["LV_DISCORD_WEBHOOK"].strip(), json=payload))


def send_webhook(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    payload = {"source": "secondlook", "kind": msg.kind, "title": msg.title, "text": msg.body, "aid": msg.aid, "ack_url": msg.ack_url,
               **msg.fields}
    if msg.image:
        payload["image_jpeg_b64"] = base64.b64encode(msg.image).decode()
    _check(client.post(env["LV_WEBHOOK_URL"].strip(), json=payload))


def _recipients(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def send_email(msg: Message, env: Mapping[str, str], client: httpx.Client | None = None) -> None:
    m = EmailMessage()
    m["Subject"], m["From"], m["To"] = _ascii(msg.title), env["LV_SMTP_FROM"].strip(), ", ".join(_recipients(env["LV_SMTP_TO"]))
    m.set_content(msg.body)
    if msg.image:
        m.add_attachment(msg.image, maintype="image", subtype="jpeg", filename="alert.jpg")
    port = int((env.get("LV_SMTP_PORT") or "587").strip())
    host, ctx = env["LV_SMTP_HOST"].strip(), ssl.create_default_context()
    try:
        if port == 465:
            s = smtplib.SMTP_SSL(host, port, timeout=SEND_TIMEOUT_S, context=ctx)
        else:
            s = smtplib.SMTP(host, port, timeout=SEND_TIMEOUT_S)
        with s:
            if port != 465:
                s.starttls(context=ctx)
            if (env.get("LV_SMTP_USER") or "").strip():
                s.login(env["LV_SMTP_USER"].strip(), env.get("LV_SMTP_PASS") or "")
            s.send_message(m)
    except smtplib.SMTPResponseException as e:
        raise SendError(f"SMTP {e.smtp_code}") from None
    except (smtplib.SMTPException, OSError) as e:
        raise SendError(type(e).__name__) from None


def send_sms(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    sid = env["LV_TWILIO_SID"].strip()
    text = f"{msg.title}. {msg.body}"[:600]
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    for to in _recipients(env["LV_TWILIO_TO"]):
        _check(client.post(url, data={"To": to, "From": env["LV_TWILIO_FROM"].strip(), "Body": text}, auth=(sid, env["LV_TWILIO_TOKEN"].strip())))


def call_twiml(msg: Message) -> str:
    """The words of the call, said twice: the alert's title and text (XML-escaped, at most 400 characters)."""
    from xml.sax.saxutils import escape
    spoken = ". ".join(ln for ln in msg.body.splitlines() if ln.strip() and "://" not in ln and not ln.startswith("Acknowledge"))
    said = escape(_ascii(f"SecondLook alert. {msg.title}. {spoken}", 400))
    return (f'<Response><Say voice="alice">{said}</Say><Pause length="1"/><Say voice="alice">Again. {said}</Say>'
            f'<Say voice="alice">Open the SecondLook app to see it.</Say></Response>')


def send_call(msg: Message, env: Mapping[str, str], client: httpx.Client) -> None:
    """4 Dec 2026: a Twilio voice call to every LV_TWILIO_TO number that reads the alert (the same Twilio account as SMS)."""
    sid = env["LV_TWILIO_SID"].strip()
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Calls.json"
    for to in _recipients(env["LV_TWILIO_TO"]):
        _check(client.post(url, data={"To": to, "From": env["LV_TWILIO_FROM"].strip(), "Twiml": call_twiml(msg)},
                           auth=(sid, env["LV_TWILIO_TOKEN"].strip())))


SENDERS: dict[str, Callable[[Message, Mapping[str, str], httpx.Client], None]] = {
    "ntfy": send_ntfy, "telegram": send_telegram, "slack": send_slack, "discord": send_discord, "webhook": send_webhook,
    "email": send_email, "sms": send_sms, "call": send_call}
IMAGE_CHANNELS = ("ntfy", "telegram", "discord", "webhook", "email")


def _retryable(e: Exception) -> bool:
    if isinstance(e, SendError):
        m = re.match(r"HTTP (\d+)", str(e))
        return bool(m) and (int(m.group(1)) == 429 or int(m.group(1)) >= 500)
    return isinstance(e, httpx.TransportError)


def send_with_retry(channel: str, msg: Message, env: Mapping[str, str], client: httpx.Client, tries: int = SEND_TRIES,
                    sleep: Callable[[float], None] = time.sleep) -> str | None:
    """-> None on success, else a short error text with no secret in it (a status code or an exception type, never a URL)."""
    err = "not sent"
    for i in range(tries):
        try:
            SENDERS[channel](msg, env, client)
            return None
        except SendError as e:
            err = str(e)
            if not _retryable(e):
                return err
        except httpx.HTTPError as e:
            err = type(e).__name__
            if not _retryable(e):
                return err
        except Exception as e:  # noqa: BLE001 - a channel's bug must not stop the others; the type only (a message may hold a URL)
            return type(e).__name__
        if i + 1 < tries:
            sleep(RETRY_BASE_S * (2 ** i))
    return err


# ------------------------------------------------------------------------------------------------ the notifier
def _relative(wall_iso: str | None, now: datetime) -> str:
    try:
        t = datetime.fromisoformat(wall_iso or "")
        if t.tzinfo is None:
            t = t.replace(tzinfo=UTC)
    except ValueError:
        return "just now"
    s = max(0.0, (now - t).total_seconds())
    if s < 45:
        return "just now"
    if s < 5400:
        return f"{round(s / 60)} min ago"
    return f"{s / 3600:.1f} h ago"


def clock_text(wall_iso: str | datetime | None, tz_offset_min: int | None) -> str:
    """5 Dec 2026: "9:02 AM" in the dashboard's local time (`tz_offset_min`: the page's getTimezoneOffset(), UTC minus local), else
    "03:32 UTC" when the time zone is not known."""
    try:
        t = wall_iso if isinstance(wall_iso, datetime) else datetime.fromisoformat(wall_iso or "")
        if t.tzinfo is None:
            t = t.replace(tzinfo=UTC)
    except ValueError:
        return "just now"
    if isinstance(tz_offset_min, int) and not isinstance(tz_offset_min, bool) and -840 <= tz_offset_min <= 840:
        loc = t.astimezone(UTC) - timedelta(minutes=tz_offset_min)
        return f"{loc.hour % 12 or 12}:{loc.minute:02d} {'AM' if loc.hour < 12 else 'PM'}"
    return f"{t.astimezone(UTC):%H:%M} UTC"


def sure_text(p: float) -> str:
    """How sure the check was, in words: "very sure (97%)"."""
    word = "very sure" if p >= 0.9 else "fairly sure" if p >= 0.7 else "not sure"
    return f"{word} ({round(100 * p)}%)"


HEALTH_WORDS = {      # 5 Dec 2026: camera states (health.py) in plain words: what is wrong, then what to do
    "no_frames": "stopped sending video. Check that the camera device is on, the camera page is open and the Wi-Fi works.",
    "dark": "sees only darkness. Turn on a light or check the lens.",
    "covered": "looks covered. Check that nothing is blocking the lens.",
    "frozen": "shows a frozen picture. Reload the camera page on that device.",
}


def _confidence(ev: dict) -> float | None:
    conf = ev.get("confirm") if isinstance(ev.get("confirm"), dict) else {}
    for v in (conf.get("p"), conf.get("p_x"), ev.get("p"), ev.get("p_yes")):
        if isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1:
            return float(v)
    return None


def alert_level(ev: dict) -> str:
    """An alert event's level: its `level` when it is one of LEVELS, else "urgent" (an event from before levels escalates as before)."""
    lv = ev.get("level")
    return lv if lv in LEVELS else "urgent"


def is_unsure(ev: dict) -> bool:
    """Item 2 (UI spec "Unsure"): the false-alarm memory tagged the alert (`suppress.action` == "tag") and its rule is not
    life-safety (sensitivity.is_life_safety of the question or label). Such an alert is pushed once at low priority, never escalated;
    a life-safety rule's alert is pushed as usual whatever the tag."""
    sup = ev.get("suppress")
    if not isinstance(sup, dict) or sup.get("action") != "tag":
        return False
    words = " ".join(str(ev.get(k) or "") for k in ("question", "rule", "label"))
    return not SENS.is_life_safety(words)


def quiet_summary(held: dict) -> str:
    """The summary push of what quiet hours held: "3 alerts: drinks water (2), opens the door (1)", routine and camera counts."""
    al = held.get("alerts") or {}
    lines = []
    n = sum(al.values())
    if n:
        per = ", ".join(f"{k} ({v})" for k, v in sorted(al.items(), key=lambda kv: (-kv[1], kv[0]))[:6])
        lines.append(f"{n} {'alert' if n == 1 else 'alerts'}: {per}")
    if held.get("routines"):
        lines.append(f"{held['routines']} routine check(s) missed")
    if held.get("health"):
        lines.append(f"{held['health']} camera or service problem(s)")
    lines.append("Open the app to see them.")
    return "\n".join(lines)


class Notifier:
    """Event intake (`on_event`, cheap: a queue put), the pushes (a push thread and a small send pool per channel), the escalation thread and the
    test send. With no channel configured every push is a no-op (the queue is still drained; acks still cancel rows)."""

    def __init__(self, root: pathlib.Path, ack_key: bytes, env: Mapping[str, str] | None = None, client: httpx.Client | None = None,
                 clock=time.time, image_fn: Callable[[str], bytes | None] | None = None, public_base: str | None = None,
                 commit: Callable[[], None] | None = None, tick_s: float = TICK_S, sleep: Callable[[float], None] = time.sleep) -> None:
        root = pathlib.Path(root)
        self.env = os.environ if env is None else env
        self.clock, self.image_fn, self.commit, self.tick_s, self.sleep = clock, image_fn, commit, tick_s, sleep
        self.settings = SettingsStore(root / SETTINGS_FILE, on_write=commit)
        self.db = NotifyDB(root / DB_FILE)
        self.tokens = AckTokens(ack_key, self.db, clock=clock)
        self.env_base = public_base_from_env(self.env)
        self.learned_base = clean_base(public_base or "")
        self.client = client or httpx.Client(timeout=SEND_TIMEOUT_S, follow_redirects=False)
        self.q: queue.Queue = queue.Queue(maxsize=QUEUE_MAX)
        self.dropped = 0
        self.sent = 0
        self.failed = 0
        self._health_last: dict[str, float] = {}
        # quiet hours: Notice pushes held (counted) and summarised in one push when the quiet hours end; Urgent is never held
        self._held_lock = threading.Lock()
        self.held: dict = self.db.load_held() or {"alerts": {}, "routines": 0, "health": 0}
        # one small pool per channel (a slow or retrying channel holds only itself) and one for test sends (never ahead of alerts)
        self._pools = {ch: ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"lv-notify-{ch}") for ch in CHANNELS}
        self._test_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lv-notify-test")
        self._test_lock = threading.Lock()
        self._last_test: float | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---- configuration
    def configured(self) -> dict[str, bool]:
        return configured(self.env)

    @property
    def enabled(self) -> bool:
        return any(self.configured().values())

    @property
    def public_base(self) -> str:
        """LV_PUBLIC_URL when set (the operator's choice), else the host of an authenticated dashboard request (`learn_base`)."""
        return self.env_base or self.learned_base

    def learn_base(self, host: str | None) -> None:
        if not self.env_base:
            b = base_from_host(host)
            if b:
                self.learned_base = b

    def view(self) -> dict:
        """The settings, which channels are configured (booleans only), and whether ack links can be made."""
        return {"settings": self.settings.get(), "configured": self.configured(), "channels": list(CHANNELS),
                "public_base": bool(self.public_base), "pending": self.db.pending()}

    # ---- lifecycle
    def start(self) -> None:
        if self._threads:
            return
        self._stop.clear()
        for name, fn in (("lv-notify", self._work), ("lv-notify-esc", self._escalate_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with contextlib.suppress(queue.Full):
            self.q.put_nowait(None)
        for t in self._threads:
            t.join(timeout)
        self._threads = []
        for pool in (*self._pools.values(), self._test_pool):
            pool.shutdown(wait=False, cancel_futures=True)

    # ---- intake (any thread; never blocks)
    def on_event(self, ev: dict) -> None:
        kind = ev.get("type") if isinstance(ev, dict) else None
        if kind not in ("alert", "alert_ack", "camera_health", "service_health", "routine_missed"):
            return
        try:
            self.q.put_nowait(dict(ev))
        except queue.Full:
            self.dropped += 1

    # ---- push thread
    def _work(self) -> None:
        while not self._stop.is_set():
            ev = self.q.get()
            if ev is None:
                break
            try:
                self.handle(ev)
            except Exception as e:  # noqa: BLE001 - one event's failure must not stop the notifier
                _log(f"event not handled: {type(e).__name__}")

    def handle(self, ev: dict) -> None:
        """One event (the push thread's step; tests call it directly)."""
        kind = ev.get("type")
        if kind == "alert":
            self._alert(ev)
        elif kind == "alert_ack":
            aid = str(ev.get("id") or "")
            if _AID.match(aid) and self.db.ack(aid):
                _log("escalation cancelled (acknowledged)")
                self._commit()
        elif kind in ("camera_health", "service_health"):
            self._health(ev)
        elif kind == "routine_missed":
            self._routine(ev)

    def _tz(self, ev: dict) -> int | None:
        """The local time zone for a message: the event's (the dashboard's, set by the live server), else the last one seen, else the
        quiet-hours setting's when quiet hours are set; None: times are given in UTC."""
        tz = ev.get("tz_offset_min") if isinstance(ev, dict) else None
        if isinstance(tz, int) and not isinstance(tz, bool):
            self.tz_offset_min = tz
            return tz
        if getattr(self, "tz_offset_min", None) is not None:
            return self.tz_offset_min
        st = self.settings.get()
        return st.get("quiet_tz_offset_min") if st.get("quiet") else None

    def _routine(self, ev: dict) -> None:
        """Item 10: a routine check that was missed (the live server sends one per routine per day). Like a health message: level 1
        channels, no image; an opt-in person name stays on the server (only a P-label is named)."""
        conf = self.configured()
        l1 = [c for c in self.settings.get()["level1"] if conf[c]]
        if not l1:
            return
        what = str(ev.get("what") or "routine").strip()[:MAX_LABEL]
        person = str(ev.get("person") or "")
        pname = ev.get("person_name") if isinstance(ev.get("person_name"), str) and ev.get("person_name").strip() else None
        if re.fullmatch(r"P\d{1,4}", person) and pname:
            what = what.replace(f"({person})", f"({pname[:32]}, {person})")
        who = (f"{pname[:32]} ({person})" if pname else person) if re.fullmatch(r"P\d{1,4}", person) else ("" if not person else "a named person")
        if self._hold("routines", None):
            return
        need = int(ev.get("min_count") or 1)
        seen = int(ev.get("count") or 0)
        by = str(ev.get("by") or "").strip()
        now = self.clock()
        when = clock_text(datetime.fromtimestamp(now, UTC), self._tz(ev))
        lines = [f"Who: {who}"] if who else []
        if ev.get("deadline"):      # 5 Dec 2026: a "...within 5 s" rule whose time ran out (the loop's due rule)
            title = f"Did not happen in time: {what}"
            lines.append(f"Time limit: {by.removeprefix('within ').strip() or 'reached'}, ended {when}. It was not seen.")
        else:
            title = f"Routine missed: {what}"
            lines.append(f"Expected {f'at least {need} times ' if need > 1 else ''}by {by or 'today'}; seen {seen} {'time' if seen == 1 else 'times'} today.")
        if isinstance(ev.get("camera_name"), str):
            lines.append(f"Camera: {ev['camera_name'][:40]}")
        base = self.public_base
        self._dispatch(l1, Message("routine", title, "\n".join(lines), 4,
                                   click=f"{base}/dash" if base else None, fields={"event": "routine_missed"}))

    def _alert(self, ev: dict) -> None:
        aid = str(ev.get("id") or "")
        label = str(ev.get("rule") or ev.get("label") or "").strip()[:MAX_LABEL] or "rule"
        st = self.settings.get()
        if not _AID.match(aid) or label in st["quiet_rules"]:
            return
        conf = self.configured()
        unsure = is_unsure(ev)      # looks like a rated false alarm, on a rule that is not life-safety: low priority, no escalation
        urgent = alert_level(ev) == "urgent" and not unsure
        l1 = [c for c in st["level1"] if conf[c]]
        l2 = [c for c in st["level2"] if conf[c]] if urgent else []      # only an Urgent alert escalates
        if not l1 and not l2:
            return
        if not urgent and self._hold("alerts", label):      # a Notice (or Unsure) alert in quiet hours: summarised when they end
            return
        now = self.clock()
        info = {"label": label, "person": ev.get("person") if isinstance(ev.get("person"), str) else None,
                "question": ev.get("question") if isinstance(ev.get("question"), str) else None,
                "wall": ev.get("wall") if isinstance(ev.get("wall"), str) else datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
                "confidence": _confidence(ev), "level": "unsure" if unsure else "urgent" if urgent else "notice",
                "camera": ev.get("camera_name")[:40] if isinstance(ev.get("camera_name"), str) else None,
                "person_name": ev.get("person_name")[:32] if isinstance(ev.get("person_name"), str) and ev.get("person_name").strip() else None,
                "tz_offset_min": self._tz(ev)}
        # 5 Dec 2026: no acknowledgement is waited for. Every chosen channel (an Urgent alert's level 2 ones too) gets it at once;
        # nothing is left pending, so nothing escalates later (escalate_due still sends a pending row an older version left).
        self.db.add(aid, label, now, "escalated" if l2 else "none", info, now)
        self._commit()
        self._dispatch(list(dict.fromkeys([*l1, *l2])), self.alert_message(aid, info, escalation=False, include_image=st["include_image"]))

    def alert_message(self, aid: str, info: dict, escalation: bool, include_image: bool = False) -> Message:
        now = datetime.fromtimestamp(self.clock(), UTC)
        label = info.get("label") or "rule"
        person, pname = info.get("person"), info.get("person_name")
        if person and pname:      # 5 Dec 2026: a name given in Settings, People goes with the label: "(Ashok, P1)"
            label = label.replace(f"({person})", f"({pname}, {person})")
        unsure = info.get("level") == "unsure"
        # 5 Dec 2026: short, plain lines: what (the title), who, which camera, when (local time), how sure
        head = "Still going on" if escalation else "Maybe a false alarm" if unsure else "URGENT" if info.get("level") == "urgent" else "Alert"
        title = f"{head}: {label}"
        lines = []
        if info.get("person"):
            lines.append(f"Who: {pname + ' (' + person[:40] + ')' if pname else person[:40]}")
        if info.get("camera"):
            lines.append(f"Camera: {info['camera'][:40]}")
        rel = _relative(info.get("wall"), now)
        lines.append(f"When: {clock_text(info.get('wall'), info.get('tz_offset_min'))}{'' if rel == 'just now' else f' ({rel})'}")
        if info.get("confidence") is not None:
            lines.append(f"How sure: {sure_text(info['confidence'])}")
        if unsure:
            lines.append("It looks like an alert you marked as a false alarm before.")
        base = self.public_base
        ack_url = None      # 5 Dec 2026: alerts ask for no acknowledgement (the /ack route stays for links sent before)
        click = f"{base}/dash" if base else None
        image = self._image(aid) if include_image else None
        prio = UNSURE_PRIORITY if unsure else 3 if info.get("level") == "notice" else 5
        return Message("escalation" if escalation else "alert", title, "\n".join(lines), prio, aid, ack_url, click, image,
                       {"label": label, "person": info.get("person"), "person_name": pname, "wall": info.get("wall"), "confidence": info.get("confidence"),
                        "escalation": escalation})

    def _image(self, aid: str) -> bytes | None:
        """The alert's thumbnail. It is written by the history thread after the alert event, so it is waited for up to IMAGE_WAIT_S;
        none by then: the message goes out without a picture."""
        if self.image_fn is None:
            return None
        waited = 0.0
        while True:
            try:
                got = self.image_fn(aid)
            except Exception as e:  # noqa: BLE001 - no picture then; the text still goes out
                _log(f"picture not read: {type(e).__name__}")
                return None
            if got or waited >= IMAGE_WAIT_S:
                return got or None
            self.sleep(IMAGE_POLL_S)
            waited += IMAGE_POLL_S

    def forget(self, *, before: float | None = None, session: str | None = None, aids: list[str] | None = None,
               everything: bool = False) -> int:
        """Privacy: escalation rows deleted (retention, a forgotten session or person, forget all); held quiet-hour counts go with
        `everything`. -> rows deleted."""
        n = self.db.forget(before=before, session=session, aids=aids, everything=everything)
        if everything:
            with self._held_lock:
                self.held = {"alerts": {}, "routines": 0, "health": 0}
                self.db.save_held(self.held)
        if n or everything:
            self._commit()
        return n

    def _health(self, ev: dict) -> None:
        state = str(ev.get("state") or "")
        st = self.settings.get()
        if state == "ok" or not st["notify_health"]:
            return
        kind = f"{ev.get('type')}:{state}"
        now = self.clock()
        last = self._health_last.get(kind)
        if last is not None and now - last < HEALTH_COOLDOWN_S:
            return
        conf = self.configured()
        l1 = [c for c in st["level1"] if conf[c]]
        if not l1:
            return
        self._health_last[kind] = now
        if self._hold("health", None):
            return
        what = "Camera" if ev.get("type") == "camera_health" else "Service"
        detail = ev.get("detail") or ev.get("text") or ev.get("reason")
        cam = next((ev[k][:40] for k in ("camera_name", "camera") if isinstance(ev.get(k), str) and ev[k].strip()), None)
        when = clock_text(datetime.fromtimestamp(now, UTC), self._tz(ev))
        if what == "Camera" and state in HEALTH_WORDS:      # 5 Dec 2026: what is wrong and what to do, in words
            lines = [f"{cam or 'The camera'} {HEALTH_WORDS[state]}"]
        else:
            lines = [f"{what} problem{f' ({cam})' if cam else ''}: {str(state or 'not working').replace('_', ' ')}."]
            if isinstance(detail, str) and detail.strip():
                lines.append(detail.strip()[:200])
        lines.append(f"When: {when}")
        base = self.public_base
        self._dispatch(l1, Message("health", f"{what} problem{f': {cam}' if cam else ''}", "\n".join(lines), 4,
                                   click=f"{base}/dash" if base else None, fields={"state": state, "event": ev.get("type")}))

    def _dispatch(self, channels: list[str], msg: Message, done: Callable[[], None] | None = None) -> None:
        """Each channel's send on that channel's own pool. `done` runs once every channel was tried (not when stopping)."""
        left = {"n": len(channels)}
        lock = threading.Lock()

        def one(ch: str, m: Message) -> str | None:
            try:
                return self._send_one(ch, m)
            finally:
                with lock:
                    left["n"] -= 1
                    last = left["n"] == 0
                if last and done is not None:
                    try:
                        done()
                    except Exception as e:  # noqa: BLE001
                        _log(f"after-send step failed: {type(e).__name__}")
        for ch in channels:
            m = msg if (msg.image is None or ch in IMAGE_CHANNELS) else dataclasses.replace(msg, image=None)
            try:
                self._pools[ch].submit(one, ch, m)
            except RuntimeError:      # the pool is shut down (stopping)
                return

    def _send_one(self, ch: str, msg: Message) -> str | None:
        err = send_with_retry(ch, msg, self.env, self.client, sleep=self.sleep)
        if err is None:
            self.sent += 1
            _log(f"{msg.kind} sent via {ch}")
        else:
            self.failed += 1
            _log(f"{msg.kind} via {ch} failed: {err}")
        return err

    # ---- quiet hours (Notice and health / routine messages are held; Urgent never)
    def _hold(self, kind: str, label: str | None) -> bool:
        """-> True (and counted) when a Notice-level push of `kind` ("alerts", "routines", "health") falls in the quiet hours."""
        if not in_quiet(self.settings.get(), self.clock()):
            return False
        with self._held_lock:
            if kind == "alerts":
                self.held["alerts"][label or "rule"] = self.held["alerts"].get(label or "rule", 0) + 1
            else:
                self.held[kind] += 1
            self.db.save_held(self.held)      # a restart during quiet hours keeps the counts
        _log(f"{kind} push held for quiet hours")
        return True

    def flush_held(self) -> bool:
        """When the quiet hours are over and something was held: one summary push (counts per rule) to the level 1 channels.
        -> True when a summary was sent."""
        st = self.settings.get()
        if in_quiet(st, self.clock()):
            return False
        with self._held_lock:
            held, n = self.held, sum(self.held["alerts"].values()) + self.held["routines"] + self.held["health"]
            if not n:
                return False
            self.held = {"alerts": {}, "routines": 0, "health": 0}
            self.db.save_held(self.held)
        conf = self.configured()
        l1 = [c for c in st["level1"] if conf[c]]
        if not l1:
            return False
        self._dispatch(l1, Message("summary", "SecondLook: while quiet hours were on", quiet_summary(held), 3,
                                   click=f"{self.public_base}/dash" if self.public_base else None, fields={"event": "quiet_summary"}))
        return True

    # ---- escalation
    def _escalate_loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            try:
                self.escalate_due()
                self.flush_held()
            except Exception as e:  # noqa: BLE001 - the next tick tries again
                _log(f"escalation check failed: {type(e).__name__}")

    def escalate_due(self) -> int:
        """Send every pending row past due to the level 2 channels once; a row is marked escalated after its send was tried (a stop
        before that leaves it to the next start). Rows older than ESCALATE_MAX_AGE_S expire. -> how many escalated."""
        rows = self.db.take_due(self.clock())
        if not rows:
            return 0
        st = self.settings.get()
        conf = self.configured()
        l2 = [c for c in st["level2"] if conf[c]]
        for r in rows:
            def done(aid=r["aid"]) -> None:
                self.db.mark_escalated(aid)
                self._commit()
            if l2:
                self._dispatch(l2, self.alert_message(r["aid"], r["info"], escalation=True, include_image=st["include_image"]), done)
            else:
                done()
        _log(f"{len(rows)} alert(s) escalated")
        return len(rows)

    # ---- test send (the route calls it off the event loop)
    def test(self) -> dict[str, dict]:
        """A test message to every chosen channel, level 1 and level 2 (so a text or call kept for escalation is checked too),
        on a pool of its own (alert sends never wait behind it), at most one per TEST_MIN_GAP_S (a later press is answered
        "try again in N s" for each channel, nothing sent)."""
        st = self.settings.get()
        st = {**st, "level1": list(dict.fromkeys([*st["level1"], *st["level2"]]))}
        conf = self.configured()
        out: dict[str, dict] = {}
        now = self.clock()
        with self._test_lock:
            if self._last_test is not None and now - self._last_test < TEST_MIN_GAP_S:
                wait = int(TEST_MIN_GAP_S - (now - self._last_test)) + 1
                return {c: {"ok": False, "error": f"try again in {wait} s"} for c in st["level1"]}
            self._last_test = now
        msg = Message("test", "SecondLook test notification", "This is a test from the SecondLook dashboard. Alerts will arrive here.", 3,
                      click=f"{self.public_base}/dash" if self.public_base else None)
        chans = [c for c in st["level1"] if conf[c]]
        futs = {c: self._test_pool.submit(self._send_one, c, msg) for c in chans}
        for c, f in futs.items():
            try:
                err = f.result(timeout=SEND_TIMEOUT_S * SEND_TRIES + 10)
            except Exception as e:  # noqa: BLE001 - reported as that channel's error
                err = type(e).__name__
            out[c] = {"ok": err is None, "error": err}
        for c in st["level1"]:
            if not conf[c]:
                out[c] = {"ok": False, "error": "not configured"}
        return out

    def _commit(self) -> None:
        if self.commit is not None:
            try:
                self.commit()
            except Exception as e:  # noqa: BLE001 - the row is on disk; the Volume commit happens on the next write
                _log(f"commit failed: {type(e).__name__}")


ACK_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<meta name=referrer content=no-referrer><meta name=robots content=noindex><title>SecondLook: {title}</title>
<style>body{{font:18px system-ui;background:#0e1116;color:#e6e9ef;padding:24px;max-width:28em}}button{{font:inherit;padding:12px 20px;
border-radius:8px;border:0;background:#2563eb;color:#fff}}a{{color:#93c5fd}}</style>
<h1>{title}</h1>{body}"""
