"""T251: client and server logs that can be read from the laptop (`scripts/pull_logs.py`).

Every client (the control app, the APK, the camera page, the dashboard: `watch/static/lvlog.js`) uploads batches of small entries;
`lv-control` (`POST /api/c/clientlog`) and `lv-live` (`POST /api/clientlog`) check them here and append them to
`<root>/<YYYY-MM-DD>/<device>.<service>.jsonl` on the Volume (`lv-live-data`, mounted by both services). The live server also writes
its own events (device `lv-live`) and, on stop, its log tail (`<root>/<day>/lv-live.tail-<hhmmss>.log`).

Security first: nothing that is a secret, a face fingerprint, an image or audio is stored. The client redacts and this module redacts
again (`redact`): URL query and fragment stripped, fields whose name looks like a secret dropped, strings cut to `MAX_STR` characters,
instruction / question text kept only as its length and a short hash (audit C-31). The device id is a random id the client makes.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import shutil
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from secondlook.control.store import SECRET_PATTERNS

MAX_STR = 300                 # characters of any string value
MAX_ENTRIES = 300             # entries per upload
MAX_BODY_BYTES = 128_000      # bytes of one upload
MAX_DEPTH = 3                 # nesting of a value
MAX_KEYS = 30                 # fields of one entry (or nested object)
KEEP_DAYS = 14                # day folders older than this are removed
DAY_CAP_BYTES = 20 * 2**20    # bytes stored per day, all devices and services together
DEVICE_DAY_CAP_BYTES = 4 * 2**20      # bytes stored per device and day
RATE_N, RATE_WINDOW_S = 12, 60.0      # uploads per device, and per client key, per window (the client sends every 30 s, at once on an error)
RETENTION_EVERY_S = 3600.0
DEVICE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{7,39}$")
TAB_RE = re.compile(r"^[a-z0-9]{4,32}$")
PAGES = ("app", "apk", "cam", "dash", "pair", "live", "other")
SECRET_NAME = re.compile(r"key|token|cookie|auth|session|pass|code|csrf|secret|credential|signature|vapid|endpoint|fingerprint|embedding",
                         re.IGNORECASE)
BINARY_NAME = re.compile(r"image|jpeg|jpg|png|frame_data|audio|pcm|wav|blob", re.IGNORECASE)
TEXT_NAME = re.compile(r"^(text|note|instruction|question|transcript|say|heard|utterance|query|answer|prompt)$", re.IGNORECASE)
URL_RE = re.compile(r"\b(?:https?|wss?)://[^\s\"'<>]+", re.IGNORECASE)
# T324 (F10 C7): the key may be quoted (`{"token": "v"}`). A quoted value that closes before a separator, a brace or the end loses
# what is between its quotes, so the JSON around it stays readable; any other value loses every non-space character, as before T324
# (`\S+`), so `token=abc,def` or `password=ab"cd` keeps nothing of the secret.
KV_SECRET = re.compile(r"""(["']?)\b(key|token|cookie|auth\w*|session\w*|pass\w*|code|csrf|secret|sid)(["']?\s*[=:]\s*)"""
                       r"""(?:(["'])(?:\\.|(?!\4)[^\\])*\4(?=[\s,;)}\]]|$)|\S+)""", re.IGNORECASE)
# T324: `Authorization: Bearer <token>` (KV_SECRET alone only eats the scheme word). Only the credential goes: a whole RFC 6750
# b64token (`[A-Za-z0-9._~+/-]+=*`) of 8 or more characters, so a closing quote stays and a short word after "basic" stays; after "basic"
# an all-lowercase word is prose ("basic functionality"), not base64 of `user:password`, and stays too (`auth_redact`).
AUTH_SCHEME = re.compile(r"(?i)\b(bearer|basic)(\s+)([A-Za-z0-9._~+/-]{8,}=*)(?![A-Za-z0-9._~+/=-])")
# T324: after an `Authorization` or `Proxy-Authorization` header name (any case; `:` or `=`; a quoted JSON / dict key too) everything
# after the scheme is a credential, whatever its length or case: it goes up to whitespace, a quote, `,`, `;` or the end, and a closing
# quote stays so the JSON stays readable. Applied before `AUTH_SCHEME`, which keeps its rule outside a header.
AUTH_HEADER = re.compile(r"""(?i)(\b(?:proxy-)?authorization["']?\s*[:=]\s*["']?(?:bearer|basic)\s+)[^\s"',;]+""")
DATA_URL = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)
LONG_B64 = re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}")
KINDS_ERROR = ("err", "rej", "crash", "anr", "load")


def short_hash(text: str) -> str:
    """8 hex of sha256: the same instruction gives the same hash, so two reports can be matched without the words."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:8]


def hashed_text(text: str) -> str:
    """An instruction or a spoken question as it may be logged: its length and a short hash (C-31), never the words."""
    return f"len={len(text)} #{short_hash(text)}"


def strip_url(text: str) -> str:
    """Every URL in `text` without its query, fragment and user part."""
    def one(m: re.Match) -> str:
        u = m.group(0)
        u = u.split("#", 1)[0].split("?", 1)[0]
        scheme, _, rest = u.partition("://")
        host, slash, path = rest.partition("/")
        host = host.rsplit("@", 1)[-1]
        return f"{scheme}://{host}{slash}{path}"
    return URL_RE.sub(one, text)


def auth_redact(m: re.Match) -> str:
    """An `AUTH_SCHEME` match with the credential replaced, unless it is a lowercase word after "basic" (prose)."""
    scheme, space, cred = m.group(1), m.group(2), m.group(3)
    if scheme.lower() == "basic" and cred.isalpha() and cred.islower():
        return m.group(0)
    return f"{scheme}{space}[x]"


def kv_redact(m: re.Match) -> str:
    """A `KV_SECRET` match with its value replaced: key, quotes and separator kept; a quoted value keeps its quotes."""
    q = m.group(4)
    return f"{m.group(1)}{m.group(2)}{m.group(3)}" + (f"{q}[x]{q}" if q else "[x]")


def clean_str(text: str) -> str:
    """A free string: URLs stripped, `key=value` secrets (quoted keys too), Bearer/Basic credentials, Modal / HF token shapes
    (`store.SECRET_PATTERNS`, as `store.scrub`), data URLs and long base64 runs (tokens, images) replaced, cut to MAX_STR."""
    text = DATA_URL.sub("[data]", text)
    text = strip_url(text)
    text = AUTH_HEADER.sub(r"\1[x]", text)
    text = AUTH_SCHEME.sub(auth_redact, text)
    text = KV_SECRET.sub(kv_redact, text)
    for pat in SECRET_PATTERNS:
        text = pat.sub("[x]", text)
    text = LONG_B64.sub("[x]", text)
    return text[:MAX_STR]


def looks_like_instruction(text: str) -> bool:
    """A note in "Report a problem" that is an instruction or a question is hashed like one (the same cue words as the pages)."""
    t = text.strip().lower()
    return bool(re.match(r"^(watch|tell me|alert|notify|let me know|warn|when|if|stop watching|remember|who|what|where|did|is|was|has|"
                         r"how|why|p\d+\b)", t)) or "?" in t


def redact(value, depth: int = 0, name: str = ""):
    """A JSON value as it may be stored. Secret-like field names are dropped by the caller (`redact_obj`); here strings are cleaned."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return value if math.isfinite(value) and abs(value) < 1e15 else None
    if isinstance(value, str):
        if TEXT_NAME.match(name or "") and not value.startswith("len="):
            return hashed_text(value)
        return clean_str(value)
    if depth >= MAX_DEPTH:
        return None
    if isinstance(value, dict):
        return redact_obj(value, depth + 1)
    if isinstance(value, list | tuple):
        return [redact(v, depth + 1, name) for v in list(value)[:MAX_KEYS]]
    return clean_str(str(value))


def redact_obj(obj: dict, depth: int = 0) -> dict:
    out = {}
    for k, v in list(obj.items())[:MAX_KEYS]:
        k = str(k)[:40]
        if SECRET_NAME.search(k) or BINARY_NAME.search(k):
            continue
        out[k] = redact(v, depth, k)
    return out


def redact_entry(e) -> dict | None:
    """One client entry -> what is stored, or None (not an object, no kind)."""
    if not isinstance(e, dict):
        return None
    k = e.get("k")
    if not isinstance(k, str) or not re.match(r"^[a-z_]{1,16}$", k):
        return None
    out = redact_obj(e)
    if k == "report" and isinstance(e.get("note"), str):      # the note of "Report a problem": kept unless it is an instruction
        note = e["note"]
        out["note"] = hashed_text(note) if looks_like_instruction(note) else clean_str(note)
    return out


def day_of(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d")


class Refused(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


class LogStore:
    """The day folders under `root`. `service` ("control" or "live") is part of every file name, so the two containers never write the
    same file (Volume writes are last-writer-wins per file). `commit` / `reload` are the Volume's (None for a plain folder)."""

    def __init__(self, root, service: str, clock=time.time, commit=None, reload=None, log=print) -> None:
        if service not in ("control", "live"):
            raise ValueError("service must be control or live")
        self.root, self.service, self.clock = Path(root), service, clock
        self.commit, self.reload, self.log = commit, reload, log
        self.lock = threading.Lock()
        self.rate: dict[str, collections.deque] = {}
        self.day_bytes: dict[str, int] = {}
        self.last_retention = 0.0

    # ------------------------------------------------------------ checks
    def check_rate(self, device: str, client: str | None = None) -> None:
        """RATE_N uploads per RATE_WINDOW_S per device id and, when given, per `client` (T324, F29 C4a): the signed-in session on
        lv-control, the client IP on lv-live. The device id is the client's own choice, so a client that rotates it still meets the
        `client` count. Both counts live in the one rate map (client keys are prefixed `c:`, which no device id can start with)."""
        now = self.clock()
        keys = [device] if client is None else [device, "c:" + client]
        with self.lock:
            qs = [self.rate.setdefault(k, collections.deque()) for k in keys]
            for q in qs:
                while q and now - q[0] > RATE_WINDOW_S:
                    q.popleft()
            if any(len(q) >= RATE_N for q in qs):
                raise Refused(429, "too many uploads; try later")
            for q in qs:
                q.append(now)
            if len(self.rate) > 2000:      # devices and clients seen: a bound on memory
                for d in [d for d, v in self.rate.items() if not v or now - v[-1] > RATE_WINDOW_S]:
                    self.rate.pop(d, None)

    @staticmethod
    def parse(raw: bytes) -> dict:
        """The upload body -> {device, page, tab, ver, entries} (checked) or Refused."""
        if len(raw) > MAX_BODY_BYTES:
            raise Refused(413, "upload too large")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused(400, "not JSON") from None
        if not isinstance(body, dict):
            raise Refused(400, "not an object")
        device = body.get("device")
        if not isinstance(device, str) or not DEVICE_RE.match(device) or device.startswith("lv-"):
            raise Refused(400, "bad device id")
        entries = body.get("entries")
        if not isinstance(entries, list):
            raise Refused(400, "entries must be a list")
        if len(entries) > MAX_ENTRIES:
            raise Refused(413, f"at most {MAX_ENTRIES} entries")
        page = body.get("page") if body.get("page") in PAGES else "other"
        tab = body.get("tab") if isinstance(body.get("tab"), str) and TAB_RE.match(body["tab"]) else "-"
        ver = clean_str(str(body.get("ver") or ""))[:40]
        return {"device": device, "page": page, "tab": tab, "ver": ver, "entries": entries}

    # ------------------------------------------------------------ writing
    def _day_size(self, day: str) -> int:
        if day not in self.day_bytes:
            d = self.root / day
            self.day_bytes[day] = sum(f.stat().st_size for f in d.iterdir() if f.is_file()) if d.is_dir() else 0
        return self.day_bytes[day]

    def append(self, device: str, lines: list[dict], name: str | None = None) -> int:
        """Append redacted lines to today's file of `device`; -> lines written. Past the day caps the rest is dropped (and said once)."""
        now = self.clock()
        day = day_of(now)
        path = self.root / day / (name or f"{device}.{self.service}.jsonl")
        text = "".join(json.dumps(ln, separators=(",", ":"), ensure_ascii=False) + "\n" for ln in lines)
        data = text.encode("utf-8")
        with self.lock:
            used = self._day_size(day)
            mine = path.stat().st_size if path.is_file() else 0
            if used + len(data) > DAY_CAP_BYTES or mine + len(data) > DEVICE_DAY_CAP_BYTES:
                raise Refused(507, "the log store is full for today")
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "ab") as f:
                f.write(data)
            self.day_bytes[day] = used + len(data)
        self.maybe_retention()
        return len(lines)

    def accept(self, raw: bytes, client: str | None = None) -> dict:
        """One client upload: checked, redacted, stored. -> {"stored": n, "dropped": m}. `client`: the second rate key (`check_rate`)."""
        body = self.parse(raw)
        self.check_rate(body["device"], client)
        recv = round(self.clock(), 3)
        lines, dropped = [], 0
        for e in body["entries"]:
            r = redact_entry(e)
            if r is None:
                dropped += 1
                continue
            lines.append({"recv": recv, "page": body["page"], "tab": body["tab"], "ver": body["ver"], **r})
        if lines:
            self.append(body["device"], lines)
        return {"stored": len(lines), "dropped": dropped}

    def server_events(self, lines: list[dict]) -> int:
        """The live server's own structured events (device `lv-live`), redacted like a client's."""
        recv = round(self.clock(), 3)
        out = [{"recv": recv, "page": "live", **r} for r in (redact_entry(e) for e in lines) if r is not None]
        return self.append("lv-live", out) if out else 0

    def write_tail(self, lines: list[str]) -> Path:
        """On stop: the container's last log lines (each cleaned like a string value) in a file of their own."""
        now = self.clock()
        day = day_of(now)
        stamp = datetime.fromtimestamp(now, UTC).strftime("%H%M%S")
        path = self.root / day / f"lv-live.tail-{stamp}.log"
        data = "".join(clean_str(ln.rstrip("\n")) + "\n" for ln in lines).encode("utf-8")
        with self.lock:
            used = self._day_size(day)
            if used + len(data) > DAY_CAP_BYTES:
                data = data[-max(0, DAY_CAP_BYTES - used):]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.day_bytes[day] = used + len(data)
        self.do_commit()
        return path

    def do_commit(self) -> None:
        if self.commit is not None:
            try:
                self.commit()
            except Exception as e:  # noqa: BLE001 - the Volume also commits by itself on exit
                self.log(f"[clientlog] commit failed: {type(e).__name__}")

    # ------------------------------------------------------------ retention
    def maybe_retention(self) -> None:
        now = self.clock()
        if now - self.last_retention >= RETENTION_EVERY_S:
            self.last_retention = now
            self.retention()

    def retention(self) -> list[str]:
        """Day folders older than KEEP_DAYS are removed. -> the removed day names."""
        if not self.root.is_dir():
            return []
        oldest = (datetime.fromtimestamp(self.clock(), UTC) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
        gone = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name) and d.name < oldest:
                shutil.rmtree(d, ignore_errors=True)
                self.day_bytes.pop(d.name, None)
                gone.append(d.name)
        return gone

    # ------------------------------------------------------------ reading (the admin route)
    def index(self, since: float = 0.0) -> list[dict]:
        """The stored files of the days from `since` on: [{day, file, bytes, mtime}]."""
        if self.reload is not None:
            try:
                self.reload()
            except Exception as e:  # noqa: BLE001 - serve what this container sees
                self.log(f"[clientlog] reload failed: {type(e).__name__}")
        if not self.root.is_dir():
            return []
        first = day_of(since) if since > 0 else ""
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or not re.match(r"^\d{4}-\d{2}-\d{2}$", d.name) or d.name < first:
                continue
            for f in sorted(d.iterdir()):
                if f.is_file():
                    st = f.stat()
                    out.append({"day": d.name, "file": f.name, "bytes": st.st_size, "mtime": round(st.st_mtime, 3)})
        return out

    def read(self, day: str, file: str) -> bytes:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", day) or not re.match(r"^[a-z0-9][a-z0-9.-]{0,80}\.(jsonl|log)$", file) or ".." in file:
            raise Refused(400, "bad day or file")
        path = self.root / day / file
        if not path.is_file():
            raise Refused(404, "no such file")
        return path.read_bytes()


TAIL_LINES = 2000             # the container's last output lines kept for `write_tail`
FLUSH_EVERY_S = 30.0          # the live server's own events go to the store this often
MAX_PENDING = 2000


class TailTee:
    """A stream that writes through to `inner` and keeps the last TAIL_LINES lines (the container's own output, which is lost when the
    container ends). `install()` puts it in front of sys.stdout and sys.stderr; only the deployed server installs it."""

    def __init__(self, inner, lines: collections.deque) -> None:
        self.inner, self.lines, self.part = inner, lines, ""

    def write(self, s) -> int:
        n = self.inner.write(s)
        try:
            text = self.part + str(s)
            *done, self.part = text.split("\n")
            self.lines.extend(done)
            if len(self.part) > 4000:
                self.lines.append(self.part)
                self.part = ""
        except Exception:  # noqa: BLE001, S110 - the log copy must never break a print
            pass
        return n

    def flush(self) -> None:
        self.inner.flush()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class ServerLog:
    """The live server's own structured events (camera on/off, sockets, sign-in outcomes, alert kinds, stop) and, at stop, its log tail,
    written to the same store as the clients' (device `lv-live`). `event` is cheap (a deque append); a thread flushes every FLUSH_EVERY_S."""

    def __init__(self, store: LogStore | None, clock=time.time, every_s: float = FLUSH_EVERY_S) -> None:
        self.store, self.clock, self.every_s = store, clock, every_s
        self.pending: collections.deque = collections.deque(maxlen=MAX_PENDING)
        self.tail: collections.deque = collections.deque(maxlen=TAIL_LINES)
        self.tees: list[tuple[str, object]] = []
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.tail_written = False

    def event(self, kind: str, **fields) -> None:
        self.pending.append({"k": kind, "t": int(self.clock() * 1000), **fields})

    def install_tail(self) -> ServerLog:
        import sys
        for name in ("stdout", "stderr"):
            cur = getattr(sys, name)
            if not isinstance(cur, TailTee):
                setattr(sys, name, TailTee(cur, self.tail))
                self.tees.append((name, cur))
        return self

    def uninstall_tail(self) -> None:
        import sys
        for name, inner in self.tees:
            if isinstance(getattr(sys, name), TailTee):
                setattr(sys, name, inner)
        self.tees = []

    def start(self) -> ServerLog:
        if self.store is not None and self.thread is None:
            self.thread = threading.Thread(target=self._run, name="lv-serverlog", daemon=True)
            self.thread.start()
        return self

    def _run(self) -> None:
        while not self.stop_ev.wait(self.every_s):
            self.flush()

    def flush(self) -> int:
        if self.store is None or not self.pending:
            return 0
        batch = []
        while self.pending and len(batch) < MAX_ENTRIES:
            batch.append(self.pending.popleft())
        try:
            n = self.store.server_events(batch)
            if not self.pending:
                self.store.do_commit()
            return n
        except Refused:
            return 0      # the day is full: the events are dropped
        except OSError as e:
            print(f"[clientlog] events not written: {type(e).__name__}", flush=True)
            return 0

    def stop(self, why: str = "stop") -> Path | None:
        """At Stop and at shutdown: the pending events, then the tail (once)."""
        self.event("stop", why=why)
        self.stop_ev.set()
        while self.flush():
            pass
        if self.store is None or self.tail_written:
            return None
        self.tail_written = True
        try:
            return self.store.write_tail(list(self.tail))
        except OSError as e:
            print(f"[clientlog] tail not written: {type(e).__name__}", flush=True)
            return None
