"""T225: login, rate limit and lock, server-side sessions with a CSRF token. The key is compared in constant time (`hmac.compare_digest`).

Sessions are kept as sha256(session id) in the Store (so a leaked store does not give a cookie) with the CSRF token, created / last-seen /
expiry and a short client description. The cookie is HttpOnly, Secure, SameSite=Strict, a random 256-bit id."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time

COOKIE = "lvc_session"
CSRF_HEADER = "x-lv-csrf"
SESSIONS = "sessions"
LIMITS, PAIRS = "login_limits", "pairs"
PAIR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"      # 32 symbols, no 0/O or 1/I


def key_ok(key: str, given: str | None) -> bool:
    return bool(key) and bool(given) and hmac.compare_digest(key.encode(), str(given).encode())


WAKE_LABEL = b"lv-control-wake-v1"


def wake_token(key: str) -> str:
    """R2 M7: the token POST /api/c/wake also takes (and no other route): HMAC-SHA256 of a fixed label with the access key, hex. It
    can only ask for a wake after an idle sleep; the key cannot be computed from it. scripts/lv_bridge.py makes the same token."""
    return hmac.new(key.encode(), WAKE_LABEL, hashlib.sha256).hexdigest()


def client_ip(request) -> str:
    """The address the limiter uses: the LAST entry of X-Forwarded-For (the one the platform's proxy appended; earlier entries are the
    client's own claim), else the socket peer. T237: shared by the control app's login and lv-live's sign-in form."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff.strip():
        return xff.split(",")[-1].strip()[:64]
    return request.client.host if request.client else "unknown"


def hash_sid(sid: str) -> str:
    return hashlib.sha256(sid.encode()).hexdigest()


def client_tag(who: str) -> str:
    """T241 (C-67): a short hash of a client address, for the audit and the stored limiter (the address itself is never stored)."""
    return hashlib.sha256(("lv-client:" + who).encode()).hexdigest()[:12]


class RateLimiter:
    """`max_tries` failures within `window_s` from one client lock it for `lock_s`. A success clears the client's failures (not a lock).

    T241 (C-67): with a `store` the counters live there (key `login_limits`, clients by `client_tag`), so a lock outlives the web
    container (it scales to zero after 300 idle seconds); the clock should then be wall time."""

    def __init__(self, max_tries: int, window_s: float, lock_s: float, clock=time.monotonic, store=None) -> None:
        self.max_tries, self.window_s, self.lock_s, self.clock, self.store = max_tries, window_s, lock_s, clock, store
        self.fails: dict[str, list[float]] = {}
        self.locked: dict[str, float] = {}
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self.store is not None:
            d = self.store.get_json(LIMITS, {})
            self.fails = {k: list(v) for k, v in d.get("fails", {}).items()}
            self.locked = dict(d.get("locked", {}))

    def _save(self) -> None:
        if self.store is not None:
            now = self.clock()
            fails = {k: [t for t in v if now - t < self.window_s] for k, v in self.fails.items()}
            self.store.put_json(LIMITS, {"fails": {k: v for k, v in fails.items() if v},
                                         "locked": {k: t for k, t in self.locked.items() if t > now}})

    def retry_after(self, who: str) -> float:
        """Seconds the client must still wait (0 = may try)."""
        who = client_tag(who)
        with self._lock:
            self._load()
            until = self.locked.get(who)
            if until is None:
                return 0.0
            left = until - self.clock()
            if left <= 0:
                del self.locked[who]
                self.fails.pop(who, None)
                self._save()
                return 0.0
            return left

    def fail(self, who: str) -> None:
        who = client_tag(who)
        with self._lock:
            self._load()
            now = self.clock()
            f = [t for t in self.fails.get(who, []) if now - t < self.window_s] + [now]
            self.fails[who] = f
            if len(f) >= self.max_tries:
                self.locked[who] = now + self.lock_s
            self._save()

    def tries_left(self, who: str) -> int:
        """Failures still allowed before the lock (for "4 tries left")."""
        who = client_tag(who)
        with self._lock:
            self._load()
            now = self.clock()
            return max(0, self.max_tries - len([t for t in self.fails.get(who, []) if now - t < self.window_s]))

    def ok(self, who: str) -> None:
        who = client_tag(who)
        with self._lock:
            self._load()
            if self.fails.pop(who, None) is not None:
                self._save()


class Sessions:
    def __init__(self, store, ttl_s: float, max_sessions: int = 20, clock=time.time) -> None:
        self.store, self.ttl_s, self.max_sessions, self.clock = store, ttl_s, max_sessions, clock
        self._lock = threading.Lock()

    def _all(self) -> dict:
        return self.store.get_json(SESSIONS, {})

    def _purge(self, d: dict) -> dict:
        now = self.clock()
        return {h: s for h, s in d.items() if s["expires"] > now}

    def create(self, client: str = "") -> tuple[str, dict]:
        """-> (session id for the cookie, the session record)."""
        sid = secrets.token_urlsafe(32)      # 256 bits
        now = self.clock()
        rec = {"csrf": secrets.token_urlsafe(32), "created": now, "seen": now, "expires": now + self.ttl_s, "client": client[:80]}
        with self._lock:
            d = self._purge(self._all())
            d[hash_sid(sid)] = rec
            for h in sorted(d, key=lambda h: d[h]["created"])[:max(0, len(d) - self.max_sessions)]:
                del d[h]
            self.store.put_json(SESSIONS, d)
        return sid, rec

    def get(self, sid: str | None) -> dict | None:
        if not sid or len(sid) > 200:
            return None
        s = self._all().get(hash_sid(sid))
        return s if s and s["expires"] > self.clock() else None

    def touch(self, sid: str) -> None:
        with self._lock:
            d = self._all()
            if hash_sid(sid) in d:
                d[hash_sid(sid)]["seen"] = self.clock()
                self.store.put_json(SESSIONS, d)

    def delete(self, sid: str) -> None:
        with self._lock:
            d = self._all()
            if d.pop(hash_sid(sid), None) is not None:
                self.store.put_json(SESSIONS, d)

    def delete_all(self) -> int:
        with self._lock:
            n = len(self._all())
            self.store.put_json(SESSIONS, {})
            return n

    def listing(self, current_sid: str | None) -> list[dict]:
        """The live sessions for Settings: a short id (first 8 hex of the hash), times, client; never the cookie value or CSRF token."""
        cur = hash_sid(current_sid) if current_sid else None
        d = self._purge(self._all())
        return [{"id": h[:8], "created": s["created"], "seen": s["seen"], "expires": s["expires"], "client": s["client"], "current": h == cur}
                for h, s in sorted(d.items(), key=lambda kv: -kv[1]["created"])]

    def csrf_ok(self, session: dict, given: str | None) -> bool:
        return bool(given) and hmac.compare_digest(session["csrf"].encode(), str(given).encode())


def normal_code(code: str | None) -> str:
    """A pairing code as typed or scanned: letters and digits only, upper case."""
    return "".join(c for c in str(code or "").upper() if c.isalnum())[:32]


class Pairing:
    """T241 (C-63): "Add a device". A signed-in device asks for a code of `length` symbols (32 symbols: 5 bits each), valid `ttl_s`,
    single use. Only sha256(code) is stored (key `pairs`). The claim route is under the same lock-out as the login."""

    MAX_OPEN = 5

    def __init__(self, store, ttl_s: float, length: int = 8, clock=time.time) -> None:
        self.store, self.ttl_s, self.length, self.clock = store, ttl_s, length, clock
        self._lock = threading.Lock()

    @staticmethod
    def _h(code: str) -> str:
        return hashlib.sha256(("lv-pair:" + code).encode()).hexdigest()

    def _open(self) -> dict:
        now = self.clock()
        return {h: r for h, r in self.store.get_json(PAIRS, {}).items() if r["expires"] > now}

    def create(self, by: str = "") -> tuple[str, float]:
        code = "".join(secrets.choice(PAIR_ALPHABET) for _ in range(self.length))
        exp = self.clock() + self.ttl_s
        with self._lock:
            d = self._open()
            d[self._h(code)] = {"expires": exp, "by": by[:40]}
            for h in sorted(d, key=lambda h: d[h]["expires"])[:max(0, len(d) - self.MAX_OPEN)]:
                del d[h]
            self.store.put_json(PAIRS, d)
        return code, exp

    def claim(self, code: str | None) -> bool:
        """True once for a code that was made here and has not expired; the code is used up either way it is found."""
        c = normal_code(code)
        if len(c) != self.length:
            return False
        with self._lock:
            d = self._open()
            rec = d.pop(self._h(c), None)
            self.store.put_json(PAIRS, d)
        return rec is not None
