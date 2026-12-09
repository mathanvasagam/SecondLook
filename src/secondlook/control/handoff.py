"""T225: the one-time handoff token from `lv-control` to `lv-live` (stdlib only: live_server imports it too).

token = "v1.<nonce>.<expiry>.<to>.<sid hash>.<mac>"; mac = HMAC-SHA256 over the first five fields with a subkey derived from the shared
secret (`lv-live-key`). It carries a hash of the control session id, never the id itself. Valid for `ttl_s` seconds and once (`Seen`)."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time

TARGETS = ("cam", "dash")
VERSION = "v1"


def _subkey(secret: str) -> bytes:
    return hmac.new(secret.encode(), b"lv-handoff-v1", hashlib.sha256).digest()


def sid_hash(sid: str) -> str:
    return hashlib.sha256(sid.encode()).hexdigest()[:32]


def _mac(secret: str, body: str) -> str:
    return hmac.new(_subkey(secret), body.encode(), hashlib.sha256).hexdigest()


def make_token(secret: str, sid: str, to: str, ttl_s: float = 60.0, now: float | None = None) -> str:
    if to not in TARGETS:
        raise ValueError(f"handoff target {to!r}: choose from {', '.join(TARGETS)}")
    now = time.time() if now is None else now
    body = ".".join((VERSION, secrets.token_hex(16), str(int(now + ttl_s)), to, sid_hash(sid)))
    return f"{body}.{_mac(secret, body)}"


class Seen:
    """Nonces already used (until their expiry): a token works once."""

    KEY = "handoff_seen"

    def __init__(self, store=None) -> None:
        self._n: dict[str, float] = {}
        self._lock = threading.Lock()
        self._store = store

    def take(self, nonce: str, expiry: float, now: float) -> bool:
        with self._lock:
            if self._store is not None:
                raw = self._store.get_json(self.KEY, {})
                self._n = {str(k): float(e) for k, e in raw.items()} if isinstance(raw, dict) else {}
            for k in [k for k, e in self._n.items() if e < now]:
                del self._n[k]
            if nonce in self._n:
                return False
            self._n[nonce] = expiry
            if self._store is not None:
                self._store.put_json(self.KEY, dict(self._n))
            return True


def verify_token(secret: str, token: str, seen: Seen, now: float | None = None) -> tuple[str, str] | None:
    """-> (target, session id hash) when the token is genuine, young and unused; else None (the reason is not told)."""
    now = time.time() if now is None else now
    parts = (token or "").split(".")
    if len(parts) != 6 or parts[0] != VERSION or len(token) > 400:
        return None
    body, mac = ".".join(parts[:5]), parts[5]
    if not hmac.compare_digest(_mac(secret, body).encode(), mac.encode()):
        return None
    try:
        expiry = int(parts[2])
    except ValueError:
        return None
    if expiry < now or parts[3] not in TARGETS:
        return None
    if not seen.take(parts[1], expiry, now):
        return None
    return parts[3], parts[4]
