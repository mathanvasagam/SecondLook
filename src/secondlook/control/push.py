"""T251 (C-54): Web Push for the ready notice, with no push library.

The push is sent WITHOUT a payload (RFC 8030 allows an empty message), so no payload encryption (RFC 8291) is needed: the service
worker's `push` handler shows a fixed "SecondLook is ready" notification. The push service is told who sends it by VAPID (RFC 8292): a
JWT signed with ES256 (P-256, SHA-256) by the private key of the Modal Secret `lv-push-vapid` (env `LV_VAPID_PRIVATE`, the raw 32-byte
private value in base64url), and the public key (the uncompressed P-256 point, base64url) that the browser was given at subscribe time.

Subscriptions are kept encrypted in the Store like the other secrets (an endpoint is a capability: whoever has it can push to that
browser). Only https endpoints of the known browser push services are taken, at most `MAX_SUBS`. A 404 or 410 answer drops that
subscription. Logs name counts and error types only, never an endpoint or a key."""
from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.parse

SECRET_NAME = "lv-push-vapid"           # the Modal Secret (python-ml scripts/modal_control.py make_vapid_key)
ENV_PRIVATE = "LV_VAPID_PRIVATE"        # its key: the private value, base64url (32 bytes)
ENV_SUB = "LV_VAPID_SUB"                # optional: the contact of the VAPID claim (mailto: or https:)
DEFAULT_SUB = "mailto:owner@secondlook.invalid"
SUBS = "push_subs"                      # the Store secret: [{"endpoint", "keys": {"p256dh", "auth"}, "at"}]
MAX_SUBS = 10                           # the newest are kept
MAX_ENDPOINT = 1024
JWT_TTL_S = 12 * 3600                   # RFC 8292: at most 24 h
PUSH_TTL_S = 600                        # the push service keeps an undelivered notice this long (a ready notice is stale after that)
# The push services of the browsers (Chrome / Edge / Samsung / Opera: FCM; Firefox: Mozilla; Safari: Apple; old Edge: WNS). The server
# posts only to these hosts, so a signed-in client cannot make lv-control send requests to any other address.
PUSH_HOSTS = ("fcm.googleapis.com", "android.googleapis.com", "push.services.mozilla.com", "push.apple.com", "notify.windows.com")
_B64URL = re.compile(r"^[A-Za-z0-9_\-]+={0,2}$")


def b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64u_dec(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def new_private_value() -> str:
    """A new VAPID private key as the base64url of its 32-byte private value (for the Secret; never printed)."""
    from cryptography.hazmat.primitives.asymmetric import ec
    k = ec.generate_private_key(ec.SECP256R1())
    return b64u(k.private_numbers().private_value.to_bytes(32, "big"))


def load_private(value: str):
    """The key object from the Secret's value (base64url of the 32-byte private value). ValueError when it is not one."""
    from cryptography.hazmat.primitives.asymmetric import ec
    try:
        raw = b64u_dec(str(value).strip())
    except (ValueError, TypeError) as e:
        raise ValueError(f"{ENV_PRIVATE} is not base64url") from e
    if len(raw) != 32:
        raise ValueError(f"{ENV_PRIVATE} must be 32 bytes")
    try:
        return ec.derive_private_key(int.from_bytes(raw, "big"), ec.SECP256R1())
    except ValueError as e:
        raise ValueError(f"{ENV_PRIVATE} is not a P-256 private key") from e


def public_key_b64(priv) -> str:
    """The browser's `applicationServerKey`: the uncompressed point (65 bytes, 0x04 || X || Y), base64url."""
    from cryptography.hazmat.primitives import serialization
    return b64u(priv.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint))


def audience(endpoint: str) -> str:
    u = urllib.parse.urlsplit(endpoint)
    return f"{u.scheme}://{u.netloc}"


def vapid_jwt(priv, endpoint: str, sub: str = DEFAULT_SUB, now: float | None = None, ttl_s: float = JWT_TTL_S) -> str:
    """RFC 8292 section 2: {"typ":"JWT","alg":"ES256"} . {"aud": the push service's origin, "exp", "sub"} . r||s (64 bytes)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    now = time.time() if now is None else now
    head = b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    body = b64u(json.dumps({"aud": audience(endpoint), "exp": int(now + ttl_s), "sub": sub}, separators=(",", ":")).encode())
    signing = f"{head}.{body}".encode()
    r, s = decode_dss_signature(priv.sign(signing, ec.ECDSA(hashes.SHA256())))
    return f"{head}.{body}.{b64u(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


def vapid_headers(priv, endpoint: str, sub: str = DEFAULT_SUB, now: float | None = None) -> dict:
    return {"Authorization": f"vapid t={vapid_jwt(priv, endpoint, sub, now)}, k={public_key_b64(priv)}", "TTL": str(PUSH_TTL_S),
            "Urgency": "high"}


def endpoint_error(endpoint) -> str | None:
    """Why an endpoint is refused, or None when it is taken: https, a known push service host, the default port, no user info."""
    if not isinstance(endpoint, str) or not endpoint or len(endpoint) > MAX_ENDPOINT:
        return "endpoint must be a string of at most 1024 characters"
    try:
        u = urllib.parse.urlsplit(endpoint)
        port = u.port
    except ValueError:
        return "endpoint is not a URL"
    if u.scheme != "https":
        return "endpoint must be https"
    host = (u.hostname or "").lower()
    if u.username or u.password or port not in (None, 443) or not host:
        return "endpoint must be a plain https address"
    if not any(host == h or host.endswith("." + h) for h in PUSH_HOSTS):
        return "endpoint is not a known push service"
    return None


def keys_error(keys) -> str | None:
    if not isinstance(keys, dict) or set(keys) - {"p256dh", "auth"}:
        return "keys must be {p256dh, auth}"
    for k, cap in (("p256dh", 128), ("auth", 64)):
        v = keys.get(k)
        if not isinstance(v, str) or not v or len(v) > cap or not _B64URL.match(v):
            return f"keys.{k} must be base64url"
    return None


def http_post(url: str, headers: dict, timeout: float = 10.0) -> int:
    """POST an empty message; -> the status code. Raises httpx's errors (the caller logs their type only: a message names the URL)."""
    import httpx
    return httpx.post(url, headers=headers, content=b"", timeout=timeout).status_code


class Push:
    """The ready notice. `enabled` only with a private key. `post(url, headers) -> status` is replaceable (tests)."""

    def __init__(self, store, private_value: str | None, sub: str | None = None, post=http_post, clock=time.time, log=print) -> None:
        self.store, self.post, self.clock, self.log = store, post, clock, log
        self.sub = sub if sub and sub.startswith(("mailto:", "https://")) else DEFAULT_SUB
        self.priv = load_private(private_value) if private_value else None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.priv is not None

    def public_key(self) -> str | None:
        return public_key_b64(self.priv) if self.priv is not None else None

    def subs(self) -> list[dict]:
        return list(self.store.get_secret(SUBS) or [])

    def subscribe(self, endpoint, keys) -> int:
        """Keep (or renew) one browser's subscription; -> how many are kept. ValueError with the reason when it is refused."""
        why = endpoint_error(endpoint) or keys_error(keys)
        if why:
            raise ValueError(why)
        with self._lock:
            subs = [s for s in self.subs() if s.get("endpoint") != endpoint]
            subs.append({"endpoint": endpoint, "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}, "at": self.clock()})
            subs = sorted(subs, key=lambda s: s.get("at") or 0)[-MAX_SUBS:]
            self.store.put_secret(SUBS, subs)
            return len(subs)

    def unsubscribe(self, endpoint) -> bool:
        if not isinstance(endpoint, str):
            return False
        with self._lock:
            subs = self.subs()
            kept = [s for s in subs if s.get("endpoint") != endpoint]
            if len(kept) == len(subs):
                return False
            self.store.put_secret(SUBS, kept)
            return True

    def notify_ready(self) -> dict:
        """One empty push to every kept subscription. -> {"sent", "dropped", "failed"}. A 404 / 410 drops the subscription."""
        out = {"sent": 0, "dropped": 0, "failed": 0}
        if self.priv is None:
            return out
        gone: set[str] = set()
        for s in self.subs():
            ep = s.get("endpoint")
            if endpoint_error(ep):      # stored before a rule change: never posted to
                gone.add(ep)
                continue
            try:
                code = int(self.post(ep, vapid_headers(self.priv, ep, self.sub, self.clock())))
            except Exception as e:  # noqa: BLE001 - one browser's failure is not the others'
                out["failed"] += 1
                self.log(f"[control] push: {type(e).__name__}")
                continue
            if code in (404, 410):
                gone.add(ep)
            elif 200 <= code < 300:
                out["sent"] += 1
            else:
                out["failed"] += 1
                self.log(f"[control] push: answer {code}")
        if gone:
            with self._lock:
                self.store.put_secret(SUBS, [s for s in self.subs() if s.get("endpoint") not in gone])
            out["dropped"] = len(gone)
        self.log(f"[control] push: ready notice sent {out['sent']}, dropped {out['dropped']}, failed {out['failed']}")
        return out
