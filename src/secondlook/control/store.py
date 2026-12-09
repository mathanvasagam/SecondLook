"""T225: the encrypted store of `lv-control`. Secrets (Modal token pair, HF token) are Fernet tokens (key: env LV_CONTROL_KEY, from the
Modal Secret `lv-control-key`) in a backend: Modal Dict `lv-control-state` in the cloud, a JSON file in tests. Plain state (session
hashes, setup result, audit log) is stored as JSON next to them. No method returns a secret to a client: `account_public()` has the
workspace name and the last 4 characters of the token id only."""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import random
import re
import secrets
import threading
import time

SECRET_PREFIX, JSON_PREFIX = "s:", "j:"
ACCOUNT, HF = "modal_account", "hf_token"
LIVE_ACCOUNT = "live_account"      # T241 (C-60): the pair lv-live was started with; Stop and the reaper use it
REV_KEY = "rev"                    # T241 (C-61): a random value rewritten after every change; a reader that sees it unchanged uses its cache
_UNSET = object()
# T325 (F10-C2): names whose value is versioned by a cross-process generation counter. Generation n of `name` is the key
# `c:<name>:<n>`, written only with an add-if-absent put (Modal Dict `put(..., skip_if_exists=True)`), so exactly one writer wins each
# generation in any container; `g:<name>` holds {"n", "v"}, the newest generation a writer finished (a hint: readers probe past it).
GEN_NAMES = frozenset({"live"})
GEN_PREFIX, HEAD_PREFIX = "c:", "g:"
GEN_KEEP = 64                      # generations kept behind the newest (older ones are deleted, best effort)
GEN_TRIES = 200                    # a read-modify-write that keeps losing its generation this often raises
# Patterns that look like a Modal token pair or an HF token (scrubbed from every log line).
SECRET_PATTERNS = (re.compile(r"\bak-[A-Za-z0-9]{8,}"), re.compile(r"\bas-[A-Za-z0-9]{8,}"), re.compile(r"\bhf_[A-Za-z0-9]{8,}"))
MASK = "***"


class MemoryBackend:
    def __init__(self) -> None:
        self.d: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            return self.d.get(key)

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self.d[key] = value

    def put_if_absent(self, key: str, value: str) -> bool:
        """T325: write `value` only when `key` is absent; -> True when it was written (the compare-and-set of the generations)."""
        with self._lock:
            if key in self.d:
                return False
            self.d[key] = value
            return True

    def delete(self, key: str) -> None:
        with self._lock:
            self.d.pop(key, None)


class FileBackend(MemoryBackend):
    """A JSON file (mode 600), rewritten atomically at every change. For tests and local runs."""

    def __init__(self, path: pathlib.Path | str) -> None:
        super().__init__()
        self._flush_lock = threading.Lock()
        self.path = pathlib.Path(path)
        if self.path.is_file():
            self.d = json.loads(self.path.read_text() or "{}")

    def _flush(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.d, f)
        os.replace(tmp, self.path)

    def put(self, key: str, value: str) -> None:
        with self._flush_lock:      # T241: the job and its heartbeat thread write at the same time
            super().put(key, value)
            self._flush()

    def put_if_absent(self, key: str, value: str) -> bool:
        with self._flush_lock:
            ok = super().put_if_absent(key, value)
            if ok:
                self._flush()
            return ok

    def delete(self, key: str) -> None:
        with self._flush_lock:
            super().delete(key)
            self._flush()


class DictBackend:
    """Modal Dict `name` (created on first use), with the same methods. T325: `put_if_absent` is `Dict.put(key, value,
    skip_if_exists=True)`, one DictUpdate request with `if_not_exists` set that returns whether the key was created (modal 1.5.0,
    modal/dict.py `_Dict.put`): an atomic add-if-absent across containers."""

    def __init__(self, name: str, modal_dict=None) -> None:
        if modal_dict is None:
            import modal
            modal_dict = modal.Dict.from_name(name, create_if_missing=True)
        self.d = modal_dict

    def get(self, key: str) -> str | None:
        return self.d.get(key)

    def put(self, key: str, value: str) -> None:
        self.d.put(key, value)

    def put_if_absent(self, key: str, value: str) -> bool:
        return bool(self.d.put(key, value, skip_if_exists=True))

    def delete(self, key: str) -> None:
        try:
            self.d.pop(key)
        except KeyError:
            pass


def scrub(text: str, secrets_: tuple[str, ...] | list[str] = ()) -> str:
    """`text` with every given secret value and everything that looks like a token replaced by ***."""
    for s in secrets_:
        if s and len(s) >= 4:
            text = text.replace(s, MASK)
    for p in SECRET_PATTERNS:
        text = p.sub(MASK, text)
    return text


class Store:
    """T241 (C-61): reads are cached in memory and checked against `REV_KEY`, which every write replaces with a new random value (any
    container, any key). `snapshot()` checks it once for a group of reads (a status call: 1 backend read when nothing changed).
    Decrypted secrets are cached by their ciphertext, so a scrub per log line no longer decrypts.

    T325 (F10-C2): `lock` is a process-local RLock; two containers (two Stores on one backend) hold different locks. The names in
    GEN_NAMES are versioned instead: `get_json_gen` returns a value with its generation, `put_json_if` writes only when the generation is
    unchanged (an add-if-absent of the next generation's key), `update_json` is a read-modify-write that retries on a lost generation,
    and `put_json` of such a name is an `update_json` (every write bumps the generation)."""

    def __init__(self, backend, fernet_key: str | bytes | None = None, cipher=None) -> None:
        """`cipher`: an object with encrypt(bytes) -> bytes and decrypt(bytes) -> bytes (tests only; the default is cryptography's Fernet)."""
        if not fernet_key:
            raise ValueError("LV_CONTROL_KEY is not set (Modal Secret lv-control-key)")
        if cipher is None:
            from cryptography.fernet import Fernet
            try:
                cipher = Fernet(fernet_key)
            except (ValueError, TypeError) as e:
                raise ValueError("LV_CONTROL_KEY is not a Fernet key (32 url-safe base64 bytes)") from e
        self.f = cipher
        self.b = backend
        self.lock = threading.RLock()
        self._cache: dict[str, str | None] = {}
        self._plain: dict[str, bytes] = {}
        self._rev = _UNSET
        self._clock = threading.RLock()
        self._held = threading.local()

    # cache
    def _refresh(self) -> None:
        rev = self.b.get(REV_KEY)
        with self._clock:
            if self._rev is _UNSET or rev != self._rev:
                self._cache.clear()
                self._rev = rev

    @contextlib.contextmanager
    def snapshot(self):
        """Reads inside share one check of the version key."""
        n = getattr(self._held, "n", 0)
        if n == 0:
            self._refresh()
        self._held.n = n + 1
        try:
            yield self
        finally:
            self._held.n = n

    def _get(self, key: str) -> str | None:
        if not getattr(self._held, "n", 0):
            self._refresh()
        with self._clock:
            if key in self._cache:
                return self._cache[key]
        name = key[len(JSON_PREFIX):] if key.startswith(JSON_PREFIX) else None
        v = self._gen_read(name)[0] if name in GEN_NAMES else self.b.get(key)
        with self._clock:
            self._cache[key] = v
        return v

    # generations (T325)
    def _gen_key(self, name: str, n: int) -> str:
        return f"{GEN_PREFIX}{name}:{n}"

    def _gen_read(self, name: str) -> tuple[str | None, int]:
        """(raw JSON, generation) of `name`, read from the backend: the head, then every newer generation a writer added after it."""
        head = self.b.get(HEAD_PREFIX + name)
        if head:
            h = json.loads(head)
            n, raw = int(h["n"]), h["v"]
        else:
            n, raw = 0, self.b.get(JSON_PREFIX + name)      # generation 0: a plain value written before T325
        while True:
            nxt = self.b.get(self._gen_key(name, n + 1))
            if nxt is None:
                return raw, n
            n, raw = n + 1, nxt

    def get_json_gen(self, name: str, default=None) -> tuple:
        """(value, generation) of a GEN_NAMES name, read from the backend (never the cache)."""
        raw, n = self._gen_read(name)
        with self._clock:
            if self._rev is not _UNSET:
                self._cache[JSON_PREFIX + name] = raw
        v = None if raw is None else json.loads(raw)
        return (default if v is None else v), n

    def put_json_if(self, name: str, value, gen: int) -> bool:
        """Write `value` as generation gen + 1 when the generation of `name` is still `gen` (in any container); -> False otherwise."""
        if name not in GEN_NAMES:
            raise KeyError(f"{name!r} has no generation")
        raw, n = json.dumps(value), gen + 1
        if not self.b.put_if_absent(self._gen_key(name, n), raw):
            return False
        self.b.put(HEAD_PREFIX + name, json.dumps({"n": n, "v": raw}))
        if n > GEN_KEEP:
            with contextlib.suppress(Exception):
                self.b.delete(self._gen_key(name, n - GEN_KEEP))
        self._changed(JSON_PREFIX + name, raw)
        return True

    def update_json(self, name: str, fn, default=None):
        """Read-modify-write of a GEN_NAMES name: `fn(value)` -> the new value, written only on the generation it was computed from
        (re-read and retried otherwise). -> the value written."""
        for i in range(GEN_TRIES):
            cur, gen = self.get_json_gen(name, default)
            new = fn(cur)
            if self.put_json_if(name, new, gen):
                return new
            time.sleep(random.uniform(0, min(0.05, 0.002 * (i + 1))))
        raise RuntimeError(f"{name!r}: no generation won in {GEN_TRIES} tries")

    def _changed(self, key: str, value: str | None) -> None:
        self.b.put(REV_KEY, secrets.token_hex(8))
        with self._clock:
            self._cache[key] = value
            self._rev = _UNSET      # another container may have written meanwhile: the next check reads everything again

    def _put(self, key: str, value: str) -> None:
        self.b.put(key, value)
        self._changed(key, value)

    def _delete(self, key: str) -> None:
        self.b.delete(key)
        self._changed(key, None)

    # secrets
    def put_secret(self, name: str, value: str | dict) -> None:
        raw = json.dumps(value).encode()
        self._put(SECRET_PREFIX + name, self.f.encrypt(raw).decode())

    def get_secret(self, name: str):
        tok = self._get(SECRET_PREFIX + name)
        if tok is None:
            return None
        plain = self._plain.get(tok)
        if plain is None:
            try:
                plain = self.f.decrypt(tok.encode())
            except Exception as e:  # Fernet's InvalidToken, or garbage
                raise ValueError(f"stored secret {name!r} cannot be decrypted with LV_CONTROL_KEY") from e
            if len(self._plain) > 64:
                self._plain.clear()
            self._plain[tok] = plain
        return json.loads(plain)

    def delete_secret(self, name: str) -> None:
        self._delete(SECRET_PREFIX + name)

    # plain JSON state
    def put_json(self, name: str, value) -> None:
        if name in GEN_NAMES:
            self.update_json(name, lambda _cur: value)
            return
        self._put(JSON_PREFIX + name, json.dumps(value))

    def get_json(self, name: str, default=None):
        raw = self._get(JSON_PREFIX + name)
        if raw is None:
            return default
        v = json.loads(raw)
        return default if v is None else v

    # the Modal account
    def set_account(self, token_id: str, token_secret: str, workspace: str, environment: str | None = None) -> None:
        """Replace the stored pair. Called only after the new pair verified (the old one stays until then). T302: `environment`, the
        target Modal environment (kept only when set)."""
        a = {"token_id": token_id, "token_secret": token_secret, "workspace": workspace}
        if environment:
            a["environment"] = environment
        self.put_secret(ACCOUNT, a)

    def account(self) -> dict | None:
        """The pair, for the runner only (never a response)."""
        return self.get_secret(ACCOUNT)

    def account_public(self) -> dict:
        """T241 (C-56): `hf_ok` says whether a Hugging Face token is stored (never the token)."""
        a = self.account()
        hf_ok = self.get_secret(HF) is not None
        if not a:
            return {"workspace": None, "token_hint": None, "verified": False, "hf_ok": hf_ok}
        out = {"workspace": a["workspace"], "token_hint": a["token_id"][-4:], "verified": True, "hf_ok": hf_ok}
        if a.get("environment"):      # T302: the target environment (a name, not a secret)
            out["environment"] = a["environment"]
        return out

    def secret_values(self) -> list[str]:
        """Every stored secret value, for the scrubber."""
        out: list[str] = []
        for name in (ACCOUNT, LIVE_ACCOUNT):
            a = self.get_secret(name)
            if a:
                out += [a["token_id"], a["token_secret"]]
        h = self.get_secret(HF)
        if h:
            out.append(h)
        return out
