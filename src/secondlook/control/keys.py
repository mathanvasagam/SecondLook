"""T225: the owner access key: a new random key, the key file (mode 600) and rotation. The key is never printed or returned to a caller
that prints it; `rotate` takes the function that writes it to the Modal Secret."""
from __future__ import annotations

import os
import pathlib
import secrets

KEY_FILE = pathlib.Path("~/.config/secondlook/live_key").expanduser()
KEY_BYTES = 32


def new_key() -> str:
    return secrets.token_urlsafe(KEY_BYTES)


def new_fernet_key() -> str:
    """A key in Fernet's format (32 random bytes, url-safe base64) without needing `cryptography`."""
    import base64
    return base64.urlsafe_b64encode(os.urandom(32)).decode()


def write_key_file(path: pathlib.Path | str, key: str) -> pathlib.Path:
    """Write `key` to `path` with mode 600, replacing it atomically."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return p


def rotate(path: pathlib.Path | str, put_secret, key: str | None = None) -> None:
    """New key -> `put_secret(key)` (the Modal Secret), then the key file. The file is replaced only after the Secret took the key, so a
    failure leaves the old key in both places. Nothing is printed."""
    key = key or new_key()
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    try:
        put_secret(key)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
