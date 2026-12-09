"""Names given to camera slots ("Dad's room"), kept under the history root (`camera_names.json`, atomic write) so they outlive a
session. Keyed by the camera key of a slot (slot 0 is "0"; a multi-camera registry passes its own keys); a name of "" removes it."""
from __future__ import annotations

import json
import pathlib
import threading

FILE = "camera_names.json"
MAX_NAME = 40
MAX_KEY = 64
MAX_CAMERAS = 16


class CameraNameError(ValueError):
    pass


def clean_name(name) -> str:
    """A camera name: 1-40 printable characters, spaces collapsed ("" removes the name). Raises CameraNameError."""
    if not isinstance(name, str):
        raise CameraNameError("name must be text")
    n = " ".join(name.split())
    if len(n) > MAX_NAME or not n.isprintable():
        raise CameraNameError(f"a camera name is at most {MAX_NAME} printable characters")
    return n


class CameraNames:
    """cam_key -> name, in memory and (with a path) in a JSON file."""

    def __init__(self, path: pathlib.Path | None = None) -> None:
        self.path = None if path is None else pathlib.Path(path)
        self._lock = threading.Lock()
        self._names: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return {str(k)[:MAX_KEY]: str(v)[:MAX_NAME] for k, v in raw.items() if isinstance(v, str) and v} if isinstance(raw, dict) else {}

    def get(self, cam_key: str) -> str:
        with self._lock:
            return self._names.get(str(cam_key), "")

    def all(self) -> dict[str, str]:
        with self._lock:
            return dict(self._names)

    def set_camera_name(self, cam_key: str, name: str) -> str:
        """Name the camera `cam_key` (an empty name removes it) -> the stored name. Raises CameraNameError."""
        key = str(cam_key)
        if not 0 < len(key) <= MAX_KEY:
            raise CameraNameError("bad camera key")
        n = clean_name(name)
        with self._lock:
            if n:
                if key not in self._names and len(self._names) >= MAX_CAMERAS:
                    raise CameraNameError("too many named cameras")
                self._names[key] = n
            else:
                self._names.pop(key, None)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._names, indent=1))
                tmp.replace(self.path)
        return n
