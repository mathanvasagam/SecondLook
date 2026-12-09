"""A move to another Modal account, invisible to every device (3 Dec 2026).

After a Setup on another account, this lv-control (the OLD app) knows the NEW app's address (Setup's `control_url`). Then:
- `carry_settings`: the old app signs in to the new one with the access key both share (Setup copies `lv-live-key`) and sends the
  settings over through the new app's own API (Modal account, Hugging Face token, budget, idle sleep): nothing to enter again there;
- `pair_code`: for each device that opens the old address signed in, a one-time code of the NEW app, so the device lands there
  signed in (`/ui/#pair=CODE`); the Android app saves the new address, so it goes there directly afterwards;
- `supports_forward`: the new app must clean the one-time code out of the address the Android app saves; an app without that
  (`/healthz` without the "forward" feature) is first redeployed from the dataset's code (Manager.forward_device).

The target is only ever Setup's recorded `control_url` (https), never an address from a request: the access key and the tokens can
only go to the app this account's own Setup deployed. Nothing here logs a secret."""
from __future__ import annotations

import urllib.parse

FEATURE = "forward"
TIMEOUT_S = 30.0


class MoveError(RuntimeError):
    """Said to the user: the new app could not be reached or refused."""


def origin_of(url: str | None) -> str | None:
    """https://host[:port] of `url`, or None when it is not an https address."""
    try:
        u = urllib.parse.urlsplit((url or "").strip())
    except ValueError:
        return None
    if u.scheme != "https" or not u.netloc or "@" in u.netloc:
        return None
    return f"https://{u.netloc}"


class RemoteApp:
    """Another lv-control, through its public API (`http`: an httpx.Client, injectable for the tests)."""

    def __init__(self, url: str, http=None) -> None:
        origin = origin_of(url)
        if origin is None:
            raise MoveError("the new app's address is not an https address")
        self.origin = origin
        if http is None:
            import httpx
            http = httpx.Client(timeout=TIMEOUT_S, follow_redirects=False)
        self.http = http
        self.csrf: str | None = None

    def _url(self, path: str) -> str:
        return f"{self.origin}{path}"

    def _call(self, method: str, path: str, **kw):
        try:
            return self.http.request(method, self._url(path), **kw)
        except Exception as e:  # noqa: BLE001 - any transport failure is "unreachable" (never a 500 of this app)
            raise MoveError(f"the new app could not be reached ({type(e).__name__})") from None

    def features(self) -> list[str] | None:
        """The /healthz features; None when the app did not answer 200 (down, cold, an error): not the same as "no features"."""
        try:
            r = self._call("GET", "/healthz")
            j = r.json() if r.status_code == 200 else None
        except (MoveError, ValueError):
            return None
        if not isinstance(j, dict):
            return None
        f = j.get("features")
        return [str(x) for x in f] if isinstance(f, list) else []

    def moved_to(self) -> str | None:
        try:
            r = self._call("GET", "/api/c/moved")
            return origin_of((r.json() or {}).get("to")) if r.status_code == 200 else None
        except (MoveError, ValueError):
            return None

    def login(self, key: str) -> None:
        r = self._call("POST", "/api/c/login", json={"key": key})
        if r.status_code != 200:
            raise MoveError("the new app did not accept the access key" if r.status_code == 401 else
                            f"the new app answered {r.status_code} to the sign-in")
        try:
            self.csrf = r.json().get("csrf")
        except ValueError:
            raise MoveError("the new app gave no session") from None

    def logout(self) -> None:
        """End this app's own session there (never left behind: the new app keeps a limited number of sessions)."""
        if self.csrf is None:
            return
        try:
            self._call("POST", "/api/c/logout", json={}, headers={"x-lv-csrf": self.csrf})
        except MoveError:
            pass
        self.csrf = None

    def get(self, path: str) -> dict:
        r = self._call("GET", path)
        if r.status_code >= 400:
            raise MoveError(f"the new app answered {r.status_code} to {path}")
        try:
            return r.json()
        except ValueError:
            return {}

    def post(self, path: str, body: dict) -> dict:
        if self.csrf is None:
            raise MoveError("not signed in to the new app")
        r = self._call("POST", path, json=body, headers={"x-lv-csrf": self.csrf})
        if r.status_code >= 400:
            raise MoveError(f"the new app answered {r.status_code} to {path}")
        try:
            return r.json()
        except ValueError:
            return {}


def carry_settings(remote: RemoteApp, store, budget: dict | None, idle_minutes: int) -> list[str]:
    """Send this app's settings to the signed-in `remote`, each one best-effort (a refused one never blocks the device's move): the
    Modal account only when the new app has none yet (setting it there would reset its Setup record and is refused while it watches),
    the Hugging Face token when it has none, a budget set in Settings, idle sleep. -> the names of what was carried (no values)."""
    from secondlook.control import store as ST
    done = []
    try:
        theirs = remote.get("/api/c/status").get("account") or {}
        known = True
    except MoveError:      # its state unknown: never overwrite its account (that would reset its Setup)
        theirs, known = {}, False
    a = store.account()
    hf = store.get_secret(ST.HF)
    items = []
    if a and known and not theirs.get("verified"):
        items.append(("Modal account", "/api/c/account", {"token_id": a["token_id"], "token_secret": a["token_secret"],
                                                         "environment": a.get("environment") or None}))
    if hf and known and not theirs.get("hf_ok"):
        items.append(("Hugging Face token", "/api/c/hf", {"token": hf}))
    if budget and budget.get("source") == "settings":
        items.append(("budget", "/api/c/budget", {"usd": budget["usd"], "since": str(budget.get("since") or "")[:10] or None}))
    if idle_minutes:
        items.append(("idle sleep", "/api/c/idle", {"minutes": int(idle_minutes)}))
    for name, path, body in items:
        try:
            remote.post(path, body)
            done.append(name)
        except MoveError:
            pass
    return done


def pair_code(remote: RemoteApp) -> str:
    """A one-time sign-in code of the signed-in `remote` (its "Add a device")."""
    code = remote.post("/api/c/pair", {}).get("code")
    if not code:
        raise MoveError("the new app gave no sign-in code")
    return str(code)
