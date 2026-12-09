"""Item 5: lv-control's own alert channel for the dead-man check (lv-live is down, so its notifier cannot send).

`send_service_alert(text)` posts the text to an ntfy topic and/or a generic webhook, configured by environment variables (the optional
Modal Secret `lv-notify` on the control app):

- `LV_NTFY_URL` (default https://ntfy.sh), `LV_NTFY_TOPIC`, `LV_NTFY_TOKEN` (an ntfy access token, sent as a Bearer header)
- `LV_WEBHOOK_URL`: a JSON POST {"text", "type": "service_health"} (Slack and Discord style webhooks read "text"/"content")

Item 7: the same channels carry idle sleep's "Service paused" notice (`title` "SecondLook paused").

Nothing set: a no-op. Every request has a timeout; a failure is logged by kind and status only, never with a URL, token or topic."""
from __future__ import annotations

import os
from collections.abc import Mapping

NTFY_DEFAULT = "https://ntfy.sh"
TIMEOUT_S = 10.0
TITLE = "SecondLook service down"


def requests_for(text: str, environ: Mapping[str, str] | None = None, title: str = TITLE) -> list[dict]:
    """-> the requests to send, each {"name", "url", "headers", and "content" or "json"}; [] when nothing is configured."""
    env = os.environ if environ is None else environ
    out: list[dict] = []
    topic = (env.get("LV_NTFY_TOPIC") or "").strip()
    if topic:
        base = (env.get("LV_NTFY_URL") or NTFY_DEFAULT).strip().rstrip("/")
        headers = {"Title": title, "Priority": "5" if title == TITLE else "3", "Tags": "warning" if title == TITLE else "zzz"}
        token = (env.get("LV_NTFY_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        out.append({"name": "ntfy", "url": f"{base}/{topic}", "headers": headers, "content": text.encode()})
    hook = (env.get("LV_WEBHOOK_URL") or "").strip()
    if hook:
        out.append({"name": "webhook", "url": hook, "headers": {"Content-Type": "application/json"},
                    "json": {"text": text, "content": text, "type": "service_health"}})
    return out


def send_service_alert(text: str, environ: Mapping[str, str] | None = None, post=None, log=print, title: str = TITLE) -> int:
    """Sends `text` to every configured channel. -> the number of channels that answered 2xx. Never raises."""
    reqs = requests_for(text, environ, title)
    if not reqs:
        return 0
    if post is None:
        import httpx
        post = httpx.post
    sent = 0
    for r in reqs:
        kw = {"content": r["content"]} if "content" in r else {"json": r["json"]}
        try:
            resp = post(r["url"], headers=r["headers"], timeout=TIMEOUT_S, **kw)
            code = getattr(resp, "status_code", 0)
            if 200 <= code < 300:
                sent += 1
            else:
                log(f"[control] service alert via {r['name']}: status {code}")
        except Exception as e:  # noqa: BLE001 - an alert channel that fails must not stop the reaper
            log(f"[control] service alert via {r['name']}: {type(e).__name__}")
    return sent
