"""T225: the security headers of both apps (docs/CONTROL_APP_DESIGN.md): strict CSP with a nonce per response for inline code, HSTS,
X-Frame-Options, Referrer-Policy, Permissions-Policy (camera and microphone on self only). A plain ASGI middleware."""
from __future__ import annotations

import re
import secrets

from starlette.datastructures import MutableHeaders

PERMISSIONS = "camera=(self), microphone=(self), geolocation=(), payment=(), usb=()"


def csp(nonce: str, extra_form: str = "", extra_connect: str = "") -> str:
    """`extra_connect`: more connect-src sources (the new UI names its own wss:// origin for browsers that do not count it as 'self')."""
    return ("default-src 'self'; "
            f"script-src 'self' 'nonce-{nonce}'; style-src 'self' 'nonce-{nonce}'; "
            f"img-src 'self' data: blob:; media-src 'self' blob: data:; connect-src 'self'{(' ' + extra_connect) if extra_connect else ''}; "
            "worker-src 'self' blob:; manifest-src 'self'; "
            f"object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'{(' ' + extra_form) if extra_form else ''}")


def static_headers(nonce: str, extra_form: str = "", extra_connect: str = "") -> dict[str, str]:
    return {"Content-Security-Policy": csp(nonce, extra_form, extra_connect),
            "Strict-Transport-Security": "max-age=63072000; includeSubDomains",
            "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Permissions-Policy": PERMISSIONS, "Cross-Origin-Opener-Policy": "same-origin"}


class SecurityHeaders:
    """Adds the headers to every HTTP response (WebSocket upgrades pass). The nonce of the response is in `scope["state"]["csp_nonce"]`
    (`request.state.csp_nonce`) for the route to put on its inline <script> / <style>. `extra_form`: extra form-action origins."""

    def __init__(self, app, extra_form: str = "") -> None:
        self.app, self.extra_form = app, extra_form

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        nonce = secrets.token_urlsafe(18)
        scope.setdefault("state", {})["csp_nonce"] = nonce

        async def send_h(message) -> None:
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                hdrs = static_headers(nonce, (self.extra_form + " " + scope["state"].get("form_action", "")).strip(),      # a route may add one origin
                                      scope["state"].get("connect_src", ""))
                for k, v in hdrs.items():
                    h[k] = v
            await send(message)
        await self.app(scope, receive, send_h)


_TAG = re.compile(r"<(script|style)(?=[\s>])(?![^>]*\bnonce=)", re.IGNORECASE)


def add_nonce(html: str, nonce: str) -> str:
    """Put `nonce` on every inline <script> and <style> tag of a page (tags that have one are left alone)."""
    return _TAG.sub(lambda m: f'<{m.group(1)} nonce="{nonce}"', html)
