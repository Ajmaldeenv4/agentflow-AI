"""Refuses requests that could come from another website or overload the API.

AgentFlow has no login, so it must only be reachable from this machine. That alone doesn't stop a
web page open in the user's browser from calling it, which is what the checks here are for:

- Host: a page using DNS rebinding reaches the API under its own domain name, so only known host
  names are served.
- Origin: browsers send it with cross-site writes and WebSockets, which CORS does not block.
- Size: a body is refused by its declared length, before any of it is read.
"""

from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
POLICY_VIOLATION = 1008  # WebSocket close code


class RequestGuard:
    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: Iterable[str],
        allowed_origins: Iterable[str],
        max_body_bytes: int,
    ) -> None:
        self.app = app
        self.allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self.allowed_origins = frozenset(origin.lower().rstrip("/") for origin in allowed_origins)
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        refusal = self._refusal(scope)
        if refusal is None:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": POLICY_VIOLATION, "reason": refusal[1]})
        else:
            status, reason = refusal
            # Hang up on a body that is too large or endless. Any other is small enough to let the
            # server discard it, and closing early could cost the client this answer.
            headers = {"Connection": "close"} if status in (411, 413) else None
            await JSONResponse({"detail": reason}, status, headers)(scope, receive, send)

    def _refusal(self, scope: Scope) -> tuple[int, str] | None:
        headers = Headers(scope=scope)
        if scope["type"] == "http" and (refusal := self._body_refusal(headers)) is not None:
            return refusal

        host = headers.get("host", "").lower()
        if "*" not in self.allowed_hosts and _hostname(host) not in self.allowed_hosts:
            return 400, "Host not allowed (see ALLOWED_HOSTS)"

        changes_state = scope["type"] == "websocket" or scope["method"] not in SAFE_METHODS
        origin = headers.get("origin")
        if changes_state and origin is not None and not self._trusted(origin.lower(), host):
            return 403, "Origin not allowed (see CORS_ORIGINS)"
        return None

    def _trusted(self, origin: str, host: str) -> bool:
        if origin in self.allowed_origins:
            return True
        scheme, _, netloc = origin.partition("://")
        return scheme in ("http", "https") and netloc == host

    def _body_refusal(self, headers: Headers) -> tuple[int, str] | None:
        if "transfer-encoding" in headers:
            return 411, "A Content-Length is required"
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            return 400, "Invalid Content-Length"
        if length > self.max_body_bytes:
            return 413, f"Request is larger than {self.max_body_bytes // (1024 * 1024)} MB"
        return None


def _hostname(host: str) -> str | None:
    if "@" in host:  # "x@localhost" is not a Host header
        return None
    try:
        return urlsplit(f"//{host}").hostname
    except ValueError:
        return None
