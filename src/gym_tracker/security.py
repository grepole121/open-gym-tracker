"""Host-header DNS-rebinding guard, stateless signed-cookie/Bearer auth, CSRF, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import secrets
import threading
import time
from collections import deque
from typing import Any
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import Response

AUTH_COOKIE_NAME = "gym_tracker_session"
_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})
_LAN_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale / CGNAT LAN overlays
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOGIN_WINDOW_S = 60.0
_LOGIN_MAX_FAILURES = 10
_MAX_TRACKED_IPS = 1024


def json_error(status_code: int, detail: str, *, headers: dict[str, str] | None = None) -> Response:
    return Response(
        content=json.dumps({"detail": detail}),
        status_code=status_code,
        media_type="application/json",
        headers=headers,
    )


def host_without_port(raw_host: str) -> str:
    h = raw_host.strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else h
    return h.split(":", 1)[0]


def is_allowed_host(
    raw_host: str,
    *,
    allow_lan: bool,
    extra_hosts: frozenset[str] = frozenset(),
    allow_testserver: bool = False,
) -> bool:
    """Block DNS-rebinding attacks even when ``--allow-unauthenticated`` is used."""
    host = host_without_port(raw_host)
    if not host:
        return False
    if host in _LOCAL_HOSTNAMES or host in extra_hosts:
        return True
    if allow_testserver and host == "testserver":
        return True
    if allow_lan:
        if host.endswith(".local") or host.endswith(".lan"):
            return True
        try:
            ip = ipaddress.ip_address(host)
            return any(ip in net for net in _LAN_NETWORKS)
        except ValueError:
            return False
    return False


def origin_matches_host(request: Request) -> bool:
    """Reject cross-site writes when Origin or Referer disagrees with Host."""
    host = (request.headers.get("host") or "").strip().lower()
    if not host:
        return False
    origin = request.headers.get("origin")
    if origin:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        return bool(parsed.netloc) and parsed.netloc.lower() == host
    referer = request.headers.get("referer")
    if referer:
        try:
            parsed = urlsplit(referer)
        except ValueError:
            return False
        return bool(parsed.netloc) and parsed.netloc.lower() == host
    return True


def mount_relative_path(request: Request) -> str:
    raw = request.url.path
    root = str(request.scope.get("root_path") or "").rstrip("/")
    if root and raw.startswith(root) and (len(raw) == len(root) or raw[len(root)] == "/"):
        return raw[len(root) :] or "/"
    return raw


class AuthManager:
    """Stateless HMAC-signed HttpOnly session cookies with immediate logout revocation & rate limit."""

    def __init__(self, auth_token: str | None, *, trust_proxy_headers: bool = False) -> None:
        self.token = auth_token or None
        self.trust_proxy_headers = bool(trust_proxy_headers)
        # Per-process salt guarantees logged-out cookies can never revive after a restart.
        self._signing_key = (
            hmac.new(self.token.encode("utf-8"), secrets.token_bytes(32), hashlib.sha256).digest()
            if self.token
            else b""
        )
        self._lock = threading.Lock()
        self._revoked_tokens: dict[str, None] = {}
        self._failures: dict[str, deque[float]] = {}

    def _sign(self, nonce: str) -> str:
        assert self.token is not None
        mac = hmac.new(self._signing_key, f"ogt-v1:{nonce}".encode(), hashlib.sha256).hexdigest()
        return f"{nonce}.{mac}"

    def issue_cookie(self) -> str:
        return self._sign(secrets.token_urlsafe(18))

    def valid_cookie(self, value: str | None) -> bool:
        if not self.token or not value or "." not in value:
            return False
        with self._lock:
            if value in self._revoked_tokens:
                return False
        nonce, _, _sig = value.partition(".")
        if not nonce:
            return False
        return hmac.compare_digest(value.encode("utf-8"), self._sign(nonce).encode("utf-8"))

    def revoke_cookie(self, value: str | None) -> None:
        if not value:
            return
        with self._lock:
            if len(self._revoked_tokens) >= 1024:
                self._revoked_tokens.pop(next(iter(self._revoked_tokens)), None)
            self._revoked_tokens[value] = None

    def check_token(self, candidate: str) -> bool:
        return bool(self.token) and hmac.compare_digest(
            candidate.encode("utf-8"), self.token.encode("utf-8")
        )

    def is_rate_limited(self, client_ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            bucket = self._failures.get(client_ip)
            if not bucket:
                return False
            while bucket and (now - bucket[0]) > _LOGIN_WINDOW_S:
                bucket.popleft()
            if not bucket:
                self._failures.pop(client_ip, None)
                return False
            return len(bucket) >= _LOGIN_MAX_FAILURES

    def record_failure(self, client_ip: str) -> None:
        now = time.monotonic()
        with self._lock:
            if client_ip not in self._failures and len(self._failures) >= _MAX_TRACKED_IPS:
                # Evict oldest entry so failures dict stays bounded in memory.
                oldest = next(iter(self._failures))
                self._failures.pop(oldest, None)
            bucket = self._failures.setdefault(client_ip, deque())
            while bucket and (now - bucket[0]) > _LOGIN_WINDOW_S:
                bucket.popleft()
            bucket.append(now)

    def clear_failures(self, client_ip: str) -> None:
        with self._lock:
            self._failures.pop(client_ip, None)

    def cookie_kwargs(self, request: Request) -> dict[str, Any]:
        is_https = request.url.scheme == "https"
        if not is_https and self.trust_proxy_headers:
            xfp = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
            is_https = xfp == "https"
        return {
            "key": AUTH_COOKIE_NAME,
            "httponly": True,
            "samesite": "strict",
            "secure": is_https,
            "path": "/",
        }


def apply_security_headers(response: Response, *, path: str) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store, private")
    return response


def authorize_request(
    request: Request,
    *,
    auth: AuthManager,
    allow_lan_hosts: bool,
    extra_hosts: frozenset[str],
    allow_testserver: bool,
) -> Response | None:
    """Validate Host, CSRF, and Bearer/cookie auth; return an error Response or None if allowed."""
    path = mount_relative_path(request)
    host_hdr = request.headers.get("host") or ""
    if not host_without_port(host_hdr):
        return json_error(403, "Invalid Host header")
    if not auth.token:
        if not is_allowed_host(
            host_hdr,
            allow_lan=allow_lan_hosts,
            extra_hosts=extra_hosts,
            allow_testserver=allow_testserver,
        ):
            return json_error(403, "Invalid Host header")
    elif extra_hosts and not is_allowed_host(
        host_hdr,
        allow_lan=True,
        extra_hosts=extra_hosts,
        allow_testserver=allow_testserver,
    ):
        return json_error(403, "Invalid Host header")

    if request.method not in _SAFE_METHODS and not origin_matches_host(request):
        return json_error(403, "Cross-site request blocked")

    raw_cl = request.headers.get("content-length")
    if raw_cl is not None:
        try:
            if int(raw_cl) < 0:
                raise ValueError
        except ValueError:
            return json_error(400, "Invalid Content-Length header")

    if not auth.token or not path.startswith("/api/"):
        return None
    if path in ("/api/auth/login", "/api/auth/status"):
        return None

    # Allow Bearer auth on every API route including /api/auth/logout.
    hdr = request.headers.get("authorization") or ""
    if hdr.lower().startswith("bearer "):
        if auth.check_token(hdr[7:].strip()):
            return None
        return json_error(401, "Unauthorized")

    cookie_val = request.cookies.get(AUTH_COOKIE_NAME)
    if path == "/api/auth/logout":
        if cookie_val and request.method not in _SAFE_METHODS:
            if not (request.headers.get("origin") or request.headers.get("referer")):
                return json_error(403, "Missing Origin header for logout")
        return None

    if auth.valid_cookie(cookie_val):
        if request.method not in _SAFE_METHODS and not (
            request.headers.get("origin") or request.headers.get("referer")
        ):
            return json_error(403, "Missing Origin header for cookie-authenticated write")
        request.state.session_cookie = cookie_val
        return None
    return json_error(401, "Unauthorized")
