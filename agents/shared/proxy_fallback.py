"""Proxy-first HTTP transport helper with sticky fallback to direct transport."""

from __future__ import annotations

import importlib.util
import ipaddress
import os
import socket
import sys
import threading
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import httpx

DEFAULT_FALLBACK_PROXY = "http://127.0.0.1:11322"
DEFAULT_PROXY_CONNECT_TIMEOUT = 10.0
DEFAULT_DIRECT_CONNECT_TIMEOUT = DEFAULT_PROXY_CONNECT_TIMEOUT
DEFAULT_LLM_TIMEOUT = 180.0
DEFAULT_PRIVATE_LLM_TIMEOUT = 600.0
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")


def load_proxy_fallback_module(search_roots: tuple[Path, ...] = ()):
    """Load this module cleanly regardless of package layout or exec() shims."""
    if __name__ in sys.modules:
        return sys.modules[__name__]
    for root in search_roots:
        candidate = root / "proxy_fallback.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("shared_proxy_fallback", candidate)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["shared_proxy_fallback"] = mod
                spec.loader.exec_module(mod)
                return mod
    raise ImportError("Cannot locate agents/shared/proxy_fallback.py")


def resolve_fallback_proxy(explicit_proxy: str | None = None) -> str | None:
    """Return the configured fallback-capable proxy URL unless overridden by a different env proxy."""
    raw = os.environ.get("RUSTBENCH_FALLBACK_PROXY", "") if explicit_proxy is None else explicit_proxy
    proxy = raw.strip()
    if not proxy:
        return None
    normalized = proxy.rstrip("/")
    for name in _PROXY_ENV_VARS:
        val = os.environ.get(name, "").strip()
        if val and val.rstrip("/") != normalized:
            return None
    return proxy


def probe_http_proxy(proxy_url: str | None, *, timeout: float = 2.0) -> bool:
    """Return True if a local/HTTP proxy endpoint accepts a TCP connection within timeout."""
    raw = (proxy_url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_loopback_request(request: httpx.Request) -> bool:
    """Return True when the target host is loopback and should never hit a remote proxy."""
    host = (request.url.host or "").strip("[]").lower()
    return host in _LOOPBACK_HOSTS


def is_private_or_local_host(host: str | None) -> bool:
    """Return True for loopback, RFC1918/link-local/ULA IPs, and internal hostnames."""
    raw = (host or "").strip().strip("[]").rstrip(".").lower()
    if not raw:
        return False
    if raw in _LOOPBACK_HOSTS or raw == "host.docker.internal" or raw.endswith(_PRIVATE_HOST_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return "." not in raw
    return ip.is_loopback or ip.is_private or ip.is_link_local


def is_private_or_local_url(url: str | None) -> bool:
    """Return True when a URL targets a local or private-network endpoint."""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    return is_private_or_local_host(parsed.hostname)


def resolve_llm_timeout(
    base_url: str | None = None,
    *,
    default_timeout: float = DEFAULT_LLM_TIMEOUT,
    private_timeout: float = DEFAULT_PRIVATE_LLM_TIMEOUT,
) -> float:
    """Use 600s timeout for local/private model endpoints while keeping 180s for public APIs."""
    target = base_url if base_url is not None else os.environ.get("BASE_URL")
    if is_private_or_local_url(target):
        return max(float(default_timeout), float(private_timeout))
    return float(default_timeout)


def _with_private_timeout_floor(
    request: httpx.Request,
    private_timeout: float | None,
    *,
    default_timeout: float = DEFAULT_LLM_TIMEOUT,
):
    """Raise read/write/pool timeouts for local/private requests unless a shorter test timeout was set."""
    had_timeout = "timeout" in request.extensions
    previous = request.extensions.get("timeout")
    if private_timeout is None or not is_private_or_local_host(request.url.host):
        return False, had_timeout, previous
    floor = float(private_timeout)
    if isinstance(previous, dict):
        base = dict(previous)
        changed = False
        for key in ("read", "write", "pool"):
            val = base.get(key)
            if val is None and key not in base:
                base[key] = floor
                changed = True
            elif isinstance(val, (int, float)) and not isinstance(val, bool) and val >= default_timeout and val < floor:
                base[key] = floor
                changed = True
        if not changed:
            return False, had_timeout, previous
        request.extensions["timeout"] = base
        return True, had_timeout, previous
    if previous is None and not had_timeout:
        request.extensions["timeout"] = {
            "connect": float(default_timeout),
            "read": floor,
            "write": floor,
            "pool": floor,
        }
        return True, had_timeout, previous
    return False, had_timeout, previous


def _with_connect_cap(request: httpx.Request, connect_limit: float):
    """Return a context-restorable copy of request timeout extensions with connect capped."""
    had_timeout = "timeout" in request.extensions
    previous = request.extensions.get("timeout")
    base = dict(previous) if isinstance(previous, dict) else {}
    orig_connect = base.get("connect")
    base["connect"] = connect_limit if orig_connect is None else min(float(orig_connect), connect_limit)
    request.extensions["timeout"] = base
    return had_timeout, previous


def _restore_timeout(request: httpx.Request, had_timeout: bool, previous: object) -> None:
    if had_timeout:
        request.extensions["timeout"] = previous
    else:
        request.extensions.pop("timeout", None)


class ProxyFallbackHelper:
    """Try configured proxy first; on TransportError switch stickily to direct transport."""

    def __init__(
        self,
        *,
        fallback_proxy: str | None = None,
        follow_redirects: bool = True,
        timeout: httpx.Timeout | float | None = None,
        private_timeout: float | None = DEFAULT_PRIVATE_LLM_TIMEOUT,
        direct_connect_timeout: float = DEFAULT_DIRECT_CONNECT_TIMEOUT,
        proxy_connect_timeout: float | None = None,
        on_fallback: Callable[[str, BaseException], None] | None = None,
        proxy_client_factory: Callable[..., httpx.Client] = httpx.Client,
    ):
        self.fallback_proxy = resolve_fallback_proxy(fallback_proxy)
        self.follow_redirects = follow_redirects
        self.timeout = resolve_llm_timeout() if timeout is None else timeout
        self.private_timeout = None if private_timeout is None else float(private_timeout)
        self.proxy_connect_timeout = float(
            direct_connect_timeout if proxy_connect_timeout is None else proxy_connect_timeout
        )
        self.direct_connect_timeout = self.proxy_connect_timeout
        self.on_fallback = on_fallback
        self._proxy_client_factory = proxy_client_factory
        self._lock = threading.Lock()
        self._use_direct = False
        self._proxy_client: httpx.Client | None = None

    @property
    def active_proxy(self) -> str | None:
        with self._lock:
            if self.fallback_proxy is None or self._use_direct:
                return None
            return self.fallback_proxy

    def _get_or_create_proxy_client_locked(self) -> httpx.Client:
        if self._proxy_client is None:
            self._proxy_client = self._proxy_client_factory(
                proxy=self.fallback_proxy,
                timeout=self.timeout,
                follow_redirects=self.follow_redirects,
                trust_env=False,
            )
        return self._proxy_client

    def send(
        self,
        request: httpx.Request,
        direct_send: Callable[..., httpx.Response],
        **kwargs,
    ) -> httpx.Response:
        floor_applied, had_priv_timeout, prev_priv_timeout = _with_private_timeout_floor(
            request, self.private_timeout,
        )
        try:
            if self.fallback_proxy is None or is_loopback_request(request) or is_private_or_local_host(request.url.host):
                return direct_send(request, **kwargs)

            request.read()
            with self._lock:
                use_direct = self._use_direct
                proxy_client = None if use_direct else self._get_or_create_proxy_client_locked()

            if use_direct or proxy_client is None:
                return direct_send(request, **kwargs)

            had_timeout, previous = _with_connect_cap(request, self.proxy_connect_timeout)
            try:
                try:
                    return proxy_client.send(request, **kwargs)
                finally:
                    _restore_timeout(request, had_timeout, previous)
            except httpx.TransportError as exc:
                with self._lock:
                    first_switch = not self._use_direct
                    self._use_direct = True
                if first_switch and self.on_fallback is not None:
                    self.on_fallback(self.fallback_proxy, exc)
                return direct_send(request, **kwargs)
        finally:
            if floor_applied:
                _restore_timeout(request, had_priv_timeout, prev_priv_timeout)

    def close(self) -> None:
        with self._lock:
            client = self._proxy_client
            self._proxy_client = None
        if client is not None:
            client.close()
