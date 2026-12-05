"""Direct-first HTTP transport helper with sticky fallback to a local HTTP proxy."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from pathlib import Path
from typing import Callable

import httpx

DEFAULT_DIRECT_CONNECT_TIMEOUT = 10.0
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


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
    """Return the fallback proxy URL when direct mode is active, else None."""
    if any(os.environ.get(name, "").strip() for name in _PROXY_ENV_VARS):
        return None
    raw = os.environ.get("RUSTBENCH_FALLBACK_PROXY", "") if explicit_proxy is None else explicit_proxy
    proxy = raw.strip()
    return proxy or None


def is_loopback_request(request: httpx.Request) -> bool:
    """Return True when the target host is loopback and should never hit a remote proxy."""
    host = (request.url.host or "").strip("[]").lower()
    return host in _LOOPBACK_HOSTS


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
    """Try direct transport first; on TransportError switch stickily to fallback_proxy."""

    def __init__(
        self,
        *,
        fallback_proxy: str | None = None,
        follow_redirects: bool = True,
        timeout: httpx.Timeout | float | None = 180.0,
        direct_connect_timeout: float = DEFAULT_DIRECT_CONNECT_TIMEOUT,
        on_fallback: Callable[[str, BaseException], None] | None = None,
        proxy_client_factory: Callable[..., httpx.Client] = httpx.Client,
    ):
        self.fallback_proxy = resolve_fallback_proxy(fallback_proxy)
        self.follow_redirects = follow_redirects
        self.timeout = timeout
        self.direct_connect_timeout = float(direct_connect_timeout)
        self.on_fallback = on_fallback
        self._proxy_client_factory = proxy_client_factory
        self._lock = threading.Lock()
        self._use_proxy = False
        self._proxy_client: httpx.Client | None = None

    @property
    def active_proxy(self) -> str | None:
        with self._lock:
            return self.fallback_proxy if self._use_proxy else None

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
        if self.fallback_proxy is None or is_loopback_request(request):
            return direct_send(request, **kwargs)

        request.read()
        with self._lock:
            use_proxy = self._use_proxy
            proxy_client = self._get_or_create_proxy_client_locked() if use_proxy else None

        if use_proxy and proxy_client is not None:
            return proxy_client.send(request, **kwargs)

        had_timeout, previous = _with_connect_cap(request, self.direct_connect_timeout)
        try:
            try:
                return direct_send(request, **kwargs)
            finally:
                _restore_timeout(request, had_timeout, previous)
        except httpx.TransportError as exc:
            with self._lock:
                first_switch = not self._use_proxy
                self._use_proxy = True
                proxy_client = self._get_or_create_proxy_client_locked()
            if first_switch and self.on_fallback is not None:
                self.on_fallback(self.fallback_proxy, exc)
            return proxy_client.send(request, **kwargs)

    def close(self) -> None:
        with self._lock:
            client = self._proxy_client
            self._proxy_client = None
        if client is not None:
            client.close()
