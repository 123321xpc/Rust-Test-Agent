"""Dynamic hook dispatch so tests monkeypatching the multi_agent facade intercept submodule calls."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
from typing import Any

_CURRENT_FACADE: ContextVar[dict[str, Any] | None] = ContextVar("_DSH_IMPR_FACADE", default=None)
_DEFAULT_FACADE: dict[str, Any] = {}


def register_default_facade(ns: dict[str, Any]) -> None:
    """Register the facade module namespace as the fallback hook table."""
    global _DEFAULT_FACADE
    _DEFAULT_FACADE = ns


@contextmanager
def use_facade(ns: dict[str, Any]):
    """Bind a facade namespace for the current execution context."""
    token = _CURRENT_FACADE.set(ns)
    try:
        yield
    finally:
        _CURRENT_FACADE.reset(token)


def wrap_facade_fn(facade_ns: dict[str, Any], fn: Any) -> Any:
    """Wrap a function exported on the facade so direct calls bind facade_ns."""
    if not callable(fn) or isinstance(fn, type):
        return fn

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with use_facade(facade_ns):
            return fn(*args, **kwargs)

    _wrapped._locate_raw_impl = fn
    return _wrapped


def call_hook(name: str, default_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a monkeypatched override from the active facade when present."""
    ns = _CURRENT_FACADE.get() or _DEFAULT_FACADE
    fn = ns.get(name) if isinstance(ns, dict) else None
    if fn is not None and getattr(fn, "_locate_raw_impl", None) is not default_fn:
        return fn(*args, **kwargs)
    return default_fn(*args, **kwargs)
