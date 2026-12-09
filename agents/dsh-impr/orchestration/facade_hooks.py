"""Dynamic hook dispatch so tests monkeypatching multi_agent or submodule layers intercept calls."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import functools
from typing import Any, Iterable

_CURRENT_FACADE: ContextVar[dict[str, Any] | None] = ContextVar("_DSH_IMPR_FACADE", default=None)
_ACTIVE_OVERRIDES: ContextVar[frozenset[int]] = ContextVar("_DSH_IMPR_ACTIVE_OVERRIDES", default=frozenset())

_DEFAULT_FACADE: dict[str, Any] = {}
_FACADE_ORIGINALS: deque[tuple[dict[str, Any], dict[str, Any]]] = deque(maxlen=8)
_LAYER_ORIGINALS: list[tuple[dict[str, Any], dict[str, Any]]] = []


def _snapshot_namespace_originals(ns: dict[str, Any], names: Iterable[str] | None = None) -> dict[str, Any]:
    keys = names if names is not None else ns.keys()
    return {k: ns[k] for k in keys if k in ns}


def _find_facade_originals(ns: dict[str, Any] | None) -> dict[str, Any] | None:
    if ns is None:
        return None
    for cand_ns, origs in _FACADE_ORIGINALS:
        if cand_ns is ns:
            return origs
    return None


def register_default_facade(ns: dict[str, Any]) -> None:
    """Register the facade module namespace and snapshot its unpatched export bindings."""
    global _DEFAULT_FACADE
    _DEFAULT_FACADE = ns
    snap = _snapshot_namespace_originals(ns)
    for idx, (cand_ns, _) in enumerate(_FACADE_ORIGINALS):
        if cand_ns is ns:
            del _FACADE_ORIGINALS[idx]
            break
    _FACADE_ORIGINALS.append((ns, snap))


def register_layer(ns: dict[str, Any], names: Iterable[str]) -> None:
    """Register a submodule namespace and its unpatched hookable callables."""
    snap = _snapshot_namespace_originals(ns, names)
    for idx, (layer_ns, layer_origs) in enumerate(_LAYER_ORIGINALS):
        if layer_ns is ns:
            layer_origs.update(snap)
            _LAYER_ORIGINALS[idx] = (layer_ns, layer_origs)
            return
    _LAYER_ORIGINALS.append((ns, snap))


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


def _invoke_override(override_fn: Any, *args: Any, **kwargs: Any) -> Any:
    active = _ACTIVE_OVERRIDES.get()
    token = _ACTIVE_OVERRIDES.set(active | {id(override_fn)})
    try:
        return override_fn(*args, **kwargs)
    finally:
        _ACTIVE_OVERRIDES.reset(token)


def call_hook(name: str, default_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a monkeypatched override from the active facade or registered submodule layers."""
    active_ids = _ACTIVE_OVERRIDES.get()
    ns = _CURRENT_FACADE.get() or _DEFAULT_FACADE
    if isinstance(ns, dict):
        fn = ns.get(name)
        origs = _find_facade_originals(ns)
        if fn is not None and id(fn) not in active_ids:
            if origs is not None:
                if name not in origs or fn is not origs[name]:
                    return _invoke_override(fn, *args, **kwargs)
            elif getattr(fn, "_locate_raw_impl", None) is not default_fn and fn is not default_fn:
                return _invoke_override(fn, *args, **kwargs)

    for layer_ns, layer_origs in reversed(_LAYER_ORIGINALS):
        if name in layer_ns and name in layer_origs:
            fn = layer_ns[name]
            if fn is not layer_origs[name] and fn is not None and id(fn) not in active_ids:
                return _invoke_override(fn, *args, **kwargs)

    return default_fn(*args, **kwargs)
