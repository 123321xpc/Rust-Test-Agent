"""Idempotent sibling and shared module loader for agents/dsh-impr."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

LOCATE_DIR = Path(__file__).resolve().parent
SHARED_DIR = LOCATE_DIR.parent / "shared"
_NAMESPACE_ROOT = "_dsh_impr_internal"
_SHARED_NAMESPACE_ROOT = "_dsh_impr_shared"
_LOADER_KEY = "_dsh_impr_loader"

def get_loader():
    """Return the singleton loader module."""
    existing = sys.modules.get(_LOADER_KEY)
    if existing is not None:
        return existing
    cur = sys.modules.get(__name__)
    if cur is None:
        cur = types.ModuleType(_LOADER_KEY)
        cur.__dict__.update(globals())
    sys.modules[_LOADER_KEY] = cur
    return cur


if sys.modules.get(__name__) is not None:
    sys.modules.setdefault(_LOADER_KEY, sys.modules[__name__])


def _ensure_package(pkg_name: str, pkg_dir: Path) -> None:
    if pkg_name in sys.modules:
        return
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg


def _load_file_cached(mod_name: str, target: Path) -> types.ModuleType:
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def load_locate_module(rel_path: str) -> types.ModuleType:
    """Load a module relative to agents/dsh-impr once and cache it in sys.modules."""
    get_loader()
    norm = str(rel_path).replace("\\", "/").lstrip("./")
    if not norm.endswith(".py"):
        norm = f"{norm}.py"
    target = (LOCATE_DIR / norm).resolve()
    parts = norm[:-3].split("/")
    mod_name = ".".join([_NAMESPACE_ROOT, *parts])
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing

    _ensure_package(_NAMESPACE_ROOT, LOCATE_DIR)
    cur_dir = LOCATE_DIR
    cur_pkg = _NAMESPACE_ROOT
    for segment in parts[:-1]:
        cur_dir = cur_dir / segment
        cur_pkg = f"{cur_pkg}.{segment}"
        _ensure_package(cur_pkg, cur_dir)

    return _load_file_cached(mod_name, target)


def load_shared_module(filename: str) -> types.ModuleType:
    """Load a module from agents/shared once and cache it in sys.modules."""
    norm = str(filename).replace("\\", "/").lstrip("./")
    if not norm.endswith(".py"):
        norm = f"{norm}.py"
    target = (SHARED_DIR / norm).resolve()
    stem = norm[:-3].replace("/", ".")
    _ensure_package(_SHARED_NAMESPACE_ROOT, SHARED_DIR)
    return _load_file_cached(f"{_SHARED_NAMESPACE_ROOT}.{stem}", target)


def export_shared_module(filename: str, target_globals: dict[str, Any]) -> types.ModuleType:
    """Populate target_globals with symbols from a cached agents/shared module."""
    mod = load_shared_module(filename)
    for name, value in vars(mod).items():
        if not (name.startswith("__") and name.endswith("__")):
            target_globals[name] = value
    return mod
