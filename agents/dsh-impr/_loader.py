"""Idempotent sibling module loader for agents/locate."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

LOCATE_DIR = Path(__file__).resolve().parent
_NAMESPACE_ROOT = "_dsh_impr_internal"


def _ensure_package(pkg_name: str, pkg_dir: Path) -> None:
    if pkg_name in sys.modules:
        return
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg


def load_locate_module(rel_path: str):
    """Load a module relative to agents/locate once and cache it in sys.modules."""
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

    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load locate module: {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module
