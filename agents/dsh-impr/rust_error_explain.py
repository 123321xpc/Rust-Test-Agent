"""Shared module loader for rust_error_explain.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_loader.export_shared_module("rust_error_explain.py", globals())
