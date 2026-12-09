"""Snapshot capture/restore, named checkpoints, partial rollbacks, and disk export/import."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_sandbox_mod = _loader.load_locate_module("patching/state/sandbox.py")

_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
_is_unreferenced_new_artifact = _sandbox_mod.is_unreferenced_new_artifact


def capture_snapshot(state: Any) -> dict:
    with state._lock:
        root = state.root.resolve()
        files = {}
        for rel in state.originals:
            fpath = root / rel
            if fpath.is_file():
                files[rel] = (fpath.read_bytes(), fpath.stat().st_mode)
            else:
                files[rel] = None
        return {
            "files": files,
            "originals": dict(state.originals),
            "existing_test_failures": [dict(x) for x in state._existing_test_failures],
            "last_test_failure": dict(state._last_test_failure_info),
            "executed_test_targets": [dict(x) for x in state._executed_test_targets],
        }


def maybe_capture_compiling_snapshot(state: Any) -> None:
    with state._lock:
        selected = state.changed_paths()
        if not selected:
            return
        root = state.root.resolve()
        for p_obj in selected:
            if state.originals.get(p_obj) is None and _is_unreferenced_new_artifact(state, p_obj):
                return
            fpath = root / p_obj
            if p_obj.suffix == ".rs" and fpath.is_file():
                cur_c = fpath.read_text(encoding="utf-8", errors="replace")
                orig_raw = state.originals.get(p_obj)
                if "dbg!(" in cur_c and (
                    not orig_raw or orig_raw[0] is None or "dbg!(" not in orig_raw[0].decode("utf-8", errors="replace")
                ):
                    return
        state._last_compiling_prod_snapshot = state._capture_snapshot()


def restore_snapshot(state: Any, snap: dict) -> None:
    with state._lock:
        root = state.root.resolve()
        for rel in list(state.originals):
            if rel not in snap["originals"]:
                orig = state.originals[rel]
                fpath = root / rel
                if orig is None:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                else:
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_bytes(orig[0])
                    fpath.chmod(orig[1])
        for rel, data in snap["files"].items():
            fpath = root / rel
            if data is None:
                if fpath.is_file() or fpath.is_symlink():
                    fpath.unlink()
            else:
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_bytes(data[0])
                fpath.chmod(data[1])
            _touch_crate_entry_mtime(root, rel)

        state.originals = dict(snap["originals"])
        state._existing_test_failures = [dict(x) for x in snap.get("existing_test_failures", [])]
        state._last_test_failure_info = dict(snap.get("last_test_failure", {}))
        state._executed_test_targets = [dict(x) for x in snap.get("executed_test_targets", [])]
        state._passed_suites.clear()
        state._revision += 1
        if hasattr(state, "_file_revisions"):
            touched_rels = set(state.originals.keys()) | set(snap["files"].keys())
            for rel_p in touched_rels:
                norm_p = _sandbox_mod._normalize_rel_path(rel_p)
                if norm_p:
                    state._file_revisions[norm_p] = state._file_revisions.get(norm_p, 0) + 1
        state._consecutive_edit_failures.clear()
        state._last_submit_error = ""
        state.patch = ""


def save_checkpoint(state: Any, name: str = "default") -> str:
    with state._lock:
        clean_name = name.strip() or "default"
        snap = state._capture_snapshot()
        state._checkpoints[clean_name] = snap
        changed = [p.as_posix() for p in state.changed_paths()]
        return f"Saved checkpoint '{clean_name}' ({len(changed)} changed file(s))."


def restore_checkpoint(state: Any, name: str = "default") -> str:
    with state._lock:
        clean_name = name.strip() or "default"
        if clean_name not in state._checkpoints:
            available = sorted(state._checkpoints)
            raise ValueError(f"Unknown checkpoint '{clean_name}'. Available: {available or 'none'}")
        snap = state._checkpoints[clean_name]
        recovery_name = None
        if state._restore_would_drop_last_substantive_change(snap):
            recovery_name = f"__recovery_before_restore_{clean_name}_{state._revision}"
            state._checkpoints[recovery_name] = state._capture_snapshot()
        state._restore_snapshot(snap)
        changed = [p.as_posix() for p in state.changed_paths()]
        message = f"Restored checkpoint '{clean_name}' ({len(changed)} changed file(s))."
        if recovery_name:
            message += (
                f" Preserved the prior working copy as checkpoint '{recovery_name}' "
                "because this restore removed its last substantive change."
            )
        return message


def restore_partial_snapshot(state: Any, baseline: dict, paths) -> None:
    """Restore only a failed repair unit's files; clear stale test execution records."""
    with state._lock:
        snap = state._capture_snapshot()
        affected = {Path(p) for p in paths}
        for path in affected:
            snap["files"][path] = baseline["files"].get(path, state.originals.get(path))
        snap["executed_test_targets"] = []
        state._restore_snapshot(snap)


def list_checkpoints(state: Any) -> str:
    with state._lock:
        if not state._checkpoints:
            return "No checkpoints saved."
        rows = [
            {
                "name": cname,
                "files": sorted(p.as_posix() for p in snap["files"]),
            }
            for cname, snap in state._checkpoints.items()
        ]
        return json.dumps(rows, ensure_ascii=False)


def dump_checkpoint_dir(state: Any, target_dir: Path | str, snap: dict | None = None) -> dict:
    """Export working copy overlay and checkpoint metadata to an inspectable directory."""
    with state._lock:
        target_dir = Path(target_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        files_dir = target_dir / "files"
        orig_dir = target_dir / "originals"
        files_dir.mkdir(parents=True, exist_ok=True)
        orig_dir.mkdir(parents=True, exist_ok=True)

        if snap is None:
            snap = state._capture_snapshot()

        files_meta = []
        for rel, data in snap["files"].items():
            if data is None:
                files_meta.append({"path": rel.as_posix(), "exists": False, "mode": None})
            else:
                dest = files_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data[0])
                files_meta.append({"path": rel.as_posix(), "exists": True, "mode": data[1]})

        orig_meta = []
        for rel, orig in snap["originals"].items():
            if orig is None:
                orig_meta.append({"path": rel.as_posix(), "exists": False, "mode": None, "mtime_ns": None})
            else:
                dest = orig_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(orig[0])
                mtime_ns = orig[2] if len(orig) > 2 else None
                orig_meta.append({"path": rel.as_posix(), "exists": True, "mode": orig[1], "mtime_ns": mtime_ns})

        meta = {
            "format_version": 1,
            "files": files_meta,
            "originals": orig_meta,
            "existing_test_failures": snap.get("existing_test_failures", []),
            "last_test_failure": snap.get("last_test_failure", {}),
            "executed_test_targets": snap.get("executed_test_targets", []),
        }
        (target_dir / "state.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return meta


def load_checkpoint_dir(state: Any, source_dir: Path | str) -> dict:
    """Load working copy overlay and restore PatchState from an exported checkpoint directory."""
    with state._lock:
        source_dir = Path(source_dir).resolve()
        state_json = source_dir / "state.json"
        if not state_json.is_file():
            raise FileNotFoundError(f"Missing state.json in {source_dir}")
        meta = json.loads(state_json.read_text(encoding="utf-8"))
        files_dir = source_dir / "files"
        orig_dir = source_dir / "originals"

        files_dict = {}
        for item in meta.get("files", []):
            rel = Path(item["path"])
            if item["exists"]:
                src_f = files_dir / rel
                files_dict[rel] = (src_f.read_bytes(), item["mode"])
            else:
                files_dict[rel] = None

        orig_dict = {}
        for item in meta.get("originals", []):
            rel = Path(item["path"])
            if item["exists"]:
                src_f = orig_dir / rel
                mtime = item.get("mtime_ns")
                entry = (src_f.read_bytes(), item["mode"]) if mtime is None else (src_f.read_bytes(), item["mode"], mtime)
                orig_dict[rel] = entry
            else:
                orig_dict[rel] = None

        snap = {
            "files": files_dict,
            "originals": orig_dict,
            "existing_test_failures": meta.get("existing_test_failures", []),
            "last_test_failure": meta.get("last_test_failure", {}),
            "executed_test_targets": meta.get("executed_test_targets", []),
        }
        state._restore_snapshot(snap)
        return snap
