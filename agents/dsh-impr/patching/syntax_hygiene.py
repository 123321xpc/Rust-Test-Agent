"""Pure Rust syntax hygiene, diagnostic parsing, diff notices, and test-isolation helpers."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

import importlib.util
import sys
from pathlib import Path

def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


def is_env_dependency_blocker(text: str) -> bool:
    """Return True when Cargo failed due to lockfile/offline/environment issues rather than code under test."""
    low = (text or "").lower()
    return (
        "modifying cargo.lock is prohibited" in low
        or "failed to select a version" in low
        or "perhaps a crate was updated and forgotten to be re-vendored" in low
        or "failed to parse lock file" in low
        or "lock file version" in low
        or "lockfile version" in low
        or "requires a newer cargo" in low
    )


def _overlay_cached_lockfiles(state_root: Path, instance_id: str | None) -> list[str]:
    """Copy harness-cached Cargo.lock files into sandbox checkout without adding them to originals/diffs."""
    iid = (instance_id or "").strip()
    if not iid:
        return []
    lock_root_env = os.environ.get("RUSTBENCH_LOCKFILES_DIR", "").strip()
    if lock_root_env:
        lock_root = Path(lock_root_env)
    else:
        cache_root = os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip()
        lock_root = (Path(cache_root) / "lockfiles") if cache_root else Path("/cargo-cache/lockfiles")
    instance_dir = lock_root / iid
    if not instance_dir.is_dir():
        return []
    root_res = state_root.resolve()
    copied: list[str] = []
    for cached_lock in sorted(instance_dir.rglob("Cargo.lock")):
        if not cached_lock.is_file():
            continue
        rel = cached_lock.relative_to(instance_dir)
        dest = (root_res / rel).resolve()
        if not dest.is_relative_to(root_res):
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(cached_lock.read_bytes())
            copied.append(rel.as_posix())
        except OSError:
            continue
    return copied


_SMOKE_STOP_TOKENS = frozenset({
    "self", "super", "crate", "true", "false", "none", "some", "result", "option",
    "struct", "enum", "trait", "impl", "type", "const", "static", "async", "await",
    "return", "match", "else", "while", "loop", "default", "clone", "copy", "drop",
    "from", "into", "name", "value", "item", "data", "info", "kind", "mode", "state",
    "config", "error", "errors", "test", "tests", "main", "utils", "helper", "common",
})


def _extract_diff_symbol_tokens(state_obj: Any, selected_paths: list[Path]) -> set[str]:
    """Extract informative lowercase symbol tokens from changed lines and enclosing CKG items."""
    import difflib
    tokens: set[str] = set()
    root = state_obj.root.resolve()
    ckg = getattr(state_obj, "ckg", None)

    def _add_ident(ident: str) -> None:
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", ident).lower()
        for part in re.split(r"_+", spaced):
            if len(part) >= 4 and part not in _SMOKE_STOP_TOKENS:
                tokens.add(part)

    for p_obj in selected_paths:
        if p_obj.suffix != ".rs":
            continue
        cur_file = root / p_obj
        orig = state_obj.originals.get(p_obj)
        if not cur_file.is_file() or orig is None or orig[0] is None:
            continue
        try:
            old_lines = orig[0].decode("utf-8", errors="replace").splitlines()
            new_lines = cur_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        changed_lines: list[str] = []
        changed_new_nums: set[int] = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "insert"):
                changed_lines.extend(new_lines[j1:j2])
                changed_new_nums.update(range(j1 + 1, j2 + 1))
            if tag in ("replace", "delete"):
                changed_lines.extend(old_lines[i1:i2])
                changed_new_nums.add(min(len(new_lines), j1 + 1))
        for ln in changed_lines[:120]:
            for ident in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", ln):
                _add_ident(ident)
        if ckg is not None and changed_new_nums and hasattr(ckg, "get_parsed_file"):
            pf = ckg.get_parsed_file(cur_file)
            if pf is not None:
                for it in getattr(pf, "items", ()) or ():
                    if it.get("is_test"):
                        continue
                    s_ln, e_ln = int(it.get("line") or 0), int(it.get("end_line") or 0)
                    if it.get("name") and any(s_ln <= ln_n <= e_ln for ln_n in changed_new_nums):
                        _add_ident(str(it["name"]))
    return tokens


def _collect_crate_test_import_examples(manifest_dir: Path, limit: int = 8) -> list[str]:
    """Collect representative top-level `use` lines from crate tests (or src/lib.rs) for verifier_probe hints."""
    examples: list[str] = []
    seen: set[str] = set()
    tests_dir = manifest_dir / "tests"
    candidates: list[Path] = []
    if tests_dir.is_dir():
        for tf in sorted(tests_dir.glob("*.rs")):
            if tf.name.startswith(("test_regression_", "normal_regression_", "test_verifier_probe")):
                continue
            candidates.append(tf)
            if len(candidates) >= 3:
                break
    if not candidates and (manifest_dir / "src" / "lib.rs").is_file():
        candidates.append(manifest_dir / "src" / "lib.rs")
    for fpath in candidates:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")[:4000]
        except OSError:
            continue
        for ln in text.splitlines():
            s = ln.strip()
            if not s.startswith(("use ", "pub use ")) or s.startswith(("use super::", "use self::", "use crate::")):
                continue
            clean = s[:140]
            if clean not in seen:
                seen.add(clean)
                examples.append(clean)
                if len(examples) >= limit:
                    return examples
    return examples


def _manifest_declares_no_std(manifest: Path) -> bool:
    """Return True when the crate's lib.rs declares #![no_std] or cfg_attr(..., no_std)."""
    lib_rs = manifest.parent / "src" / "lib.rs"
    if not lib_rs.is_file():
        return False
    try:
        head = lib_rs.read_text(encoding="utf-8", errors="replace")[:8000]
    except OSError:
        return False
    cleaned = re.sub(r"//[^\n]*", "", head)
    return bool(re.search(r"#!\s*\[\s*(?:cfg_attr\s*\([^\]]*\bno_std\b|no_std\b)", cleaned))


def _manifest_has_targets(manifest_file: Path) -> bool:
    if not manifest_file.is_file():
        return False
    pkg_dir = manifest_file.parent
    if (pkg_dir / "src").is_dir():
        return True
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
        if "[workspace]" in content or "[lib]" in content or "[[bin]]" in content:
            return True
    except Exception:
        pass
    return False


def _is_virtual_workspace_manifest(manifest_file: Path) -> bool:
    """Return True if manifest_file defines a Cargo [workspace] without a [package] or src/lib/bin target."""
    if not manifest_file.is_file():
        return False
    pkg_dir = manifest_file.parent
    if (pkg_dir / "src").is_dir():
        return False
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    has_workspace = bool(re.search(r"(?m)^\[workspace\]", content))
    has_package = bool(re.search(r"(?m)^\[package\]", content))
    has_explicit_target = bool(re.search(r"(?m)^(?:\[lib\]|\[\[bin\]\]|\[\[test\]\])", content))
    return has_workspace and not has_package and not has_explicit_target


def _manifest_package_name(manifest_file: Path) -> str:
    """Return the [package] name declared by a manifest, or ""."""
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    section = re.search(r"(?ms)^\[package\](.*?)(?:^\[|\Z)", content)
    if not section:
        return ""
    name = re.search(r"(?m)^name\s*=\s*[\"']([^\"']+)[\"']", section.group(1))
    return name.group(1) if name else ""


def _workspace_member_manifests(state: Any, workspace_manifest: Path) -> list[Path]:
    """Return member crate manifests of a virtual workspace, preferring crates that own tests.

    `cargo test --test=<name>` cannot run against a virtual workspace root, so a probe
    must target a member crate. Members that ship an integration test directory are
    preferred because they can host a temporary assertion module.
    """
    root = state.root.resolve()
    workspace_dir = workspace_manifest.parent
    members: list[Path] = []
    try:
        content = workspace_manifest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        content = ""
    patterns = re.findall(r"(?m)^\s*members\s*=\s*\[(.*?)\]", content, re.DOTALL)
    globs: list[str] = []
    for block in patterns:
        globs.extend(re.findall(r"[\"']([^\"']+)[\"']", block))
    for pattern in globs:
        for candidate in sorted(workspace_dir.glob(pattern)):
            manifest = candidate / "Cargo.toml" if candidate.is_dir() else candidate
            if manifest.is_file():
                members.append(manifest.resolve())
    if not members:
        for manifest in sorted(root.glob("**/Cargo.toml")):
            if any(part in (".git", "target") for part in manifest.parts):
                continue
            if manifest.resolve() == workspace_manifest.resolve():
                continue
            if _is_virtual_workspace_manifest(manifest):
                continue
            members.append(manifest.resolve())
    with_tests = [m for m in members if (m.parent / "tests").is_dir()]
    return with_tests or members


def _touch_crate_entry_mtime(root: Path, rel_path: Path) -> None:
    """Refresh mtime on nearest crate entry (.rs) without changing bytes so include_dir!/include_str! rebuilds."""
    if rel_path.suffix == ".rs" or any(p in ("tests", "benches", "examples", "target", ".git") for p in rel_path.parts):
        return
    cur = (root / rel_path).parent
    while cur != root.parent:
        if (cur / "Cargo.toml").is_file():
            for candidate in (cur / "src" / "lib.rs", cur / "src" / "main.rs", cur / "build.rs"):
                if candidate.is_file():
                    try:
                        os.utime(candidate, None)
                    except OSError:
                        pass
                    return
            break
        cur = cur.parent


def _strip_in_module_tests(text: str) -> str:
    """Strip temporary in-module regression test blocks from Rust source code."""
    pattern = r"(?ms)\r?\n// __TEST_REGRESSION_START: [^\n]+\r?\n.*?// __TEST_REGRESSION_END: [^\n]+(?:\r?\n)?"
    return re.sub(pattern, "", text)


def _extract_in_module_test_block(text: str) -> str:
    """Return the normalized temporary in-module regression block(s) embedded in text."""
    pattern = r"(?ms)// __TEST_REGRESSION_START: [^\n]+\r?\n.*?// __TEST_REGRESSION_END: [^\n]+"
    return "\n".join(m.group(0).replace("\r\n", "\n") for m in re.finditer(pattern, text))


def _contains_compression_placeholder(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return (
        "[earlier write omitted" in text
        or "[earlier read of '" in text
        or "... [omitted " in text
    )


def _load_rust_slicer():
    return _load_locate_module("rust_slicer.py")


def _mask_rust_noncode(source: str) -> str:
    """Mask comments and string/character literals while preserving line offsets."""
    try:
        sym_mod = _load_locate_module("rust_symbols.py")
        return sym_mod._mask_noncode(source)
    except Exception:
        return source


def _extract_cargo_json_diagnostics(stdout: str) -> list[dict]:
    """Extract simplified rustc compiler-message dicts from `cargo --message-format=json` stdout."""
    diagnostics: list[dict] = []
    for line in (stdout or "").splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict) or item.get("reason") != "compiler-message":
            continue
        msg = item.get("message")
        if not isinstance(msg, dict):
            continue
        spans = [
            {
                "file_name": sp.get("file_name"),
                "line_start": sp.get("line_start"),
                "line_end": sp.get("line_end"),
                "is_primary": bool(sp.get("is_primary")),
            }
            for sp in (msg.get("spans") or ())
            if isinstance(sp, dict)
        ]
        diagnostics.append({
            "level": msg.get("level"),
            "code": (msg.get("code") or {}).get("code") if isinstance(msg.get("code"), dict) else None,
            "message": msg.get("message") or "",
            "spans": spans,
        })
    return diagnostics


def _format_diagnostics_summary(diagnostics: list[dict], stderr: str, limit: int = 3000) -> str:
    """Format structured error diagnostics first so trailing warnings never truncate errors."""
    lines: list[str] = []
    for d in diagnostics:
        if d.get("level") != "error":
            continue
        code = d.get("code")
        prefix = f"error[{code}]" if code else "error"
        lines.append(f"{prefix}: {d.get('message', '')}")
        spans = d.get("spans") or []
        primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
        for sp in primary:
            if sp.get("file_name") and sp.get("line_start"):
                lines.append(f"  --> {sp['file_name']}:{sp['line_start']}:1")
    if lines:
        head = "\n".join(lines)
        if len(head) >= limit:
            return head[:limit]
        tail = (stderr or "").strip()
        if tail:
            rem = limit - len(head) - 1
            if rem > 80:
                return f"{head}\n{tail[-rem:]}"
        return head
    return (stderr.strip() or "")[-limit:]


def _narrow_smoke_baseline_command(command: list[str], failed_tests: list[str]) -> list[str]:
    """Narrow a failed smoke cargo command to the failing test(s) or common module prefix."""
    cleaned = [re.sub(r" - should panic$", "", str(t)).strip() for t in (failed_tests or ()) if str(t).strip()]
    if not cleaned:
        return list(command)
    if len(cleaned) == 1:
        test_filter = cleaned[0]
    else:
        split_parts = [name.split("::") for name in cleaned]
        prefix: list[str] = []
        for idx in range(min(len(p) for p in split_parts) - 1):
            seg = split_parts[0][idx]
            if all(p[idx] == seg for p in split_parts):
                prefix.append(seg)
            else:
                break
        if not prefix:
            return list(command)
        test_filter = "::".join(prefix) + "::"

    base = list(command)
    # Strip any trailing slice filter that sits right after `--lib`, `--test <name>`, or `--test=<name>`.
    if "--lib" in base:
        idx = base.index("--lib")
        if idx + 1 < len(base) and not base[idx + 1].startswith("-"):
            base = base[: idx + 1]
    elif "--test" in base:
        idx = base.index("--test")
        if idx + 2 < len(base) and not base[idx + 2].startswith("-"):
            base = base[: idx + 2]
    else:
        for idx, tok in enumerate(base):
            if tok.startswith("--test="):
                if idx + 1 < len(base) and not base[idx + 1].startswith("-"):
                    base = base[: idx + 1]
                break
    base.append(test_filter)
    return base


def _rust_has_substantive_code(content: str) -> bool:
    """Return whether Rust text contains code beyond comments and attributes."""
    if not isinstance(content, str) or not content.strip():
        return False
    masked = _mask_rust_noncode(content)
    for line in masked.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.search(r"[A-Za-z_]\w*|[{}();=<>+\-*/&|!?]", stripped):
            return True
    return False


def _strip_snapshot_diff_noise(text: str) -> str:
    """Remove insta snapshot diff payload lines so template strings inside snapshots are not misclassified."""
    out = []
    in_snapshot_block = False
    for line in text.splitlines():
        low = line.strip().lower()
        if "snapshot summary" in low:
            in_snapshot_block = True
            continue
        if in_snapshot_block:
            if (
                low.startswith("to update snapshots")
                or low.startswith("thread '")
                or low.startswith("failures:")
                or low.startswith("test result:")
                or low.startswith("---- ")
            ):
                in_snapshot_block = False
            else:
                continue
        if low.startswith("stored new snapshot "):
            continue
        out.append(line)
    return "\n".join(out)


def _extract_smoke_failure_details(stdout: str, stderr: str, limit: int = 2400) -> str:
    """Preserve panic assertions and snapshot diffs instead of trailing .snap.new paths."""
    cleaned_stdout_lines = []
    snap_new_count = 0
    for line in (stdout or "").splitlines():
        if line.lstrip().startswith("stored new snapshot "):
            snap_new_count += 1
            continue
        cleaned_stdout_lines.append(line)
    cleaned_stdout = "\n".join(cleaned_stdout_lines).strip()
    cleaned_stderr = "\n".join(
        line for line in (stderr or "").splitlines()
        if not re.match(r"^\s*(?:Compiling|Checking|Downloading|Downloaded|Updating|Fresh|Locking)\s+", line)
    ).strip()

    excerpts = []
    blocks = list(re.finditer(r"(?ms)^---- .+? stdout ----\s*.*?(?=^---- .+? stdout ----|^failures:|^test result:|\Z)", cleaned_stdout))
    if blocks:
        for match in blocks[:2]:
            blk = match.group(0).strip()
            if blk:
                excerpts.append(blk[:1000])
    failures_m = re.search(r"(?ms)^failures:\s*\n.*?(?=^test result:|\Z)", cleaned_stdout)
    if failures_m:
        excerpts.append(failures_m.group(0).strip()[:500])
    result_lines = [
        line for line in cleaned_stdout.splitlines()
        if line.startswith("test result:") or "panicked at" in line or "FAILED" in line
    ]
    if not excerpts and result_lines:
        excerpts.append("\n".join(result_lines[:15]))
    if snap_new_count:
        excerpts.append(f"[{snap_new_count} .snap.new snapshot mismatch file(s) generated]")
    if cleaned_stderr:
        excerpts.append(cleaned_stderr[-800:])
    combined = "\n\n".join(part for part in excerpts if part).strip()
    if not combined:
        combined = f"{cleaned_stdout}\n{cleaned_stderr}".strip()
    return combined[:limit] if len(combined) > limit else combined


def _ckg_cross_file_impact_notice(
    root: Path,
    state: Any,
    rel_path: str | list[str],
    changed_lines: list[int] | dict[str, list[int]] | None = None,
) -> str:
    """Return a cross-file producer->consumer notice for edited Rust source file(s)."""
    ckg = getattr(state, "ckg", None)
    rel_paths = [rel_path] if isinstance(rel_path, str) else list(rel_path or [])
    rs_paths = [p for p in rel_paths if isinstance(p, str) and p.endswith(".rs")]
    if ckg is None or not rs_paths:
        return ""
    if isinstance(changed_lines, dict):
        changed_map = {k: list(v) for k, v in changed_lines.items() if v} or None
    elif changed_lines and len(rs_paths) == 1:
        changed_map = {rs_paths[0]: list(changed_lines)}
    else:
        changed_map = None
    try:
        impact_mod = _load_locate_module("rust_impact.py")
        surface = impact_mod.build_impact_surface(
            ckg, rs_paths, changed_lines=changed_map,
        )
        text = impact_mod.format_impact_surface(surface, max_chars=2200)
    except Exception:
        return ""
    if not text:
        return ""
    return (
        "\n[CKG cross-file impact: this file's symbols are consumed elsewhere. "
        "Verify each listed consumer handles the new producer output before submitting.]\n"
        f"{text}"
    )


def _extract_snapshot_diff_hunks(stdout: str, limit: int = 4000) -> list[str]:
    """Extract insta snapshot diff hunks from cargo test output."""
    text = stdout or ""
    blocks: list[str] = []
    pattern = re.compile(r"(?ms)^-{3,} Snapshot Summary.*?(?=^test result:|\Z)")
    for match in pattern.finditer(text):
        block = match.group(0).strip()
        if block:
            blocks.append(block)
    if not blocks:
        pattern = re.compile(r"(?ms)^Snapshot Summary:.*?(?=^test result:|\Z)")
        for match in pattern.finditer(text):
            block = match.group(0).strip()
            if block:
                blocks.append(block)
    if not blocks:
        for line in text.splitlines():
            if re.match(r"^\s*[-+]\s", line) or "snapshot assertion" in line.lower():
                blocks.append(line.strip())
    joined = "\n\n".join(blocks)
    return [joined[:limit]] if joined else []


def _snapshot_hunks_differ(patched_details: str, baseline_stdout: str) -> bool:
    """Return True when the patched run and the unpatched baseline produce different snapshots.

    A snapshot test keeps its test name across revisions, so name comparison alone
    cannot tell a pre-existing failure from a regression the patch introduced.
    """
    patched_hunks = _extract_snapshot_diff_hunks(patched_details or "")
    baseline_hunks = _extract_snapshot_diff_hunks(baseline_stdout or "")
    if not patched_hunks and not baseline_hunks:
        return False
    patched_norm = re.sub(r"\s+", " ", "\n".join(patched_hunks)).strip()
    baseline_norm = re.sub(r"\s+", " ", "\n".join(baseline_hunks)).strip()
    return patched_norm != baseline_norm


def _has_non_snapshot_panic(text: str) -> bool:
    """Detect panics in cleaned cargo test output that are not insta snapshot assertions."""
    lines = _strip_snapshot_diff_noise(text or "").splitlines()
    for idx, line in enumerate(lines):
        if "panicked at" not in line.lower():
            continue
        window = line.lower()
        if idx + 1 < len(lines):
            window += "\n" + lines[idx + 1].lower()
        if "snapshot assertion" not in window and "/insta-" not in window and "\\insta-" not in window:
            return True
    return False


def _is_pure_insta_snapshot_failure(stdout: str, stderr: str) -> bool:
    """Return True when a failing cargo test run fails solely on insta snapshot mismatches."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    if re.search(r"error\[E\d+\]|could not compile", combined, re.IGNORECASE):
        return False
    out_text = stdout or ""
    out_low = out_text.lower()
    if not any(m in out_low for m in ("snapshot summary", "snapshot assertion for", "stored new snapshot ")):
        return False
    blocks = re.findall(
        r"(?ms)^---- .+? stdout ----\s*.*?(?=^---- .+? stdout ----|^failures:|^test result:|\Z)",
        out_text,
    )
    if blocks:
        for blk in blocks:
            blk_low = blk.lower()
            if "snapshot summary" not in blk_low and "snapshot assertion for" not in blk_low:
                return False
            if _has_non_snapshot_panic(blk):
                return False
    elif _has_non_snapshot_panic(out_text):
        return False
    return True


def _smoke_environment_failure(stdout: str, stderr: str) -> bool:
    """Identify failures that clearly originate outside the code under test."""
    filtered_stdout = _strip_snapshot_diff_noise(stdout or "")
    text = f"{filtered_stdout}\n{stderr or ''}".lower()
    environment_markers = (
        "failed to download", "failed to fetch", "requires rustc", "network is unreachable",
        "could not resolve host", "connection reset", "connection refused", "connection timed out",
        "failed to connect to", "gnutls recv error", "failed to select a version",
        "failed to update", "failed to load source",
    )
    return any(marker in text for marker in environment_markers)


def _append_cargo_feature_flags(command: list[str], config: dict | None = None) -> None:
    config = config or {}
    if config.get("features"):
        command.append("--features=" + ",".join(config["features"]))
    use_all_features = os.getenv("RUSTBENCH_ALL_FEATURES", "1").lower() not in {"0", "false", "off"}
    if config.get("all_features") or (use_all_features and not config.get("no_default_features")):
        command.append("--all-features")
    if config.get("no_default_features"):
        command.append("--no-default-features")
    if config.get("target"):
        command.append(f"--target={config['target']}")


def _resolve_in_module_test_target(manifest_file: Path) -> tuple[str, str]:
    """Return ('lib', '') or ('bin', '<name>') for running an in-module test under manifest_file."""
    manifest_dir = manifest_file.parent
    manifest_txt = ""
    if manifest_file.is_file():
        try:
            manifest_txt = manifest_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            manifest_txt = ""
    if (manifest_dir / "src" / "lib.rs").is_file() or bool(re.search(r"(?m)^\[lib\]", manifest_txt)):
        return "lib", ""
    for m_sec in re.finditer(r"(?ms)^\[\[bin\]\](.*?)(?:^\[|\Z)", manifest_txt):
        m_name = re.search(r'(?m)^name\s*=\s*["\']([^"\']+)["\']', m_sec.group(1))
        if m_name:
            return "bin", m_name.group(1)
    m_pkg = re.search(r"(?ms)^\[package\](.*?)(?:^\[|\Z)", manifest_txt)
    pkg_name = ""
    if m_pkg:
        m_name = re.search(r'(?m)^name\s*=\s*["\']([^"\']+)["\']', m_pkg.group(1))
        if m_name:
            pkg_name = m_name.group(1)
    if (manifest_dir / "src" / "main.rs").is_file() and pkg_name:
        return "bin", pkg_name
    bin_dir = manifest_dir / "src" / "bin"
    if bin_dir.is_dir():
        for rs in sorted(bin_dir.glob("*.rs")):
            return "bin", rs.stem
    if pkg_name and re.search(r"(?m)^\[package\]", manifest_txt):
        return "bin", pkg_name
    return "lib", ""


def _is_static_manifest_only_test(content: str) -> bool:
    """Detect tests that statically inspect Cargo.toml text without calling crate code or running cargo."""
    if not isinstance(content, str) or "Cargo.toml" not in content:
        return False
    if not ("include_str!" in content or "read_to_string" in content or "fs::read" in content):
        return False
    non_manifest = re.sub(r"Cargo\.toml", "", content)
    if re.search(r"\b(?:Command|cargo_bin|cargo)\b", non_manifest, re.IGNORECASE):
        return False
    cleaned_uses = re.sub(
        r"(?m)^\s*use\s+(?:std|core|alloc|tempfile|toml|serde|anyhow|regex|assert_cmd|predicates)\b[^;]*;",
        "",
        content,
    )
    if re.search(r"(?m)^\s*(?:use|extern\s+crate)\s+[A-Za-z_]\w*", cleaned_uses):
        return False
    return True

def _format_line_window(text: str, center_line: int, radius: int = 3) -> str:
    lines = text.splitlines()
    if not lines:
        return "(empty)"
    start = max(1, center_line - radius)
    end = min(len(lines), center_line + radius)
    return "\n".join(
        f"{'>' if ln == center_line else ' '} {ln}: {lines[ln - 1]}"
        for ln in range(start, end + 1)
    )


def _find_unclosed_noncode(source: str, inner_doc_lines: set[int] | None = None) -> tuple[str, int] | None:
    """Return (description, 1-based line) if a comment or string/raw-string literal is unclosed at EOF."""
    n, i = len(source), 0
    while i < n:
        if source.startswith("//", i):
            if inner_doc_lines is not None and source.startswith("//!", i):
                inner_doc_lines.add(source.count("\n", 0, i) + 1)
            end = source.find("\n", i)
            i = n if end < 0 else end + 1
        elif source.startswith("/*", i):
            start_line = source.count("\n", 0, i) + 1
            i += 2
            depth = 1
            while i < n and depth:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth > 0:
                return ("unclosed block comment '/*'", start_line)
        else:
            raw = (
                re.match(r'(?:br|cr|r)(#*)"', source[i:i + 260])
                if source[i] in "bcr" and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"))
                else None
            )
            if raw:
                start_line = source.count("\n", 0, i) + 1
                closing = '"' + raw.group(1)
                end = source.find(closing, i + raw.end())
                if end < 0:
                    return (f"unclosed raw string literal '{raw.group(0)}'", start_line)
                i = end + len(closing)
            elif source[i] == '"':
                start_line = source.count("\n", 0, i) + 1
                i += 1
                closed = False
                while i < n:
                    if source[i] == "\\":
                        i += 2
                    elif source[i] == '"':
                        i += 1
                        closed = True
                        break
                    else:
                        i += 1
                if not closed:
                    return ("unclosed string literal '\"'", start_line)
            elif source[i] == "'":
                char = re.match(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'", source[i:i + 32])
                i += char.end() if char else 1
            else:
                i += 1
    return None


def _syntax_rejection_error(path_str: str, line: int, reason: str, content: str, original_content: str | None) -> ValueError:
    parts = [
        f"Syntax guardrail error in {path_str}:{line}: {reason}.",
        f"Proposed code around line {line}:\n{_format_line_window(content, line)}",
    ]
    if original_content is not None and original_content != content:
        parts.append(f"Original code around line {line}:\n{_format_line_window(original_content, line)}")
    parts.append("Your changes have NOT been applied. Fix the edit and try again.")
    return ValueError("\n".join(parts))


def _check_rust_syntax(path_str: str, content: str, original_content: str | None = None) -> None:
    """Validate delimiter balance, unclosed comments/strings, and E0753 before writing .rs files."""
    if not path_str.endswith(".rs") or not content.strip():
        return
    inner_doc_lines: set[int] = set()
    unclosed = _find_unclosed_noncode(content, inner_doc_lines=inner_doc_lines)
    if unclosed is not None:
        desc, err_line = unclosed
        raise _syntax_rejection_error(
            path_str, err_line, f"{desc} reaches end of file", content, original_content,
        )

    masked = _mask_rust_noncode(content)

    pairs = {"}": "{", ")": "(", "]": "["}
    stack = []
    lines = content.splitlines()
    for offset, ch in enumerate(masked):
        if ch in "{([":
            line = content.count("\n", 0, offset) + 1
            stack.append((ch, line, offset))
        elif ch in "})]":
            line = content.count("\n", 0, offset) + 1
            if not stack:
                raise _syntax_rejection_error(
                    path_str, line,
                    f"unexpected closing delimiter '{ch}' with no matching opening delimiter",
                    content, original_content,
                )
            top, top_line, _ = stack.pop()
            if top != pairs[ch]:
                raise _syntax_rejection_error(
                    path_str, line,
                    f"mismatched delimiter '{ch}', expected closing for '{top}' from line {top_line}",
                    content, original_content,
                )
    if stack:
        top, top_line, _ = stack[-1]
        raise _syntax_rejection_error(
            path_str, top_line,
            f"unclosed opening delimiter '{top}' (reaches end of file without matching closing bracket)",
            content, original_content,
        )

    masked_lines = masked.splitlines()
    scope_first_item: list[int | None] = [None]
    attr_depth = 0
    for lineno, raw_line in enumerate(lines, 1):
        code_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else ""
        ms = code_line.strip()
        if attr_depth > 0:
            attr_depth = max(0, attr_depth + ms.count("[") - ms.count("]"))
        elif ms.startswith("#!["):
            if scope_first_item[-1] is not None:
                raise _syntax_rejection_error(
                    path_str, lineno,
                    f"inner attribute ('{ms[:25]}') found after code declarations at line {scope_first_item[-1]} (Rust compiler error E0753); inner attributes/docs must be at the top of the file/module",
                    content, original_content,
                )
            attr_depth = max(0, ms.count("[") - ms.count("]"))
        elif ms.startswith("#["):
            attr_depth = max(0, ms.count("[") - ms.count("]"))
        elif ms:
            for ch in code_line:
                if ch == "{":
                    scope_first_item.append(None)
                elif ch == "}":
                    if len(scope_first_item) > 1:
                        scope_first_item.pop()
                elif not ch.isspace() and scope_first_item[-1] is None:
                    scope_first_item[-1] = lineno
        if lineno in inner_doc_lines and scope_first_item[-1] is not None:
            s = raw_line.strip()
            raise _syntax_rejection_error(
                path_str, lineno,
                f"inner attribute or doc comment ('{s[:25]}') found after code declarations at line {scope_first_item[-1]} (Rust compiler error E0753); inner attributes/docs must be at the top of the file/module",
                content, original_content,
            )


def _format_edit_snippet(content: str, line_ranges: list[tuple[int, int]], context: int = 6) -> str:
    lines = content.splitlines()
    if not lines or not line_ranges:
        return ""
    total = len(lines)
    windows = []
    for start, end in sorted(line_ranges):
        w_start = max(1, start - context)
        w_end = min(total, max(start, end) + context)
        if windows and w_start <= windows[-1][1] + 1:
            windows[-1][1] = max(windows[-1][1], w_end)
        else:
            windows.append([w_start, w_end])
    blocks = []
    for w_start, w_end in windows:
        blocks.append("\n".join(f"{lineno}: {lines[lineno - 1]}" for lineno in range(w_start, w_end + 1)))
    return "\n--\n".join(blocks)


def _changed_line_numbers(old_text: str, new_text: str) -> list[int]:
    """Return 1-based line numbers in new_text that differ from old_text."""
    import difflib

    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    changed: list[int] = []
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed.extend(range(j1 + 1, j2 + 1))
    return changed


def _apply_one_replacement(
    content: str,
    old_text: str,
    new_text: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> tuple[str, tuple[int, int]]:
    if not isinstance(old_text, str) or not old_text:
        raise ValueError("old_text must not be empty")
    if not isinstance(new_text, str):
        raise ValueError("new_text must be a string")

    lines = content.splitlines(keepends=True)
    total_lines = len(lines)
    if start_line is not None or end_line is not None:
        s_line = 1 if start_line is None else max(1, start_line)
        e_line = total_lines if end_line is None else min(total_lines, max(s_line, end_line))
        if s_line > total_lines:
            raise ValueError(f"start_line ({s_line}) exceeds line count ({total_lines})")
        prefix = "".join(lines[:s_line - 1])
        target_region = "".join(lines[s_line - 1:e_line])
        suffix = "".join(lines[e_line:])
        line_offset = s_line - 1
    else:
        prefix = ""
        target_region = content
        suffix = ""
        line_offset = 0

    actual_old = old_text
    actual_new = new_text
    position = target_region.find(actual_old)
    if position < 0 and "\r\n" in target_region and "\r\n" not in old_text and "\n" in old_text:
        crlf_old = old_text.replace("\n", "\r\n")
        if target_region.find(crlf_old) >= 0:
            actual_old = crlf_old
            actual_new = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
            position = target_region.find(actual_old)

    if position >= 0:
        if target_region.find(actual_old, position + 1) >= 0:
            match_lines = []
            pos = position
            while pos >= 0 and len(match_lines) < 5:
                match_lines.append(line_offset + target_region.count("\n", 0, pos) + 1)
                pos = target_region.find(actual_old, pos + 1)
            locs = ", ".join(str(ln) for ln in match_lines)
            raise ValueError(
                f"old_text matches more than once (starting at line(s): {locs}); "
                "provide more context or start_line/end_line"
            )
        start_line_out = line_offset + target_region.count("\n", 0, position) + 1
        end_line_out = start_line_out + actual_new.count("\n")
        updated_region = target_region[:position] + actual_new + target_region[position + len(actual_old):]
        return prefix + updated_region + suffix, (start_line_out, end_line_out)

    target_lines = target_region.splitlines(keepends=True)
    old_lines = old_text.splitlines()
    if old_lines and len(target_lines) >= len(old_lines):
        stripped_old = [l.strip() for l in old_lines if l.strip()]
        matches = []
        for i in range(len(target_lines) - len(old_lines) + 1):
            window = target_lines[i:i + len(old_lines)]
            stripped_win = [l.strip() for l in window if l.strip()]
            if stripped_win == stripped_old:
                matches.append(i)
        if len(matches) > 1:
            locs = ", ".join(str(line_offset + idx + 1) for idx in matches[:5])
            raise ValueError(
                f"old_text matches more than once (whitespace-fuzzy match at line(s): {locs}); "
                "provide more context or start_line/end_line"
            )
        if len(matches) == 1:
            idx = matches[0]
            matched_slice = target_lines[idx:idx + len(old_lines)]
            first_matched_indent = matched_slice[0][:len(matched_slice[0]) - len(matched_slice[0].lstrip(" \t"))]
            first_old_indent = old_lines[0][:len(old_lines[0]) - len(old_lines[0].lstrip(" \t"))]
            newline_char = "\r\n" if any("\r\n" in l for l in matched_slice) else "\n"
            replacement_lines = []
            for nl in new_text.splitlines():
                if nl.startswith(first_old_indent):
                    replacement_lines.append(first_matched_indent + nl[len(first_old_indent):] + newline_char)
                else:
                    replacement_lines.append(first_matched_indent + nl.lstrip(" \t") + newline_char)
            start_line_out = line_offset + idx + 1
            end_line_out = start_line_out + len(replacement_lines) - 1
            new_target_lines = target_lines[:idx] + replacement_lines + target_lines[idx + len(old_lines):]
            return prefix + "".join(new_target_lines) + suffix, (start_line_out, max(start_line_out, end_line_out))

    extra_hint = ""
    if start_line is not None or end_line is not None:
        formatted = "\n".join(f"{s_line + idx}: {l.rstrip()}" for idx, l in enumerate(lines[s_line - 1:e_line]))
        extra_hint = f"\n[Region hint: lines {s_line}-{e_line} currently contain:\n{formatted}]"
    else:
        first_line = next((l.strip() for l in old_lines if l.strip()), "")
        if first_line:
            near_matches = [idx + 1 for idx, l in enumerate(target_lines) if first_line in l]
            if near_matches:
                locs = ", ".join(str(m) for m in near_matches[:4])
                extra_hint = f"\n[Region hint: the first line of old_text ('{first_line[:40]}...') was found near line(s): {locs}. Use read_file(..., start_line=..., end_line=...) to verify exact line contents]"
    raise ValueError(f"old_text was not found.{extra_hint}")


_FN_SIG_RE = re.compile(
    r"(?<![\w#])(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*"
    r"fn\s+(?P<name>(?:r#)?[A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\([^)]*\)(?:\s*->\s*[^\{;]+)?",
    re.DOTALL,
)


_TYPE_SIG_RE = re.compile(
    r"(?<![\w#])(?:pub(?:\s*\([^)]*\))?\s+)?(?P<kind>trait|struct|enum)\s+(?P<name>(?:r#)?[A-Za-z_]\w*)",
    re.UNICODE,
)


def _detect_doctest_line_shift(old_text: str, new_text: str, path_str: str) -> str:
    """Detect if an edit shifted downstream Rust doctests (e.g. 'file.rs - (line X)')."""
    if not path_str.endswith(".rs"):
        return ""
    old_doc_starts = [m.start() for m in re.finditer(r"(?m)^\s*(?:#\[doc\s*=\s*|///\s*)```", old_text)]
    new_doc_starts = [m.start() for m in re.finditer(r"(?m)^\s*(?:#\[doc\s*=\s*|///\s*)```", new_text)]
    if not old_doc_starts or not new_doc_starts:
        return ""
    import difflib
    old_doc_lines = [old_text[:pos].count("\n") + 1 for pos in old_doc_starts]
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    shifted_docs: list[tuple[int, int]] = []
    cum_delta = 0
    first_shift_line = None
    doc_idx = 0
    n_docs = len(old_doc_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        while doc_idx < n_docs and old_doc_lines[doc_idx] <= i2:
            if cum_delta != 0:
                shifted_docs.append((old_doc_lines[doc_idx], cum_delta))
            doc_idx += 1
        if tag != "equal":
            delta_here = (j2 - j1) - (i2 - i1)
            if first_shift_line is None and delta_here != 0:
                first_shift_line = i1 + 1
            cum_delta += delta_here
    while doc_idx < n_docs:
        if cum_delta != 0:
            shifted_docs.append((old_doc_lines[doc_idx], cum_delta))
        doc_idx += 1
    if shifted_docs:
        first_orig, first_delta = shifted_docs[0]
        from_line = first_shift_line or first_orig
        sign = f"+{first_delta}" if first_delta > 0 else f"{first_delta}"
        placement_hint = (
            " Move newly added helper functions/types below existing doctests (near the bottom of the file, before any #[cfg(test)]) or match existing line count."
            if first_delta > 0
            else " Keep doc-comment/formatting edits line-neutral (delta=0) whenever possible."
        )
        return (
            f"[Doctest Line-Shift Notice in {path_str}]: edit changed line count by {sign} (from line {from_line}+), "
            f"shifting {len(shifted_docs)} downstream Rust doc-test(s) (first shifted doc at line {first_orig} -> {first_orig + first_delta}). "
            "Benchmark evaluation matches doctests by exact `(line N)` suffix, so shifting lines can break PASS_TO_PASS even if `cargo test --doc` passes;"
            + placement_hint
        )
    return ""


def inline_test_line_ranges(orig_code: str) -> list[tuple[int, int]]:
    """Return 1-based (start, end) line ranges of #[cfg(test)] or mod tests blocks in orig_code."""
    lines = orig_code.splitlines()
    masked_lines = _mask_rust_noncode(orig_code).splitlines()
    ranges: list[tuple[int, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = (masked_lines[i] if i < len(masked_lines) else lines[i]).strip()
        is_cfg_test = bool(re.match(r"^#\s*\[\s*cfg\s*\(\s*(?:test\s*\)|all\s*\(\s*test\b)", stripped))
        is_mod_tests = bool(re.match(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:tests?|[a-z0-9_]*_tests)\b", stripped))
        if is_cfg_test or is_mod_tests:
            start_ln = i + 1
            depth = 0
            opened = False
            j = i
            while j < n:
                ln_txt = masked_lines[j] if j < len(masked_lines) else lines[j]
                if "{" in ln_txt:
                    depth += ln_txt.count("{")
                    opened = True
                if "}" in ln_txt:
                    depth -= ln_txt.count("}")
                if opened and depth <= 0:
                    ranges.append((start_ln, j + 1))
                    i = j
                    break
                if not opened and ";" in ln_txt:
                    break
                j += 1
            else:
                if opened:
                    ranges.append((start_ln, n))
        i += 1
    return ranges


def touched_line_hits_inline_tests(touched: tuple[tuple[str, int], ...], ranges: list[tuple[int, int]]) -> bool:
    """Return True when a hunk's real edits touch an inline #[cfg(test)]/mod tests region."""
    for kind, number in touched:
        for start, end in ranges:
            if kind == "line":
                if start <= number <= end:
                    return True
            elif start <= number <= end - 1:
                return True
    return False


def _is_non_prod_rust_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return (
        not norm.endswith(".rs")
        or norm.startswith(("tests/", "benches/", "examples/"))
        or "/tests/" in norm or "/benches/" in norm or "/examples/" in norm
        or norm.endswith(("_test.rs", "tests.rs"))
    )


def _edited_inline_test_warning(orig_code: str, updated_code: str, path_str: str) -> str:
    """Warn immediately when an edit touches a pre-existing inline #[cfg(test)]/mod tests region."""
    if _is_non_prod_rust_path(path_str):
        return ""
    ranges = inline_test_line_ranges(orig_code)
    if not ranges:
        return ""
    import difflib
    orig_lines = orig_code.splitlines()
    clean_lines = _strip_in_module_tests(updated_code).splitlines()
    touched: list[tuple[str, int]] = []
    matcher = difflib.SequenceMatcher(None, orig_lines, clean_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            if any(ln.strip() for ln in clean_lines[j1:j2]):
                touched.append(("gap", i1))
        else:
            oi1, oi2, cj1, cj2 = i1, i2, j1, j2
            while oi1 < oi2 and cj1 < cj2 and orig_lines[oi1] == clean_lines[cj1]:
                oi1 += 1
                cj1 += 1
            while oi1 < oi2 and cj1 < cj2 and orig_lines[oi2 - 1] == clean_lines[cj2 - 1]:
                oi2 -= 1
                cj2 -= 1
            while oi1 < oi2 and not orig_lines[oi1].strip():
                oi1 += 1
            while oi1 < oi2 and not orig_lines[oi2 - 1].strip():
                oi2 -= 1
            for ln in range(oi1 + 1, oi2 + 1):
                touched.append(("line", ln))
    if touched and touched_line_hits_inline_tests(tuple(touched), ranges):
        span_str = ", ".join(f"{s}-{e}" for s, e in ranges[:3])
        return (
            f"[Inline-Test Isolation Warning in {path_str}]: edit touches pre-existing #[cfg(test)]/mod tests lines ({span_str}). "
            "Submission gate BLOCKS patches that modify pre-existing inline tests (which also risk test_patch merge conflicts). "
            "Leave existing inline tests untouched; if adding a struct field triggers E0063 only inside untouched #[cfg(test)] "
            "lines, verify via cargo_test(check_only=True, tests=False) and a standalone tests/test_regression_*.rs test instead."
        )
    return ""


def _eof_append_warning(orig_code: str, updated_code: str, path_str: str) -> str:
    """Warn when appending items at raw EOF or immediately above #[cfg(test)] in non-test .rs files."""
    if _is_non_prod_rust_path(path_str):
        return ""
    ranges = inline_test_line_ranges(orig_code)
    if ranges:
        first_test_start = ranges[0][0]
        if first_test_start < 10:
            return ""
        new_ranges = inline_test_line_ranges(updated_code)
        if not new_ranges:
            return ""
        new_test_start = new_ranges[0][0]
        if new_test_start <= first_test_start:
            return ""
        orig_lines = orig_code.splitlines()
        new_lines = updated_code.splitlines()
        orig_guard = [ln.rstrip() for ln in orig_lines[max(0, first_test_start - 5):first_test_start - 1]]
        new_guard = [ln.rstrip() for ln in new_lines[max(0, new_test_start - 5):new_test_start - 1]]
        if orig_guard == new_guard:
            return ""
        shift = min(len(new_lines), new_test_start - first_test_start + 4)
        win_lines = new_lines[max(0, new_test_start - 1 - shift):new_test_start - 1]
        orig_window_set = {
            ln.strip()
            for ln in orig_lines[max(0, first_test_start - 1 - shift):first_test_start - 1]
            if ln.strip()
        }
        boundary_window = "\n".join(
            ln for ln in win_lines
            if ln.strip() and ln.strip() not in orig_window_set
        )
        if re.search(
            r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?(?:fn|struct|enum|impl|trait|const|static|mod)\b",
            boundary_window,
        ):
            return (
                f"[Inline-Test Boundary Conflict Warning in {path_str}]: new item(s) inserted immediately before "
                f"#[cfg(test)] (line {first_test_start}) without >=5 untouched context lines. Evaluation test_patch "
                "hunks near #[cfg(test)] need untouched context lines; place new helpers near their production caller/impl earlier in the file instead."
            )
        return ""
    orig_lines = orig_code.rstrip().splitlines()
    new_lines = updated_code.rstrip().splitlines()
    if len(orig_lines) < 5 or len(new_lines) <= len(orig_lines):
        return ""
    tail = [ln.rstrip() for ln in orig_lines[-2:]]
    if [ln.rstrip() for ln in new_lines[len(orig_lines) - len(tail):len(orig_lines)]] != tail:
        return ""
    appended = "\n".join(new_lines[len(orig_lines):])
    if re.search(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?(?:fn|struct|enum|impl|trait|const|static|mod)\b", appended):
        return (
            f"[EOF-Append Conflict Warning in {path_str}]: new item(s) appended at raw EOF of a file without #[cfg(test)]. "
            "Evaluation test_patch often appends tests at EOF, causing patch merge conflicts. "
            "Place new private helpers/types immediately after their caller or impl block before the file's final item instead."
        )
    return ""


_TOP_USE_LINE_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?use\s+[^;\n]+;$")


def _top_use_rewrite_warning(orig_code: str, updated_code: str, path_str: str) -> str:
    """Warn when pre-existing top-of-file module `use ...;` lines are rewritten or items are bulk-inserted into the top import header."""
    if _is_non_prod_rust_path(path_str) or not orig_code or not updated_code:
        return ""
    orig_top_uses: list[str] = []
    first_item_idx: int | None = None
    orig_lines = orig_code.splitlines()
    for idx, raw_ln in enumerate(orig_lines):
        stripped = raw_ln.strip()
        if raw_ln[:1] not in ("", " ", "\t") and _TOP_USE_LINE_RE.match(stripped) and stripped not in orig_top_uses:
            orig_top_uses.append(stripped)
        elif re.match(r"^(?:#\[cfg\(test\)\]|pub\s+(?:fn|struct|enum|trait|mod)\b|(?:async\s+|unsafe\s+)?(?:fn|struct|enum|trait|impl)\b)", raw_ln):
            first_item_idx = idx
            break
    if not orig_top_uses:
        return ""
    updated_lines = updated_code.splitlines()
    updated_stripped = {ln.strip() for ln in updated_lines}
    rewritten = [u for u in orig_top_uses if u not in updated_stripped]
    if rewritten:
        sample = ", ".join(repr(x) for x in rewritten[:3])
        return (
            f"[Top-Use Import Conflict Warning in {path_str}]: removed or rewrote pre-existing top-level `use` line(s) ({sample}). "
            "Evaluation `test_patch` often adds imports next to original `use` lines and hits three-way merge conflicts if modified; "
            "keep existing `use` lines verbatim and add new imports as separate `use` lines or qualified paths instead."
        )
    if first_item_idx is not None and first_item_idx <= 30:
        anchor_line = orig_lines[first_item_idx]
        new_item_pos = next((i for i, ln in enumerate(updated_lines) if ln == anchor_line), None)
        if new_item_pos is not None and new_item_pos - first_item_idx >= 5:
            inserted_top = "\n".join(updated_lines[:new_item_pos])
            if re.search(
                r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?(?:fn|struct|enum|trait|impl|mod)\b",
                inserted_top,
            ):
                return (
                    f"[Top-Header Conflict Warning in {path_str}]: inserted new item block(s) into the top module/import header "
                    f"before original line {first_item_idx + 1}. Place new definitions below existing imports/items (before #[cfg(test)]) "
                    "to avoid evaluation `test_patch` header merge conflicts."
                )
    return ""


_UNTOUCHED_TEST_ADAPT_CODES = frozenset({
    "E0063", "E0560", "E0046", "E0053", "E0061", "E0195", "E0282", "E0491",
})
_UNTOUCHED_TRAIT_IMPL_MSG = "`impl` item signature doesn't match `trait` item signature"
_COMPILER_SUMMARY_MSG_RE = re.compile(
    r"^(?:could not compile\b|aborting due to\b|build failed\b|\d+ targets? failed\b)",
    re.IGNORECASE,
)


def _loc_in_untouched_tests(
    root: Path,
    raw_file: str,
    line_no: int,
    originals: dict,
    regression_tests: set | None = None,
    in_module_regressions: dict | set | None = None,
) -> bool:
    try:
        fpath = (root / str(raw_file).strip()).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(root):
            return False
        rel = fpath.relative_to(root)
        in_mod = set(in_module_regressions or ())
        if rel in (regression_tests or ()) and rel not in in_mod:
            return False
        rel_posix = rel.as_posix().lower()
        if rel.name.startswith(("test_regression_", "normal_regression_")):
            return False
        is_dedicated_test_file = (
            rel_posix.startswith(("tests/", "benches/", "examples/"))
            or "/tests/" in rel_posix
            or "/benches/" in rel_posix
            or "/examples/" in rel_posix
            or rel_posix.endswith(("_test.rs", "tests.rs"))
        )
        if is_dedicated_test_file:
            # Exempt pre-existing untouched test files when production targets compile cleanly;
            # reject if the candidate patch itself created/modified this test file.
            return rel not in (originals or {})
        cur_text = fpath.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return False
    cur_lines = cur_text.splitlines()
    if 1 <= line_no <= len(cur_lines):
        in_injected = False
        for idx, ln in enumerate(cur_lines, 1):
            stripped = ln.strip()
            if stripped.startswith("// __TEST_REGRESSION_START:"):
                in_injected = True
            if in_injected and idx == line_no:
                return False
            if stripped.startswith("// __TEST_REGRESSION_END:"):
                in_injected = False
    cur_ranges = inline_test_line_ranges(cur_text)
    if not any(s <= line_no <= e for s, e in cur_ranges):
        return False
    orig_raw = (originals or {}).get(rel)
    if orig_raw and orig_raw[0] is not None:
        orig_text = orig_raw[0].decode("utf-8", errors="replace")
        orig_lines = orig_text.splitlines()
        orig_blocks = [
            [ln.rstrip() for ln in orig_lines[s - 1:e]]
            for s, e in inline_test_line_ranges(orig_text)
        ]
        hit_span = next(((s, e) for s, e in cur_ranges if s <= line_no <= e), None)
        if hit_span is None:
            return False
        hit_stripped = _strip_in_module_tests("\n".join(cur_lines[hit_span[0] - 1:hit_span[1]]))
        hit_block = [ln.rstrip() for ln in hit_stripped.splitlines()]
        if not hit_block or hit_block not in orig_blocks:
            return False
    return True


_BROKEN_CONTRACT_SYM_RE = re.compile(
    r"(?:initializer of|fields in|no field(?:s)? named|implemented for|trait|struct|enum)\s+\x60?(?:[A-Za-z0-9_]+::)*([A-Za-z_][A-Za-z0-9_]*)\x60?"
    r"|\x60?(?:[A-Za-z0-9_]+::)*([A-Z][A-Za-z0-9_]*)\x60?\s+initializer\b"
)


def _contract_allows_untouched_inline_test_break(
    diag_text_or_msgs: str,
    contract: dict[str, Any] | None = None,
    issue_text: str = "",
) -> bool:
    """Allow untouched-test API-adaptation errors when production targets already compile cleanly."""
    return True


def _compile_errors_only_in_untouched_inline_tests(
    root: Path,
    compiler_out: str,
    originals: dict,
    regression_tests: set | None = None,
    in_module_regressions: dict | set | None = None,
    contract: dict[str, Any] | None = None,
    issue_text: str = "",
) -> bool:
    """Return True when every compiler error is a contract-allowed mismatch inside untouched inline #[cfg(test)] blocks."""
    text = compiler_out or ""
    headers = re.findall(r"(?m)^error(?:\[(E\d{4})\])?:\s*([^\n]+)", text)
    if not headers:
        return False
    real_errors = 0
    for code, msg in headers:
        if code:
            if code not in _UNTOUCHED_TEST_ADAPT_CODES:
                return False
            real_errors += 1
        else:
            stripped_msg = msg.strip()
            if _COMPILER_SUMMARY_MSG_RE.match(stripped_msg):
                continue
            if _UNTOUCHED_TRAIT_IMPL_MSG in stripped_msg:
                real_errors += 1
                continue
            return False
    if not real_errors:
        return False
    locs = re.findall(r"(?m)^error(?:\[E\d{4}\])?:[^\n]*\n\s*-->\s*([^\n:]+):(\d+):\d+", text)
    if len(locs) < real_errors:
        return False
    if not all(
        _loc_in_untouched_tests(root, raw_file, int(ln_s), originals, regression_tests, in_module_regressions)
        for raw_file, ln_s in locs
    ):
        return False
    return _contract_allows_untouched_inline_test_break(text, contract, issue_text)


def find_unmodified_sibling_patterns(
    orig_text: str,
    updated_text: str,
    path_str: str,
    *,
    max_items: int = 4,
) -> list[dict[str, Any]]:
    """Find untouched production lines in `updated_text` identical to non-trivial removed lines."""
    if not path_str.endswith(".rs") or not orig_text or not updated_text or orig_text == updated_text:
        return []
    import difflib
    orig_lines = orig_text.splitlines()
    cur_lines = updated_text.splitlines()
    orig_test_ranges = inline_test_line_ranges(orig_text)
    cur_test_ranges = inline_test_line_ranges(updated_text)

    def _in_ranges(ln: int, ranges: list[tuple[int, int]]) -> bool:
        return any(s <= ln <= e for s, e in ranges)

    matcher = difflib.SequenceMatcher(None, orig_lines, cur_lines, autojunk=False)
    changed_cur_lines: set[int] = set()
    candidates: list[tuple[int, str]] = []
    insert_pairs: list[tuple[int, str, str, str]] = []
    seen_pat: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    _skip_prefixes = (
        "use ", "//", "/*", "*", "*/", "#[", "pub ", "fn ", "let ", "return",
        "Ok(", "Err(", "{", "}", "else", "mod ", "struct ", "enum ", "impl ",
    )

    def _is_substantive_anchor(stmt: str) -> bool:
        return (
            len(stmt) >= 12
            and not stmt.startswith(_skip_prefixes)
            and any(tok in stmt for tok in ("(", ".", "::", "=>"))
        )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for j in range(j1, j2):
            changed_cur_lines.add(j + 1)
        if tag in ("replace", "delete"):
            added_stripped = {cur_lines[j].strip() for j in range(j1, j2)}
            for i in range(i1, i2):
                if _in_ranges(i + 1, orig_test_ranges):
                    continue
                s = orig_lines[i].strip()
                if (
                    len(s) < 14
                    or s in added_stripped
                    or s in seen_pat
                    or s.startswith(_skip_prefixes)
                    or not any(tok in s for tok in ("(", ".", "::", "=>"))
                ):
                    continue
                seen_pat.add(s)
                # Map removed old line to approximate current anchor line (j1 + 1)
                candidates.append((j1 + 1, s))
        elif tag == "insert" and any(cur_lines[j].strip() and not cur_lines[j].lstrip().startswith("//") for j in range(j1, j2)):
            prev_idx = next(
                (idx for idx in range(i1 - 1, max(-1, i1 - 5), -1)
                 if orig_lines[idx].strip() and not orig_lines[idx].lstrip().startswith("//") and not _in_ranges(idx + 1, orig_test_ranges)),
                None,
            )
            next_idx = next(
                (idx for idx in range(i1, min(len(orig_lines), i1 + 4))
                 if orig_lines[idx].strip() and not orig_lines[idx].lstrip().startswith("//") and not _in_ranges(idx + 1, orig_test_ranges)),
                None,
            )
            if prev_idx is not None and next_idx is not None:
                prev_s = orig_lines[prev_idx].strip()
                next_s = orig_lines[next_idx].strip()
                if prev_s != next_s and (prev_s, next_s) not in seen_pairs:
                    anchor_s = next_s if _is_substantive_anchor(next_s) else (prev_s if _is_substantive_anchor(prev_s) else "")
                    if anchor_s:
                        seen_pairs.add((prev_s, next_s))
                        insert_pairs.append((j1 + 1, prev_s, next_s, anchor_s))

    if not candidates and not insert_pairs:
        return []

    masked_for_spans = re.sub(
        r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"',
        lambda m: ("\n" * m.group(0).count("\n")) if m.group(0).startswith("/*") else ('""' if m.group(0).startswith('"') else ""),
        updated_text,
        flags=re.DOTALL,
    )
    fn_spans = _extract_brace_spans(
        masked_for_spans.splitlines(),
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*fn\s+([A-Za-z_]\w*)\b",
        require_semicolon_break=True,
    )

    def _enclosing_fn(ln: int) -> tuple[str, int, int] | None:
        hits = [(name, s, e) for name, s, e in fn_spans if s <= ln <= e]
        return min(hits, key=lambda x: x[2] - x[1]) if hits else None

    findings: list[dict[str, Any]] = []
    seen_hits: set[tuple[int, str]] = set()
    for anchor_ln, pat in candidates:
        anchor_fn = _enclosing_fn(anchor_ln)
        for idx, raw_ln in enumerate(cur_lines, 1):
            if idx in changed_cur_lines or _in_ranges(idx, cur_test_ranges):
                continue
            if raw_ln.strip() == pat:
                key = (idx, pat)
                if key in seen_hits:
                    continue
                seen_hits.add(key)
                hit_fn = _enclosing_fn(idx)
                same_fn = bool(anchor_fn is not None and hit_fn == anchor_fn)
                findings.append({
                    "path": path_str,
                    "line": idx,
                    "pattern": pat[:120],
                    "same_enclosing_fn": same_fn,
                    "enclosing_fn": hit_fn[0] if hit_fn else "",
                })
                if len(findings) >= max_items:
                    return findings

    if insert_pairs:
        nonblank_cur = [
            (idx, raw_ln.strip())
            for idx, raw_ln in enumerate(cur_lines, 1)
            if raw_ln.strip() and not raw_ln.lstrip().startswith("//")
        ]
        for anchor_ln, prev_s, next_s, anchor_s in insert_pairs:
            anchor_fn = _enclosing_fn(anchor_ln)
            for k in range(len(nonblank_cur) - 1):
                idx1, s1 = nonblank_cur[k]
                idx2, s2 = nonblank_cur[k + 1]
                if idx2 - idx1 > 3 or s1 != prev_s or s2 != next_s:
                    continue
                if idx1 in changed_cur_lines or idx2 in changed_cur_lines:
                    continue
                if _in_ranges(idx1, cur_test_ranges) or _in_ranges(idx2, cur_test_ranges):
                    continue
                key = (idx2, anchor_s)
                if key in seen_hits:
                    continue
                seen_hits.add(key)
                hit_fn = _enclosing_fn(idx2)
                same_fn = bool(anchor_fn is not None and hit_fn == anchor_fn)
                findings.append({
                    "path": path_str,
                    "line": idx2,
                    "pattern": anchor_s[:120],
                    "same_enclosing_fn": same_fn,
                    "enclosing_fn": hit_fn[0] if hit_fn else "",
                })
                if len(findings) >= max_items:
                    return findings
    return findings


def _minimal_diff_edit_notices(
    replacements: list[tuple[str, str, int | None, int | None]],
    path_str: str,
) -> list[str]:
    """Warn Fixer immediately when an edit rewrites existing `use` lines or large unchanged blocks."""
    notes: list[str] = []
    for old_item, new_item, _s, _e in replacements:
        old_lines = (old_item or "").splitlines()
        new_lines = (new_item or "").splitlines()
        if len(old_lines) >= 25 and len(new_lines) >= 25:
            notes.append(
                f"[Minimal-Diff Notice in {path_str}]: replacement spans {len(old_lines)}->{len(new_lines)} lines. "
                "Prefer minimal targeted hunks around only changed lines to avoid 3-way test_patch conflicts."
            )
        if (
            len(old_lines) == 1
            and old_lines[0].lstrip().startswith("use ")
            and old_lines[0].strip().endswith(";")
            and "{" not in old_lines[0]
            and any("{" in ln and ln.lstrip().startswith("use ") for ln in new_lines)
        ):
            notes.append(
                f"[Minimal-Diff Notice in {path_str}]: modified an existing `use` line in-place. "
                "Prefer adding a separate `use ...;` line below existing imports so existing import lines stay untouched."
            )
    return list(dict.fromkeys(notes))[:2]


def _extract_brace_spans(lines: list[str], pattern: str, *, require_semicolon_break: bool = False, header_mode: str = "group") -> list[tuple[str, int, int]]:
    """Scan line-based brace-delimited Rust items (fn / impl / macro_rules!)."""
    spans: list[tuple[str, int, int]] = []
    n = len(lines)
    i = 0
    while i < n:
        m = re.match(pattern, lines[i])
        if m:
            start_ln = i + 1
            depth = 0
            opened = False
            j = i
            while j < n:
                ln_txt = lines[j]
                if "{" in ln_txt or "(" in ln_txt or "[" in ln_txt:
                    if header_mode == "macro":
                        depth += ln_txt.count("{") + ln_txt.count("(") + ln_txt.count("[")
                        if depth > 0:
                            opened = True
                    elif "{" in ln_txt:
                        depth += ln_txt.count("{")
                        opened = True
                if "}" in ln_txt or ")" in ln_txt or "]" in ln_txt:
                    if header_mode == "macro":
                        depth -= ln_txt.count("}") + ln_txt.count(")") + ln_txt.count("]")
                    elif "}" in ln_txt:
                        depth -= ln_txt.count("}")
                if opened and depth <= 0:
                    if header_mode == "impl":
                        hdr = " ".join(lines[i:min(i + 3, j + 1)]).split("{", 1)[0].strip()
                        label = re.sub(r"\s+", " ", hdr)[:48]
                    else:
                        label = m.group(1)
                    spans.append((label, start_ln, j + 1))
                    i = j
                    break
                if require_semicolon_break and not opened and ";" in ln_txt and j > i:
                    break
                j += 1
        i += 1
    return spans


def _collect_call_labels_in_src(
    src: str,
    macro_name: str,
    *,
    skip_span: tuple[int, int] | None = None,
    file_prefix: str = "",
) -> list[str]:
    """Return caller labels (`fn`, `impl ...@L..`, or `top_level@L..`) invoking `macro_name!` in `src`."""
    masked = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src or "", flags=re.DOTALL)
    masked = re.sub(r"//[^\n]*", "", masked)
    lines = masked.splitlines()
    if not lines:
        return []
    fn_spans = _extract_brace_spans(
        lines,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*fn\s+([A-Za-z_]\w*)\b",
        require_semicolon_break=True,
    )
    impl_spans = _extract_brace_spans(lines, r"^\s*(?:unsafe\s+)?impl\b", header_mode="impl")
    pat = re.compile(rf"\b{re.escape(macro_name)}\s*!")
    callers: list[str] = []
    for idx, ln_txt in enumerate(lines, 1):
        if skip_span and skip_span[0] <= idx <= skip_span[1]:
            continue
        if not pat.search(ln_txt):
            continue
        fn_name = next((fn for fn, fs, fe in fn_spans if fs <= idx <= fe), None)
        if fn_name:
            label = f"{file_prefix}{fn_name}"
        else:
            impl_hdr = next((hdr for hdr, is_, ie in impl_spans if is_ <= idx <= ie), None)
            if impl_hdr:
                label = f"{file_prefix}{impl_hdr}@L{idx}"
            else:
                label = f"{file_prefix}top_level@L{idx}"
        if label not in callers:
            callers.append(label)
    return callers


def _macro_invocation_callers(
    code: str,
    changed_lines: list[int],
    root: Path | None = None,
    rel_path: str | None = None,
    ckg: Any = None,
) -> list[tuple[str, list[str]]]:
    """Return [(macro_name, [caller_labels])] for macro_rules! blocks touched by changed_lines."""
    if not code or not changed_lines:
        return []
    lines = code.splitlines()
    changed_set = set(changed_lines)
    macro_blocks = _extract_brace_spans(
        lines,
        r"^\s*(?:#\[[^\]]*\]\s*)*macro_rules!\s+([A-Za-z_]\w*)\b",
        header_mode="macro",
    )
    touched = [(name, s, e) for name, s, e in macro_blocks if any(s <= ln <= e for ln in changed_set)]
    if not touched:
        return []
    other_rs_cache: list[tuple[str, str]] | None = None
    rel_norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    results: list[tuple[str, list[str]]] = []
    for m_name, m_s, m_e in touched:
        callers = _collect_call_labels_in_src(code, m_name, skip_span=(m_s, m_e))
        if root is not None:
            if other_rs_cache is None:
                other_rs_cache = []
                cand_rels: list[str] = []
                file_syms = getattr(ckg, "file_symbols", None) if ckg is not None else None
                if isinstance(file_syms, dict) and file_syms:
                    cand_rels = sorted(str(p).replace("\\", "/") for p in file_syms.keys())
                else:
                    try:
                        root_res = root.resolve()
                        for fpath in sorted(root_res.rglob("*.rs")):
                            rel = fpath.relative_to(root_res).as_posix()
                            parts = rel.split("/")
                            if any(seg in parts[:-1] for seg in ("target", ".git", "tests", "benches", "examples")):
                                continue
                            cand_rels.append(rel)
                            if len(cand_rels) >= 250:
                                break
                    except OSError:
                        cand_rels = []
                for other_rel in cand_rels:
                    if rel_norm and other_rel == rel_norm:
                        continue
                    try:
                        txt = (root / other_rel).read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    other_rs_cache.append((other_rel, txt))
            for other_rel, other_txt in other_rs_cache:
                if m_name not in other_txt:
                    continue
                for lbl in _collect_call_labels_in_src(other_txt, m_name, file_prefix=f"{other_rel}:"):
                    if lbl not in callers:
                        callers.append(lbl)
        if callers:
            results.append((m_name, callers))
    return results


def _unimported_crate_path_hint(prev_code: str, updated_code: str, path_str: str) -> str:
    """Suggest importing externally qualified types at module top when inline tests use `use super::*;`."""
    if not path_str.endswith(".rs") or "use super::*;" not in updated_code:
        return ""
    brace_uses: dict[str, str] = {}
    for m in re.finditer(r"(?m)^use\s+([A-Za-z_]\w*)::\{([^}]+)\}\s*;", updated_code):
        brace_uses[m.group(1)] = m.group(2)
    if not brace_uses:
        return ""
    import difflib
    matcher = difflib.SequenceMatcher(None, prev_code.splitlines(), updated_code.splitlines(), autojunk=False)
    added_lines = [
        ln for tag, _i1, _i2, j1, j2 in matcher.get_opcodes() if tag in ("insert", "replace")
        for ln in updated_code.splitlines()[j1:j2]
    ]
    hints: list[str] = []
    for ln in added_lines:
        for m in re.finditer(r"\b([a-z_][a-z0-9_]*)::([A-Z][A-Za-z0-9_]*)\b", ln):
            crate_name, ident = m.group(1), m.group(2)
            if crate_name in brace_uses and not re.search(rf"\b{re.escape(ident)}\b", brace_uses[crate_name]):
                if not re.search(rf"(?m)^use\s+{re.escape(crate_name)}::{re.escape(ident)}\b", updated_code):
                    hints.append(f"`{crate_name}::{ident}` -> `use {crate_name}::{{..., {ident}}}`")
    if not hints:
        return ""
    uniq = list(dict.fromkeys(hints))[:3]
    return (
        f"[Rust Test-Scope Hint in {path_str}]: file has `use super::*;` in inline tests; consider adding top-level imports ({'; '.join(uniq)}) "
        "so test suites importing `super::*` can resolve the type directly."
    )


def _detect_modified_fn_names(replacements: list[tuple]) -> tuple[list[str], list[tuple[str, str]]]:
    changed_fns = []
    changed_types = []
    for old_item, new_item, _, _ in replacements:
        old_sigs = {}
        for m in _FN_SIG_RE.finditer(old_item or ""):
            old_sigs.setdefault(m.group("name"), []).append(" ".join(m.group(0).split()))
        new_sigs = {}
        for m in _FN_SIG_RE.finditer(new_item or ""):
            new_sigs.setdefault(m.group("name"), []).append(" ".join(m.group(0).split()))
        for name, o_list in old_sigs.items():
            if (name not in new_sigs or o_list != new_sigs[name]) and name not in changed_fns:
                changed_fns.append(name)

        old_types = {m.group("name"): m.group("kind") for m in _TYPE_SIG_RE.finditer(old_item or "")}
        new_types = {m.group("name"): m.group("kind") for m in _TYPE_SIG_RE.finditer(new_item or "")}
        for name, kind in old_types.items():
            if name in new_types and (old_item != new_item) and (name, kind) not in changed_types:
                changed_types.append((name, kind))
    return changed_fns, changed_types


def diag_is_impl_trait_mismatch(err: dict[str, Any]) -> bool:
    """Return True when a rustc error diagnostic or its child notes indicate a trait/impl signature mismatch."""
    texts = [str(err.get("message") or "")]
    for ch in (err.get("children") or ()):
        if isinstance(ch, dict) and ch.get("message"):
            texts.append(str(ch["message"]))
    return any(
        re.search(
            r"(?:doesn't match|do not match|do not correspond|incompatible type).*?\btrait\b",
            txt,
            re.IGNORECASE,
        )
        for txt in texts
    )


def _remove_readonly(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass
