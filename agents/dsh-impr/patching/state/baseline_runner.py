"""Baseline checks, existing-test smoke runner, and post-strip verification."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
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

_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_cargo_support = _loader.load_locate_module("patching/cargo_support.py")
_sandbox_mod = _loader.load_locate_module("patching/state/sandbox.py")

_CFG = _config_mod.DEFAULT_CONFIG
_CARGO_PACKAGE_SECTION_RE = _regex_mod.CARGO_PACKAGE_SECTION_RE
_CARGO_NAME_FIELD_RE = _regex_mod.CARGO_NAME_FIELD_RE
_LIBTEST_RUNNING_TESTS_RE = _cargo_support._LIBTEST_RUNNING_LINE_RE
_LIBTEST_SUMMARY_LINE_RE = _cargo_support._LIBTEST_SUMMARY_LINE_RE
LibtestOutputParser = _cargo_support.LibtestOutputParser
CargoCommandBuilder = _cargo_support.CargoCommandBuilder
WorkspaceOverlayContext = _sandbox_mod.WorkspaceOverlayContext

_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_changed_line_numbers = _syntax._changed_line_numbers
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_extract_cargo_json_diagnostics = _syntax._extract_cargo_json_diagnostics
_extract_diff_symbol_tokens = _syntax._extract_diff_symbol_tokens
_extract_smoke_failure_details = _syntax._extract_smoke_failure_details
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_format_diagnostics_summary = _syntax._format_diagnostics_summary
_is_pure_insta_snapshot_failure = _syntax._is_pure_insta_snapshot_failure
_manifest_declares_no_std = _syntax._manifest_declares_no_std
_manifest_has_targets = _syntax._manifest_has_targets
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_smoke_environment_failure = _syntax._smoke_environment_failure
_snapshot_hunks_differ = _syntax._snapshot_hunks_differ
is_env_dependency_blocker = _syntax.is_env_dependency_blocker


def select_reduced_tests(
    state: Any,
    selected_paths: list[str] | list[Path] | None = None,
    seed_symbols: list[str] | tuple[str, ...] = (),
    *,
    max_hops: int = 2,
) -> dict[str, Any]:
    if state.ckg is None:
        return {}
    rel_files = [
        p.as_posix() if isinstance(p, Path) else str(p)
        for p in (selected_paths if selected_paths is not None else state.changed_paths())
        if str(p).endswith(".rs")
    ]
    syms = [str(s).strip() for s in (seed_symbols or ()) if str(s).strip()]
    if not syms and rel_files:
        seen_syms: set[str] = set()
        for rel in rel_files:
            orig = state.originals.get(Path(rel))
            if orig is None:
                orig = state.originals.get(rel)
            cur_path = (state.root / rel).resolve()
            if orig is None or not cur_path.is_file():
                continue
            try:
                old_text = orig[0].decode("utf-8", errors="replace")
                new_text = cur_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            changed_lines = set(_changed_line_numbers(old_text, new_text))
            if not changed_lines:
                continue
            parsed = state.ckg.get_parsed_file(cur_path)
            if parsed is None:
                continue
            for item in parsed.items:
                if item.get("is_test"):
                    continue
                if item.get("kind") not in ("fn", "struct", "enum", "trait", "type", "const", "static", "macro"):
                    continue
                start = int(item.get("line") or 0)
                end = int(item.get("end_line") or start)
                name = str(item.get("name") or "").strip()
                if name and name not in seen_syms and any(start <= ln <= end for ln in changed_lines):
                    seen_syms.add(name)
                    syms.append(name)
    try:
        return state.ckg.select_tests_for_slice(
            slice_symbols=syms,
            slice_files=rel_files,
            max_hops=max_hops,
        )
    except Exception:
        return {}


def scan_package_manifests(state: Any) -> dict[str, Path]:
    mapping = {}
    root = state.root.resolve()
    for manifest in root.glob("**/Cargo.toml"):
        if any(part in (".git", "target") for part in manifest.parts):
            continue
        try:
            content = manifest.read_text(encoding="utf-8", errors="replace")
            m_sec = _CARGO_PACKAGE_SECTION_RE.search(content)
            if m_sec:
                m_name = _CARGO_NAME_FIELD_RE.search(m_sec.group(1))
                if m_name:
                    mapping[m_name.group(1)] = manifest.resolve()
        except Exception:
            continue
    return mapping


def get_package_manifest(state: Any, package: str) -> Path | None:
    if state._package_manifests_cache is None:
        state._package_manifests_cache = state._scan_package_manifests()
    return state._package_manifests_cache.get(package)


def resolve_manifest_target(state: Any, manifest_path: str = "Cargo.toml", package: str = "") -> Path:
    manifest = (state.root / manifest_path).resolve()
    if package:
        pkg_manifest = state._get_package_manifest(package)
        if pkg_manifest is not None:
            return pkg_manifest
        if manifest.is_file():
            return manifest
        return (state.root / f"__unknown_pkg_{package}__").resolve()
    return manifest


def find_downstream_workspace_packages(state: Any, modified_manifests: list[Path]) -> list[str]:
    root = state.root.resolve()
    ws_manifest = root / "Cargo.toml"
    if not ws_manifest.is_file():
        return []
    try:
        ws_text = ws_manifest.read_text(encoding="utf-8", errors="replace")
        if "[workspace]" not in ws_text:
            return []
    except OSError:
        return []

    if state._workspace_deps_cache is None:
        try:
            res = subprocess.run(
                ["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline", "--manifest-path", str(ws_manifest)],
                cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=_CFG.patching.cargo_metadata_timeout_sec, env=state.rust_env,
            )
            if res.returncode != 0:
                return []
            state._workspace_deps_cache = json.loads(res.stdout)
        except Exception:
            return []

    meta = state._workspace_deps_cache
    members = set(meta.get("workspace_members", []))
    pkgs = [p for p in meta.get("packages", []) if p.get("id") in members]
    modified_resolved = {m.resolve() for m in modified_manifests}
    modified_names = {
        p["name"] for p in pkgs
        if Path(p["manifest_path"]).resolve() in modified_resolved
    }
    if not modified_names:
        return []

    normal_downstream = []
    dev_downstream = []
    for p in pkgs:
        if p["name"] in modified_names:
            continue
        normal_deps = {d.get("name") for d in p.get("dependencies", []) if d.get("kind") in (None, "normal")}
        if normal_deps & modified_names:
            normal_downstream.append(p["name"])
            continue
        dev_deps = {d.get("name") for d in p.get("dependencies", []) if d.get("kind") == "dev"}
        if dev_deps & modified_names:
            dev_downstream.append(p["name"])
    return (normal_downstream + dev_downstream)[:15]


def check_existing_tests_compile_warning(state: Any, valid_manifests: list[Path]) -> str:
    """Non-blocking check of existing test targets to warn if signature changes broke callers."""
    if not shutil.which("cargo") or not valid_manifests:
        return ""
    root = state.root.resolve()
    warnings = []
    untouched_notices: list[str] = []
    for manifest in sorted(valid_manifests)[:2]:
        cmd = ["cargo", "check", "--tests", "--manifest-path", str(manifest)]
        try:
            res = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                timeout=_CFG.patching.existing_tests_compile_timeout_sec, env=state.rust_env,
            )
        except subprocess.TimeoutExpired:
            continue
        if res.returncode != 0:
            combined = f"{res.stdout or ''}\n{res.stderr or ''}"
            rel_m = manifest.relative_to(root).as_posix() if manifest.is_relative_to(root) else str(manifest)
            if _compile_errors_only_in_untouched_inline_tests(
                root, combined, state.originals,
                state._issue_contract or None, state._issue_text,
                compat_mode=getattr(state, "_test_compat_mode", "contract_scoped"),
                ckg=getattr(state, "ckg", None),
            ):
                untouched_notices.append(rel_m)
                continue
            err_line = (res.stderr.strip() or res.stdout.strip()).splitlines()[-10:]
            warnings.append(f"{rel_m}: " + " | ".join(err_line)[-400:])

    untouched_msg = (
        f"\nNote: untouched inline #[cfg(test)] target(s) in {', '.join(untouched_notices)} hit "
        "struct-literal/signature adaptation errors (e.g. E0063/E0560) under 'cargo check --tests' "
        "(non-blocking when this public field/signature change was explicitly requested; confirm no unintended API break occurred).\n"
        if untouched_notices
        else ""
    )
    if not warnings:
        return untouched_msg
    return (
        "\nWarning: existing test target(s) failed 'cargo check --tests' (non-blocking). "
        "Check whether your edits unintentionally broke existing callers:\n"
        + "\n".join(warnings)
        + "\n"
        + untouched_msg
    )


def compare_command_against_baseline(
    state: Any,
    command: list[str],
    failed_tests: list[str] | None = None,
    details_text: str = "",
    timeout: float = _CFG.patching.baseline_cmd_timeout_sec,
    preserve_paths: set[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Re-run a failing cargo test command on unpatched files to distinguish new regressions from pre-existing failures."""
    info: dict[str, Any] = {
        "baseline_status": "unknown",
        "classification": "unknown",
        "baseline_failed_tests": [],
        "new_failed_tests": [],
        "details_notes": [],
        "baseline_label": "",
    }
    failed_list = list(failed_tests or [])
    preserve_norm = {
        str(p).replace("\\", "/").lstrip("./")
        for p in (preserve_paths or ())
        if p
    }
    has_candidate_edits = bool(state.originals)
    if not command or not has_candidate_edits:
        return info
    root = state.root.resolve()
    try:
        with WorkspaceOverlayContext.unpatched_baseline(
            state,
            root,
            reset_mtime=True,
            restore_git_tracked_on_exit=True,
            preserve_paths=preserve_norm,
        ):
            state._restore_non_original_git_tracked(root, preserve_paths=preserve_norm)
            baseline_res = subprocess.run(
                command, cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=max(1.0, float(timeout)), env=state.rust_env,
            )
            baseline_executed = LibtestOutputParser.parse_executed_count(baseline_res.stdout)
            if baseline_res.returncode == 0 and baseline_executed:
                info["baseline_status"] = "passed"
                info["classification"] = "code"
            elif baseline_res.returncode != 0 and not _smoke_environment_failure(baseline_res.stdout, baseline_res.stderr):
                info["baseline_status"] = "failed"
                baseline_failures = LibtestOutputParser.parse_failed_tests(baseline_res.stdout)
                info["baseline_failed_tests"] = baseline_failures
                if failed_list and baseline_failures:
                    new_failed = sorted(set(failed_list) - set(baseline_failures))
                    info["new_failed_tests"] = new_failed
                    if new_failed:
                        info["classification"] = "code"
                    elif _snapshot_hunks_differ(details_text, baseline_res.stdout):
                        info["classification"] = "code"
                        info["new_failed_tests"] = list(failed_list)
                        info["details_notes"].append(
                            "The same tests fail on the unpatched baseline, but their "
                            "snapshot output differs, so the patch changed the rendered result."
                        )
                    else:
                        info["classification"] = "unknown"
                        info["details_notes"].append(
                            "The unpatched baseline fails the same tests with the same output, so this "
                            "failure is NOT confirmed pre-existing: it is unconfirmed, and the patch "
                            "cannot be cleared by it alone."
                        )
                    info["details_notes"].append("Compared failed test names with the unpatched baseline.")
                else:
                    info["classification"] = "unknown"
                    info["details_notes"].append("Baseline also failed; individual failures could not be compared.")
                if info["classification"] == "unknown":
                    info["baseline_label"] = "BASELINE_UNCONFIRMED_NOT_PREEXISTING"
            else:
                info["baseline_status"] = "unknown"
                info["classification"] = "unknown"
                info["details_notes"].append("Baseline rerun did not produce a reliable comparison.")
    except subprocess.TimeoutExpired:
        info["baseline_status"] = "unknown"
        info["classification"] = "unknown"
        info["details_notes"].append("Baseline rerun timed out; this result is not attributed to the patch.")
    except OSError as exc:
        info["baseline_status"] = "unknown"
        info["classification"] = "unknown"
        info["details_notes"].append(f"Baseline rerun could not execute: {exc}")
    return info


def _smoke_feature_cfg_for_manifest(state: Any, manifest_rel: str) -> dict[str, Any] | None:
    """Reuse explicit Cargo feature flags from Fixer's latest passing target on the same manifest."""
    cur_rev = getattr(state, "_revision", None)
    norm_target = manifest_rel.lstrip("./")
    for entry in reversed(getattr(state, "_executed_test_targets", []) or []):
        if not isinstance(entry, dict) or entry.get("status") != "passed":
            continue
        obs = entry.get("observed_revision")
        if cur_rev is not None and obs not in (None, cur_rev):
            continue
        entry_mf = Path(str(entry.get("manifest") or "Cargo.toml")).as_posix().lstrip("./")
        if entry_mf != norm_target:
            continue
        if entry.get("features") or entry.get("all_features") or entry.get("no_default_features"):
            return {
                "features": list(entry.get("features") or []),
                "all_features": bool(entry.get("all_features")),
                "no_default_features": bool(entry.get("no_default_features")),
            }
    return None


def _build_smoke_commands_for_manifest(
    state: Any,
    root: Path,
    manifest: Path,
    selected_paths: list[Path],
    rec_targets: list[dict[str, Any]],
) -> tuple[list[str], list[tuple[list[str], str]], str]:
    manifest_rel = manifest.relative_to(root).as_posix()
    common = ["cargo", "test", "--manifest-path", str(manifest)]
    _append_cargo_feature_flags(common, _smoke_feature_cfg_for_manifest(state, manifest_rel))

    commands: list[tuple[list[str], str]] = []
    test_dir = manifest.parent / "tests"
    targets = sorted(p.stem for p in test_dir.glob("*.rs") if p.is_file()) if test_dir.is_dir() else []
    target_set = set(targets)
    path_tokens = {
        tok for p in selected_paths
        for tok in re.split(r"[_/.-]+", p.as_posix().lower())
        if len(tok) >= 3 and tok not in ("src", "lib", "mod", "main", "tests", "rs")
    }
    tokens = path_tokens | _extract_diff_symbol_tokens(state, selected_paths)
    if rec_targets:
        lib_added = 0
        test_added = 0
        for rec in rec_targets:
            tf = str(rec.get("test_filter") or "").strip()
            if rec.get("lib") and lib_added < 2:
                cmd = common + ["--lib"] + ([tf] if tf else [])
                label = f"lib:{tf}" if tf else "lib"
                if all(lbl != label for _, lbl in commands):
                    commands.append((cmd, label))
                    lib_added += 1
            elif rec.get("test_target") and rec["test_target"] in target_set and test_added < 6:
                tname = rec["test_target"]
                cmd = common + ["--test", tname] + ([tf] if tf else [])
                label = f"test:{tname}"
                if all(lbl != label for _, lbl in commands):
                    commands.append((cmd, label))
                    test_added += 1
        if targets and tokens:
            extra_matched = sorted(
                name for name in targets
                if any(tok in name.lower() for tok in tokens)
                and not any(lbl == f"test:{name}" and cmd[-1] == name for cmd, lbl in commands)
            )[:2]
            for tname in extra_matched:
                commands.append((common + ["--test", tname], f"test:{tname}"))

    if not commands:
        if (manifest.parent / "src/lib.rs").is_file():
            commands.append((common + ["--lib"], "lib"))
        if targets:
            related = {name for name in targets if any(tok in name.lower() for tok in tokens)}
            integration_targets = {name for name in targets if "integration" in name.lower()}
            related.update(integration_targets)
            selected_text = " ".join(str(path).lower() for path in selected_paths)
            if not related and any(token in selected_text for token in ("template", "build.rs", "installer", "snapshot")):
                related.update(targets[:5])
            if not related:
                related.update(targets if len(targets) <= 5 else targets[:5])
            related_non_integration = related - integration_targets
            if not related_non_integration:
                related_non_integration = set(targets[:5]) - integration_targets
            selected_targets = sorted(integration_targets) + sorted(related_non_integration)[:5]
            for target_name in selected_targets:
                commands.append((common + ["--test", target_name], f"test:{target_name}"))
    return common, commands, manifest_rel


def run_existing_test_smoke(
    state: Any,
    selected_paths: list[Path],
    timeout: int = _CFG.patching.smoke_test_timeout_sec,
) -> list[dict]:
    """Run a small set of existing test targets to catch regressions in untouched suites."""
    if not shutil.which("cargo") or not selected_paths:
        return []
    cache_key = (state._revision, tuple(sorted(str(p) for p in selected_paths)), timeout)
    if state._existing_test_smoke_cache and state._existing_test_smoke_cache[0] == cache_key:
        return [dict(item) for item in state._existing_test_smoke_cache[1]]
    root = state.root.resolve()
    manifests = set()
    for rel in selected_paths:
        cur = (root / rel).parent
        while cur != root.parent:
            if (cur / "Cargo.toml").is_file():
                manifests.add((cur / "Cargo.toml").resolve())
                break
            cur = cur.parent
    manifests = [m for m in manifests if _manifest_has_targets(m)]
    if not manifests:
        return []

    results: list[dict] = []
    baseline_candidates: list[tuple[dict, list[str], Path]] = []
    reduced = state.select_reduced_tests(selected_paths)
    rec_by_manifest: dict[str, list[dict[str, Any]]] = {}
    for rec in reduced.get("recommended_targets") or ():
        m_rel = Path(str(rec.get("manifest_path") or "Cargo.toml")).as_posix()
        rec_by_manifest.setdefault(m_rel, []).append(rec)

    already_passed_unfiltered: dict[tuple[str, str], dict[str, Any]] = {}
    cur_rev = getattr(state, "_revision", None)
    for item in (getattr(state, "_executed_test_targets", []) or []):
        if not isinstance(item, dict) or item.get("status") != "passed":
            continue
        obs = item.get("observed_revision")
        if cur_rev is not None and obs not in (None, cur_rev):
            continue
        if str(item.get("filter") or "").strip():
            continue
        tgt_lbl = str(item.get("target") or "").strip()
        exec_cnt = int(item.get("executed") or 0)
        if not tgt_lbl or (exec_cnt <= 0 and tgt_lbl != "doc"):
            continue
        mf_norm = Path(str(item.get("manifest") or "Cargo.toml")).as_posix().lstrip("./")
        norm_tgt = tgt_lbl if (tgt_lbl in ("lib", "doc", "tests", "default") or tgt_lbl.startswith("test:")) else f"test:{tgt_lbl}"
        already_passed_unfiltered[(mf_norm, norm_tgt)] = item

    try:
        state._restore_non_original_git_tracked(root)
        for manifest in sorted(manifests)[:2]:
            m_rel_key = manifest.relative_to(root).as_posix()
            common, commands, manifest_rel = _build_smoke_commands_for_manifest(
                state, root, manifest, selected_paths, rec_by_manifest.get(m_rel_key, [])
            )
            prior_set = set(state._last_failed_smoke_targets or ())
            filtered_commands = []
            for command, target in commands:
                matched = already_passed_unfiltered.get((manifest_rel.lstrip("./"), target))
                if matched is not None and f"{manifest_rel}::{target}" not in prior_set:
                    results.append({
                        "manifest": str(manifest.relative_to(root)),
                        "target": target,
                        "command_hint": " ".join(
                            part if part != str(manifest) else manifest.relative_to(root).as_posix()
                            for part in command
                        ),
                        "status": "passed",
                        "classification": "unknown",
                        "baseline_status": None,
                        "tests_executed": max(1, int(matched.get("executed") or 1)),
                        "failed_tests": [],
                        "details": "Reused unfiltered cargo_test run passed at current revision",
                        "observed_revision": state._revision,
                    })
                    continue
                filtered_commands.append((command, target))
            commands = filtered_commands
            if not commands:
                continue
            if prior_set and commands:
                commands.sort(
                    key=lambda item: 0 if f"{manifest_rel}::{item[1]}" in prior_set else 1
                )

            def _run_one_smoke(command: list[str], target: str) -> bool:
                if target in state._slow_smoke_targets:
                    results.append({
                        "manifest": str(manifest.relative_to(root)),
                        "target": target,
                        "status": "timeout",
                        "classification": "unknown",
                        "baseline_status": "unknown",
                        "tests_executed": 0,
                        "details": (
                            f"skipped: this target already exceeded {timeout}s in an earlier "
                            "smoke run during this session"
                        ),
                        "observed_revision": state._revision,
                    })
                    return False
                try:
                    res = subprocess.run(
                        command, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=timeout, env=state.rust_env,
                    )
                    executed = LibtestOutputParser.parse_executed_count(res.stdout)
                    environment_failure = _smoke_environment_failure(res.stdout, res.stderr) if res.returncode else False
                    combined_diag_text = f"{res.stdout or ''}\n{res.stderr or ''}"
                    if res.returncode and not environment_failure:
                        if hasattr(state, "evaluate_untouched_test_isolation_proof"):
                            smoke_proof = state.evaluate_untouched_test_isolation_proof(combined_diag_text)
                            untouched_inline_test_err = bool(smoke_proof.get("allowed"))
                        else:
                            smoke_proof = {}
                            untouched_inline_test_err = bool(
                                _compile_errors_only_in_untouched_inline_tests(
                                    root, combined_diag_text,
                                    state.originals,
                                    state._issue_contract or None, state._issue_text,
                                    compat_mode=getattr(state, "_test_compat_mode", "contract_scoped"),
                                    ckg=getattr(state, "ckg", None),
                                )
                            )
                    else:
                        smoke_proof = {}
                        untouched_inline_test_err = False
                    # Fallback once with --all-features when default smoke features fail purely to compile tests.
                    combined_out = f"{res.stdout or ''}\n{res.stderr or ''}"
                    if (
                        res.returncode
                        and executed == 0
                        and not environment_failure
                        and not untouched_inline_test_err
                        and "--all-features" not in command
                        and "--no-default-features" not in command
                        and ("error[E" in combined_out or "could not compile" in combined_out)
                    ):
                        insert_at = command.index(str(manifest)) + 1 if str(manifest) in command else len(command)
                        retry_cmd = [*command[:insert_at], "--all-features", *command[insert_at:]]
                        retry_res = subprocess.run(
                            retry_cmd, cwd=root, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout, env=state.rust_env,
                        )
                        retry_exec = LibtestOutputParser.parse_executed_count(retry_res.stdout)
                        if retry_res.returncode == 0 and retry_exec > 0 and not _smoke_environment_failure(retry_res.stdout, retry_res.stderr):
                            command = retry_cmd
                            res = retry_res
                            executed = retry_exec
                    snapshot_diff_only = bool(
                        res.returncode
                        and not environment_failure
                        and not untouched_inline_test_err
                        and _is_pure_insta_snapshot_failure(res.stdout or "", res.stderr or "")
                    )
                    details_msg = _extract_smoke_failure_details(res.stdout, res.stderr) if res.returncode else ""
                    if untouched_inline_test_err:
                        details_msg = (
                            "Compile error(s) occurred only inside untouched pre-existing test fixtures "
                            "(production targets verified by post-strip check; pre-existing test fixtures kept isolated). "
                            + details_msg
                        )[:600]
                    cmd_hint_parts = [
                        part if part != str(manifest) else manifest.relative_to(root).as_posix()
                        for part in command
                    ]
                    result = {
                        "manifest": str(manifest.relative_to(root)),
                        "target": target,
                        "command_hint": " ".join(cmd_hint_parts),
                        "status": (
                            "environment_error" if res.returncode and environment_failure
                            else "failed" if res.returncode
                            else "passed" if executed else "no_tests"
                        ),
                        "classification": (
                            "environment" if environment_failure
                            else "untouched_inline_test" if untouched_inline_test_err
                            else "snapshot_diff" if snapshot_diff_only
                            else "unknown"
                        ),
                        "baseline_status": (
                            "skipped_untouched_inline_test" if untouched_inline_test_err
                            else "unknown" if res.returncode
                            else None
                        ),
                        "tests_executed": executed,
                        "failed_tests": LibtestOutputParser.parse_failed_tests(res.stdout),
                        "details": details_msg,
                        "observed_revision": state._revision,
                    }
                    if snapshot_diff_only:
                        result["snapshot_hunks"] = _extract_snapshot_diff_hunks(res.stdout or "", limit=1800)
                    if untouched_inline_test_err and smoke_proof:
                        result["isolation_proof"] = smoke_proof
                    results.append(result)
                    if result["status"] == "failed" and not untouched_inline_test_err:
                        narrow_cmd = _narrow_smoke_baseline_command(command, result["failed_tests"])
                        if f"{manifest_rel}::{target}" in prior_set:
                            was_snap = result.get("classification") == "snapshot_diff"
                            binfo_fast = state.compare_command_against_baseline(
                                narrow_cmd,
                                result["failed_tests"],
                                details_text=result.get("details", ""),
                                timeout=timeout,
                            )
                            result["baseline_status"] = binfo_fast["baseline_status"]
                            result["classification"] = (
                                "snapshot_diff"
                                if was_snap and binfo_fast["classification"] == "code"
                                else binfo_fast["classification"]
                            )
                            if binfo_fast["baseline_failed_tests"]:
                                result["baseline_failed_tests"] = binfo_fast["baseline_failed_tests"]
                            if binfo_fast["new_failed_tests"]:
                                result["new_failed_tests"] = binfo_fast["new_failed_tests"]
                            if binfo_fast["baseline_label"]:
                                result["baseline_label"] = binfo_fast["baseline_label"]
                            for note in binfo_fast["details_notes"]:
                                result["details"] += f"\n{note}"
                            if result["classification"] == "code":
                                return True
                        else:
                            baseline_candidates.append((result, narrow_cmd, manifest))
                except subprocess.TimeoutExpired:
                    state._slow_smoke_targets.add(target)
                    results.append({
                        "manifest": str(manifest.relative_to(root)),
                        "target": target,
                        "status": "timeout",
                        "classification": "unknown",
                        "baseline_status": "unknown",
                        "tests_executed": 0,
                        "details": f"cargo test exceeded {timeout}s; completion is unknown",
                        "observed_revision": state._revision,
                    })
                except OSError as exc:
                    results.append({
                        "manifest": str(manifest.relative_to(root)),
                        "target": target,
                        "status": "environment_error",
                        "classification": "environment",
                        "baseline_status": "unknown",
                        "tests_executed": 0,
                        "details": f"unable to execute cargo: {exc}",
                        "observed_revision": state._revision,
                    })
                return False

            priority_cmds = [item for item in commands if f"{manifest_rel}::{item[1]}" in prior_set]
            remaining_cmds = [item for item in commands if f"{manifest_rel}::{item[1]}" not in prior_set]
            if any(_run_one_smoke(command, target) for command, target in priority_cmds):
                continue

            def _is_batchable_cmd(cmd: list[str], tgt: str) -> bool:
                return (
                    (tgt == "lib" and len(cmd) >= 1 and cmd[-1] == "--lib")
                    or (tgt.startswith("test:") and len(cmd) >= 2 and cmd[-2] == "--test" and tgt == f"test:{cmd[-1]}")
                )

            batchable = [
                (cmd, tgt) for cmd, tgt in remaining_cmds
                if tgt not in state._slow_smoke_targets and _is_batchable_cmd(cmd, tgt)
            ]
            non_batch = [(cmd, tgt) for cmd, tgt in remaining_cmds if (cmd, tgt) not in batchable]
            batch_ok = False
            if len(batchable) >= 2:
                batch_cmd = list(common) + ["--no-fail-fast"]
                for _bcmd, btgt in batchable:
                    if btgt == "lib":
                        batch_cmd.append("--lib")
                    else:
                        batch_cmd.extend(["--test", btgt[5:]])
                try:
                    b_res = subprocess.run(
                        batch_cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=timeout, env=state.rust_env,
                    )
                    b_exec = LibtestOutputParser.parse_executed_count(b_res.stdout)
                    if b_res.returncode == 0 and b_exec > 0 and not _smoke_environment_failure(b_res.stdout, b_res.stderr):
                        per_target_exec: dict[str, int] = {}
                        cur_tgt: str | None = None
                        for ln in (b_res.stdout or "").splitlines():
                            if "Running unittests " in ln and "lib.rs" in ln:
                                cur_tgt = "lib"
                            elif "Running " in ln:
                                m_run = re.search(r"Running\s+tests[/\\](?:[^/\\\s]+[/\\])*([^\s/\\.]+)\.rs\b", ln)
                                if m_run:
                                    cur_tgt = f"test:{m_run.group(1)}"
                            else:
                                m_tr = re.match(r"test result:\s+ok\.\s+(\d+)\s+passed;\s+\d+\s+failed", ln.strip())
                                if m_tr and cur_tgt is not None:
                                    per_target_exec[cur_tgt] = per_target_exec.get(cur_tgt, 0) + int(m_tr.group(1))
                                    cur_tgt = None
                        for _bcmd, btgt in batchable:
                            t_exec = per_target_exec.get(btgt, b_exec if not per_target_exec else 0)
                            results.append({
                                "manifest": str(manifest.relative_to(root)),
                                "target": btgt,
                                "status": "passed" if t_exec > 0 else "no_tests",
                                "classification": "unknown",
                                "baseline_status": None,
                                "tests_executed": t_exec,
                                "failed_tests": [],
                                "details": "",
                                "observed_revision": state._revision,
                            })
                        batch_ok = True
                except (OSError, subprocess.TimeoutExpired):
                    batch_ok = False
                if not batch_ok:
                    state._restore_non_original_git_tracked(root)
            for command, target in (non_batch if batch_ok else remaining_cmds):
                _run_one_smoke(command, target)

        manifest_deadlines: dict[Path, float] = {}
        for result, command, manifest in baseline_candidates:
            deadline = manifest_deadlines.setdefault(manifest, time.monotonic() + max(1, timeout))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            was_snapshot_diff = result.get("classification") == "snapshot_diff"
            binfo = state.compare_command_against_baseline(
                command,
                result["failed_tests"],
                details_text=result.get("details", ""),
                timeout=remaining,
            )
            result["baseline_status"] = binfo["baseline_status"]
            result["classification"] = (
                "snapshot_diff"
                if was_snapshot_diff and binfo["classification"] == "code"
                else binfo["classification"]
            )
            if binfo["baseline_failed_tests"]:
                result["baseline_failed_tests"] = binfo["baseline_failed_tests"]
            if binfo["new_failed_tests"]:
                result["new_failed_tests"] = binfo["new_failed_tests"]
            elif binfo["baseline_status"] == "failed" and result["failed_tests"] and binfo["baseline_failed_tests"]:
                result["new_failed_tests"] = []
            if binfo["baseline_label"]:
                result["baseline_label"] = binfo["baseline_label"]
            for note in binfo["details_notes"]:
                result["details"] += f"\n{note}"
    finally:
        state._restore_non_original_git_tracked(root)

    state._last_failed_smoke_targets = [
        f"{item['manifest']}::{item['target']}"
        for item in results
        if item.get("status") == "failed" and item.get("classification") not in ("environment", "untouched_inline_test")
    ]
    state._existing_test_smoke_cache = (cache_key, [dict(item) for item in results])
    return results


def compare_workspace_compile_with_baseline(
    state: Any,
    command: list[str],
    timeout: int = _CFG.patching.baseline_compile_timeout_sec,
) -> dict:
    root = state.root.resolve()
    use_json = "--message-format=json" in command
    try:
        result = subprocess.run(
            command, cwd=root, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, env=state.rust_env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "inconclusive", "details": f"Workspace compile check could not complete: {exc}", "diagnostics": []}
    if result.returncode == 0:
        return {"status": "passed", "details": "", "diagnostics": []}
    diagnostics = _extract_cargo_json_diagnostics(result.stdout) if use_json else []
    failure = (
        _format_diagnostics_summary(diagnostics, result.stderr, limit=3000)
        if diagnostics
        else (result.stderr.strip() or result.stdout.strip())[-3000:]
    )
    if _smoke_environment_failure(result.stdout, result.stderr):
        return {
            "status": "inconclusive",
            "details": f"Workspace compile check encountered an environment failure: {failure}",
            "diagnostics": diagnostics,
        }

    lock_modified = any(p.name == "Cargo.lock" for p in state.originals)
    cmd_key = tuple(command)
    if not lock_modified and cmd_key in state._baseline_compile_cache:
        cached = state._baseline_compile_cache[cmd_key]
        if cached["returncode"] == 0 or cached["manifest_missing"]:
            return {"status": "regression", "details": failure, "diagnostics": diagnostics}
        return {
            "status": "inconclusive",
            "details": f"Workspace baseline also failed: {cached['baseline_failure']}; candidate: {failure}",
            "diagnostics": diagnostics,
            **({"e0554_baseline": True} if cached["e0554_hit"] else {}),
        }

    with WorkspaceOverlayContext.unpatched_baseline(state, root, restore_mtime_from_backup=True):
        try:
            baseline = subprocess.run(
                command, cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, env=state.rust_env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "status": "inconclusive",
                "details": f"Workspace baseline compile could not complete: {exc}; candidate: {failure}",
                "diagnostics": diagnostics,
            }
        if baseline.returncode == 0:
            if not lock_modified:
                state._baseline_compile_cache[cmd_key] = {
                    "returncode": 0, "baseline_failure": "", "e0554_hit": False, "manifest_missing": False,
                }
            return {"status": "regression", "details": failure, "diagnostics": diagnostics}
        base_diags = _extract_cargo_json_diagnostics(baseline.stdout) if use_json else []
        baseline_failure = (
            _format_diagnostics_summary(base_diags, baseline.stderr, limit=1000)
            if base_diags
            else (baseline.stderr.strip() or baseline.stdout.strip())[-1000:]
        )
        manifest_missing = "manifest path" in baseline_failure.lower() and "does not exist" in baseline_failure.lower()
        e0554_hit = (
            "--all-features" in command
            and (any(d.get("code") == "E0554" for d in base_diags) or "E0554" in baseline_failure)
        )
        if not lock_modified:
            state._baseline_compile_cache[cmd_key] = {
                "returncode": baseline.returncode,
                "baseline_failure": baseline_failure,
                "e0554_hit": e0554_hit,
                "manifest_missing": manifest_missing,
            }
        if manifest_missing:
            return {"status": "regression", "details": failure, "diagnostics": diagnostics}
        return {
            "status": "inconclusive",
            "details": f"Workspace baseline also failed: {baseline_failure}; candidate: {failure}",
            "diagnostics": diagnostics,
            **({"e0554_baseline": True} if e0554_hit else {}),
        }


def run_post_strip_check(state: Any, selected_paths: list[Path], *, include_tests: bool = True) -> dict:
    if not shutil.which("cargo"):
        return {"status": "unavailable", "warnings": ["Cargo is not available."]}
    root = state.root.resolve()
    affected_manifests = set()
    for sel_rel in selected_paths:
        cur = (root / sel_rel).parent
        while cur != root.parent:
            if (cur / "Cargo.toml").is_file():
                affected_manifests.add((cur / "Cargo.toml").resolve())
                break
            cur = cur.parent
    if (root / "Cargo.toml").is_file() and not affected_manifests:
        affected_manifests.add((root / "Cargo.toml").resolve())

    valid_manifests = [m for m in affected_manifests if _manifest_has_targets(m)]
    if not valid_manifests:
        return {"status": "unavailable", "warnings": ["No affected Cargo manifest was found."]}

    warnings: list[str] = []
    real_inconclusive = False
    overall_deadline = time.monotonic() + max(
        _CFG.patching.post_strip_check_timeout_sec,
        _CFG.patching.baseline_compile_timeout_sec,
    )

    def _check_cmd(cmd: list[str], err_prefix: str) -> None:
        nonlocal real_inconclusive
        if time.monotonic() >= overall_deadline:
            real_inconclusive = True
            warnings.append(f"Post-strip check time budget reached; skipped remaining check: {' '.join(cmd[:6])}")
            return
        timeout = min(_CFG.patching.post_strip_check_timeout_sec, max(5, int(overall_deadline - time.monotonic())))
        result = state._compare_workspace_compile_with_baseline(cmd, timeout=timeout)
        if result.get("e0554_baseline") and "--all-features" in cmd:
            fallback_cmd = [c for c in cmd if c != "--all-features"]
            result = state._compare_workspace_compile_with_baseline(fallback_cmd, timeout=timeout)
            cmd = fallback_cmd
        if result["status"] == "regression":
            diags = result.get("diagnostics") or []
            untouched_only = (
                state.is_untouched_test_only_diagnostics(diags)
                if diags
                else _compile_errors_only_in_untouched_inline_tests(
                    root, result["details"], state.originals,
                    state._issue_contract or None, state._issue_text,
                    compat_mode=getattr(state, "_test_compat_mode", "contract_scoped"),
                    ckg=getattr(state, "ckg", None),
                )
            )
            if any(flag in cmd for flag in ("--tests", "--all-targets")) and untouched_only:
                prod_cmd = [c for c in cmd if c not in ("--tests", "--all-targets")]
                prod_res = state._compare_workspace_compile_with_baseline(prod_cmd, timeout=timeout)
                if prod_res["status"] == "passed":
                    warnings.append(
                        "Production targets passed under post-strip check; untouched test "
                        "struct/signature errors (tests/ or #[cfg(test)]) were exempted to keep test fixtures isolated."
                    )
                    return
                if prod_res["status"] == "regression":
                    raise ValueError(f"{err_prefix}\n{prod_res['details']}" if prod_res["details"] else err_prefix)
            raise ValueError(f"{err_prefix}\n{result['details']}" if result["details"] else err_prefix)
        if result["status"] != "passed":
            real_inconclusive = True
            warnings.append(result["details"])

    has_lock = (root / "Cargo.lock").is_file()
    ws_manifest = root / "Cargo.toml"
    ws_member_pkgs: dict[Path, str] = {}
    if ws_manifest.is_file():
        try:
            ws_text = ws_manifest.read_text(encoding="utf-8", errors="replace")
            if "[workspace]" in ws_text:
                if state._workspace_deps_cache is None:
                    state._find_downstream_workspace_packages(valid_manifests)
                meta = state._workspace_deps_cache or {}
                m_ids = set(meta.get("workspace_members", []))
                for pkg_item in meta.get("packages", []):
                    if pkg_item.get("id") in m_ids and pkg_item.get("manifest_path") and pkg_item.get("name"):
                        ws_member_pkgs[Path(pkg_item["manifest_path"]).resolve()] = pkg_item["name"]
        except Exception:
            ws_member_pkgs = {}

    ws_batch_items: list[tuple[list[str], str, str]] = []
    serial_checks: list[tuple[list[str], str]] = []
    nostd_checks: list[tuple[list[str], str]] = []

    for manifest in sorted(valid_manifests):
        m_resolved = manifest.resolve()
        ws_pkg = ws_member_pkgs.get(m_resolved)
        use_ws_root = bool(ws_pkg and m_resolved != ws_manifest.resolve())
        target_manifest = ws_manifest if use_ws_root else manifest
        pkg_arg = ws_pkg
        feat_cfg = None

        cmd_builder = (
            CargoCommandBuilder("check", target_manifest, json_format=True)
            .with_target_selection(tests=include_tests)
            .with_package(pkg_arg or "")
            .with_features(implicit_cfg=feat_cfg, append_feature_fn=_append_cargo_feature_flags)
        )
        if has_lock or (manifest.parent / "Cargo.lock").is_file():
            cmd_builder._locked = True
        cmd = cmd_builder.build()

        rel_manifest = manifest.relative_to(root).as_posix() if manifest.is_relative_to(root) else str(manifest)
        err_prefix = f"Post-strip verification failed for {rel_manifest} under 'cargo check'; the unpatched checkout passed:"
        if use_ws_root and pkg_arg and has_lock:
            ws_batch_items.append((cmd, err_prefix, pkg_arg))
        else:
            serial_checks.append((cmd, err_prefix))
        if _manifest_declares_no_std(manifest) and "--no-default-features" not in cmd:
            nostd_cmd = ["cargo", "check", "--no-default-features", "--message-format=json", "--manifest-path", str(manifest)]
            if has_lock or (manifest.parent / "Cargo.lock").is_file():
                nostd_cmd.append("--locked")
            nostd_checks.append((
                nostd_cmd,
                f"Post-strip no_std verification failed for {rel_manifest} under 'cargo check --no-default-features'; the unpatched checkout passed:",
            ))

    downstream_pkgs = state._find_downstream_workspace_packages(valid_manifests)
    for dep_pkg in downstream_pkgs:
        dep_cmd = ["cargo", "check"]
        if include_tests:
            dep_cmd.append("--tests")
        dep_cmd.extend(["--message-format=json", "--manifest-path", str(ws_manifest), f"--package={dep_pkg}"])
        _append_cargo_feature_flags(dep_cmd)
        if has_lock:
            dep_cmd.append("--locked")
        dep_prefix = f"Post-strip downstream workspace check failed for dependent package '{dep_pkg}'. The unpatched checkout passed:"
        if has_lock:
            ws_batch_items.append((dep_cmd, dep_prefix, dep_pkg))
        else:
            serial_checks.append((dep_cmd, dep_prefix))

    slow_batches = getattr(state, "_slow_post_strip_batches", None)
    if slow_batches is None:
        slow_batches = set()
        setattr(state, "_slow_post_strip_batches", slow_batches)

    batch_passed = False
    batch_timed_out = False
    batch_cmd: list[str] = []
    if len(ws_batch_items) >= 2:
        first_cmd = ws_batch_items[0][0]
        batch_cmd = [c for c in first_cmd if not c.startswith("--package=")]
        seen_pkgs: set[str] = set()
        for _scmd, _spfx, pkg in ws_batch_items:
            if pkg not in seen_pkgs:
                seen_pkgs.add(pkg)
                batch_cmd.append(f"--package={pkg}")
        batch_sig = tuple(batch_cmd)
        if batch_sig in slow_batches:
            batch_timed_out = True
        else:
            try:
                batch_res = subprocess.run(
                    batch_cmd, cwd=root, capture_output=True, text=True,
                    encoding="utf-8", errors="replace",
                    timeout=_CFG.patching.post_strip_check_timeout_sec, env=state.rust_env,
                )
                batch_passed = batch_res.returncode == 0
            except subprocess.TimeoutExpired:
                batch_timed_out = True
                slow_batches.add(batch_sig)
            except OSError:
                batch_passed = False

    if batch_timed_out:
        real_inconclusive = True
        warnings.append(
            "Workspace `--tests` batch compile check exceeded timeout; verifying production targets instead."
        )
        prod_batch = [c for c in batch_cmd if c not in ("--tests", "--all-targets")]
        if prod_batch and prod_batch != batch_cmd:
            _check_cmd(
                prod_batch,
                "Post-strip production verification failed across affected workspace packages; the unpatched checkout passed:",
            )
    elif not batch_passed:
        for scmd, spfx, _pkg in ws_batch_items:
            _check_cmd(scmd, spfx)
    for scmd, spfx in serial_checks:
        _check_cmd(scmd, spfx)
    for ncmd, npfx in nostd_checks:
        _check_cmd(ncmd, npfx)

    return {"status": "inconclusive" if real_inconclusive else "passed", "warnings": warnings}
