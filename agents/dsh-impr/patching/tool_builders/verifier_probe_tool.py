"""Builder for the read-only verifier_probe tool."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_cargo_support = _loader.load_locate_module("patching/cargo_support.py")

LibtestOutputParser = _cargo_support.LibtestOutputParser
_LIBTEST_RESULT_SUMMARY_RE = _regex_mod.LIBTEST_RESULT_SUMMARY_RE
_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_collect_crate_test_import_examples = _syntax._collect_crate_test_import_examples
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_is_virtual_workspace_manifest = _syntax._is_virtual_workspace_manifest
_manifest_package_name = _syntax._manifest_package_name
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_smoke_environment_failure = _syntax._smoke_environment_failure
_workspace_member_manifests = _syntax._workspace_member_manifests

_TEST_ATTR_RE = re.compile(r"#\s*\[\s*test\s*\]")
_RESOLUTION_ERR_RE = re.compile(r"\b(?:E0432|E0433|E0412|E0425)\b|unresolved import|failed to resolve")


def build_verifier_probe_tool(ctx) -> Any:
    """Construct `verifier_probe` read-only probe tool bound to `ctx`."""
    state = ctx.state
    root = ctx.root
    patch_cfg = ctx.cfg.patching

    @tool
    @ctx.synchronized
    def verifier_probe(
        probe_type: str,
        manifest_path: str = "Cargo.toml",
        test_filter: str = "",
        assertion_code: str = "",
        package: str = "",
        test_target: str = "",
        lib: bool = False,
        features: list[str] | str | None = None,
        all_features: bool = False,
        no_default_features: bool = False,
        compare_baseline: bool = True,
        timeout: int = patch_cfg.probe_default_timeout_sec,
    ) -> str:
        """Run read-only probe (`existing_test`, temporary `assertion`, or `snapshot`); use `package`/`test_target`/`lib`/`test_filter`/`features`/`all_features` to scope, and `compare_baseline` to diff failing `existing_test`/`snapshot` runs against unpatched code."""
        try:
            probe = str(probe_type or "").strip().lower()
            if probe not in ("existing_test", "assertion", "snapshot"):
                return "Error: probe_type must be 'existing_test', 'assertion', or 'snapshot'."
            if not shutil.which("cargo"):
                return "Error: cargo is not available in this environment."
            root_res = root.resolve()
            manifest_abs = (root_res / manifest_path).resolve()
            if not manifest_abs.is_file():
                return f"Error: manifest not found: {manifest_path}"
            manifest_dir = manifest_abs.parent
            pkg = str(package or "").strip()
            target_name = str(test_target or "").strip()
            feat_list: list[str] = []
            if isinstance(features, str):
                feat_list = [f.strip() for f in re.split(r"[\s,]+", features) if f.strip()]
            elif isinstance(features, (list, tuple)):
                for item in features:
                    feat_list.extend(f.strip() for f in re.split(r"[\s,]+", str(item)) if f.strip())
            feat_list = [f for f in feat_list if f and not f.startswith("-")]

            if probe == "assertion" and not pkg and _is_virtual_workspace_manifest(manifest_abs):
                members = _workspace_member_manifests(state, manifest_abs)
                if members:
                    manifest_abs = members[0]
                    manifest_dir = manifest_abs.parent
                    pkg = _manifest_package_name(manifest_abs) or manifest_dir.name

            probe_file = None
            probe_created = False
            try:
                if probe == "assertion":
                    if not assertion_code.strip():
                        return "Error: assertion_code is required for probe_type='assertion'."
                    body = assertion_code.strip()
                    if not _TEST_ATTR_RE.search(body) and "fn main" not in body:
                        body = "#[test]\nfn __verifier_probe__() {\n" + body + "\n}\n"
                    probe_dir = manifest_dir / "tests"
                    probe_dir.mkdir(parents=True, exist_ok=True)
                    probe_file = probe_dir / "test_verifier_probe_tmp.rs"
                    if probe_file.exists():
                        return "Error: a verifier probe is already active; run it again after cleanup."
                    probe_file.write_text(body, encoding="utf-8")
                    probe_created = True

                cmd = ["cargo", "test", "--manifest-path", str(manifest_abs)]
                if (root_res / "Cargo.lock").is_file() or (manifest_dir / "Cargo.lock").is_file():
                    cmd.append("--locked")
                if pkg:
                    cmd.append(f"--package={pkg}")
                explicit_feat_cfg = bool(feat_list or all_features or no_default_features)
                if explicit_feat_cfg:
                    if feat_list:
                        cmd.append("--features=" + ",".join(feat_list))
                    if all_features:
                        cmd.append("--all-features")
                    if no_default_features:
                        cmd.append("--no-default-features")

                if probe in ("existing_test", "snapshot"):
                    if target_name:
                        cmd.append(f"--test={target_name}")
                        if test_filter:
                            cmd.append(test_filter)
                    elif lib:
                        cmd.append("--lib")
                        if test_filter:
                            cmd.append(test_filter)
                    elif test_filter:
                        cmd.append(test_filter)
                else:
                    cmd.append(f"--test={probe_file.stem}")

                bounded_timeout = max(
                    patch_cfg.probe_min_timeout_sec, min(int(timeout), patch_cfg.probe_max_timeout_sec)
                )
                try:
                    res = subprocess.run(
                        cmd,
                        cwd=root_res,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=bounded_timeout,
                        env=state.rust_env,
                    )
                except subprocess.TimeoutExpired:
                    return json.dumps({
                        "probe_type": probe,
                        "status": "timeout",
                        "exit_code": None,
                        "stdout_tail": "",
                        "stderr_tail": f"cargo test exceeded {timeout}s",
                    }, ensure_ascii=False)

                stdout = res.stdout or ""
                stderr = res.stderr or ""
                failed_tests = LibtestOutputParser.parse_failed_tests(stdout)
                counts = _LIBTEST_RESULT_SUMMARY_RE.findall(stdout)
                tests_passed = sum(int(p) for p, _f in counts)
                tests_failed = sum(int(f) for _p, f in counts)
                is_env_blocked = bool(res.returncode and _smoke_environment_failure(stdout, stderr))
                if res.returncode and probe in ("existing_test", "snapshot") and not is_env_blocked:
                    probe_diag_text = f"{stdout}\n{stderr}"
                    if hasattr(state, "evaluate_untouched_test_isolation_proof"):
                        probe_proof = state.evaluate_untouched_test_isolation_proof(probe_diag_text)
                        untouched_inline_err = bool(probe_proof.get("allowed"))
                    else:
                        probe_proof = {}
                        untouched_inline_err = bool(
                            _compile_errors_only_in_untouched_inline_tests(
                                root_res,
                                probe_diag_text,
                                state.originals,
                                getattr(state, "_issue_contract", None) or None,
                                getattr(state, "_issue_text", ""),
                                compat_mode=getattr(state, "_test_compat_mode", "contract_scoped"),
                                ckg=getattr(state, "ckg", None),
                            )
                        )
                else:
                    probe_proof = {}
                    untouched_inline_err = False
                probe_compile_defect = bool(
                    probe == "assertion"
                    and res.returncode
                    and not is_env_blocked
                    and tests_passed == 0
                    and tests_failed == 0
                )
                probe_status = (
                    "untouched_inline_test" if untouched_inline_err
                    else "failed" if res.returncode
                    else "passed"
                )
                if probe == "assertion" and probe_status == "passed" and not (tests_passed or tests_failed):
                    probe_status = "no_tests"
                eff_manifest = (
                    state._resolve_manifest_target(manifest_path, pkg)
                    if hasattr(state, "_resolve_manifest_target")
                    else manifest_abs
                )
                try:
                    probe_manifest_rel = eff_manifest.relative_to(root_res).as_posix()
                except ValueError:
                    probe_manifest_rel = manifest_path
                payload = {
                    "probe_type": probe,
                    "status": probe_status,
                    "exit_code": res.returncode,
                    "tests_passed": tests_passed,
                    "tests_failed": tests_failed,
                    "failed_tests": failed_tests,
                    "targeted": bool(probe == "assertion" or target_name or test_filter),
                    "manifest_path": probe_manifest_rel,
                    "package": pkg or (_manifest_package_name(eff_manifest) if eff_manifest.is_file() else ""),
                    "test_target": target_name,
                    "stdout_tail": stdout[-3000:],
                    "stderr_tail": stderr[-2000:],
                }
                if probe == "assertion":
                    payload["assertion_code"] = body[:1500]
                    payload["probe_compile_defect"] = probe_compile_defect
                    payload["differential_quadrant"] = (
                        "env_blocked" if is_env_blocked
                        else "probe_compile_defect" if probe_compile_defect
                        else "uncompared"
                    )
                if untouched_inline_err:
                    payload["untouched_inline_test"] = True
                    if probe_proof:
                        payload["isolation_proof"] = probe_proof
                    payload["note"] = (
                        "Compile error(s) occurred solely inside untouched pre-existing test fixtures "
                        "(untouched test fixtures are kept isolated). Do NOT reject or ask to modify pre-existing tests; "
                        "verify production behavior with probe_type='assertion' instead."
                    )
                elif probe_compile_defect:
                    if _RESOLUTION_ERR_RE.search(f"{stdout}\n{stderr}"):
                        examples = _collect_crate_test_import_examples(manifest_dir)
                        if examples:
                            payload["test_import_examples"] = examples
                    payload["note"] = (
                        "Probe compile/visibility defect (0 tests ran): the temporary assertion probe itself failed "
                        "to compile/import (e.g., private/pub(crate) item or bad path). Do NOT reject a compiling "
                        "production patch solely on this probe error; fix imports once or fall back to existing_test/source audit."
                    )
                if probe == "snapshot":
                    payload["snapshot_hunks"] = _extract_snapshot_diff_hunks(stdout)

                baseline_timeout = max(
                    patch_cfg.probe_min_timeout_sec, min(int(timeout), patch_cfg.probe_baseline_max_timeout_sec)
                )
                if (
                    compare_baseline
                    and probe == "assertion"
                    and probe_status == "passed"
                    and tests_passed > 0
                    and probe_file is not None
                ):
                    probe_rel = probe_file.relative_to(root_res).as_posix()
                    binfo = state.compare_command_against_baseline(
                        cmd,
                        timeout=baseline_timeout,
                        preserve_paths=[probe_rel],
                    )
                    if binfo["baseline_status"] == "passed":
                        payload["baseline_status"] = "passed_on_baseline"
                        payload["baseline_confirmed_red_green"] = False
                        payload["differential_quadrant"] = "vacuous_pass"
                        payload["baseline_note"] = (
                            "WARNING: assertion probe also PASSED on unpatched original code (vacuous_pass), "
                            "so it did not confirm a Red->Green fix for the bug."
                        )
                    elif binfo["baseline_status"] == "failed":
                        payload["baseline_status"] = "failed"
                        payload["baseline_confirmed_red_green"] = True
                        payload["differential_quadrant"] = "red_green_confirmed"
                        payload["baseline_note"] = (
                            "Assertion probe FAILED on unpatched baseline and PASSED on candidate patch "
                            "(Red->Green confirmed)."
                        )
                    else:
                        payload["baseline_status"] = binfo["baseline_status"]
                        payload["differential_quadrant"] = "uncompared"
                        payload["baseline_note"] = " ".join(binfo.get("details_notes") or [])
                elif (
                    compare_baseline
                    and probe == "assertion"
                    and probe_status == "failed"
                    and tests_failed > 0
                    and probe_file is not None
                ):
                    probe_rel = probe_file.relative_to(root_res).as_posix()
                    binfo = state.compare_command_against_baseline(
                        cmd,
                        failed_tests,
                        details_text=stdout,
                        timeout=baseline_timeout,
                        preserve_paths=[probe_rel],
                    )
                    if binfo["baseline_status"] == "passed":
                        payload["baseline_status"] = "passed_on_baseline"
                        payload["differential_quadrant"] = "induced_regression"
                        payload["baseline_note"] = (
                            "Assertion probe PASSED on unpatched baseline and FAILED on candidate patch "
                            "(induced regression)."
                        )
                    elif binfo["baseline_status"] == "failed":
                        payload["baseline_status"] = "failed"
                        payload["differential_quadrant"] = "dual_fail"
                        payload["baseline_note"] = (
                            "Assertion probe FAILED on both unpatched baseline and candidate patch "
                            "(bug still unfixed OR probe assertion contradicts issue contract)."
                        )
                    else:
                        payload["baseline_status"] = binfo["baseline_status"]
                        payload["differential_quadrant"] = "uncompared"
                        payload["baseline_note"] = " ".join(binfo.get("details_notes") or [])
                elif (
                    compare_baseline
                    and probe in ("existing_test", "snapshot")
                    and probe_status == "failed"
                    and failed_tests
                ):
                    binfo = state.compare_command_against_baseline(
                        _narrow_smoke_baseline_command(cmd, failed_tests),
                        failed_tests,
                        details_text=stdout,
                        timeout=baseline_timeout,
                    )
                    payload["baseline_status"] = binfo["baseline_status"]
                    payload["baseline_failed_tests"] = binfo["baseline_failed_tests"]
                    payload["new_failed_tests"] = (
                        list(failed_tests) if binfo["baseline_status"] == "passed" else binfo["new_failed_tests"]
                    )
                    payload["baseline_classification"] = binfo["classification"]
                    if (
                        binfo["baseline_status"] == "failed"
                        and not binfo["new_failed_tests"]
                        and binfo["baseline_failed_tests"]
                    ):
                        payload["baseline_note"] = (
                            "Same test(s) fail on unpatched baseline with matching output "
                            "(candidate patch did not introduce new failure names or snapshot diff)."
                        )
                    elif binfo["details_notes"]:
                        payload["baseline_note"] = " ".join(binfo["details_notes"])
                return json.dumps(payload, ensure_ascii=False)
            finally:
                if probe_created and probe_file is not None and probe_file.exists():
                    try:
                        probe_file.unlink()
                    except OSError:
                        pass
                state._restore_non_original_git_tracked(root_res)
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error running verifier probe: {exc}"

    return verifier_probe
