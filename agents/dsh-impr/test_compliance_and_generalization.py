"""Compliance and generalization tests for contract-scoped test isolation and domain-agnostic CKG routing."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(f"test_mod_{name}", module)
    spec.loader.exec_module(module)
    return module


def _load_locate(rel: str):
    agent_mod = _load("agent")
    return agent_mod.load_locate_module(rel)


def _setup_client_repo(root: Path, *, pub_struct: bool = True, add_integration_test: bool = True) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname = "demo_client"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    vis = "pub " if pub_struct else ""
    field_vis = "pub " if pub_struct else ""
    lib_src = (
        f"{vis}struct ClientConfig {{\n"
        f"    {field_vis}host: String,\n"
        f"}}\n\n"
        "pub fn unrelated() -> i32 { 1 }\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n\n"
        "    #[test]\n"
        "    fn test_init() {\n"
        '        let cfg = ClientConfig { host: "localhost".into() };\n'
        "        assert_eq!(cfg.host, \"localhost\");\n"
        "    }\n"
        "}\n"
    )
    (root / "src" / "lib.rs").write_text(lib_src, encoding="utf-8")
    if add_integration_test:
        (root / "tests").mkdir(exist_ok=True)
        (root / "tests" / "client_test.rs").write_text(
            "use demo_client::ClientConfig;\n\n"
            "#[test]\n"
            "fn integration_init() {\n"
            '    let cfg = ClientConfig { host: "localhost".into() };\n'
            '    assert_eq!(cfg.host, "localhost");\n'
            "}\n",
            encoding="utf-8",
        )
    return root


def test_isolation_proof_rejects_unrequested_pub_breakage_and_masks_nothing(tmp_path):
    tools_mod = _load("tools")
    diag_mod = _load("rust_diagnostics")
    repo = _setup_client_repo(tmp_path / "pub_break", pub_struct=True, add_integration_test=True)
    _, st = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        st._issue_text = "Fix panic when host string is empty without breaking public API callers."
        st._issue_contract = {"requested_symbols": ["ClientConfig"], "referenced_files": ["src/lib.rs"]}
        orig = (st.root / "src" / "lib.rs").read_bytes()
        st.originals[Path("src/lib.rs")] = (orig, 0o644, len(orig))
        modified = orig.decode("utf-8").replace(
            "    pub host: String,\n",
            "    pub host: String,\n    pub timeout_ms: u64,\n",
        )
        (st.root / "src" / "lib.rs").write_text(modified, encoding="utf-8", newline="")

        diags_ext = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `timeout_ms` in initializer of `ClientConfig`",
            "spans": [{"file_name": "tests/client_test.rs", "line_start": 5, "is_primary": True}],
            "children": [],
        }]
        proof = st.evaluate_untouched_test_isolation_proof(diags_ext)
        assert proof["allowed"] is False
        assert proof["reason"] == "unrequested_breaking_change"
        assert proof["is_external_pub_breakage"] is True
        assert st.is_untouched_test_only_diagnostics(diags_ext) is False

        # Even inside inline #[cfg(test)], modifying bare `pub struct` without contract permission is rejected
        diags_inline_pub = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `timeout_ms` in initializer of `ClientConfig`",
            "spans": [{"file_name": "src/lib.rs", "line_start": 14, "is_primary": True}],
            "children": [],
        }]
        assert st.is_untouched_test_only_diagnostics(diags_inline_pub) is False

        # record_check_result receives real exit_code != 0 when not isolated (no (0, []) masking)
        recorded = st.record_check_result(101, diags_ext)
        assert st.stuck_status()["last_check_errors"][0]["code"] == "E0063"
        assert recorded is None

        # Verify make_cargo_check_tool propagates real (returncode, kept) to on_result and marks test_regression
        observed = []
        cargo_json = "\n".join([
            json.dumps({"reason": "compiler-message", "message": {
                "level": "error", "code": {"code": "E0063"},
                "message": "missing field `timeout_ms` in initializer of `ClientConfig`",
                "spans": [{"file_name": "tests/client_test.rs", "line_start": 5, "column_start": 15, "is_primary": True}],
                "children": [], "rendered": "error[E0063]",
            }}),
            json.dumps({"reason": "build-finished", "success": False}),
        ])
        with pytest.MonkeyPatch.context() as mp:
            def _fake_subproc_run(cmd, **_kw):
                if "--tests" in cmd:
                    return SimpleNamespace(returncode=101, stdout=cargo_json, stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            mp.setattr(diag_mod.subprocess, "run", _fake_subproc_run)
            chk_tool = diag_mod.make_cargo_check_tool(
                st.root,
                lambda p: (st.root / p).resolve(),
                on_result=lambda rc, diags: observed.append((rc, diags)) or None,
                is_untouched_test_only=st.is_untouched_test_only_diagnostics,
            )
            chk_out = json.loads(chk_tool.invoke({"tests": True}))
        assert chk_out["compatibility_status"] == "test_regression"
        assert "production_compile_ok" not in chk_out
        assert observed and observed[0][0] == 101 and len(observed[0][1]) == 1
    finally:
        st.close()


def test_isolation_proof_contract_scoped_strict_and_causal_checks(tmp_path):
    tools_mod = _load("tools")
    audits_mod = _load_locate("orchestration/qa/static_audits.py")

    # 1. Explicit breaking-contract request on pub struct -> allowed in contract_scoped, denied in strict
    repo_req = _setup_client_repo(tmp_path / "req_pub", pub_struct=True, add_integration_test=True)
    _, st_req = tools_mod.make_tools(repo_req, post_strip_check=False)
    try:
        st_req._issue_text = "Add required field `timeout_ms` to `pub struct ClientConfig`."
        st_req._issue_contract = {"requested_symbols": ["ClientConfig", "timeout_ms"], "referenced_files": ["src/lib.rs"]}
        orig = (st_req.root / "src" / "lib.rs").read_bytes()
        st_req.originals[Path("src/lib.rs")] = (orig, 0o644, len(orig))
        (st_req.root / "src" / "lib.rs").write_text(
            orig.decode("utf-8").replace("    pub host: String,\n", "    pub host: String,\n    pub timeout_ms: u64,\n"),
            encoding="utf-8",
            newline="",
        )
        diags = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `timeout_ms` in initializer of `ClientConfig`",
            "spans": [{"file_name": "tests/client_test.rs", "line_start": 5, "is_primary": True}],
            "children": [],
        }]
        proof = st_req.evaluate_untouched_test_isolation_proof(diags)
        assert proof["allowed"] is True
        assert proof["scope"] == "requested_public"
        assert st_req.is_untouched_test_only_diagnostics(diags) is True

        diag_mod = _load("rust_diagnostics")
        iso_observed = []
        iso_json = "\n".join([
            json.dumps({"reason": "compiler-message", "message": {
                "level": "error", "code": {"code": "E0063"},
                "message": "missing field `timeout_ms` in initializer of `ClientConfig`",
                "spans": [{"file_name": "tests/client_test.rs", "line_start": 5, "column_start": 15, "is_primary": True}],
                "children": [], "rendered": "error[E0063]",
            }}),
            json.dumps({"reason": "build-finished", "success": False}),
        ])
        with pytest.MonkeyPatch.context() as mp:
            def _fake_iso_run(cmd, **_kw):
                if "--tests" in cmd:
                    return SimpleNamespace(returncode=101, stdout=iso_json, stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            mp.setattr(diag_mod.subprocess, "run", _fake_iso_run)
            chk_iso = diag_mod.make_cargo_check_tool(
                st_req.root,
                lambda p: (st_req.root / p).resolve(),
                on_result=lambda rc, d: iso_observed.append((rc, d)) or st_req.record_check_result(rc, d),
                is_untouched_test_only=st_req.is_untouched_test_only_diagnostics,
            )
            iso_out = json.loads(chk_iso.invoke({"tests": True}))
        assert iso_out["compatibility_status"] == "breaking_contract_isolated"
        assert iso_out["isolation_proof"]["allowed"] is True
        assert iso_observed and iso_observed[0][0] == 101 and len(iso_observed[0][1]) == 1
        assert "strategy_warning" not in iso_out

        # Strict mode blocks even when contract allows it
        st_req._test_compat_mode = "strict"
        strict_proof = st_req.evaluate_untouched_test_isolation_proof(diags)
        assert strict_proof["allowed"] is False
        assert strict_proof["reason"] == "strict_mode_disallowed"

        # Non-whitelist compiler error codes (E0282/E0308) on an unrequested pub edit remain rejected
        st_req._test_compat_mode = "contract_scoped"
        st_req._issue_contract = {"requested_symbols": [], "referenced_files": ["src/lib.rs"]}
        diags_unreq_e0308 = [{
            "level": "error",
            "code": "E0308",
            "message": "mismatched types referencing ClientConfig",
            "spans": [{"file_name": "tests/client_test.rs", "line_start": 5, "is_primary": True}],
            "children": [],
        }]
        unreq_proof = st_req.evaluate_untouched_test_isolation_proof(diags_unreq_e0308)
        assert unreq_proof["allowed"] is False

        # Explicit generic parameter contract (`accept `param: impl ...``) permits untouched inline E0282 on named pub fn
        (st_req.root / "src" / "lib.rs").write_text(
            "pub fn parse_target(target: impl AsRef<str>) -> String { target.as_ref().to_string() }\n\n"
            "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { let _ = super::parse_target(\"x\".into()); }\n}\n",
            encoding="utf-8",
            newline="",
        )
        st_req.originals[Path("src/lib.rs")] = (
            (
                "pub fn parse_target(target: String) -> String { target }\n\n"
                "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { let _ = super::parse_target(\"x\".into()); }\n}\n"
            ).encode("utf-8"),
            0o644,
            0,
        )
        st_req._issue_text = "API Contract:\n- In `src/lib.rs`, accept `target: impl AsRef<str>` in `parse_target`."
        st_req._issue_contract = {"requested_symbols": ["parse_target"], "referenced_files": ["src/lib.rs"]}
        diags_req_e0282 = [{
            "level": "error",
            "code": "E0282",
            "message": "type annotations needed",
            "spans": [{"file_name": "src/lib.rs", "line_start": 6, "is_primary": True}],
            "children": [],
        }]
        req_e0282_proof = st_req.evaluate_untouched_test_isolation_proof(diags_req_e0282)
        assert req_e0282_proof["allowed"] is True
        assert req_e0282_proof["scope"] == "requested_public"
    finally:
        st_req.close()

    # 2. Private inline struct edit + causal mismatch checks
    repo_priv = _setup_client_repo(tmp_path / "priv_inline", pub_struct=False, add_integration_test=False)
    _, st_priv = tools_mod.make_tools(repo_priv, post_strip_check=False)
    try:
        st_priv._issue_text = "Fix internal retry tracking"
        st_priv._issue_contract = {"requested_symbols": [], "referenced_files": ["src/lib.rs"]}
        orig = (st_priv.root / "src" / "lib.rs").read_bytes()
        st_priv.originals[Path("src/lib.rs")] = (orig, 0o644, len(orig))

        # Editing only `unrelated` must NOT allow E0063 on `ClientConfig`
        (st_priv.root / "src" / "lib.rs").write_text(
            orig.decode("utf-8").replace("pub fn unrelated() -> i32 { 1 }", "pub fn unrelated() -> i32 { 2 }"),
            encoding="utf-8",
            newline="",
        )
        diags_inline = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `retries` in initializer of `ClientConfig`",
            "spans": [{"file_name": "src/lib.rs", "line_start": 14, "is_primary": True}],
            "children": [],
        }]
        no_causal = st_priv.evaluate_untouched_test_isolation_proof(diags_inline)
        assert no_causal["allowed"] is False and no_causal["reason"] == "no_causal_production_diff"

        # Editing private `ClientConfig` in production allows private inline isolation proof,
        # including non-whitelist compiler error codes (E0282 / E0308).
        (st_priv.root / "src" / "lib.rs").write_text(
            orig.decode("utf-8").replace("    host: String,\n", "    host: String,\n    retries: u8,\n"),
            encoding="utf-8",
            newline="",
        )
        priv_proof = st_priv.evaluate_untouched_test_isolation_proof(diags_inline)
        assert priv_proof["allowed"] is True
        assert priv_proof["scope"] == "private_or_inline"
        assert priv_proof["is_external_pub_breakage"] is False

        diags_e0282 = [{
            "level": "error",
            "code": "E0282",
            "message": "type annotations needed in ClientConfig initializer",
            "spans": [{"file_name": "src/lib.rs", "line_start": 14, "is_primary": True}],
            "children": [],
        }]
        priv_e0282 = st_priv.evaluate_untouched_test_isolation_proof(diags_e0282)
        assert priv_e0282["allowed"] is True
        assert priv_e0282["scope"] == "private_or_inline"
    finally:
        st_priv.close()


def test_inline_runtime_assertion_failure_is_blocking_regression(tmp_path):
    tools_mod = _load("tools")
    audits_mod = _load_locate("orchestration/qa/static_audits.py")
    qa_mod = _load_locate("orchestration/qa_checks.py")

    repo = _setup_client_repo(tmp_path / "inline_assert", pub_struct=True, add_integration_test=False)
    _, st = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        orig = (st.root / "src" / "lib.rs").read_bytes()
        st.originals[Path("src/lib.rs")] = (orig, 0o644, len(orig))
        smoke_item = {
            "target": "lib",
            "status": "failed",
            "classification": "code",
            "baseline_status": "passed",
            "details": "thread 'tests::test_init' panicked at src/lib.rs:14:9:\nassertion failed",
        }
        gate = audits_mod._smoke_gate_report(st, [smoke_item])
        assert len(gate["blocking"]) == 1
        assert "New existing-test regression" in gate["blocking"][0]

        st.run_existing_test_smoke = lambda _sel: [smoke_item]
        (st.root / "src" / "lib.rs").write_text(
            orig.decode("utf-8").replace("pub fn unrelated() -> i32 { 1 }", "pub fn unrelated() -> i32 { 2 }"),
            encoding="utf-8",
            newline="",
        )
        qa_res = qa_mod.run_deterministic_qa_checks(st, {"requested_symbols": [], "referenced_files": []})
        assert qa_res["ok"] is False
        assert "New existing-test regression" in qa_res["reason"]
    finally:
        st.close()


def test_graph_isomorphic_siblings_arbitrary_domain_and_capping(tmp_path):
    tools_mod = _load("tools")
    contracts_mod = _load_locate("orchestration/contracts_and_routing.py")

    repo = tmp_path / "arbitrary_domain"
    (repo / "src" / "ext").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "arb_dom"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub trait MyCustomPlugin { fn run(&self, v: i32) -> i32; }\n"
        "pub mod ext;\n",
        encoding="utf-8",
    )
    (repo / "src" / "ext" / "mod.rs").write_text(
        "pub mod alpha;\npub mod beta;\npub mod gamma;\npub mod unrelated;\n",
        encoding="utf-8",
    )
    for mod_name in ("alpha", "beta", "gamma"):
        struct_name = mod_name.capitalize()
        (repo / "src" / "ext" / f"{mod_name}.rs").write_text(
            "use crate::MyCustomPlugin;\n"
            f"pub struct {struct_name};\n"
            f"impl MyCustomPlugin for {struct_name} {{ fn run(&self, v: i32) -> i32 {{ v }} }}\n",
            encoding="utf-8",
        )
    (repo / "src" / "ext" / "unrelated.rs").write_text(
        "#[derive(Debug, Clone)]\npub struct JustData(pub i32);\n",
        encoding="utf-8",
    )

    _, st = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        # Domain name "MyCustomPlugin" is NOT in any hardcoded noun list yet graph isomorphism recalls siblings cleanly
        sibs = contracts_mod._collect_horizontal_sibling_candidates(
            st.ckg,
            {"src/ext/alpha.rs"},
            [],
            "Fix input validation across all MyCustomPlugin targets",
        )
        assert "src/ext/beta.rs" in sibs
        assert "src/ext/gamma.rs" in sibs
        assert "src/ext/unrelated.rs" not in sibs
    finally:
        st.close()


def test_ast_facade_detection_without_hardcoded_filenames(tmp_path):
    tools_mod = _load("tools")
    entry_mod = _load_locate("orchestration/entry_routing.py")

    repo = tmp_path / "facade_ast"
    (repo / "src" / "internal").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "facade_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "api_gateway.rs").write_text(
        "pub use crate::internal::m1::One;\n"
        "pub use crate::internal::m2::Two;\n"
        "pub use crate::internal::m3::Three;\n"
        "pub type GatewayAlias = One;\n",
        encoding="utf-8",
    )
    (repo / "src" / "lib.rs").write_text("pub mod api_gateway;\npub mod internal;\n", encoding="utf-8")
    mods = [f"m{i}" for i in range(1, 13)]
    (repo / "src" / "internal" / "mod.rs").write_text("".join(f"pub mod {m};\n" for m in mods), encoding="utf-8")
    for i, m in enumerate(mods, start=1):
        nm = "One" if i == 1 else ("Two" if i == 2 else ("Three" if i == 3 else f"Type{i}"))
        (repo / "src" / "internal" / f"{m}.rs").write_text(
            f"pub struct {nm};\nimpl {nm} {{ pub fn exec(&self) -> usize {{ {i} }} }}\n",
            encoding="utf-8",
        )

    _, st = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        assert st.ckg.is_facade_file("src/api_gateway.rs") is True
        assert st.ckg.is_facade_file("src/internal/m1.rs") is False

        ctx = SimpleNamespace(
            state=st,
            ckg_enabled=True,
            issue="Update `GatewayAlias` behavior for GitHub integration",
            issue_contract={
                "requested_symbols": ["GatewayAlias", "GitHub"],
                "referenced_files": [],
                "signals": {},
            },
            blackboard={"reduced_tests": {"direct_count": 0}},
            trace=None,
        )
        node, reasons = entry_mod._select_initial_entry_node(ctx, [], [])
        assert node == "navigator" and "facade_anchor_needs_navigator" in reasons
    finally:
        st.close()


def test_workspace_exclusions_and_generic_fixture_symlinking(tmp_path):
    ckg_mod = _load("rust_ckg")
    sandbox_mod = _load_locate("patching/state/sandbox.py")
    tools_mod = _load("tools")

    repo = tmp_path / "ws_excl"
    (repo / "crates" / "active" / "src").mkdir(parents=True)
    (repo / "crates" / "ignored_pkg" / "src").mkdir(parents=True)
    (repo / "arbitrary_assets" / "nested").mkdir(parents=True)
    (repo / "snapshots").mkdir(parents=True)
    (repo / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/*"]\nexclude = ["crates/ignored_pkg"]\n',
        encoding="utf-8",
    )
    (repo / "crates" / "active" / "Cargo.toml").write_text(
        '[package]\nname = "active"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (repo / "crates" / "active" / "src" / "lib.rs").write_text("pub fn active_fn() {}\n", encoding="utf-8")
    (repo / "crates" / "ignored_pkg" / "Cargo.toml").write_text(
        '[package]\nname = "ignored_pkg"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (repo / "crates" / "ignored_pkg" / "src" / "lib.rs").write_text("pub fn ignored_fn() {}\n", encoding="utf-8")
    for idx in range(36):
        (repo / "arbitrary_assets" / "nested" / f"data_{idx}.custom").write_text("payload", encoding="utf-8")
    (repo / "snapshots" / "sample.custom_snap").write_text("original snapshot\n", encoding="utf-8")

    graph = ckg_mod.RustCodeGraph(repo)
    scanned_rels = {p.relative_to(repo.resolve()).as_posix() for p in graph._collect_rs_files(exclude_tests=False)}
    assert "crates/active/src/lib.rs" in scanned_rels
    assert "crates/ignored_pkg/src/lib.rs" not in scanned_rels

    assert sandbox_mod._is_non_rust_fixture_dir(repo / "arbitrary_assets") is True
    assert sandbox_mod._is_non_rust_fixture_dir(repo / "crates" / "active") is False

    # Verify non-git restore cleans dirty custom-extension files in root / snapshots via mtime/asset dirs
    _, st = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        if os.name != "nt":
            assert (st.root / "arbitrary_assets").is_symlink()
        dirty_snap = st.root / "snapshots" / "sample.custom_snap"
        dirty_snap.write_text("mutated snapshot\n", encoding="utf-8")
        generated_root = st.root / "snapshots" / "extra.weird_ext"
        generated_root.write_text("temp output\n", encoding="utf-8")
        restored = sandbox_mod.restore_non_original_git_tracked(st)
        assert "snapshots/sample.custom_snap" in restored
        assert "snapshots/extra.weird_ext" in restored
        assert dirty_snap.read_text(encoding="utf-8") == "original snapshot\n"
        assert not generated_root.exists()
    finally:
        st.close()
