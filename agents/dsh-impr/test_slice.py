"""Targeted unit tests for slice agent P0-P2 capabilities."""

import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_slice_test", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_tests_for_slice_matches_direct_helper_and_type_refs(tmp_path):
    ckg_mod = _load("rust_ckg")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        """
pub struct OffsetSpec { pub secs: i32 }

pub fn parse_offset(raw: &str) -> i32 {
    validate_sign(raw)
}

fn validate_sign(raw: &str) -> i32 {
    if raw.starts_with('-') { -1 } else { 1 }
}

pub fn format_year(y: i32) -> String {
    y.to_string()
}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "tests" / "offset_cases.rs").write_text(
        """
fn helper_call() -> i32 {
    demo::parse_offset("+01")
}

#[test]
fn test_direct_parse() {
    assert_eq!(helper_call(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_type_ref_async() {
    let s = OffsetSpec { secs: 0 };
    assert_eq!(s.secs, 0);
}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "tests" / "unrelated_fmt.rs").write_text(
        """
#[test]
fn test_fmt_year() {
    assert_eq!(demo::format_year(2026), "2026");
}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_regression_repro.rs").write_text(
        "#[test]\nfn __test_regression_case() { assert_eq!(demo::parse_offset(\"-\"), -1); }\n",
        encoding="utf-8",
    )

    graph = ckg_mod.RustCodeGraph(tmp_path)
    sel = graph.select_tests_for_slice(["validate_sign"], ["src/lib.rs"], max_hops=2)

    direct_names = {t["test_name"] for t in sel["direct_tests"] + sel["impact_tests"]}
    assert "test_direct_parse" in direct_names
    assert "test_fmt_year" not in direct_names
    assert "__test_regression_case" not in direct_names
    rec_targets = {r["test_target"] for r in sel["recommended_targets"] if not r["lib"]}
    assert "offset_cases" in rec_targets
    assert "unrelated_fmt" not in rec_targets
    assert "test_regression_repro" not in rec_targets


def test_build_fault_chains_prefers_dynamic_and_tr_focused_over_generic_util(tmp_path):
    ckg_mod = _load("rust_ckg")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "ochiai_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        """
pub fn entry_api(s: &str) -> i32 {
    if s.is_empty() { generic_util(s) } else { target_parser(s) }
}
pub fn target_parser(s: &str) -> i32 {
    generic_util(s)
}
pub fn generic_util(s: &str) -> i32 {
    s.len() as i32
}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "tests" / "parser_test.rs").write_text(
        "#[test]\nfn test_target() { let _ = ochiai_demo::target_parser(\"a\"); }\n",
        encoding="utf-8",
    )
    for idx in range(5):
        (tmp_path / "tests" / f"util_{idx}.rs").write_text(
            f"#[test]\nfn test_u{idx}() {{ let _ = ochiai_demo::generic_util(\"x\"); }}\n",
            encoding="utf-8",
        )

    graph = ckg_mod.RustCodeGraph(tmp_path)
    chains = graph.build_fault_chains(
        ["entry_api", "generic_util", "target_parser"],
        seed_files=["src/lib.rs"],
        dynamic_hits=[{"path": "src/lib.rs", "line": 5, "symbol": "target_parser"}],
        issue_symbols=["target_parser"],
    )
    assert chains
    first_root = chains[0]["nodes"][0]
    assert first_root["symbol"] == "target_parser"
    assert "dynamic_backtrace_span" in first_root.get("slice_reasons", [])


def test_verifier_probe_compares_against_baseline_and_reports_new_failures(tmp_path, monkeypatch):
    tools_mod = _load("tools")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "lib.rs").write_text("pub fn val() -> i32 { 1 }\n", encoding="utf-8")
    (tmp_path / "tests" / "cli_tests.rs").write_text("#[test]\nfn pre_existing() {}\n", encoding="utf-8")

    tools_list, state = tools_mod.make_tools(tmp_path, post_strip_check=False)
    try:
        tools_by_name = {t.name: t for t in tools_list}
        edit_out = tools_by_name["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "1",
            "new_text": "2",
        })
        assert "Updated" in edit_out

        monkeypatch.setattr(tools_mod.shutil, "which", lambda _cmd: "cargo")
        seen_contents = []

        def fake_run_mixed(cmd, cwd=None, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=None):
            lib_text = (Path(cwd) / "src" / "lib.rs").read_text(encoding="utf-8")
            seen_contents.append(("mixed", lib_text, list(cmd)))
            if "{ 2 }" in lib_text:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    "test pre_existing ... FAILED\ntest new_reg ... FAILED\n\ntest result: FAILED. 3 passed; 2 failed; 0 ignored\n",
                    "",
                )
            return subprocess.CompletedProcess(
                cmd,
                1,
                "test pre_existing ... FAILED\n\ntest result: FAILED. 4 passed; 1 failed; 0 ignored\n",
                "",
            )

        monkeypatch.setattr(tools_mod.subprocess, "run", fake_run_mixed)
        res_mixed = json.loads(tools_by_name["verifier_probe"].invoke({
            "probe_type": "existing_test",
            "package": "demo",
            "test_target": "cli_tests",
        }))
        assert res_mixed["status"] == "failed"
        assert res_mixed["baseline_status"] == "failed"
        assert res_mixed["baseline_failed_tests"] == ["pre_existing"]
        assert res_mixed["new_failed_tests"] == ["new_reg"]
        assert res_mixed["baseline_classification"] == "code"
        assert "{ 2 }" in (state.root / "src" / "lib.rs").read_text(encoding="utf-8")
        assert len(seen_contents) == 2 and "{ 1 }" in seen_contents[1][1]

        def fake_run_preexisting_only(cmd, cwd=None, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=None):
            return subprocess.CompletedProcess(
                cmd,
                1,
                "test pre_existing ... FAILED\n\ntest result: FAILED. 4 passed; 1 failed; 0 ignored\n",
                "",
            )

        monkeypatch.setattr(tools_mod.subprocess, "run", fake_run_preexisting_only)
        res_pre = json.loads(tools_by_name["verifier_probe"].invoke({
            "probe_type": "existing_test",
            "package": "demo",
            "test_target": "cli_tests",
        }))
        assert res_pre["status"] == "failed"
        assert res_pre["baseline_status"] == "failed"
        assert res_pre["baseline_failed_tests"] == ["pre_existing"]
        assert res_pre["new_failed_tests"] == []
        assert res_pre["baseline_classification"] == "unknown"
        assert "unpatched baseline" in (res_pre.get("baseline_note") or "")
        assert "{ 2 }" in (state.root / "src" / "lib.rs").read_text(encoding="utf-8")
    finally:
        state.close()


def test_summarize_horizontal_scope_prioritizes_centrality_and_traits(tmp_path):
    ckg_mod = _load("rust_ckg")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src" / "bin" / "rm").mkdir(parents=True)
    (tmp_path / "src" / "bin" / "set-version").mkdir(parents=True)
    (tmp_path / "src" / "lib.rs").write_text(
        "pub mod metadata;\npub mod loader;\npub mod io_mod;\npub fn shared_root() {}\n",
        encoding="utf-8",
    )
    filler_sigs = "\n".join(f"pub fn filler_fn_{i}<'a>(s: &'a str) -> &'a str {{ s }}" for i in range(12))
    for name in ("a_alpha", "b_beta", "c_gamma", "d_delta"):
        (tmp_path / "src" / f"{name}.rs").write_text(filler_sigs + "\n", encoding="utf-8")
    (tmp_path / "src" / "metadata.rs").write_text(
        "pub fn read_workspace_metadata() {}\npub fn resolve_manifest() {}\n",
        encoding="utf-8",
    )
    io_methods = "\n".join(f"    fn read_{i}<'a>(&'a self, buf: &'a str) -> &'a str;" for i in range(8))
    (tmp_path / "src" / "io_mod.rs").write_text(
        f"pub trait HeavyReader {{\n{io_methods}\n}}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "loader.rs").write_text(
        "pub trait AssetLoader {\n    fn load_asset<'a, 'b>(&'a self, key: &'b str) -> &'a str;\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "bin" / "upgrade.rs").write_text(
        "use demo::metadata::read_workspace_metadata;\nfn main() { read_workspace_metadata(); }\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "bin" / "set-version" / "set_version.rs").write_text(
        "use demo::metadata::resolve_manifest;\nfn exec() { resolve_manifest(); }\nfn helper() {}\nfn check() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "bin" / "rm" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

    graph = ckg_mod.RustCodeGraph(tmp_path)
    cross_bin = graph.summarize_horizontal_scope(["src/bin/upgrade.rs"], mode="cross_binary", max_chars=520)
    assert "Sibling Binary Imports & Helpers" in cross_bin
    assert "src/bin/set-version/set_version.rs" in cross_bin
    assert "src/metadata.rs" in cross_bin
    assert "src/a_alpha.rs" not in cross_bin

    lifetime = graph.summarize_horizontal_scope(["src/metadata.rs"], mode="lifetime", max_chars=750)
    assert "src/io_mod.rs" in lifetime
    assert "AssetLoader" in lifetime
    assert "src/loader.rs" in lifetime
    assert "[suspect]" in lifetime


def test_slicer_is_standalone_from_ckg_and_supports_contiguous_window_fallback(tmp_path):
    """Verify rust_slicer loads without rust_ckg and renders contiguous [WINDOW] excerpts."""
    import sys

    removed_ckg = sys.modules.pop("rust_ckg", None)
    try:
        spec = importlib.util.spec_from_file_location("standalone_slicer_test", Path(__file__).with_name("rust_slicer.py"))
        slicer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(slicer)
        assert "rust_ckg" not in sys.modules
    finally:
        if removed_ckg is not None:
            sys.modules["rust_ckg"] = removed_ckg

    (tmp_path / "src").mkdir(parents=True)
    body_lines = "\n".join(f"    let v_{i} = {i};" for i in range(1, 90))
    (tmp_path / "src" / "big.rs").write_text(
        f"pub struct BigCfg;\npub fn long_work(cfg: &BigCfg) -> i32 {{\n{body_lines}\n    v_45\n}}\n",
        encoding="utf-8",
    )
    chains = [{
        "chain_id": "C1",
        "nodes": [{"path": "src/big.rs", "symbol": "long_work", "line_start": 2, "line_end": 92, "line": 46, "role": "root_candidate"}],
    }]
    bb_off = {"dynamic_observations": {"frames": [{"path": "src/big.rs", "line": 46, "symbol": "long_work"}], "symbols": ["long_work"]}}
    win_txt, win_stats = slicer.build_sliced_snippet_context(
        tmp_path, chains, blackboard=bb_off, max_display_lines=20, verbatim_root_max_lines=20,
    )
    assert "[WINDOW]" in win_txt and "[SLICED]" not in win_txt
    assert "46: " in win_txt
    assert win_stats["verbatim_ranges"] == []
    assert "long_work" in win_stats["active_symbols"]

    numbered_raw = "\n".join(f"{i}: let x_{i} = {i};" for i in range(1, 80))
    ex_win = slicer.slice_shared_read_excerpt(
        "src/big.rs:1-79", numbered_raw, blackboard=bb_off, chains=chains, max_display_lines=20,
    )
    assert ex_win["sliced"] is False and ex_win["truncated"] is True
    assert "[SLICED]" not in ex_win["text"]

    fake_state = SimpleNamespace(
        ckg=None,
        root=tmp_path,
        _red_observations=[{"frames": [{"path": "src/big.rs", "line": 46, "symbol": "long_work"}], "failures": ["t1"]}],
        _reproduced_regressions={},
    )
    dyn = slicer.extract_dynamic_observations(fake_state)
    assert dyn["files"] == ["src/big.rs"] and dyn["symbols"] == ["long_work"]
