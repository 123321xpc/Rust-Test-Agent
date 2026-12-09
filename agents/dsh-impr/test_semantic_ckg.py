"""Tests for Two-Tier Hybrid Compiler-Guided Semantic Contract Graph (SCG)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest


def _load(name: str):
    path = Path(__file__).parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"scg_test_{name.replace('/', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_multi_type_repo(root: Path) -> None:
    (root / "Cargo.toml").write_text('[package]\nname = "scg_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "lib.rs").write_text(
        "pub mod alpha;\npub mod beta;\npub mod service;\n",
        encoding="utf-8",
    )
    (root / "src" / "alpha.rs").write_text(
        "pub struct Alpha;\n"
        "impl Alpha {\n"
        "    pub fn parse(&self, x: i32) -> i32 {\n"
        "        alpha_leaf(x)\n"
        "    }\n"
        "}\n"
        "pub fn alpha_leaf(v: i32) -> i32 { v + 1 }\n",
        encoding="utf-8",
    )
    (root / "src" / "beta.rs").write_text(
        "#[derive(Clone, Copy)]\n"
        "pub struct Beta;\n"
        "impl Beta {\n"
        "    pub fn parse(&self, x: i32) -> i32 {\n"
        "        beta_leaf(x)\n"
        "    }\n"
        "}\n"
        "pub fn beta_leaf(v: i32) -> i32 { v + 2 }\n",
        encoding="utf-8",
    )
    (root / "src" / "service.rs").write_text(
        "use std::sync::{Arc, Mutex};\n"
        "use crate::alpha::Alpha;\n"
        "use crate::beta::Beta;\n"
        "\n"
        "pub type EngineAlias = Alpha;\n"
        "\n"
        "pub struct Service {\n"
        "    pub inner: Arc<Mutex<EngineAlias>>,\n"
        "}\n"
        "\n"
        "impl Service {\n"
        "    pub fn run(&self) -> i32 {\n"
        "        self.inner.parse(1)\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn call_beta_only(opt: Option<Beta>) -> i32 {\n"
        "    if let Some(b) = opt {\n"
        "        return b.parse(2);\n"
        "    }\n"
        "    0\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_alpha.rs").write_text(
        "use scg_demo::alpha::Alpha;\n"
        "#[test]\n"
        "fn test_alpha_parse_only() {\n"
        "    let a = Alpha;\n"
        "    assert_eq!(a.parse(1), 2);\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_beta.rs").write_text(
        "use scg_demo::beta::Beta;\n"
        "#[test]\n"
        "fn test_beta_parse_only() {\n"
        "    let b = Beta;\n"
        "    assert_eq!(b.parse(1), 3);\n"
        "}\n",
        encoding="utf-8",
    )


def test_tier1_receiver_disambiguation_aliases_fields_and_ablation_fallback(tmp_path):
    ckg_mod = _load("rust_ckg")
    impact_mod = _load("rust_impact")
    _write_multi_type_repo(tmp_path)

    graph = ckg_mod.RustCodeGraph(tmp_path)
    sem_idx = graph.semantic_index()

    # Cross-file field projection through Arc<Mutex<EngineAlias>> -> Alpha
    pf_srv = graph.get_parsed_file(tmp_path / "src" / "service.rs")
    assert pf_srv is not None
    run_edge = next(e for e in pf_srv.call_edges if e.get("caller") == "run" and e.get("callee") == "parse")
    r_type, _r_trait, _r_bounds = sem_idx.resolve_edge_receiver(run_edge)
    assert r_type == "Alpha"

    # Neighborhood query on Alpha::parse excludes call_beta_only
    nb_alpha = graph.query_neighborhood("Alpha::parse", exclude_tests=True)
    caller_names = {c["caller"] for c in nb_alpha["callers"]}
    assert "run" in caller_names
    assert "call_beta_only" not in caller_names

    # Test selection T_R for src/alpha.rs keeps test_alpha_parse_only and prunes test_beta_parse_only
    sel_alpha = graph.select_tests_for_slice(slice_files=["src/alpha.rs"])
    test_names = {t["test_name"] for t in sel_alpha["direct_tests"] + sel_alpha["impact_tests"]}
    assert "test_alpha_parse_only" in test_names
    assert "test_beta_parse_only" not in test_names

    # Fault chain expansion follows Service::run -> Alpha::parse -> alpha_leaf (never Beta)
    chains = graph.build_fault_chains(["Service::run"], seed_files=["src/service.rs"], max_chains=1, max_depth=3)
    chain_syms = [n["symbol"] for n in chains[0]["nodes"]]
    assert chain_syms == ["run", "parse", "alpha_leaf"]
    assert chains[0]["nodes"][1]["path"] == "src/alpha.rs"
    assert "exact_owner" in chains[0]["nodes"][1].get("slice_reasons", [])

    # Impact surface for src/beta.rs excludes Service::run (which calls Alpha.parse)
    surface_beta = impact_mod.build_impact_surface(graph, ["src/beta.rs"])
    consumer_callers = {c["caller"] for c in surface_beta["consumers"] if c.get("call") == "parse"}
    assert "call_beta_only" in consumer_callers
    assert "run" not in consumer_callers

    # Ablation fallback (--no-semantic-ckg): disables semantic type disambiguation cleanly
    graph.semantic_enabled = False
    sel_lexical = graph.select_tests_for_slice(slice_files=["src/alpha.rs"])
    lex_test_names = {t["test_name"] for t in sel_lexical["direct_tests"] + sel_lexical["impact_tests"]}
    assert "test_alpha_parse_only" in lex_test_names
    assert "test_beta_parse_only" in lex_test_names


def test_tier2_ownership_witness_and_non_clone_capability_guard(tmp_path):
    ckg_mod = _load("rust_ckg")
    diag_mod = _load("rust_diagnostics")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "own_test"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "pub struct Handle { pub fd: i32 }\n"
        "fn consume(_h: Handle) {}\n"
        "pub fn broken_move() {\n"
        "    let h = Handle { fd: 7 };\n"
        "    consume(h);\n"
        "    let _x = h.fd;\n"
        "}\n",
        encoding="utf-8",
    )
    graph = ckg_mod.RustCodeGraph(tmp_path)
    caps = graph.query_type_capabilities("Handle")
    assert caps["defined_in_workspace"] is True
    assert caps["has_clone"] is False and caps["has_copy"] is False

    raw_rustc = {
        "level": "error",
        "code": {"code": "E0382"},
        "message": "borrow of moved value: `h`",
        "spans": [
            {
                "file_name": "src/lib.rs",
                "line_start": 4,
                "line_end": 4,
                "column_start": 9,
                "column_end": 10,
                "is_primary": False,
                "label": "move occurs because `h` has type `Handle`, which does not implement the `Copy` trait",
            },
            {
                "file_name": "src/lib.rs",
                "line_start": 5,
                "line_end": 5,
                "column_start": 13,
                "column_end": 14,
                "is_primary": False,
                "label": "value moved here",
            },
            {
                "file_name": "src/lib.rs",
                "line_start": 6,
                "line_end": 6,
                "column_start": 14,
                "column_end": 15,
                "is_primary": True,
                "label": "value borrowed here after move",
            },
        ],
        "children": [
            {
                "level": "help",
                "message": "consider borrowing instead",
                "spans": [
                    {
                        "file_name": "src/lib.rs",
                        "line_start": 5,
                        "line_end": 5,
                        "column_start": 13,
                        "column_end": 14,
                        "label": "helpful hint",
                    }
                ],
            }
        ],
    }
    simp = diag_mod._simplify(raw_rustc)
    # Child span retains line_end and label after compaction
    assert simp["children"][0]["spans"][0]["line_end"] == 5
    assert simp["children"][0]["spans"][0]["label"] == "helpful hint"

    kept, _ = diag_mod.compact_diagnostics([simp])
    diag_mod.attach_snippets_and_lookup(kept, tmp_path, ckg=graph)
    witness = kept[0].get("causal_witness", "")
    assert "[ORIGIN]" in witness
    assert "[LOAN_OR_MOVE]" in witness
    assert "[CONFLICT_USE]" in witness
    assert "pub fn broken_move()" in witness
    assert "lacks `Copy`/`Clone`" in witness


def test_tier2_macro_expansion_bridge_and_proc_macro_lookup(tmp_path):
    ckg_mod = _load("rust_ckg")
    diag_mod = _load("rust_diagnostics")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "mac_test"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "macros" / "src").mkdir(parents=True)
    (tmp_path / "macros" / "Cargo.toml").write_text(
        '[package]\nname = "mac_derive"\nversion = "0.1.0"\n[lib]\nproc-macro = true\n',
        encoding="utf-8",
    )
    (tmp_path / "macros" / "src" / "lib.rs").write_text(
        "#[proc_macro_derive(MyMacro)]\n"
        "pub fn derive_my_macro(_input: TokenStream) -> TokenStream {\n"
        "    TokenStream::new()\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "lib.rs").write_text(
        "macro_rules! inner_m {\n"
        "    ($e:expr) => { $e + 1 };\n"
        "}\n"
        "pub fn use_macro() {\n"
        "    let _ = inner_m!(\"bad\");\n"
        "}\n",
        encoding="utf-8",
    )
    graph = ckg_mod.RustCodeGraph(tmp_path)
    assert "MyMacro" in graph.semantic_index().proc_macros

    raw_rustc = {
        "level": "error",
        "code": {"code": "E0369"},
        "message": "cannot add `{integer}` to `&str`",
        "spans": [
            {
                "file_name": "src/lib.rs",
                "line_start": 2,
                "line_end": 2,
                "column_start": 20,
                "column_end": 26,
                "is_primary": True,
                "expansion": {
                    "macro_decl_name": "inner_m!",
                    "span": {
                        "file_name": "src/lib.rs",
                        "line_start": 5,
                        "line_end": 5,
                        "column_start": 13,
                        "column_end": 28,
                        "expansion": {
                            "macro_decl_name": "#[derive(MyMacro)]",
                            "span": {
                                "file_name": "src/lib.rs",
                                "line_start": 4,
                                "line_end": 4,
                                "column_start": 1,
                                "column_end": 18,
                            },
                        },
                    },
                    "def_site_span": {
                        "file_name": "src/lib.rs",
                        "line_start": 1,
                        "line_end": 3,
                        "column_start": 1,
                        "column_end": 2,
                    },
                },
            }
        ],
        "children": [],
    }
    simp = diag_mod._simplify(raw_rustc)
    assert simp["spans"][0]["expansion"]["span"]["expansion"]["macro_decl_name"] == "#[derive(MyMacro)]"
    kept, _ = diag_mod.compact_diagnostics([simp])
    diag_mod.attach_snippets_and_lookup(kept, tmp_path, ckg=graph)
    bridge = kept[0].get("macro_bridge", "")
    assert "depth=1 call_site inner_m! @ src/lib.rs:5" in bridge
    assert "macro_def inner_m! @ src/lib.rs:1" in bridge
    assert "depth=2 call_site #[derive(MyMacro)] @ src/lib.rs:4" in bridge
    assert "macro_def #[derive(MyMacro)] @ macros/src/lib.rs:2" in bridge


def test_real_cargo_check_compiler_verified_edge_feedback_loop(tmp_path):
    if shutil.which("cargo") is None:
        pytest.skip("cargo not available on PATH")

    ckg_mod = _load("rust_ckg")
    diag_mod = _load("rust_diagnostics")
    impact_mod = _load("rust_impact")

    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname = "real_scg_loop"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "api.rs").write_text(
        "pub enum Mode { Fast, Safe }\n"
        "pub trait Handler { fn handle(&self, v: i32) -> i32; }\n"
        "pub fn compute(a: i32, b: i32) -> i32 { a + b }\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "caller.rs").write_text(
        "use crate::api::{compute, Handler, Mode};\n"
        "pub struct MyH;\n"
        "impl Handler for MyH {\n"
        "    fn handle(&self, v: u8) -> i32 { v as i32 }\n"
        "}\n"
        "pub fn check_mode(m: Mode) -> i32 {\n"
        "    match m {\n"
        "        Mode::Fast => 1,\n"
        "    }\n"
        "}\n"
        "pub fn invoke() -> i32 {\n"
        "    compute(1)\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "lib.rs").write_text(
        "pub mod api;\npub mod caller;\n",
        encoding="utf-8",
    )

    graph = ckg_mod.RustCodeGraph(tmp_path)

    def resolve(rel):
        return (tmp_path / rel).resolve()

    check_tool = diag_mod.make_cargo_check_tool(tmp_path, resolve, ckg=graph)
    raw = check_tool.invoke({"manifest_path": "Cargo.toml"})
    payload = json.loads(raw)
    if payload["exit_code"] == 0:
        pytest.fail("Expected intentional compile errors to produce diagnostics")

    verified = graph.compiler_verified_edges()
    kinds = {e["kind"] for e in verified}
    assert "compiler_verified_call" in kinds
    assert "compiler_verified_trait_impl" in kinds
    assert "compiler_verified_enum_match" in kinds

    # Impact surface merges compiler_verified edges seamlessly
    surface = impact_mod.build_impact_surface(graph, ["src/api.rs"])
    assert "src/caller.rs" in surface["consumer_paths"]
    assert any(c.get("compiler_verified") for c in surface["consumers"])


def test_ablation_no_semantic_ckg_wiring(tmp_path):
    agent_mod = _load("agent")
    tool_defs_mod = _load("patching/tool_defs")

    cfg_on = agent_mod._resolve_ablation_config(None, ckg_enabled=True)
    assert cfg_on.semantic_ckg_enabled is True

    cfg_off = agent_mod._resolve_ablation_config({"semantic_ckg_enabled": False}, ckg_enabled=True)
    assert cfg_off.semantic_ckg_enabled is False

    cfg_no_ckg = agent_mod._resolve_ablation_config(None, ckg_enabled=False)
    assert cfg_no_ckg.semantic_ckg_enabled is False

    tools, state = tool_defs_mod.make_tools(tmp_path, enable_ckg=True, enable_semantic_ckg=False)
    try:
        assert state.ckg is not None
        assert state.ckg.semantic_enabled is False
        assert len(tools) > 0
    finally:
        state.close()
