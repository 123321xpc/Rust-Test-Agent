"""Tests for Rust token-aware CKG parser, neighborhood lookup, and fault propagation chains."""

import importlib.util
import json
import time
from pathlib import Path


def _load_ckg():
    spec = importlib.util.spec_from_file_location("rust_ckg_test", Path(__file__).with_name("rust_ckg.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ckg_extracts_reexports_derives_traits_and_call_edges(tmp_path):
    ckg = _load_ckg()
    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "my-crate"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "inner.rs").write_text("""
pub trait FormatValue {
    fn format_it(&self) -> String;
}

#[derive(Debug, Clone)]
pub struct Worker {
    pub id: u32,
}

impl FormatValue for Worker {
    fn format_it(&self) -> String {
        format_core(self.id)
    }
}

fn format_core(id: u32) -> String {
    id.to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_worker() {
        let _ = super::format_core(1);
    }
}
""", encoding="utf-8")
    (root / "src" / "lib.rs").write_text("""
pub mod inner;
pub use crate::inner::{Worker, FormatValue};

pub fn entry(w: &Worker) -> String {
    w.format_it()
}
""", encoding="utf-8")

    tool, graph = ckg.make_rust_ckg_tool(root)
    nb_worker = json.loads(tool.invoke({"target": "Worker", "hops": 1}))
    assert nb_worker["definitions"][0]["vis"] == "pub"
    assert "my_crate::Worker" in nb_worker["definitions"][0]["public_paths"]
    traits = {t["trait"] for t in nb_worker["trait_impls"]}
    assert {"Debug", "Clone", "FormatValue"} <= traits

    nb_core = json.loads(tool.invoke({"target": "format_core", "hops": 2}))
    caller_names = {c["caller"] for c in nb_core["callers"]}
    assert "format_it" in caller_names
    assert "test_worker" not in caller_names  # excluded test function

    chains = graph.build_fault_chains(["entry"], max_chains=3, max_depth=3)
    assert chains
    symbols_in_chain = [n["symbol"] for n in chains[0]["nodes"]]
    assert "entry" in symbols_in_chain
    assert "format_it" in symbols_in_chain
    assert "format_core" in symbols_in_chain


def test_ckg_extracts_1hop_type_context_and_bm25_rrf(tmp_path):
    ckg = _load_ckg()
    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "mat"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "matrix.rs").write_text("""
pub trait MatrixOps {
    fn rows(&self) -> usize;
}

#[derive(Debug, Clone)]
pub struct RealMatrix {
    pub data: Vec<Vec<f64>>,
    shape: ShapeSpec,
}

pub struct ShapeSpec(pub usize, pub usize);

impl RealMatrix {
    pub fn from_rows(data: Vec<Vec<f64>>) -> Self {
        let shape = ShapeSpec(data.len(), 0);
        Self { data, shape }
    }

    pub fn get_entry(&self, row: usize, col: usize) -> f64 {
        self.data[row][col]
    }
}

impl MatrixOps for RealMatrix {
    fn rows(&self) -> usize {
        self.shape.0
    }
}

pub fn extract_upper_triangle(m: &RealMatrix, k: usize) -> RealMatrix {
    let _ = m.get_entry(0, k);
    RealMatrix::from_rows(vec![])
}
""", encoding="utf-8")

    graph = ckg.RustCodeGraph(root)
    tc = graph.extract_type_context(
        [],
        seed_symbols=["extract_upper_triangle"],
        query_terms=["entry", "matrix"],
        allow_1hop_neighbors=True,
    )
    assert "RealMatrix" in tc["text"]
    assert "ShapeSpec" in tc["text"]
    assert "pub data: Vec<Vec<f64>>" in tc["text"]
    assert "get_entry" in tc["text"]
    assert "from_rows" in tc["text"]
    assert "(pub usize, pub usize)" in tc["text"]
    assert "MatrixOps" in tc["text"]

    nb_type = graph.query_neighborhood("RealMatrix")
    assert "type_context" in nb_type
    assert "get_entry" in nb_type["type_context"]

    hits = graph.retrieve_relevant_items("upper triangle matrix entry", top_k=3)
    assert hits
    assert hits[0]["name"] == "extract_upper_triangle"

    nb_fuzzy = graph.query_neighborhood("upper triangle matrix")
    assert nb_fuzzy["definitions"] == []
    assert any(h["name"] == "extract_upper_triangle" for h in nb_fuzzy.get("bm25_rrf_matches", []))

    chains = graph.build_fault_chains([], issue_text="upper triangle matrix entry bug")
    assert chains and chains[0]["nodes"][0]["symbol"] == "extract_upper_triangle"


def test_build_fault_chains_respects_owner_qualifier(tmp_path):
    """Owner::method seeds like ProgressBarWidget::new must not latch onto unrelated Type::new definitions."""
    ckg = _load_ckg()
    root = tmp_path / "owned_ws"
    (root / "crates" / "autodiff" / "src").mkdir(parents=True)
    (root / "crates" / "train" / "src").mkdir(parents=True)
    (root / "crates" / "autodiff" / "src" / "lib.rs").write_text(
        "pub struct Gradients;\nimpl Gradients {\n    pub fn new() -> Self { Gradients }\n}\n",
        encoding="utf-8",
    )
    (root / "crates" / "train" / "src" / "progress.rs").write_text(
        "pub struct ProgressBarWidget;\nimpl ProgressBarWidget {\n    pub fn render(&self) {}\n}\n",
        encoding="utf-8",
    )
    graph = ckg.RustCodeGraph(root)
    chains = graph.build_fault_chains(
        ["ProgressBarWidget::new"],
        max_chains=2,
        issue_symbols=["ProgressBarWidget::new"],
        issue_text="Add progress estimation using ProgressBarWidget::new",
    )
    paths = [n["path"] for ch in chains for n in ch.get("nodes", [])]
    assert "crates/train/src/progress.rs" in paths
    assert "crates/autodiff/src/lib.rs" not in paths


def test_ckg_confidence_hub_damping_and_excluded_nodes(tmp_path):
    """Verify BM25 raw/margin confidence fields, upward-only capped test slicing, hub damping, and excluded_nodes."""
    ckg = _load_ckg()
    root = tmp_path / "hub_ws"
    (root / "crates" / "core" / "src").mkdir(parents=True)
    (root / "crates" / "app" / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/core", "crates/app"]\n', encoding="utf-8")
    (root / "crates" / "core" / "Cargo.toml").write_text('[package]\nname = "my_core"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "crates" / "app" / "Cargo.toml").write_text('[package]\nname = "my_app"\nversion = "0.1.0"\n', encoding="utf-8")
    hub_callers = "\n".join(f"pub fn caller_{i}() {{ hub_fn(); }}" for i in range(35))
    (root / "crates" / "core" / "src" / "lib.rs").write_text(
        f"pub fn hub_fn() {{}}\n{hub_callers}\npub fn target_x() {{}}\n"
        "pub fn entry_hub() { hub_fn(); target_x(); }\n",
        encoding="utf-8",
    )
    (root / "crates" / "app" / "src" / "lib.rs").write_text(
        "use my_core::target_x;\npub fn run_app() { target_x(); }\n",
        encoding="utf-8",
    )

    graph = ckg.RustCodeGraph(root)
    hits = graph.retrieve_relevant_items("run_app", top_k=3)
    assert hits and hits[0]["exact_name_match"] is True
    assert hits[0]["raw_struct_score"] >= 4.0 and hits[0]["top_margin"] > 1.0

    sel = graph.select_tests_for_slice(["hub_fn"], ["crates/core/src/lib.rs"], max_hops=2)
    assert len(sel["slice_symbols"]) <= 120
    sel_upward_only = graph.select_tests_for_slice(["run_app"], ["crates/app/src/lib.rs"], max_hops=2)
    assert "target_x" not in sel_upward_only["slice_symbols"]

    chains_hub = graph.build_fault_chains(["hub_fn", "target_x"], issue_symbols=["target_x"])
    assert len(chains_hub) == 2
    assert "hub_damped" in chains_hub[0]["nodes"][0].get("slice_reasons", [])
    assert chains_hub[0]["nodes"][0]["suspiciousness"] < chains_hub[1]["nodes"][0]["suspiciousness"]

    chains_hop = graph.build_fault_chains(["entry_hub"], max_chains=1, max_depth=1)
    assert chains_hop and [n["symbol"] for n in chains_hop[0]["nodes"]] == ["entry_hub", "target_x"]

    chains_excl = graph.build_fault_chains(["target_x"], excluded_nodes={"crates/core/src/lib.rs"})
    assert all(n["path"] != "crates/core/src/lib.rs" for ch in chains_excl for n in ch.get("nodes", []))


def test_ckg_public_decoupled_interfaces(tmp_path):
    """Verify CKG public query, alignment, and frontier-expansion interfaces are free of CoSIL coupling."""
    import inspect

    ckg = _load_ckg()
    root = tmp_path / "decoupled_ckg"
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text('[package]\nname = "dec"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src" / "helper.rs").write_text(
        "pub fn leaf_compute(x: i32) -> i32 {\n    x + 1\n}\n",
        encoding="utf-8",
    )
    (root / "src" / "lib.rs").write_text(
        "pub mod helper;\nuse crate::helper::leaf_compute;\npub fn entry_api(x: i32) -> i32 {\n    leaf_compute(x)\n}\n",
        encoding="utf-8",
    )

    tool, graph = ckg.make_rust_ckg_tool(root)
    assert "discard_node" not in inspect.signature(tool.func).parameters
    assert len(graph.iter_parsed_files(exclude_tests=True)) == 2
    assert "clone" in graph.generic_stopwords()

    nb_plain = graph.query_neighborhood("src/lib.rs", include_structure_tree=False)
    assert "structure_tree" not in nb_plain

    aligned = graph.align_fault_chains([{
        "chain_id": "C1",
        "nodes": [{"path": "missing/path.rs", "symbol": "leaf_compute", "line_start": 1, "role": "root_candidate"}],
    }])
    assert aligned[0]["nodes"][0]["path"] == "src/helper.rs"
    assert aligned[0]["nodes"][0]["line_start"] == 1

    exp_file = graph.expand_frontier_neighbors(path="src/lib.rs")
    assert exp_file["structured_hint"] is True
    assert any("src/helper.rs" in nb for nb in exp_file["neighbors"])

    exp_sym = graph.expand_frontier_neighbors(target="leaf_compute")
    assert exp_sym["resolved_path"] == "src/helper.rs"
    assert any("src/lib.rs:entry_api" == nb for nb in exp_sym["neighbors"])

    (root / "src" / "extra.rs").write_text("pub fn extra_fn() {}\n", encoding="utf-8")
    graph.invalidate_cache()
    assert any(pf.rel_path == "src/extra.rs" for pf in graph.iter_parsed_files(exclude_tests=True))
