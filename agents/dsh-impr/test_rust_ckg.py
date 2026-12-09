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


def test_query_neighborhood_file_overview_locality_consumers_and_summary(tmp_path):
    """Verify lean file overview, locality-ranked callers/callees, enum/struct consumers, and summarize_ckg_note."""
    ckg = _load_ckg()
    root = tmp_path / "nb_ws"
    root.mkdir(parents=True)
    (root / "Cargo.toml").write_text('[workspace]\nmembers = ["core_a", "other_b", "app"]\n', encoding="utf-8")
    for cr in ("core_a", "other_b", "app"):
        (root / cr / "src").mkdir(parents=True)
        (root / cr / "Cargo.toml").write_text(f'[package]\nname = "{cr}"\nversion = "0.1.0"\n', encoding="utf-8")

    (root / "core_a" / "src" / "helper.rs").write_text(
        "pub fn process(x: i32) -> i32 { x + 1 }\n"
        "pub fn core_helper(x: i32) -> i32 { x + 2 }\n",
        encoding="utf-8",
    )
    (root / "core_a" / "src" / "lib.rs").write_text(
        "pub mod helper;\n"
        "use crate::helper::{process, core_helper};\n"
        "pub enum Mode { Fast, Safe }\n"
        "pub struct Config { pub retries: u8 }\n"
        "pub fn local_entry() -> i32 { process(1) + core_helper(1) }\n",
        encoding="utf-8",
    )
    (root / "other_b" / "src" / "lib.rs").write_text(
        "pub fn process(x: i32) -> i32 { x * 2 }\n"
        "pub fn unrelated_caller() -> i32 { core_helper(3) }\n",
        encoding="utf-8",
    )
    (root / "app" / "src" / "lib.rs").write_text(
        "use core_a::{Mode, Config, core_helper};\n"
        "pub fn use_all(m: Mode) -> i32 {\n"
        "    let _cfg = Config { retries: 2 };\n"
        "    match m {\n"
        "        Mode::Fast => core_helper(1),\n"
        "        _ => 0,\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    graph = ckg.RustCodeGraph(root)

    # 1. File overview omits redundant items/impl_blocks and includes structure_tree + module deps
    nb_file = graph.query_neighborhood("core_a/src/lib.rs")
    assert nb_file["mode"] == "file"
    assert "structure_tree" in nb_file
    assert "items" not in nb_file
    assert "impl_blocks" not in nb_file
    assert "core_a/src/helper.rs" in (nb_file.get("imports_from") or [])

    nb_plain = graph.query_neighborhood("core_a/src/lib.rs", include_structure_tree=False)
    assert "structure_tree" not in nb_plain
    assert "items" in nb_plain

    # 2. Locality ranking prioritizes same-crate/imported callers & callees over unrelated crate collisions
    nb_entry = graph.query_neighborhood("local_entry", max_neighbors=2)
    proc_entry = next(c for c in nb_entry["callees"] if c["name"] == "process")
    assert proc_entry["defined_at"][0].startswith("core_a/src/helper.rs:")

    nb_helper = graph.query_neighborhood("core_helper", max_neighbors=2)
    caller_paths = [c["path"] for c in nb_helper["callers"]]
    assert caller_paths == ["core_a/src/lib.rs", "app/src/lib.rs"]
    assert "other_b/src/lib.rs" not in caller_paths

    # 3. Enum match & pub struct literal consumers plus bounded summarize_ckg_note
    nb_enum = graph.query_neighborhood("Mode")
    assert any(
        c["path"] == "app/src/lib.rs" and c["wildcard_match"] is True
        for c in (nb_enum.get("enum_match_consumers") or [])
    )
    nb_struct = graph.query_neighborhood("Config")
    assert any(
        c["path"] == "app/src/lib.rs"
        for c in (nb_struct.get("struct_literal_consumers") or [])
    )

    summary = ckg.summarize_ckg_note(nb_enum, max_chars=260)
    assert summary.startswith("Symbol Mode")
    assert not summary.lstrip().startswith("{")
    assert len(summary) <= 260
