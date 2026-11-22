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


def test_ckg_incremental_cache_updates_on_file_edit(tmp_path):
    ckg = _load_ckg()
    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "inc"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir()
    lib = root / "src" / "lib.rs"
    lib.write_text("pub fn alpha() {}\n", encoding="utf-8")
    graph = ckg.RustCodeGraph(root)
    res1 = graph.query_neighborhood("alpha")
    assert len(res1["definitions"]) == 1
    time.sleep(0.02)
    lib.write_text("pub fn alpha() {}\npub fn beta() { alpha(); }\n", encoding="utf-8")
    res2 = graph.query_neighborhood("alpha")
    assert any(c["caller"] == "beta" for c in res2["callers"])


def test_query_neighborhood_resolves_symbol_inside_a_file(tmp_path):
    """`file.rs:symbol` must return the symbol's definition, not an empty result."""
    ckg = _load_ckg()
    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "symfile"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "lib.rs").write_text(
        "pub fn consume_string() -> u32 {\n    1\n}\n\npub fn other() -> u32 {\n    2\n}\n",
        encoding="utf-8",
    )
    graph = ckg.RustCodeGraph(root)
    res = graph.query_neighborhood("src/lib.rs:consume_string")
    assert res.get("mode") == "file_symbol"
    assert not res.get("error")
    assert [it["name"] for it in res["items"]] == ["consume_string"]


def test_parse_rust_file_tracks_enum_variants_and_match_sites():
    ckg = _load_ckg()
    parsed = ckg.parse_rust_file(
        "pub enum Tok { Alpha, Beta }\n"
        "pub fn run(t: Tok) -> i32 {\n"
        "    match t {\n"
        "        Tok::Alpha => 1,\n"
        "        _ => 0,\n"
        "    }\n"
        "}\n",
        "src/eval.rs",
    )
    tok_sym = next(s for s in parsed.items if s["kind"] == "enum" and s["name"] == "Tok")
    assert tok_sym["variants"] == ["Alpha", "Beta"]
    assert parsed.match_sites
    ms = parsed.match_sites[0]
    assert ms["fn_name"] == "run"
    assert ms["has_wildcard"] is True
    assert "Alpha" in ms["pattern_idents"]
