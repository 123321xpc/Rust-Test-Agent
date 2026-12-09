"""Unit tests for the tree-sitter-rust AST parser backend (`ckg/ast_parser.py`)."""

import importlib.util
from pathlib import Path


def _load_ckg():
    spec = importlib.util.spec_from_file_location("rust_ckg_ast_test", Path(__file__).with_name("rust_ckg.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_impact():
    spec = importlib.util.spec_from_file_location("rust_impact_ast_test", Path(__file__).with_name("rust_impact.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ast_parser_handles_complex_generics_utf8_raw_strings_and_match_guards():
    ckg = _load_ckg()
    src = r'''
// 中文注释验证 UTF-8 字节偏移计算准确
pub use crate::nested::{self as self_alias, Alpha, Beta as B, *};

pub trait Service<'a, R>: Send {
    type Output;
    const VERSION: u32;
    fn handle(&self, req: R) -> Self::Output;
}

pub struct Wrapper<'a, T>(pub &'a T);

impl<'a, T> crate::Service<'a, T> for &'a mut Wrapper<'a, T>
where
    T: Fn() -> Option<i32> + Send,
{
    type Output = i32;
    const VERSION: u32 = 2;

    fn handle(&self, _req: T) -> Self::Output {
        let _ignored = r#"
            pub struct FakeInRawString { x: i32 }
            fn fake_fn() {}
        "#;
        let _ = helper_call::<u32>();
        2
    }
}

pub fn match_with_guard_and_nested(x: Option<i32>, y: i32) -> i32 {
    match x {
        Some(v) if matches!(y, _) => match v {
            0 => 10,
            _ => 20,
        },
        None => 0,
        Some(_) => 1,
    }
}
'''.lstrip()

    parsed = ckg.parse_rust_file(src, "src/complex.rs")
    assert parsed.has_syntax_errors is False
    assert parsed.module_path == "crate::complex"

    reexport_pairs = {(r["target"], r["exported_name"]) for r in parsed.reexports}
    assert ("crate::nested", "self_alias") in reexport_pairs
    assert ("crate::nested::Alpha", "Alpha") in reexport_pairs
    assert ("crate::nested::Beta", "B") in reexport_pairs
    assert ("crate::nested::*", "*") in reexport_pairs

    names = {it["name"]: it for it in parsed.items}
    assert "FakeInRawString" not in names
    assert "fake_fn" not in names

    tr = names["Service"]
    assert tr["kind"] == "trait" and tr["header_end_line"] == tr["line"]
    outputs = [it for it in parsed.items if it["name"] == "Output"]
    assert len(outputs) == 2 and all(it["kind"] == "type" for it in outputs)
    assert any("trait Service" in it["enclosing"] for it in outputs)
    assert any(it["enclosing"].startswith("impl<") for it in outputs)
    assert names["VERSION"]["kind"] == "const"

    assert names["Wrapper"]["fields"] == ["(pub &'a T)"]

    impl_blk = next(ib for ib in parsed.impl_blocks if ib.get("trait") == "Service")
    assert impl_blk["for_type"] == "Wrapper"

    handle_fn = names["handle"]
    assert "helper_call" in handle_fn["callees"]
    assert src[handle_fn["body_open_offset"]] == "{"

    # Outer match has NO top-level `_` wildcard (the `_` in `if matches!(y, _)`, inner match, and `Some(_)` must not leak).
    assert len(parsed.match_sites) == 2
    outer_match, inner_match = parsed.match_sites
    assert outer_match["line"] < inner_match["line"]
    assert outer_match["has_wildcard"] is False
    assert inner_match["has_wildcard"] is True
    assert inner_match["wildcard_line"] is not None


def test_ast_struct_literals_and_patterns_feed_impact_surface(tmp_path):
    ckg = _load_ckg()
    impact = _load_impact()
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "lit_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "cfg.rs").write_text(
        "pub struct Config {\n    pub retries: usize,\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "consumer.rs").write_text(
        "use crate::cfg::Config;\n"
        "// Config { not_a_literal } in comment\n"
        "pub fn make_cfg() -> Config {\n"
        "    let c = Config { retries: 3 };\n"
        "    let Config { retries } = c;\n"
        "    Config { retries }\n"
        "}\n",
        encoding="utf-8",
    )

    graph = ckg.RustCodeGraph(tmp_path)
    assert graph.parser_backend == "tree_sitter"
    pf = graph.get_parsed_file(tmp_path / "src" / "consumer.rs")
    assert pf is not None
    assert [sl["line"] for sl in pf.struct_literals] == [4, 5, 6]
    surface = impact.build_impact_surface(graph, ["src/cfg.rs"])
    assert "src/consumer.rs" in surface["consumer_paths"]
    sl_consumers = [c for c in surface["consumers"] if c.get("kind") == "struct_literal"]
    assert sl_consumers and sl_consumers[0]["producer_symbol"] == "Config"
