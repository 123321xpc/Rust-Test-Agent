import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def symbols(tmp_path):
    root = tmp_path.resolve()
    (root / "src").mkdir()
    (root / "src" / "lib.rs").write_text('''// fn hidden() {}
/* struct Comment; /* trait Nested {} */ */
const EXAMPLE: &str = r##"fn hidden_raw() {}"##;
static mut COUNTER: usize = 0;
macro_rules! make_widget { () => {}; }
pub mod inner {
    pub struct Widget;
    pub struct WidgetBuilder;
    pub enum Choice { One }
    pub trait Draw { fn draw(&self); }
    impl<'a> Draw for Widget {
        fn draw(&self) {}
    }
    pub async fn run() {}
}
''', encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "integration.rs").write_text("struct TestOnlyWidget;\n", encoding="utf-8")
    (root / "target").mkdir()
    (root / "target" / "generated.rs").write_text("struct Generated;", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("rust_symbols_test", Path(__file__).with_name("rust_symbols.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def resolve(path):
        p = (root / path).resolve()
        if not p.is_relative_to(root):
            raise ValueError("outside working copy")
        return p
    return module.make_rust_symbols_tool(root, resolve)


def test_rust_symbols_uses_tree_sitter_ckg_for_defs_uses_and_callers(tmp_path, symbols):
    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "sym_ckg"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src" / "caller.rs").write_text(
        "// run() in comment\n"
        "use crate::inner::{Widget, run};\n"
        "pub fn invoke() {\n"
        '    let _s = "run() in string";\n'
        "    run();\n"
        "    let _w = Widget;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "reexport.rs").write_text(
        "pub use crate::inner::{Widget, run};\n"
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn inline_call() { super::inner::run(); }\n}\n",
        encoding="utf-8",
    )
    defs = json.loads(symbols.invoke({"name": "Widget", "exact": True}))
    assert defs["method"] == "tree_sitter_ckg"
    assert any(r["kind"] == "struct" and r["name"] == "Widget" for r in defs["results"])
    assert any(r["kind"] == "use" and r["path"] == "src/reexport.rs" for r in defs["results"])

    callers_prod = json.loads(symbols.invoke({"name": "run", "callers": True, "exact": True, "exclude_tests": True}))
    assert callers_prod["method"] == "tree_sitter_ckg"
    assert [(r["path"], r["line"]) for r in callers_prod["results"]] == [("src/caller.rs", 5)]

    mod_spec = importlib.util.spec_from_file_location("rust_symbols_ckg_api", Path(__file__).with_name("rust_symbols.py"))
    sym_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(sym_mod)
    ckg_spec = importlib.util.spec_from_file_location("ckg_for_sym", Path(__file__).with_name("rust_ckg.py"))
    ckg_mod = importlib.util.module_from_spec(ckg_spec)
    ckg_spec.loader.exec_module(ckg_mod)
    graph = ckg_mod.RustCodeGraph(root)

    assert any(it["name"] == "Widget" for it in sym_mod.lookup_symbol_details(root, "Widget", ckg=graph))
    assert any("Draw" in it["header"] for it in sym_mod.find_trait_implementations(root, "Draw", ckg=graph))
    assert any(it["path"] == "src/reexport.rs" for it in sym_mod.find_reexports(root, "Widget", ckg=graph))


def test_rust_symbols_allow_ckg_false_disables_lazy_ckg(tmp_path):
    """When allow_ckg=False (--no-ckg), rust_symbols must use text_approximation and never lazy-load CKG."""
    root = tmp_path.resolve()
    (root / "src").mkdir()
    (root / "src" / "lib.rs").write_text(
        "pub fn target_fn() -> i32 { 1 }\npub fn caller_fn() -> i32 { target_fn() }\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("rust_symbols_nockg", Path(__file__).with_name("rust_symbols.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def resolve(path):
        return (root / path).resolve()

    tool = mod.make_rust_symbols_tool(root, resolve, ckg=None, allow_ckg=False)
    defs = json.loads(tool.invoke({"name": "target_fn", "exact": True}))
    assert defs["method"] == "text_approximation"
    assert any(r["name"] == "target_fn" for r in defs["results"])

    callers = json.loads(tool.invoke({"name": "target_fn", "callers": True, "exact": True}))
    assert callers["method"] == "text_approximation"
    assert [(r["path"], r["line"]) for r in callers["results"]] == [("src/lib.rs", 2)]
