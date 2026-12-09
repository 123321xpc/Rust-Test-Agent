import importlib.util
import json
import shutil
from types import SimpleNamespace
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("rust_diagnostics_test", Path(__file__).with_name("rust_diagnostics.py"))
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


@pytest.mark.skipif(not shutil.which("cargo"), reason="cargo unavailable")
def test_cargo_check_reports_real_diagnostics(tmp_path):
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "diagnostics_example"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.rs").write_text('fn main() { let _: i32 = "wrong"; }\n', encoding="utf-8")
    def resolve(path):
        candidate = (tmp_path / path).resolve()
        if not candidate.is_relative_to(tmp_path.resolve()):
            raise ValueError("outside repository")
        return candidate
    check = diagnostics.make_cargo_check_tool(tmp_path, resolve)
    output = json.loads(check.invoke({}))
    error = next(d for d in output["diagnostics"] if d["code"] == "E0308")
    assert output["exit_code"] != 0
    assert error["category"] == "type_mismatch"
    assert any(s["file_name"].endswith("main.rs") and s["line_start"] == 1 for s in error["spans"])
    assert "Error" in check.invoke({"manifest_path": "../Cargo.toml"})


def test_enrich_diagnostic_attaches_catcoder_type_context(tmp_path):
    ckg_spec = importlib.util.spec_from_file_location("rust_ckg_diag_test", Path(__file__).with_name("rust_ckg.py"))
    ckg_mod = importlib.util.module_from_spec(ckg_spec)
    ckg_spec.loader.exec_module(ckg_mod)

    root = tmp_path.resolve()
    (root / "Cargo.toml").write_text('[package]\nname = "diag_tc"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "lib.rs").write_text('''
pub struct RealMatrix {
    pub rows_count: usize,
    pub cols_count: usize,
}

impl RealMatrix {
    pub fn get_row_dimension(&self) -> usize { self.rows_count }
    pub fn get_entry(&self, row: usize, col: usize) -> f64 { 0.0 }
}
''', encoding="utf-8")

    graph = ckg_mod.RustCodeGraph(root)
    diags = [
        {
            "level": "error",
            "code": "E0599",
            "message": "no method named `rows` found for struct `RealMatrix` in the current scope",
        },
        {
            "level": "error",
            "code": "E0609",
            "message": "no field `nrows` on type `&RealMatrix`",
        },
    ]
    diagnostics.enrich_diagnostic_symbol_lookup(diags, root, ckg=graph)
    assert "Auto-Lookup Type Context" in diags[0]["auto_lookup"]
    assert "get_row_dimension" in diags[0]["auto_lookup"]
    assert "rows_count" in diags[0]["auto_lookup"]

    diags_field = [{
        "level": "error",
        "code": "E0063",
        "message": "missing field `cols_count` in initializer of `RealMatrix`",
    }]
    diagnostics.enrich_diagnostic_symbol_lookup(diags_field, root, ckg=graph)
    assert "Auto-Lookup Type Context" in diags_field[0]["auto_lookup"]
    assert "rows_count" in diags_field[0]["auto_lookup"]

    (root / "src" / "extra.rs").write_text(
        "pub trait Printable { fn show(&self); }\n"
        "impl Printable for crate::RealMatrix { fn show(&self) {} }\n"
        "pub use crate::RealMatrix as PublicMat;\n",
        encoding="utf-8",
    )
    graph.invalidate_cache()
    diags_sym = [
        {"level": "error", "code": "E0412", "message": "cannot find type `RealMatrix` in this scope"},
        {"level": "error", "code": "E0277", "message": "the trait bound `Foo: Printable` is not satisfied"},
    ]
    diagnostics.enrich_diagnostic_symbol_lookup(diags_sym, root, ckg=graph)
    assert "Auto-Lookup: 'RealMatrix'" in diags_sym[0]["auto_lookup"]
    assert "re-exported" in diags_sym[0]["auto_lookup"]
    assert "Printable" in diags_sym[1]["auto_lookup"]
