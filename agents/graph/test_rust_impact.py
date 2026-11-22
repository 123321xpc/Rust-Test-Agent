"""Behavioral tests for the CKG-derived impact surface."""

import importlib.util
from pathlib import Path


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("rust_impact.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ckg(tmp_path):
    ckg_spec = importlib.util.spec_from_file_location(
        "impact_ckg", Path(__file__).with_name("rust_ckg.py")
    )
    module = importlib.util.module_from_spec(ckg_spec)
    ckg_spec.loader.exec_module(module)
    return module.RustCodeGraph(tmp_path)


def test_impact_surface_reports_cross_file_consumers(tmp_path):
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(
        "pub fn produce() -> u32 {\n    1\n}\n",
        encoding="utf-8",
    )
    (src / "consumer.rs").write_text(
        "pub fn consume() -> u32 {\n    crate::produce()\n}\n",
        encoding="utf-8",
    )
    impact = _load("impact_module")
    surface = impact.build_impact_surface(_ckg(tmp_path), ["src/lib.rs"])
    assert surface["files"], "the changed file must be reported"
    assert surface["cross_file"], "a consumer in another file must be detected"
    consumer_paths = {c["path"] for c in surface["consumers"]}
    assert "src/consumer.rs" in consumer_paths
    text = impact.format_impact_surface(surface)
    assert "src/lib.rs" in text
    assert "produce" in text
    assert "Cross-file impact detected" in text


def test_changed_lines_restrict_symbols_to_edited_ones(tmp_path):
    """Only the symbols enclosing the edited lines are reported, not the file's first items."""
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(
        "pub fn unrelated() -> u32 {\n    1\n}\n\npub fn edited() -> u32 {\n    2\n}\n",
        encoding="utf-8",
    )
    impact = _load("impact_module")
    surface = impact.build_impact_surface(
        _ckg(tmp_path), ["src/lib.rs"], changed_lines={"src/lib.rs": [5]}
    )
    names = {sym["name"] for sym in surface["files"][0]["symbols"]}
    assert "edited" in names
    assert "unrelated" not in names


def test_impact_surface_detects_cross_file_enum_match_with_wildcard_hazard(tmp_path):
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "token.rs").write_text("pub enum Tok { Int, Str }\n", encoding="utf-8")
    (src / "eval.rs").write_text(
        "use crate::token::Tok;\n"
        "pub fn eval(t: Tok) -> i32 {\n"
        "    match t {\n"
        "        Tok::Int => 1,\n"
        "        _ => 0,\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    impact = _load("impact_enum")
    surface = impact.build_impact_surface(_ckg(tmp_path), ["src/token.rs"])
    assert "src/eval.rs" in surface["consumer_paths"]
    enum_item = next(c for c in surface["consumers"] if c.get("kind") == "enum_match")
    assert enum_item["producer_symbol"] == "Tok"
    assert enum_item["wildcard_match"] is True
    assert "WILDCARD '_'" in impact.format_impact_surface(surface)
