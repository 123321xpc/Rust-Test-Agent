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


def test_impact_surface_includes_trait_impl_paths_in_consumer_paths(tmp_path):
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "loader.rs").write_text("pub trait AssetLoader { fn load(&self); }\n", encoding="utf-8")
    (src / "image.rs").write_text(
        "use crate::loader::AssetLoader;\n"
        "pub struct ImgLoader;\n"
        "impl AssetLoader for ImgLoader { fn load(&self) {} }\n",
        encoding="utf-8",
    )
    impact = _load("impact_trait")
    surface = impact.build_impact_surface(_ckg(tmp_path), ["src/loader.rs"])
    assert "src/image.rs" in surface["consumer_paths"]
