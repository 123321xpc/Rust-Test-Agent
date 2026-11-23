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


def test_run_existing_test_smoke_uses_reduced_tests_and_narrows_baseline(tmp_path, monkeypatch):
    tools_mod = _load("tools")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "smoke_slice"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "pub fn buggy_fn() -> i32 { 1 }\npub fn unrelated_fn() -> i32 { 2 }\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "target_a.rs").write_text(
        "#[test]\nfn case_buggy() { assert_eq!(smoke_slice::buggy_fn(), 1); }\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "target_b.rs").write_text(
        "#[test]\nfn case_unrelated() { assert_eq!(smoke_slice::unrelated_fn(), 2); }\n",
        encoding="utf-8",
    )

    tools_list, state = tools_mod.make_tools(tmp_path, post_strip_check=False)
    tools = {t.name: t for t in tools_list}
    monkeypatch.setattr(tools_mod.shutil, "which", lambda _n: "/usr/bin/cargo")
    try:
        tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn buggy_fn() -> i32 { 1 }",
            "new_text": "pub fn buggy_fn() -> i32 { 99 }",
        })
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            src = (state.root / "src" / "lib.rs").read_text(encoding="utf-8")
            if "99" in src:
                return SimpleNamespace(
                    returncode=101,
                    stdout="test suite::buggy_case ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed\n",
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed\n", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        results = state.run_existing_test_smoke([Path("src/lib.rs")], timeout=10)
        assert {r["target"] for r in results} == {"test:target_a"}
        assert len(seen_cmds) == 2
        assert "--test" in seen_cmds[0] and "target_a" in seen_cmds[0]
        assert seen_cmds[1][-1] == "suite::buggy_case"
    finally:
        state.close()


def test_verifier_probe_supports_lib_and_test_filter_together(tmp_path, monkeypatch):
    tools_mod = _load("tools")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "probe_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text("pub fn ok() -> i32 { 1 }\n", encoding="utf-8")

    tools_list, state = tools_mod.make_tools(tmp_path, post_strip_check=False)
    tools = {t.name: t for t in tools_list}
    monkeypatch.setattr(tools_mod.shutil, "which", lambda _n: "/usr/bin/cargo")
    captured = []

    def fake_run(cmd, **kwargs):
        captured.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed; 0 ignored;", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    try:
        res1 = json.loads(tools["verifier_probe"].invoke({
            "probe_type": "existing_test",
            "manifest_path": "Cargo.toml",
            "lib": True,
            "test_filter": "offset::fixed",
        }))
        res2 = json.loads(tools["verifier_probe"].invoke({
            "probe_type": "existing_test",
            "manifest_path": "Cargo.toml",
            "test_target": "offset_cases",
            "test_filter": "edge_case",
        }))
        assert res1["status"] == "passed"
        assert res2["status"] == "passed"
        assert "--lib" in captured[0] and captured[0][-1] == "offset::fixed"
        assert "--test=offset_cases" in captured[1] and captured[1][-1] == "edge_case"
    finally:
        state.close()


def test_extract_project_frames_and_dynamic_observations_from_fail_test(tmp_path):
    tools_mod = _load("tools")
    slicer = _load("rust_slicer")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "obs_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "offset.rs").write_text("pub fn parse_tz() -> i32 { 0 }\n", encoding="utf-8")
    (tmp_path / "src" / "lib.rs").write_text("pub mod offset;\n", encoding="utf-8")
    tools_list, state = tools_mod.make_tools(tmp_path, post_strip_check=False)
    tools = {t.name: t for t in tools_list}
    try:
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_obs.rs",
            "content": "#[test]\nfn __test_regression_tz() {\n    let v = obs_demo::offset::parse_tz();\n    assert_eq!(v, 1);\n}\n",
        })
        bt = (
            "stack backtrace:\n"
            "   0: std::panicking::begin_panic_handler\n"
            "             at /rustc/abc/library/std/src/panicking.rs:10\n"
            "   1: obs_demo::offset::parse_tz::h1234abcd\n"
            "             at ./src/offset.rs:42:5\n"
            "   2: __test_regression_tz\n"
            "             at ./tests/test_regression_obs.rs:3:5\n"
        )
        state.fail_test(
            state.start_test(),
            manifest_path="Cargo.toml",
            test_target="test_regression_obs",
            executed=1,
            failures=["__test_regression_tz"],
            returncode=101,
            project_backtrace=bt,
        )
        obs = slicer.extract_dynamic_observations(state)
        assert any(f["path"] == "src/offset.rs" and f["line"] == 42 and f["symbol"] == "parse_tz" for f in obs["frames"])
        assert "src/offset.rs" in obs["files"]
        assert "parse_tz" in obs["symbols"]
        assert all("/rustc/" not in f["path"] for f in obs["frames"])
        assert all(not f["symbol"].startswith("__test_regression_") for f in obs["frames"])
    finally:
        state.close()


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


def test_slice_rust_item_folds_long_arms_preserving_lines_and_wildcard():
    slicer = _load("rust_slicer")
    lines = ["pub fn big_dispatch(kind: Kind, target_val: i32) -> Result<i32, &'static str> {", "    match kind {"]
    for arm_idx in range(1, 7):
        lines.append(f"        Kind::Arm{arm_idx}(x) => {{")
        for step in range(18):
            lines.append(f"            let tmp_{arm_idx}_{step} = x + {step};")
        lines.append(f"            Ok(tmp_{arm_idx}_0)")
        lines.append("        }")
    lines.extend([
        "        Kind::TargetArm(raw) => {",
        "            let checked = target_val + raw;",
        "            if checked < 0 {",
        "                return Err(\"neg\");",
        "            }",
        "            Ok(checked)",
        "        }",
        "        _ => {",
        "            Err(\"unexpected wildcard\")",
        "        }",
        "    }",
        "}",
    ])
    target_line = next(i + 1 for i, l in enumerate(lines) if "let checked = target_val" in l)
    res = slicer.slice_rust_item(
        lines,
        1,
        len(lines),
        focus_lines=[target_line],
        focus_symbols=["target_val"],
        max_display_lines=70,
    )
    assert res["sliced"] is True
    assert "/* ... [slice omitted lines " in res["text"]
    assert f"{target_line}:             let checked = target_val + raw;" in res["text"]
    assert "        _ => {" in res["text"]
    assert "1: pub fn big_dispatch" in res["text"]
    assert res["kept_lines"] <= 72


def test_edit_file_rejects_slice_placeholder_and_context_preserves_contracts(tmp_path):
    tools_mod = _load("tools")
    ma = _load("multi_agent")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "guard_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    src_file = tmp_path / "src" / "lib.rs"
    src_file.write_text("pub fn demo() -> i32 {\n    let a = 1;\n    a\n}\n", encoding="utf-8")

    tools_list, state = tools_mod.make_tools(tmp_path, post_strip_check=False)
    tools = {t.name: t for t in tools_list}
    try:
        err = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "    let a = 1;",
            "new_text": "    /* ... [slice omitted lines 10-30] ... */\n    let a = 2;",
        })
        assert "placeholder" in err.lower()
        assert "let a = 1;" in (state.root / "src" / "lib.rs").read_text(encoding="utf-8")

        bb = {
            "issue_contract": {"requested_symbols": ["demo"], "expected_result_excerpt": "return 2"},
            "localization": {
                "summary": "demo off-by-one",
                "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "demo", "line": 1, "end_line": 4}]}],
            },
            "sibling_contracts_text": "Sibling Trait Impl Contract: MUST keep Err message intact",
            "reduced_tests": {
                "direct_count": 2,
                "impact_count": 1,
                "recommended_targets": [{"manifest_path": "Cargo.toml", "lib": True, "test_filter": "demo::", "matched_count": 2, "total_in_target": 10, "tier": "direct"}],
            },
            "shared_read_excerpts": {"src/other.rs:1-3": "1: pub fn helper() {}"},
        }
        shared = ma._build_shared_context(state.root, bb, bb["localization"]["candidate_chains"], max_chars=3000)
        assert "guard_demo" in (state.root / "Cargo.toml").read_text(encoding="utf-8")
        assert "pub fn demo()" in shared
        assert "Cached Read (src/other.rs:1-3)" in shared

        card = ma.build_handoff_card(bb["issue_contract"], bb)
        assert "reduced_tests=" not in card

        rt_line = ma._format_reduced_tests_block(bb, limit=3)
        assert len(rt_line.splitlines()) <= 2
        assert "T_R" in rt_line and "lib=True" in rt_line and "demo::" in rt_line

        det_qa = {
            "selected": [], "hygiene": {}, "reproduction": "paired_red_green",
            "passed_on_original": False, "post_strip_status": "ok",
        }
        vprompt = ma._build_verifier_prompt("Fix demo", bb["issue_contract"], det_qa, state, bb)
        assert "Recommended Reduced Tests (T_R" in vprompt
        assert "Sibling Trait Impl Contract" in vprompt
    finally:
        state.close()


def test_build_sliced_context_expands_narrow_node_via_ckg_and_folds_shared_reads(tmp_path):
    ckg_mod = _load("rust_ckg")
    slicer = _load("rust_slicer")
    ma = _load("multi_agent")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "span_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()

    eval_lines = ["pub fn big_eval(tag: Tag, target_val: i32) -> Result<i32, &'static str> {", "    match tag {"]
    for i in range(1, 6):
        eval_lines.append(f"        Tag::Case{i}(v) => {{")
        for step in range(16):
            eval_lines.append(f"            let acc_{i}_{step} = v + {step};")
        eval_lines.append(f"            Ok(acc_{i}_0)")
        eval_lines.append("        }")
    eval_lines.extend([
        "        Tag::BugCase(x) => {",
        "            let fixed = target_val + x;",
        "            Ok(fixed)",
        "        }",
        "        _ => {",
        "            Err(\"fallback\")",
        "        }",
        "    }",
        "}",
    ])
    (tmp_path / "src" / "eval.rs").write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    bug_line = next(idx + 1 for idx, ln in enumerate(eval_lines) if "let fixed = target_val" in ln)
    other_lines = [
        "pub fn long_helper(k: Tag, focus_var: i32) -> Result<i32, &'static str> {",
        "    match k {",
    ]
    for i in range(1, 5):
        other_lines.append(f"        Tag::Opt{i}(v) => {{")
        for step in range(15):
            other_lines.append(f"            let tmp_{i}_{step} = v + {step};")
        other_lines.append(f"            Ok(tmp_{i}_0)")
        other_lines.append("        }")
    other_lines.extend(["        _ => Ok(focus_var)", "    }", "}"])
    numbered_other = "\n".join(f"{idx + 1}: {ln}" for idx, ln in enumerate(other_lines))
    numbered_consumer = "\n".join(f"{idx + 1}: {ln}" for idx, ln in enumerate(other_lines))

    graph = ckg_mod.RustCodeGraph(tmp_path)
    chains = [{
        "chain_id": "C1",
        "nodes": [{"path": "src/eval.rs", "symbol": "big_eval", "line": bug_line, "end_line": bug_line + 2}],
    }]
    bb = {
        "issue_contract": {"requested_symbols": ["big_eval"], "symbol_hints": ["target_val", "focus_var"]},
        "localization": {"candidate_chains": chains},
        "ckg_impact_consumers": ["src/consumer.rs"],
        "shared_read_excerpts": {
            f"src/other.rs:1-{len(other_lines)}": numbered_other,
            f"src/consumer.rs:1-{len(other_lines)}": numbered_consumer,
        },
    }

    ctx_text, stats = slicer.build_sliced_snippet_context(
        tmp_path, chains, blackboard=bb, ckg=graph, max_chars=7500
    )
    assert stats["sliced_nodes"] == 1
    assert stats["omitted_lines"] > 0
    assert "--- src/eval.rs:1-" in ctx_text and "[SLICED] ---" in ctx_text
    assert "1: pub fn big_eval" in ctx_text
    assert f"{bug_line}:             let fixed = target_val + x;" in ctx_text
    assert "/* ... [slice omitted lines " in ctx_text

    shared = ma._build_shared_context(tmp_path, bb, chains, max_chars=12500, ckg=graph)
    assert f"--- Cached Read (src/other.rs:1-{len(other_lines)}) [SLICED] ---" in shared
    assert f"--- Cached Read (src/consumer.rs:1-{len(other_lines)}) ---" in shared
    assert "[slice omitted lines" in shared.split("src/other.rs")[1].split("Cached Read")[0]


def test_build_shared_context_combines_slices_with_1hop_type_context(tmp_path):
    ckg_mod = _load("rust_ckg")
    ma = _load("multi_agent")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "dual_view"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "types.rs").write_text(
        "pub struct MatrixBox {\n"
        "    pub rows: usize,\n"
        "    pub cols: usize,\n"
        "}\n"
        "impl MatrixBox {\n"
        "    pub fn get_entry(&self, r: usize, c: usize) -> f64 { 0.0 }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "algo.rs").write_text(
        "use crate::types::MatrixBox;\n"
        "pub fn triu(m: &MatrixBox) -> f64 {\n"
        "    m.get_entry(0, 0)\n"
        "}\n",
        encoding="utf-8",
    )
    graph = ckg_mod.RustCodeGraph(tmp_path)
    chains = [{"chain_id": "C1", "nodes": [{"path": "src/algo.rs", "symbol": "triu", "line": 2, "end_line": 4}]}]
    bb = {"issue_contract": {"requested_symbols": ["triu"]}, "localization": {"candidate_chains": chains}}
    shared = ma._build_shared_context(tmp_path, bb, chains, max_chars=6000, ckg=graph)
    assert "pub fn triu(m: &MatrixBox)" in shared
    assert "1-Hop Type Context" in shared
    assert "MatrixBox" in shared
    assert "pub rows: usize" in shared
    assert "get_entry" in shared
    assert bb["slice_stats"]["type_context_types"] >= 1


def test_p0_p1_slice_priority_doctest_shift_probe_features_and_unit_norm(tmp_path, monkeypatch):
    import subprocess
    slicer = _load("rust_slicer")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")
    ru_mod = _load("repair_units")

    # 1. slice_rust_item preserves struct fields & pub fn signatures across multi-item range
    multi_lines = ["pub struct Shared {"] + [f"    pub field_{i}: usize," for i in range(40)] + [
        "}",
        "impl Shared {",
        "    pub fn new() -> Self { todo!() }",
        "}",
        "pub struct Tail { pub pos: usize }",
    ]
    sl = slicer.slice_rust_item(multi_lines, 1, len(multi_lines), max_display_lines=45)
    assert "pub struct Tail" in sl["text"]
    assert "pub fn new()" in sl["text"]

    # 2. build_sliced_snippet_context prioritizes root_candidate even when entry comes first
    (tmp_path / "src").mkdir()
    (tmp_path / "Cargo.toml").write_text('[workspace]\nmembers = ["crate_a", "crate_b"]\n', encoding="utf-8")
    for cname in ("crate_a", "crate_b"):
        cdir = tmp_path / cname
        (cdir / "src").mkdir(parents=True)
        (cdir / "tests").mkdir()
        (cdir / "Cargo.toml").write_text(f'[package]\nname = "{cname}"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "crate_a" / "src" / "lib.rs").write_text(
        "pub fn entry_big() {\n" + "\n".join(f"    let v{i} = {i};" for i in range(40)) + "\n}\n"
        "pub fn root_small() -> i32 { 1 }\n",
        encoding="utf-8",
    )
    (tmp_path / "crate_a" / "tests" / "a_test.rs").write_text(
        "#[test] fn test_a() { let _ = crate_a::root_small(); }\n", encoding="utf-8",
    )
    (tmp_path / "crate_b" / "tests" / "b_test.rs").write_text(
        "#[test] fn test_b() { let _ = crate_a::root_small(); }\n", encoding="utf-8",
    )
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "AssetServer.rs").write_text("pub struct AssetServer;\nfn main() {}\n", encoding="utf-8")

    chains = [{
        "chain_id": "C1",
        "nodes": [
            {"path": "crate_a/src/lib.rs", "symbol": "entry_big", "role": "entry_or_symptom", "line": 1, "end_line": 42},
            {"path": "crate_a/src/lib.rs", "symbol": "root_small", "role": "root_candidate", "line": 43, "end_line": 43},
        ],
    }]
    ctx_txt, _ = slicer.build_sliced_snippet_context(tmp_path, chains, max_chars=260)
    assert "root_small" in ctx_txt

    # 3. CKG excludes examples/ and prioritizes seed manifest in select_tests_for_slice
    graph = ckg_mod.RustCodeGraph(tmp_path)
    hits = graph.retrieve_relevant_items("AssetServer", top_k=5, exclude_tests=True)
    assert all("examples/" not in h["path"] for h in hits)
    tr = graph.select_tests_for_slice(["root_small"], ["crate_a/src/lib.rs"], max_hops=1)
    assert tr["recommended_targets"][0]["manifest_path"] == "crate_a/Cargo.toml"

    # 4. _detect_doctest_line_shift does NOT false-positive on appended lines below doctests
    old_doc = "/// ```\n/// assert_eq!(1, 1);\n/// ```\npub fn f() -> i32 { 0 }\n"
    new_doc_bottom = "/// ```\n/// assert_eq!(1, 1);\n/// ```\npub fn f() -> i32 { 1 }\n\npub fn helper() {}\n"
    assert tools_mod._detect_doctest_line_shift(old_doc, new_doc_bottom, "crate_a/src/lib.rs") == ""
    new_doc_above = "pub fn pre() {}\n" + old_doc
    shift_warn = tools_mod._detect_doctest_line_shift(old_doc, new_doc_above, "crate_a/src/lib.rs")
    assert "Doctest Line-Shift Notice" in shift_warn and "line 1 -> 2" in shift_warn

    # 5. normalize_units cleans feature string + alias keys + extra unknown keys
    units = ru_mod.normalize_units({
        "ordered_edits": [{"file": "crate_a/src/lib.rs", "description": "fix"}],
        "repair_units": [{
            "unit_id": "u1",
            "description": "test unit",
            "edit_indices": [0],
            "verification": [{
                "tool": "cargo_test",
                "arguments": {"manifest_path": "crate_a/Cargo.toml", "features": "sync,full", "test": "a_test", "offline": True},
            }],
        }],
    }, [])
    v_args = units[0]["verification"][0]["arguments"]
    assert v_args == {"manifest_path": "crate_a/Cargo.toml", "features": ["sync", "full"], "test_target": "a_test"}

    # 6. verifier_probe supports features and preserves locked clean_red regression across secondary writes
    tlist, state = tools_mod.make_tools(tmp_path / "crate_a", post_strip_check=False)
    tools = {t.name: t for t in tlist}
    try:
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_locked.rs",
            "content": "#[test] fn locked_case() { assert_eq!(1, 2); }\n",
        })
        state.fail_test(
            state.start_test(), manifest_path="Cargo.toml", test_target="test_regression_locked",
            executed=1, failures=["locked_case"], returncode=101,
        )
        state.lock_regressions()
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_secondary.rs",
            "content": "#[test] fn extra_case() { assert_eq!(1, 1); }\n",
        })
        assert (Path("Cargo.toml"), "test_regression_locked") in state._reproduced_regressions
        assert (state.root / "tests" / "test_regression_locked.rs").is_file()

        state._passed_regression_configs[(Path("Cargo.toml"), "test_regression_locked")] = {
            "package": "", "features": ["sync"], "all_features": False, "no_default_features": False, "target": "",
        }
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _n: "/usr/bin/cargo")
        seen_cmds = []
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (seen_cmds.append(list(cmd)) or SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed;", stderr="")))
        tools["verifier_probe"].invoke({"probe_type": "existing_test", "lib": True})
        assert "--features=sync" in seen_cmds[0]
        tools["verifier_probe"].invoke({"probe_type": "existing_test", "lib": True, "features": "full"})
        assert "--features=full" in seen_cmds[1]
    finally:
        state.close()
