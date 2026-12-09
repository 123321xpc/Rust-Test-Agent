"""Lightweight, toolchain-free Rust Code Knowledge Graph (CKG) facade backed by tree-sitter-rust."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_config_mod = _loader.load_locate_module("config.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")
_index_mod = _loader.load_locate_module("ckg/workspace_index.py")
_nb_mod = _loader.load_locate_module("ckg/neighborhood_queries.py")
_bm25_mod = _loader.load_locate_module("ckg/bm25_retriever.py")
_test_sel_mod = _loader.load_locate_module("ckg/cargo_test_selector.py")
_scope_mod = _loader.load_locate_module("ckg/scope_analyzer.py")
_chains_mod = _loader.load_locate_module("ckg/fault_chains.py")
_type_res_mod = _loader.load_locate_module("ckg/type_resolver.py")
_sem_diag_mod = _loader.load_locate_module("ckg/semantic_diagnostics.py")

PARSER_BACKEND = _parser_mod.PARSER_BACKEND
summarize_ckg_note = _nb_mod.summarize_ckg_note
_SKIP_CALL_NAMES = _parser_mod._SKIP_CALL_NAMES
_STD_SKIP_TYPES = _parser_mod._STD_SKIP_TYPES
has_non_ref_param_lifetime = _scope_mod.has_non_ref_param_lifetime

_norm_snippet = _parser_mod._norm_snippet
_derive_module_path = _parser_mod._derive_module_path
_CODE_TERM_STOPWORDS = _parser_mod._CODE_TERM_STOPWORDS
_split_code_terms = _parser_mod._split_code_terms
_clean_rust_type_name = _parser_mod._clean_rust_type_name
_RUNNABLE_TEST_ATTR_RE = _parser_mod._RUNNABLE_TEST_ATTR_RE
_GENERIC_SLICE_STOPWORDS = _parser_mod._GENERIC_SLICE_STOPWORDS
_is_test_rel_path = _parser_mod._is_test_rel_path
ParsedRustFile = _parser_mod.ParsedRustFile
parse_rust_file = _parser_mod.parse_rust_file
_CKG_SKIP_DIRS = set(_config_mod.DEFAULT_CONFIG.scan.ckg_skip_dirs)


class RustCodeGraph:
    """Incremental repository-level Rust Code Knowledge Graph (CKG) facade."""

    parser_backend: str = PARSER_BACKEND

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._file_cache: dict[Path, tuple[int, int, ParsedRustFile]] = {}
        self._pkg_roots: list[tuple[Path, str]] | None = None
        self._rs_files_cache: dict[tuple[bool, int | None], list[Path]] = {}
        self._parsed_snapshot_cache: dict[bool, list[ParsedRustFile]] = {}
        self.semantic_enabled: bool = True
        self._semantic_index: Any = None
        self._compiler_edges: dict[tuple[str, str, int, str], dict[str, Any]] = {}

    def _refresh_package_roots(self):
        return _index_mod.refresh_package_roots(self)

    def package_roots(self) -> list[tuple[Path, str]]:
        """Return discovered workspace package roots as (manifest_dir, crate_ident)."""
        return _index_mod.package_roots(self)

    def crate_for_path(self, rel_path: str) -> str:
        return _index_mod.crate_for_path(self, rel_path)

    def manifest_for_path(self, rel_path: str) -> str:
        return _index_mod.manifest_for_path(self, rel_path)

    def _manifest_dir_for_path(self, rel_path: str) -> Path:
        return _index_mod.manifest_dir_for_path(self, rel_path)

    def _collect_rs_files(
        self,
        exclude_tests: bool = True,
        max_file_bytes: int = _config_mod.DEFAULT_CONFIG.scan.max_scan_file_bytes,
    ) -> list[Path]:
        return _index_mod.collect_rs_files(self, exclude_tests=exclude_tests, max_file_bytes=max_file_bytes)

    def get_parsed_file(self, fpath: Path) -> ParsedRustFile | None:
        return _index_mod.get_parsed_file(self, fpath)

    def _all_parsed(self, exclude_tests: bool = True) -> list[ParsedRustFile]:
        return _index_mod.all_parsed(self, exclude_tests=exclude_tests)

    def iter_parsed_files(self, exclude_tests: bool = True) -> list[ParsedRustFile]:
        """Public accessor for parsed repository Rust files."""
        return self._all_parsed(exclude_tests=exclude_tests)

    def _path_stamp(self, rel_path: str) -> tuple[int, int] | None:
        if not rel_path:
            return None
        try:
            st = (self.root / rel_path).resolve().stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def invalidate_cache(self) -> None:
        """Invalidate cached repository file listings after workspace mutations."""
        self._rs_files_cache.clear()
        self._parsed_snapshot_cache.clear()
        self._semantic_index = None
        if self._compiler_edges:
            stale_keys = []
            for k, edge in self._compiler_edges.items():
                cs = edge.get("_caller_stamp")
                ts = edge.get("_target_stamp")
                if (cs and self._path_stamp(str(edge.get("caller_path") or "")) != cs) or (
                    ts and self._path_stamp(str(edge.get("target_path") or "")) != ts
                ):
                    stale_keys.append(k)
            for k in stale_keys:
                self._compiler_edges.pop(k, None)

    def semantic_index(self) -> Any:
        """Return (or lazily build) the workspace SemanticContractIndex."""
        if self._semantic_index is None:
            self._semantic_index = _type_res_mod.SemanticContractIndex(
                self._all_parsed(exclude_tests=True),
                compiler_edges=list(self._compiler_edges.values()) if self.semantic_enabled else [],
            )
        return self._semantic_index

    def compiler_verified_edges(self) -> list[dict[str, Any]]:
        """Return compiler-verified edges currently anchored to valid workspace files."""
        if not self.semantic_enabled:
            return []
        return list(self._compiler_edges.values())

    def query_type_capabilities(self, type_name: str) -> dict[str, Any]:
        """Query derived/implemented standard traits (`Copy`, `Clone`, `Default`, `Deref`) for a type."""
        return self.semantic_index().query_type_capabilities(type_name)

    def ingest_compiler_diagnostics(
        self,
        diagnostics: list[dict[str, Any]],
        *,
        root: Path | None = None,
        manifest_dir: Path | None = None,
    ) -> int:
        """Extract compiler-verified edges from rustc diagnostics and merge into CKG state."""
        if not self.semantic_enabled or not diagnostics:
            return 0
        extracted = _sem_diag_mod.extract_compiler_verified_edges(
            diagnostics, Path(root) if root is not None else self.root, manifest_dir=manifest_dir
        )
        added = 0
        for edge in extracted:
            key = (
                str(edge.get("kind") or ""),
                str(edge.get("caller_path") or ""),
                int(edge.get("call_line") or 0),
                str(edge.get("callee") or edge.get("callee_owner") or ""),
            )
            entry = dict(edge)
            entry["_caller_stamp"] = self._path_stamp(str(edge.get("caller_path") or ""))
            if edge.get("target_path"):
                entry["_target_stamp"] = self._path_stamp(str(edge.get("target_path") or ""))
            self._compiler_edges[key] = entry
            added += 1
        if added:
            self._semantic_index = None
        return added

    @staticmethod
    def generic_stopwords() -> frozenset[str]:
        """Return generic Rust trait/std method names filtered from slice/frontier expansion."""
        return _GENERIC_SLICE_STOPWORDS

    def _public_paths_for_item(self, item: dict[str, Any], all_files: list[ParsedRustFile]) -> list[str]:
        return _index_mod.public_paths_for_item(self, item, all_files)

    def is_facade_file(self, target: ParsedRustFile | str | Path) -> bool:
        """Return True when target file is structurally a re-export facade (lib.rs/mod.rs or thin pub-use hub)."""
        pf = self.get_parsed_file(self.root / str(target) if isinstance(target, (str, Path)) else target.rel_path) if isinstance(target, (str, Path)) else target
        if pf is None and isinstance(target, (str, Path)):
            return Path(str(target)).name in ("lib.rs", "mod.rs")
        return _index_mod.is_facade_file(pf)

    def detect_isomorphic_siblings(
        self,
        seed_files: set[str] | list[str] | tuple[str, ...],
        *,
        chain_symbols: set[str] | list[str] | tuple[str, ...] = (),
        issue_text: str = "",
        min_similarity: float = 0.35,
        max_group: int = 15,
        min_group: int = 2,
    ) -> list[str]:
        """Find structurally isomorphic same-crate siblings by `(T_custom, F_pub, M_parent)` graph similarity."""
        return _scope_mod.detect_isomorphic_siblings(
            self,
            seed_files,
            chain_symbols=chain_symbols,
            issue_text=issue_text,
            min_similarity=min_similarity,
            max_group=max_group,
            min_group=min_group,
        )

    def build_file_structure_tree(
        self,
        pf: ParsedRustFile,
        *,
        exclude_tests: bool = True,
        max_entries: int = 45,
    ) -> dict[str, Any]:
        """Group a file's items into types, impl blocks with methods, and free functions."""
        return _nb_mod.build_file_structure_tree(pf, exclude_tests=exclude_tests, max_entries=max_entries)

    def _build_file_structure_tree(
        self,
        pf: ParsedRustFile,
        *,
        exclude_tests: bool = True,
        max_entries: int = 45,
    ) -> dict[str, Any]:
        return self.build_file_structure_tree(pf, exclude_tests=exclude_tests, max_entries=max_entries)

    def build_module_call_subgraph(
        self,
        seed_files: list[str] | set[str],
        *,
        max_neighbors: int = 8,
        exclude_tests: bool = True,
    ) -> dict[str, Any]:
        """Build 1-hop Rust module dependency subgraph (mod decls + use imports) around seed_files."""
        return _nb_mod.build_module_call_subgraph(self, seed_files, max_neighbors=max_neighbors, exclude_tests=exclude_tests)

    def query_neighborhood(
        self,
        target: str,
        kind: str = "",
        hops: int = 1,
        exclude_tests: bool = True,
        max_neighbors: int = 8,
        include_structure_tree: bool = True,
    ) -> dict[str, Any]:
        """Inspect a symbol (foo, Type::method) or file (src/lib.rs, src/lib.rs:42, src/lib.rs:symbol)."""
        return _nb_mod.query_neighborhood(
            self,
            target,
            kind=kind,
            hops=hops,
            exclude_tests=exclude_tests,
            max_neighbors=max_neighbors,
            include_structure_tree=include_structure_tree,
        )

    def _resolve_method_owner(self, item: dict[str, Any], pf: ParsedRustFile) -> tuple[str, str]:
        """Resolve (owner_type, trait_name) for a method item using enclosing impl/trait blocks."""
        return _nb_mod.resolve_method_owner(item, pf)

    def extract_type_context(
        self,
        seed_types: list[str] | set[str] = (),
        *,
        seed_symbols: list[str] | set[str] = (),
        query_terms: list[str] | set[str] = (),
        exclude_tests: bool = True,
        max_types: int = 6,
        max_methods_per_type: int = 10,
        max_chars: int = 2000,
        allow_1hop_neighbors: bool = True,
    ) -> dict[str, Any]:
        """Extract CatCoder 1-hop Type Context (fields, variants, traits, and method signatures)."""
        return _nb_mod.extract_type_context(
            self,
            seed_types,
            seed_symbols=seed_symbols,
            query_terms=query_terms,
            exclude_tests=exclude_tests,
            max_types=max_types,
            max_methods_per_type=max_methods_per_type,
            max_chars=max_chars,
            allow_1hop_neighbors=allow_1hop_neighbors,
        )

    def retrieve_relevant_items(
        self,
        query: str,
        *,
        top_k: int = 8,
        exclude_tests: bool = True,
        max_chars_per_item: int = 900,
        preferred_crates: set[str] | frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        """CatCoder-style structure-preserving BM25 + structural-type RRF retrieval over repo items."""
        return _bm25_mod.retrieve_relevant_items(
            self,
            query,
            top_k=top_k,
            exclude_tests=exclude_tests,
            max_chars_per_item=max_chars_per_item,
            preferred_crates=preferred_crates,
        )

    def _resolve_test_target_info(self, rel_path: str) -> tuple[str, str] | None:
        return _test_sel_mod.resolve_test_target_info(self, rel_path)

    def _collect_test_index(self) -> dict[str, Any]:
        return _test_sel_mod.collect_test_index(self)

    def tests_per_symbol(self) -> dict[str, set[str]]:
        return self._collect_test_index()["sym_to_tests"]

    def select_tests_for_slice(
        self,
        slice_symbols: set[str] | list[str] = (),
        slice_files: set[str] | list[str] = (),
        *,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        """Derive reduced test suite T_R from inter-procedural program slice P_S."""
        return _test_sel_mod.select_tests_for_slice(
            self,
            slice_symbols,
            slice_files,
            max_hops=max_hops,
        )

    def detect_scope_patterns(
        self,
        rel_files: list[str],
        issue_text: str = "",
        *,
        mentions_lifetime: bool = False,
        lifetime_cleanup_wording: bool = False,
    ) -> dict[str, Any]:
        """Detect horizontal cross-binary or crate-wide lifetime refactoring scope."""
        return _scope_mod.detect_scope_patterns(
            self,
            rel_files,
            issue_text,
            mentions_lifetime=mentions_lifetime,
            lifetime_cleanup_wording=lifetime_cleanup_wording,
        )

    def summarize_horizontal_scope(
        self,
        rel_files: list[str],
        *,
        mode: str = "lifetime",
        sibling_bins: tuple[str, ...] | list[str] = (),
        max_chars: int = 1600,
    ) -> str:
        """Render a centrality-ranked horizontal sibling/shared-API inventory for Suggester and Verifier."""
        return _scope_mod.summarize_horizontal_scope(
            self,
            rel_files,
            mode=mode,
            sibling_bins=sibling_bins,
            max_chars=max_chars,
        )

    def build_fault_chains(
        self,
        seed_symbols: list[str],
        seed_files: list[str] | None = None,
        max_chains: int = 3,
        max_depth: int = 3,
        *,
        reduced_tests: list[str] | None = None,
        issue_symbols: list[str] | None = None,
        bm25_seeds: list[str] | None = None,
        excluded_nodes: set[str] | frozenset[str] | None = None,
        issue_text: str = "",
    ) -> list[dict[str, Any]]:
        """Build 1..max_chains fault chains ranked by slice-weighted Ochiai (SL_R)."""
        return _chains_mod.build_fault_chains(
            self,
            seed_symbols,
            seed_files,
            max_chains=max_chains,
            max_depth=max_depth,
            reduced_tests=reduced_tests,
            issue_symbols=issue_symbols,
            bm25_seeds=bm25_seeds,
            excluded_nodes=excluded_nodes,
            issue_text=issue_text,
        )

    def align_fault_chains(
        self,
        chains_dict: list[dict[str, Any]],
        *,
        context_paths: set[str] | frozenset[str] = frozenset(),
        exclude_tests: bool = True,
    ) -> list[dict[str, Any]]:
        """Align candidate ChainNodes with CKG definitions, spans, and visibility."""
        return _chains_mod.align_fault_chains(
            self,
            chains_dict,
            context_paths=context_paths,
            exclude_tests=exclude_tests,
        )

    def expand_frontier_neighbors(
        self,
        target: str = "",
        *,
        path: str = "",
        parsed_payload: dict[str, Any] | None = None,
        exclude_tests: bool = True,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Return normalized 1-hop code-graph neighbor nodes for search-frontier expansion."""
        return _chains_mod.expand_frontier_neighbors(
            self,
            target,
            path=path,
            parsed_payload=parsed_payload,
            exclude_tests=exclude_tests,
            limit=limit,
        )


def make_rust_ckg_tool(root: Path, graph: RustCodeGraph | None = None):
    ckg = graph or RustCodeGraph(root)

    @tool
    def inspect_rust_neighborhood(
        target: str,
        kind: str = "",
        hops: int = 1,
        exclude_tests: bool = True,
    ) -> str:
        """Inspect Rust symbol, `Type::method`, or `file[:line|symbol]` via CKG (definitions, structure_tree, module imports, callers/callees, trait_impls, enum_match/struct_literal consumers, types)."""
        try:
            res = ckg.query_neighborhood(target=target, kind=kind, hops=hops, exclude_tests=exclude_tests)
            return json.dumps(res, ensure_ascii=False, separators=(",", ":"))
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    return inspect_rust_neighborhood, ckg
