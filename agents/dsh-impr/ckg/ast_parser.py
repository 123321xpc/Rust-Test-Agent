"""Tree-sitter-rust CST/AST structural parser and identifier extraction helpers."""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Any

import tree_sitter
import tree_sitter_rust as _ts_rust

_loader = sys.modules["_dsh_impr_loader"]
_lexer = _loader.load_locate_module("rust_lexer.py")
_config_mod = _loader.load_locate_module("config.py")

_SKIP_CALL_NAMES = _lexer._SKIP_CALL_NAMES
_STD_SKIP_TYPES = _lexer._STD_SKIP_TYPES
_CFG = _config_mod.DEFAULT_CONFIG

PARSER_BACKEND = "tree_sitter"

_RUST_LANGUAGE = tree_sitter.Language(_ts_rust.language())
_PARSER_LOCAL = threading.local()

_RUNNABLE_TEST_ATTR_RE = re.compile(
    r"^(?:(?:[\w:]+::)?test(?:\s*\(.*\))?|cfg_attr\s*\([^)]*,\s*(?:[\w:]+::)?test(?:\s*\(.*\))?\s*\))$"
)
_CFG_TEST_ATTR_RE = re.compile(r"^cfg\s*\(\s*test\s*\)$")
_SKIP_PATTERN_IDENTS = frozenset({"_", "mut", "ref", "if", "Some", "None", "Ok", "Err", "true", "false"})
_SKIP_PATTERN_TYPES = frozenset({"Self", "crate", "super", "std", "core", "alloc", "Option", "Result"})
_CODE_TERM_STOPWORDS = frozenset({
    "pub", "fn", "let", "mut", "ref", "self", "struct", "enum", "trait", "impl", "type",
    "const", "static", "mod", "use", "crate", "super", "where", "for", "in", "if", "else",
    "match", "loop", "while", "return", "break", "continue", "async", "await", "move",
    "unsafe", "extern", "dyn", "as", "true", "false", "some", "none", "ok", "err",
    "option", "result", "vec", "string", "str", "box", "arc", "rc", "bool", "usize",
    "isize", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f32", "f64",
    "the", "and", "with", "when", "from", "into", "this", "that", "not", "are", "should",
    "must", "does", "doesn", "have", "has", "error", "fix", "bug", "issue",
})
_GENERIC_SLICE_STOPWORDS = frozenset({
    "new", "default", "from", "into", "clone", "fmt", "eq", "ne", "partial_cmp",
    "cmp", "hash", "drop", "len", "is_empty", "as_ref", "deref", "deref_mut",
    "index", "next", "iter", "into_iter", "try_from", "try_into", "ok", "err",
    "unwrap", "expect", "map", "and_then", "to_string",
})

_CAMEL_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_PARTS_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_GENERICS_RE = re.compile(r"<[^<>]*>")
_TYPE_PREFIX_RE = re.compile(r"^\s*(?:&(?:\s*'[A-Za-z_]\w*)?(?:\s*mut)?|\*(?:const|mut)|dyn\s+|impl\s+|box\s+)+")
_VALID_IDENT_RE = re.compile(r"^[A-Za-z_]\w*$")
_MACRO_DECL_CUE_RE = re.compile(r"\b(?:fn|struct|enum|trait|impl|type|static|const|mod|use)\b")
_DEREF_WRAPPERS = frozenset({
    "Box", "Arc", "Rc", "Pin", "Cow", "Mutex", "RwLock",
    "RefCell", "Cell", "ManuallyDrop", "MaybeUninit", "NonNull",
    "MutexGuard", "RwLockReadGuard", "RwLockWriteGuard", "Ref", "RefMut",
})
_MONAD_WRAPPERS = frozenset({
    "Option", "Result", "Vec", "VecDeque", "BinaryHeap", "HashSet", "BTreeSet", "LinkedList",
})
_CTOR_METHOD_NAMES = frozenset({
    "new", "default", "from", "try_from", "with_capacity", "builder", "open", "connect", "create",
})
_PASSTHROUGH_METHODS = frozenset({
    "clone", "to_owned", "as_ref", "as_mut", "as_deref", "as_deref_mut",
    "deref", "deref_mut", "borrow", "borrow_mut", "lock", "try_lock",
    "read", "try_read", "write", "try_write", "into_inner", "get_ref", "get_mut",
})
_PAYLOAD_UNWRAP_METHODS = frozenset({
    "unwrap", "unwrap_or", "unwrap_or_else", "unwrap_or_default",
    "expect", "ok", "err", "pop", "first", "last", "get", "next",
})
_PROC_MACRO_ATTRS = frozenset({"proc_macro", "proc_macro_derive", "proc_macro_attribute"})
_MACRO_DECL_ITEM_TYPES = frozenset({
    "use_declaration",
    "mod_item",
    "macro_definition",
    "impl_item",
    "trait_item",
    "function_item",
    "function_signature_item",
    "struct_item",
    "enum_item",
    "union_item",
    "type_item",
    "associated_type",
    "const_item",
    "static_item",
    "foreign_mod_item",
    "macro_invocation",
    "expression_statement",
})


def _get_parser() -> tree_sitter.Parser:
    parser = getattr(_PARSER_LOCAL, "parser", None)
    if parser is None:
        parser = tree_sitter.Parser(_RUST_LANGUAGE)
        _PARSER_LOCAL.parser = parser
    return parser


def _node_text(source_bytes: bytes, node: tree_sitter.Node) -> str:
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _norm_snippet(source: str, start_off: int, end_off: int, limit: int = _CFG.ckg.norm_snippet_limit) -> str:
    txt = " ".join(source[start_off:end_off].split())
    return txt[:limit] if len(txt) > limit else txt


def _norm_bytes(
    source_bytes: bytes,
    start_byte: int,
    end_byte: int,
    limit: int = _CFG.ckg.norm_snippet_limit,
) -> str:
    txt = " ".join(source_bytes[start_byte:end_byte].decode("utf-8", errors="replace").split())
    return txt[:limit] if len(txt) > limit else txt


def _is_camel_type_ident(name: str) -> bool:
    clean = name.removeprefix("r#")
    return bool(
        clean
        and clean[0].isupper()
        and any(c.islower() for c in clean)
        and clean not in _SKIP_CALL_NAMES
        and clean not in _STD_SKIP_TYPES
    )


def _derive_module_path(rel_posix: str) -> str:
    """Map repository-relative .rs path to an approximate crate-relative module path."""
    parts = list(Path(rel_posix).parts)
    if "src" in parts:
        idx = len(parts) - 1 - parts[::-1].index("src")
        sub = parts[idx + 1:]
    else:
        sub = parts
    if not sub:
        return "crate"
    stem_parts = list(sub)
    last = stem_parts[-1]
    if last in ("lib.rs", "main.rs", "mod.rs"):
        stem_parts = stem_parts[:-1]
    elif last.endswith(".rs"):
        stem_parts[-1] = last[:-3]
    clean = [p for p in stem_parts if p and p != "."]
    return "crate" + ("::" + "::".join(clean) if clean else "")


def _split_code_terms(text: str) -> list[str]:
    """Split snake_case and CamelCase identifiers into normalized lowercase retrieval terms."""
    out: list[str] = []
    for raw in _CAMEL_IDENT_RE.findall(text or ""):
        clean = raw.removeprefix("r#")
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low not in _CODE_TERM_STOPWORDS:
            out.append(low)
        for seg in clean.split("_"):
            if not seg:
                continue
            for p in _CAMEL_PARTS_RE.findall(seg):
                pl = p.lower()
                if len(pl) >= 2 and pl not in _CODE_TERM_STOPWORDS and pl != low:
                    out.append(pl)
    return out


def _clean_rust_type_name(raw_type: str) -> str:
    """Normalize a Rust type expression (e.g. '&mut crate::mod::Foo<T>') to leaf type name."""
    s = (raw_type or "").strip()
    if not s:
        return ""
    while True:
        updated = _GENERICS_RE.sub("", s)
        if updated == s:
            break
        s = updated
    s = _TYPE_PREFIX_RE.sub("", s)
    s = s.split("::")[-1].strip().strip("()[] ")
    s = s.removeprefix("r#")
    return s if _VALID_IDENT_RE.match(s) else ""


def _is_test_rel_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lower()
    name = Path(norm).name
    return (
        norm.startswith(("tests/", "benches/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or name.endswith(("_test.rs", "tests.rs"))
    )


class ParsedRustFile:
    """Structured AST summary of one Rust source file."""

    def __init__(self, rel_path: str, module_path: str):
        self.rel_path = rel_path
        self.module_path = module_path
        self.items: list[dict[str, Any]] = []
        self.imports: list[dict[str, Any]] = []
        self.reexports: list[dict[str, Any]] = []
        self.impl_blocks: list[dict[str, Any]] = []
        self.mod_decls: list[dict[str, Any]] = []
        self.call_edges: list[dict[str, Any]] = []
        self.match_sites: list[dict[str, Any]] = []
        self.struct_literals: list[dict[str, Any]] = []
        self.has_syntax_errors: bool = False


def _extract_visibility(node: tree_sitter.Node, source_bytes: bytes) -> str:
    for ch in node.children:
        if ch.type == "visibility_modifier":
            raw = " ".join(_node_text(source_bytes, ch).split())
            return raw.replace("pub (", "pub(").replace("( ", "(").replace(" )", ")").replace(" :: ", "::")
    return "private"


def _extract_type_leaf(node: tree_sitter.Node | None, source_bytes: bytes) -> str | None:
    """Resolve the principal nominal/trait type identifier from a Rust type AST node."""
    cur = node
    while cur is not None:
        ntype = cur.type
        if ntype in ("type_identifier", "identifier", "primitive_type"):
            return _node_text(source_bytes, cur)
        if ntype in ("generic_type", "generic_type_with_turbofish"):
            cur = cur.child_by_field_name("type")
            continue
        if ntype in ("scoped_type_identifier", "scoped_identifier"):
            cur = cur.child_by_field_name("name")
            continue
        if ntype in ("reference_type", "pointer_type"):
            cur = cur.child_by_field_name("type")
            continue
        if ntype == "array_type":
            cur = cur.child_by_field_name("element")
            continue
        if ntype == "tuple_type":
            cur = next((c for c in reversed(cur.children) if c.is_named), None)
            continue
        if ntype in ("bounded_type", "dynamic_type", "abstract_type", "parenthesized_type"):
            nxt = next(
                (
                    c for c in cur.children
                    if c.is_named and c.type not in ("lifetime", "mutable_specifier")
                ),
                None,
            )
            cur = nxt
            continue
        break
    if node is None:
        return None
    stack = [node]
    last_ident: str | None = None
    while stack:
        n = stack.pop(0)
        if n.type == "type_arguments":
            continue
        if n.type in ("type_identifier", "identifier", "primitive_type"):
            last_ident = _node_text(source_bytes, n)
        stack[0:0] = n.children
    return last_ident


def _unwrap_type_info(
    node: tree_sitter.Node | None,
    source_bytes: bytes,
    self_type: str | None = None,
) -> tuple[str | None, str | None]:
    """Unwrap ref/ptr/smart-pointer layers to `(principal_type, monad_payload_type)`."""
    cur = node
    while cur is not None:
        ntype = cur.type
        if ntype in ("reference_type", "pointer_type"):
            cur = cur.child_by_field_name("type")
            continue
        if ntype in ("bounded_type", "dynamic_type", "abstract_type", "parenthesized_type"):
            cur = next(
                (c for c in cur.children if c.is_named and c.type not in ("lifetime", "mutable_specifier")),
                None,
            )
            continue
        if ntype in ("generic_type", "generic_type_with_turbofish"):
            base = _extract_type_leaf(cur.child_by_field_name("type"), source_bytes)
            if base == "Self" and self_type:
                base = self_type
            targs = cur.child_by_field_name("type_arguments")
            arg_nodes = (
                [c for c in targs.children if c.is_named and c.type != "lifetime"]
                if targs is not None
                else []
            )
            if base in _DEREF_WRAPPERS and arg_nodes:
                cur = arg_nodes[0]
                continue
            if base in _MONAD_WRAPPERS and arg_nodes:
                payload, _ = _unwrap_type_info(arg_nodes[0], source_bytes, self_type=self_type)
                return base, payload
            return base, None
        leaf = _extract_type_leaf(cur, source_bytes)
        if leaf == "Self" and self_type:
            leaf = self_type
        return leaf, None
    return None, None


def _extract_trait_bound_names(bounds_node: tree_sitter.Node | None, source_bytes: bytes) -> list[str]:
    """Extract nominal trait names from a `trait_bounds` node."""
    if bounds_node is None:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for ch in bounds_node.children:
        if not ch.is_named or ch.type == "lifetime":
            continue
        leaf = _extract_type_leaf(ch, source_bytes)
        if leaf and leaf not in seen and _is_camel_type_ident(leaf):
            seen.add(leaf)
            out.append(leaf)
    return out


def _extract_generic_bounds(
    node: tree_sitter.Node,
    source_bytes: bytes,
    initial: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    """Collect `{TypeParam: [TraitA, ...]}` from `<T: ...>` and `where T: ...` clauses."""
    bounds: dict[str, list[str]] = {k: list(v) for k, v in (initial or {}).items()}

    def _add_bounds(tparam: str | None, trs: list[str]) -> None:
        if not tparam or not trs:
            return
        bucket = bounds.setdefault(tparam, [])
        for tr in trs:
            if tr not in bucket:
                bucket.append(tr)

    tp_list = node.child_by_field_name("type_parameters")
    if tp_list is not None:
        for ch in tp_list.children:
            if ch.type == "type_parameter":
                nm = ch.child_by_field_name("name")
                bnode = ch.child_by_field_name("bounds")
                if nm is not None:
                    tname = _node_text(source_bytes, nm)
                    bounds.setdefault(tname, [])
                    if bnode is not None:
                        _add_bounds(tname, _extract_trait_bound_names(bnode, source_bytes))
            elif ch.type == "type_identifier":
                bounds.setdefault(_node_text(source_bytes, ch), [])

    for ch in node.children:
        if ch.type != "where_clause":
            continue
        for pred in ch.children:
            if pred.type != "where_predicate":
                continue
            left = pred.child_by_field_name("left")
            bnode = pred.child_by_field_name("bounds")
            if left is not None and bnode is not None:
                _add_bounds(_extract_type_leaf(left, source_bytes), _extract_trait_bound_names(bnode, source_bytes))
    return bounds


def _extract_pattern_ident(pat_node: tree_sitter.Node | None, source_bytes: bytes) -> str | None:
    """Return the bound identifier for simple/mut/ref parameter or let patterns."""
    cur = pat_node
    while cur is not None:
        if cur.type == "identifier":
            return _node_text(source_bytes, cur).removeprefix("r#")
        if cur.type in ("mut_pattern", "ref_pattern", "parenthesized_pattern"):
            cur = next((c for c in cur.children if c.is_named and c.type != "mutable_specifier"), None)
            continue
        return None
    return None


def _extract_fn_signature_meta(
    node: tree_sitter.Node,
    source_bytes: bytes,
    owner_type: str | None = None,
    inherited_bounds: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Extract normalized param types, monad payloads, return type, and generic bounds."""
    bounds = _extract_generic_bounds(node, source_bytes, initial=inherited_bounds)
    param_types: dict[str, str] = {}
    param_payloads: dict[str, str] = {}
    params = node.child_by_field_name("parameters")
    if params is not None:
        for ch in params.children:
            if ch.type != "parameter":
                continue
            p_node = ch.child_by_field_name("pattern")
            t_node = ch.child_by_field_name("type")
            p_name = _extract_pattern_ident(p_node, source_bytes)
            if not p_name or t_node is None:
                continue
            p_typ, p_pay = _unwrap_type_info(t_node, source_bytes, self_type=owner_type)
            if p_typ:
                param_types[p_name] = p_typ
            if p_pay:
                param_payloads[p_name] = p_pay

    ret_node = node.child_by_field_name("return_type")
    ret_leaf, ret_payload = _unwrap_type_info(ret_node, source_bytes, self_type=owner_type)
    return {
        "generic_bounds": bounds,
        "param_types": param_types,
        "param_payloads": param_payloads,
        "return_type_leaf": ret_leaf,
        "return_payload_type": ret_payload,
    }


def _collect_type_refs(node: tree_sitter.Node | None, source_bytes: bytes, out: list[str], seen: set[str]) -> None:
    """Collect distinct CamelCase type identifiers within an AST subtree."""
    if node is None:
        return
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type in ("type_identifier", "identifier"):
            raw = _node_text(source_bytes, cur).removeprefix("r#")
            if raw not in seen and _is_camel_type_ident(raw):
                seen.add(raw)
                out.append(raw)
        elif cur.children:
            stack.extend(reversed(cur.children))


def _join_path(prefix: str, seg: str) -> str:
    if not prefix:
        return seg
    if not seg:
        return prefix
    return f"{prefix}::{seg}"


def _resolve_path_str(node: tree_sitter.Node | None, source_bytes: bytes) -> str:
    if node is None:
        return ""
    if node.type in ("identifier", "type_identifier", "crate", "self", "super"):
        return _node_text(source_bytes, node)
    if node.type in ("scoped_identifier", "scoped_type_identifier"):
        p = _resolve_path_str(node.child_by_field_name("path"), source_bytes)
        n = _resolve_path_str(node.child_by_field_name("name"), source_bytes)
        return _join_path(p, n)
    return " ".join(_node_text(source_bytes, node).split()).replace(" :: ", "::")


def _expand_use_arg(node: tree_sitter.Node | None, source_bytes: bytes, prefix: str = "") -> list[tuple[str, str]]:
    """Expand a Rust `use` AST subtree into [(full_path, exported_name)]."""
    if node is None:
        return []
    ntype = node.type
    if ntype == "use_list":
        items: list[tuple[str, str]] = []
        for ch in node.children:
            if ch.is_named:
                items.extend(_expand_use_arg(ch, source_bytes, prefix))
        return items
    if ntype == "scoped_use_list":
        p_txt = _resolve_path_str(node.child_by_field_name("path"), source_bytes)
        full_prefix = _join_path(prefix, p_txt)
        return _expand_use_arg(node.child_by_field_name("list"), source_bytes, full_prefix)
    if ntype == "use_as_clause":
        p_node = node.child_by_field_name("path")
        alias_node = node.child_by_field_name("alias")
        alias = _node_text(source_bytes, alias_node) if alias_node is not None else ""
        if p_node is not None and p_node.type == "self":
            full = prefix
            base = prefix.split("::")[-1] if prefix else ""
            return [(full, alias or base)] if full else []
        p_txt = _resolve_path_str(p_node, source_bytes)
        full = _join_path(prefix, p_txt)
        base = full.split("::")[-1] if full else ""
        return [(full, alias or base)] if full else []
    if ntype == "use_wildcard":
        sub_path = next((c for c in node.children if c.is_named), None)
        p_txt = _resolve_path_str(sub_path, source_bytes) if sub_path is not None else ""
        base_prefix = _join_path(prefix, p_txt)
        full = _join_path(base_prefix, "*")
        return [(full, "*")]
    if ntype == "self":
        if not prefix:
            return []
        return [(prefix, prefix.split("::")[-1])]
    if ntype in ("identifier", "scoped_identifier", "crate", "super"):
        seg = _resolve_path_str(node, source_bytes)
        full = _join_path(prefix, seg)
        return [(full, full.split("::")[-1])] if full else []
    return []


def _format_attr_text(source_bytes: bytes, attr_node: tree_sitter.Node) -> str:
    """Normalize an attribute_item (`#[...]`) into its inner attribute text."""
    inner = next((c for c in attr_node.children if c.type == "attribute"), None)
    if inner is not None:
        return _norm_bytes(source_bytes, inner.start_byte, inner.end_byte, 180)
    raw = _norm_bytes(source_bytes, attr_node.start_byte, attr_node.end_byte, 184)
    if raw.startswith("#[") and raw.endswith("]"):
        return raw[2:-1].strip()
    return raw


def _collect_scoped_pattern_types(node: tree_sitter.Node, source_bytes: bytes, out: list[str], seen: set[str]) -> None:
    """Extract uppercase qualifier/type segments from a scoped identifier/type pattern."""
    raw = _resolve_path_str(node, source_bytes)
    segs = [s.removeprefix("r#") for s in raw.split("::") if s]
    # Include path prefixes and, for struct/tuple-struct types, the type name itself.
    check_segs = segs if node.type in ("scoped_type_identifier", "type_identifier") else segs[:-1]
    for seg in check_segs:
        if seg and seg[0].isupper() and seg not in _SKIP_PATTERN_TYPES and seg not in seen:
            seen.add(seg)
            out.append(seg)


def _is_wildcard_branch(pat_node: tree_sitter.Node, line_offset: int = 0) -> tuple[bool, int | None]:
    """Return (True, line) if a single match pattern branch reduces to bare/ref/mut `_`."""
    cur = pat_node
    while cur is not None:
        if cur.type == "_":
            return True, cur.start_point.row + 1 + line_offset
        if cur.type == "or_pattern":
            for ch in cur.children:
                if ch.is_named or ch.type == "_":
                    hit, ln = _is_wildcard_branch(ch, line_offset=line_offset)
                    if hit:
                        return True, ln
            return False, None
        if cur.type in ("ref_pattern", "mut_pattern", "parenthesized_pattern", "match_pattern"):
            inner = next(
                (c for c in cur.children if (c.is_named or c.type == "_") and c.type != "mutable_specifier"),
                None,
            )
            cur = inner
            continue
        return False, None
    return False, None


def _analyze_match_expression(
    match_node: tree_sitter.Node,
    source_bytes: bytes,
    fn_name: str,
    fn_line: int,
    rel_path: str,
    is_test: bool,
    fn_type_refs: list[str],
    line_offset: int = 0,
) -> dict[str, Any] | None:
    """Extract pattern types, pattern idents, and top-level `_` wildcard status from a `match` AST."""
    val_node = match_node.child_by_field_name("value")
    scrutinee_tokens: list[str] = []
    if val_node is not None:
        stack = [val_node]
        while stack and len(scrutinee_tokens) < 8:
            cur = stack.pop()
            if cur.type in ("identifier", "field_identifier", "type_identifier"):
                scrutinee_tokens.append(_node_text(source_bytes, cur).removeprefix("r#"))
            elif cur.children:
                stack.extend(reversed(cur.children))

    body_node = match_node.child_by_field_name("body")
    if body_node is None:
        return None

    pattern_types: list[str] = []
    pattern_idents: list[str] = []
    seen_pt: set[str] = set()
    seen_pi: set[str] = set()
    has_wildcard = False
    wildcard_line: int | None = None

    def _add_pt(name: str) -> None:
        clean = name.removeprefix("r#")
        if clean and clean[0].isupper() and clean not in _SKIP_PATTERN_TYPES and clean not in seen_pt:
            seen_pt.add(clean)
            pattern_types.append(clean)

    def _add_pi(name: str) -> None:
        clean = name.removeprefix("r#")
        if clean and clean not in _SKIP_PATTERN_IDENTS and clean not in seen_pi:
            seen_pi.add(clean)
            pattern_idents.append(clean)

    for arm in body_node.children:
        if arm.type != "match_arm":
            continue
        pat_node = arm.child_by_field_name("pattern")
        if pat_node is None:
            continue
        # Walk only the non-condition children of match_pattern (guard `if ...` is ignored).
        pat_roots = [
            ch for idx, ch in enumerate(pat_node.children)
            if pat_node.field_name_for_child(idx) != "condition" and (ch.is_named or ch.type == "_")
        ]
        for pr in pat_roots:
            w_hit, w_line = _is_wildcard_branch(pr, line_offset=line_offset)
            if w_hit:
                has_wildcard = True
                if wildcard_line is None:
                    wildcard_line = w_line
            stack = [pr]
            while stack:
                cur = stack.pop()
                ct = cur.type
                if ct in ("scoped_identifier", "scoped_type_identifier"):
                    _collect_scoped_pattern_types(cur, source_bytes, pattern_types, seen_pt)
                elif ct == "struct_pattern":
                    t_node = cur.child_by_field_name("type")
                    if t_node is not None:
                        if t_node.type == "type_identifier":
                            _add_pt(_node_text(source_bytes, t_node))
                        elif t_node.type in ("scoped_type_identifier", "scoped_identifier"):
                            _collect_scoped_pattern_types(t_node, source_bytes, pattern_types, seen_pt)
                elif ct == "tuple_struct_pattern":
                    t_node = cur.child_by_field_name("type")
                    if t_node is not None and t_node.type in ("scoped_identifier", "scoped_type_identifier"):
                        _collect_scoped_pattern_types(t_node, source_bytes, pattern_types, seen_pt)
                if ct in ("identifier", "type_identifier", "shorthand_field_identifier"):
                    _add_pi(_node_text(source_bytes, cur))
                if cur.children:
                    stack.extend(reversed(cur.children))

    if not (pattern_types or pattern_idents or has_wildcard):
        return None
    return {
        "path": rel_path,
        "line": match_node.start_point.row + 1 + line_offset,
        "wildcard_line": wildcard_line,
        "fn_name": fn_name,
        "fn_line": fn_line,
        "fn_type_refs": list(fn_type_refs[:16]),
        "has_wildcard": has_wildcard,
        "scrutinee_tokens": scrutinee_tokens,
        "pattern_types": pattern_types[:12],
        "pattern_idents": pattern_idents[:24],
        "is_test": is_test,
    }


def _extract_call_target_name(fn_node: tree_sitter.Node | None, source_bytes: bytes) -> str | None:
    """Resolve the called function/method name from a `call_expression`'s `function` child."""
    cur = fn_node
    while cur is not None and cur.type == "generic_function":
        cur = cur.child_by_field_name("function")
    if cur is None:
        return None
    if cur.type == "identifier":
        return _node_text(source_bytes, cur)
    if cur.type == "field_expression":
        fld = cur.child_by_field_name("field")
        return _node_text(source_bytes, fld) if fld is not None else None
    if cur.type == "scoped_identifier":
        name_node = cur.child_by_field_name("name")
        path_node = cur.child_by_field_name("path")
        leaf = _node_text(source_bytes, name_node) if name_node is not None else ""
        if not leaf:
            return None
        if path_node is not None:
            owner = ""
            if path_node.type == "identifier":
                owner = _node_text(source_bytes, path_node)
            elif path_node.type == "scoped_identifier":
                onode = path_node.child_by_field_name("name")
                if onode is not None:
                    owner = _node_text(source_bytes, onode)
            if owner and owner not in ("crate", "self", "super"):
                return f"{owner}::{leaf}"
        return leaf
    return None


def _unwrap_bracketed_type(path_node: tree_sitter.Node, source_bytes: bytes, owner_type: str | None) -> tuple[str | None, str | None]:
    """Extract `(receiver_type, receiver_trait)` from UFCS `<Type as Trait>`."""
    named = [c for c in path_node.children if c.is_named]
    recv_typ = _extract_type_leaf(named[0], source_bytes) if named else None
    if recv_typ == "Self" and owner_type:
        recv_typ = owner_type
    recv_trait = _extract_type_leaf(named[1], source_bytes) if len(named) >= 2 else None
    return recv_typ, recv_trait


def _extract_macro_target_name(macro_node: tree_sitter.Node | None, source_bytes: bytes) -> str | None:
    if macro_node is None:
        return None
    if macro_node.type == "identifier":
        return _node_text(source_bytes, macro_node)
    if macro_node.type == "scoped_identifier":
        name_node = macro_node.child_by_field_name("name")
        return _node_text(source_bytes, name_node) if name_node is not None else None
    return None


class TreeSitterRustParser:
    """AST walker built on `tree-sitter-rust` producing `ParsedRustFile` summaries."""

    def __init__(self, source: str, rel_path: str):
        self.source = source
        self.source_bytes = source.encode("utf-8", errors="replace")
        self._root_source_bytes = self.source_bytes
        self._is_ascii = len(self.source_bytes) == len(source)
        self._last_byte_off = 0
        self._last_char_off = 0
        self._line_offset = 0
        self._byte_offset = 0
        self.rel_path = rel_path
        self.base_mod = _derive_module_path(rel_path)
        self.parsed = ParsedRustFile(rel_path=rel_path, module_path=self.base_mod)
        self._current_owner_type: str | None = None
        self._current_owner_trait: str | None = None
        self._current_impl_bounds: dict[str, list[str]] = {}
        self._local_struct_fields: dict[str, dict[str, str]] = {}
        self._local_struct_payloads: dict[str, dict[str, str]] = {}
        self._local_fn_returns: dict[tuple[str | None, str], tuple[str | None, str | None]] = {}

    def _row_to_line(self, row: int) -> int:
        return row + 1 + self._line_offset

    def _byte_to_char_offset(self, byte_off: int) -> int:
        if self._is_ascii:
            return byte_off
        if byte_off >= self._last_byte_off:
            delta = self._root_source_bytes[self._last_byte_off:byte_off].decode("utf-8", errors="replace")
            self._last_char_off += len(delta)
            self._last_byte_off = byte_off
            return self._last_char_off
        return len(self._root_source_bytes[:byte_off].decode("utf-8", errors="replace"))

    def _finalize_local_calls(self) -> None:
        """Resolve intra-file forward references on call edges (fields and fn return types)."""
        if not (self._local_struct_fields or self._local_fn_returns):
            return
        for edge in self.parsed.call_edges:
            if edge.get("receiver_type"):
                continue
            r_field = str(edge.get("receiver_field") or "")
            if r_field and "." in r_field:
                owner, fld = r_field.split(".", 1)
                ftyp = self._local_struct_fields.get(owner, {}).get(fld)
                if ftyp:
                    edge["receiver_type"] = ftyp
                    edge["resolution"] = "typed_receiver"
                    callee_leaf = str(edge.get("callee") or "").split("::")[-1].removeprefix("r#")
                    if callee_leaf:
                        edge["qualified_callee"] = f"{ftyp}::{callee_leaf}"
                    continue
            r_orig = str(edge.get("receiver_origin") or "")
            if r_orig:
                if "::" in r_orig:
                    orig_owner, orig_fn = r_orig.rsplit("::", 1)
                    ret_info = self._local_fn_returns.get((orig_owner, orig_fn))
                else:
                    ret_info = self._local_fn_returns.get((None, r_orig))
                if ret_info and ret_info[0]:
                    edge["receiver_type"] = ret_info[0]
                    edge["resolution"] = "typed_receiver"
                    callee_leaf = str(edge.get("callee") or "").split("::")[-1].removeprefix("r#")
                    if callee_leaf:
                        edge["qualified_callee"] = f"{ret_info[0]}::{callee_leaf}"

    def parse(self) -> ParsedRustFile:
        tree = _get_parser().parse(self.source_bytes)
        root = tree.root_node
        self.parsed.has_syntax_errors = bool(root.has_error)
        self._walk_container(root, self.base_mod.split("::"), None, False)
        self._finalize_local_calls()
        return self.parsed

    def _walk_container(
        self,
        container: tree_sitter.Node,
        mod_stack: list[str],
        enclosing_hdr: str | None,
        in_test_scope: bool,
        *,
        macro_depth: int = 0,
        skip_errors: bool = False,
    ) -> None:
        pending_attrs: list[str] = []
        pending_is_test = in_test_scope

        for child in container.children:
            ctype = child.type
            if ctype in ("line_comment", "block_comment"):
                continue
            if not child.is_named:
                if ctype == ";":
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                continue
            if ctype == "inner_attribute_item":
                continue
            if skip_errors and (child.has_error or ctype not in _MACRO_DECL_ITEM_TYPES):
                if ctype != "attribute_item":
                    continue
            if ctype == "attribute_item":
                attr_txt = _format_attr_text(self.source_bytes, child)
                is_runnable = bool(_RUNNABLE_TEST_ATTR_RE.match(attr_txt))
                if (
                    attr_txt.startswith("derive(")
                    or attr_txt.startswith("cfg(")
                    or attr_txt == "macro_export"
                    or attr_txt in _PROC_MACRO_ATTRS
                    or attr_txt.startswith(("proc_macro_derive(", "proc_macro_attribute("))
                    or is_runnable
                ):
                    pending_attrs.append(attr_txt)
                if is_runnable or _CFG_TEST_ATTR_RE.match(attr_txt):
                    pending_is_test = True
                continue

            self._dispatch_item(
                child,
                mod_stack,
                enclosing_hdr,
                list(pending_attrs),
                pending_is_test,
                in_test_scope,
                macro_depth=macro_depth,
            )
            pending_attrs.clear()
            pending_is_test = in_test_scope

    def _dispatch_item(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        enclosing_hdr: str | None,
        pending_attrs: list[str],
        pending_is_test: bool,
        in_test_scope: bool,
        *,
        macro_depth: int = 0,
    ) -> None:
        ntype = node.type
        if ntype == "use_declaration":
            self._handle_use(node, mod_stack, pending_is_test)
        elif ntype == "mod_item":
            self._handle_mod(node, mod_stack, pending_is_test)
        elif ntype == "macro_definition":
            self._handle_macro_def(node, mod_stack, pending_attrs, pending_is_test)
        elif ntype == "impl_item":
            self._handle_impl(node, mod_stack, pending_is_test)
        elif ntype == "trait_item":
            self._handle_trait(node, mod_stack, pending_attrs, pending_is_test)
        elif ntype in ("function_item", "function_signature_item"):
            self._handle_function(node, mod_stack, enclosing_hdr, pending_attrs, pending_is_test, in_test_scope)
        elif ntype in ("struct_item", "enum_item", "union_item", "type_item", "associated_type", "const_item", "static_item"):
            self._handle_nominal_or_value(node, mod_stack, enclosing_hdr, pending_attrs, pending_is_test)
        elif ntype == "foreign_mod_item":
            body = node.child_by_field_name("body")
            if body is not None:
                self._walk_container(body, mod_stack, enclosing_hdr, pending_is_test, macro_depth=macro_depth)
        elif macro_depth < 2 and ntype in ("macro_invocation", "expression_statement"):
            macro_node = node
            if ntype == "expression_statement":
                macro_node = next((c for c in node.children if c.type == "macro_invocation"), None)
            if macro_node is not None:
                self._handle_macro_invocation(
                    macro_node, mod_stack, enclosing_hdr, pending_is_test, in_test_scope, macro_depth=macro_depth
                )

    def _handle_macro_invocation(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        enclosing_hdr: str | None,
        pending_is_test: bool,
        in_test_scope: bool,
        *,
        macro_depth: int = 0,
    ) -> None:
        tt = next((c for c in node.children if c.type == "token_tree"), None)
        if tt is None or tt.end_byte - tt.start_byte < 4:
            return
        outer_txt = _node_text(self.source_bytes, tt)
        if not _MACRO_DECL_CUE_RE.search(outer_txt):
            return

        inner_blocks = [
            c for c in tt.children
            if c.type == "token_tree"
            and c.end_byte - c.start_byte >= 4
            and self.source_bytes[c.start_byte:c.start_byte + 1] == b"{"
            and _MACRO_DECL_CUE_RE.search(_node_text(self.source_bytes, c))
        ]
        has_cfg_branch = any(
            c.type in ("if", "else") or (c.is_named and _node_text(self.source_bytes, c) == "else")
            for c in tt.children
        )
        slices = (
            [(blk.start_byte + 1, blk.end_byte - 1, blk.start_point.row) for blk in inner_blocks]
            if inner_blocks and has_cfg_branch
            else [(tt.start_byte + 1, tt.end_byte - 1, tt.start_point.row)]
        )

        orig_bytes = self.source_bytes
        orig_line_off = self._line_offset
        orig_byte_off = self._byte_offset
        try:
            for s_b, e_b, s_row in slices:
                if e_b <= s_b:
                    continue
                sub_bytes = orig_bytes[s_b:e_b]
                parse_bytes = sub_bytes if sub_bytes.rstrip().endswith((b";", b"}")) else (sub_bytes + b";")
                sub_root = _get_parser().parse(parse_bytes).root_node
                self.source_bytes = parse_bytes
                self._line_offset = orig_line_off + s_row
                self._byte_offset = orig_byte_off + s_b
                self._walk_container(
                    sub_root,
                    mod_stack,
                    enclosing_hdr,
                    pending_is_test or in_test_scope,
                    macro_depth=macro_depth + 1,
                    skip_errors=True,
                )
        finally:
            self.source_bytes = orig_bytes
            self._line_offset = orig_line_off
            self._byte_offset = orig_byte_off

    def _handle_use(self, node: tree_sitter.Node, mod_stack: list[str], pending_is_test: bool) -> None:
        vis = _extract_visibility(node, self.source_bytes)
        arg = node.child_by_field_name("argument")
        expanded = _expand_use_arg(arg, self.source_bytes)
        mod_str = "::".join(mod_stack)
        line = self._row_to_line(node.start_point.row)
        for target_path, exported_name in expanded:
            self.parsed.imports.append({
                "path": self.rel_path,
                "line": line,
                "vis": vis,
                "module_path": mod_str,
                "target": target_path,
                "exported_name": exported_name,
                "is_test": pending_is_test,
            })
        if vis != "private":
            raw_use = _norm_bytes(self.source_bytes, node.start_byte, node.end_byte, 220)
            for target_path, exported_name in expanded:
                self.parsed.reexports.append({
                    "path": self.rel_path,
                    "line": line,
                    "vis": vis,
                    "module_path": mod_str,
                    "target": target_path,
                    "exported_name": exported_name,
                    "reexport": raw_use,
                })

    def _handle_mod(self, node: tree_sitter.Node, mod_stack: list[str], pending_is_test: bool) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        mod_name = _node_text(self.source_bytes, name_node)
        vis = _extract_visibility(node, self.source_bytes)
        cur_mod = "::".join(mod_stack)
        child_mod = f"{cur_mod}::{mod_name}"
        line = self._row_to_line(node.start_point.row)
        body = node.child_by_field_name("body")
        is_inline = body is not None
        self.parsed.mod_decls.append({
            "path": self.rel_path,
            "line": line,
            "name": mod_name,
            "vis": vis,
            "module_path": cur_mod,
            "child_module": child_mod,
            "inline": is_inline,
            "is_test": pending_is_test,
        })
        ctx_end = body.start_byte if body is not None else node.end_byte
        self.parsed.items.append({
            "path": self.rel_path,
            "line": line,
            "end_line": self._row_to_line(node.end_point.row),
            "kind": "mod",
            "name": mod_name,
            "vis": vis,
            "module_path": cur_mod,
            "context": _norm_bytes(self.source_bytes, node.start_byte, ctx_end),
            "is_test": pending_is_test,
        })
        if body is not None:
            child_test = pending_is_test or mod_name == "tests"
            prev_owner = (self._current_owner_type, self._current_owner_trait, self._current_impl_bounds)
            self._current_owner_type = None
            self._current_owner_trait = None
            self._current_impl_bounds = {}
            try:
                self._walk_container(body, mod_stack + [mod_name], None, child_test)
            finally:
                self._current_owner_type, self._current_owner_trait, self._current_impl_bounds = prev_owner

    def _handle_macro_def(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        pending_attrs: list[str],
        pending_is_test: bool,
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        m_name = _node_text(self.source_bytes, name_node)
        has_macro_export = any("macro_export" in a for a in pending_attrs)
        self.parsed.items.append({
            "path": self.rel_path,
            "line": self._row_to_line(node.start_point.row),
            "end_line": self._row_to_line(node.end_point.row),
            "kind": "macro",
            "name": m_name,
            "vis": "pub" if has_macro_export else "private",
            "is_macro_export": has_macro_export,
            "module_path": "::".join(mod_stack),
            "context": f"macro_rules! {m_name}",
            "is_test": pending_is_test,
        })

    def _handle_impl(self, node: tree_sitter.Node, mod_stack: list[str], pending_is_test: bool) -> None:
        body = node.child_by_field_name("body")
        if body is None:
            return
        vis = _extract_visibility(node, self.source_bytes)
        hdr_text = _norm_bytes(self.source_bytes, node.start_byte, body.start_byte, 240)
        trait_name = _extract_type_leaf(node.child_by_field_name("trait"), self.source_bytes)
        for_type = _extract_type_leaf(node.child_by_field_name("type"), self.source_bytes)
        impl_bounds = _extract_generic_bounds(node, self.source_bytes)
        line = self._row_to_line(node.start_point.row)
        end_line = self._row_to_line(node.end_point.row)
        mod_str = "::".join(mod_stack)
        self.parsed.impl_blocks.append({
            "path": self.rel_path,
            "line": line,
            "end_line": end_line,
            "header": hdr_text,
            "trait": trait_name,
            "for_type": for_type,
            "module_path": mod_str,
            "is_test": pending_is_test,
        })
        self.parsed.items.append({
            "path": self.rel_path,
            "line": line,
            "end_line": end_line,
            "kind": "impl",
            "name": hdr_text,
            "vis": vis,
            "module_path": mod_str,
            "context": hdr_text,
            "is_test": pending_is_test,
        })
        prev_owner = (self._current_owner_type, self._current_owner_trait, self._current_impl_bounds)
        self._current_owner_type = for_type
        self._current_owner_trait = trait_name
        self._current_impl_bounds = impl_bounds
        try:
            self._walk_container(body, mod_stack, hdr_text, pending_is_test)
        finally:
            self._current_owner_type, self._current_owner_trait, self._current_impl_bounds = prev_owner

    def _handle_trait(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        pending_attrs: list[str],
        pending_is_test: bool,
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        tr_name = _node_text(self.source_bytes, name_node)
        tr_bounds = _extract_generic_bounds(node, self.source_bytes)
        body = node.child_by_field_name("body")
        vis = _extract_visibility(node, self.source_bytes)
        hdr_end_byte = body.start_byte if body is not None else node.end_byte
        hdr_end_line = self._row_to_line(body.start_point.row if body is not None else node.end_point.row)
        hdr_text = _norm_bytes(self.source_bytes, node.start_byte, hdr_end_byte, 240)
        self.parsed.items.append({
            "path": self.rel_path,
            "line": self._row_to_line(node.start_point.row),
            "header_end_line": hdr_end_line,
            "end_line": self._row_to_line(node.end_point.row),
            "kind": "trait",
            "name": tr_name,
            "vis": vis,
            "module_path": "::".join(mod_stack),
            "context": hdr_text,
            "attrs": list(pending_attrs),
            "is_test": pending_is_test,
        })
        if body is not None:
            prev_owner = (self._current_owner_type, self._current_owner_trait, self._current_impl_bounds)
            self._current_owner_type = None
            self._current_owner_trait = tr_name
            self._current_impl_bounds = tr_bounds
            try:
                self._walk_container(body, mod_stack, hdr_text, pending_is_test)
            finally:
                self._current_owner_type, self._current_owner_trait, self._current_impl_bounds = prev_owner

    def _extract_fn_owner(self) -> tuple[str | None, str | None]:
        return self._current_owner_type, self._current_owner_trait

    def _infer_expr_type(
        self,
        expr_node: tree_sitter.Node | None,
        scopes: list[dict[str, tuple[str | None, str | None]]],
        bound_scopes: list[dict[str, list[str]]],
    ) -> tuple[str | None, str | None, list[str]]:
        """Lightweight intra-procedural nominal type inference for Rust call receivers."""
        cur = expr_node
        while cur is not None:
            ct = cur.type
            if ct in ("parenthesized_expression", "reference_expression", "deref_expression"):
                nxt = cur.child_by_field_name("value")
                if nxt is None:
                    nxt = next((c for c in cur.children if c.is_named and c.type != "mutable_specifier"), None)
                cur = nxt
                continue
            if ct == "try_expression":
                inner = next((c for c in cur.children if c.is_named), None)
                _t, pay, _b = self._infer_expr_type(inner, scopes, bound_scopes)
                return pay, None, []
            if ct == "self":
                if self._current_owner_type:
                    return self._current_owner_type, None, []
                if self._current_owner_trait:
                    return f"__trait__:{self._current_owner_trait}", None, []
                return None, None, []
            if ct == "identifier":
                name = _node_text(self.source_bytes, cur).removeprefix("r#")
                if name == "self":
                    if self._current_owner_type:
                        return self._current_owner_type, None, []
                    if self._current_owner_trait:
                        return f"__trait__:{self._current_owner_trait}", None, []
                for sc, bsc in zip(reversed(scopes), reversed(bound_scopes)):
                    if name in sc or name in bsc:
                        t_info = sc.get(name, (None, None))
                        return t_info[0], t_info[1], list(bsc.get(name, ()))
                if _is_camel_type_ident(name):
                    return name, None, []
                return None, None, []
            if ct == "struct_expression":
                return _extract_type_leaf(cur.child_by_field_name("name"), self.source_bytes), None, []
            if ct == "type_cast_expression":
                t_leaf, t_pay = _unwrap_type_info(
                    cur.child_by_field_name("type"), self.source_bytes, self_type=self._current_owner_type
                )
                return t_leaf, t_pay, []
            if ct == "field_expression":
                base_node = cur.child_by_field_name("value")
                fld_node = cur.child_by_field_name("field")
                if base_node is None or fld_node is None:
                    return None, None, []
                bt, _bp, _bb = self._infer_expr_type(base_node, scopes, bound_scopes)
                fld = _node_text(self.source_bytes, fld_node).removeprefix("r#")
                if bt and not bt.startswith("__"):
                    ft = self._local_struct_fields.get(bt, {}).get(fld)
                    fp = self._local_struct_payloads.get(bt, {}).get(fld)
                    if ft:
                        return ft, fp, []
                    return f"__field__:{bt}.{fld}", None, []
                return None, None, []
            if ct == "call_expression":
                fn_node = cur.child_by_field_name("function")
                while fn_node is not None and fn_node.type == "generic_function":
                    fn_node = fn_node.child_by_field_name("function")
                if fn_node is None:
                    return None, None, []
                if fn_node.type == "identifier":
                    fn_nm = _node_text(self.source_bytes, fn_node).removeprefix("r#")
                    if fn_nm in ("Some", "Ok"):
                        args_node = cur.child_by_field_name("arguments")
                        first_arg = next((c for c in args_node.children if c.is_named), None) if args_node else None
                        at, _ap, _ab = self._infer_expr_type(first_arg, scopes, bound_scopes)
                        return ("Option" if fn_nm == "Some" else "Result"), at, []
                    ret = self._local_fn_returns.get((None, fn_nm))
                    return (ret[0], ret[1], []) if ret else (f"__call__:{fn_nm}", None, [])
                if fn_node.type == "scoped_identifier":
                    name_n = fn_node.child_by_field_name("name")
                    path_n = fn_node.child_by_field_name("path")
                    fn_nm = _node_text(self.source_bytes, name_n).removeprefix("r#") if name_n else ""
                    if not fn_nm:
                        return None, None, []
                    if path_n is not None and path_n.type == "bracketed_type":
                        ot, _tr = _unwrap_bracketed_type(path_n, self.source_bytes, self._current_owner_type)
                    else:
                        p_str = _resolve_path_str(path_n, self.source_bytes)
                        seg = p_str.split("::")[-1].removeprefix("r#") if p_str else ""
                        ot = self._current_owner_type if seg == "Self" else (seg if seg[:1].isupper() else None)
                    ret = self._local_fn_returns.get((ot, fn_nm))
                    if ret:
                        return ret[0], ret[1], []
                    if ot and fn_nm in _CTOR_METHOD_NAMES:
                        return ot, None, []
                    return (f"__call__:{ot}::{fn_nm}" if ot else f"__call__:{fn_nm}"), None, []
                if fn_node.type == "field_expression":
                    rv_n = fn_node.child_by_field_name("value")
                    fld_n = fn_node.child_by_field_name("field")
                    if fld_n is None:
                        return None, None, []
                    meth = _node_text(self.source_bytes, fld_n).removeprefix("r#")
                    rt, rp, rb = self._infer_expr_type(rv_n, scopes, bound_scopes)
                    if meth in _PASSTHROUGH_METHODS:
                        return rt, rp, rb
                    if meth in _PAYLOAD_UNWRAP_METHODS and rp:
                        return rp, None, []
                    if rt and not rt.startswith("__"):
                        ret = self._local_fn_returns.get((rt, meth))
                        if ret:
                            return ret[0], ret[1], []
                        return f"__call__:{rt}::{meth}", None, []
                    return None, None, []
                return None, None, []
            return None, None, []
        return None, None, []

    def _extract_call_site_info(
        self,
        call_node: tree_sitter.Node,
        scopes: list[dict[str, tuple[str | None, str | None]]],
        bound_scopes: list[dict[str, list[str]]],
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Extract backwards-compatible callee name plus rich receiver/resolution metadata."""
        fn_child = call_node.child_by_field_name("function")
        clean_raw = _extract_call_target_name(fn_child, self.source_bytes)
        cur = fn_child
        while cur is not None and cur.type == "generic_function":
            cur = cur.child_by_field_name("function")
        if cur is None:
            return None, None
        call_line = self._row_to_line(call_node.start_point.row)
        if not clean_raw and cur.type == "scoped_identifier":
            path_n = cur.child_by_field_name("path")
            name_n = cur.child_by_field_name("name")
            if path_n is not None and path_n.type == "bracketed_type" and name_n is not None:
                leaf = _node_text(self.source_bytes, name_n).removeprefix("r#")
                r_typ, r_tr = _unwrap_bracketed_type(path_n, self.source_bytes, self._current_owner_type)
                clean_raw = f"{r_typ or r_tr}::{leaf}" if (r_typ or r_tr) else leaf
        if not clean_raw:
            return None, None
        clean = clean_raw.removeprefix("r#")
        leaf = clean.split("::")[-1].removeprefix("r#")
        if not leaf or leaf in _SKIP_CALL_NAMES:
            return None, None

        info: dict[str, Any] = {
            "callee": clean,
            "qualified_callee": clean,
            "call_line": call_line,
            "is_method_call": cur.type == "field_expression",
            "receiver_type": None,
            "receiver_trait": None,
            "receiver_field": None,
            "receiver_origin": None,
            "receiver_bounds": [],
            "resolution": "untyped",
        }
        if cur.type == "field_expression":
            recv_n = cur.child_by_field_name("value")
            rt, _rp, rb = self._infer_expr_type(recv_n, scopes, bound_scopes)
            if rt:
                if rt.startswith("__trait__:"):
                    tr = rt[len("__trait__:"):]
                    info["receiver_trait"] = tr
                    info["qualified_callee"] = f"{tr}::{leaf}"
                    info["resolution"] = "trait_dispatch"
                elif rt.startswith("__field__:"):
                    info["receiver_field"] = rt[len("__field__:"):]
                    info["resolution"] = "field_projection"
                elif rt.startswith("__call__:"):
                    info["receiver_origin"] = rt[len("__call__:"):]
                    info["resolution"] = "call_return"
                else:
                    info["receiver_type"] = rt
                    info["qualified_callee"] = f"{rt}::{leaf}"
                    info["resolution"] = "typed_receiver"
            elif rb:
                info["receiver_bounds"] = rb
                info["qualified_callee"] = f"{rb[0]}::{leaf}"
                info["resolution"] = "bounded_generic"
        elif cur.type == "scoped_identifier":
            path_n = cur.child_by_field_name("path")
            if path_n is not None and path_n.type == "bracketed_type":
                r_typ, r_tr = _unwrap_bracketed_type(path_n, self.source_bytes, self._current_owner_type)
                info["receiver_type"] = r_typ
                info["receiver_trait"] = r_tr
                info["qualified_callee"] = f"{r_typ or r_tr}::{leaf}" if (r_typ or r_tr) else clean
                info["resolution"] = "trait_ufcs"
            else:
                p_str = _resolve_path_str(path_n, self.source_bytes)
                segs = [s.removeprefix("r#") for s in p_str.split("::") if s]
                last_seg = segs[-1] if segs else ""
                if last_seg == "Self" and self._current_owner_type:
                    info["receiver_type"] = self._current_owner_type
                    info["qualified_callee"] = f"{self._current_owner_type}::{leaf}"
                    info["resolution"] = "static_qualified"
                elif last_seg[:1].isupper() and last_seg not in ("Self", "crate", "super", "self"):
                    info["receiver_type"] = last_seg
                    info["qualified_callee"] = f"{last_seg}::{leaf}"
                    info["resolution"] = "static_qualified"
                elif "::" in clean or p_str:
                    info["qualified_callee"] = f"{p_str}::{leaf}" if p_str else clean
                    info["resolution"] = "module_qualified"
        return clean, info

    def _extract_body_facts(
        self,
        body_node: tree_sitter.Node,
        owner_name: str,
        owner_line: int,
        enclosing_hdr: str | None,
        is_test: bool,
        sig_types: list[str],
        *,
        initial_env: dict[str, tuple[str | None, str | None]] | None = None,
        initial_bounds: dict[str, list[str]] | None = None,
        call_sites_out: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], list[str], list[tree_sitter.Node]]:
        """Collect callees, body type refs, struct literals, match sites, and typed call sites."""
        callees: list[str] = []
        seen_callees: set[str] = set()
        body_types: list[str] = []
        seen_types: set[str] = set()
        match_nodes: list[tree_sitter.Node] = []
        scopes: list[dict[str, tuple[str | None, str | None]]] = [dict(initial_env or {})]
        bound_scopes: list[dict[str, list[str]]] = [{k: list(v) for k, v in (initial_bounds or {}).items()}]

        def _add_callee(name: str | None) -> None:
            if not name:
                return
            clean = name.removeprefix("r#")
            leaf = clean.split("::")[-1].removeprefix("r#")
            if leaf and leaf not in _SKIP_CALL_NAMES and clean not in seen_callees:
                seen_callees.add(clean)
                callees.append(clean)

        def _add_type(raw: str) -> None:
            clean = raw.removeprefix("r#")
            if clean not in seen_types and _is_camel_type_ident(clean):
                seen_types.add(clean)
                body_types.append(clean)

        def _record_struct_literal(sname: str | None, ln: int) -> None:
            if not sname:
                return
            clean = sname.removeprefix("r#")
            if clean and clean[0].isupper() and clean not in _SKIP_CALL_NAMES and clean not in _STD_SKIP_TYPES:
                self.parsed.struct_literals.append({
                    "line": ln,
                    "struct_name": clean,
                    "caller": owner_name,
                    "enclosing": enclosing_hdr or "",
                    "is_test": is_test,
                })

        def _bind_pat(pat_node: tree_sitter.Node | None, val_info: tuple[str | None, str | None], bounds: list[str] | None = None) -> None:
            if pat_node is None:
                return
            ident = _extract_pattern_ident(pat_node, self.source_bytes)
            if ident and ident != "_":
                if val_info[0] or val_info[1]:
                    scopes[-1][ident] = val_info
                if bounds:
                    bound_scopes[-1][ident] = list(bounds)
                return
            if pat_node.type == "tuple_struct_pattern":
                # Match Some(x) / Ok(x) when scrutinee carries monad payload
                t_node = pat_node.child_by_field_name("type")
                t_txt = _extract_type_leaf(t_node, self.source_bytes) if t_node else ""
                if t_txt in ("Some", "Ok") and val_info[1]:
                    inner = next((c for c in pat_node.children if c.is_named and c != t_node), None)
                    inner_id = _extract_pattern_ident(inner, self.source_bytes)
                    if inner_id and inner_id != "_":
                        scopes[-1][inner_id] = (val_info[1], None)

        def _scan_token_tree(tt: tree_sitter.Node) -> None:
            ch = tt.children
            n = len(ch)
            i = 0
            while i < n:
                c = ch[i]
                ct = c.type
                if ct == "token_tree":
                    _scan_token_tree(c)
                elif ct in ("identifier", "type_identifier"):
                    txt = _node_text(self.source_bytes, c)
                    _add_type(txt)
                    nxt_i = i + 1
                    if nxt_i + 1 < n and ch[nxt_i].type == "::" and ch[nxt_i + 1].type == "<":
                        ang_d = 0
                        k = nxt_i + 1
                        while k < n:
                            kt = ch[k].type
                            if kt == "<":
                                ang_d += 1
                            elif kt == ">":
                                ang_d -= 1
                                if ang_d == 0:
                                    nxt_i = k + 1
                                    break
                            k += 1
                    nxt = ch[nxt_i] if nxt_i < n else None
                    if nxt is not None and nxt.type == "token_tree":
                        nxt_txt = _node_text(self.source_bytes, nxt)
                        if nxt_txt.startswith("("):
                            c_line = self._row_to_line(c.start_point.row)
                            if i >= 2 and ch[i - 1].type == "::" and ch[i - 2].type in ("identifier", "type_identifier"):
                                ow_txt = _node_text(self.source_bytes, ch[i - 2]).removeprefix("r#")
                                ow_res = (self._current_owner_type if ow_txt == "Self" else ow_txt) or ow_txt
                                qname = f"{ow_res}::{txt}"
                                _add_callee(qname)
                                if call_sites_out is not None and ow_res[:1].isupper():
                                    call_sites_out.append({
                                        "callee": qname,
                                        "qualified_callee": qname,
                                        "call_line": c_line,
                                        "is_method_call": False,
                                        "receiver_type": ow_res,
                                        "receiver_trait": None,
                                        "receiver_field": None,
                                        "receiver_origin": None,
                                        "receiver_bounds": [],
                                        "resolution": "static_qualified",
                                    })
                            elif i >= 2 and ch[i - 1].type == "." and ch[i - 2].type in ("identifier", "self"):
                                _add_callee(txt)
                                rt, _rp, rb = self._infer_expr_type(ch[i - 2], scopes, bound_scopes)
                                if call_sites_out is not None:
                                    edge_i: dict[str, Any] = {
                                        "callee": txt,
                                        "qualified_callee": txt,
                                        "call_line": c_line,
                                        "is_method_call": True,
                                        "receiver_type": None,
                                        "receiver_trait": None,
                                        "receiver_field": None,
                                        "receiver_origin": None,
                                        "receiver_bounds": [],
                                        "resolution": "untyped",
                                    }
                                    if rt and not rt.startswith("__"):
                                        edge_i["receiver_type"] = rt
                                        edge_i["qualified_callee"] = f"{rt}::{txt}"
                                        edge_i["resolution"] = "typed_receiver"
                                    elif rb:
                                        edge_i["receiver_bounds"] = rb
                                        edge_i["qualified_callee"] = f"{rb[0]}::{txt}"
                                        edge_i["resolution"] = "bounded_generic"
                                    call_sites_out.append(edge_i)
                            else:
                                _add_callee(txt)
                        elif nxt_txt.startswith("{") and txt[:1].isupper():
                            _record_struct_literal(txt, self._row_to_line(c.start_point.row))
                    elif nxt is not None and nxt.type == "!" and nxt_i + 1 < n and ch[nxt_i + 1].type == "token_tree":
                        _add_callee(txt)
                i += 1

        def _visit(cur: tree_sitter.Node, depth: int = 0) -> None:
            if depth > 250:
                return
            ct = cur.type
            if ct == "macro_invocation":
                _add_callee(_extract_macro_target_name(cur.child_by_field_name("macro"), self.source_bytes))
                for mch in cur.children:
                    if mch.type == "token_tree":
                        _scan_token_tree(mch)
                return
            if ct == "block" and depth > 0:
                scopes.append({})
                bound_scopes.append({})
                try:
                    for ch in cur.children:
                        _visit(ch, depth + 1)
                finally:
                    scopes.pop()
                    bound_scopes.pop()
                return
            if ct == "let_declaration":
                val_node = cur.child_by_field_name("value")
                typ_node = cur.child_by_field_name("type")
                pat_node = cur.child_by_field_name("pattern")
                if pat_node is not None:
                    _visit(pat_node, depth + 1)
                if typ_node is not None:
                    _visit(typ_node, depth + 1)
                if val_node is not None:
                    _visit(val_node, depth + 1)
                v_typ, v_pay, v_bounds = (None, None, [])
                if typ_node is not None:
                    v_typ, v_pay = _unwrap_type_info(typ_node, self.source_bytes, self_type=self._current_owner_type)
                    _collect_type_refs(typ_node, self.source_bytes, body_types, seen_types)
                elif val_node is not None:
                    v_typ, v_pay, v_bounds = self._infer_expr_type(val_node, scopes, bound_scopes)
                _bind_pat(pat_node, (v_typ, v_pay), v_bounds)
                return
            if ct in ("if_expression", "while_expression"):
                cond = cur.child_by_field_name("condition")
                if cond is not None and cond.type == "let_condition":
                    l_val = cond.child_by_field_name("value")
                    l_pat = cond.child_by_field_name("pattern")
                    if l_pat is not None:
                        _visit(l_pat, depth + 1)
                    if l_val is not None:
                        _visit(l_val, depth + 1)
                    vt, vp, vb = self._infer_expr_type(l_val, scopes, bound_scopes)
                    for ch in cur.children:
                        if ch is cond:
                            continue
                        if ch.type == "block":
                            scopes.append({})
                            bound_scopes.append({})
                            try:
                                _bind_pat(l_pat, (vt, vp), vb)
                                for bch in ch.children:
                                    _visit(bch, depth + 2)
                            finally:
                                scopes.pop()
                                bound_scopes.pop()
                        else:
                            _visit(ch, depth + 1)
                    return
            if ct == "for_expression":
                val_n = cur.child_by_field_name("value")
                pat_n = cur.child_by_field_name("pattern")
                body_n = cur.child_by_field_name("body")
                if pat_n is not None:
                    _visit(pat_n, depth + 1)
                if val_n is not None:
                    _visit(val_n, depth + 1)
                vt, vp, _vb = self._infer_expr_type(val_n, scopes, bound_scopes)
                if body_n is not None:
                    scopes.append({})
                    bound_scopes.append({})
                    try:
                        if vp:
                            _bind_pat(pat_n, (vp, None))
                        for bch in body_n.children:
                            _visit(bch, depth + 2)
                    finally:
                        scopes.pop()
                        bound_scopes.pop()
                return
            if ct == "closure_expression":
                params_n = cur.child_by_field_name("parameters")
                body_n = cur.child_by_field_name("body")
                if params_n is not None:
                    _visit(params_n, depth + 1)
                scopes.append({})
                bound_scopes.append({})
                try:
                    if params_n is not None:
                        for pch in params_n.children:
                            if pch.type == "parameter":
                                pn = _extract_pattern_ident(pch.child_by_field_name("pattern"), self.source_bytes)
                                pt, pp = _unwrap_type_info(
                                    pch.child_by_field_name("type"), self.source_bytes, self_type=self._current_owner_type
                                )
                                if pn and (pt or pp):
                                    scopes[-1][pn] = (pt, pp)
                    if body_n is not None:
                        _visit(body_n, depth + 1)
                finally:
                    scopes.pop()
                    bound_scopes.pop()
                return
            if ct == "call_expression":
                clean_ce, cinfo = self._extract_call_site_info(cur, scopes, bound_scopes)
                if clean_ce:
                    _add_callee(clean_ce)
                if cinfo is not None and call_sites_out is not None:
                    call_sites_out.append(cinfo)
            elif ct == "match_expression":
                match_nodes.append(cur)
                scr_n = cur.child_by_field_name("value")
                m_body = cur.child_by_field_name("body")
                if scr_n is not None:
                    _visit(scr_n, depth + 1)
                st, sp, _sb = self._infer_expr_type(scr_n, scopes, bound_scopes)
                if m_body is not None:
                    for arm in m_body.children:
                        if arm.type != "match_arm":
                            continue
                        arm_pat = arm.child_by_field_name("pattern")
                        scopes.append({})
                        bound_scopes.append({})
                        try:
                            if sp and arm_pat is not None:
                                for pr in arm_pat.children:
                                    if pr.is_named:
                                        _bind_pat(pr, (st, sp))
                            for ach in arm.children:
                                _visit(ach, depth + 2)
                        finally:
                            scopes.pop()
                            bound_scopes.pop()
                return
            elif ct == "struct_expression":
                _record_struct_literal(
                    _extract_type_leaf(cur.child_by_field_name("name"), self.source_bytes),
                    self._row_to_line(cur.start_point.row),
                )
            elif ct == "struct_pattern":
                _record_struct_literal(
                    _extract_type_leaf(cur.child_by_field_name("type"), self.source_bytes),
                    self._row_to_line(cur.start_point.row),
                )
            elif ct in ("type_identifier", "identifier"):
                _add_type(_node_text(self.source_bytes, cur))

            for ch in cur.children:
                _visit(ch, depth + 1)

        _visit(body_node, 0)

        type_refs = list(dict.fromkeys(sig_types + body_types))
        for m_node in match_nodes:
            ms = _analyze_match_expression(
                m_node,
                self.source_bytes,
                owner_name,
                owner_line,
                self.rel_path,
                is_test,
                type_refs,
                line_offset=self._line_offset,
            )
            if ms is not None:
                self.parsed.match_sites.append(ms)
        return callees, type_refs, match_nodes

    def _handle_function(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        enclosing_hdr: str | None,
        pending_attrs: list[str],
        pending_is_test: bool,
        in_test_scope: bool,
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        fn_name = _node_text(self.source_bytes, name_node)
        vis = _extract_visibility(node, self.source_bytes)
        line = self._row_to_line(node.start_point.row)
        end_line = self._row_to_line(node.end_point.row)
        mod_str = "::".join(mod_stack)

        is_const = False
        for ch in node.children:
            if ch.type == "function_modifiers":
                is_const = any(m.type == "const" for m in ch.children)
                break

        sig_types: list[str] = []
        seen_sig_types: set[str] = set()
        for field_name in ("type_parameters", "parameters", "return_type"):
            _collect_type_refs(node.child_by_field_name(field_name), self.source_bytes, sig_types, seen_sig_types)
        for ch in node.children:
            if ch.type == "where_clause":
                _collect_type_refs(ch, self.source_bytes, sig_types, seen_sig_types)

        owner_type, owner_trait = self._extract_fn_owner()
        sig_meta = _extract_fn_signature_meta(
            node, self.source_bytes, owner_type=owner_type, inherited_bounds=self._current_impl_bounds
        )
        ret_leaf = sig_meta["return_type_leaf"]
        ret_payload = sig_meta["return_payload_type"]
        if ret_leaf:
            self._local_fn_returns[(owner_type, fn_name.removeprefix("r#"))] = (ret_leaf, ret_payload)

        body = node.child_by_field_name("body") if node.type == "function_item" else None
        if body is not None:
            sig_text = _norm_bytes(self.source_bytes, node.start_byte, body.start_byte, 360)
            is_fn_test = pending_is_test or (fn_name.startswith("test_") and in_test_scope)
            has_test_attr = any(_RUNNABLE_TEST_ATTR_RE.match(a) for a in pending_attrs)

            generic_bounds = sig_meta["generic_bounds"]
            init_env: dict[str, tuple[str | None, str | None]] = {}
            init_bounds: dict[str, list[str]] = {}
            if owner_type:
                init_env["self"] = (owner_type, None)
            elif owner_trait:
                init_env["self"] = (f"__trait__:{owner_trait}", None)
            for p_name, p_typ in sig_meta["param_types"].items():
                p_pay = sig_meta["param_payloads"].get(p_name)
                if p_typ in generic_bounds:
                    init_bounds[p_name] = list(generic_bounds[p_typ])
                    if p_pay:
                        init_env[p_name] = (None, p_pay)
                else:
                    init_env[p_name] = (p_typ, p_pay)

            call_sites: list[dict[str, Any]] = []
            callees, type_refs, _matches = self._extract_body_facts(
                body,
                fn_name,
                line,
                enclosing_hdr,
                is_fn_test,
                sig_types,
                initial_env=init_env,
                initial_bounds=init_bounds,
                call_sites_out=call_sites,
            )
            qualified_callees: list[str] = []
            seen_q: set[str] = set()
            for cs in call_sites:
                qc = str(cs.get("qualified_callee") or cs.get("callee") or "")
                if qc and qc not in seen_q:
                    seen_q.add(qc)
                    qualified_callees.append(qc)
            body_open_offset = self._byte_to_char_offset(self._byte_offset + body.start_byte)
            fn_entry: dict[str, Any] = {
                "path": self.rel_path,
                "line": line,
                "end_line": end_line,
                "kind": "fn",
                "name": fn_name,
                "vis": vis,
                "module_path": mod_str,
                "context": sig_text,
                "has_body": True,
                "is_const": is_const,
                "body_open_offset": body_open_offset,
                "is_test": is_fn_test,
                "has_test_attr": has_test_attr,
                "callees": callees,
                "type_refs": type_refs,
            }
            if qualified_callees:
                fn_entry["qualified_callees"] = qualified_callees
            if owner_type:
                fn_entry["owner_type"] = owner_type
            if owner_trait:
                fn_entry["owner_trait"] = owner_trait
            if sig_meta["param_types"]:
                fn_entry["param_types"] = sig_meta["param_types"]
            if ret_leaf:
                fn_entry["return_type_leaf"] = ret_leaf
            if ret_payload:
                fn_entry["return_payload_type"] = ret_payload
            non_empty_bounds = {k: v for k, v in generic_bounds.items() if v}
            if non_empty_bounds:
                fn_entry["generic_bounds"] = non_empty_bounds
            if enclosing_hdr:
                fn_entry["enclosing"] = enclosing_hdr
            if pending_attrs:
                fn_entry["attrs"] = list(pending_attrs)
            self.parsed.items.append(fn_entry)

            caller_id = f"{self.rel_path}:{line}:{fn_name}"
            seen_edges: set[tuple[str, str, str, str, str]] = set()
            for cs in call_sites:
                ekey = (
                    cs["callee"],
                    str(cs.get("receiver_type") or ""),
                    str(cs.get("receiver_trait") or ""),
                    str(cs.get("receiver_field") or ""),
                    str(cs.get("receiver_origin") or ""),
                )
                if ekey in seen_edges:
                    continue
                seen_edges.add(ekey)
                self.parsed.call_edges.append({
                    "caller_id": caller_id,
                    "caller": fn_name,
                    "caller_path": self.rel_path,
                    "caller_line": line,
                    "caller_enclosing": enclosing_hdr,
                    "caller_owner_type": owner_type,
                    "caller_owner_trait": owner_trait,
                    "callee": cs["callee"],
                    "qualified_callee": cs["qualified_callee"],
                    "call_line": cs["call_line"],
                    "is_method_call": cs["is_method_call"],
                    "receiver_type": cs["receiver_type"],
                    "receiver_trait": cs["receiver_trait"],
                    "receiver_field": cs["receiver_field"],
                    "receiver_origin": cs["receiver_origin"],
                    "receiver_bounds": cs["receiver_bounds"],
                    "resolution": cs["resolution"],
                    "is_test": is_fn_test,
                })
            # Also include token-tree macro callees that bypassed call_expression
            recorded_ce = {cs["callee"] for cs in call_sites}
            for ce in callees:
                if ce in recorded_ce:
                    continue
                self.parsed.call_edges.append({
                    "caller_id": caller_id,
                    "caller": fn_name,
                    "caller_path": self.rel_path,
                    "caller_line": line,
                    "caller_enclosing": enclosing_hdr,
                    "caller_owner_type": owner_type,
                    "caller_owner_trait": owner_trait,
                    "callee": ce,
                    "qualified_callee": ce,
                    "call_line": line,
                    "is_method_call": False,
                    "receiver_type": None,
                    "receiver_trait": None,
                    "receiver_field": None,
                    "receiver_origin": None,
                    "receiver_bounds": [],
                    "resolution": "untyped",
                    "is_test": is_fn_test,
                })
            return

        sig_text = _norm_bytes(self.source_bytes, node.start_byte, node.end_byte, 360).rstrip(";").rstrip()
        fn_entry = {
            "path": self.rel_path,
            "line": line,
            "end_line": end_line,
            "kind": "fn",
            "name": fn_name,
            "vis": vis,
            "module_path": mod_str,
            "context": sig_text,
            "has_body": False,
            "is_const": is_const,
            "is_test": pending_is_test,
        }
        if sig_types:
            fn_entry["type_refs"] = sig_types
        if owner_type:
            fn_entry["owner_type"] = owner_type
        if owner_trait:
            fn_entry["owner_trait"] = owner_trait
        if sig_meta["param_types"]:
            fn_entry["param_types"] = sig_meta["param_types"]
        if ret_leaf:
            fn_entry["return_type_leaf"] = ret_leaf
        if ret_payload:
            fn_entry["return_payload_type"] = ret_payload
        non_empty_bounds = {k: v for k, v in sig_meta["generic_bounds"].items() if v}
        if non_empty_bounds:
            fn_entry["generic_bounds"] = non_empty_bounds
        if enclosing_hdr:
            fn_entry["enclosing"] = enclosing_hdr
        if pending_attrs:
            fn_entry["attrs"] = list(pending_attrs)
        self.parsed.items.append(fn_entry)

    def _extract_struct_fields(
        self,
        body: tree_sitter.Node,
    ) -> tuple[list[str], list[str]]:
        fields: list[str] = []
        type_refs: list[str] = []
        seen_refs: set[str] = set()
        if body.type == "field_declaration_list":
            for ch in body.children:
                if ch.type != "field_declaration":
                    continue
                if len(fields) < _CFG.ckg.max_comma_items:
                    vis_c = next((c for c in ch.children if c.type == "visibility_modifier"), None)
                    name_c = ch.child_by_field_name("name")
                    start_b = vis_c.start_byte if vis_c is not None else (name_c.start_byte if name_c is not None else ch.start_byte)
                    txt = _norm_bytes(self.source_bytes, start_b, ch.end_byte, _CFG.ckg.comma_item_limit)
                    if txt:
                        fields.append(txt)
                _collect_type_refs(ch.child_by_field_name("type"), self.source_bytes, type_refs, seen_refs)
        elif body.type == "ordered_field_declaration_list":
            tuple_items: list[str] = []
            seg_nodes: list[tree_sitter.Node] = []
            for ch in body.children:
                if ch.type in ("(", ")", "attribute_item", "line_comment", "block_comment"):
                    continue
                if ch.type == ",":
                    if seg_nodes:
                        txt = _norm_bytes(self.source_bytes, seg_nodes[0].start_byte, seg_nodes[-1].end_byte, 70)
                        if txt and len(tuple_items) < _CFG.ckg.max_comma_items:
                            tuple_items.append(txt)
                        for sn in seg_nodes:
                            _collect_type_refs(sn, self.source_bytes, type_refs, seen_refs)
                        seg_nodes = []
                    continue
                seg_nodes.append(ch)
            if seg_nodes:
                txt = _norm_bytes(self.source_bytes, seg_nodes[0].start_byte, seg_nodes[-1].end_byte, 70)
                if txt and len(tuple_items) < _CFG.ckg.max_comma_items:
                    tuple_items.append(txt)
                for sn in seg_nodes:
                    _collect_type_refs(sn, self.source_bytes, type_refs, seen_refs)
            if tuple_items:
                fields = [f"({', '.join(tuple_items)})"]
        return fields, type_refs

    def _extract_struct_field_types(self, body: tree_sitter.Node) -> tuple[dict[str, str], dict[str, str]]:
        """Map named struct fields to unwrapped `(principal_type, payload_type)`."""
        ftypes: dict[str, str] = {}
        fpayloads: dict[str, str] = {}
        if body.type == "field_declaration_list":
            for ch in body.children:
                if ch.type != "field_declaration":
                    continue
                name_c = ch.child_by_field_name("name")
                type_c = ch.child_by_field_name("type")
                if name_c is None or type_c is None:
                    continue
                fname = _node_text(self.source_bytes, name_c).removeprefix("r#")
                ft, fp = _unwrap_type_info(type_c, self.source_bytes)
                if fname and ft:
                    ftypes[fname] = ft
                if fname and fp:
                    fpayloads[fname] = fp
        return ftypes, fpayloads

    def _extract_enum_body(
        self,
        body: tree_sitter.Node,
    ) -> tuple[list[str], list[str], list[str]]:
        variants: list[str] = []
        variant_sigs: list[str] = []
        type_refs: list[str] = []
        seen_refs: set[str] = set()
        for ch in body.children:
            if ch.type != "enum_variant":
                continue
            v_name_node = ch.child_by_field_name("name")
            if v_name_node is None:
                continue
            v_name = _node_text(self.source_bytes, v_name_node).removeprefix("r#")
            if v_name and v_name not in variants:
                variants.append(v_name)
            if len(variant_sigs) < _CFG.ckg.max_comma_items:
                txt = _norm_bytes(self.source_bytes, v_name_node.start_byte, ch.end_byte, 85)
                if txt:
                    variant_sigs.append(txt)
            v_body = ch.child_by_field_name("body")
            if v_body is not None:
                _collect_type_refs(v_body, self.source_bytes, type_refs, seen_refs)
        return variants, variant_sigs, type_refs

    def _handle_nominal_or_value(
        self,
        node: tree_sitter.Node,
        mod_stack: list[str],
        enclosing_hdr: str | None,
        pending_attrs: list[str],
        pending_is_test: bool,
    ) -> None:
        ntype = node.type
        kind_map = {
            "struct_item": "struct",
            "enum_item": "enum",
            "union_item": "union",
            "type_item": "type",
            "associated_type": "type",
            "const_item": "const",
            "static_item": "static",
        }
        item_kind = kind_map[ntype]
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        item_name = _node_text(self.source_bytes, name_node)
        vis = _extract_visibility(node, self.source_bytes)
        line = self._row_to_line(node.start_point.row)
        end_line = self._row_to_line(node.end_point.row)
        mod_str = "::".join(mod_stack)

        body = node.child_by_field_name("body")
        is_brace_body = body is not None and body.type in ("field_declaration_list", "enum_variant_list")
        sig_end = body.start_byte if is_brace_body else node.end_byte
        item_entry: dict[str, Any] = {
            "path": self.rel_path,
            "line": line,
            "end_line": end_line,
            "kind": item_kind,
            "name": item_name,
            "vis": vis,
            "module_path": mod_str,
            "context": _norm_bytes(self.source_bytes, node.start_byte, sig_end, 220),
            "is_test": pending_is_test,
        }
        if enclosing_hdr:
            item_entry["enclosing"] = enclosing_hdr
        if pending_attrs:
            item_entry["attrs"] = list(pending_attrs)

        if item_kind == "enum" and body is not None:
            variants, variant_sigs, v_types = self._extract_enum_body(body)
            if variants:
                item_entry["variants"] = variants
            if variant_sigs:
                item_entry["variant_sigs"] = variant_sigs
            if v_types:
                item_entry["type_refs"] = v_types
        elif item_kind in ("struct", "union") and body is not None:
            fields, f_types = self._extract_struct_fields(body)
            field_types, field_payloads = self._extract_struct_field_types(body)
            if fields:
                item_entry["fields"] = fields
            if field_types:
                item_entry["field_types"] = field_types
                self._local_struct_fields[item_name.removeprefix("r#")] = field_types
            if field_payloads:
                item_entry["field_payloads"] = field_payloads
                self._local_struct_payloads[item_name.removeprefix("r#")] = field_payloads
            if f_types:
                item_entry["type_refs"] = f_types
        elif item_kind == "type":
            alias_types: list[str] = []
            seen_a: set[str] = set()
            rhs_type = node.child_by_field_name("type")
            _collect_type_refs(rhs_type, self.source_bytes, alias_types, seen_a)
            alias_target, _alias_payload = _unwrap_type_info(rhs_type, self.source_bytes)
            if alias_target:
                item_entry["alias_target"] = alias_target
            if alias_types:
                item_entry["type_refs"] = alias_types
        elif item_kind in ("const", "static"):
            val_types: list[str] = []
            seen_v: set[str] = set()
            _collect_type_refs(node.child_by_field_name("type"), self.source_bytes, val_types, seen_v)
            val_node = node.child_by_field_name("value")
            if val_node is not None:
                _, val_types, _ = self._extract_body_facts(
                    val_node, item_name, line, enclosing_hdr, pending_is_test, val_types
                )
            if val_types:
                item_entry["type_refs"] = val_types

        self.parsed.items.append(item_entry)

        if item_kind in ("struct", "enum"):
            for attr in pending_attrs:
                if attr.startswith("derive(") and attr.endswith(")"):
                    for d_tr in attr[7:-1].split(","):
                        d_clean = d_tr.strip().split("::")[-1]
                        if d_clean:
                            self.parsed.impl_blocks.append({
                                "path": self.rel_path,
                                "line": line,
                                "end_line": line,
                                "header": f"#[derive({d_clean})] for {item_name}",
                                "trait": d_clean,
                                "for_type": item_name,
                                "module_path": mod_str,
                                "is_test": pending_is_test,
                            })


def parse_rust_file(source: str, rel_path: str) -> ParsedRustFile:
    """Parse a Rust source file using tree-sitter-rust into items, impls, re-exports, match sites, and call edges."""
    return TreeSitterRustParser(source, rel_path).parse()
