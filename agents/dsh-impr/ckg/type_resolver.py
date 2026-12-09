"""Tier-1 workspace semantic contract index for nominal types, traits, aliases, fields, and dispatch matching."""

from __future__ import annotations

import re
import sys
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_clean_rust_type_name = _parser_mod._clean_rust_type_name
_PROC_MACRO_ATTR_RE = re.compile(r"^(proc_macro|proc_macro_derive|proc_macro_attribute)(?:\(([^)]*)\))?$")


def _extract_owner_and_trait_fallback(item: dict[str, Any]) -> tuple[str | None, str | None]:
    """Read `owner_type`/`owner_trait` from an item, with enclosing-header fallback for mocks."""
    owner_t = item.get("owner_type")
    owner_tr = item.get("owner_trait")
    if owner_t or owner_tr:
        return (
            _clean_rust_type_name(str(owner_t)) if owner_t else None,
            _clean_rust_type_name(str(owner_tr)) if owner_tr else None,
        )
    enc = str(item.get("enclosing") or "").strip()
    if not enc:
        return None, None
    if enc.startswith("trait "):
        rest = enc[len("trait "):].split("{", 1)[0].split(":", 1)[0].split("<", 1)[0].strip()
        return None, _clean_rust_type_name(rest) or None
    if " for " in enc:
        left, right = enc.split(" for ", 1)
        tr_raw = left.replace("impl", "", 1).strip()
        if tr_raw.startswith("<"):
            # Skip generic params `<'a, T>` before trait name
            depth = 0
            idx = 0
            for i, ch in enumerate(tr_raw):
                if ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                    if depth == 0:
                        idx = i + 1
                        break
            tr_raw = tr_raw[idx:].strip()
        ft_raw = right.split(" where ", 1)[0].split("{", 1)[0].strip()
        return _clean_rust_type_name(ft_raw) or None, _clean_rust_type_name(tr_raw) or None
    if enc.startswith("impl"):
        rest = enc.split(" where ", 1)[0].split("{", 1)[0].strip()
        ft_raw = rest[4:].strip()
        if ft_raw.startswith("<"):
            depth = 0
            idx = 0
            for i, ch in enumerate(ft_raw):
                if ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                    if depth == 0:
                        idx = i + 1
                        break
            ft_raw = ft_raw[idx:].strip()
        return _clean_rust_type_name(ft_raw) or None, None
    return None, None


class SemanticContractIndex:
    """Workspace-level nominal type, alias, field, trait-impl, proc-macro, and compiler-edge index."""

    def __init__(
        self,
        parsed_files: list[Any],
        compiler_edges: list[dict[str, Any]] | None = None,
    ):
        self.aliases: dict[str, str] = {}
        self.defined_types: set[str] = set()
        self.trait_decls: set[str] = set()
        self.field_types: dict[str, dict[str, str]] = {}
        self.type_traits: dict[str, set[str]] = {}
        self.inherent_methods: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.trait_impl_methods: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.fn_returns: dict[tuple[str | None, str], str] = {}
        self.proc_macros: dict[str, dict[str, Any]] = {}
        self.file_has_wildcard_import: dict[str, bool] = {}
        self.compiler_edges: list[dict[str, Any]] = list(compiler_edges or ())
        self._verified_callsites: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
        self._verified_targets: set[tuple[str, str]] = set()
        self._build(parsed_files)

    def _build(self, parsed_files: list[Any]) -> None:
        for pf in parsed_files:
            rel = str(getattr(pf, "rel_path", "") or "")
            if any(imp.get("exported_name") == "*" for imp in getattr(pf, "imports", ())):
                self.file_has_wildcard_import[rel] = True

            for ib in getattr(pf, "impl_blocks", ()):
                ft = _clean_rust_type_name(str(ib.get("for_type") or ""))
                tr = _clean_rust_type_name(str(ib.get("trait") or ""))
                if ft and tr:
                    self.type_traits.setdefault(ft, set()).add(tr)

            for it in getattr(pf, "items", ()):
                kind = it.get("kind")
                name = str(it.get("name") or "").removeprefix("r#")
                if not name:
                    continue
                if kind in ("struct", "enum", "union"):
                    clean_t = _clean_rust_type_name(name) or name
                    self.defined_types.add(clean_t)
                    ftypes = it.get("field_types") or {}
                    if isinstance(ftypes, dict) and ftypes:
                        bucket = self.field_types.setdefault(clean_t, {})
                        for fk, fv in ftypes.items():
                            if fk and fv:
                                bucket[str(fk)] = _clean_rust_type_name(str(fv)) or str(fv)
                elif kind == "trait":
                    self.trait_decls.add(_clean_rust_type_name(name) or name)
                elif kind == "type":
                    target = _clean_rust_type_name(str(it.get("alias_target") or ""))
                    if target and target != name and not it.get("enclosing"):
                        self.aliases[name] = target
                elif kind == "fn":
                    owner_t, owner_tr = _extract_owner_and_trait_fallback(it)
                    fn_leaf = name.split("::")[-1].removeprefix("r#")
                    if owner_t:
                        self.inherent_methods.setdefault((owner_t, fn_leaf), []).append(it)
                    if owner_tr:
                        self.trait_impl_methods.setdefault((owner_tr, fn_leaf), []).append(it)
                    ret_leaf = _clean_rust_type_name(str(it.get("return_type_leaf") or ""))
                    if ret_leaf:
                        self.fn_returns[(owner_t, fn_leaf)] = ret_leaf
                    for attr in it.get("attrs") or ():
                        m = _PROC_MACRO_ATTR_RE.match(str(attr).strip())
                        if not m:
                            continue
                        attr_kind, attr_arg = m.group(1), (m.group(2) or "").strip()
                        pm_entry = {
                            "kind": attr_kind,
                            "fn_name": fn_leaf,
                            "macro_name": attr_arg.split(",")[0].strip() if attr_kind == "proc_macro_derive" and attr_arg else fn_leaf,
                            "path": it.get("path", rel),
                            "line": int(it.get("line") or 0),
                            "context": it.get("context", ""),
                        }
                        self.proc_macros[fn_leaf] = pm_entry
                        if pm_entry["macro_name"] and pm_entry["macro_name"] != fn_leaf:
                            self.proc_macros[pm_entry["macro_name"]] = pm_entry

        for ce in self.compiler_edges:
            cpath = str(ce.get("caller_path") or "")
            cline = int(ce.get("call_line") or 0)
            callee = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
            if cpath and cline and callee:
                self._verified_callsites.setdefault((cpath, cline, callee), []).append(ce)
            tpath = str(ce.get("target_path") or "")
            if tpath and callee:
                self._verified_targets.add((tpath, callee))

    def resolve_alias(self, name: str | None, max_hops: int = 3) -> str:
        """Expand top-level type aliases up to `max_hops` safely."""
        cur = _clean_rust_type_name(str(name or ""))
        if not cur:
            return ""
        seen = {cur}
        for _ in range(max_hops):
            nxt = self.aliases.get(cur)
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    def resolve_field_type(self, owner_type: str | None, field_name: str) -> str:
        """Resolve `Owner.field` across workspace files and type aliases."""
        owner = self.resolve_alias(owner_type)
        if not owner or not field_name:
            return ""
        raw = self.field_types.get(owner, {}).get(field_name, "")
        return self.resolve_alias(raw) if raw else ""

    def resolve_edge_receiver(self, edge: dict[str, Any]) -> tuple[str | None, str | None, list[str]]:
        """Resolve `(receiver_type, receiver_trait, receiver_bounds)` cross-file for a call edge."""
        r_type = edge.get("receiver_type")
        r_trait = edge.get("receiver_trait")
        r_bounds = [self.resolve_alias(b) or str(b) for b in (edge.get("receiver_bounds") or ()) if b]

        if not r_type and edge.get("receiver_field"):
            rf = str(edge["receiver_field"])
            if "." in rf:
                owner, fld = rf.split(".", 1)
                resolved_f = self.resolve_field_type(owner, fld)
                if resolved_f:
                    r_type = resolved_f

        if not r_type and edge.get("receiver_origin"):
            ro = str(edge["receiver_origin"])
            if "::" in ro:
                orig_owner, orig_fn = ro.rsplit("::", 1)
                orig_owner_res = self.resolve_alias(orig_owner) or orig_owner
                r_type = self.fn_returns.get((orig_owner_res, orig_fn)) or self.fn_returns.get((orig_owner, orig_fn))
            else:
                r_type = self.fn_returns.get((None, ro))

        if r_type:
            r_type = self.resolve_alias(str(r_type)) or str(r_type)
        if r_trait:
            r_trait = _clean_rust_type_name(str(r_trait)) or str(r_trait)
        return (r_type or None), (r_trait or None), r_bounds

    def has_compiler_verified_match(self, edge: dict[str, Any], target_item: dict[str, Any]) -> bool:
        """Return True when a rustc diagnostic corroborated this caller->target link."""
        if not self.compiler_edges:
            return False
        tpath = str(target_item.get("path") or "")
        tname = str(target_item.get("name") or "").split("::")[-1].removeprefix("r#")
        cpath = str(edge.get("caller_path") or "")
        cline = int(edge.get("call_line") or 0)
        for ce in self._verified_callsites.get((cpath, cline, tname), ()):
            ce_tp = str(ce.get("target_path") or "")
            ce_owner = self.resolve_alias(ce.get("callee_owner"))
            tgt_owner, _ = _extract_owner_and_trait_fallback(target_item)
            tgt_owner_res = self.resolve_alias(tgt_owner)
            if (ce_tp and ce_tp == tpath) or (ce_owner and tgt_owner_res and ce_owner == tgt_owner_res):
                return True
        return False

    def classify_call_match(
        self,
        edge: dict[str, Any],
        target_item: dict[str, Any],
        *,
        semantic_enabled: bool = True,
    ) -> str:
        """Classify how cleanly a call edge dispatches to a candidate target item.

        Returns one of:
        `"compiler_verified"`, `"exact_owner"`, `"trait_dispatch"`,
        `"compatible_untyped"`, `"type_conflict"`.
        """
        if not semantic_enabled:
            return "compatible_untyped"
        if self.has_compiler_verified_match(edge, target_item):
            return "compiler_verified"

        target_owner, target_trait = _extract_owner_and_trait_fallback(target_item)
        target_owner = self.resolve_alias(target_owner) or None
        r_type, r_trait, r_bounds = self.resolve_edge_receiver(edge)
        resolution = str(edge.get("resolution") or "untyped")
        is_method = bool(edge.get("is_method_call"))
        callee_leaf = str(edge.get("callee") or "").split("::")[-1].removeprefix("r#")

        # 1. Free function target
        if target_owner is None and target_trait is None:
            if is_method:
                return "type_conflict"
            if (r_type or r_trait) and resolution != "module_qualified":
                return "type_conflict"
            return "compatible_untyped"

        # 2. Method or associated item on a concrete type (`impl Type` or `impl Trait for Type`)
        if target_owner is not None:
            if r_type:
                if r_type == target_owner:
                    if r_trait and target_trait and r_trait != target_trait:
                        return "type_conflict"
                    return "exact_owner"
                if r_type != "Self":
                    return "type_conflict"
            if r_trait:
                if target_trait == r_trait:
                    return "trait_dispatch"
                if target_trait:
                    return "type_conflict"
                if r_trait in self.type_traits.get(target_owner, ()):
                    return "trait_dispatch"
                return "compatible_untyped"
            if r_bounds:
                if target_trait and target_trait in r_bounds:
                    return "trait_dispatch"
                return "compatible_untyped"
            return "compatible_untyped"

        # 3. Trait method declaration (`trait Foo { fn bar(&self); }`)
        if target_trait is not None:
            if r_type:
                if target_trait in self.type_traits.get(r_type, ()):
                    return "trait_dispatch"
                if (r_type, callee_leaf) in self.inherent_methods and target_trait in self.trait_decls:
                    return "type_conflict"
                return "compatible_untyped"
            if r_trait:
                return "trait_dispatch" if r_trait == target_trait else "compatible_untyped"
            if r_bounds:
                return "trait_dispatch" if target_trait in r_bounds else "compatible_untyped"
        return "compatible_untyped"

    def query_type_capabilities(self, type_name: str) -> dict[str, Any]:
        """Return workspace-known trait capabilities (`Copy`, `Clone`, `Default`, `Deref`) for a type."""
        clean = _clean_rust_type_name(type_name)
        resolved = self.resolve_alias(clean) or clean
        traits = sorted(self.type_traits.get(resolved, set()))
        trait_set = set(traits)
        return {
            "type": clean,
            "resolved_type": resolved,
            "defined_in_workspace": resolved in self.defined_types,
            "traits": traits,
            "has_copy": "Copy" in trait_set,
            "has_clone": "Clone" in trait_set or "Copy" in trait_set,
            "has_default": "Default" in trait_set,
            "has_deref": "Deref" in trait_set,
        }
