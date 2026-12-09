"""Shared leaf orchestration helpers, domain exceptions, schemas, and path/diff utilities."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Iterable

from pydantic import BaseModel, BeforeValidator, Field


def load_locate_module(rel_path: str) -> Any:
    """Load an internal dsh-impr module using the cached loader, bootstrapping if needed."""
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_hooks = load_locate_module("orchestration/facade_hooks.py")
_config_mod = load_locate_module("config.py")
ORCHESTRATION_CFG = _config_mod.DEFAULT_CONFIG.orchestration
_coerce_json_list = load_locate_module("repair_candidates.py").coerce_json_list


class _StageBudgetReached(Exception):
    def __init__(self, role: str, used: int, cap: int):
        super().__init__(f"Stage '{role}' reached its budget cap ({used}/{cap})")
        self.role = role
        self.used = used
        self.cap = cap


class _StageReserveReached(Exception):
    def __init__(self, role: str, remaining: int, reserve: int):
        super().__init__(f"Global API reserve reached during '{role}' (remaining={remaining}, reserve={reserve})")
        self.role = role
        self.remaining = remaining
        self.reserve = reserve


class _AutoEscalate(Exception):
    def __init__(self, reason: str, detail: dict[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


class ChainNode(BaseModel):
    path: str = Field(description="Repo-relative path")
    symbol: str = Field(default="", description="Symbol name")
    line_start: int = Field(default=1)
    line_end: int = Field(default=1)
    vis: str = Field(default="unknown", description="pub|pub(crate)|private")
    role: str = Field(default="candidate", description="entry_or_symptom|intermediate|root_candidate")
    evidence: str = Field(default="", description="Code or test evidence")


class FaultChain(BaseModel):
    chain_id: str = Field(default="C1")
    hypothesis: str = Field(description="Root-cause explanation")
    nodes: Annotated[list[ChainNode], BeforeValidator(_coerce_json_list)] = Field(default_factory=list)


class EditStep(BaseModel):
    file: str = Field(description="Repo-relative path")
    symbol: str = Field(default="", description="Target symbol")
    line_range: str = Field(default="")
    action: str = Field(default="modify", description="modify|add|preserve")
    description: str = Field(description="Change required")
    rationale: str = Field(default="")


_TRIVIAL_BACKTICKS = frozenset({
    "true", "false", "none", "some", "ok", "err", "self", "mut", "pub", "fn",
    "struct", "enum", "trait", "impl", "use", "mod", "crate", "super", "let",
    "cargo", "rustc", "rust", "test", "tests", "lib", "main", "src", "str",
    "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
    "f32", "f64", "bool", "char", "vec", "string", "option", "result",
    "apt", "brew", "pip", "npm", "yum", "dnf", "pacman", "snap", "choco", "scoop", "winget",
})


def normalize_rel_path(path: Any) -> str:
    """Normalize a path-like value to POSIX repo-relative form."""
    return str(path or "").replace("\\", "/").lstrip("./")


def norm_locate_node(raw: Any) -> str:
    return str(raw or "").strip().replace("\\", "/")


def is_non_prod_path(rel_path: Any) -> bool:
    norm = normalize_rel_path(rel_path)
    return (
        norm.startswith(("tests/", "benches/", "examples/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or "/examples/" in norm
    )


def is_shared_lib_path(rel_path: Any) -> bool:
    norm = normalize_rel_path(rel_path)
    return (
        norm.endswith(".rs")
        and not is_non_prod_path(norm)
        and (norm.endswith("lib.rs") or ("/src/bin/" not in norm and not norm.startswith("src/bin/")))
    )


def is_documentation_path(path: str) -> bool:
    name = Path(path).name.lower()
    return name.startswith(("readme", "changelog", "history", "news", "contributing")) or name in {
        "license", "copying", "notice",
    } or Path(path).suffix.lower() in {".md", ".markdown", ".rst", ".txt"}


def is_preexisting_test_path(path: str) -> bool:
    normalized = str(path or "").replace("\\", "/").lower()
    name = Path(normalized).name
    return (
        normalized.startswith("tests/")
        or "/tests/" in normalized
        or name == "tests.rs"
        or name.endswith("_test.rs")
        or name.endswith((".snap", ".snap.new"))
        or "/snapshots/" in normalized
    )


def rust_line_is_non_substantive(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return stripped.startswith(("//", "/*", "*", "*/", "#[doc", "#![doc", "#[cfg(test)]", "#[test]"))


def normalize_api_symbol(raw: Any) -> str:
    """Normalize API/signature text (e.g. `pub fn Sender::len(&self) -> usize`) to `Sender::len`."""
    txt = str(raw or "").strip().strip("`").strip()
    if not txt:
        return ""
    head = re.sub(r"\s*->.*$", "", txt).strip()
    head = re.sub(r"\([^()]*\)\s*$", "", head).strip()
    head = re.sub(r"\(.*$", "", head).strip()
    head = re.sub(r"::<[^>]*>|<[^>]*>", "", head).strip()
    head = re.sub(
        r"^(?:(?:pub(?:\([^)]*\))?)\s+)?(?:(?:async|unsafe|const|default|extern(?:\s+\"[^\"]*\")?)\s+)*(?:fn|struct|enum|trait|type|const|static|macro)\s+",
        "",
        head,
    ).strip()
    if "/" in head and " " not in head:
        head = head.rsplit("/", 1)[-1].strip()
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*$", head):
        return head
    return ""


def read_overlaps_cached(cached: dict[str, Any], path: str, start: Any, end: Any) -> bool:
    """True when a line-range read overlaps an already cached excerpt of the same file."""
    if start is None and end is None:
        return False
    s, e = int(start or 1), int(end or 10**9)
    for key in cached:
        key_path, _, rng = str(key).partition(":")
        lo, _, hi = rng.partition("-")
        if key_path == path and lo.isdigit() and hi.isdigit() and int(lo) <= e and s <= int(hi):
            return True
    return False


def client_calls_made(client: Any) -> int:
    val = getattr(client, "stage_calls_made", None)
    if not isinstance(val, int) or isinstance(val, bool):
        val = getattr(client, "calls_made", None)
    return val if isinstance(val, int) and not isinstance(val, bool) else 0


def client_remaining_calls(client: Any) -> int | None:
    val = getattr(client, "remaining_calls", None)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def compact_text(value: Any, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def extract_selected_source_paths(state: Any) -> list[Path]:
    return list(state.changed_paths())


def call_extract_selected(state: Any) -> list[Path]:
    return _hooks.call_hook("_extract_selected_source_paths", extract_selected_source_paths, state)


def find_enclosing_manifest(root: Path, rel_path: str | Path) -> Path | None:
    """Walk upward from `root / rel_path` to locate the enclosing `Cargo.toml`."""
    cur = (root / rel_path).parent
    while cur != root.parent:
        mf = cur / "Cargo.toml"
        if mf.is_file():
            return mf.resolve()
        cur = cur.parent
    return None


def find_cargo_manifests_for_paths(root: Path, rel_paths: Iterable[str | Path]) -> list[Path]:
    """Return unique resolved enclosing `Cargo.toml` paths for `rel_paths` in first-seen order."""
    seen: list[Path] = []
    seen_set: set[Path] = set()
    for rel_f in rel_paths:
        mf = find_enclosing_manifest(root, rel_f)
        if mf is not None and mf not in seen_set:
            seen_set.add(mf)
            seen.append(mf)
    return seen


def patch_file_changes(patch_text: str) -> dict[str, dict[str, Any]]:
    """Parse changed lines from a unified diff without interpreting code tokens."""
    changes: dict[str, dict[str, Any]] = {}
    old_path = ""
    current = ""
    for line in (patch_text or "").splitlines():
        if line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
            continue
        if line.startswith("+++ "):
            new_path = line[4:].split("\t", 1)[0].strip()
            raw = new_path if new_path != "/dev/null" else old_path
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            current = raw
            changes.setdefault(current, {"added": [], "removed": [], "new": old_path == "/dev/null"})
            if current and new_path == "/dev/null":
                changes[current]["deleted"] = True
            continue
        if not current or line.startswith(("@@ ", "diff ", "index ", "new file ", "deleted file ", "old mode ", "new mode ", "Binary files")):
            if line.startswith("Binary files") and current:
                changes[current]["binary"] = True
            continue
        if line.startswith("+") and not line.startswith("+++"):
            changes[current]["added"].append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            changes[current]["removed"].append(line[1:])
    return changes


def patch_hunks(patch_text: str):
    """Yield `(path, old_start, old_count, has_added, has_removed, touched)` for each hunk."""
    current = ""
    old_path = ""
    hunk: tuple[str, int, int, bool, bool, tuple[tuple[str, int], ...]] | None = None
    old_line = 0

    def flush():
        nonlocal hunk
        if hunk is not None:
            yield hunk
        hunk = None

    for line in (patch_text or "").splitlines():
        if line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
            continue
        if line.startswith("+++ "):
            for item in flush():
                yield item
            new_path = line[4:].split("\t", 1)[0].strip()
            raw = new_path if new_path != "/dev/null" else old_path
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            current = raw
            continue
        if line.startswith("@@ "):
            for item in flush():
                yield item
            match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+", line)
            if match:
                old_line = int(match.group(1))
                hunk = (current, old_line, int(match.group(2) or "1"), False, False, ())
            continue
        if hunk is None:
            continue
        path, start, count, has_added, has_removed, touched = hunk
        if line.startswith("+") and not line.startswith("+++"):
            has_added = True
            gap = old_line - 1
            if ("gap", gap) not in touched:
                touched = touched + (("gap", gap),)
        elif line.startswith("-") and not line.startswith("---"):
            has_removed = True
            touched = touched + (("line", old_line),)
            old_line += 1
        elif line.startswith(" "):
            old_line += 1
        hunk = (path, start, count, has_added, has_removed, touched)
    for item in flush():
        yield item


def record_internal_warning(
    trace: Any,
    stage: str,
    exc: BaseException | str,
    *,
    blackboard: dict[str, Any] | None = None,
    detail: str = "",
) -> None:
    """Record a deduplicated non-fatal internal error without silently masking it."""
    msg = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
    sig = (stage, msg[:160])
    entry: dict[str, Any] = {"stage": stage, "error": msg[:240]}
    if detail:
        entry["detail"] = detail[:160]
    if blackboard is not None:
        seen = blackboard.setdefault("_warning_sigs", set())
        if isinstance(seen, set):
            if sig in seen:
                return
            seen.add(sig)
        warnings = blackboard.setdefault("_internal_warnings", [])
        if isinstance(warnings, list) and len(warnings) < 40:
            warnings.append(entry)
    if trace is not None and hasattr(trace, "record"):
        trace.record("internal_warning", **entry)
