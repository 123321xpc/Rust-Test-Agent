"""Dependency-closed repair scheduling; no extra model role or shell execution.

Units own disjoint files (overlaps and dependency cycles are joined). Evidence is
local to a unit and its declared prerequisites, never a replacement for final QA.
"""

import contextlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)


def _load_locate_module(rel_path: str):
    return _loader.load_locate_module(rel_path)


_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_cargo_support = _loader.load_locate_module("patching/cargo_support.py")
_coerce_json_list = _loader.load_locate_module("repair_candidates.py").coerce_json_list

_PATCH_CFG = _config_mod.DEFAULT_CONFIG.patching
_is_non_prod_or_lock_path = _cargo_support.is_non_prod_or_lock_path
_normalize_rel_path = _cargo_support.normalize_rel_path
_extract_primary_span_files = _cargo_support.extract_primary_span_files
_RS_TOML_FILE_REF_RE = _regex_mod.RS_TOML_FILE_REF_RE
_CARGO_TOOL_OUTPUT_BLOCK_RE = _regex_mod.CARGO_TOOL_OUTPUT_BLOCK_RE
_LIFETIME_ERROR_CODE_RE = _regex_mod.LIFETIME_ERROR_CODE_RE


class VerificationTarget(BaseModel):
    tool: Literal["cargo_check", "cargo_test"] = "cargo_check"
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments of the named Cargo tool, not a shell command")


class RepairUnitSpec(BaseModel):
    unit_id: str = Field(description="Stable short identifier, retained across replans for unchanged work")
    description: str
    edit_indices: Annotated[list[int], BeforeValidator(_coerce_json_list)] = Field(description="Zero-based indices into ordered_edits; group mutually dependent hunks")
    depends_on: Annotated[list[str], BeforeValidator(_coerce_json_list)] = Field(default_factory=list)
    verification: Annotated[list[VerificationTarget], BeforeValidator(_coerce_json_list)] = Field(default_factory=list, description="Targeted Cargo checks after this unit closes; defaults to affected manifests")
    expected_outcome: str = Field(default="", description="Expected compiler or test outcome when this unit closes")
    refutation_signals: Annotated[list[str], BeforeValidator(_coerce_json_list)] = Field(default_factory=list, description="Error codes or failure substrings that refute this unit's causal hypothesis")


class UnitBoundary(Exception):
    """Yield the long-running tool loop to the deterministic Coordinator."""


_CARGO_CHECK_KEYS = frozenset({
    "manifest_path", "package", "features", "all_features", "no_default_features",
    "target", "tests", "all_targets",
})
_CARGO_TEST_KEYS = frozenset({
    "manifest_path", "package", "test_target", "test_filter", "features",
    "all_features", "no_default_features", "target", "timeout", "lib",
    "bin_target", "tests", "no_run", "doc",
})


def _normalize_cargo_tool_arguments(tool_name: str, raw_args: Any) -> dict[str, Any]:
    """Normalize Suggester-supplied Cargo check/test arguments to tool schemas."""
    if not isinstance(raw_args, dict):
        return {}
    args = dict(raw_args)
    if tool_name == "cargo_test":
        for src_key, dst_key in (("test", "test_target"), ("bin", "bin_target"), ("filter", "test_filter")):
            if src_key in args and dst_key not in args:
                args[dst_key] = args.pop(src_key)
    if "features" in args:
        raw_feats = args["features"]
        if isinstance(raw_feats, str):
            args["features"] = [f.strip() for f in raw_feats.replace(",", " ").split() if f.strip()]
        elif isinstance(raw_feats, list):
            flat: list[str] = []
            for item in raw_feats:
                flat.extend(f.strip() for f in str(item).replace(",", " ").split() if f.strip())
            args["features"] = flat
        elif raw_feats is None:
            args.pop("features", None)
    allowed = _CARGO_CHECK_KEYS if tool_name == "cargo_check" else _CARGO_TEST_KEYS
    return {k: v for k, v in args.items() if k in allowed}


def _drop_placeholder_non_prod_units(units: list[dict]) -> list[dict]:
    """Drop non-production placeholder units when production repair units exist."""
    if not any(any(not _is_non_prod_or_lock_path(p) for p in u["paths"]) for u in units):
        return units
    dropped_ids: set[str] = set()
    kept_units: list[dict] = []
    for u in units:
        prod_paths = {p for p in u["paths"] if not _is_non_prod_or_lock_path(p)}
        if not prod_paths:
            dropped_ids |= u["members"]
            continue
        u["paths"] = prod_paths
        u["work"] = [e for e in u["work"] if not _is_non_prod_or_lock_path(str(e.get("file") or ""))]
        kept_units.append(u)
    if not kept_units:
        return units
    for u in kept_units:
        u["deps"] -= dropped_ids
    return kept_units


def _merge_overlapping_and_cyclic_units(units: list[dict]) -> list[dict]:
    """Join units that share files or lie on dependency cycles."""
    while True:
        owner = {member: i for i, u in enumerate(units) for member in u["members"]}
        edges = [{owner[d] for d in u["deps"]} - {i} for i, u in enumerate(units)]
        reach = [set(e) for e in edges]
        for _ in units:
            reach = [r | set().union(*(reach[j] for j in r)) for r in reach]
        join = next((
            (i, j) for i in range(len(units)) for j in range(i + 1, len(units))
            if (units[i]["paths"] & units[j]["paths"]) or (j in reach[i] and i in reach[j])
        ), None)
        if not join:
            break
        i, j = join
        other = units.pop(j)
        for key_name in ("members", "paths", "deps"):
            units[i][key_name] |= other[key_name]
        units[i]["work"].extend(other["work"])
        units[i]["verification"].extend(other["verification"])
        units[i]["refutation_signals"].extend(other.get("refutation_signals") or ())
        if other.get("expected_outcome") and other["expected_outcome"] not in units[i].get("expected_outcome", ""):
            units[i]["expected_outcome"] = "; ".join(
                x for x in (units[i].get("expected_outcome", ""), other["expected_outcome"]) if x
            )
        units[i]["description"] = f"{units[i]['description']} + {other['description']}"
    owner = {m: "+".join(sorted(u["members"])) for u in units for m in u["members"]}
    for u in units:
        u["unit_id"] = "+".join(sorted(u.pop("members")))
        u["depends_on"] = sorted({owner[d] for d in u.pop("deps")} - {u["unit_id"]})
        u["paths"] = sorted(u["paths"])
    return units


def normalize_units(plan: dict | None, fallback_paths: list[str]) -> list[dict]:
    plan = plan or {}
    edits = plan.get("ordered_edits") or []
    raw = plan.get("repair_units") or []
    explicit = bool(raw)
    if not raw:
        raw = [{"unit_id": "repair", "description": "Coherent direct/legacy repair", "edit_indices": list(range(len(edits)))}]
    units = []
    ids = [str(x.get("unit_id", "")).strip() for x in raw]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("repair_units must have unique non-empty unit_id values")
    covered = set()
    for item in raw:
        indices = item.get("edit_indices") or []
        if any(type(i) is not int or not 0 <= i < len(edits) for i in indices):
            raise ValueError("edit_indices must refer to zero-based ordered_edits indices")
        covered.update(indices)
        deps = set(item.get("depends_on") or [])
        if deps - set(ids):
            raise ValueError(f"Unknown repair unit prerequisites: {sorted(deps - set(ids))}")
        work = [e for i, e in enumerate(edits) if i in indices and e.get("action") != "preserve"]
        paths = {str(e["file"]).replace("\\", "/") for e in work if e.get("file")}
        if not explicit and not paths:
            paths = set(fallback_paths)
        for path in paths:
            if Path(path).is_absolute() or ".." in Path(path).parts or ":" in path:
                raise ValueError(f"Unit path must be repository-relative: {path}")
        checks = item.get("verification") or []
        norm_checks = []
        for check in checks:
            VerificationTarget.model_validate(check)
            cdict = dict(check) if isinstance(check, dict) else check.model_dump()
            cdict["arguments"] = _normalize_cargo_tool_arguments(cdict.get("tool", "cargo_check"), cdict.get("arguments"))
            norm_checks.append(cdict)
        ref_signals = [str(s).strip() for s in (item.get("refutation_signals") or []) if str(s).strip()]
        units.append({
            "members": {item["unit_id"]},
            "description": item.get("description", ""),
            "paths": paths,
            "work": work,
            "deps": deps,
            "verification": norm_checks,
            "expected_outcome": str(item.get("expected_outcome") or "").strip(),
            "refutation_signals": ref_signals,
            "strict_scope": explicit,
        })
    required = {i for i, e in enumerate(edits) if e.get("action") != "preserve"}
    if explicit and required - covered:
        raise ValueError("Every non-preserve ordered_edits step must belong to a repair unit")

    if explicit:
        units = _drop_placeholder_non_prod_units(units)
    return _merge_overlapping_and_cyclic_units(units)


class RepairUnitCoordinator:
    UNCHECKED_EDITS = _PATCH_CFG.repair_unit_unchecked_edits
    READ_ONLY_TOOLS = frozenset({
        "read_file", "read_lines", "search_code", "cargo_workspace", "rust_symbols",
        "inspect_rust_neighborhood", "rust_error_explain",
    })
    _LIFETIME_CODE_RE = _LIFETIME_ERROR_CODE_RE

    def __init__(self, state, tools_by_name, blackboard, trace=None, candidate_policy=None):
        self.state, self.tools, self.blackboard, self.trace = state, tools_by_name, blackboard, trace
        self.candidate_policy = candidate_policy
        self.units: list[dict] = []
        self.active: str | None = None
        self.plan_key = None
        self.steps = self.unchecked_edits = 0
        self.check_cache: dict = {}

    def _unit(self, uid):
        return next(u for u in self.units if u["unit_id"] == uid)

    def status(self):
        return {
            "current_unit": self.active,
            "units": [
                {
                    k: u.get(k)
                    for k in (
                        "unit_id", "description", "paths", "depends_on", "status",
                        "expected_outcome", "refutation_signals", "refuted_by",
                        "completed_changes", "summary", "evidence", "blocker",
                    )
                }
                for u in self.units
            ],
        }

    def publish(self, event, **extra):
        self.blackboard["repair_units"] = self.status()
        if self.trace:
            self.trace.record(event, **self.status(), **extra)

    def _images(self, paths):
        images = {}
        for path in paths:
            p = self.state.root / path
            images[str(path)] = p.read_bytes() if p.is_file() else None
        return images

    def _closure(self, uid):
        result = {uid}
        while True:
            more = set().union(*(set(self._unit(i)["depends_on"]) for i in result)) - result
            if not more:
                return result
            result |= more

    def _dependents(self, ids):
        result = set(ids)
        while True:
            more = {u["unit_id"] for u in self.units if set(u["depends_on"]) & result} - result
            if not more:
                return result
            result |= more

    def _reclaim_unplanned_paths_on_replan(self, plan, specs, old, keep, switch_paths) -> None:
        if not old or not any(s.get("strict_scope") for s in specs):
            return
        kept_or_planned = {p for s in specs for p in s["paths"]}
        for uid in keep:
            kept_or_planned.update(old[uid].get("completed_changes") or ())
        prior_paths = {
            p for u in old.values()
            for p in (set(u["paths"]) | set(u.get("touched") or ()) | set(u.get("completed_changes") or ()))
            if not _is_non_prod_or_lock_path(p)
        }
        lock = getattr(self.state, "_lock", None) or contextlib.nullcontext()
        with lock:
            orig_keys = set(self.state.originals.keys())
        unplanned_paths = sorted(
            p for p in prior_paths - kept_or_planned
            if Path(p) in orig_keys
        )
        forbidden_revert_paths: set[str] = set()
        for entry in (plan or {}).get("forbidden_edits") or ():
            for m in _RS_TOML_FILE_REF_RE.finditer(str(entry)):
                tok = _normalize_rel_path(m.group(1))
                for up in unplanned_paths:
                    if up == tok or up.endswith("/" + tok):
                        forbidden_revert_paths.add(up)
        explicit_revert_targets = switch_paths | forbidden_revert_paths
        revert_paths = [p for p in unplanned_paths if p in explicit_revert_targets]
        preserved_unplanned = [p for p in unplanned_paths if p not in explicit_revert_targets]
        if revert_paths:
            self.state.restore_partial_snapshot({"files": {}}, revert_paths)
        if preserved_unplanned:
            self.blackboard["preserved_unplanned_paths"] = preserved_unplanned
        else:
            self.blackboard.pop("preserved_unplanned_paths", None)

    def configure(self, plan, fallback_paths):
        specs = normalize_units(plan, fallback_paths)
        self.planned_scope = {p for u in specs for p in u["paths"]}
        if self.candidate_policy and not self.candidate_policy.data["scope_initialized"]:
            self.candidate_policy.observe_scope({p for u in specs for p in u["paths"]})
        key = json.dumps(specs, sort_keys=True)
        policy = self.candidate_policy
        switch_paths = set(policy.data.pop("switch_paths", []) if policy else [])
        if policy:
            policy.data.pop("retain_current_patch", None)
        if key == self.plan_key and not switch_paths:
            return
        old = {u["unit_id"]: u for u in self.units}
        keep = {
            s["unit_id"] for s in specs
            if s["unit_id"] in old
            and old[s["unit_id"]]["spec"] == s
            and old[s["unit_id"]]["status"] in {"verified", "completed_unverified"}
            and self.evidence_valid(old[s["unit_id"]])
            and not set(s["paths"]) & switch_paths
        }
        # A retained unit must also retain all of its verified prerequisites.
        while True:
            reduced = {uid for uid in keep if set(old[uid]["depends_on"]) <= keep}
            if reduced == keep:
                break
            keep = reduced
        self._reclaim_unplanned_paths_on_replan(plan, specs, old, keep, switch_paths)
        replan_baseline = self.state._capture_snapshot() if old else None
        self.units = [
            old[s["unit_id"]] if s["unit_id"] in keep else dict(
                s, spec=s, status="pending", completed_changes=[], evidence=[], blocker="",
                baseline=replan_baseline, touched=set(),
            )
            for s in specs
        ]
        partial_paths = [p.as_posix() for p in self.state.changed_paths()]
        self.check_cache.clear()
        self.active = None
        self.plan_key = key
        self.publish("repair_unit_plan", retained_units=sorted(keep), preserved_partial_paths=partial_paths)

    def evidence_valid(self, unit):
        return unit.get("inputs") == self._images((unit.get("inputs") or {}).keys())

    def select(self):
        if self.active:
            return self._unit(self.active)
        stale = {
            u["unit_id"] for u in self.units
            if u["status"] in {"verified", "completed_unverified"} and not self.evidence_valid(u)
        }
        if stale:
            self.invalidate(stale, "Unit or prerequisite inputs changed")
        done = {u["unit_id"] for u in self.units if u["status"] in {"verified", "completed_unverified"}}
        ready = next(
            (u for u in self.units if u["status"] not in {"verified", "completed_unverified"} and set(u["depends_on"]) <= done),
            None,
        )
        if ready:
            self.active = ready["unit_id"]
            ready["status"] = "active"
            if ready.get("baseline") is None:
                ready["baseline"] = self.state._capture_snapshot()
            self.steps = self.unchecked_edits = 0
            self.publish("repair_unit_start")
        return ready

    def invalidate(self, ids, reason):
        for uid in self._dependents(ids):
            u = self._unit(uid)
            u.update(status="pending", evidence=[], blocker=reason)
        self.active = None
        self.publish("repair_unit_invalidated")

    def all_done(self):
        return bool(self.units) and all(
            u["status"] in {"verified", "completed_unverified"} and self.evidence_valid(u)
            for u in self.units
        )

    def can_submit(self):
        if self.all_done():
            return True
        return bool(self.active) and all(u["status"] == "verified" or u["unit_id"] == self.active for u in self.units)

    @staticmethod
    def _mutation_paths(kwargs):
        paths = []
        seen = set()

        def _add(raw):
            s = _normalize_rel_path(raw)
            if s and s not in seen:
                seen.add(s)
                paths.append(s)

        if kwargs.get("target_src"):
            _add(kwargs.get("target_src"))
        elif kwargs.get("path"):
            _add(kwargs.get("path"))
        edits = kwargs.get("edits")
        if isinstance(edits, list):
            for item in edits:
                if isinstance(item, dict) and item.get("path"):
                    _add(item.get("path"))
        return paths

    def before_tool(self, name, kwargs):
        if name == "checkpoint":
            act = str(kwargs.get("action", "save")).strip().lower()
            cname = str(kwargs.get("name", "default")).strip()
            if act == "restore" and cname == "pre_fix":
                has_verified = any(u.get("status") == "verified" for u in self.units)
                if len(self.units) > 1 or has_verified:
                    return (
                        "Error: restoring 'pre_fix' is blocked to protect verified repair units. "
                        "Restore a self-saved checkpoint (via checkpoint(action='list')), use revert_file "
                        "on the current unit, or call escalate_for_replan for partial unit rollback."
                    )
            return None
        if name not in ("edit_file", "write_file", "revert_file"):
            return None
        for path in self._mutation_paths(kwargs) or [""]:
            non_prod = _is_non_prod_or_lock_path(path)
            if not self.active:
                owners = {u["unit_id"] for u in self.units if path in u["paths"] or path in u["completed_changes"]}
                if not owners and not non_prod and not self.units[-1]["strict_scope"]:
                    owners = {self.units[-1]["unit_id"]}
                if owners:
                    self.invalidate(owners, "QA/refinement changed unit inputs; recheck dependent units")
                    self.select()
            unit = self._unit(self.active) if self.active else None
            if unit and path and not non_prod and path not in unit["paths"]:
                unit["paths"] = sorted(set(unit["paths"]) | {path})
                self.planned_scope.add(path)
                stale = {
                    other["unit_id"] for other in self.units
                    if other is not unit
                    and path in (set(other["paths"]) | set(other.get("completed_changes") or ()) | set(other.get("touched") or ()))
                }
                for uid in self._dependents(stale):
                    other = self._unit(uid)
                    if other is not unit:
                        other.update(status="pending", evidence=[], blocker="Overlapping file changed")
        return None

    def observe(self, name, arguments, out, revision_before):
        evidence_id = None
        if self.candidate_policy:
            evidence_id = self.candidate_policy.observe(name, arguments, out)
        if name not in self.READ_ONLY_TOOLS:
            self.steps += 1
        if self.state._revision != revision_before:
            if name == "checkpoint" and str(arguments.get("action", "save")).lower() == "restore":
                self.invalidate({u["unit_id"] for u in self.units}, "Checkpoint restored; recheck units")
                self.check_cache.clear()
                return evidence_id
            self.unchecked_edits += 1
            if self.active:
                for path in self._mutation_paths(arguments):
                    if not _is_non_prod_or_lock_path(path):
                        self._unit(self.active)["touched"].add(path)
                self._unit(self.active)["completed_changes"] = [
                    p.as_posix() for p in self.delta_paths(self._unit(self.active))
                ]
                self.publish("repair_unit_edit")
            if self.candidate_policy:
                self.candidate_policy.observe_scope(
                    self.planned_scope | {
                        p.as_posix() for p in self.state.changed_paths()
                        if not _is_non_prod_or_lock_path(p.as_posix())
                    }
                )
        if name in ("cargo_check", "cargo_test"):
            self.check_cache[(name, json.dumps(arguments, sort_keys=True))] = (self.state._revision, out)
            if name == "cargo_test" and arguments.get("check_only"):
                norm_chk = _normalize_cargo_tool_arguments("cargo_check", arguments)
                self.check_cache[("cargo_check", json.dumps(norm_chk, sort_keys=True))] = (self.state._revision, out)
            self.steps = self.unchecked_edits = 0
            try:
                parsed = json.loads(out) if isinstance(out, str) else {}
            except ValueError:
                parsed = {}
            if isinstance(parsed, dict) and parsed.get("exit_code", 0) != 0:
                compat_isolated = parsed.get("compatibility_status") == "breaking_contract_isolated" or (
                    parsed.get("compatibility_status") is None and bool(parsed.get("production_compile_ok"))
                )
                if not compat_isolated:
                    self._record_unit_lifetime_errors(self._unit(self.active) if self.active else None, out)
        return evidence_id

    @staticmethod
    def _parse_diag_json(text: str) -> dict | None:
        if not text or not isinstance(text, str):
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            pass
        marker = _CARGO_TOOL_OUTPUT_BLOCK_RE.search(text)
        if marker:
            try:
                parsed = json.loads(marker.group(1))
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
        return None

    def _untouched_impl_mismatch_files(self, unit: dict | None, text: str) -> list[str]:
        """Return untouched impl file paths when trait edits fail solely on unadapted `impl` signatures."""
        parsed = self._parse_diag_json(text)
        if not parsed:
            return []
        diags = [d for d in (parsed.get("diagnostics") or ()) if isinstance(d, dict) and d.get("level") == "error"]
        if not diags:
            return []
        edited = {p.as_posix() for p in self.delta_paths(unit)} if unit else set()
        mismatch_files: set[str] = set()
        for err in diags:
            files = _extract_primary_span_files(err)
            if _syntax.diag_is_impl_trait_mismatch(err):
                mismatch_files.update(f for f in files if f and f not in edited)
        return sorted(mismatch_files)

    def _record_unit_lifetime_errors(self, unit: dict | None, text: str) -> None:
        if not text or not hasattr(self.state, "record_lifetime_error"):
            return
        if self._untouched_impl_mismatch_files(unit, text):
            return
        codes = set(self._LIFETIME_CODE_RE.findall(text))
        if not codes:
            return
        targets = set()
        if unit:
            targets.update(p.as_posix() for p in self.delta_paths(unit))
            if unit.get("strict_scope") and len(unit.get("paths") or ()) <= 4:
                targets.update(unit.get("paths") or ())
        parsed_diags = self._parse_diag_json(text)
        if isinstance(parsed_diags, dict):
            primary_lt_files: set[str] = set()
            for err in (parsed_diags.get("diagnostics") or ()):
                if not isinstance(err, dict) or err.get("level") != "error":
                    continue
                if not self._LIFETIME_CODE_RE.search(str(err.get("code") or "")):
                    continue
                primary_lt_files.update(_extract_primary_span_files(err))
            if primary_lt_files:
                targets &= primary_lt_files
        elif '"diagnostics"' in text or '"exit_code"' in text:
            return
        if targets:
            for code in sorted(codes):
                self.state.record_lifetime_error(sorted(targets), code)

    def delta_paths(self, unit):
        snap = unit.get("baseline")
        if not snap:
            return []
        result = []
        lock = getattr(self.state, "_lock", None) or contextlib.nullcontext()
        with lock:
            orig_items = list(self.state.originals.items())
        for path, original in orig_items:
            if path.as_posix() not in set(unit["paths"]) | unit.get("touched", set()):
                continue
            before = snap["files"].get(path, original)
            now = self.state.root / path
            data = now.read_bytes() if now.is_file() else None
            if data != (before[0] if before else None):
                result.append(path)
        return result

    def targets(self, unit):
        if unit["verification"]:
            return unit["verification"]
        manifests = set()
        for path in unit["paths"] or ["src/lib.rs"]:
            parent = (self.state.root / path).parent
            while parent.is_relative_to(self.state.root):
                if (parent / "Cargo.toml").is_file():
                    manifests.add((parent / "Cargo.toml").relative_to(self.state.root).as_posix())
                    break
                parent = parent.parent
        return [{"tool": "cargo_check", "arguments": {"manifest_path": m}} for m in sorted(manifests or {"Cargo.toml"})]

    def detect_refutation(self, unit, evidence):
        """Return the matching refutation signal when failed check output refutes the unit hypothesis."""
        signals = unit.get("refutation_signals") or []
        if not signals:
            return ""
        failed_text = "\n".join(str(e.get("output") or "") for e in evidence if not e.get("ok")).lower()
        if not failed_text:
            return ""
        for sig in signals:
            if sig.lower() in failed_text:
                return sig
        return ""

    def verify(self, *, complete=False, summary=""):
        if not self.active:
            return self.all_done(), "No active unit; perform final verification and independent QA."
        unit = self._unit(self.active)
        evidence = []
        raw_failed_outs: list[str] = []
        for target in self.targets(unit):
            evidence_id = None
            name = target["tool"]
            arguments = _normalize_cargo_tool_arguments(name, target.get("arguments") or {})
            cache_key = (name, json.dumps(arguments, sort_keys=True))
            cached = self.check_cache.get(cache_key)
            try:
                if cached and cached[0] == self.state._revision:
                    out = cached[1]
                else:
                    out = self.tools[name].invoke(arguments)
                    self.check_cache[cache_key] = (self.state._revision, out)
                if self.candidate_policy:
                    evidence_id = self.candidate_policy.observe(name, arguments, out)
                result = json.loads(out)
                compat_status = result.get("compatibility_status")
                compat_isolated = compat_status == "breaking_contract_isolated" or (
                    compat_status is None and bool(result.get("production_compile_ok"))
                )
                ok = (result.get("exit_code") == 0 or compat_isolated) and "error" not in result
                behavior = name == "cargo_test" and not arguments.get("no_run", False)
                if behavior:
                    ok = ok and result.get("tests_executed", 0) > 0 and result.get("status") == "passed"
            except (KeyError, TypeError, ValueError) as exc:
                out, ok, behavior, compat_status, compat_isolated = str(exc), False, False, "test_regression", False
            if not ok:
                raw_failed_outs.append(str(out))
            evidence.append({
                "tool": name,
                "arguments": arguments,
                "revision": self.state._revision,
                "candidate_evidence_id": evidence_id,
                "ok": bool(ok),
                "compatibility_status": compat_status or (
                    "breaking_contract_isolated" if compat_isolated else ("full_pass" if ok else "test_regression")
                ),
                "kind": "behavior" if behavior else "compile",
                "output": str(out)[-_PATCH_CFG.repair_unit_output_tail_chars:],
            })
        ok = bool(evidence) and all(e["ok"] for e in evidence)
        untouched_impls: list[str] = []
        if not ok:
            seen_impls: set[str] = set()
            for fo in raw_failed_outs:
                self._record_unit_lifetime_errors(unit, fo)
                seen_impls.update(self._untouched_impl_mismatch_files(unit, fo))
            untouched_impls = sorted(seen_impls)
        refuted_by = "" if ok else self.detect_refutation(unit, evidence)
        if (
            (untouched_impls or self.blackboard.get("scope_audit_mode") == "lifetime")
            and refuted_by
            and self._LIFETIME_CODE_RE.fullmatch(refuted_by)
        ):
            refuted_by = ""
        unit["evidence"] = evidence
        unit["completed_changes"] = [p.as_posix() for p in self.delta_paths(unit)]
        unit["refuted_by"] = refuted_by
        unit["blocker"] = (
            f"Unit hypothesis refuted by observed output ({refuted_by})"
            if refuted_by else (
                f"Synchronize untouched companion impl(s) {untouched_impls[:4]} to match trait signature"
                if untouched_impls else ("" if ok else "Targeted unit verification failed")
            )
        )
        self.steps = self.unchecked_edits = 0
        if refuted_by:
            if self.candidate_policy:
                ev_ids = [e["candidate_evidence_id"] for e in evidence if not e["ok"] and e.get("candidate_evidence_id")]
                if ev_ids:
                    self.candidate_policy.counterevidence(
                        f"Unit '{unit['unit_id']}' matched refutation signal '{refuted_by}'.", ev_ids
                    )
            self.publish("repair_unit_verification", complete=False, verified=False, refuted_by=refuted_by)
            return False, json.dumps({
                "unit_id": unit["unit_id"],
                "checks": evidence,
                "complete": False,
                "verified": False,
                "refuted_by": refuted_by,
            }, ensure_ascii=False)
        if complete:
            paths = {p for uid in self._closure(self.active) for p in self._unit(uid)["paths"]}
            paths.update(unit["completed_changes"])
            # Manifest/lockfile changes also invalidate earlier compilation evidence.
            for path in list(paths):
                for parent in (self.state.root / path).parents:
                    if not parent.is_relative_to(self.state.root):
                        break
                    for file in ("Cargo.toml", "Cargo.lock"):
                        if (parent / file).is_file():
                            paths.add((parent / file).relative_to(self.state.root).as_posix())
            unit.update(status="verified" if ok else "completed_unverified", inputs=self._images(paths), summary=summary)
            self.active = None
        self.publish("repair_unit_verification", complete=complete, verified=bool(ok))
        return ok, json.dumps({
            "unit_id": unit["unit_id"],
            "checks": evidence,
            "complete": complete,
            "verified": bool(ok),
        }, ensure_ascii=False)

    def verify_pending_edited(self, summary: str = "") -> tuple[bool, str]:
        """Batch-verify pending units whose paths already have edits on disk."""
        if self.all_done():
            return True, "All units verified."
        changed_set = {p.as_posix() for p in self.state.changed_paths()}
        prev_active = self.active
        progressed = True
        last_msg = ""
        while progressed and not self.all_done():
            progressed = False
            done = {u["unit_id"] for u in self.units if u["status"] in {"verified", "completed_unverified"}}
            candidates = [
                u for u in self.units
                if u["status"] not in {"verified", "completed_unverified"}
                and set(u["depends_on"]) <= done
                and (set(u["paths"]) & changed_set)
            ]
            if not candidates:
                break
            for target_u in candidates:
                self.active = target_u["unit_id"]
                target_u["status"] = "active"
                if target_u.get("baseline") is None:
                    target_u["baseline"] = self.state._capture_snapshot()
                ok, msg = self.verify(
                    complete=True,
                    summary=summary or f"Verified overlapping edits for unit {target_u['unit_id']}",
                )
                last_msg = msg
                if not ok:
                    return False, msg
                progressed = True
        if not self.all_done() and prev_active:
            prev_u = next((u for u in self.units if u["unit_id"] == prev_active), None)
            if prev_u and prev_u["status"] not in {"verified", "completed_unverified"}:
                self.active = prev_active
                prev_u["status"] = "active"
        elif not self.all_done() and not self.active:
            self.select()
        return self.all_done(), last_msg or "Remaining units still require edits."

    def rollback(self, ids=None, reason="Unit failed", *, expand=True):
        if ids is None:
            if self.active:
                ids = {self.active}
            else:
                diagnostics = json.dumps(getattr(self.state, "_last_check_diagnostics", [])) + reason
                ids = {u["unit_id"] for u in self.units if any(p in diagnostics for p in u["paths"])}
                if not ids and self.units:
                    ids = {self.units[-1]["unit_id"]}
        affected = self._dependents(ids) if expand else set(ids)
        while expand:
            shared_paths = {
                p for u in self.units if u["unit_id"] in affected
                for p in ([d.as_posix() for d in self.delta_paths(u)] or [])
                if not _is_non_prod_or_lock_path(p)
            }
            if not shared_paths:
                break
            extra = {
                u["unit_id"] for u in self.units
                if u["unit_id"] not in affected
                and (shared_paths & (set(u["paths"]) | set(u.get("completed_changes") or ()) | set(u.get("touched") or ())))
            }
            if not extra:
                break
            affected = self._dependents(affected | extra)
        # Units have disjoint production files. Reverse order also restores shared
        # temporary tests to the earliest affected baseline.
        for unit in reversed(self.units):
            if unit["unit_id"] in affected:
                paths = self.delta_paths(unit)
                if paths:
                    self.state.restore_partial_snapshot(unit["baseline"], paths)
                    cache = self.blackboard.get("shared_read_excerpts", {})
                    for path in paths:
                        prefix = path.as_posix()
                        for key in list(cache):
                            if key == prefix or key.startswith(prefix + ":"):
                                cache.pop(key, None)
                unit.update(status="pending", baseline=None, completed_changes=[], evidence=[], blocker=reason, touched=set())
        self.active = None
        self.check_cache.clear()
        self.publish("repair_unit_rollback", affected_units=sorted(affected))
        return sorted(affected)

    def prompt(self):
        active = self._unit(self.active) if self.active else None
        if len(self.units) <= 1:
            if active and not active.get("strict_scope"):
                return (
                    "\n\nSingle-unit Fast Path: edit any related production file(s) needed (do not restore pre_fix), "
                    "run edit_file(..., check=True) / cargo_test, and call submit_for_qa(summary)."
                )
            unit_work = ("\nRepair plan work:\n" + json.dumps(active["work"], ensure_ascii=False)) if active and active.get("work") else ""
            return (
                unit_work
                + "\n\nSingle repair unit: edit related files as needed (do not restore pre_fix), "
                  "run existing tests, and call submit_for_qa(summary) directly."
            )
        ledger = self.status()
        for unit in ledger["units"]:
            # Keep full evidence in traces, but do not resend successful Cargo
            # boilerplate in every clean-context slice.
            unit["evidence"] = [
                {k: v for k, v in evidence.items() if k != "output" or not evidence["ok"]}
                for evidence in unit["evidence"]
            ]
        extra_scope_note = (
            " Edit any related production file(s) needed (Fast Path single unit; do not escalate solely because a file was unlisted)."
            if (active and not active.get("strict_scope"))
            else " Edit related files as needed."
        )
        return (
            "\n\nCoordinator Repair Units (only edit the current unit; do not restore pre_fix):\n"
            + json.dumps(ledger, ensure_ascii=False)
            + ("\nCurrent unit work:\n" + json.dumps(active["work"], ensure_ascii=False) if active else "")
            + "\nFinish a dependency-closed unit with complete_repair_unit(summary). Coordinator runs targeted Cargo checks."
            + extra_scope_note
            + " Save/restore named checkpoints with checkpoint(action='save'|'restore') before risky multi-file edits (do not restore pre_fix). "
              "After all units close, run final existing tests and submit_for_qa."
        )
