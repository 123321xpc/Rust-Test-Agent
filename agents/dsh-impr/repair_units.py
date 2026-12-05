"""Dependency-closed repair scheduling; no extra model role or shell execution.

Units own disjoint files (overlaps and dependency cycles are joined). Evidence is
local to a unit and its declared prerequisites, never a replacement for final QA.
"""

import json
import re
from pathlib import Path
from typing import Any, Literal

import importlib.util
import sys

from pydantic import BaseModel, Field


def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parent / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_syntax = _load_locate_module("patching/syntax_hygiene.py")


class VerificationTarget(BaseModel):
    tool: Literal["cargo_check", "cargo_test"] = "cargo_check"
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments of the named Cargo tool, not a shell command")


class RepairUnitSpec(BaseModel):
    unit_id: str = Field(description="Stable short identifier, retained across replans for unchanged work")
    description: str
    edit_indices: list[int] = Field(description="Zero-based indices into ordered_edits; group mutually dependent hunks")
    depends_on: list[str] = Field(default_factory=list)
    verification: list[VerificationTarget] = Field(default_factory=list, description="Targeted Cargo checks after this unit closes; defaults to affected manifests")
    expected_outcome: str = Field(default="", description="Expected compiler or test outcome when this unit closes")
    refutation_signals: list[str] = Field(default_factory=list, description="Error codes or failure substrings that refute this unit's causal hypothesis")


class UnitBoundary(Exception):
    """Yield the long-running tool loop to the deterministic Coordinator."""


def _is_non_prod_or_lock_path(rel_path: str) -> bool:
    norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    return (
        norm.startswith(("tests/", "benches/", "examples/", "snapshots/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or "/examples/" in norm
        or "/snapshots/" in norm
        or norm.endswith((".snap", ".snap.new"))
        or Path(norm).name == "Cargo.lock"
    )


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
        units.append({"members": {item["unit_id"]}, "description": item.get("description", ""),
                      "paths": paths, "work": work, "deps": deps, "verification": norm_checks,
                      "expected_outcome": str(item.get("expected_outcome") or "").strip(),
                      "refutation_signals": ref_signals,
                      "strict_scope": explicit})
    required = {i for i, e in enumerate(edits) if e.get("action") != "preserve"}
    if explicit and required - covered:
        raise ValueError("Every non-preserve ordered_edits step must belong to a repair unit")

    # Drop empty placeholder and fixture/test-only units when production units exist
    # so the Fixer is not assigned a unit with no actionable production source files.
    if explicit and any(any(not _is_non_prod_or_lock_path(p) for p in u["paths"]) for u in units):
        dropped_ids: set[str] = set()
        kept_units: list[dict] = []
        for u in units:
            prod_paths = {p for p in u["paths"] if not _is_non_prod_or_lock_path(p)}
            if not prod_paths:
                dropped_ids |= u["members"]
                continue
            u["paths"] = prod_paths
            u["work"] = [
                e for e in u["work"]
                if not _is_non_prod_or_lock_path(str(e.get("file") or ""))
            ]
            kept_units.append(u)
        if kept_units:
            for u in kept_units:
                u["deps"] -= dropped_ids
            units = kept_units

    # Join file overlaps and SCCs. Recompute reachability after each join because
    # an overlap itself can create a new dependency cycle.
    while True:
        owner = {member: i for i, u in enumerate(units) for member in u["members"]}
        edges = [{owner[d] for d in u["deps"]} - {i} for i, u in enumerate(units)]
        reach = [set(e) for e in edges]
        for _ in units:
            reach = [r | set().union(*(reach[j] for j in r)) for r in reach]
        pair = next(((i, j) for i in range(len(units)) for j in range(i + 1, len(units))
                     if units[i]["paths"] & units[j]["paths"] or (j in reach[i] and i in reach[j])), None)
        if pair is None:
            break
        i, j = pair
        a, b = units[i], units.pop(j)
        for key in ("members", "paths", "deps"):
            a[key] |= b[key]
        a["description"] += " / " + b["description"]
        a["work"] += b["work"]
        a["verification"] += b["verification"]
        a["expected_outcome"] = " / ".join(x for x in (a["expected_outcome"], b["expected_outcome"]) if x)
        a["refutation_signals"] = list(dict.fromkeys(a["refutation_signals"] + b["refutation_signals"]))
    owner = {m: "+".join(sorted(u["members"])) for u in units for m in u["members"]}
    for u in units:
        u["unit_id"] = "+".join(sorted(u.pop("members")))
        u["depends_on"] = sorted({owner[d] for d in u.pop("deps")} - {u["unit_id"]})
        u["paths"] = sorted(u["paths"])
    return units


class RepairUnitCoordinator:
    UNCHECKED_EDITS = 6
    READ_ONLY_TOOLS = frozenset({
        "read_file", "read_lines", "search_code", "cargo_workspace", "rust_symbols",
        "inspect_rust_neighborhood", "rust_error_explain",
    })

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
        return {"current_unit": self.active, "units": [
            {k: u.get(k) for k in ("unit_id", "description", "paths", "depends_on", "status",
                                   "expected_outcome", "refutation_signals", "refuted_by",
                                   "completed_changes", "summary", "evidence", "blocker")}
            for u in self.units]}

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
        keep = {s["unit_id"] for s in specs if s["unit_id"] in old
                and old[s["unit_id"]]["spec"] == s
                and old[s["unit_id"]]["status"] in {"verified", "completed_unverified"}
                and self.evidence_valid(old[s["unit_id"]])
                and not set(s["paths"]) & switch_paths}
        # A retained unit must also retain all of its verified prerequisites.
        while True:
            reduced = {uid for uid in keep if set(old[uid]["depends_on"]) <= keep}
            if reduced == keep:
                break
            keep = reduced
        if old and any(s.get("strict_scope") for s in specs):
            kept_or_planned = {p for s in specs for p in s["paths"]}
            for uid in keep:
                kept_or_planned.update(old[uid].get("completed_changes") or ())
            prior_paths = {
                p for u in old.values()
                for p in (set(u["paths"]) | set(u.get("touched") or ()) | set(u.get("completed_changes") or ()))
                if not _is_non_prod_or_lock_path(p)
            }
            unplanned_paths = sorted(
                p for p in prior_paths - kept_or_planned
                if Path(p) in self.state.originals and Path(p) not in self.state.regression_tests
            )
            forbidden_revert_paths: set[str] = set()
            for entry in (plan or {}).get("forbidden_edits") or ():
                for m in re.finditer(r"[A-Za-z0-9_./-]+\.(?:rs|toml)\b", str(entry)):
                    tok = m.group(0).replace("\\", "/").lstrip("./")
                    for up in unplanned_paths:
                        if up == tok or up.endswith("/" + tok):
                            forbidden_revert_paths.add(up)
            explicit_revert_targets = switch_paths | forbidden_revert_paths
            revert_paths = [p for p in unplanned_paths if p in explicit_revert_targets]
            preserved_unplanned = [p for p in unplanned_paths if p not in explicit_revert_targets]
            if revert_paths:
                self.state.restore_partial_snapshot(
                    {
                        "files": {},
                        "regression_tests": set(self.state.regression_tests),
                        "in_module_regressions": dict(self.state.in_module_regressions),
                    },
                    revert_paths,
                )
            if preserved_unplanned:
                self.blackboard["preserved_unplanned_paths"] = preserved_unplanned
            else:
                self.blackboard.pop("preserved_unplanned_paths", None)
        replan_baseline = self.state._capture_snapshot() if old else None
        self.units = [old[s["unit_id"]] if s["unit_id"] in keep else
                      dict(s, spec=s, status="pending", completed_changes=[], evidence=[], blocker="", baseline=replan_baseline, touched=set())
                      for s in specs]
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
        stale = {u["unit_id"] for u in self.units if u["status"] in {"verified", "completed_unverified"} and not self.evidence_valid(u)}
        if stale:
            self.invalidate(stale, "Unit or prerequisite inputs changed")
        done = {u["unit_id"] for u in self.units if u["status"] in {"verified", "completed_unverified"}}
        ready = next((u for u in self.units if u["status"] not in {"verified", "completed_unverified"} and set(u["depends_on"]) <= done), None)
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
        return bool(self.units) and all(u["status"] in {"verified", "completed_unverified"} and self.evidence_valid(u) for u in self.units)

    def can_submit(self):
        if self.all_done():
            return True
        return bool(self.active) and all(u["status"] == "verified" or u["unit_id"] == self.active for u in self.units)

    @staticmethod
    def _mutation_paths(kwargs):
        paths = []
        seen = set()

        def _add(raw):
            s = str(raw or "").replace("\\", "/")
            if s.startswith("./"):
                s = s[2:]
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
        if name not in ("edit_file", "write_file", "revert_file", "write_regression_test"):
            return None
        has_target_src = bool(kwargs.get("target_src"))
        for path in self._mutation_paths(kwargs) or [""]:
            relative = Path(path)
            source_test = has_target_src or ("src" in relative.parts and relative.suffix == ".rs")
            non_prod = _is_non_prod_or_lock_path(path)
            temporary = ((name == "write_regression_test" and not source_test)
                         or (relative in self.state.regression_tests and relative not in self.state.in_module_regressions))
            if not self.active:
                owners = {u["unit_id"] for u in self.units if path in u["paths"] or path in u["completed_changes"]}
                if not owners and not non_prod and (temporary or not self.units[-1]["strict_scope"]):
                    owners = {self.units[-1]["unit_id"]}
                if owners:
                    self.invalidate(owners, "QA/refinement changed unit inputs; recheck dependent units")
                    self.select()
            unit = self._unit(self.active) if self.active else None
            if unit and path and not temporary and not non_prod and path not in unit["paths"]:
                unit["paths"] = sorted(set(unit["paths"]) | {path})
                self.planned_scope.add(path)
                stale = {
                    other["unit_id"] for other in self.units
                    if other is not unit and path in (set(other["paths"]) | set(other.get("completed_changes") or ()) | set(other.get("touched") or ()))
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
                self._unit(self.active)["completed_changes"] = [p.as_posix() for p in self.delta_paths(self._unit(self.active))]
                self.publish("repair_unit_edit")
            if self.candidate_policy:
                self.candidate_policy.observe_scope(self.planned_scope | {
                    p.as_posix() for p in self.state.changed_paths()
                    if (
                        (p not in self.state.regression_tests or p in self.state.in_module_regressions)
                        and not _is_non_prod_or_lock_path(p.as_posix())
                    )})
        if name in ("cargo_check", "cargo_test"):
            self.check_cache[(name, json.dumps(arguments, sort_keys=True))] = (self.state._revision, out)
            self.steps = self.unchecked_edits = 0
            try:
                parsed = json.loads(out) if isinstance(out, str) else {}
            except ValueError:
                parsed = {}
            if isinstance(parsed, dict) and parsed.get("exit_code", 0) != 0 and not parsed.get("production_compile_ok"):
                self._record_unit_lifetime_errors(self._unit(self.active) if self.active else None, out)
        return evidence_id

    _LIFETIME_CODE_RE = re.compile(r"\b(E0491|E0195|E0106|E0495|E0621|E0312|E0759|E0803)\b")

    @staticmethod
    def _parse_diag_json(text: str) -> dict | None:
        if not text or not isinstance(text, str):
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            pass
        marker = re.search(r"(?m)^\[cargo_(?:check|test)[^\n]*\]:\s*\n(\{.*)", text, re.DOTALL)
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
        lifetime_span_files: set[str] = set()
        for err in diags:
            code = str(err.get("code") or "").strip()
            spans = [sp for sp in (err.get("spans") or ()) if isinstance(sp, dict) and sp.get("file_name")]
            primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
            files = [str(sp["file_name"]).replace("\\", "/").lstrip("./") for sp in primary if sp.get("file_name")]
            if _syntax.diag_is_impl_trait_mismatch(err):
                mismatch_files.update(f for f in files if f and f not in edited)
            if self._LIFETIME_CODE_RE.search(code):
                lifetime_span_files.update(files)
        if mismatch_files:
            return sorted(mismatch_files)
        return []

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
                spans = [sp for sp in (err.get("spans") or ()) if isinstance(sp, dict) and sp.get("file_name")]
                primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
                for sp in primary:
                    primary_lt_files.add(str(sp["file_name"]).replace("\\", "/").lstrip("./"))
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
        for path, original in self.state.originals.items():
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
            return self.all_done(), "No active unit; perform final regression and independent QA."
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
                ok = (result.get("exit_code") == 0 or bool(result.get("production_compile_ok"))) and "error" not in result
                behavior = name == "cargo_test" and not arguments.get("no_run", False)
                if behavior:
                    ok = ok and result.get("tests_executed", 0) > 0 and result.get("status") == "passed"
            except (KeyError, TypeError, ValueError) as exc:
                out, ok, behavior = str(exc), False, False
            if not ok:
                raw_failed_outs.append(str(out))
            evidence.append({"tool": name, "arguments": arguments, "revision": self.state._revision,
                             "candidate_evidence_id": evidence_id,
                             "ok": bool(ok), "kind": "behavior" if behavior else "compile",
                             "output": str(out)[-1800:]})
        ok = bool(evidence) and all(e["ok"] for e in evidence)
        untouched_impls: list[str] = []
        if not ok:
            seen_impls: set[str] = set()
            for fo in raw_failed_outs:
                self._record_unit_lifetime_errors(unit, fo)
                seen_impls.update(self._untouched_impl_mismatch_files(unit, fo))
            untouched_impls = sorted(seen_impls)
        refuted_by = "" if ok else self.detect_refutation(unit, evidence)
        if (untouched_impls or self.blackboard.get("scope_audit_mode") == "lifetime") and refuted_by and self._LIFETIME_CODE_RE.fullmatch(refuted_by):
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
            return False, json.dumps({"unit_id": unit["unit_id"], "checks": evidence, "complete": False,
                                      "verified": False, "refuted_by": refuted_by}, ensure_ascii=False)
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
        return ok, json.dumps({"unit_id": unit["unit_id"], "checks": evidence, "complete": complete, "verified": bool(ok)}, ensure_ascii=False)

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
                  "run regression/existing tests, and call submit_for_qa(summary) directly."
            )
        ledger = self.status()
        for unit in ledger["units"]:
            # Keep full evidence in traces, but do not resend successful Cargo
            # boilerplate in every clean-context slice.
            unit["evidence"] = [{k: v for k, v in evidence.items() if k != "output" or not evidence["ok"]}
                                for evidence in unit["evidence"]]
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
            + " Checkpoints may be restored explicitly. "
              "After all units close, run final regression/existing tests and submit_for_qa."
        )
