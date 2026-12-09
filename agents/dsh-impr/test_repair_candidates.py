"""Candidate gating/selection and orchestration tests; no model API calls."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name + "_candidate_test", Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def board():
    return {"issue_contract": {}, "localization": {"candidate_chains": [
        {"chain_id": "C1", "hypothesis": "Wrong registry state", "nodes": [{"path": "src/a.rs"}]},
        {"chain_id": "C2", "hypothesis": "Context lost in propagation", "nodes": [{"path": "src/b.rs"}]}]}}


def cards(**changes):
    result = [{"candidate_id": c, "chain_id": chain, "mechanism": mechanism,
               "contract": "satisfies", "contract_reason": "Implements the requested state/propagation contract",
               "execution": "untested", "dependencies": "compatible", "dependency_reason": "Uses the current trait and locked features",
               "affected_paths": paths, "verification_cost": "targeted_tests"}
              for c, chain, mechanism, paths in [("A", "C1", "Repair registry state at its owner", ["src/a.rs", "src/shared.rs"]),
                                                 ("B", "C2", "Propagate context through the caller", ["src/b.rs"])]]
    for key, value in changes.items():
        idx, field = key.split("_", 1)
        result[0 if idx == "a" else 1][field] = value
    return result


@pytest.fixture
def policy():
    mod = load("repair_candidates")
    state = SimpleNamespace(_revision=1, stuck_status=lambda: {"compile_repeats": 0, "test_repeats": 0})
    return mod.CandidatePolicy(board(), state), state


def ambiguous(policy):
    assert policy.ambiguity(["C1", "C2"], "Existing evidence cannot distinguish state owner from propagation") is None


def cargo(policy, state, *, code=101, runtime=True, args=None):
    return policy.observe("cargo_test" if runtime else "cargo_check", args or {"manifest_path": "Cargo.toml"},
                          json.dumps({"exit_code": code, "status": "failed" if code else "passed",
                                      "tests_executed": 1 if runtime else 0, "failures": ["contract_assertion"] if code else []}))


def test_default_one_plan_even_with_multiple_chains(policy):
    p, _ = policy
    payload = {"ordered_edits": [{"file": "src/a.rs", "description": "Fix state"}], "selected_chain_id": "C1"}
    assert p.plan_gate(payload, "") is None and payload["candidate_id"] == "A"
    assert not p.data["comparisons"] and not p.data["pending"]
    with pytest.raises(ValueError, match="disabled"):
        p.compare(cards())
    assert "requires a triggered" in p.plan_gate(payload, "B")


@pytest.fixture
def scheduled(tmp_path):
    ma, fixture = load("multi_agent"), load("test_repair_units")
    tools, state = load("tools").make_tools(fixture.make_repo(tmp_path), post_strip_check=False)
    tools = {t.name: t for t in tools}
    tools["cargo_check"] = SimpleNamespace(invoke=lambda _: '{"exit_code":0,"diagnostics":[]}')
    blackboard = board()
    p = ma._repair_candidates.CandidatePolicy(blackboard, state)
    coord = ma._repair_units.RepairUnitCoordinator(state, tools, blackboard, candidate_policy=p)
    try:
        yield ma, fixture, state, tools, p, coord
    finally:
        state.close()


def test_cargo_test_check_only_supersedes_failed_cargo_check(policy):
    p, state = policy
    e1 = cargo(p, state, code=101, runtime=False, args={"manifest_path": "Cargo.toml"})
    state._revision = 2
    e2 = p.observe(
        "cargo_test",
        {"check_only": True, "manifest_path": "Cargo.toml", "timeout": 120},
        json.dumps({"exit_code": 0, "status": "passed", "tests_executed": 0}),
    )
    assert e2 is not None
    by_id = {e["evidence_id"]: e for e in p.data["evidence"]}
    assert by_id[e2]["tool"] == "cargo_check"
    assert by_id[e2]["arguments"] == {"manifest_path": "Cargo.toml"}
    assert by_id[e1]["superseded_by"] == e2
