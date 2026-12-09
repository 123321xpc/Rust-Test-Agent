"""Offline contract tests for the LangChain baseline runner."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def agent_module(monkeypatch):
    baseline_dir = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(baseline_dir))
    spec = importlib.util.spec_from_file_location("test_baseline_agent", baseline_dir / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_appends_prediction(agent_module, monkeypatch, tmp_path):
    issue = tmp_path / "issue.txt"
    issue.write_text("issue text", encoding="utf-8")
    output = tmp_path / "results" / "predictions.jsonl"
    monkeypatch.delenv("API_LIMIT", raising=False)
    monkeypatch.setenv("MODEL", "example-model")
    monkeypatch.setenv("API_KEY", "example-key")
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.setattr(agent_module, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(agent_module, "configure_network_proxy", lambda: None)
    run = Mock(return_value="diff --git a/a.rs b/a.rs\n")
    monkeypatch.setattr(agent_module, "run_agent", run)
    monkeypatch.setattr(sys, "argv", ["agent.py", "--repo", str(tmp_path), "--instance-id", "owner__repo-1", "--issue-file", str(issue), "--output", str(output), "--rust-toolchain", "1.72.0"])
    agent_module.main()
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "instance_id": "owner__repo-1",
        "model_name_or_path": "dsh-impr__example-model",
        "model_patch": "diff --git a/a.rs b/a.rs\n",
    }
    assert run.call_args.args == (tmp_path.resolve(), "issue text", "example-model", "example-key", None)
    assert isinstance(run.call_args.kwargs["trace"], agent_module.TraceRecorder)
    assert run.call_args.kwargs["max_api_calls"] == 150
    assert run.call_args.kwargs["rust_version"] == "1.72.0"


def test_cli_ablation_flags_and_portable_defaults(agent_module, monkeypatch, tmp_path):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "http_proxy", "https_proxy", "DSH_IMPR_NETWORK_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(agent_module, "NETWORK_PROXY", "")
    agent_module.configure_network_proxy()
    assert "HTTP_PROXY" not in os.environ and "HTTPS_PROXY" not in os.environ

    issue = tmp_path / "issue.txt"
    issue.write_text("issue text", encoding="utf-8")
    output = tmp_path / "results" / "predictions.jsonl"
    monkeypatch.delenv("API_LIMIT", raising=False)
    monkeypatch.setenv("MODEL", "example-model")
    monkeypatch.setenv("API_KEY", "example-key")
    monkeypatch.setattr(agent_module, "load_dotenv", lambda *_: None)
    run = Mock(return_value="diff --git a/a.rs b/a.rs\n")
    monkeypatch.setattr(agent_module, "run_agent", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agent.py",
            "--repo", str(tmp_path),
            "--instance-id", "owner__repo-2",
            "--issue-file", str(issue),
            "--output", str(output),
            "--rust-toolchain", "1.72.0",
            "--topology", "single",
            "--no-ckg",
            "--no-cosil",
            "--no-verifier-probe",
            "--no-repair-units",
            "--no-candidate-comparison",
            "--no-diag-enrichment",
            "--model-name-prefix", "custom",
        ],
    )
    agent_module.main()
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[-1])
    assert record["model_name_or_path"] == "custom__example-model"
    ablat = run.call_args.kwargs["ablation"]
    assert ablat.topology == "single"
    assert not ablat.ckg_enabled and not ablat.cosil_enabled
    assert not ablat.verifier_probe_enabled
    assert not ablat.repair_units_enabled and not ablat.candidate_comparison_enabled
    assert not ablat.diag_enrichment_enabled

    # --no-ckg alone automatically disables --no-cosil and --no-diag-enrichment
    run_nockg = Mock(return_value="diff --git a/a.rs b/a.rs\n")
    monkeypatch.setattr(agent_module, "run_agent", run_nockg)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agent.py",
            "--repo", str(tmp_path),
            "--instance-id", "owner__repo-3",
            "--issue-file", str(issue),
            "--output", str(output),
            "--rust-toolchain", "1.72.0",
            "--no-ckg",
        ],
    )
    agent_module.main()
    nockg_ablat = run_nockg.call_args.kwargs["ablation"]
    assert not nockg_ablat.ckg_enabled
    assert not nockg_ablat.cosil_enabled
    assert not nockg_ablat.diag_enrichment_enabled
    assert run_nockg.call_args.kwargs["cosil_enabled"] is False
    assert nockg_ablat.repair_units_enabled and nockg_ablat.candidate_comparison_enabled
