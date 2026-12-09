"""Run the minimal LangChain test baseline against one benchmark instance."""

import argparse
import functools
import importlib.util
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_loader = _load_file("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
load_locate_module = _loader.load_locate_module

_config_mod = load_locate_module("config.py")
_DEFAULT_CONFIG = _config_mod.DEFAULT_CONFIG
_ENV_CFG = _DEFAULT_CONFIG.env
_HIST_CFG = _DEFAULT_CONFIG.history
_ABLAT_CFG = _config_mod.AblationConfig
_TOPOLOGIES = _config_mod.TOPOLOGIES

make_tools = load_locate_module("tools.py").make_tools
_trace = load_locate_module("agent_trace.py")
TraceHTTPClient, TraceRecorder, RoleTraceCallback = _trace.TraceHTTPClient, _trace.TraceRecorder, _trace.RoleTraceCallback
benchmark_toolchain = load_locate_module("rust_environment.py").benchmark_toolchain
_prompts = load_locate_module("agent_prompts.py")
_multi_agent = load_locate_module("multi_agent.py")
_history_compactor = load_locate_module("history_compactor.py")

NETWORK_PROXY = _ENV_CFG.network_proxy()
API_PROFILE_PREFIXES = dict(_ENV_CFG.api_profile_prefixes)
_norm_rel_path = _history_compactor.normalize_rel_path


def configure_repair_git():
    raw_git = _ENV_CFG.repair_git_bin()
    if not raw_git:
        return
    git_path = Path(raw_git)
    git_dir = git_path.parent if git_path.is_file() else git_path
    if (git_dir / "git").is_file() or (git_dir / "git.exe").is_file():
        os.environ["PATH"] = os.pathsep.join((str(git_dir), os.environ.get("PATH", "")))


def configure_network_proxy():
    """Route model and GitHub requests through an explicitly configured proxy."""
    proxy = (NETWORK_PROXY or _ENV_CFG.network_proxy()).strip()
    if not proxy:
        return
    values = {
        "HTTP_PROXY": proxy,
        "HTTPS_PROXY": proxy,
        "ALL_PROXY": proxy,
        "FTP_PROXY": proxy,
        "NO_PROXY": _ENV_CFG.default_no_proxy,
    }
    for name, value in values.items():
        os.environ.setdefault(name, value)
        os.environ.setdefault(name.lower(), value)


def _resolve_ablation_config(ablation=None, *, ckg_enabled=True, cosil_enabled=True, semantic_ckg_enabled=True):
    if ablation is None:
        return _ABLAT_CFG(
            ckg_enabled=bool(ckg_enabled),
            cosil_enabled=bool(cosil_enabled),
            semantic_ckg_enabled=bool(semantic_ckg_enabled and ckg_enabled),
        )
    data = dict(ablation) if isinstance(ablation, dict) else asdict(ablation)
    data["ckg_enabled"] = bool(data.get("ckg_enabled", True) and ckg_enabled)
    data["cosil_enabled"] = bool(data.get("cosil_enabled", True) and cosil_enabled)
    data["semantic_ckg_enabled"] = bool(data.get("semantic_ckg_enabled", True) and semantic_ckg_enabled and data["ckg_enabled"])
    return _ABLAT_CFG(**data)


def _compress_history_messages(messages, keep_recent_steps=18, test_cutoff_steps=2, block_size=2):
    """Compress verbose tool outputs and large edit calls from older turns to reduce prompt token bloat."""
    return _history_compactor.compress_history_messages(
        messages,
        keep_recent_steps=keep_recent_steps,
        test_cutoff_steps=test_cutoff_steps,
        block_size=block_size,
    )


def run_agent(
    repo,
    issue,
    model,
    api_key,
    base_url=None,
    trace=None,
    max_api_calls=150,
    rust_version=None,
    instance_id=None,
    ckg_enabled=True,
    cosil_enabled=True,
    ablation=None,
):
    configure_repair_git()
    cfg = _resolve_ablation_config(ablation, ckg_enabled=ckg_enabled, cosil_enabled=cosil_enabled)
    kwargs = {"enable_ckg": cfg.ckg_enabled}
    if not cfg.semantic_ckg_enabled:
        kwargs["enable_semantic_ckg"] = False
    if not cfg.diag_enrichment_enabled:
        kwargs["enable_diag_enrichment"] = False
    if instance_id is not None:
        kwargs["instance_id"] = instance_id
    tools, state = (
        make_tools(Path(repo), rust_version, **kwargs)
        if rust_version is not None
        else make_tools(Path(repo), **kwargs)
    )
    if hasattr(state, "diag_enrichment_enabled"):
        state.diag_enrichment_enabled = cfg.diag_enrichment_enabled
    try:
        if rust_version is not None:
            info = state.rust_info
            if trace:
                trace.record("rust_environment", **info)
            issue = (
                f"Evaluation Rust environment: {info['rustc']}; {info['cargo']} "
                f"(source: {info['source']}).\n\n{issue}"
            )
        client = TraceHTTPClient(
            trace,
            max_calls=max_api_calls,
            transport_error_retries=None,
            rate_limit_max_wait_seconds=_ENV_CFG.rate_limit_max_wait_sec(),
            retry_backoff_max_interval=_ENV_CFG.retry_backoff_max_sec(),
            base_url=base_url,
        )
        if hasattr(state, "set_budget"):
            state.set_budget(client)
        try:
            compress_fn = functools.partial(
                _compress_history_messages,
                keep_recent_steps=_HIST_CFG.keep_recent_steps,
                test_cutoff_steps=_HIST_CFG.test_cutoff_steps,
                block_size=_HIST_CFG.agent_block_size,
            )
            repair_runner = _multi_agent.run_graph_agent
            patch = repair_runner(
                Path(repo),
                issue,
                model,
                api_key,
                base_url,
                tools=tools,
                state=state,
                client=client,
                trace=trace,
                max_api_calls=max_api_calls,
                compress_fn=compress_fn,
                create_agent_fn=create_agent,
                chat_model_factory=ChatOpenAI,
                prompts_mod=_prompts,
                role_callback_cls=RoleTraceCallback,
                skip_initial_navigator=(cfg.topology == "adaptive"),
                ckg_enabled=cfg.ckg_enabled,
                cosil_enabled=cfg.cosil_enabled,
                ablation=cfg,
            )
            if not patch and not getattr(state, "_fallback_blocked_regression", False):
                patch = _multi_agent._try_degraded_patch_fallback(
                    state,
                    trace=trace,
                    allow_unverified_compiling=True,
                    issue_contract=getattr(state, "_issue_contract", None),
                )
            if not patch:
                raise RuntimeError("Agent did not generate a non-empty patch")
            return patch
        finally:
            client.close()
    finally:
        state.close()


def _resolve_api_settings(api=None, model_override=None):
    if model_override is not None and not model_override.strip():
        return None, None, None, "--model must not be empty"
    model_val = model_override.strip() if model_override is not None else None
    if api is not None:
        prefix = API_PROFILE_PREFIXES.get(api.lower())
        if prefix is None:
            return None, None, None, f"--api must be one of {', '.join(API_PROFILE_PREFIXES)}"
        base_url = os.getenv(f"{prefix}_BASE_URL") or None
        api_key = os.getenv(f"{prefix}_API_KEY")
        model = model_val or os.getenv(f"{prefix}_MODEL")
        if not base_url or not api_key or not model:
            return None, None, None, f"set {prefix}_BASE_URL, {prefix}_API_KEY, and {prefix}_MODEL (or --model) in the project-root .env"
        return model, api_key, base_url, None
    api_key = os.getenv("API_KEY")
    model = model_val or os.getenv("MODEL")
    if api_key and model:
        return model, api_key, os.getenv("BASE_URL") or None, None
    base_url = os.getenv("YJ_BASE_URL") or None
    api_key = os.getenv("YJ_API_KEY")
    model = model_val or os.getenv("YJ_MODEL")
    if base_url and api_key and model:
        return model, api_key, base_url, None
    return None, None, None, "set YJ_*/ALIYUN_*/OLLAMA_2_* (or MODEL and API_KEY) in the project-root .env"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Instance repository checked out at its base commit")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--issue-file", required=True, help="UTF-8 file containing the issue description")
    parser.add_argument("--output", required=True, help="Prediction JSONL file (appends one record)")
    parser.add_argument("--api", type=str.lower, choices=tuple(API_PROFILE_PREFIXES), help="API interface from .env to use (default: yj)")
    parser.add_argument("--model", help="Override the default model for the selected API interface")
    parser.add_argument("--api-limit", type=int, default=None, help="Override API_LIMIT from .env (default: 150)")
    parser.add_argument("--max-api-calls", type=int, default=None, help="Optional lower per-task limit for model HTTP calls, including retries")
    parser.add_argument("--trace-dir", help="Directory for per-run JSONL traces (default: traces beside output)")
    parser.add_argument("--no-ckg", dest="ckg_enabled", action="store_false", default=True,
                        help="Disable deterministic Rust CKG retrieval, routing, and impact analysis (also disables CoSIL and diagnostic enrichment)")
    parser.add_argument("--no-cosil", dest="cosil_enabled", action="store_false", default=True,
                        help="Disable CoSIL frontier tracking, Soft Pruner gating, and reflective alignment")
    parser.add_argument("--topology", choices=_TOPOLOGIES, default=_DEFAULT_CONFIG.ablation.topology,
                        help="Agent orchestration topology: adaptive (default), fixed, or single")
    parser.add_argument("--no-verifier-probe", dest="verifier_probe_enabled", action="store_false", default=True,
                        help="Disable Verifier read-only probe tool")
    parser.add_argument("--no-repair-units", dest="repair_units_enabled", action="store_false", default=True,
                        help="Disable partitioned repair units in Suggester/Fixer")
    parser.add_argument("--no-candidate-comparison", dest="candidate_comparison_enabled", action="store_false", default=True,
                        help="Disable A/B candidate mechanism comparison gate (repair with mechanism A only)")
    parser.add_argument("--no-diag-enrichment", dest="diag_enrichment_enabled", action="store_false", default=True,
                        help="Disable compiler diagnostic slicing and cascade enrichment")
    parser.add_argument("--no-semantic-ckg", dest="semantic_ckg_enabled", action="store_false", default=True,
                        help="Disable Tier-1 receiver/type disambiguation and Tier-2 rustc JSON semantic feedback (falls back to lexical AST CKG)")
    parser.add_argument("--test-compat-mode", choices=("strict", "contract_scoped"),
                        default=_DEFAULT_CONFIG.ablation.test_compat_mode,
                        help="Compatibility policy for untouched pre-existing tests failing after production edits")
    parser.add_argument("--model-name-prefix", default=_ENV_CFG.default_model_name_prefix,
                        help="Prefix for model_name_or_path in output predictions (default: dsh-impr)")
    rust = parser.add_mutually_exclusive_group(required=True)
    rust.add_argument("--dataset", help="Benchmark JSONL containing the selected instance")
    rust.add_argument("--rust-toolchain", help="Explicit evaluation toolchain when dataset metadata is unavailable")
    parser.add_argument("--harness-root", default=str(Path(__file__).resolve().parents[2] / "Rust-bench"),
                        help="Rust-bench harness used for evaluation")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    configure_network_proxy()
    model, api_key, base_url, api_err = _resolve_api_settings(args.api, args.model)
    if api_err:
        parser.error(api_err)
    if args.api_limit is not None:
        if args.api_limit < 1:
            parser.error("--api-limit must be a positive integer")
        api_limit = args.api_limit
    else:
        raw_limit = os.getenv("API_LIMIT")
        try:
            api_limit = _ENV_CFG.default_api_limit if raw_limit is None else int(raw_limit)
            if api_limit < 1:
                raise ValueError
        except ValueError:
            parser.error("API_LIMIT must be a positive integer")
    if args.max_api_calls is not None and args.max_api_calls < 1:
        parser.error("--max-api-calls must be positive")
    max_api_calls = min(api_limit, args.max_api_calls) if args.max_api_calls is not None else api_limit
    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        parser.error("--repo must be an existing directory")
    issue = Path(args.issue_file).read_text(encoding="utf-8")
    output = Path(args.output)
    trace_dir = Path(args.trace_dir) if args.trace_dir else output.parent / "traces"
    cosil_enabled = bool(args.cosil_enabled and args.ckg_enabled)
    diag_enrichment_enabled = bool(args.diag_enrichment_enabled and args.ckg_enabled)
    semantic_ckg_enabled = bool(args.semantic_ckg_enabled and args.ckg_enabled)
    ablation = _ABLAT_CFG(
        topology=args.topology,
        ckg_enabled=args.ckg_enabled,
        cosil_enabled=cosil_enabled,
        verifier_probe_enabled=args.verifier_probe_enabled,
        repair_units_enabled=args.repair_units_enabled,
        candidate_comparison_enabled=args.candidate_comparison_enabled,
        diag_enrichment_enabled=diag_enrichment_enabled,
        semantic_ckg_enabled=semantic_ckg_enabled,
        test_compat_mode=args.test_compat_mode,
    )
    trace = TraceRecorder(trace_dir / f"{uuid.uuid4().hex}.jsonl", secrets=[api_key])
    trace.record("run_start", instance_id=args.instance_id, model=model, repo=str(repo), issue=issue, ablation=asdict(ablation))
    print(f"Trace: {trace.path}", flush=True)
    started = time.perf_counter()
    status = "failed"
    stage = "agent"
    try:
        rust_version = (benchmark_toolchain(args.dataset, args.instance_id, args.harness_root)
                        if args.dataset else args.rust_toolchain)
        run_kwargs = {
            "trace": trace,
            "max_api_calls": max_api_calls,
            "rust_version": rust_version,
            "instance_id": args.instance_id,
            "ckg_enabled": args.ckg_enabled,
            "cosil_enabled": cosil_enabled,
            "ablation": ablation,
        }
        patch = run_agent(repo, issue, model, api_key, base_url, **run_kwargs)
        trace.record("patch", patch=patch)
        stage = "prediction"
        prefix = (args.model_name_prefix or _ENV_CFG.default_model_name_prefix).strip() or _ENV_CFG.default_model_name_prefix
        prediction = {
            "instance_id": args.instance_id,
            "model_name_or_path": f"{prefix}__{model}",
            "model_patch": patch.replace("\r\n", "\n"),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        print(f"Wrote prediction for {args.instance_id} to {output}")
        status = "completed"
    except BaseException as exc:
        trace.record("run_error", stage=stage, error=str(exc), error_type=type(exc).__name__)
        if getattr(exc, "is_api_server_error", False):
            print(f"Aborting task due to persistent API server error: {exc}", file=sys.stderr, flush=True)
            sys.exit(getattr(_trace, "API_SERVER_ERROR_EXIT_CODE", _ENV_CFG.api_server_error_exit_code))
        raise
    finally:
        trace.record("agent_metrics", status=status, elapsed_seconds=time.perf_counter() - started, **trace.metrics())
    trace.record("run_end", status="completed")


if __name__ == "__main__":
    main()
