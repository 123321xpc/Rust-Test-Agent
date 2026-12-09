#!/usr/bin/env python3
"""Run the frozen Jifang validation set against one or more agents."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

def _find_repo_root() -> Path:
    env_root = os.environ.get("RUSTBENCH_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() or (parent / "Rust-bench").is_dir():
            return parent
    return Path.home() / "xpc"


ROOT = _find_repo_root()
HOST_ROOT = Path(os.environ.get("RUSTBENCH_HOST_ROOT") or (Path.home() / "xpc"))
HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("RUSTBENCH_DATA_DIR") or (ROOT / "data"))
AGENTS_DIR = ROOT / "agents"
PYTHON = HOST_ROOT / "envs/rustbench/bin/python"
SWE_PYTHON = HOST_ROOT / "miniconda3/envs/swe-agent/bin/python"
HARNESS = ROOT / "Rust-bench"
SWE = AGENTS_DIR / "swe_agent"
AGENTS = ("swe-agent", "RustForger", "normal", "dsh-impr", "single", "openhands", "agentless", "specrover")
CONTAINER_BASELINE_AGENTS = ("normal", "dsh-impr", "single", "openhands", "agentless", "specrover")
API_PROFILE_PREFIXES = {"yj": "YJ", "aliyun": "ALIYUN", "ollama2": "OLLAMA_2"}
API_PROFILES = tuple(API_PROFILE_PREFIXES)
DEFAULT_API = "yj"
DEFAULT_API_LIMIT = 150
DEFAULT_EVAL_WORKERS = 5
DEFAULT_AGENT_WORKERS = 1
AGENT_DEFAULT_WORKERS = {'dsh-impr': 2}
DEFAULT_DOCKER_CPUS = "16"
DEFAULT_DOCKER_MEMORY = "32g"
DEFAULT_DOCKER_PIDS_LIMIT = "2048"
DEFAULT_CARGO_BUILD_JOBS = "8"
DEFAULT_AGENT_TIMEOUT = 3600
API_SERVER_ERROR_EXIT_CODE = 75
DEFAULT_FALLBACK_PROXY = "http://127.0.0.1:11322"
PROXY = os.environ.get("RUSTBENCH_PROXY", DEFAULT_FALLBACK_PROXY)
PROXY_NAMES = tuple(name for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY")
                    for name in (key, key.lower()))
SET_NAME = "testset"
CACHED_SUITES = ('testset', 'testset10', 'experimentset', 'experiment', 'validation15')
_HARNESS_IMPORT_LOCK = threading.Lock()


def _load_eval_pool_module():
    mod_path = Path(__file__).resolve().with_name("eval_pool.py")
    spec = importlib.util.spec_from_file_location("suite_common_eval_pool", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


eval_pool = _load_eval_pool_module()
SharedEvalSlotPool = eval_pool.SharedEvalSlotPool


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _atomic_write_text(path, content):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        tmp.write_text(content, encoding='utf-8')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json(path, value):
    _atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def write_jsonl(path, rows):
    _atomic_write_text(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def probe_proxy(proxy_url: str | None = None, *, timeout: float = 2.0) -> bool:
    """Return True when the proxy TCP endpoint accepts connections within timeout."""
    raw = (PROXY if proxy_url is None else proxy_url).strip()
    if not raw:
        return False
    parsed = urlsplit(raw if '://' in raw else f'http://{raw}')
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _clear_proxy_env(env: dict[str, str]) -> dict[str, str]:
    for name in (*PROXY_NAMES, 'NETWORK_PROXY', 'RUSTBENCH_FALLBACK_PROXY', 'RUSTBENCH_STRICT_PROXY'):
        env[name] = ''
    return env


def _resolve_runtime_proxy_env(env: dict[str, str]) -> dict[str, str]:
    """Verify strict proxy or degrade unreachable auto-proxy cleanly to direct."""
    resolved = dict(env)
    if resolved.get('RUSTBENCH_STRICT_PROXY') == '1' and resolved.get('NETWORK_PROXY'):
        verify_proxy(resolved)
        return resolved
    active_proxy = resolved.get('NETWORK_PROXY', '').strip()
    if active_proxy and not probe_proxy(active_proxy):
        print(f'[network] Proxy {active_proxy} unreachable; falling back to direct', flush=True)
        _clear_proxy_env(resolved)
    return resolved


def child_env(network='auto'):
    env = os.environ.copy()
    from dotenv import dotenv_values
    env_file = ROOT / '.env' if (ROOT / '.env').is_file() else HOST_ROOT / '.env'
    for key, value in dotenv_values(env_file).items():
        if value is not None:
            env.setdefault(key, value)
    env['DOCKER_HOST'] = 'unix:///var/run/docker.sock'
    if network != 'proxy':
        # Keep Docker's client-side proxy defaults out of this run.
        direct_config = HERE / 'docker-direct-config'
        direct_config.mkdir(exist_ok=True)
        env['DOCKER_CONFIG'] = str(direct_config)
    else:
        env['DOCKER_CONFIG'] = str(HOST_ROOT / 'sweagent-docker-config')
    env['PATH'] = f"{HOST_ROOT}/git-2.43.0/bin:{Path.home()}/.cargo/bin:" + env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = f"{HOST_ROOT}/gcc-12/lib:{HOST_ROOT}/gcc-12/x86_64-conda-linux-gnu/lib:" + env.get('LD_LIBRARY_PATH', '')
    proxy_url = env.get('RUSTBENCH_PROXY', PROXY).strip() or PROXY
    if network == 'direct':
        _clear_proxy_env(env)
    elif network == 'proxy':
        for name in (*PROXY_NAMES, 'NETWORK_PROXY'):
            env[name] = proxy_url
        env['RUSTBENCH_FALLBACK_PROXY'] = ''
        env['RUSTBENCH_STRICT_PROXY'] = '1'
    else:
        raw_fallback = env.get('RUSTBENCH_FALLBACK_PROXY')
        if raw_fallback is not None and not raw_fallback.strip():
            active_proxy = ''
        else:
            candidate = (raw_fallback or proxy_url).strip()
            if probe_proxy(candidate):
                active_proxy = candidate
            else:
                print(f'[network] Proxy {candidate} unreachable; falling back to direct', flush=True)
                active_proxy = ''
        for name in (*PROXY_NAMES, 'NETWORK_PROXY'):
            env[name] = active_proxy
        env['RUSTBENCH_FALLBACK_PROXY'] = active_proxy
        env['RUSTBENCH_STRICT_PROXY'] = ''
    env['NO_PROXY'] = env['no_proxy'] = 'localhost,127.0.0.1,::1,192.168.134.0/24'
    env['LANGCHAIN_OPENAI_TCP_KEEPALIVE'] = '0'
    if SET_NAME in CACHED_SUITES:
        env['RUSTBENCH_CARGO_CACHE_ROOT'] = str(HOST_ROOT / 'cargo-cache')
    return env


def resolve_api_env(env, api=None, model=None):
    """Resolve BASE_URL, API_KEY, and MODEL for the requested API profile."""
    if model is not None and not model.strip():
        raise ValueError('--model must not be empty')
    model_override = model.strip() if model is not None else None
    profile = api.lower() if api is not None else None
    if profile is None and env.get('API_KEY') and (model_override or env.get('MODEL')):
        env['MODEL'] = model_override or env['MODEL']
        return 'env'
    target = profile or DEFAULT_API
    if target not in API_PROFILE_PREFIXES:
        raise ValueError(f'--api must be one of {", ".join(API_PROFILES)}')
    prefix = API_PROFILE_PREFIXES[target]
    base_url = env.get(f'{prefix}_BASE_URL')
    api_key = env.get(f'{prefix}_API_KEY')
    resolved_model = model_override or env.get(f'{prefix}_MODEL')
    if not base_url or not api_key or not resolved_model:
        raise ValueError(
            f'{prefix}_BASE_URL, {prefix}_API_KEY, and {prefix}_MODEL (or --model) must be configured in .env'
        )
    env['BASE_URL'] = base_url
    env['API_KEY'] = api_key
    env['MODEL'] = resolved_model
    return target


def resolve_api_limit(env, api_limit=None):
    """Resolve and validate API_LIMIT for the run environment."""
    if api_limit is not None:
        if isinstance(api_limit, bool) or not isinstance(api_limit, int) or api_limit < 1:
            raise ValueError('--api-limit must be a positive integer')
        env['API_LIMIT'] = str(api_limit)
        return api_limit
    raw = env.get('API_LIMIT')
    if raw is None:
        env['API_LIMIT'] = str(DEFAULT_API_LIMIT)
        return DEFAULT_API_LIMIT
    try:
        limit = int(raw)
        if limit < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError('API_LIMIT must be a positive integer') from exc
    env['API_LIMIT'] = str(limit)
    return limit


def _resolve_positive_int_setting(env, env_key: str, default: int, cli_value=None, *, flag_name: str) -> int:
    if cli_value is not None:
        if isinstance(cli_value, bool) or not isinstance(cli_value, int) or cli_value < 1:
            raise ValueError(f'{flag_name} must be a positive integer')
        return cli_value
    raw = env.get(env_key) if env is not None and env_key in env else os.environ.get(env_key)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        if value < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f'{env_key} must be a positive integer') from exc
    return value


def resolve_eval_workers(env, max_workers=None) -> int:
    """Resolve concurrent evaluation pool workers (CLI > RUSTBENCH_EVAL_WORKERS > 5)."""
    return _resolve_positive_int_setting(
        env, 'RUSTBENCH_EVAL_WORKERS', DEFAULT_EVAL_WORKERS, max_workers,
        flag_name='--eval-workers / --max-workers',
    )


def resolve_agent_workers(env, agent: str, agent_workers=None) -> int:
    """Resolve concurrent repair workers for an agent (CLI > RUSTBENCH_AGENT_WORKERS > per-agent default)."""
    default = AGENT_DEFAULT_WORKERS.get(agent, DEFAULT_AGENT_WORKERS)
    return _resolve_positive_int_setting(
        env, 'RUSTBENCH_AGENT_WORKERS', default, agent_workers,
        flag_name='--agent-workers',
    )


def resolve_eval_pool_dir(env, pool_dir=None) -> Path:
    """Resolve the shared cross-process evaluation pool directory."""
    if pool_dir is not None:
        text = str(pool_dir).strip()
        if not text:
            raise ValueError('--eval-pool-dir must not be empty')
        return Path(text).expanduser()
    raw = (
        env.get('RUSTBENCH_EVAL_POOL_DIR')
        if env is not None and 'RUSTBENCH_EVAL_POOL_DIR' in env
        else os.environ.get('RUSTBENCH_EVAL_POOL_DIR')
    )
    if raw is not None and str(raw).strip():
        return Path(str(raw).strip()).expanduser()
    return HOST_ROOT / 'eval-pool'


def parse_agents_arg(raw_values) -> list[str]:
    """Parse `--agent` values supporting single, comma-separated, repeated flags, and `all`."""
    if isinstance(raw_values, str):
        items = [raw_values]
    else:
        items = list(raw_values or [])
    selected: list[str] = []
    seen: set[str] = set()
    for item in items:
        for token in str(item).split(','):
            name = token.strip()
            if not name:
                raise ValueError('--agent must not contain empty agent names')
            if name == 'all':
                for registered in AGENTS:
                    if registered not in seen:
                        seen.add(registered)
                        selected.append(registered)
                continue
            if name not in AGENTS:
                raise ValueError(f"invalid --agent choice '{name}' (choose from {', '.join((*AGENTS, 'all'))})")
            if name not in seen:
                seen.add(name)
                selected.append(name)
    if not selected:
        raise ValueError('--agent must specify at least one agent')
    return selected


def verify_proxy(env):
    proxy_url = (env.get('NETWORK_PROXY') or env.get('RUSTBENCH_PROXY') or PROXY).strip()
    subprocess.run(['curl', '-fsSI', '-x', proxy_url, 'https://github.com', '--max-time', '10'],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=True)


def preflight(tasks, rows, agents, env):
    """Check the precise cached image and the harness's current image resolution."""
    env_file = ROOT / '.env' if (ROOT / '.env').is_file() else HOST_ROOT / '.env'
    missing = [str(p) for p in (PYTHON, HARNESS, env_file) if not p.exists()]
    if 'swe-agent' in agents:
        missing += [str(p) for p in (SWE_PYTHON, SWE / 'run.py', SWE / 'config/jifang-ripgrep.yaml') if not p.exists()]
    if 'RustForger' in agents:
        missing += [str(p) for p in (AGENTS_DIR / 'rustforger/src/rustforger_main_tracing.py',
                    AGENTS_DIR / 'rustforger/rustforger-tracer/bin/trace_cli') if not p.exists()]
    missing += [str(AGENTS_DIR / a / 'agent.py') for a in agents
                if a in CONTAINER_BASELINE_AGENTS and not (AGENTS_DIR / a / 'agent.py').exists()]
    if missing:
        raise RuntimeError('Required paths missing: ' + ', '.join(missing))
    offline_eval = env.get('RUSTBENCH_EVAL_NETWORK_MODE', '').strip() == 'none'
    cache_tasks = {}
    if SET_NAME in CACHED_SUITES and offline_eval:
        cache_manifest = HOST_ROOT / 'cargo-cache/cache-manifest.json'
        if not cache_manifest.is_file():
            raise RuntimeError('Shared Cargo cache is not initialized; run testset/cache_cargo.py first')
        cache_state = json.loads(cache_manifest.read_text(encoding='utf-8'))
        cache_tasks = cache_state.get('tasks', {})
        cached_ids = {iid for iid, item in cache_tasks.items()
                      if item.get('status') == 'offline_verified'}
        missing_cache = sorted(t['instance_id'] for t in tasks if t['instance_id'] not in cached_ids)
        if missing_cache:
            raise RuntimeError('Tasks missing offline Cargo cache: ' + ', '.join(missing_cache))
    subprocess.run(['docker', '-H', 'unix:///var/run/docker.sock', 'info'], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    sys.path.insert(0, str(HARNESS))
    from swebench.harness.resolve_image import resolve_instance_image_key
    config = str(HARNESS / 'swebench/harness/logs/config.json')
    stale_cache = []
    for task in tasks:
        iid = task['instance_id']
        row = rows[iid]
        if row['base_commit'] != task['base_commit']:
            raise RuntimeError(f'{iid}: dataset base commit differs from the manifest')
        canonical = resolve_instance_image_key(row, config_path=config)
        if canonical != task['image']:
            raise RuntimeError(f'{iid}: harness image {canonical} differs from frozen {task["image"]}')
        actual_id = subprocess.check_output(
            ['docker', '-H', 'unix:///var/run/docker.sock', 'image', 'inspect', '--format', '{{.Id}}', task['image']],
            text=True, env=env, stderr=subprocess.DEVNULL).strip()
        if offline_eval and SET_NAME in CACHED_SUITES:
            recorded_id = (cache_tasks.get(iid) or {}).get('image_id')
            if recorded_id and recorded_id != actual_id:
                stale_cache.append(iid)
    if stale_cache:
        raise RuntimeError('Tasks have stale offline Cargo cache (image rebuilt): ' + ', '.join(sorted(stale_cache)))
    if env.get('RUSTBENCH_STRICT_PROXY') == '1' and env.get('NETWORK_PROXY'):
        verify_proxy(env)


def _resolve_resource_setting(env, key, default):
    """Return an optional container resource limit, treating empty or '0' as disabled."""
    raw = env.get(key) if env is not None and key in env else os.environ.get(key, default)
    if raw is None:
        return None
    value = str(raw).strip()
    return value if value and value != '0' else None


def _resolve_agent_timeout(env) -> int | None:
    """Return optional per-agent execution timeout in seconds ('0' or empty disables)."""
    raw = env.get('RUSTBENCH_AGENT_TIMEOUT') if env is not None and 'RUSTBENCH_AGENT_TIMEOUT' in env else os.environ.get('RUSTBENCH_AGENT_TIMEOUT')
    if raw is None:
        return DEFAULT_AGENT_TIMEOUT
    text = str(raw).strip()
    if not text or text == '0':
        return None
    timeout = int(text)
    if timeout < 1:
        raise ValueError('RUSTBENCH_AGENT_TIMEOUT must be positive or 0')
    return timeout


def _load_harness_configs() -> dict:
    cfg_path = HARNESS / 'swebench/harness/logs/config.json'
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding='utf-8'))


def _task_eval_env_overrides(row: dict, configs: dict | None = None) -> dict[str, str]:
    """Compute canonical evaluation toolchain and feature overrides for any agent container."""
    overrides: dict[str, str] = {}
    if row and row.get('repo') and row.get('version'):
        with _HARNESS_IMPORT_LOCK:
            sys.path.insert(0, str(HARNESS))
            try:
                from swebench.harness.test_spec import evaluation_toolchain_override, resolve_instance_config
            finally:
                if sys.path and sys.path[0] == str(HARNESS):
                    sys.path.pop(0)
        override = evaluation_toolchain_override(row)
        if override:
            overrides['RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE'] = override
        if configs is None:
            configs = _load_harness_configs()
        iid = row.get('instance_id', '')
        if iid and not resolve_instance_config(iid, configs)['all_features']:
            overrides['RUSTBENCH_ALL_FEATURES'] = '0'
    return overrides


def _is_unified_diff(text: str) -> bool:
    return isinstance(text, str) and '--- ' in text and '+++ ' in text and '@@ ' in text


def docker_base(task, env=None, *, container_name: str | None = None, container_label: str | None = None):
    env_file = ROOT / '.env' if (ROOT / '.env').is_file() else HOST_ROOT / '.env'
    args = ['docker', '-H', 'unix:///var/run/docker.sock', 'run', '--rm', '--network', 'host',
            '--env-file', str(env_file)]
    if container_name:
        args += ['--name', container_name]
    if container_label:
        args += ['--label', container_label]
    cpus = _resolve_resource_setting(env, 'RUSTBENCH_DOCKER_CPUS', DEFAULT_DOCKER_CPUS)
    if cpus:
        args += ['--cpus', cpus]
    memory = _resolve_resource_setting(env, 'RUSTBENCH_DOCKER_MEMORY', DEFAULT_DOCKER_MEMORY)
    if memory:
        args += ['--memory', memory]
        memory_swap = _resolve_resource_setting(env, 'RUSTBENCH_DOCKER_MEMORY_SWAP', memory)
        if memory_swap:
            args += ['--memory-swap', memory_swap]
    pids_limit = _resolve_resource_setting(env, 'RUSTBENCH_DOCKER_PIDS_LIMIT', DEFAULT_DOCKER_PIDS_LIMIT)
    if pids_limit:
        args += ['--pids-limit', pids_limit]
    for key in ('MODEL', 'BASE_URL', 'API_KEY', 'GITHUB_TOKEN', 'API_LIMIT'):
        args += ['-e', key]
    values = {'USER': 'root', 'LANGCHAIN_OPENAI_TCP_KEEPALIVE': '0',
              'LD_LIBRARY_PATH': f'{HOST_ROOT}/gcc-12/lib:{HOST_ROOT}/gcc-12/x86_64-conda-linux-gnu/lib',
              'NO_PROXY': 'localhost,127.0.0.1,::1', 'no_proxy': 'localhost,127.0.0.1,::1'}
    cargo_jobs = _resolve_resource_setting(env, 'RUSTBENCH_CARGO_BUILD_JOBS', DEFAULT_CARGO_BUILD_JOBS)
    if cargo_jobs:
        values['CARGO_BUILD_JOBS'] = cargo_jobs
    proxy = env.get('NETWORK_PROXY', '') if env is not None else PROXY
    values.update({name: proxy for name in (*PROXY_NAMES, 'NETWORK_PROXY')})
    values['RUSTBENCH_FALLBACK_PROXY'] = (
        env.get('RUSTBENCH_FALLBACK_PROXY', '') if env is not None else os.environ.get('RUSTBENCH_FALLBACK_PROXY', '')
    )
    cache_root = env.get('RUSTBENCH_CARGO_CACHE_ROOT') if env is not None else None
    if cache_root:
        values['CARGO_NET_OFFLINE'] = 'true'
    for key, value in values.items():
        args += ['-e', f'{key}={value}']
    for path in ('envs/rustbench', 'glibc-2.28-runtime', 'gcc-12'):
        args += ['-v', f'{HOST_ROOT / path}:{HOST_ROOT / path}:ro']
    if cache_root:
        for source, target, mode in (
            ('registry/cache', '/root/.cargo/registry/cache', 'ro'),
            ('registry/src', '/root/.cargo/registry/src', 'rw'),
            ('git', '/root/.cargo/git', 'rw'),
            ('lockfiles', '/cargo-cache/lockfiles', 'ro'),
        ):
            args += ['-v', f'{cache_root}/{source}:{target}:{mode}']
        cache_dir = Path(cache_root)
        for lock_name in ('.package-cache', '.package-cache-mutate'):
            host_lock = cache_dir / lock_name
            try:
                if cache_dir.is_dir():
                    host_lock.touch(exist_ok=True)
            except OSError:
                pass
            if host_lock.is_file() or not cache_dir.exists():
                args += ['-v', f'{cache_root}/{lock_name}:/root/.cargo/{lock_name}:rw']
    return args


def _cleanup_timed_out_container(env, container_name: str | None = None, container_label: str | None = None) -> None:
    if container_name:
        subprocess.run(
            ['docker', '-H', 'unix:///var/run/docker.sock', 'rm', '-f', container_name],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    if container_label:
        listed = subprocess.run(
            ['docker', '-H', 'unix:///var/run/docker.sock', 'ps', '-aq', '--filter', f'label={container_label}'],
            env=env, capture_output=True, text=True, check=False,
        )
        ids = [cid.strip() for cid in (listed.stdout or '').splitlines() if cid.strip()]
        if ids:
            subprocess.run(
                ['docker', '-H', 'unix:///var/run/docker.sock', 'rm', '-f', *ids],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )


def run_logged(
    args,
    log_path,
    cwd,
    env,
    *,
    timeout: int | None = None,
    container_name: str | None = None,
    container_label: str | None = None,
):
    start = time.monotonic()
    with log_path.open('w', encoding='utf-8') as log:
        try:
            if timeout is not None and hasattr(os, 'killpg'):
                proc = subprocess.Popen(
                    args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                try:
                    rc = proc.wait(timeout=timeout)
                    return rc, round(time.monotonic() - start, 2)
                except subprocess.TimeoutExpired:
                    print(f'\nProcess timed out after {timeout} seconds.', file=log, flush=True)
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    _cleanup_timed_out_container(env, container_name=container_name, container_label=container_label)
                    return 124, round(time.monotonic() - start, 2)
            result = subprocess.run(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            return result.returncode, round(time.monotonic() - start, 2)
        except subprocess.TimeoutExpired:
            print(f'\nProcess timed out after {timeout} seconds.', file=log, flush=True)
            _cleanup_timed_out_container(env, container_name=container_name, container_label=container_label)
            return 124, round(time.monotonic() - start, 2)
        except OSError as exc:
            print(f'Could not start process: {exc}', file=log)
            return 127, round(time.monotonic() - start, 2)


def run_baseline(agent, task, row, folder, env, *, configs=None):
    (folder / 'issue.txt').write_text(row['problem_statement'], encoding='utf-8')
    container_name = f"rustbench-{agent}-{uuid.uuid4().hex[:10]}"
    args = docker_base(task, env, container_name=container_name)
    for k, v in _task_eval_env_overrides(row, configs).items():
        args += ['-e', f'{k}={v}']
    agent_path = AGENTS_DIR / agent
    shared_path = AGENTS_DIR / 'shared'
    args += ['-v', f'{agent_path}:{agent_path}:ro', '-v', f'{shared_path}:{shared_path}:ro',
             '-v', f'{HARNESS}:{HARNESS}:ro', '-v', f'{folder}:/run/task:rw']
    # Discard original Git history within the disposable task container.
    if hasattr(os, 'getuid'):
        script = 'rm -rf /testbed/.git /home/"$1"/.git; rm -f /home/fix.patch /home/test.patch; cd /testbed; "$2" "$5" --repo /testbed --instance-id "$3" --issue-file /run/task/issue.txt --rust-toolchain "$4" --harness-root "$6" --output /run/task/prediction.jsonl --trace-dir /run/task/traces ${RUSTBENCH_LOCATE_EXTRA_ARGS:-}; rc=$?; chown -R "$7:$8" /run/task 2>/dev/null || true; exit "$rc"'
        uid_args = [str(os.getuid()), str(os.getgid())]
    else:
        script = 'rm -rf /testbed/.git /home/"$1"/.git; rm -f /home/fix.patch /home/test.patch; cd /testbed; exec "$2" "$5" --repo /testbed --instance-id "$3" --issue-file /run/task/issue.txt --rust-toolchain "$4" --harness-root "$6" --output /run/task/prediction.jsonl --trace-dir /run/task/traces'
        uid_args = []
    if agent == 'dsh-impr' and os.environ.get('RUSTBENCH_LOCATE_EXTRA_ARGS'):
        args += ['-e', f'RUSTBENCH_LOCATE_EXTRA_ARGS={os.environ["RUSTBENCH_LOCATE_EXTRA_ARGS"]}']
    args += ['--entrypoint', '/bin/bash', task['image'], '-c', script, 'runner',
             task['repo'].split('/')[1], str(PYTHON), task['instance_id'], task['rust_toolchain'], str(agent_path / 'agent.py'), str(HARNESS), *uid_args]
    rc, seconds = run_logged(
        args, folder / 'agent.log', ROOT, env,
        timeout=_resolve_agent_timeout(env), container_name=container_name,
    )
    pred = folder / 'prediction.jsonl'
    records = read_jsonl(pred) if pred.exists() else []
    patch = records[0].get('model_patch', '') if len(records) == 1 and records[0].get('instance_id') == task['instance_id'] else ''
    return rc, seconds, patch


def run_rustforger(task, row, folder, env, *, configs=None):
    for d in ('log', 'data'):
        (folder / d).mkdir()
    # Keep the reference data and gold patches out of the container; fall back to dataset problem_statement.
    bug_file = DATA_DIR / 'rb_all_bug_report.json'
    bug_reports = json.loads(bug_file.read_text(encoding='utf-8')) if bug_file.is_file() else {}
    bug_text = bug_reports.get(task['instance_id']) or row.get('problem_statement')
    if bug_text is None:
        raise KeyError(f"{task['instance_id']} missing from rb_all_bug_report.json and dataset row")
    write_json(folder / 'data/rb_all_bug_report.json', {task['instance_id']: bug_text})
    container_name = f"rustbench-rf-{uuid.uuid4().hex[:10]}"
    args = docker_base(task, env, container_name=container_name)
    for k, v in _task_eval_env_overrides(row, configs).items():
        args += ['-e', f'{k}={v}']
    rf_dir = AGENTS_DIR / 'rustforger'
    for source, dest, mode in [
        (rf_dir / 'src', '/RTAgent/src', 'ro'),
        (rf_dir / 'config', '/RTAgent/config', 'ro'),
        (rf_dir / 'rustforger-tracer', '/RTAgent/rustforger-tracer', 'ro'),
        (AGENTS_DIR / 'shared', '/RTAgent/shared', 'ro'),
        (folder / 'data', '/RTAgent/data', 'ro'), (folder / 'log', '/RTAgent/log', 'rw')]:
        args += ['-v', f'{source}:{dest}:{mode}']
    args += ['-e', 'RUSTFORGER_WORKSPACE=/testbed']
    script = r'''set -e
repo="$1"; iid="$2"; python="$3"
mkdir -p /workspace /root/.cargo/bin /home/rust_target
rm -rf /testbed/.git "/home/$repo/.git"
rm -f /home/fix.patch /home/test.patch
cd /testbed
git init -q
git config user.email rustforger@example.com
git config user.name RustForger
printf '/.cargo/\n' >> .git/info/exclude
git add -A && git commit -qm base --allow-empty
cp /RTAgent/rustforger-tracer/bin/trace_cli /root/.cargo/bin/trace_cli
export PATH="/root/.cargo/bin:$PATH" CARGO_TARGET_DIR=/home/rust_target RUSTFLAGS='-A warnings'
if [[ -n "${RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE:-}" ]]; then export RUSTUP_TOOLCHAIN="$RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE"; fi
cd /workspace
set +e
"$python" /RTAgent/src/rustforger_main_tracing.py --instance "$iid"
rc=$?
git -C /testbed diff -- . ':(exclude).cargo' ':(exclude)Cargo.lock' ':(exclude)*.rs.bk' > /RTAgent/log/git_fallback.patch 2>/dev/null || true
exit "$rc"
'''
    args += ['--entrypoint', '/bin/bash', task['image'], '-c', script, 'runner',
             task['repo'].split('/')[1], task['instance_id'], str(PYTHON)]
    rc, seconds = run_logged(
        args, folder / 'agent.log', ROOT, env,
        timeout=_resolve_agent_timeout(env), container_name=container_name,
    )
    result = folder / 'log' / f'rustforger_log_{task["instance_id"]}.json'
    patch = ''
    if result.exists():
        report = json.loads(result.read_text(encoding='utf-8')).get('task_report') or {}
        diffs = report.get('task_modify_files_diff') or {}
        patch = '\n'.join(v for v in diffs.values() if _is_unified_diff(v))
    if not patch.strip() and rc == 0:
        fallback = folder / 'log' / 'git_fallback.patch'
        if fallback.is_file():
            raw_fb = fallback.read_text(encoding='utf-8', errors='replace')
            if _is_unified_diff(raw_fb):
                patch = raw_fb
    return rc, seconds, patch


def run_sweagent(task, row, folder, env, suffix, *, configs=None):
    org, repo = row['repo'].split('/')
    pr = {'org': org, 'repo': repo, 'number': row['pull_number'], 'state': 'closed',
          'title': 'Issue', 'body': '', 'base': {'label': '', 'ref': '', 'sha': row['base_commit']},
          'resolved_issues': [{'number': str((row.get('issue_numbers') or [row['pull_number']])[0]),
                               'title': 'Issue', 'body': row['problem_statement']}],
          'fix_patch': '', 'test_patch': '', 'instance_id': task['instance_id'], 'image_name': task['image']}
    write_jsonl(folder / 'task.jsonl', [pr])
    swe_env = dict(env)
    swe_label = f'rustbench_task={suffix}'
    swe_env['RUSTBENCH_CONTAINER_LABEL'] = swe_label
    swe_env.update(_task_eval_env_overrides(row, configs))
    args = [str(SWE_PYTHON), 'run.py', '--model_name', 'configured', '--pr_file', str(folder / 'task.jsonl'),
            '--workdir', str(folder / 'work'), '--config_file', 'config/jifang-ripgrep.yaml',
            '--pre_build_all_images', 'False', '--remove_image', 'False', '--skip_existing', 'False',
            '--print_config', 'False', '--max_workers_build_image', '1', '--suffix', suffix]
    rc, seconds = run_logged(
        args, folder / 'agent.log', SWE, swe_env,
        timeout=_resolve_agent_timeout(swe_env), container_label=swe_label,
    )
    files = list((SWE / 'trajectories').glob(f'*/*__{suffix}/all_preds.jsonl'))
    if len(files) != 1:
        return rc or 1, seconds, ''
    records = [p for p in read_jsonl(files[0]) if p.get('instance_id') == task['instance_id']]
    return rc, seconds, (records[0].get('prediction') or '') if len(records) == 1 else ''


def evaluate(agent, tasks, folder, run_id, env, workers, timeout, *, retry_infra_errors=True):
    predictions = read_jsonl(folder / 'predictions.jsonl')
    if not any(p['model_patch'] for p in predictions):
        return None
    eval_env = _resolve_runtime_proxy_env(env)
    if SET_NAME in CACHED_SUITES:
        eval_env.setdefault('RUSTBENCH_CARGO_CACHE_ROOT', str(HOST_ROOT / 'cargo-cache'))
    command = [str(PYTHON), '-m', 'swebench.harness.run_evaluation',
               '--dataset_name', str(folder / 'dataset.jsonl'), '--predictions_path', str(folder / 'predictions.jsonl'),
               '--instance_ids', *[t['instance_id'] for t in tasks], '--max_workers', str(workers),
               '--timeout', str(timeout), '--cache_level', 'instance', '--clean', 'False',
               '--force_rebuild', 'False', '--run_id', run_id,
               '--config_path', str(HARNESS / 'swebench/harness/logs/config.json'),
               '--build_image_only', 'False',
               '--retry_infra_errors', 'True' if retry_infra_errors else 'False']
    rc, _ = run_logged(command, folder / 'evaluation.log', HARNESS, eval_env)
    return rc


def evaluate_instance(agent, task, prediction, folder, task_dir, run_id, env, timeout, *, retry_infra_errors=True):
    """Evaluate one instance immediately using an isolated per-task prediction file."""
    if not prediction.get('model_patch'):
        return None
    eval_env = _resolve_runtime_proxy_env(env)
    if SET_NAME in CACHED_SUITES:
        eval_env.setdefault('RUSTBENCH_CARGO_CACHE_ROOT', str(HOST_ROOT / 'cargo-cache'))
    task_dir.mkdir(parents=True, exist_ok=True)
    pred_file = task_dir / 'eval_prediction.jsonl'
    write_jsonl(pred_file, [prediction])
    command = [str(PYTHON), '-m', 'swebench.harness.run_evaluation',
               '--dataset_name', str(folder / 'dataset.jsonl'), '--predictions_path', str(pred_file),
               '--instance_ids', task['instance_id'], '--max_workers', '1',
               '--timeout', str(timeout), '--cache_level', 'instance', '--clean', 'False',
               '--force_rebuild', 'False', '--run_id', run_id,
               '--config_path', str(HARNESS / 'swebench/harness/logs/config.json'),
               '--build_image_only', 'False', '--skip_report', 'True',
               '--retry_infra_errors', 'True' if retry_infra_errors else 'False']
    rc, _ = run_logged(command, task_dir / 'evaluation.log', HARNESS, eval_env)
    return rc


def finalize_eval_report(agent, tasks, folder, run_id, env):
    """Merge per-instance evaluation logs and generate the aggregate harness report."""
    combined_chunks = []
    for task in tasks:
        iid = task['instance_id']
        inst_log = folder / iid / 'evaluation.log'
        if inst_log.is_file():
            combined_chunks.append(f'===== {iid} =====\n' + inst_log.read_text(encoding='utf-8', errors='replace').rstrip() + '\n')
    predictions = read_jsonl(folder / 'predictions.jsonl') if (folder / 'predictions.jsonl').is_file() else []
    if not any(p.get('model_patch') for p in predictions):
        if combined_chunks:
            _atomic_write_text(folder / 'evaluation.log', '\n'.join(combined_chunks))
        return None
    eval_env = dict(env)
    if SET_NAME in CACHED_SUITES:
        eval_env.setdefault('RUSTBENCH_CARGO_CACHE_ROOT', str(HOST_ROOT / 'cargo-cache'))
    report_log = folder / '.report_only.log'
    command = [str(PYTHON), '-m', 'swebench.harness.run_evaluation',
               '--dataset_name', str(folder / 'dataset.jsonl'), '--predictions_path', str(folder / 'predictions.jsonl'),
               '--instance_ids', *[t['instance_id'] for t in tasks], '--max_workers', '1',
               '--cache_level', 'instance', '--clean', 'False',
               '--force_rebuild', 'False', '--run_id', run_id,
               '--config_path', str(HARNESS / 'swebench/harness/logs/config.json'),
               '--build_image_only', 'False', '--report_only', 'True']
    rc, _ = run_logged(command, report_log, HARNESS, eval_env)
    if report_log.is_file():
        combined_chunks.append('===== aggregate_report =====\n' + report_log.read_text(encoding='utf-8', errors='replace').rstrip() + '\n')
        report_log.unlink()
    if combined_chunks:
        _atomic_write_text(folder / 'evaluation.log', '\n'.join(combined_chunks))
    return rc


def compute_agent_source_hashes(agents):
    """Compute per-agent SHA256 digests over all relevant source and config files."""
    sources = {'swe-agent': SWE / 'sweagent', 'RustForger': AGENTS_DIR / 'rustforger/src',
               'normal': AGENTS_DIR / 'normal',
               'dsh-impr': AGENTS_DIR / 'dsh-impr',
               'single': AGENTS_DIR / 'single',
               'openhands': AGENTS_DIR / 'openhands', 'agentless': AGENTS_DIR / 'agentless',
               'specrover': AGENTS_DIR / 'specrover'}
    shared_paths = list((AGENTS_DIR / 'shared').rglob('*.py'))
    hashes = {}
    for agent in agents:
        digest = hashlib.sha256()
        paths = list(sources[agent].rglob('*.py'))
        if agent == 'swe-agent':
            paths += [SWE / 'run.py', SWE / 'config/jifang-ripgrep.yaml', AGENTS_DIR / 'shared/proxy_fallback.py']
        elif agent == 'RustForger':
            paths += list((AGENTS_DIR / 'rustforger/config').rglob('*'))
            paths += [AGENTS_DIR / 'rustforger/rustforger-tracer/bin/trace_cli', AGENTS_DIR / 'shared/proxy_fallback.py']
        elif agent == 'openhands':
            paths += list((AGENTS_DIR / 'openhands/upstream_ref/prompts').rglob('*.j2'))
            paths += shared_paths
        else:
            paths += shared_paths
        for path in sorted(p for p in paths if p.is_file()):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
        hashes[agent] = digest.hexdigest()
    return hashes


def resolve_resume_dir(value):
    """Resolve a `--resume` argument to an existing run directory."""
    candidate = Path(value)
    if candidate.is_dir():
        return candidate.resolve()
    by_id = HERE / 'runs' / value
    if by_id.is_dir():
        return by_id.resolve()
    raise RuntimeError(f'Resume run directory not found: {value}')


def is_task_completed_ok(iid, pred_by_id, status_by_id):
    """Return True when an instance completed with exit code 0, no error, and a saved prediction."""
    st = status_by_id.get(iid)
    return bool(iid in pred_by_id and st is not None and st.get('agent_exit_code') == 0 and not st.get('error'))


def _verify_resume_integrity(run_id, resume_meta, agents):
    """Block resume when agent source hashes or dataset contents differ from the original run."""
    current_hashes = compute_agent_source_hashes(agents)
    recorded_hashes = resume_meta.get('agent_source_sha256') or {}
    for agent in agents:
        if agent not in recorded_hashes:
            raise RuntimeError(
                f"Cannot resume {run_id}: agent '{agent}' is not in run_metadata.json "
                f"(recorded: {', '.join(sorted(recorded_hashes)) or 'none'})"
            )
        if recorded_hashes[agent] != current_hashes[agent]:
            raise RuntimeError(
                f"Cannot resume {run_id}: agent '{agent}' source hash changed "
                f"(recorded={recorded_hashes[agent][:12]}, current={current_hashes[agent][:12]})"
            )
    recorded_ds_hash = resume_meta.get('dataset_sha256')
    dataset_path = DATA_DIR / 'rustbench-all.jsonl'
    if recorded_ds_hash and dataset_path.is_file():
        current_ds_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        if recorded_ds_hash != current_ds_hash:
            raise RuntimeError(
                f'Cannot resume {run_id}: dataset_sha256 changed '
                f'(recorded={recorded_ds_hash[:12]}, current={current_ds_hash[:12]})'
            )


def _needs_evaluation(iid, pred_by_id, report_path, test_output_path):
    """Return True if an instance has a non-empty patch lacking a clean non-infra report."""
    if not (pred_by_id.get(iid) or {}).get('model_patch'):
        return False
    if not report_path.is_file():
        return True
    try:
        data = json.loads(report_path.read_text(encoding='utf-8'))
        if data.get(iid, {}).get('infra_error'):
            return True
    except (OSError, json.JSONDecodeError):
        return True
    return not test_output_path.is_file()


def classify_instance_verdict(iid, status, prediction, report_path, test_output_path):
    """Determine final verdict from report.json, test_output.txt, and agent exit status."""
    if report_path.exists():
        result = json.loads(report_path.read_text(encoding='utf-8'))[iid]
        if result.get('patch_successfully_applied') is False:
            return 'unresolved'
        if test_output_path.exists():
            return 'error' if result.get('error') else ('resolved' if result.get('resolved') else 'unresolved')
        if result.get('error'):
            return 'error'
        return 'evaluation_error'
    if status['agent_exit_code'] != 0 or status['error']:
        return 'agent_error'
    if not prediction['model_patch']:
        return 'no_patch'
    return 'evaluation_error'


def main(suite_dir=None, set_name=None):
    global HERE, SET_NAME
    if suite_dir is not None:
        HERE = Path(suite_dir).resolve()
    if set_name is not None:
        SET_NAME = set_name
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', required=True, action='append',
                        help='Agent(s) to run (comma-separated or repeated); all runs all registered agents')
    parser.add_argument('--api', type=str.lower, choices=API_PROFILES,
                        help=f'API interface from .env to use (default: {DEFAULT_API})')
    parser.add_argument('--model', help='Override the default MODEL value from the selected API interface')
    parser.add_argument('--api-limit', type=int, help=f'Override API_LIMIT from .env (default: {DEFAULT_API_LIMIT})')
    parser.add_argument('--instance', action='append', help=f'Restrict to {SET_NAME} instance ID; repeat for multiple')
    parser.add_argument('--agent-workers', type=int, default=None,
                        help='Concurrent agent workers per agent (default: 2 for dsh-impr, 1 for others, or RUSTBENCH_AGENT_WORKERS)')
    parser.add_argument('--eval-workers', '--max-workers', dest='max_workers', type=int, default=None,
                        help=f'Concurrent evaluation slots in shared pool (default: {DEFAULT_EVAL_WORKERS}, or RUSTBENCH_EVAL_WORKERS)')
    parser.add_argument('--eval-pool-dir', default=None,
                        help='Shared cross-process evaluation pool directory (default: ~/xpc/eval-pool or RUSTBENCH_EVAL_POOL_DIR)')
    parser.add_argument('--timeout', type=int, default=1800, help='Evaluation timeout in seconds (default: 1800)')
    parser.add_argument('--network', choices=('auto', 'proxy', 'direct'), default='auto',
                        help='Network mode for agents and proxy resolution (default: auto, tries 11322 proxy then direct)')
    parser.add_argument('--eval-network', choices=('online', 'offline'), default='online',
                        help='Network mode for evaluation containers (default: online with shared Cargo cache)')
    parser.add_argument('--background', action='store_true', default=True,
                        help='Run in background (default for launcher scripts)')
    parser.add_argument('--foreground', action='store_true',
                        help='Run in foreground directly')
    parser.add_argument('--resume', help='Resume an existing run by run ID or directory path')
    parser.add_argument('--list', action='store_true', help='Print selection and exit without running')
    parser.add_argument('--dry-run', action='store_true', help='Validate dependencies and images without calling agents')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    tasks = manifest['tasks']
    if args.instance and not args.resume:
        unknown = set(args.instance) - {t['instance_id'] for t in tasks}
        if unknown:
            parser.error(f'not in {SET_NAME} set: ' + ', '.join(sorted(unknown)))
        tasks = [t for t in tasks if t['instance_id'] in args.instance]
    try:
        agents = parse_agents_arg(args.agent)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        for t in tasks:
            diff = t['difficulty']
            m = diff.get('metrics', {})
            print(
                f"{diff.get('tier', '?'):6} "
                f"lines={m.get('eff_lines', 0):3d} files={m.get('eff_files', 0):2d} "
                f"hunks={m.get('eff_hunks', 0):2d} anchor={int(bool(m.get('has_anchor')))} "
                f"{t['instance_id']}"
            )
        return 0
    if args.timeout < 1:
        parser.error('--timeout must be positive')
    rows = {r['instance_id']: r for r in read_jsonl(DATA_DIR / 'rustbench-all.jsonl')}
    env = child_env(args.network)
    env['RUSTBENCH_EVAL_NETWORK_MODE'] = 'host' if args.eval_network == 'online' else 'none'
    try:
        active_api = resolve_api_env(env, api=args.api, model=args.model)
        api_limit = resolve_api_limit(env, api_limit=args.api_limit)
        eval_workers = resolve_eval_workers(env, max_workers=args.max_workers)
        agent_workers_by_agent = {
            agent: resolve_agent_workers(env, agent, agent_workers=args.agent_workers)
            for agent in agents
        }
        eval_pool_dir = resolve_eval_pool_dir(env, pool_dir=args.eval_pool_dir)
    except ValueError as exc:
        parser.error(str(exc))
    distinct_agent_workers = set(agent_workers_by_agent.values())
    agent_workers_meta = (
        next(iter(distinct_agent_workers))
        if len(distinct_agent_workers) == 1
        else agent_workers_by_agent
    )
    agent_workers_summary = (
        str(agent_workers_meta)
        if isinstance(agent_workers_meta, int)
        else ','.join(f'{agent}={agent_workers_by_agent[agent]}' for agent in agents)
    )

    run_dir = None
    run_id = None
    resume_meta = None
    full_run_tasks = list(tasks)
    if args.resume:
        run_dir = resolve_resume_dir(args.resume)
        run_id = run_dir.name
        meta_path = run_dir / 'run_metadata.json'
        manifest_path = run_dir / 'manifest.json'
        if not meta_path.is_file() or not manifest_path.is_file():
            raise RuntimeError(f'Cannot resume {run_id}: missing run_metadata.json or manifest.json')
        resume_meta = json.loads(meta_path.read_text(encoding='utf-8'))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest_by_id = {t['instance_id']: t for t in manifest.get('tasks', [])}
        recorded_instances = list(resume_meta.get('instances') or [])
        missing_manifest = [iid for iid in recorded_instances if iid not in manifest_by_id]
        if missing_manifest:
            raise RuntimeError(
                f'Cannot resume {run_id}: instances missing from manifest.json: {", ".join(missing_manifest)}'
            )
        full_run_tasks = [manifest_by_id[iid] for iid in recorded_instances]
        if args.instance:
            unknown = set(args.instance) - set(recorded_instances)
            if unknown:
                parser.error(f'not in resumed run {run_id}: ' + ', '.join(sorted(unknown)))
            tasks = [t for t in full_run_tasks if t['instance_id'] in args.instance]
        else:
            tasks = list(full_run_tasks)

    preflight(tasks, rows, agents, env)
    if args.resume:
        _verify_resume_integrity(run_id, resume_meta, agents)

    if args.dry_run:
        resume_note = f', resume: {run_id}' if args.resume else ''
        print(
            f'Preflight passed: {len(tasks)} cached images, agents: {", ".join(agents)}, '
            f'api: {active_api}, model: {env.get("MODEL")}, api_limit: {api_limit}, '
            f'agent_workers: {agent_workers_summary}, eval_workers: {eval_workers}, '
            f'eval_pool: {eval_pool_dir}, network: {args.network}, '
            f'eval_network: {args.eval_network}{resume_note}'
        )
        return 0
    if not args.resume:
        run_id = SET_NAME + '_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        run_dir = HERE / 'runs' / run_id
        run_dir.mkdir(parents=True)
        write_json(run_dir / 'manifest.json', manifest)
        hashes = compute_agent_source_hashes(agents)
        image_ids = {}
        for task in tasks:
            image_ids[task['instance_id']] = subprocess.check_output(
                ['docker', '-H', 'unix:///var/run/docker.sock', 'image', 'inspect', '--format', '{{.Id}}', task['image']],
                text=True, env=env).strip()
        write_json(run_dir / 'run_metadata.json', {'api': active_api, 'model': env.get('MODEL'), 'api_limit': env.get('API_LIMIT'),
                   'agent_source_sha256': hashes, 'instances': [t['instance_id'] for t in tasks],
                   'image_ids': image_ids, 'dataset_sha256': hashlib.sha256(
                       (DATA_DIR / 'rustbench-all.jsonl').read_bytes()).hexdigest(),
                   'max_workers': eval_workers, 'eval_workers': eval_workers,
                   'eval_pool_dir': str(eval_pool_dir), 'eval_mode': 'streaming',
                   'agent_workers': agent_workers_meta, 'timeout': args.timeout, 'network': args.network,
                   'eval_network': args.eval_network})
    print(f'Run directory: {run_dir} (agent_workers={agent_workers_summary}, eval_workers={eval_workers}, eval_pool={eval_pool_dir})', flush=True)
    harness_configs = _load_harness_configs()
    all_status = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8')) if (args.resume and (run_dir / 'summary.json').is_file()) else {}
    env = _resolve_runtime_proxy_env(env)

    shared_pool = SharedEvalSlotPool(eval_pool_dir, max_workers=eval_workers)
    summary_lock = threading.Lock()
    abort_event = threading.Event()

    def _run_single_agent(agent: str) -> int | None:
        agent_workers = agent_workers_by_agent[agent]
        folder = run_dir / agent
        folder.mkdir(exist_ok=True)
        if not args.resume or not (folder / 'dataset.jsonl').is_file():
            write_jsonl(folder / 'dataset.jsonl', [rows[t['instance_id']] for t in full_run_tasks if t['instance_id'] in rows])
        pred_path = folder / 'predictions.jsonl'
        status_path = folder / 'agent_status.json'
        eval_status_path = folder / 'eval_status.json'
        pred_by_id = (
            {p['instance_id']: p for p in read_jsonl(pred_path) if 'instance_id' in p}
            if (args.resume and pred_path.is_file()) else {}
        )
        status_by_id = (
            {s['instance_id']: s for s in json.loads(status_path.read_text(encoding='utf-8')) if 'instance_id' in s}
            if (args.resume and status_path.is_file()) else {}
        )
        eval_status_by_id = (
            {s['instance_id']: s for s in json.loads(eval_status_path.read_text(encoding='utf-8')) if 'instance_id' in s}
            if (args.resume and eval_status_path.is_file()) else {}
        )
        order_ids = [t['instance_id'] for t in full_run_tasks]
        eval_id = run_id + '_' + agent.replace('-', '_')

        state_lock = threading.Lock()
        api_err_info = {}
        eval_futures = {}

        def _build_outcomes_and_counts():
            aligned = [i for i in order_ids if i in status_by_id and i in pred_by_id]
            preds = [pred_by_id[i] for i in aligned]
            stats = [status_by_id[i] for i in aligned]
            outcomes = []
            for st, pr in zip(stats, preds):
                iid = st['instance_id']
                report = HARNESS / 'logs/run_evaluation' / eval_id / agent / iid / 'report.json'
                test_output = report.parent / 'test_output.txt'
                verdict = classify_instance_verdict(iid, st, pr, report, test_output)
                outcomes.append({**st, 'verdict': verdict, 'report': str(report) if report.exists() else None})
            counts = {key: sum(o['verdict'] == key for o in outcomes)
                      for key in ('resolved', 'unresolved', 'no_patch', 'agent_error', 'evaluation_error', 'error')}
            return preds, stats, outcomes, counts

        def _write_summary_locked(eval_rc=None, eval_error=None):
            with state_lock:
                _, _, outcomes, counts = _build_outcomes_and_counts()
            with summary_lock:
                all_status[agent] = {
                    'evaluation_exit_code': eval_rc,
                    'evaluation_error': eval_error,
                    'counts': counts,
                    'total': len(full_run_tasks),
                    'instances': outcomes,
                }
                write_json(run_dir / 'summary.json', all_status)
            return counts

        def _clear_eval_dir(iid):
            shutil.rmtree(HARNESS / 'logs/run_evaluation' / eval_id / agent / iid, ignore_errors=True)

        def _evaluate_task(task, prediction):
            iid = task['instance_id']
            task_dir = folder / iid
            start = time.monotonic()
            with shared_pool.acquire({'run_id': run_id, 'eval_id': eval_id, 'agent': agent, 'instance_id': iid}) as lease:
                slot_tag = f'[slot {lease.slot + 1}/{lease.pool_size}]'
                print(f'[eval-pool] start {agent}/{iid} {slot_tag}', flush=True)
                try:
                    rc = evaluate_instance(
                        agent, task, prediction, folder, task_dir, eval_id, env, args.timeout,
                        retry_infra_errors=True,
                    )
                    eval_err = None
                except Exception as exc:
                    rc = 1
                    eval_err = f'{type(exc).__name__}: {exc}'
            elapsed = round(time.monotonic() - start, 2)
            with state_lock:
                report = HARNESS / 'logs/run_evaluation' / eval_id / agent / iid / 'report.json'
                test_output = report.parent / 'test_output.txt'
                st = status_by_id.get(iid)
                pr = pred_by_id.get(iid, prediction)
                verdict = classify_instance_verdict(iid, st, pr, report, test_output) if st is not None else 'evaluation_error'
                eval_status_by_id[iid] = {
                    'instance_id': iid,
                    'eval_exit_code': rc,
                    'seconds': elapsed,
                    'verdict': verdict,
                    'error': eval_err,
                }
                write_json(eval_status_path, [eval_status_by_id[i] for i in order_ids if i in eval_status_by_id])
            print(f'[eval-pool] done {agent}/{iid} {slot_tag} verdict={verdict} rc={rc} ({elapsed:.1f}s)', flush=True)
            return rc, eval_err

        def _submit_eval_locked(task, prediction):
            iid = task['instance_id']
            if not prediction.get('model_patch') or iid in eval_futures:
                return
            print(f'[eval-pool] queued {agent}/{iid}', flush=True)
            eval_futures[iid] = eval_executor.submit(_evaluate_task, task, dict(prediction))

        def _run_agent_task(index, task):
            iid = task['instance_id']
            if abort_event.is_set():
                return
            task_dir = folder / iid
            if task_dir.exists():
                try:
                    shutil.rmtree(task_dir)
                except PermissionError:
                    subprocess.run(
                        ['docker', '-H', 'unix:///var/run/docker.sock', 'run', '--rm',
                         '-v', f'{folder}:/clean_parent:rw', '--entrypoint', '/bin/rm',
                         task['image'], '-rf', f'/clean_parent/{iid}'],
                        env=env, check=True,
                    )
            task_dir.mkdir()
            print(f'[{agent} {index + 1}/{len(tasks)}] {iid}', flush=True)
            try:
                if agent == 'swe-agent':
                    suffix = run_id + '_' + str(index)
                    if args.resume and list((SWE / 'trajectories').glob(f'*/*__{suffix}')):
                        suffix = f'{suffix}_r{uuid.uuid4().hex[:6]}'
                    rc, seconds, patch = run_sweagent(task, rows[iid], task_dir, env, suffix, configs=harness_configs)
                elif agent == 'RustForger':
                    rc, seconds, patch = run_rustforger(task, rows[iid], task_dir, env, configs=harness_configs)
                else:
                    rc, seconds, patch = run_baseline(agent, task, rows[iid], task_dir, env, configs=harness_configs)
                error = None
            except Exception as exc:
                rc, seconds, patch, error = 1, 0, '', f'{type(exc).__name__}: {exc}'
            with state_lock:
                patch_bytes = len(patch.encode('utf-8'))
                pred_by_id[iid] = {'instance_id': iid, 'model_name_or_path': agent, 'model_patch': patch}
                status_by_id[iid] = {'instance_id': iid, 'agent_exit_code': rc, 'seconds': seconds,
                                     'patch_bytes': patch_bytes, 'error': error}
                write_jsonl(pred_path, [pred_by_id[i] for i in order_ids if i in pred_by_id])
                write_json(status_path, [status_by_id[i] for i in order_ids if i in status_by_id])
                print(
                    f'[{agent} {index + 1}/{len(tasks)}] done {iid} rc={rc} patch={patch_bytes}B ({seconds:.1f}s)',
                    flush=True,
                )
                _clear_eval_dir(iid)
                if patch:
                    _submit_eval_locked(task, pred_by_id[iid])
                if rc == API_SERVER_ERROR_EXIT_CODE and not api_err_info:
                    api_err_info['iid'] = iid
                    abort_event.set()

        pending_tasks = []
        for index, task in enumerate(tasks):
            iid = task['instance_id']
            if args.resume and is_task_completed_ok(iid, pred_by_id, status_by_id):
                print(f'[{agent} {index + 1}/{len(tasks)}] {iid} (skipped: already completed)', flush=True)
                report = HARNESS / 'logs/run_evaluation' / eval_id / agent / iid / 'report.json'
                test_output = report.parent / 'test_output.txt'
                if _needs_evaluation(iid, pred_by_id, report, test_output):
                    _clear_eval_dir(iid)
                    with state_lock:
                        _submit_eval_locked(task, pred_by_id[iid])
                continue
            pending_tasks.append((index, task))

        if pending_tasks:
            with ThreadPoolExecutor(max_workers=agent_workers) as agent_pool:
                agent_futures = [
                    agent_pool.submit(_run_agent_task, idx, task)
                    for idx, task in pending_tasks
                ]
                for fut in as_completed(agent_futures):
                    fut.result()

        with state_lock:
            pending_eval_futures = list(eval_futures.values())
        eval_rcs = []
        eval_errors = []
        for fut in as_completed(pending_eval_futures):
            inst_rc, inst_err = fut.result()
            if inst_rc is not None:
                eval_rcs.append(inst_rc)
            if inst_err:
                eval_errors.append(inst_err)

        if api_err_info:
            print(
                f'[{agent}] API server 5xx persisted after retries on {api_err_info["iid"]}; stopping run cleanly. '
                f'Resume later with: --agent {agent} --resume {run_id}',
                file=sys.stderr,
                flush=True,
            )
            return API_SERVER_ERROR_EXIT_CODE

        with state_lock:
            predictions, statuses, _, _ = _build_outcomes_and_counts()
            if not pred_path.is_file():
                write_jsonl(pred_path, predictions)
            if not status_path.is_file():
                write_json(status_path, statuses)

        try:
            report_rc = finalize_eval_report(agent, full_run_tasks, folder, eval_id, env)
        except Exception as exc:
            report_rc = 1
            eval_errors.append(f'{type(exc).__name__}: {exc}')

        non_zero_rcs = [rc for rc in eval_rcs if rc not in (None, 0)]
        if non_zero_rcs:
            eval_rc = non_zero_rcs[0]
        elif report_rc is not None:
            eval_rc = report_rc
        elif eval_rcs:
            eval_rc = 0
        else:
            eval_rc = None
        eval_error = '; '.join(eval_errors) if eval_errors else None

        counts = _write_summary_locked(eval_rc=eval_rc, eval_error=eval_error)
        print(f'[{agent}] {counts}; evaluation exit={eval_rc}', flush=True)
        return None

    with ThreadPoolExecutor(max_workers=eval_workers) as eval_executor:
        if len(agents) == 1:
            agent_rc = _run_single_agent(agents[0])
            if agent_rc is not None:
                return agent_rc
        else:
            with ThreadPoolExecutor(max_workers=len(agents)) as multi_agent_pool:
                agent_runs = [multi_agent_pool.submit(_run_single_agent, agent) for agent in agents]
                first_err_rc = None
                for fut in as_completed(agent_runs):
                    res_rc = fut.result()
                    if res_rc is not None and first_err_rc is None:
                        first_err_rc = res_rc
                if first_err_rc is not None:
                    return first_err_rc

    return 1 if any(s['evaluation_exit_code'] not in (None, 0) or
                    any(s['counts'][k] for k in ('agent_error', 'evaluation_error', 'error'))
                    for s in all_status.values()) else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Validation failed: {exc}', file=sys.stderr)
        sys.exit(1)
