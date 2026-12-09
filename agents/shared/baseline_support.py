"""Shared runtime, workspace isolation, Cargo toolchain, and CLI support for integrated baselines."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

_ORIGINAL_SUBPROCESS_RUN = subprocess.run
NETWORK_PROXY = os.environ.get("RUSTBENCH_NETWORK_PROXY", "http://10.70.254.202:11321")
API_PROFILE_PREFIXES = {"yj": "YJ", "aliyun": "ALIYUN", "ollama2": "OLLAMA_2"}


def _load_shared_module(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


_TRACE_MOD = _load_shared_module("shared_agent_trace", "agent_trace.py")
_CONSTRAINTS = _load_shared_module("shared_file_constraints", "file_constraints.py")

TraceRecorder = _TRACE_MOD.TraceRecorder
TraceHTTPClient = _TRACE_MOD.TraceHTTPClient
resolve_llm_timeout = _TRACE_MOD.resolve_llm_timeout
APIServerError = _TRACE_MOD.APIServerError
API_SERVER_ERROR_EXIT_CODE = _TRACE_MOD.API_SERVER_ERROR_EXIT_CODE


def configure_repair_git():
    git_dir = Path.home() / "xpc" / "git-2.43.0" / "bin"
    if (git_dir / "git").is_file():
        os.environ["PATH"] = os.pathsep.join((str(git_dir), os.environ.get("PATH", "")))


def configure_network_proxy():
    """Route outbound requests through the configured LAN proxy unless already set."""
    values = {
        "HTTP_PROXY": NETWORK_PROXY,
        "HTTPS_PROXY": NETWORK_PROXY,
        "ALL_PROXY": NETWORK_PROXY,
        "FTP_PROXY": NETWORK_PROXY,
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    for name, value in values.items():
        os.environ.setdefault(name, value)
        os.environ.setdefault(name.lower(), value)


def _remove_readonly(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def run_shell_command(
    command: str | list[str],
    cwd: Path,
    timeout: int = 120,
    env: dict[str, str] | None = None,
    *,
    shell: bool = True,
) -> subprocess.CompletedProcess:
    """Run a subprocess cleanly with POSIX process-group cleanup on timeout."""
    if subprocess.run is not _ORIGINAL_SUBPROCESS_RUN:
        return subprocess.run(
            command,
            cwd=cwd,
            shell=shell,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
    if sys.platform != "win32":
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            shell=shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            start_new_session=True,
        )
        try:
            stdout_text, stderr_text = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(command, proc.returncode, stdout_text, stderr_text)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise exc
    return subprocess.run(
        command,
        cwd=cwd,
        shell=shell,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def truncate_output(text: str, limit: int = 12000) -> str:
    if len(text) <= limit:
        return text
    head_len = limit // 3
    marker = f"\n... [truncated {len(text) - limit} chars] ...\n"
    tail_len = max(0, limit - head_len - len(marker))
    return text[:head_len] + marker + (text[-tail_len:] if tail_len else "")


def find_repo_crate_names(repo_path: Path) -> list[str]:
    names = []
    repo = Path(repo_path)
    if not repo.is_dir():
        return names
    for root_dir, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in (".git", "target", ".cargo")]
        if "Cargo.toml" in files:
            m_path = Path(root_dir) / "Cargo.toml"
            try:
                content = m_path.read_text(encoding="utf-8", errors="replace")
                m = re.search(r'''\[package\][^\[]*?name\s*=\s*["']([^"']+)["']''', content, re.DOTALL)
                if m:
                    names.append(m.group(1).strip())
            except Exception:
                pass
    return list(dict.fromkeys(names))


def clean_crate_artifacts(target_dir: Path, crate_names: list[str]):
    target_path = Path(target_dir)
    if not target_path.is_dir():
        return
    prefixes = set()
    for name in crate_names:
        clean = name.strip()
        if not clean:
            continue
        prefixes.add(clean.replace("_", "-"))
        prefixes.add(clean.replace("-", "_"))

    def _rm_path(p: Path):
        try:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists() or p.is_symlink():
                p.unlink()
        except Exception:
            pass

    for profile in ("debug", "release"):
        pdir = target_path / profile
        if not pdir.is_dir():
            continue
        for sub, match_lib in ((".fingerprint", True), ("deps", True), ("incremental", False), ("build", False)):
            sdir = pdir / sub
            if not sdir.is_dir():
                continue
            for item in list(sdir.iterdir()):
                for pfx in prefixes:
                    if (
                        item.name == pfx
                        or item.name.startswith(f"{pfx}-")
                        or (match_lib and (item.name.startswith(f"lib{pfx}") or item.name.startswith(f"lib-{pfx}-") or item.name.startswith(f"{pfx}.")))
                    ):
                        _rm_path(item)
                        break
        for item in list(pdir.iterdir()):
            if item.is_file():
                for pfx in prefixes:
                    if item.name.startswith(f"{pfx}-") or item.name.startswith(f"lib{pfx}-"):
                        _rm_path(item)
                        break


def benchmark_toolchain(dataset: str | Path, instance_id: str, harness_root: str | Path) -> str:
    matches = []
    with Path(dataset).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                instance = json.loads(line)
                if instance.get("instance_id") == instance_id:
                    matches.append(instance)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one dataset record for {instance_id}; found {len(matches)}")

    sys.path.insert(0, str(Path(harness_root).resolve()))
    try:
        module = importlib.import_module("swebench.harness.test_spec")
        spec = module.make_test_spec(matches[0])
    finally:
        sys.path.pop(0)
    if spec is None:
        raise ValueError(f"Evaluation harness cannot build a test spec for {instance_id}")
    version = getattr(spec, "rust_version", None)
    if not version:
        for command in spec.repo_script_list or []:
            match = re.search(r"rustup default\s+([A-Za-z0-9_.-]+)", command)
            if match:
                version = match.group(1)
                break
    if not version:
        raise ValueError("Evaluation harness did not specify a Rust toolchain")
    return version


def _default_cargo_cache_root() -> Path:
    explicit_cache = os.environ.get("RUSTBENCH_CARGO_CACHE_DIR", "").strip()
    if explicit_cache:
        return Path(explicit_cache)
    jifang_xpc = Path("/home/xupeicai/xpc")
    if jifang_xpc.is_dir():
        return jifang_xpc / "cache" / "cargo_target"
    return Path.home() / ".cache" / "rustbench" / "cargo_target"


def resolve_repo_cache_key(repo_path: Path | None = None, instance_id: str | None = None) -> str:
    if instance_id:
        match = re.match(r"^(.+?)-\d+$", instance_id.strip())
        key = match.group(1) if match else instance_id.strip()
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_")
        if sanitized:
            return sanitized
    if repo_path is not None:
        name = Path(repo_path).resolve().name
        if name in {"checkout", "testbed"} and Path(repo_path).resolve().parent.name:
            name = Path(repo_path).resolve().parent.name
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
        if sanitized:
            return sanitized
    return "default"


def _seed_target_dir(target_dir: Path, seed_sources: list[Path]) -> bool:
    if any((target_dir / sub).is_dir() for sub in ("debug", "release")):
        return False
    for seed in seed_sources:
        if seed and seed.is_dir() and any((seed / sub).is_dir() for sub in ("debug", "release")):
            try:
                shutil.copytree(seed, target_dir, dirs_exist_ok=True)
                return True
            except Exception:
                continue
    return False


def configure_cargo_cache(
    env: dict[str, str],
    repo_path: Path | None = None,
    instance_id: str | None = None,
    toolchain: str | None = None,
) -> dict[str, str | bool | None]:
    explicit_target = env.get("CARGO_TARGET_DIR", "").strip()
    cache_root = _default_cargo_cache_root()
    if explicit_target:
        target_dir = Path(explicit_target)
    else:
        repo_key = resolve_repo_cache_key(repo_path=repo_path, instance_id=instance_id)
        if toolchain and toolchain.strip():
            tc_sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", toolchain.strip()).strip("_")
            cache_key = f"{repo_key}__{tc_sanitized}" if tc_sanitized else repo_key
        else:
            cache_key = repo_key
        target_dir = cache_root / cache_key

    pre_existing_target = any((target_dir / sub).is_dir() for sub in ("debug", "release"))
    repo_target = (Path(repo_path) / "target") if repo_path is not None else None
    use_clean_repo_target = (
        not explicit_target
        and not pre_existing_target
        and Path("/run/task").is_dir()
        and repo_target is not None
        and repo_target.is_dir()
        and any((repo_target / sub).is_dir() for sub in ("debug", "release"))
        and os.access(repo_target, os.W_OK)
    )
    if use_clean_repo_target:
        target_dir = repo_target
        seeded = True
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        seed_sources = []
        explicit_seed = os.environ.get("RUSTBENCH_CARGO_SEED_DIR", "").strip()
        if explicit_seed:
            seed_sources.append(Path(explicit_seed))
        if repo_path is not None:
            seed_sources.append(Path(repo_path) / "target")
        seeded = _seed_target_dir(target_dir, seed_sources)

    env["CARGO_TARGET_DIR"] = str(target_dir)
    env.setdefault("CARGO_INCREMENTAL", "1")
    if os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip():
        env.setdefault("CARGO_NET_OFFLINE", "true")

    if pre_existing_target:
        crate_names = find_repo_crate_names(repo_path or Path("."))
        if crate_names:
            clean_crate_artifacts(target_dir, crate_names)

    sccache_bin = shutil.which("sccache")
    if not sccache_bin:
        cargo_sccache = Path.home() / ".cargo" / "bin" / ("sccache.exe" if os.name == "nt" else "sccache")
        if cargo_sccache.is_file():
            sccache_bin = str(cargo_sccache)
    if sccache_bin and not env.get("RUSTC_WRAPPER"):
        env["RUSTC_WRAPPER"] = sccache_bin
        sccache_dir = cache_root / "sccache"
        sccache_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("SCCACHE_DIR", str(sccache_dir))

    return {
        "cargo_target_dir": str(target_dir),
        "seeded": seeded,
        "rustc_wrapper": env.get("RUSTC_WRAPPER"),
    }


def prepare_rust_environment(root: Path, benchmark_version: str | None, repo_path: Path | None = None, instance_id: str | None = None):
    root = Path(root)
    env = os.environ.copy()
    env.pop("RUSTUP_TOOLCHAIN", None)
    pinned = next((name for name in ("rust-toolchain.toml", "rust-toolchain") if (root / name).is_file()), None)
    forced_version = env.pop("RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE", "").strip()
    selected_version = forced_version or (benchmark_version if not pinned else None)
    if selected_version:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", selected_version):
            raise ValueError("Invalid benchmark Rust toolchain")
        if forced_version:
            env["RUSTUP_TOOLCHAIN"] = selected_version
        else:
            (root.parent / "rust-toolchain").write_text(selected_version + "\n", encoding="utf-8")
    elif not pinned:
        raise ValueError("A benchmark Rust toolchain is required when the repository does not pin one")

    versions = []
    for executable in ("rustc", "cargo"):
        result = None
        for attempt in range(3):
            try:
                result = subprocess.run(
                    [executable, "--version"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                    check=True,
                )
                break
            except (OSError, subprocess.SubprocessError) as exc:
                detail = getattr(exc, "stderr", "") or str(exc)
                if isinstance(detail, (bytes, bytearray)):
                    detail = detail.decode("utf-8", errors="replace")
                low_detail = detail.lower()
                is_transient = attempt < 2 and any(
                    tok in low_detail
                    for tok in ("could not download file", "unsuccessful status code", "timed out", "connection")
                )
                if is_transient:
                    time.sleep(2)
                    continue
                raise RuntimeError(f"Cannot verify {executable} for the evaluation toolchain: {detail}") from exc
        versions.append(result.stdout.strip())

    if selected_version and re.fullmatch(r"\d+\.\d+\.\d+", selected_version):
        actual = re.match(r"rustc\s+(\S+)", versions[0])
        if not actual or actual.group(1) != selected_version:
            raise RuntimeError(f"Expected rustc {selected_version}, but the isolated checkout reports {versions[0]}")

    rustc_match = re.match(r"rustc\s+(\S+)", versions[0])
    resolved_tc = rustc_match.group(1) if rustc_match else benchmark_version
    cache_info = configure_cargo_cache(
        env,
        repo_path=repo_path or root,
        instance_id=instance_id,
        toolchain=resolved_tc,
    )
    info = {
        "source": "evaluation_override" if forced_version else (pinned or "benchmark"),
        "selected": selected_version,
        "rustc": versions[0],
        "cargo": versions[1],
        **cache_info,
    }
    return env, info


def overlay_cached_lockfiles(state_root: Path, instance_id: str | None) -> list[str]:
    """Copy harness-cached Cargo.lock files into the isolated checkout without tracking them in diffs."""
    iid = (instance_id or "").strip()
    if not iid:
        return []
    lock_root_env = os.environ.get("RUSTBENCH_LOCKFILES_DIR", "").strip()
    if lock_root_env:
        lock_root = Path(lock_root_env)
    else:
        cache_root = os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip()
        lock_root = (Path(cache_root) / "lockfiles") if cache_root else Path("/cargo-cache/lockfiles")
    instance_dir = lock_root / iid
    if not instance_dir.is_dir():
        return []
    root_res = state_root.resolve()
    copied: list[str] = []
    for cached_lock in sorted(instance_dir.rglob("Cargo.lock")):
        if not cached_lock.is_file():
            continue
        rel = cached_lock.relative_to(instance_dir)
        dest = (root_res / rel).resolve()
        try:
            dest.relative_to(root_res)
        except ValueError:
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(cached_lock.read_bytes())
            copied.append(rel.as_posix())
        except OSError:
            continue
    return copied


class IsolatedRepoWorkspace:
    """Isolated working copy of a repository supporting clean diff extraction and Cargo checks."""

    def __init__(self, repo: str | Path, *, prefix: str = "baseline", instance_id: str | None = None, rust_version: str | None = None):
        self._temp = None
        self._custom_workspace = False
        self._repo = Path(repo).resolve(strict=True)
        if not self._repo.is_dir():
            raise ValueError(f"Not a directory: {self._repo}")

        if instance_id and instance_id.strip():
            sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id.strip()).strip("_")
            custom_root = Path(os.environ.get("RUSTBENCH_WORKSPACE_ROOT") or (Path(tempfile.gettempdir()) / f"{prefix}-workspaces"))
            base_dir = custom_root / sanitized
            try:
                if base_dir.exists():
                    shutil.rmtree(base_dir, onerror=_remove_readonly)
                base_dir.mkdir(parents=True, exist_ok=True)
                self._workspace_dir = base_dir
                self.root = base_dir / "checkout"
                self._custom_workspace = True
            except Exception:
                self._temp = tempfile.TemporaryDirectory(prefix=f"{prefix}-")
                self.root = Path(self._temp.name) / "checkout"
                self._custom_workspace = False
        else:
            self._temp = tempfile.TemporaryDirectory(prefix=f"{prefix}-")
            self.root = Path(self._temp.name) / "checkout"

        self._is_git = False
        try:
            def _ignore_root_artifacts(directory: str, names: list[str]) -> set[str]:
                ignored = {".git"} if ".git" in names else set()
                if Path(directory).resolve() == self._repo:
                    ignored.update(name for name in ("target", ".cargo") if name in names)
                return ignored

            shutil.copytree(self._repo, self.root, symlinks=True, ignore=_ignore_root_artifacts)
            cargo_dir = self._repo / ".cargo"
            if cargo_dir.is_dir():
                dest_cargo = self.root / ".cargo"
                dest_cargo.mkdir(parents=True, exist_ok=True)
                for item in cargo_dir.iterdir():
                    dest_item = dest_cargo / item.name
                    if not dest_item.exists() and not dest_item.is_symlink():
                        if item.is_dir():
                            try:
                                dest_item.symlink_to(item.resolve())
                            except OSError:
                                pass
                        else:
                            try:
                                dest_item.write_bytes(item.read_bytes())
                            except OSError:
                                pass
        except Exception:
            if self._temp is not None:
                self._temp.cleanup()
            raise

        self._instance_id = instance_id
        self._overlaid_lockfiles = set(overlay_cached_lockfiles(self.root, instance_id))
        self.originals: dict[Path, tuple[bytes, int] | None] = {}
        self._temp_test_files: set[str] = set()
        self._lock = threading.RLock()
        self.patch = ""

        if shutil.which("git"):
            try:
                subprocess.run(["git", "init", "-q"], cwd=self.root, capture_output=True, check=True)
                exclude_file = self.root / ".git" / "info" / "exclude"
                exclude_file.parent.mkdir(parents=True, exist_ok=True)
                existing_exclude = exclude_file.read_text(encoding="utf-8", errors="replace") if exclude_file.exists() else ""
                nl = "\n" if existing_exclude and not existing_exclude.endswith("\n") else ""
                exclude_lines = "/target/\n/.cargo/\n" + "".join(f"/{lf}\n" for lf in sorted(self._overlaid_lockfiles))
                exclude_file.write_text(existing_exclude + nl + exclude_lines, encoding="utf-8")
                for key, val in (
                    ("core.autocrlf", "false"),
                    ("core.quotepath", "false"),
                    ("user.email", "baseline@example.com"),
                    ("user.name", "Baseline"),
                ):
                    subprocess.run(["git", "config", key, val], cwd=self.root, capture_output=True, check=True)
                subprocess.run(["git", "add", "--all"], cwd=self.root, capture_output=True, check=True)
                subprocess.run(["git", "commit", "-qm", "base", "--allow-empty"], cwd=self.root, capture_output=True, check=True)
                self._is_git = True
            except Exception:
                shutil.rmtree(self.root / ".git", ignore_errors=True)
                self._is_git = False

        self.rust_env = None
        self.rust_info = None
        if rust_version is not None:
            self.rust_env, self.rust_info = prepare_rust_environment(
                self.root,
                rust_version,
                repo_path=self._repo,
                instance_id=instance_id,
            )

    def resolve_path(self, raw_path: str | Path) -> Path:
        root_res = self.root.resolve()
        text = str(raw_path).strip()
        if not text:
            raise ValueError("Path must not be empty")
        # Map container/prompt placeholder prefixes cleanly into the isolated workspace.
        for marker in (str(self.root), "/testbed", "/workspace"):
            norm_m = marker.replace("\\", "/").rstrip("/")
            norm_t = text.replace("\\", "/")
            if norm_t == norm_m:
                return root_res
            if norm_t.startswith(norm_m + "/"):
                sub = norm_t[len(norm_m) + 1 :]
                # Handle OpenHands-style /workspace/<repo_dir>/... prefix if present.
                parts = sub.split("/", 1)
                if marker == "/workspace" and len(parts) == 2 and not (root_res / parts[0]).exists():
                    sub = parts[1]
                elif marker == "/workspace" and len(parts) == 1 and not (root_res / parts[0]).exists():
                    return root_res
                text = sub
                break
        candidate = Path(text)
        target = candidate.resolve() if candidate.is_absolute() else (root_res / candidate).resolve()
        try:
            target.relative_to(root_res)
        except ValueError as exc:
            raise ValueError(f"Path '{raw_path}' is outside workspace '{root_res}'") from exc
        if any(part.lower() == ".git" for part in target.relative_to(root_res).parts):
            raise ValueError("Access to .git is prohibited")
        return target

    def relative_posix(self, path: Path) -> str:
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    def record_original(self, target: Path):
        rel = Path(self.relative_posix(target))
        with self._lock:
            if rel not in self.originals:
                if target.is_file():
                    self.originals[rel] = (target.read_bytes(), stat.S_IMODE(target.stat().st_mode))
                else:
                    self.originals[rel] = None

    def register_temp_test(self, rel_path: str):
        norm = _CONSTRAINTS.normalize_repo_rel_path(rel_path)
        if norm:
            with self._lock:
                self._temp_test_files.add(norm)

    def remove_temp_tests(self):
        with self._lock:
            for rel in list(self._temp_test_files):
                target = self.root / rel
                if target.is_file():
                    try:
                        target.unlink()
                    except OSError:
                        pass
            self._temp_test_files.clear()

    def reset_to_base(self):
        with self._lock:
            if self._is_git:
                subprocess.run(["git", "reset", "--hard", "-q", "HEAD"], cwd=self.root, capture_output=True, check=False)
                subprocess.run(["git", "clean", "-fdq"], cwd=self.root, capture_output=True, check=False)
                if self._overlaid_lockfiles:
                    overlay_cached_lockfiles(self.root, self._instance_id)
                return
            for rel, entry in list(self.originals.items()):
                dest = self.root / rel
                if entry is None:
                    if dest.exists():
                        dest.unlink()
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(entry[0])

    def apply_file_map(self, modified_files: dict[str, str]):
        """Reset workspace to base and write modified file contents (mapping rel_path -> text)."""
        self.reset_to_base()
        for rel_path, content in modified_files.items():
            norm = _CONSTRAINTS.normalize_repo_rel_path(rel_path)
            if not norm or _CONSTRAINTS.is_prohibited_path(norm):
                continue
            target = self.resolve_path(norm)
            self.record_original(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def changed_paths(self) -> list[Path]:
        with self._lock:
            root = self.root.resolve()
            if self._is_git:
                try:
                    raw = subprocess.run(
                        ["git", "-c", "core.quotepath=false", "status", "--porcelain", "-z", "-uall"],
                        cwd=root,
                        capture_output=True,
                        check=True,
                    ).stdout
                    tokens = raw.split(b"\x00")
                    paths = []
                    seen = set()
                    idx = 0
                    while idx < len(tokens):
                        entry = tokens[idx]
                        idx += 1
                        if len(entry) < 4:
                            continue
                        status = entry[:2].decode("ascii", errors="replace")
                        candidates = [entry[3:].decode("utf-8", errors="surrogateescape")]
                        if status[0] in ("R", "C") or status[1] in ("R", "C"):
                            if idx < len(tokens) and tokens[idx]:
                                candidates.append(tokens[idx].decode("utf-8", errors="surrogateescape"))
                                idx += 1
                        for item in candidates:
                            rel = Path(item)
                            if rel.parts and not any(p.lower() == ".git" for p in rel.parts) and rel not in seen:
                                seen.add(rel)
                                paths.append(rel)
                    return sorted(paths, key=lambda p: p.as_posix())
                except Exception:
                    pass

            changed = []
            for relative, original in self.originals.items():
                source = root / relative
                if source.is_file():
                    if original is None or source.read_bytes() != original[0]:
                        changed.append(relative)
                elif original is not None:
                    changed.append(relative)
            return sorted(changed, key=lambda p: p.as_posix())

    def read_original_bytes(self, relative: Path) -> bytes | None:
        with self._lock:
            if relative in self.originals:
                entry = self.originals[relative]
                return entry[0] if entry is not None else None
            root = self.root.resolve()
            if self._is_git:
                res = subprocess.run(["git", "show", f"HEAD:{relative.as_posix()}"], cwd=root, capture_output=True)
                if res.returncode == 0:
                    return res.stdout
                return None
            source = root / relative
            return source.read_bytes() if source.is_file() else None

    def build_patch(self, paths: list[Path]) -> str:
        if not paths:
            return ""
        root = self.root.resolve()
        if self._is_git:
            try:
                posix_paths = [p.as_posix() for p in paths]
                intent_added = []
                for relative in paths:
                    source = root / relative
                    if source.is_file():
                        tracked = subprocess.run(
                            ["git", "ls-files", "--error-unmatch", "--", relative.as_posix()],
                            cwd=root,
                            capture_output=True,
                        ).returncode == 0
                        if not tracked:
                            subprocess.run(
                                ["git", "-c", "core.autocrlf=false", "add", "-N", "--force", "--", relative.as_posix()],
                                cwd=root,
                                capture_output=True,
                                check=True,
                            )
                            intent_added.append(relative.as_posix())
                try:
                    diff = subprocess.run(
                        [
                            "git",
                            "-c",
                            "core.autocrlf=false",
                            "-c",
                            "core.quotepath=false",
                            "diff",
                            "--no-ext-diff",
                            "--no-color",
                            "--binary",
                            "HEAD",
                            "--",
                            *posix_paths,
                        ],
                        cwd=root,
                        capture_output=True,
                        check=True,
                    ).stdout.decode("utf-8", errors="replace")
                finally:
                    if intent_added:
                        subprocess.run(["git", "reset", "-q", "--", *intent_added], cwd=root, capture_output=True)
                return diff
            except Exception:
                pass
        return ""

    def submittable_paths(self) -> list[Path]:
        with self._lock:
            candidates = [
                p
                for p in self.changed_paths()
                if p.as_posix() not in self._temp_test_files
                and p.as_posix() not in self._overlaid_lockfiles
                and not _CONSTRAINTS.is_prohibited_path(p.as_posix())
            ]
            if not candidates:
                return []
            patch = self.build_patch(candidates)
            conflicts = _CONSTRAINTS.detect_inline_test_patch_conflicts(patch, self.read_original_bytes)
            if conflicts:
                bad = {Path(msg.split(": ", 1)[0]) for msg in conflicts}
                candidates = [p for p in candidates if p not in bad]
            return candidates

    def extract_clean_patch(self) -> str:
        with self._lock:
            selected = self.submittable_paths()
            if not selected:
                return ""
            patch = self.build_patch(selected)
            if patch:
                self.patch = patch
            return patch

    def command_env(self) -> dict[str, str]:
        return dict(self.rust_env) if self.rust_env is not None else os.environ.copy()

    def run_shell(self, command: str, cwd: Path | None = None, timeout: int = 180) -> subprocess.CompletedProcess:
        return run_shell_command(command, cwd=cwd or self.root, timeout=timeout, env=self.command_env(), shell=True)

    def cargo_all_features_enabled(self) -> bool:
        return os.environ.get("RUSTBENCH_ALL_FEATURES", "1").strip() != "0"

    def run_cargo_check(self, timeout: int = 300) -> tuple[bool, str]:
        cmd = ["cargo", "check", "--tests", "--message-format=short"]
        if self.cargo_all_features_enabled():
            cmd.append("--all-features")
        if os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip():
            cmd.append("--offline")
        res = run_shell_command(cmd, cwd=self.root, timeout=timeout, env=self.command_env(), shell=False)
        output = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        return res.returncode == 0, output

    def run_cargo_test(
        self,
        *,
        test_target: str | None = None,
        test_filter: str | None = None,
        lib: bool = False,
        timeout: int = 300,
    ) -> tuple[int, str, str]:
        cmd = ["cargo", "test"]
        if test_target:
            cmd.extend(["--test", test_target])
        elif lib:
            cmd.append("--lib")
        if self.cargo_all_features_enabled():
            cmd.append("--all-features")
        if os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip():
            cmd.append("--offline")
        cmd.append("--no-fail-fast")
        if test_filter:
            cmd.extend(["--", test_filter])
        env = self.command_env()
        env.setdefault("RUST_BACKTRACE", "1")
        res = run_shell_command(cmd, cwd=self.root, timeout=timeout, env=env, shell=False)
        return res.returncode, res.stdout or "", res.stderr or ""

    def close(self):
        if getattr(self, "_custom_workspace", False) and hasattr(self, "_workspace_dir"):
            try:
                shutil.rmtree(self._workspace_dir, onerror=_remove_readonly)
            except Exception:
                pass
        elif getattr(self, "_temp", None):
            try:
                self._temp.cleanup()
            except Exception:
                try:
                    shutil.rmtree(self._temp.name, onerror=_remove_readonly)
                except Exception:
                    pass


def resolve_api_settings(api: str | None = None, model_override: str | None = None):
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


def resolve_api_limits(api_limit: int | None, max_api_calls: int | None, *, default_limit: int = 150) -> int:
    if api_limit is not None:
        if api_limit < 1:
            raise ValueError("--api-limit must be a positive integer")
        resolved = api_limit
    else:
        raw_limit = os.getenv("API_LIMIT")
        try:
            resolved = default_limit if raw_limit is None else int(raw_limit)
            if resolved < 1:
                raise ValueError
        except ValueError as exc:
            raise ValueError("API_LIMIT must be a positive integer") from exc
    if max_api_calls is not None:
        if max_api_calls < 1:
            raise ValueError("--max-api-calls must be positive")
        return min(resolved, max_api_calls)
    return resolved


def build_baseline_argparser(description: str, *, default_api_limit: int = 150) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo", required=True, help="Instance repository checked out at its base commit")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--issue-file", required=True, help="UTF-8 file containing the issue description")
    parser.add_argument("--output", required=True, help="Prediction JSONL file (appends one record)")
    parser.add_argument("--api", type=str.lower, choices=tuple(API_PROFILE_PREFIXES), help="API interface from .env to use (default: yj)")
    parser.add_argument("--model", help="Override the default model for the selected API interface")
    parser.add_argument("--api-limit", type=int, default=None, help=f"Override API_LIMIT from .env (default: {default_api_limit})")
    parser.add_argument("--max-api-calls", type=int, default=None, help="Optional lower per-task limit for model HTTP calls, including retries")
    parser.add_argument("--trace-dir", help="Directory for per-run JSONL traces (default: traces beside output)")
    rust = parser.add_mutually_exclusive_group(required=True)
    rust.add_argument("--dataset", help="Benchmark JSONL containing the selected instance")
    rust.add_argument("--rust-toolchain", help="Explicit evaluation toolchain when dataset metadata is unavailable")
    parser.add_argument(
        "--harness-root",
        default=str(Path(__file__).resolve().parents[2] / "Rust-bench"),
        help="Rust-bench harness used for evaluation",
    )
    return parser


def run_cli_main(
    baseline_name: str,
    description: str,
    runner_fn: Callable[..., str],
    *,
    default_api_limit: int = 150,
    argv: list[str] | None = None,
):
    parser = build_baseline_argparser(description, default_api_limit=default_api_limit)
    args = parser.parse_args(argv)
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    configure_network_proxy()
    configure_repair_git()

    model, api_key, base_url, api_err = resolve_api_settings(args.api, args.model)
    if api_err:
        parser.error(api_err)
    try:
        max_api_calls = resolve_api_limits(args.api_limit, args.max_api_calls, default_limit=default_api_limit)
    except ValueError as exc:
        parser.error(str(exc))

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        parser.error("--repo must be an existing directory")
    issue = Path(args.issue_file).read_text(encoding="utf-8")
    output = Path(args.output)
    trace_dir = Path(args.trace_dir) if args.trace_dir else output.parent / "traces"
    trace = TraceRecorder(trace_dir / f"{uuid.uuid4().hex}.jsonl", secrets=[api_key])
    trace.record("run_start", baseline=baseline_name, instance_id=args.instance_id, model=model, repo=str(repo), issue=issue)
    print(f"Trace: {trace.path}", flush=True)

    started = time.perf_counter()
    status = "failed"
    stage = "agent"
    try:
        rust_version = (
            benchmark_toolchain(args.dataset, args.instance_id, args.harness_root)
            if args.dataset
            else args.rust_toolchain
        )
        patch = runner_fn(
            repo=repo,
            issue=issue,
            model=model,
            api_key=api_key,
            base_url=base_url,
            trace=trace,
            max_api_calls=max_api_calls,
            rust_version=rust_version,
            instance_id=args.instance_id,
        )
        trace.record("patch", patch=patch)
        stage = "prediction"
        prediction = {
            "instance_id": args.instance_id,
            "model_name_or_path": f"{baseline_name}__{model}",
            "model_patch": (patch or "").replace("\r\n", "\n"),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        print(f"Wrote prediction for {args.instance_id} to {output}", flush=True)
        status = "completed"
    except BaseException as exc:
        trace.record("run_error", stage=stage, error=str(exc), error_type=type(exc).__name__)
        if getattr(exc, "is_api_server_error", False):
            print(f"Aborting task due to persistent API server error: {exc}", file=sys.stderr, flush=True)
            sys.exit(API_SERVER_ERROR_EXIT_CODE)
        raise
    finally:
        trace.record("agent_metrics", status=status, elapsed_seconds=time.perf_counter() - started, **trace.metrics())
    trace.record("run_end", status="completed")
