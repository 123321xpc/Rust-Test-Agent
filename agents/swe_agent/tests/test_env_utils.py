from __future__ import annotations

import hashlib
import os
import subprocess

import pytest

from sweagent.environment.utils import (
    _MARKDOWN_TRAJECTORY_EMOJI_MAPPING,
    InvalidGithubURL,
    _cargo_cache_config,
    _proxy_environment,
    format_trajectory_markdown,
    get_associated_commit_urls,
    get_instances,
    image_exists,
    is_github_issue_url,
    is_github_repo_url,
    parse_gh_issue_url,
    parse_gh_repo_url,
    remove_triple_backticks,
    specify_languages,
)

_TOKEN = {"token": os.environ.get("GITHUB_TOKEN", "")}


def test_proxy_environment_uses_network_proxy_defaults(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NETWORK_PROXY", "http://proxy.example:8080")

    environment = _proxy_environment()

    assert environment["HTTP_PROXY"] == "http://proxy.example:8080"
    assert environment["http_proxy"] == "http://proxy.example:8080"
    assert environment["HTTPS_PROXY"] == "http://proxy.example:8080"
    assert environment["NO_PROXY"] == "localhost,127.0.0.1,::1"


def test_proxy_environment_preserves_explicit_proxy_values(monkeypatch):
    monkeypatch.setenv("NETWORK_PROXY", "http://default.example:8080")
    monkeypatch.setenv("https_proxy", "http://custom.example:3128")
    monkeypatch.setenv("no_proxy", "internal.example")

    environment = _proxy_environment()

    assert environment["HTTPS_PROXY"] == "http://custom.example:3128"
    assert environment["https_proxy"] == "http://custom.example:3128"
    assert environment["NO_PROXY"] == "internal.example"
    assert environment["no_proxy"] == "internal.example"


def test_format_trajectory_markdown(test_trajectory):
    formatted = format_trajectory_markdown(test_trajectory["trajectory"])
    assert formatted.startswith("<details>")
    assert formatted.endswith("</details>")
    for emoji in _MARKDOWN_TRAJECTORY_EMOJI_MAPPING.values():
        assert emoji in formatted


def test_remove_triple_backticks():
    assert remove_triple_backticks("```") == ""


def test_is_github_repo_url():
    assert is_github_repo_url("https://github.com/princeton-nlp/SWE-agent")
    assert is_github_repo_url("https://github.com/princeton-nlp/SWE-agent/anything")
    assert is_github_repo_url("github.com/princeton-nlp/SWE-agent/anything")
    assert not is_github_repo_url("")
    assert not is_github_repo_url("/path/to/file")


def test_parse_gh_repo_url():
    assert parse_gh_repo_url("https://github.com/princeton-nlp/SWE-agent") == ("princeton-nlp", "SWE-agent")
    assert parse_gh_repo_url("github.com/princeton-nlp/SWE-agent") == ("princeton-nlp", "SWE-agent")
    assert parse_gh_repo_url("github.com/princeton-nlp/SWE-agent/asdfjsdfg") == ("princeton-nlp", "SWE-agent")
    assert parse_gh_repo_url("git@github.com/princeton-nlp/SWE-agent/asdfjsdfg") == ("princeton-nlp", "SWE-agent")


def test_parse_gh_repo_url_fails():
    with pytest.raises(InvalidGithubURL):
        parse_gh_repo_url("adfkj;lasdfl;kj")
    with pytest.raises(InvalidGithubURL):
        parse_gh_repo_url("github.com/")
    with pytest.raises(InvalidGithubURL):
        parse_gh_repo_url("github.com//a/")


def test_parse_gh_issue_url():
    url = "https://github.com/princeton-nlp/SWE-agent/issues/43"
    owner, repo, no = parse_gh_issue_url(url)
    assert owner == "princeton-nlp"
    assert repo == "SWE-agent"
    assert no == "43"


def test_parse_gh_issue_url_fails():
    with pytest.raises(InvalidGithubURL):
        parse_gh_issue_url("https://github.com/a/b")
    with pytest.raises(InvalidGithubURL):
        parse_gh_issue_url("https://github.com/a/b////")


def test_is_from_github_url():
    assert not is_github_issue_url("")
    assert is_github_issue_url("https://github.com/princeton-nlp/SWE-agent/issues/43")


def test_get_associated_commit_urls():
    assoc = get_associated_commit_urls(
        org="princeton-nlp",
        repo="SWE-agent",
        issue_number="41",
        token=os.environ.get("GITHUB_TOKEN", ""),
    )
    assert len(assoc) > 0


def test_get_instance_gh_issue():
    instance = get_instances("https://github.com/klieret/swe-agent-test-repo/issues/1", **_TOKEN)[0]
    compare_with = {
        "repo": "klieret/swe-agent-test-repo",
        "instance_id": "klieret__swe-agent-test-repo-i1",
        "repo_type": "github",
    }
    for key in compare_with:
        assert instance[key] == compare_with[key]
    assert "SyntaxError" in instance["problem_statement"]
    assert len(instance["base_commit"]) > 10
    assert instance["version"]


def clone_repo(tmp_path, repo_url):
    cmd = [
        "git",
        "clone",
        repo_url,
    ]
    subprocess.run(cmd, check=True, cwd=tmp_path)


def test_get_instance_gh_issue_local_repo(tmp_path):
    clone_repo(tmp_path, "https://github.com/klieret/swe-agent-test-repo/")
    instance = get_instances(
        file_path="https://github.com/klieret/swe-agent-test-repo/issues/1",
        repo_path=str(tmp_path / "swe-agent-test-repo"),
        **_TOKEN,
    )[0]
    compare_with = {
        "repo": str(tmp_path.resolve() / "swe-agent-test-repo"),
        "repo_type": "local",
        "instance_id": "klieret__swe-agent-test-repo-i1",
    }
    for key in compare_with:
        assert instance[key] == compare_with[key]
    assert "SyntaxError" in instance["problem_statement"]
    assert len(instance["base_commit"]) > 10
    assert instance["version"]


def test_get_instance_local_issue_local_repo(tmp_path):
    clone_repo(tmp_path, "https://github.com/klieret/swe-agent-test-repo/")
    issue_path = tmp_path / "issue.txt"
    issue_path.write_text("asdf")
    instance = get_instances(
        file_path=str(issue_path),
        repo_path=str(tmp_path / "swe-agent-test-repo"),
    )[0]
    compare_with = {
        "repo": str(tmp_path.resolve() / "swe-agent-test-repo"),
        "repo_type": "local",
        "instance_id": hashlib.sha256(b"asdf").hexdigest()[:6],
        "problem_statement": "asdf",
    }
    for key in compare_with:
        assert instance[key] == compare_with[key]
    assert len(instance["base_commit"]) > 10
    assert instance["version"]


def test_get_instance_gh_issue_gh_repo(tmp_path):
    instance = get_instances(
        file_path="https://github.com/klieret/swe-agent-test-repo/issues/1",
        repo_path="https://github.com/princeton-nlp/SWE-agent",
        **_TOKEN,
    )[0]
    compare_with = {
        "repo": "princeton-nlp/SWE-agent",
        "repo_type": "github",
        "instance_id": "klieret__swe-agent-test-repo-i1",
    }
    for key in compare_with:
        assert instance[key] == compare_with[key]
    assert "SyntaxError" in instance["problem_statement"]
    assert len(instance["base_commit"]) > 10
    assert instance["version"]


def test_get_instance_text_issue_gh_repo(tmp_path):
    instance = get_instances(
        file_path="text://this is a test",
        repo_path="https://github.com/princeton-nlp/SWE-agent",
        **_TOKEN,
    )[0]
    compare_with = {
        "repo": "princeton-nlp/SWE-agent",
        "repo_type": "github",
        "problem_statement": "this is a test",
    }
    for key in compare_with:
        assert instance[key] == compare_with[key]
    assert len(instance["base_commit"]) > 10
    assert instance["version"]


def test_load_instances(test_data_path, caplog):
    test_data_sources = test_data_path / "data_sources"
    examples = list(test_data_sources.iterdir())
    for example in examples:
        get_instances(file_path=str(example), **_TOKEN)


def test_cargo_cache_config_shared_per_repo(tmp_path, monkeypatch):
    cache_root = tmp_path / "shared_cache"
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)

    env_vars, volumes, cli_args = _cargo_cache_config("rustbench/tokio-rs__bytes:pr-253-rust-1.33.0")
    expected_host = str(cache_root / "tokio-rs__bytes")
    assert env_vars == {"CARGO_TARGET_DIR": "/cargo_cache/target"}
    assert volumes == {expected_host: {"bind": "/cargo_cache/target", "mode": "rw"}}
    assert cli_args == ["-v", f"{expected_host}:/cargo_cache/target:rw"]


def test_specify_languages_boundary_matching():
    assert (
        specify_languages(
            "/home/xupeicai/xpc/suites/hardtestset/runs/r1/swe-agent/cargo-generate__cargo-generate-372/task.jsonl"
        )
        == "rust"
    )
    assert (
        specify_languages(
            "/home/xupeicai/xpc/suites/hardtestset/runs/r1/swe-agent/dtolnay__async-trait-227/task.jsonl"
        )
        == "rust"
    )


def test_cargo_cache_config_mounts_shared_registry_when_root_set(tmp_path, monkeypatch):
    cache_dir = tmp_path / "target_cache"
    shared_root = tmp_path / "cargo_cache"
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_ROOT", str(shared_root))
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)

    env_vars, volumes, cli_args = _cargo_cache_config("rustbench/tokio-rs__bytes:pr-253-rust-1.33.0")
    assert env_vars["CARGO_TARGET_DIR"] == "/cargo_cache/target"
    assert env_vars["CARGO_NET_OFFLINE"] == "true"
    assert volumes[str(shared_root / "registry/cache")] == {"bind": "/root/.cargo/registry/cache", "mode": "ro"}
    assert volumes[str(shared_root / "registry/src")] == {"bind": "/root/.cargo/registry/src", "mode": "rw"}
    assert volumes[str(shared_root / "git")] == {"bind": "/root/.cargo/git", "mode": "rw"}
    assert volumes[str(shared_root / ".package-cache")] == {"bind": "/root/.cargo/.package-cache", "mode": "rw"}
    assert volumes[str(shared_root / ".package-cache-mutate")] == {"bind": "/root/.cargo/.package-cache-mutate", "mode": "rw"}
    assert f"{shared_root / 'registry/cache'}:/root/.cargo/registry/cache:ro" in cli_args
    assert f"{shared_root / '.package-cache'}:/root/.cargo/.package-cache:rw" in cli_args
    assert (
        specify_languages(
            "/home/xupeicai/xpc/suites/hardtestset/runs/r1/swe-agent/biomejs__biome-2404/task.jsonl"
        )
        == "rust"
    )
    assert (
        specify_languages(
            "/home/xupeicai/xpc/suites/hardtestset/runs/r1/swe-agent/async-graphql__async-graphql-1524/task.jsonl"
        )
        == "rust"
    )
    assert specify_languages(r"C:\Users\dev\task.jsonl") == "rust"
    assert specify_languages("data/go_verified.jsonl") == "go"
    assert specify_languages("data/go.jsonl") == "go"
    assert specify_languages("/home/xupeicai/xpc/Rust-bench/data/go_verified.jsonl") == "go"
    assert specify_languages("data/c++_verified.jsonl") == "cpp"
    assert specify_languages("data/c-test.jsonl") == "c"
    assert specify_languages("data/js_verified.jsonl") == "javascript"
    assert specify_languages("data/rust_test.jsonl") == "rust"


def test_image_exists_uses_direct_lookup_and_timeout(monkeypatch):
    import docker.errors
    import sweagent.environment.utils as env_utils

    seen = {}

    class DummyImages:
        def get(self, name):
            seen["get"] = name
            if name == "missing":
                raise docker.errors.ImageNotFound("missing")
            return type("Img", (), {"attrs": {"RepoTags": [name], "Created": "now", "Os": "linux", "Architecture": "amd64"}})()

        def list(self, *args, **kwargs):
            raise AssertionError("image_exists should not scan images via list()")

    class DummyClient:
        images = DummyImages()

    def fake_from_env(**kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return DummyClient()

    monkeypatch.setattr(env_utils.docker, "from_env", fake_from_env)
    assert image_exists("rustbench/test:latest") is True
    assert seen == {"timeout": 600, "get": "rustbench/test:latest"}
    assert image_exists("missing") is False


def test_sweagent_containers_enforce_resource_limits_and_drop_privileged_by_default(monkeypatch):
    from types import SimpleNamespace
    import sweagent.environment.utils as env_utils

    for var in (
        "RUSTBENCH_DOCKER_CPUS",
        "RUSTBENCH_DOCKER_MEMORY",
        "RUSTBENCH_DOCKER_MEMORY_SWAP",
        "RUSTBENCH_DOCKER_PIDS_LIMIT",
        "RUSTBENCH_CARGO_BUILD_JOBS",
        "SWE_AGENT_PRIVILEGED",
        "RUSTBENCH_CARGO_CACHE_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)

    popen_cmds = []

    class DummyPopen:
        def __init__(self, cmd, **kwargs):
            popen_cmds.append(cmd)
            self.stdout = None

    monkeypatch.setattr(env_utils.subprocess, "Popen", DummyPopen)
    monkeypatch.setattr(env_utils.time, "sleep", lambda *_: None)
    monkeypatch.setattr(env_utils, "read_with_timeout", lambda *a, **kw: "")

    env_utils._get_non_persistent_container("ctr-nonp", "rustbench/demo:latest")
    cmd = popen_cmds[-1]
    assert "--privileged" not in cmd
    assert cmd[cmd.index("--cpus") + 1] == "16"
    assert cmd[cmd.index("--memory") + 1] == "32g"
    assert cmd[cmd.index("--memory-swap") + 1] == "32g"
    assert cmd[cmd.index("--pids-limit") + 1] == "2048"
    assert "CARGO_BUILD_JOBS=8" in cmd

    run_calls = []

    class DummyContainers:
        def list(self, **kwargs):
            return []

        def run(self, image, **kwargs):
            run_calls.append((image, kwargs))
            return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(env_utils, "_docker_client", lambda: SimpleNamespace(containers=DummyContainers()))
    monkeypatch.setattr(env_utils, "get_background_pids", lambda *_: ([("10", "bash")], []))
    env_utils._get_persistent_container("ctr-pers", "rustbench/demo:latest", persistent=True)
    _, run_kwargs = run_calls[-1]
    assert "privileged" not in run_kwargs
    assert run_kwargs["nano_cpus"] == 16_000_000_000
    assert run_kwargs["mem_limit"] == "32g"
    assert run_kwargs["memswap_limit"] == "32g"
    assert run_kwargs["pids_limit"] == 2048
    assert run_kwargs["environment"]["CARGO_BUILD_JOBS"] == "8"
    assert "--privileged" not in popen_cmds[-1]
