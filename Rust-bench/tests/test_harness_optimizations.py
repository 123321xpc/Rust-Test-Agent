from pathlib import Path

from swebench.collect.utils import split_pr_patch
from swebench.harness import grading
from swebench.harness.constants import APPLY_PATCH_PASS, DetailedResolvedStatus
from swebench.harness.test_spec import make_eval_script_list_wo_features
from swebench.harness.utils import sanitize_model_patch


def test_sanitize_model_patch_strips_cargo_and_backup_artifacts():
    patch = (
        "diff --git a/.cargo/config b/.cargo/config\n"
        "--- a/.cargo/config\n"
        "+++ b/.cargo/config\n"
        "@@ -1,2 +1,4 @@\n"
        " [build]\n"
        "+[source.crates-io]\n"
        "+replace-with = 'lts'\n"
        "diff --git a/aya/src/lib.rs b/aya/src/lib.rs\n"
        "--- a/aya/src/lib.rs\n"
        "+++ b/aya/src/lib.rs\n"
        "@@ -1,1 +1,1 @@\n"
        "-old();\n"
        "+new();\n"
        "diff --git a/Cargo.lock b/Cargo.lock\n"
        "--- a/Cargo.lock\n"
        "+++ b/Cargo.lock\n"
        "@@ -1,1 +1,1 @@\n"
        "-a\n"
        "+b\n"
    )
    cleaned = sanitize_model_patch(patch)
    assert ".cargo/config" not in cleaned
    assert "Cargo.lock" not in cleaned
    assert "aya/src/lib.rs" in cleaned

    only_noise = (
        "diff --git a/.cargo/config.toml b/.cargo/config.toml\n"
        "--- a/.cargo/config.toml\n"
        "+++ b/.cargo/config.toml\n"
        "@@ -1,1 +1,1 @@\n"
        "-a\n"
        "+b\n"
    )
    assert sanitize_model_patch(only_noise) == ""

    manifest_and_lock = (
        "diff --git a/Cargo.toml b/Cargo.toml\n"
        "--- a/Cargo.toml\n"
        "+++ b/Cargo.toml\n"
        "@@ -1,1 +1,1 @@\n"
        "-old = \"1\"\n"
        "+new = \"2\"\n"
        "diff --git a/Cargo.lock b/Cargo.lock\n"
        "--- a/Cargo.lock\n"
        "+++ b/Cargo.lock\n"
        "@@ -1,1 +1,1 @@\n"
        "-old\n"
        "+new\n"
    )
    kept_both = sanitize_model_patch(manifest_and_lock)
    assert "Cargo.toml" in kept_both
    assert "Cargo.lock" in kept_both


def test_eval_script_wo_features_avoids_chmod_755_and_ignores_filemode(tmp_path, monkeypatch):
    cmd_dir = tmp_path / "aya-rs__aya"
    cmd_dir.mkdir()
    (cmd_dir / "aya-rs__aya-431.json").write_text('["cargo test"]', encoding="utf-8")
    monkeypatch.setattr("swebench.harness.test_spec.TEST_COMMANDS_DIR", str(tmp_path))

    cmds = make_eval_script_list_wo_features(
        instance={"instance_id": "aya-rs__aya-431", "repo": "aya-rs/aya"},
        specs={},
        env_name="testbed",
        repo_directory="/testbed",
        base_commit="deadbeef",
        test_patch="",
        tests_changed=[],
        time="2023-01-01",
    )
    script = "\n".join(cmds)
    assert "chmod -R 755" not in script
    assert "git config core.fileMode false" in script


def test_btf_sysfs_test_skipped_only_when_host_lacks_btf(tmp_path):
    log_fp = tmp_path / "run_instance.log"
    out_fp = tmp_path / "test_output.txt"
    # Use a directory name structured like <repo>__<name>-<pr> so get_logs_eval finds cargo parser
    inst_dir = tmp_path / "aya-rs__aya-431"
    inst_dir.mkdir()
    log_fp = inst_dir / "run_instance.log"
    out_fp = inst_dir / "test_output.txt"
    log_fp.write_text(f"{APPLY_PATCH_PASS} via git apply\n", encoding="utf-8")
    out_fp.write_text(
        "test maps::hash_map::tests::test_ok ... ok\n"
        "test obj::btf::btf::tests::test_read_btf_from_sys_fs ... FAILED\n"
        'called `Result::unwrap()` on an `Err` value: FileError { path: "/sys/kernel/btf/vmlinux", '
        'error: Os { code: 2, kind: NotFound, message: "No such file or directory" } }\n',
        encoding="utf-8",
    )

    sm_no_btf, found = grading.get_logs_eval(str(log_fp), str(out_fp), btf_available=False)
    assert found
    assert sm_no_btf["obj::btf::btf::tests::test_read_btf_from_sys_fs"] == "SKIPPED"
    report = grading.get_eval_tests_report(
        sm_no_btf,
        {"FAIL_TO_PASS": ["maps::hash_map::tests::test_ok", "obj::btf::btf::tests::test_read_btf_from_sys_fs"], "PASS_TO_PASS": []},
    )
    assert grading.classify_detailed_status(report) == DetailedResolvedStatus.RESOLVED.value

    sm_with_btf, _ = grading.get_logs_eval(str(log_fp), str(out_fp), btf_available=True)
    assert sm_with_btf["obj::btf::btf::tests::test_read_btf_from_sys_fs"] == "FAILED"

    out_fp_sub = inst_dir / "test_output_subcrate.txt"
    out_fp_sub.write_text(
        "test util::tests::test_parse_kernel_version_string ... ok\n"
        "test btf::btf::tests::test_read_btf_from_sys_fs ... FAILED\n"
        'called `Result::unwrap()` on an `Err` value: FileError { path: "/sys/kernel/btf/vmlinux", '
        'error: Os { code: 2, kind: NotFound, message: "No such file or directory" } }\n',
        encoding="utf-8",
    )
    sm_sub_no_btf, _ = grading.get_logs_eval(str(log_fp), str(out_fp_sub), btf_available=False)
    assert sm_sub_no_btf["btf::btf::tests::test_read_btf_from_sys_fs"] == "SKIPPED"


def test_split_pr_patch_keeps_production_hunks_with_test_substrings_in_patch():
    pr_diff = (
        "diff --git a/src/round.rs b/src/round.rs\n"
        "--- a/src/round.rs\n"
        "+++ b/src/round.rs\n"
        "@@ -1,1 +1,6 @@\n"
        " use core::ops::Add;\n"
        "+#[cfg(any(feature = \"std\", test))]\n"
        "+use std;\n"
        "+pub trait DurationRound: Sized {\n"
        "+    fn duration_round(self) -> Self;\n"
        "+}\n"
        "@@ -80,2 +85,4 @@ mod tests {\n"
        "     #[test]\n"
        "     fn old_test() {}\n"
        "+    #[test]\n"
        "+    fn new_test() {}\n"
    )
    fix_patch, test_patch = split_pr_patch(pr_diff)
    assert "pub trait DurationRound" in fix_patch
    assert "pub trait DurationRound" not in test_patch
    assert "fn new_test" in test_patch
    assert "fn new_test" not in fix_patch


def test_classify_detailed_status_distinguishes_compile_error_and_regression(tmp_path):
    report = {
        "FAIL_TO_PASS": {"success": [], "failure": ["test_a"]},
        "PASS_TO_PASS": {"success": [], "failure": []},
    }
    assert grading.classify_detailed_status(report, compile_failed=True) == DetailedResolvedStatus.COMPILE_ERROR.value
    assert grading.classify_detailed_status(report, compile_failed=False) == DetailedResolvedStatus.NO_OP.value

    report_all_p2p_unrun = {
        "FAIL_TO_PASS": {"success": [], "failure": ["test_a"]},
        "PASS_TO_PASS": {"success": [], "failure": ["test_b"]},
    }
    assert grading.classify_detailed_status(report_all_p2p_unrun, compile_failed=True) == DetailedResolvedStatus.COMPILE_ERROR.value

    report_partial_p2p = {
        "FAIL_TO_PASS": {"success": [], "failure": ["test_a"]},
        "PASS_TO_PASS": {"success": ["test_ok"], "failure": ["test_b"]},
    }
    assert grading.classify_detailed_status(report_partial_p2p, compile_failed=True) == DetailedResolvedStatus.REGRESSION.value

    subproc_err = tmp_path / "subproc_err.txt"
    subproc_err.write_text('thread \'t\' panicked at \'Compile("error: could not compile `dep`")\'', encoding="utf-8")
    assert not grading.has_rust_compile_error(subproc_err)

    real_err = tmp_path / "real_err.txt"
    real_err.write_text("error[E0433]: failed\nerror: aborting due to 2 previous errors\n", encoding="utf-8")
    assert grading.has_rust_compile_error(real_err)


def test_eval_script_offline_git_identity_and_lock_guard(tmp_path, monkeypatch):
    import json
    from swebench.harness import test_spec

    cmd_dir = tmp_path / "org__repo"
    cmd_dir.mkdir()
    (cmd_dir / "org__repo-1.json").write_text(
        json.dumps([
            "cargo test --no-fail-fast --locked",
            "cargo test --frozen --all-features --test extra",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(test_spec, "TEST_COMMANDS_DIR", str(tmp_path))
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_ROOT", "/tmp/cache")

    instance = {
        "repo": "org/repo",
        "instance_id": "org__repo-1",
    }
    eval_list = test_spec.make_eval_script_list(
        instance, {}, "testbed", "/testbed", "abc123", "", [], 0
    )
    wo_list = test_spec.make_eval_script_list_wo_features(
        instance, {}, "testbed", "/testbed", "abc123", "", [], 0
    )

    for script_cmds in (eval_list, wo_list):
        joined = "\n".join(script_cmds)
        assert "--frozen" not in joined
        assert "cargo test --offline --no-fail-fast" in joined
        assert 'export USER="${USER:-root}"' in joined
        assert 'git config --global --get user.email' in joined
        assert 'git config --global --get user.name' in joined
    assert "cargo test --offline --all-features --test extra" in "\n".join(eval_list)
    assert "cargo test --offline --test extra" in "\n".join(wo_list)
    assert "--all-features" not in "\n".join(wo_list)

    spec = test_spec.TestSpec(
        instance_id="org__repo-1",
        repo="org/repo",
        version="0.1",
        repo_script_list=[],
        pre_run_list=[],
        eval_script_list=eval_list,
        env_script_list=[],
        arch="x86_64",
        cargo_toml="",
        FAIL_TO_PASS=[],
        PASS_TO_PASS=[],
        tests_changed=[],
        image_tag="latest",
        base_commit="abc123",
    )
    rendered = spec.eval_script
    assert "export CARGO_NET_OFFLINE=true" in rendered
    assert 'git -C /workspace status --porcelain -- "$relative"' in rendered

    monkeypatch.delenv("RUSTBENCH_CARGO_CACHE_ROOT", raising=False)
    online_cmds = test_spec._make_offline_test_commands(["cargo test --no-fail-fast"])
    assert "--locked" in online_cmds[0]

    ast_dir = tmp_path / "asterinas__asterinas"
    ast_dir.mkdir()
    (ast_dir / "asterinas__asterinas-1138.json").write_text('["cargo test"]', encoding="utf-8")
    ast_instance = {"repo": "asterinas/asterinas", "instance_id": "asterinas__asterinas-1138"}
    for fn in (test_spec.make_eval_script_list, test_spec.make_eval_script_list_wo_features):
        cmds = fn(ast_instance, {}, "testbed", "/testbed", "deadbeef", "diff --git a/a.rs b/a.rs\n", [], 0)
        assert any("rm -rf /testbed/osdk/my-first-os" in cmd for cmd in cmds)


def test_build_container_applies_resource_limits_and_offline_cache_isolation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from swebench.harness import docker_build

    cache_root = tmp_path / "cargo-cache"
    for sub in ("registry/cache", "registry/src", "git", "lockfiles"):
        (cache_root / sub).mkdir(parents=True)

    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_ROOT", str(cache_root))
    for var in (
        "RUSTBENCH_EVAL_CPUS",
        "RUSTBENCH_EVAL_MEMORY",
        "RUSTBENCH_EVAL_MEMORY_SWAP",
        "RUSTBENCH_EVAL_PIDS_LIMIT",
        "RUSTBENCH_EVAL_CARGO_BUILD_JOBS",
        "RUSTBENCH_EVAL_TMPFS_SIZE",
        "RUSTBENCH_EVAL_NETWORK_MODE",
    ):
        monkeypatch.delenv(var, raising=False)

    created = []

    class DummyClient:
        class containers:
            @staticmethod
            def create(**kwargs):
                created.append(kwargs)
                return SimpleNamespace(id="cid-1", name=kwargs["name"])

    monkeypatch.setattr(docker_build, "build_instance_image", lambda *a, **kw: None)
    spec = SimpleNamespace(
        instance_id="org__repo-1",
        repo="org/repo",
        version="0.1",
        instance_image_key="rustbench/org__repo:pr-1",
        platform="linux/x86_64",
        get_instance_container_name=lambda run_id: f"rustb.eval.org__repo-1.{run_id}",
    )

    docker_build.build_container(spec, DummyClient(), "run1", logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None), nocache=False)
    kwargs = created[-1]
    assert "tmpfs" not in kwargs
    assert kwargs["init"] is True
    assert kwargs["mem_limit"] == "16g"
    assert kwargs["memswap_limit"] == "16g"
    assert kwargs["nano_cpus"] == 8_000_000_000
    assert kwargs["pids_limit"] == 2048
    assert kwargs["network_mode"] == "none"
    assert kwargs["environment"] == {"CARGO_BUILD_JOBS": "4", "CARGO_NET_OFFLINE": "true"}
    assert kwargs["volumes"][f"{cache_root}/registry/cache"] == {"bind": "/root/.cargo/registry/cache", "mode": "ro"}
    assert kwargs["volumes"][f"{cache_root}/.package-cache"] == {"bind": "/root/.cargo/.package-cache", "mode": "rw"}
    assert kwargs["volumes"][f"{cache_root}/.package-cache-mutate"] == {"bind": "/root/.cargo/.package-cache-mutate", "mode": "rw"}
    assert (cache_root / ".package-cache").is_file()
    assert (cache_root / ".package-cache-mutate").is_file()

    monkeypatch.setenv("RUSTBENCH_EVAL_TMPFS_SIZE", "12g")
    monkeypatch.setenv("RUSTBENCH_EVAL_MEMORY", "0")
    monkeypatch.setenv("RUSTBENCH_EVAL_CPUS", "0")
    monkeypatch.setenv("RUSTBENCH_EVAL_PIDS_LIMIT", "0")
    monkeypatch.setenv("RUSTBENCH_EVAL_CARGO_BUILD_JOBS", "0")
    docker_build.build_container(spec, DummyClient(), "run2", logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None), nocache=False)
    disabled = created[-1]
    assert disabled["tmpfs"] == {"/workspace": "size=12g,exec"}
    for key in ("mem_limit", "memswap_limit", "nano_cpus", "pids_limit"):
        assert key not in disabled
    assert "CARGO_BUILD_JOBS" not in disabled["environment"]


def test_docker_utils_defaults_to_11322_proxy_and_falls_back_to_direct(monkeypatch):
    from swebench.harness import docker_utils

    for key in (
        "NETWORK_PROXY", "RUSTBENCH_PROXY", "RUSTBENCH_STRICT_PROXY",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    assert docker_utils.DEFAULT_EVAL_PROXY == "http://127.0.0.1:11322"

    monkeypatch.setattr(docker_utils, "_probe_proxy", lambda url, timeout=2.0: url == "http://127.0.0.1:11322")
    env_proxy = docker_utils.network_proxy_environment()
    assert env_proxy["HTTP_PROXY"] == "http://127.0.0.1:11322"
    assert env_proxy["https_proxy"] == "http://127.0.0.1:11322"

    monkeypatch.setattr(docker_utils, "_probe_proxy", lambda url, timeout=2.0: False)
    assert docker_utils.network_proxy_environment() == {}

    monkeypatch.setenv("NETWORK_PROXY", "")
    monkeypatch.setattr(docker_utils, "_probe_proxy", lambda url, timeout=2.0: True)
    assert docker_utils.network_proxy_environment() == {}


def test_exec_run_with_timeout_caps_bytes_decodes_utf8_and_kills_on_timeout():
    import time
    from types import SimpleNamespace
    from swebench.harness import docker_utils

    class DummyContainer:
        def __init__(self, chunks, exit_code=0, delay=0.0):
            self.id = "cid"
            self.exec_calls = []
            self.closed = False
            self._chunks = chunks
            self._exit_code = exit_code
            self._delay = delay
            self.client = SimpleNamespace(api=self)

        def exec_create(self, cid, cmd):
            return {"Id": "eid"}

        def exec_start(self, eid, stream=True):
            outer = self

            class Stream:
                def __iter__(self_inner):
                    for chunk in outer._chunks:
                        if outer._delay:
                            time.sleep(outer._delay)
                        if outer.closed:
                            break
                        yield chunk

                def close(self_inner):
                    outer.closed = True

            return Stream()

        def exec_inspect(self, eid):
            return {"ExitCode": self._exit_code, "Pid": 999999}

        def exec_run(self, cmd, detach=False):
            self.exec_calls.append((cmd, detach))

    c_trunc = DummyContainer([b"\xff\xfehello ", b"world", b"!" * 20])
    out, timed_out, _, exit_code = docker_utils.exec_run_with_timeout(c_trunc, "/bin/bash /eval.sh", timeout=5, max_bytes=10)
    assert not timed_out
    assert exit_code == 0
    assert "hello" in out
    assert "[Output truncated at 10 bytes]" in out

    c_hang = DummyContainer([b"start\n", b"hang\n"], delay=0.2)
    _, timed_out2, _, _ = docker_utils.exec_run_with_timeout(c_hang, "/bin/bash /eval.sh", timeout=0.05)
    assert timed_out2
    assert c_hang.closed
    assert any("/proc/[0-9]*" in str(cmd) for cmd, _ in c_hang.exec_calls)


def test_eval_script_preserves_signal_137_across_reset(tmp_path, monkeypatch):
    import json
    import subprocess
    from swebench.harness import test_spec

    cmd_dir = tmp_path / "org__repo"
    cmd_dir.mkdir()
    (cmd_dir / "org__repo-1.json").write_text(json.dumps(["cargo test"]), encoding="utf-8")
    monkeypatch.setattr(test_spec, "TEST_COMMANDS_DIR", str(tmp_path))
    monkeypatch.delenv("RUSTBENCH_CARGO_CACHE_ROOT", raising=False)

    cmds = test_spec.make_eval_script_list(
        {"repo": "org/repo", "instance_id": "org__repo-1"}, {}, "testbed", "/testbed", "abc", "", [], 0
    )
    script = "\n".join(cmds)
    assert "mkdir -p /workspace" in script
    assert "_eval_fatal_rc=0" in script
    assert "_eval_fatal_rc=$_rc" in script

    # Verify guard behavior directly in bash: rc=101 passes through to reset (exit 0), rc=137 exits 137 after reset.
    guarded_101 = "\n".join(["set -uxo pipefail", *test_spec._guard_eval_test_commands(["(exit 101)"]), "echo RESET_RAN", 'if (( ${_eval_fatal_rc:-0} != 0 )); then exit "$_eval_fatal_rc"; fi'])
    res_101 = subprocess.run(["bash", "-c", guarded_101], capture_output=True, text=True)
    assert res_101.returncode == 0
    assert "RESET_RAN" in res_101.stdout

    guarded_137 = "\n".join(["set -uxo pipefail", *test_spec._guard_eval_test_commands(["(exit 137)"]), "echo RESET_RAN", 'if (( ${_eval_fatal_rc:-0} != 0 )); then exit "$_eval_fatal_rc"; fi'])
    res_137 = subprocess.run(["bash", "-c", guarded_137], capture_output=True, text=True)
    assert res_137.returncode == 137
    assert "RESET_RAN" in res_137.stdout


def test_run_instance_detects_oom_and_resets_before_tier4_repaired_patch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from swebench.harness import constants, run_evaluation

    monkeypatch.setattr(run_evaluation, "RUN_EVALUATION_LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(run_evaluation, "INSTANCE_IMAGE_BUILD_DIR", tmp_path / "build")
    monkeypatch.setattr(run_evaluation, "copy_to_container", lambda *a, **kw: None)
    monkeypatch.setattr(run_evaluation, "cleanup_container", lambda *a, **kw: None)

    class FakeClient:
        def __init__(self, oom_killed):
            self.oom_killed = oom_killed
            self.api = self

        def inspect_container(self, cid):
            return {"State": {"OOMKilled": self.oom_killed}}

    class FakeContainer:
        def __init__(self):
            self.id = "cid"
            self.name = "cname"
            self.cmds = []

        def start(self):
            pass

        def exec_run(self, cmd, **kwargs):
            self.cmds.append(cmd)
            cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
            if "patch --batch --fuzz=5 -p1 -i /tmp/patch.diff" in cmd_str:
                return SimpleNamespace(exit_code=1, output=b"Hunk FAILED")
            if "patch --batch --fuzz=5 -p1 -i /tmp/patch_repaired.diff" in cmd_str:
                return SimpleNamespace(exit_code=0, output=b"patched")
            if cmd_str.startswith("git apply"):
                return SimpleNamespace(exit_code=1, output=b"failed")
            return SimpleNamespace(exit_code=0, output=b"")

    spec = SimpleNamespace(
        instance_id="org__repo-1",
        instance_image_key="rustbench/org__repo:pr-1",
        eval_script="#!/bin/bash\necho ok\n",
        FAIL_TO_PASS=[],
        PASS_TO_PASS=[],
    )
    pred = {
        "instance_id": "org__repo-1",
        "model_name_or_path": "m",
        "model_patch": (
            "diff --git a/src/lib.rs b/src/lib.rs\n"
            "--- a/src/lib.rs\n"
            "+++ b/src/lib.rs\n"
            "@@ -1,9 +1,9 @@\n"
            " l1\n"
            " l2\n"
            " l3\n"
            " l4\n"
            "-c\n"
            "+d\n"
            " l6\n"
            " l7\n"
            " l8\n"
            " l9\n"
        ),
    }

    container = FakeContainer()
    monkeypatch.setattr(run_evaluation, "build_container", lambda *a, **kw: container)
    monkeypatch.setattr(run_evaluation, "exec_run_with_timeout", lambda *a, **kw: ("test a ... ok\n", False, 1.0, 0))
    _, report = run_evaluation.run_instance(spec, pred, False, False, FakeClient(oom_killed=True), "r1", timeout=60)
    assert report["org__repo-1"]["resolved"] is False
    assert "OOMKilled=True" in report["org__repo-1"]["error"]
    assert report["org__repo-1"].get("infra_error") is True
    assert ["/bin/sh", "-c", "git checkout -- . && git clean -fd -e /.cargo -e /target"] in container.cmds
    # Verify reset happened between failed patch.diff and repaired patch_repaired.diff
    idx_first = next(i for i, c in enumerate(container.cmds) if isinstance(c, str) and "/tmp/patch.diff" in c and c.startswith("patch "))
    idx_reset = container.cmds.index(["/bin/sh", "-c", "git checkout -- . && git clean -fd -e /.cargo -e /target"])
    idx_second = next(i for i, c in enumerate(container.cmds) if isinstance(c, str) and "/tmp/patch_repaired.diff" in c and c.startswith("patch "))
    assert idx_first < idx_reset < idx_second


def test_parse_log_cargo_prefers_failure_and_escapes_ellipsis():
    from swebench.harness.log_parsers import parse_log_cargo

    log = "\n".join([
        "test foo::bar ... FAILED",
        "test foo::bar ... ok",
        "test fake::name XXX ok",
        "test skip::later_ok ... ignored",
        "test skip::later_ok ... ok",
    ])
    sm = parse_log_cargo(log)
    assert sm["foo::bar"] == "FAILED"
    assert "fake::name" not in sm
    assert sm["skip::later_ok"] == "PASSED"


def test_grading_blocks_unexpected_failures_compile_errors_and_incomplete_sections(tmp_path):
    from types import SimpleNamespace

    inst_dir = tmp_path / "org__repo-1"
    inst_dir.mkdir()
    log_fp = inst_dir / "run_instance.log"
    out_fp = inst_dir / "test_output.txt"
    log_fp.write_text(f"{APPLY_PATCH_PASS} via git apply\n", encoding="utf-8")

    # Case 1: F2P passes, but an untracked new regression test fails -> must NOT be Resolved.
    out_fp.write_text(
        "Running unittests src/lib.rs\n"
        "test old_ok ... ok\n"
        "test new_regression ... FAILED\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored\n",
        encoding="utf-8",
    )
    spec = SimpleNamespace(
        instance_id="org__repo-1",
        FAIL_TO_PASS=["old_ok"],
        PASS_TO_PASS=[],
        FAIL_TO_FAIL=[],
        PASS_TO_FAIL=[],
    )
    pred = {"instance_id": "org__repo-1", "model_patch": "diff --git a/src/lib.rs b/src/lib.rs\n"}
    rep = grading.get_eval_report(spec, pred, str(log_fp), str(out_fp), include_tests_status=True)
    assert rep["org__repo-1"]["resolved"] is False
    assert rep["org__repo-1"]["detailed_status"] == DetailedResolvedStatus.BREAKING_RESOLVED.value
    assert "new_regression" in rep["org__repo-1"]["unexpected_failures"]

    # Case 1b: rustc probe error classifies as Compile Error, while normal 'error: test failed' does not.
    out_fp.write_text(
        "error: failed to run `rustc` to learn about target-specific information\n",
        encoding="utf-8",
    )
    assert grading.has_rust_compile_error(out_fp) is True
    out_fp.write_text("error: test failed, to rerun pass `--lib`\n", encoding="utf-8")
    assert grading.has_rust_compile_error(out_fp) is False
    out_fp.write_text(
        "Running unittests src/lib.rs\n"
        "test old_ok ... ok\n"
        "test new_regression ... FAILED\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored\n",
        encoding="utf-8",
    )

    # Case 2: Expected FAIL_TO_FAIL is allowed when everything else passes.
    spec_f2f = SimpleNamespace(
        instance_id="org__repo-1",
        FAIL_TO_PASS=["old_ok"],
        PASS_TO_PASS=[],
        FAIL_TO_FAIL=["new_regression"],
        PASS_TO_FAIL=[],
    )
    rep_f2f = grading.get_eval_report(spec_f2f, pred, str(log_fp), str(out_fp), include_tests_status=True)
    assert rep_f2f["org__repo-1"]["resolved"] is True

    # Case 3: Incomplete test section (panic/abort mid-suite) blocks Resolved even if F2P ran first.
    out_fp.write_text(
        "Running unittests src/lib.rs\n"
        "test old_ok ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored\n"
        "Running tests/integration.rs\n"
        "fatal runtime error: stack overflow\n",
        encoding="utf-8",
    )
    rep_inc = grading.get_eval_report(spec, pred, str(log_fp), str(out_fp), include_tests_status=True)
    assert rep_inc["org__repo-1"]["resolved"] is False
    assert rep_inc["org__repo-1"]["section_errors"]


def test_config_deduplicated_wo_features_isolated_and_root_crate_repo_arch(tmp_path, monkeypatch):
    import json
    from swebench.harness import repo_arch, test_spec

    cfg_path = Path(__file__).resolve().parents[1] / "swebench" / "harness" / "logs" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seen = set()
    for bucket in ("default", "nightly", "test", "nightly_wo_features"):
        for iid in cfg.get(bucket, []):
            assert iid not in seen, f"Duplicate config entry: {iid}"
            seen.add(iid)

    # Root crate get_full_path returns "" and matches integration tests under tests/
    root = repo_arch.RepoArchitecture()
    root.is_module = True
    root.find_dir(["tests"])
    cmds = repo_arch.get_cargo_test_cmd(root, ["tests/regression.rs"])
    assert cmds == ['cargo test --no-fail-fast --all-features --test "regression"']
    cmds_wo = repo_arch.get_cargo_test_cmd_wo_features(root, ["tests/regression.rs"])
    assert cmds_wo == ['cargo test --no-fail-fast --test "regression"']

    # wo_features strips --all-features from saved base JSON and omits git diff/status noise
    cmd_dir = tmp_path / "org__repo"
    cmd_dir.mkdir()
    (cmd_dir / "org__repo-1.json").write_text(
        json.dumps(["cargo test --no-fail-fast --all-features --test foo"]),
        encoding="utf-8",
    )
    monkeypatch.setattr(test_spec, "TEST_COMMANDS_DIR", str(tmp_path))
    monkeypatch.delenv("RUSTBENCH_CARGO_CACHE_ROOT", raising=False)
    wo_cmds = test_spec.make_eval_script_list_wo_features(
        {"repo": "org/repo", "instance_id": "org__repo-1"}, {}, "testbed", "/testbed", "abc", "", [], 0
    )
    joined = "\n".join(wo_cmds)
    assert "--all-features" not in joined
    assert "\ngit diff\n" not in joined
    assert "\ngit status\n" not in joined


def test_copy_to_container_in_memory_and_sccache_mount(tmp_path, monkeypatch):
    import io
    import tarfile
    from types import SimpleNamespace
    from swebench.harness import docker_build, docker_utils

    src = tmp_path / "eval_local.sh"
    src.write_text("#!/bin/bash\necho ok\n", encoding="utf-8")
    puts = []
    execs = []

    class FakeContainer:
        def exec_run(self, cmd, **kwargs):
            execs.append(cmd)
            return SimpleNamespace(exit_code=0, output=b"")

        def put_archive(self, path, data):
            puts.append((path, data))
            return True

    docker_utils.copy_to_container(FakeContainer(), src, Path("/eval.sh"))
    assert ["mkdir", "-p", "/"] in execs
    assert len(puts) == 1
    assert puts[0][0] == "/"
    with tarfile.open(fileobj=io.BytesIO(puts[0][1]), mode="r") as tf:
        assert tf.getnames() == ["eval.sh"]

    cache_root = tmp_path / "cargo-cache"
    for sub in ("registry/cache", "registry/src", "git", "lockfiles", "bin"):
        (cache_root / sub).mkdir(parents=True)
    fake_sccache = cache_root / "bin" / "sccache"
    fake_sccache.write_text("bin", encoding="utf-8")
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_ROOT", str(cache_root))
    monkeypatch.delenv("RUSTBENCH_EVAL_SCCACHE", raising=False)

    created = []

    class DummyClient:
        class containers:
            @staticmethod
            def create(**kwargs):
                created.append(kwargs)
                return SimpleNamespace(id="cid-2", name=kwargs["name"])

    monkeypatch.setattr(docker_build, "build_instance_image", lambda *a, **kw: None)
    spec = SimpleNamespace(
        instance_id="org__repo-1",
        repo="org/repo",
        version="0.1",
        instance_image_key="rustbench/org__repo:pr-1",
        platform="linux/x86_64",
        get_instance_container_name=lambda run_id: f"rustb.eval.org__repo-1.{run_id}",
    )
    docker_build.build_container(spec, DummyClient(), "run_sc", logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None), nocache=False)
    kw = created[-1]
    assert kw["volumes"][str(fake_sccache)] == {"bind": "/usr/local/bin/sccache", "mode": "ro"}
    assert kw["environment"]["RUSTC_WRAPPER"] == "/usr/local/bin/sccache"
    assert kw["environment"]["SCCACHE_DIR"] == "/sccache"
    assert kw["environment"]["SCCACHE_SERVER_UDS"] == "/tmp/sccache.sock"
    assert kw["environment"]["CARGO_INCREMENTAL"] == "0"


def test_run_evaluation_retries_infra_errors_and_handles_empty_preds(tmp_path, monkeypatch):
    import json
    from swebench.harness import run_evaluation

    log_root = tmp_path / "logs"
    monkeypatch.setattr(run_evaluation, "RUN_EVALUATION_LOG_DIR", log_root)
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(json.dumps({"instance_id": "org__repo-1"}) + "\n", encoding="utf-8")

    rep_dir = log_root / "r1" / "m" / "org__repo-1"
    rep_dir.mkdir(parents=True)
    (rep_dir / "report.json").write_text(
        json.dumps({"org__repo-1": {"resolved": False, "infra_error": True, "error": "timeout"}}),
        encoding="utf-8",
    )
    preds = {"org__repo-1": {"instance_id": "org__repo-1", "model_name_or_path": "m", "model_patch": "diff"}}

    to_run = run_evaluation.get_dataset_from_preds(str(ds_file), "test", [], preds, "r1", retry_infra_errors=True)
    assert [x["instance_id"] for x in to_run] == ["org__repo-1"]
    skip_run = run_evaluation.get_dataset_from_preds(str(ds_file), "test", [], preds, "r1", retry_infra_errors=False)
    assert skip_run == []

    monkeypatch.chdir(tmp_path)
    out_report = run_evaluation.make_run_report({}, [{"instance_id": "org__repo-1"}], None, "r_empty")
    assert out_report.is_file()


def test_run_evaluation_report_only_skips_docker(tmp_path, monkeypatch):
    import json
    from swebench.harness import run_evaluation

    log_root = tmp_path / "logs"
    monkeypatch.setattr(run_evaluation, "RUN_EVALUATION_LOG_DIR", log_root)
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(json.dumps({"instance_id": "org__repo-1"}) + "\n", encoding="utf-8")
    pred_file = tmp_path / "preds.jsonl"
    pred_file.write_text(
        json.dumps({"instance_id": "org__repo-1", "model_name_or_path": "single", "model_patch": "diff"}) + "\n",
        encoding="utf-8",
    )
    rep_dir = log_root / "r_stream" / "single" / "org__repo-1"
    rep_dir.mkdir(parents=True)
    (rep_dir / "report.json").write_text(
        json.dumps({"org__repo-1": {"resolved": True, "patch_successfully_applied": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_evaluation,
        "get_docker_client",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Docker client must not be created in report_only mode")),
    )
    monkeypatch.chdir(tmp_path)
    run_evaluation.main(
        dataset_name=str(ds_file),
        split="test",
        instance_ids=["org__repo-1"],
        predictions_path=str(pred_file),
        max_workers=1,
        force_rebuild=False,
        cache_level="instance",
        clean=False,
        open_file_limit=4096,
        run_id="r_stream",
        timeout=60,
        config_path="unused.json",
        build_image_only=False,
        skip_report=False,
        retry_infra_errors=True,
        report_only=True,
    )
    summary_file = tmp_path / "reports" / "single.r_stream.json"
    assert summary_file.is_file()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["resolved_ids"] == ["org__repo-1"]


def test_online_eval_mode_reuses_shared_cache_rw_and_allows_file_protocol(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from swebench.harness import docker_build, test_spec

    cache_root = tmp_path / "cargo-cache"
    for sub in ("registry/cache", "registry/src", "git", "lockfiles"):
        (cache_root / sub).mkdir(parents=True)

    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_ROOT", str(cache_root))
    monkeypatch.setenv("RUSTBENCH_EVAL_NETWORK_MODE", "host")
    monkeypatch.setenv("NETWORK_PROXY", "")

    cmd_dir = tmp_path / "org__repo"
    cmd_dir.mkdir()
    (cmd_dir / "org__repo-1.json").write_text(json.dumps(["cargo test --no-fail-fast --locked"]), encoding="utf-8")
    monkeypatch.setattr(test_spec, "TEST_COMMANDS_DIR", str(tmp_path))

    eval_cmds = test_spec.make_eval_script_list(
        {"repo": "org/repo", "instance_id": "org__repo-1"}, {}, "testbed", "/testbed", "abc123", "", [], 0
    )
    rendered = test_spec.TestSpec(
        instance_id="org__repo-1", repo="org/repo", version="0.1",
        repo_script_list=[], pre_run_list=[], eval_script_list=eval_cmds, env_script_list=[],
        arch="x86_64", cargo_toml="", FAIL_TO_PASS=[], PASS_TO_PASS=[], tests_changed=[],
        image_tag="latest", base_commit="abc123",
    ).eval_script
    assert "git config --global protocol.file.allow always" in rendered
    assert "export CARGO_NET_OFFLINE=true" not in rendered
    assert "cargo test --offline" not in rendered
    assert "cargo test --no-fail-fast" in rendered
    assert "/cargo-cache/lockfiles/org__repo-1" in rendered

    created = []

    class DummyClient:
        class containers:
            @staticmethod
            def create(**kwargs):
                created.append(kwargs)
                return SimpleNamespace(id="cid-online", name=kwargs["name"])

    monkeypatch.setattr(docker_build, "build_instance_image", lambda *a, **kw: None)
    spec = SimpleNamespace(
        instance_id="org__repo-1", repo="org/repo", version="0.1",
        instance_image_key="rustbench/org__repo:pr-1", platform="linux/x86_64",
        get_instance_container_name=lambda run_id: f"rustb.eval.org__repo-1.{run_id}",
    )
    docker_build.build_container(spec, DummyClient(), "run_online", logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None), nocache=False)
    kw = created[-1]
    assert kw["network_mode"] == "host"
    assert kw["volumes"][f"{cache_root}/registry/cache"] == {"bind": "/root/.cargo/registry/cache", "mode": "rw"}
    assert "CARGO_NET_OFFLINE" not in kw["environment"]


def test_grading_ignores_expected_f2f_doctest_compile_errors_only(tmp_path):
    from types import SimpleNamespace

    inst_dir = tmp_path / "chronotope__chrono-508"
    inst_dir.mkdir()
    log_fp = inst_dir / "run_instance.log"
    out_fp = inst_dir / "test_output.txt"
    log_fp.write_text(f"{APPLY_PATCH_PASS} via git apply\n", encoding="utf-8")

    # Mirrors chrono-508: FAIL_TO_FAIL doctest fails to compile while F2P/P2P pass.
    out_fp.write_text(
        "Running unittests src/lib.rs\n"
        "test round::tests::test_duration_round ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored\n"
        "   Doc-tests chrono\n"
        "test src/lib.rs - (line 129) ... ok\n"
        "test src/lib.rs - (line 239) ... FAILED\n\n"
        "failures:\n\n"
        "---- src/lib.rs - (line 239) stdout ----\n"
        "error[E0433]: failed to resolve: use of undeclared type `Locale`\n"
        "error: aborting due to 2 previous errors\n"
        "Couldn't compile the test.\n\n"
        "failures:\n"
        "    src/lib.rs - (line 239)\n\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n",
        encoding="utf-8",
    )
    spec = SimpleNamespace(
        instance_id="chronotope__chrono-508",
        FAIL_TO_PASS=["round::tests::test_duration_round"],
        PASS_TO_PASS=["src/lib.rs - (line 129)"],
        FAIL_TO_FAIL=["src/lib.rs - (line 239)"],
        PASS_TO_FAIL=[],
    )
    pred = {"instance_id": "chronotope__chrono-508", "model_patch": "diff --git a/src/round.rs b/src/round.rs\n"}
    rep = grading.get_eval_report(spec, pred, str(log_fp), str(out_fp), include_tests_status=True)
    assert rep["chronotope__chrono-508"]["resolved"] is True
    assert rep["chronotope__chrono-508"]["detailed_status"] == DetailedResolvedStatus.RESOLVED.value

    # Negative check 1: an unwhitelisted unnamed doctest failure at line 129 must fail.
    out_fp.write_text(
        "Running unittests src/lib.rs\n"
        "test round::tests::test_duration_round ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored\n"
        "   Doc-tests chrono\n"
        "test src/lib.rs - (line 129) ... FAILED\n\n"
        "failures:\n\n"
        "---- src/lib.rs - (line 129) stdout ----\n"
        "error: aborting due to 1 previous error\n\n"
        "failures:\n"
        "    src/lib.rs - (line 129)\n\n"
        "test result: FAILED. 0 passed; 1 failed; 0 ignored\n",
        encoding="utf-8",
    )
    rep_bad_doc = grading.get_eval_report(spec, pred, str(log_fp), str(out_fp), include_tests_status=True)
    assert rep_bad_doc["chronotope__chrono-508"]["resolved"] is False
    assert rep_bad_doc["chronotope__chrono-508"]["detailed_status"] == DetailedResolvedStatus.BREAKING_RESOLVED.value

    # Negative check 2: top-level crate compile error outside stdout block must still fail.
    out_fp.write_text(
        "error: could not compile `chrono` (lib) due to 1 previous error\n",
        encoding="utf-8",
    )
    assert grading.has_rust_compile_error(out_fp, expected_failures=spec.FAIL_TO_FAIL) is True


def test_parse_log_cargo_ignores_non_cargo_running_stdout_but_keeps_backtick_and_crash():
    from swebench.harness.log_parsers import parse_log_cargo_with_diagnostics

    ast_log = "\n".join([
        "     Running tests/verify_test.rs (/workspace/target/debug/deps/verify_test-abc123)",
        "running 3 tests",
        "Running 1 tests",
        "test test_ok ... ok",
        "test result: ok. 1 passed; 0 failed; 0 ignored",
    ])
    sm, sec_err = parse_log_cargo_with_diagnostics(ast_log)
    assert sm["test_ok"] == "PASSED"
    assert sec_err == []

    cairo_log = "\n".join([
        "     Running `target/ci-dev/cairo-test tests/bug_samples/ --starknet`",
        "running 1 tests",
        "test bug_samples::ok ... ok",
        "test result: ok. 1 passed; 0 failed; 0 ignored",
    ])
    sm2, sec_err2 = parse_log_cargo_with_diagnostics(cairo_log)
    assert sm2["bug_samples::ok"] == "PASSED"
    assert sec_err2 == []

    aborted_backtick_log = "\n".join([
        "     Running `target/ci-dev/cairo-test tests/bug_samples/ --starknet`",
        "fatal runtime error: aborted",
    ])
    _, sec_err3 = parse_log_cargo_with_diagnostics(aborted_backtick_log)
    assert sec_err3


def test_run_instance_marks_offline_cache_miss_as_infra_error_unless_manifest_edited(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from swebench.harness import run_evaluation

    monkeypatch.setattr(run_evaluation, "RUN_EVALUATION_LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(run_evaluation, "INSTANCE_IMAGE_BUILD_DIR", tmp_path / "build")
    monkeypatch.setattr(run_evaluation, "copy_to_container", lambda *a, **kw: None)
    monkeypatch.setattr(run_evaluation, "cleanup_container", lambda *a, **kw: None)

    class FakeClient:
        api = SimpleNamespace(inspect_container=lambda cid: {"State": {"OOMKilled": False}})

    class FakeContainer:
        id = "cid"
        name = "cname"

        def start(self):
            pass

        def exec_run(self, cmd, **kwargs):
            return SimpleNamespace(exit_code=0, output=b"patched")

    spec = SimpleNamespace(
        instance_id="bevyengine__bevy-15398",
        instance_image_key="rustbench/bevy:1",
        eval_script="#!/bin/bash\n",
        FAIL_TO_PASS=["t1"],
        PASS_TO_PASS=[],
    )
    offline_err_out = "error: failed to download `ahash v0.8.11`\nCaused by:\n  attempting to make an HTTP request, but --offline was specified\n"
    monkeypatch.setattr(run_evaluation, "build_container", lambda *a, **kw: FakeContainer())
    monkeypatch.setattr(run_evaluation, "exec_run_with_timeout", lambda *a, **kw: (offline_err_out, False, 1.0, 0))

    pred_code_only = {"instance_id": "bevyengine__bevy-15398", "model_name_or_path": "m", "model_patch": "diff --git a/src/lib.rs b/src/lib.rs\n"}
    _, rep_infra = run_evaluation.run_instance(spec, pred_code_only, False, False, FakeClient(), "r_inf", timeout=60)
    assert rep_infra["bevyengine__bevy-15398"].get("infra_error") is True

    pred_manifest = {"instance_id": "bevyengine__bevy-15398", "model_name_or_path": "m", "model_patch": "diff --git a/Cargo.toml b/Cargo.toml\n"}
    _, rep_user = run_evaluation.run_instance(spec, pred_manifest, False, False, FakeClient(), "r_usr", timeout=60)
    assert not rep_user["bevyengine__bevy-15398"].get("infra_error")
