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
        assert "cargo test --offline --all-features --test extra" in joined
        assert 'export USER="${USER:-root}"' in joined
        assert 'git config --global --get user.email' in joined
        assert 'git config --global --get user.name' in joined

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
            if "patch --batch --fuzz=5 -p1 -i /tmp/patch.diff" in cmd:
                return SimpleNamespace(exit_code=1, output=b"Hunk FAILED")
            if "patch --batch --fuzz=5 -p1 -i /tmp/patch_repaired.diff" in cmd:
                return SimpleNamespace(exit_code=0, output=b"patched")
            if cmd.startswith("git apply"):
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
    assert "git checkout -- . && git clean -fd" in container.cmds
    # Verify reset happened between failed patch.diff and repaired patch_repaired.diff
    idx_first = next(i for i, c in enumerate(container.cmds) if "/tmp/patch.diff" in c and c.startswith("patch "))
    idx_reset = next(i for i, c in enumerate(container.cmds) if c == "git checkout -- . && git clean -fd")
    idx_second = next(i for i, c in enumerate(container.cmds) if "/tmp/patch_repaired.diff" in c and c.startswith("patch "))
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
