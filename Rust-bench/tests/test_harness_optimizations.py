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
