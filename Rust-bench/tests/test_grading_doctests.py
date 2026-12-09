from swebench.harness.constants import DetailedResolvedStatus, FAIL_TO_PASS, PASS_TO_PASS
from swebench.harness import grading
from swebench.harness.log_parsers import parse_log_cargo


def test_doctest_workspace_prefix_and_rustdoc_formatting_match():
    log = "\n".join([
        "test aya/src/bpf.rs - bpf::Bpf::program_mut (line 502) - compile ... ok",
        "test aya/src/bpf.rs - bpf::BpfLoader<'a>::btf (line 122) - compile ... ok",
        "test aya/src/maps/hash_map/per_cpu_hash_map.rs - maps::hash_map::per_cpu_hash_map::PerCpuHashMap<T,K,V>::insert (line 106) - compile ... ok",
        "test aya/src/maps/mod.rs - maps (line 17) - compile ... ok",
        "test aya/src/lib.rs - (line 33) - compile ... ok",
    ])
    sm = parse_log_cargo(log)

    f2p = [
        "src/bpf.rs - bpf::Bpf::program_mut (line 502) - compile",
        "src/bpf.rs - bpf::BpfLoader::btf (line 122) - compile",
        "src/maps/hash_map/per_cpu_hash_map.rs - maps::hash_map::per_cpu_hash_map::PerCpuHashMap<T, K, V>::insert (line 106) - compile",
        "src/maps/mod.rs - maps (line 17) - compile",
        "src/lib.rs - (line 33) - compile",
    ]
    report = grading.get_eval_tests_report(sm, {FAIL_TO_PASS: f2p, PASS_TO_PASS: []})
    assert report[FAIL_TO_PASS]["success"] == f2p
    assert report[FAIL_TO_PASS]["failure"] == []
    assert grading.classify_detailed_status(report) == DetailedResolvedStatus.RESOLVED.value

    # Named doctests stay resilient to line shifts when unique in the file,
    # whereas unnamed doctests and wrong paths must remain strict failures.
    shifted = "src/bpf.rs - bpf::Bpf::program_mut (line 505) - compile"
    shifted_unnamed = "src/lib.rs - (line 34) - compile"
    wrong_path = "src/mybpf.rs - bpf::Bpf::program_mut (line 502) - compile"
    assert grading.test_passed(shifted, sm) and not grading.test_failed(shifted, sm)
    assert grading.test_failed(shifted_unnamed, sm) and not grading.test_passed(shifted_unnamed, sm)
    assert grading.test_failed(wrong_path, sm) and not grading.test_passed(wrong_path, sm)

    # Ambiguous multi-line named doctests in the same file remain strict failures
    multi_line_sm = {
        "src/lib.rs - Foo::new (line 10) - compile": "PASSED",
        "src/lib.rs - Foo::new (line 20) - compile": "PASSED",
    }
    assert grading.test_failed("src/lib.rs - Foo::new (line 15) - compile", multi_line_sm)

    # Ambiguous workspace members: a failure in another member fails the suffix match
    ambig_sm = {
        "crate_a/src/lib.rs - (line 10) - compile": "PASSED",
        "crate_b/src/lib.rs - (line 10) - compile": "FAILED",
    }
    assert grading.test_failed("src/lib.rs - (line 10) - compile", ambig_sm)
    assert grading.test_passed("crate_a/src/lib.rs - (line 10) - compile", ambig_sm)


def test_doctest_ignored_block_does_not_shadow_shifted_runnable_doctest():
    # Mirrors async-graphql-10: each macro has an ignored doc example and a runnable one
    # whose line numbers shift by -2 lines when fewer lines are added above them.
    log = "\n".join([
        "test src/lib.rs - Object (line 182) ... ignored",
        "test src/lib.rs - Object (line 191) ... ok",
        "test src/lib.rs - Interface (line 426) ... ignored",
        "test src/lib.rs - Interface (line 438) ... ok",
    ])
    sm = parse_log_cargo(log)
    f2p = [
        "src/lib.rs - Object (line 193)",
        "src/lib.rs - Interface (line 440)",
    ]
    report = grading.get_eval_tests_report(sm, {FAIL_TO_PASS: f2p, PASS_TO_PASS: []})
    assert report[FAIL_TO_PASS]["success"] == f2p
    assert report[FAIL_TO_PASS]["failure"] == []
    assert grading.classify_detailed_status(report) == DetailedResolvedStatus.RESOLVED.value


def test_doctest_ordered_pairing_across_uniform_line_shift():
    log = "\n".join([
        "test src/lib.rs - Foo::new (line 8) - compile ... ok",
        "test src/lib.rs - Foo::new (line 18) - compile ... ok",
    ])
    sm = parse_log_cargo(log)
    f2p = [
        "src/lib.rs - Foo::new (line 10) - compile",
        "src/lib.rs - Foo::new (line 20) - compile",
    ]
    report = grading.get_eval_tests_report(sm, {FAIL_TO_PASS: f2p, PASS_TO_PASS: []})
    assert report[FAIL_TO_PASS]["success"] == f2p
    assert report[FAIL_TO_PASS]["failure"] == []

    # Missing one of the two runnable doctests must still fail both when gold expects 2
    partial_sm = {"src/lib.rs - Foo::new (line 8) - compile": "PASSED"}
    partial_report = grading.get_eval_tests_report(partial_sm, {FAIL_TO_PASS: f2p, PASS_TO_PASS: []})
    assert partial_report[FAIL_TO_PASS]["failure"] == f2p


def test_unnamed_doctests_ordered_pairing_when_unique_and_exact_count():
    log = "\n".join([
        "test src/lib.rs - (line 17) ... ok",
        "test src/lib.rs - (line 167) ... ok",
    ])
    sm = parse_log_cargo(log)
    f2p = [
        "src/lib.rs -  (line 15)",
        "src/lib.rs -  (line 165)",
    ]
    report = grading.get_eval_tests_report(sm, {FAIL_TO_PASS: f2p, PASS_TO_PASS: []})
    assert report[FAIL_TO_PASS]["success"] == f2p
    assert report[FAIL_TO_PASS]["failure"] == []

    # Ambiguous multi-crate unnamed doctests still fail
    ambig_sm = {
        "crate_a/src/lib.rs - (line 17)": "PASSED",
        "crate_b/src/lib.rs - (line 17)": "FAILED",
    }
    ambig_report = grading.get_eval_tests_report(
        ambig_sm, {FAIL_TO_PASS: ["src/lib.rs - (line 15)"], PASS_TO_PASS: []}
    )
    assert ambig_report[FAIL_TO_PASS]["failure"] == ["src/lib.rs - (line 15)"]
