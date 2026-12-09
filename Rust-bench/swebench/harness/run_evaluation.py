from __future__ import annotations

import docker
import json
import os
import resource
import traceback

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm

from swebench.harness.constants import (
    APPLY_PATCH_FAIL,
    APPLY_PATCH_PASS,
    INSTANCE_IMAGE_BUILD_DIR,
    KEY_INSTANCE_ID,
    RUN_EVALUATION_LOG_DIR,
)
from swebench.harness.docker_utils import (
    get_docker_client,
    remove_image,
    copy_to_container,
    exec_run_with_timeout,
    cleanup_container,
    list_images,
    should_remove,
    clean_images,
)
from swebench.harness.docker_build import (
    BuildImageError,
    build_container,
    build_env_images,
    close_logger,
    setup_logger,
)
from swebench.harness.grading import get_eval_report, classify_detailed_status, has_rust_compile_error
from swebench.harness.constants import DetailedResolvedStatus
from swebench.harness.test_spec import (
    make_test_spec,
    TestSpec,
    make_test_spec_from_config,
    resolve_instance_config,
)
from swebench.harness.utils import load_swebench_dataset, sanitize_model_patch, str2bool, extract_minimal_patch


def _patch_touches_cargo_manifest(patch_text: str) -> bool:
    """Return True when the model patch modifies any Cargo.toml or Cargo.lock."""
    for line in (patch_text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            for token in parts[2:]:
                cleaned = token[2:] if token.startswith(("a/", "b/")) else token
                if Path(cleaned).name in ("Cargo.toml", "Cargo.lock"):
                    return True
    return False


class EvaluationError(Exception):
    def __init__(self, instance_id, message, logger, *, infra_error: bool = False):
        super().__init__(message)
        self.super_str = super().__str__()
        self.instance_id = instance_id
        self.log_file = logger.log_file
        self.logger = logger
        self.infra_error = infra_error

    def __str__(self):
        return (
            f"Evaluation error for {self.instance_id}: {self.super_str}\n"
            f"Check ({self.log_file}) for more information."
        )


def run_instance(
        test_spec: TestSpec,
        pred: dict,
        rm_image: bool,
        force_rebuild: bool,
        client: docker.DockerClient,
        run_id: str,
        timeout: int | None = None,
        build_image_only: bool = False,
    ):
    """
    Run a single instance with the given prediction.

    Args:
        test_spec (TestSpec): TestSpec instance
        pred (dict): Prediction w/ model_name_or_path, model_patch, instance_id
        rm_image (bool): Whether to remove the image after running
        force_rebuild (bool): Whether to force rebuild the image
        client (docker.DockerClient): Docker client
        run_id (str): Run ID
        timeout (int): Timeout for running tests
    """
    # Set up logging directory
    instance_id = test_spec.instance_id
    model_name_or_path = pred.get("model_name_or_path", "None").replace("/", "__")
    log_dir = RUN_EVALUATION_LOG_DIR / run_id / model_name_or_path / instance_id
    log_dir.mkdir(parents=True, exist_ok=True)

    # Link the image build dir in the log dir
    build_dir = INSTANCE_IMAGE_BUILD_DIR / test_spec.instance_image_key.replace(":", "__")
    image_build_link = log_dir / "image_build_dir"
    if not image_build_link.exists():
        try:
            # link the image build dir in the log dir
            image_build_link.symlink_to(build_dir.absolute(), target_is_directory=True)
        except:
            # some error, idk why
            pass
    log_file = log_dir / "run_instance.log"

    # Set up report file + logger
    report_path = log_dir / "report.json"
    if report_path.exists():
        try:
            existing_report = json.loads(report_path.read_text(encoding="utf-8"))
            if not existing_report.get(instance_id, {}).get("infra_error"):
                return instance_id, existing_report
        except (OSError, json.JSONDecodeError):
            pass
    logger = setup_logger(instance_id, log_file)

    # Run the instance
    container = None
    try:
        # Build + start instance container (instance image should already be built)
        container = build_container(test_spec, client, run_id, logger, rm_image, force_rebuild,build_image_only=build_image_only)
        if build_image_only:
            logger.info(f"Built image for {instance_id} only, skipping evaluation.")
            return instance_id, {}
        container.start()
        logger.info(f"Container for {instance_id} started: {container.id}")

        # Copy model prediction as patch file to container
        patch_file = Path(log_dir / "patch.diff")
        raw_model_patch = (pred["model_patch"] or "").replace("\r\n", "\n")
        model_patch = sanitize_model_patch(raw_model_patch)
        if raw_model_patch.strip() and not model_patch.strip():
            logger.info(f"{APPLY_PATCH_FAIL}: patch contains only ignored environment/config artifacts")
            raise EvaluationError(
                instance_id,
                f"{APPLY_PATCH_FAIL}: patch contains only ignored environment/config artifacts",
                logger,
            )
        if model_patch.rstrip() != raw_model_patch.rstrip():
            logger.info("Stripped ignored environment/config file diffs (.cargo/config, Cargo.lock, backups) from model_patch.")
        patch_file.write_text(model_patch, encoding="utf-8", newline="\n")
        logger.info(
            f"Intermediate patch for {instance_id} written to {patch_file}, now applying to container..."
        )
        copy_to_container(container, patch_file, Path("/tmp/patch.diff"))

        # Attempt to apply patch to container with tiered repair fallback
        # Tier 1: Exact git apply
        val = container.exec_run(
            "git apply -v /tmp/patch.diff",
            workdir="/testbed",
            user="root",
        )
        apply_method = "git apply (exact)"

        # Tier 2: Git apply with whitespace tolerance and hunk recounting
        if val.exit_code != 0:
            logger.info("Exact git apply failed, trying git apply with --ignore-whitespace --recount...")
            val = container.exec_run(
                "git apply --ignore-whitespace --recount -v /tmp/patch.diff",
                workdir="/testbed",
                user="root",
            )
            apply_method = "git apply (--ignore-whitespace --recount)"

        # Tier 3: Automatic patch repair (extract_minimal_patch: stripping redundant context and recounting headers)
        if val.exit_code != 0:
            logger.info("Recount git apply failed, attempting automatic patch correction (extract_minimal_patch)...")
            try:
                repaired_patch = extract_minimal_patch(model_patch)
            except Exception as e_repair:
                logger.warning(f"Error during extract_minimal_patch: {e_repair}")
                repaired_patch = ""

            if repaired_patch and repaired_patch.strip() and repaired_patch.strip() != model_patch.strip():
                repaired_file = Path(log_dir / "patch_repaired.diff")
                repaired_file.write_text(repaired_patch, encoding="utf-8", newline="\n")
                copy_to_container(container, repaired_file, Path("/tmp/patch_repaired.diff"))

                logger.info("Applying auto-repaired patch with git apply...")
                val = container.exec_run(
                    "git apply -v /tmp/patch_repaired.diff",
                    workdir="/testbed",
                    user="root",
                )
                apply_method = "git apply (auto-repaired patch)"

                if val.exit_code != 0:
                    val = container.exec_run(
                        "git apply --ignore-whitespace --recount -v /tmp/patch_repaired.diff",
                        workdir="/testbed",
                        user="root",
                    )
                    apply_method = "git apply (auto-repaired patch with recount)"

        # Tier 4: Fallback to GNU patch with fuzz matching (tolerant to line drifts)
        if val.exit_code != 0:
            patch_fuzz = os.environ.get("RUSTBENCH_PATCH_FUZZ", "5").strip() or "5"
            logger.info(f"Git apply steps failed, trying GNU patch --batch --fuzz={patch_fuzz} fallback...")
            val = container.exec_run(
                f"patch --batch --fuzz={patch_fuzz} -p1 -i /tmp/patch.diff",
                workdir="/testbed",
                user="root",
            )
            apply_method = f"patch --batch --fuzz={patch_fuzz}"

            # If original patch fails with fuzz, reset partial edits before trying repaired patch
            if val.exit_code != 0 and (log_dir / "patch_repaired.diff").exists():
                reset_res = container.exec_run(
                    ["/bin/sh", "-c", "git checkout -- . && git clean -fd -e /.cargo -e /target"],
                    workdir="/testbed",
                    user="root",
                )
                if reset_res.exit_code != 0:
                    raise EvaluationError(
                        instance_id,
                        f"{APPLY_PATCH_FAIL}: failed to reset workspace before repaired patch",
                        logger,
                    )
                logger.info(f"Trying GNU patch --batch --fuzz={patch_fuzz} on auto-repaired patch...")
                val = container.exec_run(
                    f"patch --batch --fuzz={patch_fuzz} -p1 -i /tmp/patch_repaired.diff",
                    workdir="/testbed",
                    user="root",
                )
                apply_method = f"patch --batch --fuzz={patch_fuzz} (auto-repaired patch)"

            if val.exit_code != 0:
                container.exec_run(
                    ["/bin/sh", "-c", "git checkout -- . && git clean -fd -e /.cargo -e /target"],
                    workdir="/testbed",
                    user="root",
                )

        if val.exit_code != 0:
            err_out = val.output.decode("utf-8", errors="replace")
            logger.info(f"{APPLY_PATCH_FAIL}:\n{err_out}")
            raise EvaluationError(
                instance_id,
                f"{APPLY_PATCH_FAIL}:\n{err_out}",
                logger,
            )
        else:
            logger.info(f"{APPLY_PATCH_PASS} via {apply_method}:\n{val.output.decode('utf-8', errors='replace')}")

        # Get git diff before running eval script
        git_diff_output_before = (
            container.exec_run("git diff", workdir="/testbed").output.decode("utf-8", errors="replace").strip()
        )
        logger.info(f"Git diff before:\n{git_diff_output_before}")

        eval_file = Path(log_dir / "eval.sh")
        eval_script = (
            test_spec.render_eval_script(skip_reset=True)
            if hasattr(test_spec, "render_eval_script")
            else test_spec.eval_script
        )
        eval_file.write_text(eval_script, encoding="utf-8", newline="\n")
        logger.info(
            f"Eval script for {instance_id} written to {eval_file}; copying to container..."
        )
        copy_to_container(container, eval_file, Path("/eval.sh"))

        # Run eval script, write output to logs
        test_output, timed_out, total_runtime, exit_code = exec_run_with_timeout(container, "/bin/bash /eval.sh", timeout)
        oom_killed = False
        try:
            c_state = client.api.inspect_container(container.id).get("State") or {}
            oom_killed = bool(c_state.get("OOMKilled"))
        except Exception:
            pass
        test_output_path = log_dir / "test_output.txt"
        logger.info(f'Test runtime: {total_runtime:_.2f} seconds')
        with open(test_output_path, "w", encoding="utf-8", errors="replace") as f:
            f.write(test_output)
            logger.info(f"Test output for {instance_id} written to {test_output_path}")
            if timed_out:
                f.write(f"\n\nTimeout error: {timeout} seconds exceeded.")
                raise EvaluationError(
                    instance_id,
                    f"Test timed out after {timeout} seconds.",
                    logger,
                    infra_error=True,
                )
            if oom_killed or exit_code == 137:
                raise EvaluationError(
                    instance_id,
                    f"Evaluation container killed (OOMKilled={oom_killed}, exit_code={exit_code}).",
                    logger,
                    infra_error=True,
                )
            if exit_code != 0:
                is_infra = False
                if "ERROR: failed to apply test patch" in test_output:
                    failure_reason = "Test patch failed to apply."
                elif "No space left on device" in test_output:
                    failure_reason = "Disk space exhausted during evaluation (No space left on device)."
                    is_infra = True
                else:
                    failure_reason = f"Evaluation script exited with status {exit_code}."
                raise EvaluationError(
                    instance_id,
                    failure_reason,
                    logger,
                    infra_error=is_infra,
                )
            if "No space left on device" in test_output and (
                has_rust_compile_error(test_output_path) or "test result:" not in test_output
            ):
                raise EvaluationError(
                    instance_id,
                    "Disk space exhausted during evaluation (No space left on device).",
                    logger,
                    infra_error=True,
                )
            if (
                "attempting to make an HTTP request, but --offline was specified" in test_output
                and not _patch_touches_cargo_manifest(pred.get("model_patch") or "")
            ):
                raise EvaluationError(
                    instance_id,
                    "Offline Cargo cache missing dependency during evaluation.",
                    logger,
                    infra_error=True,
                )

        # Get report from test output
        logger.info(f"Grading answer for {instance_id}...")
        report = get_eval_report(
            test_spec=test_spec,
            prediction=pred,
            log_path=log_file,
            test_output_path=test_output_path,
            include_tests_status=True,
        )
        logger.info(
            f"report: {report}\n"
            f"Result for {instance_id}: resolved: {report[instance_id]['resolved']}"
        )

        # Write report to report.json
        with open(report_path, "w") as f:
            f.write(json.dumps(report, indent=4))
        return instance_id, report
    except EvaluationError as e:
        error_msg = traceback.format_exc()
        logger.info(error_msg)
        print(e)
        patch_applied = APPLY_PATCH_FAIL not in str(e)
        error_report = {
            instance_id: {
                "patch_is_None": False,
                "patch_exists": bool(pred.get("model_patch")),
                "patch_successfully_applied": patch_applied,
                "resolved": False,
                "detailed_status": (
                    DetailedResolvedStatus.NO_OP.value
                    if patch_applied
                    else DetailedResolvedStatus.PATCH_APPLY_FAIL.value
                ),
                "error": str(e),
                **({"infra_error": True} if getattr(e, "infra_error", False) else {}),
            }
        }
        report_path.write_text(json.dumps(error_report, indent=4), encoding="utf-8")
        return instance_id, error_report
    except BuildImageError as e:
        error_msg = traceback.format_exc()
        logger.info(error_msg)
        print(e)
        infra_report = {
            instance_id: {
                "patch_is_None": False,
                "patch_exists": bool(pred.get("model_patch")),
                "patch_successfully_applied": False,
                "resolved": False,
                "detailed_status": DetailedResolvedStatus.NO_OP.value,
                "error": str(e),
                "infra_error": True,
            }
        }
        report_path.write_text(json.dumps(infra_report, indent=4), encoding="utf-8")
        return instance_id, infra_report
    except Exception as e:
        error_msg = (f"Error in evaluating model for {instance_id}: {e}\n"
                     f"{traceback.format_exc()}\n"
                     f"Check ({logger.log_file}) for more information.")
        logger.error(error_msg)
    finally:
        # Remove instance container + image, close logger
        cleanup_container(client, container, logger)
        if rm_image:
            remove_image(client, test_spec.instance_image_key, logger)
        close_logger(logger)
    return


def run_instances(
        predictions: dict,
        instances: list,
        cache_level: str,
        clean: bool,
        force_rebuild: bool,
        max_workers: int,
        run_id: str,
        timeout: int,
        config_path: str,
        build_image_only: bool = False,
    ):
    """
    Run all instances for the given predictions in parallel.

    Args:
        predictions (dict): Predictions dict generated by the model
        instances (list): List of instances
        cache_level (str): Cache level
        clean (bool): Clean images above cache level
        force_rebuild (bool): Force rebuild images
        max_workers (int): Maximum number of workers
        run_id (str): Run ID
        timeout (int): Timeout for running tests
    """
    client = get_docker_client(timeout=300)

    def make_test_spec_config(instances, configs):
        test_specs = []
        for instance in instances:
            iid = instance[KEY_INSTANCE_ID]
            info = resolve_instance_config(iid, configs)
            if info["bucket"] == "all_failed":
                print(f"Error: Instance {iid} is in all_failed config")
                continue
            test_spec = make_test_spec_from_config(instance, configs)
            if test_spec is None:
                continue
            test_spec.config = configs.get(info["bucket"], [])
            print(f"Instance {iid} is in {info['bucket']} config")
            test_specs.append(test_spec)
        return test_specs

    configs = []
    with open(config_path, "r") as f:
        configs = json.load(f)
    # print(configs)
    test_specs = make_test_spec_config(instances, configs)

    # print number of existing instance images
    # instance_image_ids = {x.instance_image_key for x in test_specs}
    # existing_images = {
    #     tag for i in client.images.list(all=True)
    #     for tag in i.tags if tag in instance_image_ids
    # }
    # if not force_rebuild and len(existing_images):
    #     print(f"Found {len(existing_images)} existing instance images. Will reuse them.")

    # run instances in parallel
    print(f"Running {len(instances)} instances...")
    with tqdm(total=len(instances), smoothing=0, desc="Running instances") as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Create a future for running each instance
            futures = {
                executor.submit(
                    run_instance,
                    test_spec,
                    predictions[test_spec.instance_id],
                    False,
                    force_rebuild,
                    client,
                    run_id,
                    timeout,
                    build_image_only=build_image_only,
                ): None
                for test_spec in test_specs
            }
            # Wait for each future to complete
            for future in as_completed(futures):
                pbar.update(1)
                try:
                    # Update progress bar, check if instance ran successfully
                    future.result()
                except Exception as e:
                    traceback.print_exc()
                    continue
    print("All instances run.")


def get_dataset_from_preds(
        dataset_name: str,
        split: str,
        instance_ids: list,
        predictions: dict,
        run_id: str,
        exclude_completed: bool = True,
        retry_infra_errors: bool = True,
    ):
    """
    Return only instances that have predictions and are in the dataset.
    If instance_ids is provided, only return instances with those IDs.
    If exclude_completed is True, only return instances that have not been run yet.
    """
    # load dataset
    dataset = load_swebench_dataset(dataset_name, split)
    dataset_ids = {i[KEY_INSTANCE_ID] for i in dataset}

    if instance_ids:
        # check that all instance IDs have predictions
        missing_preds = set(instance_ids) - set(predictions.keys())
        if missing_preds:
            print(f"Warning: Missing predictions for {len(missing_preds)} instance IDs.")
    
    # check that all prediction IDs are in the dataset
    prediction_ids = set(predictions.keys())
    if prediction_ids - dataset_ids:
        raise ValueError(
            (
                "Some prediction IDs not found in dataset!"
                f"\nMissing IDs:\n{' '.join(prediction_ids - dataset_ids)}"
            )
        )
    if instance_ids:
        dataset = [i for i in dataset if i[KEY_INSTANCE_ID] in instance_ids]

    # check which instance IDs have already been run
    completed_ids = set()
    for instance in dataset:
        if instance[KEY_INSTANCE_ID] not in prediction_ids:
            # skip instances without predictions
            continue
        prediction = predictions[instance[KEY_INSTANCE_ID]]
        report_file = (
            RUN_EVALUATION_LOG_DIR
            / run_id
            / prediction["model_name_or_path"].replace("/", "__")
            / prediction[KEY_INSTANCE_ID]
            / "report.json"
        )
        if report_file.exists():
            try:
                existing_report = json.loads(report_file.read_text(encoding="utf-8"))
                is_infra = bool(existing_report.get(instance[KEY_INSTANCE_ID], {}).get("infra_error"))
            except (OSError, json.JSONDecodeError):
                is_infra = True
            if not (retry_infra_errors and is_infra):
                completed_ids.add(instance[KEY_INSTANCE_ID])

    if completed_ids and exclude_completed:
        # filter dataset to only instances that have not been run
        print(f"{len(completed_ids)} instances already run, skipping...")
        dataset = [i for i in dataset if i[KEY_INSTANCE_ID] not in completed_ids]

    empty_patch_ids = {k for k, v in predictions.items() if v["model_patch"] == "" or v["model_patch"] is None}

    # filter dataset to only instances with predictions
    dataset = [i for i in dataset if i[KEY_INSTANCE_ID] in prediction_ids and i[KEY_INSTANCE_ID] not in empty_patch_ids]
    return dataset


def make_run_report(
        predictions: dict,
        full_dataset: list,
        client: docker.DockerClient,
        run_id: str
    ) -> Path:
    """
    Make a final evaluation and run report of the instances that have been run.
    Also reports on images and containers that may still running!

    Args:
        predictions (dict): Predictions dict generated by the model
        full_dataset (list): List of all instances
        client (docker.DockerClient): Docker client
        run_id (str): Run ID
    
    Returns:
        Path to report file
    """
    # instantiate sets to store IDs of different outcomes
    completed_ids = set()
    resolved_ids = set()
    error_ids = set()
    unstopped_containers = set()
    unremoved_images = set()
    unresolved_ids = set()
    incomplete_ids = set()
    empty_patch_ids = set()
    # Fine-grained outcomes according to SWE-bench Appendix C.5 (Table 22)
    breaking_resolved_ids = set()
    partially_resolved_ids = set()
    work_in_progress_ids = set()
    no_op_ids = set()
    compile_error_ids = set()
    regression_ids = set()

    # iterate through dataset and check if the instance has been run
    for instance in full_dataset:
        instance_id = instance[KEY_INSTANCE_ID]
        if instance_id not in predictions:
            incomplete_ids.add(instance_id)
            continue
        prediction = predictions[instance_id]
        if prediction.get("model_patch", None) in ["", None]:
            empty_patch_ids.add(instance_id)
            continue
        report_file = (
            RUN_EVALUATION_LOG_DIR
            / run_id
            / prediction["model_name_or_path"].replace("/", "__")
            / prediction[KEY_INSTANCE_ID]
            / "report.json"
        )
        if report_file.exists():
            report = json.loads(report_file.read_text())
            instance_report = report[instance_id]
            if "error" in instance_report:
                error_ids.add(instance_id)
            else:
                completed_ids.add(instance_id)
            if instance_report.get("error"):
                continue
            # Classify into 6 detailed outcomes
            d_status = instance_report.get("detailed_status")
            if not d_status:
                d_status = classify_detailed_status(
                    instance_report.get("tests_status", {}),
                    patch_successfully_applied=instance_report.get("patch_successfully_applied", False),
                    patch_exists=instance_report.get("patch_exists", True),
                )

            if instance_report.get("resolved") or d_status == DetailedResolvedStatus.RESOLVED.value:
                resolved_ids.add(instance_id)
            else:
                unresolved_ids.add(instance_id)
                if d_status == DetailedResolvedStatus.BREAKING_RESOLVED.value:
                    breaking_resolved_ids.add(instance_id)
                elif d_status == DetailedResolvedStatus.PARTIALLY_RESOLVED.value:
                    partially_resolved_ids.add(instance_id)
                elif d_status == DetailedResolvedStatus.WORK_IN_PROGRESS.value:
                    work_in_progress_ids.add(instance_id)
                elif d_status == DetailedResolvedStatus.NO_OP.value:
                    no_op_ids.add(instance_id)
                elif d_status == DetailedResolvedStatus.COMPILE_ERROR.value:
                    compile_error_ids.add(instance_id)
                elif d_status == DetailedResolvedStatus.REGRESSION.value:
                    regression_ids.add(instance_id)
        else:
            error_ids.add(instance_id)

    dataset_ids = {i[KEY_INSTANCE_ID] for i in full_dataset}
    submitted_in_dataset = sorted(set(predictions.keys()) & dataset_ids)
    print(f"Total instances: {len(full_dataset)}")
    print(f"Instances submitted: {len(submitted_in_dataset)}")
    print(f"Instances completed: {len(completed_ids)}")
    print(f"Instances incomplete: {len(incomplete_ids)}")
    print(f"Instances resolved: {len(resolved_ids)}")
    print(f"Instances unresolved: {len(unresolved_ids)}")
    print(f"  - Breaking Resolved: {len(breaking_resolved_ids)}")
    print(f"  - Partially Resolved: {len(partially_resolved_ids)}")
    print(f"  - Work in Progress: {len(work_in_progress_ids)}")
    print(f"  - No-Op: {len(no_op_ids)}")
    print(f"  - Compile Error: {len(compile_error_ids)}")
    print(f"  - Regression: {len(regression_ids)}")
    print(f"Instances with empty patches: {len(empty_patch_ids)}")
    print(f"Instances with errors: {len(error_ids)}")
    print(f"Unstopped containers: {len(unstopped_containers)}")
    print(f"Unremoved images: {len(unremoved_images)}")

    # write report to file
    report = {
        "total_instances": len(full_dataset),
        "submitted_instances": len(submitted_in_dataset),
        "completed_instances": len(completed_ids),
        "resolved_instances": len(resolved_ids),
        "unresolved_instances": len(unresolved_ids),
        "breaking_resolved_instances": len(breaking_resolved_ids),
        "partially_resolved_instances": len(partially_resolved_ids),
        "work_in_progress_instances": len(work_in_progress_ids),
        "no_op_instances": len(no_op_ids),
        "compile_error_instances": len(compile_error_ids),
        "regression_instances": len(regression_ids),
        "empty_patch_instances": len(empty_patch_ids),
        "error_instances": len(error_ids),
        "unstopped_instances": len(unstopped_containers),
        "completed_ids": list(sorted(completed_ids)),
        "incomplete_ids": list(sorted(incomplete_ids)),
        "empty_patch_ids": list(sorted(empty_patch_ids)),
        "submitted_ids": submitted_in_dataset,
        "resolved_ids": list(sorted(resolved_ids)),
        "unresolved_ids": list(sorted(unresolved_ids)),
        "breaking_resolved_ids": list(sorted(breaking_resolved_ids)),
        "partially_resolved_ids": list(sorted(partially_resolved_ids)),
        "work_in_progress_ids": list(sorted(work_in_progress_ids)),
        "no_op_ids": list(sorted(no_op_ids)),
        "compile_error_ids": list(sorted(compile_error_ids)),
        "regression_ids": list(sorted(regression_ids)),
        "error_ids": list(sorted(error_ids)),
        "unstopped_containers": list(sorted(unstopped_containers)),
        "unremoved_images": list(sorted(unremoved_images)),
        "schema_version": 2,
    }
    first_pred = next(iter(predictions.values()), {})
    model_label = str(first_pred.get("model_name_or_path") or "none").replace("/", "__")
    report_file = Path("reports") / (f"{model_label}.{run_id}.json")
    if not report_file.parent.exists():
        report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w") as f:
        print(json.dumps(report, indent=4), file=f)
    print(f"Report written to {report_file}")
    return report_file


def get_gold_predictions(dataset_name: str, split: str):
    """
    Get gold predictions for the given dataset and split.
    """
    dataset = load_swebench_dataset(dataset_name, split)
    return [
        {
            KEY_INSTANCE_ID: datum[KEY_INSTANCE_ID],
            "model_patch": datum["patch"],
            "model_name_or_path": "gold",
        } for datum in dataset
    ]


def main(
        dataset_name: str,
        split: str,
        instance_ids: list,
        predictions_path: str,
        max_workers: int,
        force_rebuild: bool,
        cache_level: str,
        clean: bool,
        open_file_limit: int,
        run_id: str,
        timeout: int,
        config_path: str,
        build_image_only: bool = False,
        skip_report: bool = False,
        retry_infra_errors: bool = True,
        report_only: bool = False,
    ):
    """
    Run evaluation harness for the given dataset and predictions.
    """
    assert len(run_id) > 0, "Run ID must be provided"

    # load predictions as map of instance_id to prediction
    if predictions_path == 'gold':
        print("Using gold predictions - ignoring predictions_path")
        predictions = get_gold_predictions(dataset_name, split)
    else:
        if predictions_path.endswith(".json"):
            with open(predictions_path, "r") as f:
                predictions = json.load(f)
        elif predictions_path.endswith(".jsonl"):
            with open(predictions_path, "r") as f:
                predictions = [json.loads(line) for line in f]
        else:
            raise ValueError("Predictions path must be \"gold\", .json, or .jsonl")
    predictions = {pred[KEY_INSTANCE_ID]: pred for pred in predictions}

    if report_only:
        full_dataset = load_swebench_dataset(dataset_name, split, instance_ids)
        make_run_report(predictions, full_dataset, None, run_id)
        return

    # set open file limit
    resource.setrlimit(resource.RLIMIT_NOFILE, (open_file_limit, open_file_limit))
    client = get_docker_client(timeout=300, version="1.45")

    # get dataset from predictions
    dataset = get_dataset_from_preds(
        dataset_name,
        split,
        instance_ids,
        predictions,
        run_id,
        retry_infra_errors=retry_infra_errors,
    )
    full_dataset = load_swebench_dataset(dataset_name, split, instance_ids)
    existing_images = list_images(client) if (clean or cache_level != "instance") else set()
    print(f"Running {len(dataset)} unevaluated instances...")
    if not dataset:
        print("No instances to run.")
    else:
        # build environment images + run instances
        build_env_images(client, dataset, force_rebuild, max_workers)
        run_instances(predictions, dataset, cache_level, clean, force_rebuild, max_workers, run_id, timeout, config_path=config_path,build_image_only=build_image_only)

    if clean or cache_level != "instance":
        clean_images(client, existing_images, cache_level, clean)
    if not skip_report:
        make_run_report(predictions, full_dataset, client, run_id)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dataset_name", default="princeton-nlp/SWE-bench_Lite", type=str, help="Name of dataset or path to JSON file.")
    parser.add_argument("--split", type=str, default="test", help="Split of the dataset")
    parser.add_argument("--instance_ids", nargs="+", type=str, help="Instance IDs to run (space separated)")
    parser.add_argument("--predictions_path", type=str, help="Path to predictions file - if 'gold', uses gold predictions", required=True)
    parser.add_argument("--max_workers", type=int, default=4, help="Maximum number of workers (should be <= 75%% of CPU cores)")
    parser.add_argument("--open_file_limit", type=int, default=4096, help="Open file limit")
    parser.add_argument(
        "--timeout", type=int, default=1_800, help="Timeout (in seconds) for running tests for each instance"
        )
    parser.add_argument(
        "--force_rebuild", type=str2bool, default=False, help="Force rebuild of all images"
    )
    parser.add_argument(
        "--cache_level",
        type=str,
        choices=["none", "base", "env", "instance"],
        help="Cache level - remove images above this level",
        default="env",
    )
    # if clean is true then we remove all images that are above the cache level
    # if clean is false, we only remove images above the cache level if they don't already exist
    parser.add_argument(
        "--clean", type=str2bool, default=False, help="Clean images above cache level"
    )
    parser.add_argument("--run_id", type=str, required=True, help="Run ID - identifies the run")
    parser.add_argument("--config_path", type=str,required=True, help="Path to config file")
    parser.add_argument(
        "--build_image_only",
        type=str2bool,
        required=True,
        help="If true, only build the images and do not run the instances",
    )
    parser.add_argument(
        "--skip_report",
        type=str2bool,
        default=False,
        help="Skip writing the aggregate run report (used for per-instance streaming eval)",
    )
    parser.add_argument(
        "--retry_infra_errors",
        type=str2bool,
        default=True,
        help="Re-evaluate existing reports marked with infra_error=True",
    )
    parser.add_argument(
        "--report_only",
        type=str2bool,
        default=False,
        help="Skip running instances and generate only the aggregate run report",
    )
    args = parser.parse_args()

    main(**vars(args))
