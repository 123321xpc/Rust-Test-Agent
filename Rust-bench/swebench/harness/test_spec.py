import hashlib
import json
import platform
import re
import toml
import json
from tqdm.auto import tqdm
import logging
import os,requests
from dataclasses import dataclass
from typing import Any, Union, cast, Optional, List
from datetime import datetime
from swebench.harness.repo_arch import GithubApiPool, get_cargo_test_cmd, get_cargo_test_cmd_wo_features, get_repo_arch
from swebench.harness.make_test_cmds import make_test_cmds
from swebench.harness.constants import (
    SWEbenchInstance,
    KEY_INSTANCE_ID,
    FAIL_TO_PASS,
    PASS_TO_PASS,
    MAP_REPO_TO_INSTALL,
    MAP_REPO_TO_REQS_PATHS,
    MAP_REPO_VERSION_TO_SPECS,
    USE_X86,
    SWE_BENCH_URL_RAW,
    NON_OSDK_CRATES,
    OSDK_CRATES
)
from swebench.harness.dockerfiles import (
    get_dockerfile_base,
    get_dockerfile_env,
    get_dockerfile_instance,
    get_dockerfile_env_asterinas,
)
from swebench.harness.utils import (
    get_test_directives,
)
#TODO:path
TEST_COMMANDS_DIR = os.path.join(os.path.dirname(__file__), "save", "test_commands")

logger = logging.getLogger(__name__)

DIFF_MODIFIED_FILE_REGEX = r"--- a/(.*)"

default_config = {
        "rustc": "1.81.0",
        "pre_install": [
            "git submodule update --init --recursive",
        ],
    }
#todo
threshold_time = "2024-11-27"

RUST_RELEASE_DATES = [
    ("2015-05-15", "1.0.0"),
    ("2015-06-25", "1.1.0"),
    ("2015-08-07", "1.2.0"),
    ("2015-09-17", "1.3.0"),
    ("2015-10-29", "1.4.0"),
    ("2015-12-10", "1.5.0"),
    ("2016-01-21", "1.6.0"),
    ("2016-03-03", "1.7.0"),
    ("2016-04-14", "1.8.0"),
    ("2016-05-26", "1.9.0"),
    ("2016-07-07", "1.10.0"),
    ("2016-08-18", "1.11.0"),
    ("2016-09-29", "1.12.0"),
    ("2016-10-20", "1.12.1"),
    ("2016-11-10", "1.13.0"),
    ("2016-12-22", "1.14.0"),
    ("2017-02-02", "1.15.0"),
    ("2017-02-09", "1.15.1"),
    ("2017-03-16", "1.16.0"),
    ("2017-04-27", "1.17.0"),
    ("2017-06-08", "1.18.0"),
    ("2017-07-20", "1.19.0"),
    ("2017-08-31", "1.20.0"),
    ("2017-10-12", "1.21.0"),
    ("2017-11-22", "1.22.0"),
    ("2017-11-22", "1.22.1"),
    ("2018-01-04", "1.23.0"),
    ("2018-02-15", "1.24.0"),
    ("2018-03-01", "1.24.1"),
    ("2018-03-29", "1.25.0"),
    ("2018-05-10", "1.26.0"),
    ("2018-05-29", "1.26.1"),
    ("2018-06-05", "1.26.2"),
    ("2018-06-21", "1.27.0"),
    ("2018-07-10", "1.27.1"),
    ("2018-07-20", "1.27.2"),
    ("2018-08-02", "1.28.0"),
    ("2018-09-13", "1.29.0"),
    ("2018-09-25", "1.29.1"),
    ("2018-10-11", "1.29.2"),
    ("2018-10-25", "1.30.0"),
    ("2018-11-08", "1.30.1"),
    ("2018-12-06", "1.31.0"),
    ("2018-12-20", "1.31.1"),
    ("2019-01-17", "1.32.0"),
    ("2019-02-28", "1.33.0"),
    ("2019-04-11", "1.34.0"),
    ("2019-04-25", "1.34.1"),
    ("2019-05-14", "1.34.2"),
    ("2019-05-23", "1.35.0"),
    ("2019-07-04", "1.36.0"),
    ("2019-08-15", "1.37.0"),
    ("2019-09-20", "1.38.0"),
    ("2019-11-07", "1.39.0"),
    ("2019-12-19", "1.40.0"),
    ("2020-01-30", "1.41.0"),
    ("2020-02-27", "1.41.1"),
    ("2020-03-12", "1.42.0"),
    ("2020-04-23", "1.43.0"),
    ("2020-05-07", "1.43.1"),
    ("2020-06-04", "1.44.0"),
    ("2020-06-18", "1.44.1"),
    ("2020-07-16", "1.45.0"),
    ("2020-07-30", "1.45.1"),
    ("2020-08-03", "1.45.2"),
    ("2020-08-27", "1.46.0"),
    ("2020-10-08", "1.47.0"),
    ("2020-11-19", "1.48.0"),
    ("2020-12-31", "1.49.0"),
    ("2021-02-11", "1.50.0"),
    ("2021-03-25", "1.51.0"),
]

RUST_RELEASE_DATES.extend([
    ("2021-05-06", "1.52.0"),
    ("2021-06-17", "1.53.0"),
    ("2021-07-29", "1.54.0"),
    ("2021-09-09", "1.55.0"),
    ("2021-10-21", "1.56.0"),
    ("2021-12-02", "1.57.0"),
    ("2022-01-13", "1.58.0"),
    ("2022-02-24", "1.59.0"),
    ("2022-04-07", "1.60.0"),
    ("2022-05-19", "1.61.0"),
    ("2022-06-30", "1.62.0"),
    ("2022-08-11", "1.63.0"),
    ("2022-09-22", "1.64.0"),
    ("2022-11-03", "1.65.0"),
    ("2022-12-15", "1.66.0"),
    ("2023-01-26", "1.67.0"),
    ("2023-03-09", "1.68.0"),
    ("2023-04-20", "1.69.0"),
    ("2023-06-01", "1.70.0"),
    ("2023-07-13", "1.71.0"),
    ("2023-08-24", "1.72.0"),
    ("2023-10-05", "1.73.0"),
    ("2023-11-16", "1.74.0"),
    ("2023-12-28", "1.75.0"),
    ("2024-02-08", "1.76.0"),
])

RUST_RELEASE_DATES.extend([
    ("2024-02-08", "1.76.0"),
    ("2024-03-21", "1.77.0"),
    ("2024-03-28", "1.77.1"),
    ("2024-03-30", "1.77.2"),
    ("2024-05-02", "1.78.0"),
    ("2024-06-13", "1.79.0"),
    ("2024-07-25", "1.80.0"),
    ("2024-08-08", "1.80.1"),
    ("2024-09-05", "1.81.0"),
    ("2024-10-17", "1.82.0"),
    ("2024-11-28", "1.83.0"),
    ("2025-01-09", "1.84.0"),
    ("2025-01-30", "1.84.1"),
    ("2025-02-20", "1.85.0"),
    ("2025-03-23", "1.85.1"),
    ("2025-04-03", "1.86.0"),
    ("2025-05-15", "1.87.0"),
    ("2025-06-26", "1.88.0"),
    ("2025-08-07", "1.89.0"),
    ("2025-09-18", "1.90.0"),
    ("2025-10-30", "1.91.0"),
    ("2025-11-10", "1.91.1"),
    ("2025-12-11", "1.92.0"),
    ("2026-01-22", "1.93.0"),
    ("2026-02-12", "1.93.1"),
    ("2026-03-05", "1.94.0"),
    ("2026-03-26", "1.94.1"),
    ("2026-04-16", "1.95.0"),
    ("2026-05-28", "1.96.0"),
    ("2026-07-05", "1.96.1"),
    ("2026-07-09", "1.97.0"),
    ("2026-07-16", "1.97.1"),
    ("2026-08-20", "1.98.0"),
    ("2026-09-03", "1.98.1"),
    ("2026-10-01", "1.99.0"),
    ("2026-10-16", "1.99.1"),
    ("2026-11-12", "1.100.0"),
    ("2026-11-27", "1.100.1"),
])

ARCHIVE_SNAPSHOT_CUTOFF = "2026-11-02"


def _append_cargo_lts_commands(setup_commands: list[str], time: str) -> None:
    """Configure Cargo index snapshot for `time`, or online sparse update for dates after archive cutoff."""
    if time <= ARCHIVE_SNAPSHOT_CUTOFF:
        setup_commands.append(f"cargo lts {time}")
        setup_commands.append("cargo update")
        return

    setup_commands.append(
        "mkdir -p /root/.cargo && printf '%s\\n' "
        "'[source.crates-io]' "
        "\"replace-with = 'rsproxy-sparse'\" "
        "'[source.rsproxy-sparse]' "
        "'registry = \"sparse+https://rsproxy.cn/index/\"' "
        "'[net]' "
        "'git-fetch-with-cli = true' "
        "> /root/.cargo/config"
    )
    setup_commands.append("cargo update")

def get_rust_version_for_date(target_date: str) -> str:
    """
    根据给定日期返回应该使用的 Rust 版本
    参数 target_date 格式为 'YYYY-MM-DD'
    """
    # print(f"target_date:{target_date}")
    date_part = target_date.split("T")[0]
    target_datetime = datetime.strptime(date_part, "%Y-%m-%d")
    
    
    selected_version = "1.81.0"
    
    
    sorted_releases = sorted(RUST_RELEASE_DATES, key=lambda x: datetime.strptime(x[0], "%Y-%m-%d"), reverse=True)
    
    
    for release_date, version in sorted_releases:
        release_datetime = datetime.strptime(release_date, "%Y-%m-%d")
        if release_datetime <= target_datetime:
            selected_version = version
            break
            
    return selected_version

@dataclass
class TestSpec:
    """
    A dataclass that represents a test specification for a single instance of SWE-bench.
    """
    instance_id: str
    repo: str
    version: str
    repo_script_list: list[str]
    pre_run_list: list[str]
    eval_script_list: list[str]
    env_script_list: list[str]
    arch: str
    cargo_toml: str
    FAIL_TO_PASS: list[str]
    PASS_TO_PASS: list[str]
    tests_changed: list[str]
    image_tag: str
    base_commit: str = ""
    rust_version: str = ""

    @property
    def setup_env_script(self):
        return "\n".join(["#!/bin/bash", "set -euxo pipefail"] + self.env_script_list) + "\n"

    @property
    def eval_script(self):
        commands = list(self.eval_script_list)
        if os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT"):
            lock_dir = f"/cargo-cache/lockfiles/{self.instance_id}"
            restore_locks = [
                f"if [[ -d {lock_dir} ]]; then while IFS= read -r -d '' cached_lock; do "
                f"relative=${{cached_lock#{lock_dir}/}}; destination=\"/workspace/$relative\"; "
                "patch_status=$(git -C /workspace status --porcelain -- \"$relative\" 2>/dev/null || true); "
                "if [[ -z \"$patch_status\" ]]; then "
                "mkdir -p \"$(dirname \"$destination\")\"; "
                "cp \"$cached_lock\" \"$destination\"; "
                "fi; "
                f"done < <(find {lock_dir} -type f -name Cargo.lock -print0); fi",
            ]
            patch_index = next((i for i, command in enumerate(commands)
                                if "ERROR: failed to apply test patch" in command), None)
            if patch_index is not None:
                commands[patch_index + 1:patch_index + 1] = restore_locks
            else:
                workspace_index = next((i for i, command in enumerate(commands)
                                        if command == "cd /workspace"), -1)
                commands[workspace_index + 1:workspace_index + 1] = restore_locks
            commands.insert(0, "export CARGO_NET_OFFLINE=true")
        return "\n".join(["#!/bin/bash", "set -uxo pipefail"] + commands) + "\n"
        # Don't exit early because we need to revert tests at the end

    @property
    def pre_run_script(self):
        return "\n".join(["#!/bin/bash", "set -euxo pipefail"] + self.pre_run_list) + "\n"

    @property
    def install_repo_script(self):
        if self.repo_script_list is None:
            return ""
        return "\n".join(["#!/bin/bash", "set -euxo pipefail"] + self.repo_script_list) + "\n"

    @property
    def base_image_key(self):
        if self.repo == "asterinas/asterinas":
            if self.version =="0.1" or self.version == '0.2':
                return f"jinuxdev/jinux:{self.image_tag}"
            return f"asterinas/asterinas:{self.image_tag}"
        return f"rustb.base.{self.arch}:latest"

    @property
    def env_image_key(self):
        """
        The key for the environment image is based on the hash of the environment script list.
        If the environment script list changes, the image will be rebuilt automatically.

        Note that old images are not automatically deleted, so consider cleaning up old images periodically.
        """
        hash_object = hashlib.sha256()
        hash_object.update(str(self.env_script_list).encode("utf-8"))
        hash_value = hash_object.hexdigest()
        val = hash_value[:22]
        return f"rustb.env.{self.arch}.{self.repo.replace('/','_').lower()}:{val}"

    @property
    def instance_image_key(self):
        container_name = self.repo.replace('/', '__').lower()
        instance_id = self.instance_id
        tag_suffix = instance_id.split('-')[-1] if instance_id else ''
        toolchain = re.sub(r"[^A-Za-z0-9_.-]+", "-", self.rust_version or "default")
        commit = (self.base_commit or "unknown")[:12]
        setup_hash = hashlib.sha256(self.install_repo_script.encode("utf-8")).hexdigest()[:10]
        container_tag = f"pr-{tag_suffix}-rust-{toolchain}-{commit}-{setup_hash}"
        # return f"rustb.eval.{self.arch}.{self.instance_id.lower()}:latest"
        return f"rustbench/{container_name}:{container_tag}"

    def get_instance_container_name(self, run_id=None):
        if not run_id:
            return f"rustb.eval.{self.instance_id}"
        return f"rustb.eval.{self.instance_id}.{run_id}"

    @property
    def base_dockerfile(self):
        return get_dockerfile_base(self.platform, self.arch)

    @property
    def env_dockerfile(self):
        if self.repo == "asterinas/asterinas":
            return get_dockerfile_env_asterinas(self.platform, tag=self.image_tag)
        return get_dockerfile_env(self.platform, self.arch)

    @property
    def instance_dockerfile(self):
        return get_dockerfile_instance(self.platform, self.env_image_key)

    @property
    def platform(self):
        if self.arch == "x86_64":
            return "linux/x86_64"
        elif self.arch == "arm64":
            return "linux/arm64/v8"
        else:
            raise ValueError(f"Invalid architecture: {self.arch}")


def get_test_specs_from_dataset(dataset: Union[list[SWEbenchInstance], list[TestSpec]]) -> list[TestSpec]:
    """
    Idempotent function that converts a list of SWEbenchInstance objects to a list of TestSpec objects.
    """
    if isinstance(dataset[0], TestSpec):
        return cast(list[TestSpec], dataset)
    typed_dataset = cast(list[SWEbenchInstance], dataset)
    progress_bar = tqdm(typed_dataset, desc="Converting instances to test specs")
    mapped_results = map(make_docker_test_spec, progress_bar)
    filtered_result = [item for item in mapped_results if item is not None]
    return filtered_result


def make_repo_script_list(specs, repo, repo_directory, base_commit, env_name,time):
    """
    Create a list of bash commands to set up the repository for testing.
    This is the setup script for the instance image.
    """
    repo_name = repo.split("/")[1] if "/" in repo else repo
    setup_commands = [
        "pwd",
        # "cargo clean",
        # f"git clone -o origin https://github.com/{repo} {repo_directory}",
        # f"chmod -R 777 {repo_directory}",  # So nonroot user can run tests
        f"cd {repo_directory}",
        f"git reset --hard {base_commit}",
        f"cp -r {repo_directory} /home/{repo_name}"
    ]

    
    rust_version = specs.get("task_rust_version") or get_rust_version_for_date(time)
    setup_commands.append(f"rustup toolchain install {rust_version} && rustup default {rust_version}")
    if specs.get("task_rust_version"):
        setup_commands.append(f"export RUSTUP_TOOLCHAIN={rust_version}")
    setup_commands.append("rustc --version")

    if repo != "asterinas/asterinas":
        _append_cargo_lts_commands(setup_commands, time)

    if repo in MAP_REPO_TO_INSTALL:
        setup_commands.append(MAP_REPO_TO_INSTALL[repo])

    # Run pre-install set up if provided
    if "pre_install" in specs:
        for pre_install in specs["pre_install"]:
            setup_commands.append(pre_install)

    if "install" in specs:
        setup_commands.append(specs["install"])
    return setup_commands

def make_env_script_list(instance, specs, repo, repo_directory, env_name):
    """
    Creates the list of commands to set up the conda environment for testing.
    This is the setup script for the environment image.
    """
    HEREDOC_DELIMITER = "EOF_59812759871"
    env_setup_commands = specs.get("env_setup", [])  
    reqs_commands = [
        f"MAX_RETRIES=5",
        f"""
        retry() {{
            local attempt=0
            local command="$*"
            until $command; do
                attempt=$((attempt + 1))
                if [ $attempt -ge $MAX_RETRIES ]; then
                    echo "Command '$command' failed after $MAX_RETRIES attempts. Exiting."
                    exit 1
                fi
                echo "Command '$command' failed. Retrying... (Attempt $attempt/$MAX_RETRIES)"
            done
        }}
        """,
        f"retry git clone -o origin https://github.com/{repo} {repo_directory}",
        f"chmod -R 777 {repo_directory}",  # So nonroot user can run tests
        f"cd {repo_directory}",
        *env_setup_commands,
    ]

    return reqs_commands

def make_test_patch_apply_command(test_patch):
    delimiter = "EOF_114329324912"
    return (
        'test_patch_dir=$(mktemp -d)\n'
        f'cat > "$test_patch_dir/test.patch" <<\'{delimiter}\'\n{test_patch}\n{delimiter}\n'
        'if ! git apply --ignore-whitespace -v "$test_patch_dir/test.patch"; then\n'
        '  echo "Test patch did not apply directly; trying a three-way merge"\n'
        '  merge_dir=$(mktemp -d)\n'
        '  if ! git clone --no-hardlinks -q . "$merge_dir" >/dev/null 2>&1; then '
        'echo "ERROR: failed to apply test patch: cannot prepare three-way merge"; exit 1; fi\n'
        '  if ! (cd "$merge_dir" && git apply --ignore-whitespace "$test_patch_dir/test.patch"); then '
        'rm -rf "$merge_dir"; '
        'echo "ERROR: failed to apply test patch"; exit 1; fi\n'
        '  (cd "$merge_dir" && git add --force --all && '
        'git diff --cached --binary HEAD > "$test_patch_dir/merged.patch") || '
        '{ echo "ERROR: failed to apply test patch: cannot prepare three-way merge"; exit 1; }\n'
        '  rm -rf "$merge_dir"\n'
        '  git_dir=$(git rev-parse --git-dir) && mkdir -p "$git_dir/info" && touch "$git_dir/info/exclude"\n'
        '  for ig in "/.cargo/" "/target/"; do grep -qxF "$ig" "$git_dir/info/exclude" || echo "$ig" >> "$git_dir/info/exclude"; done\n'
        '  git add --all && git apply --3way --index "$test_patch_dir/merged.patch" || '
        '{ echo "ERROR: failed to apply test patch: three-way merge conflicted"; exit 1; }\n'
        'fi'
    )


def _make_offline_test_commands(test_commands: list[str]) -> list[str]:
    """Rewrite cargo test commands for offline cached execution without --frozen."""
    if not os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT"):
        return [
            f"if [[ -f Cargo.lock ]]; then {command.replace('cargo test', 'cargo test --locked')}; "
            f"else {command}; fi"
            if "cargo test" in command and "--locked" not in command
            else command
            for command in test_commands
        ]
    updated = []
    for command in test_commands:
        if "cargo test" not in command:
            updated.append(command)
            continue
        cmd_compat = (
            command.replace(" --frozen", "")
            .replace(" --offline", "")
            .replace(" --locked", "")
        )
        cmd_offline = cmd_compat.replace("cargo test", "cargo test --offline", 1)
        updated.append(
            f'if cargo test --help 2>&1 | grep -F -- "--offline" >/dev/null 2>&1; '
            f'then {cmd_offline}; else {cmd_compat}; fi'
        )
    return updated


def _workspace_setup_commands(repo_directory: str) -> list[str]:
    """Initialize /workspace git identity, USER, and offline cargo config."""
    return [
        "mkdir -p /workspace",
        f"cp -r {repo_directory}/. /workspace || {{ echo 'ERROR: failed to copy repository to /workspace'; exit 1; }}",
        "git config --global --add safe.directory /workspace",  # for nonroot user
        "cd /workspace",
        'export USER="${USER:-root}"',
        "git config core.fileMode false",
        'if [[ -z "$(git config --global --get user.email || true)" ]]; then git config --global user.email "${GIT_AUTHOR_EMAIL:-rustbench@example.com}"; fi',
        'if [[ -z "$(git config --global --get user.name || true)" ]]; then git config --global user.name "${GIT_AUTHOR_NAME:-RustBench}"; fi',
        "if [[ ! -f /workspace/.cargo/config && ! -f /workspace/.cargo/config.toml && -f /root/.cargo/config ]]; then mkdir -p /workspace/.cargo && cp /root/.cargo/config /workspace/.cargo/config; fi",
    ]


def _guard_eval_test_commands(test_commands: list[str]) -> list[str]:
    """Preserve fatal signal exit codes (>=128) across final git reset cleanup."""
    guarded = ["_eval_fatal_rc=0"]
    for command in test_commands:
        stripped = command.strip()
        if not stripped or (
            stripped.startswith(("cd ", "export "))
            and "&&" not in stripped
            and ";" not in stripped
            and "\n" not in stripped
        ):
            guarded.append(command)
        else:
            guarded.append(
                f"{{\n{stripped}\n}} || {{ _rc=$?; if (( _rc >= 128 )); then _eval_fatal_rc=$_rc; fi; }}"
            )
    return guarded


def make_eval_script_list(instance, specs, env_name, repo_directory, base_commit, test_patch, tests_changed,time):
    """
    Applies the test patch and runs the tests.
    """
    test_files = re.findall(DIFF_MODIFIED_FILE_REGEX, test_patch)
    # Reset test files to the state they should be in before the patch.
    reset_tests_command = [f"git reset --hard {base_commit}", "git clean -fd"]
    if instance["instance_id"] == "asterinas__asterinas-1138":
        reset_tests_command = [f"git checkout {base_commit} {' '.join(test_files)} && rm -rf /testbed/osdk/my-first-os"]
    apply_test_patch_command = make_test_patch_apply_command(test_patch)
    diff_cmd = "git diff"
    git_status_cmd = "git status"

    # test_commands = make_test_cmds(instance, specs, env_name, repo_directory, base_commit, test_patch, tests_changed)
    # if test_commands is None:
    test_commands = []
    
    if os.path.exists(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json")):
        with open(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json"),'r',encoding='utf-8') as f:
            test_commands = json.load(f)
    else:
        pool = GithubApiPool(tokens=os.environ["GITHUB_TOKEN"])
        repo = get_repo_arch(
            pool,
            instance['repo'].split("/")[0],
            instance['repo'].split("/")[1],
            base_commit,
            timeout=30,
        )
        test_commands = get_cargo_test_cmd(repo, tests_changed)
        if test_commands is None or test_commands == []:
            return None
        # write test commands
        test_commands_output_dir = os.path.join(os.path.dirname(__file__),'save','test_commands',instance['repo'].replace('/','__'))
        os.makedirs(test_commands_output_dir,exist_ok=True)
        test_commands_output_path = os.path.join(test_commands_output_dir,f"{instance['instance_id']}.json")
        with open(test_commands_output_path,'w',encoding='utf-8') as f:
            json.dump(test_commands,f)

    if specs.get("task_rust_version"):
        test_commands.insert(0, f"export RUSTUP_TOOLCHAIN={specs['task_rust_version']}")
    test_commands = _make_offline_test_commands(test_commands)


    eval_commands = []
    if "eval_commands" in specs:
        eval_commands += specs["eval_commands"]
    eval_commands += _workspace_setup_commands(repo_directory)
    if "install" in specs:
        eval_commands.append(specs["install"])
    eval_commands += [
        apply_test_patch_command,
        # git_status_cmd,
        # diff_cmd,
        *_guard_eval_test_commands(test_commands),
        # git_status_cmd,
        *(reset_tests_command),
        'if (( ${_eval_fatal_rc:-0} != 0 )); then exit "$_eval_fatal_rc"; fi',
    ]
    return eval_commands

def make_pre_run_list(instance, specs, repo, repo_directory, base_commit, env_name,test_patch,tests_changed,time):

    test_files = re.findall(DIFF_MODIFIED_FILE_REGEX, test_patch)
    # Reset test files to the state they should be in before the patch.
    reset_tests_command = [f"git reset --hard {base_commit}", "git clean -fd"]
    # apply_test_patch_command = (
    #     f"git apply -v - <<'{HEREDOC_DELIMITER}'\n{test_patch}\n{HEREDOC_DELIMITER}"
    # )
    diff_cmd = "git diff"
    git_status_cmd = "git status"
    test_commands = []
    if os.path.exists(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json")):
        with open(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json"),'r',encoding='utf-8') as f:
            test_commands = json.load(f)
    else:
        pool = GithubApiPool(tokens=os.environ["GITHUB_TOKEN"])
        repo = get_repo_arch(
            pool,
            instance['repo'].split("/")[0],
            instance['repo'].split("/")[1],
            base_commit,
            timeout=30,
        )
        test_commands = get_cargo_test_cmd(repo, tests_changed)
    if test_commands is None or test_commands == []:
        return None

    eval_commands = []
    if "eval_commands" in specs:
        eval_commands += specs["eval_commands"]
    eval_commands += [
        f"git config --global --add safe.directory {repo_directory}",  # for nonroot user
        f"cd {repo_directory}",
    ]
    # if "install" in specs:
    #     eval_commands.append(specs["install"])
    eval_commands += [
        # apply_test_patch_command,
        git_status_cmd,
        *(test_commands),
        git_status_cmd,
        *(reset_tests_command),
    ]
    return eval_commands

def make_nightly_repo_script_list(specs, repo, repo_directory, base_commit, env_name,time) -> Union[List[str], None]:
    """
    Create a list of bash commands to set up the repository for testing.
    This is the setup script for the instance image.
    """
    repo_name = repo.split("/")[1] if "/" in repo else repo
    setup_commands = [
        "pwd",
        # f"git clone -o origin https://github.com/{repo} {repo_directory}",
        # f"chmod -R 777 {repo_directory}",  # So nonroot user can run tests
        # f"cargo clean",
        f"cd {repo_directory}",
        f"git reset --hard {base_commit}",
        f"cp -r {repo_directory} /home/{repo_name}"
    ]

    
    
    rust_version = specs.get("task_rust_version") or f"nightly-{time}"
    setup_commands.append(f"rustup toolchain install {rust_version} && rustup default {rust_version}")
    if specs.get("task_rust_version"):
        setup_commands.append(f"export RUSTUP_TOOLCHAIN={rust_version}")
    setup_commands.append("rustc --version")

    if repo != "asterinas/asterinas":
        _append_cargo_lts_commands(setup_commands, time)

    if repo in MAP_REPO_TO_INSTALL:
        setup_commands.append(MAP_REPO_TO_INSTALL[repo])

    # Run pre-install set up if provided
    if "pre_install" in specs:
        for pre_install in specs["pre_install"]:
            setup_commands.append(pre_install)

    if "install" in specs:
        setup_commands.append(specs["install"])
    return setup_commands

def make_eval_script_list_wo_features(instance, specs, env_name, repo_directory, base_commit, test_patch, tests_changed,time):
    """
    Applies the test patch and runs the tests.
    """
    HEREDOC_DELIMITER = "EOF_114329324912"
    test_files = re.findall(DIFF_MODIFIED_FILE_REGEX, test_patch)
    # Reset test files to the state they should be in before the patch.
    reset_tests_command = [f"git reset --hard {base_commit}", "git clean -fd"]
    if instance["instance_id"] == "asterinas__asterinas-1138":
        reset_tests_command = [f"git checkout {base_commit} {' '.join(test_files)} && rm -rf /testbed/osdk/my-first-os"]
    apply_test_patch_command = make_test_patch_apply_command(test_patch)
    diff_cmd = "git diff"
    git_status_cmd = "git status"
    test_commands = []
    if os.path.exists(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json")):
        with open(os.path.join(TEST_COMMANDS_DIR,instance['repo'].replace('/','__'),f"{instance['instance_id']}.json"),'r',encoding='utf-8') as f:
            test_commands = json.load(f)
    else:
        pool = GithubApiPool(tokens=os.environ["GITHUB_TOKEN"])
        repo = get_repo_arch(
            pool,
            instance['repo'].split("/")[0],
            instance['repo'].split("/")[1],
            base_commit,
            timeout=30,
        )
        test_commands = get_cargo_test_cmd_wo_features(repo, tests_changed)
            
        if test_commands is None or test_commands == []:
            return None
        # write test commands
        test_commands_output_dir = os.path.join(os.path.dirname(__file__),'save','test_commands',instance['repo'].replace('/','__'))
        os.makedirs(test_commands_output_dir,exist_ok=True)
        test_commands_output_path = os.path.join(test_commands_output_dir,f"{instance['instance_id']}.json")
        with open(test_commands_output_path,'w',encoding='utf-8') as f:
            json.dump(test_commands,f)

    if specs.get("task_rust_version"):
        test_commands.insert(0, f"export RUSTUP_TOOLCHAIN={specs['task_rust_version']}")
    test_commands = _make_offline_test_commands(test_commands)


    eval_commands = []
    if "eval_commands" in specs:
        eval_commands += specs["eval_commands"]
    eval_commands += _workspace_setup_commands(repo_directory)
    if "install" in specs:
        eval_commands.append(specs["install"])
    eval_commands += [
        apply_test_patch_command,
        git_status_cmd,
        diff_cmd,
        *_guard_eval_test_commands(test_commands),
        git_status_cmd,
        *(reset_tests_command),
        'if (( ${_eval_fatal_rc:-0} != 0 )); then exit "$_eval_fatal_rc"; fi',
    ]
    return eval_commands

def _load_json_if_string(data_dict: dict, key: str) -> Any:
    """如果字典中指定键的值是字符串，则用json加载；否则直接返回值。"""
    value = data_dict.get(key) 
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            logger.error(f"Error decoding JSON for key '{key}', value '{value[:100]}...': {e}")
            
            return value 
    return value

def _determine_arch(instance_id: str, use_x86_override_list: set) -> str:
    """根据机器平台和实例ID判断架构。"""
    # USE_X86 应该作为参数传入或从常量模块导入
    if platform.machine() in {"aarch64", "arm64"}:
        return "arm64" if instance_id not in use_x86_override_list else "x86_64"
    return "x86_64"

def _get_script_generation_time(instance: SWEbenchInstance) -> str:
    """从 instance 中获取用于脚本生成的时间字符串 (YYYY-MM-DD)。"""
    
    return instance["updated_at"].split("T")[0]

def _get_task_rust_version(instance: SWEbenchInstance) -> Optional[str]:
    """Return an explicitly recorded compiler version, if task metadata has one."""
    metadata = instance.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = None
    candidates = [instance.get("rust_version"), instance.get("rustc_version"), instance.get("rustc")]
    if isinstance(metadata, dict):
        candidates.extend([metadata.get("rust_version"), metadata.get("rustc_version"), metadata.get("rustc")])
    for candidate in candidates:
        if candidate is None or candidate == "":
            continue
        version = str(candidate).strip()
        if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+){1,2}|stable|beta|nightly)(?:-[A-Za-z0-9_.-]+)?", version):
            raise ValueError(f"Invalid Rust toolchain in task metadata: {candidate!r}")
        return version
    return None


def evaluation_toolchain_override(instance: SWEbenchInstance) -> Optional[str]:
    version = _get_task_rust_version(instance)
    specs = MAP_REPO_VERSION_TO_SPECS.get(instance.get("repo"), {}).get(instance.get("version"), default_config)
    if version is None and specs is not default_config:
        version = _get_task_rust_version({"rust_version": specs.get("rustc")})
    return version


def _preprocess_created_at_if_int(instance: SWEbenchInstance):
    """如果 instance["created_at"] 是整数时间戳，则将其原地转换为ISO格式字符串。"""
    
    
    created_at = instance.get("created_at")
    if isinstance(created_at, int):
        timestamp_s = created_at / 1000  
        date_time = datetime.fromtimestamp(timestamp_s)
        instance["created_at"] = date_time.strftime("%Y-%m-%dT%H:%M:%SZ")


# --- 2. 核心基函数 ---

def _create_test_spec_base(
    instance: SWEbenchInstance,
    repo_script_generator: callable ,
    eval_script_generator: callable,
    pre_run_script_generator: callable,
    is_nightly_setup: bool = False, 
    
    # MAP_REPO_VERSION_TO_SPECS, default_config, get_test_directives,
    # make_env_script_list 等都是可访问的
) -> Union[TestSpec, None]:
    if isinstance(instance, TestSpec): 
        return instance
    if not instance.get("version"): 
        logger.warning(f"Instance {instance.get('instance_id', 'UNKNOWN')} does not have a version field, skipping")
        return None

    instance_id = instance[KEY_INSTANCE_ID]
    repo = instance["repo"]
    version = instance["version"]
    base_commit = instance["base_commit"]
    test_patch = instance["test_patch"]

    if is_nightly_setup:
        _preprocess_created_at_if_int(instance)
    
    # 'time_for_scripts' 始终基于 'updated_at'，用于 repo_script_list 的生成
    time_for_scripts = _get_script_generation_time(instance)

    pass_to_pass = _load_json_if_string(instance, PASS_TO_PASS) 
    fail_to_pass = _load_json_if_string(instance, FAIL_TO_PASS) 

    env_name = "testbed"
    repo_directory = f"/{env_name}"
    specs = MAP_REPO_VERSION_TO_SPECS.get(repo, {}).get(version, default_config)
    task_rust_version = evaluation_toolchain_override(instance)
    if task_rust_version:
        specs = {**specs, "task_rust_version": task_rust_version}

    try:
        env_script_list = make_env_script_list(instance, specs, repo, repo_directory, env_name) 
    except Exception as e:
        logger.warning(f"Failed to create env script list for {instance_id}: {e}")
        return None

    
    if repo_script_generator is not None:
        repo_script_list = repo_script_generator(specs, repo, repo_directory, base_commit, env_name, time_for_scripts)
    else:
        repo_script_list = None

    arch = _determine_arch(instance_id, USE_X86) 
    cargo_toml = ""  
    tests_changed = list(dict.fromkeys(get_test_directives(instance))) 
    image_tag = MAP_REPO_VERSION_TO_SPECS.get(repo, {}).get(version, {}).get("image_tag", None)
    rust_version = task_rust_version or (
        f"nightly-{time_for_scripts}" if is_nightly_setup else get_rust_version_for_date(time_for_scripts)
    )

    if eval_script_generator is not None:
        eval_script_list = eval_script_generator(
            instance, specs, env_name, repo_directory, base_commit, test_patch, tests_changed, time_for_scripts
        )
        if eval_script_list and task_rust_version:
            eval_script_list.insert(0, f"export RUSTUP_TOOLCHAIN={task_rust_version}")
    else:
        eval_script_list = None


    pre_run_list_val = []
    if pre_run_script_generator is not None:
        pre_run_list_val = pre_run_script_generator( 
                instance, specs, repo, repo_directory, base_commit, env_name, test_patch, tests_changed,time_for_scripts
            )
    else:
        pre_run_list_val = None

    return TestSpec( 
        instance_id=instance_id,
        repo=repo,
        env_script_list=env_script_list,
        repo_script_list=repo_script_list,
        eval_script_list=eval_script_list,
        version=version,
        arch=arch,
        pre_run_list=pre_run_list_val, # TestSpec 应能接受空列表
        tests_changed=tests_changed,
        cargo_toml=cargo_toml,
        FAIL_TO_PASS=fail_to_pass,
        PASS_TO_PASS=pass_to_pass,
        image_tag=image_tag,
        base_commit=base_commit,
        rust_version=rust_version,
    )

# --- 3. 定义四个具体的工厂函数 ---

def make_docker_test_spec(instance: SWEbenchInstance) -> Union[TestSpec, None]: 
    return _create_test_spec_base(
        instance,
        repo_script_generator=None, 
        eval_script_generator=None, 
        pre_run_script_generator=None,
        is_nightly_setup=False
    )


def make_test_spec(instance: SWEbenchInstance) -> Union[TestSpec, None]: 
    return _create_test_spec_base(
        instance,
        repo_script_generator=make_repo_script_list, 
        eval_script_generator=make_eval_script_list, 
        pre_run_script_generator=make_pre_run_list,
        is_nightly_setup=False 
    )

def make_nightly_test_spec(instance: SWEbenchInstance) -> Union[TestSpec, None]: 
    return _create_test_spec_base(
        instance,
        repo_script_generator=make_nightly_repo_script_list, 
        eval_script_generator=make_eval_script_list, 
        pre_run_script_generator=make_pre_run_list,
        is_nightly_setup=True
    )

def make_test_spec_wo_features(instance: SWEbenchInstance) -> Union[TestSpec, None]: 
    return _create_test_spec_base(
        instance,
        repo_script_generator=make_repo_script_list, 
        eval_script_generator=make_eval_script_list_wo_features, 
        pre_run_script_generator=make_pre_run_list,
        is_nightly_setup=False
    )

def make_test_spec_nightly_wo_feature(instance: SWEbenchInstance) -> Union[TestSpec, None]: 
    return _create_test_spec_base(
        instance,
        repo_script_generator=make_nightly_repo_script_list, 
        eval_script_generator=make_eval_script_list_wo_features, 
        pre_run_script_generator=make_pre_run_list,
        is_nightly_setup=True
    )
