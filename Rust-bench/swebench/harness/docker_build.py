import collections
import logging
import os
import re
import subprocess
import threading
import traceback
import docker
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from swebench.harness.constants import (
    BASE_IMAGE_BUILD_DIR,
    ENV_IMAGE_BUILD_DIR,
    EVALUATED_TASKS_FILE,
    INSTANCE_IMAGE_BUILD_DIR,
    MAP_REPO_VERSION_TO_SPECS,
)
from swebench.harness.test_spec import (
    get_test_specs_from_dataset,
    make_test_spec,
    TestSpec,
)
from swebench.harness.docker_utils import (
    configure_network_proxy,
    network_proxy_environment,
    cleanup_container,
    remove_image,
    find_dependent_images,
)

ansi_escape = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
_evaluated_tasks_lock = threading.Lock()

DEFAULT_EVAL_CPUS = "8"
DEFAULT_EVAL_MEMORY = "16g"
DEFAULT_EVAL_CARGO_BUILD_JOBS = "4"
DEFAULT_EVAL_PIDS_LIMIT = "2048"


def _resolve_eval_setting(key: str, default: str | None) -> str | None:
    """Return an optional evaluation container setting, treating empty or '0' as disabled."""
    raw = os.environ.get(key, default)
    if raw is None:
        return None
    value = str(raw).strip()
    return value if value and value != "0" else None


def _resolve_eval_sccache(cache_root: str | None) -> tuple[Path, Path] | None:
    """Return (binary_path, cache_dir) when sccache is configured/available for eval containers."""
    enabled = os.environ.get("RUSTBENCH_EVAL_SCCACHE", "").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return None
    explicit_bin = os.environ.get("RUSTBENCH_SCCACHE_BIN", "").strip()
    candidates: list[Path] = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))
    if cache_root:
        candidates.append(Path(cache_root) / "bin" / "sccache")
    bin_path = next((p for p in candidates if p.is_file()), None)
    if bin_path is None:
        return None
    explicit_dir = os.environ.get("RUSTBENCH_EVAL_SCCACHE_DIR", "").strip()
    if explicit_dir:
        sccache_dir = Path(explicit_dir)
    elif cache_root:
        sccache_dir = Path(cache_root) / "sccache"
    else:
        sccache_dir = Path.home() / "xpc" / "cache" / "cargo_target" / "sccache"
    return bin_path, sccache_dir


def _record_evaluated_task(instance_id: str) -> None:
    """Record an instance after its evaluation image is available."""
    prefix, separator, number = instance_id.rpartition("-")
    entry = f"{prefix}:pr-{number}" if separator and number.isdigit() else instance_id

    with _evaluated_tasks_lock:
        content = (
            EVALUATED_TASKS_FILE.read_text(encoding="utf-8")
            if EVALUATED_TASKS_FILE.exists()
            else ""
        )
        existing = {
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        if entry in existing:
            return

        EVALUATED_TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with EVALUATED_TASKS_FILE.open("a", encoding="utf-8") as tasks_file:
            if content and not content.endswith("\n"):
                tasks_file.write("\n")
            tasks_file.write(f"{entry}\n")


class BuildImageError(Exception):
    def __init__(self, image_name, message, logger):
        super().__init__(message)
        self.super_str = super().__str__()
        self.image_name = image_name
        self.log_path = logger.log_file
        self.logger = logger

    def __str__(self):
        return (
            f"Error building image {self.image_name}: {self.super_str}\n"
            f"Check ({self.log_path}) for more information."
        )


def setup_logger(instance_id: str, log_file: Path, mode="w"):
    """
    This logger is used for logging the build process of images and containers.
    It writes logs to the log file.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{instance_id}.{log_file.name}")
    handler = logging.FileHandler(log_file, mode=mode)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    setattr(logger, "log_file", log_file)
    return logger


def close_logger(logger):
    # To avoid too many open files
    for handler in logger.handlers:
        handler.close()
        logger.removeHandler(handler)


def build_image(
    image_name: str,
    setup_scripts: dict,
    dockerfile: str,
    platform: str,
    client: docker.DockerClient,
    build_dir: Path,
    nocache: bool = False,
):
    """
    Builds a docker image with the given name, setup scripts, dockerfile, and platform.

    Args:
        image_name (str): Name of the image to build
        setup_scripts (dict): Dictionary of setup script names to setup script contents
        dockerfile (str): Contents of the Dockerfile
        platform (str): Platform to build the image for
        client (docker.DockerClient): Docker client to use for building the image
        build_dir (Path): Directory for the build context (will also contain logs, scripts, and artifacts)
        nocache (bool): Whether to use the cache when building
    """
    # Create a logger for the build process
    logger = setup_logger(image_name, build_dir / "build_image.log")
    logger.info(
        f"Building image {image_name}\n"
        f"Using dockerfile:\n{dockerfile}\n"
        f"Adding ({len(setup_scripts)}) setup scripts to image build repo"
    )

    for setup_script_name, setup_script in setup_scripts.items():
        logger.info(f"[SETUP SCRIPT] {setup_script_name}:\n{setup_script}")
    try:
        # Write the setup scripts to the build directory
        for setup_script_name, setup_script in setup_scripts.items():
            setup_script_path = build_dir / setup_script_name
            with open(setup_script_path, "w") as f:
                f.write(setup_script)
            if setup_script_name not in dockerfile:
                logger.warning(
                    f"Setup script {setup_script_name} may not be used in Dockerfile"
                )

        # Write the dockerfile to the build directory
        dockerfile_path = build_dir / "Dockerfile"
        with open(dockerfile_path, "w") as f:
            f.write(dockerfile)

        # Build the image
        logger.info(
            f"Building docker image {image_name} in {build_dir} with platform {platform}"
        )
        command = ["docker", "build", "--network=host", "--force-rm", "--tag", image_name]
        if platform:
            command.extend(["--platform", platform])
        if nocache:
            command.append("--no-cache")
        configure_network_proxy()
        for name in network_proxy_environment():
            value = os.getenv(name)
            if value:
                command.extend(["--build-arg", f"{name}={value}"])
        command.append(str(build_dir))
        build_env = os.environ.copy()
        build_env.update(network_proxy_environment())
        build_env.setdefault("DOCKER_HOST", "unix:///var/run/docker.sock")
        build_env["DOCKER_BUILDKIT"] = "0"
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=build_env,
        )
        buildlog_tail = collections.deque(maxlen=200)
        for line in process.stdout:
            chunk_stream = ansi_escape.sub("", line)
            stripped_line = chunk_stream.strip()
            logger.info(stripped_line)
            buildlog_tail.append(stripped_line)
        returncode = process.wait()
        if returncode != 0:
            raise docker.errors.BuildError(
                f"docker build exited with status {returncode}", "\n".join(buildlog_tail)
            )
        logger.info("Image built successfully!")
    except docker.errors.BuildError as e:
        logger.error(f"docker.errors.BuildError during {image_name}: {e}")
        raise BuildImageError(image_name, str(e), logger) from e
    except Exception as e:
        logger.error(f"Error building image {image_name}: {e}")
        raise BuildImageError(image_name, str(e), logger) from e
    finally:
        close_logger(logger)  # functions that create loggers should close them


def build_base_images(
    client: docker.DockerClient, dataset: list, force_rebuild: bool = False
):
    """
    Builds the base images required for the dataset if they do not already exist.

    Args:
        client (docker.DockerClient): Docker client to use for building the images
        dataset (list): List of test specs or dataset to build images for
        force_rebuild (bool): Whether to force rebuild the images even if they already exist
    """
    # Get the base images to build from the dataset
    test_specs = get_test_specs_from_dataset(dataset)
    base_images = {
        x.base_image_key: (x.base_dockerfile, x.platform, x.repo) for x in test_specs
    }
    if force_rebuild:
        for key in base_images:
            remove_image(client, key, "quiet")

    # Build the base images
    for image_name, (dockerfile, platform, repo) in base_images.items():
        try:
            # Check if the base image already exists
            client.images.get(image_name)
            if force_rebuild:
                # Remove the base image if it exists and force rebuild is enabled
                remove_image(client, image_name, "quiet")
            else:
                print(f"Base image {image_name} already exists, skipping build.")
                continue
        except docker.errors.ImageNotFound:
            pass
        # Build the base image (if it does not exist or force rebuild is enabled)
        print(f"Building base image ({image_name})")
        if repo == "asterinas/asterinas":
            try:
                
                print(f"Downloading image {image_name}...")
                a = image_name.split(":")
                image = client.images.pull(a[0], tag=a[1])
                print(f"Image {image_name} downloaded successfully.")
                continue
            except docker.errors.APIError as e:
                print(f"Failed to download image {image_name}. Error: {e}")

        build_image(
            image_name=image_name,
            setup_scripts={},
            dockerfile=dockerfile,
            platform=platform,
            client=client,
            build_dir=BASE_IMAGE_BUILD_DIR / image_name.replace(":", "__"),
        )
    print("Base images built successfully.")
    return test_specs


def get_env_configs_to_build(
    client: docker.DockerClient, dataset: list, test_specs: list = None
):
    """
    Returns a dictionary of image names to build scripts and dockerfiles for environment images.
    Returns only the environment images that need to be built.

    Args:
        client (docker.DockerClient): Docker client to use for building the images
        dataset (list): List of test specs or dataset to build images for
    """
    image_scripts = dict()
    base_images = dict()
    # test_specs = get_test_specs_from_dataset(dataset)

    for test_spec in test_specs:
        # Check if the base image exists
        try:
            if test_spec.base_image_key not in base_images:
                base_images[test_spec.base_image_key] = client.images.get(
                    test_spec.base_image_key
                )
            base_image = base_images[test_spec.base_image_key]
        except docker.errors.ImageNotFound:
            raise Exception(
                f"Base image {test_spec.base_image_key} not found for {test_spec.env_image_key}\n."
                "Please build the base images first."
            )

        # Check if the environment image exists
        image_exists = False
        try:
            env_image = client.images.get(test_spec.env_image_key)
            image_exists = True

            if env_image.attrs["Created"] < base_image.attrs["Created"]:
                print(find_dependent_images(client, test_spec.env_image_key))
                # Remove the environment image if it was built after the base_image
                for dep in find_dependent_images(client, test_spec.env_image_key):
                    # Remove instance images that depend on this environment image
                    remove_image(client, dep, "quiet")
                    print(f"Removed dependent image {dep} for {test_spec.env_image_key}")
                remove_image(client, test_spec.env_image_key, "quiet")
                image_exists = False
        except docker.errors.ImageNotFound:
            pass
        if not image_exists:
            # Add the environment image to the list of images to build
            image_scripts[test_spec.env_image_key] = {
                "setup_script": test_spec.setup_env_script,
                "dockerfile": test_spec.env_dockerfile,
                "platform": test_spec.platform,
            }
    return image_scripts


def build_env_images(
    client: docker.DockerClient,
    dataset: list,
    force_rebuild: bool = False,
    max_workers: int = 4,
):
    """
    Builds the environment images required for the dataset if they do not already exist.

    Args:
        client (docker.DockerClient): Docker client to use for building the images
        dataset (list): List of test specs or dataset to build images for
        force_rebuild (bool): Whether to force rebuild the images even if they already exist
        max_workers (int): Maximum number of workers to use for building images
    """
    # Get the environment images to build from the dataset
    if force_rebuild:
        env_image_keys = {x.env_image_key for x in get_test_specs_from_dataset(dataset)}
        for key in env_image_keys:
            remove_image(client, key, "quiet")
    test_specs = build_base_images(client, dataset, force_rebuild)
    configs_to_build = get_env_configs_to_build(client, dataset, test_specs)
    if len(configs_to_build) == 0:
        print("No environment images need to be built.")
        return [], []
    print(f"Total environment images to build: {len(configs_to_build)}")

    # Build the environment images
    successful, failed = list(), list()
    with tqdm(
        total=len(configs_to_build), smoothing=0, desc="Building environment images"
    ) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Create a future for each image to build
            futures = {
                executor.submit(
                    build_image,
                    image_name,
                    {"setup_env.sh": config["setup_script"]},
                    config["dockerfile"],
                    config["platform"],
                    client,
                    ENV_IMAGE_BUILD_DIR / image_name.replace(":", "__"),
                ): image_name
                for image_name, config in configs_to_build.items()
            }

            # Wait for each future to complete
            for future in as_completed(futures):
                pbar.update(1)
                try:
                    # Update progress bar, check if image built successfully
                    future.result()
                    successful.append(futures[future])
                except BuildImageError as e:
                    print(f"BuildImageError {e.image_name}")
                    traceback.print_exc()
                    failed.append(futures[future])
                    continue
                except Exception as e:
                    print(f"Error building image")
                    traceback.print_exc()
                    failed.append(futures[future])
                    continue

    # Show how many images failed to build
    if len(failed) == 0:
        print("All environment images built successfully.")
    else:
        print(f"{len(failed)} environment images failed to build.")

    # Return the list of (un)successfuly built images
    return successful, failed


def build_instance_images(
    client: docker.DockerClient,
    dataset: list,
    force_rebuild: bool = False,
    max_workers: int = 4,
):
    """
    Builds the instance images required for the dataset if they do not already exist.

    Args:
        dataset (list): List of test specs or dataset to build images for
        client (docker.DockerClient): Docker client to use for building the images
        force_rebuild (bool): Whether to force rebuild the images even if they already exist
        max_workers (int): Maximum number of workers to use for building images
    """
    # Build environment images (and base images as needed) first
    test_specs = list(map(make_test_spec, dataset))
    if force_rebuild:
        for spec in test_specs:
            remove_image(client, spec.instance_image_key, "quiet")
    _, env_failed = build_env_images(client, test_specs, force_rebuild, max_workers)

    if len(env_failed) > 0:
        # Don't build images for instances that depend on failed-to-build env images
        dont_run_specs = [
            spec for spec in test_specs if spec.env_image_key in env_failed
        ]
        test_specs = [
            spec for spec in test_specs if spec.env_image_key not in env_failed
        ]
        print(
            f"Skipping {len(dont_run_specs)} instances - due to failed env image builds"
        )
    print(f"Building instance images for {len(test_specs)} instances")
    successful, failed = list(), list()

    # Build the instance images
    with tqdm(
        total=len(test_specs), smoothing=0, desc="Building instance images"
    ) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Create a future for each image to build
            futures = {
                executor.submit(
                    build_instance_image,
                    test_spec,
                    client,
                    None,  # logger is created in build_instance_image, don't make loggers before you need them
                    False,
                ): test_spec
                for test_spec in test_specs
            }

            # Wait for each future to complete
            for future in as_completed(futures):
                pbar.update(1)
                try:
                    # Update progress bar, check if image built successfully
                    future.result()
                    successful.append(futures[future])
                except BuildImageError as e:
                    print(f"BuildImageError {e.image_name}")
                    traceback.print_exc()
                    failed.append(futures[future])
                    continue
                except Exception as e:
                    print(f"Error building image")
                    traceback.print_exc()
                    failed.append(futures[future])
                    continue

    # Show how many images failed to build
    if len(failed) == 0:
        print("All instance images built successfully.")
    else:
        print(f"{len(failed)} instance images failed to build.")

    # Return the list of (un)successfuly built images
    return successful, failed


def build_instance_image(
    test_spec: TestSpec,
    client: docker.DockerClient,
    logger: logging.Logger,
    nocache: bool,
    build_dir: str = None
):
    """
    Builds the instance image for the given test spec if it does not already exist.

    Args:
        test_spec (TestSpec): Test spec to build the instance image for
        client (docker.DockerClient): Docker client to use for building the image
        logger (logging.Logger): Logger to use for logging the build process
        nocache (bool): Whether to use the cache when building
    """
    # Set up logging for the build process
    if build_dir is None:
        build_dir = INSTANCE_IMAGE_BUILD_DIR / test_spec.instance_image_key.replace(
            ":", "__"
        )
    new_logger = False
    if logger is None:
        new_logger = True
        logger = setup_logger(test_spec.instance_id, build_dir / "prepare_image.log")

    # Get the image names and dockerfile for the instance image
    image_name = test_spec.instance_image_key
    env_image_name = test_spec.env_image_key
    dockerfile = test_spec.instance_dockerfile

    # Check that the env image the instance image is based on exists
    try:
        env_image = client.images.get(env_image_name)
    except docker.errors.ImageNotFound as e:
        raise BuildImageError(
            test_spec.instance_id,
            f"Environment image {env_image_name} not found for {test_spec.instance_id}",
            logger,
        ) from e
    logger.info(
        f"Environment image {env_image_name} found for {test_spec.instance_id}\n"
        f"Building instance image {image_name} for {test_spec.instance_id}"
    )

    # Check if the instance image already exists
    image_exists = False
    try:
        instance_image = client.images.get(image_name)
        if instance_image.attrs["Created"] < env_image.attrs["Created"]:
            # the environment image is newer than the instance image, meaning the instance image may be outdated
            remove_image(client, image_name, "quiet")
            image_exists = False
        else:
            image_exists = True
    except docker.errors.ImageNotFound:
        pass

    # Build the instance image
    if not image_exists:
        build_image(
            image_name=image_name,
            setup_scripts={
                "setup_repo.sh": test_spec.install_repo_script,
            },
            dockerfile=dockerfile,
            platform=test_spec.platform,
            client=client,
            build_dir=build_dir,
            nocache=nocache,
        )
    else:
        logger.info(f"Image {image_name} already exists, skipping build.")

    _record_evaluated_task(test_spec.instance_id)

    if new_logger:
        close_logger(logger)


def build_container(
    test_spec: TestSpec,
    client: docker.DockerClient,
    run_id: str,
    logger: logging.Logger,
    nocache: bool,
    force_rebuild: bool = False,
    build_dir: str = None,
    build_image_only: bool = False,
):
    """
    Builds the instance image for the given test spec and creates a container from the image.

    Args:
        test_spec (TestSpec): Test spec to build the instance image and container for
        client (docker.DockerClient): Docker client for building image + creating the container
        run_id (str): Run ID identifying process, used for the container name
        logger (logging.Logger): Logger to use for logging the build process
        nocache (bool): Whether to use the cache when building
        force_rebuild (bool): Whether to force rebuild the image even if it already exists
    """
    # Build corresponding instance image
    if force_rebuild:
        remove_image(client, test_spec.instance_image_key, "quiet")
    build_instance_image(test_spec, client, logger, nocache, build_dir)
    if build_image_only:
        # If only building the image, return after building
        return
    container = None
    try:
        # Get configurations for how container should be created
        config = MAP_REPO_VERSION_TO_SPECS.get(test_spec.repo, {}).get(
            test_spec.version, {}
        )
        # config = MAP_REPO_VERSION_TO_SPECS[test_spec.repo][test_spec.version]
        # config = MAP_REPO_VERSION_TO_SPECS[test_spec.repo]
        user = "root" if not config.get("execute_test_as_nonroot", False) else "nonroot"
        nano_cpus = config.get("nano_cpus")
        if nano_cpus is None:
            cpus_setting = _resolve_eval_setting("RUSTBENCH_EVAL_CPUS", DEFAULT_EVAL_CPUS)
            if cpus_setting:
                nano_cpus = int(float(cpus_setting) * 1_000_000_000)
        mem_limit = _resolve_eval_setting("RUSTBENCH_EVAL_MEMORY", DEFAULT_EVAL_MEMORY)
        memswap_limit = (
            _resolve_eval_setting("RUSTBENCH_EVAL_MEMORY_SWAP", mem_limit)
            if mem_limit
            else None
        )
        pids_setting = _resolve_eval_setting("RUSTBENCH_EVAL_PIDS_LIMIT", DEFAULT_EVAL_PIDS_LIMIT)
        pids_limit = int(pids_setting) if pids_setting else None
        cargo_jobs = _resolve_eval_setting("RUSTBENCH_EVAL_CARGO_BUILD_JOBS", DEFAULT_EVAL_CARGO_BUILD_JOBS)
        test_threads = _resolve_eval_setting("RUSTBENCH_EVAL_TEST_THREADS", None)
        tmpfs_size = _resolve_eval_setting("RUSTBENCH_EVAL_TMPFS_SIZE", None)

        host_btf_dir = Path("/sys/kernel/btf")
        volumes = {}
        if (host_btf_dir / "vmlinux").is_file():
            volumes[str(host_btf_dir)] = {
                "bind": "/sys/kernel/btf",
                "mode": "ro",
            }
            logger.info("Mounting host kernel BTF directory read-only")
        else:
            logger.info("Host kernel BTF file is unavailable; container will not have /sys/kernel/btf/vmlinux")
        cache_root = os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT")
        network_mode = os.environ.get("RUSTBENCH_EVAL_NETWORK_MODE", "").strip() or (
            "none" if cache_root else "host"
        )
        container_environment = {} if network_mode == "none" else network_proxy_environment()
        if cargo_jobs:
            container_environment["CARGO_BUILD_JOBS"] = cargo_jobs
        if test_threads:
            container_environment["RUST_TEST_THREADS"] = test_threads
        if cache_root:
            registry_cache_mode = "ro" if network_mode == "none" else "rw"
            for source, target, mode in (
                ("registry/cache", "/root/.cargo/registry/cache", registry_cache_mode),
                ("registry/src", "/root/.cargo/registry/src", "rw"),
                ("git", "/root/.cargo/git", "rw"),
                ("lockfiles", "/cargo-cache/lockfiles", "ro"),
            ):
                volumes[f"{cache_root}/{source}"] = {"bind": target, "mode": mode}
            cache_dir = Path(cache_root)
            for lock_name in (".package-cache", ".package-cache-mutate"):
                host_lock = cache_dir / lock_name
                try:
                    if cache_dir.is_dir():
                        host_lock.touch(exist_ok=True)
                except OSError:
                    pass
                if host_lock.is_file() or not cache_dir.exists():
                    volumes[f"{cache_root}/{lock_name}"] = {
                        "bind": f"/root/.cargo/{lock_name}",
                        "mode": "rw",
                    }
            if network_mode == "none":
                container_environment["CARGO_NET_OFFLINE"] = "true"
        sccache_cfg = _resolve_eval_sccache(cache_root)
        if sccache_cfg is not None:
            sccache_bin, sccache_dir = sccache_cfg
            try:
                sccache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            volumes[str(sccache_bin)] = {"bind": "/usr/local/bin/sccache", "mode": "ro"}
            volumes[str(sccache_dir)] = {"bind": "/sccache", "mode": "rw"}
            container_environment["RUSTC_WRAPPER"] = "/usr/local/bin/sccache"
            container_environment["SCCACHE_DIR"] = "/sccache"
            container_environment["SCCACHE_SERVER_UDS"] = "/tmp/sccache.sock"
            container_environment["CARGO_INCREMENTAL"] = "0"
        # Create the container
        logger.info(f"Creating container for {test_spec.instance_id}...")
        create_kwargs = {
            "image": test_spec.instance_image_key,
            "name": test_spec.get_instance_container_name(run_id),
            "user": user,
            "detach": True,
            "init": True,
            "command": "tail -f /dev/null",
            "platform": test_spec.platform,
            "volumes": volumes,
            "network_mode": network_mode,
            "environment": container_environment,
        }
        if nano_cpus is not None:
            create_kwargs["nano_cpus"] = nano_cpus
        if mem_limit is not None:
            create_kwargs["mem_limit"] = mem_limit
        if memswap_limit is not None:
            create_kwargs["memswap_limit"] = memswap_limit
        if pids_limit is not None:
            create_kwargs["pids_limit"] = pids_limit
        if tmpfs_size:
            create_kwargs["tmpfs"] = {"/workspace": f"size={tmpfs_size},exec"}
        container = client.containers.create(**create_kwargs)
        logger.info(f"Container for {test_spec.instance_id} created: {container.id}")
        return container
    except Exception as e:
        # If an error occurs, clean up the container and raise an exception
        logger.error(f"Error creating container for {test_spec.instance_id}: {e}")
        logger.info(traceback.format_exc())
        cleanup_container(client, container, logger)
        raise BuildImageError(test_spec.instance_id, str(e), logger) from e

