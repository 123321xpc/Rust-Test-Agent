from __future__ import annotations

import docker
import os
import signal
import tarfile
import threading
import time
import traceback
from pathlib import Path
import re
from docker.models.containers import Container

HEREDOC_DELIMITER = "EOF_1399519320"  # different from dataset HEREDOC_DELIMITERs!
NETWORK_PROXY = os.environ.get("NETWORK_PROXY", "http://127.0.0.1:11321")


def network_proxy_environment():
    """Return proxy variables for host and container processes."""
    values = {
        "HTTP_PROXY": NETWORK_PROXY,
        "HTTPS_PROXY": NETWORK_PROXY,
        "ALL_PROXY": NETWORK_PROXY,
        "FTP_PROXY": NETWORK_PROXY,
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    return {key: value for name, value in values.items() for key in (name, name.lower())}


def configure_network_proxy():
    """Route harness downloads and clones through the local reverse-tunnel proxy."""
    os.environ.update(network_proxy_environment())


def get_docker_client(*, timeout=None, version=None):
    """Connect to the Jifang rootful overlay2 Docker daemon by default."""
    configure_network_proxy()
    os.environ.setdefault("DOCKER_HOST", "unix:///var/run/docker.sock")
    return docker.from_env(timeout=timeout, version=version)


def copy_to_container(container: Container, src: Path, dst: Path):
    """
    Copy a file from local to a docker container

    Args:
        container (Container): Docker container to copy to
        src (Path): Source file path
        dst (Path): Destination file path in the container
    """
    # Check if destination path is valid
    if os.path.dirname(dst) == "":
        raise ValueError(
            f"Destination path parent directory cannot be empty!, dst: {dst}"
        )

    # temporary tar file
    tar_path = src.with_suffix(".tar")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(src, arcname=src.name)

    # get bytes for put_archive cmd
    with open(tar_path, "rb") as tar_file:
        data = tar_file.read()

    # Make directory if necessary
    container.exec_run(f"mkdir -p {dst.parent}")

    # Send tar file to container and extract
    container.put_archive(os.path.dirname(dst), data)
    container.exec_run(f"tar -xf {dst}.tar -C {dst.parent}")

    # clean up in locally and in container
    tar_path.unlink()
    container.exec_run(f"rm {dst}.tar")


def write_to_container(container: Container, data: str, dst: Path):
    """
    Write a string to a file in a docker container
    """
    # echo with heredoc to file
    command = f"cat <<'{HEREDOC_DELIMITER}' > {dst}\n{data}\n{HEREDOC_DELIMITER}"
    container.exec_run(command)


def remove_image(client, image_id, logger=None):
    """
    Remove a Docker image by ID.

    Args:
        client (docker.DockerClient): Docker client.
        image_id (str): Image ID.
        rm_image (bool): Whether to remove the image.
        logger (logging.Logger): Logger to use for output. If None, print to stdout.
    """
    if not logger:
        # if logger is None, print to stdout
        log_info = print
        log_error = print
        raise_error = True
    elif logger == "quiet":
        # if logger is "quiet", don't print anything
        log_info = lambda x: None
        log_error = lambda x: None
        raise_error = True
    else:
        # if logger is a logger object, use it
        log_error = logger.info
        log_info = logger.info
        raise_error = False
    try:
        log_info(f"Attempting to remove image {image_id}...")
        client.images.remove(image_id, force=True)
        log_info(f"Image {image_id} removed.")
    except docker.errors.ImageNotFound:
        log_info(f"Image {image_id} not found, removing has no effect.")
    except Exception as e:
        if raise_error:
            raise e
        log_error(
            f"Failed to remove image {image_id}: {e}\n" f"{traceback.format_exc()}"
        )


def cleanup_container(client, container, logger):
    """
    Stop and remove a Docker container.
    Performs this forcefully if the container cannot be stopped with the python API.

    Args:
        client (docker.DockerClient): Docker client.
        container (docker.models.containers.Container): Container to remove.
        logger (logging.Logger): Logger to use for output. If None, print to stdout
    """
    if not container:
        return

    container_id = container.id

    if not logger:
        # if logger is None, print to stdout
        log_error = print
        log_info = print
        raise_error = True
    elif logger == "quiet":
        # if logger is "quiet", don't print anything
        log_info = lambda x: None
        log_error = lambda x: None
        raise_error = True
    else:
        # if logger is a logger object, use it
        log_error = logger.info
        log_info = logger.info
        raise_error = False

    # Attempt to stop the container
    try:
        if container:
            log_info(f"Attempting to stop container {container.name}...")
            container.stop(timeout=2)
    except Exception as e:
        log_error(
            f"Failed to stop container {container.name}: {e}. Trying to forcefully kill..."
        )
        try:
            # Get the PID of the container
            container_info = client.api.inspect_container(container_id)
            pid = container_info["State"].get("Pid", 0)

            # If container PID found, forcefully kill the container
            if pid > 0:
                log_info(
                    f"Forcefully killing container {container.name} with PID {pid}..."
                )
                os.kill(pid, signal.SIGKILL)
            else:
                log_error(f"PID for container {container.name}: {pid} - not killing.")
        except Exception as e2:
            if raise_error:
                raise e2
            log_error(
                f"Failed to forcefully kill container {container.name}: {e2}\n"
                f"{traceback.format_exc()}"
            )

    # Attempt to remove the container
    try:
        log_info(f"Attempting to remove container {container.name}...")
        container.remove(force=True)
        log_info(f"Container {container.name} removed.")
    except Exception as e:
        if raise_error:
            raise e
        log_error(
            f"Failed to remove container {container.name}: {e}\n"
            f"{traceback.format_exc()}"
        )


ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*m')
DEFAULT_MAX_LOG_BYTES = 50 * 1024 * 1024


def remove_ansi_escape_sequences(text):
    return ANSI_ESCAPE.sub('', text)


def _resolve_max_log_bytes(max_bytes: int | None) -> int | None:
    if max_bytes is not None:
        return max_bytes if max_bytes > 0 else None
    raw = os.environ.get("RUSTBENCH_MAX_LOG_BYTES")
    if raw is None:
        return DEFAULT_MAX_LOG_BYTES
    text = raw.strip()
    if not text or text == "0":
        return None
    value = int(text)
    return value if value > 0 else None


def exec_run_with_timeout(
    container,
    cmd,
    timeout: int | None = 60,
    max_bytes: int | None = None,
):
    """
    Run a command in a container with a timeout and bounded output buffering.

    Args:
        container (docker.Container): Container to run the command in.
        cmd (str): Command to run.
        timeout (int): Timeout in seconds.
        max_bytes (int | None): Optional cap on buffered output bytes (<=0 disables).
    """
    log_limit = _resolve_max_log_bytes(max_bytes)
    exec_buf = bytearray()
    exec_id = None
    exec_stream = None
    exception = None
    timed_out = False
    truncated = False

    def run_command():
        nonlocal exec_id, exec_stream, exception, truncated
        try:
            exec_id = container.client.api.exec_create(container.id, cmd)["Id"]
            exec_stream = container.client.api.exec_start(exec_id, stream=True)
            for chunk in exec_stream:
                if not chunk:
                    continue
                if log_limit is None or len(exec_buf) < log_limit:
                    if log_limit is not None and len(exec_buf) + len(chunk) > log_limit:
                        exec_buf.extend(chunk[: log_limit - len(exec_buf)])
                        truncated = True
                    else:
                        exec_buf.extend(chunk)
                else:
                    truncated = True
        except Exception as e:
            exception = e

    thread = threading.Thread(target=run_command, daemon=True)
    start_time = time.time()
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        timed_out = True
        try:
            container.exec_run(
                [
                    "sh",
                    "-c",
                    'for p in /proc/[0-9]*; do pid=${p##*/}; [ "$pid" -gt 1 ] && [ "$pid" -ne $$ ] && kill -KILL "$pid" 2>/dev/null; done; true',
                ],
                detach=True,
            )
        except Exception:
            pass
        if exec_stream is not None and hasattr(exec_stream, "close"):
            try:
                exec_stream.close()
            except Exception:
                pass
        thread.join(timeout=2)
    elif exception:
        raise exception

    exit_code = None
    if not timed_out and exec_id is not None:
        exit_code = container.client.api.exec_inspect(exec_id).get("ExitCode")
    end_time = time.time()
    clean_exec_result = remove_ansi_escape_sequences(
        bytes(exec_buf).decode("utf-8", errors="replace")
    )
    if truncated and log_limit is not None:
        clean_exec_result += f"\n\n[Output truncated at {log_limit} bytes]\n"
    return clean_exec_result, timed_out, end_time - start_time, exit_code


def find_dependent_images(client: docker.DockerClient, image_name: str):
    """
    Find all images that are built upon `image_name` image

    Args:
        client (docker.DockerClient): Docker client.
        image_name (str): Name of the base image.
    """
    dependent_images = []

    # Get all local images
    all_images = client.images.list()

    # Get the ID of the base image
    try:
        base_image = client.images.get(image_name)
        base_image_id = base_image.id
    except docker.errors.ImageNotFound:
        print(f"Base image {image_name} not found.")
        return []

    for image in all_images:
        # Skip the base image itself
        if image.id == base_image_id:
            continue

        # Check if the base image is in this image's history
        history = image.history()
        for layer in history:
            if layer['Id'] == base_image_id:
                # If found, add this image to the dependent images list
                tags = image.tags
                dependent_images.append(tags[0] if tags else image.id)
                break

    return dependent_images


def list_images(client: docker.DockerClient):
    """
    List all images from the Docker client.
    """
    # don't use this in multi-threaded context
    return {tag for i in client.images.list(all=True) for tag in i.tags}


def clean_images(
        client: docker.DockerClient,
        prior_images: set,
        cache_level: str,
        clean: bool
    ):
    """
    Clean Docker images based on cache level and clean flag.

    Args:
        client (docker.DockerClient): Docker client.
        prior_images (set): Set of images that existed before the current run.
        cache (str): Cache level to use.
        clean (bool): Whether to clean; remove images that are higher in the cache hierarchy than the current
            cache level. E.g. if cache_level is set to env, remove all previously built instances images. if
            clean is false, previously built instances images will not be removed, but instance images built
            in the current run will be removed.
    """
    images = list_images(client)
    removed = 0
    print(f"Cleaning cached images...")
    for image_name in images:
        if should_remove(image_name, cache_level, clean, prior_images):
            try:
                remove_image(client, image_name, "quiet")
                removed += 1
            except Exception as e:
                print(f"Error removing image {image_name}: {e}")
                continue
    print(f"Removed {removed} images.")


def should_remove(
        image_name: str,
        cache_level: str,
        clean: bool,
        prior_images: set
    ):
    """
    Determine if an image should be removed based on cache level and clean flag.
    """
    existed_before = image_name in prior_images
    if image_name.startswith("sweb.base"):
        if cache_level in {"none"} and (clean or not existed_before):
            return True
    elif image_name.startswith("sweb.env"):
        if cache_level in {"none", "base"} and (clean or not existed_before):
            return True
    elif image_name.startswith("sweb.eval"):
        if cache_level in {"none", "base", "env"} and (clean or not existed_before):
            return True
    return False
