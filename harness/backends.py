"""Backend factories for repo-ops agents (local shell vs Docker sandbox)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from deepagents.backends import LocalShellBackend

BackendMode = Literal["local", "docker"]
DOCKER_WORKDIR = "/workspace"
DEFAULT_DOCKER_IMAGE = "ghcr.io/astral-sh/uv:python3.13-bookworm-slim"


def local_shell_backend(root_dir: Path) -> LocalShellBackend:
    """Real filesystem + shell confined to root_dir (execute still runs on the host)."""
    return LocalShellBackend(root_dir=root_dir, virtual_mode=True)


def docker_available() -> bool:
    """Return True when the Docker daemon responds to a ping."""
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


def docker_sandbox_backend(
    root_dir: Path,
    *,
    image: str = DEFAULT_DOCKER_IMAGE,
):
    """Isolated Docker sandbox with root_dir mounted read-write at /workspace.

    Requires: ``uv sync --extra docker``, Docker daemon running, and the image
    pulled locally (``docker pull <image>``).
    """
    try:
        from langchain_docker_backend import DockerSandbox
    except ImportError as e:
        raise ImportError(
            "Docker sandbox requires the optional docker extra: uv sync --extra docker"
        ) from e

    host_path = str(root_dir.resolve())
    return DockerSandbox(
        image=image,
        volumes={host_path: {"bind": DOCKER_WORKDIR, "mode": "rw"}},
        working_dir=DOCKER_WORKDIR,
    )


def repo_ops_backend(root_dir: Path, mode: BackendMode = "local"):
    """Select a repo-ops backend. ``docker`` runs shell/filesystem inside a container."""
    if mode == "docker":
        return docker_sandbox_backend(root_dir)
    return local_shell_backend(root_dir)


def docker_image_available(image: str = DEFAULT_DOCKER_IMAGE) -> bool:
    """Return True when the Docker image exists locally."""
    try:
        import docker

        docker.from_env().images.get(image)
        return True
    except Exception:
        return False


def verify_docker_backend(root_dir: Path, *, image: str = DEFAULT_DOCKER_IMAGE) -> tuple[bool, str]:
    """Smoke-test the Docker sandbox: daemon reachable, image present, container can run ``pwd``.

    Returns ``(ok, message)`` — does not pull images or call a model API.
    """
    if not docker_available():
        return False, "Docker daemon is not reachable (start Docker Desktop or the daemon)."
    if not docker_image_available(image):
        return (
            False,
            f"Docker image '{image}' not found locally. Run: docker pull {image}",
        )
    try:
        sandbox = docker_sandbox_backend(root_dir, image=image)
        if hasattr(sandbox, "execute"):
            out = sandbox.execute("pwd")
            preview = str(out)[:120].replace("\n", " ")
            return True, f"Docker sandbox OK (execute pwd -> {preview})"
        return True, "Docker sandbox created (execute not tested)"
    except Exception as e:
        return False, f"Docker sandbox failed: {e}"
