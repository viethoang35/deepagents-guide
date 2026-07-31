"""Backend factories for confined local filesystem + shell access."""

from pathlib import Path

from deepagents.backends import LocalShellBackend


def local_shell_backend(root_dir: Path) -> LocalShellBackend:
    """Real filesystem + shell confined to root_dir (filesystem tools only; execute is not sandboxed)."""
    return LocalShellBackend(root_dir=root_dir, virtual_mode=True)
