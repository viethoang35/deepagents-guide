"""Shared eval helpers for model regression tests."""

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from harness.builders import REPO_OPS_USER_MSG, build_repo_ops_agent
from harness.hitl import run_to_completion


def parse_eval_models(
    *,
    default_models: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Parse EVAL_MODELS env var (comma-separated), de-duplicated, order preserved."""
    if default_models is None:
        default_models = (
            os.getenv("DEEPAGENTS_MODEL", "openrouter:openai/gpt-4o-mini"),
            os.getenv("RESEARCHER_MODEL", "openrouter:deepseek/deepseek-chat-v3"),
        )
    return tuple(
        dict.fromkeys(
            m.strip()
            for m in os.getenv("EVAL_MODELS", ",".join(default_models)).split(",")
            if m.strip()
        )
    )


def has_openrouter_key() -> bool:
    """True when OPENROUTER_API_KEY looks like a real key (not a placeholder)."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return key.startswith("sk-or-") and len(key) > 20


def has_langsmith_key() -> bool:
    """True when LANGSMITH_API_KEY looks like a real key (not a placeholder)."""
    key = os.getenv("LANGSMITH_API_KEY", "").strip()
    return key.startswith("lsv2_") and len(key) > 20


def copy_sample_repo(sample_repo: Path, dest_parent: Path) -> Path:
    """Copy ``sample_repo`` into ``dest_parent/sample-repo`` for an isolated eval run."""
    dest = dest_parent / "sample-repo"
    shutil.copytree(
        sample_repo,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    return dest


def run_pytest(repo_dir: Path, *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    """Run pytest in ``repo_dir`` and return the completed process."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def pytest_pass_score(repo_dir: Path, *, timeout: int = 60) -> tuple[float, int]:
    """Return (pytest_pass score, pytest returncode) for ``repo_dir``."""
    result = run_pytest(repo_dir, timeout=timeout)
    return (1.0 if result.returncode == 0 else 0.0, result.returncode)


def run_repo_ops_agent_eval(
    model: str,
    repo_dir: Path,
    user_msg: str = REPO_OPS_USER_MSG,
    *,
    run_id: uuid.UUID | None = None,
    thread_id: str | None = None,
) -> None:
    """Run the repo-ops agent with auto-approve HITL in ``repo_dir``."""
    agent = build_repo_ops_agent(model, repo_dir, MemorySaver())
    config: dict = {
        "configurable": {"thread_id": thread_id or f"eval-{model}"},
    }
    if run_id is not None:
        config["run_id"] = run_id
    run_to_completion(agent, config, user_msg, interactive=False)
