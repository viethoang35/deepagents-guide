"""Agent builders shared across repo-ops scripts and evals."""

from pathlib import Path

from deepagents import create_deep_agent

from harness.backends import BackendMode, repo_ops_backend
from harness.subagents import test_runner_subagent

RUNNER_SUBAGENT = test_runner_subagent(name="runner-agent")

REPO_OPS_SYSTEM_PROMPT = (
    "You are a repo-ops assistant working inside a small Python repo. "
    "Delegate running tests to the runner-agent sub-agent (it should run "
    "`python3 -m pytest -q` with no absolute `/...` paths). If a test "
    "fails, read the relevant source file, diagnose the bug, apply a "
    "minimal fix with edit_file, then delegate to runner-agent again "
    "to confirm the fix. Keep changes minimal and explain your diagnosis."
)

REPO_OPS_USER_MSG = (
    "Run the test suite. If anything fails, diagnose and fix the bug "
    "with a minimal edit, then rerun the tests to confirm it passes."
)


REPO_OPS_OPEN_PR_USER_MSG = (
    "Run the test suite. If anything fails, diagnose and fix the bug with a minimal "
    "edit, then rerun the tests to confirm they pass. When tests pass, call "
    "open_draft_pull_request with a short title and body summarizing the fix."
)

REPO_OPS_OPEN_PR_SYSTEM_PROMPT = (
    "You are a repo-ops assistant working inside a small Python repo. "
    "Delegate running tests to the runner-agent sub-agent (it should run "
    "`python3 -m pytest -q` with no absolute `/...` paths). If a test "
    "fails, read the relevant source file, diagnose the bug, apply a "
    "minimal fix with edit_file, then delegate to runner-agent again "
    "to confirm the fix. After tests pass, call open_draft_pull_request "
    "(do not skip this) with a concise title and body — do not push or "
    "open the PR yourself via shell commands."
)


def build_repo_ops_agent(
    model: str,
    root_dir: Path,
    checkpointer,
    *,
    backend=None,
    backend_mode: BackendMode = "local",
):
    """Build the repo-ops agent. Shared with evals and B8 variants.

    Pass ``backend`` directly, or set ``backend_mode`` to ``"docker"`` for an
    isolated container (requires ``uv sync --extra docker`` and a running daemon).
    """
    if backend is None:
        backend = repo_ops_backend(root_dir, mode=backend_mode)
    return create_deep_agent(
        model=model,
        backend=backend,
        subagents=[RUNNER_SUBAGENT],
        system_prompt=REPO_OPS_SYSTEM_PROMPT,
        checkpointer=checkpointer,
        interrupt_on={"write_file": True, "edit_file": True, "execute": True},
    )


def build_repo_ops_open_pr_agent(
    model: str,
    root_dir: Path,
    checkpointer,
    open_draft_pull_request,
    *,
    backend=None,
    backend_mode: BackendMode = "local",
):
    """Repo-ops agent plus a HITL-gated ``open_draft_pull_request`` tool (Tier 3)."""
    if backend is None:
        backend = repo_ops_backend(root_dir, mode=backend_mode)
    return create_deep_agent(
        model=model,
        backend=backend,
        tools=[open_draft_pull_request],
        subagents=[RUNNER_SUBAGENT],
        system_prompt=REPO_OPS_OPEN_PR_SYSTEM_PROMPT,
        checkpointer=checkpointer,
        interrupt_on={
            "write_file": True,
            "edit_file": True,
            "execute": True,
            "open_draft_pull_request": True,
        },
    )
