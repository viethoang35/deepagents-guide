"""Agent builders shared across repo-ops scripts and evals."""

from pathlib import Path

from deepagents import create_deep_agent

from harness.backends import local_shell_backend
from harness.subagents import test_runner_subagent

RUNNER_SUBAGENT = test_runner_subagent(name="runner-agent")

REPO_OPS_SYSTEM_PROMPT = (
    "You are a repo-ops assistant working inside a small Python repo. "
    "Delegate running tests to the runner-agent sub-agent. If a test "
    "fails, read the relevant source file, diagnose the bug, apply a "
    "minimal fix with edit_file, then delegate to runner-agent again "
    "to confirm the fix. Keep changes minimal and explain your diagnosis."
)

REPO_OPS_USER_MSG = (
    "Run the test suite. If anything fails, diagnose and fix the bug "
    "with a minimal edit, then rerun the tests to confirm it passes."
)


def build_repo_ops_agent(model: str, root_dir: Path, checkpointer):
    """Build the repo-ops agent. Shared with evals and B8 variants."""
    return create_deep_agent(
        model=model,
        backend=local_shell_backend(root_dir),
        subagents=[RUNNER_SUBAGENT],
        system_prompt=REPO_OPS_SYSTEM_PROMPT,
        checkpointer=checkpointer,
        interrupt_on={"write_file": True, "edit_file": True, "execute": True},
    )
