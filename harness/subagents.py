"""Reusable sub-agent dict specs for test/CI delegation."""


def test_runner_subagent(
    *,
    name: str = "runner-agent",
    description: str | None = None,
    python_cmd: str = "python",
) -> dict:
    """Sub-agent that runs test/lint commands via execute and reports raw output."""
    if description is None:
        description = (
            "Delegate to this agent to run tests or lint in the repo and "
            "report raw output. Give it one command to run at a time."
        )
    return {
        "name": name,
        "description": description,
        "system_prompt": (
            "You are a test runner. You ONLY run test/lint commands via the "
            f"execute tool (e.g. `{python_cmd} -m pytest -q`). You never edit files. "
            "Report the raw output back to the orchestrator."
        ),
    }
