"""Reusable sub-agent dict specs for test/CI delegation."""


def test_runner_subagent(
    *,
    name: str = "runner-agent",
    description: str | None = None,
    python_cmd: str = "python3",
) -> dict:
    """Sub-agent that runs test/lint commands via execute and reports raw output.

    Defaults to ``python3`` (macOS/Homebrew often has no ``python`` on PATH).
    Shell cwd is the repo root — never pass virtual-FS absolute paths like
    ``/test_calc.py`` to pytest; use ``{python_cmd} -m pytest -q`` with no path
    (or a relative path like ``test_calc.py``).
    """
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
            "execute tool. You never edit files.\n"
            f"- Preferred command: `{python_cmd} -m pytest -q` (cwd is already the repo root).\n"
            f"- If `{python_cmd}` fails with 'command not found', try `python -m pytest -q`.\n"
            "- Do NOT pass absolute paths starting with `/` (e.g. `/test_calc.py`) — those "
            "are virtual filesystem paths and will fail in the shell. Use no path, or a "
            "relative path like `test_calc.py`.\n"
            "- Do NOT call bare `pytest` unless `python3 -m pytest` already failed.\n"
            "Report the raw command output back to the orchestrator."
        ),
    }
