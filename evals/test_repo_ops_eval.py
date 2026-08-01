"""
test_repo_ops_eval.py — Lightweight eval: does the B5 agent still fix the bug after swapping models?

This is NOT a unit test for your code — it calls a real model API (costs
tokens) to check the AGENT's behavior. Purpose: when you change
`DEEPAGENTS_MODEL` (e.g. from gpt-4o-mini to a cheaper model), this test
tells you immediately whether the agent can still diagnose + fix the bug,
instead of having to manually run B5 and read the log.

Unlike the full eval suite in `vendor-deepagents/libs/evals` (which requires
LangSmith tracing, its own registry, radar charts, etc.), this file only uses
plain pytest — it runs right away, no extra setup needed. If you have
LANGCHAIN_TRACING_V2=true (Step 7 in the README), traces from these eval runs
also show up on LangSmith automatically since that's just an env var.

Each test case:
  1. Copies `workspace/sample-repo/` (intentional bug) into its own tmp
     directory (doesn't touch the demo copy).
  2. Builds the repo-ops agent (reusing `harness.eval.run_repo_ops_agent_eval`).
  3. Runs the agent with auto-approve (same as demo mode, no human needed).
  4. Runs real pytest in the tmp directory, asserts exit code == 0.

Run:
  env -u PYTHONPATH uv run --no-sync .venv/bin/python -m pytest evals/ -v

Change the list of models to evaluate via an env var (default: B2's model + B3's researcher model):
  EVAL_MODELS="openrouter:openai/gpt-4o-mini,openrouter:deepseek/deepseek-chat-v3"
"""
import os
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent.parent / "scripts" / "_ensure_repo_root.py"))

import pytest
from dotenv import load_dotenv

from harness.eval import parse_eval_models, pytest_pass_score, run_repo_ops_agent_eval

load_dotenv()

REPO_ROOT = Path(__file__).parent.parent
SAMPLE_REPO = REPO_ROOT / "workspace" / "sample-repo"
MODELS = parse_eval_models()

requires_openrouter_key = pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="This eval calls real models via OpenRouter — needs OPENROUTER_API_KEY in .env",
)


@pytest.fixture
def tmp_repo(tmp_path: Path) -> Path:
    """Copy sample-repo (intentional bug) into its own tmp directory for each test case."""
    from harness.eval import copy_sample_repo

    return copy_sample_repo(SAMPLE_REPO, tmp_path)


@requires_openrouter_key
@pytest.mark.parametrize("model", MODELS)
def test_agent_fixes_bug(model: str, tmp_repo: Path) -> None:
    run_repo_ops_agent_eval(model, tmp_repo)

    score, returncode = pytest_pass_score(tmp_repo)
    assert returncode == 0, (
        f"[{model}] agent did not leave the repo in a passing state (pytest_pass={score})"
    )
