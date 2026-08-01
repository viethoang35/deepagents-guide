"""
B9_pr_review_agent_live.py — PR-review agent against a REAL GitHub pull request.

This is B9 productionized one step: instead of a scratch git repo and a mock
`post_review_comment`, this script reads a real PR's diff via the GitHub API
and posts a REAL comment on a REAL pull request. Test-running still happens
locally against your checked-out working tree (LocalShellBackend), same
pattern as B9/B5 — this script does not clone or check out the PR branch
for you.

Requirements:
  - GITHUB_TOKEN in .env: a fine-grained personal access token scoped to the
    target repo, with "Pull requests: Read and write" AND "Issues: Read and
    write" permissions (posting a PR comment uses the issue-comments endpoint).
  - The PR you pass in must already exist on GitHub.
  - Run from a working tree that already has the PR's changes checked out
    (e.g. you're on the PR branch, or the files already exist on disk) if you
    want the ci-runner sub-agent to be able to run tests against them.

Run:
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B9_pr_review_agent_live.py \\
    --repo owner/repo --pr 1 --test-dir workspace/live-pr-demo

Run with manual approval before the comment is actually posted:
  ... --interactive
"""
import argparse
import os
import runpy
import uuid
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "_ensure_repo_root.py"))

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from deepagents import create_deep_agent
from harness.backends import local_shell_backend
from harness.github import make_live_pr_tools
from harness.hitl import run_to_completion
from harness.subagents import test_runner_subagent

load_dotenv()

MODEL = os.getenv("DEEPAGENTS_MODEL", "openrouter:openai/gpt-4o-mini")

CI_RUNNER_SUBAGENT = test_runner_subagent(
    name="ci-runner",
    description="Delegate to this agent to run the test suite and report raw output.",
    python_cmd="python3",
)

SYSTEM_PROMPT = (
    "You are a PR review assistant. Call get_pr_diff to fetch the real diff for "
    "this pull request, delegate to the ci-runner sub-agent to run the test "
    "suite against the checked-out files, and diagnose what's wrong. Then call "
    "post_pr_comment with a concise, specific comment — reference exact lines/"
    "function names from the diff. Do NOT edit any files yourself."
)


def build_live_pr_review_agent(model: str, test_dir: Path, repo: str, pr_number: int, checkpointer):
    get_pr_diff, post_pr_comment = make_live_pr_tools(repo, pr_number)
    return create_deep_agent(
        model=model,
        backend=local_shell_backend(test_dir),
        subagents=[CI_RUNNER_SUBAGENT],
        tools=[get_pr_diff, post_pr_comment],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        interrupt_on={"post_pr_comment": True, "write_file": True, "edit_file": True, "execute": True},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="owner/repo, e.g. viethoang35/deepagents-guide")
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    parser.add_argument("--test-dir", required=True, help="Local directory with the PR's files checked out")
    parser.add_argument("--interactive", action="store_true", help="Approve the comment manually via stdin")
    args = parser.parse_args()

    test_dir = Path(args.test_dir).resolve()
    agent = build_live_pr_review_agent(MODEL, test_dir, args.repo, args.pr, MemorySaver())

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    user_msg = f"Review pull request #{args.pr} in {args.repo} and post a comment on what's wrong."
    print(f">>> repo = {args.repo}  PR #{args.pr}")
    print(f">>> local test dir = {test_dir}")
    print(f">>> User: {user_msg}\n")

    final = run_to_completion(agent, config, user_msg, interactive=args.interactive)
    print(f"\n>>> Agent: {final}")


if __name__ == "__main__":
    main()
