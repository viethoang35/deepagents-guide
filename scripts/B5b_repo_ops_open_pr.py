"""
B5b_repo_ops_open_pr.py — Tier 3: fix the bug, then open a draft PR on GitHub.

Extends B5 with a HITL-gated ``open_draft_pull_request`` tool. Flow:
  1. Shallow-clone ``--repo`` from ``main``, create ``agent/fix-*`` branch, seed buggy calc.py.
  2. Agent runs pytest in ``workspace/sample-repo/``, fixes the bug (same as B5).
  3. Agent calls ``open_draft_pull_request(title, body)`` — blocked until you approve.
  4. On approval: commit, push branch, open a **draft** PR (shared git history with main).

Requirements:
  - OPENROUTER_API_KEY (model calls)
  - GITHUB_TOKEN in .env — fine-grained PAT with **Contents: Read and write** and
    **Pull requests: Read and write** on the target repo
  - ``--repo owner/repo`` must be a repo you can push to (e.g. your fork)

Run (auto-approve demo — will push a real branch + draft PR when approved):
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5b_repo_ops_open_pr.py \\
    --repo YOUR_USER/deepagents-guide

Run with manual approval on every sensitive step (recommended):
  ... --interactive

Optional Docker sandbox (same as B5 --docker):
  uv sync --extra docker && docker pull ghcr.io/astral-sh/uv:python3.13-bookworm-slim
  ... --docker
"""
import argparse
import os
import runpy
import sys
import uuid
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "_ensure_repo_root.py"))

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from harness.backends import docker_available, verify_docker_backend
from harness.builders import REPO_OPS_OPEN_PR_USER_MSG, build_repo_ops_open_pr_agent
from harness.github import ensure_pr_demo_clone, make_open_draft_pr_tool, verify_github_write_access
from harness.hitl import run_to_completion
from harness.observability import LocalObservabilityHandler

load_dotenv()

MODEL = os.getenv("DEEPAGENTS_MODEL", "openrouter:openai/gpt-4o-mini")
REPO_ROOT = Path(__file__).parent.parent
SAMPLE_REPO = REPO_ROOT / "workspace" / "sample-repo"
PR_DEMO_CLONE = REPO_ROOT / "workspace" / "repo-ops-pr-demo"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default=None,
        help="GitHub repo to push to (owner/name), e.g. viethoang35/deepagents-guide",
    )
    parser.add_argument("--base", default="main", help="Base branch for the draft PR")
    parser.add_argument("--interactive", action="store_true", help="Approve each HITL step via stdin")
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Run repo-ops inside a Docker sandbox (requires uv sync --extra docker)",
    )
    parser.add_argument(
        "--verify-docker-only",
        action="store_true",
        help="Smoke-test Docker sandbox setup and exit (no model or GitHub calls)",
    )
    args = parser.parse_args()

    if args.verify_docker_only:
        agent_root = SAMPLE_REPO
        ok, msg = verify_docker_backend(agent_root)
        print(f">>> verify-docker: {msg}")
        sys.exit(0 if ok else 1)

    if not args.repo:
        print(">>> --repo owner/name is required (unless --verify-docker-only).", file=sys.stderr)
        sys.exit(1)

    if not os.getenv("GITHUB_TOKEN"):
        print(">>> GITHUB_TOKEN is required in .env for B5b.", file=sys.stderr)
        sys.exit(1)

    ok, msg = verify_github_write_access(args.repo)
    if not ok:
        print(f">>> {msg}", file=sys.stderr)
        sys.exit(1)
    print(f">>> {msg}")

    print(f">>> Cloning {args.repo} (branch {args.base}) …")
    agent_root, branch = ensure_pr_demo_clone(
        args.repo,
        PR_DEMO_CLONE,
        SAMPLE_REPO,
        base=args.base,
    )
    print(f">>> agent branch = {branch}")

    if args.docker:
        if not docker_available():
            print(">>> Docker daemon not reachable.", file=sys.stderr)
            sys.exit(1)
        ok, msg = verify_docker_backend(agent_root)
        if not ok:
            print(f">>> {msg}", file=sys.stderr)
            sys.exit(1)
        print(f">>> {msg}")

    open_pr_tool = make_open_draft_pr_tool(
        args.repo,
        PR_DEMO_CLONE,
        branch=branch,
        base=args.base,
    )
    backend_mode = "docker" if args.docker else "local"
    agent = build_repo_ops_open_pr_agent(
        MODEL,
        agent_root,
        MemorySaver(),
        open_pr_tool,
        backend_mode=backend_mode,
    )

    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [LocalObservabilityHandler(preview_chars=160)],
    }
    label = "docker:/workspace" if args.docker else str(agent_root)
    print(f">>> thread_id = {thread_id}")
    print(f">>> agent root = {label}  (backend={backend_mode})")
    print(f">>> GitHub target = {args.repo} (base={args.base})")
    print(f">>> User: {REPO_OPS_OPEN_PR_USER_MSG}\n")

    final = run_to_completion(
        agent, config, REPO_OPS_OPEN_PR_USER_MSG, interactive=args.interactive
    )
    print(f"\n>>> Agent: {final}")


if __name__ == "__main__":
    main()
