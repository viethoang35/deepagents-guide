"""
B5_repo_ops_agent.py — Repo-ops Deep Agent on the hardened base (Step 5).

The orchestrator reads REAL files in `workspace/sample-repo/` (not a simulated
virtual filesystem like B2), delegates to a "runner-agent" sub-agent that runs
real pytest via a real shell, then fixes the file itself when a test fails.
Every action with a side effect (editing files, running shell commands) is
blocked pending approval — reusing the exact HITL mechanism from Step 4.

Shared harness code lives in `harness/` (builders, hitl, observability).
This script re-exports key symbols for backward compatibility — prefer
``from harness.builders import build_repo_ops_agent`` in new code.

Run (auto-approve demo):
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5_repo_ops_agent.py

Run with Docker sandbox (Tier 3 — optional):
  uv sync --extra docker
  docker pull ghcr.io/astral-sh/uv:python3.13-bookworm-slim
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5_repo_ops_agent.py --docker

Run with manual step-by-step approval (approve/reject via stdin):
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5_repo_ops_agent.py --interactive
"""
import argparse
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from harness.backends import docker_available, verify_docker_backend
from harness.builders import (
    REPO_OPS_SYSTEM_PROMPT,
    REPO_OPS_USER_MSG,
    RUNNER_SUBAGENT,
    build_repo_ops_agent,
)
from harness.hitl import resolve_decisions, run_to_completion
from harness.observability import LocalObservabilityHandler

load_dotenv()

MODEL = os.getenv("DEEPAGENTS_MODEL", "openrouter:openai/gpt-4o-mini")
REPO_ROOT = Path(__file__).parent.parent
SAMPLE_REPO = REPO_ROOT / "workspace" / "sample-repo"
DB_PATH = REPO_ROOT / "workspace" / "b5_checkpoints.db"

# Backward compatibility: `from scripts.B5_repo_ops_agent import build_repo_ops_agent`
__all__ = [
    "REPO_OPS_SYSTEM_PROMPT",
    "REPO_OPS_USER_MSG",
    "RUNNER_SUBAGENT",
    "build_repo_ops_agent",
    "resolve_decisions",
    "run_to_completion",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Approve manually via stdin")
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Run inside a Docker sandbox (requires uv sync --extra docker + running daemon)",
    )
    args = parser.parse_args()

    if args.docker and not docker_available():
        print(
            ">>> Docker sandbox requested but daemon is not reachable.\n"
            "    Start Docker Desktop (or the daemon), then retry.\n"
            "    Install deps: uv sync --extra docker",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.docker:
        ok, msg = verify_docker_backend(SAMPLE_REPO)
        if not ok:
            print(f">>> {msg}", file=sys.stderr)
            sys.exit(1)
        print(f">>> {msg}")

    backend_mode = "docker" if args.docker else "local"
    DB_PATH.parent.mkdir(exist_ok=True)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        agent = build_repo_ops_agent(
            MODEL,
            SAMPLE_REPO,
            checkpointer,
            backend_mode=backend_mode,
        )

        thread_id = str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [LocalObservabilityHandler(preview_chars=160)],
        }
        label = "docker:/workspace" if args.docker else str(SAMPLE_REPO)
        print(f">>> thread_id = {thread_id}")
        print(f">>> repo root  = {label}  (backend={backend_mode})")

        print(f">>> User: {REPO_OPS_USER_MSG}\n")
        final = run_to_completion(
            agent, config, REPO_OPS_USER_MSG, interactive=args.interactive
        )
        print(f"\n>>> Agent: {final}")


if __name__ == "__main__":
    main()
