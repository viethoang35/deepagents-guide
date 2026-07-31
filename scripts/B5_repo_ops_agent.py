"""
B5_repo_ops_agent.py — Repo-ops Deep Agent on the hardened base (Step 5).

The orchestrator reads REAL files in `workspace/sample-repo/` (not a simulated
virtual filesystem like B2), delegates to a "runner-agent" sub-agent that runs
real pytest via a real shell, then fixes the file itself when a test fails.
Every action with a side effect (editing files, running shell commands) is
blocked pending approval — reusing the exact 3 hardening layers from B4
(checkpointer, human-in-the-loop, observability).

The backend used here is `LocalShellBackend`: real filesystem + real shell,
with NO sandbox/isolation at all (read its docstring carefully — "unrestricted
local shell execution"). The only safety layer is:
  1. `virtual_mode=True` + `root_dir=workspace/sample-repo` -> the filesystem
     tools (ls/read_file/write_file/edit_file/glob/grep) can't escape this
     directory (but `execute` is NOT constrained by virtual_mode).
  2. `interrupt_on` requires manual approval for write_file/edit_file/execute.
  3. The `runner-agent` sub-agent is only instructed (via system_prompt) to
     run pytest/lint — this is a "soft" constraint (a prompt), not a real
     sandbox. For real isolation (Docker/VM), see
     `vendor-deepagents/libs/partners/` (modal, runloop, daytona) and extend
     `BaseSandbox`.

Shared harness code lives in `harness/` (builders, hitl, observability).
This script re-exports the symbols evals and other scripts import for backward
compatibility — prefer `from harness.builders import build_repo_ops_agent` in
new code.

Run (auto-approve demo):
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5_repo_ops_agent.py

Run with manual step-by-step approval (approve/reject via stdin):
  env -u PYTHONPATH uv run --no-sync .venv/bin/python scripts/B5_repo_ops_agent.py --interactive
"""
import argparse
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Approve manually via stdin")
    args = parser.parse_args()

    DB_PATH.parent.mkdir(exist_ok=True)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        agent = build_repo_ops_agent(MODEL, SAMPLE_REPO, checkpointer)

        thread_id = str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [LocalObservabilityHandler(preview_chars=160)],
        }
        print(f">>> thread_id = {thread_id}")
        print(f">>> repo root  = {SAMPLE_REPO}")

        print(f">>> User: {REPO_OPS_USER_MSG}\n")
        final = run_to_completion(
            agent, config, REPO_OPS_USER_MSG, interactive=args.interactive
        )
        print(f"\n>>> Agent: {final}")


if __name__ == "__main__":
    main()
