"""Shared Deep Agents harness utilities used across tutorial scripts."""

from harness.backends import BackendMode, docker_available, local_shell_backend, repo_ops_backend
from harness.builders import (
    REPO_OPS_SYSTEM_PROMPT,
    REPO_OPS_USER_MSG,
    RUNNER_SUBAGENT,
    build_repo_ops_agent,
)
from harness.eval import (
    copy_sample_repo,
    has_langsmith_key,
    has_openrouter_key,
    parse_eval_models,
    pytest_pass_score,
    run_pytest,
    run_repo_ops_agent_eval,
)
from harness.github import fetch_pr_diff, make_live_pr_tools, post_pr_comment
from harness.hitl import resolve_decisions, resume_interrupts, run_to_completion
from harness.observability import LocalObservabilityHandler
from harness.subagents import test_runner_subagent

__all__ = [
    "BackendMode",
    "LocalObservabilityHandler",
    "REPO_OPS_SYSTEM_PROMPT",
    "REPO_OPS_USER_MSG",
    "RUNNER_SUBAGENT",
    "build_repo_ops_agent",
    "copy_sample_repo",
    "docker_available",
    "fetch_pr_diff",
    "has_langsmith_key",
    "has_openrouter_key",
    "local_shell_backend",
    "make_live_pr_tools",
    "parse_eval_models",
    "post_pr_comment",
    "pytest_pass_score",
    "repo_ops_backend",
    "resolve_decisions",
    "resume_interrupts",
    "run_pytest",
    "run_repo_ops_agent_eval",
    "run_to_completion",
    "test_runner_subagent",
]
