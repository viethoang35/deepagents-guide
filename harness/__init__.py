"""Shared Deep Agents harness utilities used across tutorial scripts."""

from harness.backends import (
    BackendMode,
    docker_available,
    docker_image_available,
    local_shell_backend,
    repo_ops_backend,
    verify_docker_backend,
)
from harness.builders import (
    REPO_OPS_OPEN_PR_SYSTEM_PROMPT,
    REPO_OPS_OPEN_PR_USER_MSG,
    REPO_OPS_SYSTEM_PROMPT,
    REPO_OPS_USER_MSG,
    RUNNER_SUBAGENT,
    build_repo_ops_agent,
    build_repo_ops_open_pr_agent,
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
from harness.github import (
    fetch_pr_diff,
    make_live_pr_tools,
    make_open_draft_pr_tool,
    post_pr_comment,
    publish_draft_pr,
)
from harness.hitl import resolve_decisions, resume_interrupts, run_to_completion
from harness.observability import LocalObservabilityHandler
from harness.subagents import test_runner_subagent

__all__ = [
    "BackendMode",
    "LocalObservabilityHandler",
    "REPO_OPS_OPEN_PR_SYSTEM_PROMPT",
    "REPO_OPS_OPEN_PR_USER_MSG",
    "REPO_OPS_SYSTEM_PROMPT",
    "REPO_OPS_USER_MSG",
    "RUNNER_SUBAGENT",
    "build_repo_ops_agent",
    "build_repo_ops_open_pr_agent",
    "copy_sample_repo",
    "docker_available",
    "docker_image_available",
    "fetch_pr_diff",
    "has_langsmith_key",
    "has_openrouter_key",
    "local_shell_backend",
    "make_live_pr_tools",
    "make_open_draft_pr_tool",
    "parse_eval_models",
    "post_pr_comment",
    "publish_draft_pr",
    "pytest_pass_score",
    "repo_ops_backend",
    "resolve_decisions",
    "resume_interrupts",
    "run_pytest",
    "run_repo_ops_agent_eval",
    "run_to_completion",
    "test_runner_subagent",
    "verify_docker_backend",
]
