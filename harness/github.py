"""GitHub helpers for repo-ops / PR workflows."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Callable

import requests

GITHUB_API = "https://api.github.com"

# Intentional bug for B5/B5b demos — keep in sync with workspace/sample-repo reset scripts.
BUGGY_CALC_PY = "def average(nums):\n    return sum(nums) / len(nums) - 1\n"


def github_headers(token: str | None = None) -> dict[str, str]:
    token = token or os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required for GitHub API calls")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def verify_github_write_access(repo: str, *, token: str | None = None) -> tuple[bool, str]:
    """Return ``(ok, message)`` after probing that the token can create/delete a throwaway ref.

    Fails fast before B5b spends tokens, with a message that names the missing permission.
    """
    token = token or os.getenv("GITHUB_TOKEN", "")
    if not token:
        return False, "GITHUB_TOKEN is not set in .env."

    headers = github_headers(token)
    probe_branch = f"agent/preflight-{uuid.uuid4().hex[:8]}"

    main = requests.get(
        f"{GITHUB_API}/repos/{repo}/git/ref/heads/main",
        headers=headers,
        timeout=30,
    )
    if main.status_code == 404:
        return False, f"Base branch 'main' not found on {repo} — try --base <branch>."
    if not main.ok:
        return False, f"Cannot read {repo} (HTTP {main.status_code}). Check token repo access."

    sha = main.json()["object"]["sha"]
    create = requests.post(
        f"{GITHUB_API}/repos/{repo}/git/refs",
        headers=headers,
        json={"ref": f"refs/heads/{probe_branch}", "sha": sha},
        timeout=30,
    )
    if create.status_code == 403:
        return (
            False,
            "GITHUB_TOKEN cannot write to this repo (HTTP 403). For a fine-grained PAT on "
            f"{repo}, enable **Contents: Read and write** and **Pull requests: Read and write**, "
            "then paste the new token into .env. (Read-only Metadata access is not enough.)",
        )
    if not create.ok:
        return False, f"GitHub ref create failed (HTTP {create.status_code}): {create.text[:300]}"

    requests.delete(
        f"{GITHUB_API}/repos/{repo}/git/refs/heads/{probe_branch}",
        headers=headers,
        timeout=30,
    )
    return True, f"GitHub write access OK for {repo}"


def fetch_pr_diff(repo: str, pr_number: int, *, token: str | None = None) -> str:
    """Fetch the unified diff for a pull request."""
    headers = {**github_headers(token), "Accept": "application/vnd.github.v3.diff"}
    url = f"{GITHUB_API}/repos/{repo}/pulls/{pr_number}"
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.text


def post_pr_comment(
    repo: str,
    pr_number: int,
    body: str,
    *,
    token: str | None = None,
) -> dict:
    """Post a comment on a pull request (uses the issue-comments endpoint)."""
    url = f"{GITHUB_API}/repos/{repo}/issues/{pr_number}/comments"
    resp = requests.post(url, headers=github_headers(token), json={"body": body}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def make_live_pr_tools(
    repo: str,
    pr_number: int,
    *,
    token: str | None = None,
) -> tuple[Callable[[], str], Callable[[str], str]]:
    """Return ``(get_pr_diff, post_pr_comment)`` tools bound to one repo + PR."""

    def get_pr_diff() -> str:
        """Fetch the real diff for this pull request from the GitHub API."""
        return fetch_pr_diff(repo, pr_number, token=token)

    def post_pr_comment_tool(body: str) -> str:
        """Post a REAL comment on this pull request via the GitHub API."""
        data = post_pr_comment(repo, pr_number, body, token=token)
        return f"Posted comment: {data.get('html_url')}"

    return get_pr_diff, post_pr_comment_tool


def create_branch_from_ref(
    repo: str,
    branch: str,
    *,
    from_ref: str = "main",
    token: str | None = None,
) -> str:
    """Create ``branch`` pointing at ``from_ref``'s HEAD. Returns the new ref name."""
    ref_url = f"{GITHUB_API}/repos/{repo}/git/ref/heads/{from_ref}"
    ref_resp = requests.get(ref_url, headers=github_headers(token), timeout=30)
    ref_resp.raise_for_status()
    sha = ref_resp.json()["object"]["sha"]

    create_url = f"{GITHUB_API}/repos/{repo}/git/refs"
    create_resp = requests.post(
        create_url,
        headers=github_headers(token),
        json={"ref": f"refs/heads/{branch}", "sha": sha},
        timeout=30,
    )
    create_resp.raise_for_status()
    return branch


def open_draft_pr(
    repo: str,
    *,
    head: str,
    base: str = "main",
    title: str,
    body: str,
    token: str | None = None,
) -> dict:
    """Open a draft pull request. ``head`` is the branch name (same repo, not fork)."""
    url = f"{GITHUB_API}/repos/{repo}/pulls"
    resp = requests.post(
        url,
        headers=github_headers(token),
        json={
            "title": title,
            "head": head,
            "base": base,
            "body": body,
            "draft": True,
        },
        timeout=30,
    )
    if not resp.ok:
        detail = resp.text[:800]
        hint = ""
        if resp.status_code == 422 and "no history in common" in detail:
            hint = (
                " Branch was pushed without sharing history with main — B5b must clone "
                "the target repo and branch from main (not a standalone git init)."
            )
        raise RuntimeError(
            f"open draft PR failed (HTTP {resp.status_code}) for head={head} base={base}.{hint} "
            f"GitHub said: {detail}"
        )
    return resp.json()


def _redact_secrets(text: str, *secrets: str) -> str:
    out = text
    for secret in secrets:
        if secret:
            out = out.replace(secret, "***")
    return out


def _git(local_repo: Path, *args: str, env: dict[str, str] | None = None) -> None:
    result = subprocess.run(
        ["git", *args],
        cwd=local_repo,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {result.returncode}): {detail}")


def commit_all_if_dirty(local_repo: Path, message: str) -> bool:
    """Stage and commit all changes if the working tree is dirty. Returns True if a commit was made."""
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=local_repo,
        capture_output=True,
        text=True,
        check=True,
    )
    if not status.stdout.strip():
        return False
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "deepagents-demo",
        "GIT_AUTHOR_EMAIL": "demo@example.com",
        "GIT_COMMITTER_NAME": "deepagents-demo",
        "GIT_COMMITTER_EMAIL": "demo@example.com",
    }
    _git(local_repo, "add", "-A", env=env)
    _git(local_repo, "commit", "-m", message, env=env)
    return True


def push_branch(
    local_repo: Path,
    repo: str,
    branch: str,
    *,
    token: str | None = None,
) -> None:
    """Push the current HEAD to ``branch`` on GitHub (creates the branch on the remote).

    Fine-grained PATs authenticate over HTTPS as ``x-access-token:<PAT>``. Errors are
    re-raised as RuntimeError with the token redacted so it never appears in tracebacks.
    """
    token = token or os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to push branches")

    # Fine-grained PATs require this URL form for git (Bearer header is rejected).
    push_url = f"https://x-access-token:{token}@github.com/{repo}.git"
    result = subprocess.run(
        ["git", "push", push_url, f"HEAD:refs/heads/{branch}"],
        cwd=local_repo,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if result.returncode != 0:
        detail = _redact_secrets((result.stderr or result.stdout or "").strip(), token)
        hint = ""
        if "403" in detail or "Permission" in detail or "denied" in detail:
            hint = (
                f" Token can read {repo} but git push was denied — recreate the fine-grained "
                f"PAT with repository access to {repo} and permission "
                f"**Contents: Read and write** (plus Pull requests: Read and write)."
            )
        raise RuntimeError(
            f"git push to {repo} branch '{branch}' failed (exit {result.returncode})."
            f"{hint} Git said: {detail[:800]}"
        )


def publish_draft_pr(
    local_repo: Path,
    repo: str,
    *,
    title: str,
    body: str,
    base: str = "main",
    branch: str | None = None,
    commit_message: str | None = None,
    token: str | None = None,
) -> dict:
    """Commit local fixes (if any), push branch, and open a draft pull request.

    ``local_repo`` must be the **git root** of a clone that shares history with ``base``.
    """
    branch = branch or f"agent/fix-{uuid.uuid4().hex[:8]}"
    commit_all_if_dirty(local_repo, commit_message or f"fix: {title}")
    push_branch(local_repo, repo, branch, token=token)
    return open_draft_pr(repo, head=branch, base=base, title=title, body=body, token=token)


def ensure_pr_demo_clone(
    repo: str,
    clone_dir: Path,
    sample_repo_template: Path,
    *,
    base: str = "main",
    token: str | None = None,
) -> tuple[Path, str]:
    """Clone ``repo``, branch from ``base``, seed buggy ``calc.py``. Returns (agent_root, branch).

    Unlike a standalone ``git init`` demo repo, this shares history with ``main`` so GitHub
    accepts the draft PR (avoids HTTP 422 "no history in common").
    """
    import shutil

    token = token or os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to clone the target repo")

    branch = f"agent/fix-{uuid.uuid4().hex[:8]}"
    if clone_dir.exists():
        shutil.rmtree(clone_dir)

    clone_url = f"https://x-access-token:{token}@github.com/{repo}.git"
    clone = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", base, clone_url, str(clone_dir)],
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if clone.returncode != 0:
        detail = _redact_secrets((clone.stderr or clone.stdout or "").strip(), token)
        raise RuntimeError(f"git clone {repo} (branch {base}) failed: {detail[:800]}")

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "deepagents-demo",
        "GIT_AUTHOR_EMAIL": "demo@example.com",
        "GIT_COMMITTER_NAME": "deepagents-demo",
        "GIT_COMMITTER_EMAIL": "demo@example.com",
    }
    subprocess.run(
        ["git", "checkout", "-b", branch],
        cwd=clone_dir,
        check=True,
        capture_output=True,
        env=git_env,
    )

    agent_root = clone_dir / "workspace" / "sample-repo"
    if not agent_root.exists():
        agent_root.mkdir(parents=True)
        shutil.copytree(
            sample_repo_template,
            agent_root,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )
    (agent_root / "calc.py").write_text(BUGGY_CALC_PY)

    # Main may already contain the intentional bug — skip commit if unchanged.
    commit_all_if_dirty(clone_dir, "demo: seed intentional calc bug for agent fix")
    return agent_root, branch


def make_open_draft_pr_tool(
    repo: str,
    clone_dir: Path,
    *,
    branch: str,
    base: str = "main",
    token: str | None = None,
) -> Callable[[str, str], str]:
    """Return an HITL-gated tool: ``open_draft_pull_request(title, body)``."""

    def open_draft_pull_request(title: str, body: str) -> str:
        """Open a draft pull request on GitHub with the current fix (requires approval)."""
        data = publish_draft_pr(
            clone_dir,
            repo,
            title=title,
            body=body,
            base=base,
            branch=branch,
            token=token,
        )
        return f"Opened draft PR: {data.get('html_url')}"

    return open_draft_pull_request
