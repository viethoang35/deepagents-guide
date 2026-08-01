"""GitHub helpers for repo-ops / PR workflows."""

from __future__ import annotations

import os
from typing import Callable

import requests

GITHUB_API = "https://api.github.com"


def github_headers(token: str | None = None) -> dict[str, str]:
    token = token or os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required for GitHub API calls")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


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
    resp.raise_for_status()
    return resp.json()
