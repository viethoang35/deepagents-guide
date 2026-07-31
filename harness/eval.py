"""Shared eval helpers for model regression tests."""

import os


def parse_eval_models(
    *,
    default_models: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Parse EVAL_MODELS env var (comma-separated), de-duplicated, order preserved."""
    if default_models is None:
        default_models = (
            os.getenv("DEEPAGENTS_MODEL", "openrouter:openai/gpt-4o-mini"),
            os.getenv("RESEARCHER_MODEL", "openrouter:deepseek/deepseek-chat-v3"),
        )
    return tuple(
        dict.fromkeys(
            m.strip()
            for m in os.getenv("EVAL_MODELS", ",".join(default_models)).split(",")
            if m.strip()
        )
    )


def has_openrouter_key() -> bool:
    """True when OPENROUTER_API_KEY looks like a real key (not a placeholder)."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return key.startswith("sk-or-") and len(key) > 20


def has_langsmith_key() -> bool:
    """True when LANGSMITH_API_KEY looks like a real key (not a placeholder)."""
    key = os.getenv("LANGSMITH_API_KEY", "").strip()
    return key.startswith("lsv2_") and len(key) > 20
