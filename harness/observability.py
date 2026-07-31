"""Lightweight local observability — tool-call and token logging without LangSmith."""

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


class LocalObservabilityHandler(BaseCallbackHandler):
    """Log tool calls (name, args, elapsed time) and token usage on every model call."""

    def __init__(self, *, preview_chars: int = 100) -> None:
        self._preview_chars = preview_chars
        self._tool_started_at: dict[UUID, float] = {}

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._tool_started_at[run_id] = time.monotonic()
        name = serialized.get("name", "?")
        print(f"  [tool-call] {name}({input_str})")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._tool_started_at.pop(run_id, None)
        elapsed = f"{(time.monotonic() - started) * 1000:.0f}ms" if started else "?"
        preview = str(output)[: self._preview_chars].replace("\n", " ")
        print(f"  [tool-done] ({elapsed}) -> {preview}")

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        for gen_list in getattr(response, "generations", []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg else None
                if usage:
                    print(
                        f"  [tokens] input={usage.get('input_tokens')} "
                        f"output={usage.get('output_tokens')} "
                        f"total={usage.get('total_tokens')}"
                    )
