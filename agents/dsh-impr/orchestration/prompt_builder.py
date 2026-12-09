"""Builder for multi-section role prompts with exact character breakdown telemetry."""

from __future__ import annotations

from typing import Any


class PromptSectionBuilder:
    """Compose multi-part prompts while preserving exact formatting and section char counts."""

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self._lengths: dict[str, int] = {}

    def add_raw(self, text: Any, *, key: str | None = None) -> PromptSectionBuilder:
        """Append `text` verbatim and optionally record its length under `key`."""
        s = str(text or "")
        self._chunks.append(s)
        if key:
            self._lengths[key] = self._lengths.get(key, 0) + len(s)
        return self

    def add_measured(self, key: str, value: Any, *, prefix: str = "", suffix: str = "") -> PromptSectionBuilder:
        """Append `prefix + value + suffix` while recording `len(value)` under `key`."""
        val = str(value or "")
        self._chunks.append(f"{prefix}{val}{suffix}")
        self._lengths[key] = self._lengths.get(key, 0) + len(val)
        return self

    def add_measured_block(self, key: str, raw_block: Any) -> PromptSectionBuilder:
        """Append `raw_block` verbatim while recording `len(raw_block)` under `key`."""
        s = str(raw_block or "")
        self._chunks.append(s)
        self._lengths[key] = self._lengths.get(key, 0) + len(s)
        return self

    def build(self) -> str:
        return "".join(self._chunks)

    def char_breakdown(self, *keys: str) -> dict[str, int]:
        rendered = self.build()
        breakdown = {key: self._lengths.get(key, 0) for key in keys}
        breakdown["total_chars"] = len(rendered)
        return breakdown
