from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ProviderMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ProviderToolCall:
    id: str
    name: str
    arguments: str
    raw_item: dict[str, Any]


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    tool_calls: list[ProviderToolCall]
    output_items: list[dict[str, Any]]


class TextProvider(Protocol):
    def stream_text(
        self,
        *,
        messages: list[ProviderMessage],
        model: str,
        emit_delta: Callable[[str], None],
    ) -> str:
        ...
