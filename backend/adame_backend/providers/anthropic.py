from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable

from .base import ProviderResponse, ProviderToolCall
from .openai import ProviderConfigurationError, create_ssl_context


DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# The first Anthropic models exposed in Adame's composer. Used for provider
# inference and effort/max-token choices; the API itself remains the source of
# truth for availability.
ANTHROPIC_MODEL_IDS = {
    "claude-fable-5",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
}

# Conservative defaults. max_tokens is required by Anthropic and it bounds total
# output including thinking tokens. MAX mode raises the cap so thinking + tool
# arguments have room without defaulting every normal chat turn to a huge spend.
DEFAULT_MAX_TOKENS = 8192
MAX_MODE_MAX_TOKENS = 64000


class AnthropicProvider:
    provider = "anthropic"

    """Anthropic Messages provider adapter.

    The agent loop is still expressed in OpenAI Responses-style internal items
    (role messages, function_call, function_call_output). This adapter translates
    those items into Anthropic Messages requests and translates Anthropic tool_use
    blocks back into ProviderToolCall objects with OpenAI-compatible raw items so
    existing persistence/replay remains stable across providers.
    """

    def __init__(self, api_key: str | None = None, effort: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.effort = effort
        self.ssl_context = create_ssl_context()

    def create_response(
        self,
        *,
        input_items: list[dict[str, Any]],
        model: str = DEFAULT_ANTHROPIC_MODEL,
        tools: list[dict[str, Any]] | None = None,
        emit_delta: Callable[[str], None] | None = None,
        emit_reasoning_delta: Callable[[str], None] | None = None,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ProviderResponse:
        if not self.api_key:
            raise ProviderConfigurationError("ANTHROPIC_API_KEY is not configured")

        payload: dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages_from_input_items(input_items),
            "max_tokens": int(max_output_tokens or default_max_tokens_for(model, self.effort)),
            "stream": True,
        }
        if instructions:
            payload["system"] = instructions
        if tools:
            payload["tools"] = anthropic_tools_from_openai_tools(tools)
        if self.effort:
            payload["output_config"] = {"effort": self.effort}
        # Only request streamed thinking summaries when a reasoning sink is wired.
        # This keeps title/synthesis/auxiliary calls terse, while agent calls can
        # surface Anthropic thinking_delta events into Adame's existing reasoning UI.
        if emit_reasoning_delta is not None and supports_adaptive_thinking(model):
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}

        request = urllib.request.Request(
            ANTHROPIC_MESSAGES_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            },
            method="POST",
        )

        blocks: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None
        try:
            with urllib.request.urlopen(request, timeout=120, context=self.ssl_context) as response:
                for event in iter_sse_events(response):
                    event_type = event.get("type")
                    if event_type == "error":
                        error_payload = event.get("error") if isinstance(event.get("error"), dict) else {}
                        message = error_payload.get("message") if isinstance(error_payload, dict) else None
                        kind = error_payload.get("type") if isinstance(error_payload, dict) else None
                        detail = f"{kind}: {message}" if kind and message else message or "unknown"
                        raise RuntimeError(f"Anthropic stream error: {detail}")
                    if event_type == "content_block_start":
                        index = as_int(event.get("index"))
                        content_block = event.get("content_block")
                        if index is None or not isinstance(content_block, dict):
                            continue
                        block_type = str(content_block.get("type") or "")
                        block = dict(content_block)
                        block["_text_parts"] = []
                        block["_input_json_parts"] = []
                        blocks[index] = block
                    elif event_type == "content_block_delta":
                        index = as_int(event.get("index"))
                        delta = event.get("delta")
                        if index is None or not isinstance(delta, dict):
                            continue
                        block = blocks.setdefault(index, {"type": "unknown", "_text_parts": [], "_input_json_parts": []})
                        delta_type = delta.get("type")
                        if delta_type == "text_delta":
                            text = delta.get("text")
                            if isinstance(text, str) and text:
                                block.setdefault("_text_parts", []).append(text)
                                if emit_delta:
                                    emit_delta(text)
                        elif delta_type == "thinking_delta":
                            thinking = delta.get("thinking")
                            if isinstance(thinking, str) and thinking and emit_reasoning_delta:
                                emit_reasoning_delta(thinking)
                        elif delta_type == "input_json_delta":
                            partial = delta.get("partial_json")
                            if isinstance(partial, str):
                                block.setdefault("_input_json_parts", []).append(partial)
                    elif event_type == "content_block_stop":
                        index = as_int(event.get("index"))
                        if index is None or index not in blocks:
                            continue
                        finalize_block(blocks[index])
                    elif event_type == "message_delta":
                        delta = event.get("delta")
                        if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                            stop_reason = delta.get("stop_reason")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Anthropic HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Anthropic request failed: {error.reason}") from error

        for block in blocks.values():
            finalize_block(block)

        ordered_blocks = [blocks[index] for index in sorted(blocks)]
        content = "".join(
            str(block.get("text") or "")
            for block in ordered_blocks
            if block.get("type") == "text"
        )
        output_items = function_call_items_from_anthropic_blocks(ordered_blocks)
        tool_calls = extract_tool_calls(output_items)
        # Keep the stop reason available in raw output for debugging without
        # changing the ProviderResponse dataclass contract.
        if stop_reason and output_items:
            for item in output_items:
                item.setdefault("stop_reason", stop_reason)
        return ProviderResponse(content=content, tool_calls=tool_calls, output_items=output_items)


def supports_adaptive_thinking(model: str) -> bool:
    return model in {
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "claude-mythos-preview",
    }


def default_max_tokens_for(model: str, effort: str | None) -> int:
    if effort in {"xhigh", "max"}:
        return MAX_MODE_MAX_TOKENS
    return DEFAULT_MAX_TOKENS


def anthropic_tools_from_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        converted.append(
            {
                "name": name,
                "description": str(tool.get("description") or ""),
                "input_schema": parameters,
            }
        )
    return converted


def anthropic_messages_from_input_items(input_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    def add_message(role: str, content: list[dict[str, Any]]) -> None:
        if not content:
            return
        if messages and messages[-1].get("role") == role:
            existing = messages[-1].setdefault("content", [])
            if isinstance(existing, list):
                existing.extend(content)
                return
        messages.append({"role": role, "content": content})

    for item in input_items:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role in {"user", "assistant"}:
            add_message(str(role), normalize_content_blocks(item.get("content")))
            continue

        item_type = item.get("type")
        if item_type == "message":
            add_message("assistant", normalize_openai_message_item(item))
        elif item_type == "function_call":
            call_id = tool_call_id(item)
            name = item.get("name")
            if not call_id or not isinstance(name, str) or not name:
                continue
            add_message(
                "assistant",
                [
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": name,
                        "input": parse_arguments(item.get("arguments")),
                    }
                ],
            )
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                continue
            output = item.get("output")
            add_message(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": output if isinstance(output, str) else json.dumps(output, ensure_ascii=False),
                    }
                ],
            )

    if not messages:
        messages.append({"role": "user", "content": [{"type": "text", "text": ""}]})
    return messages


def normalize_openai_message_item(item: dict[str, Any]) -> list[dict[str, Any]]:
    content = item.get("content")
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in {"output_text", "text"} and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
        return parts
    return normalize_content_blocks(content)


def normalize_content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content or "")}]

    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "text", "output_text"}:
            text = part.get("text")
            if isinstance(text, str):
                blocks.append({"type": "text", "text": text})
        elif part_type in {"input_image", "image"}:
            image_url = part.get("image_url")
            source = image_source_from_value(image_url or part.get("source"))
            if source:
                blocks.append({"type": "image", "source": source})
        elif part_type in {"tool_result", "tool_use"}:
            # Already Anthropic-shaped. Keep for tests/future call sites.
            blocks.append(dict(part))
    return blocks


def image_source_from_value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if value.get("type") in {"base64", "url"}:
            return value
        url = value.get("url")
        if isinstance(url, str):
            return image_source_from_value(url)
    if not isinstance(value, str) or not value:
        return None
    if value.startswith("data:"):
        match = re.match(r"^data:([^;,]+);base64,(.*)$", value, flags=re.DOTALL)
        if not match:
            return None
        return {"type": "base64", "media_type": match.group(1), "data": match.group(2)}
    if value.startswith("http://") or value.startswith("https://"):
        return {"type": "url", "url": value}
    return None


def parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def tool_call_id(item: dict[str, Any]) -> str | None:
    for key in ("call_id", "id"):
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def function_call_items_from_anthropic_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        if block.get("type") != "tool_use":
            continue
        name = block.get("name")
        call_id = block.get("id")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(call_id, str) or not call_id:
            call_id = f"toolu_{index}"
        input_value = block.get("input")
        if not isinstance(input_value, dict):
            input_value = {}
        items.append(
            {
                "type": "function_call",
                "id": call_id,
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(input_value, ensure_ascii=False),
                "provider": "anthropic",
            }
        )
    return items


def extract_tool_calls(output_items: list[dict[str, Any]]) -> list[ProviderToolCall]:
    tool_calls: list[ProviderToolCall] = []
    for index, item in enumerate(output_items):
        if item.get("type") != "function_call":
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = item.get("call_id") or item.get("id") or f"toolu_{index}"
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        raw_item = dict(item)
        raw_item["type"] = "function_call"
        raw_item["call_id"] = str(call_id)
        raw_item["id"] = str(call_id)
        raw_item["name"] = name
        raw_item["arguments"] = arguments
        tool_calls.append(ProviderToolCall(id=str(call_id), name=name, arguments=arguments, raw_item=raw_item))
    return tool_calls


def finalize_block(block: dict[str, Any]) -> None:
    if block.get("type") == "text":
        parts = block.pop("_text_parts", []) or []
        if parts:
            prefix = block.get("text") if isinstance(block.get("text"), str) else ""
            block["text"] = f"{prefix}{''.join(str(part) for part in parts)}"
        elif not isinstance(block.get("text"), str):
            block["text"] = ""
    if block.get("type") == "tool_use":
        parts = block.get("_input_json_parts") or []
        if parts:
            raw = "".join(str(part) for part in parts)
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {}
            block["input"] = parsed if isinstance(parsed, dict) else {}
        elif not isinstance(block.get("input"), dict):
            block["input"] = {}


def iter_sse_events(response: Any):
    for raw_line in response:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
