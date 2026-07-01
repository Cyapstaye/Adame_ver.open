from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

from .base import ProviderMessage, ProviderResponse, ProviderToolCall
from .openai import ProviderConfigurationError, create_ssl_context


LOCAL_REQUEST_TIMEOUT_SECONDS = 120
# Discovery should fail fast (well under the Electron IPC timeout) so unreachable
# hosts surface as a clear provider error instead of a generic bridge timeout.
LOCAL_DISCOVERY_TIMEOUT_SECONDS = 15
MAX_ERROR_BODY_CHARS = 2000

# Length-preserving ASCII-only case folding. str.lower() can change string
# length (e.g. Turkish 'İ' becomes two code points), which would desynchronize
# the think-tag scanner's indices from the raw buffer.
_ASCII_LOWER_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def _ascii_lower(value: str) -> str:
    return value.translate(_ASCII_LOWER_TABLE)


class LocalProvider:
    """OpenAI-compatible local provider backed by Chat Completions.

    Local servers (Ollama, LM Studio, llama.cpp, vLLM proxies, etc.) commonly
    expose OpenAI-compatible ``/v1/chat/completions`` without implementing the
    newer Responses API. This adapter translates Adame's internal
    Responses-shaped conversation items into Chat Completions messages and maps
    streamed/non-streamed Chat Completions output back into ``ProviderResponse``.
    """

    provider = "local"

    def __init__(
        self,
        *,
        base_url: str | None,
        api_key: str | None = None,
        append_v1: bool = True,
        provider_name: str = "local",
        api_key_env: str | None = None,
        required_api_key_label: str | None = None,
    ):
        self.provider = provider_name
        self.api_key = api_key or (os.environ.get(api_key_env) if api_key_env else None) or None
        self.required_api_key_label = required_api_key_label
        self.api_root = normalize_openai_compatible_api_root(base_url, append_v1=append_v1)
        self.base_url = self.api_root
        self.chat_completions_url = f"{self.api_root}/chat/completions"
        self.models_url = f"{self.api_root}/models"
        self.ssl_context = create_ssl_context()

    def stream_text(
        self,
        *,
        messages: list[ProviderMessage],
        model: str,
        emit_delta: Callable[[str], None],
    ) -> str:
        response = self.create_response(
            input_items=[{"role": message.role, "content": message.content} for message in messages],
            model=model,
            tools=[],
            emit_delta=emit_delta,
        )
        return response.content

    def create_response(
        self,
        *,
        input_items: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        emit_delta: Callable[[str], None] | None = None,
        emit_reasoning_delta: Callable[[str], None] | None = None,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ProviderResponse:
        self._require_api_key_if_needed()
        messages = chat_messages_from_input_items(input_items)
        if instructions:
            messages = [{"role": "system", "content": instructions}, *messages]

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        converted_tools = chat_tools_from_openai_tools(tools or [])
        if converted_tools:
            payload["tools"] = converted_tools
        if max_output_tokens is not None:
            payload["max_tokens"] = int(max_output_tokens)

        request = urllib.request.Request(
            self.chat_completions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(accept="text/event-stream, application/json"),
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=LOCAL_REQUEST_TIMEOUT_SECONDS,
                context=self.ssl_context,
            ) as response:
                content_type = response_header(response, "Content-Type").lower()
                if "text/event-stream" in content_type:
                    return parse_streaming_chat_completion(response, emit_delta, emit_reasoning_delta)

                body = read_response_body(response)
                if body.lstrip().startswith("data:"):
                    return parse_streaming_chat_completion(
                        body.splitlines(),
                        emit_delta,
                        emit_reasoning_delta,
                    )
                return parse_chat_completion_json_body(body, emit_delta, emit_reasoning_delta)
        except urllib.error.HTTPError as error:
            detail = read_error_body(error)
            raise RuntimeError(f"Local provider HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Local provider request failed: {error.reason}") from error

    def list_models(self) -> list[str]:
        """Return model ids from ``GET {api_root}/models`` using the normalized API root."""

        self._require_api_key_if_needed()

        request = urllib.request.Request(
            self.models_url,
            headers=self._headers(accept="application/json"),
            method="GET",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=LOCAL_DISCOVERY_TIMEOUT_SECONDS,
                context=self.ssl_context,
            ) as response:
                body = read_response_body(response)
        except urllib.error.HTTPError as error:
            detail = read_error_body(error)
            raise RuntimeError(f"Local provider model discovery HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Local provider model discovery failed: {error.reason}") from error

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Local provider model discovery returned invalid JSON: {sanitize_body_snippet(body)}") from error
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return []
        ids: list[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if isinstance(model_id, str) and model_id:
                ids.append(model_id)
        return ids

    def _headers(self, *, accept: str) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _require_api_key_if_needed(self) -> None:
        if self.required_api_key_label and not self.api_key:
            raise ProviderConfigurationError(f"{self.required_api_key_label} is not configured")


class ThinkTagFilter:
    """Statefully remove inline <think>...</think> blocks from visible text."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        self._buffer += text
        visible: list[str] = []
        reasoning: list[str] = []

        while self._buffer:
            lower = _ascii_lower(self._buffer)
            if self._inside:
                close_index = lower.find(self.CLOSE)
                if close_index == -1:
                    keep = longest_suffix_prefix(lower, self.CLOSE)
                    if keep < len(self._buffer):
                        reasoning.append(self._buffer[:-keep] if keep else self._buffer)
                        self._buffer = self._buffer[-keep:] if keep else ""
                    break
                reasoning.append(self._buffer[:close_index])
                self._buffer = self._buffer[close_index + len(self.CLOSE) :]
                self._inside = False
                continue

            open_index = lower.find(self.OPEN)
            if open_index == -1:
                keep = longest_suffix_prefix(lower, self.OPEN)
                if keep < len(self._buffer):
                    visible.append(self._buffer[:-keep] if keep else self._buffer)
                    self._buffer = self._buffer[-keep:] if keep else ""
                break
            visible.append(self._buffer[:open_index])
            self._buffer = self._buffer[open_index + len(self.OPEN) :]
            self._inside = True

        return "".join(visible), "".join(reasoning)

    def finish(self) -> tuple[str, str]:
        if not self._buffer:
            return "", ""
        buffer = self._buffer
        self._buffer = ""
        if self._inside:
            self._inside = False
            return "", buffer
        # If the final buffered suffix looks like the start of a <think> tag,
        # drop it instead of leaking a partial reasoning marker into chat.
        if self.OPEN.startswith(_ascii_lower(buffer)):
            return "", ""
        return buffer, ""


def normalize_openai_compatible_api_root(base_url: str | None, *, append_v1: bool = True) -> str:
    """Return an idempotent OpenAI-compatible API root.

    Accept both a server root (``http://localhost:11434``) and an API root
    (``http://localhost:11434/v1``). Preserve user-provided path prefixes such
    as ``/openai/v1`` and append ``/v1`` only when the path does not already end
    in that API version segment. Providers whose OpenAI-compatible API root is
    intentionally unversioned (DeepSeek) can pass ``append_v1=False``.
    """

    raw_value = (base_url or "").strip()
    if not raw_value:
        raise ProviderConfigurationError("Local provider base URL is required")

    parts = urlsplit(raw_value)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ProviderConfigurationError("Local provider base URL must be an http(s) URL")

    path = parts.path.rstrip("/")
    if append_v1 and not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"

    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def chat_messages_from_input_items(input_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pending_tool_calls: list[dict[str, Any]] = []

    def flush_tool_calls() -> None:
        if not pending_tool_calls:
            return
        messages.append({"role": "assistant", "content": "", "tool_calls": list(pending_tool_calls)})
        pending_tool_calls.clear()

    for item in input_items:
        if not isinstance(item, dict):
            continue

        item_type = item.get("type")
        if item_type == "function_call":
            tool_call = chat_tool_call_from_function_call_item(item, len(pending_tool_calls))
            if tool_call is not None:
                pending_tool_calls.append(tool_call)
            continue

        flush_tool_calls()
        if item_type == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                continue
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": stringify_content(item.get("output")),
                }
            )
            continue

        if item_type == "message":
            content = chat_content_from_message_content(item.get("content"), assistant=True)
            if content not in (None, "", []):
                messages.append({"role": "assistant", "content": content})
            continue

        role = item.get("role")
        if role in {"system", "user", "assistant"}:
            content = chat_content_from_message_content(item.get("content"), assistant=(role == "assistant"))
            messages.append({"role": str(role), "content": content})

    flush_tool_calls()
    if not messages:
        messages.append({"role": "user", "content": ""})
    return messages


def chat_tool_call_from_function_call_item(item: dict[str, Any], fallback_index: int) -> dict[str, Any] | None:
    name = item.get("name")
    if not isinstance(name, str) or not name:
        return None
    call_id = item.get("call_id") or item.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = f"call_{fallback_index}"
    arguments = item.get("arguments")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }


def chat_content_from_message_content(content: Any, *, assistant: bool = False) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return stringify_content(content)

    parts: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            if assistant:
                text_parts.append(part)
            else:
                parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "text", "output_text"}:
            text = part.get("text")
            if isinstance(text, str):
                if assistant:
                    text_parts.append(text)
                else:
                    parts.append({"type": "text", "text": text})
        elif part_type in {"input_image", "image_url"} and not assistant:
            image_url = chat_image_url_from_value(part.get("image_url"))
            if image_url is not None:
                parts.append({"type": "image_url", "image_url": image_url})

    if assistant:
        return "".join(text_parts)
    return parts if parts else ""


def chat_image_url_from_value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str) and value:
        return {"url": value}
    if isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str) and url:
            image_url = {"url": url}
            detail = value.get("detail")
            if isinstance(detail, str) and detail:
                image_url["detail"] = detail
            return image_url
    return None


def chat_tools_from_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") != "function":
            continue
        # Registry/Responses-style tools are flat. Already-Chat-shaped tools are
        # accepted too, which keeps this helper useful for tests and future callers.
        function_value = tool.get("function")
        if isinstance(function_value, dict):
            name = function_value.get("name")
            description = function_value.get("description")
            parameters = function_value.get("parameters")
        else:
            name = tool.get("name")
            description = tool.get("description")
            parameters = tool.get("parameters")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(description or ""),
                    "parameters": parameters,
                },
            }
        )
    return converted


def parse_streaming_chat_completion(
    source: Iterable[Any],
    emit_delta: Callable[[str], None] | None,
    emit_reasoning_delta: Callable[[str], None] | None,
) -> ProviderResponse:
    streamed_text: list[str] = []
    reasoning_parts: list[str] = []
    tool_call_parts: dict[int, dict[str, Any]] = {}
    think_filter = ThinkTagFilter()
    saw_reasoning = False

    for event in iter_sse_json_events(source):
        if "error" in event:
            raise RuntimeError(f"Local provider stream error: {format_stream_error(event.get('error'))}")
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue

        saw_reasoning = emit_reasoning_fields(delta, emit_reasoning_delta, reasoning_parts) or saw_reasoning

        content = delta.get("content")
        if isinstance(content, str) and content:
            visible, inline_reasoning = think_filter.feed(content)
            if inline_reasoning:
                saw_reasoning = True
                if emit_reasoning_delta:
                    emit_reasoning_delta(inline_reasoning)
            if visible:
                streamed_text.append(visible)
                if emit_delta:
                    emit_delta(visible)

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for ordinal, raw_tool_call in enumerate(tool_calls):
                if isinstance(raw_tool_call, dict):
                    accumulate_tool_call_delta(tool_call_parts, raw_tool_call, ordinal)

    visible_tail, reasoning_tail = think_filter.finish()
    if reasoning_tail:
        saw_reasoning = True
        if emit_reasoning_delta:
            emit_reasoning_delta(reasoning_tail)
    if visible_tail:
        streamed_text.append(visible_tail)
        if emit_delta:
            emit_delta(visible_tail)

    output_items = function_call_items_from_chat_tool_parts(tool_call_parts)
    content = "".join(streamed_text)
    if not content and not output_items:
        content = recover_answer_from_reasoning(reasoning_parts, emit_delta)
        if not content and not saw_reasoning:
            raise RuntimeError("Local provider returned no content or tool calls")
    return ProviderResponse(content=content, tool_calls=provider_tool_calls_from_output_items(output_items), output_items=output_items)


def recover_answer_from_reasoning(
    reasoning_parts: list[str], emit_delta: Callable[[str], None] | None
) -> str:
    """Promote accumulated reasoning to the visible answer when a model produced no
    ``content``. DeepSeek deepseek-v4-flash routinely streams the whole reply through
    ``reasoning_content`` with an empty ``content`` field; without this the chat bubble
    renders blank. Only used as a fallback (no content AND no tool calls), so genuine
    chain-of-thought on a normal answer is left in the reasoning channel untouched. The
    text was already streamed live as reasoning, so a late emit_delta mirrors it into the
    answer for the live view; the collapsed reasoning panel keeping a copy is harmless."""
    recovered = "".join(reasoning_parts).strip()
    if recovered and emit_delta:
        emit_delta(recovered)
    return recovered


def parse_chat_completion_json_body(
    body: str,
    emit_delta: Callable[[str], None] | None,
    emit_reasoning_delta: Callable[[str], None] | None,
) -> ProviderResponse:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Local provider returned invalid JSON: {sanitize_body_snippet(body)}") from error
    return parse_chat_completion_json(payload, emit_delta, emit_reasoning_delta)


def parse_chat_completion_json(
    payload: dict[str, Any],
    emit_delta: Callable[[str], None] | None = None,
    emit_reasoning_delta: Callable[[str], None] | None = None,
) -> ProviderResponse:
    if not isinstance(payload, dict):
        raise RuntimeError("Local provider returned a non-object JSON response")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Local provider returned no choices: {sanitize_body_snippet(json.dumps(payload, ensure_ascii=False))}")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise RuntimeError(f"Local provider returned no message: {sanitize_body_snippet(json.dumps(payload, ensure_ascii=False))}")

    reasoning_parts: list[str] = []
    saw_reasoning = emit_reasoning_fields(message, emit_reasoning_delta, reasoning_parts)

    raw_content = message.get("content")
    content = raw_content if isinstance(raw_content, str) else ""
    think_filter = ThinkTagFilter()
    visible, inline_reasoning = think_filter.feed(content)
    visible_tail, reasoning_tail = think_filter.finish()
    content = f"{visible}{visible_tail}"
    reasoning = f"{inline_reasoning}{reasoning_tail}"
    if reasoning:
        saw_reasoning = True
        if emit_reasoning_delta:
            emit_reasoning_delta(reasoning)
    if content and emit_delta:
        emit_delta(content)

    output_items = function_call_items_from_chat_message(message)
    if not content and not output_items:
        # DeepSeek deepseek-v4-flash can return the whole reply via reasoning_content
        # with an empty content field; surface it as the answer rather than a blank.
        content = recover_answer_from_reasoning(reasoning_parts, emit_delta)
        if not content and not saw_reasoning:
            raise RuntimeError(f"Local provider returned neither content nor tool calls: {sanitize_body_snippet(json.dumps(payload, ensure_ascii=False))}")
    return ProviderResponse(content=content, tool_calls=provider_tool_calls_from_output_items(output_items), output_items=output_items)


def iter_sse_json_events(source: Iterable[Any]):
    for raw_line in source:
        if isinstance(raw_line, dict):
            yield raw_line
            continue
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def accumulate_tool_call_delta(
    tool_call_parts: dict[int, dict[str, Any]],
    raw_tool_call: dict[str, Any],
    fallback_index: int,
) -> None:
    call_id = raw_tool_call.get("id")
    has_new_id = isinstance(call_id, str) and bool(call_id)
    index_value = raw_tool_call.get("index")
    try:
        index = int(index_value)
    except (TypeError, ValueError):
        # Some servers omit `index` entirely. Fragments without an id continue
        # the most recent call; a fresh id starts a new one.
        if tool_call_parts:
            index = max(tool_call_parts)
        else:
            index = fallback_index
    if has_new_id:
        existing = tool_call_parts.get(index)
        if existing is not None and existing.get("id") not in (None, call_id):
            # Zero-index quirk (older Ollama, some llama.cpp servers): a new call
            # arrives reusing an occupied index. Allocate the next slot instead
            # of merging two calls into one corrupted entry.
            index = max(tool_call_parts) + 1
    parts = tool_call_parts.setdefault(index, {"id": None, "name_parts": [], "arguments_parts": []})

    call_id = raw_tool_call.get("id")
    if isinstance(call_id, str) and call_id and not parts.get("id"):
        parts["id"] = call_id

    function_value = raw_tool_call.get("function")
    if isinstance(function_value, dict):
        name = function_value.get("name")
        if isinstance(name, str) and name:
            name_parts = parts.setdefault("name_parts", [])
            existing_name = "".join(str(part) for part in name_parts)
            if not existing_name:
                name_parts.append(name)
            elif name == existing_name:
                pass
            elif name.startswith(existing_name):
                parts["name_parts"] = [name]
            else:
                name_parts.append(name)
        arguments = function_value.get("arguments")
        if isinstance(arguments, str):
            parts.setdefault("arguments_parts", []).append(arguments)


def function_call_items_from_chat_tool_parts(tool_call_parts: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    output_items: list[dict[str, Any]] = []
    for index in sorted(tool_call_parts):
        parts = tool_call_parts[index]
        name = "".join(str(part) for part in parts.get("name_parts") or [])
        if not name:
            continue
        arguments = "".join(str(part) for part in parts.get("arguments_parts") or [])
        call_id = parts.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{index}"
        output_items.append(function_call_output_item(call_id, name, arguments))
    return output_items


def function_call_items_from_chat_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    output_items: list[dict[str, Any]] = []
    for index, raw_tool_call in enumerate(tool_calls):
        if not isinstance(raw_tool_call, dict):
            continue
        function_value = raw_tool_call.get("function")
        if not isinstance(function_value, dict):
            continue
        name = function_value.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = function_value.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        call_id = raw_tool_call.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{index}"
        output_items.append(function_call_output_item(call_id, name, arguments))
    return output_items


def function_call_output_item(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": call_id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments if isinstance(arguments, str) else "{}",
        "provider": "local",
    }


def provider_tool_calls_from_output_items(output_items: list[dict[str, Any]]) -> list[ProviderToolCall]:
    calls: list[ProviderToolCall] = []
    for index, item in enumerate(output_items):
        if item.get("type") != "function_call":
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = item.get("call_id") or item.get("id") or f"call_{index}"
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        raw_item = dict(item)
        raw_item["type"] = "function_call"
        raw_item["id"] = str(call_id)
        raw_item["call_id"] = str(call_id)
        raw_item["name"] = name
        raw_item["arguments"] = arguments
        calls.append(ProviderToolCall(id=str(call_id), name=name, arguments=arguments, raw_item=raw_item))
    return calls


def emit_reasoning_fields(
    payload: dict[str, Any],
    emit_reasoning_delta: Callable[[str], None] | None,
    sink: list[str] | None = None,
) -> bool:
    """Route reasoning side-channel fields; report whether any reasoning existed
    (even when no callback is attached) so callers can tell reasoning-only
    responses apart from genuinely empty ones. When ``sink`` is given, the raw
    reasoning text is also accumulated so callers can recover it as the answer
    for models (e.g. DeepSeek deepseek-v4-flash) that stream the entire reply via
    ``reasoning_content`` and leave ``content`` empty."""

    saw_reasoning = False
    for key in ("reasoning_content", "reasoning"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            saw_reasoning = True
            if sink is not None:
                sink.append(value)
            if emit_reasoning_delta is not None:
                emit_reasoning_delta(value)
    return saw_reasoning


def format_stream_error(error_value: Any) -> str:
    if isinstance(error_value, dict):
        message = error_value.get("message")
        error_type = error_value.get("type") or error_value.get("code")
        if isinstance(message, str) and message:
            return f"{error_type}: {message}" if error_type else message
        return sanitize_body_snippet(json.dumps(error_value, ensure_ascii=False))
    if isinstance(error_value, str) and error_value:
        return sanitize_body_snippet(error_value)
    return "unknown"


def stringify_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def longest_suffix_prefix(value: str, prefix: str) -> int:
    max_len = min(len(value), len(prefix) - 1)
    for length in range(max_len, 0, -1):
        if prefix.startswith(value[-length:]):
            return length
    return 0


def response_header(response: Any, name: str) -> str:
    headers = getattr(response, "headers", None)
    if hasattr(headers, "get"):
        value = headers.get(name) or headers.get(name.lower())
        if value is not None:
            return str(value)
    getheader = getattr(response, "getheader", None)
    if callable(getheader):
        value = getheader(name)
        if value is not None:
            return str(value)
    info = getattr(response, "info", None)
    if callable(info):
        info_value = info()
        if hasattr(info_value, "get"):
            value = info_value.get(name)
            if value is not None:
                return str(value)
    return ""


def read_response_body(response: Any) -> str:
    read = getattr(response, "read", None)
    if callable(read):
        raw = read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    return "".join(
        raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        for raw in response
    )


def read_error_body(error: urllib.error.HTTPError) -> str:
    try:
        raw = error.read()
    except Exception:  # noqa: BLE001 - best-effort error reporting
        raw = b""
    if isinstance(raw, bytes):
        body = raw.decode("utf-8", errors="replace")
    else:
        body = str(raw)
    return sanitize_body_snippet(body)


def sanitize_body_snippet(body: str) -> str:
    text = str(body or "").strip()
    text = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+", r"\1[redacted]", text)
    text = re.sub(r"(?i)bearer\s+[a-z0-9._\-]{8,}", "Bearer [redacted]", text)
    text = re.sub(r"sk-[a-zA-Z0-9_\-]{8,}", "sk-[redacted]", text)
    if len(text) > MAX_ERROR_BODY_CHARS:
        text = f"{text[:MAX_ERROR_BODY_CHARS]}…(+{len(text) - MAX_ERROR_BODY_CHARS} more chars)"
    return text or "<empty body>"
