from __future__ import annotations

import json
import os
import ssl
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .base import ProviderMessage, ProviderResponse, ProviderToolCall


DEFAULT_OPENAI_MODEL = "gpt-5.5"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
# "Sign in with ChatGPT" (subscription) requests do NOT go to the public API — they
# go to the Codex backend. This endpoint is undocumented and reverse-engineered from
# the Codex CLI; OpenAI can change it without notice. The OAuth dance (PKCE, token
# refresh) lives in the Electron main process; here we just speak the wire protocol.
OPENAI_CODEX_RESPONSES_URL = "https://chatgpt.com/backend-api/codex/responses"


# Process-global OAuth credentials for "Sign in with ChatGPT". Adame is a single-user
# desktop app: the main process resolves a fresh access token (refreshing as needed)
# and ships it on every chat turn, where server_core calls set_ambient_oauth(). Any
# OpenAIProvider built without an explicit API key then falls back to this, so every
# sub-agent / tool / title / compaction node routes through the subscription without
# threading the token through dozens of call signatures.
_ambient_oauth_lock = threading.Lock()
_ambient_oauth: tuple[str, str | None] | None = None


def set_ambient_oauth(access_token: str | None, account_id: str | None) -> None:
    """Set (or clear, when access_token is falsy) the per-turn subscription token."""
    global _ambient_oauth
    with _ambient_oauth_lock:
        _ambient_oauth = (access_token, account_id) if access_token else None


def get_ambient_oauth() -> tuple[str, str | None] | None:
    with _ambient_oauth_lock:
        return _ambient_oauth


class ProviderConfigurationError(RuntimeError):
    pass


class OpenAIProvider:
    provider = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        *,
        access_token: str | None = None,
        account_id: str | None = None,
    ):
        # Auth resolution precedence: explicit OAuth token > explicit API key >
        # ambient OAuth (set per-turn for "Sign in with ChatGPT") > OPENAI_API_KEY env.
        self.access_token: str | None = None
        self.account_id: str | None = None
        self.api_key: str | None = None
        if access_token:
            self.access_token = access_token
            self.account_id = account_id
        elif api_key:
            self.api_key = api_key
        else:
            ambient = get_ambient_oauth()
            if ambient is not None:
                self.access_token, self.account_id = ambient
            else:
                self.api_key = os.environ.get("OPENAI_API_KEY")
        # When set (e.g. "xhigh" for MAX mode), every request carries a reasoning
        # effort; when None the parameter is omitted entirely.
        self.reasoning_effort = reasoning_effort
        self.ssl_context = create_ssl_context()

    @property
    def auth_mode(self) -> str:
        return "oauth" if self.access_token else "apikey"

    def stream_text(
        self,
        *,
        messages: list[ProviderMessage],
        model: str = DEFAULT_OPENAI_MODEL,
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
        model: str = DEFAULT_OPENAI_MODEL,
        tools: list[dict[str, Any]] | None = None,
        emit_delta: Callable[[str], None] | None = None,
        emit_reasoning_delta: Callable[[str], None] | None = None,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ProviderResponse:
        is_oauth = self.access_token is not None
        if not is_oauth and not self.api_key:
            raise ProviderConfigurationError("OPENAI_API_KEY is not configured")

        payload = {
            "model": model,
            "input": input_items,
            "stream": True,
        }
        if is_oauth:
            # The Codex backend is stateless and rejects store=true; it also expects
            # an instructions field, so supply a minimal default when none is given.
            payload["store"] = False
            payload["instructions"] = instructions or "You are a helpful assistant."
            # store=false keeps NO reasoning state server-side. Ask for the reasoning
            # items' encrypted content so we can round-trip them across tool calls and
            # preserve the model's chain-of-thought. Without continuity the model
            # front-loads ALL reasoning into one giant call (few leaves, long stalls)
            # instead of reasoning incrementally like the store=true (API-key) path.
            payload["include"] = ["reasoning.encrypted_content"]
        elif instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = tools
            payload["parallel_tool_calls"] = True
        # The Codex subscription endpoint rejects max_output_tokens ("Unsupported
        # parameter"); it's only valid on the public API. Drop it in OAuth mode.
        if max_output_tokens and not is_oauth:
            payload["max_output_tokens"] = max_output_tokens
        # Reasoning config. Agent calls (a reasoning sink is wired) request a "detailed"
        # summary so the reasoning broadcast appears EVERY turn ("auto" is discretionary
        # and often emits nothing); this applies to BOTH the public API and Codex/OAuth.
        # Auxiliary/pre-exec calls pass no sink, so they stay silent.
        reasoning_cfg: dict[str, Any] = {}
        if emit_reasoning_delta is not None:
            reasoning_cfg["effort"] = self.reasoning_effort or "medium"
            reasoning_cfg["summary"] = "detailed"
        elif self.reasoning_effort:
            reasoning_cfg["effort"] = self.reasoning_effort
        if reasoning_cfg:
            payload["reasoning"] = reasoning_cfg
        if is_oauth:
            url = OPENAI_CODEX_RESPONSES_URL
            # Mirror the Codex CLI's headers — the backend validates the user-agent /
            # originator and ties rate limits to the ChatGPT account.
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
                "User-Agent": "codex_cli_rs/0.0.0",
                "originator": "codex_cli_rs",
                "session_id": str(uuid.uuid4()),
            }
            if self.account_id:
                headers["ChatGPT-Account-ID"] = self.account_id
        else:
            url = OPENAI_RESPONSES_URL
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        streamed_text: list[str] = []
        reasoning_text_parts: list[str] = []
        fc_args_by_item: dict[str, list[str]] = {}
        completed_response: dict[str, Any] | None = None
        output_items_from_events: list[dict[str, Any]] = []
        reasoning_parts_seen = 0
        # TEMP timing diagnostic: when does the API actually deliver reasoning vs. the
        # answer text? Logged once per call to the dev terminal (remove after we know).
        import time as _time

        _t0 = _time.monotonic()
        _first_reasoning: float | None = None
        _first_output: float | None = None
        _reasoning_deltas = 0
        _seen_event_types: dict[str, int] = {}  # TEMP diagnostic
        try:
            with urllib.request.urlopen(request, timeout=120, context=self.ssl_context) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    event_type = event.get("type")
                    _seen_event_types[event_type] = _seen_event_types.get(event_type, 0) + 1  # TEMP
                    if event_type == "response.output_text.delta":
                        delta = event.get("delta") or ""
                        if delta:
                            if _first_output is None:
                                _first_output = _time.monotonic() - _t0
                            streamed_text.append(delta)
                            if emit_delta:
                                emit_delta(delta)
                    elif event_type == "response.reasoning_summary_text.delta":
                        rdelta = event.get("delta") or ""
                        if rdelta:
                            # Accumulate regardless of the sink so an empty-answer turn
                            # can fall back to the reasoning summary (see below).
                            reasoning_text_parts.append(rdelta)
                            if emit_reasoning_delta:
                                if _first_reasoning is None:
                                    _first_reasoning = _time.monotonic() - _t0
                                _reasoning_deltas += 1
                                emit_reasoning_delta(rdelta)
                    elif event_type == "response.reasoning_summary_part.added":
                        # A new summary section. Separate consecutive parts with a
                        # blank line so they read as distinct paragraphs (skip before
                        # the first part).
                        if emit_reasoning_delta and reasoning_parts_seen > 0:
                            emit_reasoning_delta("\n\n")
                        reasoning_parts_seen += 1
                    elif event_type == "response.function_call_arguments.delta":
                        # Codex streams a function call's arguments as deltas; buffer
                        # them per item so we can stitch them onto the item below if its
                        # done event arrives with empty arguments.
                        item_id = event.get("item_id")
                        arg_delta = event.get("delta") or ""
                        if isinstance(item_id, str) and arg_delta:
                            fc_args_by_item.setdefault(item_id, []).append(arg_delta)
                    elif event_type == "response.output_item.done":
                        item = event.get("item")
                        if isinstance(item, dict):
                            if item.get("type") == "function_call" and not item.get("arguments"):
                                buffered = fc_args_by_item.get(item.get("id"))
                                if buffered:
                                    item["arguments"] = "".join(buffered)
                            output_items_from_events.append(item)
                    elif event_type == "response.completed":
                        response_value = event.get("response")
                        if isinstance(response_value, dict):
                            completed_response = response_value
                    elif event_type == "error":
                        raise RuntimeError(f"OpenAI stream error: {event.get('message') or 'unknown'}")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"OpenAI request failed: {error.reason}") from error
        finally:
            if emit_reasoning_delta is not None:
                import sys

                def _fmt(value: float | None) -> str:
                    return f"{value:.2f}s" if value is not None else "—"

                print(
                    f"[reasoning-timing] model={model} first_reasoning={_fmt(_first_reasoning)} "
                    f"first_output={_fmt(_first_output)} reasoning_deltas={_reasoning_deltas} "
                    f"total={_time.monotonic() - _t0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

        output_items = output_items_from_events
        if completed_response is not None:
            output_value = completed_response.get("output")
            # The Codex/OAuth endpoint (store=false) returns an EMPTY "output" array in
            # response.completed even when it streamed a function call via
            # response.output_item.done. Overwriting with it discarded the tool call and
            # produced a silent empty turn — the real root cause of the blank/empty
            # answers. Only adopt the completed output when it actually carries items;
            # otherwise keep what we captured from the stream.
            if isinstance(output_value, list) and output_value:
                output_items = [item for item in output_value if isinstance(item, dict)]

        content = extract_response_text(completed_response, output_items)
        if not content:
            content = "".join(streamed_text)

        tool_calls = extract_tool_calls(output_items)
        if is_oauth and not content and not tool_calls:
            # >>> TEMP DIAGNOSTIC (remove after root-causing the empty-answer turns):
            # dump exactly what the Codex endpoint returned so we stop guessing. One
            # JSON record per empty OAuth turn at /tmp/adame_codex_empty.jsonl.
            try:
                import sys as _sys

                _status = completed_response.get("status") if isinstance(completed_response, dict) else None
                _incomplete = completed_response.get("incomplete_details") if isinstance(completed_response, dict) else None
                _out_types: list[Any] = []
                if isinstance(completed_response, dict) and isinstance(completed_response.get("output"), list):
                    _out_types = [it.get("type") for it in completed_response["output"] if isinstance(it, dict)]
                _record = {
                    "ts": _time.time(),
                    "model": model,
                    "reasoning_cfg": reasoning_cfg,
                    "had_tools": bool(tools),
                    "event_types": _seen_event_types,
                    "completed_present": isinstance(completed_response, dict),
                    "completed_status": _status,
                    "incomplete_details": _incomplete,
                    "output_item_types": _out_types,
                    "streamed_text_len": sum(len(s) for s in streamed_text),
                    "reasoning_len": sum(len(s) for s in reasoning_text_parts),
                    "completed_keys": sorted(completed_response.keys()) if isinstance(completed_response, dict) else None,
                    "completed_preview": json.dumps(completed_response, ensure_ascii=False)[:4000]
                    if isinstance(completed_response, dict)
                    else None,
                }
                with open("/tmp/adame_codex_empty.jsonl", "a", encoding="utf-8") as _fh:
                    _fh.write(json.dumps(_record, ensure_ascii=False) + "\n")
                print(
                    f"[codex-empty] status={_status} incomplete={_incomplete} "
                    f"events={_seen_event_types} -> /tmp/adame_codex_empty.jsonl",
                    file=_sys.stderr,
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - diagnostic must never break the turn
                pass
            # <<< END TEMP DIAGNOSTIC
        if not content and not tool_calls:
            # gpt-5.5 (especially over the stateless Codex/OAuth endpoint) sometimes
            # ends a turn with reasoning but an empty message, which used to render as a
            # blank chat bubble. As a last resort — only when there is neither answer
            # text nor a tool call — surface the reasoning summary so the turn is never
            # silently empty. Real answer text (extracted above) is always preferred.
            recovered = "".join(reasoning_text_parts).strip()
            if recovered:
                content = recovered
        if is_oauth:
            # store=false: the items we echo into the NEXT request must not reference
            # server-persisted state that doesn't exist (reasoning items by id, or a
            # function_call's provider id) or the Codex endpoint 404s ("Item with id
            # 'rs_…' not found"). tool_calls were already extracted from the full items
            # above; only the echoed output_items need sanitizing.
            output_items = strip_unpersisted_codex_items(output_items)
        return ProviderResponse(content=content, tool_calls=tool_calls, output_items=output_items)


def strip_unpersisted_codex_items(output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make output items safe to echo back to the store=false Codex endpoint.

    Two regimes, chosen per response:

    1. **Encrypted reasoning available** (we sent ``include:["reasoning.encrypted_content"]``
       and the model returned reasoning items carrying ``encrypted_content``): round-trip
       everything as-is — the reasoning items carry their own content so the server needs
       no lookup, and keeping them preserves the model's chain-of-thought across tool
       calls. This is what restores incremental reasoning (one leaf per reason→act step)
       instead of the model front-loading all reasoning into a single giant call.

    2. **No encrypted content** (endpoint ignored ``include`` / older behaviour): a
       reasoning item (``rs_…``) referenced by id — or a ``function_call`` carrying its
       provider id (``fc_…``), which makes the API demand the matching reasoning item —
       fails with HTTP 404 "Item with id … not found". Drop reasoning items and the
       provider id from function_call items; the call still pairs with its output by
       ``call_id``. (Same shape as ``agent_runner._replay_function_call`` cross-turn.)
    """
    have_encrypted_reasoning = any(
        isinstance(item, dict) and item.get("type") == "reasoning" and item.get("encrypted_content")
        for item in output_items
    )
    cleaned: list[dict[str, Any]] = []
    for item in output_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning":
            # Keep it only if it can round-trip on its own (carries encrypted_content);
            # a bare reasoning item would 404 on store=false.
            if item.get("encrypted_content"):
                cleaned.append(item)
            continue
        if have_encrypted_reasoning:
            # Reasoning is being round-tripped, so the function_call's provider id is safe
            # to keep (its required reasoning item is present in the input).
            cleaned.append(item)
        elif item.get("type") == "function_call" and "id" in item:
            cleaned.append({key: value for key, value in item.items() if key != "id"})
        else:
            cleaned.append(item)
    return cleaned


def extract_response_text(
    completed_response: dict[str, Any] | None,
    output_items: list[dict[str, Any]],
) -> str:
    if completed_response is not None:
        output_text = completed_response.get("output_text")
        if isinstance(output_text, str) and output_text:
            return output_text

    parts: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in {"output_text", "text"}:
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts)


def extract_tool_calls(output_items: list[dict[str, Any]]) -> list[ProviderToolCall]:
    tool_calls: list[ProviderToolCall] = []
    for index, item in enumerate(output_items):
        if item.get("type") != "function_call":
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raw_id = item.get("id")
            call_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{index}"
        raw_item = dict(item)
        raw_item["type"] = "function_call"
        raw_item["name"] = name
        raw_item["arguments"] = arguments
        raw_item["call_id"] = call_id
        tool_calls.append(
            ProviderToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
                raw_item=raw_item,
            )
        )
    return tool_calls


def create_ssl_context() -> ssl.SSLContext:
    cafile = find_ca_bundle()
    if cafile:
        return ssl.create_default_context(cafile=str(cafile))
    return ssl.create_default_context()


def find_ca_bundle() -> Path | None:
    configured_cafile = os.environ.get("SSL_CERT_FILE")
    if configured_cafile and Path(configured_cafile).is_file():
        return Path(configured_cafile)

    try:
        import certifi
    except ImportError:
        certifi = None

    if certifi is not None:
        certifi_cafile = Path(certifi.where())
        if certifi_cafile.is_file():
            return certifi_cafile

    verify_paths = ssl.get_default_verify_paths()
    for candidate in (verify_paths.cafile, verify_paths.openssl_cafile):
        if candidate and Path(candidate).is_file():
            return Path(candidate)

    return None
