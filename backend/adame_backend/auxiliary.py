"""Auxiliary (cheap-model) LLM client.

This is the Adame port: a small text-in / text-out facade used by context
compaction (P1.5), kanban decompose (P3.12) and the memory curator (P1.6). It
reads ``auxiliary`` settings from the store and falls back to the main model and
api key when nothing is configured.

Settings shape (all optional)::

    {
      "auxiliary": {
        "model": "gpt-5.5-mini",
        "apiKey": "sk-...",            # falls back to main key / env
        "tasks": {"compression": {"model": "..."}}
      }
    }
"""

from __future__ import annotations

import os
from typing import Any, Callable

from .providers.openai import (
    DEFAULT_OPENAI_MODEL,
    OpenAIProvider,
    ProviderConfigurationError,
    get_ambient_oauth,
)


class AuxiliaryClient:
    def __init__(
        self,
        *,
        store: Any = None,
        default_model: str = DEFAULT_OPENAI_MODEL,
        provider_factory: Callable[[str | None], Any] | None = None,
    ) -> None:
        self.store = store
        self.default_model = default_model
        self._provider_factory = provider_factory or (lambda api_key: OpenAIProvider(api_key=api_key))

    def _config(self) -> dict[str, Any]:
        if self.store is None:
            return {}
        raw = self.store.get_setting("auxiliary", {})
        config: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        # Adame settings are flat key/value rows, so also accept the keys the
        # tools/configure endpoint writes (auxiliary.model / auxiliary.apiKey).
        flat_model = self.store.get_setting("auxiliary.model", None)
        if isinstance(flat_model, str) and flat_model:
            config.setdefault("model", flat_model)
        flat_key = self.store.get_setting("auxiliary.apiKey", None)
        if isinstance(flat_key, str) and flat_key:
            config.setdefault("apiKey", flat_key)
        return config

    def resolve_model(self, task: str | None = None) -> str:
        config = self._config()
        tasks = config.get("tasks")
        if task and isinstance(tasks, dict) and isinstance(tasks.get(task), dict):
            override = tasks[task].get("model")
            if isinstance(override, str) and override:
                return override
        model = config.get("model")
        if isinstance(model, str) and model:
            return model
        return self.default_model

    def resolve_api_key(self, api_key: str | None = None) -> str | None:
        if api_key:
            return api_key
        config = self._config()
        configured = config.get("apiKey")
        if isinstance(configured, str) and configured:
            return configured
        return os.environ.get("OPENAI_API_KEY")

    def available(self, api_key: str | None = None) -> bool:
        # Usable with an API key OR a "Sign in with ChatGPT" (OAuth) token parked for
        # this turn: the provider factory builds an OpenAIProvider with no key, which
        # falls back to the ambient OAuth/Codex credentials. Without this, every
        # auxiliary-gated feature (phased orchestration / Max-mode decomposition,
        # context compaction, memory/output curation) was silently skipped on OAuth.
        return bool(self.resolve_api_key(api_key)) or get_ambient_oauth() is not None

    def call(
        self,
        *,
        task: str,
        user: str,
        system: str | None = None,
        api_key: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        key = self.resolve_api_key(api_key)
        if not key and get_ambient_oauth() is None:
            raise ProviderConfigurationError("No API key available for the auxiliary model")
        # key may be None here: the factory's OpenAIProvider then resolves the ambient
        # OAuth token (Codex), so auxiliary work runs on a subscription login too.
        provider = self._provider_factory(key)
        response = provider.create_response(
            input_items=[{"role": "user", "content": user}],
            model=self.resolve_model(task),
            tools=None,
            emit_delta=None,
            instructions=system,
            max_output_tokens=max_tokens,
        )
        return (response.content or "").strip()
