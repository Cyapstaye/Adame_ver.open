from __future__ import annotations

from typing import Any

from .anthropic import ANTHROPIC_MODEL_IDS, DEFAULT_ANTHROPIC_MODEL, AnthropicProvider
from .openai import DEFAULT_OPENAI_MODEL, OpenAIProvider, ProviderConfigurationError
from .openai_compat import LocalProvider

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = DEFAULT_OPENAI_MODEL
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL_IDS = {"deepseek-v4-flash", "deepseek-v4-pro"}
SUPPORTED_PROVIDERS = {"openai", "anthropic", "local", "deepseek"}


def infer_provider_for_model(model: str | None, provider: str | None = None) -> str:
    normalized_provider = (provider or "").strip().lower()
    if normalized_provider in SUPPORTED_PROVIDERS:
        return normalized_provider
    normalized_model = (model or "").strip()
    if normalized_model in ANTHROPIC_MODEL_IDS or normalized_model.startswith("claude-"):
        return "anthropic"
    if normalized_model in DEEPSEEK_MODEL_IDS:
        return "deepseek"
    return "openai"


def max_effort_for_model(provider: str, model: str) -> str | None:
    if provider in {"local", "deepseek"}:
        return None
    if provider == "anthropic":
        # Anthropic API effort values: low, medium, high, xhigh, max. Sonnet 4.6
        # does not advertise xhigh; max is accepted and best matches Adame's label.
        return "max"
    return "xhigh"


def low_effort_for_model(provider: str) -> str | None:
    if provider in {"local", "deepseek"}:
        return None
    if provider == "anthropic":
        return "low"
    return "none"


def create_provider(
    *,
    provider: str,
    model: str,
    api_key: str | None,
    base_url: str | None = None,
    max_mode: bool = False,
    effort: str | None = None,
) -> Any:
    provider_name = infer_provider_for_model(model, provider)
    if provider_name == "local":
        return LocalProvider(base_url=base_url, api_key=api_key)
    if provider_name == "deepseek":
        return LocalProvider(
            base_url=DEEPSEEK_BASE_URL,
            api_key=api_key,
            append_v1=False,
            provider_name="deepseek",
            api_key_env="DEEPSEEK_API_KEY",
            required_api_key_label="DEEPSEEK_API_KEY",
        )
    requested_effort = effort if effort is not None else (max_effort_for_model(provider_name, model) if max_mode else None)
    if provider_name == "anthropic":
        return AnthropicProvider(api_key=api_key, effort=requested_effort)
    if requested_effort is None:
        return OpenAIProvider(api_key=api_key)
    return OpenAIProvider(api_key=api_key, reasoning_effort=requested_effort)


__all__ = [
    "ANTHROPIC_MODEL_IDS",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL_IDS",
    "DEFAULT_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_PROVIDER",
    "LocalProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "ProviderConfigurationError",
    "create_provider",
    "infer_provider_for_model",
    "low_effort_for_model",
    "max_effort_for_model",
]
