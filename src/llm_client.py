from __future__ import annotations

from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from config.settings import settings


def active_model_name() -> str:
    if settings.llm_provider.lower() == "anthropic":
        return settings.anthropic_model
    return settings.azure_openai_deployment


def create_chat_model(temperature: Optional[float] = None) -> BaseChatModel:
    options = {}
    if temperature is not None:
        options["temperature"] = temperature

    provider = settings.llm_provider.lower()
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        from langchain_anthropic import ChatAnthropic

        # Newer Claude models reject non-default temperature, so it is omitted here.
        return ChatAnthropic(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
        )
    if provider != "openai":
        raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (use 'openai' or 'anthropic')")

    return ChatOpenAI(
        base_url=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        model=settings.azure_openai_deployment,
        **options,
    )
