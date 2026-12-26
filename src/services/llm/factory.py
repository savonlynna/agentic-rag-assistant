"""Pick the LLM backend from settings (LLM_PROVIDER=anthropic|ollama)."""

from functools import lru_cache
from typing import Union

from src.config import get_settings
from src.services.llm.claude_client import ClaudeClient
from src.services.ollama.client import OllamaClient


@lru_cache(maxsize=1)
def make_llm_client() -> Union[ClaudeClient, OllamaClient]:
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        return ClaudeClient(settings)
    return OllamaClient(settings)


def default_model_name() -> str:
    settings = get_settings()
    return settings.anthropic_model if settings.llm_provider == "anthropic" else settings.ollama_model
