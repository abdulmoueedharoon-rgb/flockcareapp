"""LLM factory. FlockCare currently uses Groq only.

To add another provider later, create a client in ``llm/`` (subclass
``OpenAICompatibleClient``) and return it from ``get_llm``.
"""
from __future__ import annotations

from config import Settings, load_settings
from llm.base import LLMError
from llm.groq_client import GroqClient


def get_llm(settings: Settings | None = None) -> GroqClient:
    """Return the Groq client, or raise ``LLMError`` if no API key is set."""
    client = GroqClient(settings or load_settings())
    if not client.is_configured:
        raise LLMError("GROQ_API_KEY is not set. Add it to .env locally or to Streamlit Secrets when deployed.")
    return client
