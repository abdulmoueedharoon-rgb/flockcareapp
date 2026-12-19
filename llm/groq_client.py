"""Groq client (free tier, OpenAI-compatible endpoint)."""
from __future__ import annotations

from config import Settings
from llm.base import OpenAICompatibleClient

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqClient(OpenAICompatibleClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            name="groq",
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            base_url=GROQ_BASE_URL,
            timeout=settings.request_timeout,
        )

    @property
    def last_provider(self) -> str:
        """Kept so the UI can show which provider answered."""
        return self.name
