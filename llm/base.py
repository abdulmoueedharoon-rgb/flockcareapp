"""Abstract LLM interface plus a reusable OpenAI-compatible implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(RuntimeError):
    """Raised when a provider is misconfigured or a request fails."""


class LLMClient(ABC):
    """Minimal chat-completion interface every provider implements."""

    name: str = "base"

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """True if credentials are present."""

    @abstractmethod
    def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1800,
        json_mode: bool = False,
    ) -> str:
        """Return the assistant's text reply (valid JSON if ``json_mode``). Raise ``LLMError`` on failure."""


class OpenAICompatibleClient(LLMClient):
    """Client for any endpoint that speaks the OpenAI chat-completions protocol.

    Groq exposes such an endpoint, so the ``openai`` package is the only
    dependency needed (other OpenAI-compatible providers could reuse this class).
    """

    def __init__(
        self,
        name: str,
        api_key: str,
        model: str,
        base_url: str,
        timeout: int = 60,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.model)

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # lazy import keeps startup fast

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                default_headers=self.extra_headers or None,
            )
        return self._client

    def generate(self, system, messages, temperature=0.2, max_tokens=1800, json_mode=False) -> str:
        if not self.is_configured:
            raise LLMError(f"{self.name}: missing API key or model")
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            client = self._get_client()
            try:
                extra = {"response_format": {"type": "json_object"}} if json_mode else {}
                resp = client.chat.completions.create(**kwargs, **extra)
            except Exception:
                if not json_mode:
                    raise
                resp = client.chat.completions.create(**kwargs)  # JSON mode refused: retry plainly
        except Exception as exc:
            raise LLMError(f"{self.name} request failed: {exc}") from exc
        text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        if not text:
            raise LLMError(f"{self.name} returned an empty response")
        return text
