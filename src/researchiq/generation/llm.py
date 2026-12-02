"""LLM backends. Plain HTTP via httpx, so there is no vendor SDK to install and tests can mock the transport."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from ..config import Settings


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLM(ABC):
    name = "llm"

    @abstractmethod
    def generate(
        self, system: str, prompt: str, max_tokens: int = 600, temperature: float = 0.0
    ) -> LLMResponse: ...


class _HTTPLLM(LLM):
    def __init__(self, client: httpx.Client | None = None, retries: int = 2) -> None:
        self._client = client or httpx.Client(timeout=60.0)
        self._retries = retries

    def _post(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                response = self._client.post(url, headers=headers, json=payload)
                if response.status_code in (429, 500, 502, 503, 529) and attempt < self._retries:
                    time.sleep(0.5 * 2**attempt)
                    continue
                response.raise_for_status()
                return response.json()
            except httpx.TransportError as exc:
                last = exc
                time.sleep(0.5 * 2**attempt)
        raise RuntimeError(f"LLM request failed: {last}")


class AnthropicLLM(_HTTPLLM):
    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-5-5",
        base_url: str = "https://api.anthropic.com",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(client)
        self.api_key, self.model, self.base_url = api_key, model, base_url.rstrip("/")
        self.name = f"anthropic:{model}"

    def generate(
        self, system: str, prompt: str, max_tokens: int = 600, temperature: float = 0.0
    ) -> LLMResponse:
        data = self._post(
            f"{self.base_url}/v1/messages",
            {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        text = "".join(
            block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
        )
        usage = data.get("usage", {})
        return LLMResponse(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), self.model)


class OpenAILLM(_HTTPLLM):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(client)
        self.api_key, self.model, self.base_url = api_key, model, base_url.rstrip("/")
        self.name = f"openai:{model}"

    def generate(
        self, system: str, prompt: str, max_tokens: int = 600, temperature: float = 0.0
    ) -> LLMResponse:
        data = self._post(
            f"{self.base_url}/v1/chat/completions",
            {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
        )
        usage = data.get("usage", {})
        return LLMResponse(
            data["choices"][0]["message"]["content"],
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            self.model,
        )


class OllamaLLM(_HTTPLLM):
    """Local Llama 3.1 (or any Ollama model). No API key, no data leaves the machine."""

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(client)
        self.model, self.base_url = model, base_url.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(
        self, system: str, prompt: str, max_tokens: int = 600, temperature: float = 0.0
    ) -> LLMResponse:
        data = self._post(
            f"{self.base_url}/api/chat",
            {"content-type": "application/json"},
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
        )
        return LLMResponse(
            data["message"]["content"],
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
            self.model,
        )


def _ollama_reachable(url: str) -> bool:
    try:
        return httpx.get(f"{url.rstrip('/')}/api/tags", timeout=0.5).status_code == 200
    except httpx.HTTPError:
        return False


def build_llm(settings: Settings) -> LLM | None:
    """Return the configured LLM, or ``None`` to use the offline extractive answerer."""
    backend = settings.llm_backend.lower()
    anthropic_key, openai_key = os.environ.get("ANTHROPIC_API_KEY", ""), os.environ.get("OPENAI_API_KEY", "")
    if backend == "extractive":
        return None
    if backend == "anthropic" or (backend == "auto" and anthropic_key):
        if not anthropic_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return AnthropicLLM(anthropic_key, settings.anthropic_model)
    if backend == "openai" or (backend == "auto" and openai_key):
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        return OpenAILLM(openai_key, settings.openai_model)
    if backend == "ollama" or (backend == "auto" and _ollama_reachable(settings.ollama_url)):
        return OllamaLLM(settings.ollama_model, settings.ollama_url)
    if backend != "auto":
        raise ValueError(f"Unknown LLM backend '{settings.llm_backend}'")
    return None
