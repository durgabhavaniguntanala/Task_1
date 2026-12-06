"""Groq provider using the official groq Python SDK."""

from __future__ import annotations

import logging
import os
import time

import groq
from groq import Groq

from src.providers.base import (
    BaseLLMProvider,
    ProviderError,
    ProviderResponse,
    TransientProviderError,
    retry_with_backoff,
)

logger = logging.getLogger(__name__)


class GroqProvider(BaseLLMProvider):
    """Official Groq Python SDK wrapper."""

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.name = "groq"
        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        resolved_model = model_id if model_id is not None else os.getenv("GROQ_MODEL", "").strip()

        if not resolved_key:
            raise ProviderError("GROQ_API_KEY is missing. Set it in .env or environment variables.")
        if not resolved_model:
            raise ProviderError("GROQ_MODEL is missing. Set it in .env or environment variables.")

        self.model_id = resolved_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        # Disable SDK internal retries so our bounded exponential backoff controls & logs retries
        self._client = Groq(api_key=resolved_key, timeout=timeout_seconds, max_retries=0)

    def validate_access(self) -> None:
        """Verify Groq credentials and model ID availability."""
        try:
            models = self._client.models.list()
            available_ids = {m.id for m in getattr(models, "data", [])}
            if available_ids and self.model_id not in available_ids:
                raise ProviderError(
                    f"Groq model '{self.model_id}' is not in available models list."
                )
            logger.info("Validated Groq model access: %s", self.model_id)
        except groq.AuthenticationError as exc:
            raise ProviderError("Groq authentication failed (invalid or unauthorized API key).") from exc
        except ProviderError:
            raise
        except groq.APIError as exc:
            raise ProviderError(f"Groq validation failed: {exc}") from exc
        except Exception as exc:
            raise ProviderError(f"Groq validation error: {type(exc).__name__}") from exc

    def _call_once(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> ProviderResponse:
        start = time.perf_counter()
        kwargs: dict = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except groq.AuthenticationError as exc:
            raise ProviderError("Groq authentication failed (invalid API key).") from exc
        except (groq.RateLimitError, groq.APITimeoutError, groq.APIConnectionError, groq.InternalServerError) as exc:
            raise TransientProviderError(f"Groq transient error ({type(exc).__name__}): {exc}") from exc
        except groq.APIStatusError as exc:
            if exc.status_code in (429, 500, 502, 503, 504):
                raise TransientProviderError(f"Groq HTTP {exc.status_code}: {exc.message}") from exc
            raise ProviderError(f"Groq API error {exc.status_code}: {exc.message}") from exc
        except Exception as exc:
            raise TransientProviderError(f"Groq unexpected error: {type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = getattr(response, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise TransientProviderError("Groq returned an empty response.")

        text = choices[0].message.content.strip()
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        output_tokens = getattr(usage, "completion_tokens", None) if usage else None
        finish_reason = getattr(choices[0], "finish_reason", None)

        return ProviderResponse(
            text=text,
            provider=self.name,
            model_id=self.model_id,
            latency_ms=round(latency_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
            provider_notes={"response_format": "json_object" if json_mode else "text"},
        )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = True,
    ) -> ProviderResponse:
        return retry_with_backoff(
            lambda: self._call_once(prompt, temperature, max_tokens, json_mode),
            max_retries=self.max_retries,
            context_label=f"groq:{self.model_id}",
        )
