"""Google Gemini provider using the official google-genai SDK."""

from __future__ import annotations

import logging
import os
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.providers.base import (
    BaseLLMProvider,
    ProviderError,
    ProviderResponse,
    TransientProviderError,
    retry_with_backoff,
)

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """Official Google Gen AI SDK wrapper."""

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.name = "gemini"
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        resolved_model = model_id if model_id is not None else os.getenv("GEMINI_MODEL", "").strip()

        if not resolved_key:
            raise ProviderError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")
        if not resolved_model:
            raise ProviderError("GEMINI_MODEL is missing. Set it in .env or environment variables.")

        self.model_id = resolved_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        # Never store or log the raw API key on public attributes
        self._client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    def validate_access(self) -> None:
        """Verify Gemini credentials and model ID availability."""
        try:
            model_info = self._client.models.get(model=self.model_id)
            logger.info("Validated Gemini model access: %s", getattr(model_info, "name", self.model_id))
        except genai_errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status in (401, 403):
                raise ProviderError("Gemini authentication failed (invalid or unauthorized API key).") from exc
            if status == 404:
                raise ProviderError(f"Gemini model '{self.model_id}' not found or not accessible.") from exc
            raise ProviderError(f"Gemini validation failed (status={status}): {exc.message}") from exc
        except Exception as exc:
            raise ProviderError(f"Gemini validation error: {type(exc).__name__}") from exc

    def _call_once(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> ProviderResponse:
        start = time.perf_counter()
        config_kwargs: dict = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        try:
            response = self._client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status in (429, 500, 502, 503, 504):
                raise TransientProviderError(f"Gemini API transient error {status}: {exc.message}") from exc
            if status in (401, 403):
                raise ProviderError("Gemini authentication failed (invalid API key).") from exc
            raise ProviderError(f"Gemini API error {status}: {exc.message}") from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise TransientProviderError(f"Gemini network/timeout error: {type(exc).__name__}") from exc
        except Exception as exc:
            raise TransientProviderError(f"Gemini unexpected error: {type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        text = getattr(response, "text", None) or ""
        if not text.strip():
            raise TransientProviderError("Gemini returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

        finish_reason = None
        candidates = getattr(response, "candidates", None)
        if candidates:
            finish_reason = str(getattr(candidates[0], "finish_reason", None))

        return ProviderResponse(
            text=text.strip(),
            provider=self.name,
            model_id=self.model_id,
            latency_ms=round(latency_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
            provider_notes={"response_mime_type": "application/json" if json_mode else "text/plain"},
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
            context_label=f"gemini:{self.model_id}",
        )
