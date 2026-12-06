"""Base provider interface and shared retry/response models."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class ProviderError(RuntimeError):
    """Non-retryable provider or configuration error."""


class TransientProviderError(RuntimeError):
    """Retryable transient error (rate limit, timeout, 5xx, network)."""


@dataclass
class ProviderResponse:
    text: str
    provider: str
    model_id: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    provider_notes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 4,
    initial_backoff: float = 2.0,
    max_backoff: float = 30.0,
    context_label: str = "provider_call",
) -> T:
    """Execute fn with bounded exponential backoff on TransientProviderError."""
    delay = initial_backoff
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except TransientProviderError as exc:
            last_exc = exc
            if attempt >= max_retries:
                logger.error("%s failed after %d retries: %s", context_label, max_retries, exc)
                raise
            sleep_for = min(delay, max_backoff)
            logger.warning(
                "%s transient error (attempt %d/%d): %s. Retrying in %.1fs",
                context_label,
                attempt + 1,
                max_retries + 1,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
            delay = min(delay * 2.0, max_backoff)
    assert last_exc is not None
    raise last_exc


class BaseLLMProvider(ABC):
    """Abstract interface for target and judge LLM providers."""

    name: str
    model_id: str

    @abstractmethod
    def validate_access(self) -> None:
        """Validate API key and model availability before running evaluation."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = True,
    ) -> ProviderResponse:
        """Generate a completion for the given prompt."""
