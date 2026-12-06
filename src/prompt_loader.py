"""Versioned prompt loader, variable validator, and renderer."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.context_builder import build_context_blocks

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
UNRENDERED_RE = re.compile(r"\{\{[a-zA-Z0-9_]+\}\}")


@dataclass(frozen=True)
class LoadedPrompt:
    version: str
    prompt_hash: str
    template_text: str
    path: Path


def load_prompt_template(path: str | Path) -> LoadedPrompt:
    """Load a versioned prompt template and compute its SHA-256 hash."""
    prompt_path = Path(path)
    text = prompt_path.read_text(encoding="utf-8")

    version = "unknown"
    first_line = text.splitlines()[0] if text.splitlines() else ""
    if first_line.startswith("# PROMPT_VERSION:"):
        version = first_line.split(":", 1)[1].strip()

    prompt_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return LoadedPrompt(
        version=version,
        prompt_hash=prompt_hash,
        template_text=text,
        path=prompt_path,
    )


def validate_template_variables(today: str, task_type: str, customer_message: str) -> None:
    """Validate typed prompt variables before filling (Module 2 Slide 18)."""
    if not DATE_RE.match(today):
        raise ValueError(f"Invalid today date '{today}'; expected YYYY-MM-DD")
    if not task_type or not isinstance(task_type, str):
        raise ValueError("task_type must be a non-empty string")
    if not customer_message or not isinstance(customer_message, str):
        raise ValueError("customer_message must be a non-empty string")


def render_prompt(
    loaded: LoadedPrompt,
    today: str,
    task_type: str,
    context_bundle: list[dict[str, Any]],
    customer_message: str,
) -> str:
    """Render the versioned prompt template with validated variables and tagged context."""
    validate_template_variables(today=today, task_type=task_type, customer_message=customer_message)
    context_blocks = build_context_blocks(context_bundle)

    # Strip the metadata comment header line before sending to the LLM
    lines = loaded.template_text.splitlines()
    body = "\n".join(lines[1:]) if lines and lines[0].startswith("# PROMPT_VERSION:") else loaded.template_text

    rendered = (
        body.replace("{{today}}", today)
        .replace("{{task_type}}", task_type)
        .replace("{{context_blocks}}", context_blocks)
        .replace("{{customer_message}}", customer_message)
    )

    leftover = UNRENDERED_RE.findall(rendered)
    if leftover:
        raise ValueError(f"Unrendered template variables found: {leftover}")

    return rendered.strip()
