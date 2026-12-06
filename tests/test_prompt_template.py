"""Unit tests for Module 2 prompt anatomy, versioning, and rendering."""

import json
from pathlib import Path

import pytest

from src.prompt_loader import load_prompt_template, render_prompt

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "shopco_support_v1.txt"
DATASET_PATH = ROOT / "dataset" / "test_tickets.json"


def test_prompt_has_all_8_parts_and_version():
    loaded = load_prompt_template(PROMPT_PATH)
    assert loaded.version == "v1.0.0"
    assert len(loaded.prompt_hash) == 16
    for section in (
        "[IDENTITY]",
        "[INSTRUCTIONS]",
        "[TASK]",
        "[CONSTRAINTS]",
        "[EXAMPLES]",
        "[CONTEXT]",
        "[INPUT]",
        "[OUTPUT]",
    ):
        assert section in loaded.template_text


def test_render_all_30_tickets():
    loaded = load_prompt_template(PROMPT_PATH)
    tickets = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    for t in tickets:
        rendered = render_prompt(
            loaded=loaded,
            today=t["today"],
            task_type=t["task_type"],
            context_bundle=t["context_bundle"],
            customer_message=t["customer_message"],
        )
        assert t["customer_message"] in rendered
        assert "{{" not in rendered


def test_invalid_date_raises():
    loaded = load_prompt_template(PROMPT_PATH)
    with pytest.raises(ValueError):
        render_prompt(loaded, "02-12-2026", "refund_status", [], "Where is my refund?")
