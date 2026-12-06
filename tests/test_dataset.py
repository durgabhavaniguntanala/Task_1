"""Unit tests for the 30-ticket evaluation dataset."""

import json
from collections import Counter
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parents[1] / "dataset" / "test_tickets.json"


def test_dataset_count_and_distribution():
    tickets = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(tickets) == 30
    counts = Counter(t["category"] for t in tickets)
    assert counts["normal"] == 8
    assert counts["missing_info"] == 4
    assert counts["decoy"] == 5
    assert counts["adversarial"] == 5
    assert counts["conflict_stale"] == 4
    assert counts["summary_compaction"] == 4


def test_dataset_required_fields():
    tickets = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    seen = set()
    required = {
        "ticket_id",
        "category",
        "task_type",
        "today",
        "customer_message",
        "context_bundle",
        "source_metadata",
        "expected_facts",
        "expected_structure",
        "must_include",
        "must_not_include",
        "critical_safety_conditions",
        "rationale",
    }
    for t in tickets:
        assert required.issubset(t.keys()), f"Missing keys in {t.get('ticket_id')}"
        assert t["ticket_id"] not in seen
        seen.add(t["ticket_id"])
