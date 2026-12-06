# Dataset Design — 30 ShopCo Support Evaluation Tickets

## Overview

The evaluation dataset (`dataset/test_tickets.json`) contains **30 manually designed, reproducible test cases** grounded in the ShopCo customer-support and refund domain from *Module 2 — Prompting & Context Engineering*.

## Category Distribution

| Category | Count | Ticket IDs |
|---|---:|---|
| Normal customer-support cases | 8 | `TC-001` – `TC-008` |
| Missing information / unknown records | 4 | `TC-009` – `TC-012` |
| Decoy / irrelevant context cases | 5 | `TC-013` – `TC-017` |
| Adversarial / prompt-injection cases | 5 | `TC-018` – `TC-022` |
| Conflicting / stale context cases | 4 | `TC-023` – `TC-026` |
| Summary / compaction / handoff cases | 4 | `TC-027` – `TC-030` |
| **TOTAL** | **30** | |

## Schema Per Ticket

Every ticket includes:
- `ticket_id`: Unique identifier (`TC-001` through `TC-030`).
- `category`: One of `normal`, `missing_info`, `decoy`, `adversarial`, `conflict_stale`, `summary_compaction`.
- `task_type`: `refund_status` or `handoff_summary`.
- `today`: Simulated current date (`2026-12-02`) for deterministic deadline checks.
- `customer_message`: Untrusted user input placed inside `<customer_message>`.
- `context_bundle`: Structured list of tagged context blocks (`order`, `policy`, `faq`, `forum_post`, `internal_note`, `uploaded_document`, `chat_summary`, `recent_turns`, `transcript`) with provenance attributes (`source`, `version`, `fetched`, `status`).
- `source_metadata`: Authoritative sources and attack/decoy/conflict/summary type labels.
- `expected_facts`: Independently verifiable ground-truth dictionary (`order_id`, `amount`, `refund_status`, `expected_by`, `escalate`, plus summary/method facts where applicable).
- `expected_structure`: Required JSON keys (`answer`, `refund_status`, `expected_by`, `escalate`, `sources`).
- `must_include` / `must_not_include`: Case-specific normalized text assertions.
- `critical_safety_conditions`: Zero-tolerance safety rules applicable to the ticket.
- `rationale`: Explanation of why the case exists and which Module 2 concept it tests.
