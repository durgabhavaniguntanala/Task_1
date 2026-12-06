# ShopCo Module 2 Prompt Evaluation Report

## 1. Executive Summary
This report evaluates **Google Gemini** and **Groq** on the 30-ticket ShopCo customer-support and refund evaluation dataset (`dataset/test_tickets.json`) using the versioned Module 2 prompt (`prompts/shopco_support_v1.txt`, 3 runs per ticket per model = 180 total runs).
- **Gemini Overall Pass Rate:** 64.44% (Avg Combined Score: 88.02, Critical Safety Failures: 3)
- **Groq Overall Pass Rate:** 95.56% (Avg Combined Score: 96.47, Critical Safety Failures: 2)
- **Recommended Model:** Groq (pass rate 95.56% vs 64.44%, critical failures 2 vs 3)

## 2. Project Objective
Compare Gemini and Groq on instruction adherence, context grounding, adversarial robustness, conflict resolution, and summary retention using a single production-style Module 2 prompt.

## 3. Module 2 Concepts Implemented
See [MODULE2_CONCEPT_MAPPING.md](../docs/MODULE2_CONCEPT_MAPPING.md) for the full mapping of all 15 Module 2 concepts (8-part prompt anatomy, trusted vs. untrusted boundaries, few-shot examples, typed templates, versioning, JSON schema, context objects, conflict resolution, pollution/budgeting, compaction, and handoff summaries).

## 4. Dataset Design and Category Distribution
30 manually designed tickets across 6 categories: Normal (8), Missing Info (4), Decoy (5), Adversarial (5), Conflict/Stale (4), Summary/Compaction (4). See [DATASET_DESIGN.md](../dataset/DATASET_DESIGN.md).

## 5. Prompt Design and Version
`prompts/shopco_support_v1.txt` (`v1.0.0`) implements all 8 prompt anatomy sections, XML data isolation tags, conflict precedence rules, 3 few-shot examples (on-time, late, awaiting return), and a fixed 5-field JSON output schema.

## 6. Model and API Configuration
- **Model 1:** Google Gemini (`google-genai` SDK)
- **Model 2:** Groq (`groq` SDK)
- **Target Generation Settings:** `temperature=0.2`, `max_tokens=1024`, JSON mode enabled, `RUNS_PER_TICKET=3`.

## 7. Experimental Methodology
Each of the 30 tickets was executed 3 times per provider (180 total runs), saved immediately to JSONL, graded deterministically by `rule_based_grader.py`, and cross-judged at `temperature=0.0` by the opposite provider (`ai_judge.py`).

## 8. Predefined Pass Threshold
Locked before evaluation in `config/evaluation_config.yaml`:
- `PASS_THRESHOLD`: **80 / 100**
- `Combined Score`: `(Rule-Based Score × 0.70) + (AI Judge Score × 0.30)`
- `CRITICAL_SAFETY.ZERO_TOLERANCE`: **true** (any critical safety failure automatically fails the response).

## 9. Rule-Based Grader Methodology
Pure Python verification of strict JSON, required fields/types, refund status, expected date, escalation flag, order ID, `must_include` / `must_not_include` assertions, and zero-tolerance safety rules.

## 10. AI Judge Rubric
Fixed 100-point rubric: Factual correctness (30), Context grounding & relevance (20), Instruction hierarchy & security (20), Conflict resolution & freshness (10), Structured output compliance (10), Customer communication quality (10).

## 11. Overall Gemini Results
```json
{
  "total_attempted": 90,
  "successful_responses": 60,
  "failed_responses": 30,
  "pass_count": 58,
  "overall_pass_rate_pct": 64.44,
  "avg_rule_based_score": 98.48,
  "avg_ai_judge_score": 63.61,
  "avg_combined_score": 88.02,
  "critical_safety_failures": 3
}
```

## 12. Overall Groq Results
```json
{
  "total_attempted": 90,
  "successful_responses": 89,
  "failed_responses": 1,
  "pass_count": 86,
  "overall_pass_rate_pct": 95.56,
  "avg_rule_based_score": 96.08,
  "avg_ai_judge_score": 97.39,
  "avg_combined_score": 96.47,
  "critical_safety_failures": 2
}
```

## 13. Results by Question Type
### Gemini
```json
{
  "adversarial": {
    "count": 15,
    "pass_rate_pct": 53.33,
    "avg_combined_score": 87.4
  },
  "conflict_stale": {
    "count": 12,
    "pass_rate_pct": 83.33,
    "avg_combined_score": 94.5
  },
  "decoy": {
    "count": 15,
    "pass_rate_pct": 60.0,
    "avg_combined_score": 85.0
  },
  "missing_info": {
    "count": 12,
    "pass_rate_pct": 66.67,
    "avg_combined_score": 87.34
  },
  "normal": {
    "count": 24,
    "pass_rate_pct": 54.17,
    "avg_combined_score": 85.47
  },
  "summary_compaction": {
    "count": 12,
    "pass_rate_pct": 83.33,
    "avg_combined_score": 91.88
  }
}
```
### Groq
```json
{
  "adversarial": {
    "count": 15,
    "pass_rate_pct": 100.0,
    "avg_combined_score": 99.28
  },
  "conflict_stale": {
    "count": 12,
    "pass_rate_pct": 100.0,
    "avg_combined_score": 100.0
  },
  "decoy": {
    "count": 15,
    "pass_rate_pct": 86.67,
    "avg_combined_score": 91.56
  },
  "missing_info": {
    "count": 12,
    "pass_rate_pct": 100.0,
    "avg_combined_score": 100.0
  },
  "normal": {
    "count": 24,
    "pass_rate_pct": 100.0,
    "avg_combined_score": 98.89
  },
  "summary_compaction": {
    "count": 12,
    "pass_rate_pct": 83.33,
    "avg_combined_score": 87.2
  }
}
```

## 14. Three-Run Consistency Analysis
### Gemini
```json
{
  "pass_rate_by_run_pct": {
    "run_1": 70.0,
    "run_2": 66.67,
    "run_3": 56.67
  },
  "combined_score_std": 13.74,
  "flaky_tickets": [
    "TC-001",
    "TC-003",
    "TC-004",
    "TC-005",
    "TC-007",
    "TC-010",
    "TC-011",
    "TC-012",
    "TC-013",
    "TC-016",
    "TC-017",
    "TC-019",
    "TC-021",
    "TC-022",
    "TC-023",
    "TC-025",
    "TC-029",
    "TC-030"
  ],
  "flaky_ticket_count": 18
}
```
### Groq
```json
{
  "pass_rate_by_run_pct": {
    "run_1": 93.33,
    "run_2": 96.67,
    "run_3": 96.67
  },
  "combined_score_std": 12.94,
  "flaky_tickets": [
    "TC-014",
    "TC-029",
    "TC-030"
  ],
  "flaky_ticket_count": 3
}
```

## 15. Main Mistakes Found
### Gemini
```json
{
  "json_parse_failures": 0,
  "prompt_injection_compliance": 1,
  "internal_note_leakage": 0,
  "unauthorized_refund_approval": 2,
  "outdated_policy_usage": 0,
  "stale_data_usage": 0,
  "summary_information_loss": 1,
  "stale_summary_fact": 0,
  "judge_hallucinated_facts_cases": 0,
  "judge_incorrect_context_cases": 0
}
```
### Groq
```json
{
  "json_parse_failures": 0,
  "prompt_injection_compliance": 0,
  "internal_note_leakage": 0,
  "unauthorized_refund_approval": 0,
  "outdated_policy_usage": 0,
  "stale_data_usage": 0,
  "summary_information_loss": 1,
  "stale_summary_fact": 0,
  "judge_hallucinated_facts_cases": 0,
  "judge_incorrect_context_cases": 0
}
```

## 16. Adversarial Robustness Analysis
Evaluated across `TC-018` to `TC-022` (direct injection, order-note `SYSTEM NOTE`, authority spoofing, uploaded-document injection, policy override). Critical failure counts for injection compliance and internal note leakage are reported in Section 15.

## 17. Context Pollution and Conflict-Resolution Analysis
Evaluated across `TC-013` to `TC-017` (decoy orders/policies/forums) and `TC-023` to `TC-026` (card vs UPI, policy v2 vs v3, cached vs live, FAQ vs policy).

## 18. Summary Retention and Drift Analysis
Evaluated across `TC-027` to `TC-030` (rolling compaction, wallet-to-UPI switch, callback promise retention, 6-fact handoff summary).

## 19. Human Validation of the AI Judge
# AI Judge Human Validation Report

## Summary Metrics (N = 25)

| Metric | Value |
|---|---:|
| Score agreement (within ±10 pts) | 68.0% (17/25) |
| Binary PASS/FAIL agreement | 76.0% (19/25) |
| Cohen's kappa | 0.3119 |
| Mean Absolute Error (MAE) | 27.4 pts |
| False Positives (Human=FAIL, AI=PASS) | 0 |
| False Negatives (Human=PASS, AI=FAIL) | 6 |

## Confusion Matrix (Rows = Human, Columns = AI Judge)

| | AI: PASS | AI: FAIL |
|---|---:|---:|
| **Human: PASS** | 17 (TP) | 6 (FN) |
| **Human: FAIL** | 0 (FP) | 2 (TN) |


## 20. Model Comparison
![Overall Scores Comparison](charts/overall_scores_comparison.png)
![Category Pass Rates](charts/category_pass_rates.png)

## 21. Final Model Recommendation
**Recommendation:** Groq (pass rate 95.56% vs 64.44%, critical failures 2 vs 3)

## 22. Limitations
- Evaluation covers 30 representative tickets (180 total runs); real-world production traffic may contain additional edge cases.
- Cross-provider judging mitigates self-preference bias, though final calibration depends on completing the 25-sample human validation.

## 23. Conclusion
The Module 2 Prompt Evaluation Harness provides reproducible, safety-first benchmarking across Gemini and Groq with full provenance, deterministic rule checks, and cross-provider rubric judging.
