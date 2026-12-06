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
