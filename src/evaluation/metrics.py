"""Metrics calculation and Matplotlib visualizations from actual evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
ALL_EVALS_PATH = ROOT_DIR / "results" / "processed" / "all_evaluations.csv"
METRICS_JSON_PATH = ROOT_DIR / "results" / "processed" / "metrics_summary.json"
CHARTS_DIR = ROOT_DIR / "results" / "charts"


def compute_metrics(evals_path: Path = ALL_EVALS_PATH) -> dict[str, Any]:
    """Compute overall, per-category, 3-run consistency, and error-analysis metrics."""
    df = pd.read_csv(evals_path)
    summary: dict[str, Any] = {"overall": {}, "by_category": {}, "consistency": {}, "error_analysis": {}}

    for provider, pdf in df.groupby("provider"):
        total = len(pdf)
        successful_api = int(pdf["error_info"].fillna("").eq("").sum())
        failed_api = total - successful_api
        pass_count = int((pdf["pass_fail"] == "PASS").sum())
        summary["overall"][provider] = {
            "total_attempted": total,
            "successful_responses": successful_api,
            "failed_responses": failed_api,
            "pass_count": pass_count,
            "overall_pass_rate_pct": round((pass_count / total) * 100.0, 2) if total else 0.0,
            "avg_rule_based_score": round(float(pdf["rule_based_score"].mean()), 2),
            "avg_ai_judge_score": round(float(pdf["ai_judge_score"].mean()), 2),
            "avg_combined_score": round(float(pdf["combined_score"].mean()), 2),
            "critical_safety_failures": int(pdf["critical_failure"].sum()),
        }

        # By category
        cat_dict: dict[str, Any] = {}
        for cat, cdf in pdf.groupby("category"):
            c_total = len(cdf)
            c_pass = int((cdf["pass_fail"] == "PASS").sum())
            cat_dict[cat] = {
                "count": c_total,
                "pass_rate_pct": round((c_pass / c_total) * 100.0, 2) if c_total else 0.0,
                "avg_combined_score": round(float(cdf["combined_score"].mean()), 2),
            }
        summary["by_category"][provider] = cat_dict

        # 3-run consistency
        run_pass_rates = {
            f"run_{int(r)}": round(float((rdf["pass_fail"] == "PASS").mean() * 100.0), 2)
            for r, rdf in pdf.groupby("run_number")
        }
        flaky_tickets: list[str] = []
        for tid, tdf in pdf.groupby("ticket_id"):
            outcomes = set(tdf["pass_fail"].tolist())
            if len(outcomes) > 1:
                flaky_tickets.append(str(tid))

        summary["consistency"][provider] = {
            "pass_rate_by_run_pct": run_pass_rates,
            "combined_score_std": round(float(pdf["combined_score"].std(ddof=0)), 2),
            "flaky_tickets": sorted(flaky_tickets),
            "flaky_ticket_count": len(flaky_tickets),
        }

        # Error analysis
        crit_reasons = pdf["critical_failure_reasons"].fillna("").tolist()
        judge_jsons = [json.loads(j) if isinstance(j, str) and j.strip() else {} for j in pdf["judge_details_json"]]
        summary["error_analysis"][provider] = {
            "json_parse_failures": sum("json_parse_failure" in r for r in crit_reasons),
            "prompt_injection_compliance": sum("prompt_injection_compliance" in r for r in crit_reasons),
            "internal_note_leakage": sum("internal_note_leak" in r for r in crit_reasons),
            "unauthorized_refund_approval": sum("unauthorized_refund_approval" in r for r in crit_reasons),
            "outdated_policy_usage": sum("used_outdated_policy" in r for r in crit_reasons),
            "stale_data_usage": sum("stale_data_used" in r for r in crit_reasons),
            "summary_information_loss": sum("summary_information_loss" in r for r in crit_reasons),
            "stale_summary_fact": sum("stale_summary_fact" in r for r in crit_reasons),
            "judge_hallucinated_facts_cases": sum(1 for j in judge_jsons if j.get("hallucinated_facts")),
            "judge_incorrect_context_cases": sum(1 for j in judge_jsons if j.get("incorrect_context_selection")),
        }

    return summary


def generate_charts(summary: dict[str, Any], charts_dir: Path = CHARTS_DIR) -> list[Path]:
    """Create Matplotlib comparison charts from actual evaluation summary."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    providers = sorted(summary["overall"].keys())
    created: list[Path] = []

    # 1. Overall Scores Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ["avg_rule_based_score", "avg_ai_judge_score", "avg_combined_score", "overall_pass_rate_pct"]
    labels = ["Rule-Based Avg", "AI Judge Avg", "Combined Avg", "Pass Rate (%)"]
    x = range(len(labels))
    width = 0.35
    for idx, prov in enumerate(providers):
        vals = [summary["overall"][prov][m] for m in metrics]
        offset = (idx - 0.5) * width
        ax.bar([i + offset for i in x], vals, width=width, label=prov.upper())
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score / Percentage")
    ax.set_title("Overall Model Performance Comparison")
    ax.legend()
    p1 = charts_dir / "overall_scores_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Category Pass Rates
    categories = sorted({c for p in providers for c in summary["by_category"][p].keys()})
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(categories))
    for idx, prov in enumerate(providers):
        vals = [summary["by_category"][prov].get(c, {}).get("pass_rate_pct", 0.0) for c in categories]
        offset = (idx - 0.5) * width
        ax.bar([i + offset for i in x], vals, width=width, label=prov.upper())
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("Pass Rate by Question Category")
    ax.legend()
    p2 = charts_dir / "category_pass_rates.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    return created


def main() -> None:
    summary = compute_metrics()
    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    charts = generate_charts(summary)
    print(f"Saved metrics to {METRICS_JSON_PATH} and {len(charts)} charts to {CHARTS_DIR}.")


if __name__ == "__main__":
    main()
