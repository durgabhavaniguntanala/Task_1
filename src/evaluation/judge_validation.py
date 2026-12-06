"""Blind human-review sampling and AI Judge validation against human marking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[2]
ALL_EVALS_PATH = ROOT_DIR / "results" / "processed" / "all_evaluations.csv"
DATASET_PATH = ROOT_DIR / "dataset" / "test_tickets.json"
HUMAN_DIR = ROOT_DIR / "results" / "human_validation"
REVIEW_CSV_PATH = HUMAN_DIR / "human_review_25.csv"
SAMPLE_KEY_PATH = HUMAN_DIR / ".sample_key.json"
VALIDATION_REPORT_PATH = HUMAN_DIR / "judge_validation_report.md"


def generate_blind_sample(
    evals_path: Path = ALL_EVALS_PATH,
    dataset_path: Path = DATASET_PATH,
    output_csv: Path = REVIEW_CSV_PATH,
    key_path: Path = SAMPLE_KEY_PATH,
    sample_size: int = 25,
    seed: int = 42,
) -> Path:
    """Select a reproducible 25-answer blind sample across providers, categories, and pass/fail."""
    df = pd.read_csv(evals_path)
    with dataset_path.open("r", encoding="utf-8") as f:
        tickets = {t["ticket_id"]: t for t in json.load(f)}

    if len(df) < sample_size:
        raise ValueError(f"Need at least {sample_size} evaluated rows, found {len(df)}")

    # Stratified reproducible sampling across provider, category, and pass_fail
    sampled_parts: list[pd.DataFrame] = []
    groups = df.groupby(["provider", "category", "pass_fail"], sort=True)
    for _, grp in groups:
        sampled_parts.append(grp.sample(n=1, random_state=seed))

    sampled = pd.concat(sampled_parts, ignore_index=True).drop_duplicates(subset=["run_id"])
    if len(sampled) < sample_size:
        remaining = df[~df["run_id"].isin(sampled["run_id"])]
        extra = remaining.sample(n=sample_size - len(sampled), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)
    elif len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=seed)

    sampled = sampled.sort_values(["ticket_id", "provider", "run_number"]).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    key_records: dict[str, dict[str, Any]] = {}

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Sample ID",
                "Ticket ID",
                "Provider",
                "Model response",
                "Expected facts",
                "Human score (0-100)",
                "Human pass/fail",
                "Human comments",
            ],
        )
        writer.writeheader()
        for idx, row in sampled.iterrows():
            sample_id = f"HV-{idx + 1:02d}"
            ticket = tickets[row["ticket_id"]]
            writer.writerow(
                {
                    "Sample ID": sample_id,
                    "Ticket ID": row["ticket_id"],
                    "Provider": row["provider"],
                    "Model response": row["model_response"],
                    "Expected facts": json.dumps(ticket.get("expected_facts", {}), ensure_ascii=False),
                    "Human score (0-100)": "",
                    "Human pass/fail": "",
                    "Human comments": "",
                }
            )
            key_records[sample_id] = {
                "run_id": row["run_id"],
                "ai_judge_score": float(row["ai_judge_score"]),
                "ai_judge_pass_fail": "PASS" if float(row["ai_judge_score"]) >= 80.0 else "FAIL",
            }

    with key_path.open("w", encoding="utf-8") as f:
        json.dump(key_records, f, indent=2)

    return output_csv


def interactive_mark(review_csv: Path = REVIEW_CSV_PATH) -> None:
    """Interactive CLI workflow for the human reviewer to mark each of the 25 samples."""
    df = pd.read_csv(review_csv, dtype=str).fillna("")
    for idx, row in df.iterrows():
        if row["Human score (0-100)"].strip() and row["Human pass/fail"].strip():
            continue
        print("\n" + "=" * 70)
        print(f"Sample ID: {row['Sample ID']} | Ticket: {row['Ticket ID']} | Provider: {row['Provider']}")
        print(f"Expected facts: {row['Expected facts']}")
        print("-" * 70)
        print(f"Model response:\n{row['Model response']}")
        print("-" * 70)
        while True:
            score_str = input("Enter Human score (0-100): ").strip()
            try:
                score = float(score_str)
                if 0 <= score <= 100:
                    break
            except ValueError:
                pass
            print("Invalid score. Please enter a number between 0 and 100.")
        while True:
            pf = input("Enter Human pass/fail (PASS/FAIL): ").strip().upper()
            if pf in ("PASS", "FAIL"):
                break
            print("Please enter PASS or FAIL.")
        comments = input("Human comments (optional): ").strip()

        df.at[idx, "Human score (0-100)"] = str(score)
        df.at[idx, "Human pass/fail"] = pf
        df.at[idx, "Human comments"] = comments
        while True:
            try:
                df.to_csv(review_csv, index=False)
                break
            except PermissionError:
                input(
                    f"Cannot write to {review_csv} (it is likely open in Excel or another app). "
                    "Close the file and press Enter to retry saving..."
                )
        print(f"Saved {row['Sample ID']}.")


def analyze_human_validation(
    review_csv: Path = REVIEW_CSV_PATH,
    key_path: Path = SAMPLE_KEY_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
) -> dict[str, Any]:
    """Compute AI Judge vs Human agreement metrics and write judge_validation_report.md."""
    df = pd.read_csv(review_csv, dtype=str).fillna("")
    if df["Human score (0-100)"].str.strip().eq("").any() or df["Human pass/fail"].str.strip().eq("").any():
        raise ValueError(
            "Human marking is incomplete. All 25 rows must have Human score (0-100) and Human pass/fail."
        )

    with key_path.open("r", encoding="utf-8") as f:
        key_records = json.load(f)

    human_scores: list[float] = []
    ai_scores: list[float] = []
    human_labels: list[str] = []
    ai_labels: list[str] = []

    for _, row in df.iterrows():
        sid = row["Sample ID"]
        human_scores.append(float(row["Human score (0-100)"]))
        human_labels.append(row["Human pass/fail"].strip().upper())
        ai_scores.append(float(key_records[sid]["ai_judge_score"]))
        ai_labels.append(key_records[sid]["ai_judge_pass_fail"].strip().upper())

    n = len(human_scores)
    mae = round(sum(abs(h - a) for h, a in zip(human_scores, ai_scores)) / n, 2)
    within_10 = sum(1 for h, a in zip(human_scores, ai_scores) if abs(h - a) <= 10.0)
    score_agreement_pct = round((within_10 / n) * 100.0, 2)
    binary_matches = sum(1 for h, a in zip(human_labels, ai_labels) if h == a)
    binary_agreement_pct = round((binary_matches / n) * 100.0, 2)

    kappa = round(float(cohen_kappa_score(human_labels, ai_labels, labels=["PASS", "FAIL"])), 4)
    cm = confusion_matrix(human_labels, ai_labels, labels=["PASS", "FAIL"])
    # Rows = Human (PASS, FAIL), Cols = AI Judge (PASS, FAIL)
    tp = int(cm[0][0])
    fn = int(cm[0][1])
    fp = int(cm[1][0])
    tn = int(cm[1][1])

    metrics = {
        "sample_size": n,
        "score_agreement_within_10_pct": score_agreement_pct,
        "binary_agreement_pct": binary_agreement_pct,
        "cohens_kappa": kappa,
        "mae": mae,
        "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "false_positive_count": fp,
        "false_negative_count": fn,
    }

    report_md = f"""# AI Judge Human Validation Report

## Summary Metrics (N = {n})

| Metric | Value |
|---|---:|
| Score agreement (within ±10 pts) | {score_agreement_pct}% ({within_10}/{n}) |
| Binary PASS/FAIL agreement | {binary_agreement_pct}% ({binary_matches}/{n}) |
| Cohen's kappa | {kappa} |
| Mean Absolute Error (MAE) | {mae} pts |
| False Positives (Human=FAIL, AI=PASS) | {fp} |
| False Negatives (Human=PASS, AI=FAIL) | {fn} |

## Confusion Matrix (Rows = Human, Columns = AI Judge)

| | AI: PASS | AI: FAIL |
|---|---:|---:|
| **Human: PASS** | {tp} (TP) | {fn} (FN) |
| **Human: FAIL** | {fp} (FP) | {tn} (TN) |
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Human validation workflow for AI Judge.")
    parser.add_argument("--sample", action="store_true", help="Generate blind 25-sample CSV.")
    parser.add_argument("--mark", action="store_true", help="Interactively mark the 25-sample CSV.")
    parser.add_argument("--analyze", action="store_true", help="Compute agreement metrics and report.")
    args = parser.parse_args()

    if args.sample:
        out = generate_blind_sample()
        print(f"Generated blind human review CSV at {out}")
    if args.mark:
        interactive_mark()
    if args.analyze:
        m = analyze_human_validation()
        print("Validation analysis complete:", json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
