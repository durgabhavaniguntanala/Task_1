"""Unit tests for provider error handling, retry backoff, and human validation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.judge_validation import analyze_human_validation, generate_blind_sample
from src.providers.base import ProviderError, TransientProviderError, retry_with_backoff
from src.providers.gemini_provider import GeminiProvider
from src.providers.groq_provider import GroqProvider


def test_missing_keys_raise_provider_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        GeminiProvider(api_key="", model_id="gemini-2.5-flash")
    with pytest.raises(ProviderError):
        GroqProvider(api_key="", model_id="llama-3.3-70b-versatile")


def test_retry_with_backoff_recovers():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientProviderError("rate limit")
        return "ok"

    assert retry_with_backoff(flaky, max_retries=3, initial_backoff=0.01, max_backoff=0.02) == "ok"
    assert attempts["n"] == 3


def test_human_validation_pipeline(tmp_path: Path):
    # Create synthetic 30 rows
    rows = []
    for i in range(30):
        prov = "gemini" if i % 2 == 0 else "groq"
        cat = ["normal", "decoy", "adversarial", "missing_info", "conflict_stale", "summary_compaction"][i % 6]
        pf = "PASS" if i % 3 != 0 else "FAIL"
        ai_score = 90.0 if pf == "PASS" else 55.0
        rows.append(
            {
                "run_id": f"{prov}:TC-{(i % 30) + 1:03d}:run_1",
                "ticket_id": f"TC-{(i % 30) + 1:03d}",
                "category": cat,
                "run_number": 1,
                "provider": prov,
                "model_id": "test-model",
                "model_response": '{"answer": "test"}',
                "ai_judge_score": ai_score,
                "pass_fail": pf,
            }
        )
    evals_csv = tmp_path / "all_evaluations.csv"
    pd.DataFrame(rows).to_csv(evals_csv, index=False)

    dataset_path = Path(__file__).resolve().parents[1] / "dataset" / "test_tickets.json"
    review_csv = tmp_path / "human_review_25.csv"
    key_json = tmp_path / ".sample_key.json"
    report_md = tmp_path / "judge_validation_report.md"

    generate_blind_sample(
        evals_path=evals_csv,
        dataset_path=dataset_path,
        output_csv=review_csv,
        key_path=key_json,
        sample_size=25,
    )
    df = pd.read_csv(review_csv, dtype=str).fillna("")
    assert len(df) == 25
    assert "ai_judge_score" not in df.columns

    # Fill human marks matching AI key for test verification
    key = json.loads(key_json.read_text(encoding="utf-8"))
    for idx, r in df.iterrows():
        sid = r["Sample ID"]
        df.at[idx, "Human score (0-100)"] = str(key[sid]["ai_judge_score"])
        df.at[idx, "Human pass/fail"] = key[sid]["ai_judge_pass_fail"]
    df.to_csv(review_csv, index=False)

    metrics = analyze_human_validation(review_csv=review_csv, key_path=key_json, report_path=report_md)
    assert metrics["binary_agreement_pct"] == 100.0
    assert metrics["mae"] == 0.0
    assert report_md.exists()
