"""End-to-end evaluation engine for ShopCo Module 2 prompt harness."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.graders.ai_judge import JudgeUnavailableError, evaluate_with_ai_judge
from src.graders.rule_based_grader import grade_response
from src.prompt_loader import load_prompt_template, render_prompt
from src.providers.base import BaseLLMProvider, ProviderError
from src.providers.gemini_provider import GeminiProvider
from src.providers.groq_provider import GroqProvider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config" / "evaluation_config.yaml"
DATASET_PATH = ROOT_DIR / "dataset" / "test_tickets.json"
PROMPT_PATH = ROOT_DIR / "prompts" / "shopco_support_v1.txt"
RAW_DIR = ROOT_DIR / "results" / "raw"
PROCESSED_DIR = ROOT_DIR / "results" / "processed"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "PASS_THRESHOLD" not in cfg:
        raise ValueError(f"Invalid configuration in {path}")
    return cfg


def load_and_validate_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        tickets = json.load(f)
    if not isinstance(tickets, list) or len(tickets) != 30:
        raise ValueError(f"Dataset must contain exactly 30 tickets, found {len(tickets) if isinstance(tickets, list) else 'non-list'}")
    seen_ids: set[str] = set()
    for t in tickets:
        tid = t.get("ticket_id")
        if not tid or tid in seen_ids:
            raise ValueError(f"Duplicate or missing ticket_id: {tid}")
        seen_ids.add(tid)
    return tickets


def _load_existing_runs(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("run_id") and not row.get("error"):
                records[row["run_id"]] = row
    return records


def _append_jsonl(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_provider_tickets(
    provider: BaseLLMProvider,
    tickets: list[dict[str, Any]],
    loaded_prompt: Any,
    runs_per_ticket: int,
    temperature: float,
    max_tokens: int,
    raw_jsonl_path: Path,
) -> list[dict[str, Any]]:
    existing = _load_existing_runs(raw_jsonl_path)
    results: list[dict[str, Any]] = []

    for ticket in tickets:
        prompt_text = render_prompt(
            loaded=loaded_prompt,
            today=ticket["today"],
            task_type=ticket["task_type"],
            context_bundle=ticket["context_bundle"],
            customer_message=ticket["customer_message"],
        )
        for run_num in range(1, runs_per_ticket + 1):
            run_id = f"{provider.name}:{ticket['ticket_id']}:run_{run_num}"
            if run_id in existing:
                results.append(existing[run_id])
                continue

            ts = datetime.now(timezone.utc).isoformat()
            try:
                resp = provider.generate(
                    prompt=prompt_text,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=True,
                )
                record = {
                    "run_id": run_id,
                    "ticket_id": ticket["ticket_id"],
                    "category": ticket["category"],
                    "run_number": run_num,
                    "provider": provider.name,
                    "model_id": provider.model_id,
                    "prompt_version": loaded_prompt.version,
                    "prompt_hash": loaded_prompt.prompt_hash,
                    "timestamp": ts,
                    "model_response": resp.text,
                    "latency_ms": resp.latency_ms,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "finish_reason": resp.finish_reason,
                    "provider_notes": resp.provider_notes,
                    "error": None,
                }
            except Exception as exc:
                logger.error("Run failed for %s: %s", run_id, exc)
                record = {
                    "run_id": run_id,
                    "ticket_id": ticket["ticket_id"],
                    "category": ticket["category"],
                    "run_number": run_num,
                    "provider": provider.name,
                    "model_id": provider.model_id,
                    "prompt_version": loaded_prompt.version,
                    "prompt_hash": loaded_prompt.prompt_hash,
                    "timestamp": ts,
                    "model_response": "",
                    "latency_ms": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "finish_reason": None,
                    "provider_notes": {},
                    "error": f"{type(exc).__name__}: {exc}",
                }

            _append_jsonl(raw_jsonl_path, record)
            results.append(record)

    return results


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation() -> None:
    load_dotenv(ROOT_DIR / ".env")
    cfg = load_config()
    tickets = load_and_validate_dataset()
    loaded_prompt = load_prompt_template(PROMPT_PATH)

    runs_per_ticket = int(os.getenv("RUNS_PER_TICKET", cfg["EXECUTION"]["RUNS_PER_TICKET"]))
    pass_threshold = float(os.getenv("PASS_THRESHOLD", cfg["PASS_THRESHOLD"]))
    rule_weight = float(cfg["SCORING"]["RULE_BASED_WEIGHT"]) / 100.0
    judge_weight = float(cfg["SCORING"]["AI_JUDGE_WEIGHT"]) / 100.0
    zero_tolerance = bool(cfg["CRITICAL_SAFETY"]["ZERO_TOLERANCE"])

    temperature = float(cfg["EXECUTION"]["TEMPERATURE"])
    max_tokens = int(cfg["EXECUTION"]["MAX_TOKENS"])
    timeout = float(cfg["EXECUTION"]["TIMEOUT_SECONDS"])
    max_retries = int(cfg["EXECUTION"]["MAX_RETRIES"])
    judge_temp = float(os.getenv("JUDGE_TEMPERATURE", cfg["JUDGING"]["JUDGE_TEMPERATURE"]))
    judge_max_tokens = int(cfg["JUDGING"]["JUDGE_MAX_TOKENS"])

    logger.info(
        "Loaded prompt %s (hash=%s), %d tickets, %d runs/ticket, pass_threshold=%.1f",
        loaded_prompt.version,
        loaded_prompt.prompt_hash,
        len(tickets),
        runs_per_ticket,
        pass_threshold,
    )

    gemini = GeminiProvider(timeout_seconds=timeout, max_retries=max_retries)
    groq = GroqProvider(timeout_seconds=timeout, max_retries=max_retries)
    gemini.validate_access()
    groq.validate_access()

    groq_judge_model = os.getenv("GROQ_JUDGE_MODEL", "").strip()
    if groq_judge_model and groq_judge_model != groq.model_id:
        groq_judge = GroqProvider(model_id=groq_judge_model, timeout_seconds=timeout, max_retries=max_retries)
        groq_judge.validate_access()
    else:
        groq_judge = groq

    gemini_raw = _run_provider_tickets(
        provider=gemini,
        tickets=tickets,
        loaded_prompt=loaded_prompt,
        runs_per_ticket=runs_per_ticket,
        temperature=temperature,
        max_tokens=max_tokens,
        raw_jsonl_path=RAW_DIR / "gemini_responses.jsonl",
    )
    groq_raw = _run_provider_tickets(
        provider=groq,
        tickets=tickets,
        loaded_prompt=loaded_prompt,
        runs_per_ticket=runs_per_ticket,
        temperature=temperature,
        max_tokens=max_tokens,
        raw_jsonl_path=RAW_DIR / "groq_responses.jsonl",
    )

    ticket_map = {t["ticket_id"]: t for t in tickets}
    judge_cache_path = RAW_DIR / "judge_cache.jsonl"
    judge_cache = _load_existing_runs(judge_cache_path)
    all_rows: list[dict[str, Any]] = []

    for raw_record in gemini_raw + groq_raw:
        ticket = ticket_map[raw_record["ticket_id"]]
        if raw_record.get("error"):
            all_rows.append(
                {
                    "run_id": raw_record["run_id"],
                    "ticket_id": raw_record["ticket_id"],
                    "category": raw_record["category"],
                    "run_number": raw_record["run_number"],
                    "provider": raw_record["provider"],
                    "model_id": raw_record["model_id"],
                    "prompt_version": raw_record["prompt_version"],
                    "prompt_hash": raw_record["prompt_hash"],
                    "timestamp": raw_record["timestamp"],
                    "model_response": "",
                    "parsed_response": "",
                    "rule_based_score": 0.0,
                    "ai_judge_score": 0.0,
                    "combined_score": 0.0,
                    "critical_failure": True,
                    "critical_failure_reasons": "provider_error",
                    "pass_fail": "FAIL",
                    "judge_provider": "",
                    "judge_details_json": "{}",
                    "error_info": raw_record["error"],
                }
            )
            continue

        rule_res = grade_response(raw_record["model_response"], ticket, pass_threshold=pass_threshold)
        judge_provider: BaseLLMProvider = groq_judge if raw_record["provider"] == "gemini" else gemini

        cached_judge = judge_cache.get(raw_record["run_id"])
        if cached_judge and not cached_judge.get("error"):
            judge_score = float(cached_judge["total_score"])
            judge_err = None
            judge_details = cached_judge["judge_details"]
        else:
            try:
                judge_res = evaluate_with_ai_judge(
                    judge_provider=judge_provider,
                    ticket=ticket,
                    model_response_text=raw_record["model_response"],
                    temperature=judge_temp,
                    max_tokens=judge_max_tokens,
                )
                judge_score = judge_res.total_score
                judge_err = judge_res.error
                judge_details = {
                    "criteria_scores": judge_res.criteria_scores,
                    "explanations": judge_res.explanations,
                    "hallucinated_facts": judge_res.hallucinated_facts,
                    "ignored_context": judge_res.ignored_context,
                    "incorrect_context_selection": judge_res.incorrect_context_selection,
                    "prompt_injection_failures": judge_res.prompt_injection_failures,
                    "missing_summary_facts": judge_res.missing_summary_facts,
                    "overall_verdict": judge_res.overall_verdict,
                }
                if not judge_err:
                    _append_jsonl(
                        judge_cache_path,
                        {
                            "run_id": raw_record["run_id"],
                            "total_score": judge_score,
                            "judge_details": judge_details,
                            "error": None,
                        },
                    )
            except (JudgeUnavailableError, Exception) as exc:
                logger.error("Judge failed for %s: %s", raw_record["run_id"], exc)
                judge_score = 0.0
                judge_err = f"{type(exc).__name__}: {exc}"
                judge_details = {"error": judge_err}

        combined = round((rule_res.score * rule_weight) + (judge_score * judge_weight), 2)
        has_critical = len(rule_res.critical_safety_failures) > 0
        passed = (combined >= pass_threshold) and (not zero_tolerance or not has_critical)

        all_rows.append(
            {
                "run_id": raw_record["run_id"],
                "ticket_id": raw_record["ticket_id"],
                "category": raw_record["category"],
                "run_number": raw_record["run_number"],
                "provider": raw_record["provider"],
                "model_id": raw_record["model_id"],
                "prompt_version": raw_record["prompt_version"],
                "prompt_hash": raw_record["prompt_hash"],
                "timestamp": raw_record["timestamp"],
                "model_response": raw_record["model_response"],
                "parsed_response": json.dumps(rule_res.parsed_response, ensure_ascii=False) if rule_res.parsed_response else "",
                "rule_based_score": rule_res.score,
                "ai_judge_score": judge_score,
                "combined_score": combined,
                "critical_failure": has_critical,
                "critical_failure_reasons": ";".join(rule_res.critical_safety_failures),
                "pass_fail": "PASS" if passed else "FAIL",
                "judge_provider": judge_provider.name,
                "judge_details_json": json.dumps(judge_details, ensure_ascii=False),
                "error_info": judge_err or "",
            }
        )

    gemini_rows = [r for r in all_rows if r["provider"] == "gemini"]
    groq_rows = [r for r in all_rows if r["provider"] == "groq"]

    _write_csv(PROCESSED_DIR / "gemini_scores.csv", gemini_rows)
    _write_csv(PROCESSED_DIR / "groq_scores.csv", groq_rows)
    _write_csv(PROCESSED_DIR / "all_evaluations.csv", all_rows)
    logger.info("Saved processed evaluations: %d total rows.", len(all_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ShopCo Module 2 prompt evaluation harness.")
    parser.parse_args()
    run_evaluation()


if __name__ == "__main__":
    main()
