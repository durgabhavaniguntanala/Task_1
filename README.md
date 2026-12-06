# ShopCo Module 2 — Prompt Evaluation Harness

An end-to-end Python evaluation harness comparing **Google Gemini** and **Groq** on a 30-ticket ShopCo customer-support and refund dataset, built directly on the principles of *Module 2 — Prompting & Context Engineering*.

## Project Structure

- `prompts/shopco_support_v1.txt` — Versioned 8-part Module 2 production prompt (`v1.0.0`)
- `dataset/test_tickets.json` — 30 reproducible test tickets across 6 categories
- `dataset/DATASET_DESIGN.md` — Dataset rationale and category breakdown
- `docs/MODULE2_CONCEPT_MAPPING.md` — Mapping of Module 2 concepts to code, tests, and metrics
- `config/evaluation_config.yaml` — Pre-run locked pass threshold (`80`) and weights (`70/30`)
- `src/providers/` — Official `google-genai` and `groq` SDK wrappers with bounded exponential backoff
- `src/graders/rule_based_grader.py` — Deterministic Python grader with zero-tolerance safety checks
- `src/graders/ai_judge.py` — Cross-provider AI Judge with fixed 100-point rubric
- `src/evaluation/run_evaluation.py` — 180-run (30 × 3 × 2) evaluation engine with safe resume
- `src/evaluation/judge_validation.py` — 25-sample blind human validation CLI and agreement metrics
- `src/evaluation/metrics.py` — Performance, consistency, error analysis, and Matplotlib charts
- `src/evaluation/report_generator.py` — Generates `results/evaluation_report.md`
- `tests/` — Unit tests (`pytest`)

## Setup

1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Configure `.env` from `.env.example`:
   ```bash
   cp .env.example .env
   # Fill in GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL
   ```
3. Run unit tests:
   ```bash
   python -m pytest -v
   ```
4. Run full 180-run evaluation:
   ```bash
   python -m src.evaluation.run_evaluation
   python -m src.evaluation.metrics
   python -m src.evaluation.judge_validation --sample
   python -m src.evaluation.report_generator
   ```
5. Complete mandatory human validation of the 25 blind samples:
   ```bash
   python -m src.evaluation.judge_validation --mark
   python -m src.evaluation.judge_validation --analyze
   python -m src.evaluation.report_generator
   ```
