# IntentGuard: Constraint-Admissible SQL Recovery Under Deadlines

Official reproducibility artifact for **PVLDB Vol. 20**: *Constraint-Admissible SQL Recovery Under Deadlines: Guarding Autonomous Agents Against Scope and Multiplicity Drift*.

## Contents
- `scripts/`: Sub-millisecond symbolic AST temporal/scope/multiplicity constraint verifier (`intent_guard_v4.py`), isolated PostgreSQL 16 & MySQL 8.4 container environments, natural zero-shot timeout recovery (`Cohort IV` & zero-`TIMESTAMP` `BIRD` `Cohort V` vs. `SQLens`), fast-path zero-shot evaluation, and six-regime OLTP resource attribution.
- `results/`: Pre-registration SHA-256 receipts and per-cohort evaluation summaries.

## Quick Start
```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key"
python3 scripts/run_natural_timeout_cohort4.py
python3 scripts/run_p12_cohort5_no_ts_and_contract_audit.py
python3 scripts/run_p12_systems_attribution.py
```
