# IntentGuard — SQL Recovery When the Initial Query Is Wrong (PVLDB Vol. 20 Artifact)

This repository contains the frozen checker, per-query JSONL ledgers, and zero-API-key recomputation scripts for **IntentGuard**:
*IntentGuard: SQL Recovery When the Initial Query Is Wrong*.

## Frozen Checker Fingerprint & Zero-API-Key Reproducibility (`< 0.5s`)

The single frozen symbolic checker evaluated across Cohorts IV, VI, and VII is `scripts/intent_guard_v4.py`:

- **Exact SHA-256 (`scripts/intent_guard_v4.py`)**: `f5c4c64eea082d2aabe4ca6b1f3a7b6128422cf8687f021c7800eb7c8cbac49f` (`scripts/intent_guard_v3.py`: `6dc2cfc5d8814bdf852c115ddc031fe776634b8364922859cdc69c2c9ded1133`)

Run a single standard-library command to verify this exact SHA-256 against every committed JSONL record and deterministically recompute all Cohort IV, Cohort VI (including the `12` natural Turn-1 timeouts in `F4–F5` vs. `18` seeded correlated timeouts in `F1–F3`), and Orthogonal Shared-Contract Cohort VII tables:

```bash
python3 scripts/recompute_all_p12_tables.py
```

This regenerates `results/canonical_p12_paper_metrics.json` from:

- `results/p12_cohort4_unified_subsec_ledger.jsonl`: All `59` `gpt-4.1` and `42` `gpt-4.1-mini` natural Turn-1 timeout tasks across all `9` arms (`M1`–`M4`, `S0`, `M4p`, `M4a`, `Alrashed-RT`, `Alrashed-SE`) scored under the unified 4-instance counterfactual suite (`D0`, microsecond `23:59:59.500000` `D1`, `D2`, `D3`).
- `results/p12_cohort6_heldout_families_ledger.jsonl`: All `36` prospective blind tasks (`30` valid across `F1–F5` + `6` ambiguous `F6`) on untouched `Olist` and `Customer Banking` warehouses.
- `results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl`: All `48` orthogonal tasks (`4` families `G1–G4` x `{6 Natural Turn-1 Timeouts, 6 Seeded Correlated Timeouts}` = `12` tasks/family) across untouched `Olist`, `Customer Banking`, and `BIRD Financial` warehouses (`1.02M` PG16 rows, `Cap = 2`, `T_srv = 320ms, 4-instance D0-D3 counterfactual grading, archived shared_inputs & FROZEN_COHORT7_RECEIPT.json`), holding `(s_0, compiled contract I_q, neutral contract prompt, Call-2 candidate cand_1, 3-call & 15.0s budget)` strictly identical between `PromptOnly` (hard gate off) and `HardGate` (hard gate on).
- `results/cohort5_bird_nots_and_contract_audit.json`, `results/zeroshot_cohort3_master_summary.json`, `results/blind_abcd_master_summary.json`, `results/virgin_cohort2_master_summary.json`, and `results/systems_attribution_summary.json`: Per-cohort results for Cohorts I–III, Cohort V, `ContractSemantics-48`, `2x2` pooling latency, and PG16/MySQL storm isolation.
