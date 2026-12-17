#!python3
"""IntentGuard v4: Constraint-Admissible Runtime Scope & Multiplicity Verifier.

Extends `IntentGuard v3` with:
  1. PostgreSQL `DATE + INTERVAL '1 day'` / `- INTERVAL '1 second'` temporal expression normalization
     (preventing false blocks on idiomatic interval-arithmetic end-of-day bounds).
  2. Unauthorized `SUM(DISTINCT col)` / `AVG(DISTINCT col)` detection (preventing silent value-level
     deduplication when agents flatten 1:N joins and try to hide fanout via `SUM(DISTINCT subtotal)`!).
  3. Explicit epistemic status codes (`ADMISSIBLE_EXEC` / `BLOCK_DRIFT` / `CLARIFY_ABSTAIN`),
     clarifying that `ADMISSIBLE_EXEC` certifies satisfaction of checked structural scope and
     key-multiplicity constraints rather than universal bag equivalence.
"""
from __future__ import annotations

import glob
import re
import sys

for _sp in glob.glob("./.venv_eval/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.append(_sp)

import sqlglot
from sqlglot import exp

from intent_guard import SchemaMeta, _add_days, _col_name_low, _lit_str
from intent_guard_v2 import GroundedIntentContract, _literal_in_question, compile_grounded_intent
from intent_guard_v3 import _check_relational_multiplicity_v3, _extract_temporal_bounds_v3


def _normalize_pg_interval_bounds(sql_text: str) -> str:
    """Fold standard PG end-of-day idioms like `'2013-03-20'::date + INTERVAL '1 day' - INTERVAL '1 second'`
    into canonical `'2013-03-20 23:59:59'` or next-day ISO literals before AST interval extraction."""
    # Case A: `'YYYY-MM-DD'(::date)? + INTERVAL '1 day' - INTERVAL '1 second'` -> `'YYYY-MM-DD 23:59:59'`
    pat_eod = re.compile(
        r"(?:DATE\s*)?'(\d{4}-\d{2}-\d{2})'(?:::(?:date|timestamp))?\s*\+\s*INTERVAL\s*'1\s*day'\s*-\s*INTERVAL\s*'1\s*(?:second|sec)'",
        flags=re.I,
    )
    sql_text = pat_eod.sub(r"'\1 23:59:59'", sql_text)

    # Case B: `'YYYY-MM-DD'(::date)? + INTERVAL '1 day'` -> `'<next_day>'`
    pat_p1d = re.compile(
        r"(?:DATE\s*)?'(\d{4}-\d{2}-\d{2})'(?:::(?:date|timestamp))?\s*\+\s*INTERVAL\s*'1\s*day'",
        flags=re.I,
    )
    sql_text = pat_p1d.sub(lambda m: f"'{_add_days(m.group(1), 1)}'", sql_text)
    return sql_text


def verify_sql_v4(
    candidate_sql: str, contract: GroundedIntentContract, schema: SchemaMeta
) -> tuple[str, str, str]:
    """Return `('ADMISSIBLE_EXEC' | 'BLOCK_DRIFT' | 'CLARIFY_ABSTAIN', code, diagnostic)`."""
    if not contract.well_specified:
        return (
            "CLARIFY_ABSTAIN",
            "ambiguous_user_intent",
            f"Question scope is under-specified ({contract.ambiguity_reason}); abstaining rather than fabricating cutoffs.",
        )

    s_norm = _normalize_pg_interval_bounds(candidate_sql.strip().rstrip(";"))
    s_low = s_norm.lower()

    # Catch `SUM(DISTINCT col)` / `AVG(DISTINCT col)` silent value-collapsing bug unless question explicitly asks for distinct values
    if re.search(r"\b(?:sum|avg)\s*\(\s*distinct\b", s_low) and "distinct value" not in contract.question_text.lower():
        return (
            "BLOCK_DRIFT",
            "unauthorized_sum_avg_distinct",
            "`SUM(DISTINCT ...)` / `AVG(DISTINCT ...)` silently collapses distinct entities that share identical numeric values! "
            "Deduplicate by primary key (`sales_order_id` / `record_id` / `card_id`) in a `WITH` CTE first, then `SUM(col)`.",
        )

    # Delegate core structural, temporal, grounded-predicate, and 3-case multiplicity checks to v3
    dec, code, msg = _delegate_v3(s_norm, contract, schema)
    if dec == "EXECUTE":
        return ("ADMISSIBLE_EXEC", "admissible_under_checked_constraints", "Passed checked temporal, predicate, grain, and key-multiplicity constraints.")
    return (dec, code, msg)


def _delegate_v3(s_clean: str, contract: GroundedIntentContract, schema: SchemaMeta) -> tuple[str, str, str]:
    from intent_guard_v3 import verify_sql_v3
    return verify_sql_v3(s_clean, contract, schema)
