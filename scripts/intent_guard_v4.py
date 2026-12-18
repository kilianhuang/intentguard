#!/usr/bin/env python3
"""IntentGuard v4 (Bottom-Up CTE Superkey & Precision-Aware Verifier):

Extends `IntentGuard v3` with:
  1. PostgreSQL `DATE + INTERVAL '1 day'` / `- INTERVAL '1 second'` temporal expression normalization
     across `DATE`, `TIMESTAMP(0)`, and microsecond `TIMESTAMP(6)`, plus bottom-up CTE/subquery superkey
     propagation across `SELECT DISTINCT`, `GROUP BY`, `1:1` / `N:1` lookup joins, and `USING` clauses.
  2. Unauthorized `SUM(DISTINCT col)` / `AVG(DISTINCT col)` detection (preventing silent value-level
     deduplication when agents flatten 1:N joins and try to hide fanout via `SUM(DISTINCT subtotal)`!).
  3. Explicit epistemic status codes (`ADMISSIBLE_EXEC` / `BLOCK_DRIFT` / `CLARIFY_ABSTAIN`),
     clarifying that `ADMISSIBLE_EXEC` certifies satisfaction of checked structural scope and
     key-multiplicity constraints rather than universal bag equivalence.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

for _anc in Path(__file__).resolve().parents:
    for _sp in _anc.glob(".venv_eval/lib/python*/site-packages"):
        if str(_sp) not in sys.path:
            sys.path.append(str(_sp))

import sqlglot
from sqlglot import exp

from intent_guard import SchemaMeta, _add_days, _col_name_low, _lit_str
from intent_guard_v2 import GroundedIntentContract, _literal_in_question, compile_grounded_intent
from intent_guard_v3 import _check_relational_multiplicity_v3, _extract_temporal_bounds_v3


def _normalize_pg_interval_bounds(sql_text: str, temporal_cols: dict[str, str] | None = None) -> str:
    """Fold standard PG interval idioms before AST interval extraction.
    CRITICAL PRECISION RULE (verified on microsecond `23:59:59.500000` counterexample):
      - `'YYYY-MM-DD'::date + INTERVAL '1 day'` -> exact half-open `< '<next_day>'` (valid for ALL precisions!).
      - `'YYYY-MM-DD' + INTERVAL '1 day' - INTERVAL '1 second'` is ONLY exact on `DATE` or `TIMESTAMP(0)`
        columns; on sub-second `TIMESTAMP` (`TIMESTAMP(6)` default in PostgreSQL), `- INTERVAL '1 second'`
        drops `(23:59:59.000000, 23:59:59.999999]` and MUST NOT be folded to an admissible full-day bound!"""
    has_subsec_ts = any(v == "timestamp" for v in (temporal_cols or {}).values())
    if not has_subsec_ts:
        pat_eod = re.compile(
            r"(?:DATE\s*)?'(\d{4}-\d{2}-\d{2})'(?:::(?:date|timestamp))?\s*\+\s*INTERVAL\s*'1\s*day'\s*-\s*INTERVAL\s*'1\s*(?:second|sec)'",
            flags=re.I,
        )
        sql_text = pat_eod.sub(r"'\1 23:59:59'", sql_text)

    # Exact half-open next-day addition `'YYYY-MM-DD'(::date)? + INTERVAL '1 day'` -> `'<next_day>'`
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

    raw_low = candidate_sql.strip().rstrip(";").lower()
    # Explicit sub-second `TIMESTAMP` `- INTERVAL '1 second'` truncation guard (`23:59:59.500000` counterexample!)
    if any(v == "timestamp" for v in (schema.temporal_cols or {}).values()) and re.search(
        r"-\s*interval\s*'1\s*(?:second|sec)'", raw_low
    ):
        return (
            "BLOCK_DRIFT",
            "subsecond_timestamp_minus_1s_truncation",
            "Subtracting `INTERVAL '1 second'` on microsecond `TIMESTAMP` drops events in `(23:59:59.000000, 23:59:59.999999]`; use strict half-open `< '<next_day>'` instead.",
        )

    s_norm = _normalize_pg_interval_bounds(candidate_sql.strip().rstrip(";"), schema.temporal_cols)
    s_low = s_norm.lower()

    # Catch `SUM(DISTINCT col)` / `AVG(DISTINCT col)` silent value-collapsing bug unless question explicitly asks for distinct values
    if re.search(r"\b(?:sum|avg)\s*\(\s*distinct\b", s_low) and "distinct value" not in contract.question_text.lower():
        return (
            "BLOCK_DRIFT",
            "unauthorized_sum_avg_distinct",
            "`SUM(DISTINCT ...)` / `AVG(DISTINCT ...)` silently collapses distinct entities that share identical numeric values! "
            "Deduplicate by primary key (`sales_order_id` / `record_id` / `card_id`) in a `WITH` CTE first, then `SUM(col)`.",
        )

    # Check scalar aggregate family mismatch (e.g., question explicitly specifies SUM/total vs COUNT)
    q_low = contract.question_text.lower()
    try:
        p_ast = sqlglot.parse_one(s_norm, read="postgres")
        outer_sel = p_ast if isinstance(p_ast, exp.Select) else next(p_ast.find_all(exp.Select), None)
        if isinstance(outer_sel, exp.Select) and contract.agg_kind == "SCALAR_AGG":
            outer_aggs = [a for a in outer_sel.find_all((exp.Sum, exp.Avg, exp.Count)) if a.find_ancestor(exp.Select) is outer_sel]
            if outer_aggs:
                has_sum = any(isinstance(a, exp.Sum) for a in outer_aggs)
                has_cnt = any(isinstance(a, exp.Count) for a in outer_aggs)
                if ("sum(" in q_low or "compute sum" in q_low) and has_cnt and not has_sum:
                    return ("BLOCK_DRIFT", "scalar_agg_family_mismatch", "Question specifies SUM(...) but outer SELECT emits COUNT(...) without SUM.")
                if ("count(" in q_low or "how many" in q_low or "number of" in q_low) and has_sum and not has_cnt and "sum(" not in q_low:
                    return ("BLOCK_DRIFT", "scalar_agg_family_mismatch", "Question specifies entity COUNT(...) but outer SELECT emits SUM(...).")
            # Block ungrounded boolean/flag equality filter on columns absent from both question and required_filters
            req_cols = {c.lower() for c, *_ in contract.required_filters}
            for eq in outer_sel.find_all(exp.EQ):
                if eq.find_ancestor(exp.Where) and isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Literal):
                    cn = eq.left.name.lower()
                    lv = str(eq.right.this)
                    if cn not in req_cols and cn not in q_low and cn not in (schema.temporal_cols or {}) and lv in {"0", "1"}:
                        return ("BLOCK_DRIFT", "ungrounded_flag_predicate", f"Added ungrounded filter `{cn} = {lv}` absent from user question.")
    except Exception:
        pass

    # Delegate core structural, temporal, grounded-predicate, and 3-case multiplicity checks to v3
    dec, code, msg = _delegate_v3(s_norm, contract, schema)
    if dec == "EXECUTE":
        return ("ADMISSIBLE_EXEC", "admissible_under_checked_constraints", "Passed checked temporal, predicate, grain, and key-multiplicity constraints.")
    return (dec, code, msg)


def _delegate_v3(s_clean: str, contract: GroundedIntentContract, schema: SchemaMeta) -> tuple[str, str, str]:
    from intent_guard_v3 import verify_sql_v3
    return verify_sql_v3(s_clean, contract, schema)
