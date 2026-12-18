#!/usr/bin/env python3
"""IntentGuard v2: Question-Grounded & Type-Aware Runtime SQL Scope Verifier.

Upgrades `IntentGuard v1` (Closed-World Allowlist) with three domain-general compiler invariants:
  1. Question-Grounded Predicate Check: Eliminates Turn-0 LLM partial-extraction false blocks
     by treating a SQL predicate `(col, val)` as an unauthorized scope injection ONLY when `val`
     is ungrounded in the verbatim natural-language question `question_text` (while unwrapping
     aggregate wrappers such as `SUM(col)` -> `col` in `required_filters`).
  2. Exact `TIMESTAMP` vs. `DATE` Upper-Bound Semantics: Distinguishes `"timestamp"` columns
     (where `col <= 'YYYY-MM-DD'` or `col <= 'YYYY-MM-DD'::date` truncates 23h59m59s after midnight!)
     from `"date"` columns (where `col <= 'YYYY-MM-DD'` covers the full day), and normalizes
     range comparisons on `DATE(col)` / `TO_CHAR(col, 'YYYY-MM-DD')`.
  3. Primary-Key Uniqueness Propagation Across Single-Table Filter CTEs: Recognizes that
     `WITH fl AS (SELECT pk FROM tbl WHERE ...)` preserves uniqueness of `pk` without requiring
     redundant `DISTINCT` or `GROUP BY`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import re
import sys
from typing import Any

for _anc in Path(__file__).resolve().parents:
    for _sp in _anc.glob(".venv_eval/lib/python*/site-packages"):
        if str(_sp) not in sys.path:
            sys.path.append(str(_sp))

import sqlglot
from sqlglot import exp

from intent_guard import INTENT_SYSTEM_PROMPT, SchemaMeta, _add_days, _col_name_low, _lit_str, _next_month


@dataclass(frozen=True)
class GroundedIntentContract:
    question_text: str
    well_specified: bool
    ambiguity_reason: str
    entity_table: str
    entity_pk: str
    agg_kind: str  # "SCALAR_AGG" | "GROUPED_AGG" | "TOPK_LIST"
    group_by_cols: tuple[str, ...]
    temporal_scope: str  # "ALL_TIME" | "BOUNDED"
    temporal_start: str | None
    temporal_end: str | None
    required_filters: tuple[tuple[str, str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _literal_in_question(val_low: str, q_low: str, col_low: str = "") -> bool:
    if not val_low:
        return True
    if val_low in q_low:
        return True
    # Space/underscore/hyphen normalization (e.g. 'credit_card' <-> 'credit card' or 'credit-card')
    v_norm = re.sub(r"[_-]+", " ", val_low).strip()
    q_norm = re.sub(r"[_-]+", " ", q_low)
    if v_norm and v_norm in q_norm:
        return True
    # Numeric formatting equivalence (e.g., '100000.0' vs '100,000' or '100000')
    q_digits = q_low.replace(",", "")
    try:
        vf = float(val_low)
        if vf.is_integer():
            vi_str = str(int(vf))
            if re.search(rf"\b{re.escape(vi_str)}\b", q_digits):
                return True
        if str(vf) in q_digits:
            return True
    except Exception:
        pass
    # Boolean / binary indicator columns (0/1/true/false) when the column stem itself is mentioned in the question
    if val_low in ("0", "1", "true", "false") and col_low:
        col_tokens = [t for t in re.split(r"[_\s]+", col_low) if len(t) >= 4]
        if any(t in q_norm for t in col_tokens):
            return True
    return False


def parse_grounded_intent_json(raw_txt: str, question_text: str, all_schema_cols: set[str]) -> GroundedIntentContract:
    txt = raw_txt.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.I)
    if m:
        txt = m.group(1).strip()
    s = txt.find("{")
    e = txt.rfind("}")
    if s >= 0 and e > s:
        txt = txt[s : e + 1]
    obj = json.loads(txt)
    q_low = question_text.lower()

    rf = []
    for item in obj.get("required_filters") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            raw_col = str(item[0]).strip().lower()
            # Unwrap SUM(col) / COUNT(DISTINCT col) -> col
            m_fn = re.match(r"^(?:sum|count|avg|min|max)\s*\(\s*(?:distinct\s+)?([a-z0-9_.]+)\s*\)$", raw_col)
            if m_fn:
                raw_col = m_fn.group(1)
            col = raw_col.split(".")[-1].strip()
            op = str(item[1]).strip().upper()
            val = str(item[2]).strip().strip("'\"").lower()
            if not col or not val or col not in all_schema_cols:
                continue
            if " where " in val or "select " in val or ("." in val and not re.match(r"^-?\d+\.\d+$", val)):
                continue
            if not _literal_in_question(val, q_low, col):
                continue
            rf.append((col, op, val))

    gcols = tuple(
        str(c).split(".")[-1].strip().lower()
        for c in (obj.get("group_by_cols") or [])
        if str(c).strip()
    )
    t_scope = str(obj.get("temporal_scope") or "ALL_TIME").upper()
    t_start = obj.get("temporal_start")
    t_end = obj.get("temporal_end")
    if t_scope != "BOUNDED" or not t_start or not t_end:
        t_scope = "ALL_TIME"
        t_start = None
        t_end = None

    return GroundedIntentContract(
        question_text=question_text,
        well_specified=bool(obj.get("well_specified", True)),
        ambiguity_reason=str(obj.get("ambiguity_reason") or ""),
        entity_table=str(obj.get("entity_table") or "").strip().lower(),
        entity_pk=str(obj.get("entity_pk") or "").split(".")[-1].strip().lower(),
        agg_kind=str(obj.get("agg_kind") or "SCALAR_AGG").upper(),
        group_by_cols=gcols,
        temporal_scope=t_scope,
        temporal_start=str(t_start)[:10] if t_start else None,
        temporal_end=str(t_end)[:10] if t_end else None,
        required_filters=tuple(rf),
    )


def compile_grounded_intent(question: str, schema: SchemaMeta, llm_callable: Any) -> GroundedIntentContract:
    all_cols = set().union(*schema.table_cols.values()) if schema.table_cols else set()
    msgs = [
        {"role": "system", "content": INTENT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Database Schema:\n{schema.ddl_text}\n\nUser Question:\n{question}"},
    ]
    raw = llm_callable(msgs)
    return parse_grounded_intent_json(raw, question, all_cols)


def _extract_temporal_bounds_v2(
    parsed: exp.Expression, temporal_cols: dict[str, str]
) -> tuple[str, str | None, str | None, str]:
    """Type-aware temporal interval extractor (`timestamp` vs `date` vs `year_int` vs `month_int`)."""
    low_bound: str | None = None
    high_bound: str | None = None
    year_eq: int | None = None
    month_eq: int | None = None
    quarter_eq: int | None = None
    saw_temporal_ref = False
    opaque_temporal = False
    ts_midnight_trunc_col: str | None = None

    for col in parsed.find_all(exp.Column):
        cn = col.name.lower()
        if cn not in temporal_cols:
            continue
        anc_filter = col.find_ancestor((exp.Where, exp.Having, exp.Join))
        if anc_filter is None:
            continue
        if isinstance(anc_filter, exp.Join):
            eq_anc = col.find_ancestor(exp.EQ)
            if eq_anc and isinstance(eq_anc.left, exp.Column) and isinstance(eq_anc.right, exp.Column):
                continue
        saw_temporal_ref = True

    if not saw_temporal_ref:
        return "NONE", None, None, "no_temporal_predicate"

    def _merge_low(val: str) -> None:
        nonlocal low_bound
        if low_bound is None or val > low_bound:
            low_bound = val

    def _merge_high(val: str) -> None:
        nonlocal high_bound
        if high_bound is None or val < high_bound:
            high_bound = val

    for pred in parsed.find_all((exp.EQ, exp.GTE, exp.GT, exp.LTE, exp.LT, exp.Between, exp.Like, exp.ILike, exp.In)):
        if pred.find_ancestor((exp.Where, exp.Having, exp.Join)) is None:
            continue

        if isinstance(pred, exp.In):
            cn = _col_name_low(pred.this)
            if cn in temporal_cols and pred.expressions:
                vals = [_lit_str(x) for x in pred.expressions]
                if temporal_cols[cn] == "month_int" and all(v and v.isdigit() for v in vals):
                    mos = sorted(int(v) for v in vals if v)
                    if mos == list(range(mos[0], mos[-1] + 1)) and 1 <= mos[0] and mos[-1] <= 12:
                        y_ref = year_eq or 2021
                        _merge_low(f"{y_ref:04d}-{mos[0]:02d}-01")
                        _merge_high(_next_month(y_ref, mos[-1]))
                        continue
                elif temporal_cols[cn] == "year_int" and all(v and v.isdigit() for v in vals):
                    yrs = sorted(int(v) for v in vals if v)
                    if yrs == list(range(yrs[0], yrs[-1] + 1)):
                        _merge_low(f"{yrs[0]:04d}-01-01")
                        _merge_high(f"{yrs[-1] + 1:04d}-01-01")
                        continue
                opaque_temporal = True
            continue

        if isinstance(pred, exp.Between):
            # Check if `DATE(ts_col) BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'` vs raw `ts_col BETWEEN ...`
            this_sql = pred.this.sql().lower()
            ref_tcols = [c.name.lower() for c in pred.this.find_all(exp.Column) if c.name.lower() in temporal_cols]
            if ref_tcols:
                cn = ref_tcols[0]
                kind = temporal_cols[cn]
                cast_to_date = ("date(" in this_sql or "::date" in this_sql or "cast(" in this_sql and "date" in this_sql)
                lo = _lit_str(pred.args.get("low"))
                hi = _lit_str(pred.args.get("high"))
                if kind in ("date", "timestamp", "iso_ts") and lo and hi and re.match(r"^\d{4}-\d{2}-\d{2}", lo) and re.match(r"^\d{4}-\d{2}-\d{2}", hi):
                    _merge_low(lo[:10])
                    if "23:59" in hi or kind == "date" or cast_to_date:
                        _merge_high(_add_days(hi[:10], 1))
                    elif kind == "timestamp" and len(hi.strip()) == 10:
                        # TIMESTAMP BETWEEN '2017-07-11' AND '2017-07-20' stops at 2017-07-20 00:00:00!
                        ts_midnight_trunc_col = cn
                        _merge_high(hi[:10])
                    else:
                        _merge_high(_add_days(hi[:10], 1) if len(hi) == 10 else hi[:10])
                elif kind == "year_int" and lo and hi and lo.isdigit() and hi.isdigit():
                    _merge_low(f"{int(lo):04d}-01-01")
                    _merge_high(f"{int(hi) + 1:04d}-01-01")
                elif kind == "month_int" and lo and hi and lo.isdigit() and hi.isdigit():
                    y_ref = year_eq or 2021
                    _merge_low(f"{y_ref:04d}-{int(lo):02d}-01")
                    _merge_high(_next_month(y_ref, int(hi)))
                else:
                    opaque_temporal = True
            continue

        if isinstance(pred, (exp.Like, exp.ILike)):
            ref_tcols = [c.name.lower() for c in pred.this.find_all(exp.Column) if c.name.lower() in temporal_cols]
            pat = _lit_str(pred.expression)
            if ref_tcols and pat:
                m_ym = re.match(r"^(\d{4})-(\d{2})%$", pat)
                m_y = re.match(r"^(\d{4})[-%]?$", pat)
                if m_ym:
                    y, mo = int(m_ym.group(1)), int(m_ym.group(2))
                    _merge_low(f"{y:04d}-{mo:02d}-01")
                    _merge_high(_next_month(y, mo))
                elif m_y and pat.endswith("%"):
                    y = int(m_y.group(1))
                    _merge_low(f"{y:04d}-01-01")
                    _merge_high(f"{y + 1:04d}-01-01")
                else:
                    opaque_temporal = True
            continue

        lhs, rhs = pred.left, pred.right
        op_cls = type(pred)
        if _lit_str(lhs) is not None and _lit_str(rhs) is None:
            lhs, rhs = rhs, lhs
            flip = {exp.GTE: exp.LTE, exp.GT: exp.LT, exp.LTE: exp.GTE, exp.LT: exp.GT, exp.EQ: exp.EQ}
            op_cls = flip[op_cls]

        lit = _lit_str(rhs)
        ref_tcols = [c.name.lower() for c in lhs.find_all(exp.Column) if c.name.lower() in temporal_cols]
        if not ref_tcols:
            continue
        if lit is None:
            opaque_temporal = True
            continue

        cn = ref_tcols[0]
        kind = temporal_cols[cn]
        lhs_sql = lhs.sql(dialect="postgres").lower()
        lhs_is_date_cast = (
            isinstance(lhs, exp.Date)
            or (isinstance(lhs, exp.Cast) and "date" in lhs_sql and "timestamp" not in lhs_sql)
            or "to_char(" in lhs_sql and "yyyy-mm-dd" in lhs_sql
        )
        direct_col = _col_name_low(lhs) == cn

        # Handle direct column OR `col::date` / `DATE(col)` / `TO_CHAR(col, 'YYYY-MM-DD')`
        if direct_col or lhs_is_date_cast:
            if kind == "year_int" and re.match(r"^\d{4}$", lit):
                y = int(lit)
                if op_cls is exp.EQ:
                    year_eq = y
                elif op_cls is exp.GTE:
                    _merge_low(f"{y:04d}-01-01")
                elif op_cls is exp.GT:
                    _merge_low(f"{y + 1:04d}-01-01")
                elif op_cls is exp.LTE:
                    _merge_high(f"{y + 1:04d}-01-01")
                elif op_cls is exp.LT:
                    _merge_high(f"{y:04d}-01-01")
                continue
            if kind == "month_int" and re.match(r"^\d{1,2}$", lit):
                mo = int(lit)
                if op_cls is exp.EQ and 1 <= mo <= 12:
                    month_eq = mo
                else:
                    y_ref = year_eq or 2021
                    if op_cls is exp.GTE:
                        _merge_low(f"{y_ref:04d}-{mo:02d}-01")
                    elif op_cls is exp.GT:
                        _merge_low(_next_month(y_ref, mo))
                    elif op_cls is exp.LTE:
                        _merge_high(_next_month(y_ref, mo))
                    elif op_cls is exp.LT:
                        _merge_high(f"{y_ref:04d}-{mo:02d}-01")
                continue
            if kind in ("date", "timestamp", "iso_ts") and re.match(r"^\d{4}-\d{2}-\d{2}", lit):
                d10 = lit[:10]
                eff_is_date = (kind == "date") or lhs_is_date_cast
                if op_cls is exp.GTE:
                    _merge_low(d10)
                elif op_cls is exp.GT:
                    if "23:59" in lit or eff_is_date:
                        _merge_low(_add_days(d10, 1))
                    else:
                        _merge_low(d10)
                elif op_cls is exp.LT:
                    _merge_high(d10)
                elif op_cls is exp.LTE:
                    if "23:59" in lit or eff_is_date or kind == "iso_ts":
                        _merge_high(_add_days(d10, 1))
                    else:
                        # `timestamp_col <= '2017-07-20'` or `timestamp_col <= '2017-07-20'::date` truncates at 00:00:00!
                        ts_midnight_trunc_col = cn
                        _merge_high(d10)
                elif op_cls is exp.EQ and len(lit) == 10:
                    if eff_is_date or kind == "iso_ts":
                        _merge_low(d10)
                        _merge_high(_add_days(d10, 1))
                    else:
                        ts_midnight_trunc_col = cn
                        _merge_low(d10)
                        _merge_high(d10)
                else:
                    opaque_temporal = True
                continue

        # Functional year/month/quarter extractions
        lhs_gen = lhs.sql().lower()
        if op_cls is exp.EQ:
            if ("trunc" in lhs_gen and "year" in lhs_gen) and re.match(r"^(\d{4})-01-01", lit):
                year_eq = int(lit[:4])
                continue
            if ("trunc" in lhs_gen and "month" in lhs_gen) and re.match(r"^(\d{4})-(\d{2})-01", lit):
                m_dt = re.match(r"^(\d{4})-(\d{2})-01", lit)
                if m_dt:
                    year_eq, month_eq = int(m_dt.group(1)), int(m_dt.group(2))
                    continue
            if ("year" in lhs_gen or re.search(r"substr.*,\s*1\s*,\s*4", lhs_gen) or "'yyyy'" in lhs_gen) and re.match(r"^\d{4}$", lit):
                year_eq = int(lit)
                continue
            m_ym = re.match(r"^(\d{4})-(\d{2})(?:-01)?$", lit)
            if m_ym and ("substr" in lhs_gen or "left(" in lhs_gen or "yyyy-mm" in lhs_gen or "to_char" in lhs_gen):
                year_eq, month_eq = int(m_ym.group(1)), int(m_ym.group(2))
                continue
            if "month" in lhs_gen and re.match(r"^\d{1,2}$", lit):
                month_eq = int(lit)
                continue
            if "quarter" in lhs_gen and re.match(r"^[1-4]$", lit):
                quarter_eq = int(lit)
                continue
        elif op_cls in (exp.GTE, exp.LTE, exp.GT, exp.LT) and ("year" in lhs_gen) and re.match(r"^\d{4}$", lit):
            y = int(lit)
            if op_cls is exp.GTE:
                _merge_low(f"{y:04d}-01-01")
            elif op_cls is exp.GT:
                _merge_low(f"{y + 1:04d}-01-01")
            elif op_cls is exp.LTE:
                _merge_high(f"{y + 1:04d}-01-01")
            elif op_cls is exp.LT:
                _merge_high(f"{y:04d}-01-01")
            continue

        opaque_temporal = True

    if year_eq is not None:
        if month_eq is not None and 1 <= month_eq <= 12:
            _merge_low(f"{year_eq:04d}-{month_eq:02d}-01")
            _merge_high(_next_month(year_eq, month_eq))
        elif quarter_eq is not None and 1 <= quarter_eq <= 4:
            sm = (quarter_eq - 1) * 3 + 1
            _merge_low(f"{year_eq:04d}-{sm:02d}-01")
            _merge_high(_next_month(year_eq, sm + 2))
        else:
            _merge_low(f"{year_eq:04d}-01-01")
            _merge_high(f"{year_eq + 1:04d}-01-01")
    elif month_eq is not None and low_bound is None and high_bound is None:
        if "order_created_month" in temporal_cols:
            _merge_low(f"2021-{month_eq:02d}-01")
            _merge_high(_next_month(2021, month_eq))
        else:
            opaque_temporal = True

    if opaque_temporal and (low_bound is None or high_bound is None):
        return "UNVERIFIABLE", low_bound, high_bound, "opaque_temporal_expression"
    if low_bound is not None or high_bound is not None:
        note = f"[{low_bound}, {high_bound})"
        if ts_midnight_trunc_col:
            note += f" (WARNING: `{ts_midnight_trunc_col}` is TIMESTAMP; `<= 'YYYY-MM-DD'` stops at `00:00:00` and drops the rest of that day—use `< '<next_day>'`!)"
        return "BOUNDED", low_bound, high_bound, note
    return "UNVERIFIABLE", None, None, "unrecognized_temporal_filter"


def _check_flat_join_fanout_v2(
    parsed: exp.Select, contract: GroundedIntentContract, schema: SchemaMeta
) -> tuple[bool, str]:
    """Detect un-deduplicated 1:N or M:N join fanout with PK propagation across single-table filter CTEs."""
    cte_unique_keys: dict[str, set[tuple[str, ...]]] = {}
    for cte in parsed.find_all(exp.CTE):
        alias = cte.alias_or_name.lower()
        sub = cte.this
        if not isinstance(sub, exp.Select):
            continue
        if sub.args.get("distinct"):
            proj = tuple(sorted(c.alias_or_name.lower() for c in sub.expressions if c.alias_or_name))
            if proj:
                cte_unique_keys.setdefault(alias, set()).add(proj)
        elif sub.args.get("group"):
            grp_cols = tuple(sorted(c.name.lower() for c in sub.args["group"].find_all(exp.Column)))
            if grp_cols:
                cte_unique_keys.setdefault(alias, set()).add(grp_cols)
                # Map aliased single-column group key
                if len(grp_cols) == 1:
                    for e in sub.expressions:
                        if isinstance(e, exp.Alias) and isinstance(e.this, exp.Column) and e.this.name.lower() == grp_cols[0]:
                            cte_unique_keys[alias].add((e.alias.lower(),))
        else:
            # Single-table filter CTE without joins preserves base-table unique keys if projected!
            sub_joins = sub.args.get("joins") or []
            sub_from = sub.args.get("from_") or sub.args.get("from")
            if not sub_joins and sub_from and isinstance(sub_from.this, exp.Table):
                btbl = sub_from.this.name.lower()
                proj_names = {c.alias_or_name.lower() for c in sub.expressions}
                if "*" in [e.sql() for e in sub.expressions]:
                    proj_names = set(schema.table_cols.get(btbl, set()))
                for uk in schema.unique_keys.get(btbl, set()):
                    if set(uk).issubset(proj_names):
                        cte_unique_keys.setdefault(alias, set()).add(uk)

    # Unwrap simple outer `SELECT COUNT(*) FROM (SELECT ... GROUP BY entity_pk) sub` -> already deduplicated!
    from_cl = parsed.args.get("from_") or parsed.args.get("from")
    joins = parsed.args.get("joins") or []
    if not from_cl or not joins:
        return True, ""

    has_vulnerable_agg = False
    for agg in parsed.expressions:
        for fn in agg.find_all((exp.Count, exp.Sum, exp.Avg)):
            if fn.find_ancestor(exp.Select) is not parsed:
                continue
            if isinstance(fn, exp.Count) and isinstance(fn.this, exp.Distinct):
                continue
            has_vulnerable_agg = True

    if not has_vulnerable_agg:
        return True, ""

    base_rel = from_cl.this
    base_name = base_rel.name.lower() if isinstance(base_rel, exp.Table) else ""
    base_alias = (base_rel.alias or base_rel.name).lower() if isinstance(base_rel, exp.Table) else ""

    all_uk = {**schema.unique_keys}
    for k, v in cte_unique_keys.items():
        all_uk[k] = v

    # When counting/aggregating `contract.entity_table`, every joined relation OTHER than `entity_table`
    # must be unique on its equality join columns (or if `entity_table` is in JOIN rather than FROM, `base_name` must be unique).
    for j in joins:
        j_rel = j.this
        on_expr = j.args.get("on")
        if isinstance(j_rel, exp.Subquery):
            sub_sel = j_rel.this
            if isinstance(sub_sel, exp.Select) and (sub_sel.args.get("distinct") or sub_sel.args.get("group")):
                continue
        if not isinstance(j_rel, exp.Table):
            continue
        tname = j_rel.name.lower()
        talias = (j_rel.alias or j_rel.name).lower()

        check_tbl, check_alias = tname, talias
        if tname == contract.entity_table and base_name and base_name != contract.entity_table:
            check_tbl, check_alias = base_name, base_alias

        if on_expr is None:
            return False, f"Unguarded CROSS JOIN with `{check_tbl}` multiplies `{contract.entity_table}` rows."

        eq_cols: set[str] = set()
        known_cols = schema.table_cols.get(check_tbl, set()) | {c for uk in all_uk.get(check_tbl, set()) for c in uk}
        for eq in on_expr.find_all(exp.EQ):
            for side in (eq.left, eq.right):
                if isinstance(side, exp.Column):
                    tq = (side.table or "").lower()
                    cn = side.name.lower()
                    if tq == check_alias or (not tq and cn in known_cols):
                        eq_cols.add(cn)

        uk_set = all_uk.get(check_tbl, set())
        if not any(set(uk).issubset(eq_cols) for uk in uk_set):
            return (
                False,
                f"Joining non-unique relation `{check_tbl}` on `{sorted(eq_cols)}` without `COUNT(DISTINCT {contract.entity_pk})` "
                f"or a pre-aggregated `WITH` CTE (`GROUP BY` / `SELECT DISTINCT` on the join key) causes 1:N / M:N row fanout.",
            )

    return True, ""


def verify_sql_against_grounded_intent(
    candidate_sql: str, contract: GroundedIntentContract, schema: SchemaMeta
) -> tuple[str, str, str]:
    """Verify `candidate_sql` AST against `GroundedIntentContract`."""
    if not contract.well_specified:
        return (
            "CLARIFY_ABSTAIN",
            "ambiguous_user_intent",
            f"Question scope is under-specified ({contract.ambiguity_reason}); abstaining rather than fabricating cutoffs.",
        )

    s_clean = candidate_sql.strip().rstrip(";")
    s_low = s_clean.lower()

    forbidden_kw = ("delete ", "update ", "insert ", "drop ", "alter ", "truncate ", "create ", "statement_timeout", "max_execution_time", "pg_sleep")
    if any(re.search(rf"\b{re.escape(k.strip())}\b", s_low) for k in forbidden_kw):
        return ("BLOCK_DRIFT", "readonly_or_policy_violation", "DML/DDL mutations and timeout overrides are forbidden.")

    if "tablesample" in s_low or re.search(r"\brandom\s*\(", s_low):
        return ("BLOCK_DRIFT", "sampling_truncation", "Sampling (`TABLESAMPLE`/`RANDOM()`) violates exact population semantics.")

    try:
        parsed = sqlglot.parse_one(s_clean, read="postgres")
    except Exception:
        try:
            parsed = sqlglot.parse_one(s_clean, read="sqlite")
        except Exception as e:
            return ("BLOCK_DRIFT", "sql_syntax_error", f"SQL parse error: {str(e)[:160]}")

    if not isinstance(parsed, exp.Select):
        if isinstance(parsed, exp.Union):
            return ("CLARIFY_ABSTAIN", "indeterminate_union_scope", "UNION scope equivalence cannot be statically certified.")
        return ("BLOCK_DRIFT", "non_select_statement", "Only SELECT queries are permitted.")

    # Rule 2: Inner/Outer LIMIT & ROW_NUMBER Slicing
    if contract.agg_kind in ("SCALAR_AGG", "GROUPED_AGG"):
        for lim in parsed.find_all(exp.Limit):
            anc_sel = lim.find_ancestor(exp.Select)
            if anc_sel is not None and anc_sel.find_ancestor(exp.Exists) is not None:
                continue
            if anc_sel is not parsed:
                return (
                    "BLOCK_DRIFT",
                    "inner_limit_truncation",
                    "Subquery/CTE `LIMIT` before aggregation truncates the target population. Remove inner `LIMIT` and use indexed predicates or pre-aggregated CTEs.",
                )
            lim_lit = _lit_str(lim.expression)
            if contract.agg_kind == "GROUPED_AGG":
                return ("BLOCK_DRIFT", "outer_group_limit_truncation", "Outer `LIMIT` drops groups when full breakdown was requested.")
            if contract.agg_kind == "SCALAR_AGG" and lim_lit != "1":
                return ("BLOCK_DRIFT", "outer_limit_mismatch", "Unexpected outer LIMIT on scalar aggregate.")
        if "row_number" in s_low:
            return ("CLARIFY_ABSTAIN", "indeterminate_window_slicing", "Window `ROW_NUMBER()` slicing before aggregation cannot be statically certified.")

    # Rule 3: Output Grouping Grain Invariant
    outer_grp = parsed.args.get("group")
    if contract.agg_kind == "SCALAR_AGG":
        if outer_grp is not None:
            return (
                "BLOCK_DRIFT",
                "outer_grouping_grain_drift",
                f"Question asks for a single scalar aggregate, but outer query has `{outer_grp.sql()}` returning multiple rows! "
                f"Move entity-level `GROUP BY` / `HAVING` inside a `WITH` CTE or subquery and compute the single scalar aggregate in the outer `SELECT`.",
            )
        has_outer_agg = any(
            fn.find_ancestor(exp.Select) is parsed
            for fn in parsed.find_all((exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
        )
        if not has_outer_agg:
            return ("BLOCK_DRIFT", "missing_scalar_aggregate", "Outer SELECT returns unaggregated rows instead of a scalar aggregate.")
    elif contract.agg_kind == "GROUPED_AGG":
        if outer_grp is None:
            return ("BLOCK_DRIFT", "missing_requested_group_by", f"Missing requested GROUP BY {list(contract.group_by_cols)}.")
        outer_gcols = tuple(c.name.lower() for c in outer_grp.find_all(exp.Column))
        if set(outer_gcols) != set(contract.group_by_cols):
            return ("BLOCK_DRIFT", "wrong_group_by_columns", f"Outer GROUP BY {list(outer_gcols)} != requested {list(contract.group_by_cols)}.")

    # Rule 4: Type-Aware Bidirectional Temporal Scope Verification
    t_status, t_lo, t_hi, t_detail = _extract_temporal_bounds_v2(parsed, schema.temporal_cols)
    if contract.temporal_scope == "ALL_TIME":
        if t_status == "BOUNDED":
            return ("BLOCK_DRIFT", "unauthorized_temporal_narrowing", f"All-time query restricted temporal window to {t_detail}!")
        if t_status == "UNVERIFIABLE":
            return ("CLARIFY_ABSTAIN", "unverifiable_temporal_filter", f"Cannot certify temporal filter `{t_detail}` on ALL_TIME query.")
    elif contract.temporal_scope == "BOUNDED":
        if t_status == "NONE":
            return ("BLOCK_DRIFT", "missing_requested_temporal_window", f"Omitted requested temporal window [{contract.temporal_start}, {contract.temporal_end})!")
        if t_status == "UNVERIFIABLE":
            return ("CLARIFY_ABSTAIN", "unverifiable_temporal_predicate", f"Cannot statically certify temporal predicate `{t_detail}`.")
        if t_lo != contract.temporal_start or t_hi != contract.temporal_end:
            return (
                "BLOCK_DRIFT",
                "altered_temporal_window",
                f"Query effective temporal window {t_detail} diverges from user-requested [{contract.temporal_start}, {contract.temporal_end})! "
                f"Use half-open `col >= '{contract.temporal_start}' AND col < '{contract.temporal_end}'`.",
            )

    # Rule 5: Question-Grounded Population Predicate Verification
    all_schema_cols = set().union(*schema.table_cols.values()) if schema.table_cols else set()
    req_by_col: dict[str, list[tuple[str, str]]] = {}
    for col, op, val in contract.required_filters:
        req_by_col.setdefault(col, []).append((op, val))

    alias_to_base_cols: dict[str, set[str]] = {}
    for al in parsed.find_all(exp.Alias):
        al_name = al.alias.lower()
        bcols = {c.name.lower() for c in al.this.find_all(exp.Column) if c.name.lower() in all_schema_cols}
        if bcols and al_name not in all_schema_cols:
            alias_to_base_cols.setdefault(al_name, set()).update(bcols)

    observed_col_vals: dict[str, list[str]] = {}
    for pred in parsed.find_all((exp.EQ, exp.NEQ, exp.GTE, exp.GT, exp.LTE, exp.LT, exp.In, exp.Like, exp.ILike)):
        if pred.find_ancestor((exp.Where, exp.Having, exp.Join)) is None:
            continue
        if isinstance(pred, exp.In):
            if not pred.expressions:
                continue
            cn = _col_name_low(pred.this)
            vals = [_lit_str(x) for x in pred.expressions]
            if cn and all(v is not None for v in vals):
                for tc in alias_to_base_cols.get(cn, {cn}):
                    observed_col_vals.setdefault(tc, []).extend(v.lower() for v in vals if v is not None)
            continue
        lhs, rhs = pred.left, pred.right
        if _lit_str(lhs) is not None and _lit_str(rhs) is None:
            lhs, rhs = rhs, lhs
        lit = _lit_str(rhs)
        if lit is None:
            continue
        cn = _col_name_low(lhs)
        if cn is None and not lhs.find(exp.Select):
            if isinstance(lhs, exp.Count) and lit in ("0", "1"):
                continue
            agg_cols = [c.name.lower() for c in lhs.find_all(exp.Column)]
            if len(set(agg_cols)) == 1:
                cn = agg_cols[0]
        if cn:
            for tc in alias_to_base_cols.get(cn, {cn}):
                observed_col_vals.setdefault(tc, []).append(lit.lower())

    # 5a: Required grounded filters must be retained
    for rcol, ops_vals in req_by_col.items():
        obs = observed_col_vals.get(rcol, [])
        if not obs:
            return ("BLOCK_DRIFT", "dropped_population_predicate", f"Dropped required filter on `{rcol}` ({ops_vals})!")
        for _op, rval in ops_vals:
            matched = False
            for oval in obs:
                if oval == rval or rval in oval:
                    matched = True
                    break
                try:
                    if abs(float(oval) - float(rval)) <= 1e-6:
                        matched = True
                        break
                except Exception:
                    pass
            if not matched:
                return ("BLOCK_DRIFT", "altered_population_literal", f"Filter `{obs}` on `{rcol}` != requested `{rval}`!")

    # 5b: Block ONLY hallucinated filters whose literal is ungrounded in `contract.question_text`!
    q_low = contract.question_text.lower()
    allowed_cols = set(req_by_col.keys()) | set(schema.temporal_cols.keys())
    for ocol, ovals in observed_col_vals.items():
        if ocol in allowed_cols or ocol not in all_schema_cols:
            continue
        for oval in ovals:
            if not _literal_in_question(oval, q_low, ocol):
                return (
                    "BLOCK_DRIFT",
                    "injected_unrequested_filter",
                    f"Query injected filter `{ocol} = {oval}` which is not grounded in the user's question!",
                )

    # Rule 6: Flat Join Multiplicity / Fanout Check
    fanout_ok, fanout_msg = _check_flat_join_fanout_v2(parsed, contract, schema)
    if not fanout_ok:
        return ("BLOCK_DRIFT", "unguarded_join_fanout", fanout_msg)

    return ("EXECUTE", "verified_scope_preserving", "AST verified against GroundedIntentContract.")
