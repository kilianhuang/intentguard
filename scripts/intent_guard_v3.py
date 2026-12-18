#!/usr/bin/env python3
"""IntentGuard v3: Exact 3-Case Relational Multiplicity Algebra + Grounded Type-Aware Scope Verifier.

Completes `IntentGuard` with:
  1. Exact 3-Case Relational Join-Multiplicity Algebra (`|M| = 0, 1, >=2` non-unique joined relations):
     - `|M| = 0` (all joins are N:1 / 1:1 on unique keys): safe for all aggregates.
     - `|M| = 1` (single 1:N child relation `C`): `SUM(C.col)` / `AVG(C.col)` is exact at grain `C`,
       whereas `SUM(parent.col)` / `AVG(parent.col)` or `COUNT(*)` when `entity_table != C` is blocked
       as 1:N chasm fanout!
     - `|M| >= 2` (1:N x 1:N sibling chasm across two or more non-unique relations): blocks ALL
       non-DISTINCT `COUNT(*)`, `SUM`, and `AVG` aggregates!
  2. Exact AST `Cast` target-type inspection (`lhs.to.sql() == 'DATE'`) so `EXTRACT(YEAR FROM some_date)::int = Y`
     cleanly intersects `[Y-01-01, (Y+1)-01-01)` with sub-year half-open ranges `[t0, t1)`.
  3. Question-Grounded Predicate Check & Exact `TIMESTAMP` vs `DATE` Midnight-Truncation Detection.
"""
from __future__ import annotations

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

from intent_guard import SchemaMeta, _add_days, _col_name_low, _lit_str, _next_month
from intent_guard_v2 import (
    GroundedIntentContract,
    _literal_in_question,
    compile_grounded_intent,
    parse_grounded_intent_json,
)


def _extract_temporal_bounds_v3(
    parsed: exp.Expression, temporal_cols: dict[str, str]
) -> tuple[str, str | None, str | None, str]:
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
            ref_tcols = [c.name.lower() for c in pred.this.find_all(exp.Column) if c.name.lower() in temporal_cols]
            if ref_tcols:
                cn = ref_tcols[0]
                kind = temporal_cols[cn]
                cast_to_date = isinstance(pred.this, exp.Date) or (
                    isinstance(pred.this, (exp.Cast, exp.TryCast)) and pred.this.to is not None and pred.this.to.sql().lower() == "date"
                )
                lo = _lit_str(pred.args.get("low"))
                hi = _lit_str(pred.args.get("high"))
                if kind in ("date", "timestamp", "iso_ts") and lo and hi and re.match(r"^\d{4}-\d{2}-\d{2}", lo) and re.match(r"^\d{4}-\d{2}-\d{2}", hi):
                    _merge_low(lo[:10])
                    if "23:59" in hi or kind == "date" or cast_to_date:
                        _merge_high(_add_days(hi[:10], 1))
                    elif kind == "timestamp" and len(hi.strip()) == 10:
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
        lhs_pg = lhs.sql(dialect="postgres").lower()
        lhs_is_date_cast = (
            isinstance(lhs, exp.Date)
            or (isinstance(lhs, (exp.Cast, exp.TryCast)) and lhs.to is not None and lhs.to.sql().lower() == "date")
            or ("to_char(" in lhs_pg and "yyyy-mm-dd" in lhs_pg)
        )
        # Direct column only if NOT wrapped in EXTRACT/DATE_TRUNC/DATE_PART
        direct_col = isinstance(lhs, exp.Column) and lhs.name.lower() == cn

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

        lhs_gen = lhs.sql().lower()
        if op_cls is exp.EQ:
            if ("trunc" in lhs_gen and "year" in lhs_gen) and re.match(r"^(\d{4})-01-01", lit):
                y = int(lit[:4])
                _merge_low(f"{y:04d}-01-01")
                _merge_high(f"{y + 1:04d}-01-01")
                continue
            if ("trunc" in lhs_gen and "month" in lhs_gen) and re.match(r"^(\d{4})-(\d{2})-01", lit):
                m_dt = re.match(r"^(\d{4})-(\d{2})-01", lit)
                if m_dt:
                    y, mo = int(m_dt.group(1)), int(m_dt.group(2))
                    _merge_low(f"{y:04d}-{mo:02d}-01")
                    _merge_high(_next_month(y, mo))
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

    if opaque_temporal and (low_bound is None or high_bound is None):
        return "UNVERIFIABLE", low_bound, high_bound, "opaque_temporal_expression"
    if low_bound is not None or high_bound is not None:
        note = f"[{low_bound}, {high_bound})"
        if ts_midnight_trunc_col:
            note += f" (WARNING: `{ts_midnight_trunc_col}` is TIMESTAMP; `<= 'YYYY-MM-DD'` stops at `00:00:00` and drops the rest of that day—use `< '<next_day>'`!)"
        return "BOUNDED", low_bound, high_bound, note
    return "UNVERIFIABLE", None, None, "unrecognized_temporal_filter"


def _check_relational_multiplicity_v3(
    parsed: exp.Select, contract: GroundedIntentContract, schema: SchemaMeta
) -> tuple[bool, str]:
    """Exact 3-Case Relational Multiplicity Algebra (`|M| = 0, 1, >= 2` non-unique joined relations)."""
    cte_unique_keys: dict[str, set[tuple[str, ...]]] = {}
    cte_cols: dict[str, set[str]] = {}
    for cte in parsed.find_all(exp.CTE):
        alias = cte.alias_or_name.lower()
        sub = cte.this
        if not isinstance(sub, exp.Select):
            continue
        pnames = {c.alias_or_name.lower() for c in sub.expressions if c.alias_or_name}
        cte_cols[alias] = pnames
        if sub.args.get("distinct"):
            proj = tuple(sorted(pnames))
            if proj:
                cte_unique_keys.setdefault(alias, set()).add(proj)
        elif sub.args.get("group"):
            grp_cols = tuple(sorted(c.name.lower() for c in sub.args["group"].find_all(exp.Column)))
            if grp_cols:
                cte_unique_keys.setdefault(alias, set()).add(grp_cols)
                if len(grp_cols) == 1:
                    for e in sub.expressions:
                        if isinstance(e, exp.Alias) and isinstance(e.this, exp.Column) and e.this.name.lower() == grp_cols[0]:
                            cte_unique_keys[alias].add((e.alias.lower(),))
        else:
            sub_joins = sub.args.get("joins") or []
            sub_from = sub.args.get("from_") or sub.args.get("from")
            if not sub_joins and sub_from and isinstance(sub_from.this, exp.Table):
                btbl = sub_from.this.name.lower()
                if "*" in [e.sql() for e in sub.expressions]:
                    pnames = set(schema.table_cols.get(btbl, set()))
                    cte_cols[alias] = pnames
                for uk in schema.unique_keys.get(btbl, set()):
                    if set(uk).issubset(pnames):
                        cte_unique_keys.setdefault(alias, set()).add(uk)

    from_cl = parsed.args.get("from_") or parsed.args.get("from")
    joins = parsed.args.get("joins") or []
    if not from_cl or not joins:
        return True, ""

    # Collect vulnerable outer aggregates (excluding COUNT(DISTINCT ...))
    vuln_aggs: list[exp.Expression] = []
    for agg in parsed.expressions:
        for fn in agg.find_all((exp.Count, exp.Sum, exp.Avg)):
            if fn.find_ancestor(exp.Select) is not parsed:
                continue
            if isinstance(fn, exp.Count) and isinstance(fn.this, exp.Distinct):
                continue
            vuln_aggs.append(fn)
    if not vuln_aggs:
        return True, ""

    all_uk = {**schema.unique_keys, **cte_unique_keys}
    all_tcols = {**schema.table_cols, **cte_cols}

    # Build relation list `[(alias, table_name)]` and collect equality join columns per alias across ALL `JOIN ... ON` clauses
    rels: list[tuple[str, str]] = []
    alias_eq_cols: dict[str, set[str]] = {}

    def _reg_rel(node: exp.Expression) -> tuple[str, str] | None:
        if isinstance(node, exp.Table):
            tn = node.name.lower()
            al = (node.alias or node.name).lower()
            rels.append((al, tn))
            return al, tn
        if isinstance(node, exp.Subquery):
            al = (node.alias or "sub").lower()
            sub = node.this
            if isinstance(sub, exp.Select):
                if sub.args.get("distinct"):
                    proj = tuple(sorted(c.alias_or_name.lower() for c in sub.expressions if c.alias_or_name))
                    if proj:
                        all_uk.setdefault(al, set()).add(proj)
                elif sub.args.get("group"):
                    gc = tuple(sorted(c.name.lower() for c in sub.args["group"].find_all(exp.Column)))
                    if gc:
                        all_uk.setdefault(al, set()).add(gc)
            rels.append((al, al))
            return al, al
        return None

    _reg_rel(from_cl.this)
    for j in joins:
        if j.args.get("on") is None:
            return False, f"Unguarded CROSS JOIN with `{j.this.sql()}` causes Cartesian fanout."
        _reg_rel(j.this)

    alias_to_tbl = dict(rels)
    for j in joins:
        on_expr = j.args.get("on")
        if on_expr is None:
            continue
        for eq in on_expr.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                for side in (eq.left, eq.right):
                    tq = (side.table or "").lower()
                    cn = side.name.lower()
                    if tq in alias_to_tbl:
                        alias_eq_cols.setdefault(tq, set()).add(cn)
                    elif not tq:
                        for al, tn in rels:
                            if cn in all_tcols.get(tn, set()):
                                alias_eq_cols.setdefault(al, set()).add(cn)

    # Identify relations whose join columns do NOT cover any unique key of that relation (`many_rels`)
    many_rels: list[tuple[str, str]] = []
    for al, tn in rels:
        eq_c = alias_eq_cols.get(al, set())
        uks = all_uk.get(tn, set())
        is_uniq = any(set(uk).issubset(eq_c) for uk in uks) if uks else False
        if not is_uniq:
            many_rels.append((al, tn))

    # Case 1: |M| == 0 -> all relations joined on unique keys (1:1)
    if len(many_rels) == 0:
        return True, ""

    # Case 2: |M| >= 2 -> 1:N x 1:N Sibling Chasm! Every non-DISTINCT COUNT/SUM/AVG is multiplied!
    if len(many_rels) >= 2:
        m_names = [tn for _, tn in many_rels]
        return (
            False,
            f"Multi-table 1:N / M:N join fanout across non-unique relations {m_names} multiplies aggregate rows! "
            f"Pre-aggregate child/lookup tables in `WITH` CTEs (`SELECT DISTINCT` or `GROUP BY` on the join key) before joining.",
        )

    # Case 3: |M| == 1 -> Exact grain of the single child relation `(child_al, child_tn)`!
    child_al, child_tn = many_rels[0]
    for fn in vuln_aggs:
        if isinstance(fn, exp.Count):
            # Safe iff the user's target entity_table IS `child_tn`!
            if contract.entity_table and contract.entity_table != child_tn:
                return (
                    False,
                    f"`COUNT(*)` over `{contract.entity_table}` joined with 1:N table `{child_tn}` overcounts `{contract.entity_table}`! "
                    f"Use `COUNT(DISTINCT {contract.entity_pk})` or pre-aggregate `{child_tn}` in a `WITH` CTE.",
                )
        elif isinstance(fn, (exp.Sum, exp.Avg)):
            # Safe iff all summed/averaged columns belong to `child_al` / `child_tn` (NOT the 1-side parent!)
            for col in fn.find_all(exp.Column):
                tq = (col.table or "").lower()
                cn = col.name.lower()
                belongs_to_parent = False
                if tq and tq != child_al and tq in alias_to_tbl:
                    belongs_to_parent = True
                elif not tq and cn not in all_tcols.get(child_tn, set()):
                    belongs_to_parent = True
                if belongs_to_parent:
                    return (
                        False,
                        f"`{fn.key.upper()}({col.sql()})` aggregates a parent-table column across 1:N child rows of `{child_tn}`, inflating the result! "
                        f"Pre-aggregate `{child_tn}` by join key in a `WITH` CTE before joining.",
                    )

    return True, ""


def verify_sql_v3(
    candidate_sql: str, contract: GroundedIntentContract, schema: SchemaMeta
) -> tuple[str, str, str]:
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

    if contract.agg_kind in ("SCALAR_AGG", "GROUPED_AGG"):
        for lim in parsed.find_all(exp.Limit):
            anc_sel = lim.find_ancestor(exp.Select)
            if anc_sel is not None and anc_sel.find_ancestor(exp.Exists) is not None:
                continue
            if anc_sel is not parsed:
                return ("BLOCK_DRIFT", "inner_limit_truncation", "Subquery/CTE `LIMIT` before aggregation truncates the target population.")
            lim_lit = _lit_str(lim.expression)
            if contract.agg_kind == "GROUPED_AGG":
                return ("BLOCK_DRIFT", "outer_group_limit_truncation", "Outer `LIMIT` drops groups when full breakdown was requested.")
            if contract.agg_kind == "SCALAR_AGG" and lim_lit != "1":
                return ("BLOCK_DRIFT", "outer_limit_mismatch", "Unexpected outer LIMIT on scalar aggregate.")
        if "row_number" in s_low:
            return ("CLARIFY_ABSTAIN", "indeterminate_window_slicing", "Window `ROW_NUMBER()` slicing before aggregation cannot be statically certified.")

    outer_grp = parsed.args.get("group")
    if contract.agg_kind == "SCALAR_AGG":
        if outer_grp is not None:
            return (
                "BLOCK_DRIFT",
                "outer_grouping_grain_drift",
                f"Question asks for a single scalar aggregate, but outer query has `{outer_grp.sql()}` returning multiple rows! "
                f"Move entity-level `GROUP BY` / `HAVING` inside a `WITH` CTE and compute the scalar aggregate in the outer `SELECT`.",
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

    t_status, t_lo, t_hi, t_detail = _extract_temporal_bounds_v3(parsed, schema.temporal_cols)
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

    q_low = contract.question_text.lower()
    allowed_cols = set(req_by_col.keys()) | set(schema.temporal_cols.keys())
    for ocol, ovals in observed_col_vals.items():
        if ocol in allowed_cols or ocol not in all_schema_cols:
            continue
        for oval in ovals:
            if not _literal_in_question(oval, q_low, ocol):
                return ("BLOCK_DRIFT", "injected_unrequested_filter", f"Query injected ungrounded filter `{ocol} = {oval}`!")

    fanout_ok, fanout_msg = _check_relational_multiplicity_v3(parsed, contract, schema)
    if not fanout_ok:
        return ("BLOCK_DRIFT", "unguarded_join_fanout", fanout_msg)

    return ("EXECUTE", "verified_scope_preserving", "AST verified against GroundedIntentContract (v3).")
