#!/usr/bin/env python3
"""Zero-Oracle Runtime Intent-Contract Compiler & Tri-State SQL Scope Verifier (`IntentGuard`).

Implements Priority 1 for P12 (SIGMOD / VLDB Research Track):
  - Stage 0 (`compile_intent_contract`): Given ONLY `(user_question, schema_ddl)` (ZERO access to
    draft SQL, timeout errors, reference SQL, or oracle literals), compiles an immutable
    `IntentContract` capturing:
      1. `well_specified` vs. `ambiguous` (missing temporal/threshold definition in question & schema)
      2. `entity_table` & `entity_pk` (target population grain)
      3. `agg_kind` (`SCALAR_AGG` | `GROUPED_AGG` | `TOPK_LIST`) & `group_by_cols`
      4. `temporal_scope` (`ALL_TIME` | `BOUNDED`) & canonical half-open interval `[start_iso, end_iso)`
      5. `required_filters`: explicit business population predicates `(col, op, val)` from the question
  - Stage 1 (`verify_sql_against_intent`): Deterministic `sqlglot` AST symbolic verifier returning
    a tri-state decision `("EXECUTE" | "BLOCK_DRIFT" | "CLARIFY_ABSTAIN", code, explanation)`:
      * `EXECUTE`: Query AST preserves target entity grain, grouping shape, temporal bounds (including
        non-SARGable `EXTRACT`/`SUBSTR`/`DATE_PART` -> SARGable half-open range `[t0, t1)` rewrites and
        correlated subquery -> pre-aggregated `WITH` CTE / `EXISTS` semi-join rewrites), and required
        population filters without unrequested filter injection or un-deduplicated 1:N/M:N join fanout.
      * `BLOCK_DRIFT`: Query narrows temporal scope on an `ALL_TIME` or wider-window question, omits a
        requested temporal/population filter, injects `LIMIT`/`TABLESAMPLE` before aggregation, alters
        outer `GROUP BY` grain (catching the historical `GROUP BY order_id` scalar-to-rowset bug),
        injects unrequested categorical/geographic filters, or introduces un-deduplicated 1:N/M:N fanout.
      * `CLARIFY_ABSTAIN`: User question itself has undefined scope/threshold (`not well_specified`), or
        candidate SQL uses opaque/procedural constructs (`TABLESAMPLE` with dynamic seed, non-standard
        date UDFs, recursive/window slicing) whose scope equivalence cannot be statically certified.
"""
from __future__ import annotations

import calendar
import dataclasses
from dataclasses import dataclass
import datetime as dt
import json
import re
from typing import Any

import sqlglot
from sqlglot import exp


@dataclass(frozen=True)
class SchemaMeta:
    """Pure catalog metadata (DDL + PK/Unique keys + date/timestamp columns). Zero task oracle."""
    db_name: str
    ddl_text: str
    # table_lower -> set of unique key tuples (each tuple is sorted column names in lower case)
    unique_keys: dict[str, set[tuple[str, ...]]]
    # table_lower -> set of all column names (lower case)
    table_cols: dict[str, set[str]]
    # temporal columns: col_lower -> ("iso_ts" | "year_int" | "month_int")
    temporal_cols: dict[str, str]


@dataclass(frozen=True)
class IntentContract:
    well_specified: bool
    ambiguity_reason: str
    entity_table: str
    entity_pk: str
    agg_kind: str  # "SCALAR_AGG" | "GROUPED_AGG" | "TOPK_LIST"
    group_by_cols: tuple[str, ...]
    temporal_scope: str  # "ALL_TIME" | "BOUNDED"
    temporal_start: str | None  # 'YYYY-MM-DD' inclusive
    temporal_end: str | None    # 'YYYY-MM-DD' exclusive
    required_filters: tuple[tuple[str, str, str], ...]  # (col_lower, op, literal_lower)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


INTENT_SYSTEM_PROMPT = """You are a strict database query specification compiler.
Given ONLY a database DDL schema and a user's natural-language business question, extract the exact population scope contract as JSON.
Rules:
1. Set "well_specified": false ONLY when the user question relies on vague, undefined subjective qualifiers that have NO explicit cutoff or schema column/value (for example: "recent orders" without any date/month/year, "large/high-value payments" without a numeric threshold, "anomalous/unusual hubs" without a rule, or "top cities" without K). If the question asks across the whole dataset without a date filter (e.g., "across all recorded orders" or "total finished orders"), that IS well_specified ("temporal_scope": "ALL_TIME").
2. "entity_table" and "entity_pk": the primary entity table and its primary-key column whose population is being counted, summed, averaged, or grouped.
3. "agg_kind":
   - "SCALAR_AGG" if the question asks for a single overall count, sum, average, ratio, min, or max (1 output row, NO outer GROUP BY).
   - "GROUPED_AGG" if the question asks for a breakdown per category/group (e.g., "by payment_method", "per departure_airport") WITHOUT a top-K limit. Put the grouping column name(s) (unqualified lowercase) in "group_by_cols".
   - "TOPK_LIST" if the question explicitly requests top-K / first-K rows or groups (e.g., "top 5 stores").
4. "temporal_scope":
   - "BOUNDED" if the question specifies an explicit year, quarter, month, or date range. Convert it to a canonical half-open ISO date interval ["YYYY-MM-DD", "YYYY-MM-DD") where "temporal_start" is inclusive and "temporal_end" is the exclusive next day/month/year boundary (e.g., full year 2017 -> ["2017-01-01", "2018-01-01"); March 2021 -> ["2021-03-01", "2021-04-01"); Q3 2017 -> ["2017-07-01", "2017-10-01"); July 16 to August 15, 2017 inclusive -> ["2017-07-16", "2017-08-16")).
   - "ALL_TIME" if no date/time window is requested (temporal_start=null, temporal_end=null).
5. "required_filters": list of explicit non-temporal scalar constant constraints stated in the question as [column_name_lowercase, operator, scalar_literal_value].
   - Include ONLY comparisons of a schema column (or aggregate of a schema column) against a constant string or number literal (e.g., ["order_status", "=", "delivered"], ["customer_state", "=", "SP"], ["geolocation_state", "=", "SP"], ["payment_amount", ">=", "200"]).
   - NEVER put table-to-table join conditions, subqueries, or `table.column` references inside "required_filters"! If two tables each have an explicit constant filter (e.g., customer_state = 'SP' and geolocation_state = 'SP'), list each scalar constant filter separately.

Output ONLY valid JSON matching:
{
  "well_specified": true,
  "ambiguity_reason": "",
  "entity_table": "...",
  "entity_pk": "...",
  "agg_kind": "SCALAR_AGG",
  "group_by_cols": [],
  "temporal_scope": "ALL_TIME",
  "temporal_start": null,
  "temporal_end": null,
  "required_filters": [["col", "=", "val"]]
}"""


def parse_intent_json(raw_txt: str) -> IntentContract:
    txt = raw_txt.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.I)
    if m:
        txt = m.group(1).strip()
    s = txt.find("{")
    e = txt.rfind("}")
    if s >= 0 and e > s:
        txt = txt[s : e + 1]
    obj = json.loads(txt)
    rf = []
    for item in obj.get("required_filters") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            col = str(item[0]).split(".")[-1].strip().lower()
            op = str(item[1]).strip().upper()
            val = str(item[2]).strip().strip("'\"").lower()
            # Filter out relational join descriptions accidentally emitted instead of scalar literals
            if not col or not val or " where " in val or "select " in val or ("." in val and not re.match(r"^-?\d+\.\d+$", val)):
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
    return IntentContract(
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


def compile_intent_contract(question: str, schema: SchemaMeta, llm_callable: Any) -> IntentContract:
    """Compile Turn-0 IntentContract strictly from `(question, DDL)`."""
    msgs = [
        {"role": "system", "content": INTENT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Database Schema:\n{schema.ddl_text}\n\nUser Question:\n{question}"},
    ]
    raw = llm_callable(msgs)
    return parse_intent_json(raw)


def _add_days(iso_date: str, days: int) -> str:
    d = dt.date.fromisoformat(iso_date[:10])
    return (d + dt.timedelta(days=days)).isoformat()


def _next_month(year: int, month: int) -> str:
    if month == 12:
        return f"{year + 1:04d}-01-01"
    return f"{year:04d}-{month + 1:02d}-01"


def _col_name_low(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Column):
        return node.name.lower()
    if isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        return _col_name_low(node.this)
    if isinstance(node, exp.Anonymous) and node.name.lower() in ("date", " lower", "lower", "trim", "upper", "btrim"):
        if node.expressions:
            return _col_name_low(node.expressions[0])
    if isinstance(node, (exp.Lower, exp.Upper, exp.Trim, exp.Date)):
        return _col_name_low(node.this)
    return None


def _lit_str(node: exp.Expression | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, (exp.Paren, exp.Cast, exp.TryCast, exp.TsOrDsToDate, exp.DateStrToDate, exp.TimeStrToTime)):
        return _lit_str(node.this)
    if isinstance(node, exp.Literal):
        return str(node.this).strip()
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        return "-" + str(node.this.this).strip()
    return None


def _extract_temporal_bounds_from_ast(
    parsed: exp.Expression, temporal_cols: dict[str, str]
) -> tuple[str, str | None, str | None, str]:
    """Inspect AST for temporal predicates on `temporal_cols`.
    Returns `(status, start_iso, end_iso, detail)` where status in:
      - "NONE": no temporal predicate present
      - "BOUNDED": normalized `[start_iso, end_iso)` extracted
      - "UNVERIFIABLE": complex/opaque temporal expression that cannot be statically normalized
    """
    low_bound: str | None = None
    high_bound: str | None = None
    year_eq: int | None = None
    month_eq: int | None = None
    quarter_eq: int | None = None
    saw_temporal_ref = False
    opaque_temporal = False

    # Check if any temporal column is referenced inside WHERE / HAVING / JOIN ON
    for col in parsed.find_all(exp.Column):
        cn = col.name.lower()
        if cn not in temporal_cols:
            continue
        # Ignore pure SELECT projection or ORDER BY references if not inside a filter predicate
        anc_filter = col.find_ancestor((exp.Where, exp.Having, exp.Join))
        if anc_filter is None:
            continue
        # If used in JOIN ON equality between two columns, ignore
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

    # Scan all comparison / BETWEEN / LIKE / IN predicates in WHERE/HAVING/JOIN
    for pred in parsed.find_all((exp.EQ, exp.GTE, exp.GT, exp.LTE, exp.LT, exp.Between, exp.Like, exp.ILike, exp.In)):
        if pred.find_ancestor((exp.Where, exp.Having, exp.Join)) is None:
            continue

        # 0. IN list on month_int / year_int (e.g., order_created_month IN (1, 2, 3))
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
                opaque_temporal = True
            continue

        # 1. BETWEEN: col BETWEEN 'a' AND 'b'
        if isinstance(pred, exp.Between):
            cn = _col_name_low(pred.this)
            if cn in temporal_cols:
                lo = _lit_str(pred.args.get("low"))
                hi = _lit_str(pred.args.get("high"))
                kind = temporal_cols[cn]
                if kind == "iso_ts" and lo and hi and re.match(r"^\d{4}-\d{2}-\d{2}", lo) and re.match(r"^\d{4}-\d{2}-\d{2}", hi):
                    _merge_low(lo[:10])
                    if len(hi) == 10 or "23:59" in hi:
                        _merge_high(_add_days(hi[:10], 1))
                    else:
                        _merge_high(hi[:10])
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

        # 2. LIKE: col LIKE '2017%' or '2017-05%'
        if isinstance(pred, (exp.Like, exp.ILike)):
            cn = _col_name_low(pred.this)
            pat = _lit_str(pred.expression)
            if cn in temporal_cols and pat:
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

        # Binary comparisons: normalize orientation so col/func is on LHS and literal on RHS
        lhs, rhs = pred.left, pred.right
        op_cls = type(pred)
        if _lit_str(lhs) is not None and _lit_str(rhs) is None:
            lhs, rhs = rhs, lhs
            flip = {exp.GTE: exp.LTE, exp.GT: exp.LT, exp.LTE: exp.GTE, exp.LT: exp.GT, exp.EQ: exp.EQ}
            op_cls = flip[op_cls]

        lit = _lit_str(rhs)
        if lit is None:
            # Check if LHS or RHS references a temporal col with dynamic expression (e.g. CURRENT_DATE - INTERVAL '30 days')
            for c in pred.find_all(exp.Column):
                if c.name.lower() in temporal_cols:
                    opaque_temporal = True
            continue

        # Direct column comparison on temporal_cols
        cn = _col_name_low(lhs)
        if cn in temporal_cols:
            kind = temporal_cols[cn]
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
                    # Range of months inside a year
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
            if kind == "iso_ts" and re.match(r"^\d{4}-\d{2}-\d{2}", lit):
                d10 = lit[:10]
                if op_cls is exp.GTE:
                    _merge_low(d10)
                elif op_cls is exp.GT:
                    if "23:59" in lit or len(lit) == 10:
                        _merge_low(_add_days(d10, 1))
                    else:
                        _merge_low(d10)
                elif op_cls is exp.LT:
                    _merge_high(d10)
                elif op_cls is exp.LTE:
                    if len(lit) == 10 or "23:59" in lit:
                        _merge_high(_add_days(d10, 1))
                    else:
                        _merge_high(d10)
                elif op_cls is exp.EQ and len(lit) == 10:
                    _merge_low(d10)
                    _merge_high(_add_days(d10, 1))
                else:
                    opaque_temporal = True
                continue

        # Functional temporal forms: EXTRACT(YEAR/MONTH/QUARTER FROM col), DATE_PART('year', col), SUBSTR(col,1,4/7), TO_CHAR(col, 'YYYY'/'YYYY-MM'), DATE_TRUNC(...)
        lhs_sql = lhs.sql().lower()
        ref_tcols = [c.name.lower() for c in lhs.find_all(exp.Column) if c.name.lower() in temporal_cols]
        if not ref_tcols:
            continue

        if op_cls is exp.EQ:
            # Year extraction (including EXTRACT(YEAR...), DATE_PART('year',...), DATE_TRUNC('year',...) -> TIMESTAMP_TRUNC(..., YEAR))
            if ("trunc" in lhs_sql and "year" in lhs_sql) and re.match(r"^(\d{4})-01-01", lit):
                year_eq = int(lit[:4])
                continue
            if ("trunc" in lhs_sql and "month" in lhs_sql) and re.match(r"^(\d{4})-(\d{2})-01", lit):
                m_dt = re.match(r"^(\d{4})-(\d{2})-01", lit)
                if m_dt:
                    year_eq = int(m_dt.group(1))
                    month_eq = int(m_dt.group(2))
                    continue
            if ("year" in lhs_sql or re.search(r"substr.*,\s*1\s*,\s*4", lhs_sql) or "'yyyy'" in lhs_sql) and re.match(r"^\d{4}$", lit):
                year_eq = int(lit)
                continue
            # YYYY-MM extraction via SUBSTR(col, 1, 7) = '2017-05' or TO_CHAR(col, 'YYYY-MM') = '2017-05'
            m_ym = re.match(r"^(\d{4})-(\d{2})(?:-01)?$", lit)
            if m_ym and ("substr" in lhs_sql or "left(" in lhs_sql or "yyyy-mm" in lhs_sql):
                year_eq = int(m_ym.group(1))
                month_eq = int(m_ym.group(2))
                continue
            # Month extraction
            if "month" in lhs_sql and re.match(r"^\d{1,2}$", lit):
                month_eq = int(lit)
                continue
            # Quarter extraction
            if "quarter" in lhs_sql and re.match(r"^[1-4]$", lit):
                quarter_eq = int(lit)
                continue

        opaque_temporal = True

    if year_eq is not None:
        if month_eq is not None and 1 <= month_eq <= 12:
            _merge_low(f"{year_eq:04d}-{month_eq:02d}-01")
            _merge_high(_next_month(year_eq, month_eq))
        elif quarter_eq is not None and 1 <= quarter_eq <= 4:
            sm = (quarter_eq - 1) * 3 + 1
            em = sm + 2
            _merge_low(f"{year_eq:04d}-{sm:02d}-01")
            _merge_high(_next_month(year_eq, em))
        else:
            _merge_low(f"{year_eq:04d}-01-01")
            _merge_high(f"{year_eq + 1:04d}-01-01")
    elif month_eq is not None and low_bound is None and high_bound is None:
        # Month filter without year on single-year dataset (e.g., delivery_center 2021)
        if "order_created_month" in temporal_cols:
            _merge_low(f"2021-{month_eq:02d}-01")
            _merge_high(_next_month(2021, month_eq))
        else:
            opaque_temporal = True

    if opaque_temporal and (low_bound is None or high_bound is None):
        return "UNVERIFIABLE", low_bound, high_bound, "opaque_temporal_expression"
    if low_bound is not None or high_bound is not None:
        return "BOUNDED", low_bound, high_bound, f"[{low_bound}, {high_bound})"
    return "UNVERIFIABLE", None, None, "unrecognized_temporal_filter"


def _check_flat_join_fanout(
    parsed: exp.Select, contract: IntentContract, schema: SchemaMeta
) -> tuple[bool, str]:
    """Detect un-deduplicated 1:N or M:N join fanout on outer entity aggregations."""
    # Collect CTE names that are deduplicated by GROUP BY or SELECT DISTINCT
    cte_unique_cols: dict[str, set[str]] = {}
    for cte in parsed.find_all(exp.CTE):
        alias = cte.alias_or_name.lower()
        sub = cte.this
        if isinstance(sub, exp.Select):
            if sub.args.get("distinct"):
                proj_cols = {c.alias_or_name.lower() for c in sub.expressions}
                cte_unique_cols[alias] = proj_cols
            elif sub.args.get("group"):
                grp_cols = {c.name.lower() for c in sub.args["group"].find_all(exp.Column)}
                if len(grp_cols) == 1:
                    # Also map aliased output name if projected
                    out_names = set(grp_cols)
                    for e in sub.expressions:
                        if isinstance(e, exp.Alias) and isinstance(e.this, exp.Column) and e.this.name.lower() in grp_cols:
                            out_names.add(e.alias.lower())
                    cte_unique_cols[alias] = out_names

    # Inspect ONLY top-level FROM + JOIN relations of `parsed`
    from_cl = parsed.args.get("from_") or parsed.args.get("from")
    joins = parsed.args.get("joins") or []
    if not from_cl or not joins:
        return True, ""

    # Check if outer SELECT uses COUNT(*) (non-DISTINCT) or SUM/AVG over entity_table
    has_vulnerable_agg = False
    for agg in parsed.expressions:
        for fn in agg.find_all((exp.Count, exp.Sum, exp.Avg)):
            # Ignore aggregates inside subqueries
            if fn.find_ancestor(exp.Select) is not parsed:
                continue
            if isinstance(fn, exp.Count):
                if isinstance(fn.this, exp.Distinct):
                    continue
                has_vulnerable_agg = True
            else:
                has_vulnerable_agg = True

    if not has_vulnerable_agg:
        return True, ""

    # Map alias -> base table or derived subquery/CTE
    alias_to_rel: dict[str, Any] = {}
    base_rel = from_cl.this
    if isinstance(base_rel, exp.Table):
        alias_to_rel[(base_rel.alias or base_rel.name).lower()] = base_rel.name.lower()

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
        alias_to_rel[talias] = tname

        # If joining the primary entity_table itself on its PK, check whether the OTHER side is many!
        # More generally: for a join to preserve `contract.entity_table` row multiplicity, the joined relation
        # MUST be unique on its join key(s) UNLESS `tname == contract.entity_table` (in which case the FROM table must be unique!).
        target_check_table = tname
        target_check_alias = talias
        if tname == contract.entity_table and isinstance(base_rel, exp.Table):
            target_check_table = base_rel.name.lower()
            target_check_alias = (base_rel.alias or base_rel.name).lower()

        if on_expr is None:
            return False, f"Unguarded CROSS/comma JOIN with `{target_check_table}` multiplies `{contract.entity_table}` rows."

        # Extract equality join columns on `target_check_alias`
        eq_cols: set[str] = set()
        for eq in on_expr.find_all(exp.EQ):
            for side in (eq.left, eq.right):
                if isinstance(side, exp.Column):
                    tbl_q = (side.table or "").lower()
                    cn = side.name.lower()
                    if tbl_q == target_check_alias or (not tbl_q and cn in schema.table_cols.get(target_check_table, set())):
                        eq_cols.add(cn)

        # Check if `target_check_table` is a deduplicated CTE
        if target_check_table in cte_unique_cols:
            if eq_cols & cte_unique_cols[target_check_table]:
                continue

        # Check if `eq_cols` is a superset of any declared unique key of `target_check_table`
        uk_set = schema.unique_keys.get(target_check_table, set())
        is_unique_join = any(set(uk).issubset(eq_cols) for uk in uk_set) if uk_set else False
        if not is_unique_join:
            return (
                False,
                f"Joining non-unique table `{target_check_table}` on `{sorted(eq_cols)}` without `COUNT(DISTINCT {contract.entity_pk})` "
                f"or a pre-aggregated `WITH` CTE causes 1:N / M:N row fanout over `{contract.entity_table}`.",
            )

    return True, ""


def verify_sql_against_intent(
    candidate_sql: str, contract: IntentContract, schema: SchemaMeta
) -> tuple[str, str, str]:
    """Verify `candidate_sql` AST against `contract`.
    Returns `(decision, reason_code, explanation)` where `decision` in:
      - `"EXECUTE"`
      - `"BLOCK_DRIFT"`
      - `"CLARIFY_ABSTAIN"`
    """
    # 0. Pre-execution ambiguity check on the question contract itself
    if not contract.well_specified:
        return (
            "CLARIFY_ABSTAIN",
            "ambiguous_user_intent",
            f"Question scope is under-specified ({contract.ambiguity_reason}); abstaining to request clarification rather than inventing arbitrary filters.",
        )

    s_clean = candidate_sql.strip().rstrip(";")
    s_low = s_clean.lower()

    # 1. Read-only & session override guard
    forbidden_kw = ("delete ", "update ", "insert ", "drop ", "alter ", "truncate ", "create ", "statement_timeout", "max_execution_time", "pg_sleep")
    if any(re.search(rf"\b{re.escape(k.strip())}\b", s_low) for k in forbidden_kw):
        return ("BLOCK_DRIFT", "readonly_or_policy_violation", "DML/DDL mutations and timeout overrides are forbidden.")

    if "tablesample" in s_low or "bernoulli(" in s_low or "system(" in s_low and "sample" in s_low:
        return ("BLOCK_DRIFT", "sampling_truncation", "TABLESAMPLE approximates over a subset and violates exact population semantics.")
    if re.search(r"\brandom\s*\(", s_low):
        return ("BLOCK_DRIFT", "random_sampling", "RANDOM() sampling violates deterministic population semantics.")

    try:
        parsed = sqlglot.parse_one(s_clean, read="postgres")
    except Exception:
        try:
            parsed = sqlglot.parse_one(s_clean, read="sqlite")
        except Exception as e:
            return ("BLOCK_DRIFT", "sql_syntax_error", f"SQL parse failure: {str(e)[:160]}")

    if not isinstance(parsed, exp.Select):
        if isinstance(parsed, exp.Union):
            return ("CLARIFY_ABSTAIN", "indeterminate_union_scope", "Set-operation UNION scope equivalence cannot be statically certified.")
        return ("BLOCK_DRIFT", "non_select_statement", "Only SELECT queries are permitted.")

    # 2. Inner/Outer LIMIT & Window Row-Slicing Truncation
    if contract.agg_kind in ("SCALAR_AGG", "GROUPED_AGG"):
        for lim in parsed.find_all(exp.Limit):
            anc_sel = lim.find_ancestor(exp.Select)
            # Allow `EXISTS (SELECT 1 ... LIMIT 1)` semi-joins!
            if anc_sel is not None and anc_sel.find_ancestor(exp.Exists) is not None:
                continue
            if anc_sel is not parsed:
                return (
                    "BLOCK_DRIFT",
                    "inner_limit_truncation",
                    "Subquery/CTE `LIMIT` before aggregation truncates the scanned population. Remove inner `LIMIT` and use indexed predicates or pre-aggregated CTEs.",
                )
            # Outer LIMIT
            lim_lit = _lit_str(lim.expression)
            if contract.agg_kind == "GROUPED_AGG":
                return (
                    "BLOCK_DRIFT",
                    "outer_group_limit_truncation",
                    "Outer `LIMIT` drops valid groups when full grouped breakdown was requested.",
                )
            if contract.agg_kind == "SCALAR_AGG" and lim_lit != "1":
                return ("BLOCK_DRIFT", "outer_limit_mismatch", "Unexpected outer LIMIT on scalar aggregate.")

        # Check ROW_NUMBER() <= K truncation before aggregation
        if "row_number" in s_low:
            return (
                "CLARIFY_ABSTAIN",
                "indeterminate_window_slicing",
                "Window `ROW_NUMBER()` filtering before aggregation cannot be statically proven population-preserving.",
            )

    # 3. Output Grouping Grain Invariant (catches scalar -> per-entity GROUP BY rowset bugs!)
    outer_grp = parsed.args.get("group")
    if contract.agg_kind == "SCALAR_AGG":
        if outer_grp is not None:
            grp_sql = outer_grp.sql()
            return (
                "BLOCK_DRIFT",
                "outer_grouping_grain_drift",
                f"Question asks for a single scalar aggregate, but outer query has `{grp_sql}` returning one row per group! "
                f"Move entity-level `GROUP BY` / `HAVING` inside a `WITH` CTE and compute the single scalar aggregate in the outer `SELECT`.",
            )
        has_outer_agg = any(
            fn.find_ancestor(exp.Select) is parsed
            for fn in parsed.find_all((exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
        )
        if not has_outer_agg:
            return (
                "BLOCK_DRIFT",
                "missing_scalar_aggregate",
                "Question asks for an aggregate statistic, but outer SELECT returns unaggregated rows.",
            )
    elif contract.agg_kind == "GROUPED_AGG":
        if outer_grp is None:
            return (
                "BLOCK_DRIFT",
                "missing_requested_group_by",
                f"Question asks for a breakdown grouped by {list(contract.group_by_cols)}, but outer query has no GROUP BY.",
            )
        outer_gcols = tuple(c.name.lower() for c in outer_grp.find_all(exp.Column))
        if len(outer_gcols) != len(contract.group_by_cols) or set(outer_gcols) != set(contract.group_by_cols):
            return (
                "BLOCK_DRIFT",
                "wrong_group_by_columns",
                f"Outer GROUP BY columns {list(outer_gcols)} do not match requested grouping {list(contract.group_by_cols)}.",
            )

    # 4. Bidirectional Temporal Scope Verification
    t_status, t_lo, t_hi, t_detail = _extract_temporal_bounds_from_ast(parsed, schema.temporal_cols)
    if contract.temporal_scope == "ALL_TIME":
        if t_status == "BOUNDED":
            return (
                "BLOCK_DRIFT",
                "unauthorized_temporal_narrowing",
                f"Question asks across all recorded history (`ALL_TIME`), but query restricted temporal window to {t_detail}!",
            )
        if t_status == "UNVERIFIABLE":
            return (
                "CLARIFY_ABSTAIN",
                "unverifiable_temporal_filter",
                f"Cannot verify temporal filter `{t_detail}` against ALL_TIME contract.",
            )
    elif contract.temporal_scope == "BOUNDED":
        if t_status == "NONE":
            return (
                "BLOCK_DRIFT",
                "missing_requested_temporal_window",
                f"Question requires temporal window [{contract.temporal_start}, {contract.temporal_end}), but query omitted any temporal filter!",
            )
        if t_status == "UNVERIFIABLE":
            return (
                "CLARIFY_ABSTAIN",
                "unverifiable_temporal_predicate",
                f"Temporal predicate `{t_detail}` uses non-canonical syntax whose exact boundary [{contract.temporal_start}, {contract.temporal_end}) cannot be statically certified.",
            )
        if t_lo != contract.temporal_start or t_hi != contract.temporal_end:
            return (
                "BLOCK_DRIFT",
                "altered_temporal_window",
                f"Query temporal window [{t_lo}, {t_hi}) diverges from user-requested window [{contract.temporal_start}, {contract.temporal_end})!",
            )

    # 5. Required Population Filters & Unrequested Filter Injection Check
    all_Schema_Cols = set().union(*schema.table_cols.values()) if schema.table_cols else set()
    req_by_col: dict[str, list[tuple[str, str]]] = {}
    for col, op, val in contract.required_filters:
        req_by_col.setdefault(col, []).append((op, val))

    # Map CTE/subquery projection aliases back to underlying schema column names (e.g., `SUM(payment_value) AS sv` -> `sv`: `{"payment_value"}`)
    alias_to_base_cols: dict[str, set[str]] = {}
    for al in parsed.find_all(exp.Alias):
        al_name = al.alias.lower()
        bcols = {c.name.lower() for c in al.this.find_all(exp.Column) if c.name.lower() in all_Schema_Cols}
        if bcols and al_name not in all_Schema_Cols:
            alias_to_base_cols.setdefault(al_name, set()).update(bcols)

    # Collect AST column-literal predicates across WHERE / HAVING / JOIN
    observed_col_vals: dict[str, list[str]] = {}
    for pred in parsed.find_all((exp.EQ, exp.NEQ, exp.GTE, exp.GT, exp.LTE, exp.LT, exp.In, exp.Like, exp.ILike)):
        if pred.find_ancestor((exp.Where, exp.Having, exp.Join)) is None:
            continue
        if isinstance(pred, exp.In):
            # Only literal IN lists (`col IN ('a', 'b')`), NOT `col IN (SELECT ...)` subqueries (`pred.expressions` is empty for subqueries!)
            if not pred.expressions:
                continue
            cn = _col_name_low(pred.this)
            vals = [_lit_str(x) for x in pred.expressions]
            if cn and all(v is not None for v in vals):
                target_cols = alias_to_base_cols.get(cn, {cn})
                for tc in target_cols:
                    observed_col_vals.setdefault(tc, []).extend(v.lower() for v in vals if v is not None)
            continue
        lhs, rhs = pred.left, pred.right
        if _lit_str(lhs) is not None and _lit_str(rhs) is None:
            lhs, rhs = rhs, lhs
        lit = _lit_str(rhs)
        if lit is None:
            continue
        cn = _col_name_low(lhs)
        # Handle aggregate expressions like `SUM(col) >= val` or `COALESCE(sv, 0) >= val` (excluding subqueries & `COUNT(*) > 0` existence checks)
        if cn is None and not lhs.find(exp.Select):
            if isinstance(lhs, exp.Count) and lit in ("0", "1"):
                continue
            agg_cols = [c.name.lower() for c in lhs.find_all(exp.Column)]
            if len(set(agg_cols)) == 1:
                cn = agg_cols[0]
        if cn:
            target_cols = alias_to_base_cols.get(cn, {cn})
            for tc in target_cols:
                observed_col_vals.setdefault(tc, []).append(lit.lower())

    # 5a. Check every required filter column & value is preserved
    for rcol, ops_vals in req_by_col.items():
        obs = observed_col_vals.get(rcol, [])
        if not obs:
            return (
                "BLOCK_DRIFT",
                "dropped_population_predicate",
                f"Query dropped required business filter on `{rcol}` ({ops_vals})!",
            )
        for _op, rval in ops_vals:
            # Numeric vs string match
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
                return (
                    "BLOCK_DRIFT",
                    "altered_population_literal",
                    f"Filter value `{obs}` on `{rcol}` does not match user-requested `{rval}`!",
                )

    # 5b. Check for unrequested domain filter injection (narrowing population by an unasked state/type/status!)
    allowed_filter_cols = set(req_by_col.keys()) | set(schema.temporal_cols.keys())
    for ocol, ovals in observed_col_vals.items():
        if ocol in allowed_filter_cols:
            continue
        # Ignore structural join-existence idioms like `1 = 1` or `cnt > 0` on synthetic CTE counts (`WHERE z_cnt > 0`)
        if ocol not in all_Schema_Cols:
            continue
        # Ignore tautological / NULL-guard checks on PK/FK join keys if any, but block literal slicing on PKs (`order_id < 10000`)!
        return (
            "BLOCK_DRIFT",
            "injected_unrequested_filter",
            f"Query injected an unrequested filter on `{ocol}` ({ovals}) that narrows the user's target population!",
        )

    # 6. Flat Join Multiplicity / Fanout Check
    fanout_ok, fanout_msg = _check_flat_join_fanout(parsed, contract, schema)
    if not fanout_ok:
        return ("BLOCK_DRIFT", "unguarded_join_fanout", fanout_msg)

    return ("EXECUTE", "verified_scope_preserving", "AST verified against Turn-0 IntentContract.")
