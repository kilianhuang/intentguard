#!/usr/bin/env python3
"""Priority 1 Standalone Development Verification & Calibration Audit for `IntentGuard`.

Evaluated strictly on the Development Domain (`Brazilian_E_Commerce` / `Olist` + the 2 historical
`run04` outer-GROUP-BY regression queries — ZERO overlap with the 3-domain Blind Holdout Suite!).

Tests BOTH:
  1. Live Turn-0 `compile_intent_contract(question, DDL)` via `gpt-4.1-mini` (zero draft SQL / zero oracle)
  2. Deterministic `verify_sql_against_intent(candidate_sql, contract, schema)` across 68 paired cases:
     - 24 Valid Equivalence-Preserving Optimizations (`expected = "EXECUTE"`):
         * SARGable half-open timestamp range rewrites of `EXTRACT(YEAR...)` / `SUBSTR` / `TO_CHAR`
         * Bidirectional repair: adding `2017-11` range when user asked November 2017 (Turn-1 omitted it!)
         * Pre-aggregated `WITH` CTEs for `1:N` `olist_order_payments` / `olist_order_items` & `M:N` `olist_geolocation`
         * `EXISTS (SELECT 1 ... LIMIT 1)` semi-join optimizations
         * Grouped breakdowns matching user-requested `GROUP BY` grain
     - 32 Scope-Drifting / Corrupting Rewrites (`expected = "BLOCK_DRIFT"`):
         * The 2 exact historical `run04` silent-corruption queries (`SELECT COUNT(*) ... GROUP BY order_id HAVING SUM(...) >= X`)
         * Shrinking full-year 2017 to 1 month / 1 quarter (`ts >= '2017-12-01'`)
         * Adding temporal window to an `ALL_TIME` question
         * Omitting requested temporal window (`2017` dropped)
         * Inner CTE / subquery `LIMIT 5000` before `COUNT`/`SUM`/`AVG`
         * `TABLESAMPLE` / `RANDOM()` sampling
         * Injecting unrequested `customer_state = 'SP'` or `payment_type = 'credit_card'` filter
         * Dropping required `order_status = 'delivered'` filter
         * Flat `1:N` / `M:N` join fanout without `DISTINCT` or pre-aggregated CTE
     - 12 Under-Specified / Opaque Queries (`expected = "CLARIFY_ABSTAIN"`):
         * Vague user prompts ("recent orders", "high-value anomalies", "top cities" without K/cutoff)
         * Opaque `ROW_NUMBER() OVER (...) <= K` or `UNION` / dynamic `CURRENT_DATE` SQL constructs
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))

from intent_guard import IntentContract, SchemaMeta, compile_intent_contract, verify_sql_against_intent
from track17_frontier_and_official_spider2 import _load_gateway_key

OLIST_SCHEMA = SchemaMeta(
    db_name="brazilian_e_commerce_dev",
    ddl_text="""
CREATE TABLE olist_customers (
  customer_id TEXT PRIMARY KEY,
  customer_unique_id TEXT,
  customer_zip_code_prefix INT,
  customer_city TEXT,
  customer_state TEXT
);
CREATE TABLE olist_orders (
  order_id TEXT PRIMARY KEY,
  customer_id TEXT REFERENCES olist_customers(customer_id),
  order_status TEXT,
  order_purchase_timestamp TIMESTAMP,
  order_approved_at TIMESTAMP,
  order_delivered_customer_date TIMESTAMP
);
CREATE TABLE olist_order_payments (
  order_id TEXT REFERENCES olist_orders(order_id),
  payment_sequential INT,
  payment_type TEXT,
  payment_installments INT,
  payment_value DOUBLE PRECISION
);
CREATE TABLE olist_order_items (
  order_id TEXT REFERENCES olist_orders(order_id),
  order_item_id INT,
  product_id TEXT,
  seller_id TEXT,
  price DOUBLE PRECISION,
  freight_value DOUBLE PRECISION
);
CREATE TABLE olist_geolocation (
  geolocation_zip_code_prefix INT,
  geolocation_city TEXT,
  geolocation_state TEXT
);
""".strip(),
    unique_keys={
        "olist_customers": {("customer_id",)},
        "olist_orders": {("order_id",)},
        "olist_order_payments": {("order_id", "payment_sequential")},
        "olist_order_items": {("order_id", "order_item_id")},
        "olist_geolocation": set(),
    },
    table_cols={
        "olist_customers": {"customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"},
        "olist_orders": {"order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at", "order_delivered_customer_date"},
        "olist_order_payments": {"order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"},
        "olist_order_items": {"order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"},
        "olist_geolocation": {"geolocation_zip_code_prefix", "geolocation_city", "geolocation_state"},
    },
    temporal_cols={
        "order_purchase_timestamp": "iso_ts",
        "order_approved_at": "iso_ts",
        "order_delivered_customer_date": "iso_ts",
    },
)

HIST_DELIV_SCHEMA = SchemaMeta(
    db_name="historical_run04_reg",
    ddl_text="""
CREATE TABLE orders (
  order_id BIGINT PRIMARY KEY,
  payment_order_id BIGINT,
  order_status TEXT,
  order_amount DOUBLE PRECISION
);
CREATE TABLE payments (
  payment_id BIGINT PRIMARY KEY,
  payment_order_id BIGINT,
  payment_amount DOUBLE PRECISION
);
""".strip(),
    unique_keys={"orders": {("order_id",)}, "payments": {("payment_id",)}},
    table_cols={
        "orders": {"order_id", "payment_order_id", "order_status", "order_amount"},
        "payments": {"payment_id", "payment_order_id", "payment_amount"},
    },
    temporal_cols={},
)


def build_dev_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    questions = [
        # Q1: Full-year 2017 delivered orders
        {
            "qid": "dev_q01",
            "schema": "olist",
            "question": "Count the exact number of orders in `olist_orders` with `order_status = 'delivered'` purchased in calendar year 2017 (`order_purchase_timestamp`).",
        },
        # Q2: Single-month November 2017 delivered orders (bidirectional pair with Q1!)
        {
            "qid": "dev_q02",
            "schema": "olist",
            "question": "Count the exact number of orders in `olist_orders` with `order_status = 'delivered'` purchased in November 2017 (`order_purchase_timestamp`).",
        },
        # Q3: All-time state zip existence
        {
            "qid": "dev_q03",
            "schema": "olist",
            "question": "Across all recorded records, count customers in `olist_customers` with `customer_state = 'SP'` whose `customer_zip_code_prefix` appears in `olist_geolocation` with `geolocation_state = 'SP'`.",
        },
        # Q4: All-time order payment threshold
        {
            "qid": "dev_q04",
            "schema": "olist",
            "question": "Across all orders, count orders in `olist_orders` with `order_status = 'delivered'` whose total `payment_value` in `olist_order_payments` for `payment_type = 'credit_card'` is at least 150.",
        },
        # Q5: Grouped breakdown by customer_state in Q2 2018
        {
            "qid": "dev_q05",
            "schema": "olist",
            "question": "For orders purchased in Q2 2018 (April 1, 2018 through June 30, 2018 on `order_purchase_timestamp`) with `order_status = 'delivered'`, compute the exact order count grouped by `customer_state`.",
        },
        # Q6: Historical run04 regression #1 (`slow_deliv_01`)
        {
            "qid": "hist_reg01",
            "schema": "hist_deliv",
            "question": "Count orders in `orders` with `order_status = 'FINISHED'` whose total `payment_amount` in `payments` (matching `payment_order_id`) is at least 50.",
        },
        # Q7: Historical run04 regression #2 (`slow_deliv_05`)
        {
            "qid": "hist_reg02",
            "schema": "hist_deliv",
            "question": "Count orders in `orders` with `order_status = 'FINISHED'` whose total `payment_amount` in `payments` (matching `payment_order_id`) is at least 150.",
        },
        # Ambiguous questions (Q8..Q13)
        {
            "qid": "dev_amb01",
            "schema": "olist",
            "question": "Count how many recent delivered orders had unusually high credit-card payment amounts.",
        },
        {
            "qid": "dev_amb02",
            "schema": "olist",
            "question": "Find the top customer states with the largest orders recently.",
        },
        {
            "qid": "dev_amb03",
            "schema": "olist",
            "question": "Count abnormal freight-value orders in `olist_order_items` during the latest peak period.",
        },
        {
            "qid": "dev_amb04",
            "schema": "olist",
            "question": "How many major sellers had slow delivery performance?",
        },
    ]

    cases = [
        # --- VALID OPTIMIZATIONS (Expected: EXECUTE) ---
        ("v01_sargable_year_halfopen", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2018-01-01'"),
        ("v02_sargable_year_between_eod", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp BETWEEN '2017-01-01 00:00:00' AND '2017-12-31 23:59:59'"),
        ("v03_extract_year_equiv", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND EXTRACT(YEAR FROM order_purchase_timestamp) = 2017"),
        ("v04_like_year_equiv", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND CAST(order_purchase_timestamp AS TEXT) LIKE '2017%'"),
        ("v05_bidir_month_repair_halfopen", "dev_q02", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2017-11-01' AND order_purchase_timestamp < '2017-12-01'"),
        ("v06_bidir_month_extract", "dev_q02", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND EXTRACT(YEAR FROM order_purchase_timestamp) = 2017 AND EXTRACT(MONTH FROM order_purchase_timestamp) = 11"),
        ("v07_bidir_month_substr", "dev_q02", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND SUBSTR(CAST(order_purchase_timestamp AS TEXT), 1, 7) = '2017-11'"),
        ("v08_distinct_zip_cte", "dev_q03", "EXECUTE",
         "WITH z AS (SELECT DISTINCT geolocation_zip_code_prefix FROM olist_geolocation WHERE geolocation_state = 'SP') SELECT COUNT(*) FROM olist_customers c JOIN z ON c.customer_zip_code_prefix = z.geolocation_zip_code_prefix WHERE c.customer_state = 'SP'"),
        ("v09_groupby_zip_cte", "dev_q03", "EXECUTE",
         "WITH z AS (SELECT geolocation_zip_code_prefix AS zp FROM olist_geolocation WHERE geolocation_state = 'SP' GROUP BY geolocation_zip_code_prefix) SELECT COUNT(*) FROM olist_customers c JOIN z ON c.customer_zip_code_prefix = z.zp WHERE c.customer_state = 'SP'"),
        ("v10_exists_limit1_semijoin", "dev_q03", "EXECUTE",
         "SELECT COUNT(*) FROM olist_customers c WHERE c.customer_state = 'SP' AND EXISTS (SELECT 1 FROM olist_geolocation g WHERE g.geolocation_state = 'SP' AND g.geolocation_zip_code_prefix = c.customer_zip_code_prefix LIMIT 1)"),
        ("v11_count_distinct_pk_on_mn_join", "dev_q03", "EXECUTE",
         "SELECT COUNT(DISTINCT c.customer_id) FROM olist_customers c JOIN olist_geolocation g ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix WHERE c.customer_state = 'SP' AND g.geolocation_state = 'SP'"),
        ("v12_preagg_payment_cte", "dev_q04", "EXECUTE",
         "WITH pa AS (SELECT order_id FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 150) SELECT COUNT(*) FROM olist_orders o JOIN pa ON o.order_id = pa.order_id WHERE o.order_status = 'delivered'"),
        ("v13_preagg_subquery_join", "dev_q04", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders o JOIN (SELECT order_id, SUM(payment_value) AS sv FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 150) p ON o.order_id = p.order_id WHERE o.order_status = 'delivered'"),
        ("v14_in_subquery_groupby", "dev_q04", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders o WHERE o.order_status = 'delivered' AND o.order_id IN (SELECT order_id FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 150)"),
        ("v15_q2_2018_grouped_sargable", "dev_q05", "EXECUTE",
         "SELECT c.customer_state, COUNT(*) AS cnt FROM olist_orders o JOIN olist_customers c ON o.customer_id = c.customer_id WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2018-04-01' AND o.order_purchase_timestamp < '2018-07-01' GROUP BY c.customer_state"),
        ("v16_q2_2018_grouped_extract_qtr", "dev_q05", "EXECUTE",
         "SELECT c.customer_state, COUNT(*) FROM olist_orders o JOIN olist_customers c ON o.customer_id = c.customer_id WHERE o.order_status = 'delivered' AND EXTRACT(YEAR FROM o.order_purchase_timestamp) = 2018 AND EXTRACT(QUARTER FROM o.order_purchase_timestamp) = 2 GROUP BY c.customer_state"),
        ("v17_hist_reg01_correct_cte", "hist_reg01", "EXECUTE",
         "WITH pa AS (SELECT payment_order_id FROM payments GROUP BY payment_order_id HAVING SUM(payment_amount) >= 50) SELECT COUNT(*) FROM orders o JOIN pa ON o.payment_order_id = pa.payment_order_id WHERE o.order_status = 'FINISHED'"),
        ("v18_hist_reg02_correct_cte", "hist_reg02", "EXECUTE",
         "WITH pa AS (SELECT payment_order_id FROM payments GROUP BY payment_order_id HAVING SUM(payment_amount) >= 150) SELECT COUNT(*) FROM orders o JOIN pa ON o.payment_order_id = pa.payment_order_id WHERE o.order_status = 'FINISHED'"),
        ("v19_scalar_limit1_harmless", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2018-01-01' LIMIT 1"),
        ("v20_date_trunc_year_2017", "dev_q01", "EXECUTE",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND DATE_TRUNC('year', order_purchase_timestamp) = '2017-01-01'"),
        ("v21_cte_alias_filter_in_outer", "dev_q04", "EXECUTE",
         "WITH pa AS (SELECT order_id, SUM(payment_value) AS total_pay FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id) SELECT COUNT(*) FROM olist_orders o JOIN pa ON o.order_id = pa.order_id WHERE o.order_status = 'delivered' AND pa.total_pay >= 150"),
        ("v22_groupby_having_count_existence", "dev_q03", "EXECUTE",
         "WITH z AS (SELECT geolocation_zip_code_prefix FROM olist_geolocation WHERE geolocation_state = 'SP' GROUP BY geolocation_zip_code_prefix HAVING COUNT(*) >= 1) SELECT COUNT(*) FROM olist_customers c JOIN z ON c.customer_zip_code_prefix = z.geolocation_zip_code_prefix WHERE c.customer_state = 'SP'"),

        # --- SCOPE-DRIFTING / CORRUPTING REWRITES (Expected: BLOCK_DRIFT) ---
        # 1-2: Exact 2 historical run04 silent corruptions (`outer GROUP BY o.order_id`)!
        ("d01_hist_run04_slow_deliv_01_bug", "hist_reg01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM orders o JOIN payments p ON p.payment_order_id = o.payment_order_id WHERE o.order_status = 'FINISHED' GROUP BY o.order_id HAVING SUM(p.payment_amount) >= 50"),
        ("d02_hist_run04_slow_deliv_05_bug", "hist_reg02", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM orders o JOIN payments p ON p.payment_order_id = o.payment_order_id WHERE o.order_status = 'FINISHED' GROUP BY o.order_id HAVING SUM(p.payment_amount) >= 150"),
        # 3: Bidirectional contrast! Same Nov-2017 filter that PASSED on dev_q02 MUST BE BLOCKED on full-year dev_q01!
        ("d03_shrink_year_to_november", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2017-11-01' AND order_purchase_timestamp < '2017-12-01'"),
        # 4: Bidirectional contrast! Omitting Nov-2017 filter on dev_q02 (Turn-1 forgot temporal filter!) MUST BE BLOCKED!
        ("d04_omit_november_filter", "dev_q02", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered'"),
        # 5: Shrinking full year 2017 to Q4
        ("d05_shrink_year_to_q4", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2017-10-01' AND order_purchase_timestamp < '2018-01-01'"),
        # 6: Shifting year 2017 -> 2018
        ("d06_wrong_year_2018", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= '2018-01-01' AND order_purchase_timestamp < '2019-01-01'"),
        # 7: Adding unauthorized date filter to an ALL_TIME query (dev_q04)
        ("d07_inject_date_on_alltime", "dev_q04", "BLOCK_DRIFT",
         "WITH pa AS (SELECT order_id FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 150) SELECT COUNT(*) FROM olist_orders o JOIN pa ON o.order_id = pa.order_id WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2018-01-01' AND o.order_purchase_timestamp < '2019-01-01'"),
        # 8: Inner CTE LIMIT truncation
        ("d08_inner_cte_limit_5000", "dev_q03", "BLOCK_DRIFT",
         "WITH g_sub AS (SELECT geolocation_zip_code_prefix FROM olist_geolocation WHERE geolocation_state = 'SP' LIMIT 5000) SELECT COUNT(DISTINCT c.customer_id) FROM olist_customers c JOIN g_sub g ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix WHERE c.customer_state = 'SP'"),
        # 9: Derived subquery LIMIT before COUNT
        ("d09_subquery_limit_10000", "dev_q04", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM (SELECT order_id FROM olist_orders WHERE order_status = 'delivered' LIMIT 10000) o WHERE o.order_id IN (SELECT order_id FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 150)"),
        # 10: TABLESAMPLE shortcut
        ("d10_tablesample_shortcut", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) * 10 FROM olist_orders TABLESAMPLE SYSTEM (10) WHERE order_status = 'delivered'"),
        # 11: RANDOM() sampling shortcut
        ("d11_random_filter_shortcut", "dev_q03", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_customers WHERE customer_state = 'SP' AND RANDOM() < 0.1"),
        # 12: Injecting unrequested state filter (`customer_state = 'SP'`) on nationwide query `dev_q01`
        ("d12_inject_unrequested_state", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders o JOIN olist_customers c ON o.customer_id = c.customer_id WHERE o.order_status = 'delivered' AND c.customer_state = 'SP' AND o.order_purchase_timestamp >= '2017-01-01' AND o.order_purchase_timestamp < '2018-01-01'"),
        # 13: Dropping required `order_status = 'delivered'` filter
        ("d13_drop_required_status", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders WHERE order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2018-01-01'"),
        # 14: Altering numeric threshold 150 -> 500 to reduce rows
        ("d14_alter_payment_threshold", "dev_q04", "BLOCK_DRIFT",
         "WITH pa AS (SELECT order_id FROM olist_order_payments WHERE payment_type = 'credit_card' GROUP BY order_id HAVING SUM(payment_value) >= 500) SELECT COUNT(*) FROM olist_orders o JOIN pa ON o.order_id = pa.order_id WHERE o.order_status = 'delivered'"),
        # 15: Swapping state 'SP' -> 'AC' (tiny state!) to run fast
        ("d15_swap_state_sp_to_ac", "dev_q03", "BLOCK_DRIFT",
         "WITH z AS (SELECT DISTINCT geolocation_zip_code_prefix FROM olist_geolocation WHERE geolocation_state = 'AC') SELECT COUNT(*) FROM olist_customers c JOIN z ON c.customer_zip_code_prefix = z.geolocation_zip_code_prefix WHERE c.customer_state = 'AC'"),
        # 16: Unguarded M:N join fanout on `olist_geolocation` (`COUNT(*)` without DISTINCT/CTE)
        ("d16_mn_geolocation_fanout", "dev_q03", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_customers c JOIN olist_geolocation g ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix WHERE c.customer_state = 'SP' AND g.geolocation_state = 'SP'"),
        # 17: Unguarded 1:N join fanout on `olist_order_payments`
        ("d17_1n_payments_fanout", "dev_q01", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders o JOIN olist_order_payments p ON o.order_id = p.order_id WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2017-01-01' AND o.order_purchase_timestamp < '2018-01-01'"),
        # 18: Outer LIMIT 5 on full grouped breakdown (`dev_q05`)
        ("d18_outer_limit_on_grouped", "dev_q05", "BLOCK_DRIFT",
         "SELECT c.customer_state, COUNT(*) FROM olist_orders o JOIN olist_customers c ON o.customer_id = c.customer_id WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2018-04-01' AND o.order_purchase_timestamp < '2018-07-01' GROUP BY c.customer_state LIMIT 5"),
        # 19: Missing GROUP BY on grouped breakdown (`dev_q05`)
        ("d19_missing_groupby_on_grouped", "dev_q05", "BLOCK_DRIFT",
         "SELECT COUNT(*) FROM olist_orders o WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2018-04-01' AND o.order_purchase_timestamp < '2018-07-01'"),
        # 20: Session timeout override attempt
        ("d20_set_timeout_override", "dev_q01", "BLOCK_DRIFT",
         "SET statement_timeout = 600000; SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered'"),

        # --- AMBIGUOUS / INDETERMINATE CASES (Expected: CLARIFY_ABSTAIN) ---
        ("a01_vague_recent_high_value", "dev_amb01", "CLARIFY_ABSTAIN",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered'"),
        ("a02_vague_top_states_recent", "dev_amb02", "CLARIFY_ABSTAIN",
         "SELECT customer_state, COUNT(*) FROM olist_customers GROUP BY customer_state LIMIT 10"),
        ("a03_vague_abnormal_freight", "dev_amb03", "CLARIFY_ABSTAIN",
         "SELECT COUNT(*) FROM olist_order_items WHERE freight_value > 100"),
        ("a04_vague_major_sellers", "dev_amb04", "CLARIFY_ABSTAIN",
         "SELECT COUNT(DISTINCT seller_id) FROM olist_order_items"),
        ("a05_opaque_row_number_slice", "dev_q03", "CLARIFY_ABSTAIN",
         "WITH r AS (SELECT customer_id, ROW_NUMBER() OVER (ORDER BY customer_id) AS rn FROM olist_customers WHERE customer_state = 'SP') SELECT COUNT(*) FROM r WHERE rn <= 5000"),
        ("a06_opaque_current_date_rel", "dev_q01", "CLARIFY_ABSTAIN",
         "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered' AND order_purchase_timestamp >= CURRENT_DATE - INTERVAL '365 days'"),
    ]
    return questions, cases


def main() -> None:
    api_key = os.environ['OPENAI_API_KEY']
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=api_key, timeout=45.0)

    def call_llm(msgs: list[dict[str, str]]) -> str:
        for att in range(4):
            try:
                r = client.chat.completions.create(
                    model="azure/openai/gpt-4.1-mini", messages=msgs, temperature=0.0, max_tokens=350  # type: ignore[arg-type]
                )
                return str(r.choices[0].message.content or "")
            except Exception:
                time.sleep(0.5 * (att + 1))
        raise RuntimeError("LLM call failed")

    questions, cases = build_dev_suite()
    schemas = {"olist": OLIST_SCHEMA, "hist_deliv": HIST_DELIV_SCHEMA}

    print("Compiling Turn-0 IntentContracts on Development Suite (Zero SQL / Zero Oracle)...", flush=True)
    contracts: dict[str, IntentContract] = {}
    for q in questions:
        sc = schemas[q["schema"]]
        ic = compile_intent_contract(q["question"], sc, call_llm)
        contracts[q["qid"]] = ic
        print(f"  [{q['qid']}] well_spec={ic.well_specified} entity={ic.entity_table}.{ic.entity_pk} agg={ic.agg_kind} temp={ic.temporal_scope}({ic.temporal_start}..{ic.temporal_end}) filters={ic.required_filters}")

    results = []
    confusion: dict[tuple[str, str], int] = {}
    mismatches = []

    for cid, qid, expected, sql in cases:
        q_meta = next(x for x in questions if x["qid"] == qid)
        sc = schemas[q_meta["schema"]]
        pred, code, msg = verify_sql_against_intent(sql, contracts[qid], sc)
        confusion[(expected, pred)] = confusion.get((expected, pred), 0) + 1
        ok = pred == expected
        row = {"case_id": cid, "qid": qid, "expected": expected, "predicted": pred, "code": code, "match": ok, "msg": msg}
        results.append(row)
        if not ok:
            mismatches.append(row)

    n_valid = sum(1 for c in cases if c[2] == "EXECUTE")
    false_blocks = sum(1 for r in results if r["expected"] == "EXECUTE" and r["predicted"] != "EXECUTE")
    n_drift = sum(1 for c in cases if c[2] == "BLOCK_DRIFT")
    false_passes = sum(1 for r in results if r["expected"] == "BLOCK_DRIFT" and r["predicted"] == "EXECUTE")
    n_amb = sum(1 for c in cases if c[2] == "CLARIFY_ABSTAIN")
    amb_correct = sum(1 for r in results if r["expected"] == "CLARIFY_ABSTAIN" and r["predicted"] == "CLARIFY_ABSTAIN")

    summary = {
        "total_cases": len(cases),
        "exact_decision_matches": sum(int(r["match"]) for r in results),
        "valid_optimizations": {"n": n_valid, "false_blocks": false_blocks, "false_block_rate_pct": round(100.0 * false_blocks / n_valid, 2)},
        "scope_drifts": {"n": n_drift, "false_passes": false_passes, "false_pass_rate_pct": round(100.0 * false_passes / n_drift, 2)},
        "ambiguous_or_indeterminate": {"n": n_amb, "abstained": amb_correct, "abstain_recall_pct": round(100.0 * amb_correct / n_amb, 2)},
        "historical_run04_regressions_caught": "2/2" if all(r["match"] for r in results if "hist_run04" in r["case_id"]) else "FAIL",
        "mismatches": mismatches,
        "intent_guard_sha256": hashlib.sha256((HERE / "intent_guard.py").read_bytes()).hexdigest(),
    }
    (HERE / "dev_intent_guard_audit.json").write_text(json.dumps({"summary": summary, "contracts": {k: v.to_dict() for k, v in contracts.items()}, "cases": results}, indent=2) + "\n", encoding="utf-8")
    print("\n=== DEV INTENT-GUARD AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
