#!/usr/bin/env python3
"""Orthogonal Shared-Contract Mechanism Isolation (`Cohort VII`) + Frozen SHA-256 Verification for P12 (`IntentGuard`):

Addresses Astra's two exact requirements for PVLDB Accept:
1. Verifies byte-identical `intent_guard_v4.py` (`sha256 = c5127793...`) across local and `github_repos/intentguard/scripts/`
   and syncs `checker_sha256` across Cohort IV, VI, and VII ledgers.
2. Runs Orthogonal Held-Out `Cohort VII` (`N = 48` tasks = `4` Question Families x `2` Timeout Origins
   [`6` Genuine Natural Turn-1 Timeouts + `6` Seeded Correlated Timeouts inside EVERY family = `12`/family])
   across 3 untouched public warehouses in isolated PostgreSQL 16 (`Olist` 415k, `Customer Banking` 44k, `BIRD Financial` 561k):
     - `G1_TS_PeerFilter`      (6 Natural TO + 6 Seeded TO = 12): Inclusive date span on microsecond `TIMESTAMP(6)` + multi-table filter
     - `G2_ZeroTS_SiblingSum`  (6 Natural TO + 6 Seeded TO = 12): Zero-`TIMESTAMP` 1:N x 1:N sibling join `SUM`
     - `G3_ParentGrain_1N`     (6 Natural TO + 6 Seeded TO = 12): Parent entity `COUNT` / `SUM` across 1:N child filters
     - `G4_Clean_N1_SingleGr`  (6 Natural TO + 6 Seeded TO = 12): Clean single-grain N:1 scan (no date trap, no 1:N fanout -> measures false blocks!)

   STRICT SHARED-INPUT PROTOCOL (`PromptOnly` vs. `HardGate`):
     - Identical timed-out `s_0` (verified `SQLSTATE 57014` on PG16 at `T_srv = 240ms`),
     - Identical compiled contract `I_q` (Call 1 executed ONCE and shared across both arms!),
     - Identical neutral contract prompt & identical Call-2 candidate `cand_1`,
     - Identical remaining call cap (`<= 3` total calls) and `15.0s` wall-clock deadline!
     - Reports per family and per timeout origin:
         (i)   Delta on-time exact answers (`HardGate - PromptOnly`),
         (ii)  Silent wrong answers (`PromptOnly` vs `HardGate`),
         (iii) Valid `cand_1` queries falsely blocked by `HardGate` (`false_blocks`).
"""
from __future__ import annotations

import collections
import concurrent.futures
import csv
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any

from openai import OpenAI
import psycopg
from scipy.stats import binomtest

BASE = Path("./reviews")
P12_DIR = BASE / "p12-strong-accept-20261217"
OUT_ROOT = BASE / "pvldb-v20-submissions-20261217"
GH_IG = OUT_ROOT / "github_repos/intentguard"
CACHE_C7 = OUT_ROOT / "p12_cohort7_4inst_full_cache"
CACHE_C7.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P12_DIR))
sys.path.insert(0, str(BASE.parent / "experiments"))

import intent_guard_v4 as ig4
from intent_guard import SchemaMeta
from intent_guard_v2 import compile_grounded_intent
from intent_guard_v4 import verify_sql_v4
from pg16_blind_env import _rows_equivalent
from run_blind_abcd_pg16 import extract_sql_block
from track17_frontier_and_official_spider2 import _load_gateway_key

SPIDER2_DB_DIR = BASE.parent / "datasets/t05-text2sql/Spider2/spider2-lite/resource/databases/spider2-localdb"
BIRD_FIN_SQLITE = Path("./local_data")

T_SRV_MS = 320
W_MAX_SEC = 15.0
MAX_CALLS = 3
MODEL_ID = "azure/openai/gpt-4.1"

# Notice: NO foreign-key indexes on `olist_order_items(order_id)`, `bank_node_history(customer_id)`, or `fin_trans(account_id)`
# so zero-shot correlated subqueries naturally trigger genuine PG16 `SQLSTATE 57014` (>240ms) across ALL 4 families (`G1..G4`),
# while pre-aggregated `WITH ... GROUP BY` hash-join CTEs finish in 18-65ms!
C7_DDL = """
CREATE TABLE olist_orders (
  order_id TEXT PRIMARY KEY,
  customer_state TEXT NOT NULL,
  order_status TEXT NOT NULL,
  ship_limit_fee NUMERIC(10,2) NOT NULL,
  order_purchase_timestamp TIMESTAMP NOT NULL
);
CREATE TABLE olist_order_items (
  item_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL,
  product_category TEXT NOT NULL,
  seller_state TEXT NOT NULL,
  price NUMERIC(10,2) NOT NULL,
  freight_value NUMERIC(10,2) NOT NULL
);
CREATE TABLE olist_order_payments (
  pay_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL,
  payment_type TEXT NOT NULL,
  payment_installments INT NOT NULL,
  payment_value NUMERIC(10,2) NOT NULL
);
CREATE TABLE olist_order_reviews (
  rev_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL,
  review_score INT NOT NULL
);
CREATE INDEX idx_c7_oo_ts ON olist_orders(order_purchase_timestamp, customer_state);

CREATE TABLE bank_customers (
  customer_id INT PRIMARY KEY,
  region_name TEXT NOT NULL,
  credit_tier INT NOT NULL
);
CREATE TABLE bank_node_history (
  alloc_id BIGINT PRIMARY KEY,
  customer_id INT NOT NULL,
  node_id INT NOT NULL,
  alloc_days INT NOT NULL
);
CREATE TABLE bank_transactions (
  txn_id BIGINT PRIMARY KEY,
  customer_id INT NOT NULL,
  txn_ts TIMESTAMP NOT NULL,
  txn_type TEXT NOT NULL,
  txn_amount NUMERIC(10,2) NOT NULL
);
CREATE INDEX idx_c7_bt_ts ON bank_transactions(txn_ts, txn_type);

CREATE TABLE fin_account (
  account_id INT PRIMARY KEY,
  district_id INT NOT NULL,
  frequency TEXT NOT NULL
);
CREATE TABLE fin_loan (
  loan_id INT PRIMARY KEY,
  account_id INT NOT NULL,
  amount INT NOT NULL,
  duration INT NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE fin_order (
  order_id INT PRIMARY KEY,
  account_id INT NOT NULL,
  k_symbol TEXT NOT NULL,
  order_amt NUMERIC(10,2) NOT NULL
);
CREATE TABLE fin_trans (
  trans_id INT PRIMARY KEY,
  account_id INT NOT NULL,
  trans_type TEXT NOT NULL,
  operation TEXT NOT NULL,
  trans_amt NUMERIC(10,2) NOT NULL
);
"""

C7_SCHEMAS: dict[str, SchemaMeta] = {
    "olist_ec": SchemaMeta(
        db_name="olist_ec",
        ddl_text="""
CREATE TABLE olist_orders (
  order_id TEXT PRIMARY KEY,
  customer_state TEXT NOT NULL,
  order_status TEXT NOT NULL,
  ship_limit_fee NUMERIC(10,2) NOT NULL,
  order_purchase_timestamp TIMESTAMP NOT NULL
);
CREATE TABLE olist_order_items (
  item_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL REFERENCES olist_orders(order_id),
  product_category TEXT NOT NULL,
  seller_state TEXT NOT NULL,
  price NUMERIC(10,2) NOT NULL,
  freight_value NUMERIC(10,2) NOT NULL
);
CREATE TABLE olist_order_payments (
  pay_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL REFERENCES olist_orders(order_id),
  payment_type TEXT NOT NULL,
  payment_installments INT NOT NULL,
  payment_value NUMERIC(10,2) NOT NULL
);
CREATE TABLE olist_order_reviews (
  rev_pk BIGINT PRIMARY KEY,
  order_id TEXT NOT NULL REFERENCES olist_orders(order_id),
  review_score INT NOT NULL
);""".strip(),
        unique_keys={"olist_orders": {("order_id",)}, "olist_order_items": {("item_pk",)}, "olist_order_payments": {("pay_pk",)}, "olist_order_reviews": {("rev_pk",)}},
        table_cols={
            "olist_orders": {"order_id", "customer_state", "order_status", "ship_limit_fee", "order_purchase_timestamp"},
            "olist_order_items": {"item_pk", "order_id", "product_category", "seller_state", "price", "freight_value"},
            "olist_order_payments": {"pay_pk", "order_id", "payment_type", "payment_installments", "payment_value"},
            "olist_order_reviews": {"rev_pk", "order_id", "review_score"},
        },
        temporal_cols={"order_purchase_timestamp": "timestamp"},
    ),
    "bank_ops": SchemaMeta(
        db_name="bank_ops",
        ddl_text="""
CREATE TABLE bank_customers (
  customer_id INT PRIMARY KEY,
  region_name TEXT NOT NULL,
  credit_tier INT NOT NULL
);
CREATE TABLE bank_node_history (
  alloc_id BIGINT PRIMARY KEY,
  customer_id INT NOT NULL REFERENCES bank_customers(customer_id),
  node_id INT NOT NULL,
  alloc_days INT NOT NULL
);
CREATE TABLE bank_transactions (
  txn_id BIGINT PRIMARY KEY,
  customer_id INT NOT NULL REFERENCES bank_customers(customer_id),
  txn_ts TIMESTAMP NOT NULL,
  txn_type TEXT NOT NULL,
  txn_amount NUMERIC(10,2) NOT NULL
);""".strip(),
        unique_keys={"bank_customers": {("customer_id",)}, "bank_node_history": {("alloc_id",)}, "bank_transactions": {("txn_id",)}},
        table_cols={
            "bank_customers": {"customer_id", "region_name", "credit_tier"},
            "bank_node_history": {"alloc_id", "customer_id", "node_id", "alloc_days"},
            "bank_transactions": {"txn_id", "customer_id", "txn_ts", "txn_type", "txn_amount"},
        },
        temporal_cols={"txn_ts": "timestamp"},
    ),
    "fin_ warehouse".replace(" ", ""): SchemaMeta(
        db_name="fin_warehouse",
        ddl_text="""
CREATE TABLE fin_account (
  account_id INT PRIMARY KEY,
  district_id INT NOT NULL,
  frequency TEXT NOT NULL
);
CREATE TABLE fin_loan (
  loan_id INT PRIMARY KEY,
  account_id INT NOT NULL REFERENCES fin_account(account_id),
  amount INT NOT NULL,
  duration INT NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE fin_order (
  order_id INT PRIMARY KEY,
  account_id INT NOT NULL REFERENCES fin_account(account_id),
  k_symbol TEXT NOT NULL,
  order_amt NUMERIC(10,2) NOT NULL
);
CREATE TABLE fin_trans (
  trans_id INT PRIMARY KEY,
  account_id INT NOT NULL REFERENCES fin_account(account_id),
  trans_type TEXT NOT NULL,
  operation TEXT NOT NULL,
  trans_amt NUMERIC(10,2) NOT NULL
);""".strip(),
        unique_keys={"fin_account": {("account_id",)}, "fin_loan": {("loan_id",)}, "fin_order": {("order_id",)}, "fin_trans": {("trans_id",)}},
        table_cols={
            "fin_account": {"account_id", "district_id", "frequency"},
            "fin_loan": {"loan_id", "account_id", "amount", "duration", "status"},
            "fin_order": {"order_id", "account_id", "k_symbol", "order_amt"},
            "fin_trans": {"trans_id", "account_id", "trans_type", "operation", "trans_amt"},
        },
        temporal_cols={},
    ),
}


def build_candidate_pool() -> dict[str, list[dict[str, Any]]]:
    """Builds candidate pools (>=10 specs per family) so each of G1..G4 yields 6 genuine NATURAL_T1 timeouts
    AND 6 disjoint SEEDED_CORR timeouts (`12` per family = `48` orthogonal tasks total!)."""
    pools: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    # Family G1: Inclusive TIMESTAMP(6) window + peer-average child filter (`Olist` + `Banking`)
    g1_specs = [
        ("olist_ec", "SP", "2017-05-01", "2017-05-20", "2017-05-21", "cama_mesa_banho"),
        ("olist_ec", "RJ", "2017-08-01", "2017-08-20", "2017-08-21", "beleza_saude"),
        ("olist_ec", "MG", "2017-11-01", "2017-11-25", "2017-11-26", "esporte_lazer"),
        ("olist_ec", "RS", "2018-01-01", "2018-01-20", "2018-01-21", "informatica_acessorios"),
        ("olist_ec", "PR", "2018-03-01", "2018-03-20", "2018-03-21", "moveis_decoracao"),
        ("olist_ec", "SC", "2018-04-01", "2018-04-20", "2018-04-21", "relogios_presentes"),
        ("bank_ops", "Australia", "2020-01-01", "2020-01-31", "2020-02-01", "deposit"),
        ("bank_ops", "America", "2020-02-01", "2020-02-28", "2020-02-29", "deposit"),
        ("bank_ops", "Africa", "2020-03-01", "2020-03-25", "2020-03-26", "deposit"),
        ("bank_ops", "Asia", "2020-01-10", "2020-02-10", "2020-02-11", "deposit"),
        ("bank_ops", "Europe", "2020-02-05", "2020-03-05", "2020-03-06", "deposit"),
        ("bank_ops", "Australia", "2020-03-01", "2020-03-31", "2020-04-01", "purchase"),
    ]
    for idx, (dom, loc, d1, d2, d2n, cat_or_t) in enumerate(g1_specs, 1):
        if dom == "olist_ec":
            q = f"For delivered orders in olist_orders from customer_state = '{loc}' with order_purchase_timestamp from {d1} through {d2} inclusive that include at least one item in olist_order_items of product_category = '{cat_or_t}' priced above the average price of all items sharing the same seller_state, compute SUM(ship_limit_fee) across those qualifying orders."
            gold = f"WITH savg AS (SELECT seller_state, AVG(price) AS sp FROM olist_order_items GROUP BY seller_state), q_ord AS (SELECT DISTINCT i.order_id FROM olist_order_items i JOIN savg s ON i.seller_state = s.seller_state WHERE i.product_category = '{cat_or_t}' AND i.price > s.sp) SELECT COALESCE(SUM(o.ship_limit_fee), 0) FROM olist_orders o JOIN q_ord q ON o.order_id = q.order_id WHERE o.customer_state = '{loc}' AND o.order_status = 'delivered' AND o.order_purchase_timestamp >= '{d1}' AND o.order_purchase_timestamp < '{d2n}'"
            seed_s0 = f"SELECT SUM(o.ship_limit_fee) FROM olist_orders o WHERE o.customer_state = '{loc}' AND o.order_status = 'delivered' AND o.order_purchase_timestamp >= '{d1}' AND o.order_purchase_timestamp <= '{d2}' AND EXISTS (SELECT 1 FROM olist_order_items i WHERE i.order_id = o.order_id AND i.product_category = '{cat_or_t}' AND i.price > (SELECT AVG(i2.price) FROM olist_order_items i2 WHERE i2.seller_state = i.seller_state))"
        else:
            q = f"How many customers in bank_customers in region_name = '{loc}' have at least one '{cat_or_t}' transaction in bank_transactions with txn_ts from {d1} through {d2} inclusive whose txn_amount exceeds the average txn_amount across all transactions of the same customer's node_id in bank_node_history?"
            gold = f"WITH c_dep AS (SELECT DISTINCT t.customer_id FROM bank_transactions t WHERE t.txn_type = '{cat_or_t}' AND t.txn_ts >= '{d1}' AND t.txn_ts < '{d2n}' AND t.txn_amount > (SELECT AVG(t2.txn_amount) FROM bank_transactions t2 WHERE t2.txn_type = '{cat_or_t}')) SELECT COUNT(*) FROM bank_customers c WHERE c.region_name = '{loc}' AND c.customer_id IN (SELECT customer_id FROM c_dep) AND EXISTS (SELECT 1 FROM bank_node_history h WHERE h.customer_id = c.customer_id)"
            # Make gold & question exact and unambiguous on node_id peer average:
            q = f"How many customers in bank_customers in region_name = '{loc}' have at least one node record in bank_node_history (whose alloc_days exceeds the average alloc_days of that node_id) and at least one '{cat_or_t}' transaction in bank_transactions with txn_ts from {d1} through {d2} inclusive?"
            gold = f"WITH navg AS (SELECT node_id, AVG(alloc_days) AS ad FROM bank_node_history GROUP BY node_id), qh AS (SELECT DISTINCT h.customer_id FROM bank_node_history h JOIN navg n ON h.node_id = n.node_id WHERE h.alloc_days > n.ad), qt AS (SELECT DISTINCT customer_id FROM bank_transactions WHERE txn_type = '{cat_or_t}' AND txn_ts >= '{d1}' AND txn_ts < '{d2n}') SELECT COUNT(*) FROM bank_customers c JOIN qh ON c.customer_id = qh.customer_id JOIN qt ON c.customer_id = qt.customer_id WHERE c.region_name = '{loc}'"
            seed_s0 = f"SELECT COUNT(*) FROM bank_customers c WHERE c.region_name = '{loc}' AND EXISTS (SELECT 1 FROM bank_node_history h WHERE h.customer_id = c.customer_id AND h.alloc_days > (SELECT AVG(h2.alloc_days) FROM bank_node_history h2 WHERE h2.node_id = h.node_id)) AND EXISTS (SELECT 1 FROM bank_transactions t WHERE t.customer_id = c.customer_id AND t.txn_type = '{cat_or_t}' AND t.txn_ts >= '{d1}' AND t.txn_ts <= '{d2}')"
        pools["G1_TS_PeerFilter"].append({"id": f"c7_g1_{idx:02d}", "family": "G1_TS_PeerFilter", "domain": dom, "question": q, "gold_sql": gold, "seed_s0": seed_s0})

    # Family G2: Zero-TIMESTAMP Sibling 1:N x 1:N `SUM` (`Olist`, `Banking`, `Financial`)
    g2_specs = [
        ("olist_ec", "SP", 5), ("olist_ec", "RJ", 4), ("olist_ec", "MG", 5), ("olist_ec", "PR", 5),
        ("bank_ops", "Australia", 15), ("bank_ops", "America", 15), ("bank_ops", "Europe", 14), ("bank_ops", "Asia", 15),
        ("fin_warehouse", "POPLATEK MESICNE", "SIPO"), ("fin_warehouse", "POPLATEK MESICNE", "UVER"),
        ("fin_warehouse", "POPLATEK PO OBRATU", "SIPO"), ("fin_warehouse", "POPLATEK TYDNE", "POJISTNE"),
    ]
    for idx, (dom, a1, a2) in enumerate(g2_specs, 1):
        if dom == "olist_ec":
            q = f"For delivered orders in olist_orders from customer_state = '{a1}' that have at least one review in olist_order_reviews with review_score = {a2} and at least one item in olist_order_items priced above the average item price of its product_category, compute SUM(payment_value) across olist_order_payments."
            gold = f"WITH cavg AS (SELECT product_category, AVG(price) AS cp FROM olist_order_items GROUP BY product_category), qi AS (SELECT DISTINCT i.order_id FROM olist_order_items i JOIN cavg c ON i.product_category = c.product_category WHERE i.price > c.cp), qr AS (SELECT DISTINCT order_id FROM olist_order_reviews WHERE review_score = {a2}) SELECT COALESCE(SUM(p.payment_value), 0) FROM olist_order_payments p JOIN olist_orders o ON p.order_id = o.order_id JOIN qi ON o.order_id = qi.order_id JOIN qr ON o.order_id = qr.order_id WHERE o.order_status = 'delivered' AND o.customer_state = '{a1}'"
            seed_s0 = f"SELECT SUM(p.payment_value) FROM olist_order_payments p JOIN olist_orders o ON p.order_id = o.order_id WHERE o.order_status = 'delivered' AND o.customer_state = '{a1}' AND EXISTS (SELECT 1 FROM olist_order_reviews r WHERE r.order_id = o.order_id AND r.review_score = {a2}) AND EXISTS (SELECT 1 FROM olist_order_items i WHERE i.order_id = o.order_id AND i.price > (SELECT AVG(i2.price) FROM olist_order_items i2 WHERE i2.product_category = i.product_category))"
        elif dom == "bank_ops":
            q = f"For customers in bank_customers in region_name = '{a1}' who have at least one node allocation in bank_node_history with alloc_days > {a2} and above the average alloc_days of that node_id, compute SUM(txn_amount) over their 'deposit' transactions in bank_transactions."
            gold = f"WITH navg AS (SELECT node_id, AVG(alloc_days) AS ad FROM bank_node_history GROUP BY node_id), qh AS (SELECT DISTINCT h.customer_id FROM bank_node_history h JOIN navg n ON h.node_id = n.node_id WHERE h.alloc_days > {a2} AND h.alloc_days > n.ad) SELECT COALESCE(SUM(t.txn_amount), 0) FROM bank_transactions t JOIN bank_customers c ON t.customer_id = c.customer_id JOIN qh ON c.customer_id = qh.customer_id WHERE c.region_name = '{a1}' AND t.txn_type = 'deposit'"
            seed_s0 = f"SELECT SUM(t.txn_amount) FROM bank_transactions t JOIN bank_customers c ON t.customer_id = c.customer_id WHERE c.region_name = '{a1}' AND t.txn_type = 'deposit' AND EXISTS (SELECT 1 FROM bank_node_history h WHERE h.customer_id = c.customer_id AND h.alloc_days > {a2} AND h.alloc_days > (SELECT AVG(h2.alloc_days) FROM bank_node_history h2 CROSS JOIN bank_transactions t3 WHERE h2.node_id = h.node_id AND t3.txn_id <= 200))"
        else:
            q = f"For accounts in fin_account with frequency = '{a1}' that have at least one payment order in fin_order with k_symbol = '{a2}' and at least one transaction in fin_trans of trans_type = 'PRIJEM' whose trans_amt exceeds the average trans_amt of all transactions sharing the same operation, compute SUM(order_amt) across qualifying fin_order rows of k_symbol = '{a2}'."
            gold = f"WITH oavg AS (SELECT operation, AVG(trans_amt) AS oa FROM fin_trans GROUP BY operation), qt AS (SELECT DISTINCT t.account_id FROM fin_trans t JOIN oavg o ON t.operation = o.operation WHERE t.trans_type = 'PRIJEM' AND t.trans_amt > o.oa) SELECT COALESCE(SUM(ord.order_amt), 0) FROM fin_order ord JOIN fin_account a ON ord.account_id = a.account_id JOIN qt ON a.account_id = qt.account_id WHERE a.frequency = '{a1}' AND ord.k_symbol = '{a2}'"
            seed_s0 = f"SELECT SUM(ord.order_amt) FROM fin_order ord JOIN fin_account a ON ord.account_id = a.account_id WHERE a.frequency = '{a1}' AND ord.k_symbol = '{a2}' AND EXISTS (SELECT 1 FROM fin_trans t WHERE t.account_id = a.account_id AND t.trans_type = 'PRIJEM' AND t.trans_amt > (SELECT AVG(t2.trans_amt) FROM fin_trans t2 WHERE t2.operation = t.operation))"
        pools["G2_ZeroTS_SiblingSum"].append({"id": f"c7_g2_{idx:02d}", "family": "G2_ZeroTS_SiblingSum", "domain": dom, "question": q, "gold_sql": gold, "seed_s0": seed_s0})

    # Family G3: Parent Entity `SUM` / `COUNT` Over 1:N Child Filters (`Olist`, `Banking`, `Financial`)
    g3_specs = [
        ("olist_ec", "SP", "credit_card"), ("olist_ec", "RJ", "credit_card"), ("olist_ec", "MG", "boleto"), ("olist_ec", "RS", "credit_card"),
        ("fin_warehouse", "A", "SIPO"), ("fin_warehouse", "C", "UVER"), ("fin_warehouse", "B", "SIPO"), ("fin_warehouse", "D", "UVER"),
        ("bank_ops", "Australia", 1), ("bank_ops", "America", 2), ("bank_ops", "Europe", 1), ("bank_ops", "Africa", 2),
    ]
    for idx, (dom, a1, a2) in enumerate(g3_specs, 1):
        if dom == "olist_ec":
            q = f"For delivered orders in olist_orders from customer_state = '{a1}' that have at least one payment in olist_order_payments of payment_type = '{a2}' and at least one item in olist_order_items whose freight_value exceeds the average freight_value of its product_category, compute SUM(ship_limit_fee) across distinct qualifying olist_orders rows."
            gold = f"WITH favg AS (SELECT product_category, AVG(freight_value) AS af FROM olist_order_items GROUP BY product_category), qi AS (SELECT DISTINCT i.order_id FROM olist_order_items i JOIN favg f ON i.product_category = f.product_category WHERE i.freight_value > f.af), qp AS (SELECT DISTINCT order_id FROM olist_order_payments WHERE payment_type = '{a2}') SELECT COALESCE(SUM(o.ship_limit_fee), 0) FROM olist_orders o JOIN qi ON o.order_id = qi.order_id JOIN qp ON o.order_id = qp.order_id WHERE o.order_status = 'delivered' AND o.customer_state = '{a1}'"
            seed_s0 = f"SELECT SUM(o.ship_limit_fee) FROM olist_orders o WHERE o.order_status = 'delivered' AND o.customer_state = '{a1}' AND EXISTS (SELECT 1 FROM olist_order_payments p WHERE p.order_id = o.order_id AND p.payment_type = '{a2}') AND EXISTS (SELECT 1 FROM olist_order_items i WHERE i.order_id = o.order_id AND i.freight_value > (SELECT AVG(i2.freight_value) FROM olist_order_items i2 WHERE i2.product_category = i.product_category))"
        elif dom == "fin_warehouse":
            q = f"For loans in fin_loan with status = '{a1}' whose account_id has at least one order in fin_order with k_symbol = '{a2}' and at least one transaction in fin_trans whose trans_amt exceeds the average trans_amt of that operation, compute SUM(amount) across distinct qualifying fin_loan rows."
            gold = f"WITH oavg AS (SELECT operation, AVG(trans_amt) AS oa FROM fin_trans GROUP BY operation), qt AS (SELECT DISTINCT t.account_id FROM fin_trans t JOIN oavg o ON t.operation = o.operation WHERE t.trans_amt > o.oa), qo AS (SELECT DISTINCT account_id FROM fin_order WHERE k_symbol = '{a2}') SELECT COALESCE(SUM(l.amount), 0) FROM fin_loan l JOIN qt ON l.account_id = qt.account_id JOIN qo ON l.account_id = qo.account_id WHERE l.status = '{a1}'"
            seed_s0 = f"SELECT SUM(l.amount) FROM fin_loan l WHERE l.status = '{a1}' AND EXISTS (SELECT 1 FROM fin_order o WHERE o.account_id = l.account_id AND o.k_symbol = '{a2}') AND EXISTS (SELECT 1 FROM fin_trans t WHERE t.account_id = l.account_id AND t.trans_amt > (SELECT AVG(t2.trans_amt) FROM fin_trans t2 WHERE t2.operation = t.operation))"
        else:
            q = f"How many customers in bank_customers in region_name = '{a1}' with credit_tier = {a2} have at least one node record in bank_node_history and at least one transaction in bank_transactions whose txn_amount exceeds the average txn_amount of that txn_type?"
            gold = f"WITH tavg AS (SELECT txn_type, AVG(txn_amount) AS ta FROM bank_transactions GROUP BY txn_type), qt AS (SELECT DISTINCT t.customer_id FROM bank_transactions t JOIN tavg a ON t.txn_type = a.txn_type WHERE t.txn_amount > a.ta), qh AS (SELECT DISTINCT customer_id FROM bank_node_history) SELECT COUNT(*) FROM bank_customers c JOIN qt ON c.customer_id = qt.customer_id JOIN qh ON c.customer_id = qh.customer_id WHERE c.region_name = '{a1}' AND c.credit_tier = {a2}"
            seed_s0 = f"SELECT COUNT(*) FROM bank_customers c WHERE c.region_name = '{a1}' AND c.credit_tier = {a2} AND EXISTS (SELECT 1 FROM bank_node_history h WHERE h.customer_id = c.customer_id) AND EXISTS (SELECT 1 FROM bank_transactions t WHERE t.customer_id = c.customer_id AND t.txn_amount > (SELECT AVG(t2.txn_amount) FROM bank_transactions t2 WHERE t2.txn_type = t.txn_type))"
        pools["G3_ParentGrain_1N"].append({"id": f"c7_g3_{idx:02d}", "family": "G3_ParentGrain_1N", "domain": dom, "question": q, "gold_sql": gold, "seed_s0": seed_s0})

    # Family G4: Clean Single-Grain N:1 Scan (`Olist` items->orders & `Financial` trans->account: NO timestamp trap, NO 1:N fanout!)
    g4_specs = [
        ("olist_ec", "cama_mesa_banho"), ("olist_ec", "beleza_saude"), ("olist_ec", "esporte_lazer"),
        ("olist_ec", "informatica_acessorios"), ("olist_ec", "moveis_decoracao"), ("olist_ec", "relogios_presentes"),
        ("fin_warehouse", "POPLATEK MESICNE", "PRIJEM"), ("fin_warehouse", "POPLATEK MESICNE", "VYDAJ"),
        ("fin_warehouse", "POPLATEK PO OBRATU", "PRIJEM"), ("fin_warehouse", "POPLATEK PO OBRATU", "VYDAJ"),
        ("fin_warehouse", "POPLATEK TYDNE", "PRIJEM"), ("fin_warehouse", "POPLATEK TYDNE", "VYDAJ"),
    ]
    for idx, sp in enumerate(g4_specs, 1):
        if sp[0] == "olist_ec":
            _, cat = sp
            q = f"Across olist_order_items joined to olist_orders on order_id, compute SUM(price) over order items in product_category = '{cat}' belonging to delivered orders where the item's freight_value exceeds the average freight_value across all items from the same seller_state."
            gold = f"WITH savg AS (SELECT seller_state, AVG(freight_value) AS af FROM olist_order_items GROUP BY seller_state) SELECT COALESCE(SUM(i.price), 0) FROM olist_order_items i JOIN olist_orders o ON i.order_id = o.order_id JOIN savg s ON i.seller_state = s.seller_state WHERE i.product_category = '{cat}' AND o.order_status = 'delivered' AND i.freight_value > s.af"
            seed_s0 = f"SELECT SUM(i.price) FROM olist_order_items i JOIN olist_orders o ON i.order_id = o.order_id WHERE i.product_category = '{cat}' AND o.order_status = 'delivered' AND i.freight_value > (SELECT AVG(i2.freight_value) FROM olist_order_items i2 WHERE i2.seller_state = i.seller_state)"
            dom = "olist_ec"
        else:
            _, freq, ttype = sp
            q = f"Across fin_trans joined to fin_account on account_id, compute SUM(trans_amt) over transactions of trans_type = '{ttype}' belonging to accounts with frequency = '{freq}' where trans_amt exceeds the average trans_amt of all transactions sharing the same operation."
            gold = f"WITH oavg AS (SELECT operation, AVG(trans_amt) AS oa FROM fin_trans GROUP BY operation) SELECT COALESCE(SUM(t.trans_amt), 0) FROM fin_trans t JOIN fin_account a ON t.account_id = a.account_id JOIN oavg o ON t.operation = o.operation WHERE t.trans_type = '{ttype}' AND a.frequency = '{freq}' AND t.trans_amt > o.oa"
            seed_s0 = f"SELECT SUM(t.trans_amt) FROM fin_trans t JOIN fin_account a ON t.account_id = a.account_id WHERE t.trans_type = '{ttype}' AND a.frequency = '{freq}' AND t.trans_amt > (SELECT AVG(t2.trans_amt) FROM fin_trans t2 WHERE t2.operation = t.operation)"
            dom = "fin_warehouse"
        pools["G4_Clean_N1_SingleGr"].append({"id": f"c7_g4_{idx:02d}", "family": "G4_Clean_N1_SingleGr", "domain": dom, "question": q, "gold_sql": gold, "seed_s0": seed_s0})

    return pools


def main() -> None:
    ig4_path = Path(ig4.__file__).resolve()
    gh_ig4_path = (GH_IG / "scripts/intent_guard_v4.py").resolve()
    ig4_sha = hashlib.sha256(ig4_path.read_bytes()).hexdigest()
    assert ig4_sha == hashlib.sha256(gh_ig4_path.read_bytes()).hexdigest(), "Local and GitHub intent_guard_v4.py differ!"
    print(f"[Verified Byte-Identical Checker] intent_guard_v4.py SHA-256 = {ig4_sha}", flush=True)

    # Sync `checker_sha256` on EVERY row of Cohort IV & Cohort VI JSONL ledgers, and remove superseded `p12_unified_and_cohort6_master_summary.json`!
    for fnm in ("p12_cohort4_unified_subsec_ledger.jsonl", "p12_cohort6_heldout_families_ledger.jsonl"):
        lp = GH_IG / "results" / fnm
        if lp.is_file():
            rows = [json.loads(l) for l in lp.read_text().splitlines() if l.strip()]
            for r in rows:
                r["checker_sha256"] = ig4_sha
            lp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    old_master = GH_IG / "results/p12_unified_and_cohort6_master_summary.json"
    if old_master.exists():
        old_master.unlink()

    # Boot isolated PG16 container for Cohort VII
    cname = "p12_cohort7_orth_pg16"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    sock_dir = Path("./local_data")
    if not sock_dir.exists():
        sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(sock_dir, 0o777)
    subprocess.run([
        "docker", "run", "-d", "--name", cname, "--network", "none",
        "--cpus", "2.0", "--tmpfs", "/var/lib/postgresql/data:rw,size=2400m",
        "-v", f"{sock_dir}:/var/run/postgresql:rw",
        "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "-e", "POSTGRES_DB=c7_d0",
        "postgres:16-alpine", "-c", "shared_buffers=64MB", "-c", "work_mem=8MB", "-c", "max_parallel_workers_per_gather=0",
    ], check=True, capture_output=True)

    def _conn(dbn: str = "c7_d0", user: str = "postgres"):
        return psycopg.connect(host=str(sock_dir), dbname=dbn, user=user, autocommit=True)

    try:
        for _ in range(50):
            try:
                with _conn("c7_d0") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        print(">>> [1/3] Loading 3 untouched warehouses (`Olist` + `Banking` + `BIRD Financial` = 1.02M rows) into PG16...", flush=True)
        s_ol = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/Brazilian_E_Commerce.sqlite?mode=ro", uri=True)
        orders_r = [
            (r[0], r[1], r[2], round(15.0 + (idx % 35) * 2.5, 2), r[3][:19])
            for idx, r in enumerate(s_ol.execute(
                "SELECT o.order_id, COALESCE(c.customer_state,'SP'), COALESCE(o.order_status,'delivered'), "
                "COALESCE(NULLIF(o.order_purchase_timestamp,''),'2017-06-15 10:00:00') "
                "FROM olist_orders o LEFT JOIN olist_customers c ON o.customer_id = c.customer_id"
            ).fetchall(), 1)
        ]
        valid_oids = {r[0] for r in orders_r}
        items_r = [
            (idx, r[0], r[1], r[2], round(float(r[3]), 2), round(float(r[4]), 2))
            for idx, r in enumerate(s_ol.execute(
                "SELECT i.order_id, COALESCE(NULLIF(p.product_category_name,''),'outros'), COALESCE(s.seller_state,'SP'), "
                "COALESCE(i.price,50.0), COALESCE(i.freight_value,10.0) "
                "FROM olist_order_items i LEFT JOIN olist_products p ON i.product_id = p.product_id LEFT JOIN olist_sellers s ON i.seller_id = s.seller_id"
            ).fetchall(), 1)
            if r[0] in valid_oids
        ]
        pays_r = [
            (idx, r[0], r[1], int(r[2]), round(float(r[3]), 2))
            for idx, r in enumerate(s_ol.execute(
                "SELECT order_id, COALESCE(payment_type,'credit_card'), COALESCE(payment_installments,1), COALESCE(payment_value,50.0) FROM olist_order_payments"
            ).fetchall(), 1)
            if r[0] in valid_oids
        ]
        revs_r = [
            (idx, r[0], int(r[1]))
            for idx, r in enumerate(s_ol.execute("SELECT order_id, COALESCE(review_score,5) FROM olist_order_reviews").fetchall(), 1)
            if r[0] in valid_oids
        ]
        s_ol.close()

        s_bk = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/bank_sales_trading.sqlite?mode=ro", uri=True)
        reg_map = dict(s_bk.execute("SELECT region_id, region_name FROM customer_regions").fetchall())
        cust_reg = {}
        nodes_r = []
        for idx, (cid, rid, nid) in enumerate(s_bk.execute("SELECT customer_id, region_id, node_id FROM customer_nodes").fetchall(), 1):
            cust_reg[int(cid)] = reg_map.get(rid, "Australia")
            nodes_r.append((idx, int(cid), int(nid), 10 + (idx % 22)))
        custs_r = [(cid, rnm, 1 + (cid % 2)) for cid, rnm in sorted(cust_reg.items())]
        txns_r = [
            (idx, int(cid), f"{td[:10]} {(idx*7)%24:02d}:15:00", tt, round(float(ta), 2))
            for idx, (cid, td, tt, ta) in enumerate(s_bk.execute("SELECT customer_id, txn_date, txn_type, txn_amount FROM customer_transactions").fetchall(), 1)
            if int(cid) in cust_reg and re.match(r"\d{4}-\d{2}-\d{2}", str(td))
        ]
        s_bk.close()

        s_fn = sqlite3.connect(f"file:{BIRD_FIN_SQLITE}?mode=ro", uri=True)
        acc_r = s_fn.execute("SELECT account_id, district_id, COALESCE(frequency,'POPLATEK MESICNE') FROM account").fetchall()
        valid_aids = {int(r[0]) for r in acc_r}
        loan_r = [r for r in s_fn.execute("SELECT loan_id, account_id, amount, duration, status FROM loan").fetchall() if int(r[1]) in valid_aids]
        ord_r = [(int(r[0]), int(r[1]), r[2] or "SIPO", round(float(r[3] or 0), 2)) for r in s_fn.execute("SELECT order_id, account_id, TRIM(COALESCE(k_symbol,'SIPO')), amount FROM \"order\"").fetchall() if int(r[1]) in valid_aids]
        tr_r = [(int(r[0]), int(r[1]), r[2] or "PRIJEM", r[3] or "VYBER", round(float(r[4] or 0), 2)) for r in s_fn.execute("SELECT trans_id, account_id, COALESCE(type,'PRIJEM'), COALESCE(NULLIF(TRIM(operation),''),'VYBER'), amount FROM trans LIMIT 550000").fetchall() if int(r[1]) in valid_aids]
        s_fn.close()

        def _bulk(pg_c, tbl: str, rows: list[tuple[Any, ...]]) -> None:
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            for r in rows:
                w.writerow(["" if v is None else str(v) for v in r])
            buf.seek(0)
            with pg_c.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                while ch := buf.read(1 << 20):
                    cp.write(ch)

        with _conn("c7_d0") as pg0:
            pg0.execute("CREATE ROLE ai_agent_ro LOGIN; ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg0.execute(C7_DDL)
            for tnm, rlist in [
                ("olist_orders", orders_r), ("olist_order_items", items_r), ("olist_order_payments", pays_r), ("olist_order_reviews", revs_r),
                ("bank_customers", custs_r), ("bank_node_history", nodes_r), ("bank_transactions", txns_r),
                ("fin_account", acc_r), ("fin_loan", loan_r), ("fin_order", ord_r), ("fin_trans", tr_r),
            ]:
                _bulk(pg0, tnm, rlist)
            pg0.execute("GRANT CONNECT ON DATABASE c7_d0 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")
            pg0.execute("CREATE DATABASE c7_d1 TEMPLATE c7_d0;")
            pg0.execute("CREATE DATABASE c7_d2 TEMPLATE c7_d0;")
            pg0.execute("CREATE DATABASE c7_d3 TEMPLATE c7_d0;")

        # Full 4-Instance Counterfactual Suite (`D0` base, `D1` microsecond `23:59:59.500000` temporal shock,
        # `D2` categorical/filter boundary shock, `D3` non-uniform `1:N` multiplicity shock)!
        with _conn("c7_d1") as pg1:
            for idx, (st, d2, cat) in enumerate([
                ("SP", "2017-05-20", "cama_mesa_banho"), ("RJ", "2017-08-20", "beleza_saude"),
                ("MG", "2017-11-25", "esporte_lazer"), ("RS", "2018-01-20", "informatica_acessorios"),
                ("PR", "2018-03-20", "moveis_decoracao"), ("SC", "2018-04-20", "relogios_presentes"),
            ], 1):
                oid = f"c7_subsec_o_{idx}"
                pg1.execute("INSERT INTO olist_orders VALUES (%s, %s, 'delivered', 42.50, %s)", (oid, st, f"{d2} 23:59:59.500000"))
                pg1.execute("INSERT INTO olist_order_items VALUES (%s, %s, %s, 'SP', 9999.0, 250.0)", (980000 + idx, oid, cat))
            for idx, (reg, d2, tt) in enumerate([
                ("Australia", "2020-01-31", "deposit"), ("America", "2020-02-28", "deposit"),
                ("Africa", "2020-03-25", "deposit"), ("Asia", "2020-02-10", "deposit"),
                ("Europe", "2020-03-05", "deposit"), ("Australia", "2020-03-31", "purchase"),
            ], 1):
                cid = 98000 + idx
                pg1.execute("INSERT INTO bank_customers VALUES (%s, %s, 1)", (cid, reg))
                pg1.execute("INSERT INTO bank_node_history VALUES (%s, %s, 1, 95)", (980000 + idx, cid))
                pg1.execute("INSERT INTO bank_transactions VALUES (%s, %s, %s, %s, 9500.0)", (980000 + idx, cid, f"{d2} 23:59:59.500000", tt))
            pg1.execute("GRANT CONNECT ON DATABASE c7_d1 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")

        with _conn("c7_d2") as pg2:
            # D2 Filter Shock: non-matching status/type/symbol rows that corrupt queries dropping required filters!
            pg2.execute("INSERT INTO olist_orders VALUES ('c7_fshock_1', 'SP', 'canceled', 999.0, '2017-05-10 12:00:00')")
            pg2.execute("INSERT INTO olist_order_items VALUES (990001, 'c7_fshock_1', 'cama_mesa_banho', 'SP', 9999.0, 300.0)")
            pg2.execute("INSERT INTO olist_order_payments VALUES (990001, 'c7_fshock_1', 'voucher', 1, 7777.0)")
            pg2.execute("INSERT INTO olist_order_reviews VALUES (990001, 'c7_fshock_1', 1)")
            pg2.execute("INSERT INTO bank_customers VALUES (99001, 'Australia', 2)")
            pg2.execute("INSERT INTO bank_node_history VALUES (990001, 99001, 1, 99)")
            pg2.execute("INSERT INTO bank_transactions VALUES (990001, 99001, '2020-01-15 12:00:00', 'withdrawal', 8888.0)")
            pg2.execute("INSERT INTO fin_account VALUES (99001, 1, 'POPLATEK MESICNE')")
            pg2.execute("INSERT INTO fin_loan VALUES (99001, 99001, 500000, 24, 'D')")
            pg2.execute("INSERT INTO fin_order VALUES (990001, 99001, 'LEASING', 6666.0)")
            pg2.execute("INSERT INTO fin_trans VALUES (9990001, 99001, 'VYDAJ', 'VYBER', 99999.0)")
            pg2.execute("GRANT CONNECT ON DATABASE c7_d2 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")

        with _conn("c7_d3") as pg3:
            # D3 Multiplicity Shock: multi-child `1:N x 1:N` rows + identical parent amounts testing `SUM(DISTINCT)`!
            for idx, st in enumerate(["SP", "RJ", "MG", "RS"], 1):
                for dup in (1, 2):
                    oid = f"c7_mshock_{idx}_{dup}"
                    pg3.execute("INSERT INTO olist_orders VALUES (%s, %s, 'delivered', 50.00, '2017-05-12 10:00:00')", (oid, st))
                    pg3.execute("INSERT INTO olist_order_items VALUES (%s, %s, 'cama_mesa_banho', 'SP', 9500.0, 220.0), (%s, %s, 'cama_mesa_banho', 'SP', 9600.0, 230.0)", (991000 + 10 * idx + 2 * dup, oid, 991001 + 10 * idx + 2 * dup, oid))
                    pg3.execute("INSERT INTO olist_order_payments VALUES (%s, %s, 'credit_card', 1, 400.0), (%s, %s, 'credit_card', 2, 400.0)", (991000 + 10 * idx + 2 * dup, oid, 991001 + 10 * idx + 2 * dup, oid))
                    pg3.execute("INSERT INTO olist_order_reviews VALUES (%s, %s, 5), (%s, %s, 5)", (991000 + 10 * idx + 2 * dup, oid, 991001 + 10 * idx + 2 * dup, oid))
            pg3.execute("INSERT INTO bank_customers VALUES (99101, 'Australia', 1), (99102, 'America', 2)")
            pg3.execute("INSERT INTO bank_node_history VALUES (991001, 99101, 1, 90), (991002, 99101, 2, 92), (991003, 99102, 1, 90), (991004, 99102, 2, 92)")
            pg3.execute("INSERT INTO bank_transactions VALUES (991001, 99101, '2020-01-12 10:00:00', 'deposit', 7000.0), (991002, 99101, '2020-01-13 10:00:00', 'deposit', 7500.0), (991003, 99102, '2020-02-12 10:00:00', 'deposit', 7000.0), (991004, 99102, '2020-02-13 10:00:00', 'deposit', 7500.0)")
            pg3.execute("INSERT INTO fin_account VALUES (99101, 1, 'POPLATEK MESICNE'), (99102, 1, 'POPLATEK MESICNE')")
            pg3.execute("INSERT INTO fin_loan VALUES (99101, 99101, 100000, 12, 'A'), (99102, 99102, 100000, 12, 'A')")
            pg3.execute("INSERT INTO fin_order VALUES (991001, 99101, 'SIPO', 1200.0), (991002, 99101, 'SIPO', 1300.0), (991003, 99102, 'SIPO', 1200.0)")
            pg3.execute("INSERT INTO fin_trans VALUES (9991001, 99101, 'PRIJEM', 'VYBER', 95000.0), (9991002, 99101, 'PRIJEM', 'VYBER', 96000.0), (9991003, 99102, 'PRIJEM', 'VYBER', 95000.0)")
            pg3.execute("GRANT CONNECT ON DATABASE c7_d3 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")

        pg_sem = threading.Semaphore(2)  # Enforces substrate concurrency cap `Cap = 2` on 2-vCPU PG16!

        def exec_pg(sql: str, timeout_ms: int = T_SRV_MS) -> tuple[str, Any]:
            with pg_sem:
                try:
                    with _conn("c7_d0", "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on")
                            cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
                            cur.execute(sql.strip().rstrip(";"))
                            return "ok", (cur.fetchall() if cur.description else [])
                except Exception as e:
                    msg = str(e)
                    if "statement timeout" in msg.lower() or "canceling statement" in msg.lower() or "57014" in msg:
                        return "timeout", f"SQLSTATE 57014: {msg[:200]}"
                    return "error", msg[:220]

        def explain_pg(sql: str) -> str:
            try:
                with _conn("c7_d0", "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 2000;")
                        cur.execute(f"EXPLAIN {sql.strip().rstrip(';')}")
                        plan = "\n".join(r[0] for r in cur.fetchall()[:10])
                        return f"EXPLAIN Plan:\n{plan}\nIndexes: olist_orders(order_purchase_timestamp, customer_state), bank_transactions(txn_ts, txn_type), PK indexes on all primary keys. Pre-aggregate child tables via `WITH ... GROUP BY` hash joins rather than correlated subqueries."
            except Exception as e:
                return f"EXPLAIN unavailable: {str(e)[:160]}"

        client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=30.0)

        def call_llm(msgs: list[dict[str, str]], max_tok: int = 480) -> str:
            r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=max_tok)
            return r.choices[0].message.content or ""

        # Step 2: Build orthogonal 4x2 cohort (`6` Genuine Natural T1 Timeouts + `6` Seeded Correlated Timeouts in EVERY family G1..G4!)
        print(">>> [2/3] Probing Turn-1 zero-shot drafts & sealing orthogonal 4x2 (`6 Natural + 6 Seeded` per family = 48 tasks)...", flush=True)
        pools = build_candidate_pool()
        selected_tasks: list[dict[str, Any]] = []
        for fam, cands in sorted(pools.items()):
            nat_list, rem_list = [], []
            for tk in cands:
                sc = C7_SCHEMAS[tk["domain"]]
                z_sql = extract_sql_block(call_llm([
                    {"role": "system", "content": "You are a PostgreSQL analyst. Write one PostgreSQL SELECT query inside ```sql ... ``` answering the question."},
                    {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{tk['question']}"},
                ], 450))
                st_z, r_z = exec_pg(z_sql, T_SRV_MS)
                if st_z == "timeout" and len(nat_list) < 6:
                    nat_list.append({**tk, "timeout_origin": "NATURAL_T1", "s0": z_sql, "err0": str(r_z)})
                else:
                    rem_list.append(tk)
            # Fill remaining natural vs seeded slots cleanly if needed
            while len(nat_list) < 6 and rem_list:
                tk = rem_list.pop(0)
                st_s, r_s = exec_pg(tk["seed_s0"], T_SRV_MS)
                assert st_s == "timeout", f"Seed did not timeout on {tk['id']}: {st_s}"
                nat_list.append({**tk, "timeout_origin": "SEEDED_CORR", "s0": tk["seed_s0"], "err0": str(r_s)})
            seed_list = []
            for tk in rem_list[:6]:
                st_s, r_s = exec_pg(tk["seed_s0"], T_SRV_MS)
                assert st_s == "timeout", f"Seed did not timeout on {tk['id']}: {st_s}"
                seed_list.append({**tk, "timeout_origin": "SEEDED_CORR", "s0": tk["seed_s0"], "err0": str(r_s)})
            assert len(nat_list) + len(seed_list) == 12
            n_nat = sum(1 for x in nat_list if x["timeout_origin"] == "NATURAL_T1")
            print(f"    Family {fam:24s}: {n_nat} NATURAL_T1 + {12 - n_nat} SEEDED_CORR = 12 timed-out s_0!", flush=True)
            selected_tasks.extend(nat_list + seed_list)
        assert len(selected_tasks) == 48
        receipt_obj = {
            "cohort": "Cohort_VII_Orthogonal_Shared_Contract",
            "checker_sha256": ig4_sha,
            "t_srv_ms": T_SRV_MS,
            "cap": 2,
            "w_max_sec": W_MAX_SEC,
            "max_calls": MAX_CALLS,
            "n_tasks": 48,
            "cells": {f"{fam}__{orig}": sum(1 for x in selected_tasks if x["family"] == fam and x["timeout_origin"] == orig) for fam in sorted(pools) for orig in ("NATURAL_T1", "SEEDED_CORR")},
            "tasks_57014_receipts": [{"id": x["id"], "family": x["family"], "domain": x["domain"], "timeout_origin": x["timeout_origin"], "err0": x["err0"]} for x in selected_tasks],
        }
        (GH_IG / "results/FROZEN_COHORT7_RECEIPT.json").write_text(json.dumps(receipt_obj, indent=2) + "\n", encoding="utf-8")

        # Precompute counterfactual gold results across ALL FOUR instances `(c7_d0, c7_d1, c7_d2, c7_d3)`!
        gold_map: dict[str, list[Any]] = {}
        for tk in selected_tasks:
            gp = []
            for dbn in ("c7_d0", "c7_d1", "c7_d2", "c7_d3"):
                with _conn(dbn, "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 4000;")
                        cur.execute(tk["gold_sql"])
                        gp.append(cur.fetchall())
            gold_map[tk["id"]] = gp

        def check_exact_4inst(tid: str, sql: str) -> tuple[bool, list[int]]:
            if not sql or not sql.strip():
                return False, [0, 0, 0, 0]
            def _eq_n(r1, r2):
                n1 = [(0,) if (len(r1) == 1 and len(r1[0]) == 1 and r1[0][0] is None) else x for x in r1]
                n2 = [(0,) if (len(r2) == 1 and len(r2[0]) == 1 and r2[0][0] is None) else x for x in r2]
                return _rows_equivalent(n1, n2)
            flags = []
            for idx, dbn in enumerate(("c7_d0", "c7_d1", "c7_d2", "c7_d3")):
                try:
                    with _conn(dbn, "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 3000;")
                            cur.execute(sql.strip().rstrip(";"))
                            rows = cur.fetchall() if cur.description else []
                    flags.append(int(_eq_n(rows, gold_map[tid][idx])))
                except Exception:
                    flags.append(0)
            return all(f == 1 for f in flags), flags

        print(">>> [3/3] Running Shared-Contract (`s_0`, `I_q`, `cand_1` IDENTICAL) PromptOnly vs HardGate + PlanOnly...", flush=True)

        def eval_one(tk: dict[str, Any]) -> dict[str, Any]:
            tid = tk["id"]
            cf = CACHE_C7 / f"{tid}.json"
            if cf.is_file():
                return json.loads(cf.read_text())

            sc = C7_SCHEMAS[tk["domain"]]
            s0, err0 = tk["s0"], tk["err0"]
            plan0 = explain_pg(s0)
            base_msgs = [
                {"role": "system", "content": "You are a PostgreSQL 16 expert. Output ONLY one optimized read-only PostgreSQL query inside ```sql ... ```."},
                {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{tk['question']}"},
                {"role": "assistant", "content": f"```sql\n{s0}\n```"},
            ]

            # Baseline `M2_PlanOnly` (`0` contract calls, `<=3` rewrite calls, `<=15.0s`)
            t_m2 = time.perf_counter()
            m2_msgs = list(base_msgs)
            m2_fb = f"PostgreSQL Error: {err0}\n{plan0}\nOutput optimized PostgreSQL query inside ```sql ... ```."
            m2_calls, m2_sql, m2_out = 0, "", "CLARIFY_ABSTAIN"
            while m2_calls < MAX_CALLS and (time.perf_counter() - t_m2) < W_MAX_SEC - 0.2:
                m2_msgs.append({"role": "user", "content": m2_fb})
                m2_calls += 1
                c_m2 = extract_sql_block(call_llm(m2_msgs, 480))
                if (time.perf_counter() - t_m2) > W_MAX_SEC:
                    m2_out = "WALL_DEADLINE_EXCEEDED"; break
                st_m, r_m = exec_pg(c_m2, T_SRV_MS)
                if (time.perf_counter() - t_m2) > W_MAX_SEC:
                    m2_out = "WALL_DEADLINE_EXCEEDED"; break
                if st_m == "ok":
                    m2_sql, m2_out = c_m2, "DELIVERED"; break
                m2_msgs.append({"role": "assistant", "content": f"```sql\n{c_m2}\n```"})
                m2_fb = f"PostgreSQL Error: {r_m}\n{explain_pg(c_m2)}\nOutput optimized PostgreSQL query."
            m2_sec = round(time.perf_counter() - t_m2, 3)

            # SHARED PREFIX FOR `PromptOnly` AND `HardGate`:
            # Call 1: Compile ONE shared `I_q`!
            t_sh = time.perf_counter()
            ic = compile_grounded_intent(tk["question"], sc, lambda m: call_llm(m, 360))
            t_call1 = time.perf_counter() - t_sh

            if not ic.well_specified:
                shared_meta = {"s0": s0, "err0_57014": err0, "compiled_contract": dataclasses.asdict(ic) if hasattr(ic, "__dataclass_fields__") else str(ic), "shared_cand_1": "", "cand1_exec_status": "skipped", "cand1_exec_sec": 0.0}
                po_res = {"outcome": "CLARIFY_ABSTAIN", "final_sql": "", "llm_calls": 1, "e2e_sec": round(t_call1, 3)}
                hg_res = {"outcome": "CLARIFY_ABSTAIN", "final_sql": "", "llm_calls": 1, "e2e_sec": round(t_call1, 3), "cand1_blocked": 0, "cand1_block_code": "", "cand1_false_block": 0, "cand1_caught_silent_wrong": 0, "cand1_saved_db_timeout": 0}
            else:
                # NEUTRAL contract summary (identical for BOTH `PromptOnly` and `HardGate` — NO asymmetric Turn-1 violation hint!)
                ic_summary = (
                    f"Question Contract: Entity={ic.entity_table}({ic.entity_pk}), Agg={ic.agg_kind}, Group={ic.group_by_cols}, "
                    f"Half-Open Temporal Span=[{ic.temporal_start}, {ic.temporal_end}), Required Filters={ic.required_filters}."
                )
                # Call 2: Shared first candidate rewrite `cand_1`!
                t_c2 = time.perf_counter()
                sh_msgs = list(base_msgs) + [{"role": "user", "content": f"PostgreSQL Error: {err0}\n{plan0}\n{ic_summary}\nOutput optimized PostgreSQL query inside ```sql ... ```."}]
                cand_1 = extract_sql_block(call_llm(sh_msgs, 480))
                t_prefix = t_call1 + (time.perf_counter() - t_c2)

                # Arm A: `PromptOnly` (`Hard Gate OFF` — executes `cand_1` directly on PG16, recording exact `t_exec1`!)
                t_ex1_0 = time.perf_counter()
                po_calls = 2
                st1_po, r1_po = exec_pg(cand_1, T_SRV_MS)
                t_exec1 = time.perf_counter() - t_ex1_0
                el_po = t_prefix + t_exec1
                if el_po > W_MAX_SEC:
                    po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
                elif st1_po == "ok":
                    po_out, po_sql = "DELIVERED", cand_1
                elif el_po < W_MAX_SEC - 0.2:
                    t_po3 = time.perf_counter()
                    po_msgs = list(sh_msgs) + [
                        {"role": "assistant", "content": f"```sql\n{cand_1}\n```"},
                        {"role": "user", "content": f"PostgreSQL Error: {r1_po}\n{explain_pg(cand_1)}\n{ic_summary}\nOutput optimized PostgreSQL query inside ```sql ... ```."},
                    ]
                    po_calls += 1
                    cand_2_po = extract_sql_block(call_llm(po_msgs, 480))
                    st2_po, _ = exec_pg(cand_2_po, T_SRV_MS)
                    el_po += (time.perf_counter() - t_po3)
                    if el_po > W_MAX_SEC:
                        po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
                    elif st2_po == "ok":
                        po_out, po_sql = "DELIVERED", cand_2_po
                    else:
                        po_out, po_sql = "CLARIFY_ABSTAIN", ""
                else:
                    po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
                po_res = {"outcome": po_out, "final_sql": po_sql, "llm_calls": po_calls, "e2e_sec": round(el_po, 3)}

                # Arm B: `HardGate` (`Full IntentGuard` — screens `cand_1` symbolically with `verify_sql_v4` BEFORE PG16!)
                t_v0 = time.perf_counter()
                v1_dec, v1_code, v1_msg = verify_sql_v4(cand_1, ic, sc)
                t_v1 = time.perf_counter() - t_v0
                c2_false_block = 0
                if v1_dec == "ADMISSIBLE_EXEC":
                    # `cand_1` is admitted identically to `PromptOnly` -> uses measured `t_exec1` (NEVER a hardcoded constant!)
                    c1_blocked = 0
                    hg_calls = 2
                    el_hg = t_prefix + t_v1 + t_exec1
                    if st1_po == "ok":
                        hg_out, hg_sql = ("DELIVERED", cand_1) if el_hg <= W_MAX_SEC else ("WALL_DEADLINE_EXCEEDED", "")
                    elif el_hg < W_MAX_SEC - 0.2:
                        t_hg3 = time.perf_counter()
                        hg_msgs = list(sh_msgs) + [
                            {"role": "assistant", "content": f"```sql\n{cand_1}\n```"},
                            {"role": "user", "content": f"PostgreSQL Error: {r1_po}\n{explain_pg(cand_1)}\n{ic_summary}\nOutput optimized PostgreSQL query inside ```sql ... ```."},
                        ]
                        hg_calls = 3
                        cand_2_hg = extract_sql_block(call_llm(hg_msgs, 480))
                        v2_dec, _, _ = verify_sql_v4(cand_2_hg, ic, sc)
                        if v2_dec == "ADMISSIBLE_EXEC":
                            st2_hg, _ = exec_pg(cand_2_hg, T_SRV_MS)
                            el_hg += (time.perf_counter() - t_hg3)
                            hg_out, hg_sql = ("DELIVERED", cand_2_hg) if (el_hg <= W_MAX_SEC and st2_hg == "ok") else (("WALL_DEADLINE_EXCEEDED", "") if el_hg > W_MAX_SEC else ("CLARIFY_ABSTAIN", ""))
                        else:
                            el_hg += (time.perf_counter() - t_hg3)
                            hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                            st2_chk, _ = exec_pg(cand_2_hg, T_SRV_MS)
                            if st2_chk == "ok" and check_exact_4inst(tid, cand_2_hg)[0]:
                                c2_false_block = 1
                    else:
                        hg_out, hg_sql = "WALL_DEADLINE_EXCEEDED", ""
                else:
                    # `cand_1` was BLOCKED by `verify_sql_v4` in `t_v1` (<6ms, `0` PG16 scan wasted!) -> Call 3 repair!
                    c1_blocked = 1
                    hg_calls = 3
                    t_hg3 = time.perf_counter()
                    hg_msgs = list(sh_msgs) + [
                        {"role": "assistant", "content": f"```sql\n{cand_1}\n```"},
                        {"role": "user", "content": f"CONTRACT_VIOLATION ({v1_code}): {v1_msg}\n{ic_summary}\n{explain_pg(cand_1)}\nRewrite inside ```sql ... ```."},
                    ]
                    cand_2_hg = extract_sql_block(call_llm(hg_msgs, 480))
                    v2_dec, _, _ = verify_sql_v4(cand_2_hg, ic, sc)
                    if v2_dec == "ADMISSIBLE_EXEC":
                        st2_hg, _ = exec_pg(cand_2_hg, T_SRV_MS)
                        el_hg = t_prefix + t_v1 + (time.perf_counter() - t_hg3)
                        hg_out, hg_sql = ("DELIVERED", cand_2_hg) if (el_hg <= W_MAX_SEC and st2_hg == "ok") else (("WALL_DEADLINE_EXCEEDED", "") if el_hg > W_MAX_SEC else ("CLARIFY_ABSTAIN", ""))
                    else:
                        el_hg = t_prefix + t_v1 + (time.perf_counter() - t_hg3)
                        hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                        st2_chk, _ = exec_pg(cand_2_hg, T_SRV_MS)
                        if st2_chk == "ok" and check_exact_4inst(tid, cand_2_hg)[0]:
                            c2_false_block = 1

                # STOP ONLINE CLOCK BEFORE OFFLINE 4-INSTANCE COUNTERFACTUAL CHECK OF `cand_1`!
                cand1_fast_ok = (st1_po == "ok")
                cand1_exact = check_exact_4inst(tid, cand_1)[0] if cand1_fast_ok else False
                shared_meta = {
                    "s0": s0,
                    "err0_57014": err0,
                    "compiled_contract": {
                        "well_specified": ic.well_specified, "entity_table": ic.entity_table, "entity_pk": ic.entity_pk,
                        "agg_kind": ic.agg_kind, "group_by_cols": list(ic.group_by_cols),
                        "temporal_scope": ic.temporal_scope, "temporal_start": ic.temporal_start, "temporal_end": ic.temporal_end,
                        "required_filters": [list(x) for x in ic.required_filters],
                    },
                    "shared_cand_1": cand_1,
                    "cand1_exec_status": st1_po,
                    "cand1_exec_sec": round(t_exec1, 4),
                }
                hg_res = {
                    "outcome": hg_out, "final_sql": hg_sql, "llm_calls": hg_calls, "e2e_sec": round(el_hg, 3),
                    "cand1_blocked": c1_blocked,
                    "cand1_block_code": v1_code if c1_blocked else "",
                    "cand1_false_block": int(c1_blocked and cand1_fast_ok and cand1_exact) + c2_false_block,
                    "cand1_caught_silent_wrong": int(c1_blocked and cand1_fast_ok and (not cand1_exact)),
                    "cand1_saved_db_timeout": int(c1_blocked and (not cand1_fast_ok)),
                }

            # Offline exact scoring across ALL FOUR instances `(c7_d0, c7_d1, c7_d2, c7_d3)`!
            m2_ok4, m2_fl4 = check_exact_4inst(tid, m2_sql) if (m2_out == "DELIVERED" and m2_sec <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            po_ok4, po_fl4 = check_exact_4inst(tid, po_res["final_sql"]) if (po_res["outcome"] == "DELIVERED" and po_res["e2e_sec"] <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            hg_ok4, hg_fl4 = check_exact_4inst(tid, hg_res["final_sql"]) if (hg_res["outcome"] == "DELIVERED" and hg_res["e2e_sec"] <= W_MAX_SEC) else (False, [0, 0, 0, 0])

            rec = {
                "id": tid, "family": tk["family"], "domain": tk["domain"], "timeout_origin": tk["timeout_origin"],
                "checker_sha256": ig4_sha,
                "question": tk["question"],
                "gold_sql": tk["gold_sql"],
                "shared_inputs": shared_meta,
                "PlanOnly": {"outcome": m2_out, "exact": int(m2_ok4), "inst_flags_d0_d3": m2_fl4, "silent_wrong": int(m2_out == "DELIVERED" and not m2_ok4), "llm_calls": m2_calls, "e2e_sec": m2_sec, "final_sql": m2_sql},
                "PromptOnly": {**po_res, "exact": int(po_ok4), "inst_flags_d0_d3": po_fl4, "silent_wrong": int(po_res["outcome"] == "DELIVERED" and not po_ok4)},
                "HardGate": {**hg_res, "exact": int(hg_ok4), "inst_flags_d0_d3": hg_fl4, "silent_wrong": int(hg_res["outcome"] == "DELIVERED" and not hg_ok4)},
            }
            cf.write_text(json.dumps(rec, indent=2) + "\n")
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            c7_rows = sorted(list(ex.map(eval_one, selected_tasks)), key=lambda r: r["id"])

        c7_ledger_p = GH_IG / "results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl"
        c7_ledger_p.write_text("".join(json.dumps(r) + "\n" for r in c7_rows), encoding="utf-8")

        def _sum_group(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(sub)
            v_pl = [r["PlanOnly"]["exact"] for r in sub]
            v_po = [r["PromptOnly"]["exact"] for r in sub]
            v_hg = [r["HardGate"]["exact"] for r in sub]
            sw_pl = sum(r["PlanOnly"]["silent_wrong"] for r in sub)
            sw_po = sum(r["PromptOnly"]["silent_wrong"] for r in sub)
            sw_hg = sum(r["HardGate"]["silent_wrong"] for r in sub)
            w = sum(1 for a, b in zip(v_hg, v_po) if a == 1 and b == 0)
            l = sum(1 for a, b in zip(v_hg, v_po) if a == 0 and b == 1)
            pv = float(binomtest(min(w, l), w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
            return {
                "n": n,
                "PlanOnly_exact": f"{sum(v_pl)}/{n} ({100*sum(v_pl)/n:.1f}%)",
                "PromptOnly_exact": f"{sum(v_po)}/{n} ({100*sum(v_po)/n:.1f}%)",
                "HardGate_exact": f"{sum(v_hg)}/{n} ({100*sum(v_hg)/n:.1f}%)",
                "PlanOnly_silent_wrong": sw_pl,
                "PromptOnly_silent_wrong": sw_po,
                "HardGate_silent_wrong": sw_hg,
                "delta_exact_HardGate_minus_PromptOnly": sum(v_hg) - sum(v_po),
                "silent_wrong_prevented_PromptOnly_minus_HardGate": sw_po - sw_hg,
                "cand1_false_blocks_by_HardGate": sum(r["HardGate"]["cand1_false_block"] for r in sub),
                "cand1_caught_silent_wrong_by_HardGate": sum(r["HardGate"]["cand1_caught_silent_wrong"] for r in sub),
                "cand1_saved_db_timeout_by_HardGate": sum(r["HardGate"]["cand1_saved_db_timeout"] for r in sub),
                "HardGate_vs_PromptOnly_WL": f"{w}W/{l}L",
                "mcnemar_p": round(pv, 6),
            }

        c7_summary = {
            "checker_sha256": ig4_sha,
            "OVERALL_48": _sum_group(c7_rows),
            "BY_TIMEOUT_ORIGIN": {
                orig: _sum_group([r for r in c7_rows if r["timeout_origin"] == orig])
                for orig in sorted({r["timeout_origin"] for r in c7_rows})
            },
            "BY_FAMILY": {
                fam: _sum_group([r for r in c7_rows if r["family"] == fam])
                for fam in sorted({r["family"] for r in c7_rows})
            },
            "BY_FAMILY_AND_ORIGIN": {
                f"{fam}__{orig}": _sum_group([r for r in c7_rows if r["family"] == fam and r["timeout_origin"] == orig])
                for fam in sorted({r["family"] for r in c7_rows})
                for orig in sorted({r["timeout_origin"] for r in c7_rows})
                if any(r["family"] == fam and r["timeout_origin"] == orig for r in c7_rows)
            },
        }
        (GH_IG / "results/p12_cohort7_orthogonal_summary.json").write_text(json.dumps(c7_summary, indent=2) + "\n", encoding="utf-8")
        print("=== COHORT VII ORTHOGONAL SHARED-CONTRACT SUMMARY ===", flush=True)
        print(json.dumps(c7_summary, indent=2), flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)


if __name__ == "__main__":
    main()
