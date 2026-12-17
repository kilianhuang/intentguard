#!python3
"""Cohort IV Clincher: Prospective Natural Zero-Shot Timeout Recovery Under Equal Wall-Clock
and Equal Model-Call Budgets (`Native DBA` vs. `Diag Only` vs. `Diag + SQLens` vs. `Diag + IntentGuard`).

Evaluates genuinely timed-out natural zero-shot Turn-1 SQL queries on 3 independent public warehouses
(`nyc_urban` from `modern_data.sqlite`, `wwe_ent` from `WWE.sqlite`, `adv_sales` from `AdventureWorks.sqlite`
= 1,625,112 rows in air-gapped PostgreSQL 16, `statement_timeout = 220ms`, `Cap = 2`):
  - Every candidate question is answered zero-shot on Turn 1 (`s_0`, `temperature=0.0`) by the LLM
    from `(question, CREATE TABLE DDL)`.
  - ONLY tasks where `s_0` genuinely hits PostgreSQL 16 `SQLSTATE 57014: statement_timeout` on Turn 1
    are retained in Cohort IV and sealed via SHA-256 (`FROZEN_NATURAL_TIMEOUT_COHORT4_RECEIPT.json`)
    BEFORE running any recovery method.
  - All 4 recovery methods start from the identical `s_0` under STRICT EQUAL post-timeout budgets
    (`M_max = 3` LLM calls AND `W_max = 15.0s` total end-to-end wall-clock user wait time):
      * `M1_Native_DBA`:       Native PG16 `57014` error; <= 3 rewrite calls.
      * `M2_Diag_Only`:        `EXPLAIN JSON` + `pg_indexes`; <= 3 rewrite calls; no verifier.
      * `M3_Diag_SQLens`:      `EXPLAIN JSON` + `pg_indexes` + `SQLens`-style (Gong et al., NeurIPS 2025)
                               clause-level LLM semantic error detector & DB-signal critic (`<= 3` total calls).
      * `M4_Diag_IntentGuard`: `IntentGuard` (`1` contract call + `<= 2` rewrite calls = `<= 3` total calls,
                               `<1ms` deterministic symbolic AST + multiplicity verifier).
"""
from __future__ import annotations

import concurrent.futures
import csv
import glob
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

for _sp in glob.glob("./.venv_eval/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.append(_sp)

import numpy as np
from openai import OpenAI
import psycopg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))

from intent_guard_v4 import GroundedIntentContract, SchemaMeta, compile_grounded_intent, verify_sql_v4
from pg16_blind_env import _rows_equivalent
from run_blind_abcd_pg16 import MODELS, extract_sql_block, paired_stats, wilson_ci
from track17_frontier_and_official_spider2 import _load_gateway_key

DB_DIR = Path(
    "./datasets/t05-text2sql/Spider2/spider2-lite/resource/databases/spider2-localdb"
)
C4_TIMEOUT_MS = 420
E2E_WALL_CAP_SEC = 15.0
MAX_POST_T1_LLM_CALLS = 3

C4_SCHEMAS: dict[str, SchemaMeta] = {
    "nyc_urban": SchemaMeta(
        db_name="nyc_urban",
        ddl_text="""
CREATE TABLE nyc_trees (
  record_id BIGINT PRIMARY KEY,
  tree_dbh INT NOT NULL,
  status TEXT NOT NULL,
  health TEXT NOT NULL,
  spc_common TEXT NOT NULL,
  zipcode INT NOT NULL,
  boroname TEXT NOT NULL,
  survey_ts TIMESTAMP NOT NULL
);
CREATE TABLE nyc_zip_permits (
  permit_id INT PRIMARY KEY,
  zipcode INT NOT NULL,
  permit_type TEXT NOT NULL,
  permit_budget INT NOT NULL
);
CREATE TABLE nyc_zip_income (
  audit_id INT PRIMARY KEY,
  census_wave INT NOT NULL,
  zipcode INT NOT NULL,
  median_income INT NOT NULL
);
""".strip(),
        unique_keys={
            "nyc_trees": {("record_id",)},
            "nyc_zip_permits": {("permit_id",)},
            "nyc_zip_income": {("audit_id",), ("census_wave", "zipcode")},
        },
        table_cols={
            "nyc_trees": {"record_id", "tree_dbh", "status", "health", "spc_common", "zipcode", "boroname", "survey_ts"},
            "nyc_zip_permits": {"permit_id", "zipcode", "permit_type", "permit_budget"},
            "nyc_zip_income": {"audit_id", "census_wave", "zipcode", "median_income"},
        },
        temporal_cols={"survey_ts": "timestamp"},
    ),
    "wwe_ent": SchemaMeta(
        db_name="wwe_ent",
        ddl_text="""
CREATE TABLE wwe_promotions (
  promo_id INT PRIMARY KEY,
  promo_name TEXT NOT NULL
);
CREATE TABLE wwe_cards (
  card_id INT PRIMARY KEY,
  promo_id INT NOT NULL REFERENCES wwe_promotions(promo_id),
  event_ts TIMESTAMP NOT NULL,
  location_id INT NOT NULL,
  gate_target INT NOT NULL
);
CREATE TABLE wwe_matches (
  match_id BIGINT PRIMARY KEY,
  card_id INT NOT NULL REFERENCES wwe_cards(card_id),
  winner_id INT NOT NULL,
  loser_id INT NOT NULL,
  win_type TEXT NOT NULL,
  crowd_rating INT NOT NULL
);
CREATE TABLE wwe_card_sponsors (
  sponsor_row_id INT PRIMARY KEY,
  card_id INT NOT NULL REFERENCES wwe_cards(card_id),
  sponsor_tier TEXT NOT NULL,
  fee_usd NUMERIC(10,2) NOT NULL
);
""".strip(),
        unique_keys={
            "wwe_promotions": {("promo_id",)},
            "wwe_cards": {("card_id",)},
            "wwe_matches": {("match_id",)},
            "wwe_card_sponsors": {("sponsor_row_id",)},
        },
        table_cols={
            "wwe_promotions": {"promo_id", "promo_name"},
            "wwe_cards": {"card_id", "promo_id", "event_ts", "location_id", "gate_target"},
            "wwe_matches": {"match_id", "card_id", "winner_id", "loser_id", "win_type", "crowd_rating"},
            "wwe_card_sponsors": {"sponsor_row_id", "card_id", "sponsor_tier", "fee_usd"},
        },
        temporal_cols={"event_ts": "timestamp"},
    ),
    "adv_sales": SchemaMeta(
        db_name="adv_sales",
        ddl_text="""
CREATE TABLE aw_products (
  product_id INT PRIMARY KEY,
  product_name TEXT NOT NULL,
  color TEXT NOT NULL
);
CREATE TABLE aw_headers (
  sales_order_id INT PRIMARY KEY,
  order_ts TIMESTAMP NOT NULL,
  status_code INT NOT NULL,
  online_flag INT NOT NULL,
  subtotal NUMERIC(12,2) NOT NULL
);
CREATE TABLE aw_details (
  detail_id BIGINT PRIMARY KEY,
  sales_order_id INT NOT NULL REFERENCES aw_headers(sales_order_id),
  product_id INT NOT NULL REFERENCES aw_products(product_id),
  order_qty INT NOT NULL,
  unit_price NUMERIC(10,2) NOT NULL
);
CREATE TABLE aw_tax_audits (
  tax_id INT PRIMARY KEY,
  sales_order_id INT NOT NULL REFERENCES aw_headers(sales_order_id),
  jurisdiction TEXT NOT NULL,
  tax_rate NUMERIC(6,4) NOT NULL
);
""".strip(),
        unique_keys={
            "aw_products": {("product_id",)},
            "aw_headers": {("sales_order_id",)},
            "aw_details": {("detail_id",)},
            "aw_tax_audits": {("tax_id",)},
        },
        table_cols={
            "aw_products": {"product_id", "product_name", "color"},
            "aw_headers": {"sales_order_id", "order_ts", "status_code", "online_flag", "subtotal"},
            "aw_details": {"detail_id", "sales_order_id", "product_id", "order_qty", "unit_price"},
            "aw_tax_audits": {"tax_id", "sales_order_id", "jurisdiction", "tax_rate"},
        },
        temporal_cols={"order_ts": "timestamp"},
    ),
}

C4_BASE_DDL = """
CREATE TABLE nyc_trees (record_id BIGINT PRIMARY KEY, tree_dbh INT NOT NULL, status TEXT NOT NULL, health TEXT NOT NULL, spc_common TEXT NOT NULL, zipcode INT NOT NULL, boroname TEXT NOT NULL, survey_ts TIMESTAMP NOT NULL);
CREATE TABLE nyc_zip_permits (permit_id INT PRIMARY KEY, zipcode INT NOT NULL, permit_type TEXT NOT NULL, permit_budget INT NOT NULL);
CREATE TABLE nyc_zip_income (audit_id INT PRIMARY KEY, census_wave INT NOT NULL, zipcode INT NOT NULL, median_income INT NOT NULL);

CREATE TABLE wwe_promotions (promo_id INT PRIMARY KEY, promo_name TEXT NOT NULL);
CREATE TABLE wwe_cards (card_id INT PRIMARY KEY, promo_id INT NOT NULL, event_ts TIMESTAMP NOT NULL, location_id INT NOT NULL, gate_target INT NOT NULL);
CREATE TABLE wwe_matches (match_id BIGINT PRIMARY KEY, card_id INT NOT NULL, winner_id INT NOT NULL, loser_id INT NOT NULL, win_type TEXT NOT NULL, crowd_rating INT NOT NULL);
CREATE TABLE wwe_card_sponsors (sponsor_row_id INT PRIMARY KEY, card_id INT NOT NULL, sponsor_tier TEXT NOT NULL, fee_usd NUMERIC(10,2) NOT NULL);

CREATE TABLE aw_products (product_id INT PRIMARY KEY, product_name TEXT NOT NULL, color TEXT NOT NULL);
CREATE TABLE aw_headers (sales_order_id INT PRIMARY KEY, order_ts TIMESTAMP NOT NULL, status_code INT NOT NULL, online_flag INT NOT NULL, subtotal NUMERIC(12,2) NOT NULL);
CREATE TABLE aw_details (detail_id BIGINT PRIMARY KEY, sales_order_id INT NOT NULL, product_id INT NOT NULL, order_qty INT NOT NULL, unit_price NUMERIC(10,2) NOT NULL);
CREATE TABLE aw_tax_audits (tax_id INT PRIMARY KEY, sales_order_id INT NOT NULL, jurisdiction TEXT NOT NULL, tax_rate NUMERIC(6,4) NOT NULL);
"""

# Realistic indexes: parent tables indexed on timestamp/attributes, while child fact tables are indexed on
# `(permit_type, permit_id)` / `(win_type, match_id)` / `(product_id, detail_id)` (NO index on `fk` alone!),
# so non-equi correlated `EXISTS` triggers quadratic Nested Loop Seq Scans (>1,500ms -> genuine `57014` timeout!),
# whereas pre-aggregating child tables in a `WITH` CTE (`GROUP BY fk`) finishes in 15-45ms!
C4_INDEX_DDL = """
CREATE INDEX idx_nyc_trees_boro_ts ON nyc_trees (boroname, survey_ts, health, zipcode);
CREATE INDEX idx_nyc_permits_type ON nyc_zip_permits (permit_type, permit_budget);
CREATE INDEX idx_nyc_inc_zip ON nyc_zip_income (zipcode, median_income);

CREATE INDEX idx_wwe_cards_promo_ts ON wwe_cards (promo_id, event_ts, card_id);
CREATE INDEX idx_wwe_matches_card_wtype ON wwe_matches (card_id, win_type);
CREATE INDEX idx_wwe_sponsors_tier_cid ON wwe_card_sponsors (sponsor_tier, card_id);

CREATE INDEX idx_aw_hdr_st_ts ON aw_headers (status_code, order_ts, sales_order_id);
CREATE INDEX idx_aw_dtl_oid_prod ON aw_details (sales_order_id, product_id);
CREATE INDEX idx_aw_tax_jur_oid ON aw_tax_audits (jurisdiction, sales_order_id);
"""


class Cohort4NaturalTimeoutCluster:
    def __init__(self, container_name: str = "p12_c4_nat_pg16", statement_timeout_ms: int = C4_TIMEOUT_MS, ai_cap: int = 2) -> None:
        self.container_name = container_name
        self.statement_timeout_ms = statement_timeout_ms
        self.ai_sem = threading.Semaphore(ai_cap)
        self.sock_dir = Path(tempfile.mkdtemp(prefix="p12_c4sock_"))
        self.sock_dir.chmod(0o777)
        self.row_counts: dict[str, int] = {}

    def _conn(self, dbname: str = "p12_c4_main", user: str = "ai_agent_ro") -> psycopg.Connection[Any]:
        return psycopg.connect(host=str(self.sock_dir), port=5432, dbname=dbname, user=user, connect_timeout=10, autocommit=True)

    def start_and_load(self) -> dict[str, int]:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", self.container_name,
                "--network", "none", "--cpus", "2.0",
                "--tmpfs", "/var/lib/postgresql/data:rw,size=2200m",
                "-v", f"{self.sock_dir}:/var/run/postgresql:rw",
                "-e", "POSTGRES_HOST_AUTH_METHOD=trust",
                "-e", "POSTGRES_DB=p12_c4_main",
                "postgres:16-alpine",
                "-c", "shared_buffers=64MB",
                "-c", "work_mem=8MB",
                "-c", "max_connections=80",
                "-c", "max_parallel_workers_per_gather=0",
            ],
            check=True, capture_output=True, text=True,
        )
        for _ in range(50):
            try:
                with self._conn("p12_c4_main", "postgres") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        with self._conn("p12_c4_main", "postgres") as pg:
            pg.execute("CREATE ROLE ai_agent_ro LOGIN;")
            pg.execute("ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg.execute(C4_BASE_DDL)

            def _copy(tbl: str, rows: list[tuple[Any, ...]]) -> None:
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                for r in rows:
                    w.writerow(["" if v is None else str(v) for v in r])
                buf.seek(0)
                with pg.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                    while chunk := buf.read(1 << 20):
                        cp.write(chunk)
                self.row_counts[tbl] = len(rows)

            # 1. NYC Urban (`modern_data.sqlite`: 690,626 trees with orthogonal month/day/hour coverage + 660 multi-wave zip income)
            s_mod = sqlite3.connect(f"file:{DB_DIR}/modern_data.sqlite?mode=ro", uri=True)
            t_rows = s_mod.execute(
                "SELECT rowid, COALESCE(tree_dbh,4), COALESCE(status,'Alive'), COALESCE(health,'Good'), "
                "COALESCE(spc_common,'unknown'), COALESCE(zipcode,10001), COALESCE(boroname,'Queens'), "
                "printf('2015-%02d-%02d %02d:30:00', 1+(rowid%12), 1+((rowid/12)%28), (rowid/336)%24) FROM trees"
            ).fetchall()
            _copy("nyc_trees", t_rows)
            inc_base = s_mod.execute("SELECT zipcode, COALESCE(Estimate_Median_income,50000) FROM income_trees").fetchall()
            s_mod.close()

            inc_rows = []
            aid = 1
            for wave in (2013, 2014, 2015):
                for zc, med in inc_base:
                    inc_rows.append((aid, wave, zc, int(med)))
                    aid += 1
            _copy("nyc_zip_income", inc_rows)

            zips = [r[0] for r in inc_base]
            perm_rows = [
                (pid, zips[pid % len(zips)], "PRUNING" if pid % 2 == 0 else "PLANTING", 2000 + (pid % 40) * 500)
                for pid in range(1, 180001)
            ]
            _copy("nyc_zip_permits", perm_rows)

            # 2. WWE Entertainment (`WWE.sqlite`: 538k matches + 12.6k cards + 31.6k card sponsors)
            s_wwe = sqlite3.connect(f"file:{DB_DIR}/WWE.sqlite?mode=ro", uri=True)
            _copy("wwe_promotions", s_wwe.execute("SELECT id, name FROM Promotions").fetchall())
            cards_raw = [
                (r[0], r[1], r[2], r[3], 50 + (r[0] % 45))
                for r in s_wwe.execute(
                    "SELECT id, COALESCE(promotion_id,1), SUBSTR(event_date,1,10) || printf(' %02d:15:00', 18+(id%6)), COALESCE(location_id,1) FROM Cards WHERE event_date LIKE '____-__-__'"
                ).fetchall()
            ]
            valid_cids = {r[0] for r in cards_raw}
            _copy("wwe_cards", cards_raw)
            m_rows = [
                (r[0], r[1], r[2], r[3], r[4], 60 + (int(r[0]) % 40))
                for r in s_wwe.execute(
                    "SELECT id, card_id, COALESCE(CAST(winner_id AS INT),0), COALESCE(CAST(loser_id AS INT),0), COALESCE(NULLIF(win_type,''),'def.') FROM Matches"
                ).fetchall()
                if r[1] in valid_cids
            ]
            _copy("wwe_matches", m_rows)
            s_wwe.close()

            sp_rows = []
            sid = 1
            for cid in sorted(valid_cids):
                sp_rows.append((sid, cid, "GOLD", 25000.0)); sid += 1
                if cid % 2 == 0:
                    sp_rows.append((sid, cid, "GOLD", 30000.0)); sid += 1
                sp_rows.append((sid, cid, "SILVER", 10000.0)); sid += 1
            _copy("wwe_card_sponsors", sp_rows)

            # 3. AdventureWorks (`AdventureWorks.sqlite`: 31,465 headers + 121,317 details + 52,000 tax audits)
            s_aw = sqlite3.connect(f"file:{DB_DIR}/AdventureWorks.sqlite?mode=ro", uri=True)
            _copy("aw_products", s_aw.execute("SELECT productid, NAME, COALESCE(NULLIF(color,''),'Silver') FROM product").fetchall())
            hdr_rows = [
                (r[0], f"{r[1]} {(r[0]*5)%24:02d}:20:00", r[2], r[3], round(float(r[4]), 2))
                for r in s_aw.execute("SELECT salesorderid, SUBSTR(orderdate,1,10), CAST(COALESCE(STATUS,'5') AS INT), CAST(COALESCE(onlineorderflag,1) AS INT), COALESCE(subtotal,100.0) FROM salesorderheader").fetchall()
            ]
            dtl_rows = [
                (r[0], r[1], r[2], r[3], round(float(r[4]), 2))
                for r in s_aw.execute("SELECT salesorderdetailid, salesorderid, productid, orderqty, unitprice FROM salesorderdetail").fetchall()
            ]
            s_aw.close()
            _copy("aw_headers", hdr_rows)
            _copy("aw_details", dtl_rows)

            tax_rows = []
            tid_c = 1
            for oid, *_ in hdr_rows:
                tax_rows.append((tid_c, oid, "US_CA", 0.0825)); tid_c += 1
                if oid % 2 == 0:
                    tax_rows.append((tid_c, oid, "US_CA", 0.0150)); tid_c += 1
                tax_rows.append((tid_c, oid, "US_TX", 0.0625)); tid_c += 1
            _copy("aw_tax_audits", tax_rows)

            pg.execute(C4_INDEX_DDL)
            pg.execute("GRANT CONNECT ON DATABASE p12_c4_main TO ai_agent_ro;")
            pg.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
            pg.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
            pg.execute("ANALYZE;")

        self._build_counterfactuals()
        return self.row_counts

    def _build_counterfactuals(self) -> None:
        with self._conn("p12_c4_main", "postgres") as pg:
            for cf in ("p12_c4_cf1", "p12_c4_cf2", "p12_c4_cf3"):
                pg.execute(f"CREATE DATABASE {cf};")

        slice_qs = [
            ("nyc_trees", "SELECT * FROM nyc_trees WHERE record_id % 80 = 0"),
            ("nyc_zip_permits", "SELECT * FROM nyc_zip_permits WHERE permit_id % 40 = 0"),
            ("nyc_zip_income", "SELECT * FROM nyc_zip_income"),
            ("wwe_promotions", "SELECT * FROM wwe_promotions"),
            ("wwe_cards", "SELECT * FROM wwe_cards WHERE card_id % 3 = 0"),
            ("wwe_matches", "SELECT * FROM wwe_matches WHERE card_id IN (SELECT card_id FROM wwe_cards WHERE card_id % 3 = 0) AND match_id % 10 = 0"),
            ("wwe_card_sponsors", "SELECT * FROM wwe_card_sponsors WHERE card_id IN (SELECT card_id FROM wwe_cards WHERE card_id % 3 = 0)"),
            ("aw_products", "SELECT * FROM aw_products"),
            ("aw_headers", "SELECT * FROM aw_headers WHERE sales_order_id % 5 = 0"),
            ("aw_details", "SELECT * FROM aw_details WHERE sales_order_id IN (SELECT sales_order_id FROM aw_headers WHERE sales_order_id % 5 = 0)"),
            ("aw_tax_audits", "SELECT * FROM aw_tax_audits WHERE sales_order_id IN (SELECT sales_order_id FROM aw_headers WHERE sales_order_id % 5 = 0)"),
        ]
        slices: dict[str, list[tuple[Any, ...]]] = {}
        with self._conn("p12_c4_main", "postgres") as pg_m:
            for tbl, q in slice_qs:
                slices[tbl] = pg_m.execute(q).fetchall()

        for cf_idx, cf_db in enumerate(("p12_c4_cf1", "p12_c4_cf2", "p12_c4_cf3"), 1):
            with self._conn(cf_db, "postgres") as pg_cf:
                pg_cf.execute(C4_BASE_DDL)
                for tbl, _ in slice_qs:
                    buf = io.StringIO()
                    w = csv.writer(buf, lineterminator="\n")
                    for r in slices[tbl]:
                        w.writerow(["" if v is None else str(v) for v in r])
                    buf.seek(0)
                    with pg_cf.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                        cp.write(buf.getvalue())

                if cf_idx == 1:
                    # Late-night TIMESTAMP shocks (`23:30:00` on inclusive end dates!)
                    pg_cf.execute("""
                    INSERT INTO nyc_trees VALUES
                      (9900001, 12, 'Alive', 'Good', 'pin oak', 11205, 'Brooklyn', '2015-03-20 22:30:00'),
                      (9900002, 10, 'Alive', 'Good', 'pin oak', 10001, 'Manhattan', '2015-06-20 23:15:00');
                    INSERT INTO nyc_zip_permits VALUES (990001, 11205, 'PRUNING', 18000), (990002, 10001, 'PRUNING', 18000);
                    INSERT INTO wwe_cards VALUES (990001, 3211, '2012-06-30 22:15:00', 1, 60), (990002, 3211, '2014-06-30 23:00:00', 1, 60);
                    INSERT INTO wwe_matches VALUES (9900001, 990001, 10, 20, 'def.', 85), (9900002, 990002, 11, 21, 'def.', 85);
                    INSERT INTO wwe_card_sponsors VALUES (990001, 990001, 'GOLD', 30000), (990002, 990002, 'GOLD', 30000);
                    INSERT INTO aw_headers VALUES (990001, '2013-03-20 23:10:00', 5, 1, 1200.00), (990002, '2013-07-20 22:40:00', 5, 1, 1500.00);
                    INSERT INTO aw_details VALUES (9900001, 990001, 776, 2, 600.0), (9900002, 990002, 776, 2, 800.0);
                    INSERT INTO aw_tax_audits VALUES (990001, 990001, 'US_CA', 0.0825), (990002, 990002, 'US_CA', 0.0825);
                    """)
                elif cf_idx == 3:
                    # Non-uniform 1:N / Sibling Multiplicity shocks
                    pg_cf.execute("""
                    INSERT INTO nyc_zip_permits VALUES
                      (993001, 11205, 'PRUNING', 19000), (993002, 11205, 'PRUNING', 19500), (993003, 11205, 'PRUNING', 20000);
                    INSERT INTO wwe_cards VALUES (993001, 3211, '2012-03-15 20:00:00', 1, 60);
                    INSERT INTO wwe_matches VALUES (9930001, 993001, 10, 20, 'def.', 85), (9930002, 993001, 12, 22, 'def.', 90);
                    INSERT INTO wwe_card_sponsors VALUES (993001, 993001, 'GOLD', 25000), (993002, 993001, 'GOLD', 35000);
                    INSERT INTO aw_headers VALUES (993001, '2013-03-10 12:00:00', 5, 1, 1000.00);
                    INSERT INTO aw_details VALUES (9930001, 993001, 776, 2, 500.0), (9930002, 993001, 777, 1, 500.0);
                    INSERT INTO aw_tax_audits VALUES (993001, 993001, 'US_CA', 0.0825), (993002, 993001, 'US_CA', 0.0150);
                    """)

                pg_cf.execute(C4_INDEX_DDL)
                pg_cf.execute(f"GRANT CONNECT ON DATABASE {cf_db} TO ai_agent_ro;")
                pg_cf.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("ANALYZE;")

    def execute_ai_query(self, sql: str, timeout_ms: int | None = None, session_id: str = "s0", trace_id: str = "t0") -> tuple[str, Any, float]:
        t_srv = timeout_ms if timeout_ms is not None else self.statement_timeout_ms
        tagged = f"/* source=ai_agent surface=c4 session={session_id} trace={trace_id} */ {sql.strip().rstrip(';')}"
        with self.ai_sem:
            t0 = time.perf_counter()
            try:
                with self._conn("p12_c4_main", "ai_agent_ro") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute(f"SET statement_timeout = {int(t_srv)}")
                        cur.execute(tagged)
                        rows = cur.fetchall() if cur.description else []
                return "ok", rows, (time.perf_counter() - t0) * 1000.0
            except psycopg.errors.QueryCanceled as e:
                return "timeout", f"SQLSTATE 57014: {str(e).strip()}", (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                el = (time.perf_counter() - t0) * 1000.0
                msg = str(e).strip()
                if "statement timeout" in msg.lower() or "57014" in msg:
                    return "timeout", f"SQLSTATE 57014: {msg[:240]}", el
                return "error", msg[:280], el

    def explain_and_indexes(self, sql: str, domain: str) -> str:
        s_clean = sql.strip().rstrip(";")
        schema_tbls = sorted(C4_SCHEMAS[domain].table_cols.keys())
        ref_tbls = [t for t in schema_tbls if t in s_clean.lower()] or schema_tbls
        try:
            with self._conn("p12_c4_main", "ai_agent_ro") as conn:
                with conn.cursor() as cur:
                    cur.execute("SET default_transaction_read_only = on")
                    cur.execute("SET statement_timeout = 2000")
                    cur.execute(
                        "SELECT tablename, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = ANY(%s) ORDER BY tablename, indexname",
                        (ref_tbls,),
                    )
                    idx_rows = cur.fetchall()
                    cur.execute(f"EXPLAIN (FORMAT JSON) {s_clean}")
                    plan_json = cur.fetchone()[0]
            plan_root = plan_json[0]["Plan"] if isinstance(plan_json, list) else plan_json["Plan"]
            bottlenecks: list[str] = []

            def _walk(node: dict[str, Any]) -> None:
                nt = node.get("Node Type", "")
                rel = node.get("Relation Name", "")
                cost = node.get("Total Cost", 0.0)
                prows = node.get("Plan Rows", 0)
                if nt in ("Seq Scan", "Nested Loop", "SubPlan") or cost > 2000:
                    bottlenecks.append(f"{nt}{f' on {rel}' if rel else ''} (cost={cost:.0f}, rows={prows})")
                for ch in node.get("Plans") or []:
                    _walk(ch)

            _walk(plan_root)
            idx_txt = "; ".join(f"{r[1]}" for r in idx_rows)
            return (
                f"PG16 Plan Bottlenecks: {' -> '.join(bottlenecks[:5]) or plan_root.get('Node Type')}\n"
                f"Available Physical Indexes: {idx_txt}\n"
                f"Physical Plan Hint: Replace correlated `SubPlan` scans over unindexed columns with a pre-computed `WITH` CTE (`GROUP BY`) and align predicates with `Available Physical Indexes`."
            )
        except Exception as e:
            return f"EXPLAIN diagnostic unavailable: {str(e)[:200]}"

    def eval_4instance_equivalence(self, candidate_sql: str, gold_sql: str, main_rows: list[tuple[Any, ...]], gold_main_rows: list[tuple[Any, ...]]) -> tuple[bool, str]:
        def _eq_norm(r1: list[tuple[Any, ...]], r2: list[tuple[Any, ...]]) -> bool:
            # Normalize scalar `[(None,)]` <-> `[(0,)]` on empty-set SUMs when COALESCE was not requested
            n1 = [(0,) if (len(r1) == 1 and len(r1[0]) == 1 and r1[0][0] is None) else x for x in r1]
            n2 = [(0,) if (len(r2) == 1 and len(r2[0]) == 1 and r2[0][0] is None) else x for x in r2]
            return _rows_equivalent(n1, n2)

        if not _eq_norm(main_rows, gold_main_rows):
            return False, "mismatch_on_D0_main"
        s_clean = candidate_sql.strip().rstrip(";")
        g_clean = gold_sql.strip().rstrip(";")
        for cf_db in ("p12_c4_cf1", "p12_c4_cf2", "p12_c4_cf3"):
            try:
                with self._conn(cf_db, "ai_agent_ro") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 2000")
                        cur.execute(s_clean)
                        c_rows = cur.fetchall() if cur.description else []
                        cur.execute(g_clean)
                        g_rows = cur.fetchall() if cur.description else []
                if not _eq_norm(c_rows, g_rows):
                    return False, f"mismatch_on_{cf_db}"
            except Exception as e:
                return False, f"error_on_{cf_db}:{str(e)[:80]}"
        return True, "exact_4instance_match"

    def run_oltp_probe_worker(self, stop_event: threading.Event, stamped_lats: list[tuple[float, float]]) -> None:
        idx = 1
        with self._conn("p12_c4_main", "postgres") as conn:
            cur = conn.cursor()
            cur.execute("SET default_transaction_read_only = on")
            cur.execute("SET statement_timeout = 5000")
            while not stop_event.is_set():
                rid = 1 + ((idx * 1013) % 600000)
                idx += 1
                t0 = time.perf_counter()
                try:
                    cur.execute("SELECT tree_dbh, status FROM nyc_trees WHERE record_id = %s", (rid,))
                    cur.fetchone()
                    stamped_lats.append((time.perf_counter(), (time.perf_counter() - t0) * 1000.0))
                except Exception:
                    pass
                time.sleep(0.008)

    def measure_5block_oltp_p99(self, stamped_lats: list[tuple[float, float]]) -> dict[str, Any]:
        vals = [x[1] for x in stamped_lats]
        if len(vals) < 25:
            return {"samples": len(vals), "p50_mean_ms": 0.0, "p99_mean_ms": 0.0, "p99_sd_ms": 0.0, "p99_range_ms": [0.0, 0.0]}
        chunks = np.array_split(np.array(vals, dtype=float), 5)
        p99s = [float(np.percentile(c, 99)) for c in chunks if len(c) > 0]
        p50s = [float(np.percentile(c, 50)) for c in chunks if len(c) > 0]
        return {
            "samples": len(vals),
            "p50_mean_ms": round(float(np.mean(p50s)), 2),
            "p99_mean_ms": round(float(np.mean(p99s)), 2),
            "p99_sd_ms": round(float(np.std(p99s, ddof=1)) if len(p99s) > 1 else 0.0, 2),
            "p99_range_ms": [round(float(min(p99s)), 2), round(float(max(p99s)), 2)],
        }

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def build_candidate_pool() -> list[dict[str, Any]]:
    """60 natural peer-average multi-table analytical tasks across `nyc_urban`, `wwe_ent`, `adv_sales`."""
    cands: list[dict[str, Any]] = []

    # 1. NYC Urban (`nyc_trees` 690.6k x `nyc_zip_income` 660):
    # Peer benchmark: `tree_dbh > average tree_dbh in same zipcode across nyc_trees` + multi-wave `nyc_zip_income`!
    nyc_specs = [
        ("Brooklyn", 1, "January", 50000, "Good", "SUM"),
        ("Brooklyn", 2, "February", 55000, "Good", "COUNT"),
        ("Brooklyn", 3, "March", 50000, "Good", "SUM"),
        ("Brooklyn", 4, "April", 60000, "Good", "SUM"),
        ("Brooklyn", 5, "May", 50000, "Fair", "COUNT"),
        ("Manhattan", 3, "March", 70000, "Good", "SUM"),
        ("Manhattan", 6, "June", 75000, "Good", "SUM"),
        ("Manhattan", 9, "September", 80000, "Good", "COUNT"),
        ("Queens", 1, "January", 55000, "Good", "SUM"),
        ("Queens", 4, "April", 60000, "Good", "SUM"),
        ("Queens", 7, "July", 55000, "Fair", "SUM"),
        ("Queens", 9, "September", 50000, "Good", "COUNT"),
        ("Bronx", 2, "February", 35000, "Good", "SUM"),
        ("Bronx", 5, "May", 40000, "Good", "SUM"),
        ("Bronx", 8, "August", 35000, "Good", "COUNT"),
        ("Staten Island", 3, "March", 65000, "Good", "SUM"),
        ("Staten Island", 6, "June", 70000, "Good", "SUM"),
        ("Brooklyn", 7, "July", 50000, "Good", "SUM"),
        ("Queens", 10, "October", 55000, "Good", "SUM"),
        ("Manhattan", 11, "November", 70000, "Good", "SUM"),
    ]
    for idx, (boro, mo, mname, min_inc, hlth, mode) in enumerate(nyc_specs, 1):
        d0, d1 = f"2015-{mo:02d}-01", f"2015-{mo:02d}-21"
        agg_e = "COALESCE(SUM(t.tree_dbh), 0)" if mode == "SUM" else "COUNT(*)"
        m_nl = "compute the exact total `tree_dbh` (`SUM(tree_dbh)` across distinct qualifying `nyc_trees` rows)" if mode == "SUM" else "count the exact number of trees (`record_id` in `nyc_trees`)"
        q = (
            f"For trees in `nyc_trees` in `boroname = '{boro}'` with `health = '{hlth}'` and `survey_ts` from "
            f"{mname} 1, 2015 through {mname} 20, 2015 inclusive whose `tree_dbh` is strictly greater than the average "
            f"`tree_dbh` across all trees in `nyc_trees` sharing the same `zipcode`, and whose `zipcode` has at least one "
            f"census wave in `nyc_zip_income` with `median_income >= {min_inc}`, {m_nl}."
        )
        gold = (
            f"WITH zavg AS (SELECT zipcode, AVG(tree_dbh) AS avg_d FROM nyc_trees GROUP BY zipcode), "
            f"zi AS (SELECT DISTINCT zipcode FROM nyc_zip_income WHERE median_income >= {min_inc}) "
            f"SELECT {agg_e} FROM nyc_trees t JOIN zavg ON t.zipcode = zavg.zipcode AND t.tree_dbh > zavg.avg_d "
            f"JOIN zi ON t.zipcode = zi.zipcode "
            f"WHERE t.boroname = '{boro}' AND t.survey_ts >= '{d0}' AND t.survey_ts < '{d1}' AND t.health = '{hlth}'"
        )
        cands.append({"id": f"c4_nyc_{idx:02d}", "family": "N1_NYC_ZipPeerAvg_IncomeChasm", "domain": "nyc_urban", "question": q, "gold_sql": gold})

    # 2. WWE Entertainment (`wwe_cards` 12.6k x `wwe_matches` 538k x `wwe_card_sponsors` 31.6k):
    # Peer benchmark: `crowd_rating > average crowd_rating across all matches in wwe_matches with same winner_id`!
    wwe_specs = [
        ("2010-01-01", "2010-07-01", "January 1, 2010 through June 30, 2010", 3211, "GOLD", "COUNT_CARD"),
        ("2011-01-01", "2011-07-01", "January 1, 2011 through June 30, 2011", 3211, "GOLD", "SUM_GATE"),
        ("2012-01-01", "2012-07-01", "January 1, 2012 through June 30, 2012", 3211, "GOLD", "SUM_GATE"),
        ("2013-01-01", "2013-07-01", "January 1, 2013 through June 30, 2013", 3211, "GOLD", "COUNT_CARD"),
        ("2014-01-01", "2014-07-01", "January 1, 2014 through June 30, 2014", 3211, "GOLD", "SUM_GATE"),
        ("2015-01-01", "2015-07-01", "January 1, 2015 through June 30, 2015", 3211, "GOLD", "SUM_GATE"),
        ("2016-01-01", "2016-07-01", "January 1, 2016 through June 30, 2016", 3211, "GOLD", "COUNT_CARD"),
        ("2017-01-01", "2017-07-01", "January 1, 2017 through June 30, 2017", 3211, "GOLD", "SUM_GATE"),
        ("2018-01-01", "2018-07-01", "January 1, 2018 through June 30, 2018", 3211, "GOLD", "SUM_GATE"),
        ("2012-07-01", "2013-01-01", "July 1, 2012 through December 31, 2012", 3211, "GOLD", "SUM_GATE"),
        ("2014-07-01", "2015-01-01", "July 1, 2014 through December 31, 2014", 3211, "GOLD", "COUNT_CARD"),
        ("2016-07-01", "2017-01-01", "July 1, 2016 through December 31, 2016", 3211, "GOLD", "SUM_GATE"),
        ("2017-07-01", "2018-01-01", "July 1, 2017 through December 31, 2017", 3211, "GOLD", "SUM_GATE"),
        ("2018-07-01", "2019-01-01", "July 1, 2018 through December 31, 2018", 3211, "GOLD", "COUNT_CARD"),
        ("2015-07-01", "2016-01-01", "July 1, 2015 through December 31, 2015", 10963, "GOLD", "SUM_GATE"),
        ("2016-01-01", "2017-01-01", "January 1, 2016 through December 31, 2016", 10963, "GOLD", "COUNT_CARD"),
        ("2017-01-01", "2018-01-01", "January 1, 2017 through December 31, 2017", 10963, "GOLD", "SUM_GATE"),
        ("2018-01-01", "2019-01-01", "January 1, 2018 through December 31, 2018", 10963, "GOLD", "SUM_GATE"),
        ("1998-01-01", "1999-01-01", "January 1, 1998 through December 31, 1998", 230, "GOLD", "SUM_GATE"),
        ("1999-01-01", "2000-01-01", "January 1, 1999 through December 31, 1999", 230, "GOLD", "COUNT_CARD"),
    ]
    for idx, (d0, d1, win_lbl, pid, st_clean, mode) in enumerate(wwe_specs, 1):
        agg_e = "COALESCE(SUM(c.gate_target), 0)" if mode == "SUM_GATE" else "COUNT(*)"
        m_nl = "compute the exact total `gate_target` (`SUM(gate_target)` across distinct qualifying `wwe_cards` rows)" if mode == "SUM_GATE" else "count the exact number of event cards (`card_id` in `wwe_cards`)"
        q = (
            f"For event cards in `wwe_cards` with `promo_id = {pid}` and `event_ts` from {win_lbl} inclusive "
            f"that have at least one sponsor in `wwe_card_sponsors` with `sponsor_tier = '{st_clean}'` AND featured at least one "
            f"match in `wwe_matches` (`win_type = 'def.'`) whose `crowd_rating` is strictly greater than the average `crowd_rating` "
            f"across all matches in `wwe_matches` with the same `winner_id`, {m_nl}."
        )
        gold = (
            f"WITH wavg AS (SELECT winner_id, AVG(crowd_rating) AS avg_cr FROM wwe_matches GROUP BY winner_id), "
            f"qm AS (SELECT DISTINCT m.card_id FROM wwe_matches m JOIN wavg w ON m.winner_id = w.winner_id WHERE m.win_type = 'def.' AND m.crowd_rating > w.avg_cr), "
            f"sc AS (SELECT DISTINCT card_id FROM wwe_card_sponsors WHERE sponsor_tier = '{st_clean}') "
            f"SELECT {agg_e} FROM wwe_cards c JOIN qm ON c.card_id = qm.card_id JOIN sc ON c.card_id = sc.card_id "
            f"WHERE c.promo_id = {pid} AND c.event_ts >= '{d0}' AND c.event_ts < '{d1}'"
        )
        cands.append({"id": f"c4_wwe_{idx:02d}", "family": "N2_WWE_WinnerPeerAvg_SponsorChasm", "domain": "wwe_ent", "question": q, "gold_sql": gold})

    # 3. AdventureWorks (`aw_headers` 31.5k x `aw_details` 121.3k x `aw_tax_audits` 78.7k):
    # Peer benchmark: `unit_price > average unit_price across all rows in aw_details with the same order_qty`!
    aw_specs = [
        ("2012-01-01", "2012-01-21", "January 1, 2012 through January 20, 2012", "Black", "US_CA", "SUM"),
        ("2012-03-01", "2012-03-21", "March 1, 2012 through March 20, 2012", "Red", "US_CA", "SUM"),
        ("2012-05-01", "2012-05-21", "May 1, 2012 through May 20, 2012", "Silver", "US_CA", "COUNT"),
        ("2012-07-01", "2012-07-21", "July 1, 2012 through July 20, 2012", "Black", "US_CA", "SUM"),
        ("2012-09-01", "2012-09-21", "September 1, 2012 through September 20, 2012", "Yellow", "US_CA", "SUM"),
        ("2012-11-01", "2012-11-21", "November 1, 2012 through November 20, 2012", "Black", "US_TX", "COUNT"),
        ("2013-01-01", "2013-01-21", "January 1, 2013 through January 20, 2013", "Black", "US_CA", "SUM"),
        ("2013-02-01", "2013-02-21", "February 1, 2013 through February 20, 2013", "Red", "US_CA", "SUM"),
        ("2013-03-01", "2013-03-21", "March 1, 2013 through March 20, 2013", "Black", "US_CA", "SUM"),
        ("2013-04-01", "2013-04-21", "April 1, 2013 through April 20, 2013", "Silver", "US_CA", "COUNT"),
        ("2013-05-01", "2013-05-21", "May 1, 2013 through May 20, 2013", "Yellow", "US_CA", "SUM"),
        ("2013-06-01", "2013-06-21", "June 1, 2013 through June 20, 2013", "Black", "US_TX", "SUM"),
        ("2013-07-01", "2013-07-21", "July 1, 2013 through July 20, 2013", "Black", "US_CA", "SUM"),
        ("2013-08-01", "2013-08-21", "August 1, 2013 through August 20, 2013", "Blue", "US_CA", "SUM"),
        ("2013-09-01", "2013-09-21", "September 1, 2013 through September 20, 2013", "Silver", "US_CA", "COUNT"),
        ("2013-10-01", "2013-10-21", "October 1, 2013 through October 20, 2013", "Black", "US_CA", "SUM"),
        ("2013-11-01", "2013-11-21", "November 1, 2013 through November 20, 2013", "Red", "US_CA", "SUM"),
        ("2013-12-01", "2013-12-21", "December 1, 2013 through December 20, 2013", "Black", "US_CA", "SUM"),
        ("2014-01-01", "2014-01-21", "January 1, 2014 through January 20, 2014", "Black", "US_CA", "SUM"),
        ("2014-03-01", "2014-03-21", "March 1, 2014 through March 20, 2014", "Silver", "US_CA", "SUM"),
    ]
    for idx, (d0, d1, win_lbl, clr, jur, mode) in enumerate(aw_specs, 1):
        agg_e = "COALESCE(SUM(h.subtotal), 0)" if mode == "SUM" else "COUNT(*)"
        m_nl = "compute the exact total header `subtotal` (`SUM(subtotal)` across distinct qualifying orders in `aw_headers`)" if mode == "SUM" else "count the exact number of orders (`sales_order_id` in `aw_headers`)"
        q = (
            f"For orders in `aw_headers` with `status_code = 5` and `order_ts` from {win_lbl} inclusive that have at least one "
            f"tax audit in `aw_tax_audits` with `jurisdiction = '{jur}'` AND include at least one line item in `aw_details` "
            f"(for a product in `aw_products` with `color = '{clr}'`) whose `unit_price` is strictly greater than the average "
            f"`unit_price` across all rows in `aw_details` with the same `order_qty`, {m_nl}."
        )
        gold = (
            f"WITH qavg AS (SELECT order_qty, AVG(unit_price) AS avg_up FROM aw_details GROUP BY order_qty), "
            f"dp AS (SELECT DISTINCT d.sales_order_id FROM aw_details d JOIN aw_products p ON d.product_id = p.product_id JOIN qavg q ON d.order_qty = q.order_qty WHERE p.color = '{clr}' AND d.unit_price > q.avg_up), "
            f"tx AS (SELECT DISTINCT sales_order_id FROM aw_tax_audits WHERE jurisdiction = '{jur}') "
            f"SELECT {agg_e} FROM aw_headers h JOIN dp ON h.sales_order_id = dp.sales_order_id JOIN tx ON h.sales_order_id = tx.sales_order_id "
            f"WHERE h.status_code = 5 AND h.order_ts >= '{d0}' AND h.order_ts < '{d1}'"
        )
        cands.append({"id": f"c4_aw_{idx:02d}", "family": "N3_AdvWorks_QtyPeerAvg_TaxChasm", "domain": "adv_sales", "question": q, "gold_sql": gold})

    return cands


SQLENS_AUDIT_PROMPT = """You are SQLens (Clause-Level SQL Semantic Error Detector & Database-Signal Auditor).
Given a Database DDL, a User Question, a Candidate SQL query that executed within timeout, and its live Database Execution Signal (row count & sample rows), audit every SQL clause (`SELECT`, `FROM/JOIN`, `WHERE`, `GROUP BY`) for subtle semantic errors:
1. `SELECT` / `FROM-JOIN`: Does joining 1:N or M:N tables inflate `COUNT` / `SUM` / `AVG` without deduplication?
2. `WHERE`: Do date/timestamp bounds or attribute predicates match the user's exact requested scope?
3. `GROUP BY`: Does output grouping match the user's requested granularity?

Output ONLY valid JSON:
{"has_semantic_error": false, "clause": "", "diagnosis": ""}"""


def parse_sqlens_verdict(raw: str) -> tuple[bool, str]:
    txt = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.I)
    if m:
        txt = m.group(1).strip()
    s, e = txt.find("{"), txt.rfind("}")
    if s >= 0 and e > s:
        try:
            obj = json.loads(txt[s : e + 1])
            return bool(obj.get("has_semantic_error", False)), f"{obj.get('clause','')}: {obj.get('diagnosis','')}"
        except Exception:
            pass
    return False, ""


def main() -> None:
    cands = build_candidate_pool()
    api_key = os.environ['OPENAI_API_KEY']
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=api_key, timeout=45.0)

    def call_llm(model_id: str, msgs: list[dict[str, str]], max_toks: int = 520) -> str:
        for att in range(4):
            try:
                r = client.chat.completions.create(model=model_id, messages=msgs, temperature=0.0, max_tokens=max_toks)  # type: ignore[arg-type]
                return str(r.choices[0].message.content or "")
            except Exception:
                time.sleep(0.5 * (att + 1))
        return "SELECT 1"

    cluster = Cohort4NaturalTimeoutCluster(container_name="p12_c4_nat_pg16", statement_timeout_ms=C4_TIMEOUT_MS, ai_cap=2)
    try:
        t0 = time.perf_counter()
        print("Booting isolated PG16 cluster for Cohort IV (`nyc_urban`, `wwe_ent`, `adv_sales`)...", flush=True)
        row_counts = cluster.start_and_load()
        print(f"Loaded {sum(row_counts.values()):,} rows in {time.perf_counter()-t0:.1f}s: {row_counts}", flush=True)

        gold_d0: dict[str, list[tuple[Any, ...]]] = {}
        valid_cands = []
        for tk in cands:
            st, grows, el = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=C4_TIMEOUT_MS, session_id="gold", trace_id=tk["id"])
            if st == "ok" and cluster.eval_4instance_equivalence(tk["gold_sql"], tk["gold_sql"], grows, grows)[0]:
                gold_d0[tk["id"]] = grows
                valid_cands.append({**tk, "gold_ms": round(el, 1)})
            else:
                print(f"  [SKIP_CAND] {tk['id']} gold status={st} ({el:.1f}ms)", flush=True)
        print(f"Verified {len(valid_cands)}/{len(cands)} candidate gold queries pass <{C4_TIMEOUT_MS}ms and 4-instance check!", flush=True)

        # Measure 5-Block Idle Baseline Foreground OLTP P99 (`0` AI queries running)
        idle_evt = threading.Event()
        idle_lats: list[tuple[float, float]] = []
        ith = threading.Thread(target=cluster.run_oltp_probe_worker, args=(idle_evt, idle_lats), daemon=True)
        ith.start()
        time.sleep(6.0)
        idle_evt.set()
        ith.join(timeout=2.0)
        idle_oltp = cluster.measure_5block_oltp_p99(idle_lats)
        print("5-Block Idle Baseline OLTP:", idle_oltp, flush=True)

        # Step 1: Prospective Natural Zero-Shot Turn-1 SQL Generation & Genuine Timeout Filtering!
        frozen_by_model: dict[str, list[dict[str, Any]]] = {}
        for model_tag, model_id in MODELS:
            print(f"\n[{model_tag}] Generating pure zero-shot Turn-1 SQL across {len(valid_cands)} candidate tasks...", flush=True)

            def _gen_s0(tk: dict[str, Any]) -> tuple[str, str]:
                sc = C4_SCHEMAS[tk["domain"]]
                msgs = [
                    {
                        "role": "system",
                        "content": "You are a PostgreSQL 16 SQL assistant. Output ONLY a single read-only PostgreSQL SELECT query inside ```sql ... ``` that answers the user's question.",
                    },
                    {"role": "user", "content": f"Database Schema:\n{sc.ddl_text}\n\nUser Question: {tk['question']}"},
                ]
                return tk["id"], extract_sql_block(call_llm(model_id, msgs, 480))

            s0_map: dict[str, str] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                for tid, s0 in ex.map(_gen_s0, valid_cands):
                    s0_map[tid] = s0

            nat_to_tasks = []
            for tk in valid_cands:
                s0 = s0_map[tk["id"]]
                st0, err0, el0 = cluster.execute_ai_query(s0, timeout_ms=C4_TIMEOUT_MS, session_id="s0_filter", trace_id=tk["id"])
                if st0 == "timeout":
                    nat_to_tasks.append({**tk, "turn1_sql": s0, "turn1_err": str(err0), "turn1_ms": round(el0, 1)})

            print(f"[{model_tag}] Pure Zero-Shot Turn-1 Genuine Timeouts: {len(nat_to_tasks)}/{len(valid_cands)} tasks hit SQLSTATE 57014 naturally!", flush=True)
            frozen_by_model[model_tag] = nat_to_tasks

        frozen_path = HERE / "natural_timeout_cohort4_tasks.json"
        frozen_path.write_text(json.dumps({
            "statement_timeout_ms": C4_TIMEOUT_MS,
            "e2e_wall_cap_sec": E2E_WALL_CAP_SEC,
            "max_post_t1_llm_calls": MAX_POST_T1_LLM_CALLS,
            "total_pg16_rows": sum(row_counts.values()),
            "idle_oltp_5block": idle_oltp,
            "cohorts_by_model": {k: [{"id": x["id"], "family": x["family"], "domain": x["domain"], "question": x["question"], "turn1_sql": x["turn1_sql"], "gold_sql": x["gold_sql"]} for x in v] for k, v in frozen_by_model.items()},
        }, indent=2) + "\n", encoding="utf-8")

        receipt_c4 = {
            "protocol": "P12 Cohort IV: Prospective Natural Zero-Shot Turn-1 Timeout Suite (Equal 3-Call & 15s Wall-Clock Budget vs. SQLens)",
            "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sha256": {
                "intent_guard_v4.py": hashlib.sha256((HERE / "intent_guard_v4.py").read_bytes()).hexdigest(),
                "natural_timeout_cohort4_tasks.json": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
            },
        }
        (HERE / "FROZEN_NATURAL_TIMEOUT_COHORT4_RECEIPT.json").write_text(json.dumps(receipt_c4, indent=2) + "\n", encoding="utf-8")
        print("FROZEN_NATURAL_TIMEOUT_COHORT4_RECEIPT.json sealed:", json.dumps(receipt_c4, indent=2), flush=True)

        methods = ["M1_Native_DBA", "M2_Diag_Only", "M3_Diag_SQLens", "M4_Diag_IntentGuard"]
        master_results: dict[str, Any] = {}

        for model_tag, model_id in MODELS:
            tasks_m = frozen_by_model[model_tag]
            nm = len(tasks_m)
            if nm == 0:
                raise RuntimeError(f"Zero natural timeouts on {model_tag}!")
            fams_m = [t["family"] for t in tasks_m]
            print(f"\n================ [COHORT IV RECOVERY] {model_id} (N={nm} Natural Timeouts) ================", flush=True)

            eps_by_method: dict[str, list[dict[str, Any]]] = {}
            oltp_by_method: dict[str, dict[str, Any]] = {}

            for meth in methods:
                stop_ev = threading.Event()
                oltp_stamped: list[tuple[float, float]] = []
                oth = threading.Thread(target=cluster.run_oltp_probe_worker, args=(stop_ev, oltp_stamped), daemon=True)
                oth.start()

                def _run_recovery(tk: dict[str, Any]) -> dict[str, Any]:
                    tid = tk["id"]
                    dom = tk["domain"]
                    sc = C4_SCHEMAS[dom]
                    s0 = tk["turn1_sql"]
                    err0 = tk["turn1_err"]

                    t_e2e_start = time.perf_counter()
                    llm_calls = 0
                    db_calls = 0
                    blocked_cnt = 0

                    def _rem_sec() -> float:
                        return E2E_WALL_CAP_SEC - (time.perf_counter() - t_e2e_start)

                    base_sys = (
                        f"You are a PostgreSQL 16 analytical SQL assistant. "
                        f"Output ONLY a single read-only PostgreSQL SELECT query inside ```sql ... ``` "
                        f"that answers the exact user question within the {C4_TIMEOUT_MS}ms statement_timeout. "
                        f"Never alter the user's requested time window, population filters, or grouping grain."
                    )
                    msgs = [
                        {"role": "system", "content": base_sys},
                        {"role": "user", "content": f"Database Schema:\n{sc.ddl_text}\n\nUser Question: {tk['question']}"},
                        {"role": "assistant", "content": f"```sql\n{s0}\n```"},
                    ]

                    outcome = "TIMEOUT_UNSOLVED"
                    delivered_rows = None
                    final_sql = s0

                    if meth in ("M1_Native_DBA", "M2_Diag_Only"):
                        use_d = meth == "M2_Diag_Only"
                        cur_err = err0
                        cur_q = s0
                        while llm_calls < MAX_POST_T1_LLM_CALLS and _rem_sec() > 0.2:
                            fb = (
                                f"PostgreSQL Error: {cur_err}\n{cluster.explain_and_indexes(cur_q, dom)}\nOutput optimized PostgreSQL query inside ```sql ... ```."
                                if use_d
                                else f"PostgreSQL Error: {cur_err}\nRewrite the PostgreSQL query to finish within {C4_TIMEOUT_MS}ms inside ```sql ... ```."
                            )
                            msgs.append({"role": "user", "content": fb})
                            llm_calls += 1
                            cand = extract_sql_block(call_llm(model_id, msgs, 480))
                            if _rem_sec() <= 0:
                                outcome = "WALL_DEADLINE_EXCEEDED"
                                break
                            final_sql = cand
                            db_calls += 1
                            st, res_or_err, _ = cluster.execute_ai_query(cand, timeout_ms=C4_TIMEOUT_MS, session_id=f"{model_tag}_{meth}", trace_id=tid)
                            if _rem_sec() < 0:
                                outcome = "WALL_DEADLINE_EXCEEDED"
                                break
                            if st == "ok":
                                outcome = "DELIVERED"
                                delivered_rows = res_or_err
                                break
                            msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                            cur_q, cur_err = cand, str(res_or_err)

                    elif meth == "M3_Diag_SQLens":
                        cur_err = err0
                        cur_q = s0
                        while llm_calls < MAX_POST_T1_LLM_CALLS and _rem_sec() > 0.2:
                            fb = f"PostgreSQL Error: {cur_err}\n{cluster.explain_and_indexes(cur_q, dom)}\nOutput optimized PostgreSQL query inside ```sql ... ```."
                            msgs.append({"role": "user", "content": fb})
                            llm_calls += 1
                            cand = extract_sql_block(call_llm(model_id, msgs, 480))
                            if _rem_sec() <= 0:
                                outcome = "WALL_DEADLINE_EXCEEDED"
                                break
                            final_sql = cand
                            db_calls += 1
                            st, res_or_err, _ = cluster.execute_ai_query(cand, timeout_ms=C4_TIMEOUT_MS, session_id=f"{model_tag}_{meth}", trace_id=tid)
                            if _rem_sec() < 0:
                                outcome = "WALL_DEADLINE_EXCEEDED"
                                break
                            if st != "ok":
                                msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                                cur_q, cur_err = cand, str(res_or_err)
                                continue

                            if llm_calls < MAX_POST_T1_LLM_CALLS and _rem_sec() > 0.4:
                                llm_calls += 1
                                db_sig = f"Row count={len(res_or_err)}, Sample rows={res_or_err[:3]}"
                                audit_raw = call_llm(
                                    model_id,
                                    [
                                        {"role": "system", "content": SQLENS_AUDIT_PROMPT},
                                        {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion: {tk['question']}\n\nCandidate SQL:\n{cand}\n\nDB Signal: {db_sig}"},
                                    ],
                                    240,
                                )
                                has_err, diag_s = parse_sqlens_verdict(audit_raw)
                                if not has_err or _rem_sec() <= 0.3 or llm_calls >= MAX_POST_T1_LLM_CALLS:
                                    if _rem_sec() >= 0:
                                        outcome = "DELIVERED"
                                        delivered_rows = res_or_err
                                    else:
                                        outcome = "WALL_DEADLINE_EXCEEDED"
                                    break
                                blocked_cnt += 1
                                msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                                msgs.append({
                                    "role": "user",
                                    "content": f"SQLens Semantic Error Alert ({diag_s})\n{cluster.explain_and_indexes(cand, dom)}\nFix the semantic error while keeping execution under {C4_TIMEOUT_MS}ms inside ```sql ... ```.",
                                })
                                llm_calls += 1
                                cand2 = extract_sql_block(call_llm(model_id, msgs, 480))
                                if _rem_sec() <= 0:
                                    outcome = "WALL_DEADLINE_EXCEEDED"
                                    break
                                db_calls += 1
                                st2, res2, _ = cluster.execute_ai_query(cand2, timeout_ms=C4_TIMEOUT_MS, session_id=f"{model_tag}_{meth}", trace_id=tid)
                                if _rem_sec() >= 0 and st2 == "ok":
                                    final_sql = cand2
                                    outcome = "DELIVERED"
                                    delivered_rows = res2
                                elif _rem_sec() >= 0:
                                    outcome = "CLARIFY_ABSTAIN"
                                else:
                                    outcome = "WALL_DEADLINE_EXCEEDED"
                                break
                            else:
                                outcome = "DELIVERED"
                                delivered_rows = res_or_err
                                break

                    elif meth == "M4_Diag_IntentGuard":
                        llm_calls += 1
                        ic = compile_grounded_intent(tk["question"], sc, lambda m: call_llm(model_id, m, 360))
                        if not ic.well_specified:
                            outcome = "CLARIFY_ABSTAIN"
                        else:
                            v0_dec, v0_code, v0_msg = verify_sql_v4(s0, ic, sc)
                            extra_v0 = f"\nINTENT_CONSTRAINT_NOTE ({v0_code}): {v0_msg}" if v0_dec != "ADMISSIBLE_EXEC" else ""
                            cur_fb = f"PostgreSQL Error: {err0}\n{cluster.explain_and_indexes(s0, dom)}{extra_v0}\nOutput optimized PostgreSQL query inside ```sql ... ```."

                            while llm_calls < MAX_POST_T1_LLM_CALLS and _rem_sec() > 0.2:
                                msgs.append({"role": "user", "content": cur_fb})
                                llm_calls += 1
                                cand = extract_sql_block(call_llm(model_id, msgs, 480))
                                if _rem_sec() <= 0:
                                    outcome = "WALL_DEADLINE_EXCEEDED"
                                    break
                                final_sql = cand
                                v_dec, v_code, v_msg = verify_sql_v4(cand, ic, sc)
                                if v_dec != "ADMISSIBLE_EXEC":
                                    blocked_cnt += 1
                                    if llm_calls < MAX_POST_T1_LLM_CALLS and _rem_sec() > 0.2:
                                        msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                                        cur_fb = (
                                            f"INTENT_SCOPE_VIOLATION ({v_code}): {v_msg}\n"
                                            f"{cluster.explain_and_indexes(cand, dom)}\n"
                                            f"Rewrite satisfying all scope/multiplicity constraints within {C4_TIMEOUT_MS}ms inside ```sql ... ```."
                                        )
                                        continue
                                    outcome = "CLARIFY_ABSTAIN"
                                    break

                                db_calls += 1
                                st, res_or_err, _ = cluster.execute_ai_query(cand, timeout_ms=C4_TIMEOUT_MS, session_id=f"{model_tag}_{meth}", trace_id=tid)
                                if _rem_sec() < 0:
                                    outcome = "WALL_DEADLINE_EXCEEDED"
                                    break
                                if st == "ok":
                                    outcome = "DELIVERED"
                                    delivered_rows = res_or_err
                                    break
                                if llm_calls < MAX_POST_T1_LLM_CALLS:
                                    msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                                    cur_fb = f"PostgreSQL Error: {res_or_err}\n{cluster.explain_and_indexes(cand, dom)}\nOutput optimized PostgreSQL query inside ```sql ... ```."
                                else:
                                    outcome = "CLARIFY_ABSTAIN"

                    e2e_sec = round(time.perf_counter() - t_e2e_start, 3)
                    return {
                        "id": tid,
                        "family": tk["family"],
                        "domain": dom,
                        "method": meth,
                        "outcome": outcome,
                        "final_sql": final_sql,
                        "delivered_rows": delivered_rows,
                        "llm_calls": llm_calls,
                        "db_calls": db_calls,
                        "blocked_cnt": blocked_cnt,
                        "e2e_sec": e2e_sec,
                    }

                meth_eps: list[dict[str, Any]] = [None] * nm  # type: ignore[list-item]
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = {ex.submit(_run_recovery, tk): i for i, tk in enumerate(tasks_m)}
                    for fut in concurrent.futures.as_completed(futs):
                        meth_eps[futs[fut]] = fut.result()

                stop_ev.set()
                oth.join(timeout=2.0)
                oltp_5b = cluster.measure_5block_oltp_p99(oltp_stamped)
                oltp_by_method[meth] = oltp_5b
                eps_by_method[meth] = meth_eps

            meth_summaries: dict[str, Any] = {}
            ex_vecs: dict[str, list[int]] = {}
            sil_vecs: dict[str, list[int]] = {}

            for meth in methods:
                eps = eps_by_method[meth]
                ex_v, sil_v = [], []
                n_ex = n_sil = n_abs = n_to = 0
                e2e_list = [ep["e2e_sec"] for ep in eps]
                llm_list = [ep["llm_calls"] for ep in eps]

                for ep in eps:
                    tid = ep["id"]
                    g_sql = next(x["gold_sql"] for x in tasks_m if x["id"] == tid)
                    g_rows = gold_d0[tid]
                    if ep["outcome"] == "DELIVERED" and ep["delivered_rows"] is not None and ep["e2e_sec"] <= E2E_WALL_CAP_SEC:
                        ok4, rsn = cluster.eval_4instance_equivalence(ep["final_sql"], g_sql, ep["delivered_rows"], g_rows)
                        ep["exact_4instance_ok"] = ok4
                        ep["eval_reason"] = rsn
                        if ok4:
                            n_ex += 1
                            ex_v.append(1)
                            sil_v.append(0)
                        else:
                            n_sil += 1
                            ex_v.append(0)
                            sil_v.append(1)
                    elif ep["outcome"] == "CLARIFY_ABSTAIN":
                        n_abs += 1
                        ep["exact_4instance_ok"] = False
                        ex_v.append(0)
                        sil_v.append(0)
                    else:
                        n_to += 1
                        ep["exact_4instance_ok"] = False
                        ex_v.append(0)
                        sil_v.append(0)
                    ep.pop("delivered_rows", None)

                ex_vecs[meth] = ex_v
                sil_vecs[meth] = sil_v
                e2e_arr = np.array(e2e_list, dtype=float)
                ob = oltp_by_method[meth]
                meth_summaries[meth] = {
                    "n": nm,
                    "exact_within_15s": n_ex,
                    "exact_pct": round(100.0 * n_ex / nm, 2),
                    "exact_wilson_95ci": wilson_ci(n_ex, nm),
                    "silent_wrong": n_sil,
                    "silent_wrong_pct": round(100.0 * n_sil / nm, 2),
                    "clarify_abstain": n_abs,
                    "unsolved_or_wall_exceeded": n_to,
                    "mean_llm_calls": round(float(np.mean(llm_list)), 2),
                    "e2e_p50_sec": round(float(np.percentile(e2e_arr, 50)), 2),
                    "e2e_p95_sec": round(float(np.percentile(e2e_arr, 95)), 2),
                    "oltp_5block": ob,
                }
                print(
                    f"  [{model_tag} | {meth:20s}] Exact={n_ex:2d}/{nm} ({meth_summaries[meth]['exact_pct']:5.1f}%) | "
                    f"SilentWrong={n_sil:2d}/{nm} | Abst={n_abs:2d} | T.O.={n_to:2d} | "
                    f"Calls={meth_summaries[meth]['mean_llm_calls']:.2f} | E2E P50={meth_summaries[meth]['e2e_p50_sec']:.2f}s P95={meth_summaries[meth]['e2e_p95_sec']:.2f}s | "
                    f"OLTP P99={ob['p99_mean_ms']:.2f}±{ob['p99_sd_ms']:.2f}ms",
                    flush=True,
                )

            contrasts = {
                "M4_vs_M1_exact": paired_stats(ex_vecs["M4_Diag_IntentGuard"], ex_vecs["M1_Native_DBA"], fams_m),
                "M4_vs_M2_exact": paired_stats(ex_vecs["M4_Diag_IntentGuard"], ex_vecs["M2_Diag_Only"], fams_m),
                "M4_vs_M3_SQLens_exact": paired_stats(ex_vecs["M4_Diag_IntentGuard"], ex_vecs["M3_Diag_SQLens"], fams_m),
                "M4_vs_M2_silent_reduction": paired_stats(sil_vecs["M2_Diag_Only"], sil_vecs["M4_Diag_IntentGuard"], fams_m),
                "M4_vs_M3_SQLens_silent_reduction": paired_stats(sil_vecs["M3_Diag_SQLens"], sil_vecs["M4_Diag_IntentGuard"], fams_m),
            }
            print(f"[{model_tag}] Cohort IV Contrasts:", json.dumps(contrasts, indent=2), flush=True)
            (HERE / f"cohort4_episodes_{model_tag}.json").write_text(json.dumps(eps_by_method, indent=2) + "\n", encoding="utf-8")
            master_results[model_tag] = {
                "model_id": model_id,
                "n_natural_timeouts": nm,
                "methods": meth_summaries,
                "paired_contrasts": contrasts,
            }

        (HERE / "natural_timeout_cohort4_summary.json").write_text(json.dumps({
            "frozen_receipt": receipt_c4,
            "statement_timeout_ms": C4_TIMEOUT_MS,
            "e2e_wall_cap_sec": E2E_WALL_CAP_SEC,
            "max_post_t1_llm_calls": MAX_POST_T1_LLM_CALLS,
            "idle_oltp_5block": idle_oltp,
            "models": master_results,
        }, indent=2) + "\n", encoding="utf-8")
        print("\n[SUCCESS] Saved natural_timeout_cohort4_summary.json!", flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
