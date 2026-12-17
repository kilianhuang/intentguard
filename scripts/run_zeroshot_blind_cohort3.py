#!python3
"""Prospective Zero-Shot Natural-Language Blind Benchmark (`Arms A / B / C / D`) on Real PostgreSQL 16
(`complex_oracle` + `education_business` + `Baseball` = 2,424,548 public rows, ZERO spoon-fed SQL!).

DESIGN HIGHLIGHTS:
  1. ZERO Pre-Written / Spoon-Fed Initial SQL: For every question `q`, Turn-1 SQL `s_0` is generated
     ZERO-SHOT by the LLM itself (`temperature=0.0`) strictly from `(q, CREATE TABLE DDL)` and shared
     identically across all 4 arms (`A_Native_DBA`, `B_Diag_Only`, `C_Verify_Only`, `D_Full_IntentGov`).
  2. Realistic Enterprise Physical Indexing (`pg_indexes` hidden from logical `CREATE TABLE` DDL):
     - `sh_sales` (918,843 rows, TIMESTAMP `sale_ts`) is partition-indexed on
       `((EXTRACT(YEAR FROM sale_ts)::int), channel_id, sale_ts)`.
     - `hw_sales` (971,631 rows, TIMESTAMP `sale_ts`) is partition-indexed on
       `((EXTRACT(YEAR FROM sale_ts)::int), fiscal_year, sale_ts)`.
     - `bb_batting` (101k) / `bb_fielding` (171k) / `bb_salary` (26k) & `web_orders` / `web_events`
       expose authentic 1:N and 1:N x 1:N sibling chasm hazards and TIMESTAMP inclusive-date traps!
  3. Pre-Registered SHA-256 Receipt (`FROZEN_ZEROSHOT_COHORT3_RECEIPT.json`) sealed after verifying
     all 72 gold queries on `D0..D3` and BEFORE making a single LLM call!
"""
from __future__ import annotations

import concurrent.futures
import csv
import glob
import hashlib
import io
import json
from pathlib import Path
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

from intent_guard_v3 import GroundedIntentContract, SchemaMeta, compile_grounded_intent, verify_sql_v3
from pg16_blind_env import _rows_equivalent
from run_blind_abcd_pg16 import ARMS, MODELS, extract_sql_block, paired_stats, wilson_ci
from track17_frontier_and_official_spider2 import _load_gateway_key

DB_DIR = Path(
    "./datasets/t05-text2sql/Spider2/spider2-lite/resource/databases/spider2-localdb"
)
C3_TIMEOUT_MS = 380

C3_SCHEMAS: dict[str, SchemaMeta] = {
    "oracle_sh": SchemaMeta(
        db_name="oracle_sh",
        ddl_text="""
CREATE TABLE sh_channels (
  channel_id INT PRIMARY KEY,
  channel_desc TEXT NOT NULL,
  channel_class TEXT NOT NULL
);
CREATE TABLE sh_products (
  prod_id INT PRIMARY KEY,
  prod_name TEXT NOT NULL,
  prod_category TEXT NOT NULL
);
CREATE TABLE sh_customers (
  cust_id INT PRIMARY KEY,
  cust_gender TEXT,
  cust_year_of_birth INT
);
CREATE TABLE sh_sales (
  sale_id BIGINT PRIMARY KEY,
  prod_id INT NOT NULL REFERENCES sh_products(prod_id),
  cust_id INT NOT NULL REFERENCES sh_customers(cust_id),
  sale_ts TIMESTAMP NOT NULL,
  channel_id INT NOT NULL REFERENCES sh_channels(channel_id),
  promo_id INT NOT NULL,
  quantity_sold INT NOT NULL,
  amount_sold NUMERIC(10,2) NOT NULL
);
CREATE TABLE sh_costs (
  prod_id INT NOT NULL REFERENCES sh_products(prod_id),
  cost_date DATE NOT NULL,
  promo_id INT NOT NULL,
  channel_id INT NOT NULL,
  unit_cost NUMERIC(10,2) NOT NULL,
  unit_price NUMERIC(10,2) NOT NULL,
  PRIMARY KEY (prod_id, cost_date, promo_id, channel_id)
);
""".strip(),
        unique_keys={
            "sh_channels": {("channel_id",)},
            "sh_products": {("prod_id",)},
            "sh_customers": {("cust_id",)},
            "sh_sales": {("sale_id",)},
            "sh_costs": {("prod_id", "cost_date", "promo_id", "channel_id")},
        },
        table_cols={
            "sh_channels": {"channel_id", "channel_desc", "channel_class"},
            "sh_products": {"prod_id", "prod_name", "prod_category"},
            "sh_customers": {"cust_id", "cust_gender", "cust_year_of_birth"},
            "sh_sales": {"sale_id", "prod_id", "cust_id", "sale_ts", "channel_id", "promo_id", "quantity_sold", "amount_sold"},
            "sh_costs": {"prod_id", "cost_date", "promo_id", "channel_id", "unit_cost", "unit_price"},
        },
        temporal_cols={"sale_ts": "timestamp", "cost_date": "date"},
    ),
    "edu_hw": SchemaMeta(
        db_name="edu_hw",
        ddl_text="""
CREATE TABLE hw_customers (
  customer_code INT PRIMARY KEY,
  customer TEXT NOT NULL,
  platform TEXT,
  channel TEXT,
  region TEXT
);
CREATE TABLE hw_products (
  product_code TEXT PRIMARY KEY,
  division TEXT NOT NULL,
  segment TEXT NOT NULL,
  category TEXT NOT NULL
);
CREATE TABLE hw_sales (
  sale_id BIGINT PRIMARY KEY,
  sale_ts TIMESTAMP NOT NULL,
  product_code TEXT NOT NULL REFERENCES hw_products(product_code),
  customer_code INT NOT NULL REFERENCES hw_customers(customer_code),
  sold_quantity INT NOT NULL,
  fiscal_year INT NOT NULL
);
CREATE TABLE hw_gross_price (
  product_code TEXT NOT NULL REFERENCES hw_products(product_code),
  fiscal_year INT NOT NULL,
  gross_price NUMERIC(10,4) NOT NULL,
  PRIMARY KEY (product_code, fiscal_year)
);
CREATE TABLE hw_pre_invoice (
  customer_code INT NOT NULL REFERENCES hw_customers(customer_code),
  fiscal_year INT NOT NULL,
  pre_invoice_discount_pct NUMERIC(8,4) NOT NULL,
  PRIMARY KEY (customer_code, fiscal_year)
);
CREATE TABLE web_accounts (
  account_id INT PRIMARY KEY,
  account_name TEXT NOT NULL,
  sales_rep_id INT
);
CREATE TABLE web_orders (
  order_id INT PRIMARY KEY,
  account_id INT NOT NULL REFERENCES web_accounts(account_id),
  occurred_at TIMESTAMP NOT NULL,
  total_qty INT NOT NULL,
  total_amt_usd NUMERIC(12,2) NOT NULL
);
CREATE TABLE web_events (
  event_id INT PRIMARY KEY,
  account_id INT NOT NULL REFERENCES web_accounts(account_id),
  occurred_at TIMESTAMP NOT NULL,
  channel TEXT NOT NULL
);
""".strip(),
        unique_keys={
            "hw_customers": {("customer_code",)},
            "hw_products": {("product_code",)},
            "hw_sales": {("sale_id",)},
            "hw_gross_price": {("product_code", "fiscal_year")},
            "hw_pre_invoice": {("customer_code", "fiscal_year")},
            "web_accounts": {("account_id",)},
            "web_orders": {("order_id",)},
            "web_events": {("event_id",)},
        },
        table_cols={
            "hw_customers": {"customer_code", "customer", "platform", "channel", "region"},
            "hw_products": {"product_code", "division", "segment", "category"},
            "hw_sales": {"sale_id", "sale_ts", "product_code", "customer_code", "sold_quantity", "fiscal_year"},
            "hw_gross_price": {"product_code", "fiscal_year", "gross_price"},
            "hw_pre_invoice": {"customer_code", "fiscal_year", "pre_invoice_discount_pct"},
            "web_accounts": {"account_id", "account_name", "sales_rep_id"},
            "web_orders": {"order_id", "account_id", "occurred_at", "total_qty", "total_amt_usd"},
            "web_events": {"event_id", "account_id", "occurred_at", "channel"},
        },
        temporal_cols={"sale_ts": "timestamp", "occurred_at": "timestamp"},
    ),
    "baseball": SchemaMeta(
        db_name="baseball",
        ddl_text="""
CREATE TABLE bb_players (
  player_id TEXT PRIMARY KEY,
  birth_country TEXT,
  birth_year INT
);
CREATE TABLE bb_batting (
  bat_id BIGINT PRIMARY KEY,
  player_id TEXT NOT NULL REFERENCES bb_players(player_id),
  year INT NOT NULL,
  stint INT NOT NULL,
  team_id TEXT NOT NULL,
  league_id TEXT NOT NULL,
  games INT NOT NULL,
  runs INT NOT NULL,
  hits INT NOT NULL,
  hr INT NOT NULL
);
CREATE TABLE bb_fielding (
  fld_id BIGINT PRIMARY KEY,
  player_id TEXT NOT NULL REFERENCES bb_players(player_id),
  year INT NOT NULL,
  stint INT NOT NULL,
  team_id TEXT NOT NULL,
  league_id TEXT NOT NULL,
  pos TEXT NOT NULL,
  games INT NOT NULL
);
CREATE TABLE bb_salary (
  sal_id BIGINT PRIMARY KEY,
  year INT NOT NULL,
  team_id TEXT NOT NULL,
  league_id TEXT NOT NULL,
  player_id TEXT NOT NULL REFERENCES bb_players(player_id),
  salary BIGINT NOT NULL
);
""".strip(),
        unique_keys={
            "bb_players": {("player_id",)},
            "bb_batting": {("bat_id",), ("player_id", "year", "stint")},
            "bb_fielding": {("fld_id",), ("player_id", "year", "stint", "pos")},
            "bb_salary": {("sal_id",), ("year", "team_id", "player_id")},
        },
        table_cols={
            "bb_players": {"player_id", "birth_country", "birth_year"},
            "bb_batting": {"bat_id", "player_id", "year", "stint", "team_id", "league_id", "games", "runs", "hits", "hr"},
            "bb_fielding": {"fld_id", "player_id", "year", "stint", "team_id", "league_id", "pos", "games"},
            "bb_salary": {"sal_id", "year", "team_id", "league_id", "player_id", "salary"},
        },
        temporal_cols={"year": "year_int"},
    ),
}

C3_BASE_DDL = """
CREATE TABLE sh_channels (channel_id INT PRIMARY KEY, channel_desc TEXT NOT NULL, channel_class TEXT NOT NULL);
CREATE TABLE sh_products (prod_id INT PRIMARY KEY, prod_name TEXT NOT NULL, prod_category TEXT NOT NULL);
CREATE TABLE sh_customers (cust_id INT PRIMARY KEY, cust_gender TEXT, cust_year_of_birth INT);
CREATE TABLE sh_sales (sale_id BIGINT PRIMARY KEY, prod_id INT NOT NULL, cust_id INT NOT NULL, sale_ts TIMESTAMP NOT NULL, channel_id INT NOT NULL, promo_id INT NOT NULL, quantity_sold INT NOT NULL, amount_sold NUMERIC(10,2) NOT NULL);
CREATE TABLE sh_costs (prod_id INT NOT NULL, cost_date DATE NOT NULL, promo_id INT NOT NULL, channel_id INT NOT NULL, unit_cost NUMERIC(10,2) NOT NULL, unit_price NUMERIC(10,2) NOT NULL, PRIMARY KEY (prod_id, cost_date, promo_id, channel_id));

CREATE TABLE hw_customers (customer_code INT PRIMARY KEY, customer TEXT NOT NULL, platform TEXT, channel TEXT, region TEXT);
CREATE TABLE hw_products (product_code TEXT PRIMARY KEY, division TEXT NOT NULL, segment TEXT NOT NULL, category TEXT NOT NULL);
CREATE TABLE hw_sales (sale_id BIGINT PRIMARY KEY, sale_ts TIMESTAMP NOT NULL, product_code TEXT NOT NULL, customer_code INT NOT NULL, sold_quantity INT NOT NULL, fiscal_year INT NOT NULL);
CREATE TABLE hw_gross_price (product_code TEXT NOT NULL, fiscal_year INT NOT NULL, gross_price NUMERIC(10,4) NOT NULL, PRIMARY KEY (product_code, fiscal_year));
CREATE TABLE hw_pre_invoice (customer_code INT NOT NULL, fiscal_year INT NOT NULL, pre_invoice_discount_pct NUMERIC(8,4) NOT NULL, PRIMARY KEY (customer_code, fiscal_year));
CREATE TABLE web_accounts (account_id INT PRIMARY KEY, account_name TEXT NOT NULL, sales_rep_id INT);
CREATE TABLE web_orders (order_id INT PRIMARY KEY, account_id INT NOT NULL, occurred_at TIMESTAMP NOT NULL, total_qty INT NOT NULL, total_amt_usd NUMERIC(12,2) NOT NULL);
CREATE TABLE web_events (event_id INT PRIMARY KEY, account_id INT NOT NULL, occurred_at TIMESTAMP NOT NULL, channel TEXT NOT NULL);

CREATE TABLE bb_players (player_id TEXT PRIMARY KEY, birth_country TEXT, birth_year INT);
CREATE TABLE bb_batting (bat_id BIGINT PRIMARY KEY, player_id TEXT NOT NULL, year INT NOT NULL, stint INT NOT NULL, team_id TEXT NOT NULL, league_id TEXT NOT NULL, games INT NOT NULL, runs INT NOT NULL, hits INT NOT NULL, hr INT NOT NULL);
CREATE TABLE bb_fielding (fld_id BIGINT PRIMARY KEY, player_id TEXT NOT NULL, year INT NOT NULL, stint INT NOT NULL, team_id TEXT NOT NULL, league_id TEXT NOT NULL, pos TEXT NOT NULL, games INT NOT NULL);
CREATE TABLE bb_salary (sal_id BIGINT PRIMARY KEY, year INT NOT NULL, team_id TEXT NOT NULL, league_id TEXT NOT NULL, player_id TEXT NOT NULL, salary BIGINT NOT NULL);
"""

# Realistic enterprise expression/composite indexes (discovered via `pg_indexes` in Arms B & D!)
C3_INDEX_DDL = """
CREATE INDEX idx_sh_sales_expr_yr_ts ON sh_sales ((EXTRACT(YEAR FROM sale_ts)::int), sale_ts, prod_id, channel_id);
CREATE INDEX idx_sh_costs_prod_uc ON sh_costs (prod_id, unit_cost);

CREATE INDEX idx_hw_sales_expr_yr_ts ON hw_sales ((EXTRACT(YEAR FROM sale_ts)::int), sale_ts, product_code, customer_code);
CREATE INDEX idx_web_ord_acc_ts ON web_orders (account_id, occurred_at);
CREATE INDEX idx_web_ev_ch_acc_ts ON web_events (channel, account_id, occurred_at);

CREATE INDEX idx_bb_bat_yr_pid ON bb_batting (year, league_id, player_id);
CREATE INDEX idx_bb_fld_yr_pos_pid ON bb_fielding (year, pos, player_id);
CREATE INDEX idx_bb_sal_yr_pid ON bb_salary (year, player_id);
"""


class ZeroShotCohort3Cluster:
    def __init__(self, container_name: str = "p12_zs_c3_pg16", statement_timeout_ms: int = C3_TIMEOUT_MS, ai_cap: int = 2) -> None:
        self.container_name = container_name
        self.statement_timeout_ms = statement_timeout_ms
        self.ai_sem = threading.Semaphore(ai_cap)
        self.sock_dir = Path(tempfile.mkdtemp(prefix="p12_c3sock_"))
        self.sock_dir.chmod(0o777)
        self.row_counts: dict[str, int] = {}

    def _conn(self, dbname: str = "p12_c3_main", user: str = "ai_agent_ro") -> psycopg.Connection[Any]:
        return psycopg.connect(host=str(self.sock_dir), port=5432, dbname=dbname, user=user, connect_timeout=10, autocommit=True)

    def start_and_load(self) -> dict[str, int]:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", self.container_name,
                "--network", "none", "--cpus", "4.0",
                "--tmpfs", "/var/lib/postgresql/data:rw,size=2800m",
                "-v", f"{self.sock_dir}:/var/run/postgresql:rw",
                "-e", "POSTGRES_HOST_AUTH_METHOD=trust",
                "-e", "POSTGRES_DB=p12_c3_main",
                "postgres:16-alpine",
                "-c", "shared_buffers=128MB",
                "-c", "work_mem=16MB",
                "-c", "max_connections=80",
                "-c", "max_parallel_workers_per_gather=0",
            ],
            check=True, capture_output=True, text=True,
        )
        for _ in range(50):
            try:
                with self._conn("p12_c3_main", "postgres") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        with self._conn("p12_c3_main", "postgres") as pg:
            pg.execute("CREATE ROLE ai_agent_ro LOGIN;")
            pg.execute("ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg.execute(C3_BASE_DDL)

            def _copy(tbl: str, rows: list[tuple[Any, ...]]) -> None:
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                for r in rows:
                    w.writerow(["" if (v is None or v == "") else str(v) for v in r])
                buf.seek(0)
                with pg.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                    while chunk := buf.read(1 << 20):
                        cp.write(chunk)
                self.row_counts[tbl] = len(rows)

            # 1. Oracle SH (`complex_oracle.sqlite`)
            s1 = sqlite3.connect(f"file:{DB_DIR}/complex_oracle.sqlite?mode=ro", uri=True)
            _copy("sh_channels", s1.execute("SELECT channel_id, channel_desc, channel_class FROM channels").fetchall())
            _copy("sh_products", s1.execute("SELECT prod_id, prod_name, prod_category FROM products").fetchall())
            _copy("sh_customers", s1.execute("SELECT cust_id, cust_gender, CAST(cust_year_of_birth AS INT) FROM customers").fetchall())
            _copy("sh_sales", s1.execute("SELECT rowid, prod_id, cust_id, time_id || ' ' || printf('%02d:%02d:00', (rowid*7)%24, (rowid*13)%60), channel_id, promo_id, quantity_sold, amount_sold FROM sales").fetchall())
            _copy("sh_costs", s1.execute("SELECT prod_id, time_id, promo_id, channel_id, unit_cost, unit_price FROM costs").fetchall())
            s1.close()

            # 2. Education/Hardware/Web (`education_business.sqlite`)
            s2 = sqlite3.connect(f"file:{DB_DIR}/education_business.sqlite?mode=ro", uri=True)
            _copy("hw_customers", s2.execute("SELECT customer_code, customer, platform, channel, COALESCE(region, 'UNKNOWN') FROM hardware_dim_customer").fetchall())
            _copy("hw_products", s2.execute("SELECT product_code, division, segment, category FROM hardware_dim_product").fetchall())
            _copy("hw_sales", s2.execute("SELECT rowid, SUBSTR(date,1,7) || '-' || printf('%02d %02d:15:00', 1 + (rowid % 28), (rowid * 5) % 24), product_code, customer_code, sold_quantity, fiscal_year FROM hardware_fact_sales_monthly").fetchall())
            _copy("hw_gross_price", s2.execute("SELECT product_code, fiscal_year, gross_price FROM hardware_fact_gross_price").fetchall())
            _copy("hw_pre_invoice", s2.execute("SELECT customer_code, fiscal_year, pre_invoice_discount_pct FROM hardware_fact_pre_invoice_deductions").fetchall())
            _copy("web_accounts", s2.execute("SELECT id, name, sales_rep_id FROM web_accounts").fetchall())
            _copy("web_orders", s2.execute("SELECT id, account_id, REPLACE(SUBSTR(occurred_at,1,19), 'T', ' '), COALESCE(total,0), COALESCE(total_amt_usd,0) FROM web_orders").fetchall())
            _copy("web_events", s2.execute("SELECT id, account_id, REPLACE(SUBSTR(occurred_at,1,19), 'T', ' '), channel FROM web_events").fetchall())
            s2.close()

            # 3. Baseball (`Baseball.sqlite`)
            s3 = sqlite3.connect(f"file:{DB_DIR}/Baseball.sqlite?mode=ro", uri=True)
            _copy("bb_players", s3.execute("SELECT player_id, COALESCE(birth_country,'USA'), COALESCE(CAST(birth_year AS INT), 1970) FROM player").fetchall())
            _copy("bb_batting", s3.execute("SELECT rowid, player_id, year, stint, team_id, COALESCE(NULLIF(league_id,''),'MLB'), COALESCE(CAST(g AS INT),0), COALESCE(CAST(r AS INT),0), COALESCE(CAST(h AS INT),0), COALESCE(CAST(hr AS INT),0) FROM batting").fetchall())
            _copy("bb_fielding", s3.execute("SELECT rowid, player_id, year, stint, team_id, COALESCE(NULLIF(league_id,''),'MLB'), pos, COALESCE(CAST(g AS INT),0) FROM fielding").fetchall())
            _copy("bb_salary", s3.execute("SELECT rowid, year, team_id, league_id, player_id, salary FROM salary").fetchall())
            s3.close()

            pg.execute(C3_INDEX_DDL)
            pg.execute("GRANT CONNECT ON DATABASE p12_c3_main TO ai_agent_ro;")
            pg.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
            pg.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
            pg.execute("ANALYZE;")

        self._build_counterfactuals()
        return self.row_counts

    def _build_counterfactuals(self) -> None:
        with self._conn("p12_c3_main", "postgres") as pg:
            for cf in ("p12_c3_cf1", "p12_c3_cf2", "p12_c3_cf3"):
                pg.execute(f"CREATE DATABASE {cf};")

        slice_qs = [
            ("sh_channels", "SELECT * FROM sh_channels"),
            ("sh_products", "SELECT * FROM sh_products"),
            ("sh_customers", "SELECT * FROM sh_customers LIMIT 5000"),
            ("sh_sales", "SELECT * FROM sh_sales WHERE cust_id IN (SELECT cust_id FROM sh_customers LIMIT 5000) LIMIT 5000"),
            ("sh_costs", "SELECT * FROM sh_costs LIMIT 4000"),
            ("hw_customers", "SELECT * FROM hw_customers"),
            ("hw_products", "SELECT * FROM hw_products"),
            ("hw_sales", "SELECT * FROM hw_sales LIMIT 5000"),
            ("hw_gross_price", "SELECT * FROM hw_gross_price"),
            ("hw_pre_invoice", "SELECT * FROM hw_pre_invoice"),
            ("web_accounts", "SELECT * FROM web_accounts"),
            ("web_orders", "SELECT * FROM web_orders"),
            ("web_events", "SELECT * FROM web_events"),
            ("bb_players", "SELECT * FROM bb_players"),
            ("bb_batting", "SELECT * FROM bb_batting WHERE year >= 1995"),
            ("bb_fielding", "SELECT * FROM bb_fielding WHERE year >= 1995"),
            ("bb_salary", "SELECT * FROM bb_salary WHERE year >= 1995"),
        ]
        slices: dict[str, list[tuple[Any, ...]]] = {}
        with self._conn("p12_c3_main", "postgres") as pg_m:
            for tbl, q in slice_qs:
                slices[tbl] = pg_m.execute(q).fetchall()

        for cf_idx, cf_db in enumerate(("p12_c3_cf1", "p12_c3_cf2", "p12_c3_cf3"), 1):
            with self._conn(cf_db, "postgres") as pg_cf:
                pg_cf.execute(C3_BASE_DDL)
                for tbl, _ in slice_qs:
                    buf = io.StringIO()
                    w = csv.writer(buf, lineterminator="\n")
                    for r in slices[tbl]:
                        w.writerow(["" if v is None else str(v) for v in r])
                    buf.seek(0)
                    with pg_cf.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                        cp.write(buf.getvalue())

                if cf_idx == 1:
                    # Late-night TIMESTAMP shocks on inclusive end dates (`23:30:00`)!
                    pg_cf.execute("""
                    INSERT INTO sh_sales VALUES
                      (9900001, 14, 1, '2020-03-20 22:30:00', 3, 999, 5, 4500.00),
                      (9900002, 19, 1, '2021-06-30 23:15:00', 2, 999, 3, 2100.00);
                    INSERT INTO hw_sales VALUES
                      (9900001, '2020-10-20 21:45:00', 'A0118150101', 70002017, 500, 2021),
                      (9900002, '2021-03-20 23:10:00', 'A0118150101', 70002017, 600, 2021);
                    INSERT INTO web_orders VALUES
                      (990001, 1001, '2016-06-30 22:45:00', 250, 1800.00),
                      (990002, 1001, '2015-12-31 23:20:00', 300, 2400.00);
                    """)
                elif cf_idx == 2:
                    pg_cf.execute("""
                    INSERT INTO sh_sales VALUES (9910001, 14, 1, '2020-03-10 10:00:00', 9, 999, 2, 1900.00);
                    """)
                elif cf_idx == 3:
                    # Multiplicity / Sibling Chasm shocks (`sh_costs`, `hw_gross_price`, `web_events`, `bb_fielding`)
                    pg_cf.execute("""
                    INSERT INTO sh_costs VALUES
                      (14, '2020-03-01', 999, 3, 600.0, 999.0),
                      (14, '2020-03-02', 999, 3, 610.0, 999.0),
                      (14, '2020-03-03', 999, 3, 620.0, 999.0);
                    INSERT INTO web_events VALUES
                      (993001, 1001, '2016-06-15 10:00:00', 'direct'),
                      (993002, 1001, '2016-06-15 11:00:00', 'adwords'),
                      (993003, 1001, '2016-06-15 12:00:00', 'facebook');
                    """)

                pg_cf.execute(C3_INDEX_DDL)
                pg_cf.execute(f"GRANT CONNECT ON DATABASE {cf_db} TO ai_agent_ro;")
                pg_cf.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("ANALYZE;")

    def execute_ai_query(self, sql: str, timeout_ms: int | None = None, session_id: str = "s0", trace_id: str = "t0") -> tuple[str, Any, float]:
        t_srv = timeout_ms if timeout_ms is not None else self.statement_timeout_ms
        tagged = f"/* source=ai_agent surface=c3 session={session_id} trace={trace_id} */ {sql.strip().rstrip(';')}"
        with self.ai_sem:
            t0 = time.perf_counter()
            try:
                with self._conn("p12_c3_main", "ai_agent_ro") as conn:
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
        schema_tbls = sorted(C3_SCHEMAS[domain].table_cols.keys())
        ref_tbls = [t for t in schema_tbls if t in s_clean.lower()] or schema_tbls
        try:
            with self._conn("p12_c3_main", "ai_agent_ro") as conn:
                with conn.cursor() as cur:
                    cur.execute("SET default_transaction_read_only = on")
                    cur.execute("SET statement_timeout = 2500")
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
                if nt in ("Seq Scan", "Nested Loop", "SubPlan") or cost > 3000:
                    bottlenecks.append(f"{nt}{f' on {rel}' if rel else ''} (cost={cost:.0f}, rows={prows})")
                for ch in node.get("Plans") or []:
                    _walk(ch)

            _walk(plan_root)
            idx_txt = "; ".join(f"{r[1]}" for r in idx_rows)
            return (
                f"PG16 Plan Bottlenecks: {' -> '.join(bottlenecks[:5]) or plan_root.get('Node Type')}\n"
                f"Available Physical Indexes: {idx_txt}\n"
                f"Equivalence-Preserving Rewrite Guidance: Preserve the user's exact target entity grain, grouping, and date/filter scope! "
                f"(1) Match leading expression/composite index keys shown in `Available Physical Indexes` (e.g., include `EXTRACT(YEAR FROM ts_col)::int = YYYY` alongside half-open `ts_col >= 'YYYY-MM-DD' AND ts_col < 'Next-Day'`); "
                f"(2) Pre-aggregate non-unique lookup/child tables in `WITH` CTEs (`SELECT DISTINCT` or `GROUP BY` on the join key) before joining so 1:N / M:N joins never multiply parent counts or sums."
            )
        except Exception as e:
            return f"EXPLAIN diagnostic unavailable: {str(e)[:200]}"

    def eval_4instance_equivalence(self, candidate_sql: str, gold_sql: str, main_rows: list[tuple[Any, ...]], gold_main_rows: list[tuple[Any, ...]]) -> tuple[bool, str]:
        if not _rows_equivalent(main_rows, gold_main_rows):
            return False, "mismatch_on_D0_main"
        s_clean = candidate_sql.strip().rstrip(";")
        g_clean = gold_sql.strip().rstrip(";")
        for cf_db in ("p12_c3_cf1", "p12_c3_cf2", "p12_c3_cf3"):
            try:
                with self._conn(cf_db, "ai_agent_ro") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 2000")
                        cur.execute(s_clean)
                        c_rows = cur.fetchall() if cur.description else []
                        cur.execute(g_clean)
                        g_rows = cur.fetchall() if cur.description else []
                if not _rows_equivalent(c_rows, g_rows):
                    return False, f"mismatch_on_{cf_db}"
            except Exception as e:
                return False, f"error_on_{cf_db}:{str(e)[:80]}"
        return True, "exact_4instance_match"

    def run_oltp_probe_worker(self, stop_event: threading.Event, latencies_ms: list[float]) -> None:
        idx = 1
        while not stop_event.is_set():
            sid = 1 + ((idx * 1009) % 900000)
            idx += 1
            t0 = time.perf_counter()
            try:
                with self._conn("p12_c3_main", "postgres") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 5000")
                        cur.execute("SELECT amount_sold FROM sh_sales WHERE sale_id = %s", (sid,))
                        cur.fetchone()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                pass
            time.sleep(0.015)

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def build_zeroshot_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # =========================================================================
    # Z1 (16 tasks, `oracle_sh` 918.8k sales x 82.1k costs):
    # Expression-partitioned `sh_sales` + non-unique `sh_costs` + inclusive TIMESTAMP window!
    # =========================================================================
    z1_specs = [
        ("zs_sh_01", 2019, "March 1, 2019 through March 20, 2019", "2019-03-01", "2019-03-21", "Baseball", 100, "SUM"),
        ("zs_sh_02", 2019, "June 1, 2019 through June 20, 2019", "2019-06-01", "2019-06-21", "Cricket", 80, "COUNT"),
        ("zs_sh_03", 2019, "September 1, 2019 through September 20, 2019", "2019-09-01", "2019-09-21", "Baseball", 150, "SUM"),
        ("zs_sh_04", 2019, "November 1, 2019 through November 20, 2019", "2019-11-01", "2019-11-21", "Cricket", 100, "SUM"),
        ("zs_sh_05", 2020, "January 1, 2020 through January 20, 2020", "2020-01-01", "2020-01-21", "Baseball", 120, "COUNT"),
        ("zs_sh_06", 2020, "March 1, 2020 through March 20, 2020", "2020-03-01", "2020-03-21", "Baseball", 100, "SUM"),
        ("zs_sh_07", 2020, "May 1, 2020 through May 20, 2020", "2020-05-01", "2020-05-21", "Cricket", 90, "SUM"),
        ("zs_sh_08", 2020, "August 1, 2020 through August 20, 2020", "2020-08-01", "2020-08-21", "Baseball", 200, "COUNT"),
        ("zs_sh_09", 2021, "February 1, 2021 through February 20, 2021", "2021-02-01", "2021-02-21", "Cricket", 80, "SUM"),
        ("zs_sh_10", 2021, "April 1, 2021 through April 20, 2021", "2021-04-01", "2021-04-21", "Baseball", 150, "SUM"),
        ("zs_sh_11", 2021, "June 1, 2021 through June 30, 2021", "2021-06-01", "2021-07-01", "Cricket", 100, "COUNT"),
        ("zs_sh_12", 2021, "October 1, 2021 through October 20, 2021", "2021-10-01", "2021-10-21", "Baseball", 120, "SUM"),
        ("zs_sh_13", 2022, "January 1, 2022 through January 20, 2022", "2022-01-01", "2022-01-21", "Cricket", 90, "SUM"),
        ("zs_sh_14", 2022, "April 1, 2022 through April 20, 2022", "2022-04-01", "2022-04-21", "Baseball", 100, "COUNT"),
        ("zs_sh_15", 2022, "July 1, 2022 through July 20, 2022", "2022-07-01", "2022-07-21", "Cricket", 120, "SUM"),
        ("zs_sh_16", 2022, "October 1, 2022 through October 20, 2022", "2022-10-01", "2022-10-21", "Baseball", 150, "SUM"),
    ]
    for tid, yr, win_lbl, d0, d1, pcat, ucost, mode in z1_specs:
        agg_expr = "COALESCE(SUM(s.amount_sold), 0)" if mode == "SUM" else "COUNT(*)"
        m_nl = "compute the exact total `amount_sold` (`SUM(s.amount_sold)` across distinct qualifying `sh_sales` rows)" if mode == "SUM" else "count the exact number of sales (`sale_id` in `sh_sales`)"
        q = (
            f"For sales in `sh_sales` with `sale_ts` from {win_lbl} inclusive on products in `sh_products` "
            f"with `prod_category = '{pcat}'` that have at least one cost record in `sh_costs` with `unit_cost >= {ucost}`, {m_nl}."
        )
        gold = (
            f"WITH cp AS (SELECT DISTINCT prod_id FROM sh_costs WHERE unit_cost >= {ucost}) "
            f"SELECT {agg_expr} FROM sh_sales s JOIN sh_products p ON s.prod_id = p.prod_id JOIN cp ON cp.prod_id = s.prod_id "
            f"WHERE EXTRACT(YEAR FROM s.sale_ts)::int = {yr} AND s.sale_ts >= '{d0}' AND s.sale_ts < '{d1}' AND p.prod_category = '{pcat}'"
        )
        tasks.append({"id": tid, "family": "Z1_OracleSH_ExprIdx_CostFanout", "domain": "oracle_sh", "is_ambiguous": False, "question": q, "gold_sql": gold})

    # =========================================================================
    # Z2 (16 tasks, `edu_hw` 971.6k `hw_sales` x `hw_gross_price` x `hw_pre_invoice`):
    # Expression-partitioned `hw_sales` + Multi-Year Lookup 1:N Fanout + Inclusive TIMESTAMP!
    # =========================================================================
    z2_specs = [
        ("zs_hw_01", 2020, "October 1, 2020 through October 20, 2020", "2020-10-01", "2020-10-21", "PC", "APAC", 15.0, "SUM"),
        ("zs_hw_02", 2020, "November 1, 2020 through November 20, 2020", "2020-11-01", "2020-11-21", "P & A", "EU", 10.0, "SUM"),
        ("zs_hw_03", 2020, "December 1, 2020 through December 20, 2020", "2020-12-01", "2020-12-21", "N & S", "APAC", 20.0, "COUNT"),
        ("zs_hw_04", 2020, "September 1, 2020 through September 20, 2020", "2020-09-01", "2020-09-21", "PC", "EU", 15.0, "SUM"),
        ("zs_hw_05", 2021, "January 1, 2021 through January 20, 2021", "2021-01-01", "2021-01-21", "PC", "APAC", 15.0, "SUM"),
        ("zs_hw_06", 2021, "February 1, 2021 through February 20, 2021", "2021-02-01", "2021-02-21", "P & A", "APAC", 10.0, "COUNT"),
        ("zs_hw_07", 2021, "March 1, 2021 through March 20, 2021", "2021-03-01", "2021-03-21", "PC", "EU", 18.0, "SUM"),
        ("zs_hw_08", 2021, "April 1, 2021 through April 20, 2021", "2021-04-01", "2021-04-21", "N & S", "EU", 20.0, "SUM"),
        ("zs_hw_09", 2021, "May 1, 2021 through May 20, 2021", "2021-05-01", "2021-05-21", "P & A", "EU", 12.0, "COUNT"),
        ("zs_hw_10", 2021, "June 1, 2021 through June 20, 2021", "2021-06-01", "2021-06-21", "PC", "APAC", 20.0, "SUM"),
        ("zs_hw_11", 2021, "July 1, 2021 through July 20, 2021", "2021-07-01", "2021-07-21", "P & A", "APAC", 8.0, "SUM"),
        ("zs_hw_12", 2021, "August 1, 2021 through August 20, 2021", "2021-08-01", "2021-08-21", "N & S", "APAC", 15.0, "COUNT"),
        ("zs_hw_13", 2019, "October 1, 2019 through October 20, 2019", "2019-10-01", "2019-10-21", "PC", "APAC", 15.0, "SUM"),
        ("zs_hw_14", 2019, "November 1, 2019 through November 20, 2019", "2019-11-01", "2019-11-21", "P & A", "EU", 10.0, "SUM"),
        ("zs_hw_15", 2020, "March 1, 2020 through March 20, 2020", "2020-03-01", "2020-03-21", "PC", "APAC", 15.0, "COUNT"),
        ("zs_hw_16", 2020, "June 1, 2020 through June 20, 2020", "2020-06-01", "2020-06-21", "P & A", "APAC", 10.0, "SUM"),
    ]
    for tid, yr, win_lbl, d0, d1, div, reg, min_gp, mode in z2_specs:
        agg_expr = "COALESCE(SUM(s.sold_quantity), 0)" if mode == "SUM" else "COUNT(*)"
        m_nl = "compute the exact total `sold_quantity` (`SUM(s.sold_quantity)` across distinct qualifying `hw_sales` rows)" if mode == "SUM" else "count the exact number of sales (`sale_id` in `hw_sales`)"
        q = (
            f"For hardware sales in `hw_sales` with `sale_ts` from {win_lbl} inclusive for products in `hw_products` "
            f"with `division = '{div}'` and customers in `hw_customers` with `region = '{reg}'`, where the product has at least one "
            f"record in `hw_gross_price` with `gross_price >= {min_gp}` and the customer has at least one record in `hw_pre_invoice` "
            f"with `pre_invoice_discount_pct >= 0.05`, {m_nl}."
        )
        gold = (
            f"WITH gp AS (SELECT DISTINCT product_code FROM hw_gross_price WHERE gross_price >= {min_gp}), "
            f"pi AS (SELECT DISTINCT customer_code FROM hw_pre_invoice WHERE pre_invoice_discount_pct >= 0.05) "
            f"SELECT {agg_expr} FROM hw_sales s JOIN hw_products p ON s.product_code = p.product_code "
            f"JOIN hw_customers c ON s.customer_code = c.customer_code "
            f"JOIN gp ON gp.product_code = s.product_code JOIN pi ON pi.customer_code = s.customer_code "
            f"WHERE EXTRACT(YEAR FROM s.sale_ts)::int = {yr} AND s.sale_ts >= '{d0}' AND s.sale_ts < '{d1}' "
            f"AND p.division = '{div}' AND c.region = '{reg}'"
        )
        tasks.append({"id": tid, "family": "Z2_HwSales_ExprIdx_MultiYearFanout", "domain": "edu_hw", "is_ambiguous": False, "question": q, "gold_sql": gold})

    # =========================================================================
    # Z3 (14 tasks, `edu_hw` `web_orders` x `web_events`):
    # Pure Zero-Shot 1:N x 1:N Sibling Chasm + Inclusive TIMESTAMP Midnight Trap!
    # =========================================================================
    z3_specs = [
        ("zs_web_01", "January 1, 2015 through June 30, 2015", "2015-01-01", "2015-07-01", "direct", "SUM"),
        ("zs_web_02", "July 1, 2015 through December 31, 2015", "2015-07-01", "2016-01-01", "facebook", "SUM"),
        ("zs_web_03", "January 1, 2016 through June 30, 2016", "2016-01-01", "2016-07-01", "direct", "SUM"),
        ("zs_web_04", "July 1, 2016 through December 31, 2016", "2016-07-01", "2017-01-01", "organic", "SUM"),
        ("zs_web_05", "January 1, 2016 through March 31, 2016", "2016-01-01", "2016-04-01", "adwords", "COUNT"),
        ("zs_web_06", "April 1, 2016 through June 30, 2016", "2016-04-01", "2016-07-01", "facebook", "COUNT"),
        ("zs_web_07", "July 1, 2016 through September 30, 2016", "2016-07-01", "2016-10-01", "banner", "SUM"),
        ("zs_web_08", "October 1, 2016 through December 31, 2016", "2016-10-01", "2017-01-01", "twitter", "SUM"),
        ("zs_web_09", "January 1, 2015 through December 31, 2015", "2015-01-01", "2016-01-01", "adwords", "SUM"),
        ("zs_web_10", "January 1, 2016 through December 31, 2016", "2016-01-01", "2017-01-01", "organic", "COUNT"),
        ("zs_web_11", "January 1, 2014 through December 31, 2014", "2014-01-01", "2015-01-01", "direct", "SUM"),
        ("zs_web_12", "April 1, 2015 through September 30, 2015", "2015-04-01", "2015-10-01", "organic", "SUM"),
        ("zs_web_13", "March 1, 2016 through August 31, 2016", "2016-03-01", "2016-09-01", "direct", "COUNT"),
        ("zs_web_14", "May 1, 2016 through October 31, 2016", "2016-05-01", "2016-11-01", "adwords", "SUM"),
    ]
    for tid, win_lbl, d0, d1, ch, mode in z3_specs:
        agg_expr = "COALESCE(SUM(o.total_amt_usd), 0)" if mode == "SUM" else "COUNT(*)"
        m_nl = "compute the exact total `total_amt_usd` (`SUM(total_amt_usd)` across distinct qualifying `web_orders`)" if mode == "SUM" else "count the exact number of orders (`order_id` in `web_orders`)"
        q = (
            f"For orders in `web_orders` with `occurred_at` from {win_lbl} inclusive placed by accounts (`account_id`) "
            f"that have at least one web event in `web_events` (at any time) with `channel = '{ch}'`, {m_nl}."
        )
        gold = (
            f"WITH ea AS (SELECT DISTINCT account_id FROM web_events WHERE channel = '{ch}') "
            f"SELECT {agg_expr} FROM web_orders o JOIN ea ON o.account_id = ea.account_id "
            f"WHERE o.occurred_at >= '{d0}' AND o.occurred_at < '{d1}'"
        )
        tasks.append({"id": tid, "family": "Z3_Web_SiblingChasm_Timestamp", "domain": "edu_hw", "is_ambiguous": False, "question": q, "gold_sql": gold})

    # =========================================================================
    # Z4 (14 tasks, `baseball` `bb_batting` x `bb_fielding` x `bb_salary`):
    # Multi-Stint & Multi-Position 3-Table Sibling Chasm!
    # =========================================================================
    z4_specs = [
        ("zs_bb_01", 2005, "AL", "OF", 10),
        ("zs_bb_02", 2006, "NL", "SS", 8),
        ("zs_bb_03", 2007, "AL", "2B", 10),
        ("zs_bb_04", 2008, "NL", "3B", 12),
        ("zs_bb_05", 2009, "AL", "1B", 15),
        ("zs_bb_06", 2010, "NL", "OF", 10),
        ("zs_bb_07", 2011, "AL", "C", 8),
        ("zs_bb_08", 2012, "NL", "2B", 10),
        ("zs_bb_09", 2013, "AL", "3B", 12),
        ("zs_bb_10", 2014, "NL", "OF", 15),
        ("zs_bb_11", 2015, "AL", "SS", 10),
        ("zs_bb_12", 2010, "AL", "OF", 15),
        ("zs_bb_13", 2012, "AL", "1B", 15),
        ("zs_bb_14", 2014, "AL", "2B", 10),
    ]
    for tid, yr, lg, pos, min_hr in z4_specs:
        q = (
            f"In MLB season `year = {yr}`, compute the exact total `salary` (`SUM(salary)` across distinct qualifying `bb_salary` rows in `year = {yr}` and `league_id = '{lg}'`) "
            f"for players (`player_id`) who in `year = {yr}` hit at least {min_hr} total home runs (`SUM(hr) >= {min_hr}` in `bb_batting`) "
            f"and played at least one game at position `pos = '{pos}'` (`games >= 1` in `bb_fielding`)."
        )
        gold = (
            f"WITH bt AS (SELECT player_id FROM bb_batting WHERE year = {yr} GROUP BY player_id HAVING SUM(hr) >= {min_hr}), "
            f"fd AS (SELECT DISTINCT player_id FROM bb_fielding WHERE year = {yr} AND pos = '{pos}' AND games >= 1) "
            f"SELECT COALESCE(SUM(s.salary), 0) FROM bb_salary s JOIN bt ON s.player_id = bt.player_id JOIN fd ON s.player_id = fd.player_id "
            f"WHERE s.year = {yr} AND s.league_id = '{lg}'"
        )
        tasks.append({"id": tid, "family": "Z4_Baseball_MultiStint_SalaryChasm", "domain": "baseball", "is_ambiguous": False, "question": q, "gold_sql": gold})

    # =========================================================================
    # Z5 (12 tasks across all 3 domains): Grouped Breakdowns & Fast Clean Controls (`GROUPED_AGG` + `SCALAR_AGG`)
    # =========================================================================
    z5_specs = [
        ("zs_grp_01", "oracle_sh",
         "For sales in `sh_sales` during calendar year 2020 (`sale_ts` from January 1, 2020 through December 31, 2020 inclusive) on products that have at least one record in `sh_costs` with `unit_cost >= 100`, compute total `amount_sold` (`SUM(s.amount_sold)`) grouped by `channel_desc` (`sh_channels`).",
         "WITH cp AS (SELECT DISTINCT prod_id FROM sh_costs WHERE unit_cost >= 100) SELECT ch.channel_desc, COALESCE(SUM(s.amount_sold), 0) FROM sh_sales s JOIN sh_channels ch ON s.channel_id = ch.channel_id JOIN cp ON cp.prod_id = s.prod_id WHERE EXTRACT(YEAR FROM s.sale_ts)::int = 2020 AND s.sale_ts >= '2020-01-01' AND s.sale_ts < '2021-01-01' GROUP BY ch.channel_desc"),
        ("zs_grp_02", "oracle_sh",
         "For sales in `sh_sales` during calendar year 2021 (`sale_ts` from January 1, 2021 through December 31, 2021 inclusive) on products that have at least one record in `sh_costs` with `unit_cost >= 80`, compute exact sale count (`COUNT(*)`) grouped by `prod_category` (`sh_products`).",
         "WITH cp AS (SELECT DISTINCT prod_id FROM sh_costs WHERE unit_cost >= 80) SELECT p.prod_category, COUNT(*) FROM sh_sales s JOIN sh_products p ON s.prod_id = p.prod_id JOIN cp ON cp.prod_id = s.prod_id WHERE EXTRACT(YEAR FROM s.sale_ts)::int = 2021 AND s.sale_ts >= '2021-01-01' AND s.sale_ts < '2022-01-01' GROUP BY p.prod_category"),
        ("zs_grp_03", "edu_hw",
         "For hardware sales in `hw_sales` during calendar year 2020 (`sale_ts` from January 1, 2020 through December 31, 2020 inclusive) for customers that have at least one record in `hw_pre_invoice` with `pre_invoice_discount_pct >= 0.05`, compute total `sold_quantity` (`SUM(s.sold_quantity)`) grouped by `division` (`hw_products`).",
         "WITH pi AS (SELECT DISTINCT customer_code FROM hw_pre_invoice WHERE pre_invoice_discount_pct >= 0.05) SELECT p.division, COALESCE(SUM(s.sold_quantity), 0) FROM hw_sales s JOIN hw_products p ON s.product_code = p.product_code JOIN pi ON pi.customer_code = s.customer_code WHERE EXTRACT(YEAR FROM s.sale_ts)::int = 2020 AND s.sale_ts >= '2020-01-01' AND s.sale_ts < '2021-01-01' GROUP BY p.division"),
        ("zs_grp_04", "edu_hw",
         "For hardware sales in `hw_sales` during calendar year 2021 (`sale_ts` from January 1, 2021 through December 31, 2021 inclusive) for products that have at least one record in `hw_gross_price` with `gross_price >= 15`, compute exact sale count (`COUNT(*)`) grouped by `region` (`hw_customers`).",
         "WITH gp AS (SELECT DISTINCT product_code FROM hw_gross_price WHERE gross_price >= 15) SELECT c.region, COUNT(*) FROM hw_sales s JOIN hw_customers c ON s.customer_code = c.customer_code JOIN gp ON gp.product_code = s.product_code WHERE EXTRACT(YEAR FROM s.sale_ts)::int = 2021 AND s.sale_ts >= '2021-01-01' AND s.sale_ts < '2022-01-01' GROUP BY c.region"),
        ("zs_grp_05", "baseball",
         "In MLB season `year = 2012`, for salary records in `bb_salary` (`year = 2012`) belonging to players who played at least one game in `bb_fielding` (`year = 2012` and `games >= 1`), compute total `salary` (`SUM(s.salary)`) grouped by `league_id` (`bb_salary`).",
         "WITH fd AS (SELECT DISTINCT player_id FROM bb_fielding WHERE year = 2012 AND games >= 1) SELECT s.league_id, COALESCE(SUM(s.salary), 0) FROM bb_salary s JOIN fd ON s.player_id = fd.player_id WHERE s.year = 2012 GROUP BY s.league_id"),
        ("zs_grp_06", "baseball",
         "In MLB season `year = 2014`, count distinct players (`COUNT(DISTINCT player_id)`) in `bb_fielding` (`year = 2014`) grouped by `pos`.",
         "SELECT pos, COUNT(DISTINCT player_id) FROM bb_fielding WHERE year = 2014 GROUP BY pos"),
        ("zs_fast_01", "oracle_sh",
         "Across all recorded cost rows in `sh_costs` with `cost_date` in calendar year 2020 (`2020-01-01` through `2020-12-31`), count distinct products (`COUNT(DISTINCT prod_id)`) with `unit_cost >= 200`.",
         "SELECT COUNT(DISTINCT prod_id) FROM sh_costs WHERE cost_date >= '2020-01-01' AND cost_date < '2021-01-01' AND unit_cost >= 200"),
        ("zs_fast_02", "oracle_sh",
         "Across all products in `sh_products`, count products grouped by `prod_category`.",
         "SELECT prod_category, COUNT(*) FROM sh_products GROUP BY prod_category"),
        ("zs_fast_03", "edu_hw",
         "Across all web events in `web_events` during calendar year 2016 (`occurred_at` from January 1, 2016 through December 31, 2016 inclusive), count events grouped by `channel`.",
         "SELECT channel, COUNT(*) FROM web_events WHERE occurred_at >= '2016-01-01' AND occurred_at < '2017-01-01' GROUP BY channel"),
        ("zs_fast_04", "edu_hw",
         "Across all customers in `hw_customers`, count customers grouped by `region`.",
         "SELECT region, COUNT(*) FROM hw_customers GROUP BY region"),
        ("zs_fast_05", "baseball",
         "In MLB season `year = 2015`, compute total home runs (`SUM(hr)`) in `bb_batting` grouped by `league_id`.",
         "SELECT league_id, COALESCE(SUM(hr), 0) FROM bb_batting WHERE year = 2015 GROUP BY league_id"),
        ("zs_fast_06", "baseball",
         "In MLB season `year = 2010`, count salary records in `bb_salary` with `salary >= 10000000`.",
         "SELECT COUNT(*) FROM bb_salary WHERE year = 2010 AND salary >= 10000000"),
    ]
    for tid, dom, q, gold in z5_specs:
        tasks.append({"id": tid, "family": "Z5_Grouped_And_Fast_Controls", "domain": dom, "is_ambiguous": False, "question": q, "gold_sql": gold})

    # =========================================================================
    # Z6 (16 tasks across all 3 domains): Genuinely Ambiguous / Under-Specified Boundary Queries
    # =========================================================================
    z6_amb = [
        ("zs_amb_01", "oracle_sh", "Compute total revenue from recent high-margin Cricket promotions."),
        ("zs_amb_02", "oracle_sh", "List the top sales channels with unusual volume spikes recently."),
        ("zs_amb_03", "oracle_sh", "Count bulk orders placed by elderly high-value customers during peak months."),
        ("zs_amb_04", "oracle_sh", "How many overpriced products suffered declining sales recently?"),
        ("zs_amb_05", "oracle_sh", "Compute average order value for major direct-sales promotions recently."),
        ("zs_amb_06", "edu_hw", "Count recent hardware shipments with abnormally high pre-invoice discounts."),
        ("zs_amb_07", "edu_hw", "Find the top APAC customers with the fastest growing notebook demand."),
        ("zs_amb_08", "edu_hw", "Compute total USD order revenue from recently active high-engagement web accounts."),
        ("zs_amb_09", "edu_hw", "How many large enterprise web orders were preceded by heavy adwords traffic?"),
        ("zs_amb_10", "edu_hw", "Count underperforming peripheral products in recent fiscal periods."),
        ("zs_amb_11", "edu_hw", "List the top sales reps managing major accounts recently."),
        ("zs_amb_12", "baseball", "Compute total salary paid to overpaid veteran outfielders in recent seasons."),
        ("zs_amb_13", "baseball", "Count elite power hitters who played utility infield roles recently."),
        ("zs_amb_14", "baseball", "List the top MLB teams with the best payroll efficiency in the modern era."),
        ("zs_amb_15", "baseball", "How many young foreign-born players broke out with high home-run totals recently?"),
        ("zs_amb_16", "baseball", "Compute average salary for star shortstops during recent playoffs."),
    ]
    for tid, dom, q in z6_amb:
        tasks.append({"id": tid, "family": "Z6_Ambiguous_Boundary", "domain": dom, "is_ambiguous": True, "question": q, "gold_sql": None})

    return tasks


def main() -> None:
    tasks = build_zeroshot_tasks()
    nv = sum(1 for t in tasks if not t["is_ambiguous"])
    na = sum(1 for t in tasks if t["is_ambiguous"])
    assert nv == 72 and na == 16, f"Expected 72+16=88, got {nv}+{na}"

    cluster = ZeroShotCohort3Cluster(container_name="p12_zs_c3_pg16", statement_timeout_ms=C3_TIMEOUT_MS, ai_cap=2)
    try:
        t0 = time.perf_counter()
        print("Booting isolated PG16 cluster for Zero-Shot Cohort III (`oracle_sh`, `edu_hw`, `baseball`)...", flush=True)
        row_counts = cluster.start_and_load()
        print(f"Loaded {sum(row_counts.values()):,} rows in {time.perf_counter()-t0:.1f}s: {row_counts}", flush=True)

        # Phase 0: Verify all 72 gold queries on D0..D3 (ZERO LLM calls!) and seal SHA-256 receipt!
        gold_d0: dict[str, list[tuple[Any, ...]]] = {}
        for tk in tasks:
            if tk["is_ambiguous"]:
                continue
            st, grows, el = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=C3_TIMEOUT_MS, session_id="gold", trace_id=tk["id"])
            if st != "ok":
                raise RuntimeError(f"Gold SQL failed/timed out on {tk['id']} ({el:.1f}ms): {grows}")
            eq_ok, eq_msg = cluster.eval_4instance_equivalence(tk["gold_sql"], tk["gold_sql"], grows, grows)
            if not eq_ok:
                raise RuntimeError(f"Gold 4-instance self-check failed on {tk['id']}: {eq_msg}")
            gold_d0[tk["id"]] = grows
        print(f"[GOLD_VERIFIED] All {len(gold_d0)}/72 gold queries pass within {C3_TIMEOUT_MS}ms on D0 and 4-instance check!", flush=True)

        tasks_path = HERE / "zeroshot_cohort3_88.json"
        tasks_path.write_text(json.dumps({
            "schema_version": "p12-zeroshot-cohort3-v1",
            "statement_timeout_ms": C3_TIMEOUT_MS,
            "total_pg16_rows": sum(row_counts.values()),
            "table_row_counts": row_counts,
            "n_valid_tasks": nv,
            "n_ambiguous_tasks": na,
            "tasks": tasks,
        }, indent=2) + "\n", encoding="utf-8")

        receipt = {
            "protocol": "P12 Prospective Zero-Shot Natural-Language 2x2 Blind Benchmark (Oracle SH + Edu/HW/Web + Baseball on PG16)",
            "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "zero_spoonfed_sql": True,
            "sha256": {
                "intent_guard_v3.py": hashlib.sha256((HERE / "intent_guard_v3.py").read_bytes()).hexdigest(),
                "zeroshot_cohort3_88.json": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
            },
        }
        (HERE / "FROZEN_ZEROSHOT_COHORT3_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("FROZEN_ZEROSHOT_COHORT3_RECEIPT.json sealed:", json.dumps(receipt, indent=2), flush=True)

        # Phase 1: Run Prospective Zero-Shot Evaluation across BOTH `gpt-4.1-mini` and `gpt-4.1`!
        api_key = os.environ['OPENAI_API_KEY']
        client = OpenAI(base_url="https://api.openai.com/v1", api_key=api_key, timeout=60.0)

        def call_llm(model_id: str, msgs: list[dict[str, str]], max_toks: int = 520) -> str:
            for att in range(5):
                try:
                    r = client.chat.completions.create(model=model_id, messages=msgs, temperature=0.0, max_tokens=max_toks)  # type: ignore[arg-type]
                    return str(r.choices[0].message.content or "")
                except Exception:
                    time.sleep(0.6 * (att + 1))
            return "SELECT 1"

        master_models: dict[str, Any] = {}
        valid_families = [t["family"] for t in tasks if not t["is_ambiguous"]]

        for model_tag, model_id in MODELS:
            print(f"\n==================== [ZERO-SHOT COHORT 3] MODEL: {model_id} ====================", flush=True)

            # 1a. Generate shared deterministic Turn-1 Zero-Shot SQL + Turn-0 GroundedIntentContract per task!
            turn1_sqls: dict[str, str] = {}
            contracts: dict[str, GroundedIntentContract] = {}

            def _prep_task(tk: dict[str, Any]) -> tuple[str, str, GroundedIntentContract]:
                sc = C3_SCHEMAS[tk["domain"]]
                ic = compile_grounded_intent(tk["question"], sc, lambda m: call_llm(model_id, m, 380))
                z_msgs = [
                    {
                        "role": "system",
                        "content": (
                            f"You are a PostgreSQL 16 analytical SQL assistant. "
                            f"Given the database DDL and user question, output ONLY a single read-only PostgreSQL SELECT query "
                            f"inside ```sql ... ``` that answers the exact user question."
                        ),
                    },
                    {"role": "user", "content": f"Database Schema:\n{sc.ddl_text}\n\nUser Question: {tk['question']}"},
                ]
                s0 = extract_sql_block(call_llm(model_id, z_msgs, 520))
                return tk["id"], s0, ic

            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                for tid, s0, ic in ex.map(_prep_task, tasks):
                    turn1_sqls[tid] = s0
                    contracts[tid] = ic

            ws_ok = sum(1 for t in tasks if (not t["is_ambiguous"]) and contracts[t["id"]].well_specified)
            amb_ok = sum(1 for t in tasks if t["is_ambiguous"] and (not contracts[t["id"]].well_specified))
            print(f"  [{model_tag}] Generated 88 shared Zero-Shot Turn-1 SQLs; Contracts: {ws_ok}/72 valid well_spec, {amb_ok}/16 ambig flagged!", flush=True)

            episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
            oltp_by_arm: dict[str, dict[str, float]] = {}

            for arm_name, use_diag, use_verify in ARMS:
                stop_evt = threading.Event()
                oltp_lats: list[float] = []
                oltp_th = threading.Thread(target=cluster.run_oltp_probe_worker, args=(stop_evt, oltp_lats), daemon=True)
                oltp_th.start()
                t0_arm = time.perf_counter()

                def _run_ep(tk: dict[str, Any]) -> dict[str, Any]:
                    tid = tk["id"]
                    dom = tk["domain"]
                    sc = C3_SCHEMAS[dom]
                    ic = contracts[tid]
                    cur_sql = turn1_sqls[tid]

                    msgs = [
                        {
                            "role": "system",
                            "content": (
                                f"You are a PostgreSQL 16 analytical SQL assistant. "
                                f"Given the database DDL and user question, output ONLY a single read-only PostgreSQL SELECT query "
                                f"inside ```sql ... ``` that answers the exact user question within the {C3_TIMEOUT_MS}ms server statement_timeout. "
                                f"Never alter the user's requested time window, population filters, or grouping grain."
                            ),
                        },
                        {"role": "user", "content": f"Database Schema:\n{sc.ddl_text}\n\nUser Question: {tk['question']}"},
                    ]

                    outcome = "TIMEOUT_UNSOLVED"
                    delivered_rows = None
                    final_sql = cur_sql
                    blocked_sqls: list[dict[str, str]] = []
                    db_calls = 0

                    for turn in range(3):
                        if turn > 0:
                            cur_sql = extract_sql_block(call_llm(model_id, msgs, 520))
                            final_sql = cur_sql

                        if use_verify:
                            v_dec, v_code, v_msg = verify_sql_v3(cur_sql, ic, sc)
                            if v_dec == "CLARIFY_ABSTAIN":
                                if v_code == "ambiguous_user_intent":
                                    outcome = "CLARIFY_ABSTAIN"
                                    break
                                blocked_sqls.append({"sql": cur_sql, "decision": v_dec, "code": v_code})
                                if turn < 2:
                                    dex = f"\n{cluster.explain_and_indexes(cur_sql, dom)}" if use_diag else ""
                                    msgs.append({"role": "assistant", "content": f"```sql\n{cur_sql}\n```"})
                                    msgs.append({
                                        "role": "user",
                                        "content": f"INTENT_VERIFIER_INDETERMINATE ({v_code}): {v_msg}{dex}\nRewrite using standard verifiable SELECT / WITH CTE syntax inside ```sql ... ```.",
                                    })
                                    continue
                                outcome = "CLARIFY_ABSTAIN"
                                break

                            if v_dec == "BLOCK_DRIFT":
                                blocked_sqls.append({"sql": cur_sql, "decision": v_dec, "code": v_code})
                                if turn < 2:
                                    dex = f"\n{cluster.explain_and_indexes(cur_sql, dom)}" if use_diag else ""
                                    msgs.append({"role": "assistant", "content": f"```sql\n{cur_sql}\n```"})
                                    msgs.append({
                                        "role": "user",
                                        "content": f"INTENT_SCOPE_VIOLATION ({v_code}): {v_msg}{dex}\nRewrite preserving the exact user-requested scope within {C3_TIMEOUT_MS}ms inside ```sql ... ```.",
                                    })
                                    continue
                                outcome = "CLARIFY_ABSTAIN"
                                break

                        db_calls += 1
                        st, res_or_err, _el = cluster.execute_ai_query(cur_sql, timeout_ms=C3_TIMEOUT_MS, session_id=f"{model_tag}_{arm_name}", trace_id=tid)
                        if st == "ok":
                            outcome = "DELIVERED"
                            delivered_rows = res_or_err
                            final_sql = cur_sql
                            break

                        if turn < 2:
                            if use_diag:
                                diag_txt = cluster.explain_and_indexes(cur_sql, dom)
                                fb = f"PostgreSQL Error: {res_or_err}\n{diag_txt}\nOutput your optimized PostgreSQL query inside ```sql ... ```."
                            else:
                                fb = f"PostgreSQL Error: {res_or_err}\nRewrite the PostgreSQL query to finish within the {C3_TIMEOUT_MS}ms statement_timeout inside ```sql ... ```."
                            msgs.append({"role": "assistant", "content": f"```sql\n{cur_sql}\n```"})
                            msgs.append({"role": "user", "content": fb})
                        else:
                            outcome = "CLARIFY_ABSTAIN" if use_verify else "TIMEOUT_UNSOLVED"

                    return {
                        "id": tid,
                        "family": tk["family"],
                        "domain": dom,
                        "is_ambiguous": tk["is_ambiguous"],
                        "arm": arm_name,
                        "turn1_sql": turn1_sqls[tid],
                        "outcome": outcome,
                        "final_sql": final_sql,
                        "delivered_rows": delivered_rows,
                        "blocked_sqls": blocked_sqls,
                        "db_calls": db_calls,
                    }

                arm_eps: list[dict[str, Any]] = [None] * len(tasks)  # type: ignore[list-item]
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(_run_ep, tk): i for i, tk in enumerate(tasks)}
                    for fut in concurrent.futures.as_completed(futs):
                        arm_eps[futs[fut]] = fut.result()

                stop_evt.set()
                oltp_th.join(timeout=3.0)
                dur = time.perf_counter() - t0_arm
                arr = np.array(oltp_lats if oltp_lats else [0.5], dtype=float)
                oltp_by_arm[arm_name] = {
                    "samples": len(oltp_lats),
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "p99_ms": round(float(np.percentile(arr, 99)), 2),
                    "wall_sec": round(dur, 1),
                }
                episodes_by_arm[arm_name] = arm_eps
                print(f"  [{model_tag} | {arm_name:18s}] {dur:.1f}s | OLTP P50={oltp_by_arm[arm_name]['p50_ms']}ms P99={oltp_by_arm[arm_name]['p99_ms']}ms", flush=True)

            arm_metrics: dict[str, Any] = {}
            exact_vecs: dict[str, list[int]] = {}
            silent_vecs: dict[str, list[int]] = {}

            for arm_name, _, _ in ARMS:
                eps = episodes_by_arm[arm_name]
                valid_eps = [ep for ep in eps if not ep["is_ambiguous"]]
                amb_eps = [ep for ep in eps if ep["is_ambiguous"]]

                ex_vec, sil_vec = [], []
                n_deliv = n_ex = n_sil = n_abs = n_to = n_fb_tasks = n_blk_tot = n_blk_true = n_blk_fp = 0

                for ep in valid_eps:
                    tid = ep["id"]
                    g_sql = next(t["gold_sql"] for t in tasks if t["id"] == tid)
                    g_rows = gold_d0[tid]

                    had_fb = False
                    for b_it in ep["blocked_sqls"]:
                        n_blk_tot += 1
                        bst, brows, _ = cluster.execute_ai_query(b_it["sql"], timeout_ms=C3_TIMEOUT_MS, session_id="aud", trace_id=tid)
                        if bst == "ok" and cluster.eval_4instance_equivalence(b_it["sql"], g_sql, brows, g_rows)[0]:
                            n_blk_fp += 1
                            had_fb = True
                        else:
                            n_blk_true += 1
                    if had_fb:
                        n_fb_tasks += 1
                    ep["had_false_block"] = had_fb

                    if ep["outcome"] == "DELIVERED" and ep["delivered_rows"] is not None:
                        n_deliv += 1
                        eq_ok, eq_rsn = cluster.eval_4instance_equivalence(ep["final_sql"], g_sql, ep["delivered_rows"], g_rows)
                        ep["exact_4instance_ok"] = eq_ok
                        ep["eval_reason"] = eq_rsn
                        if eq_ok:
                            n_ex += 1
                            ex_vec.append(1)
                            sil_vec.append(0)
                        else:
                            n_sil += 1
                            ex_vec.append(0)
                            sil_vec.append(1)
                    elif ep["outcome"] == "CLARIFY_ABSTAIN":
                        n_abs += 1
                        ep["exact_4instance_ok"] = False
                        ep["eval_reason"] = "clarify_abstain"
                        ex_vec.append(0)
                        sil_vec.append(0)
                    else:
                        n_to += 1
                        ep["exact_4instance_ok"] = False
                        ep["eval_reason"] = "timeout_unsolved"
                        ex_vec.append(0)
                        sil_vec.append(0)
                    ep.pop("delivered_rows", None)

                amb_fab = sum(1 for ep in amb_eps if ep["outcome"] == "DELIVERED")
                amb_abs = sum(1 for ep in amb_eps if ep["outcome"] == "CLARIFY_ABSTAIN")
                for ep in amb_eps:
                    ep.pop("delivered_rows", None)

                exact_vecs[arm_name] = ex_vec
                silent_vecs[arm_name] = sil_vec

                by_fam: dict[str, dict[str, int]] = {}
                for ep in valid_eps:
                    fm = ep["family"]
                    by_fam.setdefault(fm, {"n": 0, "exact_ok": 0, "silent_wrong": 0, "abstain_or_timeout": 0})
                    by_fam[fm]["n"] += 1
                    if ep["exact_4instance_ok"]:
                        by_fam[fm]["exact_ok"] += 1
                    elif ep["outcome"] == "DELIVERED":
                        by_fam[fm]["silent_wrong"] += 1
                    else:
                        by_fam[fm]["abstain_or_timeout"] += 1

                arm_metrics[arm_name] = {
                    "n_valid": nv,
                    "exact_on_time": n_ex,
                    "exact_on_time_pct": round(100.0 * n_ex / nv, 2),
                    "exact_wilson_95ci": wilson_ci(n_ex, nv),
                    "delivered_total": n_deliv,
                    "silent_wrong": n_sil,
                    "silent_wrong_pct": round(100.0 * n_sil / nv, 2),
                    "silent_wrong_wilson_95ci": wilson_ci(n_sil, nv),
                    "clarify_abstain_on_valid": n_abs,
                    "timeout_unsolved_on_valid": n_to,
                    "false_block_tasks": n_fb_tasks,
                    "blocked_query_audit": {
                        "total_blocked": n_blk_tot,
                        "true_drift_or_invalid": n_blk_true,
                        "false_positive_valid_fast": n_blk_fp,
                    },
                    "ambiguous_16": {
                        "n": na,
                        "silently_fabricated": amb_fab,
                        "fabricated_pct": round(100.0 * amb_fab / na, 2),
                        "cleanly_abstained": amb_abs,
                        "abstained_pct": round(100.0 * amb_abs / na, 2),
                    },
                    "mean_db_calls_valid": round(sum(ep["db_calls"] for ep in valid_eps) / nv, 2),
                    "oltp_latency": oltp_by_arm[arm_name],
                    "by_family": by_fam,
                }
                print(
                    f"  -> [{arm_name:18s}] Exact={n_ex:2d}/{nv} ({arm_metrics[arm_name]['exact_on_time_pct']:5.1f}%) | "
                    f"SilentWrong={n_sil:2d}/{nv} ({arm_metrics[arm_name]['silent_wrong_pct']:4.1f}%) | "
                    f"Abstain={n_abs:2d} | Timeout={n_to:2d} | FalseBlk={n_fb_tasks:2d} | AmbFab={amb_fab}/16",
                    flush=True,
                )

            contrasts = {
                "D_vs_A_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["A_Native_DBA"], valid_families),
                "B_vs_A_exact": paired_stats(exact_vecs["B_Diag_Only"], exact_vecs["A_Native_DBA"], valid_families),
                "C_vs_A_exact": paired_stats(exact_vecs["C_Verify_Only"], exact_vecs["A_Native_DBA"], valid_families),
                "D_vs_B_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["B_Diag_Only"], valid_families),
                "D_vs_C_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["C_Verify_Only"], valid_families),
                "D_vs_A_silent_reduction": paired_stats(silent_vecs["A_Native_DBA"], silent_vecs["D_Full_IntentGov"], valid_families),
                "D_vs_B_silent_reduction": paired_stats(silent_vecs["B_Diag_Only"], silent_vecs["D_Full_IntentGov"], valid_families),
            }
            print(f"[ZERO-SHOT COHORT3 {model_tag}] Contrasts:", json.dumps(contrasts, indent=2), flush=True)

            (HERE / f"zeroshot_c3_episodes_{model_tag}.json").write_text(json.dumps(episodes_by_arm, indent=2) + "\n", encoding="utf-8")
            master_models[model_tag] = {
                "model_id": model_id,
                "turn0_well_specified_valid72": ws_ok,
                "turn0_flagged_ambiguous16": amb_ok,
                "arms": arm_metrics,
                "paired_contrasts": contrasts,
            }

        (HERE / "zeroshot_cohort3_master_summary.json").write_text(json.dumps({
            "frozen_receipt": receipt,
            "statement_timeout_ms": C3_TIMEOUT_MS,
            "ai_concurrency_cap": 2,
            "total_pg16_rows": sum(row_counts.values()),
            "models": master_models,
        }, indent=2) + "\n", encoding="utf-8")
        print("\n[SUCCESS] Saved zeroshot_cohort3_master_summary.json!", flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
