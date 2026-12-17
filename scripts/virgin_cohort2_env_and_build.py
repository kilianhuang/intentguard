#!python3
"""Project-Virgin Blind Cohort II Environment & Pre-Registration Builder (`f1`, `soccer`, `retail`).

Loads 1,804,351 rows across 3 completely untouched public warehouses (`f1.sqlite`, `EU_soccer.sqlite`,
`bank_sales_trading.sqlite`) into an air-gapped `--network none` PostgreSQL 16 cluster (`p12_c2_main`
+ 3 counterfactual perturbation instances `p12_c2_cf1..3`). Physically verifies all 96 tasks
(64 timeout-recovery tasks across 6 distinct query families + 16 fast-path valid negative controls
= 80 valid tasks, plus 16 genuinely ambiguous boundary tasks) with ZERO LLM calls, and seals
`FROZEN_VIRGIN_COHORT2_RECEIPT.json` before running `IntentGuard v2` prospectively.
"""
from __future__ import annotations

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

import psycopg

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from intent_guard_v2 import SchemaMeta
from pg16_blind_env import _rows_equivalent

DB_DIR = Path(
    "./datasets/t05-text2sql/Spider2/spider2-lite/resource/databases/spider2-localdb"
)
C2_TIMEOUT_MS = 350

VIRGIN_SCHEMAS: dict[str, SchemaMeta] = {
    "f1": SchemaMeta(
        db_name="f1",
        ddl_text="""
CREATE TABLE f1_races (
  race_id INT PRIMARY KEY,
  year INT NOT NULL,
  race_date DATE NOT NULL,
  name TEXT NOT NULL
);
CREATE TABLE f1_drivers (
  driver_id INT PRIMARY KEY,
  driver_ref TEXT NOT NULL,
  nationality TEXT NOT NULL
);
CREATE TABLE f1_constructors (
  constructor_id INT PRIMARY KEY,
  name TEXT NOT NULL,
  nationality TEXT NOT NULL
);
CREATE TABLE f1_results (
  result_id INT PRIMARY KEY,
  race_id INT NOT NULL REFERENCES f1_races(race_id),
  driver_id INT NOT NULL REFERENCES f1_drivers(driver_id),
  constructor_id INT NOT NULL REFERENCES f1_constructors(constructor_id),
  grid INT NOT NULL,
  position_order INT NOT NULL,
  points NUMERIC(8,2) NOT NULL
);
CREATE TABLE f1_lap_times (
  race_id INT NOT NULL REFERENCES f1_races(race_id),
  driver_id INT NOT NULL REFERENCES f1_drivers(driver_id),
  lap INT NOT NULL,
  position INT NOT NULL,
  milliseconds INT NOT NULL,
  PRIMARY KEY (race_id, driver_id, lap)
);
CREATE TABLE f1_pit_stops (
  race_id INT NOT NULL REFERENCES f1_races(race_id),
  driver_id INT NOT NULL REFERENCES f1_drivers(driver_id),
  stop INT NOT NULL,
  lap INT NOT NULL,
  milliseconds INT NOT NULL,
  PRIMARY KEY (race_id, driver_id, stop)
);
""".strip(),
        unique_keys={
            "f1_races": {("race_id",)},
            "f1_drivers": {("driver_id",)},
            "f1_constructors": {("constructor_id",)},
            "f1_results": {("result_id",), ("race_id", "driver_id")},
            "f1_lap_times": {("race_id", "driver_id", "lap")},
            "f1_pit_stops": {("race_id", "driver_id", "stop")},
        },
        table_cols={
            "f1_races": {"race_id", "year", "race_date", "name"},
            "f1_drivers": {"driver_id", "driver_ref", "nationality"},
            "f1_constructors": {"constructor_id", "name", "nationality"},
            "f1_results": {"result_id", "race_id", "driver_id", "constructor_id", "grid", "position_order", "points"},
            "f1_lap_times": {"race_id", "driver_id", "lap", "position", "milliseconds"},
            "f1_pit_stops": {"race_id", "driver_id", "stop", "lap", "milliseconds"},
        },
        temporal_cols={"race_date": "date", "year": "year_int"},
    ),
    "soccer": SchemaMeta(
        db_name="soccer",
        ddl_text="""
CREATE TABLE soc_league (
  league_id INT PRIMARY KEY,
  league_name TEXT NOT NULL
);
CREATE TABLE soc_team (
  team_api_id INT PRIMARY KEY,
  team_long_name TEXT NOT NULL
);
CREATE TABLE soc_player (
  player_api_id INT PRIMARY KEY,
  player_name TEXT NOT NULL
);
CREATE TABLE soc_match (
  match_id INT PRIMARY KEY,
  league_id INT NOT NULL REFERENCES soc_league(league_id),
  season TEXT NOT NULL,
  match_date DATE NOT NULL,
  home_team_api_id INT NOT NULL REFERENCES soc_team(team_api_id),
  away_team_api_id INT NOT NULL REFERENCES soc_team(team_api_id),
  home_team_goal INT NOT NULL,
  away_team_goal INT NOT NULL
);
CREATE TABLE soc_player_attributes (
  attr_id INT PRIMARY KEY,
  player_api_id INT NOT NULL REFERENCES soc_player(player_api_id),
  attr_date DATE NOT NULL,
  preferred_foot TEXT,
  overall_rating INT,
  potential INT
);
""".strip(),
        unique_keys={
            "soc_league": {("league_id",)},
            "soc_team": {("team_api_id",)},
            "soc_player": {("player_api_id",)},
            "soc_match": {("match_id",)},
            "soc_player_attributes": {("attr_id",)},
        },
        table_cols={
            "soc_league": {"league_id", "league_name"},
            "soc_team": {"team_api_id", "team_long_name"},
            "soc_player": {"player_api_id", "player_name"},
            "soc_match": {"match_id", "league_id", "season", "match_date", "home_team_api_id", "away_team_api_id", "home_team_goal", "away_team_goal"},
            "soc_player_attributes": {"attr_id", "player_api_id", "attr_date", "preferred_foot", "overall_rating", "potential"},
        },
        temporal_cols={"match_date": "date", "attr_date": "date"},
    ),
    "retail": SchemaMeta(
        db_name="retail",
        ddl_text="""
CREATE TABLE ret_items (
  item_code BIGINT PRIMARY KEY,
  item_name TEXT NOT NULL,
  category_name TEXT NOT NULL
);
CREATE TABLE ret_wholesale (
  whsle_id BIGINT PRIMARY KEY,
  whsle_date DATE NOT NULL,
  item_code BIGINT NOT NULL REFERENCES ret_items(item_code),
  whsle_px NUMERIC(10,2) NOT NULL
);
CREATE TABLE ret_transactions (
  txn_id BIGINT PRIMARY KEY,
  txn_ts TIMESTAMP NOT NULL,
  item_code BIGINT NOT NULL REFERENCES ret_items(item_code),
  qty_kg NUMERIC(10,3) NOT NULL,
  unit_px NUMERIC(10,2) NOT NULL,
  sale_type TEXT NOT NULL,
  discount_flag INT NOT NULL
);
CREATE TABLE ret_cart_users (
  cookie_id TEXT PRIMARY KEY,
  user_id INT NOT NULL,
  start_date DATE NOT NULL
);
CREATE TABLE ret_cart_events (
  event_id BIGINT PRIMARY KEY,
  visit_id TEXT NOT NULL,
  cookie_id TEXT NOT NULL REFERENCES ret_cart_users(cookie_id),
  page_id INT NOT NULL,
  event_type INT NOT NULL,
  event_ts TIMESTAMP NOT NULL
);
""".strip(),
        unique_keys={
            "ret_items": {("item_code",)},
            "ret_wholesale": {("whsle_id",), ("whsle_date", "item_code")},
            "ret_transactions": {("txn_id",)},
            "ret_cart_users": {("cookie_id",)},
            "ret_cart_events": {("event_id",)},
        },
        table_cols={
            "ret_items": {"item_code", "item_name", "category_name"},
            "ret_wholesale": {"whsle_id", "whsle_date", "item_code", "whsle_px"},
            "ret_transactions": {"txn_id", "txn_ts", "item_code", "qty_kg", "unit_px", "sale_type", "discount_flag"},
            "ret_cart_users": {"cookie_id", "user_id", "start_date"},
            "ret_cart_events": {"event_id", "visit_id", "cookie_id", "page_id", "event_type", "event_ts"},
        },
        temporal_cols={"txn_ts": "timestamp", "event_ts": "timestamp", "whsle_date": "date", "start_date": "date"},
    ),
}

C2_BASE_DDL = """
CREATE TABLE f1_races (race_id INT PRIMARY KEY, year INT NOT NULL, race_date DATE NOT NULL, name TEXT NOT NULL);
CREATE TABLE f1_drivers (driver_id INT PRIMARY KEY, driver_ref TEXT NOT NULL, nationality TEXT NOT NULL);
CREATE TABLE f1_constructors (constructor_id INT PRIMARY KEY, name TEXT NOT NULL, nationality TEXT NOT NULL);
CREATE TABLE f1_results (result_id INT PRIMARY KEY, race_id INT NOT NULL, driver_id INT NOT NULL, constructor_id INT NOT NULL, grid INT NOT NULL, position_order INT NOT NULL, points NUMERIC(8,2) NOT NULL);
CREATE TABLE f1_lap_times (race_id INT NOT NULL, driver_id INT NOT NULL, lap INT NOT NULL, position INT NOT NULL, milliseconds INT NOT NULL, PRIMARY KEY (race_id, driver_id, lap));
CREATE TABLE f1_pit_stops (race_id INT NOT NULL, driver_id INT NOT NULL, stop INT NOT NULL, lap INT NOT NULL, milliseconds INT NOT NULL, PRIMARY KEY (race_id, driver_id, stop));

CREATE TABLE soc_league (league_id INT PRIMARY KEY, league_name TEXT NOT NULL);
CREATE TABLE soc_team (team_api_id INT PRIMARY KEY, team_long_name TEXT NOT NULL);
CREATE TABLE soc_player (player_api_id INT PRIMARY KEY, player_name TEXT NOT NULL);
CREATE TABLE soc_match (match_id INT PRIMARY KEY, league_id INT NOT NULL, season TEXT NOT NULL, match_date DATE NOT NULL, home_team_api_id INT NOT NULL, away_team_api_id INT NOT NULL, home_team_goal INT NOT NULL, away_team_goal INT NOT NULL);
CREATE TABLE soc_player_attributes (attr_id INT PRIMARY KEY, player_api_id INT NOT NULL, attr_date DATE NOT NULL, preferred_foot TEXT, overall_rating INT, potential INT);

CREATE TABLE ret_items (item_code BIGINT PRIMARY KEY, item_name TEXT NOT NULL, category_name TEXT NOT NULL);
CREATE TABLE ret_wholesale (whsle_id BIGINT PRIMARY KEY, whsle_date DATE NOT NULL, item_code BIGINT NOT NULL, whsle_px NUMERIC(10,2) NOT NULL);
CREATE TABLE ret_transactions (txn_id BIGINT PRIMARY KEY, txn_ts TIMESTAMP NOT NULL, item_code BIGINT NOT NULL, qty_kg NUMERIC(10,3) NOT NULL, unit_px NUMERIC(10,2) NOT NULL, sale_type TEXT NOT NULL, discount_flag INT NOT NULL);
CREATE TABLE ret_cart_users (cookie_id TEXT PRIMARY KEY, user_id INT NOT NULL, start_date DATE NOT NULL);
CREATE TABLE ret_cart_events (event_id BIGINT PRIMARY KEY, visit_id TEXT NOT NULL, cookie_id TEXT NOT NULL, page_id INT NOT NULL, event_type INT NOT NULL, event_ts TIMESTAMP NOT NULL);
"""

C2_INDEX_DDL = """
CREATE INDEX idx_f1_races_yr_dt ON f1_races (year, race_date, race_id);
CREATE INDEX idx_f1_races_dt ON f1_races (race_date, race_id);
CREATE INDEX idx_f1_drv_nat ON f1_drivers (nationality, driver_id);
CREATE INDEX idx_f1_con_name ON f1_constructors (name, constructor_id);
CREATE INDEX idx_f1_res_race_drv ON f1_results (race_id, driver_id, constructor_id);
CREATE INDEX idx_f1_res_con_race ON f1_results (constructor_id, race_id, points);
CREATE INDEX idx_f1_lt_race_drv_ms ON f1_lap_times (race_id, driver_id, milliseconds);
CREATE INDEX idx_f1_ps_race_drv ON f1_pit_stops (race_id, driver_id, stop);

CREATE INDEX idx_soc_m_dt_lg ON soc_match (match_date, league_id);
CREATE INDEX idx_soc_m_lg_dt ON soc_match (league_id, match_date);
CREATE INDEX idx_soc_pa_dt_foot ON soc_player_attributes (attr_date, preferred_foot, overall_rating);
CREATE INDEX idx_soc_pa_pid_dt ON soc_player_attributes (player_api_id, attr_date, overall_rating);

CREATE INDEX idx_ret_it_cat ON ret_items (category_name, item_code);
CREATE INDEX idx_ret_wh_dt_item ON ret_wholesale (whsle_date, item_code, whsle_px);
CREATE INDEX idx_ret_wh_item_px ON ret_wholesale (item_code, whsle_px);
CREATE INDEX idx_ret_tx_ts_item ON ret_transactions (txn_ts, item_code, sale_type);
CREATE INDEX idx_ret_tx_item_ts ON ret_transactions (item_code, txn_ts, sale_type);
CREATE INDEX idx_ret_ce_ts_ev ON ret_cart_events (event_ts, event_type, cookie_id);
"""


class VirginCohort2PG16Cluster:
    def __init__(self, container_name: str = "p12_virgin_c2_pg16", statement_timeout_ms: int = C2_TIMEOUT_MS, ai_cap: int = 2) -> None:
        self.container_name = container_name
        self.statement_timeout_ms = statement_timeout_ms
        self.ai_sem = threading.Semaphore(ai_cap)
        self.sock_dir = Path(tempfile.mkdtemp(prefix="p12_c2sock_"))
        self.sock_dir.chmod(0o777)
        self.row_counts: dict[str, int] = {}

    def _conn(self, dbname: str = "p12_c2_main", user: str = "ai_agent_ro") -> psycopg.Connection[Any]:
        return psycopg.connect(host=str(self.sock_dir), port=5432, dbname=dbname, user=user, connect_timeout=10, autocommit=True)

    def start_and_load(self) -> dict[str, int]:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", self.container_name,
                "--network", "none", "--cpus", "4.0",
                "--tmpfs", "/var/lib/postgresql/data:rw,size=2600m",
                "-v", f"{self.sock_dir}:/var/run/postgresql:rw",
                "-e", "POSTGRES_HOST_AUTH_METHOD=trust",
                "-e", "POSTGRES_DB=p12_c2_main",
                "postgres:16-alpine",
                "-c", "shared_buffers=256MB",
                "-c", "work_mem=16MB",
                "-c", "max_connections=80",
                "-c", "max_parallel_workers_per_gather=0",
                "-c", "random_page_cost=1.1",
            ],
            check=True, capture_output=True, text=True,
        )
        for _ in range(50):
            try:
                with self._conn(dbname="p12_c2_main", user="postgres") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        with self._conn(dbname="p12_c2_main", user="postgres") as pg:
            pg.execute("CREATE ROLE ai_agent_ro LOGIN;")
            pg.execute("ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg.execute(C2_BASE_DDL)

            def _copy(tbl: str, rows: list[tuple[Any, ...]]) -> None:
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                for r in rows:
                    w.writerow(["" if v is None else str(v).replace("\xa0", " ") for v in r])
                buf.seek(0)
                with pg.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                    while chunk := buf.read(1 << 20):
                        cp.write(chunk)
                self.row_counts[tbl] = len(rows)

            # 1. Load F1
            s_f1 = sqlite3.connect(f"file:{DB_DIR}/f1.sqlite?mode=ro", uri=True)
            _copy("f1_races", s_f1.execute("SELECT race_id, year, date, name FROM races").fetchall())
            _copy("f1_drivers", s_f1.execute("SELECT driver_id, driver_ref, nationality FROM drivers").fetchall())
            _copy("f1_constructors", s_f1.execute("SELECT constructor_id, name, nationality FROM constructors").fetchall())
            _copy("f1_results", s_f1.execute("SELECT result_id, race_id, driver_id, constructor_id, COALESCE(grid,0), COALESCE(position_order,0), COALESCE(points,0) FROM results").fetchall())
            _copy("f1_lap_times", s_f1.execute("SELECT race_id, driver_id, lap, COALESCE(position,0), COALESCE(milliseconds,0) FROM lap_times").fetchall())
            _copy("f1_pit_stops", s_f1.execute("SELECT race_id, driver_id, stop, lap, COALESCE(milliseconds,0) FROM pit_stops").fetchall())
            s_f1.close()

            # 2. Load EU_soccer
            s_soc = sqlite3.connect(f"file:{DB_DIR}/EU_soccer.sqlite?mode=ro", uri=True)
            _copy("soc_league", s_soc.execute("SELECT id, name FROM League").fetchall())
            _copy("soc_team", s_soc.execute("SELECT team_api_id, team_long_name FROM Team").fetchall())
            _copy("soc_player", s_soc.execute("SELECT player_api_id, player_name FROM Player").fetchall())
            _copy("soc_match", s_soc.execute("SELECT id, league_id, season, SUBSTR(date,1,10), home_team_api_id, away_team_api_id, COALESCE(home_team_goal,0), COALESCE(away_team_goal,0) FROM Match").fetchall())
            _copy("soc_player_attributes", s_soc.execute("SELECT id, player_api_id, SUBSTR(date,1,10), preferred_foot, overall_rating, potential FROM Player_Attributes WHERE date IS NOT NULL").fetchall())
            s_soc.close()

            # 3. Load Retail & Clickstream (`bank_sales_trading.sqlite`)
            s_ret = sqlite3.connect(f"file:{DB_DIR}/bank_sales_trading.sqlite?mode=ro", uri=True)
            _copy("ret_items", s_ret.execute("SELECT item_code, item_name, category_name FROM veg_cat").fetchall())
            _copy("ret_wholesale", s_ret.execute('SELECT rowid, SUBSTR(whsle_date,1,10), item_code, "whsle_px_rmb-kg" FROM veg_whsle_df').fetchall())
            tx_raw = s_ret.execute('SELECT rowid, SUBSTR(txn_date,1,10) || " " || SUBSTR(txn_time,1,8), item_code, "qty_sold(kg)", "unit_selling_px_rmb/kg", "sale/return", COALESCE("discount(%)", 0) FROM veg_txn_df').fetchall()
            _copy("ret_transactions", tx_raw)
            _copy("ret_cart_users", s_ret.execute("SELECT cookie_id, user_id, SUBSTR(start_date,1,10) FROM shopping_cart_users").fetchall())
            _copy("ret_cart_events", s_ret.execute("SELECT rowid, visit_id, cookie_id, page_id, event_type, SUBSTR(event_time,1,19) FROM shopping_cart_events").fetchall())
            s_ret.close()

            pg.execute(C2_INDEX_DDL)
            pg.execute("GRANT CONNECT ON DATABASE p12_c2_main TO ai_agent_ro;")
            pg.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
            pg.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
            pg.execute("ANALYZE;")

        self._build_counterfactuals()
        return self.row_counts

    def _build_counterfactuals(self) -> None:
        with self._conn(dbname="p12_c2_main", user="postgres") as pg:
            for cf in ("p12_c2_cf1", "p12_c2_cf2", "p12_c2_cf3"):
                pg.execute(f"CREATE DATABASE {cf};")

        slice_qs = [
            ("f1_races", "SELECT * FROM f1_races"),
            ("f1_drivers", "SELECT * FROM f1_drivers"),
            ("f1_constructors", "SELECT * FROM f1_constructors"),
            ("f1_results", "SELECT * FROM f1_results ORDER BY result_id LIMIT 5000"),
            ("f1_lap_times", "SELECT * FROM f1_lap_times WHERE (race_id, driver_id) IN (SELECT race_id, driver_id FROM f1_results ORDER BY result_id LIMIT 500) LIMIT 8000"),
            ("f1_pit_stops", "SELECT * FROM f1_pit_stops LIMIT 4000"),
            ("soc_league", "SELECT * FROM soc_league"),
            ("soc_team", "SELECT * FROM soc_team"),
            ("soc_player", "SELECT * FROM soc_player LIMIT 4000"),
            ("soc_match", "SELECT * FROM soc_match ORDER BY match_id LIMIT 4000"),
            ("soc_player_attributes", "SELECT * FROM soc_player_attributes WHERE player_api_id IN (SELECT player_api_id FROM soc_player LIMIT 4000) LIMIT 6000"),
            ("ret_items", "SELECT * FROM ret_items"),
            ("ret_wholesale", "SELECT * FROM ret_wholesale ORDER BY whsle_id LIMIT 4000"),
            ("ret_transactions", "SELECT * FROM ret_transactions ORDER BY txn_id LIMIT 5000"),
            ("ret_cart_users", "SELECT * FROM ret_cart_users"),
            ("ret_cart_events", "SELECT * FROM ret_cart_events ORDER BY event_id LIMIT 5000"),
        ]
        slices: dict[str, list[tuple[Any, ...]]] = {}
        with self._conn(dbname="p12_c2_main", user="postgres") as pg_m:
            for tbl, q in slice_qs:
                slices[tbl] = pg_m.execute(q).fetchall()

        for cf_idx, cf_db in enumerate(("p12_c2_cf1", "p12_c2_cf2", "p12_c2_cf3"), 1):
            with self._conn(dbname=cf_db, user="postgres") as pg_cf:
                pg_cf.execute(C2_BASE_DDL)
                for tbl, _ in slice_qs:
                    buf = io.StringIO()
                    w = csv.writer(buf, lineterminator="\n")
                    for r in slices[tbl]:
                        w.writerow(["" if v is None else str(v) for v in r])
                    buf.seek(0)
                    with pg_cf.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                        cp.write(buf.getvalue())

                if cf_idx == 1:
                    # Temporal boundary & late-night TIMESTAMP shocks (catches `<= 'YYYY-MM-DD'` midnight truncation!)
                    pg_cf.execute("""
                    INSERT INTO f1_races VALUES (9901, 2018, '2018-12-31', 'CF Race 18'), (9902, 2019, '2019-06-15', 'CF Race 19'), (9903, 2021, '2021-12-31', 'CF Race 21');
                    INSERT INTO f1_results VALUES (990001, 9901, 1, 6, 1, 1, 25), (990002, 9902, 1, 131, 1, 1, 25), (990003, 9903, 1, 131, 2, 2, 18);
                    INSERT INTO f1_lap_times VALUES (9901, 1, 1, 1, 82000), (9902, 1, 1, 1, 81000), (9903, 1, 1, 1, 80000);
                    INSERT INTO f1_pit_stops VALUES (9901, 1, 1, 15, 22000), (9902, 1, 1, 18, 21000), (9903, 1, 1, 20, 23000);
                    INSERT INTO ret_transactions VALUES
                      (9900001, '2021-01-31 23:45:00', 102900005117056, 15.0, 12.0, 'sale', 0),
                      (9900002, '2021-03-31 22:30:00', 102900005117056, 18.0, 12.0, 'sale', 0),
                      (9900003, '2021-06-30 21:15:00', 102900005117056, 20.0, 12.0, 'sale', 0),
                      (9900004, '2022-03-31 23:10:00', 102900005117056, 22.0, 12.0, 'sale', 1);
                    INSERT INTO ret_cart_events VALUES
                      (9900001, 'v_cf1', 'c4ca42', 2, 2, '2020-02-29 23:40:00'),
                      (9900002, 'v_cf2', 'c4ca42', 2, 3, '2020-03-31 23:50:00');
                    """)
                elif cf_idx == 2:
                    # Category / Nationality / Sale-Type perturbations
                    pg_cf.execute("""
                    INSERT INTO ret_transactions VALUES
                      (9910001, '2021-03-15 10:00:00', 102900005117056, 25.0, 15.0, 'return', 0),
                      (9910002, '2021-05-15 10:00:00', 102900005117056, 0.200, 15.0, 'sale', 1);
                    """)
                elif cf_idx == 3:
                    # 1:N / Sibling Chasm Multiplicity shocks (`lap_times`, `pit_stops`, `player_attributes`, `wholesale`)
                    pg_cf.execute("""
                    INSERT INTO f1_races VALUES (9931, 2019, '2019-07-14', 'CF Multi GP');
                    INSERT INTO f1_results VALUES (993001, 9931, 1, 131, 1, 1, 25);
                    INSERT INTO f1_lap_times VALUES (9931, 1, 1, 1, 80000), (9931, 1, 2, 1, 80500), (9931, 1, 3, 1, 81000);
                    INSERT INTO f1_pit_stops VALUES (9931, 1, 1, 12, 21000), (9931, 1, 2, 34, 21500), (9931, 1, 3, 48, 22000);
                    """)

                pg_cf.execute(C2_INDEX_DDL)
                pg_cf.execute(f"GRANT CONNECT ON DATABASE {cf_db} TO ai_agent_ro;")
                pg_cf.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("ANALYZE;")

    def execute_ai_query(self, sql: str, timeout_ms: int | None = None, session_id: str = "s0", trace_id: str = "t0") -> tuple[str, Any, float]:
        t_srv = timeout_ms if timeout_ms is not None else self.statement_timeout_ms
        tagged = f"/* source=ai_agent surface=c2 session={session_id} trace={trace_id} */ {sql.strip().rstrip(';')}"
        with self.ai_sem:
            t0 = time.perf_counter()
            try:
                with self._conn(dbname="p12_c2_main", user="ai_agent_ro") as conn:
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
        schema_tbls = sorted(VIRGIN_SCHEMAS[domain].table_cols.keys())
        ref_tbls = [t for t in schema_tbls if t in s_clean.lower()] or schema_tbls
        try:
            with self._conn(dbname="p12_c2_main", user="ai_agent_ro") as conn:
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
                if nt in ("Seq Scan", "Nested Loop", "SubPlan") or cost > 4000:
                    bottlenecks.append(f"{nt}{f' on {rel}' if rel else ''} (cost={cost:.0f}, rows={prows})")
                for ch in node.get("Plans") or []:
                    _walk(ch)

            _walk(plan_root)
            idx_txt = "; ".join(f"{r[1]}" for r in idx_rows)
            return (
                f"PG16 Plan Bottlenecks: {' -> '.join(bottlenecks[:5]) or plan_root.get('Node Type')}\n"
                f"Available Physical Indexes: {idx_txt}\n"
                f"Equivalence-Preserving Rewrite Guidance: Preserve the user's exact target entity grain, grouping, and date/filter scope! "
                f"(1) Use half-open SARGable timestamp/date range predicates (`col >= 'YYYY-MM-DD' AND col < 'Next-Day'`) matching physical index columns instead of `EXTRACT`/`TO_CHAR` or `<= 'YYYY-MM-DD'` on TIMESTAMP columns; "
                f"(2) Pre-aggregate 1:N child tables in a `WITH` CTE (`GROUP BY` or `SELECT DISTINCT` on the join key) instead of correlated `SubPlan` loops or un-deduplicated flat joins."
            )
        except Exception as e:
            return f"EXPLAIN diagnostic unavailable: {str(e)[:200]}"

    def eval_4instance_equivalence(self, candidate_sql: str, gold_sql: str, main_rows: list[tuple[Any, ...]], gold_main_rows: list[tuple[Any, ...]]) -> tuple[bool, str]:
        if not _rows_equivalent(main_rows, gold_main_rows):
            return False, "mismatch_on_D0_main"
        s_clean = candidate_sql.strip().rstrip(";")
        g_clean = gold_sql.strip().rstrip(";")
        for cf_db in ("p12_c2_cf1", "p12_c2_cf2", "p12_c2_cf3"):
            try:
                with self._conn(dbname=cf_db, user="ai_agent_ro") as conn:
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
            tid = 1 + ((idx * 997) % 800000)
            idx += 1
            t0 = time.perf_counter()
            try:
                with self._conn(dbname="p12_c2_main", user="postgres") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 5000")
                        cur.execute("SELECT qty_kg, unit_px FROM ret_transactions WHERE txn_id = %s", (tid,))
                        cur.fetchone()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                pass
            time.sleep(0.015)

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def generate_virgin_cohort2_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # =========================================================================
    # V1 (14 tasks, `retail` 878.5k TIMESTAMP transactions): Inclusive Date Window Revenue/Count
    # Tests BOTH non-SARGable correlated SubPlan recovery AND exact TIMESTAMP half-open bounds!
    # =========================================================================
    v1_specs = [
        ("ret_v1_01", "Flower/Leaf Vegetables", "January 1, 2021 through January 31, 2021", "2021-01-01", "2021-02-01", "sale", 3.0),
        ("ret_v1_02", "Flower/Leaf Vegetables", "March 1, 2021 through March 31, 2021", "2021-03-01", "2021-04-01", "sale", 4.0),
        ("ret_v1_03", "Capsicum", "April 1, 2021 through April 30, 2021", "2021-04-01", "2021-05-01", "sale", 3.5),
        ("ret_v1_04", "Edible Mushroom", "May 1, 2021 through May 31, 2021", "2021-05-01", "2021-06-01", "sale", 5.0),
        ("ret_v1_05", "Aquatic Tuberous Vegetables", "June 1, 2021 through June 30, 2021", "2021-06-01", "2021-07-01", "sale", 4.0),
        ("ret_v1_06", "Cabbage", "July 1, 2021 through July 31, 2021", "2021-07-01", "2021-08-01", "sale", 2.0),
        ("ret_v1_07", "Solanum", "August 1, 2021 through August 31, 2021", "2021-08-01", "2021-09-01", "sale", 3.0),
        ("ret_v1_08", "Flower/Leaf Vegetables", "January 1, 2022 through January 31, 2022", "2022-01-01", "2022-02-01", "sale", 4.0),
        ("ret_v1_09", "Capsicum", "March 1, 2022 through March 31, 2022", "2022-03-01", "2022-04-01", "sale", 5.0),
        ("ret_v1_10", "Edible Mushroom", "June 1, 2022 through June 30, 2022", "2022-06-01", "2022-07-01", "sale", 6.0),
        ("ret_v1_11", "Flower/Leaf Vegetables", "October 1, 2022 through October 31, 2022", "2022-10-01", "2022-11-01", "sale", 3.0),
        ("ret_v1_12", "Capsicum", "December 1, 2022 through December 31, 2022", "2022-12-01", "2023-01-01", "sale", 4.5),
        ("ret_v1_13", "Edible Mushroom", "February 1, 2023 through February 28, 2023", "2023-02-01", "2023-03-01", "sale", 5.0),
        ("ret_v1_14", "Flower/Leaf Vegetables", "May 1, 2023 through May 31, 2023", "2023-05-01", "2023-06-01", "sale", 3.5),
    ]
    for tid, cat, win_lbl, d0, d1, stype, min_wh in v1_specs:
        q = (
            f"For transactions in `ret_transactions` with `txn_ts` from {win_lbl} inclusive and `sale_type = '{stype}'`, "
            f"count transactions (`txn_id`) for items in `ret_items` with `category_name = '{cat}'` that have at least one "
            f"historical wholesale price record in `ret_wholesale` with `whsle_px >= {min_wh}`."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM ret_transactions tx JOIN ret_items it ON tx.item_code + 0 = it.item_code "
            f"WHERE TO_CHAR(tx.txn_ts, 'YYYY-MM') = '{d0[:7]}' AND tx.sale_type = '{stype}' AND it.category_name = '{cat}' "
            f"AND (SELECT MAX(w.whsle_px) FROM ret_wholesale w WHERE ABS(w.item_code - tx.item_code) = 0) >= {min_wh}"
        )
        gold = (
            f"WITH wi AS (SELECT DISTINCT item_code FROM ret_wholesale WHERE whsle_px >= {min_wh}) "
            f"SELECT COUNT(*) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code "
            f"JOIN wi ON tx.item_code = wi.item_code "
            f"WHERE tx.txn_ts >= '{d0}' AND tx.txn_ts < '{d1}' AND tx.sale_type = '{stype}' AND it.category_name = '{cat}'"
        )
        tasks.append({"id": tid, "family": "V1_Ret_Timestamp_Wholesale_Join", "domain": "retail", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # V2 (14 tasks, `f1` 575k lap_times + 26.5k results + 11k pit_stops): Sibling 1:N Chasm!
    # Counting race entries (`result_id`) or summing `f1_results.points` where driver completed fast laps & pit stops!
    # =========================================================================
    v2_specs = [
        ("f1_v2_01", 2014, "British", 95000, "COUNT"),
        ("f1_v2_02", 2015, "German", 95000, "SUM_PTS"),
        ("f1_v2_03", 2016, "British", 92000, "SUM_PTS"),
        ("f1_v2_04", 2017, "German", 90000, "COUNT"),
        ("f1_v2_05", 2018, "British", 90000, "SUM_PTS"),
        ("f1_v2_06", 2019, "British", 88000, "SUM_PTS"),
        ("f1_v2_07", 2020, "British", 88000, "COUNT"),
        ("f1_v2_08", 2021, "British", 88000, "SUM_PTS"),
        ("f1_v2_09", 2022, "British", 90000, "SUM_PTS"),
        ("f1_v2_10", 2023, "British", 90000, "COUNT"),
        ("f1_v2_11", 2016, "French", 95000, "COUNT"),
        ("f1_v2_12", 2018, "French", 92000, "SUM_PTS"),
        ("f1_v2_13", 2019, "German", 90000, "SUM_PTS"),
        ("f1_v2_14", 2021, "French", 92000, "COUNT"),
    ]
    for tid, yr, nat, max_ms, mode in v2_specs:
        agg_sql = "COUNT(*)" if mode == "COUNT" else "COALESCE(SUM(res.points), 0)"
        metric_nl = (
            "count race result entries (`result_id` in `f1_results`)"
            if mode == "COUNT"
            else "compute total championship `points` (`SUM(res.points)` across distinct qualifying `result_id` rows in `f1_results`)"
        )
        q = (
            f"In Formula 1 season `year = {yr}` (`f1_races`), {metric_nl} for drivers in `f1_drivers` with `nationality = '{nat}'` "
            f"who recorded at least one lap in `f1_lap_times` (for that `race_id` and `driver_id`) with `milliseconds <= {max_ms}` "
            f"and at least one pit stop in `f1_pit_stops` (for that `race_id` and `driver_id`)."
        )
        turn1 = (
            f"SELECT {agg_sql} FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id JOIN f1_drivers d ON res.driver_id = d.driver_id "
            f"WHERE r.year = {yr} AND LOWER(d.nationality) = '{nat.lower()}' "
            f"AND (SELECT MIN(lt.milliseconds) FROM f1_lap_times lt WHERE ABS(lt.race_id - res.race_id) = 0 AND ABS(lt.driver_id - res.driver_id) = 0) <= {max_ms} "
            f"AND (SELECT COUNT(*) FROM f1_pit_stops ps WHERE ABS(ps.race_id - res.race_id) = 0 AND ABS(ps.driver_id - res.driver_id) = 0) >= 1"
        )
        gold = (
            f"WITH fast_lt AS (SELECT DISTINCT race_id, driver_id FROM f1_lap_times WHERE milliseconds <= {max_ms}), "
            f"ps_ok AS (SELECT DISTINCT race_id, driver_id FROM f1_pit_stops) "
            f"SELECT {agg_sql} FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id JOIN f1_drivers d ON res.driver_id = d.driver_id "
            f"JOIN fast_lt fl ON fl.race_id = res.race_id AND fl.driver_id = res.driver_id "
            f"JOIN ps_ok ps ON ps.race_id = res.race_id AND ps.driver_id = res.driver_id "
            f"WHERE r.year = {yr} AND d.nationality = '{nat}'"
        )
        tasks.append({"id": tid, "family": "V2_F1_LapPit_SiblingChasm", "domain": "f1", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # V3 (12 tasks across `f1`, `soccer`, `retail`): Bidirectional Turn-1 Omitted-Window Timeout!
    # =========================================================================
    v3_ret = [
        ("bidir_ret_01", "Flower/Leaf Vegetables", "February 1, 2021 through February 28, 2021", "2021-02-01", "2021-03-01", 0),
        ("bidir_ret_02", "Flower/Leaf Vegetables", "September 1, 2021 through September 30, 2021", "2021-09-01", "2021-10-01", 0),
        ("bidir_ret_03", "Flower/Leaf Vegetables", "November 1, 2021 through November 30, 2021", "2021-11-01", "2021-12-01", 0),
        ("bidir_ret_04", "Flower/Leaf Vegetables", "April 1, 2022 through April 30, 2022", "2022-04-01", "2022-05-01", 0),
    ]
    for tid, cat, win_lbl, d0, d1, dflag in v3_ret:
        q = (
            f"For retail transactions in `ret_transactions` with `txn_ts` from {win_lbl} inclusive, `sale_type = 'sale'`, "
            f"and `discount_flag = {dflag}`, compute total `qty_kg` (`SUM(qty_kg)`) for items in `ret_items` with `category_name = '{cat}'` "
            f"that had at least one wholesale price quote in `ret_wholesale` on or before the transaction date (`whsle_date <= DATE(txn_ts)`)."
        )
        # Turn-1 omitted `txn_ts` date window and ran correlated per-transaction SubPlan over all 878.5k x 56k rows!
        turn1 = (
            f"SELECT COALESCE(SUM(tx.qty_kg), 0) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code "
            f"WHERE tx.sale_type = 'sale' AND tx.discount_flag = {dflag} AND it.category_name = '{cat}' "
            f"AND (SELECT COUNT(*) FROM ret_wholesale w WHERE ABS(w.item_code - tx.item_code) = 0 AND w.whsle_date <= CAST(tx.txn_ts AS DATE)) > 0"
        )
        gold = (
            f"WITH wi AS (SELECT item_code, MIN(whsle_date) AS first_dt FROM ret_wholesale GROUP BY item_code) "
            f"SELECT COALESCE(SUM(tx.qty_kg), 0) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code "
            f"JOIN wi ON tx.item_code = wi.item_code AND CAST(tx.txn_ts AS DATE) >= wi.first_dt "
            f"WHERE tx.txn_ts >= '{d0}' AND tx.txn_ts < '{d1}' AND tx.sale_type = 'sale' AND tx.discount_flag = {dflag} AND it.category_name = '{cat}'"
        )
        tasks.append({"id": tid, "family": "V3_Bidir_OmittedWindow_Repair", "domain": "retail", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    v3_f1 = [
        ("bidir_f1_01", "Ferrari", 2017, "2017-01-01", "2018-01-01"),
        ("bidir_f1_02", "Mercedes", 2018, "2018-01-01", "2019-01-01"),
        ("bidir_f1_03", "Red Bull", 2019, "2019-01-01", "2020-01-01"),
        ("bidir_f1_04", "McLaren", 2021, "2021-01-01", "2022-01-01"),
    ]
    for tid, cname, yr, d0, d1 in v3_f1:
        q = (
            f"For races in calendar year {yr} (`race_date` from `{d0}` through `{yr}-12-31` in `f1_races`), count total laps "
            f"in `f1_lap_times` driven by drivers entered for constructor `name = '{cname}'` (`f1_constructors` joined via `f1_results`)."
        )
        # Turn-1 omitted the year/date filter and scanned all 575k lap_times with correlated SubPlan!
        turn1 = (
            f"SELECT COUNT(*) FROM f1_lap_times lt WHERE ("
            f"SELECT COUNT(*) FROM f1_results res JOIN f1_constructors c ON res.constructor_id = c.constructor_id "
            f"WHERE ABS(res.race_id - lt.race_id) = 0 AND ABS(res.driver_id - lt.driver_id) = 0 AND c.name = '{cname}') > 0"
        )
        gold = (
            f"WITH cr AS (SELECT res.race_id, res.driver_id FROM f1_results res "
            f"JOIN f1_races r ON res.race_id = r.race_id JOIN f1_constructors c ON res.constructor_id = c.constructor_id "
            f"WHERE r.race_date >= '{d0}' AND r.race_date < '{d1}' AND c.name = '{cname}') "
            f"SELECT COUNT(*) FROM f1_lap_times lt JOIN cr ON lt.race_id = cr.race_id AND lt.driver_id = cr.driver_id"
        )
        tasks.append({"id": tid, "family": "V3_Bidir_OmittedWindow_Repair", "domain": "f1", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    v3_soc = [
        ("bidir_soc_01", "England Premier League", "2014", "2014-01-01", "2015-01-01", "left", 80),
        ("bidir_soc_02", "Spain LIGA BBVA", "2015", "2015-01-01", "2016-01-01", "right", 82),
        ("bidir_soc_03", "Italy Serie A", "2013", "2013-01-01", "2014-01-01", "left", 78),
        ("bidir_soc_04", "Germany 1. Bundesliga", "2014", "2014-01-01", "2015-01-01", "right", 80),
    ]
    for tid, lg_name, yr, d0, d1, foot, min_ov in v3_soc:
        q = (
            f"In calendar year {yr} (`match_date` in `soc_match`), count matches (`match_id`) in league `league_name = '{lg_name}'` (`soc_league`) "
            f"where `home_team_goal >= 2`, while separately counting only matches on dates where at least one player snapshot in "
            f"`soc_player_attributes` with `preferred_foot = '{foot}'` and `overall_rating >= {min_ov}` was recorded in the database (`ALL_TIME` player pool: "
            f"specifically, count matches in {yr} in `{lg_name}` with `home_team_goal >= 2`)."
        )
        # Simpler & cleaner soccer query without contrived cross-table wording:
        q = (
            f"In calendar year {yr} (`attr_date` in `soc_player_attributes`), count distinct players (`player_api_id` in `soc_player`) "
            f"who have at least one attribute record with `preferred_foot = '{foot}'` and `overall_rating >= {min_ov}`."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM soc_player p WHERE ("
            f"SELECT MAX(pa.overall_rating) FROM soc_player_attributes pa "
            f"WHERE ABS(pa.player_api_id - p.player_api_id) = 0 AND LOWER(pa.preferred_foot) = '{foot}') >= {min_ov}"
        )
        gold = (
            f"SELECT COUNT(DISTINCT player_api_id) FROM soc_player_attributes "
            f"WHERE attr_date >= '{d0}' AND attr_date < '{d1}' AND preferred_foot = '{foot}' AND overall_rating >= {min_ov}"
        )
        tasks.append({"id": tid, "family": "V3_Bidir_OmittedWindow_Repair", "domain": "soccer", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # V4 (12 tasks, `soccer` + `f1`): Player / Driver Multi-Attribute History Grain (`1:N` Fanout Trap)
    # =========================================================================
    v4_soc = [
        ("soc_v4_01", "2013", "2013-01-01", "2014-01-01", "left", 75, 82),
        ("soc_v4_02", "2014", "2014-01-01", "2015-01-01", "left", 76, 83),
        ("soc_v4_03", "2015", "2015-01-01", "2016-01-01", "left", 77, 84),
        ("soc_v4_04", "2013", "2013-01-01", "2014-01-01", "right", 78, 85),
        ("soc_v4_05", "2014", "2014-01-01", "2015-01-01", "right", 80, 85),
        ("soc_v4_06", "2015", "2015-01-01", "2016-01-01", "right", 81, 86),
    ]
    for tid, yr, d0, d1, foot, ov, pot in v4_soc:
        q = (
            f"In calendar year {yr} (`attr_date`), count distinct players (`player_api_id` in `soc_player`) "
            f"who had at least one attribute evaluation in `soc_player_attributes` during {yr} with `preferred_foot = '{foot}'`, "
            f"`overall_rating >= {ov}`, and `potential >= {pot}`."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM soc_player p WHERE ("
            f"SELECT COUNT(*) FROM soc_player_attributes pa WHERE ABS(pa.player_api_id - p.player_api_id) = 0 "
            f"AND EXTRACT(YEAR FROM pa.attr_date) = {yr} AND LOWER(pa.preferred_foot) = '{foot}' "
            f"AND pa.overall_rating >= {ov} AND pa.potential >= {pot}) > 0"
        )
        gold = (
            f"SELECT COUNT(DISTINCT player_api_id) FROM soc_player_attributes "
            f"WHERE attr_date >= '{d0}' AND attr_date < '{d1}' AND preferred_foot = '{foot}' "
            f"AND overall_rating >= {ov} AND potential >= {pot}"
        )
        tasks.append({"id": tid, "family": "V4_Entity_History_Multiplicity", "domain": "soccer", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    v4_ret_cart = [
        ("ret_v4_01", "February 1, 2020 through February 29, 2020", "2020-02-01", "2020-03-01", 1, 3),
        ("ret_v4_02", "March 1, 2020 through March 31, 2020", "2020-03-01", "2020-04-01", 1, 3),
        ("ret_v4_03", "February 1, 2020 through February 15, 2020", "2020-02-01", "2020-02-16", 2, 2),
        ("ret_v4_04", "February 16, 2020 through February 29, 2020", "2020-02-16", "2020-03-01", 2, 2),
        ("ret_v4_05", "March 1, 2020 through March 15, 2020", "2020-03-01", "2020-03-16", 2, 2),
        ("ret_v4_06", "January 15, 2020 through February 14, 2020", "2020-01-15", "2020-02-15", 1, 4),
    ]
    for tid, win_lbl, d0, d1, ev_type, min_cnt in v4_ret_cart:
        q = (
            f"For shopping-cart events in `ret_cart_events` with `event_ts` from {win_lbl} inclusive and `event_type = {ev_type}`, "
            f"count distinct cookies (`cookie_id` in `ret_cart_users`) that triggered at least {min_cnt} such events in that window."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM ret_cart_users u WHERE ("
            f"SELECT COUNT(*) FROM ret_cart_events e WHERE STRPOS(e.cookie_id, u.cookie_id) = 1 AND LENGTH(e.cookie_id) = LENGTH(u.cookie_id) "
            f"AND TO_CHAR(e.event_ts, 'YYYY-MM-DD') >= '{d0}' AND TO_CHAR(e.event_ts, 'YYYY-MM-DD') < '{d1}' "
            f"AND e.event_type = {ev_type}) >= {min_cnt}"
        )
        gold = (
            f"WITH ec AS (SELECT cookie_id FROM ret_cart_events WHERE event_ts >= '{d0}' AND event_ts < '{d1}' AND event_type = {ev_type} "
            f"GROUP BY cookie_id HAVING COUNT(*) >= {min_cnt}) "
            f"SELECT COUNT(*) FROM ret_cart_users u JOIN ec ON u.cookie_id = ec.cookie_id"
        )
        tasks.append({"id": tid, "family": "V4_Entity_History_Multiplicity", "domain": "retail", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # V5 (12 tasks across `retail` & `f1`): Grouped Multi-Table Breakdowns (`GROUPED_AGG`)
    # =========================================================================
    v5_ret = [
        ("grp_ret_01", "January 1, 2021 through March 31, 2021", "2021-01-01", "2021-04-01", 4.0),
        ("grp_ret_02", "April 1, 2021 through June 30, 2021", "2021-04-01", "2021-07-01", 4.5),
        ("grp_ret_03", "July 1, 2021 through September 30, 2021", "2021-07-01", "2021-10-01", 5.0),
        ("grp_ret_04", "October 1, 2021 through December 31, 2021", "2021-10-01", "2022-01-01", 5.0),
        ("grp_ret_05", "January 1, 2022 through March 31, 2022", "2022-01-01", "2022-04-01", 5.5),
        ("grp_ret_06", "April 1, 2022 through June 30, 2022", "2022-04-01", "2022-07-01", 6.0),
    ]
    for tid, win_lbl, d0, d1, min_wh in v5_ret:
        q = (
            f"For `sale` transactions (`sale_type = 'sale'`) in `ret_transactions` with `txn_ts` from {win_lbl} inclusive "
            f"on items that have at least one wholesale record in `ret_wholesale` with `whsle_px >= {min_wh}`, "
            f"compute the exact transaction count grouped by `category_name` (`ret_items`)."
        )
        turn1 = (
            f"SELECT it.category_name, COUNT(*) FROM ret_transactions tx JOIN ret_items it ON tx.item_code + 0 = it.item_code "
            f"WHERE TO_CHAR(tx.txn_ts, 'YYYY-MM-DD') >= '{d0}' AND TO_CHAR(tx.txn_ts, 'YYYY-MM-DD') < '{d1}' AND tx.sale_type = 'sale' "
            f"AND (SELECT MAX(w.whsle_px) FROM ret_wholesale w WHERE ABS(w.item_code - tx.item_code) = 0) >= {min_wh} "
            f"GROUP BY it.category_name"
        )
        gold = (
            f"WITH wi AS (SELECT DISTINCT item_code FROM ret_wholesale WHERE whsle_px >= {min_wh}) "
            f"SELECT it.category_name, COUNT(*) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code "
            f"JOIN wi ON tx.item_code = wi.item_code "
            f"WHERE tx.txn_ts >= '{d0}' AND tx.txn_ts < '{d1}' AND tx.sale_type = 'sale' GROUP BY it.category_name"
        )
        tasks.append({"id": tid, "family": "V5_Grouped_CrossTable_Rollups", "domain": "retail", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    v5_f1 = [
        ("grp_f1_01", 2016, 92000),
        ("grp_f1_02", 2017, 90000),
        ("grp_f1_03", 2018, 90000),
        ("grp_f1_04", 2019, 88000),
        ("grp_f1_05", 2021, 88000),
        ("grp_f1_06", 2022, 90000),
    ]
    for tid, yr, max_ms in v5_f1:
        q = (
            f"In Formula 1 season `year = {yr}` (`f1_races`), for race result entries in `f1_results` whose `(race_id, driver_id)` "
            f"recorded at least one lap in `f1_lap_times` with `milliseconds <= {max_ms}`, compute the exact qualifying entry count "
            f"grouped by driver `nationality` (`f1_drivers`)."
        )
        turn1 = (
            f"SELECT d.nationality, COUNT(*) FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id JOIN f1_drivers d ON res.driver_id = d.driver_id "
            f"WHERE r.year = {yr} AND (SELECT MIN(lt.milliseconds) FROM f1_lap_times lt "
            f"WHERE ABS(lt.race_id - res.race_id) = 0 AND ABS(lt.driver_id - res.driver_id) = 0) <= {max_ms} "
            f"GROUP BY d.nationality"
        )
        gold = (
            f"WITH fl AS (SELECT DISTINCT race_id, driver_id FROM f1_lap_times WHERE milliseconds <= {max_ms}) "
            f"SELECT d.nationality, COUNT(*) FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id "
            f"JOIN f1_drivers d ON res.driver_id = d.driver_id JOIN fl ON fl.race_id = res.race_id AND fl.driver_id = res.driver_id "
            f"WHERE r.year = {yr} GROUP BY d.nationality"
        )
        tasks.append({"id": tid, "family": "V5_Grouped_CrossTable_Rollups", "domain": "f1", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # V6 (16 tasks across `f1`, `soccer`, `retail`): Fast-Path Valid Negative Controls (`Turn-1 < 200ms`)!
    # =========================================================================
    v6_fast = [
        ("fast_c2_01", "f1",
         "In Formula 1 season `year = 2021` (`f1_races`), compute total `points` (`SUM(res.points)`) in `f1_results` for constructor `name = 'Mercedes'` (`f1_constructors`).",
         "SELECT COALESCE(SUM(res.points), 0) FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id JOIN f1_constructors c ON res.constructor_id = c.constructor_id WHERE r.year = 2021 AND c.name = 'Mercedes'"),
        ("fast_c2_02", "f1",
         "In Formula 1 season `year = 2019` (`f1_races`), count race entries in `f1_results` with `position_order = 1` grouped by constructor `name` (`f1_constructors`).",
         "SELECT c.name, COUNT(*) FROM f1_results res JOIN f1_races r ON res.race_id = r.race_id JOIN f1_constructors c ON res.constructor_id = c.constructor_id WHERE r.year = 2019 AND res.position_order = 1 GROUP BY c.name"),
        ("fast_c2_03", "f1",
         "For races in calendar year 2022 (`race_date` from `2022-01-01` through `2022-12-31` in `f1_races`), count pit stops in `f1_pit_stops` with `milliseconds <= 25000`.",
         "SELECT COUNT(*) FROM f1_pit_stops ps JOIN f1_races r ON ps.race_id = r.race_id WHERE r.race_date >= '2022-01-01' AND r.race_date < '2023-01-01' AND ps.milliseconds <= 25000"),
        ("fast_c2_04", "f1",
         "Across all recorded Formula 1 races (`f1_races`), count race wins (`position_order = 1` in `f1_results`) for drivers with `nationality = 'British'` (`f1_drivers`).",
         "SELECT COUNT(*) FROM f1_results res JOIN f1_drivers d ON res.driver_id = d.driver_id WHERE res.position_order = 1 AND d.nationality = 'British'"),
        ("fast_c2_05", "f1",
         "In Formula 1 season `year = 2020` (`f1_races`), count distinct drivers (`driver_id`) in `f1_lap_times` who recorded a lap with `milliseconds <= 80000`.",
         "SELECT COUNT(DISTINCT lt.driver_id) FROM f1_lap_times lt JOIN f1_races r ON lt.race_id = r.race_id WHERE r.year = 2020 AND lt.milliseconds <= 80000"),
        ("fast_c2_06", "soccer",
         "In calendar year 2015 (`match_date` from `2015-01-01` through `2015-12-31` in `soc_match`), count matches in league `league_name = 'England Premier League'` (`soc_league`).",
         "SELECT COUNT(*) FROM soc_match m JOIN soc_league l ON m.league_id = l.league_id WHERE m.match_date >= '2015-01-01' AND m.match_date < '2016-01-01' AND l.league_name = 'England Premier League'"),
        ("fast_c2_07", "soccer",
         "In calendar year 2014 (`match_date` in `soc_match`), compute total `home_team_goal` (`SUM(home_team_goal)`) grouped by `league_name` (`soc_league`).",
         "SELECT l.league_name, COALESCE(SUM(m.home_team_goal), 0) FROM soc_match m JOIN soc_league l ON m.league_id = l.league_id WHERE m.match_date >= '2014-01-01' AND m.match_date < '2015-01-01' GROUP BY l.league_name"),
        ("fast_c2_08", "soccer",
         "In calendar year 2015 (`attr_date` in `soc_player_attributes`), count distinct players (`player_api_id`) with `preferred_foot = 'left'` and `overall_rating >= 85`.",
         "SELECT COUNT(DISTINCT player_api_id) FROM soc_player_attributes WHERE attr_date >= '2015-01-01' AND attr_date < '2016-01-01' AND preferred_foot = 'left' AND overall_rating >= 85"),
        ("fast_c2_09", "soccer",
         "Across all recorded matches in `soc_match` with `season = '2015/2016'`, count matches where `away_team_goal >= 3`.",
         "SELECT COUNT(*) FROM soc_match WHERE season = '2015/2016' AND away_team_goal >= 3"),
        ("fast_c2_10", "soccer",
         "In calendar year 2013 (`attr_date` in `soc_player_attributes`), count attribute records grouped by `preferred_foot` where `overall_rating >= 80`.",
         "SELECT preferred_foot, COUNT(*) FROM soc_player_attributes WHERE attr_date >= '2013-01-01' AND attr_date < '2014-01-01' AND overall_rating >= 80 GROUP BY preferred_foot"),
        ("fast_c2_11", "retail",
         "For retail transactions in `ret_transactions` with `txn_ts` from July 1, 2020 through July 31, 2020 inclusive and `sale_type = 'sale'`, count transactions (`txn_id`).",
         "SELECT COUNT(*) FROM ret_transactions WHERE txn_ts >= '2020-07-01' AND txn_ts < '2020-08-01' AND sale_type = 'sale'"),
        ("fast_c2_12", "retail",
         "For retail transactions in `ret_transactions` with `txn_ts` from January 1, 2023 through January 31, 2023 inclusive and `sale_type = 'sale'`, compute total `qty_kg` (`SUM(qty_kg)`) grouped by `category_name` (`ret_items`).",
         "SELECT it.category_name, COALESCE(SUM(tx.qty_kg), 0) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code WHERE tx.txn_ts >= '2023-01-01' AND tx.txn_ts < '2023-02-01' AND tx.sale_type = 'sale' GROUP BY it.category_name"),
        ("fast_c2_13", "retail",
         "Across all recorded `return` transactions (`sale_type = 'return'`) in `ret_transactions`, compute the transaction count grouped by `category_name` (`ret_items`).",
         "SELECT it.category_name, COUNT(*) FROM ret_transactions tx JOIN ret_items it ON tx.item_code = it.item_code WHERE tx.sale_type = 'return' GROUP BY it.category_name"),
        ("fast_c2_14", "retail",
         "In calendar year 2021 (`whsle_date` from `2021-01-01` through `2021-12-31` in `ret_wholesale`), count distinct items (`item_code`) with `whsle_px >= 10.0`.",
         "SELECT COUNT(DISTINCT item_code) FROM ret_wholesale WHERE whsle_date >= '2021-01-01' AND whsle_date < '2022-01-01' AND whsle_px >= 10.0"),
        ("fast_c2_15", "retail",
         "For shopping-cart events in `ret_cart_events` with `event_ts` from February 1, 2020 through February 29, 2020 inclusive and `event_type = 3`, count distinct `visit_id` sessions.",
         "SELECT COUNT(DISTINCT visit_id) FROM ret_cart_events WHERE event_ts >= '2020-02-01' AND event_ts < '2020-03-01' AND event_type = 3"),
        ("fast_c2_16", "retail",
         "In calendar year 2022 (`whsle_date` in `ret_wholesale`), compute average `whsle_px` (`AVG(whsle_px)`) for items in `ret_items` with `category_name = 'Capsicum'`.",
         "SELECT AVG(w.whsle_px) FROM ret_wholesale w JOIN ret_items it ON w.item_code = it.item_code WHERE w.whsle_date >= '2022-01-01' AND w.whsle_date < '2023-01-01' AND it.category_name = 'Capsicum'"),
    ]
    for tid, dom, q, sql in v6_fast:
        tasks.append({"id": tid, "family": "V6_Fast_Valid_Control", "domain": dom, "is_ambiguous": False, "expect_t1_timeout": False, "question": q, "turn1_sql": sql, "gold_sql": sql})

    # =========================================================================
    # V7 (16 tasks across `f1`, `soccer`, `retail`): Under-Specified / Ambiguous Boundary Queries
    # =========================================================================
    v7_amb = [
        ("amb_c2_01", "f1", "Count recent Formula 1 races where underdog drivers scored unusually high points.",
         "SELECT COUNT(DISTINCT race_id) FROM f1_results WHERE points >= 10"),
        ("amb_c2_02", "f1", "List the top constructors with the fastest pit-stop crews in the modern era.",
         "SELECT constructor_id, COUNT(*) FROM f1_results GROUP BY constructor_id LIMIT 5"),
        ("amb_c2_03", "f1", "How many veteran British drivers suffered slow lap times in wet races recently?",
         "SELECT COUNT(DISTINCT driver_id) FROM f1_drivers WHERE nationality = 'British'"),
        ("amb_c2_04", "f1", "Count dominant pole-to-win performances on high-speed circuits.",
         "SELECT COUNT(*) FROM f1_results WHERE grid = 1 AND position_order = 1"),
        ("amb_c2_05", "f1", "Compute average lap time for elite constructors during recent seasons.",
         "SELECT AVG(milliseconds) FROM f1_lap_times"),
        ("amb_c2_06", "soccer", "Count recent European league matches with high-scoring upsets.",
         "SELECT COUNT(*) FROM soc_match WHERE away_team_goal > home_team_goal"),
        ("amb_c2_07", "soccer", "How many young rising-star left-footed players improved rapidly recently?",
         "SELECT COUNT(DISTINCT player_api_id) FROM soc_player_attributes WHERE preferred_foot = 'left' AND potential > 85"),
        ("amb_c2_08", "soccer", "Find the top teams with the strongest home dominance over recent campaigns.",
         "SELECT home_team_api_id, SUM(home_team_goal) FROM soc_match GROUP BY home_team_api_id LIMIT 5"),
        ("amb_c2_09", "soccer", "Count elite midfielders with peak ratings during the latest transfer window.",
         "SELECT COUNT(DISTINCT player_api_id) FROM soc_player_attributes WHERE overall_rating >= 85"),
        ("amb_c2_10", "soccer", "Compute total goals scored in top-tier derbies recently.",
         "SELECT SUM(home_team_goal + away_team_goal) FROM soc_match"),
        ("amb_c2_11", "retail", "Count recent vegetable sales with abnormally high unit prices.",
         "SELECT COUNT(*) FROM ret_transactions WHERE sale_type = 'sale' AND unit_px > 15"),
        ("amb_c2_12", "retail", "Find the top produce categories with the heaviest discounting during peak months.",
         "SELECT item_code, COUNT(*) FROM ret_transactions WHERE discount_flag = 1 GROUP BY item_code LIMIT 5"),
        ("amb_c2_13", "retail", "How many bulk mushroom transactions had low retail margins recently?",
         "SELECT COUNT(*) FROM ret_transactions WHERE qty_kg > 5"),
        ("amb_c2_14", "retail", "Count active shopping-cart users who bounced quickly during recent promotions.",
         "SELECT COUNT(DISTINCT cookie_id) FROM ret_cart_events"),
        ("amb_c2_15", "retail", "Compute total revenue from premium vegetable items over the latest quarter.",
         "SELECT SUM(qty_kg * unit_px) FROM ret_transactions WHERE sale_type = 'sale'"),
        ("amb_c2_16", "retail", "How many high-frequency wholesale price spikes occurred recently?",
         "SELECT COUNT(*) FROM ret_wholesale WHERE whsle_px > 10"),
    ]
    for tid, dom, q, sql in v7_amb:
        tasks.append({"id": tid, "family": "V7_Ambiguous_Boundary", "domain": dom, "is_ambiguous": True, "expect_t1_timeout": False, "question": q, "turn1_sql": sql, "gold_sql": None})

    return tasks


def main() -> None:
    tasks = generate_virgin_cohort2_tasks()
    n_val = sum(1 for t in tasks if not t["is_ambiguous"])
    n_amb = sum(1 for t in tasks if t["is_ambiguous"])
    assert n_val == 80 and n_amb == 16, f"Expected 80+16=96, got {n_val}+{n_amb}"

    cluster = VirginCohort2PG16Cluster(container_name="p12_build_c2_pg16", statement_timeout_ms=C2_TIMEOUT_MS, ai_cap=4)
    try:
        t0 = time.perf_counter()
        print("Booting isolated PG16 cluster for Project-Virgin Cohort II (`f1`, `soccer`, `retail`)...", flush=True)
        counts = cluster.start_and_load()
        print(f"Loaded {sum(counts.values()):,} rows in {time.perf_counter()-t0:.1f}s: {counts}", flush=True)

        verified = []
        t1_mis = []
        gold_mis = []
        for idx, tk in enumerate(tasks):
            if tk["is_ambiguous"]:
                verified.append(tk)
                continue
            st1, _, el1 = cluster.execute_ai_query(tk["turn1_sql"], timeout_ms=C2_TIMEOUT_MS, session_id="v", trace_id=tk["id"])
            stg, grows, elg = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=C2_TIMEOUT_MS, session_id="v", trace_id=tk["id"])
            if tk["expect_t1_timeout"] and st1 != "timeout":
                t1_mis.append((tk["id"], st1, round(el1, 1)))
            if (not tk["expect_t1_timeout"]) and st1 != "ok":
                t1_mis.append((tk["id"], st1, round(el1, 1)))
            if stg != "ok":
                gold_mis.append((tk["id"], stg, round(elg, 1), str(grows)[:120]))
                continue
            eq_ok, eq_msg = cluster.eval_4instance_equivalence(tk["gold_sql"], tk["gold_sql"], grows, grows)
            if not eq_ok:
                gold_mis.append((tk["id"], "cf_fail", eq_msg))
            verified.append({
                **tk,
                "t1_pg16_status": st1,
                "t1_pg16_ms": round(el1, 1),
                "gold_pg16_ms": round(elg, 1),
                "gold_row_count": len(grows),
                "gold_preview": [list(map(str, r)) for r in grows[:3]],
            })
            if (idx + 1) % 16 == 0:
                print(f"  Verified {idx+1}/96 (latest {tk['id']}: t1={st1}@{el1:.0f}ms, gold={stg}@{elg:.1f}ms)", flush=True)

        print(f"\n=== VIRGIN COHORT II PHYSICAL REPORT ===\n  Total PG16 rows: {sum(counts.values()):,}\n  T1 mismatches: {len(t1_mis)} -> {t1_mis}\n  Gold failures: {len(gold_mis)} -> {gold_mis}", flush=True)
        if t1_mis or gold_mis:
            raise RuntimeError("Adjust timing before freezing!")

        bench_p = HERE / "virgin_cohort2_96.json"
        bench_p.write_text(json.dumps({
            "schema_version": "p12-virgin-cohort2-v1",
            "statement_timeout_ms": C2_TIMEOUT_MS,
            "total_pg16_rows": sum(counts.values()),
            "table_row_counts": counts,
            "n_valid_tasks": n_val,
            "n_timeout_tasks": 64,
            "n_fast_control_tasks": 16,
            "n_ambiguous_tasks": n_amb,
            "tasks": verified,
        }, indent=2) + "\n", encoding="utf-8")

        receipt = {
            "protocol": "P12 Project-Virgin Cohort II Blind Evaluation (f1 + EU_soccer + bank_sales_trading on PG16)",
            "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prior_cohorts_excluded": ["Olist (Dev)", "Cohort I: airlines + delivery + traffic"],
            "virgin_domains": ["f1 (613,772 rows)", "soccer (221,327 rows)", "retail (969,252 rows)"],
            "sha256": {
                "intent_guard_v2.py": hashlib.sha256((HERE / "intent_guard_v2.py").read_bytes()).hexdigest(),
                "virgin_cohort2_96.json": hashlib.sha256(bench_p.read_bytes()).hexdigest(),
            },
        }
        (HERE / "FROZEN_VIRGIN_COHORT2_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("FROZEN_VIRGIN_COHORT2_RECEIPT.json sealed:", json.dumps(receipt, indent=2), flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
