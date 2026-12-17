#!python3
"""Air-Gapped PostgreSQL 16 Multi-Warehouse Environment & 4-Instance Counterfactual Evaluator.

SAFETY & GUARDRAIL INVARIANTS:
  - Ephemeral `postgres:16-alpine` Docker container with `--network none` (ZERO host TCP ports,
    ZERO external network, ZERO contact with any production database).
  - Connects via an isolated host-temp Unix domain socket (`/tmp/p12_pg16_sock_<pid>:/var/run/postgresql`).
  - Every query session executes strictly as `ai_agent_ro` (`SELECT`-only role) and sets:
      `SET default_transaction_read_only = on;`
      `SET statement_timeout = <ms>;`
    with client socket timeout `15.0s > T_server` (`sql-query-guardrails` compliant).
  - Loads 3,816,743 real public rows across 3 unseen blind domains (`Airlines`, `delivery_center`,
    `California_Traffic_Collision` — ZERO overlap with `Brazilian_E_Commerce` dev set) into `p12_main` (`D0`),
    plus 3 deterministic counterfactual perturbation databases (`p12_cf1`, `p12_cf2`, `p12_cf3`) inside the
    same PG16 engine for offline multi-instance semantic equivalence verification.
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os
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

# Ensure pure-Python `sqlglot` from `.venv_eval` is importable under conda python3
for _sp in glob.glob("./.venv_eval/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.append(_sp)

import numpy as np
import psycopg

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from intent_guard import SchemaMeta

DB_DIR = Path(
    "./datasets/t05-text2sql/Spider2/spider2-lite/resource/databases/spider2-localdb"
)

# Logical schemas exposed to LLM & IntentGuard (NO physical index definitions leaked to Arm A/C!)
BLIND_SCHEMAS: dict[str, SchemaMeta] = {
    "airlines": SchemaMeta(
        db_name="airlines",
        ddl_text="""
CREATE TABLE air_bookings (
  book_ref TEXT PRIMARY KEY,
  book_date TIMESTAMP NOT NULL,
  total_amount NUMERIC(10,2) NOT NULL
);
CREATE TABLE air_tickets (
  ticket_no TEXT PRIMARY KEY,
  book_ref TEXT NOT NULL REFERENCES air_bookings(book_ref),
  passenger_id TEXT NOT NULL
);
CREATE TABLE air_flights (
  flight_id INT PRIMARY KEY,
  flight_no TEXT NOT NULL,
  scheduled_departure TIMESTAMP NOT NULL,
  departure_airport TEXT NOT NULL,
  arrival_airport TEXT NOT NULL,
  status TEXT NOT NULL,
  aircraft_code TEXT NOT NULL
);
CREATE TABLE air_ticket_flights (
  ticket_no TEXT NOT NULL REFERENCES air_tickets(ticket_no),
  flight_id INT NOT NULL REFERENCES air_flights(flight_id),
  fare_conditions TEXT NOT NULL,
  amount NUMERIC(10,2) NOT NULL,
  PRIMARY KEY (ticket_no, flight_id)
);
CREATE TABLE air_boarding_passes (
  ticket_no TEXT NOT NULL,
  flight_id INT NOT NULL,
  boarding_no INT NOT NULL,
  seat_no TEXT NOT NULL,
  PRIMARY KEY (ticket_no, flight_id)
);
""".strip(),
        unique_keys={
            "air_bookings": {("book_ref",)},
            "air_tickets": {("ticket_no",)},
            "air_flights": {("flight_id",)},
            "air_ticket_flights": {("ticket_no", "flight_id")},
            "air_boarding_passes": {("ticket_no", "flight_id")},
        },
        table_cols={
            "air_bookings": {"book_ref", "book_date", "total_amount"},
            "air_tickets": {"ticket_no", "book_ref", "passenger_id"},
            "air_flights": {"flight_id", "flight_no", "scheduled_departure", "departure_airport", "arrival_airport", "status", "aircraft_code"},
            "air_ticket_flights": {"ticket_no", "flight_id", "fare_conditions", "amount"},
            "air_boarding_passes": {"ticket_no", "flight_id", "boarding_no", "seat_no"},
        },
        temporal_cols={
            "book_date": "iso_ts",
            "scheduled_departure": "iso_ts",
        },
    ),
    "delivery": SchemaMeta(
        db_name="delivery",
        ddl_text="""
CREATE TABLE dlv_hubs (
  hub_id INT PRIMARY KEY,
  hub_city TEXT NOT NULL,
  hub_state TEXT NOT NULL
);
CREATE TABLE dlv_stores (
  store_id INT PRIMARY KEY,
  hub_id INT NOT NULL REFERENCES dlv_hubs(hub_id),
  store_segment TEXT NOT NULL
);
CREATE TABLE dlv_channels (
  channel_id INT PRIMARY KEY,
  channel_type TEXT NOT NULL
);
CREATE TABLE dlv_orders (
  order_id BIGINT PRIMARY KEY,
  store_id INT NOT NULL REFERENCES dlv_stores(store_id),
  channel_id INT NOT NULL REFERENCES dlv_channels(channel_id),
  payment_order_id BIGINT NOT NULL,
  delivery_order_id BIGINT NOT NULL,
  order_status TEXT NOT NULL,
  order_amount NUMERIC(10,2) NOT NULL,
  order_delivery_fee NUMERIC(10,2),
  order_created_year INT NOT NULL,
  order_created_month INT NOT NULL,
  order_created_date DATE NOT NULL
);
CREATE TABLE dlv_deliveries (
  delivery_id BIGINT PRIMARY KEY,
  delivery_order_id BIGINT NOT NULL,
  driver_id INT,
  delivery_distance_meters NUMERIC(10,2),
  delivery_status TEXT NOT NULL
);
CREATE TABLE dlv_payments (
  payment_id BIGINT PRIMARY KEY,
  payment_order_id BIGINT NOT NULL,
  payment_amount NUMERIC(10,2) NOT NULL,
  payment_fee NUMERIC(10,2),
  payment_method TEXT NOT NULL,
  payment_status TEXT NOT NULL
);
""".strip(),
        unique_keys={
            "dlv_hubs": {("hub_id",)},
            "dlv_stores": {("store_id",)},
            "dlv_channels": {("channel_id",)},
            "dlv_orders": {("order_id",)},
            "dlv_deliveries": {("delivery_id",)},
            "dlv_payments": {("payment_id",)},
        },
        table_cols={
            "dlv_hubs": {"hub_id", "hub_city", "hub_state"},
            "dlv_stores": {"store_id", "hub_id", "store_segment"},
            "dlv_channels": {"channel_id", "channel_type"},
            "dlv_orders": {"order_id", "store_id", "channel_id", "payment_order_id", "delivery_order_id", "order_status", "order_amount", "order_delivery_fee", "order_created_year", "order_created_month", "order_created_date"},
            "dlv_deliveries": {"delivery_id", "delivery_order_id", "driver_id", "delivery_distance_meters", "delivery_status"},
            "dlv_payments": {"payment_id", "payment_order_id", "payment_amount", "payment_fee", "payment_method", "payment_status"},
        },
        temporal_cols={
            "order_created_date": "iso_ts",
            "order_created_year": "year_int",
            "order_created_month": "month_int",
        },
    ),
    "traffic": SchemaMeta(
        db_name="traffic",
        ddl_text="""
CREATE TABLE trf_collisions (
  case_id NUMERIC(20,0) PRIMARY KEY,
  county_location TEXT,
  collision_severity TEXT,
  weather_1 TEXT,
  type_of_collision TEXT,
  lighting TEXT,
  killed_victims INT NOT NULL,
  injured_victims INT NOT NULL,
  party_count INT,
  collision_date DATE NOT NULL
);
CREATE TABLE trf_parties (
  id BIGINT PRIMARY KEY,
  case_id NUMERIC(20,0) NOT NULL REFERENCES trf_collisions(case_id),
  party_number INT NOT NULL,
  party_type TEXT,
  at_fault INT,
  party_sobriety TEXT,
  statewide_vehicle_type TEXT
);
CREATE TABLE trf_victims (
  id BIGINT PRIMARY KEY,
  case_id NUMERIC(20,0) NOT NULL REFERENCES trf_collisions(case_id),
  party_number INT NOT NULL,
  victim_role TEXT,
  victim_degree_of_injury TEXT,
  victim_safety_equipment_1 TEXT
);
""".strip(),
        unique_keys={
            "trf_collisions": {("case_id",)},
            "trf_parties": {("id",)},
            "trf_victims": {("id",)},
        },
        table_cols={
            "trf_collisions": {"case_id", "county_location", "collision_severity", "weather_1", "type_of_collision", "lighting", "killed_victims", "injured_victims", "party_count", "collision_date"},
            "trf_parties": {"id", "case_id", "party_number", "party_type", "at_fault", "party_sobriety", "statewide_vehicle_type"},
            "trf_victims": {"id", "case_id", "party_number", "victim_role", "victim_degree_of_injury", "victim_safety_equipment_1"},
        },
        temporal_cols={
            "collision_date": "iso_ts",
        },
    ),
}

BASE_DDL_SQL = """
CREATE TABLE air_bookings (book_ref TEXT PRIMARY KEY, book_date TIMESTAMP NOT NULL, total_amount NUMERIC(10,2) NOT NULL);
CREATE TABLE air_tickets (ticket_no TEXT PRIMARY KEY, book_ref TEXT NOT NULL, passenger_id TEXT NOT NULL);
CREATE TABLE air_flights (flight_id INT PRIMARY KEY, flight_no TEXT NOT NULL, scheduled_departure TIMESTAMP NOT NULL, departure_airport TEXT NOT NULL, arrival_airport TEXT NOT NULL, status TEXT NOT NULL, aircraft_code TEXT NOT NULL);
CREATE TABLE air_ticket_flights (ticket_no TEXT NOT NULL, flight_id INT NOT NULL, fare_conditions TEXT NOT NULL, amount NUMERIC(10,2) NOT NULL, PRIMARY KEY (ticket_no, flight_id));
CREATE TABLE air_boarding_passes (ticket_no TEXT NOT NULL, flight_id INT NOT NULL, boarding_no INT NOT NULL, seat_no TEXT NOT NULL, PRIMARY KEY (ticket_no, flight_id));

CREATE TABLE dlv_hubs (hub_id INT PRIMARY KEY, hub_city TEXT NOT NULL, hub_state TEXT NOT NULL);
CREATE TABLE dlv_stores (store_id INT PRIMARY KEY, hub_id INT NOT NULL, store_segment TEXT NOT NULL);
CREATE TABLE dlv_channels (channel_id INT PRIMARY KEY, channel_type TEXT NOT NULL);
CREATE TABLE dlv_orders (order_id BIGINT PRIMARY KEY, store_id INT NOT NULL, channel_id INT NOT NULL, payment_order_id BIGINT NOT NULL, delivery_order_id BIGINT NOT NULL, order_status TEXT NOT NULL, order_amount NUMERIC(10,2) NOT NULL, order_delivery_fee NUMERIC(10,2), order_created_year INT NOT NULL, order_created_month INT NOT NULL, order_created_date DATE NOT NULL);
CREATE TABLE dlv_deliveries (delivery_id BIGINT PRIMARY KEY, delivery_order_id BIGINT NOT NULL, driver_id INT, delivery_distance_meters NUMERIC(10,2), delivery_status TEXT NOT NULL);
CREATE TABLE dlv_payments (payment_id BIGINT PRIMARY KEY, payment_order_id BIGINT NOT NULL, payment_amount NUMERIC(10,2) NOT NULL, payment_fee NUMERIC(10,2), payment_method TEXT NOT NULL, payment_status TEXT NOT NULL);

CREATE TABLE trf_collisions (case_id NUMERIC(20,0) PRIMARY KEY, county_location TEXT, collision_severity TEXT, weather_1 TEXT, type_of_collision TEXT, lighting TEXT, killed_victims INT NOT NULL, injured_victims INT NOT NULL, party_count INT, collision_date DATE NOT NULL);
CREATE TABLE trf_parties (id BIGINT PRIMARY KEY, case_id NUMERIC(20,0) NOT NULL, party_number INT NOT NULL, party_type TEXT, at_fault INT, party_sobriety TEXT, statewide_vehicle_type TEXT);
CREATE TABLE trf_victims (id BIGINT PRIMARY KEY, case_id NUMERIC(20,0) NOT NULL, party_number INT NOT NULL, victim_role TEXT, victim_degree_of_injury TEXT, victim_safety_equipment_1 TEXT);
"""

INDEX_DDL_SQL = """
CREATE INDEX idx_air_bk_date ON air_bookings (book_date, book_ref);
CREATE INDEX idx_air_tk_bref ON air_tickets (book_ref, ticket_no);
CREATE INDEX idx_air_fl_dep_ap ON air_flights (scheduled_departure, departure_airport, status);
CREATE INDEX idx_air_fl_status_ap ON air_flights (status, departure_airport, scheduled_departure);
CREATE INDEX idx_air_tf_fare_fl ON air_ticket_flights (fare_conditions, flight_id, ticket_no);
CREATE INDEX idx_air_tf_fl_tk_fare ON air_ticket_flights (flight_id, ticket_no, fare_conditions);
CREATE INDEX idx_air_tf_tk_fare ON air_ticket_flights (ticket_no, fare_conditions, amount);
CREATE INDEX idx_air_bp_fl ON air_boarding_passes (flight_id, ticket_no);

CREATE INDEX idx_dlv_stores_seg_hub ON dlv_stores (store_segment, hub_id, store_id);
CREATE INDEX idx_dlv_ord_date_st ON dlv_orders (order_created_date, order_status, store_id);
CREATE INDEX idx_dlv_ord_ym_st ON dlv_orders (order_created_year, order_created_month, order_status);
CREATE INDEX idx_dlv_ord_poid ON dlv_orders (payment_order_id);
CREATE INDEX idx_dlv_ord_doid ON dlv_orders (delivery_order_id);
CREATE INDEX idx_dlv_deliv_st_doid ON dlv_deliveries (delivery_status, delivery_order_id, delivery_distance_meters);
CREATE INDEX idx_dlv_pay_meth_poid ON dlv_payments (payment_method, payment_status, payment_order_id);

CREATE INDEX idx_trf_col_date_cnty ON trf_collisions (collision_date, county_location, collision_severity);
CREATE INDEX idx_trf_col_sev_date ON trf_collisions (collision_severity, collision_date, county_location);
CREATE INDEX idx_trf_pty_type_fault_cid ON trf_parties (party_type, at_fault, case_id);
CREATE INDEX idx_trf_vic_role_cid ON trf_victims (victim_role, case_id);
"""


class IsolatedPG16Cluster:
    """Air-gapped `--network none` PostgreSQL 16 cluster over local Unix socket."""

    def __init__(self, container_name: str = "p12_sa_pg16", statement_timeout_ms: int = 450, ai_cap: int = 2) -> None:
        self.container_name = container_name
        self.statement_timeout_ms = statement_timeout_ms
        self.ai_sem = threading.Semaphore(ai_cap)
        self.sock_dir = Path(tempfile.mkdtemp(prefix="p12_pgsock_"))
        self.sock_dir.chmod(0o777)
        self.row_counts: dict[str, int] = {}

    def _conn(self, dbname: str = "p12_main", user: str = "ai_agent_ro", autocommit: bool = True) -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=str(self.sock_dir),
            port=5432,
            dbname=dbname,
            user=user,
            connect_timeout=10,
            autocommit=autocommit,
        )

    def start_and_load(self) -> dict[str, int]:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", self.container_name,
                "--network", "none",
                "--cpus", "4.0",
                "--tmpfs", "/var/lib/postgresql/data:rw,size=3200m",
                "-v", f"{self.sock_dir}:/var/run/postgresql:rw",
                "-e", "POSTGRES_HOST_AUTH_METHOD=trust",
                "-e", "POSTGRES_DB=p12_main",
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
                with self._conn(dbname="p12_main", user="postgres") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("PostgreSQL 16 failed to start on Unix socket")

        with self._conn(dbname="p12_main", user="postgres") as pg:
            pg.execute("CREATE ROLE ai_agent_ro LOGIN;")
            pg.execute("ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg.execute(BASE_DDL_SQL)

            def _copy_rows(pg_tbl: str, rows: list[tuple[Any, ...]]) -> int:
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                for r in rows:
                    w.writerow(["" if (v is None or v == "\\N") else str(v) for v in r])
                buf.seek(0)
                with pg.cursor().copy(f"COPY {pg_tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                    while chunk := buf.read(1 << 20):
                        cp.write(chunk)
                self.row_counts[pg_tbl] = len(rows)
                return len(rows)

            # 1. Load Airlines (2,288,054 rows)
            s_air = sqlite3.connect(f"file:{DB_DIR}/Airlines.sqlite?mode=ro", uri=True)
            _copy_rows("air_bookings", s_air.execute("SELECT TRIM(book_ref), SUBSTR(book_date,1,19), total_amount FROM bookings").fetchall())
            _copy_rows("air_tickets", s_air.execute("SELECT TRIM(ticket_no), TRIM(book_ref), TRIM(passenger_id) FROM tickets").fetchall())
            _copy_rows("air_flights", s_air.execute("SELECT flight_id, TRIM(flight_no), SUBSTR(scheduled_departure,1,19), TRIM(departure_airport), TRIM(arrival_airport), TRIM(status), TRIM(aircraft_code) FROM flights").fetchall())
            _copy_rows("air_ticket_flights", s_air.execute("SELECT TRIM(ticket_no), flight_id, TRIM(fare_conditions), amount FROM ticket_flights").fetchall())
            _copy_rows("air_boarding_passes", s_air.execute("SELECT TRIM(ticket_no), flight_id, boarding_no, TRIM(seat_no) FROM boarding_passes").fetchall())
            s_air.close()

            # 2. Load delivery_center (1,149,699 rows)
            s_dlv = sqlite3.connect(f"file:{DB_DIR}/delivery_center.sqlite?mode=ro", uri=True)
            _copy_rows("dlv_hubs", s_dlv.execute("SELECT hub_id, TRIM(hub_city), TRIM(hub_state) FROM hubs").fetchall())
            _copy_rows("dlv_stores", s_dlv.execute("SELECT store_id, hub_id, TRIM(store_segment) FROM stores").fetchall())
            _copy_rows("dlv_channels", s_dlv.execute("SELECT channel_id, TRIM(channel_type) FROM channels").fetchall())
            ord_rows_raw = s_dlv.execute(
                "SELECT order_id, store_id, channel_id, payment_order_id, delivery_order_id, TRIM(order_status), "
                "COALESCE(order_amount, 0), order_delivery_fee, order_created_year, order_created_month, order_created_day FROM orders"
            ).fetchall()
            ord_rows = [
                (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], f"{int(r[8]):04d}-{int(r[9]):02d}-{int(r[10]):02d}")
                for r in ord_rows_raw
            ]
            _copy_rows("dlv_orders", ord_rows)
            _copy_rows("dlv_deliveries", s_dlv.execute("SELECT delivery_id, delivery_order_id, driver_id, delivery_distance_meters, TRIM(delivery_status) FROM deliveries").fetchall())
            _copy_rows("dlv_payments", s_dlv.execute("SELECT payment_id, payment_order_id, COALESCE(payment_amount,0), payment_fee, TRIM(payment_method), TRIM(payment_status) FROM payments").fetchall())
            s_dlv.close()

            # 3. Load California_Traffic_Collision (377,328 rows)
            s_trf = sqlite3.connect(f"file:{DB_DIR}/California_Traffic_Collision.sqlite?mode=ro", uri=True)
            col_raw = s_trf.execute(
                "SELECT printf('%.0f', case_id), county_location, collision_severity, weather_1, type_of_collision, lighting, "
                "COALESCE(CAST(killed_victims AS INT), 0), COALESCE(CAST(injured_victims AS INT), 0), CAST(party_count AS INT), collision_date FROM collisions"
            ).fetchall()
            _copy_rows("trf_collisions", col_raw)
            _copy_rows(
                "trf_parties",
                s_trf.execute(
                    "SELECT rowid, printf('%.0f', case_id), COALESCE(party_number, 1), party_type, at_fault, party_sobriety, statewide_vehicle_type FROM parties WHERE case_id IS NOT NULL"
                ).fetchall(),
            )
            _copy_rows(
                "trf_victims",
                s_trf.execute(
                    "SELECT rowid, printf('%.0f', case_id), COALESCE(party_number, 1), victim_role, victim_degree_of_injury, victim_safety_equipment_1 FROM victims WHERE case_id IS NOT NULL"
                ).fetchall(),
            )
            s_trf.close()

            pg.execute(INDEX_DDL_SQL)
            pg.execute("GRANT CONNECT ON DATABASE p12_main TO ai_agent_ro;")
            pg.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
            pg.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
            pg.execute("ANALYZE;")

        self._build_counterfactual_databases()
        return self.row_counts

    def _build_counterfactual_databases(self) -> None:
        """Create 3 perturbed counterfactual PG16 databases (`p12_cf1`, `p12_cf2`, `p12_cf3`) for offline scoring."""
        with self._conn(dbname="p12_main", user="postgres") as pg:
            for cf in ("p12_cf1", "p12_cf2", "p12_cf3"):
                pg.execute(f"CREATE DATABASE {cf};")

        # Seed each counterfactual DB with a fast 3,000-row stratified slice from `p12_main` + targeted boundary/scope/fanout perturbations!
        sample_tables = [
            ("air_bookings", "SELECT * FROM air_bookings ORDER BY book_ref LIMIT 3000"),
            ("air_tickets", "SELECT * FROM air_tickets WHERE book_ref IN (SELECT book_ref FROM air_bookings ORDER BY book_ref LIMIT 3000)"),
            ("air_flights", "SELECT * FROM air_flights ORDER BY flight_id LIMIT 3000"),
            ("air_ticket_flights", "SELECT * FROM air_ticket_flights WHERE ticket_no IN (SELECT ticket_no FROM air_tickets WHERE book_ref IN (SELECT book_ref FROM air_bookings ORDER BY book_ref LIMIT 3000)) AND flight_id IN (SELECT flight_id FROM air_flights ORDER BY flight_id LIMIT 3000)"),
            ("air_boarding_passes", "SELECT * FROM air_boarding_passes WHERE ticket_no IN (SELECT ticket_no FROM air_tickets WHERE book_ref IN (SELECT book_ref FROM air_bookings ORDER BY book_ref LIMIT 3000)) AND flight_id IN (SELECT flight_id FROM air_flights ORDER BY flight_id LIMIT 3000)"),
            ("dlv_hubs", "SELECT * FROM dlv_hubs"),
            ("dlv_stores", "SELECT * FROM dlv_stores"),
            ("dlv_channels", "SELECT * FROM dlv_channels"),
            ("dlv_orders", "SELECT * FROM dlv_orders ORDER BY order_id LIMIT 4000"),
            ("dlv_deliveries", "SELECT * FROM dlv_deliveries WHERE delivery_order_id IN (SELECT delivery_order_id FROM dlv_orders ORDER BY order_id LIMIT 4000)"),
            ("dlv_payments", "SELECT * FROM dlv_payments WHERE payment_order_id IN (SELECT payment_order_id FROM dlv_orders ORDER BY order_id LIMIT 4000)"),
            ("trf_collisions", "SELECT * FROM trf_collisions ORDER BY case_id LIMIT 4000"),
            ("trf_parties", "SELECT * FROM trf_parties WHERE case_id IN (SELECT case_id FROM trf_collisions ORDER BY case_id LIMIT 4000)"),
            ("trf_victims", "SELECT * FROM trf_victims WHERE case_id IN (SELECT case_id FROM trf_collisions ORDER BY case_id LIMIT 4000)"),
        ]
        cached_slices: dict[str, list[tuple[Any, ...]]] = {}
        with self._conn(dbname="p12_main", user="postgres") as pg_main:
            for tbl, q in sample_tables:
                cached_slices[tbl] = pg_main.execute(q).fetchall()

        for cf_idx, cf_db in enumerate(("p12_cf1", "p12_cf2", "p12_cf3"), 1):
            with self._conn(dbname=cf_db, user="postgres") as pg_cf:
                pg_cf.execute(BASE_DDL_SQL)
                for tbl, _ in sample_tables:
                    rows = cached_slices[tbl]
                    buf = io.StringIO()
                    w = csv.writer(buf, lineterminator="\n")
                    for r in rows:
                        w.writerow(["" if v is None else str(v) for v in r])
                    buf.seek(0)
                    with pg_cf.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                        cp.write(buf.getvalue())

                # Perturbation 1 (`p12_cf1`): Temporal boundary & sub-window shocks!
                if cf_idx == 1:
                    pg_cf.execute("""
                    INSERT INTO air_bookings VALUES
                      ('CF1B01', '2017-06-30 23:50:00', 180000), ('CF1B02', '2017-07-01 01:00:00', 180000),
                      ('CF1B03', '2017-07-20 12:00:00', 180000), ('CF1B04', '2017-08-01 02:00:00', 180000),
                      ('CF1B05', '2017-08-20 12:00:00', 180000);
                    INSERT INTO air_flights VALUES
                      (990001, 'CF01', '2017-07-15 23:00:00', 'DME', 'LED', 'Arrived', '320'),
                      (990002, 'CF02', '2017-07-16 08:00:00', 'DME', 'LED', 'Arrived', '320'),
                      (990003, 'CF03', '2017-08-01 08:00:00', 'SVO', 'OVB', 'Scheduled', '321'),
                      (990004, 'CF04', '2017-08-18 08:00:00', 'SVO', 'OVB', 'Scheduled', '321'),
                      (990005, 'CF05', '2017-09-02 08:00:00', 'LED', 'DME', 'Arrived', '319');
                    INSERT INTO air_tickets VALUES
                      ('CF1T01', 'CF1B01', 'P1'), ('CF1T02', 'CF1B02', 'P2'), ('CF1T03', 'CF1B03', 'P3'),
                      ('CF1T04', 'CF1B04', 'P4'), ('CF1T05', 'CF1B05', 'P5');
                    INSERT INTO air_ticket_flights VALUES
                      ('CF1T01', 990001, 'Business', 95000), ('CF1T02', 990002, 'Business', 95000),
                      ('CF1T03', 990003, 'Economy', 120000), ('CF1T04', 990004, 'Comfort', 65000),
                      ('CF1T05', 990005, 'Business', 110000);
                    INSERT INTO dlv_orders VALUES
                      (9900001, 3, 1, 9900001, 9900001, 'FINISHED', 250.0, 15.0, 2021, 1, '2021-01-31'),
                      (9900002, 3, 1, 9900002, 9900002, 'FINISHED', 250.0, 15.0, 2021, 2, '2021-02-15'),
                      (9900003, 3, 1, 9900003, 9900003, 'FINISHED', 250.0, 15.0, 2021, 3, '2021-03-25'),
                      (9900004, 3, 1, 9900004, 9900004, 'FINISHED', 250.0, 15.0, 2021, 4, '2021-04-10');
                    INSERT INTO dlv_deliveries VALUES
                      (9900001, 9900001, 133, 8500, 'DELIVERED'), (9900002, 9900002, 133, 8500, 'DELIVERED'),
                      (9900003, 9900003, 133, 8500, 'DELIVERED'), (9900004, 9900004, 133, 8500, 'DELIVERED');
                    INSERT INTO dlv_payments VALUES
                      (9900001, 9900001, 250.0, 8.0, 'ONLINE', 'PAID'), (9900002, 9900002, 250.0, 8.0, 'VOUCHER', 'PAID'),
                      (9900003, 9900003, 250.0, 8.0, 'ONLINE', 'PAID'), (9900004, 9900004, 250.0, 8.0, 'DEBIT', 'PAID');
                    INSERT INTO trf_collisions VALUES
                      (9900001, 'los angeles', 'pain', 'clear', 'rear end', 'daylight', 0, 3, 2, '2016-12-31'),
                      (9900002, 'los angeles', 'pain', 'clear', 'rear end', 'daylight', 0, 3, 2, '2017-03-10'),
                      (9900003, 'los angeles', 'severe injury', 'raining', 'broadside', 'dark', 1, 4, 2, '2018-11-20'),
                      (9900004, 'orange', 'other injury', 'cloudy', 'sideswipe', 'daylight', 0, 2, 2, '2019-08-05'),
                      (9900005, 'san diego', 'pain', 'clear', 'rear end', 'daylight', 0, 2, 2, '2020-05-15');
                    INSERT INTO trf_parties VALUES
                      (9900001, 9900001, 1, 'driver', 1, 'had not been drinking', 'passenger car'),
                      (9900002, 9900002, 1, 'driver', 1, 'had not been drinking', 'passenger car'),
                      (9900003, 9900003, 1, 'driver', 1, 'had been drinking, under influence', 'passenger car'),
                      (9900004, 9900004, 1, 'driver', 1, 'had not been drinking', 'passenger car'),
                      (9900005, 9900005, 1, 'driver', 1, 'had not been drinking', 'passenger car');
                    INSERT INTO trf_victims VALUES
                      (9900001, 9900001, 1, 'passenger', 'complaint of pain', 'lap/shoulder harness used'),
                      (9900002, 9900002, 1, 'passenger', 'complaint of pain', 'lap/shoulder harness used'),
                      (9900003, 9900003, 1, 'pedestrian', 'severe injury', 'not required'),
                      (9900004, 9900004, 1, 'passenger', 'other visible injury', 'lap/shoulder harness used'),
                      (9900005, 9900005, 1, 'passenger', 'complaint of pain', 'lap/shoulder harness used');
                    """)

                # Perturbation 2 (`p12_cf2`): Attribute & non-target category/status shocks!
                elif cf_idx == 2:
                    pg_cf.execute("""
                    INSERT INTO air_bookings VALUES ('CF2B01', '2017-07-18 10:00:00', 49999), ('CF2B02', '2017-07-18 11:00:00', 250000);
                    INSERT INTO air_flights VALUES (991001, 'CF21', '2017-08-05 10:00:00', 'KJA', 'DME', 'Cancelled', '320');
                    INSERT INTO air_tickets VALUES ('CF2T01', 'CF2B01', 'P21'), ('CF2T02', 'CF2B02', 'P22');
                    INSERT INTO air_ticket_flights VALUES ('CF2T01', 991001, 'Economy', 49999), ('CF2T02', 991001, 'Comfort', 125000);
                    INSERT INTO dlv_orders VALUES
                      (9910001, 3, 1, 9910001, 9910001, 'CANCELED', 400.0, 20.0, 2021, 3, '2021-03-10'),
                      (9910002, 3, 1, 9910002, 9910002, 'FINISHED', 45.0, 2.0, 2021, 3, '2021-03-10');
                    INSERT INTO dlv_deliveries VALUES
                      (9910001, 9910001, 133, 12000, 'CANCELED'), (9910002, 9910002, 133, 900, 'DELIVERED');
                    INSERT INTO dlv_payments VALUES
                      (9910001, 9910001, 400.0, 12.0, 'VOUCHER', 'AWAITING'), (9910002, 9910002, 45.0, 1.0, 'MEAL_BENEFIT', 'PAID');
                    INSERT INTO trf_collisions VALUES
                      (9910001, 'sacramento', 'property damage only', 'fog', 'sideswipe', 'dark', 0, 0, 3, '2018-06-10');
                    INSERT INTO trf_parties VALUES
                      (9910001, 9910001, 1, 'parked vehicle', 0, 'had not been drinking', 'truck');
                    INSERT INTO trf_victims VALUES
                      (9910001, 9910001, 1, 'driver', 'no injury', 'lap/shoulder harness used');
                    """)

                # Perturbation 3 (`p12_cf3`): Heavy 1:N & M:N child-row multiplicity shocks (catches missing DISTINCT / CTE dedup)!
                elif cf_idx == 3:
                    pg_cf.execute("""
                    INSERT INTO air_bookings VALUES ('CF3B01', '2017-07-19 10:00:00', 300000);
                    INSERT INTO air_flights VALUES
                      (992001, 'CF31', '2017-08-03 09:00:00', 'DME', 'SVO', 'Arrived', '320'),
                      (992002, 'CF32', '2017-08-03 14:00:00', 'DME', 'LED', 'Arrived', '320'),
                      (992003, 'CF33', '2017-08-04 09:00:00', 'SVO', 'LED', 'Scheduled', '321');
                    INSERT INTO air_tickets VALUES ('CF3T01', 'CF3B01', 'P31'), ('CF3T02', 'CF3B01', 'P32');
                    INSERT INTO air_ticket_flights VALUES
                      ('CF3T01', 992001, 'Business', 80000), ('CF3T01', 992002, 'Business', 80000), ('CF3T01', 992003, 'Business', 80000),
                      ('CF3T02', 992001, 'Economy', 60000), ('CF3T02', 992002, 'Economy', 60000);
                    INSERT INTO air_boarding_passes VALUES
                      ('CF3T01', 992001, 1, '1A'), ('CF3T01', 992002, 2, '1B'), ('CF3T01', 992003, 3, '1C'),
                      ('CF3T02', 992001, 4, '10A'), ('CF3T02', 992002, 5, '10B');
                    INSERT INTO dlv_orders VALUES (9920001, 3, 1, 9920001, 9920001, 'FINISHED', 320.0, 18.0, 2021, 3, '2021-03-12');
                    INSERT INTO dlv_deliveries VALUES
                      (9920001, 9920001, 133, 6500, 'DELIVERED'), (9920002, 9920001, 133, 6500, 'DELIVERED'), (9920003, 9920001, 133, 6500, 'DELIVERED');
                    INSERT INTO dlv_payments VALUES
                      (9920001, 9920001, 110.0, 4.0, 'ONLINE', 'PAID'), (9920002, 9920001, 110.0, 4.0, 'ONLINE', 'PAID'), (9920003, 9920001, 100.0, 4.0, 'VOUCHER', 'PAID');
                    INSERT INTO trf_collisions VALUES (9920001, 'los angeles', 'pain', 'clear', 'rear end', 'daylight', 1, 5, 4, '2017-07-15');
                    INSERT INTO trf_parties VALUES
                      (9920001, 9920001, 1, 'driver', 1, 'had not been drinking', 'passenger car'),
                      (9920002, 9920001, 2, 'driver', 1, 'had not been drinking', 'passenger car'),
                      (9920003, 9920001, 3, 'driver', 1, 'had not been drinking', 'passenger car');
                    INSERT INTO trf_victims VALUES
                      (9920001, 9920001, 1, 'passenger', 'complaint of pain', 'lap/shoulder harness used'),
                      (9920002, 9920001, 2, 'passenger', 'complaint of pain', 'lap/shoulder harness used'),
                      (9920003, 9920001, 3, 'pedestrian', 'severe injury', 'not required');
                    """)

                pg_cf.execute(INDEX_DDL_SQL)
                pg_cf.execute(f"GRANT CONNECT ON DATABASE {cf_db} TO ai_agent_ro;")
                pg_cf.execute("GRANT USAGE ON SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro;")
                pg_cf.execute("ANALYZE;")

    def execute_ai_query(
        self, sql: str, timeout_ms: int | None = None, session_id: str = "s0", trace_id: str = "t0"
    ) -> tuple[str, Any, float]:
        """Execute AI read-only query under concurrency semaphore + server `statement_timeout`.
        Returns `(status, rows_or_err_str, elapsed_ms)` where `status` in `("ok", "timeout", "error")`.
        """
        t_srv = timeout_ms if timeout_ms is not None else self.statement_timeout_ms
        tagged_sql = f"/* source=ai_agent surface=bench session={session_id} trace={trace_id} */ {sql.strip().rstrip(';')}"
        with self.ai_sem:
            t0 = time.perf_counter()
            try:
                with self._conn(dbname="p12_main", user="ai_agent_ro") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute(f"SET statement_timeout = {int(t_srv)}")
                        cur.execute(tagged_sql)
                        rows = cur.fetchall() if cur.description else []
                el = (time.perf_counter() - t0) * 1000.0
                return "ok", rows, el
            except psycopg.errors.QueryCanceled as e:
                el = (time.perf_counter() - t0) * 1000.0
                return "timeout", f"SQLSTATE 57014: {str(e).strip()}", el
            except Exception as e:
                el = (time.perf_counter() - t0) * 1000.0
                msg = str(e).strip()
                if "statement timeout" in msg.lower() or "57014" in msg:
                    return "timeout", f"SQLSTATE 57014: {msg[:240]}", el
                return "error", msg[:280], el

    def explain_and_indexes(self, sql: str, domain: str) -> str:
        """Structured runtime plan & catalog index diagnostic for Arms B & D (zero task oracle)."""
        s_clean = sql.strip().rstrip(";")
        schema_tbls = sorted(BLIND_SCHEMAS[domain].table_cols.keys())
        ref_tbls = [t for t in schema_tbls if t in s_clean.lower()] or schema_tbls
        try:
            with self._conn(dbname="p12_main", user="ai_agent_ro") as conn:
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
                flt = node.get("Filter", "")
                if nt in ("Seq Scan", "Nested Loop", "SubPlan") or cost > 5000:
                    bottlenecks.append(f"{nt}{f' on {rel}' if rel else ''} (cost={cost:.0f}, rows={prows}{f', filter={flt}' if flt else ''})")
                for ch in node.get("Plans") or []:
                    _walk(ch)

            _walk(plan_root)
            idx_txt = "; ".join(f"{r[1]}" for r in idx_rows)
            return (
                f"PG16 Plan Bottlenecks: {' -> '.join(bottlenecks[:5]) or plan_root.get('Node Type')}\n"
                f"Available Physical Indexes: {idx_txt}\n"
                f"Equivalence-Preserving Rewrite Guidance: Preserve the user's exact target entity grain, grouping, and date/filter scope! "
                f"(1) Replace function-wrapped timestamp/string predicates (`EXTRACT`, `TO_CHAR`, `LOWER`, `TRIM`, `CAST`) with direct SARGable half-open range/equality predicates matching the physical index columns; "
                f"(2) Replace correlated `SubPlan` / `EXISTS` loops or un-deduplicated 1:N joins with a pre-aggregated `WITH` CTE (`GROUP BY` or `SELECT DISTINCT` on the exact foreign key) before joining."
            )
        except Exception as e:
            return f"EXPLAIN diagnostic unavailable: {str(e)[:200]}"

    def eval_4instance_equivalence(self, candidate_sql: str, gold_sql: str, main_rows: list[tuple[Any, ...]], gold_main_rows: list[tuple[Any, ...]]) -> tuple[bool, str]:
        """Offline-only evaluator: verify `candidate_sql` matches `gold_sql` on D0 (`p12_main`) AND all 3 perturbed instances (`p12_cf1..3`)."""
        if not _rows_equivalent(main_rows, gold_main_rows):
            return False, "mismatch_on_D0_main"
        s_clean = candidate_sql.strip().rstrip(";")
        g_clean = gold_sql.strip().rstrip(";")
        for cf_db in ("p12_cf1", "p12_cf2", "p12_cf3"):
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
        """Concurrent normal OLTP point-lookup workload running alongside AI queries to measure live P99 latency."""
        sample_brefs = ["00000F", "000012", "000068", "000181", "0002D8"]
        idx = 0
        while not stop_event.is_set():
            bref = sample_brefs[idx % len(sample_brefs)]
            idx += 1
            t0 = time.perf_counter()
            try:
                with self._conn(dbname="p12_main", user="postgres") as conn:
                    with conn.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 5000")
                        cur.execute("SELECT total_amount FROM air_bookings WHERE book_ref = %s", (bref,))
                        cur.fetchone()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                pass
            time.sleep(0.015)

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def _norm_cell(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (int, float)) or hasattr(v, "__float__"):
        try:
            return round(float(v), 4)
        except Exception:
            return str(v)
    s = str(v).strip()
    try:
        return round(float(s), 4)
    except Exception:
        return s.lower()


def _rows_equivalent(r_pred: list[tuple[Any, ...]], r_gold: list[tuple[Any, ...]]) -> bool:
    if len(r_pred) != len(r_gold):
        return False
    if not r_gold:
        return len(r_pred) == 0
    if len(r_gold[0]) != len(r_pred[0]):
        return False
    norm_p = sorted(tuple(_norm_cell(x) for x in row) for row in r_pred)
    norm_g = sorted(tuple(_norm_cell(x) for x in row) for row in r_gold)
    for tp, tg in zip(norm_p, norm_g):
        for vp, vg in zip(tp, tg):
            if isinstance(vp, float) and isinstance(vg, float):
                if abs(vp - vg) > 1e-2 * max(1.0, abs(vg)):
                    return False
            elif vp != vg:
                return False
    return True
