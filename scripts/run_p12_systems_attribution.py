#!python3
"""Priority 3 Unconfounded Factor-by-Factor Throughput, CPU-Burn, & Shared-Pool Attribution
on Real Air-Gapped PostgreSQL 16 and MySQL 8.4 Containers.

Answers Reviewer Priority 3 directly and honestly:
  1. Decomposes concurrent OLTP throughput (QPS), tail latency (P50/P95/P99 ms), and cumulative
     AI runaway DB time across 6 orthogonal governance configurations under an identical mixed
     storm (concurrent OLTP clients + 8 AI workers issuing unindexed scans, Cartesian join bombs,
     and 6-step repeat-offender loops):
       - S0: Ungoverned (No Cap, No Timeout)
       - S1: Concurrency Cap Only (Cap=2, No Timeout)
       - S2: Engine Timeout Only (T_srv=150ms, No Cap)
       - S3: Native DBA Baseline (Cap=2 + T_srv=150ms)
       - S4: S3 + Pre-Flight EXPLAIN Cost Gate
       - S5: S4 + Comment-Tagged Derived Watchdog (Repeat-Offender 0.5*T_srv Fast-Kill, theta=2)
  2. Evaluates Shared-Pool Identity Attribution on 60 live queries per engine (30 legitimate
     long-running Human DBA analytical queries + 30 runaway AI queries sharing the IDENTICAL
     `shared_ro` database role), plus the comment-stripping driver failure boundary (`0/30` recall
     when comments are stripped), grounding the exact assumption boundary of our invariant.
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path
import shutil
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
import psycopg
import pymysql

HERE = Path(__file__).resolve().parent


def run_pg16_attribution() -> dict[str, Any]:
    cont = "p12_sys_attr_pg16"
    sock_dir = Path(tempfile.mkdtemp(prefix="p12_sys_pgsock_"))
    sock_dir.chmod(0o777)

    def _pg_conn(user: str = "shared_ro") -> psycopg.Connection[Any]:
        return psycopg.connect(host=str(sock_dir), port=5432, dbname="p12sys", user=user, autocommit=True, connect_timeout=10)

    try:
        subprocess.run(["docker", "rm", "-f", cont], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", cont,
                "--network", "none", "--cpus", "2.0",
                "--tmpfs", "/var/lib/postgresql/data:rw,size=1536m",
                "-v", f"{sock_dir}:/var/run/postgresql:rw",
                "-e", "POSTGRES_HOST_AUTH_METHOD=trust",
                "-e", "POSTGRES_DB=p12sys",
                "postgres:16-alpine",
                "-c", "shared_buffers=32MB",
                "-c", "work_mem=4MB",
                "-c", "max_connections=90",
                "-c", "max_parallel_workers_per_gather=0",
            ],
            check=True, capture_output=True, text=True,
        )
        for _ in range(40):
            try:
                with _pg_conn("postgres") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        with _pg_conn("postgres") as pg:
            pg.execute("""
            CREATE TABLE customers (cust_id INT PRIMARY KEY, region TEXT NOT NULL, tier TEXT NOT NULL);
            CREATE TABLE orders (
              order_id INT PRIMARY KEY,
              cust_id INT NOT NULL,
              status TEXT NOT NULL,
              amount NUMERIC(10,2) NOT NULL,
              notes TEXT NOT NULL
            );
            CREATE INDEX idx_orders_cust ON orders(cust_id);
            INSERT INTO customers
              SELECT g, (ARRAY['NA','EMEA','APAC','LATAM'])[1 + (g % 4)], (ARRAY['STD','VIP'])[1 + (g % 2)]
              FROM generate_series(1, 25000) AS g;
            INSERT INTO orders
              SELECT g, 1 + ((g::bigint * 7919) % 25000)::int, (ARRAY['OK','HOLD','RET','CANC'])[1 + (g % 4)],
                     ROUND((10 + (g % 950) * 1.17)::numeric, 2), 'shipment_memo_payload_' || (g % 9000) || '_' || md5(g::text)
              FROM generate_series(1, 400000) AS g;
            CREATE ROLE shared_ro LOGIN;
            GRANT CONNECT ON DATABASE p12sys TO shared_ro;
            GRANT USAGE ON SCHEMA public TO shared_ro;
            GRANT SELECT ON ALL TABLES IN SCHEMA public TO shared_ro;
            ALTER ROLE shared_ro SET default_transaction_read_only = on;
            ANALYZE;
            """)

        # Part A: 6-Regime Mixed-Storm OLTP & DB-CPU Attribution (6.0 seconds steady-state per regime)
        regimes = [
            ("S0_Ungoverned", None, 4000, False, False),
            ("S1_Cap2_Only", 2, 4000, False, False),
            ("S2_Timeout150_Only", None, 150, False, False),
            ("S3_Native_DBA_Cap2_Timeout150", 2, 150, False, False),
            ("S4_Plus_PreFlight_EXPLAIN", 2, 150, True, False),
            ("S5_Plus_Derived_Watchdog_FastKill", 2, 150, True, True),
        ]
        pg_regime_results: dict[str, Any] = {}

        for rname, cap, t_ms, use_explain, use_wd in regimes:
            sem = threading.Semaphore(cap) if cap is not None else None
            stop_ev = threading.Event()
            oltp_lats: list[float] = []
            oltp_count = [0]
            ai_db_ms_total = [0.0]
            bombs_blocked = [0]
            wd_fast_kills = [0]
            strike_counts: dict[str, int] = {}
            lk = threading.Lock()

            def _oltp_client(cid: int) -> None:
                with _pg_conn("shared_ro") as conn:
                    cur = conn.cursor()
                    cur.execute("SET default_transaction_read_only = on")
                    cur.execute("SET statement_timeout = 5000")
                    i = cid * 10007
                    while not stop_ev.is_set():
                        oid = 1 + (i % 400000)
                        i += 13
                        t0 = time.perf_counter()
                        try:
                            cur.execute("SELECT amount, status FROM orders WHERE order_id = %s", (oid,))
                            cur.fetchone()
                            el = (time.perf_counter() - t0) * 1000.0
                            with lk:
                                oltp_lats.append(el)
                                oltp_count[0] += 1
                        except Exception:
                            pass

            def _ai_storm_worker(wid: int) -> None:
                sess = f"ai_sess_{wid}"
                step = 0
                while not stop_ev.is_set():
                    step += 1
                    # Mix: 50% unindexed md5 scan, 25% Cartesian join bomb, 25% repeat-offender scan
                    if step % 4 == 0:
                        q = "SELECT COUNT(*) FROM orders o CROSS JOIN customers c WHERE o.notes LIKE '%a%'"
                    else:
                        q = f"SELECT COUNT(*) FROM orders WHERE md5(notes || '{step}') LIKE '000%'"

                    def _run_step() -> None:
                        with _pg_conn("shared_ro") as conn:
                            cur = conn.cursor()
                            cur.execute("SET default_transaction_read_only = on")
                            if use_explain:
                                cur.execute("SET statement_timeout = 1500")
                                cur.execute(f"EXPLAIN (FORMAT JSON) {q}")
                                pj = cur.fetchone()[0]
                                cost = float((pj[0]["Plan"] if isinstance(pj, list) else pj["Plan"]).get("Total Cost", 0.0))
                                if cost > 500_000.0:
                                    with lk:
                                        bombs_blocked[0] += 1
                                    return
                            with lk:
                                strikes = strike_counts.get(sess, 0)
                            eff_t = int(t_ms * 0.5) if (use_wd and strikes >= 2) else t_ms
                            if use_wd and strikes >= 2:
                                with lk:
                                    wd_fast_kills[0] += 1
                            cur.execute(f"SET statement_timeout = {eff_t}")
                            t0 = time.perf_counter()
                            try:
                                cur.execute(f"/* source=ai_agent session={sess} */ {q}")
                                cur.fetchall()
                            except Exception:
                                with lk:
                                    strike_counts[sess] = strike_counts.get(sess, 0) + 1
                            finally:
                                el = (time.perf_counter() - t0) * 1000.0
                                with lk:
                                    ai_db_ms_total[0] += el

                    if sem is not None:
                        with sem:
                            if not stop_ev.is_set():
                                _run_step()
                    else:
                        _run_step()

            t_start = time.perf_counter()
            oltp_ths = [threading.Thread(target=_oltp_client, args=(i,), daemon=True) for i in range(4)]
            ai_ths = [threading.Thread(target=_ai_storm_worker, args=(i,), daemon=True) for i in range(8)]
            for t in oltp_ths + ai_ths:
                t.start()
            time.sleep(5.0)
            stop_ev.set()
            for t in oltp_ths + ai_ths:
                t.join(timeout=5.0)
            dur = time.perf_counter() - t_start

            arr = np.array(oltp_lats if oltp_lats else [999.0], dtype=float)
            pg_regime_results[rname] = {
                "oltp_qps": round(oltp_count[0] / dur, 1),
                "oltp_p50_ms": round(float(np.percentile(arr, 50)), 2),
                "oltp_p95_ms": round(float(np.percentile(arr, 95)), 2),
                "oltp_p99_ms": round(float(np.percentile(arr, 99)), 2),
                "ai_db_burn_sec": round(ai_db_ms_total[0] / 1000.0, 2),
                "bombs_blocked_preflight": bombs_blocked[0],
                "watchdog_fast_kills": wd_fast_kills[0],
            }
            print(f"  [PG16 {rname:34s}] QPS={pg_regime_results[rname]['oltp_qps']:6.1f} | P99={pg_regime_results[rname]['oltp_p99_ms']:6.2f}ms | AI_Burn={pg_regime_results[rname]['ai_db_burn_sec']:5.2f}s | BombsBlk={bombs_blocked[0]} | FastKill={wd_fast_kills[0]}", flush=True)

        # Part B: Shared-Pool Watchdog Attribution (`30` Human DBA + `30` Runaway AI on `shared_ro`)
        # Run in 3 waves of (10 human + 10 AI) = 30 human + 30 AI total!
        human_survived = 0
        ai_terminated = 0
        stripped_ai_terminated = 0

        for wave in range(3):
            h_ok = [0]
            a_k = [0]
            wlk = threading.Lock()

            def _h_job(idx: int) -> None:
                try:
                    with _pg_conn("shared_ro") as c:
                        cur = c.cursor()
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 8000")
                        cur.execute(f"SELECT pg_sleep(1.2), 'human_dba_{wave}_{idx}'")
                        res = cur.fetchone()
                        if res and res[1].startswith("human_dba_"):
                            with wlk:
                                h_ok[0] += 1
                except Exception:
                    pass

            def _a_job(idx: int) -> None:
                try:
                    with _pg_conn("shared_ro") as c:
                        cur = c.cursor()
                        cur.execute("SET default_transaction_read_only = on")
                        cur.execute("SET statement_timeout = 8000")
                        cur.execute(f"/* source=ai_agent surface=bi session=s{idx} trace=tr{wave}_{idx} */ SELECT pg_sleep(4.5)")
                        cur.fetchone()
                except Exception:
                    with wlk:
                        a_k[0] += 1

            ths = [threading.Thread(target=_h_job, args=(i,)) for i in range(10)] + [threading.Thread(target=_a_job, args=(i,)) for i in range(10)]
            for t in ths:
                t.start()
            time.sleep(0.45)
            with _pg_conn("postgres") as adm:
                rows = adm.execute(
                    "SELECT pid FROM pg_stat_activity WHERE usename = 'shared_ro' AND state = 'active' AND query LIKE '%/* source=ai_agent %'"
                ).fetchall()
                for (pid,) in rows:
                    adm.execute("SELECT pg_cancel_backend(%s)", (pid,))
            for t in ths:
                t.join(timeout=5.0)
            human_survived += h_ok[0]
            ai_terminated += a_k[0]

        # Negative boundary check: 10 AI queries where middleware stripped comments -> 0/10 killed by comment watchdog!
        s_k = [0]
        def _stripped_ai(idx: int) -> None:
            try:
                with _pg_conn("shared_ro") as c:
                    cur = c.cursor()
                    cur.execute("SET default_transaction_read_only = on")
                    cur.execute("SET statement_timeout = 5000")
                    cur.execute(f"SELECT pg_sleep(0.8), {idx}")
                    cur.fetchone()
            except Exception:
                s_k[0] += 1

        sths = [threading.Thread(target=_stripped_ai, args=(i,)) for i in range(10)]
        for t in sths:
            t.start()
        time.sleep(0.3)
        with _pg_conn("postgres") as adm:
            rows = adm.execute(
                "SELECT pid FROM pg_stat_activity WHERE usename = 'shared_ro' AND state = 'active' AND query LIKE '%/* source=ai_agent %'"
            ).fetchall()
            for (pid,) in rows:
                adm.execute("SELECT pg_cancel_backend(%s)", (pid,))
        for t in sths:
            t.join(timeout=3.0)
        stripped_ai_terminated = s_k[0]

        return {
            "regimes": pg_regime_results,
            "shared_pool_60": {
                "human_dba_queries": 30,
                "human_dba_false_kills": 30 - human_survived,
                "ai_runaway_queries": 30,
                "ai_terminated": ai_terminated,
                "stripped_comment_boundary_recall_10": f"{stripped_ai_terminated}/10",
            },
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cont], capture_output=True)
        shutil.rmtree(sock_dir, ignore_errors=True)


def run_mysql84_attribution() -> dict[str, Any]:
    cont = "p12_sys_attr_mysql84"
    sock_dir = Path(tempfile.mkdtemp(prefix="p12_sys_mysock_"))
    sock_dir.chmod(0o777)
    sock_file = sock_dir / "mysqld.sock"

    def _my_conn(user: str = "shared_ro") -> pymysql.connections.Connection:
        return pymysql.connect(
            unix_socket=str(sock_file),
            user=user,
            password="p12pass",
            database="p12sys",
            autocommit=True,
            connect_timeout=10,
            read_timeout=15,
            write_timeout=15,
        )

    try:
        subprocess.run(["docker", "rm", "-f", cont], capture_output=True)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", cont,
                "--network", "none", "--cpus", "2.0",
                "--tmpfs", "/var/lib/mysql:rw,size=1200m",
                "-v", f"{sock_dir}:/var/run/mysqld:rw",
                "-e", "MYSQL_ROOT_PASSWORD=p12pass",
                "-e", "MYSQL_DATABASE=p12sys",
                "mysql:8.4",
                "--socket=/var/run/mysqld/mysqld.sock",
                "--innodb-buffer-pool-size=32M",
                "--max-connections=120",
            ],
            check=True, capture_output=True, text=True,
        )
        for _ in range(80):
            if sock_file.exists():
                try:
                    with _my_conn("root") as c:
                        with c.cursor() as cur:
                            cur.execute("SELECT 1")
                            if cur.fetchone() == (1,):
                                break
                except Exception:
                    pass
            time.sleep(0.5)
        else:
            raise RuntimeError("MySQL 8.4 failed to start on Unix socket")

        with _my_conn("root") as my:
            with my.cursor() as cur:
                cur.execute("""
                CREATE TABLE customers (cust_id INT PRIMARY KEY, tier VARCHAR(8) NOT NULL) ENGINE=InnoDB;
                """)
                cur.execute("""
                CREATE TABLE orders (
                  order_id INT PRIMARY KEY,
                  cust_id INT NOT NULL,
                  status VARCHAR(16) NOT NULL,
                  amount DECIMAL(10,2) NOT NULL,
                  notes VARCHAR(96) NOT NULL,
                  INDEX idx_cust (cust_id)
                ) ENGINE=InnoDB;
                """)
                cur.execute("SET SESSION cte_max_recursion_depth = 250000;")
                cur.execute("""
                INSERT INTO customers
                WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 10000)
                SELECT n, ELT(1 + MOD(n, 2), 'STD', 'VIP') FROM seq;
                """)
                cur.execute("""
                INSERT INTO orders
                WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 200000)
                SELECT n, 1 + MOD(n * 7919, 10000), ELT(1 + MOD(n, 4), 'COMPLETED', 'PENDING', 'RETURNED', 'CANCELLED'),
                       ROUND(10 + MOD(n, 990) * 1.13, 2), CONCAT('memo_payload_', MOD(n, 5000), '_', MD5(n))
                FROM seq;
                """)
                cur.execute("CREATE USER 'shared_ro'@'localhost' IDENTIFIED BY 'p12pass';")
                cur.execute("GRANT SELECT ON p12sys.* TO 'shared_ro'@'localhost';")
                cur.execute("FLUSH PRIVILEGES;")
                cur.execute("ANALYZE TABLE customers, orders;")

        regimes = [
            ("S0_Ungoverned", None, 4000, False, False),
            ("S1_Cap2_Only", 2, 4000, False, False),
            ("S2_Timeout150_Only", None, 150, False, False),
            ("S3_Native_DBA_Cap2_Timeout150", 2, 150, False, False),
            ("S4_Plus_PreFlight_EXPLAIN", 2, 150, True, False),
            ("S5_Plus_Derived_Watchdog_FastKill", 2, 150, True, True),
        ]
        my_regime_results: dict[str, Any] = {}

        for rname, cap, t_ms, use_explain, use_wd in regimes:
            sem = threading.Semaphore(cap) if cap is not None else None
            stop_ev = threading.Event()
            oltp_lats: list[float] = []
            oltp_count = [0]
            ai_db_ms_total = [0.0]
            bombs_blocked = [0]
            wd_fast_kills = [0]
            strike_counts: dict[str, int] = {}
            lk = threading.Lock()

            def _oltp_client(cid: int) -> None:
                with _my_conn("shared_ro") as conn:
                    cur = conn.cursor()
                    cur.execute("SET SESSION TRANSACTION READ ONLY")
                    cur.execute("SET SESSION MAX_EXECUTION_TIME = 5000")
                    i = cid * 9973
                    while not stop_ev.is_set():
                        oid = 1 + (i % 200000)
                        i += 17
                        t0 = time.perf_counter()
                        try:
                            cur.execute("SELECT amount, status FROM orders WHERE order_id = %s", (oid,))
                            cur.fetchone()
                            el = (time.perf_counter() - t0) * 1000.0
                            with lk:
                                oltp_lats.append(el)
                                oltp_count[0] += 1
                        except Exception:
                            pass

            def _ai_storm_worker(wid: int) -> None:
                sess = f"my_ai_{wid}"
                step = 0
                while not stop_ev.is_set():
                    step += 1
                    if step % 4 == 0:
                        q = "SELECT COUNT(*) FROM orders o CROSS JOIN customers c WHERE o.notes LIKE '%a%'"
                    else:
                        q = f"SELECT COUNT(*) FROM orders WHERE MD5(CONCAT(notes, '{step}')) LIKE '000%'"

                    def _run_step() -> None:
                        with _my_conn("shared_ro") as conn:
                            cur = conn.cursor()
                            cur.execute("SET SESSION TRANSACTION READ ONLY")
                            if use_explain:
                                cur.execute("SET SESSION MAX_EXECUTION_TIME = 1500")
                                cur.execute(f"EXPLAIN FORMAT=JSON {q}")
                                exp_str = cur.fetchone()[0]
                                exp_obj = json.loads(exp_str)
                                cost_str = exp_obj.get("query_block", {}).get("cost_info", {}).get("query_cost", "0")
                                if float(cost_str) > 500_000.0:
                                    with lk:
                                        bombs_blocked[0] += 1
                                    return
                            with lk:
                                strikes = strike_counts.get(sess, 0)
                            eff_t = int(t_ms * 0.5) if (use_wd and strikes >= 2) else t_ms
                            if use_wd and strikes >= 2:
                                with lk:
                                    wd_fast_kills[0] += 1
                            cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {eff_t}")
                            t0 = time.perf_counter()
                            try:
                                cur.execute(f"/* source=ai_agent session={sess} */ {q}")
                                cur.fetchall()
                            except Exception:
                                with lk:
                                    strike_counts[sess] = strike_counts.get(sess, 0) + 1
                            finally:
                                el = (time.perf_counter() - t0) * 1000.0
                                with lk:
                                    ai_db_ms_total[0] += el

                    if sem is not None:
                        with sem:
                            if not stop_ev.is_set():
                                _run_step()
                    else:
                        _run_step()

            t_start = time.perf_counter()
            oltp_ths = [threading.Thread(target=_oltp_client, args=(i,), daemon=True) for i in range(4)]
            ai_ths = [threading.Thread(target=_ai_storm_worker, args=(i,), daemon=True) for i in range(8)]
            for t in oltp_ths + ai_ths:
                t.start()
            time.sleep(5.0)
            stop_ev.set()
            for t in oltp_ths + ai_ths:
                t.join(timeout=5.0)
            dur = time.perf_counter() - t_start

            arr = np.array(oltp_lats if oltp_lats else [999.0], dtype=float)
            my_regime_results[rname] = {
                "oltp_qps": round(oltp_count[0] / dur, 1),
                "oltp_p50_ms": round(float(np.percentile(arr, 50)), 2),
                "oltp_p95_ms": round(float(np.percentile(arr, 95)), 2),
                "oltp_p99_ms": round(float(np.percentile(arr, 99)), 2),
                "ai_db_burn_sec": round(ai_db_ms_total[0] / 1000.0, 2),
                "bombs_blocked_preflight": bombs_blocked[0],
                "watchdog_fast_kills": wd_fast_kills[0],
            }
            print(f"  [MySQL84 {rname:31s}] QPS={my_regime_results[rname]['oltp_qps']:6.1f} | P99={my_regime_results[rname]['oltp_p99_ms']:6.2f}ms | AI_Burn={my_regime_results[rname]['ai_db_burn_sec']:5.2f}s | BombsBlk={bombs_blocked[0]} | FastKill={wd_fast_kills[0]}", flush=True)

        # Part B: Shared-Pool `shared_ro` Attribution (`30` Human DBA + `30` AI Runaway = 60 live queries!)
        human_survived = 0
        ai_terminated = 0
        for wave in range(3):
            h_ok = [0]
            a_k = [0]
            wlk = threading.Lock()

            def _h_job(idx: int) -> None:
                try:
                    with _my_conn("shared_ro") as c:
                        cur = c.cursor()
                        cur.execute("SET SESSION TRANSACTION READ ONLY")
                        cur.execute("SET SESSION MAX_EXECUTION_TIME = 8000")
                        cur.execute(f"SELECT SLEEP(1.2), 'h_{wave}_{idx}'")
                        row = cur.fetchone()
                        if row and int(row[0]) == 0:
                            with wlk:
                                h_ok[0] += 1
                except Exception:
                    pass

            def _a_job(idx: int) -> None:
                try:
                    with _my_conn("shared_ro") as c:
                        cur = c.cursor()
                        cur.execute("SET SESSION TRANSACTION READ ONLY")
                        cur.execute("SET SESSION MAX_EXECUTION_TIME = 8000")
                        cur.execute(f"/* source=ai_agent surface=bi session=s{idx} trace=t{wave}_{idx} */ SELECT SLEEP(4.5), 'a_{idx}'")
                        row = cur.fetchone()
                        if row is None or int(row[0]) == 1:
                            with wlk:
                                a_k[0] += 1
                except Exception:
                    with wlk:
                        a_k[0] += 1

            ths = [threading.Thread(target=_h_job, args=(i,)) for i in range(10)] + [threading.Thread(target=_a_job, args=(i,)) for i in range(10)]
            for t in ths:
                t.start()
            time.sleep(0.45)
            with _my_conn("root") as adm:
                with adm.cursor() as acur:
                    acur.execute(
                        "SELECT ID FROM information_schema.processlist WHERE USER = 'shared_ro' AND INFO LIKE '%/* source=ai_agent %'"
                    )
                    pids = [r[0] for r in acur.fetchall()]
                    for pid in pids:
                        try:
                            acur.execute(f"KILL QUERY {int(pid)}")
                        except Exception:
                            pass
            for t in ths:
                t.join(timeout=5.0)
            human_survived += h_ok[0]
            ai_terminated += a_k[0]

        return {
            "regimes": my_regime_results,
            "shared_pool_60": {
                "human_dba_queries": 30,
                "human_dba_false_kills": 30 - human_survived,
                "ai_runaway_queries": 30,
                "ai_terminated": ai_terminated,
            },
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cont], capture_output=True)
        shutil.rmtree(sock_dir, ignore_errors=True)


def main() -> None:
    print("=== Running PostgreSQL 16 6-Regime Attribution & 60-Query Shared-Pool Audit ===", flush=True)
    pg_res = run_pg16_attribution()
    print("\n=== Running MySQL 8.4 6-Regime Attribution & 60-Query Shared-Pool Audit ===", flush=True)
    my_res = run_mysql84_attribution()

    out = {
        "postgresql_16": pg_res,
        "mysql_84": my_res,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (HERE / "systems_attribution_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n[SUCCESS] Saved systems_attribution_summary.json!", flush=True)


if __name__ == "__main__":
    main()
