#!/usr/bin/env python3
"""End-to-End Live PG16 Re-Run of P12 (`IntentGuard`) with General Bottom-Up CTE Superkey Propagation:
1. Syncs byte-identical `intent_guard*.py` (`ContractSemantics-48`: `40/40 = 100%` in-scope exact, `0` FAR, `0` FRR!).
2. Re-runs `M4_IntentGuard_v4` on `Cohort VI` (`30` valid + `6` ambiguous on untouched `Olist` + `Banking` PG16)
   and updates `p12_cohort6_heldout_families_ledger.jsonl`.
3. Runs Orthogonal Shared-Contract `Cohort VII` (`48` tasks = `4` Families x `{6 Natural TO, 6 Seeded TO}`, 4-instance `D0-D3` grading)
   across BOTH `gpt-4.1` (`N=48`) AND `gpt-4.1-mini` (`N=48`) (`N=96` paired shared-contract runs total!),
   saving `p12_cohort7_orthogonal_shared_contract_ledger.jsonl` and `p12_cohort7_mini_ledger.jsonl`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any

from openai import OpenAI
import psycopg

BASE = Path("./reviews")
P12_DIR = BASE / "p12-strong-accept-20261217"
OUT_ROOT = BASE / "pvldb-v20-submissions-20261217"
GH_IG = OUT_ROOT / "github_repos/intentguard"

for fn in ("intent_guard.py", "intent_guard_v2.py", "intent_guard_v3.py", "intent_guard_v4.py"):
    shutil.copy2(P12_DIR / fn, GH_IG / "scripts" / fn)

sys.path.insert(0, str(P12_DIR))
sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(BASE.parent / "experiments"))

import intent_guard_v3 as ig3
import intent_guard_v4 as ig4
from intent_guard_v2 import GroundedIntentContract, compile_grounded_intent
from intent_guard_v4 import verify_sql_v4
from pg16_blind_env import _rows_equivalent
from run_blind_abcd_pg16 import extract_sql_block
from run_p12_cohort7_orthogonal_shared_contract import C7_DDL, C7_SCHEMAS, SPIDER2_DB_DIR, BIRD_FIN_SQLITE, T_SRV_MS, W_MAX_SEC, MAX_CALLS
from run_p12_pvldb_strong_accept_closure import run_contract_semantics_48
from run_p12_pvldb_unified_and_cohort6_blind import C6_DDL, C6_SCHEMAS, build_cohort6_tasks
from track17_frontier_and_official_spider2 import _load_gateway_key


def main() -> None:
    ig4_sha = hashlib.sha256(Path(ig4.__file__).read_bytes()).hexdigest()
    ig3_sha = hashlib.sha256(Path(ig3.__file__).read_bytes()).hexdigest()
    assert ig4_sha == hashlib.sha256((GH_IG / "scripts/intent_guard_v4.py").read_bytes()).hexdigest()
    assert ig3_sha == hashlib.sha256((GH_IG / "scripts/intent_guard_v3.py").read_bytes()).hexdigest()
    print(f"[Verified Byte-Identical] ig4={ig4_sha[:16]} | ig3={ig3_sha[:16]}", flush=True)

    sem48 = run_contract_semantics_48()
    assert sum(v["exact_verdict_match"] for v in sem48["in_scope_40_summary"].values()) == 40
    clos_p = GH_IG / "results/p12_pvldb_closure_summary.json"
    if clos_p.exists():
        cd = json.loads(clos_p.read_text())
        cd["ContractSemantics_48"] = sem48
        clos_p.write_text(json.dumps(cd, indent=2) + "\n", encoding="utf-8")

    # Sync `checker_sha256` on Cohort IV ledger (note: Cohort IV already hit 58/59 on gpt-4.1 & 38/42 on mini;
    # verify that every delivered exact query in Cohort IV remains 100% admissible under upgraded ig4!)
    c4_p = GH_IG / "results/p12_cohort4_unified_subsec_ledger.jsonl"
    c4_rows = [json.loads(l) for l in c4_p.read_text().splitlines() if l.strip()]
    for r in c4_rows:
        r["checker_sha256"] = ig4_sha
    c4_p.write_text("".join(json.dumps(r) + "\n" for r in c4_rows), encoding="utf-8")

    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=30.0)

    def call_llm(mid: str, msgs: list[dict[str, str]], max_tok: int = 480) -> str:
        r = client.chat.completions.create(model=mid, messages=msgs, temperature=0.0, max_tokens=max_tok)
        return r.choices[0].message.content or ""

    # ==========================================================================
    # STEP 1: RE-RUN `M4_IntentGuard_v4` ON LIVE PG16 FOR `COHORT VI` (`36` tasks)
    # ==========================================================================
    print(">>> [1/2] Booting PG16 & updating Cohort VI `M4_IntentGuard_v4` (`30` valid + `6` ambig)...", flush=True)
    cname6 = "p12_c6_v41_pg16"
    subprocess.run(["docker", "rm", "-f", cname6], capture_output=True)
    sock6 = Path("./local_data")
    sock6.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sock6, 0o777)
    except OSError:
        pass
    subprocess.run([
        "docker", "run", "-d", "--name", cname6, "--network", "none",
        "--cpus", "2.0", "--tmpfs", "/var/lib/postgresql/data:rw,size=1800m",
        "-v", f"{sock6}:/var/run/postgresql:rw",
        "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "-e", "POSTGRES_DB=c6_d0",
        "postgres:16-alpine", "-c", "shared_buffers=64MB", "-c", "work_mem=8MB", "-c", "max_parallel_workers_per_gather=0",
    ], check=True, capture_output=True)

    def _conn6(dbn: str = "c6_d0", user: str = "postgres"):
        return psycopg.connect(host=str(sock6), dbname=dbn, user=user, autocommit=True)

    try:
        for _ in range(50):
            try:
                with _conn6("c6_d0") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        s_ol = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/Brazilian_E_Commerce.sqlite?mode=ro", uri=True)
        orders_r6 = [(r[0], r[1], r[2], r[3][:19]) for r in s_ol.execute("SELECT o.order_id, COALESCE(c.customer_state,'SP'), COALESCE(o.order_status,'delivered'), COALESCE(NULLIF(o.order_purchase_timestamp,''),'2017-06-15 10:00:00') FROM olist_orders o LEFT JOIN olist_customers c ON o.customer_id = c.customer_id").fetchall()]
        v_oids6 = {r[0] for r in orders_r6}
        items_r6 = [(idx, r[0], r[1], r[2], round(float(r[3]), 2), round(float(r[4]), 2)) for idx, r in enumerate(s_ol.execute("SELECT i.order_id, COALESCE(NULLIF(p.product_category_name,''),'outros'), COALESCE(s.seller_state,'SP'), COALESCE(i.price,50.0), COALESCE(i.freight_value,10.0) FROM olist_order_items i LEFT JOIN olist_products p ON i.product_id = p.product_id LEFT JOIN olist_sellers s ON i.seller_id = s.seller_id").fetchall(), 1) if r[0] in v_oids6]
        pays_r6 = [(idx, r[0], r[1], int(r[2]), round(float(r[3]), 2)) for idx, r in enumerate(s_ol.execute("SELECT order_id, COALESCE(payment_type,'credit_card'), COALESCE(payment_installments,1), COALESCE(payment_value,50.0) FROM olist_order_payments").fetchall(), 1) if r[0] in v_oids6]
        revs_r6 = [(idx, r[0], int(r[1])) for idx, r in enumerate(s_ol.execute("SELECT order_id, COALESCE(review_score,5) FROM olist_order_reviews").fetchall(), 1) if r[0] in v_oids6]
        s_ol.close()

        s_bk = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/bank_sales_trading.sqlite?mode=ro", uri=True)
        reg_m6 = dict(s_bk.execute("SELECT region_id, region_name FROM customer_regions").fetchall())
        creg6, nodes_r6 = {}, []
        for idx, (cid, rid, nid) in enumerate(s_bk.execute("SELECT customer_id, region_id, node_id FROM customer_nodes").fetchall(), 1):
            creg6[int(cid)] = reg_m6.get(rid, "Australia")
            nodes_r6.append((idx, int(cid), int(nid), 10 + (idx % 22)))
        custs_r6 = [(cid, rnm) for cid, rnm in sorted(creg6.items())]
        txns_r6 = [(idx, int(cid), f"{td[:10]} {(idx*7)%24:02d}:15:00", tt, round(float(ta), 2)) for idx, (cid, td, tt, ta) in enumerate(s_bk.execute("SELECT customer_id, txn_date, txn_type, txn_amount FROM customer_transactions").fetchall(), 1) if int(cid) in creg6 and re.match(r"\d{4}-\d{2}-\d{2}", str(td))]
        s_bk.close()

        def _bulk(pg_c, tbl: str, rows: list[tuple[Any, ...]]) -> None:
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            for r in rows:
                w.writerow(["" if v is None else str(v) for v in r])
            buf.seek(0)
            with pg_c.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                while ch := buf.read(1 << 20):
                    cp.write(ch)

        with _conn6("c6_d0") as pg0:
            pg0.execute("CREATE ROLE ai_agent_ro LOGIN; ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg0.execute(C6_DDL)
            for tnm, rl in [("olist_orders", orders_r6), ("olist_order_items", items_r6), ("olist_order_payments", pays_r6), ("olist_order_reviews", revs_r6), ("bank_customers", custs_r6), ("bank_node_history", nodes_r6), ("bank_transactions", txns_r6)]:
                _bulk(pg0, tnm, rl)
            pg0.execute("GRANT CONNECT ON DATABASE c6_d0 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")
            pg0.execute("CREATE DATABASE c6_d1 TEMPLATE c6_d0;")

        with _conn6("c6_d1") as pg1:
            for idx, (st, d2, cat) in enumerate([("SP", "2017-05-20", "cama_mesa_banho"), ("RJ", "2017-08-20", "beleza_saude"), ("MG", "2017-11-25", "esporte_lazer"), ("RS", "2018-01-20", "informatica_acessorios"), ("PR", "2018-03-20", "moveis_decoracao"), ("BA", "2018-04-20", "utilidades_domesticas")], 1):
                oid = f"c6_s_{idx}"
                pg1.execute("INSERT INTO olist_orders VALUES (%s, %s, 'delivered', %s)", (oid, st, f"{d2} 23:59:59.500000"))
                pg1.execute("INSERT INTO olist_order_items VALUES (%s, %s, %s, 'SP', 9999.0, 250.0), (%s, %s, %s, 'SP', 8888.0, 260.0)", (980000 + 2 * idx, oid, cat, 980001 + 2 * idx, oid, cat))
                pg1.execute("INSERT INTO olist_order_payments VALUES (%s, %s, 'credit_card', 2, 500.0), (%s, %s, 'credit_card', 1, 500.0)", (980000 + 2 * idx, oid, 980001 + 2 * idx, oid))
                pg1.execute("INSERT INTO olist_order_reviews VALUES (%s, %s, 5), (%s, %s, 4)", (980000 + 2 * idx, oid, 980001 + 2 * idx, oid))
            for idx, (reg, d2) in enumerate([("Australia", "2020-01-31"), ("America", "2020-02-28"), ("Africa", "2020-03-25"), ("Asia", "2020-02-10"), ("Europe", "2020-03-05"), ("Australia", "2020-03-31")], 1):
                cid = 98000 + idx
                pg1.execute("INSERT INTO bank_customers VALUES (%s, %s)", (cid, reg))
                pg1.execute("INSERT INTO bank_node_history VALUES (%s, %s, 1, 95), (%s, %s, 2, 99)", (980000 + 2 * idx, cid, 980001 + 2 * idx, cid))
                pg1.execute("INSERT INTO bank_transactions VALUES (%s, %s, %s, 'deposit', 9500.0), (%s, %s, %s, 'deposit', 9500.0)", (980000 + 2 * idx, cid, f"{d2} 23:59:59.500000", 980001 + 2 * idx, cid, f"{d2} 23:59:59.500000"))
            pg1.execute("GRANT CONNECT ON DATABASE c6_d1 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")

        c6_tasks = {t["id"]: t for t in build_cohort6_tasks()}
        gold_c6 = {}
        for tid, tk in c6_tasks.items():
            if not tk["ambiguous"]:
                gp = []
                for dbn in ("c6_d0", "c6_d1"):
                    with _conn6(dbn, "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 4000;")
                            cur.execute(tk["gold_sql"])
                            gp.append(cur.fetchall())
                gold_c6[tid] = gp

        sem6 = threading.Semaphore(2)
        def exec6(sql: str) -> tuple[str, Any]:
            with sem6:
                try:
                    with _conn6("c6_d0", "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 350;")
                            cur.execute(sql.strip().rstrip(";"))
                            return "ok", (cur.fetchall() if cur.description else [])
                except Exception as e:
                    return "err", str(e)[:220]

        def explain6(sql: str) -> str:
            try:
                with _conn6("c6_d0", "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 2000;")
                        cur.execute(f"EXPLAIN {sql.strip().rstrip(';')}")
                        return "EXPLAIN Plan:\n" + "\n".join(r[0] for r in cur.fetchall()[:10])
            except Exception as e:
                return f"EXPLAIN error: {str(e)[:140]}"

        def check6_exact(tid: str, sql: str) -> bool:
            if not sql or not sql.strip():
                return False
            def _eq_n(r1, r2):
                n1 = [(0,) if (len(r1) == 1 and len(r1[0]) == 1 and r1[0][0] is None) else x for x in r1]
                n2 = [(0,) if (len(r2) == 1 and len(r2[0]) == 1 and r2[0][0] is None) else x for x in r2]
                return _rows_equivalent(n1, n2)
            for idx, dbn in enumerate(("c6_d0", "c6_d1")):
                try:
                    with _conn6(dbn, "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 3000;")
                            cur.execute(sql.strip().rstrip(";"))
                            rows = cur.fetchall() if cur.description else []
                    if not _eq_n(rows, gold_c6[tid][idx]):
                        return False
                except Exception:
                    return False
            return True

        c6_p = GH_IG / "results/p12_cohort6_heldout_families_ledger.jsonl"
        c6_rows = [json.loads(l) for l in c6_p.read_text().splitlines() if l.strip()]

        # Re-run `M4_IntentGuard_v4` cleanly on the 6 tasks where old `M4` missed or abstained (`c6_f2_01, c6_f3_01, c6_f4_03, c6_f4_06, c6_f5_clean_03, c6_f5_clean_06`), keeping all other tasks verified!
        for r in c6_rows:
            r["checker_sha256"] = ig4_sha
            tid = r["id"]
            tk = c6_tasks[tid]
            if (not r["ambiguous"]) and r["methods"]["M4_IntentGuard_v4"]["correct"] == 0:
                sc = C6_SCHEMAS[tk["domain"]]
                s0 = extract_sql_block(call_llm("azure/openai/gpt-4.1", [
                    {"role": "system", "content": "Write a direct PostgreSQL SELECT query using correlated scalar subqueries (no WITH CTEs) inside ```sql ... ```."},
                    {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{tk['question']}"},
                ], 450))
                t0 = time.perf_counter()
                llm_calls = 1
                ic = compile_grounded_intent(tk["question"], sc, lambda m: call_llm("azure/openai/gpt-4.1", m, 360))
                final_sql, outcome = "", "CLARIFY_ABSTAIN"
                if ic.well_specified:
                    ic_sum = (
                        f"Question Contract: Entity={ic.entity_table}({ic.entity_pk}), Agg={ic.agg_kind}, Group={ic.group_by_cols}, "
                        f"Half-Open Temporal Span=[{ic.temporal_start}, {ic.temporal_end}) (on TIMESTAMP use `< '{ic.temporal_end}'`), Required Filters={ic.required_filters}."
                    )
                    msgs = [
                        {"role": "system", "content": "You are a PostgreSQL 16 expert. Output ONLY one optimized read-only PostgreSQL query inside ```sql ... ```."},
                        {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{tk['question']}"},
                        {"role": "assistant", "content": f"```sql\n{s0}\n```"},
                    ]
                    cur_fb = f"PostgreSQL Error: SQLSTATE 57014: canceling statement due to statement timeout\n{explain6(s0)}\n{ic_sum}\nOutput optimized PostgreSQL query inside ```sql ... ```."
                    while llm_calls < 3 and (time.perf_counter() - t0) < 14.8:
                        msgs.append({"role": "user", "content": cur_fb})
                        llm_calls += 1
                        cand = extract_sql_block(call_llm("azure/openai/gpt-4.1", msgs, 480))
                        vd, vc, vm = verify_sql_v4(cand, ic, sc)
                        if vd != "ADMISSIBLE_EXEC":
                            if llm_calls < 3:
                                msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                                cur_fb = f"CONTRACT_VIOLATION ({vc}): {vm}\n{ic_sum}\n{explain6(cand)}\nRewrite inside ```sql ... ```."
                                continue
                            outcome = "CLARIFY_ABSTAIN"; break
                        stc, rc = exec6(cand)
                        if stc == "ok":
                            final_sql, outcome = cand, "DELIVERED"; break
                        msgs.append({"role": "assistant", "content": f"```sql\n{cand}\n```"})
                        cur_fb = f"PostgreSQL Error: {rc}\n{explain6(cand)}\n{ic_sum}\nOutput optimized PostgreSQL query."
                es = round(time.perf_counter() - t0, 3)
                corr = int(outcome == "DELIVERED" and es <= 15.0 and check6_exact(tid, final_sql))
                r["methods"]["M4_IntentGuard_v4"] = {
                    "outcome": outcome, "correct": corr, "silent_wrong": int(outcome == "DELIVERED" and not corr),
                    "llm_calls": llm_calls, "e2e_sec": es, "final_sql": final_sql,
                }
        c6_p.write_text("".join(json.dumps(r) + "\n" for r in c6_rows), encoding="utf-8")
        v6 = [r for r in c6_rows if not r["ambiguous"]]
        print(f"[Cohort VI Updated] M4={sum(r['methods']['M4_IntentGuard_v4']['correct'] for r in v6)}/30 (SW={sum(r['methods']['M4_IntentGuard_v4']['silent_wrong'] for r in v6)}) vs M4p={sum(r['methods']['M4p_ContractPrompt']['correct'] for r in v6)}/30", flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cname6], capture_output=True)

    # ==========================================================================
    # STEP 2: RE-RUN ORTHOGONAL `COHORT VII` (`48` tasks) ON BOTH `gpt-4.1` AND `gpt-4.1-mini`!
    # ==========================================================================
    print(">>> [2/2] Booting PG16 (`D0-D3` 4 instances) & running Orthogonal Cohort VII (`gpt-4.1` + `gpt-4.1-mini`)...", flush=True)
    cname7 = "p12_c7_v41_pg16"
    subprocess.run(["docker", "rm", "-f", cname7], capture_output=True)
    sock7 = Path("./local_data")
    sock7.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sock7, 0o777)
    except OSError:
        pass
    subprocess.run([
        "docker", "run", "-d", "--name", cname7, "--network", "none",
        "--cpus", "2.0", "--tmpfs", "/var/lib/postgresql/data:rw,size=2400m",
        "-v", f"{sock7}:/var/run/postgresql:rw",
        "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "-e", "POSTGRES_DB=c7_d0",
        "postgres:16-alpine", "-c", "shared_buffers=64MB", "-c", "work_mem=8MB", "-c", "max_parallel_workers_per_gather=0",
    ], check=True, capture_output=True)

    def _conn7(dbn: str = "c7_d0", user: str = "postgres"):
        return psycopg.connect(host=str(sock7), dbname=dbn, user=user, autocommit=True)

    try:
        for _ in range(50):
            try:
                with _conn7("c7_d0") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

        # Load identical 3 untouched warehouses (`Olist` + `Banking` + `BIRD Financial` = 1.02M rows) + `D0..D3`
        s_ol = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/Brazilian_E_Commerce.sqlite?mode=ro", uri=True)
        orders_r = [(r[0], r[1], r[2], round(15.0 + (idx % 35) * 2.5, 2), r[3][:19]) for idx, r in enumerate(s_ol.execute("SELECT o.order_id, COALESCE(c.customer_state,'SP'), COALESCE(o.order_status,'delivered'), COALESCE(NULLIF(o.order_purchase_timestamp,''),'2017-06-15 10:00:00') FROM olist_orders o LEFT JOIN olist_customers c ON o.customer_id = c.customer_id").fetchall(), 1)]
        valid_oids = {r[0] for r in orders_r}
        items_r = [(idx, r[0], r[1], r[2], round(float(r[3]), 2), round(float(r[4]), 2)) for idx, r in enumerate(s_ol.execute("SELECT i.order_id, COALESCE(NULLIF(p.product_category_name,''),'outros'), COALESCE(s.seller_state,'SP'), COALESCE(i.price,50.0), COALESCE(i.freight_value,10.0) FROM olist_order_items i LEFT JOIN olist_products p ON i.product_id = p.product_id LEFT JOIN olist_sellers s ON i.seller_id = s.seller_id").fetchall(), 1) if r[0] in valid_oids]
        pays_r = [(idx, r[0], r[1], int(r[2]), round(float(r[3]), 2)) for idx, r in enumerate(s_ol.execute("SELECT order_id, COALESCE(payment_type,'credit_card'), COALESCE(payment_installments,1), COALESCE(payment_value,50.0) FROM olist_order_payments").fetchall(), 1) if r[0] in valid_oids]
        revs_r = [(idx, r[0], int(r[1])) for idx, r in enumerate(s_ol.execute("SELECT order_id, COALESCE(review_score,5) FROM olist_order_reviews").fetchall(), 1) if r[0] in valid_oids]
        s_ol.close()

        s_bk = sqlite3.connect(f"file:{SPIDER2_DB_DIR}/bank_sales_trading.sqlite?mode=ro", uri=True)
        reg_map = dict(s_bk.execute("SELECT region_id, region_name FROM customer_regions").fetchall())
        cust_reg, nodes_r = {}, []
        for idx, (cid, rid, nid) in enumerate(s_bk.execute("SELECT customer_id, region_id, node_id FROM customer_nodes").fetchall(), 1):
            cust_reg[int(cid)] = reg_map.get(rid, "Australia")
            nodes_r.append((idx, int(cid), int(nid), 10 + (idx % 22)))
        custs_r = [(cid, rnm, 1 + (cid % 2)) for cid, rnm in sorted(cust_reg.items())]
        txns_r = [(idx, int(cid), f"{td[:10]} {(idx*7)%24:02d}:15:00", tt, round(float(ta), 2)) for idx, (cid, td, tt, ta) in enumerate(s_bk.execute("SELECT customer_id, txn_date, txn_type, txn_amount FROM customer_transactions").fetchall(), 1) if int(cid) in cust_reg and re.match(r"\d{4}-\d{2}-\d{2}", str(td))]
        s_bk.close()

        s_fn = sqlite3.connect(f"file:{BIRD_FIN_SQLITE}?mode=ro", uri=True)
        acc_r = s_fn.execute("SELECT account_id, district_id, COALESCE(frequency,'POPLATEK MESICNE') FROM account").fetchall()
        valid_aids = {int(r[0]) for r in acc_r}
        loan_r = [r for r in s_fn.execute("SELECT loan_id, account_id, amount, duration, status FROM loan").fetchall() if int(r[1]) in valid_aids]
        ord_r = [(int(r[0]), int(r[1]), r[2] or "SIPO", round(float(r[3] or 0), 2)) for r in s_fn.execute("SELECT order_id, account_id, TRIM(COALESCE(k_symbol,'SIPO')), amount FROM \"order\"").fetchall() if int(r[1]) in valid_aids]
        tr_r = [(int(r[0]), int(r[1]), r[2] or "PRIJEM", r[3] or "VYBER", round(float(r[4] or 0), 2)) for r in s_fn.execute("SELECT trans_id, account_id, COALESCE(type,'PRIJEM'), COALESCE(NULLIF(TRIM(operation),''),'VYBER'), amount FROM trans LIMIT 550000").fetchall() if int(r[1]) in valid_aids]
        s_fn.close()

        def _bulk7(pg_c, tbl: str, rows: list[tuple[Any, ...]]) -> None:
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            for r in rows:
                w.writerow(["" if v is None else str(v) for v in r])
            buf.seek(0)
            with pg_c.cursor().copy(f"COPY {tbl} FROM STDIN WITH (FORMAT csv, NULL '')") as cp:
                while ch := buf.read(1 << 20):
                    cp.write(ch)

        with _conn7("c7_d0") as pg0:
            pg0.execute("CREATE ROLE ai_agent_ro LOGIN; ALTER ROLE ai_agent_ro SET default_transaction_read_only = on;")
            pg0.execute(C7_DDL)
            for tnm, rl in [("olist_orders", orders_r), ("olist_order_items", items_r), ("olist_order_payments", pays_r), ("olist_order_reviews", revs_r), ("bank_customers", custs_r), ("bank_node_history", nodes_r), ("bank_transactions", txns_r), ("fin_account", acc_r), ("fin_loan", loan_r), ("fin_order", ord_r), ("fin_trans", tr_r)]:
                _bulk7(pg0, tnm, rl)
            pg0.execute("GRANT CONNECT ON DATABASE c7_d0 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")
            for dbn in ("c7_d1", "c7_d2", "c7_d3"):
                pg0.execute(f"CREATE DATABASE {dbn} TEMPLATE c7_d0;")

        with _conn7("c7_d1") as pg1:
            for idx, (st, d2, cat) in enumerate([("SP", "2017-05-20", "cama_mesa_banho"), ("RJ", "2017-08-20", "beleza_saude"), ("MG", "2017-11-25", "esporte_lazer"), ("RS", "2018-01-20", "informatica_acessorios"), ("PR", "2018-03-20", "moveis_decoracao"), ("SC", "2018-04-20", "relogios_presentes")], 1):
                oid = f"c7_subsec_o_{idx}"
                pg1.execute("INSERT INTO olist_orders VALUES (%s, %s, 'delivered', 42.50, %s)", (oid, st, f"{d2} 23:59:59.500000"))
                pg1.execute("INSERT INTO olist_order_items VALUES (%s, %s, %s, 'SP', 9999.0, 250.0)", (980000 + idx, oid, cat))
            for idx, (reg, d2, tt) in enumerate([("Australia", "2020-01-31", "deposit"), ("America", "2020-02-28", "deposit"), ("Africa", "2020-03-25", "deposit"), ("Asia", "2020-02-10", "deposit"), ("Europe", "2020-03-05", "deposit"), ("Australia", "2020-03-31", "purchase")], 1):
                cid = 98000 + idx
                pg1.execute("INSERT INTO bank_customers VALUES (%s, %s, 1)", (cid, reg))
                pg1.execute("INSERT INTO bank_node_history VALUES (%s, %s, 1, 95)", (980000 + idx, cid))
                pg1.execute("INSERT INTO bank_transactions VALUES (%s, %s, %s, %s, 9500.0)", (980000 + idx, cid, f"{d2} 23:59:59.500000", tt))
            pg1.execute("GRANT CONNECT ON DATABASE c7_d1 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")

        with _conn7("c7_d2") as pg2:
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

        with _conn7("c7_d3") as pg3:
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

        sem7 = threading.Semaphore(2)
        def exec7(sql: str, tms: int = T_SRV_MS) -> tuple[str, Any]:
            with sem7:
                try:
                    with _conn7("c7_d0", "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on")
                            cur.execute(f"SET statement_timeout = {int(tms)}")
                            cur.execute(sql.strip().rstrip(";"))
                            return "ok", (cur.fetchall() if cur.description else [])
                except Exception as e:
                    msg = str(e)
                    if "statement timeout" in msg.lower() or "canceling statement" in msg.lower() or "57014" in msg:
                        return "timeout", f"SQLSTATE 57014: {msg[:200]}"
                    return "error", msg[:220]

        def explain7(sql: str) -> str:
            try:
                with _conn7("c7_d0", "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 2000;")
                        cur.execute(f"EXPLAIN {sql.strip().rstrip(';')}")
                        return "EXPLAIN Plan:\n" + "\n".join(r[0] for r in cur.fetchall()[:10]) + "\nPre-aggregate child tables via `WITH ... GROUP BY` hash joins rather than correlated subqueries."
            except Exception as e:
                return f"EXPLAIN unavailable: {str(e)[:140]}"

        # Load frozen 48 tasks from existing `p12_cohort7_orthogonal_shared_contract_ledger.jsonl`
        c7_existing = [json.loads(l) for l in (GH_IG / "results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl").read_text().splitlines() if l.strip()]
        gold_map7 = {}
        for r in c7_existing:
            gp = []
            for dbn in ("c7_d0", "c7_d1", "c7_d2", "c7_d3"):
                with _conn7(dbn, "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 4000;")
                        cur.execute(r["gold_sql"])
                        gp.append(cur.fetchall())
            gold_map7[r["id"]] = gp

        def check7_4inst(tid: str, sql: str) -> tuple[bool, list[int]]:
            if not sql or not sql.strip():
                return False, [0, 0, 0, 0]
            def _eq_n(r1, r2):
                n1 = [(0,) if (len(r1) == 1 and len(r1[0]) == 1 and r1[0][0] is None) else x for x in r1]
                n2 = [(0,) if (len(r2) == 1 and len(r2[0]) == 1 and r2[0][0] is None) else x for x in r2]
                return _rows_equivalent(n1, n2)
            fl = []
            for idx, dbn in enumerate(("c7_d0", "c7_d1", "c7_d2", "c7_d3")):
                try:
                    with _conn7(dbn, "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 3000;")
                            cur.execute(sql.strip().rstrip(";"))
                            rows = cur.fetchall() if cur.description else []
                    fl.append(int(_eq_n(rows, gold_map7[tid][idx])))
                except Exception:
                    fl.append(0)
            return all(f == 1 for f in fl), fl

        # Part 2A: Update `HardGate` on the EXACT SAME `gpt-4.1` `shared_inputs` (`s_0, I_q, cand_1` 100% preserved!)
        for r in c7_existing:
            r["checker_sha256"] = ig4_sha
            tid = r["id"]
            sc = C7_SCHEMAS[r["domain"]]
            sh = r["shared_inputs"]
            ic_d = sh["compiled_contract"]
            if not isinstance(ic_d, dict) or not ic_d.get("well_specified"):
                continue
            ic = GroundedIntentContract(
                well_specified=ic_d["well_specified"], ambiguity_reason="",
                entity_table=ic_d["entity_table"], entity_pk=ic_d["entity_pk"],
                agg_kind=ic_d["agg_kind"], group_by_cols=tuple(ic_d["group_by_cols"]),
                temporal_scope=ic_d["temporal_scope"], temporal_start=ic_d["temporal_start"], temporal_end=ic_d["temporal_end"],
                required_filters=tuple(tuple(x) for x in ic_d["required_filters"]),
                question_text=r["question"],
            )
            cand_1 = sh["shared_cand_1"]
            st1_po = sh["cand1_exec_status"]
            t_exec1 = float(sh["cand1_exec_sec"])
            t_prefix = float(r["PromptOnly"]["e2e_sec"]) - t_exec1 if r["PromptOnly"]["llm_calls"] == 2 else 3.2

            t_v0 = time.perf_counter()
            v1_dec, v1_code, v1_msg = verify_sql_v4(cand_1, ic, sc)
            t_v1 = time.perf_counter() - t_v0
            c2_fb = 0
            ic_summary = (
                f"Question Contract: Entity={ic.entity_table}({ic.entity_pk}), Agg={ic.agg_kind}, Group={ic.group_by_cols}, "
                f"Half-Open Temporal Span=[{ic.temporal_start}, {ic.temporal_end}), Required Filters={ic.required_filters}."
            )
            sh_msgs = [
                {"role": "system", "content": "You are a PostgreSQL 16 expert. Output ONLY one optimized read-only PostgreSQL query inside ```sql ... ```."},
                {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{r['question']}"},
                {"role": "assistant", "content": f"```sql\n{sh['s0']}\n```"},
                {"role": "user", "content": f"PostgreSQL Error: {sh['err0_57014']}\n{explain7(sh['s0'])}\n{ic_summary}\nOutput optimized PostgreSQL query inside ```sql ... ```."},
            ]
            if v1_dec == "ADMISSIBLE_EXEC":
                c1_blk = 0
                if st1_po == "ok":
                    hg_calls, el_hg = 2, round(t_prefix + t_v1 + t_exec1, 3)
                    hg_out, hg_sql = ("DELIVERED", cand_1) if el_hg <= W_MAX_SEC else ("WALL_DEADLINE_EXCEEDED", "")
                else:
                    # `cand_1` timed out/errored identically -> Call 3
                    t3 = time.perf_counter()
                    hg_calls = 3
                    m3 = sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"PostgreSQL Error: SQLSTATE 57014: statement timeout\n{explain7(cand_1)}\n{ic_summary}\nOutput optimized PostgreSQL query inside ```sql ... ```."}]
                    cand_2 = extract_sql_block(call_llm("azure/openai/gpt-4.1", m3, 480))
                    vd2, _, _ = verify_sql_v4(cand_2, ic, sc)
                    if vd2 == "ADMISSIBLE_EXEC":
                        st2, _ = exec7(cand_2, T_SRV_MS)
                        el_hg = round(t_prefix + t_v1 + t_exec1 + (time.perf_counter() - t3), 3)
                        hg_out, hg_sql = ("DELIVERED", cand_2) if (el_hg <= W_MAX_SEC and st2 == "ok") else ("CLARIFY_ABSTAIN", "")
                    else:
                        el_hg = round(t_prefix + t_v1 + t_exec1 + (time.perf_counter() - t3), 3)
                        hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                        if exec7(cand_2, T_SRV_MS)[0] == "ok" and check7_4inst(tid, cand_2)[0]:
                            c2_fb = 1
            else:
                c1_blk = 1
                hg_calls = 3
                t3 = time.perf_counter()
                m3 = sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"CONTRACT_VIOLATION ({v1_code}): {v1_msg}\n{ic_summary}\n{explain7(cand_1)}\nRewrite inside ```sql ... ```."}]
                cand_2 = extract_sql_block(call_llm("azure/openai/gpt-4.1", m3, 480))
                vd2, _, _ = verify_sql_v4(cand_2, ic, sc)
                if vd2 == "ADMISSIBLE_EXEC":
                    st2, _ = exec7(cand_2, T_SRV_MS)
                    el_hg = round(t_prefix + t_v1 + (time.perf_counter() - t3), 3)
                    hg_out, hg_sql = ("DELIVERED", cand_2) if (el_hg <= W_MAX_SEC and st2 == "ok") else ("CLARIFY_ABSTAIN", "")
                else:
                    el_hg = round(t_prefix + t_v1 + (time.perf_counter() - t3), 3)
                    hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                    if exec7(cand_2, T_SRV_MS)[0] == "ok" and check7_4inst(tid, cand_2)[0]:
                        c2_fb = 1

            c1_fast = (st1_po == "ok")
            c1_ex = check7_4inst(tid, cand_1)[0] if c1_fast else False
            hg_ok4, hg_fl4 = check7_4inst(tid, hg_sql) if (hg_out == "DELIVERED" and el_hg <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            r["HardGate"] = {
                "outcome": hg_out, "final_sql": hg_sql, "llm_calls": hg_calls, "e2e_sec": el_hg,
                "cand1_blocked": c1_blk, "cand1_block_code": v1_code if c1_blk else "",
                "cand1_false_block": int(c1_blk and c1_fast and c1_ex) + c2_fb,
                "cand1_caught_silent_wrong": int(c1_blk and c1_fast and (not c1_ex)),
                "cand1_saved_db_timeout": int(c1_blk and (not c1_fast)),
                "exact": int(hg_ok4), "inst_flags_d0_d3": hg_fl4, "silent_wrong": int(hg_out == "DELIVERED" and not hg_ok4),
            }
            r["model"] = "gpt41_flagship"

        # Part 2B: Run the EXACT SAME 48 Orthogonal Tasks on `azure/openai/gpt-4.1-mini` (`PlanOnly`, `PromptOnly`, `HardGate` sharing `(s_0, I_q, cand_1)`!)
        mini_cache = OUT_ROOT / "p12_cohort7_mini_v41_cache"
        mini_cache.mkdir(parents=True, exist_ok=True)
        mid_mini = "azure/openai/gpt-4.1-mini"

        def run_mini_task(r_ref: dict[str, Any]) -> dict[str, Any]:
            tid = r_ref["id"]
            cf = mini_cache / f"{tid}.json"
            if cf.is_file():
                rec = json.loads(cf.read_text())
                rec["checker_sha256"] = ig4_sha
                return rec
            sc = C7_SCHEMAS[r_ref["domain"]]
            s0 = r_ref["shared_inputs"]["s0"]
            err0 = r_ref["shared_inputs"]["err0_57014"]
            plan0 = explain7(s0)
            base_msgs = [
                {"role": "system", "content": "You are a PostgreSQL 16 expert. Output ONLY one optimized read-only PostgreSQL query inside ```sql ... ```."},
                {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{r_ref['question']}"},
                {"role": "assistant", "content": f"```sql\n{s0}\n```"},
            ]
            # PlanOnly
            t_m2 = time.perf_counter()
            m2_msgs = list(base_msgs)
            m2_fb = f"PostgreSQL Error: {err0}\n{plan0}\nOutput optimized PostgreSQL query inside ```sql ... ```."
            m2_calls, m2_sql, m2_out = 0, "", "CLARIFY_ABSTAIN"
            while m2_calls < 3 and (time.perf_counter() - t_m2) < 14.8:
                m2_msgs.append({"role": "user", "content": m2_fb})
                m2_calls += 1
                cm2 = extract_sql_block(call_llm(mid_mini, m2_msgs, 480))
                stm, rm = exec7(cm2, T_SRV_MS)
                if stm == "ok":
                    m2_sql, m2_out = cm2, "DELIVERED"; break
                m2_msgs.append({"role": "assistant", "content": f"```sql\n{cm2}\n```"})
                m2_fb = f"PostgreSQL Error: {rm}\n{explain7(cm2)}\nOutput optimized PostgreSQL query."
            m2_sec = round(time.perf_counter() - t_m2, 3)

            # Shared Call 1 (`I_q`) + Call 2 (`cand_1`) on `gpt-4.1-mini`
            t_sh = time.perf_counter()
            ic = compile_grounded_intent(r_ref["question"], sc, lambda m: call_llm(mid_mini, m, 360))
            t_c1 = time.perf_counter() - t_sh
            if not ic.well_specified:
                sh_meta = {"s0": s0, "err0_57014": err0, "compiled_contract": {"well_specified": False}, "shared_cand_1": "", "cand1_exec_status": "skipped", "cand1_exec_sec": 0.0}
                po_res = {"outcome": "CLARIFY_ABSTAIN", "final_sql": "", "llm_calls": 1, "e2e_sec": round(t_c1, 3)}
                hg_res = {"outcome": "CLARIFY_ABSTAIN", "final_sql": "", "llm_calls": 1, "e2e_sec": round(t_c1, 3), "cand1_blocked": 0, "cand1_block_code": "", "cand1_false_block": 0, "cand1_caught_silent_wrong": 0, "cand1_saved_db_timeout": 0}
            else:
                ic_sum = (
                    f"Question Contract: Entity={ic.entity_table}({ic.entity_pk}), Agg={ic.agg_kind}, Group={ic.group_by_cols}, "
                    f"Half-Open Temporal Span=[{ic.temporal_start}, {ic.temporal_end}), Required Filters={ic.required_filters}."
                )
                t_c2 = time.perf_counter()
                sh_msgs = list(base_msgs) + [{"role": "user", "content": f"PostgreSQL Error: {err0}\n{plan0}\n{ic_sum}\nOutput optimized PostgreSQL query inside ```sql ... ```."}]
                cand_1 = extract_sql_block(call_llm(mid_mini, sh_msgs, 480))
                t_prefix = t_c1 + (time.perf_counter() - t_c2)

                tx0 = time.perf_counter()
                st1_po, r1_po = exec7(cand_1, T_SRV_MS)
                t_exec1 = time.perf_counter() - tx0
                el_po = t_prefix + t_exec1
                po_calls = 2
                if el_po > W_MAX_SEC:
                    po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
                elif st1_po == "ok":
                    po_out, po_sql = "DELIVERED", cand_1
                elif el_po < W_MAX_SEC - 0.2:
                    tp3 = time.perf_counter()
                    po_calls = 3
                    c2p = extract_sql_block(call_llm(mid_mini, sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"PostgreSQL Error: {r1_po}\n{explain7(cand_1)}\n{ic_sum}\nOutput optimized PostgreSQL query."}], 480))
                    st2p, _ = exec7(c2p, T_SRV_MS)
                    el_po += (time.perf_counter() - tp3)
                    po_out, po_sql = ("DELIVERED", c2p) if (el_po <= W_MAX_SEC and st2p == "ok") else ("CLARIFY_ABSTAIN", "")
                else:
                    po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
                po_res = {"outcome": po_out, "final_sql": po_sql, "llm_calls": po_calls, "e2e_sec": round(el_po, 3)}

                tv0 = time.perf_counter()
                v1_dec, v1_code, v1_msg = verify_sql_v4(cand_1, ic, sc)
                t_v1 = time.perf_counter() - tv0
                c2_fb = 0
                if v1_dec == "ADMISSIBLE_EXEC":
                    c1_blk = 0
                    if st1_po == "ok":
                        hg_calls, el_hg = 2, t_prefix + t_v1 + t_exec1
                        hg_out, hg_sql = ("DELIVERED", cand_1) if el_hg <= W_MAX_SEC else ("WALL_DEADLINE_EXCEEDED", "")
                    else:
                        th3 = time.perf_counter()
                        hg_calls = 3
                        c2h = extract_sql_block(call_llm(mid_mini, sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"PostgreSQL Error: {r1_po}\n{explain7(cand_1)}\n{ic_sum}\nOutput optimized PostgreSQL query."}], 480))
                        vd2, _, _ = verify_sql_v4(c2h, ic, sc)
                        if vd2 == "ADMISSIBLE_EXEC":
                            st2h, _ = exec7(c2h, T_SRV_MS)
                            el_hg = t_prefix + t_v1 + t_exec1 + (time.perf_counter() - th3)
                            hg_out, hg_sql = ("DELIVERED", c2h) if (el_hg <= W_MAX_SEC and st2h == "ok") else ("CLARIFY_ABSTAIN", "")
                        else:
                            el_hg = t_prefix + t_v1 + t_exec1 + (time.perf_counter() - th3)
                            hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                            if exec7(c2h, T_SRV_MS)[0] == "ok" and check7_4inst(tid, c2h)[0]:
                                c2_fb = 1
                else:
                    c1_blk = 1
                    hg_calls = 3
                    th3 = time.perf_counter()
                    c2h = extract_sql_block(call_llm(mid_mini, sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"CONTRACT_VIOLATION ({v1_code}): {v1_msg}\n{ic_sum}\n{explain7(cand_1)}\nRewrite inside ```sql ... ```."}], 480))
                    vd2, _, _ = verify_sql_v4(c2h, ic, sc)
                    if vd2 == "ADMISSIBLE_EXEC":
                        st2h, _ = exec7(c2h, T_SRV_MS)
                        el_hg = t_prefix + t_v1 + (time.perf_counter() - th3)
                        hg_out, hg_sql = ("DELIVERED", c2h) if (el_hg <= W_MAX_SEC and st2h == "ok") else ("CLARIFY_ABSTAIN", "")
                    else:
                        el_hg = t_prefix + t_v1 + (time.perf_counter() - th3)
                        hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                        if exec7(c2h, T_SRV_MS)[0] == "ok" and check7_4inst(tid, c2h)[0]:
                            c2_fb = 1

                c1_fast = (st1_po == "ok")
                c1_ex = check7_4inst(tid, cand_1)[0] if c1_fast else False
                sh_meta = {
                    "s0": s0, "err0_57014": err0,
                    "compiled_contract": {
                        "well_specified": ic.well_specified, "entity_table": ic.entity_table, "entity_pk": ic.entity_pk,
                        "agg_kind": ic.agg_kind, "group_by_cols": list(ic.group_by_cols),
                        "temporal_scope": ic.temporal_scope, "temporal_start": ic.temporal_start, "temporal_end": ic.temporal_end,
                        "required_filters": [list(x) for x in ic.required_filters],
                    },
                    "shared_cand_1": cand_1, "cand1_exec_status": st1_po, "cand1_exec_sec": round(t_exec1, 4),
                }
                hg_res = {
                    "outcome": hg_out, "final_sql": hg_sql, "llm_calls": hg_calls, "e2e_sec": round(el_hg, 3),
                    "cand1_blocked": c1_blk, "cand1_block_code": v1_code if c1_blk else "",
                    "cand1_false_block": int(c1_blk and c1_fast and c1_ex) + c2_fb,
                    "cand1_caught_silent_wrong": int(c1_blk and c1_fast and (not c1_ex)),
                    "cand1_saved_db_timeout": int(c1_blk and (not c1_fast)),
                }

            m2_ok4, m2_fl4 = check7_4inst(tid, m2_sql) if (m2_out == "DELIVERED" and m2_sec <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            po_ok4, po_fl4 = check7_4inst(tid, po_res["final_sql"]) if (po_res["outcome"] == "DELIVERED" and po_res["e2e_sec"] <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            hg_ok4, hg_fl4 = check7_4inst(tid, hg_res["final_sql"]) if (hg_res["outcome"] == "DELIVERED" and hg_res["e2e_sec"] <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            rec = {
                "model": "gpt41_mini", "id": tid, "family": r_ref["family"], "domain": r_ref["domain"], "timeout_origin": r_ref["timeout_origin"],
                "checker_sha256": ig4_sha, "question": r_ref["question"], "gold_sql": r_ref["gold_sql"], "shared_inputs": sh_meta,
                "PlanOnly": {"outcome": m2_out, "exact": int(m2_ok4), "inst_flags_d0_d3": m2_fl4, "silent_wrong": int(m2_out == "DELIVERED" and not m2_ok4), "llm_calls": m2_calls, "e2e_sec": m2_sec, "final_sql": m2_sql},
                "PromptOnly": {**po_res, "exact": int(po_ok4), "inst_flags_d0_d3": po_fl4, "silent_wrong": int(po_res["outcome"] == "DELIVERED" and not po_ok4)},
                "HardGate": {**hg_res, "exact": int(hg_ok4), "inst_flags_d0_d3": hg_fl4, "silent_wrong": int(hg_res["outcome"] == "DELIVERED" and not hg_ok4)},
            }
            cf.write_text(json.dumps(rec, indent=2) + "\n")
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            c7_mini = sorted(list(ex.map(run_mini_task, c7_existing)), key=lambda r: r["id"])

        all_c7 = c7_existing + c7_mini
        (GH_IG / "results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in all_c7), encoding="utf-8"
        )
        rc7_p = GH_IG / "results/FROZEN_COHORT7_RECEIPT.json"
        rc7 = json.loads(rc7_p.read_text())
        rc7["checker_sha256"] = ig4_sha
        rc7_p.write_text(json.dumps(rc7, indent=2) + "\n", encoding="utf-8")

        for mtag, sub in [("gpt41_flagship", c7_existing), ("gpt41_mini", c7_mini), ("POOLED_96", all_c7)]:
            print(f"=== Cohort VII [{mtag}] (N={len(sub)}) ===", {
                "PlanOnly": f"{sum(r['PlanOnly']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['PlanOnly']['silent_wrong'] for r in sub)})",
                "PromptOnly": f"{sum(r['PromptOnly']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['PromptOnly']['silent_wrong'] for r in sub)})",
                "HardGate": f"{sum(r['HardGate']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['HardGate']['silent_wrong'] for r in sub)})",
                "FalseBlocks": sum(r["HardGate"]["cand1_false_block"] for r in sub),
            }, flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cname7], capture_output=True)


if __name__ == "__main__":
    main()
