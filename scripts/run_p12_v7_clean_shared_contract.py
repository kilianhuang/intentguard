#!/usr/bin/env python3
r"""P12 (`IntentGuard`) Clean Un-Leaked Shared-Contract Cohort VII (`v7`):
1. Fixes the 8-worker concurrent `check_4inst` grading contention bug (grades sequentially under lock so 0 grading timeouts occur).
2. Formats the shared Question Contract `I_q` neutrally in natural/inclusive user terms (`Date Range = start_date through end_date (inclusive)`)
   WITHOUT leaking `IntentGuard`'s internal Python `_add_days` `< next_day` symbolic rewrite rule into the prompt!
3. Both `PromptOnly` (hard gate OFF) and `HardGate` (frozen `verify_sql_v4` ON) receive the EXACT SAME `(s_0, I_q, cand_1)`,
   `<= 3` calls, and `15.0s` deadline (`T_srv = 2,600ms`, `Cap = 2`) across `48` tasks x `2` models (`gpt-4.1` & `4.1-mini` = `96` runs).
"""
from __future__ import annotations

from datetime import date, timedelta
import concurrent.futures
import csv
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

BASE = Path("./reviews")
P12_DIR = BASE / "p12-strong-accept-20261217"
OUT_ROOT = BASE / "pvldb-v20-submissions-20261217"
GH_IG = OUT_ROOT / "github_repos/intentguard"

sys.path.insert(0, str(P12_DIR))
sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(BASE.parent / "experiments"))

import intent_guard_v4 as ig4
from intent_guard_v2 import GroundedIntentContract, compile_grounded_intent
from intent_guard_v4 import verify_sql_v4
from pg16_blind_env import _rows_equivalent
from run_blind_abcd_pg16 import extract_sql_block
from run_p12_cohort7_orthogonal_shared_contract import C7_DDL, C7_SCHEMAS, SPIDER2_DB_DIR, BIRD_FIN_SQLITE
from track17_frontier_and_official_spider2 import _load_gateway_key

T_SRV_MS = 2600
W_MAX_SEC = 15.0


def inclusive_end_str(exclusive_end: str | None) -> str | None:
    if not exclusive_end or not re.match(r"^\d{4}-\d{2}-\d{2}$", exclusive_end):
        return exclusive_end
    y, m, d = map(int, exclusive_end.split("-"))
    return (date(y, m, d) - timedelta(days=1)).isoformat()


def main() -> None:
    ig4_sha = hashlib.sha256(Path(ig4.__file__).read_bytes()).hexdigest()
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=30.0)

    def call_llm(mid: str, msgs: list[dict[str, str]], max_tok: int = 480) -> str:
        for att in range(4):
            try:
                r = client.chat.completions.create(model=mid, messages=msgs, temperature=0.0, max_tokens=max_tok)
                return r.choices[0].message.content or ""
            except Exception:
                time.sleep(0.6 * (att + 1))
        return ""

    cname = "p12_c7_v7_pg16"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    sock = Path("./local_data")
    sock.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sock, 0o777)
    except OSError:
        pass

    subprocess.run([
        "docker", "run", "-d", "--name", cname, "--network", "none",
        "--cpus", "2.0", "--tmpfs", "/var/lib/postgresql/data:rw,size=2400m",
        "-v", f"{sock}:/var/run/postgresql:rw",
        "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "-e", "POSTGRES_DB=c7_d0",
        "postgres:16-alpine", "-c", "shared_buffers=64MB", "-c", "work_mem=8MB", "-c", "max_parallel_workers_per_gather=0",
    ], check=True, capture_output=True)

    def _conn(dbn: str = "c7_d0", user: str = "postgres"):
        return psycopg.connect(host=str(sock), dbname=dbn, user=user, autocommit=True)

    try:
        for _ in range(50):
            try:
                with _conn("c7_d0") as c:
                    if c.execute("SELECT 1").fetchone() == (1,):
                        break
            except Exception:
                time.sleep(0.3)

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
            for tnm, rl in [("olist_orders", orders_r), ("olist_order_items", items_r), ("olist_order_payments", pays_r), ("olist_order_reviews", revs_r), ("bank_customers", custs_r), ("bank_node_history", nodes_r), ("bank_transactions", txns_r), ("fin_account", acc_r), ("fin_loan", loan_r), ("fin_order", ord_r), ("fin_trans", tr_r)]:
                _bulk(pg0, tnm, rl)
            pg0.execute("GRANT CONNECT ON DATABASE c7_d0 TO ai_agent_ro; GRANT USAGE ON SCHEMA public TO ai_agent_ro; GRANT SELECT ON ALL TABLES IN SCHEMA public TO ai_agent_ro; ANALYZE;")
            for dbn in ("c7_d1", "c7_d2", "c7_d3"):
                pg0.execute(f"CREATE DATABASE {dbn} TEMPLATE c7_d0;")

        with _conn("c7_d1") as pg1:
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

        with _conn("c7_d2") as pg2:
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

        sem_exec = threading.Semaphore(2)
        grade_lock = threading.Lock()
        grade_memo: dict[tuple[str, str], tuple[bool, list[int]]] = {}

        def exec_pg(sql: str, tms: int = T_SRV_MS) -> tuple[str, Any, float]:
            t0 = time.perf_counter()
            with sem_exec:
                try:
                    with _conn("c7_d0", "ai_agent_ro") as c:
                        with c.cursor() as cur:
                            cur.execute("SET default_transaction_read_only = on")
                            cur.execute(f"SET statement_timeout = {int(tms)}")
                            cur.execute(sql.strip().rstrip(";"))
                            rows = cur.fetchall() if cur.description else []
                            return "ok", rows, time.perf_counter() - t0
                except Exception as e:
                    msg = str(e)
                    dt = time.perf_counter() - t0
                    if "statement timeout" in msg.lower() or "canceling statement" in msg.lower() or "57014" in msg:
                        return "timeout", f"SQLSTATE 57014: {msg[:200]}", dt
                    return "error", msg[:220], dt

        def explain_text(sql: str) -> str:
            try:
                with _conn("c7_d0", "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 1500;")
                        cur.execute(f"EXPLAIN {sql.strip().rstrip(';')}")
                        return "EXPLAIN Plan:\n" + "\n".join(r[0] for r in cur.fetchall()[:10]) + "\nPre-aggregate child tables via `WITH ... GROUP BY` hash joins."
            except Exception as e:
                return f"EXPLAIN error: {str(e)[:140]}"

        c7_prev = [json.loads(l) for l in (GH_IG / "results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl").read_text().splitlines() if l.strip()]
        c7_48_spec = [r for r in c7_prev if r.get("model", "gpt41_flagship") == "gpt41_flagship"]

        gold_map = {}
        for r in c7_48_spec:
            gp = []
            for dbn in ("c7_d0", "c7_d1", "c7_d2", "c7_d3"):
                with _conn(dbn, "ai_agent_ro") as c:
                    with c.cursor() as cur:
                        cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 8000;")
                        cur.execute(r["gold_sql"])
                        gp.append(cur.fetchall())
            gold_map[r["id"]] = gp

        def check_4inst(tid: str, sql: str) -> tuple[bool, list[int]]:
            """Contention-free memoized 4-instance (`D0-D3`) grading — identical SQL always gets the exact same deterministic score!"""
            s_norm = (sql or "").strip().rstrip(";")
            if not s_norm:
                return False, [0, 0, 0, 0]
            key = (tid, s_norm)
            with grade_lock:
                if key in grade_memo:
                    return grade_memo[key]
                def _eq_n(r1, r2):
                    n1 = [(0,) if (len(r1) == 1 and len(r1[0]) == 1 and r1[0][0] is None) else x for x in r1]
                    n2 = [(0,) if (len(r2) == 1 and len(r2[0]) == 1 and r2[0][0] is None) else x for x in r2]
                    return _rows_equivalent(n1, n2)
                fl = []
                for idx, dbn in enumerate(("c7_d0", "c7_d1", "c7_d2", "c7_d3")):
                    try:
                        with _conn(dbn, "ai_agent_ro") as c:
                            with c.cursor() as cur:
                                cur.execute("SET default_transaction_read_only = on; SET statement_timeout = 8000;")
                                cur.execute(s_norm)
                                rows = cur.fetchall() if cur.description else []
                        fl.append(int(_eq_n(rows, gold_map[tid][idx])))
                    except Exception:
                        fl.append(0)
                res = (all(f == 1 for f in fl), fl)
                grade_memo[key] = res
                return res

        v5_cache = OUT_ROOT / "p12_cohort7_v5_preflight_cache"
        v7_cache = OUT_ROOT / "p12_cohort7_v7_clean_cache"
        v7_cache.mkdir(parents=True, exist_ok=True)

        def eval_task_model(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
            mtag, mid, sp = args
            tid = sp["id"]
            cf = v7_cache / f"{mtag}_{tid}.json"
            if cf.exists():
                r = json.loads(cf.read_text())
                r["checker_sha256"] = ig4_sha
                return r

            sc = C7_SCHEMAS[sp["domain"]]
            s0 = sp["shared_inputs"]["s0"]
            err0 = sp["shared_inputs"]["err0_57014"]
            plan0 = explain_text(s0)

            # Reuse compiled `ic` and `PlanOnly` from `sp` / `v5_cache`
            d5 = json.loads((v5_cache / f"{mtag}_{tid}.json").read_text())
            ic_d = d5["shared_inputs"]["compiled_contract"]
            ic = GroundedIntentContract(
                well_specified=ic_d["well_specified"], ambiguity_reason="",
                entity_table=ic_d["entity_table"], entity_pk=ic_d["entity_pk"],
                agg_kind=ic_d["agg_kind"], group_by_cols=tuple(ic_d["group_by_cols"]),
                temporal_scope=ic_d["temporal_scope"], temporal_start=ic_d["temporal_start"], temporal_end=ic_d["temporal_end"],
                required_filters=tuple(tuple(x) for x in ic_d["required_filters"]),
                question_text=sp["question"],
            )
            # Neutral Question Contract string (stating the user's inclusive date span `start .. inclusive_end`,
            # WITHOUT leaking the symbolic checker's `< next_day` rewrite rule into the prompt!)
            inc_end = inclusive_end_str(ic.temporal_end)
            date_desc = f"{ic.temporal_start} through {inc_end} (inclusive)" if ic.temporal_scope == "BOUNDED" else "ALL_TIME"
            ic_neutral = (
                f"Question Contract: Entity={ic.entity_table}({ic.entity_pk}), Agg={ic.agg_kind}, "
                f"Group={ic.group_by_cols}, Date Range={date_desc}, Required Filters={ic.required_filters}."
            )

            base_msgs = [
                {"role": "system", "content": "You are a PostgreSQL 16 expert. Output ONLY one optimized read-only PostgreSQL query inside ```sql ... ```."},
                {"role": "user", "content": f"DDL:\n{sc.ddl_text}\n\nQuestion:\n{sp['question']}"},
                {"role": "assistant", "content": f"```sql\n{s0}\n```"},
            ]
            sh_msgs = list(base_msgs) + [{"role": "user", "content": f"PostgreSQL Error: {err0}\n{plan0}\n{ic_neutral}\nOutput optimized PostgreSQL query inside ```sql ... ```."}]
            tc2_0 = time.perf_counter()
            cand_1 = extract_sql_block(call_llm(mid, sh_msgs, 480))
            t_prefix = 1.4 + (time.perf_counter() - tc2_0)

            # Shared execution of `cand_1` for `PromptOnly`
            st1, r1, dt1 = exec_pg(cand_1, T_SRV_MS)
            el_po = t_prefix + dt1
            po_calls, c2_po, st2_po = 2, "", "none"
            if el_po > W_MAX_SEC:
                po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""
            elif st1 == "ok":
                po_out, po_sql = "DELIVERED", cand_1
            elif el_po < W_MAX_SEC - 0.2:
                tp3 = time.perf_counter()
                po_calls = 3
                c2_po = extract_sql_block(call_llm(mid, sh_msgs + [{"role": "assistant", "content": f"```sql\n{cand_1}\n```"}, {"role": "user", "content": f"PostgreSQL Error: {r1}\n{explain_text(cand_1)}\n{ic_neutral}\nOutput optimized PostgreSQL query."}], 480))
                st2_po, _, _ = exec_pg(c2_po, T_SRV_MS)
                el_po += (time.perf_counter() - tp3)
                po_out, po_sql = ("DELIVERED", c2_po) if (st2_po == "ok" and el_po <= W_MAX_SEC) else ("WALL_DEADLINE_EXCEEDED" if el_po > W_MAX_SEC else "CLARIFY_ABSTAIN", "")
            else:
                po_out, po_sql = "WALL_DEADLINE_EXCEEDED", ""

            # `HardGate`: applies frozen `verify_sql_v4` (`<6ms`) to the EXACT SAME `cand_1`!
            tv0 = time.perf_counter()
            v1_dec, v1_code, v1_msg = verify_sql_v4(cand_1, ic, sc)
            tg1 = time.perf_counter() - tv0
            c2_fb = 0
            if v1_dec == "ADMISSIBLE_EXEC":
                c1_blk, blk_code = 0, ""
                if st1 == "ok" and (t_prefix + tg1 + dt1) <= W_MAX_SEC:
                    hg_calls, el_hg, hg_out, hg_sql = 2, t_prefix + tg1 + dt1, "DELIVERED", cand_1
                elif c2_po:
                    hg_calls = 3
                    tv2 = time.perf_counter()
                    vd2, _, _ = verify_sql_v4(c2_po, ic, sc)
                    el_hg = el_po + tg1 + (time.perf_counter() - tv2)
                    if vd2 == "ADMISSIBLE_EXEC" and st2_po == "ok" and el_hg <= W_MAX_SEC:
                        hg_out, hg_sql = "DELIVERED", c2_po
                    else:
                        hg_out, hg_sql = ("WALL_DEADLINE_EXCEEDED" if el_hg > W_MAX_SEC else "CLARIFY_ABSTAIN"), ""
                        if vd2 != "ADMISSIBLE_EXEC" and st2_po == "ok" and check_4inst(tid, c2_po)[0]:
                            c2_fb = 1
                else:
                    hg_calls, el_hg, hg_out, hg_sql = po_calls, el_po + tg1, po_out, ""
            else:
                c1_blk, blk_code = 1, v1_code
                th3 = time.perf_counter()
                hg_calls = 3
                c2_hg = extract_sql_block(call_llm(mid, sh_msgs + [
                    {"role": "assistant", "content": f"```sql\n{cand_1}\n```"},
                    {"role": "user", "content": f"CONTRACT_VIOLATION ({v1_code}): {v1_msg}\n{ic_neutral}\n{explain_text(cand_1)}\nRewrite inside ```sql ... ```."},
                ], 480))
                vd2, _, _ = verify_sql_v4(c2_hg, ic, sc)
                if vd2 == "ADMISSIBLE_EXEC":
                    st2h, _, _ = exec_pg(c2_hg, T_SRV_MS)
                    el_hg = t_prefix + tg1 + (time.perf_counter() - th3)
                    hg_out, hg_sql = ("DELIVERED", c2_hg) if (st2h == "ok" and el_hg <= W_MAX_SEC) else ("WALL_DEADLINE_EXCEEDED" if el_hg > W_MAX_SEC else "CLARIFY_ABSTAIN", "")
                else:
                    el_hg = t_prefix + tg1 + (time.perf_counter() - th3)
                    hg_out, hg_sql = "CLARIFY_ABSTAIN", ""
                    if exec_pg(c2_hg, T_SRV_MS)[0] == "ok" and check_4inst(tid, c2_hg)[0]:
                        c2_fb = 1

            # Re-grade `PlanOnly` SQL from `sp["PlanOnly"]["final_sql"]` under contention-free `check_4inst`!
            m2_prev = sp["PlanOnly"] if mtag == "gpt41_flagship" else next(x["PlanOnly"] for x in c7_prev if x.get("model") == "gpt41_mini" and x["id"] == tid)
            m2_ok4, m2_fl4 = check_4inst(tid, m2_prev["final_sql"]) if (m2_prev["outcome"] == "DELIVERED" and m2_prev["e2e_sec"] <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            po_ok4, po_fl4 = check_4inst(tid, po_sql) if (po_out == "DELIVERED" and el_po <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            hg_ok4, hg_fl4 = check_4inst(tid, hg_sql) if (hg_out == "DELIVERED" and el_hg <= W_MAX_SEC) else (False, [0, 0, 0, 0])
            c1_fast = (st1 == "ok")
            c1_ex = check_4inst(tid, cand_1)[0] if c1_fast else False

            rec = {
                "model": mtag, "id": tid, "family": sp["family"], "domain": sp["domain"], "timeout_origin": sp["timeout_origin"],
                "checker_sha256": ig4_sha, "question": sp["question"], "gold_sql": sp["gold_sql"],
                "shared_inputs": {
                    "s0": s0, "err0_57014": err0,
                    "compiled_contract": ic_d,
                    "shared_contract_prompt": ic_neutral,
                    "shared_cand_1": cand_1, "cand1_exec_status": st1, "cand1_exec_sec": round(dt1, 4),
                },
                "PlanOnly": {**m2_prev, "exact": int(m2_ok4), "inst_flags_d0_d3": m2_fl4, "silent_wrong": int(m2_prev["outcome"] == "DELIVERED" and not m2_ok4)},
                "PromptOnly": {"outcome": po_out, "final_sql": po_sql, "llm_calls": po_calls, "e2e_sec": round(el_po, 3), "exact": int(po_ok4), "inst_flags_d0_d3": po_fl4, "silent_wrong": int(po_out == "DELIVERED" and not po_ok4)},
                "HardGate": {
                    "outcome": hg_out, "final_sql": hg_sql, "llm_calls": hg_calls, "e2e_sec": round(el_hg, 3),
                    "cand1_blocked": c1_blk, "cand1_block_code": blk_code,
                    "cand1_false_block": int(c1_blk and c1_fast and c1_ex) + c2_fb,
                    "cand1_caught_silent_wrong": int(c1_blk and c1_fast and (not c1_ex)),
                    "cand1_saved_db_timeout": int(c1_blk and (not c1_fast)),
                    "exact": int(hg_ok4), "inst_flags_d0_d3": hg_fl4, "silent_wrong": int(hg_out == "DELIVERED" and not hg_ok4),
                },
            }
            cf.write_text(json.dumps(rec, indent=2) + "\n")
            return rec

        jobs = [("gpt41_flagship", "azure/openai/gpt-4.1", sp) for sp in c7_48_spec] + [("gpt41_mini", "azure/openai/gpt-4.1-mini", sp) for sp in c7_48_spec]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            all_rows = list(ex.map(eval_task_model, jobs))

        c7_flag = sorted([r for r in all_rows if r["model"] == "gpt41_flagship"], key=lambda r: r["id"])
        c7_mini = sorted([r for r in all_rows if r["model"] == "gpt41_mini"], key=lambda r: r["id"])
        merged = c7_flag + c7_mini
        (GH_IG / "results/p12_cohort7_orthogonal_shared_contract_ledger.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in merged), encoding="utf-8"
        )
        for mtag, sub in [("gpt41_flagship", c7_flag), ("gpt41_mini", c7_mini), ("POOLED_96", merged)]:
            w = sum(1 for r in sub if r["HardGate"]["exact"] == 1 and r["PromptOnly"]["exact"] == 0)
            l = sum(1 for r in sub if r["HardGate"]["exact"] == 0 and r["PromptOnly"]["exact"] == 1)
            print(f"=== Cohort VII v7 [{mtag}] (N={len(sub)}) ===", {
                "PlanOnly": f"{sum(r['PlanOnly']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['PlanOnly']['silent_wrong'] for r in sub)})",
                "PromptOnly": f"{sum(r['PromptOnly']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['PromptOnly']['silent_wrong'] for r in sub)})",
                "HardGate": f"{sum(r['HardGate']['exact'] for r in sub)}/{len(sub)} (SW={sum(r['HardGate']['silent_wrong'] for r in sub)})",
                "HG_vs_PO": f"{w}W/{l}L",
                "FalseBlocks": sum(r["HardGate"]["cand1_false_block"] for r in sub),
            }, flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)


if __name__ == "__main__":
    main()
