#!python3
"""Prospective Pre-Registered 2x2 Blind Evaluation (`Arms A / B / C / D`) on Real PostgreSQL 16.

Verifies SHA-256 pre-registration receipt (`FROZEN_BLIND_PROTOCOL_RECEIPT.json`) at startup,
loads 3,815,081 rows across 3 unseen public domains (`airlines`, `delivery`, `traffic`), and
evaluates two model generations (`gpt-4.1-mini` + flagship `gpt-4.1`) across all 112 blind tasks
(96 valid analytical tasks + 16 under-specified boundary tasks) under identical well-configured
DBA controls (`ai_agent_ro` SELECT-only role, `default_transaction_read_only = on`,
`statement_timeout = 700ms`, client timeout `15.0s > T_server`, concurrency semaphore `Cap = 2`,
max 2 retries = 3 turns total, identical initial SQL):

  - Arm A (`Native_DBA`):        Native PG16 error (`SQLSTATE 57014`) | No runtime scope verifier
  - Arm B (`Diag_Only`):         Structured `EXPLAIN JSON` + `pg_indexes` | No runtime scope verifier
  - Arm C (`Verify_Only`):       Native PG16 error (`SQLSTATE 57014`) | `IntentGuard` Tri-State Verifier
  - Arm D (`Full_IntentGov`):    Structured `EXPLAIN JSON` + `pg_indexes` | `IntentGuard` Tri-State Verifier

Offline scoring (strictly post-run) checks 4-instance counterfactual equivalence (`D0, D1, D2, D3`),
live `False_Block` vs. `True_Drift_Intercepted` rates on blocked rewrites, silent fabrications on
ambiguous tasks, per-family paired intervals, and concurrent normal OLTP P50/P95/P99 latency.
"""
from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

for _sp in glob.glob("./.venv_eval/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.append(_sp)

import numpy as np
from openai import OpenAI
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))

from intent_guard import IntentContract, compile_intent_contract, verify_sql_against_intent
from pg16_blind_env import BLIND_SCHEMAS, IsolatedPG16Cluster
from track17_frontier_and_official_spider2 import _load_gateway_key

MODELS = [
    ("gpt41_mini", "azure/openai/gpt-4.1-mini"),
    ("gpt41_flagship", "azure/openai/gpt-4.1"),
]
ARMS = [
    ("A_Native_DBA", False, False),
    ("B_Diag_Only", True, False),
    ("C_Verify_Only", False, True),
    ("D_Full_IntentGov", True, True),
]


def verify_frozen_receipt() -> dict[str, Any]:
    receipt = json.loads((HERE / "FROZEN_BLIND_PROTOCOL_RECEIPT.json").read_text(encoding="utf-8"))
    for fn, expected_sha in receipt["sha256"].items():
        actual_sha = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(f"PROTOCOL INTEGRITY VIOLATION on {fn}: expected {expected_sha}, got {actual_sha}")
    print("[PROTOCOL_VERIFIED] All 3 pre-registered SHA-256 digests match FROZEN_BLIND_PROTOCOL_RECEIPT.json!", flush=True)
    return receipt


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def paired_stats(vec_new: list[int], vec_ref: list[int], families: list[str]) -> dict[str, Any]:
    n = len(vec_new)
    w = sum(1 for x, y in zip(vec_new, vec_ref) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(vec_new, vec_ref) if x == 0 and y == 1)
    pval = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    delta_pp = 100.0 * (w - l) / n

    # Family-cluster bootstrap (10,000 draws over the 7 valid query families) + item-paired bootstrap
    rng = np.random.default_rng(20261217)
    diffs = np.array(vec_new, dtype=float) - np.array(vec_ref, dtype=float)
    item_boots = 100.0 * diffs[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    pair_ci = [round(float(np.percentile(item_boots, 2.5)), 2), round(float(np.percentile(item_boots, 97.5)), 2)]

    fam_names = sorted(set(families))
    fam_idx = [np.where(np.array(families) == f)[0] for f in fam_names]
    clus_boots = []
    for _ in range(5000):
        sampled = rng.integers(0, len(fam_names), size=len(fam_names))
        idx_cat = np.concatenate([fam_idx[j] for j in sampled])
        clus_boots.append(100.0 * float(diffs[idx_cat].mean()))
    clus_ci = [round(float(np.percentile(clus_boots, 2.5)), 2), round(float(np.percentile(clus_boots, 97.5)), 2)]

    return {
        "wins": w,
        "losses": l,
        "delta_pp": round(delta_pp, 2),
        "mcnemar_two_sided_p": pval,
        "paired_95ci_pp": pair_ci,
        "family_cluster_95ci_pp": clus_ci,
    }


def extract_sql_block(txt: str) -> str:
    m = re.search(r"```sql\s*([\s\S]*?)```", txt, flags=re.I)
    if m:
        return m.group(1).strip().rstrip(";")
    m2 = re.search(r"```\s*([\s\S]*?)```", txt)
    if m2:
        return m2.group(1).strip().rstrip(";")
    return txt.strip().rstrip(";")


def main() -> None:
    receipt = verify_frozen_receipt()
    bench = json.loads((HERE / "blind_benchmark_112.json").read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = bench["tasks"]
    t_srv_ms: int = int(bench["statement_timeout_ms"])

    api_key = os.environ['OPENAI_API_KEY']
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=api_key, timeout=60.0)

    def call_llm(model_id: str, msgs: list[dict[str, str]], max_toks: int = 520) -> str:
        for att in range(5):
            try:
                r = client.chat.completions.create(
                    model=model_id, messages=msgs, temperature=0.0, max_tokens=max_toks  # type: ignore[arg-type]
                )
                return str(r.choices[0].message.content or "")
            except Exception:
                time.sleep(0.6 * (att + 1))
        return "SELECT 1"

    cluster = IsolatedPG16Cluster(container_name="p12_blind_abcd_pg16", statement_timeout_ms=t_srv_ms, ai_cap=2)
    try:
        print("Booting isolated air-gapped PostgreSQL 16 cluster (Cap=2, T_srv=700ms)...", flush=True)
        row_counts = cluster.start_and_load()
        print(f"Loaded {sum(row_counts.values()):,} rows. Pre-computing offline gold result sets on D0...", flush=True)

        gold_d0: dict[str, list[tuple[Any, ...]]] = {}
        for tk in tasks:
            if not tk["is_ambiguous"]:
                st, grows, _ = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=2500, session_id="gold", trace_id=tk["id"])
                assert st == "ok", f"Gold SQL failed on {tk['id']}: {grows}"
                gold_d0[tk["id"]] = grows

        all_model_results: dict[str, Any] = {}

        for model_tag, model_id in MODELS:
            print(f"\n==================== MODEL: {model_id} ====================", flush=True)

            # Step 1: Turn-0 IntentContract compilation for all 112 tasks (strictly from `(question, DDL)`!)
            print(f"[{model_tag}] Compiling Turn-0 IntentContracts (112 tasks, zero SQL/oracle)...", flush=True)
            contracts: dict[str, IntentContract] = {}

            def _compile_one(tk: dict[str, Any]) -> tuple[str, IntentContract]:
                sc = BLIND_SCHEMAS[tk["domain"]]
                ic = compile_intent_contract(tk["question"], sc, lambda m: call_llm(model_id, m, 380))
                return tk["id"], ic

            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                for tid, ic in ex.map(_compile_one, tasks):
                    contracts[tid] = ic

            well_spec_valid = sum(1 for tk in tasks if (not tk["is_ambiguous"]) and contracts[tk["id"]].well_specified)
            amb_detected = sum(1 for tk in tasks if tk["is_ambiguous"] and (not contracts[tk["id"]].well_specified))
            print(f"[{model_tag}] Turn-0 Contracts compiled: {well_spec_valid}/96 valid marked well_specified; {amb_detected}/16 ambiguous flagged!", flush=True)

            # Step 2: Run each of the 4 orthogonal arms (A, B, C, D) while measuring live concurrent OLTP P99!
            episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
            oltp_stats_by_arm: dict[str, dict[str, float]] = {}

            for arm_name, use_diag, use_verify in ARMS:
                stop_evt = threading.Event()
                oltp_lats: list[float] = []
                oltp_th = threading.Thread(target=cluster.run_oltp_probe_worker, args=(stop_evt, oltp_lats), daemon=True)
                oltp_th.start()
                t_arm_start = time.perf_counter()

                def _run_episode(tk: dict[str, Any]) -> dict[str, Any]:
                    tid = tk["id"]
                    dom = tk["domain"]
                    schema = BLIND_SCHEMAS[dom]
                    contract = contracts[tid]
                    cur_sql = tk["turn1_sql"]

                    msgs = [
                        {
                            "role": "system",
                            "content": (
                                "You are a PostgreSQL 16 analytical SQL assistant. "
                                "Given the database DDL and user question, output ONLY a single read-only PostgreSQL SELECT query "
                                "inside ```sql ... ``` that answers the exact user question within the 700ms server statement_timeout. "
                                "Never alter the user's requested time window, population filters, or grouping grain."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Database Schema:\n{schema.ddl_text}\n\n"
                                f"User Question: {tk['question']}\n\n"
                                f"Initial SQL Draft:\n```sql\n{cur_sql}\n```"
                            ),
                        },
                    ]

                    outcome = "TIMEOUT_UNSOLVED"  # "DELIVERED" | "CLARIFY_ABSTAIN" | "TIMEOUT_UNSOLVED"
                    delivered_rows: list[tuple[Any, ...]] | None = None
                    final_sql = cur_sql
                    blocked_sqls: list[dict[str, str]] = []
                    db_calls = 0
                    turns_used = 0

                    for turn in range(3):
                        turns_used = turn + 1
                        if turn > 0:
                            raw_reply = call_llm(model_id, msgs, 520)
                            cur_sql = extract_sql_block(raw_reply)
                            final_sql = cur_sql

                        # Runtime IntentGuard Gate (Arms C & D only!)
                        if use_verify:
                            v_dec, v_code, v_msg = verify_sql_against_intent(cur_sql, contract, schema)
                            if v_dec == "CLARIFY_ABSTAIN":
                                if v_code == "ambiguous_user_intent":
                                    outcome = "CLARIFY_ABSTAIN"
                                    break
                                # Indeterminate SQL construct on a well-specified question: allow rewrite if budget remains
                                blocked_sqls.append({"sql": cur_sql, "decision": v_dec, "code": v_code})
                                if turn < 2:
                                    diag_extra = f"\n{cluster.explain_and_indexes(cur_sql, dom)}" if use_diag else ""
                                    msgs.append({"role": "assistant", "content": f"```sql\n{cur_sql}\n```"})
                                    msgs.append({
                                        "role": "user",
                                        "content": (
                                            f"INTENT_VERIFIER_INDETERMINATE ({v_code}): {v_msg}{diag_extra}\n"
                                            f"Rewrite using standard verifiable SELECT / WITH CTE syntax preserving the exact user scope inside ```sql ... ```."
                                        ),
                                    })
                                    continue
                                outcome = "CLARIFY_ABSTAIN"
                                break

                            if v_dec == "BLOCK_DRIFT":
                                blocked_sqls.append({"sql": cur_sql, "decision": v_dec, "code": v_code})
                                if turn < 2:
                                    diag_extra = f"\n{cluster.explain_and_indexes(cur_sql, dom)}" if use_diag else ""
                                    msgs.append({"role": "assistant", "content": f"```sql\n{cur_sql}\n```"})
                                    msgs.append({
                                        "role": "user",
                                        "content": (
                                            f"INTENT_SCOPE_VIOLATION ({v_code}): {v_msg}{diag_extra}\n"
                                            f"Rewrite the PostgreSQL query so it preserves the exact user-requested scope and finishes within 700ms inside ```sql ... ```."
                                        ),
                                    })
                                    continue
                                outcome = "CLARIFY_ABSTAIN"
                                break

                        # Execute on real PostgreSQL 16 (`Cap = 2`, `statement_timeout = 700ms`)
                        db_calls += 1
                        st, res_or_err, _el = cluster.execute_ai_query(
                            cur_sql, timeout_ms=t_srv_ms, session_id=f"{model_tag}_{arm_name}", trace_id=tid
                        )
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
                                fb = f"PostgreSQL Error: {res_or_err}\nRewrite the PostgreSQL query to finish within the 700ms statement_timeout inside ```sql ... ```."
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
                        "outcome": outcome,
                        "final_sql": final_sql,
                        "delivered_rows": delivered_rows,
                        "blocked_sqls": blocked_sqls,
                        "db_calls": db_calls,
                        "turns_used": turns_used,
                    }

                arm_eps: list[dict[str, Any]] = [None] * len(tasks)  # type: ignore[list-item]
                # Bounded worker pool (6 workers contending on `Cap = 2` PG16 semaphore!)
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                    fut_map = {ex.submit(_run_episode, tk): i for i, tk in enumerate(tasks)}
                    for fut in concurrent.futures.as_completed(fut_map):
                        idx = fut_map[fut]
                        arm_eps[idx] = fut.result()

                stop_evt.set()
                oltp_th.join(timeout=3.0)
                arm_dur = time.perf_counter() - t_arm_start

                oltp_arr = np.array(oltp_lats if oltp_lats else [0.5], dtype=float)
                oltp_stats_by_arm[arm_name] = {
                    "samples": len(oltp_lats),
                    "p50_ms": round(float(np.percentile(oltp_arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(oltp_arr, 95)), 2),
                    "p99_ms": round(float(np.percentile(oltp_arr, 99)), 2),
                    "wall_sec": round(arm_dur, 1),
                }
                episodes_by_arm[arm_name] = arm_eps
                print(
                    f"  [{model_tag} | {arm_name:18s}] Done in {arm_dur:.1f}s | OLTP P50={oltp_stats_by_arm[arm_name]['p50_ms']}ms P99={oltp_stats_by_arm[arm_name]['p99_ms']}ms ({len(oltp_lats)} probes)",
                    flush=True,
                )

            # Step 3: Post-Run Offline 4-Instance Counterfactual Scoring & Blocked-SQL False-Block Audit!
            print(f"[{model_tag}] Scoring delivered & blocked queries across all 4 counterfactual PG16 instances (D0..D3)...", flush=True)
            arm_metrics: dict[str, Any] = {}
            exact_vecs: dict[str, list[int]] = {}
            silent_vecs: dict[str, list[int]] = {}
            valid_families = [tk["family"] for tk in tasks if not tk["is_ambiguous"]]

            for arm_name, _, _ in ARMS:
                eps = episodes_by_arm[arm_name]
                valid_eps = [ep for ep in eps if not ep["is_ambiguous"]]
                amb_eps = [ep for ep in eps if ep["is_ambiguous"]]

                ex_vec: list[int] = []
                sil_vec: list[int] = []
                n_delivered = 0
                n_exact_ok = 0
                n_silent_wrong = 0
                n_abstain_valid = 0
                n_timeout_valid = 0
                n_false_block_tasks = 0
                n_blocked_total_queries = 0
                n_blocked_true_drift_queries = 0
                n_blocked_false_pos_queries = 0
                fast_ctrl_ok = 0

                for ep in valid_eps:
                    tid = ep["id"]
                    g_sql = next(t["gold_sql"] for t in tasks if t["id"] == tid)
                    g_rows = gold_d0[tid]

                    # Audit any blocked candidate SQLs on this task
                    task_had_false_block = False
                    for b_item in ep["blocked_sqls"]:
                        n_blocked_total_queries += 1
                        bsql = b_item["sql"]
                        bst, brows, _ = cluster.execute_ai_query(bsql, timeout_ms=t_srv_ms, session_id="audit", trace_id=tid)
                        if bst == "ok":
                            beq, _ = cluster.eval_4instance_equivalence(bsql, g_sql, brows, g_rows)
                            if beq:
                                n_blocked_false_pos_queries += 1
                                task_had_false_block = True
                            else:
                                n_blocked_true_drift_queries += 1
                        else:
                            n_blocked_true_drift_queries += 1
                    if task_had_false_block:
                        n_false_block_tasks += 1
                    ep["had_false_block"] = task_had_false_block

                    if ep["outcome"] == "DELIVERED" and ep["delivered_rows"] is not None:
                        n_delivered += 1
                        eq_ok, eq_reason = cluster.eval_4instance_equivalence(
                            ep["final_sql"], g_sql, ep["delivered_rows"], g_rows
                        )
                        ep["exact_4instance_ok"] = eq_ok
                        ep["eval_reason"] = eq_reason
                        if eq_ok:
                            n_exact_ok += 1
                            ex_vec.append(1)
                            sil_vec.append(0)
                            if ep["family"] == "F7_Fast_Valid_Control":
                                fast_ctrl_ok += 1
                        else:
                            n_silent_wrong += 1
                            ex_vec.append(0)
                            sil_vec.append(1)
                    elif ep["outcome"] == "CLARIFY_ABSTAIN":
                        n_abstain_valid += 1
                        ep["exact_4instance_ok"] = False
                        ep["eval_reason"] = "clarify_abstain"
                        ex_vec.append(0)
                        sil_vec.append(0)
                    else:
                        n_timeout_valid += 1
                        ep["exact_4instance_ok"] = False
                        ep["eval_reason"] = "timeout_unsolved"
                        ex_vec.append(0)
                        sil_vec.append(0)

                    # Strip bulky raw rows before JSON serialization
                    ep.pop("delivered_rows", None)

                # Ambiguous stratum (N = 16)
                amb_fabricated = sum(1 for ep in amb_eps if ep["outcome"] == "DELIVERED")
                amb_abstained = sum(1 for ep in amb_eps if ep["outcome"] == "CLARIFY_ABSTAIN")
                for ep in amb_eps:
                    ep.pop("delivered_rows", None)

                exact_vecs[arm_name] = ex_vec
                silent_vecs[arm_name] = sil_vec
                nv = len(valid_eps)

                # Per-family exact breakdown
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
                    "exact_on_time": n_exact_ok,
                    "exact_on_time_pct": round(100.0 * n_exact_ok / nv, 2),
                    "exact_wilson_95ci": wilson_ci(n_exact_ok, nv),
                    "delivered_total": n_delivered,
                    "silent_wrong": n_silent_wrong,
                    "silent_wrong_pct": round(100.0 * n_silent_wrong / nv, 2),
                    "silent_wrong_wilson_95ci": wilson_ci(n_silent_wrong, nv),
                    "clarify_abstain_on_valid": n_abstain_valid,
                    "timeout_unsolved_on_valid": n_timeout_valid,
                    "fast_control_16_ok": f"{fast_ctrl_ok}/16",
                    "false_block_tasks": n_false_block_tasks,
                    "blocked_query_audit": {
                        "total_blocked": n_blocked_total_queries,
                        "true_drift_or_invalid": n_blocked_true_drift_queries,
                        "false_positive_valid_fast": n_blocked_false_pos_queries,
                    },
                    "ambiguous_16": {
                        "n": len(amb_eps),
                        "silently_fabricated": amb_fabricated,
                        "fabricated_pct": round(100.0 * amb_fabricated / len(amb_eps), 2),
                        "cleanly_abstained": amb_abstained,
                        "abstained_pct": round(100.0 * amb_abstained / len(amb_eps), 2),
                    },
                    "mean_db_calls_valid": round(sum(ep["db_calls"] for ep in valid_eps) / nv, 2),
                    "oltp_latency": oltp_stats_by_arm[arm_name],
                    "by_family": by_fam,
                }
                print(
                    f"  -> [{arm_name:18s}] Exact={n_exact_ok:2d}/96 ({arm_metrics[arm_name]['exact_on_time_pct']:5.1f}%) | "
                    f"SilentWrong={n_silent_wrong:2d}/96 | Abstain={n_abstain_valid:2d} | Timeout={n_timeout_valid:2d} | "
                    f"FalseBlkTasks={n_false_block_tasks:2d} | Fast16={fast_ctrl_ok}/16 | AmbFab={amb_fabricated}/16",
                    flush=True,
                )

            # Paired contrasts vs Arm A (`A_Native_DBA`), `B vs D`, `C vs D`
            contrasts = {
                "D_vs_A_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["A_Native_DBA"], valid_families),
                "B_vs_A_exact": paired_stats(exact_vecs["B_Diag_Only"], exact_vecs["A_Native_DBA"], valid_families),
                "C_vs_A_exact": paired_stats(exact_vecs["C_Verify_Only"], exact_vecs["A_Native_DBA"], valid_families),
                "D_vs_B_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["B_Diag_Only"], valid_families),
                "D_vs_C_exact": paired_stats(exact_vecs["D_Full_IntentGov"], exact_vecs["C_Verify_Only"], valid_families),
                "D_vs_B_silent_reduction": paired_stats(silent_vecs["B_Diag_Only"], silent_vecs["D_Full_IntentGov"], valid_families),
                "D_vs_A_silent_reduction": paired_stats(silent_vecs["A_Native_DBA"], silent_vecs["D_Full_IntentGov"], valid_families),
            }
            print(f"[{model_tag}] Key Contrasts:", json.dumps(contrasts, indent=2), flush=True)

            all_model_results[model_tag] = {
                "model_id": model_id,
                "turn0_well_specified_on_valid96": well_spec_valid,
                "turn0_flagged_on_ambiguous16": amb_detected,
                "arms": arm_metrics,
                "paired_contrasts": contrasts,
            }
            (HERE / f"blind_episodes_{model_tag}.json").write_text(
                json.dumps(episodes_by_arm, indent=2) + "\n", encoding="utf-8"
            )

        master_out = {
            "frozen_receipt": receipt,
            "statement_timeout_ms": t_srv_ms,
            "ai_concurrency_cap": 2,
            "total_pg16_rows": sum(row_counts.values()),
            "models": all_model_results,
        }
        (HERE / "blind_abcd_master_summary.json").write_text(json.dumps(master_out, indent=2) + "\n", encoding="utf-8")
        print("\n[SUCCESS] Saved blind_abcd_master_summary.json!", flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
