#!python3
"""Prospective Execution of Project-Virgin Blind Cohort II (`f1`, `soccer`, `retail` — 1.81M rows)
+ Controlled Verifier Ablation (`IntentGuard-Closed v1` vs. `IntentGuard-Grounded v2`) on Cohort I.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import glob
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

for _sp in glob.glob("./.venv_eval/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.append(_sp)

import numpy as np
from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))

from intent_guard_v2 import GroundedIntentContract, SchemaMeta, compile_grounded_intent, verify_sql_against_grounded_intent
from pg16_blind_env import BLIND_SCHEMAS, IsolatedPG16Cluster
from run_blind_abcd_pg16 import ARMS, MODELS, extract_sql_block, paired_stats, wilson_ci
from track17_frontier_and_official_spider2 import _load_gateway_key
from virgin_cohort2_env_and_build import VIRGIN_SCHEMAS, VirginCohort2PG16Cluster


def verify_c2_receipt() -> dict[str, Any]:
    receipt = json.loads((HERE / "FROZEN_VIRGIN_COHORT2_RECEIPT.json").read_text(encoding="utf-8"))
    for fn, exp_sha in receipt["sha256"].items():
        act = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        if act != exp_sha:
            raise RuntimeError(f"RECEIPT MISMATCH on {fn}: expected {exp_sha}, got {act}")
    print("[COHORT2_RECEIPT_VERIFIED] Pre-registered SHA-256 digests match byte-for-byte!", flush=True)
    return receipt


def run_suite_on_cluster(
    suite_label: str,
    cluster: Any,
    schemas: dict[str, SchemaMeta],
    tasks: list[dict[str, Any]],
    t_srv_ms: int,
    arms_to_run: list[tuple[str, bool, bool]],
    call_llm_fn: Any,
) -> dict[str, Any]:
    gold_d0: dict[str, list[tuple[Any, ...]]] = {}
    for tk in tasks:
        if not tk["is_ambiguous"]:
            st, grows, _ = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=2500, session_id="gold", trace_id=tk["id"])
            assert st == "ok", f"Gold failed on {tk['id']}: {grows}"
            gold_d0[tk["id"]] = grows

    suite_results: dict[str, Any] = {}
    valid_families = [tk["family"] for tk in tasks if not tk["is_ambiguous"]]

    for model_tag, model_id in MODELS:
        print(f"\n=== [{suite_label}] MODEL: {model_id} ===", flush=True)
        contracts: dict[str, GroundedIntentContract] = {}

        def _comp(tk: dict[str, Any]) -> tuple[str, GroundedIntentContract]:
            sc = schemas[tk["domain"]]
            ic = compile_grounded_intent(tk["question"], sc, lambda m: call_llm_fn(model_id, m, 380))
            return tk["id"], ic

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for tid, ic in ex.map(_comp, tasks):
                contracts[tid] = ic

        nv_total = sum(1 for tk in tasks if not tk["is_ambiguous"])
        na_total = sum(1 for tk in tasks if tk["is_ambiguous"])
        ws_ok = sum(1 for tk in tasks if (not tk["is_ambiguous"]) and contracts[tk["id"]].well_specified)
        amb_ok = sum(1 for tk in tasks if tk["is_ambiguous"] and (not contracts[tk["id"]].well_specified))
        print(f"  [{model_tag}] Turn-0 GroundedIntentContracts: {ws_ok}/{nv_total} valid well_specified; {amb_ok}/{na_total} ambiguous flagged!", flush=True)

        episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
        oltp_by_arm: dict[str, dict[str, float]] = {}

        for arm_name, use_diag, use_verify in arms_to_run:
            stop_evt = threading.Event()
            oltp_lats: list[float] = []
            oltp_th = threading.Thread(target=cluster.run_oltp_probe_worker, args=(stop_evt, oltp_lats), daemon=True)
            oltp_th.start()
            t0_arm = time.perf_counter()

            def _run_ep(tk: dict[str, Any]) -> dict[str, Any]:
                tid = tk["id"]
                dom = tk["domain"]
                schema = schemas[dom]
                contract = contracts[tid]
                cur_sql = tk["turn1_sql"]

                msgs = [
                    {
                        "role": "system",
                        "content": (
                            f"You are a PostgreSQL 16 analytical SQL assistant. "
                            f"Given the database DDL and user question, output ONLY a single read-only PostgreSQL SELECT query "
                            f"inside ```sql ... ``` that answers the exact user question within the {t_srv_ms}ms server statement_timeout. "
                            f"Never alter the user's requested time window, population filters, or grouping grain."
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

                outcome = "TIMEOUT_UNSOLVED"
                delivered_rows = None
                final_sql = cur_sql
                blocked_sqls: list[dict[str, str]] = []
                db_calls = 0

                for turn in range(3):
                    if turn > 0:
                        cur_sql = extract_sql_block(call_llm_fn(model_id, msgs, 520))
                        final_sql = cur_sql

                    if use_verify:
                        v_dec, v_code, v_msg = verify_sql_against_grounded_intent(cur_sql, contract, schema)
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
                                    "content": f"INTENT_SCOPE_VIOLATION ({v_code}): {v_msg}{dex}\nRewrite preserving the exact user-requested scope within {t_srv_ms}ms inside ```sql ... ```.",
                                })
                                continue
                            outcome = "CLARIFY_ABSTAIN"
                            break

                    db_calls += 1
                    st, res_or_err, _el = cluster.execute_ai_query(cur_sql, timeout_ms=t_srv_ms, session_id=f"{model_tag}_{arm_name}", trace_id=tid)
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
                            fb = f"PostgreSQL Error: {res_or_err}\nRewrite the PostgreSQL query to finish within the {t_srv_ms}ms statement_timeout inside ```sql ... ```."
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

        for arm_name, _, _ in arms_to_run:
            eps = episodes_by_arm[arm_name]
            valid_eps = [ep for ep in eps if not ep["is_ambiguous"]]
            amb_eps = [ep for ep in eps if ep["is_ambiguous"]]

            ex_vec, sil_vec = [], []
            n_deliv = n_ex = n_sil = n_abs = n_to = n_fb_tasks = n_blk_tot = n_blk_true = n_blk_fp = fast_ok = 0

            for ep in valid_eps:
                tid = ep["id"]
                g_sql = next(t["gold_sql"] for t in tasks if t["id"] == tid)
                g_rows = gold_d0[tid]

                had_fb = False
                for b_it in ep["blocked_sqls"]:
                    n_blk_tot += 1
                    bst, brows, _ = cluster.execute_ai_query(b_it["sql"], timeout_ms=t_srv_ms, session_id="aud", trace_id=tid)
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
                        if "Fast_Valid_Control" in ep["family"]:
                            fast_ok += 1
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
            nv = len(valid_eps)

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
                "fast_control_16_ok": f"{fast_ok}/16",
                "false_block_tasks": n_fb_tasks,
                "blocked_query_audit": {
                    "total_blocked": n_blk_tot,
                    "true_drift_or_invalid": n_blk_true,
                    "false_positive_valid_fast": n_blk_fp,
                },
                "ambiguous_16": {
                    "n": len(amb_eps),
                    "silently_fabricated": amb_fab,
                    "fabricated_pct": round(100.0 * amb_fab / len(amb_eps), 2),
                    "cleanly_abstained": amb_abs,
                    "abstained_pct": round(100.0 * amb_abs / len(amb_eps), 2),
                },
                "mean_db_calls_valid": round(sum(ep["db_calls"] for ep in valid_eps) / nv, 2),
                "oltp_latency": oltp_by_arm[arm_name],
                "by_family": by_fam,
            }
            print(
                f"  -> [{arm_name:18s}] Exact={n_ex:2d}/{nv} ({arm_metrics[arm_name]['exact_on_time_pct']:5.1f}%) | "
                f"SilentWrong={n_sil:2d}/{nv} | Abstain={n_abs:2d} | Timeout={n_to:2d} | "
                f"FalseBlk={n_fb_tasks:2d} | Fast16={fast_ok}/16 | AmbFab={amb_fab}/16",
                flush=True,
            )

        suite_results[model_tag] = {
            "model_id": model_id,
            "turn0_well_specified_valid": ws_ok,
            "turn0_flagged_ambiguous": amb_ok,
            "arms": arm_metrics,
            "exact_vecs": exact_vecs,
            "silent_vecs": silent_vecs,
            "valid_families": valid_families,
            "episodes": episodes_by_arm,
        }
    return suite_results


def main() -> None:
    receipt_c2 = verify_c2_receipt()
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

    # 1. Run Prospective Project-Virgin Cohort II (`f1`, `soccer`, `retail`) across all 4 arms (A, B, C, D)
    c2_bench = json.loads((HERE / "virgin_cohort2_96.json").read_text(encoding="utf-8"))
    c2_cluster = VirginCohort2PG16Cluster(container_name="p12_run_c2_pg16", statement_timeout_ms=int(c2_bench["statement_timeout_ms"]), ai_cap=2)
    try:
        print("Booting Cohort II PG16 cluster (`f1`, `soccer`, `retail`)...", flush=True)
        c2_counts = c2_cluster.start_and_load()
        c2_raw = run_suite_on_cluster("VIRGIN_COHORT2", c2_cluster, VIRGIN_SCHEMAS, c2_bench["tasks"], int(c2_bench["statement_timeout_ms"]), ARMS, call_llm)
    finally:
        c2_cluster.close()

    c2_summary: dict[str, Any] = {}
    for mtag, mdata in c2_raw.items():
        ev = mdata["exact_vecs"]
        sv = mdata["silent_vecs"]
        vf = mdata["valid_families"]
        contrasts = {
            "D_vs_A_exact": paired_stats(ev["D_Full_IntentGov"], ev["A_Native_DBA"], vf),
            "B_vs_A_exact": paired_stats(ev["B_Diag_Only"], ev["A_Native_DBA"], vf),
            "C_vs_A_exact": paired_stats(ev["C_Verify_Only"], ev["A_Native_DBA"], vf),
            "D_vs_B_exact": paired_stats(ev["D_Full_IntentGov"], ev["B_Diag_Only"], vf),
            "D_vs_C_exact": paired_stats(ev["D_Full_IntentGov"], ev["C_Verify_Only"], vf),
            "D_vs_A_silent_reduction": paired_stats(sv["A_Native_DBA"], sv["D_Full_IntentGov"], vf),
            "D_vs_B_silent_reduction": paired_stats(sv["B_Diag_Only"], sv["D_Full_IntentGov"], vf),
        }
        print(f"[COHORT2 {mtag}] Contrasts:", json.dumps(contrasts, indent=2), flush=True)
        (HERE / f"virgin_c2_episodes_{mtag}.json").write_text(json.dumps(mdata["episodes"], indent=2) + "\n", encoding="utf-8")
        c2_summary[mtag] = {
            "model_id": mdata["model_id"],
            "turn0_well_specified_valid80": mdata["turn0_well_specified_valid"],
            "turn0_flagged_ambiguous16": mdata["turn0_flagged_ambiguous"],
            "arms": mdata["arms"],
            "paired_contrasts": contrasts,
        }

    (HERE / "virgin_cohort2_master_summary.json").write_text(json.dumps({
        "frozen_receipt": receipt_c2,
        "statement_timeout_ms": c2_bench["statement_timeout_ms"],
        "total_pg16_rows": sum(c2_counts.values()),
        "models": c2_summary,
    }, indent=2) + "\n", encoding="utf-8")

    # 2. Run `C_v2` & `D_v2` on Cohort I (`airlines`, `delivery`, `traffic`) to complete the v1-vs-v2 Verifier Ablation!
    c1_bench = json.loads((HERE / "blind_benchmark_112.json").read_text(encoding="utf-8"))
    c1_schemas_typed = {
        "airlines": dataclasses.replace(BLIND_SCHEMAS["airlines"], temporal_cols={"book_date": "timestamp", "scheduled_departure": "timestamp"}),
        "delivery": dataclasses.replace(BLIND_SCHEMAS["delivery"], temporal_cols={"order_created_date": "date", "order_created_year": "year_int", "order_created_month": "month_int"}),
        "traffic": dataclasses.replace(BLIND_SCHEMAS["traffic"], temporal_cols={"collision_date": "date"}),
    }
    c1_cluster = IsolatedPG16Cluster(container_name="p12_c1_v2ablation_pg16", statement_timeout_ms=int(c1_bench["statement_timeout_ms"]), ai_cap=2)
    try:
        print("\nBooting Cohort I PG16 cluster for Verifier v1-vs-v2 Ablation...", flush=True)
        c1_cluster.start_and_load()
        c1_v2_raw = run_suite_on_cluster(
            "COHORT1_V2_ABLATION",
            c1_cluster,
            c1_schemas_typed,
            c1_bench["tasks"],
            int(c1_bench["statement_timeout_ms"]),
            [("C_Verify_v2", False, True), ("D_Full_IntentGov_v2", True, True)],
            call_llm,
        )
    finally:
        c1_cluster.close()

    # Merge Cohort I v1 (`A`, `B`, `C_v1`, `D_v1`) with `C_v2`, `D_v2` for exact paired comparison!
    c1_v1_master = json.loads((HERE / "blind_abcd_master_summary.json").read_text(encoding="utf-8"))
    c1_ablation_out: dict[str, Any] = {}
    for mtag, mdata in c1_v2_raw.items():
        v1_eps = json.loads((HERE / f"blind_episodes_{mtag}.json").read_text(encoding="utf-8"))
        a_ex = [int(bool(ep.get("exact_4instance_ok"))) for ep in v1_eps["A_Native_DBA"] if not ep["is_ambiguous"]]
        b_ex = [int(bool(ep.get("exact_4instance_ok"))) for ep in v1_eps["B_Diag_Only"] if not ep["is_ambiguous"]]
        d1_ex = [int(bool(ep.get("exact_4instance_ok"))) for ep in v1_eps["D_Full_IntentGov"] if not ep["is_ambiguous"]]
        a_sil = [int(ep["outcome"] == "DELIVERED" and not ep.get("exact_4instance_ok")) for ep in v1_eps["A_Native_DBA"] if not ep["is_ambiguous"]]

        c2_ex = mdata["exact_vecs"]["C_Verify_v2"]
        d2_ex = mdata["exact_vecs"]["D_Full_IntentGov_v2"]
        d2_sil = mdata["silent_vecs"]["D_Full_IntentGov_v2"]
        vf1 = mdata["valid_families"]

        ab_contrasts = {
            "D_v2_vs_A_exact": paired_stats(d2_ex, a_ex, vf1),
            "C_v2_vs_A_exact": paired_stats(c2_ex, a_ex, vf1),
            "D_v2_vs_B_exact": paired_stats(d2_ex, b_ex, vf1),
            "D_v2_vs_D_v1_exact": paired_stats(d2_ex, d1_ex, vf1),
            "D_v2_vs_A_silent_reduction": paired_stats(a_sil, d2_sil, vf1),
        }
        print(f"[COHORT1 ABLATION {mtag}] Contrasts:", json.dumps(ab_contrasts, indent=2), flush=True)
        c1_ablation_out[mtag] = {
            "v1_arms": c1_v1_master["models"][mtag]["arms"],
            "v2_arms": mdata["arms"],
            "contrasts": ab_contrasts,
        }
        (HERE / f"cohort1_v2_episodes_{mtag}.json").write_text(json.dumps(mdata["episodes"], indent=2) + "\n", encoding="utf-8")

    (HERE / "cohort1_verifier_ablation_summary.json").write_text(json.dumps(c1_ablation_out, indent=2) + "\n", encoding="utf-8")
    print("\n[ALL_EXPERIMENTS_COMPLETE] Saved virgin_cohort2_master_summary.json & cohort1_verifier_ablation_summary.json!", flush=True)


if __name__ == "__main__":
    main()
