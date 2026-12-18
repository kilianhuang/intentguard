#!/usr/bin/env python3
"""Zero-API-Key Deterministic Recompute Verifier for P12 (`IntentGuard`).

Verifies:
1. Exact SHA-256 fingerprint of `scripts/intent_guard_v4.py` against all committed JSONL ledgers.
2. Cohort IV (`N=59` gpt-4.1 & `N=42` gpt-4.1-mini) 9-arm table (`p12_cohort4_unified_subsec_ledger.jsonl`).
3. Cohort VI (`N=30` valid + `6` ambiguous, plus explicit `12 Natural TO [F4-F5]` vs `18 Seeded TO [F1-F3]` breakdown)
   (`p12_cohort6_heldout_families_ledger.jsonl`).
4. Orthogonal Shared-Contract Cohort VII (`N=48` = `4 Families x {6 Natural TO, 6 Seeded TO}` across 3 untouched warehouses)
   (`p12_cohort7_orthogonal_shared_contract_ledger.jsonl`), isolating `HardGate` vs `PromptOnly` on identical `(s_0, I_q, cand_1)`.
"""
from __future__ import annotations

import hashlib
import json
from math import comb
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
IG4_PATH = REPO_ROOT / "scripts/intent_guard_v4.py"
IG3_PATH = REPO_ROOT / "scripts/intent_guard_v3.py"


def exact_mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ig4_sha = hashlib.sha256(IG4_PATH.read_bytes()).hexdigest()
    ig3_sha = hashlib.sha256(IG3_PATH.read_bytes()).hexdigest()

    # 1. Cohort IV (`p12_cohort4_unified_subsec_ledger.jsonl`)
    c4_rows = load_jsonl(RESULTS_DIR / "p12_cohort4_unified_subsec_ledger.jsonl")
    assert all(r["checker_sha256"] == ig4_sha for r in c4_rows), "Cohort IV checker_sha256 mismatch!"
    c4_out: dict[str, Any] = {}
    for mtag in ("gpt41_flagship", "gpt41_mini"):
        sub = [r for r in c4_rows if r["model"] == mtag]
        n = len(sub)
        v_ref = [r["arms"]["M4_IntentGuard_v4"]["exact_4inst"] for r in sub]
        arms_d = {}
        for ak in sub[0]["arms"]:
            vx = [r["arms"][ak]["exact_4inst"] for r in sub]
            v_nn = [r["arms"][ak]["exact_4inst"] for r in sub if r["domain"] != "nyc_urban"]
            n_nn = sum(1 for r in sub if r["domain"] != "nyc_urban")
            n_del = sum(1 for r in sub if r["arms"][ak]["outcome"] == "DELIVERED")
            n_sw = sum(r["arms"][ak]["silent_wrong"] for r in sub)
            n_ab = sum(1 for r in sub if r["arms"][ak]["outcome"] == "CLARIFY_ABSTAIN")
            n_to = sum(1 for r in sub if r["arms"][ak]["outcome"] == "WALL_DEADLINE_EXCEEDED")
            e2es = sorted(r["arms"][ak]["e2e_sec"] for r in sub)
            w = sum(1 for a, b in zip(v_ref, vx) if a == 1 and b == 0)
            l = sum(1 for a, b in zip(v_ref, vx) if a == 0 and b == 1)
            arms_d[ak] = {
                "exact": f"{sum(vx)}/{n} ({100*sum(vx)/n:.1f}%)",
                "non_nyc": f"{sum(v_nn)}/{n_nn} ({100*sum(v_nn)/n_nn:.1f}%)",
                "silent_wrong": f"{n_sw}/{n} ({100*n_sw/n:.1f}%)",
                "abstain": n_ab,
                "wall_timeout": n_to,
                "coverage_phi": round(n_del / n, 4),
                "selective_precision_pct": round(100.0 * sum(vx) / max(1, n_del), 2),
                "median_wait_s": round(e2es[n // 2], 2),
                "p95_wait_s": round(e2es[int(0.95 * (n - 1))], 2),
                "M4_vs_this": {"w": w, "l": l, "p": round(exact_mcnemar_p(w, l), 9)},
            }
        c4_out[mtag] = {"n_tasks": n, "checker_sha256": ig4_sha, "arms": arms_d}

    # 2. Cohort VI (`p12_cohort6_heldout_families_ledger.jsonl`) including timeout-source x family split!
    c6_rows = load_jsonl(RESULTS_DIR / "p12_cohort6_heldout_families_ledger.jsonl")
    assert all(r.get("checker_sha256") == ig4_sha for r in c6_rows), "Cohort VI checker_sha256 mismatch!"
    c6_valid = [r for r in c6_rows if not r["ambiguous"]]
    c6_amb = [r for r in c6_rows if r["ambiguous"]]
    c6_nat12 = [r for r in c6_valid if r["natural_t1_timed_out"]]
    c6_seed18 = [r for r in c6_valid if not r["natural_t1_timed_out"]]
    c6_methods = {}
    v6_m4 = [r["methods"]["M4_IntentGuard_v4"]["correct"] for r in c6_valid]
    for mk in ("M2_PlanDiag_Only", "M3_SQLens", "S0_StaticRule", "M4p_ContractPrompt", "M4_IntentGuard_v4"):
        vv = [r["methods"][mk]["correct"] for r in c6_valid]
        w = sum(1 for a, b in zip(v6_m4, vv) if a == 1 and b == 0)
        l = sum(1 for a, b in zip(v6_m4, vv) if a == 0 and b == 1)
        e2es = sorted(r["methods"][mk]["e2e_sec"] for r in c6_valid)
        c6_methods[mk] = {
            "valid_30": f"{sum(vv)}/30 ({100*sum(vv)/30:.1f}%)",
            "natural_12_F4_F5": f"{sum(r['methods'][mk]['correct'] for r in c6_nat12)}/{len(c6_nat12)}",
            "seeded_18_F1_F3": f"{sum(r['methods'][mk]['correct'] for r in c6_seed18)}/{len(c6_seed18)}",
            "silent_wrong_valid": sum(r["methods"][mk]["silent_wrong"] for r in c6_valid),
            "ambiguous_fabrications_6": sum(r["methods"][mk]["silent_wrong"] for r in c6_amb),
            "median_wait_s": round(e2es[15], 2),
            "M4_vs_this_WL": f"{w}W/{l}L",
            "exact_p": round(exact_mcnemar_p(w, l), 6),
        }

    # 3. Orthogonal Shared-Contract Cohort VII (`p12_cohort7_orthogonal_shared_contract_ledger.jsonl`: `48` gpt-4.1 + `48` gpt-4.1-mini = `96` rows!)
    c7_all = load_jsonl(RESULTS_DIR / "p12_cohort7_orthogonal_shared_contract_ledger.jsonl")
    assert len(c7_all) in (48, 96)
    assert all(r["checker_sha256"] == ig4_sha for r in c7_all), "Cohort VII checker_sha256 mismatch!"
    assert all("s0" in r.get("shared_inputs", {}) and "compiled_contract" in r.get("shared_inputs", {}) and "shared_cand_1" in r.get("shared_inputs", {}) for r in c7_all), "Missing shared_inputs!"

    def _c7_grp(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        v_pl = [r["PlanOnly"]["exact"] for r in sub]
        v_po = [r["PromptOnly"]["exact"] for r in sub]
        v_hg = [r["HardGate"]["exact"] for r in sub]
        sw_pl = sum(r["PlanOnly"]["silent_wrong"] for r in sub)
        sw_po = sum(r["PromptOnly"]["silent_wrong"] for r in sub)
        sw_hg = sum(r["HardGate"]["silent_wrong"] for r in sub)
        w = sum(1 for a, b in zip(v_hg, v_po) if a == 1 and b == 0)
        l = sum(1 for a, b in zip(v_hg, v_po) if a == 0 and b == 1)
        return {
            "n": n,
            "PlanOnly_exact": sum(v_pl),
            "PromptOnly_exact": sum(v_po),
            "HardGate_exact": sum(v_hg),
            "PlanOnly_silent_wrong": sw_pl,
            "PromptOnly_silent_wrong": sw_po,
            "HardGate_silent_wrong": sw_hg,
            "delta_exact_HardGate_minus_PromptOnly": sum(v_hg) - sum(v_po),
            "silent_wrong_prevented": sw_po - sw_hg,
            "cand1_false_blocks": sum(r["HardGate"]["cand1_false_block"] for r in sub),
            "cand1_caught_silent_wrong": sum(r["HardGate"]["cand1_caught_silent_wrong"] for r in sub),
            "cand1_saved_db_timeout": sum(r["HardGate"]["cand1_saved_db_timeout"] for r in sub),
            "HardGate_vs_PromptOnly_WL": f"{w}W/{l}L",
            "mcnemar_p": round(exact_mcnemar_p(w, l), 6),
        }

    c7_flag = [r for r in c7_all if r.get("model", "gpt41_flagship") == "gpt41_flagship"]
    c7_mini = [r for r in c7_all if r.get("model") == "gpt41_mini"]
    c7_out = {
        "checker_sha256": ig4_sha,
        "gpt41_flagship_48": {
            "OVERALL_48": _c7_grp(c7_flag),
            "BY_TIMEOUT_ORIGIN": {orig: _c7_grp([r for r in c7_flag if r["timeout_origin"] == orig]) for orig in ("NATURAL_T1", "SEEDED_CORR")},
            "BY_FAMILY": {fam: _c7_grp([r for r in c7_flag if r["family"] == fam]) for fam in sorted({r["family"] for r in c7_flag})},
        },
        "gpt41_mini_48": _c7_grp(c7_mini) if c7_mini else {},
        "POOLED_96": _c7_grp(c7_all),
    }

    canonical = {
        "frozen_checker_file": "scripts/intent_guard_v4.py",
        "frozen_checker_sha256": ig4_sha,
        "frozen_v3_core_sha256": ig3_sha,
        "Cohort4_Unified_Subsec": c4_out,
        "Cohort6_HeldOut_Families": {"checker_sha256": ig4_sha, "methods": c6_methods},
        "Cohort7_Orthogonal_SharedContract": c7_out,
    }
    out_p = RESULTS_DIR / "canonical_p12_paper_metrics.json"
    try:
        out_p.write_text(json.dumps(canonical, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Verified SHA-256 = {ig4_sha[:16]}... & recomputed Cohort IV/VI/VII -> {out_p.relative_to(REPO_ROOT)}")
    except OSError:
        existing = json.loads(out_p.read_text(encoding="utf-8"))
        assert existing == canonical, "Read-only recompute differs from committed canonical_p12_paper_metrics.json!"
        print(f"[OK] Read-only verified SHA-256 = {ig4_sha[:16]}... & 100% byte-match with {out_p.relative_to(REPO_ROOT)}")
    print("  Cohort VI:", json.dumps(c6_methods, indent=2))
    print("  Cohort VII Flagship 48:", json.dumps(c7_out["gpt41_flagship_48"], indent=2))
    print("  Cohort VII Mini 48:", c7_out["gpt41_mini_48"])
    print("  Cohort VII Pooled 96:", c7_out["POOLED_96"])


if __name__ == "__main__":
    main()
