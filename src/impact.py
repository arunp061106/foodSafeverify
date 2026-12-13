"""Verdict impact analysis: how errors flip SAFE/UNSAFE decisions and check coverage."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_gen import ERROR_TYPES


def summarize_verdict_impact(
    df_evaluated: pd.DataFrame,
    ml_flagged_col: str = "ml_flagged",
) -> dict[str, Any]:
    """Compute verdict flip counts per error type and detection coverage per check.

    Compares `true_verdict` (clean lab reality) against `naive_observed_verdict`
    (what an unvalidated spreadsheet or naive limit check would conclude).
    """
    required = {"error_type", "true_verdict", "naive_observed_verdict", "rule_flagged"}
    missing = required - set(df_evaluated.columns)
    if missing:
        raise ValueError(f"Missing columns for verdict impact analysis: {sorted(missing)}")

    has_ml = ml_flagged_col in df_evaluated.columns
    rows_out: list[dict[str, Any]] = []

    for err_type in [e for e in ERROR_TYPES if e != "none"]:
        sub = df_evaluated[df_evaluated["error_type"] == err_type]
        n_total = int(len(sub))
        if n_total == 0:
            continue

        unsafe_to_safe = int(
            ((sub["true_verdict"] == "UNSAFE") & (sub["naive_observed_verdict"] == "SAFE")).sum()
        )
        safe_to_unsafe = int(
            ((sub["true_verdict"] == "SAFE") & (sub["naive_observed_verdict"] == "UNSAFE")).sum()
        )
        to_indeterminate = int((sub["naive_observed_verdict"] == "INDETERMINATE").sum())
        total_flips = unsafe_to_safe + safe_to_unsafe + to_indeterminate

        caught_rules = int(sub["rule_flagged"].sum())
        caught_ml_only = (
            int((~sub["rule_flagged"] & sub[ml_flagged_col]).sum()) if has_ml else 0
        )
        caught_combined = (
            int((sub["rule_flagged"] | sub[ml_flagged_col]).sum()) if has_ml else caught_rules
        )
        missed_all = n_total - caught_combined

        # How many dangerous UNSAFE->SAFE flips each method catches
        u2s_mask = (sub["true_verdict"] == "UNSAFE") & (sub["naive_observed_verdict"] == "SAFE")
        u2s_caught_rules = int((u2s_mask & sub["rule_flagged"]).sum())
        u2s_caught_ml_only = int((u2s_mask & ~sub["rule_flagged"] & sub[ml_flagged_col]).sum()) if has_ml else 0

        rows_out.append(
            {
                "error_type": err_type,
                "total_errors": n_total,
                "unsafe_to_safe_flips": unsafe_to_safe,
                "safe_to_unsafe_flips": safe_to_unsafe,
                "to_indeterminate": to_indeterminate,
                "total_verdict_disruptions": total_flips,
                "caught_by_rules": caught_rules,
                "caught_by_ml_only": caught_ml_only,
                "caught_by_combined": caught_combined,
                "missed_by_all": missed_all,
                "unsafe_to_safe_caught_by_rules": u2s_caught_rules,
                "unsafe_to_safe_caught_by_ml_only": u2s_caught_ml_only,
            }
        )

    corrupted = df_evaluated[df_evaluated["error_type"] != "none"]
    totals = {
        "total_records": int(len(df_evaluated)),
        "total_corrupted": int(len(corrupted)),
        "total_unsafe_to_safe_flips": int(sum(r["unsafe_to_safe_flips"] for r in rows_out)),
        "total_safe_to_unsafe_flips": int(sum(r["safe_to_unsafe_flips"] for r in rows_out)),
        "total_to_indeterminate": int(sum(r["to_indeterminate"] for r in rows_out)),
        "caught_by_rules": int(sum(r["caught_by_rules"] for r in rows_out)),
        "caught_by_ml_only": int(sum(r["caught_by_ml_only"] for r in rows_out)),
        "caught_by_combined": int(sum(r["caught_by_combined"] for r in rows_out)),
        "missed_by_all": int(sum(r["missed_by_all"] for r in rows_out)),
    }
    return {"by_error_type": rows_out, "totals": totals}
