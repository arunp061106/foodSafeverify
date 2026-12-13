"""Tests for GroupShuffleSplit ML model, SHAP explanations, and verdict impact summary."""

from __future__ import annotations

from src.data_gen import load_synthetic_dataset
from src.impact import summarize_verdict_impact
from src.model import score_dataframe, train_and_evaluate


def test_model_split_by_sample_id_no_leakage_and_shap():
    df = load_synthetic_dataset()
    result = train_and_evaluate(df, save_artifact=True)
    metrics = result["metrics"]

    assert metrics["split_info"]["sample_id_overlap"] == 0
    assert metrics["split_info"]["train_rows"] + metrics["split_info"]["test_rows"] == len(df)
    assert len(metrics["global_shap_importance"]) == 11

    # Rules-only baseline & ML on rule-missed records are both honestly computed
    rules_base = metrics["rules_only_baseline"]
    ml_missed = metrics["ml_on_rule_missed"]
    combined = metrics["rules_plus_ml_combined"]

    assert 0.0 <= rules_base["precision"] <= 1.0
    assert 0.0 <= rules_base["recall"] <= 1.0
    assert 0.0 <= ml_missed["precision"] <= 1.0
    assert 0.0 <= ml_missed["recall"] <= 1.0
    # Combined recall must be >= rules-only recall
    assert combined["recall"] >= rules_base["recall"]


def test_verdict_impact_summary_and_single_row_shap():
    df = load_synthetic_dataset()
    result = train_and_evaluate(df, save_artifact=True)
    test_df = result["test_df"]

    impact = summarize_verdict_impact(test_df)
    assert impact["totals"]["total_unsafe_to_safe_flips"] > 0
    error_names = {r["error_type"] for r in impact["by_error_type"]}
    assert {"decimal_shift", "negative_value", "wrong_unit", "missing_value", "duplicate"} <= error_names

    # Verify SHAP explanations on flagship sample FS-1042
    flagship_sample = df[df["sample_id"] == "FS-1042"].copy()
    scored = score_dataframe(flagship_sample)
    aflatoxin_row = scored[scored["parameter"] == "Total Aflatoxins"].iloc[0]
    assert len(aflatoxin_row["shap_top_drivers"]) == 3
    assert 0.0 <= float(aflatoxin_row["ml_risk_score"]) <= 1.0
