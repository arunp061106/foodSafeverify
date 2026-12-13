"""Tests for synthetic dataset generation, error injection, and deterministic rules."""

from __future__ import annotations

import pandas as pd

from src.config import load_limit_specs
from src.data_gen import (
    FLAGSHIP_SAMPLE_ID,
    build_and_save_dataset,
    generate_clean_dataset,
    inject_errors,
)
from src.rules import compute_deterministic_verdict, evaluate_rules


def test_limit_specs_honesty():
    specs = load_limit_specs()
    assert len(specs) == 20
    official = [s for s in specs if s.is_official_fssai]
    illustrative = [s for s in specs if not s.is_official_fssai]
    assert len(official) >= 6
    for s in official:
        assert "FSSAI" in s.citation
    for s in illustrative:
        assert s.citation == "illustrative"


def test_synthetic_dataset_5000_rows_and_all_errors():
    df = build_and_save_dataset()
    assert len(df) == 5000
    assert df["is_synthetic"].all()

    error_counts = df["error_type"].value_counts().to_dict()
    for required in ("none", "missing_value", "negative_value", "duplicate", "wrong_unit", "decimal_shift"):
        assert error_counts.get(required, 0) > 0, f"Missing error type: {required}"

    # Verify flagship example FS-1042 Total Aflatoxins flips UNSAFE -> SAFE
    flagship = df[(df["sample_id"] == FLAGSHIP_SAMPLE_ID) & (df["parameter"] == "Total Aflatoxins")]
    assert len(flagship) == 1
    row = flagship.iloc[0]
    assert row["true_value"] == 42.0
    assert row["value"] == 4.2
    assert row["true_verdict"] == "UNSAFE"
    assert row["naive_observed_verdict"] == "SAFE"


def test_deterministic_verdict_never_guesses():
    assert compute_deterministic_verdict(None, "ug/kg", 30.0, "ug/kg")[0] == "INDETERMINATE"
    assert compute_deterministic_verdict(-5.0, "ug/kg", 30.0, "ug/kg")[0] == "INVALID"
    assert compute_deterministic_verdict(42.0, "ug/kg", 30.0, "ug/kg")[0] == "UNSAFE"
    assert compute_deterministic_verdict(4.2, "ug/kg", 30.0, "ug/kg")[0] == "SAFE"
    # Unit conversion: 0.042 mg/kg == 42.0 ug/kg > 30 ug/kg -> UNSAFE
    verdict, norm_val = compute_deterministic_verdict(0.042, "mg/kg", 30.0, "ug/kg")
    assert verdict == "UNSAFE"
    assert abs(norm_val - 42.0) < 1e-6


def test_rules_catch_obvious_errors_and_preserve_verdict_determinism():
    clean = generate_clean_dataset(n_samples=60, seed=7)
    corrupted = inject_errors(clean, target_total_rows=250, seed=7)
    evaluated = evaluate_rules(corrupted)

    missing_rows = evaluated[evaluated["error_type"] == "missing_value"]
    assert missing_rows["rule_flagged"].all()
    assert (missing_rows["deterministic_verdict"] == "INDETERMINATE").all()

    negative_rows = evaluated[evaluated["error_type"] == "negative_value"]
    assert negative_rows["rule_flagged"].all()
    assert (negative_rows["deterministic_verdict"] == "INVALID").all()

    dup_rows = evaluated[evaluated["error_type"] == "duplicate"]
    assert dup_rows["rule_flagged"].all()
