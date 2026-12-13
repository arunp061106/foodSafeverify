"""Synthetic food lab dataset generator and controlled error injector.

Produces ~5,000 synthetic lab records grouped by sample_id so train/test splits
never leak sample-level contamination signals.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, RANDOM_SEED, LimitSpec, load_limit_specs

ERROR_TYPES = (
    "none",
    "missing_value",
    "negative_value",
    "duplicate",
    "wrong_unit",
    "decimal_shift",
)

FLAGSHIP_SAMPLE_ID = "FS-1042"


def _round_lab_value(val: float) -> float:
    if val >= 10:
        return round(val, 2)
    if val >= 1:
        return round(val, 3)
    return round(val, 4)


def generate_clean_dataset(
    n_samples: int = 1200,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate clean synthetic lab measurements (4 parameters per sample)."""
    rng = np.random.default_rng(seed)
    specs = load_limit_specs()
    by_food: dict[str, list[LimitSpec]] = {}
    for spec in specs:
        by_food.setdefault(spec.food_type, []).append(spec)
    food_types = list(by_food.keys())

    rows: list[dict[str, Any]] = []
    for idx in range(n_samples):
        sample_id = f"FS-{1001 + idx:04d}"
        if sample_id == FLAGSHIP_SAMPLE_ID:
            food_type = "Spices (Chilli/Turmeric)"
            # Elevated sample batch so peer parameters corroborate contamination
            batch_factor = 1.05
        else:
            food_type = food_types[idx % len(food_types)]
            # Sample-level contamination factor shared across parameters in this sample
            batch_factor = float(rng.normal(0.0, 0.55))

        for spec in by_food[food_type]:
            if sample_id == FLAGSHIP_SAMPLE_ID and spec.parameter == "Total Aflatoxins":
                true_val = 42.0
            else:
                noise = float(rng.normal(0.0, spec.baseline_log_sigma * 0.65))
                raw = spec.baseline_mean * math.exp(batch_factor + noise)
                true_val = max(0.001, _round_lab_value(raw))

            true_verdict = "UNSAFE" if true_val > spec.limit else "SAFE"
            rows.append(
                {
                    "sample_id": sample_id,
                    "food_type": spec.food_type,
                    "parameter": spec.parameter,
                    "value": true_val,
                    "unit": spec.unit,
                    "limit": spec.limit,
                    "limit_unit": spec.unit,
                    "citation": spec.citation,
                    "is_official_fssai": spec.is_official_fssai,
                    "is_synthetic": True,
                    "true_value": true_val,
                    "true_unit": spec.unit,
                    "true_verdict": true_verdict,
                    "error_type": "none",
                    "error_detail": "",
                }
            )

    return pd.DataFrame(rows)


def _naive_verdict(value: Any, limit: float) -> str:
    """How a naive spreadsheet/check without validation interprets a row."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "INDETERMINATE"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "INDETERMINATE"
    if math.isnan(numeric):
        return "INDETERMINATE"
    # Naive check compares raw value directly against limit (ignoring negative/unit errors)
    return "UNSAFE" if numeric > limit else "SAFE"


def inject_errors(
    clean_df: pd.DataFrame,
    target_total_rows: int = 5000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Inject realistic data-entry and instrument errors into clean synthetic lab data.

    Duplicates are appended to reach target_total_rows (default 5,000 rows).
    Guarantees flagship example FS-1042 Total Aflatoxins has a 0.1x decimal shift
    (42.0 ug/kg -> 4.2 ug/kg) flipping UNSAFE to SAFE.
    """
    rng = np.random.default_rng(seed + 101)
    df = clean_df.copy()

    # Reserve FS-1042 Total Aflatoxins for the deterministic flagship case
    flagship_mask = (df["sample_id"] == FLAGSHIP_SAMPLE_ID) & (df["parameter"] == "Total Aflatoxins")
    df.loc[flagship_mask, "value"] = 4.2
    df.loc[flagship_mask, "error_type"] = "decimal_shift"
    df.loc[flagship_mask, "error_detail"] = "0.1x decimal shift (42.0 -> 4.2 ug/kg)"

    # Candidate indices excluding flagship row and excluding peer rows of FS-1042
    candidate_idx = df.index[df["sample_id"] != FLAGSHIP_SAMPLE_ID].to_numpy(copy=True)
    rng.shuffle(candidate_idx)

    # Error counts scaled cleanly to dataset size (~18.75% base errors + duplicates)
    scale = len(df) / 4800.0
    n_missing = max(2, int(round(175 * scale)))
    n_negative = max(2, int(round(175 * scale)))
    n_wrong_unit = max(4, int(round(250 * scale)))
    n_decimal_shift = max(4, int(round(300 * scale)))

    cursor = 0
    missing_idx = candidate_idx[cursor : cursor + n_missing]
    cursor += n_missing
    negative_idx = candidate_idx[cursor : cursor + n_negative]
    cursor += n_negative
    wrong_unit_idx = candidate_idx[cursor : cursor + n_wrong_unit]
    cursor += n_wrong_unit
    decimal_idx = candidate_idx[cursor : cursor + n_decimal_shift]
    cursor += n_decimal_shift

    # 1. Missing values
    df.loc[missing_idx, "value"] = np.nan
    df.loc[missing_idx, "error_type"] = "missing_value"
    df.loc[missing_idx, "error_detail"] = "Blank/missing analytical reading"

    # 2. Negative values
    for i in negative_idx:
        orig = float(df.at[i, "true_value"])
        df.at[i, "value"] = -abs(orig)
        df.at[i, "error_type"] = "negative_value"
        df.at[i, "error_detail"] = f"Sign inversion ({orig} -> {-abs(orig)})"

    # 3. Wrong units (mix of explicit wrong unit labels and unconverted unit shifts)
    for pos, i in enumerate(wrong_unit_idx):
        orig_val = float(df.at[i, "true_value"])
        orig_unit = str(df.at[i, "true_unit"])
        mode = pos % 4
        if mode == 0:
            # Explicit unit swap: ug/kg <-> mg/kg without changing number
            new_unit = "mg/kg" if orig_unit == "ug/kg" else "ug/kg"
            df.at[i, "unit"] = new_unit
            df.at[i, "error_type"] = "wrong_unit"
            df.at[i, "error_detail"] = f"Unit mislabeled ({orig_unit} -> {new_unit})"
        elif mode == 1:
            # Converted number to mg/kg (÷1000) or ug/kg (x1000) but kept wrong unit or mg/100g
            if orig_unit == "ug/kg":
                shifted = round(orig_val / 1000.0, 6)
                df.at[i, "value"] = shifted
                df.at[i, "error_type"] = "wrong_unit"
                df.at[i, "error_detail"] = f"Converted to mg/kg ({shifted}) but unit left as ug/kg"
            else:
                shifted = round(orig_val / 10.0, 5)
                df.at[i, "value"] = shifted
                df.at[i, "unit"] = "mg/100g"
                df.at[i, "error_type"] = "wrong_unit"
                df.at[i, "error_detail"] = f"Reported in mg/100g ({shifted}) instead of mg/kg"
        elif mode == 2:
            # Unconverted mg/100g factor (value / 10) while keeping mg/kg or ug/kg label
            shifted = round(orig_val / 10.0, 5)
            df.at[i, "value"] = shifted
            df.at[i, "error_type"] = "wrong_unit"
            df.at[i, "error_detail"] = f"mg/100g value ({shifted}) recorded under {orig_unit}"
        else:
            # Corrupt/unrecognized unit token
            df.at[i, "unit"] = "g/kg"
            df.at[i, "error_type"] = "wrong_unit"
            df.at[i, "error_detail"] = f"Invalid unit g/kg (expected {orig_unit})"

    # 4. Decimal shifts (heavily weighted toward 0.1x and 0.01x silent downward shifts, plus 10x upward)
    shift_choices = [0.1, 0.1, 0.1, 0.01, 10.0]
    for pos, i in enumerate(decimal_idx):
        orig_val = float(df.at[i, "true_value"])
        factor = shift_choices[pos % len(shift_choices)]
        shifted = round(orig_val * factor, 6)
        df.at[i, "value"] = shifted
        df.at[i, "error_type"] = "decimal_shift"
        df.at[i, "error_detail"] = f"{factor}x decimal shift ({orig_val} -> {shifted} {df.at[i, 'unit']})"

    # 5. Duplicates (append rows up to target_total_rows)
    n_duplicates = max(0, target_total_rows - len(df))
    if n_duplicates > 0:
        clean_pool = df.index[(df["error_type"] == "none") & (df["sample_id"] != FLAGSHIP_SAMPLE_ID)].to_numpy()
        dup_source_idx = rng.choice(clean_pool, size=n_duplicates, replace=False)
        dup_rows = df.loc[dup_source_idx].copy()
        for k, row_idx in enumerate(dup_rows.index):
            orig_val = float(dup_rows.at[row_idx, "true_value"])
            if k % 3 == 0:
                # Conflicting re-entry duplicate (e.g., diluted re-test entered at half value)
                new_val = _round_lab_value(orig_val * 0.5)
                dup_rows.at[row_idx, "value"] = new_val
                dup_rows.at[row_idx, "error_detail"] = f"Duplicate entry with conflicting re-test ({orig_val} vs {new_val})"
            else:
                dup_rows.at[row_idx, "error_detail"] = "Exact duplicate sample/parameter row"
            dup_rows.at[row_idx, "error_type"] = "duplicate"
        df = pd.concat([df, dup_rows], ignore_index=True)

    df["naive_observed_verdict"] = [
        _naive_verdict(val, lim) for val, lim in zip(df["value"], df["limit"])
    ]
    df["is_corrupted"] = (df["error_type"] != "none").astype(int)
    return df


def build_and_save_dataset(
    output_filename: str = "synthetic_food_lab_5000.csv",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build the 5,000-row synthetic dataset and persist it to data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean = generate_clean_dataset(n_samples=1200, seed=seed)
    corrupted = inject_errors(clean, target_total_rows=5000, seed=seed)
    out_path = DATA_DIR / output_filename
    corrupted.to_csv(out_path, index=False)

    # Also save a small clean+corrupted sample CSV (40 rows) for quick upload testing
    sample_subset = pd.concat(
        [
            corrupted[corrupted["sample_id"] == FLAGSHIP_SAMPLE_ID],
            corrupted[corrupted["sample_id"] != FLAGSHIP_SAMPLE_ID].head(36),
        ],
        ignore_index=True,
    )
    upload_cols = [
        "sample_id",
        "food_type",
        "parameter",
        "value",
        "unit",
        "limit",
        "limit_unit",
        "citation",
    ]
    sample_subset[upload_cols].to_csv(DATA_DIR / "sample_upload_valid.csv", index=False)
    return corrupted


def load_synthetic_dataset() -> pd.DataFrame:
    path = DATA_DIR / "synthetic_food_lab_5000.csv"
    if not path.exists():
        return build_and_save_dataset()
    return pd.read_csv(path)
