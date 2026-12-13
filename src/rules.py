"""Deterministic rule checks, unit normalization, and safety verdict engine.

Verdicts are ALWAYS deterministic limit comparisons after validation and unit
normalization. Neither rules nor LLMs ever invent safety decisions.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

# Canonical unit mapping to base mass fraction in mg/kg
UNIT_TO_MG_PER_KG: dict[str, float] = {
    "mg/kg": 1.0,
    "ppm": 1.0,
    "ug/g": 1.0,
    "µg/g": 1.0,
    "ug/kg": 0.001,
    "µg/kg": 0.001,
    "ppb": 0.001,
    "mg/100g": 10.0,
    "g/kg": 1000.0,
}

CANONICAL_EQUIVALENTS: dict[str, set[str]] = {
    "ug/kg": {"ug/kg", "µg/kg", "ppb"},
    "mg/kg": {"mg/kg", "ppm", "ug/g", "µg/g"},
}


def normalize_unit_token(unit: Any) -> str:
    if unit is None or (isinstance(unit, float) and math.isnan(unit)):
        return ""
    return str(unit).strip().lower().replace("μ", "u").replace("µ", "u")


def convert_to_limit_unit(value: float, unit: str, limit_unit: str) -> float | None:
    src = normalize_unit_token(unit)
    dst = normalize_unit_token(limit_unit)
    if src not in UNIT_TO_MG_PER_KG or dst not in UNIT_TO_MG_PER_KG:
        return None
    if src == dst or dst in CANONICAL_EQUIVALENTS and src in CANONICAL_EQUIVALENTS[dst]:
        return value
    mg_per_kg = value * UNIT_TO_MG_PER_KG[src]
    return mg_per_kg / UNIT_TO_MG_PER_KG[dst]


def compute_deterministic_verdict(
    value: Any,
    unit: Any,
    limit: Any,
    limit_unit: Any,
) -> tuple[str, float | None]:
    """Return (verdict, normalized_value) via deterministic regulatory limit comparison.

    Possible verdicts: SAFE, UNSAFE, INDETERMINATE, INVALID.
    """
    if value is None or limit is None:
        return "INDETERMINATE", None
    try:
        num_val = float(value)
        num_lim = float(limit)
    except (TypeError, ValueError):
        return "INDETERMINATE", None

    if math.isnan(num_val) or math.isnan(num_lim) or num_lim <= 0:
        return "INDETERMINATE", None
    if num_val < 0:
        return "INVALID", None

    norm_val = convert_to_limit_unit(num_val, str(unit or ""), str(limit_unit or ""))
    if norm_val is None:
        return "INVALID", None

    verdict = "UNSAFE" if norm_val > num_lim else "SAFE"
    return verdict, norm_val


def evaluate_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic integrity rules to a dataframe of lab rows.

    Returns a copy with:
      - rule_flags: list[str]
      - rule_flagged: bool
      - deterministic_verdict: str
      - normalized_value: float | None
    """
    out = df.copy()
    norm_unit_series = out["unit"].map(normalize_unit_token)
    norm_limit_unit_series = out["limit_unit"].map(normalize_unit_token) if "limit_unit" in out.columns else norm_unit_series

    # Duplicate detection across (sample_id, parameter)
    dup_mask = out.duplicated(subset=["sample_id", "parameter"], keep=False)

    flags_col: list[list[str]] = []
    flagged_col: list[bool] = []
    verdicts_col: list[str] = []
    norm_vals_col: list[float | None] = []

    for idx, row in out.iterrows():
        flags: list[str] = []
        raw_val = row.get("value")
        raw_lim = row.get("limit")
        unit_tok = norm_unit_series.at[idx]
        lim_unit_tok = norm_limit_unit_series.at[idx]

        # 1. Missing value or missing limit
        val_missing = raw_val is None or pd.isna(raw_val)
        lim_missing = raw_lim is None or pd.isna(raw_lim)
        numeric_val: float | None = None
        numeric_lim: float | None = None

        if not val_missing:
            try:
                numeric_val = float(raw_val)
                if math.isnan(numeric_val):
                    val_missing = True
            except (TypeError, ValueError):
                flags.append("RULE_NON_NUMERIC_VALUE")

        if not lim_missing:
            try:
                numeric_lim = float(raw_lim)
                if math.isnan(numeric_lim) or numeric_lim <= 0:
                    lim_missing = True
            except (TypeError, ValueError):
                lim_missing = True

        if val_missing or lim_missing:
            flags.append("RULE_MISSING_VALUE")

        # 2. Negative value
        if numeric_val is not None and numeric_val < 0:
            flags.append("RULE_NEGATIVE_VALUE")

        # 3. Duplicate record
        if bool(dup_mask.at[idx]):
            flags.append("RULE_DUPLICATE_RECORD")

        # 4. Unit mismatch against expected regulatory unit
        expected_equiv = CANONICAL_EQUIVALENTS.get(lim_unit_tok, {lim_unit_tok})
        if not unit_tok or unit_tok not in expected_equiv:
            flags.append("RULE_UNIT_MISMATCH")

        # 5. Deterministic verdict + extreme upward spike (>15x limit)
        verdict, norm_val = compute_deterministic_verdict(
            numeric_val if not val_missing else None,
            unit_tok,
            numeric_lim if not lim_missing else None,
            lim_unit_tok,
        )
        if norm_val is not None and numeric_lim is not None and (norm_val == 0.0 or norm_val > 15.0 * numeric_lim):
            flags.append("RULE_EXTREME_OUTLIER")

        flags_col.append(flags)
        flagged_col.append(len(flags) > 0)
        verdicts_col.append(verdict)
        norm_vals_col.append(norm_val)

    out["rule_flags"] = flags_col
    out["rule_flagged"] = flagged_col
    out["deterministic_verdict"] = verdicts_col
    out["normalized_value"] = norm_vals_col
    return out
