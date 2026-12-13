"""scikit-learn anomaly risk model with GroupShuffleSplit by sample_id and SHAP explanations.

Flags suspicious records that deterministic rules miss. Reports precision, recall,
and F1 honestly against a rules-only baseline on unseen sample_ids.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.config import MODELS_DIR, RANDOM_SEED, load_limit_specs
from src.data_gen import load_synthetic_dataset
from src.rules import evaluate_rules

FEATURE_NAMES = [
    "log_value",
    "ratio_to_limit",
    "log_ratio_to_limit",
    "z_score_food_param",
    "sample_peer_mean_log_ratio",
    "sample_peer_diff",
    "sample_peer_std",
    "is_tenth_zone",
    "decimal_places",
    "food_type_id",
    "parameter_id",
]

FEATURE_LABELS = {
    "log_value": "Log measured value",
    "ratio_to_limit": "Value / regulatory limit ratio",
    "log_ratio_to_limit": "Log (value / limit) ratio",
    "z_score_food_param": "Z-score vs food/parameter distribution",
    "sample_peer_mean_log_ratio": "Peer contaminants mean log-ratio (same sample)",
    "sample_peer_diff": "Deviation from sample's peer contaminants",
    "sample_peer_std": "Within-sample contaminant spread",
    "is_tenth_zone": "Falls in 0.05x–0.35x limit zone (0.1x shift region)",
    "decimal_places": "Number of decimal places in reported figure",
    "food_type_id": "Food matrix category",
    "parameter_id": "Contaminant parameter category",
}


def _count_decimals(val: Any) -> int:
    if val is None or pd.isna(val):
        return 0
    try:
        f = float(val)
        if math.isnan(f):
            return 0
        s = f"{f:.6f}".rstrip("0").rstrip(".")
        if "." not in s:
            return 0
        return len(s.split(".")[1])
    except (TypeError, ValueError):
        return 0


@dataclass
class FeatureStats:
    food_param_stats: dict[tuple[str, str], tuple[float, float]]
    food_map: dict[str, int]
    param_map: dict[str, int]


def fit_feature_stats(train_df: pd.DataFrame) -> FeatureStats:
    """Fit normalization statistics strictly on the training split to prevent leakage."""
    clean_train = train_df[
        train_df["value"].notna() & (pd.to_numeric(train_df["value"], errors="coerce") > 0)
    ].copy()
    clean_train["log_val"] = np.log1p(pd.to_numeric(clean_train["value"], errors="coerce"))

    food_param_stats: dict[tuple[str, str], tuple[float, float]] = {}
    for (ft, pr), grp in clean_train.groupby(["food_type", "parameter"]):
        mu = float(grp["log_val"].mean())
        sd = float(grp["log_val"].std(ddof=0))
        food_param_stats[(str(ft), str(pr))] = (mu, max(sd, 1e-3))

    specs = load_limit_specs()
    foods = sorted({s.food_type for s in specs})
    params = sorted({s.parameter for s in specs})
    return FeatureStats(
        food_param_stats=food_param_stats,
        food_map={f: i for i, f in enumerate(foods)},
        param_map={p: i for i, p in enumerate(params)},
    )


def build_feature_matrix(df: pd.DataFrame, stats: FeatureStats) -> pd.DataFrame:
    """Extract leakage-free observable features for every row."""
    vals = pd.to_numeric(df["value"], errors="coerce").fillna(-1.0).to_numpy(dtype=float)
    lims = pd.to_numeric(df["limit"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    lims = np.where(lims <= 0, 1.0, lims)

    safe_pos = np.where(vals > 0, vals, 0.0)
    log_value = np.log1p(safe_pos)
    ratio = np.where(vals >= 0, vals / lims, -1.0)
    log_ratio = np.where(ratio >= 0, np.log1p(np.maximum(ratio, 0.0)), -1.0)

    # Compute peer context per sample_id using leave-one-out mean of other rows in sample
    tmp = pd.DataFrame(
        {
            "sample_id": df["sample_id"].astype(str).values,
            "log_ratio": log_ratio,
        }
    )
    grp_sum = tmp.groupby("sample_id")["log_ratio"].transform("sum").to_numpy()
    grp_cnt = tmp.groupby("sample_id")["log_ratio"].transform("count").to_numpy()
    grp_std = tmp.groupby("sample_id")["log_ratio"].transform("std").fillna(0.0).to_numpy()

    peer_mean = np.where(grp_cnt > 1, (grp_sum - log_ratio) / np.maximum(grp_cnt - 1, 1), log_ratio)
    peer_diff = log_ratio - peer_mean

    z_scores = np.zeros(len(df), dtype=float)
    food_ids = np.zeros(len(df), dtype=int)
    param_ids = np.zeros(len(df), dtype=int)
    dec_places = np.zeros(len(df), dtype=int)

    for idx, (_, row) in enumerate(df.iterrows()):
        ft = str(row.get("food_type", ""))
        pr = str(row.get("parameter", ""))
        mu, sd = stats.food_param_stats.get((ft, pr), (0.0, 1.0))
        z_scores[idx] = (log_value[idx] - mu) / sd if vals[idx] > 0 else -5.0
        food_ids[idx] = stats.food_map.get(ft, -1)
        param_ids[idx] = stats.param_map.get(pr, -1)
        dec_places[idx] = _count_decimals(row.get("value"))

    is_tenth_zone = ((ratio >= 0.05) & (ratio <= 0.35)).astype(int)

    return pd.DataFrame(
        {
            "log_value": log_value,
            "ratio_to_limit": ratio,
            "log_ratio_to_limit": log_ratio,
            "z_score_food_param": z_scores,
            "sample_peer_mean_log_ratio": peer_mean,
            "sample_peer_diff": peer_diff,
            "sample_peer_std": grp_std,
            "is_tenth_zone": is_tenth_zone,
            "decimal_places": dec_places,
            "food_type_id": food_ids,
            "parameter_id": param_ids,
        },
        columns=FEATURE_NAMES,
    )


def _extract_binary_shap(explainer: shap.TreeExplainer, X: pd.DataFrame) -> np.ndarray:
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=float)
    arr = np.asarray(sv, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    out: dict[str, Any] = {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support_positive": int((y_true == 1).sum()),
        "support_total": int(len(y_true)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 4)
    return out


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    ml_threshold: float = 0.55,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train RandomForest model split by sample_id, compute honest metrics and SHAP explanations."""
    if df is None:
        df = load_synthetic_dataset()

    evaluated = evaluate_rules(df)

    # Split strictly by sample_id to prevent data leakage across rows of the same sample
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(evaluated, evaluated["is_corrupted"], groups=evaluated["sample_id"]))

    train_df = evaluated.iloc[train_idx].copy().reset_index(drop=True)
    test_df = evaluated.iloc[test_idx].copy().reset_index(drop=True)

    # Verify zero sample_id overlap
    overlap = set(train_df["sample_id"]).intersection(set(test_df["sample_id"]))
    assert len(overlap) == 0, f"Sample leakage detected: {overlap}"

    stats = fit_feature_stats(train_df)
    X_train = build_feature_matrix(train_df, stats)
    y_train = train_df["is_corrupted"].to_numpy(dtype=int)

    X_test = build_feature_matrix(test_df, stats)
    y_test = test_df["is_corrupted"].to_numpy(dtype=int)

    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=6,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_ml_pred = (test_probs >= ml_threshold).astype(int)
    test_rule_pred = test_df["rule_flagged"].to_numpy(dtype=int)
    test_combined_pred = ((test_rule_pred == 1) | (test_ml_pred == 1)).astype(int)

    # Subset where deterministic rules missed (rule_flagged == False)
    unflagged_mask = test_rule_pred == 0
    y_unflagged = y_test[unflagged_mask]
    pred_ml_unflagged = test_ml_pred[unflagged_mask]
    prob_ml_unflagged = test_probs[unflagged_mask]

    # SHAP global importance on test sample (up to 400 rows for speed)
    explainer = shap.TreeExplainer(model)
    sample_X = X_test.iloc[: min(400, len(X_test))]
    shap_vals = _extract_binary_shap(explainer, sample_X)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    global_shap = sorted(
        [
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "mean_abs_shap": round(float(val), 4),
            }
            for fname, val in zip(FEATURE_NAMES, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    metrics = {
        "split_info": {
            "split_method": "GroupShuffleSplit(group=sample_id, test_size=0.25)",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_samples": int(train_df["sample_id"].nunique()),
            "test_samples": int(test_df["sample_id"].nunique()),
            "sample_id_overlap": 0,
            "ml_threshold": ml_threshold,
        },
        "rules_only_baseline": _compute_metrics(y_test, test_rule_pred),
        "ml_model_all_test": _compute_metrics(y_test, test_ml_pred, test_probs),
        "ml_on_rule_missed": _compute_metrics(y_unflagged, pred_ml_unflagged, prob_ml_unflagged),
        "rules_plus_ml_combined": _compute_metrics(y_test, test_combined_pred, test_probs),
        "global_shap_importance": global_shap,
    }

    if save_artifact:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model": model,
            "stats": stats,
            "threshold": ml_threshold,
            "metrics": metrics,
        }
        joblib.dump(artifact, MODELS_DIR / "ml_artifact.joblib")

    # Also return scored test_df for detailed inspection
    test_df["ml_risk_score"] = np.round(test_probs, 4)
    test_df["ml_flagged"] = test_ml_pred == 1
    return {"metrics": metrics, "test_df": test_df, "model": model, "stats": stats}


def load_model_artifact() -> dict[str, Any]:
    path = MODELS_DIR / "ml_artifact.joblib"
    if not path.exists():
        train_and_evaluate(save_artifact=True)
    return joblib.load(path)


def score_dataframe(df: pd.DataFrame, artifact: dict[str, Any] | None = None) -> pd.DataFrame:
    """Score any dataframe with deterministic rules, ML risk score, and per-row SHAP top drivers."""
    if artifact is None:
        artifact = load_model_artifact()

    evaluated = evaluate_rules(df)
    model: RandomForestClassifier = artifact["model"]
    stats: FeatureStats = artifact["stats"]
    threshold: float = float(artifact["threshold"])

    X = build_feature_matrix(evaluated, stats)
    probs = model.predict_proba(X)[:, 1]
    explainer = shap.TreeExplainer(model)
    shap_vals = _extract_binary_shap(explainer, X)

    top_reasons: list[list[dict[str, Any]]] = []
    for i in range(len(evaluated)):
        row_sv = shap_vals[i]
        row_x = X.iloc[i]
        pairs = sorted(
            [
                {
                    "feature": fname,
                    "label": FEATURE_LABELS.get(fname, fname),
                    "feature_value": round(float(row_x[fname]), 4),
                    "shap_impact": round(float(row_sv[j]), 4),
                }
                for j, fname in enumerate(FEATURE_NAMES)
            ],
            key=lambda d: abs(d["shap_impact"]),
            reverse=True,
        )
        top_reasons.append(pairs[:3])

    evaluated["ml_risk_score"] = np.round(probs, 4)
    evaluated["ml_flagged"] = probs >= threshold
    evaluated["shap_top_drivers"] = top_reasons
    return evaluated
