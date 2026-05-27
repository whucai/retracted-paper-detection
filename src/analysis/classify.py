from __future__ import annotations

"""
Statistical analysis and interpretable classification for retraction detection.

Uses logistic regression + SHAP for interpretable classification,
following Liu et al. (2025, IPM) methodology.
"""


import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report,
)
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Key graph metrics for classification
GRAPH_METRICS = [
    "SDI", "sdi_weighted", "unsupported_ratio",
    "GCS", "cross_section_edge_ratio", "n_components", "conclusion_reachability",
    "ECI", "evidence_gini", "max_evidence_betweenness",
    "LIS", "isolated_limitations", "limitation_degree_ratio",
    "ILL", "mean_evidence_to_conclusion_path",
    "n_nodes", "n_edges", "n_claims", "n_evidence", "n_limitations",
    "n_support_edges", "edge_density",
    "FNAD",
]

# Bibliometric features (Liu et al. 2025 baseline)
BIBLIOMETRIC_FEATURES = [
    "citation_count", "author_count", "author_h_index_mean",
    "author_h_index_max", "reference_count", "collaboration_country_count",
]


def compute_statistical_tests(
    retracted_metrics: pd.DataFrame,
    control_metrics: pd.DataFrame,
    metrics: list[str] = GRAPH_METRICS,
) -> pd.DataFrame:
    """Run t-tests / Mann-Whitney U for each metric comparing retracted vs controls.

    Returns DataFrame with p-values, effect sizes, and significance.
    """
    results = []
    for metric in metrics:
        if metric not in retracted_metrics.columns or metric not in control_metrics.columns:
            continue

        ret_vals = retracted_metrics[metric].dropna().values
        ctrl_vals = control_metrics[metric].dropna().values

        if len(ret_vals) < 3 or len(ctrl_vals) < 3:
            continue

        # Shapiro-Wilk test for normality → choose t-test or Mann-Whitney
        _, p_norm_ret = stats.shapiro(ret_vals) if len(ret_vals) < 5000 else (0, 0)
        _, p_norm_ctrl = stats.shapiro(ctrl_vals) if len(ctrl_vals) < 5000 else (0, 0)

        if p_norm_ret > 0.05 and p_norm_ctrl > 0.05:
            # Both normal → t-test
            t_stat, p_val = stats.ttest_ind(ret_vals, ctrl_vals)
            test_type = "t-test"
        else:
            # Non-parametric
            u_stat, p_val = stats.mannwhitneyu(ret_vals, ctrl_vals, alternative="two-sided")
            test_type = "Mann-Whitney U"

        # Cohen's d effect size
        pooled_std = np.sqrt((np.var(ret_vals) + np.var(ctrl_vals)) / 2)
        cohens_d = (np.mean(ret_vals) - np.mean(ctrl_vals)) / pooled_std if pooled_std > 0 else 0

        results.append({
            "metric": metric,
            "test": test_type,
            "p_value": p_val,
            "significant_005": p_val < 0.05,
            "significant_001": p_val < 0.01,
            "cohens_d": cohens_d,
            "mean_retracted": np.mean(ret_vals),
            "mean_control": np.mean(ctrl_vals),
            "std_retracted": np.std(ret_vals),
            "std_control": np.std(ctrl_vals),
        })

    return pd.DataFrame(results).sort_values("p_value")


def run_classification(
    features_df: pd.DataFrame,
    label_col: str = "is_retracted",
    feature_cols: Optional[list[str]] = None,
    n_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """Run interpretable classification with cross-validation.

    Uses Logistic Regression (like Liu et al. 2025) for interpretability,
    plus Random Forest as a robustness check.

    Returns dict with CV scores and feature importances.
    """
    if feature_cols is None:
        feature_cols = [c for c in GRAPH_METRICS if c in features_df.columns]

    X = features_df[feature_cols].copy()
    X = X.fillna(0)
    y = features_df[label_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    results = {}

    # Logistic Regression (primary — interpretable)
    lr = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    lr_scores = cross_val_score(lr, X_scaled, y, cv=cv, scoring="roc_auc")
    results["lr_roc_auc_mean"] = float(lr_scores.mean())
    results["lr_roc_auc_std"] = float(lr_scores.std())

    lr_f1 = cross_val_score(lr, X_scaled, y, cv=cv, scoring="f1")
    results["lr_f1_mean"] = float(lr_f1.mean())
    results["lr_f1_std"] = float(lr_f1.std())

    # Fit final LR for coefficient interpretation
    lr.fit(X_scaled, y)
    results["lr_coefficients"] = dict(zip(feature_cols, lr.coef_[0].tolist()))

    # Random Forest (robustness)
    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, class_weight="balanced")
    rf_scores = cross_val_score(rf, X_scaled, y, cv=cv, scoring="roc_auc")
    results["rf_roc_auc_mean"] = float(rf_scores.mean())
    results["rf_roc_auc_std"] = float(rf_scores.std())

    rf.fit(X_scaled, y)
    results["rf_feature_importance"] = dict(zip(feature_cols, rf.feature_importances_.tolist()))

    return results


def run_shap_analysis(
    features_df: pd.DataFrame,
    label_col: str = "is_retracted",
    feature_cols: Optional[list[str]] = None,
    n_samples: int = 100,
) -> dict:
    """Compute SHAP values for interpretable feature importance.

    Requires shap package. Falls back to LR coefficients if shap unavailable.
    """
    if feature_cols is None:
        feature_cols = [c for c in GRAPH_METRICS if c in features_df.columns]

    X = features_df[feature_cols].fillna(0)
    y = features_df[label_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    try:
        import shap
        lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        lr.fit(X_scaled, y)

        explainer = shap.LinearExplainer(lr, X_scaled[:n_samples])
        shap_values = explainer.shap_values(X_scaled[:n_samples])

        # Mean absolute SHAP per feature
        shap_importance = dict(zip(
            feature_cols,
            np.abs(shap_values).mean(axis=0).tolist(),
        ))
        return {"shap_importance": shap_importance, "method": "shap"}
    except ImportError:
        logger.warning("shap not installed; falling back to LR coefficients")
        # Fallback: use absolute LR coefficients as proxy
        lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        lr.fit(X_scaled, y)
        importance = dict(zip(feature_cols, np.abs(lr.coef_[0]).tolist()))
        return {"shap_importance": importance, "method": "lr_coefficients_fallback"}


def compare_feature_sets(
    features_df: pd.DataFrame,
    label_col: str = "is_retracted",
) -> dict:
    """Compare classification performance across feature sets.

    Returns results for:
    - Bibliometric only (Liu et al. 2025 baseline)
    - Graph metrics only
    - Combined (bibliometric + graph)
    """
    results = {}

    # Bibliometric only
    bib_cols = [c for c in BIBLIOMETRIC_FEATURES if c in features_df.columns]
    if bib_cols:
        results["bibliometric_only"] = run_classification(
            features_df, label_col, bib_cols
        )

    # Graph metrics only
    graph_cols = [c for c in GRAPH_METRICS if c in features_df.columns]
    if graph_cols:
        results["graph_only"] = run_classification(
            features_df, label_col, graph_cols
        )

    # Combined
    combined_cols = bib_cols + graph_cols
    results["combined"] = run_classification(
        features_df, label_col, combined_cols
    )

    return results


def run_by_retraction_reason(
    features_df: pd.DataFrame,
    label_col: str = "is_retracted",
    reason_col: str = "retraction_reason",
) -> dict:
    """Run per-reason analysis for retraction-reason stratification.

    Returns classification results broken down by retraction reason category.
    """
    if reason_col not in features_df.columns:
        return {}

    reasons = features_df[reason_col].dropna().unique()
    results = {}
    for reason in reasons:
        mask = (features_df[reason_col] == reason) | (features_df[label_col] == 0)
        sub_df = features_df[mask].copy()
        if sub_df[label_col].sum() < 10:  # Need enough positive samples
            continue
        try:
            results[reason] = run_classification(sub_df, label_col)
        except Exception as e:
            logger.warning(f"Classification failed for reason '{reason}': {e}")

    return results
