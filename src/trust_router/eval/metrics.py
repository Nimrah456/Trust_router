"""Core evaluation metrics: P/R/F1, calibration (ECE), McNemar's test, and bootstrap CIs."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Compute macro precision, recall, macro-F1, and exact accuracy."""
    return {
        "accuracy": float(np.mean([t == p for t, p in zip(y_true, y_pred)])),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def expected_calibration_error(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 5,
) -> tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability table."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    rows = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            emp_acc = float(correct[mask].mean())
            ece += (count / n) * abs(emp_acc - avg_conf)
        else:
            avg_conf = np.nan
            emp_acc = np.nan
        rows.append(
            {
                "bin": f"[{lo:.2f}, {hi:.2f}]",
                "count": count,
                "mean_confidence": round(avg_conf, 4) if not np.isnan(avg_conf) else None,
                "empirical_accuracy": round(emp_acc, 4) if not np.isnan(emp_acc) else None,
            }
        )
    return round(float(ece), 6), pd.DataFrame(rows)


def mcnemar_test(
    y_true: list[str],
    pred_a: list[str],
    pred_b: list[str],
) -> dict[str, Any]:
    """Run McNemar's test comparing two models on paired predictions."""
    a_ok = np.array([t == a for t, a in zip(y_true, pred_a)], dtype=bool)
    b_ok = np.array([t == b for t, b in zip(y_true, pred_b)], dtype=bool)

    both_ok = int(np.sum(a_ok & b_ok))
    a_only = int(np.sum(a_ok & ~b_ok))
    b_only = int(np.sum(~a_ok & b_ok))
    both_err = int(np.sum(~a_ok & ~b_ok))

    table = [[both_ok, a_only], [b_only, both_err]]
    exact = (a_only + b_only) < 25

    try:
        from statsmodels.stats.contingency_tables import mcnemar

        res = mcnemar(table, exact=exact, correction=not exact)
        stat = float(res.statistic)
        pval = float(res.pvalue)
    except ImportError:
        from scipy.stats import binomtest

        n_disc = a_only + b_only
        if n_disc == 0:
            stat, pval = 0.0, 1.0
        else:
            stat = float(min(a_only, b_only))
            pval = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue)

    return {
        "both_correct": both_ok,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_err,
        "exact": exact,
        "statistic": round(stat, 6),
        "p_value": round(pval, 6),
    }


def bootstrap_ci(
    data: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    n_iter: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and percentile bootstrap confidence interval."""
    point = float(metric_fn(data))
    if len(data) == 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    n = len(data)
    vals = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        sample = data.iloc[idx]
        vals.append(float(metric_fn(sample)))

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(vals, alpha))
    hi = float(np.quantile(vals, 1.0 - alpha))
    return round(point, 4), round(lo, 4), round(hi, 4)
