"""Statistical helpers for explicitly independent image-level groups.

The unit of observation is one image. These functions do not make images from
the same participant, source, session, or stimulus family independent.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import stats


def _clean(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    return array[np.isfinite(array)]


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in original order."""
    p = np.asarray(list(p_values), dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be finite values between 0 and 1")
    if p.size == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order] * (p.size - np.arange(p.size))
    adjusted_sorted = np.maximum.accumulate(ranked)
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def compare_independent_groups(
    group_a: Iterable[float],
    group_b: Iterable[float],
    *,
    confidence_level: float = 0.95,
) -> dict[str, float | int | str | None]:
    """Compare two independent samples using Welch and Mann–Whitney tests.

    Welch's interval estimates the difference in arithmetic means (B - A).
    Hedges' g is the small-sample corrected standardized mean difference.
    Mann–Whitney is reported as a rank/distribution test, not a median test.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    a, b = _clean(group_a), _clean(group_b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group must contain at least two finite observations")

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    difference = mean_b - mean_a
    se2 = var_a / len(a) + var_b / len(b)
    if not np.isfinite(se2) or se2 <= 0:
        # Degenerate zero-variance samples: report the deterministic contrast
        # without pretending that a finite standard error exists.
        welch_t = 0.0 if difference == 0 else float(np.copysign(np.inf, difference))
        welch_p = 1.0 if difference == 0 else 0.0
        df, ci_low, ci_high = float("inf"), difference, difference
    else:
        df = se2**2 / (
            (var_a / len(a)) ** 2 / (len(a) - 1)
            + (var_b / len(b)) ** 2 / (len(b) - 1)
        )
        welch_t = difference / np.sqrt(se2)
        welch_p = float(2 * stats.t.sf(abs(welch_t), df))
        critical = float(stats.t.ppf((1 + confidence_level) / 2, df))
        margin = critical * np.sqrt(se2)
        ci_low, ci_high = difference - margin, difference + margin

    pooled_df = len(a) + len(b) - 2
    pooled_var = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / pooled_df
    if pooled_var > 0:
        cohen_d = difference / np.sqrt(pooled_var)
        correction = 1 - 3 / (4 * pooled_df - 1)
        hedges_g = float(correction * cohen_d)
    else:
        hedges_g = None

    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
    rank_biserial = float(2 * mw.statistic / (len(a) * len(b)) - 1)
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_difference_b_minus_a": float(difference),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence_level": float(confidence_level),
        "welch_t": float(welch_t),
        "welch_df": float(df),
        "welch_p": float(welch_p),
        "hedges_g": hedges_g,
        "mann_whitney_u": float(mw.statistic),
        "mann_whitney_p": float(mw.pvalue),
        "rank_biserial_b_over_a": rank_biserial,
    }
