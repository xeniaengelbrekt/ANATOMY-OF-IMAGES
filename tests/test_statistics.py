import numpy as np
import pytest
from scipy import stats

from anatomy_images.statistics import compare_independent_groups, holm_adjust


def test_welch_matches_scipy_and_reports_mean_difference():
    a = [1, 2, 3, 4]
    b = [3, 5, 7, 9, 11]
    result = compare_independent_groups(a, b)
    expected = stats.ttest_ind(b, a, equal_var=False)
    assert result["mean_difference_b_minus_a"] == pytest.approx(np.mean(b) - np.mean(a))
    assert result["welch_p"] == pytest.approx(expected.pvalue)
    assert result["ci_low"] < result["mean_difference_b_minus_a"] < result["ci_high"]


def test_mann_whitney_matches_scipy():
    a = [1, 2, 2, 3]
    b = [4, 5, 6, 7]
    result = compare_independent_groups(a, b)
    expected = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
    assert result["mann_whitney_p"] == pytest.approx(expected.pvalue)
    assert result["rank_biserial_b_over_a"] == pytest.approx(1.0)


def test_missing_values_are_removed_and_n_is_reported():
    result = compare_independent_groups([1, np.nan, 2, 3], [4, 5, np.inf, 6])
    assert result["n_a"] == 3
    assert result["n_b"] == 3


def test_small_groups_are_rejected():
    with pytest.raises(ValueError):
        compare_independent_groups([1], [2, 3])


def test_holm_adjustment_preserves_order_and_controls_stepdown():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        holm_adjust([0.1, np.nan])
