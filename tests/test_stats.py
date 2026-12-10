"""Tests for mft/stats.py against scipy and hand-computed cases."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mft import stats as st


def test_mcnemar_uses_only_discordant_pairs():
    y = np.array([1] * 10 + [0] * 10)
    a = y.copy()
    b = y.copy()
    a[:3] = 1 - a[:3]  # A wrong on 3 samples
    b[3:12] = 1 - b[3:12]  # B wrong on 9 other samples
    res = st.mcnemar_test(y, a, b)
    assert res.statistic == 9 - 3  # A alone right 9 times, B alone right 3 times
    assert np.isclose(res.pvalue, stats.binomtest(9, 12, 0.5).pvalue)


def test_mcnemar_identical_predictions_is_not_significant():
    y = np.array([0, 1, 1, 0])
    res = st.mcnemar_test(y, y, y)
    assert res.pvalue == 1.0 and "no significant" in res.conclusion


def test_binomial_test_matches_scipy():
    res = st.binomial_test(560, 1000, 0.5)
    assert np.isclose(res.pvalue, stats.binomtest(560, 1000, 0.5, alternative="greater").pvalue)
    assert res.pvalue < 0.05 and "significantly above" in res.conclusion


def test_mean_ttest_matches_scipy():
    x = np.random.default_rng(0).normal(0.2, 1, 200)
    res = st.mean_ttest(x)
    ref = stats.ttest_1samp(x, 0, alternative="greater")
    assert np.isclose(res.statistic, ref.statistic) and np.isclose(res.pvalue, ref.pvalue)


def test_block_bootstrap_ci_contains_estimate_and_resamples_groups():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(50), 40)
    y = rng.integers(0, 2, len(groups))
    score = y * 0.3 + rng.random(len(groups))
    est, lo, hi = st.block_bootstrap_ci(roc_auc_score, groups, y, score, n_boot=200, seed=0)
    assert np.isclose(est, roc_auc_score(y, score))
    assert lo < est < hi and lo > 0.5


def test_block_bootstrap_is_wider_when_groups_are_correlated():
    """Whole-session resampling must reflect within-session dependence: with a
    shared per-group shock the CI of the mean is wider than for i.i.d. data."""
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(40), 50)
    iid = rng.normal(0, 1, len(groups))
    clustered = iid + np.repeat(rng.normal(0, 1, 40), 50)
    _, lo1, hi1 = st.block_bootstrap_ci(np.mean, groups, iid, n_boot=300)
    _, lo2, hi2 = st.block_bootstrap_ci(np.mean, groups, clustered, n_boot=300)
    assert (hi2 - lo2) > 2 * (hi1 - lo1)
