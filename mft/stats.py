"""Hypothesis tests and confidence intervals for model and trading results.

Returns are fat-tailed and observations within a session are dependent, so
confidence intervals use a block bootstrap that resamples whole sessions
rather than individual minutes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    name: str
    statistic: float
    pvalue: float
    conclusion: str

    def as_dict(self) -> dict:
        return asdict(self)


def mcnemar_test(y_true, pred_a, pred_b, name: str = "McNemar",
                 label_a: str = "A", label_b: str = "B") -> TestResult:
    """Exact McNemar test: do two classifiers have different error rates on
    the same samples? Uses only the discordant pairs, where exactly one of
    them is right. Positive statistic means ``pred_a`` wins more of those."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right = pred_a == y_true
    b_right = pred_b == y_true
    only_a = int(np.sum(a_right & ~b_right))
    only_b = int(np.sum(~a_right & b_right))
    n = only_a + only_b
    p = stats.binomtest(only_a, n, 0.5).pvalue if n else 1.0
    better, worse = (label_a, label_b) if only_a > only_b else (label_b, label_a)
    conclusion = (f"{better} is significantly more accurate than {worse}" if p < 0.05
                  else "no significant difference in accuracy")
    return TestResult(name, float(only_a - only_b), float(p), conclusion)


def binomial_test(successes: int, n: int, p0: float, name: str = "Binomial") -> TestResult:
    """One-sided test that the success rate exceeds ``p0``."""
    p = stats.binomtest(int(successes), int(n), p0, alternative="greater").pvalue
    rate = successes / n if n else float("nan")
    conclusion = (f"rate {rate:.4f} is significantly above {p0:.4f}" if p < 0.05
                  else f"rate {rate:.4f} is not significantly above {p0:.4f}")
    return TestResult(name, float(rate), float(p), conclusion)


def mean_ttest(x, name: str = "t-test (mean > 0)") -> TestResult:
    """One-sided one-sample t-test that the mean of ``x`` is above zero."""
    res = stats.ttest_1samp(np.asarray(x, dtype=float), 0.0, alternative="greater")
    conclusion = ("mean is significantly above zero" if res.pvalue < 0.05
                  else "mean is not significantly above zero")
    return TestResult(name, float(res.statistic), float(res.pvalue), conclusion)


def block_bootstrap_ci(metric, groups, *arrays, n_boot: int = 1000, alpha: float = 0.05,
                       seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and ``1 - alpha`` percentile CI of ``metric(*arrays)``,
    resampling whole groups (sessions) with replacement."""
    groups = np.asarray(groups)
    arrays = [np.asarray(a) for a in arrays]
    order = np.argsort(groups, kind="stable")
    groups = groups[order]
    arrays = [a[order] for a in arrays]
    uniq, starts = np.unique(groups, return_index=True)
    ends = np.r_[starts[1:], len(groups)]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([np.arange(starts[i], ends[i]) for i in pick])
        try:
            estimates.append(metric(*(a[idx] for a in arrays)))
        except ValueError:  # e.g. AUC on a resample with a single class
            continue
    lo, hi = np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(*arrays)), float(lo), float(hi)
