"""Tests for mft/features.py, focused on data leakage.

A feature leaks if its value at bar ``t`` depends on anything after ``t``.
Each causal check below is also run against a deliberately leaky feature to
prove the check would catch a real leak.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mft.features import (
    FEATURE_COLUMNS, build_features, make_labels, regularize_bars,
)


def _make_bars(n_days: int = 4, seed: int = 0, drop_minutes: bool = True,
               zero_volume_day: int | None = 2) -> pd.DataFrame:
    """Random-walk 1-minute bars over ``n_days`` sessions (09:15-15:29)."""
    rng = np.random.default_rng(seed)
    frames = []
    price = 24000.0
    for d in pd.bdate_range("2025-01-06", periods=n_days):
        idx = pd.date_range(d + pd.Timedelta("9h15min"), periods=375, freq="1min")
        price *= np.exp(rng.normal(0, 0.003))  # overnight gap
        closes = price * np.exp(np.cumsum(rng.normal(0, 0.0004, len(idx))))
        opens = np.r_[price, closes[:-1]]
        spread = np.abs(rng.normal(0, 0.0003, len(idx))) * closes
        frame = pd.DataFrame({
            "open": opens,
            "high": np.maximum(opens, closes) + spread,
            "low": np.minimum(opens, closes) - spread,
            "close": closes,
            "volume": rng.integers(1_000, 50_000, len(idx)).astype(float),
        }, index=idx)
        if zero_volume_day is not None and len(frames) == zero_volume_day:
            frame["volume"] = 0.0  # index candles carry no volume
        frames.append(frame)
        price = closes[-1]
    bars = pd.concat(frames)
    if drop_minutes:
        bars = bars.drop(bars.index[[50, 51, 52, 400, 800]])
    return bars


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return _make_bars()


def _cut_points(bars: pd.DataFrame) -> list[int]:
    """Positions to test: session starts, warm-up edges, mid-session, the end."""
    n = len(bars)
    picks = {0, 1, 14, 15, 29, 30, 31, 200, 374, 375, 376, 500, 760, n - 2, n - 1}
    rng = np.random.default_rng(1)
    picks.update(rng.integers(0, n, 15).tolist())
    return sorted(p for p in picks if 0 <= p < n)


def _leaky_features(bars: pd.DataFrame) -> pd.DataFrame:
    """A feature set with one deliberate leak: the next bar's return."""
    feats = build_features(bars)
    feats["leak"] = np.log(regularize_bars(bars)["close"]).diff().shift(-1)
    return feats


def _prefix_mismatches(feature_fn, bars: pd.DataFrame) -> list[pd.Timestamp]:
    """Timestamps where computing on history-so-far differs from the batch run."""
    full = feature_fn(bars)
    bad = []
    for pos in _cut_points(bars):
        ts = bars.index[pos]
        partial = feature_fn(bars.iloc[: pos + 1])
        if not partial.loc[ts].equals(full.loc[ts]):
            bad.append(ts)
    return bad


def _perturbation_mismatches(feature_fn, bars: pd.DataFrame) -> list[pd.Timestamp]:
    """Timestamps where scrambling every later bar changes any feature <= t."""
    rng = np.random.default_rng(2)
    base = feature_fn(bars)
    bad = []
    for pos in _cut_points(bars)[:-1]:
        ts = bars.index[pos]
        scrambled = bars.copy()
        after = scrambled.index > ts
        k = int(after.sum())
        scale = rng.uniform(0.5, 2.0, k)
        for col in ("open", "high", "low", "close"):
            scrambled.loc[after, col] = scrambled.loc[after, col].to_numpy() * scale
        scrambled.loc[after, "volume"] = rng.integers(0, 10**6, k).astype(float)
        changed = feature_fn(scrambled).loc[:ts]
        try:
            pd.testing.assert_frame_equal(changed, base.loc[:ts])
        except AssertionError:
            bad.append(ts)
    return bad


# ---------------------------------------------------------------------------
# Causality (no look-ahead)
# ---------------------------------------------------------------------------

def test_bar_by_bar_matches_batch(bars):
    """Live computation (history so far) must equal the batch training value."""
    assert _prefix_mismatches(build_features, bars) == []


def test_future_bars_do_not_change_past_features(bars):
    assert _perturbation_mismatches(build_features, bars) == []


def test_checks_catch_a_deliberate_leak(bars):
    assert _prefix_mismatches(_leaky_features, bars)
    assert _perturbation_mismatches(_leaky_features, bars)


def test_no_feature_predicts_a_random_walk():
    """On a driftless random walk the future is unpredictable, so any feature
    correlating with the forward return can only be doing so through a leak."""
    walk = _make_bars(n_days=20, seed=7, drop_minutes=False, zero_volume_day=None)
    feats = build_features(walk)
    fwd = pd.concat([np.log(day["close"].shift(-5) / day["close"])
                     for _, day in walk.groupby(walk.index.date)])
    corr = feats.corrwith(fwd).abs()
    assert (corr < 0.06).all(), corr[corr >= 0.06]

    leak = _leaky_features(walk)["leak"]
    assert abs(leak.corr(fwd)) > 0.3  # the same check flags a real leak


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_labels_are_not_features(bars):
    assert "label" not in FEATURE_COLUMNS
    assert not any(c.startswith(("fwd", "target", "label")) for c in FEATURE_COLUMNS)


def test_labels_match_forward_return_and_stay_within_session(bars):
    theta = 0.0003
    labels = make_labels(bars, horizon=5, theta=theta)
    reg = regularize_bars(bars)
    for _, day in reg.groupby(reg.index.date):
        day_labels = labels.loc[day.index]
        assert day_labels.iloc[-5:].isna().all()  # horizon would cross the close
        fwd = np.log(day["close"].shift(-5) / day["close"]).iloc[:-5]
        expected = pd.Series(np.nan, index=fwd.index)
        expected[fwd > theta] = 1.0
        expected[fwd < -theta] = 0.0
        pd.testing.assert_series_equal(day_labels.iloc[:-5], expected, check_names=False)


def test_dead_zone_is_unlabelled(bars):
    labels = make_labels(bars, theta=1.0)  # no 5-minute move is 100% in log terms
    assert labels.isna().all()


# ---------------------------------------------------------------------------
# Feature details
# ---------------------------------------------------------------------------

def test_columns(bars):
    feats = build_features(bars)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats.index.equals(regularize_bars(bars).index)


def test_windows_restart_each_session(bars):
    feats = build_features(bars)
    for _, day in feats.groupby(feats.index.date):
        assert day["vol_30"].iloc[:30].isna().all()
        assert day["vol_30"].iloc[30:].notna().all()
        assert np.isnan(day["ret_1"].iloc[0])  # overnight move kept out of ret_1


def test_missing_minutes_forward_filled_not_back_filled(bars):
    reg = regularize_bars(bars)
    gap_ts = bars.index[49] + pd.Timedelta("1min")
    assert gap_ts in reg.index
    prev_close = bars["close"].iloc[49]
    filled = reg.loc[gap_ts]
    assert filled["close"] == prev_close
    assert filled[["open", "high", "low"]].eq(prev_close).all()
    assert filled["volume"] == 0.0


def test_grid_never_extends_past_last_bar(bars):
    cut = bars.iloc[:100]
    assert regularize_bars(cut).index[-1] == cut.index[-1]


def test_zero_volume_session_has_finite_vwap(bars):
    feats = build_features(bars)
    zero_day = feats[feats.index.date == sorted(set(bars.index.date))[2]]
    assert np.isfinite(zero_day["vwap_dist"]).all()
    assert (zero_day["volume_z"].dropna() == 0).all()


def test_gap_uses_previous_close_and_todays_open(bars):
    feats = build_features(bars)
    days = sorted(set(bars.index.date))
    assert feats.loc[feats.index.date == days[0], "gap"].isna().all()
    day1 = bars[bars.index.date == days[1]]
    prev_close = bars[bars.index.date == days[0]]["close"].iloc[-1]
    expected = day1["open"].iloc[0] / prev_close - 1
    assert np.allclose(feats.loc[feats.index.date == days[1], "gap"], expected)


def test_rejects_unsorted_or_duplicate_index(bars):
    with pytest.raises(ValueError):
        build_features(bars.iloc[::-1])
    with pytest.raises(ValueError):
        build_features(pd.concat([bars.iloc[:5], bars.iloc[4:6]]))
