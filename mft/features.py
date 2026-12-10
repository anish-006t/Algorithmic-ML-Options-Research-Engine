"""Shared feature and label construction for the 1-minute ML pipeline.

This is the single source of truth for features: training, the bar backtest,
the prediction API and live paper trading all call ``build_features`` so the
model always sees identically computed inputs.

Leakage rules every feature here follows (enforced by tests/test_features.py):

- **Causal only.** A feature at bar ``t`` uses bars ``<= t`` and nothing later:
  trailing rolling windows (never ``center=True``), ``diff``/``shift`` with
  positive lags only, recursive EWMs, cumulative sums.
- **No whole-dataset statistics.** Nothing is normalized with a mean/std
  computed over the full history; z-scores use trailing windows.
- **No full-day aggregates.** Intraday features (VWAP, minute-of-day) use only
  the session so far, never the day's eventual high/low/close/volume.
- **Gaps are forward-filled, never back-filled.**
- **Labels are separate.** ``make_labels`` is the only code that looks forward,
  and its output is never part of ``FEATURE_COLUMNS``.

Rolling windows restart each session, so the overnight gap does not leak into
intraday returns or volatility; the gap is exposed explicitly as ``gap``.
"""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

SESSION_OPEN = time(9, 15)
SESSION_MINUTES = 375  # 09:15 -> 15:30
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]

FEATURE_COLUMNS = [
    "ret_1", "ret_5", "ret_15",
    "vol_5", "vol_15", "vol_30",
    "hl_range", "atr_14",
    "mom_15", "mom_30",
    "rsi_14", "vwap_dist",
    "volume_z",
    "tod_sin", "tod_cos", "mins_to_close",
    "gap",
]


def regularize_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Put each session on a complete 1-minute grid between its first and last
    observed bar. Missing minutes carry the previous close forward as a flat
    bar with zero volume. The grid never extends past the last observed bar,
    so no future rows are fabricated."""
    _check_bars(bars)
    days = []
    for _, day in bars.groupby(bars.index.date, sort=True):
        grid = pd.date_range(day.index[0], day.index[-1], freq="1min")
        if len(grid) == len(day):
            days.append(day[BAR_COLUMNS])
            continue
        day = day[BAR_COLUMNS].reindex(grid)
        missing = day["close"].isna()
        day["close"] = day["close"].ffill()
        for col in ("open", "high", "low"):
            day.loc[missing, col] = day.loc[missing, "close"]
        day.loc[missing, "volume"] = 0.0
        days.append(day)
    return pd.concat(days)


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute ``FEATURE_COLUMNS`` for every bar of ``bars``.

    ``bars`` must have a sorted, unique ``DatetimeIndex`` of 1-minute bar start
    times and the columns ``open, high, low, close, volume``. Early bars of each
    session are NaN until their trailing windows fill (30 bars for the longest).
    """
    bars = regularize_bars(bars)
    feats = pd.concat(
        [_session_features(day) for _, day in bars.groupby(bars.index.date, sort=True)]
    )
    feats["gap"] = _overnight_gap(bars)
    return feats[FEATURE_COLUMNS]


def make_labels(bars: pd.DataFrame, horizon: int = 5, theta: float = 0.0003) -> pd.Series:
    """Direction label for each bar: 1 if the log return from this bar's close
    to the close ``horizon`` bars later exceeds ``+theta``, 0 if it is below
    ``-theta``, NaN inside the dead zone or when the horizon runs past the end
    of the session (labels never span the overnight gap).

    Together with ``forward_returns`` this is the only code that looks
    forward in time."""
    fwd = forward_returns(bars, horizon)
    labels = pd.Series(np.nan, index=fwd.index, name="label")
    labels[fwd > theta] = 1.0
    labels[fwd < -theta] = 0.0
    return labels


def forward_returns(bars: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """Log return from each bar's close to the close ``horizon`` bars later,
    NaN where that would cross the session close. Used for labels and for
    measuring trading edge; never as a model input."""
    bars = regularize_bars(bars)
    return pd.concat([
        np.log(day["close"].shift(-horizon) / day["close"])
        for _, day in bars.groupby(bars.index.date, sort=True)
    ]).rename("fwd_ret")


def _session_features(day: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = day["close"], day["high"], day["low"], day["volume"]
    log_close = np.log(close)
    ret_1 = log_close.diff()
    out = pd.DataFrame(index=day.index)

    out["ret_1"] = ret_1
    out["ret_5"] = log_close.diff(5)
    out["ret_15"] = log_close.diff(15)
    for w in (5, 15, 30):
        out[f"vol_{w}"] = ret_1.rolling(w, min_periods=w).std()

    prev_close = close.shift()
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1, skipna=False)
    out["hl_range"] = (high - low) / close
    out["atr_14"] = true_range.rolling(14, min_periods=14).mean() / close

    # Momentum = distance from the trailing moving average.
    for w in (15, 30):
        out[f"mom_{w}"] = close / close.rolling(w, min_periods=w).mean() - 1

    out["rsi_14"] = _rsi(close, 14)
    out["vwap_dist"] = close / _session_vwap(day) - 1

    vol_mean = volume.rolling(30, min_periods=30).mean()
    vol_std = volume.rolling(30, min_periods=30).std()
    out["volume_z"] = ((volume - vol_mean) / vol_std).where(vol_std > 0, 0.0)
    out.loc[vol_mean.isna(), "volume_z"] = np.nan

    minute = (day.index - day.index.normalize()).total_seconds() / 60 - (
        SESSION_OPEN.hour * 60 + SESSION_OPEN.minute
    )
    phase = 2 * np.pi * minute / SESSION_MINUTES
    out["tod_sin"] = np.sin(phase)
    out["tod_cos"] = np.cos(phase)
    # Minutes left after this bar closes.
    out["mins_to_close"] = SESSION_MINUTES - minute - 1
    return out


def _rsi(close: pd.Series, n: int) -> pd.Series:
    """Wilder's RSI via a recursive EWM, which only ever looks backward."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    rsi = 100 - 100 / (1 + rs)
    # No losses in the window: RSI is 100 (or 50 when nothing moved at all).
    rsi = rsi.where(loss > 0, np.where(gain > 0, 100.0, 50.0))
    return rsi.where(gain.notna())


def _session_vwap(day: pd.DataFrame) -> pd.Series:
    """Cumulative VWAP of the session so far. Index candles carry no volume;
    until any volume has traded, fall back to the running mean typical price."""
    typical = (day["high"] + day["low"] + day["close"]) / 3
    cum_vol = day["volume"].cumsum()
    vwap = (typical * day["volume"]).cumsum() / cum_vol
    running_mean = typical.expanding().mean()
    return vwap.where(cum_vol > 0, running_mean)


def _overnight_gap(bars: pd.DataFrame) -> pd.Series:
    """Session open / previous session's last close - 1, constant through the
    session. Both prices are known from the first bar of the day onwards."""
    dates = pd.Series(bars.index.date, index=bars.index)
    day_open = bars["open"].groupby(dates).first()
    prev_close = bars["close"].groupby(dates).last().shift()
    gap = day_open / prev_close - 1
    return dates.map(gap).astype("float64")


def _check_bars(bars: pd.DataFrame) -> None:
    missing = [c for c in BAR_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"bars missing columns: {missing}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise TypeError("bars must have a DatetimeIndex")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("bars index must be sorted and unique")
