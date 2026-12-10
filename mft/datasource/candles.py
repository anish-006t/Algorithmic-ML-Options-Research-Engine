"""Pure helpers for 1-minute OHLCV candles: parsing broker rows, cleaning to the
NSE session, validation reports and stitching futures contracts into one
continuous series. No network access here, so everything is unit-testable."""
from __future__ import annotations

from datetime import time

import pandas as pd

from mft.features import BAR_COLUMNS

SESSION_START = time(9, 15)
LAST_BAR = time(15, 29)  # the 15:29 bar covers 15:29-15:30
BARS_PER_SESSION = 375


def rows_to_frame(rows: list[list]) -> pd.DataFrame:
    """Broker rows ``[timestamp, open, high, low, close, volume]`` -> DataFrame
    indexed by tz-naive IST bar start time."""
    if not rows:
        return pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], name="timestamp"))
    df = pd.DataFrame(rows, columns=["timestamp", *BAR_COLUMNS])
    ts = pd.to_datetime(df.pop("timestamp"))
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    return df.astype("float64")


def clean_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Drop invalid bars (non-positive prices, high < low) and bars outside
    09:15-15:29, then duplicate timestamps (keep the last valid one), sorted.
    Invalid bars go first so a bad duplicate can't displace a good bar.
    Timestamps with stray seconds (e.g. 09:21:01) are floored to their minute."""
    prices = df[["open", "high", "low", "close"]]
    df = df[(prices > 0).all(axis=1) & (df["high"] >= df["low"])]
    df = df.set_axis(df.index.floor("1min"))
    t = df.index.time
    df = df[(t >= SESSION_START) & (t <= LAST_BAR)]
    return df[~df.index.duplicated(keep="last")].sort_index()


def validation_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per session: bar count, missing minutes, first and last bar."""
    rows = []
    for d, day in df.groupby(df.index.date):
        rows.append({
            "date": d,
            "bars": len(day),
            "missing": BARS_PER_SESSION - len(day),
            "first": day.index[0].time(),
            "last": day.index[-1].time(),
            "zero_volume_bars": int((day["volume"] == 0).sum()),
        })
    return pd.DataFrame(rows)


def stitch_futures(contracts: list[tuple[pd.Timestamp, pd.DataFrame]]) -> pd.DataFrame:
    """Join monthly futures contracts into one continuous, back-adjusted series.

    ``contracts`` holds ``(expiry, candles)`` pairs. Each session is taken from
    the nearest contract that has not yet expired, so the series rolls to the
    next month the day after expiry. Earlier prices are scaled by the ratio of
    the two contracts' closes on the expiry day, so the roll does not show up
    as a fake price jump. Adds a ``contract`` column naming the expiry used.
    """
    contracts = sorted(((pd.Timestamp(e), df) for e, df in contracts if len(df)),
                       key=lambda c: c[0])
    pieces: list[pd.DataFrame] = []
    prev_expiry = None
    for expiry, df in contracts:
        dates = pd.Series(df.index.normalize(), index=df.index)
        mask = dates <= expiry
        if prev_expiry is not None:
            mask &= dates > prev_expiry
        piece = df[mask.to_numpy()].copy()
        if piece.empty:
            continue
        if pieces and prev_expiry is not None:
            # Ratio back-adjust everything before this roll.
            old_last = pieces[-1]["close"].iloc[-1]
            on_roll_day = df[df.index.normalize() == pieces[-1].index[-1].normalize()]
            if len(on_roll_day):
                ratio = on_roll_day["close"].iloc[-1] / old_last
                for p in pieces:
                    p[["open", "high", "low", "close"]] *= ratio
        piece["contract"] = expiry.date().isoformat()
        pieces.append(piece)
        prev_expiry = expiry
    if not pieces:
        return pd.DataFrame(columns=[*BAR_COLUMNS, "contract"])
    return pd.concat(pieces)
