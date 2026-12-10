"""Tests for the SmartAPI data layer using a fake broker connection."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mft.datasource.smartapi_client as sc
from mft.datasource.candles import (
    clean_candles, rows_to_frame, stitch_futures, validation_report,
)


class FakeConnection:
    """Serves one bar per minute for any requested range; can fail N times."""

    def __init__(self, fail_first: int = 0):
        self.calls: list[dict] = []
        self.fail_first = fail_first

    def getCandleData(self, params):
        self.calls.append(params)
        if len(self.calls) <= self.fail_first:
            return {"status": False, "message": "Access denied because of exceeding access rate"}
        start = pd.Timestamp(params["fromdate"])
        end = pd.Timestamp(params["todate"])
        idx = [t for t in pd.date_range(start, end, freq="1min")
               if pd.Timestamp("09:15").time() <= t.time() <= pd.Timestamp("15:29").time()]
        rows = [[t.strftime("%Y-%m-%dT%H:%M:%S+05:30"), 100.0, 101.0, 99.0, 100.5, 10]
                for t in idx]
        return {"status": True, "data": rows}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(sc._time, "sleep", lambda s: None)


def test_rows_to_frame_converts_to_naive_ist():
    df = rows_to_frame([["2025-01-06T09:15:00+05:30", 1, 2, 0.5, 1.5, 100]])
    assert df.index[0] == pd.Timestamp("2025-01-06 09:15")
    assert df.index.tz is None
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_fetch_candles_chunks_requests_and_dedupes():
    client = sc.SmartAPIClient(connection=FakeConnection())
    df = client.fetch_candles("NSE", "99926000", datetime(2025, 1, 1, 9, 15),
                              datetime(2025, 3, 31, 15, 30))
    calls = client.conn.calls
    assert len(calls) == 3  # 90 days in <=30-day requests
    for c in calls:
        span = pd.Timestamp(c["todate"]) - pd.Timestamp(c["fromdate"])
        assert span <= pd.Timedelta(days=sc.MAX_DAYS_PER_REQUEST["ONE_MINUTE"])
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates


def test_fetch_candles_retries_then_succeeds():
    client = sc.SmartAPIClient(connection=FakeConnection(fail_first=2))
    df = client.fetch_candles("NSE", "1", datetime(2025, 1, 6, 9, 15), datetime(2025, 1, 6, 15, 30))
    assert len(df) == 375


def test_fetch_candles_gives_up_after_max_retries():
    client = sc.SmartAPIClient(connection=FakeConnection(fail_first=99))
    with pytest.raises(sc.SmartAPIError):
        client.fetch_candles("NSE", "1", datetime(2025, 1, 6, 9, 15), datetime(2025, 1, 6, 15, 30))


def test_not_logged_in_raises():
    with pytest.raises(sc.SmartAPIError):
        sc.SmartAPIClient().fetch_candles("NSE", "1", datetime(2025, 1, 6), datetime(2025, 1, 6))


def _bars(day: str, close: float, n: int = 375) -> pd.DataFrame:
    idx = pd.date_range(f"{day} 09:15", periods=n, freq="1min")
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 10.0}, index=idx)


def test_clean_candles_drops_out_of_session_duplicates_and_bad_bars():
    df = _bars("2025-01-06", 100.0)
    extra = pd.DataFrame({"open": [100.0, 0.0], "high": [101.0, 1.0], "low": [99.0, 1.0],
                          "close": [100.0, 1.0], "volume": [1.0, 1.0]},
                         index=pd.to_datetime(["2025-01-06 15:35", "2025-01-06 10:00"]))
    cleaned = clean_candles(pd.concat([df, extra]))
    assert cleaned.index.max().time() <= pd.Timestamp("15:29").time()
    assert not cleaned.index.has_duplicates
    assert (cleaned["close"] > 0).all()
    assert len(cleaned) == 375


def test_clean_candles_floors_stray_seconds_to_the_minute():
    df = _bars("2025-01-06", 100.0)
    jittered = df.rename(index={pd.Timestamp("2025-01-06 09:21"): pd.Timestamp("2025-01-06 09:21:01")})
    dup = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.7, "volume": 1.0},
                       index=[pd.Timestamp("2025-01-06 09:30:05")])
    cleaned = clean_candles(pd.concat([jittered, dup]))
    assert (cleaned.index.second == 0).all()
    assert pd.Timestamp("2025-01-06 09:21") in cleaned.index
    assert len(cleaned) == 375
    assert cleaned.loc["2025-01-06 09:30", "close"] == 100.7  # later duplicate wins


def test_validation_report_counts_missing_minutes():
    df = _bars("2025-01-06", 100.0).drop(pd.Timestamp("2025-01-06 10:00"))
    report = validation_report(df)
    assert report.loc[0, "bars"] == 374 and report.loc[0, "missing"] == 1


def test_stitch_futures_rolls_after_expiry_and_back_adjusts():
    jan = pd.concat([_bars("2025-01-29", 100.0), _bars("2025-01-30", 102.0)])
    feb = pd.concat([_bars("2025-01-30", 104.0), _bars("2025-01-31", 105.0)])
    out = stitch_futures([(pd.Timestamp("2025-02-27"), feb), (pd.Timestamp("2025-01-30"), jan)])

    assert out.loc["2025-01-30", "contract"].eq("2025-01-30").all()
    assert out.loc["2025-01-31", "contract"].eq("2025-02-27").all()
    ratio = 104.0 / 102.0  # Feb vs Jan close on the expiry day
    assert out.loc["2025-01-29", "close"].iloc[-1] == pytest.approx(100.0 * ratio)
    assert out.loc["2025-01-30", "close"].iloc[-1] == pytest.approx(104.0)  # no jump at roll
    assert out.loc["2025-01-31", "close"].iloc[0] == pytest.approx(105.0)
