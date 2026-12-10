"""Import a 1-minute OHLCV CSV (e.g. a Kaggle NIFTY dataset) into the
pipeline's candle format, with the same cleaning and validation report as
``download_history.py``.

Expects a header with ``date, open, high, low, close, volume`` where ``date``
is the bar start time in IST. Usage::

    python scripts/import_csv.py "data/raw/NIFTY 50_minute.csv" NIFTY_INDEX_1m
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mft.datasource.candles import clean_candles, validation_report
from mft.features import BAR_COLUMNS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("name", help="output name, e.g. NIFTY_INDEX_1m")
    p.add_argument("--out", default="data/candles")
    p.add_argument("--min-bars", type=int, default=300,
                   help="drop sessions with fewer bars (half days, broken data)")
    args = p.parse_args()

    raw = pd.read_csv(args.csv, parse_dates=["date"]).set_index("date")
    raw.index = raw.index.tz_localize(None) if raw.index.tz is not None else raw.index
    raw.index.name = "timestamp"
    candles = clean_candles(raw[BAR_COLUMNS].astype("float64"))

    report = validation_report(candles)
    short = report.loc[report["bars"] < args.min_bars, "date"]
    candles = candles[~pd.Index(candles.index.date).isin(short)]
    report = report[report["bars"] >= args.min_bars]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    candles.to_parquet(out / f"{args.name}.parquet")
    report.to_csv(out / f"{args.name}_report.csv", index=False)
    print(f"{args.name}: {len(raw):,} raw rows -> {len(candles):,} bars over {len(report)} sessions "
          f"({report['date'].min()} -> {report['date'].max()})")
    print(f"dropped {len(raw) - len(candles) - int(report['missing'].clip(upper=0).sum()):,} rows "
          f"(invalid, out-of-session, duplicate, or in {len(short)} short sessions)")
    print(f"missing minutes in kept sessions: {int(report['missing'].clip(lower=0).sum()):,}; "
          f"sessions missing >30 bars: {int((report['missing'] > 30).sum())}")


if __name__ == "__main__":
    main()
