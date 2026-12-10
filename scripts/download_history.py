"""Download NIFTY 1-minute history from Angel One SmartAPI.

Writes to ``data/candles/``:
  NIFTY_INDEX_1m.parquet   NIFTY 50 index (long history; no volume)
  NIFTY_FUT_1m.parquet     listed NIFTY futures stitched into one series
  *_report.csv             per-session bar counts and gaps

Usage::

    python scripts/download_history.py --months 24

Needs SmartAPI credentials in ``.env`` (see ``.env.example``). The broker only
lists currently tradable futures, so the futures series covers those contracts'
history; the index series is the fallback for long-range training.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mft.datasource.candles import clean_candles, stitch_futures, validation_report
from mft.datasource.smartapi_client import NIFTY_INDEX_TOKEN, SmartAPIClient


def _save(df, out: Path, name: str) -> None:
    df.to_parquet(out / f"{name}.parquet")
    report = validation_report(df)
    report.to_csv(out / f"{name}_report.csv", index=False)
    print(f"{name}: {len(df):,} bars over {len(report)} sessions "
          f"({report['date'].min()} -> {report['date'].max()}), "
          f"{int(report['missing'].clip(lower=0).sum()):,} missing minutes, "
          f"{int((report['missing'] > 30).sum())} sessions missing >30 bars")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--out", default="data/candles")
    p.add_argument("--skip-futures", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    end = datetime.now().replace(hour=15, minute=30, second=0, microsecond=0)
    start = (end - timedelta(days=30 * args.months)).replace(hour=9, minute=15)

    client = SmartAPIClient()
    client.login()

    print(f"Downloading NIFTY index {start:%Y-%m-%d} -> {end:%Y-%m-%d} ...")
    index = clean_candles(client.fetch_candles("NSE", NIFTY_INDEX_TOKEN, start, end))
    _save(index, out, "NIFTY_INDEX_1m")

    if args.skip_futures:
        return
    contracts = []
    for row in client.futures_contracts("NIFTY").itertuples():
        print(f"Downloading {row.symbol} (expiry {row.expiry:%Y-%m-%d}) ...")
        candles = clean_candles(client.fetch_candles("NFO", row.token, start, end))
        contracts.append((row.expiry, candles))
    futures = stitch_futures(contracts)
    if len(futures):
        _save(futures, out, "NIFTY_FUT_1m")
    else:
        print("No futures candles returned; train on the index series instead.")


if __name__ == "__main__":
    main()
