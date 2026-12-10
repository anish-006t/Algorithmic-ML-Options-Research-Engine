"""Dataset assembly, chronological splits and model persistence for the
1-minute XGBoost direction model.

Splits are by calendar date and always fall on session boundaries. Labels
never cross a session close (see ``features.make_labels``), so no label in one
split can depend on prices from the next; no extra purge gap is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, build_features, forward_returns

SPLITS = {
    "train": ("2015-01-01", "2022-12-31"),
    "valid": ("2023-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2099-12-31"),
}


def build_dataset(bars: pd.DataFrame, horizon: int = 5, theta: float = 0.0003) -> pd.DataFrame:
    """Features plus ``fwd_ret`` (forward log return), ``label`` (1 up, 0 down,
    NaN in the dead zone or near the close) and ``session`` (trading date)."""
    data = build_features(bars)
    data["fwd_ret"] = forward_returns(bars, horizon)
    data["label"] = np.where(data["fwd_ret"] > theta, 1.0,
                             np.where(data["fwd_ret"] < -theta, 0.0, np.nan))
    data["session"] = data.index.normalize()
    return data


def load_dataset(path: str | Path, horizon: int = 5, theta: float = 0.0003,
                 cache_dir: str | Path = "data/features") -> pd.DataFrame:
    """``build_dataset`` on a candle parquet, cached until the data or the
    feature code changes."""
    src = Path(path)
    here = Path(__file__).parent
    deps = [src, here / "features.py", here / "modeling.py"]
    cache = Path(cache_dir) / f"{src.stem}_h{horizon}_t{theta * 1e4:g}.parquet"
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in deps):
        return pd.read_parquet(cache)
    data = build_dataset(pd.read_parquet(src), horizon, theta)
    cache.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache)
    return data


def split_by_date(data: pd.DataFrame, splits: dict = SPLITS) -> dict[str, pd.DataFrame]:
    """Partition rows into the named, non-overlapping date ranges."""
    out = {}
    for name, (start, end) in splits.items():
        out[name] = data.loc[(data.index >= pd.Timestamp(start))
                             & (data.index < pd.Timestamp(end) + pd.Timedelta(days=1))]
    _check_disjoint(out)
    return out


def select_features(train: pd.DataFrame) -> list[str]:
    """Feature columns that vary in the training data. Constant columns (e.g.
    ``volume_z`` on index data, which has no volume) carry no information.
    Decided on train only so the choice can't peek at later data."""
    return [c for c in FEATURE_COLUMNS if train[c].nunique(dropna=True) > 1]


def save_model(model, path: str | Path, meta: dict) -> None:
    """Save an XGBoost model as JSON with a ``.meta.json`` describing how its
    inputs were built."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path.with_suffix(".json"))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load_model(path: str | Path):
    """Load a saved model, refusing one whose features no longer exist in
    ``features.py`` (that model would be fed different inputs than it learned)."""
    from xgboost import XGBClassifier

    path = Path(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    unknown = [f for f in meta["features"] if f not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError(f"model expects features missing from features.py: {unknown}")
    model = XGBClassifier()
    model.load_model(path.with_suffix(".json"))
    return model, meta


def _check_disjoint(parts: dict[str, pd.DataFrame]) -> None:
    sessions = {name: set(df.index.normalize()) for name, df in parts.items()}
    names = list(sessions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sessions[a] & sessions[b]:
                raise ValueError(f"splits {a} and {b} share sessions")
