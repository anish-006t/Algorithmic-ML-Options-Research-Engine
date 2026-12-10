"""Tests for chronological splits, dataset assembly and model persistence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mft.features import FEATURE_COLUMNS
from mft.modeling import build_dataset, load_model, save_model, select_features, split_by_date
from test_features import _make_bars

SPLITS = {"train": ("2025-01-01", "2025-01-08"), "valid": ("2025-01-09", "2025-01-10"),
          "test": ("2025-01-11", "2025-12-31")}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return build_dataset(_make_bars(n_days=8, seed=5), horizon=5, theta=0.0003)


def test_splits_are_chronological_and_disjoint(data):
    parts = split_by_date(data, SPLITS)
    assert sum(len(p) for p in parts.values()) == len(data)
    assert parts["train"].index.max() < parts["valid"].index.min()
    assert parts["valid"].index.max() < parts["test"].index.min()


def test_no_session_is_split_across_partitions(data):
    parts = split_by_date(data, SPLITS)
    seen = [set(p["session"]) for p in parts.values()]
    assert not (seen[0] & seen[1]) and not (seen[1] & seen[2]) and not (seen[0] & seen[2])


def test_overlapping_splits_are_rejected(data):
    bad = {"train": ("2025-01-01", "2025-01-09"), "valid": ("2025-01-09", "2025-01-10")}
    with pytest.raises(ValueError):
        split_by_date(data, bad)


def test_labels_never_look_past_the_split_boundary(data):
    """Each label's forward window ends inside its own session, so the last
    rows before a split boundary are unlabelled rather than peeking across."""
    parts = split_by_date(data, SPLITS)
    last_train_session = parts["train"][parts["train"]["session"] == parts["train"]["session"].max()]
    assert last_train_session["label"].iloc[-5:].isna().all()
    assert last_train_session["fwd_ret"].iloc[-5:].isna().all()


def test_label_matches_forward_return(data):
    lab = data[data["label"].notna()]
    assert ((lab["label"] == 1) == (lab["fwd_ret"] > 0.0003)).all()
    assert ((lab["label"] == 0) == (lab["fwd_ret"] < -0.0003)).all()
    dead = data[data["fwd_ret"].abs() <= 0.0003]
    assert dead["label"].isna().all()


def test_select_features_drops_constant_columns(data):
    train = data.copy()
    train["volume_z"] = 0.0
    feats = select_features(train)
    assert "volume_z" not in feats
    assert set(feats) <= set(FEATURE_COLUMNS)
    assert "fwd_ret" not in feats and "label" not in feats


def test_save_and_load_round_trip(tmp_path, data):
    from xgboost import XGBClassifier

    lab = data[data["label"].notna()]
    feats = select_features(lab)
    model = XGBClassifier(n_estimators=5, max_depth=2).fit(lab[feats], lab["label"].astype(int))
    save_model(model, tmp_path / "m", {"features": feats, "horizon": 5})
    loaded, meta = load_model(tmp_path / "m")
    assert meta["features"] == feats
    assert np.allclose(loaded.predict_proba(lab[feats]), model.predict_proba(lab[feats]))


def test_load_refuses_unknown_features(tmp_path, data):
    from xgboost import XGBClassifier

    lab = data[data["label"].notna()]
    model = XGBClassifier(n_estimators=2, max_depth=2).fit(lab[["ret_1"]], lab["label"].astype(int))
    save_model(model, tmp_path / "m", {"features": ["ret_1"]})
    meta_path = tmp_path / "m.meta.json"
    meta_path.write_text(json.dumps({"features": ["ret_1", "not_a_feature"]}))
    with pytest.raises(ValueError):
        load_model(tmp_path / "m")
