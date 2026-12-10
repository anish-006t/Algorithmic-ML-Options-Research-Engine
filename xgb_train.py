"""Train and evaluate the XGBoost 5-minute NIFTY direction model.

Chronological splits (see ``mft.modeling.SPLITS``):
  train 2015-2022 -> fit; valid 2023-2024 -> Optuna tuning, early stopping and
  threshold choice; test 2025+ -> evaluated once with a model refit on
  train + valid.

Outputs: ``models/xgb_nifty_1m.json`` (+ ``.meta.json``),
``reports/model_report.json`` and ``reports/figures/model_*.png``; every run
and Optuna trial is logged to MLflow (``mlflow ui --backend-store-uri
sqlite:///mlflow.db``).

Usage::

    python xgb_train.py --trials 30
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from xgboost import XGBClassifier

from mft import stats as st
from mft.modeling import SPLITS, load_dataset, save_model, select_features, split_by_date

FIG_DIR = Path("reports/figures")
REPORT = Path("reports/model_report.json")
BASE_PARAMS = dict(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                   n_jobs=-1)
THRESHOLDS = [0.50, 0.51, 0.52, 0.53, 0.55, 0.57, 0.60]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path: str, horizon: int, theta: float) -> pd.DataFrame:
    """Features + labels, cached until the data or feature code changes."""
    return load_dataset(path, horizon, theta)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label"].notna()]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "predicted_up_rate": float(pred.mean()),
        "actual_up_rate": float(np.mean(y)),
    }


def baselines(df: pd.DataFrame, majority: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Simple rules to beat: ``name -> (score, predicted class)``."""
    n = len(df)
    rng = np.random.default_rng(seed)
    ret5 = df["ret_5"].fillna(0).to_numpy()
    ret15 = df["ret_15"].fillna(0).to_numpy()
    return {
        "majority": (np.full(n, float(majority)), np.full(n, majority)),
        "random": (rng.random(n), rng.integers(0, 2, n)),
        "momentum_15m": (ret15, (ret15 > 0).astype(int)),
        "reversal_5m": (-ret5, (ret5 < 0).astype(int)),
    }


def baseline_table(df: pd.DataFrame, majority: int, seed: int) -> dict:
    y = df["label"].to_numpy().astype(int)
    out = {}
    for name, (score, pred) in baselines(df, majority, seed).items():
        auc = roc_auc_score(y, score) if np.unique(score).size > 1 else 0.5
        out[name] = {"accuracy": accuracy_score(y, pred), "roc_auc": auc}
    return out


def confidence_table(df: pd.DataFrame, p: np.ndarray, cost_bps: float) -> pd.DataFrame:
    """Trading view on *every* bar (dead zone included): go long when
    ``p >= t``, short when ``p <= 1 - t``, and measure the forward return the
    model would have captured, before and after a round-trip cost."""
    fwd = df["fwd_ret"].to_numpy()
    valid = ~np.isnan(fwd)
    rows = []
    for t in THRESHOLDS:
        long = (p >= t) & valid
        short = (p <= 1 - t) & valid & ~long
        trade = long | short
        signed = np.where(long, fwd, -fwd)[trade]
        edge = signed.mean() * 1e4 if trade.any() else np.nan
        rows.append({
            "threshold": t,
            "coverage": trade.sum() / valid.sum(),
            "trades": int(trade.sum()),
            "hit_rate": float((signed > 0).mean()) if trade.any() else np.nan,
            "gross_edge_bps": edge,
            "net_edge_bps": edge - cost_bps,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def fit(X, y, params: dict, n_estimators: int, seed: int, eval_set=None) -> XGBClassifier:
    model = XGBClassifier(n_estimators=n_estimators, random_state=seed,
                          early_stopping_rounds=50 if eval_set else None,
                          **BASE_PARAMS, **params)
    model.fit(X, y, eval_set=eval_set, verbose=False)
    return model


def tune(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], trials: int,
         seed: int, log_trial) -> optuna.Study:
    Xtr, ytr = train[features], train["label"].astype(int)
    Xva, yva = valid[features], valid["label"].astype(int)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 500, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        model = fit(Xtr, ytr, params, 1000, seed, eval_set=[(Xva, yva)])
        auc = roc_auc_score(yva, model.predict_proba(Xva)[:, 1])
        trial.set_user_attr("n_trees", int(model.best_iteration) + 1)
        log_trial(trial.number, params, auc, int(model.best_iteration) + 1)
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study


def walk_forward(data: pd.DataFrame, features: list[str], params: dict, n_trees: int,
                 seed: int, years: range) -> pd.DataFrame:
    """Expanding-window check of stability across market regimes: for each
    year, train on every earlier year and test on that year."""
    rows = []
    lab = labelled(data)
    for year in years:
        tr = lab[lab.index.year < year]
        te = lab[lab.index.year == year]
        if te.empty:
            continue
        model = fit(tr[features], tr["label"].astype(int), params, n_trees, seed)
        p = model.predict_proba(te[features])[:, 1]
        y = te["label"].astype(int)
        rows.append({
            "year": year, "train_rows": len(tr), "test_rows": len(te),
            "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p >= 0.5),
            "reversal_5m_auc": roc_auc_score(y, -te["ret_5"].fillna(0)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_fig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"model_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_all(test_df, p_test, majority, seed, importance, wf, conf_valid, conf_test,
             cost_bps) -> list[Path]:
    y = test_df["label"].astype(int).to_numpy()
    paths = []

    fig, ax = plt.subplots(figsize=(5.2, 5))
    for name, score in [("XGBoost", p_test)] + [
            (n, s) for n, (s, _) in baselines(test_df, majority, seed).items()
            if n in ("reversal_5m", "momentum_15m")]:
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, lw=1.3, label=f"{name} (AUC {roc_auc_score(y, score):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random (0.500)")
    ax.set(title="ROC curve, test set (2025-2026)", xlabel="false positive rate",
           ylabel="true positive rate")
    ax.legend(fontsize=8)
    paths.append(save_fig(fig, "roc"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    prob_true, prob_pred = calibration_curve(y, p_test, n_bins=10, strategy="quantile")
    axes[0].plot(prob_pred, prob_true, "o-", label="XGBoost")
    lim = [min(prob_pred.min(), prob_true.min()) - 0.01, max(prob_pred.max(), prob_true.max()) + 0.01]
    axes[0].plot(lim, lim, "k--", lw=0.8, label="perfectly calibrated")
    axes[0].set(title="Calibration, test set", xlabel="predicted P(UP)", ylabel="observed UP rate")
    axes[0].legend(fontsize=8)
    axes[1].hist(p_test, bins=60, color="steelblue")
    axes[1].set(title="Distribution of predicted P(UP)", xlabel="predicted P(UP)")
    paths.append(save_fig(fig, "calibration"))

    fig, ax = plt.subplots(figsize=(4.4, 4))
    cm = confusion_matrix(y, (p_test >= 0.5).astype(int))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["DOWN", "UP"])
    ax.set_yticks([0, 1], ["DOWN", "UP"])
    ax.set(title="Confusion matrix, test set", xlabel="predicted", ylabel="actual")
    ax.grid(False)
    paths.append(save_fig(fig, "confusion_matrix"))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp = importance.sort_values()
    ax.barh(imp.index, imp.values, color="steelblue")
    ax.set(title="Feature importance (gain)", xlabel="share of total gain")
    paths.append(save_fig(fig, "feature_importance"))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(wf))
    ax.bar(x - 0.2, wf["roc_auc"], 0.4, label="XGBoost")
    ax.bar(x + 0.2, wf["reversal_5m_auc"], 0.4, label="5-min reversal rule")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, wf["year"].astype(str))
    lo = min(wf["roc_auc"].min(), wf["reversal_5m_auc"].min())
    hi = max(wf["roc_auc"].max(), wf["reversal_5m_auc"].max())
    ax.set_ylim(min(lo, 0.5) - 0.005, hi + 0.005)
    ax.set(title="Walk-forward AUC by year (train on all earlier years)", ylabel="ROC-AUC")
    ax.legend(fontsize=8)
    paths.append(save_fig(fig, "walk_forward"))

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, tab in [("validation", conf_valid), ("test", conf_test)]:
        ax.plot(tab["threshold"], tab["gross_edge_bps"], "o-", label=f"gross edge, {name}")
    ax.axhline(cost_bps, color="firebrick", ls="--", lw=1, label=f"round-trip cost ({cost_bps:g} bps)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set(title="Average 5-min return captured per trade vs confidence threshold",
           xlabel="threshold t (trade when P(UP) >= t or <= 1 - t)", ylabel="bps per trade")
    ax.legend(fontsize=8)
    paths.append(save_fig(fig, "confidence_edge"))
    return paths


# ---------------------------------------------------------------------------
# MLflow (optional)
# ---------------------------------------------------------------------------
class Tracker:
    def __init__(self, enabled: bool, uri: str, experiment: str):
        self.enabled = enabled
        if enabled:
            import mlflow
            self.mlflow = mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    def start(self, name: str):
        if self.enabled:
            self.mlflow.start_run(run_name=name)

    def log_trial(self, number: int, params: dict, auc: float, n_trees: int) -> None:
        if self.enabled:
            with self.mlflow.start_run(run_name=f"trial-{number}", nested=True):
                self.mlflow.log_params({**params, "n_trees": n_trees})
                self.mlflow.log_metric("valid_roc_auc", auc)

    def log(self, params: dict, metrics: dict, artifacts: list[Path]) -> None:
        if not self.enabled:
            return
        self.mlflow.log_params(params)
        self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                 if v is not None and np.isfinite(v)})
        for path in artifacts:
            self.mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self.enabled:
            self.mlflow.end_run()


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Train the XGBoost 5-min direction model.")
    p.add_argument("--data", default="data/candles/NIFTY_INDEX_1m.parquet")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--theta", type=float, default=0.0003, help="dead zone, log-return units")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--cost-bps", type=float, default=3.0, help="round-trip cost for edge analysis")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/xgb_nifty_1m")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    args = p.parse_args()
    t0 = time.time()

    data = load_data(args.data, args.horizon, args.theta)
    parts = split_by_date(data)
    features = select_features(parts["train"])
    lab = {k: labelled(v) for k, v in parts.items()}
    for k, v in parts.items():
        print(f"{k:5s}: {v.index[0]:%Y-%m-%d} -> {v.index[-1]:%Y-%m-%d}  "
              f"{v['session'].nunique():,} sessions  {len(lab[k]):,} labelled rows  "
              f"UP {lab[k]['label'].mean():.1%}")
    print(f"features ({len(features)}): {', '.join(features)}")

    tracker = Tracker(not args.no_mlflow, args.mlflow_uri, "nifty-xgb-direction")
    tracker.start(f"xgb-h{args.horizon}-t{args.theta * 1e4:g}bps")

    # 1. Tune on validation.
    print(f"\nOptuna: {args.trials} trials (train 2015-2022, score = validation AUC) ...")
    study = tune(lab["train"], lab["valid"], features, args.trials, args.seed, tracker.log_trial)
    best_params = study.best_params
    n_trees = study.best_trial.user_attrs["n_trees"]
    print(f"best validation AUC {study.best_value:.4f} with {n_trees} trees: {best_params}")

    # 2. Validation view of the tuned model; choose the trading threshold here.
    majority = int(lab["train"]["label"].mean() >= 0.5)
    m_valid = fit(lab["train"][features], lab["train"]["label"].astype(int), best_params,
                  n_trees, args.seed)
    p_valid_lab = m_valid.predict_proba(lab["valid"][features])[:, 1]
    p_valid_all = m_valid.predict_proba(parts["valid"][features])[:, 1]
    conf_valid = confidence_table(parts["valid"], p_valid_all, args.cost_bps)
    candidates = conf_valid[conf_valid["trades"] >= 200]
    p_enter = float(candidates.loc[candidates["net_edge_bps"].idxmax(), "threshold"])

    # 3. Final model on train + valid, evaluated once on test.
    trval = pd.concat([lab["train"], lab["valid"]])
    final = fit(trval[features], trval["label"].astype(int), best_params, n_trees, args.seed)
    y_test = lab["test"]["label"].astype(int).to_numpy()
    p_test = final.predict_proba(lab["test"][features])[:, 1]
    p_test_all = final.predict_proba(parts["test"][features])[:, 1]
    conf_test = confidence_table(parts["test"], p_test_all, args.cost_bps)

    results = {
        "valid": classification_metrics(lab["valid"]["label"].astype(int), p_valid_lab),
        "test": classification_metrics(y_test, p_test),
        "baselines_valid": baseline_table(lab["valid"], majority, args.seed),
        "baselines_test": baseline_table(lab["test"], majority, args.seed),
    }

    # 4. Hypothesis tests on the test set.
    pred_test = (p_test >= 0.5).astype(int)
    base_preds = {n: pr for n, (_, pr) in baselines(lab["test"], majority, args.seed).items()}
    sessions = lab["test"]["session"].to_numpy()
    auc, lo, hi = st.block_bootstrap_ci(roc_auc_score, sessions, y_test, p_test, n_boot=500,
                                        seed=args.seed)
    tests = [
        st.binomial_test(int((pred_test == y_test).sum()), len(y_test),
                         results["baselines_test"]["majority"]["accuracy"],
                         "Accuracy above the majority-class rate (binomial)"),
        st.mcnemar_test(y_test, pred_test, base_preds["majority"], "XGBoost vs majority (McNemar)",
                       "XGBoost", "the majority class"),
        st.mcnemar_test(y_test, pred_test, base_preds["reversal_5m"], "XGBoost vs 5-min reversal (McNemar)",
                       "XGBoost", "the 5-min reversal rule"),
        st.mcnemar_test(y_test, pred_test, base_preds["momentum_15m"], "XGBoost vs 15-min momentum (McNemar)",
                       "XGBoost", "the 15-min momentum rule"),
    ]
    results["tests"] = [t.as_dict() for t in tests]
    results["test_auc_ci95"] = {"auc": auc, "low": lo, "high": hi,
                                "method": "block bootstrap by session, 500 resamples"}
    results["auc_ci_excludes_0.5"] = bool(lo > 0.5)

    # 5. Stability across years (hyperparameters were tuned on 2023-2024).
    wf = walk_forward(data, features, best_params, n_trees, args.seed, range(2017, 2025))
    for year in sorted(set(lab["test"].index.year)):
        mask = lab["test"].index.year == year
        wf.loc[len(wf)] = {
            "year": year, "train_rows": len(trval), "test_rows": int(mask.sum()),
            "roc_auc": roc_auc_score(y_test[mask], p_test[mask]),
            "accuracy": accuracy_score(y_test[mask], pred_test[mask]),
            "reversal_5m_auc": roc_auc_score(y_test[mask], -lab["test"]["ret_5"].fillna(0)[mask]),
        }

    gain = pd.Series(final.get_booster().get_score(importance_type="gain"))
    importance = (gain / gain.sum()).reindex(features).fillna(0.0)
    results.update({
        "walk_forward": wf.to_dict("records"),
        "confidence_valid": conf_valid.to_dict("records"),
        "confidence_test": conf_test.to_dict("records"),
        "p_enter": p_enter,
        "feature_importance": importance.sort_values(ascending=False).to_dict(),
        "best_params": best_params,
        "n_trees": n_trees,
        "optuna_best_valid_auc": study.best_value,
        "features": features,
        "splits": SPLITS,
        "runtime_s": round(time.time() - t0, 1),
    })

    figs = plot_all(lab["test"], p_test, majority, args.seed, importance, wf, conf_valid,
                    conf_test, args.cost_bps)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2, default=float))

    meta = {
        "features": features, "horizon": args.horizon, "theta": args.theta,
        "p_enter": p_enter, "best_params": best_params, "n_trees": n_trees,
        "trained_on": {"from": str(trval.index[0]), "to": str(trval.index[-1]),
                       "rows": len(trval)},
        "data": args.data, "splits": SPLITS,
        "test_metrics": results["test"], "test_auc_ci95": results["test_auc_ci95"],
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                     "pandas": pd.__version__},
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    save_model(final, args.out, meta)

    flat = {f"{split}_{k}": v for split in ("valid", "test") for k, v in results[split].items()}
    flat.update({"test_auc_ci_low": lo, "test_auc_ci_high": hi, "p_enter": p_enter})
    tracker.log({"horizon": args.horizon, "theta": args.theta, "features": len(features),
                 "n_trees": n_trees, **{f"best_{k}": v for k, v in best_params.items()}},
                flat, figs + [REPORT, Path(args.out).with_suffix(".json"),
                              Path(args.out).with_suffix(".meta.json")])
    tracker.end()
    _print_summary(results, wf, conf_valid, conf_test)


def _print_summary(r: dict, wf: pd.DataFrame, conf_valid: pd.DataFrame, conf_test: pd.DataFrame) -> None:
    pd.set_option("display.width", 140)
    print("\n=== Classification (labelled bars, threshold 0.5) ===")
    print(pd.DataFrame({k: r[k] for k in ("valid", "test")}).round(4).to_string())
    print("\n=== Baselines on test ===")
    print(pd.DataFrame(r["baselines_test"]).T.round(4).to_string())
    ci = r["test_auc_ci95"]
    print(f"\nTest AUC {ci['auc']:.4f}, 95% CI [{ci['low']:.4f}, {ci['high']:.4f}] ({ci['method']})")
    print("\n=== Hypothesis tests (test set) ===")
    for t in r["tests"]:
        print(f"- {t['name']}: statistic {t['statistic']:.4g}, p = {t['pvalue']:.3g} -> {t['conclusion']}")
    print("\n=== Walk-forward by year ===")
    print(wf.round(4).to_string(index=False))
    print(f"\n=== Trading edge vs confidence (chosen p_enter on validation: {r['p_enter']}) ===")
    print("validation:\n" + conf_valid.round(4).to_string(index=False))
    print("test:\n" + conf_test.round(4).to_string(index=False))
    print("\nTop features by gain:", ", ".join(f"{k} {v:.1%}" for k, v in list(r["feature_importance"].items())[:6]))
    print(f"\nruntime {r['runtime_s']}s; report -> {REPORT}; figures -> {FIG_DIR}/model_*.png")


if __name__ == "__main__":
    main()
