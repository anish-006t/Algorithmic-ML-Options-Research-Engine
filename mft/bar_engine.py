"""1-minute bar backtest of the XGBoost direction model on NIFTY futures.

Rules (all configurable in ``configs/bar_backtest.yaml``):

* At each bar's close, when flat: ``P(UP) >= p_enter`` -> buy 1 lot,
  ``P(UP) <= 1 - p_enter`` -> sell 1 lot.
* The order fills at the **next bar's open** plus slippage, and pays Indian
  F&O charges (``IndianFuturesCostModel``).
* The position is closed exactly ``hold_bars`` bars later (at that bar's open).
* Risk: daily loss limit (net, marked to market every bar), a cap on trades
  per day, no new entries after ``last_entry``, flatten at ``flatten_at``, and
  never carry a position overnight.

Index candles stand in for futures prices (the Kaggle data has no futures
history); the futures basis is ignored.

Usage::

    python -m mft.bar_engine --config configs/bar_backtest.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .portfolio import IndianFuturesCostModel, Portfolio

SYMBOL = "NIFTY-FUT"
TRADING_DAYS = 252


@dataclass
class BarBacktestConfig:
    p_enter: float = 0.60
    hold_bars: int = 5
    daily_loss_limit: float = 5000.0
    max_trades_per_day: int = 20
    last_entry: str = "15:10"
    flatten_at: str = "15:20"


@dataclass
class BarBacktestResult:
    trades: pd.DataFrame          # one row per round trip
    equity: pd.Series             # net equity (Rs) at every bar close
    daily: pd.DataFrame           # per-session gross / costs / net
    realized_pnl: float           # Portfolio's own running total
    config: BarBacktestConfig = field(default_factory=BarBacktestConfig)


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def run_backtest(bars: pd.DataFrame, prob: pd.Series, cfg: BarBacktestConfig,
                 costs: IndianFuturesCostModel) -> BarBacktestResult:
    """Simulate the rules on regular 1-minute ``bars`` (``open``/``close``)
    with ``prob`` = model P(UP) known at each bar's close."""
    prob = prob.reindex(bars.index)
    idx = bars.index
    opens = bars["open"].to_numpy(float)
    closes = bars["close"].to_numpy(float)
    probs = prob.to_numpy(float)
    mins = (idx.hour * 60 + idx.minute).to_numpy()
    last_entry, flatten_at = _minutes(cfg.last_entry), _minutes(cfg.flatten_at)
    lot = costs.lot_size

    pf = Portfolio(lot_size=lot, cost_model=costs, max_position=1)
    equity = np.empty(len(idx))
    trades: list[dict] = []

    session = idx.normalize()
    bounds = np.flatnonzero(np.r_[True, session[1:] != session[:-1], True])

    for s, e in zip(bounds[:-1], bounds[1:]):
        start_equity = pf.realized_pnl
        entries, halted = 0, False
        pending = None        # ("enter", side, prob) or ("exit", reason)
        pos = None            # open trade being built

        def close(i: int, mark: float, reason: str) -> None:
            nonlocal pos
            fill = pf.fill(idx[i], SYMBOL, -pos["side"], mark, reason)
            pos.update(exit_time=idx[i], exit_mark=mark, exit_px=fill.price,
                       exit_charges=fill.cost, exit_reason=reason)
            trades.append(pos)
            pos = None

        for i in range(s, e):
            # 1. orders decided at the previous close fill at this open
            if pending is not None:
                if pending[0] == "enter":
                    _, side, p = pending
                    fill = pf.fill(idx[i], SYMBOL, side, opens[i], "entry")
                    entries += 1
                    pos = dict(entry_time=idx[i], side=side, prob=p, entry_mark=opens[i],
                               entry_px=fill.price, entry_charges=fill.cost,
                               exit_index=i + cfg.hold_bars)
                elif pos is not None:
                    close(i, opens[i], pending[1])
                pending = None
            if pos is not None and (i >= pos["exit_index"] or mins[i] >= flatten_at):
                close(i, opens[i], "hold" if i >= pos["exit_index"] else "flatten")

            # 2. mark to market at the close; enforce the daily loss limit
            mark = closes[i]
            equity[i] = pf.equity(lambda _sym: mark)
            if not halted and equity[i] - start_equity <= -cfg.daily_loss_limit:
                halted = True
                if pos is not None:
                    pending = ("exit", "loss_limit")

            # 3. new signal at this close (fills next bar, same session only)
            if (pos is None and pending is None and not halted
                    and entries < cfg.max_trades_per_day and mins[i] <= last_entry
                    and i < e - 1 and np.isfinite(probs[i])):
                if probs[i] >= cfg.p_enter:
                    pending = ("enter", 1, probs[i])
                elif probs[i] <= 1 - cfg.p_enter:
                    pending = ("enter", -1, probs[i])

        if pos is not None:  # session ended early (missing tail): exit at last close
            close(e - 1, closes[e - 1], "session_end")
            equity[e - 1] = pf.realized_pnl

    trades_df = _trade_frame(trades, lot)
    equity_s = pd.Series(equity, index=idx, name="equity")
    return BarBacktestResult(trades_df, equity_s, _daily(trades_df, equity_s),
                             pf.realized_pnl, cfg)


def _trade_frame(trades: list[dict], lot: float) -> pd.DataFrame:
    cols = ["entry_time", "exit_time", "side", "prob", "entry_mark", "exit_mark",
            "entry_px", "exit_px", "gross_pnl", "slippage", "charges", "net_pnl",
            "exit_reason", "bars_held"]
    if not trades:
        return pd.DataFrame(columns=cols)
    t = pd.DataFrame(trades)
    t["gross_pnl"] = (t["exit_mark"] - t["entry_mark"]) * t["side"] * lot
    t["slippage"] = ((t["entry_px"] - t["entry_mark"]).abs()
                     + (t["exit_px"] - t["exit_mark"]).abs()) * lot
    t["charges"] = t["entry_charges"] + t["exit_charges"]
    t["net_pnl"] = t["gross_pnl"] - t["slippage"] - t["charges"]
    t["bars_held"] = ((t["exit_time"] - t["entry_time"]).dt.total_seconds() // 60).astype(int)
    return t[cols]


def _daily(trades: pd.DataFrame, equity: pd.Series) -> pd.DataFrame:
    sessions = pd.DatetimeIndex(sorted(set(equity.index.normalize())))
    eod = equity.groupby(equity.index.normalize()).last().reindex(sessions)
    daily = pd.DataFrame(index=sessions)
    daily.index.name = "session"
    if len(trades):
        g = trades.groupby(trades["exit_time"].dt.normalize())
        daily = daily.join(g[["gross_pnl", "slippage", "charges", "net_pnl"]].sum())
        daily["trades"] = g.size()
    for c in ["gross_pnl", "slippage", "charges", "net_pnl", "trades"]:
        if c not in daily:
            daily[c] = 0.0
    daily = daily.fillna(0.0)
    daily["trades"] = daily["trades"].astype(int)
    daily["equity_change"] = eod.diff().fillna(eod.iloc[0] if len(eod) else 0.0)
    return daily


# ---------------------------------------------------------------------------
# Checks, metrics, tests
# ---------------------------------------------------------------------------
def reconcile(r: BarBacktestResult, tol: float = 1e-6) -> dict[str, bool]:
    """Independent consistency checks between the trade list, the Portfolio's
    accounting and the bar-by-bar equity curve."""
    t, cfg = r.trades, r.config
    last_entry_fill = _minutes(cfg.last_entry) + 1
    entry_mins = t["entry_time"].dt.hour * 60 + t["entry_time"].dt.minute if len(t) else pd.Series([])
    return {
        "trade_pnl_matches_portfolio": abs(t["net_pnl"].sum() - r.realized_pnl) < tol * max(1, len(t)),
        "flat_at_end": abs(r.equity.iloc[-1] - r.realized_pnl) < tol if len(r.equity) else True,
        "daily_equity_matches_trades": bool(np.allclose(r.daily["equity_change"], r.daily["net_pnl"], atol=1e-4)),
        "no_overnight_positions": bool((t["entry_time"].dt.normalize() == t["exit_time"].dt.normalize()).all()),
        "hold_never_exceeded": bool((t["bars_held"] <= cfg.hold_bars).all()),
        "trade_cap_respected": bool((r.daily["trades"] <= cfg.max_trades_per_day).all()),
        "no_late_entries": bool((entry_mins <= last_entry_fill).all()),
    }


def summarize(r: BarBacktestResult) -> dict:
    t, d = r.trades, r.daily
    net = d["net_pnl"]
    std = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    dd = r.equity - r.equity.cummax()
    n = len(t)
    return {
        "sessions": int(len(d)),
        "trades": int(n),
        "trades_per_day": n / len(d) if len(d) else 0.0,
        "gross_pnl": float(t["gross_pnl"].sum()) if n else 0.0,
        "slippage": float(t["slippage"].sum()) if n else 0.0,
        "charges": float(t["charges"].sum()) if n else 0.0,
        "net_pnl": float(t["net_pnl"].sum()) if n else 0.0,
        "avg_gross_per_trade": float(t["gross_pnl"].mean()) if n else 0.0,
        "avg_cost_per_trade": float((t["slippage"] + t["charges"]).mean()) if n else 0.0,
        "avg_net_per_trade": float(t["net_pnl"].mean()) if n else 0.0,
        "gross_hit_rate": float((t["gross_pnl"] > 0).mean()) if n else float("nan"),
        "win_rate": float((t["net_pnl"] > 0).mean()) if n else float("nan"),
        "sharpe": float(net.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0,
        "max_drawdown": float(dd.min()) if len(dd) else 0.0,
        "loss_limit_days": int(t["exit_reason"].eq("loss_limit").groupby(
            t["exit_time"].dt.normalize()).any().sum()) if n else 0,
    }


def pnl_tests(r: BarBacktestResult, n_boot: int = 1000, seed: int = 0) -> dict:
    """Step-5 tests on the backtest: is daily PnL above zero, before and after
    costs, and is the trade win rate above 50%?"""
    from . import stats as st

    d, t = r.daily, r.trades
    days = np.arange(len(d))
    sharpe = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(TRADING_DAYS) if x.std(ddof=1) > 0 else 0.0
    out = {
        "daily_net_mean_gt_0": st.mean_ttest(d["net_pnl"], "Daily net PnL > 0 (t-test)"),
        "daily_gross_mean_gt_0": st.mean_ttest(d["gross_pnl"], "Daily gross PnL > 0 (t-test)"),
    }
    if len(t):
        out["net_win_rate_gt_50"] = st.binomial_test(int((t["net_pnl"] > 0).sum()), len(t), 0.5,
                                                    "Net win rate > 50% (binomial)")
        out["gross_hit_rate_gt_50"] = st.binomial_test(int((t["gross_pnl"] > 0).sum()), len(t), 0.5,
                                                      "Gross hit rate > 50% (binomial)")
    cis = {
        "mean_daily_net": st.block_bootstrap_ci(np.mean, days, d["net_pnl"].to_numpy(),
                                                n_boot=n_boot, seed=seed),
        "mean_daily_gross": st.block_bootstrap_ci(np.mean, days, d["gross_pnl"].to_numpy(),
                                                  n_boot=n_boot, seed=seed),
        "sharpe_net": st.block_bootstrap_ci(sharpe, days, d["net_pnl"].to_numpy(),
                                            n_boot=n_boot, seed=seed),
    }
    return {"tests": out, "bootstrap_ci": cis}


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def predict_period(conf: dict) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Regular 1-minute bars and out-of-sample P(UP) for the configured period."""
    from .features import regularize_bars
    from .modeling import load_dataset, load_model

    model, meta = load_model(conf["model"])
    data = load_dataset(conf["data"], meta["horizon"], meta["theta"])
    start, end = (pd.Timestamp(x) for x in conf["period"])
    trained_to = pd.Timestamp(meta["trained_on"]["to"])
    if start <= trained_to:
        raise ValueError(f"period starts {start.date()} but the model was trained up to "
                         f"{trained_to.date()}; backtest only on unseen data")
    data = data[(data.index >= start) & (data.index < end + pd.Timedelta(days=1))]
    prob = pd.Series(model.predict_proba(data[meta["features"]])[:, 1], index=data.index)

    bars = pd.read_parquet(conf["data"])
    bars = bars[(bars.index >= start) & (bars.index < end + pd.Timedelta(days=1))]
    bars = regularize_bars(bars)
    if not bars.index.equals(data.index):
        raise ValueError("bars and features are not aligned")
    return bars, prob, meta


def _plots(r: BarBacktestResult, sweep: pd.DataFrame, fig_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = fig_dir / f"backtest_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)

    d = r.daily
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(d.index, d["gross_pnl"].cumsum(), lw=1.3, label="gross (before costs)")
    axes[0].plot(d.index, d["net_pnl"].cumsum(), lw=1.3, label="net (after costs)")
    axes[0].plot(d.index, -(d["slippage"] + d["charges"]).cumsum(), lw=1, ls="--",
                 color="grey", label="costs paid")
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set(title=f"Cumulative PnL, 1 lot, p_enter {r.config.p_enter:.2f}", ylabel="Rs")
    axes[0].legend(fontsize=8)
    eq = d["net_pnl"].cumsum()
    axes[1].fill_between(d.index, eq - eq.cummax(), 0, color="firebrick", alpha=0.4)
    axes[1].set(ylabel="net drawdown (Rs)")
    save(fig, "equity")

    fig, ax = plt.subplots(figsize=(6, 4))
    active = d[d["trades"] > 0]
    ax.hist(active["net_pnl"], bins=40, color="tab:blue", alpha=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(active["net_pnl"].mean(), color="firebrick", ls="--",
               label=f"mean {active['net_pnl'].mean():,.0f}")
    ax.set(title="Daily net PnL (days with trades)", xlabel="Rs", ylabel="days")
    ax.legend(fontsize=8)
    save(fig, "daily_pnl")

    t = r.trades
    fig, ax = plt.subplots(figsize=(6, 4))
    parts = {"gross edge": t["gross_pnl"].mean(), "slippage": -t["slippage"].mean(),
             "charges": -t["charges"].mean(), "net": t["net_pnl"].mean()}
    ax.bar(list(parts), list(parts.values()),
           color=["tab:green", "tab:orange", "tab:orange", "tab:red" if parts["net"] < 0 else "tab:green"])
    ax.axhline(0, color="black", lw=0.6)
    ax.set(title="Average per trade: where the money goes", ylabel="Rs per trade")
    save(fig, "per_trade")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(sweep))
    ax.bar(x - 0.2, sweep["gross_pnl"], 0.4, label="gross")
    ax.bar(x + 0.2, sweep["net_pnl"], 0.4, label="net")
    ax.set_xticks(x, [f"{p:.2f}\n({n} trades)" for p, n in zip(sweep["p_enter"], sweep["trades"])])
    ax.axhline(0, color="black", lw=0.6)
    ax.set(title="Total PnL by entry threshold", xlabel="p_enter", ylabel="Rs")
    ax.legend(fontsize=8)
    save(fig, "threshold_sweep")
    return paths


def main() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    ap = argparse.ArgumentParser(description="1-minute bar backtest of the XGBoost model.")
    ap.add_argument("--config", default="configs/bar_backtest.yaml")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    conf = load_config(args.config)
    bars, prob, meta = predict_period(conf)
    sig, risk = conf.get("signal", {}), conf.get("risk", {})
    p_enter = sig.get("p_enter") or meta["p_enter"]
    cfg = BarBacktestConfig(p_enter=float(p_enter), hold_bars=int(sig.get("hold_bars", meta["horizon"])),
                            **risk)
    costs = IndianFuturesCostModel(**conf.get("costs", {}))

    result = run_backtest(bars, prob, cfg, costs)
    checks = reconcile(result)
    if not all(checks.values()):
        raise AssertionError(f"reconciliation failed: {checks}")
    summary = summarize(result)
    tests = pnl_tests(result)

    sweep_rows = []
    for p in conf.get("sweep", []):
        rs = run_backtest(bars, prob, BarBacktestConfig(**{**asdict(cfg), "p_enter": p}), costs)
        s = summarize(rs)
        sweep_rows.append({"p_enter": p, **{k: s[k] for k in
                           ["trades", "gross_pnl", "net_pnl", "gross_hit_rate", "win_rate", "sharpe"]}})
    sweep = pd.DataFrame(sweep_rows)

    out_dir = Path(conf.get("output", "reports"))
    figs = _plots(result, sweep, out_dir / "figures")
    trades_path = out_dir / "backtest_trades.csv"
    result.trades.to_csv(trades_path, index=False)
    report = {
        "period": conf["period"], "model": conf["model"], "config": asdict(cfg),
        "costs": asdict(costs), "summary": summary, "reconciliation": checks,
        "tests": {k: asdict(v) for k, v in tests["tests"].items()},
        "bootstrap_ci": {k: dict(zip(["estimate", "low", "high"], v))
                         for k, v in tests["bootstrap_ci"].items()},
        "exit_reasons": result.trades["exit_reason"].value_counts().to_dict(),
        "sweep": sweep_rows,
    }
    report_path = out_dir / "backtest_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))

    ml = conf.get("mlflow", {})
    if ml.get("enabled", True) and not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(ml.get("uri", "sqlite:///mlflow.db"))
        mlflow.set_experiment(ml.get("experiment", "nifty-bar-backtest"))
        with mlflow.start_run(run_name=f"backtest-p{cfg.p_enter:.2f}"):
            mlflow.log_params({**asdict(cfg), **{f"cost_{k}": v for k, v in asdict(costs).items()},
                               "period": f"{conf['period'][0]}..{conf['period'][1]}"})
            mlflow.log_metrics({k: float(v) for k, v in summary.items() if np.isfinite(v)})
            mlflow.log_metrics({f"p_{k}": v.pvalue for k, v in tests["tests"].items()})
            for path in [*figs, report_path, trades_path]:
                mlflow.log_artifact(str(path))

    _print(summary, checks, tests, sweep, result, cfg)
    print(f"\nreport -> {report_path}; trades -> {trades_path}; figures -> {out_dir}/figures/backtest_*.png")


def _print(summary, checks, tests, sweep, result, cfg) -> None:
    print(f"=== Bar backtest, p_enter {cfg.p_enter:.2f}, hold {cfg.hold_bars} bars, 1 lot ===")
    for k, v in summary.items():
        print(f"{k:>22}: {v:,.2f}" if isinstance(v, float) else f"{k:>22}: {v}")
    print("exit reasons:", result.trades["exit_reason"].value_counts().to_dict())
    print("reconciliation:", "all passed" if all(checks.values()) else checks)
    print("\n=== Tests ===")
    for t in tests["tests"].values():
        print(f"- {t.name}: statistic {t.statistic:.4g}, p = {t.pvalue:.3g} -> {t.conclusion}")
    for k, (est, lo, hi) in tests["bootstrap_ci"].items():
        print(f"- {k}: {est:,.2f}  95% CI [{lo:,.2f}, {hi:,.2f}]")
    if len(sweep):
        print("\n=== Threshold sweep ===")
        print(sweep.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))


if __name__ == "__main__":
    main()
