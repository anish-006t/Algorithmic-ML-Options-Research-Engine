"""Bar backtest: hand-checked costs, fill timing, hold length and risk rules."""
import numpy as np
import pandas as pd
import pytest

from mft.bar_engine import BarBacktestConfig, reconcile, run_backtest, summarize
from mft.portfolio import IndianFuturesCostModel


def make_day(date="2025-01-02", opens=None, n=375):
    idx = pd.date_range(f"{date} 09:15", periods=n, freq="1min")
    opens = np.full(n, 100.0) if opens is None else np.asarray(opens, float)
    return pd.DataFrame({"open": opens, "close": opens}, index=idx)


def no_cost(lot=1):
    return IndianFuturesCostModel(lot_size=lot, per_unit_slippage=0, brokerage_cap=0,
                                  brokerage_rate=0, stt_sell_rate=0, exchange_rate=0,
                                  sebi_rate=0, stamp_buy_rate=0, gst_rate=0)


def signal_at(bars, positions, p=0.9):
    prob = pd.Series(0.5, index=bars.index)
    prob.iloc[list(positions)] = p
    return prob


def test_indian_charges_hand_computed():
    c = IndianFuturesCostModel(lot_size=75)
    price = 24000.0
    turnover = 75 * price                          # 18,00,000
    buy, sell = c.charges(price, +1), c.charges(price, -1)
    assert buy["brokerage"] == 20.0                # min(20, 0.03% * 18L = 540)
    assert buy["stt"] == 0 and sell["stt"] == pytest.approx(0.0002 * turnover)       # 360
    assert buy["stamp"] == pytest.approx(0.00002 * turnover) and sell["stamp"] == 0  # 36
    assert buy["exchange"] == pytest.approx(31.14)
    assert buy["gst"] == pytest.approx(0.18 * (20 + 31.14 + 1.8))
    assert buy["total"] == pytest.approx(20 + 31.14 + 1.8 + 36 + 0.18 * 52.94)
    # Portfolio multiplies fee by lot_size, so fee() is per contract unit
    assert c.fee(price, 1) * 75 == pytest.approx(buy["total"])


def test_fills_next_open_and_holds_exactly_n_bars():
    opens = 100 + np.arange(375, dtype=float)       # rises 1 point per bar
    bars = make_day(opens=opens)
    r = run_backtest(bars, signal_at(bars, [10]), BarBacktestConfig(p_enter=0.6), no_cost())
    t = r.trades.iloc[0]
    assert len(r.trades) == 1
    assert t["entry_time"] == bars.index[11]          # next bar's open, not the signal bar
    assert t["exit_time"] == bars.index[16]           # 5 bars later
    assert t["entry_mark"] == opens[11] and t["exit_mark"] == opens[16]
    assert t["gross_pnl"] == pytest.approx(5.0) and t["net_pnl"] == pytest.approx(5.0)
    assert all(reconcile(r).values())


def test_short_signal_and_costs_reduce_net():
    opens = 100 - np.arange(375, dtype=float)
    bars = make_day(opens=opens)
    costs = IndianFuturesCostModel(lot_size=1, per_unit_slippage=0.5)
    r = run_backtest(bars, signal_at(bars, [20], p=0.1), BarBacktestConfig(p_enter=0.6), costs)
    t = r.trades.iloc[0]
    assert t["side"] == -1 and t["gross_pnl"] == pytest.approx(5.0)
    assert t["slippage"] == pytest.approx(1.0)        # 0.5 per side
    assert t["net_pnl"] == pytest.approx(5.0 - 1.0 - t["charges"])
    assert r.realized_pnl == pytest.approx(t["net_pnl"])
    assert all(reconcile(r).values())


def test_no_entry_after_cutoff_and_trade_cap():
    bars = make_day()
    late = bars.index.get_loc(pd.Timestamp("2025-01-02 15:11"))
    r = run_backtest(bars, signal_at(bars, [late]), BarBacktestConfig(), no_cost())
    assert r.trades.empty

    every_bar = pd.Series(0.9, index=bars.index)
    r = run_backtest(bars, every_bar, BarBacktestConfig(max_trades_per_day=3), no_cost())
    assert len(r.trades) == 3
    assert all(reconcile(r).values())


def test_daily_loss_limit_stops_trading():
    opens = 1000 - 10 * np.arange(375, dtype=float)   # falls 10 points per bar
    bars = make_day(opens=opens)
    every_bar = pd.Series(0.9, index=bars.index)       # keeps buying into the fall
    cfg = BarBacktestConfig(daily_loss_limit=80)
    r = run_backtest(bars, every_bar, cfg, no_cost(lot=1))
    assert r.trades["exit_reason"].iloc[-1] == "loss_limit"
    # loss is capped near the limit: one bar of slippage past it at most
    assert r.realized_pnl >= -80 - 2 * 10
    assert len(r.trades) < 20
    assert all(reconcile(r).values())


def test_session_end_closes_position_and_resets_next_day():
    day1 = make_day("2025-01-02", n=20)                 # short session (missing tail)
    day2 = make_day("2025-01-03")
    bars = pd.concat([day1, day2])
    prob = signal_at(bars, [17])
    r = run_backtest(bars, prob, BarBacktestConfig(), no_cost())
    assert r.trades["exit_reason"].tolist() == ["session_end"]
    assert len(r.daily) == 2
    assert all(reconcile(r).values())


def test_summary_counts():
    bars = make_day(opens=100 + np.arange(375, dtype=float))
    r = run_backtest(bars, signal_at(bars, [10, 40]), BarBacktestConfig(), no_cost())
    s = summarize(r)
    assert s["trades"] == 2 and s["win_rate"] == 1.0 and s["net_pnl"] == pytest.approx(10.0)
