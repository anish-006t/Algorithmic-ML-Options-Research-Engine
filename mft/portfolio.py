from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .core import Fill, Position


@dataclass
class CostModel:
    """Execution frictions. Defaults to frictionless since the brief is about
    measuring the strategy, not making it profitable. ``per_unit_slippage`` is
    added to the price on buys and subtracted on sells; ``fee_rate`` is charged
    on traded notional."""

    per_unit_slippage: float = 0.0
    fee_rate: float = 0.0

    def execution_price(self, mark: float, signed_qty: int) -> float:
        direction = 1 if signed_qty > 0 else -1
        return mark + direction * self.per_unit_slippage

    def fee(self, price: float, signed_qty: int) -> float:
        return self.fee_rate * abs(signed_qty) * price


class Portfolio:
    """Tracks signed positions, average cost, realized cash and unrealized
    mark-to-market. PnL is in index points per ``lot_size`` unit; set
    ``lot_size`` to the contract multiplier for a rupee view."""

    def __init__(self, lot_size: float = 1.0, cost_model: CostModel | None = None,
                 max_position: int = 1):
        self.lot_size = lot_size
        self.costs = cost_model or CostModel()
        self.max_position = max_position
        self.positions: dict[str, Position] = {}
        self.realized_pnl: float = 0.0
        self.total_fees: float = 0.0
        self.fills: list[Fill] = []

    def position(self, symbol: str) -> float:
        p = self.positions.get(symbol)
        return p.quantity if p else 0.0

    def fill(self, timestamp: datetime, symbol: str, signed_qty: int, mark: float,
             reason: str = "") -> Fill:
        price = self.costs.execution_price(mark, signed_qty)
        fee = self.costs.fee(price, signed_qty) * self.lot_size

        pos = self.positions.setdefault(symbol, Position(symbol))
        prev_qty, avg = pos.quantity, pos.avg_price
        new_qty = prev_qty + signed_qty

        opening_same_way = prev_qty == 0 or (prev_qty > 0) == (signed_qty > 0)
        if opening_same_way:
            pos.avg_price = (avg * prev_qty + price * signed_qty) / new_qty if new_qty else 0.0
        else:
            closed = min(abs(signed_qty), abs(prev_qty))
            direction = 1 if prev_qty > 0 else -1
            self.realized_pnl += (price - avg) * closed * direction * self.lot_size
            if abs(signed_qty) > abs(prev_qty):  # flipped through zero
                pos.avg_price = price

        pos.quantity = new_qty
        if new_qty == 0:
            pos.avg_price = 0.0

        self.realized_pnl -= fee
        self.total_fees += fee
        f = Fill(timestamp, symbol, signed_qty, price, fee, reason)
        self.fills.append(f)
        return f

    def unrealized_pnl(self, mark_fn) -> float:
        total = 0.0
        for sym, pos in self.positions.items():
            if pos.quantity:
                total += (mark_fn(sym) - pos.avg_price) * pos.quantity * self.lot_size
        return total

    def equity(self, mark_fn) -> float:
        return self.realized_pnl + self.unrealized_pnl(mark_fn)

    def open_symbols(self) -> list[str]:
        return [s for s, p in self.positions.items() if p.quantity]


class VolatilityScaledCostModel(CostModel):
    """Dynamic slippage that scales with recent futures volatility.

    In reality, bid-ask spreads widen during high-volatility regimes. This
    model captures that effect: slippage = ``base_slippage`` + ``vol_multiplier``
    × recent_std(futures returns). The lookback window for the standard deviation
    is configurable.

    This plugs directly into ``Portfolio`` via the ``CostModel`` interface.

    Parameters
    ----------
    base_slippage : float
        Minimum half-spread in index points (applied always).
    vol_lookback : int
        Number of 1-second bars used to estimate recent volatility.
    vol_multiplier : float
        Scaling factor from realized vol to additional slippage.
    fee_rate : float
        Proportional fee on traded notional (same as base CostModel).
    """

    def __init__(self, base_slippage: float = 0.5, vol_lookback: int = 60,
                 vol_multiplier: float = 0.1, fee_rate: float = 0.0):
        super().__init__(per_unit_slippage=base_slippage, fee_rate=fee_rate)
        self.base_slippage = base_slippage
        self.vol_lookback = vol_lookback
        self.vol_multiplier = vol_multiplier
        self._recent_futures: list[float] = []

    def update_futures(self, price: float) -> None:
        """Call once per second with the current futures price to update the
        rolling volatility estimate."""
        self._recent_futures.append(price)
        if len(self._recent_futures) > self.vol_lookback + 1:
            self._recent_futures.pop(0)

    def _current_vol(self) -> float:
        import numpy as np
        if len(self._recent_futures) < 2:
            return 0.0
        arr = np.array(self._recent_futures)
        returns = np.diff(arr) / arr[:-1]
        return float(np.std(returns))

    def execution_price(self, mark: float, signed_qty: int) -> float:
        vol = self._current_vol()
        dynamic_slippage = self.base_slippage + self.vol_multiplier * vol * mark
        direction = 1 if signed_qty > 0 else -1
        return mark + direction * dynamic_slippage

    def reset_day(self) -> None:
        """Reset the rolling window at the start of each trading day."""
        self._recent_futures.clear()



@dataclass
class IndianFuturesCostModel(CostModel):
    """NSE index-futures charges for one order, plus fixed slippage.

    Rates are configurable; defaults follow a typical discount broker in
    2025 (check current rates before relying on them):

    * brokerage: ``min(brokerage_cap, brokerage_rate * turnover)`` per order
    * STT: ``stt_sell_rate`` on the sell side only
    * exchange transaction charge: ``exchange_rate`` on turnover
    * SEBI turnover fee: ``sebi_rate`` on turnover
    * stamp duty: ``stamp_buy_rate`` on the buy side only
    * GST: ``gst_rate`` on brokerage + exchange + SEBI charges

    ``per_unit_slippage`` (index points) worsens every fill. ``fee`` returns
    charges per contract unit because ``Portfolio`` multiplies by its
    ``lot_size``; ``charges`` gives the rupee breakdown for one order.
    """

    per_unit_slippage: float = 0.5
    lot_size: float = 75
    brokerage_cap: float = 20.0
    brokerage_rate: float = 0.0003
    stt_sell_rate: float = 0.0002
    exchange_rate: float = 0.0000173
    sebi_rate: float = 0.000001
    stamp_buy_rate: float = 0.00002
    gst_rate: float = 0.18

    def charges(self, price: float, signed_qty: int) -> dict[str, float]:
        turnover = abs(signed_qty) * price * self.lot_size
        buy = signed_qty > 0
        brokerage = min(self.brokerage_cap, self.brokerage_rate * turnover)
        exchange = self.exchange_rate * turnover
        sebi = self.sebi_rate * turnover
        out = {
            "brokerage": brokerage,
            "stt": 0.0 if buy else self.stt_sell_rate * turnover,
            "exchange": exchange,
            "sebi": sebi,
            "stamp": self.stamp_buy_rate * turnover if buy else 0.0,
            "gst": self.gst_rate * (brokerage + exchange + sebi),
        }
        out["total"] = sum(out.values())
        return out

    def fee(self, price: float, signed_qty: int) -> float:
        return self.charges(price, signed_qty)["total"] / self.lot_size
