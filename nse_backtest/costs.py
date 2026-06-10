"""
Indian equity intraday cost model (NSE, discount-broker style).

Rates as of 2024 (Zerodha / flat-fee brokers):

  Component          Side      Rate
  -----------------  --------  ---------------------------
  Brokerage          both      min(₹20, 0.03% of turnover)
  STT                sell      0.025% of turnover
  NSE exchange txn   both      0.00345% of turnover
  SEBI charges       both      ₹10 / crore  (0.000001)
  Stamp duty         buy       0.003% of turnover
  GST                both      18% on (brokerage + exchange + SEBI)
  Slippage           both      configurable (default 0.05%)

All values in Indian Rupees (₹).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class IndianCostModel:
    """
    Full NSE intraday cost model for a discount broker (₹20/order flat).

    Parameters
    ----------
    slippage : float
        One-way slippage as a fraction of price (default 0.05% = 0.0005).
        Applied on both entry and exit.
    brokerage_flat : float
        Flat brokerage per order in ₹ (default ₹20).
    """

    slippage: float = 0.0005
    brokerage_flat: float = 20.0

    # Statutory rates (class-level constants via field defaults)
    _STT_SELL: float = field(default=0.00025, init=False, repr=False)
    _EXCHANGE_RATE: float = field(default=0.0000345, init=False, repr=False)
    _SEBI_RATE: float = field(default=0.000001, init=False, repr=False)
    _STAMP_BUY: float = field(default=0.00003, init=False, repr=False)
    _GST_RATE: float = field(default=0.18, init=False, repr=False)
    _BROKERAGE_PCT_CAP: float = field(default=0.0003, init=False, repr=False)

    def compute(self, price: float, qty: int, side: str) -> dict[str, float]:
        """
        Return itemised cost dict for a single order.

        Parameters
        ----------
        price : float  Execution price per share.
        qty   : int    Number of shares.
        side  : str    "buy" or "sell".

        Returns
        -------
        dict with keys: brokerage, stt, exchange, sebi, stamp, gst,
                        slippage, total, total_pct (fraction of turnover).
        """
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")

        turnover = price * qty

        brokerage = min(self.brokerage_flat, self._BROKERAGE_PCT_CAP * turnover)
        stt = self._STT_SELL * turnover if side == "sell" else 0.0
        exchange = self._EXCHANGE_RATE * turnover
        sebi = self._SEBI_RATE * turnover
        stamp = self._STAMP_BUY * turnover if side == "buy" else 0.0
        gst = self._GST_RATE * (brokerage + exchange + sebi)
        slippage = self.slippage * turnover

        total = brokerage + stt + exchange + sebi + stamp + gst + slippage

        return {
            "brokerage": round(brokerage, 4),
            "stt": round(stt, 4),
            "exchange": round(exchange, 4),
            "sebi": round(sebi, 4),
            "stamp": round(stamp, 4),
            "gst": round(gst, 4),
            "slippage": round(slippage, 4),
            "total": round(total, 4),
            "total_pct": round(total / turnover, 6) if turnover else 0.0,
        }

    def roundtrip_cost_pct(self, price: float, qty: int) -> float:
        """
        Total round-trip cost as a fraction of *one-way* turnover.
        Used as the vectorbt ``fees`` parameter.
        """
        buy_costs = self.compute(price, qty, "buy")
        sell_costs = self.compute(price, qty, "sell")
        # Express as fraction of turnover so vectorbt can scale by order value
        return (buy_costs["total"] + sell_costs["total"]) / (2 * price * qty)

    def effective_fee_pct(self, price: float, qty: int) -> float:
        """
        Per-side effective fee fraction (half the round-trip cost).
        Pass this as ``fees`` in vectorbt; pass ``brokerage_flat`` as ``fixed_fees``.
        """
        buy = self.compute(price, qty, "buy")
        sell = self.compute(price, qty, "sell")
        # Exclude brokerage (handled separately as fixed_fees)
        variable_buy = buy["total"] - buy["brokerage"]
        variable_sell = sell["total"] - sell["brokerage"]
        avg_variable = (variable_buy + variable_sell) / 2
        return avg_variable / (price * qty)

    def cost_summary(self, price: float, qty: int) -> str:
        """Human-readable round-trip cost breakdown."""
        buy = self.compute(price, qty, "buy")
        sell = self.compute(price, qty, "sell")
        lines = [
            f"Round-trip cost for {qty} shares @ ₹{price:.2f} (turnover ₹{price*qty:,.0f})",
            f"{'Component':<20} {'Buy (₹)':>12} {'Sell (₹)':>12}",
            "-" * 46,
        ]
        for k in ("brokerage", "stt", "exchange", "sebi", "stamp", "gst", "slippage"):
            lines.append(f"{k:<20} {buy[k]:>12.2f} {sell[k]:>12.2f}")
        lines.append("-" * 46)
        total_rt = buy["total"] + sell["total"]
        lines.append(f"{'TOTAL':<20} {buy['total']:>12.2f} {sell['total']:>12.2f}")
        lines.append(f"\nRound-trip total: ₹{total_rt:.2f}  ({total_rt/(price*qty)*100:.4f}% of turnover)")
        return "\n".join(lines)
