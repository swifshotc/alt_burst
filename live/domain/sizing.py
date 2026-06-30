"""Position sizing — pure functions matching the verified research.

Encodes the three risk levers that worked (see docs/findings.md):
  - graduated drawdown throttle  (backtest_v2.py / bar_mtm.py)
  - liquidity / capacity gate     (capacity.py, sqrt-impact)
  - per-position & gross exposure caps
"""
from __future__ import annotations
import math


def dd_throttle_mult(equity: float, peak_equity: float, cap: float) -> float:
    """Graduated throttle: full size at the high-water mark, linearly to 0 at
    drawdown == cap. Reactive on realized equity (leak-free, robust)."""
    if cap <= 0 or peak_equity <= 0:
        return 1.0
    dd = 1.0 - equity / peak_equity
    return max(0.0, min(1.0, 1.0 - dd / cap))


def slippage_oneside(notional: float, adv_hourly: float, impact: float = 0.10) -> float:
    """Sqrt-impact cost model (one side), fraction of price.
    half_spread widens for illiquid names; impact ~ sqrt(participation)."""
    adv = max(adv_hourly, 1.0)
    half_spread = min(max(0.0005 * math.sqrt(1e6 / adv), 0.0005), 0.02)
    participation = notional / adv
    return half_spread + impact * math.sqrt(participation)


def participation(notional: float, adv_hourly: float) -> float:
    return notional / max(adv_hourly, 1.0)


def position_notional(equity: float, peak_equity: float, open_gross_usd: float,
                      adv_hourly: float, *, w_max: float, max_gross: float,
                      dd_cap: float, max_participation: float,
                      min_notional: float = 0.0, min_lot_mode: bool = False) -> float:
    """Target USD notional for a new entry, after throttle + caps + liquidity gate.
    Returns 0.0 if the trade should be skipped (incl. below exchange min_notional).

    min_lot_mode: size each position at the exchange minimum (diversify a small,
    leveraged balance across many names). The drawdown throttle then reduces the
    NUMBER of concurrent positions (via the gross cap) rather than the lot size.
    max_gross is a multiple of equity (>1 implies leverage)."""
    throttle = dd_throttle_mult(equity, peak_equity, dd_cap)
    if min_lot_mode:
        gross_cap = max_gross * equity * throttle      # throttle shrinks the count
        desired = max(min_notional, 0.0)
    else:
        gross_cap = max_gross * equity
        desired = w_max * equity * throttle
    free_gross = max(0.0, gross_cap - open_gross_usd)
    notional = min(desired, free_gross)
    if notional <= 1e-6:
        return 0.0
    # liquidity gate: do not exceed max_participation of hourly turnover
    if participation(notional, adv_hourly) > max_participation:
        capped = max_participation * adv_hourly
        notional = min(notional, capped)
        if notional < 0.2 * desired:          # too thin to bother
            return 0.0
    # exchange minimum order size (e.g. Lighter min_quote $10)
    if min_notional > 0 and notional < min_notional:
        return 0.0
    return notional
