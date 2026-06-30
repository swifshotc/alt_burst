"""Entry/exit timing policy — pure functions.

Research (docs/timing_findings.md, programs/timing_bt.py): the price-only champion
is BREAKOUT-confirm entry (enter once price >= ref*(1+confirm) within a short
window, else market fallback) + a LET-WINNERS-RUN exit (trail: arm at +arm, then
exit when price falls `gap` below the since-entry peak). This beat market@close +
hard TP+20% by ~3x CAGR with lower drawdown. No stop-loss (SL chops noisy pumps).
"""
from __future__ import annotations
import pandas as pd


# ---- exit: hard take-profit ----
def tp_price(entry_price: float, tp: float) -> float:
    return entry_price * (1 + tp)


def tp_filled(high_since_entry: float, entry_price: float, tp: float) -> bool:
    return high_since_entry >= tp_price(entry_price, tp)


def should_time_stop(entry_ts: pd.Timestamp, now: pd.Timestamp, horizon_bars: int,
                     tf_hours: int = 1) -> bool:
    return now >= entry_ts + pd.Timedelta(hours=horizon_bars * tf_hours)


# ---- entry: breakout confirmation ----
def breakout_trigger(ref_price: float, confirm: float) -> float:
    return ref_price * (1 + confirm)


def breakout_hit(high_since_fire: float, ref_price: float, confirm: float) -> bool:
    return high_since_fire >= breakout_trigger(ref_price, confirm)


def breakout_window_expired(fire_ts: pd.Timestamp, now: pd.Timestamp,
                            window_h: int) -> bool:
    return now >= fire_ts + pd.Timedelta(hours=window_h)


# ---- exit: trailing stop (let winners run past +20%) ----
def trail_armed(peak_price: float, entry_price: float, arm: float) -> bool:
    return peak_price >= entry_price * (1 + arm)


def trail_stop_price(peak_price: float, gap: float) -> float:
    return peak_price * (1 - gap)


def trail_should_exit(entry_price: float, peak_price: float, last_price: float,
                      arm: float, gap: float) -> bool:
    return trail_armed(peak_price, entry_price, arm) and \
        last_price <= trail_stop_price(peak_price, gap)
