"""Shared entry/exit TIMING decisions — IDENTICAL formulas to the causal backtest
(programs/timing_bt.py `lifecycle`). The live engine calls these so live == backtest.

Inputs are CLOSED 15m bars only (Bybit, the same source the backtest used) -> no
look-ahead. Pure functions; the engine adds sizing/orders/persistence around them.

Causal convention: an hourly signal on bar t is known only at its CLOSE (t+1h).
fire_ts := that close. Entry reference p0 := hourly close. Breakout window opens
AFTER fire_ts. Deadline := fire_ts + horizon. (This is why timing_bt uses
t_close=t+1h; the live engine sets fire_ts = as_of + 1h.)
"""
from __future__ import annotations
import pandas as pd


def entry_decision(fwd15, fire_ts, ref_price, confirm, window_h, now):
    """Mirror of timing_bt lifecycle ENTRY (breakout): window (fire_ts, fire_ts+W],
    breakout level = ref*(1+confirm); fallback = market at window end.

    fwd15: closed 15m bars (cols high/open) at/after fire_ts, or None.
    Returns (action, entry_ts, entry_px) with action in {'enter','market','wait'}.
    """
    win_end = fire_ts + pd.Timedelta(hours=window_h)
    lvl = ref_price * (1 + confirm)
    if fwd15 is not None and len(fwd15):
        win = fwd15[(fwd15.index > fire_ts) & (fwd15.index <= win_end)]
        if len(win):
            hit = win[win["high"] >= lvl]
            if len(hit):
                return ("enter", hit.index[0], lvl)
            if now >= win_end:
                return ("enter", win.index[-1], float(win["open"].iloc[-1]))  # fallback
    if now >= win_end:
        return ("market", now, ref_price)     # window over, no/insufficient bars
    return ("wait", None, None)


def exit_decision(seg15, entry_px, exit_mode, deadline, now, *,
                  tp_g=0.20, arm=0.20, gap=0.05):
    """Mirror of timing_bt lifecycle EXIT. seg15: closed 15m bars at/after entry.
    Returns (action, exit_ts, exit_px) with action in {'exit','hold'}.
    exit_mode: 'tp' | 'trail' | 'timestop'."""
    if seg15 is not None and len(seg15):
        if exit_mode == "tp":
            hit = seg15[seg15["high"] >= entry_px * (1 + tp_g)]
            if len(hit):
                return ("exit", hit.index[0], entry_px * (1 + tp_g))
        elif exit_mode == "trail":
            peak = entry_px; armed = False
            for ts, row in seg15.iterrows():
                hi, lo = float(row["high"]), float(row["low"])
                if armed and lo <= peak * (1 - gap):
                    return ("exit", ts, peak * (1 - gap))
                peak = max(peak, hi)
                if not armed and peak >= entry_px * (1 + arm):
                    armed = True
    if now >= deadline:                       # time-stop
        last = float(seg15["close"].iloc[-1]) if (seg15 is not None and len(seg15)) else entry_px
        return ("exit", now, last)
    return ("hold", None, None)
