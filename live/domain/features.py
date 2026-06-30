"""Self-contained causal feature builder for the parsimonious model.

Computes the 21 features (H2 vol-compression + H8 momentum + H3 volume) from an
OHLCV DataFrame (ts-indexed). Identical formulas to programs/features.build_symbol
(the verified research), but with NO pair_trades dependency. Returns the latest
row as a dict (for live scoring) or the full frame.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = [
    "rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
    "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
    "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
    "mom_accel", "donch_pos", "dist_hi168", "near_breakout",
]


def _roll_pctl(s, win):
    return s.rolling(win, min_periods=win // 2).apply(
        lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df: ts-indexed with open,high,low,close,volume,turnover. Returns features frame."""
    c, h, l, v, to = df["close"], df["high"], df["low"], df["volume"], df["turnover"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    # H8 momentum / breakout
    for w in (3, 6, 12, 24, 72, 168):
        f[f"mom_{w}"] = c.pct_change(w)
    f["mom_accel"] = f["mom_6"] - f["mom_24"]
    hi_n = h.rolling(168, min_periods=48).max()
    lo_n = l.rolling(168, min_periods=48).min()
    f["donch_pos"] = (c - lo_n) / (hi_n - lo_n + 1e-12)
    f["dist_hi168"] = c / hi_n - 1.0
    f["near_breakout"] = (f["dist_hi168"] > -0.03).astype(float)
    # H2 volatility regime / compression
    rv_s = lr.rolling(12, min_periods=6).std()
    rv_l = lr.rolling(168, min_periods=48).std()
    f["rv_s"] = rv_s
    f["rv_ratio"] = rv_s / (rv_l + 1e-12)
    f["rv_pctl"] = _roll_pctl(rv_s, 336)
    rng = (h - l) / c
    f["range_pctl"] = _roll_pctl(rng.rolling(12).mean(), 336)
    f["bbw"] = (c.rolling(48).std() * 2) / (c.rolling(48).mean() + 1e-12)
    f["bbw_pctl"] = _roll_pctl(f["bbw"].ffill(), 336)
    # H3 volume / turnover
    f["vlm_z"] = (v - v.rolling(168, min_periods=48).mean()) / (v.rolling(168, min_periods=48).std() + 1e-12)
    f["vlm_ratio"] = v.rolling(12).mean() / (v.rolling(168, min_periods=48).mean() + 1e-12)
    f["vlm_pctl"] = _roll_pctl(v, 336)
    f["to_pctl"] = _roll_pctl(to, 336)
    f["to_trend"] = to.rolling(12).mean() / (to.rolling(72).mean() + 1e-12)
    return f


def latest_row(df: pd.DataFrame, as_of: pd.Timestamp = None) -> dict | None:
    """Feature dict for the last CLOSED bar <= as_of (causal). Adds 'close'."""
    if as_of is not None:
        df = df[df.index <= as_of]
    if len(df) < 200:
        return None
    f = compute(df)
    row = f.iloc[-1]
    if not np.isfinite(row[FEATURES].values.astype(float)).all():
        return None
    out = {k: float(row[k]) for k in FEATURES}
    out["close"] = float(df["close"].iloc[-1])
    out["ts"] = df.index[-1]
    return out
