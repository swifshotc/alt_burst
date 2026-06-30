"""Comprehensive leak-free feature builder for >=20% burst prediction.

Builds a long panel (sym, ts) of features known AS OF bar t, plus the target
y = (forward max high over (t, t+H] / close[t] - 1 >= THR).

Hypotheses covered by feature groups:
  mom_*   H8  momentum / breakout / relative strength
  vol_*   H2  volatility regime & compression ("calm before storm")
  vlm_*   H3  volume / turnover acceleration
  oi_*    H4  open-interest buildup & price divergence
  fr_*    H5  funding rate level / extreme / flip
  flw_*   H6  trade-flow: OFI, CVD, big-trade share
  dd_*    H10 drawdown / oversold reversal
  btc_*   H9  market regime (BTC) ; xs_* cross-sectional rank
"""
import numpy as np
import pandas as pd
import dutil

THR = 0.20


def _roll_pctl(s, win):
    """percentile rank of the last value within trailing window (leak-free)."""
    return s.rolling(win, min_periods=win // 2).apply(
        lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)


def fwd_max_ret(df, H):
    """max(high[t+1..t+H]) / close[t] - 1, vectorized (reverse rolling max)."""
    hi = df["high"].shift(-1)               # align so window starts at t+1
    fmax = hi[::-1].rolling(H, min_periods=1).max()[::-1]
    out = (fmax / df["close"] - 1.0).values.copy()
    out[-1] = np.nan
    return out


def build_symbol(sym, tf="1h", H=48):
    df = dutil.klines(sym, tf)
    if len(df) < 400:
        return None
    c, h, l, v, to = df["close"], df["high"], df["low"], df["volume"], df["turnover"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)

    # --- H8 momentum / breakout ---
    for w in (3, 6, 12, 24, 72, 168):
        f[f"mom_{w}"] = c.pct_change(w)
    f["mom_accel"] = f["mom_6"] - f["mom_24"]
    hi_n = h.rolling(168, min_periods=48).max()
    lo_n = l.rolling(168, min_periods=48).min()
    f["donch_pos"] = (c - lo_n) / (hi_n - lo_n + 1e-12)        # 0..1 position in 168-range
    f["dist_hi168"] = c / hi_n - 1.0                            # <=0, near-high breakout
    f["near_breakout"] = (f["dist_hi168"] > -0.03).astype(float)

    # --- H2 volatility regime / compression ---
    rv_s = lr.rolling(12, min_periods=6).std()
    rv_l = lr.rolling(168, min_periods=48).std()
    f["rv_s"] = rv_s
    f["rv_ratio"] = rv_s / (rv_l + 1e-12)                       # <1 = compressed
    f["rv_pctl"] = _roll_pctl(rv_s, 336)                        # low pctl = calm
    rng = (h - l) / c
    f["range_pctl"] = _roll_pctl(rng.rolling(12).mean(), 336)
    atr = (h - l).rolling(24, min_periods=12).mean()
    f["bbw"] = (c.rolling(48).std() * 2) / (c.rolling(48).mean() + 1e-12)
    f["bbw_pctl"] = _roll_pctl(f["bbw"].ffill(), 336)

    # --- H3 volume / turnover ---
    f["vlm_z"] = (v - v.rolling(168, min_periods=48).mean()) / (v.rolling(168, min_periods=48).std() + 1e-12)
    f["vlm_ratio"] = v.rolling(12).mean() / (v.rolling(168, min_periods=48).mean() + 1e-12)
    f["vlm_pctl"] = _roll_pctl(v, 336)
    f["to_pctl"] = _roll_pctl(to, 336)
    f["to_trend"] = to.rolling(12).mean() / (to.rolling(72).mean() + 1e-12)

    # --- H4 open interest ---
    o = dutil.oi(sym)
    if o is not None:
        o = o.reindex(df.index, method="ffill")
        f["oi_roc_24"] = o.pct_change(24)
        f["oi_roc_72"] = o.pct_change(72)
        f["oi_z"] = (o - o.rolling(168, min_periods=48).mean()) / (o.rolling(168, min_periods=48).std() + 1e-12)
        f["oi_pctl"] = _roll_pctl(o, 336)
        # divergence: OI rising while price flat/down -> coiled spring
        f["oi_price_div"] = f["oi_roc_24"] - f["mom_24"]

    # --- H5 funding ---
    fr = dutil.funding(sym)
    if fr is not None:
        fr = fr.reindex(df.index, method="ffill")
        f["fr"] = fr
        f["fr_z"] = (fr - fr.rolling(168, min_periods=48).mean()) / (fr.rolling(168, min_periods=48).std() + 1e-12)
        f["fr_cum24"] = fr.rolling(24).sum()
        f["fr_neg"] = (fr < 0).astype(float)                   # shorts pay -> squeeze fuel

    # --- H6 trade flow ---
    fl = dutil.flow(sym)
    if fl is not None:
        fl = fl.reindex(df.index, method="ffill")
        if "ofi" in fl:
            f["flw_ofi24"] = fl["ofi"].rolling(24).sum()
            f["flw_ofi_z"] = (fl["ofi"] - fl["ofi"].rolling(168).mean()) / (fl["ofi"].rolling(168).std() + 1e-12)
        if "big_share" in fl:
            f["flw_big"] = fl["big_share"].rolling(12).mean()
        if "buy_quote" in fl and "sell_quote" in fl:
            imb = (fl["buy_quote"] - fl["sell_quote"]) / (fl["buy_quote"] + fl["sell_quote"] + 1e-12)
            f["flw_imb24"] = imb.rolling(24).mean()

    # --- H10 drawdown / oversold ---
    f["dd_from_hi168"] = c / c.rolling(168, min_periods=48).max() - 1.0
    f["ret_72_neg"] = (-f["mom_72"]).clip(lower=0)              # magnitude of recent crash

    # --- H9 BTC regime ---
    btc = dutil.klines("BTC", tf)["close"].reindex(df.index, method="ffill")
    blr = np.log(btc).diff()
    f["btc_rv"] = blr.rolling(24).std()
    f["btc_mom24"] = btc.pct_change(24)
    f["rel_str24"] = f["mom_24"] - f["btc_mom24"]              # relative strength vs BTC

    # --- target ---
    f["y"] = (fwd_max_ret(df, H) >= THR).astype(float)
    f["fwd_max"] = fwd_max_ret(df, H)
    f["sym"] = sym
    f["close"] = c.values
    return f


def build_panel(tf="1h", H=48, syms=None, min_hist=400):
    syms = syms or dutil.symbols(tf)
    parts = []
    for s in syms:
        try:
            fs = build_symbol(s, tf, H)
        except Exception as e:
            continue
        if fs is not None:
            parts.append(fs.reset_index().rename(columns={"index": "ts"}))
    panel = pd.concat(parts, ignore_index=True)
    return panel


FEATURE_COLS = None  # set by caller after dropping meta


if __name__ == "__main__":
    import sys, os
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    p = build_panel(tf, H)
    OUT = os.path.join(os.path.dirname(__file__), "..", "data")
    p.to_pickle(os.path.join(OUT, f"panel_{tf}_H{H}.pkl.gz"))
    print(f"panel {tf} H={H}: rows={len(p)} cols={p.shape[1]} "
          f"base_rate={p['y'].mean():.4f} syms={p['sym'].nunique()}")
    print("feature cols:", [c for c in p.columns if c not in ('ts','sym','y','fwd_max','close')])
