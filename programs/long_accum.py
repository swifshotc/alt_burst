"""H-B: LONG-WINDOW (2-8 week) accumulation/compression features, incremental
over the parsimonious champion. Existing features max lookback = 168h (7d);
Wyckoff-style multi-week base-building is untested. Same OOF protocol as
xs_signal.py; judged on top-1% precision + within-symbol AUC.
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]


def rpct(s, win):
    return s.rolling(win, min_periods=win // 2).rank(pct=True)


def half_slope(s, win):
    """(mean of recent half - mean of older half) / abs-scale — fast slope proxy."""
    h = win // 2
    recent = s.rolling(h, min_periods=h // 2).mean()
    older = recent.shift(h)
    return recent - older


def long_feats(df):
    c, hi, lo, v = df["close"], df["high"], df["low"], df["volume"]
    to = df["turnover"] if "turnover" in df else v * c
    f = pd.DataFrame(index=df.index)
    for W in (336, 672):
        f[f"L_mom_{W}"] = c.pct_change(W)
        f[f"L_donch_{W}"] = (c - lo.rolling(W).min()) / (hi.rolling(W).max() - lo.rolling(W).min() + 1e-12)
        f[f"L_disthi_{W}"] = c / hi.rolling(W).max() - 1
    # multi-week range compression, percentile vs 1y
    rng672 = (hi.rolling(672).max() - lo.rolling(672).min()) / c
    f["L_rngpctl_672"] = rpct(rng672, 4380)
    rng336 = (hi.rolling(336).max() - lo.rolling(336).min()) / c
    f["L_rngpctl_336"] = rpct(rng336, 4380)
    # long vol-ratio: recent 2wk rv vs 8wk rv
    r = c.pct_change()
    f["L_rvratio_336_1344"] = r.rolling(336).std() / (r.rolling(1344).std() + 1e-12)
    # accumulation: turnover trend at week scale (recent 2wk vs prior 2wk)
    f["L_to_trend_672"] = half_slope(np.log1p(to), 672)
    # OBV-style signed-volume slope over 2wk, normalized by total volume
    sv = (np.sign(r) * v).fillna(0.0).cumsum()
    f["L_obv_slope_336"] = half_slope(sv, 336) / (v.rolling(336).mean() * 168 + 1e-12)
    # time since 4wk high (staleness of high)
    idx = np.arange(len(df), dtype=float)
    hi672_pos = pd.Series(idx, index=df.index).where(hi >= hi.rolling(672, min_periods=1).max() - 1e-15).ffill()
    f["L_barsSinceHi_672"] = (idx - hi672_pos.values) / 672.0
    # resistance testing: fraction of last 336 bars within 2% of the 672h high
    near = (c / hi.rolling(672).max() > 0.98).astype(float)
    f["L_hitest_336"] = near.rolling(336).mean()
    return f


PANEL = os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")
CACHE = os.path.join(DATA, "long_feats.pkl.gz")
p = pd.read_pickle(PANEL).sort_values("ts").reset_index(drop=True)
print(f"panel rows={len(p)} syms={p['sym'].nunique()} base={p['y'].mean():.4f}", flush=True)

if os.path.exists(CACHE):
    lf = pd.read_pickle(CACHE)
else:
    parts = []
    for s in sorted(p["sym"].unique()):
        df = dutil.klines(s, "1h")
        f = long_feats(df)
        f["sym"] = s
        f["ts"] = f.index
        parts.append(f.reset_index(drop=True))
    lf = pd.concat(parts, ignore_index=True)
    lf.to_pickle(CACHE)
LONG = [c for c in lf.columns if c.startswith("L_")]
p = p.merge(lf, on=["sym", "ts"], how="left")
print("LONG:", LONG, flush=True)

y = p["y"].values; base = y.mean(); nf = 5
emb = pd.Timedelta(hours=H)


def run(cols, tag):
    yy = p["y"].values; sa = p["sym"].values
    X = p[cols].values.astype(np.float32)
    oof = np.full(len(p), np.nan)
    uu = np.sort(p["ts"].unique()); cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]
    for k in range(nf):
        tr = (p["ts"] < (uu[cc[k]] - emb)).values
        te = ((p["ts"] >= uu[cc[k]]) & (p["ts"] <= uu[cc[k + 1] - 1])).values
        if tr.sum() < 30000 or te.sum() < 3000:
            continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr], yy[tr]), num_boost_round=250)
        oof[te] = m.predict(X[te])
    mk = np.isfinite(oof)
    df = pd.DataFrame({"sym": sa[mk], "y": yy[mk], "p": oof[mk]})
    wa = [roc_auc_score(gg.y, gg.p) for _, gg in df.groupby("sym") if gg.y.nunique() == 2 and len(gg) >= 1500]
    line = ""
    for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
        s = df.p >= df.p.quantile(q)
        line += f" {lab}prec={df.y[s].mean():.4f}"
    print(f"[{tag}] feats={len(cols)}{line} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f} (base={df.y.mean():.4f})", flush=True)


run(PARS, "parsimonious (champion)")
run(PARS + LONG, "pars + LONG")
run(LONG, "LONG only")
