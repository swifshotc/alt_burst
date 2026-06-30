"""NEW SIGNAL SEARCH: cross-sectional + market-regime features, incremental over
the parsimonious OHLCV champion. The existing model is entirely PER-SYMBOL; these
features encode info a single-symbol model structurally cannot have:
  xs_*  = cross-sectional rank of this coin vs the WHOLE universe at time t
  mkt_* = universe-wide regime at t (breadth, dispersion, pump intensity)
All causal (use only values known by hourly close t). Same walk-forward OOF
protocol as micro_select.py; judged on top-1% precision + within-symbol AUC
(NOT pooled AUC, which can rise without helping trade selection).
"""
import os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
print(f"panel rows={len(p)} syms={p['sym'].nunique()} base={p['y'].mean():.4f}", flush=True)
g = p.groupby("ts")

# --- cross-sectional ranks (this coin vs universe NOW) ---
XS = []
for col in ["mom_6", "mom_24", "mom_accel", "rv_s", "vlm_z", "dist_hi168", "donch_pos"]:
    p[f"xs_{col}"] = g[col].rank(pct=True)
    XS.append(f"xs_{col}")

# --- market-wide regime at t (broadcast, causal) ---
MKT = []
p["_up24"] = (p["mom_24"] > 0).astype(float)
p["mkt_breadth24"] = p.groupby("ts")["_up24"].transform("mean"); MKT.append("mkt_breadth24")
p["mkt_disp24"] = p.groupby("ts")["mom_24"].transform("std"); MKT.append("mkt_disp24")
p["_pump3"] = (p["mom_3"] > 0.05).astype(float)
p["mkt_pump3"] = p.groupby("ts")["_pump3"].transform("mean"); MKT.append("mkt_pump3")
p["mkt_maxmom6"] = p.groupby("ts")["mom_6"].transform("max"); MKT.append("mkt_maxmom6")
p["mkt_medrv"] = p.groupby("ts")["rv_s"].transform("median"); MKT.append("mkt_medrv")
p["mkt_breadth6"] = p.groupby("ts")["mom_6"].transform(lambda x: (x > 0).mean()); MKT.append("mkt_breadth6")
print("XS:", XS, "\nMKT:", MKT, flush=True)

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
    for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
        s = df.p >= df.p.quantile(q)
        print(f"   {lab}prec={df.y[s].mean():.4f}", end="")
    print(f"\n[{tag}] feats={len(cols)} n={mk.sum()} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f} (base={df.y.mean():.4f})", flush=True)

run(PARS, "parsimonious (champion)")
run(PARS + XS, "pars + cross-sectional")
run(PARS + MKT, "pars + market-regime")
run(PARS + XS + MKT, "pars + XS + MKT (all-new)")
