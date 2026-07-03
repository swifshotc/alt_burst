"""Part 2: cross-venue features from Gate/OKX/Bitget/MEXC (+Bybit spot) 1h klines.
Features encode information a single-venue model cannot have:
  xv_ret_disp   venue-return dispersion (fragmentation stress), 1h & 24h
  xv_px_dev     bybit price vs cross-venue median (rich/cheap)
  xv_lead6      max venue 6h mom minus bybit 6h mom (someone running ahead)
  xv_share_byb  bybit turnover share of all venues, 24h
  xv_share_tr   that share vs its 30d mean (volume migration)
  xv_totvol_z   total cross-venue 24h turnover z (global interest surge)
  xv_nven       venues with live data
Incremental OOF vs parsimonious champion on the H24 target (current live candidate).
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
XD = os.path.join(DATA, "klines_x")
H = 24
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
VEN = ["gate", "okx", "bitget", "mexc"]

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
print(f"panel rows={len(p)} base={p['y'].mean():.4f}", flush=True)

parts = []
for s in p["sym"].unique():
    byb = dutil.klines(s, "1h")
    ix = byb.index
    closes = {"byb": byb["close"]}
    tos = {"byb": byb["turnover"] if "turnover" in byb else byb["volume"] * byb["close"]}
    for v in VEN:
        f = os.path.join(XD, v, f"{s}.pkl.gz")
        if not os.path.exists(f):
            continue
        d = pd.read_pickle(f)
        closes[v] = d["close"].reindex(ix)
        tos[v] = d["turnover"].reindex(ix)
    if len(closes) < 3:          # need >=2 external venues
        continue
    C = pd.DataFrame(closes)
    R1 = C.pct_change()
    R6 = C.pct_change(6)
    g = pd.DataFrame(index=ix)
    g["xv_nven"] = C.notna().sum(axis=1).astype(float)
    g["xv_ret_disp"] = R1.std(axis=1).clip(0, 0.2)
    g["xv_ret_disp24"] = g["xv_ret_disp"].rolling(24).mean()
    med = C.drop(columns="byb").median(axis=1)
    g["xv_px_dev"] = (C["byb"] / med - 1).clip(-0.05, 0.05)
    g["xv_lead6"] = (R6.drop(columns="byb").max(axis=1) - R6["byb"]).clip(-0.5, 0.5)
    T = pd.DataFrame(tos).fillna(0.0)
    t24 = T.rolling(24).sum()
    tot = t24.sum(axis=1)
    g["xv_share_byb"] = t24["byb"] / (tot + 1e-9)
    g["xv_share_tr"] = g["xv_share_byb"] / (g["xv_share_byb"].rolling(720, min_periods=168).mean() + 1e-9)
    lt = np.log1p(tot)
    g["xv_totvol_z"] = (lt - lt.rolling(720, min_periods=168).mean()) / (lt.rolling(720, min_periods=168).std() + 1e-9)
    g["sym"] = s
    g["ts"] = g.index
    parts.append(g.reset_index(drop=True))
xf = pd.concat(parts, ignore_index=True)
XV = [c for c in xf.columns if c.startswith("xv_")]
p = p.merge(xf, on=["sym", "ts"], how="left")
print(f"coverage={p[XV[0]].notna().mean():.2f} syms={xf.sym.nunique()}", flush=True)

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
    wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
    line = ""
    for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
        s = df.p >= df.p.quantile(q)
        line += f" {lab}prec={df.y[s].mean():.4f}"
    print(f"[{tag}] feats={len(cols)}{line} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f}", flush=True)


run(PARS, "champion (H24)")
run(PARS + XV, "pars + XVENUE")
xf.to_pickle(os.path.join(DATA, "xvenue_feats.pkl.gz"))
