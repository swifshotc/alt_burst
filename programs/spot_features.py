"""H-A: SPOT vs PERP structure features — the one data axis never tested
(all prior features are perp-side). Hypothesis: real-money accumulation shows
up as rising spot volume share / spot premium / spot-led returns before pumps.
Incremental OOF test vs parsimonious champion (same protocol as xs_signal.py).
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SPOT = os.path.join(DATA, "klines_spot_1h")
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
print(f"panel rows={len(p)} base={p['y'].mean():.4f}", flush=True)

parts = []
for s in p["sym"].unique():
    f = os.path.join(SPOT, f"{s}.pkl.gz")
    if not os.path.exists(f):
        continue
    sp = pd.read_pickle(f)
    pe = dutil.klines(s, "1h")
    ix = pe.index
    sc = sp["close"].reindex(ix)
    sto = sp["turnover"].reindex(ix).fillna(0.0)
    pto = pe["turnover"] if "turnover" in pe else pe["volume"] * pe["close"]
    g = pd.DataFrame(index=ix)
    sto24 = sto.rolling(24).sum(); pto24 = pto.rolling(24).sum()
    g["sp_share24"] = sto24 / (sto24 + pto24 + 1e-9)
    g["sp_share_trend"] = g["sp_share24"] / (g["sp_share24"].rolling(720, min_periods=168).mean() + 1e-9)
    basis = sc / pe["close"] - 1
    g["sp_basis"] = basis.clip(-0.05, 0.05)
    g["sp_basis_ma24"] = g["sp_basis"].rolling(24).mean()
    g["sp_basis_chg24"] = g["sp_basis_ma24"] - g["sp_basis_ma24"].shift(24)
    g["sp_lead6"] = (sc.pct_change(6) - pe["close"].pct_change(6)).clip(-0.1, 0.1)
    g["sp_vlm_z"] = (np.log1p(sto24) - np.log1p(sto24).rolling(720, min_periods=168).mean()) / \
                    (np.log1p(sto24).rolling(720, min_periods=168).std() + 1e-9)
    g["sym"] = s
    g["ts"] = g.index
    parts.append(g.reset_index(drop=True))
sf = pd.concat(parts, ignore_index=True)
SPX = [c for c in sf.columns if c.startswith("sp_")]
p = p.merge(sf, on=["sym", "ts"], how="left")
cov = p[SPX[0]].notna().mean()
print(f"spot coverage={cov:.2f} syms={sf.sym.nunique()} feats={SPX}", flush=True)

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


run(PARS, "champion")
run(PARS + SPX, "pars + SPOT")
