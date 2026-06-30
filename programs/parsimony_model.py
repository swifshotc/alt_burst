"""Parsimonious model: H2(vol)+H8(momentum)+H3(volume) only vs ALL.
Reports pooled & within-symbol AUC and saves oof for a clean backtest compare.
"""
import sys, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
H = int(sys.argv[1]) if len(sys.argv) > 1 else 48
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
y = p["y"].values; base = y.mean(); syms = p["sym"].values
ut = np.sort(p["ts"].unique()); nf = 5
ci = [int(len(ut) * k / (nf + 1)) for k in range(1, nf + 2)]
emb = pd.Timedelta(hours=H)


def run(cols, tag):
    X = p[cols].values.astype(np.float32)
    oof = np.full(len(p), np.nan)
    for k in range(nf):
        tr = p["ts"] < (ut[ci[k]] - emb)
        te = (p["ts"] >= ut[ci[k]]) & (p["ts"] <= ut[ci[k + 1] - 1])
        if tr.sum() < 50000 or te.sum() < 5000:
            continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr.values], y[tr.values]), num_boost_round=250)
        oof[te.values] = m.predict(X[te.values])
    mk = np.isfinite(oof)
    df = pd.DataFrame({"sym": syms[mk], "y": y[mk], "p": oof[mk]})
    wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym")
          if g.y.nunique() == 2 and len(g) >= 2000]
    print(f"[{tag}] feats={len(cols)} pooledAUC={roc_auc_score(df.y, df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f}", end="  ")
    for q in (0.999, 0.99):
        s = df.p >= df.p.quantile(q)
        print(f"top{100*(1-q):.1f}%prec={df.y[s].mean():.3f}", end=" ")
    print()
    np.save(os.path.join(DATA, f"oof_pars_1h_H{H}.npy"), oof)
    return oof


META = {"ts", "sym", "y", "fwd_max", "close"}
ALL = [c for c in p.columns if c not in META]
run(ALL, "ALL")
run(PARS, "PARSIMONIOUS")
