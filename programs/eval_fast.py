"""Lean walk-forward AUC + precision (no univariate). For multi-horizon sweep."""
import sys, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
TF, H = sys.argv[1], int(sys.argv[2])
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
p = pd.read_pickle(os.path.join(DATA, f"panel_{TF}_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
META = {"ts", "sym", "y", "fwd_max", "close"}
F = [c for c in p.columns if c not in META]
y = p["y"].values; base = y.mean()
ut = np.sort(p["ts"].unique()); nf = 5
ci = [int(len(ut) * k / (nf + 1)) for k in range(1, nf + 2)]
X = p[F].values.astype(np.float32)
emb = pd.Timedelta(hours=H if TF == "1h" else H * 5 / 60)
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
mk = np.isfinite(oof); yv, pv = y[mk], oof[mk]
print(f"[{TF} H={H}] base={base:.4f} OOS={mk.sum()} AUC={roc_auc_score(yv,pv):.4f}", end="  ")
for q in (0.999, 0.99, 0.95):
    s = pv >= np.quantile(pv, q); pr = yv[s].mean()
    print(f"top{100*(1-q):.1f}%:prec={pr:.3f}(lift{pr/yv.mean():.1f}x)", end=" ")
print()
np.save(os.path.join(DATA, f"oof_{TF}_H{H}.npy"), oof)
p[["ts", "sym", "y", "fwd_max"]].to_pickle(os.path.join(DATA, f"meta_{TF}_H{H}.pkl.gz"))
