"""Part 1: loser analysis + meta-labeling filter on fired trades.
1) descriptive: which entry-time features separate losers (single-feature AUC)
2) meta-model: walk-forward LGBM on trades, y=win -> OOF meta-score
3) filter sweep: drop lowest meta-score fraction, per-year impact (event-level)
Saves OOF meta scores -> data/meta_oof_H24.pkl.gz (sym, ts, meta)
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
t = pd.read_pickle(os.path.join(DATA, "meta_trades_H24.pkl.gz")).sort_values("ts").reset_index(drop=True)
DROP = {"ts", "sym", "ret", "hold", "mae", "win", "tp_hit", "year"}
FEATS = [c for c in t.columns if c not in DROP and t[c].dtype != object]
t["adv"] = np.log1p(t["adv"])
print(f"trades={len(t)} win={t.win.mean():.3f} feats={len(FEATS)}", flush=True)

# 1) single-feature AUC (loser separation)
print("\n-- single-feature AUC vs win (|AUC-0.5| top 12) --")
aucs = {}
for c in FEATS:
    v = t[c].astype(float)
    mk = np.isfinite(v)
    if mk.sum() < 500 or t.win[mk].nunique() < 2:
        continue
    aucs[c] = roc_auc_score(t.win[mk], v[mk])
for c, a in sorted(aucs.items(), key=lambda kv: -abs(kv[1] - 0.5))[:12]:
    print(f"  {c:16s} AUC={a:.3f}")

# 2) walk-forward meta-model (expanding, 5 folds, 48h embargo)
nf = 5
uu = t["ts"].values
cc = [int(len(t) * k / (nf + 1)) for k in range(1, nf + 2)]
emb = pd.Timedelta(hours=48)
X = t[FEATS].values.astype(np.float32)
y = t["win"].values
meta = np.full(len(t), np.nan)
for k in range(nf):
    cut = t["ts"].iloc[cc[k]]
    tr = (t["ts"] < cut - emb).values
    te = np.zeros(len(t), bool); te[cc[k]:cc[k + 1]] = True
    if tr.sum() < 300:
        continue
    m = lgb.train(dict(objective="binary", learning_rate=0.03, num_leaves=15,
                       min_data_in_leaf=40, feature_fraction=0.6, bagging_fraction=0.8,
                       bagging_freq=1, verbose=-1),
                  lgb.Dataset(X[tr], y[tr]), num_boost_round=150)
    meta[te] = m.predict(X[te])
t["meta"] = meta
mk = np.isfinite(meta)
print(f"\nmeta OOF n={mk.sum()} AUC={roc_auc_score(y[mk], meta[mk]):.3f}")
for yr, g in t[mk].groupby("year"):
    if g.win.nunique() == 2:
        print(f"  {yr}: AUC={roc_auc_score(g.win, g.meta):.3f} n={len(g)}")
t[["sym", "ts", "meta"]].to_pickle(os.path.join(DATA, "meta_oof_H24.pkl.gz"))

# 3) filter sweep (event-level, causal per-fold quantile threshold)
print("\n-- drop lowest meta-score fraction (threshold from TRAIN period only) --")
for q in (0.0, 0.2, 0.3, 0.4):
    kept = []
    for k in range(nf):
        te = t.iloc[cc[k]:cc[k + 1]]
        tr = t[(t["ts"] < te["ts"].iloc[0] - emb) & np.isfinite(t["meta"])]
        if q == 0 or len(tr) < 300:
            kept.append(te)
            continue
        thr = tr["meta"].quantile(q)
        kept.append(te[te["meta"] >= thr])
    k2 = pd.concat(kept)
    k2 = k2[np.isfinite(k2["meta"])]
    line = " ".join(f"{yr}:{g.ret.mean()*100:+.1f}%/{g.win.mean():.2f}(n={len(g)})"
                    for yr, g in k2.groupby("year"))
    print(f"q={q}: n={len(k2)} win={k2.win.mean():.3f} mean={k2.ret.mean()*100:+.2f}% | {line}")
