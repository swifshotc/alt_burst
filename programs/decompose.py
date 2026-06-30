"""Critical check: is the edge cross-sectional (WHICH coin) or temporal (WHEN)?

Tradeability requires timing. We decompose:
  (a) static baseline = each symbol's own historical burst rate (no timing) -> pooled AUC.
  (b) within-symbol AUC of the ML score (does it rank TIMES inside one coin?).
  (c) precision@top-k computed within each symbol (timing-only edge).
"""
import sys, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TF = sys.argv[1] if len(sys.argv) > 1 else "1h"
H = int(sys.argv[2]) if len(sys.argv) > 2 else 48
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
meta = pd.read_pickle(os.path.join(DATA, f"meta_{TF}_H{H}.pkl.gz")).reset_index(drop=True)
oof = np.load(os.path.join(DATA, f"oof_{TF}_H{H}.npy"))
meta["pred"] = oof
d = meta[np.isfinite(meta["pred"])].copy()
base = d["y"].mean()
print(f"=== decompose TF={TF} H={H}  OOS rows={len(d)} base={base:.4f} ===\n")

# (a) static per-symbol base rate (expanding mean, leak-free): use a coin's
# burst-rate computed only from its PAST as the predictor.
d = d.sort_values(["sym", "ts"])
d["sym_histrate"] = d.groupby("sym")["y"].transform(
    lambda s: s.expanding().mean().shift(1))
dd = d[np.isfinite(d["sym_histrate"])]
print(f"(a) STATIC baseline (coin's own past burst-rate, no timing):")
print(f"    pooled AUC = {roc_auc_score(dd['y'], dd['sym_histrate']):.4f}")
print(f"    -> this is the purely cross-sectional 'which coin' component.\n")

# (b) within-symbol AUC of the ML score
print("(b) WITHIN-symbol AUC of ML score (pure timing within each coin):")
aucs = []
for s, g in d.groupby("sym"):
    if g["y"].nunique() < 2 or len(g) < 2000:
        continue
    aucs.append((s, roc_auc_score(g["y"], g["pred"]), g["y"].mean(), len(g)))
aw = pd.DataFrame(aucs, columns=["sym", "auc", "br", "n"])
print(f"    n_syms={len(aw)}  mean_within_AUC={aw['auc'].mean():.4f}  "
      f"median={aw['auc'].median():.4f}  frac>0.55={ (aw['auc']>0.55).mean():.2f}")
print("    best :", ", ".join(f"{r.sym}={r.auc:.2f}" for _, r in aw.sort_values('auc', ascending=False).head(6).iterrows()))
print("    worst:", ", ".join(f"{r.sym}={r.auc:.2f}" for _, r in aw.sort_values('auc').head(6).iterrows()))

# (c) within-symbol precision@top-k: per coin, take its own top-k% scored bars
print("\n(c) WITHIN-symbol precision@top-k (per coin take its highest-scored bars):")
for q in (0.99, 0.95, 0.90):
    precs, brs = [], []
    for s, g in d.groupby("sym"):
        if len(g) < 2000:
            continue
        thr = g["pred"].quantile(q)
        sel = g["pred"] >= thr
        if sel.sum() >= 5:
            precs.append(g.loc[sel, "y"].mean()); brs.append(g["y"].mean())
    precs, brs = np.array(precs), np.array(brs)
    print(f"    top {100*(1-q):4.1f}%  mean_precision={precs.mean():.3f}  "
          f"mean_coin_base={brs.mean():.3f}  mean_lift={(precs/np.maximum(brs,1e-6)).mean():.2f}x")
