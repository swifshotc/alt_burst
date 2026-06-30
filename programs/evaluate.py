"""Hypothesis verification: univariate signal per feature + walk-forward ML.

(1) Univariate: rank-AUC of each feature vs burst target y, and lift of the
    top-decile of each feature (which single hypotheses carry signal).
(2) Walk-forward LightGBM (time-purged, embargoed) -> OOS AUC, precision@top-k,
    lift over base rate, calibration. This is the leak-free combined test.
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

TF = sys.argv[1] if len(sys.argv) > 1 else "1h"
H = int(sys.argv[2]) if len(sys.argv) > 2 else 48
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
panel = pd.read_pickle(os.path.join(DATA, f"panel_{TF}_H{H}.pkl.gz"))
META = {"ts", "sym", "y", "fwd_max", "close"}
FEATS = [c for c in panel.columns if c not in META]
panel = panel.sort_values("ts").reset_index(drop=True)
base = panel["y"].mean()
print(f"=== TF={TF} H={H}  rows={len(panel)} base_rate={base:.4f} feats={len(FEATS)} ===\n")

# ---------- (1) univariate ----------
print("--- Univariate signal (AUC vs burst; lift = top-decile burst-rate / base) ---")
rows = []
y = panel["y"].values
for c in FEATS:
    x = panel[c].values
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10000 or len(np.unique(x[m])) < 5:
        continue
    try:
        auc = roc_auc_score(y[m], x[m])
    except Exception:
        continue
    # top-decile lift (high value of feature)
    thr = np.nanquantile(x[m], 0.9)
    top = x[m] >= thr
    lift = (y[m][top].mean() / base) if top.sum() else np.nan
    rows.append({"feat": c, "auc": auc, "abs_auc": abs(auc - 0.5),
                 "top_decile_lift": lift, "top_decile_br": y[m][top].mean()})
uni = pd.DataFrame(rows).sort_values("abs_auc", ascending=False)
print(uni.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------- (2) walk-forward LightGBM ----------
import lightgbm as lgb
print("\n--- Walk-forward LightGBM (expanding, embargoed) ---")
ts = panel["ts"].values
uniq_ts = np.sort(panel["ts"].unique())
n_folds = 5
# expanding folds on the time axis
cut_idx = [int(len(uniq_ts) * k / (n_folds + 1)) for k in range(1, n_folds + 2)]
X = panel[FEATS].values.astype(np.float32)
embargo = pd.Timedelta(hours=H if TF == "1h" else H * 5 / 60)

oof_pred = np.full(len(panel), np.nan)
for k in range(n_folds):
    tr_end = uniq_ts[cut_idx[k]]
    te_start = uniq_ts[cut_idx[k]]
    te_end = uniq_ts[cut_idx[k + 1] - 1]
    tr_mask = panel["ts"] < (tr_end - embargo)
    te_mask = (panel["ts"] >= te_start) & (panel["ts"] <= te_end)
    if tr_mask.sum() < 50000 or te_mask.sum() < 5000:
        continue
    dtr = lgb.Dataset(X[tr_mask.values], y[tr_mask.values])
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base)
    mdl = lgb.train(params, dtr, num_boost_round=300)
    oof_pred[te_mask.values] = mdl.predict(X[te_mask.values])

m = np.isfinite(oof_pred)
yv, pv = y[m], oof_pred[m]
print(f"OOS rows={m.sum()}  AUC={roc_auc_score(yv, pv):.4f}  base={yv.mean():.4f}")
print("\nPrecision / lift at top-k% of predicted score (across all sym,time):")
for q in (0.999, 0.995, 0.99, 0.95, 0.90):
    thr = np.quantile(pv, q)
    sel = pv >= thr
    prec = yv[sel].mean()
    print(f"  top {100*(1-q):4.1f}%  n={sel.sum():7d}  precision={prec:.4f}  lift={prec/yv.mean():.2f}x")

# feature importance from last model
imp = pd.DataFrame({"feat": FEATS, "gain": mdl.feature_importance("gain")})
imp = imp.sort_values("gain", ascending=False)
print("\nTop-15 features by gain (last fold):")
print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.0f}"))

np.save(os.path.join(DATA, f"oof_{TF}_H{H}.npy"), oof_pred)
panel[["ts", "sym", "y", "fwd_max"]].to_pickle(os.path.join(DATA, f"meta_{TF}_H{H}.pkl.gz"))
