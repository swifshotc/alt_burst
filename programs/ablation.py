"""Hypothesis ablation: which feature GROUP drives the (tradeable) timing edge?

For each hypothesis group we run the same walk-forward LightGBM and report
pooled OOS AUC and the WITHIN-symbol mean AUC (the timing-only metric).
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

TF = sys.argv[1] if len(sys.argv) > 1 else "1h"
H = int(sys.argv[2]) if len(sys.argv) > 2 else 48
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
panel = pd.read_pickle(os.path.join(DATA, f"panel_{TF}_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
base = panel["y"].mean()
y = panel["y"].values

GROUPS = {
    "H2_volatility": ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl"],
    "H3_volume": ["vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend"],
    "H4_oi": ["oi_roc_24", "oi_roc_72", "oi_z", "oi_pctl", "oi_price_div"],
    "H5_funding": ["fr", "fr_z", "fr_cum24", "fr_neg"],
    "H6_flow": ["flw_ofi24", "flw_ofi_z", "flw_big", "flw_imb24"],
    "H8_momentum": ["mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
                     "mom_accel", "donch_pos", "dist_hi168", "near_breakout"],
    "H9_market": ["btc_rv", "btc_mom24", "rel_str24"],
    "H10_reversal": ["dd_from_hi168", "ret_72_neg"],
}

uniq_ts = np.sort(panel["ts"].unique())
n_folds = 5
cut_idx = [int(len(uniq_ts) * k / (n_folds + 1)) for k in range(1, n_folds + 2)]
embargo = pd.Timedelta(hours=H)
syms = panel["sym"].values


def run(cols):
    cols = [c for c in cols if c in panel.columns]
    X = panel[cols].values.astype(np.float32)
    oof = np.full(len(panel), np.nan)
    for k in range(n_folds):
        tr = panel["ts"] < (uniq_ts[cut_idx[k]] - embargo)
        te = (panel["ts"] >= uniq_ts[cut_idx[k]]) & (panel["ts"] <= uniq_ts[cut_idx[k + 1] - 1])
        if tr.sum() < 50000 or te.sum() < 5000:
            continue
        dtr = lgb.Dataset(X[tr.values], y[tr.values])
        mdl = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                             min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                             bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                        dtr, num_boost_round=200)
        oof[te.values] = mdl.predict(X[te.values])
    return oof


def within_auc(oof):
    m = np.isfinite(oof)
    df = pd.DataFrame({"sym": syms[m], "y": y[m], "p": oof[m]})
    a = []
    for s, g in df.groupby("sym"):
        if g["y"].nunique() == 2 and len(g) >= 2000:
            a.append(roc_auc_score(g["y"], g["p"]))
    return float(np.mean(a)), float(np.median(a))


print(f"=== ablation TF={TF} H={H} base={base:.4f} ===")
print(f"{'group':16s} {'pooledAUC':>9s} {'withinAUC':>9s} {'within_med':>10s}")
res = []
for name, cols in GROUPS.items():
    oof = run(cols)
    m = np.isfinite(oof)
    p_auc = roc_auc_score(y[m], oof[m])
    w_mean, w_med = within_auc(oof)
    res.append((name, p_auc, w_mean, w_med))
    print(f"{name:16s} {p_auc:9.4f} {w_mean:9.4f} {w_med:10.4f}")
# all
oof = run([c for cols in GROUPS.values() for c in cols])
m = np.isfinite(oof)
w_mean, w_med = within_auc(oof)
print(f"{'ALL':16s} {roc_auc_score(y[m], oof[m]):9.4f} {w_mean:9.4f} {w_med:10.4f}")
