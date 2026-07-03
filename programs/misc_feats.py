"""Cheap untested features: listing age, hour-of-day / day-of-week seasonality,
static liquidity (log ADV). Incremental OOF vs champion.
"""
import os, sys, warnings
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
first = p.groupby("sym")["ts"].transform("min")
p["age_d"] = (p["ts"] - first).dt.total_seconds() / 86400
p["age_log"] = np.log1p(p["age_d"])
p["hod"] = p["ts"].dt.hour.astype(float)
p["dow"] = p["ts"].dt.dayofweek.astype(float)
adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]
p["adv_log"] = np.log1p(p["sym"].map(adv))
NEW = ["age_log", "hod", "dow", "adv_log"]
y = p["y"].values; base = y.mean(); nf = 5
emb = pd.Timedelta(hours=H)
# base-rate sanity prints
print("pump rate by age bucket:", p.groupby(pd.cut(p.age_d, [0, 30, 90, 365, 10000]))["y"].mean().round(4).to_dict(), flush=True)
print("pump rate by dow:", p.groupby("dow")["y"].mean().round(4).to_dict(), flush=True)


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
run(PARS + NEW, "pars + age/season/adv")
run(PARS + ["age_log"], "pars + age only")
