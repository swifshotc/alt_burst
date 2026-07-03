"""5m-base check: reuse panel_5m_H144 features, retarget y to +20%/24h (288 bars),
train pars walk-forward, report metrics + event econ (TP30/DL48). Era 2024-06+.
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
HB = 288
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
p = pd.read_pickle(os.path.join(DATA, "panel_5m_H144.pkl.gz")).sort_values("ts").reset_index(drop=True)
KL = {s: dutil.klines(s, "5m") for s in p["sym"].unique()}
parts = []
for s, d in KL.items():
    hi = d["high"].shift(-1)
    fmax = hi[::-1].rolling(HB, min_periods=1).max()[::-1]
    fm = (fmax / d["close"] - 1.0)
    parts.append(pd.DataFrame({"sym": s, "ts": d.index, "f24": fm.values}))
fm = pd.concat(parts, ignore_index=True)
fm["ts"] = fm["ts"].astype(p["ts"].dtype)
p = p.merge(fm, on=["sym", "ts"], how="left")
last_ok = p.groupby("sym")["ts"].transform("max") - pd.Timedelta(hours=24)
p = p[(p["ts"] <= last_ok) & np.isfinite(p["f24"])].reset_index(drop=True)
p["y2"] = (p["f24"] >= 0.20).astype(int)
print(f"[5m H288=24h] rows={len(p)} base={p.y2.mean():.4f}", flush=True)

yy = p["y2"].values; base = yy.mean(); nf = 5
emb = pd.Timedelta(hours=24)
X = p[PARS].values.astype(np.float32)
oof = np.full(len(p), np.nan, dtype=np.float32)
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
df = pd.DataFrame({"sym": p["sym"].values[mk], "y": yy[mk], "p": oof[mk]})
wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
line = ""
for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
    s = df.p >= df.p.quantile(q)
    line += f" {lab}prec={df.y[s].mean():.4f}"
print(f"[5m pars]{line} pooledAUC={roc_auc_score(df.y,df.p):.4f} withinAUC={np.mean(wa):.4f}", flush=True)

sig = p.loc[mk].copy(); sig["score"] = oof[mk]
sig = sig[sig["score"] >= sig["score"].quantile(0.99)].sort_values("ts")
TP = 0.30; n = 576  # 48h in 5m bars
rows = []; last_exit = {}
for r in sig.itertuples(index=False):
    if last_exit.get(r.sym) is not None and r.ts < last_exit[r.sym]:
        continue
    d = KL[r.sym]
    try:
        i = d.index.get_loc(r.ts)
    except KeyError:
        continue
    entry = d["close"].iloc[i]
    hi = d["high"].iloc[i + 1:i + 1 + n].values
    cl = d["close"].iloc[i + 1:i + 1 + n].values
    if len(cl) < n:
        continue
    lvl = entry * (1 + TP)
    hit = np.argmax(hi >= lvl) if (hi >= lvl).any() else -1
    ret, hb = (TP, hit + 1) if hit >= 0 else (cl[-1] / entry - 1, n)
    hh = hb / 12.0
    last_exit[r.sym] = r.ts + pd.Timedelta(hours=hh)
    rows.append((ret, hh, r.ts.year))
r = pd.DataFrame(rows, columns=["ret", "hold", "year"])
print(f"[5m econ TP30/DL48] n={len(r)} win={(r.ret>0).mean():.3f} mean={r.ret.mean()*100:+.2f}% hold={r.hold.mean():.1f}h", flush=True)
print(r.groupby("year")["ret"].agg(["mean", "count"]).round(4), flush=True)
