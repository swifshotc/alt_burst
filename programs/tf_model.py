"""H-TF: finer-timeframe BASE signal model. Trains parsimonious features on
panel_{tf}_H{Hbars} (target +20% within Hbars bars), walk-forward OOF,
then event-level economics of top-q picks (TP+30%, deadline = horizon hours,
per-sym non-overlap, gross) for comparison vs the 1h H24 champion.
usage: tf_model.py <tf> <Hbars> <tf_minutes> [topq=0.99]
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TF, HB, TFM = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
TOPQ = float(sys.argv[4]) if len(sys.argv) > 4 else 0.99
HRS = HB * TFM / 60.0
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]

p = pd.read_pickle(os.path.join(DATA, f"panel_{TF}_H{HB}.pkl.gz")).sort_values("ts").reset_index(drop=True)
print(f"[{TF} H{HB}={HRS:.0f}h] rows={len(p)} syms={p['sym'].nunique()} base={p['y'].mean():.4f}", flush=True)

yy = p["y"].values; base = yy.mean(); nf = 5
emb = pd.Timedelta(hours=HRS)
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
np.save(os.path.join(DATA, f"oof_pars_{TF}_H{HB}.npy"), oof)
mk = np.isfinite(oof)
df = pd.DataFrame({"sym": p["sym"].values[mk], "y": yy[mk], "p": oof[mk]})
wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
line = ""
for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
    s = df.p >= df.p.quantile(q)
    line += f" {lab}prec={df.y[s].mean():.4f}"
print(f"[{TF} pars]{line} pooledAUC={roc_auc_score(df.y,df.p):.4f} withinAUC={np.mean(wa):.4f}", flush=True)

# event economics: top-q, TP+30%, deadline HRS hours
sig = p.loc[mk].copy()
sig["score"] = oof[mk]
thr = sig["score"].quantile(TOPQ)
sig = sig[sig["score"] >= thr].sort_values("ts")
KL = {s: dutil.klines(s, TF) for s in sig["sym"].unique()}
TP = 0.30
rows = []; last_exit = {}
for r in sig.itertuples(index=False):
    ts = r.ts
    if last_exit.get(r.sym) is not None and ts < last_exit[r.sym]:
        continue
    d = KL[r.sym]
    try:
        i = d.index.get_loc(ts)
    except KeyError:
        continue
    entry = d["close"].iloc[i]
    n = int(48 * 60 / TFM)          # deadline 48h in bars (match live TP30/DL48)
    hi = d["high"].iloc[i + 1:i + 1 + n].values
    cl = d["close"].iloc[i + 1:i + 1 + n].values
    if len(cl) < n:
        continue
    lvl = entry * (1 + TP)
    hit = np.argmax(hi >= lvl) if (hi >= lvl).any() else -1
    ret, hold_b = (TP, hit + 1) if hit >= 0 else (cl[-1] / entry - 1, n)
    hold_h = hold_b * TFM / 60.0
    last_exit[r.sym] = ts + pd.Timedelta(hours=hold_h)
    rows.append((ret, hold_h, ts.year))
r = pd.DataFrame(rows, columns=["ret", "hold", "year"])
g = np.log1p(r["ret"].clip(lower=-0.95))
slot = np.expm1(g.sum() / (r["hold"].sum() / (24 * 365)))
print(f"[{TF} econ TP30/DL48] n={len(r)} win={(r.ret>0).mean():.3f} tpHit={(r.ret>=TP-1e-9).mean():.3f} "
      f"mean={r.ret.mean()*100:+.2f}% hold={r.hold.mean():.1f}h slotCAGR={slot*100:+.0f}%", flush=True)
print(r.groupby("year")["ret"].agg(["mean", "count"]).round(4), flush=True)
