"""H-E(2): dedicated MEGA-PUMP target: +50% within 168h. Trains parsimonious
features on the new y (walk-forward), reports precision/lift, then event-level
economics of top picks (TP+50% / 168h timestop, per-sym non-overlap, gross).
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
HF, THR = 168, 0.50
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
p = pd.read_pickle(os.path.join(DATA, "panel_1h_H48.pkl.gz")).sort_values("ts").reset_index(drop=True)

KL = {s: dutil.klines(s, "1h") for s in p["sym"].unique()}
parts = []
for s, df in KL.items():
    hi = df["high"][::-1].rolling(HF, min_periods=1).max()[::-1].shift(-1)
    fm = (hi / df["close"] - 1)
    parts.append(pd.DataFrame({"sym": s, "ts": df.index, "fwd168": fm.values}))
fm = pd.concat(parts, ignore_index=True)
p = p.merge(fm, on=["sym", "ts"], how="left")
# drop rows without full forward window
last_ok = p.groupby("sym")["ts"].transform("max") - pd.Timedelta(hours=HF)
p = p[p["ts"] <= last_ok].reset_index(drop=True)
p["y2"] = (p["fwd168"] >= THR).astype(int)
print(f"rows={len(p)} base(+50%/168h)={p.y2.mean():.4f}", flush=True)

yy = p["y2"].values; base = yy.mean(); nf = 5
emb = pd.Timedelta(hours=HF)
X = p[PARS].values.astype(np.float32)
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
df = pd.DataFrame({"sym": p["sym"].values[mk], "ts": p["ts"].values[mk], "y": yy[mk], "p": oof[mk]})
wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
for q in (0.99, 0.995):
    s = df.p >= df.p.quantile(q)
    print(f"top{100-q*100:.1f}% prec={df.y[s].mean():.4f} lift={df.y[s].mean()/df.y.mean():.1f}x n={s.sum()}", flush=True)
print(f"pooledAUC={roc_auc_score(df.y,df.p):.4f} withinAUC={np.mean(wa):.4f}", flush=True)

# event economics of top-1% picks: TP+50%, deadline 168h
sig = df[df.p >= df.p.quantile(0.99)].sort_values("ts")
last_exit = {}
rows = []
for sym, ts in zip(sig["sym"].tolist(), sig["ts"].tolist()):
    ts = pd.Timestamp(ts, tz="UTC") if pd.Timestamp(ts).tz is None else pd.Timestamp(ts)
    if last_exit.get(sym) is not None and ts < last_exit[sym]:
        continue
    d = KL[sym]
    try:
        i = d.index.get_loc(ts)
    except KeyError:
        continue
    entry = d["close"].iloc[i]
    hi = d["high"].iloc[i + 1:i + 1 + HF].values
    cl = d["close"].iloc[i + 1:i + 1 + HF].values
    if len(cl) < HF:
        continue
    lvl = entry * (1 + THR)
    hit = np.argmax(hi >= lvl) if (hi >= lvl).any() else -1
    ret, hold = (THR, hit + 1) if hit >= 0 else (cl[-1] / entry - 1, HF)
    last_exit[sym] = ts + pd.Timedelta(hours=int(hold))
    rows.append((ret, hold))
r = pd.DataFrame(rows, columns=["ret", "hold"])
g = np.log1p(r["ret"].clip(lower=-0.95))
slot = np.expm1(g.sum() / (r["hold"].sum() / (24 * 365)))
print(f"events n={len(r)} win={(r.ret>0).mean():.2f} tpHit={(r.ret>=THR-1e-9).mean():.2f} "
      f"mean={r.ret.mean()*100:+.2f}% med={r.ret.median()*100:+.2f}% hold={r.hold.mean():.0f}h slotCAGR={slot*100:+.0f}%", flush=True)
