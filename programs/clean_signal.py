"""NEW TARGET (not new features): predict a CLEAN pump = reaches +20%/48h WITHOUT
big early reversal. Directly targets the user's '逆行' (positions reverse) pain and
could make a stop-loss viable (SL hurt the pump model precisely because pumps dip
first). Compare model trained on y_clean vs the champion y on the SELECTED top-1%
trades: pump hit-rate, early adverse excursion (MAE12h), and SL-survival.
"""
import os, glob, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48; MAE_WIN = 12; MAE_THR = -0.06
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]

def load_mae():
    """per (sym,ts): mae12 = min(low[t+1..t+12])/close[t]-1 ; fwd_max48 (recompute)."""
    parts = []
    for f in glob.glob(os.path.join(DATA, "klines_1h", "*.pkl.gz")):
        s = os.path.basename(f)[:-7]
        d = pd.read_pickle(f)
        c = d["close"].to_numpy(float); lo = d["low"].to_numpy(float); hi = d["high"].to_numpy(float)
        ts = pd.to_datetime(d["ts"].values, utc=True)
        n = len(c)
        # reverse rolling min of low over (t, t+MAE_WIN]
        lmin = pd.Series(lo).shift(-1)[::-1].rolling(MAE_WIN, min_periods=1).min()[::-1].to_numpy()
        hmax = pd.Series(hi).shift(-1)[::-1].rolling(H, min_periods=1).max()[::-1].to_numpy()
        mae = lmin / c - 1.0
        fmax = hmax / c - 1.0
        mae[-MAE_WIN:] = np.nan; fmax[-1] = np.nan
        parts.append(pd.DataFrame({"sym": s, "ts": ts, "mae12": mae, "fmax48": fmax}))
    return pd.concat(parts, ignore_index=True)

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
mae = load_mae()
p = p.merge(mae, on=["sym", "ts"], how="left")
p = p[np.isfinite(p["mae12"]) & np.isfinite(p["fmax48"])].reset_index(drop=True)
p["y_pump"] = (p["fmax48"] >= 0.20).astype(float)
p["y_clean"] = ((p["fmax48"] >= 0.20) & (p["mae12"] >= MAE_THR)).astype(float)
npump = int(p["y_pump"].sum()); nclean = int(p["y_clean"].sum())
print(f"rows={len(p)} pumps={npump} ({p.y_pump.mean():.4f})  clean-pumps={nclean} "
      f"({p.y_clean.mean():.4f}) = {nclean/max(npump,1)*100:.0f}% of pumps are clean", flush=True)
print(f"among pumps: mean MAE12h={p.loc[p.y_pump==1,'mae12'].mean():.3f} "
      f"median={p.loc[p.y_pump==1,'mae12'].median():.3f}", flush=True)

nf = 5; emb = pd.Timedelta(hours=H)
uu = np.sort(p["ts"].unique()); cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]

def oof_for(target):
    yy = p[target].values; base = yy.mean()
    X = p[PARS].values.astype(np.float32); oof = np.full(len(p), np.nan)
    for k in range(nf):
        tr = (p["ts"] < (uu[cc[k]] - emb)).values
        te = ((p["ts"] >= uu[cc[k]]) & (p["ts"] <= uu[cc[k + 1] - 1])).values
        if tr.sum() < 30000 or te.sum() < 3000: continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr], yy[tr]), num_boost_round=250)
        oof[te] = m.predict(X[te])
    return oof

for target in ["y_pump", "y_clean"]:
    oof = oof_for(target); mk = np.isfinite(oof)
    d = p[mk].copy(); d["p"] = oof[mk]
    s = d["p"] >= d["p"].quantile(0.99)
    sel = d[s]
    print(f"\n[model={target}] top1% selected n={len(sel)}")
    print(f"   pump-hit-rate={sel.y_pump.mean():.3f}  clean-rate={sel.y_clean.mean():.3f}")
    print(f"   mean MAE12h={sel.mae12.mean():.3f}  median MAE12h={sel.mae12.median():.3f}")
    for slv in (0.06, 0.08, 0.10):
        survive = (sel.mae12 >= -slv).mean()
        print(f"   SL -{slv:.0%}: {survive*100:.0f}% of picks survive first 12h without stop-out")
