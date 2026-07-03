"""Decompose the absorb signal: is win-vs-lose separation from FLOW (tick imb)
or just PRICE (pre-entry 24h return, computable without tick data)?
Uses saved tick_events.pkl.gz + klines.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
df = pd.read_pickle(os.path.join(DATA, "micro", "tick_events.pkl.gz"))
print(f"n={len(df)} win={df.win.mean():.2f}")

# reconstruct price returns before fire (tc = ts+1h)
r24, r4 = [], []
KL = {}
for _, e in df.iterrows():
    if e.sym not in KL:
        KL[e.sym] = dutil.klines(e.sym, "1h")
    d = KL[e.sym]
    try:
        i = d.index.get_loc(e.ts)
    except KeyError:
        r24.append(np.nan); r4.append(np.nan); continue
    c = d["close"]
    r24.append(c.iloc[i] / c.iloc[i - 24] - 1 if i >= 24 else np.nan)
    r4.append(c.iloc[i] / c.iloc[i - 4] - 1 if i >= 4 else np.nan)
df["ret24"] = r24; df["ret4"] = r4
df["imb24"] = np.nan  # perp all-size imbalance reconstructed from absorb + ret
df["imb24"] = df["p24_absorb"] + np.tanh(df["ret24"] * 20)

def dm(col, mask):
    v = df.loc[mask, col]
    return v - df[mask].groupby(df.sym[mask])[col].transform("mean")

for col in ["ret24", "ret4", "imb24", "p24_absorb", "s24_absorb", "sp_vol_ratio"]:
    mk = np.isfinite(df[col].astype(float)) & np.isfinite(df["ret24"])
    if mk.sum() < 50:
        continue
    auc = roc_auc_score(df.win[mk], df[col][mk])
    aucd = roc_auc_score(df.win[mk], dm(col, mk))
    print(f"{col:12s} n={mk.sum():3d} AUC={auc:.3f} demean={aucd:.3f}")

# partial: absorb residualized on ret24 (linear, within available rows)
for col in ["p24_absorb", "s24_absorb"]:
    mk = np.isfinite(df[col].astype(float)) & np.isfinite(df["ret24"])
    x = df["ret24"][mk].values; z = df[col][mk].values
    b = np.polyfit(x, z, 1)
    resid = z - np.polyval(b, x)
    print(f"{col} | resid(ret24): AUC={roc_auc_score(df.win[mk], resid):.3f}")
# and ret24 residualized on absorb
mk = np.isfinite(df["p24_absorb"].astype(float)) & np.isfinite(df["ret24"])
b = np.polyfit(df["p24_absorb"][mk], df["ret24"][mk], 1)
resid = df["ret24"][mk] - np.polyval(b, df["p24_absorb"][mk])
print(f"ret24 | resid(p24_absorb): AUC={roc_auc_score(df.win[mk], resid):.3f}")
