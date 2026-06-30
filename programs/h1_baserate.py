"""H1: feasibility / base-rate of >=20% up-bursts.

Target def: at bar t, does forward max(high[t+1..t+H]) / close[t] - 1 >= THR
("if I buy at close[t], price touches +THR within H bars").
Reports base rate per horizon, per-symbol spread, and episode (clustered) counts.
"""
import sys
import numpy as np
import pandas as pd
import dutil

TF = sys.argv[1] if len(sys.argv) > 1 else "1h"
THR = 0.20
# horizons in bars; for 1h these are hours
HZ = {"1h": [6, 12, 24, 48, 72, 168], "5m": [12, 24, 48, 72, 144, 288]}[TF]
BARH = {"1h": 1, "5m": 5 / 60}[TF]


def fwd_max_ret(df, H):
    hi = df["high"].values
    c = df["close"].values
    n = len(c)
    out = np.full(n, np.nan)
    # rolling forward max of high over [t+1, t+H]
    for t in range(n - 1):
        j = min(n, t + 1 + H)
        if j > t + 1:
            out[t] = hi[t + 1:j].max() / c[t] - 1.0
    return out


syms = dutil.symbols(TF)
rows = []
persym = []
for s in syms:
    try:
        df = dutil.klines(s, TF)
    except Exception:
        continue
    if len(df) < max(HZ) + 50:
        continue
    rec = {"sym": s, "n_bars": len(df), "years": len(df) * BARH / 24 / 365}
    for H in HZ:
        fm = fwd_max_ret(df, H)
        valid = ~np.isnan(fm)
        br = np.mean(fm[valid] >= THR)
        rec[f"br_{H}"] = br
    persym.append(rec)

ps = pd.DataFrame(persym)
print(f"=== TF={TF} THR={THR:.0%}  symbols={len(ps)}  ===")
print(f"median years history: {ps['years'].median():.2f}")
print("\nBase rate (fraction of bars where +20% touched within H bars):")
agg = []
for H in HZ:
    col = f"br_{H}"
    agg.append({
        "H_bars": H, "H_hours": H * BARH,
        "mean_br": ps[col].mean(),
        "median_br": ps[col].median(),
        "p25": ps[col].quantile(.25), "p75": ps[col].quantile(.75),
    })
print(pd.DataFrame(agg).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# events per symbol per month at one horizon (non-overlapping episodes)
H = HZ[len(HZ) // 2]
print(f"\nPer-symbol burst frequency @H={H} bars ({H*BARH:.0f}h horizon):")
ps2 = ps.sort_values(f"br_{H}", ascending=False)
print("  highest:", ", ".join(f"{r.sym}={r[f'br_{H}']:.3f}" for _, r in ps2.head(8).iterrows()))
print("  lowest :", ", ".join(f"{r.sym}={r[f'br_{H}']:.3f}" for _, r in ps2.tail(8).iterrows()))
import os
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
ps.to_pickle(os.path.join(OUT, f"baserate_{TF}.pkl.gz"))
print(f"\nsaved data/baserate_{TF}.pkl.gz")
