"""Part 1: build the fired-trade table for loser analysis / meta-labeling.
Signals = H24 parsimonious top-1%. Event sim per-symbol non-overlap,
TP+30% intrabar / close at t+48h (matches recommended config, gross).
Attaches panel features at fire time + extras (year, ADV, BTC regime).
Saves data/meta_trades_H24.pkl.gz
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TP, DL = 0.30, 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
EXTRA = ["oi_roc_24", "oi_z", "fr", "fr_z", "flw_ofi24", "flw_imb24",
         "btc_rv", "btc_mom24", "rel_str24", "dd_from_hi168", "mkt_na"]

p = pd.read_pickle(os.path.join(DATA, "panel_1h_H24.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, "oof_pars_1h_H24.npy"))
p = p[np.isfinite(p["pred"])]
thr = p["pred"].quantile(0.99)
p["mkt_na"] = 0.0
cols = ["ts", "sym", "pred"] + PARS + [c for c in EXTRA if c in p.columns]
sig = p.loc[p["pred"] >= thr, cols].sort_values("ts")
print(f"signals={len(sig)}", flush=True)

adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]
KL = {s: dutil.klines(s, "1h") for s in sig["sym"].unique()}

rows = []
last_exit = {}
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
    hi = d["high"].iloc[i + 1:i + 1 + DL].values
    lo = d["low"].iloc[i + 1:i + 1 + DL].values
    cl = d["close"].iloc[i + 1:i + 1 + DL].values
    if len(cl) < DL:
        continue
    lvl = entry * (1 + TP)
    hit = np.argmax(hi >= lvl) if (hi >= lvl).any() else -1
    ret, hold = (TP, hit + 1) if hit >= 0 else (cl[-1] / entry - 1, DL)
    mae = lo.min() / entry - 1
    last_exit[r.sym] = ts + pd.Timedelta(hours=int(hold))
    row = r._asdict()
    row.update(ret=ret, hold=hold, mae=mae, win=int(ret > 0), tp_hit=int(hit >= 0),
               year=ts.year, adv=adv.get(r.sym, np.nan))
    rows.append(row)
t = pd.DataFrame(rows)
t.to_pickle(os.path.join(DATA, "meta_trades_H24.pkl.gz"))
print(f"trades={len(t)} win={t.win.mean():.3f} tpHit={t.tp_hit.mean():.3f} mean={t.ret.mean()*100:+.2f}%")
print(t.groupby("year")[["win", "ret"]].agg({"win": "mean", "ret": ["mean", "count"]}))
