"""H-E: ALTERNATIVE TARGET grid. Question: is +20%/48h the right target for PNL?
Uses existing champion OOF score (oof_pars_1h_H48) as the selector, then
evaluates EVENT-LEVEL economics for a grid of (TP, horizon) exits on top-q picks:
enter close t, exit at TP hit (intrabar high) or close at t+H. Gross (Lighter fee~0).
Metric: mean net/trade, win rate, hold, and PNL-per-slot-per-year (annualized
per-slot compounding proxy) = the turnover-aware number.
Non-overlapping per-symbol trades (cooldown = actual hold).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")

p = pd.read_pickle(os.path.join(DATA, "panel_1h_H48.pkl.gz")).sort_values("ts").reset_index(drop=True)
oof = np.load(os.path.join(DATA, "oof_pars_1h_H48.npy"))
p["score"] = oof
p = p[np.isfinite(p["score"])]
print(f"scored rows={len(p)}", flush=True)

KL = {s: dutil.klines(s, "1h") for s in p["sym"].unique()}

TOPQ = 0.99
thr = p["score"].quantile(TOPQ)
sig = p[p["score"] >= thr][["sym", "ts", "score"]].sort_values("ts")
print(f"signals={len(sig)}", flush=True)


def simulate(tp, H):
    rows = []
    last_exit = {}
    for sym, ts in zip(sig["sym"].tolist(), sig["ts"].tolist()):
        if last_exit.get(sym) is not None and ts < last_exit[sym]:
            continue
        df = KL[sym]
        try:
            i = df.index.get_loc(ts)
        except KeyError:
            continue
        entry = df["close"].iloc[i]
        hi = df["high"].iloc[i + 1: i + 1 + H].values
        cl = df["close"].iloc[i + 1: i + 1 + H].values
        if len(cl) < H:
            continue
        lvl = entry * (1 + tp)
        hit = np.argmax(hi >= lvl) if (hi >= lvl).any() else -1
        if hit >= 0:
            ret, hold = tp, hit + 1
        else:
            ret, hold = cl[-1] / entry - 1, H
        last_exit[sym] = ts + pd.Timedelta(hours=int(hold))
        rows.append((ret, hold))
    r = pd.DataFrame(rows, columns=["ret", "hold"])
    # per-slot compounding: log-growth per trade / hold-years
    g = np.log1p(r["ret"].clip(lower=-0.95))
    slot_cagr = np.expm1(g.sum() / (r["hold"].sum() / (24 * 365)))
    return dict(tp=tp, H=H, n=len(r), win=(r.ret > 0).mean(), tp_hit=(r.ret >= tp - 1e-9).mean(),
                mean=r.ret.mean(), med=r.ret.median(), hold=r.hold.mean(), slot_cagr=slot_cagr)


res = []
for tp in (0.05, 0.10, 0.20, 0.30, 0.50):
    for H in (12, 24, 48, 96, 168):
        res.append(simulate(tp, H))
        r = res[-1]
        print(f"TP{int(tp*100):3d}% H{H:3d} n={r['n']:4d} win={r['win']:.2f} tpHit={r['tp_hit']:.2f} "
              f"mean={r['mean']*100:+.2f}% med={r['med']*100:+.2f}% hold={r['hold']:5.1f}h "
              f"slotCAGR={r['slot_cagr']*100:+.0f}%", flush=True)
pd.DataFrame(res).to_pickle(os.path.join(DATA, "target_grid.pkl.gz"))
