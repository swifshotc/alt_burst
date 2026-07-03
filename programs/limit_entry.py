"""Limit-vs-market ENTRY for the live 15m model.
For each fired trade (15m top-1%, per-sym non-overlap):
  C = signal bar close (decision price). Market baseline: entry at next 15m open.
  Limit policy: rest a buy at C; filled if a later 15m low <= C*(1-eps) within
  window W (or immediately at open if open<=C). If unfilled at W: skip / chase(market).
Outcome: TP+20% touch / 48h time-stop (matches live config), GROSS, minus a
per-symbol half-spread cost charged on TAKER fills only (Lighter fee=0).
Reports: touch probability & depth, per-policy econ, filled-vs-missed split.
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TP, DLH = 0.20, 48
EPS = 1e-4

p = pd.read_pickle(os.path.join(DATA, "panel_15m_H96.pkl.gz"))[["ts", "sym"]].assign(
    pred=np.load(os.path.join(DATA, "oof_pars_15m_H96.npy")))
p = p[np.isfinite(p["pred"])]
sig = p[p["pred"] >= p["pred"].quantile(0.99)].sort_values("ts")
adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]
KL = {s: dutil.klines(s, "15m") for s in sig["sym"].unique()}
HS = {s: float(np.clip(0.0005 * np.sqrt(1e6 / max(adv.get(s, 1e3), 1.0)), 0.0005, 0.02))
      for s in sig["sym"].unique()}

# collapse to non-overlapping trades
trades = []
last_exit = {}
for r in sig.itertuples(index=False):
    if last_exit.get(r.sym) is not None and r.ts < last_exit[r.sym]:
        continue
    d = KL[r.sym]
    try:
        i = d.index.get_loc(r.ts)
    except KeyError:
        continue
    n = DLH * 4
    if i + 1 + n > len(d):
        continue
    C = float(d["close"].iloc[i])
    seg = d.iloc[i + 1: i + 1 + n]
    trades.append((r.sym, r.ts, C, seg))
    last_exit[r.sym] = r.ts + pd.Timedelta(hours=DLH)  # provisional; refined below not needed for stats
print(f"trades={len(trades)}", flush=True)


def outcome(entry, seg, start_k=0):
    """TP touch / timestop from entry price, using seg bars from index start_k."""
    s2 = seg.iloc[start_k:]
    lvl = entry * (1 + TP)
    hit = s2[s2["high"] >= lvl]
    if len(hit):
        return TP, (s2.index.get_loc(hit.index[0]) + start_k + 1) * 0.25
    return float(s2["close"].iloc[-1]) / entry - 1, DLH


rows = []
for sym, ts, C, seg in trades:
    hs = HS[sym]
    o1 = float(seg["open"].iloc[0])
    mkt_entry = o1 * (1 + hs)                      # taker at next open
    r_mkt, h_mkt = outcome(mkt_entry, seg)
    row = dict(sym=sym, ts=ts, C=C, o1=o1, hs=hs, r_mkt=r_mkt,
               touch1=float(seg["low"].iloc[0]) <= C * (1 - EPS),
               depth1=(C - float(seg["low"].iloc[0])) / C)
    for W, wb in [("15m", 1), ("1h", 4), ("3h", 12), ("12h", 48)]:
        win = seg.iloc[:wb]
        filled_k = None
        if o1 <= C:                                # marketable at open
            filled_k, fill_px = 0, o1
        else:
            hitw = win[win["low"] <= C * (1 - EPS)]
            if len(hitw):
                filled_k, fill_px = win.index.get_loc(hitw.index[0]), C
        if filled_k is not None:
            r_lim, _ = outcome(fill_px, seg, start_k=filled_k)  # maker: no spread
            row[f"fill_{W}"] = 1
            row[f"r_lim_{W}"] = r_lim
            row[f"r_chase_{W}"] = r_lim
        else:
            row[f"fill_{W}"] = 0
            row[f"r_lim_{W}"] = np.nan             # skip policy: no trade
            ok = float(win["open"].iloc[-1]) if len(win) else o1
            chase_entry = float(seg["open"].iloc[min(wb, len(seg) - 1)]) * (1 + hs)
            r_ch, _ = outcome(chase_entry, seg, start_k=min(wb, len(seg) - 1))
            row[f"r_chase_{W}"] = r_ch
    rows.append(row)
t = pd.DataFrame(rows)

print(f"\n== next-bar touch probability (long limit @ close C) ==")
print(f"P(next 15m low <= C) = {t.touch1.mean():.3f}")
print("depth of next-bar low below C (all trades): "
      f"median={t.depth1.median()*100:+.2f}% p25={t.depth1.quantile(.25)*100:+.2f}% p75={t.depth1.quantile(.75)*100:+.2f}%")
print(f"half-spread cost model: median={t.hs.median()*100:.2f}% mean={t.hs.mean()*100:.2f}%")

print(f"\n== policy economics (net of taker half-spread; maker=0; Lighter fee=0) ==")
print(f"market@open baseline: mean={t.r_mkt.mean()*100:+.2f}% win={(t.r_mkt>0).mean():.3f} n={len(t)}")
for W in ["15m", "1h", "3h", "12h"]:
    f = t[f"fill_{W}"] == 1
    lim = t.loc[f, f"r_lim_{W}"]
    print(f"\nlimit@C window={W}: fillRate={f.mean():.3f}")
    print(f"  SKIP-if-unfilled : mean={lim.mean()*100:+.2f}% win={(lim>0).mean():.3f} n={f.sum()} "
          f"(per-signal mean incl skips={np.nansum(lim)/len(t)*100:+.3f}%)")
    ch = t[f"r_chase_{W}"]
    print(f"  CHASE-at-W-end   : mean={ch.mean()*100:+.2f}% win={(ch>0).mean():.3f}")
    print(f"  filled subset  : market-entry outcome ={t.loc[f,'r_mkt'].mean()*100:+.2f}%")
    print(f"  MISSED subset  : market-entry outcome ={t.loc[~f,'r_mkt'].mean()*100:+.2f}% n={(~f).sum()}  <- adverse selection")
