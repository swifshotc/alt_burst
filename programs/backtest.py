"""Cost-net event-driven backtest of the +20% burst long strategy.

Uses leak-free walk-forward OOS scores (oof_*.npy). Rule:
  - Each bar, if a symbol's OOS score >= threshold (top-q globally) and we are
    not already in it, go LONG at close[t] (decision bar).
  - Exit on first of: TP (high touches +TP%, maker limit fill at +TP%),
    stop-loss (low touches -SL%, taker fill at -SL%), or time stop at t+H (close).
  - Costs: entry+exit fee, slippage, and realized funding over the holding window.
Portfolio: equal $ per slot, max N concurrent, no compounding within reporting
(per-trade returns aggregated + concurrency-capped equity curve).
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import dutil
warnings.filterwarnings("ignore")

TF = "1h"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 48
TOPQ = float(sys.argv[2]) if len(sys.argv) > 2 else 0.99   # enter on top (1-q) scores
TP = 0.20
SL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10     # stop-loss; set 0 to disable
FEE = 0.0003          # per side (maker-ish HL/Lighter, conservative)
SLIP = 0.0005         # entry slippage (limit chase / spread)
MAXPOS = 10           # max concurrent positions

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
OOFTAG = sys.argv[4] if len(sys.argv) > 4 else ""   # "pars" -> use parsimonious oof
meta = pd.read_pickle(os.path.join(DATA, f"meta_{TF}_H{H}.pkl.gz")).reset_index(drop=True)
oof_name = f"oof_pars_{TF}_H{H}.npy" if OOFTAG == "pars" else f"oof_{TF}_H{H}.npy"
meta["pred"] = np.load(os.path.join(DATA, oof_name))
meta = meta[np.isfinite(meta["pred"])].copy()
thr = meta["pred"].quantile(TOPQ)
sig = meta[meta["pred"] >= thr].copy()
print(f"=== backtest H={H} TP={TP:.0%} SL={SL:.0%} topq={TOPQ} thr={thr:.3f} "
      f"signals={len(sig)} ===")

# build per-trade outcomes
trades = []
for s, g in sig.groupby("sym"):
    df = dutil.klines(s, TF)
    fr = dutil.funding(s)
    idx = df.index
    pos = {t: i for i, t in enumerate(idx)}
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    last_exit_i = -1
    for ts in g.sort_values("ts")["ts"]:
        i = pos.get(ts)
        if i is None or i <= last_exit_i or i >= len(cl) - 1:
            continue
        entry = cl[i] * (1 + SLIP)
        tp_px, sl_px = cl[i] * (1 + TP), cl[i] * (1 - SL)
        end = min(len(cl), i + 1 + H)
        exit_i, exit_px, reason = end - 1, cl[end - 1], "time"
        for j in range(i + 1, end):
            if SL > 0 and lo[j] <= sl_px:
                exit_i, exit_px, reason = j, sl_px, "sl"; break
            if hi[j] >= tp_px:
                exit_i, exit_px, reason = j, tp_px, "tp"; break
        gross = exit_px / entry - 1.0
        # funding over holding window (long pays positive funding)
        fcost = 0.0
        if fr is not None:
            w = fr[(fr.index > ts) & (fr.index <= idx[exit_i])]
            fcost = float(w.sum())
        net = gross - 2 * FEE - fcost
        trades.append(dict(sym=s, ts=ts, exit_ts=idx[exit_i], hold_h=exit_i - i,
                           gross=gross, net=net, reason=reason, fcost=fcost))
        last_exit_i = exit_i

tr = pd.DataFrame(trades).sort_values("ts").reset_index(drop=True)
n = len(tr)
print(f"\ntrades={n}  win%={100*(tr.net>0).mean():.1f}  "
      f"TP-hit%={100*(tr.reason=='tp').mean():.1f}  SL%={100*(tr.reason=='sl').mean():.1f}  "
      f"time%={100*(tr.reason=='time').mean():.1f}")
print(f"avg NET/trade={tr.net.mean()*100:+.2f}%  median={tr.net.median()*100:+.2f}%  "
      f"avg gross={tr.gross.mean()*100:+.2f}%  avg hold={tr.hold_h.mean():.1f}h  "
      f"avg fundingcost={tr.fcost.mean()*100:.3f}%")
# per-trade Sharpe-like
print(f"net std={tr.net.std()*100:.2f}%  net Sharpe(per-trade)={tr.net.mean()/tr.net.std():.3f}  "
      f"sum net (1u/trade)={tr.net.sum()*100:+.1f}%")

# concurrency-capped portfolio equity (equal weight, MAXPOS slots, compounding)
events = []
for _, t in tr.iterrows():
    events.append((t.ts, "open", t.net))
    events.append((t.exit_ts, "close", t.net))
eq = 1.0
open_slots = []
taken = 0
skipped = 0
# simple sequential: walk trades by entry; allow if free slot
slot_free_at = []  # list of exit timestamps of open positions
realized = []
for _, t in tr.iterrows():
    slot_free_at = [x for x in slot_free_at if x > t.ts]
    if len(slot_free_at) >= MAXPOS:
        skipped += 1; continue
    slot_free_at.append(t.exit_ts)
    realized.append((t.exit_ts, t.net))
    taken += 1
realized.sort()
ec = [1.0]
for _, nret in realized:
    eq *= (1 + nret / MAXPOS); ec.append(eq)
ec = np.array(ec)
maxdd = (1 - ec / np.maximum.accumulate(ec)).max()
yrs = (tr.ts.max() - tr.ts.min()).total_seconds() / 3600 / 24 / 365
print(f"\nportfolio (MAXPOS={MAXPOS}, compound): taken={taken} skipped={skipped}  "
      f"final equity={eq:.2f}x over {yrs:.2f}y  CAGR={(eq**(1/yrs)-1)*100:+.1f}%  maxDD={maxdd*100:.1f}%")
print(f"net per-trade pctiles: p05={tr.net.quantile(.05)*100:+.1f}% p25={tr.net.quantile(.25)*100:+.1f}% "
      f"p50={tr.net.quantile(.5)*100:+.1f}% p95={tr.net.quantile(.95)*100:+.1f}% worst={tr.net.min()*100:+.1f}%")
tr["year"] = tr["ts"].dt.year
yb = tr.groupby("year").agg(n=("net", "size"), avg_net=("net", "mean"),
                            win=("net", lambda x: (x > 0).mean()),
                            tp=("reason", lambda x: (x == "tp").mean()))
yb["avg_net"] *= 100; yb["win"] *= 100; yb["tp"] *= 100
print("\nper-year robustness:")
print(yb.to_string(float_format=lambda v: f"{v:.1f}"))
tr.to_pickle(os.path.join(DATA, f"trades_H{H}_q{TOPQ}.pkl.gz"))
