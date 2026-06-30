"""DD-controlled backtest. Levers (entry timing + risk mgmt):
  1. regime filter   : skip entries when BTC is dumping / high-vol (correlated-DD source)
  2. vol-scaled size : weight_i ~ target_risk / entry_vol_i, capped (tames small-cap tail)
  3. exposure cap    : sum of open weights <= MAX_GROSS (keeps dry powder)
  4. optional stop   : protective stop at -SL (0 disables)
Portfolio: fractional-capital event sim with compounding -> equity curve, maxDD, Calmar.

usage: backtest_v2.py [H] [topq] [SL] [oofTAG] [btc_mom_min] [target_risk] [w_max] [max_gross]
"""
import sys, os, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
A = sys.argv + [""] * 12
H = int(A[1] or 48); TOPQ = float(A[2] or 0.99); SL = float(A[3] or 0)
OOFTAG = A[4] or "pars"
BTC_MOM_MIN = float(A[5]) if A[5] else -1.0     # require BTC 24h ret >= this (e.g. 0 = uptrend only)
TARGET_RISK = float(A[6]) if A[6] else 0.0      # 0 => equal weight; else vol-target per trade
W_MAX = float(A[7]) if A[7] else 0.15           # per-position weight cap
MAX_GROSS = float(A[8]) if A[8] else 1.0        # total open weight cap
FEE, SLIP = 0.0003, 0.0005
TP = 0.20
DATA = os.path.join(os.path.dirname(__file__), "..", "data")

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
oof = f"oof_pars_1h_H{H}.npy" if OOFTAG == "pars" else f"oof_1h_H{H}.npy"
p["pred"] = np.load(os.path.join(DATA, oof))
p = p[np.isfinite(p["pred"])]
thr = p["pred"].quantile(TOPQ)
sig = p[(p["pred"] >= thr) & (p["btc_mom24"] >= BTC_MOM_MIN)].copy()
print(f"=== v2 H={H} topq={TOPQ} SL={SL:.0%} btc_mom_min={BTC_MOM_MIN} "
      f"targetRisk={TARGET_RISK} w_max={W_MAX} max_gross={MAX_GROSS} ===")
print(f"signals after regime filter: {len(sig)} (thr={thr:.3f})")

# build trades (price path via klines) with entry vol for sizing
trades = []
for s, g in sig.groupby("sym"):
    df = dutil.klines(s, "1h"); fr = dutil.funding(s)
    cl, hi, lo = df["close"].values, df["high"].values, df["low"].values
    pos = {t: i for i, t in enumerate(df.index)}
    last = -1
    for ts, rv in zip(g["ts"], g["rv_s"]):
        i = pos.get(ts)
        if i is None or i <= last or i >= len(cl) - 1:
            continue
        entry = cl[i] * (1 + SLIP); tp_px = cl[i] * (1 + TP); sl_px = cl[i] * (1 - SL)
        end = min(len(cl), i + 1 + H); exit_i, exit_px, why = end - 1, cl[end - 1], "time"
        for j in range(i + 1, end):
            if SL > 0 and lo[j] <= sl_px:
                exit_i, exit_px, why = j, sl_px, "sl"; break
            if hi[j] >= tp_px:
                exit_i, exit_px, why = j, tp_px, "tp"; break
        gross = exit_px / entry - 1
        fcost = float(fr[(fr.index > ts) & (fr.index <= df.index[exit_i])].sum()) if fr is not None else 0.0
        net = gross - 2 * FEE - fcost
        vol = rv if np.isfinite(rv) and rv > 1e-4 else 0.03
        trades.append((ts, df.index[exit_i], net, why, vol))
        last = exit_i
tr = pd.DataFrame(trades, columns=["ts", "exit_ts", "net", "why", "vol"]).sort_values("ts").reset_index(drop=True)

# drawdown-throttle: when strategy equity is in drawdown beyond trigger, cut size.
DD_TRIG = float(os.environ.get("DD_TRIG", 0))     # e.g. 0.06; 0 disables
DERISK = float(os.environ.get("DERISK", 0.25))    # size multiplier while derisked
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0))   # graduated throttle target DD (smooth)
# portfolio: fractional-capital event sim with compounding
import heapq
eq = 1.0; peak = 1.0; ec = [(tr.ts.min(), 1.0)]; taken = skipped = derisk_n = 0
openh = []  # heap of (exit_ts, committed_dollars, net)
for _, row in tr.iterrows():
    while openh and openh[0][0] <= row["ts"]:        # realize exits before this entry
        xts, comm, nret = heapq.heappop(openh)
        eq += comm * nret; peak = max(peak, eq); ec.append((xts, eq))
    open_commit = sum(c for _, c, _ in openh)
    free = eq - open_commit
    w = min(TARGET_RISK / row["vol"], W_MAX) if TARGET_RISK > 0 else W_MAX
    dd_now = 1 - eq / peak
    if GRAD_CAP > 0:                                   # graduated: size shrinks with drawdown
        m = max(0.0, 1 - dd_now / GRAD_CAP)
        if m < 1:
            derisk_n += 1
        w *= m
    elif DD_TRIG > 0 and dd_now > DD_TRIG:             # hard trigger throttle
        w *= DERISK; derisk_n += 1
    commit = min(w * eq, free)
    if commit <= 1e-6 or open_commit + commit > MAX_GROSS * eq + 1e-9:
        skipped += 1; continue
    heapq.heappush(openh, (row["exit_ts"], commit, row["net"]))
    taken += 1
while openh:
    xts, comm, nret = heapq.heappop(openh)
    eq += comm * nret; ec.append((xts, eq))
ecs = pd.Series(dict(ec)).sort_index()
maxdd = (1 - ecs / ecs.cummax()).max()
yrs = (tr.exit_ts.max() - tr.ts.min()).total_seconds() / 3600 / 24 / 365
cagr = eq ** (1 / yrs) - 1
print(f"trades taken={taken} skipped={skipped}  win%={100*(tr.net>0).mean():.1f} "
      f"TP%={100*(tr.why=='tp').mean():.1f}")
print(f"final eq={eq:.2f}x  CAGR={cagr*100:+.1f}%  maxDD={maxdd*100:.1f}%  "
      f"Calmar={cagr/max(maxdd,1e-9):.2f}")
if os.environ.get("DIAG"):
    dd = 1 - ecs / ecs.cummax()
    trough = dd.idxmax(); peak = ecs[:trough].idxmax()
    # concurrency
    conc = []
    cur = []
    for _, r in tr.iterrows():
        cur = [x for x in cur if x > r["ts"]]; cur.append(r["exit_ts"]); conc.append(len(cur))
    print(f"  concurrency: mean={np.mean(conc):.1f} max={max(conc)}  "
          f"maxDD window {peak.date()} -> {trough.date()}")
    win = tr[(tr.ts >= peak) & (tr.ts <= trough)]
    print(f"  trades in DD window: {len(win)}  win%={100*(win.net>0).mean():.0f}  "
          f"avg_net={win.net.mean()*100:+.1f}%")
