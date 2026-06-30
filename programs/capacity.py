"""Per-symbol slippage & capacity analysis.

Replaces flat 5bps with a liquidity-aware cost model per coin:
  one-side cost = half_spread_i + IMPACT*sqrt(participation)
  half_spread_i = clip(5bps * sqrt(1e6/ADV_i), 5bps, 200bps)   (illiquid => wider)
  participation = trade_notional / ADV_i ,  trade_notional = W_MAX * AUM
ADV_i = median hourly quote turnover (USD, Bybit data, ~90d).
Sweeps AUM to find the capacity at which slippage eats the edge. Optional
liquidity filter drops trades whose participation exceeds MAXPART.

usage: capacity.py [AUM_list_csv]   env: GRAD_CAP, W_MAX, MAX_GROSS, MAXPART, IMPACT
"""
import sys, os, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
H, TOPQ = 48, 0.99
W_MAX = float(os.environ.get("W_MAX", 0.06)); MAX_GROSS = float(os.environ.get("MAX_GROSS", 0.6))
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
MAXPART = float(os.environ.get("MAXPART", 0))     # drop trades with participation>this (0=off)
IMPACT = float(os.environ.get("IMPACT", 0.10))
FEE = 0.0003; TP = 0.20
AUMS = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else
        ["5e4", "2.5e5", "1e6", "5e6", "2e7"])]
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, f"oof_pars_1h_H{H}.npy"))
p = p[np.isfinite(p["pred"])]
sig = p[p["pred"] >= p["pred"].quantile(TOPQ)][["ts", "sym"]].copy().sort_values("ts")

# build base trades (gross return, exit ts) once
trades = []
for s, g in sig.groupby("sym"):
    df = dutil.klines(s, "1h"); fr = dutil.funding(s)
    cl, hi = df["close"].values, df["high"].values
    posmap = {t: i for i, t in enumerate(df.index)}
    last = -1
    for ts in g["ts"]:
        i = posmap.get(ts)
        if i is None or i <= last or i >= len(cl) - 1:
            continue
        tp_px = cl[i] * (1 + TP); end = min(len(cl), i + 1 + H)
        exit_i, exit_px = end - 1, cl[end - 1]
        for j in range(i + 1, end):
            if hi[j] >= tp_px:
                exit_i, exit_px = j, tp_px; break
        gross = exit_px / cl[i] - 1
        fc = float(fr[(fr.index > ts) & (fr.index <= df.index[exit_i])].sum()) if fr is not None else 0.0
        trades.append((s, ts, df.index[exit_i], gross, fc, adv.get(s, 1e3)))
        last = exit_i
tr0 = pd.DataFrame(trades, columns=["sym", "ts", "exit_ts", "gross", "fc", "adv"]).sort_values("ts").reset_index(drop=True)
print(f"=== capacity (W_MAX={W_MAX} GRAD_CAP={GRAD_CAP} IMPACT={IMPACT} MAXPART={MAXPART}) "
      f"base trades={len(tr0)} ===")


def cost_oneside(notional, advv):
    hs = np.clip(0.0005 * np.sqrt(1e6 / max(advv, 1.0)), 0.0005, 0.02)
    part = notional / max(advv, 1.0)
    return hs + IMPACT * np.sqrt(part), part


def sim(aum):
    import heapq
    tr = tr0.copy()
    notional = W_MAX * aum
    cs = tr["adv"].apply(lambda a: cost_oneside(notional, a))
    tr["slip"] = [c[0] for c in cs]; tr["part"] = [c[1] for c in cs]
    if MAXPART > 0:
        tr = tr[tr["part"] <= MAXPART].copy()
    tr["net"] = tr["gross"] - 2 * tr["slip"] - 2 * FEE - tr["fc"]
    eq = peak = 1.0; openh = []; taken = 0
    for _, r in tr.iterrows():
        while openh and openh[0][0] <= r["ts"]:
            xts, comm, nr = heapq.heappop(openh); eq += comm * nr; peak = max(peak, eq)
        oc = sum(c for _, c, _ in openh); free = eq - oc
        w = W_MAX * (max(0.0, 1 - (1 - eq / peak) / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
        commit = min(w * eq, free)
        if commit <= 1e-6 or oc + commit > MAX_GROSS * eq + 1e-9:
            continue
        heapq.heappush(openh, (r["exit_ts"], commit, r["net"])); taken += 1
    while openh:
        xts, comm, nr = heapq.heappop(openh); eq += comm * nr
    yrs = (tr0["exit_ts"].max() - tr0["ts"].min()).total_seconds() / 3600 / 24 / 365
    return eq ** (1 / yrs) - 1, tr["net"].mean(), tr["slip"].mean(), taken, len(tr)


print(f"{'AUM':>10s} {'CAGR':>8s} {'avgNet':>8s} {'avgSlip':>8s} {'taken':>7s} {'tradable':>8s}")
for aum in AUMS:
    cagr, an, sl, tk, ntr = sim(aum)
    print(f"{aum:10.0f} {cagr*100:+7.1f}% {an*100:+7.2f}% {sl*100:7.2f}% {tk:7d} {ntr:8d}")
