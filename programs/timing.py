"""Entry & exit TIMING research (separate from signal quality).

Question: the hourly model fires at hour t. The base strategy enters at the
hourly close p0 and exits at TP+20% or a 48h time-stop. Can we improve realized
PNL by using finer (5m) structure to time the ENTRY (limit-dip / breakout
confirm) and the EXIT (trailing / higher TP / time-stop length)?

Events = the backtested firing trades (trades_H48_q0.99). 5m klines exist only
from 2024-06, so we restrict to that era (a less-pumpy regime => conservative).
All fills are causal & intrabar-conservative. Lighter fees=0 => report gross.
Slippage handled separately (capacity.py); here we isolate TIMING.
"""
import os, numpy as np, pandas as pd, dutil
D = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48
tr = pd.read_pickle(os.path.join(D, "trades_H48_q0.99.pkl.gz"))
tr = tr[tr["ts"] >= pd.Timestamp("2024-06-15", tz="UTC")].reset_index(drop=True)

# preload 5m bars per symbol once
B = {}
for s in tr["sym"].unique():
    try:
        d = dutil.klines(s, "5m")
        B[s] = d if len(d) > 100 else None
    except Exception:
        B[s] = None

def slc(sym, t0, t1):
    d = B.get(sym)
    if d is None:
        return None
    s = d[(d.index >= t0) & (d.index <= t1)]
    return s if len(s) >= 2 else None

def p0_of(sym, t):
    d = B.get(sym)
    sub = d[d.index >= t]
    if len(sub) == 0:
        return None
    return float(sub["open"].iloc[0])

def run_exit(bars, te, pe, t_stop, mode, **kw):
    """given filled entry (te,pe), return gross ret and hold hours."""
    fwd = bars[(bars.index >= te) & (bars.index <= t_stop)]
    if len(fwd) == 0:
        return 0.0, 0.0
    last = float(fwd["close"].iloc[-1])
    holdh = (fwd.index[-1] - te).total_seconds() / 3600
    if mode == "tp":
        lvl = pe * (1 + kw["g"])
        hit = fwd[fwd["high"] >= lvl]
        if len(hit):
            return kw["g"], (hit.index[0] - te).total_seconds() / 3600
        return last / pe - 1, holdh
    if mode == "timestop":
        return last / pe - 1, holdh
    if mode == "trail":
        arm, trl, cap = kw["arm"], kw["trl"], kw.get("cap", 99)
        peak = pe; armed = False
        for ts, row in fwd.iterrows():
            hi, lo = float(row["high"]), float(row["low"])
            # cap (hard TP) check first only if not armed-conservative: check stop first
            if armed:
                stop = peak * (1 - trl)
                if lo <= stop:
                    return stop / pe - 1, (ts - te).total_seconds() / 3600
            if hi >= pe * (1 + cap):
                return cap, (ts - te).total_seconds() / 3600
            if hi > peak:
                peak = hi
            if not armed and peak >= pe * (1 + arm):
                armed = True
        return last / pe - 1, holdh
    raise ValueError

def entry(bars, t, p0, rule, **kw):
    """return (te, pe, miss) or None. miss=True if limit/breakout not met -> fallback market."""
    if rule == "market":
        return t, p0, False
    W = kw["W"]
    win = bars[(bars.index > t) & (bars.index <= t + pd.Timedelta(hours=W))]
    if len(win) == 0:
        return t, p0, False
    if rule == "dip":
        lvl = p0 * (1 - kw["k"])
        hit = win[win["low"] <= lvl]
        if len(hit):
            return hit.index[0], lvl, False
        # fallback: market at end of window
        return win.index[-1], float(win["open"].iloc[-1]), True
    if rule == "breakout":
        lvl = p0 * (1 + kw["c"])
        hit = win[win["high"] >= lvl]
        if len(hit):
            return hit.index[0], lvl, False
        return win.index[-1], float(win["open"].iloc[-1]), True
    if rule == "oracle_dip":  # upper bound: enter at the min low within W (look-ahead!)
        i = win["low"].idxmin()
        return i, float(win.loc[i, "low"]), False

def evalrule(entry_rule, ekw, exit_mode, xkw, label, hstop=H):
    rets, holds, hits, misses = [], [], [], 0
    for _, r in tr.iterrows():
        sym, t = r["sym"], r["ts"]
        t_stop = t + pd.Timedelta(hours=hstop)
        bars = slc(sym, t, t_stop + pd.Timedelta(hours=ekw.get("W", 0)))
        if bars is None:
            continue
        p0 = p0_of(sym, t)
        if p0 is None:
            continue
        e = entry(bars, t, p0, entry_rule, **ekw)
        if e is None:
            continue
        te, pe, miss = e
        misses += int(miss)
        ret, hold = run_exit(bars, te, pe, t_stop, exit_mode, **xkw)
        rets.append(ret); holds.append(hold); hits.append(ret >= xkw.get("g", 0.20) - 1e-6 if exit_mode == "tp" else 0)
    rets = np.array(rets); holds = np.array(holds)
    n = len(rets)
    # capital efficiency: return per slot-hour annualized (fixed concurrent slots)
    rph = rets.mean() / max(holds.mean(), 1e-9)          # mean ret per hour held
    ann = rph * 24 * 365 * 100                            # naive annualized %/slot
    print(f"{label:38s} n={n:4d} mean={rets.mean()*100:+6.2f}% med={np.median(rets)*100:+6.2f}% "
          f"win={np.mean(rets>0)*100:4.1f}% hold={np.mean(holds):4.1f}h capEff={ann:+7.0f}%/slot/yr miss={misses/max(n,1)*100:4.0f}%")
    return rets

print(f"events in 5m era: {len(tr)}  (entry-timing rules use BASELINE exit TP+20%/48h)\n")
print("== ENTRY timing (exit = TP+20% / 48h time-stop) ==")
base = evalrule("market", {}, "tp", {"g": 0.20}, "market@close  (BASELINE)")
for k in [0.005, 0.01, 0.02, 0.03, 0.05]:
    for W in [3, 6, 12, 24]:
        evalrule("dip", {"k": k, "W": W}, "tp", {"g": 0.20}, f"dip -{k*100:.1f}% / {W}h")
for c in [0.005, 0.01, 0.02]:
    for W in [3, 6, 12]:
        evalrule("breakout", {"c": c, "W": W}, "tp", {"g": 0.20}, f"breakout +{c*100:.1f}% / {W}h")
evalrule("oracle_dip", {"W": 12}, "tp", {"g": 0.20}, "ORACLE perfect dip /12h (UB)")

print("\n== EXIT timing (entry = market@close BASELINE) ==")
evalrule("market", {}, "tp", {"g": 0.20}, "TP+20% / 48h (BASELINE)")
for g in [0.10, 0.15, 0.25, 0.30, 0.40, 0.50]:
    evalrule("market", {}, "tp", {"g": g}, f"TP+{g*100:.0f}% / 48h")
evalrule("market", {}, "timestop", {}, "pure time-stop 48h (no TP)")
for arm, trl in [(0.05, 0.05), (0.05, 0.10), (0.10, 0.05), (0.10, 0.10), (0.20, 0.10), (0.20, 0.05)]:
    evalrule("market", {}, "trail", {"arm": arm, "trl": trl}, f"trail arm+{arm*100:.0f}% gap{trl*100:.0f}%")

print("\n== TIME-STOP length (entry=market, exit=TP+20% else time-stop) ==")
for hs in [12, 24, 36, 48, 72, 96]:
    evalrule("market", {}, "tp", {"g": 0.20}, f"TP+20% / {hs}h stop", hstop=hs)

print("\n== BEST COMBOS (breakout entry x exit variants) ==")
EB = ("breakout", {"c": 0.01, "W": 3})
evalrule(*EB, "tp", {"g": 0.20}, "breakout+1%/3h  +  TP+20%")
evalrule(*EB, "trail", {"arm": 0.20, "trl": 0.05}, "breakout+1%/3h  +  trail+20%/5%")
evalrule(*EB, "trail", {"arm": 0.10, "trl": 0.05}, "breakout+1%/3h  +  trail+10%/5%")
evalrule(*EB, "tp", {"g": 0.10}, "breakout+1%/3h  +  TP+10%")
evalrule(*EB, "tp", {"g": 0.20}, "breakout+1%/3h + TP20 /72h", hstop=72)
evalrule(*EB, "timestop", {}, "breakout+1%/3h + pure timestop 48h")
