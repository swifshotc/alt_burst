"""Does microstructure (5min OI + taker buy/sell flow) improve ENTRY/EXIT TIMING
for better GROSS PNL? (Lighter execution, fees~0, small size -> ignore slippage.)

Event set = base trades (signal-anchored, deadline t+48h). Price path on 15m
(covers 2023+, matches metrics history). Metrics from Binance 5min dump.
All rules causal. Paired comparison vs price-only champions from timing_bt.

EXIT rules (entry=market@close):
  tp20 / trail2005 / timestop                 (price-only baselines)
  oi_roll(d)   : exit when OI falls >d from its since-entry peak (unwind)
  flow_rev(k)  : exit when taker buy/sell ratio < k (net selling pressure)
  trail+oi     : price trail OR oi-rollover, whichever first
ENTRY rules (exit=trail2005):
  market / breakout1                          (baselines)
  bo_oiconf    : breakout, but only if OI rising over last 6h (else fallback)
  bo_flowconf  : breakout, but only if taker buy/sell>1 at trigger
"""
import os, glob, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MET = os.path.join(DATA, "micro", "metrics")
BMAP = lambda s: s + "USDT"
H = 48
tr = pd.read_pickle(glob.glob("/tmp/claude-*/**/base_trades.pkl", recursive=True)[0])
tr = tr[tr["ts"] >= pd.Timestamp("2023-03-01", tz="UTC")].reset_index(drop=True)

B15, MET_S = {}, {}
for s in tr["sym"].unique():
    try:
        d = dutil.klines(s, "15m"); B15[s] = d if len(d) > 100 else None
    except Exception:
        B15[s] = None
    fs = [f for f in sorted(glob.glob(os.path.join(MET, f"{BMAP(s)}-*.csv"))) if os.path.getsize(f) > 0]
    if fs:
        m = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        m["t"] = pd.to_datetime(m["create_time"], utc=True)
        m = m.sort_values("t").drop_duplicates("t").set_index("t")
        MET_S[s] = pd.DataFrame({"oi": m["sum_open_interest_value"].astype(float),
                                 "taker": m["sum_taker_long_short_vol_ratio"].astype(float)})
    else:
        MET_S[s] = None

def met_at(sym, ts0, ts1):
    m = MET_S.get(sym)
    if m is None:
        return None
    s = m[(m.index >= ts0) & (m.index <= ts1)]
    return s if len(s) >= 3 else None

def exit_price(seg, ets, epx, mode, **kw):
    dead = seg.index[-1]
    last = float(seg["close"].iloc[-1]); xts, xpx = dead, last
    if mode in ("tp20",):
        hit = seg[seg["high"] >= epx * 1.20]
        if len(hit): return 0.20, hit.index[0]
        return last / epx - 1, dead
    if mode == "timestop":
        return last / epx - 1, dead
    if mode == "trail":
        arm, trl = kw["arm"], kw["trl"]; peak = epx; armed = False
        for ts, r in seg.iterrows():
            if armed and float(r["low"]) <= peak * (1 - trl):
                return peak * (1 - trl) / epx - 1, ts
            peak = max(peak, float(r["high"]))
            if not armed and peak >= epx * (1 + arm): armed = True
        return last / epx - 1, dead
    if mode in ("oi_roll", "flow_rev", "trail_oi"):
        m = kw["met"]; peak = epx; armed = False
        oipeak = None
        for ts, r in seg.iterrows():
            hi, lo = float(r["high"]), float(r["low"])
            # price trailing component (for trail_oi)
            if mode == "trail_oi":
                if armed and lo <= peak * (1 - kw["trl"]):
                    return peak * (1 - kw["trl"]) / epx - 1, ts
                peak = max(peak, hi)
                if not armed and peak >= epx * (1 + kw["arm"]): armed = True
            # microstructure trigger at this 15m bar (use metrics up to ts)
            mm = m[m.index <= ts]
            if len(mm) < 2: continue
            if mode in ("oi_roll", "trail_oi"):
                oipeak = mm["oi"].cummax().iloc[-1]
                if oipeak > 0 and mm["oi"].iloc[-1] <= oipeak * (1 - kw["d"]):
                    # only act after some arming gain to avoid early chop? exit at close
                    return float(r["close"]) / epx - 1, ts
            if mode == "flow_rev":
                if mm["taker"].iloc[-3:].mean() < kw["k"]:
                    return float(r["close"]) / epx - 1, ts
        return last / epx - 1, dead
    raise ValueError(mode)

def entry_px(bars, t, p0, rule, met):
    if rule == "market":
        return t, p0, False
    win = bars[(bars.index > t) & (bars.index <= t + pd.Timedelta(hours=3))]
    if len(win) == 0:
        return t, p0, False
    lvl = p0 * 1.01
    hit = win[win["high"] >= lvl]
    if rule == "breakout":
        if len(hit): return hit.index[0], lvl, False
        return win.index[-1], float(win["open"].iloc[-1]), True
    if rule in ("bo_oiconf", "bo_flowconf"):
        if len(hit):
            ts = hit.index[0]
            if met is not None:
                mm = met[met.index <= ts]
                if rule == "bo_oiconf" and len(mm) >= 7:
                    if mm["oi"].iloc[-1] > mm["oi"].iloc[-7]:   # OI rising 6h
                        return ts, lvl, False
                if rule == "bo_flowconf" and len(mm) >= 1:
                    if mm["taker"].iloc[-1] > 1.0:
                        return ts, lvl, False
            else:
                return ts, lvl, False
        return win.index[-1], float(win["open"].iloc[-1]), True
    raise ValueError(rule)

def evalr(entry_rule, exit_mode, xkw, label, need_met=False):
    rets, holds = [], []; n_met = 0
    for _, r in tr.iterrows():
        sym, t = r["sym"], r["ts"]; dead = t + pd.Timedelta(hours=H)
        bars = B15.get(sym)
        if bars is None: continue
        fwd = bars[bars.index >= t]
        if len(fwd) < 3: continue
        p0 = float(fwd["open"].iloc[0])
        met = met_at(sym, t - pd.Timedelta(hours=30), dead)
        if need_met and met is None: continue
        ets, epx, _ = entry_px(bars, t, p0, entry_rule, met)
        seg = bars[(bars.index >= ets) & (bars.index <= dead)]
        if len(seg) == 0: continue
        kw = dict(xkw)
        if exit_mode in ("oi_roll", "flow_rev", "trail_oi"):
            if met is None: continue
            kw["met"] = met
        ret, xts = exit_price(seg, ets, epx, exit_mode, **kw)
        rets.append(ret); holds.append((xts - ets).total_seconds() / 3600); n_met += 1
    rets = np.array(rets)
    print(f"{label:30s} n={len(rets):4d} mean={rets.mean()*100:+6.2f}% med={np.median(rets)*100:+6.2f}% "
          f"win={np.mean(rets>0)*100:4.1f}% hold={np.mean(holds):4.1f}h")
    return rets

print(f"events 2023-03+={len(tr)}  (metrics coverage varies; micro rules eval on covered subset)\n")
print("== EXIT timing (entry=market@close), GROSS ==")
evalr("market", "tp20", {}, "TP+20% (baseline)")
evalr("market", "trail", {"arm": 0.20, "trl": 0.05}, "trail+20%/5% (baseline)")
evalr("market", "timestop", {}, "pure timestop (baseline)")
for d in [0.05, 0.10, 0.15]:
    evalr("market", "oi_roll", {"d": d}, f"OI-rollover -{d*100:.0f}%", need_met=True)
for k in [0.8, 1.0]:
    evalr("market", "flow_rev", {"k": k}, f"flow-reversal <{k}", need_met=True)
for d in [0.10, 0.15]:
    evalr("market", "trail_oi", {"arm": 0.20, "trl": 0.05, "d": d}, f"trail+20/5 OR OI-roll-{d*100:.0f}%", need_met=True)

print("\n== ENTRY timing (exit=trail+20%/5%), GROSS ==")
evalr("market", "trail", {"arm": 0.20, "trl": 0.05}, "market (baseline)")
evalr("breakout", "trail", {"arm": 0.20, "trl": 0.05}, "breakout+1% (baseline)")
evalr("bo_oiconf", "trail", {"arm": 0.20, "trl": 0.05}, "breakout+OI-rising-conf", need_met=True)
evalr("bo_flowconf", "trail", {"arm": 0.20, "trl": 0.05}, "breakout+taker-buy-conf", need_met=True)
# fair baseline on same metrics-covered subset
evalr("breakout", "trail", {"arm": 0.20, "trl": 0.05}, "breakout (met-subset)", need_met=True)
