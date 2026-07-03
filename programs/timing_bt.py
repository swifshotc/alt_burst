"""Integrated portfolio backtest of ENTRY/EXIT timing, with realistic per-symbol
slippage and true bar-level drawdown. Combines bar_mtm (concurrency + graduated
DD-throttle + hourly MTM) with a 15m fill engine and capacity.py's sqrt-impact
slippage. 15m bars cover ~2023-03+ => long validation period (vs 5m=2024-06).

Per signal at hour t (p0=price at t):
  ENTRY  market : fill at p0
         breakout(c,W): first 15m high>=p0*(1+c) within W -> fill there; else
                        market fallback at end of W.
  EXIT   tp(g)  : first 15m high>=entry*(1+g) -> +g; else close at deadline t+H.
         trail(arm,trl): arm at +arm, trail by trl; else close at deadline.
         timestop: close at deadline.
Slippage: entry pays +cost, exit pays -cost; cost = half_spread + IMPACT*sqrt(part),
part = (W_MAX*AUM)/ADV (capacity.py model). Funding subtracted. FEE per-side.

usage: timing_bt.py [AUM] [entry] [exit]
  entry: market | bo (breakout +1%/3h)
  exit : tp20 | tp10 | trail2005 | trail1005 | timestop | tp20_72
env: GRAD_CAP(0.15) W_MAX(0.06) MAX_GROSS(0.6) FEE(0.0003) BO_C BO_W H
"""
import sys, os, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
A = sys.argv + [""] * 4
AUM = float(A[1] or 250000)
ENTRY = A[2] or "market"
EXIT = A[3] or "tp20"
H = int(os.environ.get("H", 48)); TOPQ = float(os.environ.get("TOPQ", 0.99))
W_MAX = float(os.environ.get("W_MAX", 0.06)); MAX_GROSS = float(os.environ.get("MAX_GROSS", 0.6))
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
FEE = float(os.environ.get("FEE", 0.0003)); IMPACT = 0.10
GROSS = int(os.environ.get("GROSS", 0))          # 1 -> no slippage/fees (pure timing PNL)
if GROSS:
    FEE = 0.0
BO_C = float(os.environ.get("BO_C", 0.01)); BO_W = int(os.environ.get("BO_W", 3))
TP_G = float(os.environ.get("TP_G", 0.20))       # generic TP level for exit="tp"
DEADLINE_H = int(os.environ.get("DEADLINE_H", H))  # hold deadline (default = signal H)
SIG_TF = os.environ.get("SIG_TF", "1h")            # signal panel timeframe
BAR_MIN = int(os.environ.get("BAR_MIN", 60))       # signal bar length (minutes)
TRAIL_ARM = float(os.environ.get("TRAIL_ARM", 0.20))
TRAIL_GAP = float(os.environ.get("TRAIL_GAP", 0.05))
TF = "15m"
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]

p = pd.read_pickle(os.path.join(DATA, f"panel_{SIG_TF}_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, f"oof_pars_{SIG_TF}_H{H}.npy"))
p = p[np.isfinite(p["pred"])]
sig = p[p["pred"] >= p["pred"].quantile(TOPQ)][["ts", "sym", "mom_24"]].copy()
RET24_MAX = os.environ.get("RET24_MAX")
if RET24_MAX:
    sig = sig[sig["mom_24"] <= float(RET24_MAX)]
SIG_EXCLUDE = os.environ.get("SIG_EXCLUDE")
if SIG_EXCLUDE:
    ex = pd.read_pickle(SIG_EXCLUDE)
    ex["_x"] = 1
    sig = sig.merge(ex[["sym", "ts", "_x"]], on=["sym", "ts"], how="left")
    sig = sig[sig["_x"].isna()].drop(columns="_x")
UNION_H = os.environ.get("UNION_H")
if UNION_H:
    p2 = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{UNION_H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
    p2["pred"] = np.load(os.path.join(DATA, f"oof_pars_1h_H{UNION_H}.npy"))
    p2 = p2[np.isfinite(p2["pred"])]
    s2 = p2[p2["pred"] >= p2["pred"].quantile(TOPQ)][["ts", "sym"]]
    sig = pd.concat([sig, s2]).drop_duplicates(["ts", "sym"])
sig = sig.sort_values("ts")

def cost_oneside(advv):
    if GROSS:
        return 0.0
    hs = np.clip(0.0005 * np.sqrt(1e6 / max(advv, 1.0)), 0.0005, 0.02)
    part = (W_MAX * AUM) / max(advv, 1.0)
    return hs + IMPACT * np.sqrt(part)

# preload 15m + 1h(MTM) per symbol
syms = sig["sym"].unique()
B15, PX1, FUND = {}, {}, {}
for s in syms:
    try:
        d = dutil.klines(s, TF); B15[s] = d if len(d) > 100 else None
    except Exception:
        B15[s] = None
    try:
        h = dutil.klines(s, "1h"); PX1[s] = (h["close"], {t: i for i, t in enumerate(h.index)}, h["close"].values)
    except Exception:
        PX1[s] = None
    FUND[s] = dutil.funding(s)

def lifecycle(sym, t):
    """return (entry_ts, entry_px_mid, exit_ts, exit_px_mid) or None. mid = pre-slip."""
    d = B15.get(sym)
    if d is None:
        return None
    # CAUSAL: the signal on hourly bar t is only known at its CLOSE (t+1h). Entry
    # reference = that close; breakout window opens AFTER it. (No look-ahead into
    # the firing bar's own intra-hour 15m candles.)
    t_close = t + pd.Timedelta(minutes=BAR_MIN)
    fwd = d[d.index >= t_close]
    if len(fwd) < 2:
        return None
    p0 = float(fwd["open"].iloc[0])             # 15m open at t_close == hourly close at t
    dead = t_close + pd.Timedelta(hours=DEADLINE_H)
    # ENTRY
    if ENTRY == "bo":
        win = fwd[(fwd.index > t_close) & (fwd.index <= t_close + pd.Timedelta(hours=BO_W))]
        lvl = p0 * (1 + BO_C)
        hit = win[win["high"] >= lvl]
        if len(hit):
            ets, epx = hit.index[0], lvl
        elif len(win):
            ets, epx = win.index[-1], float(win["open"].iloc[-1])
        else:
            ets, epx = t_close, p0
    else:
        ets, epx = t_close, p0
    # EXIT
    seg = d[(d.index >= ets) & (d.index <= dead)]
    if len(seg) == 0:
        return None
    last = float(seg["close"].iloc[-1]); xts = seg.index[-1]; xpx = last
    if EXIT == "tp" or EXIT.startswith("tp2") or EXIT == "tp10":   # generic + legacy
        g = TP_G if EXIT == "tp" else (0.10 if EXIT == "tp10" else 0.20)
        hit = seg[seg["high"] >= epx * (1 + g)]
        if len(hit):
            xts, xpx = hit.index[0], epx * (1 + g)
    elif EXIT == "trail" or EXIT.startswith("trail"):             # generic + legacy
        arm = TRAIL_ARM if EXIT == "trail" else (0.20 if EXIT == "trail2005" else 0.10)
        trl = TRAIL_GAP if EXIT == "trail" else 0.05
        peak = epx; armed = False
        for ts, row in seg.iterrows():
            hi, lo = float(row["high"]), float(row["low"])
            if armed and lo <= peak * (1 - trl):
                xts, xpx = ts, peak * (1 - trl); break
            peak = max(peak, hi)
            if not armed and peak >= epx * (1 + arm):
                armed = True
    # "timestop" -> defaults (last/dead)
    return ets, epx, xts, xpx

# precompute trades
trades = {}
for s, g in sig.groupby("sym"):
    last_exit = pd.Timestamp.min.tz_localize("UTC")
    slip = cost_oneside(adv.get(s, 1e3))
    fr = FUND[s]
    for ts in g["ts"]:
        if ts <= last_exit:   # one open per symbol
            continue
        lc = lifecycle(s, ts)
        if lc is None:
            continue
        ets, epx, xts, xpx = lc
        ef = epx * (1 + slip); xf = xpx * (1 - slip)
        fc = float(fr[(fr.index > ts) & (fr.index <= xts)].sum()) if fr is not None else 0.0
        net = xf / ef - 1 - 2 * FEE - fc
        trades.setdefault(ts, []).append(dict(sym=s, exit_ts=xts, net=net))
        last_exit = xts

# hourly portfolio loop with graduated DD-throttle + true bar-level MTM
# restrict timeline to where trades actually exist (15m era) for fair annualization
t0 = min(trades.keys()); t1 = max(tr["exit_ts"] for v in trades.values() for tr in v) + pd.Timedelta(hours=2)
timeline = pd.date_range(t0, t1, freq=f"{min(BAR_MIN, 60)}min")
eq = cash = peak = 1.0
open_pos = []; open_syms = set()
ec = np.empty(len(timeline)); ddc = np.empty(len(timeline))
taken = skipped = 0
for bi, t in enumerate(timeline):
    still = []
    for ps in open_pos:
        if t >= ps["exit_ts"]:
            cash += ps["committed"] * (1 + ps["net"]); open_syms.discard(ps["sym"])
        else:
            still.append(ps)
    open_pos = still
    mtm = 0.0
    for ps in open_pos:
        px = PX1.get(ps["sym"])
        cl = px[2][px[1][t]] if (px and t in px[1]) else ps["mark"]
        ps["mark"] = cl
        mtm += ps["committed"] * (cl / ps["entry_mark"])
    eq = cash + mtm; peak = max(peak, eq); dd = 1 - eq / peak
    ec[bi] = eq; ddc[bi] = dd
    for tr in trades.get(t, []):
        s = tr["sym"]
        if s in open_syms:
            continue
        px = PX1.get(s)
        mark0 = px[2][px[1][t]] if (px and t in px[1]) else None
        if mark0 is None and BAR_MIN < 60:      # sub-hourly signal ts: use 15m close at t
            d15 = B15.get(s)
            if d15 is not None:
                m = d15["close"].asof(t - pd.Timedelta(minutes=1))  # last CLOSED 15m bar at t
                mark0 = float(m) if np.isfinite(m) else None
        if mark0 is None:
            continue
        w = W_MAX * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
        commit = min(w * eq, cash)
        oc = sum(q["committed"] for q in open_pos)
        if commit <= 1e-6 or oc + commit > MAX_GROSS * eq + 1e-9:
            skipped += 1; continue
        open_pos.append(dict(sym=s, exit_ts=tr["exit_ts"], net=tr["net"],
                             committed=commit, entry_mark=mark0, mark=mark0))
        open_syms.add(s); cash -= commit; taken += 1

maxdd = ddc.max()
yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
cagr = eq ** (1 / yrs) - 1
allnet = [tr["net"] for v in trades.values() for tr in v]
print(f"AUM={AUM:.0f} ENTRY={ENTRY} EXIT={EXIT} | period={timeline[0].date()}..{timeline[-1].date()} "
      f"({yrs:.1f}y) signals_filled={len(allnet)}")
print(f"  CAGR={cagr*100:+.1f}%  trueMaxDD={maxdd*100:.1f}%  Calmar={cagr/max(maxdd,1e-9):.2f}  "
      f"avgNet/trade={np.mean(allnet)*100:+.2f}%  taken={taken} skipped={skipped}")
ann = pd.Series(ec, index=timeline).resample("YE").last().pct_change()
print("  year:", {str(k.year): f"{v*100:+.0f}%" for k, v in ann.dropna().items()})
