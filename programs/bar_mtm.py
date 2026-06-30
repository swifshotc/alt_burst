"""Bar-level mark-to-market backtest: marks OPEN positions every hour so the
equity curve (and maxDD) reflects unrealized intra-trade drawdown, not just
realized P&L at exits. Same strategy/throttle as backtest_v2.

usage: bar_mtm.py [H] [topq] [w_max] [max_gross]   env: GRAD_CAP, SL
"""
import sys, os, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
A = sys.argv + [""] * 6
H = int(A[1] or 48); TOPQ = float(A[2] or 0.99)
W_MAX = float(A[3] or 0.07); MAX_GROSS = float(A[4] or 0.7)
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.08))
SL = float(os.environ.get("SL", 0))
FEE, SLIP, TP = 0.0003, 0.0005, 0.20
DATA = os.path.join(os.path.dirname(__file__), "..", "data")

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, f"oof_pars_1h_H{H}.npy"))
p = p[np.isfinite(p["pred"])]
thr = p["pred"].quantile(TOPQ)
sig = p[p["pred"] >= thr][["ts", "sym"]].copy()
print(f"=== bar-MTM H={H} topq={TOPQ} GRAD_CAP={GRAD_CAP} SL={SL:.0%} "
      f"w_max={W_MAX} max_gross={MAX_GROSS}  signals={len(sig)} ===")

# ---- leading market-stress overlay (BTC), leak-free, evaluated each bar ----
# only derisks in ACUTE stress (fast BTC drop or vol spike) to pre-empt
# correlated crashes the reactive throttle reacts to too late.
BTC_RET_TH = float(os.environ.get("BTC_RET_TH", 0))   # e.g. -0.06 (12h ret); 0 disables
BTC_RV_P = float(os.environ.get("BTC_RV_P", 0))       # e.g. 0.90 (rv percentile); 0 disables
STRESS_K = float(os.environ.get("STRESS_K", 0.25))    # size multiplier per active stress flag
_btc = dutil.klines("BTC", "1h")
_blr = np.log(_btc["close"]).diff()
_stress = pd.DataFrame(index=_btc.index)
_stress["ret12"] = _btc["close"].pct_change(12)
_rv = _blr.rolling(24, min_periods=12).std()
_stress["rv_p"] = _rv.rolling(720, min_periods=240).apply(
    lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
STRESSMAP = {}
for t, r12, rvp in zip(_stress.index, _stress["ret12"], _stress["rv_p"]):
    m = 1.0
    if BTC_RET_TH < 0 and np.isfinite(r12) and r12 <= BTC_RET_TH:
        m *= STRESS_K
    if BTC_RV_P > 0 and np.isfinite(rvp) and rvp >= BTC_RV_P:
        m *= STRESS_K
    STRESSMAP[t] = m

# per-symbol price arrays + ts->idx
syms = sig["sym"].unique()
PX = {}
for s in syms:
    df = dutil.klines(s, "1h")
    PX[s] = (df.index.values, df["high"].values, df["low"].values, df["close"].values,
             {t: i for i, t in enumerate(df.index)})
fund = {s: dutil.funding(s) for s in syms}

# signals per entry-ts (allow only one open per symbol at a time, enforced below)
sig = sig.sort_values("ts")
sig_by_ts = {ts: g["sym"].tolist() for ts, g in sig.groupby("ts")}

# master hourly timeline spanning all signal activity
t0 = sig["ts"].min()
t1 = sig["ts"].max() + pd.Timedelta(hours=H + 2)
timeline = pd.date_range(t0, t1, freq="1h")

eq = 1.0; cash = 1.0; peak = 1.0
open_pos = []          # dicts: sym, entry, tp, deadline, committed, fcost_done
open_syms = set()
ec = np.empty(len(timeline)); dd_curve = np.empty(len(timeline))
taken = skipped = 0

CRASH_TH = float(os.environ.get("CRASH_TH", 0))   # btc 12h ret <= this -> de-gross open book
for bi, t in enumerate(timeline):
    # 0) systemic crash exit: if BTC dropped hard, liquidate open book at market
    if CRASH_TH < 0:
        r12 = _stress["ret12"].get(t, 0.0)
        if np.isfinite(r12) and r12 <= CRASH_TH:
            for ps in open_pos:
                arr = PX[ps["sym"]]; idx = arr[4].get(t)
                cl = arr[3][idx] if idx is not None else ps["entry"]
                net = cl / ps["entry"] - 1 - 2 * FEE
                cash += ps["committed"] * (1 + net)
            open_pos = []; open_syms = set()
    # 1) update / close open positions at this bar
    still = []
    for ps in open_pos:
        arr = PX[ps["sym"]]; idx = arr[4].get(t)
        if idx is None:                      # symbol has no bar at t -> keep at cost
            still.append(ps); continue
        hi, lo, cl = arr[1][idx], arr[2][idx], arr[3][idx]
        exit_px = None
        if SL > 0 and lo <= ps["entry"] * (1 - SL) / (1 + SLIP):
            exit_px = ps["entry"] * (1 - SL) / (1 + SLIP) * (1 + SLIP)  # approx sl fill
        elif hi >= ps["tp"]:
            exit_px = ps["tp"]
        elif t >= ps["deadline"]:
            exit_px = cl
        if exit_px is not None:
            fr = fund[ps["sym"]]
            fc = float(fr[(fr.index > ps["ts"]) & (fr.index <= t)].sum()) if fr is not None else 0.0
            net = exit_px / ps["entry"] - 1 - 2 * FEE - fc
            cash += ps["committed"] * (1 + net)
            open_syms.discard(ps["sym"])
        else:
            still.append(ps)
    open_pos = still

    # 2) mark-to-market equity
    mtm = 0.0
    for ps in open_pos:
        arr = PX[ps["sym"]]; idx = arr[4].get(t)
        cl = arr[3][idx] if idx is not None else ps["entry"]
        mtm += ps["committed"] * (cl / ps["entry"])
    eq = cash + mtm
    peak = max(peak, eq)
    dd = 1 - eq / peak
    ec[bi] = eq; dd_curve[bi] = dd

    # 3) open new positions for signals at this bar
    for s in sig_by_ts.get(t, []):
        if s in open_syms:
            continue
        arr = PX[s]; idx = arr[4].get(t)
        if idx is None or idx >= len(arr[3]) - 1:
            continue
        w = W_MAX * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
        w *= STRESSMAP.get(t, 1.0)                    # leading market-stress overlay
        commit = min(w * eq, cash)
        open_commit = sum(q["committed"] for q in open_pos)
        if commit <= 1e-6 or open_commit + commit > MAX_GROSS * eq + 1e-9:
            skipped += 1; continue
        entry = arr[3][idx] * (1 + SLIP)
        open_pos.append(dict(sym=s, ts=t, entry=entry, tp=entry * (1 + TP),
                             deadline=t + pd.Timedelta(hours=H), committed=commit))
        open_syms.add(s); cash -= commit; taken += 1

maxdd = dd_curve.max()
yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
cagr = eq ** (1 / yrs) - 1
print(f"final eq={eq:.2f}x  CAGR={cagr*100:+.1f}%  BAR-LEVEL maxDD={maxdd*100:.1f}%  "
      f"Calmar={cagr/max(maxdd,1e-9):.2f}  taken={taken} skipped={skipped}")
# worst DD date
wi = int(np.argmax(dd_curve))
print(f"  deepest DD {maxdd*100:.1f}% at {timeline[wi].date()}")
ann = pd.Series(ec, index=timeline)
yr = ann.resample("YE").last().pct_change()
print("  year-end equity growth:", {str(k.year): f"{v*100:+.0f}%" for k, v in yr.dropna().items()})
