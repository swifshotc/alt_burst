"""Loss-side management sweep (post-entry DD mitigation). Extends optimize_live
engine with: disaster SL grid, breakeven stop, underwater time-exit, partial TP,
self-performance throttle. Baselines: TP20/TP30/timestop/trail20-5.
usage: loss_mgmt.py [exp]  exp in base|sl|be|uw|partial|combo|perf|all
env: GRAD_CAP W_MAX MAX_GROSS AUM_USD SLIP_K
"""
import os, sys, warnings
from collections import deque
import numpy as np, pandas as pd
from portfolio_bt import load_px, adv_map
from optimize_live import load_signals
warnings.filterwarnings("ignore")
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
AUM_USD = float(os.environ.get("AUM_USD", 50000))
SLIP_K = float(os.environ.get("SLIP_K", 0.03))
HALFSPREAD = 0.0005

def engine(PX, ADV, advmed, sig, W_MAX=0.06, MAX_GROSS=0.6,
           tp=0.20, sl=None, be_arm=None, be_off=0.0, uw_h=None, uw_th=0.0,
           partial=None, trail=None, maxh=48, perf_n=0, perf_mult=0.5, label=""):
    """tp: take-profit (None=pure timestop). sl: disaster stop (e.g. -0.25).
    be_arm: once peak>=+arm, stop at entry*(1+be_off). uw_h: exit at entry+uw_h
    hours if ret<uw_th. partial=(frac,rest): sell frac at tp, rest to timestop.
    trail=(arm,gap). perf_n: shrink new size by perf_mult when mean of last n
    closed nets < 0."""
    by_ts = {}
    for t, sy in zip(sig["ts"].tolist(), sig["sym"].tolist()):
        by_ts.setdefault(t, []).append(sy)
    t0 = sig["ts"].min(); t1 = sig["ts"].max() + pd.Timedelta(hours=maxh + 2)
    timeline = pd.date_range(t0, t1, freq="1h")
    eq = cash = peak = 1.0
    open_pos = []; open_syms = set()
    ec = np.empty(len(timeline)); ddc = np.empty(len(timeline)); taken = 0
    nets = []; recent = deque(maxlen=max(perf_n, 1))

    def slip(s, frac):
        notional = frac * eq * AUM_USD
        return HALFSPREAD + SLIP_K * np.sqrt(max(notional, 1.0) / max(ADV.get(s, advmed), 1.0))

    def realize(ps, ex, frac=1.0):
        nonlocal cash
        net = ex / ps["entry"] - 1 - slip(ps["sym"], ps["committed"] * frac)
        cash += ps["committed"] * frac * (1 + net)
        nets.append(net); recent.append(net)

    for bi, t in enumerate(timeline):
        still = []
        for ps in open_pos:
            d = PX[ps["sym"]]; idx = d["idx"].get(t)
            if idx is None:
                still.append(ps); continue
            hi, lo, cl = d["h"][idx], d["l"][idx], d["c"][idx]
            ps["peak"] = max(ps["peak"], hi)
            ex = None
            # losses first (conservative intrabar ordering)
            if sl is not None and lo <= ps["entry"] * (1 + sl):
                ex = ps["entry"] * (1 + sl)
            if ex is None and be_arm is not None and ps["peak"] >= ps["entry"] * (1 + be_arm) \
                    and lo <= ps["entry"] * (1 + be_off):
                ex = ps["entry"] * (1 + be_off)
            if ex is None and trail is not None and ps["peak"] >= ps["entry"] * (1 + trail[0]):
                st = ps["peak"] * (1 - trail[1])
                if lo <= st: ex = st
            if ex is None and tp is not None and hi >= ps["entry"] * (1 + tp):
                px_tp = ps["entry"] * (1 + tp)
                if partial is not None and not ps.get("scaled"):
                    frac, _ = partial
                    realize(ps, px_tp, frac)
                    ps["committed"] *= (1 - frac); ps["scaled"] = True
                else:
                    ex = px_tp
            if ex is None and uw_h is not None and t >= ps["t0"] + pd.Timedelta(hours=uw_h) \
                    and cl < ps["entry"] * (1 + uw_th) and not ps.get("scaled"):
                ex = cl
            if ex is None and t >= ps["deadline"]:
                ex = cl
            if ex is not None:
                realize(ps, ex); open_syms.discard(ps["sym"])
            else:
                still.append(ps)
        open_pos = still
        mtm = sum(ps["committed"] * ((PX[ps["sym"]]["c"][PX[ps["sym"]]["idx"][t]] / ps["entry"])
                  if t in PX[ps["sym"]]["idx"] else 1.0) for ps in open_pos)
        eq = cash + mtm; peak = max(peak, eq); dd = 1 - eq / peak
        ec[bi] = eq; ddc[bi] = dd
        for sy in by_ts.get(t, []):
            if sy in open_syms: continue
            d = PX[sy]; idx = d["idx"].get(t)
            if idx is None or idx >= len(d["c"]) - 1: continue
            w = W_MAX * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
            if perf_n > 0 and len(recent) >= perf_n and np.mean(recent) < 0:
                w *= perf_mult
            commit = min(w * eq, cash)
            og = sum(q["committed"] for q in open_pos)
            if commit <= 1e-6 or og + commit > MAX_GROSS * eq + 1e-9: continue
            entry = d["c"][idx] * (1 + slip(sy, commit))
            open_pos.append(dict(sym=sy, entry=entry, peak=d["c"][idx], t0=t,
                                 deadline=t + pd.Timedelta(hours=maxh), committed=commit))
            open_syms.add(sy); cash -= commit; taken += 1
    maxdd = ddc.max(); yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
    cagr = eq ** (1 / yrs) - 1
    yr = pd.Series(ec, index=timeline).resample("YE").last().pct_change().dropna()
    ys = " ".join(f"{k.year}:{v*100:+.0f}%" for k, v in yr.items())
    a = np.array(nets)
    print(f"[{label}] CAGR={cagr*100:+5.1f}% trueDD={maxdd*100:4.1f}% Calmar={cagr/max(maxdd,1e-9):.2f} "
          f"win={100*(a>0).mean():.0f}% avg={a.mean()*100:+.2f}% n={taken} | {ys}", flush=True)
    return cagr, maxdd

if __name__ == "__main__":
    exp = sys.argv[1] if len(sys.argv) > 1 else "all"
    PX = load_px(); ADV, advmed = adv_map()
    S, _ = load_signals(0.99)
    print(f"GRAD_CAP={GRAD_CAP} AUM=${AUM_USD:.0f} SLIP_K={SLIP_K} n_sig={len(S)}\n")
    E = lambda **kw: engine(PX, ADV, advmed, S, **kw)

    if exp in ("base", "all"):
        print("== baselines ==")
        E(tp=0.20, label="TP20")
        E(tp=0.30, label="TP30")
        E(tp=None, label="timestop48")
        E(tp=None, trail=(0.20, 0.05), label="trail20/5 (live now)")
    if exp in ("sl", "all"):
        print("\n== disaster SL grid (TP30) ==")
        for s in (-0.10, -0.15, -0.20, -0.25, -0.30):
            E(tp=0.30, sl=s, label=f"TP30 SL{int(s*100)}")
    if exp in ("be", "all"):
        print("\n== breakeven stop (TP30) ==")
        for arm in (0.08, 0.10, 0.15):
            E(tp=0.30, be_arm=arm, label=f"TP30 BE@+{int(arm*100)}")
        E(tp=0.30, be_arm=0.10, be_off=0.03, label="TP30 BE@+10 off+3")
    if exp in ("uw", "all"):
        print("\n== underwater time-exit (TP30) ==")
        for h in (12, 24, 36):
            for th in (0.0, -0.05):
                E(tp=0.30, uw_h=h, uw_th=th, label=f"TP30 uw{h}h<{int(th*100)}%")
    if exp in ("partial", "all"):
        print("\n== partial TP (sell half, rest timestop) ==")
        E(tp=0.20, partial=(0.5, "ts"), label="half@TP20+rest ts48")
        E(tp=0.30, partial=(0.5, "ts"), label="half@TP30+rest ts48")
    if exp in ("perf", "all"):
        print("\n== self-performance throttle (TP30) ==")
        for n in (10, 20):
            for m in (0.5, 0.0):
                E(tp=0.30, perf_n=n, perf_mult=m, label=f"TP30 perf n={n} mult={m}")
    if exp in ("combo", "all"):
        print("\n== combos ==")
        E(tp=0.30, uw_h=24, uw_th=0.0, be_arm=0.10, label="TP30 uw24<0 BE@+10")
        E(tp=0.30, uw_h=24, uw_th=-0.05, sl=-0.25, label="TP30 uw24<-5 SL-25")
        E(tp=None, trail=(0.20, 0.05), uw_h=24, uw_th=0.0, label="trail20/5 uw24<0")
