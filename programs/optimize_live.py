"""Operational optimization of the PROVEN edge (no new alpha). Portfolio engine
with bar-level MTM, concurrency, DD-throttle, per-symbol slippage. Sweeps the
operational levers: selection quantile, conviction-weighted sizing, exit policy,
sizing params. Signals from panel + parsimonious OOF scores (carry the score).
usage: optimize_live.py [experiment]  exp in topq|conviction|exit|sizing|all
env: GRAD_CAP W_MAX MAX_GROSS AUM_USD SLIP_K
"""
import os, sys, warnings
import numpy as np, pandas as pd
from portfolio_bt import load_px, adv_map
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
AUM_USD = float(os.environ.get("AUM_USD", 50000))
SLIP_K = float(os.environ.get("SLIP_K", 0.03))
HALFSPREAD = 0.0005
H = 48

_SCORE = None
def _score_lookup():
    global _SCORE
    if _SCORE is None:
        p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz"))[["ts", "sym"]].copy()
        p["score"] = np.load(os.path.join(DATA, f"oof_pars_1h_H{H}.npy"))
        p["ts"] = pd.to_datetime(p["ts"], utc=True)
        _SCORE = p.dropna(subset=["score"])
    return _SCORE

def load_signals(topq):
    """Use the PROVEN curated entry set (trades_H48_q*), attach parsimonious score."""
    tr = pd.read_pickle(os.path.join(DATA, f"trades_H48_q{topq}.pkl.gz"))[["ts", "sym"]].copy()
    tr["ts"] = pd.to_datetime(tr["ts"], utc=True)
    s = tr.merge(_score_lookup(), on=["ts", "sym"], how="left")
    s["score"] = s["score"].fillna(s["score"].median())
    return s.sort_values("ts").reset_index(drop=True), 0.0

def engine(PX, ADV, advmed, sig, W_MAX=0.06, MAX_GROSS=0.6, conv=0.0,
           exit_mode="tp", tp=0.20, arm=0.20, gap=0.05, maxh=48, label=""):
    # conviction multiplier from score (normalized across selected; mean~1)
    sc = sig["score"].values
    if conv > 0:
        lo, hi = np.quantile(sc, 0.01), np.quantile(sc, 0.99)
        base = np.clip((sc - lo) / (hi - lo + 1e-9), 0, 1)        # 0..1
        cmul = (1 - conv) + conv * (0.5 + base)                   # ~0.5..1.5 tilt at conv=1
    else:
        cmul = np.ones(len(sig))
    by_ts = {}
    tslist = sig["ts"].tolist(); sylist = sig["sym"].tolist()    # tz-aware Timestamps preserved
    for i in range(len(sig)):
        by_ts.setdefault(tslist[i], []).append((sylist[i], cmul[i]))
    t0 = sig["ts"].min(); t1 = sig["ts"].max() + pd.Timedelta(hours=maxh + 2)
    timeline = pd.date_range(t0, t1, freq="1h")
    eq = cash = peak = 1.0
    open_pos = []; open_syms = set()
    ec = np.empty(len(timeline)); ddc = np.empty(len(timeline)); taken = 0

    def slip(s, frac):
        notional = frac * eq * AUM_USD
        return HALFSPREAD + SLIP_K * np.sqrt(max(notional, 1.0) / max(ADV.get(s, advmed), 1.0))

    for bi, t in enumerate(timeline):
        still = []
        for ps in open_pos:
            d = PX[ps["sym"]]; idx = d["idx"].get(t)
            if idx is None:
                still.append(ps); continue
            hi, lo, cl = d["h"][idx], d["l"][idx], d["c"][idx]
            ps["peak"] = max(ps["peak"], hi)
            ex = None
            if exit_mode == "tp":
                if hi >= ps["entry"] * (1 + tp): ex = ps["entry"] * (1 + tp)
                elif t >= ps["deadline"]: ex = cl
            elif exit_mode == "timestop":
                if t >= ps["deadline"]: ex = cl
            elif exit_mode == "trail":
                if ps["peak"] >= ps["entry"] * (1 + arm):              # armed -> trail
                    ts_stop = ps["peak"] * (1 - gap)
                    if lo <= ts_stop: ex = ts_stop
                if ex is None and t >= ps["deadline"]: ex = cl
            if ex is not None:
                net = ex / ps["entry"] - 1 - slip(ps["sym"], ps["committed"])
                cash += ps["committed"] * (1 + net); open_syms.discard(ps["sym"])
            else:
                still.append(ps)
        open_pos = still
        mtm = sum(ps["committed"] * ((PX[ps["sym"]]["c"][PX[ps["sym"]]["idx"][t]] / ps["entry"])
                  if t in PX[ps["sym"]]["idx"] else 1.0) for ps in open_pos)
        eq = cash + mtm; peak = max(peak, eq); dd = 1 - eq / peak
        ec[bi] = eq; ddc[bi] = dd
        for sy, cm in by_ts.get(t, []):
            if sy in open_syms: continue
            d = PX[sy]; idx = d["idx"].get(t)
            if idx is None or idx >= len(d["c"]) - 1: continue
            w = W_MAX * cm * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
            commit = min(w * eq, cash)
            og = sum(q["committed"] for q in open_pos)
            if commit <= 1e-6 or og + commit > MAX_GROSS * eq + 1e-9: continue
            entry = d["c"][idx] * (1 + slip(sy, commit))
            open_pos.append(dict(sym=sy, entry=entry, peak=d["c"][idx],
                                 deadline=t + pd.Timedelta(hours=maxh), committed=commit))
            open_syms.add(sy); cash -= commit; taken += 1
    maxdd = ddc.max(); yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
    cagr = eq ** (1 / yrs) - 1
    yr = pd.Series(ec, index=timeline).resample("YE").last().pct_change().dropna()
    ys = " ".join(f"{k.year}:{v*100:+.0f}%" for k, v in yr.items())
    print(f"[{label}] CAGR={cagr*100:+5.1f}% trueDD={maxdd*100:4.1f}% Calmar={cagr/max(maxdd,1e-9):.2f} "
          f"final={eq:4.2f}x taken={taken} | {ys}", flush=True)
    return cagr, maxdd

if __name__ == "__main__":
    exp = sys.argv[1] if len(sys.argv) > 1 else "all"
    PX = load_px(); ADV, advmed = adv_map()
    print(f"GRAD_CAP={GRAD_CAP} AUM=${AUM_USD:.0f} SLIP_K={SLIP_K}\n")
    cache = {}
    def sig(q):
        if q not in cache: cache[q] = load_signals(q)[0]
        return cache[q]

    if exp in ("topq", "all"):
        print("== selection quantile (flat size, TP20, no SL) ==")
        for q in (0.99, 0.995, 0.999):
            engine(PX, ADV, advmed, sig(q), label=f"topq={q} n={len(sig(q))}")
    if exp in ("conviction", "all"):
        print("\n== conviction-weighted sizing (topq=0.99, TP20) ==")
        for cv in (0.0, 0.5, 1.0):
            engine(PX, ADV, advmed, sig(0.99), conv=cv, label=f"conv={cv}")
    if exp in ("exit", "all"):
        print("\n== exit policy (topq=0.99, flat) ==")
        engine(PX, ADV, advmed, sig(0.99), exit_mode="tp", tp=0.20, label="TP20%+48h")
        engine(PX, ADV, advmed, sig(0.99), exit_mode="tp", tp=0.30, label="TP30%+48h")
        engine(PX, ADV, advmed, sig(0.99), exit_mode="timestop", label="pure timestop 48h")
        engine(PX, ADV, advmed, sig(0.99), exit_mode="trail", arm=0.20, gap=0.05, label="trail arm20/gap5")
        engine(PX, ADV, advmed, sig(0.99), exit_mode="trail", arm=0.10, gap=0.05, label="trail arm10/gap5")
    if exp in ("sizing", "all"):
        print("\n== sizing frontier (topq=0.99, TP20) ==")
        for wm in (0.04, 0.06, 0.08):
            for mg in (0.4, 0.6, 0.8):
                engine(PX, ADV, advmed, sig(0.99), W_MAX=wm, MAX_GROSS=mg, label=f"W_MAX={wm} MAX_GROSS={mg}")
