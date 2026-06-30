"""SL + RE-ENTRY analysis (research only; does NOT touch live/).

Extends timing_bt.py. Per signal at hour t, entry as before (market|bo). Then:
  - STOP-LOSS: while in position, if 15m low <= leg_entry*(1-SL) -> close at that
    stop level (cut the drawdown). Capital goes FLAT (no further markdown).
  - RE-ENTRY: while flat, if 15m high >= close_price*(1+R) -> re-enter at that
    level (confirm a recovery above the stop-out price) and continue, with a
    fresh stop. Up to MAXCYC stop/re-entry cycles, all inside the original
    deadline t_close+H. Final exit by base rule (tp/trail/timestop) or deadline.

Crucially we build an HOURLY mark-multiplier path per trade so the portfolio
true-DD loop reflects the realized path: marked-down while held, FROZEN while
flat (this is the whole point of SL for DD). Slippage (capacity sqrt-impact) is
paid on EVERY fill incl. each stop close + re-entry (churn is penalised).

usage: sl_reentry.py [AUM] [entry] [exit]   (entry market|bo ; exit tp20|trail2005|timestop)
env: SL(0 disables; e.g .15) R(reentry frac, .02; big->no reentry) MAXCYC(3)
     GRID=1 -> ignore SL/R, sweep a grid and print a table.
     plus timing_bt envs: GRAD_CAP W_MAX MAX_GROSS FEE BO_C BO_W H TP_G TRAIL_ARM TRAIL_GAP GROSS
"""
import sys, os, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
A = sys.argv + [""] * 4
AUM = float(A[1] or 50000)
ENTRY = A[2] or "bo"
EXIT = A[3] or "trail2005"
H = int(os.environ.get("H", 48)); TOPQ = 0.99
W_MAX = float(os.environ.get("W_MAX", 0.06)); MAX_GROSS = float(os.environ.get("MAX_GROSS", 0.6))
GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
FEE = float(os.environ.get("FEE", 0.0003)); IMPACT = 0.10
GROSS = int(os.environ.get("GROSS", 0))
if GROSS:
    FEE = 0.0
BO_C = float(os.environ.get("BO_C", 0.01)); BO_W = int(os.environ.get("BO_W", 3))
TP_G = float(os.environ.get("TP_G", 0.20))
TRAIL_ARM = float(os.environ.get("TRAIL_ARM", 0.20)); TRAIL_GAP = float(os.environ.get("TRAIL_GAP", 0.05))
MAXCYC = int(os.environ.get("MAXCYC", 3))
TF = "15m"
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, f"oof_pars_1h_H{H}.npy"))
p = p[np.isfinite(p["pred"])]
sig = p[p["pred"] >= p["pred"].quantile(TOPQ)][["ts", "sym"]].copy().sort_values("ts")

def cost_oneside(advv):
    if GROSS:
        return 0.0
    hs = np.clip(0.0005 * np.sqrt(1e6 / max(advv, 1.0)), 0.0005, 0.02)
    part = (W_MAX * AUM) / max(advv, 1.0)
    return hs + IMPACT * np.sqrt(part)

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


def lifecycle(sym, t, SL, R, slip):
    """Return (ets, final_exit_ts, net, mult_hourly, n_sl) or None.
    mult_hourly: dict{hour_ts -> committed-capital multiplier} over [ets, exit]."""
    d = B15.get(sym)
    if d is None:
        return None
    t_close = t + pd.Timedelta(hours=1)
    fwd = d[d.index >= t_close]
    if len(fwd) < 2:
        return None
    p0 = float(fwd["open"].iloc[0])
    dead = t_close + pd.Timedelta(hours=H)
    # ---- entry (same as timing_bt) ----
    if ENTRY == "bo":
        win = fwd[(fwd.index > t_close) & (fwd.index <= t_close + pd.Timedelta(hours=BO_W))]
        lvl = p0 * (1 + BO_C); hit = win[win["high"] >= lvl]
        if len(hit):
            ets, epx = hit.index[0], lvl
        elif len(win):
            ets, epx = win.index[-1], float(win["open"].iloc[-1])
        else:
            ets, epx = t_close, p0
    else:
        ets, epx = t_close, p0
    seg = d[(d.index >= ets) & (d.index <= dead)]
    if len(seg) == 0:
        return None

    base_exit = EXIT
    g = TP_G if base_exit.startswith("tp") else None
    arm, trl = TRAIL_ARM, TRAIL_GAP
    cum = 1.0                       # realized cumulative factor (incl slippage)
    in_pos = True
    leg_entry_fill = epx * (1 + slip)   # paid slip on entry
    leg_entry_mid = epx                 # for unrealized MTM ratio
    stop_lvl = epx * (1 - SL) if SL > 0 else -1.0
    peak = epx; armed = False
    reentry_lvl = None
    n_sl = 0; cycles = 0
    marks = []                     # (ts, multiplier) per 15m bar; resampled to hourly later
    final_xts, final_xpx_fill = seg.index[-1], None
    rows = list(seg.iterrows())
    for ts, row in rows:
        hi, lo, cl = float(row["high"]), float(row["low"]), float(row["close"])
        if in_pos:
            # stop first (conservative), then trail-stop / TP within same bar
            if SL > 0 and lo <= stop_lvl:
                close_fill = stop_lvl * (1 - slip)
                cum *= close_fill / leg_entry_fill
                in_pos = False; n_sl += 1
                reentry_lvl = stop_lvl * (1 + R)        # recover above stop price
                marks.append((ts, cum))
                continue
            if base_exit.startswith("tp"):
                if hi >= leg_entry_mid * (1 + g):
                    close_fill = leg_entry_mid * (1 + g) * (1 - slip)
                    cum *= close_fill / leg_entry_fill
                    in_pos = False; final_xts = ts; final_xpx_fill = close_fill
                    marks.append((ts, cum)); break
            elif base_exit.startswith("trail"):
                if armed and lo <= peak * (1 - trl):
                    close_fill = peak * (1 - trl) * (1 - slip)
                    cum *= close_fill / leg_entry_fill
                    in_pos = False; final_xts = ts; final_xpx_fill = close_fill
                    marks.append((ts, cum)); break
                peak = max(peak, hi)
                if not armed and peak >= leg_entry_mid * (1 + arm):
                    armed = True
            # still held -> unrealized mark
            marks.append((ts, cum * (cl / leg_entry_mid)))
        else:
            # flat: frozen mark, watch for re-entry
            if reentry_lvl is not None and cycles < MAXCYC and hi >= reentry_lvl:
                in_pos = True; cycles += 1
                leg_entry_mid = reentry_lvl
                leg_entry_fill = reentry_lvl * (1 + slip)
                stop_lvl = reentry_lvl * (1 - SL) if SL > 0 else -1.0
                peak = reentry_lvl; armed = False
                marks.append((ts, cum * (cl / leg_entry_mid)))
            else:
                marks.append((ts, cum))     # frozen
    # close at deadline if still in position
    if in_pos:
        cl = float(rows[-1][1]["close"])
        close_fill = cl * (1 - slip)
        cum *= close_fill / leg_entry_fill
        final_xts = rows[-1][0]
        marks.append((final_xts, cum))
    # funding over whole window (small; conservative)
    fr = FUND[sym]
    fc = float(fr[(fr.index > ets) & (fr.index <= final_xts)].sum()) if fr is not None else 0.0
    nfee = 2 * FEE * (1 + n_sl + cycles)   # fee per side per fill pair (approx)
    net = cum - 1 - nfee - fc
    # hourly mark series (last mark within each hour), scaled to also net out fees/funding at end
    ms = pd.Series({ts: m for ts, m in marks})
    ms = ms.resample("1h").last().ffill()
    # adjust terminal hour to realized net so exit cashflow matches
    return ets, final_xts, net, ms, n_sl, cycles


LEV = float(os.environ.get("LEV", 1.0))   # scales W_MAX & MAX_GROSS; allows gross>1 (borrow)


def run(SL, R, lev=None):
    lev = LEV if lev is None else lev
    wmax = W_MAX * lev; maxg = MAX_GROSS * lev
    trades = {}
    tot_sl = tot_cyc = 0
    for s, gg in sig.groupby("sym"):
        last_exit = pd.Timestamp.min.tz_localize("UTC")
        slip = cost_oneside(adv.get(s, 1e3))
        for ts in gg["ts"]:
            if ts <= last_exit:
                continue
            lc = lifecycle(s, ts, SL, R, slip)
            if lc is None:
                continue
            ets, xts, net, ms, n_sl, cyc = lc
            trades.setdefault(ts, []).append(dict(sym=s, exit_ts=xts, net=net, ms=ms))
            tot_sl += n_sl; tot_cyc += cyc
            last_exit = xts
    if not trades:
        return None
    t0 = min(trades.keys())
    t1 = max(tr["exit_ts"] for v in trades.values() for tr in v) + pd.Timedelta(hours=2)
    timeline = pd.date_range(t0, t1, freq="1h")
    eq = cash = peak = 1.0
    open_pos = []; open_syms = set()
    ec = np.empty(len(timeline)); ddc = np.empty(len(timeline))
    taken = skipped = 0; ruin = False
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
            m = ps["ms"].get(t, ps["lastm"]); ps["lastm"] = m
            mtm += ps["committed"] * m
        eq = cash + mtm; peak = max(peak, eq); dd = 1 - eq / peak
        ec[bi] = eq; ddc[bi] = dd
        if eq <= 0.0 and not ruin:        # leveraged blow-up
            ruin = True
        if ruin:
            continue
        for tr in trades.get(t, []):
            s = tr["sym"]
            if s in open_syms:
                continue
            w = wmax * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
            commit = w * eq                       # leverage: no cash floor (borrow allowed)
            oc = sum(q["committed"] for q in open_pos)
            if commit <= 1e-6 or oc + commit > maxg * eq + 1e-9:
                skipped += 1; continue
            open_pos.append(dict(sym=s, exit_ts=tr["exit_ts"], net=tr["net"],
                                 committed=commit, ms=tr["ms"], lastm=1.0))
            open_syms.add(s); cash -= commit; taken += 1
    maxdd = ddc.max()
    yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
    cagr = (max(eq, 1e-9) ** (1 / yrs) - 1) if not ruin else -1.0
    allnet = np.array([tr["net"] for v in trades.values() for tr in v])
    ann = pd.Series(ec, index=timeline).resample("YE").last().pct_change().dropna()
    return dict(cagr=cagr, maxdd=maxdd, calmar=cagr / max(maxdd, 1e-9),
                avg=allnet.mean(), med=np.median(allnet), win=(allnet > 0).mean(),
                p5=np.percentile(allnet, 5), n=len(allnet), taken=taken,
                hold=None, nsl=tot_sl, ncyc=tot_cyc, yrs=yrs, ruin=ruin,
                years={str(k.year): v for k, v in ann.items()})


if int(os.environ.get("FRONTIER", 0)):
    # leverage frontier: for each strategy sweep LEV, record (trueDD, CAGR). The
    # strategy whose curve is HIGHER at a matched DD wins once you lever to a DD budget.
    strats = [("noSL", 0.0, 9.9), ("SL.15/R.01", 0.15, 0.01),
              ("SL.20/R.01", 0.20, 0.01), ("SL.25/R.02", 0.25, 0.02)]
    levs = [1, 2, 3, 4, 5, 6, 8]
    print(f"# AUM={AUM:.0f} ENTRY={ENTRY} EXIT={EXIT} GRAD_CAP={GRAD_CAP} W_MAX={W_MAX} MAX_GROSS={MAX_GROSS}")
    print(f"{'strat':>11} {'LEV':>3} | {'CAGR':>7} {'trueDD':>6} {'Calmar':>6} {'ruin':>4}")
    for nm, SL, R in strats:
        for lv in levs:
            rr = run(SL, R, lev=lv)
            if rr is None:
                continue
            print(f"{nm:>11} {lv:>3} | {rr['cagr']*100:>+6.1f}% {rr['maxdd']*100:>5.1f}% "
                  f"{rr['calmar']:>6.2f} {'YES' if rr['ruin'] else '-':>4}")
        print()
elif int(os.environ.get("GRID", 0)):
    print(f"# AUM={AUM:.0f} ENTRY={ENTRY} EXIT={EXIT} GRAD_CAP={GRAD_CAP} W_MAX={W_MAX}")
    print(f"{'SL':>5} {'R':>5} | {'CAGR':>7} {'maxDD':>6} {'Calmar':>6} | "
          f"{'avg%':>6} {'med%':>6} {'win%':>5} {'p5%':>7} | {'nSL':>5} {'nRE':>5}")
    grid = [(0.0, 9.9)]   # baseline (no SL)
    for sl in [0.10, 0.15, 0.20, 0.25]:
        for r in [0.01, 0.02, 0.04, 9.9]:   # 9.9 = SL with NO re-entry
            grid.append((sl, r))
    for SL, R in grid:
        rr = run(SL, R)
        if rr is None:
            continue
        tag = "base" if SL == 0 else ("SLonly" if R > 1 else "")
        print(f"{SL:>5.2f} {('--' if R>1 else f'{R:.2f}'):>5} | {rr['cagr']*100:>+6.1f}% "
              f"{rr['maxdd']*100:>5.1f}% {rr['calmar']:>6.2f} | {rr['avg']*100:>+5.2f} "
              f"{rr['med']*100:>+5.2f} {rr['win']*100:>4.0f} {rr['p5']*100:>+6.1f} | "
              f"{rr['nsl']:>5} {rr['ncyc']:>5} {tag}")
else:
    SL = float(os.environ.get("SL", 0.15)); R = float(os.environ.get("R", 0.02))
    rr = run(SL, R)
    print(f"AUM={AUM:.0f} ENTRY={ENTRY} EXIT={EXIT} SL={SL} R={R} MAXCYC={MAXCYC} ({rr['yrs']:.1f}y, n={rr['n']})")
    print(f"  CAGR={rr['cagr']*100:+.1f}% trueMaxDD={rr['maxdd']*100:.1f}% Calmar={rr['calmar']:.2f} "
          f"avg/trade={rr['avg']*100:+.2f}% med={rr['med']*100:+.2f}% win={rr['win']*100:.0f}% "
          f"p5={rr['p5']*100:+.1f}% nSL={rr['nsl']} nRE={rr['ncyc']}")
    print("  year:", {k: f"{v*100:+.0f}%" for k, v in rr['years'].items()})
