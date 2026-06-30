"""(a) Full capacity recompute with MEASURED order-book impact (Binance bookDepth)
instead of the ADV sqrt-impact model. Downloads bookDepth for every (sym, entry
date) in the base trade set, reads the ±1..5% depth snapshot at each entry hour,
and runs the capacity.py portfolio sim using measured impact(notional).

usage: micro_capacity_full.py [download|run]   env: W_MAX, GRAD_CAP, MAX_GROSS
"""
import os, io, sys, zipfile, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MICRO = os.path.join(DATA, "micro", "bookDepth"); os.makedirs(MICRO, exist_ok=True)
SCR = "/tmp/claude-1000/-home-tc-trading-alt-burst/86292b9d-0eeb-404e-8bb3-ed1b312c6762/scratchpad"
BASE = "https://data.binance.vision/data/futures/um/daily/bookDepth/{b}/{b}-bookDepth-{d}.zip"
W_MAX = float(os.environ.get("W_MAX", 0.06)); GRAD_CAP = float(os.environ.get("GRAD_CAP", 0.15))
MAX_GROSS = float(os.environ.get("MAX_GROSS", 0.6)); FEE = 0.0003
BMAP = lambda s: s + "USDT"

tr = pd.read_pickle(f"{SCR}/base_trades.pkl")
tr["d"] = tr["ts"].dt.date
adv = pd.read_pickle(f"{DATA}/adv.pkl.gz").set_index("sym")["adv_hr"]

def path(sym, date):
    return os.path.join(MICRO, f"{BMAP(sym)}-{date}.csv")

def dl(args):
    sym, date = args; fn = path(sym, date)
    if os.path.exists(fn):
        return 0
    try:
        raw = urllib.request.urlopen(BASE.format(b=BMAP(sym), d=date), timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw)); open(fn, "wb").write(z.read(z.namelist()[0]))
        return 1
    except Exception:
        open(fn, "wb").write(b""); return -1

def download():
    jobs = list(tr.drop_duplicates(["sym", "d"])[["sym", "d"]].itertuples(index=False, name=None))
    jobs = [(s, str(d)) for s, d in jobs]
    print(f"downloading {len(jobs)} (sym,date) bookDepth files...")
    ok = miss = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(dl, jobs)):
            ok += (r == 1); miss += (r == -1)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(jobs)} new_ok={ok} miss={miss}")
    sizes = sum(os.path.getsize(path(s, d)) for s, d in jobs)
    havesym = sum(os.path.getsize(path(s, d)) > 0 for s, d in jobs)
    print(f"done. files_with_data={havesym}/{len(jobs)} ({havesym/len(jobs)*100:.0f}%)  {sizes/1e6:.0f}MB")

def buy_impact(pts, notional):
    pts = [(0.0, 0.0)] + pts
    filled = 0.0; cost = 0.0
    for (p0, c0), (p1, c1) in zip(pts, pts[1:]):
        seg = c1 - c0
        if seg <= 0: continue
        need = notional - filled
        if need <= seg:
            avg = p0 + 0.5 * (need / seg) * (p1 - p0)
            return (cost + need * avg) / notional
        cost += seg * (p0 + p1) / 2; filled = c1
    return None  # beyond ±5% book

def model_impact(notional, advv, IMPACT=0.10):
    hs = np.clip(0.0005 * np.sqrt(1e6 / max(advv, 1.0)), 0.0005, 0.02)
    return hs + IMPACT * np.sqrt(notional / max(advv, 1.0))

def attach_depth():
    """per trade: list of (pct, cum_notional) ask points at entry hour, + gross/fc."""
    out = []
    cache = {}
    for s, g in tr.groupby("sym"):
        df = dutil.klines(s, "1h"); fr = dutil.funding(s)
        cl = df["close"]; pm = {t: i for i, t in enumerate(df.index)}
        for _, r in g.iterrows():
            ts, xts, d = r["ts"], r["exit_ts"], str(r["d"])
            fn = path(s, d)
            pts = None
            if os.path.exists(fn) and os.path.getsize(fn) > 0:
                if fn not in cache:
                    dd = pd.read_csv(fn); dd["timestamp"] = pd.to_datetime(dd["timestamp"], utc=True)
                    cache[fn] = dd
                dd = cache[fn]
                snap = dd[dd["timestamp"] <= ts]
                if len(snap):
                    lt = snap["timestamp"].max(); sn = dd[dd["timestamp"] == lt]
                    a = sn[sn["percentage"] > 0].sort_values("percentage")
                    pts = [(rr["percentage"] / 100.0, rr["notional"]) for _, rr in a.iterrows()]
            i = pm.get(ts)
            if i is None or i >= len(cl) - 1: continue
            exi = pm.get(xts, i); gross = cl.iloc[exi] / cl.iloc[i] - 1
            fc = float(fr[(fr.index > ts) & (fr.index <= xts)].sum()) if fr is not None else 0.0
            out.append(dict(sym=s, ts=ts, exit_ts=xts, gross=gross, fc=fc,
                            pts=pts, adv=adv.get(s, 1e3)))
        cache.clear()
    return pd.DataFrame(out)

def sim(td, aum, measured):
    import heapq
    notional = W_MAX * aum
    rows = td.sort_values("ts"); eq = peak = 1.0; openh = []; taken = 0
    nets = []; untrad = 0
    for _, r in rows.iterrows():
        if measured:
            if r["pts"] is None:
                slip = model_impact(notional, r["adv"])  # fallback for non-binance syms
            else:
                imp = buy_impact(r["pts"], notional)
                if imp is None:
                    untrad += 1; continue   # exceeds ±5% book -> skip (too big)
                slip = imp + 0.0002          # + small taker half-spread floor
        else:
            slip = model_impact(notional, r["adv"])
        net = r["gross"] - 2 * slip - 2 * FEE - r["fc"]
        while openh and openh[0][0] <= r["ts"]:
            _, c, nr = heapq.heappop(openh); eq += c * nr; peak = max(peak, eq)
        oc = sum(c for _, c, _ in openh)
        w = W_MAX * (max(0.0, 1 - (1 - eq / peak) / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
        commit = min(w * eq, eq - oc)
        if commit <= 1e-6 or oc + commit > MAX_GROSS * eq + 1e-9: continue
        heapq.heappush(openh, (r["exit_ts"], commit, net)); taken += 1; nets.append(net)
    while openh:
        _, c, nr = heapq.heappop(openh); eq += c * nr
    yrs = (rows["exit_ts"].max() - rows["ts"].min()).total_seconds() / 3600 / 24 / 365
    return eq ** (1 / yrs) - 1, np.mean(nets) if nets else 0, taken, untrad

if (sys.argv[1:] or ["run"])[0] == "download":
    download()
else:
    td = attach_depth()
    cov = td["pts"].notna().mean()
    print(f"trades={len(td)} depth-coverage={cov*100:.0f}% (rest fall back to sqrt-model)")
    print(f"{'AUM':>10s} | {'MEASURED-impact':>26s} | {'sqrt-MODEL':>20s}")
    print(f"{'':>10s} | {'CAGR  avgNet  taken untr':>26s} | {'CAGR  avgNet  taken':>20s}")
    for aum in [5e4, 2.5e5, 1e6, 5e6, 2e7, 1e8]:
        mc, mn, mt, mu = sim(td, aum, True)
        sc, sn, st, _ = sim(td, aum, False)
        print(f"{aum:10.0f} | {mc*100:+6.1f}% {mn*100:+6.2f}% {mt:5d} {mu:4d} | {sc*100:+6.1f}% {sn*100:+6.2f}% {st:5d}")
