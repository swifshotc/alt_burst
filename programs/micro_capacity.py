"""PILOT: real order-book depth -> realistic slippage & capacity, vs the
sqrt-impact approximation used in capacity.py.

Binance futures bookDepth dump = every ~30s, cumulative depth/notional within
mid +-1..5% bands. To BUY notional N we walk the ask bands until cumulative
notional >= N and read the average % impact. This replaces the guessed
half_spread + IMPACT*sqrt(participation) with measured book impact.

Pilot: a few symbols across ADV tiers, at their signal entry hours.
Downloads are cached under data/micro/bookDepth/.
"""
import os, io, zipfile, urllib.request, warnings
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MICRO = os.path.join(DATA, "micro", "bookDepth")
os.makedirs(MICRO, exist_ok=True)
BASE = "https://data.binance.vision/data/futures/um/daily/bookDepth/{b}/{b}-bookDepth-{d}.zip"

adv = pd.read_pickle(os.path.join(DATA, "adv.pkl.gz")).set_index("sym")["adv_hr"]
p = pd.read_pickle(os.path.join(DATA, "panel_1h_H48.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["pred"] = np.load(os.path.join(DATA, "oof_pars_1h_H48.npy")); p = p[np.isfinite(p["pred"])]
sig = p[p["pred"] >= p["pred"].quantile(0.99)][["ts", "sym"]]

PILOT = ["XRP", "LDO", "ZRO", "NMR", "EDEN", "BB", "DOLO"]   # thick->thin
BMAP = lambda s: s + "USDT"

def events(sym, cap=6):
    """dedup signal events to first hour of each cluster, recent first."""
    e = sig[(sig["sym"] == sym) & (sig["ts"] >= pd.Timestamp("2023-01-01", tz="UTC"))].sort_values("ts")
    ts = e["ts"].tolist(); out = []
    for t in ts:
        if not out or (t - out[-1]) > pd.Timedelta(hours=12):
            out.append(t)
    return out[-cap:]

def get_depth(sym, date):
    b = BMAP(sym); fn = os.path.join(MICRO, f"{b}-{date}.csv")
    if not os.path.exists(fn):
        url = BASE.format(b=b, d=date)
        try:
            raw = urllib.request.urlopen(url, timeout=40).read()
            z = zipfile.ZipFile(io.BytesIO(raw))
            open(fn, "wb").write(z.read(z.namelist()[0]))
        except Exception as ex:
            open(fn, "wb").write(b"")   # cache miss as empty
            return None
    if os.path.getsize(fn) == 0:
        return None
    d = pd.read_csv(fn)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d

def buy_impact(snap, notional):
    """notional-weighted avg % impact to BUY `notional`, integrating uniform
    liquidity density within each 1% ask band (cumulative depth -> avg fill px)."""
    a = snap[snap["percentage"] > 0].sort_values("percentage")  # +1..+5 cumulative
    pts = [(0.0, 0.0)] + [(r["percentage"] / 100.0, r["notional"]) for _, r in a.iterrows()]
    filled = 0.0; cost = 0.0
    for (p0, c0), (p1, c1) in zip(pts, pts[1:]):
        seg = c1 - c0
        if seg <= 0:
            continue
        need = notional - filled
        if need <= seg:                       # partial fill in this band
            avg = p0 + 0.5 * (need / seg) * (p1 - p0)
            return (cost + need * avg) / notional
        cost += seg * (p0 + p1) / 2; filled = c1
    return None  # exceeds +5% book depth -> untradeable at this size

# sqrt-impact model for comparison (capacity.py)
def model_impact(notional, advv, IMPACT=0.10):
    hs = np.clip(0.0005 * np.sqrt(1e6 / max(advv, 1.0)), 0.0005, 0.02)
    return hs + IMPACT * np.sqrt(notional / max(advv, 1.0))

print(f"{'sym':6s}{'ADV/hr':>12s}{'ev':>4s} | for BUY notional, REAL book impact vs sqrt-model")
NOTIONALS = [3000, 15000, 60000]   # ~W_MAX0.06 * {50k,250k,1M}
for sym in PILOT:
    evs = events(sym)
    rows = {n: [] for n in NOTIONALS}; mdl = {n: [] for n in NOTIONALS}
    ndays = 0
    for t in evs:
        d = get_depth(sym, str(t.date()))
        if d is None:
            continue
        ndays += 1
        snap_t = d[d["timestamp"] <= t]
        if len(snap_t) == 0:
            continue
        last_ts = snap_t["timestamp"].max()
        snap = d[d["timestamp"] == last_ts]
        for n in NOTIONALS:
            imp = buy_impact(snap, n)
            rows[n].append(imp if imp is not None else np.nan)
            mdl[n].append(model_impact(n, adv.get(sym, 1e3)))
    def fmt(n):
        r = np.array(rows[n], float); m = np.array(mdl[n], float)
        if len(r) == 0 or np.all(np.isnan(r)):
            return f"{'>5%/NA':>20s}"
        real = np.nanmean(r) * 100; unt = np.mean(np.isnan(r)) * 100
        return f"N${n//1000}k real={real:4.2f}%(unt{unt:3.0f}%) mdl={np.nanmean(m)*100:4.2f}%"
    print(f"{sym:6s}{adv.get(sym,0):12,.0f}{ndays:4d} | " + "  ".join(fmt(n) for n in NOTIONALS))
