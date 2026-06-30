"""Bybit ob500 (full 500-level L2) reconstruction to validate Binance bookDepth
and resolve the high-AUM frontier (impact BEYOND ±5%, which Binance can't show).

For a (sym, entry_ts): download Bybit ob500 day zip, replay snapshot+deltas up to
entry_ts, build the exact book, compute buy-impact for a ladder of notionals.
Compare to Binance bookDepth at the same timestamp.
"""
import os, io, sys, json, zipfile, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MICRO = os.path.join(DATA, "micro", "bookDepth")
OBHOST = "https://quote-saver.bycsi.com/orderbook/linear/{b}/{d}_{b}_ob500.data.zip"
BMAP = lambda s: s + "USDT"
NOT = [5e4, 2.5e5, 1e6, 5e6, 2e7]

def reconstruct(sym, entry_ts):
    b = BMAP(sym); d = str(entry_ts.date())
    try:
        raw = urllib.request.urlopen(OBHOST.format(b=b, d=d), timeout=300).read()
    except Exception as ex:
        return None, f"dl fail {ex}"
    z = zipfile.ZipFile(io.BytesIO(raw)); name = z.namelist()[0]
    cutoff = int(entry_ts.timestamp() * 1000)
    bids, asks = {}, {}
    with z.open(name) as f:
        for line in f:
            r = json.loads(line)
            if r["ts"] > cutoff:
                break
            dat = r["data"]
            if r["type"] == "snapshot":
                bids, asks = {}, {}
            for px, sz in dat.get("b", []):
                px = float(px); sz = float(sz)
                if sz == 0: bids.pop(px, None)
                else: bids[px] = sz
            for px, sz in dat.get("a", []):
                px = float(px); sz = float(sz)
                if sz == 0: asks.pop(px, None)
                else: asks[px] = sz
    if not bids or not asks:
        return None, "empty book"
    return (bids, asks), None

def impact_full(asks, mid, notional):
    spent = 0.0; filled = 0.0
    for px in sorted(asks):
        val = px * asks[px]
        if spent + val >= notional:
            filled += (notional - spent) / px
            return notional / filled / mid - 1
        spent += val; filled += asks[px]
    return None  # exhausts 500 levels

def binance_impact(sym, entry_ts, notional):
    fn = os.path.join(MICRO, f"{BMAP(sym)}-{entry_ts.date()}.csv")
    if not os.path.exists(fn) or os.path.getsize(fn) == 0:
        return None
    dd = pd.read_csv(fn); dd["timestamp"] = pd.to_datetime(dd["timestamp"], utc=True)
    snap = dd[dd["timestamp"] <= entry_ts]
    if not len(snap): return None
    sn = dd[dd["timestamp"] == snap["timestamp"].max()]
    a = sn[sn["percentage"] > 0].sort_values("percentage")
    pts = [(0.0, 0.0)] + [(r["percentage"] / 100, r["notional"]) for _, r in a.iterrows()]
    filled = cost = 0.0
    for (p0, c0), (p1, c1) in zip(pts, pts[1:]):
        seg = c1 - c0
        if seg <= 0: continue
        need = notional - filled
        if need <= seg:
            return (cost + need * (p0 + 0.5 * (need / seg) * (p1 - p0))) / notional
        cost += seg * (p0 + p1) / 2; filled = c1
    return None

# sample events across tiers (sym, entry_ts)
SAMPLE = [("NMR", "2025-03-17 12:00"), ("BB", "2025-09-30 12:00"),
          ("EDEN", "2025-10-01 12:00"), ("LDO", "2024-12-02 12:00")]
print(f"{'sym':6s}{'mid':>10s}{'#bid/#ask':>11s}{'spr%':>6s} | impact: ob500(full) vs Binance(±5%)")
for sym, tss in SAMPLE:
    t = pd.Timestamp(tss, tz="UTC")
    book, err = reconstruct(sym, t)
    if book is None:
        print(f"{sym:6s} ob500 {err}"); continue
    bids, asks = book
    mid = 0.5 * (max(bids) + min(asks)); spr = (min(asks) / max(bids) - 1) * 100
    tot_ask = sum(px * sz for px, sz in asks.items())
    parts = []
    for n in NOT:
        ob = impact_full(asks, mid, n)
        bi = binance_impact(sym, t, n)
        obs = ">500lv" if ob is None else f"{ob*100:.2f}%"
        bis = ">5%" if bi is None else f"{bi*100:.2f}%"
        parts.append(f"${n/1e3:.0f}k:ob={obs}/bn={bis}")
    print(f"{sym:6s}{mid:10.5g}{len(bids):5d}/{len(asks):<5d}{spr:6.2f} askDepth=${tot_ask:,.0f}")
    print("       " + "  ".join(parts))
