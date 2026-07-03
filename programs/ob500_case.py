"""H-D pilot: Bybit ob500 full-L2 time-series case-control on fired trades.
Do depth DYNAMICS in the 8h before entry (bid build-up / ask pull / imbalance
trend, sampled every 15min from full 500-level replay) separate winners from
losers? Reuses the paired events from tick_events.pkl.gz (hour-filtered so the
8h window fits one daily file). ~60 events pilot.
"""
import os, io, sys, json, zipfile, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(DATA, "micro", "ob500_events.pkl.gz")
OBHOST = "https://quote-saver.bycsi.com/orderbook/linear/{b}/{d}_{b}_ob500.data.zip"
SKIP = {"BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"}
LOOK_H, STEP_MIN = 8, 15
CAP = int(os.environ.get("CAP", 60))
KPAIR = int(os.environ.get("KPAIR", 3))


def band_notional(book, mid, lo, hi):
    return sum(px * sz for px, sz in book.items() if lo <= px <= hi)


def replay_features(sym, tc):
    b = sym + "USDT"; d = str((tc - pd.Timedelta(hours=LOOK_H)).date())
    try:
        raw = urllib.request.urlopen(OBHOST.format(b=b, d=d), timeout=600).read()
    except Exception as ex:
        return None, f"dl {ex}"
    z = zipfile.ZipFile(io.BytesIO(raw)); name = z.namelist()[0]
    t0 = int((tc - pd.Timedelta(hours=LOOK_H)).timestamp() * 1000)
    t1 = int(tc.timestamp() * 1000)
    samples = list(range(t0, t1, STEP_MIN * 60_000))
    si = 0
    bids, asks = {}, {}
    rows = []
    with z.open(name) as f:
        for line in f:
            r = json.loads(line)
            ts = r["ts"]
            while si < len(samples) and ts > samples[si]:
                if bids and asks:
                    bb = max(bids); aa = min(asks)
                    mid = (bb + aa) / 2
                    rows.append(dict(
                        t=samples[si],
                        b1=band_notional(bids, mid, mid * 0.99, bb),
                        a1=band_notional(asks, mid, aa, mid * 1.01),
                        b3=band_notional(bids, mid, mid * 0.97, bb),
                        a3=band_notional(asks, mid, aa, mid * 1.03),
                        spread=(aa - bb) / mid))
                si += 1
            if si >= len(samples) or ts > t1:
                break
            dat = r["data"]
            if r["type"] == "snapshot":
                bids, asks = {}, {}
            for px, s in dat.get("b", []):
                px = float(px); s = float(s)
                if s == 0: bids.pop(px, None)
                else: bids[px] = s
            for px, s in dat.get("a", []):
                px = float(px); s = float(s)
                if s == 0: asks.pop(px, None)
                else: asks[px] = s
    if len(rows) < 16:
        return None, f"few samples {len(rows)}"
    t = pd.DataFrame(rows)
    n = len(t); q1, q4 = t.iloc[:n // 4], t.iloc[-n // 4:]
    f = {}
    f["ob_bid_build1"] = q4.b1.mean() / (q1.b1.mean() + 1e-9)
    f["ob_ask_pull1"] = q4.a1.mean() / (q1.a1.mean() + 1e-9)
    f["ob_bid_build3"] = q4.b3.mean() / (q1.b3.mean() + 1e-9)
    f["ob_ask_pull3"] = q4.a3.mean() / (q1.a3.mean() + 1e-9)
    imb = (t.b1 - t.a1) / (t.b1 + t.a1 + 1e-9)
    f["ob_imb_mean"] = imb.mean()
    f["ob_imb_trend"] = imb.iloc[-n // 4:].mean() - imb.iloc[:n // 4].mean()
    f["ob_spread_trend"] = q4.spread.mean() / (q1.spread.mean() + 1e-9)
    f["ob_depth_ratio13"] = (t.b1.mean() + 1e-9) / (t.b3.mean() + 1e-9)
    return f, None


if __name__ == "__main__":
    ev = pd.read_pickle(os.path.join(DATA, "micro", "tick_events.pkl.gz"))
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)
    ev = ev[~ev.sym.isin(SKIP)]
    ev = ev[(ev.ts.dt.hour + 1) >= LOOK_H]          # window fits one daily file
    # phase 1: probe availability + size, then pair among AVAILABLE events
    ok = []
    for _, e in ev.iterrows():
        b = e.sym + "USDT"
        d = str((e.ts + pd.Timedelta(hours=1) - pd.Timedelta(hours=LOOK_H)).date())
        try:
            req = urllib.request.Request(OBHOST.format(b=b, d=d), method="HEAD")
            sz = int(urllib.request.urlopen(req, timeout=30).headers.get("Content-Length", 0))
        except Exception:
            continue
        if 0 < sz <= 250e6:
            ok.append(e)
    ev = pd.DataFrame(ok)
    print(f"available={len(ev)}", flush=True)
    pairs = []
    for s, g in ev.groupby("sym"):
        w, l = g[g.win == 1], g[g.win == 0]
        k = min(len(w), len(l), KPAIR)
        if k:
            pairs += [w.head(k), l.head(k)]
    ev = pd.concat(pairs)
    if len(ev) > CAP:
        ev = ev.groupby("sym").head(KPAIR * 2).iloc[:CAP]
    print(f"events={len(ev)} syms={ev.sym.nunique()} win={ev.win.mean():.2f}", flush=True)
    rows, seen = [], set()
    if os.path.exists(OUT):                      # resume: keep prior rows
        old = pd.read_pickle(OUT)
        rows = old.to_dict("records")
        seen = set(zip(old["sym"], pd.to_datetime(old["ts"], utc=True)))
        print(f"resume: {len(rows)} prior rows", flush=True)
    ev = ev[~ev.apply(lambda e: (e.sym, e.ts) in seen, axis=1)]
    for _, e in ev.iterrows():
        tc = e.ts + pd.Timedelta(hours=1)
        f, err = replay_features(e.sym, tc)
        if f is None:
            print(f"  {e.sym} {e.ts.date()} skip: {err}", flush=True)
            continue
        f.update(sym=e.sym, ts=e.ts, win=e.win)
        rows.append(f)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)} done", flush=True)
            pd.DataFrame(rows).to_pickle(OUT)
    df = pd.DataFrame(rows)
    df.to_pickle(OUT)
    from sklearn.metrics import roc_auc_score
    print(f"\nn={len(df)} win={df.win.mean():.2f}")
    for c in [c for c in df.columns if c.startswith("ob_")]:
        v = df[c].astype(float); mk = np.isfinite(v)
        if mk.sum() < 30 or df.win[mk].nunique() < 2:
            continue
        auc = roc_auc_score(df.win[mk], v[mk])
        dmv = v[mk] - df[mk].groupby("sym")[c].transform("mean")
        print(f"  {c:18s} n={mk.sum():3d} AUC={auc:.3f} demean={roc_auc_score(df.win[mk], dmv):.3f}")
