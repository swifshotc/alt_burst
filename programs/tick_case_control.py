"""H-C: tick-level case-control on FIRED trades (champion top-1% picks).
Question: among trades the model already fires, does pre-entry TICK microstructure
(size-resolved taker aggression, whale prints, spot vs perp) separate winners
from losers? If yes -> direct top-1% precision / PNL lever.

Design: within-symbol paired sample of win (net>0) vs lose fired trades
(tick era 2023-06+). For each event, fire time tc = ts+1h; features from
Bybit PERP tick in [tc-24h, tc) (+ last-4h sub-window), and Bybit SPOT tick
where available. Output: data/micro/tick_events.pkl.gz (one row per event).
Analysis pass prints per-feature win-vs-lose AUC (raw + symbol-demeaned).
"""
import os, sys, io, gzip
import numpy as np, pandas as pd, requests

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE = os.path.join(DATA, "micro", "ticks_cache")
OUT = os.path.join(DATA, "micro", "tick_events.pkl.gz")
os.makedirs(CACHE, exist_ok=True)
MAX_PAIRS_PER_SYM = 6
TOTAL_CAP = 400


def fetch(url, dest):
    if os.path.exists(dest):
        return dest
    r = requests.get(url, timeout=60)
    if r.status_code != 200 or not r.content[:2] == b"\x1f\x8b":
        return None
    with open(dest, "wb") as f:
        f.write(r.content)
    return dest


def load_perp_day(sym, date):
    dest = os.path.join(CACHE, f"P_{sym}_{date}.csv.gz")
    f = fetch(f"https://public.bybit.com/trading/{sym}USDT/{sym}USDT{date}.csv.gz", dest)
    if f is None:
        return None
    df = pd.read_csv(f, usecols=["timestamp", "side", "size", "price", "grossValue"])
    df["ts"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["notional"] = df["size"] * df["price"]
    return df[["ts", "side", "price", "notional"]]


def load_spot_day(sym, date):
    dest = os.path.join(CACHE, f"S_{sym}_{date}.csv.gz")
    f = fetch(f"https://public.bybit.com/spot/{sym}USDT/{sym}USDT_{date}.csv.gz", dest)
    if f is None:
        return None
    df = pd.read_csv(f)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["side"] = df["side"].str.capitalize()
    df["notional"] = df["price"] * df["volume"]
    return df[["ts", "side", "price", "notional"]]


def days_needed(t0, t1):
    d = pd.date_range(t0.floor("D"), t1.floor("D"), freq="D")
    return [x.strftime("%Y-%m-%d") for x in d]


def window(sym, t0, t1, loader):
    parts = []
    for d in days_needed(t0, t1):
        df = loader(sym, d)
        if df is not None:
            parts.append(df)
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["ts"] >= t0) & (df["ts"] < t1)]
    return df if len(df) > 50 else None


def agg_feats(df, prefix):
    """size-resolved aggression features on one tick window."""
    out = {}
    b = df["side"] == "Buy"
    tot = df["notional"].sum()
    out[f"{prefix}_buy_share"] = df.loc[b, "notional"].sum() / (tot + 1e-9)
    thr = df["notional"].quantile(0.95)
    big = df[df["notional"] >= thr]
    bb = big["side"] == "Buy"
    bs = big["notional"].sum()
    out[f"{prefix}_big_imb"] = (big.loc[bb, "notional"].sum() - big.loc[~bb, "notional"].sum()) / (bs + 1e-9)
    small = df[df["notional"] < df["notional"].quantile(0.5)]
    sb = small["side"] == "Buy"
    ss = small["notional"].sum()
    out[f"{prefix}_small_imb"] = (small.loc[sb, "notional"].sum() - small.loc[~sb, "notional"].sum()) / (ss + 1e-9)
    # activity + size trends: 2nd half vs 1st half
    mid = df["ts"].iloc[0] + (df["ts"].iloc[-1] - df["ts"].iloc[0]) / 2
    h1, h2 = df[df["ts"] < mid], df[df["ts"] >= mid]
    out[f"{prefix}_cnt_trend"] = len(h2) / (len(h1) + 1)
    out[f"{prefix}_size_trend"] = h2["notional"].mean() / (h1["notional"].mean() + 1e-9)
    out[f"{prefix}_top10_share"] = df["notional"].nlargest(10).sum() / (tot + 1e-9)
    # price-flow divergence: signed notional imbalance vs realized return
    ret = df["price"].iloc[-1] / df["price"].iloc[0] - 1
    imb = (df.loc[b, "notional"].sum() - df.loc[~b, "notional"].sum()) / (tot + 1e-9)
    out[f"{prefix}_absorb"] = imb - np.tanh(ret * 20)  # buy pressure not moving price = absorption
    return out


def event_feats(canon, tc):
    sym = canon  # Bybit perp naming == canon+USDT (incl 1000-prefixed)
    p24 = window(sym, tc - pd.Timedelta(hours=24), tc, load_perp_day)
    if p24 is None:
        return None
    out = agg_feats(p24, "p24")
    p4 = p24[p24["ts"] >= tc - pd.Timedelta(hours=4)]
    if len(p4) > 30:
        out.update(agg_feats(p4, "p4"))
    spot = canon[4:] if canon.startswith("1000") else canon
    s24 = window(spot, tc - pd.Timedelta(hours=24), tc, load_spot_day)
    if s24 is not None:
        out.update(agg_feats(s24, "s24"))
        out["sp_vol_ratio"] = s24["notional"].sum() / (p24["notional"].sum() + 1e-9)
        # spot share trend: last 8h vs first 16h of the day window
        cut = tc - pd.Timedelta(hours=8)
        sr_late = s24.loc[s24.ts >= cut, "notional"].sum() / (p24.loc[p24.ts >= cut, "notional"].sum() + 1e-9)
        sr_early = s24.loc[s24.ts < cut, "notional"].sum() / (p24.loc[p24.ts < cut, "notional"].sum() + 1e-9)
        out["sp_ratio_trend"] = sr_late / (sr_early + 1e-9)
    return out


if __name__ == "__main__":
    tr = pd.read_pickle(os.path.join(DATA, "trades_H48_q0.99.pkl.gz"))
    tr = tr[tr["ts"] >= pd.Timestamp("2023-06-01", tz="UTC")].copy()
    tr["win"] = (tr["net"] > 0).astype(int)
    # within-symbol pairing
    ev = []
    for s, g in tr.groupby("sym"):
        w, l = g[g.win == 1], g[g.win == 0]
        k = min(len(w), len(l), MAX_PAIRS_PER_SYM)
        if k == 0:
            continue
        ev.append(w.sample(k, random_state=0))
        ev.append(l.sample(k, random_state=0))
    ev = pd.concat(ev).sort_values(["sym", "ts"])
    if len(ev) > TOTAL_CAP:
        keep = ev.groupby("sym").head(MAX_PAIRS_PER_SYM * 2)
        ev = keep.iloc[:TOTAL_CAP]
    print(f"events={len(ev)} syms={ev.sym.nunique()} winrate={ev.win.mean():.2f}", flush=True)

    rows, done = [], 0
    cur_sym = None
    for _, e in ev.iterrows():
        if e.sym != cur_sym and cur_sym is not None:
            for f in os.listdir(CACHE):  # free disk per symbol
                os.remove(os.path.join(CACHE, f))
        cur_sym = e.sym
        tc = e.ts + pd.Timedelta(hours=1)
        try:
            f = event_feats(e.sym, tc)
        except Exception as ex:
            print(f"  {e.sym} {e.ts} ERR {ex}", flush=True)
            continue
        if f is None:
            continue
        f.update(sym=e.sym, ts=e.ts, win=e.win, net=e.net)
        rows.append(f)
        done += 1
        if done % 25 == 0:
            print(f"  {done} events done", flush=True)
            pd.DataFrame(rows).to_pickle(OUT)
    df = pd.DataFrame(rows)
    df.to_pickle(OUT)
    print(f"saved {len(df)} events -> {OUT}", flush=True)

    # --- analysis: per-feature AUC win vs lose ---
    from sklearn.metrics import roc_auc_score
    feats = [c for c in df.columns if c not in ("sym", "ts", "win", "net")]
    print(f"\nwin={df.win.mean():.2f} n={len(df)}")
    for c in feats:
        v = df[c].astype(float)
        mk = np.isfinite(v)
        if mk.sum() < 60 or df.win[mk].nunique() < 2:
            continue
        auc = roc_auc_score(df.win[mk], v[mk])
        dm = v[mk] - df[mk].groupby("sym")[c].transform("mean")
        auc_dm = roc_auc_score(df.win[mk], dm)
        print(f"  {c:18s} n={mk.sum():3d} AUC={auc:.3f} symDemeanAUC={auc_dm:.3f}")
