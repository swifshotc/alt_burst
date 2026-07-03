"""Self-contained 1h klines collector (Bybit primary, Binance fallback).

Fully closed within this repo: no pair_trades (or any external) dependency.
Maintains data/klines_1h/{canon}.pkl.gz for all 114 universe symbols,
incrementally from the last stored bar to the latest CLOSED hour. A missing
symbol bootstraps from FLOOR_MS (2020-01-01) straight off Bybit/Binance.

Schema: open_time, open, high, low, close, volume, turnover, ts (UTC).
usage: PYTHONPATH=. python3 live/adapters/collector.py [sym1 sym2 ...]
"""
from __future__ import annotations
import os, time
import requests
import pandas as pd

LOCAL = os.path.join(os.path.dirname(__file__), "..", "..", "data", "klines_1h")
UNIVERSE_FILE = os.path.join(os.path.dirname(__file__), "..", "universe.txt")
BYBIT = "https://api.bybit.com"
BINANCE = "https://fapi.binance.com"
HOUR_MS = 3_600_000
FLOOR_MS = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
S = requests.Session()
S.headers.update({"User-Agent": "alt-burst-live/0.1"})


def _get(url, params):
    for k in range(6):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1.5 ** k)
    return None


def _finalize(rows):
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "turnover"])
    df["open_time"] = df["open_time"].astype("int64")
    for c in ["open", "high", "low", "close", "volume", "turnover"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)


def bybit_klines(sym, start_ms, interval="60", step_ms=HOUR_MS):
    rows, cur, end = [], start_ms, int(time.time() * 1000)
    while cur < end:
        j = _get(BYBIT + "/v5/market/kline",
                 dict(category="linear", symbol=sym, interval=interval, start=cur, limit=1000))
        lst = (j or {}).get("result", {}).get("list", []) if j else []
        if not lst:
            break
        asc = lst[::-1]
        rows += [r[:7] for r in asc]
        newest = int(asc[-1][0])
        if newest <= cur:
            break
        cur = newest + step_ms
        time.sleep(0.1)
        if len(lst) < 1000:
            break
    return _finalize(rows) if rows else None


def binance_klines(sym, start_ms, interval="1h", step_ms=HOUR_MS):
    rows, cur, end = [], start_ms, int(time.time() * 1000)
    while cur < end:
        data = _get(BINANCE + "/fapi/v1/klines",
                    dict(symbol=sym, interval=interval, startTime=cur, limit=1500))
        if not data:
            break
        for d in data:
            rows.append([d[0], d[1], d[2], d[3], d[4], d[5], d[7]])
        last = data[-1][0]
        if last <= cur:
            break
        cur = last + step_ms
        time.sleep(0.15)
        if len(data) < 1500:
            break
    return _finalize(rows) if rows else None


# timeframe -> (Bybit interval, Binance interval, step ms)
_TF = {"5m": ("5", "5m", 300_000), "15m": ("15", "15m", 900_000), "1h": ("60", "1h", HOUR_MS)}


def fetch_klines_tf(canon, start_ms, tf="15m"):
    """CLOSED klines for a finer timeframe (Bybit primary, Binance fallback) for
    intra-hour entry/exit TIMING. Drops the still-forming bar. Returns a DataFrame
    indexed by ts (UTC) with open/high/low/close, or None."""
    byiv, bniv, step = _TF[tf]
    sym = f"{canon}USDT"
    df = bybit_klines(sym, start_ms, interval=byiv, step_ms=step)
    if df is None or len(df) == 0:
        df = binance_klines(sym, start_ms, interval=bniv, step_ms=step)
    if df is None or len(df) == 0:
        return None
    cutoff = (int(time.time() * 1000) // step) * step      # exclude the forming bar
    df = df[df["open_time"] < cutoff]
    if len(df) == 0:
        return None
    return df.set_index("ts")[["open", "high", "low", "close"]].astype(float)


def _load_local(canon):
    p = os.path.join(LOCAL, f"{canon}.pkl.gz")
    return pd.read_pickle(p) if os.path.exists(p) else None


def update_symbol(canon) -> int:
    """Incrementally update one symbol to the latest closed bar. Returns #new bars."""
    os.makedirs(LOCAL, exist_ok=True)
    df = _load_local(canon)                          # missing -> bootstrap from FLOOR_MS
    start = (int(df["open_time"].max()) + HOUR_MS) if df is not None and len(df) else FLOOR_MS
    sym = f"{canon}USDT"
    new = bybit_klines(sym, start)
    if new is None or len(new) == 0:
        new = binance_klines(sym, start)
    if new is None or len(new) == 0:
        return 0
    merged = (pd.concat([df, new]) if df is not None else new) \
        .drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    # drop the still-forming current hour (keep only closed bars)
    cutoff = (int(time.time() * 1000) // HOUR_MS) * HOUR_MS
    merged = merged[merged["open_time"] < cutoff]
    merged.to_pickle(os.path.join(LOCAL, f"{canon}.pkl.gz"))
    return int((new["open_time"] < cutoff).sum())


def universe():
    """Full symbol universe. Sourced from the committed universe.txt (the only
    record of the 96 HL∩Lighter names), plus any klines already on disk, plus the
    Lighter-only list. This lets a fresh checkout with an empty data/ rebuild the
    complete 114-symbol universe (incl. the BTC clock symbol) from scratch."""
    from live.config import LIGHTER_ONLY_CRYPTO
    base = set(LIGHTER_ONLY_CRYPTO)
    if os.path.isfile(UNIVERSE_FILE):
        with open(UNIVERSE_FILE) as f:
            base |= {ln.strip() for ln in f if ln.strip()}
    if os.path.isdir(LOCAL):
        base |= {f[:-7] for f in os.listdir(LOCAL) if f.endswith(".pkl.gz")}
    return sorted(base)


def run(syms=None):
    os.makedirs(LOCAL, exist_ok=True)   # auto-create data/klines_1h if missing
    syms = syms or universe()
    tot = 0
    for i, c in enumerate(syms):
        try:
            n = update_symbol(c)
            tot += n
            if n:
                print(f"  {c:12s} +{n}")
        except Exception as e:
            print(f"  {c:12s} ERR {e}")
    print(f"collector done: {len(syms)} symbols, {tot} new bars")


# ---- generic finer-TF store (15m signal base) ----
TF_BOOT_DAYS = {"15m": 45, "5m": 20, "1h": None}   # feature windows need ~336 bars


def _tf_dir(tf):
    # 'klines_live_' prefix: must NOT shadow research data/klines_{tf} (dutil reads
    # local-first and would silently see this 45-day store instead of full history)
    return os.path.join(os.path.dirname(__file__), "..", "..", "data", f"klines_live_{tf}")


def update_symbol_tf(canon, tf) -> int:
    """Incrementally update one symbol's {tf} klines to the latest CLOSED bar."""
    byiv, bniv, step = _TF[tf]
    d = _tf_dir(tf)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{canon}.pkl.gz")
    df = pd.read_pickle(p) if os.path.exists(p) else None
    boot_days = TF_BOOT_DAYS.get(tf) or 45
    floor = int((pd.Timestamp.utcnow() - pd.Timedelta(days=boot_days)).timestamp() * 1000)
    start = (int(df["open_time"].max()) + step) if df is not None and len(df) else floor
    sym = f"{canon}USDT"
    new = bybit_klines(sym, start, interval=byiv, step_ms=step)
    if new is None or len(new) == 0:
        new = binance_klines(sym, start, interval=bniv, step_ms=step)
    if new is None or len(new) == 0:
        return 0
    merged = (pd.concat([df, new]) if df is not None else new) \
        .drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    cutoff = (int(time.time() * 1000) // step) * step      # drop forming bar
    merged = merged[merged["open_time"] < cutoff]
    merged = merged.tail(8000).reset_index(drop=True)      # cap store size
    merged.to_pickle(p)
    return int((new["open_time"] < cutoff).sum())


def run_tf(syms=None, tf="15m"):
    syms = syms or universe()
    tot = 0
    for c in syms:
        try:
            n = update_symbol_tf(c, tf)
            tot += n
        except Exception as e:
            print(f"  {c:12s} ERR {e}")
    print(f"collector[{tf}] done: {len(syms)} symbols, {tot} new bars")


if __name__ == "__main__":
    import sys
    run(sys.argv[1:] or None)
