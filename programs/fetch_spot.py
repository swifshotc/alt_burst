"""Download 1h SPOT klines for all 114 universe symbols.

Bybit spot preferred, Binance spot fallback. Saves data/klines_spot_1h/{SYM}.pkl.gz
same schema as perp klines (ts index, open/high/low/close/volume/turnover).
Canon symbol -> spot pair: 1000X perp names map to raw spot names (1000PEPE -> PEPEUSDT).
"""
import os, sys, time
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import dutil

OUT = "/home/tc/trading/alt_burst/data/klines_spot_1h"
os.makedirs(OUT, exist_ok=True)
FLOOR = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
BAR_MS = 3_600_000


def spot_name(canon):
    return canon[4:] if canon.startswith("1000") else canon


def to_df(rows):
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    df = df.drop_duplicates("ts").set_index("ts").sort_index().astype(float)
    return df.iloc[:-1]  # drop forming bar


def bybit_spot(sym):
    rows, cur = [], FLOOR
    while True:
        r = requests.get("https://api.bybit.com/v5/market/kline",
                         params=dict(category="spot", symbol=sym, interval="60",
                                     start=cur, limit=1000), timeout=15).json()
        lst = r.get("result", {}).get("list", [])
        if not lst:
            break
        asc = lst[::-1]
        rows += asc
        newest = int(asc[-1][0])
        if newest <= cur or len(lst) < 1000:
            break
        cur = newest + BAR_MS
        time.sleep(0.12)
    return to_df(rows)


def binance_spot(sym):
    rows, cur = [], FLOOR
    while True:
        r = requests.get("https://api.binance.com/api/v3/klines",
                         params=dict(symbol=sym, interval="1h", startTime=cur, limit=1000),
                         timeout=15)
        if r.status_code != 200:
            break
        data = r.json()
        if not data:
            break
        rows += [[d[0], d[1], d[2], d[3], d[4], d[5], d[7]] for d in data]
        last = data[-1][0]
        if last <= cur or len(data) < 1000:
            break
        cur = last + BAR_MS
        time.sleep(0.15)
    return to_df(rows)


if __name__ == "__main__":
    syms = dutil.symbols()
    ok, miss = [], []
    for c in syms:
        f = os.path.join(OUT, f"{c}.pkl.gz")
        if os.path.exists(f):
            continue
        pair = spot_name(c) + "USDT"
        df = None
        try:
            df = bybit_spot(pair)
            src = "bybit"
        except Exception as e:
            print(c, "bybit err", e)
        if df is None or len(df) < 200:
            try:
                df = binance_spot(pair)
                src = "binance"
            except Exception as e:
                print(c, "binance err", e)
        if df is None or len(df) < 200:
            miss.append(c)
            print(f"  {c:12s} MISSING")
            continue
        df.to_pickle(f)
        ok.append(c)
        print(f"  {c:12s} {src:7s} bars={len(df)} {df.index[0].date()}..{df.index[-1].date()}", flush=True)
    print(f"\nOK={len(ok)} MISS={len(miss)}: {miss}")
