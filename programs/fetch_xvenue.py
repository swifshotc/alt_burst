"""Part 2: fetch 1h PERP klines from Gate.io / OKX / Bitget / MEXC for the
114-universe, from 2023-01-01 (matches integrated-BT window).
Saves data/klines_x/{exch}/{CANON}.pkl.gz  (ts index, ohlcv + turnover).
usage: EXCH=gate|okx|bitget|mexc python fetch_xvenue.py
Canon '1000PEPE' maps to venue-native naming (PEPE with 1000x price adj NOT
applied — we only use returns/volume ratios, so raw venue series is fine;
volume scale differences are handled by share-of-total features).
"""
import os, sys, time
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
import dutil

EXCH = os.environ["EXCH"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "klines_x", EXCH)
os.makedirs(OUT, exist_ok=True)
T0 = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp())
HOUR = 3600


def base(canon):
    return canon[4:] if canon.startswith("1000") else canon


def get(url, params, retries=3):
    for k in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (404, 400):
                return None
        except Exception:
            pass
        time.sleep(1 + k)
    return None


def fetch_gate(canon):
    # gate 1h limited to most recent 10000 points
    rows, cur = [], max(T0, int(time.time()) - 9500 * HOUR)
    while True:
        j = get("https://api.gateio.ws/api/v4/futures/usdt/candlesticks",
                dict(contract=f"{base(canon)}_USDT", interval="1h", limit=1999, **{"from": cur}))
        if not j or not isinstance(j, list) or len(j) == 0:
            break
        for d in j:
            rows.append([int(d["t"]), d["o"], d["h"], d["l"], d["c"], d["v"], d.get("sum", 0)])
        last = int(j[-1]["t"])
        if last <= cur or len(j) < 500:
            break
        cur = last + HOUR
        time.sleep(0.12)
    return rows


def fetch_okx(canon):
    rows = []
    after = None
    inst = f"{base(canon)}-USDT-SWAP"
    while True:
        p = dict(instId=inst, bar="1H", limit=100)
        if after:
            p["after"] = after
        j = get("https://www.okx.com/api/v5/market/history-candles", p)
        if not j or j.get("code") != "0" or not j.get("data"):
            break
        d = j["data"]  # newest first
        for x in d:
            ts = int(x[0]) // 1000
            if ts < T0:
                break
            rows.append([ts, x[1], x[2], x[3], x[4], x[5], x[7]])
        oldest = int(d[-1][0])
        if oldest // 1000 < T0 or len(d) < 100:
            break
        after = oldest
        time.sleep(0.12)
    return rows


def fetch_bitget(canon):
    rows = []
    end = int(time.time() * 1000)
    while True:
        j = get("https://api.bitget.com/api/v2/mix/market/history-candles",
                dict(symbol=f"{base(canon)}USDT", productType="usdt-futures",
                     granularity="1H", limit=200, endTime=end))
        if not j or j.get("code") != "00000" or not j.get("data"):
            break
        d = j["data"]  # oldest first within page
        for x in d:
            ts = int(x[0]) // 1000
            if ts >= T0:
                rows.append([ts, x[1], x[2], x[3], x[4], x[5], x[6]])
        oldest = int(d[0][0])
        if oldest // 1000 < T0 or len(d) < 200:
            break
        end = oldest - 1
        time.sleep(0.15)
    return rows


def fetch_mexc(canon):
    rows, cur = [], T0
    now = int(time.time())
    while cur < now:
        j = get(f"https://contract.mexc.com/api/v1/contract/kline/{base(canon)}_USDT",
                dict(interval="Min60", start=cur, end=cur + 2000 * HOUR))
        d = (j or {}).get("data") or {}
        ts = d.get("time") or []
        if not ts:
            if j is None:            # 404 = no such contract
                break
            cur += 2000 * HOUR       # empty pre-listing window: advance
            time.sleep(0.2)
            continue
        for i in range(len(ts)):
            rows.append([ts[i], d["open"][i], d["high"][i], d["low"][i],
                         d["close"][i], d["vol"][i], d["amount"][i]])
        if ts[-1] <= cur:
            break
        cur = ts[-1] + HOUR
        if len(ts) < 100:
            break
        time.sleep(0.2)
    return rows


F = dict(gate=fetch_gate, okx=fetch_okx, bitget=fetch_bitget, mexc=fetch_mexc)[EXCH]

if __name__ == "__main__":
    ok = miss = 0
    for c in dutil.symbols():
        f = os.path.join(OUT, f"{c}.pkl.gz")
        if os.path.exists(f):
            continue
        try:
            rows = F(c)
        except Exception as e:
            print(f"  {c} ERR {e}", flush=True)
            rows = []
        if len(rows) < 500:
            miss += 1
            continue
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
        df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="s", utc=True)
        df = df.drop_duplicates("ts").set_index("ts").sort_index().astype(float).iloc[:-1]
        df.to_pickle(f)
        ok += 1
        if ok % 10 == 0:
            print(f"  [{EXCH}] {ok} saved (last {c} bars={len(df)})", flush=True)
    print(f"[{EXCH}] DONE ok={ok} miss={miss}", flush=True)
