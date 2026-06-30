"""Download 1h klines for Lighter-only symbols not already in pair_trades.

Reuses pair_trades download.py fetch helpers. Saves to alt_burst/data/klines_1h/
in the same schema. Bybit preferred, Binance fallback. Symbols with no data
source or insufficient history are skipped.
"""
import os, sys, json, time
import pandas as pd
sys.path.insert(0, "/home/tc/trading/pair_trades/analysis/basic_logic/programs")
import build_universe as bu
import download as dl

OUT = "/home/tc/trading/alt_burst/data/klines_1h"
os.makedirs(OUT, exist_ok=True)
FLOOR = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)

lighter = bu.fetch_lighter()
bybit = bu.fetch_bybit_perp()
binance = bu.fetch_binance_perp()
canon = sorted({bu.canon_from_lighter(s) for s in lighter})
existing = set(f[:-7] for f in os.listdir(
    "/home/tc/trading/pair_trades/analysis/basic_logic/data/klines_1h"))

todo = []
for c in canon:
    if c in existing:
        continue
    b = f"{c}USDT"
    if b in bybit:
        todo.append((c, b, "bybit"))
    elif b in binance:
        todo.append((c, b, "binance"))
print(f"downloading {len(todo)} new lighter-only symbols...")

ok, skip = [], []
for c, b, src in todo:
    try:
        if src == "bybit":
            df = dl.bybit_klines(b, FLOOR, "60", 3_600_000)
        else:
            df = dl.binance_klines(b, FLOOR, "1h", 3_600_000)
    except Exception as e:
        skip.append((c, f"err:{e}")); continue
    if df is None or len(df) < 400:
        skip.append((c, f"short:{0 if df is None else len(df)}")); continue
    df.to_pickle(os.path.join(OUT, f"{c}.pkl.gz"))
    ok.append((c, src, len(df)))
    print(f"  {c:12s} {src:7s} bars={len(df)}")

print(f"\nOK={len(ok)}  skipped={len(skip)}")
print("skipped:", skip)
json.dump({"ok": [o[0] for o in ok]},
          open("/tmp/claude-1000/-home-tc-trading-alt-burst/3c46caab-15a6-4bda-bb9e-bfd14a5b2c1a/scratchpad/new_ok.json", "w"))
