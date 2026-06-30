"""Download Binance futures 5min metrics (OI + taker buy/sell flow + L/S ratio)
for every (sym, date) spanning each base trade's [entry, exit] window. Cheap
(~12KB/day). Used by micro_timing.py to test microstructure ENTRY/EXIT timing.
"""
import os, io, zipfile, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, dutil
warnings.filterwarnings("ignore")
import glob
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MET = os.path.join(DATA, "micro", "metrics"); os.makedirs(MET, exist_ok=True)
BASE = "https://data.binance.vision/data/futures/um/daily/metrics/{b}/{b}-metrics-{d}.zip"
BMAP = lambda s: s + "USDT"
TR = glob.glob("/tmp/claude-*/**/base_trades.pkl", recursive=True)[0]

def path(sym, date):
    return os.path.join(MET, f"{BMAP(sym)}-{date}.csv")

def dl(args):
    sym, date = args; fn = path(sym, date)
    if os.path.exists(fn):
        return 0
    try:
        raw = urllib.request.urlopen(BASE.format(b=BMAP(sym), d=date), timeout=40).read()
        z = zipfile.ZipFile(io.BytesIO(raw)); open(fn, "wb").write(z.read(z.namelist()[0]))
        return 1
    except Exception:
        open(fn, "wb").write(b""); return -1

tr = pd.read_pickle(TR)
jobs = set()
for _, r in tr.iterrows():
    d0 = r["ts"].date(); d1 = r["exit_ts"].date()
    for d in pd.date_range(d0, d1, freq="D"):
        jobs.add((r["sym"], str(d.date())))
jobs = sorted(jobs)
print(f"metrics: {len(jobs)} (sym,date) to fetch")
ok = miss = 0
with ThreadPoolExecutor(max_workers=16) as ex:
    for i, r in enumerate(ex.map(dl, jobs)):
        ok += (r == 1); miss += (r == -1)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(jobs)} new={ok} miss={miss}")
have = sum(os.path.getsize(path(s, d)) > 0 for s, d in jobs)
print(f"done: files_with_data={have}/{len(jobs)} ({have/len(jobs)*100:.0f}%)")
