"""Local klines store (self-contained). Reads {sym}.pkl.gz from the in-repo
data/klines_1h directory, which the collector (adapters/collector) keeps fresh
from Bybit/Binance. Fully closed within this repo — no external dependency.
"""
from __future__ import annotations
import os
import functools
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
LOCAL = os.path.join(DATA, "klines_1h")


class KlinesStore:
    def __init__(self, dirs=None, tf=None):
        if dirs is None:
            dirs = [os.path.join(DATA, f"klines_live_{tf}")] if tf else [LOCAL]
        self.dirs = dirs

    def _path(self, sym):
        for d in self.dirs:
            p = os.path.join(d, f"{sym}.pkl.gz")
            if os.path.exists(p):
                return p
        return None

    def symbols(self):
        s = set()
        for d in self.dirs:
            if os.path.isdir(d):
                s |= {f[:-7] for f in os.listdir(d) if f.endswith(".pkl.gz")}
        return sorted(s)

    @functools.lru_cache(maxsize=512)
    def get(self, sym) -> pd.DataFrame:
        p = self._path(sym)
        if p is None:
            return None
        df = pd.read_pickle(p).set_index("ts").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df[["open", "high", "low", "close", "volume", "turnover"]].astype(float)
