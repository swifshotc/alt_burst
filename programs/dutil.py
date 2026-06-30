"""Shared data utilities for alt_burst burst-prediction research.

Reuses the data collected by ../pair_trades (klines/oi/funding/flow/orderbook).
All series are indexed by UTC timestamp (ts), aligned to bar open_time.
"""
import os
import functools
import numpy as np
import pandas as pd

PT = "/home/tc/trading/pair_trades/analysis/basic_logic/data"
# local store for Lighter-only (HL-absent) crypto symbols downloaded by this project
LOCAL = os.path.join(os.path.dirname(__file__), "..", "data")


def universe():
    return pd.read_csv(os.path.join(PT, "universe.csv"))


def symbols(tf="1h"):
    """Union of pair_trades klines and this project's local klines (1h)."""
    s = set(f[:-7] for f in os.listdir(os.path.join(PT, f"klines_{tf}")) if f.endswith(".pkl.gz"))
    ld = os.path.join(LOCAL, f"klines_{tf}")
    if os.path.isdir(ld):
        s |= set(f[:-7] for f in os.listdir(ld) if f.endswith(".pkl.gz"))
    return sorted(s)


@functools.lru_cache(maxsize=512)
def klines(sym, tf="1h"):
    """OHLCV indexed by ts (UTC). Columns: open,high,low,close,volume,turnover.
    Local (Lighter-only) store takes precedence, then pair_trades."""
    p = os.path.join(LOCAL, f"klines_{tf}", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        p = os.path.join(PT, f"klines_{tf}", f"{sym}.pkl.gz")
    df = pd.read_pickle(p)
    df = df.set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[["open", "high", "low", "close", "volume", "turnover"]].astype(float)


@functools.lru_cache(maxsize=512)
def oi(sym):
    p = os.path.join(PT, "oi", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        return None
    df = pd.read_pickle(p).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df["oi"].astype(float)


@functools.lru_cache(maxsize=512)
def funding(sym):
    p = os.path.join(PT, "funding", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        return None
    df = pd.read_pickle(p).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df["fundingRate"].astype(float)


@functools.lru_cache(maxsize=512)
def flow(sym):
    """Hourly trade-flow features (ofi, big_share, buy/sell quote, etc.)."""
    p = os.path.join(PT, "flow_1h", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        return None
    df = pd.read_pickle(p).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype(float)


def has_orderbook(sym):
    return os.path.exists(os.path.join(PT, "orderbook_1h", f"{sym}.pkl.gz"))


@functools.lru_cache(maxsize=512)
def orderbook(sym):
    p = os.path.join(PT, "orderbook_1h", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        return None
    df = pd.read_pickle(p).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype(float)
