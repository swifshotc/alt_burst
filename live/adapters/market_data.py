"""MarketDataPort implementation: candles from local KlinesStore, ADV from the
precomputed liquidity table, spread/funding from Lighter (live)."""
from __future__ import annotations
import os
from typing import Optional
import pandas as pd
from live.adapters.klines_store import KlinesStore

ADV_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "adv.pkl.gz")


class MarketData:
    def __init__(self, store: KlinesStore, lighter_market=None):
        self.store = store
        self.lm = lighter_market
        try:
            self._adv = pd.read_pickle(ADV_PATH).set_index("sym")["adv_hr"].to_dict()
        except Exception:
            self._adv = {}

    def candles(self, symbol: str, tf: str, as_of: Optional[pd.Timestamp] = None,
                n: Optional[int] = None) -> pd.DataFrame:
        df = self.store.get(symbol)
        if df is None:
            return None
        if as_of is not None:
            df = df[df.index <= as_of]
        if n is not None:
            df = df.tail(n)
        return df

    def mark_price(self, symbol: str) -> Optional[float]:
        """Live mid from Lighter best bid/ask for intra-hour breakout/trail checks;
        falls back to the last closed-bar close when the venue is unavailable."""
        if self.lm is not None:
            try:
                bid, ask = self.lm.best_prices(symbol)
                if bid and ask:
                    return 0.5 * (bid + ask)
                if ask:
                    return float(ask)
                if bid:
                    return float(bid)
            except Exception:
                pass
        df = self.store.get(symbol)
        return float(df["close"].iloc[-1]) if df is not None and len(df) else None

    def timing_candles(self, symbol: str, since_ts) -> Optional[pd.DataFrame]:
        """CLOSED 15m bars from `since_ts` for entry/exit decisions — the SAME
        source & timeframe as the causal backtest (timing_bt.py). Served from the
        local 15m signal store (refreshed every tick); API fetch as fallback."""
        since = pd.Timestamp(since_ts)
        df = self.store.get(symbol)
        if df is not None and len(df) and df.index[0] <= since:
            return df[df.index >= since]
        from live.adapters import collector
        start_ms = int(since.timestamp() * 1000)
        try:
            return collector.fetch_klines_tf(symbol, start_ms, "15m")
        except Exception:
            return None

    def adv_hourly(self, symbol: str) -> float:
        return float(self._adv.get(symbol, 1e3))

    def funding(self, symbol: str, venue: str = "lighter",
                as_of: Optional[pd.Timestamp] = None) -> float:
        return self.lm.funding(symbol) if self.lm else 0.0

    def spread(self, symbol: str, venue: str = "lighter") -> float:
        return self.lm.spread(symbol) if self.lm else 0.0

    def min_notional(self, symbol: str) -> float:
        if self.lm and self.lm.meta(symbol):
            return self.lm.meta(symbol).min_quote
        return 0.0
