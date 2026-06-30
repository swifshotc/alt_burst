"""Ports (Protocols) — abstractions the live app depends on (DIP).

Reimplemented self-contained (NOT imported from pair_trades). Adapters implement
these for real exchanges (HL/Lighter), paper, or sim/backtest.
Deterministic clientOrderId gives idempotency across restarts (no double-send).
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol
import pandas as pd


@dataclass
class Order:
    symbol: str
    side: str                  # "buy" | "sell"
    qty_usd: float             # notional (USD)
    venue: str                 # "hyperliquid" | "lighter" | "paper"
    kind: str = "limit"        # "limit" (maker chase) | "market"
    price: Optional[float] = None
    client_order_id: str = ""


@dataclass
class Fill:
    client_order_id: str
    symbol: str
    side: str
    qty_usd: float
    price: float


def client_order_id(session: str, venue: str, symbol: str, tag: str) -> str:
    """Deterministic idempotency key: same logical order -> same id."""
    return hashlib.sha1(f"{session}|{venue}|{symbol}|{tag}".encode()).hexdigest()[:24]


class MarketDataPort(Protocol):
    def candles(self, symbol: str, tf: str, as_of: Optional[pd.Timestamp] = None,
                n: Optional[int] = None) -> pd.DataFrame:
        """ts-indexed OHLCV up to as_of (causal), last n bars."""
        ...

    def adv_hourly(self, symbol: str) -> float:
        """median hourly quote turnover (USD) — liquidity for capacity gate."""
        ...

    def funding(self, symbol: str, venue: str,
                as_of: Optional[pd.Timestamp] = None) -> float: ...

    def spread(self, symbol: str, venue: str) -> float: ...


class BrokerPort(Protocol):
    def place(self, order: Order) -> str: ...
    def cancel(self, client_order_id: str) -> None: ...
    def open_orders(self) -> List[Order]: ...
    def positions(self) -> Dict[str, float]: ...     # symbol -> signed notional USD


class AccountPort(Protocol):
    def equity(self) -> float: ...
    def positions(self) -> pd.DataFrame: ...          # symbol, side, notional, entry


class Clock(Protocol):
    def now(self) -> pd.Timestamp: ...                # UTC
