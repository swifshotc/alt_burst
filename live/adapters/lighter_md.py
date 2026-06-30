"""Lighter read-only market data + account adapter (NO fund movement).

Wraps the async lighter SDK behind sync methods using a persistent event loop.
Provides: symbol map (canon->market meta), best bid/ask, funding, account state.
"""
from __future__ import annotations
import asyncio
import re
from dataclasses import dataclass
from typing import Dict, Optional
import lighter

HOST = "https://mainnet.zklighter.elliot.ai"


@dataclass
class MarketMeta:
    canon: str
    lighter_symbol: str
    market_id: int
    price_decimals: int
    size_decimals: int
    min_quote: float
    min_base: float
    maker_fee: float
    taker_fee: float


def _canon_to_lighter_candidates(canon: str):
    yield canon
    if canon.startswith("1000"):
        yield canon[4:]


class LighterMarket:
    def __init__(self, account_index: int):
        self.account_index = account_index
        self._loop = asyncio.new_event_loop()
        self._client = self._loop.run_until_complete(self._mk_client())
        self._order = lighter.OrderApi(self._client)
        self._acct = lighter.AccountApi(self._client)
        self._funding = lighter.FundingApi(self._client)
        self._map: Dict[str, MarketMeta] = {}

    async def _mk_client(self):
        return lighter.ApiClient(lighter.Configuration(host=HOST))

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    # ---- symbol map ----
    def build_symbol_map(self, canons) -> Dict[str, MarketMeta]:
        ob = self._run(self._order.order_book_details())
        lmap = {d.symbol: d for d in ob.order_book_details}
        out = {}
        for c in canons:
            d = next((lmap[x] for x in _canon_to_lighter_candidates(c) if x in lmap), None)
            if d is None:
                continue
            out[c] = MarketMeta(
                canon=c, lighter_symbol=d.symbol, market_id=int(d.market_id),
                price_decimals=int(d.supported_price_decimals),
                size_decimals=int(d.supported_size_decimals),
                min_quote=float(d.min_quote_amount), min_base=float(d.min_base_amount),
                maker_fee=float(d.maker_fee), taker_fee=float(d.taker_fee))
        self._map = out
        return out

    def meta(self, canon: str) -> Optional[MarketMeta]:
        return self._map.get(canon)

    # ---- best bid/ask ----
    def best_prices(self, canon: str):
        m = self._map.get(canon)
        if m is None:
            return None, None
        obo = self._run(self._order.order_book_orders(market_id=m.market_id, limit=1))
        bid = float(obo.bids[0].price) if obo.bids else None
        ask = float(obo.asks[0].price) if obo.asks else None
        return bid, ask

    def spread(self, canon: str) -> Optional[float]:
        bid, ask = self.best_prices(canon)
        if bid and ask and bid > 0:
            return ask / bid - 1.0
        return None

    def funding(self, canon: str) -> Optional[float]:
        try:
            fr = self._run(self._funding.funding_rates())
            for r in fr.funding_rates:
                if getattr(r, "symbol", None) in (canon, self._map.get(canon, MarketMeta(*( [None]*9))).lighter_symbol):
                    return float(r.rate)
        except Exception:
            return None
        return None

    # ---- account (read-only) ----
    def account_state(self) -> dict:
        ac = self._run(self._acct.account(by="index", value=str(self.account_index)))
        a = ac.accounts[0]
        positions = {}
        for p in (a.positions or []):
            positions[getattr(p, "symbol", getattr(p, "market_id", "?"))] = {
                "sign": getattr(p, "sign", None),
                "position": float(getattr(p, "position", 0) or 0),
                "avg_entry": float(getattr(p, "avg_entry_price", 0) or 0),
                "value": float(getattr(p, "position_value", 0) or 0),
            }
        return {"available_balance": float(a.available_balance),
                "collateral": float(a.collateral),
                "total_asset_value": float(a.total_asset_value),
                "positions": positions}

    def active_orders(self, auth: str, market_id: int):
        """Read account's active (resting) orders for a market (read-only)."""
        res = self._run(self._order.account_active_orders(
            authorization=auth, account_index=self.account_index, market_id=market_id))
        return getattr(res, "orders", res)

    def close(self):
        try:
            self._run(self._client.close())
        finally:
            self._loop.close()
