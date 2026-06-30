"""OrderManager — idempotent order lifecycle + partial-fill aggregation.
Reimplemented self-contained (pattern from pair_trades, no import).
Same logical order (venue,symbol,tag) -> same clientOrderId -> never double-sent."""
from __future__ import annotations
from collections import defaultdict
from typing import Dict
from live.ports import BrokerPort, Order, Fill, client_order_id

EPS = 1e-9


class OrderManager:
    def __init__(self, broker: BrokerPort, session: str):
        self.broker = broker
        self.session = session
        self._orders: Dict[str, Order] = {}
        self._submitted: set = set()
        self._filled: Dict[str, float] = defaultdict(float)

    def submit(self, symbol: str, side: str, qty_usd: float, venue: str, tag: str,
               kind: str = "limit", price: float = None) -> str:
        coid = client_order_id(self.session, venue, symbol, tag)
        if coid in self._submitted:                # idempotent
            return coid
        order = Order(symbol, side, qty_usd, venue, kind, price, coid)
        self.broker.place(order)
        self._submitted.add(coid)
        self._orders[coid] = order
        return coid

    def on_fill(self, fill: Fill) -> None:
        self._filled[fill.client_order_id] += fill.qty_usd

    def filled_qty(self, coid: str) -> float:
        return self._filled.get(coid, 0.0)

    def is_complete(self, coid: str) -> bool:
        o = self._orders.get(coid)
        return o is not None and self._filled.get(coid, 0.0) >= o.qty_usd - EPS

    def remaining(self, coid: str) -> float:
        o = self._orders.get(coid)
        return max(0.0, o.qty_usd - self._filled.get(coid, 0.0)) if o else 0.0
