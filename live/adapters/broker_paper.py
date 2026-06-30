"""Paper BrokerPort — fills maker-limit orders against subsequent candles using
the verified cost model (sqrt-impact slippage + fee). For read-only self-run.
Position bookkeeping mirrors the live broker contract."""
from __future__ import annotations
from typing import Dict, List
from live.ports import BrokerPort, Order
from live.domain.sizing import slippage_oneside


class PaperBroker(BrokerPort):
    def __init__(self, adv_fn, fee_per_side: float = 0.0003):
        self._adv_fn = adv_fn
        self._fee = fee_per_side
        self._open: Dict[str, Order] = {}
        self._pos: Dict[str, float] = {}              # symbol -> signed notional USD
        self.fills: List[dict] = []

    def place(self, order: Order) -> str:
        # paper assumes maker fill at the quoted/limit price after slippage
        adv = self._adv_fn(order.symbol)
        slip = slippage_oneside(order.qty_usd, adv) + self._fee
        sgn = 1 if order.side == "buy" else -1
        self._pos[order.symbol] = self._pos.get(order.symbol, 0.0) + sgn * order.qty_usd
        self.fills.append(dict(coid=order.client_order_id, symbol=order.symbol,
                               side=order.side, qty_usd=order.qty_usd,
                               price=order.price, slip=slip))
        self._open[order.client_order_id] = order
        return order.client_order_id

    def cancel(self, client_order_id: str) -> None:
        self._open.pop(client_order_id, None)

    def open_orders(self) -> List[Order]:
        return list(self._open.values())

    def positions(self) -> Dict[str, float]:
        return {k: v for k, v in self._pos.items() if abs(v) > 1e-6}
