"""Lighter broker adapter via SignerClient.

SAFETY: real submission is gated behind LIVE_SUBMIT=1. By default place() only
CONSTRUCTS + SIGNS the order (sign_create_order) and returns the signed tx
WITHOUT sending it to the chain -> NO fund movement. Flip LIVE_SUBMIT=1 only
after explicit confirmation to actually transmit (create_order/send_tx).
"""
from __future__ import annotations
import os, asyncio, hashlib
from typing import Dict, List, Optional
import lighter
from live.ports import Order
from live.adapters.lighter_md import LighterMarket, HOST

LIVE_SUBMIT = os.environ.get("LIVE_SUBMIT", "0") == "1"
API_KEY_INDEX = int(os.environ.get("LIGHTER_API_KEY_INDEX", "4"))


def _coid_int(client_order_id: str) -> int:
    """Lighter needs an integer client_order_index; derive stable int from our id."""
    return int(hashlib.sha1(client_order_id.encode()).hexdigest()[:12], 16) % (10 ** 9)


class LighterBroker:
    def __init__(self, account_index: int, market: LighterMarket, dry_run: bool = None):
        self.account_index = account_index
        self.market = market
        self.dry_run = (not LIVE_SUBMIT) if dry_run is None else dry_run
        self._loop = asyncio.new_event_loop()
        key = os.environ.get("lighter_api")
        if not key:
            raise RuntimeError("env 'lighter_api' not set (source the export line)")

        async def _mk():           # SignerClient init creates aiohttp session -> needs loop
            return lighter.SignerClient(url=HOST, account_index=account_index,
                                        api_private_keys={API_KEY_INDEX: key})
        self.signer = self._loop.run_until_complete(_mk())
        self._submitted = set()
        self.dry_orders: List[dict] = []

    def check(self) -> Optional[str]:
        """Validate signer/keys (no fund movement). Returns error string or None."""
        err = self.signer.check_client()
        return None if err is None else str(err)

    def _scale(self, canon: str, price: float, notional: float):
        m = self.market.meta(canon)
        if m is None:
            raise ValueError(f"no market meta for {canon}")
        price_int = round(price * (10 ** m.price_decimals))
        qty_base = notional / price
        base_int = round(qty_base * (10 ** m.size_decimals))
        return m, price_int, base_int

    def place(self, order: Order) -> str:
        """Construct+sign. Sends ONLY if not dry_run (gated by LIVE_SUBMIT)."""
        coid = order.client_order_id
        if coid in self._submitted:
            return coid
        m, price_int, base_int = self._scale(order.symbol, order.price, order.qty_usd)
        is_ask = (order.side == "sell")
        # MARKET (taker IOC): the price field is a slippage CAP, not the fill price.
        # Using the breakout level would sit below the ask and never fill, so set it
        # through the book (best ask*(1+cap) for buys, best bid*(1-cap) for sells).
        if order.kind != "limit":
            bid, ask = self.market.best_prices(order.symbol)
            ref_px = ask if order.side == "buy" else bid
            if ref_px:
                cap = 1.0 + (0.03 if order.side == "buy" else -0.03)
                price_int = round(ref_px * cap * (10 ** m.price_decimals))
        tif = (self.signer.ORDER_TIME_IN_FORCE_POST_ONLY if order.kind == "limit"
               else self.signer.ORDER_TIME_IN_FORCE_IMMEDIATE_OR_CANCEL)
        otype = (self.signer.ORDER_TYPE_LIMIT if order.kind == "limit"
                 else self.signer.ORDER_TYPE_MARKET)
        # order_expiry: GTC default (-1, 28d) is INVALID for IOC/market -> use the
        # IOC expiry (0). POST_ONLY limits keep the 28d default.
        expiry = (self.signer.DEFAULT_28_DAY_ORDER_EXPIRY if order.kind == "limit"
                  else self.signer.DEFAULT_IOC_EXPIRY)
        args = dict(market_index=m.market_id, client_order_index=_coid_int(coid),
                    base_amount=base_int, price=price_int, is_ask=is_ask,
                    order_type=otype, time_in_force=tif, order_expiry=expiry)
        if self.dry_run:
            res = self.signer.sign_create_order(**args)       # SIGN ONLY, no send
            err = res[-1]
            self.dry_orders.append(dict(coid=coid, symbol=order.symbol, side=order.side,
                                        qty_usd=order.qty_usd, price=order.price,
                                        base_amount=base_int, price_int=price_int,
                                        signed=(err is None), err=str(err) if err else None))
        else:                                                  # LIVE: sign + send (FUNDS!)
            res = self._loop.run_until_complete(self.signer.create_order(**args))
            err = res[-1]
            if err is not None:
                raise RuntimeError(f"lighter create_order failed: {err}")
        self._submitted.add(coid)
        return coid

    def set_leverage(self, market_index: int, leverage: int, cross: bool = True):
        """Set per-market leverage (cross margin default). No fund movement;
        changes margin requirement so each position uses less collateral."""
        mode = (self.signer.CROSS_MARGIN_MODE if cross else self.signer.ISOLATED_MARGIN_MODE)
        res = self._loop.run_until_complete(
            self.signer.update_leverage(market_index=market_index, margin_mode=mode,
                                        leverage=leverage))
        return res[-1]   # err or None

    def auth_token(self) -> str:
        res = self.signer.create_auth_token_with_expiry()
        return res[0] if isinstance(res, tuple) else res

    def cancel_all_market(self, market_index: int):
        """Cancel all OUR resting orders on a market (safe: we avoid markets with
        external positions, so only our orders rest here). Used before a forced close."""
        import time as _t
        res = self._loop.run_until_complete(self.signer.cancel_all_orders(
            time_in_force=self.signer.CANCEL_ALL_TIF_IMMEDIATE,
            timestamp_ms=int(_t.time() * 1000) + 60_000,
            cancel_all_market_index=market_index))
        return res[-1]

    def market_close(self, market_index: int, base_amount_int: int, is_long: bool,
                     coid_int: int, avg_exec_price_int: int):
        """Reduce-only market order to flatten a position (time-stop). is_long=True
        means we hold long -> sell to close. avg_exec_price_int is the slippage cap
        (price-scaled int): for a long-close (sell) it is the worst/lowest accepted
        price; 0 NEVER fills (it means 'sell at >=0' which crosses nothing on IOC)."""
        res = self._loop.run_until_complete(self.signer.create_market_order(
            market_index=market_index, client_order_index=coid_int,
            base_amount=base_amount_int, avg_execution_price=avg_exec_price_int,
            is_ask=is_long, reduce_only=True))
        return res[-1]

    def cancel_by_index(self, market_index: int, order_index: int):
        """Cancel a single resting order by its exchange order_index (LIVE)."""
        res = self._loop.run_until_complete(
            self.signer.cancel_order(market_index=market_index, order_index=order_index))
        return res[-1]   # err or None

    def cancel(self, client_order_id: str) -> None:
        pass  # engine-level cancel wires via cancel_by_index at integration time

    def open_orders(self) -> List[Order]:
        return []

    def positions(self) -> Dict[str, float]:
        st = self.market.account_state()
        return {k: v.get("value", 0.0) for k, v in st["positions"].items()}

    def close(self):
        try:
            self._loop.close()
        except Exception:
            pass
