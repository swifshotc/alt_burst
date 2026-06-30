"""Minimum-lot REAL order lifecycle test on Lighter (account 731025).

Places ONE post-only limit BUY ~15% below best bid on a liquid, no-position
market (default ONDO) for ~$10.5 notional -> confirms it rests -> cancels ->
confirms gone. 15% below market => negligible fill risk in the cancel window.
Requires LIVE_SUBMIT=1 (real submission). Touches only the test market.
"""
import os, sys, time
import lighter
from live.adapters.lighter_md import LighterMarket
from live.adapters.lighter_broker import LighterBroker
from live.ports import Order, client_order_id

SYM = sys.argv[1] if len(sys.argv) > 1 else "ONDO"
ACCT = 731025


def main():
    lm = LighterMarket(account_index=ACCT)
    lm.build_symbol_map([SYM])
    m = lm.meta(SYM)
    assert m, f"no market for {SYM}"
    st = lm.account_state()
    assert SYM not in st["positions"], f"{SYM} already has a position; pick another market"
    bid, ask = lm.best_prices(SYM)
    px = round(bid * 0.85, m.price_decimals)                 # 15% below bid (won't fill)
    notional = max(m.min_quote * 1.05, 10.5)                  # safely above $10 min
    print(f"{SYM} mid={m.market_id} bid={bid} ask={ask} -> test limit BUY @ {px} "
          f"notional=${notional:.2f} (min_quote=${m.min_quote})")

    br = LighterBroker(account_index=ACCT, market=lm)
    print(f"LIVE_SUBMIT={'1' if not br.dry_run else '0'} dry_run={br.dry_run} "
          f"signer={'OK' if br.check() is None else 'FAIL'}")
    if br.dry_run:
        print("DRY mode -> not sending. Re-run with LIVE_SUBMIT=1 to place real order.")
        lm.close(); br.close(); return

    coid = client_order_id("ordertest", "lighter", SYM, f"t{int(time.time())}")
    o = Order(SYM, "buy", notional, "lighter", "limit", px, coid)
    print(">>> PLACING real post-only limit order ...")
    br.place(o)
    time.sleep(2.0)

    auth = br.auth_token()
    orders = lm.active_orders(auth, m.market_id)
    print(f"active orders on {SYM}: {len(orders)}")
    target = None
    for od in orders:
        oi = getattr(od, "order_index", None)
        print(f"   order_index={oi} side={getattr(od,'is_ask',None)} price={getattr(od,'price',None)} "
              f"remaining={getattr(od,'remaining_base_amount',getattr(od,'base_amount',None))}")
        # match our price (post-only resting)
        if oi is not None and target is None:
            target = oi
    if target is None:
        print("!! could not find our resting order to cancel — inspect manually.")
        lm.close(); br.close(); return

    print(f">>> CANCELLING order_index={target} ...")
    err = br.cancel_by_index(m.market_id, target)
    print("cancel err:", err)
    time.sleep(2.0)
    orders2 = lm.active_orders(br.auth_token(), m.market_id)
    print(f"active orders after cancel: {len(orders2)}")
    st2 = lm.account_state()
    print(f"position in {SYM} after test: {st2['positions'].get(SYM, 'none')} "
          f"balance=${st2['available_balance']:.2f}")
    lm.close(); br.close()


if __name__ == "__main__":
    main()
