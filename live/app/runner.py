"""Live runner — one hourly tick of the burst strategy on Lighter (REAL orders
when LIVE_SUBMIT=1). Refreshes klines, scores universe, sets 5x leverage on
entered markets, places diversified minimum-lot entries + TP(+20%) orders.

Equity = live available_balance. Sizing: min-lot, target_gross (user=3x), DD
throttle. NO Hyperliquid (Lighter only). Existing account positions are left
untouched; this engine manages only its own clientOrderId orders.

usage: PYTHONPATH=. [LIVE_SUBMIT=1] python3 live/app/runner.py [--no-refresh]
"""
import os, sys
import pandas as pd

from live.config import CFG
from live.adapters import collector
from live.adapters.klines_store import KlinesStore
from live.adapters.market_data import MarketData
from live.adapters.lighter_md import LighterMarket
from live.adapters.lighter_broker import LighterBroker
from live.app.order_manager import OrderManager
from live.app.engine import Engine
from live.domain import features as LF

ACCT = 731025


class LiveOps:
    """Live exit/reconcile operations backed by Lighter market + broker."""
    def __init__(self, lm, broker):
        self.lm = lm
        self.broker = broker

    def positions(self):
        st = self.lm.account_state()
        # account positions are keyed by Lighter symbol (== our canon for this universe)
        out = {}
        for k, v in st["positions"].items():
            out[k] = v.get("value", 0.0)
        return out

    def close(self, sym, notional, entry_price):
        m = self.lm.meta(sym)
        if m is None:
            return
        self.broker.cancel_all_market(m.market_id)          # drop resting TP first
        # close a long = reduce-only SELL: slippage cap = best bid * (1-3%) so the
        # IOC actually crosses (avg_execution_price=0 never fills).
        bid, ask = self.lm.best_prices(sym)
        ref = bid if bid else entry_price
        aep = round(ref * 0.97 * (10 ** m.price_decimals))
        base_int = round((notional / entry_price) * (10 ** m.size_decimals))
        from live.ports import client_order_id
        from live.adapters.lighter_broker import _coid_int
        coid = _coid_int(client_order_id("live", "lighter", sym, "close"))
        self.broker.market_close(m.market_id, base_int, is_long=True, coid_int=coid,
                                 avg_exec_price_int=aep)


def main():
    refresh = "--no-refresh" not in sys.argv
    store = KlinesStore(tf=CFG.tf)          # 15m signal store (data/klines_15m)
    universe = store.symbols()

    if refresh:
        # empty data/ (e.g. fresh checkout): bootstrap the full universe from
        # universe.txt so BTC + all 114 symbols get fetched, not just existing files.
        refresh_syms = universe or collector.universe()
        print(f"[1/5] refreshing {CFG.tf} klines for {len(refresh_syms)} symbols ...")
        collector.run_tf(refresh_syms, CFG.tf)
        store.get.cache_clear()
        universe = store.symbols()          # pick up freshly bootstrapped symbols

    print("[2/5] connecting to Lighter ...")
    lm = LighterMarket(account_index=ACCT)
    lm.build_symbol_map(universe)
    acct = lm.account_state()
    print(f"      account {ACCT}: balance=${acct['available_balance']:.2f} "
          f"existing_positions={len(acct['positions'])}")

    md = MarketData(store, lighter_market=lm)
    broker = LighterBroker(account_index=ACCT, market=lm)
    print(f"[3/5] broker LIVE_SUBMIT={'1' if not broker.dry_run else '0'} "
          f"(dry_run={broker.dry_run}) signer={'OK' if broker.check() is None else 'FAIL'}")
    om = OrderManager(broker, session="live")

    def build_features(sym, as_of):
        df = store.get(sym)
        return LF.latest_row(df, as_of) if df is not None else None

    def set_leverage(sym):
        m = lm.meta(sym)
        if m and not broker.dry_run:
            err = broker.set_leverage(m.market_id, CFG.target_leverage, cross=True)
            print(f"      set {sym} leverage={CFG.target_leverage}x err={err}")

    live_ops = None if broker.dry_run else LiveOps(lm, broker)
    eng = Engine(md, om, build_features, universe, session="live",
                 set_leverage=set_leverage, live_ops=live_ops)
    eng.equity = acct["available_balance"]
    # DD-throttle baseline = live balance. When flat (no open trades) reset the
    # high-water mark to current equity: there is no in-flight drawdown, and this
    # self-heals any stale peak (e.g. an old $50k default) that would otherwise
    # zero out min-lot sizing (gross_cap = target_gross*equity*throttle).
    if not eng.open_trades:
        eng.peak_equity = eng.equity
    else:
        eng.peak_equity = max(eng.peak_equity, eng.equity)
    # do not trade symbols already held on the account by other activity (only ours)
    eng.avoid_external = set(acct["positions"].keys()) - set(eng.open_trades.keys())
    print(f"[4/5] model thr={eng.threshold:.4f} equity=${eng.equity:.2f} "
          f"min_lot_mode={CFG.min_lot_mode} target_gross={CFG.target_gross}x "
          f"leverage_ceiling={CFG.target_leverage}x")

    as_of = store.get("BTC").index[-1]
    print(f"[5/5] tick as_of={as_of}")
    r = eng.tick(as_of)
    print(f"--- scored>=thr={r['n_scored']} pending(awaiting breakout)={r['pending']} "
          f"open={r['open']} entered_now={r['entered']} "
          f"(entry={CFG.entry_mode} exit={CFG.exit_mode}) ---")
    for o in broker.dry_orders:
        print(f"   DRY {o['side']:4s} {o['symbol']:10s} ${o['qty_usd']:.2f} @ {o['price']} signed={o['signed']}")
    if broker.dry_run and not broker.dry_orders:
        print("   (no confirmed breakout / no fired signals this hour — no orders)")
    elif not broker.dry_run:
        print(f"   placed {len(r['entered'])} live entries. Check Lighter.")
    lm.close(); broker.close()


if __name__ == "__main__":
    main()
