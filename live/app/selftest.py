"""End-to-end self-test of the live pipeline WITHOUT sending orders.

Wires: Lighter read data + local klines store + production model + DRY broker
(sign-only). Runs one engine tick: score universe -> select -> size -> dry-sign
Lighter orders. NO funds move (LIVE_SUBMIT not set).

usage: PYTHONPATH=. python3 live/app/selftest.py [equity_usd]
"""
import os, sys
import pandas as pd

from live.config import CFG, LIGHTER_ONLY_CRYPTO
from live.adapters.klines_store import KlinesStore
from live.adapters.market_data import MarketData
from live.adapters.lighter_md import LighterMarket
from live.adapters.lighter_broker import LighterBroker
from live.app.order_manager import OrderManager
from live.app.engine import Engine
from live.domain import features as LF


def main():
    override_equity = float(sys.argv[1]) if len(sys.argv) > 1 else None
    store = KlinesStore()
    universe = store.symbols()
    print(f"universe (klines store): {len(universe)} symbols")

    lm = LighterMarket(account_index=731025)
    smap = lm.build_symbol_map(universe)
    print(f"mapped to Lighter markets: {len(smap)}/{len(universe)}")
    acct = lm.account_state()
    print(f"Lighter account 731025: balance=${acct['available_balance']:.2f} "
          f"positions={len(acct['positions'])}")

    md = MarketData(store, lighter_market=lm)
    broker = LighterBroker(account_index=731025, market=lm)   # dry_run unless LIVE_SUBMIT=1
    print(f"broker dry_run={broker.dry_run}  signer check={'OK' if broker.check() is None else 'FAIL'}")
    om = OrderManager(broker, session="selftest")

    def build_features(sym, as_of):
        df = store.get(sym)
        return LF.latest_row(df, as_of) if df is not None else None

    eng = Engine(md, om, build_features, universe, session="selftest")
    eng.equity = override_equity if override_equity else acct["available_balance"]
    eng.peak_equity = eng.equity
    print(f"model version loaded, threshold={eng.threshold:.4f}, equity=${eng.equity:.2f}")

    # as_of = last closed bar, or override via argv[2] (to demo a firing tick).
    # With entry_mode='breakout' a signal becomes pending and only fills on a later
    # tick once it confirms; run a short sequence of hourly ticks to exercise the
    # full fire -> breakout-confirm -> enter path.
    btc = store.get("BTC")
    start = pd.Timestamp(sys.argv[2], tz="UTC") if len(sys.argv) > 2 else btc.index[-1]
    n_ticks = (CFG.breakout_window_h + 2) if CFG.entry_mode == "breakout" else 1
    print(f"running {n_ticks} hourly tick(s) from {start} "
          f"(entry={CFG.entry_mode} exit={CFG.exit_mode})")
    for k in range(n_ticks):
        as_of = start + pd.Timedelta(hours=k)
        r = eng.tick(as_of)
        print(f"  [{as_of}] scored>=thr={r['n_scored']} pending={r['pending']} "
              f"open={r['open']} entered_now={r['entered']}")
    print("--- DRY orders signed across ticks ---")
    for o in broker.dry_orders[:30]:
        print(f"  DRY {o['side']:4s} {o['symbol']:10s} ${o['qty_usd']:.2f} "
              f"@ {o['price']} signed={o['signed']}")
    if not broker.dry_orders:
        print("  (no orders — no confirmed breakout, or below Lighter $10 min)")
    lm.close(); broker.close()


if __name__ == "__main__":
    main()
