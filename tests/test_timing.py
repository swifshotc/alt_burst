"""Unit test for the causal breakout-confirm entry + trailing / time-stop exit
logic (engine + domain/timing), driven by synthetic CLOSED 15m bars + paper
broker, no network. Mirrors the backtest (programs/timing_bt.py) formulas.

Run: PYTHONPATH=. python tests/test_timing.py
"""
import os, sys, dataclasses
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live.config import CFG
from live.app import engine as ENG
from live.app.order_manager import OrderManager
from live.adapters.broker_paper import PaperBroker
from live.domain import timing as TM

H0 = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")


def bars15(rows):
    """rows: list of (offset_minutes_from_H0, o,h,l,c)."""
    idx = [H0 + pd.Timedelta(minutes=m) for m, *_ in rows]
    df = pd.DataFrame([r[1:] for r in rows], columns=["open", "high", "low", "close"], index=idx)
    return df


class FakeMD:
    def __init__(self, b15):
        self.b15 = b15; self._now = H0
    def timing_candles(self, sym, since):       # only CLOSED bars (<= _now)
        d = self.b15
        return d[(d.index >= since) & (d.index <= self._now)]
    def candles(self, sym, tf, as_of=None, n=None):
        return None
    def adv_hourly(self, sym): return 1e9
    def min_notional(self, sym): return 10.0


def make_engine(b15, cfg):
    ENG.CFG = cfg
    md = FakeMD(b15)
    om = OrderManager(PaperBroker(adv_fn=lambda s: 1e9), session="test")
    def bf(sym, as_of):
        return {**{f: 0.0 for f in CFG.features}, "close": 100.0}   # ref=100
    if os.path.exists("live_state/positions_test.json"):
        os.remove("live_state/positions_test.json")
    eng = ENG.Engine(md, om, bf, ["TEST"], session="test")
    eng.threshold = -1e9; eng.equity = 50_000.0; eng.peak_equity = 50_000.0
    eng.open_trades.clear(); eng.pending.clear()
    return eng, om, md


def drive(eng, md, times):
    for t in times:
        md._now = t
        eng.tick(t)


def cfg(**kw):
    base = dict(entry_mode="breakout", exit_mode="trail", breakout_confirm=0.01,
                breakout_window_h=3, trail_arm=0.20, trail_gap=0.05, horizon_bars=48)
    base.update(kw)
    return dataclasses.replace(CFG, **base)


def test_pure_functions():
    # entry: breakout level 100*1.01=101
    fwd = bars15([(75, 100, 100.5, 100, 100.3), (90, 100.3, 101.5, 100.3, 101.2)])
    ft = H0 + pd.Timedelta(hours=1)
    a, ets, epx = TM.entry_decision(fwd, ft, 100.0, 0.01, 3, H0 + pd.Timedelta(minutes=90))
    assert a == "enter" and abs(epx - 101.0) < 1e-9, (a, epx)
    # no breakout, window not over -> wait
    flat = bars15([(75, 100, 100.4, 99.9, 100.1)])
    a2, *_ = TM.entry_decision(flat, ft, 100.0, 0.01, 3, H0 + pd.Timedelta(minutes=80))
    assert a2 == "wait", a2
    # window over, no breakout -> market fallback
    a3, e3, p3 = TM.entry_decision(flat, ft, 100.0, 0.01, 3, ft + pd.Timedelta(hours=3, minutes=1))
    assert a3 == "enter", a3            # fallback at window-end bar
    # exit trail: peak 131, low 123 <= 131*0.95 -> exit
    seg = bars15([(0, 101, 110, 101, 109), (15, 109, 131, 109, 130), (30, 130, 130, 123, 124)])
    ax, xts, xpx = TM.exit_decision(seg, 101.0, "trail", H0 + pd.Timedelta(hours=99),
                                    H0 + pd.Timedelta(minutes=30), arm=0.20, gap=0.05)
    assert ax == "exit" and abs(xpx - 131 * 0.95) < 1e-9, (ax, xpx)
    print("  [pure] entry_decision / exit_decision OK")


def test_breakout_then_trail():
    b = bars15([(75, 100, 100.5, 100, 100.3),     # H1:15
                (90, 100.3, 101.5, 100.3, 101.2),  # H1:30 breakout (>=101)
                (105, 101, 110, 101, 109),         # H1:45
                (120, 109, 125, 109, 124),         # H2:00 -> peak arms (>=121.2)
                (135, 124, 131, 124, 130),         # H2:15 peak=131
                (150, 130, 130, 123, 124)])        # H2:30 low 123 <= 131*.95 -> exit
    eng, om, md = make_engine(b, cfg())
    drive(eng, md, [H0, H0 + pd.Timedelta(minutes=90)])
    assert "TEST" in eng.open_trades, "should enter on 15m breakout"
    assert abs(eng.open_trades["TEST"].entry_price - 101.0) < 1e-9
    drive(eng, md, [H0 + pd.Timedelta(minutes=150)])
    assert "TEST" not in eng.open_trades, "trailing stop should exit"
    assert any(o.side == "sell" for o in om._orders.values())
    assert eng.equity > 50_000, "trail exit near +23% is a gain"
    print(f"  [trail] entry=101 -> trail exit, equity gain={eng.equity/50000-1:+.4%} OK")


def test_breakout_then_timestop():
    rows = [(75, 100, 100.5, 100, 100.3), (90, 100.3, 101.5, 100.3, 101.2)]
    rows += [(90 + 15 * k, 105, 106, 104, 105) for k in range(1, 200)]   # flat, no arm
    b = bars15(rows)
    eng, om, md = make_engine(b, cfg())
    drive(eng, md, [H0, H0 + pd.Timedelta(minutes=90)])
    assert "TEST" in eng.open_trades
    # deadline = fire_ts(H1) + 48h = H49
    drive(eng, md, [H0 + pd.Timedelta(hours=49, minutes=15)])
    assert "TEST" not in eng.open_trades, "time-stop at fire_ts+48h"
    print("  [timestop] exited at fire_ts+48h OK")


def test_no_breakout_market_fallback():
    rows = [(60 + 15 * k, 100, 100.4, 99.8, 100.1) for k in range(1, 20)]  # never +1%
    b = bars15(rows)
    eng, om, md = make_engine(b, cfg())
    # H1 fire; window (H1, H4]; drive past H4 -> market fallback entry
    drive(eng, md, [H0, H0 + pd.Timedelta(hours=4, minutes=15)])
    assert "TEST" in eng.open_trades, "market fallback after window"
    print(f"  [fallback] market entry after window, entry={eng.open_trades['TEST'].entry_price:.2f} OK")


def test_no_lookahead_into_firing_bar():
    # a +1% spike DURING the firing hour (before fire_ts=H1) must NOT trigger entry
    b = bars15([(15, 100, 105, 100, 104),     # H0:15 spike (inside firing bar) — ignore
                (75, 100, 100.4, 100, 100.2)])  # H1:15 no breakout
    eng, om, md = make_engine(b, cfg())
    drive(eng, md, [H0, H0 + pd.Timedelta(minutes=75)])
    assert "TEST" not in eng.open_trades, "must not enter on pre-fire_ts spike (no look-ahead)"
    print("  [causal] ignores breakout before fire_ts (no look-ahead) OK")


if __name__ == "__main__":
    test_pure_functions()
    test_breakout_then_trail()
    test_breakout_then_timestop()
    test_no_breakout_market_fallback()
    test_no_lookahead_into_firing_bar()
    if os.path.exists("live_state/positions_test.json"):
        os.remove("live_state/positions_test.json")
    print("ALL TIMING TESTS PASSED")
