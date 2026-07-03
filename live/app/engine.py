"""Hourly engine: causal score -> select -> (breakout-confirm) enter -> manage
trailing / time-stop exit. Pure orchestration over the ports; all edge logic in
domain/. One tick = one closed-bar decision. No look-ahead.

TIMING == the causal backtest (programs/timing_bt.py). Decisions use CLOSED 15m
Bybit bars (md.timing_candles) via the shared domain/timing.py formulas, so live
matches the backtest exactly (same source, same timeframe, same logic):
  ENTRY  a fired signal on hourly bar t is known only at its CLOSE (fire_ts=t+1h).
         It becomes a PendingEntry; we enter once a 15m high breaks ref*(1+confirm)
         within breakout_window_h after fire_ts, else market-fallback at window end.
  EXIT   trail (arm at +trail_arm, exit when a 15m low is trail_gap below the peak)
         / tp (+CFG.tp) / timestop — plus the fire_ts+horizon time-stop. No
         stop-loss, no resting backstop (neither is in the backtest).
The pending/exit checks run at the runner cadence (15m); using closed 15m bars the
result is identical to the backtest regardless of when within the bar we poll.
"""
from __future__ import annotations
import os, json
from dataclasses import dataclass
from typing import Dict, List, Set
import numpy as np
import pandas as pd

from live.config import CFG
from live.ports import MarketDataPort, Fill
from live.domain import model as M, sizing, timing as TM
from live.app.order_manager import OrderManager

STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "live_state")


@dataclass
class OpenTrade:
    symbol: str
    fire_ts: pd.Timestamp        # hourly bar close (signal known) -> deadline anchor
    entry_ts: pd.Timestamp
    entry_price: float
    notional: float


@dataclass
class PendingEntry:
    symbol: str
    fire_ts: pd.Timestamp        # = signal bar close (as_of + 1h)
    ref_price: float             # hourly close at the firing bar (breakout reference)
    score: float = 0.0


class Engine:
    def __init__(self, md: MarketDataPort, om: OrderManager, build_features,
                 universe: List[str], session: str, set_leverage=None, live_ops=None):
        self.md = md
        self.om = om
        self.build_features = build_features      # fn(symbol, as_of) -> latest feature row (dict)
        self.universe = universe
        self.session = session
        self.set_leverage = set_leverage          # fn(symbol)->None, sets leverage before entry
        self.live_ops = live_ops                  # live exit/reconcile ops (None=paper)
        self._levered = set()
        self.model, self.features, self.threshold = M.load()
        self.open_trades: Dict[str, OpenTrade] = {}
        self.pending: Dict[str, PendingEntry] = {}
        self.avoid_external: Set[str] = set()     # account positions NOT managed by us
        self.equity = CFG.aum_usd
        self.peak_equity = CFG.aum_usd
        self._state_path = os.path.join(STATE_DIR, f"positions_{session}.json")
        # symbols the venue rejected (e.g. delisted book, code 20008): never retry
        self._untradeable_path = os.path.join(STATE_DIR, "untradeable.json")
        try:
            self.untradeable: Set[str] = set(json.load(open(self._untradeable_path)))
        except Exception:
            self.untradeable = set()
        self.load_state()

    # ---- state ----
    def load_state(self):
        if not os.path.exists(self._state_path):
            return
        d = json.load(open(self._state_path))
        self.peak_equity = d.get("peak_equity", self.peak_equity)
        for s, t in d.get("open_trades", {}).items():
            self.open_trades[s] = OpenTrade(
                s, pd.Timestamp(t["fire_ts"]), pd.Timestamp(t["entry_ts"]),
                t["entry_price"], t["notional"])
        for s, p in d.get("pending", {}).items():
            self.pending[s] = PendingEntry(s, pd.Timestamp(p["fire_ts"]),
                                           p["ref_price"], p.get("score", 0.0))

    def save_state(self):
        os.makedirs(STATE_DIR, exist_ok=True)
        d = {"peak_equity": self.peak_equity,
             "open_trades": {s: {"fire_ts": t.fire_ts.isoformat(),
                                 "entry_ts": t.entry_ts.isoformat(),
                                 "entry_price": t.entry_price, "notional": t.notional}
                             for s, t in self.open_trades.items()},
             "pending": {s: {"fire_ts": p.fire_ts.isoformat(),
                             "ref_price": p.ref_price, "score": p.score}
                         for s, p in self.pending.items()}}
        json.dump(d, open(self._state_path, "w"), indent=0)

    def open_gross_usd(self) -> float:
        return sum(t.notional for t in self.open_trades.values())

    def _tcandles(self, s: str, since: pd.Timestamp):
        """Closed 15m bars since `since` (None in paper/tests without timing_candles)."""
        fn = getattr(self.md, "timing_candles", None)
        if fn is None:
            return None
        try:
            return fn(s, since)
        except Exception:
            return None

    # ---- main tick ----
    def tick(self, as_of: pd.Timestamp) -> dict:
        self._manage_exits(as_of)                          # 1) exits on open trades
        entered = self._process_pending(as_of)             # 2) breakout-confirm fills
        scored = self._score(as_of)                        # 3) score universe (causal)
        for s, sc, px in scored:                           # 4) register / enter
            if s in self.open_trades or s in self.pending:
                continue
            # signal on bar `as_of` is known only at its CLOSE (as_of + 1 bar)
            fire_ts = as_of + pd.Timedelta(minutes=CFG.signal_bar_minutes)
            if CFG.entry_mode == "breakout":
                self.pending[s] = PendingEntry(s, fire_ts, px, sc)
            elif self._enter(s, as_of, px, fire_ts, as_of):  # market mode: immediate
                entered.append(s)
        self.save_state()
        return {"as_of": as_of, "n_scored": len(scored), "entered": entered,
                "pending": len(self.pending), "open": len(self.open_trades),
                "equity": self.equity}

    def _score(self, as_of: pd.Timestamp):
        scored = []
        for s in self.universe:
            if (s in self.open_trades or s in self.pending
                    or s in self.avoid_external or s in self.untradeable):
                continue
            row = self.build_features(s, as_of)
            if row is None:
                continue
            x = np.array([row.get(f, np.nan) for f in self.features], dtype=float)
            if not np.isfinite(x).all():
                continue
            sc = M.score_row(self.model, x)
            if sc >= self.threshold:
                scored.append((s, sc, row["close"]))
        scored.sort(key=lambda r: -r[1])
        return scored

    # ---- entry ----
    def _process_pending(self, as_of: pd.Timestamp) -> List[str]:
        """Enter pending signals once a 15m breakout confirms; market-fallback at
        window end. (No-op unless entry_mode='breakout'.)"""
        entered = []
        for s, pe in list(self.pending.items()):
            if s in self.open_trades or s in self.avoid_external:
                self.pending.pop(s, None); continue
            fwd = self._tcandles(s, pe.fire_ts)
            action, ets, epx = TM.entry_decision(
                fwd, pe.fire_ts, pe.ref_price, CFG.breakout_confirm,
                CFG.breakout_window_h, as_of)
            if action in ("enter", "market"):
                if self._enter(s, ets, epx, pe.fire_ts, as_of):
                    entered.append(s)
                self.pending.pop(s, None)
            # 'wait' -> keep pending for the next tick
        return entered

    def _enter(self, s: str, entry_ts: pd.Timestamp, entry_px: float,
               fire_ts: pd.Timestamp, as_of: pd.Timestamp) -> bool:
        adv = self.md.adv_hourly(s)
        min_notional = getattr(self.md, "min_notional", lambda _s: 0.0)(s)
        gross_cap = CFG.target_gross if CFG.min_lot_mode else CFG.max_gross
        notional = sizing.position_notional(
            self.equity, self.peak_equity, self.open_gross_usd(), adv,
            w_max=CFG.w_max, max_gross=gross_cap,
            dd_cap=CFG.dd_throttle_cap, max_participation=CFG.max_participation,
            min_notional=min_notional, min_lot_mode=CFG.min_lot_mode)
        if notional <= 0:
            return False
        if self.set_leverage and s not in self._levered:
            self.set_leverage(s); self._levered.add(s)
        try:
            self.om.submit(s, "buy", notional, self._venue(s),
                           f"entry|{s}|{as_of.isoformat()}", kind="market", price=entry_px)
        except Exception as e:
            # isolate one bad market (e.g. delisted book) so the tick survives;
            # persist so we never fire it again
            print(f"   [entry] {s} order failed, marking untradeable: {e}")
            self.untradeable.add(s)
            try:
                json.dump(sorted(self.untradeable), open(self._untradeable_path, "w"))
            except Exception:
                pass
            return False
        self.open_trades[s] = OpenTrade(s, fire_ts, entry_ts, entry_px, notional)
        return True

    # ---- exits (trail / tp / time-stop), identical to backtest via domain/timing ----
    def _manage_exits(self, as_of: pd.Timestamp):
        held = self.live_ops.positions() if self.live_ops is not None else None
        for s, t in list(self.open_trades.items()):
            if held is not None and abs(held.get(s, 0.0)) < 1e-6:   # closed externally
                self.open_trades.pop(s, None)
                continue
            seg = self._tcandles(s, t.entry_ts)
            deadline = t.fire_ts + pd.Timedelta(hours=CFG.deadline_h)
            action, xts, xpx = TM.exit_decision(
                seg, t.entry_price, CFG.exit_mode, deadline, as_of,
                tp_g=CFG.tp, arm=CFG.trail_arm, gap=CFG.trail_gap)
            if action != "exit":
                continue
            if self.live_ops is not None:
                try:
                    self.live_ops.close(s, t.notional, t.entry_price)
                except Exception as e:
                    print(f"   [exit] {s} close error: {e}")
                    continue
            else:
                self.om.submit(s, "sell", t.notional, self._venue(s),
                               f"exit|{s}|{as_of.isoformat()}", kind="market", price=xpx)
                self._close(t, xpx, as_of)
            self.open_trades.pop(s, None)

    def _close(self, t: OpenTrade, exit_px: float, as_of: pd.Timestamp):
        ret = exit_px / t.entry_price - 1
        self.equity += t.notional * (ret - 2 * CFG.fee_per_side)
        self.peak_equity = max(self.peak_equity, self.equity)

    def _venue(self, symbol: str) -> str:
        return "lighter"     # Hyperliquid unavailable; Lighter only (0 fees)

    def on_fill(self, fill: Fill):
        self.om.on_fill(fill)
