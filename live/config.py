"""Single source of truth for the live burst strategy (verified $50k config).

All numbers trace to docs/findings.md (research) and docs/live_design.md.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

# ---- universe: HL∩Lighter crypto (96) + Lighter-only crypto (18) = 114 ----
# Tokenized stocks/ETF/fx/commodities are EXCLUDED. New Lighter-only crypto:
LIGHTER_ONLY_CRYPTO = [
    "1000TOSHI", "ARC", "BB", "BIRB", "CRO", "DIA", "DOLO", "DUSK", "EDEN",
    "EDGE", "FF", "MYX", "NMR", "PIPPIN", "QNT", "RIVER", "ROBO", "USELESS",
]


@dataclass(frozen=True)
class StrategyConfig:
    tf: str = "1h"
    horizon_bars: int = 48              # +20% within 48h
    tp: float = 0.20                    # take-profit target
    use_stop_loss: bool = False         # verified: SL hurts return AND drawdown
    # ---- entry/exit TIMING (research: docs/timing_findings.md, CAUSAL timing_bt) ----
    # Decisions use CLOSED 15m Bybit bars via domain/timing.py -> live == backtest.
    # Causal-gross re-test (slippage-free, fits small Lighter min-lot size): breakout
    # +1% entry + TP/trail+20% beats market entry (CAGR ~+72% vs +53%, Calmar ~5.3),
    # all years positive. (The earlier "3x" was a look-ahead artifact, now removed.)
    entry_mode: str = "breakout"        # "breakout" | "market"
    breakout_confirm: float = 0.01      # enter once a 15m high >= ref*(1+this)  (+1%)
    breakout_window_h: int = 3          # confirm window; after it, market fallback
    exit_mode: str = "trail"            # "trail" | "tp" | "timestop"
    trail_arm: float = 0.20             # start trailing once +this is reached
    trail_gap: float = 0.05             # exit when a 15m low is this below the peak
    # entry selection
    score_quantile: float = 0.99        # enter top ~1% of trained-score distribution
    # liquidity gate: skip if position notional > maxpart * ADV(hourly quote turnover)
    max_participation: float = 0.30
    # sizing
    w_max: float = 0.04                 # per-position weight cap (0.02..0.06 at $50k)
    max_gross: float = 0.60             # total open exposure cap (multiple of equity)
    dd_throttle_cap: float = 0.15       # graduated: size *= max(0, 1 - dd/cap)
    # ---- leveraged small-account mode (Lighter live) ----
    # Diversify a small balance across many minimum-lot positions using leverage.
    # NOTE: leverage amplifies BOTH return and drawdown ~linearly. Research true DD
    # ~15% is UNLEVERED; at gross G× the live DD is ~15%*G. Keep target_gross modest.
    min_lot_mode: bool = True           # live Lighter: each position = exchange min ($10)
    target_leverage: int = 5            # exchange leverage CEILING (lets min-lots fit)
    target_gross: float = 3.0           # effective notional / equity actually deployed
                                        # (user-set 3x; DD ~3*15%≈45%. <= target_leverage)
    # costs (for paper/expected-value bookkeeping)
    fee_per_side: float = 0.0003
    # model features (parsimonious: H2 vol + H8 momentum + H3 volume)
    features: List[str] = field(default_factory=lambda: [
        "rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout",
    ])
    # ops
    aum_usd: float = 50_000.0
    retrain_days: int = 7
    min_healthy_frac: float = 0.50      # fail-safe: below this, no new entries


CFG = StrategyConfig()
