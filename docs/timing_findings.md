# Entry & Exit Timing Investigation (research only)

Question: the hourly model fires at hour t; base strategy enters at the hourly
close p0 and exits at TP+20% or 48h time-stop. Can finer structure improve PNL
by timing the ENTRY and EXIT?

## Data reality (what is actually available)
- **5m klines = the only fine-grained price instrument** (96 syms, but only from
  2024-06). This is the finest usable data.
- **OI and orderbook are 1h-only**; orderbook_1h also ends 2025-08. **No tick /
  L2 stream exists locally.** => intra-hour OI / board-imbalance timing CANNOT be
  tested without new data collection. Investigation therefore uses 5m bars.
- Events = backtested firing trades (`trades_H48_q0.99`); 912 of them fall in the
  5m era. All rules re-simulated causally on 5m bars, paired on the same events.
  Lighter fees=0 => gross reported. Slippage handled separately (capacity.py).
- Script: `programs/timing.py`. capEff = mean_ret / mean_hold annualized = naive
  return per concurrent slot per year (turnover matters; slots are the constraint).

## ENTRY findings
| rule | mean/trade | median | win | hold | capEff |
|---|---|---|---|---|---|
| market@close (BASELINE) | +2.91% | +3.13% | 55% | 35h | +730%/slot/yr |
| dip-limit (any k/W) | +1.9..+2.7% | lower | lower | ~ | WORSE |
| **breakout +1% / 3h** | **+4.38%** | **+6.72%** | **59%** | 33h | **+1158%** |
| ORACLE perfect dip (UB) | +12.3% | +20% | 81% | 21h | (unattainable) |

- **Dip-buying (limit below market) is uniformly WORSE** — adverse selection: the
  limit fills on duds that keep dropping, while the best pumps run away and you
  fallback-enter higher. (Same mechanism that makes stop-losses hurt here.)
- **Momentum / breakout confirmation BEATS immediate market entry.** Waiting for a
  5m close +1% above p0 (enter there, else market after 3h) lifts per-trade PNL
  ~50% and capEff ~60%. Robust across c=0.5–2%, W=3–12h. Consistent with the
  model's H8 momentum/breakout edge.
- The oracle shows large intra-hour price range exists, but it is NOT capturable
  by a fixed dip rule — only by momentum confirmation.
- This also answers the "decide more often than 1h" question: re-checking every
  5m helps, but via momentum confirmation, not via finer dip-timing.

## EXIT findings
| rule | mean | median | win | hold | capEff |
|---|---|---|---|---|---|
| TP+20% / 48h (BASELINE) | +2.91% | +3.13% | 55% | 35h | +730% |
| higher TP / pure timestop | up to +5.2% | ~0 / neg | ~50% | 45-48h | fat-tail, risky |
| TP+10% / 48h | +2.14% | +10% | 69% | 23h | +831% |
| trail arm+20% / gap5% | +3.09% | +3.13% | 55% | 35h | +764% |
| **trail arm+10% / gap5%** | +2.53% | +6.09% | 69% | 24h | **+934%** |
| TP+20% / 24h stop | +2.04% | +1.0% | 52% | 19h | +922% |

- Hard +20% TP caps the big runners: raising TP / pure time-stop lifts MEAN to
  +5% but kills median/win-rate and lengthens holds (pure fat-tail bet, higher DD).
- **Trailing stop weakly-to-clearly dominates the hard TP**: arm+20%/gap5% ≥
  baseline on mean with same win; arm+10%/gap5% trades a bit of mean for much
  shorter holds (24h) and higher capital efficiency.
- **The real lever is capital turnover**, not per-trade mean: with fixed concurrent
  slots, shorter holds (TP+10%, 24h stop, tight trail) free slots and raise
  per-slot annualized return even at lower per-trade PNL.

## BEST COMBOS (breakout entry × exit)
| combo | mean | median | win | hold | capEff |
|---|---|---|---|---|---|
| breakout+1%/3h + trail+20%/5% | +4.53% | +6.72% | 59% | 34h | +1179% |
| **breakout+1%/3h + trail+10%/5%** | +3.55% | +6.53% | 72% | 22h | **+1392%** |
| breakout+1%/3h + TP20 /72h | +4.92% | +17.6% | 62% | 46h | +938% |

Combined, momentum-confirmed entry + trailing exit ~**doubles** naive capital
efficiency vs the current market@close + hard-TP+20% in the 2024-06+ regime.

## INTEGRATED BACKTEST (programs/timing_bt.py) — slippage + true bar-level DD
Portfolio sim = bar_mtm skeleton (concurrency, graduated DD-throttle GRAD_CAP=0.15,
W_MAX=0.06, MAX_GROSS=0.6, hourly MTM) + **15m fill engine** (covers 2023-01..2026-06,
3.5y — long validation) + capacity.py per-symbol **sqrt-impact slippage**. Same
events/harness for all rules => valid relative comparison. AUM=$50k (the known
viable size; at $250k+ slippage dominates per capacity.py).

| @50k config | CAGR | trueMaxDD | Calmar | avgNet/trade |
|---|---|---|---|---|
| market + TP+20% (BASELINE) | +11.8% | 15.0% | 0.79 | +0.49% |
| market + pure timestop | +16.2% | 14.7% | 1.10 | +2.27% |
| market + trail+20%/5% | +14.7% | 15.0% | 0.98 | +0.93% |
| market + TP+10% / trail+10% | +5.2% / +11.8% | 15% | worse | churn loses |
| **breakout+1%/3h + TP+20%** | **+34.1%** | 13.8% | 2.47 | +2.57% |
| **breakout+1%/3h + trail+20%/5%** | **+35.0%** | 13.8% | **2.54** | +2.79% |
| breakout+1%/3h + pure timestop | +36.1% | 14.4% | 2.51 | +4.38% |

- **Breakout entry is the dominant lever: ~3x CAGR (11.8→34-36%) AND lower DD
  (15→13.8%), Calmar 0.79→2.5.** In a slot-limited portfolio it frees slots from
  duds and concentrates capital on confirmed momentum; avgNet/trade +0.49→+2.6%.
- Exit: let winners run (pure timestop / wide trail+20%/5%) beats hard TP+20%.
- **CORRECTION to the event-study capEff story: short-hold/high-turnover exits
  (TP+10%, trail+10%/5%) LOSE once slippage is included** — every extra round-trip
  pays impact twice. capEff proxy ignored round-trip cost. Don't churn.
- Robust: breakout best at c=0.5–1%, W=3h (W=6h and c=2% weaker). At $250k the edge
  still holds directionally (CAGR 2.6→10.7%, Calmar 0.17→0.71) but capacity-bound.
- **Returns concentrate in the pumpy 2024 (+~100%); 2025/26 modest (+3–10%)** —
  regime dependence persists, but breakout improves EVERY year vs baseline.

## Caveats (must address before any production use)
1. **Event-level re-sim, not an integrated portfolio backtest.** capEff is a proxy
   (mean/hold). Real CAGR/DD needs concurrency + DD-throttle + slot reshuffling
   from changed holds and breakout-miss fallbacks. Revalidate in backtest_v2 /
   bar_mtm with 5m fill engine.
2. **5m era = 2024-06+ only** (less-pumpy regime; 912/1738 events). Pumpy 2022-23
   not tested at 5m, though 1h confirms the momentum edge.
3. **Slippage NOT included.** Breakout entries pay up / cross spread (taker);
   trailing exits sell into weakness — on thin pumpy small-caps impact is the
   binding constraint (capacity.py). The edge may shrink there; validate per-ADV.
4. Intrabar fills conservative for trailing (stop-before-peak); breakout fill at
   exact level is optimistic on gaps.
5. No sub-hour OI / orderbook / tick available locally — those avenues require new
   data collection before they can be tested.

## NEW DATA COLLECTION — execution/capacity (programs/micro_capacity.py)
Feasibility (verified 2026-06-27): Binance futures public dumps give HISTORICAL
fine data, backtestable against past events: aggTrades/tick (~8.8MB/day/sym),
bookDepth = cumulative depth in mid±1..5% bands every ~30s (~0.5MB/day), metrics
= 5min OI/LSR (~12KB/day). data.binance.vision, no key.

PILOT (bookDepth at signal entry hours, + live Lighter L2) — REAL book impact to
BUY a single position, vs the sqrt-impact model that drove the capacity ceiling:
| sym | ADV/hr | Lighter $60k | Binance $60k | sqrt-model $60k |
|---|---|---|---|---|
| XRP | 9.1M | 0.04% | 0.01% | 0.86% |
| LDO | 227k | 0.20% | 0.09% | 5.24% |
| NMR | 10k | 1.01% | 0.11% | 24.98% |
| EDEN | 22k | 1.36% | 0.68% | 16.67% |
| DOLO | 5.6k | 2.12% | 0.39% | 33.35% |

**KEY FINDING: the sqrt-impact model overstates slippage 10–230x.** Real resting
book depth is far larger than hourly turnover (ADV) implies. Even on Lighter (our
venue, thinner than Binance), a $60k buy costs ~0.04–2.1% on the thinnest names,
not 17–33%. => the "$50k–$1M capacity ceiling" was a model artifact; true
monetizable AUM is plausibly ~10x higher. This is the highest-value result of the
timing/execution investigation.

Caveats: snapshots (live Lighter = a single moment 2026-06-27; Binance = at event
hour) — pump-time book may thin/move; doesn't model makers pulling quotes mid-sweep
(but 48h hold => can work orders passively, which only helps); Lighter depth sampled
once/coin.

### Capacity recompute with MEASURED impact (micro_capacity_full.py, Binance
bookDepth all syms@event hours, 82% cov): real depth ~DOUBLES viable AUM —
$50k +26.7% / $250k +14.0% / $1M +1.8%(breakeven) vs sqrt-model $50k+15% /
$250k -0.5% / $1M -4.6%. Above $1M the ±5% bookDepth cap binds (orders flagged
untradeable) -> needs Bybit ob500 (full 500-level L2, quote-saver.bycsi.com,
documented in pair_trades download_orderbook.py) to resolve high-AUM frontier.
**User then deprioritized capacity/slippage/AUM entirely (Lighter exec, fees~0,
small size) — capacity work parked.**

## MICROSTRUCTURE for SELECTION & TIMING (user: use book/OI/tick for symbol
## SELECTION too, find better PNL). Data: Binance 5min metrics (OI + taker
## buy/sell flow + L/S ratio, 12KB/day) + existing orderbook_1h imbalance (76 syms).
SELECTION (micro_select.py, incremental over parsimonious, walk-forward; eval on
metrics-covered subset, base 12% so AUCs not vs full-panel):
  parsimonious     pooled .767 within .621 top1%prec .471
  +OI/flow         pooled .777 within .643 top1%prec .433 (WORSE)
  +book imbalance  pooled .785 within .640 top1%prec .473 (~flat)
  => book/OI lift ranking AUC slightly but NOT top-1% precision (what drives trade
     selection PNL). No usable selection gain.
TIMING (micro_timing.py, GROSS, no costs):
  EXIT: OI-rollover / flow-reversal triggers = STRONGLY NEGATIVE. They fire too
  early (OI dips transiently mid-pump, like price), chopping winners: mean +1.5-2%
  vs price trail +3.76% / timestop +5.74%, with NEGATIVE medians, win 38-45%,
  holds collapse to 1.6-10h. trail OR OI-roll even worse.
  ENTRY: OI-rising / taker-buy confirmation on the breakout REMOVES good trades:
  +5.2%/+4.6% vs pure price breakout +5.8% on same subset.

### FINAL VERDICT: microstructure (order book, OI, taker flow, tick) does NOT
improve PNL for either selection or timing beyond the price-only champion
(breakout +1%/3h entry + trail+20%/5% or pure-timestop exit). Consistent with the
project theme: finer/microstructure data re-encodes price info; momentum/breakout
is the real edge; early exits chop noisy pumps. The PNL win is the price-based
entry/exit timing in timing_bt.py, not new data feeds.

## STOP-LOSS + RE-ENTRY analysis (2026-06-28, research only — live untouched)
programs/sl_reentry.py extends the causal timing_bt harness: while held, if 15m
low <= leg_entry*(1-SL) -> cut at the stop (DD capped, capital goes FLAT, mark
frozen); while flat, if 15m high >= stop_price*(1+R) -> RE-ENTER (confirm recovery
above the stop-out price), up to MAXCYC cycles inside the original t+48h deadline.
Slippage (capacity sqrt-impact) paid on EVERY fill incl. each stop+re-entry.
Hourly mark-multiplier path per trade so true bar-level DD reflects flat periods.
Baseline (bo entry, trail2005 exit, $50k) = CAGR+17.4% trueDD14.8% Calmar1.17
(matches the look-ahead-corrected causal figure).

VERDICT = NEGATIVE, conclusion unchanged from all prior SL tests.
- With DD-throttle ON (GRAD_CAP=0.15, the live regime): trueMaxDD is PINNED ~15%
  for EVERY config (SL does NOT lower portfolio DD — the graduated exposure
  throttle is the binding DD lever, not per-trade stops). CAGR is hurt in every
  case: tight SL0.10 -> +2% or negative; best SL0.25/R0.02 -> +14.0% (still < base
  +17.4%). So SL gives NO DD benefit and costs return.
- With throttle OFF (isolating pure SL effect on DD): baseline DD 50.3%, but EVERY
  SL config makes DD WORSE (60-86%). SL converts recoverable paper dips into
  realized losses that compound; re-entry adds churn (pay slip 2x, re-buy higher).
- RE-ENTRY does beat naive SL-only at WIDE stops (SL0.25: R0.02 +14.0% vs SL-only
  +11.0%; throttle-off SL0.25 -5.6% vs -12.0%) — the user's recovery-reentry idea
  correctly recaptures *some* lost upside — but never recovers the no-SL baseline.
- Mechanism (same as memory's repeated finding): pump trades are V-shaped (dip then
  pump); SL chops at the dip, reentry buys back higher; tight SL fires 800+ stops
  bleeding slippage. avg/trade falls, p5 tail does NOT improve.
TAKEAWAY: the real DD lever is EXPOSURE (W_MAX / target_gross / GRAD_CAP throttle,
already live), NOT stop-loss. To cut DD, lower target_gross (DD scales ~linearly
with gross leverage); do NOT add SL+reentry.

### Leverage frontier (2026-06-28, user: "lower per-position DD lets me lever up")
sl_reentry.py FRONTIER mode sweeps LEV (scales W_MAX & MAX_GROSS, allows gross>1
borrow, tracks ruin). Fair test = CAGR at MATCHED true-DD.
- Throttle ON (GRAD_CAP=0.15): noSL frontier STRICTLY DOMINATES every SL frontier at
  every DD. Best risk-adj = noSL LEV2 (gross~1.2x): CAGR+31% trueDD17.5% Calmar1.77
  (vs current LEV1 +17.4%/14.8%/1.17). No ruin at any LEV - the THROTTLE caps DD
  ~15-25% & prevents blow-up; SL adds nothing.
- Throttle OFF: leverage drives DD->100% for all; SL is WORSE than noSL at every LEV
  (churn bleeds equity). Safe leverage is enabled by the throttle, NOT by SL.
- target_gross=3.0 (current live) ~= LEV5 in MAX_GROSS terms -> past the Calmar peak
  (DD~20%, CAGR+17%, worse than LEV2/3). Efficient zone ~ target_gross 1.2-1.8.
TAKEAWAY: user's "cut DD then lever up" logic is right but the DD lever is EXPOSURE
(W_MAX/target_gross under the GRAD_CAP throttle), never stop-loss.
