#!/usr/bin/env bash
# =============================================================================
# run_alt_burst.sh — single entry point for the alt_burst Lighter burst strategy
#
#   Strategy: catch +20%/48h alt pumps. Decisions on CLOSED 1h Bybit/Binance bars;
#   breakout +1% confirm (15m highs) for entry; trail +20% exit. Execution + live
#   intra-hour prices on Lighter (zero-fee DEX). NO Hyperliquid, NO lead-lag.
#
#   DATA SOURCES (what this fetches while running):
#     * Bybit  /v5/market/kline (primary)  — 1h OHLCV/turnover for ~114 symbols
#     * Binance fapi klines (fallback)      — same, when Bybit lacks a symbol
#         -> these drive the MODEL/SIGNAL (features.py). Refreshed top-of-hour.
#     * Lighter WS/REST (LighterMarket)     — live best bid/ask + mark price for
#         intra-hour breakout-confirm & trailing; account balance & positions.
#         -> Lighter is ALSO the execution venue (orders). NO Bybit orders.
#   i.e. Bybit/Binance = read-only signal; Lighter = read live prices + trade.
#
# Self-contained: uses $ROOT/.venv (built from /usr/bin/python3.14 + requirements.txt
# by `setup`, or auto-built on first `start`). NO pair_trades dependency.
#
# usage:
#   live/main/run_alt_burst.sh setup           # build the local .venv (one-time)
#   live/main/run_alt_burst.sh start          # LIVE (REAL Lighter orders) — default
#   live/main/run_alt_burst.sh start --paper   # PAPER (dry-run, no real orders)
#   live/main/run_alt_burst.sh status          # one-shot status + refresh dashboard
#   live/main/run_alt_burst.sh stop            # stop daemon + dashboard + server
# =============================================================================
set -uo pipefail

ROOT=/home/tc/trading/alt_burst
VENV="$ROOT/.venv"                    # self-contained: built by setup (see below)
PY="$VENV/bin/python"
STATE="$ROOT/live_state"
LOG="$STATE/alt_burst.log"
PIDFILE="$STATE/alt_burst.pid"        # tick loop
DASHPID="$STATE/dashboard.pid"        # dashboard refresher
SRVPID="$STATE/httpd.pid"             # http server
HTML="$STATE/dashboard.html"
TICK_MINUTES=${TICK_MINUTES:-15}
DASH_PORT=${DASH_PORT:-8787}
mkdir -p "$STATE"

ts() { date -u +%FT%TZ; }
# dashboard.py is stdlib-only: use the local venv if built, else any python3
_dpy() { [ -x "$PY" ] && echo "$PY" || command -v python3; }
_dash() { "$(_dpy)" "$ROOT/live/main/dashboard.py" --state "$STATE" --log "$LOG" \
                --pid "$PIDFILE" --out "$HTML" >/dev/null 2>&1; }

print_dashboard_help() {
  echo
  echo "  ┌─ DASHBOARD ────────────────────────────────────────────────"
  echo "  │ Browser : http://localhost:${DASH_PORT}/dashboard.html"
  echo "  │ File    : file://$HTML"
  echo "  │ (auto-refreshes every 20s; regenerated every 30s while running)"
  echo "  │ Live log: tail -f $LOG"
  echo "  └────────────────────────────────────────────────────────────"
  echo
}

cmd_stop() {
  for pf in "$PIDFILE" "$DASHPID" "$SRVPID"; do
    if [ -f "$pf" ] && kill -0 "$(cat "$pf" 2>/dev/null)" 2>/dev/null; then
      kill "$(cat "$pf")" 2>/dev/null && echo "stopped $(basename "$pf") (pid $(cat "$pf"))"
    fi
    rm -f "$pf"
  done
  echo "[$(ts)] stopped via run_alt_burst.sh" >> "$LOG"
}

cmd_status() {
  _dash
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    echo "daemon: RUNNING (pid $(cat "$PIDFILE"))"
  else
    echo "daemon: STOPPED"
  fi
  "$(_dpy)" - "$STATE/positions_live.json" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(f"peak_equity=${d.get('peak_equity',0):.2f}  open={len(d.get('open_trades',{}))}  pending={len(d.get('pending',{}))}")
except Exception: print("(no state yet)")
PYEOF
  print_dashboard_help
}

# ---- the per-tick loop (this process IS the daemon) -------------------------
run_loop() {
  local submit="$1"
  cd "$ROOT" || exit 1
  eval "$(grep -E '^export lighter_api=' ~/.bashrc)" 2>/dev/null
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  export PYTHONPATH="$ROOT"
  export LIVE_SUBMIT="$submit"
  local step=$(( TICK_MINUTES * 60 ))
  echo "[$(ts)] LOOP start pid=$$ LIVE_SUBMIT=$submit (every ${TICK_MINUTES}m, breakout+trail intra-hour)" >> "$LOG"
  # run one tick immediately so the dashboard is populated fast
  "$PY" live/app/runner.py >> "$LOG" 2>&1
  while true; do
    [ -f "$STATE/STOP" ] && { echo "[$(ts)] STOP file, exit" >> "$LOG"; rm -f "$STATE/STOP"; break; }
    local now next; now=$(date -u +%s); next=$(( (now/step + 1)*step + 120 ))
    sleep $(( next - now ))
    [ -f "$STATE/STOP" ] && { echo "[$(ts)] STOP file, exit" >> "$LOG"; rm -f "$STATE/STOP"; break; }
    local minute; minute=$(( 10#$(date -u +%M) ))
    local refresh=""; [ "$minute" -ge "$TICK_MINUTES" ] && refresh="--no-refresh"
    echo "[$(ts)] tick ${refresh:-(refresh klines)} ---" >> "$LOG"
    "$PY" live/app/runner.py $refresh >> "$LOG" 2>&1
  done
}

# dashboard refresher: regenerate the HTML every 30s
run_dash_loop() { while true; do _dash; sleep 30; done; }

# ---- self-contained venv (no pair_trades dependency) ------------------------
# Builds $ROOT/.venv from the system python3.14 and the pinned requirements.txt.
BASE_PY=${BASE_PY:-/usr/bin/python3.14}
ensure_venv() {
  if "$PY" -c "import lighter,lightgbm,numpy,pandas,requests,sklearn" 2>/dev/null; then
    return 0
  fi
  echo "setting up self-contained venv at $VENV ..."
  [ -x "$BASE_PY" ] || { echo "FATAL: base python not found: $BASE_PY (set BASE_PY=...)"; exit 1; }
  [ -d "$VENV" ] || "$BASE_PY" -m venv "$VENV" || { echo "FATAL: venv create failed"; exit 1; }
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r "$ROOT/requirements.txt" || { echo "FATAL: pip install failed"; exit 1; }
  "$PY" -c "import lighter,lightgbm,numpy,pandas,requests,sklearn" \
    || { echo "FATAL: deps still missing after install"; exit 1; }
  echo "venv ready."
}

cmd_start() {
  local submit=1                          # LIVE is the default (real Lighter orders)
  [ "${1:-}" = "--paper" ] && submit=0
  [ "${1:-}" = "--live" ]  && submit=1    # accepted for backward compat / explicitness

  # single-instance guard
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    echo "already running (pid $(cat "$PIDFILE")). 'stop' first."; exit 1
  fi
  # preflight
  ensure_venv
  ls "$STATE"/model_*.txt >/dev/null 2>&1 || \
    echo "WARN: no trained model in $STATE (run: PYTHONPATH=$ROOT $PY live/train_model.py)"
  if [ "$submit" = 1 ]; then
    grep -qE '^export lighter_api=' ~/.bashrc || \
      { echo "FATAL: --live needs \$lighter_api in ~/.bashrc"; exit 1; }
    echo "!!  LIVE MODE: this will place REAL orders on Lighter with real funds."
    read -r -p "!!  type 'LIVE' to confirm: " ok; [ "$ok" = "LIVE" ] || { echo "aborted."; exit 1; }
  fi

  echo "starting alt_burst ($([ "$submit" = 1 ] && echo LIVE || echo PAPER)) ..."
  # 1) tick loop
  ( run_loop "$submit" ) & echo $! > "$PIDFILE"
  # 2) dashboard refresher
  _dash
  ( run_dash_loop ) & echo $! > "$DASHPID"
  # 3) http server for the dashboard (best-effort)
  if ! { [ -f "$SRVPID" ] && kill -0 "$(cat "$SRVPID" 2>/dev/null)" 2>/dev/null; }; then
    ( cd "$STATE" && exec "$PY" -m http.server "$DASH_PORT" --bind 127.0.0.1 ) \
        >/dev/null 2>&1 & echo $! > "$SRVPID"
  fi

  echo "  tick loop  pid $(cat "$PIDFILE")  (LIVE_SUBMIT=$submit, every ${TICK_MINUTES}m)"
  echo "  dashboard  pid $(cat "$DASHPID")  http server pid $(cat "$SRVPID")"
  print_dashboard_help
  echo "  stop with: $0 stop"
}

case "${1:-start}" in
  setup)  ensure_venv;;
  start)  shift 2>/dev/null; cmd_start "${1:-}";;
  stop)   cmd_stop;;
  status) cmd_status;;
  *) echo "usage: $0 {setup | start [--paper] | status | stop}"; exit 1;;
esac
