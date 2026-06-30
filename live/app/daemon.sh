#!/usr/bin/env bash
# Live trading daemon for the alt_burst Lighter burst strategy.
# Runs the runner every TICK_MINUTES (default 15) so breakout-confirm entries and
# trailing exits are checked intra-hour against LIVE Lighter prices (engine uses
# mark_price between closed bars). Klines are refreshed only on the top-of-hour
# tick (a new 1h bar = a new signal); intra-hour ticks skip refresh to avoid
# hammering the data APIs and only manage pending/open positions.
# Stop with: touch live_state/STOP  (or kill the process).
set -uo pipefail
cd /home/tc/trading/alt_burst
LOG=live_state/daemon.log
mkdir -p live_state
# single-instance guard (a stale grep/pgrep can falsely "see" a daemon; use a pidfile)
PIDFILE=live_state/daemon.pid
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] daemon already running (pid $(cat "$PIDFILE")), abort" >> "$LOG"
  exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT
eval "$(grep -E '^export lighter_api=' ~/.bashrc)"
source /home/tc/trading/alt_burst/.venv/bin/activate
export PYTHONPATH=/home/tc/trading/alt_burst
export LIVE_SUBMIT=1

INTERVAL_MIN=${TICK_MINUTES:-15}
STEP=$(( INTERVAL_MIN * 60 ))
echo "[$(date -u +%FT%TZ)] daemon start pid=$$ (Lighter live, 3x gross, min-lot; every ${INTERVAL_MIN}m, breakout+trail intra-hour)" >> "$LOG"
while true; do
  if [ -f live_state/STOP ]; then
    echo "[$(date -u +%FT%TZ)] STOP file found, exiting" >> "$LOG"; break
  fi
  # sleep to the next INTERVAL_MIN boundary + 2 min offset (closed bar / data settled)
  now=$(date -u +%s)
  next=$(( (now/STEP + 1)*STEP + 120 ))
  sleep $(( next - now ))
  [ -f live_state/STOP ] && { echo "[$(date -u +%FT%TZ)] STOP" >> "$LOG"; break; }
  # refresh klines only on the top-of-hour tick (minute < INTERVAL_MIN)
  minute=$(( 10#$(date -u +%M) ))
  if [ "$minute" -lt "$INTERVAL_MIN" ]; then REFRESH=""; else REFRESH="--no-refresh"; fi
  echo "[$(date -u +%FT%TZ)] tick ${REFRESH:-(refresh)} ---" >> "$LOG"
  python3 live/app/runner.py $REFRESH >> "$LOG" 2>&1
done
