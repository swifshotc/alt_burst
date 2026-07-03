#!/usr/bin/env bash
# Live trading daemon for the alt_burst Lighter burst strategy (15m-base model).
# Runs the runner every TICK_MINUTES (default 15). EVERY tick refreshes the 15m
# klines store (a new 15m bar = a new signal), scores, enters (market), and
# manages TP+20% / 48h time-stop exits on closed 15m bars.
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
echo "[$(date -u +%FT%TZ)] daemon start pid=$$ (Lighter live, 15m-base model, min-lot; every ${INTERVAL_MIN}m, market entry + TP20/48h timestop)" >> "$LOG"
while true; do
  if [ -f live_state/STOP ]; then
    echo "[$(date -u +%FT%TZ)] STOP file found, exiting" >> "$LOG"; break
  fi
  # sleep to the next INTERVAL_MIN boundary + 2 min offset (closed bar / data settled)
  now=$(date -u +%s)
  next=$(( (now/STEP + 1)*STEP + 120 ))
  sleep $(( next - now ))
  [ -f live_state/STOP ] && { echo "[$(date -u +%FT%TZ)] STOP" >> "$LOG"; break; }
  # 15m-base signal: refresh the 15m store EVERY tick (new bar = new signal)
  echo "[$(date -u +%FT%TZ)] tick (refresh) ---" >> "$LOG"
  python3 live/app/runner.py >> "$LOG" 2>&1
done
