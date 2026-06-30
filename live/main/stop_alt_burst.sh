#!/usr/bin/env bash
# =============================================================================
# stop_alt_burst.sh — stop everything started by run_alt_burst.sh start
#
#   Stops the three background processes (tick loop, dashboard refresher, http
#   server) recorded in live_state/*.pid, escalates SIGTERM -> SIGKILL if a
#   process refuses to die, then sweeps up any orphaned runner.py / http.server
#   children left behind mid-tick. Safe to run repeatedly (idempotent).
#
#   usage:
#     live/main/stop_alt_burst.sh           # graceful stop
#     live/main/stop_alt_burst.sh --force   # skip grace period, SIGKILL fast
# =============================================================================
set -uo pipefail

ROOT=/home/tc/trading/alt_burst
STATE="$ROOT/live_state"
LOG="$STATE/alt_burst.log"
PIDFILE="$STATE/alt_burst.pid"        # tick loop
DASHPID="$STATE/dashboard.pid"        # dashboard refresher
SRVPID="$STATE/httpd.pid"             # http server
GRACE=${GRACE:-5}                     # seconds to wait before SIGKILL
[ "${1:-}" = "--force" ] && GRACE=0

ts() { date -u +%FT%TZ; }

# drop the sentinel so a sleeping tick loop also exits cleanly on its own
touch "$STATE/STOP" 2>/dev/null || true

stop_pidfile() {
  local pf="$1" name="$2" pid
  [ -f "$pf" ] || return 0
  pid=$(cat "$pf" 2>/dev/null)
  if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null
    # wait up to GRACE seconds for a clean exit
    for _ in $(seq 1 "$GRACE"); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null && echo "killed -9 $name (pid $pid)"
    else
      echo "stopped $name (pid $pid)"
    fi
  else
    echo "$name not running"
  fi
  rm -f "$pf"
}

stop_pidfile "$PIDFILE" "tick loop"
stop_pidfile "$DASHPID" "dashboard"
stop_pidfile "$SRVPID"  "http server"

# sweep orphaned children scoped to this repo (best-effort; ignores other repos).
# the http server is already covered by its pidfile above; we do NOT broad-pkill
# http.server here to avoid killing unrelated servers on the host.
pkill -f "$ROOT/live/app/runner.py"     2>/dev/null && echo "swept stray runner.py"
pkill -f "$ROOT/live/main/dashboard.py" 2>/dev/null && echo "swept stray dashboard.py"

rm -f "$STATE/STOP"
echo "[$(ts)] stopped via stop_alt_burst.sh" >> "$LOG" 2>/dev/null || true
echo "alt_burst stopped."
