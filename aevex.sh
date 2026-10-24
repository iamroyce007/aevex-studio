#!/bin/bash
# Run AEVEX Studio (API on :8000, editor on :3000) detached from any terminal or app session, so renders and
# analyses keep going when the window that started them closes.
#   ./aevex.sh start | stop | restart | status | logs
# Logs: backend/var/logs/api.log and web.log. Stopping (or restarting) the API interrupts running jobs; status
# lists them first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGS="$ROOT/backend/var/logs"
mkdir -p "$LOGS"

running() { lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | head -1 || true; }

jobs_active() {
  sqlite3 "$ROOT/backend/var/aevex.db" \
    "select kind || ' ' || round(progress*100) || '%' from jobs where status in ('queued','running');" 2>/dev/null || true
}

start() {
  cd "$ROOT"  # same working directory as the editor's launch configuration (.env lives here)
  if [ -n "$(running 8000)" ]; then echo "API already running (pid $(running 8000))"; else
    nohup "$ROOT/backend/.venv/bin/python" -m aevex.cli serve --port 8000 >>"$LOGS/api.log" 2>&1 </dev/null &
    disown; echo "API starting (log: backend/var/logs/api.log)"
  fi
  if [ -n "$(running 3000)" ]; then echo "Editor already running (pid $(running 3000))"; else
    nohup npm --prefix "$ROOT/frontend" run dev >>"$LOGS/web.log" 2>&1 </dev/null &
    disown; echo "Editor starting (log: backend/var/logs/web.log)"
  fi
  for _ in $(seq 1 60); do
    [ -n "$(running 8000)" ] && [ -n "$(running 3000)" ] && break
    sleep 1
  done
  status
}

stop() {
  local active; active="$(jobs_active)"
  if [ -n "$active" ] && [ "${1:-}" != "--force" ]; then
    echo "Jobs still running; stopping now interrupts them:"; echo "$active" | sed 's/^/  /'
    echo "Run './aevex.sh stop --force' to stop anyway."; exit 1
  fi
  for port in 8000 3000; do
    pid="$(running $port)"; [ -n "$pid" ] && kill "$pid" && echo "stopped :$port (pid $pid)"
  done
  return 0
}

status() {
  for port in 8000 3000; do
    pid="$(running $port)"
    if [ -n "$pid" ]; then echo ":$port running (pid $pid)"; else echo ":$port not running"; fi
  done
  local active; active="$(jobs_active)"
  [ -n "$active" ] && { echo "Active jobs:"; echo "$active" | sed 's/^/  /'; }
  echo "Editor: http://localhost:3000"
}

case "${1:-status}" in
  start) start ;;
  stop) stop "${2:-}" ;;
  restart) stop "${2:-}"; sleep 2; start ;;
  status) status ;;
  logs) tail -n 40 -f "$LOGS/api.log" ;;
  *) echo "usage: ./aevex.sh start|stop [--force]|restart [--force]|status|logs"; exit 2 ;;
esac
