#!/usr/bin/env bash
# Run every todo task in the queue with J workers in parallel on this machine (start with 3 on a 16 GB Mac). Each
# worker claims a task, runs run_state.sh, and marks it done or failed; rerun to resume after a stop.
#
# Usage: bash run_queue.sh QUEUE.csv [J]
# First:  python queue_states.py init QUEUE.csv              (all 50 states + DC)
#    or   python queue_states.py init QUEUE.csv --only VT,NH  (your assignment)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
Q="$1"; J="${2:-3}"
PY="${WELLCHECK_PY:-$ROOT/.venv-worker/bin/python}"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
LOGS="${WELLCHECK_OUT:-$PWD/national_out}/logs"; mkdir -p "$LOGS"
worker() {
  local name="w$1"
  while T=$("$PY" "$HERE/queue_states.py" claim "$Q" "$name"); do
    L="$LOGS/${T//[:\/]/_}.log"
    echo "$(date +%T) $name start $T"
    if bash "$HERE/run_state.sh" "$T" > "$L" 2>&1; then
      "$PY" "$HERE/queue_states.py" mark "$Q" "$T" done
      echo "$(date +%T) $name done  $T"
    else
      "$PY" "$HERE/queue_states.py" mark "$Q" "$T" failed "see $L"
      echo "$(date +%T) $name FAILED $T (log: $L)"
    fi
    df -h "${WELLCHECK_WORK:-$PWD/national_work}" | tail -1
  done
}
for i in $(seq 1 "$J"); do worker "$i" & sleep 5; done
wait
"$PY" "$HERE/queue_states.py" status "$Q"
