#!/usr/bin/env bash
# Run the frozen national model on one state (or one part of a big state) and keep only block-level aggregates.
# Streams that state's inputs into a work folder and deletes them when done.
#
# Usage: bash run_state.sh TASK            e.g.  bash run_state.sh VT    or    bash run_state.sh TX:2/4
# Settings (environment, all optional):
#   WELLCHECK_PY      python with the worker requirements      (default: .venv-worker/bin/python next to this repo)
#   WELLCHECK_WORK    scratch folder for streamed inputs        (default: ./national_work)
#   WELLCHECK_EPA     folder with epa_well_estimates_2020_blocks_<FIPS>.csv   (default: ./national_epa)
#   WELLCHECK_OUT     where outputs go                          (default: ./national_out)
#   WELLCHECK_MODEL   folder with model_national.txt + model_meta.json        (default: this folder's model/)
#   WELLCHECK_WORKER  your name, written into each output       (default: unnamed)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${WELLCHECK_PY:-$ROOT/.venv-worker/bin/python}"
[ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
WORK="${WELLCHECK_WORK:-$PWD/national_work}"; EPA="${WELLCHECK_EPA:-$PWD/national_epa}"
OUT="${WELLCHECK_OUT:-$PWD/national_out}"; MODEL="${WELLCHECK_MODEL:-$HERE/model}"
mkdir -p "$WORK" "$OUT"
"$PY" "$HERE/run_state.py" "$1" "$WORK" "$EPA" "$OUT" "$MODEL"
