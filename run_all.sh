#!/usr/bin/env bash
# build -> GPU check -> judge check -> download -> run all four experiments one after another. See README.md.
# Safe to run again: finished work is kept and running experiments are left alone.
# LIMIT=5 bash run_all.sh makes a trial run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
run() { bash ./run.sh "$@"; }
PREFIX=sungjin_  # same as run.sh
EXPERIMENTS="exp1 exp1-mpt exp2-slm exp2-slm-mpt"
running() { [ -n "$(docker ps -q -f "name=^$PREFIX$1\$")" ]; }

# Rebuilding while experiments run is fine: they keep their old image.
run build
run check
run judge-check

if ! running setup; then run setup; fi
echo "waiting for setup (the first download takes about 30 minutes)..."
code=$(docker wait "${PREFIX}setup")
[ "$code" = 0 ] || { echo "error: setup failed (exit $code). See: bash run.sh logs setup" >&2; exit 1; }

# One after another: they all use the same GPUS. Takes many hours, so use: nohup bash run_all.sh > run_all.out &
for e in $EXPERIMENTS; do
    if running "$e"; then echo "$e is already running"; else run "$e"; fi
    code=$(docker wait "$PREFIX$e")
    [ "$code" = 0 ] || { echo "error: $e failed (exit $code). See: bash run.sh logs $e" >&2; exit 1; }
done
echo "all finished. Results: bash run.sh status"
