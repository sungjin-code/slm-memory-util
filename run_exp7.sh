#!/usr/bin/env bash
# From an empty RUN_NAME: exp3 -> exp6 -> exp7 -> exp8, one after another. Nothing from an earlier run is needed.
#   RUN_NAME=run3 nohup bash run_exp7.sh > run_exp7.out 2>&1 &
# Safe to run again: finished work is kept. LIMIT=5 runs the whole chain on 5 tests first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${RUN_NAME:?give a run name, e.g. RUN_NAME=run3 bash run_exp7.sh}"
export RUN_NAME
# The planner of the reported exp6 run (fits on one GPU, batched), whatever the env file says
export PLANNER_MODEL=${PLANNER_MODEL:-Qwen/Qwen3-8B} PLANNER_GPUS=${PLANNER_GPUS:-1}
PREFIX=sungjin_  # same as run.sh
say() { echo "$(date '+%F %T') $*"; }
die() { say "error: $*" >&2; exit 1; }
running() { [ -n "$(docker ps -q -f "name=^$PREFIX$1\$")" ]; }

bash ./run.sh build  # a running experiment keeps its old image
bash ./run.sh test
bash ./run.sh judge-check
running setup || bash ./run.sh setup
[ "$(docker wait "${PREFIX}setup")" = 0 ] || die "setup failed. See: bash run.sh logs setup"

# Each step reads what the earlier ones wrote, so the first failure stops the chain.
for step in exp3-slm exp6-slm exp7-notes exp7-slm exp8-slm; do
    say "start $step"
    running "$step" || bash ./run.sh "$step"
    code=$(docker wait "$PREFIX$step")
    [ "$code" = 0 ] || die "$step ended with exit code $code. See: bash run.sh logs $step"
    say "$step finished"
done
say "all finished"
