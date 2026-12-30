#!/usr/bin/env bash
# Prepare exp5 now, wait for a running exp4-slm to end, then run exp5-slm and exp5-slm-transfer one after another.
#   nohup bash run_exp5.sh > run_exp5.out 2>&1 &
# Safe to run again: finished work is kept. PLAN_RUN / TRANSFER_RUN are the RUN_NAMEs that hold the baselines.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PLAN_RUN=${PLAN_RUN:-run2}          # has exp3_act_<model>
TRANSFER_RUN=${TRANSFER_RUN:-run1}  # has exp2_mpt_<model>
PREFIX=sungjin_  # same as run.sh
say() { echo "$(date '+%F %T') $*"; }
die() { say "error: $*" >&2; exit 1; }
running() { [ -n "$(docker ps -q -f "name=^$PREFIX$1\$")" ]; }

# Everything that can fail early is checked before the long wait.
(
    . "${ENV_FILE:-./.env}"
    for f in "$PLAN_RUN/exp3_act_${SLM_MODEL##*/}/judge.jsonl" "$TRANSFER_RUN/exp2_mpt_${SLM_MODEL##*/}/config.json"; do
        [ -f "$HOST_DATA_ROOT/results/$f" ] || die "baseline $HOST_DATA_ROOT/results/$f not found. Set PLAN_RUN / TRANSFER_RUN."
    done
)
bash ./run.sh build  # a running experiment keeps its old image
bash ./run.sh test
bash ./run.sh judge-check
running setup || bash ./run.sh setup
[ "$(docker wait "${PREFIX}setup")" = 0 ] || die "setup failed. See: bash run.sh logs setup"

if running exp4-slm; then
    say "READY. Waiting for exp4-slm. You can log out now."
    say "exp4-slm ended with exit code $(docker wait "${PREFIX}exp4-slm")"
fi

failed=
one() { # name run_name: a failure here must not stop the next experiment
    say "start $1 (RUN_NAME=$2)"
    running "$1" || RUN_NAME=$2 bash ./run.sh "$1" || { failed+=" $1"; return 0; }
    local code; code=$(docker wait "$PREFIX$1")
    say "$1 ended with exit code $code"
    [ "$code" = 0 ] || failed+=" $1"
}
one exp5-slm "$PLAN_RUN"
one exp5-slm-transfer "$TRANSFER_RUN"
[ -z "$failed" ] || die "failed:$failed"
say "all finished"
