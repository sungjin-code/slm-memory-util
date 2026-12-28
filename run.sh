#!/usr/bin/env bash
# Runs everything in Docker. See README.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
die() { echo "error: $*" >&2; exit 1; }
usage() { echo "usage: ./run.sh build|test|check|judge-check|setup|exp1|exp2-slm|exp1-mpt|exp2-slm-mpt|exp1-memorycode|exp2-slm-memorycode|exp3-slm|analyze|status|logs <name>|stop <name|all>"; exit 1; }

cmd=${1:-}; [ -n "$cmd" ] || usage
ENV_FILE=${ENV_FILE:-.env}
[[ $ENV_FILE == /* ]] || ENV_FILE=./$ENV_FILE
[ -f "$ENV_FILE" ] || die "$ENV_FILE not found. Run: cp .env.example .env"
grep -q $'\r' "$ENV_FILE" && die "$ENV_FILE has Windows line endings. Run: sed -i 's/\r\$//' $ENV_FILE"
cli_limit=${LIMIT:-}
set -a; . "$ENV_FILE"; set +a
LIMIT=${cli_limit:-${LIMIT:-}}
IMAGE=${IMAGE:-knowact}
PREFIX=sungjin_  # every container this script starts is named $PREFIX<command>
[[ ${RUN_NAME:-} =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN_NAME must use only letters, digits, . _ -"

# Output root. Its parent must exist, so a clone in the wrong place cannot create a stray folder.
: "${HOST_DATA_ROOT:?set HOST_DATA_ROOT in $ENV_FILE}"
[ -d "$(dirname "$HOST_DATA_ROOT")" ] || die "$(dirname "$HOST_DATA_ROOT") does not exist (from $PWD). Clone the repository where ../../data is the data folder, or set HOST_DATA_ROOT."
mkdir -p "$HOST_DATA_ROOT"
ROOT=$(cd "$HOST_DATA_ROOT" && pwd -P)
LOGS=$ROOT/results/$RUN_NAME/logs

check_gpus() { # name value
    [[ $2 =~ ^[0-7](,[0-7])*$ ]] || die "$1='$2' must be GPU ids 0-7 separated by commas"
    [ -z "$(tr , '\n' <<<"$2" | sort | uniq -d)" ] || die "$1='$2' lists a GPU twice"
}

args=()
base_args() { # cpus gpus
    [[ $1 =~ ^[1-9][0-9]*$ ]] || die "CPU limit '$1' must be a positive integer"
    args=(--init --read-only --tmpfs /tmp:exec --log-driver none
          --user "${SUDO_UID:-$(id -u)}:${SUDO_GID:-$(id -g)}"
          -v "$ROOT:/data" --env-file "$ENV_FILE"
          -e DATA_DIR=/data -e MODEL_DIR=/data/models -e RESULT_DIR=/data/results
          -e "LIMIT=$LIMIT" --cpus "$1" -e "OMP_NUM_THREADS=$1" -e "MKL_NUM_THREADS=$1")
    [ -z "$2" ] || args+=(--gpus "\"device=$2\"" -e "GPU_IDS=$2")
}

start() { # name cpus gpus command...
    local name=$1 cpus=$2 gpus=$3 c=$PREFIX$1; shift 3
    if [ -n "$(docker ps -q -f "name=^$c\$")" ]; then die "$c is already running. Stop it with: ./run.sh stop $name"; fi
    docker rm "$c" >/dev/null 2>&1 || true
    base_args "$cpus" "$gpus"
    docker run -d --name "$c" "${args[@]}" ${extra[@]+"${extra[@]}"} "$IMAGE" "$name" "$@" >/dev/null
    echo "started $c  cpus=$cpus gpus=${gpus:-none} limit=${LIMIT:-all}"
    echo "log: $LOGS/$name.log"
}

extra=()
case $cmd in
build)
    commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
    [ -z "$(git status --porcelain 2>/dev/null || true)" ] || commit=$commit-dirty
    docker build --build-arg "GIT_COMMIT=$commit" -t "$IMAGE" . ;;
test)
    base_args 2 ""
    docker run --rm --name "$PREFIX$cmd" "${args[@]}" --entrypoint python "$IMAGE" test_recovery.py ;;
check)
    for v in EXP1_GPUS EXP2_SLM_GPUS EXP1_MPT_GPUS EXP2_SLM_MPT_GPUS; do check_gpus "$v" "${!v}"; done
    echo "output root: $ROOT"
    base_args 2 "$(tr , '\n' <<<"$EXP1_GPUS,$EXP2_SLM_GPUS,$EXP1_MPT_GPUS,$EXP2_SLM_MPT_GPUS" | sort -u | paste -sd,)"
    docker run --rm --name "$PREFIX$cmd" "${args[@]}" --entrypoint python "$IMAGE" -c '
import os, torch
ids = os.environ["GPU_IDS"].split(",")
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
assert torch.cuda.device_count() == len(ids), f"{torch.cuda.device_count()} GPUs visible, expected {len(ids)}"
for i, g in enumerate(ids):
    x = torch.ones(64, 64, device=i); assert (x @ x)[0, 0] == 64
    free, total = torch.cuda.mem_get_info(i)
    print(f"GPU {g}: {torch.cuda.get_device_name(i)}, {free / 2**30:.1f}/{total / 2**30:.1f} GiB free, OK")
open("/data/.write_test", "w").close(); os.remove("/data/.write_test"); print("/data is writable, OK")' ;;
judge-check)
    base_args 2 ""
    docker run --rm --name "$PREFIX$cmd" "${args[@]}" -e RESULT_DIR=/tmp/r --entrypoint python "$IMAGE" exp2_oracle_context.py judge-check ;;
setup)
    start setup 2 "" sh -c "python fetch_data.py && python prepare_mpt.py && python fetch_memorycode.py && python download_models.py" ;;
exp1 | exp1-mpt)
    if [ "$cmd" = exp1 ]; then gpus=$EXP1_GPUS cpus=$EXP1_CPUS data=(); else gpus=$EXP1_MPT_GPUS cpus=$EXP1_MPT_CPUS data=(mpt); fi
    check_gpus "GPUS of $cmd" "$gpus"
    [[ $gpus != *,* ]] || die "$cmd uses one GPU, but it is set to '$gpus'"
    start "$cmd" "$cpus" "$gpus" python exp1_oracle_retrieval.py ${data[@]+"${data[@]}"} ;;
exp1-memorycode)
    gpus=${EXP1_MEMORYCODE_GPUS:-$EXP1_GPUS}  # defaults: an older .env keeps working
    check_gpus "GPUS of $cmd" "$gpus"
    [[ $gpus != *,* ]] || die "$cmd uses one GPU, but it is set to '$gpus'"
    start "$cmd" "${EXP1_MEMORYCODE_CPUS:-2}" "$gpus" python exp1_oracle_retrieval.py memorycode ;;
exp2-slm-memorycode)
    gpus=${EXP2_SLM_MEMORYCODE_GPUS:-${EXP1_MEMORYCODE_GPUS:-$EXP1_GPUS}}
    check_gpus "GPUS of $cmd" "$gpus"
    [[ $gpus != *,* ]] || die "$cmd uses one GPU, but it is set to '$gpus'"
    cpus=${EXP2_SLM_MEMORYCODE_CPUS:-2}
    extra=(-e "WORKER_THREADS=$cpus")
    start "$cmd" "$cpus" "$gpus" python exp2_oracle_context.py slm memorycode ;;
exp2-slm | exp2-slm-mpt | exp3-slm)
    if [ "$cmd" != exp2-slm-mpt ]; then
        gpus=$EXP2_SLM_GPUS cpus=$EXP2_SLM_CPUS data=()
        [ "$cmd" = exp2-slm ] || { gpus=${EXP3_SLM_GPUS:-$gpus}; cpus=${EXP3_SLM_CPUS:-$cpus}; data=(act); }  # an older .env keeps working
        [ -n "${OPENAI_API_KEY:-}" ] || echo "warning: OPENAI_API_KEY is empty, so judging will stop after generation" >&2
    else
        gpus=$EXP2_SLM_MPT_GPUS cpus=$EXP2_SLM_MPT_CPUS data=(mpt)  # MPT needs no API key
    fi
    check_gpus "GPUS of $cmd" "$gpus"
    n=$(tr , '\n' <<<"$gpus" | wc -l); t=$((cpus / n))
    extra=(-e "WORKER_THREADS=$((t > 0 ? t : 1))")
    start "$cmd" "$cpus" "$gpus" python exp2_oracle_context.py slm ${data[@]+"${data[@]}"} ;;
analyze)
    base_args 2 ""
    docker run --rm --name "$PREFIX$cmd" "${args[@]}" "$IMAGE" analyze python analyze.py && tail -n 30 "$LOGS/analyze.log" ;;
status)
    docker ps -a -f "name=^$PREFIX" --format 'table {{.Names}}\t{{.Status}}'
    for f in "$ROOT/results/$RUN_NAME"/*/status.json; do
        [ -f "$f" ] && { echo "-- $f"; cat "$f"; echo; }
    done
    for f in "$LOGS"/*.log; do [ -f "$f" ] && { echo "-- $f"; tail -n 3 "$f"; }; done; true ;;
logs) tail -n 50 -f "$LOGS/${2:?name}.log" ;;
stop)
    if [ "${2:?name}" = all ]; then  # only the containers of this project, not every sungjin_* one
        for n in setup exp1 exp1-mpt exp1-memorycode exp2-slm exp2-slm-mpt exp2-slm-memorycode exp3-slm; do
            [ -z "$(docker ps -q -f "name=^$PREFIX$n\$")" ] || docker stop "$PREFIX$n"
        done
    else docker stop "$PREFIX$2"; fi ;;
*) usage ;;
esac
