#!/usr/bin/env bash
# Runs everything in Docker. See README.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
die() { echo "error: $*" >&2; exit 1; }
usage() { echo "usage: ./run.sh build|test|check|judge-check|setup|models|exp1|exp2-slm|exp1-mpt|exp2-slm-mpt|exp1-memorycode|exp2-slm-memorycode|exp3-slm|exp4-slm|exp5-slm|exp5-slm-transfer|exp6-slm|exp7-notes|exp7-slm|exp8-slm|exp7-all|analyze|status|logs <name>|stop <name|all>"; exit 1; }

cmd=${1:-}; [ -n "$cmd" ] || usage
ENV_FILE=${ENV_FILE:-.env}
[[ $ENV_FILE == /* ]] || ENV_FILE=./$ENV_FILE
[ -f "$ENV_FILE" ] || die "$ENV_FILE not found. Run: cp .env.example .env"
grep -q $'\r' "$ENV_FILE" && die "$ENV_FILE has Windows line endings. Run: sed -i 's/\r\$//' $ENV_FILE"
cli_limit=${LIMIT:-} cli_gpus=${GPUS:-} cli_cpus=${CPUS:-} cli_run=${RUN_NAME:-} cli_pgpus=${PLANNER_GPUS:-} cli_pmodel=${PLANNER_MODEL:-}  # these beat the env file
set -a; . "$ENV_FILE"; set +a
LIMIT=${cli_limit:-${LIMIT:-}}
GPUS=${cli_gpus:-${GPUS:-}}
CPUS=${cli_cpus:-${CPUS:-}}
RUN_NAME=${cli_run:-${RUN_NAME:-}}
PLANNER_GPUS=${cli_pgpus:-${PLANNER_GPUS:-}}
PLANNER_MODEL=${cli_pmodel:-${PLANNER_MODEL:-}}
IMAGE=${IMAGE:-knowact}
NOTE_MODEL=${NOTE_MODEL:-Qwen/Qwen3-8B}  # exp4; containers get it even if the env file lacks it
PLANNER_MODEL=${PLANNER_MODEL:-Qwen/Qwen3-32B}  # exp6; only `models` downloads it, setup does not
PREFIX=sungjin_  # every container this script starts is named $PREFIX<command>
[[ ${RUN_NAME:-} =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN_NAME must use only letters, digits, . _ -"

# exp7-all is run_exp7.sh kept running on the host: it starts one step container after another
chain_pid() { pgrep -u "$(id -u)" -f 'run_exp7\.sh$' || true; }

# Output root. Its parent must exist, so a clone in the wrong place cannot create a stray folder.
: "${HOST_DATA_ROOT:?set HOST_DATA_ROOT in $ENV_FILE}"
[ -d "$(dirname "$HOST_DATA_ROOT")" ] || die "$(dirname "$HOST_DATA_ROOT") does not exist (from $PWD). Clone the repository where ../../data is the data folder, or set HOST_DATA_ROOT."
mkdir -p "$HOST_DATA_ROOT"
ROOT=$(cd "$HOST_DATA_ROOT" && pwd -P)
LOGS=$ROOT/results/$RUN_NAME/logs

need_gpus() {
    [[ $GPUS =~ ^[0-7](,[0-7])*$ ]] || die "GPUS='$GPUS' in $ENV_FILE must be GPU ids 0-7 separated by commas"
    [ -z "$(tr , '\n' <<<"$GPUS" | sort | uniq -d)" ] || die "GPUS='$GPUS' lists a GPU twice"
    [ -n "$CPUS" ] || die "set CPUS in $ENV_FILE"
}

args=()
base_args() { # cpus gpus
    [[ $1 =~ ^[1-9][0-9]*$ ]] || die "CPU limit '$1' must be a positive integer"
    args=(--init --read-only --tmpfs /tmp:exec --log-driver none
          --user "${SUDO_UID:-$(id -u)}:${SUDO_GID:-$(id -g)}"
          -v "$ROOT:/data" --env-file "$ENV_FILE"
          -e DATA_DIR=/data -e MODEL_DIR=/data/models -e RESULT_DIR=/data/results
          -e "LIMIT=$LIMIT" -e "RUN_NAME=$RUN_NAME" -e "NOTE_MODEL=$NOTE_MODEL" --cpus "$1" -e "OMP_NUM_THREADS=$1" -e "MKL_NUM_THREADS=$1")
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
    need_gpus
    echo "output root: $ROOT"
    base_args 2 "$GPUS"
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
models)
    extra=(-e "PLANNER_MODEL=$PLANNER_MODEL")
    start models 2 "" python download_models.py ;;
exp7-all)  # exp3 -> exp6 -> exp7 -> exp8 in the background
    need_gpus
    [ -z "$(chain_pid)" ] || die "exp7-all is already running. Stop it with: ./run.sh stop exp7-all"
    [ ! -f "$ROOT/results/$RUN_NAME/exp3_act_${SLM_MODEL##*/}/judge.jsonl" ] ||
        echo "note: RUN_NAME=$RUN_NAME already has results, which are kept. Use a new name to generate from scratch."
    export ENV_FILE RUN_NAME LIMIT GPUS CPUS
    # the planner of the reported exp6 run (fits on one GPU), whatever the env file says
    PLANNER_MODEL=${cli_pmodel:-Qwen/Qwen3-8B} PLANNER_GPUS=${cli_pgpus:-1} nohup bash run_exp7.sh >>run_exp7.out 2>&1 &
    echo "started exp7-all  RUN_NAME=$RUN_NAME gpus=$GPUS limit=${LIMIT:-all}"
    echo "progress: ./run.sh status    log: $PWD/run_exp7.out" ;;
exp7-notes)  # judge API only
    start "$cmd" 2 "" python judge_notes.py ;;
exp1 | exp1-mpt | exp1-memorycode)  # one GPU
    data=(${cmd#exp1}); data=(${data[@]+"${data[@]#-}"})
    need_gpus
    start "$cmd" "$CPUS" "${GPUS%%,*}" python exp1_oracle_retrieval.py ${data[@]+"${data[@]}"} ;;
exp2-slm-memorycode)  # one GPU
    need_gpus
    extra=(-e "WORKER_THREADS=$CPUS")
    start "$cmd" "$CPUS" "${GPUS%%,*}" python exp2_oracle_context.py slm memorycode ;;
exp2-slm | exp2-slm-mpt | exp3-slm | exp4-slm | exp5-slm | exp5-slm-transfer | exp6-slm | exp7-slm | exp8-slm)  # one worker per GPU
    case $cmd in exp2-slm) data=() ;; exp2-slm-mpt) data=(mpt) ;; exp3-slm) data=(act) ;; exp4-slm) data=(notes) ;; exp5-slm) data=(plan) ;; exp5-slm-transfer) data=(transfer) ;; exp6-slm) data=(planner) ;; exp7-slm) data=(diag) ;; esac
    script=(exp2_oracle_context.py slm ${data[@]+"${data[@]}"})
    [ "$cmd" != exp8-slm ] || script=(train_sft.py)  # trains, then generates and judges
    [ "$cmd" = exp2-slm-mpt ] || [ "$cmd" = exp5-slm-transfer ] || [ -n "${OPENAI_API_KEY:-}" ] ||  # MPT needs no API key
        echo "warning: OPENAI_API_KEY is empty, so judging will stop after generation" >&2
    need_gpus
    if [ "$cmd" = exp4-slm ] && [ ! -f "$ROOT/results/$RUN_NAME/exp3_act_${SLM_MODEL##*/}/judge.jsonl" ]; then
        echo "warning: no exp3 results under RUN_NAME=$RUN_NAME, so exp4 has no baseline. Stop it and fix RUN_NAME if exp3 ran under another name." >&2
    fi
    base= ; case $cmd in exp5-slm | exp6-slm) base=exp3_act_${SLM_MODEL##*/}/judge.jsonl ;; exp5-slm-transfer) base=exp2_mpt_${SLM_MODEL##*/}/config.json ;; esac
    if [ -n "$base" ] && [ ! -f "$ROOT/results/$RUN_NAME/$base" ]; then
        echo "warning: $base not found under RUN_NAME=$RUN_NAME, so $cmd has no baseline. Stop it and fix RUN_NAME if that run used another name." >&2
    fi
    n=$(tr , '\n' <<<"$GPUS" | wc -l); t=$((CPUS / n))
    extra=(-e "WORKER_THREADS=$((t > 0 ? t : 1))")
    [ "$cmd" != exp6-slm ] || extra+=(-e "PLANNER_MODEL=$PLANNER_MODEL" -e "PLANNER_GPUS=${PLANNER_GPUS:-4}")
    start "$cmd" "$CPUS" "$GPUS" python "${script[@]}" ;;
analyze)
    base_args 2 ""
    docker run --rm --name "$PREFIX$cmd" "${args[@]}" "$IMAGE" analyze python analyze.py && tail -n 30 "$LOGS/analyze.log" ;;
status)  # only what is running now; if nothing is, the one started last
    if [ -f run_exp7.out ]; then
        if [ -n "$(chain_pid)" ]; then echo "== exp7-all: running"; else echo "== exp7-all: not running"; fi
        tail -n 3 run_exp7.out
    fi
    names=$(docker ps -f "name=^$PREFIX" --format '{{.Names}}')
    [ -n "$names" ] || names=$(docker ps -n 1 -f "name=^$PREFIX" --format '{{.Names}}')
    [ -n "$names" ] || echo "no containers"
    m=${SLM_MODEL##*/}
    for c in $names; do
        n=${c#"$PREFIX"}
        # the RUN_NAME and LIMIT the container was started with, which need not be those of the env file
        vars=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$c")
        run=$(sed -n 's/^RUN_NAME=//p' <<<"$vars"); run=${run:-$RUN_NAME}
        limit=$(sed -n 's/^LIMIT=//p' <<<"$vars")
        logs=$ROOT/results/$run/logs
        docker ps -a -f "name=^$c\$" --format 'table {{.Names}}\t{{.Status}}'
        case $n in
            exp1 | exp1-mpt | exp1-memorycode) d=${n//-/_} ;;
            exp2-slm) d=exp2_$m ;;
            exp2-slm-mpt) d=exp2_mpt_$m ;;
            exp2-slm-memorycode) d=exp2_memorycode_$m ;;
            exp3-slm) d=exp3_act_$m ;;
            exp4-slm) d=exp4_notes_$m ;;
            exp5-slm) d=exp5_plan_$m ;;
            exp5-slm-transfer) d=exp5_transfer_$m ;;
            exp6-slm) d=exp6_planner_$m ;;
            exp7-notes) d=exp7_notes_$m ;;
            exp7-slm) d=exp7_diag_$m ;;
            exp8-slm) d=exp8_sft_$m; [ -z "$limit" ] || d=${d}_trial ;;
            *) d= ;;  # setup, models: no progress file
        esac
        f=$ROOT/results/$run/$d/status.json
        if [ -n "$d" ] && [ -f "$f" ]; then echo "-- $f"; cat "$f"; echo; fi
        if [ -f "$logs/$n.log" ]; then echo "-- $logs/$n.log"; tail -n 5 "$logs/$n.log"; fi
    done ;;
logs) tail -n 50 -f "$LOGS/${2:?name}.log" ;;
stop)
    if [ "${2:?name}" = all ] || [ "$2" = exp7-all ]; then  # the script first, or it reports the stopped step as failed
        pid=$(chain_pid); [ -z "$pid" ] || { kill $pid; echo "stopped exp7-all"; }
    fi
    if [ "$2" = exp7-all ]; then
        for n in setup exp3-slm exp6-slm exp7-notes exp7-slm exp8-slm; do
            [ -z "$(docker ps -q -f "name=^$PREFIX$n\$")" ] || docker stop "$PREFIX$n"
        done
    elif [ "$2" = all ]; then  # only the containers of this project, not every sungjin_* one
        for n in setup models exp1 exp1-mpt exp1-memorycode exp2-slm exp2-slm-mpt exp2-slm-memorycode exp3-slm exp4-slm exp5-slm exp5-slm-transfer exp6-slm exp7-notes exp7-slm exp8-slm; do
            [ -z "$(docker ps -q -f "name=^$PREFIX$n\$")" ] || docker stop "$PREFIX$n"
        done
    else docker stop "$PREFIX$2"; fi ;;
*) usage ;;
esac
