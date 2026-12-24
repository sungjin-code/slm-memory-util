#!/bin/sh
# entrypoint.sh <name> <command...>: logs to results/<RUN_NAME>/logs/<name>.log and restarts after a crash.
name=$1; shift
mkdir -p "$RESULT_DIR/$RUN_NAME/logs" || exit 78
exec >>"$RESULT_DIR/$RUN_NAME/logs/$name.log" 2>&1
trap 'echo "== stopped by docker"; kill -TERM "$pid" 2>/dev/null; exit 143' TERM INT

n=0
while :; do
    echo "== $(date -u +%FT%TZ) start: $* (restart $n, commit $GIT_COMMIT)"
    began=$(date +%s)
    "$@" & pid=$!
    wait "$pid"; code=$?
    # If only the parent was killed, its GPU workers are still alive. Kill everything but this shell and init.
    kill -9 -1 2>/dev/null
    [ "$code" -eq 0 ] && { echo "== finished"; exit 0; }
    [ "$code" -eq 78 ] && { echo "== fatal error, not restarting (see above)"; exit 78; }
    # MAX_RESTARTS limits crashes in a row: a session longer than WORKER_STALL_SEC allows for starts the count again.
    [ $(($(date +%s) - began)) -ge "${RESTART_RESET_SEC:-7200}" ] && n=0
    n=$((n + 1))
    [ "$n" -gt "${MAX_RESTARTS:-10}" ] && { echo "== giving up after $((n - 1)) restarts"; exit "$code"; }
    delay=$((n * ${RESTART_WAIT:-30})); [ "$delay" -gt 300 ] && delay=300
    echo "== exit code $code, resuming in ${delay}s"
    sleep "$delay" & wait $!
done
