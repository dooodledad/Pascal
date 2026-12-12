#!/bin/sh
# Entrypoint: run the webhook server and the delivery worker in one container.
# Both run as background children so this shell stays PID 1 and forwards
# SIGTERM/SIGINT to each on shutdown. (An `exec` of the worker would reset the
# trap on exec and orphan the server child.) Both share REVIEW_DELIVERY_DB.
#
# The trap is installed BEFORE any child spawns, so a shutdown signal at any
# point — including during startup — reaps whichever children exist and exits
# 0 (graceful). Without this, a signal in the startup window kills the shell
# with -15 and orphans the server child.
set -e

# In the container the published port must reach the listener, so bind all
# interfaces by default; local direct runs keep the code's loopback default.
export GITHUB_WEBHOOK_HOST="${GITHUB_WEBHOOK_HOST:-0.0.0.0}"
# Use the interpreter the image installs into (python on PATH), not a local
# .venv that is gitignored and absent from the image.
PYTHON="${PYTHON:-python}"

SERVER_PID=""
WORKER_PID=""

# Reap any spawned children and exit 0 on a shutdown signal. Guard every kill
# so an empty (not-yet-spawned) PID is harmless; `exit 0` after the kill gives
# orchestrators a clean stop even if the signal lands mid-startup.
_shutdown() {
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
    [ -n "$WORKER_PID" ] && kill "$WORKER_PID" 2>/dev/null || true
    exit 0
}
trap '_shutdown' TERM INT

"$PYTHON" -m delivery.server &
SERVER_PID=$!

# Wait for the server to be ready before starting the worker.
# (--noproxy: curl honours http_proxy; in proxied environments the
# loopback probe would otherwise be routed to the proxy and fail
# against a healthy server — #701, same flaw class as #531.)
# A server that died at startup can never answer /healthz: stop waiting
# immediately and surface its exit code instead of spinning 30s (#94).
# True if PID $1 is gone or a zombie. A zombie still answers kill -0,
# and shells differ in how promptly they reap background children
# (dash reaps opportunistically; bash waits for `wait`), so check the
# process state too: procfs on Linux, ps elsewhere.
_pid_exited() {
    kill -0 "$1" 2>/dev/null || return 0
    if [ -r "/proc/$1/stat" ]; then
        read -r _stat_line < "/proc/$1/stat" || return 1
        _after_comm=${_stat_line##*) }
        [ "${_after_comm%% *}" = "Z" ] && return 0
    else
        _state=$(ps -o state= -p "$1" 2>/dev/null | tr -d '[:space:]')
        [ "$_state" = "Z" ] && return 0
    fi
    return 1
}

_server_exited() {
    _pid_exited "$SERVER_PID"
}

i=0
while ! curl -fsS --noproxy "127.0.0.1" http://127.0.0.1:${GITHUB_WEBHOOK_PORT:-8765}/healthz >/dev/null 2>&1; do
    if _server_exited; then
        SERVER_RC=0
        wait "$SERVER_PID" || SERVER_RC=$?
        echo "webhook server exited during startup (exit $SERVER_RC); exiting" >&2
        # Never became healthy => failure, whatever the death: graceful
        # SIGINT/SIGTERM shutdown of the ENTRYPOINT goes through the trap
        # (_shutdown, exit 0) and never reaches this branch; a signal to
        # the server child alone, a crash, or a clean exit 0 pre-health
        # are all startup failures and must exit nonzero.
        if [ "$SERVER_RC" -eq 0 ]; then
            exit 1
        fi
        exit "$SERVER_RC"
    fi
    i=$((i + 1))
    if [ "$i" -ge 30 ]; then
        echo "webhook server did not become healthy; exiting" >&2
        kill "$SERVER_PID" 2>/dev/null || true
        exit 1
    fi
    sleep 1
done

"$PYTHON" -m delivery.worker &
WORKER_PID=$!

# Hold foreground; supervise BOTH children (#568/#200). The old script
# waited only on the worker, so a server death after startup left the
# container foreground-healthy with /healthz down and nothing to
# restart from. Now whichever child exits first tears the container
# down with that child's code, after reaping the sibling.
set +e
# Teardown helper (#588 review): TERM the sibling, give it a bounded
# grace to exit, then SIGKILL — a worker mid-review can defer TERM for
# minutes (#561), and an unbounded wait would hang container exit with
# /healthz down and the restart policy never firing.
TERM_GRACE_S=10
_reap() {
    # _reap PID — TERM, bounded grace (zombie counts as exited), KILL, reap.
    kill "$1" 2>/dev/null || true
    _i=0
    while [ "$_i" -lt "$TERM_GRACE_S" ]; do
        _pid_exited "$1" && break
        sleep 1
        _i=$((_i + 1))
    done
    kill -9 "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
}
# Portable supervision: poll both children (no `wait -n` — not POSIX
# and absent in some sh builds) and reap whichever exits first.
CHILD_RC=0
DEAD=""
while [ -z "$DEAD" ]; do
    if _pid_exited "$SERVER_PID"; then
        DEAD=server
    elif _pid_exited "$WORKER_PID"; then
        DEAD=worker
    else
        sleep 1
        continue
    fi
done
if [ "$DEAD" = "server" ]; then
    wait "$SERVER_PID" 2>/dev/null
    CHILD_RC=$?
    _reap "$WORKER_PID"
    echo "webhook server exited mid-run (exit $CHILD_RC); exiting" >&2
else
    wait "$WORKER_PID" 2>/dev/null
    CHILD_RC=$?
    _reap "$SERVER_PID"
    echo "delivery worker exited mid-run (exit $CHILD_RC); exiting" >&2
fi
# A SIGTERM/SIGINT shutdown (our trap) is a clean stop; map only those
# signal exits (143/130) back to 0 so orchestrators see a graceful
# container exit — crash signals keep their code.
if [ "$CHILD_RC" -eq 130 ] || [ "$CHILD_RC" -eq 143 ]; then
    exit 0
fi
exit "$CHILD_RC"