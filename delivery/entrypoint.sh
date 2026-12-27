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

# Run from the repository root derived from this script's own location
# (#319): `python -m delivery.*` and the default relative ledger path
# require the repo root, whatever cwd the caller/container `-w` chose.
_SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$_SCRIPT_DIR/.." || exit 1

# In the container the published port must reach the listener, so bind all
# interfaces by default; local direct runs keep the code's loopback default.
# Resolve the effective host through the same .env loader as the server
# (#526): an explicit GITHUB_WEBHOOK_HOST in .env (e.g. 127.0.0.1 behind a
# co-located proxy) must not be overridden by the container default — the
# loader's real-env precedence would otherwise pin 0.0.0.0 for the whole
# run. A helper failure keeps the container default so the published port
# still reaches the listener.
_EFFECTIVE_HOST="$(python3 -c 'from delivery.server import effective_webhook_host; print(effective_webhook_host("0.0.0.0"))' 2>/dev/null || true)"
case "$_EFFECTIVE_HOST" in
    ''|*[!A-Za-z0-9.:_%-]*) _EFFECTIVE_HOST="0.0.0.0" ;;
esac
GITHUB_WEBHOOK_HOST="$_EFFECTIVE_HOST"
export GITHUB_WEBHOOK_HOST
# Use the interpreter the image installs into (python on PATH), not a local
# .venv that is gitignored and absent from the image.
PYTHON="${PYTHON:-python}"

# Resolve the effective port through the same .env loader as the server
# (#415): a port set only in .env must be exported to the server child and
# used by the readiness probe. A helper failure leaves the environment
# untouched so the server itself reports the bad configuration.
# python3 (the image's python has the python3 alias) is used for this tiny
# stdlib query so a test/custom PYTHON shim is never invoked for it.
_EFFECTIVE_PORT="$(python3 -c 'from delivery.server import effective_webhook_port; print(effective_webhook_port())' 2>/dev/null || true)"
case "$_EFFECTIVE_PORT" in
    ''|*[!0-9]*) ;;
    *)
        GITHUB_WEBHOOK_PORT="$_EFFECTIVE_PORT"
        export GITHUB_WEBHOOK_PORT
        ;;
esac

SERVER_PID=""
WORKER_PID=""
# Set while a child is being spawned and its PID captured. A signal arriving
# in the window between `cmd &` (the fork) and `PID=$!` (the capture) would
# otherwise run _shutdown with the new PID still empty, exiting 0 and
# orphaning the just-forked child (#1613). While spawning, the trap records
# the request instead; the script honors it right after capturing the PID.
_SPAWNING=""
_SHUTDOWN_PENDING=""
# Set once a child death has committed the supervision branch to exiting
# with that child's code (#1505). A TERM/INT landing while _reap drains
# the sibling must defer to the in-progress teardown, not preempt it with
# a clean exit 0 that hides the failure and abandons KILL escalation.
_TEARING_DOWN=""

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

# TERM_GRACE_S (seconds) bounds the TERM->KILL escalation per child.
# Production default 10; env-overridable so the entrypoint test can
# shrink it instead of burning the real 10s in every CI run (#838).
# Anything that is not a non-negative integer falls back to 10 —
# an operator typo must never silently zero the grace (immediate
# SIGKILL of a mid-review worker) or hang teardown unboundedly.
# Parsed BEFORE any child spawns/the health loop so _shutdown and the
# health-timeout path get the same bounded grace+KILL escalation
# (#1000, #318).
case "${TERM_GRACE_S:-10}" in
    ''|*[!0-9]*) TERM_GRACE_S=10 ;;
    ?????*) TERM_GRACE_S=10 ;;
    *) TERM_GRACE_S="${TERM_GRACE_S:-10}" ;;
esac
# Magnitude bound (#851): all-digit values passed the case above at any
# size — moderate-huge made the grace loop effectively unbounded
# (teardown hang: the exact #588 harm); overflow-huge made test error
# rc=2, exiting the loop immediately and zeroing the grace. A grace
# over 3600s is never legitimate here, so clamp anything above it to
# the default rather than trusting the typo.
if [ "$TERM_GRACE_S" -gt 3600 ]; then
    TERM_GRACE_S=10
fi

# Send TERM to a child PID, ignoring an empty (not-yet-spawned) PID and a
# kill that races the child's own exit. _shutdown uses it for both children
# so the guarded TERM of each lives in one place (#3138 review).
_term() {
    [ -n "$1" ] || return 0
    kill "$1" 2>/dev/null || true
}

# Reap any spawned children and exit 0 on a shutdown signal. Guard every kill
# so an empty (not-yet-spawned) PID is harmless. After TERM, wait a bounded
# shared grace for children to exit (escalating to SIGKILL for survivors)
# before exit 0: as PID 1 the container namespace is torn down on exit, so
# exiting immediately SIGKILLed children mid-cleanup (#318).
_shutdown() {
    if [ -n "$_SPAWNING" ]; then
        _SHUTDOWN_PENDING=1
        return 0
    fi
    if [ -n "$_TEARING_DOWN" ]; then
        return 0
    fi
    if [ -n "$_SHUTTING_DOWN" ]; then
        return 0
    fi
    _SHUTTING_DOWN=1
    # TERM both children BEFORE waiting (#3138 review): a per-child _reap
    # here would serialize the grace — the server's _reap could burn the
    # whole TERM_GRACE_S before the worker was even signalled, doubling
    # the worst-case stop time and delaying the worker's graceful drain
    # past the orchestrator's stop grace. TERM both, then share one grace
    # and KILL survivors below. `|| true`: a failing _term must never
    # abort _shutdown under errexit (the trap can fire while `set -e` is
    # still active in the startup window).
    _term "$SERVER_PID" || true
    _term "$WORKER_PID" || true
    _i=0
    while [ "$_i" -lt "$TERM_GRACE_S" ]; do
        _alive=""
        if [ -n "$SERVER_PID" ] && ! _pid_exited "$SERVER_PID"; then
            _alive=1
        fi
        if [ -n "$WORKER_PID" ] && ! _pid_exited "$WORKER_PID"; then
            _alive=1
        fi
        [ -z "$_alive" ] && break
        sleep 1
        _i=$((_i + 1))
    done
    if [ -n "$SERVER_PID" ]; then
        _pid_exited "$SERVER_PID" || kill -9 "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [ -n "$WORKER_PID" ]; then
        _pid_exited "$WORKER_PID" || kill -9 "$WORKER_PID" 2>/dev/null || true
        wait "$WORKER_PID" 2>/dev/null || true
    fi
    exit 0
}
trap '_shutdown' TERM INT

_spawn_server() {
    _SPAWNING=1
    "$PYTHON" -m delivery.server &
    SERVER_PID=$!
    _SPAWNING=""
    if [ -n "$_SHUTDOWN_PENDING" ]; then _shutdown; fi
}
_spawn_server

# Wait for the server to be ready before starting the worker.
# (--noproxy: curl honours http_proxy; in proxied environments the
# loopback probe would otherwise be routed to the proxy and fail
# against a healthy server — #701, same flaw class as #531.)
# A server that died at startup can never answer /healthz: stop waiting
# immediately and surface its exit code instead of spinning 30s (#94).
_server_exited() {
    _pid_exited "$SERVER_PID"
}

# Teardown helper (#588 review): TERM the sibling, give it a bounded
# grace to exit, then SIGKILL — a worker mid-review can defer TERM for
# minutes (#561), and an unbounded wait would hang container exit with
# /healthz down and the restart policy never firing.
# HEALTH_WAIT_TRIES bounds startup health polling (one probe per second).
# Production default 30; env-overridable so the entrypoint tests can
# shrink it instead of burning the real 30s in every CI run (#1563).
# Anything that is not a positive integer, or is absurdly large, falls
# back to 30 — a typo must neither fail startup instantly (0) nor hang
# it unboundedly.
case "${HEALTH_WAIT_TRIES:-30}" in
    ''|*[!0-9]*|?????*) HEALTH_WAIT_TRIES=30 ;;
    *) HEALTH_WAIT_TRIES="${HEALTH_WAIT_TRIES:-30}" ;;
esac
if [ "$HEALTH_WAIT_TRIES" -lt 1 ] || [ "$HEALTH_WAIT_TRIES" -gt 3600 ]; then
    HEALTH_WAIT_TRIES=30
fi
# POLL_S is the supervision/health/reap poll granularity in seconds.
# Production default 1; env-overridable (0.01-0.99) so the entrypoint
# tests do not burn whole seconds per poll (#1648). Anything else —
# typos, zero, multi-digit junk — falls back to 1: a bad value must
# never zero the sleep (busy-spin) or stretch the poll interval.
case "${POLL_S:-1}" in
    1) POLL_S=1 ;;
    0.[1-9]|0.[1-9][0-9]|0.0[1-9]) POLL_S="${POLL_S}" ;;
    *) POLL_S=1 ;;
esac
_reap() {
    # _reap PID — TERM, bounded grace (zombie counts as exited), KILL, reap.
    kill "$1" 2>/dev/null || true
    _i=0
    while [ "$_i" -lt "$TERM_GRACE_S" ]; do
        _pid_exited "$1" && break
        sleep "$POLL_S"
        _i=$((_i + 1))
    done
    kill -9 "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
}

# Probe the address the server actually binds (#2187): a configured bind
# host other than the IPv4 loopback (::1, a specific interface IP) refuses
# 127.0.0.1, so a hardcoded loopback probe fails a healthy server and the
# reaper kills it. --noproxy "*" bypasses any http_proxy for this one
# local probe (#701/#531), whatever the derived host.
case "${GITHUB_WEBHOOK_HOST:-0.0.0.0}" in
    ''|0.0.0.0|127.0.0.1|localhost) _PROBE_HOST="127.0.0.1" ;;
    ::1) _PROBE_HOST="[::1]" ;;
    ::) _PROBE_HOST="[::1]" ;;
    *:*) _PROBE_HOST="[${GITHUB_WEBHOOK_HOST}]" ;;
    *) _PROBE_HOST="${GITHUB_WEBHOOK_HOST}" ;;
esac

i=0
# --connect-timeout/--max-time (#201): a server that accepts the
# connection but never answers must not block curl past the
# HEALTH_WAIT_TRIES cap (the counter only advances after curl returns).
while ! curl -fsS --noproxy "*" --connect-timeout 2 --max-time 3 "http://${_PROBE_HOST}:${GITHUB_WEBHOOK_PORT:-8765}/healthz" >/dev/null 2>&1; do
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
    if [ "$i" -ge "$HEALTH_WAIT_TRIES" ]; then
        echo "webhook server did not become healthy; exiting" >&2
        _reap "$SERVER_PID"
        exit 1
    fi
    sleep "$POLL_S"
done

_SPAWNING=1
"$PYTHON" -m delivery.worker &
WORKER_PID=$!
_SPAWNING=""
if [ -n "$_SHUTDOWN_PENDING" ]; then _shutdown; fi

# Hold foreground; supervise BOTH children (#568/#200). The old script
# waited only on the worker, so a server death after startup left the
# container foreground-healthy with /healthz down and nothing to
# restart from. Now whichever child exits first tears the container
# down with that child's code, after reaping the sibling.
set +e
# Portable supervision: poll both children (no `wait -n` — not POSIX
# and absent in some sh builds) and reap whichever exits first.
CHILD_RC=0
DEAD=""
while [ -z "$DEAD" ]; do
    if _pid_exited "$SERVER_PID"; then
        DEAD=server
        _TEARING_DOWN=1
    elif _pid_exited "$WORKER_PID"; then
        DEAD=worker
        _TEARING_DOWN=1
    else
        sleep "$POLL_S"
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
# No 143/130->0 mapping here (#999): genuine entrypoint shutdowns
# never reach this branch (the _shutdown trap exits 0 directly), so a
# 143/130 here can only be a signal delivered to the child alone —
# the same event the pre-health branch calls a failure. Masking it
# as a graceful exit 0 would stop restart=on-failure supervisors.
# A TERM/INT landing during the _reap window defers here (#1505), so
# this exit code and its diagnostic are still the ones observed.
exit "$CHILD_RC"