"""GitHub App delivery path for Pascal."""

import signal
import threading


def restore_child_signal_dispositions() -> None:
    """Re-enable SIGINT/SIGQUIT handling in a background child (#1504).

    POSIX async commands in a non-job-control shell inherit SIGINT and
    SIGQUIT as SIG_IGN, and CPython preserves that ignore on startup.
    The entrypoint spawns server/worker as async children, so without
    this reset their ``except KeyboardInterrupt`` cleanup is dead code
    and a direct SIGINT/SIGQUIT is silently ignored. Restore Python's
    default SIGINT handler and SIG_DFL for SIGQUIT (the normal values
    for a foreground process).
    """
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGQUIT, signal.SIG_DFL)
    except (
        ValueError,
        OSError,
        AttributeError,
    ):  # pragma: no cover — non-POSIX/odd env
        pass
