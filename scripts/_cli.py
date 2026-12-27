"""CLI entry-point helpers shared by the scripts."""

from __future__ import annotations

import functools
import os
import sys


def _redirect_stdout_to_devnull() -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, 1)
        finally:
            os.close(devnull)
    except OSError:
        pass


def quiet_broken_pipe(fn):
    """Turn BrokenPipeError (downstream closed, e.g. ``| head``) into
    a silent exit 141 (#502).

    Python ignores SIGPIPE by default, so a print to a closed pipe
    raises BrokenPipeError and ends with a traceback and exit 1 — the
    opposite of the conventional Unix behavior. Redirect fd 1 to
    /dev/null before returning so the interpreter's final stdout flush
    cannot raise again and print an "Exception ignored" warning.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
            # A small payload can sit in stdout's buffer until interpreter
            # shutdown; flush here so a closed pipe surfaces inside this
            # handler instead of as an "Exception ignored" exit 120.
            try:
                sys.stdout.flush()
            except ValueError:
                pass
            return result
        except SystemExit:
            # argparse (--help, parser.error) exits via SystemExit, which
            # would otherwise skip the flush above and hit the same exit
            # 120 at interpreter shutdown (#3145).
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                _redirect_stdout_to_devnull()
                return 141
            except ValueError:
                pass
            raise
        except BrokenPipeError:
            _redirect_stdout_to_devnull()
            return 141

    return wrapper
