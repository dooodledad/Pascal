"""Regression #502: CLI scripts must exit silently on a closed stdout
pipe (``| head``) instead of printing a BrokenPipeError traceback."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import draft_rules, redeliver, report, review, simple_review
from scripts._cli import quiet_broken_pipe


def test_quiet_broken_pipe_returns_141(capsys):
    @quiet_broken_pipe
    def emit():
        print("x" * 10)
        raise BrokenPipeError

    assert emit() == 141


@pytest.mark.parametrize(
    "module", [draft_rules, redeliver, report, review, simple_review]
)
def test_every_cli_main_handles_broken_pipe(module):
    assert getattr(module.main, "__wrapped__", None) is not None


def test_report_cli_exits_141_on_closed_stdout_pipe(tmp_path):
    from delivery.store import DeliveryStore

    db = tmp_path / "delivery.sqlite3"
    DeliveryStore(db)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.report",
                "--db",
                str(db),
            ],
            stdout=write_fd,
            stderr=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parent.parent,
            timeout=60,
        )
    finally:
        try:
            os.close(write_fd)
        except OSError:
            pass
    assert proc.returncode == 141, proc.stderr
    assert "BrokenPipeError" not in proc.stderr
    assert "Traceback" not in proc.stderr
