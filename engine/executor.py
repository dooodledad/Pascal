"""Bounded out-of-process check execution for the verify pass (#25).

Trust boundary: this module NEVER runs code in the worker process.
An operator-configured check command (env only — never repo config,
which a PR author controls) runs as a separate subprocess inside an
ephemeral workspace populated with fetched head-SHA file contents,
under a hard timeout, with a scrubbed environment (no secrets from
the worker's env leak in) and capped output. Its result is evidence
for the verify prompt only; it cannot approve, post, or otherwise
act by itself.

The workspace is partial by design (only files whose full head
content was fetched, e.g. repo-context files): commands needing a
complete checkout will fail honestly in their output rather than
being run against anything outside the workspace.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_S = 120.0
MAX_OUTPUT_CHARS = 4000


@dataclass(frozen=True)
class ExecutionResult:
    argv: tuple[str, ...]
    returncode: int | None
    stdout_tail: str
    stderr_tail: str
    timed_out: bool
    error: str | None = None

    def evidence_text(self) -> str:
        if self.error:
            return f"check command could not run: {self.error}"
        if self.timed_out:
            return f"check command timed out (argv={list(self.argv)!r})"
        parts = [f"check command exit {self.returncode} (argv={list(self.argv)!r})"]
        if self.stdout_tail:
            parts.append(f"stdout (tail):\n{self.stdout_tail}")
        if self.stderr_tail:
            parts.append(f"stderr (tail):\n{self.stderr_tail}")
        return "\n".join(parts)


def _scrubbed_env(workspace: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(workspace),
        "LANG": "C.UTF-8",
    }


def _drain_stream(stream, sink: dict, key: str) -> None:
    """Stream a pipe into sink[key], keeping only the bounded tail.

    Capture is incremental (never buffers the child's whole output),
    so a chatty command cannot OOM the worker before the timeout.
    """
    chunks: list[str] = []
    total = 0
    try:
        for chunk in iter(lambda: stream.read(4096), ""):
            chunks.append(chunk)
            total += len(chunk)
            while total > MAX_OUTPUT_CHARS * 2 and len(chunks) > 1:
                total -= len(chunks.pop(0))
    except (OSError, ValueError):
        pass
    sink[key] = "".join(chunks)[-MAX_OUTPUT_CHARS:]


def run_check(argv: list[str], *, workspace: Path,
              timeout_s: float = DEFAULT_TIMEOUT_S) -> ExecutionResult:
    """Run `argv` (no shell) in `workspace` with a scrubbed env.

    Never raises for ordinary failures: spawn errors, timeouts, and
    non-zero exits all come back as an ExecutionResult. Output is
    streamed with a bounded tail (memory stays capped), and a
    timeout kills the child's whole process group so spawned
    grandchildren cannot outlive the check.
    """
    if not argv or not all(isinstance(a, str) and a for a in argv):
        return ExecutionResult(tuple(argv or ()), None, "", "", False,
                               "empty or invalid argv")
    try:
        proc = subprocess.Popen(
            argv,
            cwd=workspace,
            env=_scrubbed_env(workspace),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return ExecutionResult(tuple(argv), None, "", "", False, str(exc))
    assert proc.stdout is not None and proc.stderr is not None
    sink: dict[str, str] = {}
    readers = [
        threading.Thread(target=_drain_stream, args=(proc.stdout, sink, "out"), daemon=True),
        threading.Thread(target=_drain_stream, args=(proc.stderr, sink, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        returncode = proc.wait()
    # Kill the group on BOTH paths: a child that exits while leaving a
    # background descendant holding the pipes would otherwise block the
    # readers forever and leak the descendant past the check.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    for reader in readers:
        reader.join(timeout=5)
    if timed_out:
        return ExecutionResult(tuple(argv), None, "", "", True)
    return ExecutionResult(
        tuple(argv),
        returncode,
        sink.get("out", ""),
        sink.get("err", ""),
        False,
    )


def parse_check_command(command: str) -> list[str]:
    return shlex.split(command)


def ephemeral_workspace(files: dict[str, str]):
    """Context manager: temp dir populated with {repo_path: content}.

    Paths are validated repo-relative and confined to the workspace;
    escaping paths raise ValueError before anything is written.
    The directory is deleted on exit.
    """
    import contextlib

    @contextlib.contextmanager
    def _workspace():
        with tempfile.TemporaryDirectory(prefix="pascal-exec-") as tmp:
            root = Path(tmp).resolve()
            for relative, content in files.items():
                if (
                    not isinstance(relative, str) or not relative
                    or relative.startswith("/")
                    or any(part in ("", ".", "..") for part in relative.split("/"))
                ):
                    raise ValueError(f"unsafe workspace path {relative!r}")
                target = (root / relative).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"workspace path escapes root: {relative!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            yield root

    return _workspace()
