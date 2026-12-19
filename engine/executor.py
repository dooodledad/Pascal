"""Bounded out-of-process check execution for the verify pass (#25).

WARNING — this is NOT a security sandbox. The check command runs as a
separate subprocess, but with the worker's own UID and unrestricted
network egress: workspace files are PR-controlled, so a typical check
command (make/pytest/npm over repo files) executes attacker-influenced
code that can read anything the worker user can read (on-disk config,
`/proc/<pid>/environ` where permitted) and exfiltrate it. The scrubbed
environment only prevents *passive* inheritance of the worker's env
secrets; it is not exfiltration protection. Only enable
`REVIEW_VERIFY_EXEC_CMD` for repositories whose code you trust the
operator-configured command to execute — that opt-in is the trust
decision, and a container/netns jail remains the follow-on for
untrusted code.

What is enforced: out-of-process execution (never in the worker),
ephemeral workspace populated only with fetched head-SHA contents,
hard timeout with whole-process-group kill, stdin=/dev/null, and
streamed capped output. The result is evidence for the verify prompt
only; it cannot approve, post, or otherwise act by itself.

The workspace is partial by design (only files whose full head
content was fetched, e.g. repo-context files): commands needing a
complete checkout will fail honestly in their output rather than
being run against anything outside the workspace.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import select
import shlex
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from engine.safe_repr import bounded_repr
from engine.schema import is_finite_number

DEFAULT_TIMEOUT_S = 120.0
MAX_OUTPUT_CHARS = 4000


@dataclass(frozen=True)
class ExecutionResult:
    returncode: int | None
    stdout_tail: str
    stderr_tail: str
    timed_out: bool
    error: str | None = None
    capture_incomplete: bool = False

    def evidence_text(self) -> str:
        if self.error:
            return f"check command could not run: {self.error}"
        if self.timed_out:
            parts = ["check command timed out"]
            if self.capture_incomplete:
                parts.append(
                    "capture incomplete: readers had to be forced off "
                    "pipes still held by a descendant"
                )
            if self.stdout_tail:
                parts.append(f"stdout (tail before timeout):\n{self.stdout_tail}")
            if self.stderr_tail:
                parts.append(f"stderr (tail before timeout):\n{self.stderr_tail}")
            return "\n".join(parts)
        parts = [f"check command exit {self.returncode}"]
        if self.capture_incomplete:
            parts.append(
                "capture incomplete: a descendant held the output "
                "pipes after the check exited; tails may omit its output"
            )
        if self.stdout_tail:
            parts.append(f"stdout (tail):\n{self.stdout_tail}")
        if self.stderr_tail:
            parts.append(f"stderr (tail):\n{self.stderr_tail}")
        return "\n".join(parts)


_DEFAULT_PATH = "/usr/bin:/bin"


def _safe_path(raw: str | None) -> str:
    """PATH for the check child: absolute segments only (#879).

    A verbatim worker PATH with an empty or `.`/relative segment
    makes execvp search the ephemeral workspace — populated with
    PR-fetched files — so a bare-name check command (`make`,
    `pytest`) can be shadowed by a PR-planted executable of the
    same name in the workspace root, fabricating verification
    evidence. Drop empty/relative segments; when nothing survives
    (or PATH is unset), pin the sane absolute default."""
    segments = [seg for seg in (raw or "").split(os.pathsep) if seg.startswith("/")]
    return os.pathsep.join(segments) if segments else _DEFAULT_PATH


def _scrubbed_env(workspace: Path) -> dict[str, str]:
    return {
        "PATH": _safe_path(os.environ.get("PATH")),
        "HOME": str(workspace),
        "LANG": "C.UTF-8",
    }


def _drain_stream(
    stream, sink: dict, key: str, stop: threading.Event | None = None
) -> None:
    """Stream a pipe into sink[key], keeping only the bounded tail.

    Capture is incremental (never buffers the child's whole output),
    so a chatty command cannot OOM the worker before the timeout.

    Reads go through ``select`` on the raw fd with a short timeout and a
    stop event (#1469): a buffered ``stream.close()`` from another thread
    blocks on the buffer lock held by a reader stuck in ``read()`` when
    an escaped descendant silently holds the pipe, making ``run_check``
    unbounded. Polling lets the stop event end the reader promptly
    instead, so the parent can close its ends without blocking.
    """
    chunks: list[str] = []
    total = 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        fd = stream.fileno()
    except (OSError, ValueError):
        sink[key] = ""
        return
    try:
        while stop is None or not stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
            except (OSError, ValueError):
                break
            if not ready:
                continue
            try:
                raw = os.read(fd, 4096)
            except (OSError, ValueError):
                break
            if not raw:
                break
            chunk = decoder.decode(raw)
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            while total > MAX_OUTPUT_CHARS * 2 and len(chunks) > 1:
                total -= len(chunks.pop(0))
        tail = decoder.decode(b"", final=True)
        if tail:
            chunks.append(tail)
    except (OSError, ValueError):
        pass
    sink[key] = "".join(chunks)[-MAX_OUTPUT_CHARS:]


def _usable_timeout(value: object) -> bool:
    """True for a timeout that bounds the wait: a finite number above zero.

    `NaN` and `inf` reach `proc.wait` and never fire; a string raises `TypeError`
    from the deadline arithmetic and escapes the never-raises contract (#1284).
    An int too large for a float (`10**400`) is refused by the same guard the
    schema uses, because `math.isfinite` raises `OverflowError` on it.
    """
    return is_finite_number(value) and value > 0


def _describe(value: object) -> str:
    """A short repr, so a huge int does not put 400 digits in the message."""
    return bounded_repr(value, limit=40, fallback="<unrepresentable value>")


def run_check(
    argv: list[str], *, workspace: Path, timeout_s: float = DEFAULT_TIMEOUT_S
) -> ExecutionResult:
    """Run `argv` (no shell) in `workspace` with a scrubbed env.

    Never raises for ordinary failures: spawn errors, timeouts, and
    non-zero exits all come back as an ExecutionResult. Output is
    streamed with a bounded tail (memory stays capped), and a
    timeout kills the child's whole process group so spawned
    grandchildren cannot outlive the check.
    """
    if isinstance(argv, (str, bytes)):
        return ExecutionResult(
            None,
            "",
            "",
            False,
            "argv must be a list of strings, not one bare string",
        )
    try:
        argv = tuple(argv)
    except TypeError:
        return ExecutionResult(
            None, "", "", False, "argv must be an iterable of strings"
        )
    if not argv or not all(isinstance(a, str) and a for a in argv):
        return ExecutionResult(None, "", "", False, "empty or invalid argv")
    if not _usable_timeout(timeout_s):
        return ExecutionResult(
            None,
            "",
            "",
            False,
            f"timeout_s must be a finite number above zero, got {_describe(timeout_s)}",
        )
    try:
        proc = subprocess.Popen(
            argv,
            cwd=workspace,
            env=_scrubbed_env(workspace),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return ExecutionResult(None, "", "", False, str(exc))
    assert proc.stdout is not None and proc.stderr is not None
    sink: dict[str, str] = {}
    stop_readers = threading.Event()
    readers = [
        threading.Thread(
            target=_drain_stream,
            args=(proc.stdout, sink, "out", stop_readers),
            daemon=True,
        ),
        threading.Thread(
            target=_drain_stream,
            args=(proc.stderr, sink, "err", stop_readers),
            daemon=True,
        ),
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
    # A setsid descendant that escaped the kill can keep the pipes
    # open after the group is dead, leaving the readers blocked in
    # read() past this return (#1329). Close the parent-side ends
    # (safe now: the group is dead, and the only remaining writers
    # are escapees we cannot kill anyway) so the readers unblock
    # with ValueError — already swallowed in _drain_stream — then
    # re-join briefly and flag the capture as incomplete instead of
    # silently dropping the escapee's output.
    capture_incomplete = any(reader.is_alive() for reader in readers)
    if capture_incomplete:
        # #1469: stop the poll-based readers first (bounded by the 0.1s
        # select timeout), then closing the parent ends cannot block on
        # a reader stuck in read() behind the buffer lock.
        stop_readers.set()
        for reader in readers:
            reader.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    else:
        # #1492: readers reached EOF; close the parent-side pipes so the
        # ordinary path does not leave two file objects for GC.
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    if timed_out:
        return ExecutionResult(
            None,
            sink.get("out", ""),
            sink.get("err", ""),
            True,
            capture_incomplete=capture_incomplete,
        )
    return ExecutionResult(
        returncode,
        sink.get("out", ""),
        sink.get("err", ""),
        False,
        capture_incomplete=capture_incomplete,
    )


def parse_check_command(command: str) -> list[str]:
    return shlex.split(command)


@contextlib.contextmanager
def ephemeral_workspace(files: dict[str, str]):
    """Context manager: temp dir populated with {repo_path: content}.

    Paths are validated repo-relative and confined to the workspace;
    escaping paths raise ValueError before anything is written.
    The directory is deleted on exit.
    """
    # Validate every path and detect file/dir prefix collisions up
    # front (#1250): {"a": ..., "a/b": ...} used to die mid-write with
    # a raw FileExistsError after some files had landed, silently
    # disabling verify-exec for the whole review. The documented
    # contract is ValueError before anything is written.
    validated: list[tuple[str, str]] = []
    seen_targets: set[str] = set()
    # Directory prefixes of already-validated files, keyed to the file
    # that first claimed each prefix (#2257). This replaces the old
    # O(N^2) scan over every prior path: a new file only checks its own
    # prefixes against seen_targets (a file used as its directory) and
    # itself against seen_dirs (it is a directory of an existing file).
    seen_dirs: dict[str, str] = {}
    for relative, content in files.items():
        if (
            not isinstance(relative, str)
            or not relative
            or relative.startswith("/")
            or any(part in ("", ".", "..") for part in relative.split("/"))
        ):
            raise ValueError(f"unsafe workspace path {_describe(relative)}")
        if relative in seen_dirs:
            raise ValueError(
                f"workspace path {_describe(relative)} collides with file {_describe(seen_dirs[relative])}"
            )
        parts = relative.split("/")
        for i in range(1, len(parts)):
            prefix = "/".join(parts[:i])
            if prefix in seen_targets:
                raise ValueError(
                    f"workspace path {_describe(relative)} collides with file {_describe(prefix)}"
                )
            seen_dirs.setdefault(prefix, relative)
        seen_targets.add(relative)
        validated.append((relative, content))
    with tempfile.TemporaryDirectory(prefix="pascal-exec-") as tmp:
        root = Path(tmp).resolve()
        for relative, content in validated:
            # Validation rejects POSIX-style absolute paths only; keep
            # the resolved-root confinement for Windows drive/UNC keys.
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"workspace path escapes root: {_describe(relative)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        yield root
