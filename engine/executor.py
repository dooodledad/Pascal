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
import math
import numbers
import os
import secrets
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from engine.safe_repr import bounded_repr
from engine.schema import is_finite_number

DEFAULT_TIMEOUT_S = 120.0
MAX_OUTPUT_CHARS = 4000
# Bound on the post-kill wait (#566): the SIGKILL above can be refused
# (PermissionError against a uid-dropping check) or not take effect at
# once (a child in uninterruptible sleep), and an unbounded `wait()`
# then wedges the worker forever. Mirrors scripts/review.py's 30s cap.
KILL_WAIT_TIMEOUT_S = 30.0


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
    eof = False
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
                eof = True
                break
            chunk = decoder.decode(raw)
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            while total > MAX_OUTPUT_CHARS * 2 and len(chunks) > 1:
                total -= len(chunks.pop(0))
        # Only a real EOF makes a split character invalid. When the readers
        # are stopped early, drop the partial bytes instead of reporting a
        # replacement character the child never wrote.
        if eof:
            chunks.append(decoder.decode(b"", final=True))
    except (OSError, ValueError):
        pass
    sink[key] = "".join(chunks)[-MAX_OUTPUT_CHARS:]


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill the child's process group, never raising (#726).

    ``os.killpg`` and ``SIGKILL`` are POSIX-only: on Windows (or any
    build lacking ``killpg``) ``start_new_session`` is a no-op and the
    group kill does not exist, so fall back to killing just the child
    rather than escaping ``run_check``'s never-raises contract with an
    AttributeError on every invocation. The scripts/review.py twin already
    carries this guard.
    """
    if os.name == "nt" or not hasattr(os, "killpg"):
        try:
            proc.kill()
        except (OSError, ValueError):
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        pass


def _usable_timeout(value: object) -> bool:
    """True for a timeout that bounds the wait: a finite number above zero.

    `NaN` and `inf` reach `proc.wait` and never fire; a string raises `TypeError`
    from the deadline arithmetic and escapes the never-raises contract (#1284).
    An int too large for a float (`10**400`) is refused by the same guard the
    schema uses, because `math.isfinite` raises `OverflowError` on it.
    `numbers.Rational` values such as `Fraction` were accepted before the
    whitelist fix (#1481): convert via float() under the same guards so
    `proc.wait` gets a numeric bound and absurd magnitudes stay refused.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, numbers.Rational):
        try:
            numeric = float(value)
        except (TypeError, OverflowError, ValueError):
            return False
        return math.isfinite(numeric) and value > 0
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
    except Exception:  # noqa: BLE001 — iterator may raise anything mid-iteration
        # #1480: run_check never raises for ordinary failures; an iterator
        # raising mid-materialization is refused like a non-iterable.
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
    # #1437: validate the workspace shape before spawn. None silently
    # ran the check in the worker's cwd; int escaped the never-raises
    # contract as TypeError; bytes was stringified with a literal "b'"
    # into HOME/cwd. Require str/PathLike and absolutise so HOME resolves
    # to the workspace itself, not <cwd>/<relative> inside the child.
    if isinstance(workspace, (bytes, bytearray)) or not isinstance(
        workspace, (str, os.PathLike)
    ):
        return ExecutionResult(
            returncode=None,
            stdout_tail="",
            stderr_tail="",
            timed_out=False,
            error=f"workspace must be a path, got {_describe(workspace)}",
        )
    try:
        if isinstance(workspace, str) and not workspace:
            raise ValueError("empty workspace path")
        workspace = Path(workspace).resolve()
    except (TypeError, ValueError, OSError) as exc:
        return ExecutionResult(
            returncode=None,
            stdout_tail="",
            stderr_tail="",
            timed_out=False,
            error=f"invalid workspace: {exc}",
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
    timed_out = False
    # #786: a second reader.start() failure, KeyboardInterrupt during wait()
    # or any other non-timeout error used to skip the kill entirely and
    # orphan the child in its own session with no timeout left to bound it.
    try:
        for reader in readers:
            reader.start()
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            # #566: never wait unbounded here. A refused or ineffective
            # SIGKILL leaves a live child, and a bare wait() would block
            # this worker thread forever (the scripts/review.py twin
            # already bounds the same wait). On expiry the check is still
            # reported as timed out — the reader joins below stop waiting
            # shortly after on their own bounds.
            try:
                returncode = proc.wait(timeout=KILL_WAIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                returncode = None
    except BaseException:
        _kill_group(proc)
        # A second Ctrl-C while reaping must not skip the cleanup below. The
        # first exception is raised again after it, so the caller still stops.
        with contextlib.suppress(subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
            proc.wait(timeout=KILL_WAIT_TIMEOUT_S)
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
        raise
    # Kill the group on BOTH paths: a child that exits while leaving a
    # background descendant holding the pipes would otherwise block the
    # readers forever and leak the descendant past the check.
    _kill_group(proc)
    # #1647: one shared 5s deadline for both readers. Sequential 5s
    # joins would let a single escapee hold the return for 10s; the
    # readers drain in parallel, so both get the same budget.
    join_deadline = time.monotonic() + 5.0
    for reader in readers:
        reader.join(timeout=max(0.0, join_deadline - time.monotonic()))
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
        rejoin_deadline = time.monotonic() + 2.0
        for reader in readers:
            reader.join(timeout=max(0.0, rejoin_deadline - time.monotonic()))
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


def _remove_tree_iterative(root: Path) -> None:
    """Best-effort rmtree for trees of any depth (#1435).

    shutil.rmtree cannot clean a tree a check command builds from 1200+
    nested mkdir/chdir steps: it either recurses or holds a descriptor per
    level, or joins absolute paths past PATH_MAX. Instead, move every nested
    directory up to the root and remove it there. That needs no recursion,
    no long paths, and only a few open descriptors at any depth. Cleanup
    errors never escape the context manager.
    """
    if (
        not {os.open, os.rename, os.unlink, os.rmdir, os.chmod} <= os.supports_dir_fd
        or os.scandir not in os.supports_fd
    ):
        shutil.rmtree(root, ignore_errors=True)  # Windows: no dir_fd support
        return
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def _entries(fd: int) -> list[tuple[str, bool]]:
        with os.scandir(fd) as it:
            return [(e.name, e.is_dir(follow_symlinks=False)) for e in it]

    try:
        root_fd = os.open(root, dir_flags)
    except OSError:
        return
    try:
        moved = 0
        # Unguessable, so a check cannot have taken the name already.
        prefix = f".pascal-cleanup-{secrets.token_hex(8)}"
        pending = []
        for name, is_dir in _entries(root_fd):
            if is_dir:
                pending.append(name)
            else:
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=root_fd)
        while pending:
            name = pending.pop()
            with contextlib.suppress(OSError):
                # A check may have dropped its own permissions; moving or
                # emptying a directory needs them back.
                os.chmod(name, 0o700, dir_fd=root_fd)
                fd = os.open(name, dir_flags, dir_fd=root_fd)
                try:
                    for child, is_dir in _entries(fd):
                        with contextlib.suppress(OSError):
                            if not is_dir:
                                os.unlink(child, dir_fd=fd)
                                continue
                            os.chmod(child, 0o700, dir_fd=fd)
                            moved += 1
                            target = f"{prefix}-{moved}"
                            os.rename(child, target, src_dir_fd=fd, dst_dir_fd=root_fd)
                            pending.append(target)
                finally:
                    os.close(fd)
                os.rmdir(name, dir_fd=root_fd)
    except OSError:
        pass
    finally:
        os.close(root_fd)
    with contextlib.suppress(OSError):
        os.rmdir(root)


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
    # Case-folded mirrors (#235): on case-insensitive filesystems
    # (APFS/NTFS) A.txt and a.txt are the same target, so writing both
    # silently lost one file's content. Refuse case-folded file/file and
    # file/dir collisions up front with the documented ValueError.
    seen_targets_fold: dict[str, str] = {}
    seen_dirs_fold: dict[str, str] = {}
    for relative, content in files.items():
        if (
            not isinstance(relative, str)
            or not relative
            or relative.startswith("/")
            or any(part in ("", ".", "..") for part in relative.split("/"))
        ):
            raise ValueError(f"unsafe workspace path {_describe(relative)}")
        # #1273: validate content up front in this same pass so non-str
        # or non-UTF-8-encodable content raises the documented
        # ValueError before the temp dir is created or any file is
        # written (a raw TypeError/UnicodeEncodeError used to escape
        # mid-population).
        if not isinstance(content, str):
            raise ValueError(f"workspace content for {_describe(relative)} must be str")
        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                f"workspace content for {_describe(relative)} is not UTF-8 encodable"
            ) from None
        # #1438: APFS resolves the NFC and NFD spellings of a name to one
        # file, so writing both silently lost one file's content.
        relative = unicodedata.normalize("NFC", relative)
        if relative in seen_targets:
            raise ValueError(
                f"workspace path {_describe(relative)} is given twice "
                "(Unicode-equivalent spellings)"
            )
        if relative in seen_dirs:
            raise ValueError(
                f"workspace path {_describe(relative)} collides with file {_describe(seen_dirs[relative])}"
            )
        folded = relative.casefold()
        if folded in seen_dirs_fold:
            raise ValueError(
                f"workspace path {_describe(relative)} collides with file "
                f"{_describe(seen_dirs_fold[folded])} (case-insensitive)"
            )
        if folded in seen_targets_fold and seen_targets_fold[folded] != relative:
            raise ValueError(
                f"workspace path {_describe(relative)} collides with file "
                f"{_describe(seen_targets_fold[folded])} (case-insensitive)"
            )
        parts = relative.split("/")
        for i in range(1, len(parts)):
            prefix = "/".join(parts[:i])
            prefix_fold = prefix.casefold()
            if prefix in seen_targets or prefix_fold in seen_targets_fold:
                other = (
                    prefix if prefix in seen_targets else seen_targets_fold[prefix_fold]
                )
                raise ValueError(
                    f"workspace path {_describe(relative)} collides with file {_describe(other)}"
                )
            seen_dirs.setdefault(prefix, relative)
            seen_dirs_fold.setdefault(prefix_fold, relative)
        seen_targets.add(relative)
        seen_targets_fold[folded] = relative
        validated.append((relative, content))
    root = Path(tempfile.mkdtemp(prefix="pascal-exec-")).resolve()
    try:
        for relative, content in validated:
            # Validation rejects POSIX-style absolute paths only; keep
            # the resolved-root confinement for Windows drive/UNC keys.
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"workspace path escapes root: {_describe(relative)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        yield root
    finally:
        # #1435: iterative, never-raising cleanup — a check command can
        # leave a tree too deep for shutil.rmtree.
        _remove_tree_iterative(root)
