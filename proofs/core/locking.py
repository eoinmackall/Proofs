"""Process locks held on files: the run lock (core/checkpoint.py).

hold(path) takes an exclusive flock on path without waiting and keeps it for
as long as the process lives; is_held(path) asks whether another process
holds one. A run holds its run.lock that way, so two processes can never run
the same run, and proofs prune can tell a live run's streams from the rest.
The lock is on a sidecar file, never on a file that is replaced whole (a
lock on a replaced inode would exclude nobody), and lock files are never
deleted while their run may be live.

Where fcntl does not exist (Windows) every hold succeeds and nothing is
held: two processes can then run one run, and prune cannot see live runs.

This module imports nothing from this package.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

try:
    import fcntl
except ImportError:  # Windows: no flock; see the module docstring
    fcntl = None  # type: ignore[assignment]

__all__ = ["hold", "is_held", "workspace"]


def _open_existing(path: Path):
    """The lock file opened for reading, or None when there is none (no
    such file, nor its directory). Any other error raises."""
    try:
        return path.open('r')
    except FileNotFoundError:
        return None


# The workspace locks this thread holds, by root: {root: write}. flock is
# per open file, so a thread taking the lock again on a second descriptor
# would wait on itself (prune loads the DAG under its exclusive lock).
_held = threading.local()


@contextmanager
def workspace(root: Path, *, write: bool, create: bool = True) -> Iterator[None]:
    """Serialize publication and prune, not model calls. A reader sees
    neither half of a prune nor a certificate awaiting its lemma. This
    sidecar is outside the run directories prune removes.

    Re-entrant within a thread: a nested request the outer lock covers
    takes nothing more. create=False (a one-shot reader: status, export)
    waits on an existing lock but never makes one."""
    held = getattr(_held, 'roots', None)
    if held is None:
        held = _held.roots = {}
    key = str(Path(root).resolve())
    if key in held and (held[key] or not write):
        yield
        return
    directory = root / 'checkpoints'
    path = directory / 'workspace.lock'
    if write:
        directory.mkdir(exist_ok=True)
        lock = path.open('a')
    else:
        # A reader opens the lock itself rather than asking whether it
        # exists (Path.exists hides a permission error as "no"). Only "no
        # such file" means there is no lock to wait on; any other failure
        # raises: someone else may hold it and be writing (a checkout
        # read-only to this user is not read-only to every user). A shared
        # flock needs no write access.
        lock = _open_existing(path)
        if lock is None and create:
            try:
                directory.mkdir(exist_ok=True)
                lock = path.open('a')
            except OSError:
                # It cannot be made here (a read-only checkout: export,
                # status). Unlocked only if it still does not exist.
                lock = _open_existing(path)
    if lock is None:
        yield
        return
    with lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        previous = held.get(key)
        held[key] = write
        try:
            yield
        finally:
            if previous is None:
                del held[key]
            else:
                held[key] = previous


def hold(path: Union[str, os.PathLike]) -> Optional[int]:
    """Take an exclusive lock on path itself without waiting, and keep it:
    the open descriptor is returned, and the lock lasts until it is closed
    or the process exits. None when another process holds it. Where there
    is no flock, every hold succeeds."""
    os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
    fd = os.open(os.fspath(path), os.O_RDWR | os.O_CREAT, 0o644)
    if fcntl is None:
        return fd
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def is_held(path: Union[str, os.PathLike]) -> bool:
    """Whether another process holds path's lock (hold) right now. A path
    that does not exist is not held."""
    if fcntl is None or not os.path.exists(path):
        return False
    fd = os.open(os.fspath(path), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False
