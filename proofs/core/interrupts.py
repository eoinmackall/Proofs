"""Ctrl-C: commit sections it must not split, and the checkpoint it writes.

The handlers set flags and nothing more (see the note above _force_exit);
the shutdown itself runs on the main thread in normal control flow."""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
import time
from typing import Any, Sequence

from ..tools.run_code import execution
from .checkpoint import CitationCheckpointError, report_checkpoint_stop

COMMIT_WAIT_SECONDS = 30


@contextlib.contextmanager
def _commit_section(ctx):
    """Hold off Ctrl-C while an accepted lemma is committed and certified
    (see RunState.commit_cond). In proofs repair, which commits on the main
    thread, an interrupt that arrived inside is replayed when the section
    ends (RunState.deferred_interrupt)."""
    with ctx.run.commit_cond:
        ctx.run.commits_in_progress += 1
    try:
        yield
    finally:
        with ctx.run.commit_cond:
            ctx.run.commits_in_progress -= 1
            ctx.run.commit_cond.notify_all()
            replay = (
                ctx.run.sigint_pending
                and ctx.run.commits_in_progress == 0
                and threading.current_thread() is threading.main_thread()
            )
            if replay:
                ctx.run.sigint_pending = False
        if replay and ctx.run.deferred_interrupt is not None:
            ctx.run.deferred_interrupt()


def _raise_interrupt() -> None:
    raise KeyboardInterrupt


def _exit_interrupted() -> None:
    """The exit an interrupt deferred past a write in proofs run does,
    once the write is done (_commit_section replays it)."""
    sys.stderr.write("\nInterrupted; the write in progress is finished.\n")
    sys.exit(130)


# Signal handlers. A handler runs on the main thread between two of its
# bytecodes, wherever that thread happens to be — possibly holding a lock
# (the UI's, the checkpoint's, the execution registry's). So the handlers
# below take no lock and call nothing that does: they count the Ctrl-C,
# set plain flags, and either raise (where an exception is the stop) or
# return for the main thread to act in its own control flow
# (wait_for_workers). The one exception is the second Ctrl-C, which leaves
# at once by _force_exit, also without a lock.


def _force_exit(ctx) -> None:
    """The second Ctrl-C: leave now, without waiting on anything. Kill
    the scripts in flight (they run in their own session, where Ctrl-C
    never reaches them), put the terminal back, and exit 130 — reading the
    registry and the terminal state without their locks, since whoever
    holds them may be the interrupted main thread itself."""
    try:
        procs = list(execution._LIVE)
    except RuntimeError:            # changed while copied: take none
        procs = []
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        restore = getattr(ctx.run.hotkey, "_to_cooked", None)
        if restore is not None:
            restore()
    except Exception:
        pass
    try:
        if os.isatty(2):
            os.write(2, b"\x1b[?25h")  # the live board hides the cursor
        os.write(2, b"\nForced exit.\n")
    except OSError:
        pass
    os._exit(130)


def _on_sigint_repair(ctx, signum, frame) -> None:
    """Ctrl-C during proofs repair: a KeyboardInterrupt, as with no
    handler at all, except that one landing while a re-proved lemma is
    being certified and committed is held off until both are done
    (_commit_section replays it) — split, the reproof would be left
    uncertified. A second Ctrl-C force-exits."""
    ctx.run.sigint_count += 1
    if ctx.run.sigint_count > 1:
        _force_exit(ctx)
    if ctx.run.commits_in_progress:
        ctx.run.sigint_pending = True
        return
    raise KeyboardInterrupt


def _on_sigint(ctx, signum, frame) -> None:
    """Ctrl-C in proofs run.

    While RunState.parallel is set, the handler only counts it: the main
    thread shuts down in normal control flow (wait_for_workers), or finishes
    the final checkpoint if the workers have already left. Once that is saved,
    Ctrl-C can interrupt the final workspace refresh or lock wait. Outside
    the parallel run, a KeyboardInterrupt — unless the main thread is inside
    a write it must not split (a commit section), which
    is finished first and then exits (_commit_section replays
    _exit_interrupted). A second Ctrl-C force-exits (_force_exit)."""
    ctx.run.sigint_count += 1
    if ctx.run.sigint_count > 1:
        _force_exit(ctx)
    if ctx.run.parallel is not None:
        return
    if ctx.run.commits_in_progress:
        ctx.run.sigint_pending = True
        ctx.run.deferred_interrupt = _exit_interrupted
        return
    raise KeyboardInterrupt


# How often the main thread looks for a Ctrl-C while it waits on the
# workers, and how long a shutdown waits for them to leave.
_POLL_SECONDS = 0.2


def wait_for_workers(ctx, threads: Sequence[threading.Thread],
                     state: Any) -> None:
    """Join the workers, flushing pending progress on the run's timer.
    A Ctrl-C counted by the signal handler takes priority (shutdown)."""
    while True:
        alive = [t for t in threads if t.is_alive()]
        if ctx.run.sigint_count:
            shutdown(ctx, threads, state)
        if not alive:
            return
        if state.running():
            try:
                state.flush_checkpoint_if_due()
            except CitationCheckpointError as exc:
                # As on a worker, stop scheduling, join, then retry the
                # checkpoint without publishing a possibly partial batch.
                state.stop_on_write_error(f"{exc}. Stopping the run.")
        alive[0].join(_POLL_SECONDS)


def shutdown(ctx, threads: Sequence[threading.Thread], state: Any) -> None:
    """Stop the run after a Ctrl-C, on the main thread: stop scheduling
    and abandon the work in flight (state.request_stop sets the run's root
    cancel scope: model calls are cut off, scripts killed), let the
    workers leave — any commit in progress finishes first, since a commit
    makes no model call and is never cancelled — then write the checkpoint
    and exit 130. A worker at the manual menu, waiting on the operator
    (RunState.at_menu), is not waited for: no cancel reaches a terminal
    read. Nor is one that has not left within COMMIT_WAIT_SECONDS, once no
    commit is in progress; both are daemons, and die with the process.
    The checkpoint is a snapshot of the shared state, which every loop
    keeps at its last step, so an interrupt mid-call loses only that call:
    the next run re-runs the interrupted round, not the whole lemma."""
    # The live block down first (the caller's close is then a no-op): the
    # notices below print as they come, and are not held behind a worker
    # paused at the manual menu, which may never come back to show them.
    ctx.ui.close()
    ctx.ui.log("\nInterrupted — stopping the workers and writing the "
               "checkpoint (Ctrl-C again to force)...", err=True)
    state.request_stop()
    execution.kill_all()
    deadline = time.monotonic() + COMMIT_WAIT_SECONDS
    while time.monotonic() < deadline:
        waiting = [t for t in threads
                   if t.is_alive() and t.name not in ctx.run.at_menu]
        if not waiting:
            break
        waiting[0].join(_POLL_SECONDS)
    if any(t.is_alive() for t in threads):
        with ctx.run.commit_cond:
            if ctx.run.commits_in_progress:
                ctx.ui.log(
                    f"   waiting for {ctx.run.commits_in_progress} lemma "
                    f"commit(s) to finish (Ctrl-C again to force)...",
                    err=True)
            ctx.run.commit_cond.wait_for(
                lambda: ctx.run.commits_in_progress == 0,
                timeout=COMMIT_WAIT_SECONDS)
    try:
        if state.write_checkpoint():
            # Save the pending batch first, so another interrupt or an
            # append failure cannot lose the work that needs publication.
            state.flush_interrupted_results()
            ctx.ui.log(
                f"   {os.path.basename(ctx.paths.checkpoint_file)} written. Resume with "
                f"--resume {ctx.run_id}{' --independent' if ctx.run.independent else ''}.",
                err=True,
            )
    except CitationCheckpointError as exc:
        report_checkpoint_stop(ctx, exc)
    sys.exit(130)
