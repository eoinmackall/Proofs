"""Ctrl-C: commit sections it must not split, and the checkpoint it writes."""

from __future__ import annotations

import contextlib
import os
import sys
import threading

from ..tools.run_code import execution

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
    """The exit an interrupt deferred past a write in proofs run does."""
    sys.exit(130)


def _on_sigint_repair(ctx, signum, frame) -> None:
    """Ctrl-C during proofs repair: a KeyboardInterrupt, as with no
    handler at all, except that one landing while a re-proved lemma is
    being certified and committed is held off until both are done
    (_commit_section) — split, the reproof would be left uncertified. A
    second Ctrl-C force-exits."""
    ctx.run.sigint_count += 1
    if ctx.run.sigint_count > 1:
        ctx.ui.close()
        ctx.ui.log("\nForced exit.", err=True)
        os._exit(130)
    if ctx.run.commits_in_progress:
        ctx.run.sigint_pending = True
        ctx.ui.log(
            "\nInterrupted — finishing the commit of the re-proved "
            "lemma first (Ctrl-C again to force)...",
            err=True,
        )
        return
    raise KeyboardInterrupt


def _on_sigint(ctx, signum, frame) -> None:
    """Ctrl-C: write the checkpoint, then exit 130 like the shell expects.

    A second Ctrl-C force-exits without waiting on the file. The checkpoint
    is a snapshot of the shared state (ParallelState), which every loop
    keeps at its last step, so an interrupt mid-LLM-call loses only that
    call: the next run re-runs the interrupted prover round, not the whole
    lemma.
    """
    ctx.run.sigint_count += 1
    # Code executions run in their own session, where the terminal's
    # Ctrl-C never reaches them: they are killed here, first, whatever
    # happens to the run (execution.kill_all).
    execution.kill_all()
    if ctx.run.sigint_count > 1:
        ctx.ui.close()
        ctx.ui.log("\nForced exit.", err=True)
        os._exit(130)
    if ctx.run.parallel is None:
        # No loops running: before they start, or after they have ended,
        # when the main thread may be writing the citation checks they left
        # (recover_checks, in a commit section). A write in progress is
        # finished first, then the exit (_commit_section replays it): cut
        # off, it could leave a certificate without the refutation it
        # dismisses. What it wrote is found again on resume, by check id.
        with ctx.run.commit_cond:
            busy = ctx.run.commits_in_progress > 0
            if busy:
                ctx.run.sigint_pending = True
                ctx.run.deferred_interrupt = _exit_interrupted
        if busy:
            ctx.ui.log("\nInterrupted — finishing the write in progress "
                       "first (Ctrl-C again to force)...", err=True)
            return
        # Nothing is being written: what is on disk is the last checkpoint
        # and every record that landed.
        ctx.ui.log("\nInterrupted with no loop running; nothing new to "
                   "checkpoint.", err=True)
        sys.exit(130)
    # The shared state is the checkpoint. Ask every thread to stop at its
    # next boundary, let any commit in progress finish (its lemma and its
    # certificate land together), snapshot the whole run under the state
    # lock, and exit; the daemon threads die with the process and the next
    # run resumes from the snapshot.
    ctx.run.parallel.request_stop()
    ctx.ui.log("\nInterrupted — writing checkpoint...", err=True)
    with ctx.run.commit_cond:
        if ctx.run.commits_in_progress:
            ctx.ui.log(
                f"   waiting for {ctx.run.commits_in_progress} lemma commit(s) "
                f"to finish (Ctrl-C again to force)...",
                err=True,
            )
        ctx.run.commit_cond.wait_for(
            lambda: ctx.run.commits_in_progress == 0, timeout=COMMIT_WAIT_SECONDS
        )
    ctx.run.parallel.write_checkpoint()
    ctx.ui.log(
        f"   {os.path.basename(ctx.paths.checkpoint_file)} written. Re-run the same "
        f"command to resume where this run stopped.",
        err=True,
    )
    sys.exit(130)
