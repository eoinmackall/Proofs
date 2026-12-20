"""Lemma-level parallelism for proofs verify and proofs repair (--parallel N).

A walk over part of the DAG — verify --full's citation closure, verify
--uncertified's suspended lemmas, a repair's refuted lemmas and everything
above them — is one work set, each lemma of which is handed out once
(DagScheduler), and only when every lemma it cites in the set is settled.
So no lemma is handed out twice per pass or to two workers at once,
however many paths lead up to it. If a repair changes what a proof cites,
verify --full --repair can supply a new schedule after all workers drain.
Within a lemma, --parallel-verifiers fans its verifier checks out
(verifiers.fan_out) as before: up to N x V verifier calls in flight.

The order is the work set's dependency order (core.dag._dependency_order),
and a lemma waits only for the lemmas it cites that come before it there:
the cut _dependency_order makes in a citation cycle is the scheduler's cut
too, so a cycle never deadlocks it. With one worker the lemmas are handed
out in exactly that order, on the calling thread (run_workers), which is
the serial walk these commands always made.
"""

from __future__ import annotations

import heapq
import signal
import threading
import time
from collections import defaultdict
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from ..core.cancel import Cancelled
from ..core.interrupts import COMMIT_WAIT_SECONDS, _force_exit
from ..tools.run_code import execution
from ..ui.input import HotKey, NullHotKey


class DagScheduler:
    """Hands out the lemmas of a work set, each once, each only after the
    lemmas it cites earlier in order are settled. Thread-safe."""

    def __init__(self, dag: Any, order: Sequence[str]) -> None:
        self.order = list(order)
        pos = {lid: i for i, lid in enumerate(self.order)}
        self._pos = pos
        self._citers: Dict[str, List[str]] = defaultdict(list)
        self._waiting: Dict[str, int] = {}
        for lid in self.order:
            cited = {
                str(c) for c in dag.lemmas[lid].get("cited_lemmas") or []
                if str(c) in pos and pos[str(c)] < pos[lid]
            }
            self._waiting[lid] = len(cited)
            for c in cited:
                self._citers[c].append(lid)
        self._ready = [pos[lid] for lid in self.order if not self._waiting[lid]]
        heapq.heapify(self._ready)
        self._in_flight: Set[str] = set()
        self._settled: Set[str] = set()
        self._stopped = False
        self._cond = threading.Condition()

    def __len__(self) -> int:
        return len(self.order)

    def claim(self) -> Optional[str]:
        """The next lemma to work on, earliest in order first: blocks while
        none is ready and some are in flight. None once the scheduler is
        stopped or every lemma is handed out."""
        with self._cond:
            while True:
                if self._stopped:
                    return None
                if self._ready:
                    lid = self.order[heapq.heappop(self._ready)]
                    self._in_flight.add(lid)
                    return lid
                if not self._in_flight:
                    return None
                self._cond.wait()

    def settle(self, lid: str) -> None:
        """lid is done with, whatever came of it: the lemmas waiting on it
        alone become ready."""
        with self._cond:
            self._in_flight.discard(lid)
            self._settled.add(lid)
            for citer in self._citers.get(lid, ()):
                self._waiting[citer] -= 1
                if not self._waiting[citer]:
                    heapq.heappush(self._ready, self._pos[citer])
            self._cond.notify_all()

    def stop(self) -> None:
        """Hand out nothing more; the lemmas in flight finish."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    @property
    def stopped(self) -> bool:
        with self._cond:
            return self._stopped


class _PrefixUI:
    """A worker's UI under plain output: the shared one, its log lines
    prefixed with the worker's name, so the interleaved lines of N workers
    can be told apart. The live block labels each line with its agent
    already (PlainUI.labels_lines), and gets no prefix."""

    def __init__(self, ui: Any, prefix: str) -> None:
        self._ui = ui
        self._prefix = prefix

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ui, name)

    def log(self, message: str, *args: Any, **kwargs: Any) -> None:
        text = "\n".join(
            (self._prefix + line) if line.strip() else line
            for line in str(message).split("\n")
        )
        self._ui.log(text, *args, **kwargs)


def _on_sigint_workers(ctx, signum, frame) -> None:
    """Ctrl-C while the workers run: counted only; the main thread, polling
    in run_workers, stops them in normal control flow. A second Ctrl-C
    force-exits."""
    ctx.run.sigint_count += 1
    if ctx.run.sigint_count > 1:
        _force_exit(ctx)


def run_workers(
    ctx, sched: DagScheduler, work: Callable[[Any, str], None],
    workers: int, verbose: bool, *, dependents_of_changed: bool = False,
    known_blocked: frozenset = frozenset(),
    next_pass: Callable[[], DagScheduler | None] | None = None,
) -> Set[str]:
    """work(wctx, lid) for every lemma sched hands out, on up to `workers`
    threads; returns once every worker is out of lemmas, with the walk's
    lemmas an outside change moved while it ran (RunState.walk_changed),
    after one last refresh: a lemma can change after it was settled, and
    what was concluded about it, or about what stands on it, may then no
    longer hold. work decides what
    each outcome means for the walk — sched.stop() ends it early, letting
    the lemmas in flight finish — and lid is settled when it returns.

    With one worker (or one lemma) the walk runs on the calling thread on
    ctx itself, as the serial commands always did: Ctrl-C and exceptions
    reach the caller as they would without this module.

    Otherwise each worker has its own context (Context.for_loop): its own
    row, a cancellation scope under the run's root, and its own copy of
    Code, since a repair sets code.run_code for a lemma refuted by a
    re-execution. A Ctrl-C (counted by _on_sigint_workers) stops the walk,
    cancels the work in flight — a commit in progress makes no model call
    and finishes first — and is raised here as KeyboardInterrupt. An
    exception in a worker stops the walk and the others, and is raised
    here once they are out.

    The live block (ui.live), when the command has one, is up for the walk
    alone: started here and taken down on every way out, before the
    caller logs what the walk came to — its counts, an interrupt notice —
    which the block would cut to a line each.

    next_pass (verify --full --repair) may supply another fixed schedule
    after all workers have drained and the DAG is refreshed. Keep one live
    block and track outside changes across the entire walk, including the
    lemmas that were already settled in an earlier pass.

    dependents_of_changed (verify --uncertified, repair): a lemma standing
    on one an outside change moved is skipped too (refresh.walk_blocked),
    and nothing is published resting on a lemma that became unusable
    meanwhile, other than one in known_blocked, which the walk started out
    knowing about (refresh.unusable_citation)."""
    ctx.run.fixed_walk = set(sched.order)
    ctx.run.walk_changed = set()
    ctx.run.walk_dependents = dependents_of_changed
    # Known blocked as well: a citation the walk's lemmas already lacked at
    # the start (a lemma pruned earlier). It did not go missing meanwhile,
    # and proofs repair --lemma may repair a lemma resting on one.
    start = ctx.dag
    missing = {str(c) for lid in sched.order
               for c in (start.lemmas.get(lid) or {}).get("cited_lemmas") or ()
               if str(c) not in start.lemmas}
    ctx.run.walk_known_blocked = frozenset(known_blocked) | missing
    limit = workers if next_pass is not None else min(workers, len(sched))
    if limit > 1:
        ctx.ui.log(f"Working on up to {limit} lemma(s) at once.", verbose)
    # The live block's scroll keys need a listener, which a walk has none
    # of (proofs run's hotkey listener reads them there): one for the walk,
    # as ctx.run.hotkey, so a forced exit restores the terminal from it.
    own_keys = None
    scroll = getattr(ctx.ui, "scroll", None)
    if scroll is not None and not ctx.run.hotkey.available:
        own_keys = HotKey("", enabled=False, on_scroll=scroll)
        if own_keys.available:
            ctx.run.hotkey = own_keys.start()
            ctx.ui.listen(own_keys)
        else:
            own_keys = None
    ctx.ui.start()
    try:
        while True:
            count = max(1, min(workers, len(sched)))
            if count == 1:
                _run_serial(ctx, sched, work)
            else:
                _run_parallel(ctx, sched, work, count)
            ctx.refresh()
            following = next_pass() if next_pass is not None else None
            if following is None:
                return set(ctx.run.walk_changed)
            sched = following
            ctx.run.fixed_walk.update(sched.order)
    finally:
        ctx.ui.close()
        if own_keys is not None:
            own_keys.stop()
            ctx.ui.listen(None)
            ctx.run.hotkey = NullHotKey()
        ctx.run.fixed_walk = set()
        ctx.run.walk_changed = set()
        ctx.run.walk_dependents = False
        ctx.run.walk_blocked_cache = None
        ctx.run.walk_known_blocked = frozenset()


def _starting(wctx, lid: str) -> None:
    """A worker's row as it takes lid: the lemma, a clock started afresh
    (a role change starts it: Board.update) and no event left over from
    the last lemma. It is also what labels the thread's log lines with
    the worker (LiveUI.status), from the lemma's first line on."""
    wctx.status(role="starting", lemma=lid, attempt="", event="")


def _run_serial(ctx, sched: DagScheduler, work: Callable[[Any, str], None]) -> None:
    """run_workers with one worker: the calling thread, on ctx itself."""
    while True:
        lid = sched.claim()
        if lid is None:
            return
        try:
            _starting(ctx, lid)
            work(ctx, lid)
        except BaseException:
            sched.stop()
            raise
        finally:
            sched.settle(lid)


def _run_parallel(
    ctx, sched: DagScheduler, work: Callable[[Any, str], None], workers: int,
) -> None:
    """run_workers with `workers` threads, each on a context of its own."""
    errors: List[BaseException] = []
    errors_lock = threading.Lock()

    def worker(i: int) -> None:
        name = f"worker-{i + 1}"
        wctx = ctx.for_loop(agent=name, cancel=ctx.run.cancel.child())
        wctx.code = replace(ctx.code)
        if not ctx.ui.labels_lines:
            wctx.ui = _PrefixUI(ctx.ui, f"[{name}] ")
        try:
            while True:
                # Until claim returns: no lemma is ready (each waits on one
                # in flight), and the row should not keep the last one's
                # role and clock.
                wctx.status(role="waiting for work", lemma="", attempt="")
                lid = sched.claim()
                if lid is None:
                    return
                try:
                    _starting(wctx, lid)
                    work(wctx, lid)
                except Cancelled:
                    sched.stop()
                    return
                except BaseException as e:
                    sched.stop()
                    ctx.run.cancel.set(f"{name} failed")
                    with errors_lock:
                        errors.append(e)
                    return
                finally:
                    sched.settle(lid)
        finally:
            ctx.ui.done(name)

    threads = [
        threading.Thread(target=worker, args=(i,), name=f"worker-{i + 1}",
                         daemon=True)
        for i in range(workers)
    ]
    previous = signal.signal(
        signal.SIGINT, lambda s, f: _on_sigint_workers(ctx, s, f))
    interrupted = False
    try:
        for t in threads:
            t.start()
        while True:
            # The Ctrl-C first: one that lands as the last worker leaves is
            # still an interrupt.
            if ctx.run.sigint_count:
                interrupted = True
                _stop_workers(ctx, sched, threads)
                break
            alive = _waiting_on(ctx, threads)
            if not alive:
                break
            alive[0].join(0.2)
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted or ctx.run.sigint_count:
        raise KeyboardInterrupt
    if errors:
        raise errors[0]


def _waiting_on(ctx, threads: Sequence[threading.Thread]) -> List[threading.Thread]:
    """The workers still to wait for: every live one, except, once the
    walk is cancelled (a Ctrl-C, a worker's crash), one waiting on the
    operator at a --run-code prompt (RunState.at_menu), which no cancel
    reaches. A daemon, it dies with the process."""
    cancelled = ctx.run.cancel.is_set()
    return [t for t in threads if t.is_alive()
            and not (cancelled and t.name in ctx.run.at_menu)]


def _stop_workers(ctx, sched: DagScheduler,
                  threads: Sequence[threading.Thread]) -> None:
    """After a Ctrl-C: hand out nothing more, abandon the model calls and
    scripts in flight, and wait for the workers to leave — for any commit
    in progress to finish, at the least."""
    # The block down first (run_workers' own close is then a no-op): the
    # notices below print as they come, and are not held behind a worker
    # paused at a prompt, which may never come back to show them.
    ctx.ui.close()
    ctx.ui.log("\nInterrupted — stopping the workers (Ctrl-C again to "
               "force)...", err=True)
    sched.stop()
    ctx.run.cancel.set("interrupted")
    execution.kill_all()
    deadline = time.monotonic() + COMMIT_WAIT_SECONDS
    while time.monotonic() < deadline:
        alive = _waiting_on(ctx, threads)
        if not alive:
            return
        alive[0].join(0.2)
    with ctx.run.commit_cond:
        ctx.run.commit_cond.wait_for(
            lambda: ctx.run.commits_in_progress == 0,
            timeout=COMMIT_WAIT_SECONDS)
