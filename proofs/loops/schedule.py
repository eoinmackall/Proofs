"""Lemma-level parallelism for proofs verify and proofs repair (--parallel N).

A walk over part of the DAG — verify --full's citation closure, verify
--uncertified's suspended lemmas, a repair's refuted lemmas and everything
above them — is one work set, each lemma of which is handed out once
(DagScheduler), and only when every lemma it cites in the set is settled.
So no lemma is ever worked on twice or by two workers at once, however
many paths lead up to it, and a lemma is checked against the final
statements of what it cites, never against one a sibling is about to
revise. Within a lemma, --parallel-verifiers fans its verifier checks out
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
    """A worker's UI: the shared one, its log lines prefixed with the
    worker's name, so the interleaved lines of N workers can be told
    apart (verify and repair print plain lines, which carry no label)."""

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
    workers: int, verbose: bool,
) -> None:
    """work(wctx, lid) for every lemma sched hands out, on up to `workers`
    threads; returns once every worker is out of lemmas. work decides what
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
    here once they are out."""
    workers = max(1, min(workers, len(sched)))
    if workers == 1:
        while True:
            lid = sched.claim()
            if lid is None:
                return
            try:
                work(ctx, lid)
            except BaseException:
                sched.stop()
                raise
            finally:
                sched.settle(lid)

    errors: List[BaseException] = []
    errors_lock = threading.Lock()

    def worker(i: int) -> None:
        name = f"worker-{i + 1}"
        wctx = ctx.for_loop(agent=name, cancel=ctx.run.cancel.child())
        wctx.code = replace(ctx.code)
        wctx.ui = _PrefixUI(ctx.ui, f"[{name}] ")
        try:
            while True:
                lid = sched.claim()
                if lid is None:
                    return
                try:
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

    ctx.ui.log(f"Working on up to {workers} lemma(s) at once.", verbose)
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
