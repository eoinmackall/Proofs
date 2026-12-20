"""proofs verify --lemma ID --full --repair: audit the target's final proof.

A verified repair can cite an unsettled branch or add new dependencies.
Hold the proof if a worker could still suspend a citation, drain the workers
and schedule the new graph, reusing only checks made by this audit. A
replacement is a prerequisite for re-working a citer, never a substitution
in its proof.
"""

from __future__ import annotations

import argparse
import threading
from collections import ChainMap, Counter
from pathlib import Path
from typing import Any

from .. import llm
from ..core import resolution
from ..core.context import Code, Context
from ..core.dag import Dag, _citation_closure, _post_order, version_of
from ..core.refresh import walk_blocked
from ..workspace.settings import DEFAULT_TOOL_MODE, DEFAULT_WINDOW_SIZE, REPAIR_STRATEGY
from .repair import Repairer, RepairProof, execution_refutations, guarded_repair, repair_session
from .schedule import DagScheduler, run_workers
from .verify import EXIT_NO_VERDICT, _dangling


class _Plan:
    """Citation edges for scheduling only. While a stored proof still cites
    A, and A was restated as B, make A wait on B (and its dependencies)
    rather than revisiting A's rejected proof. A pending proof waits for
    its own citations, not the stored proof's. Never change the real DAG."""

    def __init__(self, dag: Dag, replacements: dict[str, tuple[str, str]],
                 pending: dict[str, RepairProof]):
        gates = {old: {'cited_lemmas': [new]} for old, (new, _) in replacements.items()}
        drafts = {lid: proof.node for lid, proof in pending.items()}
        self.lemmas = ChainMap(gates, drafts, dag.lemmas)

    def schedule(self, target: str) -> DagScheduler:
        order = _post_order(self.lemmas, [target], self.lemmas.__contains__)
        return DagScheduler(self, order)


def _version(dag: Dag, lid: str) -> tuple[str, str]:
    # A proof's version includes citation IDs; its certificate hash includes
    # the statements behind those IDs. Both must still be the ones checked.
    return version_of(dag.lemmas[lid]), dag.hash(lid)


class _Audit:
    def __init__(self, ctx: Context, target: str, repairer: Repairer, run_code: bool):
        self.ctx = ctx
        self.target = target
        self.statement = ctx.dag.lemmas[target]['statement']
        self.repairer = repairer
        self.run_code = run_code
        self.verbose = repairer.verbose
        # Under lock while workers run. No lock over a model call or commit.
        self.lock = threading.Lock()
        self.checked: dict[str, tuple[str, str]] = {}
        self.ready: set[str] = set()  # checked all the way down in this pass
        self.replaced: dict[str, tuple[str, str]] = {}
        self.failed: set[str] = set()
        self.skipped: set[str] = set()
        self.incomplete: dict[str, str] = {}
        self.counts: Counter[str] = Counter()
        self.pending: dict[str, RepairProof] = {}
        self.sched = _Plan(ctx.dag, self.replaced, self.pending).schedule(target)
        self.replan = False

    def _defer(self, proof: RepairProof) -> bool:
        """Can another worker still suspend something this proof cites?
        Look through new, off-schedule citations too. A ready branch is
        settled for this pass. No worker waits for another worker here."""
        dag = self.ctx.dag
        todo = list(proof.node['cited_lemmas'])
        seen = set()
        with self.lock:
            while todo:
                c = todo.pop()
                if c in seen or c in self.ready:
                    continue
                if c in self.ctx.run.fixed_walk:
                    self.pending[proof.lid] = proof
                    return True
                seen.add(c)
                if c in dag.lemmas:
                    todo.extend(dag.lemmas[c]['cited_lemmas'])
        return False

    def next_pass(self) -> DagScheduler | None:
        # stop() before the worker returns prevents any dependent escaping
        # onto the old schedule. All repairs have now published or yielded.
        if not self.replan or self.incomplete or self.ctx.run.walk_changed:
            return None
        self.replan = False
        self.ready.clear()
        self.sched = _Plan(self.ctx.dag, self.replaced, self.pending).schedule(self.target)
        self.ctx.ui.log('Repair added dependencies; checking the updated graph, '
                        'keeping completed checks.', self.verbose)
        return self.sched

    def _stop(self, lid: str, why: str) -> None:
        self.incomplete[lid] = why
        self.sched.stop()

    def work(self, ctx: Context, lid: str) -> None:
        dag = ctx.dag
        node = dag.lemmas.get(lid)
        with self.lock:
            if node is None or walk_blocked(ctx, dag, lid):
                self._stop(lid, 'changed from outside')
                return
            if lid in self.failed or lid in self.skipped:
                return
            if lid in self.replaced:
                # A replacement can itself need re-working if one of its
                # newly discovered dependencies was restated.
                new, why = self.replaced[lid]
                if new in self.replaced:
                    new, reason = self.replaced[new]
                    self.replaced[lid] = new, f'{why} Its replacement in turn: {reason}'
                if new not in self.ready:
                    self.skipped.add(lid)
                return
            pending = self.pending.get(lid)
            cited = (pending.node if pending else node)['cited_lemmas']
            if any(c in self.failed or c in self.skipped for c in cited):
                self.skipped.add(lid)
                return
            problem = _dangling(dag, lid)
            if dag.hashes[lid] is None:
                problem = f'{lid} is on or depends on a citation cycle.'
            elif lid in dag.conflicts:
                problem = f'{lid} has conflicting statements; resolve the fork first.'
            if problem:
                ctx.ui.log(problem, self.verbose)
                self.failed.add(lid)
                return
            mine = {c: self.replaced[c] for c in cited if c in self.replaced}
            # The scheduler cuts cycles rather than deadlocking. A missing
            # or back edge in the overlay must not release a pending proof.
            if any(c not in self.ready and c not in mine for c in cited):
                self._stop(lid, 'has a missing or cyclic dependency')
                return
            if pending:
                del self.pending[lid]
            elif lid in self.checked:
                if self.checked[lid] != _version(dag, lid):
                    self._stop(lid, 'changed after verification')
                    return
                if not mine:
                    if dag.suspension().has(lid):
                        self._stop(lid, 'suspended after verification')
                    else:
                        self.ready.add(lid)
                    return

        if pending:
            why = pending.why
            if mine:
                # Give the reviser the candidate that actually cited the
                # old statement, not the stored proof that was rejected.
                pending.discard_scripts()
                outcome, new = self.repairer.reprove(ctx, lid, None, pending.objections,
                                                    replaced=mine, prior=pending)
            else:
                outcome, new = self.repairer.publish(ctx, pending)
        else:
            outcome, new, why = self._check(ctx, lid, mine)
        after = ctx.dag
        with self.lock:
            if outcome == 'pending':
                self.pending[lid].why = why
                ctx.ui.log(f'{lid}: holding the verified repair until its citations settle.',
                           self.verbose)
                self.replan = True
                self.sched.stop()
                return
            if outcome in ('no_verdict', 'changed'):
                self._stop(lid, 'no verdict' if outcome == 'no_verdict' else 'changed from outside')
                return
            if outcome not in ('accepted', 'reconsidered', 'reproved', 'restated'):
                self.failed.add(lid)
                return
            actual = new or lid
            current = after.lemmas.get(actual)
            if (not current or not current.get('verified_count') or not after.hashes[actual]
                    or walk_blocked(ctx, after, lid)
                    or (actual != lid and current['run_id'] != ctx.run_id)):
                self._stop(actual, 'proof changed or certificate unavailable')
                return
            self.checked[actual] = _version(after, actual)
            reworked = bool(mine) or (pending is not None and pending.reworked)
            self.counts['reworked' if reworked and outcome == 'reproved' else outcome] += 1
            if outcome == 'restated':
                self.replaced[lid] = actual, why
                # As in repair --all, re-execution of a refuted citer may
                # see this intentionally suspended citation before re-work.
                ctx.run.walk_known_blocked |= {lid}
                if lid == self.target:
                    return  # no audit of a different claim can satisfy this request
            if not self.ready.issuperset(current['cited_lemmas']):
                # The proof loop already verified this version. The next
                # pass checks the new citations before releasing its parents.
                self.replan = True
                self.sched.stop()
            elif after.suspension().has(actual):
                self._stop(actual, 'still suspended after verification')
            else:
                self.ready.add(actual)

    def _check(
        self, ctx: Context, lid: str, mine: dict[str, tuple[str, str]],
    ) -> tuple[str, str | None, str]:
        if not mine:
            outcome, _ = self.repairer.verify(ctx, lid, self.run_code)
            if outcome != 'rejected':
                return outcome, None, ''
            ctx.ui.log(f'{lid} rejected; reconsidering with the objection on file.', self.verbose)

        dag = ctx.dag
        execution = bool(execution_refutations(dag, lid))
        if execution and not self.run_code:
            ctx.ui.log(f'{lid} needs --tools and --run-code to answer an execution refutation.',
                       self.verbose)
            return 'no_verdict', None, ''
        if mine:
            if lid in dag.suspension().refuted:
                return self.repairer.repair_reworked(ctx, lid, mine, execution)
            return self.repairer.rework_dependent(ctx, lid, mine)
        # repair() re-reads the objections before attempting any re-proof.
        outcome, new, why = self.repairer.repair(ctx, lid, execution)
        return ('reconsidered' if outcome == 'accepted' else outcome), new, why

    def run(self, parallel: int) -> int:
        ctx = self.ctx
        ctx.ui.log(f'Verifying {len(self.sched):,} lemma(s) with repairs, cited lemmas '
                   f'first, {self.target} last.', self.verbose)
        self.repairer.defer = self._defer
        try:
            moved = run_workers(ctx, self.sched, self.work, parallel, self.verbose,
                                dependents_of_changed=True, next_pass=self.next_pass)
        finally:
            self.repairer.defer = None
            for proof in self.pending.values():
                proof.discard_scripts()
            self.repairer.report_failures(ctx)
        for lid in moved:
            self.incomplete[lid] = 'changed from outside'
        return self.summary(ctx.dag)  # run_workers refreshed after the last pass

    def summary(self, dag: Dag) -> int:
        log = self.ctx.ui.log
        counts = self.counts
        log(f"\nAudit: {counts['accepted']:,} accepted on initial check; "
            f"{counts['reconsidered']:,} on reconsideration; {counts['reproved']:,} re-proved; "
            f"{counts['reworked']:,} re-worked; {counts['restated']:,} restated; "
            f"{len(self.failed):,} failed; {len(self.skipped):,} blocked.", self.verbose)
        if self.incomplete:
            lid = min(self.incomplete)
            log(f'Audit incomplete: {lid} {self.incomplete[lid]}. Run again.', self.verbose)
            return EXIT_NO_VERDICT
        if self.target in self.replaced:
            log(f'{self.target} was proved only under a revised statement; '
                'the original target was not verified.', self.verbose)
            return 1
        if self.failed:
            log(f'Audit failed at {min(self.failed)}; {self.target} not verified.', self.verbose)
            return 1
        # No virtual edges, counters or historical certificates can stand in
        # for the actual final proof and its complete set of dependencies.
        order = _citation_closure(dag, self.target)
        if (not order or dag.lemmas[self.target]['statement'] != self.statement
                or any(dag.suspension().has(lid) or self.checked.get(lid) != _version(dag, lid)
                       for lid in order)):
            log(f'Final dependency check for {self.target} incomplete; run again.', self.verbose)
            return EXIT_NO_VERDICT
        log(f'Full verification complete: {self.target} and its dependencies '
            f'({len(order):,} lemma(s)).', self.verbose)
        for result in resolution.find({self.target: dag.lemmas[self.target]},
                                      dag.suspension().suspended, self.repairer.conjecture_text):
            log(f'After this audit, {resolution.describe(result)}.', self.verbose)
        return 0


def audit_entry(
    *, root: str, lemma_id: str, user_id: str, model_flags: llm.Flags,
    verbose: bool, parser: argparse.ArgumentParser, run_code: bool = False,
    code: Code | None = None, parallel: int = 1, verifiers: int = 1,
    settings_flags: dict[str, Any] | None = None, settings_file: Path | None = None,
    ui: Any = None, comments: str = '', lemmas_all: int | None = None,
    my_lemmas: int | None = None, tool_mode: str = DEFAULT_TOOL_MODE,
    strategy: tuple[str, float] = REPAIR_STRATEGY, window_size: int = DEFAULT_WINDOW_SIZE,
) -> int:
    """One run, including the prover and reviser, just like proofs repair."""
    ctx = Context(user=user_id, code=code if code is not None else Code())
    repair_session(ctx, root=Path(root), user_id=user_id, model_flags=model_flags,
                   verbose=verbose, parser=parser, verifiers=verifiers,
                   settings_flags=settings_flags, settings_file=settings_file, ui=ui,
                   comments=comments, comments_lemma=lemma_id, lemmas_all=lemmas_all,
                   my_lemmas=my_lemmas, tool_mode=tool_mode, strategy=strategy,
                   window_size=window_size)
    if lemma_id not in ctx.dag.lemmas:
        parser.error(f'{lemma_id} is not a lemma of the DAG {root}')
    audit = _Audit(ctx, lemma_id, Repairer(ctx, verbose, parser), run_code)
    return guarded_repair(ctx, verbose, lambda: audit.run(parallel))
