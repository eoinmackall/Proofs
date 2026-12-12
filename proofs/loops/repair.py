"""proofs repair: re-verify, and if need be re-prove, the lemma a refutation
names, then its dependents.
"""

from __future__ import annotations

import argparse
import signal
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .. import llm
from ..core import certificates, merkle, refutations
from ..core.context import Code, Context
from ..core.dag import (
    _dependency_order, commit_reproof, dependents, describe_suspension,
    load_file, suspension_kinds, swap_dag,
)
from ..core.interrupts import (
    _commit_section, _on_sigint_repair, _raise_interrupt,
)
from ..validity import verdicts
from ..workspace.settings import (
    DEFAULT_STRATEGY, DEFAULT_TOOL_MODE, DEFAULT_WINDOW_SIZE,
)
from .prompts import REVISER_ACTIONS, _build_axiom_blocks, reviser_system
from .reasoning import VERIFIER_ROLES
from .proof import run_proof_loop
from .schedule import DagScheduler, run_workers
from .verify import (
    EXIT_NO_VERDICT, _verifier_prompts, _verify_session, verify_stored_lemma,
)


def _fork_refusal(dag: Any, lemma_id: str) -> Optional[str]:
    """Why a repair may not re-prove lemma_id, or None: a forked lemma
    (core/dag.py) is refused, since a reproof supersedes only the current
    version and the others would stay beside it. What to do first depends
    on the fork: one whose versions agree and one of which is certified,
    proofs prune resolves; any other, a person settles by deleting all but
    one version."""
    if lemma_id not in dag.forked:
        return None
    h = dag.hashes.get(lemma_id)
    certified = lemma_id not in dag.conflicts and bool(h) and any(
        c.get("lemma_id") == lemma_id and certificates.is_valid(c, h)
        for c in dag.certificates
    )
    if certified:
        todo = ("one of its versions is certified, so proofs prune resolves "
                "the fork (it keeps that version and deletes the rest); "
                "prune, then repair again if the refutation still stands")
    else:
        todo = (f"delete all but one of its versions by hand "
                f"({', '.join(dag.forked[lemma_id])}), then repair")
    return f"{lemma_id} has more than one current version (a fork): {todo}."


class _Repairer:
    """The steps of a repair, over one verify session: the re-verification
    of a refuted lemma with its objection on the table, the re-proof of a
    rejected one, and the re-check of a lemma above one whose certificate
    no longer matches. The walk (_repair_walk) decides which lemma gets
    which, and when; every step takes the context of the thread running
    it (a worker's, with --parallel N), and holds only what the steps
    share."""

    def __init__(self, ctx, verbose: bool, parser: argparse.ArgumentParser) -> None:
        self.verbose = verbose
        self.parser = parser
        self.conjecture_text = load_file(ctx.paths.conjecture_file)
        if not self.conjecture_text:
            ctx.ui.log(
                f"{ctx.paths.conjecture_file} is empty; the re-verification and the "
                f"re-proof go on without the conjecture, the lemma's "
                f"statement and the DAG being the substance.",
                verbose,
            )
        self.verifier_sys = _verifier_prompts(ctx, parser)
        # The prover's and reviser's prompts are checked here, before the
        # walk, as the verifiers' are: a parser.error inside it would be
        # written under the live block (ui.live), and lost.
        self._prompts = self._load_prompts(ctx)
        self._proof_inputs: Optional[Dict[str, Any]] = None
        self._inputs_lock = threading.Lock()
        # Under _failures_lock: each failed re-proof's report (its summary
        # and attempt notes), for the walk to log once it is over
        # (_repair_walk) — under the live block, its few lines would keep
        # only the last notes, not the summary.
        self._failures: List[List[str]] = []
        self._failures_lock = threading.Lock()

    def take_failures(self) -> List[List[str]]:
        """The failed re-proofs' reports so far, in the order they failed;
        cleared."""
        with self._failures_lock:
            out, self._failures = self._failures, []
        return out

    def _load_prompts(self, ctx) -> Dict[str, str]:
        prover_sys = load_file(ctx.paths.prompt_paths["prover.md"])
        reviser_sys = load_file(ctx.paths.prompt_paths["reviser.md"])
        empty = [
            name for name, text in (
                ("prover.md", prover_sys), ("reviser.md", reviser_sys),
            ) if not text
        ]
        if empty:
            self.parser.error(f"no prompt text for: {', '.join(empty)}")
        try:
            # Its {{if ...}} markers are rendered per round.
            reviser_system(reviser_sys, REVISER_ACTIONS)
        except ValueError as e:
            self.parser.error(str(e))
        return {"prover_sys": prover_sys, "reviser_sys": reviser_sys}

    def _inputs(self, ctx) -> Dict[str, Any]:
        """The prompts and the axiom blocks, the blocks built the first
        time a lemma has to be re-proved."""
        with self._inputs_lock:
            if self._proof_inputs is None:
                axioms, axiom_block, _planner_axiom_block, reviser_axiom_block = (
                    _build_axiom_blocks(ctx)
                )
                self._proof_inputs = {
                    **self._prompts,
                    "axioms": axioms,
                    "axiom_block": axiom_block,
                    "reviser_axiom_block": reviser_axiom_block,
                    "axiom_ids": {str(a["id"]) for a in axioms},
                }
            return self._proof_inputs

    def verify(self, ctx, lid: str, run_code: bool = False) -> Tuple[str, Optional[str]]:
        """verify_stored_lemma on lid, re-running its scripts when run_code
        (a lemma refuted by a re-execution). ctx.code is the thread's own
        under --parallel N (schedule.run_workers), so the flag reaches only
        this lemma."""
        ctx.code.run_code = run_code
        try:
            return verify_stored_lemma(
                ctx,
                ctx.dag, ctx.dag.axioms, lid, self.conjecture_text,
                self.verifier_sys, self.verbose,
            )
        finally:
            ctx.code.run_code = False

    def reprove(self, ctx, lid: str, justification: Optional[str]) -> bool:
        """The repair's re-proof of the stored lemma lid:
        the engine's prover -> verifier -> reviser rounds on the
        lemma's statement as it stands in the file, the prover first shown
        the stored proof and the rejection's justification. The reviser has
        all of its choices: a revised statement or a new lemma replaces
        the statement under the same id. An accepted proof is committed
        as a reproof under that id, whatever statement it proves,
        certified the way an acceptance certifies, and the lemma's
        refutations dismissed. Returns
        whether the proof was accepted; a failure leaves the stored
        proof and its counting refutation in the file, the lemma
        suspended.
        """
        verbose = self.verbose
        node = ctx.dag.lemmas.get(lid)
        if node is None:
            ctx.ui.log(
                f"{lid} is not in the DAG any more; nothing "
                f"to re-prove.",
                verbose,
            )
            return False
        # A dependent the walk reaches may be forked too.
        refusal = _fork_refusal(ctx.dag, lid)
        if refusal is not None:
            ctx.ui.log(f"Not re-proving: {refusal}", verbose)
            return False
        inputs = self._inputs(ctx)
        # The engine recomputes the suspension every round: the lemma
        # is suspended (that is why it is being re-proved), and so are
        # its dependents, so the prover and the reviser see only the
        # lemmas that are not — the lemma cannot cite itself. Everything
        # it cites in the walk is settled before it starts (_repair_walk),
        # so nothing it could cite is about to change under it.
        initial = {
            "lemma_id": lid,
            "target": {
                "id": lid,
                "statement": str(node.get("statement") or ""),
            },
            "attempt": 1,
            # The stored proof and the rejection's justification are
            # what the prover is shown first, as after any rejected
            # proof the reviser has not yet answered.
            "prev_attempt": str(node.get("proof") or ""),
            "prev_kind": "proof",
            "prev_statement": str(node.get("statement") or ""),
            "review": justification or "",
            "feedback": "",
            "attempt_notes": [],
            "last_result": None,
        }

        def on_proof(
            _proof_lid: str, proof_node: Dict[str, Any],
            verified_hash: Optional[str],
        ) -> str:
            # Always under the repaired lemma's id, whatever statement the
            # loop ended on: the walk re-checks its dependents against it.
            with _commit_section(ctx):
                commit_reproof(ctx, lid, proof_node, verified_hash, verbose)
            return lid

        result = run_proof_loop(
            ctx,
            verbose=verbose,
            conjecture=self.conjecture_text,
            prover_sys=inputs["prover_sys"],
            reviser_sys=inputs["reviser_sys"],
            axiom_block=inputs["axiom_block"],
            reviser_axiom_block=inputs["reviser_axiom_block"],
            axioms=inputs["axioms"],
            verifier_sys=self.verifier_sys,
            axiom_ids=inputs["axiom_ids"],
            initial=initial,
            fresh_target=None,
            on_round=lambda state: None,
            on_proof=on_proof,
            get_dag=lambda: ctx.dag,
            toggle_hotkey=lambda: None,
        )
        if not result["proved"]:
            # Logged after the walk (take_failures); the caller's own line
            # says the repair failed as it happens.
            report = [
                f"{lid} could not be re-proved in {result['rounds']} prover "
                f"round(s)"
                + ("" if result["exhausted"]
                   else ", given up before its rounds ran out (see the notes "
                        "below)")
                + "; the stored proof stays, with its refutation counting "
                "against it."
            ]
            report += [f"   · {note}" for note in result["attempt_notes"]]
            with self._failures_lock:
                self._failures.append(report)
            return False
        # The acceptance put every objection on the table: the
        # lemma's refutations are dismissed, the addressed file among
        # them, the way the re-verification's acceptance would have
        # dismissed them.
        dismissed = []
        for ref_path, _ref in ctx.dag.refutations_for(lid):
            try:
                refutations.delete(ref_path)
                dismissed.append(ref_path)
                ctx.ui.log(f"Refutation dismissed: {ref_path}", verbose)
            except OSError as e:
                ctx.ui.log(
                    f"Could not delete the refutation "
                    f"{ref_path}: {e}",
                    verbose,
                )
        swap_dag(ctx, lambda dag: dag.without_refutations(dismissed))
        ctx.ui.log(
            f"{lid} re-proved; the new version stands under its id.",
            verbose,
        )
        return True

    def repair(
        self, ctx, lemma_id: str, from_execution: bool,
        path: Optional[Path] = None,
    ) -> str:
        """Repair the refuted lemma_id: re-verify it with its refutations on
        the table (re-running its scripts when from_execution), and re-prove
        it when that rejects it. path, when given, is the refutation file
        the repair was asked from. The lemmas above it are the walk's
        (_repair_walk), not this step's.

        Returns "accepted" (the re-verification accepted it), "reproved",
        "failed" (it could not be re-proved, or its hash could not be
        computed), "refused" (a fork) or "no_verdict" (a verifier gave
        none: nothing was written for it)."""
        verbose = self.verbose
        refusal = _fork_refusal(ctx.dag, lemma_id)
        if refusal is not None:
            ctx.ui.log(f"Not repairing: {refusal}", verbose)
            return "refused"
        try:
            outcome, just = self.verify(ctx, lemma_id, from_execution)
        except merkle.MerkleCycleError as e:
            ctx.ui.log(f"{e}", verbose)
            return "failed"
        if outcome == "no_verdict":
            # Not a rejection: re-proving would replace a proof nobody
            # rejected.
            ctx.ui.log(
                f"{lemma_id} got no verdict; the repair stops "
                f"with nothing written for it. Re-run it once the server "
                f"answers.",
                verbose,
            )
            return "no_verdict"
        if outcome == "accepted":
            # The acceptance already dismissed the lemma's refutations
            # (the addressed file among them) and re-issued its
            # certificate.
            if path is not None and path.is_file():
                refutations.delete(path)
                ctx.ui.log(f"Refutation dismissed: {path}", verbose)
            ctx.ui.log(f"{lemma_id} accepted on re-verification.", verbose)
            return "accepted"
        # The re-verification rejected the stored proof and wrote a new
        # refutation for the rejection. The repair's next step:
        # re-prove the lemma through the prover, verifier and reviser,
        # the prover first shown the stored proof and the rejection,
        # and on acceptance commit the new proof as a reproof under the
        # same id.
        ctx.ui.log(
            f"{lemma_id} rejected on re-verification; "
            f"re-proving it through the prover, verifier and reviser.",
            verbose,
        )
        if not self.reprove(ctx, lemma_id, just):
            ctx.ui.log(
                f"The repair of {lemma_id} failed; it and the "
                f"lemmas that depend on it stay suspended.",
                verbose,
            )
            return "failed"
        return "reproved"

    def recheck(self, ctx, lid: str) -> str:
        """A lemma above a repaired one that cites a statement the walk
        revised, once everything it cites in the walk is settled
        (_repair_walk asks for nothing else: a new proof under the same
        statement changes only the lemma's own hash, since a lemma's hash
        covers the statements it cites, not their proofs — merkle.py). A
        revised statement changes the hash of every lemma citing it, so
        such a lemma has lost its certificate: it is re-verified
        ("accepted"), and re-proved when that rejects it, its own rejection
        as the justification ("reproved", or "failed"). "current" when a
        certificate matches all the same, "no_verdict" when a verifier gave
        none."""
        verbose = self.verbose
        dag = ctx.dag
        try:
            h = dag.hash(lid)
        except merkle.MerkleCycleError as e:
            ctx.ui.log(f"{e}", verbose)
            return "failed"
        if any(
            certificates.is_valid(c, h)
            for c in dag.certificates if c.get("lemma_id") == lid
        ):
            return "current"
        ctx.ui.log(
            f"\n{lid}: its certificate no longer matches (a lemma it cites "
            f"was revised); re-verifying it.",
            verbose,
        )
        try:
            outcome, just = self.verify(ctx, lid)
        except merkle.MerkleCycleError as e:
            ctx.ui.log(f"{e}", verbose)
            return "failed"
        if outcome != "rejected":
            return outcome
        ctx.ui.log(
            f"{lid} rejected on re-verification; re-proving it "
            f"the same way.",
            verbose,
        )
        return "reproved" if self.reprove(ctx, lid, just) else "failed"


def _citers_closure(dag: Any, start: Set[str], exempt: Set[str]) -> Set[str]:
    """start and every lemma citing one of them, directly or transitively,
    except through a lemma of exempt: one is neither added nor followed."""
    cited_by = dag.cited_by_map()
    out = set(start) - set(exempt)
    queue = list(out)
    while queue:
        for citer in cited_by.get(queue.pop(), []):
            if citer not in out and citer not in exempt:
                out.add(citer)
                queue.append(citer)
    return out


def _repair_walk(
    ctx, repairer: _Repairer, seeds: Set[str], *, parallel: int,
    verbose: bool, by_execution: Set[str], counts: Counter,
    exempt: Set[str] = frozenset(), paths: Optional[Dict[str, Path]] = None,
) -> None:
    """Repair the refuted lemmas seeds, and re-check everything above them,
    as one walk (loops/schedule.py): the work set is seeds and all their
    transitive dependents, each lemma handed out once, and only when every
    lemma it cites in the set is settled — up to parallel (--parallel) at
    once. A seed is repaired (_Repairer.repair); any other lemma
    re-checked (_Repairer.recheck). So a lemma citing two refuted ones is
    looked at once, after both, against their final statements, with both
    there for its re-prover to cite; never twice, and never by two workers
    at once.

    A lemma is skipped, and so is everything above it, when it cites one
    that stays suspended whatever this walk does: forked, on a cycle,
    citing what is not there, refuted but not a seed, uncertified at the
    start (proofs verify --uncertified is its way back) — or,
    as the walk goes, one it could not repair or re-prove, a fork it
    refused, or a seed refuted by a re-execution with no --tools to re-run
    it. Lemmas in exempt (the one lemma proofs repair FILE names) are
    repaired whatever they cite. paths maps a seed to the refutation file
    its repair was asked from.

    A missing verdict stops the walk: nothing new is started, the lemmas
    in flight finish. counts is filled in as the walk goes (so it is
    right after a Ctrl-C too), by outcome: for seeds accepted,
    reproved, failed, refused, skipped, needs_tools, no_verdict; for the
    lemmas above them dep_current (nothing they cite was revised),
    dep_reverified, dep_reproved, dep_failed, dep_skipped, dep_no_verdict;
    and unreached_deps."""
    paths = paths or {}
    dag = ctx.dag
    work_set = set(seeds) | dependents(dag, seeds)
    kinds = suspension_kinds(dag)
    stuck = (kinds["conflict"] | kinds["cycle"] | kinds["dangling"]
             | (kinds["refuted"] - set(seeds)) | kinds["uncertified"])
    # Under lock: what no step of this walk brings back. A lemma citing one
    # is skipped and joins them. Not through an exempt lemma: its repair
    # may drop the citation that held it (a re-proof cannot cite a
    # suspended lemma), and whether it stays held is known once it settles.
    blocked = _citers_closure(dag, stuck, exempt)
    # Under lock: the lemmas whose statement this walk revised. A lemma's
    # hash covers the statements it cites, so only a lemma citing one of
    # these has lost its certificate, and only such a lemma is re-checked.
    revised: Set[str] = set()
    # Under lock: the lemmas this walk blocked as it went (a failure, a
    # refusal, a missing verdict, no --tools, a seed it could not repair,
    # and what stands on those) — unlike what was stuck from the start. A
    # skipped dependent is counted only when this walk caused the skip:
    # it cites one of these, or a statement the walk revised.
    blocked_here: Set[str] = set()
    lock = threading.Lock()
    total = len(seeds)
    sched = DagScheduler(dag, _dependency_order(dag, work_set))
    if len(work_set) > total:
        ctx.ui.log(
            f"{len(work_set) - total:,} lemma(s) depend on "
            f"{'it' if total == 1 else 'them'}: each one citing a statement "
            f"the repair revises is re-verified, once everything it cites is "
            f"settled.",
            verbose,
        )

    # Under lock: the lemmas above the seeds this walk got to, whatever
    # came of each.
    reached = [0]

    def work(wctx, lid: str) -> None:
        seed = lid in seeds
        cited = wctx.dag.lemmas[lid].get("cited_lemmas") or []
        with lock:
            if not seed:
                reached[0] += 1
            if lid not in exempt and (
                    lid in blocked or any(c in blocked for c in cited)):
                blocked.add(lid)
                if seed:
                    # A refuted lemma this run was asked to repair and
                    # could not: what stands on it is this walk's skip too.
                    blocked_here.add(lid)
                    counts["skipped"] += 1
                elif any(c in blocked_here for c in cited):
                    # Held by something this walk failed at: so is what
                    # stands on it.
                    blocked_here.add(lid)
                    counts["dep_skipped"] += 1
                elif any(c in revised for c in cited):
                    # Its certificate is lost to a revision, and it cannot
                    # be re-checked; what stands on it is held by what was
                    # stuck from the start, as before the walk.
                    counts["dep_skipped"] += 1
                return
            if seed and lid in by_execution and wctx.code.runner is None:
                blocked.add(lid)
                blocked_here.add(lid)
                counts["needs_tools"] += 1
                return
            if seed:
                counts["started"] += 1
                n = counts["started"]
            if not seed and not any(c in revised for c in cited):
                # Nothing it cites changed its statement: its certificate
                # matches as it did.
                counts["dep_current"] += 1
                return
        before = str(wctx.dag.lemmas[lid].get("statement") or "")
        if seed:
            if total > 1:
                wctx.ui.log(f"\n[{n:,}/{total:,}] Repairing {lid}", verbose)
            outcome = repairer.repair(wctx, lid, lid in by_execution,
                                      paths.get(lid))
            key = outcome
        else:
            outcome = repairer.recheck(wctx, lid)
            key = {"accepted": "dep_reverified", "reproved": "dep_reproved",
                   "failed": "dep_failed", "current": "dep_current",
                   "no_verdict": "dep_no_verdict"}[outcome]
        node = wctx.dag.lemmas.get(lid) or {}
        with lock:
            counts[key] += 1
            if outcome == "reproved" and str(node.get("statement") or "") != before:
                revised.add(lid)
            if outcome in ("failed", "refused", "no_verdict"):
                blocked.add(lid)
                blocked_here.add(lid)
            elif lid in exempt and any(
                    c in blocked for c in node.get("cited_lemmas") or []):
                # Repaired, but still citing a lemma that stays suspended:
                # suspended itself, and so is what stands on it.
                blocked.add(lid)
        if outcome == "no_verdict":
            sched.stop()

    try:
        run_workers(ctx, sched, work, parallel, verbose)
    finally:
        counts["unreached_deps"] = len(work_set) - total - reached[0]
        # After the walk, with the live block down: logged under it, a
        # report's notes would push its summary out of the few lines the
        # block shows.
        for report in repairer.take_failures():
            ctx.ui.log("", verbose)
            for line in report:
                ctx.ui.log(line, verbose)


def _dependents_line(counts: Counter) -> str:
    """The lemmas above the seeds, counted: what the walk did with them."""
    parts = [
        f"{counts[key]:,} {what}"
        for key, what in (
            ("dep_reverified", "re-verified"),
            ("dep_reproved", "re-proved"),
            ("dep_failed", "could not be re-proved"),
            ("dep_skipped", "skipped, citing a lemma that stays suspended"),
            ("dep_no_verdict", "got no verdict"),
        )
        if counts[key]
    ]
    return ("Of the lemmas above: " + "; ".join(parts) + ".") if parts else ""


def _guarded(ctx, verbose: bool, body) -> int:
    """Run body() with the repair's Ctrl-C handling: a KeyboardInterrupt,
    except while a re-proof is committed and certified, which waits for
    both. (With --parallel N the workers' own handling takes over while
    they run: schedule.run_workers.)"""
    previous_handler = signal.signal(
        signal.SIGINT, lambda signum, frame: _on_sigint_repair(ctx, signum, frame)
    )
    ctx.run.deferred_interrupt = _raise_interrupt
    try:
        return body()
    except KeyboardInterrupt:
        ctx.ui.log(
            "\nInterrupted; the lemmas already repaired stand, and the "
            "rest keep the proofs they had, suspended.",
            verbose,
        )
        return 130
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        ctx.run.deferred_interrupt = None


def _session(
    ctx, *, root: Path, user_id: str, model_flags: "llm.Flags",
    verbose: bool, parser: argparse.ArgumentParser, lemmas_all: Optional[int],
    my_lemmas: Optional[int], tool_mode: str, strategy: Tuple[str, float],
    window_size: int, verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
) -> None:
    """The verify session, with the re-proof's lemma window and tool mode."""
    _verify_session(
        ctx,
        conjecture_dir=str(root), user_id=user_id, model_flags=model_flags,
        # A repair re-verifies, and re-proves what fails: the prover's and
        # the reviser's models as well as the verifiers'.
        roles=(*VERIFIER_ROLES, "prover", "reviser"),
        verbose=verbose, parser=parser, verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
    )
    ctx.settings.lemmas_all, ctx.settings.my_lemmas = lemmas_all, my_lemmas
    ctx.settings.strategy, ctx.settings.strategy_dial = strategy
    ctx.settings.window_size = window_size
    ctx.settings.tool_mode = tool_mode


def repair_entry(
    *,
    path: str,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    lemmas_all: Optional[int] = None,
    my_lemmas: Optional[int] = None,
    tool_mode: str = DEFAULT_TOOL_MODE,
    strategy: Tuple[str, float] = DEFAULT_STRATEGY,
    window_size: int = DEFAULT_WINDOW_SIZE,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
) -> int:
    """proofs repair path_to_refutation (see refutations.py,
    repair_entry()): the refutation file supplies the lemma's id, so
    nothing else names the lemma.

    The first step is to re-verify the existing proof with the
    refutation's justifications as input — the verification a stored
    lemma gets from proofs verify, in which the lemma's refutations are
    on the table and the file addressed carries its justification. If the
    proof is accepted, the refutation is dismissed and its file deleted
    (the acceptance dismisses the lemma's refutations and re-issues its
    certificate).

    If it is rejected, a new refutation file is written for the new
    rejection, and the lemma is re-proven through the prover, verifier
    and reviser, the prover first shown the stored proof and the
    rejection's justification. The lemma keeps its id throughout: the reviser may keep the
    statement, revise it or replace it with a new lemma, and an accepted
    proof is committed as a reproof of the lemma — a new version under the same id, superseding the one
    rejected, in this run's own stream (core/dag.py) — certified, and the
    lemma's refutations dismissed.

    A new proof under the same statement changes only the lemma's own
    hash — a dependent's hash covers the statements it cites, not their
    proofs (see merkle.py) — so its dependents keep their certificates.
    When the reviser revised or replaced the statement, the lemmas citing
    it lose theirs the moment the reproof is committed. The repair
    therefore walks the lemmas above it (_repair_walk), each once
    everything it cites there is settled, re-verifying each whose
    certificate no longer matches and re-proving a rejected one the same
    way, its own rejection as the justification. A lemma that cannot be
    re-proved keeps the proof it had and the refutation that counts
    against it, and the walk goes on around it: it and its dependents
    stay suspended. So does a lemma above that cites another lemma that
    stays suspended (another refuted one among them: proofs repair --all
    repairs those together), which is skipped.

    Returns the exit code: 0 when the lemma was re-verified or re-proved
    and every dependent needing it re-verified or re-proved; 1 when a
    re-proof failed (its lemma and its dependents stay suspended), a
    re-verification could not hash the lemma, or the lemma is forked;
    EXIT_NO_VERDICT when a verifier gave no verdict (the server failed,
    or its reply could not be read). A missing verdict is not a rejection:
    no refutation is written, nothing is re-proved, and the repair stops
    where it is — the lemmas already repaired stand and the rest are left
    as they were. On the named lemma, the refutation file is still there,
    so the same command can be re-run; on a dependent, the named lemma's
    refutation is already dismissed, so proofs verify --uncertified is
    the way back for the dependents left unchecked.

    parallel (--parallel) re-checks up to that many of the lemmas above
    at once; verifiers (--parallel-verifiers) runs up to that many of a
    lemma's verifiers at once — in the re-verifications and in the
    re-proof's rounds — and the first rejection ends the check.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    # Resolved first, as cli/main.py resolves PATH: the conjecture root is the
    # refutation file's grandparent, which a bare relative name (run inside
    # refutations/) does not have until it is made absolute.
    p = Path(path).resolve()
    try:
        ref = refutations.load(p)
    except (OSError, ValueError) as e:
        parser.error(f"{path} is not a readable refutation file: {e}")
    lemma_id = str(ref.get("lemma_id") or "")
    if not lemma_id:
        parser.error(f"{path} names no lemma (its lemma_id is required)")
    if p.parent.name != refutations.DIR_NAME:
        parser.error(f"{path} is not in a {refutations.DIR_NAME}/ directory")
    root = p.parent.parent
    # A refutation written by a re-execution (proofs verify --run-code:
    # its model is exec:<tool>) is a script that did not reproduce, a fact
    # no reading can answer. The lemma's re-verification re-runs its
    # scripts too, so only a re-execution that reproduces dismisses it.
    from_execution = verdicts.is_execution_refutation(ref)
    if from_execution and ctx.code.runner is None:
        parser.error(
            f"{p.name} was written by a re-execution of the lemma's scripts "
            f"({ref.get('model')}); repairing it re-runs them, so pass "
            f"--tools"
        )
    _session(
        ctx, root=root, user_id=user_id, model_flags=model_flags,
        verbose=verbose,
        parser=parser, lemmas_all=lemmas_all, my_lemmas=my_lemmas,
        tool_mode=tool_mode, strategy=strategy, window_size=window_size,
        verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
    )
    dag = ctx.dag
    if lemma_id not in dag.lemmas:
        parser.error(
            f"{lemma_id} (named by {p.name}) is not a lemma of the "
            f"DAG {root}; there is nothing to repair"
        )
    refusal = _fork_refusal(dag, lemma_id)
    if refusal is not None:
        ctx.ui.log(f"Not repairing: {refusal}", verbose)
        return 1
    ctx.ui.log(f"Repairing {lemma_id} from {p.name}", verbose)
    # The lemma a refutation names is usually suspended (the refutation may
    # be stale, but the files say so only once they are read), and the
    # repair is precisely the case the suspension warns about (see
    # suspension.py).
    susp = dag.suspension()
    if susp.has(lemma_id):
        ctx.ui.log(
            f"{lemma_id} is suspended ({'; '.join(susp.reasons(lemma_id))}); "
            f"the repair re-verifies it anyway — an acceptance re-issues the "
            f"certificate and lifts the suspension.",
            verbose,
        )
    repairer = _Repairer(ctx, verbose, parser)
    counts: Counter = Counter()

    def body() -> int:
        _repair_walk(
            ctx, repairer, {lemma_id}, parallel=parallel, verbose=verbose,
            by_execution={lemma_id} if from_execution else set(),
            counts=counts, exempt={lemma_id}, paths={lemma_id: p},
        )
        line = _dependents_line(counts)
        if counts["no_verdict"] or counts["dep_no_verdict"]:
            left = counts["unreached_deps"] + counts["dep_no_verdict"]
            ctx.ui.log(
                "The repair stopped on a missing verdict"
                + (f"; {left:,} lemma(s) above were left unchecked: once the "
                   f"server answers, proofs verify "
                   f"{Path(ctx.paths.conjecture_root).name} --uncertified "
                   f"verifies those that need it"
                   if left and (counts["accepted"] or counts["reproved"])
                   else "")
                + "." + (f" {line}" if line else ""),
                verbose,
            )
            return EXIT_NO_VERDICT
        if counts["failed"] or counts["refused"]:
            return 1
        ctx.ui.log(
            f"The repair is done: {lemma_id} "
            + ("accepted" if counts["accepted"] else "re-proved")
            + "." + (f" {line}" if line else ""),
            verbose,
        )
        return 1 if counts["dep_failed"] else 0

    return _guarded(ctx, verbose, body)


def repair_all_entry(
    *,
    root: str,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    lemmas_all: Optional[int] = None,
    my_lemmas: Optional[int] = None,
    tool_mode: str = DEFAULT_TOOL_MODE,
    strategy: Tuple[str, float] = DEFAULT_STRATEGY,
    window_size: int = DEFAULT_WINDOW_SIZE,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
) -> int:
    """proofs repair --all DIR: repair every lemma a refutation counts
    against, each the way proofs repair repairs the one its file names,
    cited lemmas first, and re-check everything above them — all as one
    walk (_repair_walk), so a lemma above two refuted ones is re-checked
    once, after both.

    The refuted lemmas are read once, at the start, one per lemma however
    many refutation files it has; a refutation written during the run —
    a re-verification's rejection — waits for the next run. Every lemma
    is tried at most once. A refuted lemma citing one that stays
    suspended — forked, on a cycle, citing what is not there, uncertified
    (proofs verify --uncertified is its way back), or one this run could
    not repair — is skipped, and so is everything above it: the prover
    could not cite what it rests on. A lemma refuted by a re-execution
    needs --tools to be repaired, and is skipped without it.

    A missing verdict stops the run, as it stops a repair: nothing new is
    started, the lemmas in flight finish. The log has a repair's lines for
    each lemma repaired and counts otherwise, never a list of ids. Returns
    0 when nothing failed, 1 when a lemma could not be re-proved or was
    refused, EXIT_NO_VERDICT on a missing verdict, 130 on Ctrl-C.

    parallel (--parallel) works on up to that many lemmas at once, each
    only once everything it cites is settled; verifiers
    (--parallel-verifiers) runs up to that many of a lemma's verifiers at
    once, as in proofs repair.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    _session(
        ctx, root=Path(root), user_id=user_id, model_flags=model_flags,
        verbose=verbose,
        parser=parser, lemmas_all=lemmas_all, my_lemmas=my_lemmas,
        tool_mode=tool_mode, strategy=strategy, window_size=window_size,
        verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
    )
    name = Path(ctx.paths.conjecture_root).name
    dag = ctx.dag
    kinds = suspension_kinds(dag)
    refuted = kinds["refuted"]
    line = describe_suspension(dag, name)
    ctx.ui.log(line or "No lemma is suspended.", verbose)
    if not refuted:
        if line:
            ctx.ui.log("No refutation counts: nothing to repair.", verbose)
        return 0
    by_execution = {
        str(r.get("lemma_id")) for _path, r in dag.refutations
        if str(r.get("lemma_id")) in refuted
        and verdicts.is_execution_refutation(r)
        and refutations.is_counting(r, dag.hashes.get(str(r.get("lemma_id"))) or "")
    }
    total = len(refuted)
    repairer = _Repairer(ctx, verbose, parser)
    counts: Counter = Counter()
    ctx.ui.log(f"Repairing up to {total:,} refuted lemma(s), cited lemmas first.",
               verbose)

    def summary() -> None:
        settled = sum(counts[k] for k in (
            "accepted", "reproved", "failed", "refused", "skipped",
            "needs_tools"))
        parts = [
            f"{counts[key]:,} {what}"
            for key, what in (
                ("failed", "could not be re-proved"),
                ("refused", "forked (settle by hand)"),
                ("skipped", "skipped, citing a lemma that stays suspended"),
                ("needs_tools", "refuted by a re-execution (pass --tools)"),
                ("no_verdict", "got no verdict"),
            )
            if counts[key]
        ]
        if total - settled - counts["no_verdict"]:
            parts.append(f"{total - settled - counts['no_verdict']:,} not reached")
        deps = _dependents_line(counts)
        ctx.ui.log(
            f"\nRepaired {counts['accepted'] + counts['reproved']:,} of "
            f"{total:,} refuted lemma(s) ({counts['accepted']:,} accepted on "
            f"re-verification, {counts['reproved']:,} re-proved)"
            + ("; " + "; ".join(parts) if parts else "") + "."
            + (f" {deps}" if deps else ""),
            verbose,
        )
        ctx.ui.log(describe_suspension(ctx.dag, name) or
                   "No lemma is suspended now.", verbose)

    def body() -> int:
        try:
            _repair_walk(
                ctx, repairer, set(refuted), parallel=parallel,
                verbose=verbose, by_execution=by_execution, counts=counts,
            )
        finally:
            summary()
        if counts["no_verdict"] or counts["dep_no_verdict"]:
            return EXIT_NO_VERDICT
        failed_any = counts["failed"] or counts["refused"] or counts["dep_failed"]
        return 1 if failed_any else 0

    return _guarded(ctx, verbose, body)
